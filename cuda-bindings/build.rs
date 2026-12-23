// SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    error::Error,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::exit,
};

use bindgen::CodegenConfig;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, Fields, File, GenericArgument, Item, ItemStruct, PathArguments, ReturnType, Type,
    TypeBareFn,
};

const MIN_CUDA_VERSION: u32 = 13000;
/// Environment variables consulted (in order) to locate the CUDA toolkit
/// root. `CUDA_HOME` is the conventional name used by nvcc wrappers and CI
/// images.
const TOOLKIT_ENV_VARS: [&str; 2] = ["CUDA_TOOLKIT_PATH", "CUDA_HOME"];
const SETUP_DIAGNOSTICS_ENV: &str = "CUTILE_SETUP_DIAGNOSTICS";

/// Environment variable naming the CUDA `targets/<dir>` tree to use,
/// overriding the arch+OS table in `toolkit_target.rs`. The value is a
/// directory name under `{toolkit}/targets/` (e.g. `aarch64-linux`), the
/// same value nvcc's `-target-dir` flag takes; CMake exposes the equivalent
/// selection as `CUDAToolkit_TARGET_DIR`. When set, the named tree is the
/// only include candidate: the top-level `include/` (on standard installs a
/// symlink to the host architecture's `targets/` tree) is not consulted, so
/// a cross-build cannot silently bind the host's headers. The directory is
/// still probed for `cuda.h`, so a wrong value fails with the clear
/// discovery error instead of silently falling back.
const TOOLKIT_TARGET_DIR_ENV: &str = "CUDA_TOOLKIT_TARGET_DIR";

struct ApiSpec {
    virtual_header: &'static str,
    header_contents: &'static str,
    generated_api: &'static str,
    generated_shims: &'static str,
    api_type: &'static str,
    loader_fn: &'static str,
    /// Returned when the library itself could not be loaded.
    not_loaded_expr: &'static str,
    /// Returned when the library loaded but this symbol is absent
    /// (older driver). Matches cuGetProcAddress's own convention of
    /// reporting absent symbols distinctly.
    missing_symbol_expr: &'static str,
    function_pattern: &'static str,
}

#[cfg(feature = "nvtx")]
const NVTX_HEADER: &str = "#define NVTX_NO_IMPL\n#include <nvtx3/nvToolsExt.h>\n";

#[cfg(feature = "cupti")]
const CUPTI_HEADER: &str = r#"
#include <stdbool.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <cupti_sass_metrics.h>
#include <cupti_target.h>
"#;

const API_SPECS: &[ApiSpec] = &[
    ApiSpec {
        virtual_header: "cuda_driver_wrapper.h",
        header_contents: if cfg!(feature = "profiler") {
            "#include <cuda.h>\n#include <cudaProfiler.h>\n"
        } else {
            "#include <cuda.h>\n"
        },
        generated_api: "cuda_driver_api.rs",
        generated_shims: "cuda_driver_shims.rs",
        api_type: "CudaDriverApi",
        loader_fn: "cuda_driver",
        not_loaded_expr: "cudaError_enum_CUDA_ERROR_NOT_INITIALIZED",
        missing_symbol_expr: "cudaError_enum_CUDA_ERROR_NOT_FOUND",
        function_pattern: "^cu.*",
    },
    ApiSpec {
        virtual_header: "curand_wrapper.h",
        header_contents: "#include <curand.h>\n",
        generated_api: "curand_api.rs",
        generated_shims: "curand_shims.rs",
        api_type: "CurandApi",
        loader_fn: "curand_api",
        // curand has no NOT_FOUND analogue; NOT_INITIALIZED covers both.
        not_loaded_expr: "curandStatus_CURAND_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "curandStatus_CURAND_STATUS_NOT_INITIALIZED",
        function_pattern: "^curand.*",
    },
    #[cfg(feature = "nvrtc")]
    ApiSpec {
        virtual_header: "nvrtc_wrapper.h",
        header_contents: "#include <nvrtc.h>\n",
        generated_api: "nvrtc_api.rs",
        generated_shims: "nvrtc_shims.rs",
        api_type: "NvrtcApi",
        loader_fn: "nvrtc_api",
        not_loaded_expr: "nvrtcResult_NVRTC_ERROR_INTERNAL_ERROR",
        missing_symbol_expr: "nvrtcResult_NVRTC_ERROR_INTERNAL_ERROR",
        function_pattern: "^nvrtc.*",
    },
    #[cfg(feature = "cublas")]
    ApiSpec {
        virtual_header: "cublas_wrapper.h",
        header_contents: "#include <cublas_v2.h>\n",
        generated_api: "cublas_api.rs",
        generated_shims: "cublas_shims.rs",
        api_type: "CublasApi",
        loader_fn: "cublas_api",
        not_loaded_expr: "cublasStatus_t_CUBLAS_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cublasStatus_t_CUBLAS_STATUS_NOT_SUPPORTED",
        function_pattern: "^cublas.*",
    },
    #[cfg(feature = "cublaslt")]
    ApiSpec {
        virtual_header: "cublaslt_wrapper.h",
        header_contents: "#include <cublasLt.h>\n",
        generated_api: "cublaslt_api.rs",
        generated_shims: "cublaslt_shims.rs",
        api_type: "CublasLtApi",
        loader_fn: "cublaslt_api",
        not_loaded_expr: "cublasStatus_t_CUBLAS_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cublasStatus_t_CUBLAS_STATUS_NOT_SUPPORTED",
        function_pattern: "^cublasLt.*",
    },
    #[cfg(feature = "runtime")]
    ApiSpec {
        virtual_header: "runtime_wrapper.h",
        header_contents: "#include <cuda_runtime_api.h>\n#include <cuda_profiler_api.h>\n",
        generated_api: "runtime_api.rs",
        generated_shims: "runtime_shims.rs",
        api_type: "CudaRuntimeApi",
        loader_fn: "runtime_api",
        not_loaded_expr: "cudaError_cudaErrorSharedObjectInitFailed",
        missing_symbol_expr: "cudaError_cudaErrorSharedObjectSymbolNotFound",
        function_pattern: "^cuda.*",
    },
    #[cfg(feature = "cudnn")]
    ApiSpec {
        virtual_header: "cudnn_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cudnn.h>\n#include <cudnn_backend.h>\n",
        generated_api: "cudnn_api.rs",
        generated_shims: "cudnn_shims.rs",
        api_type: "CudnnApi",
        loader_fn: "cudnn_api",
        not_loaded_expr: "cudnnStatus_t_CUDNN_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cudnnStatus_t_CUDNN_STATUS_NOT_SUPPORTED",
        function_pattern: "^cudnn.*",
    },
    #[cfg(feature = "nccl")]
    ApiSpec {
        virtual_header: "nccl_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <nccl.h>\n",
        generated_api: "nccl_api.rs",
        generated_shims: "nccl_shims.rs",
        api_type: "NcclApi",
        loader_fn: "nccl_api",
        not_loaded_expr: "ncclResult_t_ncclSystemError",
        missing_symbol_expr: "ncclResult_t_ncclInternalError",
        function_pattern: "^nccl.*",
    },
    #[cfg(feature = "cufft")]
    ApiSpec {
        virtual_header: "cufft_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cufft.h>\n",
        generated_api: "cufft_api.rs",
        generated_shims: "cufft_shims.rs",
        api_type: "CufftApi",
        loader_fn: "cufft_api",
        not_loaded_expr: "cufftResult_t_CUFFT_SETUP_FAILED",
        missing_symbol_expr: "cufftResult_t_CUFFT_NOT_SUPPORTED",
        function_pattern: "^cufft.*",
    },
    #[cfg(feature = "cusparse")]
    ApiSpec {
        virtual_header: "cusparse_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cusparse.h>\n",
        generated_api: "cusparse_api.rs",
        generated_shims: "cusparse_shims.rs",
        api_type: "CusparseApi",
        loader_fn: "cusparse_api",
        not_loaded_expr: "cusparseStatus_t_CUSPARSE_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cusparseStatus_t_CUSPARSE_STATUS_NOT_SUPPORTED",
        function_pattern: "^cusparse.*",
    },
    #[cfg(feature = "cusolver")]
    ApiSpec {
        virtual_header: "cusolver_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cusolverDn.h>\n#include <cusolverSp.h>\n#include <cusolverRf.h>\n",
        generated_api: "cusolver_api.rs",
        generated_shims: "cusolver_shims.rs",
        api_type: "CusolverApi",
        loader_fn: "cusolver_api",
        not_loaded_expr: "cusolverStatus_t_CUSOLVER_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cusolverStatus_t_CUSOLVER_STATUS_NOT_SUPPORTED",
        function_pattern: "^cusolver.*",
    },
    #[cfg(feature = "cusolvermg")]
    ApiSpec {
        virtual_header: "cusolvermg_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cusolverMg.h>\n",
        generated_api: "cusolvermg_api.rs",
        generated_shims: "cusolvermg_shims.rs",
        api_type: "CusolverMgApi",
        loader_fn: "cusolvermg_api",
        not_loaded_expr: "cusolverStatus_t_CUSOLVER_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cusolverStatus_t_CUSOLVER_STATUS_NOT_SUPPORTED",
        function_pattern: "^cusolverMg.*",
    },
    #[cfg(feature = "cutensor")]
    ApiSpec {
        virtual_header: "cutensor_wrapper.h",
        header_contents: "#include <cuda.h>\n#include <cutensor.h>\n",
        generated_api: "cutensor_api.rs",
        generated_shims: "cutensor_shims.rs",
        api_type: "CutensorApi",
        loader_fn: "cutensor_api",
        not_loaded_expr: "cutensorStatus_t_CUTENSOR_STATUS_NOT_INITIALIZED",
        missing_symbol_expr: "cutensorStatus_t_CUTENSOR_STATUS_NOT_SUPPORTED",
        function_pattern: "^cutensor.*",
    },
    #[cfg(feature = "cupti")]
    ApiSpec {
        virtual_header: "cupti_wrapper.h",
        header_contents: CUPTI_HEADER,
        generated_api: "cupti_api.rs",
        generated_shims: "cupti_shims.rs",
        api_type: "CuptiApi",
        loader_fn: "cupti_api",
        not_loaded_expr: "CUptiResult_CUPTI_ERROR_NOT_INITIALIZED",
        missing_symbol_expr: "CUptiResult_CUPTI_ERROR_NOT_SUPPORTED",
        function_pattern: "^cupti.*",
    },
    #[cfg(feature = "cufile")]
    ApiSpec {
        virtual_header: "cufile_wrapper.h",
        header_contents: "#include <cufile.h>\n",
        generated_api: "cufile_api.rs",
        generated_shims: "cufile_shims.rs",
        api_type: "CufileApi",
        loader_fn: "cufile_api",
        not_loaded_expr: "CUfileError_t { err: CUfileOpError_CU_FILE_DRIVER_NOT_INITIALIZED, cu_err: 0 }",
        missing_symbol_expr: "CUfileError_t { err: CUfileOpError_CU_FILE_PLATFORM_NOT_SUPPORTED, cu_err: 0 }",
        function_pattern: "^cuFile.*",
    },
];

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    // Emitting any rerun-if-changed disables cargo's default "rerun on any
    // package change", so the `include!`d selection table needs naming.
    println!("cargo:rerun-if-changed=toolkit_target.rs");
    for var in TOOLKIT_ENV_VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-env-changed={TOOLKIT_TARGET_DIR_ENV}");
    println!("cargo:rerun-if-env-changed={SETUP_DIAGNOSTICS_ENV}");

    let toolkit = resolve_cuda_toolkit()?;
    println!(
        "cargo:rustc-env=CUTILE_RESOLVED_CUDA_TOOLKIT_PATH={}",
        toolkit.root.display()
    );

    // CUDA 12.8 renamed the event elapsed-time entry point to
    // cuEventElapsedTime_v2; earlier toolkits only declare
    // cuEventElapsedTime. Probe the resolved headers so src/lib.rs can
    // dispatch to whichever symbol this build's toolkit declares.
    println!("cargo::rustc-check-cfg=cfg(cuda_has_cuEventElapsedTime_v2)");
    println!("cargo::rustc-check-cfg=cfg(cuda_has_cuLaunchHostFunc_v2)");
    let resolved_cuda_h = toolkit.include_dir.join("cuda.h");
    if let Ok(header) = fs::read_to_string(&resolved_cuda_h) {
        if header.contains("cuEventElapsedTime_v2") {
            println!("cargo:rustc-cfg=cuda_has_cuEventElapsedTime_v2");
        }
        if header.contains("cuLaunchHostFunc_v2") {
            println!("cargo:rustc-cfg=cuda_has_cuLaunchHostFunc_v2");
        }
    }
    let out_dir = env::var("OUT_DIR")?;
    let out_dir = Path::new(&out_dir);

    generate_type_bindings(&toolkit, out_dir)?;
    #[cfg(feature = "nvtx")]
    generate_nvtx(&toolkit, out_dir)?;
    for spec in API_SPECS {
        generate_dynamic_api(&toolkit, out_dir, spec)?;
    }

    Ok(())
}

/// A validated CUDA toolkit: its install root and the include directory that
/// actually contains `cuda.h` (`{root}/include` for standard installs,
/// `{root}/targets/<dir>/include` for redistributable and Tegra/sbsa layouts
/// that ship no top-level `include/`).
struct ResolvedToolkit {
    root: PathBuf,
    include_dir: PathBuf,
}

fn resolve_cuda_toolkit() -> Result<ResolvedToolkit, Box<dyn Error>> {
    for var in TOOLKIT_ENV_VARS {
        let Some(value) = env::var_os(var) else {
            continue;
        };
        if value.is_empty() {
            return Err(format!(
                "{var} is set to an empty string. Set it to a CUDA 13.0+ toolkit directory."
            )
            .into());
        }
        return resolve_explicit_cuda_toolkit(var, value);
    }
    find_default_cuda_toolkit()
}

fn resolve_explicit_cuda_toolkit(
    var: &str,
    value: OsString,
) -> Result<ResolvedToolkit, Box<dyn Error>> {
    let root = PathBuf::from(value);
    let (version, include_dir) = validate_cuda_toolkit(&root)
        .map_err(|error| format!("{var}={} is invalid: {error}", root.display()))?;
    emit_setup_diagnostic(format_args!(
        "using {var}={} (CUDA {})",
        root.display(),
        format_cuda_version(version)
    ));
    Ok(ResolvedToolkit { root, include_dir })
}

fn find_default_cuda_toolkit() -> Result<ResolvedToolkit, Box<dyn Error>> {
    let mut rejected = Vec::new();
    for root in default_cuda_toolkit_candidates() {
        match validate_cuda_toolkit(root) {
            Ok((version, include_dir)) => {
                emit_setup_diagnostic(format_args!(
                    "CUDA_TOOLKIT_PATH/CUDA_HOME are unset; using discovered CUDA toolkit {} (CUDA {})",
                    root.display(),
                    format_cuda_version(version)
                ));
                return Ok(ResolvedToolkit {
                    root: root.clone(),
                    include_dir,
                });
            }
            Err(error) => {
                emit_setup_diagnostic(format_args!(
                    "CUDA_TOOLKIT_PATH/CUDA_HOME are unset; skipping {}: {error}",
                    root.display()
                ));
                rejected.push(format!("  - {}: {error}", root.display()));
            }
        }
    }

    Err(format!(
        "Neither CUDA_TOOLKIT_PATH nor CUDA_HOME is set, and no CUDA 13.0+ toolkit was found in default locations:\n{}\nSet CUDA_TOOLKIT_PATH or CUDA_HOME to a CUDA 13.0+ toolkit directory.",
        rejected.join("\n")
    )
    .into())
}

// The `targets/<dir>` selection table, shared verbatim with
// `tests/toolkit_target.rs` so it can be unit tested.
include!("toolkit_target.rs");

/// [`resolve_toolkit_include_candidates`] for the target cargo is building
/// for: the [`TOOLKIT_TARGET_DIR_ENV`] override when set, otherwise the
/// table candidates for `CARGO_CFG_TARGET_ARCH` / `CARGO_CFG_TARGET_OS`.
/// Just the plain `{toolkit}/include` when the override is absent and
/// either cfg is unset, which keeps discovery from guessing.
fn build_include_candidates(toolkit: &Path) -> Vec<PathBuf> {
    let override_dir = env::var(TOOLKIT_TARGET_DIR_ENV).ok();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    resolve_toolkit_include_candidates(toolkit, override_dir.as_deref(), &arch, &os)
}

fn default_cuda_toolkit_candidates() -> &'static [PathBuf] {
    static CANDIDATES: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
    CANDIDATES.get_or_init(|| {
        #[cfg(windows)]
        let candidates = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2",
        ];
        #[cfg(not(windows))]
        let candidates = [
            "/usr/local/cuda-13.3",
            "/usr/local/cuda-13.2",
            "/usr/local/cuda-13",
            "/usr/local/cuda",
            "/opt/cuda",
        ];

        candidates.into_iter().map(PathBuf::from).collect()
    })
}

/// Validates a toolkit root: probes the standard `include/` and the
/// `targets/<dir>/include/` layouts for `cuda.h` (only the directories
/// [`build_include_candidates`] yields for the build target's own
/// architecture, never all of `targets/*`), then checks the version floor.
/// Returns the version and the include directory that contains `cuda.h`.
fn validate_cuda_toolkit(cuda_toolkit: &Path) -> Result<(u32, PathBuf), String> {
    if !cuda_toolkit.is_dir() {
        return Err(format!("{} is not a directory", cuda_toolkit.display()));
    }

    let candidates = build_include_candidates(cuda_toolkit);
    let Some(include_dir) = select_include_dir(&candidates) else {
        let probed: Vec<String> = candidates
            .iter()
            .map(|dir| format!("    {}", dir.join("cuda.h").display()))
            .collect();
        return Err(format!(
            "{} does not contain cuda.h. Probed:\n{}",
            cuda_toolkit.display(),
            probed.join("\n")
        ));
    };

    let cuda_h = include_dir.join("cuda.h");
    let version = cuda_version_from_header(&cuda_h).map_err(|error| error.to_string())?;
    if version < MIN_CUDA_VERSION {
        return Err(format!(
            "CUDA toolkit {} is too old. The CUDA host-side crates require CUDA 13.0+ (the Tile compiler needs 13.2+)",
            format_cuda_version(version)
        ));
    }

    Ok((version, include_dir.clone()))
}

fn cuda_version_from_header(cuda_h: &Path) -> Result<u32, Box<dyn Error>> {
    let source = fs::read_to_string(cuda_h)?;
    source
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            match (parts.next(), parts.next(), parts.next()) {
                (Some("#define"), Some("CUDA_VERSION"), Some(version)) => version.parse().ok(),
                _ => None,
            }
        })
        .ok_or_else(|| {
            format!(
                "could not find CUDA_VERSION in {}. Set CUDA_TOOLKIT_PATH or CUDA_HOME to a CUDA 13.0+ toolkit directory.",
                cuda_h.display()
            )
            .into()
        })
}

fn format_cuda_version(version: u32) -> String {
    format!("{}.{}", version / 1000, (version % 1000) / 10)
}

fn setup_diagnostics_enabled() -> bool {
    env::var(SETUP_DIAGNOSTICS_ENV)
        .map(|value| {
            matches!(
                value.as_str(),
                "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"
            )
        })
        .unwrap_or(false)
}

fn emit_setup_diagnostic(args: std::fmt::Arguments<'_>) {
    if setup_diagnostics_enabled() {
        println!("cargo:warning={args}");
    }
}

// The toolkit's Doxygen comments contain array subscripts and bare URLs.
// Preserve them in rustdoc without interpreting subscripts as Rust links.
#[derive(Debug)]
struct ToolkitCallbacks;

impl bindgen::callbacks::ParseCallbacks for ToolkitCallbacks {
    #[cfg(feature = "cupti")]
    fn item_name(&self, item: bindgen::callbacks::ItemInfo<'_>) -> Option<String> {
        item.name
            .strip_prefix("cuda_bindings_size_")
            .map(str::to_owned)
    }

    fn process_comment(&self, comment: &str) -> Option<String> {
        let mut doc = String::with_capacity(comment.len());
        for word in comment.split_inclusive(char::is_whitespace) {
            if word.starts_with("https://") {
                let url = word.trim_end().trim_end_matches(['.', ',', ')']);
                doc.push_str(&format!("<{url}>"));
                doc.push_str(&word[url.len()..]);
            } else {
                doc.push_str(&word.replace('[', r"\["));
            }
        }
        // Doxygen placeholders and unclosed list items are not valid rustdoc HTML.
        Some(
            doc.replace("<subscriberName>", "`<subscriberName>`")
                .replace("<delimiter>", "`<delimiter>`")
                .replace("<li>", "- ")
                .replace("<ul>", "")
                .replace("</ul>", ""),
        )
    }
}

#[cfg(feature = "nvtx")]
fn generate_nvtx(toolkit: &ResolvedToolkit, out_dir: &Path) -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=src/nvtx.c");
    cc::Build::new()
        .include(&toolkit.include_dir)
        .file("src/nvtx.c")
        .compile("cuda_bindings_nvtx");
    if env::var("CARGO_CFG_TARGET_OS")? == "linux" {
        println!("cargo:rustc-link-lib=dl");
    }
    bindgen_builder(toolkit)
        .header_contents("nvtx_wrapper.h", NVTX_HEADER)
        .allowlist_function("^nvtx.*")
        .with_codegen_config(CodegenConfig::FUNCTIONS)
        .generate()?
        .write_to_file(out_dir.join("nvtx_api.rs"))?;
    Ok(())
}

// CUPTI uses offsetof(last field) + sizeof(last field), excluding tail
// padding. Let Clang evaluate the installed headers' size macros for the target.
#[cfg(feature = "cupti")]
fn cupti_sizes(toolkit: &ResolvedToolkit) -> Result<String, Box<dyn Error>> {
    let mut names = std::collections::BTreeSet::new();
    for file in fs::read_dir(&toolkit.include_dir)? {
        let path = file?.path();
        let Some(header) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !header.starts_with("cupti_") || !header.ends_with(".h") {
            continue;
        }
        for line in fs::read_to_string(path)?.lines() {
            let mut words = line.split_whitespace();
            if let (Some("#define"), Some(name)) = (words.next(), words.next()) {
                if name.starts_with("CUpti_")
                    && (name.ends_with("_STRUCT_SIZE") || name.ends_with("ParamsSize"))
                {
                    names.insert(name.to_owned());
                }
            }
        }
    }
    let mut header = String::new();
    for name in names {
        header.push_str(&format!(
            "#ifdef {name}\n\
             static const size_t cuda_bindings_size_{name} = {name};\n\
             #endif\n"
        ));
    }
    Ok(header)
}

fn generate_type_bindings(toolkit: &ResolvedToolkit, out_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut builder = bindgen_builder(toolkit);
    for spec in API_SPECS {
        builder = builder.header_contents(spec.virtual_header, spec.header_contents);
    }
    #[cfg(feature = "cupti")]
    let builder = builder.header_contents("cupti_sizes.h", &cupti_sizes(toolkit)?);
    #[cfg(feature = "nvtx")]
    let builder = builder.header_contents("nvtx_wrapper.h", NVTX_HEADER);
    // glibc math.h exposes these as both macros and enum variants via cuBLAS.
    // cuBLASLt accepts FILE only by pointer. Keep glibc's private bitfields opaque.
    let bindings = builder
        .parse_callbacks(Box::new(ToolkitCallbacks))
        .opaque_type("_IO_FILE")
        .blocklist_var("M_.*")
        .blocklist_var("FP_(NAN|INFINITE|ZERO|SUBNORMAL|NORMAL)")
        .blocklist_function(".*")
        .generate()?;
    let source = bindings.to_string();
    emit_layout_cfgs(&source);
    // On Windows MSVC target, Clang defaults all C enums to signed c_int, whereas
    // on Linux Clang maps enums with only positive values to unsigned c_uint.
    // Standardize non-negative CUDA enums to unsigned c_uint for cross-platform consistency.
    let positive_enums = [
        "CUstream_flags_enum",
        "CUlaunchAttributeID_enum",
        "CUctx_flags_enum",
        "CUevent_flags_enum",
        "CUevent_wait_flags_enum",
        "cudaError_enum",
        "CUdevice_attribute_enum",
        "CUfunction_attribute_enum",
        "CUjit_option_enum",
    ];
    let source = source
        .lines()
        .map(|line| {
            for enum_name in &positive_enums {
                let target = format!("pub type {enum_name} = ::std::os::raw::c_int;");
                if line == target {
                    return format!("pub type {enum_name} = ::core::ffi::c_uint;");
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    #[cfg(feature = "cutensor")]
    let source = bind_cutensor_data(source)?;
    fs::write(out_dir.join("types.rs"), source)?;
    Ok(())
}

// Bindgen emits both header-defined data type aliases and exported descriptor
// pointers as extern statics. Neither can be linked directly in a dynamic build.
#[cfg(feature = "cutensor")]
fn bind_cutensor_data(mut source: String) -> syn::Result<String> {
    use syn::spanned::Spanned;

    // Replace only affected extern blocks, working backwards to keep byte
    // offsets valid and preserve bindgen's formatting of unrelated headers.
    for item in syn::parse_file(&source)?.items.into_iter().rev() {
        let Item::ForeignMod(mut block) = item else {
            continue;
        };
        let range = block.span().byte_range();
        let mut bindings = TokenStream::new();
        block.items.retain(|item| {
            let syn::ForeignItem::Static(var) = item else { return true };
            let ident = &var.ident;
            let name = ident.to_string();
            let attrs = &var.attrs;
            let ty = &var.ty;
            if name.starts_with("CUTENSOR_COMPUTE_DESC_") {
                bindings.extend(quote! {
                    #(#attrs)*
                    /// Returns null if the library or this descriptor is unavailable.
                    pub fn #ident() -> #ty {
                        unsafe { dyn_load::cutensor_descriptor(concat!(stringify!(#ident), "\0").as_bytes()) }
                    }
                });
            } else if name.starts_with("CUTENSOR_R_") || name.starts_with("CUTENSOR_C_") {
                let cuda = format_ident!("cudaDataType_t_CUDA_{}", &name["CUTENSOR_".len()..]);
                bindings.extend(quote! { #(#attrs)* pub const #ident: #ty = #cuda; });
            } else {
                return true;
            }
            false
        });
        if !bindings.is_empty() {
            if !block.items.is_empty() {
                bindings.extend(quote!(#block));
            }
            source.replace_range(range, &prettyplease::unparse(&syn::parse2(bindings)?));
        }
    }
    Ok(source)
}

// Detect whether bindgen wrapped `CUmemLocation_st::id` in an anonymous union (e.g. CUDA 13.2+)
// or left it as a plain `int` (e.g. 13.0/13.1), so the helper in lib.rs can pick the right access path.
fn emit_layout_cfgs(generated_source: &str) {
    println!("cargo:rustc-check-cfg=cfg(cu_mem_location_anon_union)");
    if cu_mem_location_uses_anon_union(generated_source) {
        println!("cargo:rustc-cfg=cu_mem_location_anon_union");
    }
}

fn cu_mem_location_uses_anon_union(generated_source: &str) -> bool {
    let Ok(file) = syn::parse_file(generated_source) else {
        return false;
    };
    file.items.iter().any(|item| match item {
        Item::Struct(item_struct) if item_struct.ident == "CUmemLocation_st" => {
            let Fields::Named(fields) = &item_struct.fields else {
                return false;
            };
            fields
                .named
                .iter()
                .any(|f| f.ident.as_ref().is_some_and(|i| i == "__bindgen_anon_1"))
        }
        _ => false,
    })
}

fn generate_dynamic_api(
    toolkit: &ResolvedToolkit,
    out_dir: &Path,
    spec: &ApiSpec,
) -> Result<(), Box<dyn Error>> {
    let bindings = bindgen_builder(toolkit)
        .header_contents(spec.virtual_header, spec.header_contents)
        .dynamic_library_name(spec.api_type)
        .dynamic_link_require_all(false)
        .allowlist_function(spec.function_pattern)
        // CUDA 13 headers declare these entry points but the shared libraries
        // do not export them. Keep the same exclusions as cudarc.
        .blocklist_function("cusolverDnLogger.*")
        .blocklist_function("cusparseXgebsr2csr")
        .blocklist_function(
            "cusparse[CDSZ](bsric02|bsrilu02|bsrsm2|bsrsv2|csr2gebsr|csric02|csrilu02|gebsr2gebsc|gebsr2gebsr)_bufferSizeExt",
        )
        .with_codegen_config(CodegenConfig::FUNCTIONS)
        .generate()?;

    let generated_source = bindings.to_string();
    fs::write(out_dir.join(spec.generated_api), &generated_source)?;
    generate_shims_from_generated_api(&generated_source, out_dir.join(spec.generated_shims), spec)?;
    Ok(())
}

fn bindgen_builder(toolkit: &ResolvedToolkit) -> bindgen::Builder {
    bindgen::builder()
        .clang_arg(format!("-I{}", toolkit.include_dir.display()))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
}

fn generate_shims_from_generated_api(
    generated_source: &str,
    output_path: impl AsRef<Path>,
    spec: &ApiSpec,
) -> Result<(), Box<dyn Error>> {
    let file = syn::parse_file(generated_source)?;
    let item_struct = find_api_struct(&file, spec.api_type).ok_or_else(|| {
        format!(
            "no generated struct found for {} in {}",
            spec.api_type, spec.generated_api
        )
    })?;

    let loader_fn = format_ident!("{}", spec.loader_fn);
    let not_loaded_expr = syn::parse_str::<Expr>(spec.not_loaded_expr)?;
    let missing_symbol_expr = syn::parse_str::<Expr>(spec.missing_symbol_expr)?;
    let shims = generate_field_shims(
        item_struct,
        &loader_fn,
        &not_loaded_expr,
        &missing_symbol_expr,
    );
    let shim_file = syn::parse2::<File>(quote!(#shims))?;

    fs::write(output_path, prettyplease::unparse(&shim_file))?;
    Ok(())
}

fn find_api_struct<'a>(file: &'a File, api_type: &str) -> Option<&'a ItemStruct> {
    file.items.iter().find_map(|item| match item {
        Item::Struct(item_struct) if item_struct.ident == api_type => Some(item_struct),
        _ => None,
    })
}

fn generate_field_shims(
    item_struct: &ItemStruct,
    loader_fn: &proc_macro2::Ident,
    not_loaded_expr: &Expr,
    missing_symbol_expr: &Expr,
) -> TokenStream {
    let Fields::Named(fields) = &item_struct.fields else {
        return TokenStream::new();
    };

    let shim_fns = fields.named.iter().filter_map(|field| {
        let field_name = field.ident.as_ref()?;
        let bare_fn = result_bare_fn(&field.ty)?;
        let args = bare_fn
            .inputs
            .iter()
            .enumerate()
            .map(|(index, arg)| {
                let name = arg
                    .name
                    .as_ref()
                    .map(|(ident, _)| ident.clone())
                    .unwrap_or_else(|| format_ident!("arg_{index}"));
                let ty = &arg.ty;
                (name.clone(), quote!(#name: #ty))
            })
            .collect::<Vec<_>>();
        let arg_names = args.iter().map(|(name, _)| name).collect::<Vec<_>>();
        let arg_defs = args.iter().map(|(_, def)| def).collect::<Vec<_>>();
        let ret = match &bare_fn.output {
            ReturnType::Default => quote!(),
            ReturnType::Type(_, ty) => quote!(-> #ty),
        };

        // Only status-returning APIs can report loader failures directly.
        let fallback = match &bare_fn.output {
            ReturnType::Default => Some(quote!()),
            ReturnType::Type(_, ty) => match ty.as_ref() {
                Type::Ptr(_) => Some(quote!(::core::ptr::null())),
                // CUDA library version queries return size_t, not an API status.
                Type::Path(path) if path.path.is_ident("usize") => Some(quote!(0)),
                _ => match field_name.to_string().as_str() {
                    "cuFileUseCount" => Some(quote!(-1)),
                    // These getters return enum values directly. Zero and the
                    // cuSPARSE error codes can both be valid descriptor values.
                    "cusparseGetMatDiagType"
                    | "cusparseGetMatFillMode"
                    | "cusparseGetMatIndexBase"
                    | "cusparseGetMatType" => Some(quote!(!0)),
                    "cublasLtDisableCpuInstructionsSetMask" => Some(quote!(0)),
                    "cudaCreateChannelDesc" => Some(quote!(cudaChannelFormatDesc {
                        x: 0,
                        y: 0,
                        z: 0,
                        w: 0,
                        f: cudaChannelFormatKind_cudaChannelFormatKindNone
                    })),
                    _ => None,
                },
            },
        };
        // cuFile byte counts encode the negative CUfileOpError directly.
        let io_error = |err: &Expr| quote!(-((#err).err as isize));
        let (not_loaded_expr, missing_symbol_expr) = match field_name.to_string().as_str() {
            "cuFileRead" | "cuFileWrite" | "cuFileReadv" | "cuFileWritev" => {
                (io_error(not_loaded_expr), io_error(missing_symbol_expr))
            }
            _ => (quote!(#not_loaded_expr), quote!(#missing_symbol_expr)),
        };
        let not_loaded_expr = fallback.clone().unwrap_or(not_loaded_expr);
        let missing_symbol_expr = fallback.unwrap_or(missing_symbol_expr);

        // `extern "C"` so a wrapper item coerces to a C function pointer,
        // matching cuda-oxide's original bindings surface (deliberately not
        // "C-unwind": that is a different fn-pointer type and breaks the
        // coercion). Unwinding out of extern "C" aborts, so these bodies
        // must be panic-free on both failure paths.
        Some(quote! {
            #[allow(non_snake_case)]
            #[allow(clippy::missing_safety_doc)]
            #[allow(clippy::too_many_arguments)]
            #[allow(clippy::missing_inline_in_public_items)]
            #[inline]
            pub unsafe extern "C" fn #field_name(#(#arg_defs),*) #ret {
                let Ok(api) = #loader_fn() else { return #not_loaded_expr };
                let Ok(loaded_fn) = &api.#field_name else { return #missing_symbol_expr };
                unsafe { (*loaded_fn)(#(#arg_names),*) }
            }
        })
    });

    quote! {
        #(#shim_fns)*
    }
}

fn result_bare_fn(ty: &Type) -> Option<&TypeBareFn> {
    let Type::Path(type_path) = ty else {
        return None;
    };
    let segment = type_path.path.segments.last()?;
    if segment.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    let Some(GenericArgument::Type(Type::BareFn(bare_fn))) = args.args.first() else {
        return None;
    };
    Some(bare_fn)
}
