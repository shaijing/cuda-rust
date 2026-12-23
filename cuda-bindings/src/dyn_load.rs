// SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime loading policy for CUDA libraries.
//!
//! Bindgen-generated wrappers own the ABI surface and function signatures.
//! This module only chooses library names, caches the generated wrappers, and
//! exposes the stable flat free-function API used throughout the workspace.

use std::sync::OnceLock;

#[allow(unused_imports)]
use crate::*;

type GeneratedCudaDriverApi = crate::generated_cuda::CudaDriverApi;
type GeneratedCurandApi = crate::generated_curand::CurandApi;

#[derive(Debug)]
pub enum DynLoadError {
    LoadFailed {
        names: &'static [&'static str],
        source: libloading::Error,
    },
    RuntimeTooOld {
        compile_version: u32,
        runtime_version: u32,
    },
}

impl std::fmt::Display for DynLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DynLoadError::LoadFailed { names, source } => {
                write!(f, "failed to load any of {names:?}: {source}")
            }
            DynLoadError::RuntimeTooOld {
                compile_version,
                runtime_version,
            } => {
                write!(
                    f,
                    "CUDA driver too old: built against {}.{} but runtime is {}.{}",
                    compile_version / 1000,
                    (compile_version % 1000) / 10,
                    runtime_version / 1000,
                    (runtime_version % 1000) / 10,
                )
            }
        }
    }
}

impl std::error::Error for DynLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DynLoadError::LoadFailed { source, .. } => Some(source),
            DynLoadError::RuntimeTooOld { .. } => None,
        }
    }
}

#[cfg(target_os = "linux")]
const CUDA_LIB_NAMES: &[&str] = &[
    "libcuda.so.1",
    "/usr/lib/wsl/lib/libcuda.so.1",
    "libcuda.so",
    "/usr/lib/wsl/lib/libcuda.so",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
];
#[cfg(target_os = "macos")]
const CUDA_LIB_NAMES: &[&str] = &["libcuda.dylib"];
#[cfg(target_os = "windows")]
const CUDA_LIB_NAMES: &[&str] = &["nvcuda.dll"];
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
const CUDA_LIB_NAMES: &[&str] = &["libcuda.so"];

#[cfg(target_os = "linux")]
const CURAND_LIB_NAMES: &[&str] = &["libcurand.so.10", "libcurand.so"];
#[cfg(target_os = "macos")]
const CURAND_LIB_NAMES: &[&str] = &["libcurand.dylib"];
#[cfg(target_os = "windows")]
const CURAND_LIB_NAMES: &[&str] = &["curand64_10.dll"];
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
const CURAND_LIB_NAMES: &[&str] = &["libcurand.so"];

// The generated shims are `extern "C"`, so nothing reachable from them may
// panic (unwinding out of extern "C" aborts). `load_api`'s expect below is
// reachable from every shim; these make its precondition a compile-time
// fact rather than a runtime hope.
const _: () = assert!(!CUDA_LIB_NAMES.is_empty());
const _: () = assert!(!CURAND_LIB_NAMES.is_empty());

trait GeneratedApi: Sized {
    unsafe fn open(path: &str) -> Result<Self, libloading::Error>;
}

impl GeneratedApi for GeneratedCudaDriverApi {
    unsafe fn open(path: &str) -> Result<Self, libloading::Error> {
        unsafe { Self::new(path) }
    }
}

impl GeneratedApi for GeneratedCurandApi {
    unsafe fn open(path: &str) -> Result<Self, libloading::Error> {
        unsafe { Self::new(path) }
    }
}

fn load_api<T: GeneratedApi>(names: &'static [&'static str]) -> Result<T, DynLoadError> {
    let mut last_error = None;
    for &name in names {
        match unsafe { T::open(name) } {
            Ok(api) => return Ok(api),
            Err(error) => last_error = Some(error),
        }
    }

    Err(DynLoadError::LoadFailed {
        names,
        source: last_error.expect("library candidate lists must be non-empty"),
    })
}

fn cached_api<T: GeneratedApi>(
    slot: &'static OnceLock<Result<T, DynLoadError>>,
    names: &'static [&'static str],
) -> Result<&'static T, &'static DynLoadError> {
    slot.get_or_init(|| load_api::<T>(names)).as_ref()
}

static CUDA_DRIVER: OnceLock<Result<GeneratedCudaDriverApi, DynLoadError>> = OnceLock::new();
static CURAND: OnceLock<Result<GeneratedCurandApi, DynLoadError>> = OnceLock::new();

fn load_and_verify_cuda_driver() -> Result<GeneratedCudaDriverApi, DynLoadError> {
    let api = load_api::<GeneratedCudaDriverApi>(CUDA_LIB_NAMES)?;

    // Since CUDA 11, minor-version compatibility allows newer toolkits on
    // older same-major drivers, so only reject on a major-version mismatch.
    // https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
    if let Ok(get_version) = &api.cuDriverGetVersion {
        let mut runtime_version: std::ffi::c_int = 0;
        if unsafe { get_version(&mut runtime_version) } == 0 {
            let compile_major = crate::CUDA_VERSION / 1000;
            let runtime_major = (runtime_version as u32) / 1000;
            if runtime_major < compile_major {
                return Err(DynLoadError::RuntimeTooOld {
                    compile_version: crate::CUDA_VERSION,
                    runtime_version: runtime_version as u32,
                });
            }
        }
    }

    Ok(api)
}

fn cuda_driver() -> Result<&'static GeneratedCudaDriverApi, &'static DynLoadError> {
    CUDA_DRIVER
        .get_or_init(load_and_verify_cuda_driver)
        .as_ref()
}

fn curand_api() -> Result<&'static GeneratedCurandApi, &'static DynLoadError> {
    cached_api(&CURAND, CURAND_LIB_NAMES)
}

pub fn is_cuda_driver_available() -> bool {
    cuda_driver().is_ok()
}

pub fn cuda_driver_load_error() -> Option<&'static DynLoadError> {
    cuda_driver().err()
}

pub fn is_curand_available() -> bool {
    curand_api().is_ok()
}

pub fn curand_load_error() -> Option<&'static DynLoadError> {
    curand_api().err()
}

include!(concat!(env!("OUT_DIR"), "/cuda_driver_shims.rs"));
include!(concat!(env!("OUT_DIR"), "/curand_shims.rs"));

// Keep each library independent. A missing optional library must not prevent
// any of the other APIs from loading.
#[allow(unused_macros)]
macro_rules! toolkit_api {
    ($module:ident, $api:ident, $loader:ident, $available:ident, $error:ident,
     $lib:literal, $major:literal, $dll:literal $(, $extra:item)?) => {
        #[allow(dead_code)]
        mod $module {
            use super::*;
            include!(concat!(
                env!("OUT_DIR"),
                "/",
                stringify!($module),
                "_api.rs"
            ));
            $($extra)?
        }

        impl GeneratedApi for $module::$api {
            unsafe fn open(path: &str) -> Result<Self, libloading::Error> {
                unsafe { Self::new(path) }
            }
        }

        fn $loader() -> Result<&'static $module::$api, &'static DynLoadError> {
            static SLOT: OnceLock<Result<$module::$api, DynLoadError>> = OnceLock::new();
            #[cfg(target_os = "windows")]
            const NAMES: &[&str] = &[$dll];
            #[cfg(target_os = "macos")]
            const NAMES: &[&str] = &[concat!("lib", $lib, ".dylib")];
            #[cfg(not(any(target_os = "windows", target_os = "macos")))]
            const NAMES: &[&str] = &[
                concat!("lib", $lib, ".so.", $major),
                concat!("lib", $lib, ".so"),
            ];
            const _: () = assert!(!NAMES.is_empty());
            cached_api(&SLOT, NAMES)
        }

        pub fn $available() -> bool {
            $loader().is_ok()
        }

        pub fn $error() -> Option<&'static DynLoadError> {
            $loader().err()
        }

        include!(concat!(
            env!("OUT_DIR"),
            "/",
            stringify!($module),
            "_shims.rs"
        ));
    };
}

#[cfg(feature = "nvrtc")]
toolkit_api!(
    nvrtc,
    NvrtcApi,
    nvrtc_api,
    is_nvrtc_available,
    nvrtc_load_error,
    "nvrtc",
    13,
    "nvrtc64_130_0.dll"
);

#[cfg(feature = "cublas")]
toolkit_api!(
    cublas,
    CublasApi,
    cublas_api,
    is_cublas_available,
    cublas_load_error,
    "cublas",
    13,
    "cublas64_13.dll"
);

#[cfg(feature = "cublaslt")]
toolkit_api!(
    cublaslt,
    CublasLtApi,
    cublaslt_api,
    is_cublaslt_available,
    cublaslt_load_error,
    "cublasLt",
    13,
    "cublasLt64_13.dll"
);

#[cfg(feature = "runtime")]
toolkit_api!(
    runtime,
    CudaRuntimeApi,
    runtime_api,
    is_runtime_available,
    runtime_load_error,
    "cudart",
    13,
    "cudart64_13.dll"
);

#[cfg(feature = "cudnn")]
toolkit_api!(
    cudnn,
    CudnnApi,
    cudnn_api,
    is_cudnn_available,
    cudnn_load_error,
    "cudnn",
    9,
    "cudnn64_9.dll"
);

#[cfg(feature = "nccl")]
toolkit_api!(
    nccl,
    NcclApi,
    nccl_api,
    is_nccl_available,
    nccl_load_error,
    "nccl",
    2,
    "nccl.dll"
);

#[cfg(feature = "cufft")]
toolkit_api!(
    cufft,
    CufftApi,
    cufft_api,
    is_cufft_available,
    cufft_load_error,
    "cufft",
    12,
    "cufft64_12.dll"
);

#[cfg(feature = "cusparse")]
toolkit_api!(
    cusparse,
    CusparseApi,
    cusparse_api,
    is_cusparse_available,
    cusparse_load_error,
    "cusparse",
    12,
    "cusparse64_12.dll"
);

#[cfg(feature = "cusolver")]
toolkit_api!(
    cusolver,
    CusolverApi,
    cusolver_api,
    is_cusolver_available,
    cusolver_load_error,
    "cusolver",
    12,
    "cusolver64_12.dll"
);

#[cfg(feature = "cusolvermg")]
toolkit_api!(
    cusolvermg,
    CusolverMgApi,
    cusolvermg_api,
    is_cusolvermg_available,
    cusolvermg_load_error,
    "cusolverMg",
    12,
    "cusolverMg64_12.dll"
);

#[cfg(feature = "cutensor")]
toolkit_api!(
    cutensor,
    CutensorApi,
    cutensor_api,
    is_cutensor_available,
    cutensor_load_error,
    "cutensor",
    2,
    "cutensor64_2.dll",
    // A data symbol points to the exported handle, not the descriptor itself.
    // The cached library keeps the descriptor alive for the process lifetime.
    pub(crate) unsafe fn cutensor_descriptor(name: &[u8]) -> cutensorComputeDescriptor_t {
        let Ok(api) = cutensor_api() else {
            return std::ptr::null_mut();
        };
        unsafe {
            api.__library
                .get::<*const cutensorComputeDescriptor_t>(name)
                .map(|symbol| **symbol)
                .unwrap_or(std::ptr::null_mut())
        }
    }
);

#[cfg(feature = "cutensor")]
pub(crate) use cutensor::cutensor_descriptor;

#[cfg(feature = "cupti")]
toolkit_api!(
    cupti,
    CuptiApi,
    cupti_api,
    is_cupti_available,
    cupti_load_error,
    "cupti",
    13,
    "cupti64_13.dll"
);

#[cfg(feature = "cufile")]
toolkit_api!(
    cufile,
    CufileApi,
    cufile_api,
    is_cufile_available,
    cufile_load_error,
    "cufile",
    0,
    "cufile.dll"
);
