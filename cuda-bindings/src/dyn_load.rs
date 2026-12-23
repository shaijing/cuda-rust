// SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime loading policy for CUDA libraries.
//!
//! Bindgen-generated wrappers own the ABI surface and function signatures.
//! This module uses the shared registry, caches the generated wrappers, and
//! exposes the stable flat free-function API used throughout the workspace.

use crate::loader::LibraryId;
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
    NvrtcVersionUnavailable,
    WheelMissing {
        soname: String,
    },
    WheelConflict {
        soname: String,
    },
    WheelLoadFailed {
        path: std::path::PathBuf,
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
            Self::NvrtcVersionUnavailable => {
                f.write_str("cannot determine NVRTC version for wheel builtins")
            }
            Self::WheelMissing { soname } => {
                write!(f, "{soname} not found in the configured wheel directories")
            }
            Self::WheelConflict { soname } => {
                write!(f, "loaded {soname} does not match the configured wheel")
            }
            Self::WheelLoadFailed { path, source } => {
                write!(f, "failed to load {}: {source}", path.display())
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
            Self::LoadFailed { source, .. } | Self::WheelLoadFailed { source, .. } => Some(source),
            Self::NvrtcVersionUnavailable
            | Self::RuntimeTooOld { .. }
            | Self::WheelMissing { .. }
            | Self::WheelConflict { .. } => None,
        }
    }
}

// Keep runtime-loaded dependencies alive alongside the bindgen handle.
// Failed loads drop all references acquired for the attempted API.
struct LoadedApi<T> {
    api: T,
    _dependencies: Vec<libloading::Library>,
}

fn load_api<T>(
    id: LibraryId,
    bind: unsafe fn(libloading::Library) -> Result<T, libloading::Error>,
) -> Result<LoadedApi<T>, DynLoadError> {
    let (library, dependencies) = id.open()?;
    // SAFETY: each call pairs the registry entry with the ABI generated from
    // that library's headers. Bindgen retains the selected handle in the API.
    let api = unsafe { bind(library) }.map_err(|source| DynLoadError::LoadFailed {
        names: id.candidates(),
        source,
    })?;
    Ok(LoadedApi {
        api,
        _dependencies: dependencies,
    })
}

static CUDA_DRIVER: OnceLock<Result<LoadedApi<GeneratedCudaDriverApi>, DynLoadError>> =
    OnceLock::new();
static CURAND: OnceLock<Result<LoadedApi<GeneratedCurandApi>, DynLoadError>> = OnceLock::new();

fn load_and_verify_cuda_driver() -> Result<LoadedApi<GeneratedCudaDriverApi>, DynLoadError> {
    let loaded = load_api(LibraryId::Driver, GeneratedCudaDriverApi::from_library)?;

    // Since CUDA 11, minor-version compatibility allows newer toolkits on
    // older same-major drivers, so only reject on a major-version mismatch.
    // https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
    if let Ok(get_version) = &loaded.api.cuDriverGetVersion {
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

    Ok(loaded)
}

fn cuda_driver() -> Result<&'static GeneratedCudaDriverApi, &'static DynLoadError> {
    CUDA_DRIVER
        .get_or_init(load_and_verify_cuda_driver)
        .as_ref()
        .map(|loaded| &loaded.api)
}

fn curand_api() -> Result<&'static GeneratedCurandApi, &'static DynLoadError> {
    CURAND
        .get_or_init(|| load_api(LibraryId::Curand, GeneratedCurandApi::from_library))
        .as_ref()
        .map(|loaded| &loaded.api)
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
     $id:ident $(, $extra:item)?) => {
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

        fn $loader() -> Result<&'static $module::$api, &'static DynLoadError> {
            static SLOT: OnceLock<Result<LoadedApi<$module::$api>, DynLoadError>> = OnceLock::new();
            SLOT.get_or_init(|| load_api(LibraryId::$id, $module::$api::from_library))
                .as_ref()
                .map(|loaded| &loaded.api)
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
    Nvrtc
);

#[cfg(feature = "cublas")]
toolkit_api!(
    cublas,
    CublasApi,
    cublas_api,
    is_cublas_available,
    cublas_load_error,
    Cublas
);

#[cfg(feature = "cublaslt")]
toolkit_api!(
    cublaslt,
    CublasLtApi,
    cublaslt_api,
    is_cublaslt_available,
    cublaslt_load_error,
    CublasLt
);

#[cfg(feature = "runtime")]
toolkit_api!(
    runtime,
    CudaRuntimeApi,
    runtime_api,
    is_runtime_available,
    runtime_load_error,
    Runtime
);

#[cfg(feature = "cudnn")]
toolkit_api!(
    cudnn,
    CudnnApi,
    cudnn_api,
    is_cudnn_available,
    cudnn_load_error,
    Cudnn
);

#[cfg(feature = "nccl")]
toolkit_api!(
    nccl,
    NcclApi,
    nccl_api,
    is_nccl_available,
    nccl_load_error,
    Nccl
);

#[cfg(feature = "cufft")]
toolkit_api!(
    cufft,
    CufftApi,
    cufft_api,
    is_cufft_available,
    cufft_load_error,
    Cufft
);

#[cfg(feature = "cusparse")]
toolkit_api!(
    cusparse,
    CusparseApi,
    cusparse_api,
    is_cusparse_available,
    cusparse_load_error,
    Cusparse
);

#[cfg(feature = "cusolver")]
toolkit_api!(
    cusolver,
    CusolverApi,
    cusolver_api,
    is_cusolver_available,
    cusolver_load_error,
    Cusolver
);

#[cfg(feature = "cusolvermg")]
toolkit_api!(
    cusolvermg,
    CusolverMgApi,
    cusolvermg_api,
    is_cusolvermg_available,
    cusolvermg_load_error,
    CusolverMg
);

#[cfg(feature = "cutensor")]
toolkit_api!(
    cutensor,
    CutensorApi,
    cutensor_api,
    is_cutensor_available,
    cutensor_load_error,
    Cutensor,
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
    Cupti
);

#[cfg(feature = "cufile")]
toolkit_api!(
    cufile,
    CufileApi,
    cufile_api,
    is_cufile_available,
    cufile_load_error,
    Cufile
);
