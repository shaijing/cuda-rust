// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the optional libraries without requiring a GPU or a CUDA context.

#[cfg(feature = "profiler")]
#[test]
fn driver_profiler_signatures() {
    use cuda_bindings::*;
    use std::ffi::c_char;
    let _: unsafe extern "C" fn(*const c_char, *const c_char, CUoutput_mode) -> CUresult =
        cuProfilerInitialize;
    let _: unsafe extern "C" fn() -> CUresult = cuProfilerStart;
    let _: unsafe extern "C" fn() -> CUresult = cuProfilerStop;
}

#[cfg(feature = "nvrtc")]
#[test]
fn nvrtc_version() {
    use cuda_bindings::*;
    let (mut major, mut minor) = (0, 0);
    let status = unsafe { nvrtcVersion(&mut major, &mut minor) };
    assert_eq!(is_nvrtc_available(), nvrtc_load_error().is_none());
    if is_nvrtc_available() {
        assert_eq!(status, nvrtcResult_NVRTC_SUCCESS);
        assert!(major > 0);
        assert!(!unsafe { nvrtcGetErrorString(status) }.is_null());
    } else {
        assert_eq!(status, nvrtcResult_NVRTC_ERROR_INTERNAL_ERROR);
        assert!(unsafe { nvrtcGetErrorString(status) }.is_null());
    }
}

#[cfg(feature = "cublas")]
#[test]
fn cublas_version() {
    use cuda_bindings::*;
    assert_eq!(is_cublas_available(), cublas_load_error().is_none());
    assert_eq!(
        unsafe { cublasGetCudartVersion() } > 0,
        is_cublas_available()
    );
    let _: unsafe extern "C" fn(*mut cublasHandle_t) -> cublasStatus_t = cublasCreate_v2;
}

#[cfg(feature = "cublaslt")]
#[test]
fn cublaslt_version() {
    use cuda_bindings::*;
    assert_eq!(is_cublaslt_available(), cublaslt_load_error().is_none());
    assert_eq!(unsafe { cublasLtGetVersion() } > 0, is_cublaslt_available());
    let _: unsafe extern "C" fn(*mut cublasLtHandle_t) -> cublasStatus_t = cublasLtCreate;
}

#[cfg(feature = "runtime")]
#[test]
fn runtime_version_and_channel_descriptor() {
    use cuda_bindings::*;
    assert_eq!(is_runtime_available(), runtime_load_error().is_none());
    let mut version = 0;
    let status = unsafe { cudaRuntimeGetVersion(&mut version) };
    let kind = cudaChannelFormatKind_cudaChannelFormatKindFloat;
    let desc = unsafe { cudaCreateChannelDesc(32, 0, 0, 0, kind) };
    if is_runtime_available() {
        assert_eq!(status, cudaError_cudaSuccess);
        assert!(version > 0);
        assert_eq!((desc.x, desc.f), (32, kind));
    } else {
        assert_eq!(status, cudaError_cudaErrorSharedObjectInitFailed);
        assert_eq!(
            (desc.x, desc.f),
            (0, cudaChannelFormatKind_cudaChannelFormatKindNone)
        );
    }
}

#[cfg(feature = "cudnn")]
#[test]
fn cudnn_version_and_backend() {
    use cuda_bindings::*;
    let _: unsafe extern "C" fn(
        cudnnBackendDescriptorType_t,
        *mut cudnnBackendDescriptor_t,
    ) -> cudnnStatus_t = cudnnBackendCreateDescriptor;
    let mut major = 0;
    let status = unsafe { cudnnGetProperty(libraryPropertyType_t_MAJOR_VERSION, &mut major) };
    let version = unsafe { cudnnGetVersion() };
    let message = unsafe { cudnnGetErrorString(status) };
    assert_eq!(is_cudnn_available(), cudnn_load_error().is_none());
    if is_cudnn_available() {
        assert_eq!(status, cudnnStatus_t_CUDNN_STATUS_SUCCESS);
        assert!(major > 0 && version > 0);
        assert!(!message.is_null());
    } else {
        assert_eq!(status, cudnnStatus_t_CUDNN_STATUS_NOT_INITIALIZED);
        assert_eq!(version, 0);
        assert!(message.is_null());
    }
}

#[cfg(feature = "nccl")]
#[test]
fn nccl_version_and_error_string() {
    use cuda_bindings::*;
    let mut version = 0;
    let status = unsafe { ncclGetVersion(&mut version) };
    let message = unsafe { ncclGetErrorString(status) };
    assert_eq!(is_nccl_available(), nccl_load_error().is_none());
    if is_nccl_available() {
        assert_eq!(status, ncclResult_t_ncclSuccess);
        assert!(version > 0);
        assert!(!message.is_null());
    } else {
        assert_eq!(status, ncclResult_t_ncclSystemError);
        assert!(message.is_null());
    }
}

#[cfg(feature = "cufft")]
#[test]
fn cufft_version() {
    use cuda_bindings::*;
    let mut version = 0;
    let status = unsafe { cufftGetVersion(&mut version) };
    assert_eq!(is_cufft_available(), cufft_load_error().is_none());
    if is_cufft_available() {
        assert_eq!(status, cufftResult_t_CUFFT_SUCCESS);
        assert!(version > 0);
    } else {
        assert_eq!(status, cufftResult_t_CUFFT_SETUP_FAILED);
    }
}

#[cfg(feature = "cusparse")]
#[test]
fn cusparse_property_and_descriptor() {
    use cuda_bindings::*;
    let mut major = 0;
    let status = unsafe { cusparseGetProperty(libraryPropertyType_t_MAJOR_VERSION, &mut major) };
    assert_eq!(is_cusparse_available(), cusparse_load_error().is_none());
    if is_cusparse_available() {
        assert_eq!(status, cusparseStatus_t_CUSPARSE_STATUS_SUCCESS);
        assert!(major > 0);
        let mut desc = std::ptr::null_mut();
        unsafe {
            assert_eq!(cusparseCreateMatDescr(&mut desc), 0);
            assert_eq!(
                cusparseGetMatType(desc),
                cusparseMatrixType_t_CUSPARSE_MATRIX_TYPE_GENERAL
            );
            assert_eq!(cusparseDestroyMatDescr(desc), 0);
        }
    } else {
        assert_eq!(status, cusparseStatus_t_CUSPARSE_STATUS_NOT_INITIALIZED);
        // The cached load failure prevents dispatch to the native getter.
        assert_eq!(unsafe { cusparseGetMatType(std::ptr::null_mut()) }, !0);
        assert!(unsafe { cusparseGetErrorString(status) }.is_null());
    }
}

#[cfg(feature = "cusolver")]
#[test]
fn cusolver_version() {
    use cuda_bindings::*;
    let mut version = 0;
    let status = unsafe { cusolverGetVersion(&mut version) };
    assert_eq!(is_cusolver_available(), cusolver_load_error().is_none());
    if is_cusolver_available() {
        assert_eq!(status, cusolverStatus_t_CUSOLVER_STATUS_SUCCESS);
        assert!(version > 0);
    } else {
        assert_eq!(status, cusolverStatus_t_CUSOLVER_STATUS_NOT_INITIALIZED);
    }
}

#[cfg(feature = "cusolvermg")]
#[test]
fn cusolvermg_handle_api() {
    use cuda_bindings::*;
    let _: unsafe extern "C" fn(*mut cusolverMgHandle_t) -> cusolverStatus_t = cusolverMgCreate;
    let _: unsafe extern "C" fn(cusolverMgHandle_t) -> cusolverStatus_t = cusolverMgDestroy;
    assert_eq!(is_cusolvermg_available(), cusolvermg_load_error().is_none());
    if !is_cusolvermg_available() {
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            unsafe { cusolverMgCreate(&mut handle) },
            cusolverStatus_t_CUSOLVER_STATUS_NOT_INITIALIZED
        );
    }
}

#[cfg(feature = "cutensor")]
#[test]
fn cutensor_version_and_compute_descriptor() {
    use cuda_bindings::*;
    assert_eq!(is_cutensor_available(), cutensor_load_error().is_none());
    assert_eq!(CUTENSOR_R_32F, cudaDataType_t_CUDA_R_32F);
    assert_eq!(unsafe { cutensorGetVersion() } > 0, is_cutensor_available());
    assert_eq!(
        !CUTENSOR_COMPUTE_DESC_32F().is_null(),
        is_cutensor_available()
    );
}

#[cfg(feature = "nvtx")]
#[test]
fn nvtx_marks_and_ranges() {
    use cuda_bindings::*;
    let label = c"cuda-bindings NVTX range";
    unsafe {
        nvtxInitialize(std::ptr::null());
        let push = nvtxRangePushA(label.as_ptr());
        nvtxMarkA(c"cuda-bindings NVTX marker".as_ptr());
        let pop = nvtxRangePop();
        // Without an attached tool NVTX does not track the range stack.
        assert_eq!(push, pop);
    }
}

#[cfg(feature = "cupti")]
#[test]
fn cupti_version_and_parameter_size() {
    use cuda_bindings::*;
    // The ABI size ends at the last field, excluding any trailing padding.
    assert_eq!(
        CUpti_Device_GetChipName_Params_STRUCT_SIZE,
        std::mem::offset_of!(CUpti_Device_GetChipName_Params, pChipName)
            + size_of::<*const std::ffi::c_char>()
    );
    let mut version = 0;
    let status = unsafe { cuptiGetVersion(&mut version) };
    assert_eq!(is_cupti_available(), cupti_load_error().is_none());
    if is_cupti_available() {
        assert_eq!(status, CUptiResult_CUPTI_SUCCESS);
        assert!(version > 0);
    } else {
        assert_eq!(status, CUptiResult_CUPTI_ERROR_NOT_INITIALIZED);
    }
}

#[cfg(feature = "cufile")]
#[test]
fn cufile_version_and_io_errors() {
    use cuda_bindings::*;
    let mut version = 0;
    let status = unsafe { cuFileGetVersion(&mut version) };
    assert_eq!(is_cufile_available(), cufile_load_error().is_none());
    if is_cufile_available() {
        assert_eq!(status.err, CUfileOpError_CU_FILE_SUCCESS);
        assert!(version > 0);
    } else {
        assert_eq!(status.err, CUfileOpError_CU_FILE_DRIVER_NOT_INITIALIZED);
        assert_eq!(status.cu_err, 0);
        // A cached failure returns before dispatching to the native function.
        let bytes = unsafe { cuFileRead(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0, 0) };
        assert_eq!(bytes, -(status.err as isize));
        assert_eq!(unsafe { cuFileUseCount() }, -1);
    }
}
