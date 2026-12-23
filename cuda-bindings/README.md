# cuda-bindings

Generated raw Rust FFI bindings to the CUDA toolkit libraries used by this workspace.

Use `cuda-core` for wrappers around these raw bindings.

# Notes

- The bindings are generated at build time from a CUDA 13.0+ toolkit.
- The toolkit root is the first set variable among `CUDA_TOOLKIT_PATH` and
  `CUDA_HOME`; when neither is set, the build searches the standard install
  locations (on Linux `/usr/local/cuda-13.3`, `/usr/local/cuda-13.2`,
  `/usr/local/cuda-13`, `/usr/local/cuda`; on Windows
  `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` and `v13.2`).
- Within the toolkit, both the standard `include/` layout and the
  redistributable `targets/<dir>/include/` layouts (Jetson/Tegra, sbsa,
  cross-builds, extracted redistributables) are probed for `cuda.h`.
  `CUDA_TOOLKIT_TARGET_DIR` names one `targets/` directory by hand, like
  nvcc's `-target-dir` flag; when set, that tree is the only candidate
  probed.
- Set `CUTILE_SETUP_DIAGNOSTICS=1` to print CUDA toolkit discovery decisions.

## Optional APIs

The driver and cuRAND are always enabled. Select additional headers and
functions with Cargo features. All functions are exported directly from
`cuda_bindings` as unsafe C ABI functions.

| Feature | Additional headers | Library | Availability check |
| --- | --- | --- | --- |
| `profiler` | `cudaProfiler.h` | CUDA driver | `is_cuda_driver_available()` |
| `nvrtc` | `nvrtc.h` | NVRTC | `is_nvrtc_available()` |
| `cublas` | `cublas_v2.h` | cuBLAS | `is_cublas_available()` |
| `cublaslt` | `cublasLt.h` | cuBLASLt | `is_cublaslt_available()` |
| `runtime` | `cuda_runtime_api.h`, `cuda_profiler_api.h` | CUDA Runtime | `is_runtime_available()` |
| `cudnn` | `cudnn.h`, `cudnn_backend.h` | cuDNN 9 | `is_cudnn_available()` |
| `nccl` | `nccl.h` | NCCL 2 | `is_nccl_available()` |
| `cufft` | `cufft.h` | cuFFT 12 | `is_cufft_available()` |
| `cusparse` | `cusparse.h` | cuSPARSE 12 | `is_cusparse_available()` |
| `cusolver` | `cusolverDn.h`, `cusolverSp.h`, `cusolverRf.h` | cuSOLVER 12 | `is_cusolver_available()` |
| `cusolvermg` | `cusolverMg.h` | cuSOLVERMg 12 | `is_cusolvermg_available()` |
| `cutensor` | `cutensor.h` | cuTENSOR 2 | `is_cutensor_available()` |
| `nvtx` | `nvtx3/nvToolsExt.h` | NVTX 3 | Built into the crate |
| `cupti` | `cupti.h` and CUPTI profiling and sampling headers | CUPTI 13 | `is_cupti_available()` |
| `cufile` | `cufile.h` | cuFile 0 (Linux) | `is_cufile_available()` |

For example, to compile and test the optional APIs without a GPU, run
`cargo test -p cuda-bindings --all-features --test toolkit_apis` from the
host workspace. Each feature requires the corresponding development headers
at build time. The set of functions follows the installed toolkit version.

cuDNN and NCCL are distributed separately from the CUDA toolkit. When
installed outside the standard search paths on Linux, set the include paths
for bindgen and the library paths for the dynamic loader. For example, with
both NVIDIA packages installed in the active Python environment, run

```bash
nvidia_dir=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
export BINDGEN_EXTRA_CLANG_ARGS="-I$nvidia_dir/cudnn/include -I$nvidia_dir/nccl/include ${BINDGEN_EXTRA_CLANG_ARGS:-}"
export LD_LIBRARY_PATH="$nvidia_dir/cudnn/lib:$nvidia_dir/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test -p cuda-bindings --features cudnn,nccl,cufft --test toolkit_apis
```

cuTENSOR is also a separate installation. For the `cutensor-cu13` Python
package, point bindgen and the loader at the package's own directories.

```bash
cutensor_dir=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/cutensor")')
export BINDGEN_EXTRA_CLANG_ARGS="-I$cutensor_dir/include ${BINDGEN_EXTRA_CLANG_ARGS:-}"
export LD_LIBRARY_PATH="$cutensor_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test -p cuda-bindings --features cusparse,cusolver,cusolvermg,cutensor --test toolkit_apis
```

The cuTENSOR data types such as `CUTENSOR_R_32F` are Rust constants.
Compute descriptors are exported by the shared library. Use the accessor
`CUTENSOR_COMPUTE_DESC_32F()`, for example, and check for a null pointer
before passing the descriptor to an operation.

### Instrumentation and storage

The `nvtx` feature compiles the header-only NVTX 3 implementation with a
target C compiler. No separate NVTX shared library is required. Calls work
without an attached profiler and can be captured by Nsight Systems.

For CUPTI parameter structs, set `structSize` from the matching header
constant, such as `CUpti_Device_GetChipName_Params_STRUCT_SIZE`. These
constants exclude trailing padding and can differ from Rust's `size_of`.

The `cufile` feature requires Linux and the GPUDirect Storage development
headers. Loading the library alone does not establish whether a particular
device and filesystem support direct transfers.

```bash
cargo test -p cuda-bindings --features nvtx,cupti,cufile --test toolkit_apis
```

### Dynamic loading

Each dynamic library loads on first use and caches the result. The availability
checks report whether the library loaded. Individual symbols can still be
missing. Use the corresponding load error accessor (for example,
`nvrtc_load_error()`) to diagnose library loading failures.

The `loader::LibraryId` registry lists platform candidates and versioned Linux
SONAMEs, including optional APIs. On Linux, `LibraryId::Nvrtc.is_loaded()`
queries the current loader namespace with `RTLD_NOLOAD`. This snapshot neither
opens a new library nor fixes the policy.

| Policy | Search order for user-space libraries |
| --- | --- |
| `System` (default) | Platform loader, versioned SONAME before unversioned fallback on Linux |
| `PreferWheel` (Linux) | Reuse the loaded SONAME, then try configured directories in order, then fall back to `System` if absent |
| `WheelOnly` (Linux) | Require a versioned file in a configured directory. Reject a resident SONAME if its handle differs from the selected file |

For a Python extension, pass the absolute path to the trusted environment's
`site-packages/nvidia` directory before the first user-space API call or
availability check. Successes and failures are cached. The configuration
is fixed once per linked copy of the crate. Driver calls always use the
system loader and leave configuration open.

```rust
use cuda_bindings::loader::{ConfigError, CudaLibraryPolicy, LoaderConfig};

fn configure_cuda() -> Result<(), ConfigError> {
    let config = LoaderConfig::new()
        .policy(CudaLibraryPolicy::PreferWheel)
        .nvidia_root("/opt/venv/lib/python3.13/site-packages/nvidia");
    // SAFETY: the deployment controls the directory and its CUDA library ABIs.
    unsafe { config.install() }
}
```

`nvidia_root` registers the shared CUDA 13 directory (`cu13/lib`) and
component directories such as `cudnn/lib`, `nccl/lib`, `cublas/lib` and
`cuda_nvrtc/lib`. Use `nvidia_roots([first, second])` for multiple roots.
Add standalone directories such as `site-packages/cutensor/lib` with
`library_dir`. Inspect the resulting search order with `library_dirs()`.
The first occurrence of each path wins. Registration does not resolve
symlinks, scan Python environments, load libraries or change `LD_LIBRARY_PATH`.
The caller supplies trusted absolute paths in the desired order.

#### Managed dependencies on Linux

When a wheel policy selects a configured or resident library, the loader
acquires the following dependencies on first use. It keeps their handles
alive alongside the requested API, even when their own binding features
are disabled. Each dependency follows the same policy and root order.

| Requested API | Preload order |
| --- | --- |
| cuBLAS, cuTENSOR | cuBLASLt |
| cuDNN | cuBLASLt → cuBLAS |
| cuFFT, cuSPARSE | nvJitLink |
| cuSOLVER | nvJitLink → cuBLASLt → cuBLAS → cuSPARSE |
| cuSOLVERMg | nvJitLink → cuBLASLt → cuBLAS |
| NVRTC | Open NVRTC, query `nvrtcVersion`, then acquire `libnvrtc-builtins.so.<major>.<minor>` before compilation |

`WheelOnly` rejects missing or conflicting managed dependencies. It also
requires a successful NVRTC version query. `PreferWheel` leaves absent
dependencies to the normal platform or toolkit search. When the requested
library itself falls back to the system, the system resolves its dependencies.
Both policies report errors for selected files that fail to load.

Other dependencies, including plugins opened internally by CUDA libraries,
remain under platform or toolkit control. Other extensions can still open
libraries independently.

#### API error mapping

| API | Library unavailable | Symbol unavailable |
| --- | --- | --- |
| Driver Profiler | `CUDA_ERROR_NOT_INITIALIZED` | `CUDA_ERROR_NOT_FOUND` |
| NVRTC | `NVRTC_ERROR_INTERNAL_ERROR` | `NVRTC_ERROR_INTERNAL_ERROR` |
| cuBLAS and cuBLASLt | `CUBLAS_STATUS_NOT_INITIALIZED` | `CUBLAS_STATUS_NOT_SUPPORTED` |
| Runtime | `cudaErrorSharedObjectInitFailed` | `cudaErrorSharedObjectSymbolNotFound` |
| cuDNN | `CUDNN_STATUS_NOT_INITIALIZED` | `CUDNN_STATUS_NOT_SUPPORTED` |
| NCCL | `ncclSystemError` | `ncclInternalError` |
| cuFFT | `CUFFT_SETUP_FAILED` | `CUFFT_NOT_SUPPORTED` |
| cuSPARSE | `CUSPARSE_STATUS_NOT_INITIALIZED` | `CUSPARSE_STATUS_NOT_SUPPORTED` |
| cuSOLVER and cuSOLVERMg | `CUSOLVER_STATUS_NOT_INITIALIZED` | `CUSOLVER_STATUS_NOT_SUPPORTED` |
| cuTENSOR | `CUTENSOR_STATUS_NOT_INITIALIZED` | `CUTENSOR_STATUS_NOT_SUPPORTED` |
| CUPTI | `CUPTI_ERROR_NOT_INITIALIZED` | `CUPTI_ERROR_NOT_SUPPORTED` |
| cuFile | `CU_FILE_DRIVER_NOT_INITIALIZED` | `CU_FILE_PLATFORM_NOT_SUPPORTED` |

For cuFile, inspect `CUfileError_t.err`. On loader failure, `cu_err` is zero.
The scalar and vectored read/write calls return the negative cuFile error
code, and `cuFileUseCount` returns `-1`.

The cuSPARSE descriptor getters `cusparseGetMatType`, `cusparseGetMatDiagType`,
`cusparseGetMatFillMode` and `cusparseGetMatIndexBase` return an enum directly.
On either loading failure they return `!0` (all bits set), outside the valid
enum values.

For calls without a status result, either failure returns a null string
pointer, zero for a version or mask, or an empty channel descriptor with
kind `cudaChannelFormatKindNone`. Check pointers before dereferencing them.
Void functions such as `cublasXerbla`, `cudnnGetLastErrorString`, and
`ncclParamDumpAll` do nothing if unavailable. Initialize output buffers
before calling them.
