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

For example, to compile and test the optional APIs without a GPU, run
`cargo test -p cuda-bindings --all-features --test toolkit_apis` from the
host workspace. Each feature requires the corresponding development headers
at build time. The set of functions follows the installed toolkit version.

Each library loads on first use and caches the result. The availability
checks report whether the library loaded. Individual symbols can still be
missing. Use the corresponding load error accessor (for example,
`nvrtc_load_error()`) to diagnose library loading failures.

| API | Library unavailable | Symbol unavailable |
| --- | --- | --- |
| Driver Profiler | `CUDA_ERROR_NOT_INITIALIZED` | `CUDA_ERROR_NOT_FOUND` |
| NVRTC | `NVRTC_ERROR_INTERNAL_ERROR` | `NVRTC_ERROR_INTERNAL_ERROR` |
| cuBLAS and cuBLASLt | `CUBLAS_STATUS_NOT_INITIALIZED` | `CUBLAS_STATUS_NOT_SUPPORTED` |
| Runtime | `cudaErrorSharedObjectInitFailed` | `cudaErrorSharedObjectSymbolNotFound` |

For calls without a status result, either failure returns a null string
pointer, zero for a version or mask, or an empty channel descriptor with
kind `cudaChannelFormatKindNone`. Check pointers before dereferencing them.
The void function `cublasXerbla` does nothing if unavailable.
