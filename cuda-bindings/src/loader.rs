// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Library registry and one-time search policy for the CUDA bindings.
//!
//! The driver always uses the system loader. NVTX 3 is compiled into the
//! crate and has no dynamic library entry.

use crate::DynLoadError;
use libloading::Library;
use std::{fmt, path::PathBuf, sync::OnceLock};

macro_rules! registry {
    ($($id:ident => ($name:literal, $major:literal, $dll:literal)),+ $(,)?) => {
        /// Dynamically loaded libraries, including those behind optional features.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum LibraryId { Driver, $($id),+ }

        impl LibraryId {
            /// All registered libraries, independent of the enabled Cargo features.
            pub const ALL: &'static [Self] = &[Self::Driver, $(Self::$id),+];

            /// Versioned Linux SONAME. Library versions do not all track the toolkit major.
            pub const fn soname(self) -> &'static str {
                match self {
                    Self::Driver => "libcuda.so.1",
                    $(Self::$id => concat!("lib", $name, ".so.", $major)),+
                }
            }

            /// Platform-specific library names in system search order.
            pub const fn candidates(self) -> &'static [&'static str] {
                match self {
                    Self::Driver => DRIVER_NAMES,
                    $(Self::$id => {
                        #[cfg(target_os = "windows")]
                        { &[$dll] }
                        #[cfg(target_os = "macos")]
                        { &[concat!("lib", $name, ".dylib")] }
                        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
                        {
                            const NAMES: &[&str] = &[
                                LibraryId::$id.soname(),
                                concat!("lib", $name, ".so"),
                            ];
                            NAMES
                        }
                    }),+
                }
            }
        }
    }
}

registry! {
    Curand => ("curand", 10, "curand64_10.dll"),
    Runtime => ("cudart", 13, "cudart64_13.dll"),
    Nvrtc => ("nvrtc", 13, "nvrtc64_130_0.dll"),
    Cublas => ("cublas", 13, "cublas64_13.dll"),
    CublasLt => ("cublasLt", 13, "cublasLt64_13.dll"),
    Cudnn => ("cudnn", 9, "cudnn64_9.dll"),
    Nccl => ("nccl", 2, "nccl.dll"),
    Cufft => ("cufft", 12, "cufft64_12.dll"),
    Cusparse => ("cusparse", 12, "cusparse64_12.dll"),
    Cusolver => ("cusolver", 12, "cusolver64_12.dll"),
    CusolverMg => ("cusolverMg", 12, "cusolverMg64_12.dll"),
    Cutensor => ("cutensor", 2, "cutensor64_2.dll"),
    Cupti => ("cupti", 13, "cupti64_13.dll"),
    Cufile => ("cufile", 0, "cufile.dll"),
}

#[cfg(target_os = "linux")]
const DRIVER_NAMES: &[&str] = &[
    LibraryId::Driver.soname(),
    "/usr/lib/wsl/lib/libcuda.so.1",
    "libcuda.so",
    "/usr/lib/wsl/lib/libcuda.so",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
];
#[cfg(target_os = "macos")]
const DRIVER_NAMES: &[&str] = &["libcuda.dylib"];
#[cfg(target_os = "windows")]
const DRIVER_NAMES: &[&str] = &["nvcuda.dll"];
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
const DRIVER_NAMES: &[&str] = &["libcuda.so"];

/// Search policy for user-space libraries. Wheel policies require Linux.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaLibraryPolicy {
    /// Use the platform's normal dynamic loader search order.
    #[default]
    System,
    /// Reuse a matching loaded SONAME, then try wheel directories, then the system.
    PreferWheel,
    /// Require the direct library to come from a configured directory.
    /// Transitive dependencies are still resolved by the platform loader.
    WheelOnly,
}

/// Configuration shared by all user-space loaders in this copy of the crate.
#[derive(Clone, Debug, Default)]
pub struct LoaderConfig {
    policy: CudaLibraryPolicy,
    directories: Vec<PathBuf>,
}

static CONFIG: OnceLock<LoaderConfig> = OnceLock::new();

/// Why a loader configuration could not be installed.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    AlreadyInitialized,
    RelativeDirectory(PathBuf),
    MissingDirectory,
    UnsupportedPlatform,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyInitialized => f.write_str("CUDA library policy is already fixed"),
            Self::RelativeDirectory(p) => write!(
                f,
                "expected an absolute CUDA library directory, got {}",
                p.display()
            ),
            Self::MissingDirectory => f.write_str("WheelOnly requires a library directory"),
            Self::UnsupportedPlatform => f.write_str("CUDA wheel policies require Linux"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl LoaderConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn policy(mut self, policy: CudaLibraryPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Append an absolute directory containing versioned shared libraries.
    pub fn library_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.directories.push(dir.into());
        self
    }

    /// Append the CUDA 13, cuDNN and NCCL directories under `site-packages/nvidia`.
    pub fn nvidia_root(self, root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        self.library_dir(root.join("cu13/lib"))
            .library_dir(root.join("cudnn/lib"))
            .library_dir(root.join("nccl/lib"))
    }

    /// Install once, before any user-space API or availability check.
    ///
    /// # Safety
    /// All configured directories and their native libraries must be trusted.
    /// Their contents must remain ABI-compatible with the registered SONAMEs.
    pub unsafe fn install(self) -> Result<(), ConfigError> {
        if self.policy != CudaLibraryPolicy::System && !cfg!(target_os = "linux") {
            return Err(ConfigError::UnsupportedPlatform);
        }
        if let Some(dir) = self.directories.iter().find(|p| !p.is_absolute()) {
            return Err(ConfigError::RelativeDirectory(dir.clone()));
        }
        if self.policy == CudaLibraryPolicy::WheelOnly && self.directories.is_empty() {
            return Err(ConfigError::MissingDirectory);
        }
        CONFIG
            .set(self)
            .map_err(|_| ConfigError::AlreadyInitialized)
    }
}

/// Return the active policy without triggering a load or freezing configuration.
pub fn current_policy() -> CudaLibraryPolicy {
    CONFIG.get().map(|c| c.policy).unwrap_or_default()
}

impl LibraryId {
    /// Query the Linux loader namespace without loading a new object or
    /// initializing the binding cache. The result is a point-in-time snapshot.
    #[cfg(target_os = "linux")]
    pub fn is_loaded(self) -> bool {
        linux::resident(self.soname()).is_some()
    }

    pub(crate) fn open(self) -> Result<Library, DynLoadError> {
        if self != Self::Driver {
            let config = CONFIG.get_or_init(LoaderConfig::default);
            #[cfg(target_os = "linux")]
            if config.policy != CudaLibraryPolicy::System {
                return linux::open(self, config);
            }
            #[cfg(not(target_os = "linux"))]
            let _ = config;
        }
        self.system()
    }

    fn system(self) -> Result<Library, DynLoadError> {
        let names = self.candidates();
        // All registry entries have a primary candidate. Preserve its priority
        // and report the last loader error, as the original bindings did.
        let (first, rest) = names
            .split_first()
            .expect("non-empty CUDA library registry");
        // SAFETY: these are fixed platform names for the registered CUDA APIs.
        let mut result = unsafe { Library::new(first) };
        for name in rest {
            result = result.or_else(|_| unsafe { Library::new(name) });
        }
        result.map_err(|source| DynLoadError::LoadFailed { names, source })
    }
}

// No panic may escape an extern "C" shim, including in the system fallback.
const _: () = {
    let mut i = 0;
    while i < LibraryId::ALL.len() {
        assert!(!LibraryId::ALL[i].candidates().is_empty());
        i += 1;
    }
};

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use libloading::os::unix::{Library as UnixLibrary, RTLD_LAZY, RTLD_LOCAL};
    use std::ffi::OsStr;

    // Linux x86_64 and aarch64 (CUDA server and Tegra targets).
    const RTLD_NOLOAD: i32 = 0x4;

    pub(super) fn resident(name: impl AsRef<OsStr>) -> Option<UnixLibrary> {
        // SAFETY: NOLOAD only acquires a reference to an existing object.
        unsafe { UnixLibrary::open(Some(name), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD) }.ok()
    }

    fn matching_handle(a: UnixLibrary, b: UnixLibrary) -> Option<UnixLibrary> {
        let a = a.into_raw();
        let b = b.into_raw();
        // SAFETY: each successful NOLOAD owns one reference, even for equal
        // handles. Restore both so each is released exactly once.
        let same = a == b;
        let (a, _b) = unsafe { (UnixLibrary::from_raw(a), UnixLibrary::from_raw(b)) };
        same.then_some(a)
    }

    pub(super) fn open(id: LibraryId, config: &LoaderConfig) -> Result<Library, DynLoadError> {
        let name = id.soname();
        let loaded = resident(name);
        if config.policy == CudaLibraryPolicy::PreferWheel {
            if let Some(handle) = loaded {
                return Ok(handle.into());
            }
        }
        // Skip only absent entries. A broken symlink or an inaccessible
        // directory should surface a loader error instead of a system fallback.
        let selected = config.directories.iter().map(|dir| dir.join(name)).find(|path| {
            !matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
        });
        if let Some(handle) = loaded {
            // Never open a second copy just to check the selected wheel.
            return selected
                .and_then(resident)
                .and_then(|other| matching_handle(handle, other))
                .map(Library::from)
                .ok_or(DynLoadError::WheelConflict { soname: name });
        }
        if let Some(path) = selected {
            // SAFETY: install requires trusted, ABI-compatible directories.
            return unsafe { Library::new(&path) }
                .map_err(|source| DynLoadError::WheelLoadFailed { path, source });
        }
        if config.policy == CudaLibraryPolicy::PreferWheel {
            return id.system();
        }
        Err(DynLoadError::WheelMissing { soname: name })
    }
}
