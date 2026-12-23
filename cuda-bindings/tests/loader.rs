// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cuda_bindings::loader::LibraryId;

#[test]
fn registry_names() {
    let mut seen = std::collections::HashSet::new();
    for id in LibraryId::ALL {
        assert!(seen.insert(id.soname()));
        #[cfg(target_os = "linux")]
        assert_eq!(id.candidates()[0], id.soname());
    }
    assert_eq!(LibraryId::Cublas.soname(), "libcublas.so.13");
    assert_eq!(LibraryId::CublasLt.soname(), "libcublasLt.so.13");
    assert_eq!(LibraryId::Cudnn.soname(), "libcudnn.so.9");
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use cuda_bindings::{
        cuda_driver_load_error, curandGetVersion, curand_load_error,
        loader::{current_policy, ConfigError, CudaLibraryPolicy::*, LoaderConfig},
        DynLoadError,
    };
    use std::{env, fs, path::Path, process::Command};

    const NAME: &str = "libcurand.so.10";

    fn fixture(dir: &Path, version: i32) {
        fs::create_dir_all(dir).unwrap();
        let src = dir.join("version.c");
        fs::write(
            &src,
            format!("int curandGetVersion(int *v) {{ *v = {version}; return 0; }}"),
        )
        .unwrap();
        assert!(Command::new("cc")
            .args(["-shared", "-fPIC", &format!("-Wl,-soname,{NAME}")])
            .arg(src)
            .arg("-o")
            .arg(dir.join(NAME))
            .status()
            .unwrap()
            .success());
    }

    // Each case needs a fresh dynamic loader namespace and binding cache.
    #[test]
    fn policies() {
        if let Ok(case) = env::var("CUDA_BINDINGS_TEST_CASE") {
            check(&case, &env::current_dir().unwrap());
            return;
        }
        let root = env::temp_dir().join(format!("cuda-bindings-loader-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fixture(&root.join("host"), 202);
        fixture(&root.join("nvidia/cu13/lib"), 101);
        fs::create_dir(root.join("broken")).unwrap();
        fs::write(root.join("broken").join(NAME), b"invalid ELF").unwrap();
        fs::create_dir(root.join("dangling")).unwrap();
        std::os::unix::fs::symlink("missing", root.join("dangling").join(NAME)).unwrap();
        for case in [
            "system", "prefer", "resident", "strict", "same", "conflict", "missing", "fallback",
            "broken", "dangling",
        ] {
            let output = Command::new(env::current_exe().unwrap())
                .arg("--nocapture")
                .current_dir(&root)
                .env("LD_LIBRARY_PATH", root.join("host"))
                .env("CUDA_BINDINGS_TEST_CASE", case)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{case}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        fs::remove_dir_all(root).unwrap();
    }

    fn check(case: &str, root: &Path) {
        let id = LibraryId::Curand;
        assert_eq!(current_policy(), System);
        assert!(!id.is_loaded());
        let _ = cuda_driver_load_error();
        let config = LoaderConfig::new();
        assert_eq!(
            unsafe { config.clone().policy(WheelOnly).install() },
            Err(ConfigError::MissingDirectory)
        );
        assert!(matches!(
            unsafe { config.clone().library_dir("relative").install() },
            Err(ConfigError::RelativeDirectory(_))
        ));
        let policy = match case {
            "system" => System,
            "prefer" | "resident" | "fallback" | "broken" | "dangling" => PreferWheel,
            _ => WheelOnly,
        };
        let configured = match case {
            "missing" | "fallback" => config.clone().library_dir(root.join("empty")),
            "broken" | "dangling" => config.clone().library_dir(root.join(case)),
            _ => config.clone().nvidia_root(root.join("nvidia")),
        };
        let preload = match case {
            "resident" | "conflict" => Some("host"),
            "same" => Some("nvidia/cu13/lib"),
            _ => None,
        }
        .map(|dir| unsafe { libloading::Library::new(root.join(dir).join(NAME)).unwrap() });
        assert_eq!(id.is_loaded(), preload.is_some());
        if policy != System {
            unsafe { configured.policy(policy).install().unwrap() };
        }
        assert_eq!(current_policy(), policy);
        let error = curand_load_error();
        assert_eq!(
            unsafe { config.install() },
            Err(ConfigError::AlreadyInitialized)
        );
        drop(preload);
        match case {
            "conflict" => assert!(matches!(error, Some(DynLoadError::WheelConflict { .. }))),
            "missing" => assert!(matches!(error, Some(DynLoadError::WheelMissing { .. }))),
            "broken" | "dangling" => {
                assert!(matches!(error, Some(DynLoadError::WheelLoadFailed { .. })))
            }
            _ => {
                assert!(error.is_none(), "{error:?}");
                let mut version = 0;
                assert_eq!(unsafe { curandGetVersion(&mut version) }, 0);
                let from_host = matches!(case, "system" | "resident" | "fallback");
                assert_eq!(version, if from_host { 202 } else { 101 });
            }
        }
        assert_eq!(id.is_loaded(), error.is_none());
    }
}
