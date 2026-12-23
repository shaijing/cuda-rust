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

#[test]
fn root_order_and_deduplication() {
    use cuda_bindings::loader::LoaderConfig;
    let root = std::env::temp_dir();
    let a = root.join("a");
    let b = root.join("b");
    let config = LoaderConfig::new()
        .library_dir(a.join("nccl/lib"))
        .nvidia_roots([&a, &b, &a])
        .library_dir(b.join("cu13/lib"));
    let dirs = config.library_dirs();
    assert_eq!(dirs[0], a.join("nccl/lib"));
    assert_eq!(dirs[1], a.join("cu13/lib"));
    assert!(dirs.contains(&b.join("cuda_nvrtc/lib")));
    assert!(dirs.contains(&b.join("nvjitlink/lib")));
    assert_eq!(
        dirs.iter().collect::<std::collections::HashSet<_>>().len(),
        dirs.len()
    );
    assert!(dirs
        .iter()
        .skip_while(|p| p.starts_with(&a))
        .all(|p| p.starts_with(&b)));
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
        compile(
            dir,
            NAME,
            &format!("int curandGetVersion(int *v) {{ *v = {version}; return 0; }}"),
        );
    }

    fn compile(dir: &Path, name: &str, code: &str) {
        fs::create_dir_all(dir).unwrap();
        let src = dir.join("version.c");
        fs::write(&src, code).unwrap();
        assert!(Command::new("cc")
            .args(["-shared", "-fPIC", &format!("-Wl,-soname,{name}")])
            .arg(src)
            .arg("-o")
            .arg(dir.join(name))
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
        fixture(&root.join("secondary/curand/lib"), 303);
        fs::create_dir(root.join("broken")).unwrap();
        fs::write(root.join("broken").join(NAME), b"invalid ELF").unwrap();
        fs::create_dir(root.join("dangling")).unwrap();
        std::os::unix::fs::symlink("missing", root.join("dangling").join(NAME)).unwrap();
        #[cfg(feature = "cusolver")]
        {
            use LibraryId::*;
            for (id, dir, tag) in [
                (NvJitLink, "deps/nvjitlink/lib", 'J'),
                (CublasLt, "deps/cublas/lib", 'L'),
                (Cublas, "deps/cublas/lib", 'B'),
                (Cusparse, "deps/cusparse/lib", 'S'),
                (Cusolver, "parent/cu13/lib", 'P'),
            ] {
                let code = format!(
                    r#"#include <stdio.h>
                    __attribute__((constructor)) static void trace(void) {{
                        FILE *f = fopen("events", "a");
                        fputc('{tag}', f);
                        fclose(f);
                    }}"#
                );
                compile(&root.join(dir), id.soname(), &code);
            }
            compile(&root.join("host"), CublasLt.soname(), "int host;");
        }
        #[cfg(feature = "nvrtc")]
        {
            compile(
                &root.join("unknown/cu13/lib"),
                LibraryId::Nvrtc.soname(),
                "int no_version;",
            );
            compile(
                &root.join("parent/cu13/lib"),
                LibraryId::Nvrtc.soname(),
                "int nvrtcVersion(int *major, int *minor) { *major=13; *minor=91; return 0; }",
            );
            compile(
                &root.join("deps/cuda_nvrtc/lib"),
                "libnvrtc-builtins.so.13.91",
                "int builtins;",
            );
        }
        for case in [
            "roots",
            "system",
            "prefer",
            "resident",
            "strict",
            "same",
            "conflict",
            "missing",
            "fallback",
            "broken",
            "dangling",
            #[cfg(feature = "cusolver")]
            "solver",
            #[cfg(feature = "cusolver")]
            "dependency_conflict",
            #[cfg(feature = "nvrtc")]
            "builtins",
            #[cfg(feature = "nvrtc")]
            "missing_builtins",
            #[cfg(feature = "nvrtc")]
            "unknown_version",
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
        #[cfg(feature = "cusolver")]
        if matches!(case, "solver" | "dependency_conflict") {
            use LibraryId::*;
            let config = LoaderConfig::new()
                .policy(WheelOnly)
                .nvidia_roots([root.join("parent"), root.join("deps")]);
            unsafe { config.install().unwrap() };
            assert!(!NvJitLink.is_loaded());
            if case == "dependency_conflict" {
                let _host = unsafe {
                    libloading::Library::new(root.join("host").join(CublasLt.soname())).unwrap()
                };
                assert!(matches!(cuda_bindings::cusolver_load_error(),
                    Some(DynLoadError::WheelConflict { soname }) if soname == CublasLt.soname()));
                assert!(!NvJitLink.is_loaded());
                assert!(!Cusolver.is_loaded());
            } else {
                assert!(cuda_bindings::is_cusolver_available());
                assert_eq!(fs::read_to_string("events").unwrap(), "JLBSP");
                assert!(NvJitLink.is_loaded() && CublasLt.is_loaded() && Cusparse.is_loaded());
                assert!(!Nvrtc.is_loaded());
            }
            return;
        }
        #[cfg(feature = "nvrtc")]
        if case == "unknown_version" {
            let config = LoaderConfig::new()
                .policy(WheelOnly)
                .nvidia_root(root.join("unknown"));
            unsafe { config.install().unwrap() };
            assert!(matches!(
                cuda_bindings::nvrtc_load_error(),
                Some(DynLoadError::NvrtcVersionUnavailable)
            ));
            assert!(!LibraryId::Nvrtc.is_loaded());
            return;
        }
        #[cfg(feature = "nvrtc")]
        if matches!(case, "builtins" | "missing_builtins") {
            let mut config = LoaderConfig::new()
                .policy(WheelOnly)
                .nvidia_root(root.join("parent"));
            if case == "builtins" {
                config = config.nvidia_root(root.join("deps"));
            }
            unsafe { config.install().unwrap() };
            let error = cuda_bindings::nvrtc_load_error();
            if case == "builtins" {
                assert!(error.is_none(), "{error:?}");
                assert!(fs::read_to_string("/proc/self/maps")
                    .unwrap()
                    .contains("libnvrtc-builtins.so.13.91"));
            } else {
                assert!(matches!(error, Some(DynLoadError::WheelMissing { soname })
                    if soname == "libnvrtc-builtins.so.13.91"));
                assert!(!LibraryId::Nvrtc.is_loaded());
            }
            return;
        }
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
            "roots" => config
                .clone()
                .nvidia_roots([root.join("secondary"), root.join("nvidia")]),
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
                let expected = match case {
                    "system" | "resident" | "fallback" => 202,
                    "roots" => 303,
                    _ => 101,
                };
                assert_eq!(version, expected);
            }
        }
        assert_eq!(id.is_loaded(), error.is_none());
    }
}
