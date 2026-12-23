// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "nvrtc")]

use cuda_core::nvrtc::{
    compile_cubin, compile_ptx, compile_ptx_with_opts, CompileError, CompileOptions,
};
use cuda_core::{launch_kernel_on_stream, sys, Context, DeviceBuffer};

const KERNEL: &str = r#"extern "C" __global__ void add(int *out, int a, int b) { *out = a + b; }"#;

#[test]
fn rejects_interior_nuls_before_loading_nvrtc() {
    assert!(matches!(
        compile_ptx("bad\0source"),
        Err(CompileError::InvalidInput(_))
    ));
    for opts in [
        CompileOptions {
            name: Some("bad\0name".into()),
            ..Default::default()
        },
        CompileOptions {
            options: vec!["-DVAL=1\0".into()],
            ..Default::default()
        },
        CompileOptions {
            headers: vec![("h".into(), "bad\0header".into())],
            ..Default::default()
        },
        CompileOptions {
            headers: vec![("bad\0path".into(), "".into())],
            ..Default::default()
        },
    ] {
        assert!(matches!(
            compile_ptx_with_opts(KERNEL, opts),
            Err(CompileError::InvalidInput(_))
        ));
    }
}

#[test]
fn ptx_or_unavailable_library() {
    let result = compile_ptx(KERNEL);
    if !sys::is_nvrtc_available() {
        assert!(matches!(result, Err(CompileError::Unavailable(_))));
        return;
    }
    let ptx = result.unwrap();
    assert!(ptx.as_str().contains(".entry add("));
    assert!(!ptx.as_bytes().contains(&0));
}

#[test]
fn compiles_with_in_memory_header_and_options() {
    if !sys::is_nvrtc_available() {
        return;
    }
    let source = r#"
        #include "value.h"
        extern "C" __global__ void assign(int *out) { *out = VALUE + OFFSET; }
    "#;
    let opts = CompileOptions {
        name: Some("assign.cu".into()),
        headers: vec![("value.h".into(), "#define VALUE 42".into())],
        options: vec!["-DOFFSET=1".into()],
        use_fast_math: Some(true),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(source, opts).unwrap();
    assert!(ptx.as_str().contains(".entry assign("));
}

#[test]
fn failed_compilation_retains_log_and_options() {
    if !sys::is_nvrtc_available() {
        return;
    }
    let opts = CompileOptions {
        name: Some("broken.cu".into()),
        ftz: Some(false),
        ..Default::default()
    };
    let err = compile_ptx_with_opts("#error deliberate_failure", opts).unwrap_err();
    let log = err.log().unwrap();
    assert!(
        log.contains("broken.cu") && log.contains("deliberate_failure"),
        "{log}"
    );
    assert!(err.to_string().contains(log));
    let CompileError::Compilation { code, options, .. } = err else {
        unreachable!()
    };
    assert_eq!(code, sys::nvrtcResult_NVRTC_ERROR_COMPILATION);
    assert_eq!(options, ["--ftz=false"]);
}

#[test]
fn virtual_architecture_has_no_cubin() {
    if !sys::is_nvrtc_available() {
        return;
    }
    assert!(matches!(
        compile_cubin(KERNEL, "compute_80"),
        Err(CompileError::InvalidOutput(_))
    ));
}

#[test]
fn launch_ptx_and_cubin() -> Result<(), Box<dyn std::error::Error>> {
    if !sys::is_nvrtc_available() || Context::device_count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let ctx = Context::new(0)?;
    let (major, minor) = ctx.compute_capability()?;
    let arch = format!("sm_{major}{minor}");
    let stream = ctx.new_stream()?;
    let ptx = compile_ptx(KERNEL)?;
    let cubin = compile_cubin(KERNEL, &arch)?;
    assert!(cubin.as_bytes().starts_with(b"\x7fELF"));
    for module in [ptx.load(&ctx)?, cubin.load(&ctx)?] {
        let func = module.load_function("add")?;
        let out = DeviceBuffer::<i32>::zeroed(&stream, 1)?;
        let mut ptr = out.cu_deviceptr();
        let (mut a, mut b) = (2i32, 3i32);
        let mut args = [
            std::ptr::from_mut(&mut ptr).cast(),
            std::ptr::from_mut(&mut a).cast(),
            std::ptr::from_mut(&mut b).cast(),
        ];
        // SAFETY: one thread writes the one allocated int. The arguments
        // match add(int*, int, int) and all work uses the same stream.
        unsafe { launch_kernel_on_stream(&func, (1, 1, 1), (1, 1, 1), 0, &stream, &mut args)? };
        stream.synchronize()?;
        assert_eq!(out.to_host_vec(&stream)?, [5]);
    }
    Ok(())
}
