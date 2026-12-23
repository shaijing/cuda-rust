// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile CUDA C++ at runtime with NVRTC (feature `nvrtc`).
//!
//! Compilation requires the NVRTC shared library but no GPU or CUDA context.
//! Load the resulting image into a [`Context`] when ready to run it.
//!
//! ```no_run
//! use cuda_core::{Context, nvrtc::compile_ptx};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let ptx = compile_ptx(r#"extern "C" __global__ void noop() {}"#)?;
//! let ctx = Context::new(0)?;
//! let module = ptx.load(&ctx)?;
//! let kernel = module.load_function("noop")?;
//! # Ok(())
//! # }
//! ```

use crate::{sys, Context, DriverError, Module};
use std::{
    error::Error,
    ffi::{c_char, CStr, CString},
    fmt, ptr,
    sync::Arc,
};

/// Options for one compilation. Unset fields leave NVRTC defaults in effect.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompileOptions<'a> {
    /// Source filename used in diagnostics.
    pub name: Option<String>,
    /// Virtual architecture (e.g. `compute_89`) or real architecture (e.g. `sm_89`).
    pub arch: Option<&'a str>,
    /// In-memory headers as (include name, source) pairs.
    pub headers: Vec<(String, String)>,
    /// Additional header search directories.
    pub include_paths: Vec<String>,
    /// Enable NVRTC's `--use_fast_math` preset.
    pub use_fast_math: Option<bool>,
    /// Flush single-precision subnormals to zero.
    pub ftz: Option<bool>,
    /// Use precise single-precision square roots.
    pub prec_sqrt: Option<bool>,
    /// Use precise single-precision division.
    pub prec_div: Option<bool>,
    /// Permit fused multiply-add contraction.
    pub fmad: Option<bool>,
    /// Maximum number of registers per thread.
    pub maxrregcount: Option<usize>,
    /// Extra arguments passed last, one string per argument.
    pub options: Vec<String>,
}

impl CompileOptions<'_> {
    fn arguments(&self) -> Vec<String> {
        let mut args = Vec::new();
        if let Some(arch) = self.arch {
            args.push(format!("--gpu-architecture={arch}"));
        }
        if self.use_fast_math == Some(true) {
            args.push("--use_fast_math".into());
        }
        for (flag, value) in [
            ("ftz", self.ftz),
            ("prec-sqrt", self.prec_sqrt),
            ("prec-div", self.prec_div),
            ("fmad", self.fmad),
        ] {
            if let Some(value) = value {
                args.push(format!("--{flag}={value}"));
            }
        }
        if let Some(count) = self.maxrregcount {
            args.push(format!("--maxrregcount={count}"));
        }
        args.extend(
            self.include_paths
                .iter()
                .map(|p| format!("--include-path={p}")),
        );
        args.extend(self.options.iter().cloned());
        args
    }
}

/// A failure while preparing inputs, compiling, or retrieving an image.
#[derive(Debug)]
#[non_exhaustive]
pub enum CompileError {
    /// The process could not load NVRTC.
    Unavailable(&'static sys::DynLoadError),
    /// Invalid input such as an embedded NUL byte.
    InvalidInput(&'static str),
    /// An NVRTC call outside compilation failed.
    Nvrtc {
        operation: &'static str,
        code: sys::nvrtcResult,
    },
    /// NVRTC rejected the source or command line.
    Compilation {
        code: sys::nvrtcResult,
        options: Vec<String>,
        log: String,
    },
    /// NVRTC did not produce the requested output format.
    InvalidOutput(&'static str),
}

impl CompileError {
    /// The compiler diagnostics, when compilation itself failed.
    pub fn log(&self) -> Option<&str> {
        match self {
            Self::Compilation { log, .. } => Some(log),
            _ => None,
        }
    }
}

fn status_name(code: sys::nvrtcResult) -> String {
    // SAFETY: NVRTC accepts any status code and owns the terminated string.
    // A missing symbol in the loader can also yield a null pointer.
    let ptr = unsafe { sys::nvrtcGetErrorString(code) };
    if ptr.is_null() {
        return format!("NVRTC status {code}");
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(err) => write!(f, "NVRTC unavailable: {err}"),
            Self::InvalidInput(msg) | Self::InvalidOutput(msg) => f.write_str(msg),
            Self::Nvrtc { operation, code } => {
                write!(f, "{operation} failed with {}", status_name(*code))
            }
            Self::Compilation { code, log, .. } => {
                write!(
                    f,
                    "NVRTC compilation failed with {}\n{log}",
                    status_name(*code)
                )
            }
        }
    }
}

impl Error for CompileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Unavailable(err) => Some(*err),
            _ => None,
        }
    }
}

/// UTF-8 PTX text without its trailing NUL.
#[derive(Clone, Debug)]
pub struct Ptx(String);

impl Ptx {
    /// Borrows the PTX source for [`Context::load_module_from_ptx_src`].
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrows the PTX bytes without a terminator.
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// Loads this PTX through the driver's JIT compiler.
    pub fn load(&self, ctx: &Arc<Context>) -> Result<Arc<Module>, DriverError> {
        ctx.load_module_from_ptx_src(self.as_str())
    }
}

/// A complete native CUDA binary produced by NVRTC for a real SM target.
#[derive(Clone, Debug)]
pub struct Cubin(Vec<u8>);

impl Cubin {
    /// Borrows the complete binary image.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Loads this image on a compatible device.
    pub fn load(&self, ctx: &Arc<Context>) -> Result<Arc<Module>, DriverError> {
        // SAFETY: only successful nvrtcGetCUBIN calls construct this private
        // buffer, and callers cannot truncate or modify it.
        unsafe { ctx.load_module_from_bytes(&self.0) }
    }
}

/// Compiles CUDA C++ to PTX using NVRTC defaults.
pub fn compile_ptx(src: impl AsRef<str>) -> Result<Ptx, CompileError> {
    compile_ptx_with_opts(src, CompileOptions::default())
}

/// Compiles CUDA C++ to PTX with explicit compiler options.
pub fn compile_ptx_with_opts(
    src: impl AsRef<str>,
    opts: CompileOptions<'_>,
) -> Result<Ptx, CompileError> {
    let bytes = compile(src.as_ref(), opts, Output::Ptx)?;
    let text = CString::from_vec_with_nul(bytes)
        .ok()
        .and_then(|s| s.into_string().ok())
        .filter(|s| !s.is_empty())
        .ok_or(CompileError::InvalidOutput(
            "NVRTC produced no valid PTX text",
        ))?;
    Ok(Ptx(text))
}

/// Compiles CUDA C++ to a native binary for a real architecture such as `sm_89`.
pub fn compile_cubin(src: impl AsRef<str>, arch: &str) -> Result<Cubin, CompileError> {
    compile_cubin_with_opts(
        src,
        CompileOptions {
            arch: Some(arch),
            ..Default::default()
        },
    )
}

/// Compiles CUDA C++ to a native binary. Set [`CompileOptions::arch`] to a real SM target.
pub fn compile_cubin_with_opts(
    src: impl AsRef<str>,
    opts: CompileOptions<'_>,
) -> Result<Cubin, CompileError> {
    let bytes = compile(src.as_ref(), opts, Output::Cubin)?;
    if bytes.is_empty() {
        return Err(CompileError::InvalidOutput(
            "NVRTC produced no CUBIN. Specify a real architecture such as sm_89.",
        ));
    }
    Ok(Cubin(bytes))
}

fn check(operation: &'static str, code: sys::nvrtcResult) -> Result<(), CompileError> {
    if code == sys::nvrtcResult_NVRTC_SUCCESS {
        Ok(())
    } else {
        Err(CompileError::Nvrtc { operation, code })
    }
}

enum Output {
    Ptx,
    Cubin,
    Log,
}

// Never expose the handle or allow recompilation between a size query and a read.
struct Program(sys::nvrtcProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of a successfully created program.
        // Destruction must not panic or mask the original compilation error.
        unsafe { sys::nvrtcDestroyProgram(&mut self.0) };
    }
}

impl Program {
    fn read(&self, output: Output) -> Result<Vec<u8>, CompileError> {
        type Size = unsafe extern "C" fn(sys::nvrtcProgram, *mut usize) -> sys::nvrtcResult;
        type Get = unsafe extern "C" fn(sys::nvrtcProgram, *mut c_char) -> sys::nvrtcResult;
        let (size, get, label): (Size, Get, &str) = match output {
            Output::Ptx => (sys::nvrtcGetPTXSize, sys::nvrtcGetPTX, "PTX"),
            Output::Cubin => (sys::nvrtcGetCUBINSize, sys::nvrtcGetCUBIN, "CUBIN"),
            Output::Log => (
                sys::nvrtcGetProgramLogSize,
                sys::nvrtcGetProgramLog,
                "program log",
            ),
        };
        let mut len = 0;
        // SAFETY: the program stays alive and unchanged for both calls. The
        // matching size query includes the terminator for text and logs.
        check(label, unsafe { size(self.0, &mut len) })?;
        let mut bytes = vec![0u8; len];
        if len != 0 {
            check(label, unsafe { get(self.0, bytes.as_mut_ptr().cast()) })?;
        }
        Ok(bytes)
    }
}

fn compile(src: &str, opts: CompileOptions<'_>, output: Output) -> Result<Vec<u8>, CompileError> {
    let string =
        |s: &str, message| CString::new(s).map_err(|_| CompileError::InvalidInput(message));
    let src = string(src, "NVRTC source contains a NUL byte")?;
    let name = opts
        .name
        .as_deref()
        .map(|s| string(s, "NVRTC filename contains a NUL byte"))
        .transpose()?;
    let options = opts.arguments();
    let args = options
        .iter()
        .map(|s| string(s, "NVRTC option contains a NUL byte"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut names = Vec::new();
    let mut headers = Vec::new();
    for (path, contents) in &opts.headers {
        names.push(string(path, "NVRTC header name contains a NUL byte")?);
        headers.push(string(contents, "NVRTC header source contains a NUL byte")?);
    }
    let pointers = |values: &[CString]| values.iter().map(|s| s.as_ptr()).collect::<Vec<_>>();
    let header_ptrs = pointers(&headers);
    let name_ptrs = pointers(&names);
    let arg_ptrs = pointers(&args);
    let header_count = headers
        .len()
        .try_into()
        .map_err(|_| CompileError::InvalidInput("too many NVRTC headers"))?;
    let arg_count = args
        .len()
        .try_into()
        .map_err(|_| CompileError::InvalidInput("too many NVRTC options"))?;
    if let Some(err) = sys::nvrtc_load_error() {
        return Err(CompileError::Unavailable(err));
    }
    let mut raw = ptr::null_mut();
    // SAFETY: the paired header arrays have the same count. All strings and
    // pointer arrays outlive the program, including on early returns.
    check("nvrtcCreateProgram", unsafe {
        sys::nvrtcCreateProgram(
            &mut raw,
            src.as_ptr(),
            name.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            header_count,
            header_ptrs.as_ptr(),
            name_ptrs.as_ptr(),
        )
    })?;
    let program = Program(raw);
    // SAFETY: the handle is live and the argument count matches the array.
    let code = unsafe { sys::nvrtcCompileProgram(program.0, arg_count, arg_ptrs.as_ptr()) };
    if code != sys::nvrtcResult_NVRTC_SUCCESS {
        let log = match program.read(Output::Log) {
            Ok(bytes) => {
                String::from_utf8_lossy(bytes.strip_suffix(&[0]).unwrap_or(&bytes)).into_owned()
            }
            Err(err) => format!("Could not retrieve NVRTC diagnostics: {err}"),
        };
        return Err(CompileError::Compilation { code, options, log });
    }
    program.read(output)
}
