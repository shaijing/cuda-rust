# cuda-oxide-codegen

Rustc-independent PTX backend.

It accepts a module already assembled from cuda-oxide's `dialect-mir` and
`dialect-nvvm` operations and produces PTX through the same MIR preparation,
lowering, and LLVM tooling as the rustc frontend uses. The only supported
public surface is the `experimental` module.

The point is the absence of a dependency: this crate has **no rustc linkage**.
It needs neither `rustc_private` nor a toolchain pin matched to
`rustc_driver`, so a caller that can build the IR itself can reach PTX without
the compiler-plugin machinery `rustc-codegen-cuda` requires.

The v1 surface may change.

## Embedding LLVM

Use `experimental::lower_to_llvm_ir(module, &options, llvm_major)` to consume
a module and get an owned `LlvmArtifact`. Supply the major version of the
LLVM library that will parse the text. This path requires no LLVM executables,
CUDA toolkit discovery or temporary files. If you already have a `Compiler`,
`compiler.lower_to_llvm_ir(module, &options)` uses its recorded LLVM major.

The artifact contains NVPTX LLVM assembly before LLVM linking and optimization.
The caller owns the remaining steps.

1. Parse `llvm_ir()` in memory. Use `target().sm()` as the target CPU and
   `ptx_feature()` as the optional ISA feature. Match the short-pointer data
   layout in the module with NVPTX short-pointer mode.
2. With `Linking::Libdevice`, link CUDA math bitcode when `needs_libdevice()`
   is true. Resolve all remaining CUDA math calls before loading PTX.
   Other unresolved device functions fail export.
3. Preserve `public_symbols()` during internalization. Run the requested
   optimization passes in the consuming LLVM library. Keep FMA contraction
   consistent with the original compile options.
4. After linking or optimizing, call `ptx_feature_for(final_ir)` on the final
   LLVM assembly to recheck hardware and PTX requirements. Use its returned
   feature for emission. This check does not verify LLVM syntax or linkage.

For the exact LLVM switches used by the file-based backend, see
[`ptx.rs`](src/ptx.rs). In particular, the backend disables switch lookup
tables and two branch layout passes to avoid invalid GPU code.
