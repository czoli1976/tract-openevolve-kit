# Adding a target

A kernel directory, in `~/tract-evolve/kernels/<name>`, holds:

| File | Role |
|---|---|
| `kernel.json` | what to build, the shapes, their weights, the tolerance |
| `seed.*` or `baseline.*` | the program the search starts from (`"seed"` in `kernel.json` names it) |
| `config.yaml` | OpenEvolve settings, and the prompt in `system_message` |
| `evaluator.py` | forwards to `adapter/tract_adapter.py`; the same three lines everywhere |

## A CPU routine the registry exposes

`evolve new` covers every routine that works on one slice: element-wise, with or without a scalar,
reductions and map-reductions, in f32 and f16. Keys of `kernel.json`:

- `routine`: the static's name in `linalg/src/routines.rs`
- `target`: `native` or `wasm`; `rustflags` overrides the compiler flags, for example
  `"-C target-feature=+simd128,+relaxed-simd"`
- `lengths`: slice lengths to time; `range`: input values, uniform between the two
- `param`: the scalar, or `"max"` for the slice's maximum
- `tolerance`: `[atol, rtol]`; `check_specials`: test NaN and infinities (on for element-wise)
- `forbid`: words that may not appear, for example `["unsafe"]`. Threads, printing and calls to
  tract-linalg are always refused

Matmul kernels, depthwise and binary kernels have other signatures: they need their own `main.rs`.
Start from `adapter/linalg/src/main.rs` and keep its structure: guarded buffers, odd lengths,
unaligned starts, alternating timing, the best of many rounds.

## A WGSL kernel

1. Copy `adapter/wgpu-host/src/bin/gemv_pair.rs`. Reproduce tract's bindings and uniform layout
   **exactly**, from the kernel's file in `wgpu/src/kernels`. Compute the reference in f64. The
   `compare` function of `src/lib.rs` does the rest: it checks both kernels, then times them in
   alternation, many dispatches to a pass.
2. Add the kernel to `tools/dump-shader/src/main.rs`, with the epilogue your host binds.
3. In `kernel.json`: `"backend": "wgpu"`, `"host"` (the binary's name, which is also the dump tool's argument),
   `"contract"` (strings that must stay in the source), `"baseline_sources"` (tract files whose
   change makes the baseline stale), `"shapes"` taken from a real model, and `"checks"`: sizes
   that are verified but not timed. Timed shapes tend to be round numbers, so this is where a
   missing tail, an ignored offset or an ignored stride gets caught. Use the smallest divisors
   tract guarantees and nothing rounder.
4. If candidates may choose their dispatch, let them declare it in a comment the host reads, as
   `//WG:` and `//BLOCK:` do in the matmul harness (see `_directives` in the adapter).
5. `evolve refresh <name>`, then `evolve score <name>`: the baseline against itself must give 1.0
   within a few percent, on each shape too. If not, fix the timing before anything else.
6. Break the baseline on purpose (drop a tail, an offset, a barrier) and score each version. A
   harness that accepts one of them will be exploited.

## A Metal kernel

`adapter/metal/reduce_nd3.swift` compiles the candidate and the baseline at run time in one
process. Copy it, change the buffers, the dispatch and the reference, and teach
`adapter/baselines.py` to extract the kernel from `nn_ops.metal`.

## Any other backend

Add a function to `BACKENDS` in `adapter/tract_adapter.py`. It receives the spec, the directory and the
candidate's path, raises `Rejected` for a bad candidate and `SetupError` for a broken machine, and
returns `score`, `per` (speedup by shape) and `detail` (text shown to the model). There is no CUDA
harness yet.
