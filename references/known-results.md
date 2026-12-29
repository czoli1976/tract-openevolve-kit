# Known results

Read this before choosing a target. Measured between August and October 2026, mostly on an Apple
M1 Pro, sometimes confirmed on an M4. tract has moved since: a negative result says where not to
start, not that nothing can ever be found. Speedups are microbenchmarks of the kernel alone.

## Already in tract

These came out of such searches. Their current form is what the bundled baselines contain.

| Kernel | What won | Kernel speedup |
|---|---|---|
| wgpu `gemv_pair` | unrolling both sums by 10, the second into ten accumulators | 1.85x |
| wgpu `matmul_blocked` | unrolling k by 8 into the same four accumulators, 192 threads per workgroup | 1.41x |
| wgpu depthwise convolution, 3x3 only | deleting the workgroup-memory halo; it loses from 7x7 up | 1.16x |
| Metal `softmax_nd3`, contiguous axis | one pass with a running maximum instead of three, four-wide loads | about 1.7x |
| Metal `reduce_nd3` | wider threadgroups when there are few outputs, 32-bit indices | 2.15x on average, 7x when starved |

## Tried, no gain

| Target | Why |
|---|---|
| wasm `simd128` sigmoid and tanh | the generic kernels are already vectorized and limited by operation count; four parallel chains gave exactly 1.00x. Only relaxed-simd's fused multiply-add helps |
| arm64 GRU cell (sigmoid and tanh fused in one pass) | 0.86x to 0.98x: separate passes hide the divide latency better |
| Metal `gelu` | limited by bandwidth: 2.2x in cache, 1.00x on large buffers |
| Metal `scaled_masked_softmax` | already reads memory once; four-wide loads gave 1.03x |
| Metal `rms_norm` | already four-wide and at the bandwidth limit |
| wgpu subgroup operations in dense convolution and matmul | best candidate 1.35x slower: a shuffle costs as much as a workgroup-memory load on Apple GPUs |

## Facts that transfer

- Apple GPUs emulate 64-bit integer arithmetic: `size_t` indices in an inner loop cost 1.2x to 1.4x on short rows.
- For kernels with one threadgroup per output, what matters is threadgroups **per GPU core**, not
  their absolute number: below about 32 per core the GPU is starved. Do not tune a threshold on one machine.
- f16 values other than NaN order correctly as sign-magnitude integers, so a maximum needs
  no conversion to f32. On wasm that was worth over 20x against scalar code.
- On wasm, safe lane constructors over `chunks_exact` were faster than `v128_load` through pointers.
- In a Rust polynomial evaluated per element, explicit `mul_add` was worth 27 % on arm64: LLVM does not
  fuse on its own. In a dot-product loop it gained nothing.
