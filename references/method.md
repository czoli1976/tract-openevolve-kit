# Method

What repeated searches on tract kernels taught, and why the kit works the way it does.

## Screening a target

Ruling a kernel out takes minutes, a search takes an hour. Check in this order.

1. **Does it matter?** Take its share of a real model's time. Halving a kernel that is 1.7 % of the
   frame cannot be seen.
2. **What does tract really run?** `evolve targets` names the kernel dispatched on this machine.
   Beating a generic fallback that this machine never runs proves nothing.
3. **Is it already vectorized?** Portable Rust is often compiled to good SIMD. Elementwise maps
   usually are; floating-point reductions are not, because LLVM may not reorder the additions.
4. **What limits it?**
   - *Latency of a dependency chain* (a sum in one accumulator, a loop that is not unrolled): real
     headroom, and what the search is best at.
   - *Number of operations* (a polynomial already spread over parallel chains): only fewer
     operations help, such as fused multiply-add.
   - *Memory bandwidth* (one read and one write per element on large buffers): no headroom, unless
     the number of passes over memory can drop.
   - *Occupancy* (a GPU dispatch with too few threads): large headroom, in the dispatch rule more
     than in the kernel.
5. **Hand-sketch the idea.** If a rough version of the technique is not faster, tuning it will not
   save it. If it is, that sketch is the seed.

## What the search is good for

It reliably finds unrolling depth, number of accumulators, reduction trees, tile shapes, workgroup
sizes and useless work to delete. Twice, on wasm f16 kernels, it was given a scalar seed and never wrote one
vector instruction; given a hand-written vector kernel, it improved it at once.

## Why scores are ratios

Absolute throughput moves by tens of percent with load, temperature and clocks. Candidate and
baseline are timed in alternation, so the disturbance hits both. The kit also takes one lock per machine
around every build and timing: model calls run in parallel, measurements never do.

The CPU and Metal scores are the **minimum** over shapes, so a candidate cannot buy a gain on one
shape with a loss on another. The WGSL scores weight each shape by how often a model runs it, so
check the shapes one by one in `evolve verify`.

## Ways to be fooled

- **Selection bias.** The maximum of a hundred noisy scores is above the truth. Only `evolve verify` counts.
- **Cached buffers.** A pointwise GPU kernel once showed 2.2x on a small buffer and 1.00x on one
  larger than the caches. Use realistic sizes.
- **A gate that is too narrow.** The search exploits whatever is not checked: an approximation
  that fails outside the tested range, a tail that assumes a divisor, an operator that is not
  instantiated in the harness. List what tract may pass, and test that.
- **A weak baseline.** Transcribing tract's kernel by hand is how a comparison goes wrong. That is
  why the CPU harness links tract-linalg and the shader baselines are generated.
- **Counting lines.** Rewarding short code gets one-line functions and code moved out of sight.
  Tidy the winner by hand.

## Accuracy

By default a result must be within tract's `Approximate` tolerance of the kernel tract runs:
`|a - b| <= 1e-4 + 5e-4 * |b|` for f32, `1e-3 + 5e-3 * |b|` for f16. Set `"tolerance": [atol, rtol]`
in `kernel.json` to tighten it; `[0, 0]` asks for equal values, which is the right gate for max, min and
anything meant to change speed only. For softmax and attention, passing this gate is not enough:
check the output of a real language model too.

## Settings worth knowing

- `llm.models[].name`: haiku is quick and good enough for CPU kernels. On WGSL it produced mostly
  invalid kernels, which is why the GPU configurations use sonnet with a long timeout.
- `llm.models[].max_budget_usd` is a hard limit per call: a call over it returns nothing.
- `max_code_length`: OpenEvolve's default of 10000 characters rejects wide unrolls.
- `parallel_evaluations: 4`: more parallel calls get throttled and gain little.
- `diff_based_evolution: false`: whole files are more reliable than diffs at this size.
