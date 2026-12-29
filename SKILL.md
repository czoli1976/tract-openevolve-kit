---
name: evolve-tract-kernel
description: Write or speed up a compute kernel of tract (sonos/tract) by evolutionary search with OpenEvolve, using the Claude CLI as the model. Covers tract-linalg CPU routines (activations, reductions, softmax; NEON, AVX, wasm simd128), tract-wgpu WGSL kernels and Metal kernels. Use when asked to optimize, tune, vectorize, unroll or evolve a tract kernel, to find which tract kernels are worth optimizing, to set up or run OpenEvolve on tract, or to refresh kernel baselines from tract main. Not for graph rewrites, dispatch rules or memory copies.
---

# Evolving a tract kernel

The command line is `${CLAUDE_SKILL_DIR}/evolve`, written `evolve` below. It keeps its state
(OpenEvolve, builds, kernel directories, runs) in `~/tract-evolve`, or `$TRACT_EVOLVE_HOME`.

Every score is a **speedup over the kernel tract ships**, both timed round-robin in the same
evaluation: 1.0 is parity. A wrong, crashing or non-compiling candidate scores 0.

## 0. Is it set up?

Run `evolve doctor`. If it says "not set up yet", run `${CLAUDE_SKILL_DIR}/setup.sh` (add
`--tract <path>` to measure against the user's checkout; without it the kit keeps its own clone of
tract main). It downloads OpenEvolve and its Python dependencies, so tell the user first. If
`claude` is not logged in, only the user can do that.

## 1. Pick a target, and try to rule it out

Most kernels are not worth a search. Before anything else:

- Read `references/known-results.md`: several obvious candidates were tried and lost.
- CPU: `evolve targets` shows what tract runs on this machine. "Settled" is closed on purpose.
- The kernel must matter: profile a real model (`tract <model> dump --profile`). Under 2 or 3 % of
  the time, stop and say so.
- It must have headroom. Disassemble it: LLVM may have vectorized the portable version already. A
  kernel limited by memory bandwidth has nothing to gain from fewer instructions.

`references/method.md` has the details, with the reasoning behind each rule.

## 2. Prepare the kernel

- **CPU routine**: `evolve new <name> --routine SILU_F32 [--wasm] [--range LO HI] [--lengths ...]`,
  then write `seed.rs` in the directory it prints.
- **Bundled GPU kernels**: `wgpu_matmul_blocked`, `wgpu_gemv_pair`, `metal_reduce_nd3`. Run
  `evolve refresh` first so that the baseline, which is also the seed, is tract's current kernel.
  `evolve refresh --main` updates the kit's own clone to sonos/tract main and measures against it.
- **Anything else**: write a harness, following `references/new-harness.md`.

**The seed decides the outcome.** The search tunes schedules (unrolling, accumulators, tile and
workgroup sizes); it rarely invents a technique. Seeded with scalar code it tends to stay scalar.
Write the vectorized or restructured version yourself, make it correct, then let the search tune it.

Check `evolve score <name>`: the seed must be accepted. Then read `config.yaml`, above all its
`system_message`, which is all the model knows: add the facts you measured and the ideas to try.

## 3. Search

Tell the user what it costs before starting: `-n 30` is 30 model calls on their Claude
subscription (haiku for CPU, sonnet for GPU by default), and the machine must stay idle.

    evolve run <name> -n 30        # run it in the background
    evolve status <name>           # evaluated, correct, best, why candidates were rejected
    evolve run <name> -n 30 --resume

Try `-n 3` first. If most candidates are rejected, read the reasons: they usually name a rule
missing from `system_message`. Add it and restart rather than letting it run. No improvement over
about 10 evaluations means a plateau: change the seed or the idea, not the iteration count.

## 4. Verify, or it did not happen

The best score of a search is the luckiest of many noisy timings. `evolve verify <name>`
re-measures the best program and the seed in alternation. Report that number, never the search's.
Then read the program yourself:

- same signature and contract, nothing assumed that tract does not guarantee (a divisor of k, an
  alignment, a contiguous axis);
- no gain that comes from what the harness fails to check;
- no regression hidden behind the mean: look at every shape.

If it is not a win, say so plainly. A clean negative result is worth recording.

## 5. Port it to tract

- Read tract's `AGENTS.md` in full first and follow it: it is strict about comments, commit messages, pull
  request size and `unsafe`, and it wins over anything here.
- Rewrite the program in tract's own terms: the `routine_*!` and `submit_routine!` macros in linalg, the shader
  generator in `wgpu/src/kernels`, the templates in `nn_ops.metal`. Remove what the search left behind.
- Run tract's tests for that crate, then bench tract itself, before and after, on a real model and
  on models that do not use the kernel. A microbenchmark win that does not show there is not a win.
- Do not push, open a pull request or post numbers without the user's go-ahead. The author has to
  understand the kernel: explain why it is faster.

## When something breaks

`references/troubleshooting.md`: rejected or missing model answers, noisy scores, stale baselines,
a generator whose signature changed, disk space.
