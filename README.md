# tract-openevolve-kit

Evolve [tract](https://github.com/sonos/tract)'s compute kernels with
[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), driven by Claude Code.

A language model rewrites a kernel, a harness compiles it, checks it and times it against the
kernel tract ships today, and the best programs seed the next round. This kit supplies what is
specific to tract: the harnesses, the prompts, the baselines, and a Claude Code skill that knows
the whole procedure, including when not to bother.

It is an independent project, not part of tract.

| Backend | What you can evolve |
|---|---|
| CPU, `tract-linalg` | any slice routine of the registry in f32 or f16: activations, reductions, softmax. Native or wasm `simd128` |
| `tract-wgpu` (WGSL) | `matmul_blocked`, `gemv_pair` |
| `tract-metal` | `reduce_nd3` |

Matmul micro-kernels, depthwise and CUDA have no harness yet;
[`references/new-harness.md`](references/new-harness.md) explains how to add one.

## Install

You need git, a Rust toolchain, Python 3.10 or later (or [uv](https://docs.astral.sh/uv)), and
[Claude Code](https://claude.com/claude-code), logged in. Metal kernels need a Mac with Xcode's
command line tools; wasm needs `rustup target add wasm32-wasip1` and [wasmtime](https://wasmtime.dev).

    git clone https://github.com/czoli1976/tract-openevolve-kit ~/.claude/skills/evolve-tract-kernel
    ~/.claude/skills/evolve-tract-kernel/setup.sh --tract ~/path/to/your/tract

Without `--tract`, the kit keeps its own clone of tract main. Everything it creates goes in
`~/tract-evolve` (or `$TRACT_EVOLVE_HOME`): delete that directory and the clone to uninstall.

## Use it from Claude Code

Start a new session and ask, for instance:

> Which tract kernels are worth optimizing on this machine?

> Evolve tract's `SILU_F32` for wasm.

The skill picks up from there. It asks nothing of your tract checkout beyond reading it.

## Use it by hand

    alias evolve=~/.claude/skills/evolve-tract-kernel/evolve

    evolve doctor                              # is everything installed?
    evolve targets                             # which CPU routines run which kernel here
    evolve new silu --routine SILU_F32         # prepare a target, then write its seed.rs
    evolve score silu                          # speedup of the seed over tract's kernel
    evolve run silu -n 30                      # search
    evolve status silu                         # progress, and why candidates were rejected
    evolve verify silu                         # measure the winner again, properly
    evolve refresh --main                      # follow tract main

## Reading the scores

A score is the speedup over tract's current kernel, both timed in turn in the same evaluation: 1.0 is parity. A candidate
that does not compile or gives a wrong result scores 0.

The best score of a search is the luckiest of many noisy measurements. Only `evolve verify`
counts, on an idle machine, and then only a benchmark of tract itself on a real model.
[`references/known-results.md`](references/known-results.md) lists what has already been tried,
including what failed.

## Following tract main

The GPU baselines are generated from tract's own sources, and each records the commit it came
from. When those sources change, `evolve` warns that the baseline is stale; `evolve refresh`
regenerates it from your checkout, and `evolve refresh --main` from the latest tract main, in the
kit's own clone. CPU baselines are never stale: the harness links against your checkout.

## What it costs, and what it runs

- Each iteration is one call to `claude -p` on your own Claude subscription. `config.yaml` sets the
  model and a spending cap per call. `evolve run --api-key` uses `ANTHROPIC_API_KEY` instead.
- **It compiles and runs code written by a model, on your machine, without a sandbox.** Native CPU
  candidates are ordinary Rust. Run it where you would run a stranger's pull request.
- The model calls themselves have no tools: they cannot read your files or run commands.

## The OpenEvolve patch

`setup.sh` installs a pinned OpenEvolve commit and applies one patch,
[`0001-claude-code-plain-generation.patch`](patches/0001-claude-code-plain-generation.patch). It
runs `claude -p` with no tools and none of your personal configuration (CLAUDE.md, hooks, plugins,
MCP servers). A call then carries a few hundred tokens of overhead instead of about 60,000, and
a search no longer depends on whose machine it runs on.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your
option, like tract. The baselines in `kernels/` are derived from tract, under the same terms. The
patch applies to OpenEvolve, which is under Apache-2.0 and is not redistributed here.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
