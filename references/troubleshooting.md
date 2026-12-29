# Troubleshooting

**Every model call fails.** `claude auth status` must say logged in. Subscription limits also end
calls: wait, then `evolve run <name> --resume`. `ANTHROPIC_API_KEY` is ignored on purpose, so that a
search does not bill the API by surprise; pass `--api-key` to use it.

**Calls end without an answer.** Either the timeout or `max_budget_usd` in `config.yaml` was
reached. Raise it.

**Most candidates do not compile, or are incorrect.** `evolve status` counts the reasons and
`rejected.log` in the run's directory has the messages. The missing rule belongs in `system_message`.
On WGSL, use sonnet rather than haiku.

**Scores jump around.** Score the seed twice. If the two differ by more than a few percent, something else is
using the machine: a build, a browser, a video call, battery power, heat.

**"tract's source changed since this baseline was generated".** `evolve refresh <name>`. The
source files are compared as a whole, so an unrelated edit triggers it too; refresh then reports
"baseline unchanged".

**`evolve refresh` cannot dump or find a kernel.** tract changed the generator. The message names
the file to update. Do not paste a shader in by hand: the point is that the baseline is what tract runs.

**`... is not in linalg/src/routines.rs`, or the harness does not compile against tract.** The kit
follows tract main as of late December 2026, where each routine is a static such as `SILU_F32`.
Older checkouts do not have it. For newer ones, `_bind` in `adapter/tract_adapter.py` and
`ROUTINE` above it are the two places that know the registry's shape.

**Disk space.** `~/tract-evolve/build` can be deleted at any time. `evolve refresh` builds
tract-wgpu, which needs about 2 GB while it runs.

**Stopping a search.** End the `evolve run` process; the last checkpoint stays usable.

## What the patch changes in OpenEvolve

`patches/0001-claude-code-plain-generation.patch` adds two flags to the `claude -p` command of
OpenEvolve's `claude_code` provider:

- `--tools ""`: the model answers with text instead of starting an agent loop.
- `--safe-mode`: your CLAUDE.md, skills, hooks, plugins and MCP servers stay out of the prompt. On
  a machine with many of them, the same call went from about 60000 tokens of context to 216. It also means
  two contributors running the same search send the same prompt.

`setup.sh` pins the OpenEvolve commit the patch was made for. To move to a newer one, change
`OPENEVOLVE_COMMIT` and run it again; it stops if the patch no longer applies.
