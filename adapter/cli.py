"""The kit's command line. `evolve <command> --help` documents each command."""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import baselines
import tract_adapter as ta
from tract_adapter import HOME, KIT, Rejected, SetupError

KERNELS = HOME / "kernels"
RUNS = HOME / "runs"
VENV_BIN = HOME / "venv/bin"
SUFFIX = {"linalg": "rs", "wgpu": "wgsl", "metal": "metal"}


def kernel_dir(name):
    d = KERNELS / name
    if not (d / "kernel.json").exists():
        have = ", ".join(sorted(p.parent.name for p in KERNELS.glob("*/kernel.json"))) or "none"
        raise SetupError(f"no kernel `{name}` in {KERNELS} (have: {have})")
    return d


def install_kernels():
    """Copies the bundled kernels out of the kit. On an update, what must match the harness is
    replaced; the prompt and the baseline, which contributors edit and refresh, are kept."""
    KERNELS.mkdir(parents=True, exist_ok=True)
    for src in (KIT / "kernels").iterdir():
        dst = KERNELS / src.name
        if not (src / "kernel.json").exists():
            continue
        if not dst.exists():
            shutil.copytree(src, dst)
            continue
        for name in ("kernel.json", "evaluator.py"):
            new, old = src / name, dst / name
            if old.exists() and old.read_bytes() != new.read_bytes():
                shutil.copy(old, dst / f"{name}.old")
                print(f"{src.name}: {name} updated, yours kept as {name}.old")
            shutil.copy(new, old)


def seed_of(d):
    spec = ta.load_spec(d)
    return d / spec.get("seed", f"seed.{SUFFIX[spec['backend']]}")


def warn_if_stale(d):
    why = baselines.stale(d, ta.tract_dir()) if "baseline_sources" in ta.load_spec(d) else None
    if why:
        print(f"WARNING: {why}", file=sys.stderr)


def claude_env(keep_api_key):
    """`claude -p` refuses or behaves differently when it believes it runs inside Claude Code, and
    an exported API key would silently bill the API instead of the subscription."""
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    if not keep_api_key:
        env.pop("ANTHROPIC_API_KEY", None)
    return env


def claude_status():
    exe = shutil.which("claude")
    if not exe:
        return False, "claude CLI not on PATH: npm i -g @anthropic-ai/claude-code"
    p = subprocess.run([exe, "auth", "status"], capture_output=True, text=True, env=claude_env(False))
    try:
        ok = json.loads(p.stdout).get("loggedIn", False)
    except json.JSONDecodeError:
        return True, "could not read `claude auth status`; the first call will tell"
    return ok, "logged in" if ok else "not logged in: run `claude` once and use /login"


def cmd_doctor(_):
    bad = 0

    def line(ok, what, detail):
        nonlocal bad
        bad += ok is False
        print(f"{'ok  ' if ok else 'n/a ' if ok is None else 'FAIL'}  {what:14} {detail}")

    def tool(name, why, needed):
        path = shutil.which(name)
        line(True if path else False if needed else None, name, path or why)

    tool("cargo", "https://rustup.rs", True)
    tool("git", "needed", True)
    ok, detail = claude_status()
    line(ok, "claude", detail)
    provider = next(HOME.glob("venv/lib/python3*/site-packages/openevolve/llm/claude_code.py"), None)
    patched = provider is not None and "--safe-mode" in provider.read_text()
    line(patched, "openevolve", "patched" if patched else "missing or unpatched: run setup.sh")
    try:
        t = ta.tract_dir()
        line(True, "tract", f"{t} ({baselines.commit(t)}), {len(ta.routines(t))} CPU routines")
        for d in sorted(KERNELS.glob("*/")):
            if (d / "baseline.json").exists():
                why = baselines.stale(d, t)
                line(None if why else True, d.name, why or "baseline matches this tract")
    except SetupError as e:
        line(False, "tract", str(e))
    try:
        line(True, "wasmtime", ta.find_wasmtime())
    except SetupError as e:
        line(None, "wasmtime", f"{e}; only for wasm kernels")
    tool("swiftc", "only for Metal kernels", False)
    return 1 if bad else 0


def cmd_targets(args):
    tract = ta.tract_dir()
    crate = ta.BUILD / f"targets-{args.target}"
    with ta.machine_lock():
        ta.linalg_crate(crate, tract)
        # The harness binary is not built here; cargo only wants its modules to exist.
        cmd = ["cargo", "build", "--release", "-q", "--bin", "targets"]
        out = ta.cargo_target_dir(args.target)
        if args.target == "wasm":
            cmd += ["--target", ta.WASM_TARGET]
            exe = [ta.find_wasmtime(), out / ta.WASM_TARGET / "release/targets.wasm"]
        else:
            exe = [out / "release/targets"]
        built = subprocess.run(cmd, cwd=crate, env=ta.cargo_env(args.target), capture_output=True, text=True)
        if built.returncode:
            raise SetupError(built.stderr[-3000:])
    lines = subprocess.run([str(c) for c in exe], capture_output=True, text=True, check=True).stdout
    known = ta.routines(tract)
    rows = []
    for name, dt, code, kernel, standing, why in (x.split("\t") for x in lines.splitlines()):
        static = f"{name}_{dt}".upper()
        rows.append((["portable", "none", "arch"].index(code), static, code, kernel, standing, why, static in known))
    print(f"{'ROUTINE':26} {'evolve new':10} {'CODE':9} {'KERNEL HERE':42} {'STANDING':14} SETTLED BECAUSE")
    for _, static, code, kernel, standing, why, supported in sorted(rows):
        print(f"{static:26} {'yes' if supported else '-':10} {code:9} {kernel:42} {standing:14} {why}".rstrip())
    print("\nportable: no kernel written for this architecture, which is not yet a gap: LLVM may vectorize it\n"
          "already, so profile and disassemble first. Settled: closed on purpose, do not reopen.\n"
          "Routines without `evolve new` need a harness of their own: see references/new-harness.md.")


ARCH_NOTES = {
    "aarch64": """\
    TARGET: aarch64. NEON is always there: use `std::arch::aarch64` intrinsics inside `unsafe`.
    Do not use fp16, dotprod, SVE or SME unless guarded by `is_aarch64_feature_detected!`.""",
    "x86_64": """\
    TARGET: x86_64, compiled for the baseline CPU. AVX2/FMA or AVX-512 code must sit in an
    `unsafe fn` carrying `#[target_feature(enable = "avx2,fma")]` (or the avx512 features), called
    behind `is_x86_feature_detected!`, with a plain fallback. The std caches the detection.""",
    "wasm": """\
    TARGET: wasm32 with +simd128, run in wasmtime. Use `std::arch::wasm32`; its arithmetic
    intrinsics are safe functions. Build vectors from `chunks_exact` with the lane constructors
    (`f32x4(..)`, `i16x8(..)`), not `v128_load`. There is no f16 arithmetic: widen to f32 or work
    on the bits. `unsafe` is rejected.""",
}

CONTRACTS = {
    "ew": "rewrites every element of `x` in place",
    "ew_param": "rewrites every element of `x` in place, given one scalar parameter",
    "reduce": "folds `x` to one value",
    "map_reduce": "rewrites every element of `x` in place and returns the sum of what it wrote",
}

CONFIG = """\
max_iterations: 30
checkpoint_interval: 1          # small files, and a stopped search loses nothing
language: "{language}"
diff_based_evolution: false     # one small file: full rewrites are more robust than diffs
max_code_length: 40000          # the default, 10000, silently rejects wide unrolls

llm:
  provider: "claude_code"
  models:
    - name: "{model}"
      weight: 1.0
      max_tokens: 16000
      max_budget_usd: {budget}      # per call; a call that goes over it is lost, not truncated
      timeout: {timeout}
      retries: 1

prompt:
  num_top_programs: 3
  include_artifacts: true       # compiler errors, wrong elements and per-shape speedups
  system_message: |
{system}

database:
  population_size: 60
  num_islands: 3

evaluator:
  timeout: 1800                 # includes waiting for the machine lock
  max_retries: 0                # a rejected candidate stays rejected
  parallel_evaluations: 4       # parallel model calls; timing itself is serialised
  cascade_evaluation: false
"""

EVALUATOR = '''"""OpenEvolve fitness: speedup over the kernel tract ships. See adapter/tract_adapter.py."""
from tract_adapter import evaluate_kernel


def evaluate(program_path):
    return evaluate_kernel(__file__, program_path)
'''


def cmd_new(args):
    tract = ta.tract_dir()
    known = ta.routines(tract)
    if args.routine not in known:
        raise SetupError(f"unknown routine {args.routine}; `evolve targets` lists them")
    shape, t = known[args.routine]
    d = KERNELS / args.name
    if d.exists():
        raise SetupError(f"{d} already exists")
    signature = ta.SIGNATURES[shape].format(t=t)
    arch = "wasm" if args.wasm else ta.host_arch()
    spec = {"backend": "linalg", "routine": args.routine, "target": "wasm" if args.wasm else "native",
            "lengths": args.lengths, "range": args.range}
    if args.wasm:
        spec["forbid"] = ["unsafe"]
    if shape == "map_reduce":
        spec["param"] = "max"
    elif shape == "ew_param":
        spec["param"] = 0.37
    system = f"""\
    You are optimizing one CPU kernel of tract, a neural network inference engine in Rust. It
    replaces tract's `{args.routine}`: it {CONTRACTS[shape]}.

    FIXED CONTRACT: the file defines `{signature}`. Return the COMPLETE file, with the
    EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers. Only core/std{' and `half::f16`' if t == 'f16' else ''} may be used.
    Slices have any length and any alignment. Never touch memory outside the slice.

    SCORE: tract's time / your time, the MINIMUM over slice lengths {args.lengths}; 1.0 is parity
    with the kernel tract runs today on this machine. Anything incorrect scores 0: results are
    compared with tract's on lengths 1 to 4096, at four alignments, with NaN and infinities.

{ARCH_NOTES.get(arch, f'    TARGET: {arch}.')}

    WHAT USUALLY WINS: several independent accumulators or interleaved chains, to hide latency;
    wider unrolling with a cheap tail; tree-shaped horizontal reductions; fused multiply-add;
    fewer instructions per element. Short slices count as much as long ones, so keep setup small.
"""
    d.mkdir(parents=True)
    (d / "kernel.json").write_text(json.dumps(spec, indent=2) + "\n")
    (d / "evaluator.py").write_text(EVALUATOR)
    (d / "config.yaml").write_text(CONFIG.format(
        language="rust", model="haiku", budget="0.50", timeout=600, system=system.rstrip()))
    half = "use half::f16;\n\n" if t == "f16" else ""
    (d / "seed.rs").write_text(
        f"{half}// EVOLVE-BLOCK-START\n{signature} {{\n    todo!()\n}}\n// EVOLVE-BLOCK-END\n")
    source = _generic_source(tract, args.routine)
    print(f"created {d}\n"
          f"1. write a CORRECT seed in {d}/seed.rs, vectorized if you know how: the search tunes a\n"
          f"   technique far better than it finds one. tract's portable version: {source}\n"
          f"2. check kernel.json: `range` must cover the inputs the routine really sees\n"
          f"3. evolve score {args.name}")


def _generic_source(tract, routine):
    text = (tract / "linalg/src/routines.rs").read_text()
    m = re.search(rf"pub {routine}:.*?crate::generic::([a-z0-9_:]+)::", text, re.S)
    return f"{tract}/linalg/src/generic/{m[1].replace('::', '/')}.rs" if m else f"{tract}/linalg/src/generic"


def show(r):
    print(f"score {r['score']:.4f}  (1.0 = tract today)")
    for shape, ratio in r["per"].items():
        print(f"  {shape:>40}  {ratio:.3f}x")


def cmd_score(args):
    d = kernel_dir(args.kernel)
    warn_if_stale(d)
    try:
        r = ta.score(d, args.file or seed_of(d))
    except Rejected as e:
        print(f"REJECTED ({e.kind}): {e}")
        return 1
    show(r)
    return 0


def cmd_run(args):
    d = kernel_dir(args.kernel)
    warn_if_stale(d)
    ok, detail = claude_status()
    if not ok:
        raise SetupError(detail)
    seed = Path(args.seed).resolve() if args.seed else seed_of(d)
    print("checking the seed...", flush=True)
    try:
        print(f"seed scores {ta.score(d, seed)['score']:.4f}", flush=True)
    except Rejected as e:
        raise SetupError(f"the seed is rejected, fix it first ({e.kind}): {e}") from None
    if args.resume:
        previous = latest_run(args.kernel)
        points = sorted(previous.glob("checkpoints/checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
        if not points:
            raise SetupError(f"{previous} has no checkpoint to resume")
        out, extra = previous, ["--checkpoint", points[-1]]
    else:
        out, extra = RUNS / args.kernel / time.strftime("%Y%m%d-%H%M%S"), []
    out.mkdir(parents=True, exist_ok=True)
    env = claude_env(args.api_key)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(KIT / "adapter"), env.get("PYTHONPATH")]))
    env["TRACT_EVOLVE_RUN"] = str(out)
    cmd = [VENV_BIN / "openevolve-run", seed, d / "evaluator.py", "--config", d / "config.yaml",
           "--output", out, "--iterations", args.iterations, *extra]
    print(f"output: {out}\nlog:    {out}/run.log", flush=True)
    with open(out / "run.log", "a") as log:
        # Run from the output directory: the model CLI inherits it, and it holds no project files.
        code = subprocess.run([str(c) for c in cmd], cwd=out, env=env, stdout=log, stderr=log).returncode
    if code:
        print(f"openevolve-run exited with {code}; see the log")
    status(args.kernel, out)
    return code


def latest_run(name):
    runs = sorted(p for p in (RUNS / name).glob("*") if p.is_dir())
    if not runs:
        raise SetupError(f"no run of {name} yet")
    return runs[-1]


def best_of(out, d):
    ext = SUFFIX[ta.load_spec(d)["backend"]]
    places = [out / "best", *sorted(out.glob("checkpoints/checkpoint_*"), key=lambda p: -int(p.name.split("_")[1]))]
    return next((p / f"best_program.{ext}" for p in places if (p / f"best_program.{ext}").exists()), None)


def status(name, out):
    d = kernel_dir(name)
    log = (out / "run.log").read_text() if (out / "run.log").exists() else ""
    scores, failures = [], {}
    for score_ in re.findall(r"Metrics: .*?combined_score=([0-9.]+)", log):
        scores.append(float(score_))
    rejected = out / "rejected.log"
    for line in rejected.read_text().splitlines() if rejected.exists() else []:
        kind = line.split(":")[0]
        failures[kind] = failures.get(kind, 0) + 1
    calls = len(re.findall(r"Claude (?:Code )?CLI (?:error|timeout)", log))
    print(f"run {out}\n  evaluated {len(scores)}, correct {sum(s > 0 for s in scores)}, "
          f"best in search {max(scores, default=0):.4f}, rejected {failures or 'none'}, failed model calls {calls}")
    if failures:
        print(f"  why, one per line: {rejected}")
    best = best_of(out, d)
    if best:
        print(f"  best program: {best}\n  next: evolve verify {name}")
    else:
        print("  no checkpoint yet")


def cmd_status(args):
    status(args.kernel, latest_run(args.kernel))


def cmd_verify(args):
    """The search picks the luckiest of many noisy timings, so its own number is biased upwards."""
    d = kernel_dir(args.kernel)
    warn_if_stale(d)
    candidate = Path(args.file) if args.file else best_of(latest_run(args.kernel), d)
    if not candidate:
        raise SetupError("no best program yet")
    seed = seed_of(d)
    print(f"candidate {candidate}\nreference {seed}\n{args.rounds} interleaved rounds; keep the machine idle")
    got = {"candidate": [], "reference": []}
    shapes = {}
    for i in range(args.rounds):
        for who, path in (("candidate", candidate), ("reference", seed)):
            try:
                r = ta.score(d, path)
            except Rejected as e:
                print(f"VERDICT: the {who} is REJECTED ({e.kind}): {e}")
                return 1
            got[who].append(r["score"])
            if who == "candidate":
                for shape, ratio in r["per"].items():
                    shapes.setdefault(shape, []).append(ratio)
        print(f"  round {i + 1}: candidate {got['candidate'][-1]:.3f}  reference {got['reference'][-1]:.3f}", flush=True)
    for shape, ratios in shapes.items():
        print(f"  {shape:>40}  median {statistics.median(ratios):.3f}x  worst {min(ratios):.3f}x")
    c, s = got["candidate"], got["reference"]
    print(f"candidate median {statistics.median(c):.3f} [{min(c):.3f}, {max(c):.3f}]; "
          f"seed median {statistics.median(s):.3f} [{min(s):.3f}, {max(s):.3f}]   (1.0 = tract today)")
    slower = [shape for shape, ratios in shapes.items() if statistics.median(ratios) < 0.97]
    if min(c) > 1.0 and slower:
        print(f"VERDICT: faster overall in every round, but SLOWER than tract on {', '.join(slower)}")
    elif min(c) > max(1.0, max(s)):
        print("VERDICT: faster than tract and than the seed in every round")
    elif min(c) > 1.0:
        print("VERDICT: faster than tract in every round, but no better than the seed")
    else:
        print("VERDICT: not a win: at least one round was at or below tract")


def cmd_refresh(args):
    if args.main:
        clone = baselines.update_main()
        settings = {**ta.settings(), "tract_dir": str(clone)}
        (HOME / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        os.environ.pop("TRACT_DIR", None)
        print(f"the kit now measures against tract main, {baselines.commit(clone)}")
    tract = ta.tract_dir()
    names = [args.kernel] if args.kernel else sorted(p.parent.name for p in KERNELS.glob("*/kernel.json"))
    for name in names:
        d = kernel_dir(name)
        spec = ta.load_spec(d)
        if "baseline_sources" not in spec:
            print(f"{name}: nothing to refresh, its harness links {tract}/linalg")
            continue
        changed = baselines.refresh(d, tract)
        print(f"{name}: {'NEW baseline' if changed else 'baseline unchanged'}, tract {baselines.commit(tract)}")
    shutil.rmtree(ta.BUILD / "cargo-dump", ignore_errors=True)  # over a gigabyte, and rarely needed


def cmd_setup(args):
    """Called by setup.sh once the environment exists."""
    HOME.mkdir(parents=True, exist_ok=True)
    install_kernels()
    if args.tract:
        tract = Path(args.tract).expanduser().resolve()
        if not (tract / "linalg/src/routines.rs").exists():
            raise SetupError(f"{tract} is not a tract checkout recent enough to have linalg/src/routines.rs")
    else:
        print("fetching tract main...", flush=True)
        tract = baselines.update_main()
    (HOME / "settings.json").write_text(json.dumps({**ta.settings(), "tract_dir": str(tract)}, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(prog="evolve", description="Evolve tract kernels with OpenEvolve and Claude.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(fn=fn)
        return p

    add("doctor", cmd_doctor, "Check the installation, the login and the baselines.")
    p = add("targets", cmd_targets, "List what tract's CPU routine registry runs on this machine.")
    p.add_argument("--target", choices=["native", "wasm"], default="native")
    p = add("new", cmd_new, "Create a kernel directory for a CPU routine.")
    p.add_argument("name")
    p.add_argument("--routine", required=True, help="for example SILU_F32")
    p.add_argument("--wasm", action="store_true", help="build for wasm32 +simd128, run in wasmtime")
    p.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    p.add_argument("--range", type=float, nargs=2, default=[-8.0, 8.0], metavar=("LO", "HI"))
    p = add("score", cmd_score, "Score one file, the seed by default.")
    p.add_argument("kernel")
    p.add_argument("file", nargs="?")
    p = add("run", cmd_run, "Run the search.")
    p.add_argument("kernel")
    p.add_argument("-n", "--iterations", type=int, default=30, help="one model call each")
    p.add_argument("--seed", help="start from this file instead of the kernel's seed")
    p.add_argument("--resume", action="store_true", help="continue the latest run from its last checkpoint")
    p.add_argument("--api-key", action="store_true", help="let claude use ANTHROPIC_API_KEY (billed per token)")
    p = add("status", cmd_status, "Summarise the latest run, also while it is going.")
    p.add_argument("kernel")
    p = add("verify", cmd_verify, "Re-measure the best program against the seed on an idle machine.")
    p.add_argument("kernel")
    p.add_argument("file", nargs="?")
    p.add_argument("--rounds", type=int, default=5)
    p = add("refresh", cmd_refresh, "Regenerate shader baselines from tract.")
    p.add_argument("kernel", nargs="?")
    p.add_argument("--main", action="store_true",
                   help="first update the kit's own clone to sonos/tract main and measure against it from now on")
    p = add("setup", cmd_setup, argparse.SUPPRESS)
    p.add_argument("--tract")
    args = ap.parse_args()
    try:
        return args.fn(args) or 0
    except (SetupError, Rejected) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
