"""Adapter between OpenEvolve and tract's kernels.

OpenEvolve calls `evaluate(program_path)` and wants metrics back; tract has kernels in Rust, WGSL
and Metal. A kernel directory describes one target in `kernel.json`, and this module builds,
checks and times a candidate for it. Whatever the backend, `combined_score` is the speedup over
the kernel tract ships, both timed round-robin in the same evaluation: 1.0 is parity. A candidate
that does not compile, is wrong or crashes scores 0, and the reason is returned as an artifact so
the next prompt shows it.
"""
import contextlib
import fcntl
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

ADAPTER = Path(__file__).resolve().parent
KIT = ADAPTER.parent
HOME = Path(os.environ.get("TRACT_EVOLVE_HOME") or Path.home() / "tract-evolve").expanduser()
BUILD = HOME / "build"
WASM_TARGET = "wasm32-wasip1"
# What no CPU candidate needs, and what would make its score meaningless.
NEVER = ["thread", "process", "print", "println", "tract_linalg"]


class Rejected(Exception):
    """A candidate that scores 0; `kind` is a short tag, the message is what the model reads."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class SetupError(Exception):
    """Something the contributor has to fix; never the candidate's fault."""


def settings():
    path = HOME / "settings.json"
    return json.loads(path.read_text()) if path.exists() else {}


def tract_dir():
    d = os.environ.get("TRACT_DIR") or settings().get("tract_dir")
    if not d or not (Path(d) / "linalg" / "Cargo.toml").exists():
        raise SetupError("no tract checkout: run setup.sh --tract <path> or set TRACT_DIR")
    return Path(d).resolve()


def load_spec(kernel_dir):
    path = Path(kernel_dir) / "kernel.json"
    if not path.exists():
        raise SetupError(f"{path} is missing")
    return json.loads(path.read_text())


@contextlib.contextmanager
def machine_lock():
    """One build or timing at a time on this machine, across every run of the kit: two kernels
    timed at once measure each other."""
    BUILD.mkdir(parents=True, exist_ok=True)
    with open(BUILD / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _run(cmd, timeout, **kw):
    try:
        return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        raise Rejected("timeout", f"{Path(str(cmd[0])).name} did not finish within {timeout} s") from None


def _last_json(proc):
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise Rejected("crash", f"exit code {proc.returncode}, no result. {proc.stderr[-1500:]}")
    result = json.loads(lines[-1])
    if not result.get("ok"):
        if "BASELINE" in str(result.get("error")):
            raise SetupError(result["error"])
        why = str(result.get("error") or f"wrong result, max_abs_err {result.get('max_abs_err')}")
        raise Rejected("compile" if "compile" in why else "incorrect", why)
    return result


# ---------------------------------------------------------------- CPU: tract-linalg routines

ROUTINE = re.compile(
    r"pub (?P<static>[A-Z0-9_]+): (?P<dt>F32|F16), \"[^\"]*\", family \"[^\"]*\",\s*"
    r"(?P<shape>ElementWise|Reduce|MapReduce)Factory<(?P<args>[^>]*)>",
)


def routines(tract):
    """The registry's slice kernels, read from its declarations: name -> (shape, element type)."""
    out = {}
    for m in ROUTINE.finditer((tract / "linalg/src/routines.rs").read_text()):
        shape = {"ElementWise": "ew", "Reduce": "reduce", "MapReduce": "map_reduce"}[m["shape"]]
        if shape == "ew" and "," in m["args"]:
            shape = "ew_param"
        out[m["static"]] = (shape, m["dt"].lower())
    return out


SIGNATURES = {
    "ew": "pub fn kernel(x: &mut [{t}])",
    "ew_param": "pub fn kernel(x: &mut [{t}], param: {t})",
    "reduce": "pub fn kernel(x: &[{t}]) -> {t}",
    "map_reduce": "pub fn kernel(x: &mut [{t}], param: {t}) -> {t}",
}


def _bind(spec, shape, t):
    """`bind.rs`: the one place the harness learns which routine it is measuring."""
    accessor = {"ew": "ew", "ew_param": "ew", "reduce": "reduce", "map_reduce": "map_reduce"}[shape]
    trait = {
        "ew": f"element_wise::ElementWise<{t}>",
        "ew_param": f"element_wise::ElementWise<{t}, {t}>",
        "reduce": f"reduce::Reduce<{t}>",
        "map_reduce": f"reduce::MapReduce<{t}, {t}>",
    }[shape]
    zero = "from_f64(0.0)"
    run = {
        "ew": f"self.0.run(x); let _ = p; {zero}",
        "ew_param": f"self.0.run_with_params(x, p); {zero}",
        "reduce": "let _ = p; self.0.run(x)",
        "map_reduce": "self.0.run_with_params(x, p)",
    }[shape]
    cand = {
        "ew": f"crate::kernel::kernel(x); let _ = p; {zero}",
        "ew_param": f"crate::kernel::kernel(x, p); {zero}",
        "reduce": "let _ = p; crate::kernel::kernel(x)",
        "map_reduce": "crate::kernel::kernel(x, p)",
    }[shape]
    lo, hi = spec.get("range", [-8.0, 8.0])
    default_tol = [1e-4, 5e-4] if t == "f32" else [1e-3, 5e-3]
    atol, rtol = spec.get("tolerance", default_tol)
    # softmax2 takes the row max; the others a fixed scalar.
    if spec.get("param") == "max":
        param = "x.iter().copied().fold(T::NEG_INFINITY, |a, b| if b > a { b } else { a })"
    else:
        param = f"let _ = x; from_f64({float(spec.get('param', 0.37))!r})"
    to, frm = ("x as f64", "x as f32") if t == "f32" else ("x.to_f64()", "half::f16::from_f64(x)")
    lens = ", ".join(str(n) for n in spec.get("lengths", [16, 64, 256, 1024, 4096]))
    return f"""\
pub type T = {'f32' if t == 'f32' else 'half::f16'};
pub const LENS: &[usize] = &[{lens}];
pub const LO: f64 = {float(lo)!r};
pub const HI: f64 = {float(hi)!r};
pub const ATOL: f64 = {float(atol)!r};
pub const RTOL: f64 = {float(rtol)!r};
pub const CHECK_SPECIALS: bool = {str(spec.get('check_specials', shape in ('ew', 'ew_param'))).lower()};
pub const MUTATES: bool = {str(shape != 'reduce').lower()};
pub fn to_f64(x: T) -> f64 {{ {to} }}
pub fn from_f64(x: f64) -> T {{ {frm} }}
pub fn param(x: &[T]) -> T {{ {param} }}
pub struct Tract(Box<dyn tract_linalg::{trait.replace('f16', 'half::f16')}>);
impl Tract {{
    pub fn new() -> Tract {{ Tract(tract_linalg::routines::{spec['routine']}.{accessor}()) }}
    pub fn name(&self) -> &'static str {{ self.0.name() }}
    pub fn run(&self, x: &mut [T], p: T) -> T {{ {run} }}
}}
pub fn candidate(x: &mut [T], p: T) -> T {{ {cand} }}
"""


def cargo_target_dir(target):
    return BUILD / f"cargo-{target}"


def linalg_crate(crate, tract):
    """Writes the harness crate, tract's own lockfile included so its versions are the ones tract
    is tested with."""
    (crate / "src/bin").mkdir(parents=True, exist_ok=True)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "linalg-harness"\nversion = "0.0.0"\nedition = "2024"\n\n[workspace]\n\n'
        f'[dependencies]\ntract-linalg = {{ path = {json.dumps(str(tract / "linalg"))} }}\nhalf = "2"\n\n'
        "[profile.release]\nopt-level = 3\ncodegen-units = 1\n"
    )
    shutil.copy(tract / "Cargo.lock", crate / "Cargo.lock")
    shutil.copy(ADAPTER / "linalg/src/main.rs", crate / "src/main.rs")
    shutil.copy(ADAPTER / "linalg/src/bin/targets.rs", crate / "src/bin/targets.rs")


def cargo_env(target, spec=None):
    env = dict(os.environ, CARGO_TARGET_DIR=str(cargo_target_dir(target)))
    flags = (spec or {}).get("rustflags", "-C target-feature=+simd128" if target == "wasm" else "")
    if flags:
        env["RUSTFLAGS"] = flags
    return env


def find_wasmtime():
    found = shutil.which("wasmtime") or Path.home() / ".wasmtime/bin/wasmtime"
    if not Path(found).exists():
        raise SetupError("wasmtime not found (https://wasmtime.dev)")
    return found


def _compiler_errors(stderr):
    """The error blocks alone: warnings push them out of the prompt otherwise."""
    blocks = [b for b in re.split(r"\n\s*\n", stderr) if re.match(r"\s*error", b)]
    return "\n\n".join(blocks)[:3000] or stderr[-3000:]


def eval_linalg(spec, kernel_dir, candidate):
    tract = tract_dir()
    known = routines(tract)
    if spec["routine"] not in known:
        raise SetupError(f"{spec['routine']} is not in {tract}/linalg/src/routines.rs")
    shape, t = known[spec["routine"]]
    source = Path(candidate).read_text()
    for token in [*NEVER, *spec.get("forbid", [])]:
        if re.search(rf"\b{re.escape(token)}\b", source):
            raise Rejected("forbidden", f"the kernel may not contain `{token}`")
    target = spec.get("target", "native")
    triple = ["--target", WASM_TARGET] if target == "wasm" else []
    with machine_lock(), tempfile.TemporaryDirectory(prefix="tract-evolve-") as tmp:
        crate = Path(tmp)
        linalg_crate(crate, tract)
        (crate / "src/bind.rs").write_text(_bind(spec, shape, t))
        (crate / "src/kernel.rs").write_text(source)
        cmd = ["cargo", "build", "--release", "-q", "--bin", "linalg-harness", *triple]
        built = _run(cmd, 1200, cwd=crate, env=cargo_env(target, spec))
        if built.returncode:
            raise Rejected("compile", _compiler_errors(built.stderr))
        out = cargo_target_dir(target) / (WASM_TARGET if triple else "") / "release"
        exe = [find_wasmtime(), out / "linalg-harness.wasm"] if triple else [out / "linalg-harness"]
        runs = [_last_json(_run(exe, spec.get("timeout", 60))) for _ in range(spec.get("runs", 3))]
    runs.sort(key=lambda r: r["min_speedup"])
    median = runs[len(runs) // 2]
    per = {n: v["speedup"] for n, v in median["per"].items()}
    return {
        "score": median["min_speedup"],
        "mean_speedup": median["mean_speedup"],
        "per": per,
        "detail": f"against {median['tract_kernel']}; ns per call by length: {json.dumps(median['per'])}",
    }


# ---------------------------------------------------------------- WGSL through native wgpu

def wgpu_host(name):
    target = BUILD / "cargo-wgpu"
    exe = target / "release" / name
    source = ADAPTER / "wgpu-host"
    newest = max(p.stat().st_mtime for p in source.rglob("*.rs"))
    if not exe.exists() or exe.stat().st_mtime < newest:
        env = dict(os.environ, CARGO_TARGET_DIR=str(target))
        built = _run(["cargo", "build", "--release", "-q", "--locked"], 1800, cwd=source, env=env)
        if built.returncode:
            raise SetupError(f"the wgpu host does not build:\n{built.stderr[-3000:]}")
    return exe


def _directives(source):
    wg = re.search(r"//WG:\s*(\d+)", source)
    block = re.search(r"//BLOCK:\s*(\d+)\s+(\d+)", source)
    size = re.search(r"@workgroup_size\(\s*(\d+)\s*\)", source)
    if not (wg and block and size) or wg[1] != size[1]:
        raise Rejected("contract", "//WG:, //BLOCK: and a one-dimensional @workgroup_size must be "
                       "present, and //WG must equal @workgroup_size")
    return [wg[1], block[1], block[2]]


def eval_wgpu(spec, kernel_dir, candidate):
    baseline = Path(kernel_dir) / "baseline.wgsl"
    for needle in spec["contract"]:
        if needle not in Path(candidate).read_text():
            raise Rejected("contract", f"`{needle}` must stay in the kernel")

    paths = [candidate, baseline]
    blocked = spec["host"] == "matmul_blocked"
    extra = [a for p in paths for a in _directives(Path(p).read_text())] if blocked else []
    total = {"candidate": 0.0, "baseline": 0.0}
    per, worst = {}, 0.0
    with machine_lock():
        host = wgpu_host(spec["host"])
        for dims in spec.get("checks", []):
            _last_json(_run([host, *paths, *dims, *extra, "check"], 120))
        for shape in spec["shapes"]:
            dims, weight = shape["dims"], shape.get("weight", 1)
            r = _last_json(_run([host, *paths, *dims, *extra], 120))
            worst = max(worst, r["max_abs_err"])
            us = {who: r[f"us_{who}"] for who in total}
            if not all(t > 0 for t in us.values()):
                raise SetupError("the GPU reports no timestamps; this adapter cannot time kernels")
            for who in total:
                total[who] += us[who] * weight
            per["x".join(map(str, dims))] = round(us["baseline"] / us["candidate"], 4)
    return {
        "score": total["baseline"] / total["candidate"],
        "per": per,
        "detail": f"weighted total {total['candidate']:.1f} us against {total['baseline']:.1f} us; "
        f"max_abs_err {worst:.2e}; speedup by shape: {json.dumps(per)}",
    }


# ---------------------------------------------------------------- Metal

def metal_host(name):
    source = ADAPTER / "metal" / f"{name}.swift"
    exe = BUILD / "metal" / name
    if not exe.exists() or exe.stat().st_mtime < source.stat().st_mtime:
        exe.parent.mkdir(parents=True, exist_ok=True)
        built = _run(["swiftc", "-O", source, "-o", exe], 600)
        if built.returncode:
            raise SetupError(f"the Metal host does not build:\n{built.stderr[-3000:]}")
    return exe


def eval_metal(spec, kernel_dir, candidate):
    baseline = Path(kernel_dir) / "baseline.metal"
    runs = {}
    with machine_lock():
        host = metal_host(spec["host"])

        def measure(entry, dims, *options):
            return _last_json(_run([host, candidate, baseline, entry, *dims, *options], 300))["speedup"]

        for entry in spec["entries"]:
            for check in spec.get("checks", []):
                measure(entry, check["dims"], 1, 1, check["mode"])
        # The score is a minimum: one burst of load on one shape must not decide it.
        for _ in range(spec.get("runs", 3)):
            for shape in spec["shapes"]:
                for entry in spec["entries"]:
                    name = f"{entry} {'x'.join(map(str, shape['dims']))}"
                    runs.setdefault(name, []).append(measure(entry, shape["dims"], spec["reps"], spec["trials"]))
    per = {name: statistics.median(v) for name, v in runs.items()}
    return {
        "score": min(per.values()),
        "mean_speedup": math.exp(sum(map(math.log, per.values())) / len(per)),
        "per": per,
        "detail": f"speedup by shape: {json.dumps(per)}",
    }


BACKENDS = {"linalg": eval_linalg, "wgpu": eval_wgpu, "metal": eval_metal}


def score(kernel_dir, candidate, overrides=None):
    """Raises [`Rejected`] or [`SetupError`]; returns `score`, `per` and `detail` otherwise."""
    spec = {**load_spec(kernel_dir), **(overrides or {})}
    return BACKENDS[spec["backend"]](spec, Path(kernel_dir), Path(candidate).resolve())


def evaluate_kernel(evaluator_file, program_path):
    """What a kernel directory's `evaluator.py` forwards to."""
    from openevolve.evaluation_result import EvaluationResult

    try:
        r = score(Path(evaluator_file).parent, program_path)
    except Rejected as e:
        if run := os.environ.get("TRACT_EVOLVE_RUN"):
            with open(Path(run) / "rejected.log", "a") as log:  # OpenEvolve logs the score alone
                log.write(f"{e.kind}: {' '.join(str(e).split())[:600]}\n")
        return EvaluationResult(
            metrics={"combined_score": 0.0, "correct": 0.0}, artifacts={"failure": f"{e.kind}: {e}"}
        )
    metrics = {"combined_score": round(r["score"], 4), "correct": 1.0}
    if "mean_speedup" in r:
        metrics["mean_speedup"] = round(r["mean_speedup"], 4)
    return EvaluationResult(metrics=metrics, artifacts={"timing": r["detail"]})


def host_arch():
    m = platform.machine().lower()
    return {"arm64": "aarch64", "amd64": "x86_64"}.get(m, m)
