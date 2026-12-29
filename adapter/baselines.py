"""Regenerates the shader baselines from a tract checkout, and tells when one is out of date.

CPU kernels need none of this: their harness links tract-linalg and times whatever it runs. WGSL
and Metal kernels are timed in a standalone host, so tract's side is a file, `baseline.*`.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from tract_adapter import BUILD, HOME, KIT, SetupError, _run, load_spec, machine_lock

UPSTREAM = "https://github.com/sonos/tract.git"


def _git(*args, cwd=None):
    p = subprocess.run(["git", *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise SetupError(f"git {args[0]} failed: {p.stderr.strip()[-600:]}")
    return p.stdout.strip()


def update_main():
    """The kit's own shallow clone of tract main, so no working checkout is ever touched."""
    clone = HOME / "tract-main"
    if not (clone / ".git").exists():
        clone.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", cwd=clone)
        _git("remote", "add", "origin", UPSTREAM, cwd=clone)
    _git("fetch", "-q", "--depth", "1", "origin", "main", cwd=clone)
    _git("checkout", "-q", "--force", "--detach", "FETCH_HEAD", cwd=clone)
    return clone


def commit(tract):
    try:
        return _git("log", "-1", "--format=%h %cs", cwd=tract)
    except SetupError:
        return "unknown (not a git checkout)"


def fingerprint(spec, tract):
    h = hashlib.sha256()
    for rel in spec["baseline_sources"]:
        path = tract / rel
        if not path.exists():
            raise SetupError(f"{rel} is gone from {tract}: this harness needs porting")
        h.update(path.read_bytes())
    return h.hexdigest()


def stale(kernel_dir, tract):
    """Why this baseline may no longer be what tract runs, or None."""
    spec = load_spec(kernel_dir)
    if "baseline_sources" not in spec:
        return None
    meta = kernel_dir / "baseline.json"
    known = json.loads(meta.read_text()) if meta.exists() else {}
    if known.get("sources_sha256") == fingerprint(spec, tract):
        return None
    return (f"tract's source changed since this baseline was generated (from {known.get('tract', '?')}): "
            f"run `evolve refresh {kernel_dir.name}`")


def _wgsl(name, tract):
    source = KIT / "tools/dump-shader"
    with tempfile.TemporaryDirectory(prefix="tract-dump-") as tmp:
        crate = Path(tmp)
        (crate / "src").mkdir()
        manifest = (source / "Cargo.toml.in").read_text().replace("@TRACT_DIR@", str(tract))
        (crate / "Cargo.toml").write_text(manifest)
        shutil.copy(source / "src/main.rs", crate / "src/main.rs")
        shutil.copy(tract / "Cargo.lock", crate / "Cargo.lock")
        p = _run(["cargo", "run", "-q", "--target-dir", BUILD / "cargo-dump", "--", name],
                 1800, cwd=crate, env=dict(os.environ, CARGO_PROFILE_DEV_DEBUG="0", CARGO_INCREMENTAL="0"))
    if p.returncode or "@compute" not in p.stdout:
        raise SetupError(f"dumping {name} failed; if tract's generator changed its signature, "
                         f"update tools/dump-shader/src/main.rs:\n{p.stderr[-2000:]}")
    return p.stdout


def _block(source, start, what):
    """The brace-balanced item starting at `start`."""
    at = source.find(start)
    if at < 0:
        raise SetupError(f"{what} not found in nn_ops.metal: update adapter/baselines.py")
    depth = 0
    for i in range(source.index("{", at), len(source)):
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        if depth == 0:
            return source[at : i + 1]
    raise SetupError(f"{what} is not closed in nn_ops.metal")


def _reduce_nd3(tract):
    metal = (tract / "metal/src/kernels/nn/nn_ops.metal").read_text()
    rust = (tract / "metal/src/kernels/nn/reduce.rs").read_text()
    rule = re.search(
        r"shape_nd3\[2\] != 1 \|\| reduce_dim <= (\d+).*?reduce_dim\.div_ceil\((\d+)\)"
        r"\.next_multiple_of\(32\)\.min\((\d+)\)", rust, re.S)
    if not rule:
        raise SetupError("the threadgroup rule in metal/src/kernels/nn/reduce.rs changed shape: "
                         "update adapter/baselines.py and adapter/metal/reduce_nd3.swift")
    mink, div, cap = rule.groups()
    ops = "\n\n".join(_block(metal, f"template <typename U> struct {op} {{", op) + ";" for op in ("Sum", "Max"))
    kernel = _block(metal, "template <typename F, typename Op, typename IdxT>\n[[kernel]] void reduce_nd3(", "reduce_nd3")
    return f"""#include <metal_math>
#include <metal_stdlib>

using namespace metal;

// TGPOLICY: div={div} cap={cap} mink={mink} contig=1

// EVOLVE-BLOCK-START
{ops}

{kernel}
// EVOLVE-BLOCK-END

typedef decltype(reduce_nd3<float, Sum<float>, uint>) reduce_nd3_t;

template [[host_name("reduce_nd3_sum_f32")]] [[kernel]]
reduce_nd3_t reduce_nd3<float, Sum<float>, uint>;
template [[host_name("reduce_nd3_max_f32")]] [[kernel]]
reduce_nd3_t reduce_nd3<float, Max<float>, uint>;
"""


def refresh(kernel_dir, tract):
    """Rewrites `baseline.*`; returns whether tract's kernel had changed."""
    spec = load_spec(kernel_dir)
    path = kernel_dir / f"baseline.{ {'wgpu': 'wgsl', 'metal': 'metal'}[spec['backend']] }"
    with machine_lock():
        text = _wgsl(spec["host"], tract) if spec["backend"] == "wgpu" else _reduce_nd3(tract)
    changed = not path.exists() or path.read_text() != text
    path.write_text(text)
    meta = {"tract": commit(tract), "sources_sha256": fingerprint(spec, tract)}
    (kernel_dir / "baseline.json").write_text(json.dumps(meta, indent=2) + "\n")
    return changed
