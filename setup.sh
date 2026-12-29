#!/usr/bin/env bash
# Installs OpenEvolve at a pinned commit, patches it, and points the kit at a tract checkout.
# Everything goes under ~/tract-evolve (or $TRACT_EVOLVE_HOME); nothing else is touched.
#
#   ./setup.sh                      measure against the kit's own clone of sonos/tract main
#   ./setup.sh --tract ~/src/tract  measure against your checkout
set -euo pipefail

OPENEVOLVE_URL=https://github.com/algorithmicsuperintelligence/openevolve
OPENEVOLVE_COMMIT=b9cf0b54eaec0c4dc17b2f2340d70b3d4c322047 # 0.4.2 and 20 later commits, 2026-12-29

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
HOME_DIR="${TRACT_EVOLVE_HOME:-$HOME/tract-evolve}"
TRACT_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tract) [ $# -ge 2 ] || { echo "--tract needs a path" >&2; exit 2; }; TRACT_ARGS=(--tract "$2"); shift 2 ;;
    *) sed -n '2,6p' "$0"; exit 2 ;;
  esac
done

for tool in git cargo; do
  command -v "$tool" >/dev/null || [ -x "$HOME/.cargo/bin/$tool" ] || { echo "$tool is required" >&2; exit 1; }
done
mkdir -p "$HOME_DIR"

SRC="$HOME_DIR/openevolve"
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$OPENEVOLVE_URL"
fi
git -C "$SRC" fetch -q --depth 1 origin "$OPENEVOLVE_COMMIT"
git -C "$SRC" checkout -q --force --detach "$OPENEVOLVE_COMMIT"
for p in "$KIT"/patches/*.patch; do
  git -C "$SRC" apply "$p"
  echo "applied $(basename "$p")"
done

VENV="$HOME_DIR/venv"
UV="$(command -v uv || true)"
if [ ! -x "$VENV/bin/python" ]; then
  if [ -n "$UV" ]; then
    "$UV" venv -q --python ">=3.10" "$VENV"
  else
    PY=""
    for c in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$c"; break; fi
    done
    [ -n "$PY" ] || { echo "Python 3.10 or later is required, or uv (https://docs.astral.sh/uv)" >&2; exit 1; }
    "$PY" -m venv "$VENV"
  fi
fi
if [ -n "$UV" ]; then
  "$UV" pip install -q --python "$VENV/bin/python" --reinstall-package openevolve "$SRC"
else
  "$VENV/bin/python" -m pip install -q --upgrade --force-reinstall --no-deps "$SRC"
  "$VENV/bin/python" -m pip install -q "$SRC"
fi

"$KIT/evolve" setup ${TRACT_ARGS[@]+"${TRACT_ARGS[@]}"}
echo
"$KIT/evolve" doctor
