#!/usr/bin/env bash
# Run every check for one exact, clean commit on this machine and write a receipt.
# Hosted CI invokes the default form of this script; this is the continuous-integration gate.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: scripts/local_ci.sh [--witnesses DIR] [--render] [--receipts DIR]

Checks the committed HEAD of a clean checkout:
  lint, format check, tests, `step-by-step validate`, strict validation of every native model,
  and two independent scientific builds compared as whole trees.

  --witnesses DIR  also rerun both SPM comparators against the archived
                   witnesses and require reports identical to catalog/
                   (the Figure 17 comparison takes several minutes)
  --render         also render both editions, check them, and package the
                   stable edition; needs TEMPLATE_ROOT and --witnesses
  --receipts DIR   where to write <commit>.json (default:
                   $STEP_BY_STEP_CI_RECEIPTS, else ~/.cache/step-by-step-gnn/ci)
TEXT
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
witnesses=""
render=0
receipts="${STEP_BY_STEP_CI_RECEIPTS:-${XDG_CACHE_HOME:-$HOME/.cache}/step-by-step-gnn/ci}"
value() {
    [ $# -ge 2 ] || { echo "$1 needs a directory" >&2; exit 2; }
}
while [ $# -gt 0 ]; do
    case "$1" in
        --witnesses)
            value "$@"
            witnesses=$(cd "$2" && pwd -P) || { echo "No witness directory at $2" >&2; exit 2; }
            shift 2 ;;
        --render) render=1; shift ;;
        --receipts) value "$@"; receipts=$2; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [ "$render" = 1 ] && { [ -z "$witnesses" ] || [ -z "${TEMPLATE_ROOT:-}" ]; }; then
    echo "--render needs --witnesses and an absolute TEMPLATE_ROOT" >&2
    exit 2
fi
tools="uv git diff cmp"
if [ "$render" = 1 ]; then
    tools="$tools unzip pandoc pandoc-crossref xelatex"
    case "$TEMPLATE_ROOT" in
        /*) [ -d "$TEMPLATE_ROOT" ] || { echo "TEMPLATE_ROOT is not a directory: $TEMPLATE_ROOT" >&2; exit 2; } ;;
        *) echo "TEMPLATE_ROOT must be an absolute path: $TEMPLATE_ROOT" >&2; exit 2 ;;
    esac
fi
for tool in $tools; do
    command -v "$tool" > /dev/null || { echo "Install $tool first: it is not on PATH." >&2; exit 2; }
done
mkdir -p "$receipts"
receipts=$(cd "$receipts" && pwd -P)
case "$receipts/" in
    "$root"/*) echo "Choose a receipt directory outside the checkout: $receipts" >&2; exit 2 ;;
esac

cd "$root"
clean() { test -z "$(git status --porcelain --untracked-files=all)"; }
if ! clean; then
    echo "Commit or stash your changes first: local CI checks one exact commit." >&2
    exit 2
fi
commit=$(git rev-parse --verify HEAD)
work=$(mktemp -d "${TMPDIR:-/tmp}/step-by-step-ci.XXXXXX")
finish() {
    local status=$?
    if [ "$status" = 0 ]; then
        rm -rf "$work"
    else
        echo "Local CI failed. Build logs and partial outputs are kept in $work" >&2
    fi
}
trap finish EXIT
passed=()
step() {
    local name=$1
    shift
    printf '== %s\n' "$name"
    "$@"
    passed+=("$name")
}
run() { uv run --locked "$@"; }

models() {
    local model
    for model in models/*.md; do
        run gnn validate --strict "$model" > /dev/null
    done
}

parity() {
    run python scripts/compare_spm_reference.py "$witnesses" \
        --report "$work/spm-parity.json" --tapes "$work/spm-uniforms.json"
    cmp catalog/spm-parity.json "$work/spm-parity.json"
    cmp catalog/spm-uniforms.json "$work/spm-uniforms.json"
}

figure17() {
    local seed files=()
    for seed in 20220204 7; do
        files+=(--seed-files "$witnesses/figure17-$seed-demo.mat"
            "$witnesses/figure17-$seed-cohorts.mat" "$witnesses/figure17-$seed-group.mat")
    done
    run python scripts/compare_spm_figure17_reference.py "${files[@]}" \
        --inputs "$work/spm-figure17-inputs.json" --report "$work/spm-figure17.json"
    cmp catalog/spm-figure17.json "$work/spm-figure17.json"
    cmp catalog/spm-figure17-inputs.json "$work/spm-figure17-inputs.json"
}

determinism() {
    # An empty array is an unbound variable under `set -u` in bash 3.2, the macOS system shell.
    local name
    for name in first second; do
        if [ -n "$witnesses" ]; then
            run step-by-step build --scientific-only --spm-witnesses "$witnesses" \
                --output "$work/$name" > "$work/$name.log"
        else
            run step-by-step build --scientific-only --output "$work/$name" > "$work/$name.log"
        fi
    done
    diff -qr "$work/first" "$work/second"
    rm -rf "$work/first" "$work/second"
}

edition() {
    local name=$1 label=$2
    shift 2
    run step-by-step build "$@" --output "$work/$name" > "$work/$name.log"
    run python - "$work/$name" "$commit" "$label" <<'PY'
import json
import sys
from hashlib import file_digest
from pathlib import Path

bundle, commit, label = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
manifest = json.loads((bundle / "artifacts.json").read_text())
assert manifest["rendered"] and manifest["source_clean"], "the edition is not a clean render"
assert manifest["revision"] == commit, "the edition records another revision"
for relative, record in manifest["files"].items():
    with (bundle / relative).open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == record["sha256"], relative
variables = json.loads((bundle / "manuscript-variables.json").read_text())
assert variables["FIGURE17_BMA_LABEL"] == label, variables["FIGURE17_BMA_LABEL"]
render = json.loads((bundle / "render.json").read_text())
print(f"{label}: {render['pdf_pages']} PDF pages, {len(manifest['files'])} files verified")
PY
    STEP_BY_STEP_EDITION="$work/$name" run pytest -q -s tests/rendered_edition.py
}

package() {
    local archive="$receipts/$commit.zip"
    rm -f "$archive"
    run step-by-step package --bundle "$work/stable" --output "$archive"
    unzip -tq "$archive"
}

uv sync --locked --quiet
step lint run ruff check src tests scripts
step format run ruff format --check src tests scripts
step tests run pytest -q
step validate run step-by-step validate
step models models
if [ -n "$witnesses" ]; then
    step parity parity
    step figure17-parity figure17
fi
step determinism determinism
if [ "$render" = 1 ]; then
    step stable-edition edition stable "stabilized GNN" --spm-witnesses "$witnesses"
    step literal-edition edition literal "literal SPM replay" --bma-mode literal
    step package package
fi
clean || { echo "The checks changed tracked files; the result is void." >&2; exit 1; }
if [ "$(git rev-parse --verify HEAD)" != "$commit" ]; then
    echo "HEAD moved during the run; the result is void." >&2
    exit 1
fi

receipt="$receipts/$commit.json"
run python - "$receipt" "$commit" "$(git rev-parse "$commit^{tree}")" "$(uv --version)" \
    "${passed[@]}" <<'PY'
import json
import platform
import sys
from datetime import UTC, datetime

import os

path, commit, tree, uv, *steps = sys.argv[1:]
if os.path.exists(path):
    with open(path, encoding="utf-8") as stream:
        earlier = json.load(stream)
    if earlier.get("commit") == commit and set(earlier.get("steps", ())) > set(steps):
        print(f"Kept the fuller receipt already at {path}")
        raise SystemExit(0)
record = {
    "commit": commit,
    "tree": tree,
    "passed": True,
    "steps": steps,
    "uv": uv,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "finished": datetime.now(UTC).isoformat(timespec="seconds"),
}
with open(path, "w", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")
PY
printf 'Local CI passed for %s. Receipt: %s\n' "$commit" "$receipt"
