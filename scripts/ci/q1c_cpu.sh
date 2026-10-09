#!/usr/bin/env bash
# q1c_cpu.sh - CPU-only quick equivalence for CI: run scenario Q1c on this checkout with the harness and compare
# the run with the committed golden tests/golden/Q1c.
#
# Usage: scripts/ci/q1c_cpu.sh [--work DIR] [--profile cpu|gpu] [--out DIR]
#
#   --work     scratch directory for the harness root, the data and the run (default $RUNNER_TEMP/gdlt-ci,
#              else /tmp/gdlt-ci-$USER); must not hold an earlier run
#   --profile  comparator profile (default cpu = bit-exact; see tests/golden/Q1c/README.md)
#   --out      run directory (default <work>/run/Q1c)
#
# Environment: GDLT_PY (default: the python on PATH) runs the trainers and the harness tools;
# GDLT_SHAKESPEARE_INPUT may name a local copy of tiny-shakespeare input.txt (otherwise prepare.py downloads it).
# What it does: prepares shakespeare_char with client/data/shakespeare_char/prepare.py and checks the bins
# against the hashes the golden was recorded with; points the harness at a private root (GDLT_P) whose
# bin/heavy runs the command as it is (no box-wide lock on a CI runner); runs
#   scripts/dev/equiv/run.sh --scenario Q1c --scenario-dir scripts/ci/scenarios --ref . --seed 4096
# and then compare.py <golden> <run> --profile <profile> --no-state --normalise-paths (markdown table to stdout
# and, on GitHub Actions, to the job summary). Exit: 0 when the run and the comparison pass.
set -euo pipefail

ROOT=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
WORK="" PROFILE=cpu OUT=""
while (( $# )); do
    case "$1" in
        --work) WORK=$2; shift 2 ;;
        --profile) PROFILE=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$WORK" ]] || WORK=${RUNNER_TEMP:+$RUNNER_TEMP/gdlt-ci}
[[ -n "$WORK" ]] || WORK=/tmp/gdlt-ci-${USER:-ci}
mkdir -p "$WORK"; WORK=$(readlink -f "$WORK")
[[ -n "$OUT" ]] || OUT=$WORK/run/Q1c
GOLDEN=$ROOT/tests/golden/Q1c

# Hashes of the prepared data the golden was recorded with (tiny-shakespeare, char level, uint16)
SHA_INPUT=86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
SHA_TRAIN=6ec305602a99ac2802745a134e1f5e33e2231b4855525b00b9aebb730ac2626f
SHA_VAL=d37d30cc0c8327c270d493299c3dca54135f6d5f1c9ef60cda78076e311204b1

export GDLT_P=$WORK/gdlt
export GDLT_PY=${GDLT_PY:-$(command -v python)}
export GDLT_HF_HOME=$WORK/hf
export GDLT_DATA_SHAKESPEARE=$WORK/data/shakespeare_char
mkdir -p "$GDLT_P/bin" "$GDLT_P/validation" "$GDLT_HF_HOME" "$GDLT_DATA_SHAKESPEARE"

# bin/heavy of the harness: on a CI runner there is nothing to serialise against
cat > "$GDLT_P/bin/heavy" <<'SHIM'
#!/bin/bash
exec "$@"
SHIM
chmod +x "$GDLT_P/bin/heavy"

echo "== data: shakespeare_char"
cp "$ROOT/client/data/shakespeare_char/prepare.py" "$GDLT_DATA_SHAKESPEARE/"
if [[ -n "${GDLT_SHAKESPEARE_INPUT:-}" ]]; then cp "$GDLT_SHAKESPEARE_INPUT" "$GDLT_DATA_SHAKESPEARE/input.txt"; fi
(cd "$GDLT_DATA_SHAKESPEARE" && "$GDLT_PY" prepare.py | tail -2)
sha256sum -c <<SUMS
$SHA_INPUT  $GDLT_DATA_SHAKESPEARE/input.txt
$SHA_TRAIN  $GDLT_DATA_SHAKESPEARE/train.bin
$SHA_VAL  $GDLT_DATA_SHAKESPEARE/val.bin
SUMS

echo "== run: Q1c (CPU only) on $(git -C "$ROOT" rev-parse --short HEAD)"
command -v tmux > /dev/null || { echo "tmux is required by the harness (apt-get install tmux)" >&2; exit 2; }
# A private tmux server: run.sh starts the run in tmux, and a session inherits the environment of the tmux server,
# not of the caller. An already running server (or $TMUX) would run the trainers without GDLT_P / GDLT_PY.
unset TMUX
TMUX_TMPDIR=$(mktemp -d /tmp/gdlt-tmux.XXXXXX); export TMUX_TMPDIR
trap 'tmux kill-server 2> /dev/null || true; rm -rf "$TMUX_TMPDIR"' EXIT
RC=0
(cd "$ROOT" && bash scripts/dev/equiv/run.sh --scenario Q1c --scenario-dir scripts/ci/scenarios --ref . \
    --seed 4096 --out "$OUT") || RC=$?
if (( RC != 0 )); then
    echo "run.sh exited $RC; the last lines of the logs:" >&2
    for f in "$OUT"/logs/driver.log "$OUT"/logs/finish.log "$OUT"/logs/ps0.log "$OUT"/logs/client0.log; do
        [[ -f "$f" ]] && { echo "--- $f" >&2; tail -n 30 "$f" >&2; }
    done
    exit "$RC"
fi

echo "== compare: golden tests/golden/Q1c, profile $PROFILE, no state"
CMP=$WORK/compare_Q1c.md
RC=0
CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$ROOT/scripts/dev/equiv/compare.py" "$GOLDEN" "$OUT" --profile "$PROFILE" \
    --no-state --normalise-paths --md > "$CMP" || RC=$?
cat "$CMP"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    { echo "### Q1c (CPU) against tests/golden/Q1c"; echo; cat "$CMP"; } >> "$GITHUB_STEP_SUMMARY"
fi
exit "$RC"
