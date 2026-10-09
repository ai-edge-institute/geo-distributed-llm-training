#!/usr/bin/env bash
# check_scripts.sh - `bash -n` (syntax check) on every tracked shell script.
#
# Usage: scripts/ci/check_scripts.sh
#
# Scripts are the tracked *.sh files plus tracked files whose first line is a bash/sh shebang.
# Exit 0 when every script parses, 1 otherwise.
set -euo pipefail
ROOT=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
cd "$ROOT"
n=0 bad=0
while IFS= read -r -d '' f; do
    [[ -f "$f" ]] || continue
    if [[ "$f" != *.sh ]]; then
        first=""; IFS= read -r first < "$f" 2>/dev/null || true
        [[ "$first" =~ ^\#!.*[/[:space:]](bash|sh)([[:space:]]|$) ]] || continue
    fi
    n=$((n + 1))
    if ! out=$(bash -n "$f" 2>&1); then
        bad=$((bad + 1)); echo "FAIL $f"; echo "$out" | sed 's/^/    /'
    fi
done < <(git ls-files -z)
echo "check_scripts: $n scripts, $bad failed"
(( bad == 0 ))
