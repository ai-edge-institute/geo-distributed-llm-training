#!/usr/bin/env bash
# repo_hygiene.sh - scan the whole history (all refs) for material that must not be in git.
#
# Usage: scripts/ci/repo_hygiene.sh [-C <repo>] [--allow <regex>]...
#
# Lists (1) blobs larger than 1 MB outside images/, and (2) any path in history matching
#   venv|site-packages|node_modules|\.pt$|\.bin$|\.safetensors$|\.npy$|\.log$|wandb/|\.ipynb_checkpoints
# Paths matching an --allow regex (extended regex, may be repeated) are documented exceptions and are
# not listed. Exit 0 when nothing is listed, 1 otherwise, 2 on a usage error.
set -euo pipefail

REPO=.
ALLOW=()
while (( $# )); do
    case "$1" in
        -C) REPO=$2; shift 2 ;;
        --allow) ALLOW+=("$2"); shift 2 ;;
        -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
git -C "$REPO" rev-parse --git-dir > /dev/null 2>&1 || { echo "not a git repository: $REPO" >&2; exit 2; }

PATTERN='venv|site-packages|node_modules|\.pt$|\.bin$|\.safetensors$|\.npy$|\.log$|wandb/|\.ipynb_checkpoints'
LIMIT=1000000

allowed() {
    local p=$1 a
    for a in "${ALLOW[@]+"${ALLOW[@]}"}"; do [[ "$p" =~ $a ]] && return 0; done
    return 1
}

objects=$(git -C "$REPO" rev-list --objects --all)
refs=$(git -C "$REPO" for-each-ref --format='%(refname)' | wc -l)

big=()
while IFS=$'\t' read -r size sha path; do
    [[ -n "$path" ]] || continue
    allowed "$path" && continue
    big+=("$(printf '%10d  %s  %s' "$size" "${sha:0:12}" "$path")")
done < <(printf '%s\n' "$objects" \
    | git -C "$REPO" cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
    | awk -v lim="$LIMIT" '$1 == "blob" && $3 > lim { rest = $0; sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", rest);
                                                       if (rest !~ /^images\//) printf "%s\t%s\t%s\n", $3, $2, rest }' \
    | sort -t$'\t' -k1,1nr)

bad=()
while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    allowed "$path" && continue
    bad+=("$path")
done < <(printf '%s\n' "$objects" | awk 'NF > 1 { sub(/^[^ ]+ /, ""); print }' | grep -E "$PATTERN" | sort -u || true)

echo "repo_hygiene: $(git -C "$REPO" rev-parse --show-toplevel 2>/dev/null || echo "$REPO"), $refs refs, $(printf '%s\n' "$objects" | wc -l) objects"
(( ${#ALLOW[@]} )) && echo "allowed exceptions: ${ALLOW[*]}"
echo "blobs > 1 MB outside images/: ${#big[@]}"
for l in "${big[@]+"${big[@]}"}"; do echo "  $l"; done
echo "paths matching /$PATTERN/: ${#bad[@]}"
for l in "${bad[@]+"${bad[@]}"}"; do echo "  $l"; done
if (( ${#big[@]} + ${#bad[@]} )); then
    echo "repo_hygiene: FAIL"
    exit 1
fi
echo "repo_hygiene: PASS"
