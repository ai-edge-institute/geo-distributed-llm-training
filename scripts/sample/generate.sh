#!/bin/bash
# Usage: scripts/sample/generate.sh <checkpoint> <prompt> [interactive]
# LLaMA text generation from a checkpoint; "interactive" streams the tokens. Same as
# scripts/sample/sample.sh <checkpoint> <prompt> --max_new_tokens 2000 [--interactive].
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD
EXTRA=()
if [ "$#" -eq 3 ] && [ "$3" = "interactive" ]; then EXTRA=(--interactive); fi
exec bash scripts/sample/sample.sh "$1" "$2" --max_new_tokens 2000 "${EXTRA[@]}"
