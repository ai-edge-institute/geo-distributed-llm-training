#!/bin/bash
# Usage: scripts/sample/sample.sh <checkpoint file or directory> [prompt] [extra client.sample arguments...]
# Text generation (pretraining or finetuning checkpoint) or question answering, see client/sample.py.
# CUDA_VISIBLE_DEVICES is taken from the environment (default: card 0).
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
CKPT=${1:?usage: sample.sh <checkpoint> [prompt] [args...]}; shift
PROMPT=()
if [ "$#" -gt 0 ]; then PROMPT=(--prompt "$1"); shift; fi
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0} exec python -m client.sample --checkpoint "$CKPT" "${PROMPT[@]}" "$@"
