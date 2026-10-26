#!/bin/bash
# Usage: scripts/sample/sample.sh <checkpoint file or directory> [prompt] [client.sample arguments...]
# Text generation (pretraining or finetuning checkpoint) or question answering, see client/sample.py.
# Every argument after the checkpoint goes to client.sample unchanged; a second argument that is not an option
# is the prompt (short for --prompt <prompt>). Examples:
#   sample.sh <ckpt> "ROMEO:" --max_new_tokens 100
#   sample.sh <ckpt> --question "Who wrote Hamlet?" --context "Hamlet is a tragedy by William Shakespeare."
# CUDA_VISIBLE_DEVICES is taken from the environment (default: card 0).
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
CKPT=${1:?usage: sample.sh <checkpoint> [prompt] [client.sample arguments...]}; shift
PROMPT=()
if [ "$#" -gt 0 ] && [[ "$1" != -* ]]; then PROMPT=(--prompt "$1"); shift; fi
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0} exec python -m client.sample --checkpoint "$CKPT" "${PROMPT[@]}" "$@"
