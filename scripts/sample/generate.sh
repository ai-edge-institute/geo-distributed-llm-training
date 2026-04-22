# !/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export CUDA_VISIBLE_DEVICES=3

# Check if the third argument is provided and is "interactive"
if [ "$#" -eq 3 ] && [ "$3" = "interactive" ]; then
    INTERACTIVE="--interactive"
fi

python -m client.sample_llama --checkpoint "$1" --prompt "$2" $INTERACTIVE