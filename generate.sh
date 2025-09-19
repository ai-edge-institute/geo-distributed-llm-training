# !/bin/bash

export CUDA_VISIBLE_DEVICES=3

# Check if the third argument is provided and is "interactive"
if [ "$#" -eq 3 ] && [ "$3" = "interactive" ]; then
    INTERACTIVE="--interactive"
fi

python -m client.sample_llama --checkpoint "$1" --prompt "$2" $INTERACTIVE