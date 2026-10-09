# shellcheck shell=bash
# E1 - pretrain with FSDP: GPT-2 124M, openwebtext_gpt, 1 PS + 1 client with torchrun nproc_per_node 2 on
# two cards, 2 rounds of 8 big steps (12 micro-steps each: 480 / (20 x 2)) = 192 iterations. fsdp profile.
source "$(dirname "${BASH_SOURCE[0]}")/_e_gpt2.sh"
SCN_PROFILE=fsdp
SCN_GPUS=2
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=2
SCN_SYNC_INTERVAL=8
SCN_ROUNDS=2
SCN_BUDGET=2400
