# shellcheck shell=bash
# E3 - pretrain multi-PS: GPT-2 124M, 2 PS (gloo, CPU) x 1 client each on its own card (torchrun nproc 1),
# ps_sync_interval 1, 3 rounds of 4 big steps (24 micro-steps) = 288 iterations. fsdp profile + PS states equal.
source "$(dirname "${BASH_SOURCE[0]}")/_e_gpt2.sh"
SCN_PROFILE=fsdp
SCN_GPUS=2
SCN_PS=2
SCN_CLIENTS=2
SCN_NPROC=1
SCN_SYNC_INTERVAL=4
SCN_ROUNDS=3
SCN_PS_SYNC_INTERVAL=1
SCN_BUDGET=3000
scn_check() { "$GDLT_PY" "$H/checks.py" multi_ps "$OUT" --rounds "$SCN_ROUNDS"; }
