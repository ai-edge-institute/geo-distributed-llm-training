# shellcheck shell=bash
# X4 (P4, smoke, check only, no golden) - LLaMA pretraining with multi-PS: the E2 set-up (Llama-3.2-1B
# architecture from scratch, openwebtext_llama linked, bf16 FSDP, torchrun nproc 1 per client, one card each,
# 2 rounds of 1 big step) with two PSs, one client per PS, gloo all-reduce every round (ps_sync_interval 1).
# No checkpoints (a Llama-1B checkpoint with optimizer state is about 15 GB): --save_on_sync off, eval moved
# past the end of the run, max_checkpoints 1 (never reached). Check (checks.py multi_ps --no-state): both PSs
# ran 2 rounds, each an all-reduce; PS1 got its initial model from PS0; both clients logged 2 syncs. The client
# models are not compared (no state).
SCN_PROFILE=fsdp
SCN_TIER=E
SCN_GPUS=2
SCN_PS=2
SCN_CLIENTS=2
SCN_NPROC=1
SCN_CONFIG=client/config/openwebtext_llama.yaml
SCN_YAML=(log_interval=1 eval_interval=1000000 eval_iters=10 max_checkpoints=1 max_sync_checkpoints=2)
SCN_SYNC_INTERVAL=1
SCN_ROUNDS=2
SCN_PS_SYNC_INTERVAL=1
SCN_SAVE_ON_SYNC=0
SCN_BUDGET=3600
SCN_NOTE="P4 X4: LLaMA-1B pretraining, 2 PSs x 1 client (FSDP nproc 1), smoke, no state"
scn_prepare() { gdlt_link_owt_llama; }
scn_check() { "$GDLT_PY" "$(dirname "$(dirname "${BASH_SOURCE[0]}")")/checks.py" multi_ps "$OUT" --rounds "$SCN_ROUNDS" --no-state; }
