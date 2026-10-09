# shellcheck shell=bash
# E2 - pretrain LLaMA: Llama-3.2-1B architecture from scratch (config from the HF cache, offline),
# openwebtext_llama (32 GB bins, linked), bf16 FSDP; 1 PS + 2 clients, one card each (torchrun nproc 1),
# 2 rounds of 1 big step (60 micro-steps: 480 / 8) = 120 iterations. fsdp profile.
# No checkpoints: a Llama-1B checkpoint with optimizer state is about 15 GB and both volumes are 99 % full,
# so --save_on_sync is off and the eval (which saves best-*) is moved past the end of the run; the
# comparison covers step losses, syncs and PS rounds only.
SCN_PROFILE=fsdp
SCN_GPUS=2
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=1
SCN_CONFIG=client/config/openwebtext_llama.yaml
SCN_YAML=(log_interval=1 eval_interval=1000000 eval_iters=10 max_checkpoints=1 max_sync_checkpoints=2)
SCN_SYNC_INTERVAL=1
SCN_ROUNDS=2
SCN_SAVE_ON_SYNC=0
SCN_BUDGET=3600
scn_prepare() { gdlt_link_owt_llama; }
