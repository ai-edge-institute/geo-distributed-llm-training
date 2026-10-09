# shellcheck shell=bash
# Q1c - Q1 on CPU only: no visible card (CUDA_VISIBLE_DEVICES=""), `device: cpu`. cpu profile.
# Needs a ref with the CPU-path fix of T1.4 (refactor-phase1-t1.4-task-type and later); on older refs the
# client fails at start-up (see _q_baby.sh). Its own golden is a Q1c run; against the Q1 golden (one card,
# `device: cuda`) only the first batch, the syncs and the checkpoint names are expected to match exactly,
# since CPU and CUDA kernels round differently.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=cpu
SCN_GPUS=0
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_YAML=(device=cpu log_interval=1 eval_interval=10 eval_iters=5 max_checkpoints=2 max_sync_checkpoints=100)
SCN_NOTE="single client on CPU only, no visible card (needs the T1.4 CPU-path fix)"
