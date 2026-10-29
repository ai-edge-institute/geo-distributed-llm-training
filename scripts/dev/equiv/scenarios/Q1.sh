# shellcheck shell=bash
# Q1 - pretrain, baby GPT-2 on shakespeare_char: 1 PS (CPU) + 1 client, sync every 5 big steps, 3 rounds.
# Compared with the `cpu` profile (bit-exact).
# NOTE (2026-10-08): the plan has Q1 on CPU only. the pre-consolidation main (11eff39) cannot train with `device: cpu`
# (see _q_baby.sh), and the baseline is not patched for it, so Q1 runs the single client on ONE card with
# GDLT_DETERMINISTIC=1 (torch.use_deterministic_algorithms + CUBLAS_WORKSPACE_CONFIG) and is still
# compared bit-exact. Once a ref fixes the CPU path (T1.x), a CPU-only variant can be added as Q1c.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=cpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_NOTE="single client on one card (device: cpu is broken on main); compared bit-exact"
