# shellcheck shell=bash
# E4 - pretrain FedAvg: GPT-2 124M, client/config/openwebtext_{0,1,2}_fedavg.yaml (batch 40, dataset
# `openwebtext` -> the GPT-2 bins are linked into client/data/openwebtext/), 1 PS + 3 clients, one card
# each (torchrun nproc 1), sync every 20 big steps (12 micro-steps) = 240 iterations per round, 3 rounds.
# fedavg profile (T1.5): with three clients the PS sums gradients in arrival order (fp32 addition of three
# terms is order-dependent) and the bf16 clients run a non-deterministic Flash Attention backward, so E4 is not
# reproducible within the fsdp tolerance even on one ref; fedavg = 3 x the measured same-code spread
# (tolerances.json, _noise_floor_fedavg).
SCN_PROFILE=fedavg
SCN_GPUS=3
SCN_PS=1
SCN_CLIENTS=3
SCN_NPROC=1
SCN_CONFIG=client/config/openwebtext_0_fedavg.yaml
SCN_CONFIGS=(client/config/openwebtext_0_fedavg.yaml client/config/openwebtext_1_fedavg.yaml client/config/openwebtext_2_fedavg.yaml)
SCN_YAML=(log_interval=1 eval_interval=250 eval_iters=20 max_checkpoints=1)
SCN_SYNC_INTERVAL=20
SCN_ROUNDS=3
SCN_BUDGET=3600
scn_prepare() { gdlt_link_owt_gpt openwebtext; }
