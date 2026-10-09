# shellcheck shell=bash
# L1 - smoke test, single-process LLaMA (check only, no golden): Llama-3.2-1B from scratch, openwebtext_llama
# (linked), 1 PS + 1 client WITHOUT torchrun on one card (fp32), batch 2, equivalent batch 8 -> 4 micro-steps per
# big step, 2 rounds of 1 big step = 8 iterations (7 step lines). No checkpoints and no eval (a Llama-1B checkpoint
# with optimizer state is about 15 GB). Pass = run exit 0 with step lines and 2 syncs in the trace; before the
# P2 fix (refactor-phase1b 9bd7f55) the client failed at the first step (GPT-2 call signature).
# Not for compare.py: run it and read summary.md.
SCN_PROFILE=fsdp
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=0
SCN_CONFIG=client/config/openwebtext_llama.yaml
SCN_YAML=(batch_size=2 equivalent_batch_size=8 log_interval=1 eval_interval=1000000 eval_iters=2 max_checkpoints=1 max_sync_checkpoints=2)
SCN_SYNC_INTERVAL=1
SCN_ROUNDS=2
SCN_SAVE_ON_SYNC=0
SCN_BUDGET=1800
SCN_NOTE="single-process LLaMA-1B smoke test (check only), 8 iterations"
scn_prepare() { gdlt_link_owt_llama; }
