# shellcheck shell=bash
# Shared settings of the Q-tier scenarios (sourced by Q*.sh; not a scenario itself).
# Baby GPT-2 of client/config/shakespear_char.yaml: 1 layer, 1 head, 64 wide, block 256, dropout 0.2,
# vocab 50304 (the YAML leaves vocab_size unset). batch_size 2, equivalent_batch_size 8 -> 4 micro-steps
# per big step with one process. log_interval 1 traces every step; evals every 10 iterations on 5 batches.
#
# Device: `device: cuda` on one card. On the pre-consolidation main (11eff39) the `device: cpu` path cannot run:
# init_dataloader() passes persistent_workers=True with num_workers=0 for CPU (DataLoader raises
# "persistent_workers option needs num_workers > 0"), and the step logging calls
# torch.cuda.reset_peak_memory_stats() unconditionally (raises without a visible GPU).
SCN_CONFIG=client/config/shakespear_char.yaml
SCN_YAML=(device=cuda log_interval=1 eval_interval=10 eval_iters=5 max_checkpoints=2 max_sync_checkpoints=100)
SCN_BUDGET=900
scn_prepare() { gdlt_link_shakespeare; }
