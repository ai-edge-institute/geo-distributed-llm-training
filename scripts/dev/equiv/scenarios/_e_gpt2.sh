# shellcheck shell=bash
# Shared settings of the GPT-2 124M E-tier scenarios (sourced; not a scenario itself).
# client/config/openwebtext_gpt.yaml: GPT-2 124M from scratch, batch 20, equivalent batch 480, block 1024.
# Data: the GPT-2-token OpenWebText bins already prepared in old/e2e3a_main_ckp202601 (train.bin 18 GB,
# val.bin 8.9 MB) are linked, never copied; nothing is re-tokenised.
# Cost note: IterableTextDataset materialises and shuffles an int64 index array of its whole shard in
# every dataloader worker (8 per rank): about 72 GB of RAM per client and tens of seconds of start-up.
# eval_interval/eval_iters are reduced so that one eval falls inside the run; max_checkpoints 1.
SCN_CONFIG=client/config/openwebtext_gpt.yaml
SCN_YAML=(log_interval=1 eval_interval=100 eval_iters=20 max_checkpoints=1)
scn_prepare() { gdlt_link_owt_gpt openwebtext_gpt; }
