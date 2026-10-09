# shellcheck shell=bash
# Shared settings of the P3 gate scenarios E9a/E9b (sourced; not a scenario itself): Llama-3.2-1B finetuning,
# text generation (ft/textgen_llama1b_owt.yaml), 1 PS (CPU) + 2 clients, one card each, batch 8 x 1024 tokens,
# equivalent batch 32 (4 micro-steps per big step), sync every 10 big steps (40 iterations), 2 rounds.
# First goldens, declared as new behaviour (LLaMA finetuning did not run on the finetuning lineage). gpu profile,
# E tier: the sync checkpoints (about 5 GB each) are reduced to state_stats.json. Modular CLI only.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
SCN_TIER=E
SCN_GPUS=2
SCN_CLIENTS=2
SCN_SYNC_INTERVAL=10
SCN_ROUNDS=2
SCN_BUDGET=3600
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_llama1b_owt.yaml
SCN_YAML=()
scn_prepare() { gdlt_link_owt_llama; }
