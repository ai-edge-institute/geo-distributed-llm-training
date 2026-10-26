# shellcheck shell=bash
# Shared settings of the P3 gate scenarios E8a/E8b/E8c (sourced; not a scenario itself): GPT2ForQuestionAnswering
# from the Hugging Face weights on the full SQuAD v1.1 (87 599 train / 10 570 validation examples, tokenised like
# client/data/squad/prepare.py by scripts/dev/equiv/prepare_squad_subset_ft.py into $GDLT_V/p3/data/squad_full),
# 1 PS (CPU) + 2 clients, one card each, under torchrun --nproc_per_node=1 (the FSDP + PEFT path, bf16 mixed
# precision, use_orig_params; E8c overrides to plain python), batch 8, equivalent batch 32 (4 micro-steps per big step), sync every 25 big steps (100 iterations), 2 rounds; eval every 100 iterations on 20 batches
# (plus the test-accuracy pass over the client's half of the validation split). gpu profile, E tier
# (state_stats.json of the sync checkpoints). Modular CLI only (refactor-phase2 after the merge with main).
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
: "${GDLT_DATA_SQUAD_FULL:=$GDLT_V/p3/data/squad_full_t}"
SCN_TIER=E
SCN_GPUS=2
SCN_CLIENTS=2
SCN_NPROC=1
SCN_SYNC_INTERVAL=25
SCN_ROUNDS=2
SCN_BUDGET=2400
SCN_CONFIG=$P3_SCN_DIR/ft/qa_gpt2_squad_subset.yaml
SCN_YAML=(dataset=squad_full init_from=hf equivalent_batch_size=32 eval_interval=100 eval_iters=20 log_interval=1)

p3_link_squad_full() {
    local f
    if [[ ! -f "$GDLT_DATA_SQUAD_FULL/train_gpt2.bin" || ! -f "$GDLT_DATA_SQUAD_FULL/val_gpt2.bin" ]]; then
        gdlt_log "building the full SQuAD split in $GDLT_DATA_SQUAD_FULL"
        HF_HOME="$GDLT_HF_HOME" HF_HUB_CACHE="$GDLT_HF_HOME/hub" TRANSFORMERS_CACHE="$GDLT_HF_HOME/hub" \
            CUDA_VISIBLE_DEVICES="" "$GDLT_P/bin/heavy" "$GDLT_PY" -I "$P3_SCN_DIR/../prepare_squad_subset_ft.py" \
            "$GDLT_DATA_SQUAD_FULL" 87599 10570 || return 1
    fi
    for f in train_gpt2.bin val_gpt2.bin; do gdlt_link "$GDLT_DATA_SQUAD_FULL/$f" "$WT/client/data/squad_full/$f"; done
}
scn_prepare() { p3_link_squad_full; }
