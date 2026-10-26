# shellcheck shell=bash
# Shared settings of the P3 gate scenarios E9a/E9b (sourced; not a scenario itself): Llama-3.2-1B-Instruct finetuning from the
# Hugging Face weights, text generation on tiny-shakespeare tokenised with the Llama tokenizer
# ($GDLT_V/p3/data/shakespeare_llama, uint32, made by scripts/dev/equiv/prepare_shakespeare_llama.py; there is no
# LLaMA-tokenised SQuAD), 1 PS (CPU) + 2 clients, one card each under torchrun --nproc_per_node=1 (FSDP, bf16 mixed
# precision), batch 8 x 256 tokens, equivalent batch 32 (4 micro-steps per big step), sync every 12 big steps
# (48 iterations), 2 rounds (96 iterations). First goldens, declared as new behaviour. gpu profile, E tier
# (state_stats.json of the sync checkpoints, about 5 GB each). Modular CLI only.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
: "${GDLT_DATA_SHAKESPEARE_LLAMA:=$GDLT_V/p3/data/shakespeare_llama}"
# Hub-layout cache with meta-llama/Llama-3.2-1B-Instruct (hf_model_id of ft/textgen_llama1b_shakespeare.yaml, read
# offline): HF_HUB_CACHE / TRANSFORMERS_CACHE of the clients (driver.sh sets $GDLT_HF_HOME/hub, SCN_ENV wins)
: "${GDLT_HF_LLAMA_CACHE:=$GDLT_HF_HOME/hub}"
SCN_ENV+=" HF_HUB_CACHE=$GDLT_HF_LLAMA_CACHE TRANSFORMERS_CACHE=$GDLT_HF_LLAMA_CACHE"
SCN_TIER=E
SCN_GPUS=2
SCN_CLIENTS=2
SCN_NPROC=1
SCN_SYNC_INTERVAL=12
SCN_ROUNDS=2
SCN_BUDGET=3600
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_llama1b_shakespeare.yaml
SCN_YAML=()
p3_link_shakespeare_llama() {
    local f
    if [[ ! -f "$GDLT_DATA_SHAKESPEARE_LLAMA/train.bin" || ! -f "$GDLT_DATA_SHAKESPEARE_LLAMA/val.bin" ]]; then
        gdlt_log "building the LLaMA-tokenised shakespeare in $GDLT_DATA_SHAKESPEARE_LLAMA"
        HF_HOME="$GDLT_HF_HOME" HF_HUB_CACHE="$GDLT_HF_HOME/hub" TRANSFORMERS_CACHE="$GDLT_HF_HOME/hub" \
            CUDA_VISIBLE_DEVICES="" "$GDLT_P/bin/heavy" "$GDLT_PY" -I "$P3_SCN_DIR/../prepare_shakespeare_llama.py" \
            "$GDLT_DATA_SHAKESPEARE/input.txt" "$GDLT_DATA_SHAKESPEARE_LLAMA" || return 1
    fi
    for f in train.bin val.bin; do gdlt_link "$GDLT_DATA_SHAKESPEARE_LLAMA/$f" "$WT/client/data/shakespeare_llama/$f"; done
}
scn_prepare() { p3_link_shakespeare_llama; }
