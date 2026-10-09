# shellcheck shell=bash
# X1 (P4, negative test, check only): payload compression is refused on the finetuning paradigm (v1 sends
# named LoRA pseudo-gradients and RAVAN states uncompressed). Probes, each against the Q8 set-up (LoRA,
# GPT2ForQuestionAnswering, SQuAD subset, one card):
#   probe_client_lora  the Q8 client 0 command line + --payload_compression quant --quantization_mode
#                      minmax_uint16 -> ValueError from client/main.py before any contact with the PS
#   probe_ps_lora      the finetuning PS command line + the same flags -> argparse error (exit 2)
# Positive control: the finetuning PS without the flags listens (_x_neg.sh). Pass = both probes refused with
# the expected message and the control PS received nothing.
source "$(dirname "${BASH_SOURCE[0]}")/_x_neg.sh"
P3_METHOD=lora
SCN_GPUS=1
SCN_CONFIG=$P3_SCN_DIR/ft/qa_gpt2_squad_subset.yaml
SCN_NOTE="P4 X1: LoRA client / finetuning PS with --payload_compression quant must be refused"
X1_FLAGS="--payload_compression quant --quantization_mode minmax_uint16"
scn_prepare() { p3_link_squad_subset; }
scn_after_launch() {
    local wd=$OUT/work/probe_client_lora probe_port
    gdlt_make_config "$wd" 0
    # the client talks to ps0 (rank 0 of 1); with SCN_CLIENTS=0 the generic helpers would say 0 workers
    x_probe probe_client_lora "${CARDS[0]}" "--payload_compression is not supported for task_type finetune" \
        "$GDLT_PY -m $(gdlt_client_module) --config $wd/config.yaml --rpc_master_addr localhost --rpc_master_port ${PS_PORTS[0]} --rpc_worker_rank 0 --rpc_num_workers 1 --save_on_sync --runs_root $wd/runs --sync_mode sync --sync_interval $SCN_SYNC_INTERVAL --max_sync_rounds 2$(gdlt_seed_flags) $X1_FLAGS"
    probe_port=$(gdlt_alloc_port) || return 1
    x_probe probe_ps_lora "" "the finetuning PS (--task_type finetune) does not compress payloads" \
        "$GDLT_PY -m server.parameter_server --rpc_master_port $probe_port --rpc_num_workers 2 --sync_interval $P3_PS_TIMER --log_folder $OUT/work/probe_ps_lora/ps_logs --task_type finetune --adaptation lora --sync_mode sync $X1_FLAGS"
    gdlt_release_ports "$probe_port"
}
scn_check() { x_check; }
