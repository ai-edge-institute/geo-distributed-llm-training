# shellcheck shell=bash
# X2 (P4, negative test, check only): the multi-PS flags are refused with --task_type finetune (multi-PS
# all-reduce is pretraining-only infrastructure since T1.4; finetuning aggregation has no all-reduce of LoRA
# or RAVAN state). CPU only. Probes (finetuning PS command lines, argparse error, exit 2):
#   probe_ps_lora_multips     --adaptation lora + the full multi-PS flag set that lib.sh gives PS 0 of a
#                             two-PS topology (--ps_rank 0 --num_ps 2 --ps_sync_interval 1 --dist_master_addr
#                             --dist_master_port)
#   probe_ps_ravan_numps      --adaptation ravan + --num_ps 2 only
#   probe_ps_hybrid_rank1     --adaptation hybrid_lora + --ps_rank 1 --num_ps 2
# Positive control: the finetuning PS without the flags listens (_x_neg.sh).
source "$(dirname "${BASH_SOURCE[0]}")/_x_neg.sh"
P3_METHOD=lora
SCN_GPUS=0
SCN_NOTE="P4 X2: --task_type finetune with multi-PS flags must be refused"
X2_WANT="the multi-PS flags are accepted only with --task_type pretrain"
scn_after_launch() {
    local port base
    port=$(gdlt_alloc_port) || return 1
    base="$GDLT_PY -m server.parameter_server --rpc_master_port $port --rpc_num_workers 1 --sync_interval $P3_PS_TIMER --task_type finetune --sync_mode sync"
    x_probe probe_ps_lora_multips "" "$X2_WANT" \
        "$base --log_folder $OUT/work/probe1/ps_logs --adaptation lora --ps_rank 0 --num_ps 2 --ps_sync_interval $SCN_PS_SYNC_INTERVAL --dist_master_addr localhost --dist_master_port $DIST_PORT"
    x_probe probe_ps_ravan_numps "" "$X2_WANT" "$base --log_folder $OUT/work/probe2/ps_logs --adaptation ravan --num_ps 2"
    x_probe probe_ps_hybrid_rank1 "" "$X2_WANT" "$base --log_folder $OUT/work/probe3/ps_logs --adaptation hybrid_lora --ps_rank 1 --num_ps 2"
    gdlt_release_ports "$port"
}
scn_check() { x_check; }
