# shellcheck shell=bash
# E7 - payload compression at E-tier: E1 topology (GPT-2 124M, 1 PS + 1 client
# with torchrun nproc 2 on two cards, 2 rounds of 8 big steps) with payload compression quant / minmax_uint16 on
# client and PS. fsdp profile against a golden recorded at golden-commopt (CommOpt-multi-ps + seed overlay).
# Flag style picked from the ref (CommOpt: boolean --payload_compression, client needs --disable_opentele).
source "$(dirname "${BASH_SOURCE[0]}")/_e_gpt2.sh"
SCN_PROFILE=fsdp
SCN_GPUS=2
SCN_PS=1
SCN_CLIENTS=1
SCN_NPROC=2
SCN_SYNC_INTERVAL=8
SCN_ROUNDS=2
SCN_BUDGET=2400
SCN_NOTE="E1 topology with payload compression quant minmax_uint16 (P2 gate)"
scn_launch_env() {
    if grep -q "quant_huffman" "$WT/server/parameter_server.py"; then
        SCN_PS_ARGS="--payload_compression quant --quantization_mode minmax_uint16"
        SCN_CLIENT_ARGS="$SCN_PS_ARGS"
    else
        SCN_PS_ARGS="--payload_compression --quantization_mode minmax_uint16"
        SCN_CLIENT_ARGS="$SCN_PS_ARGS --disable_opentele"
    fi
    gdlt_log "E7 compression arguments: PS '$SCN_PS_ARGS', clients '$SCN_CLIENT_ARGS'"
}
