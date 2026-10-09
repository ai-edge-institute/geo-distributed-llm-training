# shellcheck shell=bash
# Q6 - payload compression: Q2 (1 PS + 2 clients on one card, sync every 5 big steps, 3 rounds) with
# min-max uint16 quantisation of the per-round payloads on the clients and the PS. feature profile.
# Golden: golden-commopt = CommOpt-multi-ps + the hand-ported seed overlay (bool flags
# --payload_compression --quantization_mode minmax_uint16, OpenTelemetry off); candidates from
# refactor-phase1b-commopt on (--payload_compression quant --quantization_mode minmax_uint16, shared/compression).
# The flag style is picked from the ref's PS source in scn_launch_env (the driver, before the launch).
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=feature
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_NOTE="payload compression quant minmax_uint16 on clients and PS"
scn_launch_env() {
    if grep -q "quant_huffman" "$WT/server/parameter_server.py"; then
        SCN_PS_ARGS="--payload_compression quant --quantization_mode minmax_uint16"
        SCN_CLIENT_ARGS="$SCN_PS_ARGS"
    else   # CommOpt-multi-ps CLI: boolean --payload_compression; its client needs --disable_opentele here
        SCN_PS_ARGS="--payload_compression --quantization_mode minmax_uint16"
        SCN_CLIENT_ARGS="$SCN_PS_ARGS --disable_opentele"
    fi
    gdlt_log "Q6 compression arguments: PS '$SCN_PS_ARGS', clients '$SCN_CLIENT_ARGS'"
}
