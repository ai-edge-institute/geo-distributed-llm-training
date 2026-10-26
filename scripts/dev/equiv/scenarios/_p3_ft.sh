# shellcheck shell=bash
# Shared settings of the P3 finetuning scenarios Q8, Q8b, Q9, Q10 (sourced by those files; not a
# scenario itself). Runs with scripts/dev/equiv/run.sh of the harness (refactor-phase0-harness, merged
# into refactor-phase1), e.g. from a harness checkout:
#   scripts/dev/equiv/run.sh --scenario Q9 --ref 850a6e8 --seed 4096 --keep-state \
#       --scenario-dir <refactor-phase2 checkout>/scripts/dev/equiv/scenarios --out <dir>
#
# Two CLIs, chosen per ref:
# * modular (refactor-phase2 after the merge with main, P3b; detected by client/tasks/finetune/):
#   PS:     python -m server.parameter_server --task_type finetune --adaptation A --sync_mode sync
#                  --rpc_master_port P --rpc_num_workers N --sync_interval S --log_folder DIR
#   client: python -m client.main --config YAML (+ task_type=finetune, adaptation=A) --runs_root DIR
#                  --rpc_master_addr H --rpc_master_port P --rpc_num_workers N --rpc_worker_rank R
#                  --save_on_sync --sync_mode sync --sync_interval K --max_sync_rounds M --seed --deterministic
# * finetuning lineage before the merge (vis-ravan -> refactor-phase2 up to bef64c4; the goldens):
#   PS:     python -m server.parameter_server --rpc_master_port P --rpc_num_workers N
#                  --sync_interval S --log_folder DIR [--sync_mode sync]
#   client: ADAPTATION_METHOD=lora|ravan|hybrid_lora python -m client.train --config YAML
#                  --rpc_master_addr H --rpc_master_port P --rpc_num_workers N --rpc_worker_rank R
#                  --save_on_sync [--sync_mode sync --sync_interval K --max_sync_rounds M]
#   --sync_mode exists from 5d7c4b0 ("Add step-based sync mode") on. On a ref without it (the vis-ravan
#   tip) the scenario falls back to the PS timer (time-based, NOT deterministic, the run ends at the
#   budget) and says so in the client log; never record a golden on such a ref.
# The YAMLs (ft/) carry no output paths: old refs get log_dir / model.out_dir from gdlt_make_config, the
# modular CLI refuses them and gets --runs_root.
#
# Topology: 1 PS on CPU + 2 clients sharing one card, step-based sync, gpu profile, Q tier
# (checkpoints kept in state/). equivalent_batch_size == batch_size, so 1 big step = 1 iteration.
#
# Seeds: the finetuning client seeds every rank with RANDOM_SEED * rpc_worker_rank + dist_rank (no
# time term unless --restore_from_failure, where GDLT_SEED replaces it). GDLT_DETERMINISTIC=1 (always
# exported by the driver) enables torch.use_deterministic_algorithms from 8609a3f on refactor-phase2 and
# on p3a-pre-port-harness (850a6e8 + the same commit); older refs ignore it and are not reproducible at
# the gpu profile. No --seed / --deterministic flags (the runner adds them only when --help lists them).
#
# Telemetry: the vis-ravan exporter (E2E3A_INFLUX_*) fails at start-up without an endpoint, the
# refactor-phase2 one reads VIS_INFLUX_*. scn_launch_env starts a local write sink (ft/influx_sink.py:
# counts points into <out>/sink/influx_counts.json, stores nothing, exits after the budget + 600 s or
# when scn_check stops it) and points both variable sets at it. No database is written.
#
# Data: shakespeare_char = the harness' prepared copy ($GDLT_DATA_SHAKESPEARE, same sha256 as the
# P3 copy); SQuAD subset (Q8) = $GDLT_DATA_SQUAD_FT/{train,val}_gpt2.bin made by
# scripts/dev/equiv/prepare_squad_subset_ft.py (first 2 000 train / 400 validation examples,
# tokenised like client/data/squad/prepare.py); scn_prepare builds it under bin/heavy when missing.

P3_SCN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${GDLT_DATA_SQUAD_FT:=$GDLT_V/p3/data/squad_subset_t}"

SCN_PROFILE=gpu
SCN_GPUS=1                 # both clients share one card
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0                # one plain process per client (no torchrun / FSDP)
SCN_SYNC_INTERVAL=10       # big steps between syncs
SCN_ROUNDS=2
SCN_BUDGET=600
SCN_SAVE_ON_SYNC=1
SCN_DATALOADER_WORKERS=0   # informational only
# HF_HOME, HF_HUB_CACHE, TRANSFORMERS_CACHE (= hf_cache/hub; the login profile's hf_cache/transformers
# lacks the gpt2 tokenizer), HF_HUB_OFFLINE and TMPDIR=/tmp come from driver.sh.
SCN_ENV="HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$GDLT_HF_HOME/datasets OTEL_SDK_DISABLED=true"
P3_PS_TIMER=30             # PS --sync_interval (seconds); only drives syncs on refs without --sync_mode
P3_METHOD=lora             # ADAPTATION_METHOD, set by each scenario

p3_new_cli() { [[ -d "$WT/client/tasks/finetune" ]]; }
p3_ref_has_sync_mode() { p3_new_cli || grep -q -- 'sync_mode' "$WT/client/train.py" 2>/dev/null; }
p3_ps_has_sync_mode() { grep -q -- '--sync_mode' "$WT/server/parameter_server.py" 2>/dev/null; }

# lib.sh's gdlt_make_config with three changes: the YAMLs live next to this file (absolute SCN_CONFIG is
# accepted), <dir>/logs is created (the old finetuning client does not create log_dir; FileHandler
# fails), and the modular CLI gets task_type=finetune and adaptation=$P3_METHOD.
gdlt_make_config() {
    local dir=$1 r=$2; shift 2
    local src=${SCN_CONFIGS[$r]:-$SCN_CONFIG} paths=() ft=()
    [[ "$src" == /* ]] || src="$WT/$src"
    gdlt_supports runs_root || paths=("log_dir=$dir/logs" "model.out_dir=$dir/out")
    p3_new_cli && ft=("task_type=finetune" "adaptation=$P3_METHOD")
    mkdir -p "$dir/logs"
    CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/cfgtool.py" "$src" "$dir/config.yaml" \
        "${paths[@]}" "${ft[@]}" "${SCN_YAML[@]}" "$@"
}

p3_link_squad_subset() {
    local f
    if [[ ! -f "$GDLT_DATA_SQUAD_FT/train_gpt2.bin" || ! -f "$GDLT_DATA_SQUAD_FT/val_gpt2.bin" ]]; then
        gdlt_log "building the SQuAD subset in $GDLT_DATA_SQUAD_FT"
        HF_HOME="$GDLT_HF_HOME" HF_HUB_CACHE="$GDLT_HF_HOME/hub" TRANSFORMERS_CACHE="$GDLT_HF_HOME/hub" \
            CUDA_VISIBLE_DEVICES="" "$GDLT_P/bin/heavy" "$GDLT_PY" -I "$P3_SCN_DIR/../prepare_squad_subset_ft.py" \
            "$GDLT_DATA_SQUAD_FT" 2000 400 || return 1
    fi
    for f in train_gpt2.bin val_gpt2.bin; do gdlt_link "$GDLT_DATA_SQUAD_FT/$f" "$WT/client/data/squad_subset/$f"; done
}

# driver shell, after the heavy lock is held and right before the PS starts
scn_launch_env() {
    local d=$OUT/sink i
    mkdir -p "$d"
    CUDA_VISIBLE_DEVICES="" setsid "$GDLT_PY" "$P3_SCN_DIR/ft/influx_sink.py" "$d/port" "$d/influx_counts.json" \
        $((BUDGET + 600)) > "$d/sink.log" 2>&1 < /dev/null &
    echo $! > "$d/sink.pid"
    for ((i = 0; i < 100; i++)); do [[ -s "$d/port" ]] && break; sleep 0.2; done
    [[ -s "$d/port" ]] || { gdlt_log "influx sink did not start"; return 1; }
    local url="http://127.0.0.1:$(cat "$d/port")"
    export E2E3A_INFLUX_URL=$url E2E3A_INFLUX_ORG=equiv E2E3A_INFLUX_TOKEN=equiv-token E2E3A_INFLUX_BUCKET=gdlt_refactor_test
    export VIS_INFLUX_URL=$url VIS_INFLUX_ORG=equiv VIS_INFLUX_TOKEN=equiv-token VIS_INFLUX_BUCKET=gdlt_refactor_test
    gdlt_log "influx sink on $url (pid $(cat "$d/sink.pid"))"
}

p3_stop_sink() {
    local pid
    pid=$(cat "$OUT/sink/sink.pid" 2>/dev/null) || return 0
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -TERM "$pid" 2>/dev/null
    sleep 1
    return 0
}

scn_ps_cmd() {
    local k=$1 extra=""
    p3_new_cli && extra=" --task_type finetune --adaptation $P3_METHOD"
    p3_ps_has_sync_mode && p3_ref_has_sync_mode && extra+=" --sync_mode sync"
    echo "$GDLT_PY -m server.parameter_server --rpc_master_port ${PS_PORTS[$k]} --rpc_num_workers $(gdlt_workers_on_ps "$k") --sync_interval $P3_PS_TIMER --log_folder $OUT/work/ps$k/ps_logs$extra $SCN_PS_ARGS"
}

scn_client_cmd() {
    local r=$1 wd=$2; shift 2
    local k extra=""
    k=$(gdlt_ps_of "$r")
    (( SCN_SAVE_ON_SYNC )) && extra+=" --save_on_sync"
    if p3_new_cli; then
        local pre="$GDLT_PY -m $(gdlt_client_module)"
        # SCN_NPROC > 0: torchrun (FSDP path of the finetuning task)
        (( SCN_NPROC > 0 )) && pre="$GDLT_PY -m torch.distributed.run --standalone --nproc_per_node=$SCN_NPROC -m $(gdlt_client_module)"
        gdlt_supports runs_root && extra+=" --runs_root $wd/runs"
        echo "$pre --config $wd/config.yaml --rpc_master_addr localhost --rpc_master_port ${PS_PORTS[$k]} --rpc_worker_rank $(gdlt_rank_on_ps "$r") --rpc_num_workers $(gdlt_workers_on_ps "$k")$extra --sync_mode sync --sync_interval $SCN_SYNC_INTERVAL --max_sync_rounds $SCN_ROUNDS$(gdlt_seed_flags) $SCN_CLIENT_ARGS $*"
        return
    fi
    if p3_ref_has_sync_mode; then
        extra+=" --sync_mode sync --sync_interval $SCN_SYNC_INTERVAL --max_sync_rounds $SCN_ROUNDS"
    else
        gdlt_log "WARNING: $(git -C "$WT" rev-parse --short HEAD) has no --sync_mode: time-based sync (PS timer ${P3_PS_TIMER}s), not deterministic; the run ends at the budget" >&2
    fi
    echo "env ADAPTATION_METHOD=$P3_METHOD $GDLT_PY -m client.train --config $wd/config.yaml --rpc_master_addr localhost --rpc_master_port ${PS_PORTS[$k]} --rpc_worker_rank $(gdlt_rank_on_ps "$r") --rpc_num_workers $(gdlt_workers_on_ps "$k")$extra$(gdlt_seed_flags) $SCN_CLIENT_ARGS $*"
}

# p3_check <extra-ok:0|1> <extra-message> [extra json for "compare"]: common checks + check.json
# Common: every client logged >= SCN_ROUNDS sync lines, no traceback, no failed sync, exit 0.
p3_check() {
    local xok=$1 xmsg=$2 xcmp=${3:-}
    local r log n ok=1 msg="" syncs=""
    p3_stop_sink
    for ((r = 0; r < SCN_CLIENTS; r++)); do
        log=$OUT/logs/client$r.log
        n=$(grep -ac "Synchronized with parameter server" "$log" 2>/dev/null)
        syncs+="${syncs:+, }\"client$r\": ${n:-0}"
        (( ${n:-0} >= SCN_ROUNDS )) || { ok=0; msg+="client$r: ${n:-0} sync lines < $SCN_ROUNDS; "; }
        grep -aq "Traceback" "$log" 2>/dev/null && { ok=0; msg+="client$r: traceback; "; }
        grep -aq "Parameter synchronization failed" "$log" 2>/dev/null && { ok=0; msg+="client$r: sync failed; "; }
    done
    (( xok )) || ok=0
    msg+="$xmsg"
    (( ok )) && msg="ok: ${msg:-all clients completed $SCN_ROUNDS syncs}"
    gdlt_check_result "$ok" "$msg" "{\"syncs\": {$syncs}, \"compare\": {\"syncs\": {$syncs}${xcmp:+, $xcmp}}}"
    (( ok ))
}
