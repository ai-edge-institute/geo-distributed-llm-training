# shellcheck shell=bash
# Shared part of the P4 negative tests X1 / X2 (sourced; not a scenario itself). Check only, no golden.
#
# A negative test runs refused command lines ("probes") and passes when every probe is refused: it exits
# non-zero within X_PROBE_TIMEOUT seconds and its output contains the expected message. The run itself is
# a normal harness run so that the refusal is shown next to a working set-up (positive control): one
# finetuning PS (task_type finetune, sync mode, one worker slot) is started by the driver and must listen
# (otherwise the driver aborts and the run fails). There are no training clients (SCN_CLIENTS=0); the
# probes are started by scn_after_launch (driver shell, heavy lock held), one after the other, logged to
# logs/<probe>.log, with their command lines in logs/commands.tsv and their results in probes.tsv.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
SCN_TIER=E                 # nothing to keep: no client trains
SCN_CLIENTS=0              # no training clients; the probes are not clients (report.py requires steps of clients only)
SCN_ROUNDS=1
SCN_BUDGET=900
X_PROBE_TIMEOUT=300        # a probe still running after this is not refused (stopped, check fails)

# One finetuning PS with one worker slot (SCN_CLIENTS=0 would give --rpc_num_workers 0)
scn_ps_cmd() {
    local k=$1
    echo "$GDLT_PY -m server.parameter_server --rpc_master_port ${PS_PORTS[$k]} --rpc_num_workers 1 --sync_interval $P3_PS_TIMER --log_folder $OUT/work/ps$k/ps_logs --task_type finetune --adaptation $P3_METHOD --sync_mode sync $SCN_PS_ARGS"
}

# x_probe <name> <cuda-visible-devices> <expected message> <command...>: run one refused command line to its
# end (at most X_PROBE_TIMEOUT s) and append "<name>\t<exit|timeout>\t<expected message>" to probes.tsv
x_probe() {
    local name=$1 cvd=$2 want=$3; shift 3
    local t0 rc
    gdlt_start "$name" "$cvd" "$*"
    t0=$(date +%s)
    while gdlt_alive "${PIDS[$name]}"; do
        if (( $(date +%s) - t0 > X_PROBE_TIMEOUT )); then
            gdlt_log "$name still running after ${X_PROBE_TIMEOUT}s: NOT refused; stopping it"
            gdlt_stop "$name" TERM
            printf '%s\t%s\t%s\n' "$name" timeout "$want" >> "$OUT/probes.tsv"
            return 0
        fi
        sleep 1
    done
    wait "${PIDS[$name]}"; rc=$?; EXIT[$name]=$rc
    gdlt_log "$name exited $rc after $(( $(date +%s) - t0 ))s"
    printf '%s\t%s\t%s\n' "$name" "$rc" "$want" >> "$OUT/probes.tsv"
}

# x_check: pass when every probe exited non-zero (not by timeout) with its expected message in its log, and
# the positive-control PS received nothing (no initial model, no gradients, no RAVAN state).
x_check() {
    local name rc want ok=1 msg="" vals="" n=0 got
    p3_stop_sink
    [[ -s "$OUT/probes.tsv" ]] || { gdlt_check_result 0 "no probes ran"; return 1; }
    while IFS=$'\t' read -r name rc want; do
        n=$((n + 1))
        if [[ "$rc" == timeout ]]; then got="not refused (still running after ${X_PROBE_TIMEOUT}s)"
        elif [[ "$rc" == 0 ]]; then got="not refused (exit 0)"
        elif grep -aqF -- "$want" "$OUT/logs/$name.log"; then got="refused"
        else got="exit $rc without the expected message"; fi
        [[ "$got" == refused ]] || { ok=0; msg+="$name: $got; "; }
        vals+="${vals:+, }\"$name\": \"$got\""
    done < "$OUT/probes.tsv"
    if grep -aqE "Received initial model|Received gradients|Received RAVAN" "$OUT/logs/ps0.log" 2>/dev/null; then
        ok=0; msg+="ps0 received a payload; "
    fi
    (( ok )) && msg="ok: all $n probes refused with the expected message; positive-control PS listened and received nothing"
    gdlt_check_result "$ok" "$msg" "{\"probes\": {$vals}, \"compare\": {\"probes\": {$vals}}}"
    (( ok ))
}
