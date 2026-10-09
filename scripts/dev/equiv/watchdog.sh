#!/usr/bin/env bash
# watchdog.sh <out>: independent of the driver's own budget handling. Once the driver holds the heavy
# lock (<out>/.driver_started), it kills every process recorded in <out>/pids/ if the run has not
# finished within budget + 900 s.
set -uo pipefail
OUT=$1
# shellcheck disable=SC1091
source "$OUT/run.env"
GRACE=900
log() { echo "[watchdog $(date -u +%H:%M:%S)] $*"; }
log "armed (budget $BUDGET s + grace $GRACE s after the driver starts)"
while [[ ! -f "$OUT/.driver_started" ]]; do
    [[ -f "$OUT/run.exit" ]] && { log "run finished before the driver started"; exit 0; }
    sleep 30
done
deadline=$(( $(date +%s) + BUDGET + GRACE ))
while [[ ! -f "$OUT/run.exit" ]]; do
    if (( $(date +%s) > deadline )); then
        log "deadline passed: killing recorded processes"
        echo 1 > "$OUT/.watchdog_fired"
        for f in "$OUT"/pids/*.pid; do
            [[ -f "$f" ]] || continue
            pid=$(cat "$f")
            [[ "$pid" =~ ^[0-9]+$ ]] || continue
            kill -s KILL -- "-$pid" 2>/dev/null || kill -s KILL "$pid" 2>/dev/null || true
            log "killed $(basename "$f" .pid) ($pid)"
        done
        exit 0
    fi
    sleep 30
done
log "run finished; exit"
