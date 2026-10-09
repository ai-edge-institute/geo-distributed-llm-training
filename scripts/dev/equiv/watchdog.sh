#!/usr/bin/env bash
# watchdog.sh <out>: independent of the driver's own budget handling. Once the driver holds the heavy
# lock (<out>/.driver_started), it kills every process recorded in <out>/pids/ if the run has not
# finished within budget + 900 s.
set -uo pipefail
OUT=$1
# shellcheck disable=SC1091
source "$OUT/run.env"
GRACE=900
tree() {   # the pid and its descendants from one ps snapshot (torchrun ranks run in their own sessions)
    ps -e -o pid=,ppid= 2>/dev/null | awk -v root="$1" '{ kids[$2] = kids[$2] " " $1 }
        END { q[1] = root; n = 1; for (i = 1; i <= n; i++) { p = q[i]; print p; k = split(kids[p], a, " "); for (j = 1; j <= k; j++) q[++n] = a[j] } }'
}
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
            # the pid, its descendants (torchrun ranks run in their own sessions) and their groups
            for p in $(tree "$pid"); do kill -s KILL -- "-$p" 2>/dev/null || kill -s KILL "$p" 2>/dev/null || true; done
            log "killed $(basename "$f" .pid) ($pid)"
        done
        exit 0
    fi
    sleep 30
done
log "run finished; exit"
