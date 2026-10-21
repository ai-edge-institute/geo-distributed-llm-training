# shellcheck shell=bash
# Q13 (P7.5, issue #40) - PS round timeout and stale-update discard: 1 PS + 2 single-process baby clients on
# one card (Q-tier baby GPT-2 of _q_baby.sh), PS --round_timeout 3 s. Client 0 syncs every 5 big steps for
# 6 rounds; client 1 (the straggler) every 400 big steps (about 7 s per round on an H100) for 2 rounds.
# Expected course: client 0's rounds time out and are aggregated with one worker; client 1's uploads are
# based on an older model version, are discarded, and client 1 continues from the current parameters; once
# client 0 has finished, client 1's rounds time out alone.
# Check only, no golden (`checks.py round_timeout`): which rounds time out depends on wall-clock timing, so
# the traces are not reproducible. Pass = at least one "aggregated 1/2 workers after timeout" and at least
# one "discarded stale update" in the PS log, both clients exit 0, each client logged its rounds, no budget
# expiry.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=6
SCN_PS_ARGS="--round_timeout 3"
SCN_BUDGET=600
Q13_SYNC_STEPS=(5 400)
Q13_ROUNDS=(6 2)
SCN_NOTE="P7.5 Q13: --round_timeout 3, client 0 every 5 big steps x 6 rounds, client 1 every 400 x 2 (check only)"
# lib.sh's scn_client_cmd with the sync cadence and the round count of each client
eval "$(declare -f scn_client_cmd | sed '1s/^scn_client_cmd/q13_lib_client_cmd/')"
scn_client_cmd() {
    local r=$1 cmd
    cmd=$(q13_lib_client_cmd "$@")
    cmd=${cmd/--sync_interval $SCN_SYNC_INTERVAL --max_sync_rounds $SCN_ROUNDS/--sync_steps ${Q13_SYNC_STEPS[$r]} --max_sync_rounds ${Q13_ROUNDS[$r]}}
    echo "$cmd"
}
scn_check() { "$GDLT_PY" "$H/checks.py" round_timeout "$OUT" --rounds "$(IFS=,; echo "${Q13_ROUNDS[*]}")"; }
