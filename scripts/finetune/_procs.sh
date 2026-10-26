# shellcheck shell=bash
# _procs.sh: process bookkeeping of the finetuning launchers (sourced, never run directly).
#
# Every process a launcher starts is recorded in a pid file, and the clean-up stops only the recorded processes
# (with their process groups), never other parameter servers or clients on the machine (other users' runs, other
# runs of the same user).
#
#   procs_init <dir>             pid files go to <dir>/pids/
#   procs_start <name> <cmd...>  run <cmd> in the background in its own process group (setsid) and record its pid
#                                in <dir>/pids/<name>.pid; the pid is also left in $PROC_PID. Redirect the
#                                output on the call: procs_start ps python -m server.parameter_server ... > ps.log 2>&1
#   procs_record <name> <pid>    record a process started otherwise (e.g. with a process substitution for tee)
#   procs_stop [name...]         SIGTERM the recorded processes (all when no name is given) and their process groups,
#                                wait up to 10 s, SIGKILL what is left, remove the pid files
PROCS_DIR=""

procs_init() {
    PROCS_DIR="$1/pids"
    mkdir -p "$PROCS_DIR"
}

procs_record() {
    echo "$2" > "$PROCS_DIR/$1.pid"
}

procs_start() {
    local name=$1; shift
    setsid "$@" &
    PROC_PID=$!
    procs_record "$name" "$PROC_PID"
}

procs_stop() {
    local f pid i left names=("$@") pids=()
    [[ -n "$PROCS_DIR" && -d "$PROCS_DIR" ]] || return 0
    if (( ${#names[@]} == 0 )); then
        for f in "$PROCS_DIR"/*.pid; do [[ -e "$f" ]] && names+=("$(basename "$f" .pid)"); done
    fi
    for name in "${names[@]}"; do
        f="$PROCS_DIR/$name.pid"
        [[ -f "$f" ]] || continue
        pid=$(cat "$f")
        rm -f "$f"
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        kill -0 "$pid" 2>/dev/null || continue
        pids+=("$pid")
        # the process group when the process leads one (procs_start), else the process alone
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    (( ${#pids[@]} )) || return 0
    for ((i = 0; i < 10; i++)); do
        left=0
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && left=1; done
        (( left )) || break
        sleep 1
    done
    for pid in "${pids[@]}"; do
        kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; }
    done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    return 0
}
