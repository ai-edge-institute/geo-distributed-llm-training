#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# CRITICAL: Disable telemetry to prevent hang
export OTEL_SDK_DISABLED=true
export OTEL_EXPORTER_OTLP_ENDPOINT=""

RPC_MASTER_ADDR="localhost"
RPC_MASTER_PORT=4242
RPC_NUM_WORKERS=1
RPC_WORKER_RANK=0
CONFIG_FILE="client/config/finetune_shakespeare_char.yaml"   # adaptation: ravan

epochs=3
timeout_sec=1800
sync_interval=20

timestamp=$(date +%Y%m%d_%H%M%S)
results_dir="results/ravan_3epoch_${timestamp}"
ps_logs_dir="ps_logs_ravan_${timestamp}"
mkdir -p "$results_dir" "$ps_logs_dir"

start_ps(){
  pkill -f "server.parameter_server" 2>/dev/null || true
  sleep 1
  python -m server.parameter_server --task_type finetune --adaptation ravan \
    --rpc_master_port "$RPC_MASTER_PORT" \
    --rpc_num_workers "$RPC_NUM_WORKERS" \
    --sync_interval "$sync_interval" \
    --log_folder "$ps_logs_dir" \
    >"$ps_logs_dir/ps.out" 2>&1 &
  PS_PID=$!
  sleep 5
  if kill -0 "$PS_PID" 2>/dev/null; then
    echo "Parameter server started (PID=$PS_PID)"
  else
    echo "Parameter server failed to start"
    exit 1
  fi
}

stop_ps(){
  kill "${PS_PID-}" 2>/dev/null || true
  wait "${PS_PID-}" 2>/dev/null || true
  pkill -f "server.parameter_server" 2>/dev/null || true
}

trap stop_ps EXIT

echo "Starting RAVAN training test with telemetry disabled..."
start_ps

logfile="$results_dir/ravan_3epoch.log"

timeout "$timeout_sec" python -u -m client.main \
  --config "$CONFIG_FILE" \
  --runs_root "$results_dir/runs" \
  --rpc_master_addr "$RPC_MASTER_ADDR" \
  --rpc_master_port "$RPC_MASTER_PORT" \
  --rpc_num_workers "$RPC_NUM_WORKERS" \
  --rpc_worker_rank "$RPC_WORKER_RANK" 2>&1 | tee "$logfile"

echo "Training completed!"
echo "Log file: $logfile"#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# CRITICAL: Disable telemetry to prevent hang
export OTEL_SDK_DISABLED=true
export OTEL_EXPORTER_OTLP_ENDPOINT=""

RPC_MASTER_ADDR="localhost"
RPC_MASTER_PORT=4242
RPC_NUM_WORKERS=1
RPC_WORKER_RANK=0
CONFIG_FILE="client/config/finetune_shakespeare_char.yaml"   # adaptation: ravan

epochs=3
timeout_sec=1800
sync_interval=20

timestamp=$(date +%Y%m%d_%H%M%S)
results_dir="results/ravan_3epoch_${timestamp}"
ps_logs_dir="ps_logs_ravan_${timestamp}"
mkdir -p "$results_dir" "$ps_logs_dir"

start_ps(){
  pkill -f "server.parameter_server" 2>/dev/null || true
  sleep 1
  python -m server.parameter_server --task_type finetune --adaptation ravan \
    --rpc_master_port "$RPC_MASTER_PORT" \
    --rpc_num_workers "$RPC_NUM_WORKERS" \
    --sync_interval "$sync_interval" \
    --log_folder "$ps_logs_dir" \
    >"$ps_logs_dir/ps.out" 2>&1 &
  PS_PID=$!
  sleep 5
  if kill -0 "$PS_PID" 2>/dev/null; then
    echo "Parameter server started (PID=$PS_PID)"
  else
    echo "Parameter server failed to start"
    exit 1
  fi
}

stop_ps(){
  kill "${PS_PID-}" 2>/dev/null || true
  wait "${PS_PID-}" 2>/dev/null || true
  pkill -f "server.parameter_server" 2>/dev/null || true
}

trap stop_ps EXIT

echo "Starting RAVAN training test with telemetry disabled..."
start_ps

logfile="$results_dir/ravan_3epoch.log"

timeout "$timeout_sec" python -u -m client.main \
  --config "$CONFIG_FILE" \
  --runs_root "$results_dir/runs" \
  --rpc_master_addr "$RPC_MASTER_ADDR" \
  --rpc_master_port "$RPC_MASTER_PORT" \
  --rpc_num_workers "$RPC_NUM_WORKERS" \
  --rpc_worker_rank "$RPC_WORKER_RANK" 2>&1 | tee "$logfile"

echo "Training completed!"
echo "Log file: $logfile"