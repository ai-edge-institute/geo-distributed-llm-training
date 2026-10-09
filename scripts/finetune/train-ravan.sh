#!/usr/bin/env bash
set -euo pipefail

# Fixed RAVAN Training Script with proper error handling and validation

cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# Disable telemetry to prevent hang
export OTEL_SDK_DISABLED=true
export OTEL_EXPORTER_OTLP_ENDPOINT=""

# Configuration
RPC_MASTER_ADDR="localhost"
RPC_MASTER_PORT=4242
RPC_NUM_WORKERS=1
RPC_WORKER_RANK=0
CONFIG_FILE="client/config/finetune_shakespeare_char.yaml"   # adaptation: ravan

# Training parameters
epochs=3
timeout_sec=1800
sync_interval=20

# Create directories
timestamp=$(date +%Y%m%d_%H%M%S)
results_dir="results/ravan_3epoch_${timestamp}"
ps_logs_dir="ps_logs_ravan_${timestamp}"
mkdir -p "$results_dir" "$ps_logs_dir"

# Function to check if parameter server is running
check_ps() {
    if lsof -Pi :$RPC_MASTER_PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0
    else
        return 1
    fi
}

# Function to start parameter server
start_ps() {
    echo "Starting parameter server..."
    
    # Kill any existing parameter server
    pkill -f "server.parameter_server" 2>/dev/null || true
    sleep 2
    
    # Start the RAVAN-compatible parameter server
    python -m server.parameter_server --task_type finetune --adaptation ravan \
        --rpc_master_port "$RPC_MASTER_PORT" \
        --rpc_num_workers "$RPC_NUM_WORKERS" \
        --sync_interval "$sync_interval" \
        --log_folder "$ps_logs_dir" \
        >"$ps_logs_dir/ps.out" 2>&1 &
    
    PS_PID=$!
    echo "Parameter server started with PID=$PS_PID"
    
    # Wait for server to be ready
    max_wait=30
    waited=0
    while ! check_ps && [ $waited -lt $max_wait ]; do
        sleep 1
        waited=$((waited + 1))
        echo -n "."
    done
    echo ""
    
    if check_ps; then
        echo "✓ Parameter server is ready"
    else
        echo "✗ Parameter server failed to start"
        cat "$ps_logs_dir/ps.out"
        exit 1
    fi
}

# Function to stop parameter server
stop_ps() {
    echo "Stopping parameter server..."
    if [ -n "${PS_PID:-}" ]; then
        kill "$PS_PID" 2>/dev/null || true
        wait "$PS_PID" 2>/dev/null || true
    fi
    pkill -f "server.parameter_server" 2>/dev/null || true
}

# Cleanup on exit
trap stop_ps EXIT

# Validation checks
echo "=== RAVAN Training Configuration ==="
echo "Adaptation Method: ravan ($CONFIG_FILE)"
echo "Config File: $CONFIG_FILE"
echo "Workers: $RPC_NUM_WORKERS"
echo "Sync Interval: ${sync_interval}s"
echo "Results Directory: $results_dir"
echo "===================================="

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

# Check Python dependencies
echo "Checking Python dependencies..."
python -c "import torch; import grpc; print(f'PyTorch: {torch.__version__}')" || {
    echo "Error: Required Python packages not installed"
    exit 1
}

# Start parameter server
start_ps

# Run training with timeout and capture output
logfile="$results_dir/ravan_training.log"
echo "Starting RAVAN training..."
echo "Log file: $logfile"

# Run training with proper error handling
if timeout "$timeout_sec" python -u -m client.main \
    --config "$CONFIG_FILE" \
    --runs_root "$results_dir/runs" \
  --runs_root "$results_dir/runs" \
    --rpc_master_addr "$RPC_MASTER_ADDR" \
    --rpc_master_port "$RPC_MASTER_PORT" \
    --rpc_num_workers "$RPC_NUM_WORKERS" \
    --rpc_worker_rank "$RPC_WORKER_RANK" 2>&1 | tee "$logfile"; then
    
    echo "✓ Training completed successfully!"
    
    # Parse and display key metrics
    echo ""
    echo "=== Training Summary ==="
    
    # Extract final loss
    final_loss=$(grep "loss" "$logfile" | tail -n 1 | grep -oE "loss [0-9.]+" | awk '{print $2}')
    if [ -n "$final_loss" ]; then
        echo "Final Loss: $final_loss"
    fi
    
    # Extract validation loss if available
    val_loss=$(grep "val loss" "$logfile" | tail -n 1 | grep -oE "val loss [0-9.]+" | awk '{print $3}')
    if [ -n "$val_loss" ]; then
        echo "Final Validation Loss: $val_loss"
    fi
    
    # Count RAVAN parameters
    ravan_params=$(grep "Trainable RAVAN parameters" "$logfile" | tail -n 1)
    if [ -n "$ravan_params" ]; then
        echo "$ravan_params"
    fi
    
    echo "========================"
else
    exit_code=$?
    if [ $exit_code -eq 124 ]; then
        echo "✗ Training timed out after ${timeout_sec} seconds"
    else
        echo "✗ Training failed with exit code: $exit_code"
    fi
    
    # Show last few lines of log for debugging
    echo ""
    echo "Last 20 lines of log:"
    tail -n 20 "$logfile"
    exit $exit_code
fi

# Copy parameter server logs
cp "$ps_logs_dir"/*.log "$results_dir/" 2>/dev/null || true

echo ""
echo "All logs saved to: $results_dir"