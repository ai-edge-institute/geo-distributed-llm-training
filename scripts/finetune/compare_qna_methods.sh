#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
set -euo pipefail

# ---- Find repo root reliably ----
if command -v git >/dev/null 2>&1 && git rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git rev-parse --show-toplevel)"
else
  SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
  REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
fi

cd "$REPO_ROOT"
echo "Repo root: $PWD"

# ---- Configuration ----
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Auto-detect GPU configuration
if command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | wc -l)
  echo "Detected $NUM_GPUS GPU(s)"
else
  NUM_GPUS=1
fi

# FIXED: Force 2 workers for federated learning simulation, regardless of GPU count
NUM_WORKERS=2
echo "🔧 FORCED: Using 2 workers for federated simulation (sequential execution on 1 GPU)"
echo "⚠️  Note: Both workers will use GPU 0 but run sequentially to avoid conflicts"

NUM_EPOCHS=3   # Keep short for comparison
SYNC_SECONDS=60

# Mark packages
[[ -f client/__init__.py ]] || touch client/__init__.py
[[ -f client/utils/__init__.py ]] || touch client/utils/__init__.py

CONFIG_FILE="client/config/question_answering.yaml"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
BASE_RESULTS="results/live_federated_${TIMESTAMP}"
mkdir -p "$BASE_RESULTS"

# Processes of this run: pid files in $BASE_RESULTS/pids/ (scripts/finetune/_procs.sh); the clean-up stops only
# those, never other parameter servers or clients on the machine.
source scripts/finetune/_procs.sh
procs_init "$BASE_RESULTS"
trap 'procs_stop' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Live Progress Federated RAVAN vs LoRA Comparison ==="
echo "Workers: $NUM_WORKERS"
echo "Epochs: $NUM_EPOCHS"
echo "Sync interval: ${SYNC_SECONDS}s"
echo "Results dir: $BASE_RESULTS"
echo "🔴 LIVE PROGRESS MODE - You'll see training steps in real-time!"
echo ""

preflight_python () {
  echo "=== Preflight: Python env ==="
  python - <<'PY'
import os, sys, importlib.util
print("sys.executable:", sys.executable)
print("cwd:", os.getcwd())
print("sys.path[0:3]:", sys.path[:3])
print("client importable:", importlib.util.find_spec("client") is not None)

# Check for required packages
try:
    import torch
    print(f"✓ PyTorch available - version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"✓ CUDA available - {torch.cuda.device_count()} GPUs")
    else:
        print("! CUDA not available")
except ImportError:
    print("✗ PyTorch not available")

try:
    import transformers
    print(f"✓ Transformers available - version: {transformers.__version__}")
except ImportError:
    print("✗ Transformers not available")

try:
    from peft import LoraConfig
    print("✓ PEFT (LoRA) available")
except ImportError:
    print("✗ PEFT not available")

# Check for RAVAN integration
try:
    from client.utils.ravan_integration import create_ravan_config
    print("✓ RAVAN integration available")
except ImportError as e:
    print(f"✗ RAVAN integration not available: {e}")

# Check config file
config_path = "client/config/question_answering.yaml"
if os.path.exists(config_path):
    print(f"✓ Config file found: {config_path}")
else:
    print(f"✗ Config file missing: {config_path}")
PY
}

cleanup_processes() {
  echo "=== Cleaning up processes ==="
  procs_stop   # the processes this script started (TERM, then KILL after 10 s)
}

check_config_file() {
  if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "❌ Config file not found: $CONFIG_FILE"
    echo "Available config files:"
    find client/config -name "*.yaml" 2>/dev/null || echo "No config files found"
    exit 1
  fi
  echo "✓ Config file found: $CONFIG_FILE"
}

start_parameter_server() {
  local method="$1"
  local ps_logs_dir="$2"
  
  echo "=== Starting parameter server for $method ==="
  cleanup_processes
  
  if [[ ! -f "server/parameter_server.py" ]]; then
    echo "❌ Parameter server not found: server/parameter_server.py"
    exit 1
  fi
  
  echo "Starting parameter server with config:"
  echo "  Port: 4242"
  echo "  Workers: $NUM_WORKERS"
  echo "  Sync interval: ${SYNC_SECONDS}s"
  echo "  Log dir: $ps_logs_dir"
  
  procs_start "ps_${method}" python -m server.parameter_server --task_type finetune --adaptation "$method" \
    --rpc_master_port 4242 \
    --rpc_num_workers "$NUM_WORKERS" \
    --sync_seconds "$SYNC_SECONDS" \
    --log_folder "$ps_logs_dir" \
    >"$ps_logs_dir/ps.out" 2>"$ps_logs_dir/ps.err"
  PS_PID=$PROC_PID
  
  echo "Waiting for parameter server to initialize..."
  sleep 8
  
  if ! kill -0 "$PS_PID" 2>/dev/null; then
    echo "❌ Parameter server failed to start"
    echo "=== Parameter server stdout ==="
    cat "$ps_logs_dir/ps.out" 2>/dev/null || echo "No stdout"
    echo "=== Parameter server stderr ==="
    cat "$ps_logs_dir/ps.err" 2>/dev/null || echo "No stderr"
    exit 1
  fi
  
  echo "✓ Parameter server started successfully (PID: $PS_PID)"
  return 0
}

run_single_worker_with_live_output() {
  local method="$1"
  local worker_rank="$2"
  local out_dir="$3"
  local worker_log="$4"
  
  # FIXED: Always use GPU 0 for single GPU setup
  local gpu_id="0"
  
  echo "🚀 Starting worker $worker_rank on GPU $gpu_id with LIVE OUTPUT..."
  
  # Set environment for this worker; per-run config: adapter, epochs, checkpoint policy
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
  export CUDA_VISIBLE_DEVICES="$gpu_id"
  local run_config="$out_dir/config_${method}_worker_${worker_rank}.yaml"
  python scripts/finetune/make_config.py "$CONFIG_FILE" "$run_config" \
    adaptation="$method" num_epochs="$NUM_EPOCHS" always_save_checkpoint=true
  
  echo "════════════════════════════════════════════════════════════════════"
  echo "🔴 LIVE TRAINING OUTPUT - Worker $worker_rank ($method)"
  echo "════════════════════════════════════════════════════════════════════"
  
  # Run training with live output using tee (recorded in the pid file worker_<method>_<rank>)
  procs_start "worker_${method}_${worker_rank}" python -m client.main \
    --config "$run_config" \
    --runs_root "$out_dir/runs" \
    --run_name "${method}_worker_${worker_rank}" \
    --rpc_master_addr localhost \
    --rpc_master_port 4242 \
    --rpc_num_workers "$NUM_WORKERS" \
    --rpc_worker_rank "$worker_rank" \
    --use_low_precision \
    --save_on_sync \
    > >(tee "$worker_log") 2>&1
  local worker_pid=$PROC_PID exit_code=0
  wait "$worker_pid" || exit_code=$?
  
  echo ""
  echo "════════════════════════════════════════════════════════════════════"
  echo "🏁 Worker $worker_rank COMPLETED (exit code: $exit_code)"
  echo "════════════════════════════════════════════════════════════════════"
  
  if [[ $exit_code -eq 0 ]]; then
    echo "✅ Worker $worker_rank completed successfully!"
    
    # Show quick summary
    if grep -q "val loss" "$worker_log"; then
      echo "🎯 Final validation loss:"
      grep "val loss" "$worker_log" | tail -1
    fi
  else
    echo "❌ Worker $worker_rank failed!"
  fi
  
  return $exit_code
}

run_federated_training_with_live_progress() {
  local method="$1"
  local tag="$2"
  
  local ps_logs_dir="${BASE_RESULTS}/ps_logs_${tag}"
  local out_dir="${BASE_RESULTS}/${tag}"
  mkdir -p "$ps_logs_dir" "$out_dir"
  
  echo ""
  echo "╔══════════════════════════════════════════════════════════════════╗"
  echo "║                 STARTING $method TRAINING                        ║"
  echo "╚══════════════════════════════════════════════════════════════════╝"
  echo "Output directory: $out_dir"
  echo "PS logs directory: $ps_logs_dir"
  
  # Start parameter server
  start_parameter_server "$method" "$ps_logs_dir"
  
  echo "=== Starting $NUM_WORKERS workers for $method ==="
  
  local all_success=true
  declare -a WORKER_LOGS=()
  
  # FIXED: Always run sequentially for single GPU, regardless of NUM_WORKERS
  if [[ $NUM_GPUS -eq 1 ]]; then
    echo "🔧 Single GPU detected: Running $NUM_WORKERS workers SEQUENTIALLY"
    
    # Run workers sequentially to avoid GPU conflicts
    for worker_rank in $(seq 0 $((NUM_WORKERS - 1))); do
      local worker_log="$out_dir/worker_${worker_rank}.log"
      WORKER_LOGS[$worker_rank]="$worker_log"
      
      echo ""
      echo "--- Starting Worker $worker_rank SEQUENTIALLY ---"
      
      if run_single_worker_with_live_output "$method" "$worker_rank" "$out_dir" "$worker_log"; then
        echo "✓ Worker $worker_rank completed successfully"
      else
        echo "❌ Worker $worker_rank failed"
        all_success=false
      fi
      
      # Brief pause between workers
      if [[ $worker_rank -lt $((NUM_WORKERS - 1)) ]]; then
        echo "⏳ Brief pause before next worker..."
        sleep 3
      fi
    done
    
  else
    # Multiple GPUs: run in parallel (original logic)
    declare -a WORKER_PIDS=()
    
    for worker_rank in $(seq 0 $((NUM_WORKERS - 1))); do
      local worker_log="$out_dir/worker_${worker_rank}.log"
      WORKER_LOGS[$worker_rank]="$worker_log"
      
      echo "Starting worker $worker_rank in background..."
      run_single_worker_with_live_output "$method" "$worker_rank" "$out_dir" "$worker_log" &
      WORKER_PIDS[$worker_rank]=$!
      
      echo "✓ Worker $worker_rank started (PID: ${WORKER_PIDS[$worker_rank]})"
      sleep 5  # Stagger starts
    done
    
    # Wait for all workers
    echo "=== Waiting for workers to complete ==="
    for worker_rank in $(seq 0 $((NUM_WORKERS - 1))); do
      echo "Waiting for worker $worker_rank (PID: ${WORKER_PIDS[$worker_rank]})"
      
      if wait "${WORKER_PIDS[$worker_rank]}"; then
        echo "✓ Worker $worker_rank completed successfully"
      else
        echo "❌ Worker $worker_rank failed"
        all_success=false
      fi
    done
  fi
  
  # Combine worker logs
  echo "=== Combining worker logs ==="
  if ls "$out_dir"/worker_*.log >/dev/null 2>&1; then
    cat "$out_dir"/worker_*.log > "$out_dir/training.log"
    echo "✓ Combined logs written to $out_dir/training.log"
  else
    echo "⚠️  No worker logs found to combine"
    touch "$out_dir/training.log"
  fi
  
  # Shutdown parameter server
  echo "=== Shutting down parameter server ==="
  if kill -0 "$PS_PID" 2>/dev/null; then
    procs_stop "ps_${method}"
    echo "✓ Stopped the parameter server"
  else
    echo "⚠️  Parameter server already stopped"
  fi
  
  # Print summary
  echo ""
  echo "=== SUMMARY FOR $method ==="
  echo "Training success: $all_success"
  
  if [[ -f "$out_dir/training.log" ]] && grep -q "val loss" "$out_dir/training.log"; then
    echo "📊 Validation losses:"
    grep "val loss" "$out_dir/training.log" | tail -5
  else
    echo "⚠️  No validation losses found"
  fi
  
  return $([ "$all_success" = true ] && echo 0 || echo 1)
}

# Main execution
echo "=== Starting live progress federated training comparison ==="

preflight_python
check_config_file

echo "== Run 1/2: RAVAN Training =="
if run_federated_training_with_live_progress "ravan" "ravan"; then
  echo "✅ RAVAN training completed successfully"
  RAVAN_SUCCESS=true
else
  echo "❌ RAVAN training failed"
  RAVAN_SUCCESS=false
fi

echo ""
echo "⏳ Waiting 10 seconds between methods..."
cleanup_processes
sleep 10

echo ""
echo "== Run 2/2: LoRA Training =="
if run_federated_training_with_live_progress "lora" "lora"; then
  echo "✅ LoRA training completed successfully"
  LORA_SUCCESS=true
else
  echo "❌ LoRA training failed"
  LORA_SUCCESS=false
fi

echo ""
echo "== Both training runs complete =="

# Create comparison plot if both succeeded
if [[ "$RAVAN_SUCCESS" = true && "$LORA_SUCCESS" = true ]]; then
  echo "Analyzing results and creating comparison plot..."
  
  if [[ -f "scripts/finetune/tools/plot_compare_qna.py" ]]; then
    python scripts/finetune/tools/plot_compare_qna.py \
      --ravan "$BASE_RESULTS/ravan/training.log" \
      --lora "$BASE_RESULTS/lora/training.log" \
      --out "$BASE_RESULTS/live_federated_ravan_vs_lora.png"
    echo "✓ Comparison plot created"
  else
    echo "⚠️  Plot script not found: scripts/finetune/tools/plot_compare_qna.py"
  fi
else
  echo "⚠️  Skipping comparison plot due to failed runs"
fi

# Final results
echo ""
echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║                        FINAL RESULTS                            ║"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""
echo "🔵 RAVAN: $([ "$RAVAN_SUCCESS" = true ] && echo "✅ SUCCESS" || echo "❌ FAILED")"
echo "🟠 LoRA:  $([ "$LORA_SUCCESS" = true ] && echo "✅ SUCCESS" || echo "❌ FAILED")"
echo ""
echo "📁 Results directory: $BASE_RESULTS"

if [[ -f "$BASE_RESULTS/live_federated_ravan_vs_lora.png" ]]; then
  echo "📊 Comparison plot: $BASE_RESULTS/live_federated_ravan_vs_lora.png"
fi

echo ""
echo "📂 Check these files:"
echo "- RAVAN logs: $BASE_RESULTS/ravan/"
echo "- LoRA logs: $BASE_RESULTS/lora/"
echo "- Parameter server logs: $BASE_RESULTS/ps_logs_*/"

# Final comparison summary
if [[ "$RAVAN_SUCCESS" = true && "$LORA_SUCCESS" = true ]]; then
  echo ""
  echo "🏆 COMPARISON SUMMARY:"
  echo "════════════════════════════════════════════════════════════════════"
  
  echo ""
  echo "🔵 RAVAN Validation Losses:"
  if grep -q "val loss" "$BASE_RESULTS/ravan/training.log"; then
    grep "val loss" "$BASE_RESULTS/ravan/training.log" | sed 's/^/   /'
  else
    echo "   No validation losses found"
  fi
  
  echo ""
  echo "🟠 LoRA Validation Losses:"
  if grep -q "val loss" "$BASE_RESULTS/lora/training.log"; then
    grep "val loss" "$BASE_RESULTS/lora/training.log" | sed 's/^/   /'
  else
    echo "   No validation losses found"
  fi
  
  echo ""
  echo "📈 Training Steps:"
  echo "   RAVAN: $(grep -c "epoch.*step.*loss" "$BASE_RESULTS/ravan/training.log" 2>/dev/null || echo "0") steps"
  echo "   LoRA:  $(grep -c "epoch.*step.*loss" "$BASE_RESULTS/lora/training.log" 2>/dev/null || echo "0") steps"
  
  # Best validation loss comparison
  ravan_best=$(grep "val loss" "$BASE_RESULTS/ravan/training.log" 2>/dev/null | awk '{print $NF}' | sort -n | head -1 || echo "N/A")
  lora_best=$(grep "val loss" "$BASE_RESULTS/lora/training.log" 2>/dev/null | awk '{print $NF}' | sort -n | head -1 || echo "N/A")
  
  echo ""
  echo "🎯 Best Validation Loss:"
  echo "   RAVAN: $ravan_best"
  echo "   LoRA:  $lora_best"
  
  echo ""
  echo "📊 Federated Setup:"
  echo "   Each method used 2 workers running sequentially on GPU 0"
  echo "   Dataset was split between workers for proper federated simulation"
  echo "   Parameter server aggregated updates from both workers"
  
  exit 0
else
  echo ""
  echo "⚠️  Some methods failed, but logs are available for analysis"
  exit 1
fi