#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
set -euo pipefail

# Live progress training script - shows real-time training progress

# Find repo root
if command -v git >/dev/null 2>&1 && git rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git rev-parse --show-toplevel)"
else
  SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
  REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
fi

cd "$REPO_ROOT"
echo "Repo root: $PWD"

# Configuration for single GPU
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

NUM_WORKERS=1  # Single worker for single GPU
NUM_EPOCHS=3
SYNC_SECONDS=60

CONFIG_FILE="client/config/question_answering.yaml"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
BASE_RESULTS="results/live_progress_compare_${TIMESTAMP}"
mkdir -p "$BASE_RESULTS"

# Processes of this run: pid files in $BASE_RESULTS/pids/ (scripts/finetune/_procs.sh); the clean-up stops only
# those, never other parameter servers or clients on the machine.
source scripts/finetune/_procs.sh
procs_init "$BASE_RESULTS"
trap 'procs_stop' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Live Progress RAVAN vs LoRA Comparison ==="
echo "Workers: $NUM_WORKERS (single GPU mode)"
echo "Epochs: $NUM_EPOCHS"
echo "Results dir: $BASE_RESULTS"
echo "You'll see live training progress with step numbers and losses!"
echo ""

cleanup_processes() {
  echo "Cleaning up processes..."
  procs_stop
}

# Function to tail log file and show progress
show_live_progress() {
  local log_file="$1"
  local method="$2"
  
  echo "📊 Showing live training progress for $method..."
  echo "    (Press Ctrl+C to stop viewing, training will continue)"
  echo ""
  
  # Start tailing the log file in background
  tail -f "$log_file" 2>/dev/null &
  local tail_pid=$!
  
  # Function to kill tail when training is done
  wait_for_training() {
    while kill -0 "$TRAINING_PID" 2>/dev/null; do
      sleep 1
    done
    kill "$tail_pid" 2>/dev/null || true
  }
  
  wait_for_training &
  
  # Allow user to stop viewing progress but keep training running
  (
    while kill -0 "$TRAINING_PID" 2>/dev/null; do
      sleep 1
    done
  ) || {
    kill "$tail_pid" 2>/dev/null || true
  }
}

run_single_gpu_training_with_progress() {
  local method="$1"
  local tag="$2"
  
  local ps_logs_dir="${BASE_RESULTS}/ps_logs_${tag}"
  local out_dir="${BASE_RESULTS}/${tag}"
  mkdir -p "$ps_logs_dir" "$out_dir"
  
  echo "=== Running $method training with live progress ==="
  
  # Quick GPU check before training
  echo "🔍 Pre-training GPU check:"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits | head -1 | while read -r gpu_info; do
    echo "   GPU $gpu_info"
  done
  
  # Start parameter server
  cleanup_processes
  echo "Starting parameter server..."
  procs_start "ps_${tag}" python -m server.parameter_server --task_type finetune --adaptation "$method" \
    --rpc_master_port 4642 \
    --rpc_num_workers "$NUM_WORKERS" \
    --sync_seconds "$SYNC_SECONDS" \
    --log_folder "$ps_logs_dir" \
    >"$ps_logs_dir/ps.out" 2>"$ps_logs_dir/ps.err"
  PS_PID=$PROC_PID
  
  sleep 5
  
  if ! kill -0 "$PS_PID" 2>/dev/null; then
    echo "❌ Parameter server failed"
    cat "$ps_logs_dir/ps.err"
    return 1
  fi
  
  echo "✅ Parameter server started (PID: $PS_PID)"
  echo ""
  
  # Start single worker with live output
  local worker_log="$out_dir/worker_0.log"
  
  echo "🚀 Starting $method training worker..."
  echo "📝 Training log: $worker_log"
  echo ""
  
  # Per-run config: adapter, epochs, checkpoint policy (scripts/finetune/make_config.py)
  local run_config="$out_dir/config.yaml"
  python scripts/finetune/make_config.py "$CONFIG_FILE" "$run_config" \
    adaptation="$method" num_epochs="$NUM_EPOCHS" always_save_checkpoint=true

  # Start training in background and capture PID (recorded in the pid file client_<tag>)
  procs_start "client_${tag}" env PYTHONPATH="$PWD:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="0" \
  python -m client.main \
    --config "$run_config" \
    --runs_root "$out_dir/runs" \
    --run_name "${tag}_worker_0" \
    --rpc_master_addr localhost \
    --rpc_master_port 4642 \
    --rpc_num_workers "$NUM_WORKERS" \
    --rpc_worker_rank 0 \
    --use_low_precision \
    --save_on_sync \
    > >(tee "$worker_log") 2>&1
  
  TRAINING_PID=$PROC_PID
  
  echo "✅ Training started (PID: $TRAINING_PID)"
  echo "════════════════════════════════════════════════════════════════════"
  echo "🔴 LIVE TRAINING OUTPUT ($method)"
  echo "════════════════════════════════════════════════════════════════════"
  
  # Wait for training to complete and show live output
  wait "$TRAINING_PID"
  local exit_code=$?
  
  echo ""
  echo "════════════════════════════════════════════════════════════════════"
  echo "🏁 TRAINING COMPLETED ($method)"
  echo "════════════════════════════════════════════════════════════════════"
  
  # Post-training GPU check
  echo "📊 Post-training GPU status:"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits | head -1 | while read -r gpu_info; do
    echo "   GPU $gpu_info"
  done
  
  # Cleanup parameter server (and the client, should it still run)
  echo "Shutting down parameter server..."
  procs_stop "ps_${tag}" "client_${tag}"
  
  if [[ $exit_code -eq 0 ]]; then
    echo "✅ $method training completed successfully!"
    cp "$worker_log" "$out_dir/training.log"
    
    # Show summary
    echo ""
    echo "📊 Training Summary for $method:"
    echo "────────────────────────────────"
    
    # Show training progress (step-by-step losses)
    if grep -q "epoch.*step.*loss" "$worker_log"; then
      echo "📈 Training progress (sample):"
      grep "epoch.*step.*loss" "$worker_log" | head -5
      echo "   ..."
      grep "epoch.*step.*loss" "$worker_log" | tail -5
    fi
    
    # Show epoch metrics (new format)
    if grep -q "EPOCH.*Train:.*Val:.*Test Acc:" "$worker_log"; then
      echo ""
      echo "🎯 Epoch Metrics:"
      grep "EPOCH.*Train:.*Val:.*Test Acc:" "$worker_log"
    fi
    
    return 0
  else
    echo "❌ $method training failed (exit code: $exit_code)"
    echo ""
    echo "🔍 Error details (last 15 lines):"
    tail -15 "$worker_log"
    return 1
  fi
}

# Function to run training with method selection
run_method_with_confirmation() {
  local method="$1"
  
  echo ""
  echo "╔══════════════════════════════════════════════════════════════════╗"
  echo "║                    STARTING $method TRAINING                     ║"
  echo "╚══════════════════════════════════════════════════════════════════╝"
  echo ""
  echo "This will run $NUM_EPOCHS epochs with live progress display."
  echo "You'll see step numbers, losses, and validation results in real-time."
  echo ""
  read -p "Press Enter to start $method training, or Ctrl+C to cancel..."
  echo ""
  
  if run_single_gpu_training_with_progress "$method" "$method"; then
    echo ""
    echo "🎉 $method training completed successfully!"
    return 0
  else
    echo ""
    echo "💥 $method training failed!"
    return 1
  fi
}

# Main execution
echo ""
echo "This script will run both RAVAN and LoRA training with live progress."
echo "You'll see step-by-step training output including:"
echo "  • Epoch and step numbers"
echo "  • Training losses in real-time"
echo "  • Validation losses"
echo "  • Test accuracy metrics"
echo "  • Parameter synchronization messages"
echo ""

# Run RAVAN training
echo "== Run 1/2: RAVAN Training =="
if run_method_with_confirmation "ravan"; then
  RAVAN_SUCCESS=true
else
  RAVAN_SUCCESS=false
fi

echo ""
echo "⏳ Waiting 5 seconds between methods..."
sleep 5

# Run LoRA training
echo ""
echo "== Run 2/2: LoRA Training =="
if run_method_with_confirmation "lora"; then
  LORA_SUCCESS=true
else
  LORA_SUCCESS=false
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

if [[ "$RAVAN_SUCCESS" = true && "$LORA_SUCCESS" = true ]]; then
  echo ""
  echo "🏆 COMPARISON RESULTS:"
  echo "════════════════════════════════════════════════════════════════════"
  
  echo ""
  echo "🔵 RAVAN Epoch Metrics:"
  if grep -q "EPOCH.*Train:.*Val:.*Test Acc:" "$BASE_RESULTS/ravan/training.log"; then
    grep "EPOCH.*Train:.*Val:.*Test Acc:" "$BASE_RESULTS/ravan/training.log" | sed 's/^/   /'
  else
    echo "   No epoch metrics found"
  fi
  
  echo ""
  echo "🟠 LoRA Epoch Metrics:"
  if grep -q "EPOCH.*Train:.*Val:.*Test Acc:" "$BASE_RESULTS/lora/training.log"; then
    grep "EPOCH.*Train:.*Val:.*Test Acc:" "$BASE_RESULTS/lora/training.log" | sed 's/^/   /'
  else
    echo "   No epoch metrics found"
  fi
  
  echo ""
  echo "📈 Training Step Comparison:"
  echo "   RAVAN total steps: $(grep -c "epoch.*step.*loss" "$BASE_RESULTS/ravan/training.log" 2>/dev/null || echo "0")"
  echo "   LoRA total steps:  $(grep -c "epoch.*step.*loss" "$BASE_RESULTS/lora/training.log" 2>/dev/null || echo "0")"
  
  echo ""
  echo "🎯 Best Validation Loss Comparison:"
  ravan_best=$(grep "EPOCH.*Val:" "$BASE_RESULTS/ravan/training.log" 2>/dev/null | sed 's/.*Val: \([0-9.]*\).*/\1/' | sort -n | head -1 || echo "N/A")
  lora_best=$(grep "EPOCH.*Val:" "$BASE_RESULTS/lora/training.log" 2>/dev/null | sed 's/.*Val: \([0-9.]*\).*/\1/' | sort -n | head -1 || echo "N/A")
  echo "   RAVAN best: $ravan_best"
  echo "   LoRA best:  $lora_best"
  
  echo ""
  echo "🎯 Final Test Accuracy Comparison:"
  ravan_acc=$(grep "EPOCH.*Test Acc:" "$BASE_RESULTS/ravan/training.log" 2>/dev/null | sed 's/.*Test Acc: \([0-9.]*\).*/\1/' | tail -1 || echo "N/A")
  lora_acc=$(grep "EPOCH.*Test Acc:" "$BASE_RESULTS/lora/training.log" 2>/dev/null | sed 's/.*Test Acc: \([0-9.]*\).*/\1/' | tail -1 || echo "N/A")
  echo "   RAVAN final accuracy: $ravan_acc"
  echo "   LoRA final accuracy:  $lora_acc"

  echo ""
  echo "📊 Parameter Count Comparison:"
  ravan_params=$(grep "EPOCH.*Params:" "$BASE_RESULTS/ravan/training.log" 2>/dev/null | sed 's/.*Params: \([0-9,]*\).*/\1/' | tail -1 || echo "N/A")
  lora_params=$(grep "EPOCH.*Params:" "$BASE_RESULTS/lora/training.log" 2>/dev/null | sed 's/.*Params: \([0-9,]*\).*/\1/' | tail -1 || echo "N/A")
  echo "   RAVAN trainable params: $ravan_params"
  echo "   LoRA trainable params:  $lora_params"

  echo ""
  echo "✅ Both methods completed successfully!"
  echo "📊 Complete logs available in: $BASE_RESULTS"
  exit 0
else
  echo ""
  echo "⚠️  One or both methods failed, but logs are available for analysis:"
  echo "   - RAVAN logs: $BASE_RESULTS/ravan/"
  echo "   - LoRA logs: $BASE_RESULTS/lora/"
  exit 1
fi