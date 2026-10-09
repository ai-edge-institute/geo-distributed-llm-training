cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
cat > run_comparison.sh << 'EOF'
#!/bin/bash
# run_comparison.sh - Script to run both LoRA and RAVAN experiments

# Set common parameters - UPDATE THESE FOR YOUR SETUP
export CONFIG_FILE="client/config/your_config.yaml"  # Update this path
export RPC_MASTER_ADDR="your_master_address"        # Update this
export RPC_MASTER_PORT=4242
export RPC_NUM_WORKERS=1
export RPC_WORKER_RANK=0

# Create results directory
mkdir -p results/comparison_$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="results/comparison_$(date +%Y%m%d_%H%M%S)"

echo "Starting LoRA vs RAVAN comparison experiment"
echo "Results will be saved in: $RESULTS_DIR"

# Function to run experiment
run_experiment() {
    local method=$1
    local log_file="$RESULTS_DIR/${method}_experiment.log"
    
    echo "Running $method experiment..."
    echo "Log file: $log_file"
    
    python scripts/finetune/make_config.py $CONFIG_FILE $RESULTS_DIR/${method}_config.yaml adaptation=$method
    
    python -m client.main \
        --config $RESULTS_DIR/${method}_config.yaml \
        --runs_root $RESULTS_DIR/runs \
        --rpc_master_addr $RPC_MASTER_ADDR \
        --rpc_master_port $RPC_MASTER_PORT \
        --rpc_num_workers $RPC_NUM_WORKERS \
        --rpc_worker_rank $RPC_WORKER_RANK \
        > $log_file 2>&1
    
    if [ $? -eq 0 ]; then
        echo "$method experiment completed successfully"
    else
        echo "$method experiment failed! Check $log_file for details"
        return 1
    fi
}

# Run LoRA experiment
echo "=================================================="
echo "EXPERIMENT 1: Vanilla LoRA"
echo "=================================================="
run_experiment "lora"

echo ""
echo "=================================================="
echo "EXPERIMENT 2: RAVAN"  
echo "=================================================="
run_experiment "ravan"

echo ""
echo "=================================================="
echo "COMPARISON COMPLETE"
echo "=================================================="
echo "Results saved in: $RESULTS_DIR"

# Extract key metrics for quick comparison
echo ""
echo "Quick Results Summary:"
echo "======================"

if [ -f "$RESULTS_DIR/lora_experiment.log" ]; then
    echo "LoRA Results:"
    echo "  - Trainable parameters: $(grep -o "trainable params: [0-9,]*" $RESULTS_DIR/lora_experiment.log | tail -1)"
    echo "  - Final validation loss: $(grep "val loss" $RESULTS_DIR/lora_experiment.log | tail -1 | grep -o "val loss [0-9.]*")"
fi

if [ -f "$RESULTS_DIR/ravan_experiment.log" ]; then
    echo "RAVAN Results:" 
    echo "  - Trainable parameters: $(grep -o "Trainable parameters: [0-9,]*" $RESULTS_DIR/ravan_experiment.log | tail -1)"
    echo "  - Final validation loss: $(grep "val loss" $RESULTS_DIR/ravan_experiment.log | tail -1 | grep -o "val loss [0-9.]*")"
fi
EOF

chmod +x run_comparison.sh