#!/bin/bash
# quick_test.sh - Fast LoRA vs RAVAN comparison for initial testing

# IMPORTANT: Update these paths for your setup
export CONFIG_FILE="client/config/quick_test_config.yaml"  # Use the quick config
export RPC_MASTER_ADDR="localhost"  # Change if needed
export RPC_MASTER_PORT=4242
export RPC_NUM_WORKERS=1
export RPC_WORKER_RANK=0

# Create results directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="results/quick_test_${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

echo "=========================================="
echo "Quick LoRA vs RAVAN Test (3 epochs)"
echo "=========================================="
echo "Results will be saved in: $RESULTS_DIR"
echo ""

# Function to run quick experiment
run_quick_experiment() {
    local method=$1
    local log_file="$RESULTS_DIR/${method}_quick_test.log"
    
    echo "Testing $method (3 epochs)..."
    echo "Log file: $log_file"
    
    export ADAPTATION_METHOD=$method
    
    # Run training with timeout to prevent hanging
    timeout 60m python client/train.py \
        --config $CONFIG_FILE \
        --rpc_master_addr $RPC_MASTER_ADDR \
        --rpc_master_port $RPC_MASTER_PORT \
        --rpc_num_workers $RPC_NUM_WORKERS \
        --rpc_worker_rank $RPC_WORKER_RANK \
        > $log_file 2>&1
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo "✓ $method test completed successfully"
        return 0
    elif [ $exit_code -eq 124 ]; then
        echo "⚠ $method test timed out (30 minutes)"
        return 1
    else
        echo "✗ $method test failed! Check $log_file for details"
        return 1
    fi
}

# Test LoRA first
echo "=================================================="
echo "TEST 1: LoRA (3 epochs)"
echo "=================================================="
if run_quick_experiment "lora"; then
    echo "LoRA test successful ✓"
else
    echo "LoRA test failed ✗"
    echo "Check logs in $RESULTS_DIR"
    exit 1
fi

echo ""
sleep 5  # Brief pause between tests

# Test RAVAN
echo "=================================================="
echo "TEST 2: RAVAN (3 epochs)"  
echo "=================================================="
if run_quick_experiment "ravan"; then
    echo "RAVAN test successful ✓"
else
    echo "RAVAN test failed ✗"
    echo "Check logs in $RESULTS_DIR"
    exit 1
fi

echo ""
echo "=================================================="
echo "QUICK TEST COMPLETE"
echo "=================================================="
echo "Results saved in: $RESULTS_DIR"

# Quick results summary
echo ""
echo "Quick Results Summary:"
echo "======================"

if [ -f "$RESULTS_DIR/lora_quick_test.log" ]; then
    echo "LoRA Test:"
    echo "  - Trainable parameters: $(grep -o "trainable params: [0-9,]*" $RESULTS_DIR/lora_quick_test.log | tail -1)"
    lora_val_loss=$(grep "val loss" $RESULTS_DIR/lora_quick_test.log | tail -1 | grep -o "[0-9]\+\.[0-9]\+")
    echo "  - Final validation loss: ${lora_val_loss:-"Not found"}"
fi

if [ -f "$RESULTS_DIR/ravan_quick_test.log" ]; then
    echo "RAVAN Test:" 
    echo "  - Trainable parameters: $(grep -o "Trainable parameters: [0-9,]*" $RESULTS_DIR/ravan_quick_test.log | tail -1)"
    ravan_val_loss=$(grep "val loss" $RESULTS_DIR/ravan_quick_test.log | tail -1 | grep -o "[0-9]\+\.[0-9]\+")
    echo "  - Final validation loss: ${ravan_val_loss:-"Not found"}"
fi

echo ""
echo "If both tests passed, you can run the full comparison with more epochs!"
echo "Use: ./run_comparison.sh (after updating the config)"#!/bin/bash
# quick_test.sh - Fast LoRA vs RAVAN comparison for initial testing

# IMPORTANT: Update these paths for your setup
export CONFIG_FILE="client/config/quick_test_config.yaml"  # Use the quick config
export RPC_MASTER_ADDR="localhost"  # Change if needed
export RPC_MASTER_PORT=4242
export RPC_NUM_WORKERS=1
export RPC_WORKER_RANK=0

# Create results directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="results/quick_test_${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

echo "=========================================="
echo "Quick LoRA vs RAVAN Test (3 epochs)"
echo "=========================================="
echo "Results will be saved in: $RESULTS_DIR"
echo ""

# Function to run quick experiment
run_quick_experiment() {
    local method=$1
    local log_file="$RESULTS_DIR/${method}_quick_test.log"
    
    echo "Testing $method (3 epochs)..."
    echo "Log file: $log_file"
    
    export ADAPTATION_METHOD=$method
    
    # Run training with timeout to prevent hanging
    timeout 60m python client/train.py \
        --config $CONFIG_FILE \
        --rpc_master_addr $RPC_MASTER_ADDR \
        --rpc_master_port $RPC_MASTER_PORT \
        --rpc_num_workers $RPC_NUM_WORKERS \
        --rpc_worker_rank $RPC_WORKER_RANK \
        > $log_file 2>&1
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo "✓ $method test completed successfully"
        return 0
    elif [ $exit_code -eq 124 ]; then
        echo "⚠ $method test timed out (30 minutes)"
        return 1
    else
        echo "✗ $method test failed! Check $log_file for details"
        return 1
    fi
}

# Test LoRA first
echo "=================================================="
echo "TEST 1: LoRA (3 epochs)"
echo "=================================================="
if run_quick_experiment "lora"; then
    echo "LoRA test successful ✓"
else
    echo "LoRA test failed ✗"
    echo "Check logs in $RESULTS_DIR"
    exit 1
fi

echo ""
sleep 5  # Brief pause between tests

# Test RAVAN
echo "=================================================="
echo "TEST 2: RAVAN (3 epochs)"  
echo "=================================================="
if run_quick_experiment "ravan"; then
    echo "RAVAN test successful ✓"
else
    echo "RAVAN test failed ✗"
    echo "Check logs in $RESULTS_DIR"
    exit 1
fi

echo ""
echo "=================================================="
echo "QUICK TEST COMPLETE"
echo "=================================================="
echo "Results saved in: $RESULTS_DIR"

# Quick results summary
echo ""
echo "Quick Results Summary:"
echo "======================"

if [ -f "$RESULTS_DIR/lora_quick_test.log" ]; then
    echo "LoRA Test:"
    echo "  - Trainable parameters: $(grep -o "trainable params: [0-9,]*" $RESULTS_DIR/lora_quick_test.log | tail -1)"
    lora_val_loss=$(grep "val loss" $RESULTS_DIR/lora_quick_test.log | tail -1 | grep -o "[0-9]\+\.[0-9]\+")
    echo "  - Final validation loss: ${lora_val_loss:-"Not found"}"
fi

if [ -f "$RESULTS_DIR/ravan_quick_test.log" ]; then
    echo "RAVAN Test:" 
    echo "  - Trainable parameters: $(grep -o "Trainable parameters: [0-9,]*" $RESULTS_DIR/ravan_quick_test.log | tail -1)"
    ravan_val_loss=$(grep "val loss" $RESULTS_DIR/ravan_quick_test.log | tail -1 | grep -o "[0-9]\+\.[0-9]\+")
    echo "  - Final validation loss: ${ravan_val_loss:-"Not found"}"
fi

echo ""
echo "If both tests passed, you can run the full comparison with more epochs!"
echo "Use: ./run_comparison.sh (after updating the config)"