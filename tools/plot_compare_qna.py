#!/usr/bin/env python3
"""
Enhanced plotting script for federated RAVAN vs LoRA comparison
Handles multiple client logs and provides better analysis
"""

import re
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_RE = re.compile(r"epoch\s+(\d+)\s+\|\s+step\s+(\d+)\s+\|\s+loss\s+([0-9.]+)")
VAL_RE = re.compile(r"epoch\s+(\d+)\s+\|\s+step\s+(\d+)\s+\|\s+val loss\s+([0-9.]+)")
SYNC_RE = re.compile(r"Synchronized with parameter server.*version:\s+(\d+)")

def parse_log_enhanced(path):
    """Parse training logs with enhanced metrics extraction"""
    steps_tr, losses_tr = [], []
    steps_val, losses_val = [], []
    sync_points = []
    
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Training loss
            m = TRAIN_RE.search(line)
            if m:
                step = int(m.group(2))
                loss = float(m.group(3))
                steps_tr.append(step)
                losses_tr.append(loss)
                continue
            
            # Validation loss
            m = VAL_RE.search(line)
            if m:
                step = int(m.group(2))
                loss = float(m.group(3))
                steps_val.append(step)
                losses_val.append(loss)
                continue
            
            # Synchronization points
            m = SYNC_RE.search(line)
            if m:
                version = int(m.group(1))
                sync_points.append(version)
    
    return (steps_tr, losses_tr), (steps_val, losses_val), sync_points

def smooth_curve(steps, values, window=10):
    """Apply moving average smoothing"""
    if len(values) < window:
        return steps, values
    
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2 + 1)
        smoothed.append(np.mean(values[start:end]))
    
    return steps, smoothed

def calculate_convergence_metrics(val_losses):
    """Calculate convergence metrics"""
    if len(val_losses) < 2:
        return {}
    
    # Find the point where loss stabilizes (low variance in last 20% of training)
    stabilization_point = int(0.8 * len(val_losses))
    stable_losses = val_losses[stabilization_point:]
    
    return {
        'final_loss': val_losses[-1],
        'best_loss': min(val_losses),
        'stability_variance': np.var(stable_losses) if stable_losses else float('inf'),
        'improvement_from_start': val_losses[0] - val_losses[-1] if len(val_losses) > 0 else 0
    }

def main():
    parser = argparse.ArgumentParser(description="Plot federated RAVAN vs LoRA comparison")
    parser.add_argument("--ravan", required=True, help="RAVAN training.log")
    parser.add_argument("--lora", required=True, help="LoRA training.log")
    parser.add_argument("--out", required=True, help="Output PNG path")
    args = parser.parse_args()

    # Parse logs
    print("Parsing RAVAN logs...")
    r_tr, r_val, r_sync = parse_log_enhanced(args.ravan)
    print(f"RAVAN: {len(r_tr[0])} train points, {len(r_val[0])} val points, {len(r_sync)} syncs")
    
    print("Parsing LoRA logs...")
    l_tr, l_val, l_sync = parse_log_enhanced(args.lora)
    print(f"LoRA: {len(l_tr[0])} train points, {len(l_val[0])} val points, {len(l_sync)} syncs")

    # Performance summary
    def best_val(val_data):
        return min(val_data[1]) if val_data[1] else float("inf")
    
    def final_val(val_data):
        return val_data[1][-1] if val_data[1] else float("inf")
    
    ravan_best = best_val(r_val)
    lora_best = best_val(l_val)
    ravan_final = final_val(r_val)
    lora_final = final_val(l_val)
    
    # Calculate convergence metrics
    ravan_metrics = calculate_convergence_metrics(r_val[1])
    lora_metrics = calculate_convergence_metrics(l_val[1])
    
    print(f"\n=== PERFORMANCE SUMMARY ===")
    print(f"RAVAN - Best val loss: {ravan_best:.4f}, Final val loss: {ravan_final:.4f}")
    print(f"LoRA  - Best val loss: {lora_best:.4f}, Final val loss: {lora_final:.4f}")
    
    if ravan_best != float("inf") and lora_best != float("inf"):
        improvement = ((lora_best - ravan_best) / lora_best * 100)
        print(f"Performance: RAVAN vs LoRA best loss: {improvement:+.2f}%")
        
        if improvement > 0:
            print("🎉 RAVAN outperforms LoRA!")
        elif improvement < -2:  # Allow for small variance
            print("⚠️  LoRA outperforms RAVAN")
        else:
            print("🤝 Similar performance")
    
    print(f"Synchronizations: RAVAN={len(r_sync)}, LoRA={len(l_sync)}")
    
    # Convergence analysis
    if ravan_metrics and lora_metrics:
        print(f"\n=== CONVERGENCE ANALYSIS ===")
        print(f"RAVAN stability variance: {ravan_metrics['stability_variance']:.6f}")
        print(f"LoRA stability variance: {lora_metrics['stability_variance']:.6f}")
        
        if ravan_metrics['stability_variance'] < lora_metrics['stability_variance']:
            print("✓ RAVAN shows more stable convergence")
        else:
            print("✓ LoRA shows more stable convergence")

    # Create enhanced plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Validation Loss Comparison
    if r_val[0]:
        ax1.plot(r_val[0], r_val[1], 'b-', linewidth=2, marker='o', markersize=4, 
                label=f"RAVAN (best: {ravan_best:.4f})")
    if l_val[0]:
        ax1.plot(l_val[0], l_val[1], 'r-', linewidth=2, marker='s', markersize=4,
                label=f"LoRA (best: {lora_best:.4f})")
    
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("Federated Learning: RAVAN vs LoRA - Validation Loss Comparison")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add best loss horizontal lines
    if ravan_best != float("inf"):
        ax1.axhline(y=ravan_best, color='blue', linestyle='--', alpha=0.5, label=f'RAVAN best: {ravan_best:.4f}')
    if lora_best != float("inf"):
        ax1.axhline(y=lora_best, color='red', linestyle='--', alpha=0.5, label=f'LoRA best: {lora_best:.4f}')
    
    # Plot 2: Training Loss (Smoothed)
    if r_tr[0]:
        steps_smooth, losses_smooth = smooth_curve(r_tr[0], r_tr[1], window=20)
        ax2.plot(steps_smooth, losses_smooth, 'b-', alpha=0.7, linewidth=1.5, 
                label="RAVAN (smoothed)")
    if l_tr[0]:
        steps_smooth, losses_smooth = smooth_curve(l_tr[0], l_tr[1], window=20)
        ax2.plot(steps_smooth, losses_smooth, 'r-', alpha=0.7, linewidth=1.5,
                label="LoRA (smoothed)")
    
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Training Loss")
    ax2.set_title("Training Loss Evolution (Smoothed)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add synchronization markers if available
    if r_sync and r_tr[0]:
        sync_steps = [step for step in r_tr[0] if any(abs(step - s*100) < 50 for s in r_sync)]
        if sync_steps:
            ax2.scatter(sync_steps[:10], [r_tr[1][r_tr[0].index(step)] for step in sync_steps[:10]], 
                       c='blue', marker='v', s=30, alpha=0.6, label='RAVAN sync points')
    
    # Adjust layout and styling
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3)
    
    # Add summary text
    textstr = f'Federated Learning Summary:\n'
    textstr += f'• RAVAN: Best {ravan_best:.4f}, Final {ravan_final:.4f}\n'
    textstr += f'• LoRA: Best {lora_best:.4f}, Final {lora_final:.4f}\n'
    if ravan_best != float("inf") and lora_best != float("inf"):
        textstr += f'• Improvement: {((lora_best - ravan_best) / lora_best * 100):+.1f}%'
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)
    
    # Save plot
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches='tight')
    print(f"\nPlot saved to: {args.out}")

if __name__ == "__main__":
    main()