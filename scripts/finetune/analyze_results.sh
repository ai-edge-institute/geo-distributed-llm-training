cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
cat > analyze_results.py << 'EOF'
#!/usr/bin/env python3
"""
analyze_results.py - Analyze and compare LoRA vs RAVAN experimental results
"""

import re
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def extract_metrics_from_log(log_file):
    """Extract key metrics from training log file."""
    metrics = {
        'method': None,
        'total_params': None,
        'trainable_params': None,
        'validation_losses': [],
        'training_losses': [],
        'final_val_loss': None,
        'convergence_epoch': None,
        'training_time': None
    }
    
    if not os.path.exists(log_file):
        print(f"Warning: Log file {log_file} not found")
        return metrics
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # Determine method
    if 'RAVAN' in content or 'ravan' in log_file:
        metrics['method'] = 'RAVAN'
    elif 'LoRA' in content or 'lora' in log_file:
        metrics['method'] = 'LoRA'
    
    # Extract parameter counts
    # For LoRA
    lora_trainable = re.search(r'trainable params: ([\d,]+)', content)
    if lora_trainable:
        metrics['trainable_params'] = int(lora_trainable.group(1).replace(',', ''))
    
    # For RAVAN  
    ravan_trainable = re.search(r'Trainable parameters: ([\d,]+)', content)
    if ravan_trainable:
        metrics['trainable_params'] = int(ravan_trainable.group(1).replace(',', ''))
    
    total_params = re.search(r'Total parameters: ([\d,]+)', content)
    if total_params:
        metrics['total_params'] = int(total_params.group(1).replace(',', ''))
    
    # Extract validation losses
    val_losses = re.findall(r'val loss ([\d.]+)', content)
    metrics['validation_losses'] = [float(loss) for loss in val_losses]
    if val_losses:
        metrics['final_val_loss'] = float(val_losses[-1])
    
    # Extract training losses
    train_losses = re.findall(r'loss ([\d.]+)', content)
    metrics['training_losses'] = [float(loss) for loss in train_losses]
    
    # Extract training time (approximate)
    time_entries = re.findall(r'time ([\d.]+)ms', content)
    if time_entries:
        avg_step_time = sum(float(t) for t in time_entries) / len(time_entries)
        total_steps = len(time_entries)
        metrics['training_time'] = (avg_step_time * total_steps) / 1000  # Convert to seconds
    
    return metrics

def generate_report(lora_metrics, ravan_metrics, output_dir):
    """Generate detailed comparison report."""
    
    report_path = f'{output_dir}/comparison_report.md'
    
    with open(report_path, 'w') as f:
        f.write("# LoRA vs RAVAN Comparison Report\n\n")
        f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Experimental Setup\n\n")
        f.write("- **Rank**: 8\n")
        f.write("- **Alpha**: 32\n") 
        f.write("- **Dropout**: 0.1\n")
        f.write("- **Target Modules**: attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj\n")
        f.write("- **RAVAN Heads**: 4 (RAVAN only)\n\n")
        
        f.write("## Results Summary\n\n")
        f.write("| Metric | LoRA | RAVAN | Difference |\n")
        f.write("|--------|------|-------|------------|\n")
        
        # Trainable parameters
        lora_params = lora_metrics.get('trainable_params', 'N/A')
        ravan_params = ravan_metrics.get('trainable_params', 'N/A')
        if isinstance(lora_params, int) and isinstance(ravan_params, int):
            diff_params = ravan_params - lora_params
            f.write(f"| Trainable Params | {lora_params:,} | {ravan_params:,} | {diff_params:+,} |\n")
        else:
            f.write(f"| Trainable Params | {lora_params} | {ravan_params} | N/A |\n")
        
        # Final validation loss
        lora_val = lora_metrics.get('final_val_loss', 'N/A')
        ravan_val = ravan_metrics.get('final_val_loss', 'N/A')
        if isinstance(lora_val, float) and isinstance(ravan_val, float):
            diff_val = ravan_val - lora_val
            f.write(f"| Final Val Loss | {lora_val:.4f} | {ravan_val:.4f} | {diff_val:+.4f} |\n")
        else:
            f.write(f"| Final Val Loss | {lora_val} | {ravan_val} | N/A |\n")
        
        f.write("\n## Analysis\n\n")
        if isinstance(lora_val, float) and isinstance(ravan_val, float):
            if ravan_val < lora_val:
                improvement = ((lora_val - ravan_val) / lora_val) * 100
                f.write(f"**RAVAN achieves {improvement:.2f}% better validation loss than LoRA.**\n")
            else:
                degradation = ((ravan_val - lora_val) / lora_val) * 100
                f.write(f"**RAVAN validation loss is {degradation:.2f}% worse than LoRA.**\n")
    
    print(f"Report generated: {report_path}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python analyze_results.py <results_directory>")
        print("Example: python analyze_results.py results/comparison_20241206_143022")
        sys.exit(1)
    
    results_dir = sys.argv[1]
    
    if not os.path.exists(results_dir):
        print(f"Error: Results directory {results_dir} not found")
        sys.exit(1)
    
    lora_log = os.path.join(results_dir, 'lora_experiment.log')
    ravan_log = os.path.join(results_dir, 'ravan_experiment.log')
    
    print("Analyzing experimental results...")
    print(f"LoRA log: {lora_log}")
    print(f"RAVAN log: {ravan_log}")
    
    lora_metrics = extract_metrics_from_log(lora_log)
    ravan_metrics = extract_metrics_from_log(ravan_log)
    
    print("\nExtracted Metrics:")
    print(f"LoRA - Trainable params: {lora_metrics.get('trainable_params', 'N/A')}, "
          f"Final val loss: {lora_metrics.get('final_val_loss', 'N/A')}")
    print(f"RAVAN - Trainable params: {ravan_metrics.get('trainable_params', 'N/A')}, "
          f"Final val loss: {ravan_metrics.get('final_val_loss', 'N/A')}")
    
    # Generate report
    generate_report(lora_metrics, ravan_metrics, results_dir)
    
    print(f"\nAnalysis complete! Check {results_dir}/comparison_report.md")

if __name__ == "__main__":
    main()
EOF

chmod +x analyze_results.py