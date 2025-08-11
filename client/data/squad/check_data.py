# Quick check script - save as check_data.py
import torch

# Load and inspect the data
train_data = torch.load('train_gpt2.bin')
val_data = torch.load('val_gpt2.bin')

print("Training data type:", type(train_data))
print("Training data length:", len(train_data))

# Check first sample
if len(train_data) > 0:
    sample = train_data[0]
    print("\nFirst sample keys:", sample.keys() if hasattr(sample, 'keys') else dir(sample))
    print("Input IDs shape:", sample['input_ids'].shape if 'input_ids' in sample else "N/A")
    print("Start position:", sample['start_positions'] if 'start_positions' in sample else "N/A")
    print("End position:", sample['end_positions'] if 'end_positions' in sample else "N/A")