# Quick check of the prepared question-answering data (run from client/data/squad after prepare.py)
import torch

# Load and inspect the data: a dict of tensors (format gdlt-squad-tensors-1), loaded without unpickling objects
train_data = torch.load('train_gpt2.bin', weights_only=True)
val_data = torch.load('val_gpt2.bin', weights_only=True)

print("Training data format:", train_data.get("format"))
print("Training data length:", len(train_data["input_ids"]))
print("Validation data length:", len(val_data["input_ids"]))

# Check first sample
if len(train_data["input_ids"]) > 0:
    print("\nKeys:", [k for k in train_data if k != "format"])
    print("Input IDs shape:", train_data["input_ids"][0].shape)
    print("Start position:", train_data["start_positions"][0])
    print("End position:", train_data["end_positions"][0])
