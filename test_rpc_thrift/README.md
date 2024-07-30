# Distributed RPC and DDP Test Code

This folder contains three Python scripts (`worker0.py`, `worker1.py`, and `worker2.py`) demonstrating the usage of PyTorch's Distributed RPC (Remote Procedure Call) and DDP (Distributed Data Parallel) functionalities. These scripts collectively simulate a distributed environment where different workers perform specific tasks and communicate with each other.

## Prerequisites

- Python 3.6 or higher
- PyTorch 1.6.0 or higher
- `torch.distributed.rpc`
- `torch.distributed`
- Utilities script `utils/utils.py` for colored print functions (ensure this is in the correct path)

## Scripts Overview

### `worker0.py`

This script initializes the RPC framework for `worker0` and demonstrates:
1. Initializing RPC and DDP.
2. Performing a dummy DDP operation.
3. Sending an RPC call to `worker1`.
4. Shutting down the RPC framework.

### `worker1.py`

This script initializes the RPC framework for `worker1` and demonstrates:
1. Initializing RPC.
2. Shutting down the RPC framework.

### `worker2.py`

This script demonstrates:
1. Initializing DDP for `worker2`.
2. Performing a dummy DDP operation.

## Usage

1. **Start worker0**:
   ```sh
   python worker0.py
   ```

2. **Start worker1**:
   ```sh
   python worker1.py
   ```

3. **Start worker2**:
   ```sh
   python worker2.py
   ```