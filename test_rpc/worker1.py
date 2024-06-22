import torch
import torch.distributed.rpc as rpc
import os
import argparse
import time

def worker1(rank, world_size, master_addr, master_port):
    print(f"Initializing RPC for worker {rank}...")

    # Set the environment variables
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    
    rpc.init_rpc(
        "worker1",
        rank=rank,
        world_size=world_size,
    )
    print("Worker 1: RPC initialized.")
    # Give worker0 enough time to complete its RPC call
    time.sleep(1)
    rpc.shutdown()
    print("Worker 1: RPC shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=1, help='Rank of the worker')
    parser.add_argument('--world_size', type=int, default=2, help='Number of workers')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Address of the master node')
    parser.add_argument('--master_port', type=int, default=29500, help='Port of the master node')
    args = parser.parse_args()

    worker1(args.rank, args.world_size, args.master_addr, args.master_port)