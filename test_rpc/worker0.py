import torch
import torch.distributed.rpc as rpc
import torch.distributed as dist
import argparse
import time
import sys
sys.path.append('../')
from utils.utils import print_color

def dummy_ddp_work(rank, size):
    """Dummy DDP function."""
    tensor = torch.ones(1)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f"Worker {rank} finished DDP work with tensor: {tensor.item()}")

def worker0(rank, rpc_world_size, master_addr, master_port, ddp_world_size, ddp_port):
    print(f"Initializing RPC for worker {rank}...")

    rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
        init_method=f"tcp://{master_addr}:{master_port}",
    )

    rpc.init_rpc(
        "worker0",
        rank=rank,
        world_size=rpc_world_size,
        rpc_backend_options=rpc_backend_options
    )
    print("Worker 0: RPC initialized.")

    if rank == 0:
        dist.init_process_group(backend='gloo', init_method=f'tcp://{master_addr}:{ddp_port}', rank=rank, world_size=ddp_world_size)
        dummy_ddp_work(rank, ddp_world_size)
        dist.destroy_process_group()
        print("Worker 0: DDP finished.")

    time.sleep(1)
    result = rpc.rpc_sync("worker1", torch.add, args=(torch.ones(2), 3))
    print(f"Worker 0: Result from worker1: {result}")
    rpc.shutdown()
    print("Worker 0: RPC shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=0, help='Rank of the worker. In this simple case, it is 0 for both RPC and DDP.')
    parser.add_argument('--rpc_world_size', type=int, default=2, help='Number of RPC workers')
    parser.add_argument('--ddp_world_size', type=int, default=2, help='Number of DDP workers')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Address of the master node of RPC')
    parser.add_argument('--master_port', type=int, default=29500, help='Port of the master node of RPC')
    parser.add_argument('--ddp_port', type=int, default=29501, help='Port for DDP')
    args = parser.parse_args()

    worker0(args.rank, args.rpc_world_size, args.master_addr, args.master_port, args.ddp_world_size, args.ddp_port)
    print_color(f"Worker 0 done.", color='yellow')
