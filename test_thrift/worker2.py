# import torch
# import torch.distributed as dist
# import argparse
# import sys
# sys.path.append('../')
# from utils.utils import print_color
#
# def dummy_ddp_work(rank, size):
#     """Dummy DDP function."""
#     tensor = torch.ones(1)
#     dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
#     print(f"Worker {rank} finished DDP work with tensor: {tensor.item()}")
#
# def worker2(rank, ddp_world_size, master_addr, ddp_port):
#     print(f"Initializing DDP for worker {rank}...")
#
#     dist.init_process_group(backend='gloo', init_method=f'tcp://{master_addr}:{ddp_port}', rank=rank, world_size=ddp_world_size)
#     dummy_ddp_work(rank, ddp_world_size)
#
#     dist.destroy_process_group()
#     print("Worker 2: DDP finished.")
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--rank', type=int, default=1, help='Rank of the worker')
#     parser.add_argument('--ddp_world_size', type=int, default=2, help='Number of DDP workers')
#     parser.add_argument('--master_addr', type=str, default='localhost', help='Address of the master node')
#     parser.add_argument('--ddp_port', type=int, default=29501, help='Port for DDP')
#     args = parser.parse_args()
#
#     worker2(args.rank, args.ddp_world_size, args.master_addr, args.ddp_port)
#     print_color(f"Worker 2 done.", color='yellow')
