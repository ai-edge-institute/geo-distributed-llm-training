import torch
import numpy as np
import argparse
import time
import sys
sys.path.append('../')
sys.path.append('gen-py')
from utils.utils import print_color


from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol
from thrift.server import THttpServer, TServer
from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData


class DistributedOpsHandler:
    def __init__(self, world_size):
        self.world_size = world_size
        self.tensors = {}  # This will store tensors from all ranks

    def _numpy_to_tensor_data(self, arr):
        return TensorData(
            data=arr.tobytes(),
            shape=list(arr.shape),
            dtype=str(arr.dtype)
        )

    def _tensor_data_to_numpy(self, tensor_data):
        return np.frombuffer(
            tensor_data.data,
            dtype=np.dtype(tensor_data.dtype)
        ).reshape(tensor_data.shape)

    def allreduce(self, tensors, op):
        # Clear the stored tensors if this is the last rank
        if len(self.tensors) == self.world_size:
            self.tensors.clear()

        # Collect tensors from all ranks
        rank = len(self.tensors)
        self.tensors[rank] = [self._tensor_data_to_numpy(t) for t in tensors]

        # Wait until we have tensors from all ranks
        while len(self.tensors) < self.world_size:
            time.sleep(0.1)

        # Perform the all-reduce operation
        result = []
        for i in range(len(tensors)):
            if op == 'SUM':
                reduced = sum([self.tensors[r][i] for r in range(self.world_size)])
            elif op == 'PRODUCT':
                reduced = np.prod([self.tensors[r][i] for r in range(self.world_size)], axis=0)
            elif op == 'MAX':
                reduced = np.maximum.reduce([self.tensors[r][i] for r in range(self.world_size)])
            elif op == 'MIN':
                reduced = np.minimum.reduce([self.tensors[r][i] for r in range(self.world_size)])
            else:
                raise ValueError(f"Unsupported operation: {op}")
            result.append(self._numpy_to_tensor_data(reduced))

        return result

    def broadcast(self, tensor, src_rank):
        # Store the tensor if this is the source rank
        if len(self.tensors) == src_rank:
            self.tensors[src_rank] = self._tensor_data_to_numpy(tensor)

        # Wait until we have the tensor from the source rank
        while src_rank not in self.tensors:
            time.sleep(0.1)

        # Get the broadcasted tensor
        result = self._numpy_to_tensor_data(self.tensors[src_rank])

        # Clear the stored tensor if this is the last rank
        if len(self.tensors) == self.world_size:
            self.tensors.clear()

        return result


def worker0(rank, rpc_world_size, master_addr, master_port, ddp_world_size, ddp_port):
    handler = DistributedOpsHandler(world_size=rpc_world_size)
    processor = DistributedOpsService.Processor(handler)
    transport = TSocket.TServerSocket(host=master_addr, port=master_port)
    tfactory = TTransport.TBufferedTransportFactory()
    pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    server = TServer.TThreadedServer(processor, transport, tfactory, pfactory)
    print('Starting the server...')
    server.serve()
    print('done.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=0, help='Rank of the worker. In this simple case, it is 0.')
    parser.add_argument('--rpc_world_size', type=int, default=2, help='Number of RPC workers')
    parser.add_argument('--ddp_world_size', type=int, default=1, help='Number of DDP workers')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Address of the master node of RPC')
    parser.add_argument('--master_port', type=int, default=9090, help='Port of the master node of RPC')
    parser.add_argument('--ddp_port', type=int, default=29501, help='Port for DDP')
    args = parser.parse_args()

    worker0(args.rank, args.rpc_world_size, args.master_addr, args.master_port, args.ddp_world_size, args.ddp_port)
    print_color(f"Worker 0 done.", color='yellow')
