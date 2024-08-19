import numpy as np
import time
import sys
sys.path.append('../')
sys.path.append('gen-py')
from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData
from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol
from thrift.server import TServer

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
        if len(self.tensors) == self.world_size:
            self.tensors.clear()

        rank = len(self.tensors)
        self.tensors[rank] = [self._tensor_data_to_numpy(t) for t in tensors]

        while len(self.tensors) < self.world_size:
            time.sleep(0.1)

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
        if len(self.tensors) == src_rank:
            self.tensors[src_rank] = self._tensor_data_to_numpy(tensor)

        while src_rank not in self.tensors:
            time.sleep(0.1)

        result = self._numpy_to_tensor_data(self.tensors[src_rank])

        if len(self.tensors) == self.world_size:
            self.tensors.clear()

        return result

def worker0(master_addr, master_port, rpc_world_size):
    handler = DistributedOpsHandler(world_size=rpc_world_size)
    processor = DistributedOpsService.Processor(handler)
    transport = TSocket.TServerSocket(host=master_addr, port=master_port)
    tfactory = TTransport.TBufferedTransportFactory()
    pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    server = TServer.TThreadedServer(processor, transport, tfactory, pfactory)
    print('Starting the server...')
    server.serve()
    print('Server stopped.')

if __name__ == "__main__":
    worker0(master_addr='0.0.0.0', master_port=9090, rpc_world_size=2)