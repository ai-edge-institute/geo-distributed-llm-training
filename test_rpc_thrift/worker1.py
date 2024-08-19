import numpy as np
import sys
sys.path.append('../')
sys.path.append('gen-py')
from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData
from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol

class ThriftProcessGroup:
    def __init__(self, rank, world_size, thrift_client):
        self.rank = rank
        self.world_size = world_size
        self.thrift_client = thrift_client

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

    def allreduce(self, tensor_list, op='SUM'):
        tensor_data_list = [self._numpy_to_tensor_data(tensor) for tensor in tensor_list]
        result_data = self.thrift_client.allreduce(tensor_data_list, op)

        for i, tensor in enumerate(tensor_list):
            tensor[:] = self._tensor_data_to_numpy(result_data[i])

    def broadcast(self, tensor, src):
        if self.rank == src:
            tensor_data = self._numpy_to_tensor_data(tensor)
        else:
            tensor_data = TensorData(data=b'', shape=[], dtype='')

        result_data = self.thrift_client.broadcast(tensor_data, src)
        tensor[:] = self._tensor_data_to_numpy(result_data)

def worker1(rank, world_size):
    transport = TSocket.TSocket('localhost', 9090)
    transport = TTransport.TBufferedTransport(transport)
    protocol = TBinaryProtocol.TBinaryProtocol(transport)
    client = DistributedOpsService.Client(protocol)
    print("Client established.")

    transport.open()
    print("Transport opened.")

    process_group = ThriftProcessGroup(rank, world_size, client)

    tensor = np.random.randn(10, 10)
    print(f"Before allreduce: {tensor[0,0]}")
    process_group.allreduce([tensor])
    print(f"After allreduce: {tensor[0,0]}")

    transport.close()
    print("Transport closed.")

if __name__ == "__main__":
    worker1(rank=1, world_size=2)