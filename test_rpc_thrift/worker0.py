import numpy as np
import sys
from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol
from thrift.server import TServer
sys.path.append('gen-py')
from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData

class DistributedOpsHandler:
    def __init__(self, world_size):
        self.world_size = world_size
        self.tensors = {}  # This will store tensors from all ranks

    def _tensor_data_to_numpy(self, tensor_data):
        return np.frombuffer(
            tensor_data.data,
            dtype=np.dtype(tensor_data.dtype)
        ).reshape(tensor_data.shape)

    def broadcast(self, tensor, src_rank):
        # Store the tensor if this is the source rank
        if len(self.tensors) == src_rank:
            self.tensors[src_rank] = self._tensor_data_to_numpy(tensor)
            print("Received tensor from source rank:", src_rank)
            print("Tensor data:", self.tensors[src_rank])

        return tensor

def worker0(master_addr, master_port, rpc_world_size):
    handler = DistributedOpsHandler(world_size=rpc_world_size)
    processor = DistributedOpsService.Processor(handler)
    transport = TSocket.TServerSocket(host=master_addr, port=master_port)
    tfactory = TTransport.TBufferedTransportFactory()
    pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    server = TServer.TThreadedServer(processor, transport, tfactory, pfactory)
    print('Starting the server...')
    server.serve()

if __name__ == "__main__":
    worker0(master_addr='0.0.0.0', master_port=9090, rpc_world_size=1)