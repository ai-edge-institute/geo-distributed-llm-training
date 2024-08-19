import numpy as np
import sys
from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol
sys.path.append('gen-py')
from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData

def worker1(rank):
    transport = TSocket.TSocket('localhost', 9090)
    transport = TTransport.TBufferedTransport(transport)
    protocol = TBinaryProtocol.TBinaryProtocol(transport)
    client = DistributedOpsService.Client(protocol)
    
    print("Client established.")
    transport.open()
    print("Transport opened.")

    # Create a simple tensor and send it
    tensor = np.random.randn(2, 2)
    print(f"Sending tensor: \n{tensor}")
    
    tensor_data = TensorData(
        data=tensor.tobytes(),
        shape=list(tensor.shape),
        dtype=str(tensor.dtype)
    )
    
    response = client.broadcast(tensor_data, src_rank=rank)
    received_tensor = np.frombuffer(response.data, dtype=np.dtype(response.dtype)).reshape(response.shape)
    print(f"Received tensor back: \n{received_tensor}")
    
    transport.close()
    print("Transport closed.")

if __name__ == "__main__":
    worker1(rank=0)