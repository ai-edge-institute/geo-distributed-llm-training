import torch
import numpy as np
import argparse
import time
import sys
sys.path.append('../')
sys.path.append('gen-py')
from utils.utils import print_color
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from thrift.transport import TSocket, TTransport
from thrift.transport import THttpClient
from thrift.protocol import TBinaryProtocol
import sshtunnel

from distributed_ops import DistributedOpsService
from distributed_ops.ttypes import TensorData


class ThriftProcessGroup(dist.ProcessGroup):
    def __init__(self, rank, world_size, thrift_client):
        super().__init__(rank, world_size)
        self.rank = rank
        self.world_size = world_size
        self.thrift_client = thrift_client

    def _tensor_to_tensor_data(self, tensor):
        tensor = tensor.cpu().numpy()
        print(tensor.shape, tensor.dtype)
        return TensorData(
            data=tensor.tobytes(),
            shape=list(tensor.shape),
            dtype=str(tensor.dtype)
        )

    def _tensor_data_to_tensor(self, tensor_data, original_tensor):
        np_array = np.frombuffer(
            tensor_data.data,
            dtype=np.dtype(tensor_data.dtype)
        ).reshape(tensor_data.shape)
        return torch.from_numpy(np_array).to(original_tensor.device)

    def allreduce(self, tensor_list, op='SUM'):
        tensor_data_list = [self._tensor_to_tensor_data(tensor) for tensor in tensor_list]
        result_data = self.thrift_client.allreduce(tensor_data_list, op)

        for i, tensor in enumerate(tensor_list):
            tensor.copy_(self._tensor_data_to_tensor(result_data[i], tensor))

    def broadcast(self, tensor, src):
        if self.rank == src:
            tensor_data = self._tensor_to_tensor_data(tensor)
        else:
            tensor_data = TensorData(data=b'', shape=[], dtype='')

        result_data = self.thrift_client.broadcast(tensor_data, src)
        tensor.copy_(self._tensor_data_to_tensor(result_data, tensor))


def worker1(rank, world_size, master_addr, master_port, username, password):
    with sshtunnel.SSHTunnelForwarder(
        (master_addr, 22),
        ssh_username=username,
        ssh_password=password,
        remote_bind_address=("localhost", master_port),
        ssh_config_file=None
    ) as tunnel:
        tunnel.start()
        # Connect to the Thrift server through the SSH tunnel
        transport = TSocket.TSocket('localhost', tunnel.local_bind_port)
        transport = TTransport.TBufferedTransport(transport)
        protocol = TBinaryProtocol.TBinaryProtocol(transport)
        client = DistributedOpsService.Client(protocol)
        print("client established.")

        # Connect!
        transport.open()
        print("transport opened.")

        process_group = ThriftProcessGroup(rank, world_size, client)

        # dist.init_process_group('custom', rank=rank, world_size=world_size)
        # dist.set_default_process_group(process_group)

        tensor = torch.randn(10, 10)
        print(tensor[0,0])
        process_group.allreduce([tensor])
        print(tensor[0,0])
        print("processed")
        time.sleep(1000)

        # if rank == 0:
        #     tensor = torch.randn(10, 10)
        # else:
        #     tensor = torch.zeros(10, 10)
        # process_group.broadcast(tensor, src=0)

        # Close!
        transport.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=1, help='Rank of the worker')
    parser.add_argument('--world_size', type=int, default=2, help='Number of RPC workers')
    parser.add_argument('--master_addr', type=str, default='71.89.104.193', help='Address of the master node')
    parser.add_argument('--master_port', type=int, default=9090, help='Port of the master node')
    parser.add_argument('--username', type=str, default='', help='Username for the master node')
    parser.add_argument('--password', type=str, default='', help='Password for the master node')
    args = parser.parse_args()

    worker1(args.rank, args.world_size, args.master_addr, args.master_port, args.username, args.password)
    print_color(f"Worker 1 done.", color='yellow')
