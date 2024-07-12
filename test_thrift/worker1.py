import torch
import argparse
import sys
sys.path.append('../')
sys.path.append('gen-py')
from utils.utils import print_color

from thrift.transport import TSocket, TTransport
from thrift.transport import THttpClient
from thrift.protocol import TBinaryProtocol
import sshtunnel

from tutorial import Calculator
from tutorial.ttypes import InvalidOperation, Operation, Work

def worker1(rank, rpc_world_size, master_addr, master_port, username, password):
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
        client = Calculator.Client(protocol)

        # transport = THttpClient.THttpClient(f"http://{master_addr}:{master_port}")
        # transport = TTransport.TBufferedTransport(transport)
        # protocol = TBinaryProtocol.TBinaryProtocol(transport)
        # client = Calculator.Client(protocol)
        print("client established.")

        # Connect!
        transport.open()
        print("transport opened.")
        client.ping()
        print('ping()')

        sum_ = client.add(1, 1)
        print('1+1=%d' % sum_)

        work = Work()

        work.op = Operation.DIVIDE
        work.num1 = 1
        work.num2 = 0

        try:
            quotient = client.calculate(1, work)
            print('Whoa? You know how to divide by zero?')
            print('FYI the answer is %d' % quotient)
        except InvalidOperation as e:
            print('InvalidOperation: %r' % e)

        work.op = Operation.SUBTRACT
        work.num1 = 15
        work.num2 = 10

        diff = client.calculate(1, work)
        print('15-10=%d' % diff)

        log = client.getStruct(1)
        print('Check log: %s' % log.value)

        # Close!
        transport.close()
        # print(f"Initializing RPC for worker {rank}...")
        #
        # rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
        #     init_method=f"tcp://{master_addr}:{master_port}",
        # )
        #
        # rpc.init_rpc(
        #     "worker1",
        #     rank=rank,
        #     world_size=rpc_world_size,
        #     rpc_backend_options=rpc_backend_options
        # )
        # print("Worker 1: RPC initialized.")
        # rpc.shutdown()
        # print("Worker 1: RPC shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=1, help='Rank of the worker')
    parser.add_argument('--rpc_world_size', type=int, default=2, help='Number of RPC workers')
    parser.add_argument('--master_addr', type=str, default='128.105.19.55', help='Address of the master node')
    parser.add_argument('--master_port', type=int, default=8080, help='Port of the master node')
    parser.add_argument('--username', type=str, default='', help='Username for the master node')
    parser.add_argument('--password', type=str, default='', help='Password for the master node')
    args = parser.parse_args()

    worker1(args.rank, args.rpc_world_size, args.master_addr, args.master_port, args.username, args.password)
    print_color(f"Worker 1 done.", color='yellow')
