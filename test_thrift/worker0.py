import torch
import argparse
import time
import sys
sys.path.append('../')
sys.path.append('gen-py')
from utils.utils import print_color


from thrift.transport import TSocket, TTransport
from thrift.protocol import TBinaryProtocol
from thrift.server import THttpServer, TServer
from tutorial import Calculator
from tutorial.ttypes import InvalidOperation, Operation
from shared.ttypes import SharedStruct

class CalculatorHandler:
    def __init__(self):
        self.log = {}

    def ping(self):
        print('ping()')

    def add(self, n1, n2):
        print('add(%d,%d)' % (n1, n2))
        return n1 + n2

    def calculate(self, logid, work):
        print('calculate(%d, %r)' % (logid, work))

        if work.op == Operation.ADD:
            val = work.num1 + work.num2
        elif work.op == Operation.SUBTRACT:
            val = work.num1 - work.num2
        elif work.op == Operation.MULTIPLY:
            val = work.num1 * work.num2
        elif work.op == Operation.DIVIDE:
            if work.num2 == 0:
                raise InvalidOperation(work.op, 'Cannot divide by 0')
            val = work.num1 / work.num2
        else:
            raise InvalidOperation(work.op, 'Invalid operation')

        log = SharedStruct()
        log.key = logid
        log.value = '%d' % (val)
        self.log[logid] = log

        return val

    def getStruct(self, key):
        print('getStruct(%d)' % (key))
        return self.log[key]

    def zip(self):
        print('zip()')


# def dummy_ddp_work(rank, size):
#     """Dummy DDP function."""
#     tensor = torch.ones(1)
#     dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
#     print(f"Worker {rank} finished DDP work with tensor: {tensor.item()}")

def worker0(rank, rpc_world_size, master_addr, master_port, ddp_world_size, ddp_port):
    handler = CalculatorHandler()
    # processor = ExampleService.Processor(handler)
    processor = Calculator.Processor(handler)
    transport = TSocket.TServerSocket(host=master_addr, port=master_port)
    tfactory = TTransport.TBufferedTransportFactory()
    pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    server = TServer.TSimpleServer(processor, transport, tfactory, pfactory)
    # pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    # server = THttpServer.THttpServer(
    #     processor,
    #     ('', master_port),
    #     pfactory
    # )

    print('Starting the server...')
    server.serve()
    print('done.')

    # print(f"Initializing RPC for worker {rank}...")
    #
    # rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
    #     init_method=f"tcp://{master_addr}:{master_port}",
    # )
    #
    # rpc.init_rpc(
    #     "worker0",
    #     rank=rank,
    #     world_size=rpc_world_size,
    #     rpc_backend_options=rpc_backend_options
    # )
    # print("Worker 0: RPC initialized.")
    #
    # if rank == 0:
    #     dist.init_process_group(backend='gloo', init_method=f'tcp://{master_addr}:{ddp_port}', rank=rank, world_size=ddp_world_size)
    #     dummy_ddp_work(rank, ddp_world_size)
    #     dist.destroy_process_group()
    #     print("Worker 0: DDP finished.")
    #
    # time.sleep(1)
    # result = rpc.rpc_sync("worker1", torch.add, args=(torch.ones(2), 3))
    # print(f"Worker 0: Result from worker1: {result}")
    # rpc.shutdown()
    # print("Worker 0: RPC shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=0, help='Rank of the worker. In this simple case, it is 0 for both RPC and DDP.')
    parser.add_argument('--rpc_world_size', type=int, default=2, help='Number of RPC workers')
    parser.add_argument('--ddp_world_size', type=int, default=2, help='Number of DDP workers')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Address of the master node of RPC')
    parser.add_argument('--master_port', type=int, default=8080, help='Port of the master node of RPC')
    parser.add_argument('--ddp_port', type=int, default=29501, help='Port for DDP')
    args = parser.parse_args()

    worker0(args.rank, args.rpc_world_size, args.master_addr, args.master_port, args.ddp_world_size, args.ddp_port)
    print_color(f"Worker 0 done.", color='yellow')
