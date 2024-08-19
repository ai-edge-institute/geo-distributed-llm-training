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


def worker0(rank, rpc_world_size, master_addr, master_port, ddp_world_size, ddp_port):
    handler = CalculatorHandler()
    # processor = ExampleService.Processor(handler)
    processor = Calculator.Processor(handler)
    transport = TSocket.TServerSocket(host=master_addr, port=master_port)
    tfactory = TTransport.TBufferedTransportFactory()
    pfactory = TBinaryProtocol.TBinaryProtocolFactory()
    server = TServer.TSimpleServer(processor, transport, tfactory, pfactory)
    print('Starting the server...')
    server.serve()
    print('done.')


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
