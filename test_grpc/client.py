import grpc
import distributed_ops_pb2
import distributed_ops_pb2_grpc

def run():
    with grpc.insecure_channel('18.118.194.87:50051') as channel:
        stub = distributed_ops_pb2_grpc.DistributedOpsServiceStub(channel)
        
        # Test case 1
        response = stub.Sum(distributed_ops_pb2.SumRequest(values=[1, 2, 3, 4, 5]))
        print(f"Sum of [1, 2, 3, 4, 5] = {response.result}")
        
        # Test case 2
        response = stub.Sum(distributed_ops_pb2.SumRequest(values=[10, 20, 30]))
        print(f"Sum of [10, 20, 30] = {response.result}")

if __name__ == '__main__':
    run()