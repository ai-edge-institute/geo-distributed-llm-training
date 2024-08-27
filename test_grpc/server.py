import grpc
from concurrent import futures
import distributed_ops_pb2
import distributed_ops_pb2_grpc

class DistributedOpsServicer(distributed_ops_pb2_grpc.DistributedOpsServiceServicer):
    def Sum(self, request, context):
        result = sum(request.values)
        return distributed_ops_pb2.SumResponse(result=result)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    distributed_ops_pb2_grpc.add_DistributedOpsServiceServicer_to_server(
        DistributedOpsServicer(), server)
    server.add_insecure_port('[::]:50051')
    print("Server starting on port 50051...")
    server.start()
    server.wait_for_termination()

if __name__ == '__main__':
    serve()