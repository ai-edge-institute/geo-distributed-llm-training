namespace py distributed_ops

struct TensorData {
    1: binary data
    2: list<i32> shape
    3: string dtype
}

service DistributedOpsService {
    list<TensorData> allreduce(1: list<TensorData> tensors, 2: string op)
    TensorData broadcast(1: TensorData tensor, 2: i32 src_rank)
}