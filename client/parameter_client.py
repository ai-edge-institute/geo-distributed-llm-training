import time

from client.utils.config import GRPC_CHUNK_SIZE, MAX_RETRY_ATTEMPTS

import torch

import grpc
import shared.grpc_parameter_server.parameter_server_pb2 as parameter_server_pb2
import shared.grpc_parameter_server.parameter_server_pb2_grpc as parameter_server_pb2_grpc
import io


# for network compression
# from network_compression.quantization import quantization_worker, dequantization_worker
# from network_compression.huffman_coding import skew_factor, build_huffman_tree, generate_codes, huffman_encode, huffman_decode, serialize_tree, deserialize_tree
from network_compression.compression import compression_worker, decompression_worker, skew_factor
import numpy as np
# from bitarray import bitarray
import time
import pickle

class ParameterClient:
    def __init__(self, grpc_address, grpc_port, global_rank, use_low_precision=False, payload_compression='on', quantization_mode='minmax_uint16', huffman_coding='off'):
        self.grpc_address = grpc_address
        self.grpc_port = grpc_port
        self.global_rank = global_rank
        self.stub = None
        self.channel = None
        self.use_low_precision = use_low_precision
        self.dtype = torch.bfloat16 if use_low_precision else torch.float32
        self.payload_compression = payload_compression
        self.quantization_mode = quantization_mode
        self.huffman_coding = huffman_coding

        self.total_data_sent = 0
        self.total_data_received = 0
        self.tracer = None

    def connect(self):

        max_retries = 5
        retry_delay = 10

        for attempt in range(max_retries):
            try:
                self.channel = grpc.insecure_channel(f"{self.grpc_address}:{self.grpc_port}")
                # Optionally, you can check if the channel is ready
                grpc.channel_ready_future(self.channel).result(timeout=10)
                print("Channel established successfully.")
                break  # Exit the loop if successful
            except (grpc.RpcError, grpc.FutureTimeoutError) as e:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
        else:
            print("Failed to establish gRPC channel after several attempts.")

        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
    
    def close(self):
        self.channel.close()

    def send_gradients(self, grads, big_steps, model_version):
        comp_metrics = {}
        comp_metrics['skew_factor'] = -1.0
        if self.tracer:
            with self.tracer.start_as_current_span("serialize_local_model_to_buffer"):
                if self.payload_compression == 'off':
                    buffer = io.BytesIO()
                    torch.save({
                        'grads': [g.to(self.dtype) for g in grads],
                        'big_steps': big_steps,
                        'model_version': model_version
                    }, buffer)
                    serialized_grads = buffer.getvalue()
                else:

                    buffer0 = io.BytesIO()
                    torch.save({
                        'grads': [g.to(self.dtype) for g in grads],
                        'big_steps': big_steps,
                        'model_version': model_version
                    }, buffer0)

                    buffer = io.BytesIO()
                    grads_payload = [g.to(self.dtype) for g in grads]

                    print("\nCompression Metrics")
                    print("===================")
                    encoded, left, right, freq, symbol, quantized_vector, tensor_shapes, min_val, max_val, comp_time_quant, comp_time_encode = compression_worker(self, grads_payload)
                    comp_metrics['comp_time_quant'] = comp_time_quant
                    comp_metrics['comp_time_encode'] = comp_time_encode

                    if self.huffman_coding == 'on':
                        np.savez(
                                    buffer,
                                    encoded_payload=np.frombuffer(encoded.tobytes(), dtype=np.uint8),
                                    encoded_length=len(encoded),
                                    left=left, right=right, freq=freq, symbol=symbol, root_idx=np.int32(0),
                                    tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                                    min_val=np.asarray(min_val),
                                    max_val=np.asarray(max_val),
                                    big_steps=big_steps,
                                    model_version=model_version
                                )   
                    else:
                        np.savez(
                                    buffer,
                                    quantized_vector=np.asarray(quantized_vector),
                                    tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                                    min_val=np.asarray(min_val),
                                    max_val=np.asarray(max_val),
                                    big_steps=big_steps,
                                    model_version=model_version
                                )     

                    serialized_grads = buffer.getvalue()   

                    overhead_size_sum = np.asarray(tensor_shapes, dtype=object).nbytes + np.asarray(min_val).nbytes + np.asarray(max_val).nbytes

                    print("\n")
                    if self.huffman_coding == 'on':
                        overhead_size_sum += left.nbytes + right.nbytes + freq.nbytes + symbol.nbytes
                        print(f"Payload size from worker (Quantization + Huffman coding)           : ", len(buffer.getvalue()) / 1024 / 1024, " MB")
                        print(f"Percentage of overhead in payload (Quantization + Huffman coding)  : ", (overhead_size_sum / len(buffer.getvalue())) * 100, " %" )
                        print(f"Compression Ratio (compressed / original) for Huffman              : ", len(buffer.getvalue()) / len(buffer0.getvalue()))        
                        print(f"Skew factor is ", skew_factor(self.quantization_mode, quantized_vector))
                        comp_metrics['comp_payload_sz'] = len(buffer.getvalue()) / 1024 / 1024
                        comp_metrics['comp_overhead_pct'] = (overhead_size_sum / len(buffer.getvalue())) * 100
                        comp_metrics['comp_ratio'] = len(buffer.getvalue()) / len(buffer0.getvalue())
                        comp_metrics['skew_factor'] = skew_factor(self.quantization_mode, quantized_vector)

                    else:
                        print(f"Payload size from worker (Quantization)           : ", len(buffer.getvalue()) / 1024 / 1024, " MB")
                        print(f"Percentage of overhead in payload (Quantization)  : ", (overhead_size_sum / len(buffer.getvalue())) * 100, " %" )
                        print(f"Compression Ratio (compressed/original)           : ", len(buffer.getvalue()) / len(buffer0.getvalue()))
                        comp_metrics['comp_payload_sz'] = len(buffer.getvalue()) / 1024 / 1024
                        comp_metrics['comp_overhead_pct'] = (overhead_size_sum / len(buffer.getvalue())) * 100
                        comp_metrics['comp_ratio'] = len(buffer.getvalue()) / len(buffer0.getvalue())
                    print("\n")

        else:
            if self.payload_compression == 'off':
                buffer = io.BytesIO()
                torch.save({
                    'grads': [g.to(self.dtype) for g in grads],
                    'big_steps': big_steps,
                    'model_version': model_version
                }, buffer)
                serialized_grads = buffer.getvalue()

            else:
                buffer0 = io.BytesIO()
                torch.save({
                    'grads': [g.to(self.dtype) for g in grads],
                    'big_steps': big_steps,
                    'model_version': model_version
                }, buffer0)

                buffer = io.BytesIO()
                grads_payload = [g.to(self.dtype) for g in grads]

                print("\nCompression Metrics")
                print("===================")
                encoded, left, right, freq, symbol, quantized_vector, tensor_shapes, min_val, max_val, comp_time_quant, comp_time_encode = compression_worker(self, grads_payload)
                comp_metrics['comp_time_quant'] = comp_time_quant
                comp_metrics['comp_time_encode'] = comp_time_encode

                if self.huffman_coding == 'on':
                    np.savez(
                                buffer,
                                encoded_payload=np.frombuffer(encoded.tobytes(), dtype=np.uint8),
                                encoded_length=len(encoded),
                                left=left, right=right, freq=freq, symbol=symbol, root_idx=np.int32(0),
                                tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                                min_val=np.asarray(min_val),
                                max_val=np.asarray(max_val),
                                big_steps=big_steps,
                                model_version=model_version
                            )   
                else:
                    np.savez(
                                buffer,
                                quantized_vector=np.asarray(quantized_vector),
                                tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                                min_val=np.asarray(min_val),
                                max_val=np.asarray(max_val),
                                big_steps=big_steps,
                                model_version=model_version
                            )     

                serialized_grads = buffer.getvalue()

                overhead_size_sum = np.asarray(tensor_shapes, dtype=object).nbytes + np.asarray(min_val).nbytes + np.asarray(max_val).nbytes

                if self.huffman_coding == 'on':
                    overhead_size_sum += left.nbytes + right.nbytes + freq.nbytes + symbol.nbytes
                    print(f"Payload size from worker (Quantization + Huffman coding)           : ", len(buffer.getvalue()) / 1024 / 1024, " MB")
                    print(f"Percentage of overhead in payload (Quantization + Huffman coding)  : ", (overhead_size_sum / len(buffer.getvalue())) * 100, " %" )
                    print(f"Compression Ratio (compressed / original) for Huffman              : ", len(buffer.getvalue()) / len(buffer0.getvalue()))        
                    print(f"Skew factor is ", skew_factor(self.quantization_mode, quantized_vector))
                    comp_metrics['comp_payload_sz'] = len(buffer.getvalue()) / 1024 / 1024
                    comp_metrics['comp_overhead_pct'] = (overhead_size_sum / len(buffer.getvalue())) * 100
                    comp_metrics['comp_ratio'] = len(buffer.getvalue()) / len(buffer0.getvalue())
                    comp_metrics['skew_factor'] = skew_factor(self.quantization_mode, quantized_vector)
                else:
                    print(f"Payload size from worker (Quantization)           : ", len(buffer.getvalue()) / 1024 / 1024, " MB")
                    print(f"Percentage of overhead in payload (Quantization)  : ", (overhead_size_sum / len(buffer.getvalue())) * 100, " %" )
                    print(f"Compression Ratio (compressed/original)           : ", len(buffer.getvalue()) / len(buffer0.getvalue()))
                    comp_metrics['comp_payload_sz'] = len(buffer.getvalue()) / 1024 / 1024
                    comp_metrics['comp_overhead_pct'] = (overhead_size_sum / len(buffer.getvalue())) * 100
                    comp_metrics['comp_ratio'] = len(buffer.getvalue()) / len(buffer0.getvalue())
                print("\n")

        def grad_generator():
            for i in range(0, len(serialized_grads), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.GradientRequest(gradient_chunk=serialized_grads[i:i+GRPC_CHUNK_SIZE])

        if self.tracer:
            with self.tracer.start_as_current_span("send_model_bytes"):
                for attempt in range(MAX_RETRY_ATTEMPTS):
                    try:
                        self.stub.ReceiveGradients(grad_generator())
                        break
                    except grpc.RpcError as e:
                        if attempt == MAX_RETRY_ATTEMPTS - 1:
                            raise Exception(f"Failed to send gradients after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                        print(f"Attempt {attempt + 1} failed. Retrying...")
                        time.sleep(5)  # Wait for 5 second before retrying
        else:
            for attempt in range(MAX_RETRY_ATTEMPTS):
                try:
                    self.stub.ReceiveGradients(grad_generator())
                    break
                except grpc.RpcError as e:
                    if attempt == MAX_RETRY_ATTEMPTS - 1:
                        raise Exception(f"Failed to send gradients after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                    print(f"Attempt {attempt + 1} failed. Retrying...")
                    time.sleep(5)  # Wait for 5 second before retrying
        
        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size
        
        return data_size, comp_metrics

    def get_updated_parameters(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                if self.tracer:
                    with self.tracer.start_as_current_span("receive_model_bytes"):
                        buffer = io.BytesIO()
                        for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                            buffer.write(response.parameter_chunk)
                    
                    with self.tracer.start_as_current_span("deserialize_buffer_to_local_model"):
                        buffer.seek(0)

                        if self.payload_compression == 'off':
                            data = torch.load(buffer, weights_only=False)
                        
                            data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                            self.total_data_received += data_size

                            # Increment the data received metric
                            if self.telemetry_data_received_counter:
                                self.telemetry_data_received_counter.add(data_size)
                            
                            # Notify the server that parameters were received successfully
                            self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                            
                            # Convert parameters back to float32
                            updated_params = {k: v.float() for k, v in data['model_state'].items()}                            

                        else:
                            data = np.load(buffer, allow_pickle=True)
                        
                            data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                            self.total_data_received += data_size

                            # Increment the data received metric
                            if self.telemetry_data_received_counter:
                                self.telemetry_data_received_counter.add(data_size)
                            
                            # Notify the server that parameters were received successfully
                            self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())

                            # Compression part
                            updated_params = decompression_worker(self, data)
                        
                        return updated_params, data['version'], data_size
                else:
                    buffer = io.BytesIO()
                    for response in self.stub.SendUpdatedParameters(parameter_server_pb2.EmptyRequest()):
                        buffer.write(response.parameter_chunk)
                    
                    buffer.seek(0)

                    if self.payload_compression == 'off':
                        data = torch.load(buffer, weights_only=False)
            
                        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                        self.total_data_received += data_size
                        
                        # Notify the server that parameters were received successfully
                        self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                        
                        # Convert parameters back to float32
                        updated_params = {k: v.float() for k, v in data['model_state'].items()}

                    else:

                        data = np.load(buffer, allow_pickle=True)


                        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                        self.total_data_received += data_size
                        
                        # Notify the server that parameters were received successfully
                        self.stub.NotifyParametersReceived(parameter_server_pb2.EmptyRequest())
                        
                        # Compression part
                        updated_params = decompression_worker(self, data)


                    return updated_params, data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get updated parameters after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def check_sync_status(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                response = self.stub.CheckSyncStatus(parameter_server_pb2.EmptyRequest())
                return response.should_sync
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to check sync status after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def get_latest_model_state(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                buffer = io.BytesIO()
                for response in self.stub.GetLatestModelState(parameter_server_pb2.EmptyRequest()):
                    buffer.write(response.state_chunk)
                
                buffer.seek(0)
                state_data = torch.load(buffer, weights_only=False)
                
                data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Notify the server that the model state was received successfully
                self.stub.NotifyModelStateReceived(parameter_server_pb2.EmptyRequest())
                
                return state_data['model_state'], state_data['version'], data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get latest model state after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

    def negotiate_initial_upload(self, worker_rank: int) -> bool:
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                response = self.stub.NegotiateInitialUpload(
                    parameter_server_pb2.NegotiationRequest(worker_rank=worker_rank)
                )
                return response.allowed
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to negotiate initial upload after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)

    def send_initial_model(self, model):
        buffer = io.BytesIO()
        torch.save(model, buffer)
        serialized_model = buffer.getvalue()

        def model_generator():
            for i in range(0, len(serialized_model), GRPC_CHUNK_SIZE):
                yield parameter_server_pb2.ModelRequest(model_chunk=serialized_model[i:i+GRPC_CHUNK_SIZE])

        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                self.stub.ReceiveInitialModel(model_generator())
                break
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to send initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Error: {e}, Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying

        data_size = buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
        self.total_data_sent += data_size
        
        return data_size

    def get_initial_model(self):
        for attempt in range(MAX_RETRY_ATTEMPTS):
            try:
                model_buffer = io.BytesIO()
                for response in self.stub.SendInitialModel(parameter_server_pb2.EmptyRequest()):
                    model_buffer.write(response.model_chunk)
                
                model_buffer.seek(0)
                init_model_data = torch.load(model_buffer, weights_only=False)
                model = init_model_data['model']
                model_version = init_model_data['version']
                
                data_size = model_buffer.getbuffer().nbytes / (1024 * 1024)  # Convert to MB
                self.total_data_received += data_size

                # Notify the server that the initial model was received successfully
                self.stub.NotifyInitialModelReceived(parameter_server_pb2.EmptyRequest())
                
                return model, model_version, data_size
            except grpc.RpcError as e:
                if attempt == MAX_RETRY_ATTEMPTS - 1:
                    raise Exception(f"Failed to get initial model after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                print(f"Attempt {attempt + 1} failed. Retrying...")
                time.sleep(5)  # Wait for 5 second before retrying
