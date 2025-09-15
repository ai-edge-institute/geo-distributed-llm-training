from network_compression.quantization import quantization_worker, dequantization_worker, quantization_parameter_server, dequantization_parameter_server
from network_compression.huffman_coding import build_huffman_tree, generate_codes, huffman_encode, huffman_decode, serialize_tree, deserialize_tree
import numpy as np
from bitarray import bitarray
import time

def skew_factor(quantization_mode, array):

    if quantization_mode == "minmax_uint8":
        buckets = 256
    elif quantization_mode == "minmax_uint16":
        buckets = 65536
    

    counts = np.bincount(array, minlength=buckets).astype(np.float64)
    p = counts / counts.sum()
    hhi = (p**2).sum()         # Herfindahl index
    skew = hhi / (1/buckets)     # normalize so uniform=1
    return skew

def compression_worker(self, grads_payload):
    start_time = time.time()
    quantized_vector, tensor_shapes, min_val, max_val = quantization_worker(self.quantization_mode, grads_payload)
    end_time = time.time()
    print(f"Quantization time (worker): {end_time - start_time:.8f} seconds") 
    comp_time_quant = end_time - start_time
    comp_time_encode = -1.0

    if self.huffman_coding == 'on':
        start_time = time.time()
        tree = build_huffman_tree(quantized_vector.flatten())
        codebook = generate_codes(tree)
        encoded = huffman_encode(quantized_vector.flatten().tolist(), codebook)

        left, right, freq, symbol = serialize_tree(tree)
        end_time = time.time()
        print(f"Huffman encoding time (worker): {end_time - start_time:.8f} seconds")
        comp_time_encode = end_time - start_time
    else:
        encoded = None
        left = None
        right = None
        freq = None
        symbol= None

    return encoded, left, right, freq, symbol, quantized_vector, tensor_shapes, min_val, max_val, comp_time_quant, comp_time_encode

def decompression_parameter_server(self, data):
    print("\nDecompression Metrics")
    print("=====================")

    if self.huffman_coding == 'on':
        encoded = data['encoded_payload']
        encoded_length = int(data['encoded_length'])

        encoded_payload = bitarray()
        encoded_payload.frombytes(encoded.tobytes())
        encoded_payload = encoded_payload[:encoded_length]

        start_time = time.time()
        tree = deserialize_tree(data["left"], data["right"], data["freq"], data["symbol"], data["root_idx"])

        decoded = huffman_decode(encoded_payload, tree)
        end_time = time.time()
        print(f"Huffman decoding time (parameter server): {end_time - start_time:.8f} seconds")

        # start_time = time.time()
        if self.quantization_mode == "minmax_uint8":
            quantized_vector = np.array(decoded, dtype=np.uint8)
        elif self.quantization_mode == "minmax_uint16":
            quantized_vector = np.array(decoded, dtype=np.uint16)

    else:
        quantized_vector = data['quantized_vector']

    start_time = time.time()
    if self.quantization_mode == "minmax_uint8":
        quantized_vector = np.array(quantized_vector, dtype=np.uint8)
    elif self.quantization_mode == "minmax_uint16":
        quantized_vector = np.array(quantized_vector, dtype=np.uint16)
    
    grads = dequantization_parameter_server(self, data, quantized_vector)
    end_time = time.time()
    print(f"Dequantization time (parameter server): {end_time - start_time:.8f} seconds")
    print("")


    return grads

def compression_parameter_server(self):
    start_time = time.time()
    quantized_vector, tensor_shapes, min_val, max_val = quantization_parameter_server(self, self.model.state_dict())
    end_time = time.time()
    print(f"Quantization time (parameter server): {end_time - start_time:.8f} seconds")

    if self.huffman_coding == 'on':
        start_time = time.time()
        tree = build_huffman_tree(quantized_vector.flatten())
        codebook = generate_codes(tree)
        encoded = huffman_encode(quantized_vector.flatten().tolist(), codebook)

        left, right, freq, symbol = serialize_tree(tree)
        end_time = time.time()
        print(f"Huffman encoding time (worker): {end_time - start_time:.8f} seconds")
    else:
        encoded = None
        left = None
        right = None
        freq = None
        symbol= None    

    return encoded, left, right, freq, symbol, quantized_vector, tensor_shapes, min_val, max_val

def decompression_worker(self, data):

    print("\nDecompression Metrics")
    print("=====================")

    if self.huffman_coding == 'on':
        encoded = data['encoded_payload']
        encoded_length = int(data['encoded_length'])

        encoded_payload = bitarray()
        encoded_payload.frombytes(encoded.tobytes())
        encoded_payload = encoded_payload[:encoded_length]

        start_time = time.time()
        tree = deserialize_tree(data["left"], data["right"], data["freq"], data["symbol"], data["root_idx"])

        decoded = huffman_decode(encoded_payload, tree)
        end_time = time.time()
        print(f"Huffman decoding time (worker): {end_time - start_time:.8f} seconds")

        # start_time = time.time()
        if self.quantization_mode == "minmax_uint8":
            quantized_vector = np.array(decoded, dtype=np.uint8)
        elif self.quantization_mode == "minmax_uint16":
            quantized_vector = np.array(decoded, dtype=np.uint16)
            
    else:
        quantized_vector = data['quantized_vector']

    start_time = time.time()
    if self.quantization_mode == "minmax_uint8":
        quantized_vector = np.array(quantized_vector, dtype=np.uint8)
    elif self.quantization_mode == "minmax_uint16":
        quantized_vector = np.array(quantized_vector, dtype=np.uint16)

    dequantized_payload = dequantization_worker(self.quantization_mode, data, quantized_vector)
    end_time = time.time()
    print(f"Dequantization time (worker): {end_time - start_time:.8f} seconds")
    print("")

    updated_params = {k: v.to(self.dtype) for k, v in dequantized_payload.items()}

    return updated_params