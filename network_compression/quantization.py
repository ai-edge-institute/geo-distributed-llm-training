import torch
import sys
import numpy as np

from collections import Counter, defaultdict
import heapq
from bitarray import bitarray

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io

from collections import OrderedDict

sync_interval = 0

def quantized_vector_analysis(self, vector, sender_loc):
    global sync_interval

    if self.quantization_mode == "minmax_uint8":
        counts = np.bincount(vector, minlength=256)
        plt.figure(figsize=(12, 6))
        plt.bar(range(256), counts, width=1.0, color='skyblue', edgecolor='black')

        plt.xlabel("Quantized value (0–255)")
        plt.ylabel("Frequency")
        plt.title("Quantization Distribution")
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        file_name = "qvec_distribution_uint8_" + sender_loc + "_" + str(sync_interval) + ".png"
        plt.savefig(file_name, dpi=1500, bbox_inches='tight')

        plt.show()    
    else:
        counts = np.bincount(vector, minlength=65536)
        plt.figure(figsize=(12, 6))
        plt.bar(range(65536), counts, width=1.0, color='skyblue', edgecolor='black')

        plt.xlabel("Quantized value (0–65535)")
        plt.ylabel("Frequency")
        plt.title("Quantization Distribution")
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        file_name = "qvec_distribution_uint16_" + sender_loc + "_" + str(sync_interval) + ".png"
        plt.savefig(file_name, dpi=1500, bbox_inches='tight')

        plt.show()           

    sync_interval += 1

def quantize_minmax_uint8(vector, tensor_datatype):
    vector = np.asarray(vector, dtype=tensor_datatype)
    min_val = vector.min()
    max_val = vector.max()

    scale = 255.0 / (max_val - min_val) if max_val != min_val else 1.0
    quantized = np.round((vector - min_val) * scale).astype(np.uint8)
    
    return quantized, min_val, max_val

def dequantize_minmax_uint8(quantized, min_val, max_val, tensor_datatype):
    scale = (max_val - min_val) / 255.0 if max_val != min_val else 1.0
    return quantized.astype(tensor_datatype) * scale + min_val

def quantize_minmax_uint16(vector, tensor_datatype):
    vector = np.asarray(vector, dtype=tensor_datatype)
    min_val = vector.min()
    max_val = vector.max()

    scale = 65535.0 / (max_val - min_val) if max_val != min_val else 1.0
    quantized = np.round((vector - min_val) * scale).astype(np.uint16)

    return quantized, min_val, max_val

def dequantize_minmax_uint16(quantized, min_val, max_val, tensor_datatype):
    scale = (max_val - min_val) / 65535.0 if max_val != min_val else 1.0
    dequantized = quantized.astype(tensor_datatype) * scale + min_val
    return dequantized

def quantization_worker(self, tensor_list):

    if self.quantization_mode == "minmax_uint8":
        quantization_datatype = np.uint8
    elif self.quantization_mode == "minmax_uint16":
        quantization_datatype = np.uint16

    concatenated_tensor_list = np.array([], dtype=np.float32)
    tensor_shapes = []
    for i, tensor in enumerate(tensor_list):
        tensor = tensor.cpu().numpy()
        tensor_shapes.append(np.array(tensor.shape))
        concatenated_tensor_list = np.concatenate((concatenated_tensor_list, tensor.flatten()))

    if self.quantization_mode == "minmax_uint8":
        qvec, min_val, max_val = quantize_minmax_uint8(concatenated_tensor_list, concatenated_tensor_list.dtype)
    else:
        qvec, min_val, max_val = quantize_minmax_uint16(concatenated_tensor_list, concatenated_tensor_list.dtype)   
    
    return qvec, tensor_shapes, min_val, max_val

def dequantization_parameter_server(self, data, quantized_vector):

    tensor_shapes     = data['tensor_shapes'].tolist() 
    min_val           = float(data['min_val'])
    max_val           = float(data['max_val'])    

    if self.quantization_mode == "minmax_uint8":
        reconstructed = dequantize_minmax_uint8(quantized_vector, min_val, max_val, np.float32)
    elif self.quantization_mode == "minmax_uint16":
        reconstructed = dequantize_minmax_uint16(quantized_vector, min_val, max_val, np.float32)

    gradients_reconstructed = []
    global_index = 0


    for shape in tensor_shapes:
        numel = np.prod(shape)
        start_index = global_index
        end_index = global_index + numel

        flat_slice = reconstructed[start_index:end_index]
        tensor = torch.from_numpy(flat_slice.copy()).view(tuple(shape))

        gradients_reconstructed.append(tensor)
        global_index += numel
    
    return gradients_reconstructed

def flatten_state_dict(state_dict):
    flat_arrays = []
    metadata = []

    for key, tensor in state_dict.items():
        tensor_np = tensor.cpu().numpy().flatten() 
        flat_arrays.append(tensor_np)
        metadata.append((key, tensor.shape, tensor_np.size))

    flat_vector = np.concatenate(flat_arrays)

    return flat_vector, metadata


def reconstruct_state_dict(flat_vector, metadata, dtype=np.float32, device='cpu'):
    state_dict = OrderedDict()
    offset = 0

    for key, shape, numel in metadata:
        flat_slice = flat_vector[offset:offset + numel]
        tensor = torch.from_numpy(flat_slice.astype(dtype)).view(shape).to(device)
        state_dict[key] = tensor
        offset += numel

    return state_dict

def quantization_parameter_server(self, ordered_dict):
    if self.quantization_mode == "minmax_uint8":
        quantization_datatype = np.uint8
    elif self.quantization_mode == "minmax_uint16":
        quantization_datatype = np.uint16

    flat_vector, tensor_shapes = flatten_state_dict(ordered_dict)

    if self.quantization_mode == "minmax_uint8":
        qvec, min_val, max_val = quantize_minmax_uint8(flat_vector, flat_vector.dtype)
    else:
        qvec, min_val, max_val = quantize_minmax_uint16(flat_vector, flat_vector.dtype)   
    
    return qvec, tensor_shapes, min_val, max_val

def dequantization_worker(self, data, quantized_vector):

    tensor_shapes     = data['tensor_shapes'].tolist()  
    min_val           = float(data['min_val'])
    max_val           = float(data['max_val'])   

    if self.quantization_mode == "minmax_uint8":
        reconstructed_qvec = dequantize_minmax_uint8(quantized_vector, min_val, max_val, np.float32)
    elif self.quantization_mode == "minmax_uint16":
        reconstructed_qvec = dequantize_minmax_uint16(quantized_vector, min_val, max_val, np.float32)

    reconstructed = reconstruct_state_dict(reconstructed_qvec, tensor_shapes)

    return reconstructed