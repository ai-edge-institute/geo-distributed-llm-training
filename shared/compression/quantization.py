"""Min-max quantisation of a flat float32 vector to uint8 / uint16 (from network_compression/quantization.py).

The arithmetic is the branch's, unchanged (same numpy expressions, so the same quantised values):
``q = round((v - min) * (2^b - 1) / (max - min))``, ``v' = q * (max - min) / (2^b - 1) + min``; the
dequantisation error of every element is at most half a step, ``(max - min) / (2^b - 1) / 2`` (plus float32
rounding). Gradients travel as a list of shapes, model states as ``(key, shape, numel)`` metadata.

Dropped from the branch: ``quantized_vector_analysis`` (matplotlib histograms of the quantised values, never
called) and the ``self`` argument (the functions take the quantisation mode).
"""

from collections import OrderedDict

import numpy as np
import torch

QUANTIZATION_MODES = ("minmax_uint8", "minmax_uint16")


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


def _quantize(quantization_mode, vector):
    if quantization_mode == "minmax_uint8":
        return quantize_minmax_uint8(vector, vector.dtype)
    return quantize_minmax_uint16(vector, vector.dtype)


def _dequantize(quantization_mode, quantized_vector, min_val, max_val):
    if quantization_mode == "minmax_uint8":
        return dequantize_minmax_uint8(quantized_vector, min_val, max_val, np.float32)
    elif quantization_mode == "minmax_uint16":
        return dequantize_minmax_uint16(quantized_vector, min_val, max_val, np.float32)
    raise ValueError(f"unknown quantization mode {quantization_mode!r}")


def quantized_dtype(quantization_mode):
    if quantization_mode == "minmax_uint8":
        return np.uint8
    elif quantization_mode == "minmax_uint16":
        return np.uint16
    raise ValueError(f"unknown quantization mode {quantization_mode!r}")


# ---- gradients (client -> PS): a list of tensors

def quantize_tensor_list(quantization_mode, tensor_list):
    """Concatenate the tensors (float32, CPU) and quantise them with one min/max (the branch's quantization_worker)."""
    concatenated_tensor_list = np.array([], dtype=np.float32)
    tensor_shapes = []
    for i, tensor in enumerate(tensor_list):
        tensor = tensor.cpu().numpy()
        tensor_shapes.append(np.array(tensor.shape))
        concatenated_tensor_list = np.concatenate((concatenated_tensor_list, tensor.flatten()))

    qvec, min_val, max_val = _quantize(quantization_mode, concatenated_tensor_list)
    return qvec, tensor_shapes, min_val, max_val


def dequantize_tensor_list(quantization_mode, data, quantized_vector):
    """Inverse of quantize_tensor_list from the received arrays (the branch's dequantization_parameter_server)."""
    tensor_shapes = data['tensor_shapes'].tolist()
    min_val = float(data['min_val'])
    max_val = float(data['max_val'])

    reconstructed = _dequantize(quantization_mode, quantized_vector, min_val, max_val)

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


# ---- model state (PS -> client): an ordered dict of tensors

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


def quantize_state_dict(quantization_mode, ordered_dict):
    """Flatten the state and quantise it with one min/max (the branch's quantization_parameter_server)."""
    flat_vector, tensor_shapes = flatten_state_dict(ordered_dict)
    qvec, min_val, max_val = _quantize(quantization_mode, flat_vector)
    return qvec, tensor_shapes, min_val, max_val


def dequantize_state_dict(quantization_mode, data, quantized_vector):
    """Inverse of quantize_state_dict (the branch's dequantization_worker)."""
    tensor_shapes = data['tensor_shapes'].tolist()
    min_val = float(data['min_val'])
    max_val = float(data['max_val'])

    reconstructed_qvec = _dequantize(quantization_mode, quantized_vector, min_val, max_val)
    return reconstruct_state_dict(reconstructed_qvec, tensor_shapes)
