"""Min-max quantisation of a flat float32 vector to uint8 / uint16 (from network_compression/quantization.py).

The arithmetic is the branch's, unchanged (same numpy expressions, so the same quantised values):
``q = round((v - min) * (2^b - 1) / (max - min))``, ``v' = q * (max - min) / (2^b - 1) + min``; the
dequantisation error of every element is at most half a step, ``(max - min) / (2^b - 1) / 2`` (plus float32
rounding). Gradients travel as a list of shapes, model states as ``(key, shape)`` metadata of the tensors that own
their storage (a tied alias, GPT-2's ``lm_head.weight``, is sent once; ``shared/compression/compression.py``).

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
    """Concatenate the tensors (float32, CPU) and quantise them with one min/max (the branch's quantization_worker).
    One concatenation of all tensors (the branch grew the vector tensor by tensor, about 12e9 element copies for a
    GPT-2 upload; issue #58, F35): the same vector. Returns (quantised vector, shapes, min, max)."""
    tensor_shapes = [tuple(int(d) for d in tensor.shape) for tensor in tensor_list]
    flat = [tensor.cpu().numpy().ravel() for tensor in tensor_list]
    concatenated = np.concatenate(flat) if flat else np.zeros(0, dtype=np.float32)
    qvec, min_val, max_val = _quantize(quantization_mode, concatenated)
    return qvec, tensor_shapes, min_val, max_val


def _split(reconstructed, shapes):
    """The float32 tensors of ``shapes`` cut from the dequantised vector (each one its own copy)."""
    tensors, offset = [], 0
    for shape in shapes:
        numel = int(np.prod(shape, dtype=np.int64))
        tensors.append(torch.from_numpy(reconstructed[offset:offset + numel].copy()).view(tuple(shape)))
        offset += numel
    return tensors


def dequantize_tensor_list(quantization_mode, quantized_vector, tensor_shapes, min_val, max_val):
    """Inverse of quantize_tensor_list (the branch's dequantization_parameter_server): float32 tensors."""
    reconstructed = _dequantize(quantization_mode, quantized_vector, float(min_val), float(max_val))
    return _split(reconstructed, tensor_shapes)


# ---- model state (PS -> client): the tensors of a state dict that own their storage

def quantize_tensors(quantization_mode, tensors):
    """Flatten the tensors (float32, CPU) and quantise them with one min/max (the branch's
    quantization_parameter_server over the state dict). Returns (quantised vector, min, max)."""
    flat = [tensor.cpu().numpy().ravel() for tensor in tensors]
    flat_vector = np.concatenate(flat) if flat else np.zeros(0, dtype=np.float32)
    return _quantize(quantization_mode, flat_vector)


def dequantize_tensors(quantization_mode, quantized_vector, shapes, min_val, max_val):
    """Inverse of quantize_tensors (the branch's dequantization_worker): float32 tensors of ``shapes``."""
    reconstructed = _dequantize(quantization_mode, quantized_vector, float(min_val), float(max_val))
    return _split(reconstructed, shapes)
