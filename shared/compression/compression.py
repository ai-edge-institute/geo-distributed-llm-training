"""Payload codec for the client <-> parameter-server exchange (from network_compression/compression.py and the
compressed paths of CommOpt-multi-ps in client/parameter_client.py and server/parameter_server.py).

Modes (``--payload_compression``, client and PS must agree):

=================  =============================================================================================
``off``            default: the ``torch.save`` payloads of before; nothing here is used
``quant``          min-max quantisation of all gradients (client -> PS) or of the whole model state
                   (PS -> client) with one min/max to ``--quantization_mode`` minmax_uint8 | minmax_uint16
``quant_huffman``  ``quant`` followed by Huffman coding of the quantised vector
=================  =============================================================================================

Only the per-round gradient upload (``ReceiveGradients``) and the updated-parameter download
(``SendUpdatedParameters``) are compressed; the initial model, the restore path and the multi-PS all-reduce are
not. The wire format is the branch's ``np.savez`` archive (keys ``quantized_vector`` or ``encoded_payload`` /
``encoded_length`` / ``left`` / ``right`` / ``freq`` / ``symbol`` / ``root_idx``, plus ``tensor_shapes``,
``min_val``, ``max_val`` and ``big_steps`` / ``model_version`` or ``version``), so the archives are the same bytes.

The branch printed its metrics to stdout on every round; here every encode / decode returns a
``CompressionStats`` and the caller logs one line (and fills the telemetry fields).
"""

from dataclasses import dataclass
import io
import time

import numpy as np
import torch

from shared.compression import huffman_coding as hc
from shared.compression import quantization as qz
from shared.compression.quantization import QUANTIZATION_MODES

PAYLOAD_COMPRESSION_MODES = ("off", "quant", "quant_huffman")


def skew_factor(quantization_mode, array):
    """Herfindahl index of the quantised values normalised so that a uniform histogram gives 1."""
    if quantization_mode == "minmax_uint8":
        buckets = 256
    elif quantization_mode == "minmax_uint16":
        buckets = 65536

    counts = np.bincount(array, minlength=buckets).astype(np.float64)
    p = counts / counts.sum()
    hhi = (p**2).sum()         # Herfindahl index
    skew = hhi / (1/buckets)     # normalize so uniform=1
    return skew


def raw_tensor_bytes(tensors, dtype):
    """Uncompressed size of a payload: the tensors' elements at the wire dtype (``numel * element_size``).
    The denominator of ``CompressionStats.ratio`` on the client and of the PS ``comp_ratio``."""
    itemsize = torch.empty((), dtype=dtype).element_size()
    return sum(int(t.numel()) for t in tensors) * itemsize


@dataclass
class CompressionStats:
    """Metrics of one encode (``original_bytes`` > 0) or decode (``original_bytes`` == 0).

    Times are seconds; -1.0 where the step does not apply (no Huffman stage, or not measured on this side).
    ``skew`` is computed with Huffman coding only (as on the branch), else -1.0. ``original_bytes`` is the raw
    tensor size of the payload (``raw_tensor_bytes``), not the size of a ``torch.save`` archive."""

    mode: str
    quantization_mode: str
    payload_bytes: int = 0
    original_bytes: int = 0
    overhead_bytes: int = 0
    time_quant: float = -1.0
    time_encode: float = -1.0
    skew: float = -1.0

    @property
    def ratio(self):
        """compressed payload / raw tensor bytes (``numel * element_size`` at the wire dtype); the PS computes
        its ``comp_ratio`` the same way. Before P7.3 the denominator was the ``torch.save`` payload size."""
        return self.payload_bytes / self.original_bytes if self.original_bytes else -1.0

    @property
    def payload_mb(self):
        return self.payload_bytes / 1024 / 1024

    @property
    def overhead_pct(self):
        return self.overhead_bytes / self.payload_bytes * 100 if self.payload_bytes else -1.0

    def encode_line(self, what):
        """One log line for an encode, e.g. what='gradients' or 'parameters'."""
        line = (f"Payload compression ({self.mode}, {self.quantization_mode}) of {what}: "
                f"{self.payload_mb:.4f} MB, {self.original_bytes / 1024 / 1024:.4f} MB uncompressed, "
                f"ratio {self.ratio:.6f}, overhead {self.overhead_pct:.4f} %, "
                f"quantisation {self.time_quant:.6f} s")
        if self.time_encode >= 0:
            line += f", Huffman encoding {self.time_encode:.6f} s, skew factor {self.skew:.6f}"
        return line

    def decode_line(self, what):
        line = (f"Payload decompression ({self.mode}, {self.quantization_mode}) of {what}: "
                f"{self.payload_mb:.4f} MB, dequantisation {self.time_quant:.6f} s")
        if self.time_encode >= 0:
            line += f", Huffman decoding {self.time_encode:.6f} s"
        return line


class PayloadCodec:
    """Encodes and decodes the per-round payloads for one ``--payload_compression`` / ``--quantization_mode``."""

    def __init__(self, mode="off", quantization_mode="minmax_uint16"):
        if mode not in PAYLOAD_COMPRESSION_MODES:
            raise ValueError(f"payload_compression must be one of {PAYLOAD_COMPRESSION_MODES}, got {mode!r}")
        if quantization_mode not in QUANTIZATION_MODES:
            raise ValueError(f"quantization_mode must be one of {QUANTIZATION_MODES}, got {quantization_mode!r}")
        self.mode = mode
        self.quantization_mode = quantization_mode

    @property
    def enabled(self):
        return self.mode != "off"

    @property
    def huffman(self):
        return self.mode == "quant_huffman"

    def describe(self):
        return self.mode if not self.enabled else f"{self.mode} ({self.quantization_mode})"

    # ---- shared steps
    def _stats(self):
        return CompressionStats(mode=self.mode, quantization_mode=self.quantization_mode)

    def _compress_vector(self, quantized_vector, stats):
        """Huffman stage (quant_huffman only): the archive fields that replace ``quantized_vector``."""
        if not self.huffman:
            return {"quantized_vector": np.asarray(quantized_vector)}
        start_time = time.time()
        tree = hc.build_huffman_tree(quantized_vector.flatten())
        codebook = hc.generate_codes(tree)
        encoded, encoded_length = hc.huffman_encode(quantized_vector.flatten(), codebook)
        left, right, freq, symbol = hc.serialize_tree(tree)
        stats.time_encode = time.time() - start_time
        stats.skew = float(skew_factor(self.quantization_mode, quantized_vector))
        stats.overhead_bytes += left.nbytes + right.nbytes + freq.nbytes + symbol.nbytes
        return dict(encoded_payload=encoded, encoded_length=encoded_length,
                    left=left, right=right, freq=freq, symbol=symbol, root_idx=np.int32(0))

    def _quantized_vector(self, data, stats):
        """The quantised vector of a received archive (Huffman-decoded first with quant_huffman)."""
        if self.huffman:
            start_time = time.time()
            tree = hc.deserialize_tree(data["left"], data["right"], data["freq"], data["symbol"], data["root_idx"])
            decoded = hc.huffman_decode(data["encoded_payload"], int(data["encoded_length"]), tree)
            stats.time_encode = time.time() - start_time
            quantized_vector = decoded
        else:
            quantized_vector = data["quantized_vector"]
        return np.array(quantized_vector, dtype=qz.quantized_dtype(self.quantization_mode))

    def _archive(self, stats, original_bytes, **fields):
        buffer = io.BytesIO()
        np.savez(buffer, **fields)
        stats.payload_bytes = buffer.getbuffer().nbytes
        stats.original_bytes = original_bytes
        return buffer

    # ---- client -> PS: gradients
    def encode_gradients(self, grads, big_steps, model_version, dtype=torch.float32):
        """Returns (BytesIO archive, CompressionStats). ``grads`` is the list of tensors of the sync payload."""
        stats = self._stats()
        original = raw_tensor_bytes(grads, dtype)   # the uncompressed size, for the ratio

        grads_payload = [g.to(dtype) for g in grads]
        start_time = time.time()
        quantized_vector, tensor_shapes, min_val, max_val = qz.quantize_tensor_list(self.quantization_mode, grads_payload)
        stats.time_quant = time.time() - start_time
        stats.overhead_bytes = (np.asarray(tensor_shapes, dtype=object).nbytes + np.asarray(min_val).nbytes
                                + np.asarray(max_val).nbytes)
        vector_fields = self._compress_vector(quantized_vector, stats)
        buffer = self._archive(stats, original, **vector_fields,
                               tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                               min_val=np.asarray(min_val),
                               max_val=np.asarray(max_val),
                               big_steps=big_steps,
                               model_version=model_version)
        return buffer, stats

    def decode_gradients(self, buffer):
        """Returns (grads, big_steps, model_version, CompressionStats) from a received archive (seeked to 0)."""
        stats = self._stats()
        stats.payload_bytes = buffer.getbuffer().nbytes
        data = np.load(buffer, allow_pickle=True)
        quantized_vector = self._quantized_vector(data, stats)
        start_time = time.time()
        grads = qz.dequantize_tensor_list(self.quantization_mode, data, quantized_vector)
        stats.time_quant = time.time() - start_time
        return grads, int(data['big_steps']), int(data['model_version']), stats

    # ---- PS -> client: model state
    def encode_state(self, state_dict, version, dtype=torch.float32):
        """Returns (BytesIO archive, CompressionStats) for the full model state."""
        stats = self._stats()
        original = raw_tensor_bytes(state_dict.values(), dtype)   # the uncompressed size, for the ratio

        start_time = time.time()
        quantized_vector, tensor_shapes, min_val, max_val = qz.quantize_state_dict(self.quantization_mode, state_dict)
        stats.time_quant = time.time() - start_time
        stats.overhead_bytes = (np.asarray(tensor_shapes, dtype=object).nbytes + np.asarray(min_val).nbytes
                                + np.asarray(max_val).nbytes)
        vector_fields = self._compress_vector(quantized_vector, stats)
        buffer = self._archive(stats, original, **vector_fields,
                               tensor_shapes=np.asarray(tensor_shapes, dtype=object),
                               min_val=np.asarray(min_val),
                               max_val=np.asarray(max_val),
                               version=version)
        return buffer, stats

    def decode_state(self, buffer, dtype=torch.float32):
        """Returns (state dict, version, CompressionStats) from a received archive (seeked to 0)."""
        stats = self._stats()
        stats.payload_bytes = buffer.getbuffer().nbytes
        data = np.load(buffer, allow_pickle=True)
        quantized_vector = self._quantized_vector(data, stats)
        start_time = time.time()
        state = qz.dequantize_state_dict(self.quantization_mode, data, quantized_vector)
        stats.time_quant = time.time() - start_time
        updated_params = {k: v.to(dtype) for k, v in state.items()}
        return updated_params, int(data['version']), stats
