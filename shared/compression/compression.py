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
not. The quantised values and the Huffman bytes are the branch's (``scripts/dev/compression_selftest.py``).

Wire format (issue #58 / #60, archive format ``gdlt-payload-2``): an ``np.savez`` archive of plain numeric arrays,
read with ``np.load(allow_pickle=False)``: ``header`` (UTF-8 JSON: format, kind, modes, min / max, the symbol count,
the tensor shapes, for a model state the names and the tied aliases, ``big_steps`` / ``model_version`` or
``version``, the Huffman bit count and segment size) and ``quantized_vector`` or, with Huffman coding,
``encoded_payload``, ``left`` / ``right`` / ``freq`` / ``symbol`` (the tree) and ``sync`` (the bit offset of every
segment, for the vectorised decoder). The decoder checks the arrays it expects, their types, and that the header's
shapes add up to the decoded symbols; anything else is a ``ValueError``. A model state sends every storage once: a
tied alias (GPT-2's ``lm_head.weight`` = ``transformer.wte.weight``) is listed by name and rebuilt as the same tensor
on the receiving side (before, it was quantised and sent twice, and the logged ratio counted it twice).

The branch printed its metrics to stdout on every round; here every encode / decode returns a
``CompressionStats`` and the caller logs one line (and fills the telemetry fields).
"""

from dataclasses import dataclass
import io
import json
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
    The denominator of ``CompressionStats.ratio`` on the client and of the PS ``comp_ratio``; for a model state the
    caller passes the tensors that own their storage (``split_aliases``), which is what is sent."""
    itemsize = torch.empty((), dtype=dtype).element_size()
    return sum(int(t.numel()) for t in tensors) * itemsize


def storage_key(tensor):
    """Two tensors with the same key are the same data (tied parameters, views of one storage)."""
    return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()),
            tensor.dtype)


def split_aliases(state_dict):
    """``(owners, aliases)``: the ``(name, tensor)`` pairs of a state dict whose data is not an earlier entry's, in
    order, and ``{alias: canonical}`` for the others (GPT-2's ``lm_head.weight`` -> ``transformer.wte.weight``)."""
    owners, aliases, first = [], {}, {}
    for name, tensor in state_dict.items():
        key = storage_key(tensor)
        if key in first:
            aliases[name] = first[key]
        else:
            first[key] = name
            owners.append((name, tensor))
    return owners, aliases


def cast_state(state_dict, dtype):
    """``{name: tensor.to(dtype)}`` that keeps tied aliases tied: every storage is converted once and its aliases
    share the result (``.to`` per entry made two tensors of GPT-2's tied embedding, sent twice by ``torch.save``;
    issue #58, F34)."""
    owners, aliases = split_aliases(state_dict)
    cast = {name: tensor.to(dtype) for name, tensor in owners}
    return {name: cast[aliases.get(name, name)] for name in state_dict}


ARCHIVE_FORMAT = "gdlt-payload-2"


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


def _header_array(header):
    return np.frombuffer(json.dumps(header, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)


def _shape_list(value, what):
    if not isinstance(value, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in value):
        raise ValueError(f"payload: bad shape of {what}: {value!r}")
    return tuple(value)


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
        """The archive arrays of the quantised vector and the header's ``huffman`` entry (None without Huffman)."""
        if not self.huffman:
            return {"quantized_vector": np.asarray(quantized_vector)}, None
        start_time = time.time()
        flat = quantized_vector.ravel()
        tree = hc.build_huffman_tree(flat)
        codebook = hc.generate_codes(tree)
        segment = hc.segment_size(flat.size)
        encoded, nbits, sync = hc.huffman_encode(flat, codebook, segment=segment)
        sync = sync.astype(np.uint32 if nbits < 2 ** 32 else np.uint64)
        left, right, freq, symbol = hc.serialize_tree(tree)
        stats.time_encode = time.time() - start_time
        stats.skew = float(skew_factor(self.quantization_mode, quantized_vector))
        stats.overhead_bytes += left.nbytes + right.nbytes + freq.nbytes + symbol.nbytes + sync.nbytes
        return (dict(encoded_payload=encoded, left=left, right=right, freq=freq, symbol=symbol, sync=sync),
                {"nbits": int(nbits), "segment": int(segment)})

    def _archive(self, stats, original_bytes, header, arrays):
        header = dict(header, format=ARCHIVE_FORMAT, mode=self.mode, quantization_mode=self.quantization_mode)
        header_array = _header_array(header)
        stats.overhead_bytes += header_array.nbytes
        buffer = io.BytesIO()
        np.savez(buffer, header=header_array, **arrays)
        stats.payload_bytes = buffer.getbuffer().nbytes
        stats.original_bytes = original_bytes
        return buffer

    def _open(self, buffer, kind, stats):
        """The header and the quantised vector of a received archive (seeked to 0), checked strictly."""
        stats.payload_bytes = buffer.getbuffer().nbytes
        try:
            data = np.load(buffer, allow_pickle=False)
            files = set(data.files)
            header = json.loads(bytes(data["header"]).decode("utf-8")) if "header" in files else None
        except Exception as e:
            raise ValueError(f"payload: not a compressed archive ({type(e).__name__}: {e})") from None
        if not isinstance(header, dict) or header.get("format") != ARCHIVE_FORMAT:
            raise ValueError(f"payload: archive format {header.get('format') if isinstance(header, dict) else None!r}, "
                             f"expected {ARCHIVE_FORMAT} (a sender of another version?)")
        if header.get("kind") != kind or header.get("mode") != self.mode \
                or header.get("quantization_mode") != self.quantization_mode:
            raise ValueError(f"payload: a {header.get('kind')} archive of {header.get('mode')} "
                             f"({header.get('quantization_mode')}), expected {kind} of {self.describe()}")
        count = header.get("count")
        lo, hi = header.get("min"), header.get("max")
        if not isinstance(count, int) or count < 0 or not all(isinstance(x, (int, float)) for x in (lo, hi)):
            raise ValueError("payload: bad count / min / max in the header")
        qdtype = qz.quantized_dtype(self.quantization_mode)
        expected = {"header"} | ({"encoded_payload", "left", "right", "freq", "symbol", "sync"} if self.huffman
                                 else {"quantized_vector"})
        if files != expected:
            raise ValueError(f"payload: arrays {sorted(files)}, expected {sorted(expected)}")
        try:
            if self.huffman:
                start_time = time.time()
                hf = header.get("huffman") or {}
                arrays = {k: data[k] for k in ("encoded_payload", "left", "right", "symbol", "sync")}
                for k, dtypes in (("encoded_payload", (np.uint8,)), ("left", (np.int32,)), ("right", (np.int32,)),
                                  ("symbol", (np.int32,)), ("sync", (np.uint32, np.uint64))):
                    if arrays[k].ndim != 1 or arrays[k].dtype not in [np.dtype(t) for t in dtypes]:
                        raise ValueError(f"payload: bad array {k} ({arrays[k].dtype}, {arrays[k].ndim}-d)")
                if not isinstance(hf.get("nbits"), int) or not isinstance(hf.get("segment"), int):
                    raise ValueError("payload: bad Huffman entry in the header")
                symbols = arrays["symbol"]
                if (symbols >= np.iinfo(qdtype).max + 1).any():
                    raise ValueError("payload: a Huffman symbol outside the quantisation range")
                quantized_vector = hc.huffman_decode_segments(
                    arrays["encoded_payload"], hf["nbits"], arrays["left"], arrays["right"], symbols, count,
                    arrays["sync"], hf["segment"], qdtype)
                stats.time_encode = time.time() - start_time
            else:
                quantized_vector = data["quantized_vector"]
                if quantized_vector.dtype != qdtype or quantized_vector.ndim != 1 or quantized_vector.size != count:
                    raise ValueError(f"payload: quantized_vector {quantized_vector.dtype} of {quantized_vector.size}, "
                                     f"expected {np.dtype(qdtype)} of {count}")
        except KeyError as e:
            raise ValueError(f"payload: missing array {e}") from None
        return header, quantized_vector

    @staticmethod
    def _check_total(shapes, count):
        total = sum(int(np.prod(s, dtype=np.int64)) for s in shapes)
        if total != count:
            raise ValueError(f"payload: the tensor shapes hold {total} values, the archive {count}")

    # ---- client -> PS: gradients
    def encode_gradients(self, grads, big_steps, model_version, dtype=torch.float32):
        """Returns (BytesIO archive, CompressionStats). ``grads`` is the list of tensors of the sync payload."""
        stats = self._stats()
        original = raw_tensor_bytes(grads, dtype)   # the uncompressed size, for the ratio

        grads_payload = [g.to(dtype) for g in grads]
        start_time = time.time()
        quantized_vector, tensor_shapes, min_val, max_val = qz.quantize_tensor_list(self.quantization_mode, grads_payload)
        stats.time_quant = time.time() - start_time
        arrays, huffman = self._compress_vector(quantized_vector, stats)
        header = {"kind": "gradients", "count": int(quantized_vector.size), "min": float(min_val),
                  "max": float(max_val), "shapes": [list(s) for s in tensor_shapes], "big_steps": int(big_steps),
                  "model_version": int(model_version), "huffman": huffman}
        return self._archive(stats, original, header, arrays), stats

    def decode_gradients(self, buffer):
        """Returns (grads, big_steps, model_version, CompressionStats) from a received archive (seeked to 0)."""
        stats = self._stats()
        header, quantized_vector = self._open(buffer, "gradients", stats)
        shapes = [_shape_list(s, f"gradient {i}") for i, s in enumerate(header.get("shapes") or [])]
        self._check_total(shapes, header["count"])
        if not isinstance(header.get("big_steps"), int) or not isinstance(header.get("model_version"), int):
            raise ValueError("payload: bad big_steps / model_version in the header")
        start_time = time.time()
        grads = qz.dequantize_tensor_list(self.quantization_mode, quantized_vector, shapes, header["min"], header["max"])
        stats.time_quant = time.time() - start_time
        return grads, header["big_steps"], header["model_version"], stats

    # ---- PS -> client: model state
    def encode_state(self, state_dict, version, dtype=torch.float32):
        """Returns (BytesIO archive, CompressionStats) for the full model state; every storage is sent once."""
        stats = self._stats()
        owners, aliases = split_aliases(state_dict)
        original = raw_tensor_bytes([t for _, t in owners], dtype)   # the uncompressed size, for the ratio

        start_time = time.time()
        quantized_vector, min_val, max_val = qz.quantize_tensors(self.quantization_mode, [t for _, t in owners])
        stats.time_quant = time.time() - start_time
        arrays, huffman = self._compress_vector(quantized_vector, stats)
        header = {"kind": "state", "count": int(quantized_vector.size), "min": float(min_val), "max": float(max_val),
                  "keys": list(state_dict), "tensors": [[name, list(t.shape)] for name, t in owners],
                  "aliases": aliases, "version": int(version), "huffman": huffman}
        return self._archive(stats, original, header, arrays), stats

    def decode_state(self, buffer, dtype=torch.float32):
        """Returns (state dict, version, CompressionStats) from a received archive (seeked to 0); a tied alias is the
        same tensor as its canonical entry."""
        stats = self._stats()
        header, quantized_vector = self._open(buffer, "state", stats)
        tensors, keys, aliases = header.get("tensors"), header.get("keys"), header.get("aliases")
        if not isinstance(tensors, list) or not isinstance(keys, list) or not isinstance(aliases, dict) \
                or not all(isinstance(t, list) and len(t) == 2 and isinstance(t[0], str) for t in tensors):
            raise ValueError("payload: bad tensors / keys / aliases in the header")
        names = [t[0] for t in tensors]
        shapes = [_shape_list(t[1], t[0]) for t in tensors]
        self._check_total(shapes, header["count"])
        if sorted(keys) != sorted(set(names) | set(aliases)) or len(set(keys)) != len(keys) \
                or any(c not in names for c in aliases.values()) or not isinstance(header.get("version"), int):
            raise ValueError("payload: the header's keys, tensors and aliases do not match")
        start_time = time.time()
        owned = dict(zip(names, qz.dequantize_tensors(self.quantization_mode, quantized_vector, shapes,
                                                      header["min"], header["max"])))
        stats.time_quant = time.time() - start_time
        state = {k: owned[aliases.get(k, k)] for k in keys}
        updated_params = {k: v.to(dtype) for k, v in state.items()}
        return updated_params, header["version"], stats
