"""Payload compression for the client <-> parameter-server exchange (from the CommOpt-multi-ps branch).

``--payload_compression off|quant|quant_huffman`` (client and PS, default ``off``) and
``--quantization_mode minmax_uint8|minmax_uint16`` select the codec; see ``compression.PayloadCodec``.
With ``off`` nothing in this package is used and the payloads are the ``torch.save`` dicts of before.
"""

from shared.compression.compression import (
    PAYLOAD_COMPRESSION_MODES,
    QUANTIZATION_MODES,
    CompressionStats,
    PayloadCodec,
    skew_factor,
)

__all__ = [
    "PAYLOAD_COMPRESSION_MODES",
    "QUANTIZATION_MODES",
    "CompressionStats",
    "PayloadCodec",
    "skew_factor",
]
