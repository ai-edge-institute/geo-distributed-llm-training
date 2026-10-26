#!/usr/bin/env python3
"""CPU self-test of shared/compression (payload codec of --payload_compression quant | quant_huffman).

Run from the repository root:  CUDA_VISIBLE_DEVICES="" python scripts/dev/compression_selftest.py [--original DIR]

Checks
  1. quant round trip of gradients and of a model state, minmax_uint8 and minmax_uint16: shapes, keys, scalars
     kept; every dequantised element within one quantisation step of the original, and within half a step plus
     the float32 rounding of the dequantisation (4 ulp of the largest magnitude);
     a model state sends the tied lm_head.weight once and decodes it as the same tensor as transformer.wte.weight;
  2. quant_huffman decodes to exactly the quant result (Huffman coding is lossless);
  3. Huffman wire format: encoded bytes, bit count and tree arrays equal those of an independent reference
     implementation of the CommOpt-multi-ps algorithm (Counter + heapq tree, path codes, big-endian packing); the
     vectorised segment decoder returns the symbols for several segment sizes, single-symbol data and codes longer
     than its 16-bit table;
  4. invalid modes are refused; the decoder refuses archives with pickled objects, other formats, other modes,
     missing arrays, a truncated Huffman payload and segment offsets that do not match the codes (a flipped bit
     that keeps the code boundaries is not detectable without a checksum; TCP and gRPC carry one);
  5. with --original DIR (a checkout of CommOpt-multi-ps, e.g. the golden-commopt worktree): the branch's own
     network_compression functions quantise the same tensors to the same values, and decode the same quantised
     values to the same tensors (bitarray and matplotlib are stubbed for the import only: the quant path never uses
     them).
Exit 0 when every check passes; prints one line per check.
"""

import argparse
from collections import Counter, OrderedDict
import heapq
import io
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from shared.compression import PayloadCodec  # noqa: E402
from shared.compression import huffman_coding as hc  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def make_grads(seed=4096):
    g = torch.Generator().manual_seed(seed)
    shapes = [(50304, 64), (256, 64), (64,), (64,), (192, 64), (192,), (64, 64), (64,), (256, 64), (256,), (64, 256)]
    return [torch.randn(*s, generator=g) * 1e-3 for s in shapes]


def make_state(seed=4097):
    g = torch.Generator().manual_seed(seed)
    st = OrderedDict()
    st["transformer.wte.weight"] = torch.randn(50304, 64, generator=g) * 0.02
    st["transformer.wpe.weight"] = torch.randn(256, 64, generator=g) * 0.02
    st["transformer.h.0.ln_1.weight"] = torch.ones(64)
    st["transformer.h.0.attn.c_attn.weight"] = torch.randn(192, 64, generator=g) * 0.02
    st["lm_head.weight"] = st["transformer.wte.weight"]
    return st


def step_of(lo, hi, qmode):
    return (hi - lo) / (255.0 if qmode == "minmax_uint8" else 65535.0)


def err_ok(err, lo, hi, step):
    """(within one step, within half a step + float32 rounding of q * scale + min)"""
    rounding = 4 * float(np.finfo(np.float32).eps) * max(abs(lo), abs(hi))
    return err <= step, err <= step / 2 + rounding


def roundtrip_checks():
    grads = make_grads()
    state = make_state()
    for qmode in ("minmax_uint8", "minmax_uint16"):
        codec = PayloadCodec("quant", qmode)
        buf, st = codec.encode_gradients(grads, 5, 3)
        buf.seek(0)
        out, big_steps, version, dst = codec.decode_gradients(buf)
        flat = torch.cat([x.flatten() for x in grads])
        lo, hi = flat.min().item(), flat.max().item()
        step = step_of(lo, hi, qmode)
        err = max((a - b).abs().max().item() for a, b in zip(grads, out))
        shapes_ok = [tuple(a.shape) for a in grads] == [tuple(b.shape) for b in out]
        e1, e2 = err_ok(err, lo, hi, step)
        check(f"gradients {qmode}: shapes, scalars, |err| <= step, <= step/2 + float32 rounding",
              shapes_ok and big_steps == 5 and version == 3 and e1 and e2,
              f"max|err| {err:.4e}, step {step:.4e}, step/2 {step / 2:.4e}, payload {st.payload_bytes} B, "
              f"ratio {st.ratio:.4f}, decoded {dst.payload_bytes} B")
        check(f"gradients {qmode}: decoded dtype float32", all(b.dtype == torch.float32 for b in out))

        buf, st = codec.encode_state(state, 7)
        buf.seek(0)
        out, version, dst = codec.decode_state(buf)
        flat = torch.cat([v.flatten() for v in state.values()])
        lo, hi = flat.min().item(), flat.max().item()
        step = step_of(lo, hi, qmode)
        err = max((state[k] - out[k]).abs().max().item() for k in state)
        e1, e2 = err_ok(err, lo, hi, step)
        check(f"state {qmode}: keys, shapes, version, |err| <= step, <= step/2 + float32 rounding",
              list(out) == list(state) and all(out[k].shape == state[k].shape for k in state) and version == 7
              and e1 and e2,
              f"max|err| {err:.4e}, step {step:.4e}, step/2 {step / 2:.4e}, payload {st.payload_bytes} B, "
              f"ratio {st.ratio:.4f}")
        unique = sum(v.numel() for k, v in state.items() if k != "lm_head.weight")
        itemsize = 1 if qmode == "minmax_uint8" else 2
        check(f"state {qmode}: the tied lm_head.weight is sent once and decoded as the same tensor",
              out["lm_head.weight"] is out["transformer.wte.weight"] and st.original_bytes == unique * 4
              and st.payload_bytes < unique * itemsize + 4096,
              f"payload {st.payload_bytes} B for {unique} unique values, raw {st.original_bytes} B")

        hcodec = PayloadCodec("quant_huffman", qmode)
        for what, enc, dec in (("gradients", lambda c: c.encode_gradients(grads, 5, 3), lambda c, b: c.decode_gradients(b)[0]),
                               ("state", lambda c: c.encode_state(state, 7), lambda c, b: list(c.decode_state(b)[0].values()))):
            qb, qs = enc(codec)
            hb, hs = enc(hcodec)
            qb.seek(0)
            hb.seek(0)
            q_out, h_out = dec(codec, qb), dec(hcodec, hb)
            same = all(torch.equal(a, b) for a, b in zip(q_out, h_out))
            check(f"{what} {qmode}: quant_huffman decodes to the quant result", same,
                  f"quant {qs.payload_bytes} B, quant_huffman {hs.payload_bytes} B (ratio {hs.ratio:.4f}, "
                  f"skew {hs.skew:.3f}, encode {hs.time_encode:.2f} s)")


# ---- reference: the CommOpt-multi-ps Huffman coder with strings instead of bitarray
class RNode:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq, self.symbol, self.left, self.right = freq, symbol, left, right

    def __lt__(self, other):
        return self.freq < other.freq


def ref_tree(data):
    heap = [RNode(freq=s, symbol=ch) for ch, s in Counter(data).items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        n1 = heapq.heappop(heap)
        n2 = heapq.heappop(heap)
        heapq.heappush(heap, RNode(n1.freq + n2.freq, left=n1, right=n2))
    return heap[0]


def ref_codes(node, prefix="", codebook=None):
    if codebook is None:
        codebook = {}
    if node.symbol is not None:
        codebook[node.symbol] = prefix
    else:
        ref_codes(node.left, prefix + "0", codebook)
        ref_codes(node.right, prefix + "1", codebook)
    return codebook


def ref_encode(data, codebook):
    bits = "".join(codebook[s] for s in data)
    padded = bits + "0" * (-len(bits) % 8)
    return bytes(int(padded[i:i + 8], 2) for i in range(0, len(padded), 8)), len(bits)


def huffman_reference_checks():
    rng = np.random.default_rng(4096)
    cases = {
        "skewed uint16": np.clip(np.round(rng.normal(32768, 300, 200_000)), 0, 65535).astype(np.uint16),
        "uniform uint8": rng.integers(0, 256, 100_000).astype(np.uint8),
        "two symbols": np.array([3, 3, 3, 9, 3, 9], dtype=np.uint16),
    }
    codec = PayloadCodec("quant", "minmax_uint16")
    buf, _ = codec.encode_gradients(make_grads(), 1, 0)
    buf.seek(0)
    cases["quantised gradients"] = np.load(buf, allow_pickle=False)["quantized_vector"]
    # codes longer than the decoder's 16-bit table: Fibonacci-like counts make a deep tree
    fib = [1, 1]
    while len(fib) < 26:
        fib.append(fib[-1] + fib[-2])
    cases["deep tree (26 symbols, codes up to 25 bits)"] = rng.permutation(
        np.repeat(np.arange(26, dtype=np.uint16), fib)).astype(np.uint16)
    cases["one symbol"] = np.full(1000, 7, dtype=np.uint8)
    for name, data in cases.items():
        ref_root = ref_tree(data.tolist())
        ref_bytes, ref_n = ref_encode(data.tolist(), ref_codes(ref_root))
        root = hc.build_huffman_tree(data)
        enc, n = hc.huffman_encode(data, hc.generate_codes(root))
        mine_tree = hc.serialize_tree(root)
        ref_tree_arrays = hc.serialize_tree(ref_root)  # same BFS serialisation, applied to the reference tree
        if root.symbol is None:
            dec = hc.huffman_decode(enc, n, hc.deserialize_tree(*mine_tree))
        else:   # a single symbol: empty codes, nothing for the bit-by-bit walk to decode
            dec = data.tolist() if n == 0 else []
        check(f"Huffman vs reference ({name}, {data.size} symbols)",
              enc.tobytes() == ref_bytes and n == ref_n
              and all(np.array_equal(a, b) for a, b in zip(mine_tree, ref_tree_arrays))
              and np.array_equal(np.asarray(dec, dtype=data.dtype), data),
              f"{n} bits, {len(ref_bytes)} bytes")
        left, right, _, symbol = mine_tree
        results = []
        for segment in (1, 7, 4096, data.size, data.size + 5):
            enc2, n2, sync = hc.huffman_encode(data, hc.generate_codes(root), segment=segment)
            out = hc.huffman_decode_segments(enc2, n2, left, right, symbol, data.size, sync, segment, data.dtype)
            results.append(enc2.tobytes() == enc.tobytes() and n2 == n and np.array_equal(out, data))
        check(f"segment decoder ({name}): segments of 1, 7, 4096, all, more than all", all(results), str(results))


def refusal_checks():
    """The decoder accepts only its own archive format: no pickled arrays, no other format or mode, no missing
    array, no corrupted Huffman payload."""
    grads = make_grads()
    hcodec = PayloadCodec("quant_huffman", "minmax_uint8")
    good, _ = hcodec.encode_gradients(grads, 5, 3)
    arrays = dict(np.load(io.BytesIO(good.getvalue()), allow_pickle=False))

    def refused(name, codec, fields):
        buf = io.BytesIO()
        np.savez(buf, **fields)
        buf.seek(0)
        try:
            codec.decode_gradients(buf)
            check(f"refuses {name}", False)
        except ValueError as e:
            check(f"refuses {name}", True, str(e)[:110])

    refused("an archive with a pickled object array", hcodec,
            dict(arrays, tensor_shapes=np.asarray([np.array([2, 3]), np.array([4])], dtype=object)))
    refused("a missing array", hcodec, {k: v for k, v in arrays.items() if k != "sync"})
    refused("another mode", PayloadCodec("quant_huffman", "minmax_uint16"), arrays)
    refused("a quant decoder for a quant_huffman archive", PayloadCodec("quant", "minmax_uint8"), arrays)
    refused("a truncated Huffman payload", hcodec, dict(arrays, encoded_payload=arrays["encoded_payload"][:-100]))
    shifted = arrays["sync"].copy()
    shifted[len(shifted) // 2] += 1
    refused("Huffman segment offsets that do not match the codes", hcodec, dict(arrays, sync=shifted))
    refused("a branch archive (format 1)", PayloadCodec("quant", "minmax_uint16"),
            {"quantized_vector": np.zeros(4, np.uint16), "min_val": np.float32(0), "max_val": np.float32(1)})


def invalid_mode_checks():
    for args in (("on", "minmax_uint16"), ("quant", "minmax_uint4"), ("True", "minmax_uint16")):
        try:
            PayloadCodec(*args)
            ok = False
        except ValueError:
            ok = True
        check(f"refuses PayloadCodec{args}", ok)


def original_checks(original_dir):
    for name in ("bitarray",):
        stub = types.ModuleType(name)
        stub.bitarray = lambda *a, **k: None   # evaluated once as a default argument; the quant path never uses it
        sys.modules[name] = stub
    mpl = types.ModuleType("matplotlib")
    mpl.pyplot = types.ModuleType("matplotlib.pyplot")
    mpl.cm = types.ModuleType("matplotlib.cm")
    sys.modules.update({"matplotlib": mpl, "matplotlib.pyplot": mpl.pyplot, "matplotlib.cm": mpl.cm})
    sys.path.insert(0, original_dir)
    import importlib
    oc = importlib.import_module("network_compression.compression")
    print(f"      original module: {oc.__file__}")
    import builtins
    real_print = builtins.print
    builtins.print = lambda *a, **k: None  # the branch prints metrics on every call
    try:
        grads = make_grads()
        state = make_state()
        for qmode in ("minmax_uint8", "minmax_uint16"):
            me = types.SimpleNamespace(quantization_mode=qmode, huffman_coding=False, dtype=torch.float32,
                                       model=types.SimpleNamespace(state_dict=lambda: state))
            codec = PayloadCodec("quant", qmode)
            # client side: same quantised vector, min, max
            *_, qv, shapes, lo, hi = oc.compression_worker(me, [g.to(torch.float32) for g in grads])
            buf, _ = codec.encode_gradients(grads, 5, 3)
            buf.seek(0)
            data = np.load(buf, allow_pickle=False)
            header = json.loads(bytes(data["header"]).decode())
            same_q = np.array_equal(qv, data["quantized_vector"]) and float(lo) == header["min"] and float(hi) == header["max"]
            # PS side: the branch decodes the same quantised values (its archive layout) to the same tensors
            branch = {"quantized_vector": data["quantized_vector"], "min_val": np.float32(header["min"]),
                      "max_val": np.float32(header["max"]),
                      "tensor_shapes": np.asarray([np.array(s) for s in header["shapes"]], dtype=object)}
            orig = oc.decompression_parameter_server(me, branch)
            buf.seek(0)
            mine, *_ = codec.decode_gradients(buf)
            same_g = all(torch.equal(a, b) for a, b in zip(orig, mine))
            # PS -> client: the same quantised values for every tensor that owns its storage (the branch quantised
            # the tied lm_head.weight a second time); the branch's client decodes them to the same tensors
            *_, sqv, sshapes, slo, shi = oc.compression_parameter_server(me)
            sbuf, _ = codec.encode_state(state, 7)
            sbuf.seek(0)
            sdata = np.load(sbuf, allow_pickle=False)
            sheader = json.loads(bytes(sdata["header"]).decode())
            offsets, off = {}, 0
            for key, shape, numel in sshapes:
                offsets[key] = (off, off + numel)
                off += numel
            branch_owned = np.concatenate([sqv[slice(*offsets[name])] for name, _ in sheader["tensors"]])
            same_sq = np.array_equal(branch_owned, sdata["quantized_vector"])
            orig_state = oc.decompression_worker(me, {"quantized_vector": sqv, "min_val": slo, "max_val": shi,
                                                      "tensor_shapes": np.asarray(sshapes, dtype=object)})
            sbuf.seek(0)
            mine_state, *_ = codec.decode_state(sbuf)
            same_s = list(orig_state) == list(mine_state) and all(torch.equal(orig_state[k], mine_state[k]) for k in mine_state)
            builtins.print = real_print
            check(f"original CommOpt code, {qmode}: same quantised gradients and state, same decoded tensors",
                  same_q and same_g and same_sq and same_s,
                  f"q {same_q}, grads {same_g}, state q {same_sq}, state {same_s}")
            builtins.print = lambda *a, **k: None
    finally:
        builtins.print = real_print


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", help="checkout of CommOpt-multi-ps (directory that contains network_compression/)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    roundtrip_checks()
    huffman_reference_checks()
    invalid_mode_checks()
    refusal_checks()
    if a.original:
        original_checks(a.original)
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
