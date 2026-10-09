"""Huffman coding of the quantised vector (from network_compression/huffman_coding.py).

Same tree, same codes and the same bytes on the wire as the branch, without the ``bitarray`` dependency:

* the tree is built from the symbol counts in first-occurrence order (what ``collections.Counter`` gives the
  branch) with the same ``heapq`` merging, so ties resolve the same way;
* code of a symbol = its path from the root, ``0`` left / ``1`` right;
* the encoded payload is the concatenated code bits packed big-endian with zero padding (``bitarray.tobytes()``
  of the default big-endian ``bitarray``), plus the number of valid bits;
* the tree travels as four arrays (``serialize_tree``, BFS order, root at index 0).

Encoding is vectorised with numpy (codes up to 63 bits; longer codes fall back to a Python loop); decoding
walks the tree bit by bit like the branch.
"""

from collections import deque
import heapq

import numpy as np


class Node:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def symbol_counts(data):
    """(symbols, counts) in first-occurrence order, as ``collections.Counter(data).items()`` yields them."""
    data = np.asarray(data).ravel()
    symbols, first_index, counts = np.unique(data, return_index=True, return_counts=True)
    order = np.argsort(first_index, kind="stable")
    return symbols[order], counts[order]


def build_huffman_tree(data):
    symbols, counts = symbol_counts(data)
    heap = [Node(freq=int(c), symbol=int(s)) for s, c in zip(symbols, counts)]
    heapq.heapify(heap)

    while len(heap) > 1:
        n1 = heapq.heappop(heap)
        n2 = heapq.heappop(heap)
        merged = Node(n1.freq + n2.freq, left=n1, right=n2)
        heapq.heappush(heap, merged)

    return heap[0]


def generate_codes(root):
    """{symbol: (code as int, length in bits)}; the code is the path from the root (0 left, 1 right)."""
    codebook = {}
    stack = [(root, 0, 0)]
    while stack:
        node, code, length = stack.pop()
        if node.symbol is not None:
            codebook[node.symbol] = (code, length)
        else:
            stack.append((node.right, (code << 1) | 1, length + 1))
            stack.append((node.left, code << 1, length + 1))
    return codebook


def huffman_encode(data, codebook):
    """Encode the symbols; returns (packed bytes as a uint8 array, number of valid bits)."""
    data = np.asarray(data).ravel()
    if data.size == 0:
        return np.zeros(0, dtype=np.uint8), 0
    max_symbol = int(data.max())
    lengths_lut = np.zeros(max_symbol + 1, dtype=np.int64)
    max_len = max(length for _, length in codebook.values())

    if max_len <= 63:
        codes_lut = np.zeros(max_symbol + 1, dtype=np.uint64)
        for symbol, (code, length) in codebook.items():
            if symbol <= max_symbol:
                codes_lut[symbol] = code
                lengths_lut[symbol] = length
        idx = data.astype(np.int64)
        lengths = lengths_lut[idx]
        codes = codes_lut[idx]
        nbits = int(lengths.sum())
        bits = np.zeros(nbits, dtype=np.uint8)
        starts = np.cumsum(lengths) - lengths
        for j in range(max_len):
            sel = lengths > j
            if not sel.any():
                break
            shift = (lengths[sel] - 1 - j).astype(np.uint64)
            bits[starts[sel] + j] = ((codes[sel] >> shift) & np.uint64(1)).astype(np.uint8)
    else:
        pieces = []
        for symbol in data.tolist():
            code, length = codebook[symbol]
            pieces.append(format(code, f"0{length}b") if length else "")
        joined = "".join(pieces)
        nbits = len(joined)
        bits = np.frombuffer(joined.encode("ascii"), dtype=np.uint8) - ord("0")

    return np.packbits(bits), nbits


def huffman_decode(encoded_payload, encoded_length, tree):
    """Decode ``encoded_length`` bits of the packed payload by walking the tree (as the branch does)."""
    bits = np.unpackbits(np.asarray(encoded_payload, dtype=np.uint8))[:encoded_length].tolist()
    decoded = []
    append = decoded.append
    node = tree
    for bit in bits:
        node = node.left if bit == 0 else node.right
        if node.symbol is not None:
            append(node.symbol)
            node = tree
    return decoded


def serialize_tree(root):
    # BFS to assign stable indices
    nodes, index = [], {}
    q = deque([root])
    while q:
        n = q.popleft()
        if n not in index:
            index[n] = len(nodes)
            nodes.append(n)
            if n.left:  q.append(n.left)
            if n.right: q.append(n.right)

    N = len(nodes)
    left = np.full(N, -1, dtype=np.int32)
    right = np.full(N, -1, dtype=np.int32)
    freq = np.empty(N, dtype=np.int64)

    symbol = np.full(N, -1, dtype=np.int32)

    for n, i in index.items():
        freq[i] = n.freq
        if n.symbol is not None:
            symbol[i] = int(n.symbol)
        if n.left is not None:  left[i] = index[n.left]
        if n.right is not None: right[i] = index[n.right]

    return left, right, freq, symbol  # BFS from the root: the root is index 0


def deserialize_tree(left, right, freq, symbol, root_idx=0):
    N = len(freq)
    nodes = [Node(freq=int(freq[i]),
                  symbol=None if symbol[i] == -1 else int(symbol[i]))
             for i in range(N)]
    for i in range(N):
        li, ri = int(left[i]), int(right[i])
        nodes[i].left = None if li == -1 else nodes[li]
        nodes[i].right = None if ri == -1 else nodes[ri]
    return nodes[int(root_idx)]
