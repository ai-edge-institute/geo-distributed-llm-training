"""Huffman coding of the quantised vector (from network_compression/huffman_coding.py).

Same tree, same codes and the same bytes on the wire as the branch, without the ``bitarray`` dependency:

* the tree is built from the symbol counts in first-occurrence order (what ``collections.Counter`` gives the
  branch) with the same ``heapq`` merging, so ties resolve the same way;
* code of a symbol = its path from the root, ``0`` left / ``1`` right;
* the encoded payload is the concatenated code bits packed big-endian with zero padding (``bitarray.tobytes()``
  of the default big-endian ``bitarray``), plus the number of valid bits;
* the tree travels as four arrays (``serialize_tree``, BFS order, root at index 0).

Both directions are vectorised with numpy (issue #58, F57). ``huffman_encode`` packs the codes straight into 64-bit
words (codes of up to 64 bits), a chunk of symbols at a time; with ``segment`` it also returns the bit offset of every
``segment``-th symbol (``sync``). ``huffman_decode_segments`` decodes the segments between those offsets in lock step,
one symbol of every segment per numpy step, through a table of the first ``TABLE_BITS`` bits of the codes (the rare
longer codes walk the tree bit by bit from the table's node); it checks that every segment ends where the next one
starts and the last one at the payload's bit count. ``huffman_decode`` is the branch's bit-by-bit tree walk, kept as
the reference.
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


ENCODE_CHUNK = 1 << 23    # symbols per encoding step (bounds the temporary arrays to a few hundred MB)
TABLE_BITS = 16           # first bits of a code resolved by the decoding table; longer codes walk the tree


def segment_size(count):
    """Symbols per decoding segment for a payload of ``count`` symbols: at least 4096, and at most 32768 segments."""
    return max(4096, -(-int(count) // 32768))


def _code_tables(codebook, max_symbol):
    codes = np.zeros(max_symbol + 1, dtype=np.uint64)
    lengths = np.zeros(max_symbol + 1, dtype=np.int64)
    for symbol, (code, length) in codebook.items():
        if 0 <= symbol <= max_symbol:
            codes[symbol] = code
            lengths[symbol] = length
    return codes, lengths


def huffman_encode(data, codebook, segment=None):
    """Encode the symbols: ``(packed bytes as a uint8 array, number of valid bits)``, and with ``segment`` also the bit
    offset of every ``segment``-th symbol (int64 array: symbol 0, segment, 2 * segment, ...)."""
    data = np.asarray(data).ravel()
    n = data.size
    max_len = max((length for _, length in codebook.values()), default=0)
    if max_len > 64:
        raise ValueError(f"Huffman code of {max_len} bits: at most 64 are supported")
    if n == 0 or max_len == 0:   # nothing, or a single symbol (empty codes)
        packed, nbits = np.zeros(0, dtype=np.uint8), 0
        sync = np.zeros(-(-n // segment) if segment else 0, dtype=np.int64)
        return (packed, nbits, sync) if segment else (packed, nbits)
    codes_lut, lengths_lut = _code_tables(codebook, int(data.max()))
    nbits = 0
    for c0 in range(0, n, ENCODE_CHUNK):
        lengths = lengths_lut[data[c0:c0 + ENCODE_CHUNK]]
        if not lengths.all():
            raise ValueError("Huffman encoding: a symbol without a code")
        nbits += int(lengths.sum())
    words = np.zeros(nbits // 64 + 2, dtype=np.uint64)
    sync = [] if segment else None
    base = 0
    for c0 in range(0, n, ENCODE_CHUNK):
        chunk = data[c0:c0 + ENCODE_CHUNK]
        lengths = lengths_lut[chunk]
        ends = np.cumsum(lengths) + base
        starts = ends - lengths
        if segment:
            first = -(-c0 // segment) * segment
            sync.append(starts[np.arange(first, c0 + chunk.size, segment) - c0])
        codes = codes_lut[chunk]
        word = starts >> 6
        end_in_word = (starts & 63) + lengths
        fits = end_in_word <= 64
        # the part of every code in its first word (a code that crosses into the next word: its high bits)
        main = (codes << np.where(fits, 64 - end_in_word, 0).astype(np.uint64)) \
            >> np.where(fits, 0, end_in_word - 64).astype(np.uint64)
        first_of_word = np.concatenate(([0], np.flatnonzero(word[1:] != word[:-1]) + 1))
        # the codes of one word occupy disjoint bits: their sum is their bitwise or
        words[word[first_of_word]] |= np.add.reduceat(main, first_of_word)
        cross = np.flatnonzero(~fits)
        if cross.size:   # the low bits of a code that crosses a word boundary, at the top of the next word
            words[word[cross] + 1] |= codes[cross] << (128 - end_in_word[cross]).astype(np.uint64)
        base = int(ends[-1])
    packed = words.astype(">u8").view(np.uint8)[:(nbits + 7) // 8].copy()
    if segment:
        return packed, nbits, np.concatenate(sync).astype(np.int64)
    return packed, nbits


def _tree_depth(left, right, symbol):
    """Depth of the deepest leaf; ``ValueError`` for an array tree that is not a full binary tree rooted at 0."""
    n = len(symbol)
    if not (len(left) == len(right) == n) or n == 0:
        raise ValueError("Huffman tree: the left / right / symbol arrays differ in length or are empty")
    seen = np.zeros(n, dtype=bool)
    depth_max, stack = 0, [(0, 0)]
    while stack:
        node, depth = stack.pop()
        if not 0 <= node < n or seen[node] or depth > 64:
            raise ValueError("Huffman tree: a node index out of range, a cycle or a code longer than 64 bits")
        seen[node] = True
        if symbol[node] >= 0:
            if left[node] != -1 or right[node] != -1:
                raise ValueError("Huffman tree: a leaf with children")
            depth_max = max(depth_max, depth)
        else:
            stack.append((int(left[node]), depth + 1))
            stack.append((int(right[node]), depth + 1))
    if not seen.all():
        raise ValueError("Huffman tree: nodes that the root does not reach")
    return depth_max


def _decode_table(left, right, symbol, bits):
    """For every ``bits``-bit window: the symbol and the length of the code it starts with, or length 0 and the
    node reached after ``bits`` bits (the code is longer)."""
    size = 1 << bits
    t_symbol = np.zeros(size, dtype=np.int64)
    t_length = np.zeros(size, dtype=np.int64)
    t_node = np.zeros(size, dtype=np.int64)
    stack = [(0, 0, 0)]
    while stack:
        node, code, depth = stack.pop()
        if symbol[node] >= 0:
            lo, hi = code << (bits - depth), (code + 1) << (bits - depth)
            t_symbol[lo:hi] = symbol[node]
            t_length[lo:hi] = depth
        elif depth == bits:
            t_node[code] = node
        else:
            stack.append((int(right[node]), (code << 1) | 1, depth + 1))
            stack.append((int(left[node]), code << 1, depth + 1))
    return t_symbol, t_length, t_node


def huffman_decode_segments(encoded_payload, nbits, left, right, symbol, count, sync, segment, dtype):
    """Decode ``count`` symbols (as ``dtype``) from ``nbits`` bits of the packed payload; ``sync[s]`` is the bit offset
    of symbol ``s * segment`` (``huffman_encode(..., segment)``). ``ValueError`` when the payload does not decode
    exactly into ``count`` symbols along those offsets."""
    left, right, symbol = (np.asarray(a, dtype=np.int64) for a in (left, right, symbol))
    payload = np.asarray(encoded_payload, dtype=np.uint8).ravel()
    count, nbits, segment = int(count), int(nbits), int(segment)
    nseg = -(-count // segment) if count else 0
    sync = np.asarray(sync).astype(np.int64).ravel()
    if count < 0 or segment < 1 or nbits < 0 or nbits > 8 * payload.size or sync.size != nseg:
        raise ValueError(f"Huffman payload: inconsistent sizes ({count} symbols, {nbits} bits in {payload.size} "
                         f"bytes, {sync.size} offsets for segments of {segment})")
    depth = _tree_depth(left, right, symbol)
    if count == 0:
        return np.zeros(0, dtype=dtype)
    if depth == 0:   # a single symbol: every code is empty
        if nbits != 0 or (sync != 0).any():
            raise ValueError("Huffman payload: bits for a single-symbol tree")
        return np.full(count, symbol[0], dtype=dtype)
    if sync[0] != 0 or (np.diff(sync) <= 0).any() or sync[-1] >= nbits:
        raise ValueError("Huffman payload: segment offsets out of order or beyond the payload")
    bits = min(TABLE_BITS, depth)
    t_symbol, t_length, t_node = _decode_table(left, right, symbol, bits)
    has_long = bool((t_length == 0).any())
    padded = np.zeros(payload.size + 8, dtype=np.uint8)
    padded[:payload.size] = payload
    pos = sync.copy()
    first = np.arange(nseg, dtype=np.int64) * segment
    last_len = count - (nseg - 1) * segment
    out = np.empty(count, dtype=dtype)
    mask = (1 << bits) - 1
    for i in range(segment):
        active = nseg if i < last_len else nseg - 1
        if active == 0:
            break
        p = pos[:active]
        byte = p >> 3
        window = ((padded[byte].astype(np.int64) << 16) | (padded[byte + 1].astype(np.int64) << 8)
                  | padded[byte + 2].astype(np.int64))
        w = (window >> (24 - bits - (p & 7))) & mask
        sym = t_symbol[w]
        length = t_length[w]
        if has_long:
            longer = np.flatnonzero(length == 0)
            if longer.size:
                node = t_node[w[longer]]
                q = p[longer] + bits
                steps = np.full(longer.size, bits, dtype=np.int64)
                todo = np.arange(longer.size)
                for _ in range(64 - bits):
                    bit = (padded[q[todo] >> 3] >> (7 - (q[todo] & 7))) & 1
                    node[todo] = np.where(bit == 0, left[node[todo]], right[node[todo]])
                    q[todo] += 1
                    steps[todo] += 1
                    todo = todo[symbol[node[todo]] < 0]
                    if not todo.size:
                        break
                if todo.size:
                    raise ValueError("Huffman payload: a code longer than the tree")
                sym[longer] = symbol[node]
                length[longer] = steps
        out[first[:active] + i] = sym
        pos[:active] = p + length
    if not (np.array_equal(pos[:-1], sync[1:]) and pos[-1] == nbits):
        raise ValueError("Huffman payload: the segments do not end at the recorded offsets (corrupted payload?)")
    return out


def huffman_decode(encoded_payload, encoded_length, tree):
    """Decode ``encoded_length`` bits of the packed payload by walking the tree bit by bit, as the branch does
    (reference implementation; the codec uses ``huffman_decode_segments``)."""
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
