import sys
import numpy as np

from collections import Counter, defaultdict
import heapq
from bitarray import bitarray

from collections import deque

class Node:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(data):
    freq = Counter(data)
    # print("\nFrequencies:")
    # for k in sorted(freq): print(f"  {k}: {freq[k]}")

    heap = [Node(freq=s, symbol=ch) for ch, s in freq.items()]
    heapq.heapify(heap)

    while len(heap) > 1:
        n1 = heapq.heappop(heap)
        n2 = heapq.heappop(heap)
        merged = Node(n1.freq + n2.freq, left=n1, right=n2)
        heapq.heappush(heap, merged)

    return heap[0]

def count_nodes(root):
    if root is None:
        return 0
    return 1 + count_nodes(root.left) + count_nodes(root.right)

def generate_codes(node, prefix=bitarray(), codebook=None):

    # print("Total nodes in huffman tree : ", count_nodes(node))

    if codebook is None:
        codebook = {}
    if node.symbol is not None:
        codebook[node.symbol] = prefix
    else:
        generate_codes(node.left, prefix + bitarray('0'), codebook)
        generate_codes(node.right, prefix + bitarray('1'), codebook)
    return codebook

def huffman_encode(data, codebook):
    encoded = bitarray()
    for symbol in data:
        encoded += codebook[symbol]
    return encoded


def huffman_decode(encoded_bits, tree):
    decoded = []
    node = tree
    for bit in encoded_bits:
        node = node.left if bit == 0 else node.right
        if node.symbol is not None:
            decoded.append(node.symbol)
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
    left  = np.full(N, -1, dtype=np.int32)
    right = np.full(N, -1, dtype=np.int32)
    freq  = np.empty(N, dtype=np.int64)

    symbol = np.full(N, -1, dtype=np.int32)

    for n, i in index.items():
        freq[i] = n.freq
        if n.symbol is not None:
            symbol[i] = int(n.symbol)
        if n.left  is not None:  left[i]  = index[n.left]
        if n.right is not None:  right[i] = index[n.right]

    return left, right, freq, symbol  # root is index[index[root]] == 0 only if we enforced it

def deserialize_tree(left, right, freq, symbol, root_idx=0):
    N = len(freq)
    nodes = [Node(freq=int(freq[i]),
                  symbol=None if symbol[i] == -1 else int(symbol[i]))
             for i in range(N)]
    for i in range(N):
        li, ri = int(left[i]), int(right[i])
        nodes[i].left  = None if li == -1 else nodes[li]
        nodes[i].right = None if ri == -1 else nodes[ri]
    return nodes[int(root_idx)]