#!/usr/bin/env python3
"""
Tokenise the tiny-shakespeare text with the Llama-3.2-1B tokenizer into uint32 train.bin / val.bin
(first 90 % / last 10 % of the text, as client/data/shakespeare_char/prepare.py splits it), the format
IterableTextDataset reads for LLaMA models. Used by the P3 gate scenarios E9a/E9b.

usage: prepare_shakespeare_llama.py INPUT_TXT OUT_DIR
Reads the cached meta-llama/Llama-3.2-1B tokenizer under $HF_HOME (offline).
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from transformers import AutoTokenizer

src, out_dir = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
n = len(text)
train_text, val_text = text[: int(n * 0.9)], text[int(n * 0.9):]
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
os.makedirs(out_dir, exist_ok=True)
for name, part in (("train.bin", train_text), ("val.bin", val_text)):
    ids = np.array(tok(part, add_special_tokens=False)["input_ids"], dtype=np.uint32)
    ids.tofile(os.path.join(out_dir, name))
    print(f"{name}: {len(ids):,} tokens")
