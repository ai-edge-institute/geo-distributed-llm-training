#!/usr/bin/env python3
"""prepare_squad_subset.py [--root REPO] [--n-train 2000] [--n-val 200] [--seed 4096]

Writes <root>/client/data/squad_subset/{train,val}.jsonl: a fixed, seeded subset of SQuAD v1.1 read
from the local Hugging Face hub cache ($HF_HOME/hub/datasets--squad, parquet; no network, no `datasets`
download). One JSON object per line: id, title, context, question, answers {text: [...],
answer_start: [...]} - the field layout of the HF `squad` dataset. Also writes meta.json with the source
snapshot, the selection seed and sha256 of both files. Used by the P3 finetuning scenarios (Q8, E8);
client/data/squad/prepare.py of the finetuning branches is not run here.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys

import pyarrow.parquet as pq


def find_split(hf_home, split):
    pat = os.path.join(hf_home, "hub", "datasets--squad", "snapshots", "*", "plain_text", f"{split}-*.parquet")
    files = sorted(glob.glob(pat))
    if not files:
        sys.exit(f"no cached SQuAD {split} split under {pat}")
    return files


def rows(files):
    out = []
    for f in files:
        t = pq.read_table(f).to_pylist()
        out.extend(t)
    return out


def norm(r):
    a = r["answers"]
    return {"id": r["id"], "title": r["title"], "context": r["context"], "question": r["question"],
            "answers": {"text": list(a["text"]), "answer_start": [int(x) for x in a["answer_start"]]}}


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=4096)
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                    help="Hugging Face cache with hub/datasets--squad (default: $HF_HOME, else ~/.cache/huggingface)")
    a = ap.parse_args()
    out_dir = os.path.join(a.root, "client", "data", "squad_subset")
    os.makedirs(out_dir, exist_ok=True)
    meta = {"seed": a.seed, "source": {}, "files": {}}
    for split, name, n in (("train", "train", a.n_train), ("validation", "val", a.n_val)):
        files = find_split(a.hf_home, split)
        data = rows(files)
        idx = sorted(random.Random(a.seed).sample(range(len(data)), n))
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w") as f:
            for i in idx:
                f.write(json.dumps(norm(data[i]), ensure_ascii=False) + "\n")
        meta["source"][name] = {"files": [os.path.relpath(x, a.hf_home) for x in files], "rows": len(data)}
        meta["files"][name] = {"examples": n, "sha256": sha256(path)}
        print(f"{path}: {n} of {len(data)} examples")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
