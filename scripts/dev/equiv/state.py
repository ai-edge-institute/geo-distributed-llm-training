#!/usr/bin/env python3
"""state.py - checkpoint collection and tensor comparison for the equivalence harness.

  state.py collect <run-dir> --mode keep|stats
      Finds every *.pt under <run-dir>/work/c*/ (trainer outputs: best-*, <iter>-*, sync-model_version-*,
      ckpt.pt), writes <run-dir>/state/state_stats.json (sha256, size, scalars and per-tensor shape, dtype,
      sum, abs_sum, max, min), then either moves the files to <run-dir>/state/<client>/ (keep) or deletes
      them (stats).
  state.py equal <a.pt> <b.pt> [--atol X] [--part model|all]
      Prints the max |a-b| over the tensors and exits 0 when it is <= atol (default 0 = bit-exact).

Checkpoints are loaded with a tolerant unpickler: classes that cannot be imported (the pickled
TrainingConfig of whichever ref wrote the file) become inert stubs, so any ref's files can be read
from any checkout.
"""
import glob
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import types

import torch


class _Stub:
    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, state):
        self.__dict__["_state"] = state

    def __call__(self, *a, **k):
        return _Stub(*a)


class _TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (_Stub,), {"__module__": "stub." + module})


_tolerant = types.ModuleType("tolerant_pickle")
_tolerant.Unpickler = _TolerantUnpickler
_tolerant.load = lambda f, **kw: _TolerantUnpickler(f, **kw).load()
_tolerant.__name__ = "tolerant_pickle"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_tolerant)


def tensors(ckpt, part="all"):
    """Flatten a trainer checkpoint into {name: tensor}: model/<param>, optim/<idx>/<key>."""
    out = {}
    if isinstance(ckpt, dict):
        model = ckpt.get("model")
        if isinstance(model, dict):
            for k, v in model.items():
                if torch.is_tensor(v):
                    out["model/" + k] = v
        if part == "all":
            opt = ckpt.get("optimizer")
            if isinstance(opt, dict) and isinstance(opt.get("state"), dict):
                for idx, st in opt["state"].items():
                    if isinstance(st, dict):
                        for k, v in st.items():
                            if torch.is_tensor(v):
                                out[f"optim/{idx}/{k}"] = v
        if not out:   # a bare state dict
            for k, v in ckpt.items():
                if torch.is_tensor(v):
                    out[k] = v
    return out


def scalars(ckpt):
    out = {}
    if isinstance(ckpt, dict):
        for k in ("iter_num", "best_val_loss"):
            v = ckpt.get(k)
            if torch.is_tensor(v):
                v = v.item()
            if isinstance(v, (int, float)):
                out[k] = v
        opt = ckpt.get("optimizer")
        if isinstance(opt, dict) and isinstance(opt.get("param_groups"), list):
            out["lr"] = [g.get("lr") for g in opt["param_groups"]]
    return out


def stats_of(t):
    x = t.detach().to(torch.float64)
    return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
            "sum": float(x.sum()) if x.numel() else 0.0, "abs_sum": float(x.abs().sum()) if x.numel() else 0.0,
            "max": float(x.max()) if x.numel() else 0.0, "min": float(x.min()) if x.numel() else 0.0}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def client_label(d):
    m = re.match(r"c(\d+)(?:r(\d+))?$", d)
    return (f"client{m.group(1)}" + (f"-r{m.group(2)}" if m.group(2) else "")) if m else d


def collect(run, mode):
    run = os.path.abspath(run)
    stats_path = os.path.join(run, "state", "state_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    files = sorted(glob.glob(os.path.join(run, "work", "c*", "**", "*.pt"), recursive=True))
    for p in files:
        cdir = os.path.relpath(p, os.path.join(run, "work")).split(os.sep)[0]
        key = f"{client_label(cdir)}/{os.path.basename(p)}"
        try:
            ck = load(p)
            stats[key] = {"sha256": sha256(p), "bytes": os.path.getsize(p), "scalars": scalars(ck),
                          "tensors": {k: stats_of(v) for k, v in tensors(ck).items()}}
            del ck
        except Exception as e:  # noqa: BLE001 - e.g. a file truncated by a scenario kill
            stats[key] = {"sha256": sha256(p), "bytes": os.path.getsize(p), "error": f"{type(e).__name__}: {e}"[:300],
                          "scalars": {}, "tensors": {}}
            print(f"state: cannot load {key}: {stats[key]['error']}")
        if mode == "keep":
            dst = os.path.join(run, "state", client_label(cdir), os.path.basename(p))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(p, dst)
        else:
            os.remove(p)   # a run output written by this run; its stats and hash are recorded
        print(f"state: {key} ({'kept' if mode == 'keep' else 'stats only, file deleted'})")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=1, sort_keys=True)
    print(f"state: {len(files)} checkpoint(s), stats in {os.path.relpath(stats_path, run)}")


def max_abs_diff(a, b, part="all"):
    ta, tb = tensors(load(a), part), tensors(load(b), part)
    if set(ta) != set(tb):
        return float("inf"), sorted(set(ta) ^ set(tb))[:5]
    worst, where = 0.0, None
    for k in ta:
        x, y = ta[k], tb[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            return float("inf"), [k]
        if x.numel() == 0:
            continue
        d = float((x.to(torch.float64) - y.to(torch.float64)).abs().max())
        if d != d:  # nan
            d = 0.0 if torch.equal(x.isnan(), y.isnan()) and torch.equal(x[~x.isnan()], y[~y.isnan()]) else float("inf")
        if where is None or d > worst:
            worst, where = d, k
    return worst, where


def main(argv):
    if len(argv) >= 3 and argv[1] == "collect":
        mode = "keep"
        if "--mode" in argv:
            mode = argv[argv.index("--mode") + 1]
        if mode not in ("keep", "stats"):
            sys.exit("--mode keep|stats")
        collect(argv[2], mode)
    elif len(argv) >= 4 and argv[1] == "equal":
        atol = float(argv[argv.index("--atol") + 1]) if "--atol" in argv else 0.0
        part = argv[argv.index("--part") + 1] if "--part" in argv else "all"
        d, where = max_abs_diff(argv[2], argv[3], part)
        print(json.dumps({"max_abs_diff": d, "where": where, "atol": atol}))
        sys.exit(0 if d <= atol else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
