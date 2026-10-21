#!/usr/bin/env python3
"""compare.py <golden-dir> <candidate-dir> --profile cpu|gpu|fsdp|fedavg|feature [--md] [--normalise-paths]
                                          [--rename-map FILE] [--tolerances FILE] [--no-state]
                                          [--scenario-alias CAND=GOLDEN] [--declared-new REGEX]

Compares two harness run directories and prints one row per check: metric, golden, candidate,
max |d|, tolerance, pass/fail. Exit 1 on any failure, 2 on a usage error.

Checks: per client (aligned by incarnation and iteration) step losses (missing or extra steps fail),
eval points, sync events (iter, version, MB sent/received), parameter samples printed at init and
after every sync, the first batch (data order), restore/initial-model events, checkpoint file names;
per PS the rounds (aggregated workers, big steps, mode, all-reduce, versions, gradient versions,
payload MB), initial model, restored-worker sends, outdated gradients; per checkpoint the tensors
(Q-tier files: tensor-wise; otherwise state_stats.json); the scenario check of the candidate.

--rename-map FILE   JSON object {regex: replacement} applied to candidate checkpoint names and state
                    keys before matching (for documented renames, e.g. T1.1b run directories).
--normalise-paths   strip the run directories (and .../work|runs/... prefixes) from compared strings.
--scenario-alias    CAND=GOLDEN: a candidate of scenario CAND may be compared with a golden of scenario GOLDEN
                    (a scenario that only adds to another, e.g. E6=E4: E4 plus the telemetry upload).
--declared-new      REGEX: candidate checkpoint files whose name matches REGEX and that the golden lacks are a
                    declared addition (listed in a passing row) instead of extra files, e.g. '^ckpt[.]pt$' for
                    goldens recorded before ckpt.pt existed (issue #36). Files the golden has are compared as usual.
Tolerances come from tolerances.json next to this file (or --tolerances).
"""
import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DECLARED_NEW = None   # --declared-new: compiled regex over checkpoint file names


def declared_new(name):
    return DECLARED_NEW is not None and DECLARED_NEW.search(os.path.basename(name)) is not None


# ------------------------------------------------------------------ loading
def load_run(d):
    run = {"dir": os.path.abspath(d), "clients": {}, "ps": {}, "meta": {}, "check": None, "stats": {}}
    for p in sorted(glob.glob(os.path.join(d, "trace", "client*.jsonl"))):
        r = int(re.search(r"client(\d+)\.jsonl$", p).group(1))
        run["clients"][r] = [json.loads(l) for l in open(p) if l.strip()]
    for p in sorted(glob.glob(os.path.join(d, "trace", "ps*.json"))):
        run["ps"][int(re.search(r"ps(\d+)\.json$", p).group(1))] = json.load(open(p))
    for name, key in (("meta.json", "meta"), ("check.json", "check"), (os.path.join("state", "state_stats.json"), "stats")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            run[key] = json.load(open(p))
    run["state_files"] = {os.path.relpath(p, os.path.join(d, "state")): p
                          for p in glob.glob(os.path.join(d, "state", "*", "*.pt"))}
    return run


# ------------------------------------------------------------------ helpers
class Table:
    def __init__(self):
        self.rows = []

    def add(self, metric, golden, cand, diff, tol, ok, detail=""):
        self.rows.append({"metric": metric, "golden": str(golden), "candidate": str(cand),
                          "diff": fmt(diff), "tol": str(tol), "ok": bool(ok), "detail": detail})

    @property
    def failed(self):
        return [r for r in self.rows if not r["ok"]]


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if math.isinf(x) or math.isnan(x):
            return str(x)
        return f"{x:.3g}"
    return str(x)


def same_num(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def num_diff(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    if math.isnan(a) or math.isnan(b):
        return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
    return abs(a - b)


def within(d, g, abs_tol, rel_tol):
    if abs_tol is None and rel_tol is None:
        return d == 0
    if abs_tol is not None and d <= abs_tol:
        return True
    if rel_tol is not None and d <= rel_tol * max(abs(g) if g is not None and not math.isnan(g) else 0.0, 1e-12):
        return True
    return False


def tol_text(abs_tol, rel_tol, rmse=None):
    parts = []
    if abs_tol is not None:
        parts.append("exact" if abs_tol == 0 else f"abs {abs_tol:g}")
    if rel_tol is not None:
        parts.append(f"rel {rel_tol:g}")
    if rmse is not None:
        parts.append(f"rmse {rmse:g}")
    return " or ".join(parts) if parts else "exact"


def mb_ok(a, b, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= (rel or 0.0) * max(abs(a), 1e-12) or a == b


# ------------------------------------------------------------------ client checks
def skey(k):
    """Sort key for tuples that may hold None (vis-ravan evals have no iteration)."""
    return tuple((x is None, x if x is not None else 0) for x in (k if isinstance(k, tuple) else (k,)))


RE_ITER_IN_NAME = (re.compile(r"sync-model_version-\d+-iter-(\d+)-"), re.compile(r"^best-(\d+)-"), re.compile(r"^(\d+)-\d+-"))


def iter_of_name(name):
    for rx in RE_ITER_IN_NAME:
        m = rx.search(name)
        if m:
            return int(m.group(1))
    return None


def cutoffs(events):
    """{inc: last iteration that counts} for superseded incarnations (a later relaunch of the same client
    exists). A scenario kill (Q4/E5) lands at the first step after the last completed sync; how much work
    the dying process does after that is timing, so later steps, evals and checkpoints are not compared."""
    incs = sorted({e.get("inc", 0) for e in events})
    out = {}
    for inc in incs[:-1]:
        syncs = [e["iter"] for e in events if e.get("inc", 0) == inc and e["kind"] == "sync" and e.get("iter") is not None]
        out[inc] = (max(syncs) + 1) if syncs else -1
    return out


def trim(events):
    cut = cutoffs(events)
    kept, dropped = [], 0
    for e in events:
        c = cut.get(e.get("inc", 0))
        it = e.get("iter") if e["kind"] in ("step", "eval") else (iter_of_name(e["name"]) if e["kind"] == "ckpt" else None)
        if c is not None and it is not None and it > c:
            dropped += 1
            continue
        kept.append(e)
    return kept, dropped


def by_kind(events, kind):
    return [e for e in events if e.get("kind") == kind]


def check_series(t, label, g_ev, c_ev, keyf, valf, abs_tol, rel_tol, rmse_tol=None, what="loss"):
    g = {keyf(e): valf(e) for e in g_ev}
    c = {keyf(e): valf(e) for e in c_ev}
    missing = sorted(set(g) - set(c), key=skey)
    extra = sorted(set(c) - set(g), key=skey)
    common = sorted(set(g) & set(c), key=skey)
    worst, worst_k, bad = 0.0, None, []
    sq = 0.0
    for k in common:
        d = num_diff(g[k], c[k])
        if not math.isinf(d):
            sq += d * d
        if worst_k is None or d > worst:
            worst, worst_k = d, k
        if not within(d, g[k], abs_tol, rel_tol):
            bad.append(k)
    rmse = math.sqrt(sq / len(common)) if common else 0.0
    ok = not missing and not extra and not bad and (rmse_tol is None or rmse <= rmse_tol)
    if not g and not c:
        return
    detail = []
    if missing:
        detail.append(f"missing in candidate: {len(missing)} (first {missing[0]})")
    if extra:
        detail.append(f"extra in candidate: {len(extra)} (first {extra[0]})")
    if bad:
        detail.append(f"{len(bad)} out of tolerance (first {bad[0]}: {g[bad[0]]} vs {c[bad[0]]})")
    if rmse_tol is not None:
        detail.append(f"rmse {rmse:.3g}")
    t.add(f"{label} {what}", f"{len(g)} pts" + (f", last {g[sorted(g, key=skey)[-1]]}" if g else ""),
          f"{len(c)} pts" + (f", last {c[sorted(c, key=skey)[-1]]}" if c else ""),
          worst if common else None, tol_text(abs_tol, rel_tol, rmse_tol), ok, "; ".join(detail))


def check_client(t, r, g_ev, c_ev, tol, norm, rename):
    label = f"client{r}"
    g_ev, gd = trim(g_ev)
    c_ev, cd = trim(c_ev)
    if gd or cd:
        t.add(f"{label} killed incarnation: work after the kill point (not compared)", f"{gd} events", f"{cd} events",
              None, "-", True, "steps/evals/checkpoints after the first step past the last completed sync")
    st_key = lambda e: (e.get("inc", 0), e["iter"])
    check_series(t, label, by_kind(g_ev, "step"), by_kind(c_ev, "step"), st_key, lambda e: e["loss"],
                 tol.get("loss_abs"), tol.get("loss_rel"), tol.get("loss_rmse"), "step loss")
    ev_key = lambda e: (e.get("inc", 0), e.get("iter"), e.get("epoch"))
    check_series(t, label, by_kind(g_ev, "eval"), by_kind(c_ev, "eval"), ev_key, lambda e: e["val_loss"],
                 tol.get("eval_abs", tol.get("loss_abs")), tol.get("eval_rel", tol.get("loss_rel")), None, "eval loss")

    # syncs
    gs, cs = by_kind(g_ev, "sync"), by_kind(c_ev, "sync")
    if gs or cs:
        probs, worst = [], 0.0
        if len(gs) != len(cs):
            probs.append(f"count {len(gs)} vs {len(cs)}")
        for a, b in zip(gs, cs):
            if (a.get("inc", 0), a["iter"], a["version"]) != (b.get("inc", 0), b["iter"], b["version"]):
                probs.append(f"sync {a.get('seq')}: (inc,iter,version) {(a.get('inc', 0), a['iter'], a['version'])} vs "
                             f"{(b.get('inc', 0), b['iter'], b['version'])}")
            for k in ("sent_mb", "recv_mb"):
                if a.get(k) is not None and b.get(k) is not None:
                    worst = max(worst, abs(a[k] - b[k]))
                if not mb_ok(a.get(k), b.get(k), tol.get("mb_rel")):
                    probs.append(f"sync {a.get('seq')}: {k} {a.get(k)} vs {b.get(k)}")
        t.add(f"{label} syncs (iter, version, MB)", f"{len(gs)}: " + " ".join(f"{s['iter']}:{s['version']}" for s in gs[:6]),
              f"{len(cs)}: " + " ".join(f"{s['iter']}:{s['version']}" for s in cs[:6]), worst,
              "iter/version exact; MB " + ("exact" if not tol.get("mb_rel") else f"rel {tol['mb_rel']:g}"), not probs, "; ".join(probs[:3]))

    # parameter samples (print_layer_params)
    gp, cp = by_kind(g_ev, "params"), by_kind(c_ev, "params")
    if gp or cp:
        probs, worst = [], 0.0
        if len(gp) != len(cp):
            probs.append(f"count {len(gp)} vs {len(cp)}")
        for a, b in zip(gp, cp):
            if (a.get("inc", 0), a["after_sync"], a["layer"]) != (b.get("inc", 0), b["after_sync"], b["layer"]):
                probs.append(f"order/layer {a['layer']}@{a['after_sync']} vs {b['layer']}@{b['after_sync']}")
                continue
            if len(a["values"]) != len(b["values"]):
                probs.append(f"{a['layer']}@{a['after_sync']}: {len(a['values'])} vs {len(b['values'])} values")
                continue
            d = max((abs(x - y) for x, y in zip(a["values"], b["values"])), default=0.0)
            worst = max(worst, d)
            if d > tol.get("params_atol", 0.0):
                probs.append(f"{a['layer']} after sync {a['after_sync']} (inc {a.get('inc', 0)}): max |d| {d:.3g}")
        t.add(f"{label} parameter samples", f"{len(gp)} prints", f"{len(cp)} prints", worst,
              "exact" if not tol.get("params_atol") else f"abs {tol['params_atol']:g}", not probs, "; ".join(probs[:3]))

    # first batch (data order) - always exact
    gb = [(e.get("inc", 0), e["which"], norm(e["text"])) for e in by_kind(g_ev, "batch0")]
    cb = [(e.get("inc", 0), e["which"], norm(e["text"])) for e in by_kind(c_ev, "batch0")]
    if gb or cb:
        t.add(f"{label} first batch (data order)", gb[0][2][:40] if gb else "-", cb[0][2][:40] if cb else "-", None,
              "exact", gb == cb, "" if gb == cb else "first batch differs")

    # restore / initial model
    for kind in ("init", "restore"):
        ga = [(e.get("inc", 0), e.get("how"), e["version"]) for e in by_kind(g_ev, kind)]
        ca = [(e.get("inc", 0), e.get("how"), e["version"]) for e in by_kind(c_ev, kind)]
        gm = [e["mb"] for e in by_kind(g_ev, kind)]
        cm = [e["mb"] for e in by_kind(c_ev, kind)]
        if ga or ca:
            ok = ga == ca and len(gm) == len(cm) and all(mb_ok(x, y, tol.get("mb_rel")) for x, y in zip(gm, cm))
            t.add(f"{label} {kind} events", f"{ga} {gm}", f"{ca} {cm}", None, "exact", ok)

    # checkpoint names
    gn = sorted({(e.get("inc", 0), ckpt_name(e["name"], tol, None, norm)) for e in by_kind(g_ev, "ckpt")})
    cn = sorted({(e.get("inc", 0), ckpt_name(e["name"], tol, rename, norm)) for e in by_kind(c_ev, "ckpt")})
    if gn or cn:
        miss = sorted(set(gn) - set(cn))
        extra = sorted(set(cn) - set(gn))
        new = [x for x in extra if declared_new(x[1])]
        extra = [x for x in extra if not declared_new(x[1])]
        t.add(f"{label} checkpoint names", f"{len(gn)} files", f"{len(cn)} files", None, "same set", not miss and not extra,
              "; ".join(x for x in (f"missing {miss[:2]}" if miss else "", f"extra {extra[:2]}" if extra else "",
                                    f"declared new {new[:2]}" if new else "") if x))


def ckpt_name(name, tol, rename, norm):
    if rename:
        for pat, rep in rename.items():
            name = re.sub(pat, rep, name)
    if tol.get("loss_abs") != 0.0:   # non-exact profiles: the val loss embedded in best-*/<iter>-* names may move
        name = re.sub(r"-[-+]?\d+\.\d+\.pt$", "-<val>.pt", name)
    return norm(name)


# ------------------------------------------------------------------ PS checks
def check_ps(t, k, g, c, tol):
    label = f"ps{k}"
    if g is None or c is None:
        t.add(f"{label} rounds", "present" if g else "missing", "present" if c else "missing", None, "exact", False)
        return
    probs, worst = [], 0.0
    gr, cr = g["rounds"], c["rounds"]
    if len(gr) != len(cr):
        probs.append(f"rounds {len(gr)} vs {len(cr)}")
    for a, b in zip(gr, cr):
        for f in ("aggregated_workers", "big_steps", "mode", "allreduced", "version"):
            if a.get(f) != b.get(f):
                probs.append(f"round {a['round']}: {f} {a.get(f)} vs {b.get(f)}")
        if sorted(a.get("versions_sent", [])) != sorted(b.get("versions_sent", [])):
            probs.append(f"round {a['round']}: versions sent {a.get('versions_sent')} vs {b.get('versions_sent')}")
        ga = sorted(json.dumps(x, sort_keys=True) for x in a.get("grads", []))
        cb = sorted(json.dumps(x, sort_keys=True) for x in b.get("grads", []))
        if ga != cb:
            probs.append(f"round {a['round']}: gradient (version, big steps) {ga} vs {cb}")
        for f in ("recv_mb", "sent_mb"):
            x, y = sorted(a.get(f, [])), sorted(b.get(f, []))
            if len(x) != len(y) or not all(mb_ok(p, q, tol.get("mb_rel")) for p, q in zip(x, y)):
                probs.append(f"round {a['round']}: {f} {x} vs {y}")
            else:
                worst = max([worst] + [abs(p - q) for p, q in zip(x, y)])
    for f in ("recv_mb", "sent_mb", "init_sends"):
        if sorted(g["init"].get(f, [])) != sorted(c["init"].get(f, [])) and not (
                f != "init_sends" and len(g["init"].get(f, [])) == len(c["init"].get(f, [])) and
                all(mb_ok(p, q, tol.get("mb_rel")) for p, q in zip(sorted(g["init"][f]), sorted(c["init"][f])))):
            probs.append(f"init {f} {g['init'].get(f)} vs {c['init'].get(f)}")
    if g["init"].get("from_ps0") != c["init"].get("from_ps0"):
        probs.append("initial model from PS0 differs")
    gv = [(x["version"], x.get("after_round")) for x in g.get("restored", [])]
    cv = [(x["version"], x.get("after_round")) for x in c.get("restored", [])]
    if gv != cv:
        probs.append(f"restored-worker sends {gv} vs {cv}")
    if [x["version"] for x in g.get("outdated", [])] != [x["version"] for x in c.get("outdated", [])]:
        probs.append(f"outdated gradients {g.get('outdated')} vs {c.get('outdated')}")
    desc = lambda p: f"{len(p['rounds'])} rounds, workers {[x['aggregated_workers'] for x in p['rounds']][:5]}"
    t.add(f"{label} rounds", desc(g), desc(c), worst, "exact; MB " + ("exact" if not tol.get("mb_rel") else f"rel {tol['mb_rel']:g}"),
          not probs, "; ".join(probs[:3]))


# ------------------------------------------------------------------ state checks
def state_drop(run):
    """state keys (<label>/<file>) written by a killed incarnation after its kill point"""
    drop = set()
    for r, evs in run["clients"].items():
        for inc, c in cutoffs(evs).items():
            label = f"client{r}" + (f"-r{inc}" if inc else "")
            for key in list(run["state_files"]) + list(run["stats"]):
                head, _, name = key.partition("/")
                it = iter_of_name(name)
                if head == label and it is not None and it > c:
                    drop.add(key)
    return drop


def check_state(t, G, C, tol, rename):
    atol = tol.get("state_atol", 0.0) or 0.0
    for R in (G, C):
        d = state_drop(R)
        R["state_files"] = {k: v for k, v in R["state_files"].items() if k not in d}
        R["stats"] = {k: v for k, v in R["stats"].items() if k not in d}
    ren = lambda key: _rename(key, rename)
    g_files = {k: v for k, v in G["state_files"].items()}
    c_files = {ren(k): v for k, v in C["state_files"].items()}
    g_stats = G["stats"]
    c_stats = {ren(k): v for k, v in C["stats"].items()}
    keys = sorted(set(g_files) | set(g_stats))
    if not keys and not c_stats and not c_files:
        return
    norm_key = (lambda k: re.sub(r"-[-+]?\d+\.\d+\.pt$", "-<val>.pt", k)) if tol.get("loss_abs") != 0.0 else (lambda k: k)
    c_index = {norm_key(k): k for k in set(c_files) | set(c_stats)}
    seen = set()
    for key in keys:
        ck = c_index.get(norm_key(key))
        if ck is None:
            t.add(f"state {key}", "present", "missing", None, f"atol {atol:g}", False)
            continue
        seen.add(ck)
        if key in g_files and ck in c_files:
            import state as st  # torch only when tensors are compared
            d, where = st.max_abs_diff(g_files[key], c_files[ck])
            gs = st.scalars(st.load(g_files[key]))
            cs = st.scalars(st.load(c_files[ck]))
            sc_ok = gs.get("iter_num") == cs.get("iter_num") and gs.get("lr") == cs.get("lr")
            t.add(f"state {key}", "tensors", "tensors", d, "exact" if atol == 0 else f"atol {atol:g}",
                  d <= atol and sc_ok, ("" if d <= atol else f"worst {where}") + ("" if sc_ok else f" scalars {gs} vs {cs}"))
        elif key in g_stats and ck in c_stats:
            d, prob = stats_diff(g_stats[key], c_stats[ck], atol)
            t.add(f"state {key} (stats)", "stats", "stats", d, "exact" if atol == 0 else f"atol {atol:g} (sums: atol*numel)",
                  not prob, prob)
        else:
            t.add(f"state {key}", "file" if key in g_files else "stats", "file" if ck in c_files else "stats", None,
                  f"atol {atol:g}", False, "golden and candidate hold different state forms")
    extra = sorted(set(c_index.values()) - seen)
    new = [k for k in extra if declared_new(k)]
    extra = [k for k in extra if not declared_new(k)]
    if new:
        t.add("state declared new checkpoints", "-", f"{len(new)}", None, f"--declared-new {DECLARED_NEW.pattern}", True,
              ", ".join(new[:4]))
    if extra:
        t.add("state extra checkpoints", "-", f"{len(extra)}", None, "same set", False, ", ".join(extra[:3]))


def _rename(key, rename):
    if not rename:
        return key
    head, _, name = key.partition("/")
    for pat, rep in rename.items():
        name = re.sub(pat, rep, name)
    return f"{head}/{name}"


def stats_diff(a, b, atol):
    ta, tb = a["tensors"], b["tensors"]
    if set(ta) != set(tb):
        return math.inf, f"tensor names differ: {sorted(set(ta) ^ set(tb))[:3]}"
    worst = 0.0
    for k in ta:
        x, y = ta[k], tb[k]
        if x["shape"] != y["shape"] or x["dtype"] != y["dtype"]:
            return math.inf, f"{k}: shape/dtype {x['shape']} {x['dtype']} vs {y['shape']} {y['dtype']}"
        numel = 1
        for s in x["shape"]:
            numel *= s
        for f, bound in (("sum", atol * numel), ("abs_sum", atol * numel), ("max", atol), ("min", atol)):
            d = abs(x[f] - y[f])
            worst = max(worst, d if f in ("max", "min") else d / max(numel, 1))
            if d > bound:
                return worst, f"{k}.{f}: {x[f]!r} vs {y[f]!r}"
    if a.get("scalars", {}).get("iter_num") != b.get("scalars", {}).get("iter_num"):
        return worst, f"iter_num {a['scalars'].get('iter_num')} vs {b['scalars'].get('iter_num')}"
    return worst, ""


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("golden")
    ap.add_argument("candidate")
    ap.add_argument("--profile", required=True, choices=["cpu", "gpu", "fsdp", "fedavg", "feature"])
    ap.add_argument("--scenario-alias", action="append", default=[], metavar="CAND=GOLDEN",
                    help="accept candidate scenario CAND against golden scenario GOLDEN (e.g. E6=E4)")
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--normalise-paths", "--normalize-paths", dest="normalise", action="store_true")
    ap.add_argument("--rename-map")
    ap.add_argument("--tolerances", default=os.path.join(HERE, "tolerances.json"))
    ap.add_argument("--no-state", action="store_true", help="skip the tensor/state checks")
    ap.add_argument("--declared-new", metavar="REGEX",
                    help="candidate checkpoint names matching REGEX that the golden lacks are a declared addition")
    a = ap.parse_args(argv)
    global DECLARED_NEW
    DECLARED_NEW = re.compile(a.declared_new) if a.declared_new else None
    for d in (a.golden, a.candidate):
        if not os.path.isdir(os.path.join(d, "trace")):
            print(f"compare.py: {d} has no trace/ directory", file=sys.stderr)
            return 2
    tol = json.load(open(a.tolerances))[a.profile]
    rename = json.load(open(a.rename_map)) if a.rename_map else None
    G, C = load_run(a.golden), load_run(a.candidate)

    def norm(s):
        if not a.normalise or not isinstance(s, str):
            return s
        s = s.replace(G["dir"], "<RUN>").replace(C["dir"], "<RUN>")
        return re.sub(r"\S*/(work|runs)/", r"<RUN>/\1/", s)

    t = Table()
    gm, cm = G["meta"], C["meta"]
    if gm.get("scenario") or cm.get("scenario"):
        alias = dict(x.split("=", 1) for x in a.scenario_alias)
        g_scn, c_scn = gm.get("scenario"), cm.get("scenario")
        aliased = c_scn != g_scn and alias.get(c_scn) == g_scn
        t.add("scenario", g_scn, f"{c_scn} (as {g_scn})" if aliased else c_scn, None,
              f"same (alias {c_scn}={g_scn})" if aliased else "same", g_scn == c_scn or aliased)
        t.add("seed (informational)", gm.get("seed"), cm.get("seed"), None, "-", True)
    for r in sorted(set(G["clients"]) | set(C["clients"])):
        if r not in C["clients"] or r not in G["clients"]:
            t.add(f"client{r} trace", "present" if r in G["clients"] else "missing",
                  "present" if r in C["clients"] else "missing", None, "exact", False)
            continue
        check_client(t, r, G["clients"][r], C["clients"][r], tol, norm, rename)
    for k in sorted(set(G["ps"]) | set(C["ps"])):
        check_ps(t, k, G["ps"].get(k), C["ps"].get(k), tol)
    if not a.no_state:
        sys.path.insert(0, HERE)
        check_state(t, G, C, tol, rename)
    if C["check"] is not None or G["check"] is not None:
        gc, cc = G["check"] or {}, C["check"] or {}
        ok = bool(cc.get("pass"))
        gv, cv = (gc.get("values") or {}).get("compare"), (cc.get("values") or {}).get("compare")
        if gv is not None and cv is not None and gv != cv:
            ok = False
        t.add("scenario check", "pass" if gc.get("pass") else ("FAIL" if gc else "-"), "pass" if cc.get("pass") else "FAIL",
              None, "candidate passes; compare-values equal", ok,
              cc.get("message", "") if not ok else "")
    if not t.rows:
        t.add("trace", "empty", "empty", None, "-", False, "nothing to compare")

    head = f"compare: golden {G['dir']}\n         candidate {C['dir']}\n         profile {a.profile}"
    if a.md:
        print(f"<!-- {head} -->")
        print(f"**{a.profile} profile**: golden `{G['dir']}` vs candidate `{C['dir']}`\n")
        print("| metric | golden | candidate | max \\|Δ\\| | tolerance | result |")
        print("|---|---|---|---|---|---|")
        for r in t.rows:
            res = "pass" if r["ok"] else "**FAIL**" + (f": {r['detail']}" if r["detail"] else "")
            cell = lambda s: s.replace("|", "\\|")
            print(f"| {cell(r['metric'])} | {cell(r['golden'])} | {cell(r['candidate'])} | {r['diff']} | {cell(r['tol'])} | {cell(res)} |")
    else:
        print(head)
        w = max(len(r["metric"]) for r in t.rows)
        for r in t.rows:
            print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['metric']:<{w}}  max|d|={r['diff']:<9} tol={r['tol']:<22} "
                  f"g={r['golden'][:40]}  c={r['candidate'][:40]}" + (f"  [{r['detail']}]" if r["detail"] else ""))
    n_fail = len(t.failed)
    print(f"\n{len(t.rows) - n_fail}/{len(t.rows)} checks passed" + (f"; {n_fail} FAILED" if n_fail else ""))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
