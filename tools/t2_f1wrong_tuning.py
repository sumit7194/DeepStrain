#!/usr/bin/env python3
"""T2 amendment A5.3 (the Bridge's ruling, 2026-12-01): ONE descriptive full-path wrong-template measurement on the tuning
set, before any O3b data. DESCRIPTIVE ONLY: no gate, bar, threshold, x*, method or code change may follow from it.

Inputs: the full-path reduce of the 218 valid tuning wrong-template candidates, scored by the registered code
    COH2T_FULL_OUT=results/coh2t/t2/f1wrong_tuning benchmark/coh2t_full.py run wrong
    COH2T_FULL_OUT=results/coh2t/t2/f1wrong_tuning benchmark/coh2t_full.py reduce
Passes are counted by t2_verdict.f1_wrong_full itself (score above the threshold, or a self-created gate), at the tuning
cascade threshold from coh2t_reduce.cascade_threshold (the function t2_verdict.gates calls). Its rows are fed from this
output directory instead of the fresh set's t2/full. Write-once.
    primordial_blackhole_search/.venv/bin/python tools/t2_f1wrong_tuning.py"""
import json
import sys
from pathlib import Path

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
import numpy as np  # noqa: E402
import dataset as DS  # noqa: E402
import coh2t_drive as D  # noqa: E402
import coh2t_reduce as RD  # noqa: E402
import t2_verdict as V  # noqa: E402

assert not DS.FRESH, "A5.3 is a tuning-set measurement"
SRC = D.OUT / "t2" / "f1wrong_tuning"
OUT = SRC / "f1wrong_tuning.json"
assert not OUT.exists(), f"{OUT.name} exists: write-once"
rows = json.loads((SRC / "reduced.json").read_text())["rows"]
assert all(r["kind"] == "wrong" for r in rows), "only wrong-template rows belong here"
valid = [c for c in D.load_plan()["candidates"] if c["kind"] == "wrong" and c["valid"]]
assert len(rows) == len(valid) == 218, f"{len(rows)} rows, {len(valid)} valid wrong candidates: expected 218"
V.full_rows = lambda: rows
thr = RD.cascade_threshold(RD.load_red(V.L_MAX, "bg")[1], f"score_p{V.P}")
res = V.f1_wrong_full(thr)
s = np.array([r["scores"][str(V.P)]["score"] for r in rows])
top = np.sort(s)[::-1][:5]
w_m, w_a = RD.load_red(V.L_MAX, "wrong")                     # the shortcut's own wrong-template scores, paired by n
sc = dict(zip([m["n"] for m in w_m], w_a[f"score_p{V.P}"]))
pair = np.array([(sc[r["n"]], r["scores"][str(V.P)]["score"]) for r in rows if r["n"] in sc])
res.update(
    thr_cascade=thr, top5_full=top.tolist(), top5_over_thr=(top / thr).tolist(),
    above_thr=int((s > thr).sum()),
    self_gated_rows=[dict(n=r["n"], H1=r["self_gates"]["H1"], L1=r["self_gates"]["L1"]) for r in rows
                     if r["self_gates"]["H1"] + r["self_gates"]["L1"] > 0],
    shortcut_paired=dict(n=len(pair), median_full_over_short=float(np.median(pair[:, 1] / pair[:, 0])),
                         top5_short=np.sort(pair[:, 0])[::-1][:5].tolist()),
    pre_stated_use="passes <= x* -> A5.2 risk line updated, fresh stage proceeds; passes > x* -> fresh launch HELD, "
                   "choice to Sumit via the Bridge (A5.3)",
    descriptive_only=True, model="Claude Opus 5.5", env=D.L.stamp())
OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1, default=float))
