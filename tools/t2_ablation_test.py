#!/usr/bin/env python3
"""T2 shortcut ablation (A6.7) can detect a difference (review Q1, the Bridge 2026-12-02). In-memory, no files: a
synthetic context (24 segments, bg, Y1 bg, fg rows) through the verdict's own path - with_full_fg, two
evaluate_config calls with the verdict's paired rng seed, ablation_of - with the full path's fg scores set to
  (1) 1.05 x the shortcut's  -> discordant_full_only > 0, short_only = 0, dR_point > 0, dR 90% CI above 0
  (2) exactly the shortcut's -> no discordant rows, dR_point = 0, dR CI [0, 0] (the control: identical inputs agree)
  (3) 0.95 x the shortcut's  -> discordant_short_only > 0, full_only = 0, dR_point < 0
gates_at is replaced by an empty dict (the ablation does not read the gates).
    T2_SET=fresh_stub T2_TEST=1 primordial_blackhole_search/.venv/bin/python tools/t2_ablation_test.py"""
import os
import sys
from pathlib import Path

import numpy as np

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
assert os.environ.get("T2_SET") == "fresh_stub" and os.environ.get("T2_TEST") == "1", "run in the test stub"
import dataset as DS  # noqa: E402

assert not DS.ROOT.exists(), f"{DS.ROOT} exists (another stub run?): refusing to run"
import coh2t_reduce as RD  # noqa: E402
import t2_verdict as V  # noqa: E402

RD.gates_at = lambda ctx, p, thr_c: {}
g = np.random.default_rng(7)
segs = [1256665088 + 4096 * 50 * i for i in range(24)]
n = 480
ids = list(range(n))
rows = [dict(id=i, segment=segs[i % 24], chirp_distance=float(g.uniform(5, 500)), caught=True,
             y1_loudest=float(g.normal(12.0, 2.0))) for i in ids]
fg_m = [dict(inj=i, n=1000 + i) for i in ids]
short = {f"score_p{p}": g.uniform(40, 80, n) for p in RD.P_BINS}
short.update({f"score_chi2only_p{p}": short[f"score_p{p}"].copy() for p in RD.P_BINS})
bg_m = [dict(k=int(k), i=int(i)) for k, i in zip(g.integers(1, 24, 5000), g.integers(0, 24, 5000))]
bg = {f"score_p{p}": g.normal(50, 5, 5000) for p in RD.P_BINS}
y1bg = np.column_stack([g.integers(1, 24, 5000), g.integers(0, 24, 5000), g.normal(10, 1, 5000)]).astype(float)
ctx = dict(segs=segs, rows=rows, y1bg=y1bg, red=dict(bg=(bg_m, bg), fg=(fg_m, short)))
rng = lambda: np.random.default_rng([20261126, V.L_MAX, V.P])          # the verdict's paired seed
results = []


def case(name, factor, want):
    V.full_rows = lambda: [dict(kind="fg", n=m["n"], scores={str(p): dict(score=factor * float(short[f"score_p{p}"][j]),
                                                                       score_chi2only=float(short[f"score_p{p}"][j]))
                                                             for p in RD.P_BINS}) for j, m in enumerate(fg_m)]
    full = RD.evaluate_config(V.L_MAX, V.P, V.with_full_fg(ctx), rng(), detail=True)
    sh = RD.evaluate_config(V.L_MAX, V.P, ctx, rng(), detail=True)
    a = V.ablation_of(full, sh)
    ok = want(a) and full["thr_cascade"] == sh["thr_cascade"] and full["row_ids"] == sh["row_ids"]
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: full_only {a['discordant_full_only']}, short_only "
          f"{a['discordant_short_only']}, dR_point {a['dR_point']:+.4f}, dR_ci90 [{a['dR_ci90'][0]:+.4f}, "
          f"{a['dR_ci90'][1]:+.4f}], thr_cascade {full['thr_cascade']:.3f}")


case("(1) full = 1.05 x shortcut -> detected", 1.05,
     lambda a: a["discordant_full_only"] > 0 and a["discordant_short_only"] == 0 and a["dR_point"] > 0
     and a["dR_ci90"][0] > 0)
case("(2) full = shortcut -> nothing (control)", 1.0,
     lambda a: a["discordant_full_only"] == 0 and a["discordant_short_only"] == 0 and a["dR_point"] == 0
     and a["dR_ci90"] == [0.0, 0.0])
case("(3) full = 0.95 x shortcut -> detected, other sign", 0.95,
     lambda a: a["discordant_short_only"] > 0 and a["discordant_full_only"] == 0 and a["dR_point"] < 0)
for d in sorted((p for p in [DS.ROOT, *DS.ROOT.rglob("*")] if p.is_dir()), key=lambda p: -len(p.parts)):
    d.rmdir()                     # the imports create EMPTY state dirs only; rmdir refuses anything non-empty
results.append(not DS.ROOT.exists())
print(f"{'ok  ' if results[-1] else 'FAIL'} the empty stub dirs the imports create are removed")
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
