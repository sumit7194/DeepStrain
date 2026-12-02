#!/usr/bin/env python3
"""T2 A6.14(b): descriptive reports at the verdict, NOT gates (the Bridge, 2026-12-02). [model: Claude Opus 5.5]

Per total-mass bin [0.40, 0.80), [0.80, 1.15), [1.15, 2.00] Msun (the tuning table's tertiles 0.813 / 1.128, rounded):
injections, Y1-alone found count and sensitive distance, cascade found count and sensitive distance, at the verdict's
thresholds (all segment weights 1), with coh2t_reduce.distance. Beside them the whole-population d_y1, d_cascade and R.
Self-check: the whole-population thresholds and distances must EQUAL the reference record (the verdict json on a fresh
set; results/coh2t/evaluate.json p16 on the tuning set, whose fg scores are the shortcut's), else it refuses.

    T2_SET=<set> <venv python> ops/t2_descriptive.py <out.json> [--path full|short]
Default path: full on a fresh set (the verdict's), short on the tuning set (no full-path fg exists there).
Reads only; writes the one json named, which must be outside the frozen code dirs and must not exist.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "primordial_blackhole_search" / "benchmark"))
import coh2t_reduce as RD  # noqa: E402
import dataset as DS  # noqa: E402
import t2_verdict as TV  # noqa: E402

EDGES = (0.40, 0.80, 1.15, 2.00)
FROZEN = ("primordial_blackhole_search/benchmark", "primordial_blackhole_search/pbh", "primordial_blackhole_search/scripts",
          "tools")


def bin_of(m):
    for i in range(3):
        if EDGES[i] <= m < EDGES[i + 1] or (i == 2 and m == EDGES[3]):
            return i
    raise ValueError(f"total mass {m} outside {EDGES}")


def report(path):
    key = f"score_p{TV.P}"
    ctx = TV.context()
    if path == "full":
        ctx = TV.with_full_fg(ctx)
    fg_m, fg = ctx["red"]["fg"]
    fg_score = dict(zip([c["inj"] for c in fg_m], RD.bg_none(fg, key)))
    rows = ctx["rows"]
    dc = np.array([r["chirp_distance"] for r in rows])
    caught = np.array([r["caught"] for r in rows])
    y1l = np.array([r["y1_loudest"] for r in rows])
    s_fg = np.array([fg_score.get(r["id"], -np.inf) for r in rows])
    with open(DS.INJ) as f:
        mt = {int(r["id"]): float(r["mass1"]) + float(r["mass2"]) for r in csv.DictReader(f)}
    b = np.array([bin_of(mt[int(r["id"])]) for r in rows])
    bg = ctx["red"]["bg"][1]
    y1s = ctx["y1bg"][:, 2]
    pairs = float(RD.N_SLIDES * 24)                                  # evaluate_config's one(ones)
    thr_c = RD.weighted_threshold(bg[key], np.ones(len(bg[key])), RD.FAR_DAY, pairs * RD.VALID_S)
    thr_y = RD.weighted_threshold(y1s, np.ones(len(y1s)), RD.FAR_DAY, pairs * RD.SEG_S)
    found_c, found_y = caught & (s_fg > thr_c), y1l > thr_y
    d_c, d_y = RD.distance(found_c, dc), RD.distance(found_y, dc)
    bins = []
    for i in range(3):
        k = b == i
        dci, dyi = RD.distance(found_c[k], dc[k]), RD.distance(found_y[k], dc[k])
        bins.append(dict(total_mass_msun=[EDGES[i], EDGES[i + 1]], injections=int(k.sum()),
                         y1_found=int(found_y[k].sum()), d_y1=dyi, cascade_found=int(found_c[k].sum()), d_cascade=dci,
                         ratio=dci / dyi if dyi > 0 else None))
    return dict(path=path, p=TV.P, l_max=TV.L_MAX, thr_cascade=thr_c, thr_y1=thr_y, d_cascade=d_c, d_y1=d_y,
                R=d_c / d_y if d_y > 0 else None, n_rows=len(rows), bins=bins)


def reference():
    if DS.FRESH:
        v = json.loads(TV.VERDICT.read_text())
        return {k: v[k] for k in ("thr_cascade", "thr_y1", "d_cascade", "d_y1")}, str(TV.VERDICT)
    e = json.loads((RD.OUT / "evaluate.json").read_text())
    c = next(c for c in e["configs"] if c["l_max"] == TV.L_MAX and c["p"] == TV.P)
    return {k: c[k] for k in ("thr_cascade", "thr_y1", "d_cascade", "d_y1")}, str(RD.OUT / "evaluate.json")


def main(a):
    assert a and a[0] not in ("-h", "--help"), __doc__
    out = Path(a[0]).resolve()
    repo = DS.B.parent.parent.resolve()                                # the checkout whose data and code are read
    rel = str(out.relative_to(repo)) if out.is_relative_to(repo) else ""
    assert not any(rel == d or rel.startswith(d + "/") for d in FROZEN), f"{out}: inside the frozen code dirs"
    assert not out.exists(), f"{out} exists: write-once"
    path = a[a.index("--path") + 1] if "--path" in a else ("full" if DS.FRESH else "short")
    assert path in ("full", "short"), path
    res = report(path)
    ref, src = reference()
    if DS.FRESH or path == "short":                                   # the reference was computed on this path
        bad = {k: (res[k], ref[k]) for k in ref if res[k] != ref[k]}
        assert not bad, f"whole-population values differ from {src}: {bad}"
        res["self_check"] = f"thr_cascade, thr_y1, d_cascade, d_y1 equal {src}"
    else:
        res["self_check"] = f"not applicable: {src} holds the shortcut path"
    res.update(set=DS.SET, note="descriptive only (T2 A6.14(b)); no gate, no bar", model="Claude Opus 5.5")
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
