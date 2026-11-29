"""T2 §3.2 (reports/stepT2_registration.md): the K1 Monte Carlo at MATCHED times (post-result redesign C-F).
Everything is the registered K1-(A) of C10/C21/C22 (FIR generator via coh2t_drive.k1gen_all, the driver's own run()
loop, C12 gate with float64 arbitration, 12,500 samples per realisation, independent maxima), except that each sample
takes a TWIN candidate's own (box, k, H1 segment i, L1 segment iL, i_c) instead of a random slot, so both sides read
the real data's v at the same distribution of times. Twin candidates are drawn per realisation with seed family
[SEED, 23, r]; within a realisation no two samples share a +-SLOT_S/2 window in the same H1 series or the same L1
series (C10's independence rule). Outputs go to results/coh2t/t2/k1mt[_pilot]/, never over step T's record.

  python benchmark/coh2t_k1mt.py plan <r>            # the matched-time sample of realisation r (write-once)
  python benchmark/coh2t_k1mt.py loop <r>            # run it in sub-runs of 50 boxes (memory recycle), resumable
  python benchmark/coh2t_k1mt.py pilotclean          # after the pilot (r = 98): log its cost, delete its outputs
  python benchmark/coh2t_k1mt.py gate                # reduce r = 0..7 and evaluate the registered K1 at p = 16
"""
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import coh2t_drive as D

L_MAX, P_GATE, PILOT_R = 128, 16, 98
GATE_R = (10, 11, 12, 13, 14, 15, 16, 17)       # T2 §3.2 erratum (the Bridge 2026-11-30): fresh FIR realisations
assert len(GATE_R) == D.N_REAL and not set(GATE_R) & (set(range(8)) | {98, 99}), "gate realisations must be fresh"
assert PILOT_R not in GATE_R and PILOT_R != 99
T2 = D.OUT / "t2"
STATE = D.STATE / "k1mt"


def outdir(r):
    return T2 / ("k1mt_pilot" if r == PILOT_R else "k1mt")


def plan_path(r):
    return STATE / f"plan_r{r}.json"


def pick(r, n_target=None, twins=None):
    """The matched-time picker: realisation r's twin candidates in seeded random order, greedily kept unless they
    share a 4-s window (C10's rule) with an earlier pick in the same H1 or L1 series. n_target None = capacity."""
    if twins is None:
        twins = [c for c in D.load_plan()["candidates"] if c["kind"] == "twin" and c["valid"]]
    rng = np.random.default_rng([D.SEED, 23, int(r)])
    w = int(D.SLOT_S * D.FS) // 2
    usedH, usedL, picks = {}, {}, []
    for idx in rng.permutation(len(twins)):
        t = twins[int(idx)]
        hh, ll = usedH.setdefault(t["i"], []), usedL.setdefault(t["iL"], [])
        if any(abs(t["i_c"] - x) < 2 * w for x in hh) or any(abs(t["i_c"] - x) < 2 * w for x in ll):
            continue
        hh.append(t["i_c"]); ll.append(t["i_c"])
        picks.append(t)
        if n_target is not None and len(picks) == n_target:
            break
    return picks


def make_plan(r):
    r = int(r)
    out = plan_path(r)
    if out.exists():
        return json.loads(out.read_text())
    assert (2, 23) not in D.SEED_FAMILIES, "seed family 23 collides with a registered family"
    pl = D.load_plan()
    twins = [c for c in pl["candidates"] if c["kind"] == "twin" and c["valid"]]
    rng = np.random.default_rng([D.SEED, 23, r])
    w = int(D.SLOT_S * D.FS) // 2
    usedH, usedL, picks = {}, {}, []
    order = rng.permutation(len(twins))
    for idx in order:
        t = twins[int(idx)]
        hh, ll = usedH.setdefault(t["i"], []), usedL.setdefault(t["iL"], [])
        if any(abs(t["i_c"] - x) < 2 * w for x in hh) or any(abs(t["i_c"] - x) < 2 * w for x in ll):
            continue
        hh.append(t["i_c"]); ll.append(t["i_c"])
        picks.append(dict(kind="k1mc", k=t["k"], i=t["i"], iL=t["iL"], tid=t["tid"], y1=None, i_c=int(t["i_c"]),
                          real=r, valid=True, n=10_000_000 + r * 100_000 + len(picks), twin_n=t["n"]))
        if len(picks) == D.N_MC // D.N_REAL:
            break
    assert len(picks) == D.N_MC // D.N_REAL, f"only {len(picks)} non-overlapping twin times for realisation {r}"
    res = dict(r=r, n=len(picks), seed=[D.SEED, 23, r], boxes=sorted({c["tid"] for c in picks}), candidates=picks)
    STATE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    D.log(f"k1mt plan r{r}: {len(picks)} matched-time samples over {len(res['boxes'])} boxes")
    return res


def run_part(r, n_box):
    r = int(r)
    pm = make_plan(r)
    os.environ["COH2T_OUTDIR"] = str(outdir(r))
    D.load_plan = lambda: dict(boxes=pm["boxes"], candidates=pm["candidates"])
    D.run(L_MAX, "k1mc", int(n_box), r)


def remaining(r):
    pm = make_plan(r)
    done = {int(Path(f).name.split("_")[1]) for f in glob.glob(str(outdir(r) / f"box_*_k1mc_r{r}.npz"))}
    return len([t for t in pm["boxes"] if t not in done])


def loop(r):
    r = int(r)
    while remaining(r):
        subprocess.run([sys.executable, "-u", __file__, "part", str(r), "50"], check=True)
    D.log(f"k1mt r{r}: all boxes done")


def pilotclean():
    d = outdir(PILOT_R)
    files = sorted(glob.glob(str(d / "box_*.npz")))
    secs, fp = [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        secs.append(m["seconds"]); fp.append(m["peak_footprint_mb"])
    rec = dict(pilot_r=PILOT_R, n_boxes=len(files), box_seconds_total_h=round(sum(secs) / 3600, 3),
               peak_footprint_mb_max=max(fp) if fp else None, note="cost and memory only; outputs deleted unread")
    (T2 / "k1mt_pilot_cost.json").write_text(json.dumps(rec, indent=1))
    shutil.rmtree(d)
    plan_path(PILOT_R).unlink(missing_ok=True)
    print(json.dumps(rec, indent=1))


def gate():
    import coh2t
    import coh2t_reduce as R
    from pycbc.psd.variation import find_trigger_value
    from pycbc.types import TimeSeries
    segs = D.segments()
    vc = {}

    def v_at(det, gps, t):
        if (det, gps) not in vc:
            z = np.load(D.STATE / "v" / f"v_{det}_{gps}.npz")
            vc[(det, gps)] = TimeSeries(z["values"], delta_t=float(z["delta_t"]), epoch=float(z["start"]))
        t = np.asarray(t, float)
        v = np.atleast_1d(find_trigger_value(vc[(det, gps)], ((t - gps) * D.FS).ravel(), float(gps), D.FS)).reshape(t.shape)
        assert np.isfinite(v).all()
        return v
    dl = (np.arange(-D.DELTA, D.DELTA + 1) + D.DELTA) / D.FS
    sc = {p: [] for p in D.P_BINS}
    sc0 = {p: [] for p in D.P_BINS}
    n_r = {}
    for r in GATE_R:
        files = sorted(glob.glob(str(outdir(r) / f"box_*_k1mc_r{r}.npz")))
        assert files and remaining(r) == 0, f"realisation {r} incomplete"
        n_r[r] = 0
        for f in files:
            z = np.load(f, allow_pickle=False)
            cands = json.loads(str(z["meta"]))["candidates"]
            if not cands:
                continue
            n_r[r] += len(cands)
            vH = np.stack([v_at("H1", segs[c["i"]], z["H_gps"][a]) for a, c in enumerate(cands)])
            vL = np.stack([v_at("L1", segs[c["iL"]], z["L_gps0"][a][:, None] + dl[None, :]) for a, c in enumerate(cands)])
            args = tuple(z[k].astype(np.float64) for k in ("H_rho", "H_chi2", "L_rho", "L_chi2"))
            for pi, p in enumerate(D.P_BINS):
                sc[p].append(R.network_score(*args, vH, vL, coh2t.rho_hat, pi, p))
                sc0[p].append(R.network_score(*args, np.ones_like(vH), np.ones_like(vL), coh2t.rho_hat, pi, p))
    tw = np.load(D.OUT / "reduced" / f"L{L_MAX}_twin.npz")
    res = dict(n_mc=sum(n_r.values()), n_by_realisation=n_r, n_twin=int(len(tw["score_p16"])), configs={})
    for p in D.P_BINS:
        for lab, s, key in (("primary", sc, f"score_p{p}"), ("chi2only", sc0, f"score_chi2only_p{p}")):
            mc, t = np.concatenate(s[p]), tw[key]
            x02 = float(np.quantile(t, 1 - 1e-2))
            ratio = float(np.mean(mc > x02) / 1e-2)
            x_d = float(np.sort(mc)[::-1][19])
            dep = float(np.mean(t >= x_d) / (20 / len(mc)))
            res["configs"][f"p{p}_{lab}"] = dict(clause1_ratio=ratio, clause1_pass=bool(abs(ratio - 1) <= 0.15),
                                                 depth20_ratio=dep, depth_pass=bool(0.5 <= dep <= 2.0))
    g = res["configs"][f"p{P_GATE}_primary"]
    res["gate_p16"] = dict(passed=bool(g["clause1_pass"] and g["depth_pass"]), **g,
                           note="registered K1 at p16, primary statistic; Allen off-grid reported separately (stored)")
    res.update(model="Claude Opus 5.5", env=D.L.stamp())
    out = T2 / "k1mt_gate.json"
    assert not out.exists(), "k1mt_gate.json exists: write-once (one attempt)"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    {"plan": lambda: print(json.dumps({k: v for k, v in make_plan(a[2]).items() if k != "candidates"})),
     "part": lambda: run_part(a[2], a[3]), "loop": lambda: loop(a[2]), "pilotclean": pilotclean,
     "gate": gate}[a[1]]()
