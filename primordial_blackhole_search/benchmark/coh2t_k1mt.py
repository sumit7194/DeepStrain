"""T2 §3.2 (reports/stepT2_registration.md, erratum 2): the K1 Monte Carlo with "v by ASSIGNMENT" (F4, the Bridge's
ruling 2026-11-30; it replaces the infeasible matched-time design, whose records stay in t2_checks/ and
results/coh2t/t2/k1mt_{capacity,balance,cluster}.json).

Sampling is step T's registered K1-(A) of C10/C21/C22: FIR noise per (realisation, segment, detector), each sample
at a random independent 4-s slot of its own (box, H1 segment i, L1 segment iL) -- run through the driver's own run()
(C12 gate with float64 arbitration). Two changes only:
  * balanced assignment: the 100,000 samples cycle through a seeded permutation of the 35,482 valid twin candidates
    (family [SEED, 24]), so each twin is used floor or ceil(100,000 / 35,482) times; each sample takes its twin's box,
    k, i, iL;
  * v by assignment: in the reduction, each sample's v is read at ITS twin's time (the sample's anchor times shifted
    by twin_i_c - i_c), not at its own random slot. The noise stays independent of the twin's.
Slots: family [SEED, 25, r]; C10's rule (no two samples of a realisation share a 4-s slot in the same H1 or L1 series);
every exhaustion is counted and logged. Gate realisations r = 10..21 (12 x 8,334 = 100,008; erratum 3), pilot r = 98 (own permutation
[SEED, 24, 98], thrown away), pre-check r = 99 reserved.

  python benchmark/coh2t_k1mt.py balance        # F4 balance check + its must-fail plant (C10 v at own slot); no noise
  python benchmark/coh2t_k1mt.py plan <r>        # realisation r's samples (write-once)
  python benchmark/coh2t_k1mt.py loop <r>        # run it in sub-runs of 50 boxes (memory recycle), resumable
  python benchmark/coh2t_k1mt.py pilotclean      # after the pilot: log its cost, delete its outputs unread
  python benchmark/coh2t_k1mt.py gate            # reduce r = 10..21, evaluate the registered K1 at p = 16 (once)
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
T2 = D.OUT / "t2"
USED_R = set(range(8)) | set(range(10, 22)) | {98, 99}   # step T K1 (0-7), the tuning gate (10-21), pilot, pre-check
FRESH_R0 = 30                                   # T2 A3.2 (the Bridge 2026-12-01): fresh K1 indices r = 30 .. 29 + R
N_MC_MIN = 100_000
N_MC_MIN = D.DS.stub_cap("k1_samples") or N_MC_MIN  # stub count cap (None outside fresh_stub)
SIZING = T2 / "k1mt_sizing.json"
if D.DS.FRESH:                                  # A3.1: R from erratum 3's rule applied to the fresh plan (size, below)
    _sz = json.loads(SIZING.read_text()) if SIZING.exists() else None
    GATE_R = tuple(range(FRESH_R0, FRESH_R0 + _sz["R"])) if _sz else ()
    PER_R = _sz["per_realisation"] if _sz else None
    assert not set(GATE_R) & USED_R, "fresh K1 indices collide with an index already used"
else:
    GATE_R = tuple(range(10, 22))               # T2 §3.2 erratum 3 (the Bridge 2026-11-30): R = 12 fresh FIR realisations
    PER_R = 8334                                # 12 x 8,334 = 100,008 samples (smallest R with 0 exhaustions, plus one)
    assert len(GATE_R) == 12 and not set(GATE_R) & (set(range(8)) | {98, 99}), "gate realisations must be fresh"
assert PILOT_R not in GATE_R and PILOT_R != 99
assert not {(2, 24), (3, 24), (3, 25)} & D.SEED_FAMILIES, "new seed families collide with a registered family"
STATE = D.STATE / "k1mt"
BAL_MED, BAL_P99 = 0.005, 0.02                  # the Bridge's balance bar (pooled, per detector)


def outdir(r):
    return T2 / ("k1mt_pilot" if r == PILOT_R else "k1mt")


def plan_path(r):
    return STATE / f"plan_r{r}.json"


def twins_all():
    return [c for c in D.load_plan()["candidates"] if c["kind"] == "twin" and c["valid"]]


def assignment(r, twins):
    """The twins assigned to realisation r's 12,500 samples, in sample order."""
    if r == PILOT_R:
        perm = np.random.default_rng([D.SEED, 24, PILOT_R]).permutation(len(twins))
        return [twins[int(perm[s % len(twins)])] for s in range(PER_R)]
    perm = np.random.default_rng([D.SEED, 24]).permutation(len(twins))
    k = GATE_R.index(r)
    return [twins[int(perm[s % len(twins)])] for s in range(k * PER_R, (k + 1) * PER_R)]


def build(r, twins):
    slots = np.arange(D.EDGE_LO + int(D.SLOT_S * D.FS) // 2, D.EDGE_HI - int(D.SLOT_S * D.FS) // 2, int(D.SLOT_S * D.FS))
    rng = np.random.default_rng([D.SEED, 25, int(r)])
    usedH = np.zeros((24, len(slots)), bool)
    usedL = np.zeros((24, len(slots)), bool)
    picks, exhausted = [], []
    for s, t in enumerate(assignment(r, twins)):
        free = np.where(~usedH[t["i"]] & ~usedL[t["iL"]])[0]
        if not len(free):
            exhausted.append(dict(sample=s, i=t["i"], iL=t["iL"]))
            continue
        j = int(free[rng.integers(len(free))])
        usedH[t["i"], j] = usedL[t["iL"], j] = True
        picks.append(dict(kind="k1mc", k=t["k"], i=t["i"], iL=t["iL"], tid=t["tid"], y1=None, i_c=int(slots[j]),
                          real=int(r), valid=True, n=10_000_000 + int(r) * 100_000 + s, twin_n=t["n"],
                          twin_i_c=int(t["i_c"])))
    return picks, exhausted


def make_plan(r):
    r = int(r)
    out = plan_path(r)
    if out.exists():
        return json.loads(out.read_text())
    picks, exh = build(r, twins_all())
    assert not exh, f"realisation {r}: {len(exh)} samples found no free slot, e.g. {exh[:3]}: STOP and report"
    res = dict(r=r, n=len(picks), seeds=dict(assignment=[D.SEED, 24] if r != PILOT_R else [D.SEED, 24, PILOT_R],
                                             slots=[D.SEED, 25, r]),
               exhausted=0, boxes=sorted({c["tid"] for c in picks}), candidates=picks)
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")                                   # atomic: reused on re-launch (A6.4; review M2)
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    D.log(f"k1mt plan r{r}: {len(picks)} samples over {len(res['boxes'])} boxes, 0 slot exhaustions")
    return res


def v_lookup():
    from pycbc.psd.variation import find_trigger_value
    from pycbc.types import TimeSeries
    segs = D.segments()
    vc = {}

    def v_at(det, si, t):
        gps = segs[si]
        if (det, gps) not in vc:
            z = np.load(D.STATE / "v" / f"v_{det}_{gps}.npz")
            vc[(det, gps)] = TimeSeries(z["values"], delta_t=float(z["delta_t"]), epoch=float(z["start"]))
        t = np.asarray(t, float)
        v = np.atleast_1d(find_trigger_value(vc[(det, gps)], ((t - gps) * D.FS).ravel(), float(gps), D.FS)).reshape(t.shape)
        assert np.isfinite(v).all(), "non-finite v"
        return v
    return segs, v_at


def balance():
    """F4's balance check (no noise, no K1 number): v at the ASSIGNED twin times of r = 10..21's samples against the
    full twin pool; must-fail plant: the same samples' v at their OWN random slots (step T's C10 reading)."""
    twins = twins_all()
    segs, v_at = v_lookup()
    samples, exh = [], 0
    for r in GATE_R:
        p, e = build(r, twins)
        samples += p
        exh += len(e)
    counts = np.bincount([s["twin_n"] for s in samples], minlength=max(c["n"] for c in twins) + 1)
    used = counts[[c["n"] for c in twins]]

    def vv(cs, det, tkey):
        key = "i" if det == "H1" else "iL"
        out = np.empty(len(cs))
        by = {}
        for j, c in enumerate(cs):
            by.setdefault(c[key], []).append(j)
        for si, js in by.items():
            out[js] = v_at(det, si, np.array([segs[si] + cs[j][tkey] / D.FS for j in js]))
        return out
    res = dict(n_twin_valid=len(twins), n_samples=len(samples), slot_exhaustions=exh,
               twin_use_min=int(used.min()), twin_use_max=int(used.max()), bar=dict(median=BAL_MED, p99=BAL_P99))
    ok_f4, ok_plant = True, True
    for det in ("H1", "L1"):
        pool = vv(twins, det, "i_c")
        f4 = vv(samples, det, "twin_i_c")
        own = vv(samples, det, "i_c")
        for lab, x in (("F4_assigned", f4), ("plant_C10_own_slot", own)):
            med = float(np.median(x) / np.median(pool))
            p99 = float(np.quantile(x, 0.99) / np.quantile(pool, 0.99))
            ok = bool(abs(med - 1) <= BAL_MED and abs(p99 - 1) <= BAL_P99)
            res[f"{det}_{lab}"] = dict(median_ratio=med, p99_ratio=p99, within_bar=ok)
            if lab == "F4_assigned":
                ok_f4 &= ok
            else:
                ok_plant &= ok
    mcs = np.array(D.load_plan()["mcs"])
    t1, t2 = np.quantile(mcs[[c["tid"] for c in twins]], [1 / 3, 2 / 3])

    def terc(cs):
        m = mcs[[c["tid"] for c in cs]]
        return [float(np.mean(m < t1)), float(np.mean((m >= t1) & (m < t2))), float(np.mean(m >= t2))]
    res["mc_tercile"] = dict(pool=terc(twins), samples=terc(samples))
    res["F4_passed"] = bool(ok_f4)
    res["plant_failed_as_required"] = bool(not ok_plant)
    res["proceed"] = bool(ok_f4 and not ok_plant and exh == 0)
    out = T2 / "k1mt_f4_balance.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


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


def size(r_max=40):
    """T2 A3.1: erratum 3's rule on the FRESH plan, before any fresh K1 noise: for R = 8 .. r_max, realisations
    r = 30 .. 29 + R with ceil(100,000 / R) samples each, the exact assignment and slot draws the plan would make,
    exhaustions counted. Fresh R = the smallest R with 0 exhaustions, plus one (itself asserted to have 0). Uses the
    twin candidates' (box, segment, time) only: bg side, no statistic, no fg. Write-once."""
    global GATE_R, PER_R
    assert D.DS.FRESH, "size is the fresh-set rule (the tuning R is erratum 3's)"
    assert not SIZING.exists(), f"{SIZING.name} exists: write-once"
    twins = twins_all()
    table = {}
    for R in range(D.DS.stub_cap("k1_r_start") or 8, r_max + 1):  # stub count cap (None outside fresh_stub)
        GATE_R, PER_R = tuple(range(FRESH_R0, FRESH_R0 + R)), -(-N_MC_MIN // R)
        table[R] = dict(per_realisation=PER_R, exhaustions=sum(len(build(r, twins)[1]) for r in GATE_R))
        D.log(f"k1mt size: R {R}: {table[R]}")
        if table[R]["exhaustions"] == 0 and (R - 1) in table and table[R - 1]["exhaustions"] == 0:
            break
    r0 = min(R for R, t in table.items() if t["exhaustions"] == 0)
    assert r0 + 1 in table and table[r0 + 1]["exhaustions"] == 0, "the chosen R (smallest + 1) must itself have 0"
    rec = dict(rule="erratum 3 on the fresh plan (A3.1): smallest R with 0 exhaustions, plus one",
               R=r0 + 1, per_realisation=table[r0 + 1]["per_realisation"], r=[FRESH_R0, FRESH_R0 + r0],
               n_twin=len(twins), table=table, inputs="twin candidates' box, segment and time only (bg side)",
               model="Claude Opus 5.5")
    SIZING.parent.mkdir(parents=True, exist_ok=True)
    tmp = SIZING.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, indent=1)); os.replace(tmp, SIZING)   # atomic (A6.4)
    print(json.dumps({k: v for k, v in rec.items() if k != "table"}))


def gate():
    import coh2t
    import coh2t_reduce as R
    segs, v_at = v_lookup()
    dl = (np.arange(-D.DELTA, D.DELTA + 1) + D.DELTA) / D.FS
    sc = {p: [] for p in D.P_BINS}
    sc0 = {p: [] for p in D.P_BINS}
    n_r = {}
    for r in GATE_R:
        files = sorted(glob.glob(str(outdir(r) / f"box_*_k1mc_r{r}.npz")))
        assert files and remaining(r) == 0, f"realisation {r} incomplete"
        tw_of = {c["n"]: c["twin_i_c"] for c in make_plan(r)["candidates"]}
        n_r[r] = 0
        for f in files:
            z = np.load(f, allow_pickle=False)
            cands = json.loads(str(z["meta"]))["candidates"]
            if not cands:
                continue
            n_r[r] += len(cands)
            sh = [(tw_of[c["n"]] - c["i_c"]) / D.FS for c in cands]          # v by assignment: shift to the twin's time
            vH = np.stack([v_at("H1", c["i"], z["H_gps"][a] + sh[a]) for a, c in enumerate(cands)])
            vL = np.stack([v_at("L1", c["iL"], z["L_gps0"][a][:, None] + dl[None, :] + sh[a]) for a, c in enumerate(cands)])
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
                           note="T2 §3.2 binding implementation pre-check (primary, v by assignment); chi2only "
                                "reported, non-gating; Allen off-grid reported from the stored step-T outputs")
    res.update(model="Claude Opus 5.5", env=D.L.stamp())
    out = T2 / "k1mt_gate.json"
    assert not out.exists(), "k1mt_gate.json exists: write-once (one attempt)"
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1, default=float)); os.replace(tmp, out)  # A6.4
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    {"balance": balance, "size": size, "plan": lambda: print(json.dumps({k: v for k, v in make_plan(a[2]).items() if k != "candidates"})),
     "part": lambda: run_part(a[2], a[3]), "loop": lambda: loop(a[2]), "pilotclean": pilotclean,
     "gate": gate}[a[1]]()
