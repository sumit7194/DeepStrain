"""T2 full path (registration reports/stepT2_registration.md C-A, C-C, amendment A1). [model: Claude Opus 5.5]

Each candidate's extra is added to the RAW strain of its own segment (per detector), and that strain is conditioned
from scratch: its own gates (PyCBC detect_loud_glitches), its own PSD (lowmem_psd.estimate_psd of the gated strain)
and its own v (calc_filt_psd_variation of the gated strain, coh2t.V_ARGS). It is then scored by the unchanged engine
path (coh2t_drive.score_kind -> candidate, with C12 and its float64 arbitration). This is coh2t_k2diag.py's V4 path
(6470eeb), op for op, extended from fg injections to every kind T2 scores on the full path:
  fg, wrong   the injection (realbg_cascade._injection_template + injections.add_signal), as V4;
  dec_sg, dec_train   the decoy at the SAME raw amplitude as on the shortcut: unit decoy x its shortcut C6 scale,
              read from the shortcut box output (A1: amplitudes set once by C6, identical raw decoy on both paths);
  dec_drift   the drift x * a * bump(t), unscaled (as the shortcut).
Self-created gates (A1 / C-C): a gate in the candidate's own list, inside its snippet (the 512 s the engine reads)
widened by SELF_TOL_S, with no gate of the uninjected noise's committed list within SELF_TOL_S of it.

Drift-plant sweep (A1.2, reported, not a gate): kind 'sweep' = the first N_SWEEP dec_drift candidates by n, each at
every a in SWEEP_A (own times and durations; only a changes), keys sweep_a<a>_<n>.

  python benchmark/coh2t_full.py run <kinds> [<limit per kind>]     score (engine process; pycbc only in children)
  python benchmark/coh2t_full.py reduce                             own-v scores per p (CPU, pycbc)
  python benchmark/coh2t_full.py evaluate                           F2 full path + sweep table at p16 (CPU)
  python benchmark/coh2t_full.py prep <det> <gps> <key>             child: one detector's full-path series
Output dir: results/coh2t/t2/full/ (COH2T_FULL_OUT overrides it, e.g. for a cost pilot).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import coh2t_drive as D
import dataset as DS  # noqa: E402  (T2 data-set switch; installs the fresh-set guard)

L, B, FS = D.L, D.B, D.FS
L_MAX = 128
KINDS = ("fg", "wrong", "dec_sg", "dec_train", "dec_drift")
SWEEP_A = (0.3, 0.6, 1.2, 2.4, 4.8)
N_SWEEP = 50
N_SWEEP = DS.stub_cap("decoys") or N_SWEEP  # stub count cap (None outside fresh_stub)
DECOYS = ("dec_sg", "dec_train", "dec_drift")
CHUNK_N = 25                     # candidates per engine process (the pilot's engine footprint creeps ~25 MB per box)
SELF_TOL_S = 0.5                 # PyCBC gate: window 0.25 s + taper 0.25 s (as realbg_cascade.gate_window)
WORK = D.STATE / "full"
OUT = Path(os.environ.get("COH2T_FULL_OUT", str(D.OUT / "t2" / "full")))


def todo_list(kinds, limit=None):
    """[(key, candidate)] for the requested kinds; 'sweep' expands to the drift-plant sweep."""
    pl = D.load_plan()
    valid = [c for c in pl["candidates"] if c["valid"]]
    out = []
    for k in kinds:
        if k == "sweep":
            base = sorted((c for c in valid if c["kind"] == "dec_drift"), key=lambda c: c["n"])[:N_SWEEP]
            assert len(base) == N_SWEEP, "fewer dec_drift candidates than N_SWEEP"
            part = [(f"sweep_a{a}_{c['n']}", dict(c, sweep_a=a, decoy={d: dict(c["decoy"][d], a=a) for d in ("H1", "L1")}))
                    for a in SWEEP_A for c in base]
        else:
            part = [(f"{k}_{c['n']}", c) for c in valid if c["kind"] == k]
        out += part[: int(limit)] if limit is not None else part
    return out


def cand_for(key):
    return dict(todo_list(("sweep",) if key.startswith("sweep_") else (key.rsplit("_", 1)[0],)))[key]


def shortcut_scale(c):
    """The decoy's C6 scale as applied on the shortcut (stored per candidate in its shortcut box output)."""
    f = D.out_dir(L_MAX) / f"box_{c['tid']:04d}_{c['kind']}.npz"
    assert f.exists(), f"shortcut box {f.name} missing: the shortcut decoys run before the full path (A1)"
    z = np.load(f)
    ns = [m["n"] for m in json.loads(str(z["meta"]))["candidates"]]
    assert ns.count(c["n"]) == 1, f"candidate {c['n']} not once in {f.name}"
    s = float(z["extra_scale"][ns.index(c["n"])])
    assert np.isfinite(s) and s > 0, f"bad shortcut scale {s} for {c['n']}"
    if c["kind"] == "dec_drift":
        assert s == 1.0, "dec_drift is unscaled on the shortcut"
    return s


def raw_extra(c, det, gps, x0):
    import injections as I
    import realbg_cascade as R
    if c["kind"] in ("fg", "wrong"):
        s_, s0, _, _ = R._injection_template(L._table()[c["inj"]], det, gps)
        return I.add_signal(np.zeros(D.N), gps, s_, s0)
    if c["kind"] == "dec_drift":
        return D.decoy_raw(c["kind"], dict(c["decoy"][det], x=x0), c["i_c"], L_MAX)
    return shortcut_scale(c) * D.decoy_raw(c["kind"], c["decoy"][det], c["i_c"], L_MAX)


def self_gates(own, noise, gps, i_c):
    lo = D.snippet_start(i_c)
    t0, t1 = gps + lo / FS - SELF_TOL_S, gps + (lo + D.NS) / FS + SELF_TOL_S
    return [t for t in own if t0 <= t <= t1 and not any(abs(t - u) <= SELF_TOL_S for u in noise)]


def prep(det, gps, key):
    """Child (pycbc, no torch): V4's conditioning of raw + extra for one detector of candidate `key`."""
    import coh2t
    import realbg_cascade as R
    from lowmem_psd import estimate_psd
    from pycbc.psd.variation import calc_filt_psd_variation
    from pycbc.strain.strain import detect_loud_glitches
    from pycbc.types import TimeSeries
    gps = int(gps)
    tag = f"{det}_{key}"
    if (WORK / f"done_{tag}.json").exists():
        return
    c = cand_for(key)
    t0 = time.time()
    x0 = np.load(DS.DATA / f"{det}_{gps}.npy").astype(np.float64)
    xs = x0 + raw_extra(c, det, gps, x0)
    del x0
    own = [float(t) for t in detect_loud_glitches(TimeSeries(xs, delta_t=1.0 / FS, epoch=gps))]
    g = D._gate_window(own, gps).astype(np.float32)
    w = R.whiten_filter(estimate_psd(xs * g))
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"ww_{tag}.npy", np.fft.irfft(np.fft.rfft(xs * g) * w * w, n=R.N).astype(np.float32))
    np.save(WORK / f"wsnip_{tag}.npy", w[::8].copy())
    pv = calc_filt_psd_variation(TimeSeries(xs * g, delta_t=1.0 / FS, epoch=gps), **coh2t.V_ARGS)
    np.savez(WORK / f"v_{tag}.npz", values=np.asarray(pv.numpy(), np.float64), start=float(pv.start_time),
             delta_t=float(pv.delta_t))
    noise = json.loads((R.STATE / f"gates_{det}_{gps}.json").read_text())
    D.atomic_json(WORK / f"done_{tag}.json",
                  dict(gps=gps, own_gates=own, noise_gates=noise, self_gates=self_gates(own, noise, gps, c["i_c"]),
                       seconds=round(time.time() - t0, 1), peak_footprint_mb=L.peak_footprint_mb()))


def run(kinds, limit=None):
    kinds = tuple(kinds.split(","))
    assert all(k in KINDS + ("sweep",) for k in kinds), f"unknown kind in {kinds}"
    assert not D.c12_stop_file(L_MAX).exists(), "C12_STOP exists: no run until it is ruled on"
    todo = sorted(todo_list(kinds, limit), key=lambda kc: (kc[1]["tid"], kc[0]))
    WORK.mkdir(parents=True, exist_ok=True)
    while True:            # engine recycled every CHUNK_N candidates and after any C12 float64 arbitration
        left = [k for k, _ in todo if not (OUT / f"{k}.npz").exists()]
        if not left:
            break
        D.atomic_json(WORK / "chunk_keys.json", left[:CHUNK_N])
        subprocess.run([sys.executable, "-u", __file__, "run_keys", str(WORK / "chunk_keys.json")], check=True)
        assert len([k for k, _ in todo if not (OUT / f"{k}.npz").exists()]) < len(left), "engine chunk made no progress"
    D.log(f"full path: all {len(todo)} candidates done -> {OUT}")


def _run(todo):
    segs = D.segments()
    dev = L.pick_dev()
    sign = json.loads(DS.E1.read_text())["sign"]
    eng, fine = L.Engine(dev, 4.0, 1), D.Fine(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    D.log(f"full path L{L_MAX}: {len(todo)} candidates on {dev} -> {OUT}")
    t_start, box, box_tid = time.time(), None, None
    for j, (key, c) in enumerate(todo):
        out = OUT / f"{key}.npz"
        if out.exists():
            continue
        t0 = time.time()
        gps = {"H1": segs[c["i"]], "L1": segs[c["iL"]]}
        for det in ("H1", "L1"):
            subprocess.run([sys.executable, "-u", __file__, "prep", det, str(gps[det]), key], check=True)
        t_prep = time.time() - t0
        refs = D.STATE / "chunk" / f"refs_L{L_MAX}_tid{c['tid']:04d}.npy"
        if box_tid != c["tid"]:
            if box is not None:
                del box
                if dev == "mps":                           # as coh2t_drive.run: release the box's MPS cache
                    import torch
                    torch.mps.empty_cache()
            if not refs.exists():
                subprocess.run([sys.executable, "-u", str(D.__file__), "chunk", str(L_MAX), str(c["tid"]), "null"],
                               check=True)
            box, box_tid = D.Box(c["tid"], L_MAX, dev, eng, sign, np.load(refs)), c["tid"]
        def ser(det, g, _k=key):
            return (np.load(WORK / f"ww_{det}_{_k}.npy", mmap_mode="r"), np.load(WORK / f"wsnip_{det}_{_k}.npy"), {})
        cf = dict(c, kind="full")                          # no shortcut extra: the extra is inside the series
        t1 = time.time()
        res = D.score_kind(box, fine, ser, [cf], "full", None, L_MAX)
        meta, arrs = D.box_record(box, c["tid"], L_MAX, "full", [cf], res, t1)
        arbitrated = meta.get("closure_max", 0.0) > D.CLOSURE_MAX
        if arbitrated:
            meta, arrs = D.c12_float64(c["tid"], L_MAX, f"full_{key}", [cf], sign, refs, ser, None,
                                       meta, arrs)
        assert meta.get("closure_max", 0.0) <= D.CLOSURE_MAX, \
            f"closure {meta['closure_max']:.2e} > {D.CLOSURE_MAX:g} for {key}: correctness gate (C12)"
        done = {det: json.loads((WORK / f"done_{det}_{key}.json").read_text()) for det in ("H1", "L1")}
        meta.update(key=key, orig_kind="sweep" if "sweep_a" in c else c["kind"], sweep_a=c.get("sweep_a"), gps=gps, prep={det: {k: v for k, v in d.items()} for det, d in done.items()},
                    prep_seconds=round(t_prep, 1), score_seconds=round(time.time() - t1, 1),
                    scale=1.0 if c["kind"] in ("fg", "wrong") else shortcut_scale(c), self_tol_s=SELF_TOL_S)
        raw = {k: np.asarray(res[0][k]) for k in ("H_rho", "H_chi2", "L_rho", "L_chi2", "H_gps", "L_gps0")}
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, meta=json.dumps(meta), **{f"raw_{k}": v for k, v in raw.items()}, **arrs)
        os.replace(tmp, out)
        for det in ("H1", "L1"):
            for f in (f"ww_{det}_{key}.npy", f"wsnip_{det}_{key}.npy"):
                (WORK / f).unlink(missing_ok=True)
        if j + 1 == len(todo) or todo[j + 1][1]["tid"] != c["tid"]:
            refs.unlink(missing_ok=True)
        D.log(f"full {key} (tid {c['tid']}): prep {t_prep:.1f} s, score {meta['score_seconds']} s, "
              f"self-gates H1 {len(done['H1']['self_gates'])} L1 {len(done['L1']['self_gates'])} | "
              f"({j + 1}/{len(todo)}) {(time.time() - t_start) / 3600:.3f} h | footprint now {L.footprint_now_mb()} MB, "
              f"peak {L.peak_footprint_mb()} MB")
        if arbitrated:                                     # the float64 CPU engine's memory is only returned at exit
            D.log("full: engine process ends after a C12 float64 arbitration (recycled by the parent)")
            return


def score_one(z, meta, vser):
    """Per p: the primary (chi^2 + own v) and chi^2-only network score (coh2t_reduce.network_score, 3f3a60e), and
    the chosen anchor's rho_net, chi2_r(H1), chi2_r(L1) as coh2t_k2diag._score records them (the V4 parity fields).
    H1 and L1 v are read on their own segments (decoys are time-slid pairs)."""
    import coh2t
    import coh2t_reduce as RD
    from pycbc.psd.variation import find_trigger_value
    gH, gL = meta["gps"]["H1"], meta["gps"]["L1"]
    dl = (np.arange(-D.DELTA, D.DELTA + 1) + D.DELTA) / FS
    Hg, Lg = z["raw_H_gps"], z["raw_L_gps0"][:, None] + dl[None, :]
    vH = np.atleast_1d(find_trigger_value(vser["H1"], (Hg - gH) * FS, float(gH), FS)).reshape(Hg.shape)
    vL = np.atleast_1d(find_trigger_value(vser["L1"], ((Lg - gL) * FS).ravel(), float(gL), FS)).reshape(Lg.shape)
    assert np.isfinite(vH).all() and np.isfinite(vL).all(), "non-finite v"
    args = tuple(z[f"raw_{k}"][None].astype(np.float64) for k in ("H_rho", "H_chi2", "L_rho", "L_chi2"))
    out = {}
    for pj, p in enumerate(RD.P_BINS):
        dof = 2 * p - 2
        prim = float(RD.network_score(*args, vH[None], vL[None], coh2t.rho_hat, pj, p)[0])
        c2 = float(RD.network_score(*args, np.ones_like(vH)[None], np.ones_like(vL)[None], coh2t.rho_hat, pj, p)[0])
        rH = coh2t.rho_hat(z["raw_H_rho"], z["raw_H_chi2"][:, pj] / dof, vH)
        rL = coh2t.rho_hat(z["raw_L_rho"], z["raw_L_chi2"][:, pj, :] / dof, vL)
        tot = rH ** 2 + np.max(rL ** 2, axis=-1)
        k = int(np.argmax(tot))
        out[p] = dict(score=prim, score_chi2only=c2, anchor=k, rho_net=float(np.sqrt(tot[k])),
                      chi2r_H=float(z["raw_H_chi2"][k, pj] / dof),
                      chi2r_L=float(z["raw_L_chi2"][k, pj, int(np.argmax(rL[k] ** 2))] / dof))
    return out


def _vser_path(path):
    from pycbc.types import TimeSeries
    q = np.load(path)
    return TimeSeries(q["values"], delta_t=float(q["delta_t"]), epoch=float(q["start"]))


def _vser(key):
    return {det: _vser_path(WORK / f"v_{det}_{key}.npz") for det in ("H1", "L1")}


def reduce():
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        key, n = meta["key"], meta["candidates"][0]["n"]
        vser = _vser(key)
        rows.append(dict(key=key, n=n, kind=meta["orig_kind"], sweep_a=meta["sweep_a"], scale=meta["scale"],
                         self_gates={det: len(meta["prep"][det]["self_gates"]) for det in ("H1", "L1")},
                         scores=score_one(z, meta, vser)))
    res = dict(rows=rows, n=len(rows), out_dir=str(OUT), model="Claude Opus 5.5", env=L.stamp())
    D.atomic_json(OUT / "reduced.json", res)
    D.log(f"full reduce: {len(rows)} candidates -> {OUT / 'reduced.json'}")


PARITY_INJ = 755
PARITY_TOL = 1e-6


def parity():
    """V4 parity (registration C-A, §4): this production full path must reproduce coh2t_k2diag.py V4 (6470eeb) on
    the reference injection (tuning-set inj 755) to <= 1e-6 relative on rho^_net, chi^2_r(H1) and chi^2_r(L1) at
    every p. Engine pass in a process of its own; scoring with own v (pycbc) after it. Write-once."""
    global OUT
    OUT = D.OUT / "t2" / "v4parity"
    res_path = OUT / "v4parity.json"
    assert not res_path.exists(), "v4parity.json exists: write-once (one attempt)"
    (key, c), = [kc for kc in todo_list(("fg",)) if kc[1]["inj"] == PARITY_INJ]
    if not (OUT / f"{key}.npz").exists():
        subprocess.run([sys.executable, "-u", __file__, "parity_run", key], check=True)
    z = np.load(OUT / f"{key}.npz")
    mine = score_one(z, json.loads(str(z["meta"])), _vser(key))
    import coh2t_k2diag as K
    zk = np.load(D.OUT / "k2diag" / f"inj_{PARITY_INJ}.npz")
    vk = {det: _vser_path(K.DIAG / f"vV4_{det}_{PARITY_INJ}.npz") for det in ("H1", "L1")}
    ref = {str(p_): v for p_, v in K._score(zk, "V4", vk["H1"], vk["L1"], D.segments()[c["i"]]).items()}
    rows, worst = {}, 0.0
    for p in mine:
        d = {f: abs(mine[p][f] / ref[str(p)][f] - 1) for f in ("rho_net", "chi2r_H", "chi2r_L")}
        rows[p] = dict(mine={f: mine[p][f] for f in d}, v4={f: ref[str(p)][f] for f in d}, rel=d)
        worst = max(worst, *d.values())
    out = dict(inj=PARITY_INJ, key=key, tol=PARITY_TOL, worst_rel=worst, passed=bool(worst <= PARITY_TOL), per_p=rows,
               reference="coh2t_k2diag._score(V4) on results/coh2t/k2diag/inj_755.npz + state vV4 series (6470eeb)", model="Claude Opus 5.5",
               env=L.stamp())
    D.atomic_json(res_path, out)
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1))


def evaluate(p=16):
    """F2 on the full path (A1.2) at p: per family the pass fraction (primary, scored as the target), without v,
    the conservative count (a self-created gate counts as a pass) and the self-gate rate; the paired one-path-only
    counts against the shortcut's reduced scores; the drift-plant sweep table. Threshold: coh2t_reduce's cascade
    1/day threshold from the reduced background, unweighted (its evaluate_config with all segment weights 1)."""
    import coh2t_reduce as RD
    red = json.loads((OUT / "reduced.json").read_text())["rows"]
    bg_m, bg = RD.load_red(L_MAX, "bg")
    key = f"score_p{p}"
    thr = RD.cascade_threshold(bg, key)              # the same function t2_verdict.gates calls (its == cross-check)
    res = dict(p=p, thr_cascade=thr, families={}, sweep={})
    for fam in DECOYS:
        rows = [r for r in red if r["kind"] == fam]
        if not rows:
            continue
        s = np.array([r["scores"][str(p)]["score"] for r in rows])
        s0 = np.array([r["scores"][str(p)]["score_chi2only"] for r in rows])
        sg = np.array([r["self_gates"]["H1"] + r["self_gates"]["L1"] > 0 for r in rows])
        e = dict(n=len(rows), pass_fraction=float(np.mean(s > thr)), passed=bool(np.mean(s > thr) <= 0.02),
                 pass_fraction_without_v=float(np.mean(s0 > thr)),
                 conservative_pass_fraction=float(np.mean((s > thr) | sg)), self_gate_rate=float(np.mean(sg)))
        sc = RD.load_red(L_MAX, fam)
        if sc is not None:
            short = dict(zip([m["n"] for m in sc[0]], sc[1][key]))
            fp = {r["n"]: bool(v > thr) for r, v in zip(rows, s)}
            both = [n for n in fp if n in short]
            e["paired"] = dict(n=len(both), shortcut_only=int(sum(short[n] > thr and not fp[n] for n in both)),
                               full_only=int(sum(fp[n] and not short[n] > thr for n in both)))
        res["families"][fam] = e
    for a in SWEEP_A:
        rows = [r for r in red if r["kind"] == "sweep" and r["sweep_a"] == a]
        if rows:
            s = np.array([r["scores"][str(p)]["score"] for r in rows])
            s0 = np.array([r["scores"][str(p)]["score_chi2only"] for r in rows])
            res["sweep"][str(a)] = dict(n=len(rows), with_v=float(np.mean(s > thr)), without_v=float(np.mean(s0 > thr)),
                                        self_gate_rate=float(np.mean([r["self_gates"]["H1"] + r["self_gates"]["L1"] > 0
                                                                      for r in rows])))
    res.update(model="Claude Opus 5.5", env=L.stamp())
    D.atomic_json(OUT / "f2_full_eval.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "prep":
        prep(a[2], a[3], a[4])
    elif a[1] == "run":
        run(a[2], a[3] if len(a) > 3 else None)
    elif a[1] == "run_keys":
        _run([(k, cand_for(k)) for k in json.loads(Path(a[2]).read_text())])
    elif a[1] == "reduce":
        reduce()
    elif a[1] == "evaluate":
        evaluate()
    elif a[1] == "parity":
        parity()
    elif a[1] == "parity_run":
        OUT = D.OUT / "t2" / "v4parity"
        _run([(a[2], cand_for(a[2]))])
    else:
        raise SystemExit(__doc__)
