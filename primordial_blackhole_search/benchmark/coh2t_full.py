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

  python benchmark/coh2t_full.py run <kinds> [<limit per kind>]     score (engine process; pycbc only in children)
  python benchmark/coh2t_full.py reduce                             own-v scores per p (CPU, pycbc)
  python benchmark/coh2t_full.py prep <det> <gps> <n>               child: one detector's full-path series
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

L, B, FS = D.L, D.B, D.FS
L_MAX = 128
KINDS = ("fg", "wrong", "dec_sg", "dec_train", "dec_drift")
SELF_TOL_S = 0.5                 # PyCBC gate: window 0.25 s + taper 0.25 s (as realbg_cascade.gate_window)
WORK = D.STATE / "full"
OUT = Path(os.environ.get("COH2T_FULL_OUT", str(D.OUT / "t2" / "full")))


def cands(kinds):
    pl = D.load_plan()
    return {c["n"]: c for c in pl["candidates"] if c["kind"] in kinds and c["valid"]}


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


def prep(det, gps, n):
    """Child (pycbc, no torch): V4's conditioning of raw + extra for one detector of candidate n."""
    import coh2t
    import realbg_cascade as R
    from lowmem_psd import estimate_psd
    from pycbc.psd.variation import calc_filt_psd_variation
    from pycbc.strain.strain import detect_loud_glitches
    from pycbc.types import TimeSeries
    gps, n = int(gps), int(n)
    tag = f"{det}_{n}"
    if (WORK / f"done_{tag}.json").exists():
        return
    c = cands(KINDS)[n]
    t0 = time.time()
    x0 = np.load(B / "data" / f"{det}_{gps}.npy").astype(np.float64)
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
    assert all(k in KINDS for k in kinds), f"unknown kind in {kinds}"
    assert not D.c12_stop_file(L_MAX).exists(), "C12_STOP exists: no run until it is ruled on"
    pl = D.load_plan()
    segs = D.segments()
    todo = [c for c in pl["candidates"] if c["kind"] in kinds and c["valid"]]
    if limit is not None:
        todo = [c for k in kinds for c in [c_ for c_ in todo if c_["kind"] == k][: int(limit)]]
    todo.sort(key=lambda c: (c["tid"], c["kind"], c["n"]))
    dev = L.pick_dev()
    sign = json.loads((L.OUT / "E1_phase_model.json").read_text())["sign"]
    eng, fine = L.Engine(dev, 4.0, 1), D.Fine(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    D.log(f"full path L{L_MAX} {kinds}: {len(todo)} candidates on {dev} -> {OUT}")
    t_start, box, box_tid = time.time(), None, None
    for j, c in enumerate(todo):
        out = OUT / f"{c['kind']}_{c['n']}.npz"
        if out.exists():
            continue
        t0 = time.time()
        gps = {"H1": segs[c["i"]], "L1": segs[c["iL"]]}
        for det in ("H1", "L1"):
            subprocess.run([sys.executable, "-u", __file__, "prep", det, str(gps[det]), str(c["n"])], check=True)
        t_prep = time.time() - t0
        refs = D.STATE / "chunk" / f"refs_L{L_MAX}_tid{c['tid']:04d}.npy"
        if box_tid != c["tid"]:
            if box is not None:
                del box
            if not refs.exists():
                subprocess.run([sys.executable, "-u", str(D.__file__), "chunk", str(L_MAX), str(c["tid"]), "null"],
                               check=True)
            box, box_tid = D.Box(c["tid"], L_MAX, dev, eng, sign, np.load(refs)), c["tid"]
        n = c["n"]

        def ser(det, g, _n=n):
            return (np.load(WORK / f"ww_{det}_{_n}.npy", mmap_mode="r"), np.load(WORK / f"wsnip_{det}_{_n}.npy"), {})
        cf = dict(c, kind="full")                          # no shortcut extra: the extra is inside the series
        t1 = time.time()
        res = D.score_kind(box, fine, ser, [cf], "full", None, L_MAX)
        meta, arrs = D.box_record(box, c["tid"], L_MAX, "full", [cf], res, t1)
        if meta.get("closure_max", 0.0) > D.CLOSURE_MAX:
            meta, arrs = D.c12_float64(c["tid"], L_MAX, f"full_{c['kind']}_{n}", [cf], sign, refs, ser, None,
                                       meta, arrs)
        assert meta.get("closure_max", 0.0) <= D.CLOSURE_MAX, \
            f"closure {meta['closure_max']:.2e} > {D.CLOSURE_MAX:g} for {c['kind']} {n}: correctness gate (C12)"
        done = {det: json.loads((WORK / f"done_{det}_{n}.json").read_text()) for det in ("H1", "L1")}
        meta.update(orig_kind=c["kind"], gps=gps, prep={det: {k: v for k, v in d.items()} for det, d in done.items()},
                    prep_seconds=round(t_prep, 1), score_seconds=round(time.time() - t1, 1),
                    scale=1.0 if c["kind"] in ("fg", "wrong") else shortcut_scale(c), self_tol_s=SELF_TOL_S)
        raw = {k: np.asarray(res[0][k]) for k in ("H_rho", "H_chi2", "L_rho", "L_chi2", "H_gps", "L_gps0")}
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, meta=json.dumps(meta), **{f"raw_{k}": v for k, v in raw.items()}, **arrs)
        os.replace(tmp, out)
        for det in ("H1", "L1"):
            for f in (f"ww_{det}_{n}.npy", f"wsnip_{det}_{n}.npy"):
                (WORK / f).unlink(missing_ok=True)
        if j + 1 == len(todo) or todo[j + 1]["tid"] != c["tid"]:
            refs.unlink(missing_ok=True)
        D.log(f"full {c['kind']} {n} (tid {c['tid']}): prep {t_prep:.1f} s, score {meta['score_seconds']} s, "
              f"self-gates H1 {len(done['H1']['self_gates'])} L1 {len(done['L1']['self_gates'])} | "
              f"({j + 1}/{len(todo)}) {(time.time() - t_start) / 3600:.3f} h | footprint {L.peak_footprint_mb()} MB")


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


def reduce():
    from pycbc.types import TimeSeries
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        n = meta["candidates"][0]["n"]
        vser = {}
        for det in ("H1", "L1"):
            q = np.load(WORK / f"v_{det}_{n}.npz")
            vser[det] = TimeSeries(q["values"], delta_t=float(q["delta_t"]), epoch=float(q["start"]))
        rows.append(dict(n=n, kind=meta["orig_kind"], scale=meta["scale"],
                         self_gates={det: len(meta["prep"][det]["self_gates"]) for det in ("H1", "L1")},
                         scores=score_one(z, meta, vser)))
    res = dict(rows=rows, n=len(rows), out_dir=str(OUT), model="Claude Opus 5.5", env=L.stamp())
    D.atomic_json(OUT / "reduced.json", res)
    D.log(f"full reduce: {len(rows)} candidates -> {OUT / 'reduced.json'}")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "prep":
        prep(a[2], a[3], a[4])
    elif a[1] == "run":
        run(a[2], a[3] if len(a) > 3 else None)
    elif a[1] == "reduce":
        reduce()
    else:
        raise SystemExit(__doc__)
