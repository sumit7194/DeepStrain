"""T2 §3.1 (reports/stepT2_registration.md, a8d82a2): the C11 on-grid control at the TRUE lag, its must-fail plant,
and the plant's noise-free sizing check. Tuning set, L_max 128, p = 16. Reuses the driver's own functions
(allen_signal, prepare, peaks_one, band_series, chi2_of; coh2t_drive at a63cb26); production code is unchanged.

The 200 allen_on injections of step T (plan.json, same parameters, same twin noise) are each evaluated per detector:
  * best template = the noise-free argmax over the box (the on-grid template itself; recorded);
  * true lag      = that template's noise-free peak lag (the injection's own position);
  * chi^2 at p = 16 from band_series at the true lag; the peak-lag value (step T's C11(a)) is also kept, reported.
Plant: band jj of the reference's 16 equal-power bands is scaled by (1 + a s_jj), s = +1, -1, +1, ... (zero-sum), with
a = sqrt(3) / rho per injection, so the noise-free excess is p * sum|d_j|^2 = rho^2 a^2 = 3.0 at p = 16.

  python benchmark/coh2t_c11true.py sizing     # noise-free, planted: mean excess must be 3.0 within 2 %
  python benchmark/coh2t_c11true.py plant      # noisy, planted, true lag: the gate must FAIL (registered: >= 4 SE)
  python benchmark/coh2t_c11true.py valid      # noisy, unplanted, true lag: |mean - 30| <= 3 SE, H1 and L1
Writes results/coh2t/t2/c11true_<mode>.json (write-once per mode).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

import coh2t_drive as D
import dataset as DS  # noqa: E402  (T2 data-set switch; installs the fresh-set guard)

L, FS, NS = D.L, D.FS, D.NS
L_MAX, P = 128, 16
OUTD = D.OUT / "t2"


def plant_factor(box, fine, r_nf, j, a):
    """Per-bin multiplicative factor on the snippet grid: (1 + a s_jj) over band jj of reference j's 16 bands."""
    fac = np.ones(NS // 2 + 1)
    for jj, (lo, hi) in enumerate(r_nf["refs"][j]["edges16"]):
        fac[fine.kb[lo:hi]] = 1.0 + a * (1 if jj % 2 == 0 else -1)
    return fac


def one(box, fine, c, w_snip_of, twin, mode):
    segs = D.segments()
    out = {}
    for det, si in (("H1", c["i"]), ("L1", c["iL"])):
        w_snip = w_snip_of(det, segs[si])
        ysn_n, kappa = D.noise_spectrum(c, twin[det])
        par = c["inj_par"][det]
        lo = D.snippet_start(c["i_c"])
        n_inj = c["i_c"] - lo + int(round(par["dt"] * FS))
        tsel = min(int(par["u"] * box.n), box.n - 1)
        coef, j = box.gr["coeffs"][tsel], int(box.ref_of[tsel])
        rho = float(par["rho"])
        ys = D.allen_signal(box, w_snip, coef, rho, n_inj, box.sign, j)
        r_nf = D.prepare(box, fine, ys, kappa, w_snip, c["i_c"])
        a = float(np.sqrt(3.0) / rho)
        if mode in ("sizing", "plant"):
            ys = ys * plant_factor(box, fine, r_nf, j, a)
            r_nf = D.prepare(box, fine, ys, kappa, w_snip, c["i_c"])
        tp, tl = D.peaks_one(box, r_nf)
        best = int(np.argmax(tp))
        n_true = r_nf["i_s"] - box.eng.half + int(tl[best])
        if mode == "sizing":
            rho_obs, ch = D.chi2_of(D.band_series(box, fine, r_nf, best, n_true)[D.DELTA])
            out[det] = dict(rho=rho, a=a, best=best, on_found=bool(best == tsel), rho_obs=float(rho_obs),
                            chi2_true=float(ch[P]), excess=float(ch[P]))
            continue
        r = D.prepare(box, fine, ysn_n + ys, kappa, w_snip, c["i_c"])
        _, tln = D.peaks_one(box, r)
        n_peak = r["i_s"] - box.eng.half + int(tln[best])
        rho_t, ch_t = D.chi2_of(D.band_series(box, fine, r, best, n_true)[D.DELTA])
        rho_p, ch_p = D.chi2_of(D.band_series(box, fine, r, best, n_peak)[D.DELTA])
        out[det] = dict(rho=rho, a=a if mode == "plant" else 0.0, best=best, on_found=bool(best == tsel),
                        lag_true=int(n_true), lag_peak=int(n_peak), rho_true=float(rho_t), rho_peak=float(rho_p),
                        chi2_true=float(ch_t[P]), chi2_peak=float(ch_p[P]))
    return out


def plant_caught(rec):
    """T2 A6.2, Reading A (the Bridge's ruling of 2026-11-30, 3d83c19): the plant is caught when the registered
    true-lag gate FAILS it, i.e. |mean - 30| > 3 SE in H1 OR L1. Recomputed from the per-detector entries; the file's
    own `caught` field (every detector) is an unregistered criterion and is not read."""
    assert rec.get("mode") == "plant", "not a plant record"
    ent = [rec[f"{d}_true"] for d in ("H1", "L1")]
    if not all(np.isfinite(e["mean"]) and np.isfinite(e["se"]) and e["se"] > 0 for e in ent):
        return False                         # a NaN / zero-SE plant statistic is not a catch (fails closed; review m3)
    return not all(e["within_3se"] for e in ent)


def main(mode):
    assert mode in ("sizing", "plant", "valid")
    OUTD.mkdir(parents=True, exist_ok=True)
    out_f = OUTD / f"c11true_{mode}.json"
    assert not out_f.exists(), f"{out_f.name} exists: write-once"
    if mode == "plant":
        sz = json.loads((OUTD / "c11true_sizing.json").read_text())
        assert sz["passed"], "the noise-free sizing check has not passed: the plant may not run (T2 §3.1)"
    if mode == "valid":
        assert (OUTD / "c11true_plant.json").exists(), "the plant runs before the validation (T2 §3.1)"
        if not plant_caught(json.loads((OUTD / "c11true_plant.json").read_text())):
            stub = DS.SET == "fresh_stub" and os.environ.get("T2_STUB_NOCOMMIT") == "1"   # tests only
            assert stub, "the C11 true-lag plant was NOT caught: the gate is broken, STOP (T2 §3.1, A6.2)"
            print("STUB: plant not caught on capped stub inputs; a real run STOPS here (T2 §3.1, A6.2). The validation "
                  "runs below only to exercise the code path.", flush=True)
    pl = D.load_plan()
    cands = [c for c in pl["candidates"] if c["kind"] == "allen_on" and c["valid"]]
    by_box = {}
    for c in cands:
        by_box.setdefault(c["tid"], []).append(c)
    dev = L.pick_dev()
    sign = json.loads(DS.E1.read_text())["sign"]
    eng, fine = L.Engine(dev, 4.0, 1), D.Fine(dev)

    def w_snip_of(det, gps):
        return np.load(L.STATE / f"wsnip_{L.ww_tag(det, gps)}.npy")
    rows, t0 = [], time.time()
    for nb, (tid, cs) in enumerate(sorted(by_box.items())):
        subprocess.run([sys.executable, "-u", str(D.__file__), "chunk", str(L_MAX), str(tid), "allen_on"], check=True)
        box = D.Box(tid, L_MAX, dev, eng, sign, np.load(D.STATE / "chunk" / f"refs_L{L_MAX}_tid{tid:04d}.npy"))
        for c in cs:
            twin = {det: np.load(f) for det, f in D.extra_files(c).items()}
            rows.append(dict(n=c["n"], tid=tid, **{f"{d}_{k}": v for d, rec in one(box, fine, c, w_snip_of, twin, mode).items()
                                                for k, v in rec.items()}))
        for c in cs:
            for f in D.extra_files(c).values():
                f.unlink(missing_ok=True)
        (D.STATE / "chunk" / f"refs_L{L_MAX}_tid{tid:04d}.npy").unlink(missing_ok=True)
        D.log(f"c11true {mode}: box {nb + 1}/{len(by_box)} ({len(rows)} inj) | footprint {L.peak_footprint_mb()} MB")
    res = dict(mode=mode, l_max=L_MAX, p=P, n=len(rows), seconds=round(time.time() - t0, 1),
               peak_footprint_mb=L.peak_footprint_mb(), rows=rows, model="Claude Opus 5.5", env=L.stamp())
    for det in ("H1", "L1"):
        if mode == "sizing":
            x = np.array([r_[f"{det}_excess"] for r_ in rows])
            res[det] = dict(mean_excess=float(x.mean()), ratio=float(x.mean() / 3.0), min=float(x.min()), max=float(x.max()),
                            on_found=float(np.mean([r_[f"{det}_on_found"] for r_ in rows])))
        else:
            for lag in ("true", "peak"):
                x = np.array([r_[f"{det}_chi2_{lag}"] for r_ in rows])
                se = float(x.std(ddof=1) / np.sqrt(len(x)))
                res[f"{det}_{lag}"] = dict(mean=float(x.mean()), se=se, z=float((x.mean() - 2 * (P - 1)) / se),
                                           within_3se=bool(abs(x.mean() - 2 * (P - 1)) <= 3 * se))
    if mode == "sizing":
        res["passed"] = bool(all(abs(res[d]["ratio"] - 1) <= 0.02 for d in ("H1", "L1")))
    elif mode == "plant":
        res["caught"] = bool(all(not res[f"{d}_true"]["within_3se"] for d in ("H1", "L1")))
        res["registered_prediction_4se"] = bool(all(res[f"{d}_true"]["z"] >= 4 for d in ("H1", "L1")))
    else:
        res["passed"] = bool(all(res[f"{d}_true"]["within_3se"] for d in ("H1", "L1")))
    tmp = out_f.with_suffix(".tmp")                       # atomic (A6.4): an output that exists is complete
    tmp.write_text(json.dumps(res, indent=1, default=float))
    os.replace(tmp, out_f)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
