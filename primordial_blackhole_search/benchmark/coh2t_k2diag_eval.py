"""Evaluation of the post-result K2 diagnosis (reports/stepT_k2_diagnosis.md, predictions at 789b4ab, addendum 1 at
a888dfd). Reads results/coh2t/k2diag/inj_*.npz written by coh2t_k2diag.py run; writes k2diag/eval.json.
Separate file so the running diagnosis (whose prep children re-read coh2t_k2diag.py) is never edited mid-run.

  python benchmark/coh2t_k2diag_eval.py            # identity checks, factorial, 15-injection K2, test F, gate diff
  python benchmark/coh2t_k2diag_eval.py headroom   # test H: R_tune with fg scores corrected by the fitted bias
"""
import csv
import json
import sys

import numpy as np

import coh2t
import coh2t_drive as D
import coh2t_k2diag as K

FS, P = D.FS, (4, 8, 16)
DL = (np.arange(-D.DELTA, D.DELTA + 1) + D.DELTA) / FS
SIDES = ("short", "V0", "V1", "V2", "V3", "V4")


def vser(path):
    from pycbc.types import TimeSeries
    q = np.load(path)
    return TimeSeries(q["values"], delta_t=float(q["delta_t"]), epoch=float(q["start"]))


def side_arrays(z, side, vs, gps):
    """Per-anchor, per-lag rho^ / newSNR-without-v / raw for one side, at every p (the reducer's network_score)."""
    from pycbc.psd.variation import find_trigger_value
    src = "V0" if side == "V1" else side
    Hg, Lg = z[f"{src}_H_gps"], z[f"{src}_L_gps0"][:, None] + DL[None, :]
    vH = np.atleast_1d(find_trigger_value(vs["H1"], (Hg - gps) * FS, float(gps), FS)).reshape(Hg.shape)
    vL = np.atleast_1d(find_trigger_value(vs["L1"], ((Lg - gps) * FS).ravel(), float(gps), FS)).reshape(Lg.shape)
    out = dict(H_gps=Hg, tmpl=z[f"{src}_tmpl"], lag=z[f"{src}_lag"], vH=vH, vL=vL, p={})
    for pj, pp in enumerate(P):
        dof = 2 * pp - 2
        cH, cL = z[f"{src}_H_chi2"][:, pj] / dof, z[f"{src}_L_chi2"][:, pj, :] / dof
        rH, rL = coh2t.rho_hat(z[f"{src}_H_rho"], cH, vH), coh2t.rho_hat(z[f"{src}_L_rho"], cL, vL)
        nH, nL = coh2t.rho_hat(z[f"{src}_H_rho"], cH, np.ones_like(vH)), coh2t.rho_hat(z[f"{src}_L_rho"], cL, np.ones_like(vL))
        out["p"][pp] = dict(rH=rH, rL=rL, nH=nH, nL=nL, cH=cH, cL=cL, oH=z[f"{src}_H_rho"], oL=z[f"{src}_L_rho"])
    return out


def at(s, pp, k, d):
    q = s["p"][pp]
    return dict(rho_hat=float(np.sqrt(q["rH"][k] ** 2 + q["rL"][k, d] ** 2)),
                newsnr=float(np.sqrt(q["nH"][k] ** 2 + q["nL"][k, d] ** 2)),
                raw=float(np.sqrt(q["oH"][k] ** 2 + q["oL"][k, d] ** 2)),
                chi2r_H=float(q["cH"][k]), chi2r_L=float(q["cL"][k, d]), vH=float(s["vH"][k]), vL=float(s["vL"][k, d]),
                tmpl=int(s["tmpl"][k]), lag=int(s["lag"][k]), H_gps=float(s["H_gps"][k]))


def argmax(s, pp):
    q = s["p"][pp]
    tot = q["rH"] ** 2 + np.max(q["rL"] ** 2, axis=-1)
    k = int(np.argmax(tot))
    return k, int(np.argmax(q["rL"][k] ** 2))


def load_all():
    sel = K.select()
    pl = D.load_plan()
    segs = D.segments()
    fgc = {c["inj"]: c for c in pl["candidates"] if c["kind"] == "fg"}
    rows = {}
    for inj in sel["injections"]:
        z = np.load(K.RES / f"inj_{inj}.npz")
        gps = segs[fgc[inj]["i"]]
        vn = {d: vser(D.STATE / "v" / f"v_{d}_{gps}.npz") for d in ("H1", "L1")}
        v1 = {d: vser(K.DIAG / f"vV1_{d}_{inj}.npz") for d in ("H1", "L1")}
        v4 = {d: vser(K.DIAG / f"vV4_{d}_{inj}.npz") for d in ("H1", "L1")}
        vmap = dict(short=vn, V0=vn, V1=v1, V2=vn, V3=vn, V4=v4)
        rows[inj] = dict(gps=gps, z=z, s={sd: side_arrays(z, sd, vmap[sd], gps) for sd in SIDES})
    return sel, rows


def rel(a, b):
    return a / b - 1


def main():
    sel, rows = load_all()
    rec = np.load(D.OUT / "K2_L128.npz")
    rec_i = {int(i): n for n, i in enumerate(rec["inj"])}
    orc = {int(r["id"]): float(r["snr_net"]) for r in csv.DictReader(open(D.B / "results" / "oracle_snr.csv"))}
    out = dict(identity={}, k2_15={}, factorial=[], F=[], gates={}, label="post-result diagnosis")
    # identity: V0 == short (by construction); short / V4 == the recorded K2 sides (determinism), the 12 only
    idm = dict(V0_vs_short=0.0, short_vs_record=0.0, V4_vs_record=0.0)
    for inj, r in rows.items():
        z = r["z"]
        for f in ("H_rho", "H_chi2", "L_rho", "L_chi2"):
            idm["V0_vs_short"] = max(idm["V0_vs_short"], float(np.max(np.abs(z[f"V0_{f}"] / z[f"short_{f}"] - 1))))
            if inj in rec_i:
                n = rec_i[inj]
                idm["short_vs_record"] = max(idm["short_vs_record"], float(np.max(np.abs(z[f"short_{f}"] / rec[f"short_{f}"][n] - 1))))
                idm["V4_vs_record"] = max(idm["V4_vs_record"], float(np.max(np.abs(z[f"V4_{f}"] / rec[f"real_{f}"][n] - 1))))
    out["identity"] = idm
    for pp in P:
        fails, worst = [], (0.0, None)
        for inj, r in rows.items():
            s_, f_ = at(r["s"]["short"], pp, *argmax(r["s"]["short"], pp)), at(r["s"]["V4"], pp, *argmax(r["s"]["V4"], pp))
            dv = {k: abs(rel(s_[k], f_[k])) for k in ("rho_hat", "chi2r_H", "chi2r_L")}
            m = max(dv.values())
            if m > 0.02:
                fails.append(inj)
            if m > worst[0]:
                worst = (m, inj)
        out["k2_15"][f"p{pp}"] = dict(n=len(rows), n_fail=len(fails), fails=fails, worst=worst[0], worst_inj=worst[1],
                                      passed=not fails)
    for inj, r in rows.items():
        for pp in P:
            f_ = at(r["s"]["V4"], pp, *argmax(r["s"]["V4"], pp))
            e = dict(inj=inj, p=pp, rho_opt=orc[inj])
            for sd in SIDES:
                a = at(r["s"][sd], pp, *argmax(r["s"][sd], pp))
                e[sd] = {k: rel(a[k], f_[k]) for k in ("rho_hat", "newsnr", "raw", "chi2r_H", "chi2r_L")}
            out["factorial"].append(e)
            # test F: freeze FULL's winning anchor (matched by H1 time) and L1 lag; evaluate both paths there
            kf, df = argmax(r["s"]["V4"], pp)
            sh = r["s"]["short"]
            ks = int(np.argmin(np.abs(sh["H_gps"] - r["s"]["V4"]["H_gps"][kf])))
            fs_, ff_ = at(sh, pp, ks, df), at(r["s"]["V4"], pp, kf, df)
            am = at(sh, pp, *argmax(sh, pp))
            out["F"].append(dict(inj=inj, p=pp, rho_opt=orc[inj], anchor_full=kf, anchor_short_matched=ks,
                                 dt_anchor_s=float(sh["H_gps"][ks] - r["s"]["V4"]["H_gps"][kf]),
                                 template_switch=bool(fs_["tmpl"] != ff_["tmpl"] or fs_["lag"] != ff_["lag"]),
                                 argmax_moved=bool(argmax(sh, pp) != (ks, df)),
                                 rho_ratio=fs_["raw"] / ff_["raw"], newsnr_ratio=fs_["newsnr"] / ff_["newsnr"],
                                 rho_hat_ratio=fs_["rho_hat"] / ff_["rho_hat"],
                                 sqrt_v_ratio=float(np.sqrt(np.hypot(ff_["vH"], ff_["vL"]) / np.hypot(fs_["vH"], fs_["vL"]))),
                                 vH_f_over_s=ff_["vH"] / fs_["vH"], vL_f_over_s=ff_["vL"] / fs_["vL"],
                                 chi2H_frozen=rel(fs_["chi2r_H"], ff_["chi2r_H"]), chi2L_frozen=rel(fs_["chi2r_L"], ff_["chi2r_L"]),
                                 chi2H_argmax=rel(am["chi2r_H"], at(r["s"]["V4"], pp, kf, df)["chi2r_H"]),
                                 chi2L_argmax=rel(am["chi2r_L"], at(r["s"]["V4"], pp, kf, df)["chi2r_L"])))
        for det in ("H1", "L1"):
            own = json.loads((D.K2_DIR / f"gates_{det}_{inj}.json").read_text())
            noise = json.loads((D.B / "state" / "realbg" / f"gates_{det}_{r['gps']}.json").read_text())
            out["gates"][f"{det}_{inj}"] = dict(n_noise=len(noise), n_own=len(own),
                                                only_own=sorted(set(own) - set(noise)), only_noise=sorted(set(noise) - set(own)))
    (K.RES / "eval.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(dict(identity=out["identity"], k2_15=out["k2_15"]), indent=1, default=float))


def headroom():
    """Test H: fit b(rho_opt) = c rho_opt^2 to the shortcut's rho^ excess (all 15, all p, through the origin), divide
    every fg score (rho^_net^2) by (1 + b)^2, re-run the unchanged evaluate_config with the same seeds."""
    import coh2t_reduce as R
    ev = json.loads((K.RES / "eval.json").read_text())
    x = np.array([e["rho_opt"] for e in ev["factorial"]]) ** 2
    y = np.array([e["short"]["rho_hat"] for e in ev["factorial"]])
    c = float(np.sum(x * y) / np.sum(x * x))
    segs = json.loads((R.B / "manifest.json").read_text())["test"]
    st = json.loads((R.B / "state" / "realbg" / "caught.json").read_text())
    oracle = {int(r["id"]): float(r["snr_net"]) for r in csv.DictReader(open(R.B / "results" / "oracle_snr.csv"))}
    q = {int(r["id"]): min(float(r["mass1"]), float(r["mass2"])) / max(float(r["mass1"]), float(r["mass2"]))
         for r in csv.DictReader(open(R.B / "injections.csv"))}
    ctx = dict(segs=segs, rows=st["rows"], y1bg=R.y1_background(segs), oracle=oracle, q=q)
    ctx["red"] = {k: R.load_red(128, k) for k in ("bg", "fg", "twin", "null", "wrong", "dec_sg", "dec_train",
                                                 "dec_drift", "k1mc")}
    fm, fg = ctx["red"]["fg"]
    b = np.array([c * oracle[m["inj"]] ** 2 for m in fm])
    fg2 = dict(fg)
    for pp in P:
        fg2[f"score_p{pp}"] = fg[f"score_p{pp}"] / (1 + b) ** 2
    out = dict(c=c, b_at_rho_opt={str(r): c * r * r for r in (10, 15, 25, 40, 67)}, configs=[])
    for pp in P:
        base = R.evaluate_config(128, pp, ctx, np.random.default_rng([20261126, 128, pp]))
        ctx2 = dict(ctx, red=dict(ctx["red"], fg=(fm, fg2)))
        corr = R.evaluate_config(128, pp, ctx2, np.random.default_rng([20261126, 128, pp]))
        thr = base["thr_cascade"]
        cross = int(np.sum((fg[f"score_p{pp}"] > thr) & (fg2[f"score_p{pp}"] <= thr)))
        out["configs"].append(dict(p=pp, R_base=base["R_tune"], ci_base=base["ci90"], R_corr=corr["R_tune"],
                                   ci_corr=corr["ci90"], fg_crossing_below_thr=cross))
    (K.RES / "headroom.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    headroom() if sys.argv[1:] == ["headroom"] else main()
