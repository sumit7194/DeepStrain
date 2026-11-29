"""Post-result K2 diagnosis at L128 (the Bridge / Sumit 2026-11-29; predictions committed first in
reports/stepT_k2_diagnosis.md at 789b4ab). A conditioning factorial between the shortcut (noise gates, PSD and v; the
signal added after conditioning) and the full path (own gates, PSD and v), each variant scored by the unchanged engine
path (coh2t_drive.candidate) on the same box:
  V0 noise gates, noise PSD, noise v        V2 noise gates, own PSD (from injected noise-gated strain), noise v
  V1 = V0 with v from the injected strain   V3 own gates, noise PSD, noise v        V4 own gates, own PSD, own v
Also the registered 15-injection K2 (the 12 plus 3 by the committed completion rule), labelled post-result.
Never writes under results/coh2t/K2_L128.npz or state/coh2c/; outputs in results/coh2t/k2diag/.

  python benchmark/coh2t_k2diag.py select        # the 15 (write-once)
  python benchmark/coh2t_k2diag.py run           # engine pass, resumable per injection
  python benchmark/coh2t_k2diag.py eval          # factorial table, the 15-injection K2, inj 157 anchor table
  python benchmark/coh2t_k2diag.py analytic      # (b): PSD-part delta rho / rho at L = 64, 128, 384 from the filters
"""
import hashlib
import json
import subprocess
import sys

import numpy as np

import coh2t_drive as D

L, B, FS, N = D.L, D.B, D.FS, None
DIAG = D.STATE / "k2diag"
RES = D.OUT / "k2diag"
L_MAX = 128
VARS = ("V0", "V2", "V3", "V4")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def select():
    out = RES / "selection.json"
    if out.exists():
        return json.loads(out.read_text())
    import injections as I
    twelve = json.loads((D.K2_DIR / "k2_selection.json").read_text())["injections"]
    pl = D.load_plan()
    tab = L._table()
    fg = [c for c in pl["candidates"] if c["kind"] == "fg" and c["valid"]]
    mc = {c["inj"]: I.chirp_mass(tab[c["inj"]]["mass1"], tab[c["inj"]]["mass2"]) for c in fg}
    t1, t2 = np.quantile(list(mc.values()), [1 / 3, 2 / 3])          # k2select's terciles (same fg set)
    rng = np.random.default_rng([D.SEED, 5, 15])
    add = []
    for lo, hi in ((0, t1), (t1, t2), (t2, 9)):
        cell = sorted(c["inj"] for c in fg if lo <= mc[c["inj"]] < hi and c["inj"] not in twelve)
        add.append(int(cell[int(rng.integers(len(cell)))]))
    RES.mkdir(parents=True, exist_ok=True)
    sel = dict(twelve=twelve, added=add, injections=twelve + add, rule="reports/stepT_k2_diagnosis.md completion rule",
               label="post-result")
    out.write_text(json.dumps(sel, indent=1))
    return sel


def prep(det, gps, inj):
    """Child (pycbc, no torch): the four variants' double-whitened series + snippet-grid filters, and the v series
    of the injected strain under the noise gates (V1) and its own gates (V4). The noise-only series is rebuilt the
    same way and checked against the committed hash record (the identity anchor for V0)."""
    import injections as I
    import realbg_cascade as R
    import coh2t
    from lowmem_psd import estimate_psd
    from pycbc.psd.variation import calc_filt_psd_variation
    from pycbc.types import TimeSeries
    gps, inj = int(gps), int(inj)
    DIAG.mkdir(parents=True, exist_ok=True)
    tag = f"{det}_{inj}"
    if (DIAG / f"done_{tag}").exists():
        return
    x0 = np.load(B / "data" / f"{det}_{gps}.npy").astype(np.float64)
    s_, s0, _, _ = R._injection_template(L._table()[inj], det, gps)
    xs = x0 + I.add_signal(np.zeros(R.N), gps, s_, s0)
    del s_
    g_n = R.gate_window(det, gps)[0].astype(np.float32)
    g_o = D._gate_window(json.loads((D.K2_DIR / f"gates_{tag}.json").read_text()), gps).astype(np.float32)
    w_n = R.whiten_filter(D.psd_from_kernel(det, gps))

    def ww(x, g, w):
        return np.fft.irfft(np.fft.rfft(x * g) * w * w, n=R.N).astype(np.float32)
    want = json.loads((B / "results" / "coh2t" / "series_sha256.json").read_text())
    noise_ww = ww(x0, g_n, w_n)
    np.save(DIAG / f"noise_{tag}.npy", noise_ww)
    ok = sha(DIAG / f"noise_{tag}.npy") == want[f"ww_{det}_{gps}.npy"]
    del noise_ww
    np.save(DIAG / f"noisewsnip_{tag}.npy", w_n[::8].copy())
    w_v2 = R.whiten_filter(estimate_psd(xs * g_n))
    w_v4 = R.whiten_filter(estimate_psd(xs * g_o))
    for var, g, w in (("V0", g_n, w_n), ("V2", g_n, w_v2), ("V3", g_o, w_n), ("V4", g_o, w_v4)):
        np.save(DIAG / f"{var}_{tag}.npy", ww(xs, g, w))
        np.save(DIAG / f"{var}wsnip_{tag}.npy", w[::8].copy())
    for var, g in (("V1", g_n), ("V4", g_o)):
        pv = calc_filt_psd_variation(TimeSeries(xs * g, delta_t=1.0 / FS, epoch=gps), **coh2t.V_ARGS)
        np.savez(DIAG / f"v{var}_{tag}.npz", values=np.asarray(pv.numpy(), np.float64), start=float(pv.start_time),
                 delta_t=float(pv.delta_t))
    (DIAG / f"done_{tag}").write_text(json.dumps(dict(noise_ww_matches_record=bool(ok),
                                                       n_gates_noise=int(np.sum(g_n < 1)),
                                                       n_gates_own=int(np.sum(g_o < 1)))))
    print(f"k2diag prep {tag}: noise ww matches record {ok} | footprint {L.peak_footprint_mb()} MB", flush=True)


def run():
    sel = select()["injections"]
    pl = D.load_plan()
    segs = D.segments()
    fgc = {c["inj"]: c for c in pl["candidates"] if c["kind"] == "fg"}
    dev = L.pick_dev()
    sign = json.loads((L.OUT / "E1_phase_model.json").read_text())["sign"]
    eng, fine = L.Engine(dev, 4.0, 1), D.Fine(dev)
    RES.mkdir(parents=True, exist_ok=True)
    for inj in sel:
        out = RES / f"inj_{inj}.npz"
        if out.exists():
            continue
        c = fgc[inj]
        assert c["iL"] == c["i"], "fg is zero-lag: one segment for both detectors"
        gps = segs[c["i"]]
        for det in ("H1", "L1"):
            subprocess.run([sys.executable, "-u", str(D.__file__), "k2gates", det, str(gps), str(inj)], check=True)
            subprocess.run([sys.executable, "-u", __file__, "prep", det, str(gps), str(inj)], check=True)
        subprocess.run([sys.executable, "-u", str(D.__file__), "chunk", str(L_MAX), str(c["tid"]), "fg"], check=True)
        box = D.Box(c["tid"], L_MAX, dev, eng, sign,
                    np.load(D.STATE / "chunk" / f"refs_L{L_MAX}_tid{c['tid']:04d}.npy"))
        sig = {det: np.load(f) for det, f in D.extra_files(c).items()}

        def ser(var):
            if var == "noise":
                return lambda det, g: (np.load(DIAG / f"noise_{det}_{inj}.npy", mmap_mode="r"),
                                       np.load(DIAG / f"noisewsnip_{det}_{inj}.npy"), {})
            return lambda det, g: (np.load(DIAG / f"{var}_{det}_{inj}.npy", mmap_mode="r"),
                                   np.load(DIAG / f"{var}wsnip_{det}_{inj}.npy"), {})
        res = dict(short=D.candidate(box, fine, ser("noise"), c, sig))
        for var in VARS:
            res[var] = D.candidate(box, fine, ser(var), dict(c, kind="k2real"))
        keys = [k for k in res["short"] if all(k in res[v] for v in VARS)]
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, **{f"{side}_{k}": np.asarray(res[side][k]) for side in res for k in keys})
        tmp.rename(out)
        for det in ("H1", "L1"):
            for var in ("noise",) + VARS:
                (DIAG / f"{var}_{det}_{inj}.npy").unlink(missing_ok=True)
        for f in list(D.extra_files(c).values()) + [D.STATE / "chunk" / f"refs_L{L_MAX}_tid{c['tid']:04d}.npy"]:
            f.unlink(missing_ok=True)
        D.log(f"k2diag inj {inj}: done | footprint {L.peak_footprint_mb()} MB")


def _score(z, side, vser_H, vser_L, gps):
    """k2eval's per-side reweighting, unchanged, for one side with the given v series."""
    import coh2t
    from pycbc.psd.variation import find_trigger_value
    dl = (np.arange(-D.DELTA, D.DELTA + 1) + D.DELTA) / FS
    Hg, Lg = z[f"{side}_H_gps"], z[f"{side}_L_gps0"][:, None] + dl[None, :]
    vH = np.atleast_1d(find_trigger_value(vser_H, (Hg - gps) * FS, float(gps), FS)).reshape(Hg.shape)
    vL = np.atleast_1d(find_trigger_value(vser_L, ((Lg - gps) * FS).ravel(), float(gps), FS)).reshape(Lg.shape)
    res = {}
    for pj, pp in enumerate(D.P_BINS if hasattr(D, "P_BINS") else (4, 8, 16)):
        dof = 2 * pp - 2
        rH = coh2t.rho_hat(z[f"{side}_H_rho"], z[f"{side}_H_chi2"][:, pj] / dof, vH)
        rL = coh2t.rho_hat(z[f"{side}_L_rho"], z[f"{side}_L_chi2"][:, pj, :] / dof, vL)
        tot = rH ** 2 + np.max(rL ** 2, axis=-1)
        k = int(np.argmax(tot)); d = int(np.argmax(rL[k] ** 2))
        per_anchor = [dict(rho_net=float(np.sqrt(tot[a])), chi2r_H=float(z[f"{side}_H_chi2"][a, pj] / dof),
                           chi2r_L=float(z[f"{side}_L_chi2"][a, pj, int(np.argmax(rL[a] ** 2))] / dof))
                      for a in range(len(tot))]
        res[pp] = dict(per_anchor[k], anchor=k, per_anchor=per_anchor,
                       raw_rho_net=float(np.sqrt(z[f"{side}_H_rho"][k] ** 2 + z[f"{side}_L_rho"][k, d] ** 2)))
    return res


def evaluate():
    from pycbc.types import TimeSeries
    sel = select()
    pl = D.load_plan()
    segs = D.segments()
    fgc = {c["inj"]: c for c in pl["candidates"] if c["kind"] == "fg"}

    def vser(path):
        q = np.load(path)
        return TimeSeries(q["values"], delta_t=float(q["delta_t"]), epoch=float(q["start"]))
    rows = []
    for inj in sel["injections"]:
        z = np.load(RES / f"inj_{inj}.npz")
        gps = segs[fgc[inj]["i"]]
        vn = {det: vser(D.STATE / "v" / f"v_{det}_{gps}.npz") for det in ("H1", "L1")}
        v1 = {det: vser(DIAG / f"vV1_{det}_{inj}.npz") for det in ("H1", "L1")}
        v4 = {det: vser(DIAG / f"vV4_{det}_{inj}.npz") for det in ("H1", "L1")}
        sides = dict(short=_score(z, "short", vn["H1"], vn["L1"], gps), V0=_score(z, "V0", vn["H1"], vn["L1"], gps),
                     V1=_score(z, "V0", v1["H1"], v1["L1"], gps), V2=_score(z, "V2", vn["H1"], vn["L1"], gps),
                     V3=_score(z, "V3", vn["H1"], vn["L1"], gps), V4=_score(z, "V4", v4["H1"], v4["L1"], gps))
        prep_info = {det: json.loads((DIAG / f"done_{det}_{inj}").read_text()) for det in ("H1", "L1")}
        rows.append(dict(inj=inj, added=inj in sel["added"], prep=prep_info, sides=sides))
    out = dict(rows=rows, label="post-result diagnosis; K2 verdict at L128 stays as recorded",
               model="Claude Opus 5.5")
    (RES / "k2diag.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"k2diag eval: {len(rows)} injections -> {RES / 'k2diag.json'}")


def analytic():
    """(b): the PSD part of delta rho / rho, -1/2-order estimate from the stored snippet-grid filters,
    rho^2 ~ sum |h|^2 w^2 with |h|^2 ~ f^(-7/3) over [f(t_c - L), F_HI] (Newtonian f(tau))."""
    import injections as I
    sel = select()["injections"]
    tab = L._table()
    f = np.arange(len(np.load(DIAG / f"noisewsnip_H1_{sel[0]}.npy"))) * (FS / D.NS)
    out = {}
    for inj in sel:
        mc = I.chirp_mass(tab[inj]["mass1"], tab[inj]["mass2"]) * 4.925490947e-6      # G M_sun / c^3 (s)
        o = {}
        for det in ("H1", "L1"):
            wn = np.load(DIAG / f"noisewsnip_{det}_{inj}.npy"); wo = np.load(DIAG / f"V2wsnip_{det}_{inj}.npy")
            for Lw in (64, 128, 384):
                f_lo = (5 / Lw) ** 0.375 / (8 * np.pi) * mc ** (-0.625)
                m = (f >= max(f_lo, L.F_LO)) & (f <= L.F_HI) & (wn > 0)
                h2 = f[m] ** (-7 / 3)
                o[f"{det}_L{Lw}"] = float(np.sqrt(np.sum(h2 * wo[m] ** 2) / np.sum(h2 * wn[m] ** 2)) - 1)
        out[inj] = o
    (RES / "analytic_L.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(*sys.argv[2:5])
    else:
        dict(select=lambda: print(json.dumps(select())), run=run, eval=evaluate, analytic=analytic)[cmd]()
