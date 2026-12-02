"""T2 fresh-stage gates and verdict (reports/stepT2_registration.md §4, §5, §6 steps 7-8; A1-A3). [model: Claude Opus 5.5]

  python benchmark/t2_verdict.py gates     every non-verdict gate -> results/coh2t/t2/t2_gates.json (write-once). Needs
                                           no R: it is committed BEFORE the verdict is computed (§6 step 7).
  python benchmark/t2_verdict.py verdict   refused unless t2_gates.json is committed and unchanged, and every gate
                                           passed; then R_fresh, its segment-block bootstrap and the §5 band
                                           -> results/coh2t/t2/t2_verdict.json (write-once).
The cascade's fg score is the FULL path's (C-A, coh2t_full); the shortcut's is reported beside it as an ablation.
"""
import csv
import json
import subprocess
import sys

import numpy as np

import coh2t_drive as D
import coh2t_reduce as RD
import dataset as DS

L_MAX, P = 128, 16
T2 = D.OUT / "t2"
GATES, VERDICT = T2 / "t2_gates.json", T2 / "t2_verdict.json"
OVERLAP_BAND = "INCONCLUSIVE"  # A6.9, the Bridge's ruling (B): where §5's SURVIVES and DIES clauses both hold


def context():
    segs = DS.segments()
    assert len(segs) == 24, f"{len(segs)} segments: coh2t_reduce's slides and bootstrap assume the registered 24"
    st = json.loads((DS.STATE / "realbg" / "caught.json").read_text())
    with open(DS.RESULTS / "oracle_snr.csv") as f:
        oracle = {int(r["id"]): float(r["snr_net"]) for r in csv.DictReader(f)}
    with open(DS.INJ) as f:
        q = {int(r["id"]): min(float(r["mass1"]), float(r["mass2"])) / max(float(r["mass1"]), float(r["mass2"]))
             for r in csv.DictReader(f)}
    ctx = dict(segs=segs, rows=st["rows"], y1bg=RD.y1_background(segs), oracle=oracle, q=q)
    ctx["red"] = {k: RD.load_red(L_MAX, k) for k in ("bg", "fg", "twin", "null", "wrong", "dec_sg", "dec_train",
                                                    "dec_drift")}
    assert ctx["red"]["bg"] and ctx["red"]["fg"] and ctx["red"]["twin"], "bg / fg / twin not reduced"
    return ctx


def verdict_inputs():
    """Every file verdict() reads to recompute R (A6.5): context() + the full path's reduced rows."""
    fs = [DS.MANIFEST, DS.STATE / "realbg" / "caught.json", DS.RESULTS / "oracle_snr.csv", DS.INJ, T2 / "full" / "reduced.json"]
    fs += [RD.OUT / "reduced" / f"L{L_MAX}_{k}.npz" for k in ("bg", "fg", "twin", "null", "wrong", "dec_sg", "dec_train",
                                                            "dec_drift")]
    fs += [DS.SUB / "y1" / f"bg_k{k}.csv" for k in range(RD.N_SLIDES)]
    return [f for f in fs if f.exists()]


def sha_of(files):
    import hashlib
    return {str(f.relative_to(DS.ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def non_finite(obj, path=""):
    """Key paths of every non-finite float in a json-able record (A6.8: the records keep bare Infinity/NaN tokens,
    so each is listed explicitly)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += non_finite(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += non_finite(v, f"{path}[{i}]")
    elif isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        out.append([path, repr(float(obj))])
    return out


def full_rows():
    return json.loads((T2 / "full" / "reduced.json").read_text())["rows"]


def with_full_fg(ctx):
    """ctx with the fg scores replaced by the full path's (same candidates, same order; rho_opt from the shortcut
    record, an injection property)."""
    fg_m, fg = ctx["red"]["fg"]
    by_n = {r["n"]: r for r in full_rows() if r["kind"] == "fg"}
    missing = [m["n"] for m in fg_m if m["n"] not in by_n]
    assert not missing, f"{len(missing)} fg candidates have no full-path score"
    new = dict(fg)
    for p in RD.P_BINS:
        new[f"score_p{p}"] = np.array([by_n[m["n"]]["scores"][str(p)]["score"] for m in fg_m])
        new[f"score_chi2only_p{p}"] = np.array([by_n[m["n"]]["scores"][str(p)]["score_chi2only"] for m in fg_m])
    out = dict(ctx)
    out["red"] = dict(ctx["red"], fg=(fg_m, new))
    return out


def f1_wrong_full(thr_c):
    """F1(b) on the full path (C-C): a pass is a score above the threshold OR a self-created gate (conservative)."""
    from scipy.stats import binom
    rows = [r for r in full_rows() if r["kind"] == "wrong"]
    n = len(rows)
    sg = [r["self_gates"]["H1"] + r["self_gates"]["L1"] > 0 for r in rows]
    passes = int(sum((r["scores"][str(P)]["score"] > thr_c) or s for r, s in zip(rows, sg)))
    xs = next(x for x in range(n + 1) if binom.sf(x, n, 1 / 1440) <= 0.01)
    return dict(n=n, passes=passes, x_star=xs, self_gated=int(sum(sg)), passed=bool(passes <= xs),
                note="F1(a) null carries no injection, so it is the same on both paths (shortcut record)")


def k2_fresh(ctx):
    """C-B, reported: shortcut-against-full rho^_net for the fg injections (all, and the k2select 15)."""
    short_m, short = ctx["red"]["fg"]
    by_n = {r["n"]: r for r in full_rows() if r["kind"] == "fg"}
    ratio = {m["inj"]: float(np.sqrt(max(short[f"score_p{P}"][j], 0)) /
                             np.sqrt(max(by_n[m["n"]]["scores"][str(P)]["score"], 1e-300)) - 1)
             for j, m in enumerate(short_m)}
    ro = dict(zip([m["inj"] for m in short_m], short["rho_opt_trunc_net"]))
    near = [v for i, v in ratio.items() if ro[i] <= 25]
    D.k2select()
    selrec = json.loads((D.K2_DIR / "k2_selection.json").read_text())
    sel = selrec["injections"]
    return dict(n_gated=selrec["n_gated"], selection_note=selrec.get("note"),all=dict(n=len(ratio), median=float(np.median(list(ratio.values())))),
                near_threshold_rho_opt_le_25=dict(n=len(near), median=float(np.median(near)) if near else None,
                                                  max_abs=float(np.max(np.abs(near))) if near else None,
                                                  within_1pc=bool(near and np.max(np.abs(near)) <= 0.01)),
                k2select_15={str(i): ratio[i] for i in sel if i in ratio}, reported_not_gate=True)


def gates():
    assert DS.FRESH, "T2 gates are computed on the fresh set"
    assert not GATES.exists(), f"{GATES.name} exists: write-once"
    ctx = context()
    bg = ctx["red"]["bg"][1]
    thr_c = RD.cascade_threshold(bg, f"score_p{P}")
    g = dict(thr_cascade=thr_c)
    g["main"] = RD.gates_at(with_full_fg(ctx), P, thr_c)                 # F1 shortcut, F2 shortcut, P1 on the full path
    # gates_at skips an absent kind and F1 passes an empty one (0 <= x*), so every registered entry must be present and
    # non-empty here: a missing family fails closed instead of passing vacuously (desk pass, 2026-12-01)
    want = ["F1_null", "F1_wrong", "F2_dec_sg", "F2_dec_train", "F2_dec_drift", "P1"]
    assert all(k in g["main"] for k in want), f"gate entries missing: {[k for k in want if k not in g['main']]}"
    assert all(g["main"][k]["n"] > 0 for k in want if k != "P1"), "an F1/F2 family is empty"
    g["P1_shortcut_reported"] = RD.gates_at(ctx, P, thr_c).get("P1")
    g["F1_wrong_full"] = f1_wrong_full(thr_c)
    assert g["F1_wrong_full"]["n"] > 0, "F1(b) full path: no wrong-template rows"
    assert g["F1_wrong_full"]["n"] == g["main"]["F1_wrong"]["n"], \
        f"F1(b): full-path n {g['F1_wrong_full']['n']} != shortcut n {g['main']['F1_wrong']['n']} (A6.8)"
    f2 = json.loads((T2 / "full" / "f2_full_eval.json").read_text())
    # the same computation on the same background, so the values must be EQUAL; == also holds when both are -inf (a
    # background too short for 1/day), where the earlier |a - b| test gave nan and failed (stub dry run, 2026-12-01)
    assert f2["thr_cascade"] == thr_c, f"F2 full-path threshold {f2['thr_cascade']} differs from {thr_c}"
    assert sorted(f2["families"]) == sorted(("dec_sg", "dec_train", "dec_drift")) and \
        all(e["n"] > 0 for e in f2["families"].values()), "F2 full path: a decoy family is missing or empty"
    n_bgv = sum(c["kind"] == "bg" and c["valid"] for c in D.load_plan()["candidates"])
    n_dec = min(DS.stub_cap("decoys"), n_bgv) if DS.stub_cap("decoys") else D.N_DECOY  # stub count cap (None outside fresh_stub): plan_fg's count
    for fam in ("dec_sg", "dec_train", "dec_drift"):                     # A6.8: n = 200 on each path
        assert g["main"][f"F2_{fam}"]["n"] == n_dec and f2["families"][fam]["n"] == n_dec, \
            f"F2 {fam}: shortcut n {g['main'][f'F2_{fam}']['n']}, full n {f2['families'][fam]['n']}, want {n_dec} (A6.8)"
    g["F2_full"] = f2
    k1 = json.loads((T2 / "k1mt_gate.json").read_text())
    g["K1"] = k1["gate_p16"]
    g["Allen"] = RD.allen(L_MAX)
    g["C11_true"] = json.loads((T2 / "c11true_valid.json").read_text())
    import coh2t_c11true as C11
    plant = json.loads((T2 / "c11true_plant.json").read_text())         # A6.2: a missed plant is a STOP (§3.1)
    g["C11_plant"] = dict(caught_reading_A=C11.plant_caught(plant), passed=C11.plant_caught(plant),
                          z={d: plant[f"{d}_true"]["z"] for d in ("H1", "L1")},
                          note="Reading A (3d83c19): caught = the registered gate fails, either detector outside 3 SE")
    g["N1"] = json.loads((D.OUT / "N1.json").read_text())
    g["C12"] = dict(stop_file=D.c12_stop_file(L_MAX).exists(), passed=not D.c12_stop_file(L_MAX).exists())
    g["V4_parity"] = dict(note="a tuning-set gate (inj 755), PASSED at worst rel 0.0, committed at f2885ec; recorded "
                               "here, not recomputed (its inputs are tuning-tree paths a fresh run may not open)")
    g["K2_report"] = k2_fresh(ctx)
    allen16 = {k: v for k, v in g["Allen"].items() if k.endswith(f"_p{P}") and not k.startswith("allen_on")}
    assert len(allen16) == 4, f"Allen off-grid and must-fail at p{P}, both detectors: got {sorted(allen16)}"
    ok = dict(main=all(v.get("passed", True) for v in g["main"].values()), F1_wrong_full=g["F1_wrong_full"]["passed"],
              Allen_p16=all(v["passed"] for v in allen16.values()),
              F2_full=all(e["passed"] for e in f2["families"].values()), K1=g["K1"]["passed"],
              C11_true=bool(g["C11_true"].get("passed")), C11_plant=g["C11_plant"]["passed"],
              N1=bool(g["N1"].get("passed")), C12=g["C12"]["passed"])
    g["passed_by_gate"], g["all_gates_passed"] = ok, all(ok.values())
    g["input_sha256"] = sha_of(verdict_inputs())                         # A6.5: verdict() must read the same bytes
    g.update(model="Claude Opus 5.5", env=D.L.stamp())
    g["non_finite_fields"] = non_finite(g)
    T2.mkdir(parents=True, exist_ok=True)
    tmp = GATES.with_suffix(".tmp")                                      # atomic (A6.4)
    tmp.write_text(json.dumps(g, indent=1, default=float))
    __import__("os").replace(tmp, GATES)
    print(json.dumps(dict(passed_by_gate=ok, all_gates_passed=g["all_gates_passed"]), indent=1))


def band_of(R, lo, hi):
    """§5's three frozen conditions, evaluated separately and recorded, then resolved by A6.9."""
    surv = bool(R >= 1.10 and lo > 1.00)
    dies = bool(R < 1.00 or hi < 1.10)
    side = "above" if R > hi else "below" if R < lo else None
    if surv and dies:
        band = OVERLAP_BAND               # A6.9: the bootstrap excludes its own point estimate; neither claim is licensed
    else:
        band = "SURVIVES" if surv else "DIES" if dies else "INCONCLUSIVE"   # the mirror (R < 1.00 < CI_lo) stays DIES
    cond = dict(survives_clause=surv, dies_clause=dies, band=band, overlap=surv and dies,
                mirror=bool(R < 1.00 and lo > 1.00), point_outside_ci90=side is not None, point_outside_side=side)
    if side is not None:
        cond["warning"] = (f"the point estimate R = {R:.4f} lies {side} its own 90 % bootstrap interval "
                           f"[{lo:.4f}, {hi:.4f}]: the bootstrap disagrees with the point estimate, so the band "
                           f"reading ({band}) is weakened (A6.9)")
    return band, cond


def ablation_of(full, short):
    """The shortcut ablation (A6.7, reported only): paired, since both evaluate_config calls used the same rng seed."""
    dR = full["boot"] - short["boot"]                                   # paired: identical rng, identical resamples
    fd, sd = full["detected"], short["detected"]
    return dict(R=short["R_tune"], ci90=short["ci90"], d_cascade=short["d_cascade"],
                discordant_full_only=int((fd & ~sd).sum()), discordant_short_only=int((sd & ~fd).sum()),
                dR_point=full["R_tune"] - short["R_tune"],
                dR_ci90=[float(np.quantile(dR, 0.05)), float(np.quantile(dR, 0.95))],
                note="reported only, no bar (A6.7): the paths differ only in fg scores; same bg, thresholds, Y1, "
                     "rows and paired bootstrap replicates")


def verdict():
    assert DS.FRESH, "the verdict is computed on the fresh set"
    assert not VERDICT.exists(), f"{VERDICT.name} exists: write-once"
    rel = str(GATES.relative_to(DS.B.parent.parent))
    git = lambda *a: subprocess.run(["git", "-C", str(DS.B.parent.parent), *a], capture_output=True, text=True)
    stub = DS.SET == "fresh_stub" and __import__("os").environ.get("T2_STUB_NOCOMMIT") == "1"   # tests only
    assert stub or git("ls-files", "--error-unmatch", rel).returncode == 0, "t2_gates.json is not committed (§6 step 7)"
    assert stub or not git("diff", "--name-only", "HEAD", "--", rel).stdout.strip(), "t2_gates.json changed since its commit"
    g = json.loads(GATES.read_text())
    if not g["all_gates_passed"]:
        assert stub, "a gate failed: T2 NOT PASSED, no verdict is computed (§7)"
        print("STUB: the gates failed, as expected on capped stub inputs; a real run stops here with 'T2 NOT PASSED' "
              "(§7). R is computed below only to exercise the code path: NOT a verdict.", flush=True)
    ins = sha_of(verdict_inputs())                                      # A6.5: the bytes the gates were computed on
    bad = sorted(k for k in set(ins) | set(g["input_sha256"]) if ins.get(k) != g["input_sha256"].get(k))
    assert not bad, f"verdict inputs differ from those recorded by the committed gates: {bad[:5]} (A6.5)"
    ctx = context()
    rng = lambda: np.random.default_rng([20261126, L_MAX, P])           # the evaluate convention, same seed both sides
    full = RD.evaluate_config(L_MAX, P, with_full_fg(ctx), rng(), detail=True)
    short = RD.evaluate_config(L_MAX, P, ctx, rng(), detail=True)
    assert full["thr_cascade"] == g["thr_cascade"], \
        f"verdict thr_cascade {full['thr_cascade']} != committed gates' {g['thr_cascade']} (A6.5)"
    assert full["row_ids"] == short["row_ids"], "the two paths do not score the same rows"
    R, (lo, hi) = full["R_tune"], full["ci90"]
    band, cond = band_of(R, lo, hi)
    ablation = ablation_of(full, short)
    if cond["overlap"] or cond["mirror"]:                                 # A6.9: which segments carry R
        cond["per_segment_R_leave_one_out"] = full["loo_R"]
    out = dict(R_fresh=R, ci90=[lo, hi], band=f"{band} (O3b out-of-era test; not an O3a replication)",
               band_conditions=cond,
               d_cascade=full["d_cascade"], d_y1=full["d_y1"], thr_cascade=full["thr_cascade"], thr_y1=full["thr_y1"],
               shortcut_ablation=ablation, input_sha256=ins,
               gates_commit=git("log", "-1", "--format=%H", "--", rel).stdout.strip(),
               **(dict(stub_exercise_not_a_verdict=True, gates_passed=g["all_gates_passed"]) if stub else {}),
               model="Claude Opus 5.5", env=D.L.stamp())
    out["non_finite_fields"] = non_finite(out)
    tmp = VERDICT.with_suffix(".tmp")                                    # atomic (A6.4)
    tmp.write_text(json.dumps(out, indent=1, default=float))
    __import__("os").replace(tmp, VERDICT)
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1, default=float))


if __name__ == "__main__":
    dict(gates=gates, verdict=verdict)[sys.argv[1]]()
