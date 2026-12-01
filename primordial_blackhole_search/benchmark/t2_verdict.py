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
    f2 = json.loads((T2 / "full" / "f2_full_eval.json").read_text())
    # the same computation on the same background, so the values must be EQUAL; == also holds when both are -inf (a
    # background too short for 1/day), where the earlier |a - b| test gave nan and failed (stub dry run, 2026-12-01)
    assert f2["thr_cascade"] == thr_c, f"F2 full-path threshold {f2['thr_cascade']} differs from {thr_c}"
    assert sorted(f2["families"]) == sorted(("dec_sg", "dec_train", "dec_drift")) and \
        all(e["n"] > 0 for e in f2["families"].values()), "F2 full path: a decoy family is missing or empty"
    g["F2_full"] = f2
    k1 = json.loads((T2 / "k1mt_gate.json").read_text())
    g["K1"] = k1["gate_p16"]
    g["Allen"] = RD.allen(L_MAX)
    g["C11_true"] = json.loads((T2 / "c11true_valid.json").read_text())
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
              C11_true=bool(g["C11_true"].get("passed")), N1=bool(g["N1"].get("passed")), C12=g["C12"]["passed"])
    g["passed_by_gate"], g["all_gates_passed"] = ok, all(ok.values())
    g.update(model="Claude Opus 5.5", env=D.L.stamp())
    T2.mkdir(parents=True, exist_ok=True)
    GATES.write_text(json.dumps(g, indent=1, default=float))
    print(json.dumps(dict(passed_by_gate=ok, all_gates_passed=g["all_gates_passed"]), indent=1))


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
    ctx = context()
    rng = lambda: np.random.default_rng([20261126, L_MAX, P])           # the evaluate convention, same seed both sides
    full = RD.evaluate_config(L_MAX, P, with_full_fg(ctx), rng())
    short = RD.evaluate_config(L_MAX, P, ctx, rng())
    R, (lo, hi) = full["R_tune"], full["ci90"]
    band = ("SURVIVES" if (R >= 1.10 and lo > 1.00) else "DIES" if (R < 1.00 or hi < 1.10) else "INCONCLUSIVE")
    out = dict(R_fresh=R, ci90=[lo, hi], band=f"{band} (O3b out-of-era test; not an O3a replication)",
               d_cascade=full["d_cascade"], d_y1=full["d_y1"], thr_cascade=full["thr_cascade"], thr_y1=full["thr_y1"],
               shortcut_ablation=dict(R=short["R_tune"], ci90=short["ci90"]),
               gates_commit=git("log", "-1", "--format=%H", "--", rel).stdout.strip(),
               **(dict(stub_exercise_not_a_verdict=True, gates_passed=g["all_gates_passed"]) if stub else {}),
               model="Claude Opus 5.5", env=D.L.stamp())
    VERDICT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1, default=float))


if __name__ == "__main__":
    dict(gates=gates, verdict=verdict)[sys.argv[1]]()
