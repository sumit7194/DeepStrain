#!/usr/bin/env python3
"""T2 gates() combination test (the Bridge, 2026-12-01). In its own test stub tree (T2_SET=fresh_stub, T2_TEST=1; created
and removed here) it hand-builds every input t2_verdict.gates() reads, chosen so that every gate passes, then:
  A. all inputs passing                          -> all_gates_passed True, every passed_by_gate entry True;
  B..H. one gate flipped to failing at a time    -> all_gates_passed False, and exactly that entry False;
  I..K. one family absent or empty               -> gates() STOPS (fail closed, nothing written);
  K2, K3. a family whose size disagrees across paths or with the plan -> gates() STOPS (A6.8).
No data: synthetic numbers only. Two things are patched in-process, both outside the AND-logic under test:
k2_fresh (reported, never a gate; it needs the full plan and injection table) and coh2t_reduce.y1_background (gates()
never reads ctx["y1bg"]; only verdict() does).
    T2_SET=fresh_stub T2_TEST=1 primordial_blackhole_search/.venv/bin/python tools/t2_gates_combo_test.py"""
import json
import os
import shutil
import sys
from pathlib import Path

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
assert os.environ.get("T2_SET") == "fresh_stub" and os.environ.get("T2_TEST") == "1", "run in the test stub"
import numpy as np  # noqa: E402
import dataset as DS  # noqa: E402
import coh2t_drive as D  # noqa: E402
import coh2t_reduce as RD  # noqa: E402
import t2_verdict as V  # noqa: E402

assert not DS.ROOT.exists(), f"{DS.ROOT} exists (another stub run?): refusing to touch it"
V.k2_fresh = lambda ctx: dict(patched="k2_fresh is reported only; patched out of this test")
RD.y1_background = lambda segs: np.zeros((0, 3))
RED, FULL = RD.OUT / "reduced", V.T2 / "full"
PS = RD.P_BINS
rng = np.random.default_rng(7)
N_FG, N_NULL = 40, 218
N_DEC = DS.STUB_CAPS["decoys"]          # gates() wants plan_fg's count: min(stub cap, valid bg) in the stub, 200 for real


def npz(kind, meta, **arrs):
    RED.mkdir(parents=True, exist_ok=True)
    np.savez(RED / f"L128_{kind}.npz", meta=json.dumps(meta), **arrs)


def scores(n, lo, hi):
    a = rng.uniform(lo, hi, n)
    return {f"score_p{p}": a for p in PS} | {f"score_chi2only_p{p}": a for p in PS}


def allen(kind, chi2, bound, nominal):
    n = 200
    arr = {}
    for det in ("H1", "L1"):
        arr[f"{det}_chi2"] = rng.normal(chi2, 1.0, (n, len(PS)))
        arr[f"{det}_bound"] = np.full((n, len(PS)), bound)
        arr[f"{det}_bound_nominal"] = np.full((n, len(PS)), nominal)
    npz(kind, [{}] * n, **arr)


def build():
    """Every gate passing: bg 0-50 (threshold ~48.8); fg loud and matched (rho^ = rho_opt); nulls, wrong, decoys 0-20."""
    segs = [1256665088 + 4096 * 50 * i for i in range(24)]
    DS.ROOT.mkdir(parents=True)
    DS.MANIFEST.write_text(json.dumps(dict(test=segs, dev=[])))
    (DS.STATE / "realbg").mkdir(parents=True)
    (DS.STATE / "realbg" / "caught.json").write_text(json.dumps(dict(rows=[])))
    DS.RESULTS.mkdir(parents=True)
    (DS.RESULTS / "oracle_snr.csv").write_text("id,snr_net\n" + "".join(f"{i},30\n" for i in range(N_FG)))
    DS.INJ.write_text("id,mass1,mass2\n" + "".join(f"{i},{0.5},{0.4 if i % 2 else 0.2}\n" for i in range(N_FG)))
    npz("bg", [{}] * 1000, **scores(1000, 0, 50))
    npz("twin", [{}] * 1000, **scores(1000, 0, 50))
    fg_m = [dict(n=i, inj=i) for i in range(N_FG)]
    npz("fg", fg_m, **scores(N_FG, 390, 410), rho_opt_trunc_net=np.full(N_FG, 20.0))
    npz("null", [{}] * N_NULL, **scores(N_NULL, 0, 20))
    npz("wrong", [{}] * N_NULL, **scores(N_NULL, 0, 20))
    for k in ("dec_sg", "dec_train", "dec_drift"):
        npz(k, [{}] * N_DEC, **scores(N_DEC, 0, 20))
    allen("allen_off", 30.0, 36.0, 36.0)     # passes: mean chi2 below the bound
    allen("allen_fail", 150.0, 200.0, 30.0)  # passes: must-fail exceeds the nominal bound
    FULL.mkdir(parents=True)
    sc = lambda v: {str(p): dict(score=v, score_chi2only=v) for p in PS}
    rows = [dict(kind="fg", n=i, scores=sc(400.0), self_gates=dict(H1=0, L1=0)) for i in range(N_FG)]
    rows += [dict(kind="wrong", n=1000 + i, scores=sc(10.0), self_gates=dict(H1=0, L1=0)) for i in range(N_NULL)]
    (FULL / "reduced.json").write_text(json.dumps(dict(rows=rows)))
    thr = RD.cascade_threshold(RD.load_red(128, "bg")[1], "score_p16")
    fam = lambda: dict(n=N_DEC, pass_fraction=0.0, passed=True)
    (FULL / "f2_full_eval.json").write_text(json.dumps(dict(thr_cascade=thr, families={k: fam() for k in
                                                                                       ("dec_sg", "dec_train", "dec_drift")})))
    (V.T2 / "k1mt_gate.json").write_text(json.dumps(dict(gate_p16=dict(passed=True))))
    (V.T2 / "c11true_valid.json").write_text(json.dumps(dict(passed=True)))
    (V.T2 / "c11true_plant.json").write_text(json.dumps(dict(mode="plant", H1_true=dict(within_3se=True, z=2.7, mean=31.73, se=0.632),
                                                             L1_true=dict(within_3se=False, z=4.2, mean=32.57, se=0.619))))   # Reading A: caught
    D.STATE.mkdir(parents=True, exist_ok=True)
    (D.STATE / "plan.json").write_text(json.dumps(dict(candidates=[dict(kind="bg", valid=True)] * 10)))
    (D.OUT / "N1.json").write_text(json.dumps(dict(passed=True)))
    return thr


res, ok = [], True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, passed=bool(cond), detail=detail))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


def run():
    """gates() once; returns (record or None, error text)."""
    if V.GATES.exists():
        V.GATES.unlink()
    try:
        V.gates()
    except AssertionError as e:
        return None, str(e)
    return json.loads(V.GATES.read_text()), ""


def edit(path, f):
    d = json.loads(path.read_text())
    f(d)
    path.write_text(json.dumps(d))


def flip(name, entry, do, undo):
    do()
    g, err = run()
    undo()
    bad = [k for k, v in (g or {}).get("passed_by_gate", {}).items() if not v]
    check(name, g is not None and g["all_gates_passed"] is False and bad == [entry], f"failed entries {bad} {err}")


def stops(name, do, undo, want):
    do()
    g, err = run()
    undo()
    check(name, g is None and want in err and not V.GATES.exists(), f"stopped: {err[:90]}")


try:
    thr = build()
    g, err = run()
    check("A all passing -> all_gates_passed True", g is not None and g["all_gates_passed"] is True and
          all(g["passed_by_gate"].values()), f"thr {thr:.2f}; {g and g['passed_by_gate']} {err}")
    keep = {}

    def save(p):
        keep[p] = p.read_bytes()

    def restore():
        for p, b in keep.items():
            p.write_bytes(b)
        keep.clear()
    nul = RED / "L128_null.npz"
    flip("B F1_null fails (3 nulls above threshold)", "main",
         lambda: (save(nul), np.savez(nul, meta=json.dumps([{}] * N_NULL),
                                      **{k: np.r_[np.full(3, 1e3), v[3:]] for k, v in scores(N_NULL, 0, 20).items()})),
         restore)
    rj = FULL / "reduced.json"
    flip("C F1_wrong_full fails (3 self-gated wrong rows)", "F1_wrong_full",
         lambda: (save(rj), edit(rj, lambda d: [r.__setitem__("self_gates", dict(H1=1, L1=0))
                                                for r in [x for x in d["rows"] if x["kind"] == "wrong"][:3]])), restore)
    f2 = FULL / "f2_full_eval.json"
    flip("D F2_full fails (dec_train)", "F2_full",
         lambda: (save(f2), edit(f2, lambda d: d["families"]["dec_train"].update(passed=False))), restore)
    k1 = V.T2 / "k1mt_gate.json"
    flip("E K1 fails", "K1", lambda: (save(k1), edit(k1, lambda d: d["gate_p16"].update(passed=False))), restore)
    c11 = V.T2 / "c11true_valid.json"
    flip("F C11_true fails", "C11_true", lambda: (save(c11), edit(c11, lambda d: d.update(passed=False))), restore)
    pj = V.T2 / "c11true_plant.json"
    flip("F2 C11 plant missed (both detectors within 3 SE, Reading A)", "C11_plant",
         lambda: (save(pj), edit(pj, lambda d: d["L1_true"].update(within_3se=True))), restore)
    n1 = D.OUT / "N1.json"
    flip("G N1 fails", "N1", lambda: (save(n1), edit(n1, lambda d: d.update(passed=False))), restore)
    stop = D.c12_stop_file(128)
    flip("H C12 stop file present", "C12", lambda: (stop.parent.mkdir(parents=True, exist_ok=True), stop.write_text("x")),
         lambda: stop.unlink())
    af = RED / "L128_allen_fail.npz"
    flip("H2 Allen p16 must-fail does not exceed nominal", "Allen_p16",
         lambda: (save(af), allen("allen_fail", 30.0, 200.0, 36.0)), restore)
    dt = RED / "L128_dec_train.npz"
    stops("I F2 shortcut family absent -> stop", lambda: (save(dt), dt.unlink()), restore, "gate entries missing")
    stops("J F1 shortcut family empty -> stop",
          lambda: (save(nul), np.savez(nul, meta=json.dumps([]), **{k: v[:0] for k, v in scores(1, 0, 1).items()})),
          restore, "family is empty")
    stops("K F2 full-path family absent -> stop",
          lambda: (save(f2), edit(f2, lambda d: d["families"].pop("dec_sg"))), restore, "missing or empty")
    stops("K2 F1 wrong: full-path n != shortcut n -> stop (A6.8)",
          lambda: (save(rj), edit(rj, lambda d: d.__setitem__("rows", d["rows"][:-1]))), restore, "!= shortcut n")
    stops("K3 F2 full path: a family n != plan's count -> stop (A6.8)",
          lambda: (save(f2), edit(f2, lambda d: d["families"]["dec_sg"].update(n=N_DEC - 1))), restore, "(A6.8)")
    g, err = run()
    check("L restored inputs -> True again", g is not None and g["all_gates_passed"] is True, err)
finally:
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B
    shutil.rmtree(DS.ROOT, ignore_errors=True)
print(f"{sum(r['passed'] for r in res)} passed, {sum(not r['passed'] for r in res)} failed (of {len(res)})")
sys.exit(0 if ok else 1)
