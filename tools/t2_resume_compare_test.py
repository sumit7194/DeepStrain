#!/usr/bin/env python3
"""Self-test of tools/t2_resume_compare.py (the Bridge, 2026-12-02: the comparator is a control, so each case must be
able to fail). Synthetic trees shaped like a fresh-set stub after s2bg; each case checks the verdict AND that it is
reached for the intended reason (the named path appears where it should).
  (0) identical trees -> PASS                    (1) a 1-ulp change in one box npz -> FAIL
  (2) a c11true json differing in a kept key, its marker hash updated to match -> FAIL
  (3) the s2bg done marker on one side only -> FAIL
  (4) the attempt-14 pattern (done-marker time, c11true seconds/peak/env, the 3 marker hashes that follow) -> PASS,
      with the 3 allowed marker differences and their dropped keys listed
  (5) a step-marker hash difference for a recorded file missing on the other side -> FAIL
  (6) a json differing only in `model` (not a dropped key) -> FAIL
  (7) a marker whose recorded hash does not match its own tree's file -> FAIL
  (8) a done marker that is not a timestamp -> FAIL
    python3 tools/t2_resume_compare_test.py"""
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("trc", Path(__file__).with_name("t2_resume_compare.py"))
trc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trc)
results = []
MODES = ("sizing", "plant", "valid")
BOX = "results/coh2t/L128/box_0001_bg.npz"
MK = "state/t2_fresh/steps/s2bg/coh2t_c11true.py__{}.json"


def c11(mode):
    return f"results/coh2t/t2/c11true_{mode}.json"


def write_marker(T, mode, files, at="2026-12-02 06:00:00"):
    rec = dict(label=f"coh2t_c11true.py {mode}", at=at, adopted=False,
               sha256={f: hashlib.sha256((T / f).read_bytes()).hexdigest() for f in files})
    (T / MK.format(mode)).write_text(json.dumps(rec, indent=1))


def tree(T, stamp="2026-12-02 06:30:00", seconds=12.5, peak=1700.0, env="mac a", ulp=False, model="Claude Opus 5.5"):
    for d in ("results/coh2t/L128", "results/coh2t/t2", "state/t2_fresh/steps/s2bg"):
        (T / d).mkdir(parents=True, exist_ok=True)
    x = np.linspace(0.1, 1.0, 64)
    if ulp:
        x[17] = np.nextafter(x[17], 2.0)
    np.savez(T / BOX, stat=x, meta=np.array(json.dumps(dict(seconds=seconds, env=env, box=1, L=128))))
    for m in MODES:
        (T / c11(m)).write_text(json.dumps(dict(mode=m, n=3, rows=[[1, 0.5], [2, 0.25]], seconds=seconds,
                                                peak_footprint_mb=peak, model=model, env=env), indent=1))
        write_marker(T, m, [c11(m)], at=stamp)
    (T / "state/t2_fresh/steps/s2bg/coh2t_drive.py__vseries.json").write_text(
        json.dumps(dict(label="coh2t_drive.py vseries", at=stamp, adopted=False, sha256={}), indent=1))
    (T / "state/t2_fresh/s2bg").write_text(stamp)
    (T / "state/t2_fresh/s2bg.started").write_text(f"1764636000.0 {stamp}")


def case(name, mutate_b, expect_pass, reason_path=None, where="differ", base_b=None):
    with tempfile.TemporaryDirectory() as td:
        A, B = Path(td) / "A", Path(td) / "B"
        tree(A)
        tree(B, **(base_b or {}))
        mutate_b(A, B)
        r = trc.compare(A, B)
        ok = r["passed"] == expect_pass
        if ok and reason_path is not None:
            ok = reason_path in (r[where] if where != "differ" else r["differ"])
        detail = f"passed={r['passed']}; differ={r['differ']}; only_A={r['only_in_interrupted']}; " \
                 f"only_B={r['only_in_uninterrupted']}; allowed={len(r['allowed_marker_hash_differences'])}"
        results.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
        return r


nothing = lambda A, B: None
case("(0) identical trees -> PASS", nothing, True)
case("(1) 1-ulp change in one box npz -> FAIL", nothing, False, BOX, base_b=dict(ulp=True))


def kept_key(A, B):
    p = B / c11("plant")
    j = json.loads(p.read_text())
    j["rows"][1][1] = 0.26
    p.write_text(json.dumps(j, indent=1))
    write_marker(B, "plant", [c11("plant")])


r2 = case("(2) c11true json differs in a kept key, marker hash updated -> FAIL", kept_key, False, c11("plant"))
results.append(MK.format("plant") in r2["differ"])
print(f"{'ok  ' if results[-1] else 'FAIL'} (2b) its marker is also flagged: {r2['differ'].get(MK.format('plant'))}")
case("(3) s2bg done marker on one side only -> FAIL", lambda A, B: (B / "state/t2_fresh/s2bg").unlink(), False,
     "state/t2_fresh/s2bg", where="only_in_interrupted")
r4 = case("(4) attempt-14 pattern -> PASS", nothing, True,
          base_b=dict(stamp="2026-12-02 06:49:50", seconds=17.25, peak=3036.0, env="mac b"))
al = r4["allowed_marker_hash_differences"]
ok4 = sorted(a["marker"] for a in al) == sorted(MK.format(m) for m in MODES) and \
    all(set(a["dropped_keys"]) == {"seconds", "peak_footprint_mb", "env"} for a in al) and \
    {e["file"] for e in r4["equal_after_dropping_keys"]} >= {BOX} | {c11(m) for m in MODES}
results.append(ok4)
print(f"{'ok  ' if ok4 else 'FAIL'} (4b) the 3 allowed marker differences and their dropped keys are printed: "
      f"{[(Path(a['marker']).name, a['dropped_keys']) for a in al]}")


def missing_other_side(A, B):
    p = B / c11("valid")
    j = json.loads(p.read_text())
    j["seconds"] = 99.0
    p.write_text(json.dumps(j, indent=1))
    write_marker(B, "valid", [c11("valid")])
    (A / c11("valid")).unlink()


r5 = case("(5) marker hash difference, recorded file missing on the other side -> FAIL", missing_other_side, False,
          MK.format("valid"))
results.append(c11("valid") in r5["only_in_uninterrupted"])
print(f"{'ok  ' if results[-1] else 'FAIL'} (5b) the file itself is listed one-sided: {r5['only_in_uninterrupted']}")
case("(6) json differs only in `model` -> FAIL", nothing, False, c11("sizing"), base_b=dict(model="other"))


def stale_marker(A, B):
    p = B / c11("sizing")
    j = json.loads(p.read_text())
    j["seconds"] = 1.0
    p.write_text(json.dumps(j, indent=1))   # the marker still records the old hash


case("(7) marker hash does not match its own tree's file -> FAIL", stale_marker, False, MK.format("sizing"))
case("(8) done marker not a timestamp -> FAIL", lambda A, B: (B / "state/t2_fresh/s2bg").write_text("done"), False,
     "state/t2_fresh/s2bg")
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
