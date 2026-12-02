#!/usr/bin/env python3
"""Self-test of tools/t2_resume_compare.py on a REAL stub tree (the Bridge, 2026-12-02: every comparator self-test
tree is built from a real stub tree, never by hand; that is the mechanism for the class of miss m4 belonged to). Each
case clones the given tree twice (APFS clonefile, `cp -c -R`: no data copied), mutates real files of the kind the
case names, and checks the outcome AND that it is reached for the intended reason.
  (0)  two clones, interruption evidenced -> PASS (the real layout: stub "stub" init/fetch markers, every file kind)
  (0v) the same with a resume log lacking RESUME lines -> FAIL (vacuous)
  (1)  a 1-ulp change in a real box npz array -> FAIL          (2)  a kept-key change in c11true_plant.json with its
       step marker re-hashed to match -> FAIL (file and marker)
  (3)  the s2bg done marker on one side only -> FAIL           (4)  the attempt-14 pattern (s2bg done-marker time,
       c11true seconds / peak / env, the 3 marker hashes that follow) -> PASS, listing them with their dropped keys
  (5)  a step-marker hash difference whose recorded file is missing on the other side -> FAIL
  (6)  a `model` change -> FAIL       (7)  a stale marker -> FAIL       (8)  init's "stub" marker changed -> FAIL
  (9)  a json int -> float -> FAIL    (10) 0.0 -> -0.0 in a box array -> FAIL   (11) a different NaN payload -> FAIL
  (12) a kept key in a box npz `meta` -> FAIL; a dropped key there -> PASS, listed
  (13) a symlink -> FAIL   (14) an empty directory on one side -> FAIL   (15) a step marker on one side -> FAIL
  (16) a marker label changed -> FAIL   (17) a marker recording an extra file -> FAIL
  (18) a json re-serialised (indent only) -> PASS, listed as formatting   (19) a file that does not parse -> ERROR
  (20) an object array in an npz -> ERROR   (21) a .tmp leftover -> PASS, listed as a leftover
A6.12 (review 2): every case's B gets its own s2bg.started and a log tied to A's (the baseline evidence); then
  (22) the log's "first started" is not A's -> FAIL   (23) A and B share one .started (one run) -> FAIL
  (24) no box-level resume in the log (step-boundary interruption) -> FAIL   (25) RESUME lines of another stage -> FAIL
  (26) the s2bg done marker missing on BOTH sides -> FAIL   (27) meta.c12.f64_seconds differs -> PASS, listed
Review 3: every case's B also gets its own log (--b-log): FIRST START tied to B's .started, A's pre-resume BOXLOOP N,
no RESUME line; then
  (28) B's log has a RESUME line (B resumed too) -> FAIL   (29) B's FIRST START is not B's .started -> FAIL
  (30) B's first BOXLOOP N differs from A's pre-resume N -> FAIL   (31) no BOXLOOP in B's log -> FAIL
  (32) the CLI with --stage k1 -> COMPARE ERROR (exit 2), not compared   (33) the CLI without --b-log -> exit 2
  (34) the CLI on case (0)'s trees and logs -> PASS (exit 0)
    python3 tools/t2_resume_compare_test.py --tree <real stub tree after s2bg> --work <dir on the same APFS volume>"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("trc", Path(__file__).with_name("t2_resume_compare.py"))
trc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trc)
ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True, type=Path)
ap.add_argument("--work", required=True, type=Path)
args = ap.parse_args()
T = args.tree.resolve()
STEPS = Path("state/t2_fresh/steps/s2bg")
C11 = {m: Path(f"results/coh2t/t2/c11true_{m}.json") for m in ("sizing", "plant", "valid")}
MK = {m: STEPS / f"coh2t_c11true.py__{m}.json" for m in C11}
DONE, INIT = Path("state/t2_fresh/s2bg"), Path("state/t2_fresh/init")
STARTED = Path("state/t2_fresh/s2bg.started")


def good_log(A, stage="s2bg", before=12, after=7):
    wall = (A / STARTED).read_text().split(maxsplit=1)[1]
    return (f"[t] T2FRESH BOXLOOP bg,twin: {before} boxes left at launch\n"
            f"[t] T2FRESH RESUME stage {stage} (first started {wall})\n"
            "[t] T2FRESH RESUME skip coh2t_drive.py plan_bg (marked done x)\n"
            f"[t] T2FRESH BOXLOOP bg,twin: {after} boxes left at launch\n")


def good_b_log(B, stage="s2bg", n=12):
    wall = (B / STARTED).read_text().split(maxsplit=1)[1]
    return (f"[t] T2FRESH FIRST START stage {stage} ({wall})\n"
            "[t] T2FRESH START coh2t_drive.py plan_bg\n"
            f"[t] T2FRESH BOXLOOP bg,twin: {n} boxes left at launch\n")


GOOD_LOG = good_log
need = [*C11.values(), *MK.values(), DONE, INIT, STARTED]
missing = [str(p) for p in need if not (T / p).is_file()]
boxes = sorted((T / "results/coh2t/L128").glob("box_*_bg.npz"))
assert not missing and boxes, f"not a real stub tree after s2bg: missing {missing}, {len(boxes)} bg boxes"
BOX = boxes[0].relative_to(T)
FARR = next(k for k in np.load(T / BOX).files if k != "meta" and np.load(T / BOX)[k].dtype.kind == "f"
            and np.load(T / BOX)[k].size > 1)
results = []


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rehash(R, mk):
    m = json.loads((R / mk).read_text())
    m["sha256"] = {f: sha(R / f) for f in m["sha256"]}
    (R / mk).write_text(json.dumps(m, indent=1))


def edit_json(R, rel, fn):
    d = json.loads((R / rel).read_text())
    fn(d)
    (R / rel).write_text(json.dumps(d, indent=1))


def edit_box(R, fn):
    z = dict(np.load(R / BOX))
    fn(z)
    np.savez(R / BOX, **z)


def first_number(d, path=()):
    """Path to the first int/float leaf not under a dropped key (a kept value)."""
    if isinstance(d, dict):
        for k, v in d.items():
            if k in trc.DROP:
                continue
            r = first_number(v, path + (k,))
            if r:
                return r
    elif isinstance(d, list):
        for i, v in enumerate(d):
            r = first_number(v, path + (i,))
            if r:
                return r
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        return path
    return None


def first_int(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            r = None if k in trc.DROP else first_int(v, path + (k,))
            if r:
                return r
    elif isinstance(d, list):
        for i, v in enumerate(d):
            r = first_int(v, path + (i,))
            if r:
                return r
    elif isinstance(d, int) and not isinstance(d, bool):
        return path
    return None


def at(d, path, fn):
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = fn(d[path[-1]])


def case(name, mutate, want, reason=None, log=GOOD_LOG, two_runs=True, b_log=good_b_log):
    """want: PASS / FAIL / ERROR; reason: a callable on the result that must hold too. B gets its own .started (two
    runs) and the log, unless given, is tied to A's .started with a box-level resume (A6.12)."""
    w = Path(tempfile.mkdtemp(dir=args.work))
    try:
        A, B = w / "A", w / "B"
        for d in (A, B):
            subprocess.run(["cp", "-c", "-R", str(T), str(d)], check=True)
        if two_runs:
            (B / STARTED).write_text("1924992000.0 2031-01-01 00:00:00")
        mutate(A, B)
        try:
            r = trc.compare(A, B, "s2bg", log(A) if callable(log) else log, b_log(B) if callable(b_log) else b_log)
            got = "PASS" if r["passed"] else "FAIL"
        except trc.CompareError as e:
            r, got = dict(error=str(e)), "ERROR"
        ok = got == want and (reason is None or reason(r))
        results.append(ok)
        brief = r.get("error") or dict(differ=list(r["differ"].items())[:3], only_A=r["only_in_interrupted"][:3],
                                       only_B=r["only_in_uninterrupted"][:3], dirs=r["dirs_only_in_uninterrupted"][:2],
                                       odd=r["symlinks_or_special"][:2], listed=len(r["equal_not_identical"]),
                                       vacuous=r.get("vacuous", ""))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} {str(brief)[:300]}", flush=True)
        return r
    finally:
        shutil.rmtree(w)


none = lambda A, B: None
fb = lambda p: lambda r: str(p) in r["differ"]
r0 = case("(0) two clones of the real tree, interruption evidenced -> PASS", none, "PASS",
          lambda r: r["files_compared"] > 0 and not r["equal_not_identical"])
case("(0v) the same, resume log without RESUME lines -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and not r["differ"], log="T2FRESH START coh2t_drive.py plan_bg\n")
case("(1) 1-ulp change in a real box array -> FAIL", lambda A, B: edit_box(
    B, lambda z: z.__setitem__(FARR, np.where(np.arange(z[FARR].size).reshape(z[FARR].shape) == 0,
                                              np.nextafter(z[FARR], np.inf), z[FARR]))), "FAIL", fb(BOX))
kp = first_number(json.loads((T / C11["plant"]).read_text()))
case(f"(2) kept-key change in c11true_plant.json {kp}, marker re-hashed -> FAIL",
     lambda A, B: (edit_json(B, C11["plant"], lambda d: at(d, kp, lambda v: v + 1)), rehash(B, MK["plant"])), "FAIL",
     lambda r: str(C11["plant"]) in r["differ"] and str(MK["plant"]) in r["differ"])
case("(3) s2bg done marker on one side only -> FAIL", lambda A, B: (B / DONE).unlink(), "FAIL",
     lambda r: str(DONE) in r["only_in_interrupted"])


def a14(A, B):
    (B / DONE).write_text("2031-01-01 00:00:00")
    for m in C11:
        edit_json(B, C11[m], lambda d: d.update(seconds=d.get("seconds", 0) + 9.5, peak_footprint_mb=1.0, env="other"))
        rehash(B, MK[m])


r4 = case("(4) attempt-14 pattern -> PASS, the 3 markers listed with dropped keys", a14, "PASS",
          lambda r: sorted(e["file"] for e in r["equal_not_identical"] if e["kind"].startswith("step marker: recorded"))
          == sorted(map(str, MK.values())) and all(set(e["dropped_keys"]) >= {"seconds", "env"} for e in
                                                   r["equal_not_identical"] if e["file"] in map(str, MK.values())))


def missing_side(A, B):
    edit_json(B, C11["valid"], lambda d: d.update(seconds=1.0))
    rehash(B, MK["valid"])
    (A / C11["valid"]).unlink()


case("(5) marker hash difference, recorded file missing on the other side -> FAIL", missing_side, "FAIL",
     lambda r: str(MK["valid"]) in r["differ"] and str(C11["valid"]) in r["only_in_uninterrupted"])
case("(6) `model` changed in c11true_sizing.json -> FAIL",
     lambda A, B: (edit_json(B, C11["sizing"], lambda d: d.update(model="other")), rehash(B, MK["sizing"])), "FAIL",
     fb(C11["sizing"]))
case("(7) stale marker (file changed, marker not) -> FAIL",
     lambda A, B: edit_json(B, C11["sizing"], lambda d: d.update(seconds=-1.0)), "FAIL", fb(MK["sizing"]))
case("(8) init's 'stub' done marker changed -> FAIL", lambda A, B: (B / INIT).write_text("stubX"), "FAIL", fb(INIT))
ip = first_int(json.loads((T / C11["sizing"]).read_text()))
case(f"(9) a json int -> float {ip} -> FAIL",
     lambda A, B: (edit_json(B, C11["sizing"], lambda d: at(d, ip, float)), rehash(B, MK["sizing"])), "FAIL",
     fb(C11["sizing"]))


def zero(sign):
    return lambda z: z.__setitem__(FARR, np.where(np.arange(z[FARR].size).reshape(z[FARR].shape) == 0,
                                                  np.array(sign * 0.0, z[FARR].dtype), z[FARR]))


case("(10) 0.0 in A, -0.0 in B, same box element -> FAIL",
     lambda A, B: (edit_box(A, zero(1)), edit_box(B, zero(-1))), "FAIL", fb(BOX))


def nan_payload(bits):
    def f(z):
        a = z[FARR].copy()
        a.reshape(-1)[0] = np.frombuffer(np.array(bits, np.uint64 if a.itemsize == 8 else np.uint32).tobytes(),
                                         a.dtype)[0]
        z[FARR] = a
    return f


q1, q2 = ((0x7FF8000000000000, 0x7FF8000000000001) if np.load(T / BOX)[FARR].itemsize == 8
          else (0x7FC00000, 0x7FC00001))
case("(11) different NaN payloads, same element -> FAIL",
     lambda A, B: (edit_box(A, nan_payload(q1)), edit_box(B, nan_payload(q2))), "FAIL", fb(BOX))


def meta_edit(key):
    def f(z):
        m = json.loads(str(z["meta"]))
        m[key] = (m.get(key, 0) if isinstance(m.get(key, 0), (int, float)) else 0) + 1
        z["meta"] = np.array(json.dumps(m))
    return f


case("(12a) a kept key added/changed in a box npz meta -> FAIL", lambda A, B: edit_box(B, meta_edit("t2_test_kept")),
     "FAIL", fb(BOX))
case("(12b) a dropped key (seconds) in a box npz meta -> PASS, listed", lambda A, B: edit_box(B, meta_edit("seconds")),
     "PASS", lambda r: any(e["file"] == str(BOX) and "meta.seconds" in e["dropped_keys"]
                           for e in r["equal_not_identical"]))
case("(13) a symlink in B -> FAIL", lambda A, B: (B / "results/t2_link").symlink_to(B / C11["plant"]), "FAIL",
     lambda r: any("t2_link" in s for s in r["symlinks_or_special"]))
case("(14) an empty directory in B only -> FAIL", lambda A, B: (B / "results/t2_empty_dir").mkdir(), "FAIL",
     lambda r: "results/t2_empty_dir" in r["dirs_only_in_uninterrupted"])
case("(15) a step marker on one side only -> FAIL", lambda A, B: (B / MK["valid"]).unlink(), "FAIL",
     lambda r: str(MK["valid"]) in r["only_in_interrupted"])
case("(16) a marker label changed -> FAIL", lambda A, B: edit_json(B, MK["plant"], lambda d: d.update(label="x")),
     "FAIL", fb(MK["plant"]))


def extra(A, B):
    edit_json(B, MK["plant"], lambda d: d["sha256"].update({str(C11["sizing"]): sha(B / C11["sizing"])}))


case("(17) a marker recording an extra file -> FAIL", extra, "FAIL", fb(MK["plant"]))
case("(18) a json re-serialised with another indent -> PASS, listed as formatting",
     lambda A, B: ((B / C11["valid"]).write_text(json.dumps(json.loads((B / C11["valid"]).read_text()), indent=3)),
                   rehash(B, MK["valid"])), "PASS",
     lambda r: any(e["file"] == str(C11["valid"]) and "formatting" in e["kind"] for e in r["equal_not_identical"]))
case("(19) a json that does not parse -> ERROR",
     lambda A, B: ((B / C11["valid"]).write_text("{not json"), rehash(B, MK["valid"])), "ERROR",
     lambda r: "does not parse" in r["error"])
case("(20) an object array in a box npz -> ERROR",
     lambda A, B: np.savez(B / BOX, **{**dict(np.load(A / BOX)), "obj": np.array([{"a": 1}], dtype=object)}),
     "ERROR", lambda r: "pickle" in r["error"])
case("(21) a .tmp leftover in A -> PASS, listed as a leftover",
     lambda A, B: (A / "results/coh2t/t2/c11true_valid.json.tmp").write_text("{"), "PASS",
     lambda r: r["tmp_leftovers_interrupted"] == ["results/coh2t/t2/c11true_valid.json.tmp"])
case("(22) the log's first-started is not A's -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and not r["interruption"]["tied_to_tree_a"],
     log=lambda A: good_log(A).replace("(first started ", "(first started 1999-01-01 00:00:00 x"))
case("(23) A and B share one .started (one run) -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and not r["interruption"]["a_b_started_differ"], two_runs=False)
case("(24) no box-level resume (BOXLOOP 12 then 12) -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and not r["interruption"]["box_level_resume"], log=lambda A: good_log(A, after=12))
case("(24b) no BOXLOOP lines at all -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and r["interruption"]["boxloop_before_after"] == {},
     log=lambda A: "".join(l + "\n" for l in good_log(A).splitlines() if "BOXLOOP" not in l))
case("(25) RESUME lines of another stage only -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and not r["interruption"]["resume_stage_line"],
     log=lambda A: good_log(A).replace("RESUME stage s2bg", "RESUME stage k1"))
case("(26) the s2bg done marker missing on BOTH sides -> FAIL", lambda A, B: ((A / DONE).unlink(), (B / DONE).unlink()),
     "FAIL", fb(DONE))


def f64(v):
    def f(z):
        m = json.loads(str(z["meta"]))
        m.setdefault("c12", {})["f64_seconds"] = v
        z["meta"] = np.array(json.dumps(m))
    return f


case("(27) meta.c12.f64_seconds differs -> PASS, listed with the dropped key", lambda A, B: (edit_box(A, f64(1.5)),
                                                                                         edit_box(B, f64(2.5))), "PASS",
     lambda r: any(e["file"] == str(BOX) and "meta.c12.f64_seconds" in e["dropped_keys"]
                   for e in r["equal_not_identical"]))
case("(28) B's log has a RESUME line (B resumed too) -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and r["interruption"]["a_evidenced"] and r["interruption"]["b_resume_lines"] > 0,
     b_log=lambda B: good_b_log(B) + "[t] T2FRESH RESUME stage s2bg (first started x)\n")
case("(29) B's FIRST START is not B's .started -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and r["interruption"]["a_evidenced"] and not r["interruption"]["b_tied_to_tree_b"],
     b_log=lambda B: good_b_log(B).replace("(2031-", "(2030-"))
case("(30) B's first BOXLOOP N (11) differs from A's pre-resume N (12) -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and r["interruption"]["a_evidenced"] and not r["interruption"]["b_boxloop_matches_a"],
     b_log=lambda B: good_b_log(B, n=11))
case("(31) no BOXLOOP in B's log -> FAIL (vacuous)", none, "FAIL",
     lambda r: "vacuous" in r and r["interruption"]["a_evidenced"] and not r["interruption"]["b_boxloop_matches_a"],
     b_log=lambda B: "".join(l + "\n" for l in good_b_log(B).splitlines() if "BOXLOOP" not in l))


def cli(name, argv_fn, want_rc, want_out):
    """The command line itself (main), on two clones with logs written to files."""
    w = Path(tempfile.mkdtemp(dir=args.work))
    try:
        A, B = w / "A", w / "B"
        for d in (A, B):
            subprocess.run(["cp", "-c", "-R", str(T), str(d)], check=True)
        (B / STARTED).write_text("1924992000.0 2031-01-01 00:00:00")
        (w / "a.log").write_text(good_log(A))
        (w / "b.log").write_text(good_b_log(B))
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("t2_resume_compare.py")),
                            *argv_fn(w, A, B)], capture_output=True, text=True)
        ok = r.returncode == want_rc and want_out in (r.stdout + r.stderr)
        results.append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {r.returncode}, "
              f"{(r.stdout + r.stderr).strip().splitlines()[-1][:160] if (r.stdout + r.stderr).strip() else ''}",
              flush=True)
    finally:
        shutil.rmtree(w)


cli("(32) CLI --stage k1 -> COMPARE ERROR, exit 2", lambda w, A, B: ["--stage", "k1", "--resume-log", str(w / "a.log"),
    "--b-log", str(w / "b.log"), str(A), str(B)], 2, "RESUME COMPARE ERROR")
cli("(33) CLI without --b-log -> exit 2 (argparse)", lambda w, A, B: ["--stage", "s2bg", "--resume-log",
    str(w / "a.log"), str(A), str(B)], 2, "--b-log")
cli("(34) CLI on case (0)'s trees and logs -> PASS, exit 0", lambda w, A, B: ["--stage", "s2bg", "--resume-log",
    str(w / "a.log"), "--b-log", str(w / "b.log"), str(A), str(B)], 0, "RESUME COMPARE PASS")
print(f"tree {T}: {r0['files_compared']} files; box {BOX.name} array {FARR}")
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
