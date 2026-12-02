#!/usr/bin/env python3
"""T2 resume control (A6.4; stub attempts 14-16, the Bridge 2026-12-02). Compares the stub tree after an INTERRUPTED and
RESUMED stage (A) with the tree after the same stage run UNINTERRUPTED from the same snapshot (B). It decides a gate, so
every allowance is narrow and printed. VALIDATED FOR s2bg TREES ONLY, and enforced (k1 / fg trees carry undeclared timing keys and
were never run through it).

PRE-DECLARED non-deterministic content:
  - json / npz-meta keys anywhere in a record: env, seconds, peak_footprint_mb, peak_rss_mb, at, adopted, f64_seconds
    (A6.12: coh2t_drive's C12 arbitration wall-clock time); `model` is NOT dropped; a difference under one of these
    keys is allowed and LISTED
  - <state>/t2_fresh/<stage>.started: the wall-clock time of first launch; excluded
  - (a) <state>/t2_fresh/<stage> (stage DONE marker): on both sides or neither; byte-identical (the test stub writes
    the literal "stub" into init / fetch), or a single "%Y-%m-%d %H:%M:%S" timestamp on each side (value not compared)
  - (b) step markers <state>/t2_fresh/steps/<stage>/*.json: fields other than at/adopted equal, the recorded-file key
    sets equal, each recorded hash matches its OWN tree's file; a recorded hash may differ between A and B ONLY when
    that file exists on both sides and compares equal under the rules here
  - temp files (name ending .tmp or containing .tmp.): listed as leftovers, never compared as output
Everything else is strict:
  - other files byte-equal, or: .json equal value by value with types (1 != 1.0 != true), -0.0 != 0.0, NaN == NaN;
    .npz the same array names, and each array's dtype, shape and BYTES equal (NaN payloads and -0.0 included), `meta`
    compared as json under the json rule; object arrays are refused (allow_pickle=False)
  - the file and directory sets equal (empty directories count); a symlink or special file anywhere is a FAIL
  - every file that differs in bytes but compares equal is listed, with the dropped keys if any
  - the stage's own done marker <state>/t2_fresh/<stage> exists on BOTH sides (A6.12)
  - the interruption must be evidenced FROM TREE A's OWN RUN (A6.12): the log (--resume-log) carries "T2FRESH RESUME
    stage <stage> (first started X)" with X = the wall-clock part of A's <stage>.started; A's and B's .started differ
    (two runs); at least one "T2FRESH RESUME skip"; and for s2bg a BOX-LEVEL resume: a "BOXLOOP <kinds>: N boxes left
    at launch" line before the RESUME line and one for the same kinds after it with 0 < M < N (a box written, a box
    left). Otherwise the compare is VACUOUS and FAILS
  - B must be evidenced UNINTERRUPTED from ITS OWN log (--b-log; review 3 m-b): "T2FRESH FIRST START stage <stage>
    (X)" with X = the wall-clock part of B's <stage>.started; NO "T2FRESH RESUME" line at all; and for every kinds whose
    BOXLOOP A logged before its resume, B's first BOXLOOP for those kinds has the same N. Otherwise FAIL
  - only --stage s2bg is accepted (review 3 m-a); any other stage is a COMPARE ERROR, since no other stage's tree has
    been validated
Outcomes: PASS (exit 0); FAIL (exit 1); COMPARE ERROR (exit 2: the comparator could not evaluate, e.g. a file that does
not parse). FAIL and ERROR both block.
    python3 tools/t2_resume_compare.py --stage s2bg --resume-log <A's log> --b-log <B's log> <tree A> <tree B>"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DROP = {"env", "seconds", "peak_footprint_mb", "peak_rss_mb", "at", "adopted", "f64_seconds"}
BOXLOOP = re.compile(r"T2FRESH BOXLOOP (\S+): (\d+) boxes left at launch")       # t2_fresh.run_kinds
STAGES = ("init", "fetch", "inject", "y1bg", "stage1bg", "s2bg", "k1", "fg", "gates", "verdict")   # t2_fresh.ORDER
VALIDATED = ("s2bg",)                                     # review 3 m-a: any other --stage is a COMPARE ERROR


class CompareError(Exception):
    pass


def leaf_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b))
    return a == b


def jdiff(a, b, pre="", dropped=False, out=None):
    """(kept paths, dropped paths) where a and b differ; type-strict."""
    out = ([], []) if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p, d = (f"{pre}.{k}" if pre else str(k)), dropped or k in DROP
            if (k in a) != (k in b):
                out[1 if d else 0].append(p)
            else:
                jdiff(a[k], b[k], p, d, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out[1 if dropped else 0].append(f"{pre}[length {len(a)} vs {len(b)}]")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                jdiff(x, y, f"{pre}[{i}]", dropped, out)
    elif not leaf_equal(a, b):
        out[1 if dropped else 0].append(pre or "<root>")
    return out


def load_json(p, text=None):
    try:
        return json.loads(p.read_text() if text is None else text)
    except (ValueError, UnicodeDecodeError) as e:
        raise CompareError(f"{p}: does not parse as json ({e})") from e


def compare_file(a, b):
    """(equal, dropped key paths, description of the difference)."""
    ba, bb = a.read_bytes(), b.read_bytes()
    if ba == bb:
        return True, [], ""
    if a.suffix == ".json":
        kept, dropped = jdiff(load_json(a), load_json(b))
        return not kept, dropped, f"json values differ at {kept[:20]}"
    if a.suffix == ".npz":
        try:
            za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
            xa, xb = {k: za[k] for k in za.files}, {k: zb[k] for k in zb.files}     # every array read on both sides
        except (ValueError, OSError) as e:
            raise CompareError(f"{a.name}: npz could not be read without pickle ({e})") from e
        if sorted(xa) != sorted(xb):
            return False, [], f"npz array names differ: {sorted(xa)} vs {sorted(xb)}"
        bad, dropped = [], []
        for k in sorted(xa):
            x, y = xa[k], xb[k]
            if k == "meta":
                kept, dr = jdiff(load_json(a, str(x)), load_json(b, str(y)))
                dropped += [f"meta.{p}" for p in dr]
                bad += [f"meta.{p}" for p in kept]
            elif x.dtype != y.dtype or x.shape != y.shape:
                bad.append(f"{k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
            elif x.tobytes() != y.tobytes():
                n = int(np.count_nonzero((np.ascontiguousarray(x).reshape(x.size, -1).view(np.uint8)
                                          != np.ascontiguousarray(y).reshape(y.size, -1).view(np.uint8)).any(1)))
                bad.append(f"{k}: {n} element(s) differ in bytes")
        return not bad, dropped, f"npz: {bad[:20]}"
    first = next((i for i, (x, y) in enumerate(zip(ba, bb)) if x != y), min(len(ba), len(bb)))
    return False, [], f"bytes differ: sizes {len(ba)} vs {len(bb)}, first difference at offset {first}"


def is_tmp(p):
    return p.name.endswith(".tmp") or ".tmp." in p.name


def is_started(p):
    return p.parts[-2:-1] == ("t2_fresh",) and p.name.endswith(".started")


def is_done(p):
    return p.parts[-2:-1] == ("t2_fresh",) and p.name in STAGES


def is_step(p):
    return len(p.parts) >= 4 and p.parts[-3] == "steps" and p.parts[-4] == "t2_fresh" and p.suffix == ".json"


def timestamp_ok(b):
    try:
        time.strptime(b.decode(), "%Y-%m-%d %H:%M:%S")
        return True
    except (ValueError, UnicodeDecodeError):
        return False


def walk(T):
    files, dirs, odd = set(), set(), []
    for p in T.rglob("*"):
        rel = p.relative_to(T)
        if p.is_symlink():
            odd.append(f"{rel} (symlink)")
        elif p.is_dir():
            dirs.add(rel)
        elif p.is_file():
            files.add(rel)
        else:
            odd.append(f"{rel} (special file)")
    return files, dirs, odd


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare_step(rel, A, B):
    """(equal-not-identical entries, problems) for one step marker present on both sides."""
    ma, mb = load_json(A / rel), load_json(B / rel)
    probs, listed = [], []
    kept, dropped = jdiff({k: v for k, v in ma.items() if k != "sha256"}, {k: v for k, v in mb.items() if k != "sha256"})
    if kept:
        probs.append(f"marker fields differ: {kept}")
    ha, hb = ma.get("sha256", {}), mb.get("sha256", {})
    if set(ha) != set(hb):
        probs.append(f"recorded-file sets differ: only A {sorted(set(ha) - set(hb))}, only B {sorted(set(hb) - set(ha))}")
    for f in sorted(set(ha) | set(hb)):
        for side, T, h in (("A", A, ha), ("B", B, hb)):
            if f in h and (not (T / f).is_file() or (T / f).is_symlink() or sha(T / f) != h[f]):
                probs.append(f"{f}: tree {side}'s marker hash does not match its own file (missing or changed)")
    for f in sorted(set(ha) & set(hb)):
        if ha[f] == hb[f]:
            continue
        if not ((A / f).is_file() and (B / f).is_file()):
            probs.append(f"{f}: hashes differ and the file is missing on a side")
            continue
        eq, dr, why = compare_file(A / f, B / f)
        if eq:
            listed.append(dict(file=str(rel), kind="step marker: recorded hash differs, file equal under the rules",
                               recorded_file=f, dropped_keys=dr))
        else:
            probs.append(f"{f}: hashes differ and the file is not equal under the rules ({why})")
    if dropped and not probs:
        listed.append(dict(file=str(rel), kind="step marker: at/adopted differ", dropped_keys=dropped))
    return listed, probs


def first_boxloops(text):
    out = {}
    for k, n in BOXLOOP.findall(text):
        out.setdefault(k, int(n))
    return out


def wall(p):
    parts = p.read_text().split(maxsplit=1) if p.is_file() else []
    return parts[1] if len(parts) == 2 else None


def interruption(stage, log_text, A, B, b_log_text):
    """Evidence, tied to tree A, that A's run was interrupted and resumed inside the box loop; and, tied to tree B,
    that B's run was NOT (review 3 m-b: two resumed runs share a deterministic resume error and would PASS)."""
    sa, sb = (T / "state" / "t2_fresh" / f"{stage}.started" for T in (A, B))
    wall_a, wall_b = wall(sa), wall(sb)
    m = re.search(rf"T2FRESH RESUME stage {re.escape(stage)} \(first started (.+?)\)", log_text)
    pos = m.start() if m else len(log_text)
    before, after = first_boxloops(log_text[:pos]), first_boxloops(log_text[pos:])
    boxes = {k: [before[k], after[k]] for k in before if k in after}
    mb = re.search(rf"T2FRESH FIRST START stage {re.escape(stage)} \((.+?)\)", b_log_text)
    b_first = first_boxloops(b_log_text)
    b_same_n = {k: [n, b_first.get(k)] for k, n in before.items()}
    ev = dict(resume_stage_line=bool(m), first_started_in_log=m.group(1) if m else None, a_started=wall_a,
              tied_to_tree_a=bool(m) and wall_a is not None and m.group(1) == wall_a,
              a_b_started_differ=sa.is_file() and sb.is_file() and sa.read_bytes() != sb.read_bytes(),
              resume_skip_lines=len(re.findall(r"T2FRESH RESUME skip ", log_text[pos:])), boxloop_before_after=boxes,
              box_level_resume=any(0 < m_ < n for n, m_ in boxes.values()), box_level_required=stage == "s2bg",
              b_first_start_in_log=mb.group(1) if mb else None, b_started=wall_b,
              b_tied_to_tree_b=bool(mb) and wall_b is not None and mb.group(1) == wall_b,
              b_resume_lines=len(re.findall(r"T2FRESH RESUME", b_log_text)),
              b_first_boxloop_vs_a_before=b_same_n,
              b_boxloop_matches_a=bool(b_same_n) and all(a_n == b_n for a_n, b_n in b_same_n.values()))
    ev["a_evidenced"] = (ev["tied_to_tree_a"] and ev["a_b_started_differ"] and ev["resume_skip_lines"] >= 1
                         and (ev["box_level_resume"] or not ev["box_level_required"]))
    ev["b_uninterrupted"] = ev["b_tied_to_tree_b"] and ev["b_resume_lines"] == 0 and ev["b_boxloop_matches_a"]
    ev["evidenced"] = ev["a_evidenced"] and ev["b_uninterrupted"]
    return ev


def compare(A, B, stage, log_text, b_log_text):
    assert A.is_dir() and B.is_dir() and A.resolve() != B.resolve(), "two distinct tree directories are required"
    fa, da, odd_a = walk(A)
    fb, db, odd_b = walk(B)
    tmp_a, tmp_b = sorted(str(p) for p in fa if is_tmp(p)), sorted(str(p) for p in fb if is_tmp(p))
    fa = {p for p in fa if not is_tmp(p) and not is_started(p)}
    fb = {p for p in fb if not is_tmp(p) and not is_started(p)}
    differ, listed = {}, []
    for p in sorted(fa & fb):
        if is_done(p):
            ba, bb = (A / p).read_bytes(), (B / p).read_bytes()
            if ba == bb:
                continue
            if timestamp_ok(ba) and timestamp_ok(bb):
                listed.append(dict(file=str(p), kind="stage done marker: timestamps differ", dropped_keys=[]))
            else:
                differ[str(p)] = [f"done marker neither byte-identical nor a timestamp on each side: {ba[:40]!r} vs "
                                  f"{bb[:40]!r}"]
            continue
        if is_step(p):
            ls, probs = compare_step(p, A, B)
            listed += ls
            if probs:
                differ[str(p)] = probs
            continue
        eq, dropped, why = compare_file(A / p, B / p)
        if not eq:
            differ[str(p)] = [why]
        elif (A / p).read_bytes() != (B / p).read_bytes():
            listed.append(dict(file=str(p), kind="bytes differ, equal under the rules" + (
                "" if dropped else " (formatting / key order only)"), dropped_keys=dropped))
    ev = interruption(stage, log_text, A, B, b_log_text)
    own = Path("state") / "t2_fresh" / stage
    if not ((A / own).is_file() and (B / own).is_file()):
        differ[str(own)] = [f"the stage's own done marker is missing on side(s) "
                            f"{[s for s, T in (('A', A), ('B', B)) if not (T / own).is_file()]}"]
    res = dict(stage=stage, files_compared=len(fa & fb), only_in_interrupted=sorted(map(str, fa - fb)),
               only_in_uninterrupted=sorted(map(str, fb - fa)), dirs_only_in_interrupted=sorted(map(str, da - db)),
               dirs_only_in_uninterrupted=sorted(map(str, db - da)), symlinks_or_special=odd_a + odd_b,
               differ=differ, equal_not_identical=listed, tmp_leftovers_interrupted=tmp_a,
               tmp_leftovers_uninterrupted=tmp_b, interruption=ev)
    res["passed"] = not (res["only_in_interrupted"] or res["only_in_uninterrupted"] or res["dirs_only_in_interrupted"]
                         or res["dirs_only_in_uninterrupted"] or odd_a or odd_b or differ) and ev["evidenced"]
    if not ev["evidenced"]:
        res["vacuous"] = ("no evidence that A was interrupted and resumed and B was not (see interruption: "
                          "a_evidenced, b_uninterrupted)")
    return res


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--resume-log", required=True, type=Path)
    ap.add_argument("--b-log", required=True, type=Path)
    ap.add_argument("A", type=Path)
    ap.add_argument("B", type=Path)
    a = ap.parse_args(argv)
    if a.stage not in VALIDATED:
        print(json.dumps(dict(error=f"stage {a.stage!r}: the resume control is validated for {list(VALIDATED)} only "
                                    "(review 3 m-a)"), indent=1))
        print("RESUME COMPARE ERROR")
        return 2
    try:
        res = compare(a.A, a.B, a.stage, a.resume_log.read_text(), a.b_log.read_text())
    except Exception as e:  # noqa: BLE001  (anything that stops the evaluation is an ERROR, never a PASS or a FAIL)
        print(json.dumps(dict(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:]), indent=1))
        print("RESUME COMPARE ERROR")
        return 2
    print(json.dumps(res, indent=1))
    print("RESUME COMPARE", "PASS" if res["passed"] else "FAIL")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
