#!/usr/bin/env python3
"""T2 resume control (A6.4; stub attempts 14-15, the Bridge 2026-12-02). Compares the stub tree after an INTERRUPTED and
RESUMED stage (A) with the tree after the same stage run UNINTERRUPTED from the same snapshot (B). It decides a gate, so
every allowance below is narrow and printed.

PRE-DECLARED non-deterministic content (attempt 13's list, plus (a) and (b) from attempt 14's FAIL):
  - json / npz-meta keys anywhere in a record: env, seconds, peak_footprint_mb, peak_rss_mb, at, adopted (`model` is
    NOT dropped)
  - <state>/t2_fresh/<stage>.started: the wall-clock time of first launch; excluded
  - (a) <state>/t2_fresh/<stage> (stage DONE marker, t2_fresh.py): must exist on both sides or neither, and on each
    side must be exactly one "%Y-%m-%d %H:%M:%S" timestamp; its value is not compared
  - (b) step markers <state>/t2_fresh/steps/<stage>/*.json: label equal, the recorded-file key sets equal, and each
    recorded hash must match its own tree's file. A recorded hash may differ between A and B ONLY when that file exists
    on both sides and compares equal under the rules here; the keys dropped to reach that equality are printed
  - *.tmp files: listed as leftovers, never compared as output
Everything else must be identical: other files byte-equal; .json equal after the key drops; .npz equal array by array
(dtype, shape, exact values incl. NaN placement), `meta` as json after the key drops. Every file that is equal only
after dropping keys is listed with the dropped key paths whose values differed. On FAIL, each difference is described.
    python3 tools/t2_resume_compare.py <tree A> <tree B>     (exit 0 PASS, 1 FAIL)"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

DROP = {"env", "seconds", "peak_footprint_mb", "peak_rss_mb", "at", "adopted"}
STAGES = ("init", "fetch", "inject", "y1bg", "stage1bg", "s2bg", "k1", "fg", "gates", "verdict")   # t2_fresh.ORDER


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in DROP}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def paths_differing(a, b, pre=""):
    """Key paths where a and b differ (lists by index; a type or length change is reported at its own path)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{pre}.{k}" if pre else str(k)
            out += [p] if (k in a) != (k in b) else paths_differing(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in paths_differing(x, y, f"{pre}[{i}]")]
    return [] if a == b else [pre or "<root>"]


def dropped_only(paths):
    return [p for p in paths if any(part.split("[")[0] in DROP for part in p.split("."))]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare_file(a, b):
    """(equal, dropped key paths that differed, description of the difference if not equal)."""
    if a.read_bytes() == b.read_bytes():
        return True, [], ""
    if a.suffix == ".json":
        ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
        diff = paths_differing(ja, jb)
        kept = [p for p in diff if p not in dropped_only(diff)]
        return (not kept and strip(ja) == strip(jb)), dropped_only(diff), f"json keys differ: {kept[:20]}"
    if a.suffix == ".npz":
        za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
        if sorted(za.files) != sorted(zb.files):
            return False, [], f"npz arrays differ: {sorted(za.files)} vs {sorted(zb.files)}"
        dropped, bad = [], []
        for k in sorted(za.files):
            if k == "meta":
                ma, mb = json.loads(str(za[k])), json.loads(str(zb[k]))
                diff = paths_differing(ma, mb)
                dropped += [f"meta.{p}" for p in dropped_only(diff)]
                bad += [f"meta.{p}" for p in diff if p not in dropped_only(diff)]
            elif za[k].dtype != zb[k].dtype or za[k].shape != zb[k].shape:
                bad.append(f"{k}: {za[k].dtype}{za[k].shape} vs {zb[k].dtype}{zb[k].shape}")
            elif not np.array_equal(za[k], zb[k], equal_nan=True):
                n = int(np.sum(~((za[k] == zb[k]) | (np.isnan(za[k]) & np.isnan(zb[k]))))) \
                    if np.issubdtype(za[k].dtype, np.inexact) else int(np.sum(za[k] != zb[k]))
                bad.append(f"{k}: {n} element(s) differ")
        return not bad, dropped, f"npz: {bad}"
    ba, bb = a.read_bytes(), b.read_bytes()
    first = next((i for i, (x, y) in enumerate(zip(ba, bb)) if x != y), min(len(ba), len(bb)))
    return False, [], f"bytes differ: sizes {len(ba)} vs {len(bb)}, first difference at offset {first}"


def is_started(p):
    return p.parts[-2:-1] == ("t2_fresh",) and p.name.endswith(".started")


def is_done(p):
    return p.parts[-2:-1] == ("t2_fresh",) and p.name in STAGES


def is_step(p):
    return len(p.parts) >= 3 and p.parts[-3] == "steps" and p.parts[-4:-3] == ("t2_fresh",) and p.suffix == ".json"


def timestamp_ok(p):
    try:
        time.strptime(p.read_text(), "%Y-%m-%d %H:%M:%S")
        return True
    except ValueError:
        return False


def compare_step(rel, A, B):
    """(ok, allowed differences, problems) for one step marker present on both sides."""
    ma, mb = json.loads((A / rel).read_text()), json.loads((B / rel).read_text())
    probs, allowed = [], []
    other = sorted(set(ma) ^ set(mb)) + [k for k in set(ma) & set(mb) if k not in DROP | {"sha256"} and ma[k] != mb[k]]
    if other:
        probs.append(f"marker fields differ: {sorted(set(other))}")
    ha, hb = ma.get("sha256", {}), mb.get("sha256", {})
    if set(ha) != set(hb):
        probs.append(f"recorded-file sets differ: only A {sorted(set(ha) - set(hb))}, only B {sorted(set(hb) - set(ha))}")
    for f in sorted(set(ha) | set(hb)):
        for side, T, h in (("A", A, ha), ("B", B, hb)):
            if f in h and (not (T / f).is_file() or sha(T / f) != h[f]):
                probs.append(f"{f}: tree {side}'s marker hash does not match its own file (missing or changed)")
    for f in sorted(set(ha) & set(hb)):
        if ha[f] == hb[f]:
            continue
        if not ((A / f).is_file() and (B / f).is_file()):
            probs.append(f"{f}: hashes differ and the file is missing on a side")
            continue
        eq, dropped, why = compare_file(A / f, B / f)
        if eq:
            allowed.append(dict(marker=str(rel), file=f, dropped_keys=dropped))
        else:
            probs.append(f"{f}: hashes differ and the file is not equal under the rules ({why})")
    return not probs, allowed, probs


def compare(A, B):
    fa = {p.relative_to(A) for p in A.rglob("*") if p.is_file()}
    fb = {p.relative_to(B) for p in B.rglob("*") if p.is_file()}
    tmp_a = sorted(str(p) for p in fa if ".tmp" in p.name)
    tmp_b = sorted(str(p) for p in fb if ".tmp" in p.name)
    fa = {p for p in fa if ".tmp" not in p.name and not is_started(p)}
    fb = {p for p in fb if ".tmp" not in p.name and not is_started(p)}
    differ, allowed_marker, allowed_file = {}, [], []
    for p in sorted(fa & fb):
        if is_done(p):
            bad = [s for s, T in (("A", A), ("B", B)) if not timestamp_ok(T / p)]
            if bad:
                differ[str(p)] = [f"done marker on side(s) {bad} is not a single timestamp"]
            continue
        if is_step(p):
            ok, allowed, probs = compare_step(p, A, B)
            allowed_marker += allowed
            if not ok:
                differ[str(p)] = probs
            continue
        eq, dropped, why = compare_file(A / p, B / p)
        if not eq:
            differ[str(p)] = [why]
        elif dropped:
            allowed_file.append(dict(file=str(p), dropped_keys=dropped))
    only_a, only_b = sorted(map(str, fa - fb)), sorted(map(str, fb - fa))
    return dict(files_compared=len(fa & fb), only_in_interrupted=only_a, only_in_uninterrupted=only_b,
                differ=differ, allowed_marker_hash_differences=allowed_marker,
                equal_after_dropping_keys=allowed_file, tmp_leftovers_interrupted=tmp_a,
                tmp_leftovers_uninterrupted=tmp_b, passed=not (only_a or only_b or differ))


if __name__ == "__main__":
    res = compare(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(res, indent=1))
    print("RESUME COMPARE", "PASS" if res["passed"] else "FAIL")
    sys.exit(0 if res["passed"] else 1)
