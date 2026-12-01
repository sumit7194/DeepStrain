#!/usr/bin/env python3
"""T2 A4 plants (the Bridge, 2026-12-01): the stage-1 count check, both ways. Synthetic caught records only, no data.
  (i)  a tie at position n1 (caught selected n1 - 1): step T's old assert (len == n1) FAILS, the new check PASSES;
  (ii) a real mismatch (one candidate missing from the re-derived set): the new check still FAILS;
  (iii) no tie, everything equal: both pass.
    primordial_blackhole_search/.venv/bin/python tools/t2_n1_test.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"))
import coh2t_drive as D  # noqa: E402

old = lambda n, st: n == st["n1"]
n1 = 100
tie = dict(n1=n1, candidates={"0_0": list(range(60)), "1_3": list(range(39))})       # 99 selected: tie at position n1
clean = dict(n1=n1, candidates={"0_0": list(range(60)), "1_3": list(range(40))})     # 100 selected: no tie
cases = [("(i) tie at n1: old assert fails", old(99, tie), False),
         ("(i) tie at n1: new check passes", D.bg_count_ok(99, tie), True),
         ("(ii) one candidate missing from the re-derived set: new check fails", D.bg_count_ok(98, tie), False),
         ("(ii') one extra re-derived candidate: new check fails", D.bg_count_ok(100, tie), False),
         ("(iii) no tie: old passes", old(100, clean), True),
         ("(iii) no tie: new passes", D.bg_count_ok(100, clean), True)]
bad = 0
for name, got, want in cases:
    ok = got == want
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}")
print(f"{len(cases) - bad} passed, {bad} failed (of {len(cases)})")
sys.exit(1 if bad else 0)
