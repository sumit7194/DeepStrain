#!/usr/bin/env python3
"""T2 A6.9 band self-test (the Bridge's ruling (B), 2026-12-02): t2_verdict.band_of on synthetic (R, CI_lo, CI_hi), against
the frozen §5 text (SURVIVES: R >= 1.10 and CI_lo > 1.00; DIES: R < 1.00 or CI_hi < 1.10; INCONCLUSIVE otherwise) and
A6.9 (the overlap -> INCONCLUSIVE; the mirror stays DIES). The boundary equalities are exact, against the strict and
non-strict signs. No data; any set.
    primordial_blackhole_search/.venv/bin/python tools/t2_band_test.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"))
import t2_verdict as V  # noqa: E402

CASES = [  # (name, R, lo, hi, band, survives_clause, dies_clause, point_outside_side)
    ("clean SURVIVES", 1.50, 1.20, 1.80, "SURVIVES", True, False, None),
    ("clean DIES by R", 0.90, 0.70, 1.20, "DIES", False, True, None),
    ("clean DIES by CI_hi", 1.05, 0.95, 1.08, "DIES", False, True, None),
    ("clean INCONCLUSIVE", 1.05, 0.95, 1.20, "INCONCLUSIVE", False, False, None),
    ("INCONCLUSIVE: R above bar, CI_lo not above 1", 1.20, 0.98, 1.40, "INCONCLUSIVE", False, False, None),
    ("overlap -> INCONCLUSIVE (A6.9)", 1.15, 1.02, 1.08, "INCONCLUSIVE", True, True, "above"),
    ("mirror -> DIES (A6.9)", 0.95, 1.02, 1.30, "DIES", False, True, "below"),
    ("R = 1.10 exactly (>=: SURVIVES clause holds)", 1.10, 1.01, 1.30, "SURVIVES", True, False, None),
    ("CI_lo = 1.00 exactly (>: SURVIVES clause fails)", 1.20, 1.00, 1.30, "INCONCLUSIVE", False, False, None),
    ("CI_hi = 1.10 exactly (<: DIES clause fails)", 1.05, 0.95, 1.10, "INCONCLUSIVE", False, False, None),
    ("R = 1.00 exactly (<: DIES-by-R fails)", 1.00, 0.90, 1.20, "INCONCLUSIVE", False, False, None),
    ("R = 1.10, CI_hi = 1.10, CI_lo > 1 (SURVIVES, not DIES)", 1.10, 1.05, 1.10, "SURVIVES", True, False, None),
    ("R = 1.10, CI_hi just below 1.10 (overlap)", 1.10, 1.05, 1.0999999, "INCONCLUSIVE", True, True, "above"),
]


def run_cases():
    out = []
    for name, R, lo, hi, band, s, d, side in CASES:
        b, c = V.band_of(R, lo, hi)
        good = (b == band and c["band"] == band and c["survives_clause"] is s and c["dies_clause"] is d
                and c["point_outside_side"] == side and c["point_outside_ci90"] is (side is not None)
                and ("warning" in c) is (side is not None))
        out.append((name, good, b, c))
    return out


res = run_cases()
for name, good, b, c in res:
    print(f"{'ok  ' if good else 'FAIL'} {name}: band {b}, clauses S={c['survives_clause']} D={c['dies_clause']}, "
          f"outside {c['point_outside_side']}")
ok = all(g for _, g, _, _ in res)
real = V.OVERLAP_BAND                                    # the control can fail: plant the rejected ruling (C)
V.OVERLAP_BAND = "SURVIVES"
caught = [n for n, g, _, _ in run_cases() if not g]
V.OVERLAP_BAND = real
plant_ok = caught == ["overlap -> INCONCLUSIVE (A6.9)", "R = 1.10, CI_hi just below 1.10 (overlap)"]
print(f"{'ok  ' if plant_ok else 'FAIL'} planted wrong ruling (overlap -> SURVIVES) is caught by exactly the 2 overlap "
      f"cases: {caught}")
print(f"{sum(g for _, g, _, _ in res)} of {len(res)} cases passed; plant {'caught' if plant_ok else 'NOT caught'}")
sys.exit(0 if ok and plant_ok else 1)
