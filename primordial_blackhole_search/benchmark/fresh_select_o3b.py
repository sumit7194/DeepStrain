"""T2 §1 (O3b): draw the 24 fresh H1∩L1 segments by the frozen rule with the era changed to O3b (Sumit's ruling,
option A; the conditions are committed in reports/stepT2_registration_DRAFT.md §1 at 8f1605a, BEFORE this run).
GWOSC run, timeline and event METADATA only; no strain is fetched or opened. The O3a exhaustion record is
fresh_select.py / fresh_select.log (1 of 24 eligible).

Rule: H1_DATA and L1_DATA; whole GWOSC files (GPS multiples of 4096, as fetch.coincident); >= 64 s from any GWTC-3
confident or marginal event; inside GWOSC's O3b run segment; excluding by overlap (|dt| < 4096 s) every GPS the repo
has read (all O3a lists carried over, plus the files around the two O3b events whose strain the ringdown arc read,
which the event rule must already exclude: asserted); 24 picked evenly spaced (np.linspace, as fetch.coincident).

  python benchmark/fresh_select_o3b.py      # writes benchmark/fresh_manifest_o3b.json (write-once)
"""
import json
import sys
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
import fresh_select as FS               # noqa: E402  (the repo-use lists, as for O3a)
from pbh import config as C             # noqa: E402

N, CATS = 24, ("GWTC-3-confident", "GWTC-3-marginal")
RINGDOWN_O3B_READS = ("GW200129_065458", "GW200224_222234")   # strain read +-32 s (rdlib.fetch_whitened)


def main():
    from gwosc import datasets
    from gwosc.timeline import get_segments
    out_f = B / "fresh_manifest_o3b.json"
    assert not out_f.exists(), "fresh_manifest_o3b.json exists; write-once"
    t0, t1 = datasets.run_segment("O3b")
    h1, l1 = get_segments("H1_DATA", t0, t1), get_segments("L1_DATA", t0, t1)
    ev = {}
    for cat in CATS:
        for e in datasets.find_datasets(type="events", catalog=cat, segment=(t0, t1)):
            try:
                ev[e] = datasets.event_gps(e)
            except ValueError:
                pass
    reads = {e: datasets.event_gps(e) for e in RINGDOWN_O3B_READS}
    elig = []
    for s, e in h1:
        t = -(-s // C.SEGMENT_LEN) * C.SEGMENT_LEN
        while t + C.SEGMENT_LEN <= e:
            g = int(t)
            if (any(ls <= g and le >= g + C.SEGMENT_LEN for ls, le in l1)
                    and not any(g - 64 <= x <= g + C.SEGMENT_LEN + 64 for x in ev.values())):
                elig.append(g)
            t += C.SEGMENT_LEN
    for e, x in reads.items():          # the ringdown-read files must already be excluded by the event rule
        assert not any(g <= x < g + C.SEGMENT_LEN for g in elig), f"{e} ({x}) lies in an eligible file: STOP"
    u = FS.used_lists()
    allu = np.array(sorted({int(g) for v in u.values() for g in v} | {int(x) for x in reads.values()}))
    keep = [g for g in elig if not np.any(np.abs(allu - g) < C.SEGMENT_LEN)]
    rec = dict(run="O3b", run_segment=[int(t0), int(t1)], catalogs=list(CATS), n_events_in_run=len(ev),
               ringdown_o3b_reads={e: float(x) for e, x in reads.items()}, n_eligible=len(elig),
               n_after_repo_exclusion=len(keep),
               removed_by_source={k: int(sum(np.any(np.abs(np.array(v) - g) < C.SEGMENT_LEN) for g in elig))
                                  for k, v in u.items()})
    print(json.dumps(rec, indent=1), flush=True)
    assert len(keep) >= N, f"only {len(keep)} eligible in O3b: STOP"
    rec["fresh"] = [keep[int(i)] for i in np.linspace(0, len(keep) - 1, N)]
    rec["strain_fetched"] = False
    out_f.write_text(json.dumps(rec, indent=1))
    print(json.dumps(dict(fresh=rec["fresh"]), indent=1))


if __name__ == "__main__":
    main()
