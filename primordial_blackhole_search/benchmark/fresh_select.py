"""T2 §1: draw the 24 fresh O3a H1∩L1 segments by the frozen rule (PREREG_coherent2.md §2), from GWOSC timeline and
event METADATA only: no strain is fetched or opened. Writes benchmark/fresh_manifest.json and prints a log.

Rule, verbatim: H1_DATA and L1_DATA both; >= 64 s from any GWTC-2.1 confident or marginal event; GPS in
[1249000000, 1253977218]; excluding every GPS already used anywhere in this repo (benchmark test and dev,
data/manifest.json, the Build C and N5 coincident lists, the device_stream O3a pool); from the remaining eligible
list, 24 picked evenly spaced (if fewer than 24, extend backwards after DEV_FROM, recorded).
Implementation choices, stated: segment candidates are whole GWOSC files (GPS multiples of 4096, fetch.coincident);
"already used" is applied as OVERLAP (|g - u| < 4096 s), stricter than exact match, since the other lists are not all
4096-aligned; Build C's list was never committed (it lived on the VM), so it is recomputed with its own committed
code (scripts/fetch_coinc.discover_coincident, its own exclude set). Deterministic given GWOSC's metadata.

  python benchmark/fresh_select.py
"""
import json
import sys
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
P = B.parent
sys.path.insert(0, str(P))
sys.path.insert(0, str(P / "scripts"))
sys.path.insert(0, str(B))
import fetch as F                       # noqa: E402
from pbh import config as C             # noqa: E402

T0, T1, N = 1249000000, 1253977218, 24


def used_lists():
    u = {}
    m = json.loads((B / "manifest.json").read_text())
    u["benchmark_test"], u["benchmark_dev"] = m["test"], m["dev"]
    dm = json.loads((P / "data" / "manifest.json").read_text())
    u["data_manifest"] = sorted({g for d in dm.values() for v in d.values() for g in v})
    u["N5_triple_segs"] = json.loads((P / "data" / "triple_segs.json").read_text())
    ds = json.loads((P / "device_stream" / "stream_segments.json").read_text())
    u["device_stream_pool"] = sorted(set(ds["pool_seed0"]) | set(ds["pool_seed1"]))
    import fetch_coinc as FC
    u["buildC_recomputed"] = FC.discover_coincident(FC.N_WANT, set(dm["H1"]["train"] + dm["H1"]["val"]))
    return u


def main():
    u = used_lists()
    allu = np.array(sorted({int(g) for v in u.values() for g in v}))
    elig, n_ev = F.coincident(T0, T1, 10 ** 9, set())
    keep = [g for g in elig if not np.any(np.abs(allu - g) < C.SEGMENT_LEN)]
    by = {k: int(sum(np.any(np.abs(np.array(v) - g) < C.SEGMENT_LEN) for g in elig)) for k, v in u.items()}
    print(json.dumps(dict(n_eligible_before_exclusion=len(elig), n_after=len(keep), removed_by_source=by,
                          used_in_window={k: int(np.sum((np.array(v) >= T0 - C.SEGMENT_LEN) & (np.array(v) <= T1)))
                                          for k, v in u.items()}, keep=keep), indent=1), flush=True)
    assert len(keep) >= N, f"only {len(keep)} eligible; the backwards extension is not implemented: STOP"
    pick = [keep[int(i)] for i in np.linspace(0, len(keep) - 1, N)]
    out = dict(rule="PREREG_coherent2.md §2, verbatim; overlap exclusion; whole GWOSC files", window=[T0, T1],
               n_eligible_before_exclusion=len(elig), n_eligible_after_exclusion=len(keep), n_events_in_window=n_ev,
               used_counts={k: len(v) for k, v in u.items()},
               used_in_window={k: int(np.sum((np.array(v) >= T0 - C.SEGMENT_LEN) & (np.array(v) <= T1))) for k, v in u.items()},
               buildC_recomputed_range=[min(u["buildC_recomputed"]), max(u["buildC_recomputed"])],
               fresh=pick, strain_fetched=False)
    out_f = B / "fresh_manifest.json"
    assert not out_f.exists(), "fresh_manifest.json exists; write-once"
    out_f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
