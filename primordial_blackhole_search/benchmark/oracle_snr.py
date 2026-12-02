"""Y0 oracle: optimal network SNR of every injection (true template, real PSD of its own test segment, band [40, 1024]
Hz, the project's whitened-domain convention verified against pycbc sigma in golden_injection.py). A ceiling, not a
pipeline. Resumable: one checkpoint file per segment in benchmark/state/oracle/.

  python benchmark/oracle_snr.py [segment ...]     (default: every test segment whose H1 and L1 are on disk)
Writes benchmark/results/oracle_snr.csv when all segments are done.
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent)); sys.path.insert(0, str(B))
from pbh.data import estimate_psd, whiten  # noqa: E402
import injections as I  # noqa: E402
import dataset as DS  # noqa: E402  (T2 data-set switch; installs the fresh-set guard)

CK = DS.STATE / "oracle"


def segment(g, rows):
    out = {}
    for d in ("H1", "L1"):
        x = np.load(DS.DATA / f"{d}_{g}.npy").astype(np.float64)
        psd = estimate_psd(x)
        for r in rows:
            sig, t0 = I.detector_signal(r, d)
            out.setdefault(r["id"], {})[d] = float(np.sqrt(np.sum(whiten(I.add_signal(np.zeros_like(x), g, sig, t0), psd) ** 2)))
    return {i: dict(v, net=float(np.hypot(v["H1"], v["L1"]))) for i, v in out.items()}


def main():
    CK.mkdir(parents=True, exist_ok=True)
    with open(I.TABLE) as f:
        rows = [{k: (float(v) if k not in ("id", "realization", "segment") else int(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]
    tag = hashlib.sha256(I.TABLE.read_bytes()).hexdigest()  # a checkpoint counts only for the table it was made from
    segs = [int(a) for a in sys.argv[1:]] or DS.segments()
    for g in segs:
        ck = CK / f"{g}.json"
        if (ck.exists() and json.loads(ck.read_text()).get("table_sha256") == tag) or not all((DS.DATA / f"{d}_{g}.npy").exists() for d in ("H1", "L1")):
            continue
        res = segment(g, [r for r in rows if r["segment"] == g])
        tmp = ck.with_suffix(".tmp"); tmp.write_text(json.dumps({"table_sha256": tag, **res})); os.replace(tmp, ck)
        print(g, "done", len(res), flush=True)
    cks = [json.loads(p.read_text()) for p in CK.glob("*.json")]
    done = {int(k): v for c in cks if c.get("table_sha256") == tag for k, v in c.items() if k != "table_sha256"}
    if len(done) == len(rows):
        DS.RESULTS.mkdir(parents=True, exist_ok=True)
        out = DS.RESULTS / "oracle_snr.csv"
        tmp = out.with_suffix(".tmp")                                # atomic (T2 A6.4; review M1)
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "snr_H1", "snr_L1", "snr_net"])
            for i in sorted(done):
                w.writerow([i, *(round(done[i][k], 4) for k in ("H1", "L1", "net"))])
        os.replace(tmp, out)
        print("ORACLE COMPLETE", len(done))
    else:
        print(f"ORACLE INCOMPLETE: {len(done)} of {len(rows)} injections (missing strain?); no csv written", flush=True)


if __name__ == "__main__":
    main()
