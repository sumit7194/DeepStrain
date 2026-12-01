"""LongChirp benchmark: the injection table (deterministic) and the code that adds injections to raw strain.

  python benchmark/injections.py table      # writes benchmark/injections.csv (committed; the benchmark's foreground)

Population (PLAN.md): non-spinning TaylorF2, component masses log-uniform on [0.2, 1.0] Msun, isotropic sky and
orientation, signal from 50 Hz. Distances follow the MLGWSC-1 chirp-distance convention:
d = d_c * (Mc / Mc_BNS)^(5/6), Mc_BNS = 1.4 * 2^(-1/5), with d_c uniform on [DC_LO, DC_HI] Mpc. The sensitive volume
is then estimated in chirp-distance space, as MLGWSC-1 does, so masses are comparable.

Placement: K realizations; in each test segment, geocentric merger times are spaced >= SPACING_S apart and kept
EDGE_S from the segment edges, with a uniform jitter. SPACING_S exceeds the longest in-band signal (~352 s for
0.2+0.2 Msun from 50 Hz), so no two injections overlap in either detector.
"""
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent))
from pbh import config as C  # noqa: E402
import dataset as DS  # noqa: E402  (T2 data-set switch; installs the fresh-set guard)

SEED = 20261117
K = 8
K = DS.stub_cap("y1_fg_realisations") or K  # stub count cap (None outside fresh_stub)
SPACING_S, EDGE_S, JITTER_S = 480, 400, 60
DC_LO, DC_HI = 5.0, 500.0  # Mpc, chirp distance. DC_HI measured, not guessed: on segment 1249001472 the largest
# network SNR x d_c was ~2,200 Mpc (SNR 8 at d_c = 272), so with a 300 Mpc cap a good pipeline would still find
# injections at the edge and the volume would be truncated. At 500 Mpc the best-oriented source is below SNR ~6.
MC_BNS = 1.4 * 2 ** -0.2
TABLE = DS.INJ
SEED_JSON = DS.STATE / "seed.json"
FIELDS = ["id", "realization", "segment", "t_geo", "mass1", "mass2", "ra", "dec", "psi", "inclination",
          "coa_phase", "chirp_distance", "distance"]


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def lock_seed(h):
    """T2 registration §1 + plan §3: the fresh injection seed int(h[:8], 16), where h is the step-4 (p-locking) commit.
    A6.3: h must be THE commit that added reports/stepT2_lock.json (git log --diff-filter=A), and the lock file's p,
    l_max and 24 GPS must equal p16 / L128 and the fresh manifest's; any other commit is refused by name."""
    import t2_lock as LK
    assert LK.is_commit(h), f"lock hash {h!r} is not a full 40-hex commit"
    want = LK.lock_commit()
    assert h == want, f"{h} is not the commit that added {LK.LOCK_REL} ({want}): refused (A6.3)"
    LK.check_content(h)
    return int(h[:8], 16)


def table(lock=None):
    man = json.loads(DS.MANIFEST.read_text())
    if DS.FRESH:                                   # T2: the fresh table needs the lock hash; the tuning table never does
        assert lock is not None, "a fresh-set table needs --lock <step-4 hash>"
        if DS.SET == "fresh_stub" and lock == "stub":      # tests only (dataset.py refuses fresh_stub without T2_TEST)
            seed = 1
        else:
            seed = lock_seed(lock)
        assert not TABLE.exists(), f"{TABLE} exists: write-once"
    else:
        assert lock is None, "the tuning table has its own fixed seed"
        seed = SEED
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(K):
        for g in man["test"]:
            slots = np.arange(g + EDGE_S, g + C.SEGMENT_LEN - EDGE_S - JITTER_S + 1, SPACING_S)
            for t in slots:
                m1, m2 = np.exp(rng.uniform(np.log(C.M_MIN), np.log(C.M_MAX), 2))
                m1, m2 = max(m1, m2), min(m1, m2)
                dc = rng.uniform(DC_LO, DC_HI)
                rows.append(dict(
                    id=len(rows), realization=r, segment=g, t_geo=round(float(t + rng.uniform(0, JITTER_S)), 6),
                    mass1=round(m1, 6), mass2=round(m2, 6), ra=round(rng.uniform(0, 2 * np.pi), 6),
                    dec=round(float(np.arcsin(rng.uniform(-1, 1))), 6), psi=round(rng.uniform(0, np.pi), 6),
                    inclination=round(float(np.arccos(rng.uniform(-1, 1))), 6),
                    coa_phase=round(rng.uniform(0, 2 * np.pi), 6), chirp_distance=round(dc, 4),
                    distance=round(dc * (chirp_mass(m1, m2) / MC_BNS) ** (5 / 6), 4)))
    fields = FIELDS
    if DS.FRESH:                  # A6.3 (b'): the table carries its seed as one constant numeric column after FIELDS
        fields = FIELDS + ["seed"]
        for row in rows:
            row["seed"] = seed
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fields)
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode()
    if DS.FRESH:                  # seed.json first (h, seed, the table's sha256), then the table: both atomic (A6.3, A6.4)
        DS.STATE.mkdir(parents=True, exist_ok=True)      # plan §3: fresh_o3b/state/seed.json (was results/)
        tmp = SEED_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(lock=lock, seed=seed, rule="int(h[:8], 16)",
                                       table_sha256=hashlib.sha256(data).hexdigest())))
        os.replace(tmp, SEED_JSON)
    tmp = TABLE.with_suffix(".tmp")                       # atomic (A6.4): a table that exists is complete
    tmp.write_bytes(data)
    os.replace(tmp, TABLE)
    print(f"{len(rows)} injections ({len(rows) // K} per realization) -> {TABLE.name}")


def table_check():
    """A6.3 (b'), fail closed, at every fresh stage start after `inject`: state/seed.json names h, the seed and the
    table's sha256; the table hashes to it; its `seed` column is constant on every row and equals seed.json's seed,
    which is int(h[:8], 16) with h the commit that ADDED reports/stepT2_lock.json (the test stub's 'stub' lock: seed 1)."""
    rec = json.loads(SEED_JSON.read_text())
    assert hashlib.sha256(TABLE.read_bytes()).hexdigest() == rec["table_sha256"], \
        "injections.csv does not hash to state/seed.json's table_sha256 (A6.3)"
    if DS.SET == "fresh_stub" and rec["lock"] == "stub":              # tests only
        want = 1
    else:
        import t2_lock as LK
        assert rec["lock"] == LK.lock_commit(), f"seed.json's lock {rec['lock']} is not the lock-adding commit (A6.3)"
        want = int(rec["lock"][:8], 16)
    assert rec["seed"] == want, f"seed.json seed {rec['seed']} != int(h[:8], 16) = {want} (A6.3)"
    with open(TABLE) as f:
        seeds = {r["seed"] for r in csv.DictReader(f)}
    assert seeds == {str(want)}, f"injections.csv seed column {sorted(seeds)[:3]} is not constant {want} (A6.3)"
    return rec


def detector_signal(row, ifo):
    """Strain of one injection in one detector: (array, start GPS). One waveform and one coa_phase are shared by
    both detectors; pycbc's project_wave applies the antenna pattern and the geocentre-to-detector delay."""
    from pycbc.detector import Detector
    from pycbc.waveform import get_td_waveform
    hp, hc = get_td_waveform(approximant=C.APPROXIMANT, mass1=row["mass1"], mass2=row["mass2"],
                             delta_t=1.0 / C.SAMPLE_RATE, f_lower=C.F_LOWER, distance=row["distance"],
                             inclination=row["inclination"], coa_phase=row["coa_phase"])
    hp.start_time += row["t_geo"]
    hc.start_time += row["t_geo"]
    h = Detector(ifo).project_wave(hp, hc, row["ra"], row["dec"], row["psi"])
    return h.numpy().astype(np.float64), float(h.start_time)


def add_signal(strain, seg_gps, sig, sig_start):
    """Add `sig` (starting at GPS sig_start) to raw strain starting at seg_gps. The sub-sample part of the offset
    is applied as an exact frequency-domain delay on a zero-padded copy, so the merger time is not rounded."""
    off = (sig_start - seg_gps) * C.SAMPLE_RATE
    i0 = int(np.floor(off))
    frac = off - i0
    n = len(sig) + 64
    f = np.fft.rfftfreq(n, d=1.0)
    shifted = np.fft.irfft(np.fft.rfft(np.concatenate([sig, np.zeros(64)])) * np.exp(-2j * np.pi * f * frac), n=n)
    lo, hi = max(i0, 0), min(i0 + n, len(strain))
    strain[lo:hi] += shifted[lo - i0:hi - i0]
    return strain


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--lock" else None)
    else:
        raise SystemExit(__doc__)
