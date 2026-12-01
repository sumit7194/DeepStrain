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
import json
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
FIELDS = ["id", "realization", "segment", "t_geo", "mass1", "mass2", "ra", "dec", "psi", "inclination",
          "coa_phase", "chirp_distance", "distance"]


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def lock_seed(h):
    """T2 registration §1 + plan §3: the fresh injection seed int(h[:8], 16), where h is the step-4 (p-locking) commit.
    Refused unless h is a full 40-hex commit, an ancestor of HEAD, and holds reports/stepT2_lock.json AT h."""
    import subprocess
    root = B.parent.parent
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    assert len(h) == 40 and all(c in "0123456789abcdef" for c in h), f"lock hash {h!r} is not a full 40-hex commit"
    assert git("cat-file", "-e", f"{h}^{{commit}}").returncode == 0, f"{h} is not a commit"
    assert git("merge-base", "--is-ancestor", h, "HEAD").returncode == 0, f"{h} is not an ancestor of HEAD"
    assert git("cat-file", "-e", f"{h}:reports/stepT2_lock.json").returncode == 0, f"{h} holds no reports/stepT2_lock.json"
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
        DS.RESULTS.mkdir(parents=True, exist_ok=True)
        (DS.RESULTS / "seed.json").write_text(json.dumps(dict(lock=lock, seed=seed, rule="int(h[:8], 16)")))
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
    with open(TABLE, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} injections ({len(rows) // K} per realization) -> {TABLE.name}")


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
