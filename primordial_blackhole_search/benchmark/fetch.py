"""LongChirp benchmark: discover the test/dev segments and fetch them, one file at a time, resumably.

  python benchmark/fetch.py discover   # writes benchmark/manifest.json (GPS lists only; network, small)
  python benchmark/fetch.py fetch      # fetches every (ifo, gps) missing from benchmark/data/, then records sha256

Each unit is one detector-segment, saved as float32 .npy and written atomically. State is in
benchmark/state/fetch_state.json. Touch the set's own <root>/state/PAUSE (benchmark/state/PAUSE for tuning,
benchmark/fresh_o3b/state/PAUSE for T2) to stop cleanly between units, and re-run to resume (run.sh names the same).
Rules (PLAN.md, amended 2026-11-25 by the fleet rule "no hard cap may end a job"): below 5 GB free disk the fetch
WAITS and alerts the Bridge, resuming at >= 6 GB; failed files are retried indefinitely with backoff 10/30/60 min
(then every 60 min), never skipped, and the Bridge is alerted after 3 consecutive failures; it also yields while the
macOS 27.2 regression fetch is running.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent))
from pbh import config as C  # noqa: E402
import dataset as DS  # noqa: E402  (T2 data-set switch; installs the fresh-set guard)

DATA, STATE = DS.DATA, DS.STATE
MANIFEST, STATE_F, PAUSE = DS.MANIFEST, STATE / "fetch_state.json", STATE / "PAUSE"
N_TEST, N_DEV = 24, 8
TEST_FROM, O3A_END = 1249000000, 1253977218
DEV_FROM = C.SCAN_START + C.SCAN_DAYS * 86400  # after the baselines' training scan window
BACKOFF_S = (600, 1800, 3600)
MIN_FREE_GB, RESUME_FREE_GB = 5.0, 6.0
INBOX = Path(os.environ.get("GUARD_INBOX", "/Users/sumit/Github/.claude-coordination/inbox/bridge"))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def atomic_json(path, obj):
    DS.atomic_write(path, json.dumps(obj, indent=1), tmp=path.with_suffix(".tmp"))   # review 3 m-d: full-synced


def coincident(t0, t1, n, exclude):
    from gwosc import datasets
    from gwosc.timeline import get_segments
    h1, l1 = get_segments("H1_DATA", t0, t1), get_segments("L1_DATA", t0, t1)
    ev = []
    for cat in ("GWTC-2.1-confident", "GWTC-2.1-marginal"):
        for e in datasets.find_datasets(type="events", catalog=cat, segment=(t0, t1)):
            try:
                ev.append(datasets.event_gps(e))
            except ValueError:
                pass
    out = []
    for s, e in h1:  # segments = whole GWOSC files (GPS multiples of 4096), so each is ONE download
        t = -(-s // C.SEGMENT_LEN) * C.SEGMENT_LEN
        while t + C.SEGMENT_LEN <= e:
            g = int(t)
            if (g not in exclude and any(ls <= g and le >= g + C.SEGMENT_LEN for ls, le in l1)
                    and not any(g - 64 <= x <= g + C.SEGMENT_LEN + 64 for x in ev)):
                out.append(g)
            t += C.SEGMENT_LEN
    if len(out) > n:  # spread the picks evenly over the window: more noise variety than the first n in a row
        out = [out[int(i)] for i in np.linspace(0, len(out) - 1, n)]
    return out, len(ev)


def discover():
    m = json.loads((C.DATA_DIR / "manifest.json").read_text())  # tuning-only (O3a discovery; pbh data, not a T2 tree)
    used = {g for d in m.values() for v in d.values() for g in v}
    test, n_ev_t = coincident(TEST_FROM, O3A_END, N_TEST, used)
    dev, n_ev_d = coincident(DEV_FROM, TEST_FROM, N_DEV, used)
    assert len(test) == N_TEST and len(dev) == N_DEV, (len(test), len(dev))
    overlap = [g for g in test + dev if any(abs(g - u) < C.SEGMENT_LEN for u in used)]
    assert not overlap, overlap
    atomic_json(MANIFEST, {"run": "O3a", "segment_len_s": C.SEGMENT_LEN, "sample_rate": C.SAMPLE_RATE,
                           "flags": ["H1_DATA", "L1_DATA"], "excluded_catalogs": ["GWTC-2.1-confident",
                           "GWTC-2.1-marginal"], "event_pad_s": 64, "test": test, "dev": dev, "sha256": {}})
    log(f"test {len(test)} ({test[0]}..{test[-1]}), dev {len(dev)} ({dev[0]}..{dev[-1]}); "
        f"events excluded in windows: {n_ev_t}/{n_ev_d}")


def alert(tag, text):
    INBOX.mkdir(parents=True, exist_ok=True)
    (INBOX / f"{time.strftime('%Y-%m-%d_%H%M%S')}_deepstrain_fetch_{tag}.md").write_text(
        f"# deepstrain -> Bridge: benchmark fetch {tag} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n- {text}\n")


def free_gb():
    return shutil.disk_usage("/").free / 1e9


def regression_fetch_running():
    """pgrep, not ps: /bin/ps is setuid and macOS refuses to exec it inside any sandbox-exec profile (T2 stub attempt
    13, 2026-12-02). Argument list, no shell, so no command line here carries the pattern; pgrep excludes itself."""
    r = subprocess.run(["/usr/bin/pgrep", "-f", "fetch_test_segments.py"], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        raise RuntimeError(f"pgrep rc {r.returncode}: {r.stderr.strip()}")
    return r.returncode == 0


def download(url, dest, honour_pause=True):
    """curl with resume. GWOSC drops long transfers mid-file (2026-11-17: gwpy reported 'failed to get data from
    any source' for every file while 1 MB ranged reads worked), so a dropped connection that made progress is
    resumed, not counted as a failure. Only a pass with no new bytes raises. The transfer is interrupted (and later
    resumed from the partial file) on PAUSE or while the 27.2 regression fetch runs: one GWOSC transfer at a time."""
    while True:
        before = dest.stat().st_size if dest.exists() else 0
        p = subprocess.Popen(["curl", "-sfL", "-C", "-", "--connect-timeout", "60", "--speed-limit", "2000",
                              "--speed-time", "300", "-o", str(dest), url])
        while p.poll() is None:
            if honour_pause and (PAUSE.exists() or regression_fetch_running()):
                p.terminate(); p.wait()
                if PAUSE.exists():
                    raise SystemExit(log("PAUSE flag present: transfer interrupted, partial file kept for resume"))
                log("yielding mid-file: 27.2 regression fetch is running (partial file kept)")
                while regression_fetch_running() and not PAUSE.exists():
                    time.sleep(60)
                break
            time.sleep(15)
        if p.returncode == 0:
            return
        if p.returncode < 0:  # we interrupted it to yield; resume from the partial file
            continue
        r = p
        after = dest.stat().st_size if dest.exists() else 0
        if after <= before:
            raise RuntimeError(f"curl exit {r.returncode}, no progress at {after} B")
        log(f"  resumed transfer: {before} -> {after} B (curl exit {r.returncode})")
        time.sleep(30)


def fetch_one(ifo, gps):
    import h5py
    from gwosc.locate import get_urls
    urls = [u for u in get_urls(ifo, gps, gps + C.SEGMENT_LEN, sample_rate=C.SAMPLE_RATE)
            if u.endswith(f"-{gps}-{C.SEGMENT_LEN}.hdf5")]
    assert len(urls) == 1 and f"-{gps}-{C.SEGMENT_LEN}.hdf5" in urls[0], urls
    raw = DATA / urls[0].rsplit("/", 1)[1]
    download(urls[0], raw)
    raw_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    with h5py.File(raw, "r") as f:
        assert int(f["meta/GPSstart"][()]) == gps, f["meta/GPSstart"][()]
        x = np.asarray(f["strain/Strain"][()], dtype=np.float32)
        dq = np.asarray(f["quality/simple/DQmask"][()])
    assert x.size == C.SEGMENT_LEN * C.SAMPLE_RATE and np.isfinite(x).all(), (x.size, np.isfinite(x).mean())
    assert (dq & 1).all(), "DATA bit not set over the whole file"
    out = DATA / f"{ifo}_{gps}.npy"
    tmp = DATA / f"{ifo}_{gps}.tmp.npy"
    np.save(tmp, x)
    os.replace(tmp, out)
    raw.unlink()
    return {"gwosc_url": urls[0], "gwosc_sha256": raw_sha, "npy_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}


def fresh_init():
    """T2 (registration §1): the fresh set's manifest from the committed O3b selection (fresh_manifest_o3b.json,
    2f40ce4), write-once. Its sha256 map is filled by fetch and committed before any Y0 / Y1 / S2 step."""
    assert DS.SET == "fresh_o3b", "fresh_init writes the fresh_o3b manifest only (T2_SET=fresh_o3b)"
    assert not MANIFEST.exists(), f"{MANIFEST} exists: write-once"
    sel = json.loads((B / "fresh_manifest_o3b.json").read_text())
    assert len(sel["fresh"]) == N_TEST and sel["strain_fetched"] is False, "unexpected O3b selection record"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(MANIFEST, {"run": "O3b", "segment_len_s": C.SEGMENT_LEN, "sample_rate": C.SAMPLE_RATE,
                           "flags": ["H1_DATA", "L1_DATA"], "selection": "benchmark/fresh_manifest_o3b.json (2f40ce4)",
                           "test": sel["fresh"], "dev": [], "sha256": {}})
    log(f"fresh manifest: {len(sel['fresh'])} O3b segments -> {MANIFEST}")
    return 0


def fetch():
    DATA.mkdir(parents=True, exist_ok=True); STATE.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text())
    st = json.loads(STATE_F.read_text()) if STATE_F.exists() else {"failures": {}, "skipped": []}
    units = [(i, g) for g in man["test"] + man["dev"] for i in ("H1", "L1")]
    consecutive = 0
    for ifo, g in units:
        key = f"{ifo}_{g}"
        if key in man["sha256"]:  # files skipped under the old 3-failure rule are retried now (never skip)
            continue
        while True:
            if PAUSE.exists():
                log("PAUSE flag present: stopping cleanly"); return 0
            if free_gb() < MIN_FREE_GB:
                log(f"WAIT: free disk {free_gb():.1f} GB < {MIN_FREE_GB}; paused until >= {RESUME_FREE_GB}")
                alert("disk_wait", f"fetch waiting (not stopped): free disk {free_gb():.1f} GB < {MIN_FREE_GB} GB")
                while free_gb() < RESUME_FREE_GB and not PAUSE.exists():
                    time.sleep(60)
                log(f"resumed: free disk {free_gb():.1f} GB"); alert("disk_resumed", f"free disk {free_gb():.1f} GB")
                continue
            if regression_fetch_running():
                log("yielding: 27.2 regression fetch is running"); time.sleep(300); continue
            t = time.time()
            try:
                sha = fetch_one(ifo, g)
            except Exception as e:  # noqa: BLE001 -- every GWOSC failure mode is handled the same way: back off
                n = st["failures"].get(key, 0) + 1
                st["failures"][key] = n
                log(f"FAIL {key} attempt {n}: {type(e).__name__} {str(e)[:160]} ({time.time() - t:.0f} s)")
                consecutive += 1
                if consecutive == 3:
                    alert("gwosc_failing", f"3 consecutive failed attempts (latest {key}); still retrying with backoff, nothing skipped")
                atomic_json(STATE_F, st)
                for _ in range(BACKOFF_S[min(n, len(BACKOFF_S)) - 1] // 30):
                    if PAUSE.exists():
                        break
                    time.sleep(30)
                continue
            man["sha256"][key] = sha
            atomic_json(MANIFEST, man); atomic_json(STATE_F, st)
            consecutive = 0
            log(f"ok {key} {time.time() - t:.0f} s | done {len(man['sha256'])}/{len(units)} | free {free_gb():.1f} GB")
            break
    log(f"FETCH COMPLETE: {len(man['sha256'])}/{len(units)} ok, skipped {st['skipped']}")
    return 0


if __name__ == "__main__":
    sys.exit({"discover": discover, "fetch": fetch, "fresh_init": fresh_init}[sys.argv[1]]())
