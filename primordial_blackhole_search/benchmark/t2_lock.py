"""T2 step-4 lock: which commit locks p, and whether the code has moved since (A6.3, A6.6). [model: Claude Opus 5.5]

The step-4 commit ADDS reports/stepT2_lock.json (plan §3): {"p": 16, "l_max": 128, "gps": [24 test GPS], "code": {...}}.
  lock_commit()        the commit that added it (exactly one), from git history; the test stub names it in T2_STUB_LOCK
  check_content(h)     its p, l_max and 24 GPS equal the registered p16 / L128 and the fresh manifest's test list
  code_moved(h)        code files changed between h and HEAD, outside the fresh tree (DS.ROOT): must be empty
REPO is a module variable so a test can point it at a throwaway repository.
"""
import json
import os
import subprocess

import dataset as DS

REPO = DS.B.parent.parent
LOCK_REL = "reports/stepT2_lock.json"
CODE_DIRS = ("primordial_blackhole_search/benchmark", "primordial_blackhole_search/pbh",
             "primordial_blackhole_search/scripts", "tools")
P, L_MAX = 16, 128


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)


def is_commit(h):
    return len(h) == 40 and all(c in "0123456789abcdef" for c in h) and git("cat-file", "-e", f"{h}^{{commit}}").returncode == 0


def lock_commit():
    """The commit that ADDED reports/stepT2_lock.json, on HEAD's history. In the test stub only (T2_SET=fresh_stub, which
    dataset.py refuses without T2_TEST=1) T2_STUB_LOCK, when set, names a commit instead, since the stub has no
    lock file; unset, the stub takes the real git path (the tests use that)."""
    if DS.SET == "fresh_stub" and os.environ.get("T2_STUB_LOCK"):
        h = os.environ["T2_STUB_LOCK"]
        assert is_commit(h), f"fresh_stub: T2_STUB_LOCK={h!r} is not a full commit hash"
        return h
    hs = git("log", "--diff-filter=A", "--format=%H", "HEAD", "--", LOCK_REL).stdout.split()
    assert len(hs) == 1, f"{LOCK_REL}: {len(hs)} adding commits on HEAD's history (need exactly 1): {hs}"
    return hs[0]


def check_content(h):
    """The lock file at h names p16, L128 and exactly the fresh manifest's 24 test GPS."""
    r = git("show", f"{h}:{LOCK_REL}")
    assert r.returncode == 0, f"{h} holds no {LOCK_REL}"
    lk = json.loads(r.stdout)
    assert lk.get("p") == P and lk.get("l_max") == L_MAX, f"lock file p/l_max {lk.get('p')}/{lk.get('l_max')} != {P}/{L_MAX}"
    segs = DS.segments()
    assert len(segs) == 24 and list(lk.get("gps", [])) == list(segs), "lock file GPS differ from the fresh manifest's 24"
    return lk


def code_moved(h):
    """Code files that differ between h and HEAD, or are uncommitted, outside the fresh tree. Step 6's registered
    commits (the fetched manifest, the K1 gate, the gates) live under DS.ROOT, so they are not code moves."""
    root = os.path.relpath(DS.ROOT, DS.B.parent.parent) + "/"   # the fresh root's path inside any checkout of this repo
    names = set(git("diff", "--name-only", h, "HEAD", "--", *CODE_DIRS).stdout.split())
    names |= set(git("diff", "--name-only", "HEAD", "--", *CODE_DIRS).stdout.split())
    return sorted(n for n in names if not n.startswith(root))
