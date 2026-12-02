"""T2 step-4 lock: which commit locks p, and whether the code has moved since (A6.3, A6.6). [model: Claude Opus 5.5]

The step-4 commit ADDS reports/stepT2_lock.json (plan §3): {"p": 16, "l_max": 128, "gps": [24 test GPS],
"venv_sha256": <python benchmark/t2_lock.py venv>, "code": {...}}.
  lock_commit()        the commit that added it (exactly one), from git history; the test stub names it in T2_STUB_LOCK
  check_content(h)     its p, l_max and 24 GPS equal the registered p16 / L128 and the fresh manifest's test list
  code_moved(h)        under the code dirs, outside the fresh tree (DS.ROOT): ANY tracked file changed between h and
                       HEAD (committed; the whole code dirs, the sandbox's deny list included); and, in the work tree,
                       outside the paths the fresh sandbox denies (dataset._TUN) plus the allowlist inside them
                       (dataset._OK, _OK_DIRS): any tracked file uncommitted, any untracked or ignored .py / .sh;
                       git runs with core.fsmonitor=false and LC_ALL=C; must be empty; a git error raises
  venv_moved(h)        the venv's package list differs from the lock's venv_sha256 (review note (e)): must be empty
REPO is a module variable so a test can point it at a throwaway repository.
"""
import hashlib
import json
import os
import subprocess
import sys

import dataset as DS

REPO = DS.B.parent.parent
LOCK_REL = "reports/stepT2_lock.json"
CODE_DIRS = ("primordial_blackhole_search/benchmark", "primordial_blackhole_search/pbh",
             "primordial_blackhole_search/scripts", "tools")
CODE_SUFFIX = (".py", ".sh")                                      # as tools/launch_guard.py
P, L_MAX = 16, 128


def git(*a):
    """LC_ALL=C: tracked_unchanged reads git's English 'did not match' (review 3 n5)."""
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})


def git_ok(*a):
    """git, and a failure raises (review m5: an erroring `git diff` gave empty output, read as 'nothing moved')."""
    r = git(*a)
    assert r.returncode == 0, f"git {' '.join(a)} failed (rc {r.returncode}): {r.stderr.strip()[:200]}"
    return r.stdout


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


NO_FSMONITOR = ("-c", "core.fsmonitor=false")   # review 2 MAJOR 1: never let a daemon vouch for files git cannot read


def _rel(paths):
    top = os.path.realpath(REPO)
    return sorted(os.path.relpath(p, top) for p in paths if p == top or p.startswith(top + os.sep))


def sandbox_excluded():
    """Repo-relative paths the fresh sandbox denies (dataset._TUN, the profile's own deny list: one source). A fresh run
    cannot read them; inside the sandbox git cannot either and would report every tracked file there as changed."""
    return _rel(DS._TUN)


def sandbox_allowed():
    """The allowlisted reads inside the denied paths (dataset._OK, _OK_DIRS): readable to a fresh run, so checked."""
    return _rel([*DS._OK, *DS._OK_DIRS])


def code_moved(h):
    """Under the code dirs, outside the fresh tree: any TRACKED file (any kind) that differs between h and HEAD,
    the sandbox's deny list included; and in the work tree, outside the deny list plus the allowlist inside it: any
    tracked file uncommitted, any untracked or ignored .py / .sh. Step 6's registered commits live under DS.ROOT,
    so they are not code moves."""
    root = os.path.relpath(DS.ROOT, DS.B.parent.parent) + "/"   # the fresh root's path inside any checkout of this repo
    spec = [*CODE_DIRS, *(f":(exclude){p}" for p in sandbox_excluded())]
    # tree to tree: no file is stat'ed, so the FULL code dirs, deny list included (review 3 n3: a committed change to
    # manifest.json, injections.csv or a tuning result after the lock must refuse)
    names = set(git_ok(*NO_FSMONITOR, "diff", "--no-renames", "--name-only", h, "HEAD", "--", *CODE_DIRS).splitlines())
    for paths in (spec, sandbox_allowed()):         # the work tree is stat'ed: outside the deny list, plus the allowlist
        if paths:
            names |= set(git_ok(*NO_FSMONITOR, "diff", "--no-renames", "--name-only", "HEAD", "--", *paths).splitlines())
            for flags in (("--others", "--exclude-standard"), ("--others", "--ignored", "--exclude-standard")):
                names |= {s for s in git_ok(*NO_FSMONITOR, "ls-files", *flags, "--", *paths).splitlines()
                          if s.endswith(CODE_SUFFIX)}
    return sorted(n for n in names if n and not n.startswith(root))


def tracked_unchanged(path):
    """True if `path` is tracked and unchanged against HEAD; a git error raises (review 2 MINOR 6: committed() read an
    erroring `git diff` as 'unchanged')."""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(REPO))
    r = git(*NO_FSMONITOR, "ls-files", "--error-unmatch", "--", rel)
    if r.returncode != 0:
        assert r.returncode == 1 and "did not match" in r.stderr, \
            f"git ls-files failed (rc {r.returncode}): {r.stderr.strip()[:200]}"
        return False
    return not git_ok(*NO_FSMONITOR, "diff", "--name-only", "HEAD", "--", rel).strip()


def venv_sha256():
    """sha256 of the interpreter version and the sorted name==version list of every installed distribution (the
    content of `pip freeze`, read in-process from the dist-info metadata, so it works inside the sandbox)."""
    from importlib import metadata
    pkgs = sorted({f"{(d.metadata['Name'] or '?').lower()}=={d.version}" for d in metadata.distributions()})
    return hashlib.sha256("\n".join([sys.version.split()[0], *pkgs, ""]).encode()).hexdigest()


def venv_expected(h):
    """The lock's venv_sha256. In the test stub with T2_STUB_LOCK set (no lock file), T2_STUB_VENV names it instead."""
    if DS.SET == "fresh_stub" and os.environ.get("T2_STUB_LOCK"):
        v = os.environ.get("T2_STUB_VENV", "")
        assert len(v) == 64, "fresh_stub: set T2_STUB_VENV (python benchmark/t2_lock.py venv)"
        return v
    r = git("show", f"{h}:{LOCK_REL}")
    assert r.returncode == 0, f"{h} holds no {LOCK_REL}"
    v = json.loads(r.stdout).get("venv_sha256")
    assert v, f"{LOCK_REL} at {h[:12]} records no venv_sha256"
    return v


def venv_moved(h):
    want, have = venv_expected(h), venv_sha256()
    return [] if have == want else [f"venv package list sha256 {have[:12]} != the lock's {want[:12]}"]


if __name__ == "__main__":
    assert sys.argv[1:] == ["venv"], "usage: python benchmark/t2_lock.py venv"
    print(venv_sha256())
