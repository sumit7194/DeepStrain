#!/usr/bin/env python3
"""Launch guard (the Bridge's fleet rule, 2026-11-30; adapted from conjecture_machine tools/launch_guard.py at 293c5b0).

A launch chained behind a commit (`git commit ... && ...; launch`) runs on uncommitted code when the commit fails.
This guard refuses instead: it exits 7 (and the wrapper runs nothing) unless, in the git tree containing RUNDIR,
  (1) HEAD is the launch hash named on the command line (>= 7 hex characters, a prefix of the full hash);
  (2) every argument of the command that names an existing file is tracked, with no staged or unstaged change;
  (3) the code directories (CODE_DIRS that exist, plus --dirs) have no changed, untracked or ignored code file
      (suffixes in CODE_SUFFIX); files under a state/ directory are scratch and are not checked.
One line (OK or REFUSED, with the reasons) is appended to --log and printed; exit 0 = allowed, 7 = refused.
    python3 -I tools/launch_guard.py --rundir D --head H [--dirs a,b] [--log F] -- <command ...>
"""
import argparse
import datetime
import os
import subprocess
import sys

CODE_DIRS = ["tools", "primordial_blackhole_search/benchmark", "primordial_blackhole_search/pbh",
             "primordial_blackhole_search/scripts"]
CODE_SUFFIX = (".py", ".sh")


def git(repo, *a):
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True)


def check(rundir, head, cmd, extra_dirs=()):
    """Return (repo, full_head, files, dirs, reasons); reasons empty = launch allowed."""
    why = []
    top = git(rundir, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return rundir, "", [], [], [f"{rundir} is not inside a git tree"]
    repo = top.stdout.strip()
    full = git(repo, "rev-parse", "HEAD").stdout.strip()
    want = head.strip().lower()
    if len(want) < 7 or any(c not in "0123456789abcdef" for c in want):
        why.append(f"the launch hash {head!r} is not >= 7 hex characters")
    elif not full.startswith(want):
        why.append(f"HEAD {full[:12] or '?'} is not the launch hash {want}")
    files = []
    for x in cmd:
        p = os.path.realpath(x if os.path.isabs(x) else os.path.join(rundir, x))
        if os.path.isfile(p) and p.startswith(os.path.realpath(repo) + os.sep):
            files.append(os.path.relpath(p, os.path.realpath(repo)))
    files = sorted(set(files))
    for f in files:
        if git(repo, "ls-files", "--error-unmatch", "--", f).returncode != 0:
            why.append(f"untracked: {f}")
    dirs = [d for d in [*CODE_DIRS, *extra_dirs] if d and os.path.isdir(os.path.join(repo, d))]
    for d in extra_dirs:
        if d and d not in dirs:
            why.append(f"--dirs entry not found: {d}")
    changed = git(repo, "diff", "--name-only", "HEAD", "--", *files, *dirs).stdout.split()
    changed = [c for c in changed if c in files or c.endswith(CODE_SUFFIX)]
    if changed:
        why.append(f"uncommitted changes: {changed}")
    if dirs:
        stray = []
        for flags in (["--others", "--exclude-standard"], ["--others", "--ignored", "--exclude-standard"]):
            stray += git(repo, "ls-files", *flags, "--", *dirs).stdout.split()
        stray = sorted({s for s in stray if s.endswith(CODE_SUFFIX) and "/state/" not in f"/{s}"})
        if stray:
            why.append(f"untracked or ignored code: {stray}")
    return repo, full, files, dirs, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--dirs", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    rundir = os.path.abspath(a.rundir)
    why = [] if cmd else ["no command given"]
    repo, full, files, dirs, w = check(rundir, a.head, cmd, [d for d in a.dirs.split(",") if d])
    why += w
    ok = not why
    line = (f"{datetime.datetime.now():%F %T} LAUNCH_GUARD {'OK' if ok else 'REFUSED'} repo {repo} HEAD {full[:12]} "
            f"launch-hash {a.head} rundir {rundir} files {files} dirs {dirs} cmd {' '.join(cmd)}"
            + ("" if ok else f" REASONS {why}"))
    print(line, flush=True)
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        with open(a.log, "a") as fh:
            fh.write(line + "\n")
    sys.exit(0 if ok else 7)


if __name__ == "__main__":
    main()
