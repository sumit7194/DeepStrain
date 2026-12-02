#!/usr/bin/env python3
"""T2 A6.13: detect a reboot between stage launches, and list the fresh-set outputs a power cut could have damaged.
[model: Claude Opus 5.5]   Operator tool: outside the frozen code dirs, imported by no stage, imports no stage module.

  python3 -I ops/t2_powerloss.py start <stage> <run name>   called by ops/t2_launch.sh before every fresh-set launch
  python3 -I ops/t2_powerloss.py list [--dry]               after a reboot: the damaged-candidate list (read-only on outputs)
  python3 -I ops/t2_powerloss.py sites                      every write and existence test in the step-6 modules is classified
  (--root DIR --state DIR: another tree, for the tests)

start: exit 0 and record this boot (kern.bootsessionuuid + kern.boottime), or exit 8 = REFUSED. Refused when the last
  record is of another boot session, or its boottime differs by more than 120 s, unless list_<old>_<new>.json exists for
  exactly that pair and every file it lists is gone or rewritten since (or is in rulings_<old>_<new>.json, the Bridge's
  kept files). Also refused when a stage has a .started file but no record (launched around this wrapper).
list: window = 15 min before the last log line of the last recorded launch, and everything after it. Every file under
  the fresh root with mtime in the window is LISTED unless it is
    flushed   written through dataset.atomic_write (full sync, rename, full sync of the directory), or
    hashed    its recorded sha256 is recomputed here and matches (the record itself being a flushed file), or
    temp      a *.tmp, *.tmp.npz or *.tmp.npy leftover, read by nothing.
  A file no rule names is listed as UNKNOWN. Each line: mtime, size, the module that rebuilds it, and the skip guards that
  must go with it. Nothing is removed here: removal is the Bridge's to authorise (A6.4).
"""
import argparse
import ast
import datetime
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
BM = R / "primordial_blackhole_search" / "benchmark"
WINDOW_S, BOOT_TOL_S = 900, 120
FL, LI = "flushed", "LISTED"
# (path under the fresh root, status, writer or hash record, rebuilt by / stage, skip guards removed with it). First match.
# A path pattern is matched whole and component by component: `*` never crosses a "/", `#` is digits, `@` is H1 or L1,
# (a|b) alternatives. A name no row matches is UNKNOWN, also inside a folder whose other files are exempt.
KIND = "(bg|twin|fg|null|wrong|dec_sg|dec_train|dec_drift|allen_off|allen_on|allen_fail)"
STAGE = "(init|fetch|inject|y1bg|stage1bg|s2bg|k1|fg|gates|verdict)"
MK = "state/t2_fresh markers (atomic_write)"
RULES = [
    ("state/powerloss/(boot.jsonl|list_*.json|rulings_*.json)", FL, "this tool, and the Bridge's ruling files", "", ()),
    ("state/PAUSE", FL, "the operator's fetch flag; not an output", "", ()),
    ("manifest.json", FL, "fetch.atomic_json", "", ()),
    ("data/@_#.npy", "manifest", "manifest.json sha256 (also re-hashed before use by t2_fresh.verify_data at inject)",
     "fetch.py fetch (stage fetch)", ("manifest.json: the unit's sha256 entry", "state/t2_fresh/fetch")),
    ("data/*.hdf5", LI, "curl partial download: fetch checks size growth, not content, before hdf5 asserts",
     "fetch.py fetch (stage fetch)", ()),
    ("injections.csv", FL, "injections.table; seed.json holds its sha256, checked at every stage start", "", ()),
    ("state/seed.json", FL, "injections.table", "", ()),
    ("state/fetch_state.json", FL, "fetch.atomic_json", "", ()),
    ("state/y1/noise_#.npz", LI, "y1_bank.atomic_npz (:88)", "y1_bank.py noise (stage y1bg)",
     ("state/t2_fresh/steps/y1bg/y1_bank.py__noise.json", "state/t2_fresh/y1bg")),
    ("state/y1/ckpt_noise_#.npz", LI, "y1_bank.atomic_npz (:88)", "y1_bank.py noise (stage y1bg)", ()),
    ("state/y1/win_#_p#.npz", LI, "y1_bank.atomic_npz (:88)", "y1_fgdrive.py (stage fg)", ()),
    ("state/y1/fg_#.json", LI, "y1_bank.fg (:379)", "y1_fgdrive.py (stage fg)",
     ("state/t2_fresh/steps/fg/y1_fgdrive.py.json", "state/t2_fresh/fg")),
    ("results/y1_bins/noise_#.npz", LI, "t2_fresh.publish_y1 (copy)", "re-publish (stage y1bg)", ("state/t2_fresh/y1bg",)),
    ("results/y1_bins/fg_#.json", LI, "t2_fresh.publish_y1 (copy)", "re-publish (stage fg, re-launched)", ("state/t2_fresh/fg",)),
    ("submissions/y1/bg_phase.json", FL, "y1_bank.submit_bg", "", ()),
    ("submissions/y1/bg_k#.csv", "bg_phase", "submissions/y1/bg_phase.json sha256", "y1_bank.py submit_bg (stage y1bg)",
     ("submissions/y1/bg_phase.json", "state/t2_fresh/steps/y1bg/y1_bank.py__submit_bg.json", "state/t2_fresh/y1bg")),
    ("submissions/y1/fg_r#.csv", LI, "y1_bank.write_sub (:422)", "y1_bank.py submit (stage fg)",
     ("state/t2_fresh/steps/fg/y1_bank.py__submit.json",)),
    ("state/realbg/gates_@_#.json", FL, "realbg_cascade.atomic_json", "", ()),
    ("state/realbg/(caught|caught_bg).json", FL, "realbg_cascade.atomic_json", "", ()),
    ("state/coh2c/ww_@_#.npy", "series", "results/coh2t/series_sha256.json", "coh2t_drive.py prepseries (stage s2bg, or fg's rebuild)",
     ("state/coh2c/rows_<same tag>.json", "state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json")),
    ("state/coh2c/wsnip_@_#.npy", "series", "results/coh2t/series_sha256.json", "coh2t_drive.py prepseries",
     ("state/coh2c/rows_<same tag>.json", "state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json")),
    ("state/coh2c/rows_@_#.json", "series", "results/coh2t/series_sha256.json", "coh2t_drive.py prepseries",
     ("state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json",)),
    ("results/coh2t/series_sha256.json", FL, "coh2t_drive.atomic_json", "", ()),
    ("state/coh2t/kern/kern_@_#.npz", LI, "coh2t_drive.kernel (:616)", "coh2t_drive.py prepseries",
     ("state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json",)),
    ("state/coh2t/v/v_@_#.npz", LI, "coh2t_drive.vone (:1461)", "coh2t_drive.py vseries (stage s2bg)",
     ("state/t2_fresh/steps/s2bg/coh2t_drive.py__vseries.json",)),
    ("state/coh2t/grids/L#_tid#.npz", LI, "coh2t_drive.grid (:473)", "any box loop that needs the grid", ()),
    ("state/coh2t/chunk/(refs_L#_tid#|twin_@_#|sig_@_#_(fg|wrong)|dec_@_#).npy", LI,
     "coh2t_drive.chunk (:516 refs, :529 twin, :543 sig/dec)", "the box loop of the box", ()),
    ("state/coh2t/k1/pyc_@_#_r#.npy", LI, "coh2t_drive.k1gen (:727)", "coh2t_k1mt.py loop <r> (stage k1)", ()),
    ("state/coh2t/k2/k2_selection.json", FL, "coh2t_drive.k2select (atomic_json), from t2_verdict gates", "", ()),
    ("state/coh2t/(plan|plan_bg).json", FL, "coh2t_drive.atomic_json", "", ()),
    ("state/coh2t/k1mt/plan_r#.json", FL, "coh2t_k1mt.make_plan (atomic_write)", "", ()),
    ("state/coh2t/full/done_@_*.json", "with_data", "coh2t_full.prep: flushed, but the ww / wsnip / v it vouches for are not",
     "coh2t_full.py run (stage fg)", ("results/coh2t/t2/full/<key>.npz",)),
    ("state/coh2t/full/chunk_keys.json", FL, "coh2t_drive.atomic_json; rewritten every pass", "", ()),
    ("state/coh2t/full/(ww_@_*.npy|wsnip_@_*.npy|v_@_*.npz)", LI, "coh2t_full.prep (:122 ww, :123 wsnip, :125 v)",
     "coh2t_full.py run (stage fg)",
     ("state/coh2t/full/done_<det>_<key>.json", "results/coh2t/t2/full/<key>.npz",
      "state/t2_fresh/steps/fg/coh2t_full.py__run__*.json")),
    ("results/coh2t/t2/full/(reduced|f2_full_eval).json", FL, "coh2t_drive.atomic_json", "", ()),
    ("results/coh2t/t2/full/(fg|wrong|dec_sg|dec_train|dec_drift|sweep_a#.#)_#.npz", LI, "coh2t_full._run (:196)",
     "coh2t_full.py run (stage fg)", ("state/t2_fresh/steps/fg/coh2t_full.py__run__*.json",)),
    (f"results/coh2t/L128/box_#_{KIND}.npz", FL, "coh2t_drive.write_box", "", ()),
    ("results/coh2t/t2/k1mt/box_#_k1mc_r#.npz", FL, "coh2t_drive.write_box", "", ()),
    ("results/coh2t/(L128_c12|t2/k1mt_c12)/C12_STOP", LI, "coh2t_drive.c12_float64 (:1991): a sticky stop, NEVER removed",
     "nothing: report to the Bridge", ()),
    (f"results/coh2t/(L128_c12|t2/k1mt_c12)/box_#_({KIND}|k1mc|full_*)_(f32|f64_breach).npz", FL, "coh2t_drive.write_box", "", ()),
    ("results/coh2t/L128/decoy_calibration.json", FL, "coh2t_drive.atomic_json", "", ()),
    (f"results/coh2t/reduced/L128_{KIND}.npz", LI, "coh2t_reduce.reduce (:142, no temp file)",
     "coh2t_reduce.py reduce 128 (stages s2bg, fg)", ("state/t2_fresh/steps/<stage>/coh2t_reduce.py__reduce__128.json",)),
    ("results/coh2t/N1.json", LI, "coh2t_drive.n1 (:1094, no temp file)", "coh2t_drive.py n1 (stage fg)",
     ("state/t2_fresh/steps/fg/coh2t_drive.py__n1.json",)),
    ("results/coh2t/t2/(c11true_sizing|c11true_plant|c11true_valid|k1mt_sizing|k1mt_gate|t2_gates|t2_verdict).json", FL,
     "coh2t_c11true, coh2t_k1mt size / gate, t2_verdict (atomic_write)", "", ()),
    ("state/oracle/#.json", FL, "oracle_snr (atomic_write)", "", ()),
    ("results/oracle_snr.csv", FL, "oracle_snr (atomic_write)", "", ()),
    (f"state/t2_fresh/({STAGE}|{STAGE}.started|n1_preflight.json)", FL, MK, "", ()),
    ("state/t2_fresh/steps/init/fetch.py__fresh_init.json", FL, MK, "", ()),
    ("state/t2_fresh/steps/fetch/fetch.py__fetch.json", FL, MK, "", ()),
    ("state/t2_fresh/steps/inject/injections.py__table__--lock__*.json", FL, MK, "", ()),
    ("state/t2_fresh/steps/y1bg/y1_bank.py__(noise|submit_bg).json", FL, MK, "", ()),
    ("state/t2_fresh/steps/stage1bg/(realbg_cascade.py__gates__@__#|realbg_cascade.py__caught_bg).json", FL, MK, "", ()),
    ("state/t2_fresh/steps/s2bg/coh2t_(drive.py__(plan_bg|n1_preflight|prepseries|hashseries|vseries)|reduce.py__reduce__128|"
     "c11true.py__(sizing|plant|valid)).json", FL, MK, "", ()),
    ("state/t2_fresh/steps/k1/coh2t_(drive.py__dropseries|k1mt.py__(size|loop__#|gate)).json", FL, MK, "", ()),
    ("state/t2_fresh/steps/fg/(oracle_snr.py|y1_fgdrive.py|y1_bank.py__submit|realbg_cascade.py__caught|"
     "coh2t_drive.py__(plan_fg|prepseries|calib__128|n1|dropseries)|coh2t_reduce.py__reduce__128|"
     "coh2t_full.py__(run__fg,wrong|run__dec_sg,dec_train,dec_drift,sweep|reduce|evaluate)).json", FL, MK, "", ()),
    ("state/t2_fresh/steps/gates/t2_verdict.py__gates.json", FL, MK, "", ()),
    ("state/t2_fresh/steps/verdict/t2_verdict.py__verdict.json", FL, MK, "", ()),
]


def matches(rel, pattern):
    """Whole-path match; `*` stays inside one component, so a deeper or differently named file never matches."""
    rx = pattern.replace(".", r"\.").replace("*", "[^/]*").replace("#", "[0-9]+").replace("@", "(?:H1|L1)")
    return re.fullmatch(rx, rel) is not None


STEP6 = ("coh2t_drive coh2c_local coh2t coh2t_reduce coh2t_full coh2t_c11true coh2t_k1mt realbg_cascade realbg_drive y1_bank "
         "y1_fgdrive oracle_snr injections fetch coh2t_queue_L128 evaluate lowmem_psd t2_fresh t2_verdict coh2c_grid "
         "coh2c_verify dataset t2_lock").split()


def full_sync(fd):
    try:
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    except (AttributeError, OSError):
        os.fsync(fd)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def boot():
    s = lambda k: subprocess.run(["/usr/sbin/sysctl", "-n", k], capture_output=True, text=True, check=True).stdout.strip()
    return dict(uuid=s("kern.bootsessionuuid"), boottime=int(re.search(r"sec = (\d+)", s("kern.boottime")).group(1)))


def same(a, b):
    return a["uuid"] == b["uuid"] and abs(a["boottime"] - b["boottime"]) <= BOOT_TOL_S


def pair(old, new):
    k = lambda b: f"{b['uuid'][:8]}-{b['boottime']}"
    return f"{k(old)}_{k(new)}.json"


def records(pl):
    f = pl / "boot.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def refuse(msg):
    print(f"REFUSED (T2 A6.13): {msg}", flush=True)
    return 8


def start(a):
    pl, cur = a.root / "state" / "powerloss", boot()
    recs = records(pl)
    started = {f.name[:-len(".started")] for f in (a.root / "state" / "t2_fresh").glob("*.started")}
    around = sorted(started - {r["stage"] for r in recs})
    if around:
        return refuse(f"stage(s) {around} have a .started file but no boot record: launched around ops/t2_launch.sh")
    if recs and not same(recs[-1]["boot"], cur):
        old, name = recs[-1]["boot"], pair(recs[-1]["boot"], cur)
        lf = pl / f"list_{name}"
        if not lf.exists():
            return refuse(f"the machine rebooted since the last launch (recorded boot {old}, now {cur}); run "
                          f"`ops/t2_powerloss.py list`, send the list to the Bridge, then re-launch")
        rec = json.loads(lf.read_text())
        if rec["old"] != old or rec["new"] != cur:
            return refuse(f"{lf.name} names {rec['old']} -> {rec['new']}, not {old} -> {cur}")
        rf = pl / f"rulings_{name}"
        kept = set(json.loads(rf.read_text())["kept"]) if rf.exists() else set()
        left = [e["path"] for e in rec["listed"] if e["path"] not in kept and (a.root / e["path"]).exists()
                and (a.root / e["path"]).stat().st_mtime_ns == e["mtime_ns"]]
        if left:
            return refuse(f"{len(left)} listed file(s) still in place, neither removed nor kept by the Bridge: {left[:5]}")
    pl.mkdir(parents=True, exist_ok=True)
    with open(pl / "boot.jsonl", "a") as f:
        f.write(json.dumps(dict(stage=a.args[0], log=f"{a.args[1]}.log", at=time.strftime("%Y-%m-%d %H:%M:%S"), epoch=time.time(),
                                boot=cur)) + "\n")
        f.flush()
        full_sync(f.fileno())
    print(f"T2 A6.13 boot check ok: stage {a.args[0]}, boot {cur}", flush=True)
    return 0


def last_log_line(a, rec, cur):
    """Epoch of the last log line of the recorded launch, before this boot: the log's mtime, or, if something wrote to
    it after the reboot, its newest dated stamp from before; never earlier than the launch itself."""
    f = a.state / rec["log"]
    if not f.exists():
        return rec["epoch"], "no log: the launch record"
    if f.stat().st_mtime < cur["boottime"]:
        return f.stat().st_mtime, "log mtime"
    out = [rec["epoch"]]
    for m in re.finditer(r"(?m)(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", f.read_text(errors="replace")):
        t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        if t < cur["boottime"]:
            out.append(t)
    return max(out), "newest dated log stamp before this boot"


def hashes(root):
    g = lambda p, k=None: ((json.loads((root / p).read_text()) if k is None else json.loads((root / p).read_text())[k])
                           if (root / p).exists() else {})
    man = {f"{k}.npy": v["npy_sha256"] for k, v in g("manifest.json", "sha256").items()}
    return dict(manifest=man, bg_phase=g("submissions/y1/bg_phase.json", "sha256"), series=g("results/coh2t/series_sha256.json"))


def classify(root, f, h):
    """(status, rule) of one file; status LISTED, flushed, hashed or temp."""
    rel = str(f.relative_to(root))
    if re.search(r"\.tmp(\.npz|\.npy)?$", f.name):
        return "temp", ("*.tmp*", "temp", "a temp leftover, read by nothing", "", ())
    for rule in RULES:
        if matches(rel, rule[0]):
            if rule[1] in h:
                want = h[rule[1]].get(f.name)
                return ("hashed" if want and sha(f) == want else LI), rule
            return (LI if rule[1] == "with_data" else rule[1]), rule
    return LI, (rel, LI, "UNKNOWN writer: no rule names it", "unknown: ask", ())


def listing(root, t0):
    h, rows = hashes(root), []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        st = f.stat()
        if t0 is not None and st.st_mtime < t0:
            continue
        status, rule = classify(root, f, h)
        rows.append(dict(path=str(f.relative_to(root)), status=status, mtime_ns=st.st_mtime_ns, size=st.st_size, writer=rule[2],
                         rebuilt_by=rule[3], guards=list(rule[4])))
    return rows


def lister(a):
    pl, cur = a.root / "state" / "powerloss", boot()
    recs = records(pl)
    if not recs:
        print("no boot record under this root: nothing to list")
        return 1
    if same(recs[-1]["boot"], cur) and not a.dry:
        print("same boot as the last recorded launch: no list is needed (use --dry to see one)")
        return 1
    t, how = last_log_line(a, recs[-1], cur)
    rows = listing(a.root, t - WINDOW_S)
    listed = [r for r in rows if r["status"] == LI]
    iso = lambda x: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(x))
    print(f"last launch {recs[-1]['stage']} ({recs[-1]['log']}); last log line {iso(t)} ({how}); window from {iso(t - WINDOW_S)}")
    for r in listed:
        print(f"LISTED {iso(r['mtime_ns'] / 1e9)} {r['size']:>12} {r['path']} | rebuilt by {r['rebuilt_by']} | "
              f"with it: {', '.join(r['guards']) or 'nothing'}")
    counts = {s: sum(r["status"] == s for r in rows) for s in (LI, "flushed", "hashed", "temp")}
    print(f"in the window: {len(rows)} files: {counts}")
    if not a.dry:
        out = pl / f"list_{pair(recs[-1]['boot'], cur)}"
        if out.exists():
            print(f"{out.name} exists: write-once, not rewritten")
            return 1
        with open(out, "w") as f:
            json.dump(dict(old=recs[-1]["boot"], new=cur, stage=recs[-1]["stage"], last_log=iso(t), how=how, window_s=WINDOW_S,
                           counts=counts, listed=listed, made=iso(time.time())), f, indent=1)
            f.flush()
            full_sync(f.fileno())
        print(f"wrote {out}")
    return 0


# ---------------------------------------------------------------- completeness: every write / existence test is classified
W = {"save", "savez", "savez_compressed", "write_text", "write_bytes", "atomic_json", "atomic_npz", "atomic_write", "tofile",
     "memmap", "copyfile", "copy2", "move", "write_box", "savetxt", "open_memmap", "to_csv", "touch"}
EX = {"exists", "is_file", "glob", "isfile", "iterdir", "rglob"}


def sites():
    """{module:function: [kinds, n writes, n existence tests]} from the syntax trees of the step-6 modules."""
    out = {}
    for m in STEP6:
        def walk(n, fn, m=m):
            for c in ast.iter_child_nodes(n):
                f = c.name if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn is None else fn
                if isinstance(c, ast.Call):
                    nm = c.func.attr if isinstance(c.func, ast.Attribute) else c.func.id if isinstance(c.func, ast.Name) else ""
                    s = ast.unparse(c.func)
                    kind = "W" if nm in W or s in ("os.replace", "os.rename", "shutil.copy", "json.dump") or \
                        (nm == "open" and re.search(r"""['"][wax]b?\+?['"]""", ast.unparse(c))) else "E" if nm in EX else None
                    if kind:
                        out.setdefault(f"{m}:{f or '<module>'}", {"W": [], "E": []})[kind].append(c.lineno)
                walk(c, f)
        walk(ast.parse((BM / f"{m}.py").read_text()), None)
    return out


ENTRY = ("coh2t_drive:calib,dropseries,hashseries,n1,n1_preflight,plan_bg,plan_fg,prepseries,run,vseries,remaining "
         "coh2t_full:evaluate,reduce,run,prep,run_keys,_run coh2t_k1mt:gate,loop,size,run_part coh2t_reduce:reduce "
         "fetch:fetch,fresh_init injections:table oracle_snr:main realbg_cascade:caught,caught_bg,detect_gates "
         "t2_verdict:gates,verdict y1_bank:noise,submit,submit_bg,fgwin,fg coh2t_c11true:main t2_fresh:main")


def reachable():
    """Functions reachable from the commands t2_fresh runs, by name (an over-approximation: any reference counts, and any
    string constant that names a function of the same module, i.e. a child command)."""
    refs = {}
    for m in STEP6:
        tr, al = ast.parse((BM / f"{m}.py").read_text()), {}
        for n in ast.walk(tr):
            if isinstance(n, ast.Import):
                al.update({x.asname or x.name: x.name for x in n.names})
            elif isinstance(n, ast.ImportFrom):
                al.update({x.asname or x.name: f"{n.module}:{x.name}" for x in n.names})
        for n in tr.body:
            if isinstance(n, ast.FunctionDef):
                r = set()
                for x in ast.walk(n):
                    if isinstance(x, ast.Name):
                        r |= {f"{m}:{x.id}", al.get(x.id, "")}
                    elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in al:
                        r.add(f"{al[x.value.id]}:{x.attr}")
                    elif isinstance(x, ast.Constant) and isinstance(x.value, str):
                        r.add(f"{m}:{x.value}")
                refs[f"{m}:{n.name}"] = r
    todo, seen = [f"{e.split(':')[0]}:{f}" for e in ENTRY.split() for f in e.split(":")[1].split(",")], set()
    while todo:
        k = todo.pop()
        if k in refs and k not in seen:
            seen.add(k)
            todo += refs[k]
    return seen


def check_sites(a):
    table = json.loads((Path(__file__).resolve().parent / "t2_write_sites.json").read_text())["sites"]
    now = sites()
    new = {k: v for k, v in now.items() if k not in table or table[k]["W"] != v["W"] or table[k]["E"] != v["E"]}
    gone = [k for k in table if k not in now]
    untyped = [k for k, v in table.items() if not v.get("class")]
    print(f"{len(now)} functions with a write or an existence test in {len(STEP6)} step-6 modules "
          f"({sum(len(v['W']) for v in now.values())} writes, {sum(len(v['E']) for v in now.values())} existence tests); "
          f"unclassified or moved {sorted(new)}, gone {gone}, without a class {untyped}")
    seen = reachable()
    wrong = [k for k, v in table.items() if v["class"] == "not run by step 6" and k in seen]
    print(f"'not run by step 6' but reachable from a t2_fresh command: {wrong}")
    return 1 if new or gone or untyped or wrong else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "list", "sites"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", type=Path, default=BM / "fresh_o3b")
    ap.add_argument("--state", type=Path, default=BM / "state")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.exit(dict(start=start, list=lister, sites=check_sites)[a.cmd](a))
