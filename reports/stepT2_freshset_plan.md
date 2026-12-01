# T2 fresh-set code: plan for the Bridge's read (before any code)

*DeepStrain [Claude Opus 5.5], 2026-12-01. A plan, not a registration change. It implements registration §1 (the fresh
segments and the seed rule), §4 (all new code frozen by hash at step 4) and §6 step 6 (the fresh-stage order). Nothing
in it changes a bar, a statistic or a gate.*

## 0. The problem

The step-4 commit must name by hash every piece of code that step 6 runs, and nothing new may be written after step 6
begins. Today, no stage-2 code can target a fresh segment set. Every module builds its paths from `B` (the
`benchmark/` directory) and reads `B / "manifest.json"`, `B / "data"`, `B / "state"`, `B / "results"`,
`B / "submissions"` and `B / "injections.csv"`, which all belong to the O3a tuning set.

## 1. Design: one switch, one root, one gatekeeper

- **New module `benchmark/dataset.py`, the only place a data path is built.**
  - `T2_SET` is unset or `tuning`: `ROOT = B`. Nothing changes for the tuning set, and every committed path is
    reproduced exactly.
  - `T2_SET=fresh_o3b`: `ROOT = B / "fresh_o3b"`. It holds its own `manifest.json`, `data/`, `state/`, `results/`,
    `submissions/` and `injections.csv`.
  - The module exports `MANIFEST`, `DATA`, `STATE`, `RESULTS`, `SUB`, `INJ`, `segments()` and `SET`. It refuses any
    other value of `T2_SET`.
- **Every module below switches to `dataset.*` for data paths.** Code still comes from `B`; only data moves.
- **Set-independent artifacts** are the ones that depend on the engine or the template bank, not on the noise. They
  are read from the tuning tree through an explicit allowlist in `dataset.py`, each entry with its reason:
  - `results/coh2c/E1_phase_model.json`: the engine's phase-sign convention, a property of the code.
  - `state/coh2t/grids/L128_tid*.npz`: template grids per (tid, L_max), built from the template bank alone.
    **Decision for the Bridge (§6):** reuse them, verified by rebuilding a seeded sample of 20 and requiring
    byte-identity, or rebuild all 2,931 in the fresh tree (cost to be measured, likely hours).
  - Nothing else is allowed. An audit at the end of the dry run (§4) lists every tuning-tree path actually opened in
    fresh mode and fails if one is not on the allowlist.

## 2. Entry points that need the switch (step 6 order)

| Step 6 | Entry point | Tuning-set paths it reads or writes today |
|---|---|---|
| fetch + manifest | `fetch.py` (via `fresh_select_o3b.py`'s list) | `manifest.json`, `data/`, `state/fetch_state.json` |
| SHA-256 manifest | new `fresh_manifest.py` (hash the 48 files; committed before Y0/Y1/S2) | — |
| injections | `injections.py table` (seed from the lock hash, §3) | `manifest.json`, `injections.csv` |
| Y0 | `oracle_snr.py` | `manifest.json`, `data/`, `results/oracle_snr.csv` |
| Y1-bg, Y1-fg | `y1_bank.py`, `y1_fgdrive.py` | `manifest.json`, `data/`, `state/y1`, `submissions/y1` |
| stage-1 candidates, gates | `realbg_drive.py`, `realbg_cascade.py` | `manifest.json`, `data/`, `state/realbg` (caught.json, gates) |
| S2 plan, series, kernels, run | `coh2t_drive.py` (+ `coh2c_local.py`: load_ww, STATE, `_table`), `coh2t.py`, `coh2t_queue_L128.py` | `manifest.json`, `data/`, `state/coh2t`, `state/coh2c`, `results/coh2t`, `submissions/y1`, `state/realbg` |
| fresh K1 | `coh2t_k1mt.py` (twin candidate times from the fresh plan) | via `coh2t_drive` |
| full path (fg, F1 full, F2 full, sweep) | `coh2t_full.py` | via `coh2t_drive`, `data/` |
| C11 true lag, Allen, N1 | `coh2t_c11true.py`, `coh2t_reduce.allen`, `coh2t_drive.n1` | via the above |
| reduce, gates, R_fresh | `coh2t_reduce.py` | `manifest.json`, `submissions/y1`, `state/realbg`, `results/`, `injections.csv` |

- `pbh/config.py`'s `DATA_DIR` is used only by `fetch.py`'s O3a path, which the fresh stage does not touch.
- The edit is mechanical and touches about 15 files. Every replacement is a literal path; the static check (§4a)
  proves none is missed.

## 3. The fresh injection seed, derived from the step-4 hash

- **Registered rule (§1):** `seed = int(h[:8], 16)`, where `h` is the commit hash of the step that locks p.
- **Mechanism:** the step-4 commit adds `reports/stepT2_lock.json`, containing p = 16, L_max = 128, the code hashes of
  §4 and the 24 GPS.
- `injections.py table --lock <h>` refuses unless:
  - `h` is a full 40-hex commit,
  - it is an ancestor of HEAD,
  - `reports/stepT2_lock.json` exists **at `h`**, and
  - `T2_SET=fresh_o3b`.
- It then writes `fresh_o3b/injections.csv` with that seed. The generator and distribution are unchanged; only the
  seed and the manifest differ. The seed and `h` are written into the table's header and into
  `fresh_o3b/state/seed.json`.
- `D.SEED` (twin draws, decoy choice) stays 202611261, as registered (C-G: unchanged). The fresh data are new, so
  reuse does not couple the sets.

## 4. Proof: static check, must-fail plant, stub dry runs

- **(a) Static (must pass).** `tools/t2_paths_test.py` greps the code dirs for any `B / "data"`, `"state"`,
  `"results"`, `"submissions"`, `"manifest.json"` or `"injections.csv"` path outside `dataset.py`, and fails on
  any hit.
  - Planted: a file containing such a path is added in a throwaway copy, and the test must fail on it.
- **(b) Runtime gatekeeper (must refuse).** In fresh mode, `dataset.py` installs `sys.addaudithook` on `open`
  (np.load, pathlib and json reads all go through it). Any open of a path under the tuning tree that is not on the
  allowlist raises immediately: "fresh run touched tuning path …".
  - Children inherit it, because every entry point imports `dataset` first.
  - **Must-fail plant:** a stub script in fresh mode opens `benchmark/manifest.json`, then `data/H1_<tuning gps>.npy`,
    then `state/realbg/caught.json`, then `results/coh2t/evaluate.json`. **Each must refuse** (exit non-zero,
    nothing read).
  - The same plant in tuning mode must open them normally, which proves the hook keys on the set and doesn't simply
    always refuse.
- **(c) Stub dry runs (must pass).**
  - A synthetic fresh root `fresh_stub/` (`T2_SET=fresh_stub`, allowed only for the tests) holds 2 segments of
    seeded coloured Gaussian noise per detector, made from a fixed analytic PSD, plus a 2-segment manifest.
  - Each entry point in §2 runs on it in its smallest mode: 1 slide, 1–3 boxes, a handful of injections and decoys.
  - Pass means it finishes, writes only under `fresh_stub/`, and the audit lists no tuning-tree opens beyond the
    allowlist.
  - The stub's numbers are meaningless and are never read as results.
- **(d) Tuning regression (must pass).** With `T2_SET` unset, `coh2t_reduce.py evaluate 128` reproduces the
  committed `results/coh2t/evaluate.json` byte for byte. That proves the refactor changed no tuning-set behaviour
  (it is CPU only and reads stored outputs).
  - So does the V4 parity, re-run in a scratch output dir and compared with the committed `v4parity.json`.
- **(e)** `guards_test.sh` test 2 is reworked on a throwaway repo, as your item 3 asks. The whole guard suite must be
  green in the step-4 commit.

## 5. Estimate and review

| Piece | Code hours | Compute |
|---|---|---|
| `dataset.py` + mechanical switch of ~15 modules | 3–4 | — |
| audit hook, allowlist, static test, must-fail plant (§4a, 4b) | 1.5–2 | minutes |
| lock file + seed derivation + `fresh_manifest.py` | 1 | — |
| stub generator + stub dry runs of each entry point (§4c), debugging | 2–3 | ~1 h |
| tuning regression (§4d) + guards_test rework (§4e) | 1 | ~20 min |
| **Total** | **≈ 8.5–11 h** | **≈ 1.5 h** |

- **Review:** one outside reader, either Neon or an Opus subagent (never both, by the fleet rule), reads the diff
  and the test outputs. They are told to look for any data path not routed through `dataset.py`, any way the hook can
  be bypassed (`os.open`, mmap, subprocesses that skip the import), and any tuning-set behaviour change.
- Their findings are fixed or answered in writing. Then the step-4 commit:
  - merges A1 (branch `t2-f2-both-paths`, pushed at 9231fe8);
  - adds `stepT2_lock.json`;
  - names every T2 code file by hash;
  - carries the green suite (guards, static, must-fail, stub, regression).

## 6. Decisions for the Bridge

1. Grids: reuse them through the allowlist with a 20-sample rebuild check, or rebuild all in the fresh tree? I
   recommend reuse with the check. They are template-bank objects, and a rebuild costs hours without touching data.
2. The reviewer for §5: Neon or an Opus subagent?
3. Is a stub root, `fresh_stub/`, acceptable as a third allowed `T2_SET` value, used only by the tests and refused by
   every step-6 entry point unless `T2_TEST=1` is set?

## Open threads

- The hook covers Python-level opens. A C extension reading files directly (lal, for example) would bypass it.
  Mitigation: the static check plus the end-of-run audit of files actually opened. On macOS that audit is
  `fs_usage` filtered to the job's pid, which needs sudo. If sudo is unavailable, the audit falls back to the hook's
  own log, and that limit is stated in the step-4 record.

## 7. The Bridge's read (2026-12-01): approved, with these rulings

1. **Grids: REUSE** through the allowlist. A sha256 manifest of all 2,931 grid files is committed at step 4, and
   every grid is checked against it at load in fresh mode, plus the 20-sample byte-identical rebuild.
2. **Reviewer:** a fresh Opus subagent, launched by me, read-only. It gets only the plan, the diff and the
   acceptance list: the code, not my conclusions.
3. **Stub root: YES.** `T2_SET=fresh_stub` exists for the tests only. Every step-6 entry point refuses it unless
   `T2_TEST=1`, and that refusal is planted: a step-6 entry point run on fresh_stub without `T2_TEST` must refuse.
4. **Outer kernel-level layer (closes the C-level limit in Open threads):** every step-6 fresh run is launched under
   macOS `sandbox-exec` with a profile that does `(allow default)`, then denies `file-read*` and `file-write*` under
   the tuning manifest, data, state and results trees, then re-allows reads of the allowlist.
   - The Bridge checked that it works here without sudo.
   - **sandbox-exec is deprecated by Apple but functional on this macOS; stated here as a dependency.**
   - Planted: a C-level read of a tuning file under the profile (`numpy.fromfile`, and a subprocess `cat`) must
     fail.
   - The Python audit hook stays as the inner layer, for its clearer error messages.

**Allowlist additions found while inventorying (frozen design inputs, not noise):**
- `results/coh2/T1_mc_bias.json` (stage-1 chirp-mass bias p99, which sets the box half-width; a registered design
  constant from the tuning set);
- `results/coh2/T_cost.json` (cost bookkeeping);
- `results/coh2c/E1_phase_model.json`.

Per-segment products (`results/y1_bins/noise_<gps>.npz`, kernels, series, gates, caught.json) are fresh-tree only.
