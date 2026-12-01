# T2 fresh-set code: review packet (for the Bridge; the reviewer gets the plan, the diff and the acceptance list only)

*DeepStrain [Claude Opus 5.5], 2026-12-01. A living document: the stub results and the review's findings are appended.*

## What is under review

- Plan: `reports/stepT2_freshset_plan.md` (9260c23, with the rulings in §7).
- Acceptance list: `reports/stepT2_freshset_acceptance.md`.
- Amendments A1–A4: `reports/stepT2_registration.md` on branch `t2-f2-both-paths`, pushed.
- Code on main, from 604d076 onwards:
  - `dataset.py`, `t2_fresh.py`, `t2_verdict.py`, `coh2t_full.py`, `t2_grids.py`, `t2_stub.py`,
    `t2_transients.py`;
  - the routed step-6 modules;
  - tools: `t2_paths_test.py`, `t2_sandbox_test.sh`, `t2_disk_test.sh`, `t2_n1_test.py`;
  - `guards_test.sh`.

## Evidence

| Check | Result | Record |
|---|---|---|
| Static path check (19 step-6 modules) + plant | 0 violations; the plant is caught; the clean copy passes | `tools/t2_paths_test.py` |
| Sandbox outer layer, 8 plants | 8/8: C-level reads and writes of tuning paths fail; controls succeed | `tools/t2_sandbox_test.out` |
| Disk refusal, 5 plants | 5/5 (exit 8 without a numeric need or below need × 1.2; a small need starts) | `tools/t2_disk_test.out` |
| Guard suite (reworked test 2) | ALL GREEN | `benchmark/guards_test.out` |
| A4 count check, both ways | 6/6 | `tools/t2_n1_test.out` |
| Tuning regression: `evaluate 128` | identical to the committed evaluate.json except the env stamp (three times; the last at f88c0df) | `results/coh2t/t2/regress_tuning_evaluate.json` |
| Tuning plan.json / injections.csv regenerated | byte-identical, after each refactor and after A4 | session record |
| Grid reuse | 2,927-file sha256 manifest; 20-tid rebuild arrays- AND bytes-identical | `t2_grid_manifest.json`, `grid_rebuild.json` |
| V4 parity (tuning gate) | PASSED, worst relative 0.0 | `results/coh2t/t2/v4parity/v4parity.json` |
| Stub dry run | see below | `state/t2stubB_*.log` |

## Dry-run findings: faults the stub found that the tuning set could not show

1. **Stub shape (test lesson).** Shared noise series across segments tie the Y1 statistics exactly, and the plan's
   assert rightly refused. A stub must have a distinct series per (segment, detector).
2. **The n1 position/count assert (A4, real).** n1 is a position, and Y1's 5-decimal stats make a tie at it likely
   on any new data. The tuning set passed by one rounding step. It would have aborted 6(b) on O3b. Fixed
   assert-only, with two-way plants.
3. **Stale-hash cleanup (my process slip).** I committed during a stub run. The launch guard then refused the next
   stage, as designed, and also refused the driver's cleanup. The tree was deleted by hand. The cleanup now uses the
   current HEAD, and I make no commits during a run.
4. **Series rebuild after dropseries (real).** `load_ww` ran prep only when rows were missing, but dropseries keeps
   them. Step T had worked around this with a one-off script, and the T2 runbook inherited the gap; it would have
   aborted 6(d). Fixed in f88c0df: rebuild when the series is missing, sha256-checked. A dedicated test and its plant
   are added.

5. **N1 found no bg box with a q range (stub shape).**
   - My first Y1 cap took the bank's first 6 templates, all below the population's lowest chirp mass. Every box was
     then a C19 below-population box.
   - Fix (8f7513e): 6 templates evenly spaced over the bank. This needs a bank of ≥ 6 templates (step len // 6);
     the real bank has 3,235.
   - **Checked, not expected:** on the tuning set, 35,147 of 35,482 valid bg candidates (2,891 distinct boxes, all
     24 segments) have a q range. For N1 to lack one on O3b, every valid stage-1 candidate would have to sit in the
     lowest ~15 boxes of a 3,235-template bank.
   - **If it ever happened, N1 fails closed:** `coh2t_drive.n1` takes `min()` over that list, which raises
     `ValueError: min() iterable argument is empty`. It never passes or skips. The message is generic, not
     N1-specific.

6. **Grid metric's fiducial filter read from the set's own state (real, c31be48).**
   - `coh2c_grid.weights` read `wsnip_H1_1249001472.npy` via L.STATE. On O3b, every box without a reused tuning grid
     would have failed to build: the file is missing in the fresh tree, and the sandbox denies the tuning one.
   - Fix: an allowlisted, sha256-checked shared input (`dataset.grid_fiducial`). It is a frozen design input; its
     mtime (25 Nov) predates every tuning grid.
   - **Check:** tuning tids 204 and 1544, rebuilt through the new path, are byte-identical.
   - **Hardening (the Bridge's request; no behaviour change in normal runs):**
     - `dataset.py` refuses `python -O` / `PYTHONOPTIMIZE`. The step-6 gates are 145 asserts across 18 files.
     - The two sha gates (`grid_fiducial`, `check_grid`) raise explicitly.
     - The static check confirms every step-6 module and tool imports dataset (directly or via a carrier) before its
       own asserts. That found `lowmem_psd.py` and `t2_rebuild_test.py`; both are fixed, and the check is planted.
     - `tools/t2_O_test.out`: 5/5 (refused under -O, -OO and PYTHONOPTIMIZE; a normal import runs).
7. **Drift sweep found too few drift decoys (stub shape).** My candidate cap took the FIRST 12 bg candidates, which
   sit in the segment-start edge and are mostly invalid, so fewer than 4 valid bg candidates fed the decoys. The cap
   is now evenly spaced. Real data has 200 drift decoys against the sweep's 50.
   - Before this, attempt 6 passed every stage through the full-path fg/wrong run, including N1 on a newly built grid
     (the fix-6 path, live).

8. **The gates' threshold cross-check compared two −inf values with |a − b| (stub-reachable; fixed).**
   - `t2_verdict.gates` checks that the F2 full-path evaluator used the same cascade threshold as the gates. In the
     stub, the capped background is too short for 1/day, so both thresholds are −inf. |−inf − (−inf)| is nan, and
     the assert failed although the values were equal.
   - Now `==`, and since e2068a0 both sides call `coh2t_reduce.cascade_threshold`. Named honestly: it is an
     **input-identity check** (the full path saw the SAME background as the gates, plus an exact JSON round trip),
     **not an independent recomputation** of the arithmetic. The old and new expressions were shown bit-equal on the
     tuning set's saved bg at p4/p8/p16, and equal to evaluate.json's thr_cascade. On O3b the thresholds are
     finite, so this could only have bitten if the fresh background were too short, and then the gates would be
     meaningless anyway. Recorded so the check reads as intended.
   - Before this, attempt 7 PASSED the whole fg stage: the full-path decoys and drift sweep (12 min), reduce, the full
     reduce and the F2 full evaluate.
   - **The one remaining first-N cap,** `coh2t_drive.py` plan_fg `_fg_candidates(...)[:cap]`, was not spread out. It
     didn't matter: fg candidates are caught injections in id order, and injections are placed ≥ EDGE_S from segment
     edges by construction, so the first 12 are all valid. Attempt 7's fg stage ran on them.

## Limits of the stub, and what covers each at full size (the Bridge's item)

- **Count caps** (Y1 templates 6, candidates 12 per kind, Allen 6, decoys 4, K1 40 samples from R = 1, one
  injection realisation) cannot exercise full-size behaviour.
- **Memory:** covered by the recycled-engine re-measure (group peak 6.15 GB) and the tuning K1 run (≤ 3,977 MiB
  per realisation).
- **K1 slot exhaustion and index ranges:** `coh2t_k1mt.py size` applies erratum 3's rule to the fresh plan before
  any noise (A3.1). It is the same counting as `t2_checks/k1mt_exhaust.py` on the tuning set.
- **Run time:** the measured tuning costs (Y1-bg 28.3 h, S2 ≈ 29 h, K1 ≈ 24 h, full path 15.2 s per candidate).
- **Unchanged code at full size:** the tuning regression and the byte-identical plan and table.
- **New code paths with NO full-size cover before the real run:**
  - `plan_bg`/`plan_fg` at full candidate counts (exercised only capped; the append-only assert guards them);
  - the full-path decoys and drift sweep at full count (cost-piloted at 45 candidates);
  - `t2_verdict` on real-size inputs (its R path is the regression-tested evaluate_config).

## Disk

- Measured at tuning scale: fresh peak ≈ 8.5 GB in the fg stage (strain + series + outputs), ≈ 10 GB with margin.
- Tuning transients freed (Sumit's word): K1 FIR series regenerated bit-for-bit 48/48, then deleted; k2diag backed up
  to the Air (240/240 checksums on both sides), then deleted.
- Stub trees are deleted after every attempt, with free space logged.

## Notes for the Bridge

- **Inside 6(d), the order was changed for disk.** The shortcut fg/null/wrong runs come first, then calib, the
  shortcut decoys and N1, then dropseries, then the full path fg/wrong and the full decoys and sweep. A2's text lists
  the full-path fg before calib. No information flows differently: calib reads only the shortcut fg pass. Every
  gate is still computed before R.
- **Y1's T_REF on O3b** = fresh test[0] (A3.3).
