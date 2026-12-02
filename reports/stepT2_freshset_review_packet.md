# T2 fresh-set code: review packet (for the Bridge; the reviewer gets the plan, the diff and the acceptance list only)

*DeepStrain [Claude Opus 5.5], 2026-12-01. A living document: the stub results and the review's findings are appended.*

## What is under review

- Plan: `reports/stepT2_freshset_plan.md` (9260c23, with the rulings in §7).
- Acceptance list: `reports/stepT2_freshset_acceptance.md`.
- Amendments A1–A5: `reports/stepT2_registration.md` on branch `t2-f2-both-paths`, pushed (A5 at d197f4c: pre-stated
  failure meanings, named a-priori risks, and the A5.3 tuning measurement; its result is appended as "A5.3 result").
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

9. **K2's selection aborted the gates stage (stub-reachable; fixed in 992bd40).**
   - `t2_verdict.gates` calls `coh2t_drive.k2select` for the K2 report. k2select asserted that some caught injection
     sits on a gated glitch; the stub's Gaussian noise has no gates, so the assert stopped the whole gates stage.
   - K2 is reported, never a gate, so a missing gated member must not stop the gates. It is now recorded
     (`note` in `k2_selection.json`; `n_gated` and `selection_note` in the K2 report).
   - **Checked:** on the tuning set, 106 of 218 valid caught injections are gated, and every one of the 24 segments has
     gates (1–7 per detector). On O3b the abort was very unlikely; the fix is about the design, not the odds.
     Tuning behaviour is unchanged (its selection file exists, so k2select returns before this code).
   - Before this, attempt 8 passed every stage through fg (39 min), at commit 9218621.

10. **Attempt 9 was refused by the launch guard at the inject stage (my process slip; no code fault).** I created
    `tools/t2_f1wrong_tuning.py` while the run was live. The guard refused the next stage on untracked code, as
    designed (the same species as finding 3, one step earlier: a new file rather than a commit). The tool was
    committed at 7cae9b2; the rule is now no new files in code directories, not only no commits, during a run.

11. **Attempt 10's gates stage was reported FAILED by my session driver, wrongly (driver fault; no code fault).**
    - At 7cae9b2 every stage through fg passed, and gates exited rc 0 with `all_gates_passed` false, as expected on
      stub inputs: main, F1_wrong_full, F2_full and K1 false; Allen_p16, C11_true, N1 and C12 true. K2 selected 8
      injections; finding 9's path ran and did not abort.
    - run.sh appends each stage log across attempts, and the driver searched the whole log for "Traceback". It found
      attempt 8's K2 assert and stopped before `verdict`. The driver (a scratchpad script, not repo code) now judges
      only the lines each stage adds in the current attempt.

12. **Attempt 11 reached the verdict STUB line, then crashed in the stub-only R exercise (stub-cap artifact; real
    code unchanged).**
    - At 7cae9b2 every stage through gates passed; the gates gave the same 4 false / 4 true as attempt 10. `verdict`
      printed the expected-refusal line ("STUB: the gates failed, as expected on capped stub inputs; …").
    - Then `coh2t_reduce.py:258`, `d_c / d_y` in `evaluate_config`'s bootstrap, raised `ZeroDivisionError`. The
      full-weight point estimate had computed; one resampled replicate drew no segment with a Y1 catch (d_y = 0).
      No t2_verdict.json was written. Stub tree deleted by the trap (free 38.35 → 42.15 GB).
    - Cause: the stub cap `y1_fg_realisations` 1 left Y1 with about 4.6 catches at 1/day (stage-1 caught 9 of 168,
      times the tuning ratio Y1@1/day / stage-1 = 111/218). With catches in about 5 segments, 2,000 replicates
      almost surely draw an all-zero one.
    - Real-set exposure, measured on the tuning set: Y1 catches 111 of 1,344 at thr_y 16.78. Per segment
      [2,2,4,3,7,5,6,3,4,7,3,6,6,5,4,6,9,3,3,6,3,7,4,3]: every segment has at least 2. The same `evaluate_config` ran
      its 2,000 tuning replicates without this error.
    - **The t2_verdict.json write has never executed, at any code version.** No attempt before 11 ran the verdict
      stage (its log starts at attempt 11), and `t2_verdict_refusal_test.py` stops on absent stub inputs before R.
      The write is the last thing a real passing run does after hours of compute, which is why the Bridge required
      attempt 12 rather than accepting attempt 11.
    - Fix, stub only (the Bridge's ruling (b)), at 36baec4: `y1_fg_realisations` 1 → 8, the registered K, so the cap
      now changes nothing. With q = (1−p)^(7K) per segment, s ~ Bin(24, 1−q) and
      P(crash) = Σ_s P(s)[1 − (1 − ((24−s)/24)^24)^2000], K = 8 gives 1.5e-6 at p = 0.0273 and 6.4e-4 at the low
      p = 0.0182. My first table, 2000(1−p)^(168K), was the whole-sample probability and about 10⁴ too optimistic.
      The Bridge caught it.

13. **Attempt 12 (36baec4, 2026-12-01 20:55 → 2026-12-02 00:10): every pre-declared item met.** The acceptance
    was stated in the commit message before launch:
    - every stage plus the gates, then the verdict STUB line;
    - the R exercise completes;
    - t2_verdict.json is written, and a fresh `python -I` reads it with json.load, walking every value. PASS only if
      the non-finite list is exactly [thr_cascade = −inf] (finding 8) and the 13 expected top-level keys are
      present;
    - the stub tree is cleaned by the trap.

    Result:
    - Stages clean → make → inject → y1bg → stage1bg → s2bg → k1 → fg → gates → verdict each passed
      LAUNCH_GUARD OK at HEAD 36baec4 and returned DONE. Peak process-group footprint was ≤ 358 MB per stage.
    - The gates exited rc 0 with `all_gates_passed` false and the same 4 false / 4 true as attempts 10 and 11. K2
      selected 9 injections (8 in attempt 10; the fg set changed with K).
    - `verdict` printed the STUB line, then ran the R exercise to completion (rc 0, 0.08 h).
    - t2_verdict.json was written. It was copied out before cleanup and read back by `python -I`. Non-finite values:
      [('thr_cascade', -inf)]; missing keys: none; extra keys: none. **READBACK PASS**, rc 0.
    - The trap deleted the stub tree. Free space was 42.27 GB before the run, 37.35 GB before the delete and
      41.15 GB after.
    - Not a check, recorded so nobody reads it as one: the R values (2.35, ci90 [1.42, 4.83]) mean nothing, since
      with thr_cascade = −inf every candidate passes. The `shortcut_ablation` R equals the full R exactly, by
      construction: the full and shortcut paths differ only in fg scores, and at a −inf threshold no score matters.
      **So the stub cannot distinguish the full path from the shortcut in R.** That comparison is exercised only by
      a real run.

14. **The fresh review (2026-12-02) and what followed it: A6, attempts 13 and 14, and two blind spots in the stub.**
    - **The review's blocker: the four L384 grids that N1 reuses were not in the grid manifest.** The plan said they
      were "not used" by the fresh run, and nothing checked that statement. Fixed in A6 (amendment 0ad1fdc, code
      aa2b046):
      - manifest v2 (2,927 L128 + 4 L384 = 2,931 entries);
      - a static check, `t2_grids check`, with a planted miss;
      - an N1 pre-flight right after `plan_bg`, the earliest point at which N1's input is known; it STOPs if a reused
        file is not in the manifest.
      The general rule taken from it: a "not used" claim needs a static check that can fail.
    - **The stub was blind to it, twice.**
      - The stub's capped 6-template bank never reaches the L384 grids, so no stub attempt could have caught the
        blocker.
      - The stub reuses L128 grids by NAME. With the capped bank, a name-matched grid can belong to a different
        chirp mass than the stub's template. The real run is safe from this: its bank is `bank_mcs(SPACING)`
        (3,235 templates) and all 2,931 grids' `mc_star` equal `mcs[tid]`, which the manifest check enforces by
        sha256. The stub's reuse is a stub-only artefact, recorded so nobody reads the stub's grid path as evidence
        for the real one.
    - **Attempt 13 (6d9676d, 2026-12-02 04:39) found a launch blocker in the fetch, which is why the 7e fetch dry
      run exists.**
      - All four test files passed: A6 36/36, band 13/13 with its plant caught, gates combo 16/16, verdict refusal 3/3.
      - F1 passed: the set's own PAUSE stopped the fetch cleanly, with no data.
      - F2 failed 16 s after launch: `fetch.py` `regression_fetch_running()` ran `ps -axo command`, and `/bin/ps` is
        setuid root. macOS refuses to exec a setuid binary inside ANY sandbox-exec profile, even `(allow default)`,
        so this was not our deny rules. Nothing was fetched or written, and the script stopped by design.
      - Attempts 10–12 never ran the fetch in fresh mode, so the real O3b fetch would have crashed on its first call.
    - **The fix (b256fff):**
      - `pgrep -f fetch_test_segments.py` as an argument list with no shell; rc 0/1, any other rc raises.
      - `tools/t2_fetch_sandbox_test.py` 4/4: (a) inside the real fresh profile, the check SEES a dummy started
        outside the sandbox (a blind check would return False silently, the dangerous direction); (b) False with
        none; (c) the old `ps` line still fails under the same profile.
    - **Setuid/setgid sweep, done because one setuid binary got through.**
      - The 17 setuid/setgid binaries in /bin, /sbin, /usr/bin and /usr/sbin are: `ps`, `at`, `atq`, `atrm`,
        `batch`, `crontab`, `login`, `newgrp`, `quota`, `su`, `sudo`, `top`, `write`, `postdrop`, `postqueue`,
        `traceroute`, `traceroute6`.
      - Of the 55 Python subprocess / os.system / Popen call sites in benchmark/, pbh/, scripts/ and tools/, three
        name one of them, and none runs in a sandboxed path:
        - `footprint.py` `_top_mb` (`top`) runs only in the module's own `__main__` check, by hand. The production
          reader uses `proc_pid_rusage` and works under the fresh profile.
        - `pycbc_leak_repro.py` (`ps`) is a standalone repro that nothing imports.
        - `t2_fetch_sandbox_test.py` case (c) is the deliberate one.
      - The shell scripts that call ps/top (`job_guard.sh`, `stop.sh`, `k1mt_full.sh`, the guard tests) all run
        outside the sandbox, and no T2 stage invokes a `.sh`.
    - **Two slips of mine, recorded.**
      - I committed a 0/5 disk-test record at 0ed0ec0: the test ran before its own script change was committed, and
        the launch guard refused, correctly. It was re-recorded 5/5 at 6d9676d.
      - `t2_disk_test.sh` left an empty `fresh_stub/state/` behind, which made the next stub tests refuse. It now
        removes it (0ed0ec0).
    - **Attempt 14 (b256fff), the same script as attempt 13 with only labels changed** (2026-12-02 05:24–06:50):
      - Tests and stages:
        - all four tests pass;
        - **F1 PASS**;
        - **F2 PASS**: two units fetched under the sandbox, sha256 matching the manifest, 20 min 50 s, the 45-min PAUSE not fired;
        - clean, make, inject, y1bg and stage1bg DONE. y1bg was guard-paused once for 10 min (swap +704 MB) and auto-resumed; its footprint peaked at 5.68 GB.
      - The s2bg resume control: interrupted at the n1 pre-flight with 1 bg box written, then resumed. The RESUME lines were as designed (stage, then skips for plan_bg, n1_preflight, prepseries, hashseries and vseries).
      - **RESUME COMPARE FAIL** on 4 of 512 files, with no one-sided files and no .tmp leftovers:
        - `state/t2_fresh/s2bg` is the stage-done marker, a wall-clock string (t2_fresh.py:176). It was not pre-declared; only `<stage>.started` was.
        - The three `coh2t_c11true.py__{sizing,plant,valid}` step markers record sha256 of `c11true_<mode>.json`, which carries `seconds`, `peak_footprint_mb` and `env` (coh2t_c11true.py:125-126). Those json files compared equal after the pre-declared key drops; only the raw-byte hashes in the markers differ.
        - All box npz and reduce outputs were identical.
      - My reading: a comparator gap, not a resume defect. Under the pre-declared rule it stands as a FAIL. It is confirmed by code reading only, because the trees were deleted on FAIL (my slip: the comparator printed names, not fields).
      - k1, fg, gates and verdict did not run.
      - Reported to the Bridge with a proposed comparator amendment and attempt 15. GO given with a committed comparator and a self-test.
    - **Comparator c8087ee** (tools/t2_resume_compare.py; self-test 12/12, all five of the Bridge's cases plus four of mine).
    - **Attempt 15 not run.**
      - The fresh Opus reviewer (diff fc14ef0..c8087ee) found that t2_stub.py:41-42 writes the literal "stub" into the init/fetch done markers. The new rule (a) requires a timestamp, so the compare would have false-FAILed with certainty. My self-test's synthetic tree had only an s2bg marker, so it missed this.
      - The waiter was stopped by PID while still on the load gate; nothing had been launched.
    - **The same review found two MAJORs, both verified at source:**
      - a PAUSE during the real fetch stage exits 0, gets a done marker, and wedges every re-launch;
      - the K1 plan write is not atomic.
    - It also found a fail-open on NaN in the C11 plant check, code_moved passing silently on a git error, and no per-step code check. Fixes, the comparator hardening and the A6.11 draft are proposed to the Bridge, awaiting a GO.

15. **Review round 1 fixed (2026-12-02): 1f600dd, 0715a30, 606c9a9, bc01abb, 3c4696a; records 4fc7750, 7a7dd5e;
    A6.11 approved (98b91a1 on the amendments branch).**
    - **The fixes:**
      - **M1:** a PAUSE leaves no fetch done marker; Y0 is write-once with a row-count check.
      - **M2:** the K1 plan is written atomically.
      - **m3:** the plant check fails closed on NaN.
      - **m5/m6:** code_moved raises on a git error and catches renames and untracked code, and runs before every child.
      - **Launch and inputs:** LAUNCH_HASH; the data re-hash before inject; K1 PASS required before fg (with the stub's STUB line); the reducer's tmp filter; the lock's venv_sha256.
      - **Q2:** the Y1 foreground NaN is refused.
      - **Q1:** the ablation test.
      - **The comparator:** hardened, and its self-test now runs only on a real stub tree.
    - **Process slips caught by the suites, not by review:** the ablation test and the sandbox test each left an empty `fresh_stub/state` behind (fixed in 0715a30 and 606c9a9). Re-recording `tools/*.out` while a6 ran tripped a6's own code_moved check, which is correct: a tracked change under tools/. So records are now written to the scratchpad first.
    - **§7 "no retry" after a correctness stop stays procedural** (the Bridge): a re-launch after an assert is not blocked in code. It is recorded in A6.11.

16. **The second fresh review (fc14ef0..7a7dd5e, 2026-12-02): no BLOCKER, one MAJOR reproduced.**
    - **MAJOR 1:** inside the fresh sandbox, `git diff` gives the right answer only because git's fsmonitor daemon vouches for files the sandbox denies. With `-c core.fsmonitor=false` under the real profile it listed **192 tracked tuning files as changed, rc 0**. A daemon restart mid-stage would have made the per-child recheck refuse spuriously, and the exposure predated round 1. Fixed by running with fsmonitor off and excluding exactly the sandbox's deny list, with a static test that no code lies under it and an in-profile test of both halves.
    - **Minors, all fixed:**
      - recheck after each child and before done;
      - the comparator requires the stage's own done marker on both sides;
      - the interruption evidence is tied to tree A, and a box-level resume is required for s2bg;
      - `f64_seconds` is dropped. It has two writers, both wall clock only: coh2t_drive.py:1986, and coh2t_c12_silent.py:177, whose dec_sg-only output never reaches an s2bg tree. The first A6.12 draft named only one; the Bridge's grep found the second, corrected in 650002b;
      - commit checks fail closed on a git error;
      - atomic_write with fsync, and named STOP lines for empty markers;
      - the publish_y1 tmp filter.
    - **The fixes:** dev commits 83d7620 (code) and 3759fac (comparator), reaching main after attempt 16. A6.12 draft is a27ace1 on the amendments branch.
    - **Known limit, recorded not changed:** `venv_sha256` hashes each installed distribution's name and version only. An in-place edit to a file inside site-packages would not be seen. The venv is outside the code dirs, so code_moved does not see it either.

17. **Attempt 16 (at 7a7dd5e, 2026-12-02 07:38–09:47): ended at k1 on MAJOR 1, live.**
    - **Passed:**
      - pre-run tests: a6 67/67, band 13/13 + plant, gates 16/16, verdict refusal 3/3, ablation 4/4;
      - F1; F2;
      - **F3a:** fetch STAGE PAUSEd with L1 dropped. The stage refused with "fetch incomplete: 1 of 2 units", and no done marker was written.
      - **F3b:** the re-launch logged RESUME stage fetch, re-fetched L1 under the sandbox, and wrote the step and stage markers;
      - clean, make, inject, y1bg, stage1bg;
      - the comparator self-test on clones of the real tree B: 24/24, 512 files;
      - **RESUME COMPARE PASS** (bc01abb): 512 files, 0 differ, 36 equal-not-identical.
    - **Box-level resume was NOT exercised.** The interrupt trigger fired on `box_0000_bg.npz` existing. But `coh2t_drive.todo_boxes` counts a box done only when every kind is on disk, and box 0's twin file was not yet written. So the resume logged "4 boxes to do" and redid all four. Under the round-2 comparator rule this run would be vacuous. Attempt 17's trigger now waits for the drive's own box-complete line "(1/N)".
    - **k1 REFUSED by A6.6:** 8 tracked tuning files were listed as changed (injections.csv, manifest.json, six results/coh2c files). Outside the sandbox, with fsmonitor off, `git diff 7a7dd5e` on them is empty. This is MAJOR 1's failure mode in a real run, and it hit 17 minutes after the same check passed in s2bgB. Its trigger is not identified. The fix 83d7620 is the live test in attempt 17.
    - fg, gates, verdict and readback did not run. The trees were deleted (compare PASS), 25.88 → 39.88 GB.

18. **The third fresh review (7a7dd5e..847ab41 + A6.12 + the attempt-17 harness, 2026-12-02): no BLOCKER, no MAJOR.**
    - **Fixed in 55d8587, with test-only follow-ups afa92f7 and 1d21513.** Each fix's test is shown to fail with that
      fix reverted (tools/t2_review3_reverts.out).
      - **n3** (more than a note, per the Bridge): a committed change after the lock to manifest.json,
        injections.csv or a tuning result was no longer refused. The tree-to-tree diff now uses the full code dirs.
      - **m-a**: the comparator refuses any stage but s2bg.
      - **m-b**: B's own log is required and must show B uninterrupted.
      - **m-c**: the in-profile test gains an allowlisted file and the repo's own config, plus a static
        NO_FSMONITOR check.
      - **m-d**: F_FULLFSYNC, and every marker-recorded or write-once output through atomic_write. Box writes
        included; per-box cost is measured in attempt 17.
      - **n2**: untracked code under the allowlist is listed.
      - **n5**: LC_ALL=C.
      - **n6**: a wrong-typed marker gives a named STOP.
      - **n7**: anchored regexes.
      - **n1/n2 wording**: in A6.12.
    - **Kept as notes, not changed:**
      - **n4**: t2_verdict.py has an unused `rel` and git lambda. Its git-error path is shared with
        tracked_unchanged, which m6' tests.
      - **n8**: code_moved rewrites `.git/index` (an opportunistic refresh), so it can briefly hold `index.lock`
        against sister sessions' git. Benign, but not strictly read-only.
      - **n9**: a kill between a box's last write_box and its refs unlink leaves refs on A only. That is a spurious
        FAIL, never a wrong PASS.
    - **The reviewer's MINOR 5 check:** exactly two writers of f64_seconds, both wall clock only. The second
      (coh2t_c12_silent) cannot reach a compared tree.
    - **The reviewer's verdict on the attempt-17 trigger:** sound. "(1/N)" plus the k<N, N≥2 check guarantees a
      box-level resume.
    - **My slips caught by the revert runs, not by review:** the m-d fallback case counted fsync calls from the case
      before it (fixed in afa92f7). With no fallback, the case aborted the suite instead of reporting a FAIL (fixed in
      1d21513).

19. **Attempt 17 (at 11206dd, 2026-12-02 11:12-16:24): every stage ran, and both A6.12 conditions are met.**
    - **Records:** tools/t2_attempt17_run.out (the run log), t2_attempt17_resume_compare.out, t2_resume_compare_test.out,
      t2_resume_compare_revert.out, t2_attempt17_m_d_cost.out.
    - **Pre-run tests:** a6 88/88, band 13/13 + plant, gates 16/16, verdict refusal 3/3, ablation 4/4, code_moved in
      the sandbox 7/7.
    - **F1, F2, F3a, F3b** passed. Then clean, make, inject, y1bg, stage1bg.
    - **The interrupt was at box level.** A was stopped at "(1/4)" in the bg,twin loop. On the resume: five RESUME skip
      lines, BOXLOOP 4 then 3. **B ran uninterrupted:** FIRST START 12:22:10 equals its `.started`, no RESUME line,
      first BOXLOOP 4 equals A's.
    - **Comparator self-test on clones of the real tree B: 38/38.** On the copy with m-a and m-b reverted: 33 pass and
      exactly (28), (29), (30), (31), (32) FAIL.
    - **RESUME COMPARE PASS:** 512 files, 0 differ, 36 equal-not-identical (timing, footprint and timestamp keys only).
    - **MAJOR 1 live check:** k1, where attempt 16 was refused, passed its preamble ("code and venv unchanged since")
      and ran to STAGE k1 DONE. So did fg, gates and verdict.
    - **fg** took 3.43 h, against 0.65-2.3 h in earlier attempts: the memory guard paused it four times on box-wide
      pressure. Its footprint peaked at 5.49 GB, above the 4 GB inform line (no action).
    - **Gates and verdict:** the expected refusal on capped stub inputs, then the R exercise and the write. Readback PASS
      (non-finite exactly [thr_cascade -inf]; 16 top-level keys, none missing or extra).
    - **m-d cost:** 60 writes of the 20 real box files (4 boxes x 5 kinds). Full-synced write: median 9.2 ms, max
      12.4 ms. Extra over a plain temp + rename: median 7.0 ms, p90 8.5 ms, max 10.4 ms, per FILE, so about 35 ms per box
      of five kinds. None over 1 s.
      - *Scope:* stub box files are small (median 6.3 kB; the tuning set's are median 21.6 kB, max 530 kB). Timed outside
        the sandbox, right after s2bg, not under the real run's load.
    - Trees deleted: 26.91 -> 37.72 GB free.

20. **Known weakness, not changed before the lock (the Bridge's ruling (a), 2026-12-02): not every resumable output is
    flushed to disk.** Review 3's m-d routed marker-recorded and write-once outputs through the full-synced write. Outputs
    skipped because the file exists, or because of a step marker that records no hash, still use a plain rename, and
    three writers use no temp file: `coh2c_local.prep`, `coh2t_reduce.reduce`, `coh2t_drive.n1`. My miss: I scoped m-d
    to the first kind and did not enumerate the second.
    - **Effect:** only a power cut or panic within seconds of a write. Short files fail loudly. A raw `.npy` of the right
      length with an unwritten tail would be silent; judged very unlikely on APFS, not measured.
    - **Why not fixed in code:** it would change the frozen code after attempt 17 and cost about a day for a fault that
      A6.13's procedure covers (machine-detected reboot, read-only list, recompute).
    - **Follow-up after the run, option (b):** route every writer in `ops/t2_write_sites.json` classed LISTED through
      `dataset.atomic_write`, each with a test.

## Desk pass: every assert and hard failure reachable from `t2_verdict.gates()` and `verdict()` (the Bridge, after attempt 8)

(a) = a real gate or integrity check; it keeps failing closed. (b) = it assumes a property of real data that the stub
lacks. Columns: where it is, what it checks, its class, what happens in the stub, and the action taken.

| Where | What | Class | Stub | Action |
|---|---|---|---|---|
| `gates`: `DS.FRESH`, write-once | right set; one attempt | a | holds | none |
| `context`: segments, caught.json, oracle_snr.csv, injections; `load_red` | inputs exist | a | exist after fg | none |
| `context`: **new** `len(segs) == 24` | `coh2t_reduce` hard-codes 24 (slide pairs, `% 24`, bootstrap `integers(0, 24, 24)`) | a | 24 (`t2_stub.SEGS`) | added; the registration fixes 24 O3b GPS |
| `y1_background`: `next(...)` | every Y1 bg trigger lies in a segment | a | holds | none |
| `context`: bg / fg / twin reduced | inputs exist | a | reduced in s2bg / fg | none |
| `with_full_fg`: no missing full-path fg | full path scored every fg candidate | a | holds | none |
| `cascade_threshold` | −inf when the background is too short for 1/day (finding 8) | b | −inf | no crash: −inf is a value. The gates then FAIL CLOSED (F1: every null exceeds −inf) |
| `gates_at` F1 `next(...)` | x* exists | a | always (sf(n, n) = 0) | none |
| `gates_at`: an absent kind is skipped; an empty F1 kind passes (0 ≤ x* = 0) | **fail-open** if a family were missing or empty | a (was open) | all present | **fixed:** `gates` requires F1_null, F1_wrong, F2_dec_sg/train/drift and P1, each F1/F2 with n > 0 |
| `gates_at` F2 / P1 on an empty set | `np.mean`/`np.median` of empty = nan, so `passed` is False | a | n/a | none (already closed) |
| `f1_wrong_full` | `next(...)` exists; rows have the keys | a | holds | **added** n > 0 |
| F2 `thr_cascade ==` | input identity (finding 8) | a | −inf == −inf | none |
| `f2_full_eval.json` families | `coh2t_full.evaluate` skips an empty family; `all([])` is True, so **fail-open** | a (was open) | all three present | **fixed:** exactly the three decoy families, each n > 0 |
| `k1mt_gate.json` `gate_p16`, `c11true_valid.json`, `N1.json` | inputs exist; `.get("passed")` reads as False when missing | a | written by k1 / s2bg / fg | none |
| `RD.allen`: std with ddof = 1 | n = 1 gives nan, so `passed` is False | a | n = 6 | none |
| `allen16` length 4 | Allen off and must-fail families, both detectors, p16 | a | reduced in s2bg | none |
| `k2select`: gated member | needs a gate in the data | b, reported | no gates | **fixed** (finding 9): recorded |
| `k2select`: `np.quantile` of the fg chirp masses | fg non-empty | a | 12 | none (the fg asserts come first) |
| `k2_fresh`: median of an empty list | nan with a warning, not a crash | b, reported | n/a | none |
| `verdict`: `DS.FRESH`, write-once, gates committed and unchanged | integrity | a | commit checks bypassed by the existing `T2_STUB_NOCOMMIT` (stub only) | none |
| `verdict`: `all_gates_passed` | **the §7 gate** | a | **fails** (−inf threshold, so F1 fails) | real run: unchanged, `T2 NOT PASSED`, no R. **Stub only** (the same `fresh_stub` + `T2_STUB_NOCOMMIT` flag as the commit bypass): the expected refusal is printed, then R is computed only to exercise the path, marked `stub_exercise_not_a_verdict` |
| `evaluate_config`: `d_c / d_y` | Python `ZeroDivisionError` if Y1 finds nothing (R undefined), at the point estimate OR in any of the 2,000 bootstrap replicates | a | **reached** in attempt 11, in a replicate, at the old stub cap (finding 12) | none in real code: stopping is right when R is undefined. Named risk below |

Two fail-open paths were found and closed, both "a missing or empty family passes vacuously". Neither could happen
on the planned runbook, since each stage creates every family. A partial or interrupted output, though, would have
passed silently instead of stopping.

### Branches of the verdict gate, and what has exercised each

- **Gates FAILED, real mode:** the run refuses ("not committed", or "T2 NOT PASSED" once the gates are committed).
  `tools/t2_verdict_refusal_test.py` 3/3 (`.out`):
  - without the stub flag, it refuses on "t2_gates.json is not committed" and writes no verdict;
  - with the flag, it prints the expected-refusal line and gets past the §7 gate;
  - with a verdict file present, it refuses on write-once.
  The literal "T2 NOT PASSED" line needs a committed t2_gates.json, which a test must not create. It is the same
  `if` branch, taken when the flag is absent. The test was not planted.
- **Gates FAILED, stub mode:** the gates half by attempts 10 and 11 (findings 11, 12). The `verdict` half reached
  the STUB line in attempt 11, then crashed in the R exercise (finding 12). Attempt 12 at 36baec4 ran the R exercise
  and the json write to completion, and the readback passed (finding 13).
- **Gates PASSED: NOT exercised by this `gates()`. Open item for the reviewer.** `t2_verdict.gates` asserts
  `DS.FRESH`, so it has never run on the tuning set. The closest real-input pass is the shortcut `gates_at`, inside
  `coh2t_reduce.evaluate_config`, on the tuning set at L128 p16 (`results/coh2t/evaluate.json`, recorded at 789b4ab):
  `gates_passed` True, and all 8 entries True (F1_null, F1_wrong, F2_dec_sg, F2_dec_train, F2_dec_drift, P1,
  K1_clause1, K1_depth).
  - **Never combined to True:** the T2-only parts, namely the full-path fg in P1, F1_wrong_full, F2_full,
    Allen p16, C11_true, N1, C12 and the stage K1 gate. Each has been computed on real or stub inputs. Their
    all-True combination, and therefore `verdict()`'s R-on-passed-gates path, first runs on O3b. That R path is
    `evaluate_config`, which is regression-tested on the tuning set.

### Can each T2-only gate PASS? Per-gate evidence (the Bridge's item, 2026-12-01)

Tuning-set numbers are at L128, p16. The cascade threshold there is 62.36.

| Gate | Evidence that it CAN pass | Strength |
|---|---|---|
| K1 stage gate | tuning `t2/k1mt_gate.json` (6dc50a5): gate_p16 passed (clause 1 ratio 1.050, depth 1.127) | direct, same code |
| C11_true | tuning `t2/c11true_valid.json` (23a39d6): passed (H1_true and L1_true within 3 SE; n = 200) | direct, same code |
| N1 | tuning `N1.json` (292b631): passed | direct, same code |
| C12 | tuning L128 run: no `L128_c12/C12_STOP` written; the pilots' one float32 closure flag was cleared by float64 arbitration | direct, same code |
| Allen p16 (off + must-fail, both detectors) | `RD.allen(128)` on the tuning reduced files: all 4 pass (off H1 33.3 vs bound 35.6, L1 34.1 vs 36.7; must-fail H1 148 and L1 141 above nominal). The `allen_on` family that failed on tuning (C11(a) H1 p16) is not in T2's Allen gate; C11_true replaced it | direct, same code |
| P1 on the full path | Indirect. Tuning shortcut P1 passed: median ρ̂/ρ_opt 0.951 (q < 0.5) and 0.938 (q ≥ 0.5) against a 0.90 bar; 98.1 % of loud pass the twin threshold against 90 %. K2diag (6470eeb): full and shortcut ρ̂ agree within 3.1 % on 15 injections at p16; the shortcut reads high. Worst case 0.938 × 0.969 = 0.909 ≥ 0.90 | **indirect, thin margin** |
| F1_wrong_full (F1(b), conservative self-gate rule) | **Direct (A5.3, descriptive):** the full path on the same 218 tuning wrong-template injections, registered code at 7cae9b2: 1 pass (a self-gate), 0 above threshold, x* = 2, `passed` True (`results/coh2t/t2/f1wrong_tuning/f1wrong_tuning.json`) | **NAMED RISK, thin margin; see below** |
| F2_full | Indirect only; no full-path F2 score has been read on any data (blind by design, A1.2). Shortcut maxima on tuning, as a fraction of threshold: dec_sg 0.84, dec_train 0.87, dec_drift 0.93. By mechanism the full path gates (i) and (ii) away, and v acts on (iii) | **named risk (unmeasured by design)** |

**Named risk for the reviewer: F1_wrong has almost no margin, on BOTH paths.** On the tuning shortcut, the three
highest wrong-template scores are 61.64, 60.57 and 58.82: 0.988, 0.971 and 0.943 of the 62.36 threshold. F1 fails at
the third crossing (x* = 2).
- If the full path read wrong-template scores ~6 % higher (score ∝ ρ̂², so ~3 % in ρ̂, the K2 size), all three would
  cross. K2's 3 % was measured on true templates, where the shortcut reads HIGH, i.e. in the safe direction. The
  wrong-template direction is unmeasured.
- The conservative rule also turns any self-gate into a pass. No self-gate has been seen on fg or wrong (0 of 21 rows
  across the pilot and the stub). The mechanism also argues against one: a minutes-long chirp spreads its SNR over
  ~10⁶ samples, so it is far below a loud-glitch gate per sample. That argument is not measured.
- This is NOT structural (the gate can pass, and passed on the shortcut on tuning). It is the gate most likely to
  decide "T2 NOT PASSED" on O3b by chance. O3b's threshold and wrong-template population differ, so the tuning margin
  does not transfer one-to-one.
- **A5.3 measured the full path (after the above was written):** top three 60.18, 59.88 and 58.82 (0.965, 0.960,
  0.943 of threshold); median full/shortcut 0.995, so the full path reads slightly LOWER on wrong templates; 1
  self-gate in 218 rows (injection 75448, L1), which is the single pass. Passes 1 ≤ x* = 2, so by A5.3's pre-stated
  rule the fresh stage proceeds. The margin stays thin: two more passes of either kind would fail the gate. The
  "0 of 21 self-gates" above is now 1 of 239 rows.

**Named risk: a bootstrap replicate with d_y = 0 crashes `evaluate_config` with no output (the Bridge, after
attempt 11).** `R = d_c / d_y` raises `ZeroDivisionError` when Y1 finds nothing in the segments a replicate draws.
This is fail closed: no verdict file, no wrong number. On a real-size set the odds are negligible but not proven zero:
tuning Y1 catches 111 of 1,344, at least 2 in every segment, and its 2,000 replicates ran clean (finding 12). The
model behind that ignores the per-replicate movement of thr_y. **The registered code is not changed.** If it happens
on O3b, the run stops before the verdict, and what to do is a decision for Sumit via the Bridge, not a code fix.

**Named risk for any outside reader: the verdict json uses bare `Infinity` / `NaN` tokens.** `verdict()` writes
with `json.dumps(…, default=float)`, which emits `Infinity`, `-Infinity` and `NaN` for non-finite floats. Python's
`json.load` reads them; strict JSON parsers (RFC 8259) reject them. From the code, on a real PASSING run:
- `R_fresh`, `ci90`, `shortcut_ablation.R`, `shortcut_ablation.ci90`: finite, or no file at all. A zero d_y raises
  before the write (risk above), and `distance()` divides by Σw = 24 > 0.
- `d_cascade`, `d_y1`: finite (cube roots of finite weighted sums).
- `thr_cascade`: cannot be −inf on a passing run. At −inf every F1 null exceeds the threshold, so F1 fails (an
  empty family stops instead), and the §7 gate refuses before R. It is −inf in the stub by construction (finding 8).
- `thr_y1`: −inf only if Y1's background held fewer than k = 27 triggers for 1/day (24 slides × 24 segments ×
  4,096 s). No gate checks this. Tuning has 1,658,960, so on O3b it is effectively impossible. If it ever happened,
  it would be more than a serialization problem: every injection with a finite Y1 statistic would count as found,
  inflating d_y1 and deflating R.
- `band`, `gates_commit`, `model`, `env`: strings.
⇒ On a real passing run, non-finite values are reachable in principle only in `thr_y1`. No code change; a reader
should parse the file with a lenient parser (Python `json`) or check this field.

**AND-logic and presence, both ways: `tools/t2_gates_combo_test.py`, 13/13** (`.out`). The test runs in its own
stub tree, on hand-built inputs where every family passes:
- all inputs → `all_gates_passed` True;
- each of 9 single flips (F1_null via main, F1_wrong_full self-gates, F2_full, K1, C11_true, N1, the C12 stop file,
  Allen must-fail) → False, with exactly that entry False;
- an absent shortcut F2 family, an empty F1 family, or an absent full-path F2 family → gates() stops and writes
  nothing;
- restored → True again.
Two things are patched in-process, both outside the logic under test: `k2_fresh` (reported only) and
`y1_background` (gates() never reads it).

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
