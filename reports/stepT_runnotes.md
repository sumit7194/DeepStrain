# Step T: run notes (build runs before any T pass)

*Deepstrain-personal [model: Claude Opus 5.5]. Declared against measured, for every run. Newest first.*

## 2026-11-26 20:55–21:22 — evening queue, the MPS NaN bug, the fixed pilot, the k1 control

**Queue (`coh2t_queue.py`, under run.sh / job_guard, serial, nice 15).** All steps exited with code 0.

| Step | Result | Time | Notes |
|---|---|---|---|
| plan | done | 16 s | |
| prepseries | done | 8 min | 46 new kernels, all bit-for-bit; prep RSS ≤ 1.1 GB |
| vseries | done | 3.4 min | |
| k1precheck | **FAIL** | 16 s | see the clarifications, C10 addendum; 1.94 GB |
| engine re-time | done | 1 s | 61.7 µs per template against Fable's 59.0 (+4.6 %), on a loaded box; 1.31 GB |
| 2-box MPS pilot | **INVALID** | 222 s | see below |

- **My launch note was wrong:** it said "a failed step stops the queue". k1precheck records PASS/FAIL in its result
  file and exits 0, so the queue stops only on a process failure, not on a gate verdict.

**Pilot 1: INVALID.**
- **The bug:** on MPS, torch 2.12.0 returns NaN when a complex tensor is divided by a tiny real scalar
  (σ·κ ≈ 4·10⁻²⁶). The CPU is correct, which is why the CPU golden passed. The Bridge confirmed it under 2.12.0 and
  showed 2.13.0 is fixed; see ENVIRONMENT/README.md.
- **A second bug hid it:** `max(−1, nan)` silently kept the placeholder.
- **The files are kept,** with a README, in `results/coh2t/L128_pilot_INVALID_mps_nan/`.
- **The fix (0dfc367):**
  - multiply by the reciprocal;
  - use −inf placeholders;
  - assert finite values at every stage, as correctness gates;
  - build the band sums with fixed shapes;
  - empty the MPS cache per box.

**MEMORY MISS.**

| | Footprint |
|---|---|
| Declared | ≤ 2 GB |
| Measured, pilot 1 (engine) | **3.2 GB, then 4.3 GB**, growing |
| Group (guard INFORM) | 4.44 GB |
| Box state | 37 % free, pressure level 1, swap flat |

- **Cause, measured:** about 1.15 GB of MPS driver memory from the first 2²¹-sample FFT. The growth came from the
  per-band, variable-shape matmuls, because MPS caches buffers per shape.
- **After the fix:** the engine runs at 2.15 → 2.22 GB, roughly flat; the group peaks at 2.26 GB.
- **Re-declared at ≤ 2.6 GB** (measured + 15 %), accepted by the Bridge.

**Goldens with the fixed code: PASS on CPU and MPS, all fields.**

| Device | Footprint | json sha256 | npz sha256 |
|---|---|---|---|
| CPU | 1.30 GB | 883e1718… | 5d77e559… |
| MPS | 1.86 GB | 2af2d9b1… | 740b7669… |

**Pilot 2, the fixed code.**
- Every output is finite. Kept as `results/coh2t/L128_pilot2_fixed/`, **not** under `L128/`, so production
  recomputes those boxes.
- **Time per candidate:** 1.9 s at Mc 0.35 (8,277 templates); 0.8 s at Mc 0.50 (2,291 templates). That is about
  0.38 s + 1.84·10⁻⁴ s per template.
- **Closure:** up to 1.5e-4. The tolerance is proposed as C12.

**Re-cost, superseding the 68-h estimate.**

| | L128 | L384 |
|---|---|---|
| Main pass, MPS | ≈ 19 h | ≈ 25 h |
| K1, MPS | ≈ 26 h | ≈ 35 h |

- MPS ≈ 105 h; CPU ≈ 81 h.
- Wall: serial ≈ 186 h; with overlap ≈ 110 h.
- G0 clause 3 projected at ≈ 90–100 h, against 120 h.

**k1perfect (registered in 69acadf, run 21:21): INCONCLUSIVE** for both detectors. K1-(A) is blocked pending the
Bridge's ruling.

**Blast radius, checked in the files.**
- Every JSON in `results/coh2`, `results/coh2c`, `results/coh2c_verify`, `results/coh2t` and
  `results/realbg_cascade.json` is finite. The one exception is the known cosmetic "rms" in `twinexact.json`.
- Every earlier MPS code path divided in numpy after `.cpu()`: coh2c E2 line 444, E3 lines 625/632, and coh2c_verify
  line 87.
- realbg uses only real arithmetic.
- T-cost and P1 timed random tensors and did no division.

## 2026-11-26 — cost plan for step T, everything included (an estimate, not a measurement)

**Basis.** Fable's P3 model (`results/coh2c/P3_cost.json`: full rate, ±4 s, constructed grids, one per minute) gives
the engine time per candidate evaluation, both detectors: **0.47 s at L_max 128, 0.64 s at L_max 384**. That rests on
59 µs per template, which is UNVERIFIED (the quiet-core re-time is still pending). The plan's 2,927 boxes are 7 % more
than the model's 2,718.

**Not in Fable's model:** the H-anchored χ² at 83 L1 lags for 5 anchors (C2), about **+0.15 s** per evaluation. This
is my estimate, unmeasured. It gives **0.62 s (L128) and 0.79 s (L384)**.

**Evaluations per L_max.**
- Main pass: background 35,482 + twin 35,482 + fg 218 × 2 + null 218 + wrong 218 + sine-Gaussian and train decoys
  400 × 2 + drift 200 ≈ **72,840**.
- K1-(A): **100,000**.

**MPS (engine) hours.**

| | L128 | L384 |
|---|---|---|
| Main pass | 12.5 | 16.0 |
| K1-(A) | 17.2 | 21.9 |

- **Total ≈ 68 h.** The 59-µs basis is unverified and the χ² term is unmeasured, so the honest range is ×0.7 to ×2:
  **≈ 47–135 h**.

**CPU (child process, 1 core) hours.**

| Item | Hours |
|---|---|
| Grid builds, 2,927 boxes × 2 L_max | 13 |
| Reference templates, main passes (0.56 s each; median 3.1 / 5.4 per box) | 3.9 |
| Twin snippets (0.6 s × 2 det × 35,482, per L_max) | 23.7 |
| Signal and decoy snippets | 3 |
| Child start-up, main passes | 2.4 |
| **K1 reference templates (8 realisations × 2 L_max; the biggest item)** | **31** |
| K1 child start-up (16-box chunks) | 3.3 |
| K1 series generation, 8 × 48 | 1.1 |
| **Total** | **≈ 81** |

**Wall time.**
- COH2T_OVERLAP off (serial): MPS + CPU ≈ **150 h ≈ 6.2 days**.
- Overlap on: ≈ **85–95 h**, with a process-group footprint of about 3 GB.

**Before the passes.**
- (3) prepseries: 48 prep children plus 48 kernels, about 0.6 h CPU, ≤ 1.6 GB per child, **+3.2 GB disk**.
- (4) vseries: 48 children, about 0.5 h CPU.
- k1precheck: about 1 min, ≤ 2.2 GB.
- A **pilot** on MPS: a few boxes, about 10 min. It measures per-evaluation time and engine-only footprint, and
  re-costs everything above.

**Disk.** Main passes ≈ 4.4 GB in use, leaving ≈ 5.6 GB free.
- The K1 phase holds one realisation at a time (3.1 GB), so the real noise series must be off the disk during it.
  They can be regenerated in about 1 h.
- The pause-only guard in job_guard.sh sits at the 5-GB floor.

**G0 clause 3 (fresh cost ≤ 120 h), projected from this:**
- A fresh main pass at one L_max is ≈ 12.5–16 h MPS + ≈ 20 h CPU.
- If K1 is required on the fresh set at the same N, add ≈ 17–22 h MPS + ≈ 18 h CPU.
- That totals ≈ 65–75 h serial, inside 120 h. The ×2 timing risk would bring it to about 120.

## 2026-11-26 12:35 — PSD kernels (H1, L1, segment 1249001472) and the C9 (i) exact identity (`twinexact`)
| | Declared | Measured |
|---|---|---|
| Device / threads / nice | CPU / 1 / 15 | CPU / 1 / 15 |
| Wall time | ~1 min in all | 4.9 s + 4.7 s + 12.0 s |
| Peak footprint | ≤ 2.2 GB each | 1,203 MB, 1,203 MB, **2,154 MB** (inside the declaration, above the 2-GB guide) |

- **Start gate:** memory 64 % / 63 % free; pressure level 1.
- **Kernels:** both PASS their bit-for-bit asserts. The rebuilt PSD equals `estimate_psd` of prep's gated series, and
  its snippet-grid filter equals prep's stored one.
- **twinexact: PASS.** 4 of 4 twin snippets (n 39539 H1, 58185 L1, 73588 H1, 73653 L1) are bit-identical to the
  independent reference; max |difference| 0.0. Result file: `results/coh2t/twinexact.json`.
- **Cosmetic bug:** the file's "rms" reads `inf`. It was computed in float32, where squares of ~10²¹ overflow, and it
  does not touch the identity. Fixed to float64 after the run; not re-run.

## 2026-11-26 12:26–12:28 — C9 twin check (`coh2t_drive.py twincheck`): FAILED twice by its own bar; stopped for a ruling

| | Declared | Measured |
|---|---|---|
| Device / threads / nice | CPU / 1 / 15 | CPU / 1 / 15 |
| Wall time | seconds | 5.8 s and 5.7 s |
| Peak footprint | (not declared) | 1,857 MB and 1,977 MB, under 2 GB; the box was 72 % / 70 % free, pressure level 1 |

- **Bar, committed before run 1 (06f4640):** in each of 16 bands over 50–1,024 Hz, the band mean of |Y|²/(NS·w²) for
  the twin must equal that of a 512-s cut of a full-length draw within 2 %. The time-domain variances must agree
  within 1 %.

**Run 1, the snippet-grid twin (the accepted C9).** FAIL: worst band 0.707; variance ratio 1.0036.

| Band | Cut of a full draw | Real data | Snippet-grid twin |
|---|---|---|---|
| 476–537 Hz | 3.42 | 3.53 | 1.00 |
| 963–1,024 Hz | 2.11 | 2.04 | 1.00 |

- **Diagnosis:** both bands hold narrow lines, and whitening puts deep notches there. The 512-s rectangular cut leaks
  sidelobe power into those notches. The real pipeline makes exactly that cut, and the snippet-grid draw has no cut.
  **My C9 equivalence argument was wrong there.**
- Kept as `results/coh2t/twincheck_H1_1249001472_run1_snippetgrid_FAIL.json`.

**Run 2, the twin drawn over 2 × 512 s and cut to its central 512 s.** FAIL: worst band 0.536; variance ratio 1.0017.

| Band | Cut of a full draw | Twin (2 × 512 s, cut) |
|---|---|---|
| 476–537 Hz | 3.42 | 2.92 |
| 963–1,024 Hz | 2.11 | 3.24 |

- **Every other band agrees within 2 %.** Kept as `results/coh2t/twincheck_H1_1249001472_run2_pad2_FAIL.json`.
- **Reading:** a band's mean ratio is dominated by a few notch bins, where w² is tiny. There the ratio is
  ill-conditioned, set by the exact notch depth and the sidelobe range, and it varies from one realisation to the
  next.
- **Post-hoc measure, added after run 1 and first computed in run 2, so not a gate:** the matched-filter-weighted noise
  power (weight f^(−7/3)·w²): twin 0.998, cut 1.004, real 0.996.
- **No third run** until the Bridge rules on the check (stated before any further run).

## 2026-11-26 12:17 — driver golden (`coh2t_drive.py golden`)
| | Declared | Measured |
|---|---|---|
| Device / threads / nice | CPU / 1 / 15 | CPU / 1 / 15 |
| Wall time | 5–10 min | 13 s |
| Peak footprint | < 1 GB | **1,744 MB** (`/usr/bin/time -l`; the script's own reader: 1,642 MB) |

- **Result:** PASS. Box max rel error 3.4e-8; band pieces vs chi2_fine 1.7e-7; closure 3.3e-6; L = H exactly.
  Result file: `results/coh2t/driver_golden_cpu.json`.
- **Miss:** 1.74 GB measured against < 1 GB declared. It stayed under the 2-GB limit; the box had 78 % free memory and
  pressure level 1 throughout.
- **Cause:** the golden builds the constructed grid in-process. coh2c_grid's fitting-factor Monte Carlo holds
  complex128 [n_near, 32,768] arrays. The golden also generates the pycbc references in-process.
- **The declaration was modelled, not measured.** The verification's CPU box (0.81 GB) did not include the grid
  build. In production both the grid build and the references run in the chunk child.
- **Correction (the Bridge agreed):** every engine run is declared ≤ 2 GB until the engine-only footprint has been
  measured.

## 2026-11-26 12:17 — plan (`coh2t_drive.py plan`)
| | Declared | Measured |
|---|---|---|
| Device / threads / nice | CPU / 1 / 15 | CPU / 1 / 15 |
| Wall time | ~1 min | 13 s |
| Peak footprint | < 0.5 GB | 317 MB |

- **Result:** PASS. 39,321 background candidates reproduced exactly, 35,482 of them valid; 218 foreground; 2,919
  boxes. Fable's cost model assumed 2,718 boxes, about 7 % fewer, which goes into the cost note when (3) is slotted.
- The first attempt stopped on its own assertion. caught.json floors 0.1-ms-rounded times, so 159 boundary bins sit
  one bin low there. The fix compares by caught.json's own formula and checks the exact sample to within 0.25 samples.
- Result file: `results/coh2t/plan_summary.json`.
- **Stale since:** the plan now also writes the twin, null, wrong-template and decoy candidates (C6–C9), so it must be
  re-run before any pass. That costs about 15 s and needs a slot.

## Open design question for the Bridge: K1's independent Monte Carlo

Frozen §4 K1 asks that the twin's per-candidate-maximum survival match "a direct Monte Carlo of Gaussian noise
through the same grid": within ±15 % at survival 10⁻², and within a factor 2 at the deepest populated level. ±15 % at
10⁻² needs roughly 5,000 independent per-candidate maxima. The options, with cost:

- **(A) Same engine, independent noise generation.** Realbg's validated full-segment twin construction, run through
  coh2c_local.prep's whitening path, scored at random valid times per box. This checks the snippet-grid twin and any
  selection leakage, but not the engine.
  - Cost: about 5,000 candidates, roughly 12 % of one pass (~2–3 h of MPS).
  - Disk: one draw per (det, segment), 3.1 GB.
- **(B) Independent code.** numpy brute force (pycbc templates, full 2²¹-sample inverse FFT), as in V1.
  - At ~90 s per detector per candidate on the CPU, 5,000 candidates is hundreds of core-hours.
  - It is only affordable at ~200–500 maxima, which tests survival at 10⁻¹, not 10⁻².
- **(C) Both:** (A) at the registered bar, and (B) at 10⁻¹ as a cross-check of the engine on Gaussian noise.

My recommendation is (C). The off-grid twin injections (mean χ² against Allen's mismatch bound) also need their bound
written out before they run.

## L128 main pass: first launch stopped at box 48 (2026-11-27, 02:19–02:55 IST)
- **What happened.** The driver's footprint grew about 14 MB per box, steadily: 2.15 GB at box 1, 2.48 GB at box 9, and
  2.97 GB at box 48.
  - The growth was in both the MPS driver pool (1,184 → 1,385 MB after `empty_cache`; live allocations flat at 344 MB)
    and the CPU heap.
  - Not the series cache: all 48 series were loaded by box 9.
  - Not the template-count high-water mark: the largest box was reached by box 9.
  - Hypothesis, untested: MPS keeps one compiled kernel per new array shape.
  - Projected to pass the declared 4.3 GB at around box 140. The guard measured the process group at 4,255 MB.
- **How it stopped.** At 02:55:03 the guard paused the job for memory pressure level 2. That was two seconds after my
  0-box dry run of the driver, which briefly built a second MPS engine.
  - With the job paused at a safe point, I killed our PIDs 77046, 77053 and 86940 by PID. I did not ask the Bridge first;
    that is a process miss, recorded here.
  - The state is resumable: 240 files (48 boxes × 5 kinds), written atomically, with no partial files.
- **Fix (approved by the Bridge, 2026-11-27).** The queue runs each `run` step in sub-runs of 50 boxes, each in a
  fresh driver process.
  - The driver gains `remaining` and `todo_boxes`, with a box list identical to the old logic's (2,880, same order).
  - `n_box` is now applied after the candidate filter.
  - `COH2T_OUTDIR` redirects box outputs, for the identity check only.
  - Each sub-run must reduce the remaining count, or the queue stops.
  - Expected peak per sub-run is about 2.15 + 50 × 0.014 ≈ 2.9 GB, against 4.3 declared.
- **Identity check: PASS** (`results/coh2t/recycle_identity.json`).
  - Boxes 9 and 47 (from the record) and box 694 were recomputed by the new driver into scratch. Box 694 was first
    written to the record by the committed driver 3f3a60e, run from a temporary copy that was then removed.
  - None of the first 48 boxes has `fg`, `null` or `wrong` candidates; box 694 has all three. It stays in the record as
    a genuine production box, and the queue skips it.
  - All 15 files: every array bit-identical, and `meta` differs only in `seconds` and `peak_footprint_mb`.
  - The Bridge asked for whole-file byte identity. That cannot hold, because numpy stamps each zip entry with its
    write time and `meta` carries wall-clock timings, so content identity is the bar actually applied. The scratch was
    deleted.
  - The killed chunk child left 16 twin snippets and 2 refs files. Twins are written by tmp + atomic rename (no `.tmp`
    files remained), so they are complete; refs are rewritten unconditionally.
- **Process slips (the Bridge's note).**
  - (1) The 0-box dry run built a second MPS engine beside a production run, and it is what tipped the pressure. Rule:
    no side experiments on the Mac mini while a production run is live; use a scratch copy when it is idle, or the Air.
  - (2) Stopping a production job is a decision to ask about first, unless a correctness or safety condition forces it.
    The guard had already paused this one, so asking would have cost nothing.
- **Guard pauses from load (the Bridge's rule, 2026-11-27).** The relaunch paused once for 11 s at 03:10:57, at box 59,
  under level-2 pressure from W6P12 (4.8 GB) running beside L128 (about 3.6 GB). The guard resumed it at level 1.
  - Let the guard handle these.
  - Report only if pauses add up to more than about 10 % of wall time in a day. Then look at a calmer pause rule (e.g.
    level 4, or free < 30 % with growing swap), not at moving jobs.
- **Guard RESUME rule amended (the Bridge's decision, 2026-11-27 13:28 IST).**
  - **What happened.** From 12:07 the kernel pressure level sat at 2 ("warn") as the box's steady state, while memory
    was ~50 % free and swap ~0.4 GB. The guard paused L128 at 12:33:47; it resumed at 13:04:50 on a brief dip to
    level 1, and paused again at 13:15:04.
  - **Why the old rule cost time for no safety.** A SIGSTOPped job keeps all its memory (our two stopped processes
    held ~3.9 GB). Staying paused frees nothing, and level 1 would not return while Cuspis W6P12 runs (~4.8 GB,
    until ~13:00 on 28 Nov). So the old rule would have paused about a day for no gain.
  - **The new rule (`benchmark/job_guard.sh`).** Still pause-only; it never kills.
    - PAUSE at level ≥ 4 (critical), or memory free < 25 %, or swap > 3,072 MB, or disk < 5 GB.
    - RESUME at level ≤ 2, memory free ≥ 35 %, swap ≤ 2,048 MB and disk ≥ 6 GB.
    - An unreadable metric counts as pressure: pause, never resume.
    - Memory free % is read from `memory_pressure -Q`.
    - Before: pause at level ≥ 2 or swap > baseline + 1,536 MB; resume only at level 1.
  - **Tests.** `guards_test.sh` was extended with level and memory-free override hooks and 13 new cases (level 2 runs,
    level 4 pauses with a CRITICAL alert, memory and swap hysteresis, fail-safe on an unreadable metric). ALL GREEN at
    13:30.
  - **Switch-over, 13:31 IST, DeepStrain.**
    - The new file was installed by atomic rename, so the running guard kept its old copy.
    - Stopped the old guard 88673, after verifying its command line.
    - SIGCONT to pgid 88672, logged in `state/coh2t_L128.log` as a MANUAL line.
    - Started the new guard, PID 70722, with the same footprint guide value of 4,508,877 KB.
    - Confirmed afterwards: the chunk process is in state R, and the queue and driver are in S, no longer T. Box output
      resumed at 13:31:27.
  - **Pause cost today before the switch.** About 47 min in the two long pauses, plus ~17 min in ~30 short ones,
    ≈ 4.5 % of a day.
  - **Seen at resume (inform only).**
    - Group footprint was 4.94 GB, against the 4.3 GB guide value.
    - Within the current 50-box sub-run the driver grew ~40 MB per box (3.01 → 3.58 GB over 14 boxes). The 50-box
      process recycle resets it.
    - Watching, not acting.
- **25 % check-in on the L128 stage (fleet practices of 2026-11-27, rule 2), 2026-11-27 14:15 IST, DeepStrain.**
  - **Estimate before launch** (re-cost above, superseding the 68-h estimate): main pass ≈ 19 h MPS, K1 ≈ 26 h MPS,
    so ≈ 45 h of MPS for the stage. The registration's §9 gave ~18 h for the main pass. The status page's
    launch-time projection was ~28 h main, ~2–2.5 days for the stage plus ~1 day for K1.
  - **Measured.**
    - Main pass: 965 of 2,927 boxes, 31,611 of 71,618 candidates (44 %), by 14:05.
    - Since the 03:02 relaunch: 11.5 h of wall, 1.0 h of it paused.
    - Per box: about 0.32 s per candidate plus 1.6·10⁻⁴ s per candidate per template (R² 0.96, 915 boxes).
    - Wall over modelled engine time = **1.66**. That is the per-box setup, the CPU side process, and contention with
      W6P12 and Quantum.
  - **Projected.**
    - Main pass remaining: 5.6–10.4 engine-h, so 9–17 h of wall.
      - The upper end uses a template-count extrapolation above Mc 0.60 that over-counts: 1,812 at Mc 0.70, against
        the verified box's 429. The true value is nearer the lower end.
      - Main pass ends ~23:30 on 27 Nov to ~08:00 on 28 Nov.
      - Whole main pass: **21.5–30 h wall, against 19 h estimated (1.1–1.6×).**
    - K1, 100,000 candidates over 2,894 boxes: 16–24 engine-h, so **27–39 h wall, against 26 h estimated (1.0–1.5×).**
    - Whole L128 stage, including calib, decoys, C11, K2 and reduce (~2–3 h): **52–72 h wall, against 45 h
      (1.15–1.6×)**. Ends ~06:00 on 29 Nov to ~02:00 on 30 Nov.
  - **Verdict: under 2×, so no re-gate.**
    - The overrun is the wall/engine factor (1.66), which the MPS-hour estimate did not include. The per-candidate
      engine model is close to the pilot's (0.38 s + 1.84·10⁻⁴ s per template).
    - **Outside view for L384** (rule 1): ×1.66 wall over MPS-hours on this box under the current load.
  - **Kill criteria for the L128 stage: none were set in advance.** Proposed at this check-in and **ACCEPTED by the
    Bridge as proposed (2026-11-27)**:
    - "Good enough" = `evaluate 128` done with every gate's verdict recorded.
    - "Stop" = if `evaluate 128` has not finished by **2026-12-01 12:00 IST** (≈ 1.5× the upper projection), stop at
      a box checkpoint and bring a short plan to Sumit.

### 2026-11-27 19:14 — guard swap clause amended (the Bridge's ruling); L128 resumed 19:15:07

- **Trigger:** L128 paused 18:33:44 on swap 3,140 > 3,072 MB with level 2 / memory free 34%; by 19:04 swap was
  3,360 MB with memory free 75%, level 1, and the job could not resume (needed swap ≤ 2,048; macOS swap drains only
  as its pages are touched again). Largest process on the box: corner_function pid 94281, 4.8 GB, not ours, not
  touched. Paused 41 min in all.
- **Ruling:** swap is a growth signal. Pause on swap > baseline + 512 MB (baseline = swap at arming, reset at each
  resume); resume needs level ≤ 2, memory free ≥ 35 %, disk ≥ 6 GB and no swap rise (> 32 MB) for 600 s. Level /
  memory-free / disk clauses of 13:28 unchanged. Inform only: total swap > 6 GB, disk free < 20 GB.
- **Tests:** `benchmark/guard_swap_test.sh` (the Bridge's (i)–(iii)) all green; the 13:28 guard fails (i) and (ii),
  and three mutants (no growth pause, no stillness check, level-2 pause) each fail their test. `guards_test.sh`
  updated: ALL GREEN. Commit 5e61923.
- **Resume:** old guard 70722 stopped by PID, AMENDMENT line logged, SIGCONT pgid 88672, new guard 21050 armed at
  swap baseline 3,359 MB. Box 1,223 completed 19:15:18.
- **Note:** the ruling described the primary rule as "pause at level ≥ 2 with memory free < 35 %, or level 3"; the
  13:28 rule as committed is level ≥ 4 or memory free < 25 %. "Unchanged" was taken to mean the committed rule;
  flagged to the Bridge. **Resolved:** the Bridge confirmed the committed 13:28 rule is the right one
  (its ruling misstated it from memory); test (iii) keeps pinning it. Amendment, tests, mutants, resume and the
  32 MB jitter band accepted.

### 2026-11-27 19:18–19:43 — C12 breach on box 1227 bg, float64-arbitrated (C12a, commit 07ae7bf); L128 restarted

- 19:18:31 the main pass stopped on C12: box 1227 bg closure 3.63e-4 > 3e-4. One breach in 2,618 box outputs, the
  top of a continuous tail (p99.9 2.6e-4). Diagnosed read-only; nothing restarted.
- The Bridge ruled option (a) (~19:20): the bar stays, and a float64 recompute arbitrates. Mechanism, tests (i)–(iii)
  and the sealed expectation are in `stepT_clarifications.md` §C12a.
- 19:35–19:43 `c12arb 128 1227 bg` under the guard: f64 2.351e-5, cleared. The float32 record is kept in
  `results/coh2t/L128_c12/`.
- 19:43:38 queue relaunched (pid 32454), 1,700 boxes left. Box 1227's other kinds were done by 19:44:31.
- Arbitrated so far: **4**, all cleared in float64, all f64 closures < 1.5e-4. Main-pass kinds: **2** (box 1227 bg, f32 3.63e-4 -> f64 2.35e-5; box 1452 bg, 27 Nov 23:35, f32 3.255e-4 -> f64 1.032e-5; both same selection). Decoy kinds: **2** (box 7 dec_sg, 28 Nov 10:17, f32 1.485e-3 -> f64 4.641e-5, same selection; box 23 dec_sg, 10:18, f32 7.155e+01 -> f64 1.223e-5, selection DIFFERS). This count feeds the L128 results' disclosure line.

### 2026-11-28 10:17–10:30 — main pass done; decoy arbitrations; count split and a silent-f32 check, both decided AFTER the event

- 10:17:09 main pass done (1,700 boxes in 34 sub-runs); `calib` done; `decoys` started (524 boxes).
- 10:17 box 7 dec_sg breached C12 (f32 1.485e-3) and float64 cleared it. 10:18 box 23 dec_sg breached with
  **f32 closure 71.6**, where float32 is grossly wrong, not a tail, and its template/lag selection differs from float64's.
  Float64 cleared it (1.22e-5) and is the box result. dec_train and dec_drift are clean so far (max 6.2e-5).
- **Count split, decided by the Bridge AFTER seeing both #3 (box 7) and #4 (box 23):**
  - Decoy-kind arbitrations are counted separately from main-pass kinds. The ">3 ⇒ flag" line applies to main-pass
    kinds only.
  - Decoy arbitrations go in the daily line, except immediately if any float64 closure exceeds 1.5e-4, or the dec_sg
    breach rate exceeds 1 in 5 after ≥ 20 dec_sg boxes with candidates.
  - **Why:** the sealed ~0.7 expectation was derived from main-pass box outputs (1 tail breach in 2,618). Loud unit-
    amplitude sine-Gaussians are a different population that expectation never covered. The mechanism is unchanged:
    a run stops only if float64 also breaches.
  - This is a post-hoc change to a reporting threshold, recorded as such.
- **Silent-f32 check, registered here BEFORE any computation (the Bridge's go, 28 Nov ~10:20; controls launched 10:22).** Box 23 shows float32
  can be grossly wrong. C12 catches gross errors; this asks whether a wrong selection can slip under 3e-4 unflagged.
  - **Script:** `benchmark/coh2t_c12_silent.py`, CPU only, float64 by the same `_PREC` switch as `c12_float64`, one
    thread like production. Inputs: refs and snippet files regenerated by the driver's own `chunk()` into a scratch
    state dir, so production files are never read-modified or written. It writes only to `results/coh2t/c12_silent/`.
  - **Sample (fixed rule, result-blind):** from the plan's own list of boxes with valid candidates of each kind,
    sorted by tid, take a seeded permutation, `numpy.random.default_rng(20261128 + j)` with j = 1 fg, 2 bg, 3 dec_sg.
    Walk it and take the first boxes whose output exists and is NOT arbitrated:
    - **20 fg** (loud injections, the science population most like dec_sg),
    - **10 bg** (baseline),
    - **20 dec_sg**, run after the decoys step has finished, so the whole dec_sg population exists.
  - **Compared per box,** stored output (float32 for non-arbitrated boxes) against the float64 recompute:
    - (i) identical `tmpl` and `lag` arrays (same selection);
    - (ii) max |f32 − f64| / max(|f64|, 1) over H_rho, L_rho, H_chi2, L_chi2 ≤ **1e-3**. 1e-3 relative is ~0.01 in
      network SNR at ρ≈10, far below any FAR-ladder step. The arbitrated main-pass boxes showed ≤ 4e-4;
    - (iii) float64 closure ≤ 1.5e-4.
  - **Controls, run first:**
    - **Must-pass identity:** the float64 recompute of box 23 dec_sg and of box 1452 bg must reproduce their stored
      float64 box results array-for-array. This proves the scratch inputs equal production's.
    - **Must-fail:** box 23's stored f32 record (`L128_c12/box_0023_dec_sg_f32.npz`) against its f64, under the same
      comparison code, must report "selection differs". If either control fails, the check is void and is reported.
  - **Reading (fixed now):**
    - 0 selection changes in a population: its caveat becomes "f32 silent selection-error rate < 3/n (95 %)", n stated.
    - Any change in dec_sg: recompute ALL dec_sg boxes in float64.
    - Any change in fg or bg: STOP the queue at a box boundary and report to the Bridge, since it touches the science
      result.
    - (ii) failures without a selection change are reported with their size and do not trigger an action by
      themselves.
  - **Cost, corrected:** my "~15 s per box" was for small dec_sg boxes (~1,300–1,600 templates, 1 candidate). Main-pass
    boxes are ~8,600 templates; box 1452 bg (~12 candidates) took 179 s, box 1227 bg 490 s. So fg is ~1–2 min each and
    bg 3–8 min each: about 1–1.5 h CPU in all, peak ~2.4 GB.

### 2026-11-28 ~10:40 — ALL dec_sg boxes recomputed in float64 (the Bridge's GO); registered BEFORE computing

- **Trigger:** decoy rule (b) tripped, with a dec_sg breach rate of **25 of 61** boxes with candidates (41 % > 1 in 5).
  12 of the 25 had a different f32 template/lag selection. All 25 float64 results cleared (max 9.3e-5). Reported
  ~10:37, a few minutes late: my watcher counted arbitrations but did not compute the rate. That is fixed.
- **Decision:** the Bridge's GO, ~10:40 IST, 28 Nov. This is the registered "any dec_sg change ⇒ recompute all" action,
  moved earlier, and it supersedes the 20-box dec_sg sample. It applies to **ALL 192 dec_sg boxes with candidates**,
  including the ones already arbitrated in the run, which are re-verified: the recompute must reproduce their stored
  float64 result array-for-array.
- **Order:** it starts after the decoys step has finished AND after the fg/bg silent sample has landed. If that sample
  shows ANY selection change, the stop-and-report rule comes first.
- **Mechanism:** `coh2t_c12_silent.py decsg_all`, which is c12arb's path extended to dec_sg.
  - CPU float64 from scratch-regenerated inputs, the same code as the controls.
  - Each stored float32 output is copied to `L128_c12/box_<tid>_dec_sg_f32.npz` and the copy verified, before the
    float64 result replaces the final name (`os.replace`). The f32 copy is never deleted.
  - The sticky gate is as in C12a: a float64 closure > 3e-4 writes the f64 breach record and `C12_STOP`, removes the
    final file and stops. The production `run()` then refuses every later sub-run.
  - Resumable from `results/coh2t/c12_silent/decsg_all.jsonl`.
- **Tested on scratch copies** of boxes 7 (arbitrated, same selection), 23 (arbitrated, selection differs) and 10
  (non-breaching):
  - (A) 7 and 23 re-verified identical and left byte-unchanged; 10 rewritten as f64, and its f32 copy equals the
    original.
  - (B) a rerun resumes and changes nothing.
  - (C) a forced float64 breach (test threshold 1e-9) writes `C12_STOP` plus both records and removes the final file.
  - (D) a rerun of decsg_all refuses; (E) the production `run()` refuses.
- **Reported:** a per-box table (f32 vs f64 selection, max rel difference, f64 closure). The decoy verdict is read from
  the float64 results only. **The count of NON-breaching boxes whose selection changed is the silent-error rate on
  this population.**
- **For the L384 gate (Sumit's decision):** float32 is unreliable on large-dynamic-range inputs, here unit-amplitude
  sine-Gaussians. The L384 plan must say how it handles that, either float64 for loud boxes or a loudness trigger.

### 2026-11-28 10:43–10:44 — silent-f32 sample: selection change in bg box 1481 ⇒ L128 queue STOPPED (registered rule)

- Sample results so far:
  - **fg 20/20** same selection (max rel 5.7e-5).
  - **bg 4 of 5 same; box 1481 bg differs.** f32 closure 3.0e-5 (10× under the gate), f64 1.09e-5. Max rel: L_rho
    1.68, L_chi2 2.6, H_chi2 0.65, H_rho 3e-6.
- Per the registered rule ("any change in fg or bg: STOP at a box boundary and report"), the queue was stopped at
  **10:44:18**. The method: wait for the next box-complete line (box 1076 dec_sg), then `stop.sh coh2t_L128`. The queue
  has no PAUSE hook, and box outputs are atomic, so a relaunch redoes only unfinished boxes.
- State after the stop: no `.tmp` outputs, no `C12_STOP`, and the group is gone. The decoys step was in decoys[4] at
  48/50, ~274 boxes left.
- The dec_sg full recompute is NOT started, because this rule comes first. The c12silent job (CPU, no production
  writes) is finishing the remaining 5 bg sample boxes.
- Reported to the Bridge ~10:45. Next, pending its go: a float64 diagnosis of box 1481 to tell a harmless near-tie in
  the selection from a real error.

### 2026-11-28 10:46 — box-1481 diagnostic: "harmless near-tie" vs "real error", fixed BEFORE computing (the Bridge's GO)

- **What "selection" is (`score()`):** the K = 5 templates with the loudest H1 peak |z|², each at its own best lag.
  The stored arrays are values AT those anchors. **The ranked statistic** (reduce, C2) is, per p ∈ {4, 8, 16},
  `score_p = max over the 5 anchors of ρ̂_H² + max over |δ| ≤ 10 ms of ρ̂_L²`, with PyCBC newSNR and v.
- **Computed per candidate of box 1481 bg**, with reduce's own `network_score`, `coh2t.rho_hat` and v series:
  - (a) `score_p` from the STORED float32 arrays, i.e. what production would rank;
  - (b) `score_p` from the float64 recompute (f64 selection, f64 values), the truth;
  - (c) `score_p` at the float32 selection, recomputed in float64: f64 band pieces evaluated at f32's (template, lag)
    anchors. Under float64's ordering, (b) ≥ (c) is not guaranteed, because the anchors are chosen on H1 |z|², not on
    score.
- **The tolerance, stated now:** a candidate is a **harmless near-tie** if |(a) − (b)| / (b) ≤ **1e-3** AND
  |(c) − (b)| / (b) ≤ 1e-3, for every p. Otherwise it is a **real error**.
  - **Why 1e-3 relative:** on the 29 sampled boxes whose selection matched, f32 and f64 agree to ≤ 6e-5 relative on
    the stored statistics. 1e-3 on score ≈ ρ_net² is 5e-4 on ρ_net, ~0.005 at ρ_net ≈ 10. That is far below the step
    of any FAR rung and below the ±1 % K2 tolerance (C18 b).
  - **What this does not cover:** the bg-tail spacing near the 1/day threshold cannot be measured before reduce runs
    on all bg boxes. So a Δ above 1e-3 is called a real error outright, without arguing it is still below the spacing.
- **Also reported:** which anchors differ (tmpl, lag, H1 |z|² of each), whether the max anchor (the one that sets
  score_p) differs, and the c12silent bg tally (n differing of 10).
- **Then NOTHING resumes until the Bridge has talked to Sumit:**
  - (A) harmless: resume, plus a tie-aware selection note and the rate bound;
  - (B) real error: options and costs for redoing bg (and fg) selections in CPU float64, with wall time on N cores and
    the effect on the 1 Dec stop line.

#### 10:49 — box-1481 reading: REAL ERROR by the registered criterion; the arithmetic is right, the selection rule is not tie-stable

- 3 of the box's 8 candidates differ: n = 6587, 19641, 34404. They share one H1 window, so they have the same 5 anchors.
  - **Only the 5th anchor differs:** f32 picks template 2708 at lag 4363; f64 picks 2653 at lag 3984, 379 samples
    (~93 ms) away.
  - Their H1 |z| are **5.66290 vs 5.66292**, a near-tie at the 5th/6th place (relative gap ~3.5e-6, inside float32's
    accumulated error, closure ~3e-5).
  - Their L1 sides differ completely, so score_p moves wherever that anchor sets the max.

| cand n | p | (a) f32 stored | (b) f64 | (c) f64 at f32 anchors | \|a−b\|/b |
|---|---|---|---|---|---|
| 6587 | 4 | 43.247 | 51.650 | 43.247 | 0.163 |
| 6587 | 8 | 43.693 | 38.799 | 43.693 | 0.126 |
| 6587 | 16 | 36.520 | 36.521 | 36.521 | 4e-6 |
| 19641 | 4 | 45.029 | 54.052 | 45.029 | 0.167 |
| 19641 | 8 | 41.530 | 38.872 | 41.530 | 0.068 |
| 19641 | 16 | 39.964 | 39.965 | 39.965 | 3e-6 |
| 34404 | 4 | 48.449 | 57.472 | 48.449 | 0.157 |
| 34404 | 8 | 44.802 | 44.802 | 44.802 | 2e-7 |
| 34404 | 16 | 42.429 | 42.429 | 42.429 | 5e-7 |

- (c) ≈ (a) to ≤ 3e-6 everywhere, so the float32 ARITHMETIC is accurate. The whole difference is WHICH anchor is in the
  top 5. **The registered statistic (hard top-K = 5 by H1 |z|²) is discontinuous at near-ties**, and float32 resolves
  ties differently from float64. The sign is not fixed: f32 is lower at p = 4 and higher at p = 8.
- **Final bg tally (c12silent):** **1 of 10** boxes differ; at the candidate level 3 of 94. **fg: 0 of 20**, rate
  < 15 % (95 %).

### 2026-11-28 10:55 — B4 measurement (the Bridge's GO, measurement only), registered BEFORE computing

Whether to ACCEPT G0 on this measurement stays Sumit's decision. No production writes; the L128 queue stays stopped.
CPU float64 on ≤ 4 workers. The selection-rule question (B2/B3) is with the Bridge and Sumit.

1. **Blind sample (rate, Δscore, near-tie gaps).**
   - **Draw:** from the plan's bg boxes with valid candidates (2,906), a permutation by
     `numpy.random.default_rng(20261128 + 4)`. Take the first **100** boxes, skipping the 10 already sampled
     (reported separately).
   - **Per candidate:**
     - (a) score_p from the stored f32 arrays and (b) score_p from the f64 recompute, p ∈ {4, 8, 16}, with reduce's
       `network_score`, `coh2t.rho_hat` and v;
     - δ_p = b − a, absolute and relative to b;
     - whether the selection is the same;
     - the **5th/6th H1 gap** g = (t₅ − t₆)/t₅, on the f64 H1 peak |z|² (t₁ ≥ t₂ ≥ … over all templates, captured
       from `score()`'s own `argsort` input), plus t₆..t₈.
   - **Outputs:**
     - the candidate-level flip rate (selection differs) with a Clopper–Pearson 95 % CI;
     - per p, the fraction with |δ|/b > 1e-3, quantiles of δ/b, and the sign split;
     - the distribution of g (fractions below 1e-4, 1e-5, 1e-6);
     - flip versus g.
2. **Must-fail control:** box 1481 through the same code path must show |δ₄|/b > 1e-3 and g < 1e-4 for candidates
   n = 6587, 19641 and 34404. If not, the measurement is void.
3. **Propagation to the 1/day threshold and R_tune** (an exhaustive census of where it matters, not a model):
   - (a) f32 score_p for all bg (35,482) and fg (218) candidates from the stored arrays (scratch).
   - (b) The census: f64-recompute every bg box holding any candidate with a32_p ≥ thr32_p / (1 + J) for any p, and
     every fg box (209).
     - thr32_p is the unweighted 1/day cascade threshold from f32 scores.
     - J = max(0.25, 1.5 × the largest relative jump (b − a)/a in the blind sample).
     - The census is chosen from bg scores and the bg threshold only, never from fg or R.
   - (c) Corrected scores: f64 wherever recomputed, f32 elsewhere. R'_p and its 90 % CI come from `evaluate_config`'s
     own `one()` and bootstrap (2,000 resamples, the same seed `[20261126, 128, p]`), on a ctx holding bg and fg only.
   - (d) **Blind to the result:** the script writes and prints ONLY ΔR/h, ΔCI_lo/h, Δthr/thr, and whether clause1
     (R ≥ 1.15 and CI_lo > 1.00) or S2's stop condition (R < 1.00 or CI_hi < 1.15) changes (yes/no).
     h = half-width of the f32 R's 90 % CI. Never R, its CI, thresholds or distances.
4. **Reading rule ("inside the bootstrap CI"), fixed now:**
   - **NEGLIGIBLE** iff for every p: |ΔR|/h ≤ 0.25 AND |ΔCI_lo|/h ≤ 0.25 AND no change in clause1 or S2.
   - **MATERIAL** iff for any p: |ΔR|/h > 0.5 OR |ΔCI_lo|/h > 0.5 OR either verdict changes.
   - Otherwise **INCONCLUSIVE**.
   - Limit: candidates below the census margin are assumed unchanged. The blind sample bounds how often that fails:
     the fraction with (b − a)/a > J is reported.
5. **BLAS benchmark** (B1's cost) runs first, on a box with no other DeepStrain job, at 1/2/4/8 threads on bg boxes
   1948 and 2336. It sets the threads per worker, keeping threads × workers ≤ 8.

### 2026-11-28 11:35:51–12:40 — Mac mini power loss during B4; integrity verified; B4 sample resumed

- **Running at the cut:** the 3 B4 sample workers (c12b4w0–2, CPU, scratch only). scores32 had finished at 11:11. The
  L128 queue had been stopped since 10:44.
- **Last writes 11:35:51**; the Mac rebooted at 12:36.
- **Integrity, checked read-only at 12:39:**
  - git fsck is clean (dangling commits only).
  - All B4 jsonl lines parse, every file ends on a whole line, and **every recorded box has all its candidates**
    (row count = the plan's candidate count, 55 boxes incl. the 1481 control).
  - `scores32.json` is complete (35,700 rows).
  - **Production untouched:** no file in `L128/` or `L128_c12/` is newer than the 10:44 stop. No `.tmp`, no
    `C12_STOP`.
  - Moved aside, not deleted: three scratch refs files written at the moment of the cut (tids 605, 641, 1312,
    regenerable) to `results/coh2t/c12_silent/quarantine_powerloss_20261128/`, with the sha256 of the B4 outputs at
    recovery.
- **Lost:** the three in-flight boxes, ~2–3 min of compute each, plus ~65 min of wall time.
- **12:40:40:** the B4 sample was resumed under the same guards, from the verified files (54 of 100 sample boxes plus the
  control were done). L128 stays STOPPED pending Sumit.

#### 13:09 — B4 blind sample result; census sized; fg census started

- **Must-fail control PASSES:** box 1481's 3 flips appear, |δ₄|/b 0.157–0.167, gap56 3.0e-6. Its non-flipping
  candidates have gaps of 1.6–3.1e-3.
- **Blind sample (100 boxes, 1,248 candidates):**
  - **0 flips**, so the Clopper–Pearson 95 % upper bound is **0.30 %**.
  - |δ_p|/b ≤ 2.8e-5 for every candidate and every p, and 0 candidates have |δ|/b > 1e-3. f64 closure ≤ 5.2e-5.
  - 5th/6th gap: min 1.06e-5; 0.72 % below 1e-4, 7.5 % below 1e-3, none below 1e-5.
- Combined with the first 10-box sample: **1 of 110 boxes, 3 of 1,342 candidates.** All flips have gap ≤ 3e-6; no
  non-flip has gap < 1.06e-5.
- **The census is much larger than my estimate.** J = max(0.25, 1.5 × 2.8e-5) = 0.25, which gives 1,077 bg boxes
  (~15,900 candidates, 45 % of bg) plus 209 fg boxes: ~52 core-h, ~17 h on 3 workers.
  - Over the 12 h line, so the bg part is taken to the Bridge with an alternative: a Monte-Carlo bound at the 95 %
    flip rate, an amendment.
  - The fg part (209 boxes, ~1.5 core-h) is within the registered census and was started at 13:10 with
    `C12S_CENSUS_KINDS=fg`.

### 2026-11-28 ~13:30 — B4 amendment (the Bridge's GO): propagation by bound instead of the bg census; registered BEFORE computing

- **Decided AFTER the B4 blind-sample result (0 flips in 1,248).** **Why:** the registered census came out at
  ~52 core-h, because the J floor of 0.25 is forced by the ±19 % flip jumps. A bound answers the same question in
  minutes. The bg census runs only if the worst case is not NEGLIGIBLE; in that case the Bridge has approved the
  ~17 h census.
- **fg is exact** in every scenario: f64 from the fg census (209 boxes, running).
- **Baseline:** all f32. Every scenario changes only bg scores (plus fg → f64) and is compared to the baseline.
  - **fg-only:** bg f32, fg f64. Reported separately, so the fg effect is visible on its own.
  - **(ii-a) Monte Carlo:** 2,000 draws, seed `default_rng(20261128 + 5)`.
    - Each bg candidate flips independently with probability **0.0030** (the sample's 95 % upper bound).
    - A flipped score is multiplied by (1 + s·j). s = ±1 with equal probability. j is drawn from the pooled observed
      |relative jumps| of box 1481's flips (all p, values > 1e-3: 0.194, 0.200, 0.186, 0.112, 0.064). Pooling across
      p is more conservative than using each p's own jumps; at p = 16 those are ~0.
    - **Read at the 95th percentile:** p95 of |ΔR|/h and |ΔCI_lo|/h, plus the fraction of draws in which clause1 or
      S2 changes. A fraction above 5 % counts as a verdict change.
  - **(ii-b) Deterministic worst case:** n_f = ceil(0.0030 × N_bg) flipped candidates, placed adversarially per p,
    with |jump| = **0.25** (above the largest observed, 0.200).
    - **WC-down** (lowers R and CI_lo, as the Bridge specified): the n_f bg candidates with the highest f32 score
      strictly below the f32 1/day threshold (unit weights), each ×1.25. They cross and raise the threshold.
    - **WC-up**, added by me because a falsely RAISED R is the dangerous direction for a positive claim: the top n_f
      bg candidates by score, each ×0.75. This lowers the threshold.
    - Both are read with the rule.
- **The rule** (unchanged from the 10:55 entry), with h = the half-width of the baseline R's 90 % CI:
  - NEGLIGIBLE iff |ΔR|/h ≤ 0.25 and |ΔCI_lo|/h ≤ 0.25 and no clause1/S2 change, per p and for the best config;
  - MATERIAL iff any > 0.5 or any verdict change;
  - otherwise INCONCLUSIVE.
- **Verdicts:**
  - (ii-a) and both (ii-b) NEGLIGIBLE ⇒ no bg census;
  - (ii-b) MATERIAL or INCONCLUSIVE ⇒ the full census (i).
- **Machinery:** `coh2t_c12_b4.py bound`, a vectorised exact replica of `evaluate_config`'s R / CI / clause1 path:
  - the same bootstrap draws (seed `[20261126, 128, p]`);
  - the Y1 side precomputed per resample;
  - one argsort per score vector.
  - **Gated:** it must reproduce `evaluate_config`'s R_tune, ci90 and thr_cascade on the baseline to 1e-12 relative,
    checked by equality only and printed as true/false. Otherwise the bound is void.
- **Blind as registered:** only Δ/h, Δthr/thr and the verdict-change flags are written.
- **The choice of how L128 resumes stays Sumit's.**

#### 15:45 — B4 bound result (blind): the registered TEXT and the CODE disagree on one scenario; reported, not resolved by me

- **Replica gate PASS** at p = 4, 8 and 16: the vectorised replica reproduces `evaluate_config` to 1e-12.
- **fg-only** (fg f64): exactly 0 change in R, CI_lo and threshold, at every p.
- **(ii-a) MC** (2,000 draws, flip rate 0.30 %): **NEGLIGIBLE**. p95 of |ΔR|/h and |ΔCI_lo|/h is 0.0 at every p; 0 %
  of draws change clause1, S2 or the best config.
- **(ii-b) WC-up** (top 107 bg ×0.75): thresholds −7.7 to −9.8 %, ΔR/h = ΔCI_lo/h = 0 at every p, no verdict change ⇒
  **NEGLIGIBLE**.
- **(ii-b) WC-down** (107 bg candidates just below threshold ×1.25): thresholds +20.9 to +21.5 %. |ΔR|/h ≤ 0.038 and
  |ΔCI_lo|/h ≤ 0.036 at every p. No clause1 change and no S2 change at any p, and no change in S2 for the best config.
  **BUT the identity of the best p configuration changes.**
  - The **registered text** (10:55 rule, repeated at ~13:30) lists magnitude and clause1/S2 changes only, so it reads
    WC-down as **NEGLIGIBLE**. On that reading no bg census is needed.
  - The **code** (`propagate()` / `bound()`, written with the registration) also counts a best-config change as
    MATERIAL, so it outputs **overall: "run the full census (i)"**.
  - **This is a discrepancy between my registration and my implementation. I am not choosing between them after
    seeing the result.** Sent to the Bridge.
- **Substance:**
  - A best-config change with no per-p clause1 change can still change G0's clause1, since G0 uses the CHOSEN config.
    The bound did not record whether clause1 of the best config changes; adding that is one bit and about 5 min.
  - That a −0.04 h shift flips the argmax means the per-p R values are already within ~0.04 h of each other: the
    choice of p is fragile irrespective of precision. (No R value was written or seen.)
  - WC-down is adversarial: all 107 flips at the 95 % upper-bound rate, placed at the threshold, each +25 %. The
    expected number of flips among the ~28 background triggers that set the 1/day threshold is ≤ 0.08 at that rate.
- Cost of the full bg census: ~51 core-h; on 1–2 workers (more thrash the guard) that is ~26–51 h, CPU only (the GPU
  stays free).

#### ~15:55 — the Bridge's ruling on the B4 bound, and a post-hoc one-bit check committed BEFORE it runs

- **Ruling: the REGISTERED TEXT governs.** The registered reading of the B4 bound is **NEGLIGIBLE** (magnitude plus
  clause1/S2). The code also printed MATERIAL, through a best-config clause that was not registered. That is reported
  and not graded.
- **Post-hoc conservative check, graded as such.** It can only push toward more care. Committed before running:
  - **Question:** under WC-down (107 bg candidates just below the f32 1/day threshold ×1.25, fg f64), does **clause1
    of the BEST config** differ from clause1 of the best config at baseline? Best = argmax R_tune over p ∈ {4, 8, 16};
    clause1 = R ≥ 1.15 and CI_lo > 1.00.
  - **Output:** ONE bit (changes yes/no). No R, CI, threshold or config identity is written or printed.
  - **Rule:**
    - NO ⇒ the G0 clause1 verdict is safe under the adversarial case, and no bg census.
    - YES ⇒ the full bg census (pre-approved), 1–2 workers, CPU only, pause-only guard, after a value-gate paragraph.
  - **Limit:** "best" here ignores the other gates (F1/F2/P1/K1), which are not computable before the stage ends, so
    the chosen config in the real evaluation could differ.
- Machinery: `coh2t_c12_b4.py wcbit`, which reuses `bound()`'s gated replica and WC-down construction unchanged.
- **Result:** `clause1_of_best_changes_under_WC_down: false`, with no traceback. By the rule committed at 1ce9706 before the run, the
  G0 clause1 verdict is **safe under the adversarial WC-down case, and no bg census is run**. Post-hoc, graded as such.
  Only the bit was written (`results/coh2t/c12_silent/b4/wcbit.json`). The L128 resume decision is with Sumit.

### 2026-11-28 15:53 — L128 RESUMED as registered (queue pid 82014) (option A; the Bridge's decision on Sumit's delegation)

- **B4 is CLOSED.** The registered reading is NEGLIGIBLE. The one-bit post-hoc check came back NO; its rule (commit
  1ce9706, 15:47:08) predates the result (`wcbit.json`, 15:52:27).
- **Decision:** option A, resume as registered on the Mac mini GPU + 1 core, under the pause-only guard and the
  1 Dec 12:00 stop line. Sumit delegated it ("you can plan and coordinate, I trust you") and can still override.
- **Conditions, written here BEFORE the resume:**
  1. **The G0 report shows all three p (4 / 8 / 16) side by side.** The registered max-over-p stays primary, with two
     caveats:
     - the choice of p is not informative, because the per-p R values are within ~4 % of the CI half-width (seen
       blind in B4 as a best-config switch under WC-down);
     - **tie flips** (B4): rare 5th/6th H1 near-ties change the top-5 anchor between float32 and float64. 1 of 110
       sampled bg boxes, 0 of 1,248 blind candidates. The worst case is bounded, and negligible by the registered
       reading.
  2. **The L384 plan** carries B3 (a tie-proof template rule) and a pre-declared single p in place of max-over-p, both
     registered before any L384 compute.
  3. Resume PIDs and ETA are reported. A 25 % check-in at ~8–10 GPU-h covers progress and pauses only.
- **A resume fix, found before launching:** the queue re-runs every step, and `calib` is write-once (C6) and asserts
  its file does not exist. Its file was written at 10:17, so a plain relaunch would have failed there and stopped the
  queue.
  - The queue now skips `calib` when `decoy_calibration.json` already exists, and logs that it did.
  - Nothing else changes: `run_step` already skips finished boxes; `k2select` onward have not run yet.
- **Still pending, approved:** the full dec_sg float64 recompute (`coh2t_c12_silent.py decsg_all`, CPU). It starts when
  the decoys step finishes, while the GPU queue continues. Decoy arbitrations go in the daily line, under the earlier
  count split.
- **Integrity of `decoy_calibration.json` across the 11:35 power cut** (the Bridge asked for this line):
  - Now: sha256 `65d2d5a7f125ae60a327f1f976a7351c8c8ce30e2365c70cd228c0d6460804f5`, 1,106 bytes, mtime 10:17:12
    (before the cut). target_plain 474.1227111816406, n 218.
  - **No sha or size was recorded for it before the cut.** Two pre-cut records exist instead:
    - (i) the queue log line written at 10:17:12: "target plain 474.1 from 218 caught injections". It matches to the
      logged precision.
    - (ii) stronger: the 176 dec_sg/dec_train box outputs written before the cut (184 candidates) store each
      candidate's `extra_scale` and `extra_only_plain`. Scale² × plain reconstructs the target those boxes actually
      used, and it equals the file's value to **4.4e-16 relative**, at every candidate.
  - **Grade:** the content is verified against pre-cut data, but the bytes are not verified by a pre-cut hash, since
    none exists. With the write-once assertion and the pre-cut mtime, no change after the cut is plausible.

#### 16:15 — decoy flag (a): box 1580 dec_sg f64 closure 1.503e-4 (cleared); review added to the dec_sg recompute

- Box 1580 dec_sg: f32 closure 70.8 → f64 1.503e-4. That is over the 1.5e-4 flag and 2× under the 3e-4 gate. It
  cleared and the f64 output is used. Selection differs from f32; 42 s. No stop (the Bridge agreed).
- It is the largest f64 closure of 53 arbitrations so far: 48 dec_sg, 22 with a selection change; the next largest is
  9.3e-5.
- **Added to the approved dec_sg full-f64 recompute** (after the decoys step, the Bridge's yes):
  - (1) list every dec_sg box with f64 closure > 1e-4 and re-verify it; the recompute must reproduce it;
  - (2) **POST-HOC, descriptive:** test my hypothesis that "f64 closure grows with the decoy's dynamic range". Plot
    closure against loudness descriptors over all dec_sg boxes: f0, Q, the box's plain network value, and peak |z|.
    Decoy amplitude itself is fixed by C6, since every dec_sg/dec_train is scaled to the same target. Labelled
    post-hoc, no verdict attached.
- The result goes in the daily line. The Bridge is told at once only if any box reaches the 3e-4 gate.
- 16:21 box 1877 dec_sg: f32 3.20e-4 → f64 2.33e-4 (cleared, same selection). Float64 barely lowers the closure here,
  so for loud decoys the closure is mostly the band-split method's own error (post-hoc reading, to be tested), and a
  float64 breach is possible. **The Bridge ruled (1): the gate stays exactly as registered.** A decoy-only exception
  after seeing closures approach the gate would be a post-hoc rule change. On a C12 stop the queue waits; the Bridge
  is alerted at once with the box, both closures and its decoy amplitude.

### 2026-11-28 17:14–: UNPLANNED RECOVERY STEP (approved by the Bridge): regenerate the noise series to finish the dec_sg recompute

- **What happened:** the queue's registered `dropseries` step (17:13:57, before K1, C10 disk) re-hashed and deleted
  the 48 real-noise series (`state/coh2c/ww_*.npy`). The dec_sg float64 recompute (`decsg_all`) reads them, so it
  crashed at 107 of 192 boxes, inside the computation of box 108. Nothing was written for that box, and no production
  file or C12_STOP was touched.
- **Results so far (107 boxes):** 42 already-arbitrated boxes re-verified, all reproducing their stored f64
  array-for-array. **65 non-breaching boxes: 0 selection changes** (max rel 9.3e-4). Max f64 closure 9.6e-5.
- **KNOWN TOOL DEFECT, to fix after L128, not now:** the driver's `prepseries` cannot regenerate after `dropseries`.
  `coh2c_local.load_ww()` runs `prep()` only when `rows_*.json` is missing, and `dropseries` keeps `rows`/`wsnip`.
  So `prepseries` skips the prep and then fails to load the absent series. `dropseries`' message "regenerate with
  prepseries" is untrue in this state.
- **Refused:** calling `prep()` directly. It rewrites `wsnip_*.npy`/`rows_*.json` in place with non-atomic `np.save`
  while K1 reads `wsnip`.
- **Approved procedure** (`benchmark/coh2t_regen_series.py`):
  1. **Snapshot first:** `results/coh2t/c12_silent/recovery_snapshot_1715.txt` (read-only). The 96 live wsnip/rows
     files match the record; the 48 ww are absent.
  2. **Regenerate:** the same `prep()`, in a child process whose STATE is the scratch dir `state/coh2c_regen/` (same
     volume). **All three** regenerated files (ww, wsnip, rows) must equal `series_sha256.json`, else STOP.
  3. **Move in:** only the ww file moves into `state/coh2c/`, by an atomic rename, with a no-clobber check and every
     rename logged. The scratch duplicates are deleted, and the scratch dir is removed at the end.
  4. **Finish:** the 85 dec_sg boxes, plus the 1580/1877 review and the post-hoc closure plot.
  5. **Drop:** re-hash each ww against the record, then delete it (dropseries' rule, standalone; no queue marker).
  6. **Check:** re-hash the live wsnip/rows, compare with snapshot 1715, and report.

#### 17:50 — recovery COMPLETE: queue state unchanged; dec_sg fully float64; review and post-hoc findings

- **Recovery chain:**
  - regen 17:16–17:20: **48/48 series bit-identical** to `series_sha256.json`, all three files checked each time.
    Atomic, no-clobber, logged renames; scratch dir removed.
  - `decsg_all` finished 17:50.
  - drop: 48 ww re-hashed, then deleted (no queue marker).
  - check: live wsnip/rows mismatch [], ww of the 48 present 0.
- **Snapshot comparison (vs 1715): queue state UNCHANGED.** The 100 wsnip/rows files have identical size, mtime and
  sha256; no ww of the 48 is present; the scratch dir is gone. The two `ww_*_i*.npy` injection files (25 Nov) were in
  the snapshot too. The only differences are the queue's own progress (k1mc_r0 8 → 463 boxes). Queue 82014 and guard
  82015 alive; no C12_STOP.
- **dec_sg full float64 (192 boxes):**
  - 99 arbitrated in-run, re-verified, all reproducing their stored f64 array-for-array.
  - **93 non-breaching: 0 selection changes** ⇒ silent-error rate on this population < 3/93 (95 %). Max rel 9.3e-4.
  - Max f64 closure 2.33e-4 (box 1877), under the 3e-4 gate.
  - **The decoy verdict is now read from float64 dec_sg results only.**
- **Review, f64 closure > 1e-4 (5 boxes):**

  | box | f64 closure | f32 closure | same selection |
  |---|---|---|---|
  | 1877 | 2.33e-4 | 3.2e-4 | yes |
  | 3138 | 1.94e-4 | 2.1e-3 | yes |
  | 1580 | 1.50e-4 | 70.8 | NO |
  | 2831 | 1.24e-4 | 4.3e-2 | yes |
  | 2337 | 1.23e-4 | 1.4e-4 | yes |

  All 5 are re-verified by the recompute and all under the gate. Decoy amplitude: 1580's calibration scale is
  3.05e9, 1877's is 54.8.
- **POST-HOC (hypothesis formed after box 1580; descriptive only, no verdict):**
  - (a) f64 closure vs loudness descriptors, n = 192 (Spearman): decoy f0 −0.26 (p 3e-4; lower f0 gives larger
    closure); box peak H1 |z|² +0.16 (p 0.03); Q −0.01; plain network +0.09 (n.s.); scale +0.03.
    ⇒ "closure grows with dynamic range" is only weakly supported. The clearer association is with low decoy
    frequency. Plot: `results/coh2t/c12_silent/decsg_closure_posthoc.png`.
  - (b) **Stronger, also post-hoc: float32 failure tracks the C6 calibration SCALE.** Share of boxes arbitrated in-run:
    - dec_sg: 1/51 (2 %) at scale ≤ 1e2, 39/81 (48 %) at 1e2–1e6, **59/60 (98 %) above 1e6**;
    - dec_train: 0/147 at ≤ 1e2, 21/46 at 1e2–1e6;
    - dec_drift: 0/191.

    Scales reach 1.05e10, where the decoy-only plain value is ~1e-17. Reading: a decoy the analysis barely sees
    (outside the snippet, or out of band) is scaled by up to 1e10 to reach the C6 target, which creates an extreme
    dynamic range.
  - **For the L384 plan, not now:** whether C6 should cap the scale, or place decoys inside the analysed window, is a
    design question for the decoy gate's realism. Recorded, not acted on.
- **Known tool defect** (repeat): `prepseries` cannot regenerate after `dropseries`; fix after L128.
- **The Bridge's placements of post-hoc (b) (~18:00):**
  1. **L128, registered and unchanged:** it goes in the G0 report's caveat list as DESCRIPTIVE: "Some decoys are
     scaled by up to ~1e10 to reach the C6 target, creating extreme dynamic range; decoy realism at these scales is
     unassessed." The registered decoy rule stays as is.
  2. **L384 plan:** a decoy-realism item (cap the scale, or place decoys in-window), registered before any L384 compute,
     next to B3 and the single pre-declared p.
- **G0 report caveat list so far:**
  - (i) all three p side by side; the choice of p is not informative;
  - (ii) the rare top-5 tie flips (B4), bounded, negligible by the registered reading;
  - (iii) decoys scaled by up to ~1e10 (descriptive);
  - (iv) n arbitrated boxes, with IDs listed from `L128_c12/` (disclosure line).

## 2026-11-29 22:37 — L128 stage done: headroom large, two §5 gates FAIL, two errors in my own evaluate/K2 code

The queue finished at 22:37:49. reduce, evaluate and gridstats all returned rc 0. Queue pid 82014 exited. The guard
recorded a group footprint peak of 6,348 MB. Timings: K1 took 8 rounds of 3.0–5.0 h each, 29.0 h in all, with CPU
contention from sister jobs and no guard pauses.

**Headroom** (`results/coh2t/evaluate.json`):

| p | R_tune | CI90 | thr cascade | K1 clause 1 (±15 % at 1e-2) |
|---|---|---|---|---|
| 4 | 1.826 | [1.592, 2.193] | 72.42 | 1.329 FAIL |
| 8 | 1.826 | [1.597, 2.187] | 68.30 | 1.314 FAIL |
| 16 | 1.826 | [1.583, 2.167] | 62.36 | 1.147 pass |

- At 1/day, d_cascade is 104.9 Mpc and d_Y1 is 57.5 Mpc.
- R_tune is identical across p because the same 207 of 218 caught injections pass stage 2 at every p. I recomputed
  this from the reduced files.

**Gates against the registered §5 text:**
- **Pass at every p:** F1 (null, wrong); F2 (dec_sg, dec_train, dec_drift, each 0 % pass); P1; K1 depth (C18); Allen
  off-grid. C11 must-fail passes at p16.
  - **Correction (2026-12-01, the Bridge's ruling; original text kept above):** on the shortcut, every decoy's v is read from the UNINJECTED noise's own v series (`coh2t_reduce.reduce`, `state/coh2t/v/`), because the decoy is added after conditioning. v therefore never saw the drift, so the with-v / without-v comparison for (iii) could not show v working. Step T recorded 0.0 / 0.0 at every config. The F2(iii) PASS stands; the 'v working' reading was never tested. Its first test is T2 amendment A1's full-path (iii)-without-v line.
- **K1 clause 1 fails at p4 and p8.**
- **K2 fails at every p** (C18: every injection within 2 %):
  - p4: 6 of 12 fail. p8: 3 of 12, worst 18.6 % (inj 157, chi2r_L). p16: 3 of 12, worst 3.1 % (inj 755, rho_net).
  - The inj 157 / p8 case is an anchor flip (short anchor 0, real anchor 1).
  - The rest are systematic 2–3 %. The shortcut reads ρ̂ 1–3 % high on loud injections.
- **C11 control (a), on-grid, fails at H1 p16:** mean χ² 28.30 against a noise mean of 30, outside 3·SE.

**Errors in my code, reported and not fixed:**
1. evaluate's `gates_passed` and `chosen` omit K2 and the C11 controls. Its "p16 gates True, chosen 128" is therefore
   not the §5 verdict.
2. k2select selected 12 injections, not the registered 15. It takes 2 per Mc×q cell and pads only when a quota is
   short. The selection has n_loud 4 and n_gated 5.

**Status:**
- G0 is not graded: §4 chooses among 6 configurations, and L384 has not run.
- Stop rule S2 does not trigger. The best R is at least 1.00 and the CI upper bound is at least 1.15, so this is
  reported and the run waits for Sumit's word before L384.
- The report went to the Bridge at about 23:00, with options (a) run L384, (b) record "G0 not passed" on clause 2,
  and (c) a ruling on the K2 shortfall.
- Seals untouched. Nothing launched.

C12a disclosure, from the queue log: 121 boxes float64-arbitrated — bg 1 (box 1452), dec_sg 99, dec_train 21. The
IDs are in `results/coh2t/L128_c12/`.

## 2026-11-30 — K2 diagnosis done (post-result), headroom test H, cost; L384 not run

- Full write-up: `reports/stepT_k2_note.md`. Predictions: `stepT_k2_diagnosis.md` (789b4ab, a888dfd).
- Code: `benchmark/coh2t_k2diag.py` (factorial V0–V4, the 15-injection selection) and
  `benchmark/coh2t_k2diag_eval.py` (identity checks, factorial, test F, test H).
- Artifacts: `results/coh2t/k2diag/` (selection.json, inj_*.npz, eval.json, analytic_L.json, headroom.json).
- Run: 15 injections, 23:07–23:18 IST on 29 Nov. Peak group footprint 5,183 MB.
- Identity: V0 matches the shortcut to 1.8e-5; the short and full sides reproduce the record bit for bit; all 30
  noise series match `series_sha256.json`.
- K2 on the registered 15 (post-result): FAIL at every p.
- The ρ̂ bias comes from v plus PSD self-inflation, with no gate part. The χ²_r scatter comes from the PSD
  re-estimate; there is no argmax switching. Inj 157 / p8 is an anchor flip.
- Test H: R_tune unchanged, 0 crossings.
- Clause 3: about 29 h at L128.
- Recommendation: L384 not under the current registration. Either a registered fix, with fg scored on the full path
  and K1/C11(a) diagnosed first, or stop.

## 2026-11-30 — G0 NOT PASSED (clause 2) at L128: Sumit's ruling via the Bridge (path A); recorded verbatim

**Recorded against the registered §11, verbatim: "FAIL otherwise, with no exceptions: STOP, record 'G0 not passed'
with the failing clause and its numbers, and leave the fresh segments unopened."**
- **G0 NOT PASSED. Failing clause: 2 (gates).**
  - K2 FAIL at every p: 12-injection record 6/3/3 failures; registered-15 post-result 7/4/4; worst 18.6 % (anchor
    flip, inj 157, p8).
  - K1 clause 1 FAIL at p4 (1.329) and p8 (1.314); PASS at p16 (1.147, margin 0.003).
  - C11(a) on-grid FAIL at H1 p16 (mean χ² 28.30 against the noise mean 30).
- **Clause 1:** R_tune 1.826, CI90 ≥ 1.58 at every p. Passes, and is unaffected by K2's bias (test H).
- **Clause 3:** about 29 h at L128. Passes.
- **Diagnosis attached:** `stepT_k2_note.md`, `stepT_k2_diagnosis.md`.
- **Configurations evaluated:** 3 of the 6 in §4 (L128 only). L384 was not run, by Sumit's ruling.
- **Fresh segments:** unopened and unselected.
- **Next:** Sumit chose path A. A new registration T2 (draft `stepT2_registration_DRAFT.md`) goes to the Bridge for
  one reader before commit. It is judged only on fresh segments.

## 2026-11-30 01:20–01:40 — T2 §3.1 C11 true-lag plant: graded CAUGHT (Reading A, the Bridge's ruling); validation prediction sealed

**The plant** (binding, run once; `results/coh2t/t2/c11true_plant.json`, committed at 44ae62f). Mean χ² at p16, true
lag, 200 planted injections per detector (planted excess 3.0, confirmed noise-free at 983545d):
- H1: 31.73 ± 0.63, z = +2.74;
- L1: 32.57 ± 0.62, z = +4.15.

**Graded outcome (the Bridge's ruling (a); the registration governs):**
- **Plant CAUGHT by the registered gate.** §4 defines the gate as |mean − 30| ≤ 3·SE in H1 AND L1, and L1 is outside it.
- **The prediction "fails at ≥ 4·SE" is a MISS** (H1 z = 2.74).
- The code's `caught = false` (`coh2t_c11true.py`, which requires all detectors) is an **unregistered per-detector
  criterion: reported, not graded**, the same treatment as B4's best-config clause. The JSON is left as written.
- The code files are unchanged from e4b0c5d to 44ae62f. The `dirty` flag in the env stamp comes from docs and
  result folders only.

**Honest limit, carried into any write-up:** this run did NOT show that the gate can catch a +10 % χ² excess in H1
alone. A passing C11 true-lag gate establishes calibration within about ±3·SE per detector (SE ≈ 0.55–0.63 here, so
about ±1.7–1.9 on 30, ≈ ±6 %), and nothing stronger.

**Sealed prediction for the validation (written before it runs):**
- The validation uses the SAME 200 injections and the same twin noise, unplanted. So plant − validation per
  injection = the planted excess + a zero-mean noise cross term. The cross term's per-injection sd is
  √(4·p·Σ|d_j|²) = √12 ≈ 3.5, so the mean over 200 has an sd of ≈ 0.25.
- Hypothesis: H1's true-lag noise mean sits below 30, which is what the plant's H1 shortfall suggests.
- **Predicted validation means (80 % intervals):**
  - **H1 28.7 [28.4, 29.1], z ≈ −2.1 to −2.4: PASS**, inside 3·SE.
  - **L1 29.6 [29.2, 29.9]: PASS.**
- **P(validation passes in both) ≈ 0.85.** A real H1 deficit near 28.7 is still inside the bar. "Would likely fail
  in H1" does not follow and is withdrawn.
- **Paired difference (reported only):** mean plant − validation **3.0 ± 0.25 in each detector**. A clear shortfall
  would mean the noisy pipeline does not recover the planted excess.

## 2026-11-30 ~02:00 — T2 §3.1 C11 true-lag validation: PASSED (binding, run once)

`results/coh2t/t2/c11true_valid.json`. Mean χ² at p16, at the true lag, over the 200 unplanted on-grid injections:

| | mean ± SE | z vs 30 | within 3·SE | sealed prediction (80 %) | grade |
|---|---|---|---|---|---|
| H1 | 28.81 ± 0.57 | −2.08 | yes | 28.7 [28.4, 29.1] | HIT |
| L1 | 29.53 ± 0.58 | −0.82 | yes | 29.6 [29.2, 29.9] | HIT |

- **Gate: PASS.** P(pass) had been predicted at ≈ 0.85.
- **Paired plant − validation** (the same 200 injections and noise; the true lag is identical in 200/200):
  - H1 2.92 ± 0.24, L1 3.04 ± 0.23, against a predicted 3.0 ± 0.25 per detector: HIT.
  - So the noisy pipeline recovers the planted excess in full.
  - H1's plant shortfall came from H1's lower true-lag baseline, not from lost signal.
- **Peak lag (reported only):** H1 28.30 (z −3.01, outside), L1 28.92 (z −1.91). This reproduces step T's C11(a)
  H1 failure at the peak, as expected.
- **Stated plainly:** H1's true-lag noise χ² sits 2.1 SE below 30. That is inside the bar, but a deficit of about
  4 % may be real. Peak selection explains part of step T's C11(a) failure, not necessarily all of it.
- **The limit stands:** the gate establishes calibration within about ±6 % per detector, nothing stronger.

**Next:** §6 step 3, the K1 matched-time pilot (r = 98). It runs alone because it is the cost measurement.

## 2026-11-30 — Finding about step T's K1: C10's sampler silently re-drew twins whenever a segment was full

- **The mechanism.** Step T's K1-(A) plan (`coh2t_drive`, the C10 sampling loop) picked a random twin candidate
  for each MC sample. When that twin's (H1 segment, L1 segment) had no free 4-s slot left, the loop
  `while True: ... if len(free): break` drew ANOTHER twin.
- **What it did.** Samples were silently moved away from the busiest segments, so the MC's box and segment mix was
  not the twin pool's. Nothing logged or counted it.
- **Size.** T2's balanced assignment at the same 8 × 12,500 exhausts on 1,673 samples (1.7 %). The busiest L1
  segment holds 9.0 % of all twins against a capacity of 923 slots per realisation. Step T's random draw would have
  hit full segments at about this rate and re-drawn each time.
- **Scope.** It biased step T's K1 sample composition toward less-busy segments, on top of the diagnosed v
  time-sampling mismatch. It does not change the recorded G0 outcome, and step T is not re-graded. T2's F4 design
  removes it by balanced assignment with exhaustion counted and stopped on (errata 2 and 3).
- Exposed by the F4 dry run (`k1mt_exhaust.txt`, ac0f103).

## 2026-11-30 — K1 full run (T2 §3.2, r = 10–21, then the gate): launch rule and value gate, written before launch

- **GO:** the Bridge, 2026-11-30 ~04:20 IST, on its own word (the measured 23.7 h projection is under the 72 h line).
  Pilot cost record: `k1mt_pilot_cost.json` (5558d57): wall 1.976 h, box compute 1.772 h, peak footprint 3,803 MiB.
- **Launch (waiting launcher, `benchmark/k1mt_full.sh`; same pattern as Cuspis's W2 launcher):**
  - re-checks every 300 s and starts r = 10 the first time both of these hold:
    - (a) Cuspis's W2 waiter (pid 9868) has launched or has exited (ordering: Cuspis first);
    - (b) free − 4.46 GiB ≥ 4.0 GiB.
  - Free = vm_stat free + inactive + speculative pages (Cuspis's measure). 4.46 GiB = 3,803 MiB × 1.2.
  - The launch time and the free memory at launch are logged in `state/k1mt_full.log`.
  - Expected around 05:20.
- **Order:** r = 10..21 back to back, each under `run.sh` (job_guard as usual), then `gate` once.
  - The gate is binding at p = 16; the χ²-only form is reported.
  - Nothing else of ours runs on the box meanwhile.
- **Value gate (the Bridge's terms):**
  - **25 % check-in** after r = 12 (3 realisations): per-realisation time against 1.976 h, and the footprint.
  - **PAUSE and report, never kill,** if any realisation's running time exceeds 2.96 h (1.5 × 1.976 h), or if the
    job's process-group footprint (top MEM) exceeds 4.6 GiB (4,710 MiB).
    - Running time excludes intervals when the job is stopped (job_guard pressure pauses), so a pressure pause cannot
      trip the time rule.
    - A value-gate pause holds until `state/k1mt_full.resume` is touched. Until then the driver re-stops the job if
      anything else (e.g. job_guard's auto-resume) continues it.
  - **Stop date (pause-only):** Tue 1 Dec 12:00 IST. Reaching it pauses the running realisation, or holds the launch
    if it has not started yet, and reports.
  - **Gate FAIL = STOP;** T2 is not started, as registered. **Gate PASS = report;** the Bridge then takes the
    fresh-stage go to Sumit.
- **Alerts** go to the Bridge's inbox directory (as job_guard's do). I also report each event over the session channel.

### 2026-11-30 — K1 launch measure changed (the Bridge's ruling, ~06:20 IST), before any realisation started

- **Why:** the first waiter (04:26, pid 62657) used vm_stat free + inactive + speculative. That measure leaves out
  memory macOS reclaims on demand (file cache, compressor). After Cuspis's W2 exited (05:14) it read 7.1–7.7 GiB
  against the 8.46 GiB it needed, while memory_pressure reported ~79–80 % free and nothing large was running.
- **Stopped** by exact PID (62657, 62659 and its sleep child) at ~06:20, before any launch: no LAUNCH line, no
  realisation pid file. Nothing of K1 had run.
- **New rule (this launch only):**
  - Measure: avail = memory_pressure -Q "free percentage" × 16 GiB, the OS's own availability, which counts
    reclaimable memory.
  - Peak: 3.8 GiB, the pilot's measured peak footprint with no projection margin. The pilot record says 3,803 MiB;
    the ruling's message said 3,808. 3.8 GiB (3,891 MiB) covers both.
  - Launch when avail − 3.8 GiB ≥ 4.0 GiB (free % ≥ 48.75) on **two consecutive** 300-s checks. The Cuspis-first
    ordering check is kept (W2 has exited, so it reads ready).
  - job_guard's pressure pause stays the live backstop.
- **Reading at 06:16:** memory_pressure free 80% ⇒ avail 12.80 GiB; the old vm_stat measure 6.96 GiB.
- **Everything else stands:** order, the check-in after r = 12, the pause rules (running time > 2.96 h, footprint
  > 4,710 MiB, stop date Tue 1 Dec 12:00 IST), gate FAIL/PASS handling.
- **Relaunch through `tools/guarded_launch.sh`** (the fleet launch rule, 69be791), naming the commit that carries
  this entry and the edited `benchmark/k1mt_full.sh`. The K1 code itself (`coh2t_k1mt.py` and what it imports)
  is unchanged from 4d29040.

### 2026-12-01 — T2 §3.2 K1 full run (F4, v by assignment): GATE PASSED at p16

- **Run:** launched 2026-11-30 06:21:27 IST through `tools/guarded_launch.sh` (guard OK at 5299fd8). r = 10–21 ran
  back to back, each ending "all boxes done". n_MC = 100,008 (12 × 8,334); n_twin = 35,482.
- **Cost:** running time 1.780–2.236 h per realisation (pilot 1.976 h), about 24 h in all. Peak group footprint
  3,685–3,977 MiB, under the 4,710 MiB line. The driver's value-gate pauses (time, footprint, stop date) never
  fired. job_guard paused r = 14 once for swap growth, 14:55–15:05 on 30 Nov, and resumed it itself; wall 2.406 h
  against 2.236 h running. Gate 06:30–06:39 on 1 Dec, peak 709 MB.
- **Result** (`benchmark/results/coh2t/t2/k1mt_gate.json`, write-once):

  | config | clause 1 (bar ±15 %) | depth at 20 events (bar [0.5, 2]) |
  |---|---|---|
  | **p16 primary (the gate)** | **1.050 PASS** | **1.127 PASS** |
  | p16 χ² only (reported) | 1.095 | 1.268 |
  | p8 primary (reported) | 1.159 | 1.268 |
  | p8 χ² only (reported) | 1.091 | 1.409 |
  | p4 primary (reported) | 1.155 | 1.409 |
  | p4 χ² only (reported) | 1.139 | 1.550 |

  p4 and p8 are reported only (p16 was fixed in §3.3). Allen off-grid is as committed, read from the stored step-T
  outputs.
- **Graded against the sealed predictions.** F4 (p16): clause 1 ≈ 1.10, sd 0.06, 80 % [1.03, 1.18]. Erratum 3:
  ≈ 1.11, 80 % [1.03, 1.19]. Measured: **1.050, inside both intervals, about 0.8 sd below the point.** The
  premortem's named downward pull (C11's H1 true-lag deficit, z −2.08) is consistent with that, but it is not
  established by it.
- **One thing to note:** at p16 the primary statistic (1.050) sits BELOW χ² only (1.095). Under step T's
  random-time design it sat above (1.147 vs 1.106). So v by assignment did what F4 was meant to do: it removed
  the v-driven excess. The χ²-only figure stays reported as the generator-bias reading, still 9.5 % at p16.
- **Status of this gate (the registration, erratum 2):** a binding implementation pre-check on the tuning set, not
  validation evidence. The validation claim rests on the fresh O3b K1 (§6 step 6c).
- **The gate's env stamp says git dirty = true.** At the run, the only modified tracked files were docs outside the
  code dirs (CLAUDE.md, JOURNAL.md, reports/stepT_clarifications.md, reports/stepT_status.md). The code dirs were
  clean, as the guard checked at launch and as re-checked after the gate.
- **Next, in the registration's order:** amendment A1 (F2 on both paths; approved, on branch t2-f2-both-paths) is
  merged at or before step 4. Its code and measured cost come first, then the V4 parity check. The step-4 commit
  then locks p16 and names all new T2 code by hash. The fresh stage goes to Sumit via the Bridge.

### 2026-12-01 — T2 full-path module, cost pilots, A1.2, V4 parity PASSED

- **Code:** `benchmark/coh2t_full.py` (8525771, then 75a602b / 340baaa / 7dd8844). It implements the full path for
  fg, wrong (F1), the three F2 families and the A1.2 drift-plant sweep, as coh2t_k2diag.py V4 op for op. It adds:
  the F2 full-path evaluator, the V4 parity check, engine recycling every 25 candidates and after any C12 float64
  arbitration, and the per-box MPS cache release. `run.sh` now refuses unless LAUNCH_HASH passes the launch guard;
  `guarded_launch.sh` exports it, so every step re-checks. Refusal was tested: unset hash and wrong hash both give
  exit 7, with nothing started.
- **Cost pilots** (tuning set; outputs deleted unread; no F2 score read on either path):
  - pilot 1 (12 candidates): 16.2 s each; group peak 5.58 GB. Its log's self-gate counts led to A1.2 (see the
    registration).
  - pilots 2 and 3 (20 and 45): the engine's footprint crept about 25 MB per box (1,639 → 2,635 MB over 40). A C12
    float64 arbitration (box 3112, full_dec_train_75670: closure 2.93e-3 in float32, 1.49e-5 in float64, cleared)
    then jumped it to 4,277 MB, and it stayed there.
  - pilot 4 (45, with recycling): engine peak 3,838 MB, which is the arbitration candidate before its recycle;
    otherwise ≤ 2,446 MB. Group peak 6.15 GB (engine + pycbc child + parent). 15.2 s per candidate.
  - Projected: 600 decoys ≈ 2.5 h; sweep 250 ≈ 1.1 h; fg + wrong 436 ≈ 1.8 h.
  - The pilots' C12 records under `results/coh2t/L128_c12/` were deleted; no C12_STOP was written.
- **V4 parity (gate, one attempt): PASSED, worst relative difference 0.0 at every p.** The check was against
  coh2t_k2diag._score(V4) on the committed inj_755.npz (6470eeb). ρ̂_net 46.96 / 49.99 / 56.38, χ²_r(H1)
  1.173 / 1.331 / 1.222, χ²_r(L1) 3.647 / 2.618 / 1.651 (p4 / p8 / p16). The v series were freshly computed and are
  byte-identical to K2diag's. Bitwise agreement is expected, because the module is the same operations in the same
  order on the same device.
  - **Scope:** it validates the port and the orchestration for fg, where H1 and L1 share a segment. It does not
    exercise the decoy-only paths: the shortcut scale, and per-detector segments for time-slid pairs. Those are
    checked by the shortcut-scale asserts and by construction, not by this gate.
  - Artifact: `results/coh2t/t2/v4parity/v4parity.json`. Its working inputs (v series and done files) are kept in
    `state/coh2t/full/`.
