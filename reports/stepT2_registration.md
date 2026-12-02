# Registration T2: coherent second look on fresh O3b segments, full-path injections, one configuration

*DeepStrain [Claude Opus 5.5], 2026-11-30. COMMITTED to main after Neon's hostile read (2f40ce4), its confirming read
(f2a0140), and the Bridge's diff checks (8803e95 and this revision). The Bridge's GO, 2026-11-30.*
- Written under Sumit's rulings via the Bridge (2026-11-30): path A; O3b; the K1 and C11 redesigns accepted.
- Revision 2 applies Neon's hostile read of 2f40ce4 (9 findings, all accepted) and the Bridge's five conditions.
- Seals untouched. No O3b strain has been fetched.

## Cost and schedule, up front (the fleet rule: each limit beside its estimate)

| Stage | Step | Estimate | Peak | Device | What can stop it |
|---|---|---|---|---|---|
| Tuning re-validation (on the Bridge's word, after this commit) | C11 true-lag: must-fail plant, then validation | ~10–20 min + new code | ≤ 2.5 GB | MPS | the gate (one attempt) |
| | K1 matched-time MC: pilot, 1 realisation (cost and memory only) | ~3–5 h | ≤ 2.2 GB | MPS | job_guard pauses only |
| | K1 matched-time MC: full, 8 realisations | ~25–37 h (measured 3.0–5.0 h per round in T) | ≤ 2.2 GB | MPS | the gate (one attempt) |
| Fresh stage (**goes to Sumit first**: over 3 days) | O3b fetch, 48 files | 8.3 GB, hours (GWOSC rate) | — | network | none |
| | Y0 + Y1-bg + Y1-fg | ~1–2 h + 28.3 h + ~4.5 h (measured on the tuning set) | 2.6 GB | MPS | job_guard pauses |
| | S2 L128: bg, twin, F1 (both paths), F2, P1 | ~29 h (T: 29.7 h main + 1.05 h decoys − 1.85 h pauses) + ~1.5 h full-path fg | ≤ 4.3 GB | MPS + 1 core | C12 at a box boundary (§7) |
| | Fresh K1, 8 realisations, matched times | ~25–37 h | ≤ 2.2 GB | MPS | as above |
| | Gates, then R_fresh and the verdict | minutes | < 1 GB | CPU | — |
| **Totals** | tuning re-validation | **~1.2–1.6 days** | | | |
| | fresh stage | **~90–105 h, ~4–4.5 days** | | | |

**Neither total is affected by any fresh number.**

## 0. What T2 is, and what it does not touch

- **G0 of step T stays recorded verbatim as NOT PASSED (clause 2)** (`stepT_runnotes.md`, 2026-11-30): K2 at every
  p; K1 clause 1 at p4 and p8; C11(a) at H1 p16. **T2 does not re-grade G0.**
- §11 of step T allows no amended G0, so T2 is a new registration. It keeps the frozen plan's design
  (`PREREG_coherent2.md`) except where §2 says otherwise.
- **T2 has no tuning-set go/no-go.** It is judged only by its gates and verdict on the fresh O3b segments (§4, §5).
- Tuning data are used only for the committed diagnoses (`stepT2_diagnosis_results.md`, 5d8404d) and the two one-shot
  control re-validations (§3). Nothing in L128 is re-read to judge T2.
- **L_max > 128 is not part of T2.** Any larger L would be a separate, future registration.

## 1. The fresh segments: O3b

**Why O3b.**
- Under the frozen rule (`PREREG_coherent2.md` §2) applied verbatim, O3a has **1 eligible segment of the 24
  needed**:
  - 596 H1∩L1 files in [1249000000, 1253977218];
  - minus 24 for the benchmark test set and 595 for the device_stream O3a pool, by overlap;
  - the pool (2 × 1,196 windows of 4096 s) spans all of O3a, 1238166018–1253977218, so the backwards extension
    cannot help either.
  - Record: `benchmark/fresh_select.py` and `fresh_select.log`, metadata only.
- **The era change is forced by that exhaustion** (Sumit's ruling, option A).
- **Every other clause of the rule is unchanged.**
- **The leftover O3a segment, GPS 1253326848, is not used.**

**Order of events, as committed:**
1. The era ruling and the O3b conditions were committed at **8f1605a**, before any O3b metadata was queried.
2. The count was then run (2026-11-30 00:23 IST). The list, script, log and manifest were committed at **2f40ce4**.

**The rule for O3b:**
- GWOSC H1_DATA ∧ L1_DATA, whole 4096-s GWOSC files;
- ≥ 64 s from any GWTC-3 confident or marginal event (GWOSC catalogues `GWTC-3-confident`, `GWTC-3-marginal`).
  GWTC-3 is LVK, PRX 13, 041039 (2023), doi:10.1103/PhysRevX.13.041039, checked at Crossref.
- inside GWOSC's `run_segment("O3b")`, which is [1256655618, 1269363618];
- excluding by overlap (|Δt| < 4096 s) every GPS the repo has read;
- 24 picked evenly spaced (`np.linspace`).

**What the repo has read in O3b (checked before the count):**
- All 15 branches, tracked text, integers in [1.256e9, 1.27e9]: zero.
- The working tree, including ignored data dirs: zero GPS file names. One false hit, float digits.
- Strain read ±32 s around **GW200129_065458** and **GW200224_222234** (ringdown arc). The files containing both are
  excluded by the event rule; asserted.
- GW200105, GW200115 and GW200311 appear only as posterior samples or text.
- The device_stream pool and Build C are O3a.
- **Limits:** the phone node's ignored device dir, the retired L4 VM workspace, and sister repos cannot be checked
  from here. The first two are O3a-only by their committed configs.

**Count:** 42 GWTC-3 events in O3b; 1,552 eligible files; 1,551 after repo exclusion (one file adjacent to a
ringdown-read event).

**The 24 GPS** (each starts a 4096-s file):

| # | GPS | # | GPS | # | GPS | # | GPS |
|---|---|---|---|---|---|---|---|
| 1 | 1256665088 | 7 | 1260326912 | 13 | 1263820800 | 19 | 1267007488 |
| 2 | 1257435136 | 8 | 1260945408 | 14 | 1264361472 | 20 | 1267421184 |
| 3 | 1258115072 | 9 | 1261449216 | 15 | 1264832512 | 21 | 1267871744 |
| 4 | 1258643456 | 10 | 1261801472 | 16 | 1265418240 | 22 | 1268391936 |
| 5 | 1259163648 | 11 | 1262358528 | 17 | 1266020352 | 23 | 1268875264 |
| 6 | 1259843584 | 12 | 1263087616 | 18 | 1266499584 | 24 | 1269358592 |

**Reproduce:** `python benchmark/fresh_select_o3b.py` (write-once). Its inputs are all committed, including
`data/triple_segs.json`, which is force-added in this commit because `data/` is git-ignored.

**Sealing is procedural, not cryptographic.** It rests on commit order and recorded hashes:
- **No O3b strain is fetched until:** this registration is on main, and both §3 re-validations have passed and their
  results are committed to main.
- At fetch, every file is hashed, and **the SHA-256 manifest of the 48 files is committed before any Y0, Y1 or S2
  step.**
- No plot, statistic or spectrum of O3b strain is computed before that manifest commit.
- **Fresh-injection seed:** derived as `int(h[:8], 16)`, where `h` is the commit hash of the step that locks p (the
  commit recording both §3 re-validations as passed). Not the pre-known 20261127. Generator and distribution are
  frozen.

**Caveat, carried into the verdict label and any write-up:** R_fresh tests the method on unseen data from a different
noise era (O3b). It is **not an O3a replication** of the tuning-set result.

## 2. Method changes from the frozen plan

**C-A. fg injections are scored on the FULL path.**
- Each fg injection is added to raw strain and conditioned from scratch: its own gates (`detect_loud_glitches`), its
  own PSD (`lowmem_psd.estimate_psd`) and its own v (`calc_filt_psd_variation`, `coh2t.V_ARGS`).
- It is then scored by the unchanged engine. This is `coh2t_k2diag.py`'s V4 path (6470eeb).
- **Why:** the K2 diagnosis measured the linearity shortcut reading ρ̂ high by up to 3.1 % on loud signals.
- **V4 parity check (a gate):** the production full path must reproduce `coh2t_k2diag.py` V4 on a reference
  injection, inj 755 on the tuning set, to ≤ 1e-6 relative on ρ̂_net, χ²_r(H1) and χ²_r(L1) at every p. It is run
  before the fresh stage.

**C-B. K2 is reported, not a gate.**
- It is run on the fresh set: 15 injections, the registered stratification, the completion rule of
  `stepT_k2_diagnosis.md`.
- **Reported with a stated bound:** the shortcut-against-full ρ̂_net bias for caught fresh injections near the
  threshold (ρ_opt ≤ 25) is expected at ≤ 1 %. It is reported whether it holds or not.

**C-C. F1 (wrong-template nulls) runs on BOTH paths** (Neon 1).
- The full path is the less strict must-fail path, so F1 must pass on the shortcut AND on the full path, each against
  the frozen bar.
- **Self-gating counts against the null.** A wrong-template injection that creates a gate absent from the same
  uninjected noise, in either detector, within its scoring window, is counted as a pass of the null. It adds to
  `passes` in passes ≤ x*.
  - "Absent from the uninjected noise" is decided by running the same segment through the same gate detector without
    the injection: the segment's committed noise gate list (`state/realbg/gates_<det>_<gps>.json`, or the fresh-set
    equivalent written at step 6 from the same code), against the injected strain's gate list.

**C-D. F2 decoys stay on the shortcut,** the stricter must-fail path (§2 of rev 1). The C6 amplitude rule is unchanged.

**C-D, amendment A1 (2026-12-01; approved by the Bridge as drafted at aa1fb25, plus one reported number; revised as A1.2 after the cost pilot, the Bridge's ruling; the Bridge's control-gate rule; before the step-4 commit, no O3b data, no F2
number on any path under T2). F2 runs on BOTH paths.**
- **The rule it applies** (the Bridge, from tabula §215b): every pass/fail gate the target is read under also runs in
  each control's runner, with the same code and thresholds, or it is listed as target-only with a reason.
- **Why C-D fails that rule.** Under C-A the target (fg injections) is read on the full path: each injection gets
  its own gates, PSD and v. C-D kept F2 on the shortcut only, on the grounds that the shortcut is the stricter
  must-fail path.
  - The only measurement behind "stricter" is K2: the shortcut reads ρ̂ 1–3 % high on **true-template**
    injections.
  - It was never measured on decoys. Families (ii) glitch trains and (iii) power drifts are exactly what the full
    path's per-injection gating, PSD and v react to, so the direction for decoys is unknown.
  - This is the same reason F1 was moved to both paths (C-C).
- **The design.**
  - The same 600 decoys run on both paths: the same families, times, seeds, waveforms and C6 amplitudes. Amplitudes
    are set once by the unchanged C6 rule, and the identical raw decoy is used on both paths, so the comparison is
    paired.
  - *Shortcut:* as registered (C-D).
  - *Full path:* as C-A. The decoy is added to raw strain, and the segment is conditioned from scratch
    (`detect_loud_glitches`, `lowmem_psd.estimate_psd`, `calc_filt_psd_variation` with `coh2t.V_ARGS`), then
    scored by the unchanged engine. This is the same code as the fg full path.
  - *Scoring on the full path (revision A1.2, the Bridge's ruling 2026-12-01, after the cost pilot):* each decoy
    is scored **exactly as the target is**: its own gates, its full-path score, the same threshold. There is no
    special count for self-created gates. A decoy that is partly gated, but whose remainder still crosses the
    threshold, is a pass.
    - *Reported, not gates:* per family, the conservative count (a self-created gate in the snippet counts as a
      pass), and the self-gate rate. A self-created gate is a gate in the decoy's own list inside its 512-s snippet,
      widened by 0.5 s, with no gate of the segment's uninjected noise list within 0.5 s of it.
    - **F1 keeps its conservative rule (C-C).** Real-looking injections did not self-gate in the pilot (fg 0 of 3).
    - **Disclosure: this rule was changed AFTER the cost pilot's log showed self-gate counts.** The pilot ran 12
      tuning-set candidates (3 each of dec_sg, dec_train, dec_drift, fg) on the full path, at 8525771. Its outputs
      were deleted unread, and no F2 score on either path was read. The log line per candidate printed the
      self-gate count: dec_sg 3 of 3 self-gated (one gate per detector each), dec_train 3 of 3 (2–7 per detector),
      dec_drift 0 of 3, fg 0 of 3.
    - **Why the rule changed.** C6 scales each decoy until its decoy-only plain value equals the median caught
      signal's. Sine-Gaussians barely match chirp templates, so the scales are huge. Step T's shortcut outputs
      give: dec_sg median 2,027× unit, 45 % above 10⁴×, up to ~10¹⁰×; dec_train median 39×; 98 % of both above 10×.
      In raw strain these are enormous transients, which PyCBC autogating removes. Under the conservative rule, F2
      (i) and (ii) would fail by construction, near 100 %, on any data. A must-fail control that cannot pass
      certifies nothing. The earlier text (6d2e798) counted a self-created gate as a pass. It is superseded and
      kept in git.
  - **Which path binds for which family (stated so a pass is not over-read):**
    - **(i) and (ii): the SHORTCUT is the binding, stricter test, now shown by mechanism.** On the shortcut these
      decoys are gated only with the noise's gates, so their full loudness reaches the filter. On the full path,
      gating removes them. A full-path (i)/(ii) pass is therefore expected and is **NOT strong evidence**.
    - **(iii): the FULL path is the binding test.** Only there are the PSD and v recomputed from the drifted strain.
- **The bar.** Each family passes at ≤ 2 % on EACH path, under the primary statistic (χ² + v). Family (iii) is also
  reported without v on both paths. That figure is not a gate.
- **The (iii)-without-v line on the full path is the FIRST test of v on drifts** (the Bridge's ruling, 2026-12-01).
  On the shortcut every decoy's v comes from the uninjected noise, so v never saw the drift. Step T's 0.0 / 0.0 tested
  nothing about v.
  - **Expected direction, stated before any data:** on the full path, v is computed from the drifted strain, so
    the pass fraction WITHOUT v is ≥ the pass fraction WITH v.
  - **Most likely outcome:** both are 0, as on the shortcut. The drift stays below threshold either way, and the
    line is then uninformative about v. It will be reported as uninformative, not as v working.
  - A strict excess without v is what would show v rejecting drifts. A pass fraction with v that EXCEEDS the one
    without v contradicts the expected direction and is reported as such.
- **Drift-plant sweep (reported, not a gate; the Bridge's suggestion, approved 2026-12-01, fixed before any data).**
  The registered drift range (a = 0.10–0.30) may leave the (iii)-without-v line at 0, and a line that cannot come out
  non-zero cannot test v. So:
  - amplitudes a ∈ {0.3, 0.6, 1.2, 2.4, 4.8};
  - 50 drift decoys per amplitude: the first 50 dec_drift candidates by n, with their own times and durations;
    only a changes;
  - full path, scored as the target is, with v and without v, against the same threshold.
  - **Expected, before data:** the pass fraction without v rises with a. At each a, with v ≤ without v.
  - **Reading:** "v working on drifts" = the with-v fraction clearly below the without-v fraction at the amplitudes
    where without v ≥ 10 %. If without v stays 0 even at a = 4.8, the sweep is **uninformative** and is reported that
    way. A with-v fraction above the without-v one contradicts the expected direction and is reported as such.
  - Cost: ≈ 1.1 h (pilot: 16.2 s per candidate).
- **How a disagreement between the paths is read, fixed now:**
  - F2 passes only if all three families pass on both paths.
  - Shortcut passes, full path fails: **F2 FAILS (T2 NOT PASSED).** The target is read on the full path, so the full
    path binds.
  - Shortcut fails, full path passes: **F2 also FAILS.** Both paths are required, and no path is chosen after the
    data, as with F1. The shortcut stays registered for comparability with step T.
  - Reported, not a gate: per family, the paired count of decoys passing on one path only (shortcut-only,
    full-only). Diagnosis of any failure is reported, never used to rescue it.
- **Cost, measured (tuning-set pilot, 12 candidates, 2026-12-01):** 16.2 s wall per candidate (prep 12.5–15.0 s for
  both detectors, engine 0.3–1.5 s). That is ≈ 2.7 h for the 600 decoys and ≈ 1.1 h for the drift sweep. Peak group
  footprint was 5.58 GB (engine ~2.1 GB plus a pycbc child). The per-box MPS cache release is added and the peak
  re-measured before any real run.
- **Code:** written after K1 ends, when the pbh code freeze lifts. It is committed and named by hash at or before the
  step-4 commit (§4).
- **Prediction, sealed with this amendment (the §8 seals are unchanged; this is an added gate):** P(F2 passes on
  the full path | it passes on the shortcut) ≈ 0.85. The likeliest failure is family (ii), through self-gating
  under the conservative rule.
  - *That prediction was made under the superseded conservative rule and is kept as written.* **Under A1.2 (made
    after seeing the pilot's self-gate counts, so not blind to them):** P(full-path (i) and (ii) pass) ≈ 0.95.
    P(full-path (iii) passes) ≈ 0.9. P(F2 passes on the full path | it passes on the shortcut) ≈ 0.85. The
    likeliest full-path failure is now (iii).

**C-E. One configuration: L_max = 128, p = 16, fixed now** (§3.3). The other two p values are reported as ablations
and are never chosen.

**C-F. Post-result control redesigns** (accepted by the Bridge, 2026-11-30). **Both are labelled POST-RESULT:**
- **K1, matched times.** The independent MC takes each sample at a twin candidate's own (box, H1/L1 pairing,
  i_c) instead of a random time. Everything else is as C10/C21/C22: FIR generator, 8 realisations × 12,500 = 100,000
  maxima, independent seeds, the same bars (±15 % at 10⁻², factor 2 at the 20-event depth), and the same statistic
  (χ² + v).
  - Why: diagnosis K1-D1. Both sides are scored with the real data's v, so random MC times carry a different v
    distribution from the twin's Y1-candidate times.
- **C11(a), true lag.** The on-grid control is evaluated at the injected template and its TRUE lag, not at the noisy
  peak. Same 200 injections; same bar, |mean χ² − 2(p − 1)| ≤ 3·SE.
  - Why: diagnosis C-D1. Noise χ² at the selected peaks is 0.79–0.91 of 2(p − 1), so a peak-measured control cannot
    sit at the noise mean.
  - **The peak-lag version stays as a reported check.**
- Not adopted: gating K1 on χ² only (v = 1). It is computable from stored data, and it would pass p8 and p16, but it
  would be chosen after seeing that. It is reported only.

**C-G. Unchanged:** stage 1 (Y1, r₁ = one per minute), the engine, grids, χ², v, the threshold and background
constructions, the bootstrap, N1, F1's bar, F2's bars, P1's bars, and the C12 gate with float64 arbitration.

## 3. Tuning-set work: done, and the one-shot re-validations

**Done and committed (5d8404d):**
- **K1-D1:** clause-1 ratio for plain ρ 1.041; χ² only 1.164 / 1.132 / 1.106; primary 1.329 / 1.314 / 1.147
  (p4 / p8 / p16). The excess enters mostly with v.
- **K1-D2:** the MC's χ²_r runs above the twin's by 0.4–0.9 % in H1 and ≤ 0.4 % in L1.
- **C-D1:** noise χ² at the peak is 0.79 / 0.86 / 0.91 of 2(p − 1).

### 3.1 C11 true-lag gate: plant first, then one validation (new code)

- **Noise-free sizing check, run before the plant** (the Bridge). Compute the plant injections' χ² at the true lag with
  ZERO noise.
  - **The mean excess must be 3.0 within 2 %.** That value is fixed by the construction, not tuned.
  - **This check can fail:** any normalisation error, such as a factor-2 complex-against-real dof convention, shows as
    a ratio ≠ 1. A factor-2 slip would give 1.5, about 2.7·SE, under the 3·SE bar, and would make "plant not caught"
    falsely read as "gate broken".
  - If it is off, that is a sizing bug: fix the sizing, record it, and re-run this check only.
  - **The noisy plant runs once, after this check passes,** and its result is binding as written below.
- **Must-fail plant, run first after the sizing check.** Plant a χ² excess at the true lag: on-grid injections whose signal carries a
  per-band amplitude perturbation, **sized per injection from its own ρ_opt so that each injection's expected χ²
  excess is 3.0** (Neon 11). The expected mean is then 30 + 3 = 33 at p16, with no dependence on a few loud
  injections.
  - The perturbation: band j's amplitude is scaled by (1 + a·s_j), with a fixed zero-sum sign pattern s_j = ±1
    (alternating). a is solved from the Allen relation, excess = p·Σ_j|d_j|² = 3.0 at the injection's ρ_opt.
  - Its bar: the true-lag gate must FAIL it.
  - **Prediction:** it fails at ≥ 4·SE. The measured mean excess against the planted 3.0 is recorded.
  - If the plant is NOT caught, the gate is broken: STOP, record it, no fix within T2.
- **Validation, once:** 200 on-grid twin injections, H1 and L1, at p16, against the bar.
  - **Prediction:** the mean is 30 within 3·SE in both detectors.
  - Failure: **STOP**, T2 not started; no fallback p.

### 3.2 K1 matched-time MC: pilot, then one full run

- **The pilot** is one realisation, 12,500 samples, run for cost and memory only. It is **not read against the
  prediction.** Its outputs are not opened for the ratio; only its timing and footprint are logged.
- **Pilot seed, fixed now (corrected by the erratum below):** its own throwaway realisation index, r = 98.
  **The pilot is NOT reused as one of the 8,** and its outputs are deleted after the timing is logged.
- **Pre-result erratum (2026-11-30, before the pilot or any matched-time K1 number; the Bridge's ruling (ii)).**
  - This section first read, verbatim: "Pilot seed, fixed now: its own throwaway realisation index, r = 98, with lal
    seed 7,000,000 + 1,000·98 + 2·segment + detector. Realisation 99 stays reserved for the pre-check, and the gate's
    8 realisations use r = 0–7."
  - **That formula was wrong.** It is C10's old pycbc formula. Since C21/C22 the K1 generator is the FIR generator,
    seeded by numpy SeedSequence **[SEED, 22, r, segment, detector]** (`coh2t_drive.k1_series`).
  - Under that formula, r = 0–7 are exactly the FIR noise series step T's K1 used (`range(N_REAL)`). The
    re-validation would then re-read the noise behind the known failure (1.147), with only the sampling times
    changed.
  - **New indices:** **gate r = 10–17** (unused); pilot **r = 98**; pre-check **r = 99**. They are fixed in
    `coh2t_k1mt.py` as a constant, asserted disjoint from {0..7, 98, 99}, with the pilot not among them.
  - **The sampler** that picks each realisation's twin times uses seed family [SEED, 23, r] with the same r. Its
    collision with the registered families is checked in code.
- **Pre-result erratum 2 (2026-11-30; the Bridge's ruling F4 after Neon's read; no K1 number exists). The
  matched-time design is REPLACED by "v by assignment".**
  - **Why the matched-time design is dropped.**
    - *Infeasible.* The pilot's plan step stopped on its own assert, "only 3158 non-overlapping twin times for
      realisation 98", against the 12,500 needed. With 32 × 3,125 the capacity would fit (min 3,158, median 3,192,
      `k1mt_capacity.json`).
    - *Unbalanced.* The balance check FAILED. Pooled pick/pool v p99 ratio: **0.117 (H1), 0.098 (L1)**; medians
      0.997 / 0.999. The high-Mc tercile share is 0.16 against 0.33 (`k1mt_balance.json`).
    - *Cause, measured (`k1mt_cluster.json`).* 62 % (H1) and 64 % (L1) of the 35,482 twin candidates sit in
      clusters of ≥ 10 chained within 4 s, with up to 96 in one 4-s window. C10's 4-s independence rule has to thin
      exactly those high-v clusters, so a time-matched MC cannot reproduce the twin's v regime.
    - This was my design error: I did not check capacity or balance when I wrote C-F.
  - **F4, defined.** Sampling is step T's REGISTERED K1-(A) (C10/C21/C22), unchanged: FIR noise, random independent
    4-s slots of each sample's own (box, H1 segment i, L1 segment iL), the driver's own run() with C12, 8 × 12,500
    at fresh **r = 10–17**, pilot **r = 98**. Two changes:
    - *Balanced assignment (Neon).* The 100,000 samples cycle through a seeded permutation of the 35,482 valid twin
      candidates, family [SEED, 24] (pilot [SEED, 24, 98]). Each twin is used ⌊100,000/35,482⌋ = 2 or 3 times, and
      each sample takes its twin's box, k, i and iL. Slots use family [SEED, 25, r]. Both new families are asserted
      against SEED_FAMILIES. Slot exhaustions are counted, and any (i, iL) that runs out stops the plan and is
      reported.
    - *v by assignment.* In the reduction, each sample's v is read at its TWIN's time: its anchor times shifted by
      twin_i_c − i_c. The twin is Gaussian from the whole-segment PSD (`twin_snippet`), so raw ρ and χ² are
      independent of v in both the twin and this MC. The joint (v, raw) distribution is therefore matched, not
      just the marginal, up to the generator difference.
  - **Balance check under F4, before the pilot, with a must-fail plant** (`coh2t_k1mt.py balance`; no noise):
    - the same bar: |median ratio − 1| ≤ 0.005 and |p99 ratio − 1| ≤ 0.02, pooled, per detector;
    - the plant is the same samples' v at their OWN slots (step T's C10 reading), and it **must fail the bar**;
    - if F4 fails, or the plant passes, or any slot is exhausted: STOP and report.
  - **What the tuning-set K1 is (the Bridge).** It stays a **binding implementation pre-check**: failure means STOP,
    as registered. It is NOT validation evidence, because its outcome is largely predictable from the χ²-only value
    (1.106 at p16). The validation claim rests on the fresh O3b K1 gate (§4, §6 step 6c).
  - **Reported next to it, non-gating, on the tuning set and the fresh set:** χ²-only (v = 1) clause 1, so the
    generator bias can be told apart from v effects.
  - **Sealed prediction (F4, p16):** clause 1 ≈ **1.10, sd 0.06, 80 % [1.03, 1.18], P(pass) ≈ 0.75–0.8.**
    - For the record, F5 (step T's design rerun on fresh draws) was assessed at about a coin flip (tuning 1.147
      against a ratio sd of ≈ 0.06), and rejected as a control with a diagnosed confound.
  - **Premortem additions.**
    - *Generator residual.* The χ²-only excess is already +10.6 % at p16, close to the 15 % edge. That points to a real
      FIR-against-FFT generator difference. The two named candidates are the band-edge clamp in `k1_series`
      (ps[:k40], ps[k1024:]) and the 64-s Tukey FIR truncation, against `twin_snippet`'s full-grid FFT.
    - *C11's H1 true-lag deficit.* The twin's H1 χ² is 28.81 (≈ 4 % low, z −2.08). If it is real, the twin's ρ̂ is
      penalised less, its 1e-2 threshold sits higher, and MC survival there sits lower. That pulls clause 1
      **down**, by a few percent, partly cancelling the FIR's slightly higher χ².
  - **Cost:** as registered, ≈ 25–37 h (8 realisations of step T's design, measured 3.0–5.0 h each), plus the pilot.
    The value gate applies: the pilot's measured time and the projection go to the Bridge, and anything over 72 h
    goes to Sumit.
- **Pre-result erratum 3 (2026-11-30; the Bridge's ruling; no noise generated, no K1 number exists).**
  - *Why:* under erratum 2's balanced assignment at 8 × 12,500, **1,673 samples found no free 4-s slot**
    (`k1mt_f4_balance.json`). The busiest L1 segment holds 9.0 % of all twin candidates, so it needed ≈ 1,125 slots
    per realisation against 923.
  - *Dry run* (no noise; `t2_checks/k1mt_exhaust.py`, `k1mt_exhaust.txt`): exhaustions are 1,673 / 660 / 45 / 0 /
    0 at R = 8 / 9 / 10 / 11 / 12.
  - *Rule, set before any noise:* the smallest R with 0 exhaustions, plus one for margin.
  - **The result: R = 12 realisations × 8,334 = 100,008 samples** (8 more than N_MC, from rounding up). Fresh
    **r = 10–21**, disjoint from 0–7, 98 and 99. The pilot r = 98 runs at 8,334. The pre-check r = 99 stays
    reserved. The busiest L1 segment then fills ≈ 81 % of its slots.
  - The balance check and its plant are re-run on r = 10–21 before the pilot, under the same bar and STOP rule, and
    must show 0 exhaustions.
  - The statistic, the bars and the sealed prediction are unchanged. Cost estimate: ≈ 28–42 h; the pilot measures
    it.
- **Then the full 12 realisations, once.** The gate is the registered K1 at p16: clause 1 within ±15 % at 10⁻²; the
  depth ratio in [0.5, 2] at the 20-event level; Allen off-grid as committed.
  - **Prediction:** clause 1 ≈ 1.11 (the χ²-only value at p16), 80 % interval [1.03, 1.19]; P(pass) ≈ 0.75.
  - Failure: **STOP**, T2 not started.
- **Outside view.** Matching the MC's sampling to the twin removes differences that come from WHERE the samples sit
  (here v, and any other time-local real-data input). It cannot remove differences in the noise generators
  themselves. A matched design usually moves the ratio most of the way to what the generator-only comparison shows,
  here the χ²-only 1.11. It rarely moves it all the way, because what is matched (time) and what is left (the
  generator) interact through the tail.
- **Premortem: why it could fail even with a correct design.**
  - The generator χ² residual (K1-D2) plus the tail's steepness may leave p16 above 1.15. The χ²-only value 1.106
    sits 0.044 under the bar, with a ratio sd of ≈ 0.06 at N = 100,000. That alone gives P(fail) ≈ 0.25.
  - Matched times also concentrate samples on fewer distinct (segment, time) slots, which raises within-realisation
    correlation.
  - A seed or slot-allocation bug could reuse twin noise. The run must assert seed independence (C22).

### 3.3 p = 16, fixed now, and what is known

- **Rule, from rev 1 (committed before the diagnoses):** the most-resolving p at which every tuning-set control
  passes. T2 fixes **p = 16** and requires it to pass ALL frozen tuning-set controls, under the §2 C-F redesigns:
  K1, Allen off-grid, C11 (true lag), P1, F1, F2, N1 and C12.
- **If p16 fails any of them, STOP.** No fallback to p8 or p4.
- **What is known at p16 from the tuning set, stated rather than claimed to be uninformative:**
  - R_tune 1.826 with CI90 [1.583, 2.167], identical in R to p4 and p8; its CI_lo is the lowest of the three.
  - K1 clause 1 was 1.147 under the defective design, 0.003 inside the bar.
  - The depth ratio is 0.986.
  - F1, F2 and P1 pass.
  - C11(a) at peak lag fails at H1. Allen off-grid passes.
  - N1 passes.
  - C12: one main-pass arbitration (bg box 1452), cleared in float64.

## 4. Gates on the fresh set: all must pass, or no verdict (p16, L128)

Code is pinned to the commit where each file last changed. **All new T2 code is frozen before the fetch** (Neon 12):
- that is: the C11 true-lag control, the matched-time K1 (including its fresh-set driver), the V4 parity check, F1 on
  the full path, the full-path fg scoring, and anything else step 6 runs;
- each piece is committed and named by hash at or before the step-4 commit;
- **nothing new is written after step 6 begins.** A bug found then is a STOP under §7, not a patch.

| Gate | Bar | Code (commit) |
|---|---|---|
| K1 clause 1 (matched times) | MC/twin survival at the twin's 10⁻² within ±15 % | reducer `coh2t_reduce.py` (3f3a60e) + matched-time MC (new; frozen by hash at step 4 (§6)) |
| K1 depth | 0.5 ≤ twin/MC at the 20-event MC level ≤ 2 | as above |
| Allen off-grid | mean χ² ≤ mean bound + 3·SE, per detector | `coh2t_reduce.allen` (3f3a60e), driver (a63cb26) |
| C11 true lag | \|mean χ² − 30\| ≤ 3·SE, H1 and L1 | new; frozen by hash at step 4 (§6) |
| C11 peak lag | reported only | `coh2t_reduce.allen` (3f3a60e) |
| C11 must-fail (allen_fail) | mean χ² > nominal + 3·SE at p16 | as above |
| V4 parity | ≤ 1e-6 relative to `coh2t_k2diag.py` V4 (6470eeb) on the reference injection | new; frozen by hash at step 4 (§6) |
| F1 nulls | passes ≤ x*, Binomial(n, 1/1440) at 0.01 | `coh2t_reduce.evaluate_config` (3f3a60e) |
| F1 wrong-template, BOTH paths | the same bar on each; a self-created gate in the scoring window adds to `passes` | as above + full path (new) |
| F2 (i), (ii), (iii), BOTH paths (A1) | each pass fraction ≤ 2 % on each path; full path scored as the target is (A1.2; the conservative self-gate count reported); (iii) also reported without v | as above + full path (new; frozen by hash at step 4 (§6)) |
| P1 | median ρ̂/ρ_opt ≥ 0.90 per q stratum; ≥ 90 % of ρ_opt ≥ 15 pass the twin threshold; 11–14 band reported | as above |
| N1 | float32/float64 match ≥ 0.9999 | `coh2t_drive.n1` (a63cb26) |
| C12 | every box closure ≤ 3·10⁻⁴, or float64-arbitrated below it (§7) | `coh2t_drive` CLOSURE_MAX (a63cb26) |
| K2 | report only, with the ≤ 1 % near-threshold bound | `coh2t_k2diag.py` (6470eeb) |

## 5. Verdict (fresh O3b set, f = 1/day)

- **R_fresh** = cascade sensitive chirp distance / Y1-alone distance. **Both the numerator and the baseline are
  computed on the same 24 O3b segments and the same fresh injections.**
- Segment-block bootstrap, 2,000 resamples, both thresholds re-estimated.
- **Bands (frozen):**
  - **SURVIVES (O3b out-of-era test; not an O3a replication):** R ≥ 1.10 and CI_lo > 1.00.
  - **DIES (O3b out-of-era test):** R < 1.00, or CI_hi < 1.10.
  - **INCONCLUSIVE (O3b out-of-era test):** otherwise.
- **One configuration, so there is no fresh-set selection factor.** p16 was chosen on tuning-set information (§3.3).

## 6. Step order, each committed before the next begins

1. The confirming read; this registration committed to main.
2. C11 true-lag code → plant (must fail) → validation, once. Committed.
3. K1 matched-time code → pilot (cost only) → full 8 realisations, once. Committed. The V4 parity check is also run
   and committed here.
4. **The commit recording 2 and 3 as passed locks p16, fixes the injection seed (§1), and names by hash every piece
   of new T2 code that step 6 will run (§4). Nothing new is written after this point.** If either fails: STOP,
   committed as "T2 not started".
5. Sumit's go on the fresh stage, via the Bridge (cost over 3 days).
6. O3b fetch; the SHA-256 manifest committed. Then, in this order:
   - (a) Y1-bg (stage-1 background candidates);
   - (b) S2 on the background side: bg, the twin and the Allen families (F2 decoys moved to (d) by A2);
   - (c) the fresh matched-time K1. It needs only the twin and background side (twin candidate times and their v),
     no foreground. Its result is committed;
   - (d) THEN Y0, Y1-fg and S2 on the foreground side: fg on the full path, F1 on both paths, P1, and K2 as a report;
     then the C6 calibration, then the F2 decoys on both paths and the drift-plant sweep (A1, A2).
7. **Unblinding order (Neon 8):** every non-verdict gate (K1, Allen, C11 true and peak, F1 both paths, F2 both paths, N1, P1,
   C12, V4 parity) is computed and committed BEFORE R_fresh or the §5 verdict is computed.
8. R_fresh, the bootstrap and the verdict; then the grading of §8.

**Amendment A2 (2026-12-01; the Bridge's ruling (A); before the step-4 commit; no fresh data exists, and there is
no F2 number on any fresh data). The F2 decoys move from 6(b) to 6(d).**
- **Why, and why it is forced:** C6 is unchanged in T2. It sets the decoy amplitude target to the median
  signal-only plain value of the caught fg injections. The code enforces that order: `coh2t_drive.calib` asserts
  "run fg, then calib, before dec_sg / dec_train". So the decoys cannot run before the fg pass without changing
  C6. As written, 6(b) conflicted with C6. The move is mechanical, not driven by any result.
- **What the decoys depend on is injection recovery, not the search observation.** The C6 target is a statistic of
  injected signals' own recovered values (their signal-only plain network value), computed before any threshold or
  any R. It contains no background-versus-foreground comparison and no R_fresh. So nothing about the result can leak
  into a control's design.
- **Unchanged:**
  - K1 (6c) still precedes any foreground step, and its result is committed before 6(d) begins.
  - Every gate is still computed and committed before R_fresh or the verdict (§6 step 7).
  - The bars, the statistic and C6 itself.
- **Plan construction follows from this.** The fresh plan is built in two append-only phases:
  - `plan_bg`: bg, twin and the Allen families, before Y1-fg exists;
  - `plan_fg`: fg, null, wrong, then the decoys.
  - The bg-side records are asserted byte-identical before and after the fg append. A deliberately reordered
    append is planted, and it must trip the assert.
- **Rejected (B):** freezing the C6 target at step T's tuning value would put a tuning-derived constant on O3b noise,
  which is exactly what C6 avoids.

**Amendment A3 (2026-12-01; the Bridge's rulings on the fresh-set code; before the step-4 commit; no fresh data
exists). Four points the single-pass tuning code left implicit, fixed now.**
1. **Fresh K1 sizing: erratum 3's own rule, applied to the fresh plan.**
   - The tuning R = 12 was the smallest R with 0 slot exhaustions on the TUNING twin candidates, plus one.
   - On O3b, before any fresh K1 noise, the same no-noise dry run (`t2_checks/k1mt_exhaust.py`) runs on the fresh
     plan. The fresh R is the smallest R with 0 exhaustions, plus one. Samples per realisation are
     ⌈100,000 / R⌉, so N_MC ≥ 100,000.
   - The per-R table is committed before any fresh K1 noise.
   - **It uses candidate COUNTS per segment only:** bg side, no statistic, no fg.
   - The bars, N_MC ≈ 100,000 and the statistic are unchanged.
2. **Fresh K1 seed indices: r = 30 .. 29 + R**, disjoint from every index used so far: 0–7 (step T), 10–21 (the
   tuning gate), 98 (pilot) and 99 (pre-check). This is asserted in code. Independent draws, not reused white noise
   coloured by different PSDs.
3. **Y1's T_REF on O3b.** Y1 projects its templates at a fixed reference time defined as "the first test
   segment", so on O3b it is fresh test[0] = 1256665088. This follows Y1's own definition: a constant phase and
   amplitude per template, with no data involved. Noted so it is on the record, not silent.
4. **Two-phase stage 1.**
   - Y1's `submit` and realbg's `caught` need the fg pass, but 6(a)–(c) run before any fg. So `submit_bg` and
     `caught_bg` write the bg part only.
   - The full `submit` / `caught` later assert that their bg part is byte-identical to the bg-phase output.
   - A planted mismatch must trip that assert. This is the same pattern as `plan_bg` / `plan_fg` (A2).

**Amendment A4 (2026-12-01; the Bridge's approval; found by the stub dry run before the step-4 commit; no fresh data
exists). A latent fault in step T's frozen plan code, fixed assert-only.**
- **The fault.** `coh2t_drive.plan` asserted `len(re-derived bg candidates) == caught.n1`.
  - caught.json's n1 is a POSITION: `thr1 = bg[n1]`, with the slides' stats sorted loudest first. Its candidates are
    the triggers strictly ABOVE thr1.
  - Y1 writes its stats to 5 decimals, and at the tuning threshold there are ~1.34 triggers per 1e-5 step. A tie at
    position n1 is therefore likely on any new data. caught then selects n1 − 1, and the assert fails even though
    caught and the plan agree.
- **The tuning set passed by luck:** bg[n1−1] = 10.64850 against bg[n1] = 10.64849, one rounding step apart.
- **What the stub showed:** 48 distinct synthetic series; re-derived 39,320 against n1 = 39,321.
- **Clustering ruled out first.** On the tuning set, `evaluate.cluster` drops 0 of 1,658,960 Y1 triggers. The
  minimum Y1 trigger spacing is 1.0003 s, and by construction it cannot fall below 1.000244 s.
- **Consequence had it reached O3b:** 6(b) would have aborted, which §7 makes "T2 NOT PASSED", for a bookkeeping
  reason.
- **The fix (assert-only):** `bg_count_ok`. The re-derived count must equal the number caught itself selected, which
  must be ≤ n1. The exact per-(slide, segment) agreement check that follows is unchanged. No candidate, threshold or
  statistic changes. **The tuning plan.json regenerated with the fix is byte-identical.**
- **Plants** (`tools/t2_n1_test.py`):
  - (i) a tie at n1: the old assert fails and the new check passes;
  - (ii) one candidate missing from the re-derived set: the new check still fails;
  - (ii′) one extra re-derived candidate: it fails;
  - (iii) no tie: both pass.
- **Other threshold-by-position uses in step-6 code**, checked:
  - `weighted_threshold` (cascade, twin and Y1 thresholds) and realbg's reported Y1 thresholds take a position and
    compare with `>`. A tie only makes them conservative, never asserts a count, and is covered by
    coh2t_reduce's self-test.
  - K1's depth level (`np.sort(mc)[::-1][19]`) works on unrounded float64 scores, where ties are negligible. No
    other count assert exists.

## 7. Terminal rules, fixed now

- **Burned once fetched:** once O3b strain is fetched, those 24 GPS are used. No redraw of O3b segments under T2.
- **Any fresh gate failure, or any unrecoverable abort, is committed as "T2 NOT PASSED",** with the failing item and
  its numbers. No retry.
- **A C12 box-boundary stop** means a box whose float32 closure exceeds 3·10⁻⁴ is recomputed in float64 (C12a).
  - If float64 clears the bar, the float64 output is the box result and the run continues. It is listed in the
    disclosure.
  - **If float64 also breaches, that is a C12 gate failure: T2 NOT PASSED.** There is no change to the bar or the
    arbitration mid-run.
- A pause by job_guard, a power loss or a checkpoint resume is NOT an abort: resume from the last committed box.

## 8. Predictions (sealed with this commit; graded at the verdict)

- **Gates:** P(the §3 re-validations pass) ≈ 0.65 (C11 true lag 0.9 × K1 matched 0.75).
- **Given that, P(all fresh gates pass) ≈ 0.6.** The likeliest fresh failure is K1 again, then F1 on the full path.
- **R_fresh at p16:** point **1.70**, 80 % interval **[1.25, 1.92]**.
  - The tuning value is 1.826 against a ceiling of 1.89. O3b's different noise should cost some of it; the
    cascade's ceiling at one per minute is its hard upper bound.
- **P(SURVIVES | all gates pass) ≈ 0.85. Overall P(SURVIVES) ≈ 0.33.**
- Step T's sealed predictions were graded before these were written (`stepT_seals.md` §4, 64fdd1c and f3d0b13).

## 9. What T2 cannot tell us

- It tests one configuration (L128, p16) on **one fresh O3b realisation**.
- It is not an O3a replication.
- It says nothing about L384, other eras, spins or eccentricity.
- K2's shortcut bias is measured and reported, but under C-A it no longer enters the statistic.

## Amendment A5 (2026-12-01; the Bridge's ruling after the dry-run desk pass; append-only; no O3b data, no F2 number, no full-path wrong-template score read on any data)

**No gate, bar, threshold or x\* changes.** The amendment does two things: it states in advance what each failure
pattern means, and it names two a-priori risks with the numbers known now. A failure there will then be read as
foreseen, not explained afterwards.

### A5.1 What each failure pattern means (fixed now)

**Any failure is "T2 NOT PASSED" (§7).**
- `verdict` refuses, so **no R_fresh is computed**, and there is no SURVIVES / DIES / INCONCLUSIVE.
- A NOT PASSED is never reported as DIES, as evidence for or against the cascade's sensitivity, or as a grade of
  §8's R prediction. §8's gate prediction (P ≈ 0.6) is graded as failed, naming the gate.
- No retry, no re-tuning (§7).

**When several gates fail, all are listed with their numbers, unranked.**

| Failing gate | Means on O3b | Does NOT mean |
|---|---|---|
| **F1 wrong-template, full path, and the ONLY failure** | The full path does not separate wrong-template injections from the cascade's 1/day threshold at the registered margin (passes > x\*, a self-created gate counting as a pass). The second look's template selectivity is insufficient at this threshold on these data. | Anything about R. It is not "the cascade is less sensitive than Y1", and not "it would have survived". |
| F1 wrong-template, shortcut | The same statement for the shortcut scoring | as above |
| F1 nulls | Noise-only injections cross the threshold more often than the 1/1440 rate allows. The threshold's false-alarm calibration fails on these data. Its cause (the twin background, or something the background does not model) is not identified by F1 alone. | — |
| F2 (i)/(ii)/(iii), shortcut | That decoy family crosses at > 2 %. The cascade is vulnerable to that glitch or drift class. For (i) and (ii) this is the binding test (A1.2). | — |
| F2, full path | The same, with full-path conditioning. For (i) and (ii), a full-path failure is the stronger finding, since gating was expected to remove them (A1.2). | — |
| P1 | The full path recovers < 0.90 of ρ_opt in a q stratum, or < 90 % of loud injections pass the twin threshold: a loss of recovered SNR | a false-alarm problem |
| K1 (clause 1 or depth) | The twin background does not reproduce the matched-time MC tail. The cascade threshold is not trustworthy on these data. | — |
| Allen off-grid / C11 true lag / C11 must-fail | The χ² consistency statistic is off its expected distribution, or no longer rejects mismatched signals | — |
| N1 / C12 | A numerical-precision failure (float32 vs float64; closure) | anything physical |

### A5.2 Named a-priori risks (numbers from the tuning set and the dry run, before any O3b data)

- **F1 wrong-template, full path: the likeliest single failure.** This was already §8's second-likeliest, after K1.
  - On the tuning set's SHORTCUT (L128, p16, threshold 62.36), the three highest wrong-template scores are
    **61.64, 60.57 and 58.82 (0.988, 0.971, 0.943 of threshold)**. Three passes fail (x\* = 2 at n = 218).
  - K2 (6470eeb) found full and shortcut ρ̂ within **3.1 %** (score ≈ 6 %) on 15 true-template injections, with the
    shortcut reading high. The wrong-template direction is unmeasured. A ~6 % rise in full-path wrong-template
    scores would put all three over.
  - Self-created gates count as passes. None has been seen on fg or wrong-template runs: 0 of 21 rows (cost pilot fg
    0/3; stub dry run full-path fg 0/9, wrong 0/9).
  - O3b's threshold and wrong-template population differ, so these margins are indicative, not a prediction.
- **F2 on the full path: unmeasured by design (A1.2).** Tuning-shortcut decoy maxima are **dec_sg 0.84,
  dec_train 0.87, dec_drift 0.93** of threshold, all 0 of 200 above it. By mechanism, full-path gating removes (i)
  and (ii), and v acts on (iii). No full-path F2 number has been read on any data.
- **Full-path P1 has a thin margin, but it is not named a risk.** Tuning-shortcut medians are 0.951 and 0.938
  against 0.90; with the 3.1 % K2 shift, the worst case is ≈ 0.909.

### A5.3 One descriptive measurement on the tuning set (the Bridge's ruling, 2026-12-01; stated before measuring)

A1.2's blinding covers F2, not F1 wrong-template. Every gate must be able to PASS, and O3b is one-shot. So before any
O3b data, the full-path wrong-template scores are measured once on the tuning set.
- **The run:** L128, p16; the same 218 wrong-template injections as the shortcut's F1(b); full path; the registered
  code at a named main commit (`coh2t_full.py` last changed at e2068a0). The tuning cascade threshold is 62.36. Passes
  are counted exactly as `t2_verdict.f1_wrong_full` counts them (score above threshold, or a self-created gate).
  Self-gates seen are recorded.
- **DESCRIPTIVE ONLY.** No change to any gate, bar, threshold, x\*, method or code may follow from it. Any such change
  would be a new registration with a new fresh set, not an amendment. The number cannot change the method: the gate,
  threshold and x\* are fixed here, and the method is frozen at step 4.
- **Pre-stated use:**
  - **passes ≤ x\* (2):** A5.2's risk line is updated with the number, and the fresh stage proceeds.
  - **passes > x\* (2):** F1 wrong-template on the full path is EXPECTED to fail on O3b. The fresh launch is HELD.
    The choice goes to Sumit through the Bridge: run as registered, knowing it likely ends NOT PASSED, or stop the
    line here.

### A5.3 result (2026-12-01; appended after the measurement; updates A5.2's first risk line)

Measured once as A5.3 states, at main 7cae9b2 through the launch guard (`coh2t_full.py run wrong`, then `reduce`, then
`tools/t2_f1wrong_tuning.py`); output `results/coh2t/t2/f1wrong_tuning/f1wrong_tuning.json`, write-once.
- **Passes: 1 of 218 (x\* = 2) ⇒ the pre-stated use is "proceed".** No score is above the threshold; the one pass is
  a self-created gate (injection 75448, L1).
- **Full-path top three: 60.18, 59.88 and 58.82 (0.965, 0.960, 0.943 of the 62.36 threshold).** On the shortcut
  they were 61.64, 60.57 and 58.82 (0.988, 0.971, 0.943). Median full/shortcut ratio over the 218 pairs: **0.995**.
  So on these data the full path reads slightly LOWER than the shortcut on wrong templates, not ~6 % higher.
- **Self-gates:** 1 of 218 wrong-template rows (previously 0 of 21 rows seen).
- **What it does not say.** Margins stay thin (the highest score is 3.5 % under threshold; two more passes of either
  kind would fail the gate). O3b's threshold and wrong-template population differ, so this is indicative, not a prediction.
  F1 wrong-template on the full path remains the likeliest single failure. Nothing in §7, A1–A5 or the code changes.

## Amendment A6 (2026-12-02; the Bridge's rulings on the first fresh review; before the step-4 commit; no O3b data exists, no fresh number has been read)

An independent read-only review of the fresh-set code (one Opus reviewer, given the code, plan, acceptance list, A1–A5
and the review packet) found one blocker and several gaps. Each item below is a pre-data change. None changes a gate's
bar, a threshold, x\*, p, L, K, N_BOOT, the segment count or the injection design. All are in code that §4 freezes at
the step-4 commit, which has not been made.

### A6.1 The grid manifest covers every reusable grid (BLOCKER, the reviewer's finding 1)

- **The fault.** In fresh mode `coh2t_drive.grid` reuses any same-named file in the tuning grids directory and checks its
  sha256 against `t2_grid_manifest.json`. N1 calls `grid(tid, 384)` for the lightest valid background box that has a q
  range. On the tuning set that was tid 13, and `L384_tid0013.npz` exists in the tuning grids. The manifest held only
  the 2,927 L128 files, so on O3b the check would raise, about a day into the fg stage. Under §7 that is T2 NOT PASSED.
- **Cause, recorded.** Commit 70f3ecc stated "the 4 L384 files are not used by T2" without a check. The stub could not
  see the fault: its 6-template bank has no tid that names a tuning L384 file.
- **Fix.** A new manifest version, `t2_grid_manifest_v2.json` (v1 kept unchanged), lists the 2,927 L128 and the 4 L384 files (tids 13, 290, 1410, 2489), hashed the same
  way as the L128 ones. The L128 entries are carried over unchanged and asserted equal.
- **Static check (a control that can fail).** Every file `grid()` could reuse must be a manifest entry: the set of
  `L*_tid*.npz` files in the tuning grids directory must be a subset of the manifest's names, and each must hash to its
  entry. A planted miss (a file added to a scratch copy of the directory, not in the manifest) must make the check fail.
- **Pre-flight, at the earliest point the input is known (the Bridge's general rule: any input a later stage needs is
  checked at the earliest point it is known).** N1's tid is chosen from the O3b background plan, which `plan_bg`
  writes at the start of 6(b). Immediately after `plan_bg`, the driver selects N1's tid exactly as `n1` does and resolves
  `grid(tid, 384)`'s source: a reused tuning file must pass `check_grid`; an absent file means `grid()` will build it in
  the fresh tree (the registered reuse-or-build rule) and that is recorded. A reused file that fails the check STOPS the
  stage with the named outcome **"N1 grid not in manifest"**, before any foreground work. The result is written to
  `state/t2_fresh/n1_preflight.json`. A planted miss exercises the STOP.
- **Mechanism, from now on.** A claim that something is "not used" by T2 is backed by the static check, not by prose.

### A6.2 C11 true-lag plant: a missed plant is a STOP (resolves an internal inconsistency between §3.1 and §4 in favour of §3.1)

- §3.1 says: "If the plant is NOT caught, the gate is broken: STOP, record it, no fix within T2." §4's gate table does
  not list the plant. That is an omission, not a second rule, and it is resolved in favour of the stricter, registered
  text of §3.1.
- **"Caught" means what the tuning grading ruled it means (Reading A, the Bridge's ruling of 2026-11-30, run notes;
  3d83c19).** The plant is caught when the registered true-lag gate FAILS it: |mean − 30| > 3·SE in H1 OR L1. The
  `caught` field that `coh2t_c11true.py` writes requires every detector; that was ruled an unregistered criterion,
  reported and not graded, and it is NOT what this check reads. (On the tuning set the field reads false while the
  graded outcome is CAUGHT: L1 z = 4.15, H1 z = 2.74.) The check recomputes the outcome from the per-detector
  `within_3se` entries.
- **Implementation, fail closed.** `coh2t_c11true.py valid` refuses unless `c11true_plant.json` exists AND the plant is
  caught by that rule, exactly as `plant` already refuses unless sizing passed. `t2_verdict.gates()` also reads the plant
  result and records it as its own entry `C11_plant`, which must be true. A missed plant on O3b therefore stops the
  s2bg stage, and is committed as T2 NOT PASSED under §7.
- **Expected rate, stated before data.** With the tuning SEs (0.62–0.63) and a planted excess of 3.0, each detector's
  expected z is about 4.8; a miss needs BOTH below 3, about 0.2 % if the detectors' baselines sit at 30. H1's
  tuning baseline sat lower (validation z −2.08), which is what pulled its plant z to 2.74; a similar shift in both
  detectors would raise the miss rate. This is a named risk, not a number that changes anything.
- **The stub cannot catch the plant** (6 capped injections; attempts 10–12 all recorded caught = false). As with the
  §7 gates, the stub prints an expected-refusal line ("STUB: plant not caught on capped stub inputs; a real run STOPS
  here") and continues, under the same `fresh_stub` + `T2_STUB_NOCOMMIT` condition. The STOP itself is exercised by a
  planted miss in its own test tree: a plant result with both detectors within 3·SE must stop the validation step and
  make `gates()` record `C11_plant` false; a plant with one detector outside must pass both; and the STUB bypass
  must not fire when the set is not `fresh_stub`, even with `T2_STUB_NOCOMMIT=1` set (a planted miss STOPs). The stub
  cap is not raised.

### A6.3 The injection seed is tied to the commit that adds the lock file, and the table identifies its seed

- §1 and §6 step 4 fix the fresh injection seed as int(h[:8], 16), h = the step-4 commit. `injections.lock_seed`
  accepted any ancestor of HEAD that contained `reports/stepT2_lock.json`; every later commit qualified and each gives a
  different seed.
- **Now:** h must be the commit that ADDED `reports/stepT2_lock.json` (`git log --diff-filter=A`; exactly one such
  commit, or refused as ambiguous), and the lock file's p, l_max and 24 GPS must equal p16 / L128 and the fresh
  manifest's. Any other commit is refused, by name.
- **`state/seed.json`** (moved from `results/`, as the plan says; the plan is not amended to match the code) holds the
  full h, the seed and the sha256 of `injections.csv` as written. It is written first, then the table, both atomically.
- **"The table's header" (plan §3) is implemented as ONE constant numeric column `seed`, appended after the registered
  FIELDS** (the Bridge's ruling (b')). This is a pre-data clarification of mechanism, not of substance.
  - **Caveat, in words: the table carries the seed derived from h, not h itself.** The full h and the table's hash sit
    in `state/seed.json`.
  - Why not a header line or an h column: four readers convert every unlisted column with float(), so a hex column
    would crash them, and a comment line would become every DictReader's header row.
- **Check, fail closed, at every fresh stage start after `inject` (`injections.table_check`):** the table hashes to
  seed.json's table_sha256; the `seed` column is constant on every row and equals seed.json's seed; that seed equals
  int(h[:8], 16); h is the commit that added `stepT2_lock.json`. Planted mismatches (one row's seed different; table
  bytes changed after seed.json; seed.json's seed wrong; seed.json naming a later, non-adding commit) are each refused.
- **Search of every reader and writer of `injections.csv`, done before relying on any of this (code dirs
  benchmark/, pbh/, scripts/, tools/):**
  - Readers: `coh2c_local._table`, `oracle_snr.main`, `y1_bank.test_rows`, `realbg_cascade` (two readers,
    fgrecheck and the cascade checks), `evaluate.injection_table`, `t2_verdict.context`,
    `coh2t_reduce` (its evaluate driver), `y2_cnn.test_rows` (not run by T2), `coh2t_k2diag_eval` (tuning only).
    All use `csv.DictReader`.
  - Positional `csv.reader` or `split(",")` on the table: none found. An assert that the header equals FIELDS: none
    found. Pandas reads: none found. `DictWriter`: one, the table's own writer in `injections.table`, which is given
    FIELDS + ["seed"] in fresh sets (the tuning table is reproduced byte-identical, checked). Code hashing the table:
    `oracle_snr` (its checkpoints are keyed to the table's hash, consistent within a run) and `t2_verdict`'s input
    hashes (A6.5); both hash the file as written, so the column is inside the hash.
- **Consumers of the parsed rows** (the four float-converting readers now yield an extra float `seed`; the
  `evaluate` reader an extra string): every consumer was read for whole-row use, namely loops over
  `row.items()`/`values()`, `**row` splats into fixed-argument functions, `np.array(list(row.values()))`, rows
  written back out, and whole rows hashed or compared.
  - `coh2c_local._table` -> `prep` (mass1, mass2 by key), `coh2t_drive` chunk / k2 / C15 (`_injection_template`,
    `rho_opt_trunc`, mass1/mass2 by key), `coh2t_full` (`_injection_template`): none found.
  - `oracle_snr` -> `segment` -> `injections.detector_signal` (named fields only): none found.
  - `y1_bank.test_rows` -> `fgwin`, `build_windows`, `fg_windows`, `fg`, the submission count: none found.
  - `realbg_cascade` tables -> `_injection_template` and named fields: none found.
  - `evaluate.injection_table` -> `evaluate`, `realbg_cascade.caught` (builds new dicts from named fields):
    none found.
  - `t2_verdict.context` / `coh2t_reduce`: mass1/mass2 only: none found.
- Stub attempt 13 runs every gate's injection input through the new table end to end.
- Exercised: lock_seed refuses a later commit that holds the file, a lock file with the wrong p or GPS, and a lock
  file added twice; the real lock path passes; the planted table mismatches above are refused.

### A6.4 Per-step resume (§7: "a pause by job_guard, a power loss or a checkpoint resume is NOT an abort")

- **The fault.** `t2_fresh.py` reran a stage from its first step, and several early steps are write-once (`plan_bg`,
  `caught_bg`, `submit_bg`, the three `coh2t_c11true` modes, `coh2t_k1mt size`, `plan_fg`). An interruption mid-stage
  could only be recovered by hand.
- **Now:** every step of every stage writes a per-step marker on success, recording the sha256 of the step's declared
  outputs. On a re-launch of the same stage, a step is skipped only when its marker exists AND every declared output
  exists and matches the recorded hash. A step without a marker runs. A write-once step whose output already exists
  without a marker (an interruption between the atomic write and the marker) is adopted only if every declared output
  exists, parses (json loads; a csv has a header and a data row), was written after this stage first started (its
  `<stage>.started` record), and passes the step's own check where it has one (the N1 pre-flight's `passed`); otherwise
  the stage STOPS and says which output and why. A marker whose recorded output has changed or vanished also STOPS.
  Box loops carry no marker: they skip their own completed boxes, as before. Within-step checkpointing is unchanged.
- Every write-once output a resumed step can meet is written atomically (temporary file, then `os.replace`), so an
  output that exists is complete. `coh2t_c11true.py` wrote with a plain `write_text` and is changed to match.
- **Operator procedure,** documented in `run.sh`'s header: after a pause or power loss, re-launch the same stage through
  the launch guard; nothing is deleted by hand; a STOP message names the output to inspect.
- **A control that can fail (in stub attempt 13).** The stub's s2bg is interrupted once the N1 pre-flight marker and
  the first bg box exist, by `stop.sh` on that stage's own pid file (its process group, nothing else), then resumed
  with the same command (tree A). From a snapshot taken before s2bg, an uninterrupted s2bg makes tree B. A and B must
  match byte for byte wherever deterministic. **Declared non-deterministic before the run:** the json / npz-meta keys
  `env`, `seconds`, `peak_footprint_mb`, `peak_rss_mb`, and the markers' `at` and `adopted`; the stage's `.started`
  record; `*.tmp` leftovers (listed, not counted). Everything else compares exactly: arrays by dtype, shape and value,
  other files by bytes.

### A6.5 The verdict checks its inputs against the committed gates

- `verdict()` recomputes R from the reduced files on disk. It now asserts `thr_cascade` equals the committed
  `t2_gates.json` value exactly, and records the sha256 of every input file it reads, beside the hashes recorded by
  `gates()` for the same files; any mismatch refuses.

### A6.6 The code at each stage start is the step-4 code

- At the start of every fresh stage, `t2_fresh.py` lists the files under the code directories
  (`primordial_blackhole_search/benchmark`, `primordial_blackhole_search/pbh`, `primordial_blackhole_search/scripts`,
  `tools`) that differ between the lock commit and HEAD, or are changed and uncommitted. The registered commits of step 6
  (the fetched manifest, the K1 gate record, the gates record) all live under the fresh root, which is excluded; any
  other listed file refuses the stage.
- **Deliberately strict:** nothing at all may be committed under those directories during step 6, by any session,
  including tuning-tree results. Allowlisting was considered and rejected.

### A6.7 The full-path vs shortcut ablation, recorded as a paired comparison (reported only)

- As built, the two `evaluate_config` calls differ only in the fg score columns, with paired bootstrap replicates; only
  `d_cascade` can differ, and only through caught valid fg injections whose score falls on opposite sides of the
  cascade threshold. The record held two Rs and two marginal CIs, which cannot show a paired difference.
- **Now also recorded:** the shortcut `d_cascade`; the number of discordant injections in each direction separately
  (full passes / shortcut fails, and the reverse), so cancellations are visible; and the paired ΔR = R_full − R_short
  with its 90 % CI from the same paired replicates.
- **Reported only. No bar, no gate, no effect on the band.**

### A6.8 Tightenings (pre-data, fail closed)

- `gates()` asserts the F1 wrong-template full-path n equals the shortcut n, and that each F2 family has n = 200 on
  each path (the plan's own count: in the test stub only, min(stub cap, valid bg), as `plan_fg` draws it).
- `COH2T_OUTDIR`, `COH2T_FULL_OUT` and `COH2T_BOXES` are refused loudly at the start of every fresh stage
  (`t2_fresh.py`) if present in the launching environment, so writer and reader cannot be split by an inherited
  variable. They are refused there, not at import: `coh2t_k1mt.run_part` sets `COH2T_OUTDIR` inside its own process
  for each K1 realisation's output, which is registered behaviour and stays.
- **Fetch dry run.** Before the launch, `fetch` runs once in fresh mode under the sandbox on the smallest real unit, in
  the stub: one O3a TUNING segment (two detector files of already-public data; NOT an O3b GPS, so nothing registered is
  fetched or burned). First with the PAUSE flag present (it must stop cleanly with no data), then without it (both
  files fetched and hashed into the stub manifest).
- **PAUSE path.** A fresh-set job runs in the sandbox and cannot read the tuning tree, so it can only see its own set's
  flag. `run.sh`, `stop.sh` and `fetch.py` now all name the set's own `<root>/state/PAUSE`
  (`benchmark/fresh_o3b/state/PAUSE` for O3b). Previously `run.sh` named `benchmark/state/PAUSE`, which a fresh fetch
  never read.
- **Non-finite values in the json records: kept as Python's bare `Infinity` / `-Infinity` / `NaN` tokens, with a
  documented reader requirement and an explicit list.** Every in-pipeline reader is Python `json`, which round-trips the
  tokens exactly, and gates compare values such as `thr_cascade` by equality across files. Encoding them as strings
  would turn those comparisons into string handling a day before the launch. So: `t2_gates.json` and `t2_verdict.json`
  each carry a `non_finite_fields` list (the key path of every non-finite value), and the packet and the result write-up
  state that these files need a reader that accepts the tokens (Python `json`; strict parsers reject them). A non-finite
  value is thereby always visible in the record, never silent.

### A6.9 The verdict band where §5's clauses overlap (the Bridge's ruling (B), 2026-12-02)

- **The gap.** §5's SURVIVES (R ≥ 1.10 and CI_lo > 1.00) and DIES (R < 1.00, or CI_hi < 1.10) both hold exactly when
  R ≥ 1.10, CI_lo > 1.00 and CI_hi < 1.10. The code resolved that by the order of a conditional (SURVIVES first).
- **Ruling (B): INCONCLUSIVE in the overlap, and only there.**
- **Reason.** The overlap needs the point estimate to lie above its own 90 % bootstrap interval. A segment-block
  percentile bootstrap that excludes its own point estimate is itself the warning sign: the inference machinery
  disagrees with the point estimate. Then neither the licence nor the refutation is supported, and "otherwise" is the
  frozen band for exactly that. (A), DIES in the overlap, would assert a refutation the point estimate contradicts.
  (C), SURVIVES, chose by code order. Both are rejected.
- **The mirror case** (R < 1.00 with CI_lo > 1.00) **stays DIES**: the frozen text decides it unambiguously, and DIES
  licenses nothing, so leaving it costs no false licence. The asymmetry is deliberate: a pre-data amendment resolves
  only what the frozen text leaves open, and the mirror is not open.
- **Reported, no bar:**
  - `point_outside_ci90` (true/false, and which side) in `t2_verdict.json` for every band. If true, the record says in
    words that the bootstrap disagrees with the point estimate and that the band reading is weakened, whatever the band;
  - if the overlap or the mirror occurs, the per-segment contributions to R (leave-one-out: R with each segment's
    weight set to 0, on the same thresholds' re-estimation as the bootstrap) are listed, as the diagnostic for the skew;
  - all three: the SURVIVES clause, the DIES clause and the resolved band, as booleans and the band, in the json.
- **A control that can fail** (`tools/t2_band_test.py`, run in stub attempt 13 and in `verify.sh`): clean SURVIVES,
  clean DIES by R, clean DIES by CI_hi, clean INCONCLUSIVE; the overlap must give INCONCLUSIVE; the mirror must give
  DIES; the boundary equalities exactly (R = 1.10, CI_lo = 1.00, CI_hi = 1.10, R = 1.00) against the frozen strict and
  non-strict signs; and a planted wrong ruling (overlap -> SURVIVES) must be caught by exactly the overlap cases.

### What A6 does not change

No bar, threshold, x\*, p, L, K, N_BOOT, segment count, injection design or prediction. The A5.3 result stands. The
step order of §6 stands; every change above is in code frozen at the step-4 commit, which has not been made.

### A6.10 Clarifications after A6 was committed (the Bridge, 2026-12-02; append-only; still pre-data)

- **Strict code_moved binds everyone (A6.6).** From the step-4 commit until T2 ends, nothing is committed under
  `primordial_blackhole_search/benchmark`, `primordial_blackhole_search/pbh`, `primordial_blackhole_search/scripts` or
  `tools` by any session, apart from step 6's own registered records under the fresh root. The same sentence is in
  `run.sh`'s header, so it binds whoever touches the repository.
- **Why the REAL run's name-keyed grid reuse is safe, and the stub's was not.** `grid(tid, l_max)` reuses a tuning file
  by its name `L<l_max>_tid<tid>.npz`. On the real fresh set the plan's template bank is the same bank as tuning's, so
  the same tid means the same template: the fresh plan takes `y1_bank.MCS`, which outside the stub is
  `bank_mcs(SPACING)`, 3,235 templates. Measured on 2026-12-02: the tuning plan's chirp masses equal `bank_mcs(SPACING)`
  exactly; and the stored `mc_star` of **all 2,931** tuning grid files equals the bank's chirp mass at their tid
  (0 mismatches). Each reused file is also sha256-checked against the v2 manifest at load (A6.1). The test stub caps the
  bank at 6 templates, so a stub tid indexes a different chirp mass than the tuning file of the same name; the stub
  therefore always ran on mismatched L128 grids. Its numbers were meaningless anyway, but this is the same fault class as
  the L384 blocker (name-keyed reuse that the stub cannot exercise), and it is recorded as review-packet finding 14.
- **Fetch dry run watchdog.** If its 45-minute PAUSE fires, that is a clean pause, reported to the Bridge, not a silent
  stop.

### A6.11 The resume comparator, and the first fresh review's fixes (the Bridge, 2026-12-02; append-only; pre-data; approved by the Bridge 2026-12-02)

Two things A6.4 left unwritten are written down here: the rules of the control that decides whether a resumed stage
reproduced an uninterrupted one, and the code changes the first fresh review (fc14ef0..c8087ee) produced. All are in
code frozen at the step-4 commit, which has not been made. Nothing here changes a bar, threshold, x\*, p, L, K, N_BOOT,
segment count, injection design or prediction.

**The resume control.** `tools/t2_resume_compare.py` **at commit bc01abb** (bc01abbffd46e2ddeda496f55124a55eac291b87).
It compares tree A (a stage interrupted, then resumed by the same command) with tree B (the same stage, uninterrupted,
from the same snapshot). It is validated for s2bg trees only. Its rules, all of them:
1. **Dropped keys.** In json files and npz `meta`, a difference under `env`, `seconds`, `peak_footprint_mb`,
   `peak_rss_mb`, `at` or `adopted` (at any depth) is allowed and listed with its key path. `model` is not dropped.
   `at` and `adopted` are written only by t2_fresh's step markers (git grep at bc01abb); a new writer of either key
   name in a data file requires re-validating rule 1.
2. **Excluded.** `<state>/t2_fresh/<stage>.started` (wall-clock time of first launch).
3. **Stage done markers** `<state>/t2_fresh/<stage>`: present on both sides or neither; byte-identical (the test stub
   writes the literal `stub` into init and fetch), or a single `%Y-%m-%d %H:%M:%S` timestamp on each side, whose value
   is not compared.
4. **Step markers** `<state>/t2_fresh/steps/<stage>/*.json`: every field except `at`/`adopted`/`sha256` equal; the sets
   of recorded files equal; every recorded hash matches its own tree's file; a recorded hash may differ between A and B
   only when that file exists on both sides and compares equal under these rules (listed, with the dropped keys).
5. **Temp files** (name ending `.tmp` or containing `.tmp.`): listed as leftovers, never compared as output.
6. **Everything else is strict.** Byte-equal, or: json equal value by value with types (`1` ≠ `1.0` ≠ `true`), `-0.0` ≠
   `0.0`, NaN = NaN; npz with the same array names and each array's dtype, shape and bytes equal (NaN payloads and
   `-0.0` included), `meta` under the json rule, object arrays refused. Every file that differs in bytes but compares
   equal is listed (its dropped keys, or "formatting / key order only").
7. **Sets.** The file sets and the directory sets (empty directories included) must be equal; a symlink or special file
   anywhere is a FAIL.
8. **Interruption evidenced.** The resumed run's log must carry `RESUME stage <stage>` and at least one `RESUME skip`;
   otherwise the comparison is VACUOUS and FAILS.
9. **Outcomes.** PASS, FAIL, or COMPARE ERROR (anything that stops the evaluation, e.g. a file that does not parse or an
   object array). FAIL and ERROR both block.
10. **Its own control.** `tools/t2_resume_compare_test.py` runs on clones of a REAL stub tree after s2bg (never a tree
   built by hand), 24 cases, each of which can fail and is checked for its reason: identical clones PASS; a vacuous log,
   a 1-ulp box change, a kept-key change with its marker re-hashed, a one-sided done marker, a hash difference with the
   file missing on a side, a `model` change, a stale marker, a changed `stub` marker, an int→float, 0.0 vs -0.0, NaN
   payloads, a kept meta key, a symlink, a one-sided empty directory, a one-sided step marker, a changed label, an extra
   recorded file each FAIL; the attempt-14 pattern, a dropped meta key, a re-indented json and a .tmp leftover PASS and
   are listed; an unparsable file and an object array give ERROR. It must pass before the comparator's verdict is read.

**The first fresh review's fixes** (commits 1f600dd, 0715a30, 606c9a9; records 4fc7750):
- **Fetch completion (M1).** `fetch.py` exits 0 on a PAUSE, so the fetch step carries a completion check and a PAUSE
  leaves no done marker; the re-launch resumes. Before, a PAUSE (the documented clean stop) wrote the marker and wedged
  the stage. Y0 (`oracle_snr.py`) is write-once with a row-count check and an atomic csv.
- **Atomic K1 plan (M2).** The per-realisation K1 plan, reused on re-launch, is written atomically.
- **The C11 plant fails closed (m3).** A NaN mean, a NaN SE or SE ≤ 0 is not a catch.
- **code_moved (m5, m6).** A git error raises; renames are listed by their old path; untracked and ignored `.py`/`.sh`
  are listed (state/ excluded); the check runs before every child process of a stage, not only at its start.
- **Launch and inputs (review notes (a)–(e)).** A fresh stage refuses a `LAUNCH_HASH` that is unset or not HEAD;
  `inject` re-verifies every `data/*.npy` against the committed manifest; `fg` requires the committed K1 gate to read
  PASS; the reducer never reads `*.tmp.npz`; and **the step-4 lock file gains `venv_sha256`** (python version plus the
  sorted name==version list of every installed distribution, `python benchmark/t2_lock.py venv`), checked at every stage
  start and before every child.
- **Y1 foreground NaN (Q2).** `evaluate.read_triggers` refuses a non-finite time, stat or var.
- **The ablation's detecting path (Q1)** is exercised by `tools/t2_ablation_test.py` (1.05×, 1.00×, 0.95×).
- **§7 "no retry" after a correctness stop stays procedural**, recorded, not enforced in code.

### A6.12 The resume control's evidence, f64_seconds, and the second and third fresh reviews' fixes (the Bridge, 2026-12-02; append-only; pre-data; approved by the Bridge 2026-12-02 on 8ec2925, conditions met: records 7f60ed1e18e3d905d656b291c7a138c4d0d65714 on main)

A6.11 stands as approved. This adds to it. Nothing here changes a bar, threshold, x\*, p, L, K, N_BOOT, segment count,
injection design or prediction. All changes are in code frozen at the step-4 commit, which has not been made.

**Pinned commits.**
- The resume control is `tools/t2_resume_compare.py` and its self-test `tools/t2_resume_compare_test.py`, **at commit
  55d8587** (unchanged since).
- The code is at 55d8587, with two test-only commits after it: afa92f7 and 1d21513 (`tools/t2_a6_test.py`).
- Line numbers below are at 1d21513.

**The resume control.** A6.11's rules 1–10 stand, with these additions.
- **Rule 1 adds one dropped key, `f64_seconds`.** `git grep -n f64_seconds` at 1d21513 (every file but `*.out` and
  `reports/`; a dynamic-name grep for `"f64_"`, `f64_{` and `"f64_" +` finds none) gives exactly two writers. The
  other hits are readers: a log line (coh2t_drive.py:1988), the comparator's DROP set, and its self-test.
  - **Writer 1: `coh2t_drive.py:1984`,** in `c12_float64`: `f64_seconds=round(time.time() - t0, 1)`, with
    `t0 = time.time()` at coh2t_drive.py:1961, the start of `c12_float64`. It is the wall-clock time of the float64
    re-run, and nothing else.
  - **Writer 2: `coh2t_c12_silent.py:177`,** in its `decsg_all` mode: `f64_seconds=sec`, where `sec` is the third
    value returned by `recompute_f64` (coh2t_c12_silent.py:78-101), `round(time.time() - t0, 1)`. Its `t0` is at
    :85, just before `D.chunk(...)`. It is the wall-clock time of the input regeneration plus the float64 re-run, and
    nothing else.
  - **Where the key lands.** Each writer puts it in the box's `meta["c12"]`. On a float64 breach each also writes it
    into `L128_c12/box_*_f64_breach.npz` and `C12_STOP`: coh2t_drive.py:1990-1991, coh2t_c12_silent.py:181-182.
    - `C12_STOP` has no `.json` suffix, so the comparator compares it byte for byte, with no drop.
    - A breach stops the stage, so the stage done marker is absent and rule 3 FAILs the comparison anyway. No
      compared tree carries a breach record.
  - **Writer 2 cannot reach a compared tree,** for three reasons:
    - its dec_sg boxes are not scored in s2bg, which scores only bg, twin and allen_* (t2_fresh.py:346-347); dec_sg is
      in the fg stage, t2_fresh.py:373;
    - no t2_fresh stage runs it;
    - it is not a step-6 module (`tools/t2_paths_test.py` STEP6), no step-6 module imports it (only `coh2t_c12_b4.py`
      and `coh2t_c12_tie.py` do), and it reads `decoy_calibration.json` at import, so it cannot run before fg's calib.
  - **Why drop it.** Without the drop, any C12 arbitration in an s2bg box makes the comparison FAIL. A known false
    alarm trains everyone to wave FAILs through.
  - A new writer of the key name in a data file requires re-validating rule 1, as for `at` and `adopted`.
  - *Correction to the first draft (a27ace1):* it called coh2t_drive.py:1986 the "only writer". The Bridge's git grep
    found the second. The third review re-checked both and found no third (2026-12-02).
- **Rule 3 is tightened.** The compared stage's own done marker must exist on BOTH sides. "Neither" now fails, because
  two trees that stopped at the same point would otherwise pass.
- **Rule 8 is tightened.** Interruption must be evidenced from tree A's own run, and its absence from B's:
  - **A's log** (`--resume-log`) carries `T2FRESH RESUME stage <stage> (first started X)`, where X is the wall-clock
    part of A's `<stage>.started`.
  - A's and B's `.started` differ, so these are two runs.
  - At least one `T2FRESH RESUME skip` follows the RESUME line.
  - **For s2bg, a box-level resume is required.** A `T2FRESH BOXLOOP <kinds>: N boxes left at launch` line, written by
    `t2_fresh.run_kinds`, appears before the RESUME line, and one for the same kinds after it, with 0 < M < N. So at
    least one box was complete before the interruption and at least one was left.
  - **B's log** (`--b-log`, required; review 3 m-b) carries `T2FRESH FIRST START stage <stage> (X)`, where X is the
    wall-clock part of B's `<stage>.started`. t2_fresh logs this line when it first writes `.started`.
  - B's log has **no** `T2FRESH RESUME` line.
  - For every kinds whose BOXLOOP A logged before its resume, B's first BOXLOOP for those kinds has the same N.
  - The RESUME and BOXLOOP patterns are anchored on `T2FRESH` (review 3 n7).
  - If any of these is missing, the comparison is VACUOUS and FAILS. Without the B half, two resumed runs (a power
    loss during B) would share any deterministic resume error and PASS. The stub's s2bg runs use log names carrying
    the attempt number, so no log is reused.
- **Rule 11 (new; review 3 m-a).** Only `--stage s2bg` is accepted. Any other stage is a COMPARE ERROR (exit 2),
  because no other stage's tree has been run through the control. k1 and fg trees carry timing keys that are not
  declared, and box-level evidence is defined only for s2bg.
- **Rule 10's self-test** runs on a real stub tree.
  - These cases FAIL:
    - a log whose first-started is not A's;
    - one shared `.started`;
    - no box-level resume;
    - no BOXLOOP lines;
    - another stage's RESUME lines;
    - the done marker missing on both sides;
    - B's log with a RESUME line;
    - B's FIRST START not B's `.started`;
    - B's first BOXLOOP N not A's;
    - no BOXLOOP in B's log.
  - A differing `meta.c12.f64_seconds` PASSES and is listed.
  - The command line: `--stage k1` is a COMPARE ERROR (exit 2); no `--b-log` exits 2; case (0)'s trees and logs PASS
    (exit 0).
  - 38 cases. In stub attempt 17 the same self-test also runs against a copy of the comparator with m-a and m-b
    reverted. The new cases must FAIL there.

**The second fresh review's fixes** (83d7620, 3759fac, 56e7e49):
- **code_moved does not depend on a daemon (review 2, MAJOR 1).**
  - git runs with `core.fsmonitor=false` (and `LC_ALL=C`, review 3 n5).
  - The work-tree checks (uncommitted tracked changes; untracked or ignored `.py`/`.sh`) exclude exactly the paths the
    fresh sandbox denies, taken from `dataset.py`'s own deny list (`_TUN`). The allowlist inside them (`_OK`,
    `_OK_DIRS`) is checked by both work-tree checks (review 3 n2).
  - Before this, under the fresh profile with no fsmonitor daemon vouching, `git diff` listed all 192 tracked tuning
    files as changed, rc 0. In stub attempt 16, k1 was refused this way on 8 unchanged tuning files.
  - **The committed lock-to-HEAD diff uses the FULL code dirs, deny list included (review 3 n3).** It compares trees
    and stats no file. So a committed change after the lock to `manifest.json`, `injections.csv` or a tuning result
    refuses.
  - Tests:
    - static: no tracked `.py`/`.sh` lies under any excluded path;
    - static: every git call in `code_moved` and `tracked_unchanged` passes `NO_FSMONITOR` (review 3 m-c);
    - in-profile, with fsmonitor forced off: nothing is listed spuriously; a planted untracked `.py`, a modified
      tracked code file and a modified allowlisted tracked file (`results/coh2/T_cost.json`) are listed;
    - in-profile under the repo's own git config: nothing spurious;
    - in a throwaway repository: a committed change to a denied path is listed and an uncommitted one is not; an
      untracked `.py` under an allowlisted dir is listed.
- **The code and venv check runs after every child launched through `run()`, and before the stage done marker**
  (MINOR 2). So no marker records a step that ran while code moved.
  - `run_kinds`' `remaining` query (`left()`) is a child outside `run()` and is not rechecked (review 3 n1). It writes
    nothing and no marker covers it. The next `run()` and `done()` recheck.
- **Commit checks fail closed on a git error** (MINOR 6): `committed()` and the verdict's gates-commit check.
- **Power-loss durability** (MINOR 7; review 3 m-d).
  - One `dataset.atomic_write`: write a temp file (the writer's own temp name kept), flush it, then `F_FULLFSYNC` it.
    `F_FULLFSYNC` is used because on macOS `os.fsync` stops at the drive's cache; `os.fsync` is the fallback if it is
    refused. Then rename, and `F_FULLFSYNC` the directory.
  - It is used for:
    - step markers, `.started` and stage done markers;
    - the K1 plan, sizing and gate; the Y0 csv; the gates and the verdict;
    - every box output (`coh2t_drive.write_box`) and `coh2t_drive.atomic_json` (plan, plan_bg, n1 pre-flight, series
      hashes);
    - the c11true outputs, the injection table and seed.json, caught_bg.json, the oracle checkpoints, the fresh
      manifest and bg_phase.json.
  - A marker therefore never outlives the output it vouches for.
  - An empty, unparsable or wrongly typed step marker (`sha256` not a dict, `at` not a string; review 3 n6), or an
    empty `.started`, gives a named `STOP (resume)` line, not a traceback.
- **`publish_y1` skips temp leftovers** (NOTE 9).
- **Recorded limit, not changed** (NOTE 8): `venv_sha256` covers each installed distribution's name and version only,
  so an in-place edit inside site-packages would not be seen.
- **Notes from review 3, recorded and not changed:**
  - n4: an unused variable in t2_verdict;
  - n8: code_moved refreshes `.git/index`, so it is not strictly read-only;
  - n9: a kill between a box's last write and its refs unlink leaves leftover refs, a spurious FAIL, never a wrong
    PASS.


### A6.13 Reboot detection and the power-loss list (the Bridge's ruling (a), 2026-12-02; append-only; pre-data; approved by the Bridge 2026-12-02 on 6e18c40 with the matching fix, conditions met: records 3aed3ca42c8bc91a30e3b9d4c7ae49ee00db5fd6 on t2-ops)

**What was found (2026-12-02, before the step-4 commit).** A6.12's full-synced write covers every marker-recorded and
write-once output. It does not cover outputs a resumed run skips merely because the file exists, or because a step
marker that records no output hash exists. After a power cut or kernel panic such a file can be short, empty, or (a raw
`.npy`) of the right length with an unwritten tail. A pause, and an ordinary kill, do not cause this. The frozen code is
not changed. A6.12 stands, and its list of writers was never claimed to be every writer.

**The ruling.** Lock the code as it is; detect the event by machine; list what it could have damaged; recompute the list.
Routing every writer through the full-synced write is a follow-up after the run (packet, known weaknesses).

**Tools, outside the frozen code dirs, in `ops/` at commit 3aed3ca42c8bc91a30e3b9d4c7ae49ee00db5fd6** (the tools as last changed in d7803a7; the records added in 3aed3ca) (hashed in the lock; imported by no stage):
`ops/t2_launch.sh`, `ops/t2_powerloss.py`, `ops/t2_write_sites.json`, with tests and revert records. The existing wrapper
`tools/guarded_launch.sh` is inside the frozen dirs, so it is not edited; `ops/t2_launch.sh` runs before it.

1. **Every fresh O3b stage is launched through `ops/t2_launch.sh <stage> <hash>`.** It refuses (exit 8, nothing launched)
   before the launch guard when a rule below fails, or when `ops/` has uncommitted changes.
2. **Boot record.** Each launch appends the boot session (`kern.bootsessionuuid` and `kern.boottime`) to
   `fresh_o3b/state/powerloss/boot.jsonl`, full-synced, before the stage starts.
3. **Refusal.** A launch is refused when the last record is of another boot session, or its boottime differs by more than
   120 s, whichever stage it was. `kern.bootsessionuuid` is the identity; the 120 s tolerance is there because a clock
   step can move `kern.boottime` without a reboot (defensive; not measured here). It is lifted only by a list file for
   exactly that pair of boots, and only when every listed file is gone, rewritten since, or kept by a ruling file naming
   it. It covers power cuts, panics and ordinary reboots alike.
4. **Launches around the wrapper.** A stage with a `.started` file but no boot record refuses. *Limit:* a re-launch of an
   already recorded stage around the wrapper is not detected.
5. **The list** (`ops/t2_powerloss.py list`, read-only on every output, write-once per boot pair): every file under the
   fresh root with mtime in the window is listed, unless it is *flushed* (written through `dataset.atomic_write`),
   *hashed* (its recorded sha256 is recomputed by the lister and matches, and the record is itself a flushed file), or a
   leftover whose name ends in `.tmp`, `.tmp.npz` or `.tmp.npy`. **A file no rule names is listed as UNKNOWN**, so the default is to list.
   - Patterns match component by component: `*` is any text without a slash, `#` digits, `@` H1 or L1, `(a|b)` alternatives.
     The exempt rows name their files; a wildcard is left only where the name is a per-candidate key, a boot pair or the lock hash.
   - A hash that is recorded but not recomputed does not exempt. The hashes used are manifest.json (strain),
     series_sha256.json (series) and bg_phase.json (the Y1 background files).
   - A done marker that vouches for unflushed data (`state/coh2t/full/done_*`) is listed with it.
   - **The window** is 15 minutes before the last log line of the last recorded launch, and everything after it. The last
     log line is the log's mtime, or, if something wrote to the log after the reboot, its newest dated stamp from before.
6. **Removal is the Bridge's to authorise** (A6.4). Each line names mtime, size, the module that rebuilds the file and the
   skip guards (markers) that must go with it; without those a resume would skip the rebuild. `C12_STOP` is listed and
   never removed. Files the Bridge keeps go in `rulings_<pair>.json`.
7. **Why a rebuild is expected to be safe, and what shows it.** Each listed output is computed from hashed or flushed
   inputs and fixed seeds, and anything computed from it before the cut used the in-memory copy, not the damaged one.
   - Shown: s2bg run twice on the stub gives 0 differing arrays (attempt 17's compare). Attempts 12 and 17 agree on every
     shared verdict field except the commit hash (47 of 47, stub inputs).
   - NOT shown: bit-identical rebuilds of full-size Y1-bg on MPS. A rebuild that differs at the csv's printed precision
     trips `submit`'s A3.4 identity assert: loud, and then a question for the Bridge.

**Outputs under the fresh root (first matching row; the tool's own table).**

| File | Status | Writer or hash record | Rebuilt by | Guards removed with it |
|---|---|---|---|---|
| `state/powerloss/(boot.jsonl\|list_*.json\|rulings_*.json)` | exempt: flushed | this tool, and the Bridge's ruling files | — | — |
| `state/PAUSE` | exempt: flushed | the operator's fetch flag; not an output | — | — |
| `manifest.json` | exempt: flushed | fetch.atomic_json | — | — |
| `data/@_#.npy` | exempt if its hash matches, else **listed** | manifest.json sha256 (also re-hashed before use by t2_fresh.verify_data at inject) | fetch.py fetch (stage fetch) | manifest.json: the unit's sha256 entry, `state/t2_fresh/fetch` |
| `data/*.hdf5` | **listed** | curl partial download: fetch checks size growth, not content, before hdf5 asserts | fetch.py fetch (stage fetch) | — |
| `injections.csv` | exempt: flushed | injections.table; seed.json holds its sha256, checked at every stage start | — | — |
| `state/seed.json` | exempt: flushed | injections.table | — | — |
| `state/fetch_state.json` | exempt: flushed | fetch.atomic_json | — | — |
| `state/y1/noise_#.npz` | **listed** | y1_bank.atomic_npz (:88) | y1_bank.py noise (stage y1bg) | `state/t2_fresh/steps/y1bg/y1_bank.py__noise.json`, `state/t2_fresh/y1bg` |
| `state/y1/ckpt_noise_#.npz` | **listed** | y1_bank.atomic_npz (:88) | y1_bank.py noise (stage y1bg) | — |
| `state/y1/win_#_p#.npz` | **listed** | y1_bank.atomic_npz (:88) | y1_fgdrive.py (stage fg) | — |
| `state/y1/fg_#.json` | **listed** | y1_bank.fg (:379) | y1_fgdrive.py (stage fg) | `state/t2_fresh/steps/fg/y1_fgdrive.py.json`, `state/t2_fresh/fg` |
| `results/y1_bins/noise_#.npz` | **listed** | t2_fresh.publish_y1 (copy) | re-publish (stage y1bg) | `state/t2_fresh/y1bg` |
| `results/y1_bins/fg_#.json` | **listed** | t2_fresh.publish_y1 (copy) | re-publish (stage fg, re-launched) | `state/t2_fresh/fg` |
| `submissions/y1/bg_phase.json` | exempt: flushed | y1_bank.submit_bg | — | — |
| `submissions/y1/bg_k#.csv` | exempt if its hash matches, else **listed** | submissions/y1/bg_phase.json sha256 | y1_bank.py submit_bg (stage y1bg) | `submissions/y1/bg_phase.json`, `state/t2_fresh/steps/y1bg/y1_bank.py__submit_bg.json`, `state/t2_fresh/y1bg` |
| `submissions/y1/fg_r#.csv` | **listed** | y1_bank.write_sub (:422) | y1_bank.py submit (stage fg) | `state/t2_fresh/steps/fg/y1_bank.py__submit.json` |
| `state/realbg/gates_@_#.json` | exempt: flushed | realbg_cascade.atomic_json | — | — |
| `state/realbg/(caught\|caught_bg).json` | exempt: flushed | realbg_cascade.atomic_json | — | — |
| `state/coh2c/ww_@_#.npy` | exempt if its hash matches, else **listed** | results/coh2t/series_sha256.json | coh2t_drive.py prepseries (stage s2bg, or fg's rebuild) | `state/coh2c/rows_<same tag>.json`, `state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json` |
| `state/coh2c/wsnip_@_#.npy` | exempt if its hash matches, else **listed** | results/coh2t/series_sha256.json | coh2t_drive.py prepseries | `state/coh2c/rows_<same tag>.json`, `state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json` |
| `state/coh2c/rows_@_#.json` | exempt if its hash matches, else **listed** | results/coh2t/series_sha256.json | coh2t_drive.py prepseries | `state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json` |
| `results/coh2t/series_sha256.json` | exempt: flushed | coh2t_drive.atomic_json | — | — |
| `state/coh2t/kern/kern_@_#.npz` | **listed** | coh2t_drive.kernel (:616) | coh2t_drive.py prepseries | `state/t2_fresh/steps/<stage>/coh2t_drive.py__prepseries.json` |
| `state/coh2t/v/v_@_#.npz` | **listed** | coh2t_drive.vone (:1461) | coh2t_drive.py vseries (stage s2bg) | `state/t2_fresh/steps/s2bg/coh2t_drive.py__vseries.json` |
| `state/coh2t/grids/L#_tid#.npz` | **listed** | coh2t_drive.grid (:473) | any box loop that needs the grid | — |
| `state/coh2t/chunk/(refs_L#_tid#\|twin_@_#\|sig_@_#_(fg\|wrong)\|dec_@_#).npy` | **listed** | coh2t_drive.chunk (:516 refs, :529 twin, :543 sig/dec) | the box loop of the box | — |
| `state/coh2t/k1/pyc_@_#_r#.npy` | **listed** | coh2t_drive.k1gen (:727) | coh2t_k1mt.py loop <r> (stage k1) | — |
| `state/coh2t/k2/k2_selection.json` | exempt: flushed | coh2t_drive.k2select (atomic_json), from t2_verdict gates | — | — |
| `state/coh2t/(plan\|plan_bg).json` | exempt: flushed | coh2t_drive.atomic_json | — | — |
| `state/coh2t/k1mt/plan_r#.json` | exempt: flushed | coh2t_k1mt.make_plan (atomic_write) | — | — |
| `state/coh2t/full/done_@_*.json` | **listed** with its data | coh2t_full.prep: flushed, but the ww / wsnip / v it vouches for are not | coh2t_full.py run (stage fg) | `results/coh2t/t2/full/<key>.npz` |
| `state/coh2t/full/chunk_keys.json` | exempt: flushed | coh2t_drive.atomic_json; rewritten every pass | — | — |
| `state/coh2t/full/(ww_@_*.npy\|wsnip_@_*.npy\|v_@_*.npz)` | **listed** | coh2t_full.prep (:122 ww, :123 wsnip, :125 v) | coh2t_full.py run (stage fg) | `state/coh2t/full/done_<det>_<key>.json`, `results/coh2t/t2/full/<key>.npz`, `state/t2_fresh/steps/fg/coh2t_full.py__run__*.json` |
| `results/coh2t/t2/full/(reduced\|f2_full_eval).json` | exempt: flushed | coh2t_drive.atomic_json | — | — |
| `results/coh2t/t2/full/(fg\|wrong\|dec_sg\|dec_train\|dec_drift\|sweep_a#.#)_#.npz` | **listed** | coh2t_full._run (:196) | coh2t_full.py run (stage fg) | `state/t2_fresh/steps/fg/coh2t_full.py__run__*.json` |
| `results/coh2t/L128/box_#_(bg\|twin\|fg\|null\|wrong\|dec_sg\|dec_train\|dec_drift\|allen_off\|allen_on\|allen_fail).npz` | exempt: flushed | coh2t_drive.write_box | — | — |
| `results/coh2t/t2/k1mt/box_#_k1mc_r#.npz` | exempt: flushed | coh2t_drive.write_box | — | — |
| `results/coh2t/(L128_c12\|t2/k1mt_c12)/C12_STOP` | **listed** | coh2t_drive.c12_float64 (:1991): a sticky stop, NEVER removed | nothing: report to the Bridge | — |
| `results/coh2t/(L128_c12\|t2/k1mt_c12)/box_#_((bg\|twin\|fg\|null\|wrong\|dec_sg\|dec_train\|dec_drift\|allen_off\|allen_on\|allen_fail)\|k1mc\|full_*)_(f32\|f64_breach).npz` | exempt: flushed | coh2t_drive.write_box | — | — |
| `results/coh2t/L128/decoy_calibration.json` | exempt: flushed | coh2t_drive.atomic_json | — | — |
| `results/coh2t/reduced/L128_(bg\|twin\|fg\|null\|wrong\|dec_sg\|dec_train\|dec_drift\|allen_off\|allen_on\|allen_fail).npz` | **listed** | coh2t_reduce.reduce (:142, no temp file) | coh2t_reduce.py reduce 128 (stages s2bg, fg) | `state/t2_fresh/steps/<stage>/coh2t_reduce.py__reduce__128.json` |
| `results/coh2t/N1.json` | **listed** | coh2t_drive.n1 (:1094, no temp file) | coh2t_drive.py n1 (stage fg) | `state/t2_fresh/steps/fg/coh2t_drive.py__n1.json` |
| `results/coh2t/t2/(c11true_sizing\|c11true_plant\|c11true_valid\|k1mt_sizing\|k1mt_gate\|t2_gates\|t2_verdict).json` | exempt: flushed | coh2t_c11true, coh2t_k1mt size / gate, t2_verdict (atomic_write) | — | — |
| `state/oracle/#.json` | exempt: flushed | oracle_snr (atomic_write) | — | — |
| `results/oracle_snr.csv` | exempt: flushed | oracle_snr (atomic_write) | — | — |
| `state/t2_fresh/((init\|fetch\|inject\|y1bg\|stage1bg\|s2bg\|k1\|fg\|gates\|verdict)\|(init\|fetch\|inject\|y1bg\|stage1bg\|s2bg\|k1\|fg\|gates\|verdict).started\|n1_preflight.json)` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/init/fetch.py__fresh_init.json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/fetch/fetch.py__fetch.json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/inject/injections.py__table__--lock__*.json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/y1bg/y1_bank.py__(noise\|submit_bg).json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/stage1bg/(realbg_cascade.py__gates__@__#\|realbg_cascade.py__caught_bg).json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/s2bg/coh2t_(drive.py__(plan_bg\|n1_preflight\|prepseries\|hashseries\|vseries)\|reduce.py__reduce__128\|c11true.py__(sizing\|plant\|valid)).json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/k1/coh2t_(drive.py__dropseries\|k1mt.py__(size\|loop__#\|gate)).json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/fg/(oracle_snr.py\|y1_fgdrive.py\|y1_bank.py__submit\|realbg_cascade.py__caught\|coh2t_drive.py__(plan_fg\|prepseries\|calib__128\|n1\|dropseries)\|coh2t_reduce.py__reduce__128\|coh2t_full.py__(run__fg,wrong\|run__dec_sg,dec_train,dec_drift,sweep\|reduce\|evaluate)).json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/gates/t2_verdict.py__gates.json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |
| `state/t2_fresh/steps/verdict/t2_verdict.py__verdict.json` | exempt: flushed | state/t2_fresh markers (atomic_write) | — | — |

**Every write and every existence test in the step-6 modules** (23 modules, 114 functions, 122 writes,
118 existence tests), enumerated from the syntax trees, not by reading for exceptions. `t2_powerloss.py sites`
re-enumerates them and fails if one is new, moved, gone or unclassified, or if one classed "not run by step 6" is
reachable by name from a command `t2_fresh.py` runs. W = write lines, E = existence-test lines, at 11206dd.

| Class | Function (W lines; E lines) |
|---|---|
| LISTED | `coh2t_drive:grid` (472,473; 442,445); `coh2t_drive:chunk` (515,516,528,529,542,543; 522); `coh2t_drive:kernel` (615,616; —); `coh2t_drive:k1gen` (726,727; 721); `coh2t_drive:n1` (1094; —); `coh2t_drive:vone` (1460,1461; —); `coh2t_reduce:reduce` (142; —); `coh2t_full:prep` (122,123,125,128; 111); `coh2t_full:_run` (195,196; 159,173); `y1_bank:atomic_npz` (88; —); `y1_bank:noise_segment` (208,210; 185,196); `y1_bank:fgwin` (343; —); `y1_bank:fg` (379; 367); `t2_fresh:publish_y1` (197; 196) |
| LISTED unless its recorded hash matches | `coh2c_local:prep` (361,362,363; —); `y1_bank:write_sub` (418,422; —); `fetch:fetch_one` (155,156; —) |
| alert file | `fetch:alert` (90; —) |
| flushed | `coh2t_drive:atomic_json` (103; —); `coh2t_drive:_write_plan` (282; —); `coh2t_drive:plan_bg` (303; 292); `coh2t_drive:k2select` (960; 918); `coh2t_drive:n1_preflight` (1126; 1112,1117); `coh2t_drive:hashseries` (1425; —); `coh2t_drive:run` (1887; 1827,1845,1875); `coh2t_drive:write_box` (1936; —); `coh2t_drive:calib` (2045; 2037); `coh2t_full:run` (143; 136,140,145); `coh2t_full:reduce` (263; 252); `coh2t_full:evaluate` (338; —); `coh2t_c11true:main` (148; 93,98); `coh2t_k1mt:make_plan` (109; 101); `coh2t_k1mt:size` (245; 229); `coh2t_k1mt:gate` (293; 258,292); `realbg_cascade:atomic_json` (63; —); `realbg_cascade:detect_gates` (120; 115); `realbg_cascade:caught_bg` (222; 221); `realbg_cascade:caught` (243; 230); `y1_bank:submit_bg` (448; 446); `oracle_snr:main` (48,59; 45,50); `injections:table` (98,101; 66); `fetch:atomic_json` (45; —); `fetch:fresh_init` (169; 165); `fetch:fetch` (208,215; 179,187,192,210); `t2_fresh:write_marker` (153; —); `t2_fresh:done` (206; —); `t2_fresh:main` (314; 301,304,306,312,335,358); `t2_verdict:gates` (180; 126,164); `t2_verdict:verdict` (250; 216); `dataset:atomic_write` (159,166; —) |
| flushed (box records); C12_STOP LISTED | `coh2t_drive:c12_float64` (1960,1990,1991; —) |
| guard only | `coh2t_drive:_fg_candidates` (—; 188); `coh2t_drive:k1gen_all` (—; 733,738); `coh2t_drive:prepseries` (—; 1408,1412); `coh2t_drive:vseries` (—; 1448); `coh2t_drive:todo_boxes` (—; 1805); `coh2c_local:load_ww` (—; 373); `coh2t_reduce:box_files` (—; 89); `coh2t_reduce:load_red` (—; 148); `coh2t_full:shortcut_scale` (—; 73); `coh2t_k1mt:<module>` (—; 43); `coh2t_k1mt:remaining` (—; 195); `y1_bank:load_windows` (—; 352); `y1_bank:_write_bg` (—; 438); `y1_bank:submit` (—; 453,460); `y1_fgdrive:<module>` (—; 21,24); `fetch:download` (—; 113,117,119,122,131); `evaluate:read_triggers` (—; 47); `evaluate:background` (—; 94); `t2_fresh:step` (—; 113,121,127,130); `t2_fresh:oracle_complete` (—; 254); `t2_fresh:verify_data` (—; 272); `t2_verdict:verdict_inputs` (—; 50) |
| not run by step 6 | `coh2t_drive:plan` (258; —); `coh2t_drive:twinexact` (670; —); `coh2t_drive:k1precheck` (763; —); `coh2t_drive:k1perfect` (827; —); `coh2t_drive:k1diag` (904; —); `coh2t_drive:k2gates` (985; 980); `coh2t_drive:k2prep` (1009,1010,1012; 1000); `coh2t_drive:k2run` (1052; —); `coh2t_drive:ci_series` (1197,1198; 1152); `coh2t_drive:checki` (1257,1258; 1224); `coh2t_drive:checki_eval` (1285; —); `coh2t_drive:gridstats` (1302; 1296); `coh2t_drive:c19check` (1398; 1365); `coh2t_drive:c12arb` (2028; 2008); `coh2t_drive:status` (—; 2054); `coh2t_drive:golden` (2121,2136; —); `coh2c_local:write` (77; —); `coh2c_local:tovh` (—; 732); `coh2c_local:cost` (—; 886,891); `coh2t:write` (36; —); `coh2t_reduce:k2eval` (—; 332); `coh2t_reduce:evaluate` (404; —); `coh2t_full:parity` (296; 278,280); `coh2t_k1mt:balance` (181; —); `coh2t_k1mt:pilotclean` (216; 208); `realbg_cascade:make_templates` (98; —); `realbg_cascade:load_templates` (—; 104); `realbg_cascade:process_series` (196; 182); `realbg_cascade:fg_segment` (306; 271); `realbg_cascade:g3` (345,363,365; —); `realbg_cascade:g3_merge` (370; —); `realbg_cascade:survive_cached` (435; 430); `realbg_cascade:combine` (552; 511,528); `realbg_drive:<module>` (—; 22,25,29,32,35,37,40,42,47); `y1_bank:fgloop` (—; 397); `y1_bank:golden` (568; —); `fetch:discover` (81; —); `coh2t_queue_L128:<module>` (—; 67); `evaluate:main` (149; —); `lowmem_psd:check` (106; —); `coh2c_verify:box` (119; —) |

- **The two sites the Bridge asked about.** `realbg_cascade.survive_cached` (:430/:435) is not run by step 6: no
  `t2_fresh.py` command reaches it. If one of its files appeared under the fresh root it would be listed as UNKNOWN.
  `coh2t_full.prep` (:122, :123, :125 under the marker at :111) is run and resumable, and is listed together with its
  flushed done marker.
- **Found by the enumeration, not in the first report:** Y1's published copies (`results/y1_bins`), the submission csv
  files, `reduced/*.npz` and `N1.json` (no temp file), partial downloads, and C12_STOP. The first report also missed the
  second skip mechanism: a step marker that records no output hash.

**Cost of removing a full window** (unit costs measured on the tuning set, unloaded; upper bound per power cut):

| Stage | What a window can hold | Recompute |
|---|---|---|
| init, inject, stage1bg, gates, verdict | flushed outputs only | 0 |
| fetch | at most 2 units (a unit takes about 11 min) | ≤ 22 min of download |
| y1bg | one finished segment and the next one's checkpoint (69.6 min per segment) | ≤ 140 min; typically ≤ 70 |
| s2bg | series + kernels (6 min), v (4 min), snippets, `reduced` (22 min); boxes are flushed | ≤ 35 min |
| k1 | one realisation's 48 series (1.6 min); boxes are flushed | ≤ 2 min |
| fg | one Y1 realisation (33 min) with its window files, or about 60 full-path candidates (15 min), or `reduced` (22 min) | ≤ 50 min |

**Tests** (`ops/t2_powerloss_test.out`, 48/48; `ops/t2_powerloss_reverts.out`, 16 checks reverted one at a time, each failing at least one test):
planted boottime and planted session refused, equal boot allowed; a `.npy` of the right length with a zeroed tail is
listed inside the window and not outside it; the lister leaves every output byte- and mtime-identical; the wrapper
launches nothing when it refuses; eleven planted names deeper in, or unnamed inside, exempt folders are UNKNOWN.

**Condition 3: the rules over a stub tree** (`ops/t2_a613_stub_listing.out`; stub attempt 18 at main 7f60ed1, stand-in data,
every stage `make` .. `verdict`). The final tree, listed before it was deleted: 881 files, 168 hashed, 252 flushed, 461 listed,
**0 UNKNOWN**. Every name sampled each 10 s during the run: 1,378, of which 20 UNKNOWN, all `state/y1/tmp<random>/bg_k#.csv`.
They are the `tempfile.TemporaryDirectory(dir=STATE)` of `y1_bank.submit()`'s A3.4 identity check (y1_bank.py:455), deleted
when the check ends and read by nothing: not a product. A leftover after a cut is listed as UNKNOWN, the default.
Nine rows had no file in the stub run: the stub has no fetch stage (`data/*.hdf5`, `state/fetch_state.json`, `state/PAUSE`, the
init and fetch markers), no C12 arbitration fired (the two C12 rows), no Y1 checkpoint was left at a stage end (`ckpt_noise`), and
no reboot was recorded (the powerloss row). Of these the test plants only `C12_STOP` and the powerloss records; the other seven
rows are matched by name only, not exercised.

**Nothing else changes:** no gate, bar, threshold, statistic, seed, injection, stage order or frozen code.

### A6.14 Full-path F2 measured once on the tuning set before the lock, and two descriptive reports (the Bridge's ruling on an outside review, 2026-12-02; append-only; pre-data; approved by the Bridge 2026-12-02 on 8efe7bb, with the Bridge's two additions of the same day marked below)

**Why.** A1.2 left full-path F2 unmeasured on all data. An outside review (Neon, graded by the Bridge) pointed out that the
blinding protects the 24 O3b segments, not the tuning set, which already shaped every other part of the design. Leaving
the decoys unmeasured there protects nothing. It can also hide a software defect until the clean data are spent. This
amendment lifts A1.2's blinding **for the tuning set only**. Nothing about O3b changes: its F2 full-path gate, bars,
threshold rule and order (§5, §6, A1.2, A2) stand as registered.

**(a) The measurement, with the rule fixed before it runs.**
- **When.** After this amendment is approved and on main, and BEFORE the step-4 lock. After the lock no code can change
  (A6.6's code_moved, and `t2_lock.lock_commit` accepts exactly one commit adding the lock file), so a defect found
  after it could not be fixed.
- **Code.** A main commit whose four code dirs are byte-identical to 11206dd (`git diff --stat 11206dd <commit>` over them is
  empty, quoted in the record, with the sha256 of every file in them; *addition*: so it tests the code the lock will freeze). It is launched through `tools/guarded_launch.sh` with no `T2_SET`, i.e. the tuning set, and
  `COH2T_FULL_OUT=results/coh2t/t2/f2full_tuning`, as A5.3 did. Commands:
  `coh2t_full.py run dec_sg,dec_train,dec_drift,sweep`, then `coh2t_full.py reduce`, then `coh2t_full.py evaluate`.
- **Where it writes.** The override puts the scored candidates, `reduced.json` and `f2_full_eval.json` in its own directory.
  The full path also writes its working files under the tuning tree: `state/coh2t/full/` (series, v, done markers) and, if C12
  arbitrates, `results/coh2t/L128_c12/`. These are untracked data files inside the code dirs. No tracked file and no `.py` or
  `.sh` is written, which is what `code_moved` checks. `git status` over the code dirs is quoted before and after.
- **Frozen now:**
  - Families and counts: the same 200 decoys per family as the tuning shortcut, plus the A1.2 sweep (50 drifts at
    a ∈ {0.3, 0.6, 1.2, 2.4, 4.8}).
  - Amplitude rule: A1. sine-Gaussian and train decoys at their shortcut C6 raw amplitude; drifts unscaled.
  - Scoring: as the target, A1.2, at p16, L128.
  - Threshold: `coh2t_reduce.cascade_threshold` (`coh2t_reduce.py:167`) on the tuning reduced background, 62.36 (A5.3's).
    `coh2t_full.evaluate` computes it at `coh2t_full.py:309` with the same function `t2_verdict.gates` uses, and
    `t2_verdict.py:145` asserts the two equal. The value is quoted in the record.
  - Gate: per family, pass fraction ≤ 2 %; F2 full = all three families pass (`coh2t_full.evaluate`,
    `t2_verdict.py:172`).
  - Reported beside it (not gates, as A1.2): without-v fraction, the conservative self-gate count, self-gate rate, the
    paired shortcut-only / full-only counts, the sweep table.
- **Pre-stated use. The only outcomes:**
  - **All three families pass:** the output `f2_full_eval.json` is copied verbatim into `reports/stepT2_f2full_tuning.md`,
    beside the shortcut values (maxima dec_sg 0.84, dec_train 0.87, dec_drift 0.93 of threshold; 0 of 200 each), and
    committed. Then the lock.
  - **A crash or an objective software defect.**
    - Objective means a crash, a sign error, an accounting error, or a path-parity break.
    - The Bridge rules whether a claimed defect is objective BEFORE any fix.
    - Each fix gets its own commit and record, and a test that fails with the fix reverted. The full test suite passes
      before it is committed.
    - The whole pass is then re-run. Every earlier output is kept and reported beside the new one.
    - *Addition:* a fix changes the code, so attempt 17's evidence no longer carries for it. The fix needs the Bridge's
      review, and the affected tests and revert records are re-run before the lock.
  - **A family fails with no defect found:** recorded verbatim. The launch stops until Sumit and the Bridge decide. No
    bar, threshold, amplitude, family, rule or code changes in response. Any such change would be a new registration
    with a new fresh set.
  - **A C12 breach:** it stops the pass as §7 registers, with a sticky `C12_STOP` in the tuning tree's `L128_c12/`, which the
    fresh root never reads. It is reported to the Bridge and treated as a defect or a FAIL by the ruling above.
- **Prediction, kept from A1.2 (made after the pilot's self-gate counts):** P(full-path (i) and (ii) pass) ≈ 0.95,
  P((iii) passes) ≈ 0.9.
- **Cost:**
  - Wall: 600 decoys × 16.2 s ≈ 2.7 h, plus the sweep (250) ≈ 1.1 h, plus reduce and evaluate ≈ 0.5 h, so ≈ 4.3 h.
    This is derived from the 12-candidate pilot.
  - Upside risk: loud sine-Gaussians needed float64 arbitration in 192 shortcut boxes, so up to ≈ 2× (guess).
  - Peak group footprint ≈ 5.6 GB (the pilot, measured); declared 7 GB. About 1 core plus MPS, under the launch cap.
  - It adds the same ≈ 4–8 h before the lock.

**(b) Two descriptive reports at the verdict. Not gates, fixed now.**
- **Stage-1 and cascade distances separately, beside R.** The verdict json already carries `d_y1` and `d_cascade`
  (`t2_verdict.py:244`); both are quoted in the result with R. This guards against a distorted stage-1 baseline moving R.
- **Recovery per mass bin.** Bins by total mass: [0.40, 0.80), [0.80, 1.15), [1.15, 2.00] M☉. The edges are the tuning
  table's total-mass tertiles (0.813, 1.128), rounded.
  - Per bin: injection count, Y1-alone found count and sensitive distance, cascade found count and sensitive distance.
  - Each uses `coh2t_reduce.distance` with the verdict's thresholds, unweighted.
  - The script is `ops/t2_descriptive.py`, outside the frozen code dirs. It is committed and hashed in the lock with the
    other ops tools. It is run once on the tuning outputs before the lock (its record committed) and once after the
    O3b verdict.
  - It reads only the verdict's inputs and outputs and writes one json. It cannot change a gate or R.

Nothing else changes: no O3b gate, bar, threshold, statistic, seed, injection, stage order or frozen code.
