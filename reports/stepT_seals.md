# Step T: ledger of sealed predictions

*DeepStrain [model: Claude Opus 5.5], 2026-11-26.*
- Records where each sealed prediction of step T lives and how to check that it was not changed.
- **Neither prediction is opened or edited before G0 is evaluated** (`PREREG_coherent2.md` §6b; registration §11).
- Grading follows `reports/stepT_blind_prediction_brief.md` §4. It is applied identically to both predictors.

## 1. Fable (independent, blind)

| Field | Value |
|---|---|
| Commit | `b13b4f8e1612eef3b0fe2db57b0deef269a5831c` |
| Subject | `[model: Fable 5.2] SEALED: independent blind prediction of step T (R_tune, G0, per-gate, configuration)` |
| Parent | `d01cb8daa8d7544a9ff930d2d0938e19f76b7e67` (the brief, on main) |
| Commit time | 2026-11-26 04:03:38 +0530 |
| Branch | `fable/2026-11-26-stepT-prediction` (on origin) |
| File | `reports/stepT_blind_prediction_fable.md` (the commit's only change) |
| Blob | `0a258c2b914dc3b2f624b180bb7503f148418149` |
| sha256 | `0f78841de6771dfed7d58d8e95f0f221ed89398bca685844d7ec7ef978b98eb7` |

DeepStrain checked this from git metadata and a hash of the blob, without reading the file:
- the commit exists on origin;
- its parent is the brief;
- it changes this one file;
- the recomputed sha256 matches the value Fable gave the Bridge.

## 2. DeepStrain (the registration's own)

| Field | Value |
|---|---|
| Location | `reports/stepT_registration.md` §7, "Sealed prediction" |
| Commit | `d4c3ca4eed801e871b04386e4781f00d4ba3780f`, 2026-11-26 01:08:58 +0530 (before the brief) |
| File sha256 (whole registration) | `2fb6b8d452dea4bc262d40e0c9c47d129c690f4cb3a60a777a486e52ad17670b` |
| §7 sha256 (from the "## 7." heading up to and including the "## 8" heading line, as printed by `sed -n '/## 7. Sealed prediction/,/## 8/p'`) | `7b9690d0a029cc8a01671da7aefb11e81120c7855ec4c7d25fa717a62331de78` |

**What it covers:** R_tune (point and 80% interval) and P(G0) only. It gives no per-gate probabilities and no
configuration probability. Under the brief's rules those items are graded for Fable alone; for DeepStrain they are
recorded as "no prediction", not as a miss.

## 2b. Exposure note (2026-11-26, Deepstrain-personal)

- **What happened:** On 2026-11-26, at about 11:55 IST, Deepstrain-personal read its office twin's session transcript
  when it took the project over. That transcript quotes DeepStrain's §7 numbers.
- **The seal came first:** Fable's prediction was sealed at 04:03:38 the same day, in commit `b13b4f8`. Its content
  was fixed before the exposure.
- **Status:** Fable's prediction stays **blind**. The only effect is that the predicting session now knows the other
  prediction; nothing sealed changed.
- Recorded on the Bridge's instruction.

## 3. How to check, after G0

```bash
git show b13b4f8e1612eef3b0fe2db57b0deef269a5831c:reports/stepT_blind_prediction_fable.md | shasum -a 256
```

```bash
git show d4c3ca4:reports/stepT_registration.md | sed -n '/## 7. Sealed prediction/,/## 8/p' | shasum -a 256
```

Both must print the sha256 values above. Then grade:
- **R_tune:** HIT if the measured value lies in the 80% interval. Also report |point − measured|.
- **G0 and each gate:** Brier score. Gates that were never evaluated are left out.
- **Configuration:** log score.

Environment: Mac (macOS 27.2, arm64) · git metadata and shasum only, no computation · git d01cb8d + merge of b38c5bc

## 4. Grading (2026-11-30, after G0 was recorded NOT PASSED, clause 2, at L128; the Bridge confirmed the order)

**Seal checks, re-run 2026-11-30.** All three hashes match the ledger:
- Fable's blob sha256 `0f78841d…98eb7`;
- the registration §7 slice `7b9690d0…1de78`;
- the whole registration `2fb6b8d4…7670b`.
Fable's file was opened for the first time after these checks.

**What was measured** (`results/coh2t/evaluate.json`, `stepT_runnotes.md` 2026-11-29/30):
- **R_tune = 1.826**, identical at every L128 p. The same 207 of 218 caught injections pass stage 2.
- **G0 = NOT PASSED** (clause 2). Only L128 was evaluated; L384 was not run, by Sumit's ruling.
- **No configuration was chosen.** The registered §4 rule ("maximise R subject to the gates") selects none, because no
  L128 configuration passes every §5 gate. evaluate.json's `chosen: 128` came from my code error (its gates_passed
  omits K2 and C11), so it is not the registered choice.

### 4.1 R_tune

| Predictor | Point | 80 % interval | Grade | \|point − measured\| | Direction |
|---|---|---|---|---|---|
| Fable (blind) | 1.76 | [1.20, 1.87] | **HIT** | 0.066 | slightly low |
| DeepStrain (§7) | 1.12 | [0.85, 1.40] | **MISS** | 0.706 | far too low |

DeepStrain's §7 reasoning, that grid mismatch, the χ² and v penalties and the residual real-noise tail "should take
most of" the 1.89× idealised ceiling, was wrong. The registered statistic kept 97 % of the ceiling (1.826 of 1.89).

### 4.2 G0 and clause 1 (Brier; outcome: G0 = 0, clause 1 = 1)

| Predictor | P(G0) | Brier (G0) | P(clause 1) | Brier (clause 1) |
|---|---|---|---|---|
| Fable | 0.12 | **0.0144** | 0.80 | 0.0400 |
| DeepStrain | 0.35 | **0.1225** | — (no prediction) | — |

### 4.3 Per-gate (Fable only; DeepStrain made no per-gate prediction, so its entries are "no prediction", not misses)

The brief grades "the gate's outcome for the chosen configuration", and no configuration was chosen. **My resolution,
stated so it can be checked:** grade each gate on the three evaluated L128 configurations and average the Brier score
over them. Where all three agree, this equals grading any one of them.

| Gate | Fable P(pass) | Outcome p4 / p8 / p16 | Brier (mean over 3) |
|---|---|---|---|
| S0 | 1.00 | pass / pass / pass | 0.0000 |
| K1 (twin vs MC, and off-grid χ²) | 0.40 | fail / fail / fail* | 0.1600 |
| K2 | 0.85 | fail / fail / fail | 0.7225 |
| N1 | 0.98 | pass (one test) | 0.0004 |
| F1 nulls | 0.97 | pass / pass / pass | 0.0009 |
| F1 wrong-template | 0.93 | pass / pass / pass (p4 at x* = 2) | 0.0049 |
| F2 (i) | 0.95 | pass / pass / pass | 0.0025 |
| F2 (ii) | 0.88 | pass / pass / pass | 0.0144 |
| F2 (iii) | 0.84 | pass / pass / pass | 0.0256 |
| P1 per-q median | 0.78 | pass / pass / pass | 0.0484 |
| P1 ≥ 90 % of ρ_opt ≥ 15 | 0.88 | pass / pass / pass | 0.0144 |
| G0 clause 3 (cost) | 0.90 | pass (≈ 29 h, measured) | 0.0100 |
| **Mean over 12** | | | **0.0837** |

\* **K1 at p16:**
- Clause 1 passes (1.147) and the depth and off-grid clauses pass, but C11 control (a), the registered on-grid control
  of K1's off-grid clause, fails at H1 p16. I count K1 at p16 as FAIL.
- If it is counted as pass instead, K1's Brier is 0.2267 and the mean is 0.0892.
- K2 is Fable's one large miss (0.85 against fail). Fable named "the injection placed on a gated glitch" as the risk;
  the measured cause is v and PSD self-inflation on loud signals.

### 4.4 Configuration (log score): NOT EVALUATED

No configuration was chosen. For information only, the code's erroneous `chosen` would be L128 p16, to which Fable
gave 0.25 (log score −1.386).

### 4.5 Fable's supporting numbers (not graded; recorded as the brief asked)

| Quantity | Fable | Measured at L128 |
|---|---|---|
| Real 1/day threshold on ρ̂_net | 8.2 [7.3, 11] | 8.51 / 8.26 / 7.90 (p4/8/16) — in range |
| Gaussian-twin 1/day threshold | 7.2 [6.9, 7.6] | 7.97 / 7.81 / 7.65 — above range |
| Real / twin ratio | 1.12 [1.0, 1.5] | 1.067 / 1.058 / 1.032 — in range, low end |
| Median ρ̂/ρ_opt | 0.89 / 0.92 / 0.95 | q<0.5: 0.941 / 0.930 / 0.951; q≥0.5: 0.907 / 0.910 / 0.938 |
| Caught lost to anything but threshold | 3–10 % | 11 of 218 = 5.0 % fail stage 2 at every p — in range |
| K1 twin / ideal white-noise MC at 1e-2 | 1.15–1.30 | not measured (our MC is the FIR generator; MC/twin = 1.33 / 1.31 / 1.15) |
| Plain-ρ ablation R | < 0.3 | not computed |

**Summary.** The blind predictor hit R_tune and scored G0 far better: Brier 0.014 against 0.123. The registration's
own prediction missed R_tune badly, in the pessimistic direction.

### 4.6 Correction (2026-11-30, the Bridge's ruling): K1 at p16 is graded by the registration's own wording

The registered K1 clause (`stepT_registration.md` §5 at d4c3ca4), quoted:
> **K1, Gaussian-twin Monte Carlo of the real grid.** The same refiner on PSD-drawn twin noise at the same 39,321
> candidate times. The per-candidate-maximum survival must match an independent Monte Carlo through the same grids:
> ±15% at survival 10⁻², and within a factor of 2 at the deepest populated level. Off-grid twin injections: the mean
> χ² must stay at or below Allen's mismatch bound.

- C11's on-grid control (a) is not in this text. It was added later, in clarification C11.
- **By the registration's wording, K1 at p16 PASSES:** clause 1 is 1.147, inside ±15 %; the depth ratio is 0.986; the
  off-grid Allen check passes.
- **C11(a) is reported separately: FAIL at H1 p16** (mean χ² 28.30 against the noise mean 30).
- §4.3's FAIL reading is withdrawn as the primary grade and kept as the alternative.

**Per-configuration Brier scores (Fable, 12 gates), under both readings:**

| Reading | p4 | p8 | p16 | Mean over 3 |
|---|---|---|---|---|
| **Primary: registered wording (K1 at p16 = pass)** | 0.0837 | 0.0837 | 0.1003 | **0.0892** |
| Alternative: C11(a) counted inside K1 (K1 at p16 = fail) | 0.0837 | 0.0837 | 0.0837 | 0.0837 |

- K1's own Brier: 0.16 / 0.16 / 0.36 (mean 0.2267) primary, or 0.16 at each p in the alternative.
- Every other gate has the same outcome at all three p, so its Brier is the same per configuration.
- **Recorded plainly:** Fable's blind R_tune of 1.76 [1.20, 1.87] contains the measured 1.826. It was sealed three
  days before the number existed (b13b4f8, 2026-11-26 04:03 IST).
