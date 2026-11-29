# T2 §3 diagnoses on the tuning set: results (2026-11-30)

*DeepStrain [Claude Opus 5.5]. These are pure reads of stored L128 outputs, run on the Bridge's ruling (Neon fix 2).
The predictions are in T2 draft §3, committed before these numbers were opened: branch `stepT2-registration-draft`,
61ea8d8, §3 unchanged since. Artifacts: `results/coh2t/t2diag/k1d1.json` and `k1d2_cd1.json`. No fresh data touched.*

## K1-D1: the clause-1 ratio for each ablation (MC survival at the twin's 1e-2 point, over 1e-2)

| Statistic | p4 | p8 | p16 |
|---|---|---|---|
| plain ρ_net | 1.041 | (same) | (same) |
| χ² only (v = 1) | 1.164 | 1.132 | 1.106 |
| primary (χ² + v) | **1.329** | **1.314** | **1.147** |

- **Prediction (plain within ±5 %): HIT** (1.041).
- **Prediction (the excess appears once χ² enters, ≥ 1.2 at p4 and p8, P = 0.6): MISS.** χ² alone gives
  1.16 and 1.13.
- **Most of the excess enters with v.** Not predicted.

**Mechanism (read from the design, C10 §2, and the reducer):**
- The twin is evaluated at the Y1 background candidate times. The MC samples "a random valid time in
  [392, 4,088] s" of the same segments.
- Both are scored with the REAL data's v series at their own times (`coh2t_reduce.reduce`, `v_at`).
- Y1 candidate times sit where real v is elevated. The median per-candidate v effect (score_p ÷ score_chi2only) is
  0.982 for the twin against 0.994 for the MC; p99 is 1.136 against 1.097.
- So v penalises the twin's bulk more than the MC's, and the MC's survival at the twin's 1e-2 point rises.
- **This is a K1 design defect.** The comparison mixes a real-data v sampling difference into a test of the
  refiner's Gaussian-noise behaviour.

## K1-D2: noise χ²_r mean at the anchors (the best template, and for L1 the best lag), MC over twin

| | p4 | p8 | p16 |
|---|---|---|---|
| H1 | 1.0085 | 1.0050 | 1.0043 |
| L1 | 1.0038 | 1.0006 | 1.0007 |

- **Prediction (MC higher by about 1–3 % at p4 and p8, less at p16): direction HIT, magnitude MISS.** The measured
  excess is 0.4–0.9 % in H1 and ≤ 0.4 % in L1.
- This is the χ²-only residual. It is consistent with the χ²-only clause-1 ratios of 1.11–1.16, through the tail's
  steepness.
- 21 twin box files hold no χ² arrays (boxes with no valid candidate) and were skipped.

## C-D1: noise-only χ² mean at the selected peaks, against 2(p − 1)

| | p4 (6) | p8 (14) | p16 (30) |
|---|---|---|---|
| twin H1 | 4.715 (0.786) | 12.018 (0.858) | 27.188 (0.906) |
| twin L1 | 4.619 (0.770) | 11.878 (0.848) | 27.242 (0.908) |
| MC H1 | 4.755 (0.793) | 12.079 (0.863) | 27.306 (0.910) |
| MC L1 | 4.637 (0.773) | 11.885 (0.849) | 27.261 (0.909) |

The standard errors are ≤ 0.017.

- **Prediction (noise-only also below 2(p − 1) at p16, by a similar fraction): HIT on the direction.** The size is
  9 % against C11(a)'s 5.7 %. With a signal present, the peak is less noise-selected, so a smaller deficit is
  expected.
- **So C11(a)'s failure lies in peak selection, not in the χ² normalisation.** Maximising |z| over the grid and the
  ±1-s lags picks noise realisations with low χ². The frozen control measures at that peak, and its bar,
  |mean − 2(p − 1)| ≤ 3·SE, assumes no selection.
- C-D2, the true-lag check, was registered as needed "only if C-D1 is ambiguous". C-D1 is not ambiguous, so C-D2 is
  not run here.

## What this changes (sent to the Bridge before T2 is rewritten)

- K1's clause-1 failure at p4 and p8 is mostly a v time-sampling mismatch in the K1 design. The residual from the
  generator's χ² is 0.4–0.9 %.
- C11(a)'s failure at H1 p16 is the expected peak-selection bias of a control measured at the noisy peak.
- Neither diagnosis points at the search statistic itself. Both point at how the controls were built.
