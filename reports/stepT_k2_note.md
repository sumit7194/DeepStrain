# Step T at L128: K2 diagnosis, cost, and the L384 decision (one page, for Sumit)

*DeepStrain [Claude Opus 5.5], 2026-11-30. Post-result. Predictions were committed before any diagnostic output was
opened (789b4ab, addendum 1 a888dfd). Seals untouched. Nothing else launched.*

## The L128 outcome, against the registered text
- **Headroom.** R_tune = 1.826 at every p. CI90 is [1.59, 2.19] at p4, [1.60, 2.19] at p8 and [1.58, 2.17] at p16.
- **K2 fails at every p.**
- **K1 clause 1** fails at p4 and p8; it passes at p16 by a margin of 0.003.
- **C11(a)** fails at H1, p16.
- **G0 is not passed at L128, and G0 is not graded**, because §4 chooses among six configurations and L384 has not run.
- **Two errors in my own code, unfixed and not rerun:**
  - evaluate's `gates_passed` omits K2 and C11;
  - k2select took 12 injections, not 15.

## K2 diagnosis
A conditioning factorial on the registered 15, each case scored by the unchanged engine:
- V0: the shortcut computed the long way;
- V1: v from the injected strain;
- V2: PSD from the injected strain;
- V3: gates from the injected strain;
- V4: the full path.

**The comparison itself is sound.**
- V0 matches the shortcut to 1.8e-5.
- The rerun reproduces the recorded K2 sides bit for bit.
- All 30 rebuilt noise series match the committed hash record.

**What the shortcut gets wrong.** It holds the data conditioning fixed while a loud signal is present. In the full
path, the signal feeds back into two places:
- **v**, PyCBC's short-time PSD-variation measure. This is the largest share in 14 of 21 loud cases.
- **The PSD estimate.** This dominates for the lowest-chirp-mass injection (668, Mc 0.20). So the v share rises with
  Mc, as Neon predicted.

The two effects add up to the total within 0.07 points. **Gates contribute nothing:** they are identical on both paths
in all 15.

**Size of the effect.** The shortcut's ρ̂ is high by:
- about 0–0.5 % at optimal SNR ≤ 23;
- 0.4–1.7 % at SNR 28–37;
- up to 3.1 % at SNR 67.

**The χ²_r scatter** (±2–3 %, mixed sign) comes from the PSD re-estimate alone. The PSD ratio is zero-mean, bin-level
jitter, with narrow spikes at lines.
- **This is not argmax switching:** 0 template switches in 45 frozen-trigger cases. Neon's reading F3 is refuted, F4
  holds, and my own lean toward F3 was wrong.

**Inj 157 at p8** is an anchor flip. Its top two anchors are 0.05 % apart on both paths, and at a fixed anchor the two
paths agree within 2.1 %.

**The K2 verdict on the registered 15 is FAIL at every p** (7, 4 and 4 failures at p4, p8 and p16), as predicted.

**Does it shrink with L? No.** v and the PSD act before any template is applied. The analytic template-weighted PSD
term is flat, or grows slightly, from L64 through L128 to L384. **So L384 is not expected to fix K2.** That is a
prediction, untested.

**Scorecard of my predictions:**
- a1, a2, c, d: hit.
- a3: hit on the mechanism, missed on Spearman (0.56–0.63, against ≥ 0.7).
- b: hit on the direction, missed on magnitude.

**Open:** a near-constant +0.2 % raw-ρ offset on every injection with ρ̂ ≳ 13. It is 3–20× larger than the analytic
PSD estimate and has no identified cause. It is a tenth of the 2 % bar.

**Does K2's failure touch the headline? No.**
- Test H took the fitted bias, b = 3.4e-6·ρ_opt², and divided every fg score by (1 + b)².
- R_tune and its CI were identical at all three p, and 0 injections crossed the threshold.
- The passing injection closest to threshold is 4.2 % above it in score, at ρ_opt 9.6, where b ≈ 0.03 %.
- The background contains no signal, so the bias cannot move the threshold.

## Cost (clause 3), from T's measured wall time
- **Fresh second look at L128:** 29.7 h main pass + 1.05 h decoys − 1.85 h of guard pauses ≈ **29 h**, measured
  under contention. That is inside 120 h by 4×. **Clause 3 passes at L128.**
- **At L384:** about 36 h, scaled from L128 by the cost model's 1.25 ratio (not measured).
- **The L384 tuning stage itself:** about 39 h (main, decoys, Allen) plus about 37 h (K1), so **about 75–80 h**,
  roughly 3.2 days.

## Recommendation on L384
**Do not run L384 under the current registration.** K2's cause sits before the templates are applied, so L384 is
expected to fail K2 as well. Under §11 a K2 failure fails G0 with no exceptions, so about 80 h would buy nothing
decisive.

**Proposed path: run after a registered fix, as an amendment written before any further number.**
1. Score injections through the full path (each injection conditioned with its own gates, PSD and v) instead of the
   shortcut. That makes the statistic used for injections the true one. The measured cost is about 1 h for 218
   injections. K2 is kept as the documented size of the shortcut's bias.
2. Before L384, diagnose the two remaining L128 failures as cheap reads, with predictions first:
   - K1 clause 1 at p4 and p8 (+31–33 %);
   - C11(a) at H1 p16 (mean χ² 5.7 % below the noise mean).
   A fix that only rescues K2 does not rescue L128: p4 and p8 fail K1, and p16 fails C11(a).
3. Then decide on L384.

**Honest fallback:** stop here, record "G0 not passed (clause 2)", and leave the fresh segments unopened. The 1.8×
tuning-set headroom is real and robust to K2's bias, but it is not a result.

**The choice is Sumit's:** (A) the fix path, or (B) stop.
