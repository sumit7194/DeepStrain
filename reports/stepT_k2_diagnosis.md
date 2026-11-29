# Step T, K2 diagnosis at L128: predictions written before any diagnostic run (post-result, the Bridge 2026-11-29)

*DeepStrain [Claude Opus 5.5], 2026-11-29. Requested by Sumit via the Bridge ("diagnose first, no L384"). This is a
post-result diagnosis. It does not change any registered bar, and the K2 verdict at L128 stays FAIL as recorded in
`stepT_runnotes.md` (2026-11-29 22:37). Seals untouched.*

## What is already known (read before writing this file)

All values are shortcut / full − 1, over 12 injections (`results/coh2t/evaluate.json`).
- **ρ̂_net** is systematically high and grows with optimal SNR: about 0–0.2 % at SNR 10–23, 0.4–1.7 % at 28–37, and
  0.8–3.1 % at 61–67. Exception: inj 806 (SNR 64) is −0.2 % to +0.4 %.
- **χ²_r** deviates by ±1–3 % with mixed sign, at every SNR. Most of the failures are χ²_r failures.
- **inj 157 at p8:** the anchor differs between the two paths (0 against 1).
- The two paths share the grid, the anchors, p and L. They differ only in conditioning:
  - shortcut: the noise's gates, PSD and v, with the signal added after conditioning;
  - full: own gates, own PSD and own v, computed from noise + signal.

## Design: a conditioning factorial

Each variant is scored by the unchanged engine path (`candidate()`) on the same box. One factor is swapped at a time.
- **V0:** noise gates, noise PSD, noise v. This is the shortcut computed the long way: raw noise + signal, gated and
  whitened with the noise's own gates and PSD.
- **V1:** V0, but v is computed from the injected strain (noise-gated). v enters only ρ̂, so V0's engine outputs are
  reused.
- **V2:** noise gates, PSD estimated from the injected noise-gated strain, noise v.
- **V3:** gates detected on the injected strain, noise PSD, noise v.
- **V4:** own gates, own PSD, own v. This is the recorded "full" path.

Sample: the 12, plus 3 added by the completion rule below, so 15 in all. Each variant runs at L128 and scores all three
p. Outputs go under `results/coh2t/k2diag/`, never over `K2_L128.npz`.

**Completion rule (the registered 15), fixed here.**
- Draw from caught, valid fg candidates not among the 12.
- Use `np.random.default_rng([202611261, 5, 15])`.
- Take one injection uniformly from each of k2select's three chirp-mass terciles, in tercile order, any q.
- The 15-injection K2 is reported against the unchanged C18 bar and labelled post-result. It completes the registered
  sample; it is not a second chance at the bar.

## Predictions

**(a) Shortcut property, or a comparison artefact?**
- **a1, identity.** V0 reproduces the shortcut to ≤ 1e-4 relative on ρ̂_net, χ²_r(H1) and χ²_r(L1) for all 15.
  - Whitening is linear, so this holds by construction unless the comparison has a mechanical (template or
    normalisation) mismatch.
  - **This is the test that separates the two readings:** a V0 residual above 1e-4 means a comparison artefact.
- **a2, reproduction.** V4 reproduces the recorded full path for the 12 to ≤ 1e-4.
- **a3, ρ̂_net bias.** It is a property of the shortcut: conditioning is held fixed while a loud signal is present.
  - Among the single swaps, **v (V1) carries the largest share** for the 6 injections with optimal SNR above 25, and
    the PSD (V2) is second. P(v dominant) = 0.6.
  - |ρ̂_net deviation| rises with optimal SNR: Spearman ≥ 0.7 over 15.
  - The single-swap deviations add up to V4's deviation within 25 % for those 6.
- **a4, χ²_r scatter.** It comes from re-conditioning the noise (V2 PSD and V3 gates), not from v.
  - V1 leaves χ²_r unchanged exactly, because v does not enter χ²_r.
  - At optimal SNR below 25, V2 + V3 (in quadrature) account for ≥ 80 % of |χ²_r deviation|.

**(b) Does it shrink with L?** No.
- The v and gate effects belong to the data at the trigger time and do not depend on the template.
- The PSD effect is estimated analytically from the stored filters, with no engine run:
  - ε(f) = S_own/S_noise − 1 (from `wsnip`);
  - δρ/ρ ≈ −½ Σ ε(f) w(f), with w(f) the template's SNR density over [f(t_c − L), f_hi];
  - evaluated at L = 64, 128 and 384.
- **Prediction:** |δρ/ρ|_PSD(L384) ≥ (L128) ≥ (L64), i.e. it grows with L or stays flat.
- The analytic L128 value matches V2's measured raw network-ρ change within a factor of 2.

**(c) inj 157 at p8 is an anchor flip.**
- At a fixed anchor, 0 and 1 separately, the shortcut and full values agree within 3 % on ρ̂_net and both χ²_r.
- The top two anchors' network scores lie within 2 % of each other on at least one path.
- A fixed-anchor deviation above 5 % would refute the flip reading.

**(d) The 15-injection K2 at L128 FAILS the C18 bar at every p**, as the 12 already do.

## Cost and resources

Each variant is about the same as one k2run at L128: 0.10 h for 12 injections, measured. All variants together are
under 1.5 h, run serially on MPS under `run.sh` and job_guard, with a peak footprint of about 3.7 GB (the measured k2
gates child). Launched only within the Bridge's "diagnosis and the K2 rerun" permission.

## Addendum 1 (2026-11-29, about 23:45, before any diagnostic output was opened): the frozen-trigger test, first item

From Neon's outside read, relayed by the Bridge. It runs on the same 15 injections and reads only the stored outputs,
with no new engine run.

**Test F.** For each injection and p, take FULL's (V4's) winning anchor k_f and L1 lag d_f, and evaluate both paths
there. Log:
- ρ_s/ρ_f: raw network ρ, no χ² and no v;
- newSNR_s/newSNR_f: the χ²-reweighted value without v;
- v_f/v_s: the PSD-variation value at the frozen H1 and L1 times;
- ρ̂_s/ρ̂_f;
- χ²_r,s/χ²_r,f, frozen and at argmax;
- the gate lists diffed: `state/coh2t/k2/gates_<det>_<inj>.json` against the noise gates (zero compute).

Limits:
- The outputs store each side's winning grid template per anchor, so the template cannot be frozen across sides
  without an engine run.
- Where the two sides' templates at k_f differ, the case is counted as a template switch and reported. It is not
  forced.

**Neon's readings, written in advance:**
- **F1.** ρ̂_s/ρ̂_f ≈ √(v_f/v_s) and ρ_s/ρ_f ≈ 1: the bias is v(t) self-inflation.
- **F2.** ρ_s/ρ_f carries the trend: the bias is PSD contamination or gates.
- **F3.** The χ²_r scatter collapses when frozen: it is argmax switching.
- **F4.** The χ²_r scatter persists when frozen: it is PSD or gates.

**My predictions for F, consistent with a3/a4 above:**
- F1 holds for the loud injections: v explains ≥ 60 % of ln(ρ̂_s/ρ̂_f) for the 6 with optimal SNR above 25.
- For the χ²_r scatter I lean to F3 but am not confident: P(F3) = 0.5. The factorial's V2/V3 decides it if F is
  ambiguous.
- Normalised by ρ_opt², the v share should rise with chirp mass. This is Neon's mechanism. It is not tested in my
  committed list, so it is recorded as Neon's prediction.

**Headroom question (the Bridge): does K2's bias touch R_tune = 1.826?**
- R is set by which caught injections cross the cascade threshold, about ρ̂ ≈ 7.9 at p16 (thr 62.4 on ρ̂²).
- **Test H.** Fit the shortcut bias b(ρ_opt) from the 15, then rescale every fg score by 1/(1 + b) (a conservative
  correction toward the full path). Recompute R_tune and its CI at all three p with the unchanged evaluator code. The
  bootstrap is re-run with the same seeds.
- **Prediction:** at most 2 of the 207 passing injections cross the threshold, and R_tune moves by < 1 %. The
  injections near threshold have optimal SNR of about 8–25, where the bias is ≤ 0.2 %.
- **Scope:** this asks whether the K2 failure moves the HEADLINE. It does not change the K2 verdict, which stays FAIL
  at every p.

The other Neon items are recorded for the report rather than pre-registered:
- L_max does not shrink the ρ̂ bias (my b) agrees);
- p4 fails more often because χ²_r with 6 dof sits low;
- future bars could be SNR-aware, or an absolute χ²_r bound.
The citation (Mozzon et al. 2020, CQG 37, 215014) is to be read at source before any use beyond "PyCBC's v
normalisation exists".
