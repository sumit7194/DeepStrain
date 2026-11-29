# DRAFT registration T2: coherent second look, full-path injections, judged on fresh segments only

*DeepStrain [Claude Opus 5.5], DRAFT 2026-11-30, for the Bridge's review and one reader. Not committed to main. Written
after Sumit's rulings via the Bridge (2026-11-30): path A, with the condition that the plan is judged only on fresh
segments. No number in it comes from data not already reported. Seals untouched (`stepT_blind_prediction_fable.md`,
0f78841d…).*

## 0. What T2 replaces, and why it is a new registration rather than an amendment

- Step T's §11 reads: "FAIL otherwise, with no exceptions: STOP, record 'G0 not passed'…". **G0 is recorded NOT
  PASSED (clause 2) at L128** (`stepT_runnotes.md`, 2026-11-30), with the K2 diagnosis attached (`stepT_k2_note.md`).
- §11 allows no amended G0. So T2 is a new registration. It keeps the frozen plan's design except where §2 below says
  otherwise.
- **Removed from T2: any tuning-set go/no-go.** Step T's G0 role is not recreated. T2 is judged only by its gates and
  verdict on the fresh segments (§4, §5). Tuning-set data are used only where §3 says: to diagnose the two L128 gate
  failures and to fix declared settings before any fresh step. Nothing in L128 is re-read to judge T2.

## 1. The fresh segments (named here; sealed until this registration is committed)

- **Selection rule:** the frozen rule, verbatim from `PREREG_coherent2.md` §2.
  - GWOSC H1_DATA ∧ L1_DATA;
  - ≥ 64 s from any GWTC-2.1 confident or marginal event;
  - GPS in [1249000000, 1253977218];
  - excluding every GPS already used anywhere in the repo: benchmark test and dev, `data/manifest.json`, the Build C
    and N5 coincident lists, and the device_stream O3a pool;
  - 24 picked evenly spaced, extending backwards after DEV_FROM if fewer than 24 are eligible.
- **The list is not drawn yet.** Drawing it touches GWOSC metadata (timeline segments) only, with no strain: about a
  minute, a few MB.
  - **Proposed:** I run it after the Bridge's OK and paste the 24 GPS here before commit. The selection script and its
    output are committed with T2.
- **Sealing, from commit until each step needs them:**
  - no strain is fetched until T2 is committed;
  - strain is fetched and hashed only, and its sha256 is recorded at fetch;
  - no plot, statistic or spectrum of fresh strain is computed until §3's diagnoses and settings are themselves
    committed (step order in §6).
- **Fresh injections:** the frozen generator and distribution, seed **20261127** (declared in step T §4 and unchanged).

## 2. Method changes from the frozen plan

**C-A. Injections are scored on the FULL path.**
- Each fg and wrong-template injection is added to raw strain and conditioned from scratch:
  - its own gates (PyCBC `detect_loud_glitches` on the injected strain);
  - its own PSD (`lowmem_psd.estimate_psd`);
  - its own v (`calc_filt_psd_variation`, `coh2t.V_ARGS`).
- It is then scored by the unchanged engine. This is `coh2t_k2diag.py`'s V4 path, made the production path for these
  kinds.
- **Why:** the K2 diagnosis measured the linearity shortcut reading ρ̂ high by up to 3.1 % on loud signals (v and PSD
  self-inflation), which is outside its registered 2 % bar.
- **Cost, measured:** about 15–20 s per injection on CPU, so about 1–1.5 h for about 220 caught injections. (The
  diagnosis did 5 variants for 15 injections in 11 min.)

**C-B. K2 becomes a report, not a gate.**
- The frozen §4 K2 gate validated the shortcut. With C-A the shortcut is not used for injections, so its premise is
  gone.
- K2 is still run on the fresh set (the registered 15-injection design and stratification) and reported as the size of
  the shortcut's bias. It does not decide.

**C-C. Decoys (F2) stay on the shortcut.**
- Under the shortcut, decoys keep the noise's v, PSD and gates.
- The diagnosis shows that the full path lowers ρ̂ on loud additive content: v inflation, and gates that would catch
  loud decoys. So the shortcut is the stricter must-fail test.
- Decoy amplitudes follow C6 unchanged. The decoy-realism item (cap the C6 scale, or place decoys in-window) is
  recorded for L384 and is not changed here.

**C-D. One configuration, declared before any fresh step.**
- **L_max = 128 s.** Any larger L comes back to the Bridge, and through the Bridge to Sumit, with its cost, after §3
  (ruling 1d).
- **A single p, declared by the rule in §3.3.** The other two p values are reported as ablations and never chosen.
- This replaces the "best of 6" selection.

**C-E. Unchanged:** stage 1 (Y1 unchanged, r₁ = one per minute), the engine, grids, χ², v, the threshold
construction, the background construction, the bootstrap, N1, F1's bars, the C12 numerical gate with float64
arbitration, and the verdict bands of §5.

## 3. Before any fresh step: diagnose the two other L128 failures (tuning data, predictions first)

These are diagnoses, not judgements. They use stored L128 outputs only, with no new production run unless stated.
Each prediction is committed before its numbers are opened.

### 3.1 K1 clause 1 at p4 and p8

The observation: the MC survival at the twin's 1e-2 point is 1.329 at p4, 1.314 at p8 and 1.147 at p16, against the
±15 % bar.
- **Test K1-D1 (pure read).** The same clause-1 ratio for the ablations stored in both reduced files, `plain_net`,
  `score_chi2only_p*` and the primary `score_p*`, twin against K1 MC.
  - **Prediction:** plain_net within ±5 % (check (i) validated the FIR generator's PSD to 0.04 %).
  - **Prediction:** the excess appears once χ² enters (chi2only ≥ 1.2 at p4 and p8). P = 0.6.
  - **Alternative, P = 0.3:** the excess is already in plain_net, which would mean the two generators differ in
    tail shape rather than in χ².
- **Test K1-D2 (pure read).** The noise χ²_r mean and variance at the argmax template, twin against MC, per p and
  detector.
  - **Prediction:** the MC's χ²_r runs higher than the twin's by about 1–3 % at p4 and p8, and less at p16.
- **Reading rule.**
  - If D1 and D2 locate the cause in a generator property the frozen K1 design did not intend (for example the FIR
    filter's length or taper acting on the χ² bands), a fix is registered as amendment T2a, before any fresh step,
    and K1 is re-run on the tuning set under T2a. That re-run is a validation of the fix, not a judgement of T2.
  - If the cause is that the real χ² tail differs from Gaussian at these p, K1 stays as registered and §3.3's rule
    decides p.

### 3.2 C11(a) at H1 p16

The observation: the on-grid control's mean χ² is 28.30 against the noise mean 2(p − 1) = 30. The bar is 3·SE; the
other 5 detector × p cells pass.
- **Test C-D1 (pure read).** The same mean on the twin background candidates (noise only, at the argmax template and
  lag), H1 and L1, all p.
  - **Prediction:** the noise-only mean also falls below 2(p − 1) at p16, by a similar fraction. That would locate
    the cause in peak selection on noise, the subtlety the C11 read named, rather than in the signal.
  - **Alternative:** if noise-only sits at 30, the deficit is specific to on-grid injections.
- **Test C-D2 (small engine run, about 10 min, only if C-D1 is ambiguous).** 200 on-grid twin injections, χ² at the
  TRUE lag against the peak lag.
  - **Prediction:** at the true lag the mean is 30 within 3·SE.
- **Reading rule.**
  - A peak-selection cause means the control, measured at the peak, carries a known bias. T2a would then re-register
    it as "measured at the true lag", which is its stated intent ("must sit at the noise mean").
  - Any other cause is reported, and it rules out p16 under §3.3.

### 3.3 The rule that declares p, fixed now

- **p is the most-resolving value (16 > 8 > 4)** at which every tuning-set control in K1, C11 and P1 passes, under
  T2a if T2a exists.
- **If no p qualifies: STOP.** Record "T2 not started", and the fresh segments stay unopened.
- The rule uses only the tuning-set control outcomes, never R_tune: R_tune is identical at every p, 1.826, so it
  cannot inform the choice in any case.

## 4. Gates on the fresh set (all must pass, or no verdict)

The frozen §4 applies, with these changes:
- **K1 and the Allen off-grid check:** as frozen, plus any T2a fix.
- **K2:** report only (C-B).
- **F1:** wrong-template nulls on the full path (C-A).
- **F2:** shortcut (C-C).
- **P1:** on the full path.
- **N1:** as frozen.
- **C11's on-grid control** is added as a gate in its T2a form, if T2a exists. Otherwise it is added as registered.

## 5. Verdict (fresh set, f = 1/day): unchanged from the frozen §5

- **SURVIVES:** R ≥ 1.10 and CI_lo > 1.00.
- **DIES:** R < 1.00, or CI_hi < 1.10.
- **INCONCLUSIVE:** otherwise.
- One configuration only, so there is no selection factor.

## 6. Step order, each committed before the next begins

1. The Bridge reads this draft (one reader); then the fresh GPS list (§1); then T2 is committed to main.
2. The §3 predictions are committed; then D1 and D2 (pure reads); then results; then T2a if needed (draft → Bridge →
   main); then the K1 and C11 tuning re-validation, if T2a exists.
3. p is declared by §3.3 and committed, with the cost of the fresh run.
4. The fresh fetch, hashed only. Then Y0, Y1-bg, Y1-fg, S2 (full-path injections), the gates and the verdict.

## 7. Cost (the fleet rule: each limit beside its estimate)

| Step | Estimate | Peak | Device | Limits that can stop it |
|---|---|---|---|---|
| Fresh GPS selection (§1) | ~1 min | < 0.5 GB | CPU, network | none |
| §3 pure reads | minutes | < 1 GB | CPU | none |
| C-D2, if needed | ~10 min | ≤ 2.5 GB | MPS | job_guard pause only |
| K1 re-validation under T2a, if needed | ~25–37 h (8 MC rounds, measured 3.0–5.0 h each) | ≤ 2.2 GB | MPS | job_guard pause only |
| Fresh fetch | 8.3 GB, hours (GWOSC rate) | — | network | none |
| Y0 + Y1-bg + Y1-fg | ~1–2 h + 28.3 h + ~4.5 h (measured on the tuning set) | 2.6 GB | MPS | job_guard pause only |
| S2 fresh, L128 | ~29 h (measured in T: 29.7 h main + 1.05 h decoys − 1.85 h pauses) + ~1.5 h full-path fg | ≤ 4.3 GB | MPS + 1 core | none end the job; job_guard pauses; C12 stops at a box boundary |
| Fresh K1 (8 rounds) | ~25–37 h | ≤ 2.2 GB | MPS | as above |

**Total for the fresh run: about 90–105 h of wall time, about 4–4.5 days.** This includes K1 on fresh, which the
frozen §4 requires.

## 8. Predictions for T2's verdict (sealed with the commit, graded at the verdict)

- I write them at commit: R point, 80 % interval, P(SURVIVES).
- **Step T's two sealed predictions are now gradable**, since G0 has an outcome, "not passed":
  - the registration's own §7 prediction;
  - Fable's blind prediction, `stepT_blind_prediction_fable.md` (b13b4f8, sha256 0f78841d…).
- Proposed order: re-check both sha256 values, then grade them, BEFORE T2's predictions are written, so T2's
  predictions cannot borrow from them. The Bridge confirms the order.

## 9. What T2 cannot tell us

- It tests one configuration (L128, one p) on one fresh O3a realisation.
- It says nothing about L384, other noise eras, spins or eccentricity.
- K2's shortcut bias is measured and reported, but under C-A it no longer enters the statistic.
