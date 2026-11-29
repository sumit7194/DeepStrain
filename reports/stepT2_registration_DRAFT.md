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

## 1. The fresh segments: O3b (era change forced by exhaustion; named here; sealed until this registration is committed)

**Why O3b (Sumit's ruling via the Bridge, 2026-11-30, option A).**
- The frozen rule (`PREREG_coherent2.md` §2), applied verbatim to O3a, leaves **1 eligible segment of the 24
  needed**. Over [1249000000, 1253977218], 596 H1∩L1 files are eligible; the benchmark test set removes 24 and the
  device_stream O3a pool 595, by overlap. The backwards extension cannot help: the device_stream pool (2 × 1,196
  windows of 4096 s) spans all of O3a, 1238166018–1253977218. Run: `benchmark/fresh_select.py`, log
  `benchmark/fresh_select.log`, GWOSC metadata only.
- **The era change is forced by that exhaustion.** It was decided before any O3b metadata or strain was looked at:
  this §1 is committed before the O3b count is run.
- **Every other clause of the rule is unchanged.**
- **The single leftover O3a segment (GPS 1253326848) is NOT used.**

**The rule for O3b, verbatim except for the era and its catalogue:**
- GWOSC H1_DATA ∧ L1_DATA, whole GWOSC files of 4096 s (as `fetch.coincident`);
- ≥ 64 s from any **GWTC-3** confident or marginal event: GWOSC catalogues `GWTC-3-confident` and `GWTC-3-marginal`.
  GWTC-3 is LVK, PRX 13, 041039 (2023), doi:10.1103/PhysRevX.13.041039, checked at Crossref 2026-11-30.
- GPS within the O3b run span, as GWOSC's `run_segment("O3b")` returns it;
- excluding every GPS the repo has ever read in O3b, by overlap (|Δt| < 4096 s);
- 24 picked evenly spaced (`np.linspace` over the eligible list, as `fetch.coincident`).

**What the repo has read in O3b (checked 2026-11-30, before the count):**
- **All 15 local and remote branches:** a regex scan for any integer in [1256000000, 1269999999] in every tracked text
  file. **Zero hits.**
- **The working tree, including untracked and ignored data dirs** (`data/`, `benchmark/data`, `state/`, the results
  folders): zero file names in that range. One text hit, in `ringdown_spectroscopy/results/18_tonefits.json`, is the
  digits of a float, not a GPS time.
- **O3b events by name:** the ringdown arc read GWOSC strain **±32 s around GW200129_065458 and GW200224_222234**
  (`rdlib.fetch_whitened`, `scripts/13_more_events.py`, `26_more_events_o4.py`). gwpy's cache may have downloaded
  the whole 4096-s files containing them.
  - Both are GWTC-3 confident events, so the event rule already excludes the file containing each. The selection
    script asserts this.
- GW200105, GW200115 and GW200311 appear only as LVK posterior samples (`pseob_prior`, Zenodo 21454847) or as text.
  No strain was read for them.
- The device_stream pool ends at 1253977218, inside O3a. Build C's scan (from 1242000000, 150 days) ends at
  1254960000, before O3b. Both are recomputed or read from committed files.

**Limits, named:**
- The phone node's git-ignored device dir and the retired L4 GPU VM workspace cannot be checked from here. By their
  committed configs both are O3a-only: `device_stream/stream_segments.json` o3a_span; Build C's committed scan window.
- No sister repo was checked. The rule covers this repo.

**Caveat, to be carried into T2's verdict and any write-up:** R_fresh tests the method on unseen data from a
**different noise era** (O3b). It is not an O3a replication of the tuning-set result.

**Sealing:** as before.
- No O3b strain is fetched until T2 is committed.
- Fetched strain is hashed only.
- No statistic of it is computed until §3's diagnoses and settings are committed.
- **Fresh injections:** the frozen generator and distribution, seed **20261127**.

**The 24 GPS (drawn 2026-11-30 00:23 IST from metadata only; no strain fetched).**
- Inputs: `benchmark/fresh_select_o3b.py`, which reuses the repo-use lists of `fresh_select.py`. Log:
  `benchmark/fresh_select_o3b.log`. Manifest: `benchmark/fresh_manifest_o3b.json`.
- O3b run segment from GWOSC: [1256655618, 1269363618]; 42 GWTC-3 confident and
  marginal events in it.
- **1552 eligible files; 1551 after repo exclusion.**
  - Every O3a list removes 0.
  - The one file removed is adjacent, within 4096 s, to a ringdown-read event (GW200129 at 1264316116.4, or GW200224
    at 1266618172.4). Overlap is the convention, and the files containing the events are excluded by the event rule,
    as asserted.
- The 24 below are evenly spaced over those 1551.

| # | GPS (start of a 4096-s file) |
|---|---|
| 1 | 1256665088 |
| 2 | 1257435136 |
| 3 | 1258115072 |
| 4 | 1258643456 |
| 5 | 1259163648 |
| 6 | 1259843584 |
| 7 | 1260326912 |
| 8 | 1260945408 |
| 9 | 1261449216 |
| 10 | 1261801472 |
| 11 | 1262358528 |
| 12 | 1263087616 |
| 13 | 1263820800 |
| 14 | 1264361472 |
| 15 | 1264832512 |
| 16 | 1265418240 |
| 17 | 1266020352 |
| 18 | 1266499584 |
| 19 | 1267007488 |
| 20 | 1267421184 |
| 21 | 1267871744 |
| 22 | 1268391936 |
| 23 | 1268875264 |
| 24 | 1269358592 |

**Reproduce:** `python benchmark/fresh_select_o3b.py` (write-once; delete the manifest to redraw). It needs GWOSC
metadata and the repo-use files: `data/triple_segs.json` is untracked, and its 4 GPS (O3a) are recorded in
`fresh_select.log`'s source counts.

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
