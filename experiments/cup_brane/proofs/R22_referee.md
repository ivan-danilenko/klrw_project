# R22 — Referee report on `22_pipeline.md` (rounds 1 and 2) and its code

## RESUME NOTES (keep at the top; saved after every finished step)

* Started 2026-11-29 23:40. Do not touch: `22_data/ckpt_A5_w3/`, `22_logs/A5_w3_whole_r2*`; never run 22_brane.py on
  A 5 3 / D 5 5 (respected throughout). Own outputs only: `checks/R22_*.py`, `checks/R22_batch.sh`,
  `checks/R22_logs/`, `checks/R22_data/` (reruns write to `checks/R22_data/rerun/22_data/` through `R22_rerun.py`).
* Done: reading (README, 22 in full, 22_brane.py, 22_load.py, 20_modcomplex.py, 20 §§1, 5–7); loader full check
  sl_4 ω_2; own polynomial-representation D² checker `R22_dsq.py` on sl_4 ω_2 (two files) and D_4 ω_1; validation
  of its conventions against klrw; reruns sl_4 ω_2 (4 variants), D_4 ω_1 default; module complex at all 324 classes
  for D_4 ω_1; state-class counts; cyclic refusal (E_6 ω_1); summaries vs tables.
* Batch 1 (`R22_batch.sh D4w3 A4c A4d D4lead A3whole loadD4w1 loadA4c`, `R22_logs/batch1.out`) DONE: every rerun
  IDENTICAL to its stored file; module complex at all classes for D_4 ω_3 (324), sl_5 ω_2 canon (378), dump (378); sl_4 r2
  whole brane exact at 54/54; loader PASS on D4_w1_r2 (512) and A4_w2_canon_r2 (640).
* Batch 2: loadD5w1 PASS 2560/2560 (1272 s; its klrw export then killed at 4 GB). Batch 3 (`batch3.out`): loader
  sl_6 ω_3 step 0 PASS 10 240/10 240, sl_6 ω_2 PASS 3840/3840. All runs finished; nothing of mine is running.
* Report complete. Extra: own checker on the sl_6 ω_3 step-0 file, 24 sampled sources with |U| ≤ 3: PASS. Nothing running.

## Summary verdict

| claim of 22 | verdict |
|---|---|
| The pipeline's output is a twisted complex of projectives with `D² = 0` exactly over `ℚ[r,t,u]` (whole branes: sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 ×2, sl_6 ω_2, D_5 ω_1) | **Confirmed.** The pipeline's check is complete (every source, every component, klrw products over `ℚ[r,t,u]`) for all whole branes (≤ 512 vertices per envelope). The file-level re-check by the loader (klrw only) passes on every file I ran it on (sl_4 ω_2, D_4 ω_1, sl_5 ω_2 canonical, D_5 ω_1, sl_6 ω_3 step 0, sl_6 ω_2), and my own checker with an independent product routine (polynomial representation, no klrw) passes on sl_4 ω_2 and D_4 ω_1 (all sources) and on a sample of the sl_6 ω_3 step-0 file. |
| First-order gluing maps at step 0 of sl_6 ω_3 and D_5 ω_5 (chain maps lifting `c·ρ_{p1}`) | **Confirmed as stated** (chain-map equation at all 10 240 resp. 16 384 sources; non-zero on `H_0`, hence not null-homotopic). |
| "Over a field with non-zero parameters the brane is a projective resolution of `L` — [computed] case by case (`--h0`)"; table H6 "[computed] where `--h0` was run" | **Overstated (E1).** `--h0 module` tests the *module complex* `⊕Δ_k` with the first-order maps, at the class of `L` and 4 random classes (of 54 … 2484). It says something about the brane only through H3 (envelopes exact), which is not computed for the new cases. Established: sl_4 ω_2 (whole brane, all classes), D_4 ω_1 and D_4 ω_3 (H3 at all classes from R20/F20 + module complex at all classes, the latter run by me on the 22 branes). Not established: sl_5 ω_2 (H3 sampled / not computed), sl_6 ω_2, D_5 ω_1 (5 of 2484 resp. 1944 classes, no H3). |
| D_5 ω_1 whole brane (STATUS row; the task list) | **Correct in fact, absent from 22 (E2).** Summary and log exist (SUCCESS, D² at 2560/2560 sources); 22 §2.2 has no row for it. |
| Regression: the five branes of 20 equal up to gauge | **Accepted as computed** (22_compare (a)–(c) logs consistent; my reruns reproduce the r2 files identically). |
| Reproducibility of the stored files | **Partly (E3).** Deterministic; the r2 files are reproduced term for term by the current code; the round-1 files only with `--exact-solver` (not said). The user-facing command `22_brane.py A 3 2` no longer reproduces `22_data/brane_A3_w2.json.gz`. |
| Soundness of tier L, mod-p solver, cache clearing, checkpoints, rescaling | **Sound** as far as the stated claims go: every accepted solution is exact over ℚ and the result is re-checked; two robustness gaps (G3, G4). |
| Timings, memory, table entries | **Match** the summaries and logs, with four small numeric slips (C1–C4). |
| Cyclic stacks refused | **Confirmed** (E_6 ω_1: `PipelineError`, exit 2, envelopes 0, 1, 2, 24, 25, 26 named). |

No fatal error. One serious overclaim (E1), two moderate documentation errors (E2, E3), six minor gaps (G1–G6), cosmetic points (C1–C8).

## A. What "verified" means (question 1)

### A.1 The `D² = 0` checks

**Pipeline (`Brane.verify` → `dsq_at` → `row`).** `row(k, U)` returns every component of `D` out of `(k, U)`: the
envelope differential `env[k].d(U)` (recomputed by the tree formula, `12_lib.Env.d`, not read from anywhere) and every
gluing component `gp[(k, m)][U]` of the restored, rescaled polynomial brane. `dsq_at` sums `a·b` over all two-step
paths `(k,U) → (m,U2) → (m2,w)` with klrw products in the polynomial algebra over `ℚ[r,t,u]` (`12_lib.Ctx`, all three
scalings, parameters not inverted, nothing specialised) and tests every component for exact zero. For a partial brane
only the components into `S_k` itself and into selected pairs are summed — correct for `--edges 1->0` (then the
component `S_1 → S_0` of `D²` is the chain-map equation `d_1g + gd_0 = 0`). Sources: all, when every cube has ≤ 512
vertices, else all `|U| ≤ 1` plus 48 random per envelope. All whole branes of 22 have ≤ 256 vertices per envelope, so
**their pipeline check is complete**; D_5 ω_5 step 0 (1024 vertices) was sampled in the pipeline and checked completely
by the loader (`22_logs/load_D5_w5_step0_all.log`, 16 384/16 384). The object checked is the object saved: `save` writes
exactly `row(k, U)` for every source.

**Loader (`22_load.py`).** Reads the file, rebuilds klrw's algebra from `cartan, kL, kR, elements` (asserts the variable
names agree), every projective (state, equivariant degree) and every entry from its words via
`KLRWBraid(target state, word)` (asserting that the braid starts at the source state), and checks homogeneity of every
entry (`degree(check_if_homogeneous=True) == eq(target) − eq(source)`), `h` lowered by one, and `D² = 0` by summing over
all two-step paths in the file. It imports nothing from the project (no tree formula, no 12/15/20 code). **Shared with
the builder:** klrw itself (algebra construction, the meaning of a stored word, the product). A klrw product bug would be
invisible to both. **Not checked by the loader:** that the diagonal blocks are the stable envelopes `S_J`, that every
entry goes from `S_k` to an `S_m` with `J_m ⊆ J_k` (the triangular shape that makes the levels a filtration), and that
all `2^N` vertices are present. (My checker below checks the last two.)

**My checker (`checks/R22_dsq.py check`), sharing neither klrw nor project code.** Own JSON reading; own product
routine: the polynomial representation of 01 Def. A.6, implemented from the formulas (right action on
`V_s = ℚ[params, y_1..y_n]`; dots multiply, equal-colour crossings act by `r_c(f − s_if)/(y_i − y_{i+1})`, other crossings
by `s_i` or `Q·s_i` with the bigon polynomial of the target state; exact polynomial arithmetic, every divided difference
asserted exact). Zero test: an element `T ∈ e(s)Ae(w)` acts on `K = Frac ℚ[params, y]` as `π̂_0∘Σ_g b_g ĝ`, `g` in
`G = ∏_c S_{m_c}` (colour-preserving permutations of the black positions of `s`), so `T` is `K^G`-linear and vanishes iff
it vanishes on a `K^G`-basis of `K`; the Artin monomials `∏_c ∏_j y_{c,j}^{a_j}`, `0 ≤ a_j ≤ j − 1`, are one
(`∏ m_c!` test polynomials per source: 2 for sl_4 ω_2, 4 for D_4 ω_1). By faithfulness (01 Thm. A.5(v); for two red
strands Remark A.5′, whose proof — distinct colour-preserving bijections induce distinct substitutions of the black
variables since red strands keep their order — I re-checked) `T = 0` in the algebra. So a PASS is a proof that `D² = 0`
over `ℚ[r,t,u]`, independent of klrw's multiplication. The conventions (word read from the source state, first letter
first; `x_{c,i}` = i-th strand of colour `c` of the source; `Q_{ab} = t_{ab}y_a + t_{ba}y_b`; red: `u_k y`) were
validated against klrw: `ρ(a·b) = ρ(b)∘ρ(a)` at 600/600 tests (300 random composable pairs of entries of the sl_4 file
with random dot/parameter monomials, `R22_dsq.py validate`, `R22_logs/dsq_validate_A3_w2.log`).

| file | loader (`22_load.py --check all --negctrl [--klrw]`) | my checker (`R22_dsq.py check --negctrl`) |
|---|---|---|
| `brane_A3_w2.json.gz` (round 1) | PASS 96/96, control detected, `KLRWPerfectComplex` built, corrupted one rejected (`R22_logs/load_A3_w2_all.log`) | PASS 96/96 (27 s), 4/4 controls detected (`dsq_A3_w2.log`) |
| `brane_A3_w2_r2.json.gz` | (22: regress2 log) | PASS 96/96, shape OK, 4/4 controls (`dsq_A3_w2_r2.log`) |
| `brane_D4_w1_r2.json.gz` | PASS 512/512 (25 s), controls detected, klrw constructor + rejection (`load_D4_w1_r2_all.log`) | PASS 512/512 (1447 s, 0.23 GB), 4/4 controls (`dsq_D4_w1_r2.log`) |
| `brane_A4_w2_canon_r2.json.gz` | PASS 640/640 (31 s), controls, klrw constructor + rejection (`load_A4_w2_canon_r2_all.log`) | not run (time) |
| `brane_D5_w1.json.gz` | PASS 2560/2560 (1272 s, 2.3 GB), control detected; the `--klrw` export was then **killed at 4 GB** after 1588 s (`load_D5_w1_all.log`) | — |
| `brane_A5_w2.json.gz` (sl_6 ω_2) | PASS 3840/3840 (2163 s, 2.95 GB), control detected (`load_A5_w2_all.log`; without `--klrw`, see G6) | — |
| `brane_A5_w3_edges_1-0.json.gz` (sl_6 ω_3 step 0) | PASS 10 240/10 240 (261 s, 1.48 GB), control detected (`load_A5_w3_step0_all.log`) | sample only: PASS at 24 random sources of `S_0 ∪ S_1` with `|U| ≤ 3` (24 Artin test monomials each; 13 in `S_0`, whose right word `321432543` has colour 3 three times — the C1′ regime — and 11 in `S_1`, chain-map equation), shape OK (`dsq_A5_w3_step0_S0S1_U3.log`); a first sample including large `|U|` was too slow and stopped after 5 sources, all passing (`…_sample_stopped_slow.log`) |

Note: before this report the files of sl_6 ω_2, D_5 ω_1 and sl_6 ω_3 step 0 had **never** been re-checked from the file
(no loader log exists; the batch stages `load_A5w2`, `load_D5w1` of `22_batch_scale.sh` were not run, and were set to a
sample, `--check 48`). Their `D² = 0` rested on the pipeline's in-memory check only (complete, but with the builder's
envelope code and klrw process).

### A.2 The `H_0` test: what it tests and what it does not

`Brane.h0_test("module")` calls `20_modcomplex.module_complex_script` with `first` = the first-order generators
`G_km(∅→∅)` and the parameters set to 1 (Singular, `ring R = 0`, variables the dots). At a state `s` it computes the
complex `F_j = ⊕_{|J_k| = j} e(s)Ae_∅^k` modulo `N_j` (the images of the one-element vertices), i.e. `⊕ e(s)Δ_k`, with
maps `[a] ↦ [a·G_km(∅→∅)]`: exactness at every `j ≥ 1` and `dim H_0`. It is run at the class of `L` and at 4 random
classes (seed 5). **It does not look at the brane:** no envelope beyond `U ≤ 1`, no higher gluing component, and only
5 classes of

| case | states / classes (`R22_classes.py`, `R22_logs/classes.log`) | classes tested by the pipeline |
|---|---|---|
| sl_4 ω_2 | 180 / 54 | 5 (all 54 by the whole-brane run) |
| D_4 ω_1, D_4 ω_3 | 5040 / 324 | 5 |
| sl_5 ω_2 | 5040 / 378 | 5 |
| D_5 ω_1 | 226 800 / 1944 | 5 |
| sl_6 ω_2 | 226 800 / 2484 | 5 |

**What it gives.** Filter the brane by the level `|J_k|` (the subcomplexes `F_p = ⊕_{|J_k| ≤ p} S_k`; every component
lowers the level or stays in its envelope). If at a state `s` every envelope `e(s)S_k` is exact in positive cube degree
(H3 at `s`), the `E_1` page is `⊕ e(s)Δ_k` on one line with `d_1` = the module complex, so `E_2 = E_∞` and
`H_*(e(s)·brane) = H_*(module complex at s)`. Hence **brane exact at `s` ⇐ H3 at `s` + module complex exact at `s`**.
Without H3 at `s` the module-complex test says nothing about the brane at `s`. (22 never states this lemma; it is
implicit in 20 (H-mod)(d). It should be written down — repair 1.)

**What "this is a resolution of `L`" needs** (over a field with non-zero parameters; over the Laurent ring with `H_0`
free of rank one at the states of `L`, by 20 Lemma 1.1(b)): exactness of `e(s)·brane` in degrees `> 0` and
`e(s)H_0 = e(s)L` at **every** class `s` (states in one class are isomorphic). Parameters: parameters 1 over ℚ suffice
for every non-zero specialisation over `ℚ̄` (20 Lemma 1.1(a) plus invariance of ranks under `ℚ ⊂ ℚ̄`), and for the Laurent
ring (Lemma 1.1(b)); the homogeneity this needs is asserted at restore and re-checked by the loader. So the missing piece
is only **exactness at every class**, either directly (whole brane, Singular) or as H3 + module complex at every class.
Over `ℚ[r,t,u]` the brane is not a resolution (torsion, 20 §1.4; whole brane non-exact at 11 classes for sl_4 ω_2), and
22 does not claim that it is.

**What the project supplies, case by case** (parameters 1):

| case | brane exact at all classes directly | H3 (envelopes) | module complex at all classes | status of "resolution of `L`" |
|---|---|---|---|---|
| sl_4 ω_2 | **yes**, 54/54 (22, `22_logs/A3_w2_h0_all.log`, round-1 brane; R20 for the stored brane; R22 on the r2 brane, `rerun_A3_w2_r2_whole_all.log`) | all (20, R20) | all (20) | **established** [computed] |
| D_4 ω_1 | not finished (22: > 30 min for one class) | **all 8 × 324** (R20) | **all 324** on the 22 brane itself (R22, `rerun_D4_w1_r2_all.log`); also 20/R20 on the stored brane | **established** [computed + the filtration lemma] |
| D_4 ω_3 | — | **all 8 × 324** (F20, same chains and envelope code) | **all 324** on the 22 brane (R22, `rerun_D4_w3_r2_all.log`) | **established** [computed + the filtration lemma] |
| sl_5 ω_2, dump chains | — | sampled, 200 of 3780 (20) | **all 378** (20 on the stored brane; R22 on the 22 brane, `rerun_A4_w2_dump_r2_all.log`) | **not established** (H3 incomplete) |
| sl_5 ω_2, canonical | — | **not computed** (only the one-stack words, 20 §1.2; the induction step is unproved) | **all 378** (20; R22 on the 22 brane, `rerun_A4_w2_canon_r2_all.log`) | **not established** |
| sl_6 ω_2 | — | not computed | 5 of 2484 | **not established** |
| D_5 ω_1 | — | not computed | 5 of 1944 | **not established** |

Nothing else in the project closes the gap: 21 *assumes* that the cup brane resolves `L` when it identifies its minimal
model with the Koszul complex of `L` ("checked by 22 at 5 states per brane" — circular for this purpose); 23 is
conjectural; 06 Cor. 9.4 gives exactness only after inverting `Δ` and only for multiplicity ≤ 2; 02 covers `ω_1` only.
For the goal of the project (explicit derived functors from *some* projective resolution of `L`) this is the decisive
point: a file with `D² = 0` and a passing `--h0 module` is **not yet** a certified resolution of `L` for sl_5 ω_2,
sl_6 ω_2, D_5 ω_1.

### A.3 Negative controls

* Pipeline `--negctrl`: doubles one coefficient of the polynomial brane (seed 3) and runs the **same** `dsq_at` on the
  sources whose `D²` involves that entry. Loader `--negctrl`: the same with its own `dsq_at`. `--klrw --negctrl`: the same
  corrupted entry is rejected by `KLRWPerfectComplex`'s own `d²` assertion (same constructor path as the export).
  `22_negctrl.py`: corrupted generators (`x_pρ_p`, `0`, another braid) are caught at stage modmaps (H2b), a flipped square
  scalar in the lift at order 2, `U = ∅`, a wrong `λ` over `ℚ[r,t,u]` at `U = {p1}` — each through the production code
  path (`--corrupt` switches only the input). I reproduced the pattern with my own checker (three doubled gluing terms and
  one flipped envelope sign per file, all detected).
* **Meaningful, but weak.** They show that the checks are not vacuous (e.g. comparing an element with itself); they do
  not show completeness of the check (an omitted class of composites — say gluing∘gluing through a middle envelope —
  would still let a doubled first-order coefficient be detected through `d∘g`). Completeness I verified by reading the
  three `dsq_at`s (all two-step paths are summed) and by my independent checker. No control exercises H3 (exactness in
  positive degree failing at parameters 1); only the formal-mode control fails a lift, and in degree 0. A control for the
  `H_0` test itself (a brane or module complex known to be non-exact, e.g. one first-order generator replaced by 0 after
  the module-map stage, or the module complex with one level removed) is missing — repair 7.

## B. Soundness of the lift (question 2)

* **Per-vertex systems.** The unknowns `X(U → U2)` are basis elements `x^αψ_b` of `e_UAe_{U2}` in the degree class; the
  equations are *all* parameter-1 coordinates produced by the columns `ψ_b·d_m(U2 → w)` together with those of the
  right-hand side (`keys` collects both), so a solution is a solution of the full `D²`-component equation at `U` at
  parameters 1. The right-hand side is exactly `−Σ d_k g_km − Σ_l g_kl g_lm` (code `_vertex0`). Restricted ansätze
  (tier 0, tier L with saturation, `Lb`) only shrink the unknown set; the complete pieces (`Space.piece`, raises instead of
  truncating above 10 dots) remain the last tier. **Sound.**
* **Mod-p solver.** `_solve_modp` lifts the mod-p solution by rational reconstruction and **checks it exactly over ℚ**
  against all equations; a failed lift goes to Sage's exact solver; "inconsistent mod p" only skips a restricted tier,
  and at the final tier is confirmed (or refuted) by Sage over ℚ before a `PipelineError`. A wrong accepted solution is
  impossible; a wrong "unsolvable" is impossible. **Sound.**
* **Cache clearing of klrw from outside** (`product_on_basis`, `right_base_action._act_on_bases_`, `braid_degree`). Pure
  `cached_method` caches; clearing them changes time, not results. Any corruption would surface in the final check, in a
  fresh loader process, or in my klrw-free checker — none did on the files I checked.
* **Checkpoints.** A component is reused only if the header (case, chains, generator words, scalars, generators, mode)
  matches. Not in the header: `--piece`, `--levels` (a component from a truncated run would be accepted and its missing
  rows would only be caught by a complete final check; with the sampled check of > 512 vertices it could be missed), and
  the code version. Minor (G3).
* **`verify_passed` (verification checkpoints, commit e6f4d4c, after the write-up).** Blocks of sources that passed are
  skipped by a rerun whose fingerprint (sha256 of the `g_*.json.gz` files and of the sample) matches. The fingerprint does
  not cover the code that builds the envelopes, restores, rescales and checks. With unchanged code this is sound; after a
  code change a stale pass would be reused. Minor, but it concerns the run in progress (G4).
* **Rescaling.** `restore_and_rescale` gives each term its forced Laurent monomial (unique, the parameter degrees are
  independent) and conjugates `S_k` by `μ_k = p^{f_k}`; this is an isomorphism over the Laurent ring, and since the
  algebra over `ℚ[r,t,u]` embeds into the Laurent one (F1), `D² = 0` over the polynomial ring follows and is checked
  anyway. The code takes, per parameter, `f = 0` on the top level and the **largest** `f_m ≤ min_k (f_k + low_km)` (then a
  common shift); 22 §1 calls this "the least solution" (C5). Over `ℚ[r,t,u]` the result is a different twisted complex
  from the polynomial brane with least normalisations — said correctly in 22 ("What the output is", file key
  `construction`).
* **Can a wrong but `D² = 0`-passing object come out, or a silent change of homotopy class?** The first-order generators
  are fixed before the lift (`c_km ρ_p`, checked non-zero on `H_0`), so no first-order component can be null-homotopic
  (a null-homotopic chain map is zero on `H_0`), and the squares fix the scalars up to envelope rescaling (every square's
  two paths are checked non-zero on `H_0`; the squares generate all cycles of the Hasse diagram of `J(P)`, whose cube complex is contractible, so the scalars are unique up to envelope rescaling). Given H3 at every class, the
  homology of *any* twisted complex with these first-order components is that of the module complex (A.2), whatever the
  higher components are; "zero here, compensated there" cannot change it. What is *not* checked for the new cases is that
  `Hom(Δ_k, Δ_m)` is one-dimensional in the gluing degree (20 computed it for its five branes and D_5 ω_5 step 0); so for
  sl_6 ω_2, D_5 ω_1 the module maps are "a non-zero map", not "the" map — immaterial for a resolution of `L`, but it is
  what H7 ("the cup brane of `standard_ebranes`") would need. The only risk to correctness is therefore the one of A.2.
* **Polynomial vs Laurent.** 22 claims a resolution only over the Laurent ring / a field with non-zero parameters and says
  that over `ℚ[r,t,u]` the output (default or `--formal`) is a twisted complex with torsion homology. That is right. The
  formal mode's "`λ_min`" is the result of a greedy descent through single divisions of the default run's monomial: a
  *minimal* admissible divisor of it, the least one only where the admissible set is principal (R20: at 10 steps) (C6).

## C. Reproducibility (question 3)

All reruns through `checks/R22_rerun.py` (the unchanged pipeline with its output directory redirected), compared term by
term by `checks/R22_cmp.py`. The lift code is unchanged between commit 777b3de (round 2) and e6f4d4c (only the
verification workers / `verify_passed` were added).

| rerun (command options) | compared with | result |
|---|---|---|
| `A 3 2 --negctrl --h0 module` (the "How to run" command) | `22_data/brane_A3_w2.json.gz` (round 1) | **not identical**: 99 of 266 gluing entries differ (orders 1/2/3: 41/50/8; 7 of 12 pairs); envelope entries identical; `S_5` rescaling `r_2²t_21t_23u_2²` vs `…u_2³`; generator `5→4` bare `ψ_1234` vs `u_2ψ_1234`. Also passes `D²`, negative control, `H_0` (`rerun_A3_w2_canon.log`) |
| same with `--exact-solver` | same | **identical** (`rerun_A3_w2_canon_exact.log`) — the difference is the change of solver (round 2), i.e. the choice of particular solutions |
| `A 3 2 --chains 15_data/brane_A3_w2.json --tag A3_w2_r2 …` | `brane_A3_w2_r2.json.gz` | **identical** |
| same `--lead` | `brane_A3_w2_r2lead.json.gz` | **identical** (and identical to the r2 file) |
| `D 4 1 --chains 15_data/brane_D4_w1.json --tag D4_w1_r2 … --h0-classes all` | `brane_D4_w1_r2.json.gz` | **identical**; 177 s, 1.54 GB tree (`rerun_D4_w1_r2_all.log`) |
| `D 4 1 … --lead --bound 4` | `brane_D4_w1_r2lead.json.gz` | **identical** (so the last code change of round 2, `_named_elements`, did not change the output, as 22 says) (`rerun_D4_w1_r2lead.log`) |
| `D 4 3 … --tag D4_w3_r2 … --h0-classes all` | `brane_D4_w3_r2.json.gz` | **identical**; 175 s, 1.57 GB (`rerun_D4_w3_r2_all.log`) |
| `A 4 2 --chains 15_data/brane_A4_w2_canon.json … --h0-classes all` | `brane_A4_w2_canon_r2.json.gz` | **identical**; 255 s, 2.0 GB (`rerun_A4_w2_canon_r2_all.log`) |
| `A 4 2 --chains 15_data/brane_A4_w2.json … --h0-classes all` | `brane_A4_w2_dump_r2.json.gz` | **identical**; 255 s, 2.1 GB (`rerun_A4_w2_dump_r2_all.log`) |
| `A 3 2 --chains … --h0 whole --h0-classes all --no-save` | — | whole r2 brane exact in degrees > 0 at all 54 classes, `H_0` one-dimensional at the class of `L` only (`rerun_A3_w2_r2_whole_all.log`) |

So the pipeline is deterministic and the stored files are reproducible, but **only with the solver they were made with**;
nothing in a file or summary records the solver or the code version (E3). The r2 and r2lead files of D_4 ω_1 differ in
913 of 2496 gluing entries (different ansatz, different particular solutions) and are both checked; this is "equal up to
the stated choices", and 22_compare's first-order homotopies relate both to the stored brane.

**Numbers in the write-up against summaries and logs.** §2.1 table (all five rows: systems, zero rhs, max unknowns /
equations, lift, total, peak, terms by order, sources): **all match** the round-1 summaries `summary_*_stored`,
`_dump`, `_canon`. §2.1 formal table (λ_min, systems, times): match `summary_*_formal_min.json`. §2.2 sl_6 ω_2 row: matches
`summary_A5_w2.json` and `22_logs/A5_w2.log` (2960 s, lift 2105 s, D² 791 s, tree peak 8.48 GB). Round 2 (R2.4): per-|U|
tables of both step-0 runs recomputed from the vertex logs — match (one rounding in D_5 ω_5 "8–10": mean 12, not 13);
time splits, tiers (L0 461 / L1 49 / tier 0 1; L0 984 / L1 38 / tier 0 1), 23 052 / 43 852 column products, max
systems, 1741 s / 5.89 GB, 2405 s / 7.08 GB tree / 1.91 GB parent, loader 877 s (D² part; 923 s in all) / 2.70 GB:
match. Slips: C1–C4.

## D. Status discipline (question 4)

Round 2 labels every statement ([computed] with script and log, [proved] for the trivial ones, [conjectural] for the
extrapolation) — good. Round 1 is mostly labelled; the exceptions are the H6 overclaim (E1), which is repeated in the
STATUS row ("Whole branes built and verified (`D² = 0` at every source, `H_0` test, negative control)"), and the H3 row,
which is out of date (D_4 ω_3 is complete by F20; sl_5 ω_2 canonical has no two-stack computation at all; "sampled for
sl_5 ω_2, D_4 ω_3" is wrong for both). Limitations are stated: cyclic stacks refused (confirmed), complete ansatz too
expensive beyond ~12 strands, the whole sl_6 ω_3 and D_5 ω_5 branes not done, the formal lift not run at the step-0 cases,
H7 not checked by the pipeline.

## Errors, ranked by severity

**E1 (serious; overclaim, no wrong data).** *Where:* "What the output is" (§ How to run): "the brane is a projective
resolution of the simple module `L` (20 §5) — [computed] case by case (`--h0`)"; §3 table, H6: "[computed] where `--h0`
was run (§2)"; §1 stage 6 ("exact in degrees > 0, `H_0` one-dimensional at the class of `L`, zero elsewhere"); the `H_0`
columns of §2.1/§2.2 ("pass"); `../STATUS.md` row 22. *What is wrong:* `--h0 module` tests the module complex, at 5
classes; it implies exactness of the brane only with H3 at those classes, which is computed for sl_4 ω_2, D_4 ω_1,
D_4 ω_3 only. *Repair:* (i) state the filtration lemma of A.2 with proof (five lines); (ii) relabel H6 per case as in the
table of A.2: established for sl_4 ω_2 (direct), D_4 ω_1 and D_4 ω_3 (H3 from R20/F20 + module complex at all classes,
R22 logs), **open** for sl_5 ω_2, sl_6 ω_2, D_5 ω_1; (iii) rename the column "`H_0` (module complex, 5 classes)"; (iv)
to close the gap: run `--h0 module --h0-classes all` (D_5 ω_1: 1944 classes, sl_6 ω_2: 2484; the 5-class tests took 21 s and 31 s, so roughly 2–4 h each) and the envelopes at all classes (R20/F20's `R20_env.py --fast`; 4 GB per envelope at D_4 size), or the
whole brane per class where feasible.

**E2 (moderate; missing result).** D_5 ω_1 whole brane: computed (`22_logs/D5_w1.log`, `summary_D5_w1.json`: SUCCESS
2088 s, lift 1526 s with 2 workers, D² 516 s at 2560/2560 sources, 5842 systems (5412 zero rhs), max 2027 unknowns /
3782 equations, tier 0 at all 5842, terms by order 11 319, 7667, 4625, 2423, 548, 91, 16; 29 951 gluing + 11 008
envelope terms in the file; H_0 module test at 5 classes; tree peak 5.26 GB), reported in STATUS, absent from 22 (§2.2
says "more rows below as the batch finishes"). *Repair:* add the row (numbers above); note the run options actually used
(`--workers 2 --worker-mem-gb 2 --bound 4`, not those of `22_batch_scale.sh`).

**E3 (moderate; reproducibility not documented).** The round-1 files (`brane_A3_w2`, `_stored`, `A4_w2_*`, `A5_w2`,
`D5_w1`, `_formal_min`) were made with Sage's exact solver; the default is now the mod-p solver, which picks other
particular solutions. The "How to run" command reproduces `brane_A3_w2.json.gz` only with `--exact-solver` (verified,
C table). §2.1's "(e.g. sl_4 `S_5→S_4`: ours `u_2`, stored `1`)" is a property of the round-1 run; today's default run gives
the bare `ρ_p` there. *Repair:* record in every summary and file the solver, the ansatz options and the git hash; say in
§2.1 and "How to run" which files need `--exact-solver`.

## Gaps (minor)

* **G1.** Files of sl_6 ω_2, D_5 ω_1, sl_6 ω_3 step 0 were never re-checked from the file before this report (A.1).
  Now closed by R22's loader runs (A.1 table): D_5 ω_1 2560/2560, sl_6 ω_2 3840/3840, sl_6 ω_3 step 0 10 240/10 240.
* **G2.** The loader does not check the shape (all `2^N` vertices; entries only from `S_k` to `S_m` with `J_m ⊆ J_k`,
  i.e. that the levels filter the complex) nor that the diagonal blocks are the stable envelopes. The first two matter
  for the filtration argument of A.2. `R22_dsq.py` checks them; add them to the loader.
* **G3.** Checkpoint header lacks `piece`, `levels` and the code version (B).
* **G4.** `verify_passed` fingerprint does not cover the code or the restored brane; hash the serialised polynomial
  brane (envelope and gluing terms) instead (B). Relevant to the sl_6 ω_3 run in progress.
* **G5.** `h0_test` accepts a run in which Singular printed no `EXACT` line for some degree (`all({})` is `True`) and only
  records, never fails on, `singular_error`. In practice a Singular error aborts the script before `VDIM`, which then
  fails the test, so no false pass is known; but require one verdict per degree with `C_j ≠ 0` and no error.
* **G6.** §4's table says the export `KLRWPerfectComplex(...)` "works (every case exported …)". It was run on the
  regression branes and sl_3/sl_4 only; for D_5 ω_1 the export (constructor with klrw's own `d²` assertion) exceeded
  4 GB and was killed by my watchdog after the `D²` check had passed (`R22_logs/load_D5_w1_all.log`). Say which cases
  were exported, and give the memory.

## Cosmetic points

* **C1.** R2.4 "solved systems of 110 unknowns on average": 75 317 unknowns / 561 systems = 134 per system; 124.7 per
  source in the winning system (vertex log).
* **C2.** RESUME NOTES Finding 5 "tier L0 at 471": the summary and R2.4 say 461.
* **C3.** §2.2 "15675, …, 2 (55 227; envelopes 16 776)": the per-order numbers count braid terms of the restored brane
  (sum 47 515), 55 227 counts (braid, monomial) terms in the file; say so.
* **C4.** R2.4 D_5 ω_5 table, row "8–10": mean unknowns 12, not 13.
* **C5.** §1 stage 5 "f the least solution of the difference constraints": the code takes the largest `f_m` given
  `f_top = 0` (smallest exponents), then shifts; the docstring says "as small as possible". Make the three agree.
* **C6.** "λ_min … the least admissible divisor": greedy descent gives a minimal admissible divisor; least only if the
  admissible set is principal.
* **C7.** §3 H3 row: "sampled for sl_5 ω_2, D_4 ω_3" — D_4 ω_3 is complete (F20); sl_5 ω_2 canonical not computed at all.
* **C8.** §2.1 "Times on one core": the regression rows, yes; sl_6 ω_2 used 3 workers (said in §2.2).

## Repair list (for a fixer)

1. (E1) Add the filtration lemma (A.2) to §3; replace the H6 status by the per-case table of A.2; rename the `H_0` columns;
   correct the "What the output is" paragraph and the STATUS row ("`D² = 0` verified; resolution of `L` established for
   sl_4 ω_2, D_4 ω_1, D_4 ω_3; open for …").
2. (E1, to close it) Run the module complex at all classes for sl_6 ω_2 and D_5 ω_1 (R22 did it for D_4 ω_1, D_4 ω_3,
   sl_5 ω_2 ×2), and H3 (envelopes) at all classes for sl_5 ω_2 (both chain sets), sl_6 ω_2, D_5 ω_1.
3. (E2) Add the D_5 ω_1 row to §2.2.
4. (E3) Store solver, ansatz options and git hash in summary and file; document `--exact-solver` for the round-1 files.
5. (G2) Loader: check `2^N` vertices per envelope and the triangular shape (`J_m ⊆ J_k`, `h = |J_k| + |U|`).
6. (G3, G4) Checkpoint header with `piece`, `levels`, code hash; `verify_passed` fingerprint = hash of the polynomial brane.
7. (G5) `h0_test`: one `EXACT` verdict per non-zero degree, fail on `singular_error`; add a negative control for the `H_0`
   test (e.g. drop one first-order generator after the module-map stage, or remove a level: must be non-exact).
8. (G6) §4: list the cases actually exported to `KLRWPerfectComplex`, with memory (D_5 ω_1 needs > 4 GB).
9. (G1) Run the loader on every new file as part of the batch (it was skipped for sl_6 ω_2, D_5 ω_1, sl_6 ω_3 step 0).
10. (C1–C8) as listed.

## What I verified independently (scripts and logs in `checks/`)

* `R22_dsq.py` (own JSON reader; own product routine = polynomial representation of 01 Def. A.6; exact zero test by
  Artin monomials + faithfulness; shape check; 3 doubled gluing terms + 1 flipped envelope sign as controls):
  `R22_logs/dsq_A3_w2.log` (round-1 file, PASS 96/96), `dsq_A3_w2_r2.log` (PASS 96/96), `dsq_D4_w1_r2.log`
  (PASS 512/512); all controls detected; `dsq_A5_w3_step0_S0S1_U3.log` (sl_6 ω_3 step 0, 24 sampled sources, PASS).
  Conventions vs klrw: `dsq_validate_A3_w2.log` (600/600).
* Loader full checks (`22_load.py --check all --negctrl`, with `--klrw` for the small ones): `R22_logs/load_A3_w2_all.log`,
  `load_D4_w1_r2_all.log`, `load_A4_w2_canon_r2_all.log` (PASS, controls, klrw constructor + rejection),
  `load_D5_w1_all.log` (PASS 2560/2560; klrw export killed at 4 GB), `load_A5_w3_step0_all.log` (PASS 10 240/10 240),
  `load_A5_w2_all.log` (PASS 3840/3840).
* Reruns (`R22_rerun.py`, outputs `R22_data/rerun/22_data/`, comparison `R22_cmp.py`): `rerun_A3_w2_canon.log`,
  `rerun_A3_w2_canon_exact.log`, `rerun_A3_w2_r2.log`, `rerun_A3_w2_r2lead.log`, `rerun_D4_w1_r2_all.log`,
  `rerun_D4_w1_r2lead.log`, `rerun_D4_w3_r2_all.log`, `rerun_A4_w2_canon_r2_all.log`, `rerun_A4_w2_dump_r2_all.log`,
  `rerun_A3_w2_r2_whole_all.log`; batch logs `batch1.out`, `batch2.out`, `batch3.out` (driver `R22_batch.sh`).
* Module complex at all classes on the 22 branes (parameters 1, Singular, the pipeline's own `h0_test` with
  `--h0-classes all`): D_4 ω_1 324/324, D_4 ω_3 324/324, sl_5 ω_2 canonical 378/378, dump 378/378 — exact in degrees
  > 0, `H_0` one-dimensional at the class of `L`, zero elsewhere. Whole sl_4 r2 brane: 54/54.
* State classes: `R22_classes.py`, `R22_logs/classes.log` (54, 324, 324, 378, 1944, 2484; L-class sizes 2, 2, 2, 5, 2, 14).
* Cyclic refusal: `R22_logs/cyclic_E6_w1.log`.
* Summaries vs tables: by hand from `22_data/summary_*.json`, vertex logs `22_logs/*_vertices.jsonl` (recomputed per
  `|U|`), and the watchdog lines of the logs.
