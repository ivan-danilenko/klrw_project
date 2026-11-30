# R23g — Referee report on round 7 of `23_minres_combinatorics.md` (REVISION NOTES after R23f, §§23–24)

## RESUME NOTES (referee; saved after every step)

* 2026-11-30, start. Read README_FOR_PROVERS, 23's REVISION NOTES (after R23f), resume notes of round 7, §0, §§20–24,
  R23f's verdict / errors / repair list.
* Plan: (1) R23f repairs check; (2) per-cell count: own Kostant code for RHS, own decomposition for a sample of cells (LHS);
  (3) D_6 ω_1 recount (own quadric rule + IP); timeline vs front 26; (4) Lemmas 23.1–23.3, D′ resolution;
  (5) partial cases, conormality test; (6) E_6 definition; (7) compliance (26_data reads).
* Step 1 done (07:40): `R23g_kostant.py` (own roots, weight orbits, coin-change Kostant function), log
  `R23g_logs/kostant.log`: RHS of the per-cell formula = `pred_cells.log` in **every cell of all 11 cases** (Dspin_5/6, Dq_4/5/6,
  A_2_4/2_5/3_6/3_7/4_8, E6); totals 1630, 1624, 7914, 97301, 32948, 50604; every finished cell's found count = RHS;
  unfinished: D5 9-cell 345/354, 10-cell 480/622, Gr(3,7) 457 608/708.
* Timeline facts: front 26 computed 14020 (terms_D6_w1.json mtime 03:17:58; log 03:16–03:18), recorded P26.3 03:19,
  and *itself* ran 23_modelD.py for n=6 and observed the equality (26 round 1, commit daf787d 04:39:58). 23's
  `pred_modelD_6.log` 04:48:01 = the same rule re-evaluated. `pred_cells.log` mtime 05:27:59 (E6 appended), so 05:00:37 is
  only self-stamped (no commit between). Round-7 scripts read no 26_data (grep). Jobs overlapped (D5 9-cell rerun 1.11 GB
  05:27–06:22 alongside other cells; all others ≤ 0.86 GB).
* `23_cells7.py` read: per-task `assert d == target` (purity, also in sliced mode); **silent dedupe by K** (`if any(o["K"]
  == gb ...) continue`) — two primes with equal K would be counted once, not logged.
* Step 2 done (07:55): `R23g_decomp.py` (own decomposer: GF(31991), minAssChar, no elimination/splitting, all primes kept)
  + `R23g_quadric.py` (own chart, GT via det(1+M) = 1+e1+e2, own model enumeration, own Lemma 4.2). Logs
  `R23g_logs/quadric_model.log`, `quadric_D4.log`, `quadric_D5.log`, `quadric_D6.log`: model 124/449/1624; **Q^10: 1624
  components, every cell = model = prediction, each identified with exactly one model triple, no duplicate K, keys = 23's
  keys in all 12 cells; terms 14020 = 23 = 26; Ext multiset (29 classes) = 23's thr file = 26's 1624 types.** Q^6, Q^8 too.
* Step 3 done (07:50): `R23g_e6.py` (own 27-dim rep, own chart): relations true; z-degrees of Δ_i − 1 exactly 1..v_i in 5
  charts; **the 16 coefficient functions Poisson-commute (canonical coords p_g = ⟨E_{-g},E_g⟩b_g) and have Jacobian rank 16
  at random points mod 31991 in charts 0, 5, 12, 20, 26** — a complete integrable system; controls: an extra corner matrix
  coefficient fails 48/48; positive control GT on T^*Gr(3,6) (functions in ℂ^6) 0 brackets, its control 27
  (`R23g_logs/e6_poisson.log`). **E6 cells 0–16 by my decomposer: 1909, every cell = prediction = 23's count, no duplicate
  K** (`e6_cells_a.log`, `e6_cells_b.log`). Cell 17 attempted in background (`e6_cell17.log`).
* Step 4 (08:00): own conormality test (`R23g_decomp.K_ideal_full`, `conormal_test`; full ideal of K by un-normalising
  the torus slice and saturating): **all 1909 E6 components of cells 0–16 conormal; control (duality shifted) fails except the
  point**; my keys (K^T, dim K) = 23's (`ip_E6_cells0_16.json`) in every cell (`e6_conormal_keys.log`). Keys not unique: E6
  1906/1909, Q^10 1609/1624 (23's own logs) — not mentioned in §23.
* Code review: `23_etarec.py` (Lemma 23.1 implementation correct; isolation check is pairwise only), `23_ipcomp.py`
  (completion; library keyed by Hilbert numerator; **pass 2 never succeeded in any log**, E6 reports 1 ambiguous library key).
  D′ validation: of the "926" components only **55** have a D′ point (resolution vs completion); 851 computed identically in
  both runs, 20 completed in both (checked from `ip_Dspin_5_noPD.json` vs `ip_Dspin_5_cells0_9.json`).
* Step 5 (08:10): `R23g_spin.py` (own D5 spinor chart; Λ by the true fundamental matrix coefficients — vector-rep minors and
  the two half-spin top entries — instead of 23's flag compressions): **D5 cells of dim ≤ 8: 654 components, every cell =
  prediction = 23, keys = 23's, all conormal** (`spin_D5_small.log`). 9-cell running in background (`spin_D5_9cell.log`).
  E6 cell 17 (mine): a stratum exceeded 1200 s; the alarm interrupt corrupted libsingular (crash) — not finished either.
* `R23g_etatest.py` (`etatest.log`): Q^10 recursion IP = my Lemma 4.2 IP for all 1609 keys; **23's recursion applied
  factor-wise reproduces round 6 at all 2366 isolated + 8 toric pairs of Gr(3,6), refuses the 412 non-isolated, never
  differs**; but 23's own final Gr(3,6) validation used no blow-up (toric shortcut + ported resolutions) and its
  `--test-gr36` crashes at the first refused pair. `R23g_vs26.py` (`vs26.log`): 23's partial (codim, IP) multisets are
  sub-multisets of 26's for D5 ω5 and sl_7 ω3; D5 dims 0–5 complete and equal to 26 incl. Ext classes; D6 ω1 equal.
* R23f repairs R1–R8 checked applied; R9: G2 done (all 1120 Gr(3,6) conormal, log checked), G1 not done — as stated.
* 08:16 D5 9-cell: the alarm-based run was stopped by me (no output after 12 min CPU, `spin_D5_9cell_alarm_stopped.log`)
  and restarted with fork-based per-stratum limits (600 s; `R23g_decomp.decompose_cell_fork`), log `spin_D5_9cell.log`.
  Supports ≤ 7 give 288, equal to 23's support counts (1, 9, 24, 33, 53, 65, 54, 49). The first two support-8 strata
  were unfinished at 600 s each, and I stopped the run at 08:36. My method does not get further than 23's on these
  strata.
* **State at hand-back (08:40): report complete; no process of mine running.** Scripts: `checks/R23g_kostant.py`,
  `R23g_decomp.py`, `R23g_quadric.py`, `R23g_e6.py`, `R23g_spin.py`, `R23g_etatest.py`, `R23g_vs26.py`. Logs:
  `checks/R23g_logs/`.

## Verdict in brief

**No fatal error.** The two headline results stand, and I confirmed both with my own code (another prime, another
decomposition algorithm, and for D_5 another system of equations):

* **Per-cell count.** I recomputed the right-hand side `dim (U(n⁻)⊗V(ω))_{μ_J}` with my own root systems and Kostant
  partition function. It equals `pred_cells.log` in every cell of all six cases, plus five validation cases. The cell
  totals are 1630, 1624, 7914, 97301, 32948 and 50604. I recomputed the left-hand side independently for **43 cells,
  4187 components**:
  * all 12 cells of `Q^{10}` (1624 components);
  * the 17 E_6 cells 0–16 (1909);
  * the 14 D_5 spinor cells of dimension ≤ 8 (654).

  Also, as validation, all cells of `Q^6` and `Q^8` (124, 449). Every cell equals the prediction. My keys `(K^T, dim K)` equal 23's in every cell.
* **D_6 ω_1.** My recomputation gives 1624 components. Each component is exactly one §4 model variety (identified by
  ideal containment plus dimension), and no model triple is used twice. Lemma 4.2 then gives **14020** summands and the
  stated terms. The multiset of the 1624 Ext polynomials (29 classes) equals front 26's. This is a comparison of
  multisets; there is no labelled matching of types to components.

The problems are about the validation claims for the new IP machinery, the status of two steps, and the record:

1. **Overstated validations (E1).**
   * The Pfaffian-`D′` resolution was compared with completion on **55** components, not 926.
   * The Gr(3,6) "validation" of Lemma 23.1 ran no blow-up step at all.
   * I closed both: the recursion agrees with round 6 at 2366/2366 isolated pairs, and the D′ comparison holds 55/55.
2. **Lemma 23.3 is labelled [proved] but contains a heuristic (E2).** Its stalk "library" is keyed by the Hilbert series of
   the singular factor. In E_6, one key carries two different stalks. No reported number used the library.
3. **Status and record (E3–E6).** The points are:
   * how the D_6 ω_1 agreement is described: front 26 compared the rule first;
   * a silent de-duplication by `K` in `23_cells7.py`;
   * the found components in the partial cases are components of Λ only given purity of Λ in the cells not run;
   * self-stamped prediction times.

## Verdict table

| # | claim (place) | verdict | how checked |
|---|---|---|---|
| 1a | per-cell count `#{K : p_max(K) = p_J} = dim(U(n⁻)⊗V(ω))_{μ_J}` is well posed (§23.0) | **yes**. `p_max(K)` is the Bruhat-maximal fixed point. It is unique by §20.0's cell argument, and in the minuscule case it is the dominance-*lowest* weight of `K^T`, since `p_ω` has the 0-dimensional cell. `μ_J` is its weight. Summed over `J` this is formally `Σ_{ν,ν'} P(ν+ν') = dim(U(n⁻)⊗V(ω)⊗V(ω*))_0`, because every weight of `V(ω*)` has multiplicity 1 | reading; `R23g_kostant.py` |
| 1b | RHS for all cells of the six cases | **confirmed, every cell** (Dspin_5 16, Dq_6 12, A_3_7 35, A_4_8 70, Dspin_6 32, E_6 27). Also Dq_4, Dq_5, A_2_4, A_2_5, A_3_6. Totals as stated | `R23g_kostant.py`, `kostant.log` |
| 1c | LHS = RHS in every finished cell ("about 85") | **confirmed** for all finished cells, using 23's files. The LHS was recomputed independently for 43 cells (4187 components): Q^10 12/12, E_6 0–16 17/17, D_5 dims ≤ 8 14/14. Precise count of finished cells: 90 = 68 run after their logged prediction (Q^10 12, Q^8 10, Gr(3,7) 11, Gr(4,8) 11, D_6 ω_6 7, E_6 17) + 14 D_5 cells (observed) + 8 Q^6 cells (in no prediction log) | `R23g_quadric.py`, `R23g_e6.py`, `R23g_spin.py` (logs below) |
| 1d | recorded before the runs | **consistent but self-stamped** (E6). `pred_cells.log` was appended at 05:27:54 (mtime 05:27:59), and nothing was committed until 07:27:54. `23_cellpred.py` mtime is 05:00:29. The Q^10 cells started 05:08:03, E_6 05:28:06, Gr(3,7) 05:37:32. The formula has no free parameter and the cell code reads no KLRW data, so the agreement is independent all the same | mtimes, watchdog start lines, git |
| 1e | a reason | **none in the text** (only "P2 + every simple occurs + Webster"). A heuristic proof route is given under G5 | — |
| 2a | D_6 ω_1: 1624 components = §4 models, IP by Lemma 4.2, 14020, terms | **confirmed independently**. GF(31991), my own chart (GT via `det(1+M) = 1+e₁+e₂`), minAssChar, every prime kept. Each component is identified with exactly one model triple, no duplicate `K`, keys equal 23's. My own model enumeration and my own Lemma 4.2 give 14020 and the same terms. 23's recursion IP equals my Lemma 4.2 IP on all 1609 keys | `R23g_quadric.py`; `quadric_D6.log`, `etatest.log` |
| 2b | which came first; independence | **front 26 first, as the number to compare with.** Front 26's `terms_D6_w1` was computed 03:16–03:18 and recorded 03:19 (P26.3). In its round 1 (commit `daf787d`, 04:39:58), front 26 itself ran 23's `23_modelD.py` for n = 6 and observed that the 1624 Ext polynomials agree. 23's `pred_modelD_6.log` (04:48:01) re-evaluates that same rule, so it is not a new prediction. 23's geometry (cells 05:08–05:12, identification 05:13) is new. The two computations are independent: KLRW Cartan data of whole states against the components of Λ, with no shared code or data (E3) | git, mtimes, 26's text at `daf787d` |
| 3a | Lemma 23.1 (blow-up recursion) | **correct** (line by line below). Implementation: one gap in the isolation check (G3). Validation: see E1. Run factor-wise, the recursion agrees with round 6 at **2366 of 2366** isolated pairs of Gr(3,6) and at the 8 toric (6,5) pairs. It refuses the 412 non-isolated pairs and **never differs** | `R23g_etatest.py`, `etatest.log` |
| 3b | Lemma 23.2 (reduction) | **correct** (both parts; details below) | reading |
| 3c | Lemma 23.3 (palindromic completion) | **correct for one unknown point**, and whenever every other bad point's stalk is *proved*. The result is unique iff `n_att ≠ n_rep` for the unknown class. The **library** and "one ℓ per Hilbert-series class" steps are heuristics, not covered by the proof (E2). It is **not circular**: it uses only Poincaré duality for `IH` and the Kirwan/Braden decomposition in a second chamber, and never the conjecture. But completed `IP`s are palindromic by construction (G-cosmetic) | reading `23_ipcomp.py`; logs |
| 3d | Pfaffian `D′` resolution: small, `IP_Σ`, `ℓ` | **correct**. `Σ̃ = {(L,P): L ⊂ P ∩ ℂ³}` is a ℙ³-bundle over ℙ² of dimension 5. Its fibre is ℙ¹ exactly over Gr(2,3), of codimension 3 > 2·1, so it is small. `IP_Σ = (1+s+s²)(1+s+s²+s³)` and `ℓ = 1+s+s²`. The weights in `spinor_pd_eta` are right in ipcomp's doubled spinor weights | own derivation; code |
| 3e | "D′ = completion on 926/926" | **overstated: 55/55** (E1) | `ip_Dspin_5_noPD.json` vs `ip_Dspin_5_cells0_9.json` |
| 4a | partial numbers labelled partial | **yes, everywhere** (§§23.5–23.8, §24, `thr_*.json` notes). The arithmetic of all partial totals checks: 927+427 = 1354; 7608+4464 = 12072; 1120+1846+608 = 3574; 12366+23422+11046 = 46834; 1479+1460 = 2939; 12072+15118 = 27190 | reading, data |
| 4b | the found components versus front 26 (referee only) | **consistent**. 23's `(codim, IP)` multisets are sub-multisets of front 26's for D_5 ω_5 (1354) and sl_7 ω_3 (3565). For D_5 ω_5 the dimensions 0–5 are complete and equal to 26's, including the Ext classes (1075 types) | `R23g_vs26.py`, `vs26.log` |
| 4c | conormality test | **a sound criterion.** It is an identity in `I(K)[s]`, not a check at one generic point, and is equivalent to `T^*_KX ⊂ Λ` when `I(K)` is prime. Limits: it holds over GF(p) only, and irreducibility is over GF(p), not absolute. It does not by itself make `T^*_KX` a component: that needs Λ pure of dimension N *globally*, while in the partial cases `≤ N` is computed only on the cells run (E5). My own test: all 1909 E_6 components (cells 0–16) and all 654 small D_5 components are conormal; a control with a shifted duality fails except for the point | `R23g_decomp.conormal_test`; `e6_conormal_keys.log`, `spin_D5_small.log` |
| 5 | E_6 integrable system | **sensible, and clearly labelled a definition by analogy** (§23.3, `23_e6.py`). It is the uniform formula `Δ_{ω_i}(exp(zx)) ≡ 1`. In type A this is §2's formula, since `exp(zx) = 1+zx` when `x² = 0`. In type D it is §2's principal minors on the isotropic flag. No subalgebra chain is involved in D or E. Degrees `1..v_i` confirmed. **New (referee): the 16 coefficient functions Poisson-commute and have Jacobian rank 16** at random points in 5 charts, so the system is completely integrable on `T^*(E_6/P_1)` | `R23g_e6.py --poisson`, `e6_poisson.log` |
| 6a | R23f repairs | R1–R8 **applied** (checked item by item). R9: G2 (conormality of all 1120 Gr(3,6) components) done, and I checked the log; G1 (characteristic 0, absolute irreducibility) not done — as the author says, "half done" | reading, logs |
| 6b | blind protocol | **complied.** No round-7 script reads `26_data`. The only front-26 numbers quoted are 20108, 14020 and §1.4/§1.7 counts. (The `atime`s are uninformative on this volume.) | grep, reading |
| 6c | status of §§23–24, §0 | mostly good; E1–E6. §0 was not updated for round 7 | reading |

### Lemma 23.1, line by line

* **Blow-up.** `π: Ĉ → C` is the weighted blow-up of the vertex. It is the total space of the tautological orbi-line bundle
  over `Y = (C∖0)/ν`, and it is proper and an isomorphism off 0. By the decomposition theorem `π_*IC(Ĉ) = IC(C) ⊕ V₀`
  with `V₀` a skyscraper at 0. Its graded dimension is `H^*(Y, IC(Ĉ)|_Y) − IC(C)₀` by proper base change.
* **Restriction to Y.** `IC(Ĉ)|_Y = IC(Y)[1]` holds, because `Ĉ → Y` is smooth of relative dimension 1 in the orbifold
  sense. The finite groups `μ_m ⊂ ν(ℂ^*)` lie in `ker w_y`. They act trivially on cohomology when they lie in its identity
  component, e.g. when `w_y` is primitive on the current torus. At the first level the weights are roots, so this holds
  there; at deeper levels the text should say why.
* **Degrees.** `IC(Y)` is normalised `ℚ[d−1]`, so `H^*(Y, IC(Y)[1])` has series `t^{−d}IP_Y(t²)`. The stalk is
  `t^{−d}ℓ(t²)`.
* **Vertex stalk.** `IC(C)₀ = τ_{<d}H^*(link)`. The Gysin sequence of the Seifert link, with hard Lefschetz for
  `IH(Y)` and the ample orbibundle class, gives `H^k(link) = ` primitive `IH^k(Y)` for `k ≤ d−1`. This matches the code's
  `ell` (`2k ≤ d−1`).
* **Hyperbolic localisation.** It commutes with `π_*` (Braden; for non-normal `C`, use Drinfeld–Gaitsgory or a linearised
  quasi-projective embedding). The `λ`-fixed points of `Ĉ` lie over 0 and are the `T`-fixed points `y ∈ Y^T`. Those are the
  coordinate axes, provided no point of `C∖0` is supported on two or more coordinates whose weights (on the current torus)
  are pairwise proportional.
* **Local product.** The `T`-stable affine chart `{x_y ≠ 0}` of `Ĉ` is `(C_y × ℂ)/μ_m` with the product action of
  `λ_y` and of the fibre weight `⟨λ, w_y⟩`. Künneth gives `t^{±1}η(C_y, λ_y)`, with the sign convention matching "repelling
  ⇒ +1".
* **IP of Y.** `IP_Y = t^{d−1}Σ_y η(C_y,λ_y)` by Kirwan/Braden.
* **Choice of `ν`.** The intermediate terms depend on `ν`, the result does not. Using the scaling `ℂ^*` of a homogeneous
  ideal, as `spinor_pd_eta` does, is legitimate by passing to `T × ℂ^*`.
* **Verdict.** The proof is correct. Gap G3: the code's isolation check is pairwise only. A point of `C` supported on three
  coordinates with pairwise proportional weights, but with no such point on two of them, would escape it. This is
  theoretical: I know of no instance, and the agreement 2366/2366 below shows no effect.

### Lemma 23.2, line by line

* **(a) Type A.**
  * `S ⊂ [n−1]` and `T ≤ S` in the Gale order give `T ⊂ [n−1]`. The Schubert condition `dim(V ∩ ℂ^{n−1}) ≥ k` then gives
    `X_S ⊂ X'`.
  * On `π^{−1}(X')` the last row of `x` vanishes, since `im x ⊂ V ⊂ ℂ^{n−1}`. The leading blocks `x_{[m]}` with `m ≤ n−1`
    are those of `x' = x|_{ℂ^{n−1}} ∈ T^*_VX'`. The level `n−1` condition is automatic, since `x'² = 0`.
  * `x(e_n) ∈ V` gives the free `k` directions, which are the conormal directions of `X'`.
  * So `Λ_X ∩ π^{−1}(X') = Λ_{X'} × ℂ^k`, and over the cell the N-dimensional components correspond to each other. ✓
* **(b) Spinor.**
  * `s' ≤ s` forces `s'_1 = +`, so `K ⊂ X_s ⊂ X' = {V ∋ e₁}`. This is a Schubert containment; it is better stated that way
    than through the fixed points alone.
  * `x e₁ = 0`, and `im x ⊂ e₁^⊥` because `x` is skew. Each compression to `F ∋ e₁` has first column 0, so its
    characteristic polynomial is `t·χ(x̄|_{F/e₁})`. The flags `F_m/e₁`, `F'_n/e₁` are those of `D_{n−1}`. ✓
  * The codimension shift is `n−1`. ✓
* **Consequences.** They agree with my Kostant numbers, e.g. A_3_7 cells ⊂ [6] equal those of A_3_6.

## Errors, ranked by severity

1. **E1 (moderate; validation claims for the IP machinery are overstated).**
   * **(a) The D′ validation is 55/55, not 926/926.** Places: §23.5 "validated: on the 926 components of cells 0–9 … the
     two agree for all 926", §24 "Pfaffian `D′` resolution = completion on 926/926 components", resume note 07:04.
     * Of the 926 components with IP in both runs, only **55** contain a D′ point (resolution in one run, completion in
       the other).
     * **851** were computed identically in both runs. **20** were completed by palindromicity in both, at non-D′ points.
       I checked this from the two data files.
     * The 55 all agree, which validates the resolution.
     * *Repair:* "on the 55 components whose only untreated point is a D′ point, the resolution and the completion give the
       same IP (55/55); the other 871 are computed identically in both runs".
   * **(b) No blow-up step was validated on Gr(3,6).** Places: §23.0 "Validation: §23.1 (quadric cones) and Gr(3,6)
     (§23.3)" (the reference should be §23.2); §23.2 "Gr(3,6): η at 8612/8612 pairs … identical to round 6"; §24 "IP
     pipeline validated on Gr(3,6)".
     * **What was run.** The run giving 8612/8612 (`ipcomp_A_3_6_validation.log`, last two runs) shows recursion nodes
       `{'toric': 2686, 'Dprime': 72, 'det': 20}`, i.e. **no blow-up step**.
     * The toric pairs used round 6's own toric code (`toric_eta` imports `23_gr36eta.py`). D′/det used the ported round-6
       resolutions. So this validates the *pipeline* and the porting, not Lemma 23.1.
     * The earlier runs that did use the recursion had bugs, fixed at 06:31; they were not re-run on Gr(3,6) afterwards.
     * 23's own `23_etarec.py --test-gr36` crashes at the first refused pair (my log `etarec_test_gr36.log`).
     * **The gap is closed by my check.** Applied factor-wise, as `23_ipcomp.py` uses it, the current recursion reproduces
       round 6 at all 2366 isolated singular pairs (1906 conifold, 432 `2×3`, 20 `3×3`) and at the 8 toric cubic pairs.
       It refuses the 412 non-isolated ones and never differs. Together with Q^10 (IP per key = Lemma 4.2, 1609/1609),
       Lemma 23.1 is validated.
     * *Repair:* state what each validation exercised and cite this check (`R23g_etatest.py`, `R23g_logs/etatest.log`).
       Fix or remove `--test-gr36`.
2. **E2 (minor–moderate; a heuristic inside a [proved] lemma).** Places: Lemma 23.3 ("others from a library of stalks
   obtained earlier, keyed by the Hilbert series of the factor and used only if all earlier instances agree"; "with
   several bad points of one unknown class ℓ, `(n_att − n_rep)·ℓ` is determined") and §24 "Proved … Lemma 23.3".
   * **Why it is not proved.** The local IH stalk is an invariant of the singularity germ. The Hilbert series of the
     graded factor does not determine it, and the code (`bad_key`, `multi_bad`) also assumes that all unknown points of
     one key share one `ℓ`.
   * **Evidence that it can fail.** The E_6 run reports "stalk library: 5 factor classes (1 ambiguous)": one Hilbert key
     received two different completed stalks. By factor kind, the likely pair is (12 variables, dim 7, ten quadrics),
     binomial `ℓ = 1+3s+3s²+s³` against non-binomial `ℓ = 1+2s+2s²+s³`.
   * **No reported number depends on it.** Pass 2 ("completed with library stalks") succeeded for **no** component in
     any round-7 log. All completions are single-bad-point completions.
   * *Repair:* state Lemma 23.3 for one unknown point, plus points whose stalks are known by proof. Call the library
     a heuristic (or key it by an isomorphism invariant of the ideal up to coordinate rescaling). Say that no reported
     `IP` used it.
3. **E3 (minor; how the D_6 ω_1 agreement is described).** Places: §23.1 last parenthesis, §24 "the first new cup with
   a complete geometric prediction, made before reading any front-26 data for it (…my rule-count … predates the cell
   runs)".
   * **What was known when.** Front 26 computed 14020 at 03:16–03:18 and, in its round 1 (§3.4, commit `daf787d`,
     04:39:58), ran 23's own `23_modelD.py` for n = 6. It found the multiset of the 1624 Ext polynomials equal: "observed —
     the model existed". So when round 7 started, the agreement of the §4 rule with front 26 was already known. The
     04:48 rule count recomputes it and predicts nothing.
   * **What round 7 adds.** The components of `Λ ⊂ T^*Q^{10}` are exactly the §4 varieties, every cell as predicted at
     05:00:37. This upgrades front 26's observation to an agreement of two independent computations, the brane-free
     KLRW combinatorics and the geometry of Λ.
   * *Repair:* say this. Call it "confirmed", not "predicted". Drop "before reading any front-26 data" for the totals,
     which were known.
4. **E4 (minor; silent de-duplication).** Place: `23_cells7.py`, `do_task`: `if any(o["K"] == gb for o in out): continue`.
   * **The risk.** In unsliced runs, two distinct primes of one stratum with the same projection `K` are counted once,
     without a message. If Λ had a component that is not the conormal of its projection, sharing `K` with `T^*_KX`, the
     count would be low and nothing would show it. (In sliced runs the de-duplication is correct.)
   * **Not observed.** My code keeps every prime and found no duplicate `K` in Q^6, Q^8, Q^10, E_6 cells 0–16 and the
     D_5 cells of dimension ≤ 8.
   * *Repair:* count and log the dropped primes. Better, assert that there are none in unsliced mode.
5. **E5 (minor; status of the partial cases).** Places: §§23.4–23.7, "every component found is … a component" (§23.2,
   conormality: "this makes `T^*_KX` a component").
   * **The missing condition.** "Component of Λ" needs Λ pure of dimension `N` everywhere. `≥ N` is proved (Krull, the
     `N` coefficients). `≤ N` is computed only in the strata actually run.
   * **Where it bites.** In E_6, D_5 ω_5, sl_7 ω_3, sl_8 ω_4 and D_6 ω_6, a component `Z'` of dimension `> N` with generic
     point over an unrun or unfinished cell (necessarily Bruhat-higher) could contain a found `T^*_KX`. In that case the
     found variety would not be a component, and the per-cell count would count N-dimensional components of Λ over the
     cell rather than components of Λ.
   * *Repair:* add "given purity of Λ over the cells not run" to the per-cell confirmations in the partial cases.
6. **E6 (minor; record of the predictions).** Places: §23.0 "recorded 05:00:37", §24.
   * **Self-stamped.** `pred_cells.log` was rewritten at 05:27:54 (mtime 05:27:59), and nothing was committed before
     07:27:54. So the 05:00:37 stamp is self-reported, as in R23f E4. The watchdog start lines are consistent with it
     (Q^10 cells from 05:08:03).
   * **Q^6 is not in the log.** §24 lists Q^6 among "every cell that finished agrees", but Dq_4 is not in
     `pred_cells.log`.
   * *Repair:* say "self-stamped; consistent with the run start times". Commit prediction files in future rounds (a commit
     time is verifiable). Mark Q^6 as validation.
7. **E7 (cosmetic; discipline).** Several round-7 jobs ran in parallel. The D_5 9-cell rerun (peak 1.11 GB, 05:27–06:22)
   overlapped with the E_6, Gr(3,7) and ipcomp jobs (each ≤ 0.5 GB). The D_5 10-cell (06:25–07:23, `--mem-gb 8`) and the
   Gr(3,7) 457 run (06:35–07:23) also ran together. Both were stopped by the author, and their logs have no peak line.
   `23_cellrun7.sh` passes `--mem-gb 8`. Every recorded peak is ≤ 1.11 GB. Record this.

## Gaps (not errors)

* **G1. Characteristic 0 / absolute irreducibility** of all round-7 components: open, as stated (R23f G1). My
  recomputations are mod 31991 and agree with 23's mod 32003 everywhere I compared. This is evidence for stability under
  the change of prime, not a proof.
* **G2. Identification of the D′ factor.** `spinor_pd_eta` compares only the monomial *supports* of the generators with
  those of the Pfaffians, plus `dim = 6`. It has no coefficient invariant like round 6's det/permanent test. The 55/55
  agreement with completion covers this in practice. Add an invariant, or test the ideal against the Pfaffian ideal after
  solving for a torus rescaling.
* **G3.** The isolation check in `23_etarec.eta` is pairwise (see Lemma 23.1 above).
* **G4. Keys are not unique.** `(K^T, dim K)` separates only 1906 of 1909 E_6 components and 1609 of 1624 Q^10 components
  (23's own `distinct keys` lines; my E_6 run: 199/200 in cell 14, 398/400 in cell 16). §23 does not say so. Any future
  type-by-type comparison with front 26 needs a finer invariant, e.g. the hyperbolic stalks or the ideal.
* **G5. A reason for the per-cell count** (requested). None is in the text; here is a route.
  1. **Cells.** Over the chart at `p_J`, `T^*X ⊃ T^*X°_J × ℂ^{att}`. The fibre-slicing lemma gives `Λ ∩ π^{−1}X°_J ⊇
     Λ_J × ℂ^{att}`, with `Λ_J ⊂ T^*X°_J` the sliced system; equality on the N-dimensional part is what the sliced runs
     use.
  2. **Slices.** `dim T^*X°_J = 2|J| = 2ht(ω − μ_J) = dim \bar W^ω_{μ_J}`, the BFN generalised slice with one red strand.
     For extremal `μ` it should be an affine space. The restricted GT functions should be its Cartan generators.
  3. **Count.** The main principle (components of the GT zero fibre ↔ simples of the weighted KLRW algebra, here with
     one red strand) gives `dim(U(n⁻)⊗V(ω))_{μ_J}` simples by Webster's one-red-strand count.
  4. **Sum.** Summing over `J` is Webster's standard stratification of the two-red-strand block by the weight `−μ_J` of
     the `V(ω*)` factor, refined by the cells. This is the BB-cell ↔ `Δ_J` dictionary of §9.1, since
     `(U(n⁻)⊗V(ω)⊗V(ω*))_0 = ⊕_μ (U(n⁻)⊗V(ω))_μ ⊗ V(ω*)_{−μ}` with one-dimensional `V(ω*)_{−μ}`.

  Steps 2–3 are not proved. Recording this would turn the per-cell count from a fitted formula into a consequence of the
  main conjecture applied to one red strand.
* **G6. E_6 definition.**
  * In type D the choice `exp(zx)` instead of `(1−zx)^{−1}` matters, since `x² ≠ 0` on `T^*Q`. It is justified there by
    the KLRW match (D_4, D_5, and now D_6 through front 26). E_6 inherits it by analogy; say so.
  * My Poisson check supports the definition: completely integrable, conic. It does not identify it with the BFN
    Cartan.
* **G7. The hard strata are hard for my method too.** E_6 cell 17: one stratum took more than 20 min, and the
  alarm-based limit then crashed libsingular (`e6_cell17.log`). D_5 9-cell: supports ≤ 7 give 288 components, equal to 23's
  support counts, but the first two support-8 strata did not finish in 600 s each (`spin_D5_9cell.log`). So the obstruction
  the author reports (§23.7) does not depend on the algorithm (minAssGTZ with splitting vs minAssChar without), nor on the
  form of the equations (flag compressions vs fundamental matrix coefficients).

## Cosmetic

* §0 was not updated for round 7. Add a row for D_6 ω_1: 1624/1624, 14020, type by type equal to front 26's multiset,
  observed by front 26, components now computed. Add one line on the per-cell count.
* "about 85" cells: give the count. 90 finished cells were compared, 68 of them after a logged prediction; see 1c.
* Lemma 23.3: completed `IP`s are palindromic by construction, so palindromicity is no check for them. Non-negativity and
  `ℓ₀ = 1` remain.
* `23_conormal.py --control` (cut `K` by a coordinate hyperplane) passes 36 of 39 in E_6 cell 12 (`conormal_tests.log`).
  It is not discriminating and is rightly not cited; the scrambled-duality control is.
* The D_6 ω_6 completions give `ℓ = 1+s²` for the cone over Gr(2,5). This agrees with the value from Lemma 23.1 in D_5,
  a consistency worth one sentence.

## Repair list for a fixer

* **R1 (E1a)** §23.5, §24, resume 07:04: "926/926" → "55/55 (components with a D′ point); 871 computed identically".
* **R2 (E1b)** §23.0, §23.2, §24: say that the 8612/8612 Gr(3,6) run used the toric lemma (round 6 code) and the ported
  resolutions, with no blow-up step. Cite R23g's factor-wise test of Lemma 23.1 (2366 + 8 agree, 412 refused, 0 differ;
  `R23g_etatest.py`) and the Q^10 per-key check (1609/1609). Fix the reference "§23.3" → §23.2. Make `23_etarec.py
  --test-gr36` catch refusals.
* **R3 (E2)** Lemma 23.3 and §24: restrict the [proved] statement to a single unknown point (or unknowns whose stalks are
  proved). Mark the Hilbert-series library and the "common ℓ" step as heuristics, mention the E_6 ambiguous key, and say
  that no reported IP used the library.
* **R4 (E3)** §23.1, §24: front 26 compared the §4 rule at n = 6 first (03:19, `daf787d`). `pred_modelD_6.log` is a
  recomputation. Round 7's content is the geometric identification (and per-cell predictions). Wording: "confirmed".
* **R5 (E4)** `23_cells7.py`: log, or assert the absence of, primes dropped by the `K`-de-duplication in unsliced mode.
* **R6 (E5)** §§23.4–23.7: in the partial cases, "component of Λ" and the per-cell confirmations are conditional on
  purity over the cells not run.
* **R7 (E6)** §23.0, §24: "recorded 05:00:37 (self-stamped; consistent with run start times)". Q^6 is validation (not in
  the log). Commit prediction files in future rounds.
* **R8 (G4, G5, G6, cosmetic)** Mention the non-unique keys. Optionally record the heuristic route G5 and the referee's
  Poisson-commutation check of the E_6 system. Update §0. Record E7.

## What I verified independently (scripts `checks/R23g_*.py`, logs `checks/R23g_logs/`)

| claim | script | result | log |
|---|---|---|---|
| RHS of the per-cell formula, all cells of 11 cases; totals | `R23g_kostant.py` (own roots, weights, Kostant DP) | = `pred_cells.log` everywhere; every finished cell's count = RHS | `kostant.log` |
| §4 model for n = 4, 5, 6; Lemma 4.2; terms | `R23g_quadric.py --model-only` (own enumeration) | 124 / 449 / 1624; 554 / 2854 / 14020; D_6 terms as stated; Ext multiset = 23's `thr_D6_w1.json` = front 26's 1624 types | `quadric_model.log` |
| components of Λ ⊂ T^*Q^{6,8,10}, cell by cell | `R23g_quadric.py` + `R23g_decomp.py` (GF(31991), minAssChar, all primes kept, own GT form) | 124 / 449 / 1624; every cell = model = prediction; each component = exactly one model variety; no duplicate K; keys = 23's | `quadric_D4.log`, `quadric_D5.log`, `quadric_D6.log` |
| E_6: relations, degrees `1..v_i`, Poisson commutativity, independence | `R23g_e6.py --poisson` (own 27-dim rep, canonical momenta) | degrees exactly `1..v_i`; 0 non-zero brackets, rank 16 in 5 charts; controls: extra function 48/48 brackets ≠ 0; GT on T^*Gr(3,6) 0 (control 27) | `e6_poisson.log` |
| E_6 cells 0–16 | `R23g_e6.py --cells … --conormal` | 1909 = prediction = 23 in every cell; all conormal; keys = 23's; scrambled-duality control fails except the point | `e6_cells_a.log`, `e6_cells_b.log`, `e6_conormal_small.log`, `e6_conormal_b.log`, `e6_conormal_keys.log` |
| D_5 ω_5 cells of dim ≤ 8 with a different equation system (true fundamental matrix coefficients) | `R23g_spin.py` | 654 = prediction = 23; keys = 23's; all conormal | `spin_D5_small.log` |
| D_5 ω_5 9-cell (partial) | `R23g_spin.py --fork` | supports ≤ 7: 288 = 23's; two support-8 strata > 600 s; stopped | `spin_D5_9cell.log`, `spin_D5_9cell_alarm_stopped.log` |
| Lemma 23.1 implementation vs round 6; Q^10 IP per component | `R23g_etatest.py` (wraps `23_etarec.eta`) | factor-wise: 2366 isolated + 8 toric pairs agree, 412 refused, 0 differ; Q^10 1609/1609 keys equal Lemma 4.2 | `etatest.log` (and `etarec_test_gr36.log`: 23's own test crashes) |
| D′ validation count | data files | 55 with D′, 851 identical, 20 completed in both | (inline, resume notes) |
| partial geometry vs front 26 (referee only) | `R23g_vs26.py` | sub-multisets for D_5 ω_5 and sl_7 ω_3; D_5 dims 0–5 equal incl. Ext classes; D_6 ω_1 equal | `vs26.log` |

Not rerun by me: the type-A cells of Gr(3,7)/Gr(4,8) and the spinor D_6 cells; 23's completions and the D′ resolution
numerically (only their mutual agreement was checked); characteristic 0.
