# R23b — Referee report on round 2 of `23_minres_combinatorics.md` (§§9–13) and its REVISION NOTES (after R23)

## RESUME NOTES (referee; saved incrementally)

* 2026-11-29 18:45, start. Read README_FOR_PROVERS, 23 in full (778 lines, round 1 + REVISION NOTES + round 2), R23,
  21 §§2.1–2.2, 4.2′, 7.3–7.4, 20 §§1.3, 7, 02 §§1.2, 7.1, and the author's scripts 23_hyp, 23_env, 23_enveuler,
  23_envprobe, 23_onered, 23_count, 23_blockrank. Own scripts `checks/R23b_*.py`, logs `checks/R23b_logs/`.
* 18:55 η recomputed independently (`checks/R23b_eta.py`: point count over F_q of K ∩ (repelling cell), R23's zero-fibre
  ideals, interpolation in q with one extra prime as check). **All pairs agree with 23_hyp.py**: Gr(2,4) 94/94 (2 pairs
  2t^e), Q⁶ 482/482 (20 pairs 2t^e), Gr(2,5) 602/602 (27 pairs 2t^e); every count a polynomial with non-negative integer
  coefficients; BB sum = IP for every component. Attracting-set count = η(1/t) (Gr(2,4), 94/94). Logs `R23b_logs/eta_*.log`.
* 19:05 KLRW side, sl_4 ω_2, own code (`checks/R23b_envmin.py`: pairing-rank method, no decomposition of vertex
  projectives; own splitting only for type representatives; loader 15_load + klrw products; nothing of 21_top / 23_env):
  **P1 94/94 with own η and own (R23) components, the two 2t^e pairs confirmed; η(1/t) would fit only 20/94; P1′ type by
  type and by (h, a); cup Ext = t^codim IP 34/34.** Second seed/prime identical; negative control detected.
* 19:06 D_4 ω_1 with R23b_envmin killed at 4.18 GB (caches; not in the brief; not redone). P2 independently on three cubes
  (`checks/R23b_onered.py`): sl_4 `213`, sl_4 `2132`, D_4 `12342`: all agree.
* 19:12 Count formula recomputed (`checks/R23b_count.py`): all counts and predictions reproduced; 21's "49" explained.
* 19:20 Partial η checks on the D_5 / sl_6 model sides (|J| ≤ 4): Q⁸ 1387/1387, Gr(2,6) 2067/2067.
* 19:20 Literature read (TeX sources): Webster 1611.06541v6, 1309.3796, 1904.05415; KWWY 2203.12429; BLPW 1010.2001.
* 19:35 Report written (this file). **No job of the referee is running** (the two `22_watch` processes on the machine at the
  end belong to other agents: `21_probe.py env A 2 2 1221122`, `22_brane.py A 5 3`). Report complete.

## Verdict in brief

No fatal error, and nothing numerical that I recomputed is wrong. The central new claim P1 (single envelopes give
hyperbolic stalks) is **correct in every case I could check independently**. η is the right object with a consistent
convention, and the KLRW data discriminate it from its Verdier dual η(1/t) and from every shift of the local IH. The
problems are about the weight of the evidence and about stale or incomplete text:
* rank-level claims are extended to the D_5 / sl_6 types that were only tested by Euler characteristic;
* P2 is tested only through multisets;
* the R8 "pin" points to a version of `21_probe.py` that is stored nowhere;
* a few sentences were not updated after R23;
* §12 leaves out the parts of the cited literature that come closest to the conjecture.

## Verdicts per claim

| # | claim (place) | verdict |
|---|---|---|
| 1a | §9.1 convention: λ (type A `⟨λ,ε_i⟩ = i`, type D `i−n−1`); `X°_J` = repelling set = Schubert cell of the Borel fixing `p_∅`, dim `|J|`; `X⁺_J` attracting, dim `N−|J|`; `Δ_J ↦ j_!ℂ_{X⁺_J}[N−|J|]`; `η = H_c^*(K∩X°_J; IC(K))` (§9.1 "General form") | **correct.** The chain `Hom(j_!ℂ_{X⁺}[N−|J|], F) = H(X⁺, j^!F) = (i^+)^*(g^+)^!F ≅ (f^−)_!(g^−)^*F = H_c(X°∩K; F)` is the contraction lemma followed by Braden's theorem for `λ^{−1}`. So η is "H_c of the **repelling** set", not of the attracting set. The other choice, H_c of the attracting set, is the Verdier dual `η(t^{−1})`; I checked that numerically (94/94, `eta_A4_attracting.log`). The text's description of Braden's exchange is right |
| 1b | §9.1 ω_1 derivation "proved from 02 and 21 Prop. 2.2" | **correct.** By 02 Def. 1.2, `hdeg(k;A,C) = k + |B_L| + |C|`, `S_k` sits in degree `|J_k| = k`, and the envelope degree is `|B_L|+|C| = a + (n−k−b)` (21 Prop. 2.2). The sheaf side gives `h = (n−k) + 2a − (|S|−1)`, and the two agree. `S_k` is its own minimal model (pairwise different types, arrows only). `p_{J_k} = e_{k+1}` (1-based) has exactly `k` repelling weights for this λ. With the opposite cocharacter, or with `j_!ℂ_{X°}[|J|]`, the degrees would be `t^{k+b−a}`, which does not fit. *Restriction:* ω_1 fixes the convention only through smooth `K`, so it cannot by itself separate η from other rules that agree at smooth points. The singular sl_4/sl_5/D_4 data do separate them (see 1d) |
| 1c | η computed correctly (23_hyp.py local cone/blow-up formula; §13 "proved" local formula) | **correct.** My own derivation agrees: decomposition theorem for `Tot O_Y(−1) → C(Y)`, base change of hyperbolic localisation along the proper map, BB on the smooth `Tot`. I also recomputed η **independently by point counting** (R23's ideals, global coordinates, local IC weights) for **all** pairs of Gr(2,4) (94), Q⁶ (482) and Gr(2,5) (602), and for the |J| ≤ 4 pairs of Q⁸ (1387) and Gr(2,6) (2067). Everything agrees, including all 2 + 20 + 27 (+63 + 126) pairs with `η = 2t^e` |
| 1d | P1 exact: 94 / 482 / 602 pairs (§9.3(a)) | **correct for sl_4 ω_2, independently recomputed** (own KLRW code, own η, own components): 94/94, both 2t^e pairs, linear with the cup's offsets, per-envelope counts and degree vectors as in the §9.2 table. The test is sharp: η(1/t) fits only 20/94 pairs. D_4 ω_1 and sl_5 ω_2 were not independently rerun (my attempt on D_4 exceeded 4 GB); the author's runs use 21_top (refereed by R21) |
| 1e | P1 Euler test 4490 / 8415 (§9.3(b)) and rank level 427 / 557 (§9.3(c)) | **correct as computed, with the restriction stated by the author for (b).** The test keeps the position grading `a`. So it is not the `t = ±1` specialisation: in a linear envelope it recovers the whole polynomial (`Σ_a χ_k(T,a)q^a = ±q^{s_T}·P(−q)`). It **cannot see** (i) a cancelling pair `(T,a,h), (T,a,h+1)` that survives inside an envelope, i.e. non-linearity and surplus multiplicities; (ii) a type that occurs in an envelope's minimal model only in such pairs (outside `K^T`); (iii) P1′ at rank level. `Σ_{k,T,a}|χ_k| = 2854 / 4273` is implied by the agreements plus the BB identity, so it is not an extra check. The two D_5 joins are separated *by the P1 prediction itself*, which is a consistency check, not an independent identification (see E2) |
| 2 | P1′ (§9.2, §9.3) | **correct as a statement about terms; computed for sl_4 ω_2 (independently), D_4 ω_1, sl_5 ω_2 and the probe types; only at the χ level for the 26 V̄-types.** Logically, P1′ ⟺ (given P1 and (iii)) the BB identity `Σ_p η_{K,p} = t^{−dim K}IP(K)`. That identity is a **theorem** (Kirwan; Braden's hyperbolic-localisation decomposition of IH by purity), not just a computed check. On the KLRW side P1′ says that the spectral sequence of the envelope filtration of the top complex degenerates at `E_1`. Equivalently, the twisted complex of the envelopes' minimal models (with transferred gluing maps) is already minimal. So the minimal resolution is **filtered** with associated graded `⊕_J min(S_J)[|J|]`: equal term by term, **not a direct sum of complexes** (its differential has gluing components). The wording "direct sum of the minimal resolutions … term by term" is acceptable; "BGG resolution by minimal models" should say "filtered". **No conflict with R21b:** my per-envelope ranks give 4+2+2+2+2+4 = 16 cancelling pairs, all internal. The stored minres uses 12 internal + 4 gluing pivots, which is another valid elimination (F21b showed four Serre summands can serve as source or target). The survivors then carry other envelope labels (R23 E1). Both give 100 summands |
| 3 | P2 on 11 certified one-stack cubes (§9.4) | **correct as computed (multiset level); I checked three independently**: sl_4 `213` (p=24: 8/8; "all K through p" would give 16), sl_4 `2132` (p=34: 15/16, incl. `t+t³`), D_4 `12342` (p=−2: 30/32, incl. `t+t³`, `t²+t⁴`; "all K through p" gives 60). *Restriction:* only multisets of Ext polynomials are compared. No bijection types ↔ components is tested. For cubes without cancellation (e.g. `213`) the test reduces to a count of dimensions. The heuristic is labelled as such; the triple-colour case is undecided, as stated |
| 4 | count formula and predictions (§10) | **numbers correct** (sage roots/weights, own Kostant DP). All 10 known counts are reproduced, and so are 1120, 1630, 7914, 1624, 32948, 50604, 97301. **Justification:** Webster 1309.3796, Prop. tilde-iso (read): `K⁰_q(T̃^λ) ≅ U_q^{−,ℤ}⊗V_λ^ℤ`. Applied to the project's algebra (Webster's `T̃^{(ω,ω*)}` after the rescaling of 21 Remark 1.2, over a field with non-zero parameters), it is a **theorem that the weight-0 space has exactly that many indecomposable projectives = simples**. The dual canonical basis is not needed for a count. **Not a theorem:** that the cup uses *every* simple of the weight space. That is proved for ω_1 and computed for sl_4 ω_2 (21 §4.2′, the whole 180-state block), and only observed in the other cases. The predictions "#types of the cup = 1120, …" and "= #components of Λ" are therefore conjectural. One of the "ten" (sl_7 ω_2, 2122) is compared with the rank-2 rule, not with KLRW data or a computed Λ. **The 49 of 21:** it is the Crawley-Boevey count `dim U⁻(D̃_4)_δ` = 45 (real-root partitions) + 4. I found `49 = 2·34 − dim(U⁻⊗V(2ω_2))_0 = 68 − 19`. So 49 counts the algebra in which the two framing strands occur in either order (KLR of the bigger quiver), a different module. 23 counts `U⁻⊗V(ω)⊗V(ω*)` with `W_L` left of `W_R` |
| 5 | §11 block ranks "all maximal" (376 / 2862 / 3304) and recipe §11c | **correct and not overstated.** Rank invariance is right: positivity makes degree-0 isomorphisms block-diagonal and `dim B_1 ≤ 1`. The (m₀, m₁) distribution for sl_4 is 228 × (1,1), 66 × (2,1), 66 × (1,2), 16 × (2,2). Most blocks are 1×1, so "maximal" mostly means "non-zero", as the author's "weak test" remark admits. The model-side check is a hand computation for sl_4 pairs only, as stated. **The recipe is incomplete exactly as stated:** the model supplies the types, the terms and the arrow pattern. It does not supply (a) `B_1 ⊗ B_1 → B_2` with signs, i.e. the quadratic relations needed for `K_h`, and (b) the realisation of the idempotents and arrows in the KLRW presentation. In principle (a) is contained in the sheaf model, as the degree-≤2 Yoneda algebra of `⊕IC(K_T)` (B = its quadratic dual), but it was not computed. The text says exactly this |
| 6 | §12 literature | **accurate as far as it goes, but incomplete; the conclusion stands.** Thm A of 1611.06541 is quoted correctly (fully faithful `Õ^!_Coulomb → Õ_Higgs`; equivalence for ADE/affine-A quiver gauge theories with smooth `M_{H,ξ}` and for unimodular hypertoric cases); so are thm:wKLR and thm:Coulomb-O. Omitted, and more relevant for the *non-cyclotomic* block: (i) the same paper's statement for the category `W̃` of **all integral weight modules**: a fully faithful `W̃^!_Coulomb → D(V/G)`-mod "independent of any properties of V or G"; (ii) `A_P ≅ Ext^•(L_P, L_P)^op` with `L_P` semisimple on `V/G`; (iii) Cor. dual-canonical. Together these make the algebra itself an Ext-algebra of IC sheaves, but on the **Higgs side** (`V/G` = framed-quiver representations), not on `G/P`. Hence Conjecture 2.1 does not follow from them. KWWY 2203.12429 (not read by the author) gives integral GT modules ≅ flavoured-KLRW modules for every Dynkin quiver (Cor. co:wKLR). It also states a **characteristic-cycle conjecture** (category O ↔ top BM homology of the attracting locus 𝔄), which is the category-O analogue of Conjecture 2.1(i). In the hypertoric case BLPW 1010.2001 prove `supp[Loc(L_α)] = [C_α]` (relative-core components). For ω_1 the **extended core** (zero set of the moment map) is exactly 23's Λ (Prop. 3.1). This is the closest proven instance, but only for category O, not for the whole block and not for (iii). I know of no result that gives Conjecture 2.1 |
| 7 | R1–R8 repairs | **mostly applied correctly; three gaps** (E3–E5): R7 not carried into §8; R6 leaves a stale sentence in §2; R8 records the hash of a version that is stored nowhere. Clause (ii) is restated correctly. The multiplicity form (R23) is indeed the `t = 1` specialisation of P1: `η(1) = ℓ(1)`, because hyperbolic localisation preserves Euler characteristics and both are pure of one parity. "Equivalently" (vertex projectives vs envelope minimal model) is an observed equivalence (true in all computed cases), not a definitional one. The two Q⁸ joins are separated using P1 itself (E2) |

## Errors and gaps, ranked

1. **E1 (moderate-minor; §9.3 "Verdict on P1, P1′", last sentence; §13 "Computed", last bullet of P1; RESUME NOTES §9.3
   "Every envelope's minimal model is linear; all brane-level cancellation is inside envelopes").** For D_5 ω_1 and sl_6 ω_2
   the conclusion "the cup's minimal resolution is, term by term, the direct sum of the minimal resolutions of the Δ_J" and
   "every envelope minimal model linear" are stated for the whole cup. At rank level they hold only for the 427 / 557 probe
   types. For the remaining 22 / 4 types (V̄-probes) only the Euler test was run, and it cannot detect a surviving cancelling
   pair inside an envelope, i.e. a failure of linearity or of P1′ at rank level. The text states the gap in (c) but then
   draws the unrestricted conclusion.
2. **E2 (minor; §9.3(b), REVISION NOTES R3, §0 table D_5 row, §4 note).** "The envelope data separate the two joins
   `Q₁₂∗Q₃₄₅`, `Q₁₂₃∗Q₄₅`": the separation picks, for each type, the join whose **P1 prediction** fits. It is therefore not
   an independent identification. As a test of P1 on those two types it is weaker (one of two assignments must fit). It is
   still non-trivial (the assignment is unique and the two types go to different joins, `enveuler_D5_w1.log`). In
   `23_envprobe.py` an ambiguous type counts as a success if *any* candidate fits; uniqueness and distinctness are not
   checked there. R23's suggestion (arrows / Koszul blocks to the cones) remains the independent separation.
3. **E3 (minor; R8 / `23_probe.py` docstring).** The recorded sha256 prefix `60c0d0414445b118` is that of an uncommitted
   working-tree version of `21_probe.py` that no longer exists. The current working tree is `b591b800…`. The committed
   version, unchanged since at least 16:14, is `8c9b97ef…`. So the 16:44 run is still not reproducible and R8 is not
   effectively applied.
4. **E4 (minor; §8 "Proved", Cor. 3.2 bullet).** It still says "(the fixed-point dictionary for ω_1 was not checked)",
   which contradicts the R7 revision of §3.1 and §9.1/§13.
5. **E5 (minor; §2 "Why this is natural", stale after R6).** It still says Webster 1904.05415 was read for "existence and
   title … statements not read" and "not checked against the paper's statements", while REVISION NOTES R6 and §12 report
   reading it. §8 "What would refute the model" still lists "a D_5 ω_1 minimal resolution with fewer than 2854 summands
   once coverage is certified", which has been run and passed (R23 §3).
6. **E6 (minor; §10).**
   * "[the count is a theorem input]" is right for the number of simples of the weight space, by Webster 1309.3796
     Prop. tilde-iso. Citing the dual canonical basis [WebCB 8.7] is unnecessary.
   * The step "every simple of the weight space is a type of the cup" is not a theorem: it is proved for ω_1, computed for
     sl_4 ω_2, and observed elsewhere. The predictions 1120, … rest on it and should say so.
   * "All ten agree": one of the ten is the rank-2 combinatorial rule (sl_7 ω_2), not data.
7. **E7 (minor; §12).** It omits the `W̃` statements of 1611.06541 (the whole integral-weight category: fully faithful
   `W̃^! → D(V/G)`-mod, `A_P ≅ Ext(L_P,L_P)^op`, dual canonical basis). It also omits KWWY 2203.12429's general GT ↔ KLRW
   equivalence and its characteristic-cycle conjecture, and BLPW 1010.2001's support theorem / extended core. None of these
   implies Conjecture 2.1, but they are the precise points of contact.
8. **E8 (minor; §9.4).** "P2 agrees on 11 coverage-certified cubes" compares multisets of Ext polynomials only. Some cubes
   (e.g. sl_4 `2`, `23`, `21`, `213`) have no cancellation at all, and there the agreement is a dimension count. The
   bijection types ↔ components is not tested in one-stack cubes.
9. **E9 (cosmetic; §9.2/§9.3 wording).** "`Ext(Δ_J, L_T)`" is computed as `H(Hom(S_J, L_T))`. This equals Ext only because
   `S_J` resolves `Δ_J` (20 (H-mod)(b), computed), so cite that. The P1′ description "BGG resolution at the level of minimal
   models" should say "filtered by envelopes, with associated graded ⊕ min(S_J)[|J|]".

## What I verified independently, and how

| item | method | result | log |
|---|---|---|---|
| η, all pairs of Gr(2,4), Gr(2,5), Q⁶ | `R23b_eta.py`. F_q-points of `K ∩ R_p`; `R_p` = repelling set computed from global coordinates; K from **R23's** ideals; local IC weight `(1+q)^{#vanishing blocks}` (A) resp. `∏(1+q^{|B|−1})` (D); `t^{dim K}η = C(t²)`. Interpolation from `dim K + 1` primes, checked at one more prime. Purity: Braden Thm. 8 + pointwise purity | 94/94, 602/602, 482/482 agree with `23_hyp.py`; all counts polynomial with non-negative integer coefficients; `Σ_p η = t^{−d}IP` for all 34+143+124 | `eta_A4.log`, `eta_A5.log`, `eta_D4.log` |
| η, Verdier dual | same, attracting set | = η(1/t), 94/94 | `eta_A4_attracting.log` |
| η, Q⁸ and Gr(2,6), `|J| ≤ 4` | same | 1387/1387, 2067/2067 | `eta_D5_maxJ4.log`, `eta_A6_maxJ4.log` |
| KLRW side sl_4 ω_2, the 6 envelopes and the whole brane | `R23b_envmin.py`, own code. The multiplicity of `P_T⟨a⟩` in `P_v` is the rank of the pairing `(g_TAe_v)_ρ × (e_vAg_T)_{−ρ} → κ`. Top-complex ranks are ranks of `(y, x) ↦ coeff_{g_T}(y d x)`. No decomposition of vertex projectives; own E_0-splitting only for representatives and as a cross-check (counts = splitting at all 56 states). Brane via 15_load; products by klrw | 34 types; brane 132 → 100 (by h `1,6,10,24,18,24,10,6,1`); envelopes 24,21,21,21,21,24 → 16,17,17,17,17,16 with the §9.2 degree vectors; **P1 94/94** (incl. both 2t^e pairs), no type outside `K^T` in any envelope minimal model, all linear with the cup offsets; **P1′** type by type and by (h, a); cup Ext = `t^codim IP` 34/34. η(1/t) fits 20/94. Second seed/prime identical. Negative control: dropping 2 internal components at a twin vertex of S_0 makes P1 fail there | `envmin_A3_w2.log`, `_seed7.log`, `_neg.log` |
| P2, three one-stack cubes | `R23b_onered.py`: cube from `13_lib.Rec` (tree formula), the same pairing-rank code, own η, own `X_J^T` (dominance order on weights = inclusion of order ideals for minuscule weights; `K ⊆ X_J ⟺ K^T ⊆ X_J^T` by the BB decomposition into Schubert cells) | sl_4 `213`, `2132`, D_4 `12342`: agree (8/8, 15/16, 30/32) | `onered_*.log` |
| counts | `R23b_count.py`: sage `RootSystem` positive roots, Weyl orbits of the fundamental weights in sage's weight lattice (size checked against `WeylCharacterRing` degree), own box-DP Kostant function | all 10 known + 7 predictions reproduced; 49 = 45 + 4 = 68 − 19 | `count.log` |
| ω_1 dictionary | by hand from 02 Def. 1.2, §7.1 and 21 Prop. 2.2 | consistent (1b) | — |
| literature | TeX sources (arXiv e-prints) | as in 6 | — |

Not checked: the D_4 ω_1 / sl_5 ω_2 exact P1 runs (my D_4 attempt hit the 4 GB limit); the D_5 / sl_6 KLRW sides (I only
read `23_enveuler.py` and `23_envprobe.py` and their logs); the 8 other P2 cubes; the triple-colour charts; the D_4 / sl_5
block ranks.

## Repairs for a fixer

* **For E1.** In §9.3's verdict, §13 and the resume notes, restrict "term by term the direct sum", "every envelope minimal
  model linear" and "all cancellation is internal" to the three exact cases and the 427 / 557 probe types. For the 22 / 4
  V̄-types write "consistent at the level of graded Euler characteristics". To close the gap, run the per-envelope ranks for
  those 26 types. `23_envprobe.py` with the V̄ rows (`--vbar`) restricted to `T(t)` probes would do it, or
  `R23b_envmin.py`'s pairing-rank method with the V̄-block idempotents.
* **For E2.** Say that the join separation uses P1. Make `23_envprobe.py` require a unique fitting candidate and distinct
  assignments. For an independent separation, compute the arrows (Ext¹) from the two join types to the cones over Q⁶ / Q⁴,
  as R23 suggested.
* **For E3.** Commit a snapshot, e.g. `checks/23_probe_21probe_snapshot.py` (any name without `_local`), and rerun
  `23_probe.py` against it. As a check, rerun it with the committed `21_probe.py` (`8c9b97ef…`, older than the 16:44 run)
  and compare with `23_data/probe23_*.json`.
* **For E4 and E5.** Update the §8 Cor. 3.2 bullet ("dictionary proved, §9.1"). Update the §2 sentence on 1904.05415. Mark
  the §8 refutation item "run and passed (21 §11.5, R23 §3)".
* **For E6.** Cite Webster 1309.3796 Prop. tilde-iso (`K⁰_q(T̃^λ) ≅ U_q^{−,ℤ}⊗V_λ^ℤ`) for "#simples of the weight space".
  Add "the cup uses every simple: proved for ω_1, computed for sl_4 ω_2 (whole block), observed in the other 8; assumed in
  the predictions". Mark sl_7 ω_2 as a model count. Add the explanation of 21's 49 (both orders of the two framing strands:
  `68 − 19`) to §7's table.
* **For E7.** Add to §12:
  * the `W̃` statements of 1611.06541 (intro; cor:dual-canonical; `A_P ≅ Ext^•(L_P,L_P)^op`), which concern the
    non-cyclotomic block but live on `V/G`;
  * KWWY 2203.12429, Cor. co:wKLR, and its characteristic-cycle conjecture;
  * BLPW 1010.2001, Prop. cores and `supp[Loc(L_α)] = [C_α]`, noting that for ω_1 the extended core = Λ (23 Prop. 3.1).

  A precise way to state Conjecture 2.1(i) in this language is: "the characteristic cycle of the simple integral GT module
  `L_T` (over the quantised slice `W̄^{ω+ω*}_0`) is the fundamental class of the component `T^*_{K_T}X` of Λ".
* **For E8.** Report P2 as "multisets agree on 11 cubes, of which k have cancellations". For J ≠ everything, add a
  type-by-type comparison through the envelope types: by P1 these are the same types.
* **For E9.** Cite 20 (H-mod)(b) for "`S_J` resolves `Δ_J`". Replace "direct sum" by "filtered, associated graded
  ⊕ min(S_J)[|J|]". Cite Kirwan / Braden for `Σ_p η_{K,p} = t^{−dim K}IP(K)` (a theorem by purity), keeping the
  computation as a check.

## Scripts and logs of the referee (`proofs/checks/`, all jobs ≤ 4 GB under `22_watch.py --mem-gb 4`)

| script | purpose | logs (`R23b_logs/`) |
|---|---|---|
| `R23b_eta.py` | η by point counting (repelling or attracting set), vs `23_hyp` | `eta_A4.log`, `eta_A4_attracting.log`, `eta_A5.log`, `eta_D4.log`, `eta_D4_maxJ4.log`, `eta_D5_maxJ4.log`, `eta_A6_maxJ4.log` |
| `R23b_envmin.py` | envelope and whole-brane minimal models by pairing ranks; P1, P1′, cup Ext vs own η | `envmin_A3_w2.log`, `envmin_A3_w2_seed7.log`, `envmin_A3_w2_neg.log`, `envmin_D4_w1.log` (killed at 4.18 GB) |
| `R23b_onered.py` | P2 on one-stack cubes (13_lib cube, own minimal model) | `onered_A3_213.log`, `onered_A3_2132.log`, `onered_D4_12342.log` |
| `R23b_count.py` | count formula (sage), 49 vs 34 | `count.log`, `count_small.log` |
