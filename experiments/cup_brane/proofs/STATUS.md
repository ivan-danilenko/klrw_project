# Proof effort: state of play

Last updated 2026-11-29 (previous update 2026-11-27; rows 08, 11 after the referee report `R08_11` and its
repair; rows 14, 15 after the referee report `R14_15` and its repair; row 16 after the referee report `R16` and its
repair; row 18 after the referee report `R18` and its revision; rows 17, 20, 21 in progress; row 19 done, not refereed). `README_FOR_PROVERS.md` is the brief every
prover and referee was given. The results are collected, with their exact hypotheses and status, in
`../PROOFS.md` (updated on this date from the write-ups 08–13: proved statements in its §2½, computations
in §3, conjectures in §4); `../NOTES.md` and `../GLUING.md` carry "Update" notes pointing here.

## Fronts

"Refereed" means: one independent referee pass by a separate agent inside the project. Nobody
outside the project has checked anything. "Post-referee additions" are statements whose written
proof was added after the report and has not been refereed. "Done" means that the agent handed its
file back; it says nothing about correctness.

| # | file | content | state |
|---|---|---|---|
| 01 | `01_foundations.md` | presentation with exact signs; basis theorem over `ℤ[r,t,u]` (Thm. A.5); torsion-freeness (Thm. E.1); intertwiners from the relations alone (§D); when the diagram of a tree term is independent of the reduced word (Thm. B.6); review of Tier 1 of `PROOFS.md` (§F) | refereed (`R01`: no fatal error, 3 repairable, 6 cosmetic), revised. Post-referee: Remark A.5′ (any number of red strands; not checked numerically) |
| 02 | `02_omega1_ibrane.md` | `ω_1` I-brane: `d² = 0` for all `n`, homogeneity, rank-one Hom and iterated cone, resolution over the Laurent ring | refereed (`R02`: no fatal error, 3 repairable), revised. Post-referee: Theorem 7.3′ (`q`-grading only) |
| 03 | `03_cyclic_combinatorics.md` | pattern theorem (T, B, N); types A and D; `E_6`, `E_7` exhaustive; Deodhar comparison | refereed (`R03`: nothing wrong; 1 repairable, cosmetic), revised. Post-referee: self-contained Lemmas 3.1(c),(d), 4.2(c),(d); addendum to Prop. 3.3 |
| 04 | `04_first_order.md` | first order for every word; forcedness and gauge freedom; the cyclic word `1221122` | refereed (`R04`: one fatal error in the Tier-2 part — Thm. 9.1(c), a script bug — corrected; the dot-free gauge-equivalent completion found by the referee), revised. Post-referee: uniqueness of `d_F` (Thm. 9.1(e), computational) |
| 05 | `05_main_sliding.md` | colours ≤ 2 (Thm. B); one colour three times (Thm. C); new colour (Thm. A); Sliding Lemma, cone decomposition, Reduction Lemma | refereed (`R05`: no fatal error, one repairable gap in Prop. 10.2), revised (new full proof of the "only products" step; uses of (F1) made precise; all runs repeated). Post-referee: that new proof |
| 06 | `06_main_intertwiner.md` | intertwiner cube; comparison map `G` (second proof for colours ≤ 2); homology after localisation (§9); Conjecture H (§7); cyclic case (§8, computations) | refereed (`R06`: no fatal error, one repairable point D1), revised. Post-referee: Lemma 5.0 and Remark 5.3 (colex triangularity, the repair of D1); Remark 8.0(c). *Since refuted (by 11):* Conjecture H (§7.2; but true when every colour occurs at most twice, 18 Cor. 3.0′, post-referee, not refereed), Conjecture H⁺ (§8.5), "`G` is unique" (§7.1, true only up to homotopy) |
| 07 | `07_conjecture_H.md` | Conjecture H: Thm. H1a (one colour), Thm. H1 (one colour repeated, others once, condition (NN)), Cor. 6.1; tools for every word; §9 compact form with forests | **not refereed.** Phase 2 (hanging forests) **paused** at the coordinator's request; Prop. 9.2 proved only modulo the diagram identity (D). Conjecture H itself is false (11), but the proved theorems are unaffected (no forest occurs there; 11 Cor. 5.2) |
| 08 | `08_cyclic_normal_form.md` | normal form of the differential for cyclic words: no dot-free normal form (fails at length 7 and at every minuscule threshold); the normal form `N_T^mon`, unique iff no pure pair-4-cycle (length ≤ 8); leading dotted part (Prop. 6.2); a term generator and its four missing families; `N_T^mon` as the quotient of the `H⁺`/`H⁺'` division at the first cyclic step; data beyond the first cyclic step (Conjecture 11.2) | **refereed (`R08_11`: no fatal error; Props. 1.3, 1.4 correct, with one gap in 1.4 — existence of the dot-free monomial — and "connected" missing in 1.3; stale length-9 counts), revised.** Proved: Props. 1.3, 1.4 (passed the referee pass; "connected" added; 1.4 now for link graphs connected with exactly one cycle). Post-referee: the existence paragraph of Prop. 1.4 (orient the cycle; checked by `F08_prop14.py`, 542 families, 80 with tails). Counts corrected from the log: `H⁺` at length 9 exact for 13 of 15 words, 9 of them with a kernel, 7 of which give the G-representative; exceptions `112212212`, `112221212`. Everything else computed; every stored differential re-checked by `08_verify.py`. The runs its resume notes list as in progress at hand-over were not resumed |
| 09 | `09_gluing_structure.md` | structure of the gluing maps: one step = a square of four moves of the moving strand; coefficient rule `λe_X = μe_Y`; edges = renormalised intertwiners (Conjecture R); no freedom in higher components; a colour occurring once (Thm. 7.1, Rule 11.1, Cor. 11.2); intertwiner square (Koszul complex, discriminant renormalisation) | **refereed (`R09_12`: no fatal error; sign error in Thm. 7.1(b) second half and (d); gaps in Prop. 2.2; Cor. 11.2's signs undefined and coverage understated; stale counts), revised.** Proved: Prop. 8.2 and Thm. 7.1(a), (b) first half, (c) (passed the referee pass); Prop. 2.2 (passed, gaps closed by Lemmas 2.3, 2.4); Cor. 11.2 (proof = 12 Thm. 2.3). Post-referee: Thm. 7.1(b) second half and (d) restated with the vertex sign `σ' = −(−1)^{|U_X|}` on the `ρ^Y` piece and re-proved (checked by `F09_thm71.py`, 34/34 steps); Lemmas 2.3, 2.4; the restatement of Cor. 11.2 with explicit vertex twists (= 12's `ext_sign`; coverage in `sl_5 ω_2`: four steps). Counts corrected (Thm. 2.1: 47/47; Obs. 8.4: 37/41; §8.3: 41/41). Found: "unique when the moving colour occurs once" is false (`sl_5 ω_2` step 4: 70/69). Superseded by 12: the two failures of its generator were a sign problem |
| 10 | `10_gluing_normal_form.md` | normal form N of the gluing maps when colours repeat (Def. 5.2: strand-monotone + inner free linker), unique at every step of `sl_4 ω_2`, `D_4 ω_1` (full gluing), `sl_5 ω_2` (step-local), `D_4 ω_3`; σ-symmetry; degree principle (Prop. 5.3); Rules 8.1–8.5; tree-formula envelopes without solver | **refereed (`R09_12`: Prop. 5.3 correct, "integer" → "scalar"; stale counts), revised.** Proved: Prop. 5.3 (given a rank computation; passed the referee pass); post-referee: the rank-free independence of the parameter degrees (by 09 Lemma 2.3). Dots unavoidable (exact linear algebra; not in the referee's list, which notes an unstated hypothesis, now stated). Corrected: Rule 8.1 34/34 components; Xout5 is *not* "equally good" (no representative at `D_4 ω_1`, `D_4 ω_3` steps 1, 7). Conjectures 9.1, 9.2. Step-local runs of `sl_6 ω_2`, `D_5 ω_1` were still in the background at the end of round 2 |
| 11 | `11_comparison_map.md` | comparison map `G` for every word; **Conjecture H false**; the transport formula (**Conjecture T**); first cyclic step: quotient `= N_T^mon`; after a cyclic step: the term-by-term transport is false, the transported configurations are pure pair configurations (Lemma 4.11) | **refereed (`R08_11`: no fatal error; gaps in Prop. 4.6 — identity of the two words `β_F` — and in §5 — "multiplicities ≤ 3: T = H" drawn from computations; a missing citation in Prop. 5.1; "unblocked" missing in Lemma 4.11; the sign `δ`, numbering, `N_T` vs `N_T^mon`, an incomplete log), revised.** Passed the referee pass: Remark 1.1, Lemmas 4.5′ (= the old Lemma 4.5), 4.11, Props. 4.6 (coefficients; diagrams modulo 07's (D)), 5.1 (relative to 07 §§2, 9), 5.3, Cor. 5.2. Post-referee: Lemma 4.5″ (the bubble sort of Def. 4.5 is the basis braid; closes the gap in 4.6), Lemma 5.4 (= the referee's Lemma R.1) and Cor. 5.5 (multiplicities ≤ 3: transport row = H row, modulo (D)). The referee's own implementation of Def. 4.5 confirms Conjecture T on 21 new cycle-free and 35 new cyclic first-step cases and completes the multiplicity-4 log (91 of 91 cycle-free classes). `T` is now defined with 13's sign `δ`; the plain sign of `11_transport_cyc.py` is recorded in its docstring (harmless there, free coefficients) |
| 12 | `12_gluing_formula.md` | generator for the adjacent gluing maps, tested by direct composition: unique moving colour (Rule 2.1 with closed signs, 56/56 steps); repeated moving colour (σ-symmetric generator, `= N` on 34 of 35 data components; Conjecture 6.2 under (H1), (H2): 64 of 68 steps); the whole `sl_4 ω_2` and `D_4 ω_1` branes close | **refereed (`R09_12`: Thm. 2.3 correct with one wrong citation in step (a); Lemma 1.1, `H_0` criterion correct, cosmetic gaps), revised.** Proved (passed the referee pass; repairs of wording/citation only, not refereed): Lemma 1.1 (hypothesis `d² = 0` stated), Theorem 2.3 (= 09 Cor. 11.2 with explicit signs; step (a) now via 09 Prop. 8.2, written out), the `H_0` criterion (for the component `G(∅→∅)`, over the polynomial algebra; at every step examined a pure degree statement). Referee's independent tests: Rule 2.1 at the Thm.-2.3 steps of `D_6 ω_1`, `D_7 ω_1`, `sl_8 ω_1`, `sl_7 ω_2`, `sl_8 ω_2`, and at 28/28 unique-colour steps with repeated colours in a block (`D_6 ω_6`, `sl_7 ω_3`; evidence for Conj. 6.1). Open: type II, two interlacings, nesting depth 3, `D_5 ω_5`, higher components |
| 13 | `13_recursion.md` | the recursion after a cyclic step as a formula (generator v6): all first-step and all 28 second-step cubes, 69/72 third-step cubes, 2/8 of length 10, 74/89 pieces beyond the thresholds, the whole `sl_8 ω_4` poset; three failing configuration types (several pair choices, a cycle through a block, a tadpole) | **done, not refereed.** Nothing new proved. Corrects the sign of 11's `11_transport_cyc.py` (`δ`, Def. 2.5′). One piece (`E6w1_16__7-8-11-13-14-15`) was still running at hand-over and is not counted |
| 14 | `14_gluing_division.md` | the gluing maps by division: an adjacent gluing component in square form = an X- and a Y-datum (two one-stack problems) through `Kos(x_p)` (Prop. 1.1); rightward edges by exact division (one twin, free linker); closed formula for the normalisations `λ, μ`; the (iii) component is a dot lemma, not a division | **refereed (`R14_15`: no fatal error; sign error in the Koszul reformulation of Prop. 1.1; missing hypotheses in Props. 1.1 (`p` outermost, `α, β ≠ 0`) and 3.1 (`d'² = 0`); Cor. 1.2 overstated; §4.2's conclusion overstated), revised.** Passed the referee pass (with the repairs of hypotheses/wording): Prop. 1.1 main statement, Cor. 1.2 as the reduction (existence of the dot homotopy = 12 Thm. 2.3 for multiplicity-free blocks, computed otherwise), Prop. 2.1 (given (★)), Prop. 3.1, Lemmas 4.1 (sign `(−1)^{N_j}` corrected), 5.1, the ideal statement of §4.2 (only Koszul-form homotopies excluded). Post-referee: Lemma 1.0′ (`ι = (−1)^{|U∩J|}`) and the corrected Koszul clause (`χ_1` chain, `χ_2` anti-chain), checked at 8 components by `F14_prop11.py` (5 new) and at 12 by the referee. Computed: edges by division 68/70, `λ, μ` 110/114, "`c_0` not null-homotopic" at two words only (`124321`, and `324123` by the referee); no full generator (the (iii) component is not obtained by division) |
| 15 | `15_gluing_data.md` | gluing data beyond the range of 12's rule: a hom-space solver for gluing maps in the normal form N of 10; N at first order at 109 distinct components; rules A (attached swaps) and M3 for 12's generator; whole branes at all orders | **refereed (`R14_15`: data re-verify; two logical gaps — mod-p inconsistency / kernels used as statements over ℚ, and "unique in the sense of 10" without the `H_0` argument; Rule A's degree filter unstated; non-root claim overstated beyond order 2; §5.3 misreported; no logs for `D_5 ω_5` step 0), revised.** Proved: nothing of substance; post-referee Lemma 1.2′ (kernel 0 + not null-homotopic ⇒ unique in 10's sense). Exact over ℚ after the revision: no N at `D_5 ω_5` step 0 (12's chains, degree of `λ` and 5 enlargements, ≤ 8 dots, 5 linker conventions, a class with `(i)(∅) ≠ 0`; rerun with logs, certificates, plus the referee's), every higher component of `sl_5 ω_2` in all conventions and `sl_6 ω_2` `S_2→S_0` (N not unique, not always existing), the `H_0` test at all 123 first-order records. Rule A (with the degree filter) and M3: computed rules; the referee's implementation passes 6 new components (`sl_8 ω_2`, `sl_7 ω_3`). Root support fails in N at order 2 (`sl_5 ω_2`, `sl_6 ω_2`); at higher order not meaningful. Counts corrected (123 records / 109 distinct, not 131); stale loader log replaced |
| 16 | `16_one_stack.md` | the one-stack ingredients of a gluing map: the splitting of the homotopy into a division part (Div) and a dot lemma; the true components of 15's data split this way (83 components); the dot-lemma criterion (Prop. 1.4, computed); Rule D (explicit division homotopy, one twin) and Rule X′ = its σ-mirror; the recursive dot lemma with a 2-cell; the solver-free generator, `D² = 0` at 64 whole steps of six cases | **refereed (`R16`: no fatal error; Lemma 3.3 conditional — its hypothesis `[h,g] = 0` holds iff `γ_n = 0` — and used beyond it, the computed recursion resting on an unproved identity; Rule D not implementable from the text (sign of `e`, scope of (A2)); generator scope incomplete; interpretations of §§4–5 overstated; counts and labels), revised.** Passed the referee pass: the splitting of §1, the recursion through slots without twin, Lemma 3.3(a) (the identity), §3.2′(c). Post-referee: Lemma 3.3(b)–(d) (from 18 §4 and R16 §E: `[h,g] = 0 ⟺ γ_n = 0`; the 2-cell works iff (Θ) `F H^Y_div + H^X_div F = e·h`, computed on 50 words, not proved), the centrality argument in §3.0. Rule D's text repaired; reimplemented from the revised text by a fresh reader (`F16_ruled.py`): equal to the code at every source of the 25 test words and the referee's 13 new words. Referee's independent tests entered (13 new Rule D words, 143/143 dot-lemma tests, σ on 38 words with a closed form of `ε`, port reruns, default-chain words). Scope: prefix slots with two earlier twins excluded (`D_5 ω_5` steps 0, 19; `sl_7 ω_3` steps 1, 3, 53, 57) |
| 17 | `17_many_twins.md` | the one-stack ingredients when the moving element has two or more twins, or no free linker | **in progress** |
| 18 | `18_gluing_mult2.md` | the adjacent gluing maps when every colour occurs at most twice in each stack: edges by exact division (proved), assembly and `G(∅→∅) ≠ 0` (proved), the recursion of the dot lemma through a twin slot as a transfer through `Γ` (Theorem 4.4, proved given (★); replaces 16 Lemma 3.3), everything reduced to the local statement (Div*) at the twin slots (open beyond F1; computed) | **refereed (`R18`: no fatal error; (★) claimed for (M2) but proved only for a multiplicity-free prefix (R1); Lemma 4.2 uses the shape of `h` (R2); `Q̃ = Q + e·h` false without the pairing identity at the twin slot, counterexample `21342` (R3); coverage understated — class C needs no (Div*) (R4); nine cosmetic points, among them a sign in Lemma 5.1 and the X-side sign in Thm. 18.2(c)), revised.** Passed the referee pass: Lemmas 2.1–2.6, Thm. 2.8, Props. 3.3, 3.4, 4.1, 4.5, 5.2, 6.1, Lemma 5.1 (even clause corrected), Thm. 18.2 (a)–(c); given (★) and the exchange shape (E): Prop. 3.1, Cor. 3.2, Prop. 3.6, Lemma 4.2(a), (b) with `Q̃ = Q + (δQ)·h`, Prop. 4.3, Thm. 4.4, Cor. 4.6; Prop. 3.0(a) ((★) in F1, the referee's argument). Post-referee (not refereed): Prop. 3.0(b), Cor. 3.0′ (the factorisation `G(w) = diag(G′⊗1,1⊗G′)·Γ_H`, hence (★) for 06 Conjecture H's `h` and Conjecture H for multiplicity ≤ 2; 43 words, `F18_factor.py`), Lemma 4.2(c), Cor. 4.6′ (class C without (Div*)), Remark 6.2 (`(a p)`-terms of `G(∅→∅)` vanish), the corrected coverage table: proved 4, 6, 6, 6, 4, 4, 4 steps in the seven cases (was 4 each), 6, 10, 12, 12, 6, 6, 6 given (Div)_X / (Div)_Y in F1. All numbers re-verified (`F18_*.py`). No disagreement with the referee |
| 19 | `19_div_star_F1.md` | (Div*) in the family F1 (one twin pair in all, at the top slot) under the local hypothesis (H) (true for every F1 stack word of a minuscule poset): the edge in closed form, 16's Rule D and Rule X correct, `F H^Y + H^X F = e·h`, by the bracket calculus and 98 local polynomial identities (Thm. 19.1); one-stack data of F1 words (Thm. 19.2); the gluing maps at every step with both stack words in classes A/B/C (Thm. 19.3, modulo 18 Prop. 4.1, Thm. 4.4, Prop. 4.5, Cor. 4.6, Prop. 5.2, Prop. 6.1 — refereed in R18 — and 14 Prop. 1.1): e.g. 6/6, 10/12, 12/20, 12/30, 12/42 steps of `sl_4…sl_8 ω_2`, 6 of each of `D_4 ω_1, ω_3`, `D_5…D_7 ω_1` | **done, not refereed.** Revision notes added after R18 (citations of 18 updated; the hypotheses added to 18 checked in F1; coverage table aligned with 18's corrected one; mathematics unchanged). Checks: 33 words assembled in the KLRW algebra, 49 in a proof model, 98 identities symbolically |
| 20 | `20_module_level.md` | test of a module-level description of the cup brane | **in progress** |
| 21 | `21_koszul_route.md` | exploration of a direct Koszul-type resolution | **in progress** |

## What remains

1. **Referee passes.** (a) `07` (Theorems H1a, H1, Corollary 6.1, the tools of §§2–4, 9) — 11 Props. 4.6,
   5.1, Cor. 5.2, 5.5 are relative to it. (b) The post-referee additions of 01–06, collected in
   `../PROOFS.md` §2½. (c) The post-referee additions of 08–12 (`../PROOFS.md` §2½). The proved statements of
   09, 10, 12 were refereed in `R09_12_referee.md`, those of 08 and 11 in `R08_11_referee.md`; what remains
   are: 09 Theorem 7.1(b) second half and (d) as corrected, 09 Lemmas 2.3, 2.4, the restatement of 09
   Corollary 11.2, the written-out step (a) of 12 Theorem 2.3; the existence paragraph of 08 Proposition 1.4;
   11 Lemma 4.5″ (bubble sort = basis braid), Lemma 5.4 (the referee's Lemma R.1, written into 11) and
   Corollary 5.5; 14 Lemma 1.0′ (`ι = (−1)^{|U∩J|}`) and the corrected Koszul clause of 14 Prop. 1.1 (the
   proved statements of 14 and 15 were refereed in `R14_15_referee.md`); 15 Lemma 1.2′; 16 Lemma 3.3(b)–(d) and the
   centrality argument of 16 §3.0 (the rest of 16 was refereed in `R16_referee.md`). 13 proves nothing new of
   substance. (c′) The post-referee parts of 18 (Prop. 3.0(b), Cor. 3.0′ — the factorisation and Conjecture H for multiplicity
   ≤ 2; Lemma 4.2(c); Cor. 4.6′; Remark 6.2; the rest of 18 was refereed in `R18_referee.md`); **19 (whole file)**; 17, 20, 21
   once finished. (d) Computational counts that disagree inside the
   write-ups: 08 length 9 and 11's length-7 transport log are resolved by R08_11 (counts corrected in 08; the
   log completed by the referee, 91 of 91); 09 Thm. 2.1 / Obs. 8.4 and 10 Rule 8.1 by R09_12; open: 13 ("33
   second-step cubes" count the five words of 11 §4.8 twice, and "cyclic elements occur in 9" of the 28
   words lists 8).
2. **Cycle-free words (C1′).** A proof of Conjecture T. For multiplicities ≤ 3 (all open minuscule
   cases) it is Conjecture H modulo 07's diagram identity (D), by 11 Cor. 5.5 (post-referee), i.e. it reduces
   to 07's stages H2/H3: the diagram identity (D), the forest identities, Identity N. (The two computations
   listed here before — the transport formula on the four `H⁺` failures of 08 that were in no list, and the
   rest of the `A_2` length-7 check — were made by the referee, R08_11 §D: exact, quotient `= N_T^mon`, resp.
   91 of 91 cycle-free classes.)
3. **Cyclic words (C4′, the recursion of 13).** The three failing configuration types: several pair
   choices for one cycle (`112211221`, step 9; local solves too large or not solvable in the structured
   ansatz); a cycle through a block (one exact datum, `E6w1_15__7-11-12-14-15`; the `D_6` analogue
   `D6w6_14__4-7-10-12-13-14` not solved); tadpoles (`E_7` slot 20). Then the length-10 failures, the whole
   `D_6` poset and `E_7` beyond slot 18. A structural gauge condition replacing 08's G beyond the
   thresholds (pure pair-4-cycles). No statement about cyclic words beyond 08 Props. 1.3, 1.4 is proved.
4. **Gluing (C10).** Fronts 14 and 15 are finished, refereed (`R14_15`) and revised; front 16 (the one-stack
   ingredients) is finished, refereed (`R16`) and revised; front 18 (gluing for multiplicity ≤ 2) is refereed (`R18`) and
   revised; front 19 ((Div*) in F1) is finished, not refereed; fronts 17 (two twins, no free linker), 20 (module-level
   description) and 21 (Koszul route) are in progress.
   *Proved now (multiplicity ≤ 2; `../PROOFS.md` §2½, C10):* the gluing map of 18 Prop. 5.2 is anti-chain with `G(∅→∅) ≠ 0` at
   every step whose two stack words are in classes A, B (= F1) or C — by 18 alone (refereed, plus the post-referee Cor. 4.6′) when
   both are in {A, C} (4, 6, 6, 6, 4, 4, 4 steps of `sl_4…sl_7 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`), by 19 Theorem 19.3 (not
   refereed) when a class-B word occurs (6, 10, 12, 12, 6, 6, 6 steps in all; 19 §7 for 10 further cases).
   *Open from 16, 18, 19 (the main open statements of the gluing front):*
   * **(Div\*) beyond F1** (18 §§3.6, 7): at a twin slot whose prefix contains a twin pair (classes B2, X; smallest cases
     `213243`, `342312`, `124321`), a null-homotopy of `Q̃ = Q + (δQ)·h` with edge block `R` — needed at a prefix twin slot only
     when `γ_b ≠ 0`, at the top slot only one side ((Div)_X or (Div)_Y). Computed (16's Rule D, Rule X′) on every word tried; not
     proved. Further needed there: the transfer for linked prefix twin pairs, the divisibility of `ω` at upper twin slots when a
     prefix has two or more twin pairs;
   * **non-triviality of the class**: the emptiness of the `H_0` span in the degree of `G` (computed at every step examined, not
     proved; only `G(∅→∅) ≠ 0` is proved);
   * a proof of 16's Rule D with completion terms (it would give (Div) beyond F1), of the σ-self-duality of the division edge,
     of the dot-lemma criterion (16 Prop. 1.4; "if" proved for multiplicity-free prefixes, 18 Prop. 4.1, and for class C,
     18 Cor. 4.6′);
   * whole-step runs of the generator at `D_5 ω_5` step 3 and `sl_7 ω_2` step 0 (memory);
   * referee passes for 19, for the post-referee parts of 18 (Prop. 3.0(b), Cor. 3.0′, Cor. 4.6′, Remark 6.2) and of 16
     (Lemma 3.3(b)–(d)), and for 17, 20, 21 once they are finished.
   *Open from 14, 15 (and 17, in progress):*
   * the rightward edge with two twins, or with one twin and no free linker (`sl_6 ω_3` steps 0, 29, `D_5 ω_5` steps 0, 1, 18,
     19, eight steps of `sl_7 ω_3`; front 17), and whether `G_AC ≠ 0` is forced there;
   * a formula for the (iii) component (the dot lemma for `c_0`; 14 Conj. 6.4(c)) beyond the range of 16's recursion;
   * the Koszul twists that identify the X-/Y-data with one-stack data literally (14 §1);
   * the Koszul property of the intertwiner cube (needed to turn 14 §4.2 into "strictly more null-homotopic
     elements");
   * a rule for type II at the own pair, for multiplicity 3 (non-consecutive exchanges, 3-cycles) and for the
     second-order exchange terms (15 §4.3);
   * a replacement for N where it fails: `D_5 ω_5` step 0, other chains there, and whether the gluing class there has
     a representative with `(i)(∅) ≠ 0` (no global solution computed); the higher components of `sl_5 ω_2`,
     `sl_6 ω_2`;
   * root support "in a suitable gauge" (false in N at order 2);
   * the mod-p-only `conventions_tried` of `sl_6 ω_2`.

   *Still open from before* (12 §7, 09, 10):
   * nesting depth 3 and the half-spin `D_5` beyond rule A's range; a generator for the higher components;
   * 12 Conjecture 2.4 (dot operators), which would prove 12 Conjecture 6.1 beyond multiplicity-free blocks;
   * the transport from the intertwiner model to the true brane;
   * a linker convention independent of the chains (10).

   Homology over the polynomial ring is open even for `ω_1`.
5. **Other open mathematics** (`../PROOFS.md` §4): Conjecture B.9 of `01` (C7); the type-D converse of
   the Deodhar comparison (C8); exactness of the cube over the base ring (`06` §9; C9); a case-free proof
   of the uniqueness of the minimal cyclic ideal (`03` §6).
6. **Housekeeping.** `README_FOR_PROVERS.md` predates the effort: its "New facts" are now in
   `../PROOFS.md`, and its standing fact (F1) is now proved (01 Theorem A.5). New provers should
   read `../PROOFS.md` §1–2 first. The status sections of 06 (Conjecture H, H⁺, uniqueness of `G`) are out of date; the
   corrections are recorded in `../PROOFS.md` and in the rows above, not in that file. (09's status
   section — generator failures, "not done: tests without dumps" — was corrected in the R09_12 revision.)

## How to resume an interrupted agent

Each prover/referee was told to keep a "RESUME NOTES" / "REVISION NOTES" section at the top of
its file. A fresh agent (model: Opus) given `README_FOR_PROVERS.md`, the file in question and
its `checks/NN_*.py` scripts can continue from those notes.
