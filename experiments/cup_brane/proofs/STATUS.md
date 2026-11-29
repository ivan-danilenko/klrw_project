# Proof effort: state of play

Last updated 2026-11-29 (previous update 2026-11-27). `README_FOR_PROVERS.md` is the brief every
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
| 06 | `06_main_intertwiner.md` | intertwiner cube; comparison map `G` (second proof for colours ≤ 2); homology after localisation (§9); Conjecture H (§7); cyclic case (§8, computations) | refereed (`R06`: no fatal error, one repairable point D1), revised. Post-referee: Lemma 5.0 and Remark 5.3 (colex triangularity, the repair of D1); Remark 8.0(c). *Since refuted (by 11):* Conjecture H (§7.2), Conjecture H⁺ (§8.5), "`G` is unique" (§7.1, true only up to homotopy) |
| 07 | `07_conjecture_H.md` | Conjecture H: Thm. H1a (one colour), Thm. H1 (one colour repeated, others once, condition (NN)), Cor. 6.1; tools for every word; §9 compact form with forests | **not refereed.** Phase 2 (hanging forests) **paused** at the coordinator's request; Prop. 9.2 proved only modulo the diagram identity (D). Conjecture H itself is false (11), but the proved theorems are unaffected (no forest occurs there; 11 Cor. 5.2) |
| 08 | `08_cyclic_normal_form.md` | normal form of the differential for cyclic words: no dot-free normal form (fails at length 7 and at every minuscule threshold); the normal form `N_T^mon`, unique iff no pure pair-4-cycle (length ≤ 8); leading dotted part (Prop. 6.2); a term generator and its four missing families; `N_T^mon` as the quotient of the `H⁺`/`H⁺'` division at the first cyclic step; data beyond the first cyclic step (Conjecture 11.2) | **done, not refereed.** Proved: Props. 1.3, 1.4. Everything else computed; every stored differential re-checked by `08_verify.py`. Its resume notes list runs still in progress (length-9 batches, some pieces), and its length-9 counts disagree between §§0, 8, 9 (12/13, 13 of the first 15, 9/9) |
| 09 | `09_gluing_structure.md` | structure of the gluing maps: one step = a square of four moves of the moving strand; coefficient rule `λe_X = μe_Y`; edges = renormalised intertwiners (Conjecture R); no freedom in higher components; a colour occurring once (Thm. 7.1, Rule 11.1, Cor. 11.2); intertwiner square (Koszul complex, discriminant renormalisation) | **done (rounds 1–2; round 3 partial), not refereed.** Proved: Props. 2.2, 8.2, Thm. 7.1(a)–(d), Cor. 11.2. Found: "unique when the moving colour occurs once" is false (`sl_5 ω_2` step 4: 70/69). Superseded by 12: the two failures of its generator were a sign problem. Some counts disagree with its logs (Thm. 2.1: 48 vs 47 steps; Obs. 8.4: 34 of 38 vs 37 of 41) |
| 10 | `10_gluing_normal_form.md` | normal form N of the gluing maps when colours repeat (Def. 5.2: strand-monotone + inner free linker), unique at every step of `sl_4 ω_2`, `D_4 ω_1` (full gluing), `sl_5 ω_2` (step-local), `D_4 ω_3`; σ-symmetry; degree principle (Prop. 5.3); Rules 8.1–8.5; tree-formula envelopes without solver | **done (rounds 1–2), not refereed.** Proved: Prop. 5.3 (given a rank computation); dots unavoidable (exact linear algebra). Conjectures 9.1, 9.2. Step-local runs of `sl_6 ω_2`, `D_5 ω_1` were still in the background at the end of round 2 |
| 11 | `11_comparison_map.md` | comparison map `G` for every word; **Conjecture H false**; the transport formula (**Conjecture T**); first cyclic step: quotient `= N_T^mon`; after a cyclic step: the term-by-term transport is false, the transported configurations are pure pair configurations (Lemma 4.11) | **done (phases 1–2), not refereed.** Proved: Remark 1.1, Lemmas 4.5, 4.11, Props. 5.1, 5.3, Cor. 5.2, Prop. 4.6 (coefficients; diagrams modulo 07's (D)). Its script `11_transport_cyc.py` used a sign that 13 corrects (`δ`; 11's results on `12211221` are not affected, `δ = 1` there). Its resume notes list `transport_check_A2_len7_mult4.log` as running, while §§0, 4.5 quote it as complete (the log has 60 of 93 classes) |
| 12 | `12_gluing_formula.md` | generator for the adjacent gluing maps, tested by direct composition: unique moving colour (Rule 2.1 with closed signs, 56/56 steps); repeated moving colour (σ-symmetric generator, `= N` on 34 of 35 data components; Conjecture 6.2 under (H1), (H2): 64 of 68 steps); the whole `sl_4 ω_2` and `D_4 ω_1` branes close | **done, not refereed.** Proved: Lemma 1.1, Theorem 2.3 (= 09 Cor. 11.2 with explicit signs), the `H_0` criterion. Open: type II, two interlacings, nesting depth 3, `D_5 ω_5`, higher components |
| 13 | `13_recursion.md` | the recursion after a cyclic step as a formula (generator v6): all first-step and all 28 second-step cubes, 69/72 third-step cubes, 2/8 of length 10, 74/89 pieces beyond the thresholds, the whole `sl_8 ω_4` poset; three failing configuration types (several pair choices, a cycle through a block, a tadpole) | **done, not refereed.** Nothing new proved. Corrects the sign of 11's `11_transport_cyc.py` (`δ`, Def. 2.5′). One piece (`E6w1_16__7-8-11-13-14-15`) was still running at hand-over and is not counted |
| 14 | `14_gluing_division.md` | the gluing maps by division | **in progress** |
| 15 | `15_gluing_data.md` | gluing data beyond the range of the rule of 12 | **in progress** |

## What remains

1. **Referee passes.** (a) `07` (Theorems H1a, H1, Corollary 6.1, the tools of §§2–4, 9). (b) The
   post-referee additions of 01–06, collected in `../PROOFS.md` §2½. (c) The proved statements of
   08–13 (`../PROOFS.md` §2½), first those that carry the most: 12 Theorem 2.3 with 09 Theorem 7.1,
   Proposition 8.2, Corollary 11.2 and Proposition 2.2; 11 Lemmas 4.5, 4.11, Propositions 4.6, 5.1, 5.3;
   08 Propositions 1.3, 1.4; 10 Proposition 5.3. (d) A check of the computational counts that disagree
   inside the write-ups (08 length 9; 09 Thm. 2.1 and Obs. 8.4 against their logs; 10 Rule 8.1: 32 vs 31
   components; 11's length-7 transport log; 13: "33 second-step cubes" count the five words of 11 §4.8
   twice, and "cyclic elements occur in 9" of the 28 words lists 8).
2. **Cycle-free words (C1′).** A proof of Conjecture T. For multiplicities ≤ 3 (all open minuscule
   cases) it reduces, by 11 §5, to Conjecture H, i.e. to 07's stages H2/H3: the diagram identity (D),
   the forest identities, Identity N. Computations not yet made: the transport formula on the four `H⁺`
   failures of 08 that are not in 11's lists (`12232122`, `21112211`, `21121211`, `21212211`), and the
   rest of the `A_2` length-7 check (33 of 93 classes missing from the log).
3. **Cyclic words (C4′, the recursion of 13).** The three failing configuration types: several pair
   choices for one cycle (`112211221`, step 9; local solves too large or not solvable in the structured
   ansatz); a cycle through a block (one exact datum, `E6w1_15__7-11-12-14-15`; the `D_6` analogue
   `D6w6_14__4-7-10-12-13-14` not solved); tadpoles (`E_7` slot 20). Then the length-10 failures, the whole
   `D_6` poset and `E_7` beyond slot 18. A structural gauge condition replacing 08's G beyond the
   thresholds (pure pair-4-cycles). No statement about cyclic words beyond 08 Props. 1.3, 1.4 is proved.
4. **Gluing (C10).** Fronts 14 and 15 are in progress. Open (12 §7, 09, 10): type-II interlacings, two
   interlacings in one stack, nesting depth 3, the half-spin `D_5` (where (H1), (H2) are not
   sufficient), a generator for the higher components; 12 Conjecture 2.4 (dot operators), which would
   prove 12 Conjecture 6.1 beyond multiplicity-free blocks; a closed formula for the homotopy `k` of 09
   Conjecture R; the transport from the intertwiner model to the true brane; a linker convention
   independent of the chains (10); larger cases (`sl_6 ω_3`, `D_5` spinors, `sl_7 ω_2` need a hom-space
   builder restricted by the degree principle, 10 §12.8). Homology over the polynomial ring is open even
   for `ω_1`.
5. **Other open mathematics** (`../PROOFS.md` §4): Conjecture B.9 of `01` (C7); the type-D converse of
   the Deodhar comparison (C8); exactness of the cube over the base ring (`06` §9; C9); a case-free proof
   of the uniqueness of the minimal cyclic ideal (`03` §6).
6. **Housekeeping.** `README_FOR_PROVERS.md` predates the effort: its "New facts" are now in
   `../PROOFS.md`, and its standing fact (F1) is now proved (01 Theorem A.5). New provers should
   read `../PROOFS.md` §1–2 first. The status sections of 06 (Conjecture H, H⁺, uniqueness of `G`) and
   of 09 (generator failures, "not done: tests without dumps", which its §11 did) are out of date; the
   corrections are recorded in `../PROOFS.md` and in the rows above, not in those files.

## How to resume an interrupted agent

Each prover/referee was told to keep a "RESUME NOTES" / "REVISION NOTES" section at the top of
its file. A fresh agent (model: Opus) given `README_FOR_PROVERS.md`, the file in question and
its `checks/NN_*.py` scripts can continue from those notes.
