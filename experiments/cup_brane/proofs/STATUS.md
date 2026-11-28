# Proof effort: state of play

Last updated 2026-11-27. `README_FOR_PROVERS.md` is the brief every prover and referee was
given. The results are collected, with their exact hypotheses and status, in `../PROOFS.md`
(rewritten on this date from the fronts below); `../NOTES.md` and `../GLUING.md` carry
"Update" notes pointing here.

## Fronts

"Refereed" means: one independent referee pass by a separate agent inside the project. Nobody
outside the project has checked anything. "Post-referee additions" are statements whose written
proof was added after the report and has not been refereed.

| # | file | content | state |
|---|---|---|---|
| 01 | `01_foundations.md` | presentation with exact signs; basis theorem over `ℤ[r,t,u]` (Thm. A.5); torsion-freeness (Thm. E.1); intertwiners from the relations alone (§D); when the diagram of a tree term is independent of the reduced word (Thm. B.6); review of Tier 1 of `PROOFS.md` (§F) | refereed (`R01`: no fatal error, 3 repairable, 6 cosmetic), revised. Post-referee: Remark A.5′ (any number of red strands; not checked numerically) |
| 02 | `02_omega1_ibrane.md` | `ω_1` I-brane: `d² = 0` for all `n`, homogeneity, rank-one Hom and iterated cone, resolution over the Laurent ring | refereed (`R02`: no fatal error, 3 repairable), revised. Post-referee: Theorem 7.3′ (`q`-grading only) |
| 03 | `03_cyclic_combinatorics.md` | pattern theorem (T, B, N); types A and D; `E_6`, `E_7` exhaustive; Deodhar comparison | refereed (`R03`: nothing wrong; 1 repairable, cosmetic), revised. Post-referee: self-contained Lemmas 3.1(c),(d), 4.2(c),(d); addendum to Prop. 3.3 |
| 04 | `04_first_order.md` | first order for every word; forcedness and gauge freedom; the cyclic word `1221122` | refereed (`R04`: one fatal error in the Tier-2 part — Thm. 9.1(c), a script bug — corrected; the dot-free gauge-equivalent completion found by the referee), revised. Post-referee: uniqueness of `d_F` (Thm. 9.1(e), computational) |
| 05 | `05_main_sliding.md` | colours ≤ 2 (Thm. B); one colour three times (Thm. C); new colour (Thm. A); Sliding Lemma, cone decomposition, Reduction Lemma | refereed (`R05`: no fatal error, one repairable gap in Prop. 10.2), revised (new full proof of the "only products" step; uses of (F1) made precise; all runs repeated). Post-referee: that new proof |
| 06 | `06_main_intertwiner.md` | intertwiner cube; comparison map `G` (second proof for colours ≤ 2); homology after localisation (§9); Conjecture H (§7); cyclic case (§8, computations) | refereed (`R06`: no fatal error, one repairable point D1), revised. Post-referee: Lemma 5.0 and Remark 5.3 (colex triangularity, the repair of D1); Remark 8.0(c) |
| 07 | `07_conjecture_H.md` | Conjecture H: Thm. H1a (one colour), Thm. H1 (one colour repeated, others once, condition (NN)), Cor. 6.1; tools for every word; §9 compact form with forests | **not refereed.** Phase 2 (hanging forests) **paused** at the coordinator's request; Prop. 9.2 proved only modulo the diagram identity (D) |
| 08 | `08_cyclic_normal_form.md` | a normal form of the differential for cyclic words | **in progress** (resume notes and computations only; nothing to quote yet) |
| 09 | `09_gluing_structure.md` | structure of the gluing maps of the cup brane | **in progress** (resume notes only) |
| 10 | `10_gluing_normal_form.md` | normal forms of the gluing maps over the polynomial algebra when colours repeat (`sl_4 ω_2` first) | **in progress** (framework `checks/10_lib.py`, first computations) |

## What remains

1. **Referee passes.** (a) `07` (Theorems H1a, H1, Corollary 6.1, and the tools of §§2–4, 9).
   (b) The post-referee additions listed in the table, collected in `../PROOFS.md` §2½.
   (c) Later: `08`, `09`, `10` when written.
2. **07, stages of Conjecture H.** Identity N (one colour repeated, others once, without (NN);
   computed on 7 words); H2–H4 (hanging forests): prove the diagram identity (D) of Prop. 9.2,
   regroup (★) for words with forests, combine with the tree lemma of `06` §6.5. Paused.
3. **08.** Normal form for cyclic words; whether the dotted cyclic terms of other cyclic words
   (`1322312`, `2132213`, `2211221`, the 32 local pieces of `../NOTES.md` §6) are gauge
   artefacts as in `1221122`; a rule for the extra terms (`../PROOFS.md` C4′).
4. **Open mathematics** (`../PROOFS.md` §4): C1′ beyond the proved families — in particular the
   non-cyclic minuscule stacks with a colour three times (`Λ³ℂ^n`, `D_5` spinors, …), via
   Conjecture H or `05` §10.5; Conjecture B.9 of `01` (C7); the type-D converse of the Deodhar
   comparison (C8); exactness of the cube over the base ring (`06` §9; C9); the gluing maps for
   `ω_2`, `D_4` (C10; fronts `09`, `10` in progress); a case-free proof of the uniqueness of the
   minimal cyclic ideal (`03` §6).
5. **Housekeeping.** `README_FOR_PROVERS.md` predates the effort: its "New facts" are now in
   `../PROOFS.md`, and its standing fact (F1) is now proved (01 Theorem A.5). New provers should
   read `../PROOFS.md` §1–2 first.

## How to resume an interrupted agent

Each prover/referee was told to keep a "RESUME NOTES" / "REVISION NOTES" section at the top of
its file. A fresh agent (model: Opus) given `README_FOR_PROVERS.md`, the file in question and
its `checks/NN_*.py` scripts can continue from those notes.
