# R23d — Referee report on round 4 of `23_minres_combinatorics.md` (REVISION NOTES after R23c, §§16–17, "[after R23c]" passages)

## RESUME NOTES (referee; saved after every step)

* 2026-11-30 00:06, start. Read README_FOR_PROVERS, 23 (§0, revision blocks, round-4 resume notes, §§16–17), R23c (verdict,
  errors, repair list). **Reviewed version: commit `900663d` (round 4; 1480 lines; working copy identical to HEAD
  `e2a93f7` at 00:06).** A round-5 agent appends §18 ff. while I work; not reviewed. Own scripts `checks/R23d_*.py`, logs
  `checks/R23d_logs/`.
* 00:14 laurentcheck rerun on the CURRENT data file (md5 `0f031db3…`; the stored check logs of 22:41 predate the file,
  which was rewritten at 22:43 and 23:52): reproduced (`R23d_logs/laurentcheck_rerun.log`).
* 00:17 `R23d_closed.py` (own parser, klrw arithmetic over the polynomial ring + one clearing monomial): g² = g, d² = 0
  over the Laurent ring, primitivity ((gAg)_{<0} = 0, (gAg)_0 = ℚ), pairwise non-isomorphism (only 42 ordered pairs admit a
  degree k at all; all 48 products 0), multiplicities = 21's minres, **d² = 0 alone fixes [λ]** (1118 binomial equations,
  rank 146, elementary divisors 1). Log `R23d_logs/closed.log`.
* 00:19–00:21 `R23d_exact.py` (own presentation) at random rational parameters (seed 1): exact at all 180 states, H_0 at
  the two cup states; negative control fails at 180/180; parameters 1 also reproduced. Logs `R23d_logs/exact_*.log`.
* 00:22 `R23d_rules.py` (log `rules.log`): idempotent coefficients, κ rule 21/21, squares (ε = +1 on 100, hol = −σε on 100,
  σ = −1 on 8 — but 16 squares join two Serre curve types, so "σ = −1 exactly at the Serre-type squares" is false), Laurent
  monomials as stated; **6 of 34 representatives are not from h = codim** (C3_24, D24, C2_13, C4_13, D13, C1_24).
  `R23d_repstates.py` (log `repstates.log`): the black-strand rule holds for 94/100 summands of 21's minres; 5 divisor types
  also occur at states with 1 black strand between the reds — the rule depends on the chosen representative.
* 00:23–00:31 KLRW dump D_4 ω_1 with **seed 5, safe prime 8387879** (`23_koszulrep.py`, data/log in `R23d_logs/`), then
  `23_ihmod.py D 4` on it (`R23d_logs/ihmod_D4_w1_s5_p8387879.log`): Hom¹_Z 948/1426 as before, isomorphic up to rescaling
  (rank 824 mod 2 and mod q, kernel 124), controls as before.
* 00:31–00:40 `R23d_singular.py A 5` (own small resolution `{(ℓ ⊂ E, V ⊃ ℓ)}` for the 10 non-small K of sl_5 ω_2, own GKM and
  Hom code): all 10 graded ranks = IP, **all 10 isomorphic to 23's unit summands**; Hom part running (log
  `singular_A4_w2.log`). Next: `R23d_singular.py D 4` (BM sheaf for the cones over Q⁴), `R23d_relcheck.py` A 4 / D 4.
* 00:39 found: the first round-4 run of `23_closedA3.py` started 22:39:43 and printed "elementary divisors {1: 146}; rational
  solution; λ ∈ {±1}" at 22:39:52 — before the "22:40" of §16.0 (crash later in that run at the Laurent step).
* 00:43 sl_5 Hom part done: 464 ordered inclusion pairs (odd codim difference) involving a singular K — own solver with my
  modules: dim 1 on the 164 KLRW arrows, 0 on the other 300; equal to `23_ihmod.hom` on 23's modules on all 464.
* 00:46 `R23d_relcheck.py A 4 --ext2 --ext2-all` (log `relcheck_A3_w2.log`): on all 414 pairs R^⊥ = annihilator of the cover
  column (KLRW-internal) and kerGeo = kerRep (geometric-internal) ⇒ the relation test is a consequence of the module
  isomorphism; in the Hom_Z model Ext² = B^!_2 on all 414 pairs, Ext² = 0 on the 166 same-parity pairs without paths,
  Hom^{h=0} = ℚ id / 0 and Hom^{h=−2} = 0 everywhere.
* 00:49 `R23d_relcheck.py D 4` (log `relcheck_D4_w1.log`): the same on all 3214 pairs (R^⊥ = annK, kerGeo = kerRep).
  Next: `R23d_singular.py D 4`.
* 00:50–00:59 `R23d_singular.py D 4` (log `singular_D4_w1.log`): BM sheaf for the 8 cones over Q⁴ (vertex stalk generated in
  degrees 0, 2; graded rank [1,1,2,2,1,1]); **8/8 isomorphic to 23's unit summands**, negative controls 4/4; own Hom solver:
  556/556 pairs agree with 23 and with the KLRW arrows. Report body (verdict, table, errors, gaps, repairs) written.
* 00:59–01:15 sl_5 ω_2 KLRW dump seed 5, p = 8387879, and `23_ihmod.py A 5` on it: identical conclusions (`R23d_logs/*A4_w2_s5_p8387879*`).
* 01:16 **Report complete. No job of mine is running.** I edited no file outside `R23d_*` (my scripts, logs, data in `checks/R23d_logs/`, this report).

## Verdict in brief

No fatal error. Every number of §§16–17 that I recomputed is correct as computed; the main claims were reproduced, most of
them with code of my own. The problems are of interpretation and status:

* **§16.1 (sl_4 ω_2 over `A`)**: the stored complex is a minimal projective resolution of `L` — idempotents primitive and
  pairwise non-isomorphic, `d² = 0` over `ℚ[params^{±1}]`, exact at all 180 states (= all idempotents of the weight space),
  also at random non-unit rational parameters — all checked with my own code. But it is not a "closed form". It is the
  Koszul complex of 21 Lemma 4.4(b), written in the geometric basis. Its data come partly from tables: the 34 idempotents
  are copied from 21's elimination, and 146 independent sign bits were solved for (no rule). Given the module isomorphism
  of round 3 / R23c and the linearity of the minimal resolution, `d² = 0` and exactness are consequences; they check the
  data, they are not new evidence. In its favour, which the text does not say: **`d² = 0` alone fixes the class `[λ]`**
  (1118 binomial equations, rank 146 = 180 − 34, elementary divisors 1). So the scalars are forced, not fitted to the
  Koszul module.
* **§§16.2, 16.4 (singular K)**: correct as computed (mod p). D_4 ω_1 **and sl_5 ω_2** reproduced with a second seed and a
  second safe prime (all counts, ranks, relations and controls identical).
  For sl_5 ω_2 the 10 non-small `K` were recomputed from a *different, small* resolution with my own GKM code. They are
  isomorphic, as `Z`-modules, to 23's "unit summands". For D_4 ω_1 the 8 cones over `Q⁴` were recomputed **without any
  resolution**, from the Braden–MacPherson canonical sheaf. They are isomorphic to 23's unit summands as well; negative
  controls 4/4. The identification "unit summand ≅ `IH_T(K)`" is correct (decomposition theorem + graded Krull–Schmidt + the
  rank check), but the write-up does not give the argument.
  "`Hom¹_Z` = `Ext¹`" is an assumption. It is stated in §16.2 and §17 but not in §0. "`[λ]` unique" is shown in `GF(p)^*` only.
* **§§16.3, 16.5 (relations)**: correct as computed. But the test is **not independent of claim 2**. On every pair of sl_4 ω_2
  (414) and D_4 ω_1 (3214), two things hold:
  * `R^⊥` = the annihilator of the cover column (a KLRW-internal faithfulness);
  * the equivariant and the non-equivariant geometric composites have the same relations.

  Together these make "R^⊥ = geometric relations" a consequence of the module isomorphism. "`B^! ≅ Ext^{≤2}` as algebras"
  also needs that `Ext²` is spanned by Yoneda products. 23 did not check this; I checked it in the `Hom_Z` model for
  sl_4 ω_2 (all pairs).
* **Squares and representative states (§16.1 "Rules")**: the counts are right. But "σ = −1 *exactly* at the Serre-type
  squares" is false: 16 squares join two Serre curve types, and σ = −1 on 8 of them. Six of the 34 representatives are not
  "the summand in degree `h = codim K_T`". The black-strand rule holds for the chosen representatives, not for every state
  carrying the type (6 of 100 summands of 21's minres violate it).
* **Status discipline**: the R23c repairs R1–R8 were applied. New problems:
  * the §16.0 "predictions recorded 22:40 before any round-4 computation" are contradicted by the log: the first run started
    at 22:39:43 and had printed "elementary divisors 1, λ = ±1" by 22:39:52;
  * the cited check logs predate the stored data file;
  * the "closed form" wording (E1 below);
  * "over any field with non-zero parameters" should read: characteristic 0.

## Verdict table

| # | claim (place) | verdict | how checked |
|---|---|---|---|
| 1a | `g_T` idempotent, primitive, pairwise non-isomorphic (§16.1 step 2, checks) | **correct** — `g² = g` over the Laurent ring; `(g_TAg_T)_0 = ℚ g_T` **and** `(g_TAg_T)_{<0} = 0` (so `g_TAg_T` is local, non-negatively graded); non-isomorphic: for 1080 of the 1122 ordered pairs no shift `k` is possible at all (minimal braid degrees), for the other 42 all 48 products `(g_TAg_{T'})_k (g_{T'}Ag_T)_{−k}` vanish | `R23d_closed.py` (own) |
| 1b | `d² = 0` over `ℚ[params^{±1}]` | **correct**, checked **symbolically**: the parameters are polynomial variables of klrw's base ring, and each identity is multiplied by one clearing monomial. It is not a specialisation | `R23d_closed.py` (own); `23_laurentcheck.py` rerun on the current file |
| 1c | exact, `H_0 = L`, "all 180 states" | **correct**. 180 = all arrangements of `W2 W2 1 2 2 3`, i.e. every idempotent of the weight space. Exact at parameters 1 over ℚ (23), **and at random non-unit rational parameters** (mine; negative control fires at 180/180). The transfer to generic parameters and to the Laurent ring (gradewise) is 20 Lemma 1.1 (proved, (H2) checked). It holds in **characteristic 0**, not "over any field" | `R23d_exact.py` (own presentation, Singular) |
| 1d | assembled from `φ` and one scalar per arrow | **yes** (one `λ` per arrow, the same in all degrees). 180 unknowns, gauge 34. The `λ` were solved from the KLRW Koszul module (420 equations, rank 146). **`d² = 0` alone determines `[λ]`**: 1144 scalar equations, 1118 of them binomial, of rank 146, elementary divisors 1. Not an entrywise fit. But the 146 sign bits have no rule, the idempotents are copied from 21, and `d² = 0` and exactness follow from 21 Lemma 4.4(b) + the module isomorphism. **"Closed form" is not justified** (E1) | `R23d_closed.py` §6 |
| 1e | relation to 21's `minres_A3_w2.json` | **consistent**: the multiplicities `(type, h)` are equal (86 classes, 100 summands). Isomorphism by uniqueness of minimal graded resolutions (A is locally finite and bounded below in each `e_sAe_t`); no explicit chain map, as the text says | `R23d_closed.py` §5 |
| 2a | D_4 ω_1, sl_5 ω_2: `Hom¹_Z` = 1 on the 948 / 1126 arrows, 0 on the 1426 / 1658 other inclusion pairs; `B^!e_L ≅ ⊕IH` up to arrow scalars | **correct as computed (mod p, one seed in 23)**. Both cases reproduced with **seed 5, p = 8387879** (D_4: identical counts, rank 824 mod 2 and mod q, kernel 124, relations 3214/3214, controls; sl_5: rank 983, kernel 143, relations 3959/3959, controls). Own Hom solver (my modules) on all inclusion pairs with odd codim difference involving a singular K: sl_5 464/464, D_4 556/556 agree with `23_ihmod.hom` and with the KLRW arrows (1 on arrows, 0 otherwise) | `23_koszulrep.py --seed 5`, `23_ihmod.py` rerun; `R23d_singular.py` |
| 2b | "`IH_T(K)` := unit summand of `H_T(Ỹ)`" | **correct up to isomorphism, independent of the resolution and of the choices**; the argument is missing in the text (E10). **Independently confirmed**: sl_5, by a different, small resolution (10/10 isomorphic); D_4, by the BM canonical sheaf, no resolution (8/8 isomorphic; vertex stalk generated in degrees 0, 2; negative controls 4/4) | `R23d_singular.py` (own GKM, BM, Hom code) |
| 2c | `Hom¹_Z` models `Ext¹` | **assumption** (full faithfulness of `H_T` on these IC sheaves; not standard for T-stable non-Schubert `K`). Stated in §16.2 / §17, **not in §0** (E6). Consistent with it, in the model, for sl_4 ω_2 on all pairs: `Hom^{h=0}_Z = ℚ·id` / 0, `Hom^{h=−2}_Z = 0` | `R23d_relcheck.py --ext2-all` |
| 2d | "nothing fitted", definition before comparison | **confirmed as far as logs allow.** None of the stopped D_4 runs completed an isomorphism test (`stopped4` was stopped inside the ℤ-kernel of the comparison, after printing the same Hom¹ counts). The module stage printed identical output in all of them. The code was last edited (23:42) before the final runs. With `dim Hom¹ = 1` there is no choice of generator. The random choices in `ih_summand` do not change the isomorphism class | logs `23_logs/ihmod_*` |
| 2e | "`[λ]` unique" (D_4, sl_5) | **shown in `GF(p)^*` only** (one orbit of the trivial rescalings). Over `F̄_p` or ℂ the ℤ-elementary divisors are needed; they were not computed (E7) | — |
| 3 | quadratic relations of `B^!` = geometric Yoneda relations (414 / 3214 / 3959) | **correct as computed, but a consequence of claim 2.** For sl_4 and D_4 on every pair: `R^⊥` = annihilator of the cover column, and equivariant relations = non-equivariant relations. Hence the claim follows from the module isomorphism; §16.3's "a test beyond the cyclic module" is wrong (E2). Assumed: `Ext^{≤2} = Hom_Z^{≤2} ⊗_S ℚ`. "As algebras" also needs `Ext²` spanned by products: true in the model for sl_4 ω_2 (414 pairs = `B^!_2`, 0 on the 166 others), unchecked for D_4 / sl_5 | `R23d_relcheck.py` |
| 4 | squares: geometric maps commute, holonomy `−σ`; σ = −1 "exactly at the Serre-type squares" | counts **correct** (100 squares, `ε = +1` on all, `hol = −σε` on all, σ = −1 on 8, each between two Serre curve types). **"Exactly" is false**: 16 squares join two Serre curve types, 8 of them have σ = +1 (E4). `hol = −σε` is forced by `d² = 0`, so it explains nothing; the content is `ε = +1` and the σ-distribution | `R23d_rules.py` |
| 4′ | `dim K_T` black strands between the reds (34/34); "representative = summand at `h = codim`" | 34/34 **correct for the chosen states**. **But** 6 representatives come from `h = codim + 2` or `+6` (E5), and the rule is selection-dependent: 6 of the 100 summands of 21's minres (types D12, D14, D23, D24, D34) sit at states with **one** black strand between the reds | `R23d_rules.py`, `R23d_repstates.py` |
| 5 | status discipline | R23c R1–R8 **applied** (checked item by item). New: E1–E3, E6–E9 | — |

## Errors, ranked by severity

1. **E1 (moderate; §16 title, §16.1 heading and paragraph "Closed form (sl_4 ω_2)", §17 first "Computed" bullet, §0
   "The differential").** "Closed form" overstates what was computed. The complex is `P_h = ⊕ A g_T ⊗ IH^*`, with
   `d = Σ ε m φ^∨ α`. Where its data come from:
   * `g_T`: copied from 21's elimination output (`minres_A3_w2.json`; no rule);
   * `α`: an algorithm (first basis braid of degree 1 with non-zero sandwich);
   * `ε`: 146 independent sign bits solved for (no rule; `23_signrule.py` found none);
   * `m`: forced by homogeneity.

   Given the module isomorphism `B^!e_L ≅ ⊕ IH(K_T)` (round 3, certified by R23c) and the linearity of the minimal resolution
   (21 §7.3), the complex is the Koszul complex `A ⊗ K_•e_c` of 21 Lemma 4.4(b) in another basis. So `d² = 0` and exactness
   are **consequences**: they check data and code, they are not further evidence for the model. This is the R23c E2 point,
   now for §16.1.
   *Repair:*
   * call it "explicit (tabulated) form" or "explicit complex", and list the provenance of each ingredient as above;
   * say that `d²` and exactness are implied by Lemma 4.4(b) + the module isomorphism;
   * add the positive fact found here: for the fixed `φ` and `α`, **`d² = 0` alone determines `[λ]`** (`R23d_closed.py` §6:
     1144 scalar equations, 1118 binomial, exponent matrix of rank 146 = 180 − 34, elementary divisors 1; satisfied by the
     stored `λ`). So the scalars are not a fit to the KLRW Koszul module; they are the unique solution of `d² = 0`.
2. **E2 (moderate; §16.3 "This is a test beyond the cyclic module …", "in degrees ≤ 2, `B^! ≅ Ext^{≤2}(⊕IC)` as algebras";
   §16.5 first bullet; §17 Task 3; §0 last sentence).** The relation test is implied by the module isomorphism, on every pair
   computed. `R23d_relcheck.py` finds, for sl_4 ω_2 (414 pairs) and D_4 ω_1 (3214 pairs):
   * (i) `R^⊥` equals the annihilator, in the path space, of the cover column `K_•e_c` (KLRW only: the cover column is
     faithful in degree 2);
   * (ii) the λ-free relations among the equivariant composites in `Hom_Z` (mod `S_1·id`) equal those among the
     non-equivariant composites `IH(K_{T_3}) → IH(K_{T_1})`.

   With claim 2 (annihilator of the cover column = λ-rescaled non-equivariant relations), (i) and (ii) give exactly
   23's equality. Further, "as algebras" needs `Ext²` to be spanned by Yoneda products of `Ext¹`. That was not checked. In the
   `Hom_Z` model it holds for sl_4 ω_2 on all pairs: `dim Hom^{h=2}_Z/(S_1Hom^{h=0}) = dim B^!_2` on the 414 pairs with
   paths, and 0 on the 166 same-parity pairs without. For D_4 / sl_5 it is not checked.
   *Repair:* replace "a test beyond the cyclic module" by the decomposition (i) + (ii), cite R23d; restrict "as algebras" to
   "the quadratic parts agree (relations), and for sl_4 ω_2 also `Ext²_model = B^!_2`"; keep the modelling assumption.
3. **E3 (moderate, status; §16.0 heading "recorded 2026-11-29 22:40 before any round-4 computation", resume notes "22:40
   predictions recorded … before any run").** `23_logs/closedA3_run1.log` line 1: the first run of `23_closedA3.py`
   started **22:39:43**. By 22:39:52 it had printed "420 equations, rank 146, elementary divisors {1: 146}; consistent;
   rational solution", "values of λ: {1: 105, −1: 75}" and "d² = 0 at parameters 1: True". It then crashed at the Laurent
   step. Q1's "Expected, not certain: the needed elementary divisors are 1 (λ rational)" is exactly that output. With the
   stated time, Q1 cannot count as a prediction; Q2 and Q3 (first `23_ihmod.py` run 22:55) are unaffected.
   *Repair:* state the order as the logs show it. Either give an earlier time with evidence, or mark Q1's last sentence as
   "written after the first (crashed) run, which already showed it".
4. **E4 (minor; §16.1 "Signs on the commuting squares": "…the KLRW sign σ of the canonical diagrams, which is −1 exactly at
   the Serre-type squares"; §17 "−1 exactly at the 8 Serre-type squares").** 16 of the 100 squares join two Serre curve
   types, and σ = −1 on only 8 of them (`R23d_rules.py`). "`hol = −σε`" is forced by `d² = 0` (the text says so), so
   "on squares the scalars are the Koszul signs" is a reformulation, not an explanation. The content is `ε = +1` on all 100
   (expected from functoriality) and where σ = −1.
   *Repair:* "all 8 squares with σ = −1 join two Serre curve types; the converse fails (8 of the 16 such squares have
   σ = +1)"; "explained" → "described".
5. **E5 (minor; §16.1 step 2 "the minres summand of lowest h (= codim K_T), preferring g = e_s"; "Rules": "the
   representative (the summand in degree h = codim K_T, i.e. the bottom class of IH(K_T)) has exactly dim K_T black strands
   between the two red strands (34/34)"; §17 "Rules").** The code (`23_closedA3.py`, key `(kind, h, state)`) prefers the
   idempotent kind first and lowest `h` second. For C3_24, D24, C2_13, C4_13, D13, C1_24 the representative comes from
   `h = codim + 2` (D13: `+6`), not from the bottom class. The black-strand count holds for the chosen states, but it is not
   a property of the type. In 21's minres 6 of 100 summands violate it (types D12, D14, D23, D24, D34 also occur at states
   with one black strand between the reds; `R23d_repstates.py`).
   *Repair:* describe the selection correctly. State the rule as "each type has a representative state with `dim K_T`
   black strands between the reds (the one chosen); other states of the same type need not".
6. **E6 (minor; §0 "The differential": "(arrows = generators of the one-dimensional Ext¹)").** For D_4 ω_1 and sl_5 ω_2 the
   arrows are generators of `Hom¹_Z`. Calling them `Ext¹` uses the full-faithfulness assumption of §16.2 / §17, which §0 does
   not state. *Repair:* "generators of `Hom¹_Z` of the `IH_T` (= `Ext¹` under the assumption of §16.2)".
7. **E7 (minor; §16.4 "kernel `948 − 824 = 124` = the trivial rescalings (so `[λ]` is unique)", sl_5 likewise; §17
   "`[λ]` unique").** The discrete-log method shows that the solution set in `GF(p)^*` is one orbit of the trivial
   rescalings. Over `F̄_p` (or ℂ) torsion of `coker E` at primes `ℓ ∉ {2, q}` would give further classes (ℓ-th roots of
   unity). The ℤ-Smith form was not computed. *Repair:* "unique in `GF(p)^*`". Or compute the elementary divisors of the
   integer exponent matrix: 3290 × 948 / 4471 × 1126, sparse; ranks modulo several primes are cheap.
8. **E8 (minor; §16.1 Checks "the same holds gradewise over the Laurent ring and over any field with non-zero parameters").**
   20 Lemma 1.1 concerns specialisations of the parameters. The computation is over ℚ, so the conclusion holds over fields
   of **characteristic 0** (with (H1) by base change to `ℚ̄`, as 20's remark says), not over any field. *Repair:* "any field
   of characteristic 0". R23d's run at random rational parameters is a direct check of one such specialisation.
9. **E9 (minor; §16.1 Checks: the logs `23_logs/laurentcheck_closed_A3_w2.log`, `exactfile_closed_A3_w2.log`, both 22:41).**
   The stored `23_data/closed_A3_w2.json` was rewritten afterwards: at 22:43 (third run of `closedA3_run1.log`) and at 23:52
   (`closedA3_run2.log`, squares added). So the cited logs check an earlier file. I reran both checks on the current file
   (md5 `0f031db3…`) with identical results (`R23d_logs/laurentcheck_rerun.log`, `R23d_logs/exact_one.log`). *Repair:* rerun
   and cite, and record the md5 of the checked file in the log.
10. **E10 (minor, gap in the argument; §16.2 "otherwise IH_T(K) = the indecomposable Z-direct summand of H_T(Ỹ) containing
    the unit (the decomposition theorem: …)").** The identification is right but needs the argument:
    * equivariant decomposition theorem: `H_T(Ỹ) ≅ IH_T(K) ⊕ (summands supported on proper closed subsets)`, all free over
      `S` (purity);
    * the other summands contribute nothing to `H⁰` (`H⁰(Ỹ) = IH⁰(K) = ℚ`), so they are generated in degrees ≥ 1;
    * graded Krull–Schmidt for f.g. graded `Z`-modules: the indecomposable summand with a degree-0 generator is isomorphic
      to the indecomposable summand of `IH_T(K)` containing 1;
    * the rank check (graded rank = IP(K), Lemmas 3.3 / 4.2, proved) forces `IH_T(K)` to be indecomposable and equal to it.

    Hence the result is independent of the resolution and of the random splitting, up to isomorphism. *Repair:* insert
    this. R23d confirms it numerically with a different small resolution (sl_5) and with the BM sheaf (D_4).

## Gaps (not errors)

* **G1.** `Hom¹_Z` on non-inclusion pairs not computed (stated in §16.4).
* **G2.** sl_5 ω_2: no second KLRW seed or prime in round 4. **Closed by R23d:** seed 5, `p = 8387879` gives identical conclusions (1126 / 1658, rank 983 mod 2 and mod q, kernel 143, relations 3959/3959, controls 8/8, 1185, 3941; `R23d_logs/ihmod_A4_w2_s5_p8387879.log`).
* **G3.** Full faithfulness `Ext^{≤2}(IC, IC′) = Hom_Z^{≤2}(IH_T, IH′_T) ⊗_S ℚ` remains an assumption. Supporting evidence
  in the model (sl_4 ω_2): `Hom^{h=0}_Z` = ℚ·id on the diagonal and 0 off it, `Hom^{h=−2}_Z = 0`, `Ext²_model` spanned by
  products — what the perverse t-structure and Koszulity would predict. Not a proof.
* **G4.** `Ext²` generated by `Ext¹` (model) for D_4 ω_1 and sl_5 ω_2: not checked.
* **G5.** The complex over `A` for D_4 / sl_5 (stated in §17). Building it needs representative idempotents, arrow
  elements and `λ` over ℚ. Since `d² = 0` alone fixes `[λ]` in sl_4 (E1), solving `d² = 0` would suffice there too, once
  `g_T` and `α` are given.

## Cosmetic

* §16.1 step 2: the idempotents are `+(r_2t_{21})^{−1}ψ_w` (3 types), `+(r_2t_{23})^{−1}ψ_w` (3) and `+(r_2u_2)^{−1}ψ_w` (4),
  each `ψ_w` of length 3, and `e_s − (r_2u_2)^{−1}ψ_w` (2). The text has "−(r_2u_2)^{−1}ψ_w type" and "(r_2 x)^{−1}".
* §16.1 "Relation to the stored complex": "no dots" holds for 21's file too (0 dot terms), so it is not a difference.
* Two "grading group" ranks are printed for the same algebra: 12 in `closedA3_run1.log`, 11 in `laurentcheck`. They come
  from different key sets; harmless, but confusing next to each other.

## Repair list for a fixer

* **R1 (E1)** §16 title, §16.1 heading, "Closed form (sl_4 ω_2)", §17, §0:
  * "closed form" → "explicit (tabulated) form";
  * list the provenance of `g_T` (21's elimination), `α` (algorithm), `ε` (146 bits, unique solution of `d² = 0`), `m`
    (homogeneity);
  * say that `d² = 0` and exactness follow from 21 Lemma 4.4(b) + the module isomorphism;
  * add "`d² = 0` alone fixes `[λ]`" (R23d, `R23d_closed.py` §6).
* **R2 (E2)** §16.3, §16.5, §17, §0: the relation test = (i) faithfulness of the cover column in degree 2 (KLRW) + (ii)
  equivariant = non-equivariant relations (geometry), both verified on every pair of sl_4 / D_4 (R23d), hence implied by the
  module isomorphism. "As algebras" → quadratic parts agree; `Ext²_model` spanned by products checked for sl_4 only (R23d).
* **R3 (E3)** §16.0 and the resume notes: correct the timing claim for Q1 (first run 22:39:43, output 22:39:52).
* **R4 (E4)** §16.1 squares, §17: drop "exactly"; 8 of the 16 Serre-curve squares have σ = −1; "explained" → "described"
  (`hol = −σε` is forced by `d² = 0`).
* **R5 (E5)** §16.1 step 2, "Rules", §17: correct the selection rule of the representatives (6 not from `h = codim`); state
  the black-strand rule as a property of the chosen representatives (6/100 summands of 21's minres violate it).
* **R6 (E6)** §0: "generators of `Hom¹_Z` (= `Ext¹` under the assumption of §16.2)".
* **R7 (E7)** §16.4, §17: "`[λ]` unique in `GF(p)^*`" (or compute the ℤ-elementary divisors).
* **R8 (E8)** §16.1: "over any field of characteristic 0 with non-zero parameters".
* **R9 (E9)** §16.1: cite checks of the current data file (R23d reruns, or new runs with the md5 logged).
* **R10 (E10)** §16.2: insert the four-step argument for "unit summand ≅ `IH_T(K)`"; cite R23d's independent models (small
  resolution for sl_5, BM sheaf for D_4).
* **R11 (cosmetic)** §16.1 step 2 idempotent formulas; "no dots".

## What I verified independently (scripts `checks/R23d_*.py`, logs `checks/R23d_logs/`)

| claim | script | result | log |
|---|---|---|---|
| stored complex: idempotents, `d² = 0` over `ℚ[params^{±1}]` (klrw arithmetic, own parser), components in `g_aAg_b` | `R23d_closed.py` | all pass (838 pairs, 1886 paths) | `closed.log` |
| primitivity, pairwise non-isomorphism of the 34 `Ag_T` | `R23d_closed.py` | `(gAg)_0 = ℚ`, `(gAg)_{<0} = 0`; no isomorphism in any shift | `closed.log` |
| multiplicities vs 21's minres | `R23d_closed.py` | equal (86 classes) | `closed.log` |
| `d² = 0` determines `[λ]` | `R23d_closed.py` | 1118 binomial equations, rank 146, el. div. 1 | `closed.log` |
| exactness, `H_0 = L`, all 180 states, **random rational parameters** (seed 1) | `R23d_exact.py` | exact; `H_0` at the two cup states; negative control fails 180/180 | `exact_seed1.log`, `exact_seed1_neg.log` |
| same at parameters 1, current file | `R23d_exact.py --one`; `23_laurentcheck.py` rerun | reproduced | `exact_one.log`, `laurentcheck_rerun.log` |
| idempotent kinds, κ rule, squares, Laurent monomials, representative degrees | `R23d_rules.py` | as in E4, E5, cosmetic; κ rule 21/21 | `rules.log` |
| black-strand rule on all 21 minres summands | `R23d_repstates.py` | 94/100 | `repstates.log` |
| D_4 ω_1, second seed and prime (seed 5, `p = 8387879`) | `23_koszulrep.py`, `23_ihmod.py` (23's code, new data) | identical conclusions (948/1426, rank 824, kernel 124, relations 3214/3214, controls) | `koszulrep_D4_w1_s5_p8387879.log`, `ihmod_D4_w1_s5_p8387879.log` |
| sl_5 ω_2 singular K: own small resolution, isomorphism with 23's unit summands | `R23d_singular.py A 5` | 10/10 | `singular_A4_w2.log` |
| D_4 ω_1 cones over `Q⁴`: own BM sheaf, isomorphism; negative controls | `R23d_singular.py D 4` | 8/8; 4/4 | `singular_D4_w1.log` |
| own Hom solver on pairs with a singular K | `R23d_singular.py` | sl_5: 464/464; D_4: 556/556 (dim 1 exactly on the KLRW arrows) | `singular_*.log` |
| relation test vs module isomorphism; `Ext²` in the model | `R23d_relcheck.py` | sl_4: 414/414 (+ ext2 all pairs); D_4: 3214/3214 | `relcheck_A3_w2.log`, `relcheck_D4_w1.log` |
| R23c repair list R1–R8 applied | reading | yes | — |
| sl_5 ω_2, second seed and prime (seed 5, `p = 8387879`) | `23_koszulrep.py`, `23_ihmod.py` (23's code, new data) | identical conclusions (1126/1658, rank 983, kernel 143, relations 3959/3959, controls 8/8) | `koszulrep_A4_w2_s5_p8387879.log`, `ihmod_A4_w2_s5_p8387879.log` |

Not run: `R23d_relcheck.py D 4 … --ext2` (the `Ext²`-generation check of G4 for D_4; about 25 min). Data files of the second-seed dumps: `R23d_logs/koszulrep_{D4_w1,A4_w2}_s5_p8387879.json`.
