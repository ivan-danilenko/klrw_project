# R13 — Referee report on `13_recursion.md`

## RESUME NOTES (kept at the top; updated after every result)

* 2026-11-29. Read: README_FOR_PROVERS, PROOFS §1 and the 13 entries, 11 Def. 4.5, Lemmas 4.5′/4.11, §§4.7–4.8,
  08 §§6–7, NOTES §§2, 6, 13 in full. Own files: `checks/R13_rec.py` (own implementation of 13 §6 from the text),
  `checks/R13_batch_forcing.sh`, `checks/R13_scope.py` (minuscule scan), logs `checks/R13_logs/`.
* Done: (1) own implementation; `22132213`, `12211221` identical to the author's saved files; `112211212` fails as
  the text is written, passes (identical, 4793 components) with the code's unstated filter `s ∉ K` (finding B1);
  text-literal: 25/28 at length 8. 8 forcing words identical to the author. E6 blocked piece reproduced (6
  components) and repaired by 13's solved term (exact, = stored N_T^mon). D6 piece and E7 tadpole reproduced.
  Scope scans v2 done (minuscule + 108 test words).
* **All runs finished; no process left.** Last results: structured `near=1` solve at `112211221` not solvable
  (`R13_logs/solve_112211221_T_near1.log`); `R13_scope.py` v3 and `R13_d6check.py` done (logs `scope_*_v3.log`,
  `d6check.log`). Scripts in order of use: `R13_rec.py`, `R13_batch_forcing.sh`, `R13_batch_small.sh`,
  `R13_canon.py`, `R13_batch_lit8.sh`, `R13_batch_main.sh`, `R13_piece.py`, `R13_scope.py`, `R13_batch_tail.sh`,
  `R13_d6check.py`. The report is complete.
* Stored counts recounted from `13_data/*.jsonl`: 28/28, 69/72 (2 of the 69, `122112221`, `211221112`, have no
  stored N_T^mon: family test only), 2/8. Pieces: 89 files, several are the same piece under two word lengths
  (14 failures ≈ 5 distinct configurations).

---

## Summary verdict

**No fatal error** — 13 claims to prove nothing new, its computations reproduce, and the failures it reports are
genuine. But the recursion *as written* is not the one that was run, and two of its diagnostic statements are
wrong.

1. **Implementability (question 1): almost, with one serious gap.** An implementation written from the text
   alone (`checks/R13_rec.py`, on the refereed 06 infrastructure, every step by division) reproduces the author's
   differential **component for component** on `22132213`, `12211221` and — once two things are taken from the
   code — on all eight forcing / failure words of §3.5, and the author's numbers on the `E_6`, `D_6`, `E_7` failure
   pieces. The two things:
   (B1) the code transports a hand-over term of `d_{k−1}(V → K)` only when **`s ∉ K`**, a condition stated nowhere;
   without it the recursion of the text fails on `11221122`, `13221322`, `22112211` (3 of the "28/28"),
   `112211212`, `132213221`; (B2) the Koszul sign `κ_V` of a hand-over term is defined only by a pointer to
   `formula.Stack.koszul`, which does not cover it (the sign matters). Further: the kiss order of Def. 2.4 works only
   with a non-naive reading (B3; the naive one fails on `22132213`), and Def. 2.5′, §5 and §6 give three mutually
   inconsistent statements of `h_k` (B4).
2. **Status (question 2):** nothing new is proved (correctly said); exactness of the division is observed case by
   case, never proved; that exactness implies `d² = 0` is correctly stated and correctly proved by Theorem 13(c).
   The text does not say what would make `d_m` *the* envelope; the checks establish "a differential in 08's
   `N_T^mon` family (with a triangular comparison map from `C_Φ`, an isomorphism after localisation)", not the
   integral homotopy type (§E).
3. **Counts (question 3):** they reproduce from the stored data and in every rerun (own implementation, with B1's
   filter), with small wording corrections (§A). All three failure types are genuine failures of the formula:
   `112211221` and the `E_7` tadpole fail identically in my implementation; at `E6w1_15__7-11-12-14-15` the
   author's solved term, added to the generated `h_15`, makes the division exact with quotient equal to the stored
   `N_T^mon` (§C). **But the `D_6` failures are not "cycles through a block"**: their failing sources carry no
   blocked configuration at all (§C.3).
4. **Minuscule scope (question 4):** not discussed in 13. Type (2) occurs from `E_6` slot 15, `D_6` slot 15, `E_7`
   slot 16; type (3) from `E_7` slot 20 and in `D_7`, `D_8`, `sl_9 ω_4`, `sl_10 ω_5`; type (1) not in `sl_8 ω_4`,
   `D_6`, `E_6` but from `E_7` slot 20, `D_7` 17, `D_8` 20, `sl_9 ω_4` 20, `sl_10 ω_5` 19; and a fourth uncovered
   type (two cycles) from `E_7` slot 21 (§D). And "several pair choices" is not the dividing line the Status
   claims: 10 passing words have them; in 13's data the failures are exactly the choices of two colour-`c(k)`
   pairs with the same `b < j` (§D), a kind that first occurs in minuscule stacks at `D_7` slot 20, `E_7` slot 21
   (not in `sl_8 ω_4`, `sl_9 ω_4`, `D_6`, `E_6`).

**Errors by severity.**

*Serious (the text does not describe what was computed / a diagnosis is wrong):*
1. Def. 2.5′ (5), §6, §5, PROOFS.md: the filter `s ∉ K` is missing; with the text's rule `112211212`,
   `132213221`, `11221122`, `13221322`, `22112211` fail (B1, §C.1).
2. §4.3 ("every failing piece … the 'cycle through a block' family"), §4.4 (2), Status 2: false for the `D_6`
   failure checked, `D6w6_14__4-7-10-12-13-14` (also one of the `D6w6_15` failures), and in `D_6` no pair-blocked
   configuration exists before step 15 (§C.3, §D); also, the top of the fourth `D_6` failure,
   `D6w6_15__4-7-12-13-14-15`, does not contain slot 10, contrary to "slot 10 in all 4 `D_6` failures".
3. Status, "no colour offers two pair choices for one cycle — this is what the passing cases have in common":
   false (10 passing words, §D).

*Repairable (imprecise or incomplete definitions):*
4. Def. 2.5′: `κ_V(τ)` of a non-involution term not defined; the vertex on which it is computed not said (B2).
5. Def. 2.4: the kiss order is not an algorithm; the naive reading is wrong; the "not realisable" case is not
   mentioned (B3).
6. Def. 2.5′ end, §5, §6: three inconsistent formulations of `h_k` (B4); B5 (the `b_1 ≤ 1` restriction, "both
   strands", lower objects, `c(arc)`).
7. §4.4 / Status: no statement of the minuscule scope; tadpoles, pair choices and two-cycle configurations occur in
   minuscule stacks beyond those tested (§D).
8. §6 / Status: no statement of what the checks establish beyond `d² = 0` (§E).

*Cosmetic / bookkeeping:*
9. Def. 2.3: the canonical drawing of a tree configuration is not the transport term as an element (`112211212`,
   §C.5).
10. Def. 2.5′: the `[computed]` identity `T(tree terms) = ` transport row is a two-line consequence of 11's Remark.
11. §4.1: 67, not 69, of the passing length-9 words were compared with a stored `N_T^mon`; §4.3: duplicate pieces
   in the 89; "whole `sl_8 ω_4` poset" is a closed piece of 138 vertices built from tops with ≤ 3 further pairs.

---

## A. Verdicts per numbered statement

13 has no numbered propositions; its statements are the definitions of §2, the claims attached to them, the
tables of §§3–4, §§5–6 and the Status. Verdicts:

| statement | status claimed | verdict |
|---|---|---|
| §1.1 / Def. 2.1: the pure pair configurations at `I` rooted at `(j,k)` are exactly the prefix configurations at `(I∖k)∪j` with mover `j` (11 Lemma 4.11) | proved (11) | **correct** — with "unblocked" in the codomain, as repaired in 11 after R08_11; connectedness is preserved, so Def. 2.1's connected `Q` correspond to connected prefix configurations |
| §1.2 leading dotted part (`x_a + x_b` at sources/sinks, 0 in-between, `x_j + x_k` at the arc) | claimed by 11, by hand on 8 cases | **computed only**; superseded by the kiss rule, and only defined modulo the pair-4-cycle gauge (A2) |
| Def. 2.2: "for a tree `Q` this is the coefficient of 11 Def. 4.5" | — | **correct** (literally the same formula) |
| Def. 2.3: "for a tree `Q` the canonical drawing is the transport term (a reduced word of the same permutation as 11's `LS_j β_F`)" | — | **unproved as an identity of elements**; see §C.5 for the check (`R13_canon.py`) |
| Def. 2.4–2.5, (3u), (4): definitions | — | implementable from the text only with the reading of B3; see B1–B5 for what is missing |
| Def. 2.5′, "`T(tree terms)` = 11's transport row with `δ`, not without" | computed, 4 words | **correct, and in fact provable in two lines**: by 11's Remark after Lemma 4.5′ the Def. 4.5 term of `(j,F)` is `δ·(−r_c)·(tree coefficient)·(re-routed diagram)` with this `δ`, and `T` re-routes with the same diagram `Z_s LS_s W_s β`; so `T(t) = ` the Def. 4.5 term for every tree term `t` that has the tree-formula coefficient (as in every `N_T^mon`). The `[computed]` tag undersells it; the computation is a check of the code |
| Def. 2.5′ (5) and §6 `h_k` | — | **wrong as written**: without the unstated filter `s ∉ K` of the code the recursion fails on `112211212` (B1); `κ_V` of a non-involution term undefined in the text (B2); the "uniform" display contradicts (5) (B4) |
| Def. 2.6 / §6: "the division is always exact, `d_m² = 0`, `d_m` = `N_T^mon` up to gauge" | tested | **false as stated** — the text says so in §4.4 and Status. Exactness is **observed** case by case, never proved, not even at the first cyclic step (that is Conjecture T) |
| §6: "by 06 Prop. 5.2, exactness at every step alone implies `d_m² = 0`" | proved | **correct**: Theorem 13(c) with induction on `k`, using Theorem 13(a) (`ζ_k` commutes with the prefix components and is a non-zero-divisor). It needs exactness at **every** vertex of the cube at every step; on a piece (§4.3) it only says something about the piece if the piece is closed under `d` and under the `h_k` used (the capped pieces of §4.3 are not closed) |
| §3.0 "at the first cyclic step no cyclic pure pair configuration can occur, so `h` = tree transport" | — | **correct** (Lemma 4.11: cyclic `Q` ↔ cyclic prefix configuration; and (5) is empty when `d_{k−1}` is the tree formula) |
| §§3.1–3.6, 4.1–4.3, 7: the pass/fail tables | computed | **reproduce** (recount from `13_data/*.jsonl`, own reruns, §C), with three corrections of wording: (i) 2 of the 69 passing length-9 words (`122112221`, `211221112`) have no stored `N_T^mon`, so "equal to 08's stored `N_T^mon` modulo its kernel" holds for 67 and the other 2 pass only the family test; (ii) the 89 stored pieces contain the same piece under two word lengths several times (e.g. `E6w1_15__7-11-12-14-15` and `E6w1_16__7-11-12-14-15`; `E7w7_16__10-11-12-15-16` and `E7w7_17__…` give the identical numbers), so 74/89 and the 14 failures are not independent (the failures are ≈ 5 distinct configurations); (iii) "the whole `sl_8 ω_4` poset (closed piece)" is a closed piece of **138 of the 2¹⁶ vertices**, generated from the tops of the unblocked cyclic configurations with **≤ 3** further pairs (`13_lib.cyclic_tops`, `maxpairs=3`), not the whole cube; likewise the `E_6`, `D_6`, `E_7` "whole poset" runs are capped pieces (300 / 150 vertices) |
| §3.2, §3.5 negative controls / forcing words | computed | **reproduce** on the samples rerun (§B, §C.1). Note "nothing is fitted" (§2, A3) means: no continuous parameter; but five discrete conventions (`(5)`, `j`-place, copy sign, `δ`, involution exclusion — and, unstated, `s ∉ K`) were each chosen as the one of 2–3 candidates that passes on 1–5 forcing words; the text says this honestly in §3.5 |
| §4.4 (1)–(4) failures | computed | **genuine failures of the formula** (§C.2–C.4, reproduced by the own implementation); but the `D_6` instances put under (2) are not blocked configurations (§C.3) |
| §5 uniform formulation | conjectured | conjecture; its display is a third, inconsistent version of `h_k` (B4) |
| Status "proved: nothing new of substance" | — | **correct** |
| Status "conjectured … plausible whenever every relevant configuration is unblocked, one cycle through the arc, no colour offers two pair choices" — "this is what the passing cases have in common" | conjectured, "not made precise" | the conjecture is correctly labelled, but the supporting sentence is **false**: 10 passing words have two pair choices for one cycle; a sharper dividing line that fits all 108 words is given in §D |

---

## B. Is the recursion implementable from the text? (own implementation)

`checks/R13_rec.py` implements 13 §6 with Defs. 2.1–2.6 and 2.5′ from the text only (13_lib.py read only after
the first three comparisons). Infrastructure: `06_lib.Setup` (states, crossings, dots, `Φ_k`, `terms_of`;
refereed), `formula.py` (`admissible`, `koszul`, `perm_sign`). It runs the recursion literally as §6 states it:
on the cube of the whole word with spectators, `d_0 = 0`, **every** step by division (no tree-formula shortcut
for cycle-free prefixes, unlike `13_lib.Rec(tree_steps=True)`), `T` applied term by term to the actual klrw terms
of `d_{k−1}` (the author instead takes 11's `transport_row` for the tree part and `T` only of `D − (tree formula)`).

| word (type, red) | step(s) with `E_Q` | own implementation, text reading | vs the author's output |
|---|---|---|---|
| `22132213` (A_3, 2) | 8 (kiss only) | exact, `d² = 0` at 256/256 | identical to `13_data/rec_A3_W2_22132213.json`, 1548 components |
| `12211221` (A_3, 1) | 8 (kiss, in-between, 2 copies) | exact, `d² = 0` | identical to `rec_A3_W1_12211221.json`, 1826 components |
| `112211212` (A_3, 1) | 8, 9 (uses (5)) | **step 9: 13 non-divisible components, `d² ≠ 0` at 16/512** | differs in 9 components; with the code's filter `s ∉ K`: identical, 4793 components |

With the filter `s ∉ K` of B1 added (and nothing else changed), the own implementation was then run on every word
that forced a refinement in §3.5 and on the first failure of type (1), and compared **component by component
with the author's `13_lib.Rec`** in the same process (`R13_batch_forcing.sh`, logs `R13_logs/forcing_<word>.log`,
summary `forcing_summary.log`):

| word (A_3, red) | forced (13 §3.5) | own: non-div. / `d²≠0` | components compared | differ |
|---|---|---|---|---|
| `112211212` (1) | (5) | 0 / 0 | 4793 | 0 |
| `221322123` (2) | `δ` | 0 / 0 | 4193 | 0 |
| `122132213` (1) | `δ` | 0 / 0 | 3900 | 0 |
| `213221332` (2) | `j`-place | 0 / 0 | 4147 | 0 |
| `132213221` (1) | Koszul sign of the copies | 0 / 0 | 3914 | 0 |
| `122132231` (1) | (3u) sign | 0 / 0 | 3900 | 0 |
| `122132233` (1) | involution exclusion in (5) | 0 / 0 | 3572 | 0 |
| `112211221` (1) | — (failure, type 1) | **13 / 15** (step 9) | 4704 | 0 (the author's run also has 13 non-divisible) |

So, apart from B1–B2, the text (Defs. 2.1–2.6, read as in B3) determines the implementation on all these words,
and an implementation written from it independently reproduces the author's differential exactly — including
the failure at `112211221`, which is therefore a failure of the formula, not of the code.

Points where the text did not determine the implementation (each one a finding):

**B1 (serious). Ingredient (5) has an unstated restriction.** Def. 2.5′ (5) and §6 transport "every term of
`d_{k−1}(V → K)` that is not a tree term, whose bijection is not an involution, and whose component is not the
component of a cyclic configuration with mover `s`". The code (`13_lib.Gen.T_other_row`, line 633:
`if k in K or sv in K: continue`) in addition skips every component with **`s ∈ K`**. Without it the recursion
of the text is false on `112211212`, a word the write-up reports as passing (§3.5, §3.6 table, and the saved
file): the text's rule also transports the two hand-overs `(1 6)(2 5)(3 4 7)` (`V = {3,5,6,7} → K = {1,2,3}`,
`s = 3`) and `(1 6)(2 5)(3 7 4)` (`V = {4,5,6,7} → K = {1,2,4}`, `s = 4`) and their copies with the spectator 8,
and the division at step 9 then fails in 13 components (`R13_logs/rec_112211212.log`); with `s ∉ K` added it is
exact and identical to the author's output (`R13_logs/forcing_112211212.log`). (A natural alternative, "the
mover keeps its slot", `τ(s) = s`, also passes here, `rec_112211212_Tfix.log`; the text must say which.)
The same happens at `132213221`, another word reported as passing: as written, the recursion fails already at
step 8, i.e. on the length-8 prefix `13221322`, one of the "28/28" words of §3.3 (16 non-divisible components at
step 8, 13 at step 9, `d² ≠ 0` at 28 vertices; `R13_logs/lit_132213221.log`); with `s ∉ K` it is identical to the
author's output (3914 components). On the 28 words of §3.3 the recursion as written passes only 25: `11221122`,
`13221322`, `22112211` fail at step 8 (§C.1).

**B2. The Koszul sign `κ_V(τ)` of a non-involution term is defined only by a pointer to code.** Def. 2.5′ says
"`κ_V(τ)` the Koszul sign of the prefix term (`formula.Stack.koszul`)"; `formula.Stack.koszul(I, j, F)` is defined
for configurations `(j, F)` only. The code (`13_lib.Gen.T_delta`) uses: the list `(τ(x))_{x∈V increasing}`, the
entry of the crossing strand `s` deleted with `(−1)^{#entries to its right}`, times the sign sorting the rest. My
guess was this generalisation and it agrees; it must be written into the definition. It matters: with the
opposite sign for the non-involution terms (and `s ∉ K`) `112211212` fails in 5 components
(`R13_logs/neg_kzneg_112211212.log`). Also: `κ_V` must be
computed on the whole vertex `V` of the cube of `w` (spectators `> k` included), otherwise `h_k` carries the
spectator sign and the recursion with spectators is inconsistent; the text does not say on which vertex.

**B3. The kiss order (Def. 2.4).** "Change the canonical order minimally so that … `y` right before `x`, all other
links keeping their order": the naive reading (move `y` to right before `x`) is wrong — on `22132213` it gives 8
non-divisible components, i.e. as if there were no cyclic element (`R13_logs/rec_22132213.log`, first run; option
`kissorder=insert`). For the link `(2,5)`–arc on side R the only admissible order is `(1,6), arc, (2,5), (3,7)`:
the node `(1,6)` has to move as well. My reading — `y` *immediately* before `x`, every other link in its canonical
relative order, fewest changed pairs — reproduces the author exactly (the minimal order was unique in every
kiss drawing met; with the naive reading `12211221` fails in 6 components, `neg_kissinsert_12211221.log`). The code (`13_lib._reordered`, from
`cycle3.reordered`) does something else: a greedy topological sort with the constraints "every other link keeps
its order" and "`y` before `x`" (not "immediately"), canonical order as tie-break, and it declares the kiss
"not realisable" (the whole `E_Q` dropped, stat `unsupported: kiss not realisable`) when the constraints are
inconsistent or `x`, `y` do not cross exactly twice. The text should give the algorithm and say what happens when
no such order exists.

**B4. The "uniform" displays disagree with the definition.** Def. 2.5′ ends with
`h_k = ζ_k + T(d_{k−1} restricted to the components that are not cyclic components of a mover of colour c(k)) + Σ E_Q`
— this transports the involution-shaped non-tree terms (pure pair-4-cycles) that v5 excluded because they break
five words (§3.5 last row), and it drops tree terms lying in cyclic components, which the code keeps (all of 11's
forests are transported). §5 has a third version ("terms … that belong to no configuration"). §6's wording
"restricted to: tree terms, and terms whose bijection is not an involution, outside the components of cyclic
configurations of the mover `s`" leaves open whether "outside" also restricts the tree terms (in the code it does
not). One authoritative statement is needed.

**B5 (minor).** "Cyclic configurations of the mover `s`" whose components are excluded from (5): the code uses
`configs` with `max_b1 = 1`, so components of configurations with two cycles are *not* excluded; the text says
"cyclic". "Dots on both strands of `u`" (in-between nodes) means the sum of the two one-dot drawings — clear from
08 Prop. 6.2 but not said. The rule (3u) "lower objects" does not say whether a pair `q` must lie on the cycle (the
code: any pair of `Q` of colour `c` with `b_q < j`; so did I). `c(arc)` is "the common value" of the two arc links;
the code takes one of them and only warns if they differ.

---

## C. The pass/fail counts and the three failure types (question 3)

### C.1 Recount and reruns

* *From the stored results* (`13_data/beyond8_v6.jsonl`, `beyond9_v6.jsonl`, `len10_v6.jsonl`,
  `summary_v6.txt`): 28/28, 69/72 (the three failures `112211221`, `221122112`, `221322132`), 2/8 at length 10
  (10 records for 8 words; `1322132213` was run twice), 74/89 pieces with one incomplete — all as stated, with the
  wording corrections of §A ((i) 67 of the 69 compared with a stored `N_T^mon`; (ii) duplicate pieces).
* *Rerun with my own implementation* (text + `s ∉ K`), compared component by component with the author's
  `13_lib.Rec`: the 8 words of the table in §B — all identical, including the failure `112211221`.
* *Own negative controls* (§3.2 / §3.5 reproduced with the own implementation): `j`-place off at `213221332`: 17
  non-divisible (13: 17); rule-H copies off at `12211221`: 12 (13: 12); naive kiss order at `12211221`: 6; opposite
  `κ_V` for the transported hand-over at `112211212`: 5.
* *The text's rule (5) without `s ∉ K`* on all 28 words `p·c` of §3.3 (`R13_batch_lit8.sh`,
  `R13_logs/lit8_summary.log`): **25 of 28** — `11221122` (6 non-divisible components at step 8), `13221322` (8)
  and `22112211` (6) fail. So the "28/28" of §3.3 and of PROOFS.md hold for the code, not for the recursion as the
  text states it.

### C.2 Failure type (1), several pair choices: `112211221`

Own implementation: step 9 not divisible in exactly the 13 components of 13 §4.4 (1), at the sources
`{5,7,8,9}`, `{x,5,7,8,9}`, `{5,6,7,8,9}`, …; all other steps exact; every computed component identical to the
author's. Both cyclic configurations `{(6,9),(1,5),(3,8),(4,7)}` and `{(6,9),(2,5),(3,8),(4,7)}` at `{5,7,8,9}`
receive their cyclic elements (6 cyclic configurations at step 9 in all: 32 kiss and 16 in-between drawings,
12 copies; `forcing_112211221.log`). So the failure is one of the formula, not of the code. Whether *some* `h_9`
makes the division exact is not decided: the author's structured ansatz (5 764 unknowns on the failing sources)
is inconsistent by one rank (`13_logs/solve_112211221_T.log`, rank 6640 vs 6641), the complete ansatz (2·10⁵
unknowns) was not solved. *Own attempt* (the author's solver `13_solve.py`, same structured ansatz but on the
cone components out of the failing sources **and all their neighbours** `I ⊕ {x}` (`near=1`, the setting in which
the `E_6` blocked case became solvable): 16 635 `dh` unknowns, system 1 050 356 × 17 521, **rank 17 509 vs 17 510:
not solvable** (`R13_logs/solve_112211221_T_near1.log`, 4 min, 1.9 GB). So the missing terms are not of transport
shape with at most one extra dot even one vertex further out — unlike type (2). The existence of *some* `h_9` remains
open (the complete ansatz is out of reach under the 4 GB budget).

### C.3 Failure type (2), a cycle through a block: `E6w1_15__7-11-12-14-15`

Own implementation on the stored piece (289 vertices, 59 sources; tree formula for the cycle-free prefixes,
division at steps 14, 15; `R13_piece.py`, `R13_logs/piece_E6_15_blocked.log`): step 15 not divisible in **6
components, all out of `I_0 = {7,11,12,14,15}`**, `d² ≠ 0` at 1 vertex, 4 components different from the stored
`N_T^mon` — the author's numbers exactly. The only cyclic configuration of Def. 2.1 at `I_0` is the one of the
minimal piece; the blocked `Q = {(10,15),(2,7),(3,11),(4,12),(6,14)}` is excluded by Def. 2.1 and gets nothing.

*Does a valid `h_15` exist, and how does it differ?* I added to the generated `h_15` exactly the six terms of 13's
ℓ¹-minimal solution (`13_logs/solve_E6w1_15__7-11-12-14-15_near1.log`, lines 13–18: the klrw basis braid of
`σ = (2 7)(3 11)(4 12)(6 14)(10 15)` at `I_0` and at `I_0 ∪ {x}`, `x ∈ {1,5,8,9,13}`, coefficient
`±(x_{5,2} − x_{5,3})·r_2r_3r_4⁴r_5 t_24t_34t_42t_43t_45²`, signs as in the log; `extra=e6`): the division is then
**exact on the whole piece, `d² = 0` at all 289 vertices, and the quotient equals the stored `N_T^mon` in all 304
components** (`piece_E6_15_blocked_extra.log`). So the failure is genuine — the formula misses exactly one
bijection, the transport of the blocked configuration, with the spanning-tree monomial × `r_4²t_43t_42` as 13
says — and the solved term is a correct repair *on this piece*. (13 records it as "not enough to propose a rule";
I agree: one family of instances, and its sign pattern over the extra slots `x`, `−,+,+,+,−`, is not explained.)

*The `D_6` failure is not of this type.* Own implementation on `D6w6_14__4-7-10-12-13-14` (555 vertices, 127
sources; `R13_logs/piece_D6_14_blocked.log`): step 14 not divisible in 11 components, out of `{7,10,12,13,14}` (5)
and `{4,7,10,12,13,14}` (6), `d² ≠ 0` at 2 vertices, 3 components different from the stored `N_T^mon` — the
author's numbers. But at these two sources there is **no blocked pure pair configuration at all**
(`R13_d6check.py`, which grows configurations through links *or* blocks, `R13_logs/d6check.log`; the same script
lists at the `E_6` source the solved blocked configuration and its sub-configurations): the available pairs are `(2,7)`, `(1,10)`, `(3,12)`, `(8,12)`, `(6,13)`
and the arcs `(2,14)`, `(11,14)`; no two of them are interlaced with equal colours; the extra slot 10 only gives
the pair `(1,10)` (colour 6), which is linked to the arc `(2,14)` and to nothing else (it is interlaced with
`(3,12)`, `(8,12)`, `(6,13)` but the colours 3, 5 are not adjacent to 6), so the only configuration containing it
is the tree `{(2,14),(1,10)}`. The cyclic configurations there are the supported `{(11,14),(2,7),(3,12),(6,13)}`
and nothing else. So 13's statements "every failing piece … the 'cycle through a block' family of §4.4 (2)" (§4.3)
and "presumably also `D6w6_14__4-7-10-12-13-14`" (§4.4 (2), Status 2) are **wrong for `D_6`**: the `D_6` failures
are of an unidentified fourth kind (plausibly the prefix's own blocked term — 08 §7 family 1, the hand-over
`(1 10)(2 11)(3 12)(6 13)` of `N_T(D_6, 13)` whose crossing strand 7 is not a slot of `Same∖I` — reaching the
division through `[d_{13}, h_{14}]`, but this is a guess). The minuscule scan (§D) agrees: in `D_6` the first
pair-blocked configuration is at step 15.

### C.4 Failure type (3), the tadpole at `E_7` slot 20

Own implementation at the single source `{10,11,15,16,20}` of the 20-slot `E_7` prefix
`76542314354265431765` (tree formula up to the first cyclic step, division at steps 15–20 on the vertices
needed; `R13_piece.py tops …`, `R13_logs/tops_E7_20_tadpole.log`, 59 s, 0.7 GB): step 20 not divisible in **the
same 6 components** as 13's `autoplus_v6_E7_20.log` (`→ {4,8,9,14}, {3,4,8,9}, {3,4,6,14}, {3,4,9,14},
{3,8,9,14}, {3,4,8,14}`), with exactly one unsupported configuration, the tadpole `(14,20)` hanging off the pure
pair-4-cycle `(3,10),(4,15),(8,11),(9,16)`; the other 5 cyclic configurations at the vertices met get their
elements. So the failure is the missing rule, not the code. No solve was attempted (by 13 or by me: a 20-strand
local ansatz is beyond the memory budget), so it is not known what the missing term is.

### C.5 Two side checks

* Def. 2.3, "for a tree `Q` the canonical drawing is the transport term": as **elements** this holds for all 152
  resp. 84 tree configurations at the last step of `12211221`, `22132213`, but **not** for 1 of the 600 of
  `112211212` (`I = {5,7,8,9}`, `Q = {(3,9),(1,8),(2,5),(4,7)}`; `R13_logs/canon.log`). The two words are words of
  the same permutation, and the elements differ (a bad triple). Harmless for the recursion (tree configurations
  enter through 11's basis braid, cyclic ones through the canonical drawing, as the text says) but the sentence
  must be weakened to "a word of the same permutation".

---

## D. Scope in the minuscule setting (question 4)

13 does not say which of its three failure types occur in minuscule stacks; its type-(1) examples are all
non-minuscule `A_2`/`A_3` words (with equal neighbouring letters). `checks/R13_scope.py` enumerates, at every step
`k` of the minuscule word, every pure pair configuration rooted at an arc `(j,k)` with connected link graph and
≤ 6 further pairs (≤ 4 in the first version) (every such set of pairs is realised at some vertex), and classifies it (the notions are
invariant under commuting letters, so one linear extension suffices). Log `R13_logs/scope_minuscule.log`
(first version) and `scope_minuscule_v2.log` (blocked split into arc-blocked / pair-blocked):

Classes (all for pure pair configurations rooted at an arc, i.e. in `h_k`): *supported* = unblocked, `b_1 = 1`,
arc on the cycle (Def. 2.5); *choices* = two supported configurations with the same arc differing in one pair
(same colour, sharing an end) — type (1); *pair-blocked* = two non-arc members interlaced with equal colours, the
block edge on a cycle of the graph of links and blocks — type (2), the shape of the solved `E_6` term; *tadpole* =
unblocked, `b_1 = 1`, arc off the cycle — type (3); *`b_1 ≥ 2`* = unblocked with two independent cycles (not
covered by Def. 2.5 either, and not among 13's three types). (Configurations in which only the arc is blocked by a
pair of its colour occur from the first cyclic step on, e.g. `E_6` step 14, where the recursion is exact; they
are not counted.) First step at which each class occurs, with ≤ 6 further pairs (`R13_logs/scope_minuscule_v2.log`):

| stack (slots) | supported | choices (1) | pair-blocked (2) | tadpole (3) | `b_1 ≥ 2` |
|---|---|---|---|---|---|
| `sl_6 ω_3` (9), `sl_7 ω_3` (12), `D_5` spin (10) | — | — | — | — | — |
| `sl_8 ω_4` (16) | 16 (1 config.) | — | — | — | — |
| `D_6` half-spin (15) | 14 (1) | — | **15** | — | — |
| `E_6 ω_1` (16) | 15 (1) | — | **15** | — | — |
| `sl_9 ω_4` (20) | 16 | 20 | 18 | 19 | — |
| `D_7` half-spin (21) | 17 | 17 | 18 | 19 | 21 |
| `sl_10 ω_5` (25) | 19 | 19 | 20 | 22 | 24 |
| `E_7 ω_7` (27) | 16 | 20 | **16** | **20** | 21 |
| `D_8` half-spin (28) | 20 | 20 | 21 | 22 | 22 |

(The `E_7` tadpole found first is 13's: arc `(14,20)` on the pair-4-cycle `(3,10),(4,15),(8,11),(9,16)`.) So:

* **Type (2)** occurs in minuscule stacks from `E_6 ω_1` slot 15, `D_6` slot 15 (not 14), `E_7` slot 16, and in all
  larger cases; it is the only one of the three in the posets that 13 calls "whole" (`E_6`, `D_6`).
* **Type (3)** occurs from `E_7` slot 20 (as 13 says), and also in `sl_9 ω_4` (19), `D_7` (19), `sl_10 ω_5` (22), `D_8`
  (22) — 13 mentions only `E_7`.
* **Type (1)** does **not** occur in `sl_8 ω_4`, `D_6`, `E_6`, but does in `E_7` (slot 20), `D_7` (17), `sl_9 ω_4`
  (20), `sl_10 ω_5` (19), `D_8` (20) — 13 gives only non-minuscule examples and does not say this.
* A **fourth uncovered type**, `b_1 ≥ 2`, occurs from `E_7` slot 21, `D_7` 21, `D_8` 22, `sl_10 ω_5` 24.
* `sl_8 ω_4` contains exactly one cyclic pure pair configuration (step 16) and none of the four types, which is why
  its closed piece is a meaningful test; but no stack beyond `sl_8 ω_4`, `D_6`, `E_6` is free of them.

These are occurrences of configurations, not of failures: whether the recursion fails at a given occurrence has
to be computed. In particular **"several pair choices" is not by itself a failure** (next paragraph).

**Test of the dividing line of the Status.** The same scan on all 108 words of 13's test set
(`R13_logs/scope_testwords_v2.log`): 10 *passing* words have two pair choices for one cycle (`213221332`,
`112211222`, `221122111`, `132213222`, `122112221`, `211221112`, `221322113`, `213221312`, `122132223`,
`1221122111`), so "no colour offers two pair choices for one cycle — this is what the passing cases have in
common" (Status) is **false**. What separates the 9 failing records from the 99 passing ones in this data is
sharper: every failing word has, at its failing step, two cyclic configurations with the same arc `(j,k)` whose
differing pairs have **colour `c(k)`, the same `b < j` and different `a`** (e.g. `(1,5)`/`(2,5)` below the arc `(6,9)`
in `112211221`) — i.e. two pairs that are *lower objects* of rule (3u), each `a` being an unaffected lower slot
for the other configuration; every passing word with choices has only choices with the same `a` and different `b`,
or of another colour. This is an observation on 108 words, offered as a lead for the missing rule (the
rule-H copies of the two configurations overlap), not as a theorem (`scope_testwords_v3.log`: all 9 failing records
have such a choice at the failing step; none of the 99 passing records has one). In minuscule stacks
(`scope_minuscule_v3.log`, ≤ 6 further pairs) choices of exactly this kind first occur at **`D_7` slot 20, `E_7`
slot 21, `D_8` slot 24, `sl_10 ω_5` slot 25**, and not at all in `sl_8 ω_4`, `sl_9 ω_4`, `D_6`, `E_6` (all choices
in `sl_9 ω_4` have the other colour).

---

## E. What is proved, what is computed, what the checks establish (question 2)

* **Proved:** only consequences of earlier tiers — Lemma 4.11 (the objects), Theorem 13(c) + induction (exact
  division at every step ⇒ `d_m² = 0`). Not mentioned by 13 but equally formal: by construction the one-step maps
  compose to a triangular `G : C_Φ → (C, d_m)` with diagonal `ζ_I = ∏_{k∈I}∏_{a∈Same_k}(x_a − x_k)`, a product of
  distinct same-colour differences, so by Theorem 23 (06 §9, R06) `G` is an isomorphism after localising at `Δ`
  and `(C, d_m)` has the homology of Theorem 23 over `R′[Δ^{−1}]`. Nothing is proved over `R` (C9).
* **Computed, not proved:** exactness of the division, at every step, case by case. There is no argument for it
  anywhere in 13 — not even at the first cyclic step, where it is Conjecture T. The text calls it "the claim
  (tested)", which is right; PROOFS.md lists it under conjectures ("computed, not proved, not refereed; false as
  stated"), also right.
* **Differential vs envelope.** The text does make the first distinction correctly: "exactness at every step
  alone already implies `d_m² = 0` … so the `d² = 0` checks below are a consistency check of the implementation"
  (§6). It does **not** say what would make `d_m` *the* envelope (the right homotopy type over `R`). What the
  checks establish, by kind of run:
  - whole cubes with a stored reference (28 + 67 words): exact, `d² = 0`, and equal to 08's stored `N_T^mon`
    modulo 08's kernel — i.e. `d_m` is a member of 08's solution family. That family is "unique up to its
    kernel", and 08's kernel vectors are of the form `[h, δ₀]` (first-order gauge directions); that every member
    of the family is isomorphic to every other (that the kernel integrates to gauge transformations) is not
    proved anywhere; at length ≤ 8 the kernel is 0 or the single pair-4-cycle gauge of 08 Prop. 1.4, which *is* a
    gauge;
  - whole cubes without reference (2 length-9 words, 2 length-10 words): exact, `d² = 0`, and the shape test
    "no non-tree term of `r`-degree ≤ 2, monotone" (`nt_family_check`) — membership in 08's family by
    definition, no comparison;
  - pieces: exactness and `d² = 0` at the sources of the piece only; for the capped pieces of §4.3 (not closed)
    not even that is a statement about a subcomplex.
  So the checks establish "**a** differential, in 08's normal-form family, with a triangular comparison map from
  `C_Φ`", not "the envelope". Whether 08's family represents the stable envelope over `R` is the uniqueness
  question C2 (computed for 7 cycle-free minuscule words, open for cyclic ones) — 13 should say this in one
  sentence where it states its claim (§6) and in the Status.

---

## F. Repairs for a fixer (in order of importance)

1. **Def. 2.5′ (5), §6, §5 and the PROOFS.md entry:** add the condition of the code — transport a non-tree,
   non-involution term of `d_{k−1}(V → K)` only if **`s ∉ K`** (`13_lib.T_other_row`, line 633) — or state
   whichever criterion is meant (`τ(s) = s` also passes on `112211212`); say that without it `112211212`,
   `132213221` and the length-8 words `11221122`, `13221322`, `22112211` fail (§C.1). Re-run nothing else: with it the own implementation
   agrees with the code everywhere tested.
2. **Def. 2.5′:** write out `κ_V(τ)` for a non-involution `τ` (`13_lib.T_delta`: delete the entry of `s` from
   `(τ(x))_{x∈V↑}` with `(−1)^{#entries to its right}`, times the sign sorting the rest), and say that `V` is the
   vertex of the cube of `w` with the spectators (so that `h_k` carries no spectator sign).
3. **Def. 2.4:** replace "change the canonical order minimally … all other links keeping their order" by the
   algorithm (`_reordered`: greedy linear extension of "every other link keeps its canonical relative order" +
   "`y` before `x`" (R) / "`x` before `y`" (L), canonical order as tie-break), or by "`y` immediately before `x`,
   fewest inverted pairs" (equivalent on everything tested); give the example `22132213`, link `(2,5)`–arc,
   side R, order `(1,6), arc, (2,5), (3,7)`; say that `E_Q` is dropped when no such order exists or `x, y` do not
   cross exactly twice (stat "unsupported: kiss not realisable").
4. **One statement of `h_k`.** Delete or correct the "uniformly" display at the end of Def. 2.5′ and the display
   of §5; in §6 say explicitly that the tree part is 11's transport row over *all* forests (cyclic components
   included) and that only the (5)-terms are restricted to non-cyclic components; say "cyclic" = `b_1 = 1` (the
   code's `max_b1 = 1`) or make the code exclude all cyclic components.
5. **Def. 2.3:** "for a tree `Q` the canonical drawing is the transport term" → "is a word of the same
   permutation (as elements they can differ: `112211212`, `I = {5,7,8,9}`, `Q = {(3,9),(1,8),(2,5),(4,7)}`)".
6. **Def. 2.5′, the `[computed]` claim `T(tree terms) = ` transport row:** replace by the two-line proof from 11's
   Remark after Lemma 4.5′ (valid for every tree term with the tree-formula coefficient).
7. **§4.1:** "69 of 72 pass … equal to 08's stored `N_T^mon` modulo its kernel" → 67 compared, 2 (`122112221`,
   `211221112`) without stored reference, family test only.
8. **§4.3, §7, RESUME NOTES, PROOFS.md:** "the whole `sl_8 ω_4` poset" → "a closed piece of 138 of the 2¹⁶
   vertices, generated by the tops of the unblocked cyclic configurations with ≤ 3 further pairs"; "whole poset"
   for `E_6`, `D_6`, `E_7` → "capped piece (not closed)"; note that the 89 pieces contain duplicates.
9. **§6 and Status:** add what the checks establish (a member of 08's `N_T^mon` family; with Theorems 13(b),(c), 23 an
   isomorphism with `C_Φ` after localisation) and what they do not (the integral homotopy type; C2, C9).
10. **§4.4 / Status:** add the minuscule scope of §D below (which failure types occur in minuscule stacks, first
    steps), and the test of the proposed dividing line (§D); add the `D_6` failures as unexplained (not type (2)),
    and mention the two-cycle configurations (`b_1 ≥ 2`) as a fourth uncovered type.
