# 31 — The quadratic relations of the basic algebra and the differential of the cup's minimal resolution

## RESUME NOTES (keep at the top; saved after every finished stage)

*Started 2026-12-01 09:10.*
* **Done:** reading (26 §§0, 4, 7.1, 9, 12′; 30 §0; 24 §§0, 3.4, 4; 21 §4; 23 §§5, 11, 14.3, 16, 18.4–18.7).
  **Stage 1 done (written up about 09:40), §1 below.** All products of 2-paths exist for the seven cases (below); relation analysis
  `31_rel.py` and differential statistics `31_dstats.py` run on all seven; P31.1 and P31.2 tested (all held).
* **Data found (not recomputed):** the products of all 2-paths over the Laurent ring written by `26_koszul4.py` still exist in
  the scratchpad (`SCRATCH/koszul4_parts/{D4_w1_part_*_of_2, A5_w3_part_*_of_3, D5_w5_part_*_of_6}.pkl`, SCRATCH =
  `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`).
  These are exactly the products behind the stored files `kosz26L_D4_w1`, `kosz26L_A5_w3`, `kosz26L_D5_w5`. The other four
  cases were computed here (`checks/31_batch_prod.sh` → `31_prod.py` = 26_koszul4 with its part directory redirected to
  `SCRATCH/31_parts`; logs `checks/31_logs/prod_*.log`; 7 s – 2 min each, ≤ 1.05 GB). Every component of every stored
  complex is a rational multiple of the arrow in these files (`31_dstats.py`: 0 exceptions in all seven), so the arrows are
  the ones of the stored complexes.
* **Stage 2 batch done** (`checks/31_batch_stage2.sh`, 09:28–09:36): `31_cubic.py` on all seven cases, then
  `26_numkoszul.py D5_w5` (read-only use); logs `checks/31_logs/cubic_*.log`, `numkoszul_D5_w5.log`.
* **Predictions P31.1 written 2026-12-01 at about 09:24–09:25 (clock times reconstructed from the log time stamps; the
  times first written here, "09:31" etc., were wrong), after the D_5 ω_5 relation analysis had finished (09:24:27) but
  before its log `31_logs/rel_D5_w5.log` was opened.** Found on sl_4 ω_2, sl_5 ω_2, D_4 ω_1 (and seen, so *not* blind, on D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3, whose analysis ran in the same batch before D_5 ω_5); D_5 ω_5 is the blind test:
  (a) *shape rule*: for every pair `T ≠ V` joined by `k` 2-paths, `b := dim B_2(T,V) ∈ {0, 1, k−1, k}`; `b = 0`: all paths
  zero; `b = 1`: all paths non-zero and pairwise proportional; `b = k − 1 ≥ 2`: exactly one relation, all `k` coefficients
  non-zero; `b = k`: no relation. In particular a zero 2-path never shares its pair with a non-zero one.
  (b) *coefficients*: with the canonical arrows (first klrw basis braid, 26 §4) every ratio in a proportional block is `±1`,
  and the single relation of a `b = k − 1` block has all coefficients `±1`.
  (c) *parameters*: every such ratio over the Laurent ring is `±1` times a Laurent monomial.
  (d) *diagonal*: at every whole type the run-symmetric degree-2 dot elements lie in the span of the 2-cycles; where the
  2-cycles lie in `Λ_2 g_T`, their weight is the same from both ends (`w_{TU} = w_{UT}`).
  (e) *diagonal coefficients*: the echelon kernel bases of the 2-cycle relations have coefficients in `{±1, ±2, ±1/2}`.
  **Outcome (log read about 09:26): (a)–(e) all hold for D_5 ω_5** (§1.2).
* **Predictions P31.2 written at about 09:25, before `31_dstats.py` was run on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5**
  (that batch started 09:25:10)
  (found on sl_4 ω_2, sl_5 ω_2, D_4 ω_1): (a) every type occurs in the resolution and every arrow occurs as a component of
  `d`; (b) *faithfulness*: at every pair `(T, V)` the relations forced by `d² = 0` span all of `R(T, V)` (the resolution of
  `L` sees every quadratic relation of `B`); (c) the component scalars in the stored (echelon) bases are not all `±1`
  (they are basis-dependent: sl_5 ω_2 has 2 and 3, D_4 ω_1 has 2, 1/2, 4).
  **Outcome: (a), (b), (c) hold in all four** (§1.4).
* **Predictions P31.3 written at about 09:46, before `31_signs.py` was run on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5**
  (`31_logs/signs_test.log`, 09:48)
  (found on sl_4 ω_2, sl_5 ω_2, D_4 ω_1, `31_logs/signs_small.log`): GF(2) sign normalisations of the off-diagonal
  relations by a choice of arrow signs: (a) **SQ−** — all 2-path squares of `B` anticommute — is solvable; (b) **CIR+** — every
  circuit relation is `Σ p_i = 0` — is solvable; (c) **KOS = SQ− ∧ CIR+** (equivalently: in `B^!` every block with
  one-dimensional `B^!_2` has all ratios `+1`) is **not** solvable; (d) **SQ+** (all squares of `B` commute) is solvable for
  sl_6 ω_2 and not solvable for D_5 ω_1 and D_5 ω_5 (no prediction for sl_6 ω_3).
  **Outcome: (a), (b) FAILED for sl_6 ω_3 and D_5 ω_5 (held for D_5 ω_1, sl_6 ω_2); (c) held; (d) FAILED for sl_6 ω_2,
  held for D_5 ω_1, D_5 ω_5** (§3.2).
* **Stages 3–4 written (§§3–4) at about 09:55; still running at that time:** (i) `31_signsolve.py A3_w2 --maxbits 10
  --cap 16 --rounds 12` (log `31_logs/signsolve_A3_w2.log`; an earlier version with too small a gauge group was stopped,
  log `…_v1_stopped_gauge_fix.log`); (ii) `sh checks/31_batch_gen3.sh` (exact 3-path products for D_5 ω_1, sl_6 ω_2;
  a first version without cache clearing was killed at 6 GB, logs `gen3_*_v1_*.log`). Their results go into §3.3′ and §2.2.
* **Finding (10:00): in sl_4 ω_2 the degree-3 numbers determine the signs** (`31_logs/signsolve_A3_w2.log`; §3.3′).
  **Prediction P31.4 written at about 10:01, before `31_signsolve.py` was run on D_4 ω_1 (and then sl_5 ω_2), found on
  sl_4 ω_2 only:** (a) for every pair `(T, W)` the set of sign assignments of the bits it involves with `dim A_3(T,W) =
  [q^3]C′_{TW}` is a linear subspace of `GF(2)^{bits}`; (b) the solution space `X` of all these conditions equals the image
  of the arrow-sign changes that preserve every diagonal relation space (excess dimension 0): **the off-diagonal signs are
  determined, up to isomorphism, by `C′` up to `q^3` and the diagonal relations.**
* **Prediction P31.5 written at about 10:12, before any sign enumeration on the triple-colour cases:** P31.4(a) holds in
  sl_6 ω_3 and D_5 ω_5 on a random sample of 2000 pairs `(T, W)` with at most 10 sign bits each (`31_signsolve.py CASE
  --sample 2000`): every admissible set is a linear subspace.
* **To resume:** if `SCRATCH/31_parts/*` is missing, rerun `sh checks/31_batch_prod.sh` (≈ 6 min, ≤ 1.1 GB per job);
  if `SCRATCH/koszul4_parts` is missing, rerun `26_koszul4.py CASE --part k M` for D4_w1 (M = 2), A5_w3 (3), D5_w5 (6)
  with its PARTDIR redirected (as 31_prod.py does) — about 1.5 h and 6 GB for D5_w5. Then `sh checks/31_batch_rel.sh`
  (≈ 2 min), `sh checks/31_batch_dstats.sh` (≈ 3 min), `sh checks/31_batch_stage2.sh`. Note: the watchdog *appends* to a
  log; where a log holds several runs, the last block is the one reported.

## 0. Summary

* **Answer: partly.** A rule for the *shape* of the quadratic relations survived a blind test: for `T ≠ V`, with `k` the
  number of 2-paths and `b = [q^2]C′_{TV}`, always `b ∈ {0, 1, k−1, k}` — all paths zero, all proportional, one relation
  on all `k` paths, or none — and every coefficient is `±1` with the canonical arrows (Conjecture 31.3; 7 cases, blind on
  D_5 ω_5). So off the diagonal `R` is the canonical-basis Gram matrix plus signs.
* **The signs and the diagonal relations (among the 2-cycles at a type) have no rule.** The natural sign normalisations
  that hold when every colour occurs at most twice (all squares anticommute; all circuits are `Σ p_i = 0`) **fail** for
  sl_6 ω_3 and D_5 ω_5; `B^!` is never "commutative". Every single sign error is detected by the degree-3 Cartan numbers
  (§3.3); whether these numbers determine the signs globally is §3.3′.
* **The resolution of `L` sees all of `R`** (faithfulness at every pair, 7 cases) and uses every type and every arrow, so `d`
  and `R` determine each other; there is no smaller sub-problem.
* **Koszulity:** open in the literature; necessary conditions hold everywhere computed (numerical Koszulity of all columns,
  now also D_5 ω_5; `dim A_3 = [q^3]C′` at every pair; `B_3 = B_1^3` exactly in five cases).
* **Literature on the dual side:** explicit quadratic presentations exist only in the hypertoric case (BLPW: cube quiver,
  commuting squares); Webster's Koszul duality identifies `B^!` with a Higgs category O without a presentation.
* **Savings:** 10–16 % of the KLRW products are unnecessary given the shape rule; about 80 % would be if the signs follow
  from the Cartan numbers; the idempotents and arrows at the thresholds are untouched by these findings.

Notation as in 26 §7.1: `B = End_A(⊕_T P′_T)^{op}`, `V = B_1` (arrows; `dim B_1(T,U) = [q^1]C′_{TU} ≤ 1`, so one canonical
arrow `α_{TU} = g_Tψ_wg_U` per arrow pair, 26 §4), `R = ker(V ⊗_{B_0} V → B_2)`, `R(T,V)` its part in the span of the 2-paths
`T → U → V`. "Canonical arrows" = the arrows of `26_koszul4.py` (first klrw basis braid of degree `1 + o_T − o_U` with a
non-zero sandwich); these are the arrows of all seven stored complexes. All statements of §1 are **[computed]**, exact over
`ℚ` at parameters 1 and checked over `ℚ[params^{±1}]` where stated, in the seven cases sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_5 ω_1,
sl_6 ω_2, sl_6 ω_3, D_5 ω_5 (`checks/31_rel.py`, `checks/31_dstats.py`; data `checks/31_data/rel_*.json`, `dstats_*.json`;
logs `checks/31_logs/rel_*.log`, `dstats_*.log`), unless labelled otherwise.

## 1. Stage 1 — what `R` looks like

### 1.1 Numbers

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| types (whole + complements) | 34 | 143 | 124 | 449 | 561 | 1003 + 117 | 1554 + 76 |
| arrows | 180 | 1126 | 948 | 4412 | 5766 | 13 772 | 21 354 |
| 2-paths | 980 | 9196 | 7526 | 45 528 | 62 158 | 180 352 | 306 628 |
| pairs `T ≠ V` / `T = V` joined by 2-paths | 380 / 34 | 3816 / 143 | 3090 / 124 | 19 620 / 449 | 27 064 / 561 | 78 664 / 1120 | 136 590 / 1630 |
| `dim R` (= 2-paths − `Σ dim B_2`) | 425 | 4364 | 3565 | 22 376 | 30 749 | 91 150 | 161 005 |
| of which off-diagonal: zero paths (monomial) | 52 | 664 | 500 | 3294 | 4950 | 17 802 | 38 132 |
| binomial (`p_b = σp_a`) | 244 | 2756 | 2320 | 15 456 | 20 560 | 57 780 | 98 226 |
| one relation on `k ≥ 3` paths (circuit), by `k` | 88 (3) | 584 (3), 110 (4) | 488 (3), 64 (4) | 2568, 88, 160 (3, 4, 5) | 3592, 112, 312 (3, 4, 5) | 8004, 3448, 732, 108 (3–6) | 12 660, 4682, 2260, 292 (3–6) |
| diagonal relations (among 2-cycles `T → U → T`) | 41 | 250 | 193 | 810 | 1223 | 3276 | 4753 |
| binomial ratios `σ = +1 / −1` | 210 / 34 | 2238 / 518 | 1868 / 452 | 12 734 / 2722 | 17 054 / 3506 | 41 836 / 15 944 | 69 496 / 28 730 |
| coefficients of the circuits | all `±1` | all `±1` | all `±1` | all `±1` | all `±1` | all `±1` | all `±1` |
| diagonal relations, echelon-basis coefficients `|c|` | 1 | 1 | 1, 2, ½ | 1, 2, ½ | 1, 2 (once) | 1, 2, ½ | 1, 2, ½ |

(`dim R` and `Σ dim B_2` agree with 21 §4.2′, 26 §4, §9.1 in every case: 425/555, 4364/4832, 3565/3961, 22 376/23 152,
30 749/31 409, 91 150/89 202, 161 005/145 623.)

### 1.2 The off-diagonal blocks: four shapes, determined by the Cartan matrix

For `T ≠ V` let `k` be the number of 2-paths `T → U → V` (`k = Σ_U [q^1]C′_{TU}[q^1]C′_{UV}`) and `b = dim B_2(T,V) = [q^2]C′_{TV}`
(26 §4: the 2-paths span `B_2`). Every pair in all seven cases has one of the following shapes, with these counts
(sl_4 ω_2 / sl_5 ω_2 / D_4 ω_1 / D_5 ω_1 / sl_6 ω_2 / sl_6 ω_3 / D_5 ω_5):

| shape | condition | relations | pairs |
|---|---|---|---|
| (Z) all paths zero | `b = 0` | `k` monomial | `k = 1`: 52 / 664 / 500 / 3294 / 4950 / 17 370 / 36 964; `k = 2`: 0 / 0 / 0 / 0 / 0 / 216 / 584 |
| (P) all paths non-zero and pairwise proportional | `b = 1` | `k − 1` binomial, `p_i = σ_ip_1`, `σ_i = ±1` | `k = 1`: 68 / 418 / 230 / 778 / 1938 / 7614 / 9688; `k = 2`: 100 / 1324 / 1296 / 10 008 / 11 760 / 26 740 / 44 682; `k = 3`: 72 / 716 / 512 / 2724 / 4400 / 12 140 / 21 138; `k = 4`: — / — / — / — / — / 2008 / 3276; `k = 5`: — / — / — / — / — / 184 / 360 |
| (C) one relation, on all `k` paths | `b = k − 1 ≥ 2` | one, `Σ c_ip_i = 0`, all `c_i = ±1` | `k = 3`: 88 / 584 / 488 / 2568 / 3592 / 8004 / 12 660; `k = 4`: — / 110 / 64 / 88 / 112 / 3448 / 4682; `k = 5`: — / — / — / 160 / 312 / 732 / 2260; `k = 6`: — / — / — / — / — / 108 / 292 |
| (F) free | `b = k ≥ 2` | none | `k = 2`: only sl_6 ω_3 (100); `k = 3`: only D_5 ω_5 (4) |

**Observation 31.1 [computed, 7 cases; blind test P31.1(a), (b) passed on D_5 ω_5].** For `T ≠ V`, `b ∈ {0, 1, k − 1, k}`,
and the shape is determined by `(k, b)`, i.e. by `C′` up to `q^2`: (Z) iff `b = 0`, (P) iff `b = 1`, (C) iff `b = k − 1 ≥ 2`,
(F) iff `b = k`. In particular **a 2-path is zero iff `[q^2]C′_{TV} = 0`** (never a zero path next to a non-zero one), and
**`min(dim B_2(T,V), dim R(T,V)) ≤ 1` for every `T ≠ V`** — equivalently, since `dim B^!_2(T,V) = dim R(T,V)`, at every
off-diagonal pair one of `B_2`, `B^!_2` is at most one-dimensional. With the canonical arrows every off-diagonal relation
has coefficients `±1`: **the off-diagonal part of `R` is determined by `C′` (up to `q^2`) together with one sign per
binomial and one sign vector per circuit.** Under quadratic duality the shapes are exchanged as (Z) ↔ `k = 1` (P),
(P) ↔ (C) (a block of `k` proportional paths of `B` is a block with one `k`-term relation of `B^!`, and conversely), (F) ↔
(Z); the sign of a square flips (`p_2 = σp_1` in `B` ⟺ `p_2^∨ = −σ^{−1}p_1^∨` in `B^!`, the Koszul sign).

**What `R` does *not* contain.** No relation between two independent non-zero paths with a third (no rank-2 block among
three paths outside (C)), no relation with coefficient other than `±1` off the diagonal, no relation of more than six
terms. Nothing in the data distinguishes the triple-colour cases (sl_6 ω_3, D_5 ω_5, with complement types) structurally
from the others; they only have more and larger blocks (P with `k = 4, 5`, C with `k = 6`, Z and F with `k ≥ 2`).

### 1.3 Parameters, duality, the diagonal

* **Parameters [computed; argument].** Every ratio of proportional products over `ℚ[params^{±1}]` is `±1` times a Laurent
  monomial (0 exceptions among all 197 342 binomials of the seven cases). This is what homogeneity forces: the arrows are
  homogeneous for klrw's multigrading (checked by 26_koszul4), the parameter degrees are linearly independent in the
  multigrading group (R21b, checked there for sl_4 ω_2), so every coefficient of a homogeneous element on a basis key is a
  rational multiple of a single monomial, and two homogeneous elements in the same line differ by `±` a monomial of the
  difference of their multidegrees. **So the parameters carry no information about `R`**: at any non-zero parameter point the
  relations are those at parameters 1, rescaled by monomials fixed by the multidegrees (the same mechanism as 23 Lemma 18.3
  for the components of `d`). The statement over the Laurent ring is checked for the binomials only; for the circuits and
  the diagonal it follows from the same homogeneity argument (each circuit is a connected set of paths sharing basis keys).
* **Duality `⋆` and diagram automorphisms.** Not tested separately: the counts above are invariant under `⋆` trivially
  (26 Prop. 26.13: every type is `⋆`-fixed, so `⋆` acts on the quiver as an anti-automorphism `α_{TU} ↦ α_{UT}` up to scalar,
  and it maps `R(T,V)` to `R(V,T)` with the same shape); the sign data were not compared under `⋆` or under the diagram
  automorphisms of `A_n`, `D_n` (the type labels of the stored files are not equivariant, so this needs a matching of types;
  not done).
* **Diagonal blocks (`T = V`).** Here the shapes are not of the four kinds above. With `n` = rank of `g` and
  `z_c = Σ (dots of colour c)` (central, degree 2), `Λ_2g_T = span{z_cg_T} ⊆ B_2(T,T)` has dimension `n` (`A` is free over the
  symmetric dot polynomials, 23 Lemma 18.5), and:
  * `B_2(T,T) = Λ_2g_T` only at 12 / 28 / 24 / 48 / 60 / 48 / 60 types; at every other type `dim B_2(T,T) > n`;
  * **at every whole type the run-symmetric degree-2 dot elements (one per run of `s_T`) lie in the span of the 2-cycles**
    (P31.1(d)), with equality at 19 / 66 / 53 / 143 / 192 / 285 / 519 types; at the others `B_2(T,T)` also contains degree-2
    braid elements (e.g. D_4 ω_1, `T = W1 W1 1 1 2 3 4 2`: the braid `ψ_3ψ_5ψ_6ψ_7ψ_6ψ_5` with a dot appears in the 2-cycles);
  * where both 2-cycles of an arrow pair lie in `Λ_2`, `α_{TU}α_{UT} = F(z)g_T` and `α_{UT}α_{TU} = F(z)g_U` with the **same**
    `F ∈ Λ_2` (0 exceptions; **Lemma 31.2** below proves this);
  * the relations among the 2-cycles have echelon (= fundamental-circuit) coefficients `±1` in type A ω_2 and in sl_4 ω_2,
    and `±1, ±2, ±1/2` in type D and in sl_6 ω_3 (one `2` in sl_6 ω_2). A coefficient `2` is a circuit coefficient, hence not
    an artefact of the basis; whether an arrow rescaling removes it was not tested.

**Lemma 31.2 [proved].** If `α_{TU}α_{UT} = F(z)g_T` and `α_{UT}α_{TU} = F′(z)g_U` with `F, F′` in the degree-2 symmetric dot
polynomials `Λ_2`, then `F = F′`. *Proof.* `F(z)` is central, so `F(z)α_{TU} = α_{TU}α_{UT}α_{TU} = α_{TU}F′(z)`, i.e.
`(F − F′)(z)α_{TU} = 0`. `g_TAg_U` is a direct summand of `e_sAe_t`, which is free over `Λ` (basis theorem: `A` is free over the
full dot polynomial ring, which is free over its subring of colour-symmetric polynomials), so it is a projective, hence free,
graded `Λ`-module, and torsion-free; `α_{TU} ≠ 0` forces `F = F′`. ∎

### 1.4 What the resolution of `L` uses

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| summands / components of `d` | 100 / 432 | 692 / 4847 | 554 / 3888 | 2854 / 27 217 | 4273 / 43 054 | 12 366 / 170 887 | 20 108 / 318 706 |
| types occurring | 34/34 | 143/143 | 124/124 | 449/449 | 561/561 | 1120/1120 | 1630/1630 |
| arrows occurring in `d` | 180/180 | 1126/1126 | 948/948 | 4412/4412 | 5766/5766 | 13 772/13 772 | 21 354/21 354 |
| components = `c·α`, `|c| = 1` | 432 (all) | 4790 | 3724 | 24 905 | 41 948 | 167 658 | 285 169 |
| other `|c|` | — | 2, 3 | 2, ½, 4 | 2, ½, 4 | 2, 3, 4, 5, 9 | 2, 3, 4 | 2, ½, 3, 5, 3/2, 4, 6, 1/6, 1/12, … |
| pairs at which `d² = 0` forces all of `R(T,V)` | all 340 with `R ≠ 0` | all 3531 | all 2976 | all 19 281 | all 25 672 | all 72 050 | all 128 512 |

* **The resolution uses the whole quiver**: every type and every arrow occurs (P31.2(a); consistent with 21 §4.2's "every
  indecomposable projective of the block occurs").
* **Faithfulness [computed; P31.2(b), blind on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5].** For every pair `(T, V)` (diagonal
  included) the vectors `((C_{TU,h}C_{UV,h−1})_{ik})_U` (`C` = the scalar blocks of `d`), which lie in `R(T,V)` because `d² = 0`,
  span **all** of `R(T,V)`. Equivalently `B^!_2` acts faithfully on the cover column `B^!e_L = K_•e_c` (R23d found this for
  sl_4 ω_2 and D_4 ω_1). **So the differential and `R` determine each other**: no part of `R` is invisible to the resolution of
  `L`, and no restriction to a sub-quiver or to a subset of the relations can compute `d`. (`R` determines `d` by Theorem
  26.12; conversely `d` determines `R` by this faithfulness.)
* **Is `d` a signed sum over arrows?** Every component is `c·m·α_{TU}` (`m` the Laurent monomial; R26b's (s1)) — automatic, since
  `dim B_1(T,U) ≤ 1`. The scalars `c` are the matrix entries of the action of the dual arrows on `B^!e_L` in the chosen bases
  of the `K_h(T)`; they are basis-dependent, and in the stored (echelon) bases they are `±1` for 90–100 % of the components
  but not all (P31.2(c)). Precisely: **the content of `d` is the family of subspaces `K_h e_c ⊂ V^{⊗h}`, i.e. `R` and the
  Koszul recursion; with the off-diagonal part of `R` given by `C′` up to signs (Observation 31.1), what is not yet
  combinatorial is (i) the signs and (ii) the diagonal relations.** Stage 3 addresses (i).

## 2. Stage 2 — is `B` quadratic / Koszul, numerically?

### 2.1 Numerical Koszulity of every column [computed]

If `B` is Koszul, every simple `L_U` has a linear resolution and the `U`-th column of `C′(−t)^{−1}` is its Ext series, so
all entries lie in `ℤ_{≥0}[t]` (26 §3.5, `26_numkoszul.py`). 26 §3.5 found this in six cases; **D_5 ω_5 is new here**
(`26_numkoszul.py D5_w5`, read-only use; log `checks/31_logs/numkoszul_D5_w5.log`, 38 s, 2.4 GB): **no negative
coefficient among the `1630²` entries up to `t^{22}`; highest degree 20 = 2N; sum of all entries at `t = 1`: 25 436 072** (the
dimension of `B^!` if `B` is Koszul). So numerical Koszulity holds for every column in all seven cases.

*Reading through Theorem 30.1 [proved, given 30.1].* `C′_{TU} = ⟨b_T, b_U⟩` is the Gram matrix of the canonical basis for
the Hom form; hence `C′^{−1}` is the Gram matrix of the basis `{b^T}` dual to it for the same form, and **numerical
Koszulity is the statement `⟨b^T, b^U⟩(−t) ∈ ℤ_{≥0}[t]` for all `T, U`** — a positivity property of the dual basis, the
`B^!`-side analogue of 27's coefficient formula (which is the single column `U = cover`, where it is a theorem by 25 + 30).
I know no source that proves it for all columns.

### 2.2 Generation in degree 1 and relations in degree 2, through degree 3

* `B_2 = B_1·B_1` at every pair (26 §4, §9.1; reproduced by R26b) — all seven cases.
* **`dim A_3(T,W) = [q^3]C′_{TW}` at every pair `(T, W)` in all seven cases** [computed, exact; `checks/31_cubic.py`, logs
  `31_logs/cubic_*.log`, data `31_data/cubic_*.json`], where `A = T_{B_0}(V)/(R)` is the quadratic algebra of `B`:
  576 / 7894 / 6070 / 51 084 / 74 814 / 258 890 / 491 348 pairs (sl_4 ω_2 / sl_5 ω_2 / D_4 ω_1 / D_5 ω_1 / sl_6 ω_2 /
  sl_6 ω_3 / D_5 ω_5), `Σ[q^3]C′` = 1188 / 14 350 / 11 636 / 85 364 / 118 338 / 381 282 / 661 612; no pair has
  `[q^3]C′ ≠ 0` without a 3-path. Since `B` is a quotient of `A` in degree 3 iff `B_3 = B_1^3`, this says: at every pair,
  either `B_3 = B_1^3` and there is no cubic relation, or both fail by the same amount.
* **Exact, with KLRW products of all 3-paths** (`checks/31_gen3.py`; logs `31_logs/gen3_*.log`): `rank(V^{⊗3} → B_3)(T,W) =
  [q^3]C′_{TW}` at every pair of **sl_4 ω_2 (576 pairs, 5356 products), D_4 ω_1 (6070, 59 664), sl_5 ω_2 (7894, 75 006),
  D_5 ω_1 (51 084, 470 124; 714 s, 4.0 GB), sl_6 ω_2 (74 814, 669 184)**. With the previous item: **in these cases `B` coincides with its quadratic
  algebra `A` through degree 3** (generated in degree 1, no cubic relation). (Rank at parameters 1 ≤ generic rank ≤
  `dim B_3 = [q^3]C′`, so equality at parameters 1 suffices.)

### 2.3 What is established, and what is only necessary

* Established [computed]: in all seven cases, `B` is generated in degree 1 through degree 2, its relation space in degree 3
  has the size of `RV + VR`, and `C′(−t)^{−1}` is entrywise non-negative; in five cases (sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_5 ω_1, sl_6 ω_2), `B ≅ A` through degree 3 (not done for sl_6 ω_3,
  D_5 ω_5: 2.4 M and 4.4 M products with complement idempotents).
* All of these are **necessary** conditions for Koszulity (and for "quadratic"); none is sufficient. Quadratic algebras with
  `H_A(t)H_{A^!}(−t) = 1` that are not Koszul exist, and a finite check in degrees ≤ 3 says nothing about cubic relations in
  degree ≥ 4 or about `Ext^3` in internal degree 4.
* **Literature [lit, read: 24 §3.4 and Webster 1611.06541, the statements `thm:Koszul-duality`, `th:O-ff` (TeX source
  read for this front)]:** Koszulity of the cup's block is **open** — equivalent, by Webster 1409.4461 Thm. 2.19 (as recorded in
  24 §3.4, not re-read here), to the quasi-equivalence (K) `D^b(pO) → D_{pO}`, which no paper proves outside the hypertoric
  case. Theorem 30.1 does not change this: it gives positivity (a hypothesis of Koszulity) and identifies `C′` with the Gram
  matrix of the canonical basis, but Koszulity concerns `Ext` between *all* simples, while only the cup's resolution is
  known to be linear (25 Cor. 25.7). What 30.1 adds is the reformulation of §2.1: numerical Koszulity is a positivity
  statement about the dual canonical basis.
* For the resolution of `L` none of this is needed: Theorem 26.12 uses only linearity of the resolution of `L` (25), and
  21 Lemma 4.4 works for non-Koszul `B`.

## 3. Stage 3 — candidate rules, each tested as a prediction

### 3.1 Rule S (the shape rule) — survived a blind test

**Conjecture 31.3 (shape rule).** For every simply-laced minuscule pair and all types `T ≠ V`, with `k` = the number of
2-paths `T → U → V` and `b = [q^2]C′_{TV}`: `b ∈ {0, 1, k − 1, k}`, and `R(T,V)` is: all `k` paths (if `b = 0`); the `k − 1`
binomials `p_i − σ_ip_1` with all `p_i ≠ 0` (if `b = 1`); one relation `Σ c_ip_i` with all `c_i ≠ 0` (if `b = k − 1 ≥ 2`);
zero (if `b = k`). With the canonical arrows all `σ_i, c_i/c_1 ∈ {±1}`.

*Evidence:* found on sl_4 ω_2, sl_5 ω_2, D_4 ω_1; holds in D_5 ω_1, sl_6 ω_2, sl_6 ω_3 (seen before the prediction was
written, so not blind); **recorded as P31.1(a)–(c) before the D_5 ω_5 analysis and true there** (136 590 pairs, 306 628
paths; including the shapes P with `k = 4, 5`, C with `k = 6`, F with `k = 3` that do not occur in the finding cases).
*Status:* [conjecture]; [computed] in 7 cases. *What it gives:* `R` off the diagonal is fixed by `C′` up to `q^2` (a
quantum-group computation by Theorem 30.1) **and one sign per binomial / per circuit coefficient** — no other parameter.
*Why it might hold* (heuristic, not a proof): it is the statement that at every off-diagonal pair `B_2` or `B^!_2` is at most
one-dimensional; with `B^!_2(T,V) = Ext^2(L_T, L_V)` (if `B` is Koszul) and the arrows being single `Ext^1`-classes, both
are "multiplicity-free" phenomena of the kind the canonical basis has in minuscule weights. I have no argument.

### 3.2 Sign normalisations — found on the multiplicity-two cases, **FAILED on the triple-colour cases**

The sign data modulo the arrow gauge `α ↦ ±α` (GF(2) linear algebra, `checks/31_signs.py`, logs
`31_logs/signs_small.log` (finding), `31_logs/signs_test.log` (test); data `31_data/signs_*.json`). Rank of the gauge
action on all sign bits = `#arrows − #types` in every case (only the vertex gauge acts trivially), e.g. 146 = 180 − 34.

| hypothesis (in some gauge) | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | **D_5 ω_1** | **sl_6 ω_2** | **sl_6 ω_3** | **D_5 ω_5** |
|---|---|---|---|---|---|---|---|
| SQ−: every square of `B` anticommutes | yes | yes | yes | yes | yes | **no** (2189 inconsistent) | **no** (4927) |
| SQ+: every square commutes | yes | yes | no | no | **no** | no | no |
| CIR+: every circuit is `Σ p_i = 0` | yes | yes | yes | yes | yes | **no** (4812) | **no** (10 382) |
| KOS = SQ− ∧ CIR+ ("`B^!` commutative") | no | no | no | no | no | no | no |
| PAR+: every proportional block has all ratios `+1` | yes | no | no | no | no | no | no |

**P31.3 (written about 09:46, before the test runs): (a) SQ− solvable — held for D_5 ω_1, sl_6 ω_2, FAILED for sl_6 ω_3 and
D_5 ω_5; (b) CIR+ solvable — same pattern, FAILED for sl_6 ω_3, D_5 ω_5; (c) KOS not solvable — held in all four;
(d) SQ+ solvable for sl_6 ω_2 — FAILED; SQ+ not solvable for D_5 ω_1, D_5 ω_5 — held.** The failure of SQ− in the
triple-colour cases is not caused by the complement types: restricted to squares with four whole corners it is already
inconsistent (sl_6 ω_3: 19 660 squares, 599 inconsistent equations; D_5 ω_5: 37 666, 3530), while the squares touching a
complement are consistent by themselves (7080, 7016). (SQ+ on D_4 ω_1 fails as 23 §18.5 found with other arrows.) So the
hypertoric picture (BLPW 1010.2001: all squares of the cube quiver commute on both sides of the duality, after a sign twist)
**does not extend**: in `B`, squares can be made to anticommute only when every colour occurs at most twice, and `B^!`
cannot be made commutative in any of the seven cases.

### 3.3 Do the Cartan numbers see the signs?

**Local rigidity [computed; `checks/31_flip.py`, logs `31_logs/flip_*.log`].** Flip one sign bit of the true `R` (one `σ_i`
of a (P) block or one `c_i` of a (C) block), keep everything else: in sl_4 ω_2 (420 bits), sl_5 ω_2 (4254), D_4 ω_1 (3488)
**every single flip changes `dim A_3(T,W)` at some pair**, so it contradicts `dim A_3 = [q^3]C′` (§2.2), which the true `R`
satisfies. No single bit is gauge-trivial (every bit lies on a cycle of the bit/arrow incidence system). So the degree-3
Cartan numbers detect every *single* sign error.

**Global question (running, §3.3′ below when finished):** is the solution set `X ⊆ GF(2)^{bits}` of all degree-3
constraints `dim A_3(T,W) = [q^3]C′_{TW}` (diagonal relations kept as computed) equal to the gauge orbit of the true signs?
`checks/31_signsolve.py`: for each pair `(T, W)`, the set of admissible assignments of the bits it involves is enumerated
(exhaustively up to 10 bits, then on the projection of the current `X`); **every such set found so far is a linear subspace**
(so the constraints are GF(2)-linear, "holonomy" conditions), and `X` is their intersection; the gauge is the group of arrow
sign changes that preserve every diagonal relation space.

### 3.3′ The degree-3 numbers determine the signs — sl_4 ω_2 [computed; ranks in floating point, see below]

`checks/31_signsolve.py A3_w2 --maxbits 10 --cap 16` (log `31_logs/signsolve_A3_w2.log`, 109 s; data
`31_data/signsolve_A3_w2.json` with all equations). 420 sign bits; 576 pairs `(T, W)` at distance 3, of which 72 involve no
bit. Exhaustive enumeration for the 336 pairs with ≤ 10 bits, then (three rounds) enumeration of the projection of the
current solution space onto the bits of each remaining pair (all 168 decided; largest enumeration `2^16`).
* **Every admissible set is a linear subspace** (no exception among the 504 pairs with bits): the condition
  `dim A_3(T,W) = [q^3]C′_{TW}` is a system of GF(2)-linear "holonomy" equations on the signs.
* 948 equations of rank 358: **the solution space `X` has dimension 62 = the dimension of the image of the gauge** —
  the arrow-sign changes that preserve every diagonal relation space (a 96-dimensional group of arrow flips; the pair flips
  `α_{TU}, α_{UT} ↦ −α_{TU}, −α_{UT}` alone give 57; the extra 5 come from 2-cycles that split off in the matroid of the
  2-cycles at a type). The gauge image lies in `X`, as it must.
* **Hence in sl_4 ω_2: given the diagonal relations, any choice of signs satisfying the degree-3 Cartan numbers differs
  from the true one by an automorphism of the tensor algebra, so it gives an algebra isomorphic to `B` and the same minimal
  resolution.** The off-diagonal signs carry no information beyond `C′` up to `q^3`. (An earlier run with the pair-flip
  gauge only reported a spurious excess; it is kept as `…_v1_stopped_gauge_fix.log`.)
* *Exactness:* the enumeration computes `dim A_3` with floating-point ranks (`numpy.linalg.matrix_rank`) of matrices with
  entries `0, ±1, ±2, ±1/2` and at most ~60 columns; the true assignment, where the rank is known exactly from §2.2, was
  always admissible (asserted), and the first, slower version of the script (exact rational ranks; log
  `…_v1_stopped_gauge_fix.log`) produced identical first-pass counts for all 336 pairs with ≤ 10 bits and the same
  `dim X = 165` after the first pass.
* P31.4 (written before the run on D_4 ω_1, sl_5 ω_2): see RESUME NOTES; outcome in §3.3″.

### 3.4 The diagonal relations — no rule

What is established is in §1.3 (Lemma 31.2; the dots lie in `B_2(T,T)`; `B_2(T,T) ⊋ Λ_2g_T` at most types; circuit
coefficients `±1, ±2, ±1/2`). Two remarks that limit any rule: (1) the 2-cycles are not determined by `C′`: `C′` gives
`dim B_2(T,T)` and the number of 2-cycles, but not which combinations vanish (shapes like (6, 0, 6, 4) and (6, 0, 6, 5) —
6 pairwise non-proportional 2-cycles of rank 4 or 5 — occur side by side in sl_4 ω_2); (2) when both arrows of a pair are
single crossings of adjacent black colours `c, c′` between run-free states, the 2-cycle is the KLR quadratic term
`t_{cc′}x_i + t_{c′c}x_{i+1}` (and `u_kx_i` for a red crossing) — a linear form in the dots, as in the hypertoric case — but
most arrows are longer braids (between divided-power or complement idempotents), and then the 2-cycle has a braid part. No
closed description was attempted beyond this.

### 3.5 The dual side in the literature

* **Webster, *Koszul duality between Higgs and Coulomb categories O*, arXiv:1611.06541 [lit, read for this front: intro
  (Thm. A and the paragraph on presentations), `th:Steinberg`, `thm:Koszul-duality`; the TeX source in the scratchpad].**
  Presentations are given for the *Coulomb* side — the extended BFN category and the Steinberg category, i.e. the
  weighted KLR(W) algebra `A` itself, with `ψ`, dots, walls sent to fundamental classes / Euler classes (`th:Steinberg`) —
  and Koszul duality identifies the graded Coulomb category O with the principal block of the Higgs category `\tilde O_g^!`
  under (†) (`thm:Koszul-duality`). There is **no** presentation of the basic algebra `B` (the passage from `A` to its
  idempotent truncation `End(⊕P′_T)` is exactly the non-algorithmic step of the expert's remark) and none of `B^!` by
  quiver and relations: `B^!` is the endomorphism algebra of a projective generator of a category of D-modules.
* **Braden–Licata–Proudfoot–Webster, *Hypertoric category O*, arXiv:1010.2001 [lit, read: §"Quiver description of weight
  modules", the proposition on the deformed category O, the proof of Lemma `Akoszul`].** For hypertoric varieties (here:
  `sl_{n+1}` ω_1) the algebra is explicit: the path algebra `Q_n` of the `n`-cube quiver (vertices = sign vectors, arrows
  change one sign, **all squares commute**), the 2-cycles `θ_{α,i}` generating the centre, cut down by idempotents and by a
  linear subspace of the `θ`'s; `A` and `B` are quadratic dual "with length-one paths self-dual up to a sign that makes the
  commutation relations around each square dual on the two sides". In the language of §1.2: only shapes (Z), (P) with
  `k = 2` and (F) occur off the diagonal, and every 2-cycle is a linear form in the `θ`'s. The seven cases here have, in
  addition, (P) with `k ≥ 3`, (C) with `k = 3 … 6`, (P) with `k = 1`, non-linear diagonal parts, and (§3.2) squares that
  cannot all be made to commute. So the hypertoric presentation is the special case, not the pattern.
* **23's geometric model [conjecture; computed in sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (23 §§14.3, 16)]:** `B^!e_L ≅ ⊕_T IH(K_T)` with
  arrows acting by restriction / Gysin / μ-maps, and `R^⊥` = the geometric Yoneda relations. By the faithfulness of §1.4
  this model, if true, would give *all* of `R` from the geometry. It needs the components `K_T` of the GT zero fibre and
  their `IH` modules with the `Ext¹` action, which 23 has only partially beyond the small cases (23 §23.7: no threshold
  case has a full count), so it is not a shortcut at the thresholds.
* Not found (searched for in the sources above; no web search was made): any quadratic presentation of the Ext algebra of
  simple integral Gelfand–Tsetlin modules, or of the basic algebra of a non-cyclotomic KLRW block, outside the hypertoric
  case.

## 4. Stage 4 — what can be claimed

### 4.1 The structure of the differential

By Theorem 26.12 and faithfulness (§1.4), **the differential of the minimal resolution of `L` and the quadratic relations
`R` of `B` carry the same information**, and every type and every arrow is used. The data computed here split `R` into:

| part of `R` | determined by | status |
|---|---|---|
| which blocks `(T,V)`, `T ≠ V`, carry relations, how many, and their shape (zero / proportional / one circuit / free) | `C′` up to `q^2` (Theorem 30.1: Gram matrix of the canonical basis) | Conjecture 31.3; [computed] 7 cases, blind on D_5 ω_5 |
| the off-diagonal coefficients | one sign per binomial and per circuit coefficient (`±1`, canonical arrows) | [computed] 7 cases; no closed rule; the natural sign normalisations (§3.2) fail when a colour occurs three times |
| dependence on the parameters | Laurent monomials forced by the multidegrees | [computed] + homogeneity argument (§1.3) |
| diagonal relations (among the 2-cycles at a type) | not by `C′` | coefficients `±1, ±2, ±1/2`; no rule (§3.4) |

So **the answer to the question of the front is "partly"**: there is a rule for the *shape* of the quadratic relations,
in terms of the canonical-basis Gram matrix alone, which survived a test on a case not used to find it (D_5 ω_5, with
complement types and blocks of sizes not seen before); it fixes `R` up to signs off the diagonal. The signs and the
diagonal relations are genuinely case-dependent in the data, and every rule I tried for the signs that held in the
multiplicity-two cases failed in the two triple-colour cases.

### 4.2 Cost of the current method at the thresholds, and what the findings save

The current method (26 §5) needs, per case: the types with explicit idempotents (for the complement types: not built at any
threshold; D_6 ω_6's type list was only just completed by front 29), the arrow quiver (`[q^1]C′` on all `10^9–10^{10}` type
pairs), one KLRW product per 2-path (`~10^7` at 18 strands; at 10–11 strands 3–11 ms each and klrw's memory grows
per product), and the Koszul recursion. Fractions of the 2-path products in the computed cases:

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| 2-paths | 980 | 9196 | 7526 | 45 528 | 62 158 | 180 352 | 306 628 |
| not needed by Conj. 31.3 (zero paths, single-path blocks, free blocks) | 12 % | 12 % | 10 % | 9 % | 11 % | 14 % | 16 % |
| needed only for signs (blocks P with `k ≥ 2`, C) | 69 % | 76 % | 78 % | 81 % | 80 % | 78 % | 77 % |
| 2-cycles (diagonal; one per arrow) | 18 % | 12 % | 13 % | 10 % | 9 % | 8 % | 7 % |

* **Saved for certain (given Conjecture 31.3):** 10–16 % of the products, and every rank computation of the off-diagonal
  blocks (their rank is `[q^2]C′`).
* **Saved if the signs are determined by the degree-3 Cartan numbers** (§3.3; local rigidity holds in three cases, the
  global question is being computed): about 80 % of the products — only the 2-cycles (one product per arrow, ~7 % at D_5 ω_5)
  would be needed, plus `[q^3]C′` on pairs at distance ≤ 3 and GF(2) linear algebra.
* **Not saved by anything found here:** the types with explicit idempotents and the arrows. These are the real bottleneck at
  the thresholds (26 §5, §10.3; 29), and the shape rule needs only `C′` but the 2-cycles need the arrows as elements of `A`.
* **What the resolution of `L` cannot avoid:** all of `R` (faithfulness, §1.4). There is no smaller part of the quiver or
  of the relations that computes `d`.

## 5. Status

**Proved.** Lemma 31.2 (a 2-cycle that is central at both ends has the same weight from both ends). The reformulation of
numerical Koszulity through Theorem 30.1 (§2.1: `C′^{−1}` is the Gram matrix of the dual basis).

**Computed (exact over `ℚ`; scripts and logs named at each statement), seven cases sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_5 ω_1,
sl_6 ω_2, sl_6 ω_3, D_5 ω_5:**
* the full relation space `R`, block by block (§1.1); the four shapes (Z), (P), (C), (F), determined by `C′` up to `q^2`
  (Observation 31.1); all off-diagonal coefficients `±1` with the canonical arrows; parameters only through forced
  monomials (binomials checked over the Laurent ring);
* the diagonal blocks: dots ⊆ `B_2(T,T)`, `B_2(T,T) ⊋ Λ_2g_T` at most types, coefficients `±1, ±2, ±1/2`;
* the resolution uses every type and every arrow, and `d² = 0` forces all of `R` at every pair (faithfulness);
* numerical Koszulity of all columns (D_5 ω_5 new; the other six from 26 §3.5); `dim A_3 = [q^3]C′` at every pair;
  `B_3 = B_1^3` exactly (KLRW products of all 3-paths) in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2;
* sign normalisations (§3.2) and single-flip rigidity in degree 3 (§3.3).

**Predictions and their outcomes (all recorded before the test runs; times reconstructed from log stamps, see RESUME
NOTES).** P31.1 (shape rule, ±1 coefficients, parameters, diagonal facts) — **held** on the blind case D_5 ω_5. P31.2
(all types and arrows used; faithfulness; non-±1 scalars) — **held** on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5. P31.3 (sign
normalisations) — **failed in part**: SQ− and CIR+ fail for sl_6 ω_3 and D_5 ω_5, SQ+ fails for sl_6 ω_2.

**Conjectural.** Conjecture 31.3 (shape rule) for every minuscule pair. Whether the degree-3 numbers determine the signs
(§3.3, partly computed).

**Not done / not checked.** A rule for the signs or for the diagonal relations; the behaviour of the sign data under `⋆`
and under diagram automorphisms (needs a matching of types); `B_3 = B_1^3` exactly for sl_6 ω_3 and D_5 ω_5 (millions of
KLRW products with complement idempotents); Koszulity itself (open, §2.3); any threshold case (out of scope: building
threshold complexes); a second check of the scripts of this front by anyone else (not refereed).

**Files.** `checks/31_prod.py` (products, wrapper of 26_koszul4), `31_rel.py` (Stage 1 relations), `31_dstats.py`
(differential, faithfulness), `31_cubic.py` (degree-3 dimensions), `31_gen3.py` (exact 3-path products), `31_signs.py`
(sign normalisations), `31_flip.py` (single flips), `31_signsolve.py` (sign determination); batches `31_batch_*.sh`;
data `checks/31_data/{rel,dstats,cubic,gen3,signs,flip,signsolve}_*.json`; logs `checks/31_logs/`. Product files (large,
regenerable) in `SCRATCH/31_parts/` and `SCRATCH/koszul4_parts/` (outside the repository).
