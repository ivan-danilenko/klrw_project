# 10 — Normal forms for the gluing maps of the cup (I-) brane when colours repeat

## RESUME NOTES (keep up to date)

* **Finished:** reading; framework `checks/10_lib.py` (+ `10_nf.py` conditions, `10_batch.py` all
  steps of a case, `10_residual.py` residual gauge of a condition, `10_sym.py` the symmetry σ).
  Results §§2–4: at every non-unique step of `sl_4 ω_2` and `D_4 ω_1` dot-free is impossible
  (a rigid dotted term), strand-monotone exists and leaves a small residual family
  (1; D_4: 2, 4, 1, 5); σ = mirror∘transpose is an exact symmetry (ratios ±1) on every envelope and
  on every component fixed by the unique steps.
* **Doing now:** the residual monotone gauge (D_4 steps 2, 6, 7: logs `residual_D4_s*.log`); a
  chain-order condition that fixes it; then the rule.
* **Next:** rule in the normal form (sl_4 steps 1/5); σ-compatibility of the normal form;
  sl_5 ω_2; higher components; Status.
* **Intermediate results:** `checks/10_logs/` (explore_*, nf_*, batch_*, residual_*),
  `checks/10_data/batch_*_mono.json` (monotone particular representatives per step).

## 1. Set-up (framework)

`checks/10_lib.py`: `Case(case)` builds the polynomial (non-inverted) algebra over ℚ, the
envelopes and the shifts exactly as `glue/glue_poly.py` (envelope `S_k` rescaled by the unit
monomial of `glue_analyze.nonneg_rescaling`); `Glued` = iterated cone with provenance; `Step(case,
k, glued)` = the spaces

* `M` = graded maps `S_k[shift] → C_{<k}` of homological degree 0, coordinates
  `(target envelope, target vertex, source vertex, klrw basis braid, parameter monomial, dot monomial)`;
* `H` = graded maps `S_k[shift] → C_{<k}[−1]` (homotopies), same kind of coordinates;
* `Dn : M → M'` (`Z = ker Dn` = chain maps), `Dp : H → M` (`B = im Dp` = null-homotopic maps).

Dimensions reproduce `GLUING.md` §3 (sl_4 ω_2: 7/6, 1/0, 1/0, 1/0, 7/6; D_4: 173/172, 59/58, 1/0,
1/0, 1/0, 33/32, 228/227). sl_4 ω_2 runs in 4 s, D_4 ω_1 in 4 min (all steps).

Poset language as in `glue/poset_table.py`: each element is in state `A`, `BL` (in the ideal; left /
right of `W`), `BR`, `C` (not in the ideal; left / right of `W'`); `p:X>Y(q)` = the strand starting at
element `p` in state `X` ends at the position of element `q` in state `Y` (label exchange when `q ≠ p`).
A *component* is a pair (source vertex, target vertex); in a component several basis braids can
occur (e.g. two strands of equal colour crossed or not).

**Coordinate predicates** (`10_nf.py`): *dotted*; *strand-monotone* = no strand crosses a red strand
from right to left (regions `A < B < C` non-decreasing along every strand); *label-monotone* = the
state of every label is non-decreasing in `A < BL < BR < C`; *(V)* = every adjacent component is of
`ω_1` shape (i) `p: A→BR`, (ii) `p: BL→C`, (iii) `p: BL→BR` plus one other element one region right.

## 2. `sl_4 ω_2`, steps 1 and 5

Elements `p1:c2 < p2:c1, p3:c3 < p4:c2`; `S_0` = right stack `p1 p3 p2 p4` (p4 innermost), `S_1` =
`p1 | p3 p2 p4`; step 1 moves `p1`, step 5 moves `p4`.

**2.1 The homotopies** (`10_explore.py`, log `explore_A3w2_s1.log`). At step 1 the homotopy space
`H` has exactly 6 coordinates, all single exchange terms `p1 ↔ p4` (label exchange of the two
colour-2 elements) of order `r_2`:

| h | source | term | monomial |
|---|---|---|---|
| h0 | `p1=A p2=C p3=BR p4=BR` | `p1:A>BR(p4) p3:BR>C p4:BR>BR(p1)` | `r_2 t_21` |
| h1 | `p1=A p2=BR p3=C p4=BR` | `p1:A>BR(p4) p2:BR>C p4:BR>BR(p1)` | `r_2 t_23` |
| h2 | `p1=BL p2=BR p3=BR p4=BR` | `p1:BL>BR(p4) p2:BR>C p3:BR>C p4:BR>BR(p1)` | `r_2 u_2` |
| h3 | `p1=BL p2=C p3=BR p4=BR` | `p1:BL>C(p4) p3:BR>C p4:BR>BR(p1)` | `r_2 t_21` |
| h4 | `p1=BL p2=BR p3=C p4=BR` | `p1:BL>C(p4) p2:BR>C p4:BR>BR(p1)` | `r_2 t_23` |
| h5 | `p1=BL p2=BR p3=BR p4=C` | `p1:BL>BR(p4) p2:BR>C p3:BR>C p4:C>C(p1)` | `r_2 u_2` |

`Dp` is injective (B ≅ H, dim 6). Each homotopy is "an exchange pair (p1, p4) together with one
or two elements crossing a red strand to the right", with the factor `r_2 t_{2c}` of the tree
formula when the linking element has colour `c`, and `r_2 u_2` when the link is the red strand `W'`
(colour 2; the braid defect `r_k u_k` on `(k, W_k, k)`).

**2.2 Rigid terms.** 17 coordinates are untouched by `B` (same coefficient in every
representative): (ii) `p1: BL>C` with `−1` at all 8 sources; (i) `p1: A>BR` with `r_2²t_21t_23` at 6
sources; (iii) `p1:BL>BR p4:BR>C` with `r_2²t_21t_23` at 2 sources; and the **dotted**
`p1:BL>C(p4) p4:BR>BR(p1)`, `−r_2t_21t_23 x_{2,1}` at `p1=BL p2=C p3=C p4=BR`.

**2.3 Candidate conditions** (`10_nf.py`, logs `nf_A3w2_s1.log`, `nf_A3w2_s5.log`; identical
answers at step 5):

| condition | step 1 | step 5 |
|---|---|---|
| (a) dot-free | **none** (rigid dotted term) | none |
| (b1) strand-monotone | exists, **1-dim** family | exists, 1-dim |
| (b2) label-monotone | none | none |
| no label exchange | none | none |
| (V) ω_1-shape components | none | none |
| r-degree ≤ 2 | exists, 6-dim (no condition) | 6-dim |
| r-degree ≤ 1 | none | none |

*Dots are unavoidable, independently of the basis.* The rigid dotted coordinate has `r`-degree 1;
any other basis of reduced braids with dots at either end agrees with the klrw basis modulo `r`
(dots slide modulo `r`), so the `r¹`-part of that component has a dot on the strand of `p1` in every
basis. (Remark: the rigid dotted term and the rigid `r²` term of the same component combine into a
single term with the dot at the *top* of the strand; still dotted.)

**2.4 The residual monotone gauge** (`10_residual.py`). The monotone family at step 1 is
`v_λ = v_0 + λ·(d k + k d)` with `k = h2 − h5`: the exchange `p1 ↔ p4` with *both* linkers `p2, p3`
crossing `W'`, coefficient `r_2u_2`, summed over the state of `p4`. Its image trades the two
`(iii)` moves: at the sources `p1=BL, p2=p3=BR` it changes
`U_2 = [p1:BL>BR p2:BR>C]`, `U_3 = [p1:BL>BR p3:BR>C]` (uncrossed, `r_2²t_23u_2`, `r_2²t_21u_2`) and
the crossed versions `X_2 = [p1:BL>BR(p4) p2:BR>C p4:·>·(p1)]`, `X_3` (`r_2u_2`):
coefficients `(U_2, X_2, U_3, X_3) = (λ, −(1+λ), −(1+λ), λ)` (up to fixed signs). Integral points
`λ = 0` (`X_3 = U_2 = 0`) and `λ = −1` (`X_2 = U_3 = 0`) are exchanged by the diagram automorphism
`τ: 1 ↔ 3` (`p2 ↔ p3`); the τ-invariant point is `λ = −1/2` (coefficients ½). Step 5: the same,
`k = h0 − h5` there (exchange with `p2, p3` both crossing `W`).

## 3. The symmetry σ = mirror ∘ transpose (`checks/10_sym.py`)

Transpose = the anti-automorphism reading diagrams upside down (no signs); mirror = reflection,
`ψ_i ↦ (−1)^{[equal black colours]} ψ_{N−i}` (with this sign an automorphism of the presentation
with the same `r, t, u`); on the poset the colour-preserving order-reversing bijection `p ↦ p*`
(sl_4: `p1 ↔ p4`), states `A ↔ C`, `BL ↔ BR`, envelope of `J` ↦ envelope of `(P∖J)*`
(sl_4: `S_k ↦ S_{5−k}`). σ maps a component `S_k → S_j` to `S_{j*} → S_{k*}`.

**Result (sl_4 ω_2, klrw representatives):** σ maps every envelope differential to the
corresponding one and every component determined by the unique steps 2, 3, 4 (`S_2→S_1 ↔
S_4→S_3`, `S_3→S_1 ↔ S_4→S_2`, `S_3→S_0 ↔ S_5→S_2`, `S_4→S_0 ↔ S_5→S_1`) to the corresponding
component, each component **exactly proportional with ratio ±1** (no monomial factors: the
polynomial normalisation is σ-symmetric). Non-proportional: only `S_1→S_0` vs `S_5→S_4` (the
non-unique steps) and the second-order components that depend on their gauge.

## 4. `D_4 ω_1`

Elements `p1:c1 < p2:c2 < p3:c3, p4:c4 < p5:c2 < p6:c1`; `p ↦ p*`: `p1↔p6, p2↔p5`.
`10_batch.py D4_w1` (log `batch_D4_w1_mono.log`):

| step (element) | chain maps / null-hom. | dot-free | strand-monotone | (V) |
|---|---|---|---|---|
| 1 (p1, c1) | 173 / 172 | none | 2-dim family | none |
| 2 (p2, c2) | 59 / 58 | none | 4-dim | none |
| 3, 4, 5 | 1 / 0 | unique | unique | unique |
| 6 (p5, c2) | 33 / 32 | none | 1-dim | none |
| 7 (p6, c1) | 228 / 227 | none | 5-dim | none |

Residual monotone gauge at step 1 (`residual_D4_s1.log`): 2-dim, spanned by
`k_1` = exchange `p2 ↔ p5` with the two linkers `p3, p4` both crossing `W'`
(`r_1²r_2t_12t_21²u_1`), and `k_2` = exchange `p1 ↔ p6` with the two linkers `p2, p5` both crossing
`W'` (`r_1t_21u_1`), each summed over the states of the uninvolved elements. Same shape as in sl_4.
