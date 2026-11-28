# 10 — Normal forms for the gluing maps of the cup (I-) brane when colours repeat

## RESUME NOTES (keep up to date)

* **Finished:** framework (`checks/10_lib.py`, `10_nf.py`, `10_batch.py`, `10_residual.py`,
  `10_sym.py`, `10_shapes.py`, `10_degree.py`, `10_local.py`). Normal form **N = strand-monotone +
  inner-linker convention Xin3** (§5): unique at every step of sl_4 ω_2, σ-symmetric there (§3);
  D_4 step 1 unique. Step-local codomain (sum of covered envelopes, `Glued.local`) validated against
  the full computation on all steps of sl_4 ω_2 (identical N-representatives).
* **Doing now:** D_4 ω_1 full run with N (`batch_D4_w1_nfin3.log`, background); sl_5 ω_2
  step-locally (`10_local.py A4_w2 ...`, class from the stored dump).
* **Next (steering of the project lead):** systematic data in N for many cases (JSON per term in
  poset language + coverage table): D_4 ω_3/ω_4, sl_6 ω_2/ω_3, D_5 ω_1/spinor step-locally (needs a
  dump-free `Case` and the polynomial shift from the (i)/(ii) coefficient rule of 09), small
  artificial words isolating one phenomenon; check 09's constructions; then the rule; record failed
  candidate rules with smallest counterexamples.
* **Intermediate results:** `checks/10_logs/`, `checks/10_data/batch_<case>_<nf>.json` (full runs:
  one record per term with poset description), `checks/10_data/local_<case>_<step>.json`.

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
non-unique steps) and the second-order components that depend on their gauge (18 components).

**Result (sl_4 ω_2, normal form N of §5 at every step, either convention):** all 452 non-zero
components are mapped to the corresponding components with ratio ±1, and the ratios are a
coboundary: `σ(D) = ε D ε` for a vertex sign `ε` (`10_sym.py A3_w2 nfmin|nfmax`, log
`sym_A3w2_nfmin.log`). So **in the normal form σ is an automorphism of the whole cup brane**, and the
step-5 map is the σ-image of the step-1 map. (σ preserves the condition N because it preserves
strand-monotonicity and fixes the linkers `p2, p3`.)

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

## 5. The normal form N

**Definition 5.1 (linkers).** For two elements `a < b` of the poset of the same colour `c`, the
*linkers* of `(a, b)` are the elements `y` with `a < y < b` and `c(y)` adjacent to `c`
(sl_4 ω_2: `L(p1,p4) = {p2, p3}`; D_4: `L(p1,p6) = {p2, p5}`, `L(p2,p5) = {p3, p4}`). A term
(basis braid with dots and parameters) is an *X-term with crossing linker `y`* if its bijection
exchanges the labels of some pair `(a, b)` (`σ(a) = b`, `σ(b) = a`) and the strand starting at the
linker `y ∈ L(a, b)` crosses a red strand.

**Definition 5.2 (normal form N).** A representative `g` of the Ext class at step `k` is in normal
form if
1. *(strand-monotone)* no term of `g` has a strand crossing a red strand from right to left;
2. *(inner linker)* in every component `S_k → S_j` with `|I_k ∖ I_j| = 1` (adjacent envelopes),
   every X-term with crossing linker `y` has `y` innermost among the linkers of its pair that lie in
   the same stack as `y` (depth counted from the red strand of that stack, in the chain of the
   source envelope).

(`10_nf.py`: predicates `nonmono_s`, `x_notin`; `10_batch.py CASE nfin` glues every step with the
N-representative; "Xout" = the opposite convention, "Xmin/Xmax" = the same with the index of the
element instead of the depth.)

**Results.**
* sl_4 ω_2: N exists and is **unique at every step** (`batch_A3_w2_nfin.log`); the same for Xout,
  Xmin, Xmax (the four conventions give two different normal forms at steps 1/5, exchanged by τ).
  Condition 2 must be restricted to adjacent components: imposed on all components there is no
  representative at step 5 (the second-order components contain forced X-terms with the other
  linker).
* In N the whole sl_4 cup brane is σ-symmetric (§3).
* D_4: Xmin has **no** representative at step 1, Xmax (= Xin there) is unique — the depth, not the
  index, is the right convention (§4, in progress).
* Degree principle (`10_degree.py`): at every step the parameter monomial of a coordinate of `M` is
  determined by (component, basis braid, dots); so every coefficient of a gluing map is an integer
  times the unique monomial of its degree. In N all integers are `±1` (sl_4).

## 6. The rule at a step whose moving element has a repeated colour (sl_4 ω_2, step 1)

`p = p1` moves (left stack → outermost slot of the right stack), `b = p4` = its partner (same
colour, innermost), linkers `p2` (inner, depth 2 in `S_0`) and `p3` (outer, depth 3).
Source vertices: `p ∈ {A, BL}`, others `∈ {BR, C}`. Normal form N, all 37 terms
(`10_shapes.py A3_w2 nfin 1`, log `shapes_A3w2_nfin_s1.log`); `Q(y,z) = t_{c(y)c(z)}x_y + t_{c(z)c(y)}x_z`
(the bigon), `x_y` = dot on the strand of `y` at the source:

| term (component) | where | coefficient |
|---|---|---|
| (i) `p: A→BR` | all 8 | `r_2² t_21 t_23` |
| (ii) `p: BL→C` | all 8 | `−1` |
| (iii) `p: BL→BR, b: BR→C` (uncrossed) | `b = BR` (4) | `(−1)^{#(linkers in C)} r_2² t_21 t_23` |
| (iii) `p: BL→BR, p3: BR→C` (outer linker) | `p3 = BR` (4) | `−r_2² t_21 u_2` |
| (iii) `p: BL→BR, p2: BR→C` (inner linker) | `p2 = BR`, **only if `p3 = C`** (2) | `+r_2² t_23 u_2` |
| X(b): `p:BL>C(b) b:BR>BR(p)` (p crosses `W'` into b's slot) | `b = BR`, linkers in C = {y} | `+r_2 t_{2,c(y)}` |
|  | `b = BR`, both linkers in C | `−r_2 (t_23 Q(p,p2) + t_21 Q(b,p3))` (dots) |
| X(p2): `p:BL>BR(b) p2:BR>C b:·>·(p)` (inner linker crosses `W'`, `p ↔ b`) | `p2 = BR, b = C` | `+r_2 u_2` |
|  | `p2 = BR, b = BR, p3 = BR` | `−r_2 u_2` |
|  | `p2 = BR, b = BR, p3 = C` | `+r_2 u_2 Q(b, p3)` (dots) |

Reading: the ω_1 terms (i), (ii), (iii) for every element that can move one region to the right,
with the unique monomials, **except** that the inner linker's uncrossed (iii) is replaced by its
crossed version X(p2) (factor `r_2u_2`: the pair `(p, b)` linked through the red strand `W'`)
unless the outer linker is already in `C`; and X(b) is the (ii)-move of `p` landing in `b`'s slot,
linked through the linkers in `C` with the spanning-tree × bigon rule of `NOTES.md` §6 (one
linker: `r t`; two linkers: sum over the two spanning trees, the left-over link contributing
`−Q`). The dots are forced (§2.3).

## 7. Data in the normal form: D_4 ω_1 (full) and sl_5 ω_2 (step-local)

**7.1 Step-local framework** (`Glued.local`, `10_local.py`, `10_local2.py`). Codomain = direct sum
of the envelopes covered by `S_k` (each shifted as it sits in the iterated cone; built as an
iterated cone of zero maps). A component to a covered envelope is a chain map on its own (no
envelope lies strictly between), so this is the first-order problem. Two ways to get the class:
(a) from a dump (`10_local.py`: adjacent components of the stored klrw representative, rescaled);
(b) without a dump (`10_local2.py`): the shift of every cover is fixed by the degree principle —
the Laurent monomials of (i), (ii) and every (iii q) at the base vertex (`p` in `BL`, all others in
their lowest state) are computed from the grading, multiplied by the smallest monomial making them
polynomial, then reduced by the gcd of the N-representative; the class = the local Ext generator
of each cover (1-dimensional in all cases so far), normalised by `(ii) = +μ`.
*Validation:* on all 5 steps of sl_4 ω_2 the step-local N-representative equals the adjacent part
of the full computation (ratio 1, `10_local.py --compare`), and (b) equals (a) up to one sign per
cover (`10_cmp_local.py`). The (ii) coefficient found by (b) agrees with 09's rule
`λe_X = μe_Y` (09 Theorem 2.1) up to the overall monomial that (iii) needs (e.g. sl_4 step 2:
`(i) = (ii) = u_2`, `(iii) = t_23`, while `λ = μ = 1` from the rule alone has no chain map).

**7.2 D_4 ω_1, full gluing in N** (`10_batch.py D4_w1 nfin3`, log `batch_D4_w1_nfin3.log`):
N (strand-monotone + Xin3 on all components) exists and is **unique at all 7 steps**
(term counts 220, 331, 342, 345, 350, 456, 610), including the second-order components.

**7.3 sl_5 ω_2, step-local** (`10_local.py A4_w2 1..9`, log `local_A4_w2.log`; class from the dump):

| step | covers | chain maps / null-hom. | monotone family | N (Xin3) |
|---|---|---|---|---|
| 1 | S_0 | 208 / 207 | 3 | unique (212 terms) |
| 2 | S_1 | 29 / 28 | 1 | unique |
| 3 | S_2 | 1 / 0 | 0 | unique |
| 4 | S_1 | 35 / 34 | 1 | unique |
| 5 | S_2, S_4 | 50 / 48 | 1 | unique |
| 6 | S_3, S_5 | 22 / 20 | 0 | unique |
| 7 | S_5 | 29 / 28 | 1 | unique |
| 8 | S_6, S_7 | 64 / 62 | 2 | unique |
| 9 | S_8 | 165 / 164 | 3 | **none**; Xout/Xmax unique |

**Failed candidate 7.4 (Xin3 as a universal convention).** Smallest counterexample: sl_5 ω_2,
step 9 (`S_9 → S_8`, `p6` moves; pair `(p3, p6)` with linkers `p4` (depth 4) and `p5` (depth 5) in
the left stack `p1…p6`): an X-term with crossing linker `p5` is forced. At step 1 all four
conventions (inner/outer by depth, min/max by index) are possible and give two different normal
forms (212 / 238 terms). Under σ∘τ (τ: `c ↦ 5−c`; `p1↔p6, p2↔p5, p3↔p4`) step 1 ↔ step 9, and the
inner linker `p2` of `(p1,p4)` at step 1 is mapped to `p5`, the *outer* linker at step 9 — the
chains of `S_0` (right stack `p1 p3 p5 p2 p4 p6`) and of `S_9` (left stack `p1 … p6`) are not
σ∘τ-symmetric. So the depth convention is chain-dependent and has to be replaced by an intrinsic
one (§8, in progress).
