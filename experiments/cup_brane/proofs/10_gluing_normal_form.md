# 10 — Normal forms for the gluing maps of the cup (I-) brane when colours repeat

## REVISION NOTES (fixer, 2026-11-29, in response to `R09_12_referee.md`)

Point numbers are those of the report's §C / §F. Changes made after the report are **not refereed**.
* **C9 (Prop. 5.3).** "every coefficient is an integer times the unique monomial" → "a scalar times …"
  (integrality is an observation on the computed maps); the referee's rank computation (11 cases) cited;
  a proof of the independence of the parameter degrees without the rank computation, for every
  simply-laced type, added by reference to 09 Lemma 2.3 (leaf peeling) — post-referee. Same wording fix in
  the §5 results.
* **C12 / F.4 (Rule 8.1).** 32 → **34 of 34** adjacent components (heading, §10); the instance list
  corrected (sl_4 ω_2 6, D_4 ω_1 8, sl_5 ω_2 12, D_4 ω_3 8). Confirmed by me in `10_logs/annotate.log`
  ("… at every source, one monomial, coeff +-1 True 34") and in the referee's recount `R09_logs/rule81.log`.
  09's step count in the same paragraph: 48 → 47.
* **C12 / F.5 (Xout5).** Conjecture 9.1's evidence no longer says "N is one of (at least) two equally good
  normal forms": Xout5 has no representative at D_4 ω_1 steps 1, 7 and D_4 ω_3 steps 1, 7 (klrw- and
  tree-built). §7.5 now records step 1 of D_4 ω_1 (first gluing step, so not an artefact of earlier Xin5
  choices); §12.5 and §10 "Open" updated. Confirmed by me: `batch_D4_w1_nfin5.log` lines 36, 216,
  `local2_D4_w3.log` lines 33, 272, `local2_D4_w3_tree.log` lines 33, 111 ("(b1)+Xout5 : NO representative").
* **§B.2 remark (not in the report's error list).** §10 "dots are unavoidable": the extra hypothesis the
  referee identified (the `r⁰`-part of every representative is dot-free) is now stated; not re-checked here.
* No disagreement with the referee.

## RESUME NOTES (keep up to date)

* **Round 1 finished** (§§1–11): normal form N (Definition 5.2), rules 8.1–8.5, conjectures §9,
  status §10.
* **Round 2 finished so far** (§12): tree-formula envelopes without solver (validated); JSON schema
  (§12.1); 09's Rule 11.1 vs N (18/18 agree up to signs, §12.3); Koszul sign rule (§12.4);
  Xout5 eliminated (§12.5); artificial three-linker case has no Ext class (§12.6); enlarged rule
  tests (§12.7).
* **Running** (background, at the end of round 2): sl_6 ω_2 and D_5 ω_1 step-local, all steps
  (`checks/10_logs/local2_A5_w2_tree.log`, `local2_D5_w1_tree.log`; JSON per step in
  `checks/10_data/local2_*_tree_<k>.json`). After they finish: `sage -python 10_augment.py
  10_data/local2_*_tree_*.json` (only needed for records written before the schema fields existed),
  then `python3 10_annotate.py` and `python3 10_signs.py`.
* **Next:** a hom-space builder restricted by the degree principle (klrw's enumeration over all
  vertex pairs is the bottleneck now); then sl_6 ω_3, D_5 spinors, sl_7 ω_2; ±2 / double exchanges
  from the D_5 data; chain-independent convention; 09's division construction.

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
coboundary: `σ(D) = ε D ε` for a vertex sign `ε` (`10_sym.py A3_w2 nfin5|nfout5` — also for the
earlier conventions nfmin, nfmax, nfin, nfin3; log `sym_A3w2_nfmin.log`). That the signed mirror is
an automorphism of the presentation is checked only through this test (all relations occur in the
complex), not separately relation by relation. So **in the normal form σ is an automorphism of the whole cup brane**, and the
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

**Definition 5.2 (normal form N, final version "Xin5").** A representative `g` of the Ext class
at step `k` is in normal form if
1. *(strand-monotone)* no term of `g` has a strand crossing a red strand from right to left;
2. *(inner linker)* for every term of `g`, every exchanged pair `(a, b)` of that term and each stack
   (left/right): let `L` = the linkers of `(a, b)` lying in that stack that are neither *movers*
   (elements changing stack in this component) nor *exchanged* (members of an exchanged pair of
   this term); if some element of `L` has its strand crossing a red strand, then the innermost
   element of `L` (depth counted from the red strand of the stack, in the chain of the source
   envelope) is among the crossing ones.

Equivalently 2 says: "a label exchange of a pair may be carried by a crossing linker only if it is
the innermost free linker". (`10_nf.py`: predicates `nonmono_s`, `x_notin5`; "Xout5" = the
opposite convention, outermost.) History of the definition (each earlier version failed somewhere,
§7.4): Xmin/Xmax (index instead of depth: Xmin has no solution at D_4 step 1), Xin on all
components (no solution at sl_4 step 5: second-order components have forced X-terms whose crossing
linker is a mover), Xin3 (movers excluded; no solution at sl_5 step 9: a forced double exchange whose
crossing strand is itself exchanged), Xin5 (exchanged elements excluded as well).

**Proposition 5.3 (degree principle for gluing maps) [proved; R09_12: correct. Wording "integer" →
"scalar" and the rank-free proof of the independence added after R09_12 §C.9 — that addition is
post-referee].** The degrees of the parameters `r_c, t_{cc'}, u_c` are linearly independent in the klrw
grading group (`10_paramdeg.py`: rank 10, 14, 14, 14, 18, 18, 18, 18 = number of parameters for
sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_4 ω_3, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5; the referee's own rank computation
agrees and adds `D_6 ω_1`, `E_6 ω_1`, `E_7 ω_7`: 22, 22, 26, `R09_logs/paramrank.log`). Hence in a homogeneous
map of fixed degree the parameter monomial of a term is determined by its component, its braid and
its dots: *every coefficient is a scalar (over base ℚ: a rational number) times the unique monomial of its
degree.* (That the scalars are integers — in N even `±1` except four `±2` — is an observation on the computed
maps, not part of the proposition.) *Proof.* The degree of the term `c·m·x^α·β : P_v → P_w` is
`deg m + deg x^α + deg β = deg P_w − deg P_v`; with `v, w, β, α` fixed, `deg m` is fixed, and `m ↦ deg m` is
injective on monomials by the rank. ∎ *The independence without the rank computation, for every
simply-laced type (post-referee):* this is 09 Lemma 2.3 — the `σ_c`-coefficient isolates `r_c`, the
`ε_{cW}`-coefficient isolates `u_c`, and the `ε_{cc'}`- and `δ_c`-equations force the exponents of the `t`'s to form
an antisymmetric function on the oriented edges with zero sum at every node, which vanishes on a forest by
peeling leaves (as in PROOFS Cor. 3.1). (Checked directly as well, `10_degree.py`: no two coordinates of `M`
share component, braid and dots.)

**Results.**
* sl_4 ω_2: N exists and is **unique at every step** (`batch_A3_w2_nfin5.log`); the same for the
  opposite convention Xout5 (the two give two different normal forms at steps 1/5, exchanged by τ).
  (The first version "Xin", without exempting movers, works only on adjacent components:
  `batch_A3_w2_nfin.log`, `batch_A3_w2_fullin.log`.)
* In N the whole sl_4 cup brane is σ-symmetric (§3).
* D_4: Xmin has **no** representative at step 1, Xmax (= Xin there) is unique — the depth, not the
  index, is the convention that works (§7).
* Degree principle (`10_degree.py`): at every step the parameter monomial of a coordinate of `M` is
  determined by (component, basis braid, dots); so every coefficient of a gluing map is a scalar
  times the unique monomial of its degree (integers in all computed maps). In N all integers are `±1` except four `±2` at D_4
  step 1 (and its triality image).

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
σ∘τ-symmetric. *Resolution:* the forced term is a double exchange
`p1:A>A(p4) p3:A>BR(p6) p4:BL>BL(p1) p6:BL>BL(p3)` whose crossing strand `p3` is itself exchanged
(with the mover `p6`); it is not a choice of linker for `(p1, p4)`. Excluding exchanged elements
from the crossing linkers (Xin5, Definition 5.2) gives a unique representative at step 9 (234 terms;
Xout5: 212). The depth convention remains chain-dependent (σ∘τ maps Xin5 at step 1 to an Xout5-type
choice at step 9), which is why both conventions are kept as candidates.

**7.5 Final runs with N = Xin5.**
* sl_5 ω_2, step-local, class from the dump (`local_A4_w2_nfin5.log`): N **unique at all 9 steps**
  (212, 164, 112, 112, 276, 224, 156, 268, 234 terms); Xout5 unique as well at step 9 (212 terms).
* D_4 ω_1, full gluing (`batch_D4_w1_nfin5.log`): N **unique at all 7 steps** (220, 331, 342, 345,
  350, 456, 610 terms), first- and higher-order components. In this run Xout5 has **no representative at
  steps 1 and 7** (log lines 36, 216). Step 1 is the first gluing step (codomain `S_0` only), so its failure is
  not an artefact of the earlier Xin5 choices; for step 7 a consistent Xout5 run was not made. *(Step 1 was
  missing from the first version of this item; R09_12 §F.5.)*
* **Triality check.** D_4 ω_3, dump-free and step-local (`local2_D4_w3.log`; its poset is that of
  ω_1 with colours `1 ↔ 3`): N unique at steps 1–6, and the adjacent components have exactly the
  statistics of D_4 ω_1 (full gluing): terms 220, 180, 128, 128, 256, 172; coefficients `±1` except
  four `±2` at step 1 in both; dotted terms 48, 24, 0, 0, 0, 24 in both. This tests the dump-free
  normalisation (shift from the degree principle) and N on data not used to find N. Step 7 of D_4 ω_3:
  unique as well (210 terms).

## 8. Coverage and rule tests in the normal form (`checks/10_annotate.py`)

Every term of every stored N-representative is annotated (`10_data/annotated_terms.json`): the
movers, the state of every label at source and target, the exchanged pairs, the crossing strands,
dots, coefficient, monomial, and the *role* of every element relative to the mover `p`: `partner`
(same colour, consecutive), `linker` (linker of a pair containing `p`), `spair`/`slinker` (member /
linker of an exchanged spectator pair), `nbr` (adjacent colour), `far`, `same`. A *kind* = order of
the component + label type of `p` + other moving labels by role + exchanged pairs by role +
crossing strands by role + dotted. The coverage table (`checks/10_logs/annotate.log`; final data: 4846 terms, 33 step records,
**242 kinds, 44 of them with ≥ 5 independent components, 106 seen in a single component**;
independent instance = distinct component; *note added in the revision: these numbers are from an earlier
state of the data — the current `annotate.log` reports 5972 terms from 28 step records, §12.7; the kind
counts were not recounted*) has, for the adjacent
components (order 1): (i) and (ii) in every component; (iii) with `nbr`/`far`/`linker`/`partner`
in 4–13 components each; the X-kinds (`exch (p,partner)` with crossing `p` or a linker, dotted or
not) in 4–5 components each (sl_4 steps 1, 5; D_4 steps 1, 7 and the sl_5 steps whose mover has a
repeated colour); more complicated kinds (two exchanges, spectator exchanges with several crossing
strands) in 1–2 components each. **Following the brief, no rule is proposed for the kinds with
fewer than ~5 independent instances.**

**Rule 8.1 [(i), (ii); computed, all data: 34 of 34 adjacent components].** In every adjacent component `S_k → S_j` (mover `p`)
of every N-representative, the term (i) `p: A → BR` (identity bijection, nothing else moves) occurs at
**every** source with `p` in `A`, and (ii) `p: BL → C` at every source with `p` in `BL`, each with a
single monomial and coefficient `±1`; the two monomials are in the ratio `λ/μ = e_Y/e_X` of 09
Theorem 2.1 (09 checks the ratio on all 47 adjacent steps of the dumps). *Instances:* all 34 adjacent
components of the final data — sl_4 ω_2 6 (full), D_4 ω_1 8 (full, steps 1–7), sl_5 ω_2 12 (step-local), D_4 ω_3 8
(step-local) — log `checks/10_logs/annotate.log` ("(A>BR) / (BL>C) at every source … True 34"; recounted
from the stored records by the referee, `R09_logs/rule81.log`). *(Corrected after R09_12 §F.4: the first
version said 32 here and 31 in the instance list, both stale, and its instance list added up to 25.)*

**Rule 8.2 [(iii); computed, 1598 of 1744 source checks on the final data (516/544 on the first data set)].** In an adjacent component with mover `p`,
the uncrossed term (iii q) (`p: BL → BR`, `q` one region to the right, nothing else, no exchange)
occurs at a source `v` (`p = BL`, `q` movable: `A` in the left stack, `BR` in the right stack)
**iff** (a) `q` is comparable with `p` (below `p` if `q` is in the left stack, above if in the right),
and (b) `q` is not the inner linker (convention of N) of a same-colour pair `(a, b)` whose other
linker (in the same stack, `≠ p`) is also movable at `v`. Coefficients `±1·(unique monomial)`, with
one exception: D_4 step 1, `q = p5`, coefficient `±2` at 4 sources.
*Counterexamples (first data set, 28 source checks; on the final data 124, at the same kinds of steps plus sl_5 steps 4–9):* D_4 step 1 (`q = p5`: present although excluded by (b) — its
pair `(p1, p6)` has two linkers `p2 < p5` of the same colour, which are themselves a pair; `q = p4`:
2 + 2 sources), sl_5 step 1 (`q = p4`, `q = p6`: elements that are at the same time members of one
pair and linkers of another), sl_4 step 5 (2 + 1 + 1 sources: there the klrw basis is the mirror
image of the one at step 1 only up to `r`-corrections, so the uncrossed/crossed split of a component
differs — a basis effect). So Rule 8.2 holds when the pairs do not interact (every element is in at
most one pair or linker set), and fails otherwise.
*Failed candidate (recorded):* (iii q) for every movable `q` as in ω_1 — fails already at sl_4 step 2
(`q = p2` incomparable with `p = p3`: no term), and at every step with the inner-linker exception.

**Rule 8.3 [second-order components; computed, 10 components (sl_4 ω_2 and D_4 ω_1 full), no exception].**
Without exchanges, the terms of a component `S_k → S_j` with two movers `a < b` are exactly of the
ω_1 types with `d = 2`: (i)₂ lower `A→C`, upper `A→BR`; (ii)₂ lower `BL→C`, upper `A→C`; (iii)₂
lower `BL→C`, upper `A→BR` and one extra element one region to the right (`A→BL` or `BR→C`). There
are no components between envelopes whose movers are incomparable (sl_4: `S_4 → S_1`, `S_5 → S_0`
vanish). The exchange terms of these components (365 terms) are forced (N unique) but not described.
The third-order components of D_4 (8 components) contain, without exchanges, exactly the state
patterns of the ω_1 types (i)₃, (ii)₃, (iii)₃ (kinds `A>BR A>C A>C`, `A>C A>C BL>C`, and the latter
with one extra element; the assignment of the states to the lower/upper movers was not tested).

**Rule 8.4 [X(b); computed, 352 source checks, 12 components, no exception].** Let `p` be the mover,
`b` its partner (same colour, consecutive) and `y, y'` the two linkers of `(p, b)`, all in one stack
(side R: the right stack, `b > p`; side L: the left stack, `b < p`). X(b) = the terms whose only
label exchange is `p ↔ b` and whose only crossing strand is that of `p` (side R) or of `b` (side L).
Then **X(b) occurs at a source `v` iff `p = BL`, `b` is movable (`BR` resp. `A`) and at least one of
`y, y'` is on the outer side (`C` resp. `A`); it is dotted iff both are.** Components: sl_4 steps 1, 5;
sl_5 steps 1, 2, 5, 7, 8, 9; D_4 steps 1, 2, 6, 7 (`10_annotate.py`, `test_xb`).

**Rule 8.5 [X(y); computed].** With `y_in`, `y_out` the inner / outer linker (depth in the stack):
X(y_out) never occurs (this is condition 2 of N). On side R: **X(y_in) occurs at `v` iff `p = BL` and
`y_in` is movable (`BR`); it is dotted iff `b` is movable and `y_out` is on the outer side (`C`)** —
no exception in 6 components (sl_4 step 1; sl_5 steps 1, 2, 5; D_4 steps 1, 2). On side L (sl_4 step 5,
sl_5 steps 7, 8, 9, D_4 step 6) the same statement fails at half of the predicted sources and in the
dots (`test_xy`): these are σ-images of side-R steps (exactly, for sl_4), so the failure is a
property of the klrw basis, which is not mirror-symmetric (dots at the source, klrw reduced words).
*Failed candidate (recorded):* "Rule 8.5 on both sides with `A ↔ C` mirrored" — smallest
counterexample sl_4 ω_2 step 5, `p = p4`, `b = p1`, 2 sources.

**The X-terms (exchange terms) at a step whose mover has a repeated colour.** Only for sl_4 ω_2 is
the full description written down (§6): X(b) = (ii)-move of `p` landing in the partner's slot, linked
through the linkers in `C` by the spanning-tree × bigon rule; X(y) = the inner linker crossing `W'`
with the exchange `p ↔ b` (factor `r u`). In D_4 step 1 the same two shapes occur for the pair
`(p1, p6)` (X(p6) with dots `x_{1,1}, x_{1,2}, x_{2,1}, x_{2,2}` when both linkers `p2, p5` are in `C`;
X(p5) with factor `r_1 … u_1`), plus the analogous terms for the spectator pair `(p2, p5)` and mixed
terms with two exchanges. A uniform rule for the X-terms is **not** found.

## 9. Conjectures

**Conjecture 9.1 (normal form).** For the cup brane of a minuscule representation, glued over the
polynomial algebra in the normalisation of `GLUING.md` §3, the Ext class at every gluing step has
**exactly one representative in normal form N** (Definition 5.2: strand-monotone + inner free
linker), in all components (first order and higher). Moreover the second-order and higher
components of the N-representative are then determined by the first-order ones (no residual
freedom), and the involution σ = mirror ∘ transpose (composed with the diagram automorphism
`c ↦ c*` when `ω_k* ≠ ω_k`) maps the N-form cup brane to itself up to vertex signs whenever it
preserves the inner-linker convention.

*Evidence:* sl_4 ω_2 all 5 steps (full gluing; σ exact); D_4 ω_1 all 7 steps (full gluing); sl_5 ω_2
all 9 steps step-locally (first order); D_4 ω_3 step-locally (§7.5). The opposite convention Xout5 is
unique at all steps of sl_4 ω_2 and sl_5 ω_2 (where the two differ by the residual gauge of §2.4, exchange of
a pair with both linkers crossing), but it has **no representative** at D_4 ω_1 steps 1 and 7 and at D_4 ω_3
steps 1 and 7, on klrw-built and on tree-built envelopes (§§7.5, 12.5). *(Corrected after R09_12 §F.5: the
first version concluded here that "N is one of (at least) two equally good normal forms"; that is refuted by
these data.)* *Not tested:* sl_6, D_5 — a feasibility run of sl_6 ω_2 step 1 (`10_local2.py A5_w2 1`, log
`local2_A5_w2.log`) was stopped by its 20-minute cap while klrw was still constructing the corrected
stable envelopes of 8 strands (11.5 GB), before any hom space was computed; artificial
non-minuscule words (`Case(spec=...)` is implemented but was not run).

**Conjecture 9.2 (the ω_1 part of the rule).** In N, at every adjacent step with mover `p`:
(i) and (ii) occur at every admissible source with the coefficients `λ, μ` of 09 Theorem 2.1, and
(iii q) occurs exactly as in Rule 8.2 when no element is simultaneously a pair member and a linker
of another pair; for the mover's own pair `(p, b)` with both linkers on one side, the exchange term
X(b) occurs exactly as in Rule 8.4 (dotted iff both linkers are on the outer side), and on the right
side the crossed inner-linker term X(y_in) exactly as in Rule 8.5; the second-order components
contain exactly the ω_1 terms (i)₂, (ii)₂, (iii)₂ (Rule 8.3) plus exchange terms.

## 10. Status

**Proved.**
* Proposition 5.3 (degree principle for gluing maps), given the exact rank computation
  `10_paramdeg.py` — refereed (R09_12: correct; "integer" corrected to "scalar"); the independence of the
  parameter degrees also without the rank computation, for every simply-laced type, by 09 Lemma 2.3
  (post-referee).
* Dots are unavoidable at sl_4 ω_2 steps 1/5 (and D_4 steps 1, 2, 6, 7, sl_5 steps 1, 2, 4, 5, 7, 8, 9:
  "dot-free: no representative"), independently of the choice of basis: the obstruction is a dotted
  coordinate of `r`-degree 1 that no homotopy touches, and all bases of reduced braids with dots at
  either end agree modulo `r` (§2.3; the computation of rigidity is exact linear algebra). *(Not in the
  referee's list; R09_12 §B.2 remarks that the argument needs in addition that the `r⁰`-part of every
  representative is dot-free — only dotted `r⁰`-terms could feed dotted `r¹`-coordinates under a change of
  basis — which holds at the steps listed according to the referee but was not stated; not re-checked
  here. Read the item with this hypothesis.)*

**Verified by exact computation** (base ℚ, polynomial algebra; every stored map is checked to be a
chain map — `Step.is_cycle`; every full gluing builds the cone, whose construction asserts
`d² = 0`; every stored step-local map is rebuilt from its JSON term list and its cone built again by
`10_verify.py` (`d² = 0` asserted by klrw, a computation independent of the matrix `Dn` used to find
the map), with a negative control — doubling one coefficient must break `d² = 0`; logs
`verify_local_A4_w2.log`, `verify_local2_D4_w3.log`):
* the dimensions of chain maps / null-homotopic maps of `GLUING.md` §3 (sl_4, D_4) and the
  step-local ones for sl_5 ω_2 (§7.3);
* existence and uniqueness of N (§§5, 7), its failure modes for the earlier conventions (§7.4);
* σ-symmetry of the N-form sl_4 cup brane (`10_sym.py`): 452 components, ratios ±1, vertex-sign
  coboundary; negative control: with the klrw representative 18 components are not proportional;
* the step-local framework reproduces the full computation on all steps of sl_4 (negative control
  for `Glued.local`), and the dump-free normalisation reproduces the dump-based one up to a sign per
  cover;
* Rules 8.1 (34/34 components), 8.3 (10/10), 8.4 (352 source checks in 12 components) without
  exception; Rule 8.5 on all right-side instances (6 components); Rule 8.2 on 1598 of 1744 source
  checks (counterexamples listed);
* triality: D_4 ω_3 (dump-free) reproduces the statistics of D_4 ω_1 at all 7 steps.

**Conjectured.** Conjectures 9.1, 9.2.

**Failed attempts (with smallest counterexample).**
* dot-free normal form — sl_4 ω_2 step 1 (rigid dotted term `−r_2t_21t_23x_{2,1}` in
  `p1:BL>C(p4) p4:BR>BR(p1)` at `p1=BL p2=C p3=C p4=BR`).
* label-monotone; "no label exchange"; ω_1-shape components (V) — none exist at sl_4 step 1.
* τ-symmetric monotone representative (τ: `1 ↔ 3`) — exists only over ℤ[½] (λ = −½, §2.4).
* linker convention by index (Xmin) — no representative at D_4 step 1 (`batch_D4_w1_nfmin.log`;
  that run then fell back to a monotone particular solution, so its later steps say nothing about
  Xmax). Xmax coincides with Xin at D_4 step 1 and with Xout at sl_5 step 9; it is not intrinsic
  (the index order of incomparable linkers depends on the chosen linear extension) and was not
  pursued.
* inner linker imposed on all components including movers (Xin, Xin2) — sl_4 step 5; with movers
  excluded but exchanged elements included (Xin3) — sl_5 step 9.
* (iii q) for every movable `q` (ω_1 rule) — sl_4 step 2 (`q = p2`); Rule 8.2 itself — D_4 step 1.

**Open.**
* A rule for the exchange (X-) terms in general (only sl_4 ω_2 is described completely, §6), in
  particular the coefficient `±2` of D_4 and the terms with two exchanges.
* The higher (second-order) exchange terms (forced in N, not described).
* A chain-independent linker convention: Xin5 is unique wherever tested, Xout5 fails at D_4 ω_1 and
  D_4 ω_3 steps 1, 7 (§§7.5, 12.5); but σ∘τ maps Xin5 at sl_5 step 1 to an Xout5-type choice at step 9 (the
  chains of `S_0` and `S_9` are not σ∘τ-symmetric), so Xin5 is not σ-compatible for sl_5 ω_2.
* Whether N is unique for sl_6 ω_2/ω_3, D_5 ω_1/spinor and for non-minuscule words; and whether the
  division construction of 09 (§4 there: each edge of the square is `ζ^{-1}·Nat` up to homotopy)
  can be gauge-fixed to produce N directly.

## 11. Scripts (`proofs/checks/`, sage unless marked)

| script | content |
|---|---|
| `10_lib.py` | `Case` (dump / dump-free / artificial), `Glued` (cones, `local`), `Step` (M, H, Z, B with keys), `affine_solve`, `dump_terms` |
| `10_nf.py` | coordinate predicates and conditions; existence / uniqueness of representatives |
| `10_batch.py` | full gluing with a chosen normal form at every step; JSON per term |
| `10_local.py`, `10_local2.py` | step-local computation (class from the dump / dump-free with the coefficient rule) |
| `10_residual.py` | residual gauge of a condition (homotopies with admissible image) |
| `10_sym.py` | the symmetry σ, vertex-sign coboundary test |
| `10_explore.py`, `10_shapes.py` (python) | homotopy images; grouping of a stored map by move pattern |
| `10_degree.py`, `10_paramdeg.py` | degree principle (coordinate check; rank of parameter degrees) |
| `10_cmp_local.py` (python) | dump-free vs dump-based local normal forms |
| `10_annotate.py` (python) | annotation per term, coverage table, tests of Rules 8.1–8.5 |
| `10_verify.py` | rebuild stored step-local maps from JSON, cone `d² = 0`, negative control |
| `10_lib.py` `Case.stab_tree` (round 2) | envelopes from the tree formula (no solver) |
| `10_cmp_tree.py` (python) | tree-built vs klrw-built normal forms (support, \|coeff\|, vertex-sign coboundary) |
| `10_signs.py` (python) | Koszul sign rule for (iii y) |
| `10_artificial.py` | artificial one-step examples (two stacks + moving element, heap order) |
| `10_augment.py` | add the schema fields to older step-local records |

## 12. Round 2: data without the solver; tests of 09

**12.1 JSON schema of the data** (stable; consumed by 09). Files `checks/10_data/`:
`batch_<case>_<nf>.json` (full gluing: `{case, choice, steps: [record]}`), `local_<case>_<k>.json`
(step-local, class from the dump), `local2_<name>_<k>.json` (step-local, dump-free; `<name>` ends in
`_tree` when the envelopes come from the tree formula). A *record* (one step) has: `step`,
`covers` (target envelopes), `chosen` (the condition that selected the representative, `"(b1)+Xin5"`
= N), `dimZ`, `dimB`, `graded_maps`, `conditions` (name → dimension of the solution space or null),
and `rep_terms`, a list of terms, each
`{tgt_env, tgt_eps, src_eps, word, params, dots, coeff, moves, source}`:
`src_eps`/`tgt_eps` = vertex (0/1 per slot of the chain of the envelope: left stack innermost first,
right stack outermost first; 1 = right of its red strand), `word` = klrw basis braid (letters
1-based, read from the source state), `params`/`dots` = exponents (`x_c_k` = dot on the k-th strand
of colour c from the left of the source state; dots at the source end), `coeff` = integer,
`moves` = poset description (`p:X>Y(q)`), `source` = states of all elements at the source.
Dump-free records also carry `elements` (name, colour), `cartan`, `red` (colours of `W`, `W'`),
`less` (the poset order), `chains` and `ideals` of the source and target envelopes, `cover_info`
(per cover: λ, μ, normalising monomial, Ext dimension). `annotated_terms.json` (from
`10_annotate.py`): one record per term with `movers`, `target_labels`, `exchanges`, `crossing`,
`roles`, `kind` (§8).

**12.2 Envelopes from the tree formula.** `Case.use_tree = True` builds every envelope as a
`KLRWPerfectComplex` from `formula.Stack` (two punctures, global numbering) with klrw basis braids
(`fast.braid_for`, `sample_verify.element`), in the vertex order of `Case`; equivariant degrees are
propagated along the differential from the vertex `ε = 0` (homogeneity asserted), `d² = 0` asserted
by klrw. No solver is involved (an 8-strand envelope takes seconds instead of > 20 minutes and
11 GB). *Validation:* on all 5 steps of sl_4 ω_2 the tree-built N-representatives coincide with
the klrw-built ones: same support, same |coefficients|, signs differing by a vertex-sign coboundary
(`10_cmp_tree.py`). D_4 ω_3 step 1 (tree): N unique, 220 terms, as with klrw's envelopes.

**12.3 09's Rule 11.1 against N** (`10_annotate.py`, `test_rule111`). At all 14 adjacent
components whose moving colour occurs once (sl_4 steps 2–4; sl_5 `S_3→S_2, S_4→S_1, S_5→S_2,
S_6→S_3, S_6→S_5, S_8→S_7`; D_4 steps 3–5) the N-representative consists **exactly** of the terms of
Rule 11.1: (i), (ii) at every source, (iii y) at every source with `y` movable for exactly the
elements of the X- and Y-chains, monomials = the telescoping coefficients `c_i`, `c'_i`; **no
exchange terms**. This includes `S_4→S_1` and `S_8→S_7` of sl_5, where 09's generator fails (blocks
with a twin pair): there the true map has the same terms; *the difference is only in the signs* —
09's sign recipe (the twist making `[d, H_y]` diagonal) is wrong there, the true signs are those of
12.4.

**12.4 Signs of (iii y)** (`10_signs.py`). In 85 of 94 (component, y) families the coefficient of
(iii y) at the source `v` is `const · (−1)^{n_y(v) + n_p(v)}`, `n_y` (resp. `n_p`) = the number of
elements of the stack of `y` (resp. of the mover `p`) lying outside `y` (resp. `p`) that are in the
upper state `BL`/`C` at `v` — the Koszul sign of moving `y` and `p` past the outer slots (klrw
convention, envelopes from klrw or from the dump). Exceptions: sl_5 `S_6→S_5` and `S_8→S_6` (all
chain elements; not resolved) and the two D_4 families containing the coefficients `±2`.

**12.5 The opposite convention fails in D_4.** D_4 ω_3 on tree-formula envelopes
(`local2_D4_w3_tree.log`, steps 1, 2, 6, 7): N (Xin5) unique with 220, 180, 172, 210 terms — the same
as on klrw's envelopes —, but **Xout5 has no representative at steps 1 and 7** (it is unique at
step 6); the same on klrw-built envelopes (`local2_D4_w3.log`, steps 1, 7) and at D_4 ω_1 steps 1, 7
(`batch_D4_w1_nfin5.log`, §7.5). So of the two conventions only Xin5 (inner free linker) works at every computed step;
Xout5 is discarded. (Conjecture 9.1 is about Xin5.)

**12.6 Artificial cases: when does an Ext class exist?** (`10_artificial.py`: one step
`(X + [p] | Y) → (X | [p] + Y)` with the heap order of the word.) Negative example: a pair with
*three* linkers, D_4, `p` of colour 2, `Y = (1, 3, 4, 2)`, `kL = 2`, `kR ∈ {1, 3, 4}` (the identity
`δ_{c,k} + #adjacent − 2#same = 1` holds for `p` on both sides): **no non-null-homotopic chain map**
at the degree-principle shift nor at any shift by one further parameter
(`spec_three_linkers_R3.json`; 52 chain maps, all null-homotopic). Explanation (necessary
condition): every element of a stack must satisfy its own identity relative to that stack (the stack
word must be a weight chain); for `Y = (1,3,4,2)` the innermost element forces `kR = 2`, and then `p`
violates its identity. With this condition two consecutive same-coloured elements have exactly two
linkers, so the "three linkers" phenomenon does not exist; artificial examples must be weight chains
with pairing 1 at every step (sub-configurations of minuscule ones, or such chains in other
representations) — not pursued further.

**12.7 Coverage and rule tests on the enlarged data** (`10_annotate.py`, log `annotate.log`;
28 step records — sl_4 ω_2 5 (full), D_4 ω_1 7 (full), sl_5 ω_2 9 (step-local), D_4 ω_3 7
(step-local; steps 1, 2, 6, 7 on tree-formula envelopes) —, 5972 terms, 34 adjacent components):

| rule | checks | result |
|---|---|---|
| 8.1 (i), (ii) at every source, one monomial, ±1 | 34 components | **no exception** |
| 8.2 (iii q) presence | 2312 source checks | 1620 + 500 agree, 192 disagree (interacting pairs, left side) |
| 8.3 second-order ω_1 pattern | 10 components | no exception |
| 8.4 X(b) presence and dots | 464 source checks | **no exception** |
| 8.5 X(y) presence and dots | right side | no exception; left side fails (basis effect) |
| 09 Rule 11.1 (unique moving colour) | 18 components | **support and monomials agree at all 18**; signs as 12.4 |
| 12.4 Koszul signs of (iii y) | 130 families | 115 hold; 15 fail (sl_5 `S_6→S_5`, `S_8→S_6`, D_4/D_4 ω_3 ±2 families) |

**12.8 Status of this round.**
* *Done:* tree-formula envelopes (no solver), validated; dump-free step-local runs on them; JSON
  schema; Rule 11.1 of 09 tested on 18 components (agreement except signs at the twin-pair steps;
  the correct signs follow the Koszul rule 12.4); Xout5 eliminated (fails at D_4 steps 1, 7);
  artificial three-linker example has no Ext class, with the explanation (12.6).
* *Running at the end of the round* (background, one JSON per finished step,
  `local2_A5_w2_tree_<k>.json`, `local2_D5_w1_tree_<k>.json`; logs `local2_A5_w2_tree.log`,
  `local2_D5_w1_tree.log`): sl_6 ω_2 and D_5 ω_1, all steps. Envelopes are now cheap; the bottleneck
  is klrw's enumeration of the graded hom space (`_types_iter_` over all 256 × 256 vertex pairs),
  which on tree-built envelopes is ~5× slower than on klrw-built ones (D_4: 150 s vs 27 s per step)
  and was > 20 minutes per step under the machine load of this round. *Not started:* sl_6 ω_3,
  D_5 spinors, sl_7 ω_2 (1024 vertices: infeasible with klrw's hom enumeration; needs a hom-space
  builder restricted to the vertex pairs allowed by the degree principle).
* *Not done:* the ±2 / double-exchange rule (no new instances yet: they need D_5-type nesting,
  pending the D_5 run), a chain-independent linker convention (Xin5 is the only convention that
  works at all computed steps, but it is chain-dependent: σ∘τ does not preserve it for sl_5), and
  the test of 09's division construction for the edges.

*Verification of the round-2 maps:* every stored representative is a chain map by construction
(`Step.is_cycle`), and the tree-built D_4 ω_3 and sl_4 maps agree with the independently verified
klrw-built ones (12.2); `10_verify.py` was not rerun on the tree-built records (it does not yet
take `--tree`).
