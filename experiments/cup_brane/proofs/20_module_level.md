# 20 — The cup brane at the level of modules: a test of (H-mod)

## RESUME NOTES (keep at the top; saved after every result)

* **Front.** Test (H-mod): envelopes `S_μ` are resolutions of `Δ_μ = H_0(S_μ)`; the brane is the total complex of a
  strict complex of the `Δ_μ` with canonical maps (a BGG-type resolution of a simple module); higher components are
  comparison-theorem homotopies. Tasks A–G of the brief (G added by the coordinator: effective lifting).
* **State (2026-11-29).** All tasks done on sl_4 ω_2, D_4 ω_1 and sl_5 ω_2 (both chain sets). D_4 ω_3 had Tasks A, C,
  D, G and the one-stack part of B, but not E. C was also run on all 47 first-order records and on D_5 ω_5 step 0.
  The verdict is §7, the Status at the end.
* **Stopped at hand-back** (machine swapping): `modmaps_D5_w1` (placement complete, Hom part partial, §3.1),
  `lift_D5_w5_s0_mono` (no result, §3.4). `modmaps_A5_w2` (sl_6 ω_2) not started. The reruns `homcplx_*_v2` /
  `lift_*_v2` with the non-truncating enumerator (`Space.piece` raises instead of dropping coordinates) all
  reproduce the first runs exactly.
* **If resumed.** (1) prove Conjecture 7.2(a) (one-stack exactness over the Laurent ring) for multiplicity ≤ 2 from
  06 Cor. 9.4 by excluding `Δ`-torsion; (2) the Hom computation of §3 as a statement about `Res Δ_J` (Mackey);
  (3) run `20_lift.py` on D_5 ω_1 and sl_6 ω_2 whole branes, and the step-0 lift of D_5 ω_5 when the machine is free;
  (4) prove that only the vertex `{p}` constrains `λ_min` (§3.4), i.e. identify `[y_pρ_p] ∈ e_∅Δ_J` with 16's `c_0`.

---

## 0. Conventions

As in `PROOFS.md` §1, `README_FOR_PROVERS.md`, 12 §0, 15 §1.4: products first-then; a component `U → U2` of a map is an
element of `e_U A e_U2` (right multiplication `P_U = Ae_U → P_U2`); envelopes are the tree-formula envelopes of
`12_lib` with the chains stored in the brane files; vertices `U` = the elements in `BL` or `C`. For an envelope `S`,
`D(U)` denotes the shift with `deg d(U → U2) = D(U) − D(U2)`, `D(∅) = 0`. `Δ_S := H_0(S) = Ae_∅ / Σ_{|w|=1} Ae_w·d(w → ∅)`.
For a state `s`, `e(s)S = Hom_A(Ae(s), S)` is a complex of **free** modules over the dot ring `Pol(s)` (F1; klrw writes
dots at the left), with basis the klrw basis braids `s → state(U)`; its matrices are klrw products
(basis braid)·`d(U → U2)`. Three specialisations of the parameter ring `R_pol = ℚ[r, t, u]`:
* **one**: all parameters `= 1`; **rand**: random non-zero integers (control); **formal**: parameters kept as
  variables (the polynomial ring, on which the stored branes are defined).

Exactness of `e(s)S` in positive degrees is decided in Singular (exact arithmetic over ℚ, all degrees at once:
`ker d_i ⊆ im d_{i+1}` by `reduce(syz(d_i), std(d_{i+1}))`, `d_top` injective by `syz = 0`); `d² = 0` is re-checked there.
States are taken up to the degree-0 isomorphisms `e(s) ≅ e(s')` given by a crossing with `ψ² = 1` (distinct
non-adjacent black colours, or a black strand of colour `≠ k` and a red strand of colour `k`): left multiplication by
that crossing is an isomorphism of complexes `e(s')S → e(s)S` (`20_lib.state_classes`). The brane's **length function**
is `ℓ(k) = |J_k|` (§2). Basis braids are enumerated by `20_lib.braids` (colour-preserving bijections, reduced words of
`braid_from_marked_state`), checked equal to klrw's `braids_by_states` on 2240 (state, vertex) pairs.

## 1. Task B — homology of the envelopes

### 1.1 Parameters 1 = generic numerical parameters = the Laurent ring

**Lemma 1.1 [proved].** Let `Λ ⊂ G` be the sublattice spanned by the degrees of the parameters. (a) For every
algebraically closed field `κ ⊇ ℚ` and every `c ∈ (κ^×)^{params}` there is a graded algebra isomorphism
`A_c ≅ A_1` (`A_c` = the algebra with the parameters specialised to `c`), and every complex `C` built from homogeneous
elements (envelopes, gluing maps) satisfies `C_c ≅ C_1` as complexes of graded modules (fixing idempotents and the
`q`-grading). (b) Over the Laurent ring `R = ℚ[params^{±1}]`, for every multidegree `g ∈ G`,
`(C ⊗ R)_g ≅ (C_1)_{[g]}` as complexes of ℚ-vector spaces, `[g]` = the class of `g` in `G/Λ`.

*Proof.* The parameter degrees are linearly independent (09 Lemma 2.3; asserted again in `15_lib.Grad`), so a character
`χ_0 : Λ → κ^×` with `χ_0(deg p) = c_p` exists; it extends to `χ : G → κ^×` because `κ^×` is divisible. Put
`φ(a) = χ(deg a)·a` on homogeneous generators (dots, crossings; idempotents fixed). Every defining relation is
homogeneous; a relation `Σ_β c^β p^β m_β = 0` of `A_c` (`m_β` monomials in dots and crossings, `deg p^β + deg m_β = δ`
constant) is sent to `χ(δ)·Σ_β m_β`, which is the same relation of `A_1`; so `φ : A_c → A_1` is well defined, with inverse
given by `χ^{−1}`. A term `c^β x^αψ_w` of a homogeneous element of degree `δ` goes to `χ(δ)x^αψ_w`, hence
`φ(d_c(U → U2)) = χ(D(U) − D(U2))·d_1(U → U2)`, and rescaling the generator of `P_U` by `χ(D(U))` gives `C_c ≅ C_1`.
(b) A basis element of `(e(s)Ae_U ⊗ R)_g` is (braid `b`, dot monomial `x^α`, Laurent monomial `p^e`) with `e` forced by
`g` (independence); `(b, x^α, p^e) ↦ x^αb` identifies these with the elements of `e(s)A_1e_U` of class `[g]`, and the
structure constants (a rational number times the forced monomial) go to the same rational numbers. ∎

So "generic numerical parameters", "any non-zero parameters" and "the Laurent ring" all give the dimensions of
**parameters 1**. The only genuinely different setting is the polynomial ring `R_pol`, where parameters may vanish.
(`G/Λ` has rank 2, but its second free coordinate equals `q/2` on the degrees of dots and crossings, so with parameters 1
only the `q`-grading and torsion classes survive.) The "rand" runs reproduced "one" on every class where both ran.

### 1.2 One-stack cubes [computed, `checks/20_stacks.py`; logs `checks/20_logs/stacks_*.log`, data `checks/20_data/stacks_*.json`]

For every stack word occurring in the stored branes (left words with red `k_L`, right words with red `k_R`), the
one-stack cube `C(w)` (one red strand, tree formula, 06_lib), at **every** class of states:

| case | words (red) | states / classes of the longest word | params 1: exact in degrees > 0 | params 1: `H_0` | `R_pol`: exact in degrees > 0 |
|---|---|---|---|---|---|
| sl_4 ω_2 | `2, 21, 23, 213, 2132` (2) | 60 / 27 | every class, every word | **one-dimensional**, only at the class of `e_∅`, `q`-degree 0 | all words except `2132` (4 classes, degree 1) |
| D_4 ω_1 | `1, 12, 123, 124, 1234, 1243, 12342, 12432, 123421, 124321` (1) | 1260 / 162 | every class, every word | same | fails exactly for the words with a repeated colour: `12342`, `12432` (4 classes each), `123421`, `124321` (12 each) |
| D_4 ω_3 | `3, 32, 321, 324, 3214, 32142, 321423` (3) | 1260 / 162 | every class, every word | same | fails for `32142` (4), `321423` (12) |
| sl_5 ω_2, dump chains | left (2): `2, 21, 23, 213, 234, 2341, 2132, 21324, 213243`; right (3): `3, 32, 34, 321, 324, 3214, 3243, 32143, 321432` | 1260 / 162 | every class, every word | same | fails exactly for the words with a repeated colour (`2132`, `3243`, `21324`, `32143`: 4 classes each; `213243`, `321432`: 12 each) |
| sl_5 ω_2, canonical chains | in addition `2134, 3421, 3423, 342, 34231, 342312` | 1260 / 162 | every class, every word | same | as above (words with a repeated colour) |

Controls: `d² = 0` in Singular at every class; for every word of length ≥ 2 the cube with its top vertex removed is
detected as non-exact at `h = top − 1` (for the one-letter words the control is vacuous).

**Consequence [computed on these 46 words].** With parameters 1 (equivalently generic, or Laurent) each of these
one-stack cubes is a projective resolution of a module `L_w` that is one-dimensional at every state of the class of
`e_∅(w)` (all black strands left of the red strand, outermost leftmost, and the states obtained by the degree-0
isomorphisms) and zero at every other state, dots acting by 0: a **simple** module (each non-zero `e(s)`-part is
one-dimensional, and the states of the class are joined by invertible crossings).

### 1.3 Two-stack envelopes [computed, `checks/20_envelopes.py`; logs `checks/20_logs/envelopes_*.log`]

* **sl_4 ω_2, all six envelopes, all 54 classes of the 180 states**: with parameters 1 every envelope is exact in
  degrees > 0 at every class; over `R_pol` every envelope is non-exact at some classes (`S_0`: 12, `S_1`: 8,
  `S_2`–`S_4`: 5, `S_5`: 4).
* **D_4 ω_1, all eight envelopes, 30 random classes each** (of 324 classes of 5040 states): parameters 1 exact at all
  240; `R_pol` non-exact at some classes of 7 of the 8 envelopes.
* **sl_5 ω_2 (dump chains), all ten envelopes, 20 random classes each** (of 378 classes of 5040 states): parameters 1
  exact at all 200; `R_pol` non-exact at some classes of 5 of the 10 envelopes.

This is what the one-stack results predict: `S_J` is the induction of `C(w_L) ⊠ C(w_R)` from the "separated"
subalgebra (exchanges and links only inside a stack, `formula.Stack`; 16 §2 checked the tensor structure on all stored
data), induction is exact when `A` is free over that subalgebra (basis theorem; not re-proved here), and over a field
Künneth applies; so `Δ_J = Ind(L_{w_L} ⊠ L_{w_R})`, a standard module in the sense of tensor product algebras. The
direct two-stack computations confirm it without using it.

### 1.4 The counterexample over the polynomial ring [computed]

**(H-mod) is false over `R_pol`: the envelopes have `H_1 ≠ 0` over `ℚ[r, t, u]`.** Two mechanisms.

1. *Two stacks (Künneth over `R_pol`).* sl_4 ω_2, `S_1` = left word `2` (red 2) ⊠ right word `213` (red 2); both
   one-stack cubes are exact over `R_pol` (§1.2). At the base state `e_∅ = (p1 W_L p3 p2 p4 W_R)` the cycle
   `z = x_{p4}·m_{p1} − x_{p1}·m_{p4}` (`m_q` = the basis braid moving `q` across its red strand, at the vertex `{q}`)
   is not a boundary. Checked twice, independently:
   * Singular, all degrees: `H_1(e_∅S_1) ≠ 0` with `Ann H_1 = (u_2, t_{23}x_{2,2} + t_{32}x_{3,1}, t_{12}x_{1,1} + t_{21}x_{2,2})`
     (`20_lib.homology_details_script`);
   * finite linear algebra in the multidegree `g` of `z` (`checks/20_counterexample.py`, log
     `20_logs/counterexample_A3_w2_S1.log`): over `R_pol`, `dim C_0(g) = 3`, `dim C_1(g) = 4`, `C_2(g) = 0`,
     `rank d_1 = 3`, so `dim H_1(g) = 1`, spanned by `z`; with parameters 1 the same degree has
     `dim C_• = (11, 19, 9, 1)` and `H_•(g) = 0` (`z` is the boundary of `u_2^{−1}`·(both moves)).

   This is `Tor_1^{R_pol}(H_0C(2), H_0C(213))`: `H_0C(2) = R_pol[x]/(u_2x)` and `H_0C(213)` both have `u_2`-torsion (both red
   strands have colour 2), and the Koszul pair `(u_2x_{p1}, u_2x_{p4})` has the common factor `u_2`.
2. *One stack with a repeated colour.* `C(2132)` (red 2) at the class of `e_∅`: `H_1 ≠ 0` over `R_pol`, annihilator
   `(u_2, t_{23}x_{2,2} + t_{32}x_{3,1}, t_{12}x_{1,1} + t_{21}x_{2,2})`; likewise every word with a repeated colour above.

In every case the higher homology over `R_pol` is torsion (it vanishes with parameters 1, hence over the Laurent ring
by Lemma 1.1). It does **not** reach the degrees that matter for the gluing problem (§4).

## 2. Task A — placement of the pieces and of the first-order components [computed, `checks/20_modmaps.py`; logs `checks/20_logs/modmaps_*.log`]

For every stored component `g_{km}` and every term `U → U2` of it, on the branes sl_4 ω_2 (12 components), D_4 ω_1
(24), D_4 ω_3 (24), sl_5 ω_2 dump (33) and canonical (34) chains, and D_5 ω_1 (40; placement complete, the Hom part
of the run stopped under memory pressure, see §3.1); sl_6 ω_2 not run:
* `|U2| − |U| = |J_k ∖ J_m| − 1` — **0 violations**;
* `deg(term) − D_k(U) + D_m(U2)` is one constant `c_{km}` per component, and `c_{km} = π_k − π_m` for potentials `π`
  read off from the first-order components — **no inconsistency**.

So the brane is the twisted complex of the `S_k` placed in homological degree `ℓ(k) = |J_k|` and internal degree `π_k`.
First-order components join `ℓ` to `ℓ − 1` exactly and preserve cube degree; order-`n` components raise cube degree by
`n − 1`, the degree of comparison-theorem homotopies. Every first-order component induces a **non-zero** map on `H_0`
(§3): none of them is a "pure Ext¹ class".

## 3. Task C — module maps

### 3.1 Hom between the standard-type modules, all ordered pairs [computed, `checks/20_modmaps.py`]

`Hom(Δ_k, Δ_m)` in the internal degree `π_k − π_m` of the brane, for **all ordered pairs** `k ≠ m`. This is finite
linear algebra over ℚ: the degree piece of `e_∅^kΔ_m`, subject to the conditions `d_k(w' → ∅)·a = 0` in `e_{w'}^kΔ_m`
for `|w'| = 1`. Computed with formal parameters (exact multidegree) and with parameters 1 (the Laurent multidegree):

| case (pairs) | adjacent (`J_k = J_m ⊔ {p}`) | `J_m ⊂ J_k`, `|J_k ∖ J_m| = 2` | all other pairs (`≥ 3` apart; `J_k ⊂ J_m`; incomparable) |
|---|---|---|---|
| sl_4 ω_2 (30) | 6, **dim 1** each | `S_4→S_1`: 1; other 4: 0 | 0 |
| D_4 ω_1 (56), D_4 ω_3 (56) | 8, dim 1 each | `S_5→S_2`: 1; other 6: 0 | 0 |
| sl_5 ω_2 dump (90) | 12, dim 1 each | `S_5→S_1`, `S_6→S_2`, `S_8→S_5`: 1; other 9: 0 | 0 |
| sl_5 ω_2 canonical (90) | 12, dim 1 each | `S_4→S_1`, `S_7→S_3`, `S_8→S_4`: 1; other 9: 0 | 0 |

*D_5 ω_1, partial* (formal parameters; the run was stopped after 44 min because the machine was swapping): 9 of the
10 adjacent pairs, each of dimension 1 with `G(∅→∅)` a non-zero module map; among the pairs reached, the only
non-zero one that is not adjacent is the square `S_6→S_3` (dimension 1).

The same numbers in both settings. The non-zero order-2 pairs are exactly the **incomparable squares** (two
intermediate envelopes); there `Hom` is spanned by the composite along either path. With parameters 1 the degree piece
of `e_∅^kAe_∅^m` can be larger (up to 3 for these pairs), but `Hom` has the same dimension.

### 3.2 The module maps of the stored first-order components

At every adjacent pair of these branes `G(∅ → ∅)` is **one term** `λ·ρ_p`. Here `ρ_p` is the klrw basis braid of the
identity bijection between the two base states `e_∅` (`p : A → B_R`; with `p` outermost in both chains it moves `p`
across the left block and `W_L`), and `λ` is 12's normalisation monomial. `λρ_p` is a module map and is non-zero modulo
the image. Since `Hom` is one-dimensional, **the module map is canonical up to a scalar** [computed]. The maps:

| brane | `S_k → S_m`: `G(∅→∅)` |
|---|---|
| sl_4 ω_2 | `1→0`: `r_2²t_{21}t_{23}ψ_1`; `2→1`: `u_2ψ_{12}`; `3→1`: `u_2ψ_{123}`; `4→2`: `−u_2ψ_{23}`; `4→3`: `u_2ψ_{123}`; `5→4`: `ψ_{1234}` |
| D_4 ω_1 | `1→0`: `r_1²r_2²t_{12}²t_{23}t_{24}ψ_1`; `2→1`: `r_2²u_1t_{23}t_{24}ψ_{12}`; `3→2`: `u_1t_{21}ψ_{123}`; `4→2`: `u_1t_{21}ψ_{1234}`; `5→3`: `−u_1t_{21}ψ_{1234}`; `5→4`: `u_1t_{21}ψ_{234}`; `6→5`: `u_1ψ_{12345}`; `7→6`: `r_2²t_{23}t_{24}ψ_{123456}` |

(`ψ_{i_1…i_r}` = the word `(i_1, …, i_r)` read from the source state; sl_5 ω_2: `checks/20_logs/modmaps_A4_w2*.log`.)

### 3.3 Composites [computed]

For every order-2 pair `J_m ⊂ J_k` with a single intermediate envelope, the composite
`G_{kl}(∅→∅)·G_{lm}(∅→∅)` is **zero modulo the image** of `d_m`, though not zero as an element. On every incomparable
square each path is non-zero modulo the image, and the two composites cancel **exactly** at `∅ → ∅` (sl_4 ω_2, D_4 ω_1,
D_4 ω_3; sl_5 ω_2 with both chain sets). So the induced complex of modules is strict: `φ∘φ = 0` as module maps.

This is automatic and carries no information beyond the existence of the brane. The order-2 Massey equation at the
source `∅` reads `Σ_l G_{kl}(∅→∅)G_{lm}(∅→∅) = −Σ_{|w|=1} g_{km}(∅→w)d_m(w→∅)`, which lies in the image. A change of
representative changes `G_{kl}(∅→∅)` by an element of the image, so the statement does not depend on the stored
representative.

### 3.4 All first-order records, and D_5 ω_5 step 0 [computed, `checks/20_first.py`; logs `checks/20_logs/first_records.log`, `first_D5_w5_s0.log`; data `checks/20_data/first_records.jsonl`]

On the 47 first-order records of `15_data` that carry a solution (sl_5 ω_2, including the data chain of `S_9→S_8`;
sl_6 ω_2; sl_6 ω_3; sl_7 ω_2; D_5 ω_1; D_5 ω_5, including the piece of step 1), formal and parameters 1:

* `G(∅→∅)` is **one term** `λ·ρ_p` at all 47.
* `Hom(Δ_{J'}, Δ_J)` in the degree of `G(∅→∅)` is **one-dimensional** at all 47, in both settings, and `G(∅→∅)` spans
  it: it is a module map, non-zero modulo the image.
  * The image of the differential in that degree is 0 at 46 of the 47 records over `R_pol`. At `D_5 ω_5` step 17 it is
    one-dimensional and does not contain `G(∅→∅)`, as F14_h0 found.
  * With parameters 1 the degree piece of `e_∅^{J'}Ae_∅^J` has dimension up to 7, and the image has dimension one less.
* **Over `R_pol` the bare diagram `ρ_p` is never a module map** (`Hom` in its degree is 0 at all 47). So the
  normalisation monomial is already forced at the level of `H_0`.
* `λ` is the **least** such monomial (no `λ/v` is a module map) at 44 of 47. At three records a smaller one exists:
  * `D_5 ω_1` step 0, `λ/t_{32}`. This is the extra `t_{32}` in 12's normalisation found by 14 §4.2 and 16 Prop. 1.4(ii).
  * `D_5 ω_5` step 2, `λ/t_{34}`.
  * `D_5 ω_5` step 17, `λ/t_{35}`.
* At all three the smaller normalisation **lifts to a chain map over `R_pol`**, constructed by the local lifting of §6
  and checked by direct composition at every source: `D_5 ω_1` step 0, 1522 terms, 256/256 sources; `D_5 ω_5` step 2,
  3648 terms, 1024/1024; step 17, 3648 terms, 1024/1024. So 12's normalisation is not the least at these three steps.
* Control: with `λ/t_{21}` at sl_5 step 0 the local lift fails at the first one-element vertex, as the H_0 test predicts.

**Where the normalisation comes from** [computed, `checks/20_lambda.py`, log `checks/20_logs/lambda_local.log`]. The
module-map condition is a family of conditions, one for each one-element vertex `{q}` of `S_{J'}`:
`d_{J'}({q}→∅)·mρ_p ∈ image of d_J`. For each, the admissible monomials `m | λ` form an up-set.
* On the records analysed, **only the vertex `{p}` imposes anything**: for `q ≠ p` the condition holds with `m = 1`.
* At `{p}` the up-set is **principal**, generated by `λ_min`. Exhaustive over the divisors of `λ` where there are at
  most 3000; otherwise greedy descent in three orders, all giving the same result.
* Both hold at **47 of 47 records**: 44 exhaustive, 3 by greedy descent (sl_7 ω_2 step 0, sl_6 ω_3 step 0, the D_5 ω_5
  step-1 piece). The resulting `λ_min` differs from 12's `λ` exactly at the three records listed above.

With 12's default chains the state of `{p}` in `S_{J'}` is the base state `e_∅` of `S_J`. So the condition is
`λ_min·[y_pρ_p] = 0` in `e_∅Δ_J`, where `y_p = d_{J'}({p}→∅)`: **the normalisation is the monomial annihilator, in the
base-state space `e_∅Δ_J` over `R_pol`, of the single class `[y_pρ_p]`** (`p` moved back and forth across the left block
and `W_L`). With parameters 1, `e_∅Δ_J` is one-dimensional, the dots act by 0, and the class vanishes. This is the
`H_0`-shadow of 16 Prop. 1.4: there, the dot-lemma monomials are those for which `f·id ≃ 0`, i.e. `f` kills the generator
of `M_u`.

So **the least normalisation of the gluing map is the least monomial `λ_min` for which `λ_min ρ_p` is a module map**
[computed: 47 records; at 44 it is 12's `λ`, whose lift is stored; at the other 3 the lift of `λ_min` was constructed]. It is decided by the vertices `|U| ≤ 1` alone.

**D_5 ω_5 step 0** (12's chains; no N-representative exists there, 15 §2). The module-level map **exists and is unique
up to scalar**:
* `Hom(Δ_{J'}, Δ_J)` in the degree of 12's normalisation `λ = r_2²r_3⁴r_4²r_5²t_{21}t_{23}t_{32}²t_{34}²t_{43}u_4t_{53}³` is
  one-dimensional, spanned by `λρ_{p1}`;
* `λ` is minimal among its divisors;
* with parameters 1 the Hom space is also one-dimensional.

Chain-level lift: **not obtained**. The local lift over `R_pol` with the strand-monotone ansatz and no linker
condition was stopped after 42 minutes without a result (RSS 3.4 GB while the machine was swapping;
`checks/20_logs/lift_D5_w5_s0_mono.log`). Steps 2 and 17 of the same case took 75 s each. With parameters 1 the
comparison theorem would give a lift if `S_J` is a resolution there; that was not tested (10 strands). What 15 refuted at step 0 is therefore a coordinate restriction (N), not the existence of the module map.

## 4. Task D — do the higher components carry information? [computed, `checks/20_homcplx.py`; logs `checks/20_logs/homcplx_*.log`]

For every pair `J_m ⊊ J_k` of order `n`, take the homology of the Hom complex `Hom(S_k, S_m)` in the internal degree
`π_k − π_m`. Raise `j` means components `U → U2` with `|U2| = |U| + j`; the differential is `f ↦ d_kf − (−1)^{j−n} f d_m`.
* `j = n − 1` is the **ambiguity group** of `g_{km}`: two solutions of its Massey equation differ by a cycle, and cycles
  are taken modulo boundaries `[d, h]`.
* `j = n − 2` is the **obstruction group**, where the class of `Σ_l g_{kl}g_{lm}` lives.
* For `n = 1`, `j = 0` gives `Hom_K(S_k, S_m)` in the gluing degree.

The ansatz is complete and homogeneous; ranks are taken mod `p = 2147483629`. A vanishing mod `p` is a vanishing over
ℚ. The non-zero values (all equal to 1) were confirmed over ℚ for sl_4 ω_2; elsewhere they equal the module `Hom` of §3.1,
which is computed over ℚ.

| case (pairs `J_m ⊊ J_k`) | `Hom_K` at first order | ambiguity groups, `n ≥ 2` | obstruction groups, `n ≥ 2` |
|---|---|---|---|
| sl_4 ω_2 (14), formal and params 1 | 1 at all 6 | **0 at all 8** | 0 except `S_4→S_1`: 1 |
| D_4 ω_1 (27), formal and params 1 | 1 at all 8 | **0 at all 19** | 0 except `S_5→S_2`: 1 |
| D_4 ω_3 (27), formal and params 1 | 1 at all 8 | **0 at all 19** | 0 except `S_5→S_2`: 1 |
| sl_5 ω_2 dump (40), formal and params 1 | 1 at all 12 | **0 at all 28** | 0 except `S_5→S_1`, `S_6→S_2`, `S_8→S_5`: 1 |
| sl_5 ω_2 canonical (40), formal and params 1 | 1 at all 12 | **0 at all 28** | 0 except `S_4→S_1`, `S_7→S_3`, `S_8→S_4`: 1 |

The non-zero obstruction groups are exactly the incomparable squares. There the group is
`Hom_K(S_k, S_m) = Hom(Δ_k, Δ_m)` (one-dimensional, §3.1), and the obstruction is the module-level composite, which
vanishes (§3.3). Consequences [computed on these five branes, over `R_pol` as well as over the Laurent ring]:

* **The brane is unique.** The first-order classes are fixed by §3, i.e. by the module maps up to scalars, with signs
  making each square's module composites cancel. Given them, the brane exists and is **unique up to gauge**.
  * Every obstruction vanishes and every ambiguity group is 0, so by induction on the order any two completions differ
    by a gauge transformation (Prop. 7.1).
  * The scalars are no freedom either. The cycle space of the Hasse diagram of `J(P)` has rank `E − V + 1` = 1, 1, 1, 3, 3,
    which is the number of squares. Each square's cancellation fixes its cycle invariant `c_{kl}c_{lm}/(c_{kl'}c_{l'm})`,
    so the remaining scalars are envelope rescalings.
* **All non-uniqueness found in 15 §5.3 is gauge.** The kernels of 15's systems at `S_7→S_4`, `S_9→S_6`, `S_9→S_7`
  (dump) and `S_3→S_0`, `S_6→S_2`, `S_9→S_6`, `S_9→S_7` (canonical) are null-homotopic, because the ambiguity group there is 0.
  The non-existence of N at `S_4→S_0` (dump) and `S_3→S_0` (canonical) is likewise a coordinate restriction: the
  obstruction group there is 0, so the Massey equation is solvable in the full space.
* **The non-root order-2 components of sl_5 ω_2 carry no module-level information.** These are `S_8→S_5` (dump) and
  `S_4→S_1`, `S_8→S_4` (canonical), with `J_k ∖ J_m` two commuting elements: they are the homotopies on incomparable
  squares.
  * The obstruction group there is the one-dimensional `Hom(Δ_k, Δ_m)`, and the module-level square commutes.
  * The component is unique up to gauge (ambiguity 0).
  * That it is non-zero in N says only that 15's first-order representatives do not make the square commute strictly;
    whether some gauge does is a chain-level question that the module data do not see. The squares `S_5→S_1`, `S_6→S_2`
    (dump) have zero stored components.
  * The non-root order-4 components (`S_7→S_0`, `S_9→S_4` dump; `S_6→S_0`, `S_9→S_2` canonical) have ambiguity and
    obstruction groups 0. They are pure gauge-dependent homotopies.

## 5. Task E — exactness and `H_0` of the module-level complex [computed, `checks/20_modcomplex.py`; logs `checks/20_logs/modcomplex_*.log`]

The complex `⊕_{ℓ(k)=j} Δ_k → ⊕_{ℓ(m)=j−1} Δ_m`, with maps `[a] ↦ [a·G_{km}(∅→∅)]`, is taken at every class of states
`s` as a complex of finitely presented `Pol(s)`-modules. Singular computes `H_j = modulo(Φ_j, N_{j−1}) / (Φ_{j+1} + N_j)` in
all degrees. As a cross-check, the whole stored brane (all orders) is taken at every class of states.

| case, parameters 1 | classes | exact at every `ℓ ≥ 1` | `H_0` |
|---|---|---|---|
| sl_4 ω_2 | 54 of 180 states | yes, every class | non-zero only at the class `{W_L 2 3 1 2 W_R, W_L 2 1 3 2 W_R}`: one-dimensional at each, `q`-degree 0, dots act by 0 |
| D_4 ω_1 | 324 of 5040 | yes, every class | non-zero only at the class `{W_L 1 2 4 3 2 1 W_R, W_L 1 2 3 4 2 1 W_R}`: one-dimensional at each, `q`-degree 0 |
| sl_5 ω_2 (dump chains) | 378 of 5040 | yes, every class | non-zero only at the class of `W_L 2 3 1 2 4 3 W_R` (5 states: `W_L w W_R` for the 5 linear extensions `w` of `P`): one-dimensional at each, `q`-degree 0 |
| sl_5 ω_2 (canonical chains) | 378 of 5040 | yes, every class | the same class, one-dimensional at each state, `q`-degree 0 |

`Φ∘Φ = 0` modulo relations at every class. For sl_4 ω_2 the whole brane gives the same answer at all 54 classes: exact in
degrees > 0, with `H_0` one-dimensional at the same class.

**So with parameters 1 the module-level complex is a resolution of a simple module `L`.** `L` is one-dimensional at each
state `W_L w W_R`, `w` the colour word of a linear extension of the minuscule poset `P` (all black strands between the
red strands), and zero elsewhere; dots act by 0; `q`-degree 0. Its total dimension is the number of linear extensions:
2 (sl_4 ω_2), 2 (D_4 ω_1), 5 (sl_5 ω_2). These states form one class of isomorphic idempotents. This is the analogue of
02 Theorem 8.1 (ω_1: `L` at `W_1 1 2 ⋯ n W_n`, one linear extension). [computed: sl_4 ω_2, D_4 ω_1, sl_5 ω_2]

**Over `R_pol` (formal parameters):**
* sl_4 ω_2: the module complex is non-exact at 7 classes (at `ℓ = 2, 3, 4`), and the whole brane is non-exact in
  degrees 1–4 at 11 classes;
* D_4 ω_1: the module complex is non-exact at 24 classes; sl_5 ω_2 (dump): at 36 classes.

So **over the polynomial ring the cup brane is not a resolution of a module**: its homology has torsion in positive
degrees, which dies over the Laurent ring.

## 6. Task G — effective lifting [computed, `checks/20_lift.py`; logs `checks/20_logs/lift_*.log`]

**Algorithm: the comparison theorem made effective, locally.**
* *Input:* only the generators `G_{km}(∅→∅)` of the module maps, one term each (§3).
* *Local solves, at parameters 1:* take the pairs `J_m ⊊ J_k` in increasing order `n`, and the source vertices `U` of
  `S_k` in increasing `|U|`. At each, solve the linear system
  `Σ_{U2} X(U→U2)d_m(U2→w) = −Σ_{U'} d_k(U→U')g_{km}(U'→w) − Σ_l Σ_{U''} g_{kl}(U→U'')g_{lm}(U''→w)` for all `w`.
  The unknowns are the complete degree pieces of `e_UAe_{U2}`, `|U2| = |U| + n − 1`; any particular solution will do.
* *Solvability:* at every vertex it is exactly
  * the exactness of `e(s_U)S_m` in degree `|U| + n − 2 ≥ 1`;
  * in degree 0, the module-map condition (`n = 1`) resp. the vanishing of the module composites (`n = 2`).

  With parameters 1 both hold in every case computed (§§1, 3).
* *Back to `R_pol`:* restore the forced Laurent monomial of every term (Lemma 1.1(b)), then rescale `S_k` by
  `p^{|J_k|·M}`, with `M` the largest negative exponent of each parameter. This is a conjugation, so `D² = 0` is kept,
  and every coefficient becomes polynomial. The result is a twisted complex over `R_pol`.
* *Over `R_pol` directly:* the same local solves work there whenever no local system meets the torsion of §1.4. A
  solution found is always valid; a failure is inconclusive.

It is an **algorithm, not a formula**: per-vertex linear algebra over ℚ, with no normal form, no global hom space and no
choice beyond a particular solution per vertex.

**Closed-form alternatives, and why they are not used.**
1. *An explicit contracting homotopy of `e(s)S` onto `e(s)Δ`.* For ω_1, `e(s)S_k` is a Koszul complex on a sequence of
   linear forms that becomes the dot variables after a triangular unit change over the Laurent ring (02 §8), so the
   Koszul contraction is explicit. With repeated colours the only closed form available is 06 Prop. 9.1–9.3: after
   localising at the discriminant `Δ`, the intertwiner comparison map identifies `e(s)S` with a sum of Koszul complexes.
   That contraction has `Δ^{−1}` in it, so the lifts it produces have denominators in the dots; they cancel only up to
   homotopy, not term by term.
2. *The division constructions of 14/16.* These give the first-order components by formula, but only in their range:
   one twin with a free linker, and (Div*) open. They give no higher components.
3. *The `H_0` data themselves are closed:* `G(∅→∅) = λ_minρ_p`, with `λ_min` the monomial annihilator of one class
   (§3.4). The lift is the only non-closed step.

| case | local systems (max unknowns) | time | `D² = 0` at params 1 (every component, every source) | `D² = 0` over `ℚ[r,t,u]` after rescaling (`M`) |
|---|---|---|---|---|
| sl_4 ω_2 | 159 (18) | 1 s | yes; negative control detected | yes (`u_2`) |
| D_4 ω_1 | 1176 (140) | 39 s | yes; negative control detected | yes (`u_1t_{21}`) |
| D_4 ω_3 | 1176 (140) | 46 s | yes; negative control detected | yes (`t_{23}u_3`) |
| sl_5 ω_2 dump | 1726 (165) | 56 s | yes; negative control detected | yes (`r_3t_{21}t_{23}t_{32}t_{34}`) |
| sl_5 ω_2 canonical | 1726 (165) | 58 s | yes; negative control detected | yes (`t_{21}t_{23}t_{32}`) |

The `R_pol` check is exact: 15_load's `massey_defect`, with no specialisation. Single first-order components lifted over
`R_pol` directly: sl_5 ω_2 steps 0, 1; D_5 ω_1 step 0 (with `λ/t_{32}`); D_5 ω_5 steps 2 and 17 (with `λ/t_{34}`,
`λ/t_{35}`), §3.4. Every success is verified by direct composition, so an incomplete ansatz could only cause a
failure, never a false success. The whole-brane lifts were rerun with the non-truncating enumerator, with identical
results.

**Cost estimate.** One local system per (pair, source vertex), i.e. `#{J_m ⊊ J_k}·2^{|P|}`. Each has at most a few hundred
unknowns: 18 in sl_4; 693 at D_5 ω_1 step 0 over `R_pol`; 300 at D_5 ω_5 step 2 with the monotone ansatz. The time is
dominated by the klrw products: 1 s (sl_4), about 1 min (D_4, sl_5), 80–110 s per first-order component with 1024
vertices. For sl_6 ω_2 (90 pairs × 256 vertices) and D_5 ω_1 (44 × 256) whole branes, expect minutes to an hour; not run.
By contrast 15's global solves needed up to 16 GB.

## 7. Task F — verdict

**Proposition 7.1 [proved; standard obstruction theory].** Let `{S_k}` be complexes of projectives indexed by a finite
poset with a length function, and let first-order components be given that are chain maps up to sign, with order-2
Massey equations solvable. Suppose that for every pair of order `n ≥ 2` the Hom-complex homology vanishes at raise `n − 1`
(ambiguity), and at raise `n − 2` for `n ≥ 3` (obstruction), in the relevant internal degree. Then a twisted complex with
these first-order components exists. Any two such, with first-order components homotopic to the given ones, are
isomorphic by a gauge transformation `exp(h)` that is the identity on the diagonal.

*Proof.* Induct on the order. At order `n` the right-hand side is a cycle (standard), and it is a boundary because
`H_{n−2} = 0` (for `n = 2` by hypothesis). Two solutions differ by a cycle, which is a boundary `[d, h]` because
`H_{n−1} = 0`. The gauge `exp(h)` with `h` of order `n` changes nothing below order `n`, and makes the order-`n` components
agree. A homotopy of a first-order component is a gauge of order 1. ∎

If every `S_m` is a projective resolution of `Δ_m` in the relevant degrees, all these groups at raise `≥ 1` are
`Ext^{<0} = 0`. They vanish automatically, and the only input left is `Hom(Δ_k, Δ_m)` at the first two orders.

**(H-mod), in the form the evidence supports** (parameters invertible: Laurent ring, or any field with non-zero
parameter values, by Lemma 1.1):
(a) every one-stack cube `C(w)` is a projective resolution of a one-dimensional-per-state simple `L_w`;
(b) every envelope `S_J` resolves `Δ_J = Ind(L_{w_L} ⊠ L_{w_R})`;
(c) `Hom(Δ_{J'}, Δ_J)` in the gluing degree is one-dimensional, spanned by `ρ_p`. More generally, in the brane degree
`Hom(Δ_k, Δ_m)` is one-dimensional exactly for adjacent pairs and incomparable squares, and zero otherwise;
(d) the cup brane is the unique twisted complex (up to gauge and envelope rescaling) whose first-order components induce
these maps, i.e. the total complex of resolutions of the strict complex `⊕_{ℓ = j} Δ_k → ⊕_{ℓ = j−1} Δ_m`;
(e) that complex is exact except at `ℓ = 0`, where `H_0 = L` is simple, one-dimensional at each state `W_L w W_R`
(`w` a linear extension of `P`), dots acting by 0, `q`-degree 0: a **BGG-type resolution of `L` by the standard-type
modules `Δ_μ`**.

**Over the polynomial ring `R_pol`**, on which the stored branes live: (a), (b), (e) are **false**, (c) holds with the
normalisation `λ_min` forced at `H_0`, and (d) holds in the cases computed, because the torsion misses the relevant degrees.

| statement | status |
|---|---|
| Lemma 1.1 (parameters 1 = generic = Laurent) | **[proved]** |
| Prop. 7.1 (obstruction theory; uniqueness given the vanishing) | **[proved]** (standard) |
| (a) with parameters 1 | **[computed]**: 46 one-stack words of sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2, all states |
| (b) with parameters 1 | **[computed]**: sl_4 ω_2, all envelopes and states; D_4 ω_1, 240 and sl_5 ω_2, 200 sampled (envelope, class) pairs |
| (a), (b) over `R_pol` | **[refuted]**: `H_1 ≠ 0` (sl_4 ω_2 `S_1` at `e_∅`, a Tor class annihilated by `u_2`; every word with a repeated colour) |
| (c) | **[computed]**: all pairs of 5 branes, both settings; 47 first-order records; D_5 ω_5 step 0 |
| bare `ρ_p` is not a module map over `R_pol`; `λ_min` = least monomial making it one, and it lifts | **[computed]**: 47 records + D_5 ω_5 step 0; `λ_min < λ` at D_5 ω_1 s0, D_5 ω_5 s2, s17, lifted at all three |
| first-order components zero on `H_0` | **[refuted]**: none exists (all records and branes) |
| strictness of the module complex | **[proved]** (automatic, §3.3); checked on 5 branes |
| (d): ambiguity groups 0, obstruction groups 0 off the squares | **[computed]**: 5 branes, over `R_pol` and with parameters 1 |
| all non-uniqueness of 15 §5.3 is gauge; non-root components are square homotopies | **[computed]**: sl_5 ω_2, both chain sets |
| (e) with parameters 1 | **[computed]**: sl_4 ω_2, D_4 ω_1, sl_5 ω_2 both chain sets (all classes) |
| (e) over `R_pol` | **[refuted]**: the brane has torsion homology in degrees 1–4 (sl_4 ω_2) |
| effective lift from the module maps (§6) | **[computed]**: 5 whole branes, `D² = 0` exactly over `R_pol` |

**Conjecture 7.2.** (a), (b), (c), (e) hold over the Laurent ring for every minuscule `(g, ω_k)`. Then (d) follows from
Prop. 7.1 with no further vanishing statement, and the brane is the BGG-type resolution of `L`.

**What a theorem "the cup brane is the unique twisted complex of stable envelopes with these `H_0` maps" needs.**
* Over the Laurent ring:
  1. *one-stack exactness:* `H_{>0}(C(w)) = 0`. 06 Cor. 9.4 proves this after localising at the discriminant `Δ`, for
     multiplicity ≤ 2. What remains is that `H_{>0}` has no `Δ`-torsion; this is the only genuinely new vanishing
     statement;
  2. *exactness of induction*, i.e. freeness of `A` over the separated subalgebra (from the basis theorem, F1; for two red
     strands see `PROOFS.md` §2½);
  3. `Hom(Δ_{J'}, Δ_J)` of rank one in the gluing degree;
  4. `Hom(Δ_k, Δ_m) = 0` in the brane degree for non-square pairs of order 2. Only needed if one wants strictness for free;
     strictness is automatic once the brane exists.
* Over `R_pol` there is no resolution statement to use. One needs the vanishing of the specific Hom-complex groups of §4
  (true in the cases computed), or one works over the Laurent ring and rescales (§6).

**Literature.** For the cyclotomic tensor product algebras `T^λ`, standard modules and their properties are developed in
Webster, *Knot invariants and higher representation theory* (Mem. Amer. Math. Soc. 250 (2017), no. 1191; arXiv:1309.3796;
bibliographic data from memory, not re-checked). I have **not** checked whether its statements apply here, and I do not
cite theorem numbers:
* the algebra of this project is the deformed KLRW algebra without cyclotomic quotient. The base state `e_∅` (all
  black strands left of the red strand) may be of the kind a cyclotomic quotient kills, depending on the left/right
  convention; this was not checked;
* the parameters are polynomial, not units.

The comparison theorem and the obstruction theory of twisted complexes used in §4 and Prop. 7.1 are standard homological
algebra.

## Status

**Proved.** Lemma 1.1; Prop. 7.1; the automatic strictness of the module complex (§3.3); the local solvability criterion of
§6 (the comparison theorem).

**Computed** (exact over ℚ unless "mod `p`"):
* Task B: §§1.2–1.4, including the counterexample over `R_pol`, checked twice;
* Tasks A, C: §§2–3, five branes, 47 records and D_5 ω_5 step 0;
* Task D: §4, ranks mod `p` (vanishing ⇒ vanishing over ℚ);
* Task E: §5 (sl_4 ω_2, D_4 ω_1, sl_5 ω_2 both chain sets);
* Task G: §6, five whole branes over `R_pol`, three first-order components with smaller normalisation;
* the normalisation analysis of §3.4 (47 records).

**Refuted.** (H-mod) over the polynomial ring as stated (envelopes are not resolutions; neither is the brane). Also
refuted: "some first-order components are zero on `H_0`".

**Not done / pending.**
* the sl_6 ω_2 brane in Tasks A, C; Tasks D, E, G for D_5 ω_1 and sl_6 ω_2;
* D_5 ω_1 brane, Task C beyond the partial run of §3.1;
* D_5 ω_5 step 0 chain-level lift (see §3.4 for the state at hand-back);
* exactness of the D_5 ω_5 envelopes (10 strands; not attempted);
* a proof of Conjecture 7.2.

**Failed attempts.** The D_5 ω_5 step-0 lift (stopped, §3.4); the D_5 ω_1 Hom run (stopped, §3.1). Three code issues
were fixed:
* klrw's `braids_by_states` enumerates all braids out of a state (2.7 GB at 10 strands), so it was replaced and checked;
* Singular's `vdim` ignores free trailing components; this is guarded, and the results are unchanged;
* `Space.piece` dropped coordinates with more than 8 dots without warning; it now raises, and Tasks D and G were rerun
  with identical results.

## Scripts (`proofs/checks/`, `sage -python`)

| script | content |
|---|---|
| `20_lib.py` | `OneStack`, `TwoStack`, state classes, `braids`, `EComplex` (`e(s)C` over the dot ring), Singular export (exactness, `d²`, `H_0` dimension and graded basis, annihilators) |
| `20_stacks.py` | Task B, one-stack cubes of all stack words of a brane, all state classes |
| `20_envelopes.py` | Task B, two-stack envelopes, all or sampled state classes |
| `20_counterexample.py` | Task B, the `R_pol` counterexample by linear algebra in one multidegree |
| `20_modmaps.py` | Tasks A, C: placement, Hom between the `Δ`'s in the brane degree (all pairs), module maps, composites |
| `20_first.py` | Task C on the first-order records and on steps without a record (D_5 ω_5 step 0); minimality of `λ` |
| `20_homcplx.py` | Task D: Hom-complex homology (ambiguity / obstruction groups) |
| `20_modcomplex.py` | Task E: the module complex and the whole brane at every class of states |
| `20_lift.py` | Task G: the local lift from the module maps; Laurent restore and polynomial rescaling; single steps over `R_pol` |
| `20_lambda.py` | Task C(3): the local `H_0` conditions behind the normalisation monomial |
