# 20 — The cup brane at the level of modules: a test of (H-mod)

## REVISION NOTES (post-referee; keep at the top)

* **2026-11-29, after the referee report `R20_referee.md`** (scripts `checks/R20_*.py`, logs `checks/R20_logs/`): no fatal
  error; repairable points R1–R4, cosmetic points C1–C8, two strengthenings. All are repaired below. Text written or rewritten
  after the report is marked ***post-referee***. Nothing is renumbered; the only new label is Expectation 7.3. The fixer's
  scripts are `checks/F20_lift.py`, `checks/F20_env.py` and `checks/F20_batch.sh`, with logs in `checks/F20_logs/`. Every run
  went through `R20_guard.py` (timeout, killed above 11.5 GB). Nothing was written to `20_data/`.
* **R1** (§6, Status: "5 whole branes rebuilt, `D² = 0` exactly over `ℚ[r,t,u]`"). Corrected in §6, the §7 table and the
  Status. The §6 algorithm rebuilds the brane **over the Laurent ring**. The polynomial complexes obtained from it by rescaling
  with `M` are a **different object** over `ℚ[r,t,u]`: their first-order components are `M·λρ_p`, and `M` depends on the
  per-vertex particular solutions. The lift run **directly over `ℚ[r,t,u]`**, from 12's stored generators `λρ_p`, is entered
  as follows:
  * the referee's test: whole `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2` (dump) branes;
  * the fixer, with 20's own `Lifter` in mode `formal`, a second implementation (`F20_lift.py`): extended to `D_4 ω_3` and
    `sl_5 ω_2` (canonical chains), and the referee's three cases repeated.
  All succeed, with `D² = 0` exactly over `ℚ[r,t,u]` (§6.1).
* **R2** (§6 "solvability … is exactly …; both hold in every case computed"). Restated: exactness of the target envelope is a
  **sufficient condition**, and §6.2 says where it is computed. It is computed completely for `sl_4 ω_2` (20), for `D_4 ω_1` (the
  referee, all 324 classes) and for `D_4 ω_3` (the fixer, all 324 classes, `F20_env.py`). It is sampled for `sl_5 ω_2` with the
  dump chains (20 of 378 classes per envelope). It is not computed for `sl_5 ω_2` with the canonical chains. Elsewhere the lift
  is verified only after the fact. *Correction of the report:* R20 §A.2 and R2 say that `D_4 ω_3` and both chain sets of
  `sl_5 ω_2` "remain sampled". In fact 20 had computed **no** two-stack envelope of `D_4 ω_3` or of the canonical `sl_5 ω_2`
  chains: only their one-stack words (§1.2) were computed. `D_4 ω_3` is now complete.
* **R3** (§7 "what a theorem needs"). The list is completed: non-zero path composites on every square; the class of twisted
  complexes (indexed by the order ideals, in the brane's degrees); the non-triviality of the first-order classes; beyond
  multiplicity 2 the localised exactness of 06 Cor. 9.4 is itself unproved, and cyclic stacks have no tree cube; the descent
  from the Laurent ring to `ℚ[r,t,u]` has no argument. **Conjecture 7.2 is restated** with the scope the evidence supports
  (multiplicity ≤ 2, over the Laurent ring). The general minuscule case is now **Expectation 7.3**, labelled as such.
* **R4** (§3.4, `D_5 ω_5` step 0). "Therefore a coordinate restriction" is removed. What is known is stated instead: the module
  map exists and is unique up to scalar; no chain-level map in 12's normalisation is known; front 17 reports a component outside
  N (`D² = 0` at 12 of 12 sampled sources, `H_0` test not completed).
* **C1** "simple" (§§1.2, 5, 7(e)): free of rank one at each state over the Laurent ring, simple over a field with non-zero
  parameters. The referee's verification that the `H_0` state class is exactly `{W_L w W_R : w a linear extension}` is entered
  (§5). **C2** the "confirmation via §3.1" in §4 is withdrawn and replaced. **C3** §5's "over `R_pol` the cup brane is not a
  resolution" rests on `sl_4 ω_2`; for `D_4 ω_1` and `sl_5 ω_2` only the module complex was computed over `ℚ[r,t,u]`. **C4**
  "every word with a repeated colour" means the 16 of the 46 words tested that repeat a colour. **C5** the bare `ρ_p` *is* a
  module map at `sl_4 ω_2` `S_5→S_4` (`λ = 1`); "least" was shown among the divisors of `λ`, and by the referee in the full
  monomial order at 10 steps. **C6** the class of twisted complexes is now in Prop. 7.1. **C7** the "`q/2`" remark is replaced
  (it depended on the basis). **C8** "exactly" → "if" (§6). Also from R20 §B: Lemma 1.1's hypotheses are stated explicitly
  (`κ^×` divisible; data homogeneous for the full multigrading `G`). Prop. 7.1's remark now needs only the *target* envelopes
  to be resolutions. "Because the torsion misses the relevant degrees" is replaced by what was computed.
* **Strengthenings, entered as referee results.** (S1) The ideal `I = {f ∈ ℚ[r,t,u] : fρ_p is a module map}` is principal,
  `I = (λ_min)`, at 10 steps (§3.4). (S2) In `sl_4 ω_2` the gauge spaces of order ≥ 2 are empty, so the higher components are
  literally unique, not just unique up to gauge (§4).
* **Disagreements with the report.** (i) The point on `D_4 ω_3` / canonical `sl_5 ω_2` under R2 above: those envelopes were not
  computed at all, rather than sampled. (ii) R20 §B.5 says that at each of the 10 steps "exactly one one-element vertex
  constrains" `I`. At `sl_4 ω_2` `S_5→S_4`, where `I = (1)`, none does (R20's own `lambda_A3_w2.log`), so the right statement is
  "at most one". Neither changes a conclusion of the report.

## RESUME NOTES (keep at the top; saved after every result)

* **Front.** Test (H-mod): envelopes `S_μ` are resolutions of `Δ_μ = H_0(S_μ)`; the brane is the total complex of a
  strict complex of the `Δ_μ` with canonical maps (a BGG-type resolution of a simple module); higher components are
  comparison-theorem homotopies. Tasks A–G of the brief (G added by the coordinator: effective lifting).
* **State (2026-11-29).** All tasks done on sl_4 ω_2, D_4 ω_1 and sl_5 ω_2 (both chain sets). D_4 ω_3 had Tasks A, C,
  D, G and the one-stack part of B, but not E. C was also run on all 47 first-order records and on D_5 ω_5 step 0.
  The verdict is §7, the Status at the end. ***Post-referee:*** refereed (R20) and revised (REVISION NOTES above). The
  revision adds the `D_4 ω_3` envelopes at all classes and the direct `ℚ[r,t,u]` lifts of all five whole branes (§§1.3,
  6.1, 6.2).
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

**Lemma 1.1 [proved; hypotheses made explicit post-referee].** Let `Λ ⊂ G` be the sublattice spanned by the degrees of the
parameters. Hypotheses:
* (H1) **the unit group of the field is divisible**. This holds for every algebraically closed `κ ⊇ ℚ`. It does not hold for
  `ℚ`, see the remark below;
* (H2) **the data are fully homogeneous**. Every element used (differentials, gluing maps) is homogeneous for the whole
  multigrading `G` (the `q`-degree and all parameter scalings), with consistent vertex degrees `D(U)`. Homogeneity for `q` alone
  is not enough. For the stored branes, (H2) is Task A's placement (§2).

(a) Assume (H1), (H2). For every `c ∈ (κ^×)^{params}` there is a graded algebra isomorphism `A_c ≅ A_1` (`A_c` = the algebra
with the parameters specialised to `c`). Every complex `C` built from such elements (envelopes, gluing maps) satisfies
`C_c ≅ C_1` as complexes of graded modules, fixing idempotents and the `q`-grading. (b) Assume (H2). Over the Laurent ring
`R = ℚ[params^{±1}]`, for every multidegree `g ∈ G`, `(C ⊗ R)_g ≅ (C_1)_{[g]}` as complexes of ℚ-vector spaces, where `[g]` is
the class of `g` in `G/Λ`.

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
The "rand" runs reproduced "one" on every class where both ran.

***Post-referee remarks.***
* *(H1) is needed.* For `sl_4 ω_2`, `G/Λ = ℤ² ⊕ (ℤ/2)⁴` (R20, `R20_logs/counter.log`; 10 parameters, rank 10 in klrw's `ℤ¹²`),
  so a character of `Λ` with values in `ℚ^×` need not extend to `G`. Over `ℚ` with non-square values the algebras `A_c` need
  not be isomorphic to `A_1`. Every rank in question is invariant under the extension `ℚ ⊂ ℚ̄`, however, so the *numerical*
  conclusions (exactness, `H_0`, `Hom` and Hom-complex dimensions, solvability of the local systems of §6) hold for every
  non-zero rational specialisation.
* *What (a), (b) do not cover:* `ℚ[r,t,u]`; specialisations with some parameter `0`; data homogeneous only for `q`.
* *The grading that survives.* `G/Λ` has free rank 2. On the degrees of dots and crossings the second free coordinate is
  determined by `q`, but how depends on the basis. In the basis `(q, ε_0)` of R20 §B.1, dots have degree `(2, 2)` and crossings
  `(±1, ±1)` or `(−2, −2)`. (The first version said "`q/2`", a statement that depends on the basis.) So with parameters 1
  only the `q`-grading and torsion (parity) classes survive.

### 1.2 One-stack cubes [computed, `checks/20_stacks.py`; logs `checks/20_logs/stacks_*.log`, data `checks/20_data/stacks_*.json`]

For every stack word occurring in the stored branes (left words with red `k_L`, right words with red `k_R`), the
one-stack cube `C(w)` (one red strand, tree formula, 06_lib), at **every** class of states:

| case | words (red) | states / classes of the longest word | params 1: exact in degrees > 0 | params 1: `H_0` | `R_pol`: exact in degrees > 0 |
|---|---|---|---|---|---|
| sl_4 ω_2 | `2, 21, 23, 213, 2132` (2) | 60 / 27 | every class, every word | **one-dimensional**, only at the class of `e_∅`, `q`-degree 0 | all words except `2132` (4 classes, degree 1) |
| D_4 ω_1 | `1, 12, 123, 124, 1234, 1243, 12342, 12432, 123421, 124321` (1) | 1260 / 162 | every class, every word | same | fails exactly for the words with a repeated colour: `12342`, `12432` (4 classes each), `123421`, `124321` (12 each) |
| D_4 ω_3 | `3, 32, 321, 324, 3214, 32142, 321423` (3) | 1260 / 162 | every class, every word | same | fails for `32142` (4), `321423` (12) |
| sl_5 ω_2, dump chains | left (2): `2, 21, 23, 213, 234, 2341, 2132, 21324, 213243`; right (3): `3, 32, 34, 321, 324, 3214, 3243, 32143, 321432` | 1260 / 162 | every class, every word | same | fails exactly for the words with a repeated colour (`2132`, `3243`, `21324`, `32143`: 4 classes each; `213243`, `321432`: 12 each) |
| sl_5 ω_2, canonical chains | in addition `2134, 3421, 3423, 342, 34231, 342312` | 1260 / 162 | every class, every word | same | of the six new words exactly those with a repeated colour fail: `3423`, `34231` (4 classes each), `342312` (12) |

Controls: `d² = 0` in Singular at every class; for every word of length ≥ 2 the cube with its top vertex removed is
detected as non-exact at `h = top − 1` (for the one-letter words the control is vacuous).

***Post-referee (C4).*** 46 words were tested: 5 for `sl_4 ω_2`, 10 for `D_4 ω_1`, 7 for `D_4 ω_3`, 18 for `sl_5 ω_2` with the
dump chains and 6 more with the canonical chains. 16 of them repeat a colour (1, 4, 2, 6, 3), and over `R_pol` exactly these 16
are non-exact (`20_logs/stacks_*.log`). This says nothing about words that were not tested. The repeated colour need not be the
red one: in `D_4 ω_1`, `12342` (red 1) repeats colour 2 (R20 §B.4).

**Consequence [computed on these 46 words].** With parameters 1 (equivalently generic, or Laurent) each of these
one-stack cubes is a projective resolution of a module `L_w`. `L_w` is concentrated on the class of `e_∅(w)`: all black
strands left of the red strand, outermost leftmost, and the states obtained from it by the degree-0 isomorphisms. It is zero at
every other state, and the dots act by 0. ***Post-referee (C1):***
* over the Laurent ring, `L_w` is **free of rank one** over `R_L` at each state of that class;
* over a field with non-zero parameter values (parameters 1, or generic), `L_w` is one-dimensional at each state of the class
  and **simple**. Every non-zero submodule `M` has `Me(s) = L_we(s)` at some state `s` of the class, and the invertible
  crossings joining the states of the class carry this to every state.

Over `R_L` itself `L_w` is not simple, since `R_L` is not a field. 02 Thm. 8.1 states this correctly for `ω_1`.

### 1.3 Two-stack envelopes [computed, `checks/20_envelopes.py`; logs `checks/20_logs/envelopes_*.log`]

* **sl_4 ω_2, all six envelopes, all 54 classes of the 180 states**: with parameters 1 every envelope is exact in
  degrees > 0 at every class; over `R_pol` every envelope is non-exact at some classes (`S_0`: 12, `S_1`: 8,
  `S_2`–`S_4`: 5, `S_5`: 4).
* **D_4 ω_1, all eight envelopes, 30 random classes each** (of 324 classes of 5040 states): parameters 1 exact at all
  240; `R_pol` non-exact at some classes of 7 of the 8 envelopes.
* **sl_5 ω_2 (dump chains), all ten envelopes, 20 random classes each** (of 378 classes of 5040 states): parameters 1
  exact at all 200; `R_pol` non-exact at some classes of 5 of the 10 envelopes.

***Post-referee: coverage of the two-stack envelopes at parameters 1*** (needed for §6.2):

| case | envelopes × classes | computed | result |
|---|---|---|---|
| `sl_4 ω_2` | 6 × 54 | **all** (20; reproduced by R20, `R20_logs/env_A3_w2.log`, with an Euler-characteristic control) | exact in degrees ≥ 1 everywhere |
| `D_4 ω_1` | 8 × 324 | **all**, by the referee (`R20_env.py --fast`; `R20_logs/env_D4_w1_S0.log`, `env_D4_w1_S1to7.log`); 20 had sampled 30 classes per envelope | exact in degrees ≥ 1 everywhere; Euler checks pass |
| `D_4 ω_3` | 8 × 324 | **all**, by the fixer (`F20_env.py`, the referee's machinery; `F20_logs/env_D4_w3_S*.log`); not computed in 20 | exact in degrees ≥ 1 everywhere; Euler checks pass (details below) |
| `sl_5 ω_2`, dump chains | 10 × 378 | **sampled**: 20 classes per envelope, 200 of 3780 pairs (20) | exact at all 200 |
| `sl_5 ω_2`, canonical chains | 10 × 378 | **not computed** (only the one-stack words, §1.2) | — |

*`D_4 ω_3` details (fixer; `F20_batch.sh env`, logs `F20_logs/env_D4_w3_S0.log` … `S7.log`, JSON `F20_logs/env_D4_w3_S*.json`).*
* Coverage: all 8 envelopes × all 324 classes of the 5040 states, at parameters 1, one envelope per process (233–503 s each,
  peak 4.1 GB).
* Result: **exact in degrees ≥ 1 at every class**, with `d² = 0` at every class. No Singular error and no incomplete answer
  (every degree with `C_h ≠ 0` received a verdict). The Euler-characteristic control `Σ(−1)^h HS(C_h) = HS(H_0)` held at every
  (envelope, class), in the form of R20: generator series times `(1 − q²)^{−6}`, 6 dot variables.
* `H_0 ≠ 0` at 3, 6, 16, 11, 11, 13, 4, 1 classes (`S_0`, …, `S_7`). These are the same numbers as R20's for `D_4 ω_1`.
  Examples: `S_0`, one-dimensional at the classes of `W_3 3 2 1 4 2 3 W_3` (`q^0`), `3 2 1 4 2 W_3 3 W_3` (`q`),
  `3 2 1 4 2 3 W_3 W_3` (`q²`); `S_7`, only at `3 2 1 4 2 3 W_3 W_3` (`q^0`).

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
   `(u_2, t_{23}x_{2,2} + t_{32}x_{3,1}, t_{12}x_{1,1} + t_{21}x_{2,2})`. ***Post-referee (C4):*** likewise each of the 16 words of
   §1.2 that repeat a colour. This is a statement about the 46 words tested, not about all words.

In every case the higher homology over `R_pol` is torsion (it vanishes with parameters 1, hence over the Laurent ring
by Lemma 1.1). ***Post-referee:*** in the five branes it does not show up in the Hom-complex groups the gluing problem
needs, which were computed over `R_pol` in §4. This is a computed fact about these five branes; no argument explains it.

*Referee's reproduction (R20 §B.4, `R20_counter.py`, `R20_logs/counter.log`).* R20 built `S_1` by hand as the Koszul cube of
identity moves, with no 12_lib/20_lib code. It found `d² = 0`, `z` a cycle that is not a boundary over `R_pol`
(`dim C = (3, 4)`, rank 3, `H_1(g) = 1`) and a boundary in the Laurent class (`dim C = (11, 19, 9, 1)`). By its own Singular
script, `Ann H_1` is as stated. Consistency: 02 Thm. 8.1 is over the Laurent ring, and 06 Cor. 9.4 inverts all parameters and
`Δ`. The `u_2`-torsion dies when `u_2` is inverted, so there is no contradiction.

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
* **Over `R_pol` the bare diagram `ρ_p` is a module map at none of the 47 records** (`Hom` in its degree is 0 at all 47). So
  at these records the normalisation monomial is already forced at the level of `H_0`. ***Post-referee (C5):*** this does not
  hold in general. At `sl_4 ω_2` `S_5→S_4`, 12's `λ` is `1` (§3.2), and the bare `ρ_p` is the module map there: the ideal of
  admissible normalisations is `I = (1)` (R20, `R20_logs/lambda_A3_w2.log`). The `sl_4 ω_2` brane is not among the 47 records.
  What holds in general is that the normalisation is *decided* at `H_0`; it need not be non-trivial.
* `λ` is the **least** such monomial (no `λ/v` is a module map) at 44 of 47. ***Post-referee (C5):*** the admissible
  monomials form an up-set, because the parameters are central: if `mρ_p` is a module map, so is `m'mρ_p`. So "no `λ/v` is a
  module map" proves that `λ` is the least admissible monomial **among the divisors of `λ`**. Every proper divisor divides some
  `λ/v`, so single divisions suffice. It does not exclude an admissible monomial that does not divide `λ`; the referee's
  result (S1) below does, at 10 steps. At three records a smaller one exists:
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
  step-1 piece). The resulting `λ_min` differs from 12's `λ` exactly at the three records listed above. (The greedy-descent
  caveat concerns only these per-vertex sets at the three records. The global minimality among divisors of `λ` needs only
  the single divisions, see above.)

***Referee result (S1; R20 §B.5, `R20_lambda.py`, logs `R20_logs/lambda_A3_w2.log`, `lambda_first.log`).*** The ideal
`I = {f ∈ ℚ[r,t,u] : fρ_p is a module map}` was computed over the **whole** polynomial ring (Singular: quotient and
elimination of the dots, intersected over the one-element vertices). `I` is a monomial ideal, because the parameter degrees
are independent. It was computed at 10 steps: the 6 of `sl_4 ω_2`, `sl_5 ω_2` step 0, `D_5 ω_1` step 0 and `D_5 ω_5`
steps 2, 17. At all 10, **`I` is principal, `I = (λ_min)`**: `(λ)` at the `sl_4` steps (`(1)` at `S_5→S_4`) and at `sl_5`
step 0, and `(λ/t_{32})`, `(λ/t_{34})`, `(λ/t_{35})` at the other three. So at these steps `λ_min` is least in the full monomial
order, not only among the divisors of `λ`. At each of them at most one one-element vertex imposes a condition. That is
exactly one vertex at 9 steps and none at `S_5→S_4`; R20 says "exactly one", but its own log shows none at `S_5→S_4`.

With 12's default chains the state of `{p}` in `S_{J'}` is the base state `e_∅` of `S_J`. So the condition is
`λ_min·[y_pρ_p] = 0` in `e_∅Δ_J`, where `y_p = d_{J'}({p}→∅)`: **the normalisation is the monomial annihilator, in the
base-state space `e_∅Δ_J` over `R_pol`, of the single class `[y_pρ_p]`** (`p` moved back and forth across the left block
and `W_L`). With parameters 1, `e_∅Δ_J` is one-dimensional, the dots act by 0, and the class vanishes. This is the
`H_0`-shadow of 16 Prop. 1.4: there, the dot-lemma monomials are those for which `f·id ≃ 0`, i.e. `f` kills the generator
of `M_u`.

So **the least normalisation of the gluing map is the least monomial `λ_min` for which `λ_min ρ_p` is a module map**
[computed: 47 records; at 44 it is 12's `λ`, whose lift is stored; at the other 3 the lift of `λ_min` was constructed].
***Post-referee:*** "least" means least among the divisors of 12's `λ` at the 47 records, and least in the full monomial order
at the 10 steps of (S1). It is decided by the vertices `|U| ≤ 1` alone.

**D_5 ω_5 step 0** (12's chains; no N-representative exists there, 15 §2). The module-level map **exists and is unique
up to scalar**:
* `Hom(Δ_{J'}, Δ_J)` in the degree of 12's normalisation `λ = r_2²r_3⁴r_4²r_5²t_{21}t_{23}t_{32}²t_{34}²t_{43}u_4t_{53}³` is
  one-dimensional, spanned by `λρ_{p1}`;
* `λ` is minimal among its divisors;
* with parameters 1 the Hom space is also one-dimensional.

Chain-level lift: **not obtained**. The local lift over `R_pol` with the strand-monotone ansatz and no linker
condition was stopped after 42 minutes without a result (RSS 3.4 GB while the machine was swapping;
`checks/20_logs/lift_D5_w5_s0_mono.log`). Steps 2 and 17 of the same case took 75 s each.

***Post-referee (R4; replaces the last two sentences of the first version, which ended "therefore a coordinate restriction
(N), not the existence of the module map").*** What is known at `D_5 ω_5` step 0:
* the module-level map **exists and is unique up to scalar** in the degree of 12's `λ` (above, over `R_pol` and with
  parameters 1);
* **no chain-level map** with `G(∅→∅) = λρ_{p1}` is known. 15 showed that none exists in the normal form N (15 §2). 20's lift
  over `R_pol` was stopped without a result (above). Over `R_pol` a module map need not lift, because `S_J` has torsion
  homology there (§1.4). With parameters 1 the comparison theorem would give a lift if `S_J` is a resolution, which was not
  tested (10 strands);
* **front 17** (`proofs/17_many_twins.md` §4) reports a two-stack gluing component at this step outside N, assembled from a
  lifted one-stack Y-datum (exact at 512/512 sources) and the trivial X-datum. It carries 17's normalisation `μ` (17 §4 table).
  The chain-map condition `D² = 0` holds at **12 of 12 sampled sources** (of 1024), and the opposite `s_X` fails. The **`H_0`
  test was not completed** (twice). Whether its `G(∅→∅)` spans the one-dimensional `Hom` above was not checked here. 17 is not
  refereed.

So 15's result does not refute the module map. Whether that map lifts to a chain map, over `ℚ[r,t,u]` or over the Laurent
ring, is **open**.

## 4. Task D — do the higher components carry information? [computed, `checks/20_homcplx.py`; logs `checks/20_logs/homcplx_*.log`]

For every pair `J_m ⊊ J_k` of order `n`, take the homology of the Hom complex `Hom(S_k, S_m)` in the internal degree
`π_k − π_m`. Raise `j` means components `U → U2` with `|U2| = |U| + j`; the differential is `f ↦ d_kf − (−1)^{j−n} f d_m`.
* `j = n − 1` is the **ambiguity group** of `g_{km}`: two solutions of its Massey equation differ by a cycle, and cycles
  are taken modulo boundaries `[d, h]`.
* `j = n − 2` is the **obstruction group**, where the class of `Σ_l g_{kl}g_{lm}` lives.
* For `n = 1`, `j = 0` gives `Hom_K(S_k, S_m)` in the gluing degree.

The ansatz is complete and homogeneous. Ranks are taken mod `p = 2147483629`. For integer matrices a rank mod `p` is at most
the rank over ℚ, so every homology dimension mod `p` is an upper bound for the one over ℚ, and a vanishing mod `p` is a
vanishing over ℚ. ***Post-referee (C2; replaces "the non-zero values … were confirmed over ℚ for sl_4 ω_2; elsewhere they
equal the module `Hom` of §3.1, which is computed over ℚ").*** The comparison with §3.1 is not a confirmation:
* `Hom_K(S_k, S_m) = Hom(Δ_k, Δ_m)` needs `S_m` to be a resolution, which is false over `ℚ[r,t,u]` (§1.4);
* what holds over ℚ is the following. The values 1 mod `p` give dimension ≤ 1. At first order, dimension ≥ 1 follows from the
  `H_0` test of §3: `G(∅→∅)` is non-zero modulo the image, so the class of `g_km` is non-zero. Hence `Hom_K = 1` over ℚ at
  all first-order pairs;
* the referee's exact runs over ℚ (R20, `R20_hom.py`; `R20_logs/hom_A3_w2.log`, `hom_A4_w2_pairs.log`) confirm all the values
  for `sl_4 ω_2`, at all 14 pairs and in both settings. They confirm them for `sl_5 ω_2` (dump) at `4→0`, `7→4`, `9→6`, `9→7`,
  `7→0`, `9→4` (ambiguity 0, obstruction 0) and at the square `8→5` (obstruction 1, ambiguity 0), with 20's
  `X`-dimensions;
* the other non-zero obstruction groups at squares (`D_4`, canonical `sl_5`) are known over ℚ only to be ≤ 1. Nothing uses
  their exact value: the obstruction class vanishes there because the brane exists.

| case (pairs `J_m ⊊ J_k`) | `Hom_K` at first order | ambiguity groups, `n ≥ 2` | obstruction groups, `n ≥ 2` |
|---|---|---|---|
| sl_4 ω_2 (14), formal and params 1 | 1 at all 6 | **0 at all 8** | 0 except `S_4→S_1`: 1 |
| D_4 ω_1 (27), formal and params 1 | 1 at all 8 | **0 at all 19** | 0 except `S_5→S_2`: 1 |
| D_4 ω_3 (27), formal and params 1 | 1 at all 8 | **0 at all 19** | 0 except `S_5→S_2`: 1 |
| sl_5 ω_2 dump (40), formal and params 1 | 1 at all 12 | **0 at all 28** | 0 except `S_5→S_1`, `S_6→S_2`, `S_8→S_5`: 1 |
| sl_5 ω_2 canonical (40), formal and params 1 | 1 at all 12 | **0 at all 28** | 0 except `S_4→S_1`, `S_7→S_3`, `S_8→S_4`: 1 |

The non-zero obstruction groups are exactly the incomparable squares. There the obstruction is the module-level
composite, which vanishes (§3.3). ***Post-referee:*** the identification of the group with `Hom(Δ_k, Δ_m)` (one-dimensional,
§3.1) holds where `S_m` is a resolution, i.e. with parameters 1 where that is computed (§1.3); over `R_pol` the group's value is
the computed one (see above). Consequences [computed on these five branes, over `R_pol` as well as over the Laurent ring;
***post-referee:*** within the class of twisted complexes of Prop. 7.1, i.e. indexed by the order ideals `J(P)` (components
only for `J_m ⊊ J_k`) and homogeneous of the brane's degrees `π_k − π_m`; not shown for `D_5 ω_1`, `sl_6 ω_2` or any other
case, where Task D was not run]:

* **The brane is unique.** The first-order classes are fixed by §3, i.e. by the module maps up to scalars, with signs
  making each square's module composites cancel. Given them, the brane exists and is **unique up to gauge**.
  * Every obstruction vanishes and every ambiguity group is 0, so by induction on the order any two completions differ
    by a gauge transformation (Prop. 7.1).
  * The scalars are no freedom either. The cycle space of the Hasse diagram of `J(P)` has rank `E − V + 1` = 1, 1, 1, 3, 3,
    which is the number of squares. Each square's cancellation fixes its cycle invariant `c_{kl}c_{lm}/(c_{kl'}c_{l'm})`,
    so the remaining scalars are envelope rescalings. ***Post-referee:*** this uses that **each path composite of each
    square is non-zero** in the rank-one `Hom(Δ_k, Δ_m)` (computed, §3.3; reproduced by R20 for `sl_4 ω_2`). Without that the
    scalars `(ℚ^×)^{b_1}` would be free.
  * ***Referee result (S2; R20 §B.5, `R20_logs/hom_A3_w2.log`).*** In `sl_4 ω_2` the gauge spaces of order `n ≥ 2` are
    **empty**: dimension 0 at raise `n`, in both settings. Since the ambiguity groups vanish, the higher components there
    are **literally unique** once the first-order components are fixed, not just unique up to gauge. In `sl_5 ω_2` (dump)
    they are not empty (dimensions 28, 9, 24, 28 at the order-2 pairs; R20), so 15's kernels there are genuine gauge.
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

***Post-referee (C1).***
* *Simplicity is shown at parameters 1, i.e. over any field with non-zero parameter values.* `L` is one-dimensional at
  every state of a single class of states joined by invertible crossings (`ψ² = 1`), and zero elsewhere. So every non-zero
  submodule is all of `L`, as in §1.2.
* *Over the Laurent ring* `L` is free of rank one over `R_L` at each of these states (Lemma 1.1(b)), not simple.
* *The class is exactly the linear extensions* (R20 §B.5, `R20_classes.py`, `R20_logs/classes.log`). The class of the `H_0`
  state under `ψ² = 1` swaps has 2, 2, 5 states (`sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`). They are exactly the states `W_L w W_R`
  for the linear extensions `w`, since incomparable neighbours in a heap commute and `W_L`, `W_R` neighbour a strand of their
  own colour.
* *Reproductions.* R20 reproduced the whole `sl_4 ω_2` brane at all 54 classes (`R20_env.py --whole`) and 20's
  `20_modcomplex.py` on `D_4 ω_1` at all 324 classes (`R20_logs/rerun_20_modcomplex.log`), with identical results.

**Over `R_pol` (formal parameters):**
* sl_4 ω_2: the module complex is non-exact at 7 classes (at `ℓ = 2, 3, 4`), and the whole brane is non-exact in
  degrees 1–4 at 11 classes (reproduced by R20);
* D_4 ω_1: the module complex is non-exact at 24 classes; sl_5 ω_2 (dump): at 36 classes.

So **over the polynomial ring the cup brane is not a resolution of a module**: its homology has torsion in positive
degrees, which dies over the Laurent ring. ***Post-referee (C3):*** this rests on the `sl_4 ω_2` brane, the only one whose whole
brane was computed over `R_pol`. For `D_4 ω_1` and `sl_5 ω_2` only the *module complex* was computed over `R_pol`. Its
non-exactness says nothing about the brane's homology there: over `R_pol` the envelopes are not resolutions, so the brane is
not quasi-isomorphic to the module complex.

## 6. Task G — effective lifting [computed, `checks/20_lift.py`; logs `checks/20_logs/lift_*.log`]

**Algorithm: the comparison theorem made effective, locally.**
* *Input:* only the generators `G_{km}(∅→∅)` of the module maps, one term each (§3).
* *Local solves, at parameters 1:* take the pairs `J_m ⊊ J_k` in increasing order `n`, and the source vertices `U` of
  `S_k` in increasing `|U|`. At each, solve the linear system
  `Σ_{U2} X(U→U2)d_m(U2→w) = −Σ_{U'} d_k(U→U')g_{km}(U'→w) − Σ_l Σ_{U''} g_{kl}(U→U'')g_{lm}(U''→w)` for all `w`.
  The unknowns are the complete degree pieces of `e_UAe_{U2}`, `|U2| = |U| + n − 1`; any particular solution will do.
* *Solvability* ***(post-referee, C8 and R2: a sufficient condition, not "exactly").*** The right-hand side at `U` is a cycle
  once the lower equations hold (standard). So the system at `U` is solvable **if**
  * `|U| + n − 2 ≥ 1` and `e(s_U)S_m` is exact in degree `|U| + n − 2`, in the multidegree of the right-hand side;
  * or `|U| + n − 2 = 0` and the module-map condition holds (`n = 1`), resp. the module composites vanish (`n = 2`).

  The condition is not necessary: a particular right-hand side can be a boundary although the homology in its degree is
  non-zero. The first version said "with parameters 1 both hold in every case computed". That was true for `sl_4 ω_2` only.
  §6.2 says where the condition is computed.
* *Back to `R_pol`* ***(post-referee, R1: what this step gives).*** Restoring the forced Laurent monomial of every term
  (Lemma 1.1(b)) gives a twisted complex **over the Laurent ring** with the stored first-order generators. By Prop. 7.1, the
  vanishing of §4 and the `H_0` test of §3, it is the stored brane over `R_L` up to gauge: first-order components with the same
  `G(∅→∅)` are homotopic because `Hom_K = 1` and the class is detected at `H_0`. The first version then multiplied every
  order-`n` component by `M^n`, i.e. conjugated by `p^{|J_k|·M}` on `S_k`, with `M` the least monomial clearing all negative
  exponents. That gives a twisted complex over `R_pol` with `D² = 0`, but **not the stored brane**:
  * its first-order components are `M·λρ_p`, of a different multidegree, and the conjugation is invertible only over `R_L`;
  * `M` depends on the particular solutions chosen at the vertices. 20 found `u_2` (`sl_4 ω_2`) and `u_1t_{21}` (`D_4 ω_1`); the
    referee's own solutions gave `r_2t_{21}t_{23}u_2` and `r_1r_2t_{12}u_1t_{21}t_{23}t_{24}` (R20 §B.6, `R20_logs/lift_A3_w2.log`,
    `lift_D4_w1.log`).

  So the first version's "5 whole branes rebuilt, `D² = 0` exactly over `ℚ[r,t,u]`" was wrong as stated. The five rebuilds of
  the table below are rebuilds **over the Laurent ring**; the `M`-rescaled polynomial complexes are a different object.
* *Over `R_pol` directly:* the same local solves, run over `ℚ[r,t,u]` (exact multidegree, non-negative parameter exponents),
  with the stored generators `λρ_p`. A solution found is always valid, since it is checked by composition; a failure is
  inconclusive. ***Post-referee:*** the sufficient condition above is *false* here, because the envelopes have torsion over
  `R_pol` (§1.4). Nothing computed predicts success, so every success is verified only after the fact. This is now done for
  whole branes (§6.1).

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

| case | local systems (max unknowns) | time | `D² = 0` at params 1 (every component, every source) | `M`-rescaled complex over `ℚ[r,t,u]` (***post-referee:*** not the brane, see above): `D² = 0` (`M`) |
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
results. The referee reran `20_lift.py` on `sl_4 ω_2` from a scratch copy, with an identical result (`M = u_2`, deterministic;
`R20_logs/rerun_20_lift.log`), and repeated the parameters-1 lift with its own code on `sl_4 ω_2` and `D_4 ω_1`. Its numbers
(149 and 1056 systems with non-zero right-hand side, ≤ 18 and ≤ 140 unknowns) match.

### 6.1 Whole branes lifted directly over `ℚ[r,t,u]` ***(post-referee; R1)***

The per-vertex lift, run **directly over `ℚ[r,t,u]`** from the stored first-order generators `G_km(∅→∅) = λρ_p` (12's `λ`)
alone, succeeded on all five branes. Every check is exact over `ℚ[r,t,u]`, by klrw products with no specialisation: `D² = 0`
on every pair `J_m ⊊ J_k` at every source vertex.

| case | referee (`R20_lift.py --modes formal`; R20 §B.6) | fixer (`F20_lift.py`: 20's own `Lifter`, mode `formal`; a second implementation) |
|---|---|---|
| `sl_4 ω_2` | 145 systems (≤ 16 unknowns), `D² = 0` (`R20_logs/lift_A3_w2.log`) | 151 systems (≤ 16), `D² = 0`, control detected, 6 s (`F20_logs/lift_formal_A3_w2.log`) |
| `D_4 ω_1` | 1006 systems (≤ 107), `D² = 0` (`R20_logs/lift_D4_w1.log`) | 1076 systems (≤ 107), `D² = 0`, control detected, 49 s, 0.9 GB (`F20_logs/lift_formal_D4_w1.log`) |
| `D_4 ω_3` | not run | **1076 systems (≤ 107), `D² = 0`**, control detected, 59 s, 0.9 GB (`F20_logs/lift_formal_D4_w3.log`) |
| `sl_5 ω_2`, dump chains | 1454 systems (≤ 126), `D² = 0` (`R20_logs/lift_A4_w2_formal.log`) | 1577 systems (≤ 126), `D² = 0`, control detected, 65 s, 1.2 GB (`F20_logs/lift_formal_A4_w2.log`) |
| `sl_5 ω_2`, canonical chains | not run | **1577 systems (≤ 126), `D² = 0`**, control detected, 73 s, 1.1 GB (`F20_logs/lift_formal_A4_w2_canon.log`) |

The system counts differ by convention. R20 counts systems with a non-zero right-hand side; 20's `Lifter` counts every vertex
with a non-empty unknown space. In the fixer's runs the first-order generators of the result are re-checked to equal the stored
ones. The negative control doubles one coefficient of one component and is detected by the same exact check.

By Prop. 7.1, the vanishing of the Hom-complex groups over `R_pol` (§4) and the `H_0` test (§3), each lift is
**gauge-equivalent over `ℚ[r,t,u]` to the stored brane**, within the class of Prop. 7.1. So in these five cases the brane is
rebuilt over the polynomial ring, from its module maps with 12's normalisation, by per-vertex linear algebra. *What this does
not give:* an argument. The descent from the Laurent ring to `ℚ[r,t,u]` is not covered by anything in this write-up: the
`M`-rescaling is not a descent, and the direct lifts are computations. Also not run: `D_5 ω_1`, `sl_6 ω_2` (whole branes).

### 6.2 Where the sufficient condition of the lift is computed ***(post-referee; R2)***

* *At parameters 1 (the Laurent lift).* The condition at degree ≥ 1 is exactness of the target envelope `e(s_U)S_m` at the
  vertex states `s_U` of `S_k`. Checking every class of states covers all of these.
  * **Computed completely:** `sl_4 ω_2` (20, all 6 envelopes × 54 classes); `D_4 ω_1` (the referee, all 8 × 324); `D_4 ω_3`
    (the fixer, all 8 × 324; §1.3).
  * **Sampled:** `sl_5 ω_2` with the dump chains, 20 of 378 classes per envelope (200 of 3780 pairs).
  * **Not computed:** `sl_5 ω_2` with the canonical chains, no two-stack envelope at all.

  The degree-0 conditions are computed at every first-order pair (module maps, §3) and are automatic at order 2 (§3.3). So for
  `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3` the success of the Laurent lift is **predicted** by computed vanishing. For `sl_5 ω_2` (both
  chain sets) it is verified **only after the fact**, by composition.
* *Over `ℚ[r,t,u]` (§6.1).* The condition fails, so all five successes are after the fact.
* *In general.* That the lift is an algorithm that always succeeds is Conjecture 7.2 (as restated in §7) together with
  Prop. 7.1.

**Cost estimate.** One local system per (pair, source vertex), i.e. `#{J_m ⊊ J_k}·2^{|P|}`. Each has at most a few hundred
unknowns: 18 in sl_4; 693 at D_5 ω_1 step 0 over `R_pol`; 300 at D_5 ω_5 step 2 with the monotone ansatz. The time is
dominated by the klrw products: 1 s (sl_4), about 1 min (D_4, sl_5), 80–110 s per first-order component with 1024
vertices. For sl_6 ω_2 (90 pairs × 256 vertices) and D_5 ω_1 (44 × 256) whole branes, expect minutes to an hour; not run.
By contrast 15's global solves needed up to 16 GB.

## 7. Task F — verdict

**Proposition 7.1 [proved; standard obstruction theory; class of objects stated post-referee (C6)].** Let `{S_k}` be
complexes of projectives indexed by a finite poset with a length function. ***Post-referee:*** the twisted complexes considered
are those **indexed by the order ideals**: components `g_km` only for `J_m ⊊ J_k`, each homogeneous of the brane's degree
`π_k − π_m` (gauge parameters likewise). A priori a twisted complex glued along a linear extension, as klrw glues, could also
have components between incomparable envelopes. The stored branes have none. A uniqueness statement beyond this class would
need in addition the vanishing of the corresponding groups for incomparable pairs. Over `R_L` these vanish by `Ext^{<0} = 0`
where the envelopes are resolutions; over `ℚ[r,t,u]` they were not computed.

Let first-order components be given that are chain maps up to sign, with order-2 Massey equations solvable. (This is a
condition on the first-order *classes*: the class of `Σ_l g_kl g_lm` in `H_0(Hom(S_k, S_m))` does not change under
first-order homotopies, R20 §B.2.) Suppose that for every pair of order `n ≥ 2` the Hom-complex homology vanishes at raise
`n − 1` (ambiguity), and at raise `n − 2` for `n ≥ 3` (obstruction), in the relevant internal degree. Then a twisted complex
with these first-order components exists. Any two such, with first-order components homotopic to the given ones, are
isomorphic by a gauge transformation `exp(h)` that is the identity on the diagonal.

*Proof.* Induct on the order. At order `n` the right-hand side is a cycle (standard), and it is a boundary because
`H_{n−2} = 0` (for `n = 2` by hypothesis). Two solutions differ by a cycle, which is a boundary `[d, h]` because
`H_{n−1} = 0`. The gauge `exp(h)` with `h` of order `n` changes nothing below order `n`, and makes the order-`n` components
agree. A homotopy of a first-order component is a gauge of order 1. ∎

If every `S_m` is a projective resolution of `Δ_m` in the relevant degrees, all these groups at raise `≥ 1` are
`Ext^{<0} = 0`. They vanish automatically, and the only input left is `Hom(Δ_k, Δ_m)` at the first two orders.
***Post-referee (R20 §B.2):*** only the **target** `S_m` has to be a resolution, in the internal degrees that occur. Then
`Hom(S_k, S_m) ≃ Hom(S_k, Δ_m)`, which has nothing at raise ≥ 1 and is `Hom(Δ_k, Δ_m)` at raise 0. Uniqueness up to
**envelope rescaling** (not just gauge) is a separate argument (§4, the cycle invariants). It needs each path composite of each
square to be non-zero in the rank-one `Hom(Δ_k, Δ_m)`.

**(H-mod), in the form the evidence supports** (parameters invertible: Laurent ring, or any field with non-zero
parameter values, by Lemma 1.1):
(a) every one-stack cube `C(w)` of a stack word of the brane is a projective resolution of `L_w`. `L_w` is free of rank one over
`R_L` at each state of the class of `e_∅(w)` and zero elsewhere; over a field with non-zero parameters it is one-dimensional
per state and simple (***post-referee, C1***);
(b) every envelope `S_J` resolves `Δ_J = Ind(L_{w_L} ⊠ L_{w_R})`;
(c) `Hom(Δ_{J'}, Δ_J)` in the gluing degree is one-dimensional, spanned by `ρ_p`. More generally, in the brane degree
`Hom(Δ_k, Δ_m)` is one-dimensional exactly for adjacent pairs and incomparable squares, and zero otherwise.
***Post-referee:*** on each square, each of the two path composites is non-zero;
(d) the cup brane is the unique twisted complex (up to gauge and envelope rescaling) whose first-order components induce
these maps, i.e. the total complex of resolutions of the strict complex `⊕_{ℓ = j} Δ_k → ⊕_{ℓ = j−1} Δ_m`.
***Post-referee:*** unique within the class of Prop. 7.1 (indexed by `J(P)`, in the brane's degrees);
(e) that complex is exact except at `ℓ = 0`, where `H_0 = L`, dots acting by 0, `q`-degree 0: a **BGG-type resolution of `L`
by the standard-type modules `Δ_μ`**. ***Post-referee (C1):*** over `R_L`, `L` is free of rank one at each state `W_L w W_R`
(`w` a linear extension of `P`) and zero elsewhere. Over a field with non-zero parameter values it is one-dimensional at these
states and **simple** (§5). The first version said "simple" over the Laurent ring, which is wrong, since `R_L` is not a field.

**Over the polynomial ring `R_pol`**, on which the stored branes live: (a), (b), (e) are **false**, (c) holds with the
normalisation `λ_min` forced at `H_0`, and (d) holds in the five cases computed. ***Post-referee:*** (d) holds there because
the Hom-complex groups were computed over `R_pol` and vanish (§4); the first version's "because the torsion misses the
relevant degrees" described this but was not an argument. (e) over `R_pol` was computed for the `sl_4 ω_2` brane only (§5,
C3). The brane is rebuilt over `ℚ[r,t,u]` directly in the five cases (§6.1), with no argument for the descent.

| statement | status |
|---|---|
| Lemma 1.1 (parameters 1 = generic = Laurent) | **[proved]** |
| Prop. 7.1 (obstruction theory; uniqueness given the vanishing) | **[proved]** (standard) |
| (a) with parameters 1 | **[computed]**: 46 one-stack words of sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2, all states |
| (b) with parameters 1 | **[computed]** (***post-referee***): all envelopes at all classes for sl_4 ω_2 (20), D_4 ω_1 (R20, 8 × 324), D_4 ω_3 (fixer, 8 × 324); sl_5 ω_2 dump chains 200 of 3780 (envelope, class) pairs sampled; sl_5 ω_2 canonical chains not computed |
| (a), (b) over `R_pol` | **[refuted]**: `H_1 ≠ 0` (sl_4 ω_2 `S_1` at `e_∅`, a Tor class annihilated by `u_2`; ***post-referee (C4):*** and exactly the 16 of the 46 one-stack words tested that repeat a colour) |
| (c) | **[computed]**: all pairs of 5 branes, both settings, with non-zero path composites on every square; 47 first-order records; D_5 ω_5 step 0 |
| bare `ρ_p` is not a module map over `R_pol`; `λ_min` = least monomial making it one, and it lifts | **[computed]**: 47 records + D_5 ω_5 step 0 (bare `ρ_p` a module map at none of them; `λ_min` least among the divisors of `λ`); `λ_min < λ` at D_5 ω_1 s0, D_5 ω_5 s2, s17, lifted at all three. ***Post-referee (C5):*** not in general — at sl_4 ω_2 `S_5→S_4`, `λ = 1` and the bare `ρ_p` is the module map. *Referee (S1):* `I = (λ_min)` principal over all of `ℚ[r,t,u]` at 10 steps |
| first-order components zero on `H_0` | **[refuted]**: none exists (all records and branes) |
| strictness of the module complex | **[proved]** (automatic, §3.3); checked on 5 branes |
| (d): ambiguity groups 0, obstruction groups 0 off the squares | **[computed]**: 5 branes, over `R_pol` and with parameters 1 (mod `p`; over ℚ by R20 for sl_4 ω_2 all pairs and sl_5 ω_2 7 pairs); uniqueness within the class of Prop. 7.1. *Referee (S2):* in sl_4 ω_2 the higher components are literally unique (empty gauge spaces) |
| all non-uniqueness of 15 §5.3 is gauge; non-root components are square homotopies | **[computed]**: sl_5 ω_2, both chain sets |
| (e) with parameters 1 | **[computed]**: sl_4 ω_2, D_4 ω_1, sl_5 ω_2 both chain sets (all classes); simple over a field, free of rank one per state over `R_L`; the `H_0` class = the linear extensions (R20) |
| (e) over `R_pol` | **[refuted]**: the brane has torsion homology in degrees 1–4 (sl_4 ω_2). ***Post-referee (C3):*** for D_4 ω_1, sl_5 ω_2 only the module complex was computed over `R_pol` |
| effective lift from the module maps (§6) | ***Post-referee (R1):*** **[computed]** rebuilt **over the Laurent ring**: 5 whole branes (parameters 1, `D² = 0` by composition). The first version's "`D² = 0` exactly over `R_pol`" concerned the `M`-rescaled complexes, which are not the brane. **Lifted directly over `ℚ[r,t,u]`** from 12's `λρ_p`, `D² = 0` exactly: sl_4 ω_2, D_4 ω_1, sl_5 ω_2 dump (R20, and the fixer with 20's code), D_4 ω_3 and sl_5 ω_2 canonical (fixer), §6.1 |
| sufficient condition of the lift (exactness of the target envelopes) | ***Post-referee (R2):*** **[computed]** completely for sl_4 ω_2, D_4 ω_1, D_4 ω_3; sampled for sl_5 ω_2 dump; not computed for sl_5 ω_2 canonical; false over `ℚ[r,t,u]`. Elsewhere the lift's success is verified after the fact (§6.2) |

**Conjecture 7.2** ***(restated post-referee, R3; the first version claimed (a), (b), (c), (e) "over the Laurent ring for
every minuscule `(g, ω_k)`").*** Let `(g, ω_k)` be minuscule with **every colour occurring at most twice** in the poset `P`
(multiplicity ≤ 2). This includes `sl_n ω_2`, `so_{2n} ω_1` and all of `D_4`. It is the range in which the tree formula is
proved (`PROOFS.md`) and in which 06 Cor. 9.4 (`PROOFS.md` Theorem 23) gives exactness after inverting the discriminant. Over
the Laurent ring:
* (a) holds for every stack word of the cup brane;
* (b) holds;
* (c) holds, including the non-zero path composites on every square;
* (e) holds.

Then (d) follows from Prop. 7.1 and §4's cycle-invariant argument, within the class of Prop. 7.1 and with no further vanishing
statement, and the cup brane is the BGG-type resolution of `L`.

*Evidence* (all of multiplicity ≤ 2):
* `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2` (both chain sets): (a) on 46 stack words;
* (b) completely on `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, sampled on `sl_5 ω_2` (dump);
* (c) on all pairs of the five branes;
* (e) on `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`;
* (c) at first order also at the records of `sl_6 ω_2`, `sl_7 ω_2`, `D_5 ω_1` among the 47.

**Expectation 7.3** ***(post-referee; a general expectation, not supported by computed evidence beyond (c) at first
order).*** The same holds for every minuscule `(g, ω_k)`. *Evidence:* only (c) at first order, at the 47 records, which include
`sl_6 ω_3` and `D_5 ω_5` (multiplicity 3), and `D_5 ω_5` step 0. At multiplicity 3 no envelope, no Hom complex and no module
complex was computed. At `D_5 ω_5` step 0 no chain-level map in 12's normalisation is known (§3.4). For multiplicity 3 even
the localised exactness is unproved (below).

**What a theorem "the cup brane is the unique twisted complex of stable envelopes with these `H_0` maps" needs**
***(list completed post-referee, R3).***
* Over the Laurent ring:
  1. *one-stack exactness:* `H_{>0}(C(w)) = 0`. 06 Cor. 9.4 proves this after localising at the discriminant `Δ`, for
     multiplicity ≤ 2. What remains there is that `H_{>0}` has no `Δ`-torsion. ***Post-referee:*** for multiplicity ≤ 2 this is
     the only new vanishing statement *for the envelopes*. **Beyond multiplicity 2 it is not the only one.** 06 Cor. 9.4 itself
     needs 06's comparison map `G` with the product property (`PROOFS.md` Theorem 23), which is available only for
     multiplicity ≤ 2. For multiplicity 3 (`D_5 ω_5`, `sl_6 ω_3`, …) the localised exactness is itself unproved. For cyclic
     stacks the envelope is not a tree cube at all (08, 13), so there is not even a cube to localise;
  2. *exactness of induction*, i.e. freeness of `A` over the separated subalgebra (from the basis theorem, F1; for two red
     strands see `PROOFS.md` §2½);
  3. `Hom(Δ_{J'}, Δ_J)` of rank one in the gluing degree;
  4. `Hom(Δ_k, Δ_m) = 0` in the brane degree for non-square pairs of order 2. Only needed if one wants strictness for free;
     strictness is automatic once the brane exists;
  5. ***post-referee:*** *the square condition*: on each incomparable square, `Hom(Δ_k, Δ_m)` of rank one and **each of the two
     path composites non-zero** in it. Without it the scalars `(ℚ^×)^{b_1}` (`b_1` = the rank of the cycle space of the
     Hasse diagram) are free, and uniqueness up to envelope rescaling fails (§4);
  6. ***post-referee:*** *the class of twisted complexes*: twisted complexes indexed by the order ideals `J(P)`, with
     components only for `J_m ⊊ J_k`, in the brane's degrees `π_k − π_m` (Prop. 7.1). Otherwise one also needs the vanishing
     of the groups between incomparable envelopes, which follows from `Ext^{<0} = 0` once items 1 and 2 hold;
  7. ***post-referee:*** *non-triviality of the cup brane's first-order classes*: the stored `g_km` induce non-zero maps on
     `H_0`. Over `R_L` this follows from `Hom_K = Hom(Δ, Δ)` once the envelopes are resolutions and the class is non-zero,
     but it is an input. GLUING §7 lists it as open over `ℚ[r,t,u]`: the `H_0` span is computed, not proved.
* Over `R_pol` there is no resolution statement to use. One needs the vanishing of the specific Hom-complex groups of §4
  (true in the five cases computed) together with the existence of the lift with `λ_min`. ***Post-referee (R1):*** "or one
  works over the Laurent ring and rescales (§6)" is withdrawn. The rescaling gives a different object, not the brane. **The
  descent from `R_L` to `ℚ[r,t,u]` has no argument**; it is computed in five cases (§6.1).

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

*Refereed:* `R20_referee.md` (no fatal error; R1–R4, C1–C8 repaired, see REVISION NOTES). ***Post-referee*** items are marked
in the text.

**Proved.**
* Passed the referee pass: Lemma 1.1, whose hypotheses ((H1) divisible unit group, (H2) fully homogeneous data) are now
  explicit; Prop. 7.1, whose class of twisted complexes is now explicit; the automatic strictness of the module complex
  (§3.3).
* The local solvability criterion of §6 (the comparison theorem), as a **sufficient** condition (C8).

**Computed** (exact over ℚ unless "mod `p`"):
* Task B: §§1.2–1.4, including the counterexample over `R_pol`, checked twice and reproduced by R20 on an envelope built by
  hand. Envelopes at parameters 1 at all classes for `sl_4 ω_2`, `D_4 ω_1` (R20), `D_4 ω_3` (fixer); sampled for `sl_5 ω_2`
  (dump); not computed for `sl_5 ω_2` (canonical);
* Tasks A, C: §§2–3, five branes, 47 records and D_5 ω_5 step 0;
* Task D: §4, ranks mod `p` (vanishing ⇒ vanishing over ℚ); over ℚ by R20 for `sl_4 ω_2` (all pairs) and 7 pairs of `sl_5 ω_2`;
* Task E: §5 (sl_4 ω_2, D_4 ω_1, sl_5 ω_2 both chain sets);
* Task G: §6. Five whole branes rebuilt **over the Laurent ring**, and five whole branes lifted **directly over `ℚ[r,t,u]`**
  (§6.1: three by R20, all five by the fixer with 20's code). Three first-order components with smaller normalisation over
  `ℚ[r,t,u]`;
* the normalisation analysis of §3.4 (47 records), and R20's principal-ideal result (S1) at 10 steps.

**Refuted.** (H-mod) over the polynomial ring as stated: the envelopes are not resolutions, and neither is the `sl_4 ω_2`
brane. Also refuted: "some first-order components are zero on `H_0`"; and (post-referee, C5) "the bare `ρ_p` is never a module
map" (`sl_4 ω_2` `S_5→S_4`).

**Withdrawn after the referee pass.**
* "5 whole branes rebuilt, `D² = 0` exactly over `ℚ[r,t,u]`" in the sense of the `M`-rescaling (R1);
* "solvability is exactly …" (C8);
* "a coordinate restriction" at `D_5 ω_5` step 0 (R4);
* "`H_0 = L` simple" over the Laurent ring (C1);
* the "confirmation" via §3.1 (C2);
* Conjecture 7.2 for every minuscule case, now Expectation 7.3.

**Not done / pending.**
* the sl_6 ω_2 brane in Tasks A, C; Tasks D, E, G for D_5 ω_1 and sl_6 ω_2;
* D_5 ω_1 brane, Task C beyond the partial run of §3.1;
* D_5 ω_5 step 0 chain-level lift (see §3.4 for the state at hand-back);
* exactness of the D_5 ω_5 envelopes (10 strands; not attempted);
* exactness of the `sl_5 ω_2` envelopes at all classes (dump: sampled; canonical: not computed);
* Task E on `D_4 ω_3`;
* an argument for the descent from the Laurent ring to `ℚ[r,t,u]`;
* a proof of Conjecture 7.2 (restated).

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
| `F20_lift.py` | ***post-referee*** (fixer): 20's `Lifter` in mode `formal` on a whole brane, i.e. the lift directly over `ℚ[r,t,u]` from the stored generators; exact `D² = 0` check (`massey_defect`), first-order generators re-checked, negative control; writes no data |
| `F20_env.py` | ***post-referee*** (fixer): the referee's envelope machinery (`R20_lib`, `R20_env`) at every class, one envelope per process; Singular answers checked for completeness; JSON to `F20_logs/` |
| `F20_batch.sh` | ***post-referee*** (fixer): the runs of the revision, one at a time under `R20_guard.py` (timeout, 11.5 GB cap) |

Referee's scripts (`R20_*.py`, logs `R20_logs/`): see R20 §D.
