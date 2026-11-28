# 09 — The structure of the gluing maps of the cup (I-) brane

## RESUME NOTES (keep up to date)

* **Finished:** reading; `checks/09_lib.py` (dump → polynomial algebra, poset language, natural
  moves `path_el`, linear algebra `MapSystem`, `divide`, `solve_relation`); §1 the square;
  §2 the coefficient rule (verified on **all 48 adjacent steps** of all dumps); §3 first normal-form
  experiments at `sl_4 ω_2` step 1 (dot-free impossible; "no label exchange" impossible; monotone +
  product leaves a 2-dim space, quotient 1).
* **Doing now:** §4 division of the natural moves (`checks/09_division.py`): vertex sign twists
  of the natural maps; result so far: every edge without same-colour strands is `α·(natural map)` up
  to homotopy; edges with a same-colour strand: `Nat = ζ R + [d,h]` NOT solvable with
  `ζ = ∏(x_p − x_y)` — try other ζ (one-sided, `x_y − x_p` at target, ...) and the degree of `R`.
* **Next:** read `10_gluing_normal_form.md` (parallel agent) and reuse `checks/10_lib.py`;
  the dot lemma (which dots are null-homotopic on a stack cube); unique-colour theorem; higher
  components; two-occurrence structure.
* **Intermediate results:** §§1–3 below; scripts `09_coeff_rule.py` (pure python),
  `09_square.py`, `09_product_form.py`, `09_division.py` (sage).

---

## 0. Conventions

All computations: `checks/09_lib.py`, which rebuilds the glued complex of a dump
`glue/data/<case>.json` over the **polynomial** KLRW algebra (base ℚ), every envelope rescaled by
the unit monomial of `glue_analyze.nonneg_rescaling` (the normalisation of `GLUING.md` §3);
`D² = 0` is re-checked there. Products `a·b` = first `a`, then `b`; a component `v → w` is an
element of `e_v A e_w`; the glued complex is a twisted complex with total differential `D`
(envelope differentials + gluing components), so a component `g : S_k → S_l` between adjacent
envelopes satisfies `d g + g d = 0` ("anti-chain map").

*Envelopes, slots, stacks* (`glue/glue.py`, `klrw/stable_envelopes.state_by_index`). For an
order ideal `J` of the minuscule poset `P` the envelope `S_J` is the product of two cubes:
the **left stack** around `W_L` (colour `k` of `λ = ω_k`), word = a linear extension of `J`,
**first letter innermost**, state `[J∖I decreasing] W_L [J∩I increasing]`; the **right stack**
around `W_R` (colour `k* = −w_0 k`), word = a linear extension of `P∖J` read from the maximal
elements, **last letter of the dump's `right_word` innermost**, state
`[(P∖J)∖I in order] W_R [(P∖J)∩I reversed]`. Element states: `A` (in `J`, left of `W_L`), `B_L`
(in `J`, right of `W_L`), `B_R` (not in `J`, left of `W_R`), `C` (not in `J`, right of `W_R`).
Elements are named `p1, p2, …` by the left word of the last envelope (a linear extension of `P`).
The cone: `E_k = Cone(S_k[shift] → E_{k−1})`, gluing order = a linear extension from `J = ∅`
(highest weight) to `J = P`; gluing maps go from larger to smaller ideals.

---

## 1. The elementary step is a square of four moves of one strand  **[derived + computed]**

**Setting.** `J' = J ⊔ {p}`, `p` maximal in `J'` (equivalently minimal in `P∖J`). Choose the left
word of `S_{J'}` with `p` last (outermost) and the right word of `S_J` with `p` outermost (other
choices differ by crossings of strands of non-adjacent colours). Put

* `X` = the left stack of `S_J` (the strands of `J` and `W_L`),
* `Y` = the right stack of `S_{J'}` (the strands of `K' = P∖J'` and `W_R`).

**Observation 1.1 (positions).** In `S_{J'}`, `p` is at the far left (`A`) or just right of the
whole `X`-block (`B_L`); in `S_J`, `p` is just left of the whole `Y`-block (`B_R`) or at the far
right (`C`). **`B_L` and `B_R` are the same position**: between the two blocks. So the vertices of
both envelopes are `(vertex of X) × (position of p) × (vertex of Y)` with three positions

    a = p X Y   (p in A),     b = X p Y   (p in B_L  or  B_R),     c = X Y p   (p in C).

**Observation 1.2 (cone decompositions).** By the cone decomposition of one stack
(`05_main_sliding.md` §3, `PROOFS`/README "cone structure") applied to the outermost slot:

    S_{J'} = Cone( F^X : b' → a ) ,        S_J = Cone( F^Y : c → b'' ),

`F^X` = `p` crosses `X` leftwards (the elementary move of the outermost slot plus the tree terms
with a pair `(a, p)`), `F^Y` = `p` crosses `Y` leftwards (right stack). On `a`, `b'`, `b''`, `c` the
differential is `d_X ⊠ d_Y` with `p` a spectator (Lemma 3.2 of `05`).

**Proposition 1.3 [computed: all 6 adjacent steps of `sl_4 ω_2`, `09_square.py`].** The gluing
component `g : S_{J'} → S_J` has no component `a → c` (`p: A → C`), and

    g = G_AB (a → b'')  +  G_BC (b' → c)  +  G_BB (b' → b''),

with `G_AB`, `G_BC` anti-chain maps on their own and

    F^X·G_AB + G_BC·F^Y + d·G_BB + G_BB·d = 0      (on b' → b'').

So the gluing step is the homotopy-commutative square

    b' (p in B_L) ──F^X──▶ a (p in A)
        │G_BC                │G_AB
        ▼                    ▼
    c (p in C)   ──F^Y──▶ b'' (p in B_R)

whose total complex is `Cone(S_{J'} → S_J)`: the per-element three-term complex
`B_L → A ⊕ C → B_R` of `GLUING.md` §2 with `X`, `Y` "carried along". The four edges are the four
ways the strand `p` passes a whole block: **leftwards** (`F^X`, `F^Y`: part of the envelopes) and
**rightwards** (`G_AB` through `X`, crossing `W_L` from left to right; `G_BC` through `Y`, crossing
`W_R` from left to right): *the strand of `p` travels from the left stack to the right stack,
always moving to the right.* Types (i) = leading term of `G_AB`, (ii) = leading term of `G_BC`,
(iii) = `G_BB`, the homotopy that makes the square commute.

Moreover, over the polynomial algebra (complete ansatz of the degree of the gluing map), for each
of the two vertical edges the space of anti-chain maps `a → b''` (resp. `b' → c`) modulo
null-homotopic ones is **one-dimensional** and `G_AB`, `G_BC` are not null-homotopic (all 6 steps;
dimensions: steps 2–4: `1/0`; step 1: `a→b''` 3/2, `b'→c` 2/1; step 5: 2/1, 3/2).

---

## 2. The coefficient rule: the renormalised bigon  **[computed on all data; heuristic derivation]**

**Heuristic.** Over the Laurent ring the envelopes resolve modules on which the dots act by 0, so
on the cube `X ⊠ p ⊠ Y` every central polynomial in the dots of `X` or of `Y` without constant term
is null-homotopic, while `x_p` (a free strand) is not. With intertwiners (06 §§2–4) the composite
"`p` crosses `X` leftwards and back" is the polynomial `P_X = ∏_{y∈X} q_{py}` (labelled-calculus
product rule), `q = Q(x_p, x_y)` for adjacent colours, `r_c²` for the same colour, `u_k x_p` for
`W_L` if `c = k`; and the true leftward move is `F^X ≈ Φ^X/ζ_X`, `ζ_X = ∏_{y∈X, c(y)=c}(x_y − x_p)`.
If also the true rightward move is `R^X ≈ Ψ^X/ζ'_X` with the same kind of factor, then

    F^X R^X ≈ P_X / ζ_X² ≡ e_X · x_p   modulo null-homotopic,

because by the **minuscule identity** (lowering by `α_c` is possible iff the pairing is 1)

    δ_{c,k} + #{y < p : c(y) ∼ c} − 2 #{y < p : c(y) = c} = 1          (all y < p lie in X)

the `x_p`-degree of `P_X` exceeds that of `ζ_X²` by exactly one. The leading coefficient is

    e_X = r_c^{2 N_X} · ∏_{y ∈ J, c(y) ∼ c} t_{c, c(y)} · u_k^{[c = k]},     N_X = #{y ∈ J : c(y) = c},
    e_Y = r_c^{2 N_Y} · ∏_{y ∈ K', c(y) ∼ c} t_{c, c(y)} · u_{k*}^{[c = k*]},  N_Y = #{y ∈ K' : c(y) = c}

(the dual identity `δ_{c,k*} + #{y > p adjacent} − 2#{y > p same} = 1` for `Y`). The commuting
square then forces `λ e_X = ± μ e_Y` for the coefficients `λ` of (i) and `μ` of (ii).

**Theorem 2.1 [computed].** In every dump, at every adjacent step `S_{J'} → S_J`, the terms
(i) `p: A → B_R` and (ii) `p: B_L → C` (identity bijection, no dots, all other elements unchanged)
carry constant monomials `λ`, `μ` (up to sign) and

    λ · e_X = μ · e_Y .

Checked by `checks/09_coeff_rule.py` (pure Python, polynomial normalisation): `sl_2 … sl_7 ω_1`
(1+2+3+4+5+6 steps), `sl_4 ω_2` (6), `sl_5 ω_2` (12), `D_4 ω_1` (8): **48 of 48 steps**, also for the
`l¹`-normal-form dump `A3_w2__l1`. Examples: `sl_4 ω_2` step 1 (`p1`, colour 2, `N_Y = 1`):
`e_X = u_2`, `e_Y = r_2² t_21 t_23 u_2`, `λ = r_2² t_21 t_23`, `μ = 1`; `D_4` step `S_1 → S_0` (`p1`,
colour 1, `N_Y = 1`): `e_X = u_1`, `e_Y = r_1² t_12² u_1`; `sl_5 ω_2` `S_9 → S_8` (`p6`, colour 3,
`N_X = 1`): `e_X = r_3² t_32² t_34`, `e_Y = u_3`. For `ω_1` it is `μ/λ = τ_k = t_{k,k−1}/t_{k,k+1}`,
the coefficient of (ii)_1 in `GLUING.md` §2.

So **the ratio of the two leading terms is the ratio of the renormalised bigons of `p` with the two
stacks**; `r_c^{2N}` comes from the `N` same-colour strands (each contributes `q = r²` to `P` and
`(x_y − x_p)²` to `ζζ'`, i.e. `r²` after renormalisation), `t_{c,c'}` from each adjacent strand and
`u` from the red strand of colour `c`.

---

## 3. Normal forms: first experiments at `sl_4 ω_2`, step 1  **[computed, `09_product_form.py`]**

Complete polynomial ansatz of the degree of the gluing map `S_1 → S_0` (61 basis elements):
chain maps 7, null-homotopic 6. Conditions (dimension of chain maps / of null-homotopic maps
satisfying the condition / quotient):

| condition | chain | null-hom. | quotient |
|---|---|---|---|
| none | 7 | 6 | 1 |
| product (`G_AB` identity on `Y`, `G_BC` identity on `X`, `G_BB` = X-part + Y-part) | 5 | 4 | 1 |
| dot-free | 1 | 1 | **0** |
| monotone (no strand crosses a red strand from right to left) | 2 | 1 | 1 |
| no label exchange (bijection = identity) | 0 | 0 | **0** |
| product + monotone | 2 | 1 | 1 |
| product + dot-free, or monotone + dot-free | ≤ 1 | — | **0** |

So: **the class has no dot-free representative and none without label exchanges**; "monotone"
and "product" are compatible with the class but leave one null-homotopic direction (it lives in
`G_BB` only: label-exchange terms `p1 ↔ p4` with one dot). In the product + monotone solutions
`G_AB = λ·ρ^X` and `G_BC = −ρ^Y` are the bare reduced diagrams.
