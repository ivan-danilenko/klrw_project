# 09 — The structure of the gluing maps of the cup (I-) brane

## RESUME NOTES (keep up to date)

* **Finished:** §§0–9 and Status (first complete version). Scripts `checks/09_lib.py` (library),
  `09_coeff_rule.py`, `09_square.py`, `09_product_form.py`, `09_division.py`, `09_bigon.py`,
  `09_higher.py`, `09_support.py`, `09_khom.py`, `09_phi_model.py`; logs `checks/09_logs/`.
* **Doing now:** —
* **Next (if resumed):** Conjecture R's homotopy `k` in closed form (more steps: `D_4` steps 1, 2, 6, 7
  with `09_khom.py`); the renormalisation of the intertwiner square at the 4 failing steps (§8.2);
  transport `Cone(N) → Cone(g)`; sl_5 ω_2 square/division/bigon on more steps (load ~1 min/step).
* **Intermediate results:** all in the sections below; raw outputs in `checks/09_logs/`.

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

**Proposition 1.3 [computed: all 6 adjacent steps of `sl_4 ω_2` and all 8 of `D_4 ω_1`,
`09_square.py`, logs `09_logs/square_*`].** The gluing component `g : S_{J'} → S_J` can be chosen
(in its homotopy class) with no component `a → c` (`p: A → C`) — the klrw representative has none
except at `D_4` step 1, where 8 such terms are removed by a homotopy (`09_lib.regauge`, log
`square_D4_s1_noAC.log`; the class survives: `09_product_form.py D4_w1 1 0 noAC`: 171/170, quotient 1)
— and then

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
null-homotopic ones is **one-dimensional** and `G_AB`, `G_BC` are not null-homotopic (all 14 steps;
dimensions chain/null-homotopic, `sl_4`: steps 2–4: `1/0`; step 1: `a→b''` 3/2, `b'→c` 2/1; step 5:
2/1, 3/2; `D_4`: steps 1, 2, 6, 7: `a→b''` 53/52, 9/8, 5/4, 27/26 and `b'→c` 25/24, 5/4, 9/8, 75/74;
steps 3, 4, 5: `1/0`). So **each edge is unique up to homotopy and scalar: the gluing problem of one
step reduces to two one-stack problems (the rightward edges `R^X`, `R^Y`) plus one homotopy.**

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

**Proposition 2.2 (the rule is forced by the grading) [proved].** Let `G` be any homogeneous
gluing component `S_{J'} → S_J` (degree `Δ(w) − Δ(v)` on the component `v → w`, envelope
differentials homogeneous of degree 0) whose `a → b''` part contains the term `λ·ρ^X` and whose
`b' → c` part contains `μ·ρ^Y`, with `λ, μ` Laurent monomials in `r, t, u` and `ρ^X`, `ρ^Y` the
reduced dot-free diagrams in which only `p` moves (through `X`, resp. `Y`, rightwards). Then
`λ e_X = κ · μ e_Y` for a rational number `κ`.

*Proof.* Grading (F2) of `PROOFS.md`. Let `a_0 ∈ a`, `b'_0 ∈ b'`, `b''_0 ∈ b''`, `c_0 ∈ c` be the four
vertices with the same states of all elements other than `p`. Homogeneity of the envelope
differentials gives `Δ(a_0) − Δ(b'_0) = deg m^X_p` and `Δ(b''_0) − Δ(c_0) = deg m^Y_p`, where
`m^X_p` (`m^Y_p`) is the elementary move of `p` (the leftward reduced diagram through `X`, `Y`;
by 05 Lemma 3.2 it is the `F = ∅` part of the cone map, and every term of a homogeneous map has the
same degree). Homogeneity of `G`: `deg λ = Δ(b''_0) − Δ(a_0) − deg ρ^X`, `deg μ = Δ(c_0) − Δ(b'_0) − deg ρ^Y`.
Hence

    deg λ − deg μ = (deg m^Y_p + deg ρ^Y) − (deg m^X_p + deg ρ^X) = 2κ_Y − 2κ_X,

where `κ_X = Σ_{z ∈ X ∪ {W_L}} [c, c(z)]` is the sum of the degrees of the crossings of `p` with the
strands of `X` (each crossed once by `m^X_p` and once by `ρ^X`), `[c,c] = −2q + σ_c`, `[c,c'] = q + ε_{cc'}`
for `c ∼ c'`, `[c, W_L] = q + ε_{kW}` if `c = k`, all others 0. With `N = N_X`, `A = #{y ∈ J : c(y) ∼ c}`,
`δ = [c = k]`:

    2κ_X = N(−4q + 2σ_c) + A(2q + 2ε_{cc'}) + δ(2q + 2ε_{kW}),
    deg e_X = N(2σ_c + 2δ_c) + A(2ε_{cc'} − δ_c) + δ(2ε_{kW} − δ_c),
    2κ_X − deg e_X = (A + δ − 2N)(2q + δ_c) = 2q + δ_c,

the last step by the **minuscule identity** `δ_{c,k} + #{y < p : c(y) ∼ c} − 2#{y < p : c(y) = c} = 1`
(the pairing `⟨λ − Σ_{y<p} α_{c(y)}, α_c^∨⟩`, which is 1 because `p` can be added to the ideal
`{y < p}` and in a minuscule representation `ν − α_c` is a weight iff `⟨ν, α_c^∨⟩ = 1`; all elements
of `J` of colour equal or adjacent to `c` are comparable with `p`, hence below it, so `A`, `N` count
exactly the `y < p`). Dually (right stack = stack of `V^*`, red colour `k*`, poset reversed)
`2κ_Y − deg e_Y = 2q + δ_c`. So `deg(λ e_X) = deg(μ e_Y)`. The degrees of `r_c, t_{cc'}, u_c`
(`σ_c + δ_c`, `2ε_{cc'} − δ_c`, `2ε_{cW} − δ_c`) are linearly independent (`r_c` is the only parameter
with a `σ_c`-component, `u_c` the only one with `ε_{cW}`, `t_{cc'}` and `t_{c'c}` are separated by
`δ_c`, `δ_{c'}`), so a Laurent monomial is determined by its degree, and `λe_X/(μ e_Y)` is a
scalar. ∎

So the *monomial* part of Theorem 2.1 is a consequence of homogeneity and of the minuscule
identity, for every minuscule representation; what the computation adds is that `κ = ±1` and that
the terms `λρ^X`, `μρ^Y` are present at every vertex (in the polynomial normalisation and, after a
regauge, as the leading terms of the renormalised edges, §4). The scalar `κ = ±1` is explained by
§5 (`E_X ≃ λe_X x_p`, `E_Y ≃ −μe_Y x_p`).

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
`G_AB = λ·ρ^X` and `G_BC = −ρ^Y` are the bare reduced diagrams. (These numbers agree with the
independent computation of `10_gluing_normal_form.md` §2.3 — dot-free impossible, strand-monotone
leaves a 1-dimensional family; normal forms are that file's subject, and I do not pursue them
beyond what the structural picture says, §7.)

*Sign convention for homotopies* (a bug found and fixed in the scripts): for anti-chain maps
`g` (`dg + gd = 0`) the null-homotopic ones are `d h − h d` (gauge `(1+h)D(1−h)`); for commuting
chain maps (`dE = Ed`, e.g. a composite of two anti-chain maps) they are `d h + h d`.

---

## 4. The four edges are renormalised intertwiners  **[computed, `09_division.py`]**

The natural moves (06 §§2–4, labelled calculus, with two red strands): `Ψ^X : a → b''`, `p`
crosses the block `X` rightwards, every crossing with a strand of colour `c = c(p)` replaced by the
intertwiner `φ = (x_l − x_r)ψ − r_c`; `Ψ^Y : b' → c` through `Y`; `Φ^X : b' → a`, `Φ^Y : c → b''`
leftwards. By naturality (06 Prop. 4.2, whose proof only uses the relations and holds with any
number of red strands) they commute with every diagram of `X` and of `Y`, so — after the vertex
sign twist that converts klrw's Koszul signs, found by `sign_twists` — they are anti-chain maps
between the true complexes `a, b', b'', c`. Put `ζ_X = ∏_{y∈X, c(y)=c}(x_p − x_y)` (labelled dots,
at the source), `ζ_Y` likewise.

**Observation 4.1 [computed: all 24 edges of the 6 steps of `sl_4 ω_2`, all 32 edges of the 8
steps of `D_4 ω_1` (step 1 after the regauge `G_AC = 0`); logs `09_logs/division_*`].** For every
edge `e`:

    Nat_e = ζ · R_e + (d h − h d)       has a polynomial solution R_e (complete ansatz), and
    True_e ≃ α_e · R_e   with   α = λ (edge G_AB),  μ (edge G_BC),  ±1 (edges F^X, F^Y),

and `R_e` is not null-homotopic. For the edges without a strand of colour `c` in the block
(`ζ = 1`): `True ≃ α·Nat`; with one (`sl_4 ω_2` step 1, `G_BC`, `p1` passing `p4`; step 5, `G_AB`
and `F^X`, `p4` passing `p1`) the natural map is divisible by `ζ` up to homotopy, the quotient is
unique up to homotopy (`dimR` = 1 means a one-parameter affine family of `R`, differing by
null-homotopic maps), and it is the true edge. For `F^X` this is 06 Prop. 5.2 / Theorem 6.2 (one
stack); **for the rightward edges `G_AB`, `G_BC` it is new**: *the gluing maps (i), (ii) are the
renormalised R-matrices "p passes the whole other block rightwards", `Ψ/ζ`, times the scalars
`λ, μ`.*

---

## 5. The renormalised bigon, directly  **[computed, `09_bigon.py`]**

`E_X := F^X·G_AB` (`p` goes left through `X` and back) and `E_Y := G_BC·F^Y` are commuting chain
maps `b' → b''` (same idempotents). Test: `E ≃ α · x_p · Id` (homotopies `dh + hd`, complete
polynomial ansatz; `Id` = identity braid, sign-twisted).

**Observation 5.1 [computed: all 6 steps of `sl_4 ω_2` and all 8 steps of `D_4 ω_1` (regauged),
logs `checks/09_logs/bigon_A3_w2.log`, `bigon_D4_w1.log`].**

    E_X ≃ λ e_X · x_p ,      E_Y ≃ − μ e_Y · x_p ,      neither null-homotopic,

e.g. `sl_4` step 1: `E_X ≃ r_2²t_21t_23u_2 x_p ≃ −E_Y`; step 2: `E_X ≃ u_2t_32 x_p`; step 5:
`E_X ≃ −r_2²t_21t_23u_2 x_p`; `D_4` step 1: `E_X ≃ r_1²r_2²t_12²t_21t_23t_24u_1 x_p` (`λ = r_1²r_2²t_12²t_21t_23t_24`,
`e_X = u_1`); `D_4` step 7: `E_X ≃ −r_1²r_2²t_12²t_21t_23t_24u_1² x_p`. This is the mechanism behind Theorem 2.1: **"p goes around a whole
stack and comes back" is, up to homotopy, `e·x_p`, the leading coefficient `e` of the
renormalised bigon `P/ζ²`; the square commutes up to homotopy iff `λe_X = μe_Y`, and `G_BB` is the
homotopy between `λE_X` and `−μE_Y`.**

**Remark 5.2 (where `u` comes from).** In this picture `u` enters exactly through the red strand of
the colour of `p` inside a block: if `c(p) = k` the bigon `P_X` contains the factor `u_k x_p`
("`p` crosses `W_L` to the right and back"), so `e_X` contains `u_k`; dually `u_{k*}` in `e_Y`. In the
polynomial normalisation the remaining `u`'s are the parameters needed to make the dot remainders
null-homotopic (§7: `u_k x_{p_min} ≃ 0` on a stack through the reverse move of its innermost strand).

---

## 6. Higher components  **[computed, `09_higher.py`, `09_support.py`]**

For `k > m` in the gluing order, `D² = 0` on the component `S_k → S_m` reads (Massey equation)

    d g_km + g_km d = − Σ_{m < l < k} g_kl g_lm .                                          (6.1)

**Observation 6.1 (no freedom in the higher components).** For every *non-adjacent* pair
(`J_m ⊊ J_k` with `|J_k ∖ J_m| ≥ 2`, or `J_m ⊄ J_k`), the anti-chain maps `S_k → S_m` of the degree of
`D` (complete polynomial ansatz) are all null-homotopic, `H(Hom(S_k,S_m)) = 0` in that degree:
`sl_4 ω_2` all 9 pairs, `D_4 ω_1` all 20, `sl_5 ω_2` the 4 pairs tested (logs `higher_A3_w2.log`,
`higher_D4_w1.log`, `higher_A4_w2_exceptions.log`; the dumps satisfy (6.1) everywhere). In fact the
space of anti-chain maps itself is **zero** in all these pairs except two of `D_4` (`S_2 → S_0`: 26,
`S_7 → S_5`: 27 anti-chain maps, all null-homotopic). Hence **given the adjacent components, every
higher component is determined by (6.1) up to gauge — uniquely, except at those two pairs where it
is unique up to `dh − hd`**; the only genuine choices in the whole cup brane are the adjacent
components (each unique up to homotopy and scalar, Ext = 1), and a homotopy at an adjacent step
propagates to the higher ones through (6.1). (For `ω_1` this is 02 Cor. 7.2(H): no elements at all
of the right degree; here elements exist — ansatz up to 456 — but no non-null-homotopic anti-chain
map.) For the *adjacent* pairs `H(Hom) = 1` exactly.

**Observation 6.2 (support: reflections).** Write `μ_J = λ − Σ_{y∈J} α_{c(y)}`. In the dumps of
`sl_5 ω_1`, `sl_6 ω_1`, `sl_4 ω_2` and `D_4 ω_1`, the component `S_k → S_m` (`J_m ⊊ J_k`) is non-zero
**iff `μ_m − μ_k = Σ_{y ∈ J_k∖J_m} α_{c(y)}` is a positive root**, i.e. iff `μ_k = s_β μ_m` for a positive
root `β` (for minuscule weights `μ − s_β μ = ⟨μ,β^∨⟩β = β`): 10 + 15 + 12 + 24 non-zero components,
all of root type; 0 + 0 + 2 + 3 zero ones, none of root type (`sl_4`: `{p2,p3}` = `α_1+α_3`, `P` = `α_1+2α_2+α_3`;
`D_4`: e.g. `P` = `2α_1+2α_2+α_3+α_4`). In the `sl_5 ω_2` dump 4 non-root components are non-zero
(`{p2,p3}`, `{p4,p5}`, `{p1..p4}`, `{p3..p6}`); by Observation 6.1 they are forced by the (gauge-
dependent) adjacent components there, so this does not contradict the expectation that **in a
suitable gauge `g_km ≠ 0` only for `μ_k = s_β μ_m`** — the shape of a BGG-type resolution, the
higher components being indexed by the Bruhat relations by reflections. **[conjecture]**

In poset language the leading terms of a higher component follow the `ω_1` pattern: for
`J_k ∖ J_m = {q < p}` (e.g. `sl_4` `S_2 → S_0`, `{p1 < p3}`): `p: A → B_R` with the lower element
`q: A → C` (coefficient `t_23`, the analogue of (i)_{d=2}), `q: B_L → C, p: A → C` (`u_2`, analogue of
(ii)_{d=2}), plus (iii)-type terms and label exchanges with the twin `p4`.

---

## 7. The case of a colour occurring once  **[proved: (a)–(d); computed: the rest]**

**Theorem 7.1.** Let `p ∈ P` be such that `c = c(p)` occurs only once in `P`; `J' = J ⊔ {p}` ideals.
Use the tree-formula model of the envelopes with the product sign of `PROOFS.md` Prop. 6, and let
`σ` denote the vertex sign `(−1)^{hdeg}` of the source.

(a) `F^X = m^X_p` and `F^Y = m^Y_p` (the elementary moves; no tree corrections).

(b) The reduced diagrams `ρ^X : p X Y → X p Y` and `ρ^Y : X p Y → X Y p` (only `p` moves,
rightwards) are natural: `(1_p ⊗ a)·ρ^X = ρ^X·(a ⊗ 1_p)` for every element `a` of the algebra of the
block `X` (strands of `J` and `W_L`), and likewise for `Y`. Hence `σρ^X ⊠ 1_Y : a → b''` and
`σ 1_X ⊠ ρ^Y : b' → c` are anti-chain maps.

(c) `m^X_p · ρ^X = P_X · e`, `ρ^Y · m^Y_p = P_Y · e` with
`P_X = Q_{c c(y_-)}(x_p, x_{y_-})` if `p` is not the minimum of `P` (`y_-` = the unique element of `J` of a
colour adjacent to `c`), `P_X = u_k x_p` if `p` is the minimum (then `c = k`); `P_Y` likewise with the
unique element `y_+` of `K'` of adjacent colour, resp. `u_{k*}x_p` if `p` is the maximum.

(d) For Laurent monomials `λ, μ` and a map `G_BB : b' → b''`,
`G = λσρ^X + μσρ^Y + G_BB` is an anti-chain map `S_{J'} → S_J` iff
`d G_BB + G_BB d = ∓(λ P_X − μ P_Y)` (multiplication operators on the cube `b`, signs as in §1). If
`λ t_{c,c(y_-)} = μ t_{c,c(y_+)}` (with `t_{c,W} := u`; this is `λ e_X = μ e_Y`) the right side is
`λ t_{c(y_-),c} x_{y_-} − μ t_{c(y_+),c} x_{y_+}`, and `G_BB = λ t_{c(y_-),c} H_- − μ t_{c(y_+),c} H_+` for
any null-homotopies `H_∓` of `x_{y_∓}` on `X`, resp. `Y`.

*Proof.* (a) 05 Lemma 3.2 applied to the outermost slot `m = p` of the left stack of `J'`: the terms of
kind (β) have `F = ∅`; kind (γ) needs a pair `(a, p)`, i.e. another slot of colour `c`: none. The same for
the right stack. (b) Dots: they slide through crossings of different colours and red–black
crossings (R2). A crossing `ψ_i` of two strands `S, S'` of the block: the braid move of `ψ_i` past the
strand `p` is a triple point of `p, S, S'` in which `p` is an outer strand (it enters from one end);
it is bad only if the two outer strands are black of one colour and the middle one adjacent or red
(README); the outer strands are `p` and one of `S, S'`, which has a colour `≠ c`. So every braid move
is exact and commutation moves are (R1); `ρ^X` commutes with every generator of the algebra of `X`,
hence with every element (the relations are local, `ι_L`, `ι_R` are homomorphisms). The envelope
differentials restricted to `a` and `b''` are both `d_X ⊠ d_Y` with `p` a spectator (05 Lemma 3.2,
case 1 and (α); Prop. 6 for the second stack), so `ρ^X ⊠ 1` commutes with them, and the vertex
sign `σ` turns a commuting map of odd total degree into an anti-commuting one (the computation
`D(σf) + (σf)D = σ(df − fd)` with the Koszul rule `d(x⊗y) = (−1)^{|y|}dx⊗y + x⊗dy`). (c) The word
`m^X_p ρ^X` moves only `p`, which crosses every strand `z` of the block twice and nothing else; no
three strands cross pairwise, no two strands of equal colour cross (c unique), and the strands of
the pairs `{p, z}` cross no strand of their own colour. So 05 Lemma 1.3 applies: the product is
`∏_z Q_{pz}` times the reduced diagram of the identity, `Q_{pz} = Q_{c,c(z)}(x_p,x_z)` for adjacent
colours, `u_k x_p` for `z = W_L` of colour `c`, `1` otherwise. By the minuscule identity (proof of
Prop. 2.2) with `N = 0`, `#{y < p : c(y) ∼ c} + δ_{c,k} = 1`, and all elements of `J` of adjacent
colour are below `p`: exactly one factor is `≠ 1`. Dually for `Y`. (d) Split `D² = 0` on the cone by
the position of `p`: the blocks `a → b''`, `b' → c` are (b); there is no block `a → c`; the block
`b' → b''` is `F^X·G_AB + G_BC·F^Y + dG_BB + G_BBd = 0`, and by (c) the first two terms are `±λP_X`,
`±μP_Y` times the identity. ∎

**Complements [computed].** (e) *Dot lemma.* In all unique-colour steps of the data the dot
remainders are null-homotopic after multiplication by the polynomial-normalisation monomials, and
the homotopies are reverse elementary moves ("one further element moves one region to the
right"): `sl_4 ω_2` steps 2–4: `y_- = p1`, `u_2 x_{p1} = [d, H_{p1}]`, `H_{p1}` = `p1: A → B_L`
(innermost strand, crossing only `W_L`), `y_+ = p4`, `u_2x_{p4} = [d, H_{p4}]`, `H_{p4}` = `p4: B_R → C`;
hence (iii) = `t_{2,c(p)}(H_{p1} − H_{p4})`, the `GLUING.md` §3 description; `D_4` steps 3–5:
`t_{21}u_1 x_{p2} = [d, u_1H_{p2} − t_{12}H_{p1}]` (telescoping through `p2 → p1 → W_L`, as in `ω_1`).
For `ω_1` the dot lemma is the Koszul telescoping of 02 §5 (`Σ(−1)^xT_xQ_x = 0`). A general proof
for stacks with repeated colours (`y_-` of a colour occurring again in `J`) is open; the natural
route is recursive: on `Cone(F^{X'}_y)` (`y` outermost) the renormalised bigon `F R ≃ e x_y` (§5) is
a null-homotopy of `e x_y`. (f) *Uniqueness.* `Ext = 1` at these steps (`GLUING.md`), and the
square / edges are unique up to homotopy (§1); in `sl_4 ω_2` and `D_4` the whole gluing map is
unique (`1/0`), in `sl_5 ω_2` step 4 (`p2`, colour 1 once) not (`70/69`): **uniqueness of the
representative is not a property of the moving element alone** — the homotopies there involve
label exchanges of the other repeated colours in `X` or `Y`. (g) For `ω_1` every colour is unique,
and (a)–(e) are exactly 02's Theorem A at `d = 1` (types (i), (ii), (iii)).

---

## 8. Constructions that compute the gluing map

### 8.1 The edges by division (rightward analogue of Conjecture H)

**Definition 8.1.** For an adjacent step and the block `X`, with `ζ'_X = ∏_{y∈J, c(y)=c}(x_p − x_y)`
(labelled dots at the source) and the natural move `Ψ^X` (`p` passes `X` rightwards, `φ` at every
same-colour crossing), a *rightward renormalisation* is a pair `(R^X, k^X)`, `R^X : a → b''`
polynomial, `k^X : a → b''` a homotopy, with

    Ψ^X = ζ'_X · R^X + (d k^X − k^X d).                                                   (8.1)

`R^Y, k^Y` likewise with `Ψ^Y` and `ζ'_Y`. **Conjecture R:** for every minuscule step a
rightward renormalisation exists, `R` is unique up to homotopy, and `G_AB ≃ λR^X`, `G_BC ≃ μR^Y`
(computed: all 56 edges of `sl_4 ω_2` and `D_4`, §4). By the lemma of 06 Remark 8.0(c), replacing
`k` by `k + ζ'·k'` changes `R` by `dk' − k'd`: the choice of `k` is exactly a choice of gauge.

*The homotopy `k` at colour multiplicity 2* (`checks/09_khom.py`, sparsest solutions):
`sl_4 ω_2` step 5 (`p = p4`, twin `p1 ∈ X`): `k^X` = `±r_2·[p1:•>BR(p4), p4:A>•(p1), p2: A>BL]` at the
four sources with `p2 = A`: **the pure exchange of `p` with its twin, together with one linker of
adjacent colour (`p2`, colour 1; equally `p3`) moving one region to the right** — the reversed
analogue of the hanging pair of Conjecture H (06 §7.2, there: `h = ±r·`exchange of `a` and `m` with
trees hanging from the pair). Step 1 (`p = p1`, twin `p4 ∈ Y`): `k^Y = ±r_2·[p1:BL>•(p4), p4:•>C(p1),
p3: BR>C]` (+ one dotted term `r_2u_2(x_{2,1} − x_{2,2})·[…]`, a `ζ'`-multiple, i.e. removable gauge).
The space of `k` is 2-dimensional in both cases (the linker `p2` or `p3`). `D_4` step 2 (`p = p2`,
twin `p5 ∈ Y`, log `09_logs/khom_D4_s2_RY.log`): the same shape, `k^Y = ±r_2·[p2:BL>•(p5), p5:•>C(p2),
p3: BR>C]` summed over the states of the other elements, plus dotted terms
`r_2t_21(x_{2,1} − x_{2,2})·[exchange, p3 and p4 both to C]`, which are `ζ'`-multiples (gauge). In all
three cases the linker is an element **between `p` and its twin in the poset, of a colour adjacent to
`c`** — exactly the linking condition `a_q < j < b_q`, `c(j) ∼ c(q)` of the tree formula. A closed formula for `k`
(trees of linked elements moving right, for any multiplicity) is the analogue of Conjecture H and
is **open**; the data agent can test the candidate
`k = Σ_{y twin} ±r_c · (exchange p ↔ y) · Σ_{z linker} (z moves one region right)`.

### 8.2 The intertwiner model of one step

**Proposition 8.2 (the intertwiner cube is a Koszul complex) [proved].** In the intertwiner cube
`C_Φ` of one stack (06 §4, any word, any red colour) let `Ψ_j(I) : e_{I∖j} → e_I` (`j ∉ I∖j`) be the
reverse elementary move of slot `j` with intertwiners. Then `Φ_i Ψ_j = Ψ_j Φ_i` for `i ≠ j` (as
elements between the same idempotents) and `Φ_j Ψ_j = Ψ_j Φ_j = P_j e`, with the labelled polynomial
`P_j = q_{jW} ∏_{z<j} q_{jz}`. Consequently `h_j := ±Ψ_j` (the Koszul sign of 06 Prop. 4.3) satisfies
`d_Φ h_j + h_j d_Φ = P_j·id`, and every labelled polynomial in the ideal `(P_1, …, P_m)` acts
null-homotopically on `C_Φ`, by the homotopy `Σ c_j h_j`.

*Proof.* Product rule 06 Prop. 3.5: `Φ_i` inverts the pairs `{i, W}`, `{i, z}` (`z < i`); `Ψ_j` the pairs
`{j, W}`, `{j, z}` (`z < j`). For `i ≠ j` no pair is inverted by both factors of `Φ_iΨ_j` or of `Ψ_jΦ_i`
(the only candidate `{i, j}` is inverted in exactly one factor of each product, by the larger slot),
and both products realise the same labelled permutation; so both equal `𝒟` of it. In `Φ_jΨ_j` every
pair inverted by `Φ_j` is inverted back: the product is `∏ q` over these pairs times the identity.
Labelled polynomials commute with all `𝒟` (06 Prop. 3.3). The sign bookkeeping is that of the
Koszul complex (06 Prop. 4.3). ∎

So in the intertwiner world **the dot lemma is free**, and the gluing problem of a step becomes
ideal membership:

**Definition 8.3 (intertwiner square).** For an adjacent step let `S^Φ_{J'} = Cone(Φ^X)`,
`S^Φ_J = Cone(Φ^Y)` (products of the intertwiner cubes of the two stacks; `d² = 0` for free,
06 Prop. 4.3), and

    N_AB = α · ζ_Y ζ'_Y · Ψ^X ,   N_BC = β · ζ_X ζ'_X · Ψ^Y ,   N_BB = Σ_j c_j h_j ,

(`ζ_Y = ∏_{y ∈ K', c(y) = c}(x_y − x_p)`; the labelled polynomials `ζζ'` compensate the different
numbers of twins on the two sides). `N` is an anti-chain map `S^Φ_{J'} → S^Φ_J` iff

    α ζ_Y ζ'_Y P_X ∓ β ζ_X ζ'_X P_Y = Σ_j c_j P_j      in the labelled polynomial ring,      (8.2)

`P_X = ∏_{z ∈ J} q_{pz}·(u_kx_p)^{[c=k]}` (exact, product rule), `P_Y` likewise, `j` over the slots of both
stacks (`P_j` as in Prop. 8.2: inner = below `j` in the left stack, above `j` in the right stack).

**Observation 8.4 [computed, `09_phi_model.py`, log `09_logs/phi_model.log`; Gröbner bases over
`ℚ[r,t,u,x]`, membership after inverting the parameters].** With `α = e_Y`, `β = e_X` (§2), (8.2) is
solvable at **34 of 38** steps: all of `sl_{n+1} ω_1` (`n ≤ 5`), all 6 of `sl_4 ω_2`, 10/12 of `sl_5 ω_2`,
6/8 of `D_4`. For `ω_1` (no twins) it is exactly the linear relation `Σ(−1)^xT_xQ_x = 0` of 02 Lemma 5.1
and `N` **is** the `d = 1` part of the `ω_1` I-brane ((i), (ii), and (iii) = the Koszul homotopy
`Σ c_j h_j`): *the `ω_1` I-brane is its own intertwiner model.* Without the factors `ζζ'`, (8.2) fails at
every step with `N_X ≠ N_Y`. **It fails at the four extreme steps** `sl_5` `S_1→S_0`, `S_9→S_8`, `D_4`
`S_1→S_0`, `S_7→S_6` — exactly the steps at which the block containing the twin of `p` contains a
*second* twin pair (`p3, p6` resp. `p2, p5`): there `ℚ(r,t,u)[x_Y]/(P_j)` has rank `> 1` (`P_{p2}` has
`x_{p2}`-degree 3) and the renormalisation must involve the other twins too (presumably the full
diagonal `ζ_I` of the comparison maps `G` of 06 Def. 6.2). Open: the right renormalisation there,
and the **transport** — a chain map `Γ` between `Cone(N)` and the true `Cone(g)`, built from the
comparison maps `G_{J'}, G_J` (products of 06 Def. 6.2 for the two stacks), with
`N·G_J ≃ ν·G_{J'}·g` for a central `ν` (degree count of the leading terms gives `ν ∝ ζ_X ζ_Y²`, up to the
twin factors above); with it "glue in the intertwiner model, then divide" would be a general
formula. Not attempted.

---

## 9. Two occurrences of a colour (question 5)  **[what the data show]**

When `p` has a twin `y` (same colour) in the other block, three things change compared with the
`ω_1` three-term complex `B_L → A ⊕ C → B_R` of `p`: (1) the renormalised bigon acquires `r_c²` (the
intertwiner square `φ² = r²`) and the edge through the twin's block is `Ψ/ζ'`, not the bare
crossing; (2) the edge is unique only up to homotopy, the homotopies being the *label exchanges*
`p ↔ y` with a linker crossing a red strand (`10_gluing_normal_form.md` §2.1: six such homotopies
`r_2 t_{2c}` / `r_2 u_2` at `sl_4` step 1; the `k` of §8.1); (3) the class has no dot-free and no
exchange-free representative (§3, and 10 §2.3: a rigid dotted term). The terms "of order `r_2` in
which `p1` and `p4` exchange labels, some with one dot" of `GLUING.md` §3 are therefore (a) the
`r`-part of the intertwiner `φ = (x_p − x_y)ψ − r` surviving the division by `ζ' = x_p − x_y`, and
(b) gauge. In the labelled polynomial representation `φ` acts as `r·(swap of the two labels)`, so the
two strands of colour `c` interact only through the twisted group algebra of `S_2`; the question
"which module of the nilHecke-type algebra `NH_2` replaces the three-term complex" is, in this
picture, the question of the renormalisation of the intertwiner square (8.2) — open.

---

## Status

**Proved (human-checkable, in this file):**
* Prop. 2.2: the monomial part of the coefficient rule (`λe_X = κ μe_Y`, `κ ∈ ℚ`) for every minuscule
  representation and every adjacent step, from homogeneity, independence of the parameter degrees
  and the minuscule identity.
* Theorem 7.1 (a)–(d): for a colour occurring once, the four edges are the bare elementary /
  reverse moves, natural; their composites are a single linear bigon; the gluing condition reduces
  to a homotopy for a dot remainder.
* Prop. 8.2: the intertwiner cube of any stack is a Koszul complex (reverse moves are exact
  homotopies of the labelled bigon polynomials).
* Elementary: the block decomposition of §1 (Observations 1.1, 1.2) and the Massey equation (6.1).

**Verified by computation only (exact, polynomial algebra over ℚ; cases listed in each section):**
* the square structure (Prop. 1.3: `sl_4 ω_2`, `D_4`), each edge unique up to homotopy and scalar;
* the coefficient rule with `κ = ±1` (Theorem 2.1: 48/48 steps, all dumps);
* edges = renormalised intertwiners (Obs. 4.1: 56/56 edges);
* renormalised bigon `E_X ≃ λe_X x_p ≃ −E_Y` (Obs. 5.1: 14/14 steps);
* no freedom in higher components (Obs. 6.1: `H = 0` at 33 non-adjacent pairs); root support (Obs. 6.2, with
  4 gauge-dependent exceptions in the raw `sl_5` dump);
* intertwiner square closes (Obs. 8.4: 34/38 steps); the shape of `k` (§8.1, two steps);
* dot lemma instances (Thm. 7.1 (e)).

**Conjectured:** Conjecture R (§8.1) in general; `κ = ±1` in general; Obs. 6.1 and the reflection
support (in a suitable gauge) in general; the dot lemma for all minuscule stacks.

**Failed / corrected:**
* (bug) the first versions of `09_square/09_product_form/09_division` used `dh + hd` as null-
  homotopic anti-chain maps; corrected to `dh − hd` (the numbers of §3 were unaffected, the
  division results of §4 depend on it).
* the bare intertwiner square (no `ζζ'`) never closes when `N_X ≠ N_Y`; the `ζζ'`-renormalised one
  fails at the four steps with a second twin pair in a block (§8.2).
* "unique when the colour of `p` occurs once" is false in `sl_5 ω_2` (step 4): uniqueness of the
  representative depends on the other repeated colours (§7 (f)); the *class* and the edges are
  unique up to homotopy in all cases.
* normal forms: dot-free and exchange-free representatives do not exist (§3, agreeing with 10).

**Open:** a closed formula for `k` (Conjecture R) and hence for `R^X` with multiplicity ≥ 2; the
general dot lemma; the transport from the intertwiner model (§8.2), including the renormalisation
at steps with two twin pairs; a proof of Obs. 6.1 (degree argument?) and of the reflection support;
the module-theoretic meaning of the two-occurrence structure (§9).
