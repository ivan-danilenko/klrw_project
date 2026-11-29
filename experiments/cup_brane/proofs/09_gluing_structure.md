# 09 — The structure of the gluing maps of the cup (I-) brane

## REVISION NOTES (fixer, 2026-11-29, in response to `R09_12_referee.md`)

Point numbers are those of the report's §C. "Post-referee" = written after the report, **not refereed**.
My scripts: `checks/F09_thm71.py`, `checks/F09_extsign.py`; logs `checks/F09_logs/`.
* **C1 (Theorem 7.1(b) second half, (d): sign error).** §7 rewritten: the `ρ^Y` piece carries
  `σ' = (−1)^{|U|+|U_Y|} = −(−1)^{|U_X|}` (12's `ext_sign`), (7.1) carries the twist `τ = (−1)^{|U_X|}`, the
  null-homotopies in (d) are now conditional ("if `H_∓` exist"), the minimum/maximum case of the formula is
  stated, (a) gives the cube signs `F^X = (−1)^{|U_Y|}m^X_p`, `F^Y = m^Y_p` (C6). New proofs of (b) second half
  and (d) (a sign table of the four cubes) — **post-referee**. Verified by my own exact computation at all
  vertices: every unique-colour step of `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_1` and, not used by the referee,
  `sl_5 ω_2` (with default and with random chains), `sl_6 ω_2`, `D_4 ω_3`, `D_5 ω_1`: 34 of 34 steps; 09's old
  sign fails at exactly the 33 steps with `K' ≠ ∅`.
* **C2, C10 (Corollary 11.2).** Restated with explicit vertex twists equal to 12's signs (checked against
  `12_lib.ext_sign`, 24 168 cases); proof = 12 Theorem 2.3 plus a translation into the language of 7.1
  (post-referee); coverage corrected: `sl_5 ω_2` has four such steps (`S_3→S_2`, `S_5→S_2`, `S_6→S_3`,
  `S_6→S_5`), not one; Rule 11.1's trial sign recipe marked as superseded; the "failures" of §11's test
  marked as a sign problem only (12 §2.5).
* **C4, C6 (Proposition 2.2).** Hypothesis (V) on the vertex degrees stated (cone-form / tree-formula
  envelopes); new Lemma 2.3 (independence of the parameter degrees by leaf peeling on the Dynkin forest)
  and Lemma 2.4 (`Δ_J − Δ_{J'}` constant on `a` and on `b'`, so no matched vertices are needed) — both
  **post-referee**; `κ` stated for scalar multiples of monomials (`κ = 1` for monomials). The statement is
  unchanged in substance.
* **C6.** Prop. 8.2: "(`j ∉ I∖j`)" replaced by "for `j ∈ I`".
* **C7.** §2: "(i), (ii) present at every vertex" corrected — false in the klrw dumps (10 of 47 steps miss
  sources, listed from `09_logs/coeff_rule_all.log`), true in N (10 Rule 8.1, 34 of 34).
* **C12 (counts), each confirmed against the log by me:** Theorem 2.1 **47 of 47** (`coeff_rule_all.log`,
  identical to the referee's rerun; 6 of 6 more for the `l¹` dump); Obs. 8.4 **37 of 41** (`phi_model.log`:
  15 + 6 + 10 + 6); §8.3 **41 of 41** (`phi_fix.log`: the four failing steps pass with `D`); Status updated;
  the "Not done" list corrected (the dump-free builder `09_newcase.py` exists, `newcase_D5_w1.log`: `D² = 0`
  at both `D_5 ω_1` steps). Also §11: the remark on `sl_6 ω_2` restricted to the prefix steps `09_newcase.py`
  builds (other `sl_6 ω_2` steps are under Corollary 11.2).
* No disagreement with the referee.

## RESUME NOTES (keep up to date)

* **Finished:** rounds 1–2 (§§0–11); round 3 partial (§12: corrected dot homotopies tested on the
  two failing `sl_5` steps, Conjecture D; the `r_ku_k` analogy; exterior-algebra sign rule for
  Corollary 11.2).
* **Doing now:** — (round 3 handed back).
* **Next (if resumed):** test Conjecture D (transpose of the Conjecture-H cone map of a chain element)
  on `sl_5 ω_2` `S_4→S_1`, `S_8→S_7`; implement the §12.3 sign rule in `09_newcase.py` (tree-formula
  envelopes in the `a/g` encoding) and drop the sign trial; compare the generator term by term with
  10's N-maps (`checks/10_data/annotated_terms.json`); higher components in N (root support).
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
with a pair `(a, p)`; as a component of the cube of pairs it carries the Prop. 6 sign `(−1)^{|U_Y|}`,
cf. Theorem 7.1(a) — added after R09_12), `F^Y` = `p` crosses `Y` leftwards (right stack, no extra sign). On `a`, `b'`, `b''`, `c` the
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
(1+2+3+4+5+6 steps), `sl_4 ω_2` (6), `sl_5 ω_2` (12), `D_4 ω_1` (8): **47 of 47 steps** (log
`09_logs/coeff_rule_all.log`; the earlier "48" was a miscount, R09_12 §F.1), and 6 of 6 for the
`l¹`-normal-form dump `A3_w2__l1` (run separately, `R09_logs/rerun_coeff_rule_l1.log`). Examples: `sl_4 ω_2` step 1 (`p1`, colour 2, `N_Y = 1`):
`e_X = u_2`, `e_Y = r_2² t_21 t_23 u_2`, `λ = r_2² t_21 t_23`, `μ = 1`; `D_4` step `S_1 → S_0` (`p1`,
colour 1, `N_Y = 1`): `e_X = u_1`, `e_Y = r_1² t_12² u_1`; `sl_5 ω_2` `S_9 → S_8` (`p6`, colour 3,
`N_X = 1`): `e_X = r_3² t_32² t_34`, `e_Y = u_3`. For `ω_1` it is `μ/λ = τ_k = t_{k,k−1}/t_{k,k+1}`,
the coefficient of (ii)_1 in `GLUING.md` §2.

**Proposition 2.2 (the rule is forced by the grading) [proved; statement and proof revised after
R09_12 (§C.4, §C.6) — the revised parts (hypothesis (V), Lemmas 2.3, 2.4) are post-referee, not
refereed].** Assume

* **(V)** the vertex degrees of the two envelopes are those of the cube of pairs: in the convention
  "a component `v → w` has degree `Δ(w) − Δ(v)`",
  `Δ(U) = −D_L(U ∩ left stack) − D_R(U ∩ right stack) + s_E`, with `D_L`, `D_R` the cube degrees of
  `PROOFS.md` §1.3 for the two stacks (red strands `W_L`, `W_R`) and `s_E` a constant per envelope.

(V) holds for the tree-formula envelopes (PROOFS Prop. 2, Prop. 6), and for every homogeneous envelope
of cone form whose differential contains, at every vertex `U ∋ j`, the elementary move `m_j(U)` with a
non-zero *scalar* coefficient (the cube is connected by these edges and `deg m_j(U) = D(U) − D(U ∖ j)`,
PROOFS Lemma 1, Prop. 2). For other envelopes (V) is a hypothesis; the first version used it tacitly
("`m^X_p` is a term of `d`"), R09_12 §B.1. Let `G` be a homogeneous gluing
component `S_{J'} → S_J` (degree `Δ_J(w) − Δ_{J'}(v)` on the component `v → w`, the shifts of the cone
absorbed into the constants `s_E`) whose `a → b''` part contains, at some vertex, the term `λ·ρ^X` and
whose `b' → c` part contains, at some vertex, the term `μ·ρ^Y`, with `λ = αλ_0`, `μ = βμ_0`, `α, β ∈ ℚ^×`,
`λ_0, μ_0` Laurent monomials in `r, t, u`, and `ρ^X`, `ρ^Y` the reduced dot-free diagrams in which only
`p` moves (through `X`, resp. `Y`, rightwards). Then `λ_0 e_X = μ_0 e_Y`, i.e. `λ e_X = κ · μ e_Y` with
`κ = α/β ∈ ℚ^×`; in particular `κ = 1` if `λ, μ` are monomials.

**Lemma 2.3 (the parameter degrees are independent) [post-referee].** The map sending an exponent
vector `(n_c, m_{cc'}, l_c) ∈ ℤ^{params}` to `Σ n_c deg r_c + Σ m_{cc'} deg t_{cc'} + Σ l_c deg u_c ∈ G`
(grading (F2) of `PROOFS.md`) is injective; so a Laurent monomial in `r, t, u` is determined by its
degree. *Proof.* Let the sum vanish. Compare coefficients (F2: `deg r_c = σ_c + δ_c`,
`deg t_{cc'} = 2ε_{cc'} − δ_c`, `deg u_c = 2ε_{cW} − δ_c`, one generator `ε_{cc'}` per edge): at `σ_c`,
`n_c = 0`; at `ε_{cW}`, `2l_c = 0`; at `ε_{cc'}`, `2(m_{cc'} + m_{c'c}) = 0`; at `δ_c`,
`n_c − Σ_{c'∼c} m_{cc'} − l_c = 0`. So `b(c,c') := m_{cc'}` is antisymmetric on the oriented edges and
`Σ_{c'∼c} b(c,c') = 0` at every node. The Dynkin diagram is a forest: if `b ≠ 0`, the edges with
`b ≠ 0` form a non-empty forest; at a leaf `c` of it, with neighbour `c'` in it, the node equation reads
`b(c,c') = 0`, a contradiction. ∎ (This is the leaf-peeling argument of PROOFS Cor. 3.1. The forest
hypothesis is needed — on a cycle `b = ±1` around it solves the equations — so the earlier sentence
"`t_{cc'}` and `t_{c'c}` are separated by `δ_c`, `δ_{c'}`" was not a proof, R09_12 §B.1. The referee
checked the rank numerically in 11 cases, `R09_logs/paramrank.log`.)

**Lemma 2.4 (vertex independence) [post-referee].** Under (V), `Δ_J(U) − Δ_{J'}(U)` takes one value
`c_a` for all `U ⊆ J ∪ K'` (`U` read as a vertex of `b''` and of `a`), and one value `c_b` for all `U ∋ p`
(`U` read as a vertex of `c` and of `b'`); and `c_a − c_b = κ_Y − κ_X` (notation below). *Proof.* In
`PROOFS.md` §1.3, `D(I) = Σ_{x∈I} d(x)` with `d(x) = w_{c(x)} + Σ_{i<x}[c(i),c(x)]`, which depends only on
`x` and the slots inner to `x`. The left stack of `S_{J'}` is that of `S_J` with `p` added outermost, the
right stack of `S_J` is that of `S_{J'}` with `p` added outermost. Hence for `p ∉ U` the `D`-values of the
two stacks agree on both envelopes and `Δ_J(U) − Δ_{J'}(U) = s_J − s_{J'}`; for `p ∈ U` the left stack of
`S_{J'}` contributes in addition `d_L(p) = w^L_c + Σ_{y∈J}[c(y),c]` and the right stack of `S_J`
`d_R(p) = w^R_c + Σ_{y∈K'}[c(y),c]`, both independent of `U`. So
`c_b = s_J − s_{J'} − d_R(p) + d_L(p)` and `c_a − c_b = d_R(p) − d_L(p)`. Finally `d_L(p) = κ_X`,
`d_R(p) = κ_Y`. ∎ (This is the precise form of "the block differentials act identically on `a` and `b''`,
resp. `b'` and `c`" (05 Lemma 3.2, case 1 and (α)); it removes the earlier tacit assumption that the
terms `λρ^X`, `μρ^Y` sit at four vertices with the same states of the other elements. The referee
verified the vertex independence numerically at random vertices, `R09_logs/degrees.log`.)

*Proof of Proposition 2.2.* Grading (F2) of `PROOFS.md`. Let `λρ^X` occur at the component `U_1 → U_1`
(`U_1 ∈ a`) and `μρ^Y` at `U_2 → U_2` (`U_2 ∈ b'`). The diagram `ρ^X` crosses the strand of `p` once with
every strand of `X` (the strands of `J` and `W_L`) and nothing else, whatever the vertex; so
`deg ρ^X = κ_X`, and likewise `deg ρ^Y = κ_Y`, where

    κ_X = Σ_{z ∈ X ∪ {W_L}} [c, c(z)],      κ_Y = Σ_{z ∈ Y ∪ {W_R}} [c, c(z)],

`[c,c] = −2q + σ_c`, `[c,c'] = q + ε_{cc'}` for `c ∼ c'`, `[c, W_L] = q + ε_{kW}` if `c = k`, all others 0.
(These are also the degrees of the elementary moves `m^X_p`, `m^Y_p` of `p`, PROOFS Lemma 1.)
Homogeneity of `G` and Lemma 2.4: `deg λ_0 + κ_X = c_a`, `deg μ_0 + κ_Y = c_b`. Hence

    deg λ_0 − deg μ_0 = (c_a − c_b) − κ_X + κ_Y = 2κ_Y − 2κ_X.

With `N = N_X`, `A = #{y ∈ J : c(y) ∼ c}`, `δ = [c = k]`:

    2κ_X = N(−4q + 2σ_c) + A(2q + 2ε_{cc'}) + δ(2q + 2ε_{kW}),
    deg e_X = N(2σ_c + 2δ_c) + A(2ε_{cc'} − δ_c) + δ(2ε_{kW} − δ_c),
    2κ_X − deg e_X = (A + δ − 2N)(2q + δ_c) = 2q + δ_c,

the last step by the **minuscule identity** `δ_{c,k} + #{y < p : c(y) ∼ c} − 2#{y < p : c(y) = c} = 1`
(the pairing `⟨λ − Σ_{y<p} α_{c(y)}, α_c^∨⟩`, which is 1 because `p` can be added to the ideal
`{y < p}` and in a minuscule representation `ν − α_c` is a weight iff `⟨ν, α_c^∨⟩ = 1`; all elements
of `J` of colour equal or adjacent to `c` are comparable with `p`, hence below it, so `A`, `N` count
exactly the `y < p`). Dually (right stack = stack of `V^*`, red colour `k*`, poset reversed)
`2κ_Y − deg e_Y = 2q + δ_c`. So `deg(λ_0 e_X) = deg(μ_0 e_Y)`, and by Lemma 2.3 the two Laurent
monomials `λ_0e_X`, `μ_0e_Y` are equal. ∎

So the *monomial* part of Theorem 2.1 is a consequence of homogeneity and of the minuscule
identity, for every minuscule representation; what the computation adds is that `κ = ±1`, i.e. the
scalars of `λ` and `μ` agree up to sign. *Presence of the terms (corrected after R09_12 §C.7):* in the
klrw dumps the terms (i), (ii) are **not** present at every source of their part — at 10 of the 47
steps of `09_logs/coeff_rule_all.log` one of them misses sources: `sl_4 ω_2` `S_1→S_0` ((i) at 7 of 8
sources), `sl_5 ω_2` `S_1→S_0` ((i) 23, (ii) 29 of 32), `S_2→S_1` and `S_5→S_4` ((i) 28 of 32), `S_4→S_1`
((i), (ii) 30 of 32), `S_8→S_7` and `S_9→S_8` ((i), (ii) 26 of 32), `D_4 ω_1` `S_1→S_0` ((i) 24, (ii) 29 of 32),
`S_2→S_1` ((i) 28 of 32), `S_7→S_6` ((i), (ii) 26 of 32) — the dumps are not in a normal form. In the normal
form N of `10_gluing_normal_form.md` they are present at every source, with one monomial each (10
Rule 8.1: 34 of 34 adjacent components). (After a regauge they are the leading terms of the
renormalised edges, §4.) The scalar `κ = ±1` is explained by §5 (`E_X ≃ λe_X x_p`, `E_Y ≃ −μe_Y x_p`).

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

## 7. The case of a colour occurring once  **[proved: (a)–(d), with the sign of (b), (d) corrected after R09_12; computed: the rest]**

*Revision (R09_12 §C.1).* The first version of (b) and (d) put the vertex sign `σ = (−1)^{|U|}` of the
source on the `ρ^Y` piece. That is false: `σ·ρ^Y` is not an anti-chain map `b' → c` (it anti-commutes
with the `X`-part and commutes with the `Y`-part of the differentials), and `λσρ^X + μσρ^Y + G_BB` is a
gluing component for no `G_BB` as soon as `μ ≠ 0` and `K' ≠ ∅` (the referee's `R09_signs71.py`; my
`checks/F09_thm71.py`, control `(b2ctl)`: fails at exactly the steps with `K' ≠ ∅`). The correct twist on
the `ρ^Y` piece is `σ' = (−1)^{|U|+|U_Y|} = −(−1)^{|U_X|}`, which is 12's `ext_sign` (12 §1). The statements
(b) (second half) and (d) below and their proofs are **post-referee (not refereed)**; (a) (with the cube
signs now written out), (b) (first half) and (c) are unchanged in substance.

**Theorem 7.1.** Let `p ∈ P` be such that `c = c(p)` occurs only once in `P`; `J' = J ⊔ {p}` ideals.
Use the tree-formula model of the envelopes with the product sign of `PROOFS.md` Prop. 6: global slot
order = the left stack (innermost first), then the right stack (innermost first); `p` is the outermost
slot of the left stack of `S_{J'}` and of the right stack of `S_J` (§1). For a vertex `U` (the set of
elements in the upper state `B_L` or `C`) write `U_X = U ∩ J`, `U_Y = U ∩ K'`, and put

    σ(U) = (−1)^{|U|}  (U ∈ a),      σ'(U) = (−1)^{|U|+|U_Y|} = −(−1)^{|U_X|}  (U ∈ b'),      τ(U) = (−1)^{|U_X|}  (U ∈ b').

(In the exterior encoding of 12 §1 — vertex `U` ↔ the wedge `g_U` in the slot order of its envelope —
`σ` and `σ'` are the matrix entries of the one operator `P = (−1)^{|·|}` read with the slot order of
`S_{J'}` at the source and of `S_J` at the target; `σ'/σ = (−1)^{|U_Y|}` is the Koszul sign of moving `g_p`
past the generators of `U_Y`.)

(a) The components of `d_{J'}` from `b'` into `a`, and of `d_J` from `c` into `b''`, are only `U → U ∖ p`, and

    F^X(U → U∖p) = (−1)^{|U_Y|} m^X_p,        F^Y(U → U∖p) = + m^Y_p,

`m^X_p`, `m^Y_p` the elementary (bare) moves of `p` through `X`, resp. `Y` (no tree corrections).

(b) The reduced diagrams `ρ^X : p X Y → X p Y` and `ρ^Y : X p Y → X Y p` (only `p` moves,
rightwards) are natural: `(1_p ⊗ a)·ρ^X = ρ^X·(a ⊗ 1_p)` for every element `a` of the algebra of the
block `X` (strands of `J` and `W_L`), and likewise for `Y`. Hence `σρ^X ⊠ 1_Y : a → b''` and
`σ' 1_X ⊠ ρ^Y : b' → c` are anti-chain maps. (A vertex twist `s` makes `1_X ⊠ ρ^Y` anti-chain iff
`s = ±(−1)^{|U_X|}`; `σ = (−1)^{|U|}` works only if `K' = ∅`.)

(c) `m^X_p · ρ^X = P_X · e`, `ρ^Y · m^Y_p = P_Y · e` (dots at the source) with
`P_X = Q_{c c(y_-)}(x_p, x_{y_-}) = t(p→y_-)x_p + t(y_-→p)x_{y_-}` if `p` is not the minimum of `P` (`y_-` = the
unique element of `J` of a colour adjacent to `c`), `P_X = u_k x_p` if `p` is the minimum (then `c = k`);
`P_Y` likewise with the unique element `y_+` of `K'` of adjacent colour, resp. `u_{k*}x_p` if `p` is the
maximum.

(d) Let `λ, μ ∈ R` (e.g. Laurent monomials) and let `G_BB : b' → b''` be a map. Then
`G = λσρ^X + μσ'ρ^Y + G_BB` is an anti-chain map `S_{J'} → S_J` iff

    d G_BB + G_BB d  =  −τ · (λ P_X − μ P_Y)          on b' → b'',                                    (7.1)

where `d G_BB` = `d_{J'}|_{b'→b'}·G_BB`, `G_BB d` = `G_BB·d_J|_{b''→b''}`, and `τ·f` (`f` a polynomial in the dots)
denotes the map `b' → b''` whose only component at `U ∈ b'` is `U → U ∖ p` (the same idempotent), equal to
`τ(U) f e`. The twisted identity `τ·1` is a (commuting) chain map `b' → b''`; the untwisted identity is
neither a chain nor an anti-chain map when `J ≠ ∅`. If `λ t(p→y_-) = μ t(p→y_+)` (with `t(p→y_-) := u_k` if `p`
is the minimum, `t(p→y_+) := u_{k*}` if `p` is the maximum; this is `λe_X = μe_Y`), the `x_p`-terms cancel:
`λP_X − μP_Y = λ t(y_-→p) x_{y_-} − μ t(y_+→p) x_{y_+}` (a term read as 0 when `p` is the minimum, resp. the
maximum). Consequently, **if** there are maps `H_-, H_+ : b' → b''` with `dH_∓ + H_∓d = τ·x_{y_∓}`
(null-homotopies of the twisted dot operators), then `G_BB = −λ t(y_-→p) H_- + μ t(y_+→p) H_+` satisfies
(7.1). Whether such `H_∓` exist is not part of the statement: in general only after multiplying `λ, μ` by
suitable monomials (the dot lemma, Complement (e)); for multiplicity-free blocks they are the telescoping
sums of reverse moves of Corollary 11.2 / 12 Theorem 2.3.

*Proof.* **The differentials on the four cubes.** By 05 Lemma 3.2, applied to the outermost slot `p` of
the left stack of `S_{J'}` and of the right stack of `S_J` (kind (γ) needs a pair `(a, p)`, i.e. a second
slot of colour `c`: none), and by Prop. 6 (the terms of the left stack are multiplied by
`(−1)^{|U ∩ right stack|}`; no cross terms), the components of `d_{J'}`, `d_J` between vertices with the same
position of `p` are the terms of the two blocks with `p` a spectator. Write a term of the `X`-block (the
tree formula of the stack `J` alone) as `κ·x` and a term of the `Y`-block (stack `K'` alone) as `κ'·y`, `κ, κ'`
their coefficients and `x, y` their diagrams. At a vertex `U` the term appears with the coefficient

| cube | `X`-term | `Y`-term |
|---|---|---|
| `a` (`S_{J'}`, `p ∉ U`, `p` at the far left) | `(−1)^{|U_Y|} κ` | `κ'` |
| `b'` (`S_{J'}`, `p ∈ U`, `p` right of `X`) | `−(−1)^{|U_Y|} κ` | `κ'` |
| `b''` (`S_J`, `p ∉ U`, `p` left of `Y`) | `(−1)^{|U_Y|} κ` | `κ'` |
| `c` (`S_J`, `p ∈ U`, `p` at the far right) | `−(−1)^{|U_Y|} κ` | `−κ'` |

and with the diagram `x` resp. `y` juxtaposed with the vertical strand of `p` at the stated place (05
Lemma 3.2 and its Convention: the klrw basis braids satisfy `β_w = ι_Lβ_{w'}` in case 1 and `ι_Rβ_{w'}` in case
(α)). Reasons: on `a` and `b''`, `p ∉ U`, case 1 of 05 Lemma 3.2 changes nothing, and the Prop. 6 sign of the
left-stack terms is `(−1)^{|U_Y|}` on both envelopes; on `b'`, case (α) for the left stack of `S_{J'}` gives
`−1`, the Prop. 6 sign is `(−1)^{|U_Y|}`; on `c`, the Prop. 6 sign is `(−1)^{|U_Y|+1}` (`p ∈ U` lies in the right
stack of `S_J`) and case (α) for the right stack of `S_J` gives `−κ'`. So **`a` and `b''` carry the same signs;
`b'` and `c` carry the same signs on the `X`-terms and opposite signs on the `Y`-terms.** Every term lowers
`|U|` by one: an `X`-term lowers `|U_X|` and keeps `U_Y`, a `Y`-term lowers `|U_Y|` and keeps `U_X` (the mover and
the pairs of a block term lie in that block). — (a) The components out of `b'` that change the position of
`p` are the terms of the left stack of `S_{J'}` with mover `p`: kind (β), `F = ∅`, sign `+1` in the stack,
times the Prop. 6 sign `(−1)^{|U_Y|}`; dually the right stack of `S_J` (no Prop. 6 sign on the right stack).

(b) *Naturality.* Dots: they slide through crossings of different colours and red–black
crossings (R2). A crossing `ψ_i` of two strands `S, S'` of the block: the braid move of `ψ_i` past the
strand `p` is a triple point of `p, S, S'` in which `p` is an outer strand (it enters from one end);
it is bad only if the two outer strands are black of one colour and the middle one adjacent or red
(README); the outer strands are `p` and one of `S, S'`, which has a colour `≠ c`. So every braid move
is exact and commutation moves are (R1); `ρ^X` commutes with every generator of the algebra of `X`,
hence with every element (the relations are local, `ι_L`, `ι_R` are homomorphisms). The diagrams of the
other block commute with `ρ^X` (resp. `ρ^Y`) by (R1) (disjoint strands at disjoint positions). *Anti-chain
property.* Let `f` have the components `f(U) = s(U)·ρ(U)` (`U → U`) for a vertex sign `s`, with `ρ = ρ^X` on
`a → b''`, resp. `ρ = ρ^Y` on `b' → c`. For a block term `U → U'` with coefficients `θ` on the source cube and
`θ'` on the target cube (table) and diagrams `z`, `z'` (the same block diagram with `p` on either side of
the block), the component `U → U'` of `d f + f d` is `θ s(U')·zρ + s(U) θ'·ρz' = (θ s(U') + θ' s(U))·zρ`, by
naturality `zρ = ρz'`; and `zρ ≠ 0` when `z` is an elementary move (a reduced diagram: no pair of strands
is crossed by both factors; (F1)), while the elementary moves (coefficient `±1`) connect the cube. For `ρ^X` (`a → b''`): `θ' = θ` for both kinds of terms, so `f` is anti-chain iff
`s(U') = −s(U)` for every term, i.e. `s = ±σ`. For `ρ^Y` (`b' → c`): `θ' = θ` for the `X`-terms and `θ' = −θ` for the
`Y`-terms, so `f` is anti-chain iff `s(U') = −s(U)` across `X`-terms and `s(U') = s(U)` across `Y`-terms, i.e.
`s = ±(−1)^{|U_X|}`, e.g. `s = σ'`. (With `s = σ` the `Y`-components are `2θσ(U')·zρ^Y`, non-zero whenever a
`Y`-term exists, i.e. whenever `K' ≠ ∅`.)

(c) The word `m^X_p ρ^X` moves only `p`, which crosses every strand `z` of the block twice and nothing else; no
three strands cross pairwise, no two strands of equal colour cross (c unique), and the strands of
the pairs `{p, z}` cross no strand of their own colour. So 05 Lemma 1.3 applies: the product is
`∏_z Q_{pz}` times the reduced diagram of the identity, `Q_{pz} = Q_{c,c(z)}(x_p,x_z)` for adjacent
colours, `u_k x_p` for `z = W_L` of colour `c`, `1` otherwise. By the minuscule identity (proof of
Prop. 2.2) with `N = 0`, `#{y < p : c(y) ∼ c} + δ_{c,k} = 1`, and all elements of `J` of adjacent
colour are below `p`: exactly one factor is `≠ 1`. Dually for `Y`.

(d) Split `d_{J'}G + Gd_J = 0` by the position of `p` at source and target. `a` is a subcomplex of `S_{J'}`
and `b''` one of `S_J`, and `G` maps `a` into `b''`; so the block `a → b''` is `d_aG_AB + G_ABd_{b''} = 0`, the block
`b' → c` is `d_{b'}G_BC + G_BCd_c = 0` (both hold by (b)), the block `a → c` vanishes identically, and the
block `b' → b''` is

    F^X·G_AB + G_BC·F^Y + d G_BB + G_BB d = 0.

At `U ∈ b'`, by (a) and (c), with `|U| − 1 = |U_X| + |U_Y|`:
`F^X(U)·G_AB(U∖p) = (−1)^{|U_Y|} m^X_p · λ(−1)^{|U|−1}ρ^X = λ τ(U) P_X e` and
`G_BC(U)·F^Y(U) = μσ'(U) ρ^Y m^Y_p = −μ τ(U) P_Y e`. So the block condition is (7.1). *The twisted identity.*
For an `X`-term `U → U'` inside `b'` (coefficient `−(−1)^{|U_Y|}κ`, and `+(−1)^{|U_Y|}κ` for the same term
`U∖p → U'∖p` inside `b''`, with the same diagram `x`) the two composites through `τ·1` are
`−(−1)^{|U_Y|}κ τ(U') x` and `τ(U)(−1)^{|U_Y|}κ x`, equal because `τ(U') = −τ(U)`; for a `Y`-term both are
`κ'τ(U)y` (`τ(U') = τ(U)`). Without `τ` the `X`-composites differ by the sign `−1`, the `Y`-composites
agree. (So `τ·(λP_X − μP_Y) = F^XG_AB + G_BCF^Y`, a composite of anti-chain maps, is a chain map, and so is
`τ·x_q` for a dot on any strand not touched by the blocks, e.g. `q = p`; hence also `t(y_-→p)τ·x_{y_-}` and,
the algebra being free over `R` (F1), `τ·x_{y_-}` — likewise `τ·x_{y_+}`: the question of null-homotopies
of them makes sense.) The rest is the computation of the `x_p`-coefficient: `λP_X − μP_Y` has
`x_p`-coefficient `λ t(p→y_-) − μ t(p→y_+)`, and with `H_∓` as stated
`d G_BB + G_BB d = −λ t(y_-→p) τ·x_{y_-} + μ t(y_+→p) τ·x_{y_+} = −τ·(λP_X − μP_Y)`. ∎

*Check [computed, post-referee].* `checks/F09_thm71.py` (direct composition, exact over `ℚ[r,t,u]`, all
vertices; logs `checks/F09_logs/thm71_*.log`) tests every claim of (a)–(d) separately — the components
of (a) with their signs; the blocks `a → b''`, `b' → c` of `df + fd` for `σρ^X`, `σ'ρ^Y`; the composites of
(c) against the explicit polynomials `P_X`, `P_Y`; `F^XG_AB = λτP_Xe`, `G_BCF^Y = −μτP_Ye`; the twisted
identity as a chain map; and, with `G_BB` the chain homotopies of Rule 11.1 with the signs of
Corollary 11.2, that (7.1) holds and `D² = 0` on the cone — at every unique-colour step of `sl_4 ω_2` (4),
`D_4 ω_1` (4), `sl_5 ω_1` (4) (the cases of `R09_signs71.py`), and of `sl_5 ω_2` (6; also with random
linear extensions of both blocks, which differ from the default chains at 4 of the 6 steps), `sl_6 ω_2`
(8), `D_4 ω_3` (4), `D_5 ω_1` (4): **34 of 34 steps** (40 runs), including the 6 steps (`sl_5 ω_2`: 2,
`sl_6 ω_2`: 4) where a block has a repeated colour — Theorem 7.1 does not need multiplicity-free blocks, and
at these steps the full map with the chain homotopies also passes, as 12 found. Controls: 09's original
sign `σρ^Y` fails at exactly the 33 steps with `K' ≠ ∅` (not at the one step with `K' = ∅`, `sl_5 ω_1`
`J = {p1,p2,p3}`), at exactly the sources with `U_Y ≠ ∅` (6, 6, 4, 4 of 8 at `sl_4 ω_2`, 28, 28, 24, 24 of 32
at `D_4 ω_1`, 7, 6, 4 of 8 at `sl_5 ω_1`, as in `R09_logs/signs71.log`); with it `G_BCF^Y ≠ −μτP_Ye` at exactly
half of the sources of `b'` at each of these 33 steps (the relative sign is `(−1)^{|U_Y|}`); the untwisted
identity fails to be a chain map at exactly the 33 steps with `J ≠ ∅`; flipping the sign of one (iii)
term at one source breaks `D² = 0` at every step.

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

**Proposition 8.2 (the intertwiner cube is a Koszul complex) [proved; R09_12: correct and complete,
2048 identities checked].** In the intertwiner cube
`C_Φ` of one stack (06 §4, any word, any red colour) let, for `j ∈ I`, `Ψ_j(I) : e_{I∖j} → e_I` be the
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
solvable at **37 of 41** steps: all 15 of `sl_{n+1} ω_1` (`n ≤ 5`: 1+2+3+4+5), all 6 of `sl_4 ω_2`, 10/12 of
`sl_5 ω_2`, 6/8 of `D_4` (log `09_logs/phi_model.log`; the earlier "34 of 38" was a miscount, R09_12 §F.2). For `ω_1` (no twins) it is exactly the linear relation `Σ(−1)^xT_xQ_x = 0` of 02 Lemma 5.1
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

### 8.3 The renormalisation at the four failing steps  **[computed, `09_phi_fix.py`, log `09_logs/phi_fix.log`]**

At the four steps where (8.2) fails the obstruction (normal form modulo `I`) is a single term, e.g.
`D_4` `S_1→S_0`: `−r_1²u_1²t_12t_21 · x_{p1}² x_{p2}`, the dot of the *other* twin pair `(p2, p5)`. With the
**discriminant of the other twin pairs**

    D = ∏_{a < b, c(a) = c(b), a, b both in J or both in K', {a,b} ∌ p} (x_a − x_b)²

the relation `D·(e_Y ζ_Y² P_X − e_X ζ_X² P_Y) ∈ I` holds at all four (and trivially at the other 37,
`I` being an ideal); with `D` unsquared it still fails. So the uniform renormalisation of the
intertwiner square is **by the squared discriminant `Δ = ζ_X²ζ_Y²·D` of all same-colour pairs inside
each stack** (the vertical maps `α Δ/ζ_X² ·Ψ^X`, `β Δ/ζ_Y²·Ψ^Y`, up to the relabelling of `ζζ'`): (8.2)
then holds at **41 of 41** steps. This is the square of the diagonal `ζ_I` of the comparison maps of
06 Def. 6.2, as expected if the transport is through `G_{J'}`, `G_J`.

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

## 10. Are the rightward edges mirror images of leftward ones?  **[computed, `09_mirror.py`]**

Symmetries available (01 §A, 10 §3): the transpose `T` (read diagrams upside down; an
anti-automorphism with the same `r, t, u`, no signs: `x_1ψ − ψx_2 = r ↦ ψx_1 − x_2ψ = r`), the mirror
`M` (`ψ_i ↦ ±ψ_{N−i}`), and `σ = M∘T`, an exact symmetry of the whole cup brane (10 §3: `S_J ↦ S_{(P∖J)*}`,
`A ↔ C`, `B_L ↔ B_R`). What they do to the four edges of a step:

* `σ` maps the square of the step `J' → J` (moving `p`) to the square of the step
  `(P∖J)* → (P∖J')*` (moving `p*`), with `F^X ↔ F^Y` and **`R^X ↔ R^Y`**: it exchanges the two
  rightward edges with each other, never a rightward with a leftward one.
* `M` alone keeps arrows and maps a left stack to the mirror layout in which the differential moves
  strands from left to right of the red strand — not a stack of the theory; `T` alone maps the cube
  `C(X)` to its transpose `C(X)^T` (same projectives, reversed arrows: strands move from left to
  right), which is a different complex (for one strand: `[P(W1) → P(1W)]` vs `[P(1W) → P(W1)]`,
  different homology).
* Test: `(F^X)^T` (resp. `(F^Y)^T`), the transpose of the true leftward edge, read as a map
  `a → b''` (resp. `b' → c`): when the block contains no strand of colour `c(p)` it is the bare
  reduced diagram, an anti-chain map, and `G_AB ≃ λ(F^X)^T`; at the two edges of `sl_4 ω_2` whose block
  contains the twin (step 1 `R^Y`, step 5 `R^X`) **`(F)^T` is not an (anti-)chain map for any vertex
  sign twist**. The tree corrections of `F` (exchange pairs `(a, p)` with a mover between) transpose
  into terms that do not commute with the true differential.

So **the rightward edges are not obtained from the tree formula by a symmetry; they need their own
formula** (Conjecture R, §8.1, is not the mirror of Conjecture H). What they look like in the
monotone normal form, `sl_4 ω_2` step 5 (`p4` through `X = {p1, p2, p3, W_L}`, twin `p1`):
`R^X = ρ^X − r_2u_2·[p1:BL>BR(p4), p4:A>A(p1), p2:A>BL]` at the sources with `p1 = B_L, p2 = A`: a
**hand-over** — `p4` stops in `p1`'s slot left of `W_L`, `p1` continues from right of `W_L` to `p4`'s
target, and a linker crosses `W_L` rightwards; the factor `r_2u_2` is the defect of the braid relation
on `(k, W, k)` (bad-2), which never occurs inside a stack (NOTES §3) but does occur here because the
moving strand `p` crosses the red strand of its own colour while its twin is on the far side.

## 11. A generator for the steps whose moving colour occurs once  **[computed, `09_generator.py`]**

**Rule 11.1 (the adjacent gluing map, `c(p)` occurring once).** Notation of Theorem 7.1;
`t(a → b) := t_{c(a),c(b)}`, `t(y → W_L) := u_k`, `t(y → W_R) := u_{k*}`.

* *X-chain:* `y_0` = the element of `J` of a colour adjacent to `c`, `y_{i+1}` = the element of `J`
  below `y_i` of a colour adjacent to `c(y_i)` (unique in all cases tested; the generator refuses
  otherwise), ending at the minimum `y_s` of `P`; put `y_{s+1} := W_L`. *Y-chain* dually (upwards in
  `K'`, ending at the maximum, `y'_{s'+1} := W_R`). (For `p` the minimum, the X-chain is empty, and
  likewise for the maximum.)
* *Pieces:* `ρ^X` (`p: A → B_R`), `ρ^Y` (`p: B_L → C`), and for every chain element `y` the
  reverse move `H_y` (`p: B_L → B_R` and `y` one region to the right: `A → B_L` in `X`, `B_R → C` in
  `Y`), all bare reduced diagrams of the identity bijection, dot-free.
* *Coefficients:*

      G = λ ρ^X + μ ρ^Y + Σ_i c_i H_{y_i} + Σ_i c'_i H_{y'_i},
      c_0 = λ t(y_0 → p)/t(y_0 → y_1),   c_i = c_{i−1} t(y_i → y_{i−1})/t(y_i → y_{i+1})   (up to sign),
      c'_i the same with μ and the Y-chain,   λ e_X = μ e_Y  (Prop. 2.2),

  `λ, μ` the smallest monomials with `λe_X = μe_Y` making every `c_i, c'_i` polynomial.
* *Signs (first version, used by `09_generator.py` on the klrw dumps):* each piece carries the vertex
  sign twist that makes it an anti-chain map (`ρ`), resp. makes `dH + Hd` diagonal (`H`) — klrw's Koszul
  convention —, and a global sign per piece; the global signs are fixed by trying (`D² = 0`). This
  recipe is not a definite statement and it fails at the two `sl_5 ω_2` steps with a twin pair in a
  block (below). *Superseded* (after R09_12 §C.2) by the closed signs of 12 Rule 2.1, written as vertex
  twists in Corollary 11.2.

The telescoping coefficients are those of the dot lemma: `[d, H_{y_i}] = Q(y_i, y_{i+1})` (the
bigon of `y_i` with the next chain element, or `u x_{y_s}`), so `Σ c_i [d,H_{y_i}] = λ t(y_0→p) x_{y_0}`
cancels the X-remainder of the square, and likewise for `Y`. For `ω_1` this is exactly the
polynomial model of 02 Cor. 6.5 (e.g. `sl_4 ω_1` `S_1→S_0`: `λ = π_1 = t_12t_23u_3`, `μ = π_2 = u_1t_23u_3`).

**Corollary 11.2 [proved; restated after R09_12 §C.2 with the signs of 12 Rule 2.1 — the restatement
and the translation below are post-referee; the proof is 12 Theorem 2.3, refereed by R09_12].** Let
`c(p)` occur once in `P`, let the colours of `J` be pairwise distinct, and so those of `K'`. Use the
tree-formula envelopes and the vertex signs `σ`, `σ'` of Theorem 7.1, and let `λ, μ, c_i, c'_i` be those
of Rule 11.1 (the least monomials, as in 12 Rule 2.1). Define `G` at a source `U` of `S_{J'}` by

    U ∈ a :   G(U) = λ σ(U) ρ^X ,
    U ∈ b':   G(U) = μ σ'(U) ρ^Y + Σ_{i : y_i ∉ U} (−1)^i c_i ε_i(U) h_{y_i} − Σ_{i : y'_i ∉ U} (−1)^i c'_i ε'_i(U) h_{y'_i},

where `h_y : U → (U ∖ p) ∪ y` is the bare reverse move of `y` (`p: B_L → B_R`, `y` one region to the right:
`A → B_L` in `X`, `B_R → C` in `Y`; identity bijection, dot-free) and

    ε_i(U)  = (−1)^{|U|} · (−1)^{#{z ∈ U_X : z outer to y_i in the left stack}},
    ε'_i(U) = (−1)^{|U|} · (−1)^{#{z ∈ U_Y : z inner to y'_i in the right stack}}.

Then `d_{J'}G + Gd_J = 0`: `G` is a gluing component, `D² = 0` on `Cone(S_{J'} → S_J)`. In the notation of
Theorem 7.1, `G_AB = λσρ^X`, `G_BC = μσ'ρ^Y`, and `G_BB` = the `h`-terms satisfies (7.1).

*Proof.* The twists `σ, σ', ε_i, ε'_i` are exactly 12's `ext_sign` of the four kinds of terms
(`(−1)^{|U|}` times the sign of replacing `g_p` in place by `g_y` in the wedge `g_U` and sorting into the slot
order of `S_J`: `y ∈ J` passes the elements of `U_X` outer to it, `y ∈ K'` those of `U_Y` inner to it;
checked against `12_lib.ext_sign` at all 24 168 (vertex, term) pairs of all adjacent steps of `sl_4 ω_2`,
`D_4 ω_1`, `sl_5 ω_2`, `sl_6 ω_2`, `D_5 ω_1`, `checks/F09_extsign.py`, log `checks/F09_logs/extsign.log`), so
`G` is the map of 12 Rule 2.1, and 12 Theorem 2.3 gives `D² = 0` (its proof, with the step-(a) citation
repaired to 09 Prop. 8.2, R09_12 §C.3, was rechecked line by line by the referee). In the language of
Theorem 7.1: the blocks `a → b''` and `b' → c` are Theorem 7.1(b); the block `b' → b''` is (7.1), whose right
side is `−τ·(λ t(y_0→p)x_{y_0} − μ t(y'_0→p)x_{y'_0})` because `λe_X = μe_Y` cancels the `x_p`-terms; and the
commutators of the `h`-terms telescope — the cubes `X`, `Y` have pairwise distinct colours, so their
differential is `δ₀`, they coincide with their intertwiner cubes and Prop. 8.2 gives `m_yh_y = h_ym_y = P_y e`
with `P_y = Q(y_i, y_{i+1})` (resp. `u_kx_{y_s}`; one factor by the minuscule identity for `y`), the moves of
other slots commuting with `h_y` (Prop. 8.2 for slots of the same block, (R1) for the other block);
`Σ_i c_iP_{y_i} = λt(y_0→p)x_{y_0}` is the recursion for the `c_i`. The bookkeeping of the signs in this
translation is 12 Theorem 2.3, steps (a)–(d). ∎

*(The first version of this proof invoked the first version of Theorem 7.1(d), whose sign was wrong, and
"the signs being those of the Koszul complex" without computing them; the mathematical content —
chains well defined, `P_{y_i} = Q(y_i, y_{i+1})`, telescoping, `x_p`-cancellation — was confirmed by
R09_12.)* *Computed (post-referee, `checks/F09_thm71.py`):* this `G` passes `D² = 0` at all 34 unique-colour
steps listed after Theorem 7.1, the 28 steps of the corollary among them and also the 6 steps where a
block has a repeated colour; flipping the sign of one (iii) term at one source is detected at every step.

**Coverage (corrected after R09_12 §C.10).** The corollary covers `ω_1` (all steps; it reproves the
`d = 1` part of 02 Theorem A in a uniform way), `sl_4 ω_2` steps 2–4 (4 adjacent pairs), `D_4 ω_1` steps 3–5
(4 adjacent pairs), and **four** of the six unique-colour steps of `sl_5 ω_2`: `S_3 → S_2` (`J = {p1,p3}`, `p5`),
`S_5 → S_2` (`J = {p1,p3}`, `p2`), `S_6 → S_3` (`J = {p1,p3,p5}`, `p2`), `S_6 → S_5` (`J = {p1,p2,p3}`, `p5`) — the
first version listed only `S_3 → S_2` (enumeration `R09_logs/thm23_coverage.log`; these are the four steps
where `09_generator.py` passes, §11 Test). Further cases with such steps (same enumeration): `D_4 ω_3`,
`D_5 ω_1`, `sl_6 ω_2`, `sl_7 ω_2`, `D_6 ω_1`, `D_7 ω_1`, `sl_8 ω_2` 4 each, `sl_8 ω_1` 7; none in `sl_6 ω_3`, `sl_7 ω_3`,
`sl_8 ω_3`, `D_5 ω_5`, `D_6 ω_6`, `E_6 ω_1`, `E_6 ω_6`, `E_7 ω_7`. The two remaining unique-colour steps of `sl_5 ω_2`
(`S_4→S_1`: `p2` with the pair `(p3, p6)` in `K'`; `S_8→S_7`: `p5` with `(p1, p4)` in `J`) are outside the
corollary; there Theorem 7.1 holds and the map above passes `D² = 0` by computation (12 §2.5; `F09_thm71.py`).

**Test (no ansatz, direct composition; log `09_logs/generator*.log`).** For every adjacent step of
every dump whose moving colour occurs once: the generated `G` satisfies `D² = 0` on
`Cone(S_{J'} → S_J)`, and the dump's gluing component is homotopic to `α·G` — with **`α = ±1`, i.e. the
generator reproduces the polynomial normalisation of `GLUING.md` §3 exactly** (not only the class).
Results: `sl_2 … sl_6 ω_1` all steps (1+2+3+4+5 = 15, `α = 1`), `sl_4 ω_2` steps 2–4 (4 adjacent pairs,
`α = ±1`), `D_4 ω_1` steps 3–5 (4 adjacent pairs, `α = ±1`), `sl_5 ω_2`: `S_3→S_2` (`α = 1`), `S_5→S_2`
and `S_6→S_3` (`α = ∓r_3t_34`: the generator's map is *smaller* than the dump's by the monomial
`r_3t_34` — the per-envelope rescaling of `nonneg_rescaling` is not the minimal normalisation of every
single step). Failures, both outside Corollary 11.2: `sl_5 ω_2` `S_4→S_1` (`p2`; `K'` contains the twin
pair `(p3, p6)`, and the reverse moves `H_{p4}`, `H_{p6}` of the Y-chain no longer have a diagonal
commutator with `d_Y` — the exchange-pair tree terms of `d_Y` do not commute with them) and
`S_8→S_7` (`p5`; `J` contains `(p1, p4)`; the same for `H_{p3}`, `H_{p1}`). There the dot homotopy needs
exchange corrections (the analogue, for reverse moves, of the tree terms) — not determined. *(Superseded,
noted after R09_12: 12 §2.5 shows that both failures are a sign problem of the trial recipe; with the closed
signs of Corollary 11.2 the same terms pass `D² = 0` at both steps (12 §2.5; `checks/F09_thm71.py`), the
off-diagonal parts of the individual commutators `[d, H_y]` cancelling along the chain, 12 §2.)*
(The first run used a sign-twist search limited to linear functions of the states; it is replaced
by propagation of vertex signs along the cube edges, `propagate` in `09_generator.py`, which handles
klrw's quadratic Koszul signs; with it `sl_5 ω_2` `S_6→S_5` passes as well (`α = 1`), log
`generator_A4_w2.log`: **4 of the 6 unique-colour steps of `sl_5 ω_2` pass, the 2 failures being exactly
the steps outside Corollary 11.2**.)

**New cases without dumps** (`checks/09_newcase.py TYPE RANK NODE M`): the envelopes `S_{J'}`, `S_J`
for `J'` = the first `M` letters of the minuscule word, `J` = the first `M−1`, are built from the tree
formula alone (two punctures, global numbering, klrw basis braids; `d² = 0` re-checked), Rule 11.1 is
applied, and `D² = 0` is checked on the cone — no solver at all, no dump. Results: `sl_4 ω_1` (`M = 2`)
and `sl_4 ω_2` (`M = 3`): `D² = 0`, with the same `λ, μ` as the dumps (`u_1t_23u_3, u_1t_21u_3`; `u_2, u_2`);
`D_5 ω_1` (`M = 4, 5`; moving colours 4, 5, blocks multiplicity-free, Corollary 11.2; 256 vertices
per envelope, 640 terms in `G`): **`D² = 0` at both**, `λ = μ = u_1t_21t_32`, chains `p3 > p2 > p1` and
`p6 < p7 < p8` (log `09_logs/newcase_D5_w1.log`, 30 s each).

For `sl_6 ω_2` (word `21324354`) and the `D_5` spinor (word `5321432534`) every *prefix* step (the steps
`09_newcase.py` builds) whose moving colour occurs once has a block with a twin pair (other steps of
`sl_6 ω_2` are under Corollary 11.2, see Coverage above) (e.g. `sl_6`: `p2` with `K' ⊃ {p3,p6}, {p4,p7}…`), so
Corollary 11.2 does not apply; the run on `sl_6 ω_2`, `M = 2` was stopped (the fallback sign search is
exponential there) — no conclusion.

Not covered by Rule 11.1: steps whose moving colour repeats (the edges then have hand-over / exchange
corrections, §§8.1, 10, and `G_BB` contains exchange terms; the systematic data in a fixed normal
form are in `10_gluing_normal_form.md` §§5–7, whose normal form N (strand-monotone + inner linker) I
adopt — it is unique at all steps of `sl_4 ω_2`, `D_4`, and at 8 of 9 steps of `sl_5 ω_2` (step 9 needs
the outer-linker convention, 10 Failed candidate 7.4)); and chains with two adjacent elements below a
chain element (none in the data).

## 12. Round 3: towards repeated colours in the blocks  **[computed, partial]**

### 12.1 Corrected dot homotopies (`checks/09_dotfix.py`, logs `09_logs/dotfix_A4_w2_*.log`)

At the two `sl_5 ω_2` steps outside Corollary 11.2 the bare reverse move `H_y` of a chain element
fails. Candidate: **`H̃_y` = the transpose of the part of the block differential whose mover is `y`**
(the elementary move of `y` *and* all tree terms with mover `y`, i.e. exchange pairs hanging on `y`),
read on the `b`-cube, with the vertex signs propagated from the leading term. Result:

| step | chain element `y` | situation | `[d, H̃_y]` |
|---|---|---|---|
| `S_4→S_1` (`p2`) | `p1` (X, no pair) | bare move | diagonal ✓ (`−u_2 x_{2,1}` …) |
| | `p4` (Y; pair `(p3,p6)` linked to `p4`) | hanging pair | residual off-diagonal `r_3t_32·[p4: B_R→C, (p3,p6) exchanged by the mover p6]` (28 components) |
| | `p6` (Y; `p6` is itself the twin of `p3`) | twin in the chain | leading signs inconsistent (no vertex sign system) |
| `S_8→S_7` (`p5`) | `p6` (Y, no pair) | bare move | diagonal ✓ (`u_3 x_{3,2}`) |
| | `p3` (X; pair `(p1,p4)` linked to `p3`) | hanging pair | residual `−r_2t_23·[pure exchange p1 ↔ p4]` (28 components) |
| | `p1` (X; twin of `p4`) | twin in the chain | leading signs inconsistent |

So the exchange pairs hanging on a chain element are needed (the transposed tree terms remove
most of the failure) but are not sufficient: a residual **pure exchange** of the pair remains, and it
has to be absorbed by the homotopy of the *next* chain element — which, in both examples, is a member
of the pair itself (`p3 → p1` with `p1` paired to `p4`; `p4 → p6` with `p6` paired to `p3`). The correct
object for a chain element that has a twin inside the block is therefore not a single reverse move but
a reverse move *with its chain of same-coloured slots*, i.e. presumably the transpose of the one-step map
of Conjecture H (06 §7.2: chains `a_1 < … < a_s` of the colour of the moving slot, hanging forests).
**Conjecture D (corrected dot homotopy, not tested beyond the two failures above):** for a chain element
`y` of the telescoping, `H_y` is the transpose of the Conjecture-H cone map of the slot `y` in its stack
(chains of `y`'s colour below `y`, forests hanging on the chain), renormalised as in §8.1. The two steps
above, with 2 + 2 failing chain elements, are the smallest counterexamples to the bare rule.

### 12.2 The repeated moving colour

Not extended beyond §§8.1, 10: the edges are renormalised intertwiners `R = ζ'^{-1}(Ψ − (dk − kd))`,
the sparsest `k` is "exchange of `p` with its twin + one linker between them moving one region right"
(3 steps), and in the monotone gauge `R^X` has the hand-over term with `r_k u_k`. This matches the
data of 10 (§6 there: the crossed inner-linker term `X(p2)` with factor `r_2u_2`, "the pair `(p, b)`
linked through the red strand `W'`"): **the red strand of the colour of `p` plays the role of a strand of
an adjacent colour in a link, the braid defect `r_k u_k` of `(k, W, k)` replacing `r_c t_{cc'}` of
`(c, c', c)`.** A tree-type formula "p moves across the block, exchange pairs hang on it, links
through strands of adjacent colour *or* through the red strand of `p`'s colour" is the natural
conjecture; it was **not** formulated precisely or tested here (fewer than 5 independent instances
examined by me; 10's Rules 8.1–8.5 are the data to test it against).

### 12.3 Signs without trial (for the steps of Corollary 11.2)  **[derivation sketch; NOT checked by computation, not implemented]**

*(Superseded, noted after R09_12: the closed sign rule was implemented and proved in 12 — Rule 2.1,
Theorem 2.3, in the exterior encoding with the slot orders of the two envelopes — and is written as
explicit vertex twists in Corollary 11.2 above. The sketch below, in another encoding, was not compared
with it.)*

Encode a vertex, as in `GLUING.md` §2, by the monomial `m(v) = ∏_{q ∈ A∪B_L} a_q ∧ ∏_{q ∈ B_L∪C} g_q` in the
exterior algebra on `a_{p1} < … < a_{pN} < g_{pN} < … < g_{p1}` (`p1, …, pN` a linear extension), states
`B_R ↔ 1`, `A ↔ a_q`, `C ↔ g_q`, `B_L ↔ a_q g_q`. When every stack involved is multiplicity-free (or more
generally when no two strands of equal colour cross in any of the maps involved — Corollary 11.2), the
envelope differential is `Σ_q ι(g_q)` (one sign system on the cube; any two differ by a vertex gauge,
02 §7.1), and Rule 11.1 with

    G = λ ι(a_p) + μ ι(a_p) + Σ_i (−1)^i c_i ε(g_{y_i}) ι(g_p) ι(a_p) − Σ_i (−1)^i c'_i ε(g_{y'_i}) ι(g_p) ι(a_p)

(operators applied right to left, `i` the position in the chain) is exactly the `d = 1` part of the
`GLUING.md` §2 rule restricted to the chains (there `(−1)^{(l+1−c)+d}` resp. `(−1)^{c−k}`), and `D² = 0`
follows from the same Clifford computation as 02 Theorem 5.2, case `D = 1`, with the colour interval
replaced by the two chains: the scalar reduction (02 Prop. 3.2) applies because no two strands of
equal colour cross in any composite (no bad triples, only bigons), the internal moves of the elements
not on a chain anticommute with everything, and the chain relation `Σ_i c_i P_{y_i} = λt(y_0→p)x_{y_0}` is
the analogue of `Σ(−1)^xT_xQ_x = 0`. This removes the sign trial for these steps in the tree-formula
model; for the klrw dumps a vertex gauge between the two encodings is still needed (found by
propagation). Writing the generator in this encoding was not done.

## Status

**Proved (human-checkable, in this file).** *Referee status:* all items below passed the referee pass
`R09_12_referee.md` (one pass by a separate agent inside the project) **except** the parts marked
post-referee, which were rewritten after it and have not been refereed.
* Prop. 2.2: the monomial part of the coefficient rule (`λ_0e_X = μ_0e_Y` for the monomial parts, i.e.
  `λe_X = κ μe_Y`, `κ ∈ ℚ^×`) for every minuscule representation and every adjacent step, from homogeneity
  (under the hypothesis (V) on the vertex degrees), the independence of the parameter degrees and the
  minuscule identity. R09_12: correct with two gaps; the gaps are closed by Lemmas 2.3 (leaf peeling) and
  2.4 (vertex independence) — **post-referee**.
* Theorem 7.1 (a)–(d): for a colour occurring once, the four edges are the bare elementary /
  reverse moves, natural; their composites are a single linear bigon; the gluing condition reduces
  to a homotopy for a twisted dot remainder. R09_12: (a), (b) first half, (c) correct; **(b) second half
  and (d) were false as first stated (sign on the `ρ^Y` piece)**; restated with `σ' = −(−1)^{|U_X|}` and the
  twist `τ = (−1)^{|U_X|}` in (7.1), proofs rewritten — **post-referee**; checked by `F09_thm71.py` (34 of 34
  steps, controls detected).
* Prop. 8.2: the intertwiner cube of any stack is a Koszul complex (reverse moves are exact
  homotopies of the labelled bigon polynomials). R09_12: correct and complete.
* **Corollary 11.2: Rule 11.1 with the closed signs (explicit vertex twists = 12's `ext_sign`) gives a gluing
  component whenever `c(p)` occurs once and each of the two blocks has pairwise distinct colours**
  (all of `ω_1`, `sl_4 ω_2` steps 2–4, `D_4` steps 3–5, `sl_5 ω_2` `S_3→S_2`, `S_5→S_2`, `S_6→S_3`, `S_6→S_5`);
  `κ = 1` there (the `x_p`-terms cancel exactly). R09_12: as first stated its sign content was undefined
  and its proof used the false 7.1(d); restated, proof = 12 Theorem 2.3 (refereed) — the restatement and
  translation are **post-referee**.
* Elementary: the block decomposition of §1 (Observations 1.1, 1.2; with the cube sign
  `F^X = (−1)^{|U_Y|}m^X_p`, Theorem 7.1(a)) and the Massey equation (6.1). R09_12: correct.

**Verified by computation only (exact, polynomial algebra over ℚ; cases listed in each section):**
* the square structure (Prop. 1.3: `sl_4 ω_2`, `D_4`), each edge unique up to homotopy and scalar;
* the coefficient rule with `κ = ±1` (Theorem 2.1: 47/47 steps of the dumps, and 6/6 of the `l¹` dump);
* edges = renormalised intertwiners (Obs. 4.1: 56/56 edges);
* renormalised bigon `E_X ≃ λe_X x_p ≃ −E_Y` (Obs. 5.1: 14/14 steps);
* no freedom in higher components (Obs. 6.1: `H = 0` at 33 non-adjacent pairs); root support (Obs. 6.2,
  with 4 gauge-dependent exceptions in the raw `sl_5` dump);
* intertwiner square closes (Obs. 8.4: 37/41 steps with `ζζ'`; **41/41 with the discriminant `D` of the
  other twin pairs**, §8.3); the shape of `k` (§8.1, three steps);
* the rightward edges are not transposes/mirror images of leftward ones (§10, the two twin edges of
  `sl_4 ω_2`);
* **generator** (§11): `D² = 0` and equal to the dump's map up to a monomial on 27 adjacent steps
  with dumps (15 `ω_1`, 4 `sl_4 ω_2`, 4 `D_4`, 4 `sl_5 ω_2`; `α = ±1` except two `sl_5` steps where the
  generator is smaller by `r_3t_34`), and `D² = 0` on 2 new steps without dump (`D_5 ω_1`) and on the
  two `sl_4` controls; with the trial signs it fails on the 2 `sl_5` steps outside Corollary 11.2 (a block
  with a twin pair) — a sign problem only (12 §2.5); with the closed signs they pass;
* *(post-referee)* the corrected Theorem 7.1(a)–(d) and the map of Corollary 11.2 by direct composition
  (`F09_thm71.py`): 34 of 34 unique-colour steps of `sl_4 ω_2`, `sl_5 ω_1`, `sl_5 ω_2` (also with random
  chains), `sl_6 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, incl. 6 steps with a repeated colour in a block; the
  explicit twists equal 12's `ext_sign` at 24 168 (vertex, term) pairs (`F09_extsign.py`).

**Conjectured:** Conjecture R (§8.1) in general; `κ = ±1` in general; Obs. 6.1 and the reflection
support (in a suitable gauge) in general; the dot lemma for all minuscule stacks; the transport from
the discriminant-renormalised intertwiner model to the true brane.

**Failed / corrected:**
* (bug) the first versions of `09_square/09_product_form/09_division` used `dh + hd` as null-
  homotopic anti-chain maps; corrected to `dh − hd` (the numbers of §3 were unaffected, the
  division results of §4 depend on it).
* the bare intertwiner square (no `ζζ'`) never closes when `N_X ≠ N_Y`; the `ζζ'`-renormalised one
  fails at the four steps with a second twin pair in a block (§8.2) — repaired by `D` (§8.3).
* "the rightward edge is the mirror / transpose of the leftward one": false as soon as the block
  contains the twin of `p` (§10); so the edges are not given by the tree formula through a symmetry.
* "unique when the colour of `p` occurs once" is false in `sl_5 ω_2` (step 4): uniqueness of the
  representative depends on the other repeated colours (§7 (f)); the *class* and the edges are
  unique up to homotopy in all cases.
* normal forms: dot-free and exchange-free representatives do not exist (§3, agreeing with 10).
* generator: a vertex-sign search restricted to linear functions of the states misses klrw's
  quadratic Koszul signs (replaced by sign propagation along the cube).
* **(R09_12)** Theorem 7.1(b) second half and (d) as first stated: the vertex sign `σ = (−1)^{|U|}` on the
  `ρ^Y` piece; `σρ^Y` is not an anti-chain map `b' → c` when `K' ≠ ∅` (e.g. `sl_4 ω_2`, step `J = {p1}`,
  `p = p2`: the block `b' → c` of `df + fd` is non-zero at 6 of 8 sources), and Corollary 11.2's proof relied on it. Corrected (§7, §11).
* **(R09_12)** miscounts: Theorem 2.1 "48" (47), Obs. 8.4 "34 of 38" (37 of 41), §8.3 "38 of 38" (41 of 41);
  the coverage of Corollary 11.2 in `sl_5 ω_2` (four steps, not one). Corrected.

**Round 3 (brief of the project lead), done / not done:** corrected dot homotopies — partial
(§12.1: the transposed tree terms of the mover are necessary, a residual pure exchange remains when the
next chain element is a twin; Conjecture D); the repeated moving colour — no new rule (§12.2: the
`r_ku_k` ↔ `r_ct_{cc'}` analogy is supported by 10's data, not formalised); generator not extended to
these steps; higher components in N — not done; signs — an exterior-algebra rule sketched for the
steps of Corollary 11.2 (§12.3), neither checked by computation nor implemented (to be treated as a
conjecture until checked).

**Not done (from the second brief):** a generator for steps with a repeated moving colour (it needs
a formula for the hand-over corrections of `R` and for the exchange terms of `G_BB`; the systematic
data are being collected in the normal form N of `10_gluing_normal_form.md`, which I adopt; 12 §§3–6
later gave one); tests on new cases without dumps: *done* for `D_5 ω_1` (§11, `09_newcase.py` builds the
envelopes from the tree formula without dumps; `D² = 0` at both prefix steps `M = 4, 5`), *not concluded*
for `sl_6 ω_2` (run stopped) and not run for the `D_5` spinor — both were later done by 12 (§§2.5, 4)
(this item was stale in the first version: R09_12 §F.3); the higher components in the generator's gauge;
a general proof of the dot lemma and of `κ = ±1`.

**Open:** a closed formula for `k` (Conjecture R) and hence for `R^X` with multiplicity ≥ 2; the
general dot lemma (with exchange corrections when a block has a twin pair); the transport from the
intertwiner model; a proof of Obs. 6.1 (degree argument?) and of the reflection support; the
module-theoretic meaning of the two-occurrence structure (§9).
