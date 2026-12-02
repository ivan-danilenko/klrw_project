# Algebra parameters and conventions

This file collects, in one place, the conventions for the deformed KLRW algebra used throughout
`experiments/cup_brane/`: the parameters `r`, `t`, `u`, the relations with their exact signs, the
grading, the polynomial representation, the conventions of the `klrw` code, and the dictionary to the
literature. It states nothing new. The reference for every formula is Definition A.1 of
[`proofs/01_foundations.md`](proofs/01_foundations.md) (refereed, and checked against the code by
computation); where another file of this folder disagrees with this one, `01_foundations.md` decides.

## 1. Data and parameters

* `Γ`: a simply-laced Dynkin diagram; its nodes are the **colours** of the black strands; `c ∼ c'`
  means adjacent.
* Red strands `W_1, …, W_N`, each with a colour `k_j ∈ Γ`. Red strands never cross each other and carry
  no dots. For the cup there are two: `W_L` of colour `k` (the minuscule weight `ω_k`) and `W_R` of
  colour `k* = −w_0 k`.
* Base ring: `R = ℤ[r_c, t_{cc'}, u_c]`, a polynomial ring with

| parameter | one for each | role |
|---|---|---|
| `r_c` | colour `c` | the "ħ" of colour `c`: a dot passing a crossing of two strands of colour `c` |
| `t_{cc'}` | **ordered** pair of adjacent colours | the two coefficients of the bigon of colours `c`, `c'` |
| `u_c` | colour `c` | the bigon of a black strand of colour `c` with a red strand of colour `c` |

All parameters are central. Each write-up states the ring it works over. Two occur: the polynomial
ring `R` itself (the definition, the basis theorem, the gluing data after rescaling the envelopes), and a
field in which all parameters are non-zero ("generic parameters"; the work on the minimal resolution,
where idempotents divide by monomials in `r` and `t`).

### Are `t_{cc'}` and `t_{c'c}` related? (remark added 2026-12-02; not refereed)

No. They are two independent variables of `R`, and no relation between them is needed: the condition
for a basis theorem in Rouquier's setting, `Q_{cc'}(u, v) = Q_{c'c}(v, u)`, holds for any values, because
each coefficient is attached to the dot of its own colour (§3). The usual choice in the literature is
`t_{c'c} = −t_{cc'}`, so that the bigon is a difference of dots.

When the parameters are invertible, the choice is a normalisation. Rescale the generators of §2 by
non-zero scalars: `x ↦ λ_c x` for a dot on colour `c`, `ψ ↦ μ_c ψ` for a crossing of two strands of
colour `c`, and the crossings of adjacent colours `c`, `c'` (resp. of colour `c` with a red strand of
colour `c`) so that the product of the two crossings of a bigon is multiplied by `A_{cc'} = A_{c'c}`
(resp. `B_c`). The relations of §3 keep their form, with new parameters

    r_c ↦ λ_c μ_c r_c,     t_{cc'} ↦ A_{cc'} t_{cc'} / λ_c,     u_c ↦ B_c u_c / λ_c

(the defects `r_c t_{cc'}` and `r_c u_c` of the braid relation then change by `μ_c A_{cc'}` and `μ_c B_c`,
as they must). In particular the ratio `t_{cc'}/t_{c'c}` is multiplied by `λ_{c'}/λ_c`. Since the Dynkin
diagram is a tree, the `λ_c` can be chosen from a root outwards to give every ratio any prescribed
non-zero value; then `A`, `μ`, `B` set one `t` of each edge, every `r_c` and every `u_c` to `1`. So over
a ring in which the parameters are invertible, the algebras for all values of the parameters are
isomorphic, and `t_{c'c} = −t_{cc'}` and `t_{c'c} = t_{cc'}` give the same algebra. This agrees with the
remark of Aganagic–LePage–Rapčák quoted in §7. On a diagram with a cycle the product of the ratios
around the cycle would be an invariant.

Over the polynomial ring `R` the rescaling is not available and the parameters are independent: for
instance one of `t_{cc'}`, `t_{c'c}` can be sent to zero and not the other. The isomorphism above also
changes the normalisation of every generator, so formulas with explicit coefficients (differentials,
gluing maps) have to be transported by it, not read off with the parameters replaced by `1`.

## 2. Generators, products, diagrams

* A **state** `s` is a sequence of colours and red strands, read left to right.
* Generators: the idempotent `e(s)`; the dot `x_{p,s}` on the black strand at position `p`; the crossing
  `ψ_{i,s} : s → s_i s` of the strands at positions `i`, `i+1` (not defined for two red strands).
* **Order of products: `a·b` means first `a`, then `b`.** A product of elements whose target and source
  states differ is zero. In pictures drawn top to bottom, the first factor is on top.
* The algebra acts on its polynomial representation from the **right** (§5).

## 3. Relations

Positions refer to the state at the place where the generator is written.

| relation | formula |
|---|---|
| far commutation | `ψ_i ψ_j = ψ_j ψ_i` for `|i − j| ≥ 2`; dots commute with each other and with crossings of other strands |
| dot through a crossing, different colours (or black with red) | the dot slides: `x_i ψ_i = ψ_i x_{i+1}`, `x_{i+1} ψ_i = ψ_i x_i` |
| dot through a crossing, both strands of colour `c` | `x_i ψ_i − ψ_i x_{i+1} = r_c e(s)` and `ψ_i x_i − x_{i+1} ψ_i = r_c e(s)` |
| double crossing (bigon) | `ψ_i ψ_i = Q_{s_i s_{i+1}}(x_i, x_{i+1})`, see the next table |
| triple point | `ψ_i ψ_{i+1} ψ_i − ψ_{i+1} ψ_i ψ_{i+1} = C(s_i, s_{i+1}, s_{i+2}) e(s)`, see below |

The bigon polynomial `Q`:

| the two strands `(s_i, s_{i+1})` | `Q(x_i, x_{i+1})` |
|---|---|
| same colour `(c, c)` | `0` |
| adjacent colours `(c, c')` | `t_{cc'} x_i + t_{c'c} x_{i+1}` |
| different, non-adjacent colours | `1` |
| black of colour `k` with red of colour `k` | `u_k ·` (the dot of the black strand) |
| black of colour `c` with red of colour `k ≠ c` | `1` |

The defect of the braid relation:

| triple `(s_i, s_{i+1}, s_{i+2})` | `C` |
|---|---|
| `(c, c', c)` with `c' ∼ c` | `r_c t_{cc'}` |
| `(k, W, k)` with `W` red of colour `k` | `r_k u_k` |
| every other triple, including `(c, c, c)`, `(c, c, c')`, `(c, W_k, c)` with `c ≠ k` | `0` (the braid relation is exact) |

Consequences used all the time:

* For two strands of colour `c`: `x_{i+1} ψ_i = ψ_i x_i − r_c` and `ψ_i x_{i+1} = x_i ψ_i − r_c`.
* The **intertwiner** of two strands of colour `c` is `φ_i = (x_i − x_{i+1}) ψ_i − r_c`; it satisfies
  `φ_i φ_i = r_c²` and lets dots slide (`01_foundations.md` §D).
* Setting every `r`, `t`, `u` to zero gives the "geometric part" in the terminology of the code.

`HANDOVER.md` §3.1 lists the two defects with a minus sign. The signs above are those of
`01_foundations.md`, which were checked by computation against the code and by a referee; use these.

## 4. Grading

The grading group is free on `q`, one generator `σ_c` and one `δ_c` for each colour, and one `ε` for
each edge of the framed diagram (including the edge joining colour `k` to a red strand of colour `k`).

| element | degree |
|---|---|
| crossing of two strands of colour `c` | `−2q + σ_c` |
| crossing of adjacent colours `c`, `c'`; of colour `k` with red `k` | `q + ε_{cc'}`; `q + ε_{kW}` |
| any other crossing | `0` |
| dot on colour `c` | `2q + δ_c` |
| `r_c` | `σ_c + δ_c` |
| `t_{cc'}` | `2ε_{cc'} − δ_c` |
| `u_c` | `2ε_{cW} − δ_c` |

Every relation is homogeneous. The degrees of the parameters are linearly independent, so in a
homogeneous map the parameter monomial of each term is fixed by its component, its braid and its dots
(`proofs/10_gluing_normal_form.md`, Prop. 5.3). In the code the three kinds of extra generators are
called `vertex_scaling`, `edge_scaling`, `dot_scaling`; the proofs assume all three are switched on.

## 5. The polynomial representation

`V = ⊕_s R[y_p : p black in s]`, with a **right** action. Order the colours by a total order with the
red strands last. For `f` in the summand of `s`:

* `f · x_p = y_p f`;
* `f · ψ_i = r_c ∂_i f`, with `∂_i f = (f − s_i f)/(y_i − y_{i+1})`, if both strands have colour `c`;
* `f · ψ_i = s_i f` if `s_i < s_{i+1}`;
* `f · ψ_i = Q(y_i, y_{i+1}) · s_i f` if `s_i > s_{i+1}`, with `Q` the bigon polynomial of the target
  state.

It is faithful (`01_foundations.md`, Theorem A.5).

## 6. Conventions of the `klrw` code

* Parameter names: `r_<i>`, `t_<i>_<j>`, `u_<i>`. Dot names: `x_<i>_<n>` is the dot on the `n`-th
  strand of colour `i`, counted from the left **in the left (source) state** of the element.
* An element is a sum of (coefficient) × (basis braid); the coefficient is a polynomial in the parameters
  and in the dots of the left state, written before the crossings.
* `a * b` glues the right end of `a` to the left end of `b`, the same order as in §2.
* A braid stores its right state and a reduced word; the first letter of the word is next to the left
  state.
* Differentials of complexes are stored over the opposite algebra; `entry.value` gives the element.
* That the algebra of the code is the algebra defined above is verified by computation, not proved
  (`01_foundations.md` §A.2).

## 7. Dictionary to the literature

| source | its convention | in the notation of this file |
|---|---|---|
| Aganagic–Danilenko–Li–Shende–Zhou, arXiv:2406.04258 (Fig. 1) | two parameters `ħ`, `η`: dot through a same-colour crossing `ħ`; bigon of linked black strands `η`·dot − `η`·dot; red–black bigon `η`·dot; braid defect `ηħ` | `r_c = ħ` for every `c`; `t_{cc'}` and `u_c` equal to `η` up to sign |
| LePage–Shende, arXiv:2505.00327 (§2.3) | independent `u` and `ħ` for each node are possible | `r_c`, `u_c`; this file also has one `t` for each oriented edge |
| Aganagic–LePage–Rapčák, arXiv:2305.13480 (§5.4.10) | both parameters can be set to 1 by rescaling; kept generic for book-keeping | — |
| Rouquier, arXiv:0812.5023 (§3.2.1, Thm 3.7) | generators `τ`, polynomials `Q_{ij}(u, v)` with `Q_{ij}(u,v) = Q_{ji}(v,u)`; his `ab` is "first `b`, then `a`" | `τ = −r_c^{-1} ψ` on equal colours and `τ = ψ` otherwise; `Q_{cc'}(u,v) = t_{cc'}u + t_{c'c}v`; a red strand is an extra vertex `W` with `Q_{kW}(u,v) = u_k u + v`, quotiented by the dot of `W` |
| Khovanov–Lauda, arXiv:0803.4121 | a fixed choice of `Q`, no parameter `r` | a specialisation of the parameters; the exact values and signs have not been worked out here |
| Webster, arXiv:1209.2463 | `Q_e` with unit leading coefficients | his basis theorem needs `t`, `u` invertible, so it does not apply over the polynomial ring `R` |

How far each row has been checked:

* The Rouquier row is the dictionary of `01_foundations.md`, Remark A.5″, checked there against the
  source of the arXiv paper. With it, Rouquier's Theorem 3.7 gives the basis theorem after inverting
  the `r_c`, with no condition on `t`, `u`.
* The statements quoted from Khovanov–Lauda and Webster were checked by the referee of
  `01_foundations.md` in the arXiv sources.
* The first three rows come from the literature review in
  [`reports/KLR resolutions trees bigons Demazure.md`](reports/KLR%20resolutions%20trees%20bigons%20Demazure.md);
  the papers were not re-read for this file, and the signs relating `t`, `u` to `η` have not been
  worked out.
* The conventions of the draft "Computations of Knot Homologies for General Lie Algebras" have not
  been compared with this file.
