# 21 — Can the cup brane be resolved directly, as a linear (Koszul-type) resolution of a simple module?

## RESUME NOTES (keep up to date; saved after every result)

* 2026-11-29, start. Skeleton written. Read: README_FOR_PROVERS, PROOFS §1, GLUING §§1–2, 02 (all), 15 §§1, 5,
  `klrw/simple_module.py` (the E-brane: the simple module covered by `P(W_L, chain, W_R)` for every maximal chain),
  `klrw/resolution_guess.py` (a brute-force syzygy builder already in the library).
* Plan: (A) ω_1 by the combinatorics of 02 (pure Python); stored branes by klrw (states, hdeg, q-shift, graded
  endomorphism rings of the vertex projectives). (B) degree bookkeeping of the components. (C) quadratic dual of the
  basic algebra for ω_1 (hypertoric-type quiver algebra), then sl_4 ω_2. (D) literature. (E) verdict.
* Done: §2.1 (ω_1: proved minimal + linear; B^! computed n ≤ 4, Koszul shape n ≤ 7); §2.2 sl_4 ω_2 (brane not minimal,
  16 cancelling pairs at adjacent-twin vertices; minimal resolution linear, 100 summands, 34 types); §4 sl_4 ω_2 quadratic
  dual reproduces the minimal resolution; §5 literature.
* Done since: D_4 ω_1, sl_5 ω_2 minimal models (linear, offsets per type, positivity after renormalisation for D_4);
  Task B classification (sl_4 ω_2); whole sl_4 ω_2 block = 34 types; ω_1 path-vector identification with the Koszul
  complex (n = 2, 3); §§0, 3, 5, 6, Status written.
* D_4 ω_1, sl_5 ω_2 quadratic duals done (`--nogen --rec`, 80–90 s, 1.3–1.4 GB; earlier attempts killed at 24 GB and 9 GB:
  dense degree-2 cache, then full path expansion — both replaced). Entered in §2.2, §4.2′, §0, Status.
* sl_5 ω_2 canonical chains and D_4 ω_3 done (§2.2, consistency checks pass). **Front finished; final report sent.**
  Not attempted: D_5 ω_1, sl_6 ω_2 (memory; the pipeline is `21_dual.py FILE --nogen --rec`, ~1.4 GB for 640 vertices).
  If resumed: (1) a combinatorial model of the types (test the Crawley-Boevey canonical-basis guess, §6 item 2);
  (2) prove Koszulity of the cup along BLPW's standard-module route (§6 item 1(c)); (3) D_5 ω_1 / a cyclic word.

## 0. Summary

* **Negative findings first.** (1) The iterated cone of stable envelopes is **not minimal** once a colour repeats: in sl_4 ω_2
  32 of 132 indecomposable summands cancel, in D_4 ω_1 464 of 1018, in sl_5 ω_2 592 of 1284 **[computed]**. (2) Its terms are
  therefore **not** the Koszul-dual basis, and the Koszul-dual basis is **not** indexed by the cube vertices (100 summands vs 96
  vertices for sl_4 ω_2). (3) "Koszul over `ℤ[r,t,u]` with parameters of positive degree" is the wrong notion: it would
  resolve a module of the degenerate algebra, the polynomial brane is not linear in any such grading, and over `R_pol` the
  algebra is not generated in degree 1 **[proved for ω_1]**. (4) The Koszulity theorems in the literature (Webster, arXiv:1409.4461
  Thm. 5.5) are for the **cyclotomic** tensor product algebra; the cup is resolved over the non-cyclotomic one, for which only a
  criterion is available **[literature, verified]**. (5) No closed combinatorial formula for the types and `B^!` beyond ω_1.
* **Positive findings.** With generic parameters (equivalently over the Laurent ring; `q`-grading, which is the only grading
  with parameters in degree 0):
  * ω_1, all `n`: the I-brane is the minimal **linear** resolution of the cup; the basic algebra is a hypertoric-type quiver
    algebra (orientations of `W_1–1–⋯–n–W_n`, the BLPW algebra of `n+1` generic hyperplanes without the boundedness relation),
    `Ext^*(L, L_b) = t^{z(b)}(1 + t² + ⋯ + t^{2(|b|−1)})` **[proved]**; its terms are the quadratic dual and its differential is the
    Koszul differential "one arrow at a time" — the (iii) terms of `GLUING.md` §2 are the contraction terms with an `ω` **[computed:
    n ≤ 4 resp. n ≤ 7]**.
  * sl_4 ω_2, D_4 ω_1, sl_5 ω_2: the **minimal model of the brane is linear**; all off-diagonal summands (divided-power shifts
    `±1, ±2` at vertices with adjacent or non-interacting twins) cancel; the cover multiplicities are `H^*(Gr(2,4))`, `H^*(Q⁶)`,
    `H^*(Gr(2,5))` (the unknot); every other type has `t^z·H^*(product of projective spaces/Grassmannians)` **[computed]**.
  * sl_4 ω_2, D_4 ω_1, sl_5 ω_2: the quadratic dual of the basic algebra on the types (180 / 948 / 1126 arrows, all
    `Hom_1` between types of dimension ≤ 1; 425 / 3565 / 4364 quadratic relations) has Koszul spaces at the cover equal to the
    terms of the minimal resolution, type by type and degree by degree **[computed]**; so the cup's minimal resolution is the
    Koszul complex `B ⊗ (B^!)^* e_cover`. For sl_4 ω_2 the block has exactly 34 indecomposables, all used by the cup.
  * The tree formula's exchange terms `r_c t_{cc'}` are arrows of the basic algebra written in the non-basic presentation; the
    non-linear part of the brane is exactly the contractible part at the off-diagonal summands **[computed, sl_4 ω_2]**.
* **Verdict.** (i) Generic parameters: viable — the cup is (computationally) a Koszul module, and its resolution in closed form
  is the Koszul complex of the basic algebra; what is missing is a combinatorial model of the basic algebra and of `B^!e_cover`
  (done for ω_1) and a proof of Koszulity (routes in §6). (ii) Polynomial parameters: not in the classical sense; obtain the
  polynomial model from the Laurent one by rescaling.

## 1. Setting and the notion of Koszulity used

Algebra, gradings, cube and brane conventions: `PROOFS.md` §1, `02` §1, `15` §§0–1. Throughout, *generic* means: a
field `κ` (in the computations: ℚ for ω_1, `GF(p)` with `p ≈ 2^{31}` and random parameter values for the stored branes) and a ring map `R → κ` sending every `r_c, t_{cc'}, u_c` to a non-zero number;
"over `R`" means the Laurent ring. A *component* of a map between sums of `P_v = Ae_v⟨−Δ(v)⟩` is an element of
`e_vAe_w` of degree `Δ(v) − Δ(w)`. *Linear* (for a complex of graded projectives over a graded algebra whose basic
algebra `B` is non-negatively graded with `B_0` semisimple): after decomposing every term into indecomposables
`P_b⟨s⟩`, the summands in homological degree `h` all have `s = h + const`. A linear complex of such projectives is
automatically minimal (all components have degree 1, hence lie in the radical).

**Remark 1.1 (which gradings can make a complex linear) [proved].** Let `φ` be a functional on the grading group of
(F2) under which every parameter has degree 0. Then `φ(deg r_c) = 0` gives `φ(σ_c) = −φ(δ_c)`, `φ(deg t_{cc'}) = 0`
gives `φ(δ_c) = 2φ(ε_{cc'})`, `φ(deg u_c) = 0` gives `φ(δ_c) = 2φ(ε_{cW})`. On a connected diagram all `φ(ε)` are then equal,
to `b` say, and `φ(q) + b =: a` is the `φ`-degree of a crossing of adjacent colours, so
`φ(dot) = 2a`, `φ(same-colour crossing) = −2a`, `φ(red–black crossing of colour k) = a`. Hence **in every grading in which the
parameters have degree 0, the generators have degrees proportional to their `q`-degrees**: the `q`-grading is the only
candidate when the parameters are specialised to numbers, and specialising loses nothing of it (parameters have `q`-degree
0). Gradings in which some parameter has non-zero degree are discussed in §3.

*Cross-reference.* Front 20 (`20_module_level.md` Lemma 1.1, not refereed) proves the cleaner form of the next remark by a
character `χ : G → κ^×` (κ algebraically closed), and computes (§5 there, parameters 1) that the sl_4 ω_2, D_4 ω_1 and
sl_5 ω_2 branes are exact in positive degrees with `H_0` the simple module one-dimensional at the states `W_L w W_R`
(`w` a linear extension), and that over `R_pol` they are not resolutions. Below, "the brane resolves the cup" uses this
for those cases and `02` Thm. 8.1 for ω_1.

**Remark 1.2 (generic parameters are a trivial deformation) [proved, standard].** Over `R` (or generic `κ`) the algebra
is isomorphic, by a rescaling of generators that is homogeneous for the full multigrading, to the base change of the
standard KLRW algebra (`r = t = u = 1`): `ψ_{cc} ↦ ψ_{cc}/r_c` removes `r` (`PROOFS.md` §1.1, last line), on a forest
the dots can be rescaled by `λ_c` with `λ_c/λ_{c'} = −t_{c'c}/t_{cc'}` so that `Q_{cc'} ∝ x_c − x_{c'}` and the crossings absorb
the rest, and the red–black crossings absorb `u`; the braid constants `r t`, `r u` follow. So "Koszul with the parameters
switched on" over `R` or generic `κ` is the Koszulity question for the standard (non-cyclotomic) KLRW algebra in its
`q`-grading; the parameters only re-enter as the monomials forced by the multidegree (as in `02` Cor. 6.4(c)). The genuine
deformation is the passage to the polynomial ring `R_pol`, where the parameters may vanish (§3).

## 2. Task A — minimality and linearity of the resolutions we have

### 2.1 ω_1

Notation of `02`: labels `0 = W_1, 1, …, n, n+1 = W_n`, edges `x = 0..n` (the pairs `{x, x+1}`), order bits `o_x(s)`.
For a vertex `v = (k; A, C)` write `b(v) = o(e_v) ∈ {0,1}^{n+1}`.

**Proposition 2.1 (the basic algebra of the ω_1 block) [proved, from `02` Lemmas 2.3, 2.6 and Prop. 6.1].** Over `R` or
generic `κ`, in the `q`-grading:
1. `P_s ≅ P_{s'}` (by a homogeneous isomorphism of degree 0) iff `o(s) = o(s')`; `End(P_s) = e(s)Ae(s) = S = κ[x_1..x_n]`
   (dots in degree 2), so every `P_s` is indecomposable, and the indecomposable projectives of the block up to shift
   are `P_b`, `b ∈ {0,1}^{n+1} ∖ {0…0}` (`2^{n+1} − 1` of them).
2. The basic algebra `B` has `e_bBe_{b'} = S·a_{bb'}` with `a_{bb'} = β(s_b, s_{b'})` (fixed representative states `s_b`),
   `deg_q a_{bb'} = #{x : b_x ≠ b'_x}`, and `a_{bb'}a_{b'b''} = Q_{D}a_{bb''}`, `D` = edges flipped twice. It is generated in
   degree 1 by the arrows `b → b ⊕ e_x` (flip one edge), with the quadratic relations: squares commute; at each `b` the
   2-cycles `p_x = a_{b,b⊕e_x}a_{b⊕e_x,b} = Q_x e_b` satisfy exactly the linear relations of the available `Q_x`
   (one relation `Σ_x (−1)^x T_x p_x = 0` if all `n+1` neighbours exist, none if `b` is a unit vector).
3. (So `B` is a hypertoric-type quiver algebra: chambers `b` of `n+1` generic affine hyperplanes in `κ^n`, all chambers
   except one, the 2-cycle through hyperplane `x` equal to the linear form `Q_x`; cf. §5.)

*Proof.* (1) By `02` Lemma 2.6, `e(s)Ae(s') = S·β(s,s')`, and by Prop. 6.1 the `q`-degree of `β(s,s')` is the number of edges `x`
with `o_x(s) ≠ o_x(s')`. If `o(s) = o(s')`, Lemma 2.3 gives `β(s,s')β(s',s) = e(s)` (no edge crosses twice): an isomorphism of
degree 0. If not, every element of `e(s)Ae(s')Ae(s)` has `q`-degree ≥ 2 while `End(P_s)_0 = κ`, so there is no isomorphism.
`End(P_s) = S` is non-negatively graded with degree-0 part `κ`, hence local. An orientation `b` of the path `0–1–⋯–(n+1)` is
realised by a state iff some linear extension puts `0` before `n+1`, i.e. iff `b ≠ 0…0`. (2) The product rule is Lemma 2.3
transported by the isomorphisms of (1) (the transport adds no double crossings, since the representatives have the same
order bits). Degree 1: arrows flip one edge; dots: every `b ≠ 0` has at least `n` realised neighbours, and any `n` of
`Q_0..Q_n` are linearly independent (the unique relation, `02` Lemma 5.1, has all coefficients non-zero), so the 2-cycles
span `S_1 e_b`. The kernel of `B_1 ⊗_{B_0} B_1 → B_2` is spanned by the listed relations (distance-2 paths all map to the same
basis element `a_{bb''}`; 2-cycles map to `Q_x e_b ∈ S_1`). ∎ (That `B` is *presented* by these quadratic relations is not
needed below; it is consistent with the computations of Prop. 2.3.)

**Proposition 2.2 (the ω_1 I-brane is the minimal linear resolution) [proved].** For every `n ≥ 1`, over `R` or generic `κ`:
1. every term of the formula flips exactly one edge (`b(w) = b(v) ⊕ e_x`), so every component is a Laurent monomial times
   the arrow `a_{b(v)b(w)}` of `B_1`; no component is an isomorphism;
2. `Δ_q(v) = hdeg(v) + n + 1` for every vertex;
3. hence the I-brane is a linear, minimal projective resolution of the cup `L` (`02` Thm. 8.1), and
   `dim Ext^h(L, L_b) = #{v : b(v) = b, hdeg(v) = h}`; explicitly the vertices with `b(v) = b` are in bijection with the
   positions `k` of the ones of `b` (`v = (k; {x+1 : x<k, b_x=0}, {x : x>k, b_x=0})`), so
   
       Σ_h dim Ext^h(L, L_b) t^h = t^{z(b)} (1 + t² + ⋯ + t^{2(|b|−1)}),   z(b) = #zeros of b, |b| = #ones,
   
   and `Ext^*(L, L) = ⊕_{k=0}^n κ[−2k]` (the graded dimension of `H^*(ℙ^n)`, the `sl_{n+1}` unknot).

*Proof.* (1) is in the proof of `02` Lemma 3.4 (for each type the edges with changed order bit are listed: exactly one).
(2) `Δ_q(v) = Σ_x m_x(v) = Σ_x o_x(v) + 2k + 2|C|` (`02` Def. 6.2); `o_x = 0` iff `x+1 ∈ A` or `x ∈ C`, never both (that would need
`x+1 ≤ k < x`), so `Σ_x o_x = n+1−|A|−|C|`, and `hdeg = 2k − |A| + |C|`. (3) Components of degree 1 between the
indecomposables of Prop. 2.1 lie in the radical, so the resolution is minimal, and minimal resolutions compute Ext. For
the bijection: `o_x = 0` forces `x+1 ∈ A` (possible iff `x < k`) or `x ∈ C` (iff `x > k`); so `b_k = 1`, and `b` and `k` determine
`A, C`. Then `hdeg = 2·#{x<k : b_x = 1} + z(b)`. ∎ Checked: `21_omega1.py` (a), (b), `n ≤ 7` (log `21_logs/omega1_abd_n7.log`).

**Proposition 2.3 (the terms are the quadratic dual; the differential is the Koszul differential) [computed, `n ≤ 4`; shape
`n ≤ 7`].** (`21_omega1.py`, logs `21_logs/omega1_full_n4.log`, `omega1_abd_n7.log`.)
1. With `K_h = ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}` (`V = B_1`, `R` the quadratic relations of Prop. 2.1(2), generic rational
   parameters), `dim e_b K_h e_{1…1}` equals the table of Prop. 2.2(3) for every `b` and `h`, `n ≤ 4`. `dim K = dim B^! =
   8, 48, 256, 1280 = (n+1)4^n` for `n = 1..4`. *Negative control:* without the 2-cycle relations the spaces collapse
   (`K_h = 0` for `h > n+1`) and the comparison fails.
2. Label `v ↔ (b(v), j(v))`, `j = #{x < k : b_x = 1}` (a bijection onto `{(b, j) : 0 ≤ j < |b|}`). Every term of the formula
   flipping edge `x` goes `(b, j) → (b ⊕ e_x, j)` if `b_x = 0` and `(b, j) → (b ⊕ e_x, j − 1)` if `b_x = 1`, and conversely every such
   pair with both ends existing is a term: 4, 24, 96, 320, 960, 2688, 7168 terms for `n = 1..7`, all of them.
2′. *The I-brane is the Koszul complex, with coefficients* (`21_omega1.py` (f), log `21_logs/omega1_full_n3_f.log`, `n = 2, 3`):
   define for each vertex the path vector `p(v) = Σ_w c_{vw} · (a_{b(v)b(w)} ⊗ p(w))` (the actual signed Laurent coefficients of the
   formula, parameters evaluated at the same random values as `B`), `p(cover) = e_{1…1}`. Then every `p(v)` lies in `K_{h(v)}`, and
   the `p(v)` with `b(v) = b`, `h(v) = h` form a basis of `e_bK_he_{1…1}`. Since the Koszul differential is "peel off the first
   letter", `v ↦ p(v)` is an isomorphism of the I-brane onto the Koszul complex. *Negative control:* one coefficient doubled
   puts 4 path vectors outside `K_h`.
3. `B` satisfies the numerical Koszul identity `H_B(t)·H_{B^!}(−t) = 1` (matrix Hilbert series, `H_B(t)_{bb'} = t^{d(b,b')}/(1−t²)^n`)
   up to `t^{2n+4}`, `n ≤ 4` — consistent with `B` being Koszul (not proved; only `L = L_{1…1}` is proved to have a linear
   resolution).

*Reading* (consistent with the dimensions and with item 2; not checked element by element). `e_bB^!e_{1…1}` has the basis `ω^j a_b` (`a_b` = the product of the dual arrows flipping the zeros of `b`, `ω` = the class
of a 2-cycle, all 2-cycles being proportional to it with factors `±T_x`), `0 ≤ j < |b|`; a term with `b_x = 0` deletes the flip
of `x` from `a_b`, a term with `b_x = 1` uses one `ω` to flip `x`. In the language of `02`: internal moves, (i) and (ii) change
`b` in a zero-creating or zero-removing way at the boundary of the block, and the terms (iii) — "a second colour raised" —
are exactly the contraction terms `b_x = 1` at an edge `x` outside the block, i.e. **the whole ω_1 formula is the Koszul
differential "one generator at a time"**. Since both complexes are minimal linear resolutions of `L`, they are isomorphic
(uniqueness of minimal resolutions); the term-by-term match of item 2 says that the isomorphism can be taken diagonal in
these bases (it was not computed with coefficients; the support match and the uniqueness of the coefficient monomials, `02`
Cor. 6.4(c), make that a routine check).

### 2.2 The stored whole branes

**Method** (`21_branes.py`, `21_top.py`; generic parameters = random non-zero residues mod a prime, `q`-grading).
1. *Vertices.* `h(k, U) = |J_k| + |U|`; every stored component lowers it by 1. The full multidegree `Δ` of every vertex is
   obtained by propagating klrw's degrees of the stored components; consistency is checked on every component.
2. *Decomposition.* For every state `s` of the brane: `E_0 = (e_sAe_s)_0` on the basis `x^βψ_w` of the basis theorem,
   products by klrw, parameters evaluated mod `p`; a complete set of primitive orthogonal idempotents by iterated splitting
   with random elements; each corner checked local.
3. *Types.* `g ≅ g_T⟨ρ⟩` iff the composition pairing `(g_TAg)_ρ × (gAg_T)_{−ρ} → (g_TAg_T)_0` is non-zero; `(g_TAg_T)_0 = κ g_T` is
   checked for every representative. A summand `g` of the vertex `v` sits at the *position* `a = Δ_q(v) + ρ`.
4. *Top complex* `T = P ⊗_A A/J`: for a component `d` and summands of the same type at the same position, the entry is the
   coefficient of `g_T` in `c_g d c'_{g'}` (`c, c'` the stored isomorphisms). `H_h(T)` at `(T, a)` is the multiplicity of
   `P_T⟨a⟩` in degree `h` of the **minimal** resolution (`= dim Ext^h(L, L_T⟨a⟩)`). Checks: `top(d)² = 0`; negative control:
   one entry doubled makes `top(d)² ≠ 0`; a second seed and a second prime give the same numbers; *positivity*: in the
   normalisation of the representatives, `Hom(P_T, P_{T'})_m = 0` for `m < 0` and `= κδ_{TT'}` for `m = 0` (so this is a
   grading of the basic algebra in which "linear" has its Koszul meaning, §1).

**sl_4 ω_2** (`brane_A3_w2.json`; logs `21_logs/top_A3_w2_seed11.log`, `…_seed5.log`; data `21_data/top_A3_w2.json`)
**[computed]**:
* 96 vertices, 452 components; `Δ_q(v) = h(v)` at every vertex (so every component has `q`-degree 1); the vertex degrees in
  the full multigrading are consistent.
* 56 distinct states; 32 give indecomposable `P_s`, 24 split into two summands: 18 "Serre-type" states (two twins separated
  by one adjacent strand or by the red strand of their colour: `2 1 2`, `2 3 2`, `2 W2 2`; `End_0` 2-dimensional; 28 vertices)
  into two summands at the **same** shift, and 6 states with **adjacent twins** (`… 2 2 …`; `End_{−2} ≠ 0`; 8 vertices) into
  `P'⟨h+1⟩ ⊕ P'⟨h−1⟩`. In all, 132 indecomposable summands, of 34 types.
* **The brane is not minimal.** 32 summands cancel in the top complex, in 16 pairs: every summand of every adjacent-twin
  vertex cancels against a Serre-type summand of a neighbouring vertex (`h ± 1`); nothing else cancels. Example: type 8 at
  position 7: `2 2 W2 1 3 W2` (h = 6) against `2 W2 2 1 3 W2` (h = 7).
* **The minimal resolution is linear.** 100 summands; every surviving summand of every type sits at position `a = h`.
  Positivity holds, and `dim Hom(P_T, P_{T'})_1 ∈ {0, 1}` for all 34² pairs (180 non-zero).
* *Multiplicities* `Σ_h dim Ext^h(L, L_T) t^h` (34 types): the cover `W2 2 1 3 2 W2`: `1 + t² + 2t⁴ + t⁶ + t⁸` (the Poincaré
  polynomial of `Gr(2,4)`, i.e. the `sl_4`, `ω_2` unknot — an independent check); 12 types `t³(1+t²)`; 6 types
  `t(1+t²)(1+t²+t⁴)`; 8 types `t²(1+t²+t⁴)`; 6 types `t⁴`; 1 type `t²(1+t²)²`. Total `100`. (Full list in the log.)
  In every case `t^{z_T}·P_T(t²)` with `P_T` the Poincaré polynomial of a product of projective spaces or `Gr(2,4)`, as for `ω_1`
  (`t^{z(b)}·[ℙ^{|b|−1}]`) (observation; `z_T` is not the quiver distance to the cover, §4.3).

**D_4 ω_1 and sl_5 ω_2** (`brane_D4_w1.json`, `brane_A4_w2.json` = dump chains; logs `21_logs/top_*_seed11.log`,
`21_logs/dual_*.log`; data `21_data/top_*.json`) **[computed]**:

| | D_4 ω_1 | sl_5 ω_2 |
|---|---|---|
| vertices / components | 512 / 4048 | 640 / 5381 |
| `Δ_q − h` | 0 at every vertex | 0 at every vertex |
| distinct states (split into 1/2/3/4 summands) | 288 (90/110/58/30) | 372 (115/139/74/44) |
| indecomposable summands in the brane | 1018 | 1284 |
| summands of the minimal resolution | **554** (464 cancel) | **692** (592 cancel) |
| types | 124 | 143 |
| one offset `a − h` per type | yes (offsets 0, +1, −1 for 118, 4, 2 types) | yes (0, +1, −1 for 141, 1, 1) |
| positivity after normalising each type by its offset | yes | yes |
| `dim B_1(T, T')` | 0 or 1 (948 arrows) | 0 or 1 (1126 arrows) |
| terms of the minimal resolution by `h` | `1,9,26,35,83,76,94,76,83,35,26,9,1` | `1,10,21,57,77,129,102,129,77,57,21,10,1` |
| cover: `Σ_h dim Ext^h(L, L) t^h` | `1+t²+t⁴+2t⁶+t⁸+t¹⁰+t¹²` = `H^*(Q⁶)`, `Q⁶ = D_4/P_1` ✓ | `1+t²+2t⁴+2t⁶+2t⁸+t¹⁰+t¹²` = `H^*(Gr(2,5))` ✓ |
| distinct Ext polynomials | 11 | 11 |

*Two consistency checks* (logs `21_logs/dual_A4_w2_canon.log`, `dual_D4_w3.log`) **[computed]**: the sl_5 ω_2 brane with the
*canonical* chains (a different complex: 5405 components, other gluing maps) has the same minimal resolution — 692 summands,
the same multiset of 143 Ext polynomials, same counts by `h`, same Koszul-space agreement — as it must, minimal resolutions
being unique; D_4 ω_3 gives exactly the numbers of D_4 ω_1 (triality), with all offsets 0.

*Where the non-linearity sits.* Normalised offsets `a − s_T − h` of all summands of the brane: sl_4 ω_2 `{0: 116, ±1: 8}` (8 of
96 vertices off the diagonal), D_4 ω_1 `{0: 774, ±1: 116, ±2: 6}` (102 of 512 vertices), sl_5 ω_2 `{0: 972, ±1: 148, ±2: 8}`
(128 of 640 vertices). The off-diagonal summands come in `±` pairs (quantum-number multiplicities `q + q^{−1}`,
`q² + 2 + q^{−2}` of divided powers), **all of them cancel**, each against a summand of the neighbouring degree with offset one
closer to 0, and the remaining cancellations are forced by that count (D_4 ω_1: `2(6 + 110 + 6 + 110) = 464`). So "the
minimal model is linear" is equivalent here to "every off-diagonal summand of a vertex projective cancels".

So **in all three cases with repeated colours the iterated cone is far from minimal (about half of the summands cancel) and
its minimal model is linear**. Every type's Ext polynomial is again `t^z` times the Poincaré polynomial of a product of
projective spaces, quadrics or Grassmannians (e.g. `t(1+t²)²(1+t²+t⁴+t⁶)`, `ℙ¹×ℙ¹×ℙ³`, in D_4 ω_1; `t(1+t²+t⁴)(1+t²+t⁴+t⁶)`,
`ℙ²×ℙ³`, in sl_5 ω_2). (A type's offset ≠ 0 only means that its representative was found as a shifted summand; after
renormalising, every surviving summand sits at position `h`.)

## 3. Task B — what the components of the differential are

**3.1 The grading.** By Remark 1.1 the only grading in which the parameters have degree 0 is the `q`-grading (up to
functionals vanishing on all generators), and in it every stored brane is linear *at the level of the vertex projectives*:
`Δ_q(v) = h(v) + const` at every vertex of every brane computed (ω_1: proved, Prop. 2.2(2); sl_4 ω_2, D_4 ω_1, sl_5 ω_2:
computed, §2.2). So every component is an element of `q`-degree exactly 1 of `e_vAe_w`.

*Gradings with parameters of positive degree* (option "Koszul over the graded base ring") **[proved for ω_1]**. For ω_1 the
functionals `φ` with `φ(Δ(v) − Δ(w)) = 1` for every term are exactly those with `φ(q + ε_x) = 1` for all edges `x` (every edge is
flipped by an internal term with coefficient 1; the vertex degrees lie in the span of the `E_x = q + ε_x`, `21_omega1.py` (a)).
Such a `φ` can give `t, u` positive degree (e.g. `φ(q) = 1, φ(ε) = 0, φ(δ_c) = −1`: arrows, dots, `t`, `u` all of degree 1, and the
relations `ψ² = t x + t' x'` homogeneous). But in the Laurent formula the coefficients `∏τ^{±1}` have `φ`-degree 0, and in the
polynomial model (`02` Cor. 6.5) the rescaling `f(k)` of `S_k` has `φ`-degree `φ(f(k)) ≠ 0` as soon as `φ(t) > 0`, so a gluing term
`S_k → S_l` gets degree `1 + φ(f(k)/f(l)) > 1`: **in any grading with parameters of positive degree the polynomial brane is not
linear** — its gluing terms are positive-degree parameter multiples of arrows. Moreover the simple module of such a
"Koszul over `ℤ[r,t,u]`" theory is the one on which the parameters act by 0, i.e. a module over the degenerate algebra
(`r = t = u = 0`), not the cup. Over `R_pol` with parameters in degree 0 the algebra is not generated in degree 1 (for `n = 1`:
at the vertex `01` the only 2-cycle is `u_1x_1`, and `x_1 ∉ ℤ[u_1]·u_1x_1`), so classical Koszul theory does not apply there.
**Conclusion: the Koszulity at stake is that of the algebra over a field with generic numerical parameters, `q`-graded**
(option (i) of the brief); the `q`-grading is not lost by specialising. The polynomial deformation is a separate question
(§6).

**3.2 What the components are, as elements of the algebra** (`21_compB.py`, log `21_logs/compB_A3_w2.log`) **[computed,
sl_4 ω_2]**. In the presentation by the cube idempotents the components are *not* single crossings: δ₀ moves are long braids
(one strand passes `W` and all earlier slots: degree-0 crossings, `+1` for adjacent colours, `−2` for its own colour), exchange
terms carry `r_c t_{cc'}` and same-colour crossings, gluing components carry dots and `r^{±1}`; all of `q`-degree 1. On
indecomposable summands (types `T` normalised as in §2.2) every component restricts to one of: a scalar multiple of the unique
arrow of `B_1(T, T')` (`dim ≤ 1`), a degree-0 isomorphism between equal types (the cancelling pairs), or a degree-2 map between
the shifted summands `P'⟨h ± 1⟩` of the adjacent-twin vertices. Counts (components / restrictions):

| origin | components | arrow restrictions | isomorphisms (in components) | degree-2 restrictions |
|---|---|---|---|---|
| δ₀ (envelope, no pair) | 192 | 232 | 28 (28) | 60 |
| exchange term (envelope, `r t`) | 8 | 8 | 0 | 0 |
| gluing, order 1 | 154 | 178 | 16 (16) | 34 |
| gluing, order 2 | 82 | 62 | 0 | 24 |
| gluing, order 3 | 16 | 10 | 0 | 6 |

So: **the exchange terms `r_c t_{cc'}` of the tree formula are arrows of the basic algebra** (every one of them restricts to a
non-zero multiple of an arrow between two types and to nothing else); with generic parameters `r t` is just a non-zero scalar,
needed because the cube vertex `P_I` is a sum of two indecomposables when a twin pair is separated by a single linker. The
non-linear part of the brane consists exactly of the components touching the 8 adjacent-twin vertices (isomorphisms and
degree-2 pieces); it is contractible (§2.2) and disappears in the minimal model.

## 4. Task C — the quadratic dual, locally

**4.1 ω_1 (`sl_2 … sl_5`)**: Prop. 2.1–2.3. The algebra is quadratic, the quadratic dual is computed exactly, its Koszul spaces
at the cover are the I-brane's terms, and the I-brane's differential is the Koszul differential term by term (support).

**4.2 sl_4 ω_2** (`21_dual.py`, log `21_logs/dual_A3_w2.log`) **[computed, generic parameters mod p]**. `B := eAe`, `e` = the sum
of the representatives of the 34 types of the minimal resolution (§2.2), graded by `q` (normalised; positivity checked).
* `B_1`: 180 arrows (each `Hom(P_T, P_{T'})_1` is 0- or 1-dimensional). `B` is generated in degree 1 up to degree 2 (every
  `(eAe)_2` between types is spanned by products of arrows).
* Quadratic relations `R = ker(B_1 ⊗ B_1 → B_2)`: 980 length-2 paths, 425 relations: 52 single paths that vanish (zero
  relations), 100 commuting squares (2 paths, 1 relation), 160 blocks with 3 paths (88 with 1, 72 with 2 relations), and 28
  blocks of 2-cycles at a type (4–7 cycles with 1–3 relations — the analogue of `Σ(−1)^xT_xQ_x = 0`).
* Koszul spaces `K_h = ⋂ V^iRV^j`: total dimensions `180, 425, 452, 353, 156, 55, 12, 1` for `h = 1..8` (all endpoints).
* **`dim e_T K_h e_cover` equals the multiplicity of `P_T` in degree `h` of the minimal resolution, for all 34 types and all `h`.**
  Negative control: dropping the 2-cycle relations destroys the agreement.

**4.2′ D_4 ω_1 and sl_5 ω_2** (`21_dual.py --nogen --rec`, logs `21_logs/dual_D4_w1.log`, `dual_A4_w2.log`) **[computed]**. Same
construction on the 124 resp. 143 types (948 resp. 1126 arrows, all `B_1(T,T')` of dimension ≤ 1; 7526 resp. 9196 length-2
paths; 3565 resp. 4364 quadratic relations). The Koszul spaces ending at the cover are computed recursively (a vector of
`K_he` is stored in coordinates over `V ⊗ (basis of K_{h−1}e)`, and only the condition on the first two letters is imposed —
equivalent to the intersection formula, checked to give the same result on sl_4 ω_2; the full path expansion is exponential
and was abandoned after it reached 9 GB). **`dim e_TK_he_cover` = the multiplicity of `P_T` in degree `h` of the minimal
resolution, for all types and all `h`, in both cases.** Negative control (2-cycle relations dropped): disagreement in both.
Not checked here: that `eAe` is generated in degree 1 in degree 2 (switched off for memory; checked for sl_4 ω_2).
*Observation:* the term counts by `h` are palindromic in all cases (sl_4 ω_2 `1,6,10,24,18,24,10,6,1`; table of §2.2; ω_1:
`Σ_b t^{z(b)}[|b|]_{t²}` is palindromic of degree `2n`).

*Consequence* **[computed + literature, from memory]**: the minimal resolution of the cup is linear (§2.2), hence (BGS 1996
§2; Mazorchuk–Ovsienko–Stroppel 2009; a module with a linear minimal resolution over a graded algebra generated in degree 1
with semisimple degree 0 is resolved by its Koszul complex, whose terms are the diagonal Ext = the quadratic dual) it **is** the
Koszul complex `B ⊗_{B_0} K_• e_cover`, with the Koszul differential (`k ↦ Σ a ⊗ (a^*⌟k)`, one arrow at a time). The Koszul
complex was not built and tested for exactness independently; its exactness follows from its identification with the minimal
model of the brane, which is a resolution (`15` §5, `D² = 0` exact; resolution of the simple: expected, `02` Thm. 8.1 for ω_1).

*The whole block* (`21_block.py`, all 180 states of the block decomposed) **[computed]**: 288 summands, **34 types — exactly
the 34 types of the cup's minimal resolution**. So `e = 1` up to Morita equivalence, `B` above is the full basic algebra of the
block, and every indecomposable projective of the block occurs in the cup's resolution (for ω_1 too: every orientation
`b ≠ 0` has `|b| ≥ 1` ones, so `Ext^*(L, L_b) ≠ 0`).

**4.3 Is the basis indexed by the cube vertices?** **No [computed].** For ω_1 it is (vertices ↔ `(b, j)`), but for sl_4 ω_2 the
minimal resolution has 100 indecomposable summands while the brane has 96 vertices, and the correspondence is not a
bijection: the 8 adjacent-twin vertices contribute nothing, the 28 vertices of Serre type contribute 2 summands each minus
the 16 that cancel, the other 60 vertices one each (`60 + 56 − 16 = 100`). A basis of `e_T B^! e_cover` is indexed by
"vertices of the cubes after splitting the Serre-type vertices and deleting the adjacent-twin ones", which is not a closed
form. What *is* uniform is the shape of the multiplicities: `t^{z_T}·P_T(t²)` with `P_T` the Poincaré polynomial of
`Gr(2,4)` (the cover), `ℙ¹×ℙ²`, `ℙ¹×ℙ¹`, `ℙ²`, `ℙ¹` or a point (observation; for ω_1 `t^{z(b)}[ℙ^{|b|−1}]`, proved). `z_T` is **not**
the distance from `T` to the cover in the arrow quiver (checked: false for some types).

## 5. Task D — literature

Read for this front (text extracted from the arXiv PDFs or HTML; quotations paraphrased or short):

* **[literature, verified]** B. Webster, *On generalized category O for a quiver variety*, Math. Ann. 368 (2017) 483–536,
  arXiv:1409.4461 (v3). Thm. 4.6 (citing his *Weighted KLR algebras*): the reduced weighted KLR algebra is an Ext algebra
  `Ext^*(L, L)` of a semisimple complex on the representation stack (geometric realisation; this is what makes the
  basic algebra non-negatively graded with semisimple degree 0). Cor. 4.7 / Cor. 5.4: `D O_g ≃ T^λ-dg-mod` (the
  **cyclotomic** tensor product algebra) and `D pO_g ≃ T̃^λ-dg-mod` (the **non-cyclotomic** one). Thm. 2.19: under a geometric
  hypothesis (‡), `D^b(O_g) → D O_g` is a quasi-equivalence iff `O_g` is Koszul, and likewise for `pO_g`. Cor. 2.20 / **Thm. 5.5:
  if all weights of λ are minuscule, `T^λ` is Koszul** (isolated fixed points). Theorem B of the introduction: the same, "a new
  proof … that categorifications of minuscule tensor products in types D and E are Koszul". *No statement about Koszulity of
  `T̃^λ` / `pO_g`* — only the criterion of Thm. 2.19.
* **[literature, verified]** B. Webster, *Tensor product algebras in type A are Koszul*, arXiv:1209.2777 (v1, 2012): Koszulity of
  `T^λ` for `sl_n` and fundamental weights via a graded Morita equivalence with blocks of category O; v2 (2016) withdrawn as
  superseded by arXiv:1409.4461.
* **[literature, verified]** T. Braden, A. Licata, N. Proudfoot, B. Webster, *Gale duality and Koszul duality*, Adv. Math. 225
  (2010), arXiv:0806.3256. Def. 3.1: `A(V)` = path algebra of the quiver on the feasible sign vectors `F`, tensor `Sym V*`,
  modulo A1 (`e_α = 0` for `α ∈ F ∖ P`, `P` = feasible and bounded), A2 (squares commute), A3 (`p(α,β,α) = t_i e_α`). Thm. 5.24:
  for a polarized arrangement `A(V)` and `B(V)` are Koszul and Koszul dual. Their proof goes through **linear cube-shaped
  resolutions of the standard modules** (`Π = ⊕_{S ⊆ a} P_{α_S}`), then a standard-Koszul criterion — the exact analogue of
  "stable envelopes resolve standard objects, the I-brane is glued from them". **Comparison with §2.1:** the ω_1 basic
  algebra `B` of Prop. 2.1 is literally `P(Q_F) ⊗ Sym V*/(A2, A3)` for the arrangement of `n+1` generic affine hyperplanes in
  `κ^n` (`t_x = Q_x`), *without* A1, i.e. with every feasible chamber kept — infinite-dimensional, so Thm. 5.24 does not apply
  as stated (it needs a generic polarization). That `B` is Koszul is consistent with Prop. 2.3(3), not proved here.
* **[literature, read through a tool summary of the ar5iv HTML; statements not checked line by line]** M. Aganagic, *Knot
  categorification from mirror symmetry, Part II: Lagrangians*, arXiv:2105.06039. §1.2.4, §5.4: the algebra `A` of the left
  thimbles and the algebra `A^∨` of the right thimbles (vanishing cycles) are "related by Koszul duality", `A^∨ = A^!`, via the
  exchange of projectives and simples (citing Beilinson–Ginzburg–Soergel and Keller); the consequences are presented as
  expected, not proved; the cap brane is a right thimble, i.e. a simple `A`-module; the cup brane is a complex of thimbles
  (left thimbles = projectives). The equivariant parameters are not discussed in connection with the duality. So the
  Koszul route is the physics expectation: *the terms of the cup's resolution are `A^! e_cup`*.
* **[project file, read]** `experiments/2024-02-07-knot_homology_computations.pdf` (draft note): constructs the cup as an
  iterated cone of stable envelopes, conjectures uniqueness of each gluing map, says that for `ω_1` the maps are forced by
  exactness and "the cup is a projective resolution of a simple module", and describes the order-by-order `ħ` ansatz. It
  contains no statement about Koszul duality.
* **[literature, from memory, unverified]** S. Kato, *PBW bases and KLR algebras*, Duke Math. J. 163 (2014), arXiv:1203.5254
  (finite global dimension of finite-type ADE KLR algebras; the search summary confirms Thm. A is this statement, nothing about
  Koszulity); Brundan–Kleshchev–McNamara, arXiv:1210.6900 (affine quasi-hereditary structure; Koszul-type resolutions of some
  standard modules); Brundan–Losev–Webster (uniqueness of tensor product categorifications, Koszulity of category O for
  `gl_{m|n}`); BGS 1996 and Mazorchuk–Ovsienko–Stroppel 2009 for the general theory used in §1 (diagonal part of Ext = quadratic
  dual; a module with a linear minimal resolution is resolved by its Koszul complex). Webster, *Koszul duality between Higgs
  and Coulomb categories O*, arXiv:1611.06541: abstract read only (a Koszul duality functor, an equivalence for Nakajima quiver
  varieties and smooth hypertoric varieties).

*What applies with the parameters switched on.* Over `R` or generic `κ` the deformed algebra is the standard one (Remark
1.2), so every statement above applies verbatim in the `q`-grading, with parameters reinserted by degree. None of the papers
read treats the polynomial deformation (parameters allowed to vanish). **The gap for this project:** the Koszulity theorem
in the literature is for the cyclotomic `T^λ`; the cup brane lives over the non-cyclotomic `T̃^λ` (black strands left of
`W_L` occur, e.g. `2 3 1 2 W2 W2` in the sl_4 ω_2 brane), for which only Webster's criterion (Thm. 2.19) is available. The
computations of §2.2 test the non-cyclotomic statement for the cup directly.

## 6. Task E — verdict and plan

**(i) Generic (equivalently: invertible) parameters, `q`-grading: the direct route is viable.**
* ω_1: the I-brane *is* the Koszul complex of the cup over the hypertoric-type algebra `B` of Prop. 2.1 (proved: minimal,
  linear, resolution; computed: terms = quadratic dual for `n ≤ 4`, differential = Koszul shape for `n ≤ 7`).
* sl_4 ω_2 (and the further cases of §2.2): the iterated cone is **not** minimal, but its minimal model is **linear**; for sl_4 ω_2
  it coincides, term by term, with the Koszul complex of the quadratic dual of the basic algebra on the types that occur.
  The non-minimal part is explicit and local: the vertices with adjacent twins, each `P'⟨h+1⟩ ⊕ P'⟨h−1⟩`, cancel against
  Serre-split summands of their neighbours.
* So the closed form to aim for is
  
      cup  =  B ⊗_{B_0} (B^!)^*·e_cover,   d(b ⊗ k) = Σ_{arrows a} b·a ⊗ (a^* ⌟ k),
  
  with `B` the basic algebra of the block (indecomposable projectives = types, arrows = `B_1`, quadratic relations) and
  `(B^!)^* e_cover = ⊕_T Ext^*(L, L_T)^*`. The differential is linear in generators ("one arrow at a time", `dim B_1(T,T') ≤ 1`
  where computed with normalised degrees); there are **no higher-order corrections** in this presentation.

**(ii) With the parameters as polynomial variables (`R_pol`).** Not in the classical sense. Over `R` the deformation is
trivial (Remark 1.2), so the Koszul complex over `R` is the base change of (i) with coefficients forced by the multidegree.
Over `R_pol`: the algebra is not generated in degree 1, the brane is not a resolution (front 20), and in gradings with
parameters of positive degree the polynomial brane is not linear (§3.1). A "Koszul over `ℤ[r,t,u]`" theory would resolve the
module of the degenerate algebra, not the cup. The polynomial model has to be obtained from the Laurent complex by a
rescaling (as `02` Cor. 6.5 does for ω_1) — a separate, combinatorial question.

**How this compares with the tree formula and the gluing maps.** The two presentations differ by (a) a change of
idempotents — cube vertices `e_I` are decomposable (Serre-type twins give two summands, adjacent twins two shifted ones),
and (b) the contractible pieces at the adjacent-twin vertices. Under (a), the exchange terms `r_c t_{cc'}` of the tree formula
are just arrows between Serre summands, written in the non-basic presentation (§3.2: all 8 exchange components of sl_4 ω_2
restrict to arrows and nothing else). Under (b), Gaussian elimination of the 16 cancelling pairs adds zig-zag terms
`−d_{•X}(d_{YX})^{−1}d_{Y•}`; this is where `r^{±1}`, dots and the large spaces of null-homotopic gluing maps come from — the
minimal model is unique up to isomorphism, the iterated cone is not. The "cyclic corrections" of the tree formula (words
where it fails, `03`, `08`) have no counterpart in the Koszul presentation, which is defined uniformly; but no cyclic case
was computed here (no stored brane), so whether the cup is Koszul there is untested.

**What would have to be proved.**
1. *Koszulity of the cup* (linear minimal resolution) over the non-cyclotomic algebra with minuscule red strands. Routes:
   (a) Webster's criterion (arXiv:1409.4461 Thm. 2.19) for `pO_g`, i.e. `D^b(pO_g) → D pO_g` an equivalence for the relevant
   quiver variety; (b) from the brane: it is a resolution (gluing theorems of fronts 14–19 + exactness, front 20), its vertex
   projectives decompose with summands only at positions `h, h ± 1`, the basic algebra is positively graded with semisimple
   degree 0 (geometric: Webster's Thm. 4.6 + purity), and the off-diagonal summands (`h ± 1`, adjacent twins) cancel; the
   computations here say that this is exactly what happens; (c) directly: write down `B` and `B^!` and prove exactness of the
   Koszul complex (as BLPW do for hypertoric algebras through standard modules and cube resolutions — the analogue of the
   stable envelopes; the BLPW route "standard objects have linear cube resolutions ⇒ Koszul" is the most promising, since
   the stable envelopes *are* such resolutions once their adjacent-twin vertices are cancelled).
2. *A combinatorial model of the types and of `e_TB^!e_cover`.* For ω_1 this is done (orientations `b`, basis `(b, j)`). For
   sl_4 ω_2 the multiplicities have the shape `t^{z_T}·(Poincaré polynomial of a product of Grassmannians)`; the cover gives
   `H^*(Gr(2,4))`. A natural guess is that the types are labelled by a canonical basis of the relevant weight space of `U^-`
   for the Crawley-Boevey quiver of the block, minus the elements forced to have `W_R` left of `W_L`: for ω_1 the quiver is the
   path `W_1–1–⋯–n–W_n` (type `A_{n+2}`) at its highest root, `dim U^-_θ = 2^{n+1}` and there are `2^{n+1} − 1` types (proved);
   for sl_4 ω_2 it is the affine `D̃_4` at `δ` (D_4 ω_1 and sl_5 ω_2: `D̃_5` at `δ`), where `dim U^-_δ = 45 + 4 = 49` (Kostant
   partitions; computed) against 34 types — so the excluded set would have 15 elements. **[conjectured; only these counts
   tested]**; and `Ext^*(L, L_T)` the cohomology of a fibre (the Ext polynomials of §2.2) — **[conjectured]**.
3. Without 2, the Koszul route gives an *algorithm* (compute types, arrows, relations, `B^!`), not a formula; its cost is the
   decomposition of the vertex projectives, which here was cheap (seconds to minutes) compared with the gluing solver.

## Status

**Proved** (from `02` and the standing facts, no computer):
* Remark 1.1 (parameters of degree 0 ⇒ the `q`-grading); Remark 1.2 (generic/invertible parameters are a trivial
  deformation; sketch — see front 20 Lemma 1.1 for a complete version);
* Prop. 2.1 (ω_1: indecomposables = orientations `b ≠ 0`, `End = Sym`, the basic algebra and its quadratic relations,
  generation in degree 1);
* Prop. 2.2 (the ω_1 I-brane is a minimal linear resolution; `Ext^*(L, L_b) = t^{z(b)}(1+t²+⋯+t^{2(|b|−1)})`);
* §3.1 for ω_1: no grading with parameters of positive degree makes the polynomial brane linear; over `R_pol` the algebra
  is not generated in degree 1.

**Computed** (exact over ℚ for ω_1; mod a 31-bit prime with random parameters, two seeds/primes for sl_4 ω_2, otherwise):
* ω_1: quadratic dual = terms (`n ≤ 4`), Koszul shape of the differential (`n ≤ 7`), numerical Koszulity of `B` (`n ≤ 4`);
* sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain sets): brane not minimal; minimal model linear; types, multiplicities;
  cover = unknot cohomology; positivity of the basic algebra on the types; `dim B_1 ≤ 1`; the two sl_5 ω_2 branes have the
  same minimal resolution;
* sl_4 ω_2, D_4 ω_1, sl_5 ω_2: Koszul spaces of the quadratic dual on the types = terms of the minimal resolution;
  sl_4 ω_2: the whole block has 34 types; Task B classification; ω_1 (`n = 2, 3`): the I-brane's path vectors are a basis of
  the Koszul spaces (an explicit isomorphism with the Koszul complex).

**Literature** (§5): Koszulity known for the *cyclotomic* minuscule `T^λ` (Webster, arXiv:1409.4461 Thm. 5.5), not for the
non-cyclotomic algebra over which the cup is resolved.

**Conjectured**: the cup is Koszul (linear minimal resolution) over the non-cyclotomic algebra for every minuscule pair,
and the brane's minimal model is the Koszul complex; types ↔ a canonical basis for the Crawley-Boevey quiver of the block;
Ext polynomials = shifted cohomology of products of partial flag varieties.

**Not done / failed**: no closed combinatorial description of the types and of `B^!` beyond ω_1; the Koszul complex was not
built and tested for exactness independently of the brane (its terms were compared, its exactness is inherited from the
identification with the minimal model, which rests on standard theory, §4.2); no cyclic word; the sl_6 ω_2, D_5 ω_1, D_4 ω_3
branes (see the resume notes); the polynomial deformation.

## Scripts

| script | what | run |
|---|---|---|
| `checks/21_omega1.py` | ω_1: vertices, degrees, minimality/linearity, Ext table, quadratic dual, Koszul shape, numerical Koszulity | `python3 21_omega1.py NMAX CMAX` |
| `checks/21_branes.py` | stored branes: `h`, full multidegrees, `Δ_q − h`, graded `End(P_s)` in degrees ≤ 0 (basis theorem) | `sage -python 21_branes.py FILE` |
| `checks/21_top.py` | decomposition into types, top complex, minimal resolution, linearity, positivity, `dim B_1` | `sage -python 21_top.py FILE [--seed --p --json]` |
| `checks/21_dual.py` | quadratic dual on the types, Koszul spaces vs minimal resolution, negative control | `sage -python 21_dual.py FILE` |
| `checks/21_compB.py` | Task B: what each component does on summands | `sage -python 21_compB.py FILE` |
| `checks/21_block.py` | all indecomposables of the block (every state decomposed) | `sage -python 21_block.py FILE` |

`21_dual.py` options: `--nogen` (skip the degree-2 generation check, needed for memory beyond sl_4 ω_2), `--rec` (Koszul spaces
at the cover, recursive coordinates; the default intersection method expands full paths and is only usable for sl_4 ω_2),
`--atcover` (intermediate version, full paths, also exponential). Data: `checks/21_data/` (`top_*.json`: types, multiplicities,
summands of every vertex; `brane_A3_w2_vertices.json`).
