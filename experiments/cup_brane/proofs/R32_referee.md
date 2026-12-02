# R32 — referee report on `32_diagonal_relations.md` (diagonal quadratic relations at whole types)

## RESUME NOTES (keep at the top)

- Started 2026-12-01 ~15:45. Referee of front 32. Own files: this report, `checks/R32_*.py`, `checks/R32_logs/`;
  scratch `SCRATCH/R32_parts/` (three debugging scripts only, nothing cited). `checks/R32_data/` stays empty (all results
  are in the logs).
- Own library `checks/R32_lib.py` (01 Def. A.2 right action, double cosets, push–pull/Gysin formulas; imports nothing from
  `32_*`, `31_*`, `26_*`, `23_*`). Data read (read-only): stored states / arrows / `g_json` / `arrow_json` of the part files
  in `SCRATCH/{31_parts,koszul4_parts}`, R26b's klrw products `SCRATCH/R26b_full`, R31's relation spaces
  `checks/R31_data/rel_*.json.gz`, `26_data/{terms,iso,kosz26*}`. R31's loader `R31_ruleg.build` / `R31_lib` used only in
  `R32_combo.py` (the question there is about R31's certificate).
- The author's job `32_phirule.py A5_w3 --nocycle` (pid 87430) finished by itself at 15:57 (see §3). Not touched.
- 17:58: found and fixed an evaluation bug of mine (`int()` truncation of non-integral rational values; §4); all
  evaluation-based runs redone, the first ones moved to `R32_logs/superseded_int_eval/`.
- Nothing of mine is running (last job finished 18:22). A 120-type `R32_prop.py D5_w5` run and a first `R32_inj.py`
  run were stopped by me (redundant / superseded); noted in their logs.

## §0 Verdicts

**Overall.** There is a rule, and it is right where it claims to apply: at every whole type all of whose neighbours are
whole, `D(T)` is the kernel of explicit rational functions (closed push–pull formula at inversion-free arrows, the
identity component of `Φ_{TU}Φ_{UT}` at the others). The proofs of §§1–3 are correct (two unstated hypotheses, two missing
lines); P32.2 is not proved in general but I can **certify it type by type without any KLRW product**, and the
certificate holds everywhere I ran it. The most consequential error is a wrong negative conclusion: *combined with R31's
linear certificate the rule does reach every type* of sl_6 ω_3 and D_5 ω_5 (given the off-diagonal relations and
`[q³]C′`). The failure of P32.3′ is confirmed and is worse than reported: it also fails on sl_6 ω_3 outside the sample, and
the constant is not a function of the arrow (it depends on which alternative state is used).

| statement / claim | verdict |
|---|---|
| Lemma 32.0 (`dim B_2(T,T) = #runs + #{δ = 2}`) | confirmed independently (proof; count = rank of the stored 2-cycles at every whole type of all seven cases); **weaker than the brief/STATUS say**: a dimension, not a basis (an explicit basis certified by computation, not proved) |
| Lemma 32.1 (unique `δ = 1` coset) | confirmed independently (proof; brute force / enumeration at every whole arrow of all seven cases); **gap in the statement**: "exactly one" needs `[q^1]C′_{TU} = 1` ((F5), computed) |
| positivity dependency of 32.1 | stated correctly (finite computation in the seven cases; 30 Thm 30.1(d′) mod lit. in general) |
| Lemma 32.2 (degree of `Φ_{TU}`) | confirmed independently |
| Lemmas 32.A, 32.B | confirmed independently |
| Lemma 32.C (Gysin) | confirmed independently; the "delicate point" closed by a line (§1) |
| Prop. 32.4 (a)–(c) | confirmed independently: proof checked; exact with all parameters kept on every inversion-free arrow of sl_4 ω_2, D_4 ω_1; at parameters 1 on all of sl_5 ω_2, D_5 ω_1 and on a D_5 ω_5 sample with `NH_3` runs (640 arrows); hypotheses to be made explicit |
| Cor. 32.5, 32.6, the quoted examples | confirmed independently (parameters kept); wording "braid part" |
| Finding 32.3 / P32.4 (`α = Φ`, `λ = 1`) | confirmed independently (element level through klrw on samples of five cases incl. all inversion arrows of D_4 ω_1, sl_6 ω_2; operator level on all arrows of four cases); all 11 526 arrows of sl_6 ω_3 with the author's run only; `λ = 1` is observed, `λ ≠ 0` proved for inversion-free moves |
| Finding 32.7 | confirmed independently |
| Rule 32.8 (`D(T)` from the states) | confirmed independently: equals R31's `D(T)` at every type of the five all-whole cases and at all 463 / 930 covered types of sl_6 ω_3 / D_5 ω_5 |
| P32.2 (identity components suffice) | confirmed independently **with a certificate** at the same types, and injectivity of `Id` on `B_2(T,T)` at **every whole type** of sl_6 ω_3 (1003) and D_5 ω_5 (1554), complement neighbours included; not proved in general |
| Algorithm 32.9's exactness ("≥ |N(T)| points") | weaker than stated (needs the rank certificate) |
| §1 (ii) braid terms of the 2-cycles | confirmed, except "without dots": **wrong** (run-idempotent dots) |
| coefficient-2 example (§4(4)) | confirmed independently (as operators, and equal to R31's `D(T)`) |
| blind tests | sample runs and P32.4 on sl_6 ω_2 verifiably blind (commit 14:54:41); D_5 ω_1 / sl_6 ω_2 runs of P32.1–3, and P32.4 on D_5 ω_1, sl_5 ω_2: author's word only; samples described and reproducible, contain 3-runs and every move kind |
| scope numbers (463/1120, 930/1630; all types in the five all-whole cases) | confirmed; in the all-whole cases the *closed formula* covers all 2-cycles only at 34/34, 108/124, 133/143, 361/449, 490/561 types (sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2) |
| "combining with R31's certificate does not close the gap" | **wrong** (closes it in both cases, given off-diagonal relations and `[q³]C′`) |
| P32.3 failed | confirmed (explicit arrow §7) |
| P32.3′ failed on D_5 ω_5 (18 of 513) | confirmed independently (twice); moreover it **also fails on all of sl_6 ω_3** (8 arrows; held only on 32's sample), and the constant **depends on the choice of `s′`** at 48 / 176 arrows, so the prediction is ill-posed there |
| "constant ±1 in every case seen but not predicted" | confirmed (±1 at parameters 1; `−r_1r_2t_{12}t_{21}` with parameters in D_4 ω_1; existence provable; sign depends on `s′`) |
| §0 consequence for the resolution | **overstated** (repair R2) |

---------------------------------------------------------------------------------------------------------------------------

## 1. The proofs, line by line

Conventions checked against README / 01 Def. A.2 (and against klrw, §2.0): products left to right; dots of klrw elements
are those of the **left** state, placed before the word (`x_c_n` = n-th strand of colour `c` from the left); right action
`f·ψ_i = r_c∂_i f` (same colour, `∂_i = (1 − s_i)/(y_i − y_{i+1})`), `s_i f` (going up in `1 < 2 < … < W`),
`Q_{t_it_{i+1}}(y_i, y_{i+1})·s_i f` (going down, `Q` of the **target** pair); `Q_{ab}(u,v) = t_{ab}u + t_{ba}v`, red:
`u_k·(black variable)`. 32 uses exactly these (§3 "Tools", Lemma 32.B). The sign of `r` enters only through `r_c∂_i`;
`t_{cc′}` vs `t_{c′c}` and `r → −r` are detected by my validation controls (§2.0), so the conventions are pinned down.

**Lemma 32.0** — *correct* [proved]. Uses Lemma 26.2 (double cosets, `H_D ∈ 1 + q²ℕ[[q²]]`), the wholeness criterion in the
direction "`[q^0]G_ss = 1` ⇒ `δ(D) > 0` for `D ≠ S_s`" (no positivity needed: this is how whole states are certified), and
the parity Lemma 26.4 (`δ(D) ≡ deg ψ_id = 0`). `[q²]H_{S_s} = n − Σ_runs(k−1) = #runs` ✔. Two remarks: (i) it is a count of
`dim B_2(T,T)`; that the 2-cycles **span** `B_2(T,T)` is degree-2 generation (computed in 26/R26b; §4 below gives a
products-free certificate at every covered type). (ii) "The `#runs` part is spanned by `e_1(R)g_T`": there is no canonical
"part"; read it as "these `#runs` elements are independent (faithfulness) and lie in the identity-coset piece". The count
agrees with the rank of the stored 2-cycles (R31's data) at every type of the five all-whole cases and at every whole type
of sl_6 ω_3 and D_5 ω_5 [computed; `R32_rule.py`, logs `R32_logs/rule_*.log`, own code for the count]. (iii) It is a dimension
formula; the referee brief and STATUS row 32 call it "a basis indexed by the runs and the `δ = 2` cosets". A basis of that shape
exists in the cases checked — `e_1(R)g_T` and the push–pull element `Ψ_D = g_Tψ_{d_D}ψ_{w_D}g_T` of each `δ = 2` coset
(degree 2) — certified by identity components at every whole type of the five all-whole cases and at 200 random whole
types each of sl_6 ω_3 and D_5 ω_5 [computed; `R32_basis.py`, `R32_logs/basis*.log`], not proved.

**Lemma 32.1** — *correct, with two precisions*. (a) What is used is `[q^{≤0}]G_{s_Ts_U} = 0` for the pair. In the seven
cases this is a finite exact computation (26 §7.1 (F1), read off the series of Lemma 26.1 — no literature); for a general
minuscule pair it follows from positivity in *any* normalisation plus the symmetry `G_st = G_ts` (the argument of
Prop. 26.3), i.e. from 30 Thm 30.1(d′) (theorem modulo 30's literature) or Webster's positivity [lit]. 32's citation
"(F1) … for the computed families, 30 Thm 30.1(d′) in general" is right. (b) The proof shows
`#{D : δ(D) = 1} = [q^1]C′_{TU}`; "exactly one" needs `[q^1]C′_{TU} = 1`, i.e. (F5) of 26 §7.1, which is **computed** in the
seven cases and not known in general. The statement should say so (the same applies to Prop. 32.4(b)).
[computed, own code] Brute force over **all** colour-preserving bijections (`min_w deg ψ_w + N_s + N_t ≥ 1`, exactly one
coset — contingency matrix — whose maximal-degree member gives `δ = 1`) at every arrow pair of whole types of sl_4 ω_2,
D_4 ω_1, sl_5 ω_2, D_5 ω_1 (180 / 948 / 1126 / 4412; `R32_prop.py`, logs `R32_logs/prop_*.log`); the run-minimal
enumeration (own code) at every arrow between whole types of all seven cases (180, 948, 1126, 4412, 5766, 11 526, 19 384;
`R32_scope.py`, `R32_logs/scope.log`): always exactly one `δ = 1` coset and none with `δ ≤ 0`.

**Pieces and blocks** (§2, before the Definition) — *correct but unproved in the text*. "In each run of `s_U` the pieces
arrive as consecutive blocks, ordered as their source runs" needs one line: `d` is order-preserving on a source run `R` and
target runs are intervals, so the strands of `R` going to one target run form an interval of `R`; symmetrically for target
runs. (Prop. 32.4(a) uses this: "the strands of one piece are consecutive in `s` and in `t`".)

**Lemma 32.2** — *correct* [proved]: `δ = ess − 2ncc − f_T − f_U`, `ℓ(w^U) = f_U` (w^U inverts exactly the pairs of a
`U`-run from different blocks). Not said but true and useful: the inversions of `w^U` are not inversions of `d`, so
`ψ_dψ_{w^U}` is a reduced word of `w^U∘d`. [computed] degree right at every arrow checked (L2 in `R32_prop.py`).

**Lemma 32.A** — *correct*. ("c = 1": on `M_s` the factor acts by a constant `c`; `g² = g` gives `c ∈ {0,1}`; `c = 0` would
give `f·g = f·g·g = 0` for all `f`, contradicting faithfulness.) The hypothesis "each run factor of `g_s` is
`r^{−ℓ(w_0)}x^aψ_{w_0}`" holds for the stored idempotents by construction (26 §4; for `NH_3` runs "the first of six
normalisations"). [computed] the stored `g_T` act as the identity on `M_s` at every whole type of sl_4 ω_2, D_4 ω_1,
sl_5 ω_2, D_5 ω_1 (34 / 124 / 143 / 449; check LA in `R32_prop.py`).

**Lemma 32.B** — *correct* [proved]. My implementation of `A_d` (written from Def. A.2: one factor
`Q_{(s_q,s_p)}(y_{d(q)}, y_{d(p)})` per inverted pair `p < q` with `s_p > s_q` in the colour order) reproduces the operator
of the word of `d` in every inversion-free arrow tested (check (a), §2).

**Lemma 32.C** — *correct; the "delicate point" can be closed by a line* (no machine check needed). With the right action,
`f·ψ_{i_1}⋯ψ_{i_L} = r^L ∂_{i_L}⋯∂_{i_1}f = r^L∂_w f`, where `w = s_{i_L}∘⋯∘s_{i_1}` is the bijection of the diagram (strand
at `p` ends at `w(p)`) and `∂_{uv} = ∂_u∂_v` for `ℓ(uv) = ℓ(u) + ℓ(v)`. The block reversal is `w = w_0∘w_0^K` (first reverse
inside the blocks, then everything), the minimal element of `w_0S_K`; so `w_0 = w∘w_0^K` with lengths adding,
`∂_{w_0} = ∂_w∂_{w_0^K}`, and for `S_K`-invariant `h`: `∂_w h = ∂_w(h·∂_{w_0^K}y^{δ_K}) = ∂_{w_0}(h y^{δ_K}) =
Σ_{S_n/S_K} v(h/e_K)` by the classical identity (all `S_n` summed, so the action convention does not matter; `Δ = e_KΔ_K`
with every factor oriented `p < q`). For the inverse bijection (block reversal of the reversed composition) the same formula
holds with the reversed composition, which is what the author's negative control sees. The 32 text should replace "the
order of composition … is what the machine check confirms" by this argument. [computed] my checks (a), (b) exercise the
lemma on every merge of the cases run (blocks of sizes (1,1); and (1,2), (2,1), (1,1,1) in the D_5 ω_5 sample, §2.1).

**Proposition 32.4** — *correct* [proved], with the hypotheses made explicit:
* *Hypotheses.* `T, U` whole types with their stored whole states `s, t` and stored idempotents of Lemma 32.A's form;
  parameters non-zero in a field `κ ⊇ ℚ` (only used for `Q ≠ 0` in the non-vanishing); the move `d` (Lemma 32.1) without
  same-colour inversion; **for (b), (c) also `[q^1]C′_{TU} = [q^1]C′_{UT} = 1`** (one-dimensionality of `Hom¹`, (F5)).
  (a) does not need the arrow at all: it holds for any inversion-free run-minimal `d` between whole states.
* *"Identity component", exactly.* For `a ∈ g_TAg_T`, the operator of `a` on `Frac(M_s)` is uniquely
  `f ↦ Σ_{[σ]} c_σ·(f∘σ)`, the sum over cosets `σS_s` of substitutions of the variables (for `f ∈ M_s`, `f∘σ` depends only
  on `σS_s`); uniqueness is Artin's lemma for the distinct characters `f ↦ f∘σ` of the monoid `M_s∖0`. `Id(a) := c_{S_s}`.
  It depends on the chosen whole state `s = s_T` (it is a statement about the operator on `V_{s_T}`), not only on `T`;
  `D(T)` computed from it does not.
* (a) Each step checked: `f·g_T = f`; `f·ψ_d = A_d·f∘τ_d`, block-symmetric because pieces are intervals in `s` and `t` and
  are inverted with the same strands with the same bigons; Lemma 32.C run by run; `S_t`-symmetric output, so `g_U` acts
  trivially; non-vanishing by Artin's lemma (`v ≢ v′ mod S_K` give distinct embeddings because
  `τ_dS_sτ_d^{−1} ∩ S_t = S_K`). ✔
* (b) ✔ (composite of (a) for `d` and `d^{−1}`; `d^{−1}` is run-minimal for `D_{UT}` and inversion-free).
* (c) ✔ The `S_s`-coset of `τ_{d^{−1}}vτ_d` is trivial iff `v ∈ S_K`; all terms of `π^s_*` lie in `S_s`; `π^s_*` is
  `M_s`-linear; `A_{d^{−1}}·(A_d∘τ_{d^{−1}}) = E_{TU}`, `e_K∘τ_{d^{−1}} = e^U_K`. ✔
* The content of (c) without P32.4 is "up to the unknown non-zero scalar `λ_{TU}λ_{UT}`"; 32 says so.

**Corollary 32.5** — *correct* [proved]; "a run-symmetric polynomial of degree 2" means q-degree 2, i.e. a linear form in the
run sums (`deg_y = ess − f_T = 1 + f_U = 1`). The divided-difference form: correct, including the signs (`e^T_K` oriented
`p < q`; a strand can leave a run only at an end, since pieces are intervals). [computed, parameters kept; `R32_cor.py`,
log `R32_logs/cor.log`] every inversion-free arrow without merge is multiplication by `r^{f_T}π^s_*(E)` (124 in sl_4 ω_2,
554 in D_4 ω_1); the divided-difference form at all 30 / 152 one-strand-leaves arrows (left and right ends, `k = 2`); the
three quoted examples: types 0 → 8 `r_2u_2(t_{12}y_2 + t_{21}(y_3 + y_4))`, 3 → 23 `+r_2u_2²(y_2+y_3)`, 18 → 15
`−r_2u_2²(y_1+y_2)` ✔. (`k = 3` occurs only in the triple cases; covered there by (c), §2.1, D_5 ω_5 sample.)

**Corollary 32.6** — *correct* [proved]; "braid part in the exchange coset" should read "non-zero component on the
transposition `(a b)` of the operator" (that is what is proved). [computed] 56 / 258 merges of two singletons in sl_4 ω_2 /
D_4 ω_1, parameters kept: `Id = r_cE/(y_a − y_b)` and the `(a b)`-component non-zero in all.

**Finding 32.3 / P32.4, Finding 32.7** — computed statements; §§2–3.

**Rule 32.8** — the derivation is right: for whole `T` with whole neighbours, `D(T) = {μ : Σμ_Uλ_{TU}λ_{UT}O_{TU} = 0}`
by faithfulness, *given `Φ_{TU} ≠ 0` for every arrow at `T`* (proved for inversion-free moves, computed otherwise) and
`[q^1]C′ = 1`. "Identity components suffice" (P32.2) is computed in 32 — but it can be **certified type by type without
any KLRW product** (§4): `rank(Id_U evaluated at points) ≤ rank(Id) ≤ rank(2-cycles) ≤ dim B_2(T,T) = #runs + #{δ = 2}`
(Lemma 32.0), so equality of the two ends proves, at that type, that the 2-cycles span `B_2(T,T)`, that `Id` is injective
on it, and that `D(T)` is the kernel (exact arithmetic at integer points). This is stronger than 32's test, which compared
two evaluation ranks with each other (`32_locrule.py`: `rank(Id at points) == rank(full operators at the same points)`,
both lower bounds).

**Algorithm 32.9** — "computed exactly by evaluating the rational functions at `≥ |N(T)|` random integer points": not
right as stated; the kernel of an evaluation matrix is exact only once its rank reaches the known rank — use the
certificate above (`dim B_2(T,T)` from Lemma 32.0), with more points if needed.

**§1 (ii) of 32 (braid terms of the 2-cycles)** — [computed, own scan of R26b's products, `R32_cosets.py`, logs
`R32_logs/cosets*.log`, all whole types of all seven cases] every braid term lies in the identity coset or a `δ = 2` coset;
every `δ = 2` coset occurs at every whole type; each contributes exactly one basis braid ✔. But "**without dots**" is wrong
as stated: 0/15, 26/112, 24/134, 254/601, 284/788, 1244/2317, 2836/4065 of these cosets (sl_4 ω_2, D_4 ω_1, sl_5 ω_2,
D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5) carry a dot in klrw's basis — the dot of the run idempotent `g_T = r^{−1}x ψ` (e.g.
D_4 ω_1 type 1: `x_{1,1}ψ_3ψ_5ψ_6ψ_7ψ_6ψ_5`, 31's own example). Correct wording: "a single basis braid, which is
`g_T`'s run crossing and dot times the exchange braid". The classification of the `δ = 2` cosets (singletons in 1/2/3
colours; in sl_6 ω_3 / D_5 ω_5 also singleton–2-run exchanges, 300 / 469; up to 3 / 4 colours) is confirmed.

---------------------------------------------------------------------------------------------------------------------------

## 2. Prop. 32.4 by independent computation

### 2.0 Validation of my representation [computed; `R32_validate.py`, logs `R32_logs/validate_*.log`]

My operator of a klrw element (own code from Def. A.2) against R26b's klrw products (R26b's own product loop; rep arrows of
the stored complexes): `op(α_{TU}α_{UW}) = op(α_{TU}) then op(α_{UW})` exactly for random 2-paths: sl_4 ω_2 150/150 and
D_4 ω_1 150/150 **with all parameters kept**, D_5 ω_1 120/120, sl_6 ω_3 100/100 at parameters 1. Controls: 2× product
detected at every non-zero path; with parameters, a representation with `t_{ab} ↔ t_{ba}` exchanged detected at 36/137 and
35/138 paths, `r → −r` at 76/137 and 78/138. (My first version transported the dots of R26b's keys wrongly — 50/150
mismatches — found by this validation and fixed before anything else was run.)

### 2.1 Results [computed, exact; `R32_prop.py`, logs `R32_logs/prop_*.log`]

For every arrow pair: `Φ_{TU} = g_Tψ_dψ_{w^U}g_U` as an operator (own words, own `d`, `w^U`), and the closed formulas
(own implementation of `A_d`, `τ_d`, `π_*`, `E`, `e^U_K`):

| | sl_4 ω_2, parameters kept | D_4 ω_1, parameters kept | sl_5 ω_2 | D_5 ω_1 | D_5 ω_5: arrows into and out of 25 random whole types (seed 3232) |
|---|---|---|---|---|---|
| arrows (inversion-free / with inversion) | 180 / 0 | 924 / 24 | 1110 / 16 | 4274 / 138 | 640 / 94 |
| L1 (brute force), L2 (degree), LA (`g_T` = id on `M_s`) | all | all | all | all (4412; 449 types) | all (734; 349 types) |
| (a) operator of `Φ_{TU}` = `r^{f_U}π^t_*(A_d f∘τ_d)` | 180 | 924 | 1110 | 4274 | 640 |
| stored canonical arrow = `λ·Φ_{TU}`, `λ` | 1 (180) | 1 (948) | 1 (1126) | 1 (4412) | 1 (734) |
| (b) operator of `Φ_{TU}Φ_{UT}` = closed formula | 180 | 924 | 1110 | 4274 | 640 |
| (c) `Id(Φ_{TU}Φ_{UT}) = r^{f_T+f_U}π^s_*(E/e^U_K)` (zero) | 180 (4) | 924 (15) | 1110 (4) | 4274 (55) | 640 (2) |
| `Φ_{TU} ≠ 0` | 180 | 948 | 1126 | 4412 | 734 |
| `Φ` independent of the reduced word of `d` (second word: strands inserted from the right) | 48 (inv-free) | 333 + **16 inversion arrows** | 463 + **10 inversion arrows** | 1701 + **92 inversion arrows** | 410 + **74 inversion arrows** |
| stored 2-cycle (R26b) = κ·`Φ_{TU}Φ_{UT}` | all, κ = ±monomial | all, κ = (±1, ±2, ±½)·monomial (the rep-arrow scalars of R31 §1.2) | all, κ = ±1 | all 4412, κ ∈ {±1, ±2, ½} (rep scalars) | all 734, κ ∈ {±1, ±2} |

So Prop. 32.4 (a)–(c) is confirmed with `r, t, u` kept symbolic in sl_4 ω_2 and D_4 ω_1 (the powers of `r` — one per pair
counted in `f_T`, `f_U` — the `t_{cc′}` vs `t_{c′c}` placement and `u_k` are tested), on every move type that occurs there
(split, neutral, merge, split+merge; red crossings; runs of length 2); and at parameters 1 on all arrows of sl_5 ω_2 and
D_5 ω_1 (the latter a test case for the author), and on the arrows into and out of 25 random whole types of D_5 ω_5
(`R32_logs/prop_D5_w5_sample25_both.log`; overlap with 32's sample: 1 type), which contain `NH_3` runs: among the 369
out-arrows, 31 inversion-free ones split a 3-run and 42 merge into one (`R32_sample2.py`, `R32_logs/sample2_D5_w5_25.log`),
so Lemma 32.C with blocks (1,2), (2,1), (1,1,1) and the divided-difference corollary with `k = 3` are exercised. (A first
run with the out-arrows only had complete 2-cycles at 2 pairs — a sampling slip of mine, `prop_D5_w5_sample25.log`; the
run with `--both` is the one reported. A 120-type run was stopped by me as redundant, `prop_D5_w5_sample.log`.)
**Near the boundary of the hypothesis**: at arrows with one same-colour inversion the closed formula is wrong (32 says so;
my control (n2) in §4 detects it at 12 / 8 / 82 / 62 of 16 / 10 / 88 / 71 types), while `Φ_{TU} ≠ 0` and `α = Φ` still
hold (§3) and, in all 192 inversion arrows tested (16 + 10 + 92 + 74 with a second reduced word), `Φ_{TU}` does not depend on
the reduced word of `d` — a fact 32 does not
state (its definition fixes bubble sort).

---------------------------------------------------------------------------------------------------------------------------

## 3. P32.4: "the canonical arrow equals `Φ_{TU}`, scalar 1"

*Is "scalar 1" meaningful?* Yes, as a statement about two fixed elements: the canonical arrow is `g_Tψ_wg_U` with `ψ_w`
the first klrw basis braid (coefficient 1) in degree `1 + o_T − o_U` with non-zero sandwich, and `Φ_{TU}` is a product of
generators between the same stored idempotents. Its value depends on klrw's conventions (canonical reduced words, the
ordering "first") and on the stored `g_T`; it has no invariant meaning beyond that. What is **proved** is `α_{TU} = λΦ_{TU}`
with `λ ≠ 0` for inversion-free moves (one-dimensionality + `Φ ≠ 0`); `λ = 1` is **observed**. For the resolution only
`Φ_{TU} ≠ 0` matters (any non-zero element of the line is an arrow); `λ = 1` matters only for comparing with stored data.

*Checks.*
* **Element level, klrw products, no polynomial representation** [computed; `R32_klrw_lambda.py`, logs
  `R32_logs/klrw_lambda_*.log`; R26b's Laurent wrapper over `alg.py`; one generator at a time]: `Φ_{TU}` computed in `A`
  over `ℚ[params^{±1}]` **equals the stored canonical arrow exactly** for: sl_4 ω_2 30/30; D_4 ω_1 84/84 (all 24 inversion
  arrows); sl_6 ω_2 120/120 (80 inversion arrows: 67 with `ncc = 1`, 13 with `ncc = 2`) and a second run 176/176 (all
  116 inversion arrows); sl_6 ω_3 120/120 (80 inversion); D_5 ω_5 120/120 (80 inversion; the 40 others drawn from **all**
  whole arrows, i.e. mostly outside 32's sample). Control: `Φ` with `ψ_{w^U}` omitted differs from the canonical arrow at
  18/18, 40/40, 40/40, 40/40 arrows with a merge.
* **Operator level, own code**: all arrows of sl_4 ω_2, D_4 ω_1 (parameters kept), sl_5 ω_2: `λ = 1` at 180, 948, 1126
  (incl. 24, 16 inversion arrows); D_5 ω_1: `λ = 1` at all 4412 (138 inversion arrows); D_5 ω_5: all 734 arrows into and
  out of 25 random whole types (94 inversion arrows).
* **The author's full sl_6 ω_3 run** (the job running at my start; `32_logs/phirule_A5_w3.log`, finished 15:57):
  `Φ ≠ 0`, degree right, stored arrow `= 1·Φ` for **all 11 526** arrows between whole types (648 with inversions). So
  P32.4(a) holds on all whole arrows of sl_6 ω_3 (author's code; my element-level sample agrees). The author added this
  to 32 §5 after the hand-back (commit `5224d75`); §0 and §7 still speak of the sample.
* Blind status: P32.4 is recorded in commit `8bb96b7` (14:54:41); the sl_6 ω_2 run started 14:54:31 and its log in that
  commit has only the header, so sl_6 ω_2 is a verifiable blind test; the sl_6 ω_3 / D_5 ω_5 samples (15:26, 14:57) too;
  D_5 ω_1 (run 14:39–14:47) and sl_5 ω_2 (started 14:35:56, prediction "14:35:51") are the author's word only (§5).

---------------------------------------------------------------------------------------------------------------------------

## 4. Rule 32.8 and P32.2 ("identity components suffice") [computed; `R32_rule.py`, logs `R32_logs/rule_*.log`]

*What 32's rank test is.* `32_locrule.py` evaluates the identity components and the full operators of the **stored**
2-cycles at `3|N(T)| + 6` random integer points in `[−10⁶, 10⁶]`, exact over ℚ, and compares the two ranks. Both are lower
bounds of true ranks, so equality is strong evidence but not a certificate; there is no negative control for it in 32.

*A bug of mine, found and fixed (17:58).* My first evaluation of the rational functions at integer points truncated
`numerator(p)` with `int()`; a numerator of a fraction-field element can have non-integral rational coefficients (this
happens for the stored 2-cycles through complements, whose rep arrows carry scalars ½, 2), so values could be wrong. It
showed up as an impossible rank (7 > dim B_2 = 6) at one whole type of D_5 ω_5 with a complement neighbour (`T = 312`), at
which R31's relations were satisfied exactly by my operators. Fixed (`R32_lib.qev`); **every evaluation-based run
(`R32_rule.py`, `R32_basis.py`) was redone**; the first runs are kept in `R32_logs/superseded_int_eval/`. The numbers
below are from the reruns.

*My recomputation.* At every covered type: `Id_U` from the closed formula (own code) for inversion-free arrows and from my
own operator of `Φ_{TU}Φ_{UT}` for inversion arrows (no stored 2-cycle used); evaluation at `|N(T)| + 8` random integer
points (exact, poles avoided); the certificate `rank = dim B_2(T,T)` with `dim B_2(T,T)` from Lemma 32.0 (own count);
the kernel compared with R31's `D(T)` (from R26b's products; canonical normalisation).

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 (covered) | D_5 ω_5 (covered) |
|---|---|---|---|---|---|---|---|
| covered types (all) | 34 | 124 | 143 | 449 | 561 | 463 of 1120 | 930 of 1630 |
| … with an inversion arrow | 0 | 16 | 10 | 88 | 71 | 108 | 344 |
| certificate `rank(Id) = dim B_2(T,T)` | 34 | 124 | 143 | 449 | 561 | 463 | 930 |
| `D_rule(T) = D_R31(T)` | 34 | 124 | 143 | 449 | 561 | 463 | 930 |
| control (n1) one 2-cycle's sign flipped: detected | 28/28 | 116/116 | 133/133 | 439/439 | 546/546 | 463/463 | 919/924 |
| control (n2) closed formula used at an inversion arrow: detected | — | 12/16 | 8/10 | 82/88 | 62/71 | 90/108 | 313/344 |
| whole types with complement neighbours: `rank(Id of all 2-cycles) = dim B_2(T,T)` (2-cycles through complements from R26b's products) | — | — | — | — | — | 540/540 | 624/624 |

(n1) is applied at every type with `D(T) ≠ 0`; its 5 non-detections in D_5 ω_5 are exactly the types where the flipped
2-cycle is a zero 2-cycle (`e_U ∈ D(T)`, invariant under the sign change; checked against R31's `D(T)`). (n2) is not
detected where the replaced 2-cycle is not in the support of `D(T)` (then any independent replacement leaves the kernel
unchanged) — limitations of the controls, not of the rule.

So, at every type of the five all-whole cases and at every covered type of sl_6 ω_3 (463, of which 108 with inversion
arrows) and of D_5 ω_5 (930, of which 344 with inversion arrows; `NH_3` runs included), **`D(T)` from the states alone
equals the stored `D(T)`**, and P32.2 holds there **with a
certificate** (not only by a random-point rank comparison). Moreover at **all 1003 whole types of sl_6 ω_3** — including
the 540 with a complement neighbour, whose 2-cycles through complements I read from R26b's products — the identity
components of all 2-cycles have rank `dim B_2(T,T)`: `Id` is injective on `B_2(T,T)` at every whole type there (32 tested
150 types, 86 of them only partially); the same at **all 1554 whole types of D_5 ω_5** (624 with a complement neighbour)
(D_5 ω_5 run in three type ranges, logs `R32_logs/rule_D5_w5_wholeall_{0_520,520_1040,1040_1630}.log`).

*A proof of P32.2?* Not found. A route that looks workable: write `b ∈ B_2(T,T)` as `p(y)g_T + Σ_D β_D b_D` over the
`δ = 2` cosets (one-dimensional each, Lemma 32.0); `Id(b_D)` should have simple poles exactly along the divisors
`y_a = y_b` of the strands exchanged by `D` (from the same-colour crossings' Demazure terms); taking iterated residues
along the divisors of a `D` with `β_D ≠ 0` and maximal set of exchanged pairs isolates `β_D`. What is missing is the
non-vanishing of that residue (a bigon computation per coset kind). Not needed in the computed cases (certificate).

---------------------------------------------------------------------------------------------------------------------------

## 5. The blind tests: time stamps, samples

*Time stamps.* The first commit containing 32 is `8bb96b7` (2026-12-01 14:54:41); it already contains P32.1–P32.4 and
P32.3′ with the stated times, the sampling code of `32_locrule.py` (`random.seed(32)`), and `32_logs/locrule_A5_w3_sample.log`
with only its header line. Hence:
* **verifiably blind** (outcome after the commit): P32.1, P32.2, P32.3′ on the sl_6 ω_3 sample (finished 14:55:37) and on
  the D_5 ω_5 sample (started 14:55:40); P32.4 on sl_6 ω_2 (14:54:31–15:13, committed log = header only), on both samples
  (14:57, 15:26) and on all of sl_6 ω_3 (finished 15:57); the D_5 ω_5 inversion run (15:28).
* **author's word only** (outcome before any commit; the stated `date` calls are not on record): P32.1–P32.3 on D_5 ω_1
  (14:29–14:43) and sl_6 ω_2 (14:43–14:50); P32.4 on D_5 ω_1 (14:39–14:47) and sl_5 ω_2 (prediction "14:35:51", run start
  14:35:56); P32.3′ on sl_6 ω_2 (inversions run 14:49:56). The file times of `32_data/locrule_*` (finding cases 14:20–14:23)
  are consistent with the narrative. Unlike 31's D_5 ω_5 "blind test" (R31 §1.3), nothing here contradicts the stated times.
* `32_phirule.py` as committed at 14:54:41 had no `--sample` option; it was added at 14:57 (file time), reusing the same
  seed. Harmless (same sample), but the sample runs of P32.4 used code edited after the record.
* sl_5 ω_2 is listed as a test case in P32.4 and as a finding case in Finding 32.3 / §0. Pick one (it was run 5 s after the
  recorded time).

*Samples* [computed; `R32_sample.py`, log `R32_logs/sample.log`]. Described (seed 32, `random.sample(list(range(nW)), 150)`
over the whole types `0…nW−1`) and reproducible: I regenerate the same 150 types (sl_6 ω_3 begins 0, 1, 6, 9, 20, …).
Contents of the samples: sl_6 ω_3 — 26 of the 150 types have a run of length 3 (147 of all 1003); 383 arrows touch a
3-run, 187 split one, 171 merge into one; merges 574, splits 523, split+merge 286, neutral 295; inversion arrows 90 + 8
(`ncc = 1, 2`); 171 arrows to complements; 64 covered types. D_5 ω_5 — 28 types with a 3-run (315 of 1554); 484 arrows
touch a 3-run, 203 split one, 226 merge into one; merges 730, splits 563, split+merge 417, neutral 237; inversion arrows
132 + 14; 87 to complements; 95 covered. So
the samples do include 3-runs and every kind of move; but **P32.2 was tested at only 64 resp. 95 types with all
neighbours whole** (the other 86 / 55 only on part of the 2-cycles), which 32 §5 says, while §0 ("identity components of
full rank at all 150 types") does not.

---------------------------------------------------------------------------------------------------------------------------

## 6. Scope [computed; `R32_scope.py`, log `R32_logs/scope.log`]

* sl_6 ω_3: 1120 types = 1003 whole + 117 complements; **covered 463**; uncovered 657 = 117 complements + 540 whole types
  with a complement neighbour ✔ (32: 463 of 1120). D_5 ω_5: 1630 = 1554 + 76; **covered 930**; uncovered 700 = 76 + 624 ✔.
* In the five all-whole cases the rule covers **every type**, but the *closed formula* (Prop. 32.4, proved) covers every
  2-cycle only at the types without inversion arrows: sl_4 ω_2 34/34, D_4 ω_1 108/124, sl_5 ω_2 133/143, D_5 ω_1 361/449,
  sl_6 ω_2 490/561; at the others one 2-cycle or more is the operator `Φ_{TU}Φ_{UT}` (computable, but with `Φ ≠ 0` only
  computed). In the triple cases: 355 of the 463 / 586 of the 930 covered types are inversion-free. Inversion arrows between
  whole types: 0, 24, 16, 138, 116, 648, 1194; with an inversion-free alternative state of `U`: 0, 12, 8, 69, 58, 228, 513
  (sl_6 ω_3: 48 and D_5 ω_5: 152 + 24 of them have **two or three** such states).
* **"Combining the rule with R31's certificate does not close the gap" — wrong** [computed; `R32_combo.py`, logs
  `R32_logs/combo_*.log`]. The true fact (every uncovered type has an uncovered neighbour: 0 exceptions in both cases,
  confirmed) does not imply it. At a pair `(T, W)`, `T ≠ W`, the only diagonal rows are `D(T)⊗α_{TW}` and `α_{TW}⊗D(W)`,
  so R31's `Z_W` needs only `D(W)` (plus the off-diagonal relations), and the certificate at `T` can use just the pairs
  whose other end is already known. Starting from the covered types (Rule 32.8) and the types with `D(T) = 0`, and
  propagating R31's certificate (either form) through the pairs with known other end: **sl_6 ω_3 — all 1120 types in 3
  rounds (455 + 181 + 1 newly certified); D_5 ω_5 — all 1630 types in 2 rounds (583 + 107)**, complements included.
  (517 of the 657 resp. 617 of the 700 uncovered types have at least one covered neighbour; 20 resp. 16 types have
  `D(T) = 0`.) Control: without Rule 32.8 (only the `D(T) = 0` types known) the propagation does not start (0 types) in
  either case. So,
  **given the off-diagonal relations and `[q³]C′`, Rule 32.8 + R31's linear certificate determine every diagonal relation
  space of sl_6 ω_3 and D_5 ω_5.** Caveats: which `Z_W` lie in `D(T)` is read off `[q³]C′` by R31's formula (I decided it
  with the true `D(T)`, which is equivalent); the off-diagonal relations are taken from the data — in a products-free
  pipeline they come from Conj. 31.3 (shapes) and their signs from Rule G, which itself needs the diagonal relations, so
  the remaining question is whether signs and the uncovered diagonal relations can be propagated jointly. That is a
  sharper and more hopeful statement than 32's.

---------------------------------------------------------------------------------------------------------------------------

## 7. The failures (P32.3, P32.3′) [computed; `R32_inv.py`, logs `R32_logs/inv_*.log`]

*The constant exists* [proved, not stated as such in 32]: if `s′` is a whole state of the class of `U` with an
inversion-free move, `Hom¹(P′_T, P′_{s′})` is one-dimensional and `P′_{s′} ≅ P′_U`, so `Φ_{Ts′}Φ_{s′T} = μ·α_{TU}α_{UT}`
with `μ ≠ 0` (both `Φ`'s non-zero by Prop. 32.4(a)); `κ = Id(c_{TU})/LR(s_T, s′)` is that constant. Its value depends on
the normalisations (`g_{s′}`, the words), so there is no a-priori reason for a sign rule; at parameters kept it is `±` a
Laurent monomial — confirmed: `−r_1r_2t_{12}t_{21}` at all 12 such arrows of D_4 ω_1 (`R32_inv.py D4_w1 --params`, log
`R32_logs/inv_D4_w1_params.log`), as 32 says.

*P32.3 fails* — explicit arrow (D_5 ω_1, parameters 1, own code): `T = 395`, `s_T = 3 2 1 W1 W1 1 2 3 4 5`, `U = 25`,
`s_U = W1 W1 1 2 3 3 2 1 4 5`, `d = [4,6,7,0,1,2,3,5,8,9]` with two same-colour inversions; the alternative whole state
`s′ = W1 W1 3 2 1 1 2 3 4 5`; `Id(Φ_{TU}Φ_{UT}) = y_2²/(y_2 − y_5)` and `LR(s_T, s′) = y_2²/(y_2 − y_5)`, so `κ = +1`, not the
predicted `−1`. Counts reproduced: `κ = −1` at all 57 arrows with `ncc = 1`, `+1` at all 12 with `ncc = 2` (with one
alternative state each). One `ncc = 1` example: `T = 330` (`2 1 W1 W1 1 2 3 3 4 5`) → `U = 20` (`W1 W1 1 2 2 1 3 3 4 5`),
`s′ = W1 W1 2 1 1 2 3 3 4 5`: `Id = −y_1²/(y_1 − y_4)`, `LR = y_1²/(y_1 − y_4)`, `κ = −1`.

*P32.3′ — all arrows, every alternative state* [computed twice, independently of each other: `R32_inv.py` with my own
operators of `Φ_{TU}Φ_{UT}` (no stored product), and `R32_inv2.py` with R26b's stored 2-cycles divided by R31's
rep/canonical scalars; identical counts in D_5 ω_5 and sl_6 ω_3; logs `R32_logs/inv_{D5_w5,A5_w3}.log`,
`inv2_{A5_w2,A5_w3,D5_w5}.log`]. `κ(s′)` for every
inversion-free whole state `s′` of the class of `U`:

| | arrows with an alternative | `ncc = 1`, one alternative: `κ = −1` / `+1` | `ncc = 1`, 2 or 3 alternatives: `κ` depends on `s′` | `ncc = 2`: `κ = +1` |
|---|---|---|---|---|
| sl_6 ω_2 | 58 | 50 / 0 | — | 8 |
| sl_6 ω_3 (all, not only 32's sample) | 228 | 156 / **8** | **48 of 48** (one `s′` gives −1, the other +1) | 16 |
| D_5 ω_5 | 513 | 214 / **18** | **176 of 176** (152 with 2, 24 with 3 alternatives) | 105 |

So: (i) 32's count "18 of 513 in D_5 ω_5" is reproduced (with the first alternative of the iso list, which gives −1 at all
176 multi-alternative arrows, the failures are exactly the 18 with a unique alternative); (ii) **P32.3′ also fails on
sl_6 ω_3** as a whole (8 arrows; 32 tested only its sample, where it held) — e.g. `T = 455` (`1 3 2 2 4 3 W3 W3 3 4 5`) →
`U = 374` (`1 2 3 3 2 4 4 3 W3 W3 5`), `ncc = 1`, unique `s′ = 1 3 2 2 4 3 3 W3 W3 4 5`, `Id(c_{TU}) = y_8²/(y_5 − y_8) =
LR(s_T, s′)`, `κ = +1` (predicted −1); (iii) **the constant is not a function of the arrow**: at every arrow with two or
three alternatives the alternatives give different signs — e.g. D_5 ω_5 `T = 60` (`1 2 3 4 4 3 2 5 5 W5 W4 3`) → `U = 89`
(`1 2 4 3 5 5 W5 3 2 4 W4 3`), `Id = y_2 + y_5 + y_7 + y_8`; `s′ = 1 2 4 5 3 3 2 4 5 W5 W4 3` gives `κ = −1`,
`s′ = 1 2 5 3 4 4 3 2 5 W5 W4 3` gives `κ = +1`. P32.3/P32.3′ ("the class of `U` contains a whole state `s′` … LR with
`s′` holds with `κ = …`") are therefore ill-posed at those arrows, and false at the unique-alternative arrows listed.
32's explicit D_5 ω_5 failure (`131 → 44`, unique alternative) is confirmed: `Id = LR = (y_7+y_9)(y_6+y_9)/(y_5 − y_9)`,
`κ = +1`. 32's conclusion "the constant is ±1 in every case seen but not predicted" stands, and should add that it
depends on `s′` (it is `1/μ(s′)` with `Φ_{Ts′}Φ_{s′T} = μ(s′)c_{TU}`, and `μ(s′)` is not normalised by anything).

---------------------------------------------------------------------------------------------------------------------------

## 8. The coefficient-2 example [computed; `R32_two.py`, log `R32_logs/two_D4_w1.log`]

D_4 ω_1, `T = 1` (`W1 W1 1 1 2 3 4 2`), neighbours 0, 2, 3, 4, 6, 21, 56, all with `λ = 1`, no inversion. Own operators of
`Φ_{TU}Φ_{UT}`: the four merges 0, 2, 3, 4 have `Id = N_U/(y_4 − y_7)` with `N_0 = (y_6+y_7)(y_5+y_7)`,
`N_2 = (y_6+y_7)(y_4+y_5)`, `N_3 = (y_4+y_6)(y_4+y_5)`, `N_4 = (y_5+y_7)(y_4+y_6)`, and one further component (the exchange
`(4 7)`); `N_0 − N_2 + N_3 − N_4 = (y_4 − y_7)²`, and `c_0 − c_2 + c_3 − c_4` is the operator `y_4 − y_7` (the `(4 7)`
components cancel); `c_6 = −(y_2+y_3+y_4+y_7)`, `c_21 = y_4`, `c_56 = y_2 + y_3`, pure dots. The relation
`c_0 − c_2 + c_3 − c_4 − c_6 − 2c_{21} − c_{56} = 0` holds **as operators** (not only identity components) and is exactly
R31's `D(T)` (one row, coefficients `1, −1, 1, −1, −1, −2, −1`). Control: with coefficient 1 at `c_{21}` the sum is non-zero.
✔ The explanation in 32 §4(4) is correct.

---------------------------------------------------------------------------------------------------------------------------

## Errors, ranked

1. **§0 and §6(iv): "combining [Rule 32.8] with R31's certificate does not close the gap … the uncovered region would have
   to be solved simultaneously" — wrong.** The fact quoted (every uncovered type has an uncovered neighbour) is true but
   irrelevant: R31's `Z_W` at a pair `(T, W)` involves only `D(W)` besides off-diagonal relations, so the certificate
   propagates from the covered types. Given the off-diagonal relations and `[q³]C′`, it reaches **all 1120 types of
   sl_6 ω_3 (3 rounds) and all 1630 of D_5 ω_5 (2 rounds)**; without the rule it does not start (§6). This reverses the
   front's conclusion about what is missing in the triple-colour cases: not the diagonal relations, but the off-diagonal
   relations (signs) at and near the complements.
2. **§0 "What this means for the resolution" overstates.** "The diagonal relations were the missing piece; … now
   computable without any KLRW product, and the arrows … need no search": (i) at inversion arrows (1.4–3.1 % of arrows,
   10–20 % of types in the all-whole cases, 37 % of the covered types of D_5 ω_5) the rule *is* the computation of
   `Φ_{TU}Φ_{UT}` in the faithful representation, i.e. a product, and `Φ_{TU} ≠ 0` there is only computed; (ii) the chain
   "Conj. 31.3 + Rule G + Rule 32.8 ⇒ B from the states and `C′` mod `q³`" is conjectural (31.3 and Rule G are computed
   rules) and complete only in the five all-whole cases, which are already computed; (iii) mixing Rule 32.8 (Φ
   normalisation) with Rule G (canonical normalisation) needs `λ = 1`, which is computed, not proved. Corrected wording in
   the repair list.
3. **P32.2 / Algorithm 32.9: the exactness claim is not justified as written, but it can be certified.** 32's test
   compares two random-point ranks; "evaluating at `≥ |N(T)|` random integer points" does not make a kernel exact. The
   certificate `rank(Id at points) = dim B_2(T,T)` (Lemma 32.0) does — and it holds at every type of the five all-whole
   cases and at all covered types of sl_6 ω_3 and D_5 ω_5 (§4). With it, P32.2 at those types is a theorem
   modulo exact arithmetic (no klrw product), and degree-2 generation at `(T,T)` follows.
4. **Unstated hypothesis `[q^1]C′_{TU} = 1`** in Lemma 32.1 ("exactly one") and Prop. 32.4(b), (c) (one-dimensionality).
   It is (F5), computed in the seven cases, not known in general. The general statement is `#{δ = 1 cosets} = [q^1]C′_{TU}`.
5. **Lemma 32.0 is a dimension count, not a basis.** The referee brief and STATUS row 32 call it "a basis of `B_2(T,T)` indexed
   by the runs and the `δ = 2` double cosets (proved)". 32's text states only the dimension. An explicit basis does exist in
   the cases I checked: `{e_1(R)g_T} ∪ {Ψ_D = g_Tψ_{d_D}ψ_{w_D}g_T : δ(D) = 2}` (the push–pull element of each coset), certified
   by identity components (rank of the identity components at points = `#runs + #{δ = 2}`) at every whole type of
   sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 (34, 124, 143, 449, 561) and at 200 random whole types each of sl_6 ω_3
   and D_5 ω_5 (`R32_basis.py`, `R32_logs/basis*.log`); every `Ψ_D` has element degree 2 — not proved in general.
6. **§1 (ii) "each [δ = 2 coset] contributes a single basis braid without dots" — the "without dots" is wrong** in all
   cases with runs (26/112 … 2836/4065 cosets carry the run idempotent's dot); harmless, but the sentence is false as
   written.
7. **Blind-test record.** D_5 ω_1 and sl_6 ω_2 (P32.1–P32.3, P32.3′ on sl_6 ω_2, P32.4 on D_5 ω_1, sl_5 ω_2) are blind by
   the author's word only; the first commit with the predictions (14:54:41) postdates them. The sample runs and P32.4 on
   sl_6 ω_2 are verifiably blind. sl_5 ω_2 is both a finding case (Finding 32.3, §0) and a test case (P32.4). The `--sample`
   option of `32_phirule.py` was added after the record (same seed; harmless).
8. **Partly updated:** P32.4 holds on **all** 11 526 arrows between whole types of sl_6 ω_3 (the author's own run,
   finished 15:57). The author entered this in §5 (commit `5224d75`, 15:57:56), but §0 (item 1, "sampled arrows of
   sl_6 ω_3"), §7 ("on the arrows out of 150 sampled whole types of sl_6 ω_3") and the outcome list still say "sample".
9. **Smaller overstatements in §0/§4:** the §0 formula `Id(α_{TU}α_{UT}) = r^{f_T+f_U}π^T_*(E/e^U_K)` omits `λλ′` (true
   with the canonical arrows only because `λ = 1` is computed); "merges give poles … braid parts (Cor. 32.6)" — Cor. 32.6
   is the merge of two singletons, and 32's own §4(2) lists 24 + 24 merges without braid part; "Braid parts come only from
   merges (Cor. 32.5, proved)" — proved for inversion-free arrows only; "explains 31's observations: the run-symmetric
   dots in the span" — explained is only that split/neutral moves give dots, the spanning is 31's computation (32 §4(1)
   says this correctly, §0 does not); "identity components of full rank at all 150 types" — at 64 / 95 of them on all
   2-cycles, at the others only on the whole-neighbour ones; Cor. 32.6 "braid part" should be "non-zero `(a b)`-component".
10. **Missing lines in proofs** (no error): pieces are intervals (used in Prop. 32.4(a)); the orientation argument closing
   Lemma 32.C (§1); `ψ_dψ_{w^U}` is reduced.
11. **P32.3′ is reported as holding on sl_6 ω_3 — it fails there too** (8 arrows with a unique alternative state, outside
   32's sample), and the constant depends on the alternative state at 48 (sl_6 ω_3) / 176 (D_5 ω_5) arrows (§7). 32's
   "failed on D_5 ω_5 (18 of 513)" is right; "held on the sl_6 ω_3 sample" is right but only for the sample; §7's "is
   `(−1)^{ncc}` in all cases of … and the sl_6 ω_3 sample" must not be read as covering sl_6 ω_3.

## Repair list for 32

R1. §0 bullet "Relation to the referee's report on 31" and §6(iv) "Does the combination close the gap?": replace by: "Yes,
    given the off-diagonal relations and `[q³]C′`: R31's certificate at `T` needs, at a pair `(T, W)`, only `D(W)` among the
    diagonal relations; propagated from the covered types it reaches all types of sl_6 ω_3 (3 rounds) and D_5 ω_5 (2 rounds)
    (R32 §6); without Rule 32.8 it does not start. What remains open for the triple-colour cases is the off-diagonal
    relations (their signs) near the complements, not the diagonal ones." Same in STATUS row 32 ("combining with R31's
    linear certificate does not close the gap" → the above).
R2. §0 "What this means for the resolution": replace by: "Nothing new is computed for any cup. In the five all-whole cases
    (already computed) the rule reproduces every `D(T)` from the states (certified per type, R32 §4); there Conj. 31.3 +
    Rule G + Rule 32.8 would describe `B` from the states and `C′` mod `q³` — conjecturally. In sl_6 ω_3 / D_5 ω_5 the rule
    gives `D(T)` at 463 / 930 types, and with the off-diagonal relations and `[q³]C′` all others (R1). The rule needs no KLRW
    product at inversion-free arrows; at inversion arrows it needs `Φ_{TU}Φ_{UT}` computed in the polynomial representation
    and `Φ_{TU} ≠ 0`, which is computed only. The first case where it could give something new is D_6 ω_1 (all types whole);
    not attempted."
R3. Rule 32.8 / Algorithm 32.9 / P32.2: add the certificate "`rank(Id_U(p_i)) = #runs(s_T) + #{δ = 2}` ⇒ the 2-cycles span
    `B_2(T,T)`, `Id` is injective on it and `D(T)` is the kernel", and replace "at `≥ |N(T)|` random integer points" by "at
    points until this rank is reached". Report P32.2 as certified at every type of the five all-whole cases and at every
    covered type of sl_6 ω_3 and D_5 ω_5 (R32 §4).
R4. Lemma 32.1 and Prop. 32.4: add the hypothesis `[q^1]C′_{TU} = 1` ((F5), computed in the seven cases); state Lemma 32.1
    in general as `#{D : δ(D) = 1} = [q^1]C′_{TU}`, none with `δ ≤ 0`. Add to §7 "Proved (standing facts …)" the item (F5).
R5. Lemma 32.0: keep it as a dimension formula; delete "basis" wherever the RESUME/STATUS says so, or add the explicit
    candidate basis `{e_1(R)g_T} ∪ {g_Tψ_{d_D}ψ_{w_D}g_T}` as a computed statement (R32 §1, item 5 of the errors).
R6. §1 (ii): "a single basis braid without dots" → "a single basis braid (the run idempotent's crossing and dot times the
    exchange braid)".
R7. Lemma 32.C: replace "The order of composition in this argument is the delicate point …" by the orientation argument of
    R32 §1 (`f·ψ_w = r^{ℓ(w)}∂_w f` with `w` the diagram's bijection; `w = w_0∘w_0^K` minimal in `w_0S_K`). Add the one-line
    proof that pieces are intervals before Prop. 32.4, and that `ψ_dψ_{w^U}` is reduced.
R8. Prop. 32.4: list the hypotheses as in R32 §1 and define "identity component" with the coset decomposition and Artin's
    lemma; note that (a) needs neither the arrow nor `[q^1]C′ = 1`.
R9. §0 and §7: carry over the full sl_6 ω_3 result of `32_phirule.py` already entered in §5 (11 526 arrows, 648 with
    inversions, `λ = 1`, `Φ ≠ 0`);
    mark D_5 ω_1 / sl_6 ω_2 (P32.1–P32.3), D_5 ω_1 / sl_5 ω_2 (P32.4) and sl_6 ω_2 (P32.3′) as "blind by the author's word",
    the others as verifiable against commit `8bb96b7`; make sl_5 ω_2 a finding case for P32.4.
R10. §0 smaller items (Errors 9): put `λ_{TU}λ_{UT}` into the §0 formula; restrict "merges give braid parts" and "braid
    parts only from merges" as said; "explains" → "is consistent with"; "full rank at all 150 types" → "at the 64 / 95
    sampled types with whole neighbours (all 2-cycles), at the others on the 2-cycles through whole neighbours"; Cor. 32.6
    "braid part" → "non-zero component on `(a b)`".
R11. §3 Finding 32.7 / §7: state that `Φ_{TU}` did not depend on the reduced word of `d` at the inversion arrows tested
    (R32 §2.1) or keep bubble sort as part of the definition explicitly.
R12. §5 / §7 on P32.3′: say that `κ` depends on the choice of `s′` (48 / 176 arrows of sl_6 ω_3 / D_5 ω_5), that P32.3′
    fails on all of sl_6 ω_3 (8 arrows, R32 §7), and state that the constant
    exists by one-dimensionality (R32 §7).

## What I verified independently, what I could not check

*Independently (own code, own conventions from 01 Def. A.2, validated against klrw):* all proofs of §§1–3 of 32 line by
line; Lemma 32.1's conclusion at every arrow between whole types of all seven cases; Prop. 32.4 (a)–(c) with parameters
kept (sl_4 ω_2, D_4 ω_1) and at parameters 1 (sl_5 ω_2, D_5 ω_1, a D_5 ω_5 sample with 3-runs); Cor. 32.5/32.6 with parameters;
P32.4 at the element level through klrw (samples in five cases, all inversion arrows of D_4 ω_1 and sl_6 ω_2) and at the
operator level on all arrows of four cases; Rule 32.8 = R31's `D(T)` with a certificate at every type of five cases and
at every covered type of the two triple cases; the scope numbers; the R31-combination question (refuted 32's conclusion); P32.3's failure; the
coefficient-2 example; the blind-test time stamps against the git history.
*With the author's data only:* P32.4 on all of sl_6 ω_3 (the author's run; my element-level sample of 120 agrees).
*Scripts* (all `checks/`): `R32_lib.py` (library), `R32_validate.py`, `R32_prop.py`, `R32_cor.py`, `R32_klrw_lambda.py`,
`R32_rule.py`, `R32_basis.py`, `R32_cosets.py`, `R32_scope.py`, `R32_combo.py`, `R32_inv.py`, `R32_inv2.py`, `R32_two.py`,
`R32_sample.py`, `R32_sample2.py`, `R32_inj.py` (diagnostic, superseded by the rerun of `R32_rule.py`); logs in
`checks/R32_logs/`.
*Not checked:* side question (i) (rescaling; R31 did it with its own code); `⋆`; the exploratory complement observation
(§4, scratch script `t_compl.py`, 60 arrows); the parameter-kept P32.3 constant beyond D_4 ω_1; Rule 32.8 with parameters
kept beyond sl_4 ω_2 and D_4 ω_1 (31's Laurent factorisation, R31 §1.1, makes it follow from parameters 1); 32's
console-only claims (`t_arrows.py`, `t_alt.py`, `cover2.py`) except where I recomputed the statement.

