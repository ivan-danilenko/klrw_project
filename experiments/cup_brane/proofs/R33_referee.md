# R33 — Referee report on 33 (the leading-state rule, Conjecture 29.A, for repeated roots)

## RESUME NOTES (keep at the top)

* 2026-12-01 ≈ 15:35 started. Read 33 in full; 29 §5 (Def. 29.2, Conj. 29.A, Lemma 29.4 with proof); R29 §§2.4–2.5;
  30 §0, §1, Lemma 30.7″.
* Own downloads (arXiv e-prints, fetched by me, scratchpad `R33_sources/{kr,lec,bkm,mcn,kle}`): KR 0909.1984 (TeX
  `090910arxivsub.tex`), Leclerc math/0209133 (`qshuff_final.tex`), BKM 1210.6900 (single TeX, dated 2013-10-01 = v4),
  McNamara 1207.5860, Kleshchev 1210.6556 (`cusp1.tex`). Byte sizes of the e-prints equal the author's copies (45357,
  42413, 47298, 39312, 54572). Theorem numbering recounted with my own script (scratchpad `R33_work/thmnum.py`): every
  number cited by 33 matches.
* Read verbatim by me: KR §§3.4 (pairings, Lemmas 3.2–3.4), 3.5–3.6, §4 (Thm 4.2, Thm 4.4, Cors 4.5, 4.6, the shuffle
  (EQSh)), §5 (all), §6 (all), §7.1–7.2, §8.1–8.4 incl. the natural-ordering pictures, §8 type D; BKM §2.2, §§2.4–2.5
  (Lemmas 2.4–2.6, Thms 2.7–2.9 and the remark on KR's orientation), §4.1 (Lemma 4.1, Thm 4.2 with proof, Cor. 4.3),
  §4.2 (definition of `i_α`, `κ_α`, Lemma 4.5 with proof); Leclerc §2 (eqs 1.3–1.6, Prop. 2, Thm 1, Thm 2 = `th2`),
  §3 (Lemma `costandard`, Props 16–18), §4 (Prop. 25, 26, Cor. 27, Thm 28 with proof), §5.5 (algorithm), §8 end (Prop.
  56 with proof, closing remark); Kleshchev 1210.6556 §2.1 (hypothesis), definition of extremal words, Lemma 2.28,
  Prop. 2.31 (statements).
* Scripts (all mine, `checks/R33_*.py`, no import of 33/29/27 code except READ-ONLY imports of `33_lib` for
  comparison and negative controls): `R33_lib.py`, `R33_cusp.py`, `R33_scope.py`, `R33_negctl.py`, `R33_e2e.py`,
  `R33_e2e_np.py`, `R33_extremal.py`. Logs `checks/R33_logs/` (batch drivers `R33_batch1.sh`, `R33_batch2.sh` there).
  No data files were needed (`R33_data/` empty).
* STATUS 17:32: **FINISHED.** All checks done and written up (§§0–13). Nothing of mine is running.

---

## 0. Verdicts

**Bottom line: yes.** Conjecture 29.A is a theorem modulo the cited literature in all six project cases, in every
alphabet order (and in the whole scope of 33's Thm 33.0(b)). I found no mathematical error in 33; six minor defects
(one small gap in a summary sentence, framing, citation slips), repair list §11. Every proof was checked by hand; the
cited statements were read in my own downloads of the sources; the scope, the characters and the criterion were
recomputed with independent code; an end-to-end test that uses none of 33's argument (Lusztig's form only) confirms
the conclusion — `(f-UT)_{2γ}` for the D_4 and D_5 roots with a coefficient 2 that 29.A needs, in every order, and in a
D_5 order where the cuspidal is non-homogeneous.

| statement of 33 | verdict |
|---|---|
| Lemma 33.1 | correct |
| Lemma 33.2 (= KR Lemma 5.9, any order) | correct; citation exact; own proof correct |
| Prop. 33.3 (triangularity, every order) | correct |
| Cor. 33.3′ | correct (given 29 Lemma 29.4(a)) |
| Prop. 33.4 (factorisation) | correct as stated (ungraded); the **graded** product claim of §0(a) needs one more line (E1) |
| Thm 33.5 (exact criterion, both directions) | correct |
| Lemma 33.6 (`κ = 1`, every order) | correct modulo BKM Lemma 4.5/Cor. 4.3 (hypotheses checked: any convex order, any minimal pairs); identification KR ↔ BKM correct; independently confirmed by computation (D_4–D_6 all orders all roots; E_6 102 orders all roots; D_7, D_8 spin needed roots) |
| Lemma 33.7 (pattern vectors; equivalence) | correct, both directions; formula confirmed against brute force |
| Cor. 33.8 | correct |
| Lemma 33.9 (certificate) | correct |
| Prop. 33.11 (one doubled letter) | correct; not broken by hand or by computation |
| Conjecture 33.C | a conjecture; no counterexample in my runs (D_4–D_6 all orders all roots, D_7 ω_7 all orders, samples) |
| Thm 33.0(a) | correct modulo literature (except E1, a summary sentence) |
| Thm 33.0(b)(i) incl. the six project cases | correct modulo literature; scope recomputed independently |
| Thm 33.0(b)(ii) (KR natural order, homogeneous) | correct modulo KR §8; KR natural order of D_n = project reversed alphabet: confirmed |
| Thm 33.0(c) (certified computation D_7, E_7 ω_7, D_8 spin) | method sound; my independent recomputation agrees on D_7 ω_7 (all 5040 orders) and on samples (§5.2, §13) |
| Thm 33.0(d) (open: D_n spin, n ≥ 9) | accurately stated |
| §2 (Lemma 29.4 checked) | agree |
| scope: roots with `2γ ≤ ν`, hypothesis of Prop. 33.11, counts | all correct (§4) |
| side claim: Leclerc's closing remark false | correct (§5.2, convention-free) |
| side claim: extremal-word route fails | correct as stated; overstated for the project's needs (E2) |
| side claim: R29's (R1) incomplete | fair, minor |

---

## 1. The proofs, line by line [proved = checked by me by hand; dependencies named]

### 1.1 Lemma 33.1 (runs never merge at block junctions) — **correct**

The key fact (a Lyndon word of length ≥ 2 has first letter < last letter) is proved correctly from "smaller than its
one-letter suffix": if `w_1 = z` the one-letter word `z` is a proper prefix of `w`, hence `z < w`, contradicting `w < z`.
The three cases (`|u| ≥ 2`; `|u| = 1, |v| = 1`; `|u| = 1, |v| ≥ 2`) are exhaustive and each gives `u < v` or `u = v`.
In `j_π` the blocks are `l(β_1)⟨m_1⟩, l(β_2)⟨m_2⟩, …` with `l(β_1) > l(β_2) > ⋯`, and the junction letters are the last
letter of `l(β_k)` and the first letter of `l(β_{k+1})`, so the lemma applies with `u = l(β_k)`, `v = l(β_{k+1})`. The
criticism of R29 §2.5 (the reason given there omits the comparison `u > v` and the one-letter case) is fair; it is a
gap in a sketch, not an error.

### 1.2 Lemma 33.2 (= KR Lemma 5.9) — **correct**; the citation is exact

KR Lemma 5.9 (TeX label `LFishy2`, read): "Let the Cartan datum be of finite type, `n ∈ ℤ_{≥0}`, and `β ∈ Δ_+`. Then
`i(β)^n` is the smallest good word in `W^{nβ}`." No hypothesis on the order. So R29's "(R2) computed, not proved" was
an oversight, as 33 says. 33's own proof (avoiding Melançon) is correct: the removal of the parts equal to `γ` and KR
Lemma 5.8 give a part `δ > γ`; `i_σ` starts with `d = l(δ)`; case (1) is immediate; in case (2) `d = us`, `s ≠ ∅`, and
the Claim (first difference of `s` and `us` lies at `p ≤ |s|` and there `s` beats `u^∞`) is proved by a correct induction
(`(us)_q = s_{q−|u|} = (u^∞)_{q−|u|} = (u^∞)_q` uses `q − |u| < p`, which holds). The length count `|sx| = (m−1)|u| ≥ |s|
≥ p` is right (it also shows that case (2) forces `m ≥ 2`). KR Lemma 5.8 (`LCon`) is stated in KR for `β > γ_1 ≥ ⋯ ≥
γ_r`, i.e. all parts smaller, which is the direction used. Its proof rests on the convexity of the Lyndon order
(Leclerc Prop. 26), which Leclerc **states with attribution to Rosso and does not prove in full** (he proves one
inequality and writes "It only remains to prove that …") — a [lit, not read] dependency that 33 lists honestly.

### 1.3 Proposition 33.3 (triangularity for every order) — **correct**

`e(j)M = e(j)L(i_σ)` (D6), a composition factor `S` of `M = Res_{m_1β_1,…} L(i_σ)` with `e(j)S ≠ 0`, `S ≅ ⊠ L(i_{τ_k})`
(absolute irreducibility; 33 works over an algebraically closed field, so this is elementary), the concatenation
`i_{τ_1}⋯i_{τ_r}` is a word of `S`, hence of `L(i_σ)`, hence `≤ i_σ` (KR Thm 7.2(ii): the highest weight is the largest
word of the character). Lemma 33.2 gives `i_{τ_k} ≥ l(β_k)^{m_k}`, equal lengths make the comparison of concatenations
blockwise. Equality forces `σ = π` (injectivity of `π ↦ i_π`: Chen–Fox–Lyndon). The expansion (∗) is the KLR dictionary
(§1.14 below). Remark: the argument uses only that `j` is a concatenation of words of degrees `m_kβ_k`; nothing about
`j` itself. That is consistent: any such word gives triangular, not necessarily unit, coefficients.

### 1.4 Corollary 33.3′ — **correct**, given 29 Lemma 29.4(a) and Step 5 of its proof (which I re-read, §1.11).

### 1.5 Proposition 33.4 (factorisation of the leading coefficient) — **correct**

(ii) is Prop. 33.3's chain with `σ = π`. (i) "at least one": `L(i_π)` is the head of `Δ(i_π) =
L_{β_1}^{∘m_1}∘⋯∘L_{β_r}^{∘m_r}⟨s⟩` (KR Thm 7.2(i), with exactly this order of factors, `l(β_1) > ⋯`, read), adjunction,
and irreducibility of `⊠_k L_{β_k}^{∘m_k}` (KR Lemma 6.6) make it a submodule of the restriction. "At most one": each
copy contributes `∏_k κ_{l(β_k)^{m_k}}(1)` to `dim e(i_π) Res L(i_π) = κ_{i_π}(1)` (KR Thm 7.2(ii)), and KR Lemma 6.2
(`LKappa`, read: `κ_i = ∏ κ_{j^{(k)}}^{n_k}[n_k]!`) applied to `i_π` and to each `l(β_k)^{m_k}` gives `κ_{i_π} =
∏ κ_{l(β_k)^{m_k}}`. (iii): only that factor contributes to `e(j)`; `[j]! = ∏[j^{(k)}]!` (Lemma 33.1); a non-zero
bar-invariant element of `ℕ[q^{±1}]` with value 1 at `q = 1` is 1. `c_{π_k} ≠ 0` because `l(β)⟨m⟩` is a shuffle of `m`
copies of `l(β)`. All steps check.

### 1.6 Theorem 33.5 (exact criterion) — **correct**, both directions

"⟸": Props 33.3, 33.4 and `θ_i^{(m)} ∈ B(∞)` for simple blocks. "⟹": the downward induction on `i_π` is right — in
the given expansion `φ(π)` has coefficient exactly 1 and is not among the `b_σ = φ(σ)`, `i_σ > i_π`; in Prop. 33.3's
expansion the support lies in `{b_π} ∪ {b_σ : i_σ > i_π}`; hence `φ(π) = b_π`, `c_π = 1`. The test partition
`γ^m ∪ (simple roots)` has `γ` with multiplicity exactly `m` (as `γ` is not simple), so Prop. 33.4(iii) isolates
`c_{(γ^m)}`. The passage to 29.A uses 29 Lemma 29.4(c) and that `β = ν` occurs (`γ = γ′ = 0`), all `β ≤ ν`. ✓

### 1.7 Lemma 33.6 (`m = 1`, every order) — **correct, modulo BKM Lemma 4.5 and Cor. 4.3** (checked against the TeX)

* BKM Lemma 4.5 (`rtheory`, read): "(1) `DIM 1_{i_μ}L(λ) = 0` if `μ ⋠ λ`, and `DIM 1_{i_λ}L(λ) = κ_λ`", for **any convex
  order** (BKM fix "a convex ordering" at the start of §2.4 and of §4) and **any choice of minimal pairs** ("Assume that we
  have chosen a minimal pair `mp(α) ∈ MP(α)` for each `α` … Dependent on these choices, we recursively define …
  `i_α := i_γ i_β`, `κ_α := [p_{β,γ}+1]κ_βκ_γ`" with `(β, γ) = mp(α)`, `β ≻ γ`). BKM add verbatim: "For example, in
  simply-laced types we have that `κ_α = 1` for all `α ∈ R^+`." The field `k` is arbitrary (BKM §2.2 "Fix now a field
  `k`").
* Conventions (read in BKM §2.2): left modules, `Res^{β+γ}_{β,γ}U = 1_{β,γ}U` with `1_{β,γ}` the image of `1_β⊗1_γ`
  under the "evident" embedding (words of `β` first) — the same as KR §3.5 (`e(i)⊗e(j) ↦ e(ij)`). Grading of `τ_k1_i`
  is `−α_{i_k}·α_{i_{k+1}}`, as in KR.
* Orientation (33's step (1)). BKM §2.5: "our conventions for the ordering `⪯` are consistent with the notation in
  [KR2]; the ordering in [Mac] is the opposite". Independently: KR's proof of Lemma 5.8 states that the Lyndon order
  `β_1 > ⋯ > β_N` comes from a reduced word with `β_N = α_{i_1}` the **smallest** root, and BKM's convex order from a
  reduced word has `α_{i_1}` smallest — the same orientation. And BKM's `\bar Δ(λ) = L(λ_1)∘⋯∘L(λ_l)` with `λ_1 ⪰ ⋯ ⪰ λ_l`
  has the largest factor first, like KR's `Δ(i)`. 33's induction (non-cuspidal simples of `R(α)` = heads of the same
  products in both theories, both lists complete and irredundant, so the remaining self-dual simple — the cuspidal —
  coincides) is correct and does not even need BKM's remark.
* Same word (33's step (2)). Leclerc Thm 28's proof (read verbatim): `β_1^*` := the maximal `β_1` over all
  decompositions `β = β_1 + β_2`, `β_1 < β_2`; then `l(β_1^*) = l_1^*`, `l(β_2^*) = l_2^*` (co-standard factorisation).
  Hence every other pair has smaller part `γ′ < β_1^*`, so `(β_2^*, β_1^*)` is a minimal pair in BKM's sense (BKM §4.1:
  no other pair with `β ≻ β′ ≻ α ≻ γ′ ≻ γ`), and BKM's `i_α = i_{β_1^*} i_{β_2^*} = l(α)` by induction. ✓
* (3) `p_{β,γ} = 0` in simply-laced type, so `κ_α = 1`. (4) a run `zz` in `l(γ)` would make `qdim e(l(γ))L_γ`
  divisible by `[2]`. ✓
* Dependency: BKM Cor. 4.3 (`[Res_{γ,β}L(α)] = [p+1][L(γ)⊠L(β)]`), whose proof uses McNamara's Lemma 4.1 and BKM Thm
  4.2 — statements read, proofs of Thm 4.2/Cor. 4.3 read but not checked in depth (they look standard). [lit]
* **Independent computation agrees:** `κ(1) = d(l(γ)) = 1` for every root and every order of `D_4, D_5, D_6`, every
  root of `E_6` in 102 orders and the roots with `2γ ≤ ν` of the six project cases in every order (§5.2), by a method that does
  not use Leclerc's algorithm (§5.1).

### 1.8 Lemma 33.7 (pattern vectors) — **correct; it is an equivalence, both directions check**

The shuffle formula at `q = 1` (KR Cor. 4.6 and (EQSh), where "shuffles are permutations", KR §5.2, read) gives the
sum over ordered set partitions; the multinomial count per block is right; rows with `c ∉ Pat` contribute 0; several
parses of one word are correctly kept apart (they are different set partitions). The diagonal tuple contributes
`∏(ma_k)!·(dim e(w)L/∏a_k!)^m` with the bracket a positive integer, all other tuples a positive integer, so the count
equals `∏(ma_k)!` iff `dim e(w)L = ∏a_k!` and `(P_m)`. Vertex ⟺ all `(P_m)`: "⟹" convexity; "⟸" a rational convex
representation of `a` by points of `Pat ∖ {a}` (exists because `conv(Pat∖{a})` is a rational polytope containing `a`)
gives, after clearing denominators, a non-trivial tuple for some `m` — but **only for that `m`**: so "`(P_m)` for every
`m`" ⟺ vertex, while 29.A needs `(P_m)` only for `m` with `mγ ≤ ν`. 33 states exactly this. ✓
[computed: `R33_cusp.py --brute`, the formula equals a brute-force sum over ordered set partitions in 2160 cases
(D_4 `m ≤ 3`, D_5 `m = 2`, all orders, all roots), 0 differences.]

### 1.9 Corollary 33.8 — **correct** ((2): column-sum argument; (3) ⟹ (2) with `k_s = b, b−1, …`; (4): KR's (ENC)
excludes equal adjacent letters; (5): degree constraint).

### 1.10 Proposition 33.11 (one doubled letter) — **correct**; I tried to break it and could not

Hypothesis: coefficients `≤ 2`, at most one equal to 2. With `a = (1,…,1)` (Lemma 33.6) and the doubled letter `z` at
positions `p < p′`, `p′ ≥ p + 2` (Lemma 33.6), the degree constraint gives `Pat ⊆ {a, a ± δ}`. `u₊` agrees with `w = l(γ)`
on positions `1..p` and has `z` at `p+1` where `w` has `w_{p+1} ≠ z`; `u₋` agrees on `1..p−1` and has `w_{p+1}` at `p`
where `w` has `z` (this uses `p+1 < p′`, true). Since every word of `L_γ` is `≤ w` (highest word), `u₊ ∈ L_γ ⟹ z < w_{p+1}`
and `u₋ ∈ L_γ ⟹ w_{p+1} < z`. So at most one of `a ± δ` lies in `Pat`, and `a` is an endpoint of a segment — a vertex.
Attempts to break it: (i) `p = 1` (then `u₋` starts with `w_2`; fine, `w_1 = z` is the smallest letter, so `u₋ > w`, never
a word — consistent); (ii) parses with `c_p = 0` (covered: `a − δ`); (iii) other letters repeated — excluded by the
hypothesis. **Computed:** in every order of D_4, D_5, D_6 (all roots), of E_6 (roots with `2γ ≤ ν` of ω_1) and in 102 orders of
E_6 (all roots), every root satisfying the hypothesis has `a` a vertex (R33_cusp, 0 exceptions). **Finding (not an error):** in all six project cases and every order, every
root `γ` with `2γ ≤ ν` has a **homogeneous** cuspidal module, so `Pat(γ) = {a}` — the non-trivial branch of Prop. 33.11
(`|Pat| = 2`) never occurs where 29.A needs it [computed: `R33_cusp.py D 5|D 6|E 6 all --omega …`, logs §5]. Prop. 33.11
remains the proof; the computation is a stronger check.

### 1.11 29 Lemma 29.4 (the reduction to `f`), as used in Theorem 33.5 — **no error found**

I re-read Steps 1–5. The block bookkeeping is right: under `Ψ = Θ∘(‾⊗Ψ_{V⊗V*})` a term lands in block `(γ+μ−μ_1,
γ′−μ−μ_2)`, whose second entry drops strictly unless `μ = μ_2 = 0`, and then the first drops unless `μ_1 = 0`; the
order `≺` (second entry first) is a strict partial order. The leading coefficient 1 in Step 4 comes from the summand
`1⊗F_i` of `Δ(F_i)` (no `K̃`). The `Ψ`-invariance of `X_b` by linearity from `Ψ(m_s) = m_s` is correct. Step 5(c)
("admissible ⟹ (f-UT)") by counting is correct. I did not re-derive 30 Lemma 30.5 or Thm 30.1 (refereed in R30, R30b).

### 1.12 The proof of Theorem 33.0 from these — **correct**

(a) = Thm 33.5 + Lemma 33.6 + Cor. 33.3′. (b)(i): the hypothesis of Prop. 33.11 holds for every `γ` with `2γ ≤ ν` in
the listed cases — **recomputed independently** (§4): it holds for every minuscule `ω` of `A_n` (`n ≤ 12`), `D_n ω_1`
(`n ≤ 12`), `D_4, D_5, D_6` (all `ω`), `E_6`; it fails exactly for `D_n ω_{n−1}, ω_n`, `n ≥ 7`, and `E_7 ω_7`, as 33 says.
(b)(ii): KR Prop. 8.4 + Cor. 33.8(4) + Lemma 33.6. ✓

### 1.13 Lemma 33.9 (certificate for computed characters) — **correct**

The space of elements of `f*_γ` supported on words `≤ l(γ)` is one-dimensional (KR Lemma 6.3's argument with Lemma
5.9); (iii) is exactly `E ∈ f*_𝒜` because `f_𝒜` is spanned by divided-power monomials and `E(θ^{(u)}) = E(u)/[u]!`; the
`b*` form an `𝒜`-basis of `f*_𝒜` (KR (6.1) `ECanBasisWeight`, read); (iv) forces a unit, (v) forces `+1`. 33_lib's
`serre_check` iterates over the support only, but every relation with a non-zero term contains a support word in the
same window, so the check is complete (verified by reading the code, and by the negative controls of §6).

### 1.14 The KLR ↔ `f` dictionary (33 §1.2) — **correct**

* Multiplicity: `γ(θ^{(j)}) = [Re^{(j)}]` (KR Thm 4.2, read: `γ(xθ_i^{(n)}) = θ_i^{(n)}γ(x)` = induction with
  `P(i^{(n)})` on the right; KR §3.6: `P(i^n) ≅ [n]!·P(i^{(n)})`), `HOM(Re(j), M) = e(j)M`; the projective cover of a
  self-dual simple is self-dual (KR Lemma 3.3 `LThird`: `P_L^# ≅ P_{L^⊛}`), and the self-dual indecomposables are
  `γ(B(∞))` (VV Thm 4.5 via 30 Lemma 30.7″(iii)). Hence `θ^{(j)} = Σ_b (qdim e(j)L_b/[j]!) b`.
* Bar-invariance: `θ^{(j)}` and every `b` are bar-invariant, so the coefficients are; equivalently `Re^{(j)}` is
  `#`-self-dual, so the graded multiplicity of each self-dual `P_b` is palindromic. Whether `qdim HOM` gives `q^d` or
  `q^{−d}` is therefore immaterial, as 33 says.
* Ungraded suffices: a bar-invariant non-zero element of `ℕ[q^{±1}]` with value 1 at `q = 1` is 1. With Lemma 33.6
  (`a_k = 1`, `b = ht γ`), `[l(γ)⟨m⟩]!(1) = (m!)^{ht γ}`, so `c_{(γ^m)} = 1 ⟺ dim e(l(γ)⟨m⟩)L_γ^{∘m} = (m!)^{ht γ}`. ✓
* Labelling: 33 defines `b_σ` by `L_{b_σ} ≅ L(i_σ)` (KR's labelling); 29.A asks only for *some* bijection, and Theorem
  33.5 shows the bijection is then forced to be this one. BKM §4.2 (read) states `b_λ = [P(λ)]` for their labelling,
  which coincides with KR's by the identification of §1.7. No conflict with 29/30.
* Field and `Q_{ij}`: 33 works over an algebraically closed field of characteristic 0 and identifies KR's, BKM's and
  VV's algebras by rescaling (WebCB Lemma 8.9 via 30). Fine; KR and BKM hold over any field.

---

## 2. The cited statements: quotation, version, hypotheses [lit, read verbatim by me in my own downloads]

| 33's citation | as quoted in 33 | verdict | hypotheses that matter |
|---|---|---|---|
| KR Thm 4.2 (Khovanov–Lauda) | `γ(xθ_i^{(n)}) = θ_i^{(n)}γ(x)` = induction with `P(i^{(n)})` on the right | exact | any field; `γ(θ_{j_1}⋯θ_{j_n}) = [Re(j)]`, word read left to right |
| KR Cor. 4.6 + (EQSh), §5.2 remark | shuffle formula, permutations counted | exact | at `q = 1` the coefficient is a count of ordered set partitions |
| KR Lemmas 5.6, 5.7 (= Leclerc Props 17, 18) | good words ↔ Kostant partitions; `l` bijection | exact | finite type, any order |
| KR Lemma 5.8 | `β > γ_1 ≥ ⋯ ≥ γ_r ⟹ nβ ≠ Σγ_k` | exact | proof uses Leclerc §4.5 (Rosso's convexity, Papi) — **Rosso not proved in Leclerc** |
| KR Lemma 5.9 | `i(β)^n` smallest good word of `W^{nβ}` | exact | finite type, any order |
| KR Lemmas 6.2, 6.4, 6.6, Thm 7.2 | κ product formula; `ch L_β = b*_{l(β)}`; `L_β^{∘n}` irreducible; classification, highest word, `qdim L(i)_i = κ_i`, `Δ(i)` with factors in decreasing Lyndon order | exact | finite type, any order; KR's Hypothesis 6.5 (existence of cuspidals) holds by VV/Rouquier in char 0 (KR say so) |
| KR Thm 8.2, Lemma 8.3, Prop. 8.4 | homogeneous cuspidals for the natural ordering | exact | **natural ordering only** — KR §8.2: "From now on we always assume that the elements of `I` are naturally ordered" (33 cites §6.3 and §8.3 for this; §8.2 is the explicit place) |
| KR §8.2 natural ordering of `D_ℓ` | KR's `1, 2` = the two short legs, `3` the branch node, `ℓ` the end of the long arm | exact | KR → Bourbaki: `1 ↦ n, 2 ↦ n−1` (or swapped), `k ↦ n+1−k`: KR's natural order is the project's reversed alphabet. **Checked also by computation:** my character of the D_5 highest root in the orders `(5,4,3,2,1)` and `(4,5,3,2,1)` is exactly KR §8.7's 5-word set `X` transported (`R33_lib`, one-off check, §5) |
| Leclerc Prop. 25, Thm 28 proof | `l(β) = max{l(β_1)l(β_2)}`; co-standard factors = `l(β_1^*)`, `l(β_2^*)` with `β_1^*` maximal | exact | any order |
| Leclerc Prop. 26 | Lyndon order convex | stated by Leclerc "[R3]", proof not complete in Leclerc | [lit, Rosso, not read by 33 or me]; standard |
| Leclerc Prop. 56 + closing remark | "We believe that Proposition 56 also holds for all other total orderings of the set of simple roots." | verbatim | Prop. 56: `b*_l = Σ_{w∼l} w` for the natural orderings of A, D, E |
| BKM Thms 2.8, 2.9 | cuspidals for a convex order; `L(λ) = hd \bar Δ(λ)`, `λ_1 ⪰ ⋯` | exact | any convex order (from a reduced word of `w_0`), any field |
| BKM Cor. 4.3, Lemma 4.5 | `DIM 1_{i_λ}L(λ) = κ_λ`; `κ_α = 1` in simply-laced type | exact | **any convex order and any choice of minimal pairs**; `i_α := i_γ i_β` for `mp(α) = (β, γ)`, `β ≻ γ` |
| BKM §2.5 remark | "our conventions for the ordering `⪯` are consistent with the notation in [KR2]" | exact | used only as a cross-check; 33's identification argument does not need it |
| Kleshchev 1210.6556 §2.1 | "Throughout the paper `C` is a Cartan matrix of untwisted affine type" | exact (§2.1 "Lie theoretic notation", first sentence) | Lemma 2.28 / Prop. 2.31 not citable as stated for finite type; 33 does not use them |
| VV Thm 4.5 | via 30 Lemma 30.7″ | not re-read by me (refereed in R30b) | char 0, geometric `Q` (rescaling) |

**Conventions moved between KR and BKM** (checked): left modules in both; `Res_{β,γ}` = multiplication by the
idempotent of words with the `β`-part first, in both; induction products of cuspidals with the larger root first, in
both; the orientation of the convex order agrees (KR Lemma 5.8's proof and BKM §2.4); BKM's `q` is Lusztig's `v^{−1}`
(BKM §2.4), KR's `q` likewise acts by shift — immaterial, every statement used is bar-invariant. The class of orders:
KR's theory is for the Lyndon orders (all `|I|!` alphabet orders); BKM's for all convex orders; 33 only needs that every
Lyndon order is a convex order (Rosso/Leclerc Prop. 26) — the direction BKM ⊇ KR. ✓

## 3. The dictionary `f` ↔ KLR characters (33 §1.2)

Checked in §1.14: correct. Summary: multiplicity of `P_b` in `Re^{(j)}` = `qdim e(j)L_b / [j]!` (adjunction, the
projective cover of a self-dual simple is self-dual, VV); coefficients bar-invariant; unit coefficient ⟺ the ungraded
count equals `(m!)^{ht γ}` (because the coefficient is a bar-invariant element of `ℕ[q^{±1}]`, and `a_k = 1`).

## 4. Scope [computed: `checks/R33_scope.py`, log `R33_logs/scope.log`; own root systems and own `ν`]

* `ν = ω + ω*` recomputed from my own inverse Cartan matrix: the six project values agree with 33 (`(1,2,3,2,1)`,
  `(1,2,3,2,2)`, `(1,2,3,3,2,1)`, `(1,2,3,4,2,3)`, `(2,2,3,4,3,2)`, `(1,2,3,4,3,2,1)`).
* Prop. 33.11's hypothesis holds for **every** non-simple `γ` with `2γ ≤ ν` in every minuscule case of `A_n` (`n ≤ 12`),
  `D_n ω_1` (`n ≤ 12`), `D_4`, `D_5`, `D_6` (all minuscule `ω`), `E_6`; it fails for `D_n ω_{n−1}, ω_n`, `7 ≤ n ≤ 12` (first
  example `(0,0,1,2,2,1,1)` in D_7) and `E_7 ω_7` (`(0,1,1,2,2,1,0)`; 15 of 48 roots). Exactly 33's list.
* Counts agree with 33's table and §7.2: number of non-simple `γ` with `2γ ≤ ν` and largest `m`: sl_6 ω_3 3 (2), D_5 ω_5
  7 (2), sl_7 ω_3 6 (3), D_6 ω_6 14 (3), E_6 ω_1 23 (3), sl_8 ω_4 10 (3); pairs `(γ, m ≥ 1)`: 13, 22, 22, 41, 56, 34;
  D_7 spin 23 roots / 36 pairs, E_7 ω_7 48 / 76, D_8 spin 34 / 62, D_9 spin 47 roots.
* KR's natural order for `D_n` = the project's reversed alphabet (up to the diagram automorphism `n−1 ↔ n`): ✓ (§2 table,
  source + computation). The project uses Bourbaki labels: 29_lib takes `cartan` from `26_whole.py` (read-only), which has D: chain `1–⋯–(n−1)`, `n`
  attached to `n−2`; E: `1–3–4–5–6`, `2–4` — the same as mine and 33's.

## 5. Computations: independent recomputation of the cuspidal characters and of the criterion

### 5.0 What 33's "certified computation" is (read in `33_lib.py`, `33_sweep.py`, `33_minuscule.py`, `33_cases.py`)

For each order and each relevant root, 33_lib computes the **graded** cuspidal character by Leclerc's algorithm
(iterated quantum shuffles along the co-standard factorisation, normalised by `κ_l² = Y[l]`), and the drivers check
the certificate of Lemma 33.9: quantum Serre relations (`serre_check`, complete — §1.13), max word `= l(γ)`,
`E(u)/[u]! ∈ ℤ[q^{±1}]` for all words and `= 1` for at least one, palindromic with positive coefficients (assertions in
`compute_cuspidal`). By Lemma 33.9 (correct) a certified `E` **is** `ch L_γ`, whatever errors the algorithm or the
transcription of Leclerc's conventions might contain. Then `Pat(γ)` (all parses), the peeling certificate (Cor.
33.8(2), implemented as "fix a coordinate whose min or max over the restricted set equals `a_k`" — exactly Cor.
33.8(2)), and an independent direct count `dim e(l⟨m⟩)L^{∘m}` by a DP over the letters (the shuffle lemma at `q = 1`).
The method is sound; a wrong character cannot pass (§6); a vacuous pass would need a character with missing words,
which violates the Serre relations.

### 5.1 Method (R33_lib, different from 33_lib)

33 computes **graded** characters by Leclerc's algorithm (iterated quantum shuffles along the co-standard
factorisation) and certifies them by Lemma 33.9. I compute **ungraded** characters without any shuffle: the space `K`
of functions on the words of content `γ` satisfying the classical (`q = 1`) Serre relations and vanishing on all words
`> l(γ)` is computed as a null space modulo `2^61 − 1` (sparse elimination; `E` constant on commutation classes).
`ch L_γ|_{q=1} ∈ K`; when `dim K = 1` (checked, never failed) `d ∝` the null vector, and the scalar is fixed by an
extremal word (crystal fact: for irreducible `M` and `ε = ε_i(M)`, the words ending in `i^ε` carry `ẽ_i^εM ⊠ L(i^ε)`,
`dim L(i^ε) = ε!` — Khovanov–Lauda; Kleshchev 1210.6556 Lemma 2.28 in affine type), computed from the right and from the
left; the two normalisations must agree (they always did). The lifted integer vector is re-checked exactly over `ℤ`
(all Serre and commutation relations, positivity, `d(u)/u!` integral, max word `l(γ)`). `dim K = 1` with `d(l(γ)) ≠ 0`
independently confirms that `l(γ)` (from my own implementation of Leclerc's recursion) is the smallest good word. As an
external check, for KR's natural order of D_5 my highest-root character is KR §8.7's set `X` (both label maps).

### 5.2 Results [computed; script `checks/R33_cusp.py`; logs `checks/R33_logs/cusp_*.log`]

| run | orders | roots | `dim K ≠ 1` | normalisations disagree | `κ(1) ≠ 1` | my char ≠ 33's at `q=1` | non-hom. | `|Pat|>1` | `a` not a vertex | count ≠ `(m!)^{ht}` |
|---|---|---|---|---|---|---|---|---|---|---|
| D_4 all roots, `m ≤ 3` (+ 360 brute-force shuffle sums) | 24 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D_5 all roots, `m = 2` (+ 1800 brute-force sums) | 120 | 15 | 0 | 0 | 0 | 0 | 6 | 6 | 0 | 0 |
| D_6 all roots, `m ≤ 3` | 720 | 24 | 0 | 0 | 0 | 0 | 150 | 150 | 0 | 0 |
| E_6 all roots, `m = 2`, sample (natural, reversed, 100 random; log `cusp_E6_sample100.log`) | 102 | 30 | 0 | 0 | 0 | 0 | 64 | 64 | 0 | 0 |
| sl_6 ω_3, roots with `2γ ≤ ν`, all `m` with `mγ ≤ ν` | 120 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D_5 ω_5, same | 120 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sl_7 ω_3, same | 720 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D_6 ω_6, same | 720 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| E_6 ω_1, same | 720 | 23 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sl_8 ω_4, same | 5040 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D_7 ω_7, same (log `cusp_D7_w7_all.log`) | **5040** | 23 | 0 | 0 | 0 | 0 | 462 | 462 | 0 | 0 (181 440 counts) |
| D_8 ω_8, same, sample (natural, reversed, 100 random; log `cusp_D8_w8_sample.log`) | 102 | 34 | 0 | 0 | 0 | 0 | 35 | 35 | 0 | 0 (6324 counts) |
| E_7 ω_7, same, sample (natural, reversed, 30 random; log `cusp_E7_w7_sample.log`); 45 of the 48 roots — skipped (more than 600 000 words): `(1,1,2,2,2,2,1)`, `(1,1,2,3,2,1,1)`, `(1,1,2,3,2,2,1)` | 32 | 45 | 0 | 0 | 0 | 0 | 30 | 30 | 0 | 0 (2336 counts) |

* The Lemma 33.7 formula (implemented by me from the statement) agrees with brute-force sums over ordered set
  partitions in all 2160 cases tested.
* The project's natural D-alphabet `(1,…,n)` and its reverse: every cuspidal of D_4, D_5, D_6 is homogeneous (33 §8(c)
  says so for D_4–D_7) [computed: `R33_cusp.py D n natural`, console].
* Recount of 33's statistics [computed: `R33_extremal.py`, logs `R33_logs/extremal_D{5,6}.log`]: D_5: 6 non-homogeneous
  (6 orders), 0 neither-side; D_6: 150 non-homogeneous pairs in 102 orders, 8 pairs extremal from neither side in 8
  orders (e.g. order `(3,5,6,1,2,4)`, `γ = (1,2,2,2,1,1)`, `l = (3,4,2,6,5,3,4,2,1)`) — exactly 33's numbers.
* **Finding:** in all six project cases, for every order, every root with `2γ ≤ ν` has a homogeneous cuspidal
  (`|Pat| = 1`). So within the project, 29.A's repeated-root condition is the "trivial" case of Lemma 33.7 in every
  order; the non-trivial behaviour (`|Pat| = 2`, non-extremal `l(γ)`) occurs only for roots that 29.A needs with `m = 1`.
* **Leclerc's closing remark:** D_5, order `(2,4,5,1,3)`, highest root, `l = (2,3,5,4,2,3,1)`: my ungraded character
  (30 words) has value **2** at `(2,2,3,1,5,4,3)` with `d(l) = 1`. Since that word contains `22`, its graded coefficient
  is divisible by `[2]`, so it is `q + q^{−1}`, as 33 says. The conclusion is convention-free: Leclerc's `U` (his Thm 2)
  and KR's `f*` are the same subspace of the word space (the Serre conditions are invariant under word reversal and
  `q ↦ q^{−1}`), the lexicographic order and `l(γ)` are the same, so Leclerc's `b*_l` and `ch L_γ` lie in the same
  one-dimensional space and have the same coefficient ratios; a ratio 2 contradicts "`b*_l = Σ_{w∼l} w`". **The side
  claim is correct** (as KR §8.3 already noted, Prop. 56 itself fails for twelve `E_8` roots in the natural order, so
  the remark was already false for `E_8`; the D_5 example is a small-rank counterexample in type D).

## 6. Negative controls [computed: `checks/R33_negctl.py`, logs `R33_logs/negctl.log`, `negctl_larger.log`]

On the non-homogeneous cuspidal (D_5, `(2,4,5,1,3)`, highest root), with 33's own certification code (imported
read-only):

| plant | 33's certificate (Lemma 33.9 (i)–(v)) | R33's checks |
|---|---|---|
| genuine character | passes | passes |
| one coefficient `+1` | fails (i) Serre | fails (10 relations violated) |
| whole character `× [2]` | fails (iv) unit | (my normalisation is by extremal words; `× 2` breaks `d(u) = u!`) |
| whole character `× q` | fails (iv), (v) | n/a (ungraded) |
| one word deleted | fails (i) | — |
| a genuine element of `f*` with the wrong max word (`E*_{l(β_1)} ⧢ E*_{l(β_2)}`) | fails (ii) max word, (v) | — |
| a non-good Lyndon word below `l(γ)` fed in | 33_lib crashes (`KeyError`: its co-standard factor is not a good Lyndon word) | `dim K = 0` |
| a non-good Lyndon word above `l(γ)` fed in (9 cases, D_5, D_6, E_6) | 33_lib crashes (`KeyError`) | assertion: max word `≠` planted word |

So a wrong character cannot make the criterion pass vacuously: deleting words (which would shrink `Pat`) breaks the
Serre relations, and rescaling breaks the unit condition. (33_lib's reaction to a wrong Lyndon word is a crash rather
than a certificate failure — fine for detection, but 33's claim that "every result is checked" should say so.)

## 7. End-to-end test, independent of the whole argument [computed: `checks/R33_e2e.py`, logs `R33_logs/e2e_*.log`]

Method: only Lusztig's algebra `f`, his form `(θ_i, θ_i) = (1 − v^{−2})^{−1}`, `(x, y′y″) = (r(x), y′⊗y″)` (closed formula:
sum over colour-preserving bijections of `v^{E(σ)}`, `E` = sum of `(α, α′)` over inverted pairs — checked by hand on
`(θ_iθ_j, θ_jθ_i)` and `(θ_i^{(2)}, θ_i^{(2)})`), the bar involution, and Lusztig 14.2.3 (`±B` = bar-invariant elements
of `_𝒜f` with `(b, b) ∈ 1 + v^{−1}ℤ[[v^{−1}]]`). The letter-wise monomials `θ^{(j_π)}` of all Kostant partitions of `ν`
are processed by decreasing KR word `i_π`; at each step the unique bar-invariant correction by earlier elements is
computed and `(x_π, x_π) ∈ 1 + v^{−1}ℤ[[v^{−1}]]` is tested. Passing at every step **is** `(f-UT)_ν` (with a bijection);
the sign is `+` by Lusztig's positivity. No KLR algebra, no cuspidal module, no Lyndon-word theory beyond computing the
words. Power series are exact with tracked precision (every coefficient read is within the known precision).

| case | orders | `|KP(ν)|` | result |
|---|---|---|---|
| D_4, `ν = (2,4,2,2) = 2·`highest root (a coefficient 2; the D_4 sub-root `(0,0,1,2,1,1)` of D_6 ω_6, `(0,1,1,2,1,0)` of E_6 ω_1, in every induced order) | **all 24** | 108 | `(f-UT)_ν` holds in every order |
| D_5, `ν = (2,2,4,2,2) = 2·(1,1,2,1,1)` (the D_5 sub-root `(0,1,1,2,1,1)` of D_6 ω_6 and E_6 ω_1, `(1,1,1,2,1,0)` of E_6 ω_1) | natural, reversed, 4 random (`e2e_D5_22422.log`); 26 orders of the exact all-orders run (`e2e_D5_22422_all.log`, stopped by me at 26); the remaining 94 orders with the numpy version (`e2e_np_D5_22422_rest.log`, §13) | 405 | holds in **all 120 orders** (§13) |
| **stress test:** D_5, order `(2,4,5,1,3)`, `ν = (2,4,4,2,2) = 2·`highest root, whose cuspidal is **non-homogeneous**, `l(γ)` only right-extremal, `|Pat| > 1`, two coefficients 2 (outside Prop. 33.11) — `R33_e2e_np.py`, mod `2^31−1`, log `e2e_np_D5_24422_o24513.log` | 1 | 1128 | `(f-UT)_ν` **holds** (all 1128 steps pass; corrections of degree ≤ 8; every coefficient read within the tracked precision, minimum 12); 30 min, 2.7 GB |
| cross-check of the numpy version against the exact one | D_4 natural, D_5 natural | 108, 405 | identical output (max degree of corrections, precision, number of corrected monomials, 0 failures) |
| negative control: plain KR word `i_π` instead of `j_π` | D_4 natural | 108 | **fails** at the first repeated non-simple root `(1,1,0,0)^2` (leading coefficient 6 at `v^0`, `v^{2}` term present) |
| negative control: processing by increasing `i_π` | D_4 natural | 108 | **fails** at the second step |

This is a test of the conclusion of Theorem 33.0 that uses none of its proof, and it is the statement 29.A reduces to
(29 Lemma 29.4). In the D_4 and D_5 `(2,2,4,2,2)` cases the relevant cuspidals are homogeneous; the stress test covers the
non-trivial regime (`|Pat| > 1`, a root outside Prop. 33.11), where the unit coefficient is 33's *computed* claim — and
it holds from first principles.

## 8. Side claims of 33

* **Leclerc's closing remark is false** — **correct** (§5.2): quoted verbatim; the computed coefficient (ungraded 2,
  graded `q + q^{−1}`) is right; the conclusion does not depend on the conventions of Leclerc vs KR.
* **The extremal-word route fails** — **correct as stated, overstated for the project.** Kleshchev 1210.6556 §2.1 is
  indeed stated for untwisted affine Cartan matrices (read). `l(γ)` extremal from neither side: recounted for D_5 (0) and
  D_6 (8 pairs in 8 orders) — 33's numbers. But for the roots 29.A needs with `m ≥ 2` in the six project cases, every
  cuspidal is homogeneous in every order, so there `l(γ)` is extremal from both sides (§5.2); the failures concern roots
  with `2γ ≰ ν`. 33's §P′ says so; §0 ("What this means for the brief"), §8(b) and §10 do not.
* **R29's reduction (R1) was incomplete** — **fair, minor**: R29's (R1) is a sketch whose junction reason omits a case and
  which states only the "if" direction; nothing in it was wrong.
* **(R2) = KR Lemma 5.9** — **correct**, verbatim.

## 9. Wording: where 33 says "theorem"/"proved" and what it rests on

| place in 33 | says | rests on | suggested wording |
|---|---|---|---|
| §0 Thm 33.0(a), (b) | "[proved, modulo KR, BKM, VV and 30 Thm 30.1]" | also Leclerc Thm 28's proof, Rosso's convexity (Leclerc Prop. 26, not proved there), Papi, McNamara Thm 3.1 (through BKM Thm 2.9), BKM Cor. 4.3's proof, 29 Lemma 29.4, 30's own literature (KIHRT, WebCB, Lusztig) | "proved modulo the literature listed in §11" (33's §11 list, with its "not checked" line, is complete — I found nothing missing — but §0 names only KR, BKM, VV, 30) |
| §0 Thm 33.0(a) "More precisely … is the product …" | graded product formula | Prop. 33.4 proves it at `q = 1` only | add the one-line graded argument (E1) or say "at `q = 1`" |
| §0 Thm 33.0(c) | "29.A holds for every alphabet order … of type D of rank ≤ 8" | certified computation (33_minuscule, logs) | keep "(computed, certified)"; it is so labelled — fine |
| §7.2 "this proves 29.A for every order … of D_7" | "proves" | computation | "establishes, by certified computation," |
| §P′ P33.4 "is a theorem for all orders" | `κ = 1` | BKM Lemma 4.5 | "is BKM Lemma 4.5 (with the identification of Lemma 33.6)" — acceptable as is |
| §0 "What this means for the brief", §8(b), §10 | "the route … cannot give all orders" | computed counts for roots with `2γ ≰ ν` | add "…but for the roots with `2γ ≤ ν` of the six project cases `l(γ)` is two-sided extremal in every order (R33)" |
| P33.5 | "independent confirmation … on an order whose highest-root cuspidal is not homogeneous" | in D_5 ω_5 that root enters only with `m = 1` | "…confirms `κ = 1` and the dictionary for a non-homogeneous cuspidal (`m = 1` only)" |
| §6 table header | "KR natural order (= project alphabet)" | for D it is the reversed alphabet | "KR natural order (project alphabet for A, E; reversed for D)" |

**The final theorem, stated precisely.** *Let `(g, ω)` be any of: `A_n` with any minuscule `ω`; `D_n ω_1`; `D_4, D_5, D_6`
with any minuscule `ω`; `E_6 ω_1, ω_6` — in particular the six project cases sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6,
E_6 ω_1, sl_8 ω_4. For every total order on `I`, every field of characteristic 0 and every point of non-zero parameters,
Conjecture 29.A holds; the bijection sends `L = (γ, γ′, π)` to the type whose class has leading tensor `b_π ⊗ v_λ ⊗ v′_{λ′}`,
where `b_π ∈ B(∞)` is the canonical basis element whose self-dual KLR projective has head `L(i_π)` (Kleshchev–Ram's
labelling).* Dependencies: 30 Thm 30.1 (and its literature: KIHRT, WebCB, VV Thm 4.5, Lusztig, Bao–Wang); 29 Lemma 29.4;
KR 0909.1984 Thm 4.2, Cor. 4.6, Lemmas 5.6–5.9, 6.2, 6.4, 6.6, Thm 7.2; Leclerc math/0209133 Props 17, 18, 25, Thm 28 (its
proof), Prop. 26 (Rosso's convexity, not proved in Leclerc); Papi's bijection; BKM 1210.6900 Thms 2.8, 2.9 (= McNamara
1207.5860 Thm 3.1), Cor. 4.3, Lemma 4.5; absolute irreducibility of KLR simples (or an algebraically closed field).
Not used: KR §8 (only for (b)(ii)), Kleshchev 1210.6556, any computation.

## 10. Errors, ranked

No error affects any theorem of 33. In decreasing order of importance:

1. **(E1, minor gap in §0)** Thm 33.0(a) says "the coefficient of `b_π` in `θ^{(a_π)}` *is* the product over the blocks of
   the coefficients …" (a graded identity), but Prop. 33.4 proves only the ungraded identity `c_π(1) = ∏ c_{π_k}(1)` and
   "`c_π = 1 ⟺` all `c_{π_k} = 1`". Closing it is one line: the restriction has exactly one composition factor
   contributing to `e(j_π)`, so `qdim e(j_π)L(i_π) = q^s ∏_k qdim e(j^{(k)})L(l(β_k)^{m_k})` for a shift `s`, and
   bar-invariance of both `c_π` and `∏c_{π_k}` forces `s = 0`.
2. **(E2, framing)** §0 "What this means for the brief", §8(b), §10: "the extremal-word route … cannot give all orders"
   is true for roots with `2γ ≰ ν` but, for the roots 29.A needs with `m ≥ 2` in the six project cases, `l(γ)` is
   two-sided extremal (indeed `L_γ` is homogeneous) in **every** order [computed, R33 §5.2]. The qualification is in
   §P′ but missing in the three summaries.
3. **(E3, framing)** P33.5 presents `29_tri.py` on D_5 ω_5 with order `(2,4,5,1,3)` as a test "on an order whose
   highest-root cuspidal is not homogeneous"; in D_5 ω_5 that root occurs only with `m = 1`, so the test exercises
   Lemma 33.6 and the dictionary, not Lemma 33.7/Prop. 33.11.
4. **(E4, citation slips)** KR subsection numbers in §1.2 are off by two: (D1) "§3.4" should be §3.6 (divided power
   functors, `P(i^n) ≅ [n]!P(i^{(n)})`); (D3) "§3.1" should be §3.3 (definition of `P_L`); (D6) "§3.3" should be §3.5
   (induction/restriction). §8(d) "KR §6.2" should be §6.3 (and the explicit statement of the natural-order hypothesis
   for KR Lemma 8.3/Prop. 8.4 is KR §8.2: "From now on we always assume that the elements of `I` are naturally ordered").
5. **(E5, table header)** §6 table: "(b)(ii): KR natural order (= project alphabet)" — for the D rows it is the reversed
   alphabet (the cells say so).
6. **(E6, code remark)** a non-good Lyndon word fed to 33_lib makes it crash (`KeyError` on the co-standard factor)
   rather than fail the certificate; detection works, but "every result is checked" should mention it.

Not errors, but worth stating in 33: Prop. 33.11's non-trivial branch (`|Pat| = 2`) never occurs in the project's cases
(all needed cuspidals homogeneous in all orders); Leclerc's Prop. 26 (convexity) is attributed to Rosso and not proved in
Leclerc — 33 lists Rosso as not read, correctly.

## 11. Repair list for 33 (I edited nothing in 33)

* R1 (E1): add to Prop. 33.4(iii): "Graded: `qdim e(j)L(i_π) = q^s∏_k qdim e(j^{(k)})L(l(β_k)^{m_k})` (the factor of (i)
  is unique up to shift `s`); since `c_π` and `∏_k c_{π_k}` are bar-invariant, `s = 0` and `c_π = ∏_k c_{π_k}`." Or
  write "at `q = 1`" in §0(a).
* R2 (E2): in §0 ("What this means for the brief"), §8(b), §10 add: "for every root with `2γ ≤ ν` in the six project
  cases `L_γ` is homogeneous in every order (R33 §5.2), so there the extremal-word route would work; it fails only for
  roots that 29.A needs with `m = 1`".
* R3 (E3): reword P33.5's outcome: "confirms Lemma 33.6 (`κ = 1`) and the dictionary at the KLRW level for a
  non-homogeneous cuspidal (it enters D_5 ω_5 only with `m = 1`)".
* R4 (E4): KR §3.4 → §3.6 in (D1); §3.1 → §3.3 in (D3); §3.3 → §3.5 in (D6); §6.2 → §6.3 in §8(d); add KR §8.2 to (C6)
  and §8(d).
* R5 (E5): §6 table header as in §9 above.
* R6 (E6): §7.1: "a wrong Lyndon word is detected by a crash (KeyError) of the co-standard step, a wrong character by
  the certificate" (R33 §6).
* R7 (optional): record in §5/§6 the finding of R33 §5.2 (all needed cuspidals homogeneous in the six cases) and the
  end-to-end tests of R33 §7 (D_4 `ν = (2,4,2,2)` in all 24 orders; D_5 `ν = (2,2,4,2,2)` in all 120 orders; D_5
  `(2,4,4,2,2)` in the non-homogeneous order `(2,4,5,1,3)`). The first two cover, in every induced order, every root with
  a coefficient 2 that 29.A needs with `m = 2` in D_6 ω_6 and E_6 ω_1 except `(1,1,1,2,1,1)` of E_6.
* R8 (status): STATUS row 33 may say "refereed (R33): proofs correct, minor repairs R1–R6"; the theorem for the six
  cases stands modulo the literature listed in R33 §9.

## 12. What I verified independently, and what I could not check

**Verified independently**
* [proved] every proof of 33 §§3–5 and Lemma 33.9, line by line (§1); the proof of Thm 33.0 from them; 29 Lemma 29.4's
  steps (re-read, no error).
* [lit, read verbatim in my own downloads] every statement 33 cites from KR, Leclerc, BKM, Kleshchev, with
  hypotheses, conventions and numbering (§2); the quotations in 33 are exact.
* [computed, own code] good Lyndon words; ungraded cuspidal characters by a method independent of Leclerc's algorithm;
  `κ = 1`; Pat and the vertex property; the root-power counts; all equal to 33's — D_4, D_5, D_6 all orders all roots;
  six project cases all orders (roots with `2γ ≤ ν`, every needed `m`); D_7 ω_7 all orders; samples of E_6 (all roots),
  D_8 ω_8, E_7 ω_7 (§13 for the final numbers); KR §8.7's D_5 example reproduced; 33's D_5/D_6 statistics
  (non-homogeneous, neither-side extremal) reproduced.
* [computed] the scope claims (§4).
* [computed] negative controls for 33's certificate and for my method (§6).
* [computed] an end-to-end test of `(f-UT)_ν` from Lusztig's form alone (§7), with negative controls.

**Not checked**
* The geometric input of VV Thm 4.5 and 30's literature (refereed in R30, R30b; not re-read).
* Rosso's convexity of the Lyndon order (Leclerc Prop. 26 — not proved in Leclerc) and Papi's theorem; McNamara's Thm
  3.1 (behind BKM Thms 2.8–2.9); the proof of BKM Thm 4.2/Cor. 4.3 in detail (read, looks standard); KL Cor. 3.9.
* The crystal fact used to normalise my characters (Khovanov–Lauda; Kleshchev's Lemma 2.28 is stated in affine type) —
  it only normalises my check; the two normalisations (from the right and from the left) always agreed, and agreement
  with 33's independently certified graded characters is a cross-check of it.
* 33's E_7 ω_7 (all 5040 orders) and D_8 spin (all 40 320 orders) runs were not repeated in full (samples only; in the
  E_7 sample my method could not handle the three largest roots, more than 600 000 words each, so those were not
  recomputed by me at all); 33's
  D_9 sample and `33_lexonly.py` were not re-run (one example of §5 checked: `l(γ)` and the true `Pat = {a}`).
* The graded characters themselves (my method is ungraded); the graded statements needed follow from the ungraded ones
  by bar-invariance (§1.14).
* My computations modulo `2^61 − 1` (characters) and `2^31 − 1` (`R33_e2e_np.py`) read only small integers; a false
  result would need a coincidence modulo the prime (not excluded by a second prime).

**Rules.** I edited no file that is not mine; nothing under `klrw/` was touched; no package installs; no git command
was run. One foreground command (a 4-process run of `R33_e2e_np.py`) was refused by the permission system; I re-ran it
single-process under the watchdog instead. I stopped two jobs of my own (`R33_cusp.py E 6 all`, too slow, replaced by a 102-order sample, partial log
`cusp_E6_all_stopped.log`; `R33_e2e.py D 5 all`, after 26 orders, continued by the faster numpy version). No other
process was touched.

## 13. Late results, still running, files

* Finished after the first draft: D_8 ω_8 sample (102 orders, 0 discrepancies), E_6 all roots sample (102 orders, 0
  discrepancies, 64 non-homogeneous pairs), E_7 ω_7 sample (32 orders, 45 roots, 0 discrepancies) — rows in §5.2;
  the `|Pat| > 1` end-to-end stress test (passes) — §7.
* `R33_cusp.py E 6 all` was stopped by me after 997 s (too slow for all 720 orders with all 30 roots); replaced by the
  102-order sample. `R33_e2e.py D 5 all 2,2,4,2,2` (exact version) was stopped by me after 26 orders (all passed); the
  remaining 94 orders were given to the faster numpy version (`R33_logs/R33_batch3.sh`, log
  `e2e_np_D5_22422_rest.log`).
* D_5 `(2,2,4,2,2)` remaining orders: **all 94 pass** (log `e2e_np_D5_22422_rest.log`, 2394 s, corrections of degree ≤ 6,
  minimum precision 24). Together with the 26 orders of the exact run: `(f-UT)_{(2,2,4,2,2)}` holds in **all 120 orders
  of D_5** (union of the three logs checked by script: 120 distinct orders, none missing).
* **Nothing of mine is running.**

**Files (all mine).** Report `proofs/R33_referee.md`. Scripts `proofs/checks/R33_lib.py`, `R33_cusp.py`,
`R33_scope.py`, `R33_negctl.py`, `R33_e2e.py`, `R33_e2e_np.py`, `R33_extremal.py`. Logs `proofs/checks/R33_logs/`:
`scope.log`, `cusp_D4_all.log`, `cusp_D5_all.log`, `cusp_D6_all.log`, `cusp_{A_5,A_6,A_7,D_5,D_6,E_6}_all_omega_*.log`,
`cusp_D7_w7_all.log`, `cusp_D8_w8_sample.log`, `cusp_E7_w7_sample.log`, `cusp_E6_sample100.log`,
`cusp_E6_all_stopped.log` (stopped by me), `extremal_D5.log`, `extremal_D6.log`, `negctl.log`, `negctl_larger.log`, `e2e_D4_all.log`,
`e2e_D5_22422.log`, `e2e_D5_22422_all.log` (stopped at 26 orders), `e2e_np_D5_22422_nat.log`, `e2e_np_D5_22422_rest.log`,
`e2e_np_D5_24422_o24513.log`, batch drivers `R33_batch1.sh`, `R33_batch2.sh`, `R33_batch3.sh`. Scratchpad (not durable): `R33_sources/`, `R33_work/thmnum.py`.
