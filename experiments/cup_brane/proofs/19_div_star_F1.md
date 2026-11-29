# 19 — (Div*) in the family F1, by term-by-term computation

## REVISION NOTES (2026-11-29, after the referee report R18 on 18 and the revision of 18; not a referee pass of 19)

* **2026-11-29, after the referee report `R19_referee.md`** (one referee pass by a separate agent of the project: no fatal and
  no repairable error, 8 cosmetic points C1–C8, 3 strengthenings S1–S3). C1–C7 applied in this file, C8 in 18: (C1) (H)(ii) is
  now stated for the inner linker `z` only (§1.2; R19 S3 and its four test words); (C2) wording of Lemma 2.7 (S1); (C3) Rule X′ =
  Rule X in F1 upgraded from computed to proved — new **Lemma 2.6′**, the referee's argument (R19 §B.1 item 13), checked line by
  line by the fixer, *proof supplied by the referee, not independently refereed* (§§1.4, 2.6, 9); (C4) new **Remark 2.4′** (R19 S1,
  computed on 5 words); (C5) notation in the second bullet below; (C6) what `19_local.py` does and does not check (§§3, 8, RESUME
  NOTES); (C7) Theorem 19.3 cites 18 Cor. 4.6′ for class C. Status labels updated to "R19: correct". No other change of the
  mathematics; nothing renumbered (the new numbers are 2.4′, 2.6′). The bullets below are the revision after R18, before R19.

**19 itself is not refereed** (before R19). Its mathematics (§§1–6, Theorems 19.1, 19.2, the proof of 19.3) is unchanged. What changed:
* **Citations of 18.** 18 has now passed one referee pass by a separate agent of the project (`R18_referee.md`: no fatal
  error) and was revised (`18_gluing_mult2.md`, REVISION NOTES). The six results Theorem 19.3 uses — 18 Prop. 4.1, Thm. 4.4,
  Prop. 4.5, Cor. 4.6, Prop. 5.2, Prop. 6.1 — were all judged correct by R18; none of their proofs was rewritten in the revision
  (Prop. 4.5: one sentence corrected, R18 C6; Thm. 4.4: statement adjusted for R18 R3, and under the pairing identity at the twin
  slot it is the refereed statement). Theorem 19.2 uses 18 Prop. 4.1 (refereed, unchanged). So Theorems 19.2, 19.3 are now
  "modulo refereed results of 18" instead of "modulo unrefereed results".
* **Hypotheses added to 18 by the revision, checked where 19 uses them** (Thm. 19.3, class C, at the twin slot `b`, word `w_{≤b}`):
  (★) — 18 R1: (★) is proved when the prefix at the twin slot is multiplicity-free (18 Prop. 3.0(a)); **in F1 the prefix at the
  twin slot is multiplicity-free, so (★) is proved there** (with `h = −r_cÊ`, the `h` of §1.4, where 19 already derives (★) from 06
  Thm. 6.2 in the same way). (E), exchange shape — 18 R2: `−r_cÊ` is one bracket of the exchange `(y b)` at the twin slot `b`
  (i.e. 19's `(a n)` for the word `w_{≤b}`), no two strands of one colour crossing *(first written "`(a b)`", which mixed the
  notations of Theorem 19.1 and of class C; R19 C5)*. `Q̃ = Q + (δQ)·h` — 18 R3: (H) implies the pairing identity at the twin slot (`P` is cubic in `x_n`, §1.3), so
  `δQ = e` (18 Lemma 4.2(c)) and the `Q̃ = [[Q, e·h],[0, Q]]` of Theorem 19.1 (e) is exactly hypothesis (i) of the revised 18 Thm.
  4.4. 18 Thm. 4.4's `γ_n`: a scalar (the coefficient of `Q_b` in the triangular expansion, `Q_b` linear in `x_b`).
* **Coverage (§7) brought into line with 18's corrected table** (R18 R4): a column "of which proved without 19" (both stack words in
  {A, C}; 18 Cor. 4.6′ — class C needs no (Div*)) is added; the text under the table is corrected (18's "proved" column is 4, 6, 6, 6,
  4, 4, 4, not 4 throughout). All numbers recomputed by `checks/F18_coverage.py` (logs `F18_logs/coverage.log`,
  `coverage_more.log`); the per-step lists of Theorem 19.3 are unchanged.
* **Remarks added, not used in any proof:** by 18 Cor. 4.6′ (post-referee, not refereed) class C words need no Theorem 19.1 at all;
  by 18 Remark 6.2 (post-referee) the `(a p)`-terms of 18 Prop. 6.1 vanish, consistent with Prop. 2.4 here. Notation (18 C8): in
  Theorem 19.3, `μ` is 18 Prop. 5.2's gluing coefficient, while `μ_X, μ_Y` (Theorem 19.2's `μ`) are the dot-lemma monomials; the edges
  entering 18 Prop. 5.2 are `μ_XR`, `μ_YR` (a datum "of normalisation `μ`", 16 Def. 1.3).

## RESUME NOTES (keep at the top; updated after every component)

* **State: complete.** Theorem 19.1 ((Div*) in F1: the edge, (Div)_Y, (Div)_X, `Z = e·h`) **[proved]** for every F1
  word satisfying (H) (§1.2), by the bracket calculus of 06 §3 + the dictionary (Lemma 2.5) + one identity per
  (equation, state of `a, z, z′`, target, bijection) (§§4–6). Consequences: Theorem 19.2 (one-stack data of F1 words) and
  Theorem 19.3 (gluing maps of the steps with both stacks in the classes A/B/C) **[proved, modulo 18's results
  named there — refereed in R18 since; see REVISION NOTES]**. 19 was refereed in R19 (no error; 8 cosmetic points, applied).
* **Findings.** (1) In F1 the division edge of 18 Thm. 2.8 is **not** the bare move: `R = β(I→I+n;1) + R₁`,
  `R₁(I) = −r_c λ ε_a ε_z [x]_{I→I−a+z+n}` for `a ∈ I ∌ z` (Prop. 2.4). (2) Rule D and Rule X (= Rule X′ in F1: computed, and
  after R19 proved by the referee's argument, Lemma 2.6′)
  are correct in every F1 configuration satisfying (H) — no counterexample, no correction. (3) `c = 0` works. (4) The
  products `X3·X^ψ`, `X4·X^ψ` vanish identically (§6).
* **Checks (all exact, own scripts, negative controls):** closed forms (`19_closed.py`), dictionary (`19_dict.py`), weight
  table (`19_wtable.py`, 75 rows on 49 words), proof model without the algebra (`19_engine.py`, 49 words; it derives the
  contributions from the label positions), the arithmetic of the 98 local identities with the contributions as transcribed
  from the text (`19_local.py`, symbolic; it does not re-derive the contributions — R19 C6), the assembled `[D,𝔨] = Q̃` in the KLRW algebra (`19_assembled.py`: 33 words,
  `2132`, `2312` and 28 words not among 18's 26, incl. `E_6`, `D_6`, `D_7`, `sl_8`), coverage (`19_coverage.py`).
* Scripts: `checks/19_*.py`; logs `checks/19_logs/`. Nothing running at hand-back.

---

## 0. Summary

Front 18 reduced the one-stack homotopies of a twin slot to the single statement (Div*) (18 Prop. 3.6) and computed it
on the 26 F1 stack words of seven cases. Here (Div*) is **proved** for every word of the family F1 (one twin pair
`(a, n)` in all, `n` the last slot) under a local hypothesis (H) that holds for every F1 stack word of a minuscule poset.
The proof is a direct computation: every map of the problem is written as a combination of the labelled brackets of
06 §6.1 with rational coefficients in `ζ = x_a − x_n` (Lemmas 2.2–2.5), products are computed by the product rule
(06 Prop. 3.5) in an endpoint form (Lemma 2.1), spectator slots drop out by a Koszul-sign lemma (Lemma 2.7), and what
remains is, for each of the 8 states of `(a, z, z′)` on each side, a short list of polynomial identities (§§3–6).
As a consequence the adjacent gluing maps of 18's coverage table "proved modulo (Div*) in F1" (after R18: "modulo
(Div)_X / (Div)_Y in F1") are proved to be anti-chain maps (Theorem 19.3), up to the results of 18 that the assembly uses
(refereed in R18).

## 1. Setting, hypotheses, statement

### 1.1 Notation

Everything as in `PROOFS.md` §1, `README_FOR_PROVERS.md`, 06 §§1–6, 18 §0 (first-then products, `[d, X] = dX + Xd`).
A word `u = u′·n` (slots `1, …, n`, innermost first), red colour `k`. `C(u) = Cone(F : C_R → C_L)`, `C_L` = vertices
`I ∌ n`, `C_R` = vertices `I ∋ n` (05 Prop. 3.3; `PROOFS` Thm. 12(b)); `d_L`, `d_R`, `F` the components of the tree
differential `D` inside `C_L`, inside `C_R`, and `C_R → C_L`.

**Family F1.** The colour `c := c(n)` occurs exactly twice in `u`, at slots `a < n`; every other colour occurs once.

For a vertex `I` and a slot `s`: `ε_s(I) := (−1)^{#{i∈I : i>s}}` (on `C_R` the slot `n` is counted); at a fixed source `I`
we write `ε_s := ε_s(I)` and `σ_{st} := ε_sε_t`. `A := [a∈I]`, `Z := [z∈I]`, `Z′ := [z′∈I]` (Iverson brackets) describe the
*state* of `I`; "state `AZZ′`" means e.g. `101` = (`a ∈ I`, `z ∉ I`, `z′ ∈ I`). `I+s := I∪{s}`, `I−s := I∖{s}`.

### 1.2 The hypothesis (H)

**(H)** (i) Among the slots `a < y < n` there are exactly two, `z < z′`, of colour adjacent to `c` (the *linkers*);
(ii) the inner linker `z` is *free*: `c(z) ≠ k`, and no slot `y < z` other than `a` has colour equal or adjacent to `c(z)`;
(iii) among the slots `y < a` and the red strand `W`, exactly one strand `ℓ₀` has `q_{aℓ₀} ≠ 1`
(06 Def. 3.4): either `ℓ₀ = W` (then `c = k`) or `ℓ₀ = y₀`, a slot with `c(y₀) ∼ c` (then `c ≠ k`).

*(Revised after R19, C1/S3.)* The first version required in (ii) that `z′` be free as well. That clause is never used: no term
raises `z′`, and no weight below contains a pair `{z′, ℓ}` with `ℓ` not moved by the other factor (R19 §B.1 item 14). The referee
found Theorem 19.1 exact on four words violating it [computed by the referee, `checks/R19_logs/violate.log`, `violate2.log`]:
`42132`, `21432` (A_4, red 2; `z′` not free), `12342` (D_4, red 4; `c(z′) = k`), and `42312` (A_4, red 2), where only the
*outer* linker is free — there the free linker plays the role of `z` with `z > z′`, and the sign bookkeeping of the text, which
assumes `z < z′`, would have to be redone, so that case is computed only. (i) and (iii) are needed (R19: with three linkers, (b),
(c) fail in every state; without (iii) Rule D, Rule X are not defined).

*Consequences used below.* The slots of colour adjacent to `c` are exactly `y₀` (if any), `z`, `z′` (no slot follows `n`);
`c(z) ≁ c(z′)` (two neighbours of `c` in the Dynkin forest are never adjacent, and `c(z) ≠ c(z′)` since in F1 every colour other
than `c` occurs once; R19 §B.1 item 1; first version: "by (ii) for `z′`"); `q_{zℓ} = 1` for every strand `ℓ` inner to `z`
other than `β` (the strand of `a`) (first version: "and the same for `z′`"); the strands `ℓ` with `q_{nℓ} ≠ 1` are `a, ℓ₀, z, z′`.

**Lemma 1.1 [proved].** Every F1 stack word of a minuscule poset (more generally: every F1 word satisfying the pairing
identity `δ_{c(j),k} + A_j − 2N_j = 1` at `j = a, n` and at the linkers) satisfies (H).
*Proof* (as 18 Lemma 2.1, reproduced). `A_j` = number of slots `y < j` with `c(y) ∼ c(j)`, `N_j` = number with `c(y) = c(j)`.
(i) `N_a = 0`, so `δ_{c,k} + A_a = 1`; `N_n = 1`, so `δ_{c,k} + A_n = 3`; the slots of colour `∼ c` in `(a, n)` number `A_n − A_a = 2`.
(ii) A linker `w` has `N_w = 0` (F1), so `δ_{c(w),k} + A_w = 1`; `A_w ≥ 1` because `a < w` and `c(a) = c ∼ c(w)`; hence `A_w = 1`,
`c(w) ≠ k`, and `a` is the only earlier slot of equal or adjacent colour. (iii) `δ_{c,k} + A_a = 1`: either `c = k` and no slot
`< a` is adjacent to `c` (`ℓ₀ = W`), or `c ≠ k` and exactly one is (`ℓ₀ = y₀`). ∎ (Checked on every F1 word of 17 cases,
`checks/19_coverage.py`, "(H) holds wherever needed: True".)

### 1.3 The polynomials

`x_ℓ` is the dot on the strand labelled `ℓ` (06 Def. 3.1; labels = slots of the source vertex of the whole product, and
`W`). Put `λ := lc_a`, `t := t_{c,c(z)}`, `t′ := t_{c,c(z′)}`, `s := t_{c(z),c}`, `s′ := t_{c(z′),c}`, and

    p(X) := λX + π   with  (λ, π) = (u_c, 0) if ℓ₀ = W,  (t_{c,c(y₀)}, t_{c(y₀),c} x_{y₀}) if ℓ₀ = y₀;
    for u ∈ {a, n}:  p_u := p(x_u),   q_u := t x_u + s x_z = q_{uz},   q′_u := t′x_u + s′x_{z′} = q_{uz′};
    ζ := x_a − x_n,   ζ′ := x_n − x_a = −ζ;   P := r_c² p_n q_n q′_n,   q_4 := t′q_n + t q′_a.

By (H) and 06 Def. 3.4: `P = ∏_{ℓ≠n} q_{nℓ}` (the bigon of `n`, 14 §0), `P_a = p_a` (the bigon of `a` with everything inner to it),
`P_z = q_a` (the bigon of the free linker, 18 §2.1; `P_{z′}` is not used, and equals `q′_a` when `z′` is free too). We write
`r := r_c`.

**Definition 1.2.** `Q := ⌊P/ζζ′⌋_{x_n}` (Euclidean division in `x_n`; 14 §0, 16 Def. 1.2), `e` := its `x_n`-coefficient
(16 Def. 1.2 as repaired after R16).

By (L0)–(L1) below, `e = −r²λtt′` and `Q = −r²(λt q′_n + tt′ p_a + λt′ q_a)`.

### 1.4 The maps

* `d_L, d_R, F`: the tree formula (`PROOFS` §1.4; `NOTES.md` §2; `formula.py`).
* `h : C_R → C_L` the block of 06 Def. 6.2's comparison map `G` for the word `u`: `G = [[ζ, h],[0, 1]]` (blocks `C_R, C_L`),
  `h(I) = ε(I,{(a,n)})(−r)[x]_{I→I−n+a}` for `a ∉ I`, `0` for `a ∈ I`. By 06 Thm. 6.2 (refereed, Tier 1) `d_ΦG = Gd`, whose
  `C_R → C_L` block is (★) `Φ_n = ζF + hd_L − d_Rh` (`d_Φ = d_L` on `C_L` and `= d_R` on `C_R` except for the component `Φ_n`,
  since no two strands of one colour cross in any other move). This is the `h` of 18 §§3.6, 4.3 (18 Prop. 4.5's proof:
  `h = −r_cÊ`; it is 18 Prop. 3.0(a), the argument R18 found missing in 18 and supplied — the same as here), and it equals 11's
  transport row [computed, `19_closed.py` (d)].
* `R : C_L → C_R` the division edge of 14 Def. 3.2 / 18 Def. 2.0 with the innermost free linker `z`:
  `R := ζ′^{−1}(Ψ − d_Lk + kd_R)`, `Ψ(I) = 𝒟(std I → std(I+n))`, `k = −rκ_z`, `κ_z(I) = ε_z(I)[x]_{I→I+z+n}` (`z ∉ I`).
  That the division is exact is 18 Thm. 2.8; in F1 it is re-proved here with an explicit quotient (Prop. 2.4).
* `H^Y := ` Rule D (16 §3.1 with R16's repair: `e` as in Def. 1.2; in F1 there are no completion terms, as `u′` has no twin
  pair). `H^X := ` Rule X (16 §3.2, its four terms X1–X4 with 16's signs). They are listed in bracket form in §2.6.
  *Rule X′* (`εσ(Rule D)ε`, 16 §3.2′) coincides with Rule X at every source of every F1 word satisfying (H) **[proved: Lemma
  2.6′ — proof supplied by the referee (R19 §B.1 item 13), not independently refereed]** [also computed: 45 words, `19_closed.py`
  (f); in the assembled check, `19_assembled.py`; by the referee with an own σ on 18 words, `R19_logs/sigma.log`]; the theorem is
  stated and proved for Rule X. *(First version: "verified only by computation"; R19 C3.)*

### 1.5 The statement

**Theorem 19.1 [proved; R19: correct].** Let `u = u′·n` be an F1 word satisfying (H). Then:
(a) `Ψ − d_Lk + kd_R ∈ ζ′·Hom(C_L, C_R)` with quotient `R = R^ψ + R₁`, where `R^ψ(I) = β(I→I+n; 1)` (the bare move of `n`,
    klrw basis braid) and `R₁(I) = −rλσ_{az}[x]_{I→I−a+z+n}` if `a ∈ I ∌ z`, `0` otherwise; `d_LR + Rd_R = 0`.
(b) (Div)_Y: `RF + d_LH^Y + H^Yd_L = Q·id` on `C_L`.
(c) (Div)_X: `FR + d_RH^X + H^Xd_R = Q·id` on `C_R`.
(d) `Z := FH^Y + H^XF = e·h` (maps `C_R → C_L`).
(e) Hence (Div*) (18 Prop. 3.6): `𝔨 := [[H^X, 0],[R, H^Y]]` (rows: from `C_R`, from `C_L`; columns: to `C_R`, to `C_L`)
    satisfies `[D, 𝔨] = Q̃ := [[Q, e·h],[0, Q]]` on `C(u)`.

*Proof of (e) from (a)–(d).* `D = [[d_R, F],[0, d_L]]`. Block multiplication (first-then): `(D𝔨 + 𝔨D)_{RR} = d_RH^X + FR + H^Xd_R`,
`(…)_{LL} = d_LH^Y + RF + H^Yd_L`, `(…)_{LR} = d_LR + Rd_R`, `(…)_{RL} = FH^Y + H^XF`. ∎ (This is 18 Prop. 3.6 (b) with `c = 0`.)

The rest of the file proves (a)–(d). Every coefficient is explicit; the only inputs are the relations, (F1), (F1′), 06
Props. 3.2, 3.3, 3.5 (Tier 1, R06), `PROOFS` Lemma 1, 01 Def. B.10 (the klrw basis braid), the tree formula.

## 2. Tools

### 2.1 Brackets and the product rule in endpoint form

A *labelled state* is an ordering of `{1,…,n} ∪ {W}` (06 Def. 3.1). For a vertex `J` and `τ ∈ {1, x}`, `x := (a n)`, the
labelled state `(J, τ)` puts the label `ℓ` at the position of the slot `τ(ℓ)` of `std J` (`pos_J(t) = +t` if `t ∈ J`, `−t`
otherwise, `W` at `0`). The bracket `[τ]_{I→J} := 𝒟(std I → (J, τ))` (06 §6.1). **In F1 the only colour-preserving bijections of
the slots are `1` and `x`.** For two labels `ℓ, ℓ′` and a labelled state `s` write `ord_s(ℓ, ℓ′)` for their order in `s`.

**Lemma 2.1 [proved].** (a) *(Endpoint form of 06 Prop. 3.5.)* For labelled states `s, s′, s″`,
`𝒟(s→s′)𝒟(s′→s″) = W(s,s′,s″)·𝒟(s→s″)` with `W(s,s′,s″) = ∏ q_{ℓℓ′}` over the pairs with `ord_s = ord_{s″} ≠ ord_{s′}`.
(b) *(Iterated form.)* If `g_{i_1}(s_0)g_{i_2}(s_1)⋯g_{i_l}(s_{l−1})` is any word (not necessarily reduced) in the generators
`g` of 06 Def. 2.2 along `s_0 → s_1 → ⋯ → s_l`, it equals `∏_k q_k · 𝒟(s_0 → s_l)`, where `q_k = q_{ℓℓ′}` if the pair `{ℓ, ℓ′}`
exchanged by the `k`-th letter is inverted between `s_0` and `s_{k−1}`, and `q_k = 1` otherwise.
(c) A labelled polynomial slides through every bracket (06 Prop. 3.3); a polynomial `f` in the *slot* dots of a vertex `J`,
written after `[τ]_{I→J}`, equals `f^τ` written before it, `f^τ` = `f` with `x_t` replaced by the dot of the label `τ^{−1}(t)`
(for `τ = x`: `x_a ↔ x_n`).
*Proof.* (a) `inv(s,s′) ∩ inv(s′,s″)` consists of the pairs whose order changes from `s` to `s′` and again from `s′` to `s″`,
i.e. `ord_s ≠ ord_{s′} ≠ ord_{s″}`; with two possible orders this is `ord_s = ord_{s″} ≠ ord_{s′}`. (b) Induction on `l` with (a)
applied to `𝒟(s_0→s_{k−1})·g_{i_k}(s_{k−1})`, `g_{i_k}(s_{k−1}) = 𝒟(s_{k−1}→s_k)` (a one-letter reduced word). (c) 06 Prop. 3.3
and the definition of `(J, τ)`. ∎

In particular: a pair is counted only if **both** factors move it; a pair whose order at the two ends differs is never
counted. All weights below are obtained by listing, for the labels moved in both steps, their positions in `s, s′, s″`.

### 2.2 Localisation at `ζ²`

Every state of the algebra `A` of `u` has exactly two black strands of colour `c`; let `ζ² := Σ_s (x_{c,1} − x_{c,2})²e(s)`
(sum over all states `s`, `x_{c,1}, x_{c,2}` the dots of the two `c`-strands). It commutes with every generator: with dots; with
crossings of different colours and with `W` crossings by (R2); with a crossing of the two `c`-strands by 06 Lemma 1.1 (it is
symmetric in their dots). So `ζ²` is central in `A`, and by (F1′) it is a non-zero-divisor on every `e(s)Ae(s′)`. At a vertex `I`,
`ζ² e_I = ζ_I² e_I` with `ζ_I = x_a − x_n` (labelled dots).

**Lemma 2.2 [proved].** In the central localisation `𝒜 := A[ζ^{−2}]` the maps `e_IAe_J → e_I𝒜e_J` are injective, left
multiplication by `ζ_I` (hence by `ζ′_I = −ζ_I`) is invertible (`ζ_I^{−1} = ζ_I·ζ^{−2}`), and Lemma 2.1 holds verbatim with
coefficients in `Pol[ζ^{−1}]` (`Pol` = polynomials in the labelled dots and the parameters). *Proof.* Injectivity: `ζ²` is a
non-zero-divisor. Lemma 2.1 (a), (b) are identities in `A`; (c) extends because `[τ]·ζ^{−2} = ζ^{−2}[τ]` (centrality) and
`(ζ^2)^τ = ζ²`. ∎

So an identity `E = 0` between elements of `e_IAe_K` may be proved in `𝒜`; every map below is written in `𝒜` as
`Σ (coefficient in Pol[ζ^{−1}])·[τ]`, and every identity is proved by showing that the coefficient of each bracket
`[τ]_{I→K}` is identically zero (or equals the right-hand side). Linear independence of the brackets is not needed.

### 2.3 The cube in F1

**Lemma 2.3 [proved; checked: `19_closed.py` (a), (c), (d)].** In F1, with `V := I∖n` for `I ∈ C_R`:
(a) `d_L(I) = Σ_{j∈I} ε_j L_j(I)` (`I ∈ C_L`), `d_R(I) = Σ_{j∈I, j≠n} ε_j L_j(I)` (`I ∈ C_R`), `L_j(I) := [1]_{I→I−j}`.
(b) `F(I) = X^ψ(I) + Σ_{j∈{z,z′}∩I, a∉I} c_j(I)·T_j(I)`, where `X^ψ(I) = β(I→I−n; 1)` (the elementary move of `n`),
    `T_j(I) := [x]_{I→I−j−n+a}`, `c_j(I) := −r t_{c,c(j)} ε_a(V)ε_j(V) = −r t_{c,c(j)} σ_{aj}`.
(c) `h(I) = rε_a[x]_{I→I−n+a}` for `a ∉ I` (`ε(I,{(a,n)}) = ε_a(V) = −ε_a`), `0` for `a ∈ I`.
*Proof.* (a) `u′` has no pair, so the tree formula of `u′` is `δ₀`; at `I ∈ C_L` no pair `(a, n)` is available (`n ∉ I`), so
`D(I) = δ₀(I)`. The move `m_j(I)` (`PROOFS` Lemma 1: `j` crosses `W` and the slots `< j`, unique reduced word) crosses no strand of
its own colour (for `j = a` the only other `c`-strand is at `±n`, outside), so `m_j = L_j` (06 Prop. 3.2); the sign is
`(−1)^{#{i∈I:i>j}}` (`PROOFS` Prop. 2). On `C_R` the same holds for `j < n`. (b) The configurations at `I ∈ C_R` with
target in `C_L`: the mover `n` with `F = ∅` (sign `+1`, `n` is the largest slot), and the mover `j` with `F = {(a,n)}`, admissible
iff `(a, n)` is linked to `j`, i.e. `a < j < n`, `c(j) ∼ c`: `j ∈ {z, z′}` by (H). Its coefficient is
`κ(I; j, F)(−1)^{[x_p∈I]} r t_{c,c(x_p)}` with connector `x_p = j ∈ I`; `κ = ⟨ξ_J, ι_jθ_Fξ_I⟩`: `θ_F` replaces `ξ_n` (the last factor) by
`ξ_a`, sorting costs `ε_a(V)`; `ι_j` then costs `(−1)^{#{i∈V+a: i>j}} = ε_j(V)`. The basis braid of this term (`α`: `+n → +a`,
`β`: `−a → −n`, `j`: `+j → −j`) has no crossing of the two `c`-strands (`α` stays right of `W`, `β` left), so it is `T_j` (06 Prop. 3.2).
Finally `ε_s(V)ε_t(V) = ε_s(I)ε_t(I)` for `s, t < n`. (c) 06 Def. 6.2 for `u`: `𝔓 = {(a,n)}`, `γ_{{p}} = −r`,
`ε(I,{p}) = ⟨ξ_{I_F}, θ_pξ_I⟩ = ε_a(V)`; `[σ_F]` = `[x]_{I→I−n+a}`. And `ε_a(V) = −ε_a(I)` (`n > a` is dropped). ∎

### 2.4 The edge

**Proposition 2.4 (Theorem 19.1 (a)) [proved; checked: `19_closed.py` (b), control "bare R differs"].** Put
`T := X − d_Lκ_z + κ_zd_R` with `X(I) := [x]_{I→I+n}`. Then `T(I) = λζ′σ_{az}[x]_{I→I−a+z+n}` if `a ∈ I ∌ z`, `T(I) = 0`
otherwise; hence `Ψ − d_Lk + kd_R = ζ′(R^ψ + R₁)` and `R = R^ψ + R₁`. Moreover `d_LR + Rd_R = 0`.
*Proof.* By the dictionary (Lemma 2.5 (Ψ)) `Ψ = ζ′R^ψ − rX`; `−d_Lk + kd_R = r(d_Lκ_z − κ_zd_R)`; so
`Ψ − d_Lk + kd_R = ζ′R^ψ − rT`. Compute `T(I)`; `κ_z(I) = ε_z(I)[x]_{I→I+z+n}` is a bracket (no two `c`-strands cross:
18 Rem. 2.7). `ε^R_j` denotes the sign of `d_R` (it counts `n`).
*`z ∈ I`.* `κ_z(I) = 0`, and `κ_z(I−j) = 0` for `j ≠ z`; so `T(I) = X(I) − ε_z(I)ε_z(I−z)·L_z(I)[x]_{I−z→I+n}` with
`ε_z(I−z) = ε_z(I)`. Weight of `L_z·[x]` (Lemma 2.1 (a)): the label `z` goes `+z → −z → +z`. For an unmoved label `ℓ` the pair
`{z, ℓ}` is counted iff `|pos ℓ| < z`; these are the slots `< z` other than `a` and `W`, all with `q_{zℓ} = 1` by (H)(ii). For `β`
(at `pos_I(a)`, `|pos_I(a)| = a < z`): its order with `z` is `(β,z)`, `(z,β)`, and at the end `β` is at `+n`, right of `z`: end orders
differ, not counted. `{z, α}`: `L_z` does not move it. Pairs without `z` are moved by `[x]` only. So the weight is `1`,
`L_z·[x]_{I−z→I+n} = X(I)`, and `T(I) = 0`.
*`z ∉ I`.* `T(I) = X(I) − Σ_{j∈I} ε_j(I)ε_z(I−j)·L_j(I)[x]_{I−j→I−j+z+n} + Σ_{j∈I+z} ε_z(I)ε^R_j(I+z+n)·[x]_{I→I+z+n}L_j(I+z+n)`.
* `j = z` (last sum): sign `ε_z(I)ε^R_z(I+z+n) = ε_z(I)·(−ε_z(I)) = −1`. Weight: `z` moves `−z → +z → −z`; unmoved `ℓ` with
  `|pos ℓ| < z` have `q_{zℓ} = 1`; `α` (`−n → pos_I(a)`) stays left of `z` in `s` and `s′`, `β` (`pos_I(a) → +n`) stays right of `z` in `s` and
  `s′`: not moved by `κ_z` relative to `z`, not counted. So the term is `−X(I)`.
* `j ∈ I`, `j ≠ a`: both paths end in `(I−j+z+n, x)` (in path 2 the slot `j` holds the label `j`). The pairs moved by both
  factors contain `j` and one of `α, β, z`. By (H), `q_{jα} = q_{jβ} ≠ 1` only for `j ∈ {y₀, z′}`, and `q_{jz} ≠ 1` only for `j > z`.
  `j = y₀ < a`: `L_j` moves `j` only past labels at `|pos| < y₀`, and `α, β` are always at `±a, ±n`. `j = z′`: path 1 —
  `{z′, α}` is not moved by `L_{z′}` (`α` at `−n`); `{z′, β}`: orders `(β,z′)`, `(z′,β)`, `(z′,β)` (`β` ends at `+n`, `z′` at `−z′`): end orders
  differ. Path 2 — `{z′, α}`: `κ_z` keeps `α` left of `z′` (`−n`, then `pos_I(a)`); `{z′, β}`: end orders differ as before. `j > z`,
  `{j, z}`: end orders `(z, j)` (`−z < +j`) and `(j, z)` (`−j < +z`) differ. So both weights are `1`; the signs are
  `−ε_j(I)ε_z(I−j) = −ε_jε_z(−1)^{[j>z]}` and `+ε_z(I)ε^R_j(I+z+n) = ε_zε_j(−1)^{[z>j]+1}`, which are opposite: the two terms cancel.
* `j = a ∈ I`: path 1 lowers `β` (`+a → −a`), then `κ_z(I−a)` takes `α` to slot `a` (`−a`) and `β` to `+n`: the pairs counted are
  `{β, ℓ}` with `−a < pos ℓ < a` (`β`: `+a`, `−a`, `+n`), i.e. the slots `< a` and `W`: weight `P_a = p_a`. Path 2: `κ_z(I)` takes
  `α` to `+a`, `β` to `+n`; lowering slot `a` lowers `α` to `−a`: counted `{α, ℓ}` with `−a < pos ℓ < a` (`α`: `−n`, `+a`, `−a`): weight
  `p_n`. Both end in `(I−a+z+n, x)`. Signs: `−ε_a(I)ε_z(I−a) = −σ_{az}` and `+ε_z(I)ε^R_a(I+z+n) = +σ_{az}` (`z, n > a` are added).
  Sum: `σ_{az}(p_n − p_a)[x] = λζ′σ_{az}[x]` (L2).
Hence `T` is as stated, and `Ψ − d_Lk + kd_R = ζ′R^ψ − rλζ′σ_{az}[x]_{I→I−a+z+n} = ζ′(R^ψ + R₁)`; cancel `ζ′` (F1′).
*Anti-chain.* `d_LΨ + Ψd_R = 0`: for `j ∈ I` the two paths (lower `j`, raise `n`) carry the same bracket (`α` at `∓n` is crossed
by neither move of `j`, so no pair is moved by both factors) and the signs `ε_j(I)`, `ε^R_j(I+n) = −ε_j(I)`. `ζ′` commutes with
`d_L, d_R` (Lemma 2.1 (c): `d_L, d_R` do not relabel). Then `ζ′(d_LR + Rd_R) = d_LΨ + Ψd_R − d_L²k + d_Lkd_R − d_Lkd_R + kd_R² = 0`
(`d_L² = 0 = d_R²`: `PROOFS` Thm. 5, the colours of `u′` being distinct), and `ζ′` is cancelled (F1′). ∎

**Remark 2.4′ (more general form; R19, strengthening S1) [computed on 5 words by the referee, `checks/R19_logs/edge_general.log`;
not proved here].** For every F1 word with a free linker `z` — without (H)(i), (iii) — the closed form of Prop. 2.4 holds with
`λ` replaced by the divided difference `δP_a := (P_a(x_n) − P_a(x_a))/ζ′` (`P_a` the bigon of `a` with everything inner to it;
under (H), `δP_a = λ`): `R = R^ψ + R₁`, `R₁(I) = −r·δP_a·σ_{az}[x]_{I→I−a+z+n}` for `a ∈ I ∌ z`, `0` otherwise. The referee's
words: `12342` (D_4, red 2), `21342` (D_4, red 2), `42312` (A_4, red 2), `123452` (D_5, red 2), `1231` (A_3, red 1) — one or three
linkers, `deg P_a = 2`, inner linker not free; `R^ψ` alone fails. R19 observes that the proof above uses (H) only through the
freeness of `z` (in the case `j = a` the two paths carry `P_a(x_β)` and `P_a(x_α)`); that argument is not written out here.

### 2.5 The dictionary

The klrw basis braid `β(I→J; σ)` of 01 Def. B.10 (`PROOFS` §1.4) is the insertion-sort word: for `p = 1, …, N` the strand that
starts at position `p` moves left past those strands that start to its left and end to its right (the factor
`(p−1, …, p−ℓ_p)` acts on positions `≤ p`, and by induction the first `p−1` positions are then sorted by target).

**Lemma 2.5 (dictionary) [proved; checked in the algebra: `19_dict.py`, every source of 45 words; the bigon factors are
necessary: dropping them fails wherever they are `≠ 1`].** In `𝒜`, at a source `I`:

| name | source | element | equals |
|---|---|---|---|
| (Ψ) | `I ∈ C_L` | `ζ′·R^ψ(I)`, `R^ψ = β(I→I+n;1)` | `[1]_{I→I+n} + r[x]_{I→I+n}` |
| (Φ) | `I ∈ C_R` | `ζ·X^ψ(I)`, `X^ψ = β(I→I−n;1)` | `[1]_{I→I−n} + r[x]_{I→I−n}` |
| (D3) | `I ∈ C_L`, `a,z ∉ I` | `ζ′·β(I→I+z; x)` | `[x]_{I→I+z} + r q′_n^{1−Z′}[1]_{I→I+z}` |
| (D4) | `I ∈ C_L`, `a ∉ I` | `ζ′·β(I→I+a; x)` | `[x]_{I→I+a} + r q_n^{1−Z}q′_n^{1−Z′}[1]_{I→I+a}` |
| (X3) | `I ∈ C_R`, `a ∉ I` | `ζ·β(I→I+a; x)` | `[x]_{I→I+a} + r q_a^{Z}q′_a^{Z′}[1]_{I→I+a}` |
| (X4) | `I ∈ C_R`, `a ∈ I ∌ z` | `ζ·β(I→I+z; x)` | `[x]_{I→I+z} + r q′_a^{Z′}[1]_{I→I+z}` |

*Proof.* In each case the bracket of the bijection in which `α` and `β` cross (`τ_c`) is `𝒟 = D_1 φ D_2` along the basis braid
`D_1ψD_2` (06 Prop. 3.2: `g = φ` at the unique `α–β` letter, `ψ` elsewhere), `φ = (x_l − x_r)ψ − r` with `l, r` the strands left and
right at that letter. `D_1` is a reduced prefix with no `c–c` letter, so `(x_l − x_r)` slides to the source (06 Prop. 3.3):
`[τ_c] = ±ζ·(basis braid) − r·D_1D_2`. `D_1D_2` (the letter deleted) is a word in `ψ = g` with no `c–c` letter; by Lemma 2.1 (b)
it is `W·[τ_n]`, `τ_n` the other bijection, `W` the product of `q` over the letters of `D_1D_2` that undo an inversion. The
insertion-sort words (positions in `std I`; "the `y`'s" = the unmoved slots of the indicated set):
* (Ψ), (Φ): only `α` moves; `D_1D_2` takes `α` to `β`'s place and `β` on (the hand-over `[x]`); it is reduced (each other strand is
  crossed once: 18 Lemma 2.2), `W = 1`. At the letter `α` is left (Ψ: `x_α − x_β = ζ′`) resp. right (Φ: `x_β − x_α = ζ`).
* (D3) (`α: −n → −a`, `β: −a → −n`, `z: −z → +z`): the slots `y ∉ I` in `(z, n)` pass `α`; `z` stays; the slots `y ∉ I` in `(a, z)` pass
  `z`, then `α`; `β` passes `z`, then `α` (**the** letter, `α` left), then all `y`'s; the remaining strands with target `< +z` pass `z`.
  In `D_1D_2`, `α` returns past the `y`'s: `W = ∏_{y∉I, a<y<n, y≠z} q_{αy} = q′_n^{1−Z′}` by (H). `τ_n` = `1`.
* (D4) (`α: −n → +a`, `β: −a → −n`): the `y ∉ I` in `(a,n)` pass `α`; `β` passes `α` (the letter, `α` left), then the `y`'s; the strands
  with target `< +a` pass `α`. In `D_1D_2`, `α` returns past the `y`'s and `β` moves to `+a`: `W = q_n^{1−Z}q′_n^{1−Z′}`.
* (X3) (`α: +n → +a`, `β: −a → +n`): every strand that starts right of `β`, except `α`, passes `β` (`β`'s target is the largest);
  `α` (processed last) passes `β` (the letter, `β` left), then the slots of `I` in `(a, n)`. In `D_1D_2`, `β` returns past the slots
  of `I` in `(a,n)`: `W = q_a^Zq′_a^{Z′}`.
* (X4) (`α: +n → +a`, `β: +a → +n`, `z: −z → +z`): the strands between `z` and `β` in `std I` (slots `∉ I` below `z`, `W`, slots of `I`
  below `a`) pass `z`; `β` stays; the slots of `I` in `(a, z)` pass `β`, then `z`; those in `(z, n)` pass `β`; `α` passes `β` (the letter,
  `β` left), then the slots of `I` in `(z,n)`, `z`, the slots of `I` in `(a,z)`. In `D_1D_2`, `β` takes `α`'s path: it undoes its
  crossings with the slots of `I` in `(a, n)` and crosses `z` once (an inversion created, not undone): `W = q′_a^{Z′}`.
`W` uses (H): among the slots in `(a, n)` only `z, z′` have `q_{αy}, q_{βy} ≠ 1`. ∎

### 2.6 Rule D, Rule X, and the weight table

In bracket form (Lemma 2.5; coefficients in the labelled dots of the source; `e/λ = −r²tt′`, `e/t = −r²λt′` by (L4)):

**Rule D** at `I ∈ C_L`:

| term | present iff | element |
|---|---|---|
| D1 | `A = 0` | `(e/λ)ε_a Y_a`,  `Y_s := [1]_{I→I+s}` |
| D2 | `Z = Z′ = 0` | `(e/t)ε_z Y_z` |
| D3 | `A = Z = 0` | `rλ q′_a^{Z′} ε_z ζ′^{−1}(B_3 + r q′_n^{1−Z′} Y_z)`, `B_3 := [x]_{I→I+z}` |
| D4 | `A = 0`, `Z ∨ Z′` | `r q_4^{(Z,Z′)} ε_a ζ′^{−1}(B_4 + r q_n^{1−Z}q′_n^{1−Z′} Y_a)`, `B_4 := [x]_{I→I+a}` |

with `q_4^{(1,0)} = t`, `q_4^{(0,1)} = t′`, `q_4^{(1,1)} = q_4 = t′q_n + tq′_a` (16's `q_4`; note `q_4^{(Z,Z′)}` is the divided difference
`−(∏_{w∈I}q_{aw} − ∏_{w∈I}q_{nw})/ζ′` over the linkers in `I`, (L2), (L3)).

**Rule X** at `I ∈ C_R`:

| term | present iff | element |
|---|---|---|
| X1 | `A = 0`, `Z = Z′` | `(e/λ)ε_a Y_a` |
| X2 | `Z = 0`, `A ≠ Z′` | `(e/t)ε_z Y_z` |
| X3 | `A = 0`, `¬(Z ∧ Z′)` | `−r q_3^{(Z,Z′)} ε_a ζ^{−1}(B^X_3 + r q_a^Zq′_a^{Z′} Y_a)`, `B^X_3 := [x]_{I→I+a}` |
| X4 | `A = 1`, `Z = 0` | `−rλ q′_n^{1−Z′} ε_z ζ^{−1}(B^X_4 + r q′_a^{Z′} Y_z)`, `B^X_4 := [x]_{I→I+z}` |

with `q_3^{(0,0)} = q_4`, `q_3^{(0,1)} = t`, `q_3^{(1,0)} = t′` (16's `q_3`). The rules of 16 (`checks/16_rules.py`, `16_sigma1.py`) and
these tables agree at every source (`19_closed.py` (e), (f)).

**Lemma 2.6′ (Rule X′ = Rule X in F1) [proved after R19 — proof supplied by the referee (R19 §B.1 item 13, strengthening S2),
checked line by line by the fixer, not independently refereed; computed: 45 words, `19_closed.py` (f); referee: own σ, 18 words,
`R19_logs/sigma.log`].** Let `u` be an F1 word satisfying (H), σ the signed mirror ∘ transpose of 16 §3.2′, and `ε` a vertex
sign with `σ(d) = εdε` (16's Rule X′ is `εσ(H^Y)ε`, `H^Y` = Rule D). Then `εσ(H^Y)ε = H^X` (Rule X) at every source of `C_R`.
*Proof.* (1) *σ on brackets.* σ is an anti-automorphism `e_KAe_L → e_{L^c}Ae_{K^c}` fixing `r, t, u` (16 §3.2′; relation by
relation, (R2) goes to its other half and the two sides of each (R4) relation acquire the same sign), extended to `𝒜` (σ fixes
`ζ²`). By 06 Lemma 2.1(a) it sends `ψ ↦ ψ′` at a crossing of different colours and `φ ↦ −φ′` at a crossing of one colour
(`′` = the mirrored letter). Mirroring sends `std K` to `std K^c` and `(L, τ)` to `(L^c, τ)`, and a reduced word read backwards
and mirrored is reduced; relabelling the strands by their slots at the new source, `σ(f·[τ]_{K→L}) = (−1)^{#cc(τ)} f^τ·[τ]_{L^c→K^c}`
(`τ ∈ {1, x}`; `f^τ` as in Lemma 2.1 (c); `#cc(τ) = 1` if `α, β` cross in `[τ]_{K→L}`, else `0`). Among the brackets of Rule D,
`#cc = 1` exactly for `B_3`, `B_4`. Under `x`: `ζ′ ↦ ζ`, `p_a ↔ p_n`, `q_a ↔ q_n`, `q′_a ↔ q′_n`, and `q_4^{(Z,Z′)}` is invariant (L3).
(2) *Vertex signs.* The `δ₀`-components of `D` are `(−1)^{#{i∈I:i>j}}m_j(I)` (Lemma 2.3, `PROOFS` Prop. 2), and
`σ(m_j(I)) = (−1)^{N_j}m_j(I^c + j)` (the move of `j` crosses the `N_j` earlier slots of its colour once each). So `σ(d) = εdε`
forces `ε(J)ε(J + j) = (−1)^{n−j+N_j}`, i.e. `ε(J) = ±(−1)^{Σ_{i∈J}(n−i+N_i)}` (R16's closed form); the `δ₀`-components connect the
cube, so this holds up to a global sign, which cancels in `εσ(·)ε`. A Rule D term at `K ∈ C_L` raising `s ∈ {a, z}` goes to a term
at `I′ := (K + s)^c ∈ C_R` raising `s`, and its sign `ε_s(K)` becomes `ε(I′)ε(I′ + s)ε_s(K) = (−1)^{n−s+N_s}(−1)^{n−s}ε_s(I′) = ε_s(I′)`
(`N_a = N_z = 0`; `ε_s` on `C_R` counts `n`).
(3) *States and presence.* Let `(A, Z, Z′)` be the state of `I′`. For `s = a`: `A = 0` and `K` has the state `(0, 1−Z, 1−Z′)`; for
`s = z`: `Z = 0` and `K` has `(1−A, 0, 1−Z′)`. By the presence table of Rule D, at `I′` there are: `σ(D1)` iff `A = 0`; `σ(D4)` iff
`A = 0`, `¬(Z ∧ Z′)` (the condition of X3); `σ(D2)` iff `Z = 0`, `Z′ = 1`; `σ(D3)` iff `A = 1`, `Z = 0` (the condition of X4).
(4) *`[x]`-terms.* `σ(D4)` gives `−r q_4^{(1−Z,1−Z′)}ε_aζ^{−1}B^X_3`, and `q_4^{(1−Z,1−Z′)} = q_3^{(Z,Z′)}`: X3's `[x]`-term. `σ(D3)` gives
`−rλq′_n^{1−Z′}ε_zζ^{−1}B^X_4`: X4's `[x]`-term.
(5) *`Y_a`-terms (`A = 0`).* Rule X′: `(e/λ)ε_a` (`σ(D1)`) `− r²q_3^{(Z,Z′)}q_n^Zq′_n^{Z′}ε_aζ^{−1}` (`σ(D4)`, if `¬(Z∧Z′)`); Rule X:
`(e/λ)ε_a` (X1, if `Z = Z′`) `− r²q_3^{(Z,Z′)}q_a^Zq′_a^{Z′}ε_aζ^{−1}` (X3, if `¬(Z∧Z′)`). The difference is `0` for `(Z,Z′) = (0,0), (1,1)`;
for `(0,1)` it is `ε_a(e/λ − r²tζ^{−1}(q′_n − q′_a)) = ε_a(e/λ + r²tt′) = 0`, and for `(1,0)` the same with `(q, t′)` ((L2), (L4)).
(6) *`Y_z`-terms (`Z = 0`).* Rule X′: `(e/t)ε_z` (`σ(D2)`, if `Z′ = 1`) `− r²λq′_a^{1−Z′}q′_n^{Z′}ε_zζ^{−1}` (`σ(D3)`, if `A = 1`); Rule X:
`(e/t)ε_z` (X2, if `A ≠ Z′`) `− r²λq′_n^{1−Z′}q′_a^{Z′}ε_zζ^{−1}` (X4, if `A = 1`). For `A = 0` both sides are `(e/t)ε_z[Z′ = 1]`; for
`A = 1` the difference is `∓ε_z(e/t + r²λt′) = 0` (`Z′ = 0`, resp. `1`; (L2), (L4)).
(7) In F1 Rule D consists of D1–D4 (§1.4, no completion terms), so every term on either side has been compared. ∎

**Table W [proved; each row checked from the label positions at every source of 49 F1 words, `19_wtable.py`].** The
products of two brackets used in §§4–6 (Lemma 2.1 (a); "counted" = the pairs with `ord_s = ord_{s″} ≠ ord_{s′}`). Sources
`I ∈ C_L` unless marked `R`; `ρ := [x]_{I→I−a+z+n}` (the bracket of `R₁`); `j̄` = the linker other than `j`; `[j̄] := [j̄ ∈ I]`.

| row | composite (first, then) | result | counted pairs |
|---|---|---|---|
| W1 | `[1]_{I→I+n}·[1]_{→I}` | `P·e_I` | `{α, ℓ}`, all `ℓ` |
| W2 | `[1]_{I→I+n}·[x]_{→I}` | `p_n^{1−A}q_n^Zq′_n^{Z′}[x]_{I→I}` | `{α,ℓ}`, `pos ℓ > pos_I(a)` |
| W3 | `[x]_{I→I+n}·[1]_{→I}` | `p_a^{1−A}q_a^Zq′_a^{Z′}[x]_{I→I}` | `{β,ℓ}`, `pos ℓ > pos_I(a)` |
| W4 | `[x]_{I→I+n}·[x]_{→I}` | `p_n^Ap_a^{1−A}q_n^{1−Z}q_a^Zq′_n^{1−Z′}q′_a^{Z′}e_I` | `{α,ℓ}` left of `pos(a)`, `{β,ℓ}` right of it |
| W5 | `[1]_{I→I+n}·T_j` (`A=0`, `j∈I`) | `q_{nj̄}^{[j̄]}[x]_{I→I−j+a}` | `{α, j̄}` if `j̄ ∈ I` |
| W6 | `[x]_{I→I+n}·T_j` | `q_{nj̄}^{1−[j̄]}q_{aj̄}^{[j̄]}[1]_{I→I−j+a}` | `{α,j̄}` or `{β,j̄}` |
| W7 | `ρ·[1]_{→I−a+z}` (`A=1,Z=0`) | `q′_a^{Z′}[x]_{I→I−a+z}` | `{β, z′}` if `Z′` |
| W8 | `ρ·[x]_{→I−a+z}` | `q′_a^{Z′}q′_n^{1−Z′}[1]_{I→I−a+z}` | `{β,z′}` or `{α,z′}` |
| W9 | `ρ·T_z` | `q′_n^{1−Z′}q′_a^{Z′}e_I` | `{α,z′}` or `{β,z′}` |
| W10 | `ρ·T_{z′}` (`Z′=1`) | `[1]_{I→I−z′+z}` | none |
| W11 | `Y_aL_a`, `L_aY_a`; `Y_zL_z`, `L_zY_z` | `p_a e_I`; `q_a e_I` | `{s, ℓ}`, `ℓ` inner to `s` |
| W12 | `B_3L_z` / `L_zB_3(I−z)` | `[x]_{I→I}` / `q_a[x]_{I→I}` | none / `{z, β}` |
| W13 | `B_4L_a` / `L_aB_4(I−a)` | `p_n[x]_{I→I}` / `[x]_{I→I}` | `{α, ℓ₀}` / none |
| W14 | `B_4L_j` / `L_jB_4(I−j)` (`j∈{z,z′}∩I`) | `[x]_{I→I+a−j}` / `q_{aj}[x]_{I→I+a−j}` | none / `{j, β}` |
| W15 | `B_3L_{z′}` / `L_{z′}B_3(I−z′)` | `[x]_{I→I+z−z′}` / `q′_a[x]` | none / `{z′, β}` |
| W16 | `L_aB_3(I−a)`; `L_aY_z(I−a)`, `Y_zL_a`; `Y_aL_j`, `L_jY_a(I−j)` (`j ∈ {z,z′}`); `Y_zL_{z′}`, `L_{z′}Y_z(I−z′)` | the bracket, weight `1` | none (end orders differ) |
| V1–V4 | `R`: `[1]_{I→I−n}·[1]`, `[1]·[x]`, `[x]·[1]`, `[x]·[x]` (second factors `→ I`) | `P`; `p_n^Aq_n^{1−Z}q′_n^{1−Z′}[x]`; `p_a^Aq_a^{1−Z}q′_a^{1−Z′}[x]`; `p_n^{1−A}p_a^Aq_n^Zq_a^{1−Z}q′_n^{Z′}q′_a^{1−Z′}e_I` | all `{α,ℓ}`; `{α,ℓ}` left of `pos(a)`; `{β,ℓ}` left of `pos(a)`; `{α,ℓ}` right and `{β,ℓ}` left of `pos(a)` |
| V5 | `R`: `T_j·[1]_{→I−j+a}` (`A=0`) | `q_{aj̄}^{1−[j̄]}[x]_{I→I−j+a}` | `{β, j̄}` if `j̄ ∉ I` |
| V6 | `R`: `T_j·[x]_{→I−j+a}` | `q_{nj̄}^{[j̄]}q_{aj̄}^{1−[j̄]}[1]` | `{α,j̄}` or `{β,j̄}` |
| V7, V8 | `R` (`A=1,Z=0`): `[1]_{I→I−n}·ρ′`, `[x]_{I→I−n}·ρ′` (`ρ′` the `R₁`-bracket at `I−n`) | `q′_n^{1−Z′}[x]_{I→I−a+z}`, `q′_n^{Z′}q′_a^{1−Z′}[1]` | `{α, z′}` / `{α,z′}` or `{β,z′}` |
| V9, V10 | `R`: `T_z·ρ′` (`A=0,Z=1`), `T_{z′}·ρ′` (`A=Z=0`, `Z′=1`) | `q′_n^{Z′}q′_a^{1−Z′}e_I`, `[1]_{I→I−z′+z}` | |
| V11 | `R`: `B^X_3L_a` / `L_aB^X_3(I−a)` | `[x]_{I→I}` / `p_a[x]_{I→I}` | none / `{β, ℓ₀}` |
| V12 | `R`: `B^X_4L_z` / `L_zB^X_4(I−z)` | `q_n[x]_{I→I}` / `[x]_{I→I}` | `{z, α}` / none |
| V13 | `R`: `B^X_3L_j` / `L_jB^X_3(I−j)` | `q_{nj}[x]_{I→I+a−j}` / `[x]` | `{j, α}` / none |
| V14 | `R`: `B^X_4L_a`; `B^X_4L_{z′}` / `L_{z′}B^X_4(I−z′)` | `[x]_{I→I+z−a}`; `q′_n[x]_{I→I+z−z′}` / `[x]` | none; `{z′,α}` / none |
| V15 | `R`: `Y_aL_a`, `Y_zL_z` (and reverse) | `p_a`, `q_a` | |
| Z1 | `R`: `[1]_{I→I−n}·Y_s`; `[x]_{I→I−n}·Y_a`; `[x]_{I→I−n}·Y_z` | `[1]_{I→I−n+s}`; `p_n[x]`; `[x]` | none; `{α, ℓ₀}`; none |
| Z2 | `R`: `[1]_{I→I−n}·B_3`; `[x]_{I→I−n}·B_3` (`A = Z = 0`) | `r²q′_n^{1−Z′}[x]_{I→I−n+z}`; `q′_a^{1−Z′}[1]` | `{α,β}` and `{α,z′}` if `Z′ = 0`; `{β, z′}` if `Z′ = 0` |
| Z3 | `R`: `[1]_{I→I−n}·B_4`; `[x]_{I→I−n}·B_4` (`A = 0`) | `r²p_nq_n^{1−Z}q′_n^{1−Z′}[x]_{I→I−n+a}`; `q_a^{1−Z}q′_a^{1−Z′}[1]` | `{α,β}`, `{α,ℓ}` for `ℓ ∈ {ℓ₀} ∪ ({z,z′}∖I)`; `{β,ℓ}` for `ℓ ∈ {z,z′}∖I` |
| Z4 | `R`: `T_j·Y_z` (`j = z`; or `j = z′`, `Z = 0`); `Y_z·T_j` (`A = Z = 0`) | `[x]` | none |
| Z5 | `R`: `Y_a·[1]_{→I+a−n}`; `Y_a·[x]_{→I+a−n}`; `Y_z·[1]`; `Y_z·[x]` | `[1]`; `p_a[x]`; `[1]`; `[x]` | none; `{β, ℓ₀}`; none; none |
| Z6 | `R`: `B^X_3·[1]_{→I+a−n}`; `B^X_3·[x]` (`A = 0`) | `r²p_aq_a^Zq′_a^{Z′}[x]_{I→I−n+a}`; `q_a^Zq′_a^{Z′}[1]` | `{α,β}`, `{β,ℓ}` for `ℓ ∈ {ℓ₀} ∪ ({z,z′}∩I)`; `{β,ℓ}` for `ℓ ∈ {z,z′}∩I` |
| Z7 | `R`: `B^X_4·[1]_{→I+z−n}`; `B^X_4·[x]` (`A = 1, Z = 0`) | `r²q′_a^{Z′}[x]_{I→I−n+z}`; `q′_a^{Z′}[1]` | `{α,β}` and `{β,z′}` if `Z′`; `{β,z′}` if `Z′` |

*Proof of the rows (pattern).* For each row list the positions of the moved labels in `s, s′, s″`. Example W13 (`B_4L_a`):
`s`: `α` at `−n`, `β` at `−a`; `s′` (after `B_4`): `α` at `+a`, `β` at `−n`; `s″` (lowering slot `a`, which holds `α`): `α` at `−a`. Only
`α` moves in both steps; `{α, ℓ}` for unmoved `ℓ` is counted iff `ℓ` lies between `−a` and `+a`: the slots `< a` and `W`, of which only
`ℓ₀` has `q ≠ 1`: weight `p_n` (the dot of `α` is `x_n`). `{α, β}`: `ord` is `(α,β)`, `(β,α)`, `(β,α)`: not counted. Example Z2,
first entry: `s`: `α` at `+n`, `β` at `−a`, `z` at `−z`; `s′` (lower `n`): `α` at `−n`; `s″` (`B_3` from `I−n`, which moves the strand at slot
`n`, i.e. `α`, to `−a`, and `β` to `−n`): `{α, β}` has orders `(β,α)`, `(α,β)`, `(β,α)`: counted, `q = r²`; `{α, y}` for unmoved `y` with
`−n < pos y < −a` (slots not in `I` in `(a,n)` other than `z`): counted, of which only `z′` (if `Z′ = 0`) has `q ≠ 1`. All other rows are
of the same kind (the table's last column names the counted pairs; 19_wtable.py recomputes every row from the positions). ∎

### 2.7 Spectators

**Lemma 2.7 (spectator lemma) [proved].** Let `T` be one of the terms D1–D4 (on `C_L`) or X1–X4 (on `C_R`), raising the slot
`s ∈ {a, z}`, let `I` be a source and `j ∈ I∖{s, n}` a mover such that
 (S1) `T` is present at `I` and at `I−j`, with the same coefficient up to its Koszul sign `ε_s` (at `I−j` the coefficient differs by
      `(−1)^{[j>s]}`; the proof treats the signs separately) and the same dictionary data (true whenever `j ∉ {a,z,z′}`:
      presence, coefficients and bigon factors depend only on the states of `a, z, z′`) *(first version: "with the same
      coefficient"; R19 C2)*;
 (S2) for every label `ℓ` moved by `T` with `q_{jℓ} ≠ 1`, the pair `{j, ℓ}` is not counted in either order of composition.
Then `ε_j(I)L_j(I)·T(I−j) + T(I)·ε_j(I+s)L_j(I+s) = 0`. (S2) holds for every `j ∉ {a, z, z′, n}`; so **spectators cancel out of
`[d, H]` entirely**, and the only movers that need attention are `a, z, z′`.
*Proof.* Both paths end in the same labelled state, for each bracket of `T`'s dictionary form. A pair not containing `j` is moved
only by `T` (in path 1, `L_j` comes first and does not move it: `ord_{s′} = ord_s`; in path 2, `L_j` comes last: `ord_{s″} = ord_{s′}`), so it
is never counted. Pairs `{j, ℓ}` with `q = 1` contribute nothing; by (S2) the others are not counted. So both paths give `[τ]`
times `T`'s coefficient (pulled back trivially: `L_j` does not relabel). Signs: `T`'s coefficient carries `ε_s`, and
`ε_j(I)ε_s(I−j) = ε_jε_s(−1)^{[j>s]}`, `ε_s(I)ε_j(I+s) = ε_sε_j(−1)^{[s>j]}`; exactly one of `[j>s]`, `[s>j]` is `1`.
*(S2) for spectators.* The labels moved by `T` are among `α, β, z`. By (H), `q_{jα} = q_{jβ} ≠ 1` only for `j = y₀ < a`, and
`q_{jz} ≠ 1` (with `j ≠ a`) only for `j > z` (`z` free). For `j = y₀`: `L_j` moves `j` only past labels at `|pos| < y₀`, while `α, β` always
sit at `±a` or `±n`; so `{y₀, α}`, `{y₀, β}` are moved by one factor only. For `j > z` and `T` raising `z` (from `−z` to `+z`, `j` from
`+j` to `−j`): the end orders of `{j, z}` are `(z, j)` and `(j, z)`, different; if `T` does not move `z` the pair is moved once. ∎

*Commuting pairs among the active slots.* Lemma 2.7 also applies to four (term, mover) pairs with mover in `{a, z, z′}`, called
*commuting pairs* in §4: (D1, `z′`) in state `001`; (D1, `z`) in `010`; (D1, `z`) and (D1, `z′`) in `011`; (D2, `a`) in `100`.
(S1): D1 is present at `I` and `I−j` with coefficient `(e/λ)ε_a` and no dictionary data; D2 at `I` and `I−a` (both with `Z = Z′ = 0`)
with `(e/t)ε_z`. (S2): the only pair with `q ≠ 1` moved by both factors is `{β, j}` for (D1, `j`) and `{β, z}` for (D2, `a`); in both
orders its end orders differ (`β`: `−a → +a`, `j`: `+j → −j` with `j > a`; resp. `z`: `−z → +z`, `β`: `+a → −a`). On the `C_R` side there
is no commuting pair: whenever an X-term is present at `I` and at `I−j` (`j ∈ {a,z,z′}`), its data differ, and both products are
listed in §5. Every other (term, mover) pair with mover in `{a, z, z′}` is computed explicitly in §§4–5.

## 3. The local identities

All identities are polynomial (or rational in `ζ`) identities in `x_a, x_n, x_z, x_{z′}, π` and the parameters; each is checked
symbolically by `checks/19_local.py` (generic symbols; with a negative control per identity: flipping the sign of any one
contribution makes it fail), log `checks/19_logs/local.log`: **98 identities, 0 failures, all controls detected**. *What this
checks (R19 C6):* `19_local.py` re-adds the contributions **as transcribed from the text** (weights, signs and pull-backs as written
in §§4–6), so it checks the arithmetic of each identity, not the derivation of its contributions. The derivation — every product
computed from the label positions — is checked by the proof model `19_engine.py` (§8), and independently by the referee's
`R19_model.py` (R19 §D: exactly the text's 79 cells with exactly the text's contributions).

* **(L0)** `S(X) := p(X)(tX + s x_z)(t′X + s′x_{z′}) = s₃X³ + s₂X² + …` with `s₃ = λtt′`, `s₂ = tt′π + λt′s x_z + λts′x_{z′}`;
  `P = r²S(x_n)`. The quotient of a cubic `S(X)` by `(X − x_a)²` is `s₃X + 2s₃x_a + s₂`, so `P = (x_n − x_a)²·r²(s₃x_n + 2s₃x_a + s₂)
  + ρ` with `deg_{x_n}ρ ≤ 1`, i.e. `P = ζζ′Q + ρ` with `Q = −r²(s₃(x_n + 2x_a) + s₂)` (`ζζ′ = −(x_n − x_a)²`); `e = −r²λtt′`.
* **(L1) (three forms of `Q`)** `Q = −r²Φ(u,v,w)` with `Φ(u,v,w) := λt q′_u + tt′ p_v + λt′ q_w` for `(u,v,w) = (n,a,a), (a,n,a), (a,a,n)`
  (expand: `λtt′(x_u+x_v+x_w) + s₂`).
* **(L2)** `p_n − p_a = λζ′`, `q_n − q_a = tζ′`, `q′_n − q′_a = t′ζ′` (so `p_a − p_n = λζ`, etc.).
* **(L3)** `q_aq′_a − q_nq′_n = −ζ′q_4`, and `q_4 = t′q_n + tq′_a = t′q_a + tq′_n` (symmetric under `x_a ↔ x_n`).
* **(L4)** `e/λ = −r²tt′`, `e/t = −r²λt′`.
* Two consequences of (L2) used repeatedly: `p_aq_a − p_nq_n = −ζ′(λq_a + tp_n) = −ζ′(λq_n + tp_a)`, and likewise with `q′, t′`;
  `p_aq_aq′_a − p_nq_nq′_n = −ζ′(λq_aq′_a + p_nq_4) = −ζ′(λq_nq′_n + p_aq_4)`.

The component identities (Y…, X…, Z…) are stated in §§4–6, with the names used in `19_local.py`.

## 4. (Div)_Y — Theorem 19.1 (b)

Fix `I ∈ C_L`. `RF + d_LH + Hd_L` has components at the diagonal `I` and at the targets `I+a−j`, `I−a+z`, `I+z−z′`. By Lemma 2.7
only movers in `{a, z, z′}` remain. Contributions of `RF` (from Lemma 2.3, Prop. 2.4, (Ψ), (Φ), Table W; the coefficient
`ζ_{I+n}^{−1}` of `X^ψ` is pulled back to `−ζ′^{−1}` along `[1]` and to `ζ′^{−1}` along `[x]`, Lemma 2.1 (c)):

* **RF.1** `R^ψX^ψ = ζ′^{−2}[(−P + r²W₄)e_I + r(W₃ − W₂)[x]_{I→I}]` (W1–W4; `ζ′^{−1}·(−ζ′)^{−1}(P + rW₂[x]) + rζ′^{−1}ζ′^{−1}(W₃[x] + rW₄)`).
* **RF.2** (`A = 0`, `j ∈ {z,z′}∩I`) `R^ψc_jT_j = −rt_jσ_{aj}ζ′^{−1}(q_{nj̄}^{[j̄]}[x] + r q_{nj̄}^{1−[j̄]}q_{aj̄}^{[j̄]}[1])_{I→I−j+a}` (W5, W6).
* **RF.3** (`A = 1, Z = 0`) `R₁X^ψ = −rλσ_{az}ζ′^{−1}(q′_a^{Z′}[x] + r q′_a^{Z′}q′_n^{1−Z′}[1])_{I→I−a+z}` (W7, W8; `ζ_{K}` pulled back along `x`).
* **RF.4** (`A = 1, Z = 0`) `R₁c_zT_z = −r²λt q′_n^{1−Z′}q′_a^{Z′}e_I` (W9; `c_z(I−a+z+n) = rtσ_{az}`: `ε_a(I−a+z) = −ε_a(I)`).
* **RF.5** (`A = 1, Z = 0, Z′ = 1`) `R₁c_{z′}T_{z′} = −r²λt′σ_{zz′}[1]_{I→I−z′+z}` (W10; `c_{z′}(I−a+z+n) = rt′σ_{az′}`).

Contributions of `[d_L, H]`: "`T ret`" = `T(I)·ε_s L_s` (raise and lower the same slot `s`; sign `ε_s(I)ε_s(I+s) = 1`), "`L.T`" =
`ε_j L_j·T(I−j)`, "`T.L`" = `T(I)·ε_jL_j`. With Table W:

    D1 ret = (e/λ)p_a e_I;   D2 ret = (e/t)q_a e_I;
    D3 ret = rλq′_a^{Z′}ζ′^{−1}([x] + r q′_n^{1−Z′}q_a e_I)  (W12, W11);
    D4 ret = r q_4^{(Z,Z′)} ζ′^{−1}(p_n[x] + r q_n^{1−Z}q′_n^{1−Z′}p_a e_I)  (W13, W11);
    L.D1 (A=1) = (e/λ)p_a;   L.D2 (Z=1, Z′=0) = (e/t)q_a;   L.D3 (A=0, Z=1) = rλq′_a^{Z′}q_aζ′^{−1}([x] + r q′_n^{1−Z′}e_I) (W12);
    L.D4 (A=1, Z∨Z′) = r q_4^{(Z,Z′)}ζ′^{−1}([x] + r q_n^{1−Z}q′_n^{1−Z′}p_a e_I) (W13).

(Here `L.T` uses `ε_s(I)ε_s(I−s) = 1`.) The right-hand side is `Q e_I`. Per state (`[1]`, `[x]` = coefficients of `e_I`, `[x]_{I→I}`
on the diagonal, and of the two brackets at the other targets):

**State 000** (`H = D1 + D2 + D3`). *Diagonal.* `[x]`: `rζ′^{−2}(p_a − p_n) + rλζ′^{−1} = 0` (L2). `[1]` (Y000): `ζ′^{−2}(−P + r²p_aq_nq′_n)
+ (e/λ)p_a + (e/t)q_a + r²λζ′^{−1}q′_nq_a`; by (L2) `−P + r²p_aq_nq′_n = −r²λζ′q_nq′_n`, and the sum is
`−r²λζ′^{−1}q′_n(q_n − q_a) − r²tt′p_a − r²λt′q_a = −r²(λtq′_n + tt′p_a + λt′q_a) = Q` (L1, form `(n,a,a)`). No other target.

**State 001** (`H = D1 + D3(Z′=1) + D4(q_4 = t′)`). *Diagonal.* `[x]`: `rζ′^{−2}(p_aq′_a − p_nq′_n) + rλq′_aζ′^{−1} + rt′p_nζ′^{−1} = 0`
(consequence of (L2)). `[1]`: `ζ′^{−2}(−P + r²p_aq_nq′_a) + (e/λ)p_a + r²λq′_aq_aζ′^{−1} + r²t′q_np_aζ′^{−1}`
`= r²ζ′^{−1}[λq′_a(q_a − q_n) + t′q_n(p_a − p_n)] − r²tt′p_a = −r²(λtq′_a + λt′q_n + tt′p_a) = Q` (form `(a,a,n)`).
*Target `I+a−z′`.* RF.2(`z′`) `= −rt′σ_{az′}ζ′^{−1}([x] + rq_n[1])`; D4.L (`ε_{z′}(I+a) = ε_{z′}`, W14) `= +rt′σ_{az′}ζ′^{−1}([x] + rq_n[1])`;
(D1, `z′`) commuting pair; `L.D4` absent. Sum `0`.
*Target `I+z−z′`.* D3.L `= rλq′_aσ_{zz′}ζ′^{−1}([x] + r[1])` (W15); L.D2 `= −(e/t)σ_{zz′}[1]` (`ε_{z′}ε_z(I−z′) = −σ_{zz′}`); L.D3 (D3 at
`I−z′`, `Z′ = 0`) `= −rλσ_{zz′}ζ′^{−1}(q′_a[x] + rq′_n[1])` (W15). `[x]`: `0`. `[1]`: `σ_{zz′}[r²λζ′^{−1}(q′_a − q′_n) − e/t] = σ_{zz′}[−r²λt′ + r²λt′] = 0`.

**State 010** (`H = D1 + D4(q_4 = t, q̂ = q′_n)`). *Diagonal* (includes L.D2, L.D3 at `I−z`). `[x]`: `rζ′^{−2}(p_aq_a − p_nq_n) + rtp_nζ′^{−1}
+ rλq_aζ′^{−1} = 0`. `[1]`: `ζ′^{−2}(−P + r²p_aq_aq′_n) + (e/λ)p_a + r²tq′_np_aζ′^{−1} + (e/t)q_a + r²λq_aq′_nζ′^{−1}`
`= r²tq′_nζ′^{−1}(p_a − p_n) + (e/λ)p_a + (e/t)q_a = −r²(λtq′_n + tt′p_a + λt′q_a) = Q`.
*Target `I+a−z`.* RF.2(`z`) `= −rtσ_{az}ζ′^{−1}([x] + rq′_n[1])`; D4.L `= rtσ_{az}ζ′^{−1}([x] + rq′_n[1])`; (D1, `z`) commuting. Sum `0`.

**State 011** (`H = D1 + D4(q_4)`, `q̂ = 1`). *Diagonal* (includes L.D3 at `I−z`, `Z′ = 1`; L.D2 absent). `[x]`:
`rζ′^{−2}(p_aq_aq′_a − p_nq_nq′_n) + rq_4p_nζ′^{−1} + rλq_aq′_aζ′^{−1} = 0`. `[1]`: `ζ′^{−2}(−P + r²p_aq_aq′_a) + (e/λ)p_a + r²q_4p_aζ′^{−1}
+ r²λq_aq′_aζ′^{−1} = r²q_4ζ′^{−1}(p_a − p_n) + (e/λ)p_a = −r²(λq_4 + tt′p_a) = Q`.
*Target `I+a−z`.* RF.2(`z`) `= −rtσ_{az}ζ′^{−1}(q′_n[x] + rq′_a[1])`; D4.L `= rq_4σ_{az}ζ′^{−1}([x] + r[1])`; L.D4 (D4 at `I−z`: `q_4 = t′`,
`q̂ = q_n`; sign `ε_zε_a(I−z) = −σ_{az}`; W14) `= −rt′σ_{az}ζ′^{−1}(q_a[x] + rq_n[1])`. `[x]`: `rσ_{az}ζ′^{−1}(−tq′_n + q_4 − t′q_a) = 0`
(L3, second form); `[1]`: `r²σ_{az}ζ′^{−1}(−tq′_a + q_4 − t′q_n) = 0`.
*Target `I+a−z′`.* RF.2(`z′`) `= −rt′σ_{az′}ζ′^{−1}(q_n[x] + rq_a[1])`; D4.L `= rq_4σ_{az′}ζ′^{−1}([x] + r[1])`; L.D4 (`q_4 = t`, `q̂ = q′_n`)
`= −rtσ_{az′}ζ′^{−1}(q′_a[x] + rq′_n[1])`. `[x]`: `−t′q_n + q_4 − tq′_a = 0`; `[1]`: `−t′q_a + q_4 − tq′_n = 0` (L3).

**State 100** (`H = D2`; `R₁ ≠ 0`). *Diagonal.* RF.1 `= 0` (`W₂ = W₃ = 1`, `r²W₄ = P`); RF.4 `= −r²λtq′_n`; D2 ret `= (e/t)q_a`;
L.D1 `= (e/λ)p_a`. `[1]`: `−r²(λtq′_n + λt′q_a + tt′p_a) = Q`; `[x]`: `0`.
*Target `I−a+z`.* RF.3 `= −rλσ_{az}ζ′^{−1}([x] + rq′_n[1])`; L.D3 (D3 at `I−a`, `Z′ = 0`; sign `ε_aε_z(I−a) = σ_{az}`; W16)
`= rλσ_{az}ζ′^{−1}([x] + rq′_n[1])`; (D2, `a`) commuting. Sum `0`.

**State 101** (`H = 0`; `R₁ ≠ 0`). *Diagonal.* RF.1 (`W₂ = q′_n`, `W₃ = q′_a`, `W₄ = p_nq_nq′_a`); RF.4 `= −r²λtq′_a`; L.D1 `= (e/λ)p_a`; L.D4
(`q_4 = t′`, `q̂ = q_n`) `= rt′ζ′^{−1}([x] + rq_np_a[1])`. `[x]`: `rζ′^{−2}(q′_a − q′_n) + rt′ζ′^{−1} = 0`. `[1]`: `−r²t′ζ′^{−1}p_nq_n
− r²λtq′_a + (e/λ)p_a + r²t′q_np_aζ′^{−1} = −r²(λt′q_n + λtq′_a + tt′p_a) = Q`.
*Target `I−a+z`.* RF.3 `= −rλσ_{az}ζ′^{−1}q′_a([x] + r[1])`; L.D3 (`Z′ = 1`) `= rλσ_{az}q′_aζ′^{−1}([x] + r[1])`. Sum `0`.
*Target `I−z′+z`.* RF.5 `= −r²λt′σ_{zz′}[1]`; L.D2 `= −(e/t)σ_{zz′}[1] = r²λt′σ_{zz′}[1]`. Sum `0`.

**State 110** (`H = 0`, `R₁ = 0`). *Diagonal.* RF.1 (`W₂ = q_n`, `W₃ = q_a`, `W₄ = p_nq_aq′_n`); L.D1; L.D4 (`q_4 = t`, `q̂ = q′_n`); L.D2.
`[x]`: `rζ′^{−2}(q_a − q_n) + rtζ′^{−1} = 0`. `[1]`: `−r²tζ′^{−1}p_nq′_n + (e/λ)p_a + r²tq′_np_aζ′^{−1} + (e/t)q_a = Q`. No other target
(all terms at `I−a`, `I−z` raise the lowered slot back).

**State 111** (`H = 0`). *Diagonal.* RF.1 (`W₂ = q_nq′_n`, `W₃ = q_aq′_a`, `W₄ = p_nq_aq′_a`); L.D1; L.D4 (`q_4`, `q̂ = 1`). `[x]`:
`rζ′^{−2}(q_aq′_a − q_nq′_n) + rq_4ζ′^{−1} = 0` (L3). `[1]`: `−r²p_nq_4ζ′^{−1} + (e/λ)p_a + r²q_4p_aζ′^{−1} = −r²(λq_4 + tt′p_a) = Q`.

*Completeness of the lists.* For each state the list contains every product of a term of `R` or `H` with a component of `F` or
`d_L`: the terms present at `I` and at `I−j` (`j ∈ I ∩ {a,z,z′}`) are read off the presence table of Rule D; a term raising `s` followed by
`L_j` with `j ≠ s` and preceded by nothing is paired with `L_j` followed by the same term (Lemma 2.7) or listed. The proof model
`19_engine.py` (§8) computes all products by brute force from the positions and confirms that nothing is missing. ∎ (b)

## 5. (Div)_X — Theorem 19.1 (c)

Fix `I ∈ C_R`. Contributions of `FR` (`ζ′_{I−n}^{−1}` of `R^ψ(I−n)` pulls back to `−ζ^{−1}` along `[1]`, `ζ^{−1}` along `[x]`):

* **FR.1** `X^ψR^ψ = ζ^{−2}[(−P + r²V₄)e_I + r(V₃ − V₂)[x]_{I→I}]` (V1–V4).
* **FR.2** (`A = 0`, `j ∈ I`) `c_jT_jR^ψ = −rt_jσ_{aj}ζ^{−1}(q_{aj̄}^{1−[j̄]}[x] + r q_{nj̄}^{[j̄]}q_{aj̄}^{1−[j̄]}[1])_{I→I−j+a}` (V5, V6; `ζ′_L` pulled back along `x` is `ζ`).
* **FR.3** (`A = 1, Z = 0`) `X^ψR₁ = −rλσ_{az}ζ^{−1}(q′_n^{1−Z′}[x] + r q′_n^{Z′}q′_a^{1−Z′}[1])_{I→I−a+z}` (V7, V8).
* **FR.4** (`A = 0, Z = 1`) `c_zT_zR₁ = −r²λt q′_n^{Z′}q′_a^{1−Z′}e_I` (V9; `R₁` at `L = I−z−n+a` has coefficient `rλσ_{az}`).
* **FR.5** (`A = Z = 0, Z′ = 1`) `c_{z′}T_{z′}R₁ = r²λt′σ_{zz′}[1]_{I→I−z′+z}` (V10).

Contributions of `[d_R, H^X]` (Table W, V11–V15):

    X1 ret = L.X1 = (e/λ)p_a;   X2 ret = L.X2 = (e/t)q_a;
    X3 ret = −r q_3 ζ^{−1}([x] + r q_a^Zq′_a^{Z′} p_a e_I);       L.X3 (A=1) = −r q_3 p_a ζ^{−1}([x] + r q_a^Zq′_a^{Z′} e_I);
    X4 ret = −rλq′_n^{1−Z′}ζ^{−1}(q_n[x] + r q′_a^{Z′}q_a e_I);  L.X4 (A=Z=1) = −rλq′_n^{1−Z′}ζ^{−1}([x] + r q′_a^{Z′}q_a e_I),

with `q_3 = q_3^{(Z,Z′)}` read at the source of the term. Per state:

**X000** (`H^X = X1 + X3(q_4)`). `[x]`: `rζ^{−2}(q_aq′_a − q_nq′_n) − rq_4ζ^{−1} = 0` (L3: `q_aq′_a − q_nq′_n = ζq_4`). `[1]`:
`ζ^{−2}(−P + r²p_nq_aq′_a) + (e/λ)p_a − r²q_4p_aζ^{−1} = r²q_4ζ^{−1}(p_n − p_a) + (e/λ)p_a = −r²(λq_4 + tt′p_a) = Q`.

**X001** (`H^X = X2 + X3(t, q̂ = q′_a)`). *Diagonal.* `[x]`: `rζ^{−2}(q_a − q_n) − rtζ^{−1} = 0`. `[1]`: `ζ^{−2}(−P + r²p_nq_aq′_n) + (e/t)q_a
− r²tq′_ap_aζ^{−1} = r²tζ^{−1}(p_nq′_n − p_aq′_a) + (e/t)q_a = −r²(λtq′_a + tt′p_n + λt′q_a) = Q` (form `(a,n,a)`).
*Target `I−z′+a`.* FR.2(`z′`) `= −rt′σ_{az′}ζ^{−1}(q_a[x] + rq_a[1])`; X3.L (V13; `ε_{z′}(I+a) = ε_{z′}`) `= −rtσ_{az′}ζ^{−1}(q′_n[x] + rq′_a[1])`;
L.X1 (`ε_{z′}ε_a(I−z′) = −σ_{az′}`) `= −(e/λ)σ_{az′}[1]`; L.X3 (X3 at `I−z′`: `q_3 = q_4`, `q̂ = 1`) `= rq_4σ_{az′}ζ^{−1}([x] + r[1])`.
`[x]`: `rσ_{az′}ζ^{−1}(−t′q_a − tq′_n + q_4) = 0`; `[1]`: `σ_{az′}[r²ζ^{−1}(−t′q_a − tq′_a + q_4) − e/λ] = σ_{az′}[r²t′ζ^{−1}(q_n − q_a) + r²tt′] = 0`.
*Target `I−z′+z`.* FR.5 `= r²λt′σ_{zz′}[1]`; X2.L `= (e/t)σ_{zz′}[1]`. Sum `0`.

**X010** (`H^X = X3(t′, q̂ = q_a)`). *Diagonal.* `[x]`: `rζ^{−2}(q′_a − q′_n) − rt′ζ^{−1} = 0`. `[1]`: `ζ^{−2}(−P + r²p_nq_nq′_a) − r²t′q_ap_aζ^{−1}
− r²λtq′_a` (FR.4) `= r²t′ζ^{−1}(p_nq_n − p_aq_a) − r²λtq′_a = −r²(λt′q_a + tt′p_n + λtq′_a) = Q`.
*Target `I−z+a`.* FR.2(`z`) `= −rtσ_{az}ζ^{−1}(q′_a[x] + rq′_a[1])`; X3.L `= −rt′σ_{az}ζ^{−1}(q_n[x] + rq_a[1])`; L.X1 `= −(e/λ)σ_{az}[1]`;
L.X3 (`q_4`) `= rq_4σ_{az}ζ^{−1}([x] + r[1])`. `[x]`: `−tq′_a − t′q_n + q_4 = 0`; `[1]`: `r²t′ζ^{−1}(q_n − q_a) + r²tt′ = 0`.

**X011** (`H^X = X1`). *Diagonal.* FR.1 `= 0` (`V₂ = V₃ = 1`, `r²V₄ = P`); X1 ret; L.X2 (X2 at `I−z`: `Z = 0`, `A = 0 ≠ Z′ = 1`); FR.4
`= −r²λtq′_n`: `[1] = Q`, `[x] = 0`.
*Target `I−z+a`.* FR.2(`z`) `= −rtσ_{az}ζ^{−1}([x] + rq′_n[1])`; X1.L `= (e/λ)σ_{az}[1]`; L.X3 (X3 at `I−z`: `t`, `q̂ = q′_a`; sign `−σ_{az}`)
`= rtσ_{az}ζ^{−1}([x] + rq′_a[1])`. `[x]`: `0`; `[1]`: `σ_{az}[r²tζ^{−1}(q′_a − q′_n) + e/λ] = σ_{az}[r²tt′ − r²tt′] = 0`.
*Target `I−z′+a`.* FR.2(`z′`) `= −rt′σ_{az′}ζ^{−1}([x] + rq_n[1])`; X1.L `= (e/λ)σ_{az′}[1]`; L.X3 (`t′`, `q̂ = q_a`) `= rt′σ_{az′}ζ^{−1}([x] + rq_a[1])`.
Sum `0` likewise.

**X100** (`H^X = X2 + X4(q′_n)`; `R₁`). *Diagonal* (with L.X1, L.X3(`q_4`) at `I−a`). `[x]`: `rζ^{−2}(p_aq_aq′_a − p_nq_nq′_n)
− rλq′_nq_nζ^{−1} − rq_4p_aζ^{−1} = 0` (`p_aq_aq′_a − p_nq_nq′_n = ζ(λq_nq′_n + p_aq_4)`). `[1]`: `r²ζ^{−1}(λq_nq′_n + p_aq_4) + (e/t)q_a
− r²λq′_nq_aζ^{−1} + (e/λ)p_a − r²q_4p_aζ^{−1} = r²λq′_nζ^{−1}(q_n − q_a) + (e/t)q_a + (e/λ)p_a = Q`.
*Target `I−a+z`.* FR.3 `= −rλσ_{az}ζ^{−1}(q′_n[x] + rq′_a[1])`; X2.L (`ε_a(I+z) = −ε_a`) `= −(e/t)σ_{az}[1]`; X4.L (V14) `= rλq′_nσ_{az}ζ^{−1}([x] + r[1])`.
`[x]`: `0`; `[1]`: `σ_{az}[r²λζ^{−1}(q′_n − q′_a) − e/t] = σ_{az}[−r²λt′ + r²λt′] = 0`.

**X101** (`H^X = X4(1, q̂ = q′_a)`; `R₁`). *Diagonal* (L.X3 at `I−a`: `t`, `q̂ = q′_a`; L.X1 absent). `[x]`: `rζ^{−2}(p_aq_a − p_nq_n)
− rλq_nζ^{−1} − rtp_aζ^{−1} = 0`. `[1]`: `r²ζ^{−1}[q′_n(λq_n + tp_a) − q′_a(λq_a + tp_a)] = r²ζ^{−1}[λ(q_nq′_n − q_aq′_a) + tp_a(q′_n − q′_a)]
= −r²(λq_4 + tt′p_a) = Q`.
*Target `I−a+z`.* FR.3 `= −rλσ_{az}ζ^{−1}([x] + rq′_n[1])`; X4.L `= rλσ_{az}ζ^{−1}([x] + rq′_a[1])`; L.X2 (X2 at `I−a`: `Z = 0`, `A = 0 ≠ Z′ = 1`;
sign `ε_aε_z(I−a) = σ_{az}`) `= (e/t)σ_{az}[1]`. `[1]`: `σ_{az}[r²λζ^{−1}(q′_a − q′_n) + e/t] = σ_{az}[r²λt′ − r²λt′] = 0`.
*Target `I−z′+z`.* X4.L (V14) `= −rλσ_{zz′}ζ^{−1}(q′_n[x] + rq′_a[1])`; L.X2 (X2 at `I−z′`: `A = 1 ≠ Z′ = 0`; sign `−σ_{zz′}`) `= −(e/t)σ_{zz′}[1]`;
L.X4 (X4 at `I−z′`: `q′_n`, `q̂ = 1`; sign `−σ_{zz′}`) `= rλq′_nσ_{zz′}ζ^{−1}([x] + r[1])`. `[x]`: `0`; `[1]`: `σ_{zz′}[r²λζ^{−1}(q′_n − q′_a) − e/t] = 0`.

**X110** (`H^X = 0`). *Diagonal:* L.X3 (`t′`, `q̂ = q_a`), L.X2, L.X4 (`q′_n`). `[x]`: `rζ^{−2}(p_aq′_a − p_nq′_n) − rt′p_aζ^{−1} − rλq′_nζ^{−1} = 0`.
`[1]`: `r²ζ^{−1}(q_n − q_a)(λq′_n + t′p_a) + (e/t)q_a = −r²(λtq′_n + tt′p_a + λt′q_a) = Q`.

**X111** (`H^X = 0`). *Diagonal:* L.X1, L.X4 (`1`, `q̂ = q′_a`). `[x]`: `rζ^{−2}(p_a − p_n) − rλζ^{−1} = 0`. `[1]`: `r²λζ^{−1}(q_nq′_n − q_aq′_a) + (e/λ)p_a = Q`.

Completeness as in §4. ∎ (c)

## 6. `Z = e·h` — Theorem 19.1 (d)

Fix `I ∈ C_R`; `V := I−n`. The targets are `T_a := I−n+a` (`A = 0`), `T_z := I−n+z` (`Z = 0`) and `T_{z′a} := I−z′−n+a+z`. The
right-hand side is `e·h = reε_a[x]_{I→T_a}` for `A = 0` (Lemma 2.3 (c)), `0` otherwise. Coefficients of `H^Y(V)` are pulled back
along `X^ψ`'s brackets: along `[x]`, `x_a ↔ x_n` (`ζ′_V ↦ ζ`, `q′_a^{Z′} ↦ q′_n^{Z′}`, `q_4 ↦ q_4` by (L3)); along `[1]`, `ζ′_V ↦ −ζ`.
`ε_s(V) = −ε_s`. Contributions (Table W rows Z1–Z7):

* **Z.1** (`A = 0`) `X^ψ·D1(V) = −(e/λ)ε_aζ^{−1}([1] + rp_n[x])_{I→T_a}`.
* **Z.2** (`Z = Z′ = 0`) `X^ψ·D2(V) = −(e/t)ε_zζ^{−1}([1] + r[x])_{I→T_z}`.
* **Z.3** (`A = Z = 0`) `X^ψ·D3(V) = r²λε_zζ^{−2}(q′_a^{Z′}q′_n^{1−Z′} − q′_n^{Z′}q′_a^{1−Z′})([1] + r[x])_{I→T_z} = (−1)^{1−Z′}r²λt′ε_zζ^{−1}([1] + r[x])`
  (via `[1]`: `ζ^{−1}·rλq′_a^{Z′}(−ε_z)(−ζ)^{−1}·(r²q′_n^{1−Z′}[x] + rq′_n^{1−Z′}[1])` by Z2; via `[x]`: `rζ^{−1}·rλq′_n^{Z′}(−ε_z)ζ^{−1}(q′_a^{1−Z′}[1] + rq′_a^{1−Z′}[x])`; (L2)).
* **Z.4** (`A = 0`, `Z ∨ Z′`) `X^ψ·D4(V) = r²ε_aζ^{−2}(q_4^{(Z,Z′)}q̂ − (q_4^{(Z,Z′)})^xq̂^x)([1] + rp_n[x])_{I→T_a}`, `q̂ = q_n^{1−Z}q′_n^{1−Z′}`, `·^x` = `x_a ↔ x_n`
  (Z3). Values: state `001`: `t′(q_n − q_a) = −tt′ζ`; state `010`: `t(q′_n − q′_a) = −tt′ζ`; state `011`: `q_4 − q_4 = 0` (L3). So
  `Z.4 = (e/λ)ε_aζ^{−1}([1] + rp_n[x])` in `001`, `010`, and `0` in `011`.
* **Z.5** (`A = 0, Z = 1, Z′ = 0`) `c_zT_z·D2(I−z−n+a) = −rtσ_{az}(e/t)(−ε_z)[x] = reε_a[x]_{I→T_a}` (Z4; `ε_z(I−z−n+a) = −ε_z`).
* **Z.6** (`A = Z = 0, Z′ = 1`) `c_{z′}T_{z′}·D2(I−z′−n+a) = −r(et′/t)ε_aε_zε_{z′}[x]_{I→T_{z′a}}` (`ε_z(I−z′−n+a) = ε_z`).
* **Z.7** (`A = 0, Z = Z′`) `X1·X^ψ = (e/λ)ε_aζ^{−1}([1] + rp_a[x])_{I→T_a}` (Z5).
* **Z.8** (`Z = 0, A ≠ Z′`) `X2·X^ψ = (e/t)ε_zζ^{−1}([1] + r[x])_{I→T_z}`.
* **Z.9** (`A = Z = 0, Z′ = 1`) `X2·c_zT_z = (e/t)ε_z·rtσ_{az}[x] = reε_a[x]_{I→T_a}` (`c_z(I+z) = rtσ_{az}`).
* **Z.10** (`A = Z = 0, Z′ = 1`) `X2·c_{z′}T_{z′} = r(et′/t)ε_aε_zε_{z′}[x]_{I→T_{z′a}}` (`c_{z′}(I+z) = rt′σ_{az′}`).
* **Z.11** (`A = 0`, `¬(Z∧Z′)`) `X3·X^ψ = 0`: with Z6, `−rq_3ε_aζ^{−1}[−ζ^{−1}(r²p_aq̂[x] + rq̂[1]) + rq̂ζ^{−1}([1] + rp_a[x])] = 0`,
  `q̂ = q_a^Zq′_a^{Z′}` (the coefficient `ζ_{I+a}^{−1}` pulls back to `−ζ^{−1}` along `[x]`).
* **Z.12** (`A = 1, Z = 0`) `X4·X^ψ = 0` likewise (Z7).

Per state (by the presence tables; `F_tr` at `I` and `D2` at the vertices `I−j−n+a` as stated):
* **000**: Z.1, Z.2, Z.3 (`Z′ = 0`), Z.7, Z.11. `T_a`: Z.1 + Z.7 `= (e/λ)ε_aζ^{−1}r(p_a − p_n)[x] = reε_a[x] = eh` (L2). `T_z`: Z.2 + Z.3
  `= ε_zζ^{−1}(r²λt′ − r²λt′)(…) = 0`.
* **001**: Z.1, Z.3 (`Z′ = 1`), Z.4, Z.6, Z.8, Z.9, Z.10, Z.11. `T_a`: Z.1 + Z.4 + Z.9 `= reε_a[x] = eh`. `T_z`: Z.3 + Z.8 `= 0`. `T_{z′a}`: Z.6 + Z.10 `= 0`.
* **010**: Z.1, Z.4, Z.5, Z.11. `T_a`: `reε_a[x] = eh`.
* **011**: Z.1, Z.4 (`= 0`), Z.7. `T_a`: `reε_a[x] = eh`.
* **100**: Z.2, Z.8, Z.12. `T_z`: `0`; `eh = 0`.
* **101**: Z.12 `= 0`. **110**, **111**: no term; `eh = 0`. ∎ (d)

This completes the proof of Theorem 19.1.

## 7. Consequences

**Theorem 19.2 (one-stack data of an F1 word) [proved; R19: correct; uses 18 Prop. 4.1 (refereed in R18, unchanged)].** Let `u = u′·n` be
an F1 word satisfying (H) and the pairing identity at every slot of `u′`. Let `μ` be the least monomial with `μγ_j(c_0)`
polynomial for all `j` (16 Prop. 1.4; `c_0 := Q − e x_n` is a central linear form on `C(u′)`, 16 Def. 1.2) and `K := Σ_jμγ_jY_j`
(18 Prop. 4.1: `[d′, K] = μc_0`). Then `(R, H^Y := μH^Y_div − 1⊗K)` is a Y-datum and `(R, H^X := μH^X_div + K⊗1)` an X-datum of
normalisation `μ` (16 Def. 1.3): `μRF + [d_L, H^Y] = μe·x_n` on `C_L`, `μFR + [d_R, H^X] = μe·x_n` on `C_R`, with `R` of Theorem 19.1
(a) anti-chain and `μe = −μr²λtt′` a non-zero monomial up to sign.
*Proof.* Theorem 19.1 (b), (c); `[d_L, 1⊗K] = 1⊗[d′,K] = μc_0` and `[d_R, K⊗1] = −[d′,K]⊗1 = −μc_0` (`d_L = 1⊗d′`, `d_R = −d′⊗1`; adding a
far strand is a homomorphism). ∎

**Theorem 19.3 (adjacent gluing maps) [proved; R19: correct, modulo 18 Prop. 4.1, Thm. 4.4, Prop. 4.5, Cor. 4.6, Prop. 5.2,
Prop. 6.1 — refereed in R18 (correct; after the revision of 18, Thm. 4.4 and Cor. 4.6 carry the hypotheses (★) and (E) at the twin
slot, which hold here, see the proof; the revised Thm. 4.4 re-checked in R19) — for class C alternatively 18 Cor. 4.6′ (R19:
correct) — and 14 Prop. 1.1 (refereed, R14_15)].** Let `S_{J′} → S_J` be an adjacent step of a minuscule cup brane
with 12's default chains (so `p` is outermost in the left stack word `J·p` and in the right stack word `K′·p`; envelopes in the
sign convention of `PROOFS` Prop. 6), and let each of the two stack words `w = w′·p` be of one of the classes
* **A**: `p` has no twin, `w′` multiplicity-free;
* **B** (= F1): `p` has exactly one twin, `w′` otherwise multiplicity-free;
* **C**: `p` has no twin, `w′` has exactly one twin pair `(y, b)` and is otherwise multiplicity-free.
Then the map `G = λG_AB + μG_BC + G_BB` of 18 Prop. 5.2, built from the X-datum of `J·p` and the Y-datum of `K′·p` below, is an
anti-chain map `S_{J′} → S_J`, and `G(∅ → ∅) ≠ 0`.
* class A: `R = Ψ_p`, `H^Y = −1⊗K`, `H^X = K⊗1`, `K` from 18 Prop. 4.1 (this is 12 Thm. 2.3 / 18 Thm. 18.2 (c));
* class B: Theorem 19.2;
* class C: `R = Ψ_p`, `F = Φ_p` (no twin: the move of `p` crosses no strand of its colour, and no tree with mover `j < p` contains
  a pair `(·, p)`), `RF = FR = P_p = Q_p` (06 Prop. 3.5; `P_p` is one linear factor by the pairing identity), `H^Y = −1⊗K`,
  `H^X = K⊗1` with `[d′, K] = μc_0` on `C(w′)` from **18 Cor. 4.6**, whose hypothesis (i) at `b` is Theorem 19.1 (e) for the F1
  word `w_{≤b}` (which satisfies (H) by Lemma 1.1) — **or from 18 Cor. 4.6′**, which needs no hypothesis (i): since `γ_b = 0`,
  (i) enters Cor. 4.6 only through the vanishing summand `γ_b𝔨_b` (the cleaner citation; see the Remark below; R19 C7).
*Proof.* *Hypotheses of the cited results.* Every stack word of a minuscule poset satisfies the pairing identity at every slot
(09 Prop. 2.2 / 14 Def. 3.2; checked for every word used, `19_coverage.py`), so 18 Prop. 4.1 applies to the multiplicity-free
prefixes. For class C: `w′` satisfies (M2) and has exactly one twin pair; `w_{≤b}` is an F1 word (its only pair is `(y,b)`, `b` its
last slot) satisfying (H) (Lemma 1.1); Theorem 19.1 (e) gives 18 Thm. 4.4 (i) at `b` with the `h` of (★) (§1.4) *(hypotheses of the
revised 18 Thm. 4.4 at `b`: (★) holds because the prefix `w_{<b}` at the twin slot is multiplicity-free — 18 Prop. 3.0(a), §1.4 here;
`h = −r_cÊ` has exchange shape (E); and since (H) gives the pairing identity at `b`, `δQ_b = e_b` (18 Lemma 4.2(c)), so 18's
`Q̃ = Q_b + (δQ_b)h` is the `Q̃` of Theorem 19.1 (e); `γ_b` is the scalar coefficient of `Q_b`)*; 18 Thm. 4.4 (ii)
at `b` is 18 Prop. 4.5 (`w_{<b}` multiplicity-free, `K_g` Koszul with scalar coefficients by 18 Prop. 4.1); the slots of `w′` above `b`
have no twin (`Γ = id`, `𝔨 = Ψ`); so 18 Cor. 4.6 gives `K`. *One-stack data.* Class A, C: `μRF + [d_L, −1⊗K] = μQ_p − μc_0 = μe·x_p`
and `μFR + [d_R, K⊗1] = μe·x_p`, `R = Ψ_p` anti-chain (18 Thm. 2.8 (a): naturality, 06 Prop. 4.2). Class B: Theorem 19.2. In all
classes the normalisation `α = μ_Xe_X`, `β = μ_Ye_Y` is a non-zero monomial up to sign. *Assembly.* 18 Prop. 5.2 (hypotheses:
`p` outermost in both stacks — 12's default chains, R14_15; `α, β ≠ 0`), which rests on 14 Prop. 1.1 (main statement, refereed);
the data entering it are `(μ_XR, H^X)` and `(μ_YR, H^Y)` (the edge carries the normalisation; 18 C8).
*Non-vanishing.* 18 Prop. 6.1. ∎

*Remark (after the revision of 18; not used above).* For class C the detour through Theorem 19.1 (e) is not needed: the twin-slot
coefficient `γ_b` of the expansion of `c_0` vanishes and the dot-lemma homotopy is the Koszul sum `Σ_{j≠b}μγ_jY_j` on the tree cube
of `w′` (18 Cor. 4.6′, R18's argument, written post-R18; refereed in R19: correct). So the steps with both words in {A, C} do not
depend on 19.

*Not proved:* that `G(∅→∅)` is not null-homotopic (the `H_0`-span emptiness of 18 §6; computed elsewhere).

**Coverage** (`checks/19_coverage.py`, log `19_logs/coverage.log`: every step of the case, classes of both stack words, (H)
checked for every class-B word and for `w_{≤b}` of every class-C word — it holds in all of them):

| case | steps | Theorem 19.3 applies | steps | of which proved without 19 (both words in {A, C}; 18 Thm. 18.2 (c), (c′)) |
|---|---|---|---|---|
| `sl_4 ω_2` | 6 | **6** | all | 4 (1–4) |
| `sl_5 ω_2` | 12 | **10** | 1–10 | 6 (1, 4, 5, 7, 8, 9) |
| `sl_6 ω_2` | 20 | **12** | 4–13, 15, 16 | 6 (4, 8, 9, 12, 13, 15) |
| `sl_7 ω_2` | 30 | **12** | 8, 9, 11–14, 16–19, 22, 23 | 6 (8, 13, 14, 18, 19, 22) |
| `sl_8 ω_2` | 42 | **12** | 13, 14, 17–20, 23–26, 30, 31 | 6 (13, 19, 20, 25, 26, 30) |
| `D_4 ω_1`, `D_4 ω_3` | 8 each | **6** each | 1–6 | 4 each (2–5) |
| `D_5 ω_1`, `D_6 ω_1`, `D_7 ω_1` | 10, 12, 14 | **6** each | 2–7; 3–8; 4–9 | 4 each (3–6; 4–7; 5–8) |
| `D_5 ω_5` | 20 | 4 | 8–11 | 2 (8, 11) |
| `sl_6 ω_3` | 30 | 12 | 8–10, 12–17, 19–21 | 8 (8, 10, 13–16, 19, 21) |
| `sl_7 ω_3` | 60 | 4 | 25, 27, 33, 37 | 4 (all four) |
| `E_6 ω_1`, `E_6 ω_6`, `D_6 ω_6`, `sl_8 ω_3` | 36, 36, 48, 105 | 0 | (no step has both stack words in A/B/C) | 0 |

*(Revised after R18; see REVISION NOTES.)* The first seven rows reproduce 18's corrected coverage table (18 §3.6, after R18 R4):
its column "modulo (Div)_X / (Div)_Y in F1" — 6, 10, 12, 12, 6, 6, 6 (round 3 of 18 called it "modulo (Div*) in F1") — is the
column "Theorem 19.3 applies", which is now "proved, modulo the refereed results of 18 named in Theorem 19.3, and 19 itself (not
refereed)" [after R19: 19 refereed, correct]; its column "proved" — 4, 6, 6, 6, 4, 4, 4 (round 3 of 18 had 4 throughout; R18 added
the steps with a class-C word) — is the last column here, which does not use 19 (class A: 18 Prop. 4.1; class C: 18 Cor. 4.6′,
post-R18, refereed in R19). The steps that need 19 are exactly those with a class-B word on at least one side. The last column was
computed by `checks/F18_coverage.py` (logs `F18_logs/coverage.log`, `coverage_more.log`), which also reproduces the "applies" lists;
R19's own classifier reproduces every "applies" list and every "both in {A, C}" list on the 17 cases (`R19_logs/coverage.log`). The other steps need (Div*) at a twin slot
whose prefix has a twin pair (class B2) or more than one prefix pair (class X) — not treated here.

## 8. Checks

All exact over `ℚ(r, t, u)` / `ℚ[r,t,u]`; own scripts; logs in `checks/19_logs/`.

| script | what | result | log |
|---|---|---|---|
| `19_closed.py` | closed forms of §2 (`d_L, d_R, F, h, R`, Rule D, Rule X = Rule X′) vs the reference implementations (tree formula, `14_rdiv`, `11_transport`, `16_rules`, `16_sigma1`), every source; controls: `R` without `R₁`, `−h` | 0 mismatches on 45 words; controls differ at every word | `closed.log` |
| `19_dict.py` | Lemma 2.5 in the KLRW algebra, every source; control: bigon factor dropped | 0 failures; controls fail wherever the factor is `≠ 1` | `dict.log` |
| `19_wtable.py` | Table W from the label positions, every row at every source | 75 rows, 0 mismatches on 49 words | `wtable.log` |
| `19_engine.py` | proof model: all maps in bracket form (dictionary), products by Lemma 2.1 (a) from positions, no KLRW algebra; (Div)_Y, (Div)_X, `Z = eh` at every source; controls: sign of each of D1–D4, X1–X4 flipped, `R₁` dropped | exact on 49 F1 words (sl_4…sl_8 ω_2, D_4…D_7 ω_1, D_4 ω_3, E_6 ω_1/ω_6, D_6 ω_6, sl_8 ω_3); every control fails | `engine_F1.log` |
| `19_local.py` | the identities (L0)–(L4) and every component identity of §§4–6, symbolically (sympy, generic symbols), **with the contributions as transcribed from the text**: it checks the arithmetic, not the derivation of the contributions (that is `19_engine.py`; R19 C6); control: each contribution's sign flipped | 98 identities, 0 failures; all controls detected | `local.log` |
| `19_assembled.py` | `[D, 𝔨] = Q̃` in the KLRW algebra (06_lib tree formula) at every vertex of `C(u)`, closed forms of §2; `d_LR + Rd_R = 0`; controls: each of D1–D4, X1–X4 flipped, `R₁` dropped, `e·h` dropped; and with Rule X′ in place of Rule X | **exact** on 33 words: `2132`, `2312`, three more of 18's 26 (`213452`, `5643215`, `123543`), and **28 not among them**: `D_6 ω_1` (`1234564`, `1234654`), `sl_8 ω_2` (`6756`, `67546`, `675436`, `6754326`, `67543216`, `21345672`), `E_6 ω_1/ω_6` (`134254`, `654324`, `1342564`, `6543214`, `654234`, `134524`, `1345624`, `6542314`), `D_6 ω_6` (`64534`, `64354`, `643254`, `645324`, `6453214`), `D_7 ω_1` (`12345675`, `12345765`), `sl_8 ω_3` (`3243`, `32143`, `56745`, `321453`, `567435`); every control fails at every word (e.g. `2132`: D1 12, D2 10, D3 8, D4 8, X1 6, X2 5, X3 7, X4 4, no `R₁` 9, no `eh` 4 of 16 vertices); Rule X′ in place of Rule X: exact | `assembled.log`, `assembled_8.log` |
| `19_coverage.py` | classes per step, (H) and the pairing identity | table of §7 | `coverage.log` |

Independence: `19_engine.py`, `19_wtable.py`, `19_local.py` do not use the KLRW implementation; `19_dict.py`, `19_closed.py`,
`19_assembled.py` use it only through `06_lib` (states, generators, brackets, tree formula) and compare with 14/16/11's code.

## 9. Status

**Proved completely** (inputs: relations, (F1), (F1′), 06 Props. 3.2, 3.3, 3.5, Thm. 6.2 (for (★) only), `PROOFS` Lemma 1, Prop. 2,
Thm. 9, 01 Def. B.10, the tree formula):
* Lemma 1.1 ((H) from the pairing identity; the argument of 18 Lemma 2.1, reproduced).
* Lemmas 2.1–2.3, 2.5, 2.7, Table W; Proposition 2.4 (the edge of an F1 word in closed form, exact division, anti-chain).
* **Theorem 19.1: (Div*) for every F1 word satisfying (H)**, with 16's Rule D, Rule X and `c = 0`: (Div)_Y, (Div)_X and
  `F H^Y + H^X F = e·h`. In particular 16's Rule D (in F1: D1–D4, no completion) and Rule X are correct in every F1 configuration
  satisfying (H) — there is no counterexample to correct. ((H)(ii) only for the inner linker since R19, C1.)
* *Refereed in R19* (no fatal or repairable error; cosmetic points C1–C7 applied here): all of the above, and Theorems 19.2, 19.3 below.
* *After R19, proof supplied by the referee, not independently refereed:* **Lemma 2.6′** (Rule X′ = Rule X in F1; R19 S2).

**Proved assuming results of 18 (refereed in R18; revised after it — the hypotheses added there hold in F1, see REVISION NOTES;
the revised Thm. 4.4 and Cor. 4.6′ re-checked in R19):** Theorem 19.2 (18 Prop. 4.1), Theorem 19.3 (18 Prop. 4.1, Thm. 4.4, Prop.
4.5, Cor. 4.6 or Cor. 4.6′, Prop. 5.2, Prop. 6.1; and 14 Prop. 1.1, refereed): the gluing maps of the steps in the table of §7 are
anti-chain maps with `G(∅→∅) ≠ 0`. 19 was refereed in R19 (correct, modulo these results of 18).

**Verified only by computation:** Remark 2.4′ (the edge for every F1 word with a free linker, `λ ↦ δP_a`; 5 words, by the
referee); Theorem 19.1 on the four words violating the first version's (H)(ii) for `z′` (by the referee; for `42312` with `z > z′`
the text's proof does not apply as written); `h` = 11's transport row in F1 (it is proved to be 06 Def. 6.2's block, which is what
(★) needs); the `H_0` non-triviality of `G(∅→∅)` (elsewhere). *(Rule X′ = Rule X in F1 was listed here before R19; it is now
Lemma 2.6′.)*

**Remarks / corrections.**
* In F1 the division edge is not the bare move: the hand-over terms of `ζ′^{−1}(−rX − d_Lk + kd_R)` cancel except at the mover `a`,
  where the two paths carry the different bigons `p_a`, `p_n` (Prop. 2.4). 18 Prop. 6.1's "bare move plus terms of the bijection
  `(a p)`" is consistent (at `∅` the correction vanishes; after R18, 18 Remark 6.2 shows the `(a p)`-terms vanish for every (M2)
  one-twin word with a free linker).
* The dictionary needs the bigon factors of Lemma 2.5 (the basis braids D3, D4, X3, X4 are not `ζ^{∓1}`-multiples of a bracket
  plus `r` times the other bracket in general); this is where 16's case distinctions `q(a,z′)` vs `1` in D3 and the shape of `q_4`, `q_3`
  come from: `q_4^{(Z,Z′)}` and `q_3^{(Z,Z′)}` are divided differences of the linker bigons (§2.6).
* Not treated: twin slots whose prefix has a twin pair (classes B2, X of the coverage), where 16's completion terms (A1), (A2) and
  the transfer through `G′` (18 §3 (ii)) enter. (After R18, (★) is available there too — 18 Prop. 3.0(b) with 06 Conjecture H's
  `h_H`, written post-R18 and refereed in R19 — but (Div*) itself is open there.)

**Scripts** (`proofs/checks/`, `sage -python` except `19_local.py`, plain `python3`): `19_lib.py` (closed forms, Rule D, Rule X,
access to the reference code), `19_closed.py`, `19_dict.py`, `19_engine.py`, `19_wtable.py`, `19_local.py`, `19_assembled.py`,
`19_coverage.py`. Logs: `19_logs/{closed,dict,wtable,engine_F1,local,assembled,assembled_8,coverage}.log`.
