# 18 — The adjacent gluing maps of the cup brane when every colour occurs at most twice in each stack

## REVISION NOTES (after the referee report `R18_referee.md`; fixer, 2026-11-29)

* **After the referee report `R19_referee.md`** (2026-11-29; R19 refereed 19 and the post-referee additions of this file; no fatal
  and no repairable error): Prop. 3.0(a), (b), (c), Cor. 3.0′, Lemma 4.2(a), (b), (c), the revised Prop. 3.6, Prop. 4.3, the revised
  Thm. 4.4 and Cor. 4.6′ were re-derived by hand and found correct (Prop. 3.0(b) and (★) for `h_H` also computed on 8 new (M2)
  words, Conjecture H at every twin slot of 6 words). One cosmetic point in this file, **C8** (a garbled phrase in Step 2 of the
  proof of Prop. 3.0(b), `{B_p, α}`), applied; the status labels of these statements updated. Not covered by R19 and still
  not refereed: Remark 6.2, and Thm. 18.2 (c′), (f) and the restated (d), (e) as separately stated (they restate Cor. 4.6′, Prop.
  3.0, the results of §3 and Cor. 4.6 / Thm. 4.4). No other change.

Status after the revision: refereed once (R18: no fatal error, four repairable points R1–R4, nine cosmetic C1–C9), then
revised. Statements marked **[post-referee]** are new or have rewritten proofs and are **not refereed**. No statement was
renumbered; new statements carry new numbers (Def. 3.0, Prop. 3.0, Cor. 3.0′, Cor. 4.6′, Remark 6.2). Own checks:
`checks/F18_*.py`, logs `checks/F18_logs/` (exact over `ℚ`, negative controls everywhere; only `06_lib`'s algebra primitives
are used).

* **R1 ((★) claimed for (M2) without proof).** New §3.0. The false citation is withdrawn; (★) is now a stated relation with
  three sources: **Prop. 3.0(a)** — in F1 (prefix multiplicity-free) 06 Def. 6.2 for `w` *is* `[[ζ, −r_cÊ],[0,1]]`, so 06 Thm. 6.2
  is (★) with `h = −r_cÊ` (the referee's one-line argument, written out); **Prop. 3.0(b) [post-referee]** — the referee's repair
  route carried out: `G(w) = diag(G′⊗1, 1⊗G′)·Γ_H` for every (M2) one-twin word, proved by the product rule (06 (6.1)) and a
  summation over rooted subtrees of the link forest with a three-case edge identity, then (★) for 06 Conjecture H's `h_H` by 06
  Thm. 6.2 and triangular injectivity; **Cor. 3.0′ [post-referee]**: 06 Conjecture H for every word in which every colour occurs at
  most twice (it is false in general, 11 §2; the known counterexamples have a colour four times). Checked (`F18_factor.py`): factorisation and (★) exact on 43 words (depth-3 trees, both grandchild orientations,
  two children of the root, unlinked pairs, 32 random words of `A_4`, `D_4`, `D_5`); controls fail on all 18 words with a pair
  linked to the root. Prop. 3.1, Cor. 3.2, Prop. 3.6, Lemma 4.2, Prop. 4.3, Thm. 4.4, Thm. 18.2(d) are now labelled "given (★)";
  §7 "Not proved" has a new item 0 (until Prop. 3.0(b) is refereed, their use beyond F1 is conditional on it).
* **R2 (Lemma 4.2 uses the shape of `h`).** Hypothesis **(E)** (exchange shape) stated in §3.0 and added to Lemma 4.2, Prop. 3.6,
  §4.3 / Thm. 4.4; the proof of Lemma 4.2 now says where it is used. `h_H` and `−r_cÊ` satisfy it (Prop. 3.0(c)).
* **R3 (`Q̃ = Q + e·h` needs the pairing identity at `n`).** I chose the formulation **`Q̃ := Γ^{−1}QΓ = Q + (δQ)·h`** throughout
  (Prop. 3.6(a), (b), Lemma 4.2(b), Prop. 4.3, Thm. 4.4 (i), Thm. 18.2(e), §7 item 1), because it keeps Prop. 3.6 and Thm. 4.4 true
  for every (M2) one-twin word; the old form is Lemma 4.2(c): `δQ = e` under the pairing identity at `n` (so nothing changes for
  stack words, nor in 19). §0 states the hypothesis for `Q = e x_m + c_0`. Thm. 4.4 now defines `γ_n` without assuming `Q_n`
  linear. Checked myself (`F18_star.py`): on `21342` (D_4, red 2) `Q + e·h` fails at 16/32 sources (for `e` the `x_n`-coefficient
  and for the leading coefficient), `Q + (δQ)·h` holds at 0/32; a second counterexample `12132` (A_3, red 2, with a linked prefix
  pair, `h = h_H`): the same numbers; on pairing-identity words `δQ = e` and both forms hold.
* **R4 (coverage understated).** New **Cor. 4.6′ [post-referee]**: class C needs no (Div*) — the pairing identity forbids any slot
  above `b` of colour adjacent to `c(b)`, so `γ_b = 0`, and the dot-lemma homotopy is the Koszul sum `Σ_{j≠b}νγ_jY_j` on the tree
  cube of `w′`. Class B needs only (Div)_X (left stack) or (Div)_Y (right stack). Coverage table (§3.6) corrected: "proved" column
  **4, 6, 6, 6, 4, 4, 4** (was 4 throughout), second column 6, 10, 12, 12, 6, 6, 6 now "modulo (Div)_X/(Div)_Y in F1" (proved in 19,
  not refereed). Every number verified with my own classifier (`F18_coverage.py`, also γ_b by explicit expansion at all 72
  class-C occurrences of 17 cases); the class-C dot lemma checked in the algebra on 16 words (`F18_classC.py`). §7 item 1 now
  requires (Div*) at a prefix twin slot only when `γ_b ≠ 0`; Thm. 18.2 gains (c′).
* **Cosmetic.** C1 Lemma 5.1 even clause: sign `(−1)^{|U_Y|}` added, with the two-line derivation. C2 Thm. 18.2(c): `H^Y = −1⊗K`,
  `H^X = K⊗1`. C3 Thm. 4.4: polynomiality needs `𝔨_n`, `K_g` (and `μγ_n`) polynomial — stated. C4 `A[ζ^{−1}]` → `A[Δ^{−1}]` of 06 §9.
  C5 Lemma 2.6 proof: the sentence on `{A_p, α}` corrected. C6 Prop. 4.5 proof: the sentence rewritten with both products treated
  separately. C7 §4: "[h,g] = 0 fails in every case where the lemma is needed" replaced by "holds iff `γ_n = 0`". C8 Thm. 18.1:
  dot-lemma monomials renamed `ν_X, ν_Y`, the data are `(ν_XR^X, H^X)`, `(ν_YR^Y, H^Y)`, `λ, μ` only the gluing monomials. C9 Prop.
  6.1: "plus possibly terms of `(a p)`"; moreover **Remark 6.2 [post-referee]**: these terms are zero for every free linker (the two
  hand-over terms cancel at `∅`), so `R^X(∅ → {p})` is exactly the bare move (`F18_prop61.py`, 13 words).
* **Disagreements with R18:** none. Two points go beyond the report: R1's repair route is carried out (Prop. 3.0(b)), and C9's
  "possibly zero" is "zero" (Remark 6.2).
* **What R18 refereed is unchanged in substance** except where marked: Lemmas 2.1–2.6, Thm. 2.8, Props. 3.3, 3.4, 4.1, 4.5, 5.2,
  6.1 keep their refereed statements and proofs (C5, C6 are one-sentence corrections inside proofs).

## RESUME NOTES (rounds 1–3; historical — superseded where the REVISION NOTES say so)

* **State (round 1 finished except the logs named below):** §§2–7 written.
  * **L1 proved** (§2, Theorem 2.8): exact division for every one-twin (M2) word with a free linker (exists in the minuscule
    range, Lemma 2.1), via the intertwiner prefix world (Koszul homotopy of the free linker) and an exact transfer lemma
    through `G′` (Lemma 2.6). Checked (own code) on sl_7 ω_2 (20 words), D_6 ω_1 (8), D_4 ω_3 (4), negative controls (§2.5).
  * **L2 partly proved** (§3): exact identity, reformulation (Cor. 3.2), first division in the intertwiner world (Prop. 3.3),
    leftward division (Prop. 3.4); the second division (3.2) and the transfer for linked prefix pairs are open. Existence of
    `H_div` in the complete ansatz computed on new words (`l2_exist.log`).
  * **L3** proved for multiplicity-free prefixes (Prop. 4.1); **16 Lemma 3.3's hypothesis `[h,g] = 0` is false** — corrected
    identity in §4 (`18_hg.py`). Dot-lemma existence + criterion computed on new words (`l3_exist.log`).
  * **L4 proved** (§5, Prop. 5.2, Prop. 6 sign convention). **L5**: `G(∅→∅) ≠ 0` proved; `H_0` span emptiness not proved.
  * Theorem as proved: §7 (Theorem 18.2) with the exact list of gaps.
* **Round 2 (after the coordinator's message):** item (1) done — §4.3: Theorem 4.4 (recursion = transfer through `Γ`;
  the needed identity is `F H^Y_div + H^X_div F = e·h`, computed on 13 words, controls), Prop. 4.5 (`ω = 0` for
  multiplicity-free prefixes, proved), Corollary 4.6 (L3 for ≤ 1 prefix twin pair modulo (Div*) at one slot). Items (2)–(4):
  (2) reduced to the single statement (Div*) (Prop. 4.3) but the second division is still open; (3), (4) not attempted.
* **Round 3 (target (Div*)):** §3.6. Proposition 3.6 (edge + both one-sided homotopies = one null-homotopy of `Q̃ = Γ^{−1}QΓ`;
  equivalent to a null-homotopy of `Q` on `Cone(Φ_n)` with polynomial `Γ`-conjugate) [proved]. Routes (a), (b) examined: two
  obstructions (the conjugated `Ψ`-block is not polynomial; a prefix-natural null-homotopy of `ρ` cannot work — 8/8 non-divisible
  exchange coefficients) — so (Div*) is **not** proved. **Erratum found and fixed:** Prop. 3.1 / Cor. 3.2 of round 1 had `ζ` on the
  wrong side of `R`; corrected (`W♯ = ζ′Rh + kΦ − 2ζ′kF`, = 14's identity). (Div*) computed on all 26 family-F1 words of seven
  cases; coverage table (proved: 4 steps per case; modulo (Div*) in F1: 6/6, 10/12, 12/20, 12/30, 6/8, 6/8, 6/10).
* **If resumed:** (1) the second division (3.2): find `E″` (start from `checks/18_l2explore.py … M`, which prints `M mod ζ`);
  (2) the conjugation formula for linked prefix pairs (compare `18_t1.py` failures with 16's (A2)); (3) the identity
  `γ_n(FH^Y_div + H^X_divF) = −g_a h` of §4; (4) a degree proof of the `H_0` span emptiness.
* **Scripts / logs:** `checks/18_*.py`, `checks/18_logs/`. Heavy jobs one at a time, with `timeout`.

---

## 0. Setting and notation

Everything as in `PROOFS.md` §1, `README_FOR_PROVERS.md`, 14 §0, 16 §0 (first-then products; `[d, X] = dX + Xd`).

*One stack.* A stack word `w = w′·m` (innermost first, `m` the last slot), red colour `k`, `c = c(m)`,
`Same = {a < m : c(a) = c}`, `N = |Same|`. `C(w) = Cone(F : C_R → C_L)`, `C_L = 1 ⊗ C(w′)` (`m ∉ I`), `C_R = C(w′) ⊗ 1`
(`m ∈ I`), `d_L = 1 ⊗ d′`, `d_R = −d′ ⊗ 1` (05 Prop. 3.3). `Ψ(I) = 𝒟(std I → std(I ∪ m))` (`I ∈ C_L`), the rightward
natural move. `ζ = ∏_{a∈Same}(x_a − x_m)`, `ζ′ = (−1)^N ζ`. `P = ∏_{y ≠ m} q_{my}`, `Q = ⌊P/ζζ′⌋_{x_m}`; under the pairing
identity at `m` (then `deg_{x_m}P = 1 + 2N`) `Q = e x_m + c_0` with `e` a monomial up to sign and `c_0` a linear form in the
dots of `w′`; for `N = 1`, `δQ := ζ^{−1}(Q − Q^τ)` (`τ`: `x_a ↔ x_m`) is a polynomial, `= e` under the pairing identity at `m`
(Lemma 4.2(c); R18 R3 — round 2 used `Q = e x_m + c_0` and `δQ = e` without stating this hypothesis).

*Hypothesis (M2):* every colour occurs at most twice in `w`. Then `N ≤ 1`, and every pair of equal colours in `w′` is
a *prefix pair* `(y, b)`, `y < b`, of a colour `≠ c` if `N = 1`.

*Free linker* (14 Def. 3.2, made independent of minuscule-ness): for `N = 1`, `Same = {a}`, a slot `z` with
`a < z < m`, `c(z) ∼ c`, `c(z) ≠ k`, and no slot `y < z`, `y ≠ a`, with `c(y) = c(z)` or `c(y) ∼ c(z)`;
equivalently the bigon of `z` with everything inner to it is `P_z = q_{za}`.

## 1. The theorem and the lemmas (statements)

**Theorem 18.1 (target).** Let every colour occur at most twice in each stack word of an adjacent step
`S_{J′} → S_J` (`J′ = J ⊔ {p}`), with `p` outermost in the left stack of `S_{J′}` and in the right stack of `S_J`.
Then the map `G = λG_AB + μG_BC + G_BB` of Prop. 5.2, built from the X-datum `(ν_XR^X, H^X)` of `J·p` and the Y-datum
`(ν_YR^Y, H^Y)` of `K′·p` — `R` by exact division with the explicit `k`; `H^X = ν_XH^X_div + K_X⊗1`, `H^Y = ν_YH^Y_div − 1⊗K_Y`,
`[d′, K] = νc_0` the dot lemma of the side with its least monomial `ν`, so that `ν_XF^XR^X + [d_R, H^X] = ν_Xe_Xx_p` and
`ν_YR^YF^Y + [d_L, H^Y] = ν_Ye_Yx_p`; `λ, μ` the gluing monomials of Prop. 5.2 for `α = ν_Xe_X`, `β = ν_Ye_Y` — is an anti-chain
map `S_{J′} → S_J` and its component `G(∅ → ∅)` is not null-homotopic (over the polynomial algebra). *(Round 1 wrote
`G = λR^X + μR^Y + λH^X + μH^Y` with `H = μH_div − 1⊗K`, using `μ` both for the dot-lemma monomial and for a gluing
coefficient; with normalised `R` the pair `(R, μH_div − 1⊗K)` is not a datum — the edge must carry the normalisation, R18 C8.)*

* **(L1) Division.** Under (M2) with `N = 1` and a free linker `z`, `Ψ − d_L k + k d_R ∈ ζ′·Hom(C_L, C_R)`; the
  quotient `R` is an anti-chain map. Cases: no twin (`N = 0`, `R = Ψ`); twin with free linker; twin without
  free linker (no linker at all is excluded by the pairing identity at `a` and `m`; linkers but none free by the pairing
  identity at the linkers as well, Lemma 2.1). **[proved, §2]**
* **(L2) Division homotopy.** `RF + [d_L, H_div] = Q` on `C_L` with an explicit `H_div`. **[partly proved, §3; existence computed; in F1 proved in 19 Thm 19.1, refereed in R19]**
* **(L3) Dot lemma.** `[d′, K] = μ c_0` on `C(w′)`. **[proved for multiplicity-free prefixes, §4; for ≤ 1 prefix twin pair modulo (Div*), §4.3; for one prefix twin pair and no twin at the top slot without (Div*), Cor. 4.6′ (post-referee); computed otherwise]**
* **(L4) Assembly.** Through 14 Prop. 1.1 (signs of R14_15) and the two-stack tensor structure. **[proved, §5]**
* **(L5) Non-triviality.** `G(∅ → ∅) ≠ 0` **[proved, §6]** and not null-homotopic **[computed elsewhere, not proved]**.

(Proofs and status: below, filled in lemma by lemma.)

## 2. L1: the rightward edge by exact division  **[proved]**

Throughout this section `w = w′·m` satisfies (M2) and `N = 1`, `Same = {a}`. The strand starting at the slot `m` of
`I ∈ C_L` (far left) is called `α`, the strand starting at the slot `a` is called `β`. All brackets are those of 06 §6.1:
`[τ]_{I→J} = 𝒟(std I → τ^{−1}·std J)` (φ at every crossing of two black strands of one colour, ψ otherwise),
with all polynomial coefficients written at the source (06 Prop. 3.3). "Modulo `ζ′`" means: modulo the right
`A`-submodule `ζ′·e_IAe_K` (a polynomial at the source times an element), componentwise.

**Two worlds.** Besides the tree prefix complex `(C′, d′)` (`d′²= 0` by Theorem 9) we use the *intertwiner prefix
complex* `(C′_Φ, d′_Φ)` (06 Def. 4.1, `d′_Φ² = 0` by 06 Prop. 4.3), on the same cube, and its extensions
`d_{Φ,L} = 1 ⊗ d′_Φ` on `C_L`, `d_{Φ,R} = −d′_Φ ⊗ 1` on `C_R` (the `−` is the Koszul sign of `m`: 06's sign
`(−1)^{#{i∈I:i>j}}` contains `m > j`). The two are related by the comparison map `G′ : C′_Φ → C′` of 06 Def. 6.2 for
the word `w′` (every colour at most twice in `w′`): `d′_Φ G′ = G′ d′` (06 Thm. 6.2, first-then products). Hence
`(1⊗G′)d_L = d_{Φ,L}(1⊗G′)` and `(G′⊗1)d_R = d_{Φ,R}(G′⊗1)`.

**Definition 2.0.** `X(I) := [(a m)]_{I → I∪m}` (`I ∈ C_L`): the *hand-over* — `α` ends in the slot `a`, `β` in the slot `m`,
no other strand moves. For a slot `z` with `a < z < m` put, for `I ∈ C_L`,
`κ_z(I) := ε_z(I)·[(a m)]_{I → I∪{z,m}}` if `z ∉ I` and `κ_z(I) := 0` if `z ∈ I`, with `ε_z(I) = (−1)^{#{i∈I : i>z}}`; and
`k := −r_c κ_z`. (This is 14 Def. 3.2; see Remark 2.7 for the bracket versus the klrw basis braid.)

### 2.1 Linkers

**Lemma 2.1 (free linkers exist) [proved].** Let `w` satisfy (M2), `N = 1`, and let the pairing identity
`δ_{c(j),k} + A_j − 2N_j = 1` (`A_j` = number of slots `y < j` with `c(y) ∼ c(j)`, `N_j` = number with `c(y) = c(j)`) hold
at `j = a`, at `j = m` and at the linkers. Then (a) there are exactly two *linkers* (slots `a < z < m` with `c(z) ∼ c`);
(b) at least one of them is free; a linker without an earlier slot of its own colour is free.
In particular this holds for every stack word of a minuscule poset in which every colour occurs at most twice (the
pairing identity is the minuscule identity of 09 Prop. 2.2 / 14 Def. 3.2: it only counts slots of equal or adjacent
colour, which are comparable in the heap, so it does not depend on the linear extension).

*Proof.* (a) `N_a = 0` (by (M2) `c` occurs only at `a, m`), so `δ_{c,k} + A_a = 1`; `N_m = 1`, so `δ_{c,k} + A_m = 3`;
`A_m − A_a` is the number of linkers, `= 2`. (b) Let `z` be a linker with `N_z = 0`. Then `δ_{c(z),k} + A_z = 1` and
`A_z ≥ 1` (`a < z`, `c(a) = c ∼ c(z)`), so `A_z = 1`, `c(z) ≠ k`, and `a` is the only earlier slot of equal or adjacent
colour: `z` is free. It remains to exclude that both linkers `z < z′` have an earlier slot of their own colour. If
`c(z) = c(z′)`, then by (M2) `z` has none. Otherwise let `ẑ < z`, `ẑ′ < z′` with `c(ẑ) = c(z)`, `c(ẑ′) = c(z′)`. `ẑ` is not
between `a` and `m` (it would be a third linker, or equal to `z′`, which has another colour), so `ẑ < a`; likewise
`ẑ′ < a`. Then `A_a ≥ 2`, contradicting `A_a = 1 − δ_{c,k}`. ∎

So the case "twin, no linker at all" does not occur when the pairing identity holds at `a` and `m`; in the minuscule
range of this file the three cases of the brief reduce to two: no twin, or one twin with a free linker. (Concretely:
`sl_n ω_2`, box `(2,c)` with twin `(1,c−1)`: the linker `(1,c)` is free (its colour `c+1` occurs next at `(2,c+1)`, later);
`D_n ω_1`, second occurrence of `c ≤ n−3`: the linkers are the two occurrences of `c+1`, the first one is free; for
`c = n−2` both linkers `n−1, n` are free. The computations of §2.5 list the free linkers of every word.)

### 2.2 The hand-over modulo `ζ′`

**Lemma 2.2 [proved].** `Ψ = ζ′·Ψ^ψ − r_c X` with `Ψ^ψ := D_1ψD_2`, where `Ψ = D_1 g D_2` is a reduced word of `Ψ(I)` and `g`
its letter crossing `α` and `β`. In particular `Ψ ≡ −r_c X` modulo `ζ′`.

*Proof.* `α` crosses every other strand once; the only one of its colour is `β` (N = 1), and at that crossing `α` is
on the left; so `g = φ = (x_α − x_β)ψ − r_c` (README; dots at the source of `g`). `D_1` crosses `α` only with strands of
other colours or `W` and does not touch `β`, so `(x_α − x_β)` slides to the source ((R1), (R2)), where it is
`x_m − x_a = ζ′`. The word `D_1D_2` read without the crossing moves `α` from the far left to the place of `β` and then
`β` to the far right; it inverts exactly the pairs `{α, y}`, `y` between `α` and `β`, and `{β, y}`, `y` right of `β`, once
each, so it is a reduced word of the bijection `(a m)`, without a crossing of two strands of one colour (the strands of
colour `≠ c` do not move): `D_1D_2 = X(I)` (06 Prop. 3.2). ∎

**Lemma 2.3 (naturality modulo `ζ′`) [proved].** (a) For every element `b` of the algebra of `w′` between two states,
`(1⊗b)Ψ = Ψ(b⊗1)`. (b) `ζ′` commutes with `1⊗b` and `b⊗1`. (c) `e_IAe_K/ζ′e_IAe_K` is a free module over the domain
`R[x]/(x_m − x_a)` (`x` = the dots of the source state); hence `r_c` and every polynomial in the source dots that is not
divisible by `x_m − x_a` act injectively on it. (d) Consequently `(1⊗b)X ≡ X(b⊗1)` modulo `ζ′` for every `b`.

*Proof.* (a) is 06 Prop. 4.2 with left and right exchanged (the proof is the same, generator by generator; 14
Prop. 2.1 and R14_15 §B.1, via the anti-involution "read upside down", which preserves (R1)–(R4) and sends `φ ↦ −φ`).
(b) `x_m` is the dot of a spectator strand; `x_a` is the dot of the only strand of colour `c` of `w′`, which slides
through every generator of the algebra of `w′` ((R1), (R2)). (c) (F1)(ii): `e_IAe_K` is free over `R[x]` with basis
the klrw braids. (d) By Lemma 2.2 and (a), (b): `r_c((1⊗b)X − X(b⊗1)) = ζ′((1⊗b)Ψ^ψ − Ψ^ψ(b⊗1))` (using (b) to move `ζ′`),
which is `0` modulo `ζ′`; cancel `r_c` by (c). ∎

### 2.3 The intertwiner world

**Lemma 2.4 (Koszul homotopy of one slot; 09 Prop. 8.2) [proved].** For a slot `z` of `w′` let
`Y_z(I) := ε_z(I)·𝒟(std I → std(I ∪ z))` for `z ∉ I`, `0` for `z ∈ I`. Then on `C′_Φ`
`d′_Φ Y_z + Y_z d′_Φ = P_z·id`, `P_z := ∏_{y<z} q_{zy}·q_{zW}` (labelled, 06 Def. 3.4). The same holds on `C_L` for `1⊗Y_z`
with `d_{Φ,L}`, and on `C_R` for `Y_z^R(I) := ε_z(I)𝒟(std I → std(I∪z))` (`ε_z` counting `m ∈ I`) with `d_{Φ,R}`.

*Proof.* From `I ∌ z`: the term with mover `i ∈ I` of `d′_ΦY_z` is `(−1)^{n_i}ε_z(I∖i)·Φ_i(I)Ψ_z(I∖i)`, that of `Y_zd′_Φ` is
`ε_z(I)(−1)^{n_i+[z>i]}·Ψ_z(I)Φ_i(I∪z)` (`n_i = #{j∈I: j>i}`). `Φ_i` inverts `{i,y}` (`y<i`), `{i,W}`; `Ψ_z` inverts `{z,y}`
(`y<z`), `{z,W}`; the only candidate for a pair inverted by both factors is `{i,z}`, inverted by `Φ_i` iff `z<i` and by
`Ψ_z` iff `i<z`; so both products are `𝒟(std I → std((I∖i)∪z))` (06 Prop. 3.5), and the signs differ by
`(−1)^{[i>z]+[z>i]} = −1`. The term `i = z` of `Y_zd′_Φ` is `Ψ_z(I)Φ_z(I∪z) = P_z e_I` (every pair inverted by `Ψ_z` is
inverted back), sign `ε_z(I)² = 1`. From `I ∋ z`: only `Φ_z(I)Ψ_z(I∖z) = P_z`, sign `(−1)^{n_z}ε_z(I∖z) = 1`. On `C_L`
nothing changes (`m ∉ I`, `α` a spectator); on `C_R`, `ε_z` and `d_{Φ,R}` both acquire the sign of `m`, which cancels. ∎

**Lemma 2.5 (division in the intertwiner world) [proved].** Let `z` be a free linker, so `P_z = q_{za}`. Then
`X ≡ d_{Φ,L}κ_z − κ_z d_{Φ,R}` modulo `ζ′`, hence `Ψ − d_{Φ,L}k + k d_{Φ,R} ≡ 0` modulo `ζ′`.

*Proof.* *Step 1: `(1⊗Y_z)·X = P_z·κ_z`.* For `z ∉ I` the product `Ψ_z(I)·X(I∪z)` is, by 06 Prop. 3.5, the bracket
`[(a m)]_{I→I∪{z,m}}` times the `q` of the pairs inverted in both factors. Positions (`pos_I(s) = ±s`): `Ψ_z` moves `z` from
`−z` to `+z` and inverts it with the strands of the slots `< z` and with `W`, not with `α` (at `−m`, outside); `X` moves
`α` from `−m` to `pos_I(a)` and `β` from `pos_I(a)` to `+m`. `{z,β}` is inverted by both (`a < z`, and `+z` lies between
`pos(a)` and `+m`); `{z,α}` is not inverted by `Ψ_z`. So the product is `q_{zβ}·[(a m)] = q_{za}[(a m)]`, and with the signs
`(1⊗Y_z)X = P_zκ_z` (the labels of `z` and `β` at the source are `z`, `a`). For `z ∈ I` both sides vanish.
*Step 2.* By Lemma 2.4, `P_z X = (d_{Φ,L}(1⊗Y_z) + (1⊗Y_z)d_{Φ,L})X`. By Lemma 2.3(d) with `b` the components of `d′_Φ`,
`d_{Φ,L}X ≡ X(d′_Φ⊗1) = −Xd_{Φ,R}`, and `1⊗Y_z` preserves `ζ′·A` (Lemma 2.3(b)). So
`P_zX ≡ d_{Φ,L}(P_zκ_z) − P_zκ_zd_{Φ,R}`. The labelled polynomial `P_z` slides through the brackets of `d_{Φ,L}`
(06 Prop. 3.3): `d_{Φ,L}P_z = P_zd_{Φ,L}`. Hence `P_z·(X − d_{Φ,L}κ_z + κ_zd_{Φ,R}) ≡ 0`; `P_z = t_{c(z)c}x_z + t_{c,c(z)}x_a`
is not divisible by `x_m − x_a`, so Lemma 2.3(c) cancels it. The second statement follows with Lemma 2.2. ∎

### 2.4 Transfer to the tree world

**Lemma 2.6 (κ intertwines `G′`) [proved].** For a free linker `z`, exactly (not only modulo `ζ′`):
`(1⊗G′)·κ_z = κ_z·(G′⊗1)` as families `C_L → C_R`.

*Proof.* Recall `G′(V) = Σ_{F⊆𝔓′(V)} ε(V,F)γ_F(V)[σ_F]_{V→V_F}` (06 Def. 6.2 for `w′`; `𝔓′(V)` = prefix pairs `p = (a_p,b_p)` with
`a_p ∉ V ∋ b_p`; on `C_L`, `C_R` the strand `m` is a spectator and, being the largest slot, does not change `ε`). No prefix
pair contains `a` or `m` (they are the only slots of colour `c`), and no prefix pair has `b_p = z` (`z` is free).
*`z ∈ I`.* `κ_z(I) = 0`; on the left, `z ∈ I_F` for every `F` (`z` is not a `b_p`), so `κ_z(I_F) = 0`.
*`z ∉ I`.* Left side: `Σ_{F⊆𝔓′(I)} ε(I,F)ε_z(I_F)γ_F(I)[σ_F]_{I→I_F}[(a m)]_{I_F→I_F∪{z,m}}`, where only `F` with `z ∉ I_F` contribute,
i.e. `F ∌ (z, z″)` if `z` is the inner slot of a prefix pair `(z,z″)`. Right side:
`Σ_{F⊆𝔓′(I∪{z,m})} ε_z(I)ε(I∪{z,m},F)[(a m)]_{I→I∪{z,m}}·γ_F(I∪{z,m})[σ_F]`; and `𝔓′(I∪{z,m}) = 𝔓′(I) ∖ {(z,z″)}` (the pair
`(z,z″)` is no longer available once `z` is up; no pair has `b_p ∈ {z, m}`). So both sums run over the same `F`, with the
same target `I_F ∪ {z,m}` and the same total bijection `τ = (a m)σ_F` (disjoint supports). Term by term:
* *signs:* with `ρ_z` = right multiplication by `ξ_z` in the exterior algebra of 06 §6.1, `ε_z(V) = ⟨ξ_{V∪z}, ρ_zξ_V⟩`, and
  `θ_F` (a product of derivations with `θ_pξ_z = 0`) commutes with `ρ_z`; so
  `ε(I,F)ε_z(I_F) = ⟨ξ_{I_F∪z}, ρ_zθ_Fξ_I⟩ = ⟨ξ_{I_F∪z}, θ_Fρ_zξ_I⟩ = ε_z(I)ε(I∪z,F)`, and `m` (largest, in no pair) does not
  change `ε`;
* *coefficients:* `γ_F(V) = ∏_F(−r_p)·∏_{p∉F, b_p∈V} z_p·∏_{links in F}Q^{RL}` involves only dots of slots of prefix pairs
  (colours `≠ c`), and `b_p ∈ I∪{z,m} ⟺ b_p ∈ I`; pulled back to the source through `κ_z` (a bracket; labelled dots slide,
  06 Prop. 3.3; `τ` fixes these slots) it is the same polynomial as `γ_F(I)`;
* *diagrams:* by 06 Prop. 3.5 both products are `𝒟(std I → τ^{−1}std(I_F∪{z,m}))` times the `q` of the pairs inverted in
  both factors, and there are none. Positions: `α: −m → pos(a)`, `β: pos(a) → +m`, `z: −z → +z` (in `κ_z`);
  `A_p: −a_p → −b_p`, `B_p: +b_p → +a_p` (strands of `p ∈ F`, in `[σ_F]`). A doubly inverted pair consists of a strand of
  `F` and one of `{α, β, z}`. Left product (`[σ_F]` first): `{A_p,α}` — not inverted by `[σ_F]` (`α` sits at `−m`, left of every
  position `A_p` takes there), so not counted (*post-referee correction, C5: round 1 said "`α` stays left of `A_p` throughout",
  which is false when `pos(a) > −b_p` — then `α` passes `A_p` in `κ_z` — but only the first factor matters*); `{A_p,β}` —
  first factor iff `a ∉ I`, `a_p < a < b_p`, second iff `a ∉ I`, `a > b_p`; `{A_p,z}` — first iff `a_p < z < b_p`, second
  iff `b_p < z`; `{B_p,α}` — never; `{B_p,β}` — first iff `a ∈ I`, `a_p < a < b_p`, second iff `a ∉ I` or `a < a_p`; `{B_p,z}` — `z` is
  left of `W` during the first factor: never. Right product (`κ_z` first): `{α,A_p}` — first iff `a ∈ I` or `a < a_p`,
  second iff `a ∉ I`, `a_p < a < b_p`; `{α,B_p}` — first iff `a ∈ I`, `a > b_p`, second iff `a ∈ I`, `a_p < a < b_p`;
  `{β, A_p}`, `{β,B_p}` — `β` is at the far right during the second factor: never in the second; `{z,A_p}` — second never
  (`z` right of `W`); `{z,B_p}` — first iff `b_p < z`, second iff `a_p < z < b_p`. In every line the two conditions are
  incompatible. ∎

**Remark 2.7.** `κ_z(I)` is the bracket; it equals the klrw basis braid of `(a m)` used in 14 Def. 3.2, since no two
strands of one colour cross in it (`α, β` do not; `z` crosses only slots `< z`, none of its colour; the other strands do
not move), so every letter of a reduced word is a `ψ` and 06 Prop. 3.2 applies. (Checked: column (b) of §2.5.)

**Theorem 2.8 (L1) [proved].** Let `w = w′·m` satisfy (M2).
(a) If `N = 0`: `R := Ψ` (the bare move, no crossing of equal colours) is an anti-chain map `C_L → C_R`.
(b) If `N = 1` and `z` is a free linker: `Ψ − d_Lk + kd_R ∈ ζ′·Hom(C_L, C_R)` (componentwise in the klrw basis with dots at
the source), and the quotient `R` is an anti-chain map, `d_LR + Rd_R = 0`. Moreover `(1⊗G′)R = R_Φ(G′⊗1)`, where
`R_Φ := ζ′^{−1}(Ψ − d_{Φ,L}k + kd_{Φ,R})`.
(c) By Lemma 2.1 (b) applies to every one-twin stack word of a minuscule poset satisfying (M2).

*Proof.* (a) Naturality (Lemma 2.3(a)) with `b` the components of `d′`: `d_LΨ = (1⊗d′)Ψ = Ψ(d′⊗1) = −Ψd_R`.
(b) Put `T := X − d_Lκ_z + κ_zd_R` (tree world). By Lemma 2.3(d) (with `b` the components of `G′`), Lemma 2.6 and the
intertwining relations of §2 (first paragraph):
`(1⊗G′)T ≡ X(G′⊗1) − d_{Φ,L}(1⊗G′)κ_z + (1⊗G′)κ_zd_R = (X − d_{Φ,L}κ_z + κ_zd_{Φ,R})(G′⊗1) ≡ 0` modulo `ζ′` (Lemma 2.5).
`1⊗G′` is `<_c`-triangular with diagonal `ζ′_I = ∏_{p prefix pair, b_p∈I} z_p` (06 Def. 6.2, Lemma 5.0(a)), a product of
differences of dots of colours `≠ c`, not divisible by `x_m − x_a`; its off-diagonal entries preserve `ζ′A` (Lemma 2.3(b)).
By well-founded induction along `<_c` (as in 06 Prop. 5.1) and Lemma 2.3(c), `T_{IK} ≡ 0` for all `I, K`. By Lemma 2.2,
`Ψ − d_Lk + kd_R = ζ′Ψ^ψ − r_cT ∈ ζ′A`. The quotient is anti-chain by 14 Prop. 3.1, whose missing hypothesis `d′² = 0`
(R14_15 §B.1) holds by Theorem 9. The last statement: multiply `ζ′R` by `1⊗G′` and use Lemma 2.6 and the intertwining
relations; cancel `ζ′` (F1′). ∎

*Where the hypotheses are used.* (M2) for `w′`: the comparison map `G′` (06 Thm. 6.2) and Lemma 2.6 (no pair of colour `c`
in the prefix; `z` is not the outer slot of a pair). `N = 1`: Lemma 2.2 (one crossing of equal colour in `Ψ`), Lemma 2.3(b)
(`x_a` central). Freeness of `z`: `P_z = q_{za}` in Lemma 2.5 and "no pair with `b_p = z`" in Lemma 2.6. The pairing identity is
used only in Lemma 2.1 (existence of a free linker). *What happens without a free linker* (outside the minuscule range):
the argument gives `P_zX ≡ d_{Φ,L}(q_{za}κ_z) − …`, i.e. the identity for `(P_z/q_{za})·X`, which is not the hand-over;
14 §3.4 item 2 (D_5 ω_5, multiplicity 3) is such a case, and there no `k` of the shape exists.

### 2.5 Checks of §2 (`checks/18_l1.py`, own implementation from the definitions above; logs `checks/18_logs/l1_*.log`)

For every one-twin stack word of the case and **every** linker `z` (free or not), at every source of `C_L` (resp. `C_R` for
(c)): (a) Lemma 2.2 modulo `ζ′`; (b) Remark 2.7; (c) Lemma 2.4 on both halves; (d) Lemma 2.5; (e) Lemma 2.6 exactly;
(f) Theorem 2.8(b) (division exact and `R` anti-chain); negative control: `k` with its sign flipped at `∅`.

| case (all steps, both stacks) | one-twin words | (word, free linker) | (a)–(f) pass | non-free linkers: (f) fails | neg. control detected | log |
|---|---|---|---|---|---|---|
| `sl_7 ω_2` (`A_6`, 10 elements) | 20 (4–10 letters) | 28 | 28/28 | 12/12 | 40/40 | `l1_A6w2.log` |
| `D_6 ω_1` (10 elements) | 8 (7–10 letters) | 10 | 10/10 | 6/6 | 16/16 | `l1_D6w1.log` |
| `D_4 ω_3` | 4 | 6 | 6/6 | 2/2 | 8/8 | `l1_D4w3.log` |

(Also `2312` (red 2) and `124321` (red 1): all pass.) In every word a free linker exists (Lemma 2.1); where both linkers are
free (`2132`, `5643215`, `1234654`, …) both pass; a non-free linker fails at (b) (its twin is crossed: the basis braid is not
the bracket), (d), (e) and (f) — so freeness is necessary for this `k`, not only for the proof. Lemma 2.6 holds **exactly**
in all 44 free cases (e.g. `D_6` `1234654321`, where `z = 2` is the inner slot of the prefix pair `(2, 9)` — the case
`F ∌ (z, z″)` of the proof).

## 3. L2: the division homotopy  **[partly proved; existence computed]**

### 3.0 The relation (★) **[revised after R18, point R1]**

Notation of §2. For a family `h : C_R → C_L` (homological degree 0) the relation

    (★)   Φ = ζF + h d_L − d_R h      on C_R        (first-then; Φ = Φ_m the intertwiner move of m, F the block C_R → C_L of the tree differential)

is the block `C_R → C_L` of the chain-map condition `D_ΦΓ = ΓD` for `Γ = [[ζ, h],[0, 1]] : Cone(Φ) → C(w)` (06 Prop. 5.2; blocks
indexed `C_R, C_L`, source block first; `D_Φ = [[d_R, Φ],[0, d_L]]`, `D = [[d_R, F],[0, d_L]]`, `d_L = 1⊗d′`, `d_R = −d′⊗1`, `d′`
the tree differential of `w′`). *Round 1 said here that for (M2) such an `h` "exists and is explicit: PROOFS §2.3 Theorem
13(c),(d), 06 Thm. 6.2 / Rem. 5.3". That was not justified: 06 §7.2 says explicitly that the closed form of `h` (06
Conjecture H) was not derived from 06 Thm. 6.2 (R18, R1).* It is proved below: in F1 by the referee's one-line argument
(Prop. 3.0(a)), in all of (M2) by a factorisation of 06's comparison map (Prop. 3.0(b), post-referee).

**Hypothesis (E) (exchange shape; R18, R2).** Every term of `h` is a polynomial (written at the source) times a bracket
`[σ]_{I→J}` (06 §6.1) of a colour-preserving bijection `σ` that sends the strand of slot `a` to slot `m` and that of `m` to
slot `a`, permutes the strands of every other colour among themselves, and in which no two strands of one colour cross.

**Definition 3.0.** (i) `Ê(I) := ε_a(I∖m)·[(a m)]_{I→(I∖m)∪a}` for `I ∈ C_R`, `a ∉ I`; `Ê(I) := 0` if `a ∈ I`.
(ii) *Hanging trees.* Let `𝔓′` be the set of prefix pairs and, for `I ∈ C_R` with `a ∉ I`, `𝔓′(I) = {p ∈ 𝔓′ : a_p ∉ I ∋ b_p}`.
Write `m̂ := (a, m)` (the *root*). Two pairs are *linked* if they are interlaced (`a_p < a_q < b_p < b_q`, written `p < q`, or
the same with `p, q` exchanged) and their colours are adjacent; `p ∈ 𝔓′` is linked to the root iff `a_p < a < b_p` and
`c_p ∼ c`. A set `T ⊆ 𝔓′(I)` is a *hanging tree* if the graph on `{m̂} ⊔ T` with an edge for every linked couple is a
tree. For `p ∈ T` let `π(p)` be its parent (the neighbour of `p` on the path to `m̂`) and `x_p` its *connector*: `x_p = a` if
`π(p) = m̂`; `x_p = b_q` if `π(p) = q < p`; `x_p = a_q` if `π(p) = q > p` (in each case the slot of the parent lying in
`(a_p, b_p)`); `ε_p := −1` if `x_p ∈ I`, `+1` otherwise (so `ε_p = −1` exactly in the case `q < p`). Put, for `I ∈ C_R`,
`a ∉ I`,

    h_H(I) := Σ_{T hanging tree} ε(I; T) · (−r_c) · ∏_{p∈T} r_p t_{c_p, c(x_p)} ε_p · [σ_T (a m)]_{I → I_{T∪m̂}},

`σ_T = ∏_{p∈T}(a_p b_p)`, `I_{T∪m̂}` = `I` with `m` replaced by `a` and every `b_p` (`p ∈ T`) by `a_p`, `ε(I;T)` the sign of
the permutation sorting `I` with these replacements made in place; `h_H(I) := 0` if `a ∈ I`. This is 06 Conjecture H for
chains of length `s = 1` (the only ones in (M2)); conditions 1–2 of 06 §7.2 reduce to "hanging tree", because in (M2) no
prefix pair has colour `c` and no two prefix pairs have the same colour. (The basis braid `β` of 06 §7.2 equals the bracket:
no two strands of one colour cross, 06 Prop. 3.2.) [computed: my `h_H` = 06's implementation `06_lib.step_formula_row` at
every source of the 43 words of `F18_factor.py`.]

**Proposition 3.0 ((★) for (M2) one-twin words).** Let `w = w′·m` satisfy (M2) with `N = 1` (twin `a`); let `G` be 06
Def. 6.2 for `w`, `G′` 06 Def. 6.2 for `w′`, and `E := diag(G′⊗1, 1⊗G′)` (`G′⊗1` on `C_R`, `1⊗G′` on `C_L`).
(a) **[proved; the argument of R18 §C, R1, written out]** If `w′` is multiplicity-free, then `G = [[ζ, −r_cÊ],[0, 1]]`, and
    (★) holds with `h = −r_cÊ`.
(b) **[proved post-referee (after R18); refereed in R19: correct]** In general `G = E·Γ_H` (first `E`, then `Γ_H`), `Γ_H := [[ζ, h_H],[0, 1]]`, and
    (★) holds with `h = h_H`.
(c) `h_H` satisfies (E); if `w′` is multiplicity-free, `h_H = −r_cÊ`.

*Proof of (a).* `𝔓 = {m̂}`. For `I ∈ C_L` (`m ∉ I`), `𝔓(I) = ∅` and `ζ_I = 1`: `G(I) = e_I`. For `I ∈ C_R` with `a ∈ I`:
`𝔓(I) = ∅`, `G(I) = z_{m̂}e_I = (x_a − x_m)e_I = ζe_I`. For `I ∈ C_R` with `a ∉ I`: `F = ∅` gives `ζe_I`; `F = {m̂}` gives
`ε(I,{m̂})·(−r_c)·[(a m)]_{I→(I∖m)∪a}` with `ε(I,{m̂}) = ⟨ξ_{(I∖m)∪a}, θ_{m̂}ξ_I⟩` = the sign of moving `ξ_a`, put in the last place,
past the factors `ξ_i`, `a < i < m`, i.e. `ε_a(I∖m)`: this is `−r_cÊ(I)`. So `G = [[ζ, −r_cÊ],[0,1]]`. Since `w′` is
multiplicity-free, no move of a slot `j < m` crosses two strands of one colour (the only colour occurring twice is `c`, and the
strand of `m` is a spectator of the moves of `j < m`), so the intertwiner differential of `w` is `[[d_R, Φ],[0, d_L]]` (06 Def. 4.1;
the sign of the mover `j` contains `m > j` exactly on `C_R`, as for `d_R = −d′⊗1`). 06 Thm. 6.2 (`d_ΦG = Gd`, refereed R06) in
the block `C_R → C_L` reads `Φ + d_R(−r_cÊ) = ζF + (−r_cÊ)d_L`, which is (★). ∎

*Proof of (b).* *Step 0 (blocks of `G`).* For `I ∈ C_L`, `𝔓(I) = 𝔓′(I)` (`m̂` needs `m ∈ I`), and the data of Def. 6.2 for `w`
are those for `w′` with the spectator strand of `m` at the far left: `G(I) = (1⊗G′)(I)`. For `I ∈ C_R` the sets `F ⊆ 𝔓(I)`
not containing `m̂` give `ζ·(G′⊗1)(I)`: `γ_F(I)` acquires the factor `z_{m̂} = ζ` (`b_{m̂} = m ∈ I`, `m̂ ∉ F`), no link of `F` involves
`m̂`, `ε(I,F)` is unchanged (`m` is the largest slot; `θ_F` does not touch `ξ_m`), and the bracket has the spectator strand of
`m` at the far right. The sets `F = F̂ ⊔ {m̂}`, `F̂ ⊆ 𝔓′(I)` (only if `a ∉ I`) form the block `G_{RL} : C_R → C_L`. On the other
side, `E·Γ_H` has the blocks `(G′⊗1)ζ = ζ(G′⊗1)` (the brackets `[σ_F]`, `F ⊆ 𝔓′`, fix the strands of `a` and `m`, so `ζ` at their
target is `ζ` at the source, 06 Prop. 3.3), `1⊗G′` and `(G′⊗1)·h_H`. It remains to show `G_{RL}(I) = ((G′⊗1)·h_H)(I)` for
`I ∈ C_R`, `a ∉ I` (for `a ∈ I` both sides vanish: `m̂ ∉ 𝔓(I)`, and `a ∈ I_{F′}` for every `F′`).

*Step 1 (expansion).* `((G′⊗1)h_H)(I) = Σ_{F′ ⊆ 𝔓′(I)} Σ_T ε(I,F′)γ′_{F′}(I)·ε(I_{F′};T)(−r_c)∏_{p∈T}r_pt_{c_p,c(x_p)}ε_p ·
[σ_{F′}]_{I→I_{F′}}[σ_T(a m)]_{I_{F′}→K}`, `T` running over the hanging trees in `𝔓′(I_{F′}) = 𝔓′(I) ∖ F′`. The data of `T`
(tree condition, parents, connectors) do not depend on the vertex, and `ε_p` is the same at `I` and `I_{F′}`: `x_p = a` and
`x_p = a_q` (`q ∈ T`) lie in neither, `x_p = b_q` (`q ∈ T`) lies in both. The total bijection is `σ_{F̂}(a m)`, `F̂ := F′ ⊔ T`
(disjoint supports), the target `K = I_{F̂∪m̂}`.

*Step 2 (the product of brackets).* By 06 (6.1), `[σ_{F′}]·[σ_T(a m)] = W·[σ_{F̂}(a m)]`, `W` = the product of `q_{ℓℓ′}` over the
pairs of labels (slots of `I`) inverted in both factors. Positions (06 §6.1): in the first factor, for `p ∈ F′`, `A_p` (label
`a_p`) runs `−a_p → −b_p` and `B_p` (label `b_p`) runs `+b_p → +a_p`; in the second, for `q ∈ T`, `A_q: −a_q → −b_q`,
`B_q: +b_q → +a_q`, and `β` (label `a`): `−a → −m`, `α` (label `m`): `+m → +a`; nothing else moves, and nothing crosses `W` (at `0`).
A pair inverted in both factors has a strand moved by each, i.e. it is `{X_p, Y}` with `p ∈ F′`, `X_p ∈ {A_p, B_p}`,
`Y ∈ {A_q, B_q : q ∈ T} ∪ {α, β}`, both on the same side of `W`. *Negative side:* `{A_p, A_q}` is inverted in the first factor iff
`a_p < a_q < b_p`, in the second iff `a_q < b_p < b_q`: both iff `p < q`. `{A_p, β}`: the same with `q = m̂`: iff `a_p < a < b_p`.
*Positive side:* `{B_p, B_q}`: first iff `a_p < b_q < b_p`, second iff `a_q < a_p < b_q`: both iff `q < p`. `{B_p, α}`: inverted in
the first factor iff `a_p < m < b_p`: never (`b_p < m`). *(First version: "would need `a < a_p < m < b_p`"; R19 C8.)*
Different pairs have different colours (M2), so `q_{ℓℓ′} ≠ 1` only for adjacent colours. Hence
`W = ∏ q_{a_p a_q} (p ∈ F′, q ∈ T, p < q linked) · ∏ q_{a_p a} (p ∈ F′ linked to m̂) · ∏ q_{b_p b_q} (p ∈ F′, q ∈ T, q < p linked)`.

*Step 3 (the link forest).* Let `Λ` be the graph on `𝔓′(I) ⊔ {m̂}` with an edge for every linked couple. Its vertices have pairwise
different colours (M2) and edges join adjacent colours, so `Λ` maps injectively into the Dynkin diagram: `Λ` is a forest. Fix
`F̂ ⊆ 𝔓′(I)`; let `Λ₀` be the component of `m̂` in `Λ|_{F̂∪{m̂}}`, rooted at `m̂`, `π` its parent map, and `R := F̂ ∖ Λ₀`. A
subset `T ⊆ F̂` is a hanging tree iff `T ⊆ Λ₀` and `T` is closed under `π` (*rooted subtree*; acyclicity is automatic). For
`p ∈ Λ₀∖{m̂}` let `e_p` be the edge `{p, π(p)}`. The links of `F̂ ⊔ {m̂}` are the `e_p` and the links inside `R` (a vertex of `R`
linked to `Λ₀` would lie in `Λ₀`).

*Step 4 (coefficients).* Signs: `ε(I,F′)ε(I_{F′};T) = ⟨ξ_K, θ_{m̂}θ_Tθ_{F′}ξ_I⟩ = ε(I, F̂∪m̂)` (each `θ` maps a monomial to a
monomial; 06 Lemma 6.1 (Λ1)). Coefficients (all dots at the source `I`): `γ′_{F′}(I) = ∏_{F′}(−r_p) · Z · ∏_{p∈T}z_p · ∏_{links in F′}Q`
with `Z := ∏_{p∈𝔓′∖F̂, b_p∈I} z_p` (for `p ∈ T ⊆ 𝔓′(I)`, `b_p ∈ I`); and 06 Def. 6.2 gives the coefficient of `[σ_{F̂}(a m)]` in
`G_{RL}(I)` as `ε(I,F̂∪m̂)(−r_c)∏_{F̂}(−r_p)·Z·∏_{links of F̂∪m̂}Q^{def}`, `Q^{def}` of a linked couple `p < q` being
`Q_{c_pc_q}(x_{b_p}, x_{a_q})` (for `p < m̂`: `Q_{c_pc}(x_{b_p}, x_a)`). Using `∏_T r_p = (−1)^{|T|}∏_T(−r_p)` and cancelling the
common factor `ε(I,F̂∪m̂)(−r_c)∏_{F̂}(−r_p)Z∏_{links in R}Q`, the claim `G_{RL} = (G′⊗1)h_H` becomes, for every `F̂`,

    ∏_{p ∈ Λ₀∖m̂} Q_p  =  Σ_{T rooted subtree} ∏_{p∈T} V_p · ∏_{p∉T, π(p)∈T∪m̂} W_p · ∏_{p∉T, π(p)∉T∪m̂} Q_p,          (3.0.1)

with `Q_p := Q^{def}(e_p)`, `V_p := −t_{c_p,c(x_p)}ε_p z_p`, and `W_p` the factor of Step 2 for the edge `e_p` (by Step 2 the pairs
counted in `W` are exactly the edges `e_p` with `p ∈ F′ = F̂∖T` and `π(p) ∈ T ∪ {m̂}`: such an edge joins `F′` to `T ∪ m̂`, and since
`T ∪ {m̂}` is closed under `π`, its `F′`-end is the child; the edges inside `F′` carry `Q^{def}` from `γ′_{F′}`).

*Edge identity:* `W_p + V_p = Q_p` for every `p`. (i) `π(p) = m̂`: `W_p = q_{a_pa} = t_{c_pc}x_{a_p} + t_{cc_p}x_a`, `x_p = a ∉ I`,
`V_p = −t_{c_pc}(x_{a_p} − x_{b_p})`; sum `t_{c_pc}x_{b_p} + t_{cc_p}x_a = Q_p`. (ii) `π(p) = q`, `p < q`: `W_p = q_{a_pa_q}`, `x_p = a_q ∉ I`,
`V_p = −t_{c_pc_q}z_p`; sum `t_{c_pc_q}x_{b_p} + t_{c_qc_p}x_{a_q} = Q_{c_pc_q}(x_{b_p}, x_{a_q}) = Q_p`. (iii) `π(p) = q`, `q < p`:
`W_p = q_{b_pb_q} = t_{c_pc_q}x_{b_p} + t_{c_qc_p}x_{b_q}`, `x_p = b_q ∈ I`, `V_p = +t_{c_pc_q}(x_{a_p} − x_{b_p})`; sum
`t_{c_qc_p}x_{b_q} + t_{c_pc_q}x_{a_p} = Q_{c_qc_p}(x_{b_q}, x_{a_p}) = Q_p`.
*Summation:* for a vertex `v` of `Λ₀` let `S(v)` be the right-hand side of (3.0.1) for the subtree below `v` (with `v` in the role of
the root). Splitting according to whether each child `u` of `v` lies in `T` (then `T` continues below `u`) or not (then no
descendant of `u` lies in `T`), `S(v) = ∏_{u child of v} (V_u S(u) + W_u ∏_{p below u} Q_p)`; by induction from the leaves
`S(u) = ∏_{p below u}Q_p`, so each factor is `(V_u + W_u)∏_{p below u}Q_p = Q_u∏_{p below u}Q_p`, and `S(m̂) = ∏_{p∈Λ₀∖m̂}Q_p`. This
is (3.0.1); hence `G = E·Γ_H`.

*Step 5 ((★)).* `E` is a chain map `C_Φ(w) → Cone(Φ)`: its diagonal blocks intertwine `d_{Φ,L} = 1⊗d′_Φ`, `d_{Φ,R} = −d′_Φ⊗1` with
`d_L`, `d_R` by 06 Thm. 6.2 for `w′`, and its block condition `C_R → C_L` is `Φ(1⊗G′) = (G′⊗1)Φ`, the naturality of `Φ` (06 Prop.
4.2) applied to the components of `G′` (this is 06 Rem. 5.3's extension of a one-step map). With 06 Thm. 6.2 for `w`:
`E·(D_ΦΓ_H − Γ_HD) = d_Φ E Γ_H − E Γ_H D = d_ΦG − GD = 0`. `E` is `<_c`-triangular with diagonal `∏_{p∈𝔓′, b_p∈I}z_p ≠ 0` (06 Def.
6.2, Lemma 5.0; the spectator `m` lies in `I` and `I_F` alike), so by well-founded induction along `<_c` and (F1′) (as in 06
Prop. 5.1) `D_ΦΓ_H = Γ_HD`; its block `C_R → C_L` is `Φ + d_Rh_H = ζF + h_Hd_L`, i.e. (★). ∎

*Proof of (c).* Each term of `h_H` is a scalar times `[σ_T(a m)]`; `σ_T(a m)` exchanges `a, m` and the two slots of each `p ∈ T`
(one colour each), and no two strands of one colour cross in it (`α, β` keep their order, as do `A_p, B_p`; Step 2). If `w′` is
multiplicity-free, `𝔓′ = ∅`, only `T = ∅` occurs, and `ε(I;∅) = ε_a(I∖m)` (proof of (a)). ∎

*Checks* (`checks/F18_factor.py`, log `checks/F18_logs/factor_small.log`; own implementation of 06 Def. 6.2, of `h_H` and of
`E·Γ_H`; only `06_lib`'s brackets and tree differential): on **43** one-twin (M2) words — `675645`, `6756453423` (A_7 r6,
10 strands), `23451234` (A_7 r2, two linked pairs), `132132` (A_4 r2, two children of the root), `432432` (grandchild,
orientation `q < p`), `324342` (grandchild, `p < q`), `54325432` (A_5 r2, a chain of depth 3), `532532` (an unlinked interlaced
pair), `412341`, `421324`, `12132`, and 32 random (M2) words of `A_4`, `D_4`, `D_5` (≤ 7 strands, among them `4312412`, D_4 r3,
two children): `d_ΦG = Gd` (sanity), `h_H` = 06's implementation, `G = E·Γ_H` and (★) for `h_H` hold at every source,
**0 failures**. Controls (on the 18 words with a pair linked to the root): `h = −r_cÊ` alone fails the factorisation at 1–64
and (★) at 3–192 sources; flipping the sign of every forest term fails (★) at the same numbers.

**Corollary 3.0′ [post-referee (after R18); refereed in R19: correct].** 06 Conjecture H holds for every word in which every colour occurs at most
twice: at every slot the one-step map `Γ` of 06 §7.2 satisfies (★), and `G = Γ^{(1)}⋯Γ^{(m)}` is 06 Def. 6.2. *Proof.* At a slot
with `N = 0` the conjectured `h` is `0` and (★) reads `Φ = F` (no tree of the slot contains a pair with it, and its move crosses no
strand of its colour); at a slot with `N = 1` it is Prop. 3.0(b) for the prefix ending there; the product formula follows by
induction from `G(w) = E·Γ_H` (`E` built from `G(w′)`). ∎ *Context:* Conjecture H is **false** in general (11 §2: `122122`, `A_2`,
and 8 of the 91 cycle-free `A_2` classes of length ≤ 7 with a colour at least four times; PROOFS §4); every known counterexample
has a colour at least four times, and 11 Cor. 5.5 identifies H with the transport formula (Conjecture T) for multiplicities ≤ 3
modulo 07's identity (D). Corollary 3.0′ settles multiplicity ≤ 2 unconditionally; it adds nothing to `d² = 0` there (06 Cor. 6.3
already gives it), but it gives the one-step maps in closed form, which is what §§3–4 use.

**Convention for §§3–4.** From here on `h := h_H` (`= −r_cÊ` in F1). It satisfies (★) (Prop. 3.0: in F1 by (a), in general by
(b), which is post-referee) and (E) (Prop. 3.0(c)). Statements marked "given (★)" were refereed in that form (R18); for this
`h` their hypothesis is supplied by Prop. 3.0.

### 3.1 The exact identity and the reformulation

`Q′ := ⌊P/ζ′⌋_{x_m}`, `ρ′ := P − ζ′Q′ = P|_{x_m=x_a}`,
`ρ := P − ζζ′Q` (central on `C_L`: symmetric in the dots of every colour `≠ c`, and of colour `c` only `x_a`, `x_m` occur,
both central for `1⊗A′`).

**Proposition 3.1 (exact identity) [proved given (★); corrected in round 3; R18: correct given (★)].** Let `h` satisfy (★)
(for `h = h_H`: Prop. 3.0 — in F1 part (a), in general part (b), post-referee). On `C_L` (all `ζ, ζ′` at the source unless said):
(a) `R·(ζF) = RΦ − [d_L, Rh]`, where `ζ` stands **between** `R` and `F` (at the vertex of `C_R`);
(b) `ζ′RΦ = P − [d_L, kΦ]`;
(c) `R·ζ = ζ·R − 2(d_Lk − kd_R)` (on the left of `=`, `ζ` at the target of `R`);
hence `ζζ′RF = P − [d_L, W♯]` with **`W♯ := ζ′Rh + kΦ − 2ζ′kF`**.

*Proof.* (a) Multiply (★) `ζF = Φ − hd_L + d_Rh` by `R` on the left and use `Rd_R = −d_LR` (Theorem 2.8). (b) Multiply
`ζ′R = Ψ − d_Lk + kd_R` by `Φ` on the right: `ΨΦ = P` (06 Prop. 3.5), `d_RΦ = −Φd_L` (06 Prop. 4.2). (c) `Ψζ = ζΨ` (labelled dots
slide through `𝒟`, 06 Prop. 3.3); every term of `k` exchanges the strands of `a` and `m` without crossing them, so `kζ = −ζk`;
`ζ` commutes with `d_L, d_R` (Lemma 2.3(b)). Hence `ζ′(Rζ − ζR) = −d_L(kζ − ζk) + (kζ − ζk)d_R = 2ζ(d_Lk − kd_R)`, and
`ζ = −ζ′`. Combining: `ζRF = RζF + 2(d_Lk − kd_R)F = RΦ − [d_L, Rh] + 2[d_L, kF]` (`kd_RF = −kFd_L`), then multiply by `ζ′`. ∎
`W♯ = Ψh + ζkF + (khd_L − d_Lkh)`, and `[d_L, khd_L − d_Lkh] = 0`: this is 14 §4.1's identity `ζζ′RF = P − [d_L, Ψh + ζkF]`
(checked there at `124321` and in R14_15). *Erratum:* the first version of this proposition (round 1) wrote `ζRF` in (a), i.e.
put `ζ` on the left of `R`; `R` does not commute with `ζ` (its bare move has a `ψ`-crossing of the two strands of colour `c`,
its hand-over terms exchange them), and the identity `ζζ′RF = P − [d_L, ζ′Rh + kΦ]` stated then is **false** (fails at every
source of `2132`, `2312`, `124321`; `checks/18_flat.py` and the scratch check in round 3); the corrected identity holds at every
source (`checks/18_flat.py WORD corr`, log `prop31_corrected.log`: `2132`, `324123`, `213243`, `564534`, `1234654` — 0 failures;
the round-1 form fails at every source of each). Nothing in §2 depended on it; Cor. 3.2 and (3.2) below are corrected accordingly.

**Corollary 3.2 (reformulation of (Div)) [proved given (★); corrected; R18: correct given (★)].** Let `h` satisfy (★). There
is an `H_div` with `RF + [d_L, H_div] = Q` iff `ρ` has a
null-homotopy `E` on `C_L` (`[d_L, E] = ρ`) with `E ≡ W♯` modulo `ζζ′`; then `H_div = (W♯ − E)/(ζζ′)`.
*Proof.* As before with `W♯`: "if": `ζζ′(RF − Q) = ρ − [d_L, W♯] = −ζζ′[d_L, H_div]`, cancel `ζζ′` (F1′); "only if":
`E := W♯ − ζζ′H_div`. ∎

So (Div) is a statement about one central element `ρ` of the form `ρ = r_c²·[P_aP_zq_{az′} + (x_m − x_a)·∂_{x_m}P/r_c²|_{x_m=x_a}]`
(by Lemma 2.1(a) the strands with a non-trivial bigon with `m` are `a` (`q = r_c²`), the strands inner to `a` and `W` (product
`P_a`, the inner bigon of `a`), and the two linkers `z, z′`), which lies in the ideal `(P_a, P_z)`. In the intertwiner world
`P_a`, `P_z` are null-homotopic by the Koszul homotopies `Y_a`, `Y_z` (Lemma 2.4) and labelled polynomials commute with
`d_{Φ,L}`, so there `ρ = [d_{Φ,L}, A_aY_a + A_zY_z]` with explicit polynomial `A_a, A_z`. The content of (Div) is the
congruence modulo `ζζ′`. It splits into two first-order divisions (`ζ = −ζ′`):

    RΦ = Q′ − [d_L, H′_1]           with H′_1 = (kΦ − E′)/ζ′,  [d_L, E′] = ρ′,  E′ ≡ kΦ  (mod ζ′),          (3.1)
    RF = Q − [d_L, H_div]           with H_div = (M − E″)/ζ,  M := H′_1 + Rh − 2kF,  [d_L, E″] = ρ″ := Q′|_{x_m=x_a},  E″ ≡ M (mod ζ).   (3.2)

(Indeed `Q′ = ζQ + ρ″`, and Prop. 3.1 (a), (c) give `ζRF = Q′ − [d_L, M]` once (3.1) holds; checked exactly in the
intertwiner world on `2132`, `checks/18_l2explore.py … M2`.)

**Proposition 3.3 (the first division in the intertwiner world) [proved].** Let `w` satisfy (M2), `N = 1`, a free linker
`z`, the other linker `z′`, and the pairing identity at `a` and `m`. In the intertwiner prefix world (`d_{Φ,L}, d_{Φ,R}`,
`R_Φ` of Theorem 2.8(b)) put `E′ := r_c²P_aq_{az′}·(1⊗Y_z)`. Then `[d_{Φ,L}, E′] = ρ′` and `E′ ≡ kΦ` modulo `ζ′`; hence
`R_ΦΦ = Q′ − [d_{Φ,L}, (kΦ − E′)/ζ′]` with a polynomial homotopy. If `w′` is multiplicity-free, the two worlds coincide
(`d′ = d′_Φ`, `G′ = 1`) and (3.1) holds in the tree world with this `E′`.

*Proof.* `ρ′ = r_c²P_aP_zq_{az′}` (list of bigons above, `x_m := x_a`), and `[d_{Φ,L}, fY_z] = fP_z` for a labelled
polynomial `f` (Lemma 2.4, 06 Prop. 3.3). For the congruence: `kΦ = −r_cκ_zΦ`, and by 06 Prop. 3.5 `κ_z(I)Φ(I∪{z,m})` is
`ε_z(I)·Π·[τ]_{I→I∪z}` with `τ` = (`α` ends in slot `a`, `β` in slot `m`, `z` raised) and `Π` the product of `q_{βy}` over the
unaffected strands `y` strictly between `pos(a)` and `+m` in `std(I∪{z,m})` (`β` passes them in `κ_z` and back in `Φ`; the pairs
`{β,α}`, `{β,z}` are inverted only once). A reduced word of `[τ]` is `Ψ_z(I)` followed by the exchange of `α` and `β`, in which
`β` passes the set `S` of strands strictly between `α` and `β`, then crosses `α` (a `φ`, `α` on the left), then `α` passes `S`.
Resolving `φ = (x_α − x_β)ψ − r_c` as in Lemma 2.2 gives `[τ] ≡ −r_c·∏_{y∈S}q_{βy}·Ψ_z(I)` modulo `ζ′`. Counting (`a ∉ I`: `Π`
collects all strands inner to `a`, `W`, and `z′` if `z′ ∈ I`; `S` contributes `z′` if `z′ ∉ I`; `a ∈ I`: `Π` gives `z′` if `z′ ∈ I`,
`S` the strands inner to `a`, `W`, and `z′` if `z′ ∉ I`) yields `Π·∏_S = P_aq_{az′}` (labels at the source, `x_β = x_a`). So
`kΦ ≡ r_c²P_aq_{az′}Y_z = E′`. Division by `ζ′` is then exact and the displayed identity follows from Prop. 3.1 in the
intertwiner world (whose proof uses only (★)-free ingredients: `ΨΦ = P`, naturality, `R_Φ` anti-chain). ∎

**Proposition 3.4 (the leftward division in the intertwiner world) [proved].** With `h_Φ(I) := −r_c ε_a(I∖m)[(a m)]_{I→(I∖m)∪a}`
for `I ∈ C_R`, `a ∉ I` (`0` if `a ∈ I`), `Φ − h_Φd_{Φ,L} + d_{Φ,R}h_Φ ∈ ζ·A`; the quotient `F_Φ` is a chain map.
*Proof.* The mirror image of §2 with the twin `a` in place of the free linker: `Φ ≡ −r_cX′` modulo `ζ` (`X′` the leftward
hand-over, as Lemma 2.2); `X′` is natural modulo `ζ` (as Lemma 2.3(d)); `X′·(1⊗Y_a) = P_a(x_α)·ε_a[(a m)]` (the strand `α′` from
slot `m` passes, in `X′`, the strands inner to `a` and `W`, which `Y_a` makes it pass again), `P_a(x_α) ≡ P_a(x_a)`; the Koszul
identity `[d_{Φ,L}, Y_a] = P_a` (Lemma 2.4, no freeness needed) at the target of `X′` and cancellation of `P_a ≢ 0` (mod `ζ`)
give `X′ ≡ Ê d_{Φ,L} − d_{Φ,R}Ê` with `Ê = ε_a[(a m)]`. ∎ (Computed exact at `2312`, `124321`, `342312`, `checks/18_l2explore.py`;
the opposite sign fails at every source.)

*Checks of Props. 3.3, 3.4* (`checks/18_l2explore.py WORD explore`, log `checks/18_logs/l2_phi_props.log`; own code): on the
new words `324123`, `32142` (D_4 ω_3, red 3), `213243` (sl_7 ω_2 left, red 2), `564534`, `56435` (sl_7 ω_2 right, red 5),
`1234654` (D_6 ω_1, red 1) — three of them with a prefix twin pair — `R_Φ` and `F_Φ` are exact divisions at every source, the
opposite sign of `h_Φ` fails at every source (16–64), and `E′ ≡ kΦ` modulo `ζ′` at every source of `C_L`.

**Where the proof of (Div) stops.** (i) *Second division (3.2).* `M` modulo `ζ` is **not** a Koszul combination: at `2132`
(red 2) it has, besides identity-bijection terms `r_c²t_{23}P_aY_z`, `r_c²t_{21}q_{az′}Y_a`, … (which match three of the four
terms of `ρ″ = r_c²[lc_aP_zq_{az′} + t_{c,c(z)}P_aq_{az′} + t_{c,c(z′)}P_aP_z]`), exchange terms `(a m)` with `z` or `a` raised
(log of `18_l2explore.py … M`; rechecked with the corrected `M = H′_1 + Rh − 2kF`, `18_l2explore.py … M2`: still 8 exchange
terms at `2132`). A closed `E″` was not found; 16's Rule D (D1–D4 + completion) is such a solution in the computed
cases, but no derivation of it from (3.2) is given here. (ii) *Transfer.* For a prefix with twin pairs, (3.1) and (3.2) in the
tree world need the conjugates `(1⊗G′)^{−1}T(1⊗G′)` of the intertwiner-world homotopies to be polynomial. For a single prefix
pair, or several pairwise **unlinked** ones, the conjugate of a labelled dot is explicit: `X_b = x_b + ε r_p[σ_p]`,
`X_y = x_y − ε r_p[σ_p]` (`p = (y,b)`, on the vertices `y ∉ I ∋ b`; hand computation for one pair, checked exactly on `124321`,
`342312`, `12354321`); this is 16's dot completion (A1). For **linked** prefix pairs it fails (`43251432`: 8 sources per
pair; `5645342312`: 32–56) — the missing terms are 16's attached swaps (A2) (`checks/18_t1.py`). So the tree-world statement
reduces to the intertwiner-world one by an explicit conjugation only for unlinked prefix pairs.

**Computation 3.5 (existence of `H_div`, complete ansatz; independent of Rule D).** `checks/18_l2check.py`: the equation
`d_LH + Hd_L = Q − RF` on `C_L` (and `d_RH + Hd_R = Q − FR` on `C_R`) with `H` ranging over **all** homogeneous elements of the
degree (every klrw braid × every monomial), `R` the edge of Theorem 2.8, solved exactly over `ℚ`; negative control `RF ≃ 2Q`
(which would mean `Q ≃ 0`). Log `checks/18_logs/l2_exist.log`.

### 3.6 Round 3: (Div*) — one null-homotopy of `Q̃`

**Proposition 3.6 (the edge and both one-sided homotopies are one null-homotopy) [proved given (★) and (E); R18: correct
with the two hypotheses added; (a), (b) revised post-referee for R3; R19: correct as revised].** Let `u = u′·n` satisfy (M2), let `n` have one twin `a`
and a free linker, let `h` satisfy (★) at `n` and (E) (e.g. `h = h_H`, Prop. 3.0), `Γ = [[ζ, h],[0,1]] : Cone(Φ_n) → C(u)`, `R`
the edge of Theorem 2.8, `Q = Q_n`, `δQ := ζ^{−1}(Q − Q^τ)` (`τ`: `x_a ↔ x_n`; a polynomial, Lemma 4.2), `e` the `x_n`-coefficient
of `Q`.
(a) `Q̃ := Γ^{−1}QΓ = Q·id + (δQ)·h` (the `h`-term in the block `C_R → C_L`, `δQ` at the source) is a polynomial chain
endomorphism of the tree cube `C(u)` (Lemma 4.2). If the pairing identity holds at `n`, `δQ = e` and `Q̃ = Q + e·h`
(Lemma 4.2(c)); without it `Q + e·h` need not be a chain map (`21342`, Lemma 4.2(c)).
(b) For families `H^Y : C_L → C_L`, `H^X : C_R → C_R`, `c : C_R → C_L` of homological degree `+1`, the homotopy
`𝔨 := [[H^X, c],[R, H^Y]]` satisfies `[D, 𝔨] = Q̃` iff
 `RF + [d_L, H^Y] = Q` on `C_L`, `FR + [d_R, H^X] = Q` on `C_R`, and `FH^Y + H^XF + d_Rc + cd_L = (δQ)·h` (`= e·h` under the
 pairing identity at `n`).
(c) Such a `𝔨` provides at once the Y-datum `(R, H^Y)` and the X-datum `(R, H^X)` of 14 Def. 1.0 / Prop. 5.2 for the
normalised bigon `Q` (the passage from `Q` to `e·x_n` is the dot lemma for `c_0`, §4), and it is the `𝔨_n` of Theorem 4.4.
(d) Over `A[Δ^{−1}]` (06 §9: `Δ` central and a non-zero-divisor, `ζ` invertible there; C4), `𝔮 := Γ𝔨Γ^{−1}` is a null-homotopy
of the labelled polynomial `Q` on `Cone(Φ_n)`, and conversely a null-homotopy `𝔮` of `Q` on `Cone(Φ_n)` gives
`[D, Γ^{−1}𝔮Γ] = Q̃`; so **(Div*) ⟺ `Q` is null-homotopic on `Cone(Φ_n)` by a homotopy `𝔮` (coefficients in `A[Δ^{−1}]`) with
`Γ^{−1}𝔮Γ` polynomial and with `C_L → C_R` block `𝔮_{LR}ζ = R`.**
*Proof.* (a) Lemma 4.2(a), (b) with `f = Q`; the last sentence is Lemma 4.2(c). (b) Block multiplication with
`D = [[d_R, F],[0, d_L]]`; the block `C_L → C_R` of `[D, 𝔨]` is `d_LR + Rd_R = 0`. (c) Restriction to the diagonal blocks.
(d) `D_ΦΓ = ΓD` (06 Prop. 5.2), so `[D, Γ^{−1}𝔮Γ] = Γ^{−1}[D_Φ, 𝔮]Γ`; the block `C_L → C_R` of `Γ^{−1}𝔮Γ` is `𝔮_{LR}ζ` (block
computation). ∎
*Status of (Div*):* not proved here; **computed** for 16's data `(R, Rule D, Rule X′, c = 0)` on **every** stack word of
the family F1 below occurring in `sl_4 ω_2 … sl_7 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1` (26 words: (Div)_Y and (Div)_X at every
source, `checks/18_logs/div_F1.log`; `Z = eh`, `zeh_F1.log`) and on the 13 words of §4.3; R18 found it solvable in the complete
ansatz on five further F1 words (D_4 ω_4, sl_8 ω_2 ×2, D_5 ω_5, E_6 ω_1). *After this file:* `19_div_star_F1.md` Theorem 19.1
proves (Div*) for every F1 word satisfying its local hypothesis (H) (which every F1 stack word of a minuscule poset satisfies,
19 Lemma 1.1), with 16's Rule D, Rule X and `c = 0` [proved in 19; refereed in R19: correct]. Beyond F1 (twin slots whose prefix has a
twin pair) (Div*) remains open.

**The suggested routes, examined.**
1. *Through `Cone(Φ_n)` (route (a) of the coordinator).* `P = [D_Φ, 𝔭]` with `𝔭 = Ψ` in the block `C_L → C_R`, and
   `𝔭′ := 𝔭 − [D_Φ, k]` (`k` in the block `C_L → C_R`, homological degree 2) has the blocks `ζ′R` (`C_L → C_R`), `kΦ` (`C_L`),
   `−Φk` (`C_R`) and still `[D_Φ, 𝔭′] = P`. With a null-homotopy `𝔢` of `ρ = P − ζζ′Q` on `Cone(Φ_n)`, `𝔮 := (𝔭′ − 𝔢)/ζζ′` is a
   null-homotopy of `Q` ( `ζζ′` is central on `Cone(Φ_n)`). Two obstructions [proved / computed]:
   (i) the block `C_L → C_R` of `Γ^{−1}𝔮Γ` is `ζ^{−1}Rζ = R + 2ζ′^{−1}(d_Lk − kd_R)` (Prop. 3.1(c)), which is **not polynomial**:
   `d_Lk − kd_R ≡ −r_cX ≢ 0` modulo `ζ′` (Lemma 2.2, Theorem 2.8) [proved]; a further correction by `[D_Φ, ·]` is needed;
   (ii) if `𝔢 = diag(−E⊗1, 1⊗E)` is *prefix-natural* — `E` a family of elements of the prefix algebra with coefficients polynomial
   in `x_n`, which is what the prefix dot lemma provides (`ρ = ρ_0 + ρ_1x_n` with `ρ_0, ρ_1` central on `C(u′)`, in the ideal of
   null-homotopic linear forms) — then `E` has no term whose bijection exchanges `a` and `n`, so Cor. 3.2 would need the
   `(a n)`-part of `W♯` to be divisible by `ζζ′`; it is not: **8 of 8** such coefficients at `2132` and at `2312`
   (`checks/18_r3explore.py`) [computed]. So the null-homotopy of `ρ` hidden in (Div) has exchange terms (16's Rule D: its
   `(a n)`-part is `ζ′·V|_{x_n=x_a}` where `W♯_{(a n)} = ζ′V`, observed at `2132`), and route (a) in the proposed form fails.
   The first-order Taylor truncation `E := J(W♯)` (`J(T) = T|_{x_n=x_a} + (x_n−x_a)∂_{x_n}T|_{x_n=x_a}`, which makes `H_div`
   automatically polynomial) is not a null-homotopy of `ρ`: (Div) fails at 7 of 8 sources of `2132` (`checks/18_taylor.py`).
2. *Induction on the prefix (route (b)).* Theorem 4.4 transports null-homotopies of central forms of the prefix; these are
   prefix-natural, so by 1(ii) they cannot supply the exchange part of the homotopy of `ρ`. (Div*) at `n` is a statement about the
   top slot itself; it does not follow from (Div*) at earlier slots by Theorem 4.4 alone.
3. *The smallest family (route (c)).* **Family F1**: `p` has one twin and the prefix is otherwise multiplicity-free (both linkers are
   then free, `d′ = δ₀`, `G′ = 1`, `h = −r_cÊ`, Rule D has no completion terms). (Div*) in F1 is the four local rules D1–D4 of
   16 §3.1 on `C_L`, Rule X (X1–X4, valid there) on `C_R`, and `Z = eh`; a term-by-term proof was **not** completed here (it is
   19 Theorem 19.1, refereed in R19). **Coverage [corrected after R18, point R4].** Classes per stack word `w = w′·p`:
   * **A** — `p` without twin, `w′` multiplicity-free: one-stack data proved (Theorem 2.8(a), Prop. 4.1).
   * **B** — family F1 at `p`: the edge is Theorem 2.8(b), the dot lemma for `c_0` on the multiplicity-free `w′` is Prop. 4.1, and
     the only missing piece is the one-sided division homotopy of the side on which the word occurs: **(Div)_X** for the left
     stack `J·p` (X-datum, on `C_R`), **(Div)_Y** for the right stack `K′·p` (Y-datum, on `C_L`). Neither `Z = (δQ)·h` nor the
     full (Div*) is needed (Prop. 5.2 uses only the X-datum of the left and the Y-datum of the right stack). Both are proved in
     19 Theorem 19.1 (b), (c) [refereed in R19].
   * **C** — `p` without twin, `w′` with exactly one twin pair `(y, b)`: **proved with no (Div*) at all** (Cor. 4.6′,
     post-referee, the argument of R18 R4: the twin-slot coefficient `γ_b` of the dot-lemma expansion vanishes).
   (Round 3 had C "needs (Div*) in F1 at that pair (Cor. 4.6)" and so put it in the third column; R18 showed `γ_b = 0`.)

   | case | steps | both stacks in {A, C}: gluing map **proved** anti-chain (Thm 18.2, Cor. 4.6′) | both stacks in {A, B, C}: proved **modulo (Div)_X / (Div)_Y in F1** (= proved via 19 Thm 19.1, refereed in R19) |
   |---|---|---|---|
   | `sl_4 ω_2` | 6 | 4 (steps 1–4) | 6 (all) |
   | `sl_5 ω_2` | 12 | **6** (1, 4, 5, 7, 8, 9) | 10 (1–10) |
   | `sl_6 ω_2` | 20 | **6** (4, 8, 9, 12, 13, 15) | 12 (4–13, 15, 16) |
   | `sl_7 ω_2` | 30 | **6** (8, 13, 14, 18, 19, 22) | 12 (8, 9, 11–14, 16–19, 22, 23) |
   | `D_4 ω_1`, `D_4 ω_3` | 8 each | 4 each (2–5) | 6 each (1–6) |
   | `D_5 ω_1` | 10 | 4 (3–6) | 6 (2–7) |

   (Round 3's "proved" column was 4 in every row, i.e. only "both stacks A"; the added steps are sl_5 ω_2 steps 1, 9, sl_6 ω_2
   steps 4, 15, sl_7 ω_2 steps 8, 22, each with one class-C word.) *Verified* (`checks/F18_coverage.py`, own classifier on 12's
   default chains via `12_lib.Poset`, log `checks/F18_logs/coverage.log`): all per-step lists and counts above; the pairing
   identity holds at every slot of both stack words of every step; every class-B word satisfies (H) of 19 (two linkers, both
   free); for every class-C word (12 occurrences, 9 distinct words, in these seven cases) the triangular expansion of `c_0` on `C(w′)` gives `γ_b = 0`, the
   remainder at level `b` contains neither `x_b` nor `x_y`, and the expansion terminates. Identical to R18's lists
   (`R18_logs/coverage.log`). Further cases (log `F18_logs/coverage_more.log`; per-step lists as in 19 §7): both stacks in {A, C}
   at 6 of 42 steps of `sl_8 ω_2`, 4 of 12 (`D_6 ω_1`), 4 of 14 (`D_7 ω_1`), 2 of 20 (`D_5 ω_5`), 8 of 30 (`sl_6 ω_3`), 4 of 60
   (`sl_7 ω_3`), 0 for `E_6 ω_1`, `E_6 ω_6`, `D_6 ω_6`, `sl_8 ω_3`; `γ_b = 0` at all 60 class-C occurrences there, and the
   pairing identity at every slot of every stack word.

## 4. L3: the dot lemma  **[proved for multiplicity-free prefixes; for ≤ 1 prefix twin pair modulo (Div*) (§4.3), and without (Div*) when the top slot has no twin (Cor. 4.6′, post-referee); 16 Lemma 3.3 corrected and replaced]**

**Proposition 4.1 [proved] (16 §3.3, 12 Thm. 2.3, made explicit).** Let `u` be a word without repeated colour satisfying the
pairing identity at every slot (e.g. the prefix `w′` of a stack word whose only repeated colour is `c(m)`). Then every slot
`j` has `N_j = 0`, `P_j = e_jx_j + (linear form in the dots inner to j)` with `e_j` a monomial, the `P_j` are triangular, and every
linear form `f` in the dots is `f = Σ_jγ_jP_j` uniquely with `γ_j ∈ ℚ(r,t,u)`. If `μ` is a monomial with every `μγ_j` polynomial,
`K := Σ_j μγ_jY_j` satisfies `[d′, K] = μf·id` on `C(u)`.
*Proof.* `d′ = δ₀ = d′_Φ` (no pairs; no crossing of equal colours). Lemma 2.4 gives `[d′, Y_j] = P_j`, and `P_j` (pairing:
`A_j + δ = 1`) is one linear factor; labelled polynomials commute with `d′_Φ`. ∎ For `f = c_0` of the next slot this is the
dot lemma (Dot) with the least `μ` = lcm of the denominators (16 Prop. 1.4, which is therefore **proved** in this case:
"if" by this proposition; "only if" is not claimed).

**With twin slots in the prefix** the recursion of 16 §3.0 needs, at each twin slot `n` of `w′`, the full one-stack data of
`w_{≤n}` (edge: Theorem 2.8; both division homotopies: L2, open) and the 2-cell of 16 Lemma 3.3.

**Correction to 16 Lemma 3.3.** Its hypothesis `[h, g] = 0` holds exactly when `g_a = 0`, i.e. in the recursion exactly when
`γ_n = 0` (see below: `g_a = −γ_ne_n`); then the lemma applies as stated — this happens at 15 of the 50 levels of 16's
computations (R16) and at every use in class C (Cor. 4.6′). It fails whenever `γ_n ≠ 0`. *(Round 1 said "fails in every case
where the lemma is needed"; that was false, R18 C7.)* Every term of the
transport row `h` (multiplicity ≤ 2: every forest hangs from the arc `(a_n, n)`) sends the strand of slot `a_n` to slot `n` and
that of `n` to `a_n`; a central linear form `g` on `C(u′)` is symmetric in the dots of each colour `≠ c(n)` (these commute with
the exchanges of the forest pairs) and contains `g_a x_{a_n}`. Hence **`hg − gh = g_a·h·(x_{a_n} − x_n)|_{target} = −g_aζh`**
[proved; computed: `checks/18_hg.py`, `[h, x_a] = h·(x_a − x_m)|_tgt` at all 4 / 16 / 8 non-commuting components of `2312`,
`124321`, `32142`]. In the recursion `g = f − γ_nQ_n` has `g_a = −(x_{a_n}`-coefficient of `f`) `= −γ_ne_n` (the constant term of
`Q_n` contains `2e_nx_{a_n}` under the pairing identity at `n`, 14 §4.3 example, Lemma 4.2(c)), which is non-zero exactly when `f`
involves `x_n` (equivalently `x_{a_n}`). *Corrected statement:* with
`ω := hA + Bh`, `ζ(BF_n − F_nA) = −g_aζh − (d_Rω + ωd_L)`; so if `ω` is divisible by `ζ`, `κ_n := −ζ^{−1}ω` solves
`d_Rκ_n + κ_nd_L = BF_n − F_nA + g_a h`, i.e. the block equation of the recursion **up to `g_a h`**. The block equation of
16 §3.0 is `d_Rκ_n + κ_nd_L = BF_n − F_nA − γ_n(F_nH^Y_{n,div} + H^X_{n,div}F_n)`; 16's computations (106/106) with
`κ_n = −ζ^{−1}ω` therefore say that `γ_n(F_nH^Y_{n,div} + H^X_{n,div}F_n) = −g_a h` in those cases — an identity between the
division homotopies and the transport row which is **not proved** (it is needed to make the recursion a proof). *Round 2:* §4.3
derives this identity as `F H^Y_div + H^X_div F = e·h` (`= (δQ)·h` without the pairing identity at `n`, R3) and proves the
recursion (Theorem 4.4) given it.

**Computation 4.2 (dot lemma and the criterion of 16 Prop. 1.4, complete ansatz) [computed].** `checks/18_l3check.py` (own
implementation: abstract renormalised bigons `Q_j = ⌊P_j/ζ_jζ′_j⌋`, triangular expansion `c_0 = Σγ_jQ_j`, least `μ`; then
`[d′, K] = μc_0·id` on all of `C(w′)`, `K` over all homogeneous elements of the degree; negative controls `μ/v` for every variable
`v | μ`), log `checks/18_logs/l3_exist.log`, the 16 words of Computation 3.5 except `5645324`: **solvable with the predicted `μ` at
16/16**, unsolvable with `μ/v` at **18/18** controls (the 8 words with `μ ≠ 1`). Among them the four words whose prefix has a twin
pair (`324123`, `321423`, `213243`, `564534`), where Prop. 4.1 does not apply; e.g. `324123`: `μ = r_2²t_21t_24`,
`213243`: `μ = r_2²t_21u_2`, `1234654`: `μ = u_1t_21t_32`. (For the multiplicity-free prefixes `μ = 1` occurs often: `c_0` is then
already a polynomial combination of the `P_j`.)

### 4.3 Round 2: the recursion through a twin slot is a transfer through `Γ`  **[proved, given (★), (E), and (i), (ii) below]**

Setting: `u = u′·n` satisfies (M2), `N_n = 1` (twin `a`), `h` satisfies (★) at the slot `n` and (E) (§3.0; e.g. `h = h_H`, Prop.
3.0 — in F1 `h = −r_cÊ` by Prop. 3.0(a)), and `Γ := [[ζ, h],[0, 1]]`
(blocks indexed by `C_R`, `C_L`; source block first), the chain map `Cone(Φ_n) → C(u)` of 06 Prop. 5.2: `D_ΦΓ = ΓD` with
`D_Φ = [[d_R, Φ_n],[0, d_L]]`, `D = [[d_R, F_n],[0, d_L]]` (first-then; `d_L = 1⊗d′`, `d_R = −d′⊗1`, `d′` the tree formula of `u′`).
Over `A[Δ^{−1}]` (06 §9: `Δ = ∏_c∏_{i<j}(x_{c,i} − x_{c,j})²` is central and a non-zero-divisor, `A → A[Δ^{−1}]` is injective, and
`ζ_I e_I` is invertible in `e_IA[Δ^{−1}]e_I`; `ζ` itself is not central in `A`, so "`A[ζ^{−1}]`" of round 2 is to be read this way, C4),
`Γ^{−1} = [[ζ^{−1}, −ζ^{−1}h],[0, 1]]`.

**Lemma 4.2 (conjugated dots) [proved given (★) and (E); R18: the general formula correct, hypothesis (E) added (R2); part (c)
post-referee, replacing the round-2 "in particular" (R3); R19: (a)–(c) correct].** Let `h` satisfy (★) and (E). Let `f` be a polynomial in `x_n`, `x_a`
and in symmetric functions of the dots of each other colour of `u′` (labelled, at the source).
(a) `f` is a chain endomorphism of `Cone(Φ_n)`, and `Γ^{−1}fΓ = f·id + δf·h` (the second term in the block `C_R → C_L`, `δf` at the
source), `δf := ζ^{−1}(f − f^τ)` (a polynomial), `f^τ` = `f` with `x_a ↔ x_n`. Hence `Γ^{−1}fΓ` is a polynomial chain
endomorphism of `C(u)`.
(b) In particular `X_n := x_n − h`, `X_a := x_a + h` and `Q̃ := Q + (δQ)·h` (`Q = Q_n`) are chain endomorphisms of the tree cube
`C(u)`, and `[h, x_a] = −ζh`.
(c) If the pairing identity holds at `n`, then `deg_{x_n}P = 3`, `Q = e x_n + c_0` is linear in `x_n` and `δQ = e` (its
`x_n`-coefficient), so `Q̃ = Q + e·h`. Without the pairing identity at `n`, `Q + e·h` need not be a chain map: for `21342`
(`D_4`, red 2; (M2), one twin, three free linkers, prefix multiplicity-free) and for `12132` (`A_3`, red 2; a prefix pair linked to
the root), `deg_{x_n}P = 4`, `Q` is quadratic in `x_n`, `δQ` is a linear form different from the `x_n`-coefficient of `Q`, and
`Q + e·h` (with `e` the `x_n`-coefficient or the leading coefficient) fails to be a chain map at 16 of 32 sources, while
`Q + (δQ)·h` is one at every source [computed: `checks/F18_star.py`, log `checks/F18_logs/star.log`; R18's counterexample
`21342`, `R18_logs/star_21342.log`].
*Proof.* (a) `f` commutes with `d_L`, `d_R` (`x_n` a spectator, `x_a` the only dot of colour `c(n)` of `u′`, symmetric functions central)
and with `Φ_n` (labelled dots slide through `𝒟`, 06 Prop. 3.3). Block computation: `LL = f`, `RR = ζ^{−1}fζ = f`,
`RL = ζ^{−1}(fh − hf)`. By (E), every term of `h` carries the strand of slot `a` to slot `n` and that of `n` to `a`, and permutes the
strands of every other colour among themselves without a crossing of two strands of one colour; dots slide along strands through
crossings of different colours and `W` ((R2)), symmetric functions through crossings of one colour. So `hf = f^τ h` (`f` at the
target pulled back), and `fh − hf = (f − f^τ)h`, with `f − f^τ` divisible by `ζ = x_a − x_n` (as polynomials). *This is where (E)
is used:* (★) alone determines `h` only up to an anti-chain map `h₀ : C_R → C_L`, and `ζ^{−1}(fh₀ − h₀f)` need not be polynomial
(R18, R2). Chain map: `[D, Γ^{−1}fΓ] = Γ^{−1}[D_Φ, f]Γ = 0` over `A[Δ^{−1}]`, hence over `A` by injectivity. (b) `δx_n = −1`,
`δx_a = 1`; `Q` is a polynomial in `x_n`, `x_a` (through the Euclidean division by `ζζ′`) and symmetric functions of the other
colours (`P = ∏_{ℓ≠n} q_{nℓ}` is), so (a) applies to `Q`. `[h, x_a] = hx_a − x_ah = (x_n − x_a)h = −ζh` by `hf = f^τh`. (c) Under
the pairing identity at `n` (with `N_n = 1`): `δ_{c,k} + A_n = 3`, so besides `a` (`q_{na} = r_c²`) exactly three strands inner to `n`
have `q_{nℓ} ≠ 1`, each a linear factor in `x_n`: `P = r_c²S(x_n)` with `S` cubic, `S = s₃X³ + s₂X² + …`, `s₃, s₂` free of
`x_a, x_n`. The quotient of `S` by `(X − x_a)²` is `s₃X + 2s₃x_a + s₂`, so `Q = −r_c²(s₃(x_n + 2x_a) + s₂)`, `e = −r_c²s₃`,
`Q − Q^τ = −r_c²s₃(x_a − x_n)`, `δQ = e` (14 §4.3). ∎
Checked: `X_n = x_n − h` is a chain map at every source, `x_n + h` fails at 8–64 sources (`checks/18_omega.py`, log `omega.log`,
11 words incl. `324123`, `213243`, `564534`, `5645324`, `12346543`); `[h, x_a] = h(x_a − x_m)|_tgt` (`18_hg.py`); post-referee
(`F18_star.py`, `h = h_H`): `x_n − h`, `x_a + h`, `Q + (δQ)h` chain maps on `21342`, `12132`, `2132`, `675645`, `432432`, controls
`Q`, `Q − (δQ)h`, `x_n + h` fail at half the sources.

**Proposition 4.3 (the one-stack data of a twin slot, packaged) [proved; R18: correct; R19: correct as revised; `e·h` replaced by `(δQ)·h` post-referee,
R3].** With `𝔯 := R` in the block `C_L → C_R` and `𝔥 := diag(H^X, H^Y)`:
`[D, 𝔯 + 𝔥] = [[FR + [d_R, H^X], Z],[0, RF + [d_L, H^Y]]]`, `Z := FH^Y + H^XF`. Hence **(Div)_X ∧ (Div)_Y ∧ `Z = (δQ)·h` ⟺
`Q̃ = [D, 𝔯 + 𝔥]`** (`Z = e·h` under the pairing identity at `n`). *Proof.* Block multiplication; `d_LR + Rd_R = 0` (Theorem 2.8). ∎
(The consistency `d_R(Z − (δQ)h) − (Z − (δQ)h)d_L = 0` follows from (Div) on both sides, (★) and Lemma 4.2; so `Z = (δQ)h` is the
statement that a certain cycle vanishes.)

**Theorem 4.4 (recursion through a twin slot) [proved, given (★), (E), (i), (ii); R18: correct; statement adjusted post-referee
for R3 and C3 — under the pairing identity at `n` it is the refereed statement, with the polynomiality clause made explicit;
the revised statement re-checked in R19: correct].**
Let `f` be a polynomial in `x_a, x_n` and symmetric functions of the dots of the other colours, symmetric in `x_a, x_n` (so `f` is
central on `C(u)`), and `γ_n` a scalar such that `g := f − γ_nQ_n` contains no `x_n`; then `g` is central on `C(u′)` (`x_a` is the
only dot of colour `c(n)` there). (For a linear form `f` and `Q_n` linear in `x_n` — the pairing identity at `n`, Lemma 4.2(c) —
`γ_n` is the coefficient of `Q_n` in the triangular expansion: `γ_n = f_n/e_n`.) Let `K_g` satisfy `[d′, K_g] = g` on `C(u′)`;
`A := 1⊗K_g`, `B := K_g⊗1`. Assume
 (i) a homotopy `𝔨_n` on `C(u)` with `[D, 𝔨_n] = Q̃ = Q + (δQ)·h` (e.g. `𝔨_n = 𝔯 + 𝔥` as in Prop. 4.3), and
 (ii) `ω := hA + Bh` is divisible by `ζ`.
Then `K_f := γ_n𝔨_n + [[−B, −ζ^{−1}ω],[0, A]]` satisfies `[D, K_f] = f·id` on `C(u)`; it is polynomial as soon as `𝔨_n` and `K_g`
are (C3; in the recursion of Cor. 4.6 one applies the theorem to `μf` and `μγ_n` with `μ` clearing the denominators of the
expansion, so that `μγ_n` and the coefficients of `K_g` are polynomial).
*Proof.* `𝔨_g := diag(−B, A)` satisfies `[D_Φ, 𝔨_g] = g` on `Cone(Φ_n)` (diagonal blocks: `[d_L, A] = g`, `[d_R, −B] = g`;
block `C_R → C_L`: `Φ_nA − BΦ_n = 0`, naturality 06 Prop. 4.2). The conjugate `Γ^{−1}𝔨_gΓ` has the blocks `−B`, `A`, `0` and
`ζ^{−1}(−Bh − hA)` (block computation), so it is the second summand of `K_f`, polynomial by (ii) when `K_g` is, and
`[D, Γ^{−1}𝔨_gΓ] = Γ^{−1}gΓ = g + δg·h` (Lemma 4.2). By (i), `[D, γ_n𝔨_n] = γ_nQ̃ = γ_nQ + γ_n(δQ)·h`. Sum:
`f + (δg + γ_nδQ)·h = f + δf·h = f`, since `δ` is linear, `γ_n` is a scalar, and `f` is symmetric in `x_a, x_n` (`δf = 0`). ∎

So **16's recursion (16 §3.0, `16_dotrec.py`, 106/106) is exactly Theorem 4.4** with `𝔨_n = 𝔯 + diag(H^X_div, H^Y_div)` (Rule D,
Rule X′); its 2-cell `κ_n = −ζ^{−1}(hA + Bh)` is the `C_R → C_L` block of the transferred natural homotopy, and the defect
`g_a h` of §4 is cancelled by `γ_nδQ·h` **because** `Z = eh` (`g_a = δg = −γ_nδQ = −γ_ne`; all of 16's words satisfy the pairing
identity at `n`, so `δQ = e`). The identity asked for is therefore
`F H^Y_div + H^X_div F = e·h`, i.e. (by Prop. 4.3) that Rule D and Rule X′ together form a triangular null-homotopy of `Q̃`.
*Computed* (`checks/18_zeh.py`, log `checks/18_logs/zeh.log`; 16's Rule D, Rule X′, 11's `h`, at every source of `C_R`):
`Z = e·h` exactly (scalar 1) on `2312`, `124321` and the 11 new words `32412`, `32142`, `324123`, `321423` (D_4 ω_3), `2132`,
`213243`, `5645`, `564534`, `5645324` (sl_7 ω_2), `1234654`, `12346543` (D_6 ω_1) — five of them with a prefix twin pair;
negative controls (`H^X_div` with the opposite sign, or `0`): fail at 16 of 16 sources on `324123`, `213243`, `564534`
(`zeh_negctrl.log`).

**Proposition 4.5 ((ii) for a multiplicity-free prefix) [proved; R18: correct; one sentence of the proof corrected
post-referee, C6].** If `u′` is multiplicity-free and `K_g = Σ_jc_jY_j` with scalars `c_j` (Prop. 4.1), then `ω = 0` exactly.
*Proof.* `h = −r_cÊ` (Prop. 3.0(a)), `Ê(I) = ε_a(I∖n)[(a n)]_{I→(I∖n)∪a}` (`a ∉ I`; no forests: `u′` has no pair). For `j ∉ I ∪ {a}`,
consider the products `Ê(I)·Y_j((I∖n)∪a)` (the term of `hA`) and `Y_j(I)·Ê(I∪j)` (the term of `Bh`; `Y_j` transported without
sign change on `C_R`, as in 16). Let `α′` be the strand of slot `n` (at `+n` in `std I`) and `β′` that of slot `a` (at `−a`): `Ê`
moves `α′` from `+n` to `+a` and `β′` from `−a` to `−n`; the raise of `j` moves `j` from `−j` to `+j`. The only candidate doubly
inverted pairs are `{j, α′}` and `{j, β′}`. *In `Ê(I)·Y_j` (`Ê` first):* `{j, β′}` is inverted by `Ê` iff `a < j`, and not by the
raise after it (`β′` is then at `−n`, outside `(−j, +j)`); `{j, α′}` is not inverted by `Ê` (`j` sits at `−j`, `α′` stays on the
positive side). *In `Y_j(I)·Ê(I∪j)` (raise first):* `{j, β′}` is inverted by the raise iff `a < j`, and not by `Ê` after it (`j` is
then at `+j`, `β′` stays on the negative side); `{j, α′}` is not inverted by the raise (`α′` at `+n`, outside `(−j, +j)`). So
neither product has a doubly inverted pair, and both are the bracket of the same bijection to the same target (06 (6.1)).
*(Round 2's sentence had the strand names `α′, β′` and the two products interchanged; R18 C6.)* Signs: `ε_a(I′)ε_j(I′∪a) = −ε_j(I′)ε_a(I′∪j)` (`I′ = I∖n`; the exponents differ by `[a>j] + [j>a] = 1`). So
`hY_j = −Y_jh` termwise; for `j ∈ I`, `j = a` or `a ∈ I` both products vanish. ∎ Checked: `hA + Bh = 0`, `hA − Bh ≠ 0` (2–32
sources) for every `j` of the multiplicity-free prefixes of `2312`, `32412`, `32142`, `2132`, `5645`, `1234654`; with a prefix pair
`(y, b)` the identity can fail for `j = b` (`213243`, `564534`: 8 sources; `5645324`: 16) — there `K_g` is not Koszul at `b` anyway.

**Corollary 4.6 (L3 for prefixes with at most one twin pair) [proved modulo (i) at one slot; R18: correct].** Let `w′` satisfy
(M2) and the pairing identity, with at most one twin pair `(y, b)`. Then the dot lemma `[d′, K] = μc_0` holds on `C(w′)` (least `μ`
of 16 Prop. 1.4) **provided (i) holds at the slot `b` for the word `w_{≤b}`** (by the pairing identity at `b`, (i) reads
`[D, 𝔨_b] = Q_b + e_b·h`, Lemma 4.2(c)). *Proof.* Recursion from the top slot of `w′` down: slots
without twin are the case `N_n = 0` (`F_n = Φ_n`, `Γ = id`, `𝔨_n = Ψ_n` in the block `C_L → C_R`, `Ψ_nΦ_n = Φ_nΨ_n = P_n = Q_n`,
`h = 0`); the slot `b` is Theorem 4.4 — its hypotheses (★) and (E) at `b` hold with `h = −r_cÊ` because `w_{<b}` is
multiplicity-free (Prop. 3.0(a), (c); this is the argument R18 found missing, R1) — with (ii) from Prop. 4.5 (`K_g` Koszul by
Prop. 4.1); below `b`, Prop. 4.1. The coefficients are those of the triangular expansion, polynomial after multiplication by `μ`. ∎
With two or more twin pairs, (ii) at the upper twin slots is open (computed exact by 16 in all its cases).

**Corollary 4.6′ (class C needs no (Div*)) [proved post-referee (after R18); refereed in R19: correct; the argument is R18's, point R4].** Let `w = w′·p`
satisfy the pairing identity at every slot, let `p` have no twin and `w′` have exactly one twin pair `(y, b)` and be otherwise
multiplicity-free (class C). Let `c_0 := Q_p − e_px_p` (`Q_p = P_p = q_{pℓ}` is one linear factor, `ℓ` the unique inner strand with
`q_{pℓ} ≠ 1`, by the pairing identity at `p`).
(a) In the triangular expansion of `c_0` on `C(w′)` from the top slot down (at a slot `j` without twin, `f ↦ f − γ_jP_j`,
`γ_j := f_j/e_j`), the remainder at level `b` contains neither `x_b` nor `x_y`. So the coefficient of `Q_b` is `γ_b = 0`.
(b) `K := Σ_{j ≠ b} μγ_jY_j`, `Y_j(I) := ε_j(I)[1]_{I→I∪j}` (`j ∉ I`; the Koszul homotopies of Lemma 2.4, here on the **tree** cube of
`w′`, which has the pair terms of `(y, b)`), `μ` the least monomial with all `μγ_j` polynomial, satisfies `[d′, K] = μc_0·id` on
`C(w′)`. No hypothesis (i), i.e. no (Div*) at `b`, is used.
*Proof.* (a) Let `b < j ≤ p`. Then `N_j = 0` (`c(b)` is the only colour of `w` occurring twice, and `j ≠ b`). If `c(j) ∼ c(b)`, both
`y` and `b` are inner to `j` with adjacent colour, so `A_j ≥ 2` and `δ_{c(j),k} + A_j − 2N_j ≥ 2`, contradicting the pairing identity
at `j`. So no slot above `b` (including `p`) has colour adjacent or equal to `c(b)`. Hence `c_0 = t_{c(ℓ)c(p)}x_ℓ` (or `0` if `ℓ = W`)
with `ℓ ∉ {y, b}`, and every `P_j = e_jx_j + t_{c(ℓ_j)c(j)}x_{ℓ_j}` (`b < j < p`) has `ℓ_j ∉ {y, b}`; by induction from the top,
no remainder down to level `b` involves `x_y` or `x_b`.
(b) Induction over the levels `j ≥ b` of `w′`; write `f_{≤j}` for the remainder entering level `j` (so `f_{≤|w′|} = c_0`) and
`K_{≤j}` for the homotopy on `C(w_{≤j})`. *Level `b`.* `g := f_{≤b}` is a linear form in the dots of `w_{<b}` (by (a)), and `w_{<b}`
is multiplicity-free with the pairing identity at every slot, so Prop. 4.1 gives `K_g = Σ_{j<b}μγ_jY_j` with `[d″, K_g] = μg` on
`C(w_{<b})` (`d″` the tree differential of `w_{<b}`). Put `A := 1⊗K_g`, `B := K_g⊗1`, `K_{≤b} := diag(−B, A)`. By Prop. 3.0(a), (c),
`h = −r_cÊ` satisfies (★) and (E) at `b`; by Prop. 4.5, `ω = hA + Bh = 0`; so the proof of Theorem 4.4 with `γ_b = 0` — in which
hypothesis (i) enters only through the summand `γ_b𝔨_b`, now absent — gives `[D_b, K_{≤b}] = μg + δ(μg)·h = μg` (`g` contains neither
`x_y` nor `x_b`, so `δg = 0`). *Levels `j > b`* (no twin): `F_j = Φ_j` (no tree of `j` contains a pair `(·, j)`, and the move of `j`
crosses no strand of its colour); with `f_{<j} := f_{≤j} − γ_jP_j` (`= f_{≤j−1}`, no `x_j`) and `K_{<j} := K_{≤j−1}`, the map
`K_{≤j} := μγ_jΨ_j + diag(−K_{<j}⊗1, 1⊗K_{<j})` (`Ψ_j` in the block `C_L → C_R`) satisfies
`[D_j, K_{≤j}] = μγ_jP_j + μf_{<j} = μf_{≤j}`: the diagonal blocks of
`[D_j, Ψ_j]` are `Φ_jΨ_j = Ψ_jΦ_j = P_j` (06 Prop. 3.5), its block `C_L → C_R` is `d_LΨ_j + Ψ_jd_R = 0` (Theorem 2.8(a)), and
`[D_j, diag(−B, A)]` has diagonal blocks `μf_{<j}` and block `C_R → C_L` `Φ_jA − BΦ_j = 0` (06 Prop. 4.2) — this is the `N_n = 0`
case of Cor. 4.6. *Closed form.* `Ψ_j(I) = [1]_{I→I∪j} = Y_j(I)` (no strand of colour `c(j)` is crossed; `ε_j(I) = 1`, `j` being the
top slot of `w_{≤j}`), and extending a Koszul sum `Σc_iY_i` of `C(w_{<j})` by `diag(−·⊗1, 1⊗·)` gives the Koszul sum `Σc_iY_i` of
`C(w_{≤j})` with its own signs (on `C_L` the sign `ε_i` is unchanged, on `C_R` it acquires the factor `−1` from `j ∈ I`, `j > i`,
which the `−` of `−B` compensates). So `K_{≤|w′|} = Σ_{j≠b}μγ_jY_j`. ∎
*Checks* (post-referee): `checks/F18_coverage.py` (`γ_b = 0` and termination of the expansion at every class-C word of the 7
cases of §3.6 and of 10 further cases: 72 occurrences, logs `F18_logs/coverage.log`, `coverage_more.log`); `checks/F18_classC.py`, log `checks/F18_logs/classC.log`: `[d′, K] = μc_0`
with this `K`, in the KLRW algebra with the tree differential of `w′`, at every vertex of 16 class-C words — `34231`, `21324`,
`453421`, `45342`, `213245`, `5645321`, `564532`, `56453`, `2132456` (all class-C words of 18's table), `321435`, `324351`,
`342315`, `345231` (sl_6 ω_3), `532431` (D_5, red 5), `435231` (D_5, red 4), `675643` (sl_8 ω_2); controls (one `κ_j` sign-flipped;
`μY_b` added) fail at every vertex. (R18 checked the recursion without the twin-slot term on `45342`, `3423`, `2132`.)

## 5. L4: assembly  **[proved, in the sign convention of PROOFS Prop. 6]**

Write the envelopes as `S_J = X_J ⊠ C(K′·p)` and `S_{J′} = C(J·p) ⊠ Y_{K′}` with `d(x⊗y) = (−1)^{|y|}d_1x⊗y + x⊗d_2y`
(PROOFS Prop. 6; `|·|` = homological degree = number of elements up). Then `a = C_L(J·p) ⊠ Y`, `b′ = C_R(J·p) ⊠ Y`,
`b″ = X ⊠ C_L(K′·p)`, `c = X ⊠ C_R(K′·p)`; `b′` and `b″` have the same strands, and since `d_R = −d_J ⊗ 1` on `C_R(J·p)` (05 Prop. 3.3)
the differentials differ exactly in the sign of the `d_J`-part: `ι := (−1)^{|U∩J|}·id` satisfies `d_{b′}ι = ιd_{b″}` (this is
R14_15's `ι`, found there by propagation).

**Lemma 5.1 (tensor extension) [proved; R18: right-factor and odd left-factor clauses correct; the even left-factor clause
corrected post-referee, C1].** For a map `T` of the right factor, `1⊗T` (no sign) satisfies
`[d, 1⊗T] = 1⊗[d_2, T]` (`[d,X] = dX + Xd` for odd `T`, `dX − Xd` for even `T`); for a map `T` of odd homological degree of
the left factor, `T̃ := (−1)^{|U_Y|}T⊗1` satisfies `[d, T̃] = [d_1,T]⊗1` (no sign; an even map), and for even `T` the map `T⊗1`
(no sign) satisfies **`d(T⊗1) − (T⊗1)d = (−1)^{|U_Y|}(d_1T − Td_1)⊗1`**. *Proof.* Far-apart diagrams commute ((R1)); the
`d_1`-components carry `(−1)^{|U_Y|}`, which is unchanged by a left-factor map and changes by `−1` under an odd right-factor map;
in each case the `d_2`-terms cancel or vanish by this sign, and the `d_1`-terms combine as stated. Explicitly, for even `T` on
`x⊗y`: `d(Tx⊗y) = (−1)^{|y|}d_1Tx⊗y + Tx⊗d_2y` and `(T⊗1)d(x⊗y) = (−1)^{|y|}Td_1x⊗y + Tx⊗d_2y`; the `d_2`-terms cancel and the
sign `(−1)^{|y|} = (−1)^{|U_Y|}` remains (the same in either order of composition, since `T⊗1` does not change `y`). *(Round 1
omitted this sign; computed: the stated form failed at 8/32 sources, the corrected one at 0, `R18_logs/lemma51.log`.)* The even
clause is not used in Prop. 5.2, which uses only the odd ones. ∎

**Proposition 5.2 [proved].** Let `(R^X, H^X)` be one-stack X-data of `J·p` (`d_LR^X + R^Xd_R = 0`, `F^XR^X + [d_R, H^X] = α x_m`
on `C_R`) and `(R^Y, H^Y)` Y-data of `K′·p` (`R^YF^Y + [d_L, H^Y] = β x_m` on `C_L`), `α, β ≠ 0` monomials up to sign, `g` their
gcd, `λ = β/g`, `μ = −α/g`. Put `G_AB := (−1)^{|U_Y|}(R^X⊗1)ι`, `G_BC := ι(1⊗R^Y)`, `G_BB := λ(−1)^{|U_Y|}(H^X⊗1)ι + μ ι(1⊗H^Y)`. Then
`G := λG_AB + μG_BC + G_BB` (no `A → C` part) is an anti-chain map `S_{J′} → S_J`.
*Proof.* By Lemma 5.1, `G_AB` and `G_BC` are anti-chain (`ι` intertwines `d_{b′}`, `d_{b″}`), and with `F^X_{2st} = (−1)^{|U_Y|}F^X⊗1`,
`F^Y_{2st} = 1⊗F^Y`: `F^X_{2st}G_AB + [d, λ^{−1}·X-part of G_BB] = (α x_m⊗1)ι`, `G_BCF^Y_{2st} + [d, μ^{−1}·Y-part] = ι(1⊗βx_m)`. These are
14 Def. 1.0 with `x_pι`; 14 Prop. 1.1 (main statement, confirmed in R14_15 §B.1; hypotheses: `p` outermost in both stacks,
`α, β ≠ 0`) gives the claim. ∎ (12's envelopes use the exterior signs of the global numbering; they differ from Prop. 6's by a
vertex coboundary — PROOFS Prop. 6 note, computed — which transports `G`. 16 §3.5's relative sign `s_X = (−1)^{N_X+N_Y}` is
the sign of `α` relative to `e_X` (`Q_m` has leading coefficient `(−1)^N e`, R14_15 cosmetic point).)

So **Theorem 18.1 follows from one-stack data**: the edges (Theorem 2.8, proved) and the two homotopies with
`α = ±M_Xe_X`, `β = ±M_Ye_Y` (L2 + L3).

## 6. L5: non-triviality  **[first half proved; second half computed]**

**Proposition 6.1 [proved; R18: correct].** `G(∅ → ∅) = ±λ·R^X(∅ → {p}) ⊗ 1` (`R^X` the edge of the X-datum, i.e. `ν_XR` with
the normalisation of Theorem 18.1, C8), and in the klrw basis `R^X(∅ → {p})` is the bare move of `p` (coefficient 1, resp. `ν_X`)
plus possibly terms of the bijection `(a p)` — by Remark 6.2 there are none. Hence `G(∅ → ∅) ≠ 0`.
*Proof.* At `∅` only `G_AB` has a component `∅ → ∅`. If `N_X = 0`, `R^X = Ψ` is the bare move. If `N_X = 1`: `d_L(∅) = 0`, so
`ζ′R(∅) = Ψ(∅) + kd_R(∅) = ζ′Ψ^ψ(∅) − r_cX(∅) − r_cκ_z(∅)d_R({z,p})` (Lemma 2.2); `Ψ^ψ(∅)` is the bare move (only `p` moves; unique
reduced word, PROOFS Lemma 1), while `X(∅)` and `κ_z(∅)d_R({z,p} → {p})` (no prefix pair has `b = z`, so only the move of `z`)
have the bijection `(a p)`. Distinct bijections give linearly independent basis elements (F1). ∎

**Remark 6.2 (the `(a p)`-terms vanish) [post-referee; not refereed; R18 C9 observed it at two steps].** In the situation of
Prop. 6.1 with `N_X = 1` and any free linker `z`: `κ_z(∅)·d_R({z,p} → {p}) = −X(∅)`, so the two `(a p)`-terms cancel and
`R^X(∅ → {p}) = Ψ^ψ(∅)`, the bare move, exactly. *Proof.* `d_R({z,p} → {p}) = −L_z`, `L_z := [1]_{{z,p}→{p}}` (the only term of
the tree differential of `w′` at `{z}` is the move of `z`, as no prefix pair has `b = z`; it crosses no strand of its colour, so
it is the bracket; the sign is `−1` from `d_R = −d′⊗1` with `ε_z({z}) = 1`). `κ_z(∅) = [(a p)]_{∅→{z,p}}` (`ε_z(∅) = 1`). In the
product (06 (6.1)) only pairs `{z, ℓ}` can be inverted twice (`L_z` moves only `z`, from `+z` to `−z`). `κ_z` takes `α` (label `p`)
from `−p` to `−a`, `β` (label `a`) from `−a` to `+p`, `z` from `−z` to `+z`: `{z, α}` and `{z, β}` keep their order in `κ_z` (`α`
stays left of `z`, `β` right of it), so they are not counted; every other `ℓ` with `|pos ℓ| < z` (the slots `y < z`, `y ≠ a`, and
`W`) has `q_{zℓ} = 1` because `z` is free. So `κ_z(∅)L_z = [(a p)]_{∅→{p}} = X(∅)`, and
`ζ′R(∅) = ζ′Ψ^ψ(∅) − r_cX(∅) + r_cX(∅)`. ∎ [computed: `checks/F18_prop61.py`, log `checks/F18_logs/prop61.log`:
`R(∅ → {p})` = the basis braid of the bare move for every free linker of 13 one-twin words (`2132`, `213243`, `21342` in `A_4`
and `D_4`, `421324`, `675645`, `6756453423`, `123421`, `12342`, `1234654321`, …), with and without prefix pairs; for every
non-free linker the identity fails, and `Ψ(∅)` alone is not `ζ′·`(bare move).] This is also 19 Prop. 2.4 at `I = ∅` in F1.

*Not null-homotopic.* By 12 §0's criterion it suffices that the `H_0`-span `Σ_{|w′|=1}e_∅Ae_{w′}d_J(w′,∅)` in the degree of `G`
is empty; this was found at every step examined (R09_12: all steps of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `sl_8 ω_1`; 16 §3.5:
`H_0` test positive at all 64 steps of six cases) [computed]. A degree proof (the `ε_{k W}`- and `ε_{cc′}`-components of the
homotopy degree; e.g. a homotopy component `∅ → {j}` with `c(j) = k_L`, `j ∈ J`, needs a `u_{k_L}` in `λ`) covers only some `j`;
the general emptiness is **not proved**. No new two-stack run was made here (memory: 10–30 GB per 1024-vertex envelope, 16 RESUME
NOTES; a parallel agent computes).

## 7. What is proved: the theorem with its exact hypotheses

**Theorem 18.2 [proved; R18: (a), (b), (e) correct, (c) correct up to the sign of the X side (C2, fixed), (d) correct given
(★); revised post-referee: (c′) and (f) added, (d) and (e) restated].** Let `S_{J′} → S_J` be an adjacent step of a cup brane with
tree-formula envelopes (sign convention of PROOFS Prop. 6), `p` outermost in the left stack `J·p` of `S_{J′}` and in the right
stack `K′·p` of `S_J`, and let every colour occur at most twice in both stack words.
(a) *Edges.* On each side the rightward edge `R` exists by exact division: `R = Ψ` if `p` has no twin, `R = ζ′^{−1}(Ψ − d_Lk + kd_R)`
with 14's `k` for any free linker if it has one; a free linker exists whenever the pairing identity holds at the twin, at `p`
and at the linkers, in particular for every minuscule stack word in this range (`sl_n ω_2`, `ω_{n−2}`, the vector
representation of `so_{2n}`, all of `D_4`, and the (M2) stacks of other minuscule posets). `R` is an anti-chain map
`C_L → C_R` and `(1⊗G′)R = R_Φ(G′⊗1)` (Theorem 2.8, Lemma 2.1).
(b) *Assembly.* For any one-stack homotopies `H^X` (on `C_R(J·p)`, `F^XR^X + [d_R,H^X] = αx_p`) and `H^Y` (on `C_L(K′·p)`,
`R^YF^Y + [d_L,H^Y] = βx_p`), `α, β ≠ 0`, the map `G` of Prop. 5.2 is an anti-chain map `S_{J′} → S_J` and `G(∅→∅) ≠ 0` (Prop. 6.1).
(c) *Homotopies, proved cases.* If `p` has no twin on a side and the prefix of that stack word is multiplicity-free, the
homotopy of that side is the Koszul one: on the Y side (right stack, on `C_L`) `H^Y = −1⊗K`, on the X side (left stack, on
`C_R`) `H^X = K⊗1` (because `d_R = −d′⊗1`: `[d_R, K⊗1] = −[d′, K]⊗1`); `H_div = 0`, `[d′, K] = νc_0` by Prop. 4.1 with the
least `ν` explicit, and the data are `(νΨ, H)`. *(Round 1 wrote `H = −1⊗K` for both sides; R18 C2.)* If both sides are of this
kind, (a)–(c) give the whole gluing component (this is 12 Thm. 2.3 re-derived; the new content is (a) and (b)).
(c′) *Class C [post-referee: Cor. 4.6′].* The same holds, with `H^Y = −1⊗K`, `H^X = K⊗1`, `K = Σ_{j≠b}νγ_jY_j`, if `p` has no twin
and the prefix has exactly one twin pair `(y, b)` and is otherwise multiplicity-free (pairing identity at every slot assumed).
So the gluing component is proved whenever both stack words are in class A or C (coverage table, §3.6).
(e) *Dot lemma through one twin slot (round 2).* If the prefix of a stack word has at most one twin pair `(y, b)`, the dot lemma
holds on it provided the packaged one-stack statement (i) of Theorem 4.4 — a null-homotopy of `Q̃ = Q + (δQ)·h` (`= Q + e·h` by the
pairing identity at `b`) on `C(w_{≤b})` with block `C_L → C_R` equal to `R` (Prop. 4.3) — holds at `b` (Corollary 4.6); when the top
slot has no twin, (i) is not needed (Cor. 4.6′). In general, the recursion of 16 is a proof (Theorem 4.4) at every twin slot where
(★) with (E), (i) and the divisibility (ii) hold.
(d) *Homotopies, partial* (given (★); `h = h_H` satisfies it by Prop. 3.0, in F1 by part (a), in general by the post-referee part
(b)). For a side with a twin, the identity `ζζ′RF = P − [d_L, W♯]` holds (Prop. 3.1, corrected), (Div) is equivalent to a
congruence for a null-homotopy of the central remainder `ρ` (Cor. 3.2), and in the intertwiner prefix world the first of the two
divisions (3.1) is exact with an explicit Koszul homotopy (Prop. 3.3), as is the leftward division (Prop. 3.4).
(f) *(★) [post-referee: Prop. 3.0].* For every (M2) one-twin stack word, 06 Conjecture H's `h = h_H` satisfies (★) and (E); in F1
`h_H = −r_cÊ` (Prop. 3.0(a), the argument of R18).

**Not proved** (exact list of what remains for Theorem 18.1; updated in round 2 and after R18):
0. **(★) beyond F1** — round 1 claimed it for (M2) without proof (R18, R1). *Now:* proved in F1 (Prop. 3.0(a), the referee's
   argument) and for all (M2) one-twin words with `h = h_H` (Prop. 3.0(b)), **post-referee, not refereed**. Until that proof is
   refereed, every use of Prop. 3.1, Cor. 3.2, Prop. 3.6, Lemma 4.2, Prop. 4.3, Thm 4.4 and (d) at a twin slot whose prefix has a
   twin pair is conditional on it. *(After R19: Prop. 3.0(b) refereed, correct; so this item is closed as far as one referee
   pass goes.)*
1. **The one-stack homotopies at a twin slot** (Prop. 3.6, Prop. 4.3). *At the top slot `p` of a stack word* with a twin only one
   side is needed: (Div)_X for the left stack `J·p`, (Div)_Y for the right stack `K′·p` (Prop. 5.2 uses the X-datum of the left and
   the Y-datum of the right stack). *At the outer slot `b` of a prefix twin pair* the full (Div*) — hypothesis (i) of Theorem 4.4, a
   null-homotopy `𝔨_b` of `Q̃_b = Q_b + (δQ_b)h_b` on `C(w_{≤b})` with block `C_L → C_R` equal to `R_b`, i.e. (Div)_Y ∧ (Div)_X ∧
   (`F H^Y_div + H^X_div F = (δQ)·h`) — is needed **only when `γ_b ≠ 0`** in the expansion of the form to be transported; for class C
   `γ_b = 0` and nothing is needed (Cor. 4.6′, R18 R4); it is needed for B2 and X words. *(Round 2 required (Div*) at every twin slot
   used; R18 R4.)* What is proved of it here: Prop. 3.1, Cor. 3.2, Props. 3.3, 3.4 (the first division and the leftward division in
   the intertwiner world), Prop. 3.6 (reformulations). Open here: the second division (3.2) (`M mod ζ` has exchange terms), and the
   compatibility `Z = (δQ)h` (a cycle that must vanish); routes through `Cone(Φ_n)` with prefix-natural homotopies are obstructed
   (§3.6). Computed: (Div) on both sides (complete ansatz, 17 words), `Z = eh` for 16's Rule D / X′ (13 words), and 16's 106/106.
   **In F1 it is proved in 19 (Theorem 19.1, for every F1 word satisfying (H); refereed in R19).** Smallest open case after 19: a twin
   slot whose prefix contains one twin pair (class B2 at the top slot, e.g. `213243`, `342312`).
2. **Transfer intertwiner → tree world** of the homotopies of (3.1), (3.2) for prefixes with **linked** twin pairs (16's attached
   swaps (A2); `18_t1.py`). Not attempted further in round 2. ((★) itself does not need this transfer: Prop. 3.0(b).)
3. **Divisibility (ii) of `ω = hA + Bh`** at twin slots whose own prefix contains a twin pair (needed only when the prefix of a
   stack word has two or more twin pairs; proved `ω = 0` when it has none, Prop. 4.5).
4. **`H_0` non-triviality**: emptiness of the `H_0` span in the degree of `G` (computed at the steps examined). Not attempted
   further in round 2.
5. The translation of Prop. 5.2 from Prop. 6's sign convention to 12's global-numbering exterior signs (a vertex coboundary,
   computed only).

## 8. Status (README format)

*Updated after R18, and after R19.* "Refereed" = passed R18 (with the repairs listed in the REVISION NOTES); "post-referee" = new or
rewritten after R18. *After R19:* the post-referee items marked "R19" below passed one referee pass in R19 (correct; one cosmetic
point, C8); the others are still **not refereed**.

**Proved completely and refereed** (inputs: the relations, (F1), (F1′), (F3), 06 Props. 3.2–3.5, 4.2–4.4, Def./Thm. 6.2, Lemma
5.0, 05 Prop. 3.3, 14 Props. 1.1 (main statement), 3.1, Theorem 9; each step cites them):
* Lemma 2.1 (exactly two linkers; a free linker exists under the pairing identity; all (M2) minuscule stack words).
* Lemmas 2.2–2.6, Theorem 2.8: **L1** — the rightward edge is an exact division for every (M2) one-twin word with a free linker,
  for every free linker; anti-chain; intertwines `G′` with the intertwiner-world edge. (Previously computed only: 14 §3.3, 68/70.)
  (Lemma 2.6's proof: one sentence corrected, C5.)
* Props. 3.3, 3.4 (intertwiner world: first division, leftward division).
* Prop. 3.0(a) ((★) in F1 with `h = −r_cÊ`; the argument is R18's, written out here).
* Prop. 4.1 (dot lemma for multiplicity-free prefixes; 16 Prop. 1.4 "if" in that case); the identity `hg − gh = −g_aζh` and the
  corrected form of 16 Lemma 3.3 (§4; the sentence on when `[h,g] = 0` holds corrected, C7).
* Lemma 5.1 (even clause corrected, C1), Prop. 5.2 (**L4**, assembly, in Prop. 6's sign convention); Prop. 6.1 (`G(∅→∅) ≠ 0`).
* Prop. 4.5 (`ω = 0` for multiplicity-free prefixes; one sentence of the proof corrected, C6).
* Theorem 18.2 (a), (b), (c) (sign of the X side corrected, C2).

**Proved given (★) and (E), refereed in that form** (for `h = h_H`: (★), (E) hold by Prop. 3.0 — in F1 by the refereed part (a),
beyond F1 by the post-referee part (b)):
* Prop. 3.1, Cor. 3.2 (only (★) needed); Prop. 3.6; Lemma 4.2 (a), (b) with `Q̃ = Q + (δQ)·h` (R3); Prop. 4.3; **Theorem 4.4**
  (given also (i), (ii); statement adjusted for R3, C3); Corollary 4.6 (modulo (i) at one slot); Theorem 18.2 (d), (e).

**Proved post-referee** (after R18):
* **Prop. 3.0(b), (c)**: `G(w) = diag(G′⊗1, 1⊗G′)·Γ_H` and (★) for 06 Conjecture H's `h_H`, every (M2) one-twin word;
  **Corollary 3.0′**: 06 Conjecture H for every word in which every colour occurs at most twice. — *R19: correct.*
* Lemma 4.2(c) (`δQ = e` under the pairing identity at `n`; the counterexamples are computed). — *R19: correct.*
* **Corollary 4.6′** (class C: dot lemma with no (Div*), `K = Σ_{j≠b}νγ_jY_j`; R18's argument written out) — *R19: correct* — and
  Theorem 18.2 (c′) (not separately checked); the corrected coverage table (§3.6) (its lists reproduced by R19's classifier).
* The revised Prop. 3.6, Prop. 4.3, Thm. 4.4 (`Q̃ = Q + (δQ)·h`) — *R19: correct.*
* Remark 6.2 (`R^X(∅ → {p})` is exactly the bare move). — **not refereed**.
* Theorem 18.2 (f). — not separately checked (a restatement of Prop. 3.0).

**Proved assuming:** Theorem 18.1 assuming the one-stack homotopies (items 1–3 of §7) — i.e. Theorem 18.1 ⇐ (Div) on the side
of each twin + (Dot), and its non-triviality ⇐ the `H_0`-span emptiness. For the steps with both stack words in {A, C}: proved
(Thm 18.2 (a)–(c′); uses the post-referee Cor. 4.6′, refereed in R19, when a word is in class C). With both in {A, B, C}: proved
given (Div)_X / (Div)_Y in F1, which 19 Theorem 19.1 proves (refereed in R19).

**Verified only by computation** (own scripts, exact over `ℚ`, negative controls in every test):
* L1 ingredients (a)–(f) on all one-twin words of `sl_7 ω_2` (20), `D_6 ω_1` (8), `D_4 ω_3` (4), both linkers each (§2.5).
* Props. 3.3, 3.4 on 6 new words (§3); existence of `H_div` on both sides for 17 words (Computation 3.5); dot lemma with the
  least `μ` and its sharpness for 16 words (Computation 4.2).
* Round 2: `Z = F H^Y_div + H^X_div F = e·h` for 16's Rule D / X′ on 13 words (`zeh.log`, controls `zeh_negctrl.log`); `X_n`
  chain map and `ω = 0` on 11 words (`omega.log`).
* `[h, x_a] = h(x_a − x_m)|_tgt` (`18_hg.py`); the conjugated dot `X_b = x_b + εr[σ_p]` for unlinked prefix pairs and its failure
  for linked ones (`18_t1.py`).
* Post-referee (`F18_*.py`, logs `F18_logs/`): the factorisation and (★) for `h_H` on 43 words (`factor_small.log`); the R3
  counterexamples `21342`, `12132` and the corrected `Q + (δQ)h` (`star.log`); coverage, (H) and `γ_b = 0` (`coverage.log`,
  `coverage_more.log`); the class-C dot lemma on the tree cube, 16 words (`classC.log`); Remark 6.2, 13 words (`prop61.log`).
* R18's independent checks of everything in §§2–6 on new words (`R18_*.py`, `R18_logs/`).

**Failed attempts / corrections.**
* 16 Lemma 3.3 is stated under `[h, g] = 0`, which holds only when `γ_n = 0` (§4; round 1 said "never when needed", corrected
  after R18 C7); corrected identity given.
* After R18: round 1's claim that (★) is known for (M2) (R1); round 2's `Q̃ = Q + e·h` without the pairing identity at `n`
  (R3: false for `21342`); round 3's coverage, which put class C under "modulo (Div*)" (R4); Lemma 5.1's even clause (C1); the
  X-side sign in Theorem 18.2(c) (C2). All repaired as listed in the REVISION NOTES.
* A direct transfer of everything through `G′` by conjugating labelled dots works only for unlinked prefix pairs (§3).
* The second division (3.2): `M mod ζ` contains exchange terms, so no Koszul `E″` exists in the naive form; not resolved.
* A degree proof of the `H_0`-span emptiness covers only some homotopy components (§6).
* Round 3: routes to (Div*) through `Cone(Φ_n)` with prefix-natural homotopies, and the Taylor truncation `J(W♯)`, fail (§3.6).

**Scripts** (`proofs/checks/`, `sage -python`): `18_lib.py` (one stack: `C_L, C_R`, both worlds, `Ψ`, `X`, `κ_z`, `k`, `Y_z`, `G′`,
division), `18_l1.py` (L1, modes word / `case`), `18_l2explore.py` (Props. 3.3, 3.4; `M mod ζ`), `18_l2check.py` + `18_l2_batch.sh`,
`18_l2_batch2.sh` (Computation 3.5), `18_l3check.py` + `18_l3_batch.sh` (Computation 4.2), `18_hg.py` (§4), `18_t1.py` (§3); round 2: `18_zeh.py`, `18_omega.py`, `18_r2_batch.sh` (§4.3); round 3: `18_r3explore.py`, `18_taylor.py`, `18_flat.py`,
`18_coverage.py`, `18_r3_batch.sh`, `18_r3_batch2.sh` (§3.6).
Logs: `checks/18_logs/l1_{A6w2,D6w1,D4w3}.log`, `l2_phi_props.log`, `l2_exist.log`, `l3_exist.log`, `zeh.log`, `zeh_negctrl.log`, `omega.log`, `zeh_F1.log`, `div_F1.log`, `coverage.log`.
Post-referee (fixer): `F18_lib.py` (one stack; 06 Def. 6.2, `h_H`, `Ê`, (★) defect, `Q`, `δQ`, chain-endomorphism test),
`F18_factor.py` (Prop. 3.0), `F18_star.py` (Lemma 4.2(c)), `F18_coverage.py` (§3.6 table, `γ_b`; plain `python3`),
`F18_classC.py` (Cor. 4.6′), `F18_prop61.py` (Remark 6.2); logs `checks/F18_logs/{factor_small,star,coverage,coverage_more,classC,prop61}.log`.
