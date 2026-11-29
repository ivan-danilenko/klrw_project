# 18 — The adjacent gluing maps of the cup brane when every colour occurs at most twice in each stack

## RESUME NOTES (keep at the top; updated after every lemma)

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
natural move. `ζ = ∏_{a∈Same}(x_a − x_m)`, `ζ′ = (−1)^N ζ`. `P = ∏_{y ≠ m} q_{my}`, `Q = ⌊P/ζζ′⌋_{x_m} = e x_m + c_0`.

*Hypothesis (M2):* every colour occurs at most twice in `w`. Then `N ≤ 1`, and every pair of equal colours in `w′` is
a *prefix pair* `(y, b)`, `y < b`, of a colour `≠ c` if `N = 1`.

*Free linker* (14 Def. 3.2, made independent of minuscule-ness): for `N = 1`, `Same = {a}`, a slot `z` with
`a < z < m`, `c(z) ∼ c`, `c(z) ≠ k`, and no slot `y < z`, `y ≠ a`, with `c(y) = c(z)` or `c(y) ∼ c(z)`;
equivalently the bigon of `z` with everything inner to it is `P_z = q_{za}`.

## 1. The theorem and the lemmas (statements)

**Theorem 18.1 (target).** Let every colour occur at most twice in each stack word of an adjacent step
`S_{J′} → S_J` (`J′ = J ⊔ {p}`), with `p` outermost in the left stack of `S_{J′}` and in the right stack of `S_J`.
Then the map `G = λR^X + μR^Y + λH^X + μH^Y` (`R` by exact division with the explicit `k`, `H = μH_div − 1 ⊗ K`,
`λ, μ` the explicit monomials) is an anti-chain map `S_{J′} → S_J` and its component `G(∅ → ∅)` is not
null-homotopic (over the polynomial algebra).

* **(L1) Division.** Under (M2) with `N = 1` and a free linker `z`, `Ψ − d_L k + k d_R ∈ ζ′·Hom(C_L, C_R)`; the
  quotient `R` is an anti-chain map. Cases: no twin (`N = 0`, `R = Ψ`); twin with free linker; twin without
  free linker (no linker at all is excluded by the pairing identity at `a` and `m`; linkers but none free by the pairing
  identity at the linkers as well, Lemma 2.1). **[proved, §2]**
* **(L2) Division homotopy.** `RF + [d_L, H_div] = Q` on `C_L` with an explicit `H_div`. **[partly proved, §3; existence computed]**
* **(L3) Dot lemma.** `[d′, K] = μ c_0` on `C(w′)`. **[proved for multiplicity-free prefixes, §4; for ≤ 1 prefix twin pair modulo (Div*), §4.3; computed otherwise]**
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
  `F` and one of `{α, β, z}`. Left product (`[σ_F]` first): `{A_p,α}` — `α` stays left of `A_p` throughout; `{A_p,β}` —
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

Notation of §2; in addition `h` is any family `C_R → C_L` with (★) `Φ = ζF + hd_L − d_Rh` (for (M2) it exists and is
explicit: PROOFS §2.3 Theorem 13(c),(d), 06 Thm. 6.2 / Rem. 5.3), `Q′ := ⌊P/ζ′⌋_{x_m}`, `ρ′ := P − ζ′Q′ = P|_{x_m=x_a}`,
`ρ := P − ζζ′Q` (central on `C_L`: symmetric in the dots of every colour `≠ c`, and of colour `c` only `x_a`, `x_m` occur,
both central for `1⊗A′`).

**Proposition 3.1 (exact identity) [proved; corrected in round 3].** On `C_L` (all `ζ, ζ′` at the source unless said):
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

**Corollary 3.2 (reformulation of (Div)) [proved; corrected].** There is an `H_div` with `RF + [d_L, H_div] = Q` iff `ρ` has a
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

**Proposition 3.6 (the edge and both one-sided homotopies are one null-homotopy) [proved].** Let `u = u′·n` satisfy (M2), let
`n` have one twin `a` and a free linker, let `h` satisfy (★) at `n`, `Γ = [[ζ, h],[0,1]] : Cone(Φ_n) → C(u)`, `R` the edge of
Theorem 2.8, `Q = Q_n`, `e` its `x_n`-coefficient.
(a) `Q̃ := Γ^{−1}QΓ = Q·id + e·h` (the `h`-term in the block `C_R → C_L`) is a polynomial chain endomorphism of the tree cube
`C(u)` (Lemma 4.2).
(b) For families `H^Y : C_L → C_L`, `H^X : C_R → C_R`, `c : C_R → C_L` of homological degree `+1`, the homotopy
`𝔨 := [[H^X, c],[R, H^Y]]` satisfies `[D, 𝔨] = Q̃` iff
 `RF + [d_L, H^Y] = Q` on `C_L`, `FR + [d_R, H^X] = Q` on `C_R`, and `FH^Y + H^XF + d_Rc + cd_L = e·h`.
(c) Such a `𝔨` provides at once the Y-datum `(R, H^Y)` and the X-datum `(R, H^X)` of 14 Def. 1.0 / Prop. 5.2 for the
normalised bigon `Q` (the passage from `Q` to `e·x_n` is the dot lemma for `c_0`, §4), and it is the `𝔨_n` of Theorem 4.4.
(d) Over `A[ζ^{−1}]`, `𝔮 := Γ𝔨Γ^{−1}` is a null-homotopy of the labelled polynomial `Q` on `Cone(Φ_n)`, and conversely a
null-homotopy `𝔮` of `Q` on `Cone(Φ_n)` gives `[D, Γ^{−1}𝔮Γ] = Q̃`; so **(Div*) ⟺ `Q` is null-homotopic on `Cone(Φ_n)` by a
homotopy `𝔮` (coefficients in `A[ζ^{−1}]`) with `Γ^{−1}𝔮Γ` polynomial and with `C_L → C_R` block `𝔮_{LR}ζ = R`.**
*Proof.* (a) Lemma 4.2 with `δQ = e`. (b) Block multiplication with `D = [[d_R, F],[0, d_L]]`; the block `C_L → C_R` of `[D, 𝔨]` is
`d_LR + Rd_R = 0`. (c) Restriction to the diagonal blocks. (d) `D_ΦΓ = ΓD` (06 Prop. 5.2), so `[D, Γ^{−1}𝔮Γ] = Γ^{−1}[D_Φ, 𝔮]Γ`;
the block `C_L → C_R` of `Γ^{−1}𝔮Γ` is `𝔮_{LR}ζ` (block computation). ∎
*Status of (Div*):* proved nowhere in general; **computed** for 16's data `(R, Rule D, Rule X′, c = 0)` on **every** stack word of
the family F1 below occurring in `sl_4 ω_2 … sl_7 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1` (26 words: (Div)_Y and (Div)_X at every
source, `checks/18_logs/div_F1.log`; `Z = eh`, `zeh_F1.log`) and on the 13 words of §4.3.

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
   16 §3.1 on `C_L`, Rule X (X1–X4, valid there) on `C_R`, and `Z = eh`; a term-by-term proof was **not** completed. Coverage
   (`checks/18_coverage.py`, log `coverage.log`; classes per stack word: A = no twin, multiplicity-free prefix — proved;
   B = family F1; C = no twin, one prefix twin pair — needs (Div*) in F1 at that pair (Cor. 4.6)):

   | case | steps | both stacks A: gluing map **proved** anti-chain | both stacks in A/B/C: proved **modulo (Div*) in F1** |
   |---|---|---|---|
   | `sl_4 ω_2` | 6 | 4 (steps 1–4) | 6 (all) |
   | `sl_5 ω_2` | 12 | 4 | 10 (not steps 0, 11) |
   | `sl_6 ω_2` | 20 | 4 | 12 |
   | `sl_7 ω_2` | 30 | 4 | 12 |
   | `D_4 ω_1`, `D_4 ω_3` | 8 each | 4 each | 6 each |
   | `D_5 ω_1` | 10 | 4 | 6 |

   (Per-step lists in `coverage.log`.) On all of these, (Div*) in F1 is computed exact (above), so the gluing maps there are
   anti-chain maps modulo one computed statement; the "proved" column is 12 Thm. 2.3's range, re-derived (§7 (c)).

## 4. L3: the dot lemma  **[proved for multiplicity-free prefixes; for ≤ 1 prefix twin pair modulo (Div*) (§4.3); 16 Lemma 3.3 corrected and replaced]**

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

**Correction to 16 Lemma 3.3.** Its hypothesis `[h, g] = 0` fails in every case where the lemma is needed. Every term of the
transport row `h` (multiplicity ≤ 2: every forest hangs from the arc `(a_n, n)`) sends the strand of slot `a_n` to slot `n` and
that of `n` to `a_n`; a central linear form `g` on `C(u′)` is symmetric in the dots of each colour `≠ c(n)` (these commute with
the exchanges of the forest pairs) and contains `g_a x_{a_n}`. Hence **`hg − gh = g_a·h·(x_{a_n} − x_n)|_{target} = −g_aζh`**
[proved; computed: `checks/18_hg.py`, `[h, x_a] = h·(x_a − x_m)|_tgt` at all 4 / 16 / 8 non-commuting components of `2312`,
`124321`, `32142`]. In the recursion `g = f − γ_nQ_n` has `g_a = −(x_{a_n}`-coefficient of `f`) (the constant term of `Q_n` contains
`2e_nx_{a_n}`, 14 §4.3 example), which is non-zero whenever `f` involves the colour `c(n)`. *Corrected statement:* with
`ω := hA + Bh`, `ζ(BF_n − F_nA) = −g_aζh − (d_Rω + ωd_L)`; so if `ω` is divisible by `ζ`, `κ_n := −ζ^{−1}ω` solves
`d_Rκ_n + κ_nd_L = BF_n − F_nA + g_a h`, i.e. the block equation of the recursion **up to `g_a h`**. The block equation of
16 §3.0 is `d_Rκ_n + κ_nd_L = BF_n − F_nA − γ_n(F_nH^Y_{n,div} + H^X_{n,div}F_n)`; 16's computations (106/106) with
`κ_n = −ζ^{−1}ω` therefore say that `γ_n(F_nH^Y_{n,div} + H^X_{n,div}F_n) = −g_a h` in those cases — an identity between the
division homotopies and the transport row which is **not proved** (it is needed to make the recursion a proof). *Round 2:* §4.3
derives this identity as `F H^Y_div + H^X_div F = e·h` and proves the recursion (Theorem 4.4) given it.

**Computation 4.2 (dot lemma and the criterion of 16 Prop. 1.4, complete ansatz) [computed].** `checks/18_l3check.py` (own
implementation: abstract renormalised bigons `Q_j = ⌊P_j/ζ_jζ′_j⌋`, triangular expansion `c_0 = Σγ_jQ_j`, least `μ`; then
`[d′, K] = μc_0·id` on all of `C(w′)`, `K` over all homogeneous elements of the degree; negative controls `μ/v` for every variable
`v | μ`), log `checks/18_logs/l3_exist.log`, the 16 words of Computation 3.5 except `5645324`: **solvable with the predicted `μ` at
16/16**, unsolvable with `μ/v` at **18/18** controls (the 8 words with `μ ≠ 1`). Among them the four words whose prefix has a twin
pair (`324123`, `321423`, `213243`, `564534`), where Prop. 4.1 does not apply; e.g. `324123`: `μ = r_2²t_21t_24`,
`213243`: `μ = r_2²t_21u_2`, `1234654`: `μ = u_1t_21t_32`. (For the multiplicity-free prefixes `μ = 1` occurs often: `c_0` is then
already a polynomial combination of the `P_j`.)

### 4.3 Round 2: the recursion through a twin slot is a transfer through `Γ`  **[proved, given (i), (ii) below]**

Setting: `u = u′·n` satisfies (M2), `N_n = 1` (twin `a`), `h` satisfies (★) at the slot `n`, and `Γ := [[ζ, h],[0, 1]]`
(blocks indexed by `C_R`, `C_L`; source block first), the chain map `Cone(Φ_n) → C(u)` of 06 Prop. 5.2: `D_ΦΓ = ΓD` with
`D_Φ = [[d_R, Φ_n],[0, d_L]]`, `D = [[d_R, F_n],[0, d_L]]` (first-then; `d_L = 1⊗d′`, `d_R = −d′⊗1`, `d′` the tree formula of `u′`).
Over `A[ζ^{−1}]`, `Γ^{−1} = [[ζ^{−1}, −ζ^{−1}h],[0, 1]]`.

**Lemma 4.2 (conjugated dots) [proved].** Let `f` be a polynomial in `x_n`, `x_a` and in symmetric functions of the dots of each
other colour of `u′` (labelled, at the source). Then `f` is a chain endomorphism of `Cone(Φ_n)`, and
`Γ^{−1}fΓ = f·id + δf·h` (the second term in the block `C_R → C_L`), `δf := ζ^{−1}(f − f^τ)`, `f^τ` = `f` with `x_a ↔ x_n`. Hence
`Γ^{−1}fΓ` is a polynomial chain endomorphism of `C(u)`. In particular `X_n := x_n − h`, `X_a := x_a + h` and
`Q̃ := Q + e·h` (`Q = Q_n`, `e` its `x_n`-coefficient) are chain endomorphisms of the tree cube `C(u)`, and `[h, x_a] = −ζh`.
*Proof.* `f` commutes with `d_L`, `d_R` (`x_n` a spectator, `x_a` the only dot of colour `c(n)` of `u′`, symmetric functions central)
and with `Φ_n` (labelled dots slide through `𝒟`, 06 Prop. 3.3). Block computation: `LL = f`, `RR = ζ^{−1}fζ = f`,
`RL = ζ^{−1}(fh − hf)`. Every term of `h` (multiplicity ≤ 2: the exchange `(a n)` with forests of pairs of colours `≠ c(n)` hanging
from it, all pure exchanges, no crossing of two strands of one colour) carries the strand of slot `a` to slot `n` and that of `n` to
`a`, and permutes the strands of every other colour among themselves; dots slide along strands through crossings of different
colours and `W` ((R2)), symmetric functions through crossings of one colour. So `hf = f^τ h` (`f` at the target pulled back), and
`fh − hf = (f − f^τ)h`, with `f − f^τ` divisible by `ζ = x_a − x_n`. Chain map: `[D, Γ^{−1}fΓ] = Γ^{−1}[D_Φ, f]Γ = 0` (over
`A[ζ^{−1}]`, hence over `A` by injectivity). `δx_n = −1`, `δx_a = 1`; `Q = e(x_n + 2x_a) + s` with `s` symmetric (14 §4.3, and
`Q = ⌊P/ζζ′⌋` with `P = r_c²S(x_n)`, `S` cubic: quotient `−r_c²(s_3x_n + 2s_3x_a + s_2)`), so `δQ = e`. ∎
Checked: `X_n = x_n − h` is a chain map at every source, `x_n + h` fails at 8–64 sources (`checks/18_omega.py`, log `omega.log`,
11 words incl. `324123`, `213243`, `564534`, `5645324`, `12346543`); `[h, x_a] = h(x_a − x_m)|_tgt` (`18_hg.py`).

**Proposition 4.3 (the one-stack data of a twin slot, packaged) [proved].** With `𝔯 := R` in the block `C_L → C_R` and
`𝔥 := diag(H^X, H^Y)`: `[D, 𝔯 + 𝔥] = [[FR + [d_R, H^X], Z],[0, RF + [d_L, H^Y]]]`, `Z := FH^Y + H^XF`. Hence **(Div)_X ∧ (Div)_Y ∧
`Z = e·h` ⟺ `Q̃ = [D, 𝔯 + 𝔥]`.** *Proof.* Block multiplication; `d_LR + Rd_R = 0` (Theorem 2.8). ∎
(The consistency `d_R(Z − eh) − (Z − eh)d_L = 0` follows from (Div) on both sides, (★) and Lemma 4.2; so `Z = eh` is the statement
that a certain cycle vanishes.)

**Theorem 4.4 (recursion through a twin slot) [proved, given (i), (ii)].** Let `f` be a central linear form on `C(u)`,
`γ_n` its coefficient for `Q_n` (so `g := f − γ_nQ_n` contains no `x_n`; `g` is central on `C(u′)`), and `K_g` with `[d′, K_g] = g` on
`C(u′)`; `A := 1⊗K_g`, `B := K_g⊗1`. Assume
 (i) a homotopy `𝔨_n` on `C(u)` with `[D, 𝔨_n] = Q̃` (e.g. `𝔨_n = 𝔯 + 𝔥` as in Prop. 4.3), and
 (ii) `ω := hA + Bh` is divisible by `ζ`.
Then `K_f := γ_n𝔨_n + [[−B, −ζ^{−1}ω],[0, A]]` is polynomial and `[D, K_f] = f·id` on `C(u)`.
*Proof.* `𝔨_g := diag(−B, A)` satisfies `[D_Φ, 𝔨_g] = g` on `Cone(Φ_n)` (diagonal blocks: `[d_L, A] = g`, `[d_R, −B] = g`;
block `C_R → C_L`: `Φ_nA − BΦ_n = 0`, naturality 06 Prop. 4.2). The conjugate `Γ^{−1}𝔨_gΓ` has the blocks `−B`, `A`, `0` and
`ζ^{−1}(−Bh − hA)` (block computation), so it is the second summand of `K_f`, polynomial by (ii), and
`[D, Γ^{−1}𝔨_gΓ] = Γ^{−1}gΓ = g + δg·h` (Lemma 4.2). By (i) and Lemma 4.2, `[D, γ_n𝔨_n] = γ_nQ̃ = γ_nQ + γ_nδQ·h`. Sum:
`f + δf·h = f`, since `f` is symmetric in `x_a, x_n` (`δf = 0`) and `δ` is linear. ∎

So **16's recursion (16 §3.0, `16_dotrec.py`, 106/106) is exactly Theorem 4.4** with `𝔨_n = 𝔯 + diag(H^X_div, H^Y_div)` (Rule D,
Rule X′); its 2-cell `κ_n = −ζ^{−1}(hA + Bh)` is the `C_R → C_L` block of the transferred natural homotopy, and the defect
`g_a h` of §4 is cancelled by `γ_nδQ·h` **because** `Z = eh` (`g_a = δg = −γ_nδQ = −γ_ne`). The identity asked for is therefore
`F H^Y_div + H^X_div F = e·h`, i.e. (by Prop. 4.3) that Rule D and Rule X′ together form a triangular null-homotopy of `Q̃`.
*Computed* (`checks/18_zeh.py`, log `checks/18_logs/zeh.log`; 16's Rule D, Rule X′, 11's `h`, at every source of `C_R`):
`Z = e·h` exactly (scalar 1) on `2312`, `124321` and the 11 new words `32412`, `32142`, `324123`, `321423` (D_4 ω_3), `2132`,
`213243`, `5645`, `564534`, `5645324` (sl_7 ω_2), `1234654`, `12346543` (D_6 ω_1) — five of them with a prefix twin pair;
negative controls (`H^X_div` with the opposite sign, or `0`): fail at 16 of 16 sources on `324123`, `213243`, `564534`
(`zeh_negctrl.log`).

**Proposition 4.5 ((ii) for a multiplicity-free prefix) [proved].** If `u′` is multiplicity-free and `K_g = Σ_jc_jY_j` with
scalars `c_j` (Prop. 4.1), then `ω = 0` exactly.
*Proof.* `h = −r_cÊ`, `Ê(I) = ε_a(I∖n)[(a n)]_{I→(I∖n)∪a}` (`a ∉ I`; no forests: `u′` has no pair). For `j ∉ I ∪ {a}`, the
products `Ê(I)·Y_j((I∖n)∪a)` and `Y_j(I)·Ê(I∪j)` (`Y_j` transported without sign change on `C_R`, as in 16) are the same
bracket: the only candidate doubly inverted pairs are `{j, β′}` (inverted by the raise of `j` iff `a < j`, never by `Ê` after it
since `β′` has gone to the far left) and `{j, α′}` (inverted by `Ê` iff `a < j`, never by the raise before it, `α′` being at the
far right) — none. Signs: `ε_a(I′)ε_j(I′∪a) = −ε_j(I′)ε_a(I′∪j)` (`I′ = I∖n`; the exponents differ by `[a>j] + [j>a] = 1`). So
`hY_j = −Y_jh` termwise; for `j ∈ I`, `j = a` or `a ∈ I` both products vanish. ∎ Checked: `hA + Bh = 0`, `hA − Bh ≠ 0` (2–32
sources) for every `j` of the multiplicity-free prefixes of `2312`, `32412`, `32142`, `2132`, `5645`, `1234654`; with a prefix pair
`(y, b)` the identity can fail for `j = b` (`213243`, `564534`: 8 sources; `5645324`: 16) — there `K_g` is not Koszul at `b` anyway.

**Corollary 4.6 (L3 for prefixes with at most one twin pair) [proved modulo (i) at one slot].** Let `w′` satisfy (M2) and the
pairing identity, with at most one twin pair `(y, b)`. Then the dot lemma `[d′, K] = μc_0` holds on `C(w′)` (least `μ` of 16
Prop. 1.4) **provided (i) holds at the slot `b` for the word `w_{≤b}`**. *Proof.* Recursion from the top slot of `w′` down: slots
without twin are the case `N_n = 0` (`F_n = Φ_n`, `Γ = id`, `𝔨_n = Ψ_n` in the block `C_L → C_R`, `Ψ_nΦ_n = Φ_nΨ_n = P_n = Q_n`,
`h = 0`); the slot `b` is Theorem 4.4 with (ii) from Prop. 4.5 (`w_{<b}` is multiplicity-free, `K_g` Koszul by Prop. 4.1); below
`b`, Prop. 4.1. The coefficients are those of the triangular expansion, polynomial after multiplication by `μ`. ∎
With two or more twin pairs, (ii) at the upper twin slots is open (computed exact by 16 in all its cases).

## 5. L4: assembly  **[proved, in the sign convention of PROOFS Prop. 6]**

Write the envelopes as `S_J = X_J ⊠ C(K′·p)` and `S_{J′} = C(J·p) ⊠ Y_{K′}` with `d(x⊗y) = (−1)^{|y|}d_1x⊗y + x⊗d_2y`
(PROOFS Prop. 6; `|·|` = homological degree = number of elements up). Then `a = C_L(J·p) ⊠ Y`, `b′ = C_R(J·p) ⊠ Y`,
`b″ = X ⊠ C_L(K′·p)`, `c = X ⊠ C_R(K′·p)`; `b′` and `b″` have the same strands, and since `d_R = −d_J ⊗ 1` on `C_R(J·p)` (05 Prop. 3.3)
the differentials differ exactly in the sign of the `d_J`-part: `ι := (−1)^{|U∩J|}·id` satisfies `d_{b′}ι = ιd_{b″}` (this is
R14_15's `ι`, found there by propagation).

**Lemma 5.1 (tensor extension) [proved].** For a map `T` of the right factor, `1⊗T` (no sign) satisfies
`[d, 1⊗T] = 1⊗[d_2, T]` (`[d,X] = dX + Xd` for odd `T`, `dX − Xd` for even `T`); for a map `T` of odd homological degree of
the left factor, `T̃ := (−1)^{|U_Y|}T⊗1` satisfies `[d, T̃] = [d_1,T]⊗1` (no sign; an even map), and for even `T` the map `T⊗1`
(no sign) satisfies `dT̃ − T̃d = (d_1T − Td_1)⊗1`. *Proof.* Far-apart diagrams commute ((R1)); the `d_1`-components carry
`(−1)^{|U_Y|}`, which is unchanged by a left-factor map and changes by `−1` under an odd right-factor map; in each case the
`d_2`-terms cancel or vanish by this sign, and the `d_1`-terms combine as stated. ∎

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

**Proposition 6.1 [proved].** `G(∅ → ∅) = ±λ·R^X(∅ → {p}) ⊗ 1`, and in the klrw basis `R^X(∅ → {p})` is the bare move of `p`
(coefficient 1) plus terms of the bijection `(a p)`. Hence `G(∅ → ∅) ≠ 0`.
*Proof.* At `∅` only `G_AB` has a component `∅ → ∅`. If `N_X = 0`, `R^X = Ψ` is the bare move. If `N_X = 1`: `d_L(∅) = 0`, so
`ζ′R(∅) = Ψ(∅) + kd_R(∅) = ζ′Ψ^ψ(∅) − r_cX(∅) − r_cκ_z(∅)d_R({z,p})` (Lemma 2.2); `Ψ^ψ(∅)` is the bare move (only `p` moves; unique
reduced word, PROOFS Lemma 1), while `X(∅)` and `κ_z(∅)d_R({z,p} → {p})` (no prefix pair has `b = z`, so only the move of `z`)
have the bijection `(a p)`. Distinct bijections give linearly independent basis elements (F1). ∎

*Not null-homotopic.* By 12 §0's criterion it suffices that the `H_0`-span `Σ_{|w′|=1}e_∅Ae_{w′}d_J(w′,∅)` in the degree of `G`
is empty; this was found at every step examined (R09_12: all steps of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `sl_8 ω_1`; 16 §3.5:
`H_0` test positive at all 64 steps of six cases) [computed]. A degree proof (the `ε_{k W}`- and `ε_{cc′}`-components of the
homotopy degree; e.g. a homotopy component `∅ → {j}` with `c(j) = k_L`, `j ∈ J`, needs a `u_{k_L}` in `λ`) covers only some `j`;
the general emptiness is **not proved**. No new two-stack run was made here (memory: 10–30 GB per 1024-vertex envelope, 16 RESUME
NOTES; a parallel agent computes).

## 7. What is proved: the theorem with its exact hypotheses

**Theorem 18.2 [proved].** Let `S_{J′} → S_J` be an adjacent step of a cup brane with tree-formula envelopes (sign convention
of PROOFS Prop. 6), `p` outermost in the left stack `J·p` of `S_{J′}` and in the right stack `K′·p` of `S_J`, and let every colour
occur at most twice in both stack words.
(a) *Edges.* On each side the rightward edge `R` exists by exact division: `R = Ψ` if `p` has no twin, `R = ζ′^{−1}(Ψ − d_Lk + kd_R)`
with 14's `k` for any free linker if it has one; a free linker exists whenever the pairing identity holds at the twin, at `p`
and at the linkers, in particular for every minuscule stack word in this range (`sl_n ω_2`, `ω_{n−2}`, the vector
representation of `so_{2n}`, all of `D_4`, and the (M2) stacks of other minuscule posets). `R` is an anti-chain map
`C_L → C_R` and `(1⊗G′)R = R_Φ(G′⊗1)` (Theorem 2.8, Lemma 2.1).
(b) *Assembly.* For any one-stack homotopies `H^X` (on `C_R(J·p)`, `F^XR^X + [d_R,H^X] = αx_p`) and `H^Y` (on `C_L(K′·p)`,
`R^YF^Y + [d_L,H^Y] = βx_p`), `α, β ≠ 0`, the map `G` of Prop. 5.2 is an anti-chain map `S_{J′} → S_J` and `G(∅→∅) ≠ 0` (Prop. 6.1).
(c) *Homotopies, proved cases.* If `p` has no twin on a side and the prefix of that stack word is multiplicity-free, the
homotopy of that side is the Koszul one: `H = −1⊗K` (`H_div = 0`, Prop. 4.1, least `μ` explicit). If both sides are of this
kind, (a)–(c) give the whole gluing component (this is 12 Thm. 2.3 re-derived; the new content is (a) and (b)).
(e) *Dot lemma through one twin slot (round 2).* If the prefix of a stack word has at most one twin pair `(y, b)`, the dot lemma
holds on it provided the packaged one-stack statement (i) of Theorem 4.4 — a null-homotopy of `Q̃ = Q + e·h` on `C(w_{≤b})`
with block `C_L → C_R` equal to `R` (Prop. 4.3) — holds at `b` (Corollary 4.6). In general, the recursion of 16 is a proof
(Theorem 4.4) at every twin slot where (i) and the divisibility (ii) hold.
(d) *Homotopies, partial.* For a side with a twin, the identity `ζζ′RF = P − [d_L, W♯]` holds (Prop. 3.1, corrected), (Div) is equivalent to a
congruence for a null-homotopy of the central remainder `ρ` (Cor. 3.2), and in the intertwiner prefix world the first of the two
divisions (3.1) is exact with an explicit Koszul homotopy (Prop. 3.3), as is the leftward division (Prop. 3.4).

**Not proved** (exact list of what remains for Theorem 18.1; updated in round 2):
1. **(Div*)** (Prop. 3.6) at every twin slot `n` used (the top slot `p` of each stack word, and the outer slots of the prefix twin pairs): a
   null-homotopy `𝔨_n` of `Q̃_n = Q_n + e_nh_n` on `C(w_{≤n})` whose block `C_L → C_R` is the edge `R_n` of Theorem 2.8. This is
   (Div)_Y ∧ (Div)_X ∧ (`F H^Y_div + H^X_div F = e·h`) (Prop. 4.3). What is proved of it: Prop. 3.1, Cor. 3.2, Props. 3.3, 3.4 (the
   first division and the leftward division in the intertwiner world), Prop. 3.6 (reformulations). Open: the second division
   (3.2) (`M mod ζ` has exchange terms), and the compatibility `Z = eh` (a cycle that must vanish); routes through `Cone(Φ_n)`
   with prefix-natural homotopies are obstructed (§3.6). Smallest open case: family F1 (one twin pair in all), e.g. `2132`, `2312`. Computed: (Div) on both sides (complete ansatz, 17 words),
   `Z = eh` for 16's Rule D / X′ (13 words), and 16's 106/106.
2. **Transfer intertwiner → tree world** for prefixes with **linked** twin pairs (16's attached swaps (A2); `18_t1.py`). Not
   attempted further in round 2.
3. **Divisibility (ii) of `ω = hA + Bh`** at twin slots whose own prefix contains a twin pair (needed only when the prefix of a
   stack word has two or more twin pairs; proved `ω = 0` when it has none, Prop. 4.5).
4. **`H_0` non-triviality**: emptiness of the `H_0` span in the degree of `G` (computed at the steps examined). Not attempted
   further in round 2.
5. The translation of Prop. 5.2 from Prop. 6's sign convention to 12's global-numbering exterior signs (a vertex coboundary,
   computed only).

## 8. Status (README format)

**Proved completely** (inputs: the relations, (F1), (F1′), (F3), 06 Props. 3.2–3.5, 4.2–4.4, Def./Thm. 6.2, Lemma 5.0, 05 Prop. 3.3,
14 Props. 1.1 (main statement), 3.1, Theorem 9; each step cites them):
* Lemma 2.1 (exactly two linkers; a free linker exists under the pairing identity; all (M2) minuscule stack words).
* Lemmas 2.2–2.6, Theorem 2.8: **L1** — the rightward edge is an exact division for every (M2) one-twin word with a free linker,
  for every free linker; anti-chain; intertwines `G′` with the intertwiner-world edge. (Previously computed only: 14 §3.3, 68/70.)
* Prop. 3.1, Cor. 3.2 (exact identity, reformulation of (Div)); Props. 3.3, 3.4 (intertwiner world: first division, leftward
  division).
* Prop. 4.1 (dot lemma for multiplicity-free prefixes; 16 Prop. 1.4 "if" in that case); the identity `hg − gh = −g_aζh` and the
  corrected form of 16 Lemma 3.3 (§4).
* Lemma 5.1, Prop. 5.2 (**L4**, assembly, in Prop. 6's sign convention); Prop. 6.1 (`G(∅→∅) ≠ 0`).
* Round 2: Lemma 4.2 (conjugated dots `Γ^{−1}fΓ = f + δf·h`; `X_n = x_n − h`, `Q̃ = Q + eh` are chain maps of the tree cube),
  Prop. 4.3 (packaging), **Theorem 4.4** (the recursion through a twin slot is the transfer of the natural homotopy through `Γ`;
  16 Lemma 3.3 corrected and replaced), Prop. 4.5 (`ω = 0` for multiplicity-free prefixes), Corollary 4.6 (L3 for prefixes with
  at most one twin pair, modulo (Div*) at one slot).
* Theorem 18.2 (§7). Round 3: Proposition 3.6; Prop. 3.1 corrected (erratum).

**Proved assuming:** Theorem 18.1 assuming the one-stack homotopies (items 1–3 of §7) — i.e. Theorem 18.1 ⇐ (Div) on both sides
+ (Dot), and its non-triviality ⇐ the `H_0`-span emptiness.

**Verified only by computation** (own scripts, exact over `ℚ`, negative controls in every test):
* L1 ingredients (a)–(f) on all one-twin words of `sl_7 ω_2` (20), `D_6 ω_1` (8), `D_4 ω_3` (4), both linkers each (§2.5).
* Props. 3.3, 3.4 on 6 new words (§3); existence of `H_div` on both sides for 17 words (Computation 3.5); dot lemma with the
  least `μ` and its sharpness for 16 words (Computation 4.2).
* Round 2: `Z = F H^Y_div + H^X_div F = e·h` for 16's Rule D / X′ on 13 words (`zeh.log`, controls `zeh_negctrl.log`); `X_n`
  chain map and `ω = 0` on 11 words (`omega.log`).
* `[h, x_a] = h(x_a − x_m)|_tgt` (`18_hg.py`); the conjugated dot `X_b = x_b + εr[σ_p]` for unlinked prefix pairs and its failure
  for linked ones (`18_t1.py`).

**Failed attempts / corrections.**
* 16 Lemma 3.3 is stated under `[h, g] = 0`, which never holds when the lemma is needed (§4); corrected identity given.
* A direct transfer of everything through `G′` by conjugating labelled dots works only for unlinked prefix pairs (§3).
* The second division (3.2): `M mod ζ` contains exchange terms, so no Koszul `E″` exists in the naive form; not resolved.
* A degree proof of the `H_0`-span emptiness covers only some homotopy components (§6).
* Round 3: routes to (Div*) through `Cone(Φ_n)` with prefix-natural homotopies, and the Taylor truncation `J(W♯)`, fail (§3.6).

**Scripts** (`proofs/checks/`, `sage -python`): `18_lib.py` (one stack: `C_L, C_R`, both worlds, `Ψ`, `X`, `κ_z`, `k`, `Y_z`, `G′`,
division), `18_l1.py` (L1, modes word / `case`), `18_l2explore.py` (Props. 3.3, 3.4; `M mod ζ`), `18_l2check.py` + `18_l2_batch.sh`,
`18_l2_batch2.sh` (Computation 3.5), `18_l3check.py` + `18_l3_batch.sh` (Computation 4.2), `18_hg.py` (§4), `18_t1.py` (§3); round 2: `18_zeh.py`, `18_omega.py`, `18_r2_batch.sh` (§4.3); round 3: `18_r3explore.py`, `18_taylor.py`, `18_flat.py`,
`18_coverage.py`, `18_r3_batch.sh`, `18_r3_batch2.sh` (§3.6).
Logs: `checks/18_logs/l1_{A6w2,D6w1,D4w3}.log`, `l2_phi_props.log`, `l2_exist.log`, `l3_exist.log`, `zeh.log`, `zeh_negctrl.log`, `omega.log`, `zeh_F1.log`, `div_F1.log`, `coverage.log`.
