# R19 — Referee report on `19_div_star_F1.md` and on the post-referee additions of `18_gluing_mult2.md`

## REVIEW NOTES (keep at the top; updated after every statement)

* 2026-11-29, **report complete.** Read: README_FOR_PROVERS, PROOFS §§1–2, 19 (all), 18 (revised, all), 06 §§1–7.2,
  16 §§0–3.2′, R18, 11 (all statements on Conjecture H). Own scripts `checks/R19_*.py`, logs `checks/R19_logs/`.
  Only the algebra primitives of `06_lib` are used (states, dot variables, tree differential `Setup.d`, klrw basis braid
  `term_element`, bracket `bracket`/`Dlab`, `Phi`); nothing of `19_*`, `18_*`, `F18_*`, `16_*` is imported. Comparisons with
  `06_lib.G_formula_row` / `step_formula_row` are sanity checks of my own implementations.
* **19, Theorem 19.1 (a)–(e):** re-derived by hand (all of §§1–6), with the case lists of §§4–6 rebuilt from the
  presence tables; computed in the KLRW algebra on **15 new words** (`assembled_new.log`) and in my own symbolic proof
  model with generic symbols and spectators adjacent to the linkers (`model_W.log`, `model_y0.log`): exact, complete
  case list (79 cells = the text's 31 + 31 + 15 + Z.11/Z.12). No error.
* **Lemma 2.3, Lemma 2.5** directly in the algebra on 5 new words (`dict.log`): exact; dropped bigon factors fail.
* **Rule X′ = Rule X in F1: proved** (my bracket computation, §B.1 item 13) and computed with my own σ on 18 words
  (`sigma.log`, incl. 4 words violating (H)(ii)); σ(d) = εdε and σ(R) = εRε exact; controls fail. No counterexample exists
  under (H).
* **(H) is stronger than needed:** (H)(ii) for z′ is never used; the theorem holds exactly on 4 words violating it
  (`violate.log`, `violate2.log`). (H)(i) is needed (three linkers: (b), (c) fail in every state, (d) in five of eight); (iii) is needed for
  the rules to be defined.
* **Theorem 19.3:** coverage table reproduced exactly by my classifier on 17 cases (`coverage.log`); 26 sample steps
  printed with every hypothesis (`coverage_sample.log`): all hypotheses met, classes correct.
* **18 Prop. 3.0(a), (b), (c), Cor. 3.0′, Lemma 4.2(c), Prop. 3.6, Thm 4.4, Cor. 4.6′:** re-derived by hand, correct.
  Prop. 3.0(b) and (★) for h_H exact on 8 new random (M2) words (`prop30.log`); Conjecture H at every twin slot of 6 (M2)
  words with up to 3 twin slots (`conjH.log`). Consistent with 11 (all counterexamples to H have a colour ≥ 4 times).
* **Verdict: no fatal error, no repairable error; 8 cosmetic points (C1–C8), 3 strengthenings (S1–S3).**

---

## A. Summary verdict

**19 is correct.** I re-derived every statement marked [proved] by hand and tested every one of them with my own
code on words the author did not use, with negative controls.

* **Theorem 19.1 (the main result): correct as written.**
  * The bracket calculus, the dictionary, the weight table and the spectator lemma are right.
  * The case lists of §§4–6 are complete. I rebuilt them from the presence tables of Rule D and Rule X, and again with
    a symbolic model that derives every contribution from label positions. The model gives exactly the text's cells,
    with exactly the text's contributions.
  * Every division by ζ is justified. The only divisions are by ζ_I, which is invertible in the central localisation
    A[ζ^{−2}], into which A injects. No polynomial division of a coefficient is ever needed.
* **Theorem 19.2: correct.**
* **Theorem 19.3: correct, modulo 18's results.** Every hypothesis of every cited result holds at every step of the
  table, and the classes A, B, C are assigned correctly. The coverage table agrees exactly with my own classifier.
* **Rule X′ = Rule X in F1 can be proved.** 19 lists it as "verified only by computation". I give a short proof in the
  bracket calculus (§B.1, item 13), and it is confirmed with my own implementation of σ.
* **The hypothesis (H) can be weakened.** Its clause (ii) for the outer linker z′ is never used. The theorem is exact on
  words where z′ is not free, or has the red colour, or where only the outer linker is free. Clauses (i) and (iii) are
  needed.

**The post-referee additions of 18 are correct.**
* **Prop. 3.0(a), (b), (c): correct.** I re-derived the factorisation `G(u) = diag(G′⊗1, 1⊗G′)·Γ_H` step by step: the
  inversion list, the coefficient bookkeeping, the three-case edge identity, the subtree summation, and triangular
  injectivity. It holds exactly on 8 new words.
* **Cor. 3.0′: correct.** It is consistent with 11: every known counterexample to Conjecture H has a colour at least four
  times. I checked (★) for my own h_H at every twin slot of six (M2) words with two or three twin slots.
* **Also correct:** the reformulated `Q̃ = Q + (δQ)·h` (Lemma 4.2, Prop. 3.6, Thm 4.4), and Cor. 4.6′ (class C needs no
  (Div*)).

## B. Statement-by-statement verdicts

### B.1 `19_div_star_F1.md`

1. **Lemma 1.1 — correct as written.** (i) `A_n − A_a = 2`. (ii) For a linker `w`, `N_w = 0` and `A_w ≥ 1` give
   `A_w = 1` and `c(w) ≠ k`. (iii) `δ_{c,k} + A_a = 1`. The consequences listed in §1.2 follow. `c(z) ≁ c(z′)` holds in
   any simply-laced tree: two neighbours of `c` are never adjacent.
2. **Def. 1.2, (L0)–(L4) and the two displayed consequences — correct** (hand; `R19_basic.py`, `basic.log`;
   `δQ = e` included).
3. **Lemma 2.1 — correct.**
   * (a) Pairs inverted in both factors are exactly those with `ord_s = ord_{s″} ≠ ord_{s′}`.
   * (b) Induction with one-letter reduced words, using φ at c–c letters.
   * (c) 06 Prop. 3.3.
4. **Lemma 2.2 (localisation) — correct.**
   * `ζ²` commutes with every generator. A crossing of a c-strand with a non-c strand does not change which c-strand
     is "first". The two-c crossing uses 06 Lemma 1.1 on a symmetric polynomial.
   * `ζ²` is a non-zero-divisor by (F1′), so A injects into the central localisation.
   * `ζ_I^{−1} = ζ_Iζ^{−2}` slides through brackets with the stated pull-back.
   * This is the only "division" used in §§2–6. **Every division is justified**: the final identities are identities
     in `A`, proved in an algebra into which `A` injects.
5. **Lemma 2.3 — correct.**
   * (a) No pair is available on `C_L`. The moves of `j < n` cross no c-strand: `n` sits at `±n`, outside `(−j, j)`.
   * (b) The configurations at `I ∈ C_R` with target in `C_L` are the mover `n`, and the movers `j ∈ {z, z′}` with
     `F = {(a,n)}`. I rederived the sign `κ = ε_a(V)ε_j(V+a) = σ_{aj}` (with `a < j`) and the bracket of the term (no c–c
     crossing).
   * (c) `ε(I,{(a,n)}) = ε_a(V) = −ε_a(I)`.
   * Direct KLRW check on 5 new words (`dict.log`): (a), (b) exact; `−c_j` fails.
6. **Prop. 2.4 (= Thm 19.1(a)) — correct.** I redid every case: `z ∈ I`; `j = z`; `j ∉ {a}` (with the sub-cases
   `j = y₀`, `j = z′`, `j > z`); and `j = a`. Weights and signs agree, including `ε^R_a(I+z+n) = ε_a(I)` and the
   anti-chain argument.
   * Exact on 15 new words in the KLRW algebra; dropping `R₁` makes the division fail.
   * **Strengthening S1:** the proof never uses (H)(i)–(iii) beyond the freeness of `z`. With `λ` replaced by the divided
     difference `δP_a = (P_a(x_n) − P_a(x_a))/ζ′` the closed form holds for every F1 word with a free linker. Computed
     on 5 words: one or three linkers, `deg P_a = 2`, inner linker not free (`edge_general.log`).
7. **Lemma 2.5 (dictionary) — correct.**
   * I redid the six insertion-sort words: the position of the α–β letter, which of α, β is on its left, and which
     letters of `D_1D_2` undo an inversion. The bigon factors are as stated.
   * Direct KLRW check, all six rows, every source of 5 new words, including `ℓ₀ = y₀` and 9 strands (`dict.log`).
     Dropping the factor fails wherever it is `≠ 1`.
8. **§2.6 (Rule D, Rule X in bracket form) — correct.** The bracket forms are 16's tables composed with the dictionary.
   `q_4^{(Z,Z′)}` and `q_3^{(Z,Z′)}` are as stated.
9. **Table W — correct** in every row I recomputed by hand from positions:
   * W1–W16;
   * V1–V6, V10–V15;
   * Z1–Z6 (the rows used in the identities of item 11).
   The rest is covered by the symbolic model (item 11), which recomputes every product from positions.
10. **Lemma 2.7 (spectators) — correct.** I checked the signs, `(−1)^{[j>s]} + (−1)^{[s>j]} = 0`, and (S2).
    * (S2) holds for `j = y₀`: `L_{y₀}` moves only within `(−y₀, y₀)`, while α and β sit at `±a, ±n`.
    * (S2) holds for `j > z` of colour adjacent to `c(z)`: the end orders of `{j, z}` differ in both compositions.
    * Far commutation applies: the two paths end in the same labelled state for each bracket of the term's dictionary
      form, and that form, including its bigon factors, depends only on `A, Z, Z′`.
    * The four "commuting pairs" with active movers are right.
    * The X side has none; there every such product is listed.
    * My model includes three spectators with non-trivial bigons with a linker: `j1 ∈ (z, z′)` adjacent to `c(z)`, and
      `j2, j3 > z′` adjacent to `c(z′)`, `c(z)`. All cancel. (C2 is a wording point.)
11. **§§4–6, the local identities and their completeness — correct and complete.**
    * *By hand:* 42 component identities, including the derivation of every contribution (weight, sign, pull-back):
      * Y000 (2), Y001 (6), Y011 target `I+a−z` (2), Y100 (4), Y101 diag (2), Y110, Y111 `[1]`;
      * X000 (2), X001 (5), X010 `[1]`, X100 `[x]`, X101 target `I−z′+z` (2);
      * Z000 (4), Z001 (4), Z010 `T_a`, Z.11 (2), Z.12 (2).
      Also (L0)–(L4).
    * *Completeness, by hand:* for each of the 8 states and each equation I listed the terms present at `I` and at each
      `I−j`, `j ∈ I ∩ {a,z,z′}`, and all products ret / L.T / T.L / RF / FR / Z.1–Z.12. Every list in the text is complete,
      and no target is missing.
    * *Completeness, by computation:* `R19_model.py` is a generic F1 configuration in the bracket calculus, with
      `ℓ₀ = W` and `ℓ₀ = y₀` and with the three spectators above. All maps are in bracket form, products are computed from
      positions, and Q is obtained by Euclidean division. It records every (equation, state, target, bijection) cell
      with a non-spectator contribution: **79 cells = Y 31 + X 31 + Z 17**. These are exactly the text's cells, the Z.11
      and Z.12 cells included. Each cell has exactly the text's contributions. All identities hold with generic symbols
      at all 64 resp. 128 sources. Flipping each of D1–D4, X1–X4, or dropping R₁, fails.
    * The text's count of 98 = 11 basic + 31 + 31 + 15 + 10 is consistent with this.
12. **Theorem 19.1 (b)–(e) — correct.**
    * (e) is block multiplication; I redid all four blocks.
    * Exact in the KLRW algebra at every vertex of 15 new words (`assembled_new.log`):
      * sl_7 ω_3: `32453`, `45634`, `324563`, `456324`, `3214563`, `4563214`;
      * sl_9 ω_2: `786547`, `213456782`;
      * E_7 ω_7: `7654234`, `76542314`;
      * D_8 ω_1: `123456786`, `123456876` (9 strands; `ℓ₀ = y₀`);
      * non-minuscule words satisfying (H): `63243`, `632453` (A_6 r3), and `234153` (D_5 r1, `ℓ₀ = y₀`).
    * My `R`, Rule D and Rule X are read from 16's tables (klrw basis braids). My `h` is checked equal to the block of
      06 Def. 6.2.
    * Every control fails at every word: each of D1–D4, X1–X4 flipped; `R₁` dropped; `(δQ)h` dropped. X3 and X4
      flips are invisible in (d), as predicted by Z.11 and Z.12.
13. **Rule X′ = Rule X (§1.4; "verified only by computation", §9) — true, and provable in a few lines. Strengthening S2.**
    * *σ on brackets.* σ = mirror∘transpose with sign −1 per same-colour crossing sends `ψ ↦ ψ′`, `φ ↦ −φ′` (from
      06 Lemma 2.1(a)). Hence `σ([τ]_{I→J}) = (−1)^{#cc(τ)}[τ]_{J^c→I^c}`, with coefficients relabelled by `τ` and
      `#cc = 1` exactly for B_3, B_4.
    * *Vertex signs.* With `ε(J) = (−1)^{Σ_{i∈J}(m−i+N_i)}` (R16), `ε(I′)ε(I′+s)ε_s((I′+s)^c) = ε_s(I′)`. This sign is
      forced up to a global sign by the δ₀ components, which connect the cube.
    * *Comparison per state.* At `I′ ∈ C_R`, Rule X′ is: σ(D1) (`Y_a`, for every `A=0`), σ(D4) (`[x], Y_a`), σ(D2)
      (`Y_z`) and σ(D3) (`[x], Y_z`). These are read at the complemented state.
      * The `[x]` coefficients agree with X3 and X4 exactly.
      * The `[1]` coefficients agree in every state: the differences are `e/λ ± r²tζ^{−1}(q′_n − q′_a) = 0`, and the
        same with `(q, t′)` and `(e/t, λ)`, by (L2) and (L4).
    * So Rule X′ = Rule X at every source of every F1 word satisfying (H). There is no counterexample to find.
    * *Computed* with my own σ in the KLRW algebra on 18 words, 4 of them violating (H)(ii) (`sigma.log`):
      `σ(d) = εdε` (0 components differ), `σ(R) = εRε`, Rule X′ = Rule X at every source. Controls (no same-colour sign;
      no ε) fail.
14. **(H) as a hypothesis — stronger than needed. Strengthening S3; not an error.**
    * (H)(ii) for z′ is never used: z′ is never raised, and no weight contains a pair {z′, ℓ} with ℓ not moved by the
      other factor.
    * Exact anyway (`violate.log`, `violate2.log`):
      * `42132`, `21432` (A_4 r2): z′ not free;
      * `12342` (D_4 **r4**): `c(z′) = k`;
      * `42312` (A_4 r2): the inner linker is not free, so z > z′. Here the text's sign bookkeeping, which assumes
        `z < z′`, would have to be redone. Computed only.
    * *Violating (i):* `21342` (D_4 r2), three free linkers, P quartic, Q quadratic, `δQ ≠ e`.
      * (a) holds, since 18 Thm 2.8 needs only a free linker.
      * (b) and (c) fail in every one of the 8 states, (d) in 5 of them, with z′ = 3 and with z′ = 4: 1–8 failing
      components per state.
    * *Violating (iii):* `12342` (D_4 r2). `P_a` is quadratic, λ is undefined, and Rule D, Rule X are not defined.
      Only (a) survives, in the form S1.
    * So (i) and (iii) are genuinely needed for 16's rules; (ii) is needed only for `z`.
15. **Theorem 19.2 — correct.**
    * `[d_L, 1⊗K] = μc_0` and `[d_R, K⊗1] = −μc_0` (`d_R = −d′⊗1`).
    * `c_0 = −r²(2s₃x_a + s₂)` is a central linear form on the multiplicity-free `u′`.
    * 18 Prop. 4.1 applies (pairing identity at every slot of `u′`). The data are `(μR, H)` (18 C8).
16. **Theorem 19.3 — correct, modulo the cited results of 18 (refereed in R18) and 14 Prop. 1.1.**
    * Classes and hypotheses: my classifier `R19_coverage.py` on 17 cases (`coverage.log`) reproduces every "applies"
      list and every "both in {A, C}" list of the §7 table.
    * At every class-B word it checks: the pairing identity at every slot of both stack words, and (H).
    * At every class-C word it checks:
      * (H) for `w_{≤b}`, and `w_{<b}` multiplicity-free (so 18 Prop. 3.0(a), (c) give (★) and (E) at b, and 18 Prop. 4.5
        gives (ii));
      * `γ_b = 0`, by my own symbolic top-down expansion;
      * no twin above b.
    * Sample of 26 steps printed with classes and data (`coverage_sample.log`):
      * sl_5 ω_2 steps 1, 2, 3, 6, 9, 10, 11;
      * sl_6 ω_3 steps 8, 9, 12, 17, 20, 21, 22;
      * D_5 ω_5 steps 8–12 (class B with `ℓ₀ = y₀` on both sides at step 9);
      * D_6 ω_1 steps 3, 4, 5, 8, 9;
      * sl_7 ω_3 steps 25, 27 (C/C).
    * Every class is correctly assigned. Every hypothesis of 18 Prop. 4.1, Thm 4.4, Prop. 4.5, Cor. 4.6, Prop. 5.2
      (`p` is the last letter of both stack words; `α, β ≠ 0`) and Prop. 6.1 (free linker) is met. The steps outside
      A/B/C (sl_5 ω_2 step 11, sl_6 ω_3 step 22, D_5 ω_5 step 12, D_6 ω_1 step 9) are correctly excluded.
    * *Remark on class C:* since `γ_b = 0`, Cor. 4.6's hypothesis (i) enters only through `γ_b𝔨_b = 0`. The route via
      Cor. 4.6′ is the honest one; the text's Remark says so.
    * I did not rerun a two-stack assembly. R18 did, at 6 steps.
17. **§7 coverage table, §8, §9 — correct.** (C6 is on the description of `19_local.py`.)

### B.2 Post-referee additions of `18_gluing_mult2.md`

1. **Prop. 3.0(a) — correct.** `ε(I,{m̂}) = ε_a(I∖m)`. In F1 the intertwiner differential is `[[d_R, Φ],[0, d_L]]`, and the
   `C_R → C_L` block of 06 Thm 6.2 is (★). Computed on the 15 words of §B.1 item 12 (`h_E = h_G`).
2. **Prop. 3.0(b) — correct.**
   * Step 0, the blocks of G, is right: `m` is the largest slot, and the brackets of `F ⊆ 𝔓′` fix the strands of `a, m`.
   * Step 1: `𝔓′(I_{F′}) = 𝔓′(I)∖F′`; `ε_p` is the same at `I` and `I_{F′}`.
   * Step 2: I recomputed the twelve inversion conditions. Exactly `{A_p,A_q}` (p < q), `{A_p,β}` (p linked to the root)
     and `{B_p,B_q}` (q < p) are counted. (C8 is a wording point in `{B_p, α}`.)
   * Step 3: the link graph is a forest. Hanging trees in `F̂` are the rooted subtrees of `Λ₀`.
   * Step 4: the sign `θ_{m̂}θ_Tθ_{F′}`, the factor bookkeeping, and the edge identity in its three cases (i)–(iii) are
     right. The induction `S(v) = ∏_u(V_uS(u) + W_u∏Q) = ∏Q` is right.
   * Step 5: `E` is a chain map (06 Thm 6.2 for `w′` and 06 Prop. 4.2, in the right orientation). The `<_c`-triangular
     cancellation is right.
   * *Computed* (`R19_prop30.py`, own 06 Def. 6.2 and own h_H from the text of Def. 3.0(ii); `prop30.log`) on 8 new
     random (M2) words, at every source: all three blocks of `G = E·Γ_H` and (★) for h_H are exact.
     * The words are `3125312`, `2453423`, `32513421` (A_5), `4231213`, `1325352` (D_5), `54324263` (E_6), and
       `61463545`, `32436426` (D_6, the latter with a tree of 3 pairs).
     * They include two children of the root, and grandchildren in both orientations (ii) and (iii).
     * My h_H equals 06's `step_formula_row`.
     * Controls fail at 8–48 sources: −r_cÊ alone, and forest signs flipped.
3. **Prop. 3.0(c) — correct.** The coefficients are scalars. No two strands of one colour cross (α, β and A_p, B_p stay on
   their sides of W).
4. **Cor. 3.0′ — correct (given Prop. 3.0(b)), and consistent with 11.**
   * At `N = 0`, Conjecture H's chains are empty, so `h = 0`; (★) reads `Φ_m = F_m = X_m`.
   * At `N = 1` it is Prop. 3.0(b). `N ≥ 2` is excluded by (M2).
   * The product formula follows by induction, since `G(w_{≤k}) = diag(G(w_{<k})⊗1, 1⊗G(w_{<k}))` at a slot without twin.
   * Conjecture H in 06 §7.2 for `s = 1` is h_H. In (M2) its condition 1 is vacuous, its condition 2 is "tree", and
     β is the bracket.
   * *Against 11:* 11 refutes H for `122122` (A_2 r1), `211211` (r2) and the 8 cycle-free A_2 words of §2.1. Each of
     them has a colour at least 4 times. 11 found H valid on all 491 classes of length ≤ 6 otherwise, and 06 §7.2 on 168
     words. No (M2) counterexample is known, and none can exist by Cor. 3.0′.
   * *Computed* (`R19_conjH.py`, `conjH.log`): (★) with my h_H at every twin slot, and `Φ_k = F_k` at slots without twin,
     for `4231213` (D_5 r3; 3 twin slots, the upper two with prefix pairs), `3243642` (D_6 r6), `1213243` (A_4 r1),
     `21321` (A_3 r2), `3456345` (E_6 r4) and `4512345` (A_5 r3). All exact.
5. **Lemma 4.2(c) — correct.** With `N_n = 1` the pairing identity gives three strands with linear bigons, so P is
   `r²·cubic`. Hence `δQ = e`. The 21342 example is confirmed (`violate.log`: `δQ ≠ e`).
6. **Lemma 4.2(a), (b), Prop. 3.6 (revised), Prop. 4.3 — correct.** I redid the block computation
   `Γ^{−1}fΓ = f + ζ^{−1}(f − f^τ)h` (`hf = f^τh` by (E)). The block equations of 3.6(b) carry the `d_Rc + cd_L` terms.
7. **Thm 4.4 (revised) — correct.** `[D, K_f] = f + (γ_nδQ + δg)·h = f + δf·h = f`. This needs `γ_n` scalar and `f`
   symmetric, which the statement now says. The `Γ`-conjugate of `diag(−B, A)` has the block `−ζ^{−1}ω`.
8. **Cor. 4.6′ — correct.**
   * (a) A slot `j > b` adjacent to `c(b)` would have `A_j ≥ 2`, so no remainder ever contains `x_y, x_b`.
   * (b) I also checked directly that `diag(−B, A)` satisfies `[D_b, ·] = μg`, using (★) at b, `ω = 0` and `δg = 0`:
     `ζ(FA − BF) = −h[d_L, A] − [d_R, B]h = μ(g − g^τ)h = 0`. The levels above b and the closed form (sign bookkeeping
     on `C_R`) are right.

## C. Errors

**Fatal:** none. **Repairable:** none.

**Cosmetic.**
* **C1 (19 §1.2, (H)(ii)).** The clause for z′ is never used, and the theorem is exact without it (S3). Suggest stating
  (ii) for z only, keeping `z < z′` (or noting that `z > z′` is computed only, `42312`). Then Theorem 19.1 visibly
  covers non-minuscule words with a non-free outer linker.
* **C2 (19 Lemma 2.7 (S1)).** "with the same coefficient" should read "with the same coefficient up to its Koszul sign
  `ε_s`". The coefficient of T at `I−j` differs by `(−1)^{[j>s]}`; the proof treats the signs separately.
* **C3 (19 §1.4, §9).** "Rule X′ = Rule X verified only by computation" can be upgraded to proved, with the argument of
  §B.1 item 13. That argument is about 10 lines in §2.6's notation and uses R16's closed vertex sign, which the δ₀
  components force.
* **C4 (19 Prop. 2.4).** Optionally record S1: the edge in closed form for every F1 word with a free linker, with `λ`
  replaced by `δP_a`.
* **C5 (19 REVISION NOTES, second bullet).** "one bracket of the exchange (a b)" mixes the notations of Thm 19.1
  (`(a, n)`) and class C (`(y, b)`). It should read "(y b) at the twin slot b", i.e. 19's `(a n)` for the word `w_{≤b}`.
* **C6 (19 §§3, 8).** `19_local.py` re-adds the contributions *as transcribed from the text*. It checks the arithmetic,
  not the derivation of the contributions, which `19_engine.py` checks. The description "the 98 local identities
  symbolically" should say so. (My `R19_model.py` derives the contributions independently; see §D.)
* **C7 (19 Thm 19.3, class C bullet).** It cites 18 Cor. 4.6 with hypothesis (i) from Thm 19.1(e). Since `γ_b = 0`,
  (i) is used only through the vanishing summand `γ_b𝔨_b`. The cleaner citation is Cor. 4.6′, now in the Remark; the
  statement could say "(or 18 Cor. 4.6′)".
* **C8 (18 Prop. 3.0(b), Step 2).** "{B_p, α}: would need a < a_p < m < b_p" should read "inverted in the first factor iff
  `a_p < m < b_p`: never (`b_p < m`)".

**Strengthenings found (not errors):**
* **S1:** Prop. 2.4 holds for every F1 word with a free linker, with `δP_a` in place of `λ`.
* **S2:** Rule X′ = Rule X is provable in F1.
* **S3:** (H)(ii) for z′ is superfluous.

## D. Independent tests

All exact. Every script was written for this report: `proofs/checks/R19_*.py`, logs in `proofs/checks/R19_logs/`.

| claim | script / log | words (all new w.r.t. 19's lists unless noted) | result | controls |
|---|---|---|---|---|
| 19.1 (a)–(e) in the KLRW algebra; h = 06 Def 6.2 block | `R19_assembled.py`, `R19_batch_assembled.sh` / `assembled_new.log` | the 15 words of §B.1 item 12 (sl_7 ω_3 ×6, sl_9 ω_2 ×2, E_7 ω_7 ×2, D_8 ω_1 ×2 with 9 strands, non-minuscule ×3) | exact at every vertex | D1–D4, X1–X4 flipped, R₁ dropped, (δQ)h dropped: fail at every word |
| own proof model (bracket calculus, generic symbols, spectators adjacent to linkers); completeness of the case list | `R19_model.py` / `model_W.log`, `model_y0.log` | generic F1, `ℓ₀ = W` (64 sources) and `ℓ₀ = y₀` (128) | (Div)_Y, (Div)_X, Z = eh exact; 79 cells = the text's | all term flips, R₁ dropped: fail |
| (L0)–(L4), consequences, δQ = e | `R19_basic.py` / `basic.log` | symbolic | OK | wrong form of Q fails |
| Lemma 2.3 (a), (b); Lemma 2.5 (all six rows) | `R19_dict.py` / `dict.log` | `3214563`, `76542314`, `234153`, `632453`, `123456876` | exact | −c_j; bigon factor dropped: fail |
| Prop. 2.4 beyond (H) (S1) | `R19_edge_general.py` / `edge_general.log` | `12342` D_4 r2, `21342` D_4 r2, `42312`, `123452` D_5 r2, `1231` A_3 r1 | exact | R^ψ alone fails |
| (H)-violating words | `R19_violate.py` / `violate.log`, `violate2.log` | (ii) violated: `42132`, `21432`, `42312`, `12342` (r4); (i) violated: `21342`; (iii) violated: `12342` (r2) | (ii): 19.1 exact; (i): (b)–(d) fail in every state; (iii): rules undefined | — |
| Rule X′ = Rule X; σ(d) = εdε; σ(R) = εRε | `R19_sigma.py`, `R19_batch_sigma.sh` / `sigma.log` | 18 words (13 of the 15 above, `2132`, 4 (ii)-violating words); `21342` aborted (no z′ with three linkers; rules undefined) | equal at every source | no same-colour sign; no ε: fail |
| coverage, classes, hypotheses of Thm 19.3 | `R19_coverage.py`, `R19_words.py` / `coverage.log`, `coverage_sample.log` | 17 cases, all steps; 26 sample steps verbose | = 19 §7 table; all hypotheses hold | — |
| 18 Prop. 3.0(b), (★) for h_H | `R19_prop30.py`, `R19_batch_prop30.sh` / `prop30.log` | the 8 random (M2) words of §B.2 item 2 | exact | −r_cÊ only; forest signs flipped: fail |
| 18 Cor. 3.0′ (Conjecture H at every twin slot) | `R19_conjH.py` / `conjH.log` | `4231213`, `3243642`, `1213243`, `21321`, `3456345`, `4512345` | exact | (via R19_prop30 controls) |

Not done:
* No new two-stack assembly run. R18 ran six; the steps here have envelopes above 1000 vertices or repeat R18's.
* No search outside F1 for Rule X ≠ Rule X′. They are known to differ there: 16 §3.2, interlaced X words.

## E. For the agent building on 19 and 18

* **Theorem 19.1:** use it freely, for every F1 word with (H). In fact (H)(i), (iii) and "z free" suffice, by
  computation (S3).
* **Rule X′ = Rule X in F1:** a proof is available (§B.1 item 13).
* **Theorem 19.3:** it holds for the steps listed in its table, modulo the refereed results of 18.
* **Class C:** prefer the citation via 18 Cor. 4.6′.
* **18 Prop. 3.0(b) / Cor. 3.0′:** correct. So (★) is available at every (M2) twin slot with h_H, and 06 Conjecture H
  holds for multiplicity ≤ 2. Everything in 18 marked "given (★)" therefore holds for h_H in all of (M2). The remaining
  open piece beyond F1 is (Div*) itself at B2 and X slots.
