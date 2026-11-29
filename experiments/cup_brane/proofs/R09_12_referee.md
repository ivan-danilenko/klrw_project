# R09–12 — Referee report on the [proved] statements of `09`, `10`, `12` (gluing maps of the cup brane)

## REVIEW NOTES (keep up to date)

* 2026-11-29. Report complete. The `D_6 ω_1` run of `R09_h0.py` was stopped without result (§E); it affects no verdict.
* Read: `README_FOR_PROVERS.md`, `PROOFS.md` §§1–2½, 3 (gluing rows), `GLUING.md`, `09`, `10`, `12`, the cited
  parts of `05` (§§1–3), `06` (§§1–4).
* My scripts (`proofs/checks/`): `R09_degrees.py`, `R09_signs71.py`, `R09_rule21.py`, `R09_prop82.py`,
  `R09_paramrank.py`, `R09_h0.py`, `R09_rule81.py`. Logs: `proofs/checks/R09_logs/` (reruns of the authors'
  scripts are the `rerun_*.log` files). `12_lib.py` is used only for posets, tree-formula envelopes and
  basis braids; the maps, signs, coefficients and checks are my own code, written from the text.
* Nothing outside `R09_*` / `R09_logs/` / this file was written.

---

## A. Summary verdict

* **12 Theorem 2.3 is proved** (the closed gluing formula when `c(p)` occurs once and both blocks are
  multiplicity-free), with one wrong citation inside the proof (step (a)), repaired by citing 09 Prop. 8.2. I
  redid the proof line by line, and my own implementation of Rule 2.1 from the text passes direct composition
  at every Theorem-2.3 step of five cases the authors did not use (`D_6 ω_1`, `D_7 ω_1`, `sl_8 ω_1`, `sl_8 ω_2`, and
  `sl_7 ω_2` at all 1024 vertices instead of 12 samples); negative controls are detected. **12 Lemma 1.1 and the
  `H_0` criterion are correct**, with cosmetic gaps.
* **09 Theorem 7.1(b), second half, and (d) are false as written: a sign error.** With the declared conventions
  (tree-formula envelopes, product sign of `PROOFS.md` Prop. 6) the map `σ·1_X ⊠ ρ^Y` (`σ = (−1)^{hdeg}`) is
  **not** an anti-chain map `b' → c`, and `G = λσρ^X + μσρ^Y + G_BB` is never an anti-chain map (for `μ ≠ 0` and
  `K' ≠ ∅`), whatever `G_BB` is. The correct sign on the `ρ^Y` piece is `(−1)^{|U_X|}`, i.e. `σ·(−1)^{|U_Y|}`
  (exactly 12's `ext_sign`). Confirmed by computation on `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_1`. Repairable; nothing
  downstream breaks, because 12 Thm. 2.3 re-proves 09 Cor. 11.2 with the right signs. 09 Thm. 7.1(a), (b) first
  half, (c) are correct.
* **09 Cor. 11.2** inherits the sign error and its sign recipe is not a definite statement ("global signs fixed
  by trying"); as "Rule 11.1 with the signs of 12 Rule 2.1 is a gluing component" it is proved — by 12 Thm. 2.3.
  Its coverage list (repeated in `PROOFS.md`, `GLUING.md`) understates `sl_5 ω_2`: four steps, not one.
* **Boundary tests of Rule 2.1:** with a repeated colour in a block (`c(p)` once) it passes at all 28 steps I
  tried (`D_6 ω_6`, `sl_7 ω_3`, sampled) — I could not break 12 Conj. 6.1 there; with the moving colour repeated it
  fails, as it must. The `H_0` test of 12 is, at every step I examined, a pure degree statement (no homotopy
  component out of `∅` exists), i.e. it reduces to `G(∅→∅) ≠ 0`.
* **09 Prop. 2.2 is correct** (one short-cut in the independence argument, one implicit hypothesis). Its degree
  identity holds on all 263 adjacent steps of nine tree-formula cases (248 of them in seven cases beyond the
  dumps, incl. `E_6 ω_1`, `E_6 ω_6`, `E_7 ω_7`).
* **09 Prop. 8.2 is correct and complete**; 2048 identities checked (repeated colours, red strand of a repeated
  colour, `D_4`), 0 failures; negative control 152 failures.
* **10 Prop. 5.3 is correct**; the rank computation is not needed (the independence holds for every
  simply-laced type by a leaf-peeling argument); "integer" should read "scalar".
* **Counts:** 09 Thm. 2.1 is **47** steps, not 48; 09 Obs. 8.4 is **37 of 41**, not 34 of 38 (so §8.3's 38/38 is
  41/41); 09's "Not done" list is stale (the dump-free builder exists, `D_5 ω_1` passes); 10 Rule 8.1 is **34/34**
  on the final data (both 31 and 32 are stale); **Xout5 fails** at `D_4 ω_1` steps 1, 7 and `D_4 ω_3` steps 1, 7
  — 10 §9's "equally good" is wrong, and §7.5 misses step 1. Three rows of 12 §4 reproduce exactly.

---

## B. Verdict per statement

### B.1 `09_gluing_structure.md`

**Prop. 2.2 (monomial part of the coefficient rule).** *Correct, with two repairable gaps.*
I checked every line. `deg λ − deg μ = (deg m^Y_p + deg ρ^Y) − (deg m^X_p + deg ρ^X)` is right (component
`v → w` of degree `Δ(w) − Δ(v)`; `m^X_p : b'_0 → a_0`, `m^Y_p : c_0 → b''_0`, terms of the envelope differentials
by 05 Lemma 3.2(β)). `ρ^X` and `m^X_p` cross exactly the strands of `X ∪ {W_L}`, once each (01 Lemma 1 /
PROOFS Lemma 1), so the sum is `2κ_X`. The computation `2κ_X − deg e_X = (A + δ − 2N)(2q + δ_c)` is right, and
`A + δ − 2N = ⟨μ_J, α_c^∨⟩ = 1` because `μ_J` and `μ_J − α_c` are weights of a minuscule representation (the
elements of `J` of colour equal or adjacent to `c` are comparable with `p`, hence below it). The dual identity for
`Y` is right (equivalently `⟨μ_{J'}, α_c^∨⟩ = −1`).
Gaps: (1) *Independence of the parameter degrees.* "`t_{cc'}` and `t_{c'c}` are separated by `δ_c`, `δ_{c'}`" is
not an argument: the `δ`-equations `Σ_{c'∼c} b_{cc'} = 0` with `b_{c'c} = −b_{cc'}` have non-zero solutions on a
graph with a cycle. The proof needs that the Dynkin diagram is a forest (peel leaves), exactly as in `PROOFS.md`
Cor. 3.1. Repair: cite Cor. 3.1's argument. (2) *Choice of vertices.* The proof assumes `λρ^X` and `μρ^Y` occur at
the four vertices `a_0, b'_0, b''_0, c_0` with the same states of the other elements. If they occur at
unrelated vertices one needs that `Δ_J(U) − Δ_{J'}(U)` does not depend on the states of `X` and `Y`. That is true
(05 Lemma 3.2, case 1 and (α): the block differentials act identically on `a` and `b''`, resp. `b'` and `c`), and I
verified it numerically (below), but it should be said. Also: the statement uses tree-formula (or at least
cone-form) envelopes, through "`m^X_p` is a term of `d`"; say so. Cosmetic: if `λ, μ` are monomials then `κ = 1`;
"`κ ∈ ℚ`" only makes sense for scalar multiples of monomials.
*Tested* (`R09_degrees.py`, logs `R09_logs/degrees.log`, `degrees_A7w1_D4w1.log`): `deg ρ^X + deg m^X_p − deg e_X =
deg ρ^Y + deg m^Y_p − deg e_Y = deg(x_p)` with klrw's grading, plus vertex independence at random vertices, at
**all adjacent steps** of `D_6 ω_1` (12), `D_5 ω_5` (20), `sl_6 ω_3` (30), `sl_7 ω_2` (30), `E_6 ω_1` (36),
`E_6 ω_6` (36), `E_7 ω_7` (84), `sl_8 ω_1` (7), `D_4 ω_1` (8): 263/263. Negative control (drop `r_c^{2N}` from
`e`): fails at every step with `N_X + N_Y > 0` (`degrees_negctrl.log`).

**Thm. 7.1(a)** `F^X = m^X_p`, `F^Y = m^Y_p`. *Correct* (05 Lemma 3.2: kind (γ) needs a pair `(a, p)`; none).
Cosmetic: as cube maps they carry the Prop. 6 sign, `F^X = (−1)^{|U_Y|} m^X_p`.

**Thm. 7.1(b)** *First half correct and complete; second half wrong (sign).*
Naturality of `ρ^X`, `ρ^Y`: the proof is right (every braid move of `p` past a crossing of the block has `p` as an
outer strand, the other outer strand has colour `≠ c`, so no bad triple; dots slide). `σρ^X ⊠ 1_Y : a → b''`
is an anti-chain map: right (on `a` and `b''` both block differentials carry the same Prop. 6 signs). **But
`σ 1_X ⊠ ρ^Y : b' → c` is not an anti-chain map.** On `b'` (`p ∈ U` in the left stack of `S_{J'}`) the `Y`-terms
of `d` are `x ⊗ d_Y y`; on `c` (`p ∈ U`, the outermost slot of the right stack of `S_J`) the right-stack
differential with mover `j ∈ K'` has the extra sign of `p > j` (05 Lemma 3.2(α): "the sign is the opposite
one"). The `X`-terms have the same sign on both. So `1 ⊠ ρ^Y` commutes with `d_X` and *anti*-commutes with
`d_Y`, and multiplying by `σ` does not make it anti-chain. The vertex twist that works is `(−1)^{|U_X|}`.
*Computed* (`R09_signs71.py`, `R09_logs/signs71.log`): with `σ = (−1)^{|U|}` the block `b' → c` of `d f + f d` is
non-zero at 6/8, 6/8, 4/8, 4/8 sources of the four unique-colour steps of `sl_4 ω_2`, at 28, 28, 24, 24 of 32
sources of the unique-colour steps of `D_4 ω_1`, and at 7/8, 6/8, 4/8 sources of the three steps of `sl_5 ω_1` with
`K' ≠ ∅`; with `(−1)^{|U_X|}` it vanishes at
every unique-colour step; `σρ^X` passes at every unique-colour step.

**Thm. 7.1(c)** `m^X_p ρ^X = P_X e`, `ρ^Y m^Y_p = P_Y e`. *Correct and complete* (05 Lemma 1.3; its three
hypotheses hold as stated; exactly one factor by the minuscule identity with `N = 0`, including `p` = minimum,
`P_X = u_k x_p`). *Tested* (`R09_degrees.py`): 41/41 unique-colour steps of `D_6 ω_1` (4), `D_5 ω_5` (4), `sl_6 ω_3` (12),
`sl_7 ω_2` (10), `sl_8 ω_1` (7, with `p` the minimum and the maximum), `D_4 ω_1` (4).

**Thm. 7.1(d)** *Wrong as written (inherits the sign error); correct after the repair.* The block bookkeeping
`F^X G_AB + G_BC F^Y + dG_BB + G_BBd = 0` is right. With `G_AB = λσρ^X`, `G_BC = μσρ^Y` one gets at `U ∈ b'`
`F^XG_AB + G_BCF^Y = −σ(U)[(−1)^{|U_Y|}λP_X − μP_Y]`: the relative sign of the two bigons depends on `|U_Y|`, so the
`x_p`-terms cannot cancel at all vertices, and the block `b' → c` is not anti-chain anyway (b). *Computed*
(`signs71.log`, `sl_4 ω_2`, `λ = μ = 1`): `R = ±(P_X − P_Y)` at the sources with `|U_Y|` even, `R = ±(P_X + P_Y)` at those
with `|U_Y|` odd. *Repair:* take `G_BC = −μ(−1)^{|U_X|}ρ^Y` (an anti-chain map by (b) repaired); then
`F^XG_AB + G_BCF^Y = (−1)^{|U_X|}(λP_X − μP_Y)` (constant relative sign), and the rest of (d) holds with
`dG_BB + G_BBd = −(−1)^{|U_X|}(λP_X − μP_Y)`. Further imprecisions in (d):
"multiplication operators on the cube `b`" must carry this vertex twist (the identity matrix `b' → b''` is
neither a chain nor an anti-chain map); the formula `λt_{c(y_-),c}x_{y_-}` is to be read as 0 when `p` is the
minimum; "any null-homotopies `H_∓` of `x_{y_∓}`" exist only after multiplying by suitable monomials (the
dot lemma) — the statement is conditional and should say so.

**Prop. 8.2 (intertwiner cube = Koszul complex).** *Correct and complete.* For `i ≠ j` no pair is inverted by both
factors (only `{i, j}` could be, and it is inverted by exactly one factor, the one of the larger slot); for
`i = j` every pair is inverted twice, product rule 06 Prop. 3.5 gives `P_j e`; the operator identity
`d_Φh_j + h_jd_Φ = P_j` follows from `ι_R(g_i)ε_R(g_j) + ε_R(g_j)ι_R(g_i) = δ_{ij}` and the fact that labelled
polynomials commute with all `𝒟` (06 Prop. 3.3). *Tested* (`R09_prop82.py`, own intertwiner products on
`alg.py`; `R09_logs/prop82.log`): `Φ_iΨ_j = Ψ_jΦ_i`, `Φ_jΨ_j = Ψ_jΦ_j = P_je` at every vertex of `12121` (A_2, red 1),
`1121` (red 1, colour 1 three times, red of that colour), `2122` (red 2), `21322` (A_3, red 2), `123421` (D_4, red 1),
`12112`: 2048 identities, 0 failures; with `ψ` instead of `φ` 152 of 320 fail (`prop82_negctrl.log`).
Cosmetic: "`(j ∉ I∖j)`" is vacuous; write `Ψ_j(I) : e_{I∖j} → e_I` for `j ∈ I`.

**Cor. 11.2.** *Correct after repair; as written its sign content is undefined and its proof uses the false
7.1(d).* Rule 11.1 fixes signs by "the vertex sign twist that makes each piece anti-chain resp. `[d,H]` diagonal
and a global sign per piece fixed by trying", so the corollary says "for some choice of signs"; the proof
invokes 7.1(d) (sign error) and "the signs being those of the Koszul complex" without computing them. The
mathematical content (chains unique and well defined; `P_{y_i} = Q(y_i, y_{i+1})` resp. `u_kx_{y_s}` by the
minuscule identity; telescoping; `x_p`-cancellation from `λe_X = μe_Y`) is right — I rechecked the telescoping
coefficient by coefficient. *Repair:* replace the sign recipe by 12 Rule 2.1 and the proof by 12 Thm. 2.3. The
coverage list (all `ω_1`; `sl_4 ω_2` steps 2–4; `D_4 ω_1` steps 3–5; `sl_5 ω_2` `S_3 → S_2`) is **incomplete**: in
`sl_5 ω_2` four of the six unique-colour steps have multiplicity-free blocks — `S_3→S_2` (`J = {p1,p3}`, `p5`),
`S_5→S_2` (`J = {p1,p3}`, `p2`), `S_6→S_3` (`J = {p1,p3,p5}`, `p2`), `S_6→S_5` (`J = {p1,p2,p3}`, `p5`); only `S_4→S_1`
and `S_8→S_7` are outside (my enumeration, `R09_logs/thm23_coverage.log`; consistent with 09 §11's own "4 of the 6
… the 2 failures being exactly the steps outside Corollary 11.2"). The same list is repeated in 09 Status,
`PROOFS.md` §2½ and `GLUING.md` §5. Other cases with data or runs: `D_4 ω_3`, `D_5 ω_1`, `sl_6 ω_2`, `sl_7 ω_2` have 4
each; `sl_6 ω_3`, `D_5 ω_5` none.

**Also listed as proved in 09's Status: Obs. 1.1, 1.2 and the Massey equation (6.1).** Correct (1.2 is 05
Prop. 3.3 for the outermost slot, with the Prop. 6 sign `(−1)^{|U_Y|}` on `F^X`; (6.1) is the twisted-complex
equation).

### B.2 `10_gluing_normal_form.md`

**Prop. 5.3 (degree principle).** *Correct.* The proof (deg of a term = deg m + deg x^α + deg β; injectivity of
`m ↦ deg m` from the rank) is complete. Remarks: (1) the rank computation is not needed — the parameter degrees
are independent for every simply-laced type by the leaf-peeling argument of `PROOFS.md` Cor. 3.1 (σ_c isolates
`r_c`, `ε_{cW}` isolates `u_c`, the `ε_{cc'}`, `δ_c` equations on a forest kill the `t`'s); (2) "every coefficient
is an **integer** times the unique monomial": over base ℚ it is a rational multiple; integrality is an
observation on the computed maps, not part of the proposition. *Tested* (`R09_paramrank.py`,
`R09_logs/paramrank.log`, own script on klrw's grading): rank = number of parameters (10, 14, 14, 14, 18, 18, 18,
18 for the eight cases of 10, and 22, 22, 26 for `D_6 ω_1`, `E_6 ω_1`, `E_7 ω_7`).
*(Outside the list, for the record:* 10 §10 also marks "dots are unavoidable, independently of the basis" as
proved. The argument needs in addition that the `r⁰`-part of every representative is dot-free — only dotted
`r⁰`-terms can feed dotted `r¹`-coordinates under a change of basis; dot-free terms only produce dot-free
braid-relation defects. This holds at the steps listed, but it is not stated.)

### B.3 `12_gluing_formula.md`

**Lemma 1.1 (exterior sign calculus).** *Correct; cosmetic gaps.* The "iff" presupposes `d_{J'}² = 0 = d_J²`;
"`Td_{J'} + d_JT`" must be read as composition of operators with coefficients multiplied in the order of
application (first-then). The proof is right: `ι_R(g_s)` and `ι_L(a)` commute (I checked the sign
`ι_R(ξ)m = (−1)^{|m|+1}ι_L(ξ)m` both ways), `ι_R(g_s)(a ∧ m) = a ∧ ι_R(g_s)m`, and `(ι_L(a)T̃)² = 0`, so
`D²(a∧m) = (dT + Td)m`. The lemma is close to definitional (the cross block of `D²` is `d_{J'}G + Gd_J`), which is
fine.

**Rule 2.1 / Theorem 2.3.** *Correct; one repairable citation gap.* Line by line:
* `d_{J'}`, `d_J` are `δ₀` (no pairs: blocks multiplicity-free and `c(p)` once). ✓
* (a) For `s ∉ {p, y}`: `ι_R(g_s)` anticommutes with `P` and commutes with `Π` and `R_{p→y} = ε_R(g_y)ι_R(g_p)` ✓.
  The needed diagram identities are: `m_s ρ^X = ρ^X m_s` (naturality, 09 Thm. 7.1(b) first half — unaffected by
  the sign error), far commutation for `s` in the other block ✓, and **`m_s h_y = h_y m_s` for `s, y` in the same
  block, `s ≠ y`. This is not "far commutation":** both moves cross `W_L` and the inner strands. It holds by 09
  Prop. 8.2 (`Φ_sΨ_y = Ψ_yΦ_s` for `s ≠ y`: no pair is inverted by both factors) together with the
  word-independence of the element when the colours are pairwise distinct. *Repair:* cite 09 Prop. 8.2 there.
* (b) `s = p`: `Pι_R(g_p)(λm^X_pρ^X − μρ^Ym^Y_p)` ✓ (I recomputed the matrix entries: both terms carry
  `(−1)^{|U|+|U_Y|}` up to their relative sign `−1`; this is where 12's reading of `(ii)` in the slot order of `S_J`
  supplies the `(−1)^{|U_Y|}` that 09 Thm. 7.1(d) misses).
* (c) `s = y`: `−Pι_R(g_p)P_y` from `ε_Rι_R + ι_Rε_R = 1` ✓; `m_yh_y = Φ_yΨ_y = P_y e`, `h_ym_y = Ψ_yΦ_y = P_y e`
  (09 Prop. 8.2) ✓; one factor by the minuscule identity for `y` (inner slots of adjacent colour = poset-smaller,
  by the heap property and the linear extension) ✓; the chain ends at the minimum of `P` (resp. maximum) ✓.
* Telescoping and `x_p`-cancellation ✓ (signs of the `Y` pieces `−(−1)^ic'_i` give `+(−1)^ic'_iP_{y'_i}` in the sum).
* (d) remaining composites vanish ✓.
* *Scope remark.* "For every minuscule representation" is wider than the cases where the hypotheses can hold:
  no colour occurs once in the posets of `E_6 ω_1`, `E_6 ω_6`, `E_7 ω_7`, and the enumerated cases with steps under
  Thm. 2.3 are `ω_1`, `ω_2` (and duals) of `sl_n` and `ω_1` of `D_n` (none in `sl_6 ω_3`, `sl_7 ω_3`, `sl_8 ω_3`,
  `D_5 ω_5`, `D_6 ω_6`; `R09_logs/thm23_coverage.log` and the enumeration in §B.3's table). Not an error.
* Not proved but not claimed: homogeneity of `G` (it follows: every `c_iP_{y_i}` has the degree of `λP_X`). The
  bipartite reformulation of the signs is right.
*Tested by direct composition, own implementation from the text* (`R09_rule21.py`; logs `R09_logs/rule21_*`):

| case | Theorem-2.3 steps | sources | result | negative controls |
|---|---|---|---|---|
| `D_6 ω_1` (type D, new) | 4 | all 1024 | 4/4 | detected (flip one sign; drop last chain element) |
| `D_6 ω_1`, random linear extensions | 4 | all 1024 | 4/4 | — |
| `D_7 ω_1` (new) | 4 | 200 sampled | 4/4 | detected |
| `sl_8 ω_1` (new) | 7 (incl. `p` = min, max) | all 128 | 7/7 | detected |
| `sl_7 ω_2` (12 tested 12 sampled vertices per step) | 4 | all 1024 | 4/4 | detected |
| `sl_7 ω_2`, random linear extensions | 4 | 300 sampled | 4/4 | — |
| `sl_8 ω_2` (new) | 4 | 256 sampled | 4/4 | detected |
| `sl_4 ω_2` (calibration) | 4 | all 16 | 4/4 | detected |

All generated maps homogeneous. Coefficients agree with 12's text and logs where comparable (e.g. `sl_4 ω_2` step 2:
`λ = μ = u_2`, `c_0 = c'_0 = t_23`).
*Boundary of the hypotheses* (same script):
* **A block with a repeated colour, `c(p)` once** (outside Thm. 2.3, inside 12 Conj. 2.2/6.1): passes at all 8
  unique-colour steps of `D_6 ω_6` (half-spin, 15 elements; 150 sampled sources each; both blocks non-multiplicity-free
  at 4 of them, one block at the other 4), all 20 unique-colour steps of `sl_7 ω_3` (120 sampled; every one has a
  block with a repeated colour).
  **I could not break Rule 2.1 there**; this is new evidence for 12 Conj. 6.1 (cases not in 12's list).
* **Moving colour repeated** (Rule 2.1 applied literally): fails at all 8 such steps of `D_6 ω_1` (512 or 768 of
  1024 sources) and at both of `sl_4 ω_2`; the hypothesis "`c(p)` once" is needed, as expected.

**`H_0` non-triviality criterion.** *Correct; cosmetic wording.* `d_{J'}` has no component out of `∅`, and every
component of `d_J` into `∅` comes from a one-element vertex (a target `∅` admits no pairs), so
`G = dh − hd ⇒ G(∅→∅) = −Σ_{|w'|=1} h(∅,w')d_J(w',∅)` ✓. Fixes: (1) "if the **term** `λρ^X` of `G(∅→∅)` does not
lie in the span" must be "if the **component** `G(∅ → ∅)`" (for Rule 2.1 they coincide; `12_unique.h0_test`
correctly tests the whole component); (2) the conclusion is "not null-homotopic over the polynomial ring" (the
degree pieces are finite-dimensional over ℚ only with polynomial coefficients; the enumeration in
`09_lib.monomials_of_degree` is exhaustive — positive functional, exact pruning — I read it). *Tested* with my own
enumerator (`R09_h0.py`, dot monomials enumerated, parameter monomial solved exactly): positive control — a
component `−h·d_J({q} → ∅)` built from a basis element `h` is found in the span at 9/9 trials
(`R09_logs/h0_positive_control.log`). **Observation:** at the degree of the gluing map the span is **empty** at every
adjacent step of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1` (26 steps, repeated colours included; both 12's enumerator and mine,
`R09_logs/h0_span_sizes.log`), and at the 7 steps of `sl_8 ω_1` (§E). So the test as used in 12 (§2.5 "H_0 non-trivial", §3.4
"56 of 56") is a pure degree statement: there is no homogeneous homotopy component out of `∅` at all, and the
criterion reduces to `G(∅ → ∅) ≠ 0`. This is a valid proof of non-null-homotopy; it should be stated in this form
(it explains why the test never fails). Presumably (not checked in general) the reason is the `q`-degree: `h(∅ → {q})` would need `q`-degree
`deg_q ρ^X − deg_q m_q`, while every element between these idempotents has `q`-degree at least
`deg_q ρ^X + deg_q m_q` minus twice the same-colour crossings.

---

## C. Errors

**Fatal:** none.

**Repairable**
1. **09 Thm. 7.1(b) (second half) and (d): sign error, statements false as written.** `σ 1_X⊠ρ^Y` is not
   anti-chain; `G = λσρ^X + μσρ^Y + G_BB` is never a gluing component when `K' ≠ ∅`, `μ ≠ 0`. *Repair:* replace
   `σ` on the `ρ^Y` piece by `(−1)^{|U_X|}` (= `σ(−1)^{|U_Y|}` up to a global sign, the Koszul sign of moving `g_p` past
   `g_{U_Y}`; 12's `ext_sign`), and in (d) put the vertex twist `(−1)^{|U_X|}` on the right-hand side. The same
   sentence in `PROOFS.md` §2½ (09 item) and the 09 Status must be corrected.
2. **09 Cor. 11.2:** its sign recipe is undefined (trial) and its proof uses (1). *Repair:* state it with the
   signs of 12 Rule 2.1 and refer to 12 Thm. 2.3 for the proof.
3. **12 Thm. 2.3, proof step (a):** "far commutation for `h_y`, `y ≠ s`" is wrong for `s, y` in the same block;
   cite 09 Prop. 8.2 (no doubly inverted pair) instead.
4. **09 Prop. 2.2:** independence of the parameter degrees needs the forest argument; state the vertex
   independence of `Δ_J − Δ_{J'}` (or the matched-vertex hypothesis) and that the envelopes are of cone form.
5. **12 `H_0` criterion:** "term" → "component"; "not null-homotopic over the polynomial ring".

**Cosmetic**
6. 09 Prop. 2.2: `κ = 1` when `λ, μ` are monomials. 09 Thm. 7.1(a): `F^X = (−1)^{|U_Y|}m^X_p`. 09 Prop. 8.2:
   "`(j ∉ I∖j)`".
7. 09 §2, after Prop. 2.2: "the terms `λρ^X`, `μρ^Y` are present at every vertex" is false for the klrw dumps: the
   rerun log shows `(i)` at 7 of 8 sources (`sl_4 ω_2` `S_1→S_0`), 23 of 32 (`sl_5 ω_2` `S_1→S_0`), 24 of 32 (`D_4`
   `S_1→S_0`), … It is true in N (10 Rule 8.1, 34/34).
8. 12 Lemma 1.1: add "given `d_{J'}² = d_J² = 0`" and the composition convention.
9. 10 Prop. 5.3: "integer" → "scalar"; the rank computation can be replaced by a proof.
10. 09 Cor. 11.2 coverage list (repeated in 09 Status, `PROOFS.md` §2½, `GLUING.md` §5): `sl_5 ω_2` has four steps
    under the corollary (`S_3→S_2`, `S_5→S_2`, `S_6→S_3`, `S_6→S_5`), not one.
11. 12 §4 and §7 item 3 give the smallest failing source of `D_5 ω_1` step 0 as
    `p1=BL p2=C p3=BR p4=C p5=BR …`; the log (and my rerun) report `p1=BL p2=C p3=C p4=BR p5=BR …` (both have three
    up-elements; `min` by size breaks the tie arbitrarily).
12. The counts of §F (wrong numbers in 09 Thm. 2.1, Obs. 8.4, §8.3, Status; 10 Rule 8.1, §10; 10 Conj. 9.1 and
    §7.5 on Xout5; 09 "Not done").

---

## D. What I tested independently (summary)

| statement | test | outcome |
|---|---|---|
| 09 Prop. 2.2 | degree identity with klrw degrees, all steps of 9 cases (7 new incl. `E_6`, `E_7`), vertex independence, negative control | 263/263; control detected |
| 09 Thm. 7.1(b),(d) | anti-chain test of `σρ^X`, `σρ^Y`, repaired `(−1)^{|U_X|}ρ^Y`; the remainder of (d) | **(b) second half and (d) fail**; repair passes |
| 09 Thm. 7.1(c) | bigon products, 41 unique-colour steps incl. `p` = min/max | 41/41 |
| 09 Prop. 8.2 | own intertwiner products, 6 words | 2048/2048; control detected |
| 10 Prop. 5.3 | own rank computation, 11 cases | full rank everywhere |
| 12 Thm. 2.3 | own Rule 2.1 by direct composition, 5 cases + 2 random-chain runs | all pass; controls detected |
| 12 Conj. 2.2 boundary | blocks with repeated colours (`D_6 ω_6`, `sl_7 ω_3`); moving colour repeated (`D_6 ω_1`) | pass 28/28; fail 8/8 (expected) |
| 12 `H_0` criterion | own span computation; null-homotopic positive control | control found 9/9; span empty at every step tested, so `H_0` ⇔ `G(∅→∅) ≠ 0` (§B.3, §E) |
| 12 §4 table | rerun `12_scale.py` rows `sl_5 ω_2`, `D_5 ω_1`, `D_5 ω_5` (sampled, seed 0) | identical to the logs modulo timings (12/12; 8+2 fail at 0, 9; 12 pass, 8 fail) |

---

## E. Pending / additional runs

* `R09_h0.py` (own `H_0` test on Rule 2.1): `sl_5 ω_2` all 6 unique-colour steps and `sl_8 ω_1` all 7 steps:
  `G(∅→∅) ∉ span`, the span being empty (0 generators) every time (`R09_logs/h0_A4_w2_unique.log`,
  `h0_A7_w1.log`). `D_6 ω_1`: stopped after ~11 min without a finished step (the enumeration at 12 strands is too
  slow; `h0_D6_w1.log`) — no result, no verdict depends on it.
* Rerun of `09_phi_fix.py` (09 §8.3): identical to `09_logs/phi_fix.log` (`R09_logs/rerun_phi_fix.log`): with the
  squared discriminant `D` of the other twin pairs the relation holds at the four failing steps, with `D` unsquared
  it fails — so 41 of 41 with `D` (§F.2).

---

## F. Resolved counts

1. **09 Thm. 2.1: 47, not 48.** Rerun of `09_coeff_rule.py` (`R09_logs/rerun_coeff_rule_all.log`) is identical
   to `09_logs/coeff_rule_all.log`: `sl_2 … sl_7 ω_1` 1+2+3+4+5+6 = 21, `sl_4 ω_2` 6, `sl_5 ω_2` 12, `D_4 ω_1` 8 —
   **47 of 47**. The `l¹` dump `A3_w2__l1` (run separately, `rerun_coeff_rule_l1.log`) adds 6 of 6; so "48" is
   neither count (47, or 53 with the `l¹` dump).
2. **09 Obs. 8.4: 37 of 41, not 34 of 38.** Rerun of `09_phi_model.py` (`R09_logs/rerun_phi_model.log`) identical
   to `09_logs/phi_model.log`: `ω_1` (`n ≤ 5`) 1+2+3+4+5 = 15/15, `sl_4 ω_2` 6/6, `sl_5 ω_2` 10/12, `D_4 ω_1` 6/8.
   Hence §8.3 and the Status should say **41 of 41** with the discriminant `D` ("trivially at the other 37").
3. **09 "Not done" vs §11: §11 is right, the "Not done" item is stale.** `09_newcase.py` (10:32 on 2026-11-28, log 10:37;
   the last edit of 09 is 11:07) builds envelopes from the tree formula without dumps; `09_logs/newcase_D5_w1.log` shows envelope
   `d² = 0` and `'D2_zero': True` at both `D_5 ω_1` steps (`M = 4, 5`, 640 terms). The `sl_6 ω_2` run was stopped
   (log contains only the envelope build: no conclusion); the `D_5` spinor was not run by 09 (12 did both later).
4. **10 Rule 8.1: 34/34 on the final data; 31 and 32 are both stale.** `10_logs/annotate.log` (final data, 28
   step records) reports 34; my own recount from the stored records (`R09_rule81.py`, `R09_logs/rule81.log`):
   `sl_4 ω_2` 6, `D_4 ω_1` 8, `sl_5 ω_2` 12, `D_4 ω_3` 8 = **34 of 34** ((i), (ii) at every source, one monomial,
   `|coeff| = 1`). The instance list of the 8.1 paragraph ("`sl_4` full, `D_4 ω_1` steps 1–6, `sl_5` step-local")
   would give 25, matching neither 31 nor 32. §12.7 (34) is right; the heading of Rule 8.1 and §10 ("32/32")
   should say 34/34.
5. **10 Conj. 9.1 "Xout5 equally good": refuted by 10's own data, more than §12.5 says.** Stored condition
   dimensions (`R09_logs/rule81.log`; logs `10_logs/batch_D4_w1_nfin5.log` lines 36, 216,
   `local2_D4_w3.log` line 33, `local2_D4_w3_tree.log` lines 33, 111; records `10_data/local2_D4_w3_{1,7}.json`,
   `local2_D4_w3_tree_{1,7}.json`, `batch_D4_w1_nfin5.json`): Xout5 has **no representative at `D_4 ω_1`
   step 1** (the first gluing step: codomain `S_0` only, so this is not an artefact of earlier Xin5 choices) and
   step 7, and at `D_4 ω_3` steps 1 and 7 on **both** klrw-built and tree-built envelopes; it is unique at all
   steps of `sl_4 ω_2` and `sl_5 ω_2`. 10 §7.5 mentions only `D_4 ω_1` step 7, §12.5 only the tree-built `D_4 ω_3`.
   Delete "so N is one of (at least) two equally good normal forms" from Conj. 9.1's evidence.
6. **12 §4 scale table: reproduces.** Reruns (`R09_logs/rerun_scale_{A4_w2,D5_w1,D5_w5}.log`) are identical to
   `12_logs/scale_*.log` up to the timing fields: `sl_5 ω_2` 12/12 pass; `D_5 ω_1` 8 pass, 2 fail (steps 0, 9);
   `D_5 ω_5` (16 sampled sources, seed 0) 12 pass, 8 fail (steps 0–3, 16–19).
