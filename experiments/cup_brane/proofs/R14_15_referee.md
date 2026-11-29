# R14–15 — Referee report on `14_gluing_division.md` ([proved] statements, negative claims, computed claims) and `15_gluing_data.md` (solver logic, non-existence at D_5 ω_5 step 0, non-root components, Rule A)

## REVIEW NOTES (keep up to date)

* 2026-11-29 05:40 started; report written 07:00. My scripts: `checks/R14_*.py`; logs `checks/R14_logs/`.
* Done: every item of the brief (§§A–F below), finished 06:42. `15_load.py brane_A5_w2.json` (28 MB) hit its
  1700 s cap after 72 of 90 components, all passing (§E.1); the largest file re-verified completely is
  `first_A5_w3_s0.json` (5 MB, 51 s).
* Sub-runs (forks of this referee, own code): `R14_d5w5*.py` (D_5 ω_5 step 0), `R14_ruleA*.py` (Rule A).

---

## A. Summary verdict

**14.** No fatal error. The [proved] statements are correct in substance; three of them need a repair of their
hypotheses or wording, and one negative claim is stronger than what was computed.

* **Prop. 1.1 (main statement) is correct as written**, and I confirmed its converse — the decomposition of a
  true component into X- and Y-data through `x_p ι` — at 12 verified components of `15_data` (types A and D,
  repeated moving colour on the Y side and on the X side). **But its "Equivalently" clause has a sign error:**
  with `ι` commuting with the differentials (as stated), `Kos(f) = Cone(fι)` read in the twisted-complex
  convention is not a complex (`(d+d+fι)² = 2f·dι ≠ 0`; checked: non-zero at 31 of 32, resp. 127 of 128 sources).
  The correct statement is with `D_K = d_{b'} − d_{b''} + fι`; then `(1, λH^X, λR^X)` is a **chain map**
  (commuting) and `(μR^Y, μH^Y, 1)` an **anti-chain map**, and their composite is `G` (verified at all 12
  components). Also `ι = (−1)^{|U_X|}·id` on the tree-formula envelopes (found and checked at all 12).
* **Prop. 3.1** uses `d_L² = d_R² = 0`, i.e. that the tree formula of the prefix is a differential: a missing
  hypothesis (true, proved or computed, in all 68 cases).
* **Cor. 1.2** is marked [proved] but proves only the reduction (`ζ = 1, h = k = 0, R = Ψ`). That the dot
  lemma `H` exists is 12 Thm. 2.3 only when both blocks are multiplicity-free; otherwise it is computed.
* **Prop. 2.1** is correct, conditional on `(★)` only. I checked its ingredients and the identity on 7 words the
  authors did not use, including the two-twin word `345234123`.
* **Lemma 4.1 and Lemma 5.1 are correct.**
* The **Gröbner claim** of §4.2 is correct and in fact trivial: `(P_1..P_5) = (x_1, x_2, x_3, x_4, x_5³)`. But the
  inference "the true cube has strictly more null-homotopic central elements than the intertwiner cube" is not
  proved. Only homotopies of Koszul form `Σ a_j(x)Ψ_j` are excluded.
* "**c_0 is not null-homotopic**" was computed at a single word (`124321`). There it is correct in the complete
  ansatz of its degree.
* Reruns reproduce 68/70 and 110/114 line by line.

**15.** The data re-verify (12 files by `15_load.py`; every first-order record re-checks exactly), and the
solver logic is sound for what it claims, with two logical gaps that I closed or bounded by exact
computation.

* **Gap 1.** Mod-p inconsistency or a mod-p kernel does not imply the same over ℚ.
* **Gap 2.** "No N with (i) fixed" implies "no N" only if (i)(∅) is a homotopy invariant.
* **D_5 ω_5 step 0 (N does not exist): confirmed independently over ℚ.** The certificate is two rows; the piece is
  closed under `d`; the H_0 span at `∅` is empty, so Gap 2 closes; the 21-dimensional monotone family and the 2
  rigid violating coordinates are reproduced. The proof covers the degree of λ and three enlargements only, and
  15's own runs for it have no logs.
* **Non-uniqueness of higher components: confirmed exactly over ℚ** at three components, each with a kernel
  vector verified by direct composition. The **non-root components** of sl_5 ω_2 at order 2 are forced non-zero
  given the first-order N. Those at order 4 depend on choices inside non-unique lower components, so "support
  conjecture false *in N*" is meaningful only at order 2. Some sentences of §5.3 misreport the data.
* **Rule A** is implementable from the text except for one unstated clause: candidates without an admissible
  monomial must be dropped. The sentence "the monomial is always `m(T)·r t`" is false for them. My own
  implementation of the text:
  * equals `15_gen.py` term by term;
  * passes on 6 components the author did not use, 4 of them at all 4096 sources (sl_8 ω_2, sl_7 ω_3), with
    negative controls detected;
  * gives 2 new positive instances of rule M3.

---

## B. Verdict per statement

### B.1 `14_gluing_division.md`

**Prop. 1.1 (reduction).** *Main statement: correct as written.* The proof is the component-wise computation
of `D²` on the cone. I rechecked each component:
* `a → b''`: `d_aG_AB + G_ABd_{b''} + G_ACF^Y`;
* `b' → c`: `d_{b'}G_BC + G_BCd_c + F^XG_AC`;
* `b' → b''`: `F^XG_AB + G_BCF^Y + [d, G_BB]`;
* `a → c`: `d_aG_AC + G_ACd_c`.

With `G_AC = 0` these are exactly the three displayed equations, and `λα + μβ = 0` kills the `x_pι` terms. The
proof uses neither `d² = 0` on the envelopes nor homogeneity beyond the remark that `λα = −μβ` makes the
`b' → b''` part homogeneous.

*Hypotheses that should be stated:*
* (i) `p` is outermost in the left stack of `S_{J'}` and in the right stack of `S_J` (14 §0; 12's default
  chains). Without it the cone decompositions of 09 Obs. 1.2 and the identification `b' = b''` fail. In
  `15_data/brane_D4_w1.json` the components `S_4→S_2` and `S_5→S_4` do not have `p` outermost (one chain per
  envelope).
* (ii) `α, β ≠ 0`.
* (iii) "i.e. a gluing component" means an anti-chain map. Non-triviality (12's H_0 test) is not part of the
  statement.

*"Equivalently" clause: wrong as written (sign), repairable.*
* `ι` is defined so that `d_{b'}ι = ιd_{b''}` (commuting). Then `Cone(fι : b' → b'')`, read like
  `S_{J'} = Cone(F^X : b' → a)` with total differential `d_{b'} + d_{b''} + fι`, has
  `D² = d_{b'}fι + fιd_{b''} = 2f·d_{b'}ι ≠ 0`.
* Measured on the test components: `D² ≠ 0` at 7/8, 31/32 and 127/128 of the sources of `b'`.
* The correct Koszul complex is `Kos(f) = (b' ⊕ b'', D_K = d_{b'} − d_{b''} + fι)`.
* With it, `χ_1 = (1_{b'}, λH^X, λR^X) : S_{J'} → Kos(λαx_p)` is a chain map (`D_{J'}χ_1 = χ_1D_K`), and
  `χ_2 = (μR^Y, μH^Y, 1_{b''}) : Kos(−μβx_p) → S_J` is an anti-chain map (`D_Kχ_2 + χ_2D_J = 0`).
* Their composite is `G`, which is then anti-chain. Equivalently: twist one of the two maps by the
  homological sign.
* Hand derivation:
  * the component `a → b''` of `D_{J'}χ_1 = χ_1D_K` forces `d_K|_{b''} = −d_{b''}`;
  * the component `b' → b''` is the X-equation;
  * the component `b' → b''` of `D_Kχ_2 + χ_2D_J = 0` is the Y-equation with `f = −μβx_p`.
* Checked by direct composition at all 12 components of §E.2 (0 failures). Since another agent builds on
  Prop. 1.1, this is the point that matters.

*The vertex sign of ι* (not stated in 14): on the tree-formula envelopes of 12/15, `ι(U) = (−1)^{|U ∩ J|}·id`.
I found it by propagation along `d` and checked that `d_{b'}ι = ιd_{b''}` exactly, at every vertex of all 12
components. The restricted differentials `d_{b'}`, `d_{b''}` agree component by component up to this sign,
with no other mismatch.

*"So the gluing problem splits into two one-stack problems"* is correct up to homotopy (my test, §E.2). The
literal identification of an X-datum with a one-stack datum `(R, H)` of the cube of `J·p`, tensored with the
Y-cube, needs explicit Koszul twists (e.g. `R ⊗ (−1)^{|U_Y|}` against the Prop. 6 sign `(−1)^{|U_Y|}` of
`F^X`). 14 does not state them (Construction 6.1: "not implemented"). Whoever transports one-stack data into
the envelopes must fix them; Prop. 1.1 itself is not affected.

*Converse [computed only in 14]: now computed at 12 components* (§E.2). The composites are homotopic to
`c·x_pι` with `c = ±λe_X` (sign recorded per component). The homotopy `H^X` is unique in the normal-form
ansatz `b' → b''` (kernel 0). So the splitting `G_BB = H^X + H^Y` holds in all of them.

**Cor. 1.2 (unique moving colour) [marked proved]: correct with a repairable overstatement.**
* Proved: if `c(p)` occurs once, then `N = 0`, `ζ = 1`, `F = Φ`, `h = 0`, no twin so `k = 0`, and `R = Ψ` is the
  bare move. It is anti-chain by naturality alone; `Ψ` has a unique reduced word, so it is the klrw basis
  braid. And `RF = P = e x_p + c_0` with `c_0 = t(y_0→p)x_{y_0}` or `0`.
* "The whole content of the step is the dot lemma `H` for `c_0`" is a reduction. That `H` exists is 12
  Thm. 2.3 only when both blocks are multiplicity-free. With twin pairs in the blocks it is 12 Conjecture 2.4
  (computed, 12 §2.5).
* Repair: state Cor. 1.2 as the reduction, and the existence under 12 Thm. 2.3's hypotheses.

**Prop. 2.1 (exact natural identity): correct as written, conditional on `(★)` at the last slot and nothing
else.** I rechecked each step:
* `ΨΦ = P` (06 Prop. 3.5, with `s'' = s`, all pairs `{m,z}` inverted twice);
* `Ψζ = ζΨ` (06 Prop. 3.3);
* `Ψd_R = −d_LΨ`.

The last one: for `Ψ` this follows from 06 Prop. 4.2 by the anti-involution "read upside down", which
preserves (R1)–(R4) and sends `φ ↦ −φ`, so `Ψ = ±Φ*` and naturality transfers. "Applies verbatim" is
acceptable.

Neither `d'² = 0` nor minuscule-ness is used. Independent check (`R14_identity.py`, log `identity.log`; my own
`Ψ`, `Φ`, `P`, `ζ` from generators, 11's `h`):
* words not used in 14: `124321` (D_4 ω_1), `342312` (sl_5), `324123` (D_4 ω_3), `45342312` (sl_6 ω_2),
  `43523124` (D_5 ω_5), `34523124` (sl_6 ω_3), and the two-twin word `345234123`;
* every source of `C_L` passes: product rule, naturality, `(★)`, and the identity;
* the negative control fails everywhere.

**Prop. 3.1 (exact division ⇒ anti-chain): correct with a repairable gap (missing hypothesis).**
* The proof uses `d_L² = d_R² = 0`, i.e. that the tree formula of the prefix `w'` is a differential. This is
  true for words under Theorem 9, and computed for sl_6 ω_3 and D_5 ω_5 (C1′ is open).
* Repair: add "assume `d'² = 0`".
* The rest is fine. `ζ'` is symmetric in the prefix colour-`c` dots times `x_m`, and `m` is a spectator for
  `d_L` and `d_R`, so 06 Prop. 4.4 applies. Injectivity of `ζ'·` is F1′. The quotient is taken
  coefficientwise with dots at the source, so `ζ'R` is the dividend.

**Def. 3.2 (free linker):** the parenthetical consequence of the minuscule identity is correct (`N_z = 0` and
`a` adjacent and inner give `A_z = 1`, `δ = 0`). Computation 3.3 (68/70) reproduces line by line (§E.4).

**§4.1 "c_0 is not null-homotopic" [computed]: correct for what was computed; scope overstated.**
* What `14_theta.py` computes at the single word `124321` is the following. On `C_L` the equation
  `RF + [d_L, H] = Σ s_i g_i` has a solution, with `H` in the complete homogeneous hom space of its degree
  (88 unknowns) and `g_i` ranging over all central linear forms of the degree (`x_m`, `x_{1,2}`,
  `x_{2,1} + x_{2,2}`, each times its monomial).
* The solution set in the `s`-coordinates is the affine line `(−1, s, −1)`. Hence `r²ttu(x_{2,1} + x_{2,2})`
  is not null-homotopic in that degree over the polynomial ring, and `RF ≃ −(e x_m + c_0)` modulo the
  null-homotopic `x_{1,2}`.
* The sentence "`RF ≃ ±(e x_m + c_0)` with `c_0` not null-homotopic" is written as a general fact (§4.1, §7)
  but is computed at `124321` only (plus the normalisation runs `theta2`).
* Repair: say "at `124321`".
* My rerun of `14_theta.py` on the triality image `324123` (D_4 ω_3 step 0 right stack, not used in 14; log
  `rerun_theta_D4w3_324123.log`) gives the same picture:
  * the exact identity holds at 32/32;
  * `RF ≃ −(e x_m + r_3²t_23t_32u_3(x_{2,1} + x_{2,2}))`;
  * the only null-homotopic central form is `r_3²t_32²u_3x_{3,2}`.

**§4.2 third bullet ("intertwiner homotopies too weak", [proved by a Gröbner computation]): computation
correct, conclusion overstated (repairable).**
* The membership facts hold, and are elementary:
  * `P_1 = u x_1`; `P_2, P_3, P_4` are linear with leading terms `t x_2`, `t x_3`, `t x_4` modulo the earlier
    ones;
  * `P_5 ≡ r_2²t_21t_23t_24x_5³` modulo `(x_1..x_4)`;
  * so `(P_1..P_5) = (x_1, x_2, x_3, x_4, x_5³)` over `ℚ(r,t,u)`;
  * hence `x_5, x_5², x_2 + x_5 ∉` and `x_5³ ∈`.
* What follows: homotopies of the Koszul form `Σ a_j(x)Ψ_j` on `C_Φ(w')`, transported by the comparison map,
  null-homotope only elements of this ideal. So they do not produce the (iii) component at D_4 ω_1 step 0.
* What does not follow: "the true cube has strictly more null-homotopic central elements than the intertwiner
  cube". That needs every null-homotopic central element of `C_Φ` to lie in `(P_j)`, i.e. that `C_Φ` behaves
  like a Koszul resolution, which is not shown.
* Repair: restrict the sentence to Koszul-form homotopies, or prove the Koszul property of `C_Φ` (plausible in
  the labelled category of 06 Remark 3.5(1), not done).

**Lemma 4.1: correct.** Cosmetic: the leading coefficient of `Q_j` is `(−1)^{N_j}e_j`, because
`ζ_jζ'_j = (−1)^{N_j}∏(x_a − x_j)²`. The statement says `e_j`, the proof says `±e_j`; §0's `Q = e x_m + c_0`
has the same sign ambiguity.

**Prop. 4.2 [computed]** reproduces line by line (§E.4). It is a closed formula fitted against 12's degree
principle, not a theorem, and is correctly marked [computed].

**Lemma 5.1: correct.** `{y_1..y_j}` is an up-set because `J` is an ideal and the chain is a reverse linear
extension; `y_j` is minimal in it; the induced chain is the prefix. "Is the one-stack problem" presupposes the
identification of the Y-part with the one-stack problem of the right stack (Prop. 1.1 and the remark above on
the Koszul twists).

**§5.2 [derived]:** not refereed beyond noting that it relies on the same ideal argument as §4.2 and inherits
its restriction.

**Theorem 6.3:**
* (a) needs `d'² = 0` (Prop. 3.1);
* (b) = Prop. 1.1, main statement — correct;
* (c) = Prop. 2.1 — correct given `(★)`;
* (d) = Cor. 1.2 — same overstatement.

### B.2 `15_gluing_data.md`

**(a) The solver (`15_lib.py`) and "kernel 0 + exact check ⇒ N exists and is unique".**

*Enumeration.* The coordinate space is the whole normal form of 10 Def. 5.2 in the degree, except for the dot
cap, which is stated.
* By F1(ii) `e_UAe_{U2}` is free over the source dots on the klrw basis braids of all colour-preserving
  bijections.
* By 10 Prop. 5.3 / 09 Lemma 2.3 the parameter monomial is forced (the code asserts full rank).
* Strand-monotone is a region test per strand. This is equivalent to "no right-to-left red crossing", since a
  reduced braid crosses each red strand at most once.
* Xin5 is re-implemented literally: movers = elements changing stack; exchanged pairs = 2-cycles of `σ`; depth
  in the source envelope.
* The sub-run re-implemented both predicates independently and got identical coordinate counts (2890 at
  D_5 ω_5 s0 piece; 276 and 418 at sl_5 ω_2 higher components, §E.5).

*Equations.* All coordinates of `d_SX + Xd_T` at the sources. On a down-closed set of sources this is
self-contained.

*The elimination (`solve_mod_p`)* is a correct sparse echelon reduction. A pivot row only contains columns
pivoted later, so the reduction terminates and the back substitution is in the right order. The kernel is
`#free − #pivots`.

*Uniqueness.* rank mod `p` ≤ rank over ℚ for integer matrices (all column entries are integers: klrw products
of integer-coefficient elements), so kernel 0 mod `p` ⇒ kernel 0 over ℚ. **Correct.**

*Existence.* The lifted solution is checked by direct composition over ℚ. **Correct.**

*Gaps:*
1. "N is unique in the sense of 10 (null-homotopic maps lie in that kernel)" needs a null-homotopic map in
   `M_N` to have (i)-coefficient 0 at `∅`. That holds where the H_0 span at `∅` is empty (12 §0; shown at all
   steps examined by R09_12, and at D_5 ω_5 step 0 by me, §E.3). It is not argued in 15 in general.
   Repairable: state it, or run the span test.
2. **The converse direction is not available mod p.** "Inconsistent mod p" does not imply "inconsistent over
   ℚ", and "kernel ≥ 1 mod p" does not imply "kernel ≥ 1 over ℚ" (rank may drop mod `p`).
   * So the non-existence claims (D_5 ω_5 step 0; the `None` entries of `conventions_tried`) and the
     non-uniqueness claims (`kernel: 1`, `mono` 5-dim at sl_6 ω_2 `S_2→S_0`) are mod-p statements as recorded.
   * I certified over ℚ: the D_5 ω_5 step 0 non-existence (two-row certificate, §E.3), and non-uniqueness at
     three components (§E.5).
   * The others remain mod p (the chance of a wrong answer with this `p` is negligible, but it is not a proof).
     Repairable.

*Robustness note (no effect on the data):* `solve_mod_p` reduces column entries with `int(v) % p`. That would
truncate a non-integral rational entry. Column entries are always integers here; the right-hand sides of the
Massey equations are reduced correctly (Sage rationals mod `p`).

**(b) D_5 ω_5 step 0: "N does not exist" — confirmed (independent, exact over ℚ), with caveats.**
* Closure: the 56 sources with ≤ 2 elements up are closed under `d_S` (all 112 `d`-components checked). Each
  row at a source involves only unknowns at that source and its `d_S`-targets. So any global
  N-representative restricts to the piece, and non-existence on the piece is global.
* Degree: 12's (i) monomial at `∅` equals 14 Prop. 4.2's `λ = r_2²r_3⁴r_4²r_5²t_21t_23t_32²t_34²t_43u_4t_53³`
  (`e_X = u_5`, `e_Y = r_5²t_53³`, `λe_X = −μe_Y`).
* With Xin5, `M_N` has 2890 coordinates (= 15) and 4051 rows, and the system is **inconsistent over ℚ** with a
  certificate of two rows:
  * the row at `{p1} → ∅` contains the fixed (i) (+1) and the Xin5-allowed coordinate
    `p1:BL>BR(p8) p8:BR>BR(p1) p6:BR>BR(p9) p7:BR>C p9:BR>BR(p6)` (+1);
  * the row at `{p1,p8} → {p7}` contains, among Xin5 coordinates, only that one (−1);
  * the only other entry of the second row is the Xin5-forbidden coordinate 15 names;
  * the certificate was re-verified on the original columns (`yA = 0`, `y·b = −1`).
* Strand-monotone only: 3327 coordinates, rank 3305, kernel **21** (= 15). Exactly **2** Xin5-violating
  coordinates are rigid — the two 15 names (dots `x_{3,1}`, `x_{5,1}`, value 1).
* **H_0 span at `∅` is empty:** 0 of 480 candidate homotopy components `∅ → w'`, `|w'| = 1`, of the needed
  degree. So (i)(∅) is an invariant of the homotopy class, and Gap 1 closes at this step.
* Robustness: up to 8 dots (no new coordinates on the piece); ×`r_5`, ×`u_5`, ×`r_3r_5t_53t_35u_5`: all
  inconsistent, with the same certificate.
* Positive controls with the same pipeline reproduce stored N:
  * sl_5 ω_2 step 0, all 64 sources (212/212);
  * its ≤ 2 piece (60/60);
  * D_5 ω_5 step 3, ≤ 2 piece (139/139).

*Caveats (repairable / cosmetic):*
* (i) The conclusion is for the degree of λ and the enlargements tried, not for every degree.
* (ii) It is for 12's chains (15 says no type-II-free chain exists). Conjecture 9.1 has no chain quantifier.
* (iii) It presupposes that the true gluing class at this step has a representative with `(i)(∅) ≠ 0`. No
  global solution of any kind was computed at this step (the 1024-source run of `first_D5_w5_s0.log` stops
  during assembly).
* (iv) **None of 15's own runs for this claim has a log** (`--maxup 2`, `15_obstruct.py`, the linker variants,
  the enlargements). Only the ≤ 3 piece is logged (`first_D5_w5_s0_piece3.log`, inconsistent mod p). I did not
  test the `avail`, `in,sigma` and `out` variants.

**(c) Non-root components (sl_5 ω_2) and non-uniqueness of higher components.**
* *Data:* both sl_5 branes re-verify (`D² = 0` on all components, negative control detected; §E.1). The
  components listed in the §5 table have the stated orders, movers, term counts (6/6/7/4 and 6/4/4), kernels
  and conventions.
* *Non-uniqueness is genuine:* exact kernels over ℚ with my own enumeration (§E.5):

  | brane | component | ansatz | kernel over ℚ | kernel vector, verified by direct composition |
  |---|---|---|---|---|
  | dump | `S_7→S_4` | Xin5 | 1 | 38 terms |
  | canonical | `S_6→S_2` | Xin5 | 1 | 38 terms |
  | canonical | `S_9→S_6` | monotone | 1 | 29 terms |

  In each case the stored component lies in my space and satisfies its Massey equation.
* *Non-root components:*
  * At **order 2** they are forced: `S_8→S_5` (dump), `S_4→S_1` and `S_8→S_4` (canonical) have Xin5 kernel 0
    and a non-zero right-hand side (48 resp. 40 terms). Given the first-order N (unique) and the square signs,
    the component cannot vanish. "In N the support is not of root type" is therefore established at order 2.
  * At **order 4** (`7→0`, `9→4` dump; `6→0`, `9→2` canonical) the lower components include non-unique ones
    (`7→4`, `9→6`, `9→7` resp. `3→0`, `6→2`, `9→6`, `9→7`). So these components depend on the particular
    solution picked (free unknowns = 0) and are not invariants of "N".
  * Repair: say so. §6's "support conjecture false in N" should be restricted to order 2.
* *§5.3 misreports the data in one sentence:* "at `S_3→S_0`, `S_6→S_2`, `S_9→S_7` (canonical chains) every
  convention tried, even `mono` alone, leaves a 1-dimensional family". In the data, at `3→0` and `9→7` Xin5
  (`in,src`) has **no** solution, `in,sigma` is 1-dimensional and `mono` is **2**-dimensional. Only at `6→2`
  are all conventions 1-dimensional. Cosmetic.
* The sl_6 ω_2 brane, "running" in 15, has finished (`brane_A5_w2.json`):
  * 20 first-order components, all kernel 0;
  * `S_2→S_0` has no solution in any linker convention and a 5-dimensional `mono` family, as stated;
  * 18 non-root non-zero components (5 of order 2, e.g. `12→7` Xin5 kernel 0);
  * everything above `S_2→S_0` rests on one arbitrary point of that family.

**(d) Rule A (§4.1): implementable, with one unstated clause; verified on new components.** The sub-run
implemented the rule from the text (`R14_ruleA.py`, a subclass of 12's `FullGen` with DX off).
* *Agreement with 15's code:* term-by-term equal to `15_gen.py` at sl_6 ω_2 steps 0, 2, sl_6 ω_3 step 2 (all
  sources), and sl_8 ω_2 steps 5, 9 (64 sampled sources).
* *New components* (direct composition `d_{J'}G + G d_J = 0`):

  | component | sources | Rule A children added | M3 fires | result |
  |---|---|---|---|---|
  | sl_8 ω_2 step 9 | all 4096 | 256 | — | pass |
  | sl_8 ω_2 step 5 | all 4096 | 704, two levels | yes | pass |
  | sl_7 ω_3 step 16 | all 4096 | 256 | — | pass |
  | sl_7 ω_3 step 11 | all 4096 | 704 | yes | pass |
  | sl_8 ω_2 step 0 | 150 sampled | 1708, up to four levels | — | pass |
  | sl_8 ω_2 step 15 (X side via σ) | 150 sampled | not counted | — | pass |

* *Negative controls* (150 sampled sources):
  * Rule A off: 22, 22, 74 failing sources;
  * outer-connector sign flipped: 15, 10;
  * M3 off: 85 at sl_8 ω_2 s5, 77 at sl_7 ω_3 s11. So **rule M3 gains two new positive components**.

*Imprecisions of the text:*
1. **Unstated degree filter.** The rule proposes children that have no admissible parameter monomial. These
   are:
   * undotted T1, T2, AT1, AT2 parents with connector `z = z_in(π_2)` (inner member);
   * undotted T3 parents with `z = z_out(π_2)` (outer member).

   The code drops them silently, via a `bad_degree` count. Dropped candidates: 32 of 76 at sl_6 ω_2 s0, 512 of
   1216 at sl_8 ω_2 s5, 1184 of 2892 at sl_8 ω_2 s0. The sentence "the monomial is always `m(T)·r t`" is false
   for them.
   Repair: "add the child only if the degree principle gives a polynomial monomial". Better, list the two
   excluded shapes.
2. For a dotted parent the child is the parent's `x_z`-summand times `r_{c(π_2)}t_{c(π_2),c(z)}/t_{c(z),c(π_2)}`.
   So "divided by the dot `x_z`" means removing `x_z` together with its `t`-coefficient in the dot polynomial.
3. "Outer member of its pair" is ambiguous when `z` belongs to two consecutive same-colour pairs. `15_gen.py`
   uses one global table, where the last pair listed wins. The two readings differ only at type-II or
   multiplicity-3 steps, outside the verified scope (D_5 ω_5 s0, 1, 18, 19; sl_6 ω_3 s0, 29; sl_7 ω_3 s0, 1, 2,
   4, 7). Cosmetic for now.
4. "Each set of attached pairs once" never decides anything in the data. Cosmetic.

*Fitting / testing status as claimed in 15:* consistent with what I found. The rule is a computed rule (not
proved), now with 6 more unfitted verified components.

**Other points in 15.**
* `15_logs/load_all.log`, cited as "every data file re-checked", contains
  `brane_A4_w2.json: TOTAL: D^2 = 0 on all components: False`. The current file passes (my rerun), so the log
  is stale. It also does not cover the files written later.
* "131 first-order components": I count 123 in the non-exploratory files (47 `first_*` records with N, one of
  them a piece, plus 76 first-order brane components), or 159 including the three exploratory branes.
* The table still says "running" for sl_7 ω_2 step 29 (finished; re-verified, 5676 terms, 1024/1024) and for
  sl_6 ω_2's brane (finished).
* `15_load.py` crashes on the no-solution record `first_D5_w5_s0_piece3.json`, and checks a piece record at all
  1024 sources: the 210 "failures" are exactly the sources outside the piece. Cosmetic.

---

## C. Errors, classified

**Fatal:** none.

**Repairable:**
1. *14 Prop. 1.1, "Equivalently" clause: sign.* `Cone(fι)` with `ι` commuting is not a complex. Repair: use
   `Kos(f) = (b' ⊕ b'', d_{b'} − d_{b''} + fι)`; then `χ_1` is a chain map and `χ_2` an anti-chain map (or
   twist one map by the homological sign). State `ι = (−1)^{|U ∩ J|}` and the hypothesis "p outermost".
2. *14 Prop. 3.1 / Thm. 6.3(a): missing hypothesis* `d'² = 0` (tree formula of the prefix).
3. *14 Cor. 1.2 / Thm. 6.3(d): overstatement.* The reduction is proved; the existence of `H` is proved only
   under 12 Thm. 2.3's hypotheses (both blocks multiplicity-free).
4. *14 §4.2 (third bullet), §5.2, §7: overstated conclusion* of the Gröbner computation. Only Koszul-form
   homotopies are excluded; "strictly more null-homotopic central elements" is unproved.
5. *15 §1.2 / §2 / §5.3: mod-p one-way logic.* Non-existence and non-uniqueness need a certificate over ℚ;
   uniqueness "in the sense of 10" needs the H_0-span argument. Certified here: D_5 ω_5 step 0 (non-existence,
   H_0 span empty) and three non-uniqueness claims. The rest stays mod p.
6. *15 §4.1 Rule A: unstated degree filter.* "The monomial is always `m(T)rt`" is false for undotted
   T1/T2/AT1/AT2 with inner connector `z_in(π_2)` and undotted T3 with outer connector `z_out(π_2)`. These
   produce no child.
7. *15 §5, §6: "non-root components are non-zero in N"* holds at order 2. At order 4 the components depend on
   choices in non-unique lower components.
8. *15 §2, D_5 ω_5 step 0:* the claim covers 12's chains and the degrees tried only, and presupposes a class
   with `(i)(∅) ≠ 0`. None of the runs behind it has a log.

**Cosmetic:**
* 14 Lemma 4.1 and §0: the sign `(−1)^{N_j}` of the leading coefficient of `Q_j`.
* 14 §4.1: "c_0 not null-homotopic" is computed at one word only.
* 15 §5.3: the "every convention … 1-dimensional" sentence misreports the data.
* 15: stale `load_all.log`; the count 131; "running" entries now finished; loader crash on the no-solution
  record, and full-cube check of piece records.
* 15 Rule A: "outer member of its pair" when `z` is in two pairs; the dot-division wording.

---

## D. What I tested independently (summary)

| item | script / log | outcome |
|---|---|---|
| 14 Prop. 1.1: decomposition, X/Y equations, ι, Koszul signs at 12 components | `R14_prop11.py`, `prop11_*.log` | all pass; literal cone fails (as predicted); `α = ±e_X` |
| 14 Prop. 2.1: ingredients, `(★)` and the identity on 7 new words (incl. `N = 2`) | `R14_identity.py`, `identity.log` | 0 failures; negative control fails everywhere |
| 14 §4.2 Gröbner membership | by hand | `(P_1..P_5) = (x_1..x_4, x_5³)`, as claimed |
| 14 Computation 3.3 (68/70) | rerun `14_rdiv.py case` D55, A53, D41, A52 → `rerun_rdiv_*.log` | identical to `rdiv_all.log` (per word and summary) |
| 14 Prop. 4.2 (110/114) | rerun `14_norm.py --compare` D55, D51, A53, D41 → `rerun_norm_*.log` | identical: 18/20, 8/10, 30/30, 8/8 |
| 15 data | `15_load.py` on 13 files → `load_*.log` | all re-verify (table §E.1) |
| 15 D_5 ω_5 step 0 | `R14_d5w5*.py`, `d5w5_*.log` | non-existence certified over ℚ; H_0 span empty; controls reproduce N |
| 15 non-uniqueness | `R14_kernel.py`, `kernel_*.log` | three kernels 1 over ℚ, vectors verified |
| 15 Rule A | `R14_ruleA*.py`, `ruleA_*.log` | = `15_gen`; 6 new components pass; controls detected |

---

## E. Test details

### E.1 `15_load.py` re-verification (logs `R14_logs/load_*.log`)

| file | result | time |
|---|---|---|
| `brane_A4_w2.json` (sl_5 ω_2, dump chains) | `D² = 0` on all components: **True**; neg. control detected | 41 s |
| `brane_D4_w3.json` | True; detected | 28 s |
| `first_A4_w2_S9S8_data.json` | 234 terms, 64/64; detected | 4 s |
| `first_A5_w2_s5.json` | 720 terms, 256/256; detected | 7 s |
| `first_A5_w3_s2.json` (sl_6 ω_3 step 2) | 1864 terms, 512/512; detected | 20 s |
| `first_D5_w1_s0.json` | 1164 terms, 256/256; detected | 13 s |
| `first_D5_w5_s16.json` | 3904 terms, 1024/1024; detected | 44 s |
| `first_D5_w5_s17.json` | 4160 terms, 1024/1024; detected | 47 s |
| `first_A6_w2_s24.json` (sl_7 ω_2) | 4784 terms, 1024/1024; detected | 50 s |
| `first_A6_w2_s29.json` (sl_7 ω_2; "running" in 15) | 5676 terms, 1024/1024; detected | 104 s |
| `first_D5_w5_s1_piece3.json` (piece, 176 sources) | passes on the piece; the 210 "failures" are the 4-up sources outside it | 19 s |
| `first_D5_w5_s0_piece3.json` (no solution) | loader crashes (`KeyError: 'N_terms'`) | — |
| `first_A5_w3_s0.json` (5 MB, the largest first-order record; sl_6 ω_3 step 0) | 4608 terms, 512/512; detected | 51 s |
| `brane_A5_w2.json` (28 MB, sl_6 ω_2 whole brane) | hit the 1700 s cap: **72 of its 90 non-zero components re-verified, 0 failures**; the remaining components and the zero-component checks were not reached | 1700 s (cap) |

### E.2 Prop. 1.1 at 12 verified components (`R14_prop11.py`)

Method:
* split `G` (from `15_load`);
* check `G_AC = 0` and the two edge equations;
* find `ι`'s vertex sign by propagation and check `d_{b'}ι = ιd_{b''}`;
* solve `F^XG_AB + [d, H] = c·x_pι` exactly over ℚ, with `H` in my own enumeration of the normal-form maps
  `b' → b''` (monotone + Xin5) and `c` unknown;
* verify by direct composition both one-sided equations (with `H^Y := G_BB − H`), the Koszul chain-map
  statements, and that the literal cone does not square to zero;
* compare `c/λ` with `e_X`.

| component | type, moving colour | `G_AB/G_BC/G_BB` terms | H ansatz (kernel) | `c` | `c/λ` vs `e_X` | all checks |
|---|---|---|---|---|---|---|
| sl_4 ω_2 `S_1→S_0` (`first_test_A3_s1`) | A, repeated (Y) | 8/10/15 | 22 (0) | 1 | `u_2 = e_X` | pass |
| sl_5 ω_2 step 0 | A, repeated (Y) | 32/40/108 | (0) | 1 | `+e_X` | pass |
| sl_5 ω_2 step 1 | A, unique colour | 32/32/48 | (0) | 1 | `+e_X` | pass |
| sl_5 ω_2 step 2 | A, repeated (Y) | 32/40/76 | (0) | 1 | `+e_X` | pass |
| sl_5 ω_2 step 11 | A, repeated (X side, `J` = 5 elements) | 40/32/108 | (0) | 1 | `−e_X` | pass |
| sl_5 ω_2 `S_9→S_8` (data chain; type II on the X side) | A, repeated (X) | 50/32/104 | 361 (0) | 1 | `−e_X` | pass |
| D_4 ω_1 `S_1→S_0` (brane) | D, repeated (Y) | 32/40/116 | 317 (0) | 1 | `+e_X` | pass |
| D_4 ω_1 `S_2→S_1` (brane) | D | 32/40/92 | 152 (0) | 1 | `+e_X` | pass |
| D_4 ω_1 `S_7→S_6` (brane) | D, repeated (X) | 40/32/106 | 317 (0) | −1 | `−e_X` | pass |
| D_4 ω_3 `S_7→S_6` (brane) | D, repeated (X) | 40/32/106 | 317 (0) | −1 | `−e_X` | pass |
| D_5 ω_1 step 0 (12 fails here) | D, repeated, nesting depth 3 | 128/160/684 | (0) | 1 | `+e_X` | pass |
| sl_6 ω_2 step 0 (12 fails here) | A, two interlacings | 128/160/652 | (0) | 1 | `+e_X` | pass |

"All checks" means, in every row:
* `G_AC = 0`;
* the edges are anti-chain;
* `d_{b'}ι = ιd_{b''}` with `ι = (−1)^{|U∩J|}`;
* both one-sided equations hold at every source of `b'`;
* `χ_1` is a chain map and `χ_2` anti-chain at every source;
* the literal cone `d_{b'} + d_{b''} + c x_pι` has `D² ≠ 0` at all but the bottom source of `b'`.

Also: `G_AC = 0` in every N record of `15_data` (term census of all 47 first-order records).

### E.3 D_5 ω_5 step 0 (`R14_d5w5.py`, `R14_d5w5_lib.py`)

The script uses only 12_lib's envelopes, `d` and `braid`. The following are its own:
* coordinate enumeration with klrw's `degree()`;
* vertex degrees walked along `d`, with a homogeneity check;
* the monotone and Xin5 predicates, from 10 Def. 5.2;
* assembly;
* fraction-free elimination over ℤ that tracks row combinations, with re-verified certificates.

Logs:
* `d5w5_certificate.log`, `d5w5_main_K2.log`, `d5w5_extra_K2.log`, `d5w5_h0.log`;
* controls: `d5w5_control_*.log`.

Numbers: in §B.2(b).

### E.4 Reruns of 14's computations

* `14_rdiv.py case D 5 5 | A 5 3 | D 4 1 | A 5 2`: every per-word line and the SUMMARY lines are identical to
  `14_logs/rdiv_all.log`. The SUMMARY lines are
  * D5 w5 `exact 14, fail 2, N0 22, N≥2 2`;
  * A5 w3 `20, 0, 29, 2`;
  * D4 w1 `4, 0, 6, 0`;
  * A5 w2 `12, 0, 28, 0`.

  The only difference is that the original log has a "case" header line.
* `14_norm.py … --compare` for D 5 5, D 5 1, A 5 3, D 4 1: all 68 step lines occur verbatim in
  `norm_compare(_big).log`, with agreement 18/20, 8/10, 30/30, 8/8.

### E.5 Exact kernels of higher components (`R14_kernel.py`, logs `kernel_*.log`)

My space equals 15's in size (276 Xin5, 418 monotone). The stored components lie in it and satisfy their Massey
equations. Kernels and kernel vectors: in the table of §B.2(c).

### E.6 Rule A (`R14_ruleA.py`, `R14_ruleA_mono.py`, `R14_ruleA_m3.py`; logs `ruleA_*.log`)

Numbers: in §B.2(d). The logs:
* `ruleA_test_A7_w2_full.log`, `ruleA_test_A6_w3_full.log`, `ruleA_test_A7_w2_s0_s15.log`: the tests;
* `ruleA_negctrl.log`, `ruleA_noM3_cmp.log`: the controls;
* `ruleA_cmp_*.log`: the comparison with `15_gen`;
* `ruleA_mono2.log`: the degree filter;
* `ruleA_scan2_*.log`: the two-pair connectors;
* `ruleA_nodedup.log`, `ruleA_m3_readings.log`.

---

## F. Scripts and logs

* `checks/R14_prop11.py`: Prop. 1.1 decomposition test. Usage: `first FILE` or `brane FILE K M`.
* `checks/R14_identity.py`: Prop. 2.1 ingredients and identity.
* `checks/R14_kernel.py`: exact kernel of a higher component.
* `checks/R14_d5w5_lib.py`, `checks/R14_d5w5.py`: independent enumerator and exact solver; D_5 ω_5 step 0.
* `checks/R14_ruleA.py`, `R14_ruleA_mono.py`, `R14_ruleA_m3.py`: Rule A and M3 from the text.
* Logs: `checks/R14_logs/` (`load_*`, `prop11_*`, `identity`, `rerun_rdiv_*`, `rerun_norm_*`, `kernel_*`,
  `d5w5_*`, `ruleA_*`).
