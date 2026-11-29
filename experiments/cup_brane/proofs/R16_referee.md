# R16 — Referee report on `16_one_stack.md`

## REVIEW NOTES (keep at the top; updated after every statement)

* 2026-11-29: started. Reading background (README_FOR_PROVERS, PROOFS §1–2, 14 §§1–3, 12 §§1,2,6, 15 §1, 06, 11 Def 4.5).
* Scripts: `checks/R16_*.py`, logs `checks/R16_logs/`.
* Rule D implemented from the text alone (`R16_ruled.py`, driver `R16_batch_ruled.py`; infrastructure only
  14_onestack/14_rdiv). Findings so far:
  * literal text with `e` = leading coefficient of `P` (14's corrected convention): fails everywhere (8/8 at `2132`);
    with `e` = the `x_m`-coefficient of `Q` (= `(−1)^N` × that): passes. So 16's `e` is **not** 14's `e`.
  * (A2) as written (no degree filter) adds wrong children `D4∘swap(y,b)` with `ξ = a`: 9 of 25 test words fail
    (`R16_logs/ruled_testset_keep.log`). With 15's degree filter added: **25/25 exact**, negative controls detected
    (`R16_logs/ruled_testset_keep_deg.log`). Dropped candidates are exactly the shape `D4 + A2(·|a)`.
  * author's code `16_rules.OneTwin.completions` applies (A2) only to (A1)-children and their (A2)-descendants. My
    implementation with that reading (`a2only=1`) or with the degree filter = `16_rules` **term by term at every
    source of all 25 words** (`R16_logs/cmp_rules_deg.log`, `cmp_rules_a2only.log`; control: literal (A2) differs at
    74 sources, `cmp_rules_nodeg.log`).
  * 13 new one-twin words not used by the author (E_6 ω_1/ω_6 ×4, D_6 ω_6 ×4, D_7 ω_1, sl_8 ω_3 ×2, sl_9 ω_2 ×2; up to
    10 letters, up to 4 interlacings): my Rule D **exact 13/13**, every sign flip detected (`R16_logs/ruled_newwords.log`).
* **Lemma 3.3:** identity correct (checked); hypothesis `[h,g] = 0` **fails** at the twin levels with `γ_n ≠ 0`
  (`12432` inside `124321`: 8/16 sources; `1235432`, `123543` inside `12354321`: 32/64, 16/32), and there
  `Θ := F H^Y_div + H^X_div F ≠ 0` too (so "the γ_n part needs no 2-cell" is false); what holds is
  `[h,g] = ζγ_nΘ` (0 residual), which is what makes κ = −ζ⁻¹ω work. `[h,g] = −γ_n[h,Q_n]` (f central on C(u)), so
  the needed identity is the f-independent local identity `Ξ_n := ζ(F H^Y_div + H^X_div F) + [h, Q_n] = 0`.
  `R16_twocell.py`; κ divisions exact (no dropped terms). **Ξ_n = 0 at every source of C_R of all 25 test words and
  all 13 new words** (`R16_logs/xi_testset.log`, `xi_newwords.log`; the opposite sign fails at half the sources).
  Derived by hand: `d_R Ξ = Ξ d_L` always (from (★), naturality of Φ, (Div) on both sides, Q commuting with d_L, d_R).
* **Coordinator's question (front 18's claim on Lemma 3.3): verified.** Exact: `[h, x_a] = −ζh` at every source
  (6 words), hence `hg − gh = −g_a ζ h`; and `g_a = −γ_n e` (16's signed `e`; for N = 1 `Q_n`'s `x_a`-coefficient is
  `2e`) at all 50 twin levels of the 106 problems (`R16_levels.py`, log `levels.log`). So `[h,g] = 0 ⟺ γ_n = 0`:
  the lemma is **conditional, not vacuous** (its hypothesis holds at 15 of the 50 levels, among them the two levels
  where κ ≠ 0 was needed in the text's computation) and **false as used** at the other 35. What closes the recursion
  there is the local identity `Θ := F H^Y_div + H^X_div F = e·h` (equivalently front 18's `γ_nΘ = −g_a h`, or my
  `Ξ = 0`), **exact at every source of 6 + 25 + 13 words** (`theta_eh.log`, `xi_*.log`), unproved. The code
  (`16_dotrec.DotRec.kappa`) uses κ = −ζ⁻¹(hA+Bh) at every level regardless of γ_n and checks the result by direct
  composition, so "106/106" is a valid computation but not covered by Lemma 3.3.
* σ: ε has the closed form `ε(I) = (−1)^{Σ_{i∈I}(m−i+N_i)}` (fits 3/3 small words; derivation for δ₀ terms by hand);
  σ is an anti-automorphism on products of components (0 failures). Running on new words.
* Dot lemma log: 163 lines = 160 distinct tests (3 duplicates `M=1`), 27 decided by degree alone (0 unknowns);
  the run `3214`+`2` crashed (not a valid word); over ℚ, not ℤ.
* σ on the 13 new words (`sigma_newwords.log`): σ(d) = εdε 13/13 (0 bad), ε = `(−1)^{Σ_{i∈I}(m−i+N_i)}` 13/13,
  anti-automorphism 0 failures, R_div σ-self-dual 13/13, Rule X′ exact 13/13 (without ε fails, except 64534213 where
  the control is uninformative).
* §2 exact splitting recounted from the JSON alone (`R16_split.py`, `split.log`): 83 components, 19 skipped, **0 not
  split**; AB 11002 (1048 p-exch.), BC 11195 (1325) = the author's; BB counts differ (mine per monomial: 25854 / 27558;
  the author's logs per klrw term: 20922 / 21452); the logs sum to **64 571**, the text's "72 607" matches nothing,
  and the "+ … with p exchanged" are subsets, not addends (cosmetic).
* Negative claim 144/528 (and 15/66) reproduced (`R16_mu0div.py`, `mu0div.log`); the missing factors are the
  colour-4 part of μ₀ (`r_4²t_43t_45` 64 terms, `r_4t_45` 48, `r_4t_43` 32). It is a statement about N's representative,
  not about the homotopy class: "explains 14's failure" is not established.
* §4: "A→C occurs in every higher component" is false at the 3 non-root order-2 components of sl_5 ω_2 (8→5, 4→1,
  8→4); motif counts reproduce from logs; the motif test checks shape only.
* Port reruns (author's `16_port.py`, `R16_logs/port_rerun_*.log`): sl_4 ω_2 6/6, D_4 ω_3 8/8 (all sources,
  H_0, negctrl detected, other s_X fails), sl_5 `S_9→S_8` data chain 64/64, D_5 ω_1 step 0 256/256 — all = author's
  logs. **New negative control:** the same S_9→S_8 step with Rule X instead of Rule X′ (`XRULE=X`) fails at 12/64.
* The port uses 12's default chains, whose words at the failing steps D_5 ω_5 step 2/3 (`43523412`, `43523124`) and
  sl_7 ω_2 step 0 (`5645342312`) are **not** in any author log (the text's "one-stack data exact" refers to the data
  chains `43215342`, `43215324`, `5432651432`). My Rule D on them: 3/3 exact, negctrls detected
  (`ruled_defaultchain.log`); full datum (`16_dotrec`) and Ξ running.
* Own Prop. 1.4 solver: **143/143 agree** on 5 new prefixes (E_6 ×2, D_6 ω_6, sl_8 ω_3, sl_9 ω_2), 20 of them
  decided by degree alone (`dotlemma_new.log`).
* Two-twin σ claim (`R16_twotwin_sigma.py`, `twotwin_sigma.log`): `345234123` R̃ anti-chain at 256/256 and
  `εσ(R̃)ε = R̃` at 256/256 (without ε: 140 differ) — **confirmed**. (At the D_5 ω_5 piece the test is meaningless: σ
  maps the piece to its complement; the text does not claim it there.)
* Default-chain full datum `43523124` (D_5 ω_5 step 3): exact (dot lemma and datum, 128 sources).
* Default-chain `5645342312` (sl_7 ω_2 step 0): full datum exact (dot lemma 512/512, datum 0 failures). Ξ = 0 and
  `Θ = e·h` exact on the 3 default-chain words (`xi_defaultchain.log`). Totals: Ξ = 0 on 41 words, `Θ = e·h` checked
  directly on 9.
* Report complete (2026-11-29).

---

## A. Summary verdict

**No fatal error.** I re-derived or re-computed every [proved] statement and every main computed claim. Three
points matter for the agents building on 16.

1. **Lemma 3.3 (the 2-cell) is correct but conditional, and it does not cover how it is used.**
   * Its hypothesis `[h,g] = 0` holds exactly when `γ_n = 0`. In general `hg − gh = −g_aζh` and `g_a = −γ_n e`.
   * Its hypothesis fails at 35 of the 50 twin levels of the 106 problems of Computation 3.5.
   * There the recursion closes because of a second identity, `F H^Y_div + H^X_div F = e·h`. This identity is not in
     the text, and the text's sentence "the γ_n-part … needs no 2-cell" is false. I verified the identity exactly
     at every source of 41 words (directly on 9, via the equivalent `Ξ = 0` on the rest), but it is not proved.
   * "106/106" is a correct computation by direct composition, but it is not a consequence of the lemma.
   * Front 18's claim is correct (§E).
2. **Rule D cannot be implemented correctly from the text as written.** Two clauses are missing or ambiguous.
   * `e` is the `x_m`-coefficient of `Q`, which is `(−1)^N` times 14's `e`. Def. 1.2 cites 14 for
     `Q = e x_m + c_0`, but the corrected 14 has `Q = (−1)^N(e x_m + c_0)`. With 14's `e`, Rule D fails at every
     source of `2132` (8/8), the only word I tried this way: D1 and D2 change sign.
   * (A2) must act only on the terms produced by (A1) and, recursively, by (A2). Equivalently, it needs 15's degree
     filter. Read literally (on D3 and D4 too), it adds wrong-degree children `D4∘swap` and fails at 9 of the 25
     test words.
   * With these two repairs, my implementation from the text equals `16_rules.py` term by term at every source of
     the 25 test words. It is exact on 13 new words: types E_6, D_6 ω_6, D_7, sl_8 ω_3, sl_9 ω_2, up to 10 letters,
     up to 4 interlacings. Every sign flip is detected.
3. **The negative and interpretive claims say more than the data show.**
   * The count "144 of 528 not divisible by μ₀" reproduces, but it describes N's representative of the edge, not
     its homotopy class. It does not "explain" 14's failure.
   * "A→C occurs in every higher component" is false at 3 components.
   * The §4 motif analysis is a shape test only. "This explains why they depend on the chains" is not shown.

Everything else checks out:
* the splitting (Div)+(Dot);
* the `N = 0` slots of the recursion;
* σ (for which I give a closed form of `ε`);
* the exact splitting of the 83 components (recounted from the JSON alone);
* Prop. 1.4 (my own complete-ansatz solver on new words);
* the port logs.

There are some count and labelling errors (§C.3).

## B. Verdicts per statement

### B.1 §1 definitions

* **Def. 1.1 (rightward edge): correct.**
  * Cosmetic: "homogeneous of the degree `o_R`" means "a degree-preserving map shifted by `o_R`".
  * The bare-move normalisation is consistent with 14 Def. 3.2. The bare coefficient of `R_div` is 1 by
    construction: the bare part of `Ψ` has coefficient `ζ′`.
* **Def. 1.2: repairable inconsistency with 14 (sign of `e`, `c_0`).**
  * 16 uses `e := x_m`-coeff`(Q)` and `c_0 := Q − e x_m`. For `N = 1` these are `−e_14` and `−c_0^{14}`.
  * This is the convention of `16_lib.Bigons.e_c0` and of Rule D's D1 and D2.
  * Proof that it matters: with `e = lc(P)`, my Rule D fails at 8/8 sources of `2132`.
  * Repair: define `e`, `c_0` as the coefficients of `Q` and say that they are `(−1)^N` times 14's.
  * Note the consequence: in §3.5, `λ = e_Y m/g` and `μ = e_X m/g` use the **unsigned** monomials (16_port
    `normalisations` takes `monomials()[0]`), and `s_X = (−1)^{N_X+N_Y}` compensates for this.
  * The centrality claim for `c_0` is correct: it is symmetric in each colour of `w'`, because `P` does not depend on
    `x_a` and the divisor is symmetric in the twins. For `N = 1`, Euclid gives `Q = −e_P x_m − 2e_P x_a − p_2` exactly,
    so the `x_a`-coefficient of `Q` is `2e`. This fact is used in §E.
* **Def. 1.3: correct up to notation.** `e′` is undefined (it is the `e` of the left stack). Its sign is 16's.
* **Splitting `H^Y = μH_div − 1⊗K`: correct (proved, one line).** "(Div) ⇒ a Y-datum with normalisation μ exists iff
  `μc_0 ≃ 0` on `C_L`" is correct for a fixed normalised `R`. "For every edge homotopic to it" is also correct: if
  `R′ = R + d_Lκ − κd_R`, then `R′F = RF + [d_L, κF]`, because `d_RF = −Fd_L`.
* **Consistency with 14 Prop. 1.1 as corrected: yes.**
  * 16 uses only the main statement and its converse.
  * In `16_port.py` the Y-side sign `(−1)^{|U∩J|}` is exactly 14's `ι`. The X-side `(−1)^{|K|}` equals `ι` up to a
    global sign (`K = (U2∩J) ∪ {m}`).
  * The relative sign `s_X` is fitted, not derived (as the text says).
* **"What is forced" table: correct as computed** (spot-checked against `dims.log`).
* **Prop. 1.4 [computed]: correct for what was computed, with three repairs.**
  * The counting: 163 log lines are 160 distinct tests (`M = 1` is tested twice where `M_pred = 1` or
    `M_pred/v = 1`), and 27 of them are decided by degree alone (no unknowns).
  * One run (`3214`, next letter 2) crashed: `32142` violates the pairing identity. The "9 words" exclude it, but
    the batch script still lists it.
  * The solver works over ℚ, not ℤ: say "over `ℚ[r,t,u]`".
  * My own complete-ansatz solver (`R16_dotlemma.py`, built on `06_lib.ChainMapSystem`, not on `16_dims`)
    reproduces the unknown counts at `12432`. On new words it agrees in every test (§D.4).

### B.2 §3.0 and the [proved] parts of the recursion

* **Slots with `N_n = 0`: correct as written.** I checked every claim.
  * `F_n = X_n = Φ_n`: no pair `(a, n)` exists.
  * `R_n = Ψ_n` is anti-chain, by naturality.
  * `Ψ_nX_n = X_nΨ_n = P_n = Q_n` (product rule).
  * `κ = 0`: `BΦ = ΦA`, so `FA − BF = 0`.
  * The block computation: `[D,K]_{RR} = γ(FR + [d_R,H^X]) + g`, `[D,K]_{LL} = γ(RF + [d_L,H^Y]) + g`,
    `[D,K]_{LR} = γ(d_LR + Rd_R)`, `[D,K]_{RL} = d_Rκ + κd_L + FK_{LL} + K_{RR}F`.

  *Small gap:* the text must say why `g = f − γ_nQ_n` is central on `C(u′)`, because the recursion needs it. Lemma 4.1
  of 14 does not say this. It holds for two reasons:
  * the constant term of `Q_n` is central (Def. 1.2);
  * colour `c(n)` has either no strand in `u′` or the single strand `a`. For `N_n = 0` the pairing identity gives
    `A_n = 1 − δ`, so the bigon partner `y` is the only strand of its colour in `u′`.
* **Lemma 3.3: correct as stated, but conditional. Its use in §3.4–3.6 and §5 is a repairable gap.** Details in §E.
  * The identity `ζ(BF − FA) = [h,g] − (d_Rω + ωd_L)` is proved correctly. I re-derived it, and it holds exactly at
    every source (`R16_twocell.py`, column "Lemma-3.3 identity").
  * *Hypotheses.* "Multiplicity ≤ 2 of `c(n)`" is redundant. It is automatic for `N_n = 1` if `u = w_{≤n}`, and the
    commutation of `ζ` with `A, B` is 06 Prop. 4.4 for any multiplicity.
  * `[h, g] = 0` is exactly what the conclusion needs. Since `[h,g] = −g_aζh` and `g_a = −γ_ne`, it holds iff
    `γ_n = 0`.
  * At `γ_n = 0` the block equation is exactly `d_Rκ + κd_L = BF − FA`, so the lemma is right there. At `γ_n ≠ 0`
    the block is `BF − FA − γ_nΘ`, and the lemma says nothing about it.
* **§3.6 scope: incomplete.**
  * *Not covered* should also list "a slot of a prefix with two earlier twins". `DotRec` raises `N ≥ 2` there.
  * This affects 2 steps of D_5 ω_5 (0 and 19, also without a free linker) and 4 steps of sl_7 ω_3 (1, 3, 53, 57),
    which have `N_X, N_Y ≤ 1`.
  * The steps of the §3.5 table are not affected.

### B.3 §3.1 Rule D and §3.2′ σ

* **Rule D: correct after two repairs to the text** (A.2). Repaired text for (A2): "(A2) applies to every term
  produced by (A1) and, recursively, by (A2); it does not apply to D1–D4 themselves." Equivalently: "drop children
  whose degree is not `D(I) − D(J) + o_H`". The dropped candidates are exactly `D4∘swap(y,b)` with `ξ = a`. They are
  undotted children with the inner connector, i.e. 15's degree filter.
* Other clauses I had to fill in. They are harmless, but should be stated:
  * "`z′` the other linker" presupposes exactly two linkers. That follows from the pairing identities at `m` and `a`
    (`A_m − A_a = 2`).
  * "twin pair" means consecutive same-colour slots.
  * In (A2), "`J′`" may be read before or after the swap: the count of `i` strictly between `y` and `b` is the same.
  * "ξ outer member of its pair" means the 2-cycle of the child containing `ξ`.
* **σ(d) = εdε: correct as computed** (40/40 by the author; 25 + 13 by my rerun, including type E and D_6 ω_6).
  * Improvement: `ε(I) = (−1)^{Σ_{i∈I}(m − i + N_i)}` up to a global sign, where `N_i = #{a < i : c(a) = c(i)}`. It fits
    all 38 words.
  * For the `δ₀` terms it follows by hand. The Koszul sign of mover `j` changes by `(−1)^{m−j}` under `I ↦ I^c`, and
    `σ` contributes `(−1)^{N_j}` from the same-colour crossings of `m_j`. A proof for the pair terms is still missing.
  * I also checked that σ as implemented is an anti-automorphism: `σ(xy) = σ(y)σ(x)` on about 1200–2300 products of
    actual components per word, with 0 failures.
* **(c) formal given (a), (b), Rule D: correct.** I re-derived it. σ anti-automorphism, `σ(RF) = εFRε`,
  `σ(d_L) = εd_Rε`, and `σ` fixes labelled polynomials (`std(I)` reversed is `std(I^c)`, labels preserved). It also
  shows that the X-side bigon is the same `Q`.

### B.4 Computed claims

| claim | verdict | how checked |
|---|---|---|
| 83 components split exactly (no AC, mix, BB-0) | **correct** | own pure-JSON recount (§D.1); term totals in the text wrong (cosmetic) |
| Rule D 25/25, 19 unfitted | **correct** (given the repairs of A.2) | own implementation from the text, term-by-term = author's |
| Rule D / X′ on 46 words without data | consistent (not rerun; my own 13 further words pass) | — |
| `H^X_div = εσ(H^Y_div)ε` 40/40 | **correct** | rerun on 25 + 13 words |
| recursion 106/106 | **correct as a computation**; not covered by Lemma 3.3 at 35 of its 50 twin levels | logs; my level analysis; Θ = e·h identity |
| dot-lemma criterion 163/163 | **correct**, but 160 distinct, 27 trivial | log analysis; own solver: 143/143 on 5 new prefixes |
| whole steps (§3.5 table) | **correct** | rerun of sl_4 ω_2, D_4 ω_3, `S_9→S_8`, D_5 ω_1 step 0 = logs; sl_6 ω_2 20/20 read from the logs; Rule X control fails (§D.6) |
| D_5 ω_5 step 3 / sl_7 ω_2 step 0 one-stack data exact | correct for the **data-chain** words; the generator's default-chain words were untested; I tested them (§D.7) | — |
| two-twin edge σ-self-dual (scratch) | **correct** | §D.8 |

### B.5 Negative claims (§5 item 1, §4)

* **"`G_BC/μ₀` not polynomial, 144 of 528 (15 of 66 at `435234123`)": the count reproduces; the interpretation is an
  overstatement** (repairable).
  * The non-divisible terms lack exactly the colour-4 part of `μ₀`: `r_4²t_43t_45` (64 terms), `r_4t_45` (48),
    `r_4t_43` (32). They are dot-free and spread over source sizes 1–7.
  * The count concerns N's representative. A homotopic representative `G_BC + d_Lκ − κd_R` might be divisible.
    The structured ansatz of 14 found none, and the complete-ansatz run timed out.
  * So "the normalisation enters the edge itself, which explains 14's failure" should read "is consistent with".
  * The 528 terms add up (64+64+64+80+256).
  * The σ-self-duality of the two-twin edge was a scratch check with no log. My rerun confirms it (§D.8).
* **§4 verdict on "coherent dots": the text claims more than the data show** (repairable).
  * "A→C occurs in every higher component of every brane" is false at the 3 non-root order-2 components of
    sl_5 ω_2 (`8→5`, canon `4→1`, canon `8→4`; `higher_A4_w2*.log`). It holds at all 108 others.
  * The motif counts reproduce from `16_higher.py --motif` (18/18; 24, 24, 48; 40 of 108 and 40 of 114; 19/19 at
    order 4; negative control 533/1983). But the motif is a support/shape class, coefficients are not compared, and
    26% of the root terms have it too.
  * "This explains why they depend on the chains" and "the second-order component is (in shape) the homotopy between
    them" are not established. Neither is "the movers only change region (B, passive)": the code does not check the
    movers.
  * The final sentence ("a heuristic, consistent with all stored data") is right. But "consistent" carries little
    weight, because no quantitative prediction was tested.

## C. Errors

### C.1 Fatal
None.

### C.2 Repairable
1. **Lemma 3.3 used beyond its hypothesis** (§3.4 "Computation", §3.6 step 2, §5 "Proved").
   * The hypothesis `[h,g] = 0` holds iff `γ_n = 0`: 15 of the 50 twin levels in the 106 problems.
   * The sentence "the γ_n-part … needs no 2-cell in any case met" is false: `Θ ≠ 0` at half of the sources.
   * *Repair:* restate the lemma for arbitrary `g`, adding `Θ`. Then κ := −ζ⁻¹ω solves the full block iff
     `[h,g] = ζγ_nΘ`, i.e. (since `[h,g] = −g_aζh`, `g_a = −γ_ne`) iff **`Θ = F H^Y_div + H^X_div F = e·h`** (or
     `γ_n = 0`).
   * Mark that identity [computed]: exact at every source of `C_R` for all 25 test words, 13 new words and 3
     default-chain words (directly, and via `Ξ = 0`; `theta_eh.log`, `xi_*.log`).
   * State in §5 that the recursion is proved only through slots with `N_n = 0` and through twin slots with `γ_n = 0`.
   * Partial result towards a proof: `d_RΞ = Ξd_L` for `Ξ = ζΘ + [h,Q_n]` (§E).
2. **Rule D, (A2), scope** (A.2). Add "only on (A1)- and (A2)-children" or the degree filter.
3. **Def. 1.2, the sign of `e` and `c_0`** (B.1). This changes the coefficients of D1 and D2 by `(−1)^N`.
4. **§3.6 "Not covered"**: add prefix slots with `N_n ≥ 2` (D_5 ω_5 steps 0, 19; sl_7 ω_3 steps 1, 3, 53, 57).
5. **§5 item 1 / §4 interpretations** (B.5).
   * "explains" should be "is consistent with".
   * "A→C in every higher component" should be "in every root higher component".
   * Coefficients of the motif should be compared, or the claim restricted to supports.
6. **Prop. 1.4**: replace "over `ℤ[r,t,u]`" by `ℚ[r,t,u]`.

### C.3 Cosmetic
* §2:
  * "72 607 classified terms" is wrong: the logs sum to 64 571 for AB+BC+BB^X+BB^Y.
  * The "+ … with p exchanged" numbers are subsets, not addends.
  * "sl_6 ω_2 step 0 `5432651432`" should be sl_7 ω_2 step 0. `43251432` is sl_6 ω_2 step 0 with the data chain;
    `45342312` is the default chain.
* §2/§3.1 name the D_5 ω_5 step 3 word `43215324` (the data chain), while 14 has `43523124` (default chain): say
  which chain.
* §3.5 "their one-stack data are exact (`43215324`, `5432651432`)" concerns the data-chain words, but the port uses
  the default chains (`43523124`, `5645342312`), which the author never tested. I tested them (§D.7); say so.
* Prop. 1.4: "163 of 163" counts 3 duplicate tests. 27 tests have an empty ansatz.
* `16_dotrec` SUMMARY says "106 words with twins in the prefix" but counts all 106 problems. `DotRec.kappa` silently
  drops non-divisible terms and never reports `kappa_nondiv`. I checked that nothing was dropped (§D.3); it should be
  logged.
* "Checked at every level of the recursion": the code checks only the top level. Lower levels follow by injectivity of
  `ι_L` given (Div), but that is not a direct check.
* `16_higher.py --motif` prints "non-root" for the root components of the negative control.
* "Multiplicity ≤ 2" in Lemma 3.3 is redundant. `e′` in Def. 1.3 is undefined.
* §3.3 writes `H^X = M·H^X_div − K` and §3.4 writes `H^X = M·H^X_div + ι_R K`. The two `K`s differ by a sign
  (`16_hdiv.dot_part_R` versus `ι_R K(w′, ·)`, for which `[d_R, ι_RK] = −Mc_0`). State which `K` is meant.
* In §3.2′, `N = m+1` reuses the letter `N` (the twin count).

## D. What I tested independently

All exact over ℚ, by direct composition on the 06_lib cube unless said otherwise. Scripts are `checks/R16_*.py`, logs
`checks/R16_logs/`.

1. **Splitting (§2)** (`R16_split.py`, pure python on 15's JSON).
   * 83 components with `p` outermost, 19 skipped (as the author).
   * 0 AC, 0 mix, 0 BB terms with nothing else moving.
   * AB 11 002 / BC 11 195 terms, as the author.
2. **Rule D from the text** (`R16_ruled.py`, `R16_batch_ruled.py`, `R16_cmp_rules.py`).
   * The two readings of `e`; the three readings of (A2).
   * Term-by-term comparison with `16_rules.OneTwin` at all sources of the 25 words: 0 differences for the repaired
     readings, 74 for the literal one.
   * 13 new words: `13425465`, `134254365`, `1342543165` (E_6 ω_1), `6543245136` (E_6 ω_6); `64534213`, `643215432`,
     `645346213`, `6432154362` (D_6 ω_6); `1234567543` (D_7 ω_1); `321432564`, `567456324` (sl_8 ω_3);
     `213243564`, `786756435` (sl_9 ω_2).
   * All exact. Negative controls (sign of D1, D2, D3, D4, A1, A2): fail at 25–100 % of the sources.
3. **Lemma 3.3 and the recursion** (`R16_twocell.py`, `R16_levels.py`).
   * `[h,g]`, `Θ`, the residual `[h,g] − ζγ_nΘ` and the lemma's identity at the levels of `124321` and `12354321`.
   * `Ξ = 0` and `Θ = e·h` on 25 + 13 (+6) words, with negative controls.
   * `[h,x_a] = −ζh`; `g_a = −γ_ne` at all 50 levels; κ divisions exact.
4. **Prop. 1.4** (`R16_dotlemma.py`, own ansatz via `06_lib.ChainMapSystem`).
   * `12432` reproduces the author's counts.
   * New prefixes, `f = M·c_0` of the next slot with `M = 1`, `M_pred` and `M_pred/v`, and colour sums `M_c s_c`
     and `(M_c/v) s_c`:
     * `134254`+3 and `1342546`+5 (E_6 ω_1);
     * `643254`+3 (D_6 ω_6);
     * `5674534`+6 (sl_8 ω_3);
     * `786754`+6 (sl_9 ω_2).
   * **143/143 agree.** 20 of these tests have an empty ansatz.
5. **σ** (`R16_sigma.py`). 25 + 13 words:
   * σ(d) = εdε (0 bad components);
   * the closed form of ε (38/38);
   * the anti-automorphism property (0 failures);
   * σ-self-duality of `R_div` (38/38);
   * Rule X′ exact (38/38). Without ε it fails, except at `64534213`, where the control is uninformative.
6. **Port reruns** (the author's `16_port.py`, `port_rerun_*.log`), all equal to the author's logs:
   * sl_4 ω_2 6/6 and D_4 ω_3 8/8, at all sources, with H_0, the doubled coefficient detected and the other `s_X`
     failing;
   * sl_5 `S_9→S_8` with the data chain, 64/64;
   * D_5 ω_1 step 0, 256/256.

   *New negative control:* the `S_9→S_8` step with Rule X instead of X′ fails at 12/64 sources.
7. **The generator's own words at the failing steps.**
   * The port uses 12's default chains. At D_5 ω_5 steps 2 and 3 and sl_7 ω_2 step 0 the default-chain words are
     `43523412`, `43523124` and `5645342312`. They appear in no log of the author: §3.5's "one-stack data exact"
     refers to the data-chain words `43215342`, `43215324`, `5432651432`.
   * My Rule D is exact on all three (`ruled_defaultchain.log`).
   * The full one-stack datum (recursive dot lemma, 2-cell, Rule X′) is exact for `43523124` (128 sources) and for
     `5645342312` (512 sources) (`dotrec_default_*.log`).
   * Ξ = 0 and `Θ = e·h` hold on all three words (`xi_defaultchain.log`).
   * The two-stack runs at these steps are still too large for this machine (> 1000 vertices).
8. **Two-twin edge `345234123`** (`R16_twotwin_sigma.py`).
   * The stored `R̃` is anti-chain at 256/256 sources and σ-self-dual at 256/256, as the text claims from a scratch
     check.
   * Without ε, 140 sources differ.
9. **Negative claims.** `R16_mu0div.py` (144/528, 15/66 and the missing factors); `16_higher.py` logs (A→C, motif).

## E. The coordinator's question (front 18 on Lemma 3.3)

**Front 18's claim is correct.**

*What holds exactly:*
* `hg − gh = −g_aζh` for `g` central on `C(u′)`, where `g_a` is its `x_a`-coefficient.
  * Proof: `g − g_ax_a` and `x_a + x_n` are central in the algebra of `u`.
  * Every term of `h` hands the strand of `n` to the slot of `a`, and the strand of `a` to the slot of `n`, without
    crossing it. So `h x_n^{tgt} = x_a^{src} h`.
  * Checked: `[h,x_a] = −ζh` at every source of 6 words.
* With `f` central on `C(u)` and `Q_n = e x_n + 2e x_a + …` (N = 1, B.1), we get `g_a = f_a − γ_n·2e = γ_ne − 2γ_ne =
  −γ_ne`. Checked at all 50 levels.

*Status of Lemma 3.3:*
* **Neither vacuous nor false; conditional.** Its hypothesis holds iff `γ_n = 0`, and then the conclusion is right
  and is the full block equation.
* This is the case of the two levels the text cites for κ ≠ 0 (`345234` in sl_6 ω_3 step 1, `4321532` in D_5 ω_5
  step 3). All 15 levels with `γ_n = 0` are of this kind.
* At the 35 levels with `γ_n ≠ 0` the hypothesis fails. With the corrected commutator, κ = −ζ⁻¹ω solves
  `d_Rκ + κd_L = BF − FA + g_ah`. The block needs `BF − FA − γ_nΘ`.
* So one needs `γ_nΘ = −g_ah`, i.e. front 18's identity. Equivalently `Θ = e·h`, which is independent of `f`: it is
  a statement about the slot alone.
* It holds exactly at every source of all 41 words I tested. It is **unproved**.

*What "106/106" uses:* not the lemma.
* `16_dotrec.DotRec.kappa` applies κ = −ζ⁻¹(hA+Bh) at every twin level, whatever `γ_n` is, and checks
  `[D,K] = f` and the datum by direct composition.
* So the 106 computations are valid. Their success at the 35 levels with `γ_n ≠ 0` is evidence for `Θ = e·h`, not
  an application of Lemma 3.3.

*Towards a proof of `Θ = e·h` (derived here, not in 16).* Put `Ξ := ζΘ + [h,Q_n] = ζ(Θ − e·h)`. Then
`d_RΞ = Ξd_L`. The ingredients:
* multiply (★) by `Q_n` on both sides, using that `Φ` commutes with labelled `Q_n` and that `Q_n` commutes with
  `d_L, d_R`;
* subtract `F(Div_Y) − (Div_X)F`, which gives `ζ(FQ − QF) = −d_R(ζΘ) + (ζΘ)d_L`.

So `Θ − e·h` is an anti-chain-type cycle `C_R → C_L`. A degree or uniqueness argument for such cycles would prove the
identity.
