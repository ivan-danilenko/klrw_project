# 33 — The leading-state rule (Conjecture 29.A) when a root repeats

## RESUME NOTES (keep at the top)

* 2026-12-01 ≈ 14:10 started. Read: R29 §§0–2.5, §§5–7; 29 §1, §5 (Def. 29.2, Conj. 29.A, Lemma 29.4 = R29.1 with
  proof, Thm 29.B); 30 §0 (Thm 30.1), §§1.1–1.4, Lemma 30.5, Prop. 30.6, Lemma 30.7″.
* Sources (arXiv e-prints = latest versions, scratchpad `33_sources/`): KR 0909.1984v1 (only version), Kleshchev
  1210.6556v2, McNamara 1207.5860v3, BKM 1210.6900v4, Leclerc math/0209133v3, HMM 0912.2067v2 (HMM not used). What was
  read verbatim, with theorem numbers checked against these TeX files: §1.5 table.
* ≈ 14:20 predictions P33.1–P33.4 recorded (§P) before any computation; ≈ 14:50 P33.5.
* ≈ 14:30–15:00 computations (all mine, all finished unless listed under "Running"): `checks/33_lib.py`, `33_sweep.py`,
  `33_cases.py`, `33_scope.py`, `33_minuscule.py`; logs `checks/33_logs/`. Batch 1 (sweeps) finished; the E_7 part of
  batch 1 was stopped by me (too slow as designed) and replaced by `33_minuscule.py` (batch 2). 29's `29_tri.py` run once
  on D_5 ω_5 with order (2,4,5,1,3) (output in `checks/33_data/`), P33.5 confirmed.
* **FINISHED ≈ 15:40.** Write-up complete — §0 (theorem + scope), §P outcomes, §§1–12. Coordinator's message of ≈ 15:00
  (29 repaired; use 29 §5's Conjecture 29.A and Lemma 29.4; repeated-root D_6 ω_6 labels without evidence; KR ordering vs
  colour numbering) addressed in §§6, 8. Batch 2: D_7 ω_7, E_7 ω_7, D_8 ω_8 all orders finished (0 failures); the D_9
  sample was stopped by me after 2000 orders (0 failures), D_10 not run.
* **Nothing of mine is running.** (Process 87428, a `22_watch.py` of front 32, `32_phirule.py`, is not mine and was not
  touched.)
* **[after R33] 2026-12-01 ≈ 17:35 revision started** by the fixer after the referee report `R33_referee.md` (verdict: no
  mathematical error; six minor defects E1–E6; repair list R1–R8 in R33 §11). Items R1–R7 and the wording table of R33 §9
  are handled here — see REVISION NOTES below (one line per item: applied / not applied, and why). R8 concerns the status
  file and is not part of this file. Every change in the text is marked "[after R33]"; weakened or corrected statements
  are kept on record. No new computation was run for the revision (only reads of the KR TeX and of R33's logs).
* **[after R33] ≈ 17:40 revision FINISHED.** R1–R7 and the §9 wording items applied (none declined); see REVISION NOTES.
  Only this file was edited. **Nothing of mine is running** (I started no process; `R32_inj.py` and other jobs are not
  mine and were not touched).

## REVISION NOTES (after R33)

* R1 (E1, graded product formula of §0(a)) — **applied**: Prop. 33.4 has a new item (iii′) (graded statement and proof),
  and §0(a) now cites (iii′) and keeps on record that the first version proved the identity only at `q = 1`. I checked
  R33's one-line argument myself before writing it as proved: exactness of `e(j)` on graded modules; exactly one
  composition factor contributes to `e(j)` ((i), (ii)); outer tensor products have total grading; `[j]! = ∏[j^{(k)}]!` as
  quantum factorials (Lemma 33.1); bar-invariance of `c_π` and of each `c_{π_k}` (Prop. 33.3 applied to `π` and to each
  `π_k`); `∏c_{π_k} ≠ 0` — so `q^{s}P = q^{−s}P` forces `s = 0`. No gap found.
* R2 (E2, "the extremal-word route fails" in §0, §8(b), §10) — **applied**: a marked qualification after each of the three
  passages (original wording kept): the failures are general; in the six project cases every root with `2γ ≤ ν` has a
  homogeneous cuspidal in every order (the referee's computation, attributed), so the route fails there only for roots
  needed with `m = 1`. I added, from 33's own §7.2 table, that outside the six cases neither-side extremality does occur
  for roots with `2γ ≤ ν` (`E_7 ω_7` 380, `D_8` spin 832, `D_9` sample 210 pairs) — so the qualification is stated for the six
  cases only, not "for the project's types" in general; and that Kleshchev's affine hypothesis remains an objection.
* R3 (E3, outcome of P33.5) — **applied**: §P′ keeps the original sentence and adds the reworded reading (confirms
  Lemma 33.6 and the dictionary for a non-homogeneous cuspidal entering only with `m = 1`; not a test of `m ≥ 2`), with a
  pointer to the referee's `m = 2` stress test. The prediction P33.5 itself (recorded before the run) is unchanged. Also in
  §5 (Cor. 33.8, "Relation to the referee's route") a one-line pointer to the E2 qualification was added.
* R4 (E4, KR subsection numbers) — **applied** and **verified against the source** (the KR TeX `090910arxivsub.tex` in the
  scratchpad copy `R33_sources/kr/x/`, whose e-print has the same byte size as 33's own copy per R33): §3 subsections
  counted in the TeX — 3.3 "Basic representation theory" (definition of `P_L`), 3.5 "Induction and restriction", 3.6
  "Divided power functors" (`P(i^n) ≅ [n]!P(i^{(n)})`); "This will be done for a certain natural ordering on `I`" lies in
  §6.3 "Existence of cuspidal modules"; "From now on we always assume that the elements of `I` are naturally ordered" ends
  §8.2 "Natural orderings". Changed: (D1) §3.4→§3.6, (D3) §3.1→§3.3, (D6) §3.3→§3.5, §8(d) §6.2→§6.3; KR §8.2 added to (C6)
  and §8(d); old numbers kept on record. Not flagged by R33: §1.5's reading list "KR §§3.1–3.4" seems to be in the same
  shifted numbering; I annotated it rather than changed it (what was read is the author's record). The other KR
  subsection numbers in 33 (§3.2, §4.1, §4.2 `EQSh`, §5.1, §5.2, §6.1 `ECanBasisWeight`, §8.7 type D) are correct in the TeX.
* R5 (E5, §6 table header) — **applied** as worded in R33 §9; old header kept on record in the cell.
* R6 (E6, detection of a wrong Lyndon word, §7.1) — **applied**: a marked paragraph after the certificate bullet of §7.1
  (wrong character → certificate; wrong Lyndon word → `KeyError` crash of the co-standard step), attributed to R33 §6.
  *Fixer's remark, not refereed and not added to the text:* a run that passes the certificate also certifies the word.
  The recursion in `33_lib.System.__init__` builds `l` as `l(β_1)l(β_2)` with `l(β_1) < l(β_2)` both Lyndon, so `l` is
  Lyndon; (i) and (ii) make `l` the maximal word of a non-zero element of `f*`, i.e. good (KR §5.3, definition of good
  words, read in the TeX); and a good Lyndon word of degree `γ` is `l(γ)` ((W1)). So Lemma 33.9's tacit premise that the
  word in (ii) is the true `l(γ)` is met by every certified run.
* R7 (referee's finding and end-to-end tests, recorded as the referee's) — **applied**: new §7.3 "Computed by the referee,
  not by me" (attribution box; the finding of R33 §1.10/§5.2; the referee's recomputation in one line; the end-to-end tests
  of R33 §7/§13 with controls and the referee's coverage statement; pointers to `R33_referee.md` sections and to the logs in
  `checks/R33_logs/`, whose final lines I read to confirm the pointers). One-line pointers to §7.3 added after Prop.
  33.11 (§5) and after the project table (§6). Not added to 33's own claims, tags or Status as the author's results.
* R33 §9 wording table — row by row: §0(a),(b) dependency tag → **applied** ("proved modulo the literature listed in
  §11"; old tag kept on record; (b) says "modulo the same literature" and so follows); §0(a) graded formula → R1;
  §0(c) → no change (R33: "fine"); §7.2 "this proves" → **applied** ("establishes, by certified computation,"; old wording
  kept), and I added that for the `D_9` row this holds only for the sampled orders (a clarification, weaker, not flagged
  by R33); §P′ P33.4 → **not changed** (R33: "acceptable as is"); §0/§8(b)/§10 → R2; P33.5 → R3; §6 header → R5.
  Also §11 Status: "Not refereed" replaced by the referee's verdict, old line kept on record.
* R8 (status file) — not mine (the coordinator applies it).

---

## 0. Summary

**Theorem 33.0.** Let `g` be simply laced of finite type, `ω` minuscule, `ν = ω + ω*` (simple-root coordinates), and `<`
**any** total order on `I` (the alphabet). For a positive root `γ` let `l(γ)` be its good Lyndon word, `L_γ` the self-dual
cuspidal module of the KLR algebra `R(γ)` (Kleshchev–Ram §6), and `l(γ)⟨m⟩` the word in which every letter of `l(γ)` is
repeated `m` times.

**(a) The reduction [proved modulo the literature listed in §11; §§2–5].** *[after R33: the tag read "proved, modulo KR, BKM,
VV and 30 Thm 30.1", which names only part of the dependencies; the full list — including Leclerc Thm 28's proof, Rosso's
convexity (Leclerc Prop. 26, not proved there), Papi, McNamara's Thm 3.1 behind BKM Thms 2.8–2.9, BKM Cor. 4.3, 29 Lemma
29.4 and 30's own literature — is §11 ("Relies on", "Not checked"), which R33 §9 found complete.]* For every order, the triangularity part of
29.A holds. Conjecture 29.A holds for `(g, ω, <)` **if and only if**, for every non-simple positive root `γ` and every
`m ≥ 2` with `mγ ≤ ν`,
  `(U_root)(γ, m)`:  `dim e(l(γ)⟨m⟩) L_γ^{∘m} = (m!)^{ht γ}`  (ungraded dimension of a word space),
equivalently (Lemma 33.7): the only way to write `m·(1,…,1)` as a sum of `m` *pattern vectors* of `L_γ` (§5) is the trivial
one. For `m = 1` the condition always holds (Brundan–Kleshchev–McNamara Lemma 4.5: `κ_{l(γ)} = 1` for every order).
More precisely, for every Kostant partition `π = β_1^{m_1}⋯β_r^{m_r}` the coefficient of `b_π` in `θ^{(a_π)}` is the product
over the blocks of the coefficients of `b_{β_k^{m_k}}` in `θ^{(l(β_k)⟨m_k⟩)}` (Prop. 33.4(iii′)). *[after R33: in the first
version this graded identity was asserted here but Prop. 33.4 proved it only at `q = 1` (R33, E1); the graded argument has
been added as Prop. 33.4(iii′). The criterion above never depended on it: it uses only the value at `q = 1`.]*

**(b) Proved cases [proved, modulo the same literature].** `(U_root)(γ, m)` holds for all `m` whenever every simple root
occurs in `γ` with coefficient ≤ 2 and at most one with coefficient 2 (Prop. 33.11, a three-line lexicographic argument),
and whenever `L_γ` is homogeneous (more generally: `l(γ)` one-sided extremal, Cor. 33.8). Hence **29.A holds**
  (i) **for every alphabet order** in: every minuscule case of type A; `D_n ω_1` (all `n`); `D_4, D_5, D_6` with any
      minuscule `ω`; `E_6 ω_1, ω_6`. **This covers all six cases of the project — sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6,
      E_6 ω_1, sl_8 ω_4 — in every alphabet order** (in particular natural, reversed and every order 29 tested);
  (ii) for Kleshchev–Ram's natural order in every minuscule case of types A, D, E_6, E_7 (their cuspidal modules are
      homogeneous, KR Prop. 8.4; for D_n that order is the project's *reversed* alphabet `n < n−1 < ⋯ < 1`, §8(c)).

**(c) Computed [certified computation, §7].** The criterion of (a) holds — hence 29.A holds — for **every order** in
`D_7` (every minuscule `ω`), in **`E_7 ω_7`** (all 5040 orders) and in **`D_8` spin** (all 40 320 orders; `ω_7` by the
diagram automorphism); with (b) this means: **29.A holds for every alphabet order in every minuscule case of types A and E,
and of type D of rank ≤ 8** (modulo the literature and the certified computation). Further: a partial sample for `D_9`
spin — §7 table; and, beyond what 29.A needs,
for every root and every order of `A_5, A_6, A_7, D_4, D_5, D_6, D_7, E_6` (all `m`, by a peeling certificate). No
counterexample anywhere.

**(d) Open.** 29.A for general orders in `D_n ω_{n−1}, ω_n` with `n ≥ 9` (only a partial random sample of `D_9` computed):
Conjecture 33.C (§5), which would give it for all `n`. For `E_8` (no minuscule weight;
irrelevant to the project) `(f-UT)` is open for repeated roots with non-homogeneous cuspidals.

**What this means for the brief.** Lemma R29.1 is correct (checked line by line, §2). The referee's (R2) is literally KR
Lemma 5.9 (any order, any finite type). The referee's route through Kleshchev's extremal words is **not** the right
general criterion — `l(γ)` is extremal from neither side for some roots in 8 orders of `D_6`, 30 of `E_6`, 204 of `D_7`,
and Kleshchev's §2 is stated only for untwisted *affine* Cartan matrices — but the unit coefficient holds anyway; the
correct criterion is the pattern-vector condition of Lemma 33.7, an exact equivalence. *[after R33] Qualification (R33,
E2): the failures just listed are failures in general; they do not occur where the project needs `m ≥ 2`. For every root
`γ` with `2γ ≤ ν` in the six project cases, `L_γ` is homogeneous in every alphabet order (computed by the referee, R33 §5.2;
see §7.3 below), so there `l(γ)` is extremal from both sides and the extremal-word criterion (in its finite-type form, Cor.
33.8(3)–(4); Kleshchev's affine-type statements remain not citable as such) would suffice; in the six project cases the
route fails only for roots that 29.A needs with `m = 1`, where Lemma 33.6 settles them. Outside the six cases it does fail
for some roots with `2γ ≤ ν` (`E_7 ω_7`, `D_8` spin, the `D_9` sample; §7.2 table).]* The coefficients are more than
unit-triangular: `c_{ππ′} = dim_q e(j_π)L(i_{π′})/[j_π]!` (graded dimensions of word spaces of irreducible KLR modules, §9).

## P. Predictions, recorded 2026-12-01 ≈ 14:20 (before any computation of cuspidal characters)

Setting: `L_γ` the self-dual cuspidal module of the root `γ` for a total order `<` on `I` (KR §6), `w = l(γ)` its good
Lyndon word with maximal runs `x_1^{a_1}⋯x_b^{a_b}`, `w⟨m⟩ = x_1^{ma_1}⋯x_b^{ma_b}`. "Right-extremal": no word of `L_γ` ends
with `x_k^{a_k+1}x_{k+1}^{a_{k+1}}⋯x_b^{a_b}` (any `k`) and `dim e(w)L_γ = ∏a_k!`; "left-extremal" likewise with prefixes.
(U_root)(γ, m): `dim e(w⟨m⟩) L_γ^{∘m} = ∏_k (m a_k)!` (ungraded).

* **P33.1** Type A, every order: every `L_γ` has all words multiplicity one and no repeated letter, so both extremality
  properties and (U_root) hold for all `m` (this is a proof, not a prediction; the computation is a control).
* **P33.2** KR's natural orders (D_n: in the project's Bourbaki labels the order `n < n−1 < n−2 < ⋯ < 1`, i.e. the
  project's "reversed" alphabet; E_6: the project's natural alphabet): all `L_γ` homogeneous (KR Prop. 8.4), so
  extremal on both sides, (U_root) for all `m`.
* **P33.3** (genuine prediction, low confidence) For other orders in D_4, D_5, D_6, E_6 some cuspidal modules are not
  homogeneous, but `l(γ)` is still extremal from at least one side, and (U_root) holds for every `(γ, m)` with `mγ ≤ ν`
  in the project's cases — because 29 found 29.A true in D_5 ω_5 for three orders and in D_6 ω_6 for the natural order.
* **P33.4** `κ_{l(γ)} = [l(γ)]!` (KR's κ equals the product of the quantum factorials of the runs) for every root and
  every order in D_4–D_6, E_6 (no counterexample expected outside E_8).

**P33.5** (recorded 2026-12-01 ≈ 14:50, before the run) *Independent KLRW-level test on a non-homogeneous order.* 29's
own test `29_tri.py` (Gram series against 26's stored D_5 ω_5 family = canonical basis) with the order `(2,4,5,1,3)`
(non-homogeneous cuspidal for the highest root (1,2,2,1,1), `l = (2,3,5,4,2,3,1)`, right- but not left-extremal):
prediction **all 1630 labels unit-triangular**, the label ↔ class map bijective. (29 tested D_5 ω_5 only in the orders
natural, reversed and (3,1,5,2,4), all three with homogeneous cuspidals.)

### P′. Outcomes

* **P33.1 holds** (`33_logs/sweep_A{5,6,7}_*.log`: every order of A_5, A_6, A_7, every root homogeneous, both-sided extremal,
  peeling certificate, direct counts `m ≤ 3` resp. `2`: 0 exceptions). It is proved in §6.
* **P33.2 holds** (natural/reversed rows of the sweep logs; `E_7` natural and reversed: first two rows of the stopped run
  `33_logs/sweep_E7_sample_m2.log`, all 56 non-simple roots homogeneous).
* **P33.3 half right.** Non-homogeneous cuspidals do occur (D_5: 6 of 120 orders, D_6: 102 of 720, E_6: 248 of 720, D_7:
  1162 of 5040), and (U_root) holds in every computed case — but **"extremal from at least one side" is false**: a root
  extremal from neither side occurs in 8 orders of D_6, 30 of E_6, 204 of D_7 (always a root with `2γ ≰ ν` in the
  project's cases, where only `m = 1` is needed). The correct criterion is Lemma 33.7.
* **P33.4 holds**, and is a theorem for all orders (BKM Lemma 4.5, Lemma 33.6): `κ_{l(γ)} = 1`, and good Lyndon words
  never contain two equal adjacent letters in simply-laced types.
* **P33.5 holds** (`33_logs/tri_D5_w5_V2_o24513.log`): `UNIT-TRIANGULARITY D5_w5 V2: {'ok': 1630}; classes reached 1630 of
  1630` — an independent confirmation, at the level of the KLRW algebra and 26's certified family, on an order whose
  highest-root cuspidal is not homogeneous.
  *[after R33] Outcome reworded (R33, E3).* The sentence above is true but suggests more than the test covers. Correct
  reading: the run **confirms Lemma 33.6 (`κ = 1`) and the dictionary (§1.2) at the KLRW level for a non-homogeneous
  cuspidal, which enters D_5 ω_5 only with `m = 1`** (the highest root `(1,2,2,1,1)` has `2γ ≰ ν = (1,2,3,2,2)`). It does not
  exercise the root-power case `m ≥ 2` (Lemma 33.7, Prop. 33.11). A test of a non-homogeneous cuspidal with `m = 2` is the
  referee's end-to-end stress test (D_5, order `(2,4,5,1,3)`, `ν = 2·`highest root), recorded in §7.3.

---

## 1. Setting, conventions, and the cited statements

### 1.1 The statement to be proved

Words are tuples of letters of `I`; `<` is a total order on `I` and also the lexicographic order on words (a proper
prefix is smaller). For a word `j` with maximal runs `j = y_1^{r_1}⋯y_k^{r_k}` (`y_t ≠ y_{t+1}`) put `[j]! := ∏[r_t]!`
(quantum factorials), `θ_j := θ_{j_1}θ_{j_2}⋯` (one factor per letter, in reading order) and
`θ^{(j)} := θ_{y_1}^{(r_1)}⋯θ_{y_k}^{(r_k)} = θ_j/[j]!` (KR's convention `θ′_i` of KR §4.1). The project reads a state
right-to-left as a product (`F_{y_k}^{(r_k)}⋯F_{y_1}^{(r_1)}·1`); by **29 Lemma 29.4(d)** (`(f-UT)_β` is invariant under the
word-reversing anti-automorphism `σ` of `f`, which preserves `B(∞)`, Lusztig 14.4.3 as restated in Fang–He, cited in 30)
the reading direction does not matter, and below everything is in KR's reading.

For a Kostant partition `π = β_1^{m_1}⋯β_r^{m_r}` of `β` (distinct roots, `l(β_1) > ⋯ > l(β_r)`):
* `i_π := l(β_1)^{m_1}⋯l(β_r)^{m_r}` — the KR word (KR's highest word of `L(π)`);
* `j_π := l(β_1)⟨m_1⟩⋯l(β_r)⟨m_r⟩`, where `w⟨m⟩ := w_1^m w_2^m⋯w_n^m` — the **letter-wise word**; 29's `a_π` is `j_π` read with
  its maximal runs as divided powers, so 29's monomial is `θ^{(j_π)}` (up to `σ`). (By Lemmas 33.1 and 33.6 the maximal runs
  of `j_π` are exactly the letter blocks `x^{m_k}`.)
* `(f-UT)_π` (29 Lemma 29.4 / R29 Lemma R29.1): `θ^{(j_π)} = b_π + Σ_{σ ⊢ β, i_σ > i_π} c_{πσ} b_σ` for a bijection
  `𝒫(β) → B(∞)_β`, `π ↦ b_π`; `(f-UT)_β`: for one bijection, `(f-UT)_π` for all `π ⊢ β`.
* By **29 Lemma 29.4(c)** (checked in §2): Conjecture 29.A for `(g, ω, <)` ⟺ `(f-UT)_β` for every `β = ν − γ − γ′` (`ω − γ`,
  `ω* − γ′` weights of `V(ω)`, `V(ω*)`); this set of `β` contains `ν` itself and is contained in `{β ≤ ν}`.

### 1.2 KLR algebras: the dictionary between `(f-UT)` and characters

Work over an **algebraically closed field `F` of characteristic 0**. `(f-UT)` is a statement in `f`, so the choice of
field is ours. `R(β)` = the KLR algebra (KR §3.2). For simply-laced finite type all admissible choices of the polynomials
`Q_{ij}` give algebras isomorphic by rescalings fixing every `e(i)` (WebCB Lemma 8.9, as cited and used in 30 Lemma
30.7″(i)); such isomorphisms preserve characters, induction, restriction and classes, so KR's results (any field, their
`Q`) and Varagnolo–Vasserot's theorem (characteristic 0, geometric `Q`) are about the same algebra.

* **(D1)** [lit: KR Thm 4.2 (Khovanov–Lauda), §3.6 (divided power functors) *[after R33: was "§3.4"; corrected, E4]*; read verbatim] `γ : f_𝒜 ≅ [Proj R]`, `γ(xθ_i^{(n)}) = θ_i^{(n)}γ(x) :=
  [Ind(γ(x) ⊠ P(i^{(n)}))]`, and `P(i^n) ≅ [n]!·P(i^{(n)})`. Hence `γ(θ^{(j)}) = [Re^{(j)}]` with `Re^{(j)} :=
  Ind(P(y_1^{(r_1)}) ⊠ ⋯ ⊠ P(y_k^{(r_k)}))` and `Re(j) ≅ [j]!·Re^{(j)}`.
* **(D2)** [lit: Varagnolo–Vasserot arXiv:0901.3992 Thm 4.5, exactly as used and convention-checked in 30 Lemma 30.7″(ii),
  (iii); not re-read here] `γ` maps `B(∞)` bijectively onto the classes of the self-dual indecomposable projectives. For
  `b ∈ B(∞)` let `P_b` be that projective and `L_b` its (self-dual) head.
* **(D3)** [KR §3.3 *[after R33: was "§3.1"; corrected, E4]* (definition of `P_L`: `qdim HOM(P_L, S) = q^{−n}` if `S ≅ L⟨n⟩`, else 0), read; elementary] For a
  finitely generated graded projective `P`, `[P] = Σ_b qdim HOM(P, L_b)·[P_b]`; and `HOM(Re(j), M) ≅ e(j)M`. With (D1),
  (D2):
  `(∗)   θ^{(j)} = Σ_{b ∈ B(∞)} (qdim e(j)L_b / [j]!) · b`,  each coefficient `= qdim HOM(Re^{(j)}, L_b) ∈ ℕ[q^{±1}]`
  (`q` = KR's `q` = Lusztig's `v^{−1}`; only bar-invariant statements are used below, so the identification of `q` is
  immaterial).
* **(D4)** [lit: KR Thm 7.2 (i)–(iv), Lemmas 5.6, 5.7; read verbatim] The self-dual irreducible `R(β)`-modules are the
  `L(i_σ)`, `σ ∈ 𝒫(β)`; `i_σ` is the **highest word** of `L(i_σ)` (every word `u` with `e(u)L(i_σ) ≠ 0` satisfies `u ≤ i_σ`) and
  `qdim e(i_σ)L(i_σ) = κ_{i_σ}`. **Define `b_σ ∈ B(∞)_β` by `L_{b_σ} ≅ L(i_σ)`** — a bijection `𝒫(β) → B(∞)_β` (KR (iv), (D2)).
* **(D5)** [lit: KR Cor. 4.6 = Khovanov–Lauda Lemma 2.20, and KR's quantum shuffle formula in §4.2 (TeX label `EQSh`) with the remark of KR
  §5.2 that shuffles are counted as permutations; read verbatim] `ch(M_1∘⋯∘M_m) = ch M_1 ∘ ⋯ ∘ ch M_m`; at `q = 1`:
  `dim e(v)(M_1∘⋯∘M_m) = Σ_{(S_1,…,S_m)} ∏_t dim e(v|_{S_t})M_t`, over ordered set partitions of the positions of `v` with
  `|S_t| = ht(deg M_t)`.
* **(D6)** [lit: KR §3.5 (induction and restriction) *[after R33: was "§3.3"; corrected, E4]*, read] `Ind` is left adjoint to `Res`; `Res_{β_1,…,β_r}M = e_{β_1,…,β_r}M`, so
  `e(u^{(1)}⋯u^{(r)})Res M = e(u^{(1)}⋯u^{(r)})M` for words `u^{(k)}` of degree `β_k`.
* **(D7)** [lit: BKM, paragraph after Thm 2.9, citing Khovanov–Lauda Cor. 3.9; read in BKM, KL not read] irreducible KLR
  modules are absolutely irreducible; hence the irreducible graded `R(β_1)⊗⋯⊗R(β_r)`-modules are the `L(i_{τ_1})⊠⋯⊠L(i_{τ_r})`
  (standard; used without comment in KR's proof of Thm 7.2 and in McNamara §3).

### 1.3 Good Lyndon words, the Lyndon order, cuspidal modules

* **(W1)** [lit: KR Lemma 5.6 (= Leclerc Prop. 17), Lemma 5.7 (= Leclerc Prop. 18); Chen–Fox–Lyndon uniqueness of the
  canonical factorisation, KR §5.1] Good words of degree `β` ↔ `𝒫(β)` via `σ ↦ i_σ`, **injective**; `l : Φ⁺ → {good Lyndon
  words}` is a bijection; the *Lyndon order* on `Φ⁺` is `δ < δ′ ⟺ l(δ) < l(δ′)`.
* **(W2)** [lit: Leclerc Prop. 25 (recursion `l(β) = max{l(β_1)l(β_2) : β_1+β_2 = β, l(β_1) < l(β_2)}`) and the proof of
  Leclerc Thm 28 (the co-standard factorisation `l(β) = l_1^*l_2^*` — `l_1^*` the longest proper Lyndon left factor — has
  `l_1^* = l(β_1^*)`, `l_2^* = l(β_2^*)` with `β_1^*` the **largest** `β_1` over pairs `β_1 + β_2 = β`, `β_1 < β_2`); read verbatim.]
* **(W3)** [lit: KR Lemma 5.8, read; its proof uses Leclerc §4.5: the Lyndon order is convex (Leclerc Prop. 26, attributed
  to Rosso) and comes from a reduced expression of `w_0` (Papi)] If `β > γ_1 ≥ ⋯ ≥ γ_r` then `nβ ≠ γ_1 + ⋯ + γ_r` (`n ≥ 0`).
* **(W4) = the referee's (R2)** [lit: **KR Lemma 5.9**, read verbatim: "`i(β)^n` is the smallest good word in `W^{nβ}`"; any
  finite type, any order] Re-proved in Lemma 33.2 without KR's appeal to Melançon.
* **(C1)** [lit: KR Lemma 6.4] `ch L_β = b*_{l(β)}` (dual canonical basis element, Leclerc's labelling by max words).
* **(C2)** [lit: KR Lemma 6.6, Thm 7.2(v)] `L_β^{∘n}` is irreducible with highest word `l(β)^n`; `L(l(β)^n) = L_β^{∘n}` up to shift.
* **(C3)** [lit: KR Thm 7.2 and its proof; Lemma 7.1] `L(i_π)` is the head of `Δ(i_π) := L_{β_1}^{∘m_1}∘⋯∘L_{β_r}^{∘m_r}⟨s(i_π)⟩`.
* **(C4)** [lit: KR Lemma 6.2 = Leclerc (19)/(kprod)] `κ_{i_π} = ∏_k κ_{l(β_k)}^{m_k}[m_k]!`, in particular `κ_{i_π} = ∏_k κ_{l(β_k)^{m_k}}`.
* **(C5)** [lit: BKM arXiv:1210.6900v4 — §2.5 before Thm 2.8 ("our conventions for the ordering ⪯ are consistent with the
  notation in [KR2]; the ordering in [Mac] is the opposite"), §2.4 definition of Kostant partitions (`λ_1 ⪰ ⋯ ⪰ λ_l`), §2.5
  `\bar Δ(λ) = L(λ_1)∘⋯∘L(λ_l)`, Thms 2.8, 2.9, Lemma 2.10 (McNamara's Lemma), §4.1 definition of minimal pairs, Cor. 4.3,
  §4.2 (Leclerc's algorithm, definition of `i_α := i_γ i_β`, `κ_α := [p_{β,γ}+1]κ_βκ_γ`) and **Lemma 4.5(1)**: "`DIM 1_{i_λ}L(λ) =
  κ_λ`"; read verbatim; the proofs of Thm 4.2/Cor. 4.3 not checked.]
* **(C6)** [lit: KR Thm 8.2 (from Kleshchev–Ram, homogeneous representations), Lemma 8.3, Prop. 8.4, for KR's *natural*
  ordering (KR §6.3 last paragraph: "This will be done for a certain natural ordering on `I`, see §8.2", and the end of
  §8.3: "for the natural ordering of `I`"; the hypothesis is not repeated inside Lemma 8.3 / Prop. 8.4; *[after R33, E4:]* the
  explicit statement of the hypothesis is at the end of KR §8.2: "From now on we always assume that the elements of `I` are
  naturally ordered"); read verbatim] For types A, D, E
  (except twelve roots of `E_8`) the cuspidal module `L_α` is homogeneous: its words form one component `C` of the weight graph,
  each with multiplicity one, and every word satisfies (ENC) — in particular **no word has two equal adjacent letters**.

### 1.4 Notation for this file

`L_γ` = KR's self-dual cuspidal module; `w = l(γ)` with maximal runs `x_1^{a_1}⋯x_b^{a_b}`; `a := (a_1, …, a_b)`. For
`c ∈ ℕ^b` put `x^c := x_1^{c_1}⋯x_b^{c_b}`. **Pattern vectors:** `Pat(γ) := {c ∈ ℕ^b : e(x^c)L_γ ≠ 0}` (all `c`, also when a word
has several such parses). `(U_root)(γ, m)`: `dim e(w⟨m⟩)L_γ^{∘m} = ∏_k (ma_k)!` (= `[w⟨m⟩]!` at `q = 1`).

### 1.5 Sources: versions, what was read, numbering

| source (arXiv e-print = latest version, TeX read) | read verbatim | numbering check |
|---|---|---|
| Kleshchev–Ram 0909.1984**v1** (only version) | §§3.1–3.4 *[after R33: in the TeX, §3 has six subsections — 3.1 preliminary data, 3.2 definition, 3.3 basic representation theory (`P_L`), 3.4 pairings and dualities, 3.5 induction and restriction, 3.6 divided power functors; the subsections cited in §1.2 are §§3.2, 3.3, 3.5, 3.6 (numbers corrected there, E4). This range was apparently written in the same shifted numbering (then = §§3.3–3.6); the record does not say more, so it is left as written]*, §4 (Thm 4.2, Thm 4.4, Cors 4.5, 4.6), §5 (Lemmas 5.1–5.9 with proofs), §6 (6.1–6.6), §7 (7.1, Thm 7.2 with proof, Conj. 7.3, Prop. 7.4, Cor. 7.5), §8 (8.1–8.4, types A, D, E) | theorem-like environments share one counter per section (`\newtheorem{…}[Proposition]`, `[section]`); counted in the TeX: 5.8 = `LCon`, 5.9 = `LFishy2`, 6.2 = `LKappa`, 6.4 = `LCuspCan`, 6.6 = `LPower`, 7.2 = `TMainIrr`, 8.2 = `Thomog`, 8.3 = `LLec`, 8.4 = `PCuspHomog` (matches R29's numbers) |
| Leclerc math/0209133**v3** | §2 (the quantum shuffle, TeX labels `eq:1.4`–`eq:1.6`), §3 (Lyndon words, co-standard factorisation, Lemma `costandard`, Props 17, 18, 24, 25), §4 (Prop. 26, Cor. 27, Thm 28 with proof, §§4.5–4.6), §5 (Thm 40, Cor. 41, §5.5 algorithm with the display `kappal`), §8 (types D, E, Prop. 56 with proof and the closing remark); sections counted with the Introduction as §1, consistent with KR's citations "[Lec, §5.5]", "[Lec, §8]" | one global counter (`[example]`), counted: 17 `factgood`, 18 bijection, 25 recursion, 26 convexity, 27 `smallest`, 28 `RossoPBW`, 40 `th7`, 41 `E*_l = b*_l`, 56 `coeff1` (matches KR's citations) |
| Brundan–Kleshchev–McNamara 1210.6900**v4** | §§2.3–2.5 conventions (convex orderings and Papi, root vectors, KP, `\bar Δ`, the remark on KR's orientation), Thms 2.2, 2.8, 2.9, Lemmas 2.10–2.12, §4.1 (minimal pairs), Cor. 4.3, §4.2 (Leclerc's algorithm, `i_α`, `κ_α`), Lemma 4.5 with proof | counted in the TeX (one counter per section): 2.2 `ct`, 2.8 `mac1`, 2.9 `mac2`, 2.10 `maclem`, 2.11 `pl`, 2.12 `sc`, 4.1 `Cases`, 4.2 `sf`, 4.3 `chprop`, 4.5 `rtheory` |
| McNamara 1207.5860**v3** | §2.1 (convexity Lemma 2.1), §3 (Thm 3.1, Lemmas 3.2–3.4 with proofs) | not needed beyond BKM's restatements |
| Kleshchev 1210.6556**v2** | §2.1 first sentence ("Throughout the paper `C` is a Cartan matrix of **untwisted affine type**"), §§2.7–2.9 (Prop. 2.25, Lemma 2.28, Cor. 2.29, Lemma 2.30, Prop. 2.31, Cor. 2.32, Lemma 2.35) | counter = equation counter per section; counted: 2.28 `LExtrMult`, 2.31 `PProdIrrMult1` (matches R29) |
| Hill–Melvin–Mondragon 0912.2067v2 | downloaded, not needed | — |

---

## 2. Lemma R29.1 (= 29 Lemma 29.4) checked line by line

Verdict: **correct, no gap.** I went through 29 Lemma 29.4 (the R29 fixer's write-up of R29.1, which is the more detailed
one) step by step against 30 §§1.3–1.4, Lemma 30.5 and Prop. 30.6.

* *Step 1 (`Ψ` block-triangular).* `Ψ = Θ∘(‾ ⊗ Ψ_{V⊗V*})`, `Ψ_{V⊗V*} = Θ′∘(‾⊗‾)` (30 Lemma 30.5(b),(c)); on `e = b ⊗ v_λ ⊗ v′_{λ′}`
  the bar fixes `b` and the 0/1 vectors; `Θ′_μ` moves weight `μ` from the second to the third factor; `Θ_{ν′}` multiplies `f` by
  `U^-_{ν′}` and raises the two module weights by `μ_1 + μ_2 = ν′` (`Δ(E_i) = E_i⊗1 + K̃_i⊗E_i`). New block `(γ + μ − μ_1, γ′ − μ −
  μ_2)`; equal to `(γ, γ′)` only for `μ = μ_1 = μ_2 = 0`, i.e. the term `e` itself. ✓ (`≺` is a strict partial order; transitivity
  gives `Ψ(V_{≺β_0}) ⊆ V_{≺β_0}`.)
* *Step 2 (`b_e ∈ e + V_{≺β_0}`).* The maximal element `β_1` of `Z` (blocks `⊀ β_0` carrying a component of `x = b_e − e`) receives
  no contribution from other blocks of `b_e` under `Ψ` (that would need `β_1 ≺` a block of `b_e`, which is in `Z`, is `β_0`, or
  is `≺ β_0`; all three are excluded). So the `β_1`-component of `b_e` is coefficientwise bar-invariant; it is `x_{β_1}` (or
  `e + x_{β_0}` if `β_1 = β_0`), with coefficients of `x` in `v^{−1}ℤ[v^{−1}]`; both cases force `x_{β_1} = 0`. ✓
* *Step 3.* The `b_{e′}`, `e′` in blocks `≺ β_0`, lie in `V_{≺β_0}` (Step 2 + transitivity) and are unitriangular to `S ∩ V_{≺β_0}` with
  off-diagonal entries in `v^{−1}ℤ[v^{−1}]`, hence a basis; `Ψ`-invariance and integrality of coefficients follow from the
  independence of `B_0` and Prop. 30.6(b). ✓
* *Step 4.* Expanding `Δ(F_i) = F_i⊗K̃_{−i} + 1⊗F_i`: the term with every letter of `b_γ` on `V(ω)` and every letter of `c_{γ′}` on
  `V(ω*)` is `y⊗v_λ⊗v′_{λ′}` with coefficient exactly 1 (no `K̃` factor); every other term lies in a block `(·, γ″)`, `γ″ < γ′`, or
  `(γ_1, γ′)`, `γ_1 < γ`. `b_γ`, `c_{γ′}` have no runs (a minuscule weight pairs to `−1` with `α_i^∨` after an `F_i`-step), and the
  red letter `W_ω` separates `a_π` from `b_γ`, so the maximal runs of `s(L)` are those of `a_π`, `b_γ`, `c_{γ′}` separately. The
  `Ψ`-invariance of `X_b` by linearity from `Ψ(m_{s_a}) = m_{s_a}` (Def. 30.0) and `b = Σ p_a θ^{(a)} = Σ p̄_a θ^{(a)}` (`p_a ∈ 𝒜`; a
  monomial with a non-maximal run splitting is a bar-invariant `𝒜`-multiple — a quantum binomial — of the maximal-run one). ✓
* *Step 5 ((b), (c), (d)).* (b): the labels `(γ, γ′, π′)` with `i_{π′} > i_π` are `◁ L`; elements of `B_0` in strictly higher blocks are
  `b_{U(L_1)}` with `L_1 ◁ L`; `[P′_{s(L)}] = m_{s(L)}` and `B_0 = {[P′_T]}` (30 Thm 30.1(b),(c)). ✓ (c): the Claim (leading tensor of
  `b_{U(L)}` in the block of `L`) by induction along the admissible order is correct — the labels of strictly higher blocks all
  precede `L` and exhaust the `B_0`-elements of those blocks by counting; inside a block, admissible orders coincide with `◁`
  because `◁` is total there. The bijection extracted may a priori depend on the block `(γ, γ′)` and not only on `β`; harmless,
  since `(f-UT)_β` only asks for some bijection (and by the uniqueness argument it is in fact unique). (d): `σ(B(∞)) = B(∞)`. ✓
* **Two remarks (no error).** (i) R29's shorter version of the proof uses the two-factor bar involutions; 29's version via
  linearity is the cleaner one. (ii) The equivalence is used here in the form of §1.1: 29.A ⟺ `(f-UT)_β` for all
  `β = ν − γ − γ′`, a set containing `ν` and contained in `{β ≤ ν}`; since `(f-UT)_ν` involves every `(γ, m)` with `mγ ≤ ν` (Thm
  33.5), 29.A is decided by `β = ν` alone.

---

## 3. Triangularity holds for every order

**Lemma 33.1 (runs never merge at block junctions) [proved].** Let `u = l(δ) > v = l(δ′)` be good Lyndon words of two
distinct roots. Then the last letter of `u` differs from the first letter of `v`. Consequently the maximal runs of `j_π` are
the maximal runs of the blocks `l(β_k)⟨m_k⟩`, `[j_π]! = ∏_k [l(β_k)⟨m_k⟩]!`, and the maximal runs of `l(β)⟨m⟩` are the `x^{ma}` for
the maximal runs `x^a` of `l(β)`.
*Proof.* Suppose the last letter of `u` and the first letter of `v` are both `z`. A Lyndon word of length `≥ 2` begins with its
smallest letter, strictly smaller than its last letter (it is smaller than its one-letter suffix). If `|u| ≥ 2`: `u_1 < z = v_1`,
so `u < v`, contradiction. If `|u| = 1`: `u = z`; if `|v| = 1` then `u = v`, impossible (`l` is injective); if `|v| ≥ 2` then `z` is a
proper prefix of `v`, so `u < v`, contradiction. The second sentence is immediate (consecutive run letters of `l(β)⟨m⟩` are the
consecutive run letters of `l(β)`). ∎
*(R29 §2.5 gave the reason "a Lyndon word of length ≥ 2 has first letter < last letter"; that is the key fact, but the
comparison `u > v` and the case `|u| = 1` are needed as well.)*

**Lemma 33.2 (= the referee's (R2)) [lit: KR Lemma 5.9, read verbatim; independent proof here].** For every order, every
positive root `γ` and `m ≥ 1`: `l(γ)^m` is the smallest good word of degree `mγ`; i.e. `i_σ > l(γ)^m` for every `σ ⊢ mγ`, `σ ≠ γ^m`.
*Proof (avoiding Melançon's lemma used in KR's proof).* Let `σ ≠ γ^m`. Removing the parts equal to `γ` leaves a non-empty
multiset of roots `≠ γ` with sum `m′γ`, `m′ ≥ 1`. By (W3) (KR Lemma 5.8) not all of them are `< γ`, so the largest part `δ` of `σ`
satisfies `δ > γ`, i.e. `d := l(δ) > u := l(γ)`, and `i_σ = d·x` for a word `x`, `|i_σ| = m|u|`.
(1) If `d` and `u` differ at some position `p ≤ min(|d|, |u|)`, then `d_p > u_p` and `i_σ > u^m`.
(2) Otherwise one is a prefix of the other; `d` a proper prefix of `u` would give `d < u`; so `d = us` with `s ≠ ∅`. As `d` is
Lyndon, its proper suffix satisfies `s > d = us`.
*Claim:* if `s ≠ ∅` and `s > us`, then there is `p ≤ |s|` with `s_q = (u^∞)_q` for `q < p` and `s_p > (u^∞)_p`, where `u^∞ = uuu⋯`.
Indeed let `p` be the first position where `s` and `us` differ; `p ≤ |s|` (else `s` would be a proper prefix of `us`, hence
smaller) and `s_p > (us)_p`. By induction on `q ≤ p`: `(us)_q = u_q = (u^∞)_q` if `q ≤ |u|`, and `(us)_q = s_{q−|u|} = (u^∞)_{q−|u|} =
(u^∞)_q` if `q > |u|` (using `q − |u| < p`); and `s_q = (us)_q` for `q < p`.
Now `i_σ = u·s·x` and `u^m = u·u^{m−1}`; since `|sx| = (m−1)|u| ≥ |s| ≥ p`, the words `sx` and `u^{m−1}` first differ at `p`, where
`sx` is larger. So `i_σ > u^m`. ∎

**Proposition 33.3 (triangularity) [proved, given (D1)–(D7), (W1), (W3)].** For every order, `β ∈ Q⁺`, `π, σ ∈ 𝒫(β)`:
if `e(j_π)L(i_σ) ≠ 0` then `i_σ ≥ i_π`, with equality iff `σ = π`. Consequently
  `θ^{(j_π)} = c_π b_π + Σ_{σ ⊢ β, i_σ > i_π} c_{πσ} b_σ`,  `c_π, c_{πσ} ∈ ℕ[q^{±1}]` bar-invariant, `c_π = qdim e(j_π)L(i_π)/[j_π]!`,
with the bijection `σ ↦ b_σ` of (D4). (`c_π ≠ 0` is shown in Prop. 33.4.)
*Proof.* `π = β_1^{m_1}⋯β_r^{m_r}`, `j := j_π = j^{(1)}⋯j^{(r)}`, `j^{(k)} := l(β_k)⟨m_k⟩` of degree `m_kβ_k`. Let `M := Res_{m_1β_1,…,m_rβ_r}
L(i_σ)`; `e(j)M = e(j)L(i_σ) ≠ 0` (D6), so some composition factor `S` of `M` has `e(j)S ≠ 0`; by (D7), (D4), `S ≅ L(i_{τ_1})⊠⋯⊠
L(i_{τ_r})⟨·⟩` with `τ_k ∈ 𝒫(m_kβ_k)`. The word `i_{τ_1}⋯i_{τ_r}` occurs in `S`, hence in `M`, hence in `L(i_σ)` (D6), so
`i_{τ_1}⋯i_{τ_r} ≤ i_σ` (highest word, (D4)). By Lemma 33.2, `i_{τ_k} ≥ l(β_k)^{m_k}` with equality iff `τ_k = (β_k^{m_k})` ((W1)
injectivity). All these words have length `ht(m_kβ_k)`, so lexicographic comparison of the concatenations is lexicographic
comparison of the tuples: `i_{τ_1}⋯i_{τ_r} ≥ l(β_1)^{m_1}⋯l(β_r)^{m_r} = i_π`. Hence `i_σ ≥ i_π`, and `i_σ = i_π` forces `σ = π` (W1). The
displayed expansion is (∗) of (D3) with (D4); bar-invariance of the coefficients: `θ^{(j)}` and all `b ∈ B(∞)` are
bar-invariant and the expansion is unique. ∎

Note what was **not** used: the word `j` itself is never compared with `i_π` (in fact `j < i_π` as soon as a non-simple root
repeats); the comparison goes through the *highest words of the restriction's composition factors*, and Lemma 33.2 does
the rest. This is R29's (R1) argument, made precise.

**Corollary 33.3′ [proved, given 29 Lemma 29.4(a) and Prop. 33.3].** For every simply-laced `g`, minuscule `ω` and every
order, at every label `L = (γ, γ′, π)`: `[P′_{s(L)}] = c_π·b_{U(L)} + Σ_{L′ ◁ L} c_{LL′} b_{U(L′)}` with `c_π ∈ ℕ[q^{±1}]∖{0}` bar-invariant,
`U` the bijection of 29 Lemma 29.4(b) built from `π ↦ b_π` of (D4). So **only the leading coefficient can fail to be 1**.
(*Proof:* 29 Lemma 29.4(a) and Step 5 of its proof, with Prop. 33.3 in place of `(f-UT)_π`.)

## 4. The leading coefficient factorises over the root-power blocks; the exact criterion

**Proposition 33.4 [proved, given (C2)–(C4), (D3)–(D7), Lemmas 33.1, 33.2; for (iii′) also Prop. 33.3 [after R33]].** Let `π = β_1^{m_1}⋯β_r^{m_r}`, `π_k := (β_k^{m_k})`,
`j = j_π`. Then
(i) `Res_{m_1β_1,…,m_rβ_r} L(i_π)` has exactly one composition factor isomorphic, up to shift, to
    `L(l(β_1)^{m_1}) ⊠ ⋯ ⊠ L(l(β_r)^{m_r})`;
(ii) every composition factor `S` of that restriction with `e(j)S ≠ 0` is of this form;
(iii) `dim e(j)L(i_π) = ∏_k dim e(j^{(k)}) L(l(β_k)^{m_k})` (ungraded), and `c_π = 1` iff `c_{π_k} = 1` for every `k`, where
    `c_{π_k}` is the coefficient of `b_{π_k}` in `θ^{(j^{(k)})}` (in `f_{m_kβ_k}`). Every `c_{π_k}` is non-zero; so `c_π ≠ 0`.
(iii′) **[after R33]** *Graded:* `qdim e(j)L(i_π) = ∏_k qdim e(j^{(k)}) L(l(β_k)^{m_k})` (each `L(l(β_k)^{m_k})` self-dual), and
    `c_π = ∏_k c_{π_k}` in `ℕ[q^{±1}]`. *(The first version stated the graded product only in §0(a) and proved it only at
    `q = 1`, i.e. `c_π(1) = ∏_k c_{π_k}(1)`; gap E1 of R33, closed by the argument below, which is R33's (§10, E1), checked
    line by line by the fixer.)*
*Proof.* (ii) Prop. 33.3's argument with `σ = π`: `i_π ≤ i_{τ_1}⋯i_{τ_r} ≤ i_π`, so `τ_k = π_k` for all `k`.
(i) *At least one:* `L(i_π)` is a quotient of `Δ(i_π) = Ind(L_{β_1}^{∘m_1}⊠⋯⊠L_{β_r}^{∘m_r})⟨s⟩` (C3), so by adjunction (D6)
`Hom(L_{β_1}^{∘m_1}⊠⋯⟨s⟩, Res L(i_π)) ≠ 0`, and the source is irreducible ((C2), (D7)), hence a composition factor; it is
`⊠_k L(l(β_k)^{m_k})` up to shift (C2). *At most one:* each such factor contributes `∏_k dim e(l(β_k)^{m_k})L(l(β_k)^{m_k}) =
∏_k κ_{l(β_k)^{m_k}}(1)` (KR Thm 7.2(ii) for each `π_k`) to `dim e(i_π)Res L(i_π) = dim e(i_π)L(i_π) = κ_{i_π}(1)` (KR Thm 7.2(ii)),
and `κ_{i_π} = ∏_k κ_{l(β_k)^{m_k}}` (C4), with `κ_{…}(1) ≥ 1` (dimension of a non-zero space). So there is at most one.
(iii) `e(j)L(i_π) = e(j)Res L(i_π)` (D6); its dimension is the sum of `dim e(j)S` over the composition factors, and by (ii) only
the factor of (i) contributes, with `dim e(j)(⊠_k L(l(β_k)^{m_k})) = ∏_k dim e(j^{(k)})L(l(β_k)^{m_k})`. By (∗) and Lemma 33.1
(`[j]! = ∏[j^{(k)}]!`): `c_π(1) = ∏_k c_{π_k}(1)`. Each `c_{π_k}` is non-zero: `j^{(k)}` is a shuffle of `m_k` copies of `l(β_k)`, a word
of `L_{β_k}`, so by (D5) a word of `L_{β_k}^{∘m_k} = L(l(β_k)^{m_k})` (up to shift). A non-zero bar-invariant element of `ℕ[q^{±1}]`
with value 1 at `q = 1` is `1`; a non-zero element of `ℕ[q^{±1}]` has value `≥ 1`. Hence `c_π = 1 ⟺ c_π(1) = 1 ⟺ all c_{π_k}(1) = 1 ⟺
all c_{π_k} = 1`.
(iii′) **[after R33]** `e(j)` is a degree-0 idempotent, so `M ↦ e(j)M` is exact and `qdim e(j)(·)` is additive along a graded
composition series of the graded module `Res L(i_π)`, whose factors are shifts of the modules of (D7). By (ii) and (i) exactly
one factor contributes to `e(j)`, namely `(⊠_k L(l(β_k)^{m_k}))⟨s⟩` for some `s ∈ ℤ`; the grading of an outer tensor product is
the total degree, so `qdim e(j)L(i_π) = q^{s′}∏_k qdim e(j^{(k)})L(l(β_k)^{m_k})` with `s′ = ±s` (a fixed grading shift in the
convention for `Res`, if any, is absorbed in `s′`). Divide by `[j]! = ∏_k [j^{(k)}]!` (Lemma 33.1; an identity of quantum
factorials, the maximal runs of `j` being those of the `j^{(k)}`) and use (∗) for `π` and for each `π_k` (`i_{π_k} = l(β_k)^{m_k}`, so
`L_{b_{π_k}} ≅ L(l(β_k)^{m_k})`): `c_π = q^{s′}P`, `P := ∏_k c_{π_k}`. Now `c_π` is bar-invariant (Prop. 33.3), `P` is bar-invariant
(Prop. 33.3 applied to `β = m_kβ_k`, `π = π_k`, for each `k`), and `P ≠ 0` (each `c_{π_k} ≠ 0`; `ℤ[q^{±1}]` is a domain). So
`q^{s′}P = c_π = \bar{c_π} = q^{−s′}P`, hence `q^{2s′} = 1`, `s′ = 0` and `c_π = ∏_k c_{π_k}`. ∎

**Theorem 33.5 (the exact criterion) [proved, given the above and 29 Lemma 29.4].** For a total order `<` and `β ∈ Q⁺`:
`(f-UT)_β` holds ⟺ `c_{(γ^m)} = 1` for every non-simple positive root `γ` and every `m ≥ 1` with `mγ ≤ β` ⟺ `(U_root)(γ, m)` for all
these `(γ, m)`. Hence **Conjecture 29.A holds for `(g, ω, <)` iff `(U_root)(γ, m)` holds for every non-simple `γ` and `m ≥ 1` with
`mγ ≤ ν`**, and then the bijection of `(f-UT)_β` is `π ↦ b_π` of (D4) (KR's labelling).
*Proof.* *`c_{(γ^m)} = 1 ⟺ (U_root)(γ, m)`:* `c_{(γ^m)} = qdim e(l(γ)⟨m⟩)L(l(γ)^m)/[l(γ)⟨m⟩]!`, `L(l(γ)^m) ≅ L_γ^{∘m}` up to shift
(C2), and `[l(γ)⟨m⟩]!(1) = ∏_k (ma_k)!` (Lemma 33.1); conclude as in Prop. 33.4. For simple `γ = α_i`: `θ_i^{(m)} ∈ B(∞)`, so
`c_{(α_i^m)} = 1` always.
*⟸:* by Props 33.3 and 33.4, `θ^{(j_π)} = c_π b_π + (b_σ, i_σ > i_π)` with `c_π = ∏ c_{π_k} = 1`, since every block `γ^m` of `π` has
`mγ ≤ β`. *⟹:* let `φ` be a bijection for which `(f-UT)_β` holds. Downward induction on `i_π`: if `φ(σ) = b_σ` for all `σ` with
`i_σ > i_π`, compare `θ^{(j_π)} = φ(π) + Σ_{i_σ>i_π} c′ b_σ` with Prop. 33.3's `θ^{(j_π)} = c_π b_π + Σ_{i_σ>i_π} c b_σ`: `φ(π) ∉ {b_σ :
i_σ > i_π}` (injectivity), so `φ(π) = b_π` and `c_π = 1`. Given non-simple `γ` with `mγ ≤ β`, let `π := γ^m ∪` (`β − mγ` written as a sum
of simple roots); `γ` has multiplicity exactly `m` in `π`, so `γ^m` is a block, and `c_π = 1` gives `c_{(γ^m)} = 1` (Prop. 33.4).
*29.A:* by 29 Lemma 29.4(c), 29.A ⟺ `(f-UT)_β` for all `β = ν − γ − γ′`; these `β` satisfy `β ≤ ν` and include `β = ν`. ∎

**Remark (R29's reductions, re-checked).** (R1) "products" is the direction ⟸ of Prop. 33.4(iii) together with Prop. 33.3;
its claims — restriction, concatenated highest words, `κ_π = ∏κ` — are correct as made precise above (the count `κ_π = ∏κ`
gives "at most one" composition factor, adjunction gives "at least one"); the junction claim needs the full argument of
Lemma 33.1. The direction ⟹ (the coefficient *factorises*) is new and makes the criterion exact. (R2) is Lemma 33.2 (KR
Lemma 5.9). With (R1) and (R2) settled, R29's "what remains is the unit multiplicity of `P(β^m)` in `Re^{(l(β)⟨m⟩)}`" is
exactly `(U_root)`.

## 5. Root powers

**Lemma 33.6 (`m = 1`, every order) [lit: BKM Lemma 4.5(1), Cor. 4.3; Leclerc Thm 28's proof; identification proved here].**
For every total order on `I` (simply-laced finite type) and every positive root `γ`: `qdim e(l(γ))L_γ = 1`. Consequently
`κ_{l(γ)} = 1`, **`l(γ)` has no two equal adjacent letters** (all `a_k = 1`, `b = ht γ`), and `(U_root)(γ, 1)` holds.
*Proof.* (1) *Same convex order, same cuspidals.* The Lyndon order is a convex order coming from a reduced expression of
`w_0` (Leclerc Prop. 26 and §4.5, Papi; the input of KR Lemma 5.8). BKM state that their order `⪯` has KR's orientation and
that Kostant partitions are written `λ_1 ⪰ ⋯ ⪰ λ_l` with `\bar Δ(λ) = L(λ_1)∘⋯∘L(λ_l)` (largest first) — the same order of factors
as KR's `Δ(i_λ)`. By induction on the height: the irreducibles of `R(α)` other than the cuspidal are, in both theories, the
heads of these products of cuspidals of smaller height (BKM Thm 2.9; KR Thm 7.2), which coincide by induction; both lists are
complete, so the remaining modules coincide: BKM's `L(α)` = KR's `L_α` (both self-dual). (2) *Same word.* BKM Lemma 4.5 holds
for any choice of minimal pairs `mp(α) = (β, γ)` (`β + γ = α`, `β ≻ γ`, nothing strictly in between), with `i_α := i_γ i_β`. Choose
`mp(α) := (β_2^*, β_1^*)` from (W2): it is a minimal pair because `β_1^*` is the largest `β_1 < α`-partner (a pair strictly inside
would contradict that maximality). By induction `i_α = l(β_1^*) l(β_2^*) = l_1^* l_2^* = l(α)` (W2). (3) BKM Lemma 4.5(1) with
`λ = (α)`: `qdim 1_{l(α)}L(α) = κ_α = [p_{β,γ}+1]κ_βκ_γ = 1` inductively, since `p_{β,γ} = max{p : β − pγ ∈ Φ} = 0` in simply-laced type
(`β + γ ∈ Φ` forces `(β, γ) = −1`, and then `β − γ ∉ Φ`). (4) If `l(γ) = u z z u′`, then by (D1), (D3) `qdim e(l(γ))L_γ =
[2]·qdim HOM(Re(u z^{(2)} u′), L_γ) ∈ [2]ℕ[q^{±1}]`, which does not contain `1`. ∎
(Computed confirmation: `κ(1) = 1` for every root of every order of `A_5–A_7, D_4–D_7, E_6`, logs `33_logs/sweep_*.log`,
`kappa_bad = 0`; no good Lyndon word with adjacent equal letters in any order of D_5, D_6, E_6.)

**Lemma 33.7 (the root-power criterion) [proved, given (D5), (C2)].** For `γ`, `w = l(γ) = x_1^{a_1}⋯x_b^{a_b}` and `m ≥ 1`:
  `dim e(w⟨m⟩)L_γ^{∘m} = Σ (∏_k (ma_k)! / ∏_{t,k} c^{(t)}_k!) · ∏_{t=1}^m dim e(x^{c^{(t)}})L_γ`,
the sum over `m`-tuples `(c^{(1)}, …, c^{(m)}) ∈ Pat(γ)^m` with `Σ_t c^{(t)} = m·a`. Hence `(U_root)(γ, m)` holds **iff**
`dim e(w)L_γ = ∏_k a_k!` **and** `(P_m)`: the only such tuple is `(a, …, a)`. `(P_m)` holds for every `m` iff `a` is a vertex
(extreme point) of `conv Pat(γ)`.
*Proof.* `w⟨m⟩ = x_1^{ma_1}⋯x_b^{ma_b}` consists of `b` blocks of equal letters. By (D5), `dim e(w⟨m⟩)L_γ^{∘m}` is the sum, over
ordered set partitions `(S_1, …, S_m)` of the positions with `|S_t| = ht γ`, of `∏_t dim e(w⟨m⟩|_{S_t})L_γ`. With `c^{(t)}_k :=
|S_t ∩ block k|`, the subword `w⟨m⟩|_{S_t}` is `x^{c^{(t)}}`, and the number of set partitions with a given matrix `(c^{(t)}_k)` is
`∏_k (ma_k)!/∏_t c^{(t)}_k!`; rows with `c^{(t)} ∉ Pat(γ)` give 0. Column sums are the block sizes. The tuple `(a,…,a)` contributes
`∏_k(ma_k)!·(dim e(w)L_γ/∏_k a_k!)^m`; `dim e(w)L_γ ∈ ∏a_k!·ℤ_{≥1}` (by (D1), (D3) `qdim e(w)L_γ = [w]!·qdim HOM(Re^{(w)}, L_γ)`, and
`e(w)L_γ ≠ 0`, `w` being the highest word); every other tuple contributes a positive integer. Vertex: if `a` is extreme,
`a = (1/m)Σ c^{(t)}` forces all `c^{(t)} = a`; if `a ∈ conv(Pat ∖ {a})`, a rational convex combination (Pat is finite, integral)
gives, after clearing denominators, a non-trivial tuple for some `m`. ∎

By Lemma 33.6, `dim e(w)L_γ = 1 = ∏a_k!` always; so **`(U_root)(γ, m) ⟺ (P_m)`** for `(Pat(γ), a = (1,…,1))`.

**Corollary 33.8 (sufficient conditions) [proved].** `(P_m)` holds for all `m` if any of the following holds:
(1) `Pat(γ) = {a}`; (2) the *peeling certificate*: there is an ordering `k_1, …, k_b` of the coordinates and signs such that for
each `s`, among `c ∈ Pat(γ)` with `c_{k_1} = a_{k_1}, …, c_{k_{s−1}} = a_{k_{s−1}}`, `c_{k_s}` is always `≥ a_{k_s}` (or always `≤`);
(3) `w` is one-sided extremal for `L_γ` (right: no word of `L_γ` ends with `x_k^{a_k+1}x_{k+1}^{a_{k+1}}⋯x_b^{a_b}`, any `k`; left:
symmetric) — then (2) holds with `k_s = b, b−1, …` (resp. `1, 2, …`) and "≤"; (4) `L_γ` homogeneous (C6) — then no word has
equal adjacent letters, so (3) holds on both sides; (5) `γ` multiplicity-free (all coefficients ≤ 1) — then `Pat = {a}` by the
degree constraint `Σ_k c_k α_{x_k} = γ`.
*Proof of (2).* For an `m`-tuple as in Lemma 33.7, by induction all rows agree with `a` on `k_1,…,k_{s−1}`, so each row satisfies
`c^{(t)}_{k_s} ≥ a_{k_s}` (say); the column sum is `m a_{k_s}`, so equality in every row. (3): if the rows agree with `a` on
`k+1, …, b`, a row with `c_k > a_k` would be a word ending in `x_k^{a_k+1}x_{k+1}^{a_{k+1}}⋯`. ∎
*Relation to the referee's route.* (3) is Kleshchev's "extremal word" situation (1210.6556 Lemma 2.28, Prop. 2.31: the word
obtained by adding exponents of extremal words is extremal for the induction product, with the head of multiplicity one).
Two caveats: Kleshchev's §2 is stated for untwisted **affine** Cartan matrices ("Throughout the paper `C` is a Cartan matrix of
untwisted affine type", §2.1, read verbatim), so it is not citable as stated for finite type — Lemma 33.7 replaces it; and,
more importantly, (3) **fails** for some roots in some orders (§7: `l(γ)` extremal from neither side for some root in 8 of 720
orders of D_6, 30 of 720 of E_6, 204 of 5040 of D_7), whereas (2) never failed. Extremality is sufficient, not necessary.
*[after R33: in the six project cases these failures concern only roots with `2γ ≰ ν`; see the qualification in §0 and §7.3.]*

**Proposition 33.11 (one doubled letter) [proved, given KR Thm 7.2(ii) and Lemma 33.6].** Let `γ` have all simple-root
coefficients `≤ 2` and at most one equal to 2. Then for every order `(P_m)` holds for every `m`, hence `(U_root)(γ, m)` for every
`m`.
*Proof.* If all coefficients are `≤ 1`, Cor. 33.8(5). Otherwise exactly one letter `z` occurs twice in `w = l(γ)`, at positions
`p < p′`, all other letters once, and `a = (1,…,1)` (Lemma 33.6); `p′ ≠ p+1` (no adjacent equal letters). The degree constraint
gives `c_k = 1` at every single-letter position and `c_p + c_{p′} = 2`, so `Pat(γ) ⊆ {a, a+δ, a−δ}`, `δ := e_p − e_{p′}`. The two
candidates are
  `u₊ = x^{a+δ} = w_1⋯w_{p−1} z z w_{p+1}⋯ŵ_{p′}⋯w_n`,   `u₋ = x^{a−δ} = w_1⋯w_{p−1} w_{p+1}⋯w_{p′−1} z z w_{p′+1}⋯w_n`.
Every word of `L_γ` is `≤ w` (KR Thm 7.2(ii): `w` is the highest word). `u₊` agrees with `w` up to position `p` and has `z` at `p+1`
where `w` has `w_{p+1} ≠ z`: so `u₊ ∈ L_γ` forces `z < w_{p+1}`. `u₋` agrees with `w` up to `p−1` and has `w_{p+1}` at position `p`
(note `p+1 < p′`) where `w` has `z`: so `u₋ ∈ L_γ` forces `w_{p+1} < z`. Both cannot hold; so `Pat(γ) ⊆ {a, a+δ}` or `⊆ {a, a−δ}`,
and `a` is a vertex. ∎
*[after R33] Computed by the referee, not by me (§7.3):* in the six project cases the non-trivial branch `|Pat(γ)| = 2` of
this proof never occurs for a root that 29.A needs with `m ≥ 2` — all those cuspidals are homogeneous in every order. The
proposition remains the proof; the referee's computation is a cross-check.

**Conjecture 33.C [conjecture; computed evidence §7].** For every simply-laced finite type, every order and every positive
root `γ`, `a = (1,…,1)` is a vertex of `conv Pat(γ)` (equivalently `(U_root)(γ, m)` for all `m`). Evidence: the peeling
certificate (2) succeeds for every root and every order of `A_5, A_6, A_7, D_4, D_5, D_6, D_7, E_6`, and for the roots with
`2γ ≤ ν` in every order of `E_7 ω_7` and `D_8` spin and in a random sample of `D_9` spin (§7). Not covered by any argument here: roots with two or
more coefficients 2 or a coefficient ≥ 3 and non-homogeneous `L_γ`.
*Why Prop. 33.11's argument does not extend* [computed: `checks/33_lexonly.py`, log `33_logs/lexonly.log`]: replacing
`Pat(γ)` by the set of all `c ≥ 0` of the right degree with `x^c ≤ l(γ)` (the highest-word bound alone, no module input), the
peeling test fails for 4388 of the 30 240 (order, root) pairs of `D_7` with at least two coefficients 2 (e.g. order
`(1,2,3,6,7,4,5)`, `γ = (0,0,1,2,2,1,1)`, `l(γ) = (3,4,5,7,6,5,4)`), and for 694 of 5040 such pairs in `E_6`; with the true
`Pat(γ)` it never fails. So a proof of Conjecture 33.C must use which pattern words actually occur in `L_γ` (e.g. through the
restriction lemma BKM Lemma 2.10 / BKM Cor. 4.3 along the co-standard factorisation), not only the highest word.

## 6. Proof of Theorem 33.0

(a) is Theorem 33.5 with Lemma 33.6 (`m = 1`) and Cor. 33.3′ (triangularity).

(b) By Theorem 33.5, 29.A for `(g, ω, <)` needs `(U_root)(γ, m)` only for non-simple `γ` with `mγ ≤ ν`; for `m = 1` it holds
by Lemma 33.6, so only the `γ` with `2γ ≤ ν` matter. If every such `γ` satisfies the hypothesis of Prop. 33.11, 29.A holds for
every order. Check of the hypothesis (by hand; confirmed by `checks/33_scope.py`, log `33_logs/scope.log`, which lists the
roots with `2γ ≤ ν` for every minuscule case of rank ≤ 12 and `E_6`, `E_7`):
* type A: every root is multiplicity-free;
* `D_n ω_1`: `ν = 2ω_1 = (2,…,2,1,1)`, so `2γ ≤ ν` forces `γ ≤ (1,…,1,0,0)`: multiplicity-free;
* `D_4` (any minuscule `ω`, `ν ∈ {(2,2,1,1), (1,2,2,1), (1,2,1,2)}`), `D_5 ω_4, ω_5` (`ν = (1,2,3,2,2)`, `γ ≤ (0,1,1,1,1)`),
  `D_6 ω_5, ω_6` (`ν = (1,2,3,4,3,2)` / `(1,2,3,4,2,3)`, `γ ≤ (0,1,1,2,1,1)`: the only possible coefficient 2 is at node 4),
  `E_6 ω_1, ω_6` (`ν = (2,2,3,4,3,2)`, `γ ≤ (1,1,1,2,1,1)`: the only possible coefficient 2 is at node 4) — all satisfy it;
* it **fails** for `D_n ω_{n−1}, ω_n`, `n ≥ 7` (e.g. `(0,0,1,2,2,1,1)` in `D_7`) and for `E_7 ω_7` (e.g. `(0,1,1,2,2,1,0)`).
This proves (b)(i). The project's cases: sl_6 ω_3 = `A_5 ω_3`, sl_7 ω_3 = `A_6 ω_3`, sl_8 ω_4 = `A_7 ω_4` (type A), D_5 ω_5,
D_6 ω_6, E_6 ω_1 — all in the list; the project's colour numbering (26_whole.cartan, 29_lib, R29_lib) is Bourbaki's,
the one used here; anyway (b)(i) is a statement about all total orders on the vertex set, so no identification is needed.
(b)(ii): for KR's natural order every cuspidal of types A, D, E_6, E_7 is homogeneous (C6), so every `(U_root)(γ, m)` holds
by Cor. 33.8(4), hence `(f-UT)_β` for every `β` and 29.A for every minuscule `ω` (Theorem 33.5). (KR's natural order in
the project's labels: §8(c).) ∎

**The project's cases, version by version.**

| case | `ν` | non-simple `(γ, m)` with `mγ ≤ ν`, `m ≥ 2` (roots; max `m`) | Thm 33.0(b)(i): every order | (b)(ii): KR natural order (project alphabet for A, E; reversed for D) *[after R33: header was "(= project alphabet)", wrong for the D rows (E5); the cells were right]* | computed, every order (`33_cases.py`, direct count) |
|---|---|---|---|---|---|
| sl_6 ω_3 = A_5 ω_3 | (1,2,3,2,1) | 3 roots; 2 | yes (type A) | yes (natural) | yes (120 orders) |
| D_5 ω_5 | (1,2,3,2,2) | 7 roots; 2 | yes (all `γ` multiplicity-free) | yes (reversed `(5,4,3,2,1)`) | yes (120) |
| sl_7 ω_3 = A_6 ω_3 | (1,2,3,3,2,1) | 6 roots; 3 | yes | yes (natural) | yes (720) |
| D_6 ω_6 | (1,2,3,4,2,3) | 14 roots; 3 | yes (one coefficient 2 at most) | yes (reversed `(6,…,1)`) | yes (720) |
| E_6 ω_1 | (2,2,3,4,3,2) | 23 roots; 3 | yes (one coefficient 2 at most) | yes (natural) | yes (720) |
| sl_8 ω_4 = A_7 ω_4 | (1,2,3,4,3,2,1) | 10 roots; 3 | yes | yes (natural) | yes (5040) |

(The column counts the non-simple `γ` with `2γ ≤ ν` — computed with `33_cases.nu_of` and `33_lib.positive_roots`, as in
`33_scope.py`; for type A these are the segments of length ≥ 2 inside the support of `ν/2`, e.g. 6 = 3+2+1 for A_6 ω_3.)
*[after R33]* The referee's independent checks of these six cases — all needed cuspidals homogeneous in every order, and
end-to-end tests of `(f-UT)` from Lusztig's form alone for the D_4 and D_5 sub-roots with a coefficient 2 — are recorded,
as the referee's, in §7.3. The scope and counts of this table were recomputed by the referee and agree (R33 §4).

**About the two D_6 ω_6 labels with a repeated root and no independent evidence (classes 32 836, 32 933; 29 §4.7′).** They
are now covered by proof: Theorem 33.0(b)(i) gives 29.A for D_6 ω_6 in every order, in particular the natural one used by
29. The proof does not use 29's D_6 ω_6 family or any Gram computation.

---

## 7. Computations [computed]

### 7.1 Method and certification

* **Cuspidal characters** (`checks/33_lib.py`, `System.compute_cuspidal`): good Lyndon words by Leclerc's recursion (W2);
  `ch L_γ` by Leclerc's algorithm (§5.5.2): `Z = E*_{l_1} ⧢ E*_{l_2} − q^{(|l_1|,|l_2|)} E*_{l_2} ⧢ E*_{l_1}` over the co-standard
  factorisation, Leclerc's quantum shuffle (his §2, TeX label `eq:1.4`), exact Laurent polynomials, `Y = κ_{l_1}κ_{l_2}Z/(q − q^{−1})`, `κ_l² = Y[l]`,
  `E*_l = Y/κ_l`. **The output is certified independently of whether Leclerc's conventions were transcribed correctly:**

**Lemma 33.9 (certificate) [proved, given (C1), (W4), KR §6.1, display `ECanBasisWeight` (`{b*_g}` is an `𝒜`-basis of `f*_𝒜`, after Leclerc), Leclerc Prop. 39(ii) as
quoted in KR's proof of Lemma 6.4 (coefficients of `b*` bar-invariant)].** Let `E = Σ_u E(u)·u` (`E(u) ∈ ℤ[q^{±1}]`, words of
degree `γ`) satisfy: (i) the quantum Serre relations `E(x i j y) = E(x j i y)` for `(α_i,α_j) = 0` and `E(x iij y) − [2]E(x iji y) +
E(x jii y) = 0` for `(α_i,α_j) = −1` (i.e. `E` vanishes on the Serre ideal: `E ∈ f*`); (ii) every word of `E` is `≤ l(γ)`, and
`E(l(γ)) ≠ 0`; (iii) `E(u)/[u]! ∈ ℤ[q^{±1}]` for every word `u`; (iv) `E(u) = [u]!` for at least one `u`; (v) all `E(u)` palindromic
with non-negative coefficients. Then `E = ch L_γ`.
*Proof.* Two elements of `f*_γ` supported on words `≤ l(γ)` are proportional: a combination killing `l(γ)` would have a good
maximal word `< l(γ)` of degree `γ`, contradicting (W4) for `n = 1` (this is KR's proof of Lemma 6.3). `ch L_γ = b*_{l(γ)}` (C1) is
such an element, so `E = c·b*_{l(γ)}`, `c ∈ ℚ(q)`. (iii) says `E ∈ f*_𝒜` (`f_𝒜` is spanned over `𝒜` by divided-power monomials,
and a non-maximal splitting of a run multiplies by a quantum binomial), so `c ∈ 𝒜` (the `b*` form an `𝒜`-basis). (iv):
`1 = E(u)/[u]! = c·(b*(u)/[u]!)` with the second factor in `𝒜`, so `c = ±q^e`; (v) and bar-invariance of `b*` give `e = 0`;
non-negativity of both gives `c = 1`. ∎
  `33_lib.serre_check`, `integrality_unit_check` and assertions in `compute_cuspidal` check (i)–(v) for **every** character
  used below (0 failures in all runs, `uncert = 0` in all logs).
  *[after R33] How an error is detected (R33 §6, negative controls run by the referee with 33's code, imported read-only;
  E6).* A **wrong character** is detected by the certificate (one coefficient increased by 1, or one word deleted, fails (i); the
  character multiplied by `[2]` or by `q` fails (iv), resp. (iv) and (v); a genuine element of `f*` with the wrong maximal
  word fails (ii) and (v)). A **wrong Lyndon word** (a non-good Lyndon word fed in, below or above `l(γ)`) is detected by a
  **crash** of the co-standard step (`KeyError` in `compute_cuspidal`: its co-standard factor is not a good Lyndon word, so
  `root_of` has no entry), not by a failure of the certificate. "Every character is checked" above is to be read with
  this: for a wrong word, the detection mechanism is the crash.
* **External check of the code against the literature:** for KR's natural order of `D_5` (the project's `(5,4,3,2,1)`), the
  computed character of the highest root is exactly KR §8.7's (type D) 5-word set `X` (`(1,3,4,5,2,3,4), …`) transported by the label
  map of §8(c): `{(5,3,2,1,4,3,2), (5,3,2,4,1,3,2), (5,3,2,4,3,1,2), (5,3,4,2,1,3,2), (5,3,4,2,3,1,2)}`.
* **Pattern vectors** (`pattern_vectors`: all parses), **peeling certificate** (`peel_certificate`, Cor. 33.8(2)), LP vertex
  test as fallback (`is_vertex_lp`, scipy; never needed), **direct counts** `dim e(l⟨m⟩)L^{∘m}` by a dynamic programme over
  the letters of `l⟨m⟩` (`word_power_count`, Lemma 33.7's formula computed without using `Pat`) — an independent check of the
  peeling conclusions for the `m` tested.

### 7.2 Results

| run (script, log in `checks/33_logs/`) | orders | roots tested | non-homogeneous `L_γ` | extremal from neither side | `#Pat > 1` | peeling fails | count ≠ `(m!)^{ht}` | `κ ≠ 1` | uncertified |
|---|---|---|---|---|---|---|---|---|---|
| `33_sweep.py A 5 all 3` (`sweep_A5_all_m3.log`) | 120 | all 10 non-simple, `m ≤ 3` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `A 6 all 3` | 720 | 15, `m ≤ 3` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `A 7 all 2` | 5040 | 21, `m ≤ 2` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `D 4 all 3` | 24 | 8, `m ≤ 3` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `D 5 all 3` | 120 | 15, `m ≤ 3` | 6 (6 orders) | 0 | 6 | 0 | 0 | 0 | 0 |
| `D 6 all 3` | 720 | 24, `m ≤ 3` | 150 (102 orders) | 8 (8 orders) | 150 | 0 | 0 | 0 | 0 |
| `E 6 all 2` | 720 | 30, `m ≤ 2` | 450 (248 orders) | 38 (30 orders) | 450 | 0 | 0 | 0 | 0 |
| `D 7 all 2` | 5040 | 35, `m ≤ 2` | 2574 (1162 orders) | 284 (204 orders) | 2574 | 0 | 0 | 0 | 0 |
| `33_cases.py` (`cases.log`): the six project cases | all (120, 120, 720, 720, 720, 5040) | every `(γ, m)` with `mγ ≤ ν`, `m ≥ 1` (13, 22, 22, 41, 56, 34 pairs; max `m` 2, 2, 3, 3, 3, 3) | — | — | — | — | **0** | — | 0 |
| `33_minuscule.py D 7 7 all` (`min_D7_w7_all.log`) | 5040 | the 23 roots with `2γ ≤ ν`; 36 pairs `m ≥ 2` | 462 | 0 | 462 | 0 | 0 | 0 | 0 |
| `33_minuscule.py E 7 7 all` (`min_E7_w7_all.log`) | **all 5040** | the 48 roots with `2γ ≤ ν`; 76 pairs `m ≥ 2` | 6650 | 380 | 6650 | **0** | 0 | 0 | 0 |
| `33_minuscule.py D 8 8 all` (`min_D8_w8_all.log`) | **all 40320** | the 34 roots with `2γ ≤ ν`; 62 pairs `m ≥ 2` | 13872 | 832 | 13872 | **0** | 0 | 0 | 0 |
| `33_minuscule.py D 9 9 sample 20000` (`min_D9_w9_sample.log`; **stopped by me after 2000 orders**: natural, reversed and 1998 random, seed 33) | 2000 of 362 880 | the 47 roots with `2γ ≤ ν` | 1524 | 210 | 1524 | **0** | 0 | 0 | 0 |
| `D 10 10 sample` | not run (batch stopped) | | | | | | | | |
| 29's own `29_tri.py D5_w5 --variant V2 --order 2,4,5,1,3` (`tri_D5_w5_V2_o24513.log`) | 1 (non-homogeneous) | all 1630 labels, KLRW level | — | — | — | — | — | — | `{'ok': 1630}` |

Reading the table: "peeling fails = 0" in a row means `(U_root)(γ, m)` for **every** `m` for every root tested in that row (Cor.
33.8(2)); with Lemma 33.6 and Theorem 33.5 this establishes, by certified computation, 29.A for **every** order and every
minuscule `ω` of `D_7`, and (rows `min_*`) of the cases listed. *[after R33: the sentence read "this proves 29.A … modulo
the certified computation"; reworded as suggested in R33 §9 — the conclusion rests on the computation, not on a proof.
For the `D_9` row it holds only for the 2000 sampled orders, not for every order (as §0(c), (d) say).]* The rows `33_cases.py` are an independent direct check of
exactly the condition of Theorem 33.5 for the project's cases, without the peeling argument.

* **Side finding (literature).** Leclerc's closing remark of §8 ("We believe that Proposition 56 [`b*_l = Σ_{w∼l} w`, all
  coefficients 1] also holds for all other total orderings") is **false**: `D_5`, order `(2,4,5,1,3)`, highest root: `b*_l`
  has words with coefficient `q + q^{−1}` (e.g. `(2,2,3,1,5,4,3)`) [computed, certified by Lemma 33.9]. (KR §8.3 already
  corrected Prop. 56 for twelve roots of `E_8` in the natural order.)

### 7.3 Computed by the referee, not by me [after R33]

> **Attribution.** Everything in this subsection was computed by the **referee of 33** with the referee's own code
> (`checks/R33_*.py`, no import of 33's code except read-only for comparisons) and is reported in `R33_referee.md`. It is
> recorded here because it bears on the statements of 33; it is **not** a result of 33's author, and it was not re-run for
> this revision. Tags below are the referee's. Pointers: R33 §1.10, §5.1–5.2, §7, §13; logs `checks/R33_logs/`.

* **Finding (R33 §1.10, §5.2) [computed by the referee].** In all six project cases (sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6,
  E_6 ω_1, sl_8 ω_4), in **every** alphabet order (120, 120, 720, 720, 720, 5040 orders), every non-simple root `γ` with
  `2γ ≤ ν` (3, 7, 6, 14, 23, 10 roots) — i.e. every root that 29.A needs with `m ≥ 2` — has a **homogeneous** cuspidal
  `L_γ`, so `Pat(γ) = {a}`: 0 non-homogeneous, 0 with `|Pat| > 1`, 0 counts `≠ (m!)^{ht γ}` (method: ungraded characters as
  null spaces of the classical Serre conditions, independent of Leclerc's algorithm, R33 §5.1; script `R33_cusp.py`; logs
  `checks/R33_logs/cusp_A_5_all_omega_3.log`, `cusp_D_5_all_omega_5.log`, `cusp_A_6_all_omega_3.log`,
  `cusp_D_6_all_omega_6.log`, `cusp_E_6_all_omega_1.log`, `cusp_A_7_all_omega_4.log`). The referee's reading: within the
  project, 29.A's repeated-root condition is the trivial case `Pat = {a}` of Lemma 33.7 (Cor. 33.8(1)) in every order; the
  non-trivial branch of Prop. 33.11 (`|Pat| = 2`) never occurs where 29.A needs it; non-trivial behaviour (`|Pat| > 1`,
  non-extremal `l(γ)`) occurs, in these six cases, only for roots that 29.A needs with `m = 1`. **Prop. 33.11 remains the proof** of Thm
  33.0(b)(i); this finding is a computed cross-check of it, not a replacement.
* **Independent recomputation (R33 §5.2) [computed by the referee].** The referee's characters agree with 33's at `q = 1`
  (0 mismatches, `κ(1) = 1` throughout) on D_4, D_5, D_6 (all orders, all roots), the six project cases (all orders, roots
  with `2γ ≤ ν`), D_7 ω_7 (all 5040 orders), and samples of E_6 (all roots, 102 orders), D_8 ω_8 (102 orders), E_7 ω_7 (32
  orders, 45 of the 48 roots); R33 §5.2 table.
* **End-to-end tests (R33 §7, §13) [computed by the referee].** A test of `(f-UT)_ν` that uses none of 33's argument: only
  Lusztig's algebra `f`, his bilinear form, the bar involution and Lusztig 14.2.3 (`±B` = bar-invariant elements of `_𝒜f` with
  `(b, b) ∈ 1 + v^{−1}ℤ[[v^{−1}]]`); the letter-wise monomials `θ^{(j_π)}` are processed by decreasing `i_π` and the unique
  bar-invariant correction is tested at each step (no KLR algebra, no cuspidal modules).
  - D_4, `ν = (2,4,2,2) = 2·`highest root, `|KP(ν)| = 108`: `(f-UT)_ν` holds in **all 24 orders** (`R33_e2e.py`; log
    `checks/R33_logs/e2e_D4_all.log`).
  - D_5, `ν = (2,2,4,2,2) = 2·(1,1,2,1,1)`, `|KP(ν)| = 405`: holds in **all 120 orders** (exact version `R33_e2e.py`: logs
    `e2e_D5_22422.log`, 6 orders, and `e2e_D5_22422_all.log`, 26 orders, stopped by the referee; numpy version
    `R33_e2e_np.py`, modulo `2^31 − 1`: `e2e_np_D5_22422_rest.log`, the remaining 94 orders; the union checked by the referee:
    120 distinct orders).
  - **Stress test:** D_5, order `(2,4,5,1,3)`, `ν = (2,4,4,2,2) = 2·`highest root, whose cuspidal is non-homogeneous (`|Pat| > 1`,
    `l(γ)` only right-extremal, two coefficients 2 — outside Prop. 33.11), `|KP(ν)| = 1128`: `(f-UT)_ν` holds, all 1128 steps
    (`R33_e2e_np.py`; log `e2e_np_D5_24422_o24513.log`). For this root the unit coefficient with `m = 2` is otherwise only
    33's computed claim (§7.2, row `D 5 all 3`).
  - Controls (R33 §7 table): the numpy and exact versions agree on D_4 and D_5 natural; with the plain KR word `i_π` in
    place of `j_π` the test fails at the first repeated non-simple root, and processing by increasing `i_π` fails at the
    second step (D_4 natural).
  - Coverage (R33 §11, R7, the referee's statement): the D_4 and D_5 `(2,2,4,2,2)` tests cover, in every induced order, every
    root with a coefficient 2 that 29.A needs with `m = 2` in D_6 ω_6 and E_6 ω_1, except `(1,1,1,2,1,1)` of E_6 (as
    sub-roots: `(0,0,1,2,1,1)` of D_6, `(0,1,1,2,1,0)` of E_6 are D_4 highest roots; `(0,1,1,2,1,1)` of D_6 and E_6 and
    `(1,1,1,2,1,0)` of E_6 are the D_5 root `(1,1,2,1,1)`). (`(f-UT)_{2γ}` gives `c_{(γ^2)} = 1` by Theorem 33.5, direction ⟹.)

---

## 8. The brief's items (a)–(d), and the coordinator's points

* **(a) A proof of (R2).** KR Lemma 5.9 states it (any finite type, any order) [lit, read verbatim]; KR's proof uses Lemma 5.8
  (convexity via Leclerc §4.5 / Papi) and Melançon's comparison of canonical factorisations. Lemma 33.2 gives a proof using
  only Lemma 5.8 and Lyndon-word combinatorics. R29's `R29_minword.py` (0 exceptions) is consistent with this theorem.
* **(b) The unit multiplicity of `P(β^m)` in `Re^{(l(β)⟨m⟩)}`.** This is `c_{(β^m)} = 1`, i.e. `(U_root)(β, m)` (Theorem 33.5). Exact
  criterion: Lemma 33.7. `m = 1`: always (Lemma 33.6, BKM). `m ≥ 2`: proved for at most one coefficient 2 (Prop. 33.11) and
  for homogeneous / one-sided extremal cuspidals (Cor. 33.8); computed far beyond the project's needs (§7); open in general
  (Conj. 33.C). Kleshchev's Lemma 2.28 / Prop. 2.31: stated for untwisted affine type only (hypothesis read verbatim), and
  their hypothesis (an extremal word) fails for some roots and orders; not used. *[after R33] Qualification (R33, E2):
  these failures are general, not failures where the project needs `m ≥ 2` — for every root with `2γ ≤ ν` in the six project cases `L_γ` is homogeneous in
  every order (computed by the referee, R33 §5.2; §7.3), so there the extremal-word criterion (finite-type form: Cor.
  33.8(3)–(4)) would work; in the six project cases it fails only for roots that 29.A needs with `m = 1`.]*
* **(c) KR §8's ordering vs the project's alphabets.** The project's colour numbering is Bourbaki's (26_whole.cartan =
  29_lib = R29_lib = 33_lib: A chain; D: chain `1−⋯−(n−1)`, `n` attached to `n−2`; E: `1−3−4−5−6(−7−8)`, `2` attached to `4`).
  KR §8.2's natural orderings are `1 < 2 < ⋯ < ℓ` in KR's labels: type A = Bourbaki; type E = Bourbaki (KR's picture: `1−3−4−5−⋯`,
  `2` below `4`); type D: KR's nodes `1, 2` are the two short legs, `3` the branch node, `4, …, ℓ` the long arm (end `ℓ`). The
  label map KR → Bourbaki is `1 ↦ n, 2 ↦ n−1, k ↦ n+1−k (3 ≤ k ≤ n)` (or with `1, 2` exchanged, a diagram automorphism), so
  **KR's natural order of `D_n` is the project's reversed alphabet `(n, n−1, …, 1)`**, and the project's natural D-alphabet
  `(1, …, n)` is KR's order reversed (not covered by KR §8, but by Theorem 33.0(b)(i) for `n ≤ 6` and by computation for `n = 7`;
  in fact all its cuspidals are homogeneous for `D_4`–`D_7` [computed, natural rows of the sweep logs]). Verified on the
  example of KR §8.7 (§7.1). For the project's cases the identification is no longer needed: Theorem 33.0(b)(i) covers all
  orders.
* **(d) What was read verbatim, and the exact hypotheses.** §1.5. Hypotheses that matter: KR's Prop. 8.4 is for the
  natural ordering (stated in KR §6.3 *[after R33: was "§6.2"; corrected, E4]*, §8.2 — explicitly: "From now on we always
  assume that the elements of `I` are naturally ordered" *[after R33, added]* — and §8.3, not inside the proposition); Kleshchev 1210.6556 §2 is affine; BKM Lemma 4.5
  holds for any convex order and any choice of minimal pairs (read); KR Lemma 5.9 has no hypothesis beyond finite type.
* **Coordinator's points.** (1) 29 Lemma 29.4 is the version checked in §2. (2) The target is 29 §5's quantified Conjecture
  29.A with `◁` as defined there; Theorem 33.0 is stated for it (via 29 Lemma 29.4(c), the choice of admissible order is
  irrelevant). (3) The two repeated-root D_6 ω_6 labels without independent evidence (32 836, 32 933) are now covered by
  proof (§6); so is every repeated-root label of every project case, independently of the circular part of 29's D_6 ω_6
  evidence. (4) KR's ordering vs the colour numbering: item (c). (5) (R1), (R2): §§3–4.

## 9. More than unit triangularity

* For every label `L = (γ, γ′, π)` and `π′ ⊢ β` with `i_{π′} > i_π`, the coefficient of `b_{U(γ,γ′,π′)}` in `[P′_{s(L)}]` coming from the
  block itself is `c_{ππ′} = qdim e(j_π)L(i_{π′})/[j_π]!` (KR's `q` = `v^{−1}`; with the project's `q = v^{−1}` this is
  the graded multiplicity of `P′_{U(L′)}` in `P′_{s(L)}` up to the identification of `q`) — a graded dimension of a word space of the
  irreducible KLR module `L(i_{π′})`, divided by `[j_π]!` [proved: (∗), Prop. 33.3]. It vanishes unless `i_{π′} > i_π` and `j_π` is
  a word of `L(i_{π′})`.
* The leading coefficient factorises over the root-power blocks (Prop. 33.4), and for the roots it is 1 — so the whole
  question is local to the root powers.
* The coefficients from strictly higher blocks are Lusztig's tensor-product structure constants (29 Lemma 29.4(a)); nothing
  new is said about them here.

## 10. Found in other fronts (not edited there)

* **R29 §2.5 and 29 §5 ("What is open"):** "(R2) … computed true … not proved" — (R2) is **KR Lemma 5.9** (published, read
  verbatim), re-proved in Lemma 33.2.
* **R29 §2.5, 29 §5:** the route "unit multiplicity follows if `l(β)` is an extremal word (Kleshchev Lemma 2.28, Prop.
  2.31)" — (i) Kleshchev's §2 assumes an untwisted **affine** Cartan matrix; (ii) `l(β)` is extremal from neither side for some
  roots in 8/720 orders of D_6, 30/720 of E_6, 204/5040 of D_7, and for some roots with `2γ ≤ ν` in `E_7 ω_7` (§7); so the route
  cannot give all orders. Replaced by Lemma 33.7 (exact) and Prop. 33.11. *[after R33] Qualification (R33, E2): "cannot give
  all orders" holds in general (with `2γ ≤ ν`: `E_7 ω_7`, also `D_8` spin and the `D_9` sample, §7.2 table), but not for the six
  project cases: there every root with `2γ ≤ ν` has a homogeneous cuspidal in every order (computed by the referee, R33 §5.2;
  §7.3), so objection (ii) does not apply to them — the route would work there, and fails only for roots that 29.A needs
  with `m = 1`; objection (i) (Kleshchev's affine hypothesis) remains, with Cor. 33.8(3)–(4) as the finite-type replacement.]*
* **R29 §2.5 (R1):** the reason given for "runs never merge at block junctions" is incomplete (Lemma 33.1 supplies the missing
  comparison and the one-letter case); and (R1) as stated is only the "if" direction — the coefficient in fact factorises
  (Prop. 33.4).
* **R29 §2.5, 29 §1, §5:** "`κ_{l(β)} = 1` for KR's natural orderings (KR §6.1 citing Leclerc Prop. 56, Prop. 8.4)" — true, and
  in fact `κ_{l(β)} = 1` for **every** order in simply-laced types (BKM Lemma 4.5, Lemma 33.6); KR's exclusion of twelve `E_8`
  roots in Prop. 8.4 concerns homogeneity, not `κ`.
* **29 §1:** "KR say nothing about projective covers or monomials with leading coefficient one" — KR Lemma 5.9 + Thm 7.2 give
  the triangularity of the letter-wise monomials (Prop. 33.3) by a short argument; and BKM Lemma 4.5 gives the multiplicity-free
  leading coefficient for every order. Minor.
* **29 §5 (multiplicity-free labels):** "modulo … the identification of KR's ordering with 26's colour numbering (not
  checked)" — checked (§8(c)); and no longer needed (Lemma 33.6 covers every order).
* **29 Def. 29.2:** "each letter `m` times in a row — a run, hence a divided power `F^{(m)}`" — correct: by Lemmas 33.1 and 33.6 the
  maximal runs of `a_π` are exactly these letter blocks (no merging inside `l(β)` or at junctions).
* **Literature:** Leclerc's closing remark of his §8 is false for some orders (§7.2).
* Nothing wrong found in 30 (only 30 §0, §1, Lemma 30.5, Prop. 30.6, Lemma 30.7″ were read).

## 11. Status

* **Proved here** (given the cited statements): Lemma 33.1, Lemma 33.2, Prop. 33.3, Cor. 33.3′, Prop. 33.4 (incl. the graded
  item (iii′), added [after R33]), Theorem 33.5,
  Lemma 33.6 (given BKM), Lemma 33.7, Cor. 33.8, Lemma 33.9, Prop. 33.11, Theorem 33.0(a), (b); check of Lemma 29.4 (§2).
* **Relies on** [lit]: Kleshchev–Ram 0909.1984v1 Thm 4.2, Cor. 4.6, Lemmas 5.6–5.9, 6.2, 6.4, 6.6, Thm 7.2 (and its proof),
  Thm 8.2, Lemma 8.3, Prop. 8.4 — read verbatim; Leclerc math/0209133v3 Props 17, 18, 25, 26 (Rosso), Thm 28 (proof), §4.5 (Papi)
  — read verbatim (Rosso's and Papi's papers not read); Brundan–Kleshchev–McNamara 1210.6900v4 Thms 2.8, 2.9, Lemma 2.10, Cor.
  4.3, Lemma 4.5 and the remark on absolute irreducibility (citing Khovanov–Lauda Cor. 3.9) — statements read verbatim, the
  proofs of Thm 4.2 / Cor. 4.3 not checked; Varagnolo–Vasserot Thm 4.5 as used in 30 Lemma 30.7″ (not re-read); WebCB Lemma
  8.9 as cited in 30 (not re-read); Lusztig 14.4.3 as restated in Fang–He (via 30); 30 Thm 30.1(b),(c) and 29 Lemma 29.4.
* **Computed** (certified, Lemma 33.9; logs `checks/33_logs/`): §7.2 table; 29.A for every order of `D_7` (all minuscule `ω`)
  and of `E_7 ω_7` and `D_8` spin, a partial sample of `D_9` spin; independent direct confirmation for the six project cases
  in every order; P33.5.
* **Open:** Conjecture 33.C, in particular 29.A for general orders in `D_n` spin, `n ≥ 9`; `(f-UT)` for `E_8` with
  repeated non-homogeneous cuspidals.
* **Not checked:** the geometric input of VV Thm 4.5; Rosso's convexity and Papi's theorem (used through Leclerc §4.5 and KR
  Lemma 5.8); the proofs of BKM Thm 4.2 / Cor. 4.3 and of McNamara's results behind BKM Thms 2.8–2.9; KL Cor. 3.9.
* ~~Not refereed.~~ *[after R33: this line read "Not refereed."]* **Refereed: `R33_referee.md`** — no mathematical error
  found; Conjecture 29.A a theorem modulo the cited literature in all six project cases for every alphabet order (R33 §0,
  §9 for the precise statement and its dependency list); six minor defects E1–E6, repaired here (REVISION NOTES at the
  top). The referee's own computations (finding on homogeneity, end-to-end tests) are recorded, as the referee's, in §7.3.

## 12. Files

* Write-up: `proofs/33_leading_state_proof.md` (this file).
* Scripts (`proofs/checks/`): `33_lib.py` (library), `33_sweep.py` (all roots, all orders), `33_cases.py` (the six project
  cases, criterion of Thm 33.5 by direct count), `33_scope.py` (which minuscule cases satisfy Prop. 33.11's hypothesis),
  `33_minuscule.py` (roots with `2γ ≤ ν`, all orders or a sample), `33_lexonly.py` (the highest-word bound alone does not
  suffice, §5).
* Logs (`proofs/checks/33_logs/`): `sweep_{A5,A6,D4,D5,D6}_all_m3.log`, `sweep_{E6,D7,A7}_all_m2.log`, `cases.log`, `scope.log`,
  `min_D7_w7_all.log`, `min_E7_w7_all.log`, `min_D8_w8_all.log`, `min_D9_w9_sample.log` (partial, stopped),
  `tri_D5_w5_V2_o24513.log`, `lexonly.log`; batch drivers `33_batch1.sh`, `33_batch2.sh`, `batch{1,2}.out`; `sweep_E7_sample_m2.log` is the
  stopped first E_7 attempt (4 orders, superseded by `min_E7_w7_all.log`).
* Data: `proofs/checks/33_data/tri_D5_w5_V2_o24513.json.gz` (output of 29's `29_tri.py`, run read-only).
* *[after R33]* Referee's files (not 33's; cited in §7.3): `proofs/R33_referee.md`, scripts `proofs/checks/R33_*.py`, logs
  `proofs/checks/R33_logs/`.
