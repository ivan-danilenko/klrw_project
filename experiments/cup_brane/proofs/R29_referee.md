# R29 — Referee report on `29_missing_projectives.md`, with an audit of its cover finding against 25–28, 30

## RESUME NOTES (keep at the top)

* 2026-12-01 ~09:20 started. Read: README_FOR_PROVERS, STATUS (top note, rows 25–30), 29 in full, 26 §§1.1–1.2, 1.7,
  3.1, 7.1–7.2, 10.3, 12′, 25 §§0.0, 2.0–2.7, 24 Prop. 24.6, 27 §§5.1–5.1′, 30 §§0, 1, 7, 10; 29's code `29_shift.py`
  (level algorithm), `29_lib.py`; 29's logs `tri*_*.log`.
* **Finished 2026-12-01 ≈ 10:20.** All parts written; nothing of mine is running (monitors stopped; the two `22_watch.py`
  processes still alive belong to front 31). Batches `R29_logs/R29_batch{1,2,3}.sh` (each job
  under `22_watch.py`, one at a time) completed; results entered below. No pending section.
* Procedural note (own slip, reported): `R29_gram_sample.py` reached 1.11 GB without the watchdog, and an unsupervised
  projection run reached 3.5 GB before I killed it (it was mine; nothing else was touched). All later jobs ran under
  `22_watch.py`, one heavy job at a time. Front 31's `31_prod.py` was running throughout and was not touched.

---

## 0. Verdicts

Labels: **[proved]** = argument checked here line by line; **[lit, read]** = statement read in the source (arXiv TeX or
ar5iv rendering); **[computed: script, log]** = my own computation; **[not checked]**.

| # | claim of 29 | verdict |
|---|---|---|
| V1 | Lemma 29.1 (level algorithm, residual certificate, `r = 0` criterion) | **holds** [proved]; its two hypotheses (positivity, (S)) are now theorems (30 Thm 30.1(d′), Cor. 30.8), so it is unconditional modulo 30's literature; the sign clause of (ii) is superfluous (the sign is always `+`) — cosmetic |
| V2 | soundness without 29.A ("certifying algorithm") | **holds** [proved] |
| V3 | the level algorithm with shifted summands (§4.4): correct, unique, no two families can pass | **holds** [proved]; the code (`29_shift.py`) implements it as stated [read] |
| V4 | D_6 ω_6 family: 32 948 classes, each the class of an indecomposable, pairwise distinct, complete | **holds as far as tested** — own Gram pairings of 42 of the 160 (12 Laurent, both shift-2 giants) against each other and 42 others: 2667 pairs, all in `δ + qℕ[[q]]` [computed]; quantum-side cyclotomic projections: every one of the 32 948 classes maps to a canonical-basis element or 0 (leading tensors distinct; onto the target for one left strand), 2337 classes non-trivially tested (54 of the 160, 5 of the 18 Laurent) [computed]; **all 32 948 pairwise distinct** (fingerprints, §1.5) [computed] |
| V5 | "(F1) to degree 1 and (F4) for all" | full `32 948²` check not re-run (29's log read); **reproduced for the rows of the cover (own brute force, all 32 948 classes, exact to `q²`), of 17033, and (kernel series, own assembly) of the cover's 124 neighbours**: `[q^{<0}] = 0`, `[q^0] = δ`, `[q^1] ∈ {0,1}` [computed] |
| V6 | 29's statement "no source for projectives = canonical basis", "given positivity and (S)" | **out of date** — 30 Thm 30.1 (refereed R30, R30b) |
| V7 | Theorem 29.B given 29.A | **holds** [proved] |
| V8 | Conjecture 29.A as stated | **imprecise** (scope sentence; the order's tie-break is irrelevant but undefined in words) — repair R29-3; the D_6 ω_6 evidence is **partly circular** (E3) |
| V9 | 29.A holds in sl_6 ω_3 (three alphabet orders) | **reproduced** with own code: natural, reversed and (3,1,5,2,4): 1120/1120 each [computed] |
| V10 | "29.A is proved nowhere; the literature gives the `U(n⁻)` part only with multiplicity `∏[m]!`" | **too pessimistic**: given 30 Thm 30.1, 29.A is equivalent to a statement about `f` alone (Lemma R29.1, [proved]); the multiplicity-free part of that is Kleshchev–Ram's theorem; the repeated-root part reduces to root powers and has a concrete proof route via KR §8 + Kleshchev's extremal words (§2.5) — not carried out |
| V11 | the cover state is not whole at D_6 ω_6, E_6 ω_1, sl_8 ω_4 (`[q^0]G = 2`) | **holds** [computed: own brute force over all bijections] |
| V12 | Prop. 29.3: the cover is `P′_{32805}`, Lusztig label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` | **holds** [proved, two proofs: 29's, and an independent one from the cyclotomic projection `p_0` + KIHRT Lemma 7.3, §3.1] |
| V13 | 26's earlier D_6 ω_6 terms run used the wrong cover | **holds** (26 had already declared those numbers meaningless for another reason) |
| V14 | "every minuscule pair" theorems (25 Cor. 25.7, 30 Cor. 30.10) after the finding | **unaffected** (they never use indecomposability of `Ae_{s_c}`); wording of 30 Cor. 30.10(a), 27 Thm 27.1(I)(b) step 2, 26 (F3) and Prop. 26.13 needs repair; 26 (F3) is unsatisfiable at the thresholds as written, Prop. 26.13(a)'s proof has a one-line gap there (§3.2) |
| V15 | corrected D_6 ω_6 terms `h ≤ 10` (1, 124, 677, …, 82 639) | **theorem modulo literature + 29's computation**; independently confirmed type by type for the 1931 occurring types that survive a projection (quantum side, no Gram series), the cover's whole column (= `P(OGr(6,12))`, all `h ≤ 30`), and the totals **124** (`h = 1`) and **677** (`h = 2`) by own Gram code [computed] |

---

## 1. Part 1 — the D_6 ω_6 type list

### 1.1 Lemma 29.1, line by line [proved]

Setting: `s` a state, `−2K = lowest(G_ss)`, known classes `b_T` (Ψ-invariant, integral combinations of state classes),
`g_T = ⟨b_T, m_s⟩`.

* **What the lemma needs, now.** (P) positivity: for the *true* family of indecomposables in the self-dual normalisation,
  `⟨b_U, b_V⟩ ∈ δ_{UV} + qℕ[[q]]`; (S′) every true `b_U` is bar-invariant (`P′_U ≅ P′_U^⊛`). Both are **30 Thm 30.1(d′)**
  (and Cor. 30.8(a), (b)); neither uses Thm 30.7(2) (30 §5.3, confirmed by R30b). So "given positivity and (S)" in 29
  should read "by 30 Thm 30.1(d′)". The *true* family is used only inside the proof; nothing about it is computed.
* **Bound on shifts.** With (P), (S′): `m_s = Σ_U c_U b_U`, `c_U ∈ ℕ[q^{±1}]` palindromic, and `[q^{−2K′}]G_ss = Σ_U c_{U,K′}²`
  for the largest shift `K′`, so `K′ = K`. Hence `g_T` has no term below `q^{−K}`. (29's code asserts the term at `q^{−K−1}`
  vanishes, `29_shift.py` `decompose`; the rest is the theorem.)
* **(i).** `g_T = Σ_V c_V C′_{TV}`. Unknown types `U` with `c_U` constant contribute `c_U C′_{TU} ∈ qℕ[[q]]` (`T ≠ U`): degrees
  `≥ 1`. In degrees `≤ 0` the system `g = C′c` restricted to known types is unitriangular (`C′ ∈ I + qℕ[[q]]`), and the
  level recursion is exactly its solution. Correct.
* **(ii).** `r` is bar-invariant (palindromic coefficients, bar-invariant `m_s`, `b_T`) and lies in `K_0` (integral
  combination), so `r = Σ a_U b_U` with `a_U` palindromic; `⟨r, r⟩ ∈ 1 + qℤ[[q]]` gives `r = ±b_U` (Lemma 26.7, whose proof
  needs (P) only). `[q^{≤0}]⟨b_T, r⟩ = 0` for every known `T`: by construction for `−K ≤ e ≤ 0` (the palindromic upper halves
  contribute only in degrees `≥ 1`), and below `−K` both terms vanish by the shift bound. Since `[q^0]⟨b_T, b_T⟩ = 1`, `U` is
  not known. Correct. **Remark (cosmetic):** the sign is always `+`: the coefficient of `b_U` in `r` is its true multiplicity
  in `m_s` (unknown types are not subtracted), which is in `ℕ[q^{±1}]`; so `r = −b_U` cannot occur, and certification of `r`
  also certifies that every extracted `c_T` was the true multiplicity. 29's sign rule is correct but not needed.
* **(iii).** `[q^{−2K′}]⟨r, r⟩ = Σ a_{U,K′}² > 0` for the largest shift `K′ ≥ 0` of a non-zero `r`. Correct.
* **Implementation** [read]: `29_shift.py` `decompose` (levels `K…1`, then degree 0, palindromic completion), `norm_le0`
  (`⟨r,r⟩ = G_ss − 2Σc_Tg_T + Σc_Tc_VC′_{TV}`, degrees `−2K…0`, diagonal degree-0 term `Σ c_{T,a}c_{T,b}` at `a+b`) and
  `residual` implement exactly the lemma. I found no error.

### 1.2 The level algorithm with shifted summands (§4.4) [proved]

* *Correctness with shifts.* When every type occurring in `m_s` is known, `c = C′^{−1}g` is forced (unitriangular in
  `q`-adic order), whatever the shifts — the level algorithm is the triangular solve. When an unknown type occurs in a
  *non-zero* degree, the extraction is polluted; but then (ii) can still only certify `+b_U` with `U` new (above), and an
  uncertified residual is simply discarded. So shifted summands cause **missed** classes, never **false** ones.
* *Uniqueness.* `K_0` is free on the classes of indecomposables up to shift (graded Krull–Schmidt), so a decomposition is
  unique; different runs can produce different *state expressions* of the same class (harmless).
* *Could two different families pass?* No, if the certificates are computed correctly: every certified class is the class
  of an indecomposable, certified pairwise distinct, and 32 948 = rank `K_0` (30 Thm 30.1(b), = Webster's count); a
  family of 32 948 distinct indecomposable classes is *the* family. In fact the global check of `29_f4.py`
  (`[q^{<0}]C′ = 0`, `[q^0]C′ = I` for all pairs) together with Ψ-invariance and integrality is by itself a complete
  certificate up to signs (Lemma 26.7 applied to every class) — *provided* the negative degrees are checked down to the
  lowest possible exponent `−2K` of each class: 29_f4 checks `q^{−2}, q^{−1}, q^0`, 29_cert `q^{−4}…q^2` for the 160; the
  largest shift in the family is `K = 2` (5 classes) [computed], so `q^{−4}` is the right depth. (Signs: each new class
  was certified `+`.) The certificate is only as good as the computation; that is what §§1.3–1.5 test.

### 1.3 Own Gram pairings of a sample [computed: `checks/R29_gram_sample.py`, log `R29_logs/gram_sample_D6_w6.log`, data `R29_data/gram_sample_D6_w6.json`]

Own code (`R29_lib.Gram`): every colour-preserving bijection enumerated (3456 per state pair for D_6 ω_6), degree by the
crossing rules, divided by `(1−q²)^n R_s R_t`; **no C kernel**. Cross-check against the project's C kernel: 700 random state
pairs (139 of them with negative exponents, down to `q^{−12}`), all exponents `−40 … 4`: **0 mismatches**
(`R29_kcheck.py`, log `R29_logs/kcheck_D6_w6.log`).

Sample (seed 2901): `S_new` = 30 random integral new classes (of 142) + 12 Laurent classes — the ten with ≤ 106 states
(32930, 32931, 32934, 32938, 32939, 32943–32947) and the two largest shift-2 ones (32933: 601 states, 32937: 643 states);
`S_oth` = 40 random classes of index < 32 788 (whole classes and 26's complements) + 17033 + 32805 (the cover). Computed
`⟨x, y⟩` for all 903 unordered pairs in `S_new` (42 diagonal) and all 1764 pairs `S_new × S_oth`, **from the lowest
exponent** (no truncation below; state series down to `q^{−62}`) up to `q^{6−K_x−K_y}` (≥ `q^2`). Result: **all 2667 in
`δ + qℕ[[q]]`**: the 42 diagonal pairings are `1 + qℕ[[q]]`, no off-diagonal pairing has a term in degree `≤ 0`, no
negative coefficient. (E.g. `⟨b_{32937}, b_{32937}⟩ = 1 + 32q² + …`, a sum over 413 449 state pairs with Laurent coefficients.)

### 1.4 An independent canonical-basis test that scales: cyclotomic projections [computed: `checks/R29_qimage.py`, logs `R29_logs/qimage_*.log`, data `R29_data/qimage_*.json`]

**Idea.** For a dominant `λ_0`, `q_{λ_0} : 𝕍_0 → W := (V(λ_0) ⊗ V(ω) ⊗ V(ω*))_{λ_0}`, `y ⊗ w ↦ y·v_{λ_0} ⊗ w`, sends the standard basis
into the standard basis or 0 (Lusztig 14.4.11, as used in 30 Lemma 30.4) and intertwines Ψ with Lusztig's bar involution
of `W` (both fix the state vectors, 30 §§3–4). Hence for `b ∈ B_0`, `q(b)` is 0 or the canonical basis element of `W` with
the leading tensor `q(e_b)`, and the non-zero images are in bijection with the standard basis of `W` hit. **No canonical
basis of `W` and no bar involution need to be computed:** `q(x)` is automatically Ψ-invariant (palindromic combination of
state vectors), so `q(x) ∈ e + v^{−1}ℤ[v^{−1}]S_W` already *is* the canonical basis element of label `e` (uniqueness).
The test therefore reads only the pure-tensor coefficients of `q(x)`: all in `ℤ[q]` (`q = v^{−1}`), exactly one constant
term, equal to 1. State vectors are computed on the quantum side alone (Lusztig's coproduct, 0/1 minuscule bases, divided
powers on runs) — **no Gram series, no KLRW input except 29's state expressions of the classes**.

*Several left red strands* (`λ_0 = λ_1 + … + λ_k`, all minuscule, target `V(λ_1) ⊗ ⋯ ⊗ V(λ_k) ⊗ V(ω) ⊗ V(ω*)`) need in
addition that `V(Λ) → V(λ_1) ⊗ ⋯ ⊗ V(λ_k)`, `v_Λ ↦ v_{λ_1} ⊗ ⋯`, maps `B(Λ)` into Lusztig's tensor-product basis (based
submodule, Lusztig 27.1.7 / 27.3 — **[lit, not read]**). I validated it empirically: on 26's sl_6 ω_3 family (1120 classes, 117
complements) and D_5 ω_5 family (1630, 76 complements) — both equal to the canonical basis by 27 §10 and 30 Thm 30.1 —
every class passes for every prefix tried (sl_6 ω_3: `0, ω_3, ω_1+ω_5, 2ω_3, ω_2+ω_3, ω_1+ω_2+ω_3, ω_2+ω_3+ω_4`; D_5 ω_5:
`0, ω_1, ω_4, ω_5, ω_4+ω_5, ω_1+ω_4+ω_5, 2ω_5+ω_4`), with leading tensors pairwise distinct.

*Controls* (every run): (a) sums `x + y` of two surviving classes must fail — detected 50/50 in every run; (b) the source
state `m_s` of a surviving complement must fail when another summand survives — failures observed in every run where
expected (e.g. D_6 ω_6, `λ_0 = ω_5`: 28 of 58).

**Results for D_6 ω_6** (29's `types_D6_w6.json.gz`, all 32 948 classes, every run):

| left reds | dim target | surviving classes | of the 160 | of the 18 Laurent | failures | leads distinct, onto target |
|---|---|---|---|---|---|---|
| none (`λ_0 = 0`, i.e. `p_0`) | 32 | 32 | 7 | 0 | 0 | yes (32/32) |
| `ω_1` | 112 | 112 | 14 | 0 | 0 | yes |
| `ω_5` | 182 | 182 | 17 | 0 | 0 | yes |
| `ω_6` | 183 | 183 | 24 | 1 | 0 | yes |
| `ω_5, ω_6` | 768 | 582 | 37 | 2 | 0 | distinct |
| `ω_1, ω_6` | 588 | 527 | 36 | 2 | 0 | distinct |
| `ω_6, ω_6` | 544 | 252 | 24 | 1 | 0 | distinct |
| `ω_1, ω_5, ω_6` | 2368 | 1586 | 54 | 5 | 0 | distinct |
| `ω_5, ω_6, ω_6` | 2044 | 718 | 37 | 2 | 0 | distinct |
| `ω_1, ω_5, ω_6, ω_5, ω_6` | 14 720 | 2337 | 54 | 5 | 0 | distinct |

Every surviving image has all coefficients in `ℕ[q]` (positivity, as Prop. 30.7′'s by-product predicts). **Covered
non-trivially: 2337 distinct classes** (union of all runs; the last prefix contains the others), **54 of the 160**, **5 of the 18 Laurent ones**
(32938, 32944, 32945, 32946, 32947). Coverage saturates because a sum of minuscule weights pairs to 0 with the nodes 2, 3, 4
of `D_6`, so only `b ∈ B(∞)` outside `f θ_2 + f θ_3 + f θ_4` survive (Lusztig 14.4.11); non-minuscule `λ_0` would need
`B(λ_0)`, i.e. `B(∞)`, which is what does not scale. The other 30 611 classes are tested only in the weak sense that their
images vanish (a wrong class could still vanish).

**Two by-products** (Part 3): `p_0(b_{17033}) = 0` and `p_0(b_{32805}) = v_{w_0ω} ⊗ v′_{ω*}` exactly; and the expansion of the
invariant vector in the surviving images gives Ext polynomials from the quantum group alone (§3.4).

### 1.5 Distinctness of the 32 948 classes [computed: `checks/R29_distinct.py`, log `R29_logs/distinct_D6_w6.log`]

Fingerprint of a class `b`: the coefficients `[q^e]⟨b, m_t⟩`, `−40 ≤ e ≤ 8`, for 24 reference states `t` (12 random states of the
block, 12 random family states). Equal classes have equal fingerprints. State series from the C kernel (validated, §1.3),
class assembly mine. **All 32 948 fingerprints are pairwise distinct**, so no two classes are equal; and **no fingerprint
coefficient is negative** (as it must be: `⟨b, m_t⟩ = dim_q Hom(P′_b, P′_t)`), a further sign/positivity check of every class.
(A first run, `…_v1_BUG_laurent_window.log`, had a window bug in *my* assembly for negative Laurent shifts — the top `|k|`
entries were dropped — which showed up as 39 negative coefficients; fixed and rerun. Kept for the record.)
Also: the cover's and 17033's rows have `[q^0] = δ` against all 32 948 classes (§3.4).

### 1.6 Verdict on Part 1

The type list is **correct and complete as far as I could test**: the mathematics (Lemma 29.1, Lemma 26.8, the count) is
sound and is now unconditional given 30 Thm 30.1(d′); my own Gram code reproduces the certificate on a sample containing
both shift-2 Laurent classes; the quantum-side projections confirm canonical-basis membership for 2337 classes including
54 of the 160, and are consistent (images 0) for the rest. Not reproduced: the full `32 948²` (F1)/(F4) check; the
membership of the other 106 new classes (and 13 Laurent ones) in `B_0` by a test independent of the Gram series.

---

## 2. Part 2 — the leading-state rule

### 2.1 Theorem 29.B, given 29.A [proved]

Induction along `◁`: at label `L` every `U(L′)`, `L′ ◁ L`, is known (induction + bijectivity), so by 29.A the only unknown
summand of `P′_{s(L)}` is `P′_{U(L)}`, once, unshifted; Lemma 29.1(i) gives residual `b_{U(L)}`, (ii) certifies it;
bijectivity of `L ↦ U(L)` gives completeness. Correct as stated, with "positivity, (S)" now 30 Thm 30.1(d′). The phrase
"if 29.A fails at some label, this is detected (the residual there is not of norm `1 + qℤ[[q]]`)" is slightly loose: a
failure can also produce a residual 0 or a *correct* class at the wrong label; what is true is that no false class is ever
output and completeness is checked by the count.

### 2.2 Is 29.A stated precisely; what the logs support

* **Imprecise points.** (a) "For every such case and every alphabet order" — "such" has no antecedent; as a conjecture it
  should be quantified over all simply-laced `g`, minuscule `ω`, all total orders on `I`. (b) The order `◁` compares the
  tuples `γ′`, `γ` lexicographically after their heights; this tie-break is arbitrary — by Lemma R29.1 below the
  statement holds for *any* total order refining the partial order "`γ″ ≤ γ′` componentwise, and `γ_new ≤ γ` if `γ″ = γ′`",
  so the conjecture should be stated for that partial order. (c) Inside a block the order is by the plain KR word `i_π`,
  the state uses the letter-wise word `a_π` — correct in 29_lib, but Def. 29.2 should say "the KR word `i_π` (not `a_π`)".
  (d) "`c_{LL′} ∈ ℕ[q^{±1}]` palindromic" is automatic (multiplicities of a self-dual projective), not part of the content.
* **Logs** [read]: `29_logs/tri_A5_w3_V2{,_rev}.log`, `tri_D5_w5_V2{,_rev,_o2}.log` (`{'ok': 1120}`, `{'ok': 1630}` in every
  order), `tri2_A6_w3.log` (`{'ok': 7914}`, 194 sampled residual norms), `tri2_D6_w6.log` (`{'ok': 32948}`, 340 sampled
  residual norms). They support the claim as computed.
* **Circularity at D_6 ω_6 (E3).** 155 of the 160 classes were *found* as residuals of V2 leading states (r1: 141,
  shifted scan: 14; the scan roughly in label order), so at the labels concerned "exactly one new class, coefficient 1" is
  partly built into the family. The D_6 ω_6 run is a genuine test at the 32 788 labels whose classes came from 26 (only 3 of
  26's sources are leading states) and of the global bijection, but not an independent test at the 160. The sl_7 ω_3 run is
  against a family not built from leading states — genuine.

### 2.3 Own reproduction in sl_6 ω_3 [computed: `checks/R29_lead.py`, logs `R29_logs/lead_A5_w3_{natural,reversed,31524}.log`]

Re-implemented from Def. 29.2 alone: roots, Kostant partitions, good Lyndon words (Leclerc's recursion), KR and letter-wise
words, labels, leading states, the order; decomposition of `m_{s(L)}` in 26's stored family (`26_data/canonfast_A5_w3.json.gz`,
= canonical basis) by **own brute-force Gram series** and the exact solve `c = C′^{−1}g` (`[q^{<0}]C′ = 0`, `[q^0]C′ = I`,
symmetric checked; `c` palindromic, finite at `K`, non-negative — asserted for every label). **Independent check of the
words:** for every degree `β` with ≤ 4000 words (48 degrees) the set of KR words `{i_π}` equals the set of *good* words
computed from scratch as the pivot columns (columns in decreasing lexicographic order) of Lusztig's form `((θ_u, θ_w))` at
a random `v mod p` (Leclerc: good words = max-words of the dual of `f`): **0 mismatches**.

| alphabet | labels unit-triangular | label ↔ class | leading states with shifted summands |
|---|---|---|---|
| natural (1,2,3,4,5) | **1120 / 1120** | bijective | 260 (= 29's count) |
| reversed (5,4,3,2,1) | **1120 / 1120** | bijective | 260 |
| (3,1,5,2,4) | **1120 / 1120** | bijective | 354 |

### 2.4 29.A in canonical-basis language [proved, given 30 Thm 30.1 and 30 Lemma 30.5(c)]

Notation of 27 §5.1/30 §1.3: `𝕍 = f ⊗ V(ω) ⊗ V(ω*)`, `m_s` the state vector, `B_0` the canonical basis; by 30 Thm 30.1
`[P′_s] = m_s` and `{[P′_T]} = B_0`. For `s(L) = a_π W_ω b_γ W_{ω*} c_{γ′}`:
`m_{s(L)} = F_{c_{γ′}}( F_{b_γ}( θ^{(a_π)} ⊗ v_ω ) ⊗ v′_{ω*} )`, `θ^{(a_π)} ∈ f` the divided-power monomial of the word.

**Lemma R29.1.** Let `(f-UT)_β` be the statement: *for every Kostant partition `π` of `β`,
`θ^{(a_π)} = b_π + Σ_{σ ⊢ β, i_σ > i_π} c_{πσ} b_σ` in `f` (`c_{πσ} ∈ ℕ[v^{±1}]`), for a bijection `π ↦ b_π` onto `B(∞)_β`.*
Then 29.A holds in the block `(γ, γ′)` iff `(f-UT)_{ν−γ−γ′}` holds; and then `U(L)` is the canonical basis element with
Lusztig label `b_π ⊗ v_{ω−γ} ⊗ v′_{ω*−γ′}`.
*Proof.* 30 Lemma 30.5(c): `Ψ = Θ ∘ (‾ ⊗ Ψ_{V⊗V*})`, `Θ ∈ U^- ⊗ U^+` (completed), `Ψ_{V⊗V*} = Θ′ ∘ (‾ ⊗ ‾)`. On a pure tensor
`b ⊗ v_λ ⊗ v′_{λ′}` (`b ∈ B(∞)`), `Ψ_{V⊗V*}` produces `v_{λ−μ} ⊗ v′_{λ′+μ}`, `μ ≥ 0`, and `Θ` then raises the two `V`-factors by
`μ_1, μ_2 ≥ 0` while raising the `f`-degree by `μ_1 + μ_2`. Hence every correction term of `Ψ(b ⊗ v_λ ⊗ v′_{λ′})` lies in a
block `(γ_new, γ″)` with `γ″ = γ′ − μ − μ_2 ≤ γ′`, and `γ_new = γ + μ − μ_1 ≤ γ` when `γ″ = γ′`, not both equal
("strictly higher block"); in the block itself `Ψ(b ⊗ w) = b ⊗ w` (`b̄ = b`). Consequently each canonical basis element is
`e + (strictly higher blocks)`, and a Ψ-invariant vector of the form `e + (strictly higher blocks, any Laurent
coefficients)` equals `b_e + Σ` (canonical basis elements of strictly higher blocks) (peel off the lowest block present).
Now `F_{b_γ}(y ⊗ v_ω) = y ⊗ v_λ + (terms where some `F` hits `f`: `f`-degree raised, same `γ′`)` and
`F_{c_{γ′}}(z ⊗ v′_{ω*}) = z ⊗ v′_{λ′} + (terms where some `F` hits the first two factors: `γ″ < γ′`)`, with coefficient exactly 1
on the displayed terms; `F` commutes with Ψ and `Ψ(y ⊗ v_ω) = ȳ ⊗ v_ω`, `Ψ(z ⊗ v′_{ω*}) = Ψ(z) ⊗ v′_{ω*}` (`U^+` kills highest
weight vectors). So for every `y ∈ B(∞)_β`, `F_c(F_b(y ⊗ v_ω) ⊗ v′) = b_{y⊗v_λ⊗v′_{λ′}} + Σ_{strictly higher blocks}`. Writing
`θ^{(a_π)} = Σ_σ c_{πσ} b_σ` (positivity of monomials in `B(∞)`), the same-block part of `m_{s(L)}` is
`Σ_σ c_{πσ} b_{b_σ⊗v_λ⊗v′_{λ′}}` and everything else lies in strictly higher blocks, which `◁` places earlier. So unit
triangularity of `m_{s(L)}` in the block is exactly `(f-UT)`. ∎

So **29.A is a statement about Lusztig's `B(∞)` and the letter-wise KR monomials only; the red strands contribute
nothing** (Lusztig's tensor-product triangularity does all the work). This also explains 29's observation that the block
of every label equals Lusztig's label (§2.1 of 29): it is forced.

### 2.5 Is `(f-UT)` known? Literature and a proof route

* **Multiplicity-free `π`: a theorem.** Then `a_π = i_π` (KR's word). KR Thm 7.2(ii) [lit, read via ar5iv of arXiv:0909.1984]:
  `i_π` is the highest word of `L(π)`, with `dim_q e(i_π)L(π) = κ_{i_π}`; KR §6.1 (citing Leclerc Prop. 56) and Prop. 8.4 [lit, read]:
  `κ_{l(β)} = 1` for the natural orderings in types A, D, E, so `κ_{i_π} = 1` for multiplicity-free `π`. With the multiplicity
  of `P(σ)` in the divided projective `R e^{(i)}` equal to `dim_q e^{(i)}L(σ)` (adjunction) and `[P(σ)] ↦ b_σ` (Varagnolo–
  Vasserot Thm 4.5, as in 30 Lemma 30.7″), `(f-UT)` holds for such `π`: any `σ ≠ π` with `e(i_π)L(σ) ≠ 0` has
  `i_π ≤ i_σ` (highest word) and `i_σ ≠ i_π`. [proved, given the cited statements]
* **Repeated roots: not in the literature I found; a route.** Two reductions [proved]: (R1) *products*: if
  `θ^{(l(β_k)⟨m_k⟩)} = b_{β_k^{m_k}} + (b_σ with i_σ > l(β_k)^{m_k})` for each block, then `(f-UT)` holds for
  `π = β_1^{m_1} ⋯ β_r^{m_r}`: summands `P(τ)` of `Ind(P(σ_1) ⊠ ⋯ ⊠ P(σ_r))` have `L(σ_1) ⊠ ⋯` in `Res L(τ)`, so the
  concatenated highest word occurs in `L(τ)` and `i_τ ≥ i_{σ_1}⋯i_{σ_r} ≥ i_π`, with `τ = π` exactly once (the count of
  `i_π` in `L(π)` is `κ_π = ∏ κ_{β_k^{m_k}}`); runs never merge at block junctions (a Lyndon word of length ≥ 2 has first
  letter < last letter). (R2) *root powers*: for `σ ⊢ mβ`, `σ ≠ β^m`, `i_σ > l(β)^m` holds as soon as `l(β)^m` is the
  lexicographically smallest good word of degree `mβ` — **computed true** for every root and every `m` with `mβ ≤ ν` in
  sl_6 ω_3, D_5 ω_5, D_6 ω_6, sl_7 ω_3, E_6 ω_1, sl_8 ω_4, five alphabet orders each (`checks/R29_minword.py`,
  log `R29_logs/minword.log`: 0 exceptions) — not proved. What remains is the **unit multiplicity** of `P(β^m)` in
  `R e^{(l(β)⟨m⟩)}`. Kleshchev (arXiv:1210.6556, §2.8, Lemma 2.28, Prop. 2.31) [lit, read in ar5iv summary form; not
  checked verbatim]: an *extremal* word `i_1^{a_1}⋯i_b^{a_b}` of an irreducible `L` has `dim_q e(i)L = ∏[a_k]!`, and the word
  obtained by adding the exponents of extremal words of the factors is extremal for an induction product, with the head
  occurring once. `L(β)^{∘m}` is irreducible (KR Lemma 6.6 [lit, read]). So unit multiplicity follows if **`l(β)` is an
  extremal word of the cuspidal module `L(β)`** — true whenever `L(β)` is homogeneous (all words multiplicity one, no two
  equal adjacent letters, so every word is extremal), and KR Lemma 8.3 / Prop. 8.4 [lit, read] state that the cuspidal
  modules in types A, D, E (KR's ordering, except 12 roots of `E_8`) are homogeneous. **Assessment:** a proof of 29.A for
  the natural order in types A, D, `E_6`, `E_7` is within reach along this route (needs: the exact hypotheses of
  Kleshchev's Prop. 2.31, a proof of (R2), and the identification of KR §8's ordering with the alphabet used); for other
  alphabet orders the homogeneity of cuspidal modules is not covered by KR §8 [not checked].
* **What the other suggested sources give** (for the record): Reineke (math/0104284, as read by 29's sub-agent) gives
  unit-triangular monomials adapted to a *quiver orientation*, not KR words — in type A with the natural order the
  letter-wise word of a root power `i^m (i+1)^m ⋯ j^m` is such an adapted word with every vertex once, hence its monomial is
  the canonical basis element itself (constant sheaf on the whole representation space) [standard; not checked in the
  source]; Lusztig's tight monomials classify monomials *equal* to canonical basis elements in small rank — irrelevant to
  unit triangularity; Leclerc (math/0209133) gives good words as max-words of the dual canonical basis — the input of KR.
  I found no published statement of `(f-UT)` for letter-wise words with repeated roots.

---

## 3. Part 3 — audit of the cover finding

### 3.1 The self-pairings and Proposition 29.3

* [computed: `checks/R29_selfpair.py`, log `R29_logs/selfpair.log`; own brute force over all self-bijections] With `s_c`
  built independently (first admissible colour at each step of a reduced path `ω → w_0ω`), and with 29's strings:
  `[q^0]G_{s_cs_c} = 2`, lowest exponent 0, for **D_6 ω_6** (3456 bijections; `G = 2 + 154q² + 2962q⁴ + …`), **E_6 ω_1**
  (6912; `2 + 212q² + …`), **sl_8 ω_4** (3456; `2 + 156q² + …`); `= 1` in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1,
  D_6 ω_1, sl_6 ω_3, sl_7 ω_3, D_5 ω_5. So `Ae_{s_c} ≅ P′ ⊕ P″` (two non-isomorphic summands, both unshifted) at the three
  thresholds — by Lemma 26.8, i.e. 30 Thm 30.1(d′).
* **29's proof of Prop. 29.3** [checked]: correct given its inputs; the input "the leading state `t` of 17033's label contains
  `b_{17033}`" is a computed decomposition (29 §4.7). Its hypothesis list should drop "(F3)-as-used" in favour of the
  uniqueness characterisation of `L` (24 Prop. 24.1) and "positivity" in favour of 30 Thm 30.1(d′).
* **Independent proof** [proved, given KIHRT Thm 4.38 (graded `η`, as used in 30) and Lemma 7.3; computed decomposition]:
  for an indecomposable `P′_T`, `T^+ ⊗_A P′_T = P′_T/Γ_+P′_T` is 0 or an indecomposable projective of `T^+ = A/Γ_+` (its
  endomorphism ring is a quotient of a graded-local ring), non-zero iff `L_T` is killed by `Γ_+`, and its class in
  `K_0(T^+) ≅ (V(ω) ⊗ V(ω*))_0` is `p_0(b_T)`. KIHRT Lemma 7.3: `L` is the head of `T^+e_{s_c}`, whose class is
  `p_0(m_{s_c}) = v_{w_0ω} ⊗ v′_{ω*}`. Hence the cover of `L` is the unique `T` with `p_0(b_T) = v_{w_0ω} ⊗ v′_{ω*}`. Computed
  (§1.4): `p_0(b_{32805}) = v_{w_0ω} ⊗ v′_{ω*}`, `p_0(b_{17033}) = 0`, and no other class has this image. So **`P′_{32805}` is the
  cover**, and since `p_0(e) = 0` for every standard basis vector with `f`-degree > 0, the leading tensor of `b_{32805}` is
  `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` — the label claimed. (This uses 29's state expression of 32805, which my Gram sample and the
  projections test, but no Gram series and no leading state.) **General form [proved, given KIHRT Lemma 7.3 and 30 Thm 30.1(d′)]:** for every minuscule pair, `Ae_{s_c} ≅ P′_c ⊕ Q` with
  `Q = Γ_+Q` (every summand of `Q` has a simple not killed by `Γ_+`): `T^+e_{s_c}` has a unique simple quotient, hence is
  indecomposable, so exactly one summand of `Ae_{s_c}` survives modulo `Γ_+`, and it is the cover. `Q = 0` iff `s_c` is whole;
  at the three thresholds `Q` is indecomposable (`[q^0]G = 2`). Note that `T^+e_{s_c}` stays indecomposable at the threshold:
  KIHRT's Lemma 7.3 ("unique simple quotient of the standard = projective module") is **not** contradicted; only the lift
  `Ae_{s_c}` to the non-cyclotomic algebra splits, its extra summand `P′_{17033}` satisfying `P′_{17033} = Γ_+P′_{17033}`.

### 3.2 Every use of "`Ae_{s_c}` indecomposable / `L` its unique simple quotient / `P_0 = Ae_{s_c}` / `L` graded by the head of `Ae_{s_c}`"

Found by reading the sections named in the brief and by search for `s_c`, `e_c`, `g_c`, "head", "cover", `P_0`, `P_L`,
`P′_c` in 24–28, 30 (24 Prop. 24.6 included because Cor. 25.7 uses it).

| place | what it says | verdict |
|---|---|---|
| 25 §0.0 concl. 2, §2.7 "End terms", §3 (`P_0 = P_L`, `P_{2N} = P_L⟨2N⟩`) | abstract projective cover of `L` | **unaffected** |
| 25 §2.6 step 3(e) | `L_co` ↦ `L` by uniqueness (unique simple killed by `Γ_+ + Γ_−`; KIHRT Lemma 7.3's "killed by all `E_i`") | **unaffected** (no head of `Ae_{s_c}` used) |
| 25 §2.6 parenthetical / §0.0 "not claimed" (`k = 0` from "`L` one-dimensional at each cup state, zero elsewhere") | computed support of `L` | **unaffected** by the finding (`e_{s_c}L = Hom(Ae_{s_c}, L)` is still 1-dimensional: exactly one summand has head `L`); still computed only in small cases; superseded by 30 Cor. 30.10(a) |
| 25 Cor. 25.7 step 3 ← 24 Prop. 24.6 | linearity at the type of `L` via `T^+`, Koszulity | **unaffected** (abstract `L ∈ Irr T^+`) |
| 26 §7.1 **(F3)** | "`c ∈ 𝒯` with `g_c = e_{s_c}` … `L` is the head of `Ae_{s_c}` … KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` *is* `Ae_{s_c}` (25 §2.7 step 3(e))" | **false at the thresholds** in two clauses: `g_c = e_{s_c}` is unsatisfiable there; and "KIHRT's projective *is* `Ae_{s_c}`" is wrong in general — it is the cyclotomic projective `T^+e_{s_c} = Ae_{s_c}/Γ_+e_{s_c}` (27 §5.1′ correctly says "image"). Citation slip: the step is 25 **§2.6** step 3(e). "`L` is a quotient of `Ae_{s_c}`" stays true. Needs rewording to (F3′) (repair list) |
| 26 Thm 26.12 | stated under (F1)–(F6) with (F3) as above | **needs rewording**: as written it does not apply at the thresholds (hypothesis fails), it does not assert anything false; with (F3′) the proof is unchanged ((a), (b) do not use (F3); (c) needs only "`L` = head of `P′_c` in degree 0"; (d) uses `K_0 = κe_c`) |
| 26 Lemma 26.6 / §3.1 | "`c` the type of the projective cover of `L`", "`L` is the simple head of `P′_c` in degree 0" | **unaffected** (abstract `c`) |
| 26 Prop. 26.13(a), proof | "`g_c = e_{s_c}` is ⋆-fixed …; `e_{s_c}L = Hom(P′_c, L)`" | **gap at the thresholds** (`g_c ≠ e_{s_c}`); repaired in one line: `e_{s_c}` is ⋆-fixed, `e_{s_c}L = Hom(Ae_{s_c}, L) = κ` in degree 0, so `L^⊛` is a degree-0 quotient of `Ae_{s_c}`, i.e. `L` or the other summand's head; the latter is not killed by `Γ_+` while `L^⊛` is; so `L^⊛ ≅ L`. (Also 30 Cor. 30.8(b) / 30.10(a).) **The statement (a) holds for every minuscule pair** |
| 26 Remark after Prop. 26.13; §12′ "Proposition 26.13: (a) … once `Ae_{s_c}` is indecomposable (true whenever `s_c` is whole, in all computed cases)"; REVISION NOTES "Optional point" | indecomposability of `Ae_{s_c}` "true in every computed case" | **false** (D_6 ω_6, E_6 ω_1, sl_8 ω_4); the conclusion is still right (by the repair above) |
| 26 §10.3 (3), `26_thresh.py`/`26_terms.cover_state` | cover := the whole class isomorphic to the cover state | **wrong cover at the thresholds** (17033 at D_6 ω_6); those numbers were already declared meaningless (incomplete family) — add this second reason; any E_6 ω_1 / sl_8 ω_4 terms run must select the cover by `p_0(b_T) = v_{w_0ω} ⊗ v′_{ω*}` (or label `(ν, 0, ∅)`) |
| 26 §4 (`H_0(P_•)` "a quotient of `P′_c` (head `L`)"), §8 | small cases only | **unaffected** |
| 27 Thm 27.1(I), hypothesis "26 (F3)" | used only as "`L` is a quotient of `Ae_{s_c}`" | **needs rewording** (cite the true clause) |
| 27 Thm 27.1(I)(b) step 2 | "`L_co` is a quotient of `P^{(0,N)}_{i_λ}`, which is the image of `Ae_{s_c}` …, **and `Ae_{s_c}` has simple head `L`**" | last clause **false at the thresholds**; it is used only to say "`L` is the pull-back of `L_co`", which holds by uniqueness (24 Prop. 24.1, 25 §2.6 step 3(e)); the rest of step 2 (pairings with `x_c`) never uses it. **Theorem unaffected; rewording** |
| 27 step 1 (KIHRT Prop. 7.5: `[L_co]`'s projection is `[P^{(0,2ρ^∨)}_{i_λ}] = F_{i^λ}v_h ⊗ v_{h*}`) | cyclotomic class | **unaffected** (and consistent: `T^+e_{s_c}` is indecomposable, `p_0(m_{s_c})` is one canonical basis element) |
| 27 step 1 "(Alternative, R27: `dim_q e_cL = 1`)" | with `e_c = e_{s_c}` | **unaffected** (still 1) |
| 28 P28.4, §2 (`e_uL` one-dimensional at cover states, `Ext^{2N}(L, Ae_u)`) | from 25 Thm 25.6 | **unaffected**; 28's loader and stored resolutions do not reach the thresholds |
| 30 Cor. 30.10 hypotheses ("`L` … a quotient of `Ae_{s_c}` with `e_{s_c}` in degree 0; 26 (F3)") | grading by `e_{s_c}L` in degree 0 | **unaffected** (`e_{s_c}L` is 1-dimensional in every case) — cite "quotient" only |
| 30 Cor. 30.10(a) ("graded so that `e_{s_c}L` sits in degree 0 (27 §5.1′, **the head of `Ae_{s_c}`**)") | parenthesis | **wording false at the thresholds** (`L` is the head of the summand `P′_c`; the head of `Ae_{s_c}` is `L ⊕ L_{17033}`); the proof never uses it — **unaffected** |
| 30 Cor. 30.10(b) `P_0 = P′_c`; proof ("let `P′_c` be the self-dual projective cover") | abstract | **unaffected** |
| 30 Lemma 30.9, Cor. 30.11, Remark (iii) | no cover; (iii) "`m_s ∈ B_0` iff `Ag_s` indecomposable" | **unaffected**; (iii) is the reason `m_{s_c} ∉ B_0` at the thresholds |

### 3.3 The "every minuscule pair" theorems

* **25 (linearity, self-duality, `P_0 = P_L`, `pd L = 2N`):** never uses `Ae_{s_c}`; **still a theorem** at D_6 ω_6, E_6 ω_1,
  sl_8 ω_4.
* **30 Cor. 30.10 (terms = coefficients of the invariant vector in `B_0`):** the proof uses the abstract self-dual cover
  `P′_c` and 27 Thm 27.1(I)(b), whose only false clause is inessential (above). **Still a theorem** at the thresholds.
* **Consistency with the cover's label.** The invariant vector `(−q)^N x = Σ_λ (−q)^{ht(λ−w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}` has exactly
  one pure tensor with constant coefficient, `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (`λ = w_0ω`). Since `b_T ∈ e_T + qℤ[q]S`, the
  coefficients `a_T` of the expansion lie in `ℤ[q]` with `a_T(0) =` the coefficient of `e_T`; so the unique `T` with
  `m_T(0) ≠ 0` — the cover — is the canonical basis element with label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`. At non-threshold cases this
  element is `m_{s_c}` itself; at the thresholds `m_{s_c} = b_{(ν,0,∅)} + b_{17033}`. **Fully consistent with 29**, and
  confirmed numerically (§3.4: the quantum-side coefficient with constant term belongs to 32805 in every projection).

### 3.4 The corrected D_6 ω_6 terms (h ≤ 10)

* **Status.** Result **modulo** 25 Cor. 25.7 / 30 Cor. 30.10(b) (linearity), (26.6), 30 Thm 30.1(d′) (positivity of the
  family, so that (26.6) applies), and 29's computations (the family; `29_thresh.py` levels 1–10, not reproduced in full).
  The cover choice is now proved (§3.1). Not refereed before this report. Levels `h = 11 … 16` (and hence the totals beyond
  `h = 10`) are still not computed; the cover's own column is now known in full from the quantum side.
* **Independent check from the quantum group alone** [computed: `R29_qimage.py --terms`, logs `R29_logs/qimage_D6_w6*.log`]:
  in each projection the invariant vector's image is expanded in the surviving images; by Cor. 30.10(c) the coefficient of
  `q(b_T)` is `E_T(−q)`. **For every surviving type in every run (32, 112, 182, 183, 582, 527, 252, 1586, 718, 527, 2337 types)
  the quantum-side Ext polynomial agrees with 29's stored `ext[T]` for `h = 0 … 10`, coefficient by coefficient; no
  surviving type with zero quantum coefficient has non-zero 29 terms.** Union: 1931 of the 28 471 types that occur by
  `h = 10`. The type with a constant term is 32805 in every run, with the **full** column
  `1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1` at `t^0, t^2, …, t^{30}` `= ∏_{i=1}^{5}(1 + t^{2i}) = P(OGr(6,12))(t²)` —
  so P29.10's prediction for the cover column holds through `h = 30` (29 had it to `h = 10`), palindromic. Validation of the
  method: sl_6 ω_3 and D_5 ω_5 give the Poincaré polynomials of `Gr(3,6)` and `OGr(5,10)` for their (whole) covers.
* **`h = 1`, `h = 2`** [computed: `checks/R29_coverrow.py`, log `R29_logs/coverrow_D6_w6.log`; `checks/R29_h2.py`, log
  `R29_logs/h2_D6_w6.log`]. Only 10 of the 124 `h = 1` types and 46 of the 675 `h = 2` types survive a projection, so the totals
  were recomputed from the Gram data. By (26.6), `C′(−t)^{−1} = I + C_1t + (C_1² − C_2)t² + …`, so `E(1) = Σ_U [q^1]C′_{Uc}` and
  `E(2) = Σ_{V∼c} deg(V)·[q^1]C′_{Vc} − Σ_U [q^2]C′_{Uc}`. **Own brute force (no kernel), row of `c = 32805` against all 32 948
  classes, exact from the lowest exponent to `q²`:** `[q^{<0}] = 0` and `[q^0] = δ` for every class; **124** arrows, all
  entries 1; `[q^2]C′_cc = 123`, so `Ext²(L, L) = 124 − 123 = 1 = b_2(OGr(6,12))`; `Σ_U [q^2]C′_{Uc} = 2332`. Rows of the 124
  neighbours (C-kernel state series, validated in §1.3, my assembly): all clean, degrees 15 … 95 (median 21),
  `Σ deg(V) = 3009`, so **`E(2) = 3009 − 2332 = 677`**. Both totals equal 29's. Controls with the same code: sl_6 ω_3 cover
  21 arrows, D_5 ω_5 26 arrows (= 26's), both with `Ext² (L,L) = 1`; 17033: 20 arrows, `20 − 13 = 7` (= 29's numbers for the
  wrong cover).
* **Plausibility of 124.** The `h = 1` totals of the earlier cases are 21 (sl_6 ω_3, `N = 9`), 26 (D_5 ω_5, 10), 42 (sl_7 ω_3,
  12). 124 at `N = 15` is a jump, but an honest one: the cover is no longer a state projective, and of its 124 neighbours 103
  are whole types, 19 are 26's complements and 2 are among the 160; two of the neighbours (32797 and 32818, both among the 160)
  have degree 95. The number is reproduced by two independent codes (29's kernel-based `29_thresh.py`, my brute
  force) from the same certified family, and its `Ext²(L,L) = 1` and the whole cover column agree with `H^*(OGr(6,12))`
  (which the wrong cover violates: `Ext²(L_{17033}, L_{17033}) = 7`). I consider it correct.

---

## 4. Errors, ranked

No mathematical error was found in 29's proved statements (Lemma 29.1, Thm 29.B, Prop. 29.3) or in its D_6 ω_6 type list,
as far as tested. The errors are of scope, framing and evidence in 29, and of wording/hypotheses in the fronts that 29's
finding touches.

* **E1 (26; the most consequential).** 26's hypothesis (F3) ("`g_c = e_{s_c}`", "KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` *is* `Ae_{s_c}`")
  is false/unsatisfiable at D_6 ω_6, E_6 ω_1, sl_8 ω_4, so Thm 26.12 as stated does not apply there; Prop. 26.13(a)'s proof
  has a one-line gap there and its Remark ("`Ae_{s_c}` indecomposable … in every computed case") is false; 26's code picks the
  wrong cover there. All repairable without changing any conclusion (§3.2, P-26.1–4). No "every minuscule pair" theorem is
  affected (25 Cor. 25.7, 30 Cor. 30.10: §3.3).
* **E2 (29, framing).** 29 treats positivity, (S) and "projectives = canonical basis" as hypotheses or open; all are theorems
  (30 Thm 30.1, Cor. 30.8). Every "given positivity and (S)" in 29 is unconditional modulo 30's literature, and the 160 classes
  are canonical basis elements by 30 Thm 30.1(c) once certified (R29-1).
* **E3 (29, evidence).** The D_6 ω_6 test of 29.A is partly circular at the 160 labels (their classes were extracted from
  those leading states); P29.9 "holds" there is a consistency check, not a test (§2.2, R29-4).
* **E4 (29, assessment).** "29.A is proved nowhere; the literature gives the `U(n⁻)` part only with multiplicity `∏[m]!`":
  29.A is equivalent to a statement on `f` alone (Lemma R29.1); its multiplicity-free part *is* Kleshchev–Ram's theorem; the
  repeated-root part reduces to root powers and has a concrete route (§2.5, R29-6).
* **E5 (27, 30; wording).** 27 Thm 27.1(I)(b) step 2 ("`Ae_{s_c}` has simple head `L`") and 30 Cor. 30.10(a) ("the head of
  `Ae_{s_c}`") are false at the thresholds; neither is used (P-27.1, P-30.1).
* **E6 (29, statement).** Conj. 29.A: no quantifier ("every such case"), order defined only through code conventions; Thm 29.B's
  sentence "failure is detected"; Lemma 29.1's superfluous sign clause; Prop. 29.3's dated hypothesis list (R29-2, -3, -5, -7).
* **E7 (process; minor).** 26's (F3) cites "25 §2.7 step 3(e)" for a step that is 25 §2.6 step 3(e).

## 5. Repair list for 29

* **R29-1 (framing, E2).** Everywhere "given positivity and (S)" / "given (S)" (§0, §4.1, §4.4 Lemma 29.1, §5 Thm 29.B and
  "Soundness", §6, §8): replace by "by 30 Thm 30.1(d′) and Cor. 30.8 (no WebCB Thm 7.4)". §1 last bullets, §5 "the red
  strands", §8 "No source … for the canonical-basis identification of `T̃`'s projectives" and "Conjectured: that the 160
  D_6 ω_6 classes are Lusztig's canonical-basis elements": replace by 30 Thm 30.1(c) — the certified classes *are*
  canonical basis elements; cite this report's projection test (§1.4) as the independent check. §1 "Lusztig's 27.3:
  `Θ ∈ U^- ⊗ U^+` (inferred; 27.3.1 not read)" → 30 Lemma 30.5(b), (c).
* **R29-2 (Lemma 29.1).** In (i)/(ii) state the shift bound (`g_T` has no term below `q^{−K}`, by positivity); in (ii) note that
  the sign is always `+` and that certification of `r` also certifies every extracted multiplicity (§1.1).
* **R29-3 (Def. 29.2, Conj. 29.A).** Quantify over all simply-laced `g`, minuscule `ω`, total orders on `I`; replace "every
  such case" (no antecedent); define the inner order by the plain KR word `i_π`; state the order as the partial order of
  Lemma R29.1 (any refinement works); drop "palindromic, in `ℕ[q^{±1}]`" from the content (automatic). Add the equivalent
  form `(f-UT)` (Lemma R29.1): 29.A is a statement about `f` and `B(∞)` only.
* **R29-4 (E3, §4.7, §5, §8).** Say that at D_6 ω_6 the test of 29.A is not independent at the 160 labels whose classes were
  found as residuals of their own leading states; the genuine tests are sl_6 ω_3, D_5 ω_5, sl_7 ω_3 and the 32 788 old
  labels of D_6 ω_6.
* **R29-5 (Thm 29.B).** Replace "if 29.A fails at some label, this is detected (the residual there is not of norm
  `1 + qℤ[[q]]`)" by "if 29.A fails, no false class is ever output; completeness is checked by the count" (§2.1).
* **R29-6 (§5 "What the literature gives").** Add: for multiplicity-free `π` (natural order, KR's `κ = 1`) 29.A *is* KR Thm 7.2(ii)
  + VV Thm 4.5 + Lemma R29.1; the repeated-root part reduces to root powers (§2.5 (R1), (R2)) and has a proof route via KR
  Lemma 8.3 / Prop. 8.4 (homogeneous cuspidals) and Kleshchev arXiv:1210.6556 Lemma 2.28, Prop. 2.31 (extremal words).
* **R29-7 (Prop. 29.3).** Hypotheses: replace "(F3)-as-used" by "`L` is the unique simple killed by `Γ_+ + Γ_−` (24 Prop.
  24.1) and a quotient of `Ae_{s_c}` (KIHRT Lemma 7.3)", "positivity" by 30 Thm 30.1(d′). Add the cyclotomic proof (§3.1:
  `p_0(b_{32805}) = v_{w_0ω} ⊗ v′_{ω*}`, `p_0(b_{17033}) = 0`) and the remark that KIHRT's `T^+e_{s_c}` stays indecomposable.
* **R29-8 (§6 terms).** Status line: "theorem modulo 25 Cor. 25.7, 30 Thm 30.1(d′)/Cor. 30.10 and 29's computations (family;
  `29_thresh.py` levels 1–10)"; record the independent confirmations (§3.4: 1931 types type by type; the cover's column to
  `h = 30`; the `h = 1`, `h = 2` totals). The cover column is now known in full (`P(OGr(6,12))(t²)`), so the `h ≤ 16` run is
  needed only for the other types.
* **R29-9 (§6 "Without (S) …")** — delete: (S) is 30 Cor. 30.8(b); explicit idempotents would now only serve an explicit
  complex.
* **R29-10 (bookkeeping).** STATUS has no row 29, and row 26 still says "D_6 ω_6: FAILED … front 29 works on it" (coordinator).

## 6. Repair list for 25, 26, 27, 28, 30 (from Part 3; I edited none of these files)

* **P-26.1 (26 §7.1 (F3)).** Replace by **(F3′)**: "`c ∈ 𝒯` with `L` a quotient of `P′_c` — equivalently `p_0([P′_c]) =
  v_{w_0ω} ⊗ v′_{ω*}`, i.e. `[P′_c]` is the canonical basis element with Lusztig label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; when `s_c` is
  whole this is `g_c = e_{s_c}`, which fails at D_6 ω_6, E_6 ω_1, sl_8 ω_4." Correct "KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` *is*
  `Ae_{s_c}`" to "is `T^+e_{s_c}`, the image of `Ae_{s_c}`" and the citation "25 §2.7 step 3(e)" to "25 §2.6 step 3(e)".
* **P-26.2 (26 Thm 26.12).** State under (F3′); add one sentence that the proof is unchanged ((a), (b) do not use (F3), (c)
  uses only "`L` = head of `P′_c` in degree 0", (d) starts the Koszul recursion at `e_c`).
* **P-26.3 (26 Prop. 26.13(a) and its Remark; §12′; REVISION NOTES "Optional point").** Replace the proof's first line by
  the `e_{s_c}` argument of §3.2 (or cite 30 Cor. 30.8(b)); delete "`Ae_{s_c}` is indecomposable … true in every computed case"
  and record the three thresholds; (a) then holds for every minuscule pair without condition.
* **P-26.4 (26 §10.3 (3) and the code `26_terms.cover_state` / `26_thresh.py`).** Add that the aborted D_6 ω_6 terms run also
  used the wrong cover (17033); any future E_6 ω_1 / sl_8 ω_4 run must choose the cover by `p_0` (or by the label
  `(ν, 0, ∅)`), not as "the whole class isomorphic to the cover state".
* **P-27.1 (27 Thm 27.1(I) hypotheses, (b) step 2).** Hypothesis "26 (F3)" → "`L` is a quotient of `Ae_{s_c}` (KIHRT Lemma
  7.3)"; in step 2 replace "and `Ae_{s_c}` has simple head `L`" by "and `L` is the pull-back of `L_co` because both are the
  unique simple killed by `Γ_+ + Γ_−` (24 Prop. 24.1; 25 §2.6 step 3(e))". No other change.
* **P-30.1 (30 Cor. 30.10, hypotheses and (a)).** "26 (F3)" → "KIHRT Lemma 7.3 (`L` a quotient of `Ae_{s_c}`)"; in (a) replace
  "(27 §5.1′, the head of `Ae_{s_c}`)" by "(`e_{s_c}L` is one-dimensional; `L` is the head of the summand `P′_c` of `Ae_{s_c}`,
  which at D_6 ω_6, E_6 ω_1, sl_8 ω_4 has a second summand)". Optionally add the remark of §3.3: the cover's class is the
  canonical basis element labelled `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; it equals `m_{s_c}` iff `s_c` is whole.
* **25, 28:** no repair needed. (Optional, 25 §2.6 parenthetical: `e_{s_c}L` is one-dimensional also at the thresholds.)

## 7. What I verified independently, what I could not check; scripts and logs

**Independently verified (own code, exact):** the three threshold self-pairings and nine controls (`R29_selfpair.py`); the
own brute-force Gram code against the C kernel (`R29_kcheck.py`, 700 pairs); the Gram certificate on 2667 class pairs of a
sample of 42 of the 160 (`R29_gram_sample.py`); canonical-basis membership through cyclotomic projections for all 32 948
classes (2337 non-trivially, 54 of the 160) and validation on two families known to be `B_0` (`R29_qimage.py`); the cover
`= 32805` (`p_0`, §3.1); the cover's full Gram row against all 32 948 classes (`R29_coverrow.py`: `[q^{<0}] = 0`,
`[q^0] = δ`, 124 arrows, `Ext²(L,L) = 1`); the `h = 2` total (`R29_h2.py`); the quantum-side Ext polynomials of 1931
occurring types and the cover's full column; 29.A in sl_6 ω_3 in three alphabet orders with an independent check of the
good words (`R29_lead.py`); condition (M) (`R29_minword.py`). Distinctness of all classes: `R29_distinct.py`.

**Not checked:** the full `32 948²` (F1)/(F4) computation of `29_f4.py`; canonical-basis membership of 106 of the 160 by a
test independent of the Gram series (the projections cannot reach them); 29's terms for `h ≥ 3` beyond the 1931 types
covered by projections; 29.A in D_5 ω_5, sl_7 ω_3, D_6 ω_6 with my code (29's logs read only); the cited literature
beyond the statements named (Kleshchev's Prop. 2.31 read only in ar5iv summary form, not verbatim; Lusztig 27.1.7 for the
multi-strand projections not read); a proof of 29.A.

**Scripts** (`proofs/checks/`): `R29_lib.py` (root data, brute-force Gram series, quantum state vectors, CB test),
`R29_selfpair.py`, `R29_kcheck.py`, `R29_gram_sample.py`, `R29_qimage.py`, `R29_lead.py`, `R29_minword.py`,
`R29_coverrow.py`, `R29_h2.py`, `R29_distinct.py` (batch drivers `R29_logs/R29_batch{1,2,3}.sh`). **Logs** `proofs/checks/R29_logs/`:
`selfpair.log`, `kcheck_D6_w6.log`, `gram_sample_D6_w6.log`, `qimage_{A5_w3,A5_w3_multi,D5_w5_multi,D6_w6,D6_w6_multi,
D6_w6_big,D6_w6_15656}.log`, `lead_A5_w3_{natural,reversed,31524}.log`, `minword.log`, `coverrow_{A5_w3,D5_w5,D6_w6}.log`,
`h2_D6_w6.log`, `distinct_D6_w6.log`, `batch{1,2}.out`. **Data** `proofs/checks/R29_data/`.
