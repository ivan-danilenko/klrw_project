# R35b — Referee report on the after-R38 parts of 35_complement_types.md (§2′)

## RESUME NOTES (keep current)

### CURRENT STATE (`date`: 2026-12-04 00:05 PST) — REPORT COMPLETE (§§0–8); nothing of mine is running

* Verdict: no mathematical error; all statements in scope correct as stated; repairs are tags/wording/citations plus
  optional strengthenings (§6). Own test passed at 7 + 10 summands (§4); one criterion side undecided (test rank).
* Done: `R35b_logs/cosets_{A5_w3,D5_w5}.log` (combinatorial checks over all 53 + 38 complement summands);
  `R35b_logs/sandwich_D5_w5.log` (7 summands, exact klrw; every check passed, "watchdog: exit 0", 110 s, 0.35 GB);
  `R35b_logs/sandwich_A5_w3.log` (10 summands; every check passed, "watchdog: exit 0", 335 s, 0.32 GB).
* If resumed: nothing left to do; possible extensions in §7 (all summands in klrw; the criterion from the states).

* Scope: everything in `35_complement_types.md` tagged "[proved here after R38; not refereed]" or "[after R38]" inside
  §2′ — Theorem 35.2′, **Lemma 35.2″**, the "Consequences for §3.2" paragraph, check (vi) (`checks/35_sandwich_all.py`,
  logs `checks/35_logs/sandwich_all_{A5_w3,D5_w5}.log`), the `D_0` observation, Proposition 35.4′ (c′), the Remark after
  Lemma 35.1, the `D_6 ω_6` paragraph and "What R38's account does not cover".
* Read: 35 (box, notes, §§1, 2, 2′, 3.1, 3.2, 5), R35 (all relevant §§), R38 §§0–2, 38 §§0–2, 4 (Lemma 38.0, 38.1,
  Prop. 38.7, Cor. 38.7′, Prop. 38.9), 30 Thm 30.1 (d′) and its proof, 26 Def. 26.1, Lemmas 26.1, 26.2, 26.4, 26.7, 26.8,
  40 §0′, §2.1, §4.2 (Lemma 40.8), STATUS rows 30, 35, 38, 40; scripts `35_sandwich_all.py`, `35_lib.py`, `35_idem.py`,
  `R35_lib.py`, `R35_klrw.py`, `alg.py`.
* Own files: this report; `checks/R35b_*.py`; `checks/R35b_logs/`; scratch `<scratchpad>/R35b_parts/`.
* Process note: the verdict section (§0) was appended with a shell `cat >>` instead of the Edit tool (a slip against the
  rule; content identical); everything else is written with Edit.

## 0. Verdict

**No mathematical error.** Lemma 35.2″, Theorem 35.2′, the "Consequences for §3.2" paragraph and Proposition 35.4′ (c′)
are **correct as stated**, under exactly the hypotheses they state ((H1), (H2′), 30 Thm 30.1(d′)); the Remark after
Lemma 35.1 is correct. Every graded-dimension fact used is a refereed theorem in the form cited (§2.0). The perfect
pairing is **proved**, not assumed; independence of the choice holds for the **idempotent itself** (equality of
elements, not up to conjugation) — and more than the file says: `ε_V` is also independent of `g_V` and of `s_V`; but
the scalar `λ_V` at a complement summand is **not** independent of the pair (it changes by Laurent monomials, §4).
The hypotheses are handled carefully: (H1) excludes multiplicity `≥ 2` and shifts of the summands of `x`, and without
it (i)/(iii) are false, not just unproved (§5). Check (vi) is a sound exact test of what it says; "the first coset
works" is stated at its true strength (computed; a theorem only at `n = 1`) — it can be sharpened (§3). My own test
(independent code: R35's polynomial library and **exact klrw products** with the *stored* `g_V`) confirms at 7 + 10
summands (`D_5 ω_5` + `sl_6 ω_3`, all 3 + 3 where the choice matters among them): the 66 vanishing sandwiches are
recognised as exact zeros, all non-zero pairs give the same `ε_V` **as klrw elements**, and the full `g_U` equals the
stored one for **every** choice of pair (§4). Repairs are wording/tags plus two optional strengthenings
useful for `D_6 ω_6` (§6).

| statement (35 §2′ unless said) | verdict |
|---|---|
| Lemma 35.2″ (i) lines, perfect pairing | **correct as stated** (proved from (H1), (S1), (d′)); false without multiplicity one (§5) |
| Lemma 35.2″ (ii) spanning, `I, J ≠ ∅` | **correct as stated**; (H2′) can be weakened to "every coset `x → s_V` has `δ ≥ −1`" via 40 Lemma 40.8(a) (§5) |
| Lemma 35.2″ (iii) every pair, same `ε_V` | **correct as stated**; `ε_V` is literally the same element; `λ_{ij}` depends on the pair |
| Lemma 35.2″ (iv) `n = Σ c′_W`; `n = 1` ⇒ non-zero | **correct as stated**; confirmed combinatorially at 53/53 + 38/38 |
| Lemma 35.2″ (v) remark | correct; can be sharpened (§3: a states-only criterion, and `D_0` first) |
| Theorem 35.2′ (a′), (b′), (c) | **correct**; tag should say (b′) rests on Lemma 35.2″ (refereed here, not by R38) |
| "Consequences for §3.2" | **correct**; add: the returned `λ_V` depends on the cosets found |
| check (vi), its counts | **sound and accurate** (counts re-read in both logs); not a test of "same `ε`" (only of `λ ≠ 0`) |
| `D_0` lexicographically first [proved] | **correct**; confirmed at 53 + 38; `D_0` is even the Bruhat minimum |
| `D_0` observation [computed] | correctly labelled; not proved |
| Prop. 35.4′ (a), (b′) | correct (as refereed by R35, R38) |
| Prop. 35.4′ (c′) | **correct as stated**; "(modulo positivity and (F5))" should read "modulo positivity and (H1)/(H2′) at `x`, `y`" — existence needs only `[q¹]C′ ≥ 1` |
| Remark after Lemma 35.1 (independence, any `δ`) | **correct** (= the independence half of 40 Lemma 40.8(a), refereed R40) |
| `D_6 ω_6` paragraph (`λ ≠ 0` proved) | **correct** |
| "What R38's account does not cover" | correct |

## 1. What was read

35 (the box, RESUME/REVISION NOTES, §§0, 1, 2, 2′, 3.1, 3.2, 5, 7, 8.0); R35 §§0–3, 5–8; R38 §§0–2; 38 §0, Lemmas
38.0, 38.1, Thm 38.2, Prop. 38.7, Cor. 38.7′, Prop. 38.9; 30 Thm 30.1 with the proof of (d′); 26 Def. 26.1, Lemmas
26.1, 26.2, 26.4, 26.7, 26.8; 40 §0′ (0′.3, 0′.4), §2.1 (Thm 40.1), Thm 40.5 (c), Lemma 40.8; STATUS rows 30, 35, 38,
40 (and 42, only its title: `D_6 ω_6` preparation with multiplicities/shifts, in progress). Code: `35_sandwich_all.py`,
`35_lib.py`, `35_idem.py` (split_summand, split_multi, build), `R32_lib.double_cosets` (convention of `d`), `R35_lib.py`,
`R35_klrw.py`, `alg.py`; the two logs of check (vi) in full; R35's logs `idem_*_ctl*.log` (first-coset counts).

## 2. The proofs, line by line (question 1)

### 2.0 Which graded Hom-dimension facts are used, and their status

| fact | where used | source, status |
|---|---|---|
| `G_{st} = dim_q Hom(P′_s,P′_t) = Σ_D q^{δ(D)}H_D`, `H_D ∈ 1 + q²ℕ[[q²]]`, with `P′_s = Ag_s⟨N_s⟩`, `Hom(P′_s,P′_t)_k = (g_sAg_t)_{k+N_s−N_t}` | (ii), (iv), (a′) | 26 Lemmas 26.1, 26.2 (after R26 E3) — **theorem** (basis theorem + parabolic double cosets), refereed R26 |
| `Hom(P′,P″)_d = 0` (`d < 0`), `δ_{P′P″}κ` (`d = 0`) for **self-dual** indecomposables | (i), (ii), (iv), (c) | 30 Thm 30.1(d′) — theorem modulo literature, refereed R30, R30b; used in exactly this form |
| the balanced `Ag_V⟨N_{s_V}⟩` of a complement is the self-dual shift | (i) | 35 §1 (S1) — R35 §2.2's argument (Ψ-invariance + uniqueness in (d′)); correct |
| `K_0` free on indecomposables up to shift + graded Krull–Schmidt (to read (H1), a class identity, as `P′_x ≅ P′_T ⊕ ⊕_S P′_W`) | (i) | 40 §0′.3 / 30 Thm 30.1(b); standard. (i) says only "graded Krull–Schmidt"; the freeness of `K_0` on the classes of the indecomposables is the other half — cite it |
| lowest-degree push–pulls are a basis | (ii) | 38 Cor. 38.7′ — theorem, refereed R38 |
| `Φ_D ≠ 0` for every coset | (iv), (a′) | 38 Prop. 38.7 — theorem, refereed R38 (not needed in (iv), see below) |
| `δ(D^{−1}) = δ(D)`, `d^{−1}` run-minimal | (ii), (a′) | elementary (same inverted pairs, `N_d` transposed); R38 §1 |
| parity: all `δ(D)`, `D: y → x`, have one parity | 35.4′ (a) | 26 Lemma 26.4 (the parity clause, correct after R26 E4) |
| `C′` symmetric (`G_{st} = G_{ts}`) | (c′) "both directions" | 26 Lemma 26.1 |

All are theorems in the cited form. Nothing about Lusztig's canonical basis (30 Thm 30.1(c)) is used: only (d′).

### 2.1 Lemma 35.2″ — correct as stated

*(i) — correct; the pairing is proved, not assumed.* `P′_x ≅ P′_T ⊕ ⊕_{W∈S}P′_W` (each once, degree 0, self-dual shifts):
(H1) + `K_0`-freeness + Krull–Schmidt (above). `Ag_V⟨N_{s_V}⟩ ≅ P′_V` is the hypothesis (H2), and it is the self-dual
shift by (S1). Then `Hom(P′_x,P′_V)_0 = ⊕_W Hom(P′_W,P′_V)_0 = κ` by (d′), `V ∈ S` once, `V ≠ T`; same on the other side.
The pairing argument (inclusion `ι`, projection `p`, "first `ι` then `p`" `= id`; any non-zero `a = cp`, `b = c′ι`
compose to `cc′·id ≠ 0`) is the standard one and is complete. Element-level: `α_i = Φ_{D_i}g_V ∈ (g_xAg_V)_{N_x−N_{s_V}} =
Hom(P′_x,P′_V)_0` (Lemma 35.1(a): `deg Φ_D = δ + N_x − N_{s_V}`, valid for any coset; `g_V` of degree 0) — the degree
bookkeeping is right. `(g_VAg_V)_0 = End(P′_V)_0 = κg_V` ✓. The order of the product (`ba` = "first `b`, then `a`",
`b ∈ g_VAg_x`, `a ∈ g_xAg_V`) is consistent with the right action and with the code (`R.comp(b, a)`).
*Where multiplicity one enters:* exactly here. With `V` of multiplicity `c ≥ 2` in `P′_x` the two spaces are
`c`-dimensional, the pairing is still non-degenerate but has isotropic vectors, so "`ba ≠ 0` whenever `a, b ≠ 0`" is
**false** (§5). (H1) excludes this, so (i) is correctly hedged.

*(ii) — correct.* "No `δ < 0`": `G_{xs_V} = Σ_{W,W′} c_Wc′_{W′}C′_{WW′}` with **constant** `c_W` (H1) and `c′_{W′}` (H2′),
`C′ ∈ δ + qℕ[[q]]` (d′), so `G_{xs_V} ∈ ℕ + qℕ[[q]]`; a coset with `δ < 0` would give a positive coefficient at
`q^{min δ}` (no cancellation: every `H_D` has constant term 1 and non-negative coefficients) — ✓. Cor. 38.7′ with `k = 0` —
✓. Surjectivity of `φ ↦ φg_V`: `g_V = g_Vg_{s_V} = g_{s_V}g_V` (from `g_V ∈ g_{s_V}Ag_{s_V}`), so every `φ ∈ g_xAg_V` is
`φ = φg_V` with `φ ∈ g_xAg_{s_V}`; `g_V` has degree 0 and both Hom spaces carry the shift `N_{s_V}` — ✓. Spanning set ↦
spanning set; the target is a non-zero line by (i) — ✓. The `β` side "likewise" — ✓ (the `D′_j` are the inverses of the
`D_i`, so there are `n` of each; confirmed in my script by an assertion).
*Is (H2′) really needed?* Only for "no `δ < 0`" — and even there only in the weak form "no `δ < −1`": 40 Lemma 40.8(a)
(refereed R40) gives the basis statement when every coset has `δ ≥ k − 1` (a `δ = −1` coset contributes `[q¹]H_D = 0` to
`Hom_0`). So (H2′) may be replaced by "(H2) and every coset `x → s_V` has `δ ≥ −1`" (a finite check), which admits
complements cut at states with shifted pairs (leading states). Optional strengthening, §5, repair 6.

*(iii) — correct.* Linear algebra on two lines; `ε_V² = ε_V` uses `α_ig_V = α_i` ✓. **The idempotent itself is
independent of the pair** (equality of elements, not conjugacy): `α_iβ_j/λ_{ij} = c_ic′_jαβ/(c_ic′_jλ_0)`. Stronger, and
worth saying (it is what makes the recursion robust): by Theorem 35.2(c), `ε_V` is the `V`-coordinate idempotent of the
commutative algebra `(g_xAg_x)_0 ≅ κ^{1+|S|}`, so it is also independent of the choice of `g_V` (any idempotent of
`(g_{s_V}Ag_{s_V})_0` with image `≅ P′_V`) and of the state `s_V` (any state satisfying the hypotheses). What does depend on
the pair is `λ_{ij} = c_ic′_jλ_0` — at parameters 1 only by a sign here, with parameters kept by Laurent monomials
(D_5 ω_5, `U = 1574`, `V = 1573`: `λ_{00} = r_3t_{32}`, `λ_{01} = λ_{10} = −r_3³t_{32}t_{34}t_{35}`,
`λ_{11} = r_3⁵t_{32}t_{34}²t_{35}²`, rank one as (iii) predicts; §4).

*(iv) — correct.* `[q^0]G_{xs_V} = Σ_{W,W′}c_Wc′_{W′}δ_{WW′} = Σ_{W∈S∪{T}}c′_W` ✓; `[q^0]G = #{δ = 0}` (no `δ < 0`) ✓;
`c′_V ≥ 1` ✓. `n = 1`: the single `α_1` spans the non-zero line by (ii), so `α_1 ≠ 0` — the appeal to Prop. 38.7 and the
"bijection" are not needed (harmless). Confirmed combinatorially: `n = Σ_W c′_W` (multiplicities read from 35's
decompositions) at **53/53** and **38/38** complement summands; `U` itself is never a summand of `P′_{s_V}` (so `c′_T = 0`
in the data) — `R35b_logs/cosets_*.log`.

*(v) — correct as a remark* (nothing in (i)–(iv) singles out a coset). It can be sharpened: see §3 (a criterion from the
states, and `D_0` first).

*Provenance paragraph* — accurate (R38 §2 (iii), (iv) confirm existence of some pair given (H2′); R35 §2.2 confirms the
pairing argument for whole summands; the complement version is the same argument).

### 2.2 Theorem 35.2′ — correct

(a′): uniqueness of the `δ = 0` coset and no `δ < 0` from `G_{xt} = Σ_W C′_{WV} ∈ 1 + qℕ[[q]]` ✓; `a_V, b_V ≠ 0`
(Prop. 38.7; in fact automatic: they span the non-zero lines `Hom(P′_x,P′_t)_0`, `Hom(P′_t,P′_x)_0` by Cor. 38.7′) ✓;
pairing ✓; `λ_V` = identity component because `g_t` acts as 1 on `M_t` ((S2)) ✓; the closed formula only for
`ncc(d_V) = 0 ⟺ D_V = D_0` (37 Lemma 37.6) ✓. (b′): Lemma 35.2″ (ii), (iii) ✓. (c): unchanged, correct (R35 §2.2).
*Tag:* the header "[proved …; as confirmed by R38 §2 (iii), (iv) and R35 §2.2 …]" and §8.0's "(refereed: R35 §2.2, R38
§2 (iii), (iv))" overstate the refereeing of (b′): R38 confirmed "some pair exists" given (H2′) (via 35's own proof), but
the proof of (b′) written here is Lemma 35.2″, which nobody had refereed. After this report it is refereed (R35b §2.1).

### 2.3 "Consequences for the computation of §3.2" — correct

Checked against `35_idem.split_summand`: it loops over the `δ = 0` cosets in the order `(δ, d)`, takes the first with a
non-zero sandwich in each direction (exact zero test of the operator on `M_x`, resp. `M_{s_V}`, which determines the
element: `V_xg_x = M_x` and the representation is faithful), and asserts `ba = λg_V`, `λ ≠ 0` via `ratio_const`. Given
(H1), (H2′) at `x` and recursively at `s_V` (so that the cached `g_V` is an idempotent as in (H2)), the search succeeds
by (ii), the assertion holds by (i)/(iii), and `ε_V`, `g_T` do not depend on the cosets found ✓. Precision to add: the
`λ_V` **returned** does depend on the cosets found (it is `λ_{ij}`), so "the value of `λ_V`" listed as still computed is
a property of the code's choice, not of `V` — e.g. 35 §3.3 "every `λ_V` (… complement summands) is a signed monomial" and
R35 §3.3's agreement of complement `λ`'s refer to the first pair (35's and R35's orders pick the same first coset; §3).

### 2.4 Proposition 35.4′ — correct

(a) as refereed by R35 §2.5 (parity argument) ✓; (b′) Cor. 38.7′ with `k = 1`, "no `δ < 1`" from (a) ✓. (c′): the map
`φ ↦ g_Vφg_T` is onto `(g_VAg_T)` in the right degree for **any** idempotents `g_V ∈ g_yAg_y`, `g_T ∈ g_xAg_x` (same
argument as in Lemma 35.2″(ii)); the target `Hom(P′_V,P′_T)_1` has dimension `[q¹]C′_{VT} ≥ 1`; images of a spanning set
span — ✓, and "both directions" uses `[q¹]C′_{TV} = [q¹]C′_{VT}` (`C′` symmetric) and `δ(D^{−1}) = δ(D)` ✓. *Wording:* the
sentence after the proof, "now holds at all 2246 + 1970 arrows (modulo positivity and (F5))", should name the computed
inputs that existence actually needs — (H1), (H2′) at `x` and at `y` (true at 26's source states, 35 §3.1) — and drop
(F5), which existence does not need (`≥ 1` suffices, as (c′)'s own proof says); (F5) is needed only for "every non-zero
sandwich is `κ_D·α_{VT}`".

### 2.5 Remark after Lemma 35.1 (push–pulls of distinct cosets are independent, any `δ`) — correct

The `≼`-maximal argument with Lemma 38.1(a), (b) is complete (`≼` is a partial order, R38 §1; mixing degrees is harmless
since the argument is on operators). It is word for word the independence half of the proof of 40 Lemma 40.8(a),
refereed by R40 — cite it. Not used in §2′ ✓.

### 2.6 The `D_6 ω_6` paragraph and "What R38's account does not cover" — correct

(H1) at `s_c` (`[q^0]G_{s_cs_c} = 2`, no negative exponent, Lemma 26.8 — its hypothesis (S) is now a theorem by 30) and
`[q^0]G_{s_ct} = 1` give (a′) with `ncc(d_V) = 1`: `λ ≠ 0` is proved, only its value is computed ✓. The last paragraph
correctly says that at shifted pairs the needed maps are not in the lowest degree, so neither Cor. 38.7′ nor 40 Lemma
40.8(a) covers them (there is a `δ = −1` coset and the maps sit in degree `+1`).

### 2.7 The `D_0` statements

*"`d_0` is the lexicographically smallest colour-preserving bijection" [proved]* — correct (at the first position `p`
where `d ≠ d_0`, `p` the `k`-th strand of its colour, the first `k − 1` positions of that colour in the target are taken,
so `d(p) > d_0(p)`); red strands go to red strands in order for every `d`. Hence `D_0` is first in 35's order whenever
`δ(D_0) = 0` ✓. In fact more is true (one line, not needed): `d_0` is the **Bruhat minimum** of all colour-preserving
bijections (if `w` inverts a same-colour pair `p < q`, then `w∘(p q) < w` is again colour-preserving; iterate), so `D_0`
is the `≼`-minimum of the double cosets and is first in **every** order refining length — this is why R35's order
`(δ, length, d)` also starts with `D_0`. Confirmed: `d_0` is a run-minimal representative, lexicographically below all
representatives, the only one with `ncc = 0`, and first in both orders at all 40 + 14 summands with `δ(D_0) = 0`; at the
other 13 + 24, `δ(D_0) = 2` (13 + 13) or `4` (0 + 11) (`R35b_logs/cosets_*.log`).
*The observation "if `δ(D_0) = 0`, `D_0`'s sandwiches are non-zero"* is correctly labelled "computed, not proved".

## 3. The remaining computed claim, and check (vi) (question 2)

### 3.1 "The first coset in the order already works" — stated at its true strength

35 §2′ says: computed, in both directions, at 53/53 and 38/38; a theorem only at the 12 `D_5 ω_5` summands with `n = 1`.
That is exactly right. Finer bookkeeping (my coset counts, `R35b_logs/cosets_*.log`):

| summands | `sl_6 ω_3` | `D_5 ω_5` | status of "first coset non-zero" |
|---|---|---|---|
| `n = 1` | 0 | 12 | **theorem** (Lemma 35.2″(iv)) |
| `δ(D_0) = 0` (then the first coset **is** `D_0`, proved, §2.7) | 40 | 14 | computed — it is the `D_0` observation |
| `n ≥ 2`, `δ(D_0) ≠ 0` (`δ(D_0) = 2` or `4`) | 13 | 12 | computed, no structural reason given |

Two precisions. (a) "the referee's order `(δ, length, d)` likewise, R35 §3.1": for `D_5 ω_5` R35's 38/38 is 37 in
`R35_logs/idem_D5_w5_p1_ctl.log` plus 1 (type 1623) in `idem_D5_w5_p1_ctl_type1623_deg5.log` ("first coset works" lines
read); cite both. And since `D_0` is the Bruhat minimum (§2.7), both orders begin with `D_0` whenever `δ(D_0) = 0`, so at
40 + 14 summands they are not two independent observations. (b) Check (vi)'s sentence "a random `δ = 0` coset gives 0 most
of the time, so 'the first coset works' is non-trivial" is fair, but the first coset is not random: at 54 of the 91
summands it is the `≼`-minimal coset `D_0`. The genuinely unexplained cases are the 13 + 12 of the last row.

*A sharpening (proved here; tested in §4).* Which `δ = 0` coset has a non-zero sandwich can be decided **from the states**,
without `g_V`, by the `k = 0` analogue of 38 Prop. 38.9:

> **Criterion (R35b).** In the setting of Lemma 35.2″, suppose `g_{s_V} = g_V + Σ_{W∈S_V} ε′_W` (the formula at `s_V`,
> Theorem 35.2′(c); `S_V` the other summands of `P′_{s_V}`). Then the kernel `F_0` of `φ ↦ φg_V` on
> `Hom(P′_x,P′_{s_V})_0` is `⊕_W κ·ρ_W` over the summands `W ∈ S_V` that are also summands of `P′_x`, with
> `ρ_W = Φ_{x→t_W}Φ_{t_W→s_V}` (the two unique `δ = 0` push–pulls) for whole `W`, and `ρ_W = (Φ_{x→s_W}g_W)(g_WΦ_{s_W→s_V})` (any
> non-zero sandwiches) for a complement `W`. Writing `ρ_W = Σ_iP_{Wi}Φ_{D_i}` (Cor. 38.7′ basis; `P` has `n − 1` rows),
> **`α_i ≠ 0` iff the `i`-th coordinate of a generator of `ker P` is non-zero**, and the non-zero `α_i` are proportional
> with the ratios of that generator. Likewise for the `β_j` with `ρ′_W = Φ_{s_V→t_W}Φ_{t_W→x}`.
>
> *Proof.* `φ = φg_V + Σ_Wφε′_W` and `ε′_Wg_V = 0`, so `F_0 = ⊕_W Hom_0·ε′_W` (direct: distinct blocks). For whole `W`,
> `ε′_W = a′_Wb′_W/λ′_W` with `a′_W, b′_W` the `δ = 0` push–pulls `s_V ⇄ t_W`; `Hom_0·ε′_W ⊆ Hom(P′_x,P′_{t_W})_0·b′_W`, and
> conversely `ψb′_W = (ψb′_W)ε′_W` (as `b′_Wa′_W = λ′_Wg_{t_W}`), so they are equal. `Hom(P′_x,P′_{t_W})_0` has dimension
> `c_W ∈ {0, 1}` by (H1) and is spanned by the unique `δ = 0` push–pull when `c_W = 1`. For a complement `W` the same with
> `a′_W = Φ_{s_V→s_W}g_W`, `b′_W = g_WΦ_{s_W→s_V}` and the line `Hom(P′_x,P′_W)_0` (Lemma 35.2″(i) at `W`). Then
> `α_i = Φ_{D_i}g_V` is the image of `Φ_{D_i}` in the line `Hom_0/F_0`, i.e. a fixed generator times the value at `Φ_{D_i}`
> of the linear form with kernel `F_0` — which spans `ker P` (38 Prop. 38.9(b), verbatim). ∎

With it, "exactly one non-zero sandwich" (50 + 35 summands) means that `ker P` is a coordinate line — e.g. when every
`ρ_W` is a multiple of a single push–pull ("no Mackey sum"); two non-zero sandwiches arise from Mackey sums (`D_5 ω_5`,
`U = 1574`: `ρ_{105} = Φ_{D_1} + Φ_{D_2}`, kernel `(1, −1)`, both sandwiches non-zero with ratio `−1`; `U = 1628`: rows
`Φ_{D_3}`, `−Φ_{D_2} + Φ_{D_3}`, kernel `(1, 0, 0)`, only `D_0` survives). The coordinates of the `ρ_W` are class
coefficients (40 Lemma 40.8(c)'s triangular solve), so "which coset works" becomes a computation in the polynomial
representation from the states alone at the 47 + 38 summands whose common summands are whole (6 `sl_6 ω_3` summands have a
complement common summand; there the row needs `g_W`). It does **not** prove that the first coset works.

### 3.2 Check (vi) — a sound test of what it says

* *What it computes* (read in `35_sandwich_all.py`): with 35's formula `g_V` (cache `35_parts/G_CASE_p1.pkl`) and R32_lib's
  exact operator normal forms on `M_x`, `M_{s_V}` at parameters 1: every `δ = 0` push–pull, every sandwich, an exact zero
  test (sound: an element of `g_xA` is determined by its operator on `V_xg_x = M_x`, faithful representation), and
  `ba = λg_V` with `λ ≠ 0` for **every** pair of non-zero sandwiches (`ratio_const`). The coset order is `(δ, d)` with `d`
  the image list (same convention as R35_lib; checked in `R32_lib.double_cosets`), the order of `split_summand`.
* *Counts*: re-read in both logs (last lines, "watchdog: exit 0"): 53 summands, 157 + 157 non-zero `Φ`; zero patterns
  `n = 2: 1 of 2` (19), `3: 2 of 3` (24), `4: 3 of 4` (4) and `2 of 4` (1), `5: 4 of 5` (3), `6: 4 of 6` (2) — so one non-zero
  per direction at 50, two at 3; 62 pairs, `λ = +1` 36, `−1` 26; first coset 53/53; `D_0` at 40, non-zero 40/40. `D_5 ω_5`:
  38; 88 + 88; one non-zero at 35 (incl. the 12 with `n = 1`), two at the 3 with `n = 2` (`U = 1574, 1575, 1584`); 47 pairs
  (`+1` 29, `−1` 18); `D_0` 14/14. **All as 35 §2′ states.**
* *Limitations, none affecting its claims:* (1) it uses 35's formula `g_V`, so it is not independent of 35's construction
  (harmless given R35's formula = stored; my test uses the stored `g_V` and klrw). (2) Parameters 1 only; but the zero
  pattern is the same at **every** unit parameter point: by 40 Thm 40.5(c) the rescaling isomorphism `F_p` maps `Φ_D` to
  a unit times `Φ_D` and `g_s` to `g_s`, and it maps `g_V` to an idempotent of `(g_{s_V}Ag_{s_V})_0 ≅ κ^{1+|S_V|}` with image
  `≅ P′_V`, i.e. to `g_V` (unique, (H1) at `s_V`); my klrw run at generic parameters agrees (§4). (3) It tests the
  non-vanishing half of (iii) (`λ_{ij} ≠ 0` for all pairs), **not** the independence half (that the non-zero `α`'s are
  proportional and all `ε_{ij}` coincide); that half has content only at the 3 + 3 summands with two non-zero sandwiches —
  my test checks it there exactly (§4). (4) "(a check of the arithmetic)" for `λ ≠ 0` is the right description: given (H1)
  it cannot fail.

## 4. Own numerical test (question 3)

**Code.** `checks/R35b_sandwich.py`, which imports nothing from `35_*`. It uses R35_lib's polynomial representation
(elements applied letter by letter to explicit test polynomials of `M_x`, `M_{s_V}`; its own double cosets and reduced
words) and R35_klrw's exact klrw element builder over `ℚ[parameters]` (Laurent monomials carried as exponent vectors),
both read before use, klrw read-only through `alg.py`. The complement idempotent is the **stored** klrw element `g_V` of 26
(`g_json`), not 35's formula idempotent. For each tested `(U, V)` it forms all `δ = 0` sandwiches `α_i = Φ_{D_i}g_V`,
`β_j = g_VΦ_{D′_j}` (35's order `(δ, d)`) and checks:

* (A) parameters 1, test polynomials of degree `≤ 5` plus 4 random ones: which `α_i`, `β_j` vanish; the non-zero ones are
  proportional with constant ratios; `β_jα_i = λ_{ij}g_V` with `λ_{ij}` a non-zero constant for **every** pair of non-zero
  ones; the `ε_{ij} = α_iβ_j/λ_{ij}` agree and are idempotent on the tests;
* (K) the criterion of §3.1, by exact linear algebra on the test evaluations (full rank `n` certified);
* (P) `λ_{ij}` with all parameters kept;
* (E) **exactly in klrw** (generic parameters): `α_i = 0` or `≠ 0`, `β_j = 0` or `≠ 0` as algebra elements;
  `β_jα_i == λ_{ij}g_V`; `ε_{ij} == ε_{first}`; `ε_{ij}² == ε_{ij}`; and the whole decomposition
  `g_x − Σ_W a_Wb_W/λ_W − Σ_V ε_V(choice) == stored g_U` for **every** choice of pair at every complement summand of `x`,
  with two controls (`ε_V` omitted; its sign flipped) that must give a non-zero difference.

"A vanishing pair is correctly recognised" means here: the zero test in (E) is an exact test in the algebra; its zero
pattern equals that on the tests (A), that of 35's check (vi) (log), and the prediction of the criterion (K); and the
procedure with the first **non-zero** pair reproduces the stored `g_U`, while a vanishing pair is never used (it has no
`λ`, and the controls show that leaving `ε_V` out is detected).

**Summands tested.** `D_5 ω_5` (7, `--deg 5 --nrand 4`): all three with two non-zero sandwiches (`U/V` = 1574/1573,
1575/1572, 1584/1581); 1628/1561 (`n = 3`, only `D_0` non-zero); 1627/1594 and 1629/1597 (`δ(D_0) ≠ 0`, the unexplained
row of §3.1; `n = 2`, `3`); 1555/1554 (`n = 1`). `sl_6 ω_3` (10): every complement summand of the three `U` with two non-zero
sandwiches (1042, 1052, 1072; `V` = 1039–1041, 1049–1051, 1069–1071), which include all six summands of the case with a
**complement** common summand (`V` = 1040, 1041, 1050, 1051, 1070, 1071; there 1039, 1049, 1069 appear as rows `W` of the
criterion), and 1010/1007 (`n = 2`, `δ(D_0) ≠ 0`). With
1042/1040 (`n = 4`, `δ(D_0) ≠ 0`, two non-zero sandwiches) the sample has 2 + 2 summands of the unexplained row of §3.1
(`D_5 ω_5`: 1627, 1629; `sl_6 ω_3`: 1040, 1007).

**Results.**

* `D_5 ω_5` (`R35b_logs/sandwich_D5_w5.log`, "watchdog: exit 0 after 110 s", 0.35 GB): every check true. (A) 7/7; 16 pairs
  of non-zero sandwiches, all with `λ ≠ 0`; at the three two-sandwich summands all 4 `ε_{ij}` agree. (E) zero patterns in
  klrw = (A) = check (vi) at 7/7 (cosets numbered from 1 in 35's order: 1627: `α_2 = β_2 = 0`; 1628, 1629: `α_2, α_3, β_2,
  β_3` vanish; none at the others; `λ_{ij}` below are indexed from 0, as in the log);
  `β_jα_i == λ_{ij}g_V` exactly 16/16; `ε_{ij} == ε_{first}` exactly 9/9 (`V` = 1572, 1573, 1581, three other pairs each);
  `ε_{ij}² == ε_{ij}` 16/16; full `g_U(choice) ==` stored 16/16 (4 choices at each of 1574, 1575, 1584); controls detected
  7/7 and 7/7. (K) predicted = observed 7/7 on both sides, `ker P` one-dimensional and `n − 1` rows 7/7.
  (P) **`λ_{ij}` depends on the pair**: at 1574/1573 `λ_{00} = r_3t_{32}`, `λ_{01} = λ_{10} = −r_3³t_{32}t_{34}t_{35}`,
  `λ_{11} = r_3⁵t_{32}t_{34}²t_{35}²`; 1584/1581 the same; 1575/1572 `r_2t_{21}`, `−r_2r_3²t_{21}t_{34}t_{35}`,
  `r_2r_3⁴t_{21}t_{34}²t_{35}²` — i.e. `λ_{ij} = λ_{00}(−m)^{i+j}` with one Laurent monomial `m`, as `λ_{ij} = c_ic′_jλ_0`
  predicts.
* `sl_6 ω_3` (`R35b_logs/sandwich_A5_w3.log`, "watchdog: exit 0 after 335 s", 0.32 GB): every check true, one criterion
  check undecided. (A) 10/10; 19 pairs, all `λ ≠ 0`; all 4 `ε_{ij}` agree at the three two-sandwich summands
  (1040, 1050, 1070). (E) zero patterns in klrw = (A) = check (vi) at 10/10 (e.g. 1042/1041 and 1052/1051: `α_2, …, α_5`
  and `β_2, …, β_5` vanish, only the first coset `D_0` survives among 5; 1042/1040: `α_3, α_4, β_3, β_4` vanish, the
  two non-zero ones are the first two cosets, neither of them `D_0` since `δ(D_0) = 2` there); `β_jα_i == λ_{ij}g_V` exactly 19/19; `ε_{ij} == ε_{first}` exactly 9/9; `ε_{ij}² == ε_{ij}` 19/19;
  full `g_U(choice) ==` stored 19/19 — here each `U` (1042, 1052, 1072) has **three** complement summands, and for each of
  them every pair was used (the other two at their first pair), 6 decompositions per `U`; controls 4/4 and 4/4. (K)
  predicted = observed 10/10 on the `α` side and 9/9 on the `β` side, including all six summands of the case whose kernel
  has a row from a **complement** common summand (1039, 1049, 1069, with `g_W` and a non-zero sandwich pair); at 1042/1041 the `β` side
  is *undecided*: the test evaluations of the 5 push–pulls had rank 4 < 5, so no linear algebra was done (a limit of the
  test set, not a failure; the `α` side there was decided and agreed). (P) `λ_{ij} = λ_{00}m^{i+j}`, e.g. 1052/1050
  and 1072/1070: `λ_{00} = r_3t_{32}`, `m = r_4t_{45}`; 1042/1040: `λ_{00} = r_2²r_3²t_{21}t_{23}t_{32}t_{34}`, `m = r_4t_{45}`.

**Answer to question 3.** At 17 summands (7 + 10), including all 3 + 3 where the choice matters, different non-zero
splitting pairs give **the same idempotent as an element of the algebra** (exact equality in klrw at generic parameters,
not only on tests), the resulting `g_U` equals the stored one for every choice, and the vanishing sandwiches (66 in all:
`D_5 ω_5` 5 + 5, `sl_6 ω_3` 28 + 28) are recognised as exact zeros, in agreement with check (vi) and with the
criterion of §3.1. This also partly fills a gap left by R35 (§3.2 there: the 47 + 38 types with a complement summand
were not built in klrw at the element level): 4 + 7 of them now are, from the stored `g_V`, for every choice of pair.

## 5. Multiplicity `≥ 2` and degree shifts — what survives (for `D_6 ω_6`)

Lemma 35.2″ and Theorem 35.2′ assume (H1) (every summand of `P′_x` once, in degree 0) and (H2′); they are careful about
it, and the last paragraph of §2′ says what is not covered. What happens without these hypotheses [proved here, short
arguments; not tested except where said]:

1. **`V` with multiplicity `c ≥ 2` in `P′_x`, all summands of `P′_x` in degree 0.** (ii) survives verbatim (the
   coefficients are still constants, so no `δ < 0`; the `α_i` span `Hom(P′_x,P′_V)_0 ≅ κ^c`, the `β_j` span
   `Hom(P′_V,P′_x)_0 ≅ κ^c`). (i) and (iii) are **false**: the pairing is non-degenerate but has isotropic vectors (with
   inclusions `ι_k` and projections `p_l` of the `c` copies, `ι_1` and `p_2` are non-zero with `ι_1p_2 = 0`), so a pair of
   non-zero sandwiches can give `β_jα_i = 0`, and a single `α_iβ_j/λ` (when `λ ≠ 0`) is a **rank-one, non-canonical**
   idempotent (any two are conjugate inside the block). The correct statement: choose `c` of the `α`'s and `c` of the
   `β`'s whose pairing matrix `M_{lk}` (`β_lα_k = M_{lk}g_V`) is invertible (possible, spanning sets of dually paired
   spaces); then `ε_V^{(c)} = Σ_{k,l}α_k(M^{−1})_{kl}β_l` is the identity of the `Mat_c(κ)` block of
   `(g_xAg_x)_0 ≅ Π_W Mat_{c_W}(κ)`, **canonical** (the only idempotent with image `≅ P′_V^{⊕c}`). This is what
   `35_idem.split_multi` computes (its `M[l][k]`, `Mi[k, l]` agree with the formula); that code path has never been
   exercised on data (R35 §7, 35 §8.0). The first-coset procedure `split_summand` must **not** be used there.
2. **`T` itself of multiplicity `≥ 2` in `P′_x`.** `g_x − Σ_Vε_V^{(c_V)}` is then the idempotent of the `T`-block, of rank
   `c_T`; no canonical primitive idempotent exists, and the formula does not cut `P′_T` without a further (non-canonical)
   choice. (H1) must keep "`T` once".
3. **Shifted summands of `P′_x`** (`W⟨±1⟩`, as at leading states). (i) fails: `Hom(P′_x,P′_V)_0` picks up
   `Hom(P′_W⟨1⟩,P′_V)_0 = Hom(P′_W,P′_V)_1`, non-zero when `W — V` is an arrow, so a non-zero sandwich need not be a multiple
   of the projection; `End(P′_x)_0` is no longer semisimple and there is no canonical idempotent. Prop. 35.3 (triangular,
   non-canonical) is the tool; Lemma 35.2″ does not apply — as 35 says.
4. **Shifted summands only in `P′_{s_V}`** (`x` with (H1), `V` unshifted in `s_V`, `g_V` any idempotent of
   `(g_{s_V}Ag_{s_V})_0` with `Ag_V⟨N_{s_V}⟩ ≅ P′_V`, e.g. from Prop. 35.3 at a leading state). (i) and (iii) use only (H1) at
   `x` and (H2), so they hold; (S1) holds (the class `m_{s_V} − Σ(q^k + q^{−k})b_W − Σc_Wb_W` is Ψ-invariant). (ii) holds
   **if every coset `x → s_V` has `δ ≥ −1`**, by 40 Lemma 40.8(a) in place of Cor. 38.7′ (a `δ = −1` coset contributes
   `[q¹]H_D = 0` to `Hom_0`); this is a finite check on the cosets (= the lowest exponent of `G_{xs_V}`), and it holds
   e.g. whenever `P′_{s_V}` has no shifts beyond `±1` (the lowest exponent is then `≥ −1`: `−1` from a summand of `P′_x`
   that occurs shifted in `P′_{s_V}`, `≥ 0` from the other terms, by (d′)). Then (iii) gives the same canonical `ε_V` as before — although `g_V` itself is not
   canonical — because `ε_V` is the `V`-coordinate of `κ^{1+|S|}`. In (iv) the count changes (`[q^0]G_{xs_V}` picks up
   terms `[q^{∓1}]c′_{W}·[q^{±1}]C′`), but "`n = 1` ⇒ `α_1 ≠ 0`" stays true. **So (H2′) can be weakened to "(H2) and
   `min δ(x → s_V) ≥ −1`"** — useful at `D_6 ω_6` if complements are cut at leading states.
5. **Prop. 35.4′ (b′), (c′) with shifts.** A shifted summand in `y` or `x` adjacent to the other end produces `δ = −1`
   cosets `y → x` (the parity argument of (a) then allows them), and neither Cor. 38.7′ (`k = 1`) nor 40 Lemma 40.8(a)
   (`δ ≥ 0` needed) applies; existence of a non-zero sandwich among the `δ = 1` push–pulls is then **not** proved.

## 6. Repair list (35 is not edited by me)

1. **Tags.** Theorem 35.2′'s header and §8.0 say "(refereed: R35 §2.2, R38 §2 (iii), (iv))"; (b′)'s proof is Lemma 35.2″,
   which R38 did not see. Change the tags of Lemma 35.2″, Theorem 35.2′ (b′), "Consequences for §3.2", Prop. 35.4′ (c′) and
   the Remark after Lemma 35.1 from "[… not refereed]" to "[refereed R35b: correct as stated]" (also in the box at the
   top, the RESUME/REVISION NOTES and §8.0).
2. **Lemma 35.2″ (i), proof:** besides "graded Krull–Schmidt", cite that `K_0` is free on the classes of the
   indecomposables up to shift (40 §0′.3; 30 Thm 30.1(b)) — that is what turns (H1), an identity of classes, into
   `P′_x ≅ P′_T ⊕ ⊕_S P′_W`.
3. **Lemma 35.2″ (iii) / Theorem 35.2′ (c) / "Consequences":** add (a) `ε_V` is independent also of the choice of `g_V`
   (any idempotent of `(g_{s_V}Ag_{s_V})_0` with image `≅ P′_V`) and of `s_V` — it is the `V`-coordinate idempotent of
   `κ^{1+|S|}`; (b) `λ_{ij} = c_ic′_jλ_0` **depends on the pair**, by Laurent monomials when the parameters are kept (R35b
   §4: `U = 1574`, `V = 1573`: `r_3t_{32}`, `−r_3³t_{32}t_{34}t_{35}`, `r_3⁵t_{32}t_{34}²t_{35}²`), so "the value of `λ_V`" at a
   complement summand (§§0, 2′, 3.2, 3.3, 8.0) is that of the pair the code chose (the first one).
4. **Lemma 35.2″ (iv):** for `n = 1` the argument "`α_1` spans the non-zero line by (ii)" suffices; Prop. 38.7 and the
   "bijection" can go (optional).
5. **Prop. 35.4′, sentence after the proof:** replace "(modulo positivity and (F5))" by "(modulo positivity and the
   computed (H1), (H2′) at `x` and `y`; (F5) is not needed for existence, only for '`= κ_D·α_{VT}`')".
6. **Remark after Lemma 35.1:** cite 40 Lemma 40.8(a), whose proof contains the same independence argument (refereed R40).
7. **§2′, "That the first coset … works" and (vi):** for `D_5 ω_5` cite both R35 logs (`idem_D5_w5_p1_ctl.log`: 37;
   `idem_D5_w5_p1_ctl_type1623_deg5.log`: 1). Give the split 0 + 12 (theorem, `n = 1`) / 40 + 14 (first coset `= D_0`;
   the `D_0` observation) / 13 + 12 (unexplained). Add that `D_0` is the Bruhat minimum of the colour-preserving
   bijections (one line, R35b §2.7), hence first in both orders. In (vi), say that the check tests `λ_{ij} ≠ 0` for every
   pair but not the independence half of (iii), and that it uses 35's formula `g_V`; and that the zero pattern does not
   depend on the unit parameter point (40 Thm 40.5(c) + uniqueness of `g_V`).
8. *(Optional, a strengthening.)* State the criterion of R35b §3.1 (the `k = 0` analogue of 38 Prop. 38.9): the zero
   pattern and ratios of the `δ = 0` sandwiches are the kernel of the matrix of products of two push–pulls through the
   common summands — computable from the states when those are whole (47 + 38 of the 53 + 38 summands). Tested at 17
   summands, 33 of 34 sides decided and all agreeing (R35b §4).
9. *(Optional, for `D_6 ω_6`.)* Add a paragraph after Lemma 35.2″ on what survives without (H1)/(H2′) (R35b §5): for
   multiplicity `≥ 2` the matrix version (`split_multi`) is the correct and canonical one, and the single-pair procedure
   must not be used; for shifts in `x` nothing of the lemma survives (Prop. 35.3); (H2′) can be weakened to "(H2) and
   every coset `x → s_V` has `δ ≥ −1`" via 40 Lemma 40.8(a), which admits complements cut at leading states.

## 7. What I did not check

* The proofs of the cited theorems themselves (38 Cor. 38.7′ / Prop. 38.7, 30 Thm 30.1(d′), 26 Lemmas 26.1/26.2,
  40 Lemma 40.8, 40 Thm 40.5): taken with the verdicts of R38, R30/R30b, R26, R40. (S1)–(S3) of 35 §1: read, not
  re-derived beyond R35 §2.2's argument.
* Check (vi) was not re-run; its code and both logs were read in full.
* The element-level parts of my test cover 7 + 10 summands (all 3 + 3 with two non-zero sandwiches among them), not all
  53 + 38; the coset combinatorics cover all. My criterion (§3.1) was tested by exact linear algebra on test-polynomial
  evaluations (full rank certified), not by the class-coefficient computation from the states; at `sl_6 ω_3` 1042/1041
  its `β` side stayed undecided (test rank 4 < 5).
* Prop. 35.4′ (c′) was not tested (35's and R35's arrow runs already found a non-zero sandwich at every arrow).
* §5 (multiplicity `≥ 2`, shifts) is argued, not tested: the two cases have no multiplicities at source states, and
  `split_multi` remains unexercised. Nothing at `D_6 ω_6`; front 42 (in progress) was not read.
* The rest of 35 (refereed in R35) only as context.

## 8. Files and process

* Script: `checks/R35b_sandwich.py` (imports `R35_lib`, `R35_klrw`, klrw through `alg.py`; nothing from `35_*`; reads
  26's stored data and 35's `decomp_*.json` read-only; writes only to stdout).
* Logs (all end with "# watchdog: exit 0"): `checks/R35b_logs/cosets_A5_w3.log`, `cosets_D5_w5.log` (`--cosets`, < 1 s);
  `sandwich_D5_w5.log` (110 s, 0.35 GB); `sandwich_A5_w3.log` (335 s, 0.32 GB). Scratch trials (not evidence):
  `<scratchpad>/R35b_parts/trial1.log`, `trial2.log`.
* One process at a time, under `22_watch.py --mem-gb 2`; nothing under `klrw/` touched, `glue/patches.py` not needed;
  no git command that changes anything; no other write-up edited. One slip: §0 was first appended with a shell `cat >>`
  instead of the Edit tool (content as intended; see the process note at the top).
