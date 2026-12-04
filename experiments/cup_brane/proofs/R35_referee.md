# R35 — Referee report on 35_complement_types.md

## RESUME NOTES (keep current; referee may be interrupted)

### CURRENT STATE (final, 2026-12-03 20:10 PST) — work complete, report handed back

**Nothing of mine is running** (all queue scripts `R35_parts/run_R35*.sh` finished: `R35_logs/queue{,2,…,8}.done`).
**Verdicts** (details in §0 and the sections named): blind test at D_5 ω_5 **held in full** (§4); Theorem 35.2 a
theorem modulo (d′) for whole summands, at complement summands (H3) fails everywhere (structurally, 37 Lemma 37.6) and
non-vanishing/spanning are computed inputs — true at all 53 + 38 (E1, §3.9); Lemma 35.1(d) vacuous, Prop. 35.4(b)/(c)
weaker than stated (E2); Props. 35.3, Lemma 35.5, Certificate 35.6 correct; independent confirmation: formula =
stored 117/117 and 76/76 (own code), 70 + 38 in klrw, λ with parameters = 35's at all 382 + 291 whole summands, Rule
SHORT at 135 + 60 arrows, D_6 ω_6 λ and `ba = λg_t` (own code and klrw), leading states 10 + 10, 2-cycles 4 types.
**To resume** (only if something must be redone): every run is one line of `$SP/R35_parts/run_R35*.sh` (from
`experiments/cup_brane`, under `caffeinate -i` and `proofs/checks/22_watch.py`); logs in `proofs/checks/R35_logs/`.

### History (short)
* 09:23 start; 10:00:07 battery `R35_parts/run_D5c.sh` (author's scripts through symlinks in
  `R35_parts/mirror/checks/`, whose `35_data/` is mine; author's prediction file read-only, SHA-256 8819c9f0…dc61);
  10:20–12:40 network interruption; 13:07:23 battery finished, all "exit 0".
* Own code written and validated (`R35_selftest.py`, `R35_logs/selftest.log`); D_6 λ (`d6.log`), klrw element level
  (`klrw_*.log`), (H3) count (`h3.log`), Lemma 37.6 check (`d0.log`) done in minutes; queue 1 started 13:08.
* 13:17 coordinator restart (my jobs unaffected); 14:39 sl_6 idem done; 14:48 sl_6 Rule SHORT sample done; ~14:55 R37's
  pointer handled.
* Own files: this report, `checks/R35_*.py`, `checks/R35_logs/`, `checks/R35_data/`; scratch `$SP/R35_parts/`.

## 0. Verdict

**Bottom line.** The idempotent formula (Theorem 35.2) is a theorem modulo 30 Thm 30.1(d′) (positivity in the
self-dual normalisation) and the computed decomposition (H1) — **for whole summands**. At complement summands its
hypothesis (H3) fails in every case (53/53, 38/38; structurally impossible as soon as there are two `δ = 0` cosets, by
37 Lemma 37.6), so there the non-vanishing of the two sandwiches is a computed input; given it, the rest of the proof
(pairing, orthogonality, canonicity) is correct. The formula was confirmed independently: own code at all 117
complements of sl_6 ω_3 and all 76 of D_5 ω_5, and **as klrw elements** at the 70 + 38 complements with only whole
summands. **The blind test at D_5 ω_5 held in full** (P35.1–P35.6, every clause; P35.4 on all 1970 arrows). No
mathematical error that changes a result; the errors are about hypotheses (E1–E3), wording and the weight of the evidence (E4–E9).

| statement of 35 | verdict |
|---|---|
| Lemma 35.1 (a)–(c) | correct (32 Prop. 32.4 needs no wholeness; runs ≤ 3 unstated) |
| Lemma 35.1 (d) | correct but **vacuous** (one inversion-free coset per pair, 37 Lemma 37.6; R37's pointer confirmed) |
| Thm 35.2 (a) whole summands | **correct, modulo (d′)**; (H3) holds at all 382 + 291 whole summands (the `δ = 0` coset is `D_0`) — confirmed independently |
| Thm 35.2 (b) complement summands | **weaker than stated**: (H3) fails at 53/53 and 38/38, so its proof of spanning is empty; spanning and non-vanishing **true by computation** at all 53 + 38 (§3.1, §3.9); (H2) incomplete (E1, E3) |
| Thm 35.2 (c) formula, canonicity | correct; canonicity justified (stored `g_U ∈ (g_xAg_x)_0` checked) |
| Remark (1) "a check, not a normalisation" | correct |
| Prop. 35.3 (triangular version) | correct |
| Lemma 35.5 (pure split scalar) | correct |
| Prop. 35.4 (a) | correct |
| Prop. 35.4 (b), (c) | (b) correct but empty beyond one coset (its conclusion true by computation at 120/120 sampled multi-coset arrows, §3.9); (c) "such `D` exist" proved only at 576/2246 and 794/1970 arrows, computed elsewhere (held everywhere) (E2) |
| Certificate 35.6 | correct |
| §3.2 formula = stored, sl_6 ω_3 (117) | **confirmed independently** (own code; klrw element level for 70) |
| §3.3 λ with parameters, signed monomials | **confirmed independently**: at all 382 + 291 whole summands λ is a signed monomial equal to 35's; full formula with parameters on samples of 30 + 15 types (all λ incl. complement summands = 35's) (§3.3) |
| P35.2 formula = stored, D_5 ω_5 (76) | **confirmed independently 76/76** (own code; klrw element level 38/38) |
| §5.1 Rule SHORT, sl_6 ω_3 (2246) | **confirmed independently at 135 arrows** (60 random + all 58 "shortest gives 0" + all 20 with a `κ = −1` coset; Rule LONG fails at those 20); still a computed rule, unproved, and decisive only at 20 + 58 arrows (E9); "58 shortest gives 0" inaccurate (22 + 36 ties, E4) |
| §4 leading states | confirmed with the author's scripts at D_5 ω_5 (76/76); own spot check: shifted-pair coset structure 28/28 + 15/15, unshifted leading-state idempotents 10/10 + 10/10 idempotent and isomorphic (§3.6); shifted types not rebuilt by me |
| §6 Rule 32.8 at complement / mixed types | confirmed with the author's scripts at D_5 ω_5 (76 + 150); own spot check with a different certificate at 2 complement + 2 whole types (§3.7; a larger own sample was killed for memory); sl_6 ω_3 not re-run |
| §7 D_6 ω_6 cover | derivation correct; **λ confirmed independently** (3 reduced words) and **`ba = λg_t` confirmed in klrw** (§3.5, §3.8) |
| Blind test D_5 ω_5 | **held in full** (§4); blind w.r.t. git for P35.4–6; for P35.1–3 self-certified (§8.1) |
| §0 "exactly as for whole types", "in a few places" | overstated (E5) |

## 1. What was read, and the tools

Read: 35 (all), README_FOR_PROVERS, CONVENTIONS.md, 26 §§1.1–1.7, 29 §4.9 (Prop. 29.3), 30 §0 (Thm 30.1, (d′)), 32 §§2–3
(Lemma 32.1–32.C, Prop. 32.4 with its hypotheses after R32), STATUS rows 26, 29, 30, 32, 33, 35; the scripts
`35_lib.py`, `35_idem.py` (build part), `35_arrows.py`, `35_arrowrule.py`, `35_blind.py`, `22_watch.py`.

**Own code** (nothing imported from `35_*`, `R32_lib`, `26_*`, `32_*`; data files read directly):
* `checks/R35_lib.py` — the polynomial representation written from CONVENTIONS §5 / 01 Def. A.2, but by a **different
  method** from 35 and R32: elements are *applied to explicit polynomials* letter by letter (no operator normal form
  `{substitution: rational coefficient}`); own double-coset enumeration (contingency tables), own run-minimal
  representatives, `δ`, `ncc`, block reversal, and **a different reduced word** for `ψ_d` (right insertion, not 35's
  bubble sort). Run idempotents `g_s` are applied as `f ↦ ∂_{w_0}(y^a f)` (the `r`'s cancel).
* `R35_selftest.py` (log `R35_logs/selftest.log`) — validation before use, all parameters kept: every relation of
  CONVENTIONS §3 on 800 random (state, polynomial) pairs of type `A_5`/`D_5` (bigons, both dot slides, dots through
  different colours, exact braid relations, braid defects `r_ct_{cc′}` on `(c,c′,c)` and `r_ku_k` on `(k,W_k,k)`; 0
  failures; the defect with the wrong sign detected 39/39 and 1/1); the run idempotents equal 26's stored whole
  idempotents (klrw json elements) on random **non-symmetric** polynomials (0 mismatches in 75 + 75, sl_6 ω_3 and
  D_5 ω_5); the stored complement idempotents lie in `g_xAg_x` (`f·g = (f·g_x)·g = ((f·g)·g_x)` on random
  non-symmetric `f`, 24 + 24) — this is what Remark (1) after Theorem 35.2 needs (see §2.2).
* `R35_idem.py` (Theorem 35.2 and an independent certificate of (H1)), `R35_arrows.py` (Rule SHORT), `R35_klrw.py`
  (element-level comparison **in klrw**), `R35_d6.py` and `R35_klrw_d6.py` (§7 of 35), `R35_lam.py` and
  `R35_cmp_lambda.py` (λ with parameters), `R35_h3.py` ((H3) at complement summands), `R35_d0.py` (37 Lemma 37.6 on the
  data), `R35_span.py` (spanning), `R35_lead.py` (leading states), `R35_cycles.py` (2-cycles).

**How equality is decided with polynomials.** For two elements of `(g_xAg_x)_0 = κ^{1+|S|}` (Theorem 35.2) equality on a
set `F ⊂ M_x` of test polynomials implies equality as elements as soon as `F` *sees every coordinate*: `M_x =
⊕_W M_xe_W` (right action of the orthogonal coordinate idempotents), so `f·(Σ c_We_W) = 0` forces `c_W = 0` whenever
`f·e_W ≠ 0`. `R35_idem.py` adds to `F` the polynomials `h = f·b_V` (`f ∈ M_{t_V}`), which satisfy `h·ε_V = h`, and
checks that every `V`-coordinate is seen; the `T`-coordinate then follows because the stored element is a non-zero
idempotent (`c_T ∈ {0, −1}`, and `c_T = −1` would make it 0). For degree-1 maps (`Hom¹` one-dimensional) a single `f`
with `f·α ≠ 0` determines `κ_D` exactly.

## 2. The proofs (task A)

### 2.1 Lemma 35.1 — correct (with the hypotheses of 32 Prop. 32.4 checked)

(a) The degree count is right: `δ = ess − 2ncc − f_x − f_y`, `deg ψ_d = ess − 2ncc`, `deg ψ_{w^y} = −2f_y`,
`N_x = N_K + f_x`; nothing about wholeness. (b), (c): I re-read 32 Prop. 32.4(a), (c) and their proofs. The hypotheses
there (after R32) are (H1) whole states with run idempotents of the form `r^{−ℓ(w_0)}x^aψ_{w_0}`, (H2) non-zero
parameters, (H3) `d` run-minimal without same-colour inversion; (H4) only for (b). The proofs of (a) and (c) use
Lemma 32.A only as "`V_sg_s = M_s` and `f·g_s = f` on `M_s`" — true for every state whose runs have length ≤ 3 (the
stored `g_s`; my self-test confirms the stored form) — Lemma 32.B (any `d` without same-colour inversion) and
Lemma 32.C (Gysin, any composition). Wholeness is indeed not used. The pieces being intervals in source and target
(R32's repair R7) holds for every run-minimal `d`. (d) Correct: distinct double cosets give disjoint sets of characters
`f ↦ f∘σ` on `M_x ∖ 0` (two substitutions agree on `M_x` iff they differ by `S_x` on the right), every coefficient is
non-zero (`r^{f_y}v(A_d/e_K)`, non-zero parameters), Artin/Dedekind gives independence — **but (d) is vacuous**: a pair
of states has only one inversion-free coset (37 Lemma 37.6; §2.5′), so `m ≤ 1`. **Verdict: (a)–(c) correct, (d) correct
and empty**, with the standing restriction "runs of length ≤ 3" (the stored `g_s`; `35_lib.gdiv` raises for longer
runs) not stated.

### 2.2 Theorem 35.2 — correct as a conditional statement; one hypothesis unstated, one hypothesis claimed but not satisfied where applied

Line by line:
* `End(P′_x)_0 = κ^{1+|S|}`: (H1) and 30 Thm 30.1(d′) (`Hom(P′_V,P′_W)_0 = δ_{VW}κ`). Correct. (d′) is cited with the
  right hypotheses: field of characteristic 0, non-zero parameters, the **self-dual** shift. That the balanced
  `P′_V = Ag_V⟨N_{s_V}⟩` of a complement is the self-dual shift is not said in 35; it follows from (d′) (the self-dual
  shift is the unique `Ψ`-invariant one) because `b_V = m_x − Σ b_W` is `Ψ`-invariant (26 Lemma 26.8's argument for `m_x`,
  induction for the `b_W`). **Gap of exposition only (E6).**
* (a) `G_{xt} ∈ 1 + qℕ[[q]]`, no cancellation in 26 Lemma 26.2, hence exactly one `δ = 0` coset and none `< 0`:
  correct. The pairing argument (`b_Va_V = λ_V g_t`, `λ_V ≠ 0`): correct (both Hom spaces are one-dimensional and
  `P′_t ≅ P′_V` is a summand of multiplicity one, so `b_V`, `a_V` are non-zero multiples of the inclusion and the
  projection). `λ_V` = identity component = Lemma 35.1(c) for `d_V^{−1}`: correct (`g_t` acts as 1 on `M_t`).
* (b) **Unstated hypothesis (E3).** "No negative `δ`, as in (a): both `m_x` and `m_{s_V}` have all summands in degree 0" —
  the statement of (H2) does not require that `P′_{s_V}` has all its summands in degree 0. It holds in the applications
  (`s_V` is itself a source state satisfying (H1)), but it must be part of (H2). Without it (`s_V` a leading state with
  shifted pairs, as in §4) negative `δ` occur.
* (b) **(H3) at complement summands is not satisfied where the theorem is applied (E1).** The spanning of
  `Hom(P′_x,P′_{s_V})_0` by the `Φ_D` (and hence "for some such `D` … `a_V ≠ 0`") needs (H3) for the cosets `x ↔ s_V`.
  35 §3.1 says "(H3) … for the complement summands (H3) is checked in §3.2"; §3.2 says "(H3) for these cosets was not
  recorded; the non-vanishing … was computed instead"; §0 says "26's source states satisfy the hypothesis". **My
  computation: (H3) fails at every complement summand** — 53/53 in sl_6 ω_3, 38/38 in D_5 ω_5 (`R35_h3.py`, log
  `R35_logs/h3.log`; e.g. sl_6 ω_3, `U = 1010`, `V = 1007`: both `δ = 0` cosets `x → s_V` have inversions, `ncc = 2, 4`;
  D_5 ω_5, `U = 1555`, `V = 1554`: the only `δ = 0` coset has `ncc = 1`). So at those summands the
  conclusion of (b) is a **computed** input (non-vanishing of `Φ_Dg_V` and `g_VΦ_{D′}` for the first cosets), not a
  consequence of the theorem. It is harmless for the formula: once `a_V`, `b_V` are non-zero elements of the
  one-dimensional spaces `Hom(P′_x,P′_V)_0`, `Hom(P′_V,P′_x)_0`, the pairing argument gives `λ_V ≠ 0` and (c) follows.
  Repair: state (b) as "if some `Φ_Dg_V` and `g_VΦ_{D′}` are non-zero (guaranteed by (H3)), then …", and correct §0 and
  §3.1.
* (c) `ε_V² = ε_V` (uses `a_Vg_V = a_V`), `ε_Vε_W = 0` (positivity, `V ≠ W` because `S` is a set of distinct types), the
  inverse isomorphisms `Aε_V ⇄ Ag_{t_V}`, and the coordinate-idempotent argument: correct. **Uniqueness/canonicity:
  correct** — `(g_xAg_x)_0` is commutative semisimple, so the primitive idempotent with image `≅ P′_T` is unique; it does
  not depend on cosets, reduced words or scalings.
* **Remark (1) ("equality with the stored element is a check, not a normalisation") is justified**, under two facts the
  write-up does not state: the stored `g_U` lies in `(g_xAg_x)_0` and is a primitive idempotent with image `≅ P′_U`. The
  second is 26's certification; the first I checked (self-test, and by the klrw equality below). Remark (3) ("only
  (H3) is a computed input besides (H1)") is wrong as applied: at complement summands the non-vanishing replaces (H3).
* What "modulo positivity" hides: (i) (d′) itself (a theorem modulo 30's literature); (ii) the decomposition (H1) is
  computed from the Gram series of the **stored families**, which presupposes that they are the classes of all
  indecomposables (26's certification); (iii) runs of length ≤ 3. Nothing else.

**Verdict: Theorem 35.2 is a theorem modulo (d′), with (H2) to be completed and (b) to be stated with "non-zero
sandwich" as hypothesis where (H3) fails.** Independently confirmed by computation (§3.1) and at the element level in
klrw (§3.2).

### 2.3 Proposition 35.3 — correct

The vanishing pattern of `N_{ij}` (positivity in degrees `< 0` and `= 0`, distinct types in one degree by hypothesis),
triangularity for the order by decreasing `k`, invertibility, `ε = αN^{−1}β` idempotent, `β` a split injection,
`Im ε ≅ Y`, and Krull–Schmidt plus linear independence of the classes: all correct. The hypothesis "no two slots with
the same type in the same degree" is stated, and so is the non-existence of a proof that push–pull elements (times a
dot) supply `a_j, b_j` (computed). The non-canonicity remark is correct as a conditional ("when `T` is adjacent to a
slot `(V,−1)`"); whether it actually happens at the 8 + 15 types with shifted slots was not checked by the author (not
needed). **Verdict: correct.**

### 2.4 Lemma 35.5 — correct

`λ_V = r^{f_t}π^t_*(E_{tx})` (35.1(c) with `f_x = 0`), `π^t_* = π̃^t` on piece-symmetric `E`, `π̃^R` lowers the degree in
the variables of `R` by `f_R` and is a polynomial (antisymmetrisation over the Vandermonde), total degree `ess = f_t`
(`δ = 0`, `ncc = 0`, `f_x = 0`), hence only assignments survive: correct. A monomial containing a variable of a
non-integrated strand has degree `< f_R` in some split run and is killed there — the proof says this implicitly; fine.
**Verdict: correct** (hypotheses: `ncc = 0` and `f_x = 0`, both stated).

### 2.5 Proposition 35.4 — (a) correct; (b) correct but empty beyond one coset (§2.5′); (c) "and such `D` exist" needs (b)'s hypothesis (E2)

(a) `G_{yx} = Σ C′_{V′W′}`, the parity argument (26 Lemma 26.4: all `δ(D)`, `D: y → x`, have one parity, so `G_{yx}`
has terms of one parity), hence no common summand, `G_{yx} ∈ qℕ[[q]]`, `#{δ = 1} = [q^1]G_{yx}`: correct (uses that `y`
has all summands in degree 0, stated in the parenthesis). (b): correct, but its hypothesis can hold only when there is a
single `δ = 1` coset, namely `D_0` (§2.5′), so "basis" means "one non-zero element". (c) "`φ ↦ g_Vφg_T` maps `Hom(P′_y,P′_x)_1`
onto `Hom(P′_V,P′_T)_1`": correct. "**and such `D` exist**": this needs the `Φ_D` (`δ = 1`) to span `Hom(P′_y,P′_x)_1`,
i.e. (b)'s hypothesis `ncc = 0` for **all** `δ = 1` cosets, which (c) does not assume. In the data the hypothesis fails
often (35 §5.1: 680 of the 2246 `D*` of sl_6 ω_3 have a same-colour inversion; the blind run: many `δ = 1` cosets with
inversions). So at those arrows existence is computed, not proved. The first half of (c) ("`α = κ_D^{−1}g_VΦ_Dg_T` for
every `D` with non-zero sandwich") is unconditionally correct. The header says "[proved, modulo 30 Thm 30.1(d′)]", §0
says "(proved)" — it also uses `[q^1]C′_{VT} = 1` ((F5), computed), which is in the statement. **Verdict: correct after
adding "(when the `δ = 1` cosets are inversion-free, or computed)" to the existence clause.**

### 2.5′ R37's pointer (37 Lemma 37.6): Lemma 35.1(d), Prop. 35.4(b) and (H3) of 35.2(b) are (nearly) vacuous — confirmed

**Claim (37 Lemma 37.6).** For two states `s, v` with the same content, exactly one double coset `s → v` has a
run-minimal representative without a same-colour inversion: the coset `D_0` of the colour-increasing bijection `d_0`.
**Checked by hand — correct:** a colour-preserving bijection with no same-colour inversion is increasing on the strands
of each colour, hence equals `d_0`; `d_0` is increasing on every run of `s` and `d_0^{−1}` on every run of `v`, so `d_0`
is the run-minimal representative of its coset (26 Lemma 26.2: that representative is unique); every other coset's
representative differs from `d_0`, hence has a same-colour inversion. **Checked by computation** (`R35_d0.py`, log
`R35_logs/d0.log`, own coset enumeration): exactly one inversion-free coset, and it is `D_0`, at all 435 + 329
(source state, summand) pairs, all 2246 + 1970 arrows with a complement end, and 2000 + 2000 random pairs of states.

**Consequences for 35 [proved]:**
* **Lemma 35.1(d) is vacuous**: its hypothesis ("distinct cosets with `ncc = 0`") allows `m ≤ 1`, and for `m = 1` it says
  only `Φ_D ≠ 0`, which is (b). It is correct but proves nothing beyond (b).
* **Theorem 35.2(b)'s spanning claim** ("the `Φ_D` … span `Hom(P′_x,P′_{s_V})_0`, by Lemma 35.1(d) and (H3)") **can only
  apply when there is a single `δ = 0` coset `x → s_V` and it is `D_0`**. In the data this never happens: sl_6 ω_3 has
  2–6 `δ = 0` cosets at every complement summand (53/53), D_5 ω_5 has ≥ 2 at 26 of 38 and a single coset, **not** `D_0`,
  at the other 12. This is the structural reason for my count "(H3) fails at 53/53 and 38/38" (E1): (H3) at a complement
  summand is impossible as soon as `x` and `s_V` share a second summand.
* **Prop. 35.4(b) ("the `Φ_D`, `δ(D) = 1`, are a basis")** has a non-empty hypothesis only at arrows with a **single**
  `δ = 1` coset that is `D_0`, where the "basis" is one element: 576 of the 2246 arrows of sl_6 ω_3 and 794 of the 1970
  of D_5 ω_5 (`d0.log`); at the other 1670 / 1176 arrows (1172 / 804 with ≥ 2 cosets, 498 / 372 with one coset that is
  not `D_0`) it says nothing. Consequently (c)'s "and such `D` exist" is proved only at those 576 / 794 arrows (E2).
* Theorem 35.2(a) and Lemma 35.5 are not affected: there the hypothesis is that the **unique** `δ = 0` coset
  `x → t_V` is inversion-free, i.e. that it is `D_0` — true at all 382 + 291 whole summands (`d0.log`).
* Whether the push–pulls of several cosets **do** span (true but unproved, or false) is a separate question; I test it
  by computation in §3.9 (rank of the evaluated push–pulls).

### 2.6 Certificate 35.6 — correct

`rank M ≤ dim span{Z_{TU}Z_{UT}} ≤ dim End(P′_T)_2 = [q²]C′_{TT}`, equality forces `ker M` = the relation space; the
translation to `D(T)` through `κ_{TU}κ_{UT}`: correct. (For a complement `T` "`B_2(T,T)`" means `End(P′_T)_2`; fine.)

### 2.7 §7 (D_6 ω_6 cover) — what is proved

(H1) for `s_c` from `[q^0]G_{s_cs_c} = 2` (no negative degree), `[q^0]G_{s_ct} = 1`, `[q^0]G_{tt} = 1` via Lemma 26.8
(whose hypothesis (S) is supplied by (d′): the `b`'s are `Ψ`-invariant, so multiplicities are palindromic): correct.
(H3) fails (`ncc = 1`), so Theorem 35.2 does not apply *as stated*; the write-up correctly replaces it by the computed
`λ ≠ 0` (which forces `a, b ≠ 0` and then (c) goes through). The identification "the other summand is the cover
32805" is 29 Prop. 29.3 (proved there modulo KIHRT Lemma 7.3, 24 Prop. 24.1 and (d′), with computed decompositions or
the computed cyclotomic projection `p_0`). **So: given (d′), Prop. 29.3 and the computed `λ ≠ 0`, `g_{32805} = e_{s_c} −
ab/λ` is the (unique, canonical) idempotent of the projective cover. Correct as stated**; my independent recomputation
of `λ` is in §3.5.

## 3. Independent recomputations (task B, and spot checks for C, D)

### 3.1 Theorem 35.2 idempotents, (H1), (H3) — own code, polynomial evaluation [computed: `R35_idem.py`]

Own code throughout (R35_lib; cosets, words, push–pulls, idempotents, the stored element applied from its json terms).
Only the *list* of summands of each source state is read from 35's `decomp` file, and it is then certified: own
self-cosets give `[q^0]G_xx` with no `δ < 0`, and `c_V = [q^0]⟨b_V, m_x⟩` is computed for every listed `V` and for `U`
itself from the stored combinations and own `[q^0]G_{sx}` (26 Lemma 26.2 with the series `H_D`); (H1) certified means
`[q^0]G_xx = 1 + |S|` and all `c = 1`, which by Lemma 26.8 leaves no room for another summand.

**sl_6 ω_3, all 117 complements, parameters 1** (`R35_logs/idem_A5_w3_p1_ctl.log`, 5428 s, 0.27 GB, "exit 0"):
* (H1) certified 117/117.
* **Formula = stored on the test polynomials 117/117; idempotent 117/117.** Every summand coordinate is seen by the
  tests at 117/117 (the `T`-coordinate is not seen at 3 types, 1009, 1058, 1103; there equality follows from the
  argument of §1: the stored element is a non-zero idempotent of `(g_xAg_x)_0`). So equality holds **as elements**.
* Whole summands: 382, each with exactly one coset `δ ≤ 0`, namely `δ = 0` with `ncc = 0` ((H3) holds); `ba = λg_t` on
  the tests 382/382; `λ = +1` (186), `−1` (196) — **the same counts as 35 §3.2**, with different reduced words.
* Complement summands: 53; `δ = 0` cosets `x → s_V`: 2 (19), 3 (24), 4 (5), 5 (3), 6 (2) — identical to 35's
  distribution; no `δ < 0`; **(H3) fails at 53/53** (also `R35_h3.py`); the first coset in my order (δ, length, d)
  gives non-zero sandwiches in both directions at 53/53; `ba = λg_V` on the tests 53/53; `λ = +1` (27), `−1` (26) — as
  in 35.
* Controls: `λ` doubled for one summand 435/435 detected; one summand omitted 435/435. My third control ("`δ = 2` coset
  in place of the `δ = 0` one") was **broken in this run** (for complement summands it silently did nothing — 9 "not
  detected" are those; for whole summands it was counted as "not applicable" when `b′a′` is not a constant, which is
  detection); fixed before the D_5 ω_5 run, so it is reported only there.

**D_5 ω_5, all 76 complements, parameters 1** (`R35_logs/idem_D5_w5_p1_ctl.log`, 11 721 s, 0.27 GB, "exit 0"):
* (H1) certified 76/76.
* **Formula = stored 75/75 decided, idempotent 75/75, every summand coordinate seen 75/75** (the `T`-coordinate unseen
  at 1584, 1604; covered by the argument of §1). **One type not decided: U = 1623** — for its complement summand
  `V = 1622` none of my default test polynomials (degree ≤ 3) gave a non-zero `Φ_Dg_V` for any `δ = 0` coset, so my
  script did not build the formula there. This is a limitation of my test set, not a counterexample (35 and the blind
  P35.2 found the first coset non-zero). **Rerun with test polynomials of degree ≤ 5**
  (`R35_logs/idem_D5_w5_p1_ctl_type1623_deg5.log`, 186 s, "exit 0"): (H1) certified, **formula = stored**, idempotent,
  every coordinate seen; λ's (whole `+1, +1, +1, −1, −1`, complement `+1`) equal to 35's; controls 12/12 + 1/1.
  **So: 76/76 equal at D_5 ω_5.**
* Whole summands: 286 (of the 291; the other 5 belong to 1623), each with exactly one coset `δ ≤ 0`, `δ = 0`, `ncc = 0`;
  `ba = λg_t` 286/286; `λ = +1` (152), `−1` (134).
* Complement summands: 37 (of 38); `δ = 0` cosets `x → s_V`: 1 (12), 2 (9), 3 (11), 4 (4), 5 (1); no `δ < 0`; **(H3)
  fails 37/37** (38/38 in `h3.log`); first coset in my order works 37/37; `λ = +1` (25), `−1` (12).
* Controls: `λ` doubled 323/323, summand omitted 323/323 detected; `δ = 2` coset in place of the `δ = 0` one (whole
  summands with such a coset; fixed version): detected 60/60, not applicable at 15 types.
* 35's D_5 ω_5 counts (P35.2: whole 155/136, complement 26/12) agree with mine after removing type 1623's summands.

### 3.2 Element level in klrw [computed: `R35_klrw.py`, logs `R35_logs/klrw_A5_w3.log`, `klrw_D5_w5.log`]

For **every** complement whose source summands are all whole — **70 of the 117 of sl_6 ω_3 and 38 of the 76 of
D_5 ω_5** — the element `g_x − Σ_V a_Vb_V/λ_V` was built **as a klrw element over `ℚ[params^{±1}]`** (all parameters
kept; `a_V = g_xψ_dψ_{w^t}g_t`, `b_V = g_tψ_{d^{−1}}ψ_{w^x}g_x` with right-insertion words; run idempotents in 26's stored
form; `λ_V` a signed Laurent monomial taken from my polynomial representation; Laurent monomials carried as exponent
vectors and cleared by a common monomial) and compared **term by term in klrw's normal form** with the stored element
`g_json`: **equal at 70/70 and 38/38** (`|S|` from 1 to 5, resp. 7). Controls: `λ` of one summand negated — difference
non-zero 70/70, 38/38; one summand omitted — non-zero 67/67, 34/34 (all types with `|S| ≥ 2`). (Run time 7 s and 12 s: klrw is fast at 11–12 positions.)
This is the element-level check the author did not run (35 §3.4), and it is independent of every polynomial
representation for the comparison itself (only the scalars `λ_V` come from mine). The 47 + 38 types with a complement
summand were not built in klrw (they would need the recursion as klrw elements; covered by §3.1 only).

### 3.3 The splitting scalars with parameters kept [computed: `R35_idem.py --keep`, `R35_cmp_lambda.py`]

Random samples (seed 3535) of 30 complements of sl_6 ω_3 and 15 of D_5 ω_5, all parameters `r, t, u` kept
(`R35_logs/idem_A5_w3_params_sample30.log`, 655 s; `idem_D5_w5_params_sample15.log`, 758 s; both "exit 0"): (H1)
certified 30/30, 15/15; **formula = stored over `ℚ(params)` 30/30 and 15/15**, idempotent, all coordinates seen; every
`λ_V` a signed monomial (whole 95 + 55, complement 17 + 6), e.g. `−r_2r_3^2u_3^2t_{23}`, `r_3^3r_4u_3t_{32}t_{34}t_{45}`.
**Every `λ_V` equals 35's value exactly** (`R35_logs/cmp_lambda.log`: whole 95/95 and 55/55, complement 17/17 and 6/6 —
for complement summands this was not forced, since cosets and words differ; it says that the first `δ = 0` cosets of
both orders give the same scalar there). **At all whole summands, parameters kept** (`R35_lam.py`, logs
`R35_logs/lam_{A5_w3,D5_w5}.log`, 10 s and 15 s, "exit 0"): `ba` acts as a constant on test polynomials of `M_t`, the
constant `λ_V` is a signed monomial, and **`λ_V` = 35's value at 382/382 (sl_6 ω_3) and 291/291 (D_5 ω_5)** (e.g.
`U = 1554`, `V = 952`: `−r_2r_3^2r_4u_4t_{21}t_{32}t_{34}`). This confirms 35's closed-formula and Lemma 35.5 numbers
indirectly (35 reports Gysin formula = `λ_V` at all of these). With §3.2 (klrw, parameters kept, 108 types) the
parameter-kept formula is confirmed at the element level wherever the summands are whole.

### 3.4 Rule SHORT [computed: `R35_arrows.py`]

Own cosets, own complement idempotents (§3.1), own push–pulls with right-insertion words; `κ_D` from one test
polynomial with `f·α ≠ 0` (exact, since `Hom¹` is one-dimensional), checked on a second.

**sl_6 ω_3, 60 random arrows (seed 3535) + 35's 58 "shortest gives 0" arrows** (`R35_logs/arrows_A5_w3_sample60_zero35.log`,
519 s, "exit 0"): 116 arrows selected, **109 decided** (7 skipped because none of my default test polynomials had
`f·α ≠ 0`; rerun with larger test sets, below). At all 109: no coset with `δ ≤ 0`; `κ_D ∈ {0, 1}`; **Rule SHORT has no
tie among the non-zero cosets and gives `κ = 1` at 109/109** (W→C 54, C→W 53, C→C 2); `D*` has a same-colour inversion
at 68. Of 35's 58 arrows, 52 were decided: at 22 every coset of minimal `ℓ(d) − N_d` gives 0, at 30 a zero coset and the
non-zero `D*` tie at the minimal value (E4); Rule SHORT `κ = 1` at all 52. Controls: (n2) idempotent left out —
detected for 63 of 143 non-zero cosets (vacuous elsewhere, as in 35 §6); **(n4) "Rule LONG" (longest non-zero coset)
also gives `κ = 1` at all 34 arrows of the sample with ≥ 2 non-zero cosets** — so on this sample the rule is not
discriminated from its opposite; the discriminating arrows are 35's 20 arrows with a coset of `κ = −1`, tested in the
rerun below. (n5) the shortest coset regardless of `Z`: `κ = 0` at 22, tie `{0, 1}` at 30.

**Rerun on the discriminating arrows** (`--zero35 --minus35 --deg 5`: all 58 "shortest gives 0" arrows and all 20
arrows at which 35 recorded a coset with `κ = −1`; test polynomials of degree ≤ 5; `R35_logs/arrows_A5_w3_zero35_minus35_deg5.log`,
825 s, "exit 0"): **78/78 decided; Rule SHORT has no tie among the non-zero cosets and gives `κ = 1` at 78/78**
(39 W→C, 39 C→W; `D*` with a same-colour inversion at 64); `κ_D ∈ {−1, 0, 1}` (value sets `{0,1}` 58, `{−1,1}` 8,
`{−1,0,1}` 12); no `δ ≤ 0` coset. Of the 58: 22 with every minimal coset zero, 36 with a zero/non-zero tie at the minimal
`ℓ(d) − N_d` (exactly E4). **Control (n4), Rule LONG: `κ = −1` at 20 of the 56 arrows with ≥ 2 non-zero cosets** — so at
these arrows the rule is discriminated from its opposite, and Rule SHORT is right where it matters. (n2) detected 80 of
142 non-zero cosets (vacuous elsewhere).
**D_5 ω_5, 60 random arrows** (seed 3535; `R35_logs/arrows_D5_w5_sample60_v2.log`, 851 s, "exit 0"; the first attempt
crashed on test-set size, `…_v1_crashed_tests_too_small.log`): 60/60 decided (7 needed the extended test set); no
`δ ≤ 0` coset; `κ_D ∈ {−1, 0, 1}`; **Rule SHORT no tie, `κ = 1` at 60/60** (27 C→W, 33 W→C; no C→C in the sample);
Rule LONG gives `κ = −1` at 4 of the 6 arrows with ≥ 2 non-zero cosets. This spot-checks the blind P35.4 run with my
own code.
**Together: Rule SHORT confirmed independently at 109 + 78 − 52 = 135 distinct arrows of sl_6 ω_3** (the 52 of the first
run are among the 78), including all 58 + 20 arrows where the choice matters.

### 3.5 D_6 ω_6 cover (§7 of 35) [computed: `R35_d6.py`, log `R35_logs/d6.log`; 21 s, 0.23 GB]

Own code, all from the states printed in 35 §7: own coset enumeration gives `[q^0]G_{s_cs_c} = 2` (cosets with `δ ≤ 0`:
the identity and one with `ncc = 6`), `[q^0]G_{s_ct} = 1`, `[q^0]G_{tt} = 1`; 72 double cosets `s_c → t`, `δ`-histogram
`0:1, 2:7, 4:17, 6:22, 8:17, 10:7`; the unique `δ = 0` coset has run-minimal `d = [0,4,6,7,1,2,11,3,8,10,5,13,9,12,14,15,16]`
(= 35's), `ncc = 1`, length 21, `N_d = 0`; 35's printed words are the bubble-sort words of `d`, `d^{−1}`, `w^t` (checked).
**`λ := 1·(ba)` with all parameters kept = `2·r_3^3r_4^3r_5r_6·t_{32}^2t_{34}t_{43}t_{45}t_{46}t_{54}t_{64}` — identical to
35's value — for three different reduced words of `d` and `d^{−1}`** (35's bubble sort, right insertion, a random reduced
word); at parameters 1, `λ = 2` for all three. `ba` acts as `λ` on test polynomials of `M_t` (so `ba = λg_t`).
`ε = ab/λ` is idempotent and `(e − ε)ε = 0` on 10 polynomials of `V_{s_c}`, of which some are seen by `ε`
(`h = f·b`) and some by `e − ε`. Controls: `λ → −λ` breaks idempotency (detected); each of the 7 `δ = 2` cosets in place
of the `δ = 0` one gives `b′a′` that is not a non-zero multiple of `g_t` (7/7). (The author's run took 444 s, 0.6 GB;
mine 21 s.) Independence of `λ` from the reduced word, despite the same-colour inversion, is a new observation; it is
computed, not proved. [klrw element-level check of `ba = λg_t` at 17 strands: see §3.8.]

### 3.6 P35.5 spot check (leading states) [computed: `R35_lead.py`]

* **Shifted pairs, own coset enumeration:** every shifted pair `P′_V⟨1⟩ ⊕ P′_V⟨−1⟩` at a leading state has exactly one
  coset `l → t_V` with `δ = −1`, none with `δ = +1`, and the same for `t_V → l`: **28/28 at D_5 ω_5, 15/15 at sl_6 ω_3**
  (35's structural claim and the second half of P35.5).
* **Leading states without shifted slots** (Theorem 35.2 at `l`, my own elements; complement summands through my
  source-state idempotents), sl_6 ω_3, random 10 (`R35_logs/lead_A5_w3_sample10.log`, 443 s): idempotent 10/10;
  isomorphic to the stored complement (`uv = c·g^{lead}`, `c = ±1`) 9/10 in the first run, 1009 undecided (test set);
  **rerun with adaptive extended test sets (`lead_A5_w3_sample10_v2.log`, 476 s): 10/10 idempotent and isomorphic**
  (`c = 1` at 8, `−1` at 2). D_5 ω_5 random 10 (`lead_D5_w5_sample10_v2.log`, 745 s; the first attempt crashed on
  test-set size): **10/10 idempotent and isomorphic** (`c = 1` at 8, `−1` at 2), `|S|` up to 10.
* Not done with my code: the 15 + 8 types with shifted slots (Prop. 35.3 with dots); there only the author's battery
  (76/76 at D_5 ω_5) and 35's sl_6 run.

### 3.7 P35.6 spot check (2-cycles) [computed: `R35_cycles.py`]

A **different certificate** from 35's: arrows by Rule SHORT computed with my own code (`κ := 1`; zero-ness of a
sandwich decided exactly against the stored arrow), 2-cycles `Z_{TU}Z_{UT}` applied to test polynomials of `M_{x_T}`;
R31's `D(T)` must annihilate the evaluated 2-cycles, and `rank E = |N(T)| − dim D(T)` then forces "relations = `D(T)`".
* Complement types 1606, 1618 of D_5 ω_5 (`R35_logs/cycles_D5_w5_C_only1606_1618.log`, 165 s, "exit 0"): `|N| = 12`,
  `dim D = 1`, rank 11 with 9 test polynomials, `D(T)` annihilates: **certificate holds at 2/2**; Rule SHORT `κ = 1` at
  all 48 arrows involved; control (n1) detected 2/2.
* Whole types with a complement neighbour 173 (`|N| = 26`, `dim D = 1`) and 816 (`|N| = 12`, `dim D = 2`): **certificate
  holds at 2/2** (`R35_logs/cycles_D5_w5_W_sample4_v2_crashed_arrow_1570_875_untested.log`; that run then stopped at
  the type 875 because no test polynomial of degree ≤ 5 had `f·α ≠ 0` at the arrow 1570 → 875; 875 and 1443 untested).
* A random sample of 4 complement types (1562, 1597, 1602, 1628) was **killed by the watchdog for memory** (4.54 GB > 3 GB
  at the first type, `…_C_sample4_v2_killed_memory.log`; the earlier attempts crashed on test-set size, `…_v1_*`).
So my own P35.6 check covers only 4 types (2 complement, 2 whole), all certified; P35.6 as a whole rests on the
author's script run in my battery (76/76 + 150/150, §4).

### 3.8 klrw check of `ba = λg_t` at D_6 ω_6 [computed: `R35_klrw_d6.py`, log `R35_logs/klrw_d6.log`, "exit 0"]

`a = e_{s_c}ψ_dψ_{w^t}g_t`, `b = g_tψ_{d^{−1}}` (right-insertion words) built **in klrw at 17 positions with all
parameters kept**; the klrw product `b·a` equals `λ·g_t` with `λ = 2r_3^3r_4^3r_5r_6t_{32}^2t_{34}t_{43}t_{45}t_{46}t_{54}t_{64}`
**exactly, as elements** (control `λ → −λ`: non-zero difference, detected). Hence `ε = ab/λ` is an idempotent element
(`ε² = a(ba)b/λ² = ε`) and `g_{32805} = e_{s_c} − ε` is the cover idempotent given (d′) and 29 Prop. 29.3 — the klrw check
35 §7 said was "not attempted, heavy" took 0.2 s.

### 3.9 Do the push–pulls of several cosets span? [computed: `R35_span.py`]

Rank of the evaluated push–pulls `Φ_D` (with `g_x`, `g_{s_V}` resp. `g_{x_1}`, `g_{x_2}`, no complement idempotent) on
test polynomials of the source; full rank proves linear independence, hence (by the dimension count `#cosets = dim`)
a basis; a smaller rank on finitely many tests proves nothing. First run with tests of degree ≤ 4
(`R35_logs/span_{A5_w3,D5_w5}.log`) left 1 + 3 summands and 7 + 2 arrows deficient; **the rerun with test polynomials of
degree ≤ 6 at the deficient cases (`span_{A5_w3,D5_w5}_v2.log`, "exit 0") gives full rank everywhere**, and every
single `Φ_D` is non-zero (also those of cosets with up to 5 same-colour inversions):
* **complement summands: the `Φ_D` of all `δ = 0` cosets `x → s_V` are a basis of `Hom(P′_x,P′_{s_V})_0` at 53/53
  (sl_6 ω_3; 2–6 cosets) and 38/38 (D_5 ω_5; 1–5 cosets);**
* **random arrows with ≥ 2 `δ = 1` cosets (60 of 1172 and 60 of 804): the `Φ_D` are a basis of `Hom(P′_{x_1},P′_{x_2})_1`
  at 60/60 and 60/60** (2–6 resp. 2–7 cosets).
So the spanning statements of Thm 35.2(b) and Prop. 35.4(b) are **true wherever tested, by computation**, although 35's
argument for them (Lemma 35.1(d) + (H3)) is empty in exactly these cases (§2.5′). A proof would need an argument that
does not go through inversion-free representatives (e.g. a triangularity of the push–pulls against a basis of the
double-coset filtration) — none is given.

## 4. The blind test at D_5 ω_5, completed (task C)

**How it was run.** With the author's scripts, unchanged, through `35_blind.py` and the author's prediction file
(read-only; every one of my logs begins with it and with SHA-256 `8819c9f0…dc61`), under the watchdog and `caffeinate -i`,
one job at a time (`R35_parts/run_D5c.sh`). To avoid overwriting the author's `35_data/` (35_arrows.py writes
`35_data/arrows_D5_w5_partial.json` every 200 arrows), the scripts were run through symlinks from a mirror directory
`R35_parts/mirror/checks/` whose `35_data/` is mine (a copy of `decomp_D5_w5.json`; outputs `arrows_D5_w5_p1.json`,
`arrowrule_D5_w5.json`, `lead_D5_w5_p1.json`, `cycles_D5_w5_{C,W}.json` there, in the scratchpad). The cache of formula
idempotents `35_parts/G_D5_w5_p1.pkl` (built by the author 12-02 16:13, after the predictions) was read, as in the
author's runs; my own recomputation (§3) does not use it. Logs: `checks/R35_logs/{arrows_D5_w5_p1, arrowrule_D5_w5,
lead_D5_w5, cycles_D5_w5_C, cycles_D5_w5_W150}.log`, each ending with "# watchdog: exit 0".

| prediction | outcome | evidence |
|---|---|---|
| P35.1 (source / leading-state structure) | **held** (author, 12-02); confirmed independently for the source states by my own coset counts (§3.1) | `35_logs/decomp_D5_w5.log`; `R35_logs/idem_D5_w5_p1_ctl.log` |
| P35.2 (formula = stored, idempotent, controls) | **held** (author); confirmed independently (§3.1), and at the element level in klrw for the 38 types with only whole summands (§3.2) | `35_logs/idem_D5_w5_p1_ctl.log`; `R35_logs/idem_D5_w5_p1_ctl.log`, `klrw_D5_w5.log` |
| P35.3 (scalars with parameters) | **held** (author); spot-checked independently (§3.3) | `35_logs/idem_D5_w5_params.log`, `lamrule_D5_w5.log`; `R35_logs/idem_D5_w5_params_sample15.log` |
| **P35.4** (maps; Rule SHORT) | **HELD at all 1970 of 1970 arrows** (965 W→C, 965 C→W, 40 C→C): no coset with `δ ≤ 0` at any arrow; every `Z_D` proportional to the stored arrow ("all kappa proportional" 1970/1970), `κ_D ∈ {0, 1, −1}` (value sets `{1}` 1166, `{0,1}` 678, `{−1,1}` 76, `{−1,0,1}` 50); **Rule SHORT: no tie at any arrow, `κ = 1` at all 1970** (arrowrule log: "measured kappa at the rule's coset = 1" 40 + 965 + 965). Further: 1–8 `δ = 1` cosets; ≥ 2 non-zero `Z_D` at 190 arrows; every coset of minimal `ℓ(d) − N_d` gives 0 at 26 arrows (13 + 13) and a zero coset ties with `D*` at the minimum at 12 more (E4); 480 of the `D*` have a same-colour inversion; at 1176 arrows some `δ = 1` coset has one (so Prop. 35.4(b)'s hypothesis fails there, E2); the coset of the stored arrow's leading braid has `κ = −1` at 118 arrows (as in sl_6 ω_3, "leading braid" is not the rule) | `R35_logs/arrows_D5_w5_p1.log` (5219 s), `arrowrule_D5_w5.log`; counts from `mirror/…/35_data/arrows_D5_w5_p1.json` |
| **P35.5** (leading states) | **HELD for all 76 of 76**: every leading-state idempotent built (Prop. 35.3 with push–pull candidates, push–pull × one dot for shifted pairs), idempotent 76/76, isomorphic to the stored complement 76/76 (`uv = c·g`, `c = ±1`); 28 shifted pairs, each with exactly one `δ = −1` coset and no `δ = +1` coset in either direction ("slot shift +1: #cosets a/b = 1/0" 28, "slot shift −1: 0/1" 28); `N` has off-diagonal entries in 15 types, control "`N` replaced by its diagonal" detected 15/15; unshifted slots: the first coset pair always works; `λ = ±1` | `R35_logs/lead_D5_w5.log` (2332 s) |
| **P35.6** (2-cycles, Rule 32.8) | complement types: **HELD 76/76** (certificate with identity components 76/76, kernel = R31's `D(T)` 76/76); control (n1) detected 76/76 (> 90 % ✓), (n3) detected 24/24 at the 24 types where it applies (✓); (n2) 0/24 (no prediction, vacuous as on sl_6 ω_3). Whole types with a complement neighbour, sample of 150: see the row below | `R35_logs/cycles_D5_w5_C.log` (1385 s) |
| P35.6, whole part (150 sampled whole types with a complement neighbour, seed 35 of the script) | **HELD 150/150** (certificate with identity components 150/150, kernel = R31's `D(T)` 150/150); control (n1) detected 149/149 where applicable, (n3) 134/134 (both > 90 % ✓); (n2) 61/134 (no prediction) | `R35_logs/cycles_D5_w5_W150.log` (2300 s) |

**So the blind test at D_5 ω_5 held in full: P35.1–P35.6, every clause, with the counts above.** (Battery finished
2026-12-03 13:07:23, `R35_logs/battery_D5_w5c.done`.) What "blind" covers is discussed in §8.1. Spot checks of
P35.4–P35.6 with my own code: §3.

## 5. Errors, ranked

**No mathematical error that changes a result was found.** Every computed claim I re-checked held. The errors are
in the bookkeeping of hypotheses and in wording.

* **E1 (most important) — (H3) is claimed but fails at complement summands.** §0 ("26's source states satisfy the
  hypothesis") and §3.1 ("(H3) … for the complement summands is checked in §3.2") versus §3.2 ("(H3) for these cosets was
  not recorded"). **My count: (H3) fails at every complement summand — 53 of 53 (sl_6 ω_3) and 38 of 38 (D_5 ω_5)**: each
  has at least one `δ = 0` coset `x → s_V` with a same-colour inversion, and at 12 of the 38 of D_5 ω_5 the only `δ = 0`
  coset has one (`R35_h3.py`, log `R35_logs/h3.log`).
  At those summands Theorem 35.2(b) does not deliver `a_V, b_V ≠ 0`; the non-vanishing is a computed input (it held
  everywhere). Remark (3) after the theorem and the sentence of §3.2 "equality is forced once (H1)–(H3) hold" must be
  corrected accordingly. The status of the idempotent formula is unchanged (theorem modulo (d′), with computed
  non-vanishing at complement summands).
* **E2 — Lemma 35.1(d) is vacuous and the spanning/basis clauses built on it are empty in the multi-coset case**
  (R37's pointer, confirmed, §2.5′): by 37 Lemma 37.6 only one coset of a pair of states is inversion-free. So Thm
  35.2(b)'s spanning (via (H3)) can apply only to a single `δ = 0` coset — never in the data; Prop. 35.4(b)'s "basis"
  only to a single `δ = 1` coset that is `D_0` (576 / 2246 and 794 / 1970 arrows); and **Prop. 35.4(c) "and such `D`
  exist"**, which needs (b), is proved only there. At the other 1670 / 1176 arrows the existence of a non-zero sandwich
  is computed (it held everywhere). The statements read as if they covered several cosets; they do not. (The spanning
  itself is **true by computation** at all 53 + 38 complement summands and at 120 sampled multi-coset arrows, §3.9.)
* **E3 — (H2) is incomplete**: the proof of 35.2(b) needs `P′_{s_V}` to have all summands in degree 0. True in the
  applications (source states), not stated.
* **E4 — "58 arrows where the shortest coset gives 0" (35 §5.1) is inaccurate.** In 35's own data
  (`35_data/arrows_A5_w3_p1.json`), at 22 arrows every `δ = 1` coset of minimal `ℓ(d) − N_d` gives 0, and at 36 arrows two
  cosets **tie** at the minimal `ℓ(d) − N_d`, one giving 0 and the other being `D*`; 22 + 36 = 58. So "the shortest
  `δ = 1` coset" is not well defined at 36 arrows, and "no ties" holds only among the **non-zero** cosets (which is how
  Rule SHORT is stated, so the rule itself is fine). The blind run has the same pattern: 26 + 12 = 38 arrows of D_5 ω_5.
* **E5 — overstatement in §0**: "exactly as for whole types … What is not read off the states is (i) the decomposition
  …, and (ii) in a few places whether a push–pull element is non-zero." The non-vanishing is computed at every
  complement summand where (H3) fails and at every arrow with more than one `δ = 1` coset (804 of 1970 in D_5 ω_5), and the
  choice of the coset (Rule SHORT) and the scalars are computed, not derived. "The same split–cross–merge form" is fair
  for the shape of the elements only (§8.2).
* **E6 — unstated standing facts** (expository): the balanced shift of a complement is the self-dual one (needed to
  apply (d′)); runs have length ≤ 3 (the stored `g_s`); the stored `g_U` lies in `(g_xAg_x)_0` (needed for Remark (1);
  true, checked here).
* **E7 — the explanation of "scalar 1"** through "klrw's first basis braid with non-zero sandwich" (35 §5.1) is not checked
  by any computation of the write-up; label it as an interpretation.
* **E8 — blind status** (§8.1): the git record shows the prediction file only from 2da77b5 (16:39:42), together
  with the outcomes of P35.1–P35.3; the write-up should say that for P35.1–P35.3 the order "prediction before run" rests
  on the logs' own time stamps and hash lines.
* **E9 — the evidence for Rule SHORT is narrower than "2246 of 2246" suggests** (task F, controls): at most arrows every
  non-zero coset gives `κ = 1`, so any choice works there. The rule's choice is tested only at arrows with a coset of
  `κ = −1` (20 in sl_6 ω_3; 126 in the blind D_5 ω_5 run) and its zero test only at the arrows where a minimal coset
  gives 0 (58; 38). 35 ran no control that could fail ("exact equality of operators" is not a control;
  `35_arrows_ctl.py` was not run). My control "Rule LONG" fails at exactly the 20 sl_6 arrows and at 4 of 6 sampled
  D_5 arrows (§3.4), so the rule is genuinely discriminated there — but the honest count is "20 + 58 decisive arrows in
  sl_6 ω_3, 126 + 38 in D_5 ω_5".

## 6. Repair list for the author (35 not edited by me)

1. 35 §0, §3.1, §3.2, §8 and Remark (3): state that (H3) **fails** at all 53 complement summands (sl_6 ω_3) and all 38
   (D_5 ω_5) and that the non-vanishing of `Φ_Dg_V`, `g_VΦ_{D′}` was computed there; correct "(H3) … checked in §3.2".
2. Theorem 35.2: add to (H2) "and `P′_{s_V}` has all its summands in degree 0"; state (b) as "if some `Φ_Dg_V ≠ 0` and
   `g_VΦ_{D′} ≠ 0`, then …", and drop (H3) for complement summands (by 37 Lemma 37.6 it can hold only when `x` and `s_V`
   share no summand other than `V` and the unique `δ = 0` coset is `D_0`; it never holds in the data).
3. Lemma 35.1(d): delete, or note that it is vacuous (at most one inversion-free coset, 37 Lemma 37.6). Prop. 35.4(b):
   "if there is a single `δ = 1` coset and it is `D_0`, then `Φ_D` spans"; (c): "such `D` exist in that case; otherwise
   computed"; give the counts (576 / 2246 and 794 / 1970 proved; 1670 / 1176 computed). If the spanning of several
   push–pulls is wanted, it needs a different argument (R35 §3.9 tests it by computation).
4. 35 §5.1: replace "at 58 (29 + 29) the shortest coset gives `Z = 0`" by "at 22 every shortest coset gives 0, at 36 a
   zero coset ties with `D*` at the minimal `ℓ(d) − N_d`"; say that ties among all `δ = 1` cosets occur (36 + 0 …) and
   that Rule SHORT is about non-zero cosets.
5. §1 / Theorem 35.2: state that `P′_V` (balanced) is the self-dual shift for complements (from (d′) and the
   `Ψ`-invariance of `b_V`), that runs have length ≤ 3, and that the stored `g_U ∈ (g_xAg_x)_0` (cite R35 §1).
6. §0: soften "exactly as for whole types" and "(ii) in a few places" (E5).
7. 35 §5.1: mark the "first basis braid" explanation of scalar 1 as an interpretation (E7).
8. §§0, 8 and the outcomes: P35.4–P35.6 are now decided (all held; R35 §4); §3.4's klrw sample is done by R35 §3.2
   (70/70 whole-summand complements; the 47 with complement summands not built in klrw); §7: `λ` confirmed by a second
   implementation (R35 §3.5) and `ba = λg_t` in klrw (R35 §3.8); the λ's with parameters confirmed (R35 §3.3).
9. Predictions section: add the git facts of R35 §8.1 (first commit 2da77b5 contains the outcomes of P35.1–P35.3).

## 7. What I verified independently, and what I could not check

**Independently (own code or klrw, no 35 code, no R32_lib):**
* The polynomial representation (relations incl. braid defects, parameters kept), the stored run idempotents, and that
  the stored complement idempotents lie in `g_xAg_x` (§1).
* (H1) at all source states, (H3) at all whole summands and its failure at all complement summands (§3.1, `h3.log`).
* Theorem 35.2's idempotent = stored idempotent: all complements of both cases by polynomial evaluation with
  separating tests (§3.1); **element level in klrw** for the 70 + 38 complements with only whole summands (§3.2).
* `λ_V` with parameters kept at all 382 + 291 whole summands and, with the full formula, on samples of 30 + 15 types:
  equal to 35's values (§3.3); Rule SHORT at 135 arrows of sl_6 ω_3 (incl. all 58 + 20 decisive ones) and 60 of
  D_5 ω_5 (§3.4); the D_6 ω_6 `λ` for three reduced words and `ba = λg_t` in klrw (§§3.5, 3.8); the spanning of several
  push–pulls (all 53 + 38 complement summands, 120 sampled arrows, §3.9); 37 Lemma 37.6 on the data (§2.5′); P35.5
  spot checks (shifted-pair cosets 28 + 15, unshifted leading states 10 + 10) and P35.6 spot checks (2 complement +
  2 whole types, a different certificate) (§§3.6–3.7).
* Every proof of 35 read line by line (§2); git facts for the blind status (§8.1).

**Confirmed with the author's scripts only:** the full P35.4 (1970 arrows), P35.5 (76 types), P35.6 (76 + 150 types)
at D_5 ω_5 (§4) — spot-checked with my code as above.

**Not checked:** the sl_6 ω_3 diagonal rule at the 117 + 150 types (35 §6.1) beyond reading the logs; the leading-state
idempotents with shifted pairs (Prop. 35.3 with dots) with my own code — only the coset structure of the shifted pairs and
the unshifted leading states (§3.6); the alternative-state search of 35 §7 (`--alt`); Lemma 35.5's assignment sums
(only its proof); the `split_multi` code path; anything at E_6 ω_1, sl_8 ω_4 or the other complements of D_6 ω_6; the
47 + 38 complements with a complement summand were not rebuilt in klrw (only in my polynomial representation).

**Rules.** I wrote only my own files (this report, `checks/R35_*.py`, `checks/R35_logs/`, `checks/R35_data/`, scratch
`R35_parts/`); the author's scripts were run from a mirror whose `35_data/` is mine, so nothing in `35_data/` or
`35_logs/` was written; the author's formula cache `35_parts/G_D5_w5_p1.pkl` was read, not written; no `.pyc` was
written (`PYTHONDONTWRITEBYTECODE=1`). Deviations to report: (i) besides `git log` and `git show --stat` I used two other
read-only git commands for task E, `git show 2da77b5:<path> | shasum` and `git diff --stat` / `git diff` between commits;
(ii) while the battery ran I ran short light jobs of my own beside it (self-test, the klrw element check, the D_6 λ,
coset counts; each seconds to minutes, < 0.5 GB); an attempt to start two queues at once was refused by the
permission system and not run; afterwards everything ran strictly one job at a time (chained queues); (iii) four of my
own spot-check runs crashed or were killed (test sets too small, memory > 3 GB); their logs are kept with renamed
names (`*_v1_crashed_*`, `*_killed_memory*`, `*_crashed_arrow_*`); no process of another agent was touched.

## 8. Blind status and wording (task E)

### 8.1 Is the D_5 ω_5 test verifiably blind?

* The prediction file `35_data/pred_D5_w5.txt` has SHA-256 `8819c9f0…dc61` today (checked 09:47 and in every log of my
  battery), mtime 2026-12-02 15:45:07, and it is identical to the scratch draft `35_parts/pred_draft.txt` except for the
  final "Recorded" line. `git show 2da77b5:…/pred_D5_w5.txt | shasum -a 256` gives the same hash, and `git log
  --diff-filter=A` shows that **2da77b5 (2026-12-02 16:39:42) is the first commit containing it**.
* **But 2da77b5 already contains the outcomes of P35.1–P35.3** (`decomp_D5_w5.log`, `idem_D5_w5_p1_ctl.log`,
  `idem_D5_w5_params.log`, `lamrule_D5_w5.log` and their data) and the beginning of the first arrows run. So **git does
  not prove that P35.1–P35.3 were recorded before their runs**; that rests on the author's own evidence: each log begins
  with the date and the hash printed by `35_blind.py` (`decomp` 15:45:20, `idem p1` 15:49:39, `idem params` 16:13:08,
  `lamrule` 16:26:32, all with hash `8819c9f0…`), the file mtimes (prediction 15:45:07, first D_5 data 15:49:39), and
  the absence of any front-35 D_5 file in the previous commit e5b750b (15:20:58; checked with `git show --stat`). This is
  consistent and I found nothing against it, but it is self-certified, not verifiable from git.
* The scripts used by the blind runs were committed in e5b750b (15:20:58), i.e. **before** the predictions; between
  e5b750b and 42ca49f the only change to any `35_*.py` is two lines in `35_arrows.py` (a periodic dump of partial
  results; no change of logic) — checked with `git diff`. So the blind runs used the code that existed when the
  predictions were written.
* **P35.4–P35.6 as completed by me are blind with respect to git**: predictions committed 12-02 16:39:42, my runs
  12-03 10:00–13:xx with the same hash in every log. The author had seen partial D_5 outcomes (200 arrows, 16 leading
  types) before the hand-back, but only after the commit, and the predictions were not changed.

### 8.2 Wording

* §0 "**exactly as for whole types**" and "**written from the states**": the *shape* of the elements is the
  split–cross–merge form (push–pulls, sandwiched by idempotents), so "the same form" is a fair description of the
  elements. It is not a fair description of what is *determined by the states*: for whole types (32) the arrow is the
  unique `δ = 1` push–pull with scalar 1 and the idempotent is `g_s`; for complements the idempotent needs (i) the
  decomposition of `P′_x` (a Gram-series computation over the stored families), (ii) a recursion, (iii) at complement
  summands a computed choice of cosets with non-zero sandwich ((H3) fails, E1), (iv) `λ_V` (closed form only for whole
  summands with pure splits); the arrows need a computed choice among up to 10 cosets (Rule SHORT, unproved) and
  computed vanishing of sandwiches. §0's own caveat "(ii) in a few places whether a push–pull element is non-zero"
  undercounts this: it is at every complement summand of the recursion (53 + 38) and at every arrow with ≥ 2 cosets.
* "`g_T` is canonical": justified (§2.2). "**explicit**": justified for the idempotents and the maps (given computed
  choices). "**no stored element is used**" (§§5–6): correct in substance — Rule SHORT's input file contains `κ`
  measured against the stored arrows, but the rule only reads whether `κ = 0`, i.e. whether `Z_D = 0`, which does not
  depend on the stored arrow.
* §0 "26's source states satisfy the hypothesis in both triple-colour cases": false for (H3) at complement summands
  (E1).
* 35 §5.1 "klrw's canonical arrow is 'the first basis braid … with non-zero sandwich', and the push–pull of that braid's
  coset reproduces it exactly": the write-up does not record which braid klrw used for each arrow, so this explanation
  is a plausible reading, not a checked statement (the next bullet even shows that the leading braid of the stored
  element is in another coset at 20 arrows). Mark as interpretation.
* §3.2 "By Remark (1) … equality is forced once (H1)–(H3) hold": (H3) does not hold at complement summands; equality is
  forced once (H1) holds and the sandwiches are non-zero.
* Multiplicities ≥ 2 in one degree (task F): the theorem and the proposition are stated honestly for multiplicity-free
  states (35.3: "no two slots with the same type in the same degree"); §0's "never other multiplicities" and §3.4's
  "`split_multi` untested" say so. Fine; but the title/summary "explicit idempotents for complement types" should say
  "at multiplicity-free states (all cases computed)".
