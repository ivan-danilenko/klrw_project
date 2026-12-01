# 29 — The missing projectives: a rule for every indecomposable projective of the block, and D_6 ω_6

## REVISION NOTES (after R29, the referee report `R29_referee.md`; fixer, 2026-12-01 from 10:00; changed text marked "[after R29]")

R29's verdict: no mathematical error in Lemma 29.1, Theorem 29.B, Prop. 29.3 or the D_6 ω_6 type list (correct and complete
as far as tested); the "every minuscule pair" theorems (25 Cor. 25.7, 30 Cor. 30.10) are unaffected by the cover finding;
errors of framing (E2), evidence (E3), assessment (E4) and statement (E6) in 29, and of wording in 26, 27, 30. **All of R29
§5 applied; nothing declined.** Where:
* **R29-1 / E2 (framing).** Every "given positivity and (S)" (§0, §4.1, §3, Lemma 29.1, Thm 29.B, soundness, §6, §8) now
  cites **30 Thm 30.1(d′) and Cor. 30.8(a),(b)** (no WebCB Thm 7.4); the 160 classes are canonical basis elements by **30 Thm
  30.1(c)** (§0, §6, §8 "Conjectured" struck); the literature paragraphs of §1 and §5 corrected (canonical basis for `T̃`: 30
  Thm 30.1; `Θ`: 30 Lemma 30.5(b),(c)); R29's projection test cited as the independent check.
* **R29-2 (Lemma 29.1).** New part (0), the shift bound (`g_T` has no term below `q^{−K}`); the sign is always `+`, and a
  certified residual certifies every extracted multiplicity (proof written out); the shift bound also used in (ii)'s proof.
* **R29-3 / E6 (Def. 29.2, Conj. 29.A).** The order defined in words: a strict partial order `≺` on blocks (componentwise in
  `Q⁺`), `◁` on labels (inside a block by the **plain** KR word `i_π`), admissible = any refinement; the code's order is one.
  29.A restated with quantifiers (all simply-laced `g`, minuscule `ω`, alphabet orders) and coefficients in `ℤ[q^{±1}]`
  (`ℕ`, palindromic: automatic). Equivalent form `(f-UT)`.
* **E4 / R29-6.** **Lemma 29.4 = R29's Lemma R29.1**, checked line by line and written out (§5): given 30 Thm 30.1, 29.A ⟺
  `(f-UT)_β` for all `β` (Lusztig's `B(∞)` and the letter-wise KR monomials only; the red strands add nothing). No error found;
  I made explicit three steps R29 leaves implicit (Ψ-invariance of `X_b` by linearity and Def. 30.0; in "only if", that
  `U(L)` lies in the block of `L`; uniqueness of the bijection) and added a per-label form (b) and the `ϱ`-invariance (d).
  §5 "What the literature gives": multiplicity-free `π` = Kleshchev–Ram's theorem (KR's ordering; modulo literature and the
  ordering identification); repeated roots **open**, with R29's reductions and the homogeneous-cuspidal / extremal-word route
  recorded as **not carried out** (no proof attempted, by instruction).
* **R29-4 / E3.** New §4.7′ (`checks/29_circ.py`): **158** (not R29's 155) of the 160 new classes were found as residuals of the
  leading state of exactly the label they are assigned to (r1: 141, r4: 4, shifted scan: 13) — there the test is partly
  circular; 2 genuine (32 929 from another alphabet order; 32 937 from another label of its block). Genuine evidence listed:
  sl_6 ω_3, D_5 ω_5, sl_7 ω_3, the 32 788 old D_6 ω_6 labels (13 013 with a repeated root), and the theorem at multiplicity-free
  labels (158 of the 160). Caveats added to §0, §4.7, §5, §8.
* **R29-5 (Thm 29.B).** "Failure is detected" replaced by "no false class is ever output; completeness by the count".
* **R29-7 (Prop. 29.3).** Hypotheses: 24 Prop. 24.1 + KIHRT Lemma 7.3 instead of "(F3)-as-used"; 30 Thm 30.1(d′) instead of
  "positivity"; R29's cyclotomic second proof (`p_0`) and the general form `Ae_{s_c} ≅ P′_c ⊕ Q`, `T^+ ⊗ Q = 0`, added; KIHRT's
  `T^+e_{s_c}` stays indecomposable.
* **R29-8 (§6 terms).** Status line and R29's independent confirmations added; the `h = 11 … 16` run was resumed in this round
  (Part A) and **finished** (14:49): **1 666 274 summands**, every check passed, P29.10 held in every part; the quantum-side
  check extended to `h ≤ 16` for 2337 types (agree 2337) — §6.1.
* **R29-9.** §6 "Without (S) …" struck.
* **R29-10.** STATUS rows — for the coordinator (STATUS not edited here).
* **Referee's independent checks** recorded in §8 (Status).
* **Other write-ups (R29 §6):** marked "[after R29]" edits in 26 (P-26.1–4), 27 (P-27.1), 30 (P-30.1) and the optional
  one-liner in 25; nothing in 28.

## RESUME NOTES (keep at the top; saved after every finished step)

**Fixer after R29 (2026-12-01, from 10:00):** repairing 29 (R29 §5) and 25–27, 30 (R29 §6). **Terms job RUNNING since
10:04:26** (the resume command below, verbatim, log `29_logs/thresh_D6_w6.log`, resumed from the level-10 checkpoint;
mine, alone among my jobs; front 31's jobs are not mine). Parts done: **Part B (29) done; Part C (marked edits in 25, 26,
27, 30; nothing in 28) done 10:22**; §6.1 (terms result) and the D_6 ω_6 row of 26 §12′ (totals) — to be entered when the
job ends. If this session stops before that: rerun the resume command below (it restarts from the last finished level's
checkpoint `29_data/terms_D6_w6.json.gz.partial.gz`).
**11:20** (after a network interruption of my session; the job was not affected): level 11 done at 11:05 (3630 s, ×4.3 of
level 10 although the exact pairs grew only ×1.43 — the CPU is shared with front 31's jobs); 103 465 terms, no negative
entry. At ×1.4 per level, levels 12–15 end ≈ 21:00 and **level 16 will probably not fit** in the 12 h watchdog limit
(22:04). Levels 0–15 determine all levels by 30 Cor. 30.10(d); level 16 is only the check `E_14 = E_16`. Plan: if the
watchdog stops the job in level 16, summarise levels ≤ 15 from the checkpoint with `checks/29_termsum.py` and record that
the check was not obtained (one resume for level 16 alone is allowed by the coordinator if nothing else heavy of mine runs).
**11:32** level 12 done (1608 s — faster again; 122 548 terms, no negative entry, 1.19 GB). At ×1.4–1.5 per level from here,
levels 13–16 need ≈ 4–5 h: level 16 should now fit (end ≈ 16:30). `checks/29_termsum.py [--schubert]` written and tested
on the checkpoint (levels ≤ 11: all checks pass; Schubert test 32/32 on the truncated levels).
**11:54** level 13 done (1320 s; 137 301 terms, no negative entry). **12:32** level 14 done (2312 s; 144 555 terms, no
negative entry). **14:13** level 15 done (6048 s; 147 102 terms) — everything is now determined: §6.1 written from the
level-15 checkpoint (1 666 274 summands; all checks pass; log `29_logs/termsum_D6_w6_levels0-15.log`); §0, §8, 26 §§10.3,
12′ updated. **14:49 the terms job FINISHED** (exit 0, 17 102 s, peak 1.26 GB): level 16 = level 14 type by type
(`E_14 = E_16`), cover `3` at `h = 16`; final file `29_data/terms_D6_w6.json.gz`. 14:50 `29_termsum.py --schubert` on it (log
`termsum_D6_w6_final.log`): all checks pass. 14:50–14:52 `29_qcheck.py` (R29's quantum-side check, output redirected;
`22_watch.py`, 140 s, 1.97 GB): agree 2337 / 2337 types at `h ≤ 16`. §6.1 complete; nothing pending.
**FINISHED 2026-12-01 ≈ 14:55: Parts A, B, C done; nothing of mine is running** (front 31's jobs are not mine).

**State at the end (2026-12-01 ≈ 01:15):** D_6 ω_6 family complete and certified (32 948, §§4, 6); Conjecture 29.A computed
in four cases (§§2.1, 4.7, 4.8); the D_6 ω_6 cover state is not whole and the cup's cover is type 32 805 (§4.9); D_6 ω_6
terms with that cover for `h ≤ 10` (§6). Nothing of mine runs. **To continue the terms:** `cd proofs/checks; python3 22_watch.py --mem-gb 8 --timeout 43200 --log
29_logs/thresh_D6_w6.log -- python3 29_thresh.py D6_w6 --family 29_data/types_D6_w6.json.gz --cover 32805 --hmax 16 --threads 4
--out 29_data/terms_D6_w6.json.gz --resume` (alone; checkpoint per level at `….partial.gz`, now at `h = 10`; levels cost
×1.3–1.5 each, §6). **The `--cover 32805` is essential** (§4.9).

Chronology (all jobs mine, one heavy job at a time, under `22_watch.py`; `26_*` files read and run only):
* 19:22 start; read README_FOR_PROVERS, RELAUNCH, 26 §§0, 1, 3, 7.1, 10, 12′, R26 G3, R26b §§6–7, 27 §5, R27 §§0–1.
  Other agent's job seen: `26_fibre.py A5_w3` (≈ 5.7 GB) — not touched.
* 19:22–19:34 job 1: `26_canon_fast.py D6_w6 --left` (outputs in `29_data`): identical to 26's file; 38 leftovers, all
  `d = 2` (§3).
* 19:36–19:46 literature (sub-agent, §1). ≈ 19:47 predictions P29.1–3 (§2). 19:49–19:53 `29_tri.py` on sl_6 ω_3, D_5 ω_5:
  V2 unit-triangular, V1 not integral, P29.3 failed (§2.1). Later: reversed / random orders also unit-triangular.
* 19:55–20:22 D_6 ω_6 `[q^0]` rounds with leading states: r1 +141, r2 +0, r3 (24 alphabet orders) +1 → 32 930 (§§4.1–4.3).
* 20:22–21:17 `29_shift.py` (level algorithm, Lemma 29.1) written, validated on sl_6 ω_3 (8 removed classes recovered
  exactly, §4.4), sped up (cached series factors, numpy column cache, screen); stopped attempts kept as
  `29_logs/shift_D6_w6_{sample_v1_stopped_slow,v1_stopped_mem,v2_stopped_slow,v3_stopped_mem}.log`.
* 21:17–23:17 shifted scans v4 (+8), r4 `[q^0]` pass (+4), r5 tail (+0), r6 middle (+6) → **32 948 at 23:17** (§4.5′);
  further speed-ups of `29_fam.py` (integral / Laurent parts separately, vectorised series), each re-validated.
* 20:58 coordinator's note on front 27: read 27 §§10–11; my labels' blocks = Lusztig's labels in both known cases (§2.1);
  27's code not run on D_6 ω_6 (estimate §7).
* 23:19 `29_cert.py` (160 new classes, (F1) to degree 2: 0 failures); 23:27 `29_f4.py` ((F1) to degree 1, (F4): hold) (§6).
* 23:28–23:36 and 01:08–01:27 terms levels 1–8 with cover 17 033 — **wrong cover, withdrawn** (§4.9; logs and data renamed
  `…WRONGCOVER…`).
* 23:36–01:05 `29_tri2.py D6_w6`: **P29.9 holds (32 948/32 948)**; labels of the 160 (§4.7).
* 01:06–01:07 `29_tri2.py A6_w3`: **P29.8 holds (7914/7914)** (§4.8).
* 01:25 found: the cover state is not whole (D_6 ω_6, E_6 ω_1, sl_8 ω_4); the cup's cover is 32 805 (§4.9). P29.10 recorded.
* 01:28–02:11 corrected terms (cover 32 805), levels 1–10: no negative coefficient, cover column = `P(OGr(6,12))` so far;
  **stopped by me at the level-10 checkpoint** (levels 11–16: 3–6 h more). Resume command in §6 and at the top.
* **02:12 finished; nothing of mine is running.**

## 0. Summary

* **D_6 ω_6: the 160 missing types were found and certified (~~given positivity and (S), like 26's complements~~
  [after R29] positivity and self-duality are theorems: 30 Thm 30.1(d′), Cor. 30.8(a),(b) — no hypothesis left beyond 30's
  literature; by 30 Thm 30.1(c) the certified classes *are* Lusztig's canonical basis elements of `𝕍_0`; independent
  quantum-side check of 2337 of them, 54 of the 160, in R29 §1.4).** The
  family now has **32 948 = Webster's count** classes: 22 764 whole-state classes, 10 166 integral complements (26's 10 024
  + 142 new) and 18 classes with Laurent coefficients (new). **(F1) to degree 1 and (F4) hold for all 32 948**
  (`[q^{<0}]C′ = 0`, `[q^0]C′ = I`, 715 130 arrows, connected). Type list: `checks/29_data/types_D6_w6.json.gz`. (§§3, 4, 6)
* **New fact: the D_6 ω_6 cover state `W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` is not whole** (`[q^0]G = 2`): `Ae_{s_c} =
  P′_{17033} ⊕ P′_{32805}`, and **the projective cover of the cup is the new complement type 32 805** (label `(ν, 0, ∅)`,
  Lusztig's `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; Prop. 29.3), not the whole class 17 033 that 26's code (and my first terms run)
  took as cover. 26's (F3) "`g_c = e_{s_c}`" and the wholeness remark after Prop. 26.13(a) fail here (§4.9); the cover
  state is not whole for E_6 ω_1 and sl_8 ω_4 either. **Terms with the right cover, `h ≤ 10`:** `1, 124, 677, 1877, 4472,
  9069, 17 080, 28 878, 44 410, 62 490, 82 639`, no negative coefficient, one parity per type, cover column = `P(OGr(6,12))(t²)`
  so far; levels 11–16 not computed (3–6 h; resume command at the top). 26's D_6 ω_6 terms run used the wrong cover (§6).
  [after R29, Part A] **All levels now (§6.1): `h = 0 … 15` computed, `16 … 30` by the palindromic symmetry (30 Cor.
  30.10(d)): `1, 124, 677, 1877, 4472, 9069, 17 080, 28 878, 44 410, 62 490, 82 639, 103 465, 122 548, 137 301, 144 555,
  147 102, 144 555, …, 124, 1` — 1 666 274 summands**; no negative coefficient, one parity per type, every type occurs,
  cover column `= P(OGr(6,12))(t²)` at every level, `E_14 = E_16` type by type, Schubert types 32/32; the quantum side
  agrees type by type for the 2337 types it reaches, all `h ≤ 16`.
* **Why 26's completion stalled:** its candidates (≤ 2 H_loc defects, `G_ss` free of negative degrees) are too small a set —
  the 38 leftovers all have `d = 2` and can see at most 76 of the 160 (§3). Of the 160, **146 have a leading state with no
  shifted summand that simply was not a candidate**; **14 occur alone only in states where known types sit in non-zero
  degrees** (shifted summands), which Algorithm 26.9 excludes by design and the level algorithm of §4.4 handles (§§4.3, 4.7).
* **The rule.** Labels `(γ, γ′, π)` (weights `λ = ω − γ`, `λ′ = ω* − γ′`, Kostant partition `π` of `λ + λ′`); leading state
  `s = [KR word of π, repeated root blocks letter-wise divided] · W_ω · [path to λ] · W_{ω*} · [path to λ′]`; **Conjecture
  29.A: `[P′_s] = b_{U} + Σ_{earlier labels} c b`, `c ∈ ℕ[q^{±1}]`, label ↦ `U` bijective.** Theorem 29.B: given 29.A (and
  ~~positivity, (S)~~ [after R29] nothing else: positivity and self-duality are 30 Thm 30.1(d′)) the classes follow by descending induction from Gram series alone; without 29.A the procedure is still
  sound (every output certified, Lemma 29.1) and completeness is checked by Webster's count. **29.A is computed for every
  label in four cases: sl_6 ω_3 and D_5 ω_5 (three alphabet orders), sl_7 ω_3 (7914) and D_6 ω_6 (32 948)**; in the first
  two the block `(λ, λ′)` of every label equals Lusztig's label of the canonical-basis element (front 27's data). ~~It is
  proved nowhere; the literature gives the `U(n⁻)` part only with multiplicity `∏[m]!` (KR) and no canonical-basis
  statement for `T̃` (§§1, 5).~~ [after R29] **Lemma 29.4 (R29's Lemma R29.1, checked here): given 30 Thm 30.1, 29.A is
  equivalent to a unit-triangularity statement `(f-UT)` for Lusztig's `B(∞)` and the letter-wise KR monomials alone — the
  red strands add nothing (and the block = Lusztig's label is forced).** For multiplicity-free `π` (KR's ordering) this is
  Kleshchev–Ram's theorem, so 29.A holds at those labels (modulo literature); for repeated roots it is **open** (a route
  via homogeneous cuspidal modules and extremal words exists, not carried out; §5). **The D_6 ω_6 test is partly circular
  at 158 of the 160 new labels** (their classes were extracted from exactly those leading states; §4.7′).
* **The brief's rule, as stated, fails in one point:** the "divided power of the root block" is not a projective summand
  of the KR state projective in general (`m_s/κ′` is not integral for 29 / 74 labels, §2.1); letter-wise division works.
  Root-block division makes no complement type whole (0 cases).
* The 160: 146 of them have a leading state with no shifted summand that lay outside 26's ≤ 2-defect candidates; 14 need
  the shifted recipe; 151 have multiplicity-free `π`, 7 have `π = ∅`; they are not otherwise special (§4.7).
* Predictions: P29.2, P29.8, P29.9 held; P29.10 (terms with the right cover) held for `h ≤ 10` [after R29: **held in every
  part**, all levels, §6.1; P29.9 "held" is partly circular at 158 of the 160 new labels, §4.7′]; P29.1, P29.3, P29.4
  failed; P29.7 partly; P29.6 (stated with the wrong cover in mind) superseded by P29.10;
  see §8.

## 1. Literature: what is actually known (read by a sub-agent from the arXiv TeX sources, ≈ 19:36–19:46; numbering of the arXiv versions named)

* **[lit: Kleshchev–Ram, arXiv 0909.1984v1, Thm 7.2(ii), Lemma 6.2, Prop 8.4]** For the KLR algebra (no red strands),
  every word order on `I` gives good Lyndon words `l(β)`, one per positive root (Lemma 5.7 = Leclerc Prop 18); for a
  Kostant partition `π` the word `i_π := l(β_1)…l(β_k)` with `l(β_1) ≥ … ≥ l(β_k)` (non-increasing, repeats grouped) is the
  **lexicographically largest word of `L(π)`**, and `qdim e(i_π)L(π) = κ_{i_π} = ∏_k κ_{l(β_k)}^{n_k}[n_k]!` (graded quantum
  factorials over the repeated roots); in types A, D, E with the natural order `κ_{l(β)} = 1` (except 12 roots of E_8).
  Leclerc's recursion `l(β) = max_lex{ l(β_1)l(β_2) : β = β_1 + β_2, l(β_1) < l(β_2) }` is **[lit: Leclerc, math/0209133v3,
  Prop. 25]**. KR say nothing about projective covers or monomials with leading coefficient one.
* **[lit: Brundan–Kleshchev–McNamara, 1210.6900v4]** Root modules `Δ(α)` (Thm 3.3, `END = k[x]`), divided powers
  `Δ(α^m) := Δ(α)^{∘m}e_m` with `END(Δ(α)^{∘m}) ≅ NH_m` and `Δ(α)^{∘m} ≅ [m]!Δ(α^m)` (Lemma 3.10), standard modules,
  BGG reciprocity (Cor 3.14), `b_λ = [P(λ)]` (§4.2). **No statement that `P(π)` is a multiplicity-one summand of an
  induced divided-power projective or of `Re(i)`.** (The brief's "root-block divided power" is BKM's construction for the
  *standard* modules, not for projectives.)
* **[lit: Reineke, math/0104284 ("Quivers, desingularizations and canonical bases"), Thm 2.2, Props 5.3, 5.4]** For any
  Dynkin quiver and any directed partition of `R⁺`, every orbit `O_M` has a word with **letter-wise** divided powers
  (`ω_1 … ω_s`, `ω_t` the vertices of the support of the `t`-th part ordered compatibly with the arrows, exponents the
  dimension vector of that part of `M`) whose flag map is a resolution of `Ō_M`, an isomorphism over `O_M`; hence (Prop 5.4)
  the monomial is **`b_M + Σ_{O_N ⊂ ∂O_M} c_N b_N`, `c_N ∈ ℕ[v, v^{−1}]`** — unit leading coefficient, triangular in the
  degeneration order. (Lusztig JAMS 1990 §7 not read; cited for the same by Deng–Du.)
* **[lit: Webster, 1309.3796v3, Prop 4.39, Cor 5.23]** `K_0(T̃^λ) ≅ U^{−} ⊗ V_λ` (U^- the leftmost factor) and `T̃^λ` is
  standardly stratified (standard modules indexed by Stendhal triples / root functions, partial order: black strands
  moving left and reds moving right are "higher"; a partial order when all `λ_i` are minuscule, §8.1); the left block
  carries the full KLR algebra. **No canonical-basis statement for `T̃`** — neither there nor in 1209.0051 (Thm 8.7 /
  Cor 8.10 are cyclotomic) nor in Bao–Wang (Thm 2.12, integrable modules). Lusztig's 27.3: `Θ ∈ U^- ⊗ U^+` (via Bao–Wang
  Remark 2.1), so the corrections of `b ◇ b′` lower the first factor and raise the second (inferred; 27.3.1 not read).
  [after R29] **Superseded:** the canonical-basis statement for `T̃` is now **30 Thm 30.1** (refereed R30, R30b): the
  classes of the self-dual indecomposable projectives are Lusztig's canonical basis `B_0` of `𝕍_0` (part (c); positivity
  and self-duality, part (d′), without WebCB Thm 7.4); the form of `Θ` and the triangularity of `Ψ` are **30 Lemma
  30.5(b), (c)** (proved there).
* **Consequence for the brief's rule (i).** With the red strands, the brief's leading state is an extrapolation with no
  source; for the `U(n⁻)` factor, KR give the highest word and its multiplicity `∏[n_k]!` — **not 1 when a root repeats**,
  so the KR word alone is not a multiplicity-one leading state; Reineke gives multiplicity-one monomials, but with
  letter-wise divided powers and a different (quiver-adapted) word.
  [after R29] "With the red strands … no source" is superseded by Lemma 29.4 (§5): given 30 Thm 30.1, the red strands
  contribute nothing — 29.A is equivalent to the statement `(f-UT)` about `f` alone.

## 2. Predictions for step 2, recorded 2026-11-30 ≈ 19:47 (before the first run of the leading-state test, 19:49:32)

Setting. Labels `(γ, γ′, π)` as in `29_lib.py` (`λ = ω − γ`, `λ′ = ω* − γ′`, `π ⊢ β = ν − γ − γ′`). Leading state
`s(γ, γ′, π) = a(π) · W_ω · b(γ) · W_{ω*} · c(γ′)`, `b`, `c` fixed reduced minuscule paths (the lexicographically first),
`a(π)` one of
* **V1 (KR, divided):** `a = i_π` (KR word, natural order `1 < 2 < … < n` of 26's colour numbering), and the *leading vector*
  `x = m_s / κ′`, `κ′ := κ_{i_π}/F_{a}` (`κ_{i_π} = ∏[n_k]!` by KR, `F_a` the run factorials of `a`) — the `K_0` class a
  root-block divided-power idempotent would have *if* `Ae_s ≅ (Ag)^{⊕κ′}`;
* **V2 (KR, letter-wise):** `a` = `i_π` with each repeated root block `l(β)^m` replaced by `l(β)_1^m l(β)_2^m …` (each letter
  repeated `m` times, a run), `x = m_s`.
Order: blocks by `(ht γ′, γ′, ht γ, γ)` increasing (= higher blocks first), inside a block `i_π` lexicographically
decreasing. Test against the stored complete families (`26_data/canonfast_{A5_w3,D5_w5}.json.gz`), decomposing `x` exactly
(`c = C′^{−1}⟨b, x⟩`, the family being complete): *unit-triangularity* = processing labels in the order above, each `x`
contains exactly one class not used before, with coefficient exactly 1, and every other class with a non-zero coefficient
is already used.

* **P29.1 (V1).** For sl_6 ω_3 (1120 labels) and D_5 ω_5 (1630): `x` is integral (divisibility by `κ′`) and unit-triangular
  for **every** label; the labels ↔ stored classes bijectively. Confidence ~45 % (the block triangularity rests on the
  unproved canonical-basis picture for `T̃`; divisibility by `κ′` has no source).
* **P29.2 (V2).** Same for V2. Confidence ~35 %.
* **P29.3.** If unit-triangularity holds, the leading states of the 117 / 76 complement types have `G_ss` with a negative
  power of `q` in a majority of cases (i.e. the shifted summands are what Algorithm 26.9 excludes). Confidence ~60 %.

### 2.1 OUTCOMES (19:49–19:53; `checks/29_tri.py`, logs `checks/29_logs/tri_{A5_w3,D5_w5}_{V1,V2}.log`, data `29_data/tri_*.json.gz`)

Method [computed, exact over ℤ; no KLRW product]: Gram series of Lemma 26.1 by 26's C kernel; stored family (`canonfast`)
`C′` to degree 12 (checks: `[q^0]C′ = I`, symmetric — both exact); `g_T = ⟨b_T, x⟩` for every label from degree `−8`
(the lowest exponent of any (family state, leading state) pair is `−3` in both cases); `c = C′^{−1}g` by the recursion
`c_e = g_e − Σ_{k≥1} C′_k c_{e−k}`, degrees `−8 … 4`; the family is complete (Webster's count), so `c` is the exact
multiplicity vector of `x` (no unknown part). Unit-triangularity as defined in §2.

| case | variant | labels unit-triangular | label ↔ class bijection | `x` integral (palindromic, ≥ 0) | labels whose `x` has a shifted summand | support of `x` (max / mean classes) |
|---|---|---|---|---|---|---|
| sl_6 ω_3 | V1 | **1120 / 1120** | yes, 1120 | **no: 29 labels** (`m_s` not divisible by `κ′`) | 284 | 16 / 4.3 |
| sl_6 ω_3 | V2 | **1120 / 1120** | yes, 1120 | **yes, all** | 260 | 16 / 4.2 |
| D_5 ω_5 | V1 | **1630 / 1630** | yes, 1630 | **no: 74 labels** | 522 | 28 / 6.1 |
| D_5 ω_5 | V2 | **1630 / 1630** | yes, 1630 | **yes, all** | 459 | 28 / 5.9 |

* **P29.2 (V2) HOLDS** in both cases: for every label `(γ, γ′, π)` the leading state `s` (KR word with letter-wise divided
  repeated root blocks, then `W_ω`, a reduced path to `λ`, `W_{ω*}`, a reduced path to `λ′`) satisfies
  `m_s = b_{U(label)} + Σ c_T b_T`, `c_T ∈ ℕ[q^{±1}]` palindromic, every `T` with a non-zero `c_T` belonging to a label
  processed earlier (higher block, or same block and lexicographically larger KR word); label ↦ `U(label)` is a bijection
  onto the stored family.
* **P29.1 (V1) FAILS as stated** (divisibility): the new class always occurs in `m_s` with coefficient exactly
  `κ′ = κ_{i_π}/F` (consistent with KR Thm 7.2), and every other class is earlier — so the *multiplicity* part of the rule
  holds — but `m_s/κ′` is not an integral combination for 29 (sl_6 ω_3) / 74 (D_5 ω_5) labels: some earlier class occurs in
  `m_s` with a coefficient not divisible by `κ′` (e.g. `c = 1` where `κ′ = [2]`, giving the series `q − q³ + …`). So **a
  root-block divided-power idempotent `g` with `Ae_s ≅ (Ag)^{⊕κ′}` does not exist** for these labels: the brief's
  "divided power of the root block" is not a projective summand of the KR state projective in general. (BKM's divided powers
  are for the standard modules, §1.) The two variants give **the same label ↔ class map** (1120/1120, 1630/1630).
* **P29.3 FAILS:** the leading states of complement types are mostly *unshifted*: 8 of 117 (sl_6 ω_3) and 15 of 76
  (D_5 ω_5) have a shifted summand. Shifts are common for whole types instead (252 / 444).
* Labels of the complement types (V2 map): sl_6 ω_3 — 89 with `π` multiplicity-free, 27 with a repeated root, **1 with
  `π = ∅`** (`β = 0`: a complement with no `U(n⁻)` strands at all, so non-monomiality is not an f-phenomenon only);
  D_5 ω_5 — 58 multiplicity-free, 18 with a repeated root.
* **(iii) Root-block divided powers — do they make more types "whole"?** A leading vector equal to a single class exactly:
  sl_6 ω_3 V1 (KR word, root-block division in `K_0`) 163 / V2 (letter-wise) 171 of 1120 labels (repeated-root labels:
  19 / 27 of 177); D_5 ω_5 V1 128 / V2 149 of 1630 (repeated-root labels: 17 / 38 of 353). **In no case is that class a
  complement type** (0 in all four runs): root-block division (where it is even integral) produces only types that are
  already whole-state classes, and letter-wise division does slightly better. So (iii) does not reduce the complement
  problem. (Leading vectors equal to one class are *not* the same as whole states: most whole types have a non-whole
  leading state, and conversely.)
* **Comparison with front 27's canonical basis** (27 §10, computed from the quantum group alone, no KLRW input; read-only
  use of `27_data/cb_{A5_w3,D5_w5}.json.gz`, `cb_bij26_*.json`; my script `checks/29_cmp27.py`, run 21:00). 27 found that 26's
  family *is* Lusztig's canonical basis `B` of `𝕍_0` element by element in both cases; my tests above were against 26's
  family, so **my leading-state classes are 27's canonical basis elements** (vector equality, transitively). New
  information: each element of `B` carries Lusztig's label, its leading pure tensor `b ⊗ v_λ ⊗ v′_{λ′}` (27's `elabels`).
  **For every label of the rule, the block `(λ, λ′) = (ω − γ, ω* − γ′)` and `β` of my label equal 27's `(λ, λ′)` and `β` of
  the element** — sl_6 ω_3: 1120/1120 (natural and reversed order), D_5 ω_5: 1630/1630 (natural, reversed, `(3,1,5,2,4)`)
  [computed]. So the block part of the rule is exactly Lusztig's tensor-product labelling [after R29: forced, given 29.A —
  Lemma 29.4(c)]. (The `U(n⁻)` part `π` was not
  compared: 27 indexes `B(∞)_β` by its own extraction order, not by Kostant partitions.)
* What the test proves: nothing beyond the two cases (it is a finite computation using the stored families, which are
  themselves certified by explicit idempotents, 26 §§8.2, 9). It does show that **in these two cases the stored family
  could have been computed from the leading states alone** by the triangular recipe (§4), without any candidate search.

## 3. The 38 leftover candidates of the D_6 ω_6 completion [computed: D_6 ω_6, `26_canon_fast.py --left`, log `checks/29_logs/canonfast_D6_w6_left.log`]

Job 1 (19:22–19:34, 691 s, peak 1.03 GB, exit 0) reproduced round 3's run exactly: the class file
`29_data/canonfast_D6_w6_rerun.json.gz` is **identical** (as parsed JSON) to the stored `26_data/canonfast_D6_w6.json.gz`
(22 764 + 10 024 = 32 788; "DIFFERENT"; 38 active candidates left). The leftover list is `29_data/canonfast_D6_w6_left.json`.

**All 38 leftovers have `d(s) = 2` at the end** (none negative). By Lemma 26.8 (positivity + (S) [after R29: both 30 Thm 30.1(d′)]) `d(s) = Σ_{U∉𝒦} c_U²`
with `c_U ∈ ℕ`, so each leftover contains **exactly two unknown types, each once, in degree 0**. Columns: `[q^0]G_ss`; `d`
after the whole classes; `d` at the end; number of whole / new (complement) classes found as degree-0 summands.

| # | state | `[q^0]G_ss` | `d` after whole | `d` final | whole summands | new summands |
|---|---|---|---|---|---|---|
| 1 | `1 2 3 2 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 2 | `1 3 2 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 3 | `1 3 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3 2` | 4 | 2 | 2 | 2 | 0 |
| 4 | `2 1 2 3 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 5 | `2 3 2 1 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 6 | `3 2 1 2 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 7 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 3 4 5 6` | 7 | 2 | 2 | 5 | 0 |
| 8 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 4 3 5 6` | 4 | 2 | 2 | 2 | 0 |
| 9 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 5 4 3 6` | 10 | 3 | 2 | 7 | 1 |
| 10 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 6 4 3 5` | 9 | 3 | 2 | 6 | 1 |
| 11 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 3 5 4 6` | 7 | 2 | 2 | 5 | 0 |
| 12 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 3 6 4 5` | 17 | 3 | 2 | 14 | 1 |
| 13 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 5 6 4 3` | 9 | 3 | 2 | 6 | 1 |
| 14 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 3 5 4 6` | 5 | 2 | 2 | 3 | 0 |
| 15 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 3 6 4 5` | 8 | 2 | 2 | 6 | 0 |
| 16 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 17 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 3 5 4 6` | 13 | 3 | 2 | 10 | 1 |
| 18 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 3 6 4 5` | 9 | 2 | 2 | 7 | 0 |
| 19 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 5 6 4 3` | 10 | 3 | 2 | 7 | 1 |
| 20 | `3 2 4 5 6 W6 4 3 2 1 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 21 | `3 4 5 6 W6 4 3 2 1 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 22 | `3 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3 2 1` | 4 | 2 | 2 | 2 | 0 |
| 23 | `3 4 5 6 W6 4 3 6 W6 4 5 6 4 3 2 1 2` | 4 | 2 | 2 | 2 | 0 |
| 24 | `4 3 2 1 2 3 4 5 6 W6 4 3 6 W6 4 5 6` | 4 | 2 | 2 | 2 | 0 |
| 25 | `5 4 3 2 1 2 3 4 5 6 W6 4 3 6 W6 4 6` | 4 | 2 | 2 | 2 | 0 |
| 26 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 3 4 5 6` | 16 | 3 | 2 | 13 | 1 |
| 27 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 4 3 5 6` | 8 | 2 | 2 | 6 | 0 |
| 28 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 5 4 3 6` | 9 | 2 | 2 | 7 | 0 |
| 29 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 6 4 3 5` | 17 | 3 | 2 | 14 | 1 |
| 30 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 3 5 4 6` | 11 | 3 | 2 | 8 | 1 |
| 31 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 3 6 4 5` | 16 | 3 | 2 | 13 | 1 |
| 32 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 5 6 4 3` | 7 | 2 | 2 | 5 | 0 |
| 33 | `5 6 W6 4 3 6 W6 4 5 6 4 3 2 1 2 3 4` | 4 | 2 | 2 | 2 | 0 |
| 34 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 3 4 5 6` | 11 | 3 | 2 | 8 | 1 |
| 35 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 4 3 5 6` | 5 | 2 | 2 | 3 | 0 |
| 36 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 3 5 4 6` | 13 | 3 | 2 | 10 | 1 |
| 37 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 6 4 3 5` | 7 | 2 | 2 | 5 | 0 |
| 38 | `6 W6 4 3 6 W6 4 5 6 4 3 2 1 2 3 4 5` | 4 | 2 | 2 | 2 | 0 |

(The order is the script's: by `d` final, then state.) **Consequence [proved, given Lemma 26.8's hypotheses]:** the
leftovers contain at most `2 · 38 = 76` distinct unknown types, fewer than the 160 missing; so **at least 84 missing types
occur in degree 0 of no candidate of the ≤ 2-defect, `G_ss ≥ 0` set** — the candidate set is too small, independently of
how the leftovers are split. (Pairings among leftovers: §4.1 — they do not separate their unknown summands.) Pattern visible by eye: every leftover has the segment between the reds in `{4 3 6, 4 3 2 6, 4 4 3 2 6, 4 5 4 3 2 6,
4 3 2 1 6, 4 3 2 1 2 6, 4 3 2 1 4 3 2 6, 4 3 2 1 5 4 3 2 6}` and (in 34 of 38) the segment right of `W6` ending in a
permutation of `{3, 4, 5, 6}` with `4` twice.

## 4. D_6 ω_6: completion by leading states

**Honest timing.** No prediction was recorded before the first two D_6 ω_6 runs (§4.1, 19:55 and 19:58; an omission). The
predictions P29.4–P29.6 below were recorded at ≈ 20:05, when run r3 (§4.3) had just been started; none of its output had been
read (its first attempt was stopped by me at 20:07 for memory — `29_logs/complete_D6_w6_r3_v1_stopped_mem.log`, no result —
and restarted with the candidates in blocks).

### 4.1 Rounds r1, r2 [computed: D_6 ω_6, `checks/29_complete.py`, logs `29_logs/complete_D6_w6_r{1,2}.log`, data `29_data/complete_D6_w6_r{1,2}.json.gz`]

Certificate (the same as Algorithm 26.9, i.e. ~~**given positivity and (S)**~~ [after R29] unconditional: positivity and self-duality are 30 Thm 30.1(d′), Cor. 30.8; Lemma 26.8): for a candidate `s` with `G_ss` free of
negative degrees, `m_s = Σ_T c_T b_T` with `c_T ∈ ℕ` and `[q^0]G_ss = Σ c_T²`; `d(s) = [q^0]G_ss − Σ_{T known}([q^0]⟨b_T, m_s⟩)²`;
`d(s) = 1` ⇒ the residual is the class of a new type. Candidates: the **V2 leading states** of all 32 948 labels
(natural order), of which only **5 477 have `G_ss` free of negative degrees** (lowest exponents of `G_ss`: `0`: 5477, `−2`: 12 388,
`−4`: 8825, `−6`: 3970, `−8`: 1597, `−10`: 482, `−12`: 153, `−14`: 49, `−16`: 7). Only 3 of the 32 948 leading states are
states of 26's family (all three complement sources).

* r1 (family = 26's 32 788 classes; 80 M exact pair tests, 110 s, 1.7 GB): after the family, **134 leading states have
  `d = 1`, 15 have `d = 2`**, 5328 have `d = 0`. The loop adds **141 new classes → 32 929**; 8 candidates left, all `d = 2`.
* r2 (family = r1's 32 929; candidates = the leading states + round 3's 38 leftovers): 10 of the 38 leftovers now have
  `d = 0`, 28 still `d = 2`; with r1's 8: **36 candidates, all `d = 2`; nothing new; 19 types missing.**
* **The residual graph** (`checks/29_resgraph.py`, log `29_logs/resgraph_D6_w6_r2.log`): `[q^0]⟨r_s, r_t⟩` = number of shared
  unknown types. The 36 residuals fall into: 6 groups of 5 with pairwise value 2 (same unknown pair) and value 1 between
  groups — six pairs pairwise sharing one type, i.e. a **star**: `X + Y_1, …, X + Y_6` (7 unknown types); and four isolated
  pairs (`{0, 22}`, `{1, 21}`, `{30}`, `{35}`; 8 unknown types). All components are bipartite, so **no `ℤ`-combination of these
  residuals isolates a single type** at `q^0`; 15 of the 19 missing types are visible, 4 not at all.

### 4.2 Predictions P29.4–P29.6, recorded ≈ 20:05 (r3 started, output not read)

* **P29.4** r3 (candidates: V2 leading states for 24 alphabet orders — the natural one, its reverse, 22 random, seed 1 —
  keeping the 58 236 distinct states with `G_ss` free of negative degrees, + r2's 36 leftovers) reaches **32 948**.
  Confidence ~35 % (the star suggests that some of the 19 occur only in shifted leading states).
* **P29.5** Whatever the count, every new class `b` satisfies `⟨b, b⟩ ∈ 1 + qℕ[[q]]` and `⟨b, b_T⟩ ∈ qℕ[[q]]` for every other
  type to the degree checked ((F1)); confidence ~90 % (it is implied by the certificate if (S) holds).
* **P29.6** If 32 948 is reached: the terms run (26_thresh method) gives non-negative coefficients at every level, one parity
  per type, the cover's polynomial `1,1,1,2,2,3,3,3,3,3,3,2,2,1,1,1` at `t^0, t^2, …, t^30`
  (P26.4(iv)), and exactly one summand at `h = 0` and at `h = 30`. Confidence ~75 %.
  (The cover's polynomial is `∏_{i=1}^{5}(1 + t^{2i})`, i.e. the coefficients just listed at `t^0, t^2, …, t^30`.)

### 4.3 Round r3 — OUTCOME of P29.4 [computed: `29_logs/complete_D6_w6_r3.log`, data `29_data/complete_D6_w6_r3.json.gz`, candidates `29_data/extra_D6_w6_r3.json` from `checks/29_leadvar.py`, log `29_logs/leadvar_D6_w6_24.log`]

V2 leading states for 24 alphabet orders: 58 236 distinct states with `G_ss` free of negative degrees (+ r2's 36 leftovers);
52 787 new as candidates; 789 M exact pair tests, 878 s, 2.7 GB. After the 32 929 classes: **7 candidates with `d = 1` —
all seven contain the same unknown type — and 103 with `d = 2`.** **+1 class → 32 930; 18 missing. P29.4 FAILED.**
(A first attempt of r3 was stopped by me at 20:07 at 7.7 GB — the pair list of 52 787 candidates at once; no result,
`…_r3_v1_stopped_mem.log`; the candidates are now processed in blocks of 4000.)
Reading: unshifted states (whatever the alphabet order of the KR word) do not see the remaining 18 types alone; the
remaining types occur only in states where some *known* type sits in a non-zero degree. This is what §4.4 is for.

### 4.4 The triangular recipe with shifted summands — method and validation [computed: sl_6 ω_3, `checks/29_shift.py`, logs `29_logs/shift_validate_A5_w3.log`, `…_compare.log`]

For a candidate `s` with `lowest(G_ss) = −2K < 0`, Lemma 26.8 does not apply (summands in non-zero degrees). **Level
algorithm** (`29_shift.py`): `g_T = ⟨b_T, m_s⟩` in degrees `−K…0` for every known class; for `k = K, …, 1`:
`c_{T,−k} := [q^{−k}]g_T`, then `g ← g − Σ_V c_{V,−k} q^{−k} C′_{·V}` (columns of `C′` in degrees `1…k`, from the state series);
finally `c_{T,0} := [q^0]g_T`; `c_T` completed palindromically; residual `r = m_s − Σ_T c_T(q) b_T` (a combination of states
with Laurent coefficients); `[q^e]⟨r, r⟩` for `e ≤ 0` by the state series.
* **Lemma 29.1 [proved, ~~given positivity and (S)~~ [after R29] unconditional modulo 30's literature].** [after R29] *What
  is used* (only inside the proof; nothing about the true family is computed): (P) for the true family of indecomposable
  graded projectives in the self-dual normalisation, `⟨b_U, b_V⟩ ∈ δ_{UV} + qℕ[[q]]`; (S′) every true `b_U` is bar-invariant
  (`P′_U ≅ P′_U^⊛`). Both are **30 Thm 30.1(d′)** (= Cor. 30.8(a); self-dual simples: Cor. 30.8(b)), which do not use 30
  Thm 30.7(2) (30 §5.3).
  (0) [after R29, R29-2] *Shift bound.* `m_s = Σ_U c_U b_U` with `c_U ∈ ℕ[q^{±1}]` palindromic, and the coefficient of the
  lowest power `q^{−2K′}` of `G_ss = ⟨m_s, m_s⟩` (`K′` the largest exponent occurring in the `c_U`) is `Σ_U c_{U,K′}² > 0`; so
  `K′ = K`, and `g_T = ⟨b_T, m_s⟩` has no term below `q^{−K}`. (The code asserts that the term at `q^{−K−1}` vanishes,
  `29_shift.py` `decompose`; the rest is this argument.)
  (i) If every unknown type occurs in `m_s` only in degree 0, the `c_T`
  are the true multiplicities and `r = Σ_{U unknown} a_U b_U`, `a_U ∈ ℕ`. (ii) Whatever the extraction, if
  `[q^{<0}]⟨r, r⟩ = 0` and `[q^0]⟨r, r⟩ = 1`, then `r = ±b_U` for a type `U` not in the family; the sign is that of the first
  non-zero coefficient of `[q^{≤0}]⟨r, m_s⟩`. [after R29, R29-2] **In fact the sign is always `+`, and a certified `r`
  certifies every extracted multiplicity:** writing `m_s = Σ_{T known} c^{true}_T b_T + Σ_{U unknown} c^{true}_U b_U`, we get
  `r = Σ_T (c^{true}_T − c_T) b_T + Σ_U c^{true}_U b_U`; if `r = ±b_{U_0}` with `U_0` unknown, uniqueness of the expansion in the
  basis `{b_U}` of `K_0` gives `c_T = c^{true}_T` for every known `T`, `c^{true}_U = 0` for `U ≠ U_0`, and `±1 = c^{true}_{U_0} ∈
  ℕ[q^{±1}]`, so the sign is `+`. (The sign rule above is correct but not needed.) (iii) If `[q^{≤0}]⟨r, r⟩ = 0`, then `r = 0` in `K_0`.
  *Proof.* (i) `C′ ∈ I + qℕ[[q]]`, so the unknown part `Σ a_U C′_{TU}` of `g_T` lies in degrees `≥ 1` and the recursion is
  the triangular solve of `g = C′c` in degrees `≤ 0`. (ii) `r` is bar-invariant (`m_s`, the `b_T` and the palindromic
  `c_T` are) and an integral combination of the true classes, so Lemma 26.7 gives `r = ±b_U`; `[q^{≤0}]⟨b_T, r⟩ = 0` for every
  known `T` by construction of the `c_{T,≤0}` in degrees `−K … 0` (the palindromic upper halves contribute only in degrees `≥ 1`)
  [after R29] and below `q^{−K}` because neither `g_T` (by (0)) nor `Σ_V c_V C′_{TV}` (exponents of `c_V` `≥ −K`, `C′ ∈ ℕ[[q]]`) has
  a term there, while
  `[q^0]⟨b_T, b_T⟩ = 1`, so `U` is not known; and `⟨b_U, m_s⟩ = Σ_V c_V C′_{UV}` has non-negative coefficients with a
  positive one in degree `≤ 0` (`b_U` occurs in `m_s`, with a palindromic multiplicity). (iii) If `r = Σ a_U b_U ≠ 0` with
  palindromic `a_U` of maximal exponent `K′`, the coefficient of `q^{−2K′}` in `⟨r, r⟩` is `Σ a_{U,K′}² > 0`. ∎
  [after R29] Checked line by line by R29 (§1.1), including the implementation (`29_shift.py` `decompose`, `norm_le0`,
  `residual`): no error.
* **Validation (sl_6 ω_3):** the 8 complement types whose V2 leading states have a shifted summand were **removed** from
  the stored family (1112 classes left); `29_shift.py` run on all 1120 V2 leading states in label order found **exactly 8
  new classes** (all from leading states with `K = 1`, all with Laurent coefficients, all sign `+`), total **1120**; they are
  **exactly the 8 removed classes** (`29_cmpcls.py`: `[q^0]` pairing matrix a permutation matrix, `⟨a − b, a − b⟩ = 0` in
  degrees `−6…2` for each matched pair). A first version that did not feed classes with Laurent coefficients back into the
  family found 49 "new" classes — each one certified by (ii), i.e. **no false class, but duplicates** (`…_v1_bugs.log`); fixed.

### 4.5 Prediction P29.7, recorded ≈ 20:27 (before the run, started 20:27:27)

* **P29.7** `29_shift.py` on the 27 471 shifted V2 leading states of D_6 ω_6 (natural order, label order, `K ≤ 8`), starting
  from r3's 32 930 classes, finds **exactly 18** new classes, each certified by Lemma 29.1(ii), total **32 948**; and no
  candidate ends with a residual of norm ≠ 0, 1 at `q^{≤0}` that is not explained by a later new class. Confidence ~55 %
  (unit-triangularity was only tested in two smaller cases; the extraction is exact only if every higher label is known
  when its leading state is processed, which label order guarantees *if* 29.A holds).

### 4.5′ OUTCOME: the remaining 18 — the D_6 ω_6 family is complete [computed: D_6 ω_6; logs `29_logs/shift_D6_w6_{v3_stopped_mem,v4_paused_15000,r5,r6}.log`, `complete_D6_w6_r4.log`; data `29_data/types_D6_w6.json.gz`]

| round | method | candidates | new | total |
|---|---|---|---|---|
| v3 / v4 | shifted recipe (§4.4), V2 leading states in label order, candidates 0 – 15 000 | 15 000 (0 – 12 999 all residual 0) | **8** (candidates 13 323, 13 894, 14 138, 14 342, 14 367, 14 414, 14 544, 14 824; `K = 1,1,1,2,2,2,1,1`) | 32 938 |
| r4 | `[q^0]` completion (Lemma 26.8), r3's 103 `d = 2` leftovers + unshifted leading states | 46 with `d > 0` (44 with `d = 1`) | **4** | 32 942 |
| r5 | shifted recipe, the 978 labels with `|γ′| ≥ 7` (out of order, to test the guess that the rest sits there) | 978 | 0 (guess wrong) | 32 942 |
| r6 | shifted recipe, candidates 15 000 – 26 492 with `|γ′| ≤ 6`, label order | 11 493 | **6** (all `K = 1`) | **32 948 = Webster's count** |

* **Every one of the 18 is certified by Lemma 29.1(ii)** (norm `1 + qℤ[[q]]` at `q^{≤0}`, sign `+` in every case) or, for
  r4's four, by Lemma 26.8; all 18 have Laurent coefficients (they subtract known classes in non-zero degrees, or a class
  that does). **No candidate in any shifted run ended with a residual that was neither 0 nor certified** (0 such lines in
  the six logs).
* **The labels of the leading states that produced the 14 shifted classes** (label order position, `(γ, γ′)`): v4 — eight
  labels in the blocks `(000101|000111|001101|001111|001211, 000001)`; r6 — `(001211, γ′)` with `γ′ = 000101, 000111,
  011101, 011111, 111101, 111111`. Common feature: **`γ = 001211 = α_3+2α_4+α_5+α_6`** or a prefix of it in eleven of
  fourteen, i.e. `λ` is reached from `ω_6` by the path `6 4 3 5 4` — the first place in the crystal of the half-spin module
  where a colour (4) occurs twice in the path — and the right-hand path `c_{γ′}` starts `6 4` (`|γ′| ≥ 1`). (These are the
  labels at which the residual appeared; that the residual is the type of *that* label is Theorem 29.B's induction,
  which needs 29.A — tested in §4.7.)
* **P29.7 — partly held.** Predicted: the shifted recipe alone, in label order, finds exactly the 18, every residual
  certified. Outcome: the count was reached and every residual was 0 or certified (as predicted), but the 18 came from
  the shifted scan (14) *and* a `[q^0]` pass (4) run in between to save time; the scan was not run strictly in label
  order (paused, tail first). Whether the scan alone in strict order would have found all 18 was not tested.

### 4.6 Predictions P29.8, P29.9, recorded ≈ 20:45 (before either run)

* **P29.8** `29_tri2.py A6_w3` (sl_7 ω_3) against the stored family `26_data/canonfast_A6_w3.json.gz` (6636 whole + 1278
  complements — itself correct only given (S), 26 §10.2): V2 (natural order) is unit-triangular for **all 7914** labels.
  Confidence ~70 %.
* **P29.9** `29_tri2.py D6_w6` against the completed D_6 ω_6 family (if 32 948 is reached): unit-triangular for **all
  32 948** labels, and the residual-norm sample check finds no incomplete decomposition. Confidence ~60 %.

### 4.7 OUTCOME of P29.9 — the rule on D_6 ω_6, and the labels of the 160 [computed: D_6 ω_6, `checks/29_tri2.py`, log `29_logs/tri2_D6_w6.log` (5352 s, 5.5 GB), data `29_data/tri2_D6_w6.json.gz`; `29_labels160.py`, log `29_logs/labels160_D6_w6.log`, data `29_data/labels160_D6_w6.json`]

* **P29.9 HOLDS: the V2 leading states (natural order) are unit-triangular for all 32 948 labels of D_6 ω_6** against the
  completed family: processing the labels in the order `◁`, each `m_{s(L)}` contains exactly one class not used by an
  earlier label, with coefficient exactly 1, and every other class with a non-zero coefficient belongs to an earlier
  label; label ↦ class is a bijection onto the 32 948 classes. The decomposition is complete (residual norm `0` at `q^{≤0}`)
  at all 340 sampled labels (every 97th). Shifted summands occur in 27 471 of the leading states (whole types: 19 109 of
  22 764; 26's complements: 8349 of 10 024 + new; Laurent types: 13 of 18). So Conjecture 29.A is now **computed in three
  cases** (sl_6 ω_3, D_5 ω_5, D_6 ω_6), and Theorem 29.B would have produced the D_6 ω_6 family from the leading states
  alone, in one pass, with no candidate search. [after R29, E3] **Caveat:** at 158 of the 160 new labels this is partly
  circular — their classes were extracted from exactly these leading states; see §4.7′ for what is a genuine test.
* **The labels of the 160 types missed by Algorithm 26.9′** (`labels160_D6_w6.json`):
  * their leading states have `G_ss` free of negative degrees in **146** cases (`K = 0`), `K = 1` in 11, `K = 2` in 3 — so
    for 146 of the 160 the obstacle was only that the state lies outside the ≤ 2-defect candidate set; 14 genuinely need the
    shifted recipe;
  * `π` is multiplicity-free in 151 (a root repeated twice in 2), **`π = ∅` (`β = 0`, no `U(n⁻)` strands) in 7**; parts
    0–7; the largest root of `π` has height 4–5 in 87 cases;
  * 90 of the 462 blocks contain one; `γ = 0` (left red reaches `λ = ω`) in 58, then `γ = 000111` (23), `011101` (16),
    `111101` (16), `001101` (9), `001211` (8); `γ′` most often `000001` (24), `000000` (18), `001101` (18), `011101` (14);
  * nothing singles them out among their neighbours: in the same blocks 26's complements and whole types are far more
    numerous (e.g. `γ = 0`: 58 new vs 4215 of 26's complements vs 6685 whole); **the 160 are not a structurally special class
    — they are the complement types whose good source states were not among 26's candidates.**

### 4.7′ [after R29, E3 / R29-4] Where the D_6 ω_6 test of 29.A is circular, and what is independent evidence [computed: `checks/29_circ.py`, log `29_logs/circ_D6_w6.log`; stored data only]

For each of the 160 new classes I compared its **source** (the state whose residual it was, stored in `types_D6_w6.json.gz`)
with the V2 leading state (natural order) of the label that `29_tri2.py` assigns to it (`tri2_D6_w6.json.gz`):
* **158 of the 160 were found as residuals of the leading state of exactly the label they are assigned to** — r1's 141
  (unshifted, `[q^0]` certificate), r4's 4 (unshifted, `[q^0]`), and 13 of the 14 shifted-scan classes. (R29 §2.2 counts 155 =
  141 + 14; the exact count is 158: r4's four sources are natural-order leading states of their own labels, and one
  shifted-scan class is not — next bullet.) At these 158 labels the part "`m_{s(L)}` contains a class not in the family
  before, exactly once, in degree 0" is **built in** (the residual *is* that class); the run tests there only that every
  other summand belongs to a `◁`-earlier label and that no earlier label already used the class. **P29.9 "holds" at these
  labels is a consistency check, not an independent test.** The two among them with a repeated root in `π` (types 32 836
  and 32 933) have no independent evidence at all.
* **2 genuine tests among the 160:** type 32 929 (r3; its source `4 4 6 5 3 4 2 3 1 2 W6 6 4 3 5 W6 6` is a V2 leading state for
  another alphabet order, not a natural-order one; label `(001111, 000001)`, `π` multiplicity-free) and type 32 937 (shifted
  scan, candidate 14 824: the residual of the leading state of a *different* label of the same block `(001211, 000001)`,
  whose new class in the `◁` test is the 26 complement 26 658; 32 937 is assigned to the label with the larger KR word,
  whose leading state is unshifted).
* **Genuine (non-circular) tests of 29.A:** sl_6 ω_3 (1120 labels, 177 with a repeated root) and D_5 ω_5 (1630, 353) in three
  alphabet orders each, against families certified by explicit idempotents (26) and equal to `B_0` (27 §10, 30 Thm 30.1);
  sl_6 ω_3 reproduced with independent code by R29 (§2.3 there: 1120/1120 in three orders); **sl_7 ω_3** (7914 labels, 1955
  with a repeated root) against 26's family, built from ≤ 2-defect candidates, not from leading states; **D_6 ω_6 at the
  32 788 labels whose classes come from 26** (19 750 multiplicity-free, 13 013 with a repeated root, 25 with `π = ∅`) —
  none of the 22 764 whole representatives and only 3 of 26's 10 024 complement sources is a leading state (those 3 are the
  leading states of their own labels, so partly circular in the same sense) — and the global bijection 32 948/32 948.
* **Independent of any computation:** by Lemma 29.4(b) and Kleshchev–Ram (§5), 29.A holds at every label with
  multiplicity-free `π` (incl. `π = ∅`) for KR's ordering, with the bijection `U_{KR}(L)` := the type whose class has leading
  tensor `[P(π)] ⊗ v_λ ⊗ v′_{λ′}` — this covers 158 of the 160 new labels (151 multiplicity-free, 7 with `π = ∅`), modulo the
  cited literature and the identification of KR's ordering with 26's colour numbering (not checked, R29 §2.5). That
  `U_{KR}` coincides with the computed bijection is **not** checked (no comparison of KR's indexing of `B(∞)` with ours).

### 4.8 OUTCOME of P29.8 — sl_7 ω_3 [computed: `29_tri2.py A6_w3`, log `29_logs/tri2_A6_w3.log`, data `29_data/tri2_A6_w3.json.gz`]

**P29.8 HOLDS:** against 26's stored sl_7 ω_3 family (6636 whole + 1278 complements; correct given (S), 26 §10.2) the V2
leading states are unit-triangular for **all 7914 labels**, decomposition complete at all 194 sampled labels (24 s,
0.2 GB). Leading states with shifted summands: 3480 of 6636 whole types, 422 of 1278 complement types.

### 4.9 FINDING: the D_6 ω_6 cover state is not whole; the projective cover of the cup is a complement type [computed + proved, see below]

* `s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` (26_terms.cover_state; any linear extension of the heap gives an isomorphic
  `Ae_s`) has **`[q^0]G_{s_cs_c} = 2`**, lowest exponent 0 (C kernel and brute force over all 3456 bijections, `26_whole.g0`):
  **`Ae_{s_c}` is not indecomposable** — the first case where this happens (sl_6 ω_3, D_5 ω_5: whole, `[q^0] = 1`).
  Decomposition (`[q^0]` against the completed family): **`m_{s_c} = b_{17033} + b_{32805}`**, 17 033 a whole-state class,
  **32 805 one of the 160 new types** (found in r1). Labels (§4.7): 32 805 has label `(γ = ν, γ′ = 0, π = ∅)`, i.e. Lusztig's
  label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (27 §5.1: where `[L]` has its constant term); 17 033 has label `(011212, 000000, π ≠ ∅)`.
* **Proposition 29.3 [proved, given ~~(F3)-as-used (`L` is a quotient of `Ae_{s_c}`, KIHRT Lemma 7.3 as read by R26b)~~
  [after R29, R29-7] that `L` is the unique simple killed by `Γ_+ + Γ_−` (24 Prop. 24.1) and a quotient of `Ae_{s_c}` (KIHRT
  Lemma 7.3), the
  fact that the cup is a module over the cyclotomic quotient (so `e_tL = 0` for every state `t` with a black strand left of
  `W_ω`; KIHRT), ~~positivity~~ [after R29] 30 Thm 30.1(d′) (positivity in the self-dual normalisation), and the computed decompositions]:** *the projective cover of the cup `L` in D_6 ω_6 is `P′_{32805}`.*
  *Proof.* `Ae_{s_c} ≅ P′_{17033} ⊕ P′_{32805}` (both in degree 0, `G_{s_cs_c}` free of negative degrees, Lemma 26.8), so `L`, a
  quotient, is `L_{17033}` or `L_{32805}`. The leading state `t = 4 6 5 3 2 3 4 1 W6 6 4 3 2 5 4 6 W6` of 17 033's label contains
  `b_{17033}` with coefficient 1 (§4.7), so `e_tL_{17033} ≠ 0`; `t` has black strands left of `W6`, so `e_tL = 0`. ∎
  (The input "the leading state `t` contains `b_{17033}`" is a computed decomposition, §4.7.)
  *[after R29, R29-7] Second proof (R29 §3.1; cyclotomic; no leading state, no Gram series) [proved, given KIHRT Thm 4.38
  (graded `η`, as used in 30) and Lemma 7.3, 30 Thm 30.1(d′); computed: the projection `p_0` of the classes].* Let `T^+ =
  A/Γ_+` be the cyclotomic quotient. For an indecomposable `P′_T`, `T^+ ⊗_A P′_T = P′_T/Γ_+P′_T` is 0 or an indecomposable
  projective `T^+`-module (its degree-0 endomorphism ring is a quotient of `End_A(P′_T)_0 = κ`, 30 Thm 30.1(d′)), non-zero iff
  `L_T` is killed by `Γ_+`, and its class in `K_0(T^+) ≅ (V(ω) ⊗ V(ω*))_0` is `p_0(b_T)` (`p_0`: the cyclotomic projection,
  `y ⊗ w ↦ ε(y)w`). KIHRT Lemma 7.3: `L` is the unique simple quotient of `T^+e_{s_c}`, whose class is `p_0(m_{s_c}) =
  v_{w_0ω} ⊗ v′_{ω*}`; so `T^+e_{s_c}` is indecomposable and the cover of `L` is the unique `T` with `p_0(b_T) = v_{w_0ω} ⊗
  v′_{ω*}`. Computed (R29 §1.4, `checks/R29_qimage.py`): `p_0(b_{32805}) = v_{w_0ω} ⊗ v′_{ω*}`, `p_0(b_{17033}) = 0`, and no other
  class of the 32 948 has this image. Since `p_0(e) = 0` for every standard vector of positive `f`-degree, the leading tensor of
  `b_{32805}` is `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` — the label `(ν, 0, ∅)` claimed. ∎ (This uses 29's state expression of 32 805 only.)
  *[after R29] General form (R29 §3.1) [proved, given KIHRT Lemma 7.3 and 30 Thm 30.1(d′)].* For every minuscule pair,
  `Ae_{s_c} ≅ P′_c ⊕ Q` with `Q = Γ_+Q`, i.e. `T^+ ⊗_A Q = 0` (no indecomposable summand of `Q` has its head killed by `Γ_+`): exactly
  one summand of `Ae_{s_c}` survives modulo `Γ_+`, because `T^+e_{s_c}` is indecomposable, and it is the cover. `Q = 0` iff
  `s_c` is whole; at D_6 ω_6, E_6 ω_1, sl_8 ω_4, `Q` is indecomposable (`[q^0]G_{s_cs_c} = 2`). **KIHRT's cyclotomic
  `T^+e_{s_c}` stays indecomposable at the thresholds** — KIHRT Lemma 7.3 is not contradicted; only the lift `Ae_{s_c}` to the
  non-cyclotomic algebra splits, its extra summand `P′_{17033}` satisfying `P′_{17033} = Γ_+P′_{17033}`.
  Check: `Ext²(L, L) = #arrows(c) − [q^2]C′_cc` (from (26.6) at `h = 2`): **`124 − 123 = 1` for `c = 32 805`** (= `b_2(OGr(6,12))`),
  `20 − 13 = 7` for 17 033.
* **The same happens in all three threshold cases** (one self-pairing each, `29_logs/cover_wholeness.log`): the cover state
  has `[q^0]G = 2` for **D_6 ω_6, E_6 ω_1 (`W1 1 3 4 2 5 4 3 1 6 5 4 2 3 4 5 6 W6`) and sl_8 ω_4 (`W4 4 3 2 1 5 4 3 2 6 5 4 3 7 6 5 4
  W4`)**, and `= 1` (whole) in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, D_6 ω_1, sl_6 ω_3, sl_7 ω_3, D_5 ω_5. So any
  terms computation for E_6 ω_1 or sl_8 ω_4 must also take as cover the summand with label `(ν, 0, ∅)` (or the summand
  whose simple vanishes on states with strands left of the first red), not "the whole class isomorphic to the cover state"
  (there is none that is the cover).
* **Consequences.** (1) 26's terms run for D_6 ω_6 (`26_logs/thresh_D6_w6.log`) **and my first terms run (levels 1–8) used
  the wrong cover 17 033** (both pick "the whole class isomorphic to the cover state", which presupposes that the cover state
  is whole): those numbers (`1, 20, 229, …, 456 519`) are the column of `L_{17033}`, **not** the cup's; kept as
  `29_logs/thresh_D6_w6_part{1,2,3}_*_WRONGCOVER*.log`, `29_data/terms_D6_w6*_WRONGCOVER17033*`, and withdrawn. (2) 26's
  (F3) "`g_c = e_{s_c}`" and the remark after Prop. 26.13(a) ("`Ae_{s_c}` indecomposable … in all computed cases") **fail for
  D_6 ω_6**; Theorem 26.12 needs (F3) in the form "`c ∈ 𝒯` with `L` a quotient of `P′_c`" — which Prop. 29.3 supplies here
  with an explicit complement idempotent unavailable (the class is known, the idempotent `g_{s_c} − ε_{17033}` is not built).
  Front 26 / its referee should be told (I did not edit any `26_*` file). [after R29] Done: R29 §3.2 audited every use;
  the R29 fixer made the marked repairs P-26.1–4 in 26 (§7.1 (F3′), Thm 26.12, Prop. 26.13(a) and its Remark, §§10.1, 10.3,
  12′), P-27.1 in 27 and P-30.1 in 30. No "every minuscule pair" theorem changes (25 Cor. 25.7, 30 Cor. 30.10; R29 §3.3).

### 4.10 Prediction P29.10, recorded ≈ 01:30 (before the corrected terms run)

`29_thresh.py D6_w6 --cover 32805 --hmax 16`: no negative coefficient at any level; one parity per type; **cover column
`E_{32805}` = `1, 1, 1, 2, 2, 3, 3, 3` at `h = 0, 2, …, 14`** and `3` at `h = 16` (the `t^{2k}` coefficients of
`∏_{i=1}^{5}(1+t^{2i})`); `E_{14} = E_{16}` type by type (palindromic about `t^{15}`), so that the palindromic completion has
exactly one summand at `h = 30`. Confidence ~80 %.

## 5. The rule (statement and status)

**Definition 29.2 (labels, leading states, order).** `g` simply laced, `ω` minuscule, `ν = ω + ω*` the content of the block.
A *label* is `L = (γ, γ′, π)`: `λ = ω − γ` a weight of `V(ω)`, `λ′ = ω* − γ′` a weight of `V(ω*)`, `β := ν − γ − γ′ ∈ Q⁺`
(`= λ + λ′`), `π` a Kostant partition of `β`. There are `Σ_{γ,γ′} P(β) = dim(U(n⁻) ⊗ V(ω) ⊗ V(ω*))_0` labels [proved: PBW,
`dim U(n⁻)_{−β} = P(β)`, and the weight spaces of minuscule modules are 1-dimensional; computed equal to Webster's numbers
in six cases, `29_lib.py`]. Fix a total order on `I` (the "alphabet"); `l(β)` = the good Lyndon word of the root `β` (Leclerc
Prop. 25 recursion). The **leading state** is
`s(L) := a_π · W_ω · b_γ · W_{ω*} · c_{γ′}`,
* `a_π` = the KR word of `π` (the good Lyndon words of its roots in non-increasing lexicographic order) in which every
  repeated block `l(β)^m` is replaced by `l(β)_1^m l(β)_2^m ⋯` (each letter `m` times in a row — a run, hence a divided
  power `F^{(m)}` in the state idempotent); for multiplicity-free `π` this is KR's highest word itself; [after R29] the
  plain KR word `i_π := l(β_1)⋯l(β_k)` (no division) is used only for the order below;
* `b_γ` a reduced path from `ω` to `ω − γ` in the crystal of `V(ω)`, `c_{γ′}` one from `ω*` to `ω* − γ′` (any choice: all are
  commutation-equivalent, minuscule elements being fully commutative, and so give isomorphic `Ae_s`).
~~The **order** `◁` on labels: `(|γ′|, γ′, |γ|, γ)` increasing (first the blocks in which the black strands sit furthest
left — Webster's "higher" strata), inside a block the KR word lexicographically decreasing.~~
[after R29, R29-3 / E6 — the order defined in words; the struck sentence left the comparison of the tuples `γ′, γ` to the
code] **The order.** Compare elements of `Q⁺ = ℕ[I]` componentwise (`γ_1 ≤ γ` iff `γ − γ_1 ∈ Q⁺`). On blocks put
`(γ_1, γ_1′) ≺ (γ, γ′)` ("strictly higher") iff either `γ_1′ ≤ γ′, γ_1′ ≠ γ′`, or `γ_1′ = γ′, γ_1 ≤ γ, γ_1 ≠ γ` (a strict partial
order). On labels: `L_1 = (γ_1, γ_1′, π_1) ◁ L = (γ, γ′, π)` iff `(γ_1, γ_1′) ≺ (γ, γ′)`, or `(γ_1, γ_1′) = (γ, γ′)` and
`i_{π_1} > i_π` in the lexicographic order of words over the alphabet (all `i_π`, `π ⊢ β`, have length `ht β`; `π ↦ i_π` is
injective, the factorisation of a word into a non-increasing product of Lyndon words being unique — Chen–Fox–Lyndon — and
`l` injective on roots; so `◁` is total inside a block). An **admissible order** is a total order on the labels refining
`◁`. The code (`29_lib.py`, `29_tri*.py`) orders blocks by `(|γ′|, γ′, |γ|, γ)` increasing (`γ′`, `γ` as coefficient tuples,
compared lexicographically after their heights) and KR words decreasing inside a block; this is admissible (`γ_1′ < γ′`
forces `|γ_1′| < |γ′|`, likewise for `γ`). By Lemma 29.4(c) the choice of admissible order — in particular the code's
tie-break — does not matter.

**Conjecture 29.A (unit-triangularity)** [computed for every label in sl_6 ω_3, D_5 ω_5 (natural, reversed and one
random order), sl_7 ω_3 and D_6 ω_6 (natural order); §§2.1, 4.7, 4.8; at D_6 ω_6 partly circular at 158 labels, §4.7′]. ~~For every such case and every alphabet order,
`[P′_{s(L)}] = b_{U(L)} + Σ_{L′ ◁ L} c_{L L′}(q) b_{U(L′)}`, `c_{LL′} ∈ ℕ[q^{±1}]` palindromic, and `L ↦ U(L)` is a bijection
from the labels onto the indecomposable graded projectives (up to shift).~~
[after R29, R29-3 / E6 — "every such case" had no antecedent] *For every simply-laced `g` of finite type, every minuscule
`ω` (`ω* = −w_0ω`, `ν = ω + ω*`, `A` the weight-0 block, any field of characteristic 0, any non-zero parameters) and every
total order on `I`, there is a bijection `L ↦ U(L)` from the labels onto the types (indecomposable graded projectives up to
shift; `b_U = [P′_U]` in the self-dual normalisation, 30 Thm 30.1(d′)) such that for every label `L`*
`[P′_{s(L)}] = b_{U(L)} + Σ_{L′ ◁ L} c_{LL′}(q) b_{U(L′)}`, `c_{LL′} ∈ ℤ[q^{±1}]`.
(That the `c_{LL′}` lie in `ℕ[q^{±1}]` and are palindromic is automatic — graded multiplicities of summands of the self-dual
`P′_{s(L)}` — and not part of the content.) **Equivalent forms (Lemma 29.4):** the same with `◁` replaced by any one
admissible total order; and `(f-UT)_β` for every `β = ν − γ − γ′` — a statement about `B(∞)` and the letter-wise KR monomials
only.

**Lemma 29.4 (29.A is a statement about `f` alone; = R29's Lemma R29.1) [after R29, E4; proved — checked line by line by
the R29 fixer against 30 §§1.3–1.4, Lemma 30.5, Prop. 30.6; given 30 Thm 30.1(b), (c)].** *Notation* (30 §1.3): `𝕍 = f ⊗ V(ω) ⊗
V(ω*)`, `F_i` acting through Lusztig's coproduct 3.1.4 (`Δ(F_i) = F_i ⊗ K̃_{−i} + 1 ⊗ F_i`; on `f` by left multiplication),
`S` the standard basis, `B_0` the canonical basis (Def. 30.0; Prop. 30.6: for each `e ∈ S` a unique `b_e ∈ B_0` with
`b_e − e ∈ v^{−1}ℒ`). For a black word `a = j_1^{r_1}⋯j_k^{r_k}` (maximal runs) `θ^{(a)} := F_{j_k}^{(r_k)}⋯F_{j_1}^{(r_1)}·1 ∈ f`
(the vector of the state `a`, 30 §1.3's reading rule). The *block* of `y ⊗ v_λ ⊗ v′_{λ′} ∈ S` is `(ω − λ, ω* − λ′)`;
`V_{≺β_0}` := the `ℚ(v)`-span of the standard vectors in blocks `≺ β_0`. For `β ∈ Q⁺` let `𝒫(β)` be the set of Kostant
partitions of `β` (`|𝒫(β)| = |B(∞)_β|`, PBW). For `π ∈ 𝒫(β)` and a bijection `π′ ↦ b_{π′}`, `𝒫(β) → B(∞)_β`, let `(f-UT)_π` be
`θ^{(a_π)} = b_π + Σ_{π′ ∈ 𝒫(β), i_{π′} > i_π} c_{ππ′} b_{π′}` in `f` (`c_{ππ′} ∈ ℤ[v^{±1}]`; automatically in `ℕ[v^{±1}]`),
and `(f-UT)_β`: for some bijection, `(f-UT)_π` holds for every `π ∈ 𝒫(β)`.
(a) For a label `L = (γ, γ′, π)` (`λ = ω − γ`, `λ′ = ω* − γ′`, `β = λ + λ′`) and `y ∈ f_β` put
`X_y := F_{c_{γ′}}(F_{b_γ}(y ⊗ v_ω) ⊗ v′_{ω*})` (letters applied in reading order). Then `m_{s(L)} = X_{θ^{(a_π)}}`, and for every
`b ∈ B(∞)_β`: `X_b = b_{b ⊗ v_λ ⊗ v′_{λ′}} + Σ_{e′} a_{e′} b_{e′}`, `a_{e′} ∈ ℤ[v^{±1}]`, every `e′` in a block `≺ (γ, γ′)`.
(b) *(per label)* If `(f-UT)_π` holds for one bijection of `𝒫(β)`, then at every label `L = (γ, γ′, π)` with this `π`:
`[P′_{s(L)}] = b_{U(L)} + Σ_{L′ ◁ L} c_{LL′} b_{U(L′)}`, where `U(L_1)`, for `L_1 = (γ_1, γ_1′, π_1)`, is the type with class
`b_{b_{π_1} ⊗ v_{λ_1} ⊗ v′_{λ_1′}}` (the given bijection for `β`, arbitrary bijections `𝒫(β_1) → B(∞)_{β_1}` for the other
`β_1`); `L ↦ U(L)` is a bijection from the labels onto the types.
(c) Conjecture 29.A holds for `◁` ⟺ it holds for one admissible total order ⟺ `(f-UT)_β` holds for every `β = ν − γ − γ′`.
The bijection of `(f-UT)_β` is then unique, and `U(L)` is the type whose class has leading tensor `b_π ⊗ v_λ ⊗ v′_{λ′}`. So
the condition depends on the block only through `β`: **the red strands contribute nothing**, and the block of `U(L)`'s
leading tensor is the block of `L` (29's observation in §2.1 is forced).
(d) `(f-UT)_β` is invariant under the word-reversing anti-automorphism `ϱ` of `f` (`ϱ(θ_i) = θ_i`, `ϱ(B(∞)) = B(∞)`: Lusztig
14.4.3, 30 Remark 30.6′); so it does not matter whether the monomial of a word is read in reading order or reversed.
*Proof.* **Step 1 (`Ψ` is block-triangular).** 30 Lemma 30.5(c): `Ψ = Θ ∘ (‾ ⊗ Ψ_{V⊗V*})`, `Θ = Σ_{ν′} Θ_{ν′}`, `Θ_{ν′} ∈
U^-_{ν′} ⊗ U^+_{ν′}` (`U^-` on `f` by left multiplication, `U^+` on `V(ω) ⊗ V(ω*)` through `Δ`), `Θ_0 = 1 ⊗ 1`; and
`Ψ_{V⊗V*} = Θ′ ∘ (‾ ⊗ ‾)` with `Θ′_μ ∈ U^-_μ ⊗ U^+_μ`, `Θ′_0 = 1 ⊗ 1` (Lusztig 27.3.1; 30 Lemma 30.5(b)'s proof). Let `e = b ⊗ v_λ ⊗
v′_{λ′} ∈ S`, block `(γ, γ′)`; bar fixes `b ∈ B(∞)` and the 0/1 basis vectors. `Θ′_μ` sends `v_λ ⊗ v′_{λ′}` into the span of
`v_{λ−μ} ⊗ v′_{λ′+μ}`; `Θ_{ν′}` raises the `f`-degree by `ν′` and, since `Δ(E_i) = E_i ⊗ 1 + K̃_i ⊗ E_i`, raises the two weights
by `μ_1, μ_2 ∈ Q⁺`, `μ_1 + μ_2 = ν′`. So each term of `Ψ(e)` lies in block `(γ + μ − μ_1, γ′ − μ − μ_2)`; its second entry is
`≤ γ′`, and equals `γ′` only if `μ = μ_2 = 0`, when the block is `(γ − μ_1, γ′)`; it is `(γ, γ′)` only if `μ = μ_1 = μ_2 = 0`,
i.e. for the term `Θ_0Θ′_0(ē) = e`. Hence `Ψ(e) ∈ e + V_{≺(γ,γ′)}`, and `Ψ` preserves each `V_{≺β_0}` (`≺` is transitive).
**Step 2 (`b_e ∈ e + V_{≺β_0}`, `β_0` the block of `e`).** Let `Z` be the set of blocks `β_1` with `β_1 ⊀ β_0` in which
`x := b_e − e ∈ v^{−1}ℒ` has a non-zero component; suppose `Z ≠ ∅` and choose `β_1 ∈ Z` with no `β_2 ∈ Z`, `β_1 ≺ β_2`. The
blocks of `b_e` are `β_0`, those of `Z`, and blocks `≺ β_0`; none of them is `≻ β_1` (for `β_0` or a block `≺ β_0` this would give
`β_1 ≺ β_0`). So by Step 1 the `β_1`-component of `Ψ(b_e) = b_e` is the coefficientwise bar of the `β_1`-component of `b_e`,
which is `x_{β_1}` or `e + x_{β_0}`; so `x_{β_1}` has bar-invariant coefficients in `v^{−1}ℤ[v^{−1}]`, i.e. `x_{β_1} = 0` — a
contradiction.
**Step 3 (`Ψ`-invariant vectors).** If `X ∈ e + V_{≺β_0}` is `Ψ`-invariant, then `X − b_e ∈ V_{≺β_0}` is `Ψ`-invariant. By
Step 2 (and transitivity) the `b_{e′}`, `e′` in blocks `≺ β_0`, lie in `V_{≺β_0}`, and they are unitriangular to the standard
vectors there, so they are a basis of it: `X − b_e = Σ a_{e′}b_{e′}`, `ā_{e′} = a_{e′}` (independence of `B_0`), and
`a_{e′} ∈ ℤ[v^{±1}]` if `X ∈ 𝕍^ℤ_0` (Prop. 30.6(b)).
**Step 4 (the vectors `X_y`; part (a)).** Reading `s(L)` from left to right (30 §1.3) gives `m_{s(L)} = X_{θ^{(a_π)}}`; `b_γ`,
`c_{γ′}` have no runs (after a step `i` the weight pairs to `−1` with `α_i^∨`). `y ↦ X_y` is `ℚ(v)`-linear. Expand the `F`'s
through `Δ`: the term in which every letter of `b_γ` acts on `V(ω)` and every letter of `c_{γ′}` on `V(ω*)` is
`y ⊗ v_λ ⊗ v′_{λ′}` with coefficient exactly 1 (the summand `1 ⊗ F_i` carries no `K̃`; `F_{b_γ}v_ω = v_λ`, `F_{c_{γ′}}v′_{ω*} =
v′_{λ′}` in the 0/1 bases); in every other term either some letter of `c_{γ′}` acts on the first two factors (third weight
`> λ′`: block `(·, γ″)`, `γ″ < γ′`) or all of `c_{γ′}` acts on `V(ω*)` and some letter of `b_γ` acts on `f` (block `(γ_1, γ′)`,
`γ_1 < γ`). So `X_y ∈ y ⊗ v_λ ⊗ v′_{λ′} + V_{≺(γ,γ′)}`, with `ℤ[v^{±1}]`-coefficients if `y ∈ _𝒜f`. *`Ψ`-invariance of `X_b`,
`b ∈ B(∞)`:* `_𝒜f` is spanned over `𝒜` by divided-power monomials, each a bar-invariant element of `𝒜` (a product of quantum
binomials) times some `θ^{(a)}`; so `b = Σ_a p_a θ^{(a)}` and, `b` and each `θ^{(a)}` being bar-invariant, `Σ_a p̄_a θ^{(a)} = b`.
Each `X_{θ^{(a)}} = m_{s_a}`, `s_a = a W_ω b_γ W_{ω*} c_{γ′}`, is `Ψ`-fixed (Def. 30.0), so `Ψ(X_b) = Σ_a p̄_a X_{θ^{(a)}} = X_{b̄} =
X_b`. Step 3 gives (a).
**Step 5 ((b), (c)).** (b): by (a) and `(f-UT)_π`, `m_{s(L)} = Σ_{π′} c_{ππ′}X_{b_{π′}} = b_{U(L)} + Σ_{i_{π′} > i_π} c_{ππ′}
b_{U(γ,γ′,π′)} + (an `𝒜`-combination of elements of `B_0` in blocks `≺ (γ, γ′)`)`; the labels `(γ, γ′, π′)` with `i_{π′} > i_π`
are `◁ L`, and every element of `B_0` in a block `β_1 ≺ (γ, γ′)` is `b_{U(L_1)}` for a label `L_1` of `β_1`, so `L_1 ◁ L`. `U` is
a bijection: labels `↔ S` via `(γ, γ′, π) ↦ b_π ⊗ v_λ ⊗ v′_{λ′}`, `S ↔ B_0` (Prop. 30.6), `B_0 ↔` types (30 Thm 30.1(c)); and
`[P′_{s(L)}] = m_{s(L)}` (30 Thm 30.1(b)). (c): "`◁` ⟹ admissible" is trivial, "`(f-UT)` ⟹ `◁`" is (b). "Admissible ⟹ `(f-UT)`":
let `<` be admissible with bijection `U`. *Claim: the leading tensor of `b_{U(L)}` lies in the block of `L`.* If not, take the
`<`-first `L` where it fails. All labels of every block `β_1 ≺ block(L)` precede `L`, so `U` maps them injectively, hence (both
sets have `|𝒫(β_1)|` elements) onto the elements of `B_0` in `β_1`. By (a), `m_{s(L)}` has `B_0`-support in `block(L)` and blocks
`≺ block(L)`; the latter are all `U(L′)`, `L′ < L`; `U(L)` occurs and is none of them — so it lies in `block(L)`. Hence the
`block(L)`-part of `m_{s(L)}`, which by (a) is `Σ_b c_{π,b} b_{b⊗v_λ⊗v′_{λ′}}` for `θ^{(a_π)} = Σ_{b ∈ B(∞)_β} c_{π,b}b`, equals
`b_{U(L)} + Σ c b_{U(L′)}` over labels `L′ < L` of the same block, i.e. with `i_{π′} > i_π`. Defining `b_π` by `b_{U(L)} =
b_{b_π⊗v_λ⊗v′_{λ′}}` (a bijection `𝒫(β) → B(∞)_β`, by counting), this is `(f-UT)_β`. *Uniqueness:* list `𝒫(β)` by decreasing
`i_π`; if two bijections `φ, φ′` both work and agree before `π`, then `φ(π) − φ′(π)` is a combination of the earlier `φ(π′)`, so
`φ(π) = φ′(π)` (linear independence of `B(∞)`). (d): apply `ϱ` to `(f-UT)_π`; the bijection becomes `ϱ ∘ (π ↦ b_π)`. ∎
*Remarks on the check.* R29's proof is correct; I wrote out three points it leaves implicit: the `Ψ`-invariance of `X_b`
through linearity and Def. 30.0 (instead of the two-factor bar involutions `Ψ(y ⊗ v_ω) = ȳ ⊗ v_ω`, `Ψ(z ⊗ v′) = Ψ(z) ⊗ v′`,
which need 30 Lemma 30.5(c)'s associativity argument for a left bracketing); in "only if", that `U(L)` lies in the block of `L`
(the Claim); the uniqueness of the bijection. R29's form "29.A holds in the block `(γ, γ′)` iff `(f-UT)_{ν−γ−γ′}`" is (c) read
block by block along `≺` (by the Claim, 29.A on the labels of a block, given it on all strictly higher blocks, is `(f-UT)_β`).

**Theorem 29.B (the recipe) [proved, given ~~positivity (24 Thm 24.2) and (S); and given~~ [after R29] 30 Thm 30.1(d′) / Cor. 30.8 (positivity and self-duality; not hypotheses any more) and] 29.A for the case at hand].**
Process the labels in the order `◁`; at each label decompose `m_{s(L)}` against the classes already found by the level
algorithm of §4.4 and take the residual. Then every residual is the class of an indecomposable projective, the residual at
`L` is `b_{U(L)}`, and after the last label the list is complete. Everything is computed from the Gram series of Lemma 26.1
alone (no candidate search, no KLRW product).
*Proof.* Induction along `◁`: when `L` is reached, `b_{U(L′)}` is known for every `L′ ◁ L`, so by 29.A the only unknown
summand of `P′_{s(L)}` is `P′_{U(L)}`, once, in degree 0; Lemma 29.1(i) gives residual `= b_{U(L)}`, Lemma 29.1(ii)
certifies it. Bijectivity gives completeness. ∎
[after R29, R29-1] The proof uses no hypothesis beyond 29.A: positivity and self-duality are 30 Thm 30.1(d′) (Cor. 30.8),
completeness of the output list is the bijectivity in 29.A (or Webster's count, = rank `K_0`, 30 Thm 30.1(b)); checked by R29
(§2.1 there).
**Soundness without 29.A [proved, ~~given positivity and (S)~~ [after R29] unconditional modulo 30's literature]:** whatever the leading states do, every class the procedure
outputs carries the certificate of Lemma 29.1(ii), so it *is* the class of an indecomposable projective not found before;
~~if 29.A fails at some label, this is detected (the residual there is not of norm `1 + qℤ[[q]]`)~~ [after R29, R29-5] if 29.A
fails, no false class is ever output (a failure can also show up as a residual 0, or as a correct class at the wrong label —
it is not necessarily "detected" at that label), and completeness is
checked at the end by Webster's count (F2). So the procedure is a **certifying algorithm**; it is a terminating algorithm
exactly where 29.A holds.

**What the literature gives, and what not.**
* *The `U(n⁻)` factor alone (no red strands)* [lit: KR Thm 7.2(ii), Lemma 6.2]: for the **plain** KR word, `[Re(i_π)] =
  κ_π b_π + Σ_{i_σ > i_π} (…) b_σ` with `κ_π = ∏[m_β]!` — triangular in the lexicographic order of good words, but **not
  unit** for repeated roots. That the letter-wise divided word has coefficient exactly 1 is **not** in KR, BKM or
  McNamara (BKM's divided powers live on the standard modules); Reineke's monomials [lit: math/0104284 Thm 2.2, Prop. 5.4]
  are unit-triangular, but they are quiver-adapted words, not KR words. So even for KLR algebras, 29.A's `U(n⁻)` part is
  computed, not cited. [after R29, E4 / R29-6] **Too pessimistic** — see the last three bullets.
* *The red strands:* the block order is what Lusztig's tensor-product canonical basis would give (corrections of
  `b ◇ v_λ ◇ v′_{λ′}` raise the right-hand factors, §1) **if** `[P′_T]` were that canonical basis for `T̃` — exactly the gap
  E2 of R27 (no source covers the non-cyclotomic algebra). Webster's standard stratification of `T̃` [lit: 1309.3796
  Cor. 5.23] is consistent with the order (black strands moving left = higher) but does not by itself give coefficient 1.
  [after R29] **Superseded:** the gap is closed by 30 Thm 30.1, and by Lemma 29.4 the red strands contribute nothing.
* ~~So: **29.A is a conjecture**, proved nowhere; Theorem 29.B turns it into a complete recipe, and the certificate makes every
  output trustworthy independently of it.~~
* [after R29, E4 / R29-6] **What is a theorem.** By Lemma 29.4, 29.A ⟺ `(f-UT)_β` for all `β`. *Multiplicity-free `π`* (no
  root repeated; then `a_π = i_π`): `(f-UT)_π` holds with `b_π = [P(π)]` — Kleshchev–Ram Thm 7.2(ii) (`i_π` is the highest word
  of `L(π)`, `dim_q e(i_π)L(π) = κ_{i_π}`), `κ_{l(β)} = 1` for KR's natural orderings in types A, D, E (KR §6.1 citing Leclerc
  Prop. 56, and Prop. 8.4) so `κ_{i_π} = 1`; the multiplicity of `P(π′)` in `Re(i)` is `dim_q e(i)L(π′)` (adjunction) and
  `[P(π′)] ↦ b_{π′}` (Varagnolo–Vasserot Thm 4.5, as in 30 Lemma 30.7″); any `π′ ≠ π` with `e(i_π)L(π′) ≠ 0` has `i_π ≤ i_{π′}`
  (highest word) and `i_{π′} ≠ i_π`. [R29 §2.5: proved given the cited statements, read via ar5iv; not re-read here.] With
  Lemma 29.4(b): **29.A holds at every label with multiplicity-free `π` (incl. `π = ∅`), for KR's ordering**, in every
  minuscule case (types A, D, `E_6`, `E_7`; `E_8` has no minuscule weight), modulo that literature and the identification of
  KR's ordering with 26's colour numbering (not checked, R29 §2.5). Whether the KR word order or its reverse is the monomial
  of a state does not matter (Lemma 29.4(d)).
* [after R29] **What is open: repeated roots.** For `π` with a repeated root, `(f-UT)_π` (unit coefficient of `P(π)` in the
  letter-wise divided projective `Re^{(a_π)}`, and triangularity) is in no source found (R29 §2.5; neither KR, BKM, McNamara,
  Reineke nor Leclerc states it). R29's reductions (not re-checked here): (R1) *products* — `(f-UT)` for the root powers
  `β_k^{m_k}` implies it for `π = β_1^{m_1}⋯β_r^{m_r}`; (R2) *root powers* — `i_{π′} > l(β)^m` for `π′ ⊢ mβ`, `π′ ≠ β^m`, holds as
  soon as `l(β)^m` is the lexicographically smallest good word of degree `mβ` (computed true in six cases, five orders each,
  `checks/R29_minword.py`; not proved). What remains is the unit multiplicity of `P(β^m)` in `Re^{(l(β)⟨m⟩)}`: by Kleshchev
  (arXiv:1210.6556, Lemma 2.28, Prop. 2.31; read by R29 in summary form only) it follows if `l(β)` is an *extremal* word of the
  cuspidal module `L(β)`, which holds when `L(β)` is homogeneous — KR Lemma 8.3 / Prop. 8.4 for KR's ordering in types A, D,
  E (except 12 roots of `E_8`). **This route is not carried out** (needs the exact hypotheses of Kleshchev's Prop. 2.31, a
  proof of (R2), and the ordering identification); for other alphabet orders, homogeneity is not covered by KR §8.
* [after R29] So: **29.A is a conjecture** — equivalent to `(f-UT)`, a theorem at multiplicity-free labels (KR's ordering,
  modulo literature), open at labels with a repeated root (where it is computed in the four cases of §§2.1, 4.7, 4.8, with
  the circularity caveat of §4.7′); Theorem 29.B turns it into a complete recipe, and the certificate makes every output
  trustworthy independently of it.

## 6. D_6 ω_6: certification of the 32 948 classes, and the terms as far as computed

**What is certified, and how** [computed: D_6 ω_6; scripts `29_cert.py`, `29_f4.py`, `29_thresh.py`; logs `29_logs/cert_D6_w6.log`,
`f4_D6_w6.log`, `thresh_D6_w6_part1_levels1-6.log`]:
* **(F2) count:** 22 764 whole-state classes (26 §1.4) + 10 166 integral complements + 18 classes with Laurent coefficients
  = **32 948 = `dim(U(n⁻) ⊗ V(ω_6) ⊗ V(ω_6))_0`** (Webster; 26 §1.4; = `Σ_{γ,γ′} P(β)`, `29_lib.py`).
* **Every class is the class of an indecomposable projective, ~~given positivity and (S)~~ [after R29] by 30 Thm 30.1(d′) and
  Cor. 30.8 (no hypothesis; no WebCB Thm 7.4):** whole classes by Prop. 26.2;
  26's 10 024 complements and r1/r3/r4's 146 by Lemma 26.8 / Algorithm 26.9 (`d(s) = 1`); the 14 shifted-scan classes by
  Lemma 29.1(ii). Distinctness: `[q^0]C′ = I` below. [after R29] By 30 Thm 30.1(c) the 32 948 classes are therefore
  Lusztig's canonical basis `B_0` of `𝕍_0` (the 160 new ones included). Independent checks by R29 (§§1.3–1.5 there): own
  Gram code on 42 of the 160 (12 Laurent, both shift-2 classes) against each other and 42 others, 2667 pairs, all in
  `δ + qℕ[[q]]`; quantum-side cyclotomic projections: every one of the 32 948 classes maps to a canonical-basis element or 0,
  2337 tested non-trivially (54 of the 160, 5 of the 18 Laurent); all 32 948 pairwise distinct (fingerprints).
  [after R29] *Global certificate (R29 §1.2):* the `29_f4.py` check below (`[q^{<0}]C′ = 0`, `[q^0]C′ = I`), with
  Ψ-invariance and integrality of every class, is by itself a complete certificate up to sign (Lemma 26.7 for each class)
  provided negative degrees are checked down to `q^{−2K}` for each class; the largest shift in the family is `K = 2`
  (5 classes), and `29_cert.py` checks the 160 from `q^{−4}`.
* **(F1) to degree 1 and (F4) for the whole family** (`29_f4.py`, all `32 948²` pairs, exact): `[q^{−2}]C′ = [q^{−1}]C′ = 0`,
  **`[q^0]C′ = I`**, `[q^1]C′` symmetric, entries 0/1, 715 130 ordered arrows, **arrow quiver connected**. For the 160 new
  classes also degrees `−4 … 2` (`29_cert.py`): 160/160 rows correct.
* Hence, ~~**given (S)**~~ [after R29: unconditionally, modulo 30's literature], Theorem 26.12(a)–(c) applies to this family
  [after R29: with (F3) in the form (F3′) of 26 §7.1, `c = 32 805`, Prop. 29.3; linearity also by 30 Cor. 30.10(b)]: it is a complete irredundant set of indecomposable
  projectives up to shift, the minimal resolution of the cup is linear in its normalisation, and its terms are
  `E_U(t) = [C′(−t)^{−1}]_{U,c}`. ~~Without (S) the identification of the 10 166 + 18 non-whole classes rests on (S) exactly as
  for sl_7 ω_3 (26 §10.2; R26b §6(iii)): explicit idempotents would remove it, not attempted (klrw products, out of scope).~~
  [after R29, R29-9: deleted — (S) is 30 Cor. 30.8(b); explicit idempotents would now serve only an explicit complex.]
* **Terms, levels `h ≤ 10`** (`29_thresh.py`, the 26_thresh method generalised to Laurent classes; **cover type 32 805**,
  Prop. 29.3; log `29_logs/thresh_D6_w6_cover32805_levels1-10.log`, 43 min, ≤ 1.06 GB; data
  `29_data/terms_D6_w6.json.gz.partial.gz`, Ext coefficients of every type for `h ≤ 10`): totals by `h = 0 … 10`:
  **`1, 124, 677, 1877, 4472, 9069, 17 080, 28 878, 44 410, 62 490, 82 639`** (251 717 summands so far); **no negative
  coefficient; one parity of `h` per type; cover column `1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 3` = the coefficients `1, 1, 1, 2, 2, 3`
  of `P(OGr(6,12))(t²) = ∏_{i=1}^{5}(1+t^{2i})`** — P29.10 holds as far as computed. 28 471 of the 32 948 types occur by
  `h = 10`, among them 106 of the 160 new ones. **Stopped by me at the level-10 checkpoint** (level costs 0 … 841 s,
  growing ×1.3–1.5 per level; levels 11–16 estimated 3–6 h more). Not tested: `E_{14} = E_{16}` (palindromicity), the
  totals, the single summand at `h = 30`. [after R29: superseded — levels 11–16 computed, §6.1.] **Resume:** `cd proofs/checks; python3 22_watch.py --mem-gb 8 --timeout 43200
  --log 29_logs/thresh_D6_w6.log -- python3 29_thresh.py D6_w6 --family 29_data/types_D6_w6.json.gz --cover 32805 --hmax 16
  --threads 4 --out 29_data/terms_D6_w6.json.gz --resume`.
  (The first run with the wrong cover 17 033, `1, 20, 229, 2512, 14 712, 48 950, 124 247, 258 540, 456 519`, is withdrawn,
  §4.9; its cover column `1, 0, 7, 0, 31, …` is what exposed the error.)
* [after R29, R29-8] **Status of the D_6 ω_6 terms:** a theorem **modulo** 25 Cor. 25.7, 30 Thm 30.1(d′) / Cor. 30.8 /
  Cor. 30.10 (linearity, (26.6), palindromicity) and 29's computations (the family, §§4, 6; `29_thresh.py` levels — not
  reproduced in full by anyone); the cover choice `c = 32 805` is proved (Prop. 29.3, two proofs). **Independent
  confirmations (R29 §3.4):** (i) quantum side alone (`R29_qimage.py --terms`, no Gram series): for the 1931 occurring types
  that survive a cyclotomic projection, the Ext polynomial (coefficient of `q(b_T)` in the image of the invariant vector,
  30 Cor. 30.10(c)) equals 29's stored `ext[T]` for `h = 0 … 10`, coefficient by coefficient; (ii) the cover's **whole** column
  `1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1` at `t^0, t^2, …, t^{30}` `= P(OGr(6,12))(t²)` from the quantum side; (iii) the
  totals **124** (`h = 1`) and **677** (`h = 2`) by R29's own brute-force Gram code (`R29_coverrow.py`, `R29_h2.py`), with
  `Ext²(L, L) = 124 − 123 = 1`. So the cover column is known for all `h`; the `h ≤ 16` run is needed for the other types.
  Result of the `h ≤ 16` run: §6.1.
* **Against 26's P26.4 (§10.0) for D_6 ω_6:** types `32 948` ✓; the number of non-whole types is `10 184` as predicted ✓
  (but not all from ≤ 2-defect candidates — that part failed, §3); (i) no negative Ext coefficient — ✓ at the computed levels;
  (ii) one parity per type ✓ at the computed levels; (iv) cover column `= P(OGr(6,12))(t²)` ✓ at the computed levels;
  (iii) palindromicity and (v) Schubert types: only if `h ≤ 16` is reached (see the terms bullet). [after R29: all five
  now decided — §6.1.]
* Stored: the type list `29_data/types_D6_w6.json.gz` (26's canonfast format + `new_laurent`: combinations of states with
  Laurent coefficients), arrows `29_data/arrows_D6_w6.json`, terms `29_data/terms_D6_w6.json.gz` (per type, `h ≤ 16`; the
  checkpoint `….partial.gz` while running).

### 6.1 [after R29, Part A] The D_6 ω_6 terms, all levels [computed: `29_thresh.py`, log `29_logs/thresh_D6_w6.log`; summary `checks/29_termsum.py`, logs `29_logs/termsum_D6_w6_*.log`]

*The run.* The command of the RESUME NOTES (`--cover 32805 --hmax 16 --resume`, 4 threads, watchdog 8 GB / 12 h), resumed
from the level-10 checkpoint at 10:04:26; one job, mine, on a machine shared with front 31's jobs. Level times: `h = 11`:
3630 s, 12: 1608 s, 13: 1320 s, 14: 2312 s, 15: 6048 s (the variation is CPU contention: the exact pair counts grow
×1.1–1.4 per level, 307 M → 684 M); 16: 2177 s (756 M exact pairs). **Finished 14:49, exit 0, 17 102 s, peak 1.26 GB**;
output `29_data/terms_D6_w6.json.gz` (Ext coefficients of every type, `h ≤ 16`).

*Terms by `h`.* Computed for `h = 0 … 15`; **for `h = 16 … 30` by the palindromic symmetry `m_T(h) = m_T(2N − h)` for every type
`T` and every `h` (`N = 15`), which is a theorem: 30 Cor. 30.10(d)** (from 25 Thm 25.6, 30 Thm 30.1(d′) and Cor. 30.8(b); it does
not use 30 Thm 30.7(2), 30 §5.3; = 26 Prop. 26.13(b) with every type `⋆`-fixed, 30 Cor. 30.8(b)):

| `h` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| terms (`= h′ = 30 − h`) | 1 | 124 | 677 | 1877 | 4472 | 9069 | 17 080 | 28 878 | 44 410 | 62 490 | 82 639 | 103 465 | 122 548 | 137 301 | 144 555 | **147 102** |
| types at level `h` | 1 | 124 | 675 | 1627 | 3048 | 4888 | 7165 | 9449 | 11 649 | 13 622 | 14 849 | 15 934 | 16 042 | 16 634 | 16 282 | 16 666 |

i.e. `1, 124, 677, 1877, 4472, 9069, 17 080, 28 878, 44 410, 62 490, 82 639, 103 465, 122 548, 137 301, 144 555, 147 102, 144 555,
137 301, 122 548, 103 465, 82 639, 62 490, 44 410, 28 878, 17 080, 9069, 4472, 1877, 677, 124, 1` for `h = 0 … 30`:
**total 1 666 274 summands** (`= 2·Σ_{h ≤ 14} + T_{15}`), one at `h = 0` (`P′_c`) and one at `h = 30` (`P′_c⟨30⟩`).

*Checks* (`29_termsum.py --schubert` on the level-15 checkpoint, log `29_logs/termsum_D6_w6_levels0-15.log`, and on the final
file, log `29_logs/termsum_D6_w6_final.log`, identical results; the run's own end-of-run checks in `thresh_D6_w6.log` agree):
* **no negative Ext coefficient** at any computed level (the script also aborts on one; none at `h ≤ 15`);
* **one parity of `h` per type** (all 32 948 types; the symmetry `h ↔ 30 − h` preserves parity, so this holds for all `h`);
* **cover column `E_{32805}` = `1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 3, 0, 3, 0, 3, 0` at `h = 0 … 15` = the coefficients of
  `P(OGr(6,12))(t²) = ∏_{i=1}^{5}(1+t^{2i})` at every computed level**; completed, `1,1,1,2,2,3,3,3,3,3,3,2,2,1,1,1` at
  `t^0, t^2, …, t^{30}` — the full Poincaré polynomial, and the quantum-side column of R29 §3.4;
* **every type occurs** (`E_U ≠ 0` for all 32 948, incl. all 160 new and all 18 Laurent ones); first level with `E_U ≠ 0`,
  by number of types: `0:1, 1:124, 2:674, 3:1503, 4:2373, 5:3261, 6:4117, 7:4561, 8:4484, 9:4173, 10:3200, 11:2312, 12:1193,
  13:700, 14:240, 15:32`; 149 distinct Ext polynomials;
* **Schubert types (P26.4(v), 24 Prop. 24.6):** for all 32 Schubert varieties `X_μ` of `OGr(6,12)` the polynomial
  `t^{15−ℓ(μ)}IP(X_μ)(t²)` (IP from 26's parabolic KL code `26_schubert.ip_polys`, imported read-only) occurs among the completed
  Ext polynomials with multiplicity `≥ 2` (top cell `≥ 1`): **32 / 32**;
* **`E_14 = E_16` type by type: holds** (all 32 948 types; level 16 = level 14: 144 555 terms on 16 282 types) — the
  palindromic symmetry tested at the first pair of levels it relates; the cover column at `h = 16` is `3`, as `P(OGr(6,12))`
  requires; no negative coefficient at `h = 16` either.

*Prediction P29.10* (§4.10: no negative coefficient; one parity per type; cover column `1,1,1,2,2,3,3,3` at `h = 0, 2, …, 14`
and `3` at `h = 16`; `E_14 = E_16` type by type; exactly one summand at `h = 30`): **HELD in every part** (no negative
coefficient at `h ≤ 16`; one parity; the cover column through `h = 16`; `E_14 = E_16` type by type; one summand at `h = 30`).
*Against P26.4 for D_6 ω_6* (26 §10.0; its first bullet failed, §3): (i) all Ext coefficients `≥ 0` and every type occurs ✓;
(ii) parity ✓; (iii) palindromic — a theorem (30 Cor. 30.10(d)), tested as `E_14 = E_16` ✓; (iv) cover column ✓;
(v) Schubert types ✓ (32/32).
*Independent check from the quantum group alone* [computed: `checks/29_qcheck.py` = R29's `R29_qimage.py` run unchanged
except for its output path (`29_data/R29qimage_rerun_D6_w6_(1,5,6,5,6).json`; R29's own data file is not overwritten);
log `29_logs/qcheck_D6_w6_h16.log`, 140 s, 1.97 GB, under `22_watch.py`]: in the projection with left red strands
`ω_1, ω_5, ω_6, ω_5, ω_6` (R29 §1.4's largest; 2337 surviving classes, all canonical-basis images), the coefficient of
`q(b_T)` in the image of the invariant vector (`E_T(−q)` by 30 Cor. 30.10(c)) **equals the stored Ext polynomial for
every one of the 2337 surviving types at every level `h ≤ 16`: agree 2337, disagree 0** (no Gram series, no KLRW input
except the state expressions of the classes); the cover's column from the quantum side is again `P(OGr(6,12))(t²)` through
`h = 30`. (R29 had compared `h ≤ 10`.) This covers 2337 of the 32 948 types (7 %); the others are not reachable by
projections to minuscule weights (R29 §1.4).

*Status.* The terms of the minimal resolution of the D_6 ω_6 cup (`OGr(6,12)`) — 32 948 types, 1 666 274 summands, the table
above, every Ext polynomial in `29_data/terms_D6_w6.json.gz` (completed by the symmetry) — are a **theorem modulo** 25 Cor.
25.7, 30 Thm 30.1(d′) / Cor. 30.8 / Cor. 30.10 (linearity, (26.6), palindromicity) **and 29's computations** (the family,
§§4, 6; `29_thresh.py` levels 1–15, not reproduced in full by anyone). Independently reproduced: R29 §3.4 (levels `h ≤ 10`
for 1931 types; the cover's column; the totals at `h = 1, 2`); the quantum-side rerun above extends the type-by-type
agreement to all levels `h ≤ 16` (hence, by the symmetry, all `h`) for 2337 types. Not reproduced independently: the Ext
polynomials of the other 30 611 types at `h ≥ 3`, and the totals beyond `h = 2`.

## 7. Cost estimates for E_6 ω_1 and sl_8 ω_4 (nothing run)

Sizes (26 §1.4): E_6 ω_1 50 604 simples, 40 051 whole classes (deficit 10 553), 16 + 2 strands; sl_8 ω_4 97 301 simples,
64 598 whole classes (deficit 32 703), 16 + 2 strands; D_6 ω_6: 32 948, 22 764, 15 + 2. One more black strand roughly doubles
the kernel's mask space (`2^L`), and pair counts scale like the square of the number of types: factors ≈ 2–4 per pair and
`(50 604/32 948)² ≈ 2.4`, `(97 301/32 948)² ≈ 8.7`. Measured D_6 ω_6 costs of this front (one job at a time, 2–4 threads):
26's Algorithm 26.9′ 12 min / 1.1 GB; leading states without shifts + `[q^0]` test 2 min / 1.7 GB; 24 alphabet orders 15 min /
2.7 GB; the shifted recipe on the 27 471 shifted leading states ≈ 2 h in total over several runs (≤ 5.9 GB before the
memory fixes, ≤ 1.9 GB after); (F1)/(F4) 7 min / 1.9 GB; the unit-triangularity test of all 32 948 labels 89 min / 5.5 GB;
terms levels 1–8 see §6. Estimates (order of magnitude, not measured):
| step | E_6 ω_1 | sl_8 ω_4 |
|---|---|---|
| 26.9′ completion (≤ 2-defect candidates) | 0.5–1.5 h, 2–4 GB | 2–6 h, 6–12 GB (above the 8 GB cap: needs blocking) |
| leading states, unshifted + shifted recipe | 2–5 h, 4–8 GB | 8–20 h, column cache > 8 GB unless trimmed |
| (F1)/(F4) (`29_f4.py`) | 0.5–1 h | 2–4 h |
| terms (`29_thresh.py`, levels ≤ N + 1 = 17) | ≈ 2.5–5 × the D_6 ω_6 run (§6) | ≈ 10–30 × the D_6 ω_6 run |
Front 27's canonical-basis code (`27_cb_run.py`, dense `Ψ` matrix at 28 points mod p): measured 2.2 GB / 138 s (1120
elements) and 4.5 GB / 319 s (1630) — memory ∝ `n²`, time ≈ `n³`; for D_6 ω_6 (`n` = 32 948) that is ≈ 400 × 4.5 GB ≈ 1.8 TB
and ≈ 8000 × 319 s ≈ a month: **not feasible as written** (it would need the weight-block / sparse structure of `Ψ`); I did
not run it.

## 8. Status

**[after R29] Status after R29 — supersedes the lines below where they differ (those are kept, with marked corrections).**
Refereed in `R29_referee.md`: no mathematical error in Lemma 29.1, Theorem 29.B, Prop. 29.3 or the D_6 ω_6 type list (as far
as tested); errors of scope, framing and evidence (E2–E4, E6), repaired here.
* **Proved, unconditional modulo 30's literature** (positivity and self-duality are 30 Thm 30.1(d′), Cor. 30.8(a),(b); no
  WebCB Thm 7.4): Lemma 29.1 (with the shift bound (0) and the sign remark); the soundness of the procedure without 29.A;
  Theorem 29.B given 29.A; the §3 consequences (Lemma 26.8).
* **Proved:** Lemma 29.4 (29.A ⟺ `(f-UT)`; the red strands contribute nothing) — given 30 Thm 30.1(b),(c), Lemma 30.5,
  Prop. 30.6; checked line by line here.
* **Proved:** Proposition 29.3 (cover = 32 805, label `(ν, 0, ∅)`), two proofs (§4.9): given 24 Prop. 24.1, KIHRT Lemma 7.3,
  30 Thm 30.1(d′) and a computed decomposition (first proof) or the computed projection `p_0` (second proof, R29 §3.1, also
  KIHRT Thm 4.38); the general form `Ae_{s_c} ≅ P′_c ⊕ Q`, `T^+ ⊗ Q = 0`, for every minuscule pair.
* **Theorem modulo literature (KR Thm 7.2(ii), §6.1/Prop. 8.4; VV Thm 4.5) and the ordering identification:** 29.A at every
  label with multiplicity-free `π`, for KR's ordering (§5, Lemma 29.4(b)).
* **Open:** 29.A at labels with a repeated root (a proof route via homogeneous cuspidals and extremal words, not carried out;
  §5). **Computed** there: every label of sl_6 ω_3, D_5 ω_5 (three orders), sl_7 ω_3, D_6 ω_6 — genuine tests at 177, 353,
  1955 and 13 013 repeated-root labels respectively; at D_6 ω_6 partly circular at 158 of the 160 new labels (2 of them with a
  repeated root, types 32 836, 32 933, which have no independent evidence) (§4.7′).
* **D_6 ω_6 family:** 32 948 classes = the indecomposable projectives = `B_0` (30 Thm 30.1(c)), given 29's computations
  (certificate; `29_f4.py`). **D_6 ω_6 terms (§6.1): 1 666 274 summands** (levels `h ≤ 15` computed, the rest by 30 Cor.
  30.10(d)); a theorem modulo 25 Cor. 25.7, 30 Thm 30.1(d′)/Cor. 30.8/Cor. 30.10 and 29's computations.
* **Independent checks by the referee (R29 §7; own code, exact):** the three threshold self-pairings `[q^0]G_{s_cs_c} = 2` and
  nine controls (`R29_selfpair.py`); own brute-force Gram code vs. the C kernel, 700 pairs, 0 mismatches (`R29_kcheck.py`); the
  Gram certificate on 2667 class pairs of a sample with 42 of the 160 (`R29_gram_sample.py`); canonical-basis membership via
  cyclotomic projections for all 32 948 classes, 2337 non-trivially (54 of the 160, 5 of the 18 Laurent), validated on the
  sl_6 ω_3 and D_5 ω_5 families (`R29_qimage.py`); the cover = 32 805 via `p_0`; the cover's full Gram row against all
  32 948 classes (124 arrows, `Ext²(L, L) = 1`; `R29_coverrow.py`); the `h = 2` total 677 (`R29_h2.py`); the quantum-side Ext
  polynomials of 1931 occurring types (`h ≤ 10`) and the cover's full column (`h ≤ 30`); 29.A in sl_6 ω_3 in three orders
  with an independent check of the good words (`R29_lead.py`); condition (R2) in six cases (`R29_minword.py`); pairwise
  distinctness of all 32 948 classes (`R29_distinct.py`). **Not checked by the referee:** the full `32 948²` (F1)/(F4) run; the
  canonical-basis membership of 106 of the 160 by a test independent of the Gram series; 29's terms for `h ≥ 3` beyond the
  1931 types; 29.A in D_5 ω_5, sl_7 ω_3, D_6 ω_6 with independent code; a proof of 29.A.
* **Bookkeeping (R29-10):** STATUS row 29 / row 26 — for the coordinator (not edited here).

**Proved** (full arguments above; standing facts: basis theorem, positivity 24 Thm 24.2, (S) where said) [after R29: "given positivity and (S)" below now reads "by 30 Thm 30.1(d′), Cor. 30.8"; "(F3) as used by 26" in Prop. 29.3 reads "24 Prop. 24.1 + KIHRT Lemma 7.3"]:
* Lemma 29.1 (level algorithm, residual certificate, sign, `r = 0` criterion) — given positivity and (S) for (i), (ii).
* Theorem 29.B — given positivity, (S) and Conjecture 29.A for the case; and the soundness statement without 29.A.
* The consequences in §3 (at least 84 of the 160 types occur in degree 0 of no ≤ 2-defect candidate) — given Lemma 26.8.
* Proposition 29.3: the projective cover of the D_6 ω_6 cup is the complement type 32 805, not the whole class 17 033 —
  given (F3) as used by 26, the cyclotomic vanishing of `L`, positivity and the computed decompositions (§4.9).

**Found wrong elsewhere (reported, not edited):** 26's (F3) in the form "`g_c = e_{s_c}`" and the remark after Prop.
26.13(a) that `Ae_{s_c}` is indecomposable in all computed cases: false for D_6 ω_6, and the cover state is not whole for
E_6 ω_1 and sl_8 ω_4 either (§4.9); 26's D_6 ω_6 terms run (and my first one) used the wrong cover column. [after R29:
now repaired by marked edits in 26, 27, 30 (R29 §6, P-26.1–4, P-27.1, P-30.1).]

**From the literature** [lit, read by the sub-agent in the arXiv sources]: KR Thm 7.2(ii), Lemma 6.2, Prop. 8.4 (highest words,
multiplicity `∏[n_k]!`); Leclerc Prop. 25 (good Lyndon words); BKM Lemma 3.10, Thm 3.11 (divided powers of *standard*
modules); Reineke math/0104284 Thm 2.2, Prop. 5.4 (unit-triangular monomials, quiver-adapted); Webster 1309.3796 Prop. 4.39,
Cor. 5.23 (`K_0(T̃)`, standard stratification). **No source for the leading-state rule with red strands, nor for the
canonical-basis identification of `T̃`'s projectives** (also front 27 §10.8). [after R29: **out of date** — the
identification is 30 Thm 30.1(c), and the red strands contribute nothing (Lemma 29.4); for multiplicity-free `π` the rule
is KR's theorem (§5).]

**Computed** (exact; no KLRW product; all through 26's kernel of Lemma 26.1):
* Conjecture 29.A (unit-triangularity of the V2 leading states): sl_6 ω_3 (1120/1120, natural and reversed order), D_5 ω_5
  (1630/1630, three orders), against families certified by explicit idempotents (26) and equal to Lusztig's canonical
  basis (27 §10); the block `(λ, λ′)` of every label = Lusztig's label of the element (27's data). **sl_7 ω_3: 7914/7914**
  (against 26's family, itself given (S)); **D_6 ω_6: 32 948/32 948** (against the completed family, given (S)). [after
  R29: "given (S)" void, 30 Cor. 30.8(b); at D_6 ω_6 partly circular at 158 of the 160 new labels, §4.7′.]
* D_6 ω_6: **the 160 missing types, found and certified given (S)** (§§4, 6): count = Webster's, (F1) to degree 1 and (F4)
  for the whole family, (F1) to degree 2 for the 160; terms with the correct cover: §6. [after R29: certified unconditionally
  modulo 30's literature.]
* V1 (root-block division) is not integral for 29 / 74 labels; letter-wise V2 is (§2.1).

**Conjectured:** 29.A in general [after R29: open only at labels with a repeated root, §5]; ~~that the 160 D_6 ω_6 classes are Lusztig's canonical-basis elements (front 27's
equality holds in seven smaller cases; not computed here, 27's code does not scale, §7)~~ [after R29: a theorem, 30 Thm
30.1(c) — the certified classes are classes of indecomposables, hence elements of `B_0`; independent quantum-side check of
54 of the 160 in R29 §1.4].

**Failed predictions (as prominent as the successes):** P29.1 (V1: divisibility by `κ′` fails); P29.3 (leading states of
complement types are mostly *unshifted*: 8/117, 15/76); P29.4 (24 alphabet orders of unshifted leading states do not
finish D_6 ω_6: +1 only); P29.7 only partly (the count was reached, but with a `[q^0]` pass in between and not strictly in
label order); my guess that the last types sit at `|γ′| ≥ 7` (r5: nothing there). P26.4 for D_6 ω_6 remains failed as
a statement about 26's candidate set (its first bullet); the family is now complete by a different method.

**Not checked / not done:** ~~the D_6 ω_6 terms for `h = 11 … 16` (hence palindromicity, the totals and the single summand at
`h = 30` — P29.6 / P29.10 held only as far as `h ≤ 10`)~~ [after R29: done, §6.1 — 1 666 274 summands]; an explicit idempotent for the cup's cover type 32 805
(`g_{s_c} − ε_{17033}`), which (F3) in 26's form would want [after R29: no longer wanted — (F3′) of 26 §7.1 needs only
`L` a quotient of `P′_c`]; explicit idempotents for the 10 166 + 18 non-whole D_6 ω_6 types (would remove (S); klrw products)
[after R29: (S) is 30 Cor. 30.8(b); idempotents would serve only an explicit complex];
the comparison of my `π` labels with 27's `B(∞)` indexing [after R29: and with KR's — needed to identify the computed
bijection with `U_{KR}` of §4.7′]; any
proof of 29.A [after R29: at repeated-root labels; the route of §5 not carried out]; E_6 ω_1, sl_8 ω_4 (estimates only, §7).

## 9. Scripts and data (all `checks/29_*`; nothing of `26_*` edited; `26_*` modules imported read-only: `26_whole`, `26_kern` (C kernel), `26_terms`, `26_isocount`, `26_canon_dfs`)

| script | what | validated on |
|---|---|---|
| `29_lib.py` | root data, Kostant partitions, minuscule paths, labels, good Lyndon words (any alphabet order), KR words, V1/V2 leading states, the order `◁` | label count = Webster's in 6 cases; Lyndon words of A_5 (natural/reversed) by hand |
| `29_tri.py` | dense unit-triangularity test against a complete stored family (small cases) | §2.1 |
| `29_tri2.py` | the same test at scale (level algorithm, `29_shift.Shift`), + sampled residual-norm check | D_5 ω_5: identical to `29_tri.py` |
| `29_fam.py` | families of classes with Laurent coefficients; exact pairings `[q^e]⟨b_T, m_s⟩` at scale (cached series factors, checked = `26_whole.Sseries`) | through the scripts below |
| `29_complete.py` | Algorithm 26.9 with leading states (+ extra candidates) as candidates, `[q^0]` certificate (Lemma 26.8) | D_6 ω_6 runs §4 |
| `29_leadvar.py` | V2 leading states for several alphabet orders, unshifted ones kept | — |
| `29_resgraph.py` | `[q^0]` Gram of `d = 2` residuals (graph of unknown types) | — |
| `29_shift.py` | the level algorithm / residual / norm certificate (Lemma 29.1) for shifted candidates | sl_6 ω_3: 8 removed classes recovered exactly (`29_cmpcls.py`), norm = direct state-pair norm |
| `29_cmpcls.py` | compare two lists of classes by the full pairing | — |
| `29_cert.py` | (F1) rows of new classes against the whole family, degrees `−4…2` | — |
| `29_f4.py` | (F1) to degree 1 and (F4) for a whole family (Laurent columns separately) | sl_6 ω_3: 13 772 arrows = 26's, both families |
| `29_cmp27.py` | my labels vs front 27's canonical-basis labels (read-only use of `27_data`) | — |
| `29_labels160.py` | labels of the types beyond index `n0` from a `29_tri2.py` output | — |
| `29_thresh.py` | terms (26.6) for families with Laurent classes (generalises `26_thresh.py`) | sl_6 ω_3: Ext multiset = 26's (integral and Laurent families) |
| `29_circ.py` [after R29] | source state of each of the 160 vs. the leading state of its `◁`-label; `π`-shapes of all labels (D_6 ω_6, sl_7 ω_3) — §4.7′ | stored data only; log `29_logs/circ_D6_w6.log` |
| `29_termsum.py` [after R29] | summary and checks of a `29_thresh.py` output (totals, palindromic completion by 30 Cor. 30.10(d), negativity, parity, cover column, `E_{N−1} = E_{N+1}`, occurring types; `--schubert`: P26.4(v) with `26_schubert.ip_polys`, read-only) — §6.1 | completion branch exercised on synthetic data; agrees with `29_thresh.py`'s own end-of-run checks; logs `termsum_D6_w6_{levels0-15,final}.log` |
| `29_qcheck.py` [after R29] | runs R29's `R29_qimage.py` unchanged except for the output path (R29's data not overwritten) — §6.1 | log `29_logs/qcheck_D6_w6_h16.log` |

Data (`checks/29_data/`): **`types_D6_w6.json.gz` — the complete D_6 ω_6 type list** (26's canonfast format: `whole`,
`new` = integral combinations, plus `new_laurent` = combinations with Laurent coefficients `{exponent: coefficient}`);
**`terms_D6_w6.json.gz`(`.partial.gz`)** — Ext coefficients of every type for the computed levels; `arrows_D6_w6.json`
(`[q^1]C′`); `cert_D6_w6.json`; `tri2_D6_w6.json.gz`, `tri2_A6_w3.json.gz` (label → type and the decomposition of every
leading state); `labels160_D6_w6.json`; `canonfast_D6_w6_left.json` (the 38 leftovers); `canonfast_D6_w6_rerun.json.gz`
(= 26's file); `tri_*.json.gz` (small cases); `complete_D6_w6_r{1,2,3,4}.json.gz`, `shift_D6_w6_ck15000.json.gz`,
`shift_D6_w6_r{5,6}.json.gz`, `shift_D6_w6_r6_ck500.json.gz` (intermediate families); `extra_D6_w6_r3.json`,
`left_D6_w6_r3.json`, `leadvar_D6_w6_24.json`, `shifted_lead_D6_w6{,_tail7,_mid}.json` (candidate lists);
`resgraph_D6_w6_r{2,3}.json`; `shift_validate_A5_w3.json.gz`. Logs in `checks/29_logs/`.
