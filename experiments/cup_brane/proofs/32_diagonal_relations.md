# 32 — The diagonal quadratic relations of the basic algebra (relations among the 2-cycles at a type)

## REVISION NOTES (after R32)

*Fixer for the referee report `R32_referee.md`, started 2026-12-01 ≈ 18:15. Every changed passage below is marked
"[after R32]". Results that are the referee's, not the author's, are labelled **[computed by the referee]** and cited to
`R32_referee.md` (section) and its scripts `checks/R32_*.py` / logs `checks/R32_logs/`; they were not re-derived here. Before
quoting a number of the referee the fixer read the last lines of the corresponding log. No new computation was made for
this revision; no git command was run (statements about commit times are the referee's, R32 §5). Withdrawn or weakened
statements are kept in place, marked. Status of each item (ticked off as done):*

* R1 (combination with R31's certificate) — **applied** (§0 bullet "Relation to the referee's report on 31"; §6(iv) bullet
  "Does the combination close the gap?" and the Rule G bullet). The old conclusion is kept struck through and marked
  withdrawn. Checked: the four logs `R32_logs/combo_{A5_w3,D5_w5}{,_norule}.log` (last lines: rounds [455, 181, 1, 0],
  still unknown 0; rounds [583, 107, 0], still unknown 0; without the rule 0 newly certified in both) and the script
  `R32_combo.py` (it uses only pairs whose other end is known; it decides `Z_W ⊂ D(T)` / `D(T) ⊂ Z_W` with the stored
  `D(T)`; off-diagonal relations from R31's stored relation spaces). The referee's argument (only `D(T)⊗α_{TW}` and
  `α_{TW}⊗D(W)` are diagonal rows at `(T, W)`) is right. Caveats stated as the referee states them; *added by the fixer:*
  deciding membership from `C′` also uses `dim D(T) = |N(T)| − [q²]C′_{TT}` (2-cycles span `B_2(T,T)`) and
  `dim A_3 = [q³]C′` at the pairs used, both computed, not proved. STATUS row 32 is not edited here (not this fixer's file).
* R2 ("What this means for the resolution") — **applied** (§0): old paragraph struck through and kept; replaced by the
  referee's wording verbatim, not strengthened; added only the weakening caveat of R32 Errors 2(iii) (`λ = 1` computed).
  Checked: the three reasons of R32 Errors 2 against the text (inversion arrows need `Φ_{TU}Φ_{UT}`, §4 Algorithm 32.9;
  Conj. 31.3 and Rule G are computed rules, 31 §3; the counts 463 / 930 match `R32_logs/scope.log`).
* R3 (certificate for P32.2; exactness of Algorithm 32.9) — **applied** (§4: new bullet "Certificate for P32.2" under Rule
  32.8 with statement, hypotheses and proof; a note on what `32_locrule.py` actually tested; Algorithm 32.9's "`≥ |N(T)|`
  random integer points" struck and corrected; §0 "Not covered"; §7). The certificate's logic was checked by the fixer
  (the chain of inequalities and the kernel argument are elementary; it needs `Φ_{TU} ≠ 0` and `[q^1]C′_{TU} = 1` at every
  arrow at `T`, which R32 §1 states for Rule 32.8 and which the fixer made explicit in the statement). The results are
  reported as **computed by the referee**; checked against the last lines of `R32_logs/rule_*.log` (34 / 124 / 143 / 449 /
  561; sl_6 ω_3 463 and 540; D_5 ω_5 270 + 321 + 339 = 930 and 250 + 199 + 175 = 624; controls 919/924 and 313/344 as
  sums over the three D_5 ω_5 logs).
* R4 (hypothesis `[q^1]C′_{TU} = 1`) — **applied** (Lemma 32.1: general form `#{D : δ(D) = 1} = [q^1]C′_{TU}`, none with
  `δ ≤ 0`, and "exactly one" under (F5); Prop. 32.4: hypothesis (H4) for (b), (c) and its use in the proof marked; Rule
  32.8 status bullet; §7 "Proved": (F5) added to the standing facts). Checked: the proof of Lemma 32.1 indeed ends with
  `= [q^1]C′_{TU} = 1`, and Prop. 32.4(b) uses `dim Hom¹ = 1`; (F5) as stated in 26 §7.1. The referee's confirmations
  quoted with Lemma 32.1 were checked against `R32_logs/prop_*.log` ("L1 brute … exactly one δ=1 coset": 180 / 948 / 1126 /
  4412) and `R32_logs/scope.log` (arrow counts of all seven cases; `R32_scope.py` asserts uniqueness at each arrow).
* R5 (Lemma 32.0 = dimension formula) — **applied** (§1, after the proof of Lemma 32.0; second option of R5: the explicit
  candidate basis added as a statement **computed by the referee**). 32's own text never called Lemma 32.0 a basis; the
  word occurs in the brief / STATUS row 32, which this fixer does not edit. Checked against `R32_logs/basis_*.log` ("basis
  certified by identity components": 34, 124, 143, 449, 561, 200, 200; every `δ = 2` coset element of element degree 2:
  15, 112, 134, 601, 788, 480, 534) and the docstring of `R32_basis.py` (definition of `Ψ_D`). Also added the reading of
  "the `#runs` part" suggested in R32 §1 (ii).
* R6 (§1 (ii) "without dots") — **applied** (§1 (ii): struck, replaced by the referee's wording, with the counts). Checked
  against `R32_logs/cosets*.log` ("δ=2 cosets occurring with dots" / "with exactly one basis braid": 0/15, 26/112, 24/134,
  254/601, 284/788, 1244/2317, 2836/4065; "types with a braid term outside identity / δ=2 cosets: 0" and "types where
  some δ=2 coset does not occur: 0" in every case). The RESUME NOTES' summary of stage 1 does not say "without dots"; left
  as is.
* R7 (missing proof lines) — **applied**; **all three supplied lines verified by the fixer**, hence tagged [proved]:
  (i) Lemma 32.C: the struck "delicate point" sentence replaced by the orientation argument (`f·ψ_{i_1}⋯ψ_{i_L} =
  r^L∂_w f`, `w` the diagram's bijection; block reversal `w = w_0∘w_0^K`, minimal in `w_0S_K`); checked, including the
  `n = 2` sign of the classical identity and that the inverse bijection is the block reversal of the reversed composition
  (what the author's negative control detects). (ii) §2: pieces are intervals in `s` and in `t` (monotone map, interval
  preimage). (iii) after Lemma 32.2: `ψ_dψ_{w^U}` is reduced — R32 §1 states it with the one-line reason "the inversions
  of `w^U` are not inversions of `d`"; the fixer wrote out the strand argument. Also checked R32 §1's extra line for
  Lemma 32.A (`c ∈ {0, 1}` from `g² = g`, `c = 0` contradicts faithfulness): it is what 32's proof already says; not
  changed.
* R8 (hypotheses of Prop. 32.4; "identity component") — **applied** (§3: new paragraph "Hypotheses of Prop. 32.4,
  explicitly" before the proposition — (H1) stored whole states and idempotents of Lemma 32.A's form, (H2) non-zero
  parameters, (H3) inversion-free run-minimal `d`, (H4) for (b), (c) only: arrow with `[q^1]C′ = 1`; "(a) needs neither the
  arrow nor `[q^1]C′ = 1`"; the identity component defined by the coset decomposition with Artin's/Dedekind's lemma and its
  dependence on the chosen state; a pointer to the referee's confirmation after the proof). Checked: (a)'s proof uses only
  Lemmas 32.A, 32.B, 32.C, the interval property and Dedekind's lemma, nothing about the arrow; the numbers of the pointer
  against `R32_logs/prop_*.log` ((a)/(b)/(c): 180, 924, 1110, 4274, 640).
* R9 (full sl_6 ω_3 result; blind status) — **applied** (§0 item 1 and "Tests"; PREDICTIONS, after P32.4; §5 sl_6 ω_3;
  §7 "Computed" and "Predictions and outcomes"). Checked the full result against the last lines of
  `32_logs/phirule_A5_w3.log` (11 526 arrow pairs, `Φ ≠ 0` and degree ok at all; λ = 1 at 648 inversion + 10 878 other
  arrows). The blind / author's-word classification is copied from R32 §5; the fixer could not re-check commit times (no
  git command allowed) and says so. sl_5 ω_2 made a finding case for P32.4. *Found by the fixer:* the element-level run on
  sl_4 ω_2 ("30/30", R32 §3) has no log in `R32_logs/`; it is not quoted as a referee result here (the operator-level
  check on all 180 arrows of sl_4 ω_2 is, `prop_A3_w2_params.log`).
* R10 (smaller overstatements, R32 Errors 9) — **applied**: `λ_{TU}λ_{UT}` put into the §0 formula (item 2, old formula
  kept with the explanation); "merges give … braid parts (Cor. 32.6)" restricted (§0 item 2); "braid parts only from merges"
  restricted to inversion-free arrows (§0 item 3, §4(2)); "explains" → "is consistent with" (§0 item 3; §4(1) already said
  it correctly, the §4 heading left as is); "full rank at all 150 types" → 64 / 95 types with all 2-cycles (§0 "Tests");
  Cor. 32.6 "braid part" → "non-zero component on `(a b)`" (old wording struck). Also marked the RESUME NOTES' "merges
  give braid parts". Checked: 64 / 95 against §5 and `R32_logs/sample.log` ("covered types", sample: 64 resp. 95);
  Cor. 32.6 confirmation against `R32_logs/cor.log` (56, 258).
* R11 (reduced word of `d`) — **applied**, both options (§2 Definition: bubble sort kept explicitly as part of the
  definition, and the referee's test reported as **tested, not proved**; pointer in Finding 32.7; §7). Checked:
  `R32_logs/prop_*.log`, lines "Phi independent of the reduced word of d (inv1/inv2)": 16; 10; 76 + 16 = 92; 61 + 13 = 74;
  total 192; "(inv0)": 48, 333, 463, 1701, 410. *Added by the fixer:* for inversion-free `d` the independence is a
  consequence of Lemma 32.B ("for any reduced word") and faithfulness, and `ψ_{w^U}` is word-independent in all cases
  (one colour per run, Demazure braid relations); only the word of `d` at inversion arrows is open.
* R12 (P32.3′) — **applied** (PREDICTIONS, after P32.3′; §0 "What failed"; §3 after Finding 32.7: existence of the
  constant, with the argument, and its dependence on `s′`; Algorithm 32.9's parenthesis; §5 sl_6 ω_3 and D_5 ω_5; §7).
  Checked against the last lines of `R32_logs/inv_A5_w3.log` (pairs: `−1` 204, `+1` 56; first alternative: `−1` 204,
  `+1` 8; "κ DEPENDS on the alternative: 48"; `ncc = 2`: 16), `inv_D5_w5.log` (pairs `−1` 390, `+1` 218; first alternative
  `−1` 390, `+1` 18; DEPENDS 152 + 24; `ncc = 2`: 105), `inv2_*.log` (same counts), `inv_D4_w1_params.log`
  (`−r_1r_2t_{12}t_{21}` at 12). From these: sl_6 ω_3 228 = 156 + 8 + 48 + 16, D_5 ω_5 513 = 214 + 18 + 176 + 105. The
  existence argument (R32 §7) was checked by the fixer; it needs `[q^1]C′_{TU} = 1` (added). Also checked in
  `32_inversions.py` that the author's count used the first alternative only.
* Blocks added in §7: "[after R32] Confirmed independently by the referee", "Computed by the referee, not by me",
  "Withdrawn or corrected after R32"; §0 and §7 brought into line; RESUME NOTES entry added.

**Revision finished 2026-12-01 ≈ 18:40: all twelve items applied, none declined.** Nothing in R32 was found wrong in
substance; every number quoted from it matched the last lines of its log. Small points found by the fixer (all recorded
where they apply): (a) the element-level `λ` check on sl_4 ω_2 ("30/30", R32 §3) has no log in `R32_logs/`; (b) the
certificate of R32 §4 and the existence of the P32.3 constant (R32 §7) also need `Φ_{TU} ≠ 0` and `[q^1]C′_{TU} = 1` at the
arrows involved — R32 states these for Rule 32.8 (§1) but not in §§4, 7; added to the statements here; (c) in R32 §6,
reading the membership of `Z_W` and the types with `D(T) = 0` from `C′` uses the computed facts "2-cycles span `B_2(T,T)`"
and `dim A_3 = [q³]C′`; (d) independence of the reduced words is not only tested but proved for inversion-free moves
(Lemma 32.B), so R11's "tested, not proved" concerns only the word of `d` at inversion arrows. Only this file was edited;
nothing was run; nothing of the fixer's is running.

## RESUME NOTES (keep at the top; saved after every finished stage)

*Started 2026-12-01 (resumed after a network cut during the reading phase; nothing was on disk before this file).*
* **Done:** reading (README_FOR_PROVERS; 31 whole file; 26 §§0, 1.1–1.2, 4, 7.1, 12′; STATUS rows 26, 30, 31; scripts
  `31_rel.py`, `26_koszul4.py`, `23_laur.py`, `alg.py`, `26_koszul.nh_idempotent`).
* **Data (read-only, not mine):** product pickles of all 2-paths over the Laurent ring in
  `SCRATCH/31_parts/{A3_w2,A4_w2,A5_w2,D5_w1}_part_*` and `SCRATCH/koszul4_parts/{D4_w1_part_*_of_2,A5_w3,D5_w5}`,
  SCRATCH = `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`.
  Loader: `31_rel.load_parts`. Element keys: `((braid word, right state implicit), dot exponent tuple at the LEFT state)`,
  dot variables `x_c_i` = the i-th strand of colour `c` from the left (klrw `index_among_same_color`).
* **Stage 1 (first part) done, 14:09 (file times):** `checks/32_cycles.py CASE` run on A3_w2, D4_w1, A4_w2 (seconds each; output
  `checks/32_data/cycles_CASE.json`). Findings (whole types): rank of the 2-cycles = `#runs + #{double cosets with δ = 2}` at
  every type; the braid terms of the 2-cycles lie exactly in the `δ = 2` double cosets, each of which contributes a single klrw
  basis braid; those cosets are exchanges of two singleton strands of one colour, or simultaneous exchanges of two colours.
  Arrows lie in one double coset each; split / neutral moves give pure-dot 2-cycles, merges give braid parts [after R32:
  most merges, not all — 24 + 24 merge-and-split moves of D_4 ω_1 / sl_5 ω_2 give none, §4(2)]
  (`checks/32_moves.py`, logs `32_logs/moves_{A3_w2,D4_w1,A4_w2}.log`).
* **Tool:** `checks/32_loc.py` = localized polynomial representation (01 Def. A.2, right action), operators
  `{substitution: rational function}`; validated: operator(product) = composite of the arrow operators for 300 random 2-paths
  of sl_4 ω_2 (parameters kept) and 300 of D_4 ω_1 (parameters 1), 0 mismatches, control (2× product) detected 46/46, 44/44
  (`checks/32_check_loc.py`, log `32_logs/check_loc_A3_w2.log`; the D_4 ω_1 run was with the same code from the scratchpad).
* **Localization rule found (14:10–14:23, file times of `32_data/locrule_*`)** on sl_4 ω_2 (all parameters kept), D_4 ω_1, sl_5 ω_2 (parameters 1):
  `checks/32_locrule.py CASE`, data `32_data/locrule_CASE.json`; exact with `κ = 1` for every arrow without a same-colour
  inversion (176 + 4 zero / 180; 909 + 15 / 948; 1106 + 4 / 1126); the 24 / 16 failures in D_4 ω_1 / sl_5 ω_2 are exactly the
  arrows with a same-colour inversion; at their run-free end another state of the class of `U` removes the inversion and the
  rule holds with `κ = −1` (`SCRATCH/32_parts/t_alt.py`); identity components have the rank of the 2-cycles at every type.
* **Predictions P32.1–P32.3 recorded at 14:29**, P32.4 at about 14:35, P32.3′ at 14:46 (section PREDICTIONS below).
* **Written (§§1–4):** Lemma 32.0, 32.1, 32.2, 32.A–C, **Prop. 32.4 (localization rule, proved for inversion-free moves)**,
  Cor. 32.5–32.6, Findings 32.3 (canonical arrow = push–pull `Φ_{TU}`), 32.7, Rule 32.8, the coefficient-2 example.
* **Outcomes (all in §5):** P32.1 and P32.2 held on D_5 ω_1, sl_6 ω_2 (all) and on 150-type samples of sl_6 ω_3, D_5 ω_5;
  P32.3 failed (two-inversion arrows) → P32.3′, which held on sl_6 ω_2 and the sl_6 ω_3 sample but failed on D_5 ω_5 (18 of
  513); P32.4(a) held on D_5 ω_1, sl_6 ω_2 (all) and both samples [after R32: and on all of sl_6 ω_3; P32.3′ also fails on
  all of sl_6 ω_3 and is ill-posed where `U` has several alternative states — R32 §7, §5 below]. Side question (i) (`32_rescale.py`): no normalization makes
  all relations ±1 in D_4 ω_1 (agrees with R31 §1.2). Coordinator's message on R31 (about 15:31) handled in §6(iv) and §0.
* **State at hand-back (about 15:45):** write-up complete (§§0–7). Still running then: `sh checks/32_batch_phi_triple.sh`, at
  its first part `32_phirule.py A5_w3 --nocycle` (all 11 526 arrows between whole types of sl_6 ω_3; log
  `32_logs/phirule_A5_w3.log`; small memory; pid 87430 under watchdog 87428). Its second part (full D5_w5, hours) will not
  run: I stopped the batch shell itself at 15:41 (the running A5_w3 job was not touched); the D_5 ω_5 sample result stands. The A5_w3 run finished at about 15:57 (after the
  hand-back): P32.4(a) holds for all 11 526 arrows between whole types of sl_6 ω_3 (648 with inversions); entered in §5.
  **Nothing of mine is running now.**
* **To resume / extend:** every test is rerunnable from `checks/32_*.py` (usage lines in the docstrings); the product pickles
  are read-only inputs (regenerable, see 31's RESUME NOTES). Natural next steps: a selection rule for the coset of the
  arrows to complement types (§4, exploratory), a proof of P32.2 (injectivity of the identity component).
* My own temporary files: `SCRATCH/32_parts/` (exploration scripts only; everything cited is either stored under `checks/32_*`
  or named as a scratch script).
* **[after R32] Revision (2026-12-01, ≈ 18:15–18:40):** repairs R1–R12 of `R32_referee.md` applied by a fixer; see REVISION
  NOTES at the top. Main changes: the conclusion "combining with R31's certificate does not close the gap" is withdrawn
  (§0, §6(iv)); "What this means for the resolution" replaced by the referee's wording (§0); a products-free certificate for
  P32.2 added under Rule 32.8 and Algorithm 32.9's exactness claim corrected (§4); hypothesis `[q^1]C′_{TU} = 1` made
  explicit (Lemma 32.1, Prop. 32.4, §7); P32.3′ fails also on all of sl_6 ω_3 and its constant depends on the alternative
  state (§§0, 3, 5, 7). Only this file was edited; nothing was run; nothing of the fixer's is running. Natural next steps
  now: a proof of P32.2 (R32 §4's residue route); the joint propagation of signs and uncovered diagonal relations near the
  complements (R1); D_6 ω_1 (R2).

## PREDICTIONS (P32.1–P32.3 recorded 2026-12-01 between 14:28:38 and 14:29:09 — `date` calls just before and just after — i.e. before the first test run started at 14:29:12, and before any script of this front was run on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5;
found on sl_4 ω_2, D_4 ω_1, sl_5 ω_2 only; at that time `32_data/` held only `cycles_*` and `locrule_*` of those three cases)

Notation. `T, U` whole types joined by an arrow, `s_T, s_U` the stored states. The **move** is the unique double coset `D`
of colour-preserving bijections `s_T → s_U` with `δ(D) = 1`; `d` its run-minimal representative; `K` the pieces (strands of a
`T`-run going to one `U`-run). `E_{TU} = Π_{p<q, d(p)>d(q), different colours} Q_{s_p s_q}(y_p, y_q)`;
`e^T_K = Π (y_p − y_q)` over `p < q` in one `T`-run and different pieces; `e^U_K = Π (y_p − y_q)` over pairs in one `U`-run,
different pieces, `d(p) < d(q)`; `π^T_*(h) = Σ_{w ∈ S_T/S_K} w(h / e^T_K)`. **Localization rule (LR):** the identity component of
the operator of `α_{TU}α_{UT}` on run-symmetric polynomials of `s_T` (01 Def. A.2, right action) is
`κ_{TU} · Π r · π^T_*(E_{TU} / e^U_K)` (one `r_c` per pair counted in `e^T_K` and in `e^U_K`).

* **P32.1** (a) For every arrow pair of whole types there is exactly one double coset with `δ = 1` and none with `δ ≤ 0`.
  (b) For every arrow pair of whole types whose `d` has no same-colour inversion, LR holds with `κ_{TU} = 1` at parameters 1.
* **P32.2** At every whole type `T` all of whose neighbours are whole, the identity components of the 2-cycles at `T` have the
  same rank as the 2-cycles; hence `D(T)` = the kernel of `U ↦` (identity component of `α_{TU}α_{UT}`).
* **P32.3** For every arrow pair of whole types whose `d` has a same-colour inversion and for which the class of `U` contains a
  whole state `s′` with an inversion-free move from `s_T`, LR with `s′` in place of `s_U` holds with `κ_{TU} = −1`.
* No prediction is made for complement types, or for arrows to or from them.
* **P32.4 (recorded 2026-12-01 at about 14:35 (`date` printed 14:35:51 right after writing it), before `32_phirule.py` was run on any test case; found on sl_4 ω_2 and D_4 ω_1, where it
  holds for all 180 / 948 arrows).** Let `Φ_{TU} = g_T ψ_d ψ_{w^U} g_U`, with `d` as above (reduced word by bubble sort) and `w^U`
  the bijection that reverses, inside every run of `s_U`, the order of the blocks of strands coming from the different runs of
  `s_T` (bubble-sort word). For every arrow pair of whole types in sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5:
  (a) the stored canonical arrow `α_{TU}` equals `Φ_{TU}` (as an element of `A`, tested as operators on run-symmetric
  polynomials, which is faithful); (b) hence every 2-cycle between whole types equals `Φ_{TU}Φ_{UT}`, inversion arrows included.
  [after R32 (R32 §5, repair R9): sl_5 ω_2 is listed here as a test case but is also a finding case (Finding 32.3, §0), and
  its run started at 14:35:56, 5 s after the recorded time; it is counted as a **finding case** for P32.4. The first commit
  containing these predictions is `8bb96b7` (14:54:41, per R32 §5); outcomes after it are verifiably blind, earlier ones
  (D_5 ω_1 for P32.4; D_5 ω_1 and sl_6 ω_2 for P32.1–P32.3 and P32.3′) blind by the author's word only — see §0 "Tests".]
* **P32.3′ (recorded 14:46, after the D_5 ω_1 outcome of P32.3 and before any inversion-arrow analysis of sl_6 ω_2, sl_6 ω_3,
  D_5 ω_5; found on D_4 ω_1, sl_5 ω_2, D_5 ω_1 — in D_5 ω_1 it was read off the failures of P32.3, so D_5 ω_1 is not a test of
  it):** in P32.3 the constant is `κ_{TU} = (−1)^{ncc}`, `ncc` = the number of same-colour inversions of `d` for the stored
  states (so P32.3 is the case `ncc = 1`).
* [after R32, R12: P32.3 and P32.3′ presuppose that the constant is a function of the arrow; it is not — it depends on the
  alternative state `s′` at 48 / 176 arrows of sl_6 ω_3 / D_5 ω_5, where both predictions are ill-posed; P32.3′ is false at
  8 arrows of sl_6 ω_3 and 18 of D_5 ω_5 with a unique alternative (R32 §7; §5 below).]

## 0. Summary

*[after R32: this summary was brought into line with the repaired text; changed passages are marked, the REVISION NOTES at
the top list what changed.]*

* **Answer: yes — for whole types whose neighbours are whole, the diagonal relations have a rule, and it survived blind tests.**
  The 2-cycles are explicit elements built from the states alone:
  1. *Arrows.* For whole `T, U` joined by an arrow there is exactly one double coset of bijections `s_T → s_U` with `δ = 1`
     (Lemma 32.1, proved); with `d` its run-minimal representative and `w^U` the reversal of the blocks inside the runs of
     `s_U`, the canonical arrow **is** the push–pull element `Φ_{TU} = g_Tψ_dψ_{w^U}g_U` (up to a non-zero scalar this is
     proved — Lemma 32.2 + `dim Hom¹ = 1` + non-vanishing — for moves without same-colour inversions; the scalar is 1 for
     all arrows of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, and blind for all arrows of D_5 ω_1, sl_6 ω_2 and for the sampled arrows of
     sl_6 ω_3, D_5 ω_5, P32.4).
     [after R32: (R4) "exactly one" and `dim Hom¹ = 1` use `[q^1]C′_{TU} = 1` ((F5), computed in the seven cases); in
     general Lemma 32.1 gives `#{δ = 1 cosets} = [q^1]C′_{TU}`. (R9) The scalar 1 holds for **all 11 526 arrows between whole
     types of sl_6 ω_3** (648 with same-colour inversions; `Φ_{TU} ≠ 0` and of degree `1 + o_T − o_U` at all of them;
     `32_phirule.py A5_w3 --nocycle`, log `32_logs/phirule_A5_w3.log`, finished 15:57, after the first hand-back; the
     referee's element-level sample of 120 agrees, R32 §3), not only on the sample; for D_5 ω_5 on the 1947 sampled arrows
     (and on the referee's 734, R32 §3). sl_5 ω_2 counts as a **finding** case for P32.4 (its run started 5 s after the
     recorded time). Blind status (R32 §5, checked by the referee against commit `8bb96b7`, 14:54:41; the fixer ran no git
     command): P32.4 on sl_6 ω_2, on the two samples and on all of sl_6 ω_3 is **verifiably blind**; P32.4 on D_5 ω_1 is
     **blind by the author's word only**. `λ = 1` is observed; `λ ≠ 0` is proved for inversion-free moves (R32 §3).]
  2. *Localization rule (Prop. 32.4, proved for inversion-free moves).* On run-symmetric polynomials of `s_T` the 2-cycle
     acts by an explicit push–pull operator; its identity component is
     **`Id(α_{TU}α_{UT}) = r^{f_T+f_U} · π^T_*( E_{TU} / e^U_K )`** — the Gysin push-forward to the runs of `s_T` of the
     product `E_{TU}` of the bigons crossed by the move, divided by the Euler class of the merge into the runs of `s_U`.
     [after R32, R10: the proved statement carries the factor `λ_{TU}λ_{UT}`:
     **`Id(α_{TU}α_{UT}) = λ_{TU}λ_{UT} · r^{f_T+f_U} · π^T_*( E_{TU} / e^U_K )`** (Prop. 32.4(c)); the formula without it holds
     for the canonical arrows because `λ = 1` is computed (Finding 32.3), not proved.]
     Special cases: split and neutral moves give pure dots (`π^T_*(E)`; one strand leaving a run of length `k`:
     `(Πt_i)e_1(R) + Σ_i t′_iz_iΠ_{l≠i}t_l`, Cor. 32.5); merges give poles `1/(y_a − y_b)`, i.e. braid parts in the exchange
     cosets (Cor. 32.6). [after R32, R10: restricted — Cor. 32.6 is the merge of **two singletons** (inversion-free), and what
     it proves is a non-zero component of the operator on the transposition `(a b)`, not a "braid part" in klrw's basis; not
     every merge gives one: §4(2) lists 24 + 24 merge-and-split moves of D_4 ω_1 / sl_5 ω_2 without a braid part.]
  3. *Diagonal relations (Rule 32.8).* `D(T)` = the linear relations among these operators; in all computed types the
     identity components already suffice (P32.2), so `D(T)` is the kernel of a list of rational functions written down from
     the states. This ~~explains~~ [after R32, R10: **is consistent with**] 31's observations: the run-symmetric dots in the span, braid parts only from merges with
     `δ = 2` exchange cosets, zero 2-cycles, and — in the example worked out, §4 — a circuit coefficient 2 (an exchange's
     antisymmetric dot `y_a − y_b` in a basis containing `y_a` and `y_a + y_b`). (31's echelon-coefficient set is
     order-dependent, R31 §5.2; circuit ratios are invariants once the off-diagonal coefficients are `±1`, R31 §1.2.)
     [after R32, R10: what is explained is only that split and neutral moves give dots (Cor. 32.5); that the dots lie in the
     span is 31's computation (§4(1) says so); "braid parts only from merges" is proved for inversion-free arrows only (Cor.
     32.5); "in all computed types the identity components suffice" now has a certificate at the covered types (R3, §4).]
* **Relation to the referee's report on 31 (§6(iv)).** R31 shows that a single `D(T)` is recovered *linearly* from all other
  relations and `[q³]C′`; Rule 32.8 instead computes `D(T)` from the states alone (covered types). ~~They are complementary, but
  combining them does not close the gap: every type not covered by the rule has an uncovered neighbour (sl_6 ω_3, D_5 ω_5).~~
  [after R32: **the conclusion "combining them does not close the gap" is WITHDRAWN** (R32 Errors 1). The fact quoted is
  true (0 exceptions, R32 §6) but does not imply it. **Computed by the referee** (R32 §6; `checks/R32_combo.py`, logs
  `checks/R32_logs/combo_{A5_w3,D5_w5}.log` and the controls `combo_{A5_w3,D5_w5}_norule.log`): at a pair `(T, W)`, `T ≠ W`,
  the only diagonal rows among the degree-3 relation rows are `D(T)⊗α_{TW}` and `α_{TW}⊗D(W)`, so R31's `Z_W` at `T` needs,
  among the diagonal relations, only `D(W)`; starting from the covered types (Rule 32.8) and the types with `D(T) = 0`, and
  propagating R31's certificate through the pairs whose other end is already known, **all 1120 types of sl_6 ω_3 (3 rounds:
  455 + 181 + 1) and all 1630 types of D_5 ω_5 (2 rounds: 583 + 107) are reached, complements included**; without Rule
  32.8 the propagation does not start (0 types). *Caveats (exactly as in R32 §6):* this holds **given the off-diagonal
  relations and `[q³]C′`**; the off-diagonal relations were **taken from the stored data** (R31's relation spaces) — in a
  pipeline without KLRW products they would have to come from Conjecture 31.3 (shapes) and Rule G (signs), and Rule G itself
  needs the diagonal relations, so **whether the signs and the uncovered diagonal relations can be propagated jointly is an
  open question**; which `Z_W` lie in (or contain) `D(T)` was decided in the script with the stored `D(T)`, which is
  equivalent to reading it off `[q³]C′` by R31's rank formula (R31 §5.3); the run shows that the linear certificate
  propagates, it does not reconstruct `D(T)` blindly. (Fixer's precision: reading these from `C′` also uses
  `dim D(T) = |N(T)| − [q²]C′_{TT}`, i.e. that the 2-cycles span `B_2(T,T)`, and `dim A_3(T,W) = [q³]C′_{TW}` at the pairs
  used — both computed in these cases (26 / R26b; 31 §2, confirmed by R31), not proved.) So what remains open for the
  triple-colour cases is not the diagonal relations given the rest, but the off-diagonal relations (their signs) near the
  complements — jointly with the uncovered diagonal relations, as just said.]
  R31's rescaling result confirms side question (i).
* **Tests (§5).** Found on sl_4 ω_2 (all parameters kept), D_4 ω_1, sl_5 ω_2. Blind, all arrows and types: **D_5 ω_1** (4412
  arrows, 449 types) and **sl_6 ω_2** (5766, 561) — LR exact with scalar 1 on every inversion-free arrow, identity components of
  full rank at every type, canonical arrow = `Φ_{TU}` for every arrow. Triple-colour cases, blind on random samples of 150
  whole types each (1678 resp. 1947 arrows to whole neighbours; NH_3 runs and two new kinds of exchange coset included):
  **sl_6 ω_3** — LR exact with scalar 1 on all 1580 inversion-free arrows, identity components of full rank at all 150 types;
  **D_5 ω_5** — the same on all 1801 inversion-free arrows and 150 types; canonical arrow = `Φ_{TU}` on all 1678 resp. 1947
  sampled arrows.
  [after R32. (R10) "identity components of full rank at all 150 types" → at the **64 / 95 sampled types with only whole
  neighbours** (all 2-cycles); at the other 86 / 55 only on the 2-cycles through whole neighbours (as §5 says). (R9) The
  canonical arrow `= Φ_{TU}` holds on **all 11 526 arrows between whole types of sl_6 ω_3** (648 with inversions; §5), not
  only on the sample. **Blind status** (R32 §5; the referee compared the times with commit `8bb96b7`, 14:54:41, the first
  commit containing 32 and all predictions; not re-checked by the fixer, who ran no git command): *verifiable against that
  commit* — P32.1, P32.2, P32.3′ on the sl_6 ω_3 sample (finished 14:55:37) and on the D_5 ω_5 sample (started 14:55:40);
  P32.4 on sl_6 ω_2 (14:54:31–15:13; the committed log holds only its header), on both samples and on all of sl_6 ω_3
  (finished 15:57); the D_5 ω_5 inversion run (15:28). *Blind by the author's word only* (outcome before any commit) —
  P32.1–P32.3 on D_5 ω_1 and sl_6 ω_2; P32.3′ on sl_6 ω_2; P32.4 on D_5 ω_1. sl_5 ω_2 is a **finding** case for P32.4 (as in
  Finding 32.3), not a test case. The `--sample` option of `32_phirule.py` was added at 14:57, after the record (same seed,
  same sample; harmless). Unlike 31, nothing contradicts the stated times (R32 §5). **Confirmed independently by the
  referee:** LR (Prop. 32.4(c)) at all inversion-free arrows of D_5 ω_1 and sl_5 ω_2 and of a second D_5 ω_5 sample; P32.2 with
  a certificate at every type of D_5 ω_1, sl_6 ω_2 and every covered type of sl_6 ω_3, D_5 ω_5; `α = Φ` (scalar 1) at the
  operator level on all arrows of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1 and the 734 arrows of the second D_5 ω_5 sample, and at
  the element level through klrw on samples of D_4 ω_1 (84/84, all 24 inversion arrows), sl_6 ω_2 (176/176, all 116
  inversion arrows), sl_6 ω_3 (120/120), D_5 ω_5 (120/120) (R32 §§2–4; logs `R32_logs/prop_*.log`, `klrw_lambda_*.log`; the
  sl_4 ω_2 element-level run "30/30" quoted in R32 §3 has no log in `R32_logs/` — noted by the fixer).]
* **What failed.** P32.3 (sign `−1` for inversion arrows via another state of `U`) failed for the arrows with two inversions;
  the corrected P32.3′ (`(−1)^{ncc}`) held blind on sl_6 ω_2 and on the sl_6 ω_3 sample but **failed on D_5 ω_5** (2 of 69 in the
  sample; 18 of 513 among all its inversion arrows with an alternative state) — so there is no sign rule of that form; the constant exists (it is `±1` in every case seen) but is not
  predicted. [after R32, R12: worse than reported — **P32.3′ also fails on sl_6 ω_3 as a whole** (8 arrows with a unique
  alternative state, outside the sample, e.g. `T = 455` (`1 3 2 2 4 3 W3 W3 3 4 5`) → `U = 374`, `ncc = 1`, `κ = +1`), and
  **the constant depends on the choice of the alternative state `s′`** at 48 arrows of sl_6 ω_3 and 176 of D_5 ω_5, where
  P32.3/P32.3′ are ill-posed; "held on the sl_6 ω_3 sample" stays true for the sample only. The constant exists by
  one-dimensionality (`κ = 1/μ(s′)` with `Φ_{Ts′}Φ_{s′T} = μ(s′)c_{TU}`; proved, §3 after Finding 32.7). Computed by the
  referee, R32 §7.] Prop. 32.4's formula is false for moves with same-colour
  inversions (24/948, 16/1126, 138/4412, 116/5766 arrows in D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2: 1.4–3.1 %; 146/1947 =
  7.5 % in the D_5 ω_5 sample); there the algorithmic form `c_{TU} = Φ_{TU}Φ_{UT}` is available (equal to the stored 2-cycle in
  every tested case, P32.4), and where `U` has an inversion-free state the closed formula holds up to a sign `±1` that is
  computed, not predicted.
* **Not covered.** Complement types and whole types adjacent to them (in sl_6 ω_3 the rule gives `D(T)` at 463 of 1120 types,
  in D_5 ω_5 at 930 of 1630); no closed formula for the inversion arrows without an inversion-free alternative state; the
  injectivity of the identity component (P32.2) is computed, not proved. [after R32: P32.2 is now **certified type by type
  without any KLRW product** — `rank(Id at points) = #runs + #{δ = 2}` (Lemma 32.0) — at every type of the five all-whole
  cases and at every covered type of sl_6 ω_3 and D_5 ω_5, and `Id` is injective at every whole type of the two triple cases
  (computed by the referee, R32 §4; Certificate under Rule 32.8); still not proved in general.]
* **Side questions.** (i) D_4 ω_1: the diagonal coefficients `2, ½` can be removed by rescaling the arrows, but not while
  keeping the off-diagonal relations `±1` — no normalization makes all quadratic relations `±1` (§6; independently R31 §1.2,
  also for D_5 ω_1 and sl_6 ω_2). (ii) `⋆`: not computed.
  (iii) Q31.4: the diagonal relations are determined by the states, not examined via `C′`.
* **What this means for the resolution.** ~~With 31's Conjecture 31.3 (shapes from `C′`) and Rule G (signs from `C′` mod `q³`
  given the diagonal relations), the diagonal relations were the missing piece; at whole types with whole neighbours they are
  now computable without any KLRW product (polynomial arithmetic in the localized polynomial representation), and the arrows
  between whole types need no search. The complement types — the threshold bottleneck — are untouched.~~
  [after R32: the struck paragraph **overstated** (R32 Errors 2): at inversion arrows the rule *is* a computation of
  `Φ_{TU}Φ_{UT}` in the faithful representation, with `Φ_{TU} ≠ 0` only computed; the chain "Conj. 31.3 + Rule G + Rule 32.8"
  is conjectural and complete only in the five all-whole cases; and "the missing piece" is withdrawn with R1. Replaced by
  the referee's wording (repair R2):]
  **[after R32]** Nothing new is computed for any cup. In the five all-whole cases (already computed) the rule reproduces
  every `D(T)` from the states (certified per type, R32 §4); there Conj. 31.3 + Rule G + Rule 32.8 would describe `B` from
  the states and `C′` mod `q³` — conjecturally. In sl_6 ω_3 / D_5 ω_5 the rule gives `D(T)` at 463 / 930 types, and with the
  off-diagonal relations and `[q³]C′` all others (R1; bullet "Relation to the referee's report on 31" above, with its
  caveats). The rule needs no KLRW product at inversion-free
  arrows; at inversion arrows it needs `Φ_{TU}Φ_{UT}` computed in the polynomial representation and `Φ_{TU} ≠ 0`, which is
  computed only. The first case where it could give something new is D_6 ω_1 (all types whole); not attempted.
  (Also from R32 Errors 2(iii): combining Rule 32.8, which is in the normalisation of `Φ_{TU}`, with Rule G, which is in the
  canonical normalisation, uses `λ_{TU} = 1`, which is computed, not proved.)

Notation and conventions as in 31 (`B = End_A(⊕_T P′_T)^{op}`, arrows `α_{TU} = g_Tψ_wg_U` = "canonical arrows" of 26 §4 /
`26_koszul4.py`, 2-cycle `c_{TU} := α_{TU}α_{UT} ∈ B_2(T,T)`, `D(T) ⊂ ℚ^{N(T)}` the relations among the `c_{TU}`, `U ∈ N(T)`).
`A` is the KLRW algebra at non-zero parameters over a field `κ ⊇ ℚ`; computations are exact over `ℚ` at parameters 1 unless
"parameters kept" is said (then over `ℚ(r, t, u)`). Products `ab` = first `a`, then `b` (README). **Whole types only**,
unless said otherwise: `s_T` is the stored whole state of `T` (`26_data/terms_CASE.json`), `g_T` its divided-power
idempotent (26 §4). `κ` alone is the field; the constant `κ_{TU}` of the PREDICTIONS section is `λ_{TU}λ_{UT}` of §3 (the
product of the scalars relating the canonical arrows to the push–pull elements).

## 1. The diagonal block `B_2(T,T)` of a whole type

**Lemma 32.0 [proved].** For a whole type `T` with state `s`, `dim B_2(T,T) = #runs(s) + #{double cosets D ≠ S_s : δ(D) = 2}`
(double cosets `S_s \ {colour-preserving self-bijections of s} / S_s`, `δ` as in 26 Lemma 26.2).
*Proof.* 26 Lemma 26.2: `G_ss = Σ_D q^{δ(D)} H_D` with `H_D ∈ 1 + q²ℕ[[q²]]`, and for whole `s` every `D ≠ S_s` has `δ(D) > 0`
(Prop. 26.2), all `δ(D)` even (Lemma 26.4, parity of the identity). So `[q²]G_ss = [q²]H_{S_s} + #{D : δ(D) = 2}`, and
`H_{S_s} = 1/((1−q²)^n R_s(q²))`, `[u]R_s(u) = Σ_runs (k−1)`, so `[q²]H_{S_s} = n − Σ_runs(k−1) = #runs`. ∎
[after R32, repair R5: **Lemma 32.0 is a dimension formula, not a basis.** (The referee brief and STATUS row 32 call it "a
basis of `B_2(T,T)` indexed by the runs and the `δ = 2` double cosets (proved)"; that is not what is proved here.) That the
2-cycles **span** `B_2(T,T)` is degree-2 generation (computed in 26 / R26b; certified at every covered type by the
Certificate under Rule 32.8). **Computed by the referee, not proved** (R32 §1 (iii), Errors 5; `checks/R32_basis.py`,
logs `checks/R32_logs/basis_*.log`): the set `{e_1(R)g_T : R a run of s_T} ∪ {Ψ_D := g_Tψ_{d_D}ψ_{w_D}g_T : δ(D) = 2}`
(`d_D` the run-minimal representative of the self double coset `D`, `w_D` the block reversal in the target runs,
bubble-sort words — the push–pull element of `D`, as `Φ_{TU}` for arrows) is a basis of `B_2(T,T)`, certified by the
rank of the identity components at points `= #runs + #{δ = 2}`, at every whole type of sl_4 ω_2, D_4 ω_1, sl_5 ω_2,
D_5 ω_1, sl_6 ω_2 (34, 124, 143, 449, 561) and at 200 random whole types each of sl_6 ω_3 and D_5 ω_5; every `Ψ_D` has
element degree 2 there.]

The `#runs` part is spanned by the run-symmetric dots `e_1(R)g_T` (one per run `R`, singletons included). [after R32: there
is no canonical "`#runs` part" (R32 §1 (ii)); read: these `#runs` elements are linearly independent (faithfulness) and
their operators have only an identity-coset component (they are multiplications by polynomials).] **[computed;
`checks/32_cycles.py`, data `32_data/cycles_CASE.json`; sl_4 ω_2, D_4 ω_1, sl_5 ω_2, all whole types]** (i) the rank of the
2-cycles at `T` equals `#runs + #{δ = 2}` at every type (agrees with Lemma 32.0 and degree-2 generation, 31 §2.2);
(ii) writing each 2-cycle in klrw's basis, the permutations of its braid terms lie in the identity coset or in a coset with
`δ = 2`, every `δ = 2` coset occurs, and each contributes a single basis braid ~~without dots~~ [after R32: "without dots"
is **wrong** (R32 §1, Errors 6) — the single basis braid is the run idempotent's crossing and dot times the exchange braid
(the run idempotent `g_T = r^{−1}xψ` carries a dot), e.g. D_4 ω_1 type 1: `x_{1,1}ψ_3ψ_5ψ_6ψ_7ψ_6ψ_5` (31's example). Computed
by the referee (`checks/R32_cosets.py`, logs `checks/R32_logs/cosets.log`, `cosets_{D5_w1,A5_w2,A5_w3,D5_w5}.log`, all whole
types): the `δ = 2` cosets carrying a dot in klrw's basis are 0 of 15, 26 of 112, 24 of 134 in sl_4 ω_2, D_4 ω_1, sl_5 ω_2
(and 254/601, 284/788, 1244/2317, 2836/4065 in D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5); the rest of (ii) — identity or `δ = 2`
cosets only, every `δ = 2` coset occurs, a single basis braid each — is confirmed in all seven cases]; (iii) the `δ = 2` cosets that
occur are: the exchange of two singleton strands of one colour (`c^{(1)} u c^{(1)}` with `wt_c(u) = 2`, the boundary case of
26 Thm 26.5's local condition), and simultaneous exchanges of two such pairs of two adjacent colours (D_4 ω_1: 16, sl_5 ω_2:
26 cosets); none involves a run of length ≥ 2 in these three cases.
**[computed, all seven cases, states only; `checks/32_delta2.py`, logs `32_logs/delta2_CASE.log`]** Lemma 32.0's count agrees
with `[q²]G_ss` (26's series, brute force) at every whole type (0 mismatches in all seven cases — a check of the enumeration).
The `δ = 2` cosets are always single-strand exchanges between two runs of one colour, alone or simultaneously in several
colours: in D_5 ω_1 and sl_6 ω_2 exchanges of singletons in 1, 2 or 3 colours; in sl_6 ω_3 and D_5 ω_5 also the exchange of
one strand between a singleton and a run of length 2 (`c u c^{(2)}`, `wt_c(u) = 3`: 300 resp. 469 cosets), and simultaneous
exchanges in up to 3 resp. 4 colours; up to 11 resp. 15 such cosets at one type. For a one-colour exchange of the facing end
strands of consecutive runs `c^{(a)} u c^{(b)}` one computes `δ = 2(wt_c(u) − a − b + 1)` [proved: the two strands cross `u`
and each other, `N_s − N_d = (a−1) + (b−1)`], so `δ = 2` exactly at the boundary `wt_c(u) = a + b` of 26 Thm 26.5's local
condition; that every observed one-colour coset is of this consecutive kind, and what the several-colour cosets are in these
terms, was not checked.

## 2. The arrows between whole types are push–pull elements

**Lemma 32.1 (the move) [proved, given positivity] [after R32: and, for "exactly one", given `[q^1]C′_{TU} = 1` ((F5)) — see the note after the proof].** For whole types `T ≠ U` joined by an arrow there is exactly one double
coset `D_{TU}` of colour-preserving bijections `s_T → s_U` with `δ(D) = 1`, and none with `δ(D) ≤ 0`.
*Proof.* Lemma 26.2 for `s ≠ t`: `G_{st} = Σ_D q^{δ(D)}H_D` with non-negative coefficients and `H_D ∈ 1 + q²ℕ[[q²]]`, so no
cancellation occurs. By positivity (`C′ ∈ δ + qℕ[[q]]`: (F1) of 26 §7.1 for the computed families, 30 Thm 30.1(d′) in
general) `[q^{≤0}]G_{s_Ts_U} = 0`, hence `δ(D) ≥ 1` for all `D`; then `[q^1]G = #{D : δ(D) = 1} = [q^1]C′_{TU} = 1`. ∎
(Checked by enumeration for every arrow pair of whole types in the three finding cases: `32_locrule.moves`.)
[after R32 — hypothesis made explicit (R32 §1, Errors 4). The proof shows, for whole types `T ≠ U`,
**`#{D : δ(D) = 1} = [q^1]C′_{TU}` and no `D` with `δ(D) ≤ 0`** (the latter from positivity, as cited). "Exactly one" uses in
addition **`[q^1]C′_{TU} = 1`**, i.e. (F5) of 26 §7.1 (`[q^1]C′ ≤ 1` entrywise), which is **computed** in the seven cases
and not known in general; the last equality of the proof is that hypothesis. So Lemma 32.1 as stated holds for every arrow
pair of whole types at which `[q^1]C′_{TU} = 1` — in particular in the seven cases. Confirmed independently by the referee
(R32 §1; own brute force over all colour-preserving bijections at every whole arrow of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1 —
180 / 948 / 1126 / 4412, `R32_logs/prop_*.log`; own run-minimal enumeration at every whole arrow of all seven cases —
180, 948, 1126, 4412, 5766, 11 526, 19 384, `R32_logs/scope.log`): always exactly one `δ = 1` coset, none with `δ ≤ 0`.]

Let `d` be the run-minimal representative of `D_{TU}` (order-preserving inside every run of `s_T` and of `s_U`), and call
the **pieces** `K` the sets of strands of one run of `s_T` that `d` sends into one run of `s_U`. In each run of `s_U` the pieces
arrive as consecutive **blocks**, ordered as their source runs. [after R32, repair R7 — the missing line (supplied by R32 §1,
checked by the fixer) **[proved]**: `d` is order-preserving on each source run `R` and the target runs are intervals, so the
strands of `R` going to one target run `R′` form an interval of `R` (if `p < q < p′` in `R` and `d(p), d(p′) ∈ R′`, then
`d(p) < d(q) < d(p′)`, so `d(q) ∈ R′`); symmetrically `d^{−1}` is order-preserving on `R′` and source runs are intervals, so
`d(R) ∩ R′` is an interval of `R′`, and, `d^{−1}` being increasing on `R′`, the blocks in `R′` come in the order of their
source runs. So the pieces are intervals both in `s` and in `t` (this is used in Prop. 32.4(a): "the strands of one piece
are consecutive in `s` and in `t`").] Let `w^U` be the bijection of `s_U` that reverses, inside every
run, the order of the blocks (keeping the order inside each block), and `w^T` the same for `d^{-1}`. Put
`f_T = #{pairs in one run of s_T, different pieces}`, `f_U` likewise for `s_U`, `ess(d)` = the sum of the crossing degrees of the
pairs of different colours inverted by `d`, `ncc(d)` = the number of same-colour pairs inverted by `d` ("inversions").

**Definition.** `Φ_{TU} := g_T ψ_d ψ_{w^U} g_U` (`ψ_d`, `ψ_{w^U}`: bubble-sort reduced words; `checks/32_phirule.py`).
[after R32, repair R11: **the bubble-sort words are part of the definition.** The choice does not matter for `ψ_{w^U}` (all its
letters cross strands of one colour inside a run, acting by `r_c∂_i`, and the Demazure operators satisfy the braid
relations) nor, when `d` has no same-colour inversion, for `ψ_d` (Lemma 32.B holds "for any reduced word", and the
polynomial representation is faithful) — fixer's remark, from Lemma 32.B. At arrows **with** same-colour inversions the
braid relation has a correction term (states `(c, c′, c)` with `c ∼ c′` and `(k, W_k, k)`, README), and independence of the reduced word of `d` is **tested, not
proved**: computed by the referee (R32 §2.1, `R32_prop.py`, logs `R32_logs/prop_*.log`; second word = strands inserted from
the right), `Φ_{TU}` is the same for both words at all **192 inversion arrows tested** (16 in D_4 ω_1, 10 in sl_5 ω_2, 92 in
D_5 ω_1, 74 in the referee's D_5 ω_5 sample), besides 48 / 333 / 463 / 1701 / 410 inversion-free arrows.]

**Lemma 32.2 [proved].** `deg Φ_{TU} = 1 + o_T − o_U`.
*Proof.* `δ(D) = deg ψ_d − N_s − N_t + 2N_d`, `deg ψ_d = ess − 2 ncc`, `N_d = N_K` (the pieces), `N_s = N_K + f_T`,
`N_t = N_K + f_U`; so `1 = ess − 2ncc − f_T − f_U`. `deg ψ_{w^U} = −2ℓ(w^U) = −2f_U`. Hence
`deg Φ = ess − 2ncc − 2f_U = 1 + f_T − f_U = 1 + N_s − N_t = 1 + o_T − o_U`. ∎
[after R32, repair R7 — **`ψ_dψ_{w^U}` is a reduced word (of `w^U∘d`)** **[proved]** (stated in R32 §1; proof written by the
fixer): a word is reduced iff no two strands cross twice. A pair of strands crossed by `ψ_{w^U}` sits at two positions of
one run `R′` of `s_U` in different blocks; since `d^{−1}` is increasing on `R′` (run-minimality), `d` does not invert that
pair, i.e. `ψ_d` does not cross it. So no pair crosses twice, and `ℓ(w^U∘d) = ℓ(d) + ℓ(w^U) = ℓ(d) + f_U`. (The degree
computation above does not depend on this; the grading is additive on any word.)]

**Finding 32.3 [computed; P32.4 for the test cases, §5]. The canonical arrows are the push–pull elements: `α_{TU} = Φ_{TU}`**
for every arrow pair of whole types of sl_4 ω_2 (180 of 180), D_4 ω_1 (948 of 948, including the 24 arrows with an inversion)
and sl_5 ω_2 (1126 of 1126, including 16 with an inversion) — equality as operators on run-symmetric polynomials (faithful,
Lemma 32.A below), exact, parameters 1 (`checks/32_phirule.py`, logs `32_logs/phirule_{A3_w2,D4_w1,A4_w2}.log`). Since
`Hom¹(P′_T, P′_U)` is one-dimensional, the content of this is only the scalar (`α_{TU} = λ_{TU}Φ_{TU}` with `λ = 1`): klrw's
"first basis braid with a non-zero sandwich" is `ψ_dψ_{w^U}` up to terms killed by the idempotents. Consequently **the arrows
need no search**: they are given by the states alone.

## 3. The localization rule

Tools. `V = ⊕_s V_s` is the polynomial representation of 01 Def. A.2 (right action, `f·(ab) = (f·a)·b`; faithful,
01 Thm. A.5(v)); `checks/32_loc.py` implements it over `Frac(V_s)`: an operator is `f ↦ Σ_σ c_σ(y)·(f∘σ)` (`σ` a substitution
of the position variables, `c_σ` rational). **[computed]** It reproduces klrw: for 300 random 2-paths of sl_4 ω_2 (all
parameters kept) and 300 of D_4 ω_1, operator(stored product) = composite of the operators of the two stored arrows, 0
mismatches; control (twice the composite) detected 46/46 and 44/44 (`checks/32_check_loc.py`, log
`32_logs/check_loc_A3_w2.log`; the D_4 run in `SCRATCH/32_parts/t_loc.py`, same code). Write `M_s := V_s^{S_s}` (polynomials
symmetric in the variables of each run of `s`).

**Lemma 32.A [proved].** For whole `s`: `V_s·g_s = M_s` and `f·g_s = f` for `f ∈ M_s`; `g_sAg_t` acts faithfully by maps
`M_s → M_t`. *Proof.* Each run factor of `g_s` is `r_c^{−ℓ(w_0)}x^aψ_{w_0}` on its run (26 §4, `26_koszul.nh_idempotent`), acting by
`f ↦ ∂_{w_0}(y^af)` (01 Def. A.2; Demazure operators satisfy the braid relations), which is symmetric in the run; on symmetric
`f` it is `f·∂_{w_0}(y^a) = c f`, `c ∈ κ` (degree 0); `c = 1` because the factor is a non-zero idempotent and the polynomial
representation is faithful. Faithfulness of the restriction: `f·a = (f·g_s)·a` for `a ∈ g_sAg_t`. ∎

For an operator `O` on `M_s ⊗ Frac` the decomposition `O = Σ c_σ·(f ↦ f∘σ)` is unique if `σ` is taken modulo `S_s` on the right
(Dedekind's independence of the distinct embeddings `Frac(V_s)^{S_s} → Frac`; two substitutions give the same embedding iff
they differ by `S_s`). The **identity component** `Id(O)` is the coefficient of the trivial coset.

**Lemma 32.B [proved].** If `d: s → t` has no same-colour inversion, then for any reduced word `f·ψ_d = A_d · (f∘τ_d)`, with
`τ_d` the transport of variables (`y_p ↦ y_{d(p)}`) and `A_d` the product, over the pairs inverted by `d`, of `1` or the bigon
polynomial `Q` (01 Def. A.2: `1` if the crossing goes up in the colour order `1 < 2 < … < W`, `Q` of the target pair
otherwise). Moreover `A_{d^{−1}} · (A_d∘τ_{d^{−1}}) = E_{TU} := Π_{p<q, d(p)>d(q)} Q_{s_ps_q}(y_p, y_q)` (all bigons of the move,
`Q_{ab}(u,v) = t_{ab}u + t_{ba}v` for adjacent black `a, b`, `u_k·(black variable)` for black `k` against red `W_k`, `1` otherwise).
*Proof.* Every letter of a reduced word of `d` crosses a pair inverted by `d`, of different colours, so it acts by `s_i` or
`Q·s_i` (no Demazure term). A pair crosses once in `d` and once in `d^{−1}`, once upwards and once downwards in the colour
order, and `Q_{ab}(u,v) = Q_{ba}(v,u)`. ∎

**Lemma 32.C (Gysin formula) [proved by the standard argument below; machine-checked for `n ≤ 5`].** For a run split into consecutive blocks `B_1, …, B_m` and `w` the block
reversal, `h·ψ_w = r_c^{ℓ(w)} Σ_{v ∈ S_n/S_K} v(h / e_K)` for every `h` symmetric in each block, `e_K = Π_{p<q, different blocks}(y_p − y_q)`.
*Proof (standard).* With `Δ = Π_{p<q}(y_p − y_q) = e_K Δ_K` (`Δ_K` the product inside the blocks; `e_K` is `S_K`-invariant) and
the classical identity `∂_{w_0}f = Σ_{v ∈ S_n} v(f/Δ)` (`∂_i = (1 − s_i)/(y_i − y_{i+1})`): for `S_K`-invariant `h`,
`∂_{w_0}(h·y^{δ_K}) = Σ_{v ∈ S_n/S_K} v( (h/e_K) · Σ_{u ∈ S_K} u(y^{δ_K}/Δ_K) ) = Σ_{v∈S_n/S_K} v(h/e_K)`, because
`Σ_{u∈S_K} u(y^{δ_K}/Δ_K) = ∂_{w_0^K}(y^{δ_K}) = 1` (`y^{δ_K}` the staircase monomial of each block). On the other hand
`w_0 = w_0^K·w` with lengths adding, so `∂_{w_0} = ∂_w ∘ ∂_{w_0^K}` and `∂_{w_0}(h y^{δ_K}) = ∂_w(h·∂_{w_0^K}(y^{δ_K})) = ∂_w(h)`
(`∂_{w_0^K}` is linear over `S_K`-invariants). Each same-colour letter contributes `r_c` (01 Def. A.2). ~~The order of composition
in this argument is the delicate point for the right action; it is what the machine check below confirms.~~
[after R32, repair R7 — the orientation, closed by an argument (supplied by R32 §1, checked line by line by the fixer)
**[proved]**: with the right action, `f·ψ_{i_1}⋯ψ_{i_L} = r^L ∂_{i_L}(⋯∂_{i_1}(f)) = r^L ∂_w f`, where `w = s_{i_L}∘⋯∘s_{i_1}`
is the bijection of the diagram (the strand at position `p` ends at `w(p)`: the product is "first `ψ_{i_1}`, then …") and
`∂_{uv} = ∂_u∂_v` whenever `ℓ(uv) = ℓ(u) + ℓ(v)` (so `∂_w` does not depend on the reduced word). The block reversal, as the
diagram's bijection, is `w = w_0∘w_0^K` (first reverse inside each block, then reverse everything; it sends the blocks of
the composition `K` to the reversed composition, keeping the order inside each block), the minimal element of `w_0S_K`;
hence `w_0 = w∘w_0^K` with `ℓ(w_0) = ℓ(w) + ℓ(w_0^K)` (pairs in different blocks plus pairs inside blocks), and
`∂_{w_0} = ∂_w∂_{w_0^K}`. For `S_K`-invariant `h`: `∂_w h = ∂_w(h·∂_{w_0^K}y^{δ_K}) = ∂_{w_0}(h y^{δ_K}) = Σ_{v ∈ S_n/S_K} v(h/e_K)`
by the classical identity, in which all of `S_n` is summed, so no convention enters there (`Δ = e_KΔ_K` with every factor
oriented `p < q`; check `n = 2`: `∂_1F = F/Δ + s_1(F/Δ)`). For the inverse bijection `w^{−1} = w_0∘w_0^{K′}` (`K′` the reversed
composition) the same formula holds with `K′` in place of `K`, which is not the push-forward of a `K`-symmetric `h` unless
`K` is a palindrome — this is what the negative control of the machine check below detects. ∎]
[lit, recalled and not re-read for this front: this is the localization formula for the Gysin map of a partial flag bundle,
e.g. Fulton–Pragacz, *Schubert varieties and degeneracy loci*; the classical identity for `∂_{w_0}` is in Macdonald, *Notes on
Schubert polynomials*, ch. II.]
[computed: `checks/32_gysin_check.py`, log `32_logs/gysin_check.log`: all 26 compositions with `n ≤ 5`, 0 failures; control
(the inverse bijection, non-palindromic compositions) detected 18 of 18.] Write `π^t_*` for the operator on the right.

**[after R32] Hypotheses of Prop. 32.4, explicitly (R32 §1, repairs R4, R8).** (H1) `T, U` are whole types with their stored
whole states `s = s_T`, `t = s_U` and stored idempotents `g_T, g_U` of the form of Lemma 32.A (each run factor
`r_c^{−ℓ(w_0)}x^aψ_{w_0}`; holds for the stored idempotents by construction, 26 §4; for `NH_3` runs the first of the six
normalisations); (H2) the parameters are non-zero, in a field `κ ⊇ ℚ` (used only for `Q ≠ 0` in the non-vanishing);
(H3) `d` is a run-minimal colour-preserving bijection `s → t` without same-colour inversion; (H4) for (b) and (c) only:
`T, U` are joined by an arrow with **`[q^1]C′_{TU} = [q^1]C′_{UT} = 1`** ((F5) of 26 §7.1, computed in the seven cases,
not known in general), so that `Hom¹(P′_T, P′_U)` is one-dimensional, and `d` is the representative of the `δ = 1` coset.
**Part (a) needs neither the arrow nor `[q^1]C′ = 1`:** it holds for any `d` as in (H3) between whole states.
*Identity component, exactly.* For `a ∈ g_TAg_T` the operator of `a` on `Frac(M_s)` is uniquely `f ↦ Σ_{[σ]} c_σ·(f∘σ)`,
the sum over the cosets `σS_s` of substitutions of the position variables (for `f ∈ M_s`, `f∘σ` depends only on `σS_s`);
uniqueness is Artin's lemma (Dedekind's lemma) for the distinct characters `f ↦ f∘σ` of the monoid `M_s ∖ 0` — as in the
paragraph before Lemma 32.B. `Id(a) := c_{S_s}`, the coefficient of the trivial coset. It depends on the chosen whole state
`s = s_T` (it is a statement about the operator on `V_{s_T}`), not only on the type `T`; `D(T)` computed from it does not.

**Proposition 32.4 (localization rule) [proved].** Let `T, U` be whole types joined by an arrow, `s = s_T`, `t = s_U`, and suppose
`d` has no same-colour inversion. [after R32: hypotheses (H1)–(H4) above; (a) under (H1)–(H3) only.] Then
(a) `Φ_{TU} ≠ 0` and it acts on `M_s` by `f ↦ r^{f_U} · π^t_*(A_d · f∘τ_d)` (`r^{f_U}` = the product of `r_c` over the pairs counted in `f_U`);
(b) `α_{TU} = λ_{TU} Φ_{TU}` with `λ_{TU} ∈ κ^×`, and the 2-cycle acts on `M_s` by
    `c_{TU}(f) = λ_{TU}λ_{UT} r^{f_T+f_U} · π^s_*( A_{d^{−1}} · (π^t_*(A_d · f∘τ_d))∘τ_{d^{−1}} )`;
(c) its identity component is `Id(c_{TU}) = λ_{TU}λ_{UT} · r^{f_T+f_U} · π^s_*( E_{TU} / e^U_K )`, where `e^U_K = Π (y_p − y_q)` over
    the pairs of strands that `d` sends into one run of `s_U` from different pieces, `d(p) < d(q)` (in the variables of `s`).
*Proof.* (a) For `f ∈ M_s`: `f·g_T = f` (Lemma 32.A); `f·ψ_d = A_d·(f∘τ_d)` (Lemma 32.B). This is symmetric in each block:
the strands of one piece are consecutive in `s` and in `t`, are not inverted among themselves, and are inverted with exactly
the same other strands, with the same bigon factors. Lemma 32.C, run by run, gives `·ψ_{w^U} = r^{f_U}π^t_*`, whose values are
`S_t`-symmetric, so `·g_U` acts as the identity (Lemma 32.A). Non-zero: `π^t_*(A_d·f∘τ_d) = Σ_{v ∈ S_t/S_K} v(A_d/e_K)·v(f∘τ_d)`;
for `v ≢ v′` modulo `S_K` the embeddings `f ↦ v(f∘τ_d)` of `Frac(M_s)` differ (they agree iff `τ_d^{−1}v^{−1}v′τ_d ∈ S_s`, i.e.
`v^{−1}v′ ∈ τ_dS_sτ_d^{−1} ∩ S_t = S_K`), and `A_d/e_K ≠ 0` (the bigons are non-zero at non-zero parameters); by Dedekind's
lemma the operator is non-zero. (b) `Φ_{TU} ∈ g_TAg_U` has degree `1 + o_T − o_U` (Lemma 32.2), and that space
`= Hom¹(P′_T, P′_U)` has dimension `[q^1]C′_{TU} = 1` [after R32: this is hypothesis (H4)] and contains `α_{TU} ≠ 0`. The formula is the composite of (a) for `T → U`
and for `U → T` (`d^{−1}` is the run-minimal representative of `D_{UT} = D_{TU}^{−1}`, again without inversions).
(c) In (b) the substitution applied to `f` is `τ_{d^{−1}} ∘ v ∘ τ_d` followed by an element of `S_s`; it lies in `S_s` iff
`v ∈ S_K`, i.e. only for the term `v = 1` of `π^t_*`. Since `π^s_*` is `M_s`-linear, the `S_s`-part is
`f ↦ r^{…}π^s_*(A_{d^{−1}}·(A_d/e_K)∘τ_{d^{−1}})·f`, and `A_{d^{−1}}·(A_d∘τ_{d^{−1}}) = E_{TU}` (Lemma 32.B),
`e_K∘τ_{d^{−1}} = e^U_K`. ∎
[after R32: **confirmed independently by the referee** (R32 §1 proof checked step by step; R32 §2.1, `checks/R32_prop.py`,
logs `checks/R32_logs/prop_{A3_w2_params,D4_w1_params,A4_w2,D5_w1,D5_w5_sample25_both}.log`; own operators from 01 Def. A.2,
validated against R26b's klrw products, `R32_logs/validate_*.log`): (a), (b), (c) exact with `r, t, u` kept symbolic at all
180 / 924 inversion-free arrows of sl_4 ω_2 / D_4 ω_1, at parameters 1 at all 1110 / 4274 of sl_5 ω_2 / D_5 ω_1, and at the
640 inversion-free arrows into and out of 25 random whole types of D_5 ω_5 (seed 3232; with `NH_3` runs, blocks (1,2),
(2,1), (1,1,1) in Lemma 32.C).]

**Corollary 32.5 (split and neutral moves) [proved].** If no run of `s_U` receives strands from two runs of `s_T` (`f_U = 0`),
then `c_{TU} = λ_{TU}λ_{UT} r^{f_T} · π^s_*(E_{TU}) · g_T`: a run-symmetric polynomial of degree 2 (in the run sums `e_1(R)`),
no braid part. *Proof.* (b) with `π^t_*` trivial is multiplication by `F = π^s_*(E_{TU})` (`π^s_*` is `M_s`-linear), and `F g_T`
acts in the same way; faithfulness (Lemma 32.A). ∎
In particular (**one strand leaves a run `R` of length `k` and becomes a singleton, and it is the only strand with essential
crossings**, crossing letters with bigons `t_i x + t′_i z_i`; by Lemma 32.2, `ess = 1 + f_T = k`, so `i = 1..k`): with `P(x) = Π_i (t_i x + t′_i z_i)`, `π^s_*(E) = ±` the divided difference of `P` at
the `k` variables of `R`, i.e.
    **`c_{TU} = ± λλ′ r_c^{k−1} · ( (Π_i t_i) · e_1(R) + Σ_i t′_i z_i Π_{l≠i} t_l )`**,
sign `+` if the strand leaves at the left end of the run, `(−1)^{k−1}` at the right end (orientation of `e^T_K`); for a red letter
`W_c` the factor is `u_c x` (`t_i = u_c`, `t′_i = 0`). This is the formula the brief anticipated ("`t·e_1(run) + t′·x`"); e.g.
sl_4 ω_2, `T = W2 W2 1 2 2 3 → U = W2 2 W2 1 2 3`: `c = r_2u_2(t_{21}e_1(22) + t_{12}x_1)` (data: `32_cycles`, type 0);
signs: `W2 W2 2 2 1 3 → 2 W2 W2 2 1 3` (left end) gives `+r_2u_2²e_1(22)`, `1 2 2 W2 W2 3 → 1 2 W2 W2 2 3` (right end, `k = 2`)
gives `−r_2u_2²e_1(22)` (types 3 → 23 and 18 → 15 of `32_data/cycles_A3_w2.json`).

**Corollary 32.6 (merge of two singletons) [proved].** If `s_T` has singleton strands `a < b` of colour `c` that the move merges
into one run of length 2 of `s_U`, and nothing else is split or merged, then `Id(c_{TU}) = λλ′ r_c E_{TU}/(y_a − y_b)`, and the
2-cycle has a non-zero component on the transposition `(a b)` ~~(a braid part in the exchange coset of `a, b`)~~
[after R32, R10: what is proved is a **non-zero component of the operator on the transposition `(a b)`**; that this is a
braid part in klrw's basis is not proved here (R32 §1). Confirmed independently by the referee with parameters kept: at all
56 / 258 merges of two singletons in sl_4 ω_2 / D_4 ω_1, `Id = r_cE/(y_a − y_b)` and the `(a b)`-component is non-zero
(`R32_cor.py`, `R32_logs/cor.log`)].
E.g. sl_4 ω_2, `T = W2 W2 a 1 3 b`: the four merges give `r_2Q(a,1)Q(b,3)/(y_a − y_b)` and the three others with `a`/`b`
crossing `1`/`3` in the other ways, while their `(a b)`-components coincide — so their differences are polynomials
(console output of the exploration script `SCRATCH/32_parts/t_arrows.py A3_w2 2 1`; not a stored log).

**Finding 32.7 [computed].** With the canonical arrows, `λ_{TU}λ_{UT} = 1` and Prop. 32.4(c) holds **exactly** (with all
parameters kept in sl_4 ω_2): `checks/32_locrule.py`, data `32_data/locrule_{A3_w2,A3_w2_params,D4_w1,A4_w2}.json` (runs of
14:20–14:23 by the file times, console output not logged; the data files hold the counts) (sl_4 ω_2 with parameters: 176 arrows exact, 4 zero on both sides; D_4 ω_1: 909 exact + 15 zero; sl_5 ω_2:
1106 exact + 4 zero). The remaining arrows (24 in D_4 ω_1, 16 in sl_5 ω_2) are exactly those with a same-colour inversion,
where Prop. 32.4 does not apply (and its formula is indeed wrong). For them `32_phirule.py` shows `c_{TU} = Φ_{TU}Φ_{UT}` exactly
as well (D_4 ω_1: 20 + 4 zero of 24; sl_5 ω_2: 16 of 16; logs `32_logs/phirule_{D4_w1,A4_w2}.log`), so the rule in the form "`c_{TU} = Φ_{TU}Φ_{UT}`" covers them [after R32, R11: with `Φ_{TU}` defined by the bubble-sort word of `d`; at these arrows its independence of the reduced word was tested at 192 inversion arrows by the referee, not proved — see the Definition in §2]; a closed
formula for their identity component was not derived (at their run-free end, another whole state of the class of `U` removes
the inversion and Prop. 32.4 applies there with `λλ′ = −1` relative to that state: 12 / 8 arrows, `SCRATCH/32_parts/t_alt.py`).
**With all parameters kept in D_4 ω_1** (`32_locrule.py D4_w1 --params`, log `32_logs/locrule_D4_w1_params.log`): Prop. 32.4(c)
again exact with `λλ′ = 1` for all 924 inversion-free arrows (909 + 15 zero); for the 12 inversion arrows evaluated through
another state of `U` the constant is `−t_{21}t_{12}r_1r_2` (a sign times a Laurent monomial, as 31 §1.3's homogeneity argument
predicts; `SCRATCH/32_parts/t_inv_params.py`, a parameter-keeping copy of `32_inversions.py`). So the signs `(−1)^{ncc}` of
P32.3′ are statements at parameters 1.
[after R32, repair R12. **The constant exists** — **[proved]**, argument of R32 §7, checked by the fixer: let `s′` be a whole
state of the class of `U` (so `P′_{s′} ≅ P′_U`) whose move from `s_T` has no same-colour inversion, and let
`[q^1]C′_{TU} = 1`. Then `Hom¹(P′_T, P′_{s′})` and `Hom¹(P′_{s′}, P′_T)` are one-dimensional and `Φ_{Ts′}, Φ_{s′T} ≠ 0`
(Prop. 32.4(a)); composing with an isomorphism `P′_U ≅ P′_{s′}` gives `Φ_{Ts′}Φ_{s′T} = μ(s′)·c_{TU}` with `μ(s′) ≠ 0`, and,
`Id` being linear and `LR(s_T, s′) = Id(Φ_{Ts′}Φ_{s′T})` (proof of Prop. 32.4(b), (c)), `κ = Id(c_{TU})/LR(s_T, s′) = 1/μ(s′)`.
Nothing normalises `μ(s′)` (it depends on `g_{s′}` and the words), so there is no a-priori reason for a sign rule.
**Computed by the referee** (R32 §7; `R32_inv.py` with its own operators, and independently `R32_inv2.py` from R26b's
stored 2-cycles; logs `R32_logs/inv_{D5_w1,A5_w3,D5_w5,D4_w1_params}.log`, `inv2_{A5_w2,A5_w3,D5_w5}.log`), over **every**
inversion-free alternative state `s′`: **the constant depends on the choice of `s′`** — at all 48 arrows of sl_6 ω_3 with
two alternatives (one gives `−1`, the other `+1`) and at all 176 arrows of D_5 ω_5 with two or three alternatives (152 with
2, 24 with 3); e.g. D_5 ω_5, `T = 60` (`1 2 3 4 4 3 2 5 5 W5 W4 3`) → `U = 89` (`1 2 4 3 5 5 W5 3 2 4 W4 3`),
`Id(c_{TU}) = y_2 + y_5 + y_7 + y_8`: `s′ = 1 2 4 5 3 3 2 4 5 W5 W4 3` gives `κ = −1`, `s′ = 1 2 5 3 4 4 3 2 5 W5 W4 3` gives
`κ = +1`. So P32.3 / P32.3′ are **ill-posed** at those arrows. The parameter-kept constant `−r_1r_2t_{12}t_{21}` at the 12
alternative-state arrows of D_4 ω_1 is confirmed (`inv_D4_w1_params.log`).]

## 4. The rule for the diagonal relations

**Rule 32.8 (diagonal relations from the states).** Let `T` be a whole type all of whose neighbours are whole. Then
    `D(T) = { μ ∈ κ^{N(T)} : Σ_U μ_U · λ_{TU}λ_{UT} · O_{TU} = 0 }`,   `O_{TU}` := the operator of `Φ_{TU}Φ_{UT}` on `M_{s_T}`,
where `Φ_{TU} = g_Tψ_dψ_{w^U}g_U` is built from `s_T, s_U` alone (§2). For an arrow without same-colour inversion `O_{TU}` is
the closed formula of Prop. 32.4(b); for a split or neutral move it is multiplication by the polynomial `r^{f_T}π^s_*(E_{TU})`
(Cor. 32.5).
* *Status of the parts.* "`D(T)` = the relations among the `λλ′O_{TU}`" is **[proved]** (Prop. 32.4(b) for inversion-free
  arrows; for inversion arrows the same argument gives `c_{TU} = λλ′Φ_{TU}Φ_{UT}` once `Φ_{TU} ≠ 0`, which is **[computed]**
  for every arrow of the cases run, `32_phirule.py`, since Prop. 32.4(a)'s non-vanishing argument uses the absence of
  inversions) [after R32: and, at every arrow at `T`, `[q^1]C′_{TU} = 1` ((F5), computed in the seven cases; it is what
  makes `α_{TU} = λ_{TU}Φ_{TU}` with `λ_{TU} ≠ 0`, R32 §1)]; `λ_{TU} = 1` for the canonical arrows is **[computed]** (Finding 32.3, P32.4). Without it the rule determines
  `D(T)` up to the rescaling `μ_U ↦ μ_U/(λ_{TU}λ_{UT})` — which is exactly the freedom of rescaling the arrows, so `B` up to
  isomorphism is unaffected.
* *Identity components suffice* **[computed; P32.2 for the test cases]**: at every whole type of sl_4 ω_2 (34 of 34; rerun
  with evaluation points in `[−10⁶, 10⁶]`, log `32_logs/locrule_A3_w2.log` — the first run had 5 pole hits with points in
  `[−50, 50]`), D_4 ω_1 (124 of 124), sl_5 ω_2 (143 of 143), the identity
  components of the 2-cycles have the rank of the 2-cycles (`32_locrule.py`, random evaluation at `3|N(T)| + 6` integer
  points). So `D(T) = ker(U ↦ Id(c_{TU}))`, and for inversion-free arrows `Id(c_{TU}) = r^{f_T+f_U}π^s_*(E_{TU}/e^U_K)` — **a rational
  function written down from the two states.** I have no proof that the identity component is injective on `B_2(T,T)` in
  general (a sketch: an element with a braid part in the exchange coset of `a, b` has a component on `(a b)` with a pole along
  `y_a = y_b`, which polynomiality forces the identity component to cancel; this is not written out for runs of length ≥ 2 or
  for the two-colour exchange cosets).
  [after R32: what `32_locrule.py` tested is `rank(Id at the points) = rank(full operators of the stored 2-cycles at the same
  points)` — two evaluation ranks, both lower bounds of true ranks, without a negative control (R32 §4). That is evidence,
  not a certificate; it is superseded by the certificate below. Still no proof in general; the referee's sketch of a residue
  argument (R32 §4: iterated residues along the divisors `y_a = y_b` of a `δ = 2` coset; the non-vanishing of the residue is
  missing) is not carried out either.]
* **[after R32] Certificate for P32.2 at a given type [proved — argument of R32 §1 (Rule 32.8) and §4, checked line by line
  by the fixer].** Let `T` be a whole type with whole neighbours; assume `[q^1]C′_{TU} = 1` and `Φ_{TU} ≠ 0 ≠ Φ_{UT}` for every
  `U ∈ N(T)` (non-vanishing proved for inversion-free moves, Prop. 32.4(a); computed otherwise, §5). Put
  `Id_U := Id(Φ_{TU}Φ_{UT})` (Prop. 32.4(c)'s closed formula at inversion-free arrows, the identity component of the
  operator otherwise) and let `M = (Id_U(p_i))_{i, U}` be its exact evaluation at integer points `p_1, …, p_m` avoiding the
  poles. Then
      `rank M ≤ dim span{Id_U} ≤ dim span{Φ_{TU}Φ_{UT}} = dim span{c_{TU}} ≤ dim B_2(T,T) = #runs(s_T) + #{D : δ(D) = 2}`.
  **If `rank M = #runs(s_T) + #{δ = 2}`**, then at this type: the 2-cycles span `B_2(T,T)` (degree-2 generation at `(T,T)`);
  `Id` is injective on `B_2(T,T)`; and `ker M = {ν : Σ_U ν_UΦ_{TU}Φ_{UT} = 0}`, i.e. `D(T) = {μ : (μ_Uλ_{TU}λ_{UT})_U ∈ ker M}`
  (`= ker M` when `λ = 1`, Finding 32.3). *Proof.* `Φ_{TU}Φ_{UT} ∈ g_TAg_T` has degree `2` (Lemma 32.2 twice), so it lies in
  `B_2(T,T)`; `c_{TU} = λ_{TU}λ_{UT}Φ_{TU}Φ_{UT}` with `λ_{TU}λ_{UT} ≠ 0` (one-dimensionality of `Hom¹` and `Φ ≠ 0`), which gives
  the equality of spans; `Id` is a linear function of the element (through its operator on `M_s`, §3), which gives the
  second inequality; an exact evaluation matrix has rank at most the rank of the function list, which gives the first; the
  last equality is Lemma 32.0.
  Equality of the two ends forces equality throughout: `Id` maps `B_2(T,T)` onto a space of the same dimension, and
  `ker M ⊇ ker(ν ↦ Σν_U Id_U) ⊇ ker(ν ↦ Σν_UΦ_{TU}Φ_{UT})`, all of dimension `|N(T)| − dim B_2(T,T)`. ∎
  So the certificate is a finite exact computation with no KLRW product; it needs no assumption on the choice of points.
  **Computed by the referee** (R32 §4; `checks/R32_rule.py`, logs `checks/R32_logs/rule_{A3_w2,D4_w1,A4_w2,D5_w1,A5_w2}.log`,
  `rule_A5_w3_wholeall.log`, `rule_D5_w5_wholeall_{0_520,520_1040,1040_1630}.log`; own code; `Id_U` from the closed formula
  at inversion-free arrows and from the referee's own operator of `Φ_{TU}Φ_{UT}` at inversion arrows, no stored 2-cycle used;
  `|N(T)| + 8` integer points; `dim B_2(T,T)` from the referee's own count): **the certificate holds at every type of sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 (34, 124, 143, 449, 561) and at every covered type of sl_6 ω_3 (463, 108 of them with
  inversion arrows) and of D_5 ω_5 (930, 344 with inversion arrows; `NH_3` runs included)**, and the kernel equals R31's
  `D(T)` (from R26b's products, canonical normalisation) at all of them. Controls: one 2-cycle's sign flipped — detected at
  28/28, 116/116, 133/133, 439/439, 546/546, 463/463, 919/924 types (the 5 misses are types where the flipped 2-cycle is zero);
  the closed formula used at an inversion arrow — detected at 12/16, 8/10, 82/88, 62/71, 90/108, 313/344 types (missed where
  the replaced 2-cycle is not in the support of `D(T)`). Further, with the 2-cycles through complements read from R26b's
  products, `rank(Id of all 2-cycles) = dim B_2(T,T)` at **every whole type** of sl_6 ω_3 (1003; 540 with a complement
  neighbour) and of D_5 ω_5 (1554; 624 with a complement neighbour): `Id` is injective on `B_2(T,T)` at every whole type there.
  (The referee found and fixed an evaluation bug of its own — `int()` truncation — and redid all evaluation runs; the
  superseded runs are in `R32_logs/superseded_int_eval/`, R32 §4.) Hence **P32.2 holds, certified, at all these types; it
  is not proved in general.**
* *What the rule says about complement types:* nothing. For a complement `U` (idempotent `g_s − Σε`), `Ag_{s_U}` has several
  summands, Lemma 32.1's uniqueness of the move fails in general, and `M_U` is not a ring of run-symmetric polynomials. Whole
  types with a complement neighbour are not covered either (their `D(T)` involves the 2-cycle through the complement).
  *Exploratory observation [computed on a random sample only; scratch script `SCRATCH/32_parts/t_compl.py A5_w3 60`, log in the
  same directory]:* for 60 random arrows between a whole type and a complement type of sl_6 ω_3, all have `min δ = 1` relative to
  the complement's source state `s_U`, with 1 to 8 cosets of `δ = 1`, and for **every** one of the 60 some `δ = 1` coset `d` gives
  `g_Tψ_dψ_{w^U}g_U` (with the complement idempotent `g_U`) **equal** to the stored arrow; the other cosets give non-proportional
  elements (or, twice, the same element up to sign). So the push–pull description extends to complements once one knows which
  coset to take and the idempotent `g_U` — neither of which is given by the states alone. Not pursued.

**Algorithm 32.9 (the diagonal relations at a whole type, without KLRW products).** Input: the state `s_T` and the states
`s_U` of the neighbours `U` (all whole; arrows from `[q^1]C′`). For each `U`: enumerate the double cosets `s_T → s_U` and take
the one with `δ = 1` (Lemma 32.1); its run-minimal `d`, the pieces, `ncc(d)`. If `ncc = 0`: `Id_U := r^{f_T+f_U}π^T_*(E_{TU}/e^U_K)`
(Prop. 32.4(c)). If `ncc > 0`: compute `Φ_{TU}Φ_{UT}` in the polynomial representation (`32_phirule.py`) and take its
identity component. (Taking an inversion-free whole state `s′` of the class of `U` and `±r^{…}π^T_*(E_{T s′}/e^{s′}_K)` gives
the same up to a sign; the sign `(−1)^{ncc}` of P32.3′ is right in most cases but fails for 18 of 513 arrows of D_5 ω_5, §5, so it
cannot be used blindly. [after R32, R12: it also fails at 8 arrows of sl_6 ω_3, and where `U` has two or three
inversion-free states the sign depends on which `s′` is taken (48 / 176 arrows of sl_6 ω_3 / D_5 ω_5; R32 §7) — the
alternative-state route needs the sign computed, i.e. the `Φ_{TU}Φ_{UT}` route.]) Then `D(T)` = the kernel of `U ↦ Id_U`, computed exactly by
evaluating the rational functions at ~~`≥ |N(T)|` random integer points (P32.2)~~ [after R32: this was not right as stated —
the kernel of an evaluation matrix is exact only once its rank reaches the known rank (R32 §1, Errors 3). Corrected:
exact evaluation at integer points **until the rank of the evaluation matrix reaches `#runs(s_T) + #{δ = 2}`** (Lemma 32.0);
then the kernel is exact by the Certificate under Rule 32.8 (which also needs `Φ_{TU} ≠ 0` at every arrow at `T`, computed
in the representation at inversion arrows, and `[q^1]C′_{TU} = 1`). If the rank stays below that bound the identity
components do not decide `D(T)` at `T`; this did not happen at any type where the referee ran the certificate.] All of this is `checks/32_locrule.py`'s
`prediction()` plus linear algebra. [after R32: `32_locrule.py` does not implement the rank bound; the referee's
`checks/R32_rule.py` does.] For inversion-free arrows the formula holds over `ℚ(params)` (proved; checked with all
parameters in sl_4 ω_2 and D_4 ω_1); for inversion arrows the `Φ_{TU}Φ_{UT}` route is exact at any parameters (operator
computation), the alternative-state route has a constant that is `±1` at parameters 1 and `±` a Laurent monomial in general
(§3).

**What the rule explains.** (1) *Pure-dot 2-cycles* (31 §1.3: "at every whole type the run-symmetric dots lie in the span of
the 2-cycles"): split and neutral moves give polynomials (Cor. 32.5); that they span the dot part is the computed fact of 31.
(2) *Braid parts* come only from merges (`f_U > 0`; Cor. 32.5, proved) [after R32, R10: proved **for inversion-free
arrows** only — Cor. 32.5 assumes Prop. 32.4's hypotheses; at inversion arrows nothing is proved]; in the three finding cases every merge gives one
except the 24 + 24 "merge-and-split" moves of D_4 ω_1 / sl_5 ω_2 whose merged pair has no `δ = 2` exchange coset at `T`
(`32_moves.py`, logs `32_logs/moves_*.log`). In 31's example `T = W1 W1 1 1 2 3 4 2` of D_4 ω_1 the braid
`ψ_3ψ_5ψ_6ψ_7ψ_6ψ_5` is, apart from the run crossing `ψ_3`, the exchange `ψ_5ψ_6ψ_7ψ_6ψ_5` of the two 2's (positions 5 and 8). (3) *Zero 2-cycles* (4 / 19 / 4 in the three finding cases):
`π^s_*(E_{TU}/e^U_K) = 0`, e.g. when the move's bigon product is symmetric in the split run. (4) *The coefficients `±2, ±1/2`* — a verified example [computed from the rule, parameters 1,
`SCRATCH/32_parts/t_two.py D4_w1`; the kernel agrees with the data because every 2-cycle at these types equals its prediction,
Finding 32.7]: D_4 ω_1, `T = W1 W1 1 1 2 3 4 2` (variables `y_2, y_3` the run `11`, `y_4, y_7` the two 2's). The four merges of
the two 2's give `Id = N_U/(y_4 − y_7)` with numerators `N_0, N_2, N_3, N_4` whose alternating sum is `(y_4 − y_7)²`, so
`c_0 − c_2 + c_3 − c_4` is the pure dot `y_4 − y_7` (the *antisymmetric* combination of the two exchanged strands); the pure-dot
2-cycles at `T` are `c_6 = −(e_1(11) + y_4 + y_7)`, `c_{56} = e_1(11)` and `c_{21} = y_4` (a split of the run `11`, Cor. 32.5:
`∂(u y_a·(t y_b + t′y_4)) = u t′y_4`). Since only `y_4` and `y_4 + y_7` are available, `y_4 − y_7 = 2y_4 − (y_4 + y_7)` forces the
relation `c_0 − c_2 + c_3 − c_4 − c_6 − 2c_{21} − c_{56} = 0`. So a coefficient 2 is the exchange's antisymmetric dot
`y_a − y_b` written in a basis that contains `y_a` and `y_a + y_b`. (Type `W1 W1 2 3 4 2 1 1` is the mirror image.)
(5) *Parameters:* the formula carries them explicitly — `t_{cc′}, u_k` in `E_{TU}`, one `r_c` per pair in `e^T_K, e^U_K`.

## 5. Blind tests (predictions in the section PREDICTIONS; outcomes as they came)

All runs exact over `ℚ` at parameters 1, under the watchdog (`22_watch.py`), whole types only.

**D_5 ω_1** (`sh checks/32_batch_lr.sh D5_w1`, 14:29–14:43, log `32_logs/locrule_D5_w1.log`, data `32_data/locrule_D5_w1.json`;
4412 arrows, 449 types, all whole):
* P32.1(a) **held**: every arrow pair has exactly one `δ = 1` coset and none with `δ ≤ 0` (4412 of 4412).
* P32.1(b) **held**: all 4274 inversion-free arrows satisfy LR with `κ = 1` (4219 exact, 55 zero on both sides).
* P32.2 **held**: at all 449 types the identity components have the rank of the 2-cycles.
* P32.3 **failed in part**: of the 138 arrows with same-colour inversions, 69 have an inversion-free whole state in the class of
  `U`; LR with it holds with a constant `κ`, but `κ = −1` for 57 and `κ = +1` for 12 (the other 69 have no such state; not
  covered by P32.3). The 12 are exactly the arrows with two inversions (`ncc = 2`), the 57 those with one
  (`checks/32_inversions.py D5_w1`; output read from the scratch copy of the script before P32.3′ was written, rerun with the
  stored script afterwards with the same counts, log `32_logs/inversions_D5_w1.log`: `κ = −1` for 33 + 24 arrows with `ncc = 1`,
  `κ = +1` for 12 with `ncc = 2`) — whence P32.3′ (`κ = (−1)^{ncc}`), which is therefore *not* tested by D_5 ω_1.
* P32.4(a) **held** (`sh checks/32_batch_phi.sh D5_w1`, log `32_logs/phirule_D5_w1.log`): `Φ_{TU} ≠ 0`, of degree
  `1 + o_T − o_U`, and the stored arrow equals `Φ_{TU}` for all 4412 arrows (138 with inversions).

**sl_6 ω_2** (`32_batch_lr.sh`, 14:43–14:50, log `32_logs/locrule_A5_w2.log`; 5766 arrows, 561 types, all whole):
* P32.1(a) **held** (5766 of 5766). P32.1(b) **held**: all 5650 inversion-free arrows, `κ = 1` (5646 exact, 4 zero on both
  sides). P32.2 **held** at 561 of 561 types.
* P32.3 **failed in part** again: of 116 inversion arrows, 58 have an inversion-free alternative state of `U`; `κ = −1` for 50,
  `κ = +1` for 8. **P32.3′ held** (`checks/32_inversions.py A5_w2`, log `32_logs/inversions_A5_w2.log`): the 50 are exactly the
  arrows with `ncc = 1` (26 from a run-free `s_T`, 24 from `s_T` with one 2-run), the 8 exactly those with `ncc = 2`.
* P32.4(a) **held** (`32_phirule.py A5_w2 --nocycle`, 14:54–15:13, log `32_logs/phirule_A5_w2.log`): `Φ_{TU} ≠ 0`, right degree,
  and stored arrow `= Φ_{TU}` for all 5766 arrows (116 with inversions). (b) follows, since the stored 2-cycles are the
  composites of the stored arrows (`32_check_loc.py`).

**sl_6 ω_3 — random sample of 150 of the 1003 whole types** (`sh checks/32_batch_triple.sh`, first part, 14:50–14:55, log
`32_logs/locrule_A5_w3_sample.log`, data `32_data/locrule_A5_w3_sample.json`; sample fixed by `random.seed(32)`; the 1678 arrows
from them to whole neighbours; their 171 arrows to complement neighbours skipped):
* P32.1(a) **held** (1678 of 1678). P32.1(b) **held**: all 1580 inversion-free arrows, `κ = 1` (1569 exact, 11 zero on both
  sides).
* P32.2 **held** at all 150 sampled types (64 with only whole neighbours; at the 86 with complement neighbours the test covers
  the 2-cycles through whole neighbours only).
* **P32.3′ held**: of the 98 inversion arrows, 32 have an inversion-free alternative state of `U`, and `κ = −1` for all 28 with
  `ncc = 1`, `κ = +1` for all 4 with `ncc = 2`; 66 have none (no claim).
  [after R32, R12: true **for the sample only**. **Computed by the referee** on all of sl_6 ω_3 (R32 §7; `R32_inv.py`,
  `R32_inv2.py`, logs `R32_logs/inv_A5_w3.log`, `inv2_A5_w3.log`, identical counts): of the 228 inversion arrows between
  whole types with an inversion-free alternative state, `ncc = 1` with one alternative: `κ = −1` at 156, **`κ = +1` at 8**
  (P32.3′ fails there, e.g. `T = 455` (`1 3 2 2 4 3 W3 W3 3 4 5`) → `U = 374` (`1 2 3 3 2 4 4 3 W3 W3 5`), unique
  `s′ = 1 3 2 2 4 3 3 W3 W3 4 5`, `Id(c_{TU}) = y_8²/(y_5 − y_8) = LR(s_T, s′)`); `ncc = 1` with two alternatives: **at all 48
  the constant depends on `s′`** (one gives `−1`, the other `+1`; P32.3′ ill-posed there); `ncc = 2`: `κ = +1` at all 16.
  So P32.3′ **fails on sl_6 ω_3** as a whole.]
* [after R32] P32.2: certified (not only tested) at all 463 covered types of sl_6 ω_3, and `Id` injective at all 1003 whole
  types (complement neighbours included) — computed by the referee, Certificate under Rule 32.8, R32 §4.
* P32.4(a) **held** on the same sample (`32_phirule.py A5_w3 --nocycle --sample 150`, 15:26–15:37, log
  `32_logs/phirule_A5_w3_sample.log`): `Φ_{TU} ≠ 0`, right degree, stored arrow `= Φ_{TU}` for all 1678 arrows (98 with
  inversions) — NH_3 runs included where the sample has them. **And for all of sl_6 ω_3** (`32_phirule.py A5_w3 --nocycle`,
  14:49–15:57, log `32_logs/phirule_A5_w3.log`, finished after the hand-back): stored arrow `= Φ_{TU}` for all 11 526 arrows
  between whole types (648 with inversions), `Φ_{TU} ≠ 0`, right degree — P32.4(a) **held** on the whole of sl_6 ω_3.
* Only a sample: the other 853 whole types were not tested. [after R32: by me; the referee's runs cover all of them for
  P32.2 (above) and P32.3′ (above), and the author's full `32_phirule.py` run covers all arrows for P32.4(a).]

**D_5 ω_5 — random sample of 150 of the 1554 whole types** (same seed):
* P32.4(a) **held** (`32_phirule.py D5_w5 --nocycle --sample 150`, 14:57–15:26, log `32_logs/phirule_D5_w5_sample.log`):
  `Φ_{TU} ≠ 0`, right degree, and stored arrow `= Φ_{TU}` for all 1947 arrows from the sampled types to whole neighbours (146
  with inversions).
* (`sh checks/32_batch_triple.sh`, second part, 14:55–15:28, log `32_logs/locrule_D5_w5_sample.log`, peak 2.53 GB, the only
  heavy job of mine at the time; 87 arrows to complement neighbours skipped.) P32.1(a) **held** (1947 of 1947). P32.1(b)
  **held**: all 1801 inversion-free arrows, `κ = 1` (1800 exact, 1 zero on both sides). P32.2 **held** at all 150 sampled
  types (95 with only whole neighbours, 55 with complement neighbours — there only on the whole-neighbour 2-cycles).
* **P32.3′ FAILED for 2 arrows**: of the 146 inversion arrows, 69 have an inversion-free alternative state of `U`; `κ = +1` for
  all 8 with `ncc = 2`, but for the 61 with `ncc = 1`, `κ = −1` for 59 and `κ = +1` for 2. (77 have no alternative state.)
  **All inversion arrows of D_5 ω_5** (run after the failure, to locate it; `checks/32_inversions.py D5_w5`, 15:29–15:40, log
  `32_logs/inversions_D5_w5.log`, peak 0.60 GB): of the arrows between whole types with an inversion-free alternative state of
  `U`, `κ = +1` for all 105 with `ncc = 2`; for `ncc = 1`, `κ = −1` for 390 and `κ = +1` for 18 — the 18 all go from a state with
  two runs of length 2 to a state with two or three such runs (e.g. `1 3 2 2 4 3 5 5 W5 3 4 W4 → 1 2 3 3 2 4 4 3 5 5 W5 W4`,
  types 131 → 44; 8 examples in the log). So the sign is not a function of `ncc`; it presumably depends on the isomorphism
  `P′_U ≅ P′_{s′}` (not examined).
  [after R32, R12 — **computed by the referee** (R32 §7; `R32_inv.py` / `R32_inv2.py`, logs `R32_logs/inv_D5_w5.log`,
  `inv2_D5_w5.log`, identical counts), over **every** inversion-free alternative state: of the 513 arrows, `ncc = 1` with one
  alternative: `κ = −1` at 214, `κ = +1` at **18**; `ncc = 1` with two or three alternatives: **at all 176 (152 with 2, 24 with
  3) the constant depends on `s′`**; `ncc = 2`: `κ = +1` at all 105. My count "390 / 18" is reproduced: `32_inversions.py`
  takes the first inversion-free alternative of the iso list and stops (lines 34–45, checked by the fixer), and that
  alternative gives `−1` at all 176 multi-alternative arrows, so the failures are exactly the 18 with a unique alternative. The explicit failure `131 → 44` is confirmed (`Id = LR = (y_7+y_9)(y_6+y_9)/(y_5 − y_9)`,
  `κ = +1`). The constant is `1/μ(s′)` with `Φ_{Ts′}Φ_{s′T} = μ(s′)c_{TU}` (proved, §3 after Finding 32.7), and `μ(s′)` is not
  normalised by anything — consistent with "depends on the isomorphism" above. P32.3′ is therefore false at the 18 arrows
  and ill-posed at the 176.]

## 6. Side questions

**(i) Can the arrows be rescaled so that every circuit of `D(T)` has coefficients `±1`?** [computed; `checks/32_rescale.py`,
logs `32_logs/rescale_{A3_w2,D4_w1}.log`, data `32_data/rescale_*.json`.] `D(T)` was recomputed from the full operators of the
stored 2-cycles (no injectivity assumption) at every type: `Σ dim D(T)` = 41 (sl_4 ω_2) and 193 (D_4 ω_1), equal to 31's counts.
All circuits were enumerated (52 and 274). sl_4 ω_2: all circuit coefficients are already `±1`. D_4 ω_1: ratios `2` and `½` occur
(47 of 1232 coefficients). A rescaling `α_{TU} ↦ l_{TU}α_{TU}` changes `c_{TU}` and `c_{UT}` by the same `l_{TU}l_{UT}`; the
condition is linear in the 2-adic valuations. **Answer for D_4 ω_1: yes for the diagonal relations alone, but no jointly** — no
rescaling makes all diagonal circuits `±1` *and* keeps every off-diagonal relation of 31 (all `±1` for the canonical arrows)
`±1` (the joint valuation system is inconsistent at `p = 2`; primes 3, 5, 7 do not occur). So in D_4 ω_1 the quadratic
relations of `B` cannot all be given coefficients `±1` by any normalization of the arrows. Not run on the larger cases here;
the referee of 31 (R31 §1.2, own code) reaches the same conclusion and also for D_5 ω_1 and sl_6 ω_2, and proves the
off-diagonal `±1` normalization unique up to vertex rescalings, a common scalar and signs.

**(ii) `⋆` and norms.** Not computed. What the results here give: `Hom¹(P′_U, P′_T)` is one-dimensional and every type is
`⋆`-fixed (26 Prop. 26.13), so `α_{TU}^⋆ ∈ κ^× α_{UT}` automatically; the scalar was not determined. The push–pull form
suggests the symmetric statement directly: `Φ_{UT}` is the push–pull along `d^{−1}`, and the identity component of
`c_{TU} = Φ_{TU}Φ_{UT}` is the localization of the Euler class `E_{TU}/e^U_K` pushed to `T` — a "norm" in the geometric sense
(composition of a correspondence with its transpose). No positivity statement was extracted.

**(iii) Question 31.4** (is `B` determined by `C′` mod `q⁴`?). The results here bear on it only indirectly: at every whole type
with whole neighbours the diagonal relations are determined by the **states** (Rule 32.8; the arrows by Finding 32.3), i.e. by
the combinatorics of the block, without the canonical-basis Gram matrix. Whether `C′` mod `q⁴` alone determines them was not
examined.

**(iv) Relation to the referee's report on 31 (`R31_referee.md`, received while this front was running; read: §1.2, §5,
"Errors, ranked"; its scripts not rerun here).**
* *Linear recovery of one `D(T)` (R31 §5.3).* The referee shows, in six cases, that `D(T)` is the sum of the spaces `Z_W` lying
  in it (or the intersection of those containing it), where `Z_W` is defined from **all other** quadratic relations —
  off-diagonal ones and the diagonal relations of the neighbouring types — and the degree-3 numbers `[q³]C′`. That is a
  certificate that a single `D(T)` is determined, linearly, by everything else. Rule 32.8 is of a different kind: it computes
  `D(T)` directly from the states `s_T, s_U`, without any other relation and without `C′`, but only at whole types whose
  neighbours are whole. The two are complementary, and they agree where both apply (the rule reproduces the stored `D(T)`
  exactly, Finding 32.7 / P32.4, and the referee's certificate is a property of those same `D(T)`). [after R32: the
  agreement `D_rule(T) = D_R31(T)` was confirmed by the referee, with a certificate, at every covered type of all seven
  cases (R32 §4; §4 above).]
* *Does the combination close the gap?* ~~Not directly. One would like to take `D(T)` from Rule 32.8 at the covered types and
  recover the rest by the certificate. But the certificate at an uncovered `T` uses the diagonal relations of `T`'s
  neighbours, and **no uncovered type has all its neighbours covered**: in sl_6 ω_3 the 657 uncovered types (117 complements
  and 540 whole types adjacent to a complement) and in D_5 ω_5 the 700 uncovered types each have an uncovered neighbour
  (`SCRATCH/32_parts/cover2.py`, counts from the stored arrow lists). So the uncovered region would have to be solved
  simultaneously — the global problem that R31 leaves open. Not attempted.~~
  [after R32: **the answer "not directly … would have to be solved simultaneously" is WITHDRAWN** (R32 Errors 1, repair R1).
  The counting fact is right — every uncovered type has an uncovered neighbour, confirmed by the referee (`R32_scope.py`,
  `R32_logs/scope.log`: "uncovered types all of whose neighbours are covered: 0" in both cases) — but the certificate at `T`
  does not need *all* neighbours: at a pair `(T, W)` the only diagonal rows are `D(T)⊗α_{TW}` and `α_{TW}⊗D(W)`, so `Z_W`
  needs only `D(W)` (besides the off-diagonal relations), and the certificate at `T` may use just the pairs whose other end
  is already known. **Answer: yes, given the off-diagonal relations and `[q³]C′`** [computed by the referee; R32 §6,
  `checks/R32_combo.py`, logs `checks/R32_logs/combo_*.log`]: propagated from the covered types and the types with
  `D(T) = 0`, R31's certificate (either form) reaches all 1120 types of sl_6 ω_3 in 3 rounds (455 + 181 + 1 newly
  certified; 463 covered + 20 with `D(T) = 0` known at the start) and all 1630 types of D_5 ω_5 in 2 rounds (583 + 107;
  940 known at the start: 930 covered, 16 with `D(T) = 0`, 6 of them covered), complements included; 517 of the 657 resp.
  617 of the 700 uncovered types have at least one covered neighbour; without Rule 32.8 (only the `D(T) = 0` types known)
  the propagation does not start (0 types, logs `combo_*_norule.log`). Caveats, as in §0: the off-diagonal relations were
  taken from the stored data; in a products-free pipeline they come from Conjecture 31.3 and Rule G, which itself needs the
  diagonal relations — whether signs and uncovered diagonal relations can be propagated jointly is open; the membership of
  `Z_W` in `D(T)` was decided with the stored `D(T)` (equivalent to R31's rank formula with `[q³]C′`). What remains open for
  the triple-colour cases is therefore the off-diagonal relations (their signs) near the complements, not the diagonal ones
  given the rest. The scratch script `cover2.py` is not relied on.]
* *Rescaling (R31 §1.2).* The referee proves computationally that a rescaling making every off-diagonal coefficient `±1` is
  unique up to vertex rescalings, one common scalar and signs; hence the diagonal ratios are invariants, and the diagonal 2's
  cannot be removed. My side question (i) reached the same conclusion for D_4 ω_1 with independent code (the joint valuation
  system is inconsistent) — consistent with R31 (which also covers D_5 ω_1 and sl_6 ω_2).
* *Coefficients (R31 §5.2).* 31's set `{±1, ±2, ±½}` of echelon coefficients depends on the order of the 2-cycles (sorted order
  gives also 4 in sl_6 ω_3 and 3, 5/2 in D_5 ω_5). Nothing here uses that set as an invariant: the example of §4(4) is a
  **circuit** (a minimal relation, unique up to a common factor, so its coefficient ratios do not depend on any ordering),
  and by R31 §1.2 its ratio 2 is invariant under every rescaling that keeps the off-diagonal coefficients `±1`.
* *Rule G* (31 §3.3; R31 now also confirms it on D_5 ω_1): the off-diagonal signs follow from `[q³]C′` once *all* diagonal
  relations are known. In the cases with only whole types (sl_4 ω_2 … sl_6 ω_2, D_4 ω_1, D_5 ω_1) Rule 32.8 supplies all of
  them, so there Conjecture 31.3 + Rule G + Rule 32.8 together describe `B` up to isomorphism from the states and `C′` mod `q³`
  alone — conjecturally, since 31.3 and Rule G are computed rules, not theorems. With complement types this chain is broken
  at the uncovered types. [after R32: more precisely — given the off-diagonal relations, the diagonal relations at the
  uncovered types follow from Rule 32.8 and R31's certificate (bullet "Does the combination close the gap?" above, computed
  by the referee); but Rule G needs
  the diagonal relations to give the off-diagonal signs, so near the complements the two would have to be propagated
  jointly, which is open. Mixing Rule 32.8 (normalisation of `Φ_{TU}`) with Rule G (canonical normalisation) also uses
  `λ_{TU} = 1`, which is computed, not proved (R32 Errors 2(iii)).]

## 7. Status

*[after R32: this section was brought into line with the repaired text; REVISION NOTES at the top.]*

**Proved** (standing facts: 01 Def. A.2 and Thm. A.5 (polynomial representation, faithful), 26 Lemmas 26.1–26.4, positivity of
`C′` (26 (F1) for the computed families; 30 Thm. 30.1(d′) in general); [after R32, repair R4] **(F5) of 26 §7.1,
`[q^1]C′ ≤ 1` entrywise — computed in the seven cases, not known in general — used for "exactly one" in Lemma 32.1, for
Prop. 32.4(b), (c), Rule 32.8 and the Certificate under it; without it Lemma 32.1 reads `#{D : δ(D) = 1} = [q^1]C′_{TU}`**):
* Lemma 32.0 (`dim B_2(T,T) = #runs + #{δ = 2 cosets}` for whole `T`) [after R32: a dimension formula, not a basis]; Lemma 32.1 (unique `δ = 1` coset per arrow between whole
  types) [after R32: under (F5); in general `#{D : δ(D) = 1} = [q^1]C′_{TU}`, none with `δ ≤ 0`]; Lemma 32.2 (degree of `Φ_{TU}`); Lemmas 32.A, 32.B; Lemma 32.C (standard argument; the composition order also
  machine-checked for `n ≤ 5`) [after R32: the composition order is now closed by the orientation argument, §3 (R7)].
* [after R32, R7] Pieces are intervals in `s_T` and in `s_U` (§2); `ψ_dψ_{w^U}` is a reduced word (after Lemma 32.2) — lines
  supplied by R32 §1, verified by the fixer. `Φ_{TU}` does not depend on the reduced words chosen when `d` has no same-colour
  inversion (fixer's remark from Lemma 32.B and faithfulness, §2 Definition).
* **Prop. 32.4 (localization rule)** for arrows between whole types whose move has no same-colour inversion: `α_{TU} ∈ κ^×Φ_{TU}`,
  the operator of the 2-cycle, and its identity component `λ_{TU}λ_{UT} r^{f_T+f_U}π^T_*(E_{TU}/e^U_K)`; Cor. 32.5 (split / neutral
  moves: pure dots, the divided-difference formula), Cor. 32.6 (merge of two singletons) [after R32: hypotheses (H1)–(H4)
  of §3 — (a) under (H1)–(H3) only, (b), (c) need `[q^1]C′_{TU} = 1`; Cor. 32.6 proves a non-zero `(a b)`-component of the
  operator, not a "braid part"].
* Rule 32.8 in the form "`D(T)` = the relations among the operators `λλ′Φ_{TU}Φ_{UT}`", for whole `T` with whole neighbours and
  inversion-free arrows; for inversion arrows it needs `Φ_{TU} ≠ 0`, which is only computed. [after R32: and `[q^1]C′_{TU} = 1`
  at every arrow at `T`.]
* [after R32, R3] **The Certificate under Rule 32.8** (argument of R32 §§1, 4, checked by the fixer): if
  `rank(Id_U(p_i)) = #runs(s_T) + #{δ = 2}` at integer points, then at that `T` the 2-cycles span `B_2(T,T)`, `Id` is injective
  on it and `D(T)` is the kernel (given `Φ ≠ 0` and `[q^1]C′ = 1` at the arrows at `T`).
* [after R32, R12] **The constant of P32.3 exists** (one-dimensionality; `κ = 1/μ(s′)`, §3 after Finding 32.7; argument of
  R32 §7, checked by the fixer); it depends on the normalisations, so a sign rule is not to be expected a priori.

**Computed** (exact, parameters 1 unless said; scripts and logs at each statement):
* the canonical arrows equal `Φ_{TU}` (scalar 1) for every arrow between whole types of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (finding),
  D_5 ω_1 and sl_6 ω_2 (blind), and on the arrows out of 150 sampled whole types of sl_6 ω_3 and of D_5 ω_5 (blind); hence
  `λ_{TU}λ_{UT} = 1` and Prop. 32.4(c) holds exactly there (with all parameters kept in sl_4 ω_2 and D_4 ω_1);
  [after R32, R9: **and on all 11 526 arrows between whole types of sl_6 ω_3** (648 with inversions; `Φ_{TU} ≠ 0`, right
  degree; `32_logs/phirule_A5_w3.log`). sl_5 ω_2 is a finding case. Blind status: D_5 ω_1 by the author's word only;
  sl_6 ω_2, the samples and all of sl_6 ω_3 verifiably blind (R32 §5; §0 "Tests"). `λ = 1` is observed, not proved.]
* identity components have the rank of the 2-cycles at every whole type of the five cases with only whole types, and at the
  150 sampled types of sl_6 ω_3 and of D_5 ω_5 (P32.2); [after R32: these were random-point rank comparisons; P32.2 is now
  **certified** at every type of the five cases and every covered type of sl_6 ω_3 / D_5 ω_5, and `Id` is injective at every
  whole type of the two triple cases — computed by the referee, below]
* for inversion arrows: `c_{TU} = Φ_{TU}Φ_{UT}` exactly (D_4 ω_1, sl_5 ω_2 directly; elsewhere through P32.4(a)); with an
  inversion-free state of `U` the closed formula holds up to a constant `±1` (parameters 1; `±` a Laurent monomial with
  parameters, D_4 ω_1), which is `(−1)^{ncc}` in all cases of D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 and the sl_6 ω_3 sample but
  not in 18 of the 513 cases of D_5 ω_5; [after R32, R12: nor on all of sl_6 ω_3 (8 failures among the 228 arrows with an
  alternative), and the constant depends on the alternative state at 48 (sl_6 ω_3) / 176 (D_5 ω_5) arrows — computed by
  the referee, R32 §7; for the bubble-sort word of `d` — independence of the word at inversion arrows tested by the
  referee at 192 arrows, not proved (R11)]
* the classification of the `δ = 2` cosets in all seven cases (`checks/32_delta2.py`, logs `32_logs/delta2_*.log`): single-strand
  exchanges between two runs of lengths (1,1) or (1,2), alone or simultaneously in up to four colours;
* side question (i) for sl_4 ω_2 and D_4 ω_1.

**Predictions and outcomes** (recorded before the runs, times in the PREDICTIONS section): P32.1(a),(b) — **held** on D_5 ω_1
and sl_6 ω_2 (all arrows) and on the 150-type samples of sl_6 ω_3 and D_5 ω_5; P32.2 — **held** in the same four; **P32.3 —
failed** on D_5 ω_1 (12 of 69) and sl_6 ω_2 (8 of 58), exactly at the arrows with two inversions; **P32.3′ — held** on sl_6 ω_2
(58 of 58) and the sl_6 ω_3 sample (32 of 32), **failed** on the D_5 ω_5 sample (2 of 69; 18 of 513 over all of D_5 ω_5); P32.4(a) — **held** on sl_5 ω_2,
D_5 ω_1, sl_6 ω_2 (all arrows) and the samples of sl_6 ω_3 and D_5 ω_5.
[after R32: (R12) **P32.3′ also fails on all of sl_6 ω_3** (8 arrows with a unique alternative state, outside the sample) and
is **ill-posed** at the 48 / 176 arrows of sl_6 ω_3 / D_5 ω_5 where the constant depends on the alternative state (computed
by the referee, R32 §7). (R9) P32.4(a) **held on all 11 526 arrows between whole types of sl_6 ω_3**; sl_5 ω_2 is a finding
case, not a test of P32.4. Blind status (R32 §5): verifiable against commit `8bb96b7` — P32.1, P32.2, P32.3′ on the two
samples; P32.4 on sl_6 ω_2, the two samples and all of sl_6 ω_3; the D_5 ω_5 inversion run. By the author's word only —
P32.1–P32.3 on D_5 ω_1 and sl_6 ω_2; P32.3′ on sl_6 ω_2; P32.4 on D_5 ω_1.]

**[after R32] Confirmed independently by the referee** (`R32_referee.md` §0 and §§1–4, 6–8; own code `checks/R32_lib.py` from
01 Def. A.2, validated against R26b's klrw products with negative controls, `R32_logs/validate_*.log`): every proof of §§1–3
line by line (Lemmas 32.0, 32.1 (with the hypothesis (F5) made explicit), 32.2, 32.A, 32.B, 32.C, Prop. 32.4 (a)–(c), Cor.
32.5, 32.6); Lemma 32.1's conclusion at every arrow between whole types of all seven cases (`scope.log`; brute force in four,
`prop_*.log`); Prop. 32.4 (a)–(c) with parameters kept in sl_4 ω_2, D_4 ω_1 and at parameters 1 on all of sl_5 ω_2, D_5 ω_1
and the 640 inversion-free arrows of a 25-type D_5 ω_5 sample with `NH_3` runs (`prop_*.log`); Cor. 32.5 and 32.6 with
parameters and the three quoted examples (`cor.log`); Finding 32.3 / P32.4 (`λ = 1`) at the operator level on all arrows of
sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1 and at the element level through klrw on samples (`klrw_lambda_*.log`); Finding 32.7;
Rule 32.8 (`D_rule(T) = D_R31(T)`) at every type of the five all-whole cases and every covered type of sl_6 ω_3 / D_5 ω_5
(`rule_*.log`); §1 (ii) except "without dots" and the classification of the `δ = 2` cosets (`cosets*.log`); the scope
numbers 463 / 1120 and 930 / 1630 (`scope.log`); P32.3's failure (explicit arrow `395 → 25` of D_5 ω_1, R32 §7); P32.3′'s
failure on D_5 ω_5 (18 of 513, twice); the coefficient-2 example of §4(4) as operators and equal to R31's `D(T)`
(`two_D4_w1.log`); the samples (seed 32, reproduced; they contain 3-runs and every move kind, `sample.log`).
*With my data only:* P32.4 on all of sl_6 ω_3 (my run; the referee's element-level sample of 120 agrees).
*Not checked by the referee:* side question (i) (R31 did it with its own code); `⋆`; the exploratory complement observation
(§4, `t_compl.py`); the parameter-kept P32.3 constant beyond D_4 ω_1; Rule 32.8 with parameters beyond sl_4 ω_2, D_4 ω_1; my
console-only claims (`t_arrows.py`, `t_alt.py`, `cover2.py`) except where recomputed.

**[after R32] Computed by the referee, not by me** (reported here, not re-derived; scripts `checks/R32_*.py`, logs
`checks/R32_logs/`; numbers checked by the fixer against the last lines of the logs):
* **The Certificate for P32.2** holds at every type of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 (34, 124, 143, 449, 561)
  and every covered type of sl_6 ω_3 (463) and D_5 ω_5 (930); `Id` is injective on `B_2(T,T)` at every whole type of
  sl_6 ω_3 (1003) and D_5 ω_5 (1554) (R32 §4; `R32_rule.py`, `rule_*.log`). §4, under Rule 32.8.
* **Rule 32.8 + R31's certificate reach every type** of sl_6 ω_3 (3 rounds) and D_5 ω_5 (2 rounds), given the off-diagonal
  relations (from the data) and `[q³]C′`; without the rule nothing (R32 §6; `R32_combo.py`, `combo_*.log`). §0, §6(iv).
* **An explicit basis of `B_2(T,T)`**: `{e_1(R)g_T} ∪ {Ψ_D : δ(D) = 2}`, certified at every whole type of the five all-whole
  cases and 200 random whole types each of sl_6 ω_3, D_5 ω_5 (R32 §1; `R32_basis.py`, `basis_*.log`). §1.
* **Dots in the `δ = 2` cosets**: 0/15, 26/112, 24/134, 254/601, 284/788, 1244/2317, 2836/4065 (R32 §1; `R32_cosets.py`,
  `cosets*.log`). §1 (ii).
* **P32.3′ on all of sl_6 ω_3 and every alternative state**: fails at 8 arrows; the constant depends on `s′` at 48 arrows of
  sl_6 ω_3 and 176 of D_5 ω_5 (R32 §7; `R32_inv.py`, `R32_inv2.py`, `inv*_*.log`). §§0, 3, 5.
* **Independence of the reduced word of `d`** at 192 inversion arrows (16 + 10 + 92 + 74) — tested, not proved (R32 §2.1;
  `prop_*.log`). §2.
* **Scope detail**: the closed formula covers every 2-cycle only at the types without inversion arrows (34/34, 108/124,
  133/143, 361/449, 490/561 in the five all-whole cases; 355 of 463 and 586 of 930 covered types in the triple cases);
  inversion arrows between whole types 0, 24, 16, 138, 116, 648, 1194, with an inversion-free alternative state 0, 12, 8,
  69, 58, 228, 513 (R32 §6; `scope.log`).

**[after R32] Withdrawn or corrected after R32** (the original wording is kept in place, struck through or marked):
"combining [Rule 32.8] with R31's certificate does not close the gap" / "the uncovered region would have to be solved
simultaneously" (§0, §6(iv); withdrawn, R1); "What this means for the resolution" (§0; overstated, replaced by the
referee's wording, R2); "computed exactly by evaluating … at `≥ |N(T)|` random integer points" (Algorithm 32.9; corrected,
R3); "exactly one" in Lemma 32.1 and `dim Hom¹ = 1` in Prop. 32.4 without the hypothesis `[q^1]C′_{TU} = 1` (R4); "a single
basis braid without dots" (§1 (ii); wrong, R6); "the delicate point … the machine check confirms" (Lemma 32.C; replaced by an
argument, R7); the §0 formula without `λλ′`, "merges give … braid parts (Cor. 32.6)", "braid parts only from merges",
"explains", "full rank at all 150 types", Cor. 32.6 "braid part" (R10); "P32.3′ held on the sl_6 ω_3 sample" is true but
must not be read as covering sl_6 ω_3 — P32.3′ fails there and is ill-posed at multi-alternative arrows (R12); sl_5 ω_2 as a
test case of P32.4 (now a finding case, R9).

**Conjectural.** That `Φ_{TU} ≠ 0` and `α_{TU} = Φ_{TU}` for every arrow between whole types of every minuscule pair (the
second is a statement about klrw's choice of basis braid as much as about the algebra); that the identity component is
injective on `B_2(T,T)`. (The sign `(−1)^{ncc}` is *not* conjectured: it failed, §5.) [after R32: injectivity is certified
at every type where the referee ran the certificate (above) and open in general; `Φ_{TU} ≠ 0` is proved for inversion-free
moves; that `Φ_{TU}` does not depend on the reduced word of `d` at inversion arrows (tested at 192 arrows) is also open;
`[q^1]C′ ≤ 1` ((F5)) is needed in general.]

**Not done / not checked.** Complement types (only an exploratory sample, §4); a closed formula for inversion arrows without
an inversion-free alternative state; `⋆`; side question (i) beyond D_4 ω_1; the localization rule with parameters kept beyond
sl_4 ω_2 (the parameters enter only through `E_{TU}` and the `r`-powers, and 31 §1.3's homogeneity argument applies, but this
was not checked separately); a proof of P32.2; a second check of the scripts of this front by anyone else (not refereed).
[after R32: refereed — `R32_referee.md`; "not refereed" no longer applies. The localization rule with parameters kept was
also checked in D_4 ω_1 (Finding 32.7; confirmed by the referee). Still not done: a proof of P32.2 (the referee's residue
route, R32 §4, is a sketch); a proof that `Φ_{TU} ≠ 0` and that `Φ_{TU}` is independent of the reduced word at inversion
arrows; the joint propagation of off-diagonal signs and uncovered diagonal relations near the complements (R1); D_6 ω_1,
the first case where the rule could give something new (R2).]

**Rules.** No file outside `proofs/` and the scratchpad written; nothing under `klrw/` touched; no git command; the job
`29_thresh.py` not touched. Jobs above 1 GB: only one at a time (the `32_rescale.py D4_w1` run peaked at 1.01 GB while two
small jobs of mine (< 0.5 GB) ran; `32_locrule.py D5_w5 --sample 150` peaked at 2.53 GB as my only heavy job; all jobs under
the watchdog). Processes stopped: only my own (the 2-cycle part of `phirule D5_w1` at 14:54 — redundant; the batch shell of
`32_batch_phi_triple.sh` at 15:41, so that its multi-hour D_5 ω_5 part never started).
[after R32: the revision edited only this file; no computation was run, no file created, no git command, no process
started or stopped.]

**Files.** Write-up `proofs/32_diagonal_relations.md`. Scripts `checks/32_cycles.py` (2-cycles as elements, cosets),
`32_moves.py` (move kinds), `32_loc.py` (localized polynomial representation), `32_check_loc.py` (validation against klrw),
`32_gysin_check.py` (Lemma 32.C), `32_locrule.py` (P32.1–P32.3), `32_phirule.py` (P32.4), `32_inversions.py` (P32.3′),
`32_delta2.py` (`δ = 2` cosets), `32_rescale.py` (side question (i)); batches `32_batch_lr.sh`, `32_batch_phi.sh`,
`32_batch_phi_triple.sh`, `32_batch_triple.sh`. Data `checks/32_data/{cycles,locrule,phirule,rescale}_*.json`; logs
`checks/32_logs/`. Exploration scripts (not relied on except where named) in `SCRATCH/32_parts/`.
[after R32] Results marked "computed by the referee" come from the referee's files (see `R32_referee.md`, last section):
`checks/R32_{lib,validate,prop,cor,klrw_lambda,rule,basis,cosets,scope,combo,inv,inv2,two,sample,sample2}.py`, logs
`checks/R32_logs/` (superseded evaluation runs in `R32_logs/superseded_int_eval/`).
