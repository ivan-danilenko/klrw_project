# 37. A local rule for the off-diagonal relations R(T, V)

## REVISION NOTES (after R37)

*Fixer for the referee report `R37_referee.md`, started 2026-12-03 ≈ 15:07. Every changed passage below is marked
"[after R37]". Results that are the referee's, not the author's, are labelled **[computed by the referee]** and cited to
`R37_referee.md` (section) and its scripts `checks/R37_*.py` / logs `checks/R37_logs/` / data `checks/R37_data/`; they were
not re-derived here. Before quoting a number the fixer read the corresponding log (or data file, where the log does not
print the number). Withdrawn or weakened statements are kept in place, marked; nothing was deleted. No git command was
run (statements about commits are the referee's, R37 §4). Only this file was edited. Status of each item of the repair
list of R37 (ticked off as done):*

* R1 (`det N ≠ 0` among the hypotheses; certificate-free case; counts) — **applied** (§0 first paragraph: old sentence
  struck and corrected; §1 hypothesis (detN) added; Cor. 37.3 tag; new **Theorem 37.3′** after Cor. 37.3 with (H-a)–(H-d)
  and the status of each, and a table of the pairs that depend on the certificate; §8 "Proved" header and the Prop. 37.2,
  Cor. 37.3 bullets). STATUS row 37 is not this fixer's file and was not edited. Checked by the fixer: every count of the
  table against 37's `37_logs/shapes_*.log` (e.g. sl_5 ω_2 `b = 1` with an inversion coset: 232 + 8 + 64 = 304; D_5 ω_5
  `b ≥ 2`: C 9686 + 3474 + 1676 + 250 and F 4 = 15 090) and, for D_5 ω_1, sl_6 ω_2, sl_6 ω_3, against the referee's
  data `R37_data/rule_*_all.jsonl.gz` (read-only Python count: identical). *Precision added by the fixer:* the
  certificate-free case is `Δ_2 = {D_0}`, not "`b ≤ 1`": the `b = 1` pairs whose single `δ = 2` coset has an inversion
  (40 / … / 11 880) also need a (`1 × 1`) certificate — R37 Errors 1 says so, while R37 §0 ("proved only when `b ≤ 1`")
  and §2.1′ ("all 15 090 … with `b ≥ 2` (every pair that needs the certificate)"; "the remaining ≈ 96 500 … `b ≤ 1` …
  where the rule is certificate-free") are looser: of the 11 880 D_5 ω_5 pairs with `b = 1` and an inversion coset, the
  referee's 2004-pair sample contains 237 (fixer's count on `R37_data/rule_D5_w5_s2000.jsonl`); the other ≈ 11 600 were
  checked only by 37's own run.
* R2 (Prop. 37.2(b) as the case `Δ_2 = {D_0}`; Remark (2) and P32.2) — **applied** (Prop. 37.2(b): restatement added
  below the original; Remark (2): old sentence struck, kept, withdrawn with the referee's three reasons; §8 bullet).
  Checked: Lemma 37.6's proof gives "only `D_0` is inversion-free" for every pair of states, so (I2) ⇔ `Δ_2 ⊆ {D_0}`;
  for `T = V`, `D_0(s,s)` is the identity coset, `δ = 0`.
* R3 (Lemma 37.1(c) vacuous) — **applied** (Lemma 37.1: clause kept, marked vacuous with the reason; not removed, so
  that the citation of 35 Lemma 35.1(d) stays visible). Checked: Prop. 37.2's proof of (b) cites only Lemma 37.1(b); no
  other place uses (c).
* R4 ("0 or ±1" at parameters 1; signed Laurent monomials with parameters kept) — **applied** (§0; §3 after the table;
  start of §4, covering its closed sign formulas, as R4 asks; §5 opening and "Proved" (iii); start of §Outcomes, covering
  P37.1(d) and the "all coordinates `±1`" lines of the outcomes; §8 "Computed"). The hashed prediction text of P37.1(d)
  is not changed (note placed after it). Checked by the fixer: the referee's logs `R37_logs/rule_{A3_w2,D4_w1}_params.log`
  and `rule_{A4_w2_params,D5_w1_params_s1000}_dedup_summary.log` ("coordinates signed Laurent monomials": 328 / 2590 /
  3152 / 828, i.e. every pair with `b > 0`; "`R_rule` = stored R with parameters kept": 380 / 3090 / 3816 / 1000), and a
  read-only count on the data `R37_data/rule_*_params*.jsonl` (de-duplicated by pair): 8 / 21 / 27 / 39 distinct values,
  1012 / 8054 / 10 038 / 2455 coordinates, constant `1`: 644 / 5006 / 6162 / 1605, bare `−1`: 0 in all four.
* R5 (sign of a square: "given by 2-path quantities", coboundary question not decided) — **applied** (§0 "Signs in
  closed form"; §4 "The sign of a square"; §4 "Why the normalisations SQ−, CIR+ … fail": in all three places the old
  wording is struck and kept, replaced by the referee's wording). Checked: no other occurrence of "not of arrow
  quantities" / "not a product of signs attached to the arrows" in the file.
* R6 (headline count: pairs that test signs) — **applied** (§0 after the headline; §Outcomes, outcome summary of P37.1
  and P37.2; §8 "Computed", first bullet). Checked by the fixer: the (c1) counts against the last lines of 37's
  `37_logs/rule_*.log` (260, 2360, 2734, 15 548, 20 176, 36 780, 71 650; "(c1) … detected" equals the number of pairs
  whose stored `R` is neither 0 nor everything by construction of the control, `37_rule.py` lines 181–188), and the
  sums: 149 508 + 73 786 = 223 294; blind cases 144 154 + 71 854 = 216 008. The referee's §4 (i) remark (which parts of
  P37.1 were forced) added to the summary as well.
* R7 (356 → 304; §7 (iii) CPU-hours) — **applied** (§5 "Computed", the (P) bullet; §7 (iii); old numbers struck and
  kept). Checked by the fixer: `37_logs/shapes_A4_w2.log` lines "P k=1 b=1: 0 inversion-free …: 232", "…; some move
  with inversion: 8", "P k=2 b=1: 0 inversion-free …; some move with inversion: 64" — 304; the other four numbers
  (40, 262 = 142 + 24 + 96, 1506 = 540 + 66 + 900, 1808 = 1044 + 52 + 712) agree with their logs. For (iii): 34 §5
  (`34_joint_propagation.md`, "Scaling to D_6 ω_6", item 1) gives 0.56 ms per pair at D_5 ω_5 and "one to two orders of
  magnitude more" at D_6 ω_6; the complement pairs are 9 543 130 − 2 366 244 = 7 176 886 (`37_logs/cost.log`); hence
  ≈ 11.2–112 CPU-hours.
* R8 ("no `C′`", "no KLRW product", comparison with 34) — **applied** (§0 both sentences; after Cor. 37.3; §7 measured
  times, "needs no `C′` at all", "Against the global propagation"). Checked: R37 §5's description of 34's output against
  34 §5 (`34_joint_propagation.md`: `C′` mod `q^4`, GF(2) elimination of sign bits — relations up to arrow signs).
* R9 (P37.3: inputs, `b = 0` pairs, "local") — **applied** (§0 "Complement types"; §6 "Complement types": a paragraph
  after the outcome listing the four inputs, the `b = 0` pairs and what "local" means, with the referee's 400-pair
  confirmation; "built from the states" withdrawn; §Outcomes P37.3 (a) and the closing sentence; §8 "Computed").
  Checked by the fixer: `37_compl.py` docstring and lines 56–59 (35's cache `G_CASE_p1.pkl`, table
  `35_data/arrowrule_CASE.json`, `assert all(v["kappa"] == "1" …)`), lines 111–114 (`b == 0` → mode "b=0", nothing
  computed); the last lines of `37_logs/compl_A5_w3.log` ("mode b=0: 4654", "mode delta<=2 keys: 17982", (c1) 16 584);
  the referee's `R37_logs/compl_A5_w3_400.log` (400 / 400; `b = 0`: 67, all zero; κ = 1 at 757; 112 of 112 idempotents;
  (c3) not detected 44, detected 223, vacuous 32; (c2) detected 117, not detected 216).
* R10 (§7: factor 3–30 a guess; inversion share at D_6 ω_6) — **applied** (§7, after the extrapolation; "known cost" in
  "Against the global propagation" qualified). Checked by the fixer against `R37_logs/cost.log` (sample of 2000: `b=0`
  697; "b>0, closed formula (no inversion)" 779; "b>0, needs operators (inversion coset or move)" 524; `b` up to 10;
  "k>=9": 2; type-order check 300 / 300, control 97 of 100) and the arithmetic (1052 / 113 296 = 9.29 ms; × 2 366 244 =
  6.1 h; × 3–30 = 18–183 h).
* R11 (blindness: git-verifiable vs. internal records) — **applied** (§Predictions: new paragraph after P37.3; §0's
  headline points to it). The classification is copied from R37 §4 without strengthening; the fixer re-checked only what
  needs no git (hashes, file times of the two prediction files, the hash headers of two logs).
* R12 (Gysin sentence of §0 post hoc; "given the orbit rule" in Obs. 37.5) — **applied** (§0 "Signs in closed form";
  Observation 37.5, before "no excursion ⇒ `x = +1`"). Checked: §4 and §Outcomes already label the generalised orbit
  rule "post hoc, not blind" and §8 "post hoc"; §0 was the only unmarked place (as R37 §4 says).
* R13 (control (c2) = a second row negation) — **applied in this write-up only** (note at the head of §Outcomes). The
  docstring of `37_rule.py`, which R13 also names, is **not** changed: the fixer may edit only this file. The optional
  explicit `Φ ≠ 0` check at inversion arrows was **not added** (no new computation in this revision); the note points to
  the referee's runs, which make that check at every arrow used. Checked: `37_rule.py` lines 181–198 (both controls negate
  a row `Xc[i]`; (c2) chooses `i` by the parity of the Euler factors of the first move, fast path only), and the line
  "Phi != 0 at all arrows used" in the referee's logs (e.g. 56 028 / 56 028 in `rule_A5_w3_all.log`, 15 090 / 15 090 in
  `rule_D5_w5_b2.log`).
* R14 (§5 (C)-block pattern; 2552 / 2724 → 2800 of 2816) — **applied** (§0 "Shapes"; §3 structure bullet; §5: the
  (C)-block bullet — exception sentence struck and corrected, 2552 / 2724 → 2800 of 2816 —, a new D_5 ω_5 bullet, and
  the summary/reduction with a new item (d); §Outcomes D_5 ω_5 post-hoc bullet; §8 "Computed" and "Conjectural"). Every
  count checked by the fixer against 37's `37_logs/shapes_{D4_w1,A4_w2,D5_w1,A5_w2,A5_w3,D5_w5}.log` (e.g. sl_6 ω_3
  without `D_0`: 224 + 112 + 80 = 416; D_5 ω_5: 32 + 664 + 218 + 298 + 6 = 1218; with `D_0` 15 086 − 1218 = 13 868;
  D_5 ω_1: 2552 + 88 + 160 = 2800, plus 16 = 2816) and against the referee's `R37_logs/patterns.log` (identical).
  *Found by the fixer, not in R37:* (i) §0's "(C) and (F) blocks are exactly the pairs with exchange cosets" is false in
  one direction — the (P) blocks whose coset has an inversion also consist of an exchange coset; corrected in §0. (ii)
  §5's "(F) is two exchange cosets met by two paths" does not describe D_5 ω_5's 4 (F) blocks with `k = 3` (`D_0` plus
  two exchanges, 37's own Outcomes); noted in §5. (iii) 37's D_5 ω_5 shape log also shows 32 (P) blocks with `k = 2`, no
  `D_0` and no inversion move; noted in §5 (no conclusion drawn). The reduction is "extended" only by naming the missing
  item (d); nothing new is proved.
* Blocks "Confirmed independently by the referee", "Computed by the referee, not by me", "Withdrawn or corrected after
  R37" — **added** (§8, before "Rules"); §8 "Not checked / not done", "Conjectural", "Rules" and §9 "Files" brought into
  line; RESUME NOTES entry added. Every number in the two referee blocks was checked against the last lines of the log
  named there (`R37_logs/rule_*`, `validate_*`, `cmpX`, `patterns`, `klrw_*`, `compl_A5_w3_400`, `cost`,
  `shape_d6_s20000`); no log contains a failure line (grep for "fail", "NOT detected" in the klrw and rule logs: none).

**Revision finished 2026-12-03: all fourteen items applied, R13 only in this write-up (the script docstring it also
names is outside the fixer's remit; the optional `Φ ≠ 0` check was not added — no new computation).** No item was
declined. Nothing in R37 was found wrong in substance; every number quoted from it matched its log or data. Points found
by the fixer (recorded where they apply): (a) R37 §0 ("(H-d) proved only when `b ≤ 1`") and §2.1′ ("all 15 090 … with
`b ≥ 2` (every pair that needs the certificate)"; "the remaining ≈ 96 500 … `b ≤ 1` … where the rule is
certificate-free") are looser than R37's own Errors 1: the 11 880 D_5 ω_5 pairs with `b = 1` whose coset has an
inversion also need a (`1 × 1`) certificate, and only 237 of them are in the referee's sample — so the referee did **not**
check every certificate-dependent pair of D_5 ω_5; the write-up states the certificate-free case as `Δ_2 = {D_0}`.
(b) §0's "(C) and (F) blocks are exactly the pairs with exchange cosets" is false in one direction ((P) blocks with an
inversion coset); not flagged by R37. (c) §5's (F) description misses D_5 ω_5's `k = 3` (F) blocks (`D_0` plus two
exchanges). (d) R37 lists 14 repair items as R1–R12, R14, R13 (R14 before R13); all fourteen are covered here.

## RESUME NOTES

### CURRENT STATE (update after every step)
- 2026-12-03 12:45: file created; background read (README_FOR_PROVERS, CONVENTIONS, STATUS rows 26, 31-36, 31 §§0-1, 3.1-3.3, R31 §§1-4, 32 §§0-5, 7, 34 §§0-8, 35 §§1-2, 5-6).
- 12:47-12:55: library `checks/37_lib.py` (imports R32_lib read-only); exploration `SCRATCH/37_parts/t_explore.py CASE`
  (console only): on sl_4 w2 (380 pairs), D_4 w1 (3090), sl_5 w2 (3816), at EVERY pair T != V: #delta=2 cosets
  s_T -> s_V = [q^2]C'_TV; rank of the delta=2 components of the 2-path operators = [q^2]C'_TV; their kernel = the stored
  R(T,V) (R31, signs included); same for the full operators. Components also on delta = 4, 6 cosets at some pairs.
- 12:55-13:07: Prop. 37.2 (push-pull basis of B_2(T,V), coordinates = numbers) proved and written (§2); scripts
  `37_rule.py` (the rule + comparison), `37_fastcheck.py` (code validation), `37_struct.py` (Mackey/orbit/excursion
  structure), `37_scope.py` (counts); finding cases all held (§3, logs `37_logs/{rule,fastcheck,struct}_{A3_w2,D4_w1,A4_w2}.log`;
  first-round logs with mixed code versions in `37_logs/superseded/`). Predictions P37.1, P37.2 written 13:06
  (`37_data/pred_P37_1.txt`, SHA-256 71a41149…6a01). After the hash, `37_struct.py` was changed in its REPORTING only
  (separate counters for P37.2 (a), (b), (c)); its finding-case logs were rerun with it at 13:07.
- 13:07:50 `sh proofs/checks/37_batch_test.sh` started (D5_w1, A5_w2, A5_w3, D5_w5: `37_rule.py` then
  `37_struct.py`). D5_w1, A5_w2, A5_w3 finished (all logs end with "# watchdog: exit 0"); **the D5_w5 rule run was cut
  by the coordinator's session restart at about 13:15** (log kept as `37_logs/rule_D5_w5_cut_by_restart.log`, it had
  reached pair 2000 of 136 590; no outcome line).
- 13:17 **write-up renamed** from `37_local_relations.md` to `37_offdiag_relations.md` (coordinator's instruction:
  names containing `_local` are git-ignored). No other file of mine has `_local` in its name (checked with `find`); no
  script refers to the old name. The prediction file `37_data/pred_P37_1.txt` mentions the old name in its text
  ("Notation of 37_local_relations.md"); it is hashed and is left unchanged — read that name as this file. The logs of
  the test runs print that text.
- **RUNNING (mine, alone), started 13:17:40:** `sh proofs/checks/37_batch_test_D5w5.sh` (from `experiments/cup_brane`):
  `37_rule.py D5_w5 --pred …` then `37_struct.py D5_w5 --pred …`, under the watchdog with `caffeinate -i`, logs
  `37_logs/{rule,struct}_D5_w5.log`. If it dies: rename the cut log, rerun the same script.
- Also done before the restart: `37_compl.py` written and a 20-pair debug sample run (§Outcomes, P37.3); `37_cost.py`
  (log `37_logs/cost.log`), `37_shapes.py` on the five all-whole cases (logs `37_logs/shapes_*.log`).
- 13:18-13:21: post-hoc generalised orbit rule `37_orbit2.py` (logs `37_logs/orbit2_*.log`), square analysis
  `37_witness.py A5_w3` (log `37_logs/witness_A5_w3.log`), `37_shapes.py A5_w3`; §0 written.
- 13:22 Lemma 37.6 (the canonical coset `D_0`; proved) written into §5.
- 13:35-13:38: D5_w5 rule (all 113 296 whole pairs held) and struct (P37.2(b) failed, (a), (c) held) finished; outcomes
  recorded; `37_orbit2.py`, `37_shapes.py`, `37_witness.py` on D5_w5 (logs `37_logs/{orbit2,shapes,witness}_D5_w5.log`).
  Status (§8) and Files (§9) appended (with a shell heredoc, not the Edit tool — the only such change).
- 13:36-13:46 `sh proofs/checks/37_batch_compl.sh` (P37.3) ran and finished (log `37_logs/compl_A5_w3.log`, exit 0):
  held at all 22 636 complement pairs of sl_6 w3. Outcomes recorded; §§0, 6, 8 updated.
- **State at hand-back (13:47): nothing of mine is running.** All logs end with "# watchdog: exit 0" except the kept cut
  log `rule_D5_w5_cut_by_restart.log`. D_5 w5 complement pairs: not attempted (no arrow table; Rule SHORT at D_5 w5 is
  being tested by others). Natural next steps: proofs of the orbit rule / non-vanishing (§5 (a)), the exchange cosets
  (§5 (b), (c)); D_5 w5 complement pairs once its arrow table exists; D_6 w1 (all whole) as a first new case.
- **[after R37] Revision (2026-12-03, from ≈ 15:07):** repairs R1–R14 of `R37_referee.md` applied by a fixer; see
  REVISION NOTES at the top. Main changes: the rule is now stated as the **conditional Theorem 37.3′** (after Cor. 37.3)
  with hypotheses (H-a) `min δ ≥ 1`, (H-b) `[q^1]C′ = 1` at the arrows used, (H-c) `Φ ≠ 0` at the arrows used, (H-d)
  `det N ≠ 0`, and the status of each; the certificate-free case is only `Δ_2 = {D_0}` (`b ≤ 1`), so 54 166 of the
  223 294 whole pairs rest on a computed certificate; the claimed `T ≠ V` analogue of P32.2 is withdrawn; "0 or ±1" is
  at parameters 1 (signed Laurent monomials with parameters kept, computed by the referee); 149 508 of the 223 294 pairs
  test signs; complement pairs are "pair by pair, given 35's elements and `C′`", 4654 of them not computed; the
  (C)-block summary of §5 does not cover 1634 (C) blocks of the triple-colour cases without `D_0`, and the reduction of
  Conj. 31.3 needs an item (d); the sign of a square is "given by 2-path quantities", the coboundary question open;
  blind status split into git-verifiable (D_5 ω_5, P37.3) and internal records (D_5 ω_1, sl_6 ω_2, sl_6 ω_3); numeric
  slips 356 → 304, 2552 / 2724 → 2800 of 2816, 1–40 → ≈ 11–110 CPU-hours; the factor 3–30 for D_6 ω_6 is a guess. The
  referee's own results are in the §8 blocks "Confirmed independently by the referee" and "Computed by the referee, not
  by me". Only this file was edited; nothing of the fixer's is running. Natural next steps now: a proof of `det N ≠ 0` at
  `b ≥ 2` (or of the triangularity of `N`); item (d) of §5; timing ~200 D_6 ω_6 pairs to replace the guessed factor; the
  D_6 ω_6 shape count `--all` (the referee's 20 000-pair side result, §8).
- Resume: read this file, then continue with the first unchecked step below.

### Steps
- [x] 1. Read background, decide the setup.
- [x] 2. Set up B_2(T, V) for T != V (double-coset spanning set, dimension) — §2.
- [x] 3. Components of 2-paths; local kernel; small cases (sl_4 w2, D_4 w1, sl_5 w2) — §3.
- [x] 4. Predictions; tests on D_5 w1, sl_6 w2, whole pairs of sl_6 w3 and D_5 w5 — all done (§Outcomes).
- [x] 5. Shape rule, sign formula — §§4–5.
- [x] 6. Complement types (P37.3 on sl_6 w3, held) / inversion arrows — §6.
- [x] 7. Cost estimate D_6 w6 — §7.
- [x] 8. §0 answer, Status (§8), files (§9).

## 0. Answer (kept current)

**Yes, for the whole pairs — and the rule is proved, not only computed, modulo standing hypotheses.** For whole types
`T ≠ V` the space `B_2(T,V)` has the basis `{Ψ_D}` of the push–pull elements of the double cosets `D: s_T → s_V` with
`δ(D) = 2` — ~~proved (given positivity) whenever these cosets have no same-colour inversion, and certified by an exact
non-zero determinant `det N(p)` otherwise~~ **[after R37, R1: corrected]** proved (given `min δ ≥ 1`, which follows from
positivity and is a finite check at the pair) when the only `δ = 2` coset is the canonical coset `D_0` — by Lemma 37.6
"no same-colour inversion" means exactly this, so this certificate-free case is `b ≤ 1` — and otherwise **certified pair
by pair** by an exact non-zero determinant `det N(p)` (the hypothesis (detN), which belongs to the hypotheses of the
rule). The rule is therefore the conditional Theorem 37.3′ (§2): hypotheses (H-a) all `δ ≥ 1` (positivity, modulo
literature; or a finite check), (H-b) `[q^1]C′ = 1` at the arrows used (computed; a finite check on cosets), (H-c)
`Φ ≠ 0` at the arrows used (proved without inversions, computed otherwise), (H-d) `det N ≠ 0` (proved only when
`Δ_2 ⊆ {D_0}`, `b ≤ 1`; otherwise a per-pair certificate). Pairs that rest on the certificate: every pair with `b ≥ 2`
(88 / 552 / 694 / 2816 / 4016 / 7692 / 15 090 in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5 —
all (C) and (F) blocks) and the (P) blocks whose coset has an inversion (40 / 262 / 304 / 1506 / 1808 / 7418 / 11 880);
in all 54 166 of 223 294 whole pairs (table after Theorem 37.3′). "Proved, not only computed" above holds for the
statement "certificate ⇒ rule", not for the rule at a pair without its certificate. Each 2-path `Φ_{TU}Φ_{UV}` then has **numerical coordinates** `x_D(U)` in this
basis, computed from the three states `s_T, s_U, s_V` alone (one exact evaluation of an explicit Mackey sum of products
of linear forms per (2-path, coset) when nothing has inversions; a composition of operators in the polynomial
representation otherwise), and **`R(T,V)` is the left kernel of the `k × b` matrix `X = (x_D(U))`** in the Φ normalisation
(Prop. 37.2, Cor. 37.3). No global elimination, no KLRW product, and at whole pairs not even `C′` (`b` is the number of
`δ = 2` cosets). [after R37, R8: qualified — "no KLRW product" is literally true (klrw is never called), but the
operators are compositions of words in the faithful polynomial representation, i.e. products computed in another
model. "No `C′` at whole pairs" is true for `b` (Lemma 37.0, with `min δ ≥ 1` checkable on cosets) and for the arrows
between whole types (one `δ = 1` coset), but **not for deciding which pairs are whole pairs**: that needs the type list
and the arrows to complement types, i.e. `[q^1]C′` at complement ends (from the Gram series); in the five all-whole
cases nothing beyond the states is needed. `37_rule.py` reads 34's `cartan` file, but only to check `b = [q^2]C′` and
the arrow list (R37 §5).] With the computed fact that the canonical arrows are the `Φ_{TU}` (scalar 1) [after R37, R1:
this comparison is the only place where (λ) enters; strictly it needs only `λ_{TU}λ_{UV}` independent of `U` at each
pair], **this reproduces the
stored `R(T,V)`, signs included, at every pair of the five all-whole cases and at every whole pair of sl_6 ω_3 and
D_5 ω_5 — 223 294 pairs, blind (P37.1) on 216 008 of them** (D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5; 300 pairs of D_5 ω_1
excepted). [after R37, R6: of the 223 294 pairs, **149 508** have a stored `R(T,V)` that is neither 0 nor everything,
and only these test ratios and signs (144 154 of them in the four blind cases); at the other **73 786** (shape Z, `k = 1`,
or shape F) the stored `R` is 0 or everything, "signs included" is empty, and the comparison tests only `b` resp.
`rank X = k`. Blind status of the four test cases: see the note after the predictions (R11).] Every coordinate is `0` or `±1` [after R37, R4: **at parameters 1, in this normalisation** of the `Ψ_D`
(bubble-sort words, divided-power idempotents, no `r^{−f}` rescaling); rescaling a `Ψ_D` rescales its column, and the
invariant content is the relation space. **Computed by the referee** with all parameters `r, t, u` kept (R37 §2.3;
`R37_logs/rule_{A3_w2,D4_w1}_params.log`, `rule_{A4_w2_params,D5_w1_params_s1000}_dedup_summary.log`): every
coordinate is `0` or a **signed Laurent monomial** (`1`, `±r_2u_2`, `±r_2t_{21}`, `−r_1r_2t_{12}t_{21}`, …) at every
pair of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and 1000 of D_5 ω_1, and the bare constant `−1` never occurs — every `−1` at
parameters 1 comes from a non-trivial monomial]. D_5 ω_5's 113 296 whole pairs took 18 minutes and 0.8 GB (34's joint
propagation: 4.2 hours, 5.6 GB, all pairs at once) [after R37, R8: the two computations are **not comparable**: 34
determines all quadratic relations — diagonal and complement pairs included — from `C′` without any element, up to arrow
signs; this rule computes the off-diagonal relations at whole pairs only, from elements (operators), and is closer in
kind to the product computation it replaces (R37 §5)].
**Signs in closed form** (Observation 37.5, computed; blind on four cases in the form of §4(c), the orbit rule needed a
correction for runs of length 3): for inversion-free 2-paths at pairs with
inversion-free `δ = 2` cosets the coordinate is a Gysin push-forward of the identity Mackey term — `+1` when no strand
makes an excursion, `±1` by a divided difference otherwise (left/right member of the travelling strand; a permanent
for several disjoint excursions). [after R37, R12: the "Gysin push-forward" form is the **generalised orbit rule of §4,
found after the sl_6 ω_3 outcome — post hoc, not blind** (P37.2(b), the blind form with disjoint excursion pairs, failed
on sl_6 ω_3 and D_5 ω_5); it is computed, not proved. "`+1` without excursion" and "`±1` by the travelling member" are
proved only *given the orbit rule* at the 2-path (Observation 37.5); the values are at parameters 1 (R4).] ~~The sign of a square is therefore a product of 2-path quantities, not of arrow
quantities~~ [after R37, R5: withdrawn as stated — expressing `σ` through 2-path quantities does not show that it is
*not* a product of arrow quantities; that is the coboundary question, which stays open. Corrected:] the sign of a square
**is given by 2-path quantities; whether it is a coboundary of arrow signs is not decided here**; I did not find an
invariant explaining the failure of SQ−/CIR+ in the triple-colour cases.
**Shapes:** one double coset is canonical — that of the colour-increasing bijection `d_0`, the only one without
same-colour inversion (Lemma 37.6, proved); hence at most one inversion-free `δ = 2` coset, every inversion-free 2-path
lands there, and the other `δ = 2` cosets are "exchanges". (C) and (F) blocks are exactly the pairs with exchange
cosets; the counting `b ∈ {0,1,k−1,k}` itself is not proved. [after R37, R14 and fixer's corrections from 37's own
shape logs: (i) "lands there" means that the identity Mackey term of every inversion-free 2-path lies in `D_0`
(Lemma 37.6(c)); `D_0` **need not be a `δ = 2` coset** — then the path's coordinates sit on exchange cosets. (ii) "exactly"
is wrong in one direction: (C) and (F) blocks (`b ≥ 2`) always contain an exchange coset, but so do the (P) blocks whose
single `δ = 2` coset has an inversion (40 / 262 / 304 / 1506 / 1808 / 7418 / 11 880). (iii) **Not every (C) block contains
`D_0`**: 16 in D_5 ω_1, 16 in sl_6 ω_2, **416 in sl_6 ω_3 and 1218 in D_5 ω_5** do not (none in sl_4 ω_2, D_4 ω_1,
sl_5 ω_2); 32 of the D_5 ω_5 ones have no inversion move at all. So the description "(C) = `D_0` met by two paths plus
`b − 1` exchange cosets" (§5) does not cover 1634 (C) blocks of the two triple-colour cases (1666 in all); §5.]
**Complement types:** the same kernel computation with 35's elements `G_TΦ_DG_U` (formula idempotents, Rule SHORT)
and the rank certificate `rank = [q²]C′_{TV}` works: **all 22 636 pairs of sl_6 ω_3 with a complement type are
reproduced, blind (P37.3)** — so all 78 664 off-diagonal pairs of sl_6 ω_3 are ~~obtained locally~~ [after R37, R9:
corrected] **obtained pair by pair, given 35's elements and `C′`**. The inputs at complement pairs are not "from the
states": 35's formula idempotents (35 Thm 35.2, proved modulo positivity; read from 35's cache), whose construction
uses the decomposition of a source state, i.e. the Gram series and the neighbouring summands; Rule SHORT with **scalar 1**
from 35's table (a computed rule with a non-vanishing test, not re-run here; the scalar 1 — the complement analogue of
(λ) — is used to **build** the elements, not only to compare); and `b = [q^2]C′_{TV}` from 34's Gram series for the rank
certificate. At the 4654 complement pairs with `b = 0` nothing is computed (the kernel is set to "everything" from
`[q^2]C′ = 0`; correct by §6's certificate argument, but no element is tested there). Since the stored `R(T,V)` came
from klrw products of the stored canonical arrows and 35 found its elements equal to the stored ones, P37.3(b) is largely
a re-confirmation of 35's equalities in product form; the new content is (a) and (c) (R37 §3). "Local" here means "per
pair", with these qualifications. D_5 ω_5's complement
pairs were not run (no arrow table for its complement arrows). **No failing pair was found anywhere.** [after R37: nor in
the referee's independent runs — every whole pair of six cases, all D_5 ω_5 pairs with `b ≥ 2` plus a random 2004, with
parameters kept in four cases, and 2228 2-paths at the element level (§8, "Confirmed independently by the referee").]
**Not proved:** the shape rule (reduced in §5 to statements
about double cosets and the non-vanishing of the push-forwards), the orbit rule, `λ = 1`, `Φ ≠ 0` at inversion arrows
[after R37, R1: and `det N ≠ 0` — hypothesis (H-d) — at every pair other than those with `Δ_2 ⊆ {D_0}`; there it is a
per-pair computed certificate; R14: and §5's item (d), the (C) blocks without `D_0`].

## 1. Setting and notation

Conventions of README / 01 / 26 / 32 / 35: product `ab` = first `a`, then `b`; `B = End_A(⊕_T P′_T)^op`; arrows
`α_{TU}` for `[q^1]C′_{TU} = 1`; `R(T,V)` = the relations among the 2-paths `α_{TU}α_{UV}` (`U` running over the
middles, `k` of them); `b := [q^2]C′_{TV} = dim B_2(T,V)` (26 §4: the 2-paths span `B_2`). Whole type `T`: stored whole
state `s_T`, divided-power idempotent `g_T` (26 §4; written from the state — `37_lib.gdiv`, the formula of
`35_lib.Ops.gdiv`; equal to the stored `g_json` as operators at every type of the three finding cases, computed,
`37_logs/fastcheck_*.log`). Double cosets `D: s → v` (`S_v\{colour-preserving bijections}/S_s`), run-minimal
representative `d_D`, pieces `K_D`, `δ(D) = deg ψ_d − N_s − N_v + 2N_d` (26 Lemma 26.2), `ncc(d)` = number of same-colour
pairs inverted by `d` ("inversions"). **Push–pull element** of `D` (32 §2, 35 §1): `Ψ_D := g_s ψ_{d_D} ψ_{w^v} g_v`
(bubble-sort words, `w^v` the block reversal inside the runs of `v`); for an arrow `T → U` of whole types the unique
`δ = 1` coset gives `Φ_{TU} = Ψ_{D_{TU}}` (32 Lemma 32.1, under `[q^1]C′_{TU} = 1`). Polynomial representation (01 Def.
A.2, right action, faithful); `M_s` = polynomials symmetric in every run of `s`; the operator of `x ∈ g_sAg_v` on `M_s` is
uniquely `f ↦ Σ_{σ} c_σ(y)·f^σ`, `σ` running over the right cosets `σS_s` of bijections `s → v` (Dedekind's lemma, 32 §3).
**Component of `x` at `D`:** `c_D(x) := c_{d_D}(y)`, the coefficient at the run-minimal representative (a rational
function in the variables of `v`).

All computations: exact over `ℚ`, parameters 1 unless said otherwise. Implementation `checks/37_lib.py` (imports
`R32_lib` read-only — the referee of 32's independent polynomial representation, validated against klrw in R32 §2.0 —
and copies two small functions of `35_lib`); a pure-Python evaluator of the closed formulas (`FastMove`,
`fast_path_components`) validated against the `R32_lib` operators (`checks/37_fastcheck.py`, logs
`37_logs/fastcheck_*.log`).

**Hypotheses used, named once.** (Pos) positivity `C′ ∈ δ + qℕ[[q]]` (26 (F1) for the computed families; 30 Thm
30.1(d′) in general, modulo 30's literature). (F5) `[q^1]C′_{TU} = 1` at every arrow used (computed in the seven cases;
32 Lemma 32.1). (Φ≠0) `Φ_{TU} ≠ 0` at arrows with a same-colour inversion (proved without inversions, 32 Prop. 32.4(a);
computed otherwise, 32 §5). (λ) the canonical arrows equal `Φ_{TU}` with scalar 1 between whole types (computed: 32
Finding 32.3 / P32.4, all arrows of five cases and of sl_6 ω_3; a sample of D_5 ω_5; not proved — front 38's topic).
Without (λ) everything below holds in the **Φ normalisation**; (λ) is used only to compare with the stored relations,
which are in the canonical normalisation.
**[after R37, R1]** A fourth hypothesis was missing from this list: **(detN)** `det N ≠ 0` at the pair `(T,V)` (`N` the
matrix of the `δ = 2` components of the push–pulls, Prop. 37.2). It is automatic (proved, Prop. 37.2(b)) only when every
`δ = 2` coset is inversion-free, which by Lemma 37.6 means `Δ_2 ⊆ {D_0}` and hence `b ≤ 1`; at every other pair with
`b > 0` it is an exact one-point **computed certificate**. Also: (Pos) enters only through "`min δ ≥ 1` at the pair", a
finite check on the double cosets of the pair (R37 §1.1, remark), and at whole arrows (F5) is equivalent to "exactly one
`δ = 1` coset and `min δ ≥ 1`", again a finite check on cosets. The conditional theorem with the status of each hypothesis
is stated as Theorem 37.3′ after Cor. 37.3. (λ) is used **only** in the comparison with the stored relations; strictly,
that comparison needs only that `λ_{TU}λ_{UV}` is independent of `U` at each pair (R37 §1.4). (At complement pairs, §6,
the complement analogue of (λ) — Rule SHORT with scalar 1 — is used to *build* the elements, not only to compare;
R37 §1.4, §3.)

## 2. The off-diagonal block `B_2(T,V)` and its push–pull basis

**Lemma 37.0 [proved, given (Pos)].** For whole types `T ≠ V`: every double coset `D: s_T → s_V` has `δ(D) ≥ 1`, all
`δ(D)` have one parity, and `dim B_2(T,V) = [q^2]C′_{TV} = #{D : δ(D) = 2}`.
*Proof.* `B_2(T,V) = Hom(P′_T, P′_V)` in balanced degree 2, and for whole states `P′_T = P′_{s_T}`, so
`dim_q Hom(P′_T,P′_V) = G_{s_Ts_V} = C′_{TV}`. 26 Lemma 26.2: `G_{st} = Σ_D q^{δ(D)}H_D`, `H_D ∈ 1 + q²ℕ[[q²]]` (no
cancellation); 26 Lemma 26.4: one parity. (Pos) and `T ≠ V`: `[q^{≤0}]C′_{TV} = 0`, so `δ(D) ≥ 1` for every `D`; then
`[q^2]G = #{δ = 2} + Σ_{δ(D) = 0}[q^2]H_D = #{δ = 2}`. ∎ (The same argument as 32 Lemma 32.1 one degree higher.)
[computed check of the code: `b = #{δ = 2}` and `min δ ≥ 1` at every pair `T ≠ V` joined by 2-paths of the three finding
cases, `37_logs/rule_*.log`.]
[after R37: proof confirmed independently by the referee (R37 §1.1), who adds: (Pos) enters only through "`min δ ≥ 1`";
if that finite check on the cosets is verified at a pair, the lemma holds there with the basis theorem as the only input
(the step `[q^2]G = #{δ = 2}` then uses only `H_D ∈ 1 + q²ℕ[[q²]]`; the parity clause is not needed for the count).
`37_rule.py` performs this check at every pair it ran, so at every computed pair Lemma 37.0 is unconditional. This is
the form used as (H-a) in Theorem 37.3′.]

**Lemma 37.1 [proved; 35 Lemma 35.1].** For any states `s, v` and any double coset `D: s → v`: (a) `Ψ_D` has balanced
degree `δ(D)`; (b) if `ncc(d_D) = 0`, `Ψ_D ≠ 0` and its operator on `M_s` is
`f ↦ r^{f_v(D)} Σ_{w ∈ S_v/S_{K_D}} w(A_{d_D}/e_{K_D}) · w(f∘τ_{d_D})`, supported on the substitutions of `D` only; its
component at `D` is **`c_D(Ψ_D) = r^{f_v(D)} A_{d_D}/e_{K_D}`** (the term `w = 1`; `A_d` the product of the bigon
polynomials of the crossings of `d` that go down in the colour order, in the variables of `v`; `e_K = Π(y_p − y_q)` over
`p < q` in one run of `v` from different pieces), a non-zero rational function. (c) Operators of push–pulls of distinct
inversion-free double cosets are linearly independent. **[after R37, R3: (c) is correct but vacuous** for a fixed pair
of states: by Lemma 37.6 a pair `(s, v)` has exactly one double coset with an inversion-free run-minimal representative,
namely `D_0(s,v)`, so there are never two distinct inversion-free cosets `s → v`. Clause (c) is kept for the record and
is used nowhere below; Prop. 37.2(b) uses only (b). R37 §1.2 notes that the same applies to 35 Lemma 35.1(d), the basis
clause of 35 Prop. 35.4(b) and hypothesis (H3) of 35 Thm 35.2(b).]
*Proof.* 35 Lemma 35.1 (a), (b), (d) (which rest on 32 Lemmas 32.B, 32.C and Prop. 32.4(a); refereed in R32 §1). The
component at `D`: the substitutions `w∘τ_{d_D}` with `w ∉ S_{K_D}` are different right cosets of `S_s`, so only `w = 1`
contributes at `d_D`. ∎

**Proposition 37.2 (push–pull basis and coordinates) [proved, given (Pos)].** Let `T ≠ V` be whole, `Δ_2` the set of
`δ = 2` double cosets `s_T → s_V`, and `N := (c_{D′}(Ψ_D))_{D, D′ ∈ Δ_2}` (a square matrix of rational functions).
(a) If `det N ≠ 0`, then `{Ψ_D : D ∈ Δ_2}` is a basis of `B_2(T,V)`, and for every `x ∈ B_2(T,V)`
    `x = Σ_D x_D Ψ_D` with `(x_D)_D = (c_D(x))_D · N^{-1}` — **constants**, which may be computed at any single point `p`
    with `det N(p) ≠ 0`.
(b) If every `D ∈ Δ_2` has `ncc(d_D) = 0` (hypothesis **(I2)**), then `N` is diagonal with non-zero entries, so (a)
    applies, and `x_D = c_D(x)/c_D(Ψ_D) = c_D(x)·e_{K_D}/(r^{f_v(D)}A_{d_D})`.
    **[after R37, R2]** By Lemma 37.6 (§5) at most one double coset `s_T → s_V` — the canonical coset `D_0` — has an
    inversion-free representative, so (I2) means `Δ_2 ⊆ {D_0}` and forces `b ≤ 1`. Restated: **(b) if `Δ_2 = {D_0}`
    (so `b = 1`), then `{Ψ_{D_0}}` is a basis of `B_2(T,V)` and `x_{D_0} = c_{D_0}(x)/c_{D_0}(Ψ_{D_0})`**; the "diagonal
    matrix" is `1 × 1` (and `b = 0` is the empty case). Every pair with `b ≥ 2`, and every pair with `b = 1` whose single
    `δ = 2` coset has an inversion, is outside (b) and needs the certificate `det N(p) ≠ 0` of (a). The proposition as
    first written presented (b) as a substantial proved case alongside "certified otherwise"; that reading is withdrawn
    (R37 §1.3).
*Proof.* (a) Each `Ψ_D` lies in `B_2(T,V)` (Lemma 37.1(a)). If `Σλ_DΨ_D = 0` with `λ_D ∈ κ`, the components at the
`d_{D′}` give `λN = 0`, so `λ = 0`: the `Ψ_D` are independent, and there are `b = dim B_2(T,V)` of them (Lemma 37.0).
Write `x = Σx_DΨ_D` (`x_D ∈ κ`); the operator is linear in the element, so `c(x) = xN` as vectors of rational functions,
hence `x = c(x)(p)N(p)^{-1}` at every point `p` with `det N(p) ≠ 0`. (b) Lemma 37.1(b): the operator of `Ψ_D` has no
component at `d_{D′}` for `D′ ≠ D`, and `c_D(Ψ_D) ≠ 0`. ∎
*Remarks.* (1) Faithfulness of the polynomial representation is not needed (only that operators are linear in the
element). (2) ~~Under (I2) this proves for `T ≠ V` what 32 could only certify type by type for `T = V` (P32.2): the
`δ = 2` components are injective on `B_2(T,V)`.~~ **[after R37, R2: withdrawn.]** The remark claimed a proved `T ≠ V`
analogue of 32's "identity components suffice" (P32.2). It is not one (R37 §1.3, Errors 2): (i) under (I2) `b ≤ 1`
(Lemma 37.6) and injectivity of the `δ = 2` components reduces to `Ψ_{D_0} ≠ 0`, which is already 32 Prop. 32.4(a);
(ii) wherever injectivity is a real statement (`b ≥ 2`) it is certified pair by pair by `det N(p) ≠ 0` — the same status
R32 gave P32.2 ("certified type by type, not proved"); (iii) for `T = V` the argument does not transfer: `D_0(s,s)` is
the identity coset (`δ = 0`), so by Lemma 37.6 every `δ = 2` self-coset has a same-colour inversion, and P32.2 concerns
the identity component, on which the run elements `e_1(R)g_T` and the `Ψ_D` all have components. So nothing here proves
P32.2, and for `T ≠ V` with `b ≥ 2` the result is a per-pair certificate, as in 32 after R32. Without (I2), `det N ≠ 0`
is a finite exact check with no product (the certificate). [after R37: R37 §1.3 confirms that "`det N(p) ≠ 0` at one
point" is a certificate in the exact sense: `N(p)` is evaluated exactly over `ℚ` at a point where all denominators are
non-zero; the second evaluation point is a consistency check, not part of the proof.]

**Corollary 37.3 (the local rule) [proved, given (Pos), (F5), (Φ≠0)]** [after R37, R1: **and (detN)** — the statement
always assumed `det N ≠ 0`, but the tag and §§0, 8 omitted it]. For whole `T ≠ V` with `det N ≠ 0` and middles
`U_1, …, U_k`, let `x(U) ∈ κ^{Δ_2}` be the coordinates of the 2-path `Φ_{TU}Φ_{UV}` (Prop. 37.2). Then
**`R(T,V) = {μ ∈ κ^k : Σ_U μ_U λ_{TU}λ_{UV} x(U) = 0}`**, and with (λ): `R(T,V) = left kernel of the k × b matrix
X = (x_D(U))`. *Proof.* `α_{TU} = λ_{TU}Φ_{TU}` with `λ_{TU} ≠ 0` (one-dimensionality of `Hom^1` under (F5), `Φ ≠ 0`);
2-paths lie in `B_2(T,V)`; a relation among elements is a relation among their coordinates in a basis. ∎
So `R(T,V)` is the kernel of a matrix of **numbers**, each computed from the three states `s_T, s_U, s_V` (and the states
`s_T, s_V` for `N`), with no global elimination and no KLRW product. [after R37, R8: "no KLRW product" is literally true
(klrw is never called), but the operators are compositions of words in the faithful polynomial representation, i.e.
products computed in another model; "no global elimination" stands (R37 §5).]

**Theorem 37.3′ (the rule, conditional form) [proved, given (H-a)–(H-d); after R37, R1 — formulation of R37 §0, proof =
that of Prop. 37.2(a) and Cor. 37.3, confirmed by the referee; no new mathematics].** Let `T ≠ V` be whole types and suppose
* **(H-a)** every double coset `D: s_T → s_V` has `δ(D) ≥ 1`;
* **(H-b)** every arrow `T → U`, `U → V` used (`U` a middle) has `[q^1]C′ = 1`;
* **(H-c)** `Φ_{TU} ≠ 0` and `Φ_{UV} ≠ 0` at every arrow used;
* **(H-d)** `det N ≠ 0`.
Then the space of relations among the 2-paths `Φ_{TU}Φ_{UV}` (the Φ normalisation) is **exactly** (neither a sub- nor a
superspace) the left kernel of `X = (x_D(U))_{U,D}`; the relation space `R(T,V)` of the canonical 2-paths
`α_{TU}α_{UV}` (`α_{TU} = λ_{TU}Φ_{TU}`) is exactly the left kernel of `(λ_{TU}λ_{UV}x_D(U))_{U,D}`; with (λ) the two
coincide.
*Status of the hypotheses.* (H-a) follows from positivity (30 Thm 30.1(d′), modulo 30's literature), and is in any case a
finite check on the double cosets of the pair (`min δ ≥ 1`; performed by `37_rule.py` at every pair it ran). (H-b) is
(F5), computed in the seven cases, and at whole pairs also a finite check on cosets (exactly one `δ = 1` coset and
`min δ ≥ 1`). (H-c) is proved for inversion-free moves (32 Prop. 32.4(a)) and computed otherwise (32 §5; `37_rule.py`
does not check it explicitly at inversion arrows — a zero `Φ` would show up only as a mismatch with the stored `R` —
but the referee's runs check it at every arrow used, R37 §6). (H-d) is **proved only when `Δ_2 ⊆ {D_0}`** (Prop.
37.2(b); by Lemma 37.6 this forces `b ≤ 1`) and is otherwise an **exact per-pair certificate** (one evaluation of `det N`
at a point, exact over `ℚ`). (λ) (scalar 1 for the canonical arrows; computed, not proved) enters only in the last
clause, i.e. in the comparison with the stored relations. So at every pair with `b ≥ 2` (every (C) and (F) block) and at
every (P) block whose `δ = 2` coset has a same-colour inversion, the rule is "proved given a computed certificate" — the
status R32 gave P32.2 — not more. **Pairs that depend on the certificate** (from 37's shape logs `37_logs/shapes_*.log`;
counts checked by the fixer there and against the referee's data `R37_data/rule_*_all.jsonl.gz`):

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 (whole) | D_5 ω_5 (whole) |
|---|---|---|---|---|---|---|---|
| whole pairs | 380 | 3090 | 3816 | 19 620 | 27 064 | 56 028 | 113 296 |
| `b = 0` (nothing to certify) | 52 | 500 | 664 | 3294 | 4950 | 12 932 | 33 014 |
| `Δ_2 = {D_0}`, `b = 1` (certificate-free, Prop. 37.2(b)) | 200 | 1776 | 2154 | 12 004 | 16 290 | 27 986 | 53 312 |
| `b = 1`, the coset has an inversion (`1 × 1` certificate) | 40 | 262 | 304 | 1506 | 1808 | 7418 | 11 880 |
| `b ≥ 2` (all (C) and (F) blocks; certificate) | 88 | 552 | 694 | 2816 | 4016 | 7692 | 15 090 |

In all, 54 166 of the 223 294 whole pairs (30 948 with `b ≥ 2`) rest on a computed certificate; 113 722 are
certificate-free with `b = 1`, 55 406 have `b = 0`. At every one of them the certificate was found (P37.1(b),
§Outcomes).

**How the coordinates are computed.** If both moves of a 2-path are inversion-free (32 Prop. 32.4(a)):
`Φ_{TU}` acts by `r^{f_U}Σ_{a ∈ S_u/S_{K_1}}{a∘d_1 : (A_1/e_1)^a}` and `Φ_{UV}` by `r^{f_V}Σ_{b ∈ S_v/S_{K_2}}{b∘d_2 : (A_2/e_2)^b}`;
their composite is the **Mackey sum**
    `c_D(Φ_{TU}Φ_{UV}) = r^{f_U(d_1) + f_V(d_2)} Σ_{(a,b) : b d_2 a d_1 ∈ d_D S_{s_T}} (A_1/e_1)^{b d_2 a} · (A_2/e_2)^b`,
a finite sum of products of linear forms (`37_lib.fast_path_components`). With (I2) as well,
`x_D(U) = (Mackey sum at p)·e_{K_D}(p)/(r^{f_v(D)}A_{d_D}(p))` at one point `p` with all coordinates distinct positive
integers (then no linear factor vanishes) — **one exact evaluation per (2-path, coset)**. Otherwise the operators are
composed in the polynomial representation (`R32_lib`; words for moves with inversions) and `N` is evaluated.

## 3. The finding cases (sl_4 ω_2, D_4 ω_1, sl_5 ω_2)

[computed; exploration `SCRATCH/37_parts/t_explore.py`, `t_coord.py`, `t_mackey.py`, `t_struct.py`, `t_cblocks.py`
(console output, kept in `SCRATCH/37_parts/*.out` where saved); stored runs `checks/37_rule.py`, logs
`37_logs/rule_{A3_w2,D4_w1,A4_w2}.log`, data `37_data/rule_*.json.gz`]

**Code validation** (`37_fastcheck.py`, logs `37_logs/fastcheck_{A3_w2,D4_w1,A4_w2}.log`): the pure-Python closed
formulas give the same `c_D(Ψ_D)` and `c_D(Φ_{TU}Φ_{UV})` as the `R32_lib` operators at a common integer point (200 /
1640 / 2058 pairs, 444 / 3720 / 4638 components, 0 mismatches); the formula idempotent equals the stored `g_json` at
every type (34 / 124 / 143); the faster substitution `Rep2.sub` equals `R32_lib`'s (236 / 589 / 576 coefficients);
`Φ_{TU}` by the closed formula equals `Φ_{TU}` by words (all 180 / first 392 / 396 inversion-free arrows tested).

**The rule at every pair** (`37_rule.py`, logs `37_logs/rule_{A3_w2,D4_w1,A4_w2}.log`; 3 s / 10 s / 12 s):

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 |
|---|---|---|---|
| pairs `T ≠ V` (all whole) | 380 | 3090 | 3816 |
| `b = #{δ = 2} = [q^2]C′`, `min δ ≥ 1` | 380 | 3090 | 3816 |
| `b = 0` (shape Z) | 52 | 500 | 664 |
| `b > 0`: fast path / operators (with inversions) | 151 / 177 | 1241 / 1349 | 1531 / 1621 |
| `N` not diagonal (a `δ = 2` coset with inversion) | 88 | 552 | 694 |
| certificate `det N(p) ≠ 0`; `rank X = b`; `x(U)` equal at two points | all | all | all |
| coordinate values `x_D(U)` | `1`: 696, `−1`: 140, `0`: 176 | 5506 / 1188 / 1360 | 6774 / 1436 / 1828 |
| **`R_rule(T,V)` = stored `R(T,V)` (signs included)** | **380 / 380** | **3090 / 3090** | **3816 / 3816** |
| control (c1): one 2-path negated → detected | 260 / 260 | 2360 / 2360 | 2734 / 2734 |

[after R37, R4: the coordinate values in this table, and every `±1` in this section, are **at parameters 1**, in the
normalisation of the `Ψ_D` of §1. With the parameters kept, the same coordinates are `0` or signed Laurent monomials:
sl_4 ω_2 — `1` (644), `0` (176), `−r_2u_2` (72), `−r_2t_{23}` (34), `−r_2t_{21}` (34), `r_2u_2` (24), `r_2t_{21}` (14),
`r_2t_{23}` (14); D_4 ω_1 — 21 distinct values, e.g. `1` (5006), `−r_1u_1` (282), `−r_1t_{12}` (258),
`−r_1r_2t_{12}t_{21}` (120); sl_5 ω_2 — 27 distinct values; the bare constant `−1` never occurs; and the rule's relation
space equals the one computed from klrw products **with parameters kept** at all 380 / 3090 / 3816 pairs (**computed by
the referee**, R37 §2.3, §2.1′; data `R37_data/rule_{A3_w2,D4_w1,A4_w2}_params.jsonl`; the distinct-value counts 8 / 21
/ 27, the 644 / 5006 constants `1` and the absence of a bare `−1` were re-counted by the fixer on these files).]
(c1) is applied at every pair whose stored `R` is neither 0 nor everything, negating a 2-path in its support. In the
exploration (`t_coord.py --exact`) the **exact operator identity** `Φ_{TU}Φ_{UV} = Σ_D x_D(U)Ψ_D` (as operators, not
only at points) was checked at every 2-path of the three cases with `b > 0` (748 / 6078 / 7406), 0 failures.

**Structure found** [computed; `37_struct.py`, logs `37_logs/struct_*.log`; `t_cblocks.py` console]:
* At the pairs all of whose `δ = 2` cosets are inversion-free (**(I2) pairs**: 200 / 1776 / 2154) always `b = 1`, and
  every 2-path has coordinate `±1` (never 0): these blocks are all of shape (P).
* Every (C) block (`b = k − 1 ≥ 2`) has exactly `b − 1` `δ = 2` cosets with a same-colour inversion and one without
  (sl_4 ω_2: 88 of 88; D_4 ω_1: 552 of 552). [after R37, R14: true in these finding cases and in sl_5 ω_2 (694 of 694),
  **not in general**: 16 / 16 / 416 / 1218 (C) blocks of D_5 ω_1 / sl_6 ω_2 / sl_6 ω_3 / D_5 ω_5 have no inversion-free
  `δ = 2` coset (§5).] The inversion cosets are **exchanges**: e.g. sl_4 ω_2,
  `s_T = W2 W2 2 1 3 2 → s_V = W2 1 2 W2 3 2`: `Δ_2 = {d = [0,3,5,1,4,2] (the two 2's exchanged, ncc = 1),
  d = [0,3,2,1,4,5]}`; the middles `U = 0 (W2 W2 1 2 2 3)`, `1`, `9` have `x = (1, −1)`, `(1, 0)`, `(0, 1)`: the path through
  the state in which the two 2's form a run meets both cosets. Relation `p_0 − p_1 + p_9 = 0` (= stored).
* **Mackey terms** of inversion-free 2-paths at (I2) pairs: 1 term with `x = +1` (340 / 2976 / 3634), 2 terms with
  `x = ±1` (104 / 760 / 924), 4 terms with `x = ±1` (0 / 128 / 192). Every single-term coordinate is `+1`. The Mackey
  terms at `D` are always the orbit of the identity term (composite `d_2∘d_1`) under the swaps of its excursion pairs
  (definitions in P37.2); the sign is a divided difference (examples below).

## 4. Closed formulas for the coordinates; the sign of a square

[after R37, R4: every value, sign and closed formula of this section (`x = ±1`, `perm M`, `σ = perm M · perm M`,
`σ = (−1)^{ρ(U)+ρ(U′)}`, the square statistics) is a statement **at parameters 1** in the normalisation of the `Ψ_D` of §1.
With the parameters kept the coordinates are `0` or signed Laurent monomials (computed by the referee, R37 §2.3: e.g.
`−r_2u_2`, `−r_1r_2t_{12}t_{21}`; no bare `−1`), and the sign formulas of this section then hold for the **sign of the
monomial**, consistent with the reading that signs come from excursions (a strand crossing twice brings a bigon `t·y`,
the divided difference a factor `r`).]
Throughout this section: a 2-path `T → U → V` whose two moves `d_1: s → u`, `d_2: u → v` are inversion-free, at an
(I2) pair (every `δ = 2` coset `s → v` inversion-free). Then `x_D(U) = c_D(Φ_{TU}Φ_{UV})/c_D(Ψ_D)` (Prop. 37.2(b)), and
`c_D` is the Mackey sum of §2. The **identity term** is the term `a = 1, b = 1` of the Mackey sum: key `d_2∘d_1`,
coefficient `t_0 = (A_1/e_1)^{d_2}·A_2/e_2`. Compared with `c_D(Ψ_D) = A_D/e_D` (parameters 1), its **extra** factors are
the bigon factors not in `A_D` and the Euler factors not in `e_D` (as unordered pairs). An extra Euler pair is an
**excursion** if its two strands come from one run of `s_T` (the first move separates them, the second re-merges them),
and a **temporary merge** otherwise (two strands from different runs of `s_T` merged by the first move and separated by
the second).

**Lemma 37.4 (orientation of the common Euler factors) [proved].** Every Euler factor that `t_0` and `e_D` have in common
has the same orientation in both. *Proof.* An Euler factor of `t_0` is `(y_p − y_q)` with `p < q` positions of one run of
`u` (from `e_1`, transported by `d_2`) or of `v` (from `e_2`); run-minimal representatives are increasing on every run
(32 §2), so `d_2` keeps the order of two strands of one run of `u` that end in one run of `v`; `e_D` orders the same two
strands by their positions in `v`. ∎ (Hence the sign `ε` of the orientation comparison in `37_struct.py` is always `+1`.)

**Observation 37.5 [computed; P37.2, blind on D_5 ω_1, sl_6 ω_2 — §Outcomes; finding: §3].** (a) `x_D(U) ≠ 0` and
`d_2∘d_1 ∈ D` for every such 2-path and every `D ∈ Δ_2` (so at (I2) pairs `b = 1` and every 2-path is non-zero — shape
(P)) [after Lemma 37.6 (§5): at an (I2) pair with `b > 0`, `Δ_2 = {D_0}` and `d_2∘d_1 = d_0` — both proved; only
`x_D(U) ≠ 0` is computed]; (b) **orbit rule:** the Mackey terms landing at `D` are exactly the images of `t_0` under the group `W ≅ (ℤ/2)^m`
generated by the swaps of the `m` excursion pairs (which are disjoint), so
    **`x_D(U) = Σ_{w ∈ W} w(t_0) / c_D(Ψ_D)`**,
and, since `W ⊂ S_{K_D}` (an excursion pair lies in one piece of `D`) and `c_D(Ψ_D)` is `S_{K_D}`-invariant (proof of 32
Prop. 32.4(a)), `x_D(U) = Σ_{w∈W} w(E_extra/(e_exc·e_temp))` — when the temporary-merge factors `e_temp` share no strand
with an excursion pair this is **`∂_{e_1}⋯∂_{e_m}(E_extra)/e_temp`**, an iterated divided difference over the excursion
pairs of the product `E_extra` of the extra bigon factors (`∂_e f = (f − s_ef)/(y_i − y_j)`; `Σ_{w∈W}w(F/Π_e(y_{i_e} − y_{j_e}))
= ∂_{e_1}⋯∂_{e_m}F` for disjoint pairs); (c) **excursion sign rule:**
without temporary merges, `x_D(U) = perm M` with `M[e][t] = [i_e ∈ ℓ_t] − [j_e ∈ ℓ_t]` (excursion `e = (y_i − y_j)` as
oriented in `t_0`, `ℓ_t` the extra bigon factors, each a linear form with coefficients 1 at parameters 1). The
permanent appears because the pairs are disjoint (for one pair `∂_e(ℓ) = a_i − a_j`; for disjoint pairs the iterated
divided difference of a product of `m` linear forms is the permanent of the `m × m` matrix of these numbers — proved by
induction with `∂_e(fg) = ∂_e(f)g + s_e(f)∂_e(g)` and `∂_e s_{e′} = s_{e′}∂_e` for disjoint `e, e′`).
In particular [after R37, R12: **given the orbit rule (b) at the 2-path** — the two statements below are proved from
(b) (constancy, unique factorisation, Lemma 37.4), while (b) itself is computed, not proved; R37 §1.5]:
**no excursion ⇒ `x = +1`** (single Mackey term, factors equal to those of `c_D(Ψ_D)` — the factor
matching is forced by constancy and unique factorisation, the sign by Lemma 37.4); **one excursion ⇒ `x = +1` if the
travelling strand is the left member of its pair, `−1` if it is the right member** (the travelling strand is the one
carrying the extra bigon: it crosses a strand of adjacent colour, or the red strand of its own colour, twice).
*Examples* (D_4 ω_1, `s_T = W1 W1 1 1 2 2 3 4`, parameters 1; `37_struct.py --show`): `U = W1 W1 1 1 2 3 4 2`,
`V = W1 W1 1 1 3 2 2 4`: the right 2 of the run `22` travels over `3 4` and comes back over `4`; `t_0 = (y_6 + y_7)/(y_5 − y_6)`,
`x = ∂_{56}(y_6 + y_7) = −1`. `U = W1 1 W1 2 1 3 2 4`, `V = W1 W1 2 1 1 3 2 4`: the left `1` travels over `W1` and back;
`t_0 = y_3/(y_3 − y_4)`, `x = +1`. With a temporary merge (D_4 ω_1, `s_T = W1 W1 1 2 2 1 3 4 → W1 W1 2 1 1 3 2 4 →
W1 W1 1 3 2 2 1 4`): `t_0 = (y_6 + y_5)(y_2 + y_4)/((y_2 − y_6)(y_4 − y_5))`, `W = ⟨(4 5)⟩`,
`x = ∂_{45}((y_6+y_5)(y_2+y_4))/(y_2 − y_6) = (y_6 − y_2)/(y_2 − y_6) = −1` (here `perm M` would give `−2`).
*Status.* (a)–(c) are computed (every coordinate of the kind described in five cases, blind in two, triple-colour
cases below); the equality "orbit sum / `c_D(Ψ_D)` = `x`" is an identity of rational functions once (b) holds; what is
not proved is (b) itself (that no other Mackey term lands at `D`) and (a).

**Correction after the sl_6 ω_3 outcome (post hoc, not blind).** In sl_6 ω_3 the excursion pairs are not always
disjoint: a strand of a run of length 3 can be separated from both partners and re-merged, and the Mackey sum then
has 3, 6 or 12 terms (P37.2(b) failed there at 1248 of 61 110 coordinates, §Outcomes). The form that holds everywhere
computed is the **generalised orbit rule: the Mackey terms landing at `D` are exactly the distinct images `w(t_0)`,
`w ∈ S_{K_D}`** (`S_{K_D}` = the permutations of the positions of `v` inside each piece of `D`), so
`x_D(U) = Σ_{distinct w(t_0)} w(t_0)/c_D(Ψ_D) = π^{D/path}_*(t_0/c_D(Ψ_D))` — a Gysin push-forward from the stratum of
the path to that of `D`. [computed, post hoc: `checks/37_orbit2.py`, logs `37_logs/orbit2_CASE.log`: holds at every
coordinate of the kind examined — 444, 3864, 4750, 25 862, 35 502 in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 and
**61 110 in sl_6 ω_3, among them 216 + 488 + 544 with orbits of size 12, 3, 6**; D_5 ω_5 in §Outcomes.] For a single
3-strand excursion (one strand `c` separated from `a, b` and re-merged) this is the push-forward over the three
positions of `c`, i.e. `∂_{w}` for the corresponding minimal coset representative; its value at parameters 1 was `±1`
in every case.

**The sign of a square.** A square is a (P) block with `k = 2`: `Φ_{TU}Φ_{UV} = σ Φ_{TU′}Φ_{U′V}`, `σ = x_D(U)/x_D(U′)`.
At an (I2) pair with inversion-free moves, Observation 37.5 gives the closed formula
    **`σ = perm M(T,U,V) · perm M(T,U′,V)`** (temporary-merge-free case),
in particular `σ = (−1)^{ρ(U) + ρ(U′)}` when every excursion is matched to one bigon only, `ρ` = the number of
excursions carried by the right member of the pair. ~~So the sign of a square is **not** a product of signs attached to
the four arrows~~ [after R37, R5: withdrawn as stated — the formula does not exclude that `σ` is a product of arrow
signs (a coboundary); corrected: the formula expresses the sign of a square **through 2-path quantities**; whether it is
a coboundary of arrow signs is not decided here]: an excursion is a property of the composite of two moves (a run of
`s_T` split by the first move and re-merged by the second), and so is the left/right member that travels. Where the moves or `D` have same-colour
inversions the sign comes from the operator computation (no closed form; see §5).

**Squares by mechanism** [computed: `checks/37_witness.py`, log `37_logs/witness_A5_w3.log`; Φ normalisation, sl_6 ω_3,
the 19 660 squares at whole pairs]: when neither path has an excursion (one Mackey term each) the square **commutes**,
`σ = +1`, at all 13 780 such squares; every anticommuting square has an excursion, a temporary merge, an inversion move
or an inversion coset on one of its paths (excursion/temporary-merge squares: 1120 with `σ = −1`, 464 with `σ = +1`;
inversion moves: 1232 / 672; inversion cosets: 576 / 1816; total 19 660 = R31's count of whole-corner squares). So in the Φ normalisation "commute" is the default and
the signs are carried by these four mechanisms.
**Why the normalisations SQ−, CIR+ of 31 fail in the triple-colour cases — what the local rule says and does not say.**
A normalisation "every square anticommutes after re-signing the arrows" asks that `σ(T,U,V,U′)·(−1)` be a coboundary
of arrow signs on the complex of squares. The local formula shows that `σ` is ~~a product of 2-path quantities
(excursions are created by one move and closed by the next, and their sign depends on which member travels), not of
arrow quantities, so nothing forces such a coboundary to exist~~ [after R37, R5: corrected] **given by 2-path
quantities** (excursions are created by one move and closed by the next, and their sign depends on which member
travels); this neither forces nor excludes such a coboundary, which is not decided here; whether it exists is a global
parity question on
closed surfaces of squares (R31's witnesses: 547 squares in sl_6 ω_3, 169 in D_5 ω_5). Both minimal witnesses stored
by R31 consist **entirely** of squares whose pair `(T,V)` involves a complement type (as a corner or as another middle
of the block): all 547 resp. 169 (`37_logs/witness_{A5_w3,D5_w5}.log`), so they lie outside the closed formula of §4 (the
complement relations are computed by `37_compl.py`, §6). R31 also showed that SQ− fails on the whole-corner squares
alone, but no witness inside the whole pairs is stored, and I did not search for one. **I did not find a combinatorial
invariant that predicts the failure** — the local rule computes the sign of every square, but the obstruction itself
remains a global parity count.

## 5. The shape rule (Conjecture 31.3) seen through the local description

In the local description `R(T,V) = ker` of the `k × b` matrix `X` of coordinates, with `b = #Δ_2`. The four shapes
read: (Z) `b = 0`; (P) `b = 1` and no zero row; (C) `b = k − 1` and the one kernel vector has no zero entry; (F) `b = k`.
Coefficients `±1` ⟸ `X` has entries in `{0, ±1}` and the right combinatorics. [after R37, R4: "`±1`" and
"`{0, ±1}`" in this section are at parameters 1 in the normalisation of §1; with parameters kept, `0` or signed Laurent
monomials (R37 §2.3).] (Lemma 37.6 is stated first below
because everything else uses it; it was found during this front, after the predictions.)

**Lemma 37.6 (the canonical coset) [proved; found 13:22 while waiting for the D_5 ω_5 run, after the outcomes of
P37.1(f) and P37.2(a) on D_5 ω_1, sl_6 ω_2, sl_6 ω_3].** For any two states `s, v` with the same colour content let `d_0`
be the colour-preserving bijection that is increasing on the strands of each colour (and on the red strands). Then
`d_0` is the run-minimal representative of its double coset `D_0(s,v)`, and **`D_0` is the only double coset `s → v`
whose run-minimal representative has no same-colour inversion.**
*Proof.* A colour-preserving bijection without same-colour inversion is increasing on every colour, so it is `d_0`.
`d_0` is increasing on every run of `s` and `d_0^{-1}` on every run of `v`; the run-minimal representative of a double
coset (the one built by `R32_lib.double_cosets` from the contingency matrix, 32 §2) is the unique element of the coset
with these two properties (the strands of a run of `s` are sent to the runs of `v` in increasing order, and inside a run
of `v` they arrive in the order of their source runs), so `d_0` is the representative of `D_0`. Any other coset has a
representative `≠ d_0`, hence with a same-colour inversion. ∎
*Consequences.* (a) An arrow `T → U` of whole types has an inversion-free move iff its `δ = 1` coset is `D_0(s_T,s_U)`,
i.e. iff `δ(D_0(s_T,s_U)) = 1`. (b) **At most one `δ = 2` coset is inversion-free; at an (I2) pair `b ≤ 1`** — so
P37.1(f) was a theorem, not a test. (c) If both moves of `T → U → V` are inversion-free, `d_2∘d_1 = d_0(s_T,s_V)`
(a composite of colour-increasing bijections is colour-increasing): **the identity Mackey term of every inversion-free
2-path lies in `D_0(s_T,s_V)`**, which is the `D` of P37.2(a) at an (I2) pair with `b = 1` — so the second half of
P37.2(a) is proved too; its first half (the coordinate is non-zero) remains computed. (d) `b = [δ(D_0(s_T,s_V)) = 2]
+ #{δ = 2 cosets with an inversion}`.

**Proved.** (i) `b = #{δ = 2 cosets}` (Lemma 37.0). (ii) `b = 0` ⇒ every 2-path is zero (shape Z): `B_2(T,V) = 0`.
(iii) Given the orbit rule (Observation 37.5(b)) at an (I2) pair, every coordinate is the degree-0 divided difference
`∂_W(E_extra)/e_temp`, hence a constant times a parameter monomial — at parameters 1 an integer when there is no
temporary merge (a permanent of a `{0, ±1}` matrix). That it is `±1` (not 0, not 2) is computed, not proved.
[after R37, R4: "`±1`" at parameters 1; with parameters kept a signed monomial — computed by the referee, R37 §2.3.]

**Computed** [`checks/37_shapes.py` on the stored coordinates `37_data/rule_CASE.json.gz`; logs
`37_logs/shapes_CASE.log`; five all-whole cases; triple-colour cases in §Outcomes]:
* at every pair at most one inversion-free `δ = 2` coset (all pairs of the five cases; now Lemma 37.6(b), proved);
* **(I2) pairs** (all `δ = 2` cosets inversion-free; `b ≤ 1` by Lemma 37.6) with `b = 1` have all coordinates `±1`
  (§3, Outcomes): so every (I2) pair is of shape (P) with `±1` binomials, and Observation 37.5 gives the signs in
  closed form;
* **(C) blocks** (`b = k − 1 ≥ 2`): `b − 1` of the `δ = 2` cosets have a same-colour inversion — they are exchanges of
  two strands of one colour relative to the remaining, inversion-free coset `D_0` (the exception: ~~16 + 16 + 16 blocks of
  D_4 ω_1, sl_5 ω_2, sl_6 ω_2 and 16 of D_5 ω_1 with no inversion-free coset, all with an inversion move~~); and `D_0` has
  a non-zero coordinate for **exactly two** of the `k` paths (~~2552 / 2724~~ **2800 of 2816** C blocks of D_5 ω_1 with
  `D_0`: 2 of 3, 2 of 4, 2 of 5 paths; the same in the other four cases). Example in §3 (sl_4 ω_2, `2 → 5`).
  [after R37, R14: the exception sentence **misattributed** the blocks. From 37's own shape logs: in D_4 ω_1 and sl_5 ω_2
  **every** (C) block contains `D_0` (552 of 552, 694 of 694); their special 16 + 16 blocks ("1 inversion-free δ2
  coset(s); some move with inversion: 16") contain `D_0` *and* an inversion move. The (C) blocks **without** `D_0` (no
  inversion-free `δ = 2` coset) are **16 in D_5 ω_1 and 16 in sl_6 ω_2**, all with an inversion move. "2552 / 2724"
  was a misreading of the D_5 ω_1 log (2552 is the `k = 3` part only — "hit by 2 of 3 2-paths" — and 2724 is a (P)
  count): the (C) blocks of D_5 ω_1 with `D_0` are 2552 + 88 + 160 = **2800 of 2816**, each with `D_0` met by exactly
  two paths. In sl_6 ω_2: 4000 of 4016 (3576 + 112 + 312). Confirmed by the referee from its own coordinate matrices
  (R37 §6; `R37_logs/patterns.log`: "D_0 present, met by 2 paths" 88 / 552 / 694 / 2800 / 4000, "no inversion-free coset
  (inversion move present: True)" 16 in D_5 ω_1 and in sl_6 ω_2).]
* (P) blocks whose unique `δ = 2` coset has an inversion: 40 / 262 / ~~356~~ **304** [after R37, R7: corrected; 37's own
  `shapes_A4_w2.log` gives 232 + 8 + 64 = 304] / 1506 / 1808 in sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2
  / D_5 ω_1 / sl_6 ω_2 (from the shape logs: `P … 0 inversion-free`); their coordinates come from the operators.
  [after R37: these pairs, too, rest on the (`1 × 1`) certificate `det N(p) ≠ 0`, Theorem 37.3′.]

* **sl_6 ω_3, whole pairs** (`37_logs/shapes_A5_w3.log`): the same pattern — `D_0` is hit by exactly 2 of the `k`
  paths in every (C) block containing it (7188 blocks, `k = 3 … 6`); (C) blocks without `D_0`: 416, all with an
  inversion move; the 88 (F) blocks (`k = b = 2`, new in the triple-colour cases) have **no** inversion-free coset —
  both of their `δ = 2` cosets are exchanges; (P) blocks with `D_0`: 27 986 (= the (I2) pairs of `struct_A5_w3.log`);
  without: 7418; (Z): 12 932.
* **[after R37, R14] D_5 ω_5, whole pairs** (`37_logs/shapes_D5_w5.log`; the bullet was missing here, the data were in
  §Outcomes): (C) blocks with `D_0` 13 868, each with `D_0` met by exactly 2 paths; **(C) blocks without `D_0`: 1218** —
  of which **32 have no inversion move at all** ("C k=3 b=2: 0 inversion-free delta2 coset(s): 32") and 1186 have one
  (664 + 218 + 298 + 6 for `k = 3, 4, 5, 6`); the 4 (F) blocks (`k = b = 3`) contain `D_0` met by one path, plus two
  exchange cosets; (P) blocks with `D_0` 53 312, without 11 880; (Z) 33 014. **Confirmed by the referee** from its own
  `X` at all 15 090 D_5 ω_5 pairs with `b ≥ 2` (R37 §6; `R37_logs/patterns.log`, block `D5_w5_b2`): 13 868 with `D_0`
  met by exactly 2 paths, 1218 without, 32 of them with no inversion move. Referee's example (R37 §6): `T = 235 → V = 192`,
  middles 165, 238, 1040, both `δ = 2` cosets with inversions (`ncc = 2, 1`), all moves inversion-free,
  `X = ((0,1),(1,−1),(1,0))`. (Also in the shape log, noticed by the fixer: 32 (P) blocks with `k = 2` and no `D_0` have
  no inversion move — "P k=2 b=1: 0 inversion-free delta2 coset(s): 32".)

So, locally: shape (Z) is the absence of `δ = 2` cosets; at the (I2) pairs Lemma 37.6 forces `b ≤ 1`, and shape (P)
follows once the coordinate of every 2-path on `D_0` is non-zero (computed, value `±1`); shape (C) is `D_0` met by two
paths plus `b − 1` exchange cosets (cosets with a same-colour inversion); shape (F) (sl_6 ω_3, D_5 ω_5) is two exchange
cosets met by two paths. **What is missing for a proof of Conjecture 31.3 (whole pairs):** (a) the non-vanishing of the
`D_0`-coordinate of every 2-path and its value `±1` (for inversion-free paths: the non-vanishing of the generalised
orbit sum = a Gysin push-forward of degree 0, plus the orbit rule itself); (b) a combinatorial description of the
exchange cosets (which `δ = 2` cosets with inversions exist, and which 2-paths meet them) and of the coordinates there
(computed in the polynomial representation, `N` triangular in the finding cases); (c) the count "`b ∈ {0, 1, k−1, k}`",
i.e. that the exchange cosets and the paths are matched as in the (C)/(F) patterns above. (a)–(c) are not proved here;
what is proved is `b = #Δ_2`, (Z) ⟸ `b = 0`, and "(I2) ⇒ `b ≤ 1`".
**[after R37, R14: the summary and the reduction are incomplete.]** "Shape (C) is `D_0` met by two paths plus `b − 1`
exchange cosets" describes only the (C) blocks containing `D_0`. It does **not** describe the (C) blocks made of exchange
cosets only — 16 in D_5 ω_1, 16 in sl_6 ω_2, **416 in sl_6 ω_3 and 1218 in D_5 ω_5 (1634 in the two triple-colour
cases)**, 32 of the D_5 ω_5 ones with no inversion move at all. Likewise "shape (F) is two exchange cosets met by two
paths" describes sl_6 ω_3's 88 (F) blocks (`k = 2`), not D_5 ω_5's 4 (F) blocks with `k = 3` (`D_0` met by one path plus
two exchange cosets). The reduction (a)–(c) therefore needs a fourth item: **(d) the (C) blocks without `D_0`**: which
exchange cosets occur and how all `k` paths meet them, including inversion-free 2-paths whose identity Mackey term lies
in `D_0`, which is then not a `δ = 2` coset (Lemma 37.6(c), R37 §6) — so their components at the `δ = 2` cosets come
from non-identity Mackey terms only, and (a) says nothing about them. (b) as stated ("a combinatorial description of the exchange cosets … and of the
coordinates there") is meant to include (d), but the patterns that (c) refers to do not. Likewise the (P) blocks whose
coset has an inversion (7418 / 11 880 in the triple-colour cases) are covered by (b), not by (a). Nothing of (d) is
proved or computed beyond the counts above.]

## 6. Arrows with same-colour inversions; complement types

**Inversion arrows and inversion cosets** [proved part / computed part]. Prop. 37.2(a) and Cor. 37.3 need no hypothesis
on inversions beyond (Φ≠0) for the arrows and `det N ≠ 0`: the coordinates are exact whenever `det N(p) ≠ 0` at one
point. What changes: (i) the 2-path operator must be composed in the polynomial representation (words of `d`; the
closed Mackey sum of §2 does not apply), and `Φ_{TU}` at inversion arrows is defined with bubble-sort words (its
independence of the word is tested, not proved — R32 §2.1); (ii) `Ψ_D` of an inversion coset has components on other
cosets, so `N` is not diagonal — it was **triangular** in the coset order of `R32_lib.double_cosets` at every pair of
the finding cases (`t_coord.py`, console: 88 / 552 / 694 pairs) and **invertible at every pair of all four test cases**
(P37.1(b), held). The relations come out right at every such pair (P37.1(e)). No closed formula for the coordinates
of inversion paths was derived (32's P32.3/P32.3′ show that a sign rule through alternative states is ill-posed; here
none is needed).

**Complement types.** For a pair `(T,V)` where `T`, `V` or a middle is a complement, the push–pull basis of §2 is not
available as such (the source states contain other summands; `δ = 0` cosets may occur). What remains local and exact
[after R37, R9: "local" = per pair, given the inputs listed after the outcome below]:
* elements: `Z_{TU} = G_TΦ_DG_U` (35 Prop. 35.4 + Rule SHORT, scalar 1 computed by 35 at all 2246 complement arrows
  of sl_6 ω_3) and the complement idempotents `G_T` (35 Thm 35.2, proved modulo positivity); all are operators on
  `M_{x_T}`, ~~built from the states~~ [after R37, R9: withdrawn — their identification needs the Gram series and the type
  list; see below] (35's cache of the idempotents, read-only);
* the 2-path operators on `M_{x_T}` (faithful: `V_{x_T}·a = M_{x_T}·a` for `a ∈ g_{x_T}A`), components at the keys of
  the `δ ≤ 2` cosets `x_T → x_V` (all keys if needed), exact evaluation at points;
* **certificate:** rank `= b = [q^2]C′_{TV}` (from the Gram series) ⇒ the kernel is exactly the relation space
  (`rank ≤ dim span ≤ dim B_2(T,V) = b`). Here `C′` is needed (unlike at whole pairs).
Script `checks/37_compl.py`; prediction P37.3; **outcome: held at all 22 636 complement pairs of sl_6 ω_3** (§Outcomes),
the `δ ≤ 2` components always sufficed. So a local computation is still enough at complement pairs, **given** 35's
elements (its idempotent formula, proved modulo positivity, and Rule SHORT with scalar 1, computed); what changes is
(i) no closed Mackey formula and no basis (`b` from the Gram series is needed for the certificate), (ii) the cost: the
idempotents and the arrow choice must exist first.
**[after R37, R9: the inputs, exactly, and what "local" means here.]** `37_compl.py` uses (1) 35's formula idempotents
from the cache `SCRATCH/35_parts/G_A5_w3_p1.pkl` (35 Thm 35.2, proved modulo positivity; equal to the stored ones by
35's computation) — the complement idempotent of `T` is `g_x − Σ_V a_Vb_V/λ_V` over the other summands of a source
state, so it is *not* "built from the states" alone: its identification needs the Gram series and the type list (the
words "built from the states" in the first bullet above are withdrawn); (2) the arrow cosets from 35's table
`35_data/arrowrule_A5_w3.json` (Rule SHORT — a **computed** rule with a non-vanishing test, which 37 does not re-run;
the script asserts `κ = 1` at every entry, i.e. it uses the **scalar 1**, the complement analogue of (λ), as an input
of the elements, not only of the comparison); (3) `b = [q^2]C′_{TV}` from 34's `cartan` file (Gram series), for the
certificate; (4) the divided-power idempotent of the state on the right of whole-to-complement moves. At the **4654**
pairs with `b = 0` nothing is computed: the kernel is set to "everything" from `[q^2]C′ = 0` (correct by the certificate
argument, but these pairs test no element). The certificate argument itself is correct and needs no faithfulness
(R37 §1.7). So P37.3 shows: **given 35's elements and `C′`, the relations at complement pairs follow pair by pair from a
rank certificate** — "local" per pair, with inputs that are themselves products of other computations. Since 35 found
its elements equal to the stored ones and the stored `R(T,V)` came from klrw products of the stored arrows, P37.3(b) is
largely a re-confirmation of 35's equalities in product form; the new content is (a) and (c) (R37 §3). **Computed by the
referee** (R37 §3; `checks/R37_compl.py A5_w3 400 --seed 3733`, log `R37_logs/compl_A5_w3_400.log`): on 400 of the
22 636 pairs (≥ 26 of each of the seven kinds), with the stored idempotents `g_json` instead of 35's cache and an
independent re-implementation of Rule SHORT, the certificate and the kernel hold at all 400, the 2-path operators are
zero at the 67 `b = 0` pairs of the sample, Rule SHORT gives `κ = 1` at all 757 complement-end arrows met, and 35's
cached idempotents equal the stored `g_json` at all 112 complement types met; the control "other `δ = 1` coset at a
complement arrow" is not detected at 44 of 267 non-vacuous cases (presumably arrows where the other coset also gives
`+α`; not verified individually), and the control "complement idempotents replaced by `g_x`" is weak (detected 117 of
333). The other 22 236 pairs rest on 37's run.

## 7. Cost of the local rule at D_6 ω_6 (counted, not run)

[computed, counts only: `checks/37_cost.py`, log `37_logs/cost.log` (the log holds two runs; the second adds the
complement-arrow counts); input `29_data/arrows_D6_w6.json.gz`, `29_data/types_D6_w6.json.gz`, read-only; the order of
the types in the arrow file is ASSUMED to be "whole, new, new_laurent", as in 34 §5. Nothing of D_6 ω_6 was computed
beyond these counts.]

| | sl_6 ω_3 | D_5 ω_5 | D_6 ω_6 |
|---|---|---|---|
| types (whole) | 1120 (1003) | 1630 (1554) | 32 948 (22 764) |
| ordered arrows; with a complement end | 13 772; 2246 | 21 354; 1970 | 715 130; **349 266 (49 %)** |
| pairs `T ≠ V` joined by 2-paths; 2-paths | 78 664; 166 580 | 136 590; 285 274 | **9 543 130; 18 721 104** |
| whole pairs; their 2-paths | 56 028; 115 280 | 113 296; 230 194 | **2 366 244 (25 %); 4 250 556** |
| largest `k` (2-paths at one pair) | 6 | 6 | **31** |
| strands; longest run of a whole state | 11; 3 | 12; 3 | 17; **4** (2400 whole states) |

(The 2-path counts are off the diagonal; `Σ deg²` = 180 352 / 306 628 / 19 436 234 includes the 2-cycles, = 34 §5.)

**What the local rule costs there.** It is pair by pair: for each pair the double cosets `s_T → s_V` (contingency
matrices; no product), `b` and `N`, and one exact evaluation per (2-path, `δ = 2` coset); memory per pair is negligible
and the pairs are independent (embarrassingly parallel). Measured (single core, this machine, other agents' jobs
running; logs `37_logs/rule_*.log`): D_5 ω_1 19 620 pairs in 46 s, sl_6 ω_2 27 064 in 82 s, sl_6 ω_3 56 028 whole pairs
in 280 s, **D_5 ω_5 113 296 whole pairs in 1052 s, peak 0.77 GB** — against 4.2 hours and 5.6 GB for 34's joint
propagation of D_5 ω_5 [after R37, R8: not a like-for-like comparison — 34's run determines all relations, diagonal and
complement pairs included, from `C′` without elements, up to arrow signs; this run computes the off-diagonal relations at
whole pairs only, from operators]. Almost all of the time goes to the pairs with a same-colour inversion somewhere (operators
composed in Sage: 35 932 pairs at D_5 ω_5, ≈ 28 ms each); the fast pairs (44 350) cost about a millisecond. Extrapolation
to the 2.37·10^6 whole pairs of D_6 ω_6 (17 strands, runs of length 4, `k` up to 31), assuming a similar share of
inversion pairs and a per-pair cost 3–30 times that of D_5 ω_5 (bigger states, `|S_u/S_K|` up to `4!`, Sage rational
functions in 17 variables): **of the order of 20–200 CPU-hours** for all whole pairs, with no global step and
negligible memory. [after R37, R10: the arithmetic is right (1052 s / 113 296 ≈ 9.3 ms per pair; × 2.37·10^6 ≈ 6 h;
× 3–30 ⇒ 18–180 h), but **the factor 3–30 per pair is a guess, not a measurement**: no pair of D_6 ω_6 was timed, and the
operator cost grows with the orbit sizes (runs of length 4: `|S_4| = 24` terms per merge, products of two such for a
2-path) and with `b` (up to 10, so `N` up to `10 × 10`). The estimate is an order of magnitude at best; timing ~200
pairs would settle it, the run-length-4 idempotent being the missing piece. **Computed by the referee** (R37 §5.1;
`checks/R37_cost.py`, log `R37_logs/cost.log`, 2000 random whole pairs of D_6 ω_6, cosets only): `b = 0` at 697, `b ≥ 1`
at 1303, of which **524 (40 %) have an inversion coset or an inversion move** (D_5 ω_5: 35 932 / 80 282 = 45 %), so "a
similar share of inversion pairs" is right; `b` reaches 10 and `k` reaches ≥ 9 in the sample. The referee also
confirmed every count of the table above and the assumed type order "whole, new, new_laurent" (300 whole–whole arrows
with exactly one `δ = 1` coset and `min δ ≥ 1`, 300 non-arrows with none; shifted-index control violated at 97 of 100).]
Two
preparatory items: the idempotent of a run of length 4 (`r^{−6}x^3x^2xψ_{w_0}`, not implemented in `37_lib.gdiv`), and
the inversion-arrow operators (one per arrow, cached).

**What it does not cover at D_6 ω_6:** the 7.18·10^6 pairs (75 %) that involve a complement type. For them the rule of
§6 needs (i) the 10 184 complement idempotents (35's splitting formula, computed at D_6 ω_6 only for the cover type,
35 §7) and (ii) the arrow of each of the 349 266 complement-end arrows (Rule SHORT: a non-vanishing test of
`G_TΦ_DG_U` for every `δ = 1` coset) — these are the front-35/38 objects and they, not the relations, are the bottleneck;
(iii) `b = [q^2]C′_{TV}` at the 7.18·10^6 complement pairs, from the Gram series (34 §5 estimated the series at
1–2 orders of magnitude above 0.56 ms per pair at D_6 ω_6, i.e. roughly ~~1–40~~ **≈ 11–110** CPU-hours for these pairs
[after R37, R7: arithmetic slip corrected — 7.18·10^6 pairs × 5.6–56 ms ≈ 4.0·10^4–4.0·10^5 s ≈ 11–110 h; "1 h" would
mean 0.56 ms per pair, i.e. no increase]).
At whole pairs the rule needs no `C′` at all (`b` = the number of `δ = 2` cosets, Lemma 37.0). [after R37, R8: except
for deciding which pairs are whole pairs, which needs the arrows to complement types (`[q^1]C′` at complement ends).]

**Against the global propagation (34 §5):** [after R37, R8: the comparison below is between computations with different
outputs — 34 determines all quadratic relations (diagonal and complement pairs included) from `C′` without elements, up to
arrow signs; the local rule gives the off-diagonal relations from elements; read it as a comparison of routes to the
off-diagonal relations only. "Known cost" below rests on the guessed factor 3–30 (R10).] 34 needs `C′` mod `q^4` at all pairs within distance 3 (≈ 10^7–10^8 pairs,
of the order of 10^3 CPU-hours), ≈ 5·10^7 admissible-set enumerations (≈ 50 CPU-hours), and an exact GF(2)
elimination with millions of unknowns that does not fit in memory with the present solver, and it may not propagate
(0.75 % of the types are Rule-32.8 seeds). The local rule replaces all of this, for the off-diagonal relations, by an
independent computation per pair with known cost; it does not by itself give the diagonal relations (Rule 32.8 does at
covered types; 35's certificate at complements), and at complement pairs it inherits the cost of 35's elements.

## Predictions

**P37.1 and P37.2** — written 2026-12-03 13:06 (file `checks/37_data/pred_P37_1.txt`, SHA-256
`71a41149e446a59dd46b2cce88ac8fe4588abe69b4eb0a5432424e2bf59c6a01`, hashed 13:06:41), found on sl_4 ω_2, D_4 ω_1,
sl_5 ω_2 only. **Blindness:** before the file was written no script of this front had run on sl_6 ω_2, sl_6 ω_3,
D_5 ω_5; on D_5 ω_1 one profiling run of `37_rule.py` on a random sample of 300 pairs (seed 37, about 13:01) had been
run and its outcome seen (300/300 equal to the stored `R`) — those 300 pairs are **not** blind. `37_scope.py` (reads no
relation, computes no coordinate) was started on sl_6 ω_3 and D_5 ω_5 at 13:06 for the cost estimate. The text of the
file (verbatim content):

* *Whole pair* = `(T, V)`, `T ≠ V` joined by 2-paths, `T`, `V` and every middle `U` whole. Test cases: D_5 ω_1,
  sl_6 ω_2 (all pairs whole), sl_6 ω_3 and D_5 ω_5 (their whole pairs).
* **P37.1** (`37_rule.py`; stored relations read only for the comparison): (a) at every whole pair
  `#{δ = 2} = [q^2]C′_{TV}` and every coset has `δ ≥ 1` (Lemma 37.0; a check of the code); (b) at every whole pair
  with `b > 0` a point with `det N(p) ≠ 0` is found (the `Ψ_D` are a basis), and `N` is diagonal wherever the `δ = 2`
  cosets are inversion-free; (c) `x(U)` agrees at two independent points for every 2-path; (d) every coordinate is in
  `{0, 1, −1}`; (e) the rule's relation space equals the stored `R(T,V)` (signs included) at **every** whole pair of all
  four test cases; (f) every pair all of whose `δ = 2` cosets are inversion-free has `b ≤ 1` (D_5 ω_1, sl_6 ω_2 only).
  Confidence (a) 99 %, (b) 95 %, (c) 98 %, (d) 90 %, (e) 90 % (D_5 ω_1, sl_6 ω_2) / 80 % (sl_6 ω_3, D_5 ω_5:
  `λ = 1` only sampled at D_5 ω_5), (f) 70 %.
* **P37.2** (`37_struct.py`; inversion-free 2-paths at pairs whose `δ = 2` cosets are all inversion-free): (a) every
  such coordinate is non-zero and the identity Mackey term (composite `d_2∘d_1`) lies in `D`; (b) **orbit rule**: the
  Mackey terms landing at `D` are exactly the images of the identity term under the group generated by the swaps of
  its *excursion pairs* (extra Euler pairs — Euler factors of the term that are not in `e_{K_D}` — whose two strands
  come from one run of `s_T`), and these pairs are disjoint; (c) **excursion sign rule**: if the identity term has no
  extra Euler factor other than excursion pairs, `x_D(U) = perm M`, `M[e][t] = [i_e ∈ ℓ_t] − [j_e ∈ ℓ_t]` (`e` the
  excursion pairs `(y_i − y_j)` as oriented in the term, `ℓ_t` the extra bigon factors); in particular `x_D(U) = +1`
  without excursion. Confidence (a) 85 %, (b) 70 %, (c) 65 % (lower in the triple-colour cases).

**P37.3** (pairs involving complement types) — written 2026-12-03 13:09 (file `checks/37_data/pred_P37_3.txt`,
SHA-256 `861c57ae0afaa4f7f2c07e0398a60b0f12a03ba7c619a7367cafac1081a60803`, hashed 13:09:33; a first version hashed
13:09:27, `656946f1…cb4c`, had the clock time wrongly as "about 13:20" and was corrected within the same minute, before
any run), before any run of `37_compl.py` or of any script of this front computing a relation at a pair with a
complement type. Content: on sl_6 ω_3 (the only case with a complete arrow table for complements), at every pair
`(T,V)`, `T ≠ V`, joined by 2-paths, with `T`, `V` or a middle a complement (22 636 pairs), with 35's formula
idempotents and Rule SHORT arrows `Z_{TU} = G_TΦ_DG_U`, the 2-path operators in the polynomial representation and their
components at the `δ ≤ 2` cosets `x_T → x_V` (all components if needed): (a) the rank of the evaluated components
equals `[q^2]C′_{TV}` at every such pair; (b) the kernel equals the stored `R(T,V)` (signs included) at every such pair;
(c) the `δ ≤ 2` components suffice at ≥ 95 % of the pairs with `b > 0`. Confidence (a) 90 %, (b) 85 %, (c) 60 %. No
prediction for D_5 ω_5 (no arrow table for its complement arrows).

**[after R37, R11] Blind status as assessed by the referee** (R37 §4: read-only `git log` / `git show --stat`, file
times, the logs' own headers; the fixer ran no git command and relies on R37 §4 for everything about commits). The first
commit containing anything of front 37 is `1b93cae` (2026-12-03 13:16:38); it contains both prediction files, the
scripts `37_lib.py`, `37_rule.py`, `37_struct.py`, `37_compl.py` (unchanged since), the finished test logs of D_5 ω_1,
sl_6 ω_2, sl_6 ω_3 and the cut D_5 ω_5 log.
* **Verifiable against commit `1b93cae`:** P37.1 and P37.2 on **D_5 ω_5** (prediction committed at 13:16:38; the rerun,
  watchdog start 13:17:35, and the struct run, 13:35:10, started afterwards; the 1594 pairs visible in the committed
  cut log were also computed after the prediction, same hash header); **P37.3** for the full run (13:36:12, after the
  commit). The 20-pair debug sample of `37_compl.py` (13:09:51) is after the stated hash time by the file times only.
* **Blind by the logs' internal records and the author's word only:** P37.1 and P37.2 on **D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3**. Each decisive log contains exactly one run and prints the SHA-256 of the prediction file before the outcome,
  with a watchdog start after the stated hash time (D_5 ω_1 13:07:49, sl_6 ω_2 13:08:46, sl_6 ω_3 13:10:24), and the
  scripts are unchanged since `1b93cae`; but prediction and outcomes first appear in the same commit, so git cannot
  separate them.
* The 300 D_5 ω_1 pairs seen before P37.1 are consistent with all records (the profile `SCRATCH/37_parts/prof.out`,
  13:01:47, shows one run over exactly 300 pairs); they are excluded from "blind" above, as stated.
* P37.3's first hash "with a wrong clock time" (13:09:27) rests on the author's word only (that version is not kept);
  nothing contradicts it.
*Checked by the fixer:* the SHA-256 of `37_data/pred_P37_1.txt` and `pred_P37_3.txt` recomputed (`71a41149…6a01`,
`861c57ae…0803`, as stated; file times 13:06:40 and 13:09:33), the hash headers at the top of
`37_logs/rule_D5_w1.log` and `rule_D5_w5.log`, and that each of `37_logs/rule_{D5_w1,A5_w2,A5_w3,D5_w5}.log`,
`rule_D5_w5_cut_by_restart.log`, `struct_D5_w5.log`, `compl_A5_w3.log` contains exactly one watchdog run, started
13:07:49, 13:08:46, 13:10:24, 13:17:35, 13:15:38, 13:35:10, 13:36:12 respectively. The commit times are the referee's.

### Outcomes (recorded as they come; the predictions above unchanged)

[after R37, R4: P37.1(d) ("every coordinate is in `{0, 1, −1}`") and every coordinate count and "all coordinates `±1`"
below are **at parameters 1**, in the normalisation of the `Ψ_D` of §1 (the prediction text above is the hashed file and
is left unchanged). With the parameters kept the coordinates are `0` or signed Laurent monomials, the bare constant `−1`
never occurring (computed by the referee at all pairs of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and 1000 of D_5 ω_1, R37 §2.3).
So (d)'s outcome "held" is a statement about this normalisation at parameters 1, not about the algebra with general
parameters.]
[after R37, R13: the control **(c2)** quoted below ("Euler classes of one move reversed") is implemented in
`37_rule.py` (lines 189–198, fast-path pairs only) as the **negation of one row of `X`** (the row of a 2-path in the
support whose first move has an odd number of Euler factors) — the same operation as (c1), possibly on another path. It tests the comparison, **not the Euler
orientation convention**, and must not be read as an independent control of the orientation; its counts (5151, 6348,
10 324, 21 620) add no evidence beyond (c1). The docstring of `37_rule.py` still describes it as an orientation control;
the fixer may edit only this write-up, so the docstring is not changed. `37_rule.py` also does not check `Φ ≠ 0`
explicitly at inversion arrows (a zero `Φ` would show up only as a mismatch); the referee's runs check it at every
arrow used (R37 §6, "Phi != 0 at all arrows used" in every `R37_logs/rule_*.log`).]

**D_5 ω_1** (`sh 37_batch_test.sh`, first part; logs `37_logs/rule_D5_w1.log` (49 s, 0.34 GB) and
`37_logs/struct_D5_w1.log` (8 s); both logs begin with the SHA-256 `71a41149…6a01` and the text of the prediction file):
* P37.1 **held**: (a) 19 620 / 19 620 pairs; (b) certificate found at all 16 326 pairs with `b > 0` (5020 through the
  operators, 2816 of them with `N` not diagonal); (c) 16 326 / 16 326; (d) values `1`: 34 378, `−1`: 6668, `0`: 7584;
  **(e) `R_rule(T,V)` = stored `R(T,V)` at all 19 620 pairs** (300 of them seen before the prediction, see above);
  (f) all 12 004 (I2) pairs have `b = 1`. Control (c1) detected at 15 548 / 15 548 pairs, (c2) at 5151 / 5151.
* P37.2 **held**: (a) 25 862 / 25 862 coordinates non-zero with the identity term in `D`; (b) orbit rule at 25 862 /
  25 862 (orbits of size 1, 2, 4, 8: 20 728, 3998, 880, 256); (c) `x = perm M` at all 25 476 coordinates without other
  extra Euler factors. (The 386 coordinates with a temporary merge — "other extra Euler factor" — are not covered by
  (c); there `perm M` is wrong, as in the finding cases; the orbit rule still holds.)

**sl_6 ω_2** (logs `37_logs/rule_A5_w2.log` (85 s, 0.39 GB), `37_logs/struct_A5_w2.log` (12 s)):
* P37.1 **held**: (a) 27 064 / 27 064; (b) all 22 114 pairs with `b > 0` (6460 through operators, 4016 with `N` not
  diagonal); (c) 22 114 / 22 114; (d) `1`: 47 154, `−1`: 9040, `0`: 11 600; **(e) 27 064 / 27 064**; (f) all 16 290 (I2)
  pairs have `b = 1`. Controls (c1) 20 176 / 20 176, (c2) 6348 / 6348 detected.
* P37.2 **held**: (a) 35 502 / 35 502; (b) 35 502 / 35 502; (c) 35 082 / 35 082.

**sl_6 ω_3, whole pairs** (log `37_logs/rule_A5_w3.log`, 282 s, 0.57 GB; 22 636 pairs with a complement skipped):
* P37.1 **held**: (a) 56 028 / 56 028; (b) all 43 096 pairs with `b > 0` (18 878 through operators, 7588 with `N` not
  diagonal); (c) 43 096 / 43 096; (d) `1`: 92 268, `−1`: 20 916, `0`: 30 168; **(e) `R_rule` = stored `R` at all 56 028
  whole pairs**, among them the shapes (F) `k = 2` (88 pairs) and (Z) `k = 2` (160) that do not occur in the all-whole
  cases, (P) `k = 4, 5` and (C) `k = 6`. Controls (c1) 36 780 / 36 780, (c2) 10 324 / 10 324 detected.
* P37.2 (log `37_logs/struct_A5_w3.log`, 32 s): (a) **held**, 61 110 / 61 110 (all 27 986 (I2) pairs have `b = 1`);
  **(b) FAILED at 1248 of 61 110 coordinates**: there the excursion pairs are **not disjoint** (a strand of a run of
  length 3 separated from both partners; Mackey sums of 3, 6, 12 terms occur, which a group `(ℤ/2)^m` cannot produce),
  e.g. `T = 0` (`W3 W3 1 2 2 3 3 3 4 4 5`) `→ U = 7` (`W3 W3 1 2 3 3 2 4 4 3 5`) `→ V = 2`, `x = +1`. At the 59 862
  coordinates with disjoint pairs the orbit rule held. (c) **held** where it applies (no temporary merge, disjoint
  pairs): 58 378 / 58 378. All coordinates, including the 1248, are `±1`. So P37.2(b) is false as formulated
  (disjointness was part of it); a corrected form, found after the outcome, is in §4 (post hoc, not blind).

**D_5 ω_5, whole pairs** (first run cut by the restart at pair 2000, log `37_logs/rule_D5_w5_cut_by_restart.log`, no
outcome printed; rerun `sh 37_batch_test_D5w5.sh` 13:17:40, log `37_logs/rule_D5_w5.log`, 1055 s, 0.77 GB; 23 294 pairs
with a complement skipped):
* P37.1 **held**: (a) 113 296 / 113 296; (b) all 80 282 pairs with `b > 0` (35 932 through operators, 14 994 with `N`
  not diagonal); (c) 80 282 / 80 282; (d) `1`: 173 668, `−1`: 45 806, `0`: 65 220; **(e) `R_rule` = stored `R` at all
  113 296 whole pairs**, including the four (F) blocks with `k = 3` (new in D_5 ω_5), (Z) `k = 2` (500), (C) up to
  `k = 6`. Controls (c1) 71 650 / 71 650, (c2) 21 620 / 21 620 detected. Since `λ = 1` had been checked at D_5 ω_5 only on
  samples (32, R32), this is also evidence for it at the 19 384 whole arrows: the products `λ_{TU}λ_{UV}` are
  consistent with the stored relations at every whole pair (vertex rescalings and a common scalar are invisible).
* P37.2 (log `37_logs/struct_D5_w5.log`, 58 s): (a) **held**, 115 738 / 115 738 (all 53 312 (I2) pairs have `b = 1`);
  **(b) FAILED at 3744 of 115 738 coordinates** (non-disjoint excursion pairs, runs of length 3; Mackey sums of 3, 6,
  12, 24 terms); held at the other 111 994; (c) **held** where it applies: 107 980 / 107 980. All coordinates `±1`.
* Post hoc (not blind): the generalised orbit rule of §4 holds at all 115 738 coordinates (`37_logs/orbit2_D5_w5.log`;
  orbits of size 1, 2, 3, 4, 6, 8, 12, 16, 24); shapes (`37_logs/shapes_D5_w5.log`): at most one inversion-free `δ = 2`
  coset everywhere (Lemma 37.6); in every (C) block containing `D_0` it is met by exactly 2 paths (13 868 blocks); the
  four (F) blocks with `k = 3` contain `D_0`, met by one path, plus two exchange cosets. [after R37, R14: omitted here
  before — **1218 (C) blocks do not contain `D_0`**, 32 of them with no inversion move at all (same log; confirmed by the
  referee, R37 §6); see §5.]

**Outcome summary of P37.1 and P37.2.** P37.1 (a)–(e) **held in all four test cases** — the local rule reproduces the
stored `R(T,V)` with signs at 19 620 + 27 064 + 56 028 + 113 296 = **216 008 pairs** (300 of D_5 ω_1 not blind), and with
the 7286 pairs of the finding cases at every whole pair of the seven stored cases; (f) held, but turned out to be a
theorem (Lemma 37.6). [after R37, R6: of the 216 008 test pairs, **144 154** (15 548 + 20 176 + 36 780 + 71 650, the
pairs of control (c1)) have a stored `R` that is neither 0 nor everything and test ratios and signs; the other 71 854
(shape Z, `k = 1`, or F) test only `b` resp. `rank X = k`. With the finding cases (5354 of 7286): **149 508** of 223 294
pairs test signs, **73 786** do not (R37 §4 (ii)). Also (R37 §4 (i)): the content of P37.1 was largely forced before the
tests — (a) and (f) are theorems (Lemma 37.0, 37.6), (b) at (I2) pairs is a theorem, (c) follows from Prop. 37.2(a)
once (b) holds; the real predictions were (b) at pairs with exchange cosets, (d) and (e).] P37.2 (a) and (c) held in all four; **(b) held on D_5 ω_1 and sl_6 ω_2 and FAILED on sl_6 ω_3 and
D_5 ω_5** (non-disjoint excursion pairs from runs of length 3), where the generalised form of §4 (found after the
outcome) holds.

**P37.3, sl_6 ω_3, all pairs with a complement type** (a 20-pair debug sample was run at about 13:10, after the
prediction, all 20 consistent — console, data `37_data/compl_A5_w3_sample.json.gz`; full run `sh 37_batch_compl.sh`,
log `37_logs/compl_A5_w3.log`, 586 s, 0.47 GB, beginning with the SHA-256 `861c57ae…0803` and the text of the
prediction file):
* (a) **held**: the certificate `rank = [q^2]C′_{TV}` holds at all 22 636 pairs (4654 with `b = 0`) [after R37, R9: at
  the 4654 pairs with `b = 0` nothing was computed — `37_compl.py` sets the kernel to "everything" from `[q^2]C′ = 0`
  (log line "mode b=0: 4654"); (a) and (b) were tested on elements at the other **17 982** pairs only ("mode delta<=2
  keys: 17982"). The referee computed the 2-path operators at the 67 `b = 0` pairs of its 400-pair sample: all zero];
* (b) **held**: the kernel equals the stored `R(T,V)` (signs included) at **all 22 636 pairs** — by kind (corners
  W/C, middles): CC with a complement middle 60, CC 980, CW 728 + 5759, WC 728 + 5759, WW with a complement middle
  8622;
* (c) **held, stronger**: the components at the `δ ≤ 2` cosets of the source states sufficed at every one of the 17 982
  pairs with `b > 0` (no fall-back to all components).
* Control (c1) (one 2-path negated): detected at 16 584 / 16 584 pairs.
With the whole pairs, **all 78 664 off-diagonal pairs of sl_6 ω_3 are reproduced by ~~local computations~~** [after R37,
R9: **computations pair by pair, given 35's elements and `C′`** — inputs listed in §6 after the outcome; 4654 of the
22 636 complement pairs (`b = 0`) were not computed], the
complement idempotents and arrows being 35's formula and Rule SHORT (computed by 35, not proved; Rule SHORT's scalar 1
computed by 35 at all 2246 complement arrows).

## 8. Status

*(kept current; final at hand-back)*

**Proved** (standing facts: 01 Def. A.2 — the polynomial representation, right action; 26 Lemmas 26.2, 26.4; 32
Lemmas 32.B, 32.C, Prop. 32.4(a); 35 Lemma 35.1; hypotheses named in §1: (Pos) for Lemma 37.0 and everything using
`b = dim B_2`; (F5), (Φ≠0) for Cor. 37.3; (λ) only to pass from the Φ normalisation to the canonical one)
[after R37, R1: **and (detN) `det N ≠ 0` at the pair for Cor. 37.3** — proved only when `Δ_2 ⊆ {D_0}` (`b ≤ 1`),
otherwise an exact per-pair computed certificate; (Pos) can be replaced at each pair by the finite check `min δ ≥ 1`;
see Theorem 37.3′ for the hypotheses (H-a)–(H-d) with their status]:
* Lemma 37.0: for whole `T ≠ V`, `dim B_2(T,V) = [q^2]C′_{TV} = #{δ = 2 cosets s_T → s_V}`, all `δ ≥ 1`.
* Lemma 37.1 (from 35 Lemma 35.1): push–pulls of inversion-free cosets are non-zero, supported on their coset, with
  explicit component `c_D(Ψ_D) = r^{f}A_d/e_K`.
* **Prop. 37.2**: if `det N ≠ 0` the `Ψ_D` (`δ(D) = 2`) are a basis of `B_2(T,V)` and the coordinates of any element
  are constants computed at one point; under (I2) `N` is diagonal and invertible (no certificate needed).
  [after R37, R1/R2: under (I2) `Δ_2 ⊆ {D_0}` and `b ≤ 1` (Lemma 37.6), so "no certificate needed" covers only the
  `1 × 1` case `Δ_2 = {D_0}`; every pair with `b ≥ 2` and every `b = 1` pair whose coset has an inversion needs the
  computed certificate `det N(p) ≠ 0` (54 166 of the 223 294 whole pairs, table after Theorem 37.3′).]
* **Cor. 37.3** (the local rule): `R(T,V)` = left kernel of the coordinate matrix of the 2-paths (Φ normalisation).
  [after R37, R1: in the conditional form of Theorem 37.3′ — hypotheses (H-a) `min δ ≥ 1`, (H-b) (F5) at the arrows
  used, (H-c) `Φ ≠ 0` at the arrows used, **(H-d) `det N ≠ 0`**; (λ) only for the comparison with the stored relations.]
* Lemma 37.4 (orientation of common Euler factors); the permanent formula for iterated divided differences over
  disjoint pairs (§4).
* **Lemma 37.6**: the colour-increasing bijection `d_0` is the unique inversion-free run-minimal representative; so at
  most one inversion-free `δ = 2` coset, (I2) ⇒ `b ≤ 1`, and every inversion-free 2-path's identity term lies in
  `D_0`. Shape (Z) ⟸ `b = 0`.

**Computed** (exact over `ℚ`, parameters 1; scripts and logs at each statement):
* the rule equals the stored `R(T,V)` (signs included, canonical normalisation, using (λ)) at every pair of sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2 (finding), D_5 ω_1, sl_6 ω_2 (blind, P37.1), every whole pair of sl_6 ω_3 and D_5 ω_5 (blind) —
  [after R37, R11: verifiably blind against commit `1b93cae` only for D_5 ω_5 (and P37.3); for D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3 blind by the logs' internal hash headers and the author's word (§Predictions, note after P37.3)]
  223 294 pairs, no exception; `det N(p) ≠ 0` at every whole pair (certificate); every coordinate in `{0, ±1}`
  [after R37, R4: at parameters 1, in the normalisation of §1; with parameters kept `0` or a signed Laurent monomial —
  computed by the referee, R37 §2.3] [after R37, R6: of the 223 294 pairs, **149 508** have a stored `R(T,V)` that is
  neither 0 nor everything — only there does the comparison test ratios and signs (they are the pairs of control (c1):
  260 + 2360 + 2734 + 15 548 + 20 176 + 36 780 + 71 650); at the other **73 786** (shape Z, `k = 1`, or shape F) it
  tests only `b` resp. `rank X = k`, and "signs included" is empty there];
* **all 22 636 complement pairs of sl_6 ω_3** with 35's elements and the rank certificate (blind, P37.3), the `δ ≤ 2`
  components always sufficing; [after R37, R9: pair by pair **given 35's elements and `C′`** (35's idempotent cache,
  35's Rule SHORT table with `κ = 1` asserted, 34's `[q^2]C′`); the 4654 pairs with `b = 0` were not computed, so
  elements were tested at 17 982 pairs; not "local" without these qualifications (§6)]
* the exact operator identity `Φ_{TU}Φ_{UV} = Σ x_D(U)Ψ_D` at every 2-path of the finding cases (`t_coord.py`,
  console);
* the structure of §§4–5: coordinates non-zero at (I2) pairs; the orbit rule with disjoint excursion pairs (blind on
  D_5 ω_1, sl_6 ω_2; failed as formulated on sl_6 ω_3) and its generalisation to `S_{K_D}`-orbits (post hoc, all
  cases); the excursion sign rule (blind on D_5 ω_1, sl_6 ω_2, sl_6 ω_3 where it applies); the (C)/(F) patterns
  [after R37, R14: with the corrected exceptions of §5 — (C) blocks without `D_0`: 16 / 16 / 416 / 1218 in D_5 ω_1 /
  sl_6 ω_2 / sl_6 ω_3 / D_5 ω_5, 32 of the last without any inversion move];
* squares: no excursion on either path ⇒ the square commutes (Φ normalisation; sl_6 ω_3, 13 780 / 13 780); R31's
  stored minimal SQ− witnesses consist entirely of squares at pairs with a complement type.
* cost: D_5 ω_5's whole pairs in 1052 s / 0.77 GB; D_6 ω_6 counts in §7 (9.54·10^6 pairs, 75 % with a complement type).

**Conjectural / not proved:** the shape rule (Conj. 31.3) — reduced in §5 to (a) non-vanishing and value `±1` of the
`D_0`-coordinates, (b) the exchange cosets and the paths meeting them, (c) the count; the orbit rule; triangularity /
invertibility of `N` at pairs with exchange cosets (computed at every pair); `λ = 1`; `Φ ≠ 0` and word-independence at
inversion arrows (32, R32); positivity is a theorem only modulo 30's literature. [after R37: (R14) the reduction also
needs (d), the (C) blocks without `D_0` (1634 in the triple-colour cases, §5); (R1) invertibility of `N` — the
hypothesis (H-d) of Theorem 37.3′ — is proved only when `Δ_2 ⊆ {D_0}` and is a per-pair certificate elsewhere (54 166
of 223 294 whole pairs); (R4) the values `±1` are at parameters 1 in this normalisation.]

**Failed:** P37.2(b) as formulated (disjoint excursion pairs) — false on sl_6 ω_3 at 1248 of 61 110 and on D_5 ω_5 at
3744 of 115 738 coordinates (runs of length 3; the generalised orbit rule, found after the outcome, holds there); P37.2(c)'s permanent formula is wrong when the identity term has a temporary merge (known from the finding
cases and excluded from (c) in the prediction). No closed invariant explaining the failure of SQ−/CIR+ was found.

**Not checked / not done:** complement pairs of D_5 ω_5 (no arrow table for its 1970 complement arrows — 35's P35.4 run
was not finished; not attempted here); parameters kept (all runs at parameters 1; the Laurent factorisation of
R31 §1.1 transports the relations to any non-zero parameter point); a proof of the orbit rule or of the non-vanishing;
the diagonal relations (not this front: Rule 32.8, 35's certificate); D_6 ω_6 beyond counting; a referee.
[after R37: refereed — `R37_referee.md`; "a referee" no longer applies. Parameters kept: now **computed by the referee**
at every pair of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and 1000 of D_5 ω_1 (below). Still not done: complement pairs of D_5 ω_5
(not run by the referee either); the D_5 ω_5 whole pairs with `b ≤ 1` beyond 37's own run and the referee's sample (of
these, the 11 880 `b = 1` pairs whose coset has an inversion rest on a computed certificate; the referee's sample covers
237 of them); the 22 236 complement pairs of sl_6 ω_3 outside the referee's sample; a proof of the orbit rule, of the
non-vanishing, of (H-d) at `b ≥ 2`; item (d) of §5; a timing of D_6 ω_6 pairs (R10).]

**[after R37] Confirmed independently by the referee** (`R37_referee.md` §0, §§1–2, §6; own code `checks/R37_lib.py`,
`R37_rule.py`, `R37_klrw.py`, `R37_compl.py`, `R37_cost.py`; nothing imported from `37_*` or `35_*`; representation
`R32_lib.Rep`, shared with 37, but the element-level check goes through klrw directly; numbers checked by the fixer
against the last lines of the logs named):
* **The proofs**, line by line: Lemma 37.0 (with the sharper remark that `min δ ≥ 1`, checkable on cosets, can replace
  (Pos) at each pair); Lemma 37.1 (a), (b) ((c) correct but vacuous, R3); Prop. 37.2(a) (and that `det N(p) ≠ 0` at one
  exact point is a certificate in the exact sense; faithfulness not needed); Prop. 37.2(b) (correct, but only the case
  `b ≤ 1`, R2); Cor. 37.3 (gives `R(T,V)` **exactly**, with (detN) among the hypotheses, R1); Lemma 37.4; the permanent
  formula; Lemma 37.6; §5 "Proved" (i)–(iii) ((iii) as a conditional on the orbit rule); the certificate argument of §6
  (R37 §§1.1–1.7).
* **Lemma 37.6 and the coset machinery by brute force** over all bijections (`R37_logs/validate_*.log`): coset sets,
  `δ` and "exactly one inversion-free coset, = `d_0`" at every pair `T ≠ V` joined by 2-paths and every arrow of
  sl_4 ω_2 (560), D_4 ω_1 (4038), sl_5 ω_2 (4942) and at 3000 random ones each of D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5.
* **The rule = stored `R(T,V)`, signs included**, with independent code, at **every** whole pair of sl_4 ω_2, D_4 ω_1,
  sl_5 ω_2, D_5 ω_1, sl_6 ω_2 and sl_6 ω_3 (380 + 3090 + 3816 + 19 620 + 27 064 + 56 028 = **109 998** pairs; logs
  `rule_{A3_w2_p1,D4_w1_p1,A4_w2_p1,D5_w1_all,A5_w2_all,A5_w3_all}.log`), at **all 15 090 D_5 ω_5 pairs with `b ≥ 2`**
  (`rule_D5_w5_b2.log`) and at a random 2004 D_5 ω_5 pairs (`rule_D5_w5_s2000.log`; 16 830 distinct D_5 ω_5 pairs in
  all). The coordinate matrices `X` equal 37's stored ones up to the order of the `δ = 2` cosets at every pair compared
  (`cmpX.log`: 328 / 2590 / 3152 / 16 326 / 22 114 / 43 096 pairs with `b > 0`, and 1452 + 15 090 of D_5 ω_5); the
  coordinate counts and shapes are identical to 37's logs. In every run: `min δ ≥ 1`, one `δ = 1` coset per move,
  `Φ ≠ 0` at every arrow used, `Ψ_D ≠ 0`, `det N(p) ≠ 0`, `rank X = b`, the operator identity consistent on **all**
  components, all 2-path operators zero at `b = 0`; no failing pair, no pair violating a hypothesis, no negative control
  undetected.
* **The exact operator identity** `Φ_{TU}Φ_{UV} = Σ x_D(U)Ψ_D` at the level of operators at every pair run, and **as an
  identity of elements of `A` (klrw products)** at 2228 sampled 2-paths in six cases, exactly over the Laurent ring with
  parameters kept in sl_4 ω_2 and D_4 ω_1 (R37 §2.2, §2.2′; `R37_logs/klrw_*.log`).
* The (C)-block statistics of §5 where they are right ((I2) pairs: `b = 1`, no zero coordinate; `D_0`, when present in
  a (C) block, met by exactly 2 paths) and the corrected exceptions (R37 §6, `patterns.log`).
* **P37.3 on a sample of 400** of the 22 636 complement pairs of sl_6 ω_3 (≥ 26 of each of the seven kinds), with the
  stored idempotents and an independent Rule SHORT (R37 §3, `compl_A5_w3_400.log`; details in §6).
* The counts of §7 (all of them) and the assumed type order of the arrow file (`R37_logs/cost.log`).
* The blindness records (git, file times, log headers, the 300-pair profile) as classified in §Predictions (R11).
*With my data only (not re-derived by the referee):* Observation 37.5 (orbit rule, excursion sign rule), the generalised
orbit rule, the square statistics (13 780 commuting squares), the (C)/(F) statistics beyond `patterns.log`, the remaining
22 236 complement pairs; the D_5 ω_5 whole pairs with `b ≤ 1` outside the referee's sample.

**[after R37] Computed by the referee, not by me** (reported here, not re-derived; scripts `checks/R37_*.py`, logs
`checks/R37_logs/`, data `checks/R37_data/`; numbers checked by the fixer against the last lines of the logs, or counted
on the data files where the logs do not print them):
* **Parameters kept** (R37 §2.3, §2.1′; `rule_{A3_w2,D4_w1}_params.log`, `rule_{A4_w2_params,D5_w1_params_s1000}_dedup_summary.log`):
  at every pair of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and 1000 random pairs of D_5 ω_1 every coordinate is constant in `y` and
  is `0` or a signed Laurent monomial (8 / 21 / 27 / 39 distinct values; the bare constant `−1` never occurs), and the
  rule's relation space equals the relation space computed from klrw products **with parameters kept** (R26b) at all
  380 + 3090 + 3816 + 1000 pairs. §§0, 3, 4, Outcomes (R4).
* **Element-level identity** through klrw (R37 §2.2, §2.2′): 2228 sampled 2-paths in six cases (60 + 80 + 4 × 40 and
  328 + 400 + 4 × 300), all hold; controls ("`x_D` negated", "`ψ_{w^V}` omitted", "wrong coset") detected wherever not
  vacuous.
* **P37.3 sample** (R37 §3; `compl_A5_w3_400.log`): 400 / 400 pairs hold; operators zero at the 67 `b = 0` pairs; Rule
  SHORT (re-implemented from 35 §5.1) gives `κ = 1` at 757 complement-end arrows; 35's cached idempotents = stored
  `g_json` at 112 of 112 complement types met. §6 (R9).
* **D_6 ω_6, share of inversion pairs** (R37 §5.1; `cost.log`, 2000 random whole pairs, cosets only): 524 of the 1303
  pairs with `b ≥ 1` (40 %) need operators; `b` up to 10. §7 (R10).
* **D_6 ω_6 shape-count side result** (R37 §5.1, beyond 37's scope; `checks/R37_shape_d6.py`,
  `R37_logs/shape_d6_s20000.log`, cosets and arrow file only, no element): at 20 000 random whole pairs of D_6 ω_6,
  `min δ ≥ 1` everywhere, and `b = #{δ = 2}` satisfies `b ≤ k` and `b ∈ {0, 1, k−1, k}` at every pair (Z 6995, P 10 980,
  C 1915, F 110; one inversion-free `δ = 2` coset at 10 003 pairs, none at 9997). Since `b = dim B_2(T,V)` (Lemma 37.0,
  given `min δ ≥ 1`) and `k` comes from the arrow file, this is a products-free test of the counting part of
  Conjecture 31.3 (and of `b ≤ k`) in a case where no relation has ever been computed. A full count (`--all`) was not
  run (estimated ≈ 50 min).
* **Consequence of Lemma 37.6 for front 35** (R37 §1.2, §6): 35 Lemma 35.1(d), the basis clause of 35 Prop. 35.4(b) and
  hypothesis (H3) of 35 Thm 35.2(b) are non-vacuous only when the relevant set of cosets has one element. (For R35; not
  acted on here.)

**[after R37] Withdrawn or corrected after R37** (the original wording is kept in place, struck through or marked):
"proved (given positivity) whenever these cosets have no same-colour inversion, and certified … otherwise" (§0; the
certificate-free case is `Δ_2 = {D_0}`, `b ≤ 1`; (detN) added to the hypotheses, R1); Prop. 37.2(b) read as a
substantial proved case (R2); Remark (2) after Prop. 37.2, "Under (I2) this proves for `T ≠ V` what 32 could only
certify type by type for `T = V` (P32.2)" (**withdrawn**: trivial under (I2), a per-pair certificate at `b ≥ 2` as in 32,
nothing for `T = V` — it does not prove P32.2, R2); Lemma 37.1(c) (vacuous, R3); "every coordinate is `0` or `±1`" without
"at parameters 1, in this normalisation" (R4); "the sign of a square is therefore a product of 2-path quantities, not of
arrow quantities" and its two variants in §4 (withdrawn as stated; now "given by 2-path quantities; the coboundary
question is not decided", R5); "223 294 pairs, signs included" without saying that 73 786 of them test no sign (R6);
"356" (→ 304) and "1–40 CPU-hours" (→ ≈ 11–110) (R7); "no `C′` at whole pairs", "no KLRW product" and the comparison
with 34's 4.2 h without qualification (R8); "all 78 664 off-diagonal pairs of sl_6 ω_3 are obtained locally" / "by local
computations" and "built from the states" for the complement elements (now "pair by pair, given 35's elements and `C′`";
4654 `b = 0` pairs not computed, R9); the factor 3–30 for D_6 ω_6 presented as an assumption rather than a guess (R10);
"blind" for D_5 ω_1, sl_6 ω_2, sl_6 ω_3 without saying that it rests on the logs' internal records (R11); the "Gysin
push-forward" sentence of §0 unmarked as post hoc, and "no excursion ⇒ +1", "one excursion ⇒ ±1" without "given the
orbit rule" (R12); control (c2) read as an orientation control (R13); the (C)-block exception sentence of §5
("16 + 16 + 16 blocks of D_4 ω_1, sl_5 ω_2, sl_6 ω_2 and 16 of D_5 ω_1"), "2552 / 2724", the summary "(C) = `D_0` met
by two paths plus exchange cosets" as a description of all (C) blocks, and the reduction (a)–(c) as complete (R14);
"(C) and (F) blocks are exactly the pairs with exchange cosets" (§0; found by the fixer).

**Rules.** Files written: only `proofs/37_offdiag_relations.md` (renamed from `37_local_relations.md` at the
coordinator's request, 13:17), `proofs/checks/37_*.py`, `37_*.sh`, `37_logs/`, `37_data/`, and `SCRATCH/37_parts/`. No
git command. Read-only use of other fronts' files: `R32_lib.py`, `35_lib.py` (imported), 35's idempotent cache
`SCRATCH/35_parts/G_A5_w3_p1.pkl` and arrow table `35_data/arrowrule_A5_w3.json`, R31's relation spaces and sign
witnesses, 34's Cartan data, the part files. Two light jobs of mine overlapped briefly twice (a scope count during the
finding batch at 13:06; the orbit/shape/witness analyses, < 0.4 GB, during the D_5 ω_5 rule run); never two heavy jobs.
The D_5 ω_1 profiling run before the predictions (300 pairs seen) is recorded in §Predictions.
[after R37: the revision edited only this file, with the Edit tool. No git command; no file created; no process started
in the background or stopped. The only things run were read-only checks of numbers (seconds, < 0.1 GB): `tail`/`grep`
of logs in `37_logs/` and `R37_logs/`, `shasum -a 256` of the two prediction files, and short `python3 -I` counts on the
referee's data files `R37_data/rule_*_params*.jsonl`, `rule_D5_w5_s2000.jsonl`, `rule_{D5_w1,A5_w2,A5_w3}_all.jsonl.gz`.]

## 9. Files

* Write-up: `proofs/37_offdiag_relations.md`.
* Scripts (`proofs/checks/`): `37_lib.py` (library: case loader, push–pull operators, faster substitution `Rep2`,
  double cosets, fast closed-formula evaluator `FastMove`), `37_rule.py` (the rule at whole pairs + comparison +
  controls), `37_fastcheck.py` (validation of the fast evaluator, `Rep2`, `gdiv` against `R32_lib` / stored `g`),
  `37_struct.py` (Mackey / orbit / excursion structure, P37.2), `37_orbit2.py` (generalised orbit rule, post hoc),
  `37_shapes.py` (shape patterns), `37_witness.py` (squares by mechanism; R31's SQ− witnesses), `37_compl.py` (complement
  pairs, P37.3), `37_scope.py`, `37_cost.py` (counts); batches `37_batch_finding.sh`, `37_batch_test.sh`,
  `37_batch_test_D5w5.sh`, `37_batch_compl.sh`.
* Predictions: `37_data/pred_P37_1.txt`, `37_data/pred_P37_3.txt`.
* Data: `37_data/rule_CASE.json.gz` (coordinate matrices `X` per whole pair), `37_data/compl_A5_w3*.json.gz`;
  `37_data/dev_A3_w2.json.gz` is the output of the first code test of `37_rule.py` (superseded by `rule_A3_w2`).
* Logs: `37_logs/` (first-round finding logs with mixed code versions in `37_logs/superseded/`; the D_5 ω_5 run cut by the
  restart in `37_logs/rule_D5_w5_cut_by_restart.log`; some logs contain two runs because the watchdog appends — the last
  block is the one quoted).
* Scratch (exploration, console only, not relied on except where named): `SCRATCH/37_parts/t_*.py`, `*.out`.
* [after R37] Referee: report `proofs/R37_referee.md`; scripts `checks/R37_{lib,validate,rule,klrw,compl,cost,shape_d6,
  cmpX,patterns}.py` and batches `R37_batch*.sh`; logs `checks/R37_logs/`; data `checks/R37_data/` (large runs
  gzip-compressed). Results marked "computed by the referee" above come from these files.
