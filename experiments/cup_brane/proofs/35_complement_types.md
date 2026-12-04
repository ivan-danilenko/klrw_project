# 35. Complement types: explicit idempotents and degree-1 maps

> **[after R35, R38] Correction of record.** (1) **Hypothesis (H3) of Theorem 35.2 FAILS at every complement summand**
> (53 of 53 in `sl_6 ω_3`, 38 of 38 in `D_5 ω_5`; structurally, by 37 Lemma 37.6: a pair of states has exactly one
> inversion-free double coset, `D_0`) — the first version said in §0 and §3.1 that it held or was checked (R35 E1).
> In the first version the non-vanishing of the two sandwiches at complement summands was therefore a **computed
> input** (it held everywhere). (2) **After R38** (38 Prop. 38.7, Cor. 38.7′, confirmed in R38 §0, §2): the
> hypotheses `ncc = 0` of Thm 35.2(b) and Prop. 35.4(b) are dropped, and (H3) is dropped from Thm 35.2 **except for the
> closed Gysin formula of `λ_V` in 35.2(a)**, which still needs `ncc(d_V) = 0`. At complement summands this makes the
> *existence* of non-zero sandwiches among the push–pulls, and `λ_V ≠ 0` for every pair of non-zero sandwiches, a theorem;
> that the *particular* coset chosen (the first one in the order of `35_lib.cosets_upto`) gives a non-zero sandwich is
> still computed (except when there is a single `δ = 0` coset): §2′, Lemma 35.2″ [proved here after R38; **refereed by
> R35b: correct as stated** — after R35b; until then tagged "not refereed"].
> (3) Lemma 35.1(d) is correct but **vacuous**; Prop. 35.4(b) was empty beyond a single coset and (c) "such `D` exist"
> was proved only at 576 / 2246 and 794 / 1970 arrows (R35 E2) — after R38 both hold at every arrow (§2′). (4) **The blind
> test at `D_5 ω_5` held in full** (P35.1–P35.6; P35.4–P35.6 completed by the referee, R35 §4; Predictions section).
> (5) "Identity components suffice" (P32.2) is **false in general** (fails at an `E_7 ω_7` whole type, R38 §3.10); the
> diagonal-rule results of §6 are per-type certificates and do not depend on it (§6, after Certificate 35.6). (6) **[after
> R35b]** The referee report `R35b_referee.md` on the after-R38 parts (§2′) finds **no mathematical error**: Lemma 35.2″,
> Theorem 35.2′, the consequences for §3.2, Prop. 35.4′ (c′) and the remark after Lemma 35.1 are **correct as stated**,
> under exactly their hypotheses; R35b's own exact klrw test at 7 + 10 complement summands found that every non-zero
> splitting pair gives the same `ε_V` as an algebra element, and the stored `g_U`. Corrected wording: the tag of Theorem
> 35.2′ overstated R38's refereeing of (b′) (it rests on Lemma 35.2″); the scalar `λ_V` at a complement summand **depends on
> the chosen pair** (only `ε_V` does not), so the values of `λ_V` quoted at complement summands are those of the pair the
> code chose; without multiplicity one the lemma's parts (i), (iii) are false, not just unproved. Entered from R35b (its
> proofs): a criterion for the zero pattern of the sandwiches from products of two push–pulls, and what survives without
> (H1)/(H2′) ((H2′) can be weakened to "every coset `x → s_V` has `δ ≥ −1`") — §2′. Every changed passage is marked
> "[after R35]", "[after R38]" or "[after R35b]"; weakened or withdrawn statements stay on record.

## RESUME NOTES (keep current)

### CURRENT STATE [after R35b] (`date`: 2026-12-04 00:14 PST — revision FINISHED; nothing of the fixer is running)

* **Revision of 35 after the referee report `R35b_referee.md`** (on the after-R38 parts: §2′ — Theorem 35.2′, Lemma
  35.2″, the consequences for §3.2, check (vi), the `D_0` statements, Prop. 35.4′ (c′) — and the Remark after Lemma 35.1).
  Started 00:06 PST, finished 00:14 PST (by `date`). **All nine repair items of R35b §6 applied**, including the two
  optional strengthenings (items 8, 9: entered as "[proved by R35b; entered by the fixer]"), plus a note on the scope at
  `D_6 ω_6` (multiplicities, shifts; §2′); none declined, no disagreement (REVISION NOTES after R35b). Only this file
  edited, with the Edit tool; no computation, no new script, no git command.
* **State of §2′ after R35b:** no mathematical error; Lemma 35.2″, Theorem 35.2′ (a′), (b′), (c), the consequences for
  §3.2, Prop. 35.4′ (c′) and the remark after Lemma 35.1 are **refereed and correct as stated** (under (H1), (H2′), 30 Thm
  30.1(d′)). `ε_V` is canonical (independent of the pair, of `g_V`, of `s_V`); **`λ_V` at a complement summand depends on the
  pair** (the quoted values are the first pair's). Still computed: *which* `δ = 0` cosets have non-zero sandwiches (now
  decidable by R35b's criterion from products of two push–pulls, §2′), and that the first coset works (a theorem at
  0 + 12 summands, `= D_0` at 40 + 14, unexplained at 13 + 12). Not covered: multiplicity `≥ 2` (the matrix version
  `split_multi` is the correct one, never run) and shifts at `x` (Prop. 35.3 only); shifts only at `s_V` are covered with
  (H2′) weakened to "every coset `x → s_V` has `δ ≥ −1`" — §2′, "Without (H1)/(H2′)" and "Scope at `D_6 ω_6`".
* *To resume:* nothing pending for this file. Possible extensions named by R35b §7 (all summands in klrw; the criterion
  computed from the states by class coefficients) are not started.

### State after the revision for R35, R38 (history; `date`: 2026-12-03 20:26 PST — that revision finished)

* **Revision of 35 after the referee reports `R35_referee.md` (on this file) and `R38_referee.md` (on 38, whose
  Prop. 38.7 / Cor. 38.7′ change which hypotheses 35 needs).** Started 20:15 PST, finished 20:26 PST (by `date`). All
  nine repair items of R35 §6, E9, the referee blocks and the R38 consequences applied; none declined (REVISION NOTES).
  Only this file is edited, plus one small new check script of the fixer, `checks/35_sandwich_all.py`, with logs
  `checks/35_logs/sandwich_all_{A5_w3,D5_w5}.log` (188 s and 123 s, both "watchdog: exit 0"; §2′ (vi)). No git command.
  New in this revision and **not refereed**: Lemma 35.2″ and Prop. 35.4′ (c′) in §2′ (tagged), the remark after Lemma
  35.1, and the computed observation on `D_0`'s sandwich. [after R35b: all four since refereed by R35b — the first three
  correct as stated, the `D_0` observation correctly labelled "computed, not proved".]
* *To resume* (only if something must be redone): the check is one command each, from `experiments/cup_brane`:
  `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 2 --timeout 1800 --log proofs/checks/35_logs/sandwich_all_CASE.log -- sage -python proofs/checks/35_sandwich_all.py CASE`
  (`CASE` = `A5_w3`, `D5_w5`; needs the cache `<scratchpad>/35_parts/G_CASE_p1.pkl`, rebuilt by `35_idem.build_all`).
* What the referees established (details in the REVISION NOTES and in the marked passages): Theorem 35.2 is a theorem
  modulo 30 Thm 30.1(d′) and the computed decomposition (H1); at complement summands (H3) fails everywhere; after R38 the
  non-vanishing it was meant to give is a theorem for *some* coset in each direction (§2′); the blind test at `D_5 ω_5`
  held in full; the referee's own code confirmed the idempotents (117 + 76; in klrw 70 + 38), the scalars with parameters
  (382 + 291 whole summands), Rule SHORT at 135 + 60 arrows, the `D_6 ω_6` scalar (three words; klrw at 17 strands).
* The older state block below is kept as history (it describes the hand-back of the first version).

### State at the first hand-back (history)

**State at hand-back, 2026-12-03 about 02:50 PST. Nothing of mine is running** (I stopped my battery jobs at 02:46: the
machine was asleep most of the time since about 16:45 on 12-02 — about 10 s of CPU per 15 min of wall time — and the
watchdog's wall-clock timeouts would only have cut the runs again).
* Done and recorded: sl_6 ω_3 everything except §3.4 (decompositions; idempotents = stored, p1 with controls and with
  parameters; scalar Lemma 35.5; sl_3 model; arrows, Rule SHORT; leading states; 2-cycles C 117/117, W 150/150);
  D_6 ω_6 cover (§7); D_5 ω_5 blind: P35.1–P35.3 held, P35.4 consistent on 200 of 1970 arrows, P35.5 16/76 consistent,
  P35.6 not run.
* **To finish the D_5 ω_5 blind test** (prediction file `checks/35_data/pred_D5_w5.txt`, SHA-256
  `8819c9f075c2131736fc533effba57d1741d54e66e6b5e314887a1c0c4f6dc61`, unchanged): from `experiments/cup_brane`, on an
  awake machine, one at a time (the scratch copy `<scratchpad>/35_parts/run_D5b.sh` contains exactly these lines; it
  needs the formula-idempotent cache `<scratchpad>/35_parts/G_D5_w5_p1.pkl`, rebuilt automatically if missing):
  `python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 21600 --log proofs/checks/35_logs/arrows_D5_w5_p1.log -- python3 proofs/checks/35_blind.py proofs/checks/35_data/pred_D5_w5.txt -- sage -python proofs/checks/35_arrows.py D5_w5`
  (about 40 CPU-min), then `35_arrowrule.py D5_w5 proofs/checks/35_data/arrows_D5_w5_p1.json`, then
  `35_cycles.py D5_w5 --types C`, `35_cycles.py D5_w5 --types W --max 150`, `35_lead.py D5_w5` — each through
  `35_blind.py` with the same prediction file, under the watchdog.
* sl_6 ω_3 §3.4 (not run): `sage -python proofs/checks/35_arrows_ctl.py A5_w3 200`,
  `sage -python proofs/checks/35_idem.py A5_w3 --generic`, `sage -python proofs/checks/35_klrw.py A5_w3 12` (each under the
  watchdog, logs `35_logs/{arrows_ctl,idem_A5_w3_generic,klrw}_A5_w3.log`).
* Interrupted / superseded logs are kept with a note at their end (`*_v1_*`, `*_v2_*`, `*_stopped_*`, `*_killed_*`,
  `*_failed_*`).
* History: started 2026-12-02 about 12:15; read 26, 29, 30, 32, 33, R32; all predictions for D_5 ω_5 recorded at
  15:45:07 before any D_5 ω_5 run; interrupted by machine sleep from about 16:45; resumed 20:45 on the coordinator's
  message.
  [after R35: the "to finish the `D_5 ω_5` blind test" and "§3.4 (not run)" items above are superseded — the referee
  ran P35.4–P35.6 with these scripts and this prediction file (R35 §4) and the klrw element-level check with his own
  code (R35 §3.2); see the Predictions section and §3.4.]

## REVISION NOTES (after R35b)

*Fixer for the referee report `R35b_referee.md` (on §2′ of this file and the passages tagged after R38), started
2026-12-04 00:06 PST (by `date`). Every changed passage is marked "[after R35b]". Statements taken over from R35b's
proofs are tagged **[proved by R35b; entered by the fixer]** with the section of R35b (proof there, or summarised with a
pointer); nothing was added beyond what R35b proves. R35b's computations are labelled as the referee's and cited to its
logs; before quoting a count the fixer read the lines of the log named (`R35b_logs/cosets_{A5_w3,D5_w5}.log`,
`sandwich_{D5_w5,A5_w3}.log` — summary lines and the "(P)" lines; `R35_logs/idem_D5_w5_p1_ctl.log`,
`idem_D5_w5_p1_ctl_type1623_deg5.log` — the "first coset works" lines; all end "watchdog: exit 0"). Old tags and wording
are kept on record ("until then tagged …", "the first wording was …"). Status of each item of R35b §6:*

* **R35b-1** (tags) — **applied**: the box at the top (item (2); new item (6)); in §2′ the tags of Lemma 35.2″, "Consequences
  for §3.2" and Prop. 35.4′ (c′), and the tag of the Remark after Lemma 35.1, now read "refereed by R35b (§…): correct
  (as stated)", the old tag kept as "until then tagged …"; Theorem 35.2′'s header marked as overstating R38's part in (b′),
  which rests on Lemma 35.2″ (refereed by R35b, not R38); the sources paragraph of §2′; the old RESUME state block and the
  REVISION NOTES after R35, R38 (old tags kept, brackets added); the marker at Prop. 35.4 (c) in §5; §8.0. Also marked
  "correct (R35b §2.6)": the `D_6 ω_6` paragraph and "What R38's account does not cover".
* **R35b-2** (`K_0` free on the indecomposables) — **applied**: proof of Lemma 35.2″ (i), citing 40 §0′.3 and 30 Thm
  30.1(b) (both passages read by the fixer).
* **R35b-3** (`ε_V` independent also of `g_V` and `s_V`; `λ_{ij}` depends on the pair) — **applied**: Lemma 35.2″ (iii)
  (with R35b's example, checked in the log line "(P) U=1574 V=1573"), Theorem 35.2′ (c), "Consequences", §0 item 1, §3.2,
  §3.3, §8.0; also the P35.2 outcome (complement `λ` counts; not named in the item, same statement). *Precision by the
  fixer, not a disagreement:* "at parameters 1 only by a sign" (R35b §2.1, said of the `D_5 ω_5` example) — in the
  `sl_6 ω_3` log all `λ_{ij}` at the three two-sandwich summands have sign `+1` (lines "(P) U=1042 V=1040",
  "(P) U=1052 V=1050", "(P) U=1072 V=1070"), so the text says "at most by a sign".
* **R35b-4** (optional: shorter argument in (iv)) — **applied** as a marked note after the proof; the original argument is
  correct and kept.
* **R35b-5** (Prop. 35.4′: "(modulo positivity and (F5))") — **applied**: replaced by the inputs existence uses ((H1),
  (H2′) at `x`, `y`; `[q¹]C′ ≥ 1`), with the first wording kept; same in §5 and §8.0.
* **R35b-6** (Remark after Lemma 35.1: cite 40 Lemma 40.8(a)) — **applied** (R40 §5.1 read: "correct").
* **R35b-7** (first coset; check (vi)) — **applied**: both R35 logs cited (37 + 1); the split 0 + 12 / 40 + 14 / 13 + 12 as a
  table after "Consequences"; `d_0` the Bruhat minimum [proved by R35b §2.7; entered by the fixer], hence first in both
  orders; at (vi): it tests `λ_{ij} ≠ 0` for every pair but not the independence half of (iii), it uses 35's formula `g_V`,
  and the zero pattern does not depend on the unit parameter point [proved by R35b §3.2; entered by the fixer]; also R35b
  §3.1 (b) ("the first coset is not random").
* **R35b-8** (optional: the criterion of R35b §3.1) — **applied**: stated in §2′ after the `D_0` bullet, with a summary of
  the proof and the pointer to R35b §3.1, its scope (47 + 38 summands computable from the states; does not prove that the
  first coset works) and R35b's test (33 of 34 sides decided, all agreeing).
* **R35b-9** (optional: without (H1)/(H2′)) — **applied**: paragraph "Without (H1)/(H2′): multiplicity `≥ 2` and degree
  shifts" right after Lemma 35.2″ (five items, R35b §5; argued, not tested); with a separate "Scope at `D_6 ω_6`" note at
  the end of §2′ and pointers in §7 and §8.0.
* *Not a numbered item:* R35b's own test (R35b §4) recorded in §2′ ("Checked by R35b with independent code and exact klrw
  products") and §8.0; R35b's confirmation of `n = Σ_W c′_W` (53/53, 38/38) at (iv).
* **Not applied: none. Declined: none. Disagreements: none.**

## REVISION NOTES (after R35, R38)

*Fixer for the referee reports `R35_referee.md` (on this file) and `R38_referee.md` (on 38; its §2 lists consequences for
35), started 2026-12-03 20:15 PST. Every changed passage is marked "[after R35]" or "[after R38]". Results of the referees
are labelled as theirs and cited to the report (section) and its logs (`checks/R35_logs/`, `checks/R38_logs/`); before
quoting a number the fixer read the last lines of the log named (or, where the log does not print it, recounted it
read-only from the data file named). Statements that combine the two reports into something neither of them states are
proved in full and tagged **[proved here after R38; not refereed]** [after R35b: these tags now say "refereed by R35b"
with its verdict; see the REVISION NOTES after R35b]. Withdrawn or weakened statements are kept in place,
marked; nothing was deleted. Status of each item of the repair list R35 §6 (numbering of R35) and of the R38
consequences:*

* R35-1 ((H3) fails at complement summands, E1) — **applied**: box at the top; §0 item 1 (the sentence "26's source
  states satisfy the hypothesis" kept, marked false for (H3) at complement summands); §3.1 ("(H3) … checked in §3.2" kept,
  marked wrong, with the counts); §3.2 (both places, incl. "equality is forced once (H1)–(H3) hold"); Theorem 35.2's tag
  and (H3); Remark (3); §8.1 and §8.0. Checked by the fixer: `R35_logs/h3.log` (53 / 38 complement summands, "(H3)
  holds: False" at all; the distributions quoted in §3.1 and §3.6) and 35's own data `idem_A5_w3_p1_0_117_ctl.json`,
  `idem_D5_w5_p1_0_76_ctl.json` (`a_coset = b_coset = 0` at all 53 / 38). The contradiction between §0, §3.1 and §3.2 is
  removed by stating at each place that in the first version the non-vanishing was a computed input; item 2 below
  (R38) then says what of it is now a theorem.
* R35-2 (Theorem 35.2: (H2) completed, (b) with "non-zero sandwich", (H3) dropped for complement summands, E3) —
  **applied**: (H2′) clause in Theorem 35.2; (b) marked "weaker than stated" with the conditional form R35 asks for;
  proof of (b) marked; (H3) marked. After R38 the conditional form is superseded by Theorem 35.2′ (b′) in §2′ (both kept).
  Checked: the proof of (b) uses "both `m_x` and `m_{s_V}` have all summands in degree 0" — exactly (H2′); at a leading
  state with a shifted pair (§4) a `δ = −1` coset exists, so the clause is needed.
* R35-3 (Lemma 35.1(d) vacuous; Prop. 35.4(b), (c), counts, E2) — **applied**: Lemma 35.1(d) kept, marked vacuous with the
  reason; Prop. 35.4 tag, (b), (c) and the proof of (b) marked with the counts 576 / 2246 and 794 / 1970 proved, 1670 /
  1176 computed (1172 / 804 with two or more cosets, 498 / 372 with one coset that is not `D_0`) — read by the fixer in
  `R35_logs/d0.log`; the referee's exact-rank evidence for the spanning (53/53, 38/38 summands; 60/60, 60/60 arrows;
  `span_*_v2.log`) recorded in §3.6 and at (b). After R38: (b) and the existence in (c) hold at every arrow (Prop. 35.4′).
  *Addition by the fixer:* the intended content of (d) (independence of the push–pulls of any distinct cosets, no `ncc`
  hypothesis) is proved after Lemma 35.1 from 38 Lemma 38.1 by the triangularity argument of 38 Cor. 38.7′ — tagged
  [proved here after R38; not refereed in this form]; nothing below depends on it. [after R35b: refereed by R35b §2.5,
  correct; it is the independence half of 40 Lemma 40.8(a), refereed by R40 — cited there now.]
* R35-4 ("58 arrows where the shortest coset gives 0", E4) — **applied** (§5.1, marked paragraph after Rule SHORT; the
  old sentence kept). Verified by the fixer before writing: read-only recount on 35's `35_data/arrows_A5_w3_p1.json` —
  22 arrows (11 + 11) with every minimal coset zero, 36 (18 + 18) with a zero/non-zero tie at the minimum, no tie among
  the non-zero cosets; the referee's log `arrows_A5_w3_zero35_minus35_deg5.log` ("own shortest coset kappa ['0']" 22,
  "['0', '1']" 36); for `D_5 ω_5` on the referee's data file `arrows_D5_w5_p1.json`: 26 (13 + 13) + 12 (6 + 6).
* R35-5 (standing facts, E6) — **applied** (§1, new marked paragraph (S1)–(S3) and "what 'modulo positivity' hides";
  Remark (1) marked). The `Ψ`-invariance argument for (S1) is R35 §2.2's, written out; (S2) checked in `35_lib.Ops.gdiv`
  (raises `NotImplementedError` for runs longer than 3); (S3) cites the referee's self-test (`selftest.log`: 24 + 24
  tests) and the klrw equality.
* R35-6 (§0 wording, E5) — **applied** (§0 "Answer", marked paragraph; also "multiplicity-free", R35 §8.2 last bullet;
  §5 after Prop. 35.4). Counts 1172 / 804 from `d0.log`.
* R35-7 ("scalar 1" explanation an interpretation, E7) — **applied** (§5.1, marked paragraph): labelled an
  interpretation; pointer to 38 §2.2 (the canonical arrow, (P1)–(P3)) and R38 §5 (account accurate; "(P1)–(P3) ⇒ `λ = 1`"
  trivially proved), without re-explaining; 38 Prop. 38.9 (v) cited for the complement case.
* R35-8 (P35.4–P35.6 decided; §3.4's klrw sample; §7; λ with parameters) — **applied**: Predictions section, new block
  "Outcomes of P35.4–P35.6, completed by the referee" (predictions not edited; old partial bullets kept, marked
  superseded); §0 items 1–4 and "Where it fails or is open"; §3.4 (klrw done by the referee, 70/70 + 38/38; the 47 + 38 with
  a complement summand not built in klrw); §4.1; §5.1; §6.1; §7 (λ confirmed by three words; `ba = λg_t` in klrw); §3.3
  (λ with parameters). Every count read by the fixer from the last lines of the logs: `arrows_D5_w5_p1.log` (value sets
  1166 / 678 / 76 / 50; "all kappa proportional" 965 + 965 + 40; leading braid `κ = −1` 57 + 57 + 4), `arrowrule_D5_w5.log`
  ("measured kappa at the rule's coset = 1" 40 + 965 + 965), `lead_D5_w5.log` (76/76; 28 + 28 shifted slots; 15/15),
  `cycles_D5_w5_C.log` (76/76; (n1) 76, (n2) 0/24, (n3) 24), `cycles_D5_w5_W150.log` (150/150; (n1) 149, (n2) 61/134,
  (n3) 134); counts not printed by the logs (26 + 12, 480, 1176, 190, 126) recounted read-only from the referee's data
  file `<scratchpad>/R35_parts/mirror/checks/35_data/arrows_D5_w5_p1.json`.
* R35-9 (blind status, git facts, E8) — **applied** (Predictions section, marked paragraph after "Recorded"; §8.0). The
  git facts (`2da77b5` 16:39:42 first commit with the prediction file and already the outcomes of P35.1–P35.3; scripts
  in `e5b750b` 15:20:58) are the referee's (R35 §8.1); the fixer ran no git command.
* E9 (evidence for Rule SHORT; not a numbered repair item, but in R35 §5 and the brief) — **applied** (§0 item 2;
  §5.1 after "Negative control"; §8.0): decisive arrows 20 + 58 (`sl_6 ω_3`) and 126 + 38 (`D_5 ω_5`) — recounted by the
  fixer (20 arrows with a `κ = −1` coset, 10 + 10; 126 = 61 + 61 + 4); the referee's Rule LONG control.
* Referee blocks — **applied**: §3.5 "Confirmed independently by the referee" (own library; formula = stored 117 / 76;
  klrw 70 + 38; `λ` at 382 + 291 whole summands and the samples; Rule SHORT 135 + 60; `D_6 ω_6` three words and klrw at
  17 strands; leading states; 2-cycles; the proofs) and §3.6 "Computed by the referee, not by me" ((H3) counts, 37
  Lemma 37.6 on the data, spanning ranks, the blind runs, git facts), each with the section of R35 and the log; logs
  without a watchdog line marked (*).
* R38 §2 (iii), (iv) (what changes after R38) — **applied**: new §2′ — Theorem 35.2′ (as confirmed by R38, plus (H2′)),
  **Lemma 35.2″** [proved here after R38; not refereed] (the precise statement at complement summands: existence of
  non-zero sandwiches in each direction; perfect pairing, so *every* pair of non-zero sandwiches gives `λ ≠ 0` and the
  same `ε_V`; a single coset's sandwich is non-zero; nothing singles out a particular coset when there are several),
  consequences for §3.2, a computed check (`35_sandwich_all.py`: most `δ = 0` sandwiches vanish — exactly one non-zero
  per direction at 50 / 53 and 35 / 38 summands — so "the first coset works" is a non-trivial computed fact; `D_0`'s
  sandwich non-zero at 40 / 40 and 14 / 14), **Proposition 35.4′** ((b′) as confirmed by R38 §2 (iv); (c′) existence at every
  arrow [proved here after R38; not refereed in this combined form]), Remark (3) corrected (in place and in §2′), the
  `D_6 ω_6` consequence (`λ ≠ 0` proved, value computed; §0 item 4, §7). Markers at Theorem 35.2, (H3), (b), its proof,
  Remark (3), Lemma 35.1(d), Prop. 35.4, §3.1, §3.2, §7, §8.
  [after R35b: Lemma 35.2″, the consequences for §3.2 and Prop. 35.4′ (c′) are now refereed by R35b — correct as stated;
  the "as confirmed by R38" of Theorem 35.2′ overstated R38's part in (b′) — corrected in §2′.]
* R38 §2 (v), §3.10 ("identity components suffice" false in general) — **applied** (box at the top; §0 item 3; marked
  paragraph after Certificate 35.6 — what the certificate does and does not depend on; §6.1 two places; §8.0).
* Not applied: none. Declined: none. *Found by the fixer, not in R35 or R38:* (i) R38 §2 (iii), (iv) take "no `δ < 0`"
  for 35.2(b) "from positivity, as in 35" — that needs (H2′) (R35 E3), which R38 does not mention; (ii) neither report
  draws the consequence for Prop. 35.4(c)'s existence clause (R35 says it needs (b)'s spanning, R38 that (b) holds
  without `ncc = 0`) — combined in Prop. 35.4′ (c′); (iii) neither report addresses whether the *particular* cosets used
  by the computation give non-zero sandwiches — Lemma 35.2″ and the check (vi) answer it; (iv) the referee's logs
  `R35_logs/{d0,h3,d6,klrw_A5_w3,klrw_D5_w5,cmp_lambda,selftest}.log` have no watchdog line (R35 §7 mentions short jobs run
  beside the battery, not that they ran outside the watchdog); their outputs are complete.

## 0. Summary

**Answer.** Yes, in every case computed: the complement idempotents, and the degree-1 maps into and out of complement
types, have an explicit split–cross–merge form written from the states, exactly as for whole types. What is not read
off the states is (i) the decomposition of the chosen state's projective (an exact Gram-series computation), and (ii) in
a few places whether a push–pull element is non-zero.
[after R35, E5 (R35 §8.2) — **overstated; qualified**: "the same split–cross–merge form" is fair for the **shape** of the
elements (push–pulls, sandwiched by idempotents), **not** for what the states determine. For whole types (32) the arrow
is the unique `δ = 1` push–pull and the idempotent is `g_s`; for complements one needs in addition (i) the decomposition
of `P′_x` (Gram series over the stored families), (ii) a recursion through complement summands, (iii) at every complement
summand of the recursion (53 + 38) a choice of `δ = 0` cosets with non-zero sandwich, decided by computation, (iv) `λ_V`,
in closed form only for whole summands with an inversion-free move; the arrows need a computed choice among up to 10
`δ = 1` cosets (Rule SHORT, unproved) and the computed vanishing of sandwiches — at every arrow with two or more `δ = 1`
cosets (1172 of 2246 in `sl_6 ω_3`, 804 of 1970 in `D_5 ω_5`, R35 `d0.log`), not "in a few places". And everything here is
at **multiplicity-free** states (35.3: no two slots of one type in one degree) — all cases computed are of this kind.
After R38 the *existence* parts of (iii) and of the arrow choice are theorems (§2′); the *particular* choices remain
computed.]
1. **Idempotents — Theorem 35.2, proved modulo 30 Thm 30.1(d′) (positivity).** If a state `x` contains the type `T`
   once and every other summand `V` once, in degree 0, then
   `g_T = g_x − Σ_V Φ_{x→V}Φ_{V→x}/λ_V`, with `Φ` the push–pull elements `g ψ_d ψ_w g` of the unique `δ = 0` double cosets
   (times the idempotent `g_V` when `V` is itself a complement: a recursion, depth ≤ 3 in sl_6 ω_3), and `λ_V` the scalar
   of `Φ_{V→x}Φ_{x→V} = λ_V g_V`; for whole `V` and an inversion-free move `λ_V = r^{f}·π_*(E/e_K)`, a Gysin integral,
   which for a pure split is `r^{f_t} Σ_A Π(bigon coefficients)·π̃(monomial)` (Lemma 35.5). `g_T` is canonical (the unique
   primitive idempotent of `End(P′_x)_0 ≅ κ^{1+|S|}` with image `P′_T`), so it does not depend on any choice. 26's source
   states satisfy the hypothesis in both triple-colour cases (all other summands multiplicity one, degree 0; whole ones
   with a unique inversion-free `δ = 0` move).
   [after R35, E1 — **false as stated for (H3)**: (H3) holds at every whole summand (382 + 291; the `δ = 0` coset is
   `D_0`), but **fails at every complement summand, 53 of 53 and 38 of 38** (R35 §2.2, `R35_logs/h3.log`; structurally
   by 37 Lemma 37.6), so in the first version the non-vanishing of `Φ_Dg_V`, `g_VΦ_{D′}` there was a computed input (it
   held everywhere: the first coset in each direction, 53/53 and 38/38). Also "the unique `δ = 0` double cosets" above
   holds for whole summands only: a complement summand has 2–6 (`sl_6 ω_3`) resp. 1–5 (`D_5 ω_5`) `δ = 0` cosets, and one
   with non-zero sandwich is chosen in each direction (§3.2). [after R38: (H3) is no longer needed except for the closed
   formula of `λ_V`; at complement summands the existence of non-zero sandwiches is now a theorem, the choice of the
   first coset is still computed — §2′.]]
   **Computed: the formula equals the stored idempotents for all 117
   complements of sl_6 ω_3 and — blind — all 76 of D_5 ω_5, exactly, at parameters 1 and with all parameters kept**;
   every `λ_V` is a signed monomial in `r, t, u`, `±1` at parameters 1; negative controls (wrong scalar, omitted
   summand, wrong coset) detected 1076/1076 and 805/805. The sl_3 model `e_{121}` is reproduced exactly.
   [after R35: **confirmed independently by the referee** — own code, formula = stored at 117/117 and 76/76; **as klrw
   elements** (term by term in klrw's normal form, parameters kept) at the 70 + 38 complements whose source summands are
   all whole; `λ_V` with parameters = this file's at all 382 + 291 whole summands (R35 §§3.1–3.3; §3.5 below).]
   [after R35b (R35b §2.3, §4; repair 3): at a **complement** summand `λ_V` is not an invariant of `V` — it **depends on
   the chosen pair** of `δ = 0` cosets (`λ_{ij} = c_ic′_jλ_0`, Lemma 35.2″ (iii); at `D_5 ω_5`, `U = 1574`, `V = 1573`:
   `r_3t_{32}`, `−r_3³t_{32}t_{34}t_{35}`, `r_3⁵t_{32}t_{34}²t_{35}²` for the different pairs, exact in klrw), so "every
   `λ_V` … `±1` at parameters 1" means, at complement summands, the scalar of the pair the code chose (the first one).
   The idempotents do not depend on the pair.]
   *Leading states:* they differ from 26's source states in all 193 cases; they contain shifted pairs `P′_V⟨1⟩ ⊕
   P′_V⟨−1⟩` (8 types of sl_6 ω_3, 28 shifted summands at D_5 ω_5), never other multiplicities. Proposition 35.3
   (triangular version, proved) handles them; the needed maps are push–pull elements and, for a shifted pair, the
   push–pull of its unique `δ = −1` coset times one dot (computed). All 117 leading-state idempotents of sl_6 ω_3 built,
   idempotent and isomorphic to the stored types (D_5 ω_5: 16 of 76 before the run was cut, all fine). At the leading
   states the idempotent is explicit but not canonical.
   [after R35: `D_5 ω_5` **completed by the referee: 76 of 76 built, idempotent and isomorphic** (P35.5 held;
   `R35_logs/lead_D5_w5.log`).]
2. **Maps — Proposition 35.4 (proved): every map between `T` and a neighbour is `g_TΦ_Dg_U` up to a scalar, for
   any `δ = 1` coset `D` with non-zero sandwich; Rule SHORT (computed): the coset with non-zero sandwich and shortest
   braid gives the stored canonical arrow exactly, scalar 1, at all 2246 arrows with a complement end in sl_6 ω_3**;
   every other coset gives `0` or `±α`. So the `±1` normalisation of 31/R31 is the one these elements give (signs only
   between cosets). Not proved; the D_5 ω_5 blind test of it was cut by the machine sleeping: consistent (exact,
   `κ = 1`) on the first 200 of its 1970 arrows, the rest not run.
   [after R35: **the blind test was completed by the referee and held at all 1970 of 1970 arrows** (P35.4; no tie,
   `κ = 1`; Predictions section). E2: "(proved)" for Prop. 35.4 covered "such `D` exist" only at the 576 / 794 arrows
   with a single `δ = 1` coset that is `D_0`; [after R38] it is now proved at every arrow (§2′). E9: the evidence for Rule
   SHORT is narrower than "2246 of 2246" — at most arrows every non-zero coset gives `κ = 1`, so any choice works; the
   rule is **decisive** only at the arrows with a coset of `κ = −1` (where the choice matters) and those where a coset of
   minimal `ℓ(d) − N_d` gives 0 (where the zero test matters): **20 + 58 arrows in `sl_6 ω_3`, 126 + 38 in `D_5 ω_5`**;
   §5.1.]
3. **Diagonal relations.** With these maps and idempotents and no stored element, Rule 32.8 (`D(T)` = kernel of the
   identity components of the 2-cycles) holds, certified type by type (rank = `[q²]C′_{TT}`), at all 117 complement
   types of sl_6 ω_3 and at 150 random whole types with a complement neighbour (of 540); equal to R31's `D(T)` at all.
   D_5 ω_5: not decided (run pending).
   [after R35: `D_5 ω_5` **completed by the referee: certificate with identity components and kernel = R31's `D(T)` at
   76 of 76 complement types and 150 of 150 sampled whole types** (P35.6 held). [after R38: "identity components
   suffice" is **false in general** (an `E_7 ω_7` whole type, R38 §3.10); these results are per-type certificates and do
   not depend on it — §6, after Certificate 35.6.]]
4. **Threshold.** The idempotent of the projective cover of the cup at `D_6 ω_6` (type 32805, cut from the cover
   state `s_c`, which is also its leading state): `g = e_{s_c} − e_{s_c}ψ_dψ_{w^t}g_tψ_{d^{-1}}e_{s_c}/λ`, `t` the whole state
   of 17033, `λ = 2·r_3^3r_4^3r_5r_6·t_{32}^2t_{34}t_{43}t_{45}t_{46}t_{54}t_{64}` (computed from the operator; the move has a
   same-colour inversion, so the closed formula does not apply and `λ ≠ 0` is a computed input). With 29's
   decomposition (re-derived here from three exact Gram coefficients) and Prop. 29.3 it is a theorem that this is the
   cover idempotent, given `λ ≠ 0`; idempotency was checked in the polynomial representation; no klrw check at 17
   strands, no arrows out of the cover.
   [after R35: `λ` **confirmed by the referee** with his own implementation for three reduced words, and **`ba = λg_t`
   exactly in klrw at 17 strands** (R35 §§3.5, 3.8; `R35_logs/d6.log`, `klrw_d6.log`). [after R38: `λ ≠ 0` is **no
   longer a computed input** — 38 Prop. 38.7 gives `a, b ≠ 0` despite the inversion, and the pairing argument of Thm
   35.2(a) gives `ba = λg_t` with `λ ≠ 0` (R38 §2 (iii) names this case); only the *value* of `λ` is computed, §7.]]
**Where it fails or is open:** no proof of Rule SHORT, of `κ, λ ∈ {±1}` at parameters 1, or of a combinatorial
criterion for a vanishing sandwich; at leading states the idempotent is not canonical; at `D_6 ω_6` the closed Gysin
formula is not available; the D_5 ω_5 blind tests of the maps (200/1970 done), leading states (16/76) and
diagonal rule (not started) are unfinished; the element-level klrw sample and the controls of §3.4 were not run.
[after R35: the `D_5 ω_5` blind tests are **finished — all held** (referee, R35 §4); the element-level klrw check was
done by the referee for the 70 + 38 complements with only whole source summands (R35 §3.2; not for the 47 + 38 with a
complement summand); the controls of §3.4 (`35_arrows_ctl.py`, `split_multi`) were still not run — but the referee's
control "Rule LONG" (the opposite choice: longest non-zero coset) gives the wrong scalar `κ = −1` at exactly the 20
`sl_6 ω_3` arrows with a `κ = −1` coset, so a wrong rule is detected there (R35 §3.4). Open after R35 and R38:
Rule SHORT and `κ ∈ {0, ±1}`; which `δ = 0` coset has a non-zero sandwich at a complement summand (only the existence is
proved, §2′ [after R35b: a criterion of R35b decides the zero pattern from products of two push–pulls, §2′; it does not
explain why the first coset works]); `λ = ±1` at parameters 1; a criterion for `Z_D = 0` (38 Prop. 38.9 gives one in terms of products of two
push–pulls, refereed for (a), (b) and, with whole adjacent summands, (c) — not developed here).]

## Predictions

(D_5 w5 predictions are written here, and into `checks/35_data/pred_<name>.txt`, before any D_5 w5
complement data is read or any D_5 w5 run of a front-35 test script is made. Every front-35 script run on D_5 ω_5
is started through `checks/35_blind.py`, which prints the SHA-256 and the contents of the prediction file at the top of
the log before starting the test.)

**Recorded 2026-12-02 15:45:07 PST** in `checks/35_data/pred_D5_w5.txt` (SHA-256
`8819c9f075c2131736fc533effba57d1741d54e66e6b5e314887a1c0c4f6dc61`), before any front-35 script touched D_5 ω_5 and
before any D_5 ω_5 complement data (types, decompositions, idempotents, arrows, relation spaces) was opened by me.
Everything that was found on sl_6 ω_3 was known at that time (§§3–6.1). The file is the authoritative wording; summary:
[after R35, E8 — **what "blind" covers** (R35 §8.1; the git facts are the referee's, no git command was run by the fixer):
the prediction file has the same SHA-256 today and in commit `2da77b5` (2026-12-02 16:39:42), **the first commit that
contains it — and `2da77b5` already contains the outcomes of P35.1–P35.3** (their logs and data) and the beginning of
the first arrows run. So for **P35.1–P35.3** the order "prediction before run" is **not verifiable from git**; it rests on
the logs' own evidence — every log begins with the date and the hash line printed by `35_blind.py` (`decomp` 15:45:20,
`idem p1` 15:49:39, `idem params` 16:13:08, `lamrule` 16:26:32, all with hash `8819c9f0…`), the file times (prediction
15:45:07, first `D_5 ω_5` data 15:49:39), and the absence of any front-35 `D_5` file in the previous commit `e5b750b`
(15:20:58). The referee found this consistent and nothing against it, but it is self-certified. **P35.4–P35.6 are blind
with respect to git**: they were run by the referee on 12-03 10:00–13:07 through `35_blind.py` with the unchanged
prediction file (same hash in every log), with the scripts committed in `e5b750b` before the predictions (the only later
change to a `35_*.py` before the blind runs is a periodic dump of partial results in `35_arrows.py`, no change of logic —
referee's `git diff`). The author had seen the partial `D_5` outcomes (200 arrows, 16 leading types) before the
referee's runs, but after the commit, and the predictions were not changed.]
* **P35.1** (source states): every other summand multiplicity 1 in degree 0; whole summands: one `δ = 0` coset, none
  `< 0`, inversion-free; complement summands occur (recursion needed). Leading states: multiplicities `1` or `q + q^{-1}`.
* **P35.2**: the formula of Theorem 35.2 equals the stored `g_U` for all 76, idempotent; all controls detected.
* **P35.3**: `λ_V = ±1` at parameters 1; with parameters: formula = stored, every `λ_V` a signed monomial, closed Gysin
  formula = `λ_V`, every whole-summand move a pure split, Lemma 35.5's assignment sum = `λ_V`, non-zero integrals `±1`.
* **P35.4**: at every arrow with a complement end: no `δ ≤ 0` coset; `κ_D ∈ {0, ±1}`; Rule SHORT without ties gives the
  stored arrow exactly.
* **P35.5**: leading-state idempotents (Prop. 35.3, push–pull and push–pull-times-dot candidates) exist for all 76, are
  idempotent and isomorphic to the stored types; shifted pairs have exactly one `δ = −1` and no `δ = +1` coset.
* **P35.6**: at all 76 complement types and 150 sampled whole types with a complement neighbour, certificate 35.6 with
  identity components holds and the kernel equals R31's `D(T)` (arrows by Rule SHORT, no stored element); controls
  (n1), (n3) detected at more than 90 % of the types where they apply.

### Outcomes (D_5 ω_5; recorded as they came, the predictions above unchanged)

* **P35.1 HELD** [`35_logs/decomp_D5_w5.log`, 259 s, 1.61 GB; data `35_data/decomp_D5_w5.json`; the log begins with the
  prediction file and its SHA-256]. Source states: 1–10 other summands per type; 291 whole summands, all multiplicity 1
  in degree 0, each with exactly one `δ = 0` coset, none `< 0`, none with an inversion; 38 complement summands (all
  multiplicity 1, degree 0). Leading states: 361 whole summands of multiplicity 1, 28 with `q + q^{-1}`, 34 complement
  summands; no other multiplicities. As in sl_6 ω_3, source state ≠ leading state for all 76.
* **P35.2 HELD** [`35_logs/idem_D5_w5_p1_ctl.log`, 1410 s, 0.33 GB; data `35_data/idem_D5_w5_p1_0_76_ctl.json`]:
  **`g_U(formula) = g_U(stored)` exactly for all 76**, all idempotent; controls detected: `λ` doubled 329/329, summand
  omitted 329/329, `δ = 2` coset instead 147/147 (144 summands without a `δ = 2` coset). `λ_V = ±1` at parameters 1
  (whole 155 `+1` / 136 `−1`; complement 26 / 12); closed Gysin formula = `λ_V` at all 291 whole summands (first half of
  P35.3 held). [after R35b: the complement counts are those of the pair the code chose; another non-zero pair can change
  the sign (Lemma 35.2″ (iii)).]
* **P35.3 HELD** [`35_logs/idem_D5_w5_params.log`, 804 s; `35_logs/lamrule_D5_w5.log`, 27 s]: with all parameters
  kept, formula = stored for all 76, idempotent; every `λ_V` (whole and complement summands) is a signed monomial, e.g.
  `−r_3^3r_5u_5t_{32}^2t_{34}`, `r_2^2r_3^2t_{21}t_{23}t_{32}t_{35}`; closed Gysin formula = `λ_V` at all 291 whole
  summands; all 291 moves are pure splits; Lemma 35.5's assignment sum = `λ_V` at all 291 (252 with one assignment, 39
  with two of which one has integral 0); non-zero integrals `+1` (155) / `−1` (136).
* P35.4, P35.5, P35.6: the first runs were cut by the wall-clock timeouts during machine sleeps (logs
  `arrows_D5_w5_p1_v1_killed_wallclock_during_sleep.log`: 800 of 1970 arrows, no result printed;
  `lead_D5_w5_v1_killed_wallclock.log`: 16 of 76 leading-state idempotents built before the kill, **all 16 idempotent
  and isomorphic to the stored types**, all slots unshifted); rerun in `run_D5b.sh` (see RESUME NOTES).
* **P35.4 — partial, consistent (not decided)** [rerun `35_logs/arrows_D5_w5_p1_v2_stopped_by_me_machine_asleep.log`
  (begins with the prediction and its SHA-256), stopped by me at 02:46 because the machine was asleep most of the time
  (13 051 s wall for 200 arrows) and the wall-clock timeout would have cut it; partial data
  `35_data/arrows_D5_w5_partial.json`, summary `35_logs/summ_arrows_D5_w5_partial200.log`]: on the **first 200 of the
  1970 arrows** (in sorted order; all of them whole → complement): no coset with `δ ≤ 0`; every `Z_D` proportional to
  the stored arrow with `κ_D ∈ {0, 1, −1}`; **Rule SHORT has no tie and gives the stored arrow exactly (`κ = 1`) at all
  200**; at 1 of them the shortest coset gives 0 and Rule SHORT takes the next; 29 of the 200 `D*` have a same-colour
  inversion. The other 1770 arrows (incl. all complement → whole and complement → complement ones) were not reached.
* **P35.5, P35.6 — not decided**: not run to the end (P35.5: 16 of 76 done, all as predicted; P35.6: never started,
  it needs the arrow table of the full P35.4 run).
  [after R35: the two bullets above and "P35.4 — partial" are **superseded** by the completed runs below; kept as the
  record of the first version.]

### Outcomes of P35.4–P35.6, completed by the referee [after R35; R35 §4 — the referee's runs, not mine]

Run by the referee on 2026-12-03 (battery 10:00:07–13:07:23, `R35_logs/battery_D5_w5c.done`) with **this file's scripts,
unchanged**, through `35_blind.py` and **the unchanged prediction file** (every log begins with it and with SHA-256
`8819c9f0…dc61`), under the watchdog and `caffeinate -i`, one job at a time; the scripts were run from a mirror
directory whose `35_data/` is the referee's (nothing in this front's `35_data/` or `35_logs/` was written); the cached
formula idempotents `35_parts/G_D5_w5_p1.pkl` (built 12-02 16:13, after the predictions) were read. Each count below was
read by the fixer from the last lines of the log named (each ends "# watchdog: exit 0"); counts the logs do not print
were recounted read-only from the referee's data file `<scratchpad>/R35_parts/mirror/checks/35_data/arrows_D5_w5_p1.json`.
**The predictions were not edited.**
* **P35.4 HELD — at all 1970 of 1970 arrows** [`R35_logs/arrows_D5_w5_p1.log`, 5219 s, 0.32 GB; `arrowrule_D5_w5.log`]:
  965 W→C, 965 C→W, 40 C→C; no coset with `δ ≤ 0` at any arrow; every `Z_D` proportional to the stored arrow ("all kappa
  proportional" 965 + 965 + 40); `κ_D ∈ {0, 1, −1}` (value sets `{1}` 1166, `{0, 1}` 678, `{−1, 1}` 76, `{−1, 0, 1}` 50);
  **Rule SHORT: no tie among the non-zero cosets, and `κ = 1` at the rule's coset at all 1970** ("measured kappa at the
  rule's coset = 1": 40 + 965 + 965). Further (recounted from the data): 1–8 `δ = 1` cosets; two or more non-zero `Z_D` at
  190 arrows; every coset of minimal `ℓ(d) − N_d` gives 0 at 26 arrows (13 + 13), a zero coset ties with `D*` at the
  minimum at 12 more (6 + 6) (E4, §5.1); 480 of the `D*` have a same-colour inversion; at 1176 arrows some `δ = 1` coset has
  one; the coset of the stored arrow's leading braid has `κ = −1` at 118 arrows (57 + 57 + 4) — as in `sl_6 ω_3`, "the
  coset of the leading braid" is not the rule.
* **P35.5 HELD — for all 76 of 76** [`R35_logs/lead_D5_w5.log`, 2332 s]: every leading-state idempotent built
  (Prop. 35.3; push–pull candidates, push–pull × one dot for shifted pairs), idempotent 76/76, isomorphic to the stored
  complement 76/76 (`uv = c·g`, `c = ±1`); 28 shifted pairs, each with exactly one `δ = −1` and no `δ = +1` coset in either
  direction ("slot shift +1: #cosets a/b = 1/0" 28, "slot shift −1: 0/1" 28); `N` has off-diagonal entries in 15 types,
  control "`N` replaced by its diagonal" detected 15/15; unshifted slots (361 whole, 34 complement): the first coset pair
  works at all 395; `λ = ±1` (counts `+1` / `−1`: whole unshifted 187 / 174, complement 11 / 23, shifted whole 11 / 17
  for each of the shifts `+1`, `−1`).
* **P35.6 HELD — complement types 76 of 76, whole types 150 of 150** [`R35_logs/cycles_D5_w5_C.log`, 1385 s;
  `cycles_D5_w5_W150.log`, 2300 s]: certificate 35.6 with identity components at 76/76 complement types and at 150/150
  sampled whole types with a complement neighbour, kernel = R31's `D(T)` at all 76 + 150; controls: (n1) detected 76/76 and
  149/149 (where applicable), (n3) 24/24 and 134/134 (all > 90 %, as predicted); (n2) 0/24 and 61/134 (no prediction;
  vacuous in part, as on `sl_6 ω_3`).
**So the blind test at `D_5 ω_5` held in full: P35.1–P35.6, every clause** (R35 §4). What "blind" covers: the note
after "Recorded" above (E8). The referee also spot-checked P35.4–P35.6 with his own code (Rule SHORT at 60 random arrows,
leading states at 10 types, 2-cycles at 2 complement + 2 whole types with a different certificate; R35 §§3.4, 3.6, 3.7;
§3.5 "Confirmed independently by the referee").

## 1. Setting, notation, standing facts

Conventions of README / 01 / 26 / 32: product `ab` = first `a`, then `b`; left modules, `P_s = Ae_s`,
maps act by right multiplication, so `a ∈ g_xAg_y` is a map `Ag_x → Ag_y`. For a state `x`: runs, `N_x`,
`g_x` = product over the runs of the stored divided-power idempotents (`r^{-1}x_iψ_i`, resp.
`r^{-3}x_i^2x_{i+1}ψ_iψ_{i+1}ψ_i` on runs of length 2, 3: 26 §4, `26_koszul.nh_idempotent`),
`P'_x = Ag_x⟨N_x⟩` (balanced), `m_x = [P'_x]`, `G_{xy} = dim_q Hom(P'_x, P'_y)` (26 Lemma 26.1),
`Hom(P'_x, P'_y)_k = (g_xAg_y)_{k+N_x−N_y}` ("balanced degree `k`"). Double cosets `D: x → y`, run-minimal
representative `d`, `δ(D) = deg ψ_d − N_x − N_y + 2N_d` (26 Lemma 26.2), `ncc(d)` = number of
same-colour pairs inverted by `d`. Push–pull element of `D` (32 §2, bubble-sort words):
`Φ_D := g_x ψ_d ψ_{w^y} g_y`, `w^y` = the block reversal inside the runs of `y`.
Polynomial representation `V = ⊕ V_x` (01 Def. A.2, right action, faithful, 01 Thm A.5(v));
`M_x ⊂ V_x` the polynomials symmetric in every run of `x`; for `a ∈ g_xAg_y` its operator `M_x → M_y`
is `f ↦ Σ_σ c_σ f^σ` (`σ` substitutions modulo `S_x` on the input side; unique by Dedekind's lemma, 32 §3).
Implementation: `checks/R32_lib.py` (the referee's independent representation, validated against
klrw products in R32 §2.0), used read-only through `checks/35_lib.py`.

Standing facts used (with their status): (F1) basis theorem; positivity and self-duality in the
self-dual normalisation, `Hom(P'_V, P'_W) ∈ δ_{VW} + qℕ[[q]]` for indecomposable `P'_V, P'_W`
(30 Thm 30.1(d′), a theorem modulo 30's literature); the classes `b_V` of the types are the stored
families (26/29; certified, = Lusztig's canonical basis by 30 Thm 30.1), so decompositions
`m_x = Σ_V c_V(q) b_V` are computed exactly as `c = C′^{-1}⟨b, m_x⟩` from the Gram series (no KLRW
product). The word *type* means an isomorphism class of indecomposable graded projectives up to
shift; *whole*, *complement* as in 26 §1.7.

[after R35, E6 — **standing facts used silently in the first version** (R35 §2.1, §2.2, §5 E6):
* (S1) *The balanced shift of a complement is the self-dual one.* For a complement `V` cut from `s_V` as in Theorem 35.2,
  `P′_V = Ag_V⟨N_{s_V}⟩` is the self-dual (`Ψ`-invariant) shift, so (d′) applies to it. Proof (R35 §2.2): `P′_{s_V}` is
  self-dual (its class `m_{s_V}` is `Ψ`-invariant, 26 Lemma 26.8's argument); under (H1) at `s_V` the class of
  `Ag_V⟨N_{s_V}⟩` is `m_{s_V} − Σ_W b_W`, a difference of `Ψ`-invariant classes (by induction on the recursion for the
  complement `W`'s), hence `Ψ`-invariant, and by (d′) the self-dual shift is the unique `Ψ`-invariant one.
* (S2) *Runs have length ≤ 3.* The idempotents `g_s` used are the stored divided-power idempotents of 26 §4, implemented
  for runs of length 2 and 3 only (`35_lib.Ops.gdiv` raises for longer runs, so every state used here has runs `≤ 3`).
  Lemma 35.1(b), (c) use 32 Lemma 32.A only as "`V_sg_s = M_s` and `f·g_s = f` on `M_s`", true for these `g_s` at every
  state (R35 §2.1).
* (S3) *The stored `g_U` lies in `(g_xAg_x)_0`* (`x` its 26 source state) and is a primitive idempotent with image
  `≅ P′_U` — needed for Remark (1) after Theorem 35.2. The second is 26's certification; the first was **checked by the
  referee** (R35 §1, `R35_logs/selftest.log`: `f·g = (f·g_x)·g = ((f·g)·g_x)` on random non-symmetric `f`, 24 + 24
  tests at 12 + 12 random complements of `sl_6 ω_3`, `D_5 ω_5`), and it follows for the 70 + 38 complements checked in
  klrw (R35 §3.2) from the element-level equality with the formula.
* What "modulo positivity" hides (R35 §2.2): (i) 30 Thm 30.1(d′) itself, a theorem modulo 30's literature, for a field
  of characteristic 0, non-zero parameters, the self-dual shift; (ii) the decompositions (H1) are computed from the Gram
  series of the **stored families**, which presupposes that these are the classes of all indecomposables (26's
  certification); (iii) (S2).]

## 2. The splitting formula (proved)

**Lemma 35.1 [proved].** Let `x, y` be states (not necessarily whole) and `D: x → y` a double coset
with run-minimal representative `d`.
(a) `deg Φ_D = δ(D) + N_x − N_y`, i.e. `Φ_D ∈ Hom(P'_x, P'_y)_{δ(D)}`.
(b) If `ncc(d) = 0`, then `Φ_D ≠ 0` and it acts on `M_x` by `f ↦ r^{f_y} π^y_*(A_d·f∘τ_d)`
(notation of 32 Prop. 32.4(a)).
(c) If `ncc(d) = 0`, the identity component of the operator of `Φ_DΦ_{D^{-1}}` on `M_x` is
`r^{f_x+f_y} π^x_*(E_{xy}/e^y_K)` (32 Prop. 32.4(c)).
(d) If `D_1, …, D_m` are distinct double cosets `x → y` with `ncc = 0`, the operators of
`Φ_{D_1}, …, Φ_{D_m}` on `M_x` are linearly independent over `κ`.
*Proof.* (a) is the computation of 32 Lemma 32.2, which uses only `δ = ess − 2ncc − f_x − f_y`
(26 Lemma 26.2 with `N_x = N_K + f_x`, `N_y = N_K + f_y`), `deg ψ_d = ess − 2ncc` and
`deg ψ_{w^y} = −2f_y`; no wholeness and no arrow is used. (b), (c) are 32 Prop. 32.4(a), (c): their proofs
(checked by R32 §1) use Lemma 32.A only in the form "`V_x g_x = M_x` and `f·g_x = f` on `M_x`", which
holds for every state because every run factor of `g_x` is `r^{-ℓ(w_0)}x^aψ_{w_0}` (the wholeness in
32's hypothesis (H1) is used nowhere in (a), (c)), and Lemmas 32.B, 32.C, which are about arbitrary
states. (d) The operator of `Φ_{D_i}` is `Σ_{v ∈ S_y/S_K} c_v·(f ↦ v(f∘τ_{d_i}))` with all `c_v ≠ 0`
(proof of (b)); the substitutions `v τ_{d_i}` lie in the double coset `S_y τ_{d_i} S_x`, and substitutions
from different double cosets define different characters `f ↦ f∘σ` of `M_x ∖ 0` (they agree on
`M_x` iff they differ by `S_x` on the right). By Dedekind's lemma all these characters are
linearly independent over `Frac(V_y)`, so operators supported on disjoint sets of them are
independent. ∎
[after R35, E2 — **(d) is correct but vacuous** (R35 §2.1, §2.5′; R37's pointer): by 37 Lemma 37.6 a pair of states has
exactly one double coset whose run-minimal representative has no same-colour inversion, the coset `D_0` of the
colour-increasing bijection (checked by the referee by hand and on all 435 + 329 summand pairs, 2246 + 1970 arrows and
2000 + 2000 random pairs, `R35_logs/d0.log`). So the hypothesis of (d) allows only `m ≤ 1`, and then (d) says `Φ_D ≠ 0`,
which is (b). (d) is kept for the record; it proves nothing beyond (b), and the places that cited it (Thm 35.2(b),
Prop. 35.4(b)) were empty in the multi-coset case.]
[after R38 — **the intended statement holds without `ncc = 0`**: 38 Prop. 38.7 (`Φ_D ≠ 0` for every double coset between
any two states, same-colour inversions allowed) and 38 Cor. 38.7′ (if no coset `x → y` has `δ < k`, the `Φ_D` with
`δ(D) = k` are a basis of `Hom(P′_x, P′_y)_k`), both **confirmed by R38** (§0, §1). *Remark [proved here after R38;
**refereed by R35b (§2.5): correct** — after R35b; until then tagged "not refereed in this form"]:* the push–pulls of
**any** set of distinct double cosets `D_1, …, D_m: x → y` are linearly
independent (any `δ`'s). *Proof:* this is the independence half of the proof of Cor. 38.7′ (and of 38 Thm 38.2), which
does not use the value of `δ` [after R35b, repair 6: and, word for word, the independence half of the proof of 40 Lemma
40.8(a), refereed by R40 (R40 §5.1: correct)]: if `Σ_i β_iΦ_{D_i} = 0` with some `β_i ≠ 0`, take `D_j` maximal for `≼` (`D′ ≼ D :⟺
d′ ≤ d` in Bruhat order, a partial order on double cosets, R38 §1) among those with `β_i ≠ 0`. By 38 Lemma 38.1(b) every
class in the operator of `Φ_{D_i}` on `M_x` lies in a coset `≼ D_i`; the class `[d_j]` lies in `D_j`, and `D_j ≼ D_i` with
`i ≠ j`, `β_i ≠ 0` would contradict maximality; so only `Φ_{D_j}` contributes to the coefficient of `[d_j]`, which is
`β_j r^{f_y}top(d_j)/e_K` (38 Lemma 38.1(a)), non-zero — contradiction. ∎ This remark is not used below; §2′ uses only
Prop. 38.7 and Cor. 38.7′ as refereed.]

**Theorem 35.2 (splitting at a multiplicity-free state) [proved, modulo 30 Thm 30.1(d′)].**
[after R35: **a theorem modulo (d′) and the computed (H1) for whole summands; at complement summands the non-vanishing of
the sandwiches was a computed input** (R35 §0, §2.2; (H2) to be completed, E3). After R38: a theorem modulo (d′), (H1)
and (H2′) at all summands, with (H3) needed only for the closed formula of `λ_V` — Theorem 35.2′ in §2′.] Let `x`
be a state and `T` a type with
  (H1) `m_x = b_T + Σ_{V ∈ S} b_V`, `S` a set of types `≠ T` (every summand once, in degree 0);
  (H2) every `V ∈ S` is whole with a whole state `t_V`, or a complement for which an idempotent
       `g_V ∈ (g_{s_V}Ag_{s_V})_0` with `Ag_V⟨N_{s_V}⟩ ≅ P'_V` is given (recursion);
       [after R35, E3 — **completed**: *and `P′_{s_V}` has all its summands in degree 0*, i.e. `m_{s_V} = Σ_W c_W b_W` with
       constants `c_W ∈ ℕ` (R35 §2.2). The proof of (b) uses it ("no negative `δ`"); it holds in every application (`s_V`
       is itself a 26 source state satisfying (H1)), and fails at leading states with shifted pairs (§4), where negative
       `δ` occur. Call (H2) with this clause **(H2′)**.]
  (H3) every double coset `x → t_V` (`V ∈ S` whole) and `x ↔ s_V` (`V ∈ S` complement) with
       `δ = 0` has `ncc = 0` (only used to know `Φ ≠ 0` without computing it).
       [after R35, E1: at a complement summand (H3) can hold only if there is a single `δ = 0` coset `x → s_V` and it is
       `D_0` (37 Lemma 37.6) — **it fails at all 53 + 38 complement summands of the data** (`R35_logs/h3.log`). At whole
       summands it says that the unique `δ = 0` coset is `D_0`; true at all 382 + 291 (`d0.log`).
       "Only used to know `Φ ≠ 0`" is inaccurate: (H3) is also used for the spanning in (b) and for the closed formula
       of `λ_V` in (a) (R38 §2 (iii)).]
       [after R38: **(H3) is dropped** except for the closed formula of `λ_V` in (a) — see §2′, Theorem 35.2′.]
Then:
(a) *Whole `V`:* there is exactly one double coset `D_V: x → t_V` with `δ = 0`, and none with `δ < 0`.
    With `a_V := Φ_{D_V}` and `b_V := Φ_{D_V^{-1}}`: `b_Va_V = λ_V g_{t_V}` with
      **`λ_V = r^{f_x+f_t} · π^{t}_*(E_{t x} / e^{x}_K)`** (`t = t_V`; Lemma 35.1(c) for the move `d_V^{-1}`),
    a non-zero constant.
(b) *Complement `V`:* the `Φ_D`, `D: x → s_V` with `δ(D) = 0`, span `Hom(P'_x, P'_{s_V})_0`; for some
    such `D` and some `D′: s_V → x` with `δ = 0`, `a_V := Φ_Dg_V ≠ 0`, `b_V := g_VΦ_{D′} ≠ 0`, and then
    `b_Va_V = λ_Vg_V` with `λ_V ∈ κ^×`.
    [after R35, E1/E3 — **weaker than stated in the first version** (R35 §2.2, §0 table): the spanning was proved from
    (H3) via Lemma 35.1(d), which is empty here, so in the first version (b) is correct only as the conditional
    statement **"if some `Φ_Dg_V ≠ 0` and some `g_VΦ_{D′} ≠ 0` (`δ = 0`), then `b_Va_V = λ_Vg_V` with `λ_V ∈ κ^×`"**, with
    the non-vanishing a computed input at all 53 + 38 complement summands (it held; the spanning itself was found true by
    computation, exact ranks, R35 §3.9). (H2′) is needed for "no negative `δ`".]
    [after R38: **(b) holds as stated, given (H1), (H2′) and positivity** — the spanning (indeed a basis) is 38 Cor. 38.7′
    with `k = 0` (R38 §2 (iii), (iv)); the existence of non-zero sandwiches in both directions follows. What this does and
    does not say about the *particular* cosets used in §3.2: §2′, Lemma 35.2″.]
(c) `ε_V := a_Vb_V/λ_V` (`V ∈ S`) are pairwise orthogonal idempotents of `(g_xAg_x)_0`, and
      **`g_T := g_x − Σ_{V ∈ S} a_Vb_V/λ_V`**
    is an idempotent with `Ag_T⟨N_x⟩ ≅ P'_T`. It is the unique primitive idempotent of
    `(g_xAg_x)_0 ≅ κ^{1+|S|}` (a product of fields) with image `≅ P'_T`; in particular **it does not
    depend on any choice** (cosets in (b), reduced words, scalings of `a_V, b_V`).
*Proof.* `End(P'_x)_0 = ⊕_{V,W ∈ S∪{T}} Hom(P'_V, P'_W)_0 = κ^{1+|S|}` by (H1) and positivity
(`Hom(P'_V,P'_W)_0 = δ_{VW}κ`); its idempotents are the 0/1-vectors.
(a) `G_{x t} = ⟨m_x, b_V⟩ = C′_{VV} + Σ_{W ≠ V} C′_{WV} ∈ 1 + qℕ[[q]]` (C′ symmetric, (H1), positivity);
by 26 Lemma 26.2, `G_{xt} = Σ_D q^{δ(D)}H_D` with `H_D ∈ 1 + q²ℕ[[q²]]`, no cancellation; so `δ(D) ≥ 0` for
all `D` and exactly one `D` has `δ = 0`. `a_V, b_V` have balanced degree 0 (Lemma 35.1(a)) and are
non-zero (Lemma 35.1(b), (H3)); `Hom(P'_x, P'_t)_0` and `Hom(P'_t, P'_x)_0` are one-dimensional
(`[q^0]G = 1`) and `P'_t ≅ P'_V` is a direct summand of `P'_x`, so the composition pairing between
them is non-degenerate: `b_Va_V = λ_V g_t` with `λ_V ≠ 0` (`End(P'_t)_0 = κ`). Since `g_t` acts as the
identity on `M_t`, `λ_V` is the identity component of the operator of `b_Va_V`, which is Lemma
35.1(c) for the move `d_V^{-1}: t → x`.
(b) `Hom(P'_x, P'_{s_V})_0` has dimension `[q^0]G_{x s_V} = #{D : δ(D) = 0}` (no negative `δ`, as in (a):
both `m_x` and `m_{s_V}` have all summands in degree 0); by Lemma 35.1(d) and (H3) the `Φ_D` are a basis.
`φ ↦ φ g_V` maps it onto `Hom(P'_x, P'_V)_0 ≠ 0`, so some `Φ_Dg_V ≠ 0`; likewise on the other side;
the pairing argument of (a) gives `λ_V ≠ 0`.
[after R35: "by Lemma 35.1(d) and (H3)" is empty when there are two or more `δ = 0` cosets (always in the data, except
12 of the 38 `D_5 ω_5` summands, where the single coset is not `D_0`) — E1, E2. "Both `m_x` and `m_{s_V}` have all
summands in degree 0" is (H2′), not stated in (H2) in the first version — E3.] [after R38: replace "by Lemma 35.1(d) and
(H3)" by "by 38 Cor. 38.7′ with `k = 0`"; the rest of the argument stands (R38 §2 (iii), (iv)). Full proof: §2′.]
(c) `ε_V² = a_V(b_Va_V)b_V/λ_V² = ε_V`; `ε_Vε_W = a_V(b_Va_W)b_W/(λ_Vλ_W)` and `b_Va_W ∈ Hom(P'_V, P'_W)_0 = 0`
for `V ≠ W`. `Aε_V ≅ P'_V` (shifted): `a_V, b_V/λ_V` are inverse isomorphisms between `Aε_V` and
`Ag_{t_V}` resp. `Ag_V`. So `ε_V` is the coordinate idempotent of `V` in `κ^{1+|S|}`, and `g_x − Σ ε_V`
is the coordinate idempotent of `T`. ∎

*Remarks.* (1) The theorem says nothing about a "normalisation": `g_T` is canonical, so 26's stored
`g_T` (built with klrw basis elements, 26 §4) must be equal to it whenever 26's source state
satisfies (H1); the comparison below is a check of the computation. [after R35, E6: this needs (S3) of §1 — the
stored `g_U` lies in `(g_xAg_x)_0` (checked by the referee) and is a primitive idempotent with image `≅ P′_U` (26);
the remark is then justified (R35 §2.2).] (2) `λ_V` is a Gysin
integral of degree 0 (the push-forward along the fibre of the run splitting `t → x` of the product of
the bigons of the move divided by the Euler class of the merge). (3) Only (H3) is a computed input
besides (H1); without (H3) `Φ ≠ 0` and the spanning in (b) have to be computed.
[after R35, E1 — **wrong as applied**: at complement summands (H3) fails (53 + 38), so in the first version the
non-vanishing of the sandwiches replaced it as a computed input there.] [after R38 — **inaccurate in the same way as
38's first version** (R38 §2 (iii), §7 item 1): (H3) is used for three things, not only for `Φ ≠ 0`: (1) `a_V, b_V ≠ 0`
in (a) — now 38 Prop. 38.7, no hypothesis; (2) the basis of `Hom(P′_x, P′_{s_V})_0` in (b) — now 38 Cor. 38.7′ with
`k = 0`; (3) the **closed Gysin formula** `λ_V = r^{f_x+f_t}π^t_*(E_{tx}/e^x_K)` in (a) (Lemma 35.1(c) = 32 Prop. 32.4(c)),
which **still needs `ncc(d_V) = 0`**; without it `λ_V ≠ 0` still holds and `λ_V` is the identity component of the
operator of `b_Va_V` on `M_{t_V}`, computed in the representation (as in §7). Corrected remark: *besides (H1) and (H2′),
the computed inputs are: `ncc(d_V) = 0` only where the closed formula of `λ_V` is used; and, at complement summands,
which `δ = 0` coset gives a non-zero sandwich (existence proved, §2′).*] (4) The sl_3 model:
`x = 121`, `T = 2 1^{(2)}`, `S = {1^{(2)} 2}`, `t = 112`: the move `d = (1)(2 3)` has `δ = 1 − 0 − 1 = 0`,
`a = ψ_2ψ_1g_t = ψ_2ψ_1` (`ψ_1 x_1ψ_1 = r_1ψ_1`), `b = g_tψ_2`, `ba = g_tψ_2²ψ_1g_t =
g_t(t_{12}x_2 + t_{21}x_3)ψ_1g_t`, acting on symmetric `f` by `r_1∂_1((t_{12}y_2 + t_{21}y_3)f) = −r_1t_{12}f`;
so `λ = −r_1t_{12}` = the Gysin formula `r_1π_*(Q_{12}(y_2,y_3)/(y_1 − y_2))`, `ε = ab/λ = −ψ_2ψ_1ψ_2/(r_1t_{12})`
(`ψ_2ψ_1g_tψ_2 = ψ_2ψ_1ψ_2`), and by the braid relation `ψ_1ψ_2ψ_1 − ψ_2ψ_1ψ_2 = r_1t_{12}e` on `121`
(README) `g_T = e + ψ_2ψ_1ψ_2/(r_1t_{12}) = ψ_1ψ_2ψ_1/(r_1t_{12})`: the two classical idempotents
`ψ_1ψ_2ψ_1/(r_1t_{12})` and `−ψ_2ψ_1ψ_2/(r_1t_{12})` of `e_{121}`. (Hand computation, written out here;
machine check in §3.0.)

## 2′. What changes after R38 [after R38 — new section of the revision]

*Sources, and what is used.* 38 **Prop. 38.7** (for all states `s, t` and every double coset `D: s → t`, same-colour
inversions allowed, `Φ_D ≠ 0`; its operator on `M_s` has the coefficient `r^{f_t}top(d)/e_K` at the class `[d]`) and 38
**Cor. 38.7′** (for states `x, y` and an integer `k` such that no coset `x → y` has `δ < k`, the `Φ_D` with `δ(D) = k`
are a basis of `Hom(P′_x, P′_y)_k`), both **confirmed by R38** (§0, §1: "correct [proved]"); R38 §2 (iii), (iv), which
confirm: (H3) can be dropped from Thm 35.2 **except for the closed formula of `λ_V` in (a)**, and the `ncc = 0`
hypotheses of Thm 35.2(b) and Prop. 35.4(b) can be dropped (the "no `δ < k`" inputs being 35's own, from positivity);
R35's verdicts on the proofs of §2 and §5 (R35 §2.2: the pairing argument and (c) correct; §2.5: Prop. 35.4(a) and the
surjection in (c) correct); 37 Lemma 37.6 (confirmed by R37 and R35 §2.5′). *What R38 does not discuss* and is added
here: (H2′) (R35 E3), which the "no `δ < 0`" input of (b) needs; the *particular* cosets the computation of §3.2 uses;
the existence clause of Prop. 35.4(c). Statements that go beyond what R38 or R35 state are tagged **[proved here after
R38; not refereed]**.
[after R35b — all of them have since been refereed in `R35b_referee.md` (verdict §0: no mathematical error, **correct as
stated** under exactly the stated hypotheses (H1), (H2′), 30 Thm 30.1(d′)); their tags now say "refereed by R35b" with the
section. Statements taken over from R35b's proofs are tagged **[proved by R35b; entered by the fixer]**; R35b's
computations are labelled as the referee's, with its logs `checks/R35b_logs/`.]

**Theorem 35.2′ (Theorem 35.2 after R38) [proved, modulo 30 Thm 30.1(d′); as confirmed by R38 §2 (iii), (iv) and R35
§2.2, with (H2′) of R35 E3].** [after R35b, repair 1 — **the tag overstated the refereeing of (b′)** (R35b §2.2): R38
§2 (iii), (iv) confirmed that *some* pair of non-zero sandwiches exists given (H2′), via 35's own proof, but the proof of
(b′) written below is Lemma 35.2″, which R38 did not see. Now: (a′) and (c) as confirmed by R38 and R35 §2.2; (b′) rests on
Lemma 35.2″, **refereed by R35b (§2.1), not by R38**; R35b §2.2: (a′), (b′), (c) **correct**.] Let `x` be a state and
`T` a type with (H1) and (H2′) of §2 (no (H3)). Then:
(a′) *Whole `V ∈ S`, whole state `t = t_V`:* there is exactly one double coset `D_V: x → t` with `δ = 0`, and none with
     `δ < 0`; `a_V := Φ_{D_V}` and `b_V := Φ_{D_V^{−1}}` are non-zero (38 Prop. 38.7), and `b_Va_V = λ_Vg_t` with
     `λ_V ∈ κ^×`, `λ_V` = the identity component of the operator of `b_Va_V` on `M_t`. **If moreover `ncc(d_V) = 0`** —
     equivalently (37 Lemma 37.6) `D_V = D_0(x, t)` — then `λ_V = r^{f_x+f_t}·π^t_*(E_{tx}/e^x_K)` (Lemma 35.1(c)), and Lemma
     35.5 applies to pure splits. [This is the only place where (H3) is still used; it holds at all 382 + 291 whole
     summands of `sl_6 ω_3`, `D_5 ω_5` (`R35_logs/d0.log`) and fails at the `D_6 ω_6` cover (§7).]
(b′) *Complement `V ∈ S`:* the `Φ_D`, `D: x → s_V` with `δ(D) = 0`, are a **basis** of `Hom(P′_x, P′_{s_V})_0`, and the
     `Φ_{D′}`, `D′: s_V → x` with `δ = 0`, a basis of `Hom(P′_{s_V}, P′_x)_0`; for some such `D` and some such `D′`,
     `a_V := Φ_Dg_V ≠ 0` and `b_V := g_VΦ_{D′} ≠ 0`, and then `b_Va_V = λ_Vg_V` with `λ_V ∈ κ^×`.
(c) as in Theorem 35.2 (unchanged): the `ε_V = a_Vb_V/λ_V` are pairwise orthogonal idempotents of `(g_xAg_x)_0` and
     `g_T = g_x − Σ_V a_Vb_V/λ_V` is the unique primitive idempotent of `(g_xAg_x)_0 ≅ κ^{1+|S|}` with image `≅ P′_T`; it does
     not depend on any choice.
     [after R35b, repair 3: likewise each `ε_V` is the `V`-coordinate idempotent of `κ^{1+|S|}`, so at a complement summand
     it depends neither on the cosets, nor on the choice of `g_V` (any idempotent of `(g_{s_V}Ag_{s_V})_0` with image
     `≅ P′_V`), nor on the state `s_V` (any state satisfying the hypotheses) [proved by R35b §2.1 (iii); entered by the
     fixer]; **the scalar `λ_V` does depend on the pair** — Lemma 35.2″ (iii).]
*Proof.* As in §2, with Lemma 35.1(b), (d) and (H3) replaced by 38 Prop. 38.7 and Cor. 38.7′. (a′): uniqueness of `D_V`
and "no `δ < 0`" are the first paragraph of the proof of 35.2(a) (positivity and (H1)); `b_V` is the push–pull of
`D_V^{−1}`, the unique `δ = 0` coset `t → x` (inversion `D ↦ D^{−1}` is a bijection of double cosets preserving `δ`,
R38 §1); both have balanced degree 0 (Lemma 35.1(a), valid for any coset, R35 §2.1) and are non-zero (Prop. 38.7); the
pairing argument of 35.2(a) (R35 §2.2: correct) gives `b_Va_V = λ_Vg_t`, `λ_V ≠ 0`; `g_t` acts as the identity on `M_t`
((S2)), so `λ_V` is the identity component; the closed formula is Lemma 35.1(c), which needs `ncc(d_V) = 0`. (b′): Lemma
35.2″ (ii), (iii) below. (c): §2, unchanged. ∎

**Lemma 35.2″ (the sandwiches at a complement summand) [proved here after R38; refereed by R35b (§2.1): correct as stated
— after R35b; until then tagged "not refereed"].** Assume (H1), (H2′) and
30 Thm 30.1(d′). Let `V ∈ S` be a complement with state `s_V` and idempotent `g_V`, let `D_1, …, D_n` be the double cosets
`x → s_V` with `δ = 0` and `D′_1, …, D′_n` those `s_V → x` with `δ = 0`, and put
    `α_i := Φ_{D_i}g_V ∈ Hom(P′_x, P′_V)_0`,   `β_j := g_VΦ_{D′_j} ∈ Hom(P′_V, P′_x)_0`.
(i) `Hom(P′_x, P′_V)_0` and `Hom(P′_V, P′_x)_0` are one-dimensional, and the composition pairing
    `Hom(P′_V, P′_x)_0 × Hom(P′_x, P′_V)_0 → (g_VAg_V)_0 = κg_V`, `(b, a) ↦ ba`, is perfect: `ba ≠ 0` whenever `a ≠ 0` and
    `b ≠ 0`.
(ii) The `α_i` span `Hom(P′_x, P′_V)_0` and the `β_j` span `Hom(P′_V, P′_x)_0`; in particular
    `I := {i : α_i ≠ 0}` and `J := {j : β_j ≠ 0}` are **non-empty**.
(iii) For **every** `i ∈ I` and `j ∈ J`: `β_jα_i = λ_{ij}g_V` with `λ_{ij} ∈ κ^×`; writing `α_i = c_iα`, `β_j = c′_jβ` for fixed
    generators `α, β` of the two lines, `λ_{ij} = c_ic′_jλ_0` (`βα = λ_0g_V`), so `ε_V := α_iβ_j/λ_{ij} = αβ/λ_0` is the same
    idempotent for all `(i, j) ∈ I × J`.
    [after R35b, repair 3 (R35b §2.1 (iii), §4) — two precisions. (a) "The same" is equality of elements, not conjugacy;
    and more holds: `ε_V` is the `V`-coordinate idempotent of `(g_xAg_x)_0 ≅ κ^{1+|S|}` (Theorem 35.2(c)), the only
    idempotent there with image `≅ P′_V`, so it is also independent of the choice of `g_V` (any idempotent of
    `(g_{s_V}Ag_{s_V})_0` with image `≅ P′_V`) and of the state `s_V` (any state satisfying the hypotheses) [proved by R35b
    §2.1 (iii); entered by the fixer]. (b) **The scalar `λ_{ij} = c_ic′_jλ_0` depends on the pair** — at parameters 1 at
    most by a sign in the cases computed (a sign change at the three `D_5 ω_5` two-sandwich summands, none at the three of
    `sl_6 ω_3`), with all parameters kept by Laurent monomials: at `D_5 ω_5`, `U = 1574`, `V = 1573`,
    `λ_{00} = r_3t_{32}`, `λ_{01} = λ_{10} = −r_3³t_{32}t_{34}t_{35}`, `λ_{11} = r_3⁵t_{32}t_{34}²t_{35}²` (pairs indexed from
    0 in 35's coset order; R35b's exact klrw computation, `checks/R35b_logs/sandwich_D5_w5.log`, line "(P) U=1574 V=1573"),
    rank one as (iii) predicts. So "the value of `λ_V`" at a complement summand (§§0, 2′, 3.2, 3.3, 8.0) is the value for
    the pair the code chose (the first one), not an invariant of `V`; only `ε_V` and `g_T` are.]
(iv) `n = [q^0]G_{xs_V} = Σ_W c′_W`, the sum over the summands `W` of `P′_x` (i.e. `W ∈ S ∪ {T}`) of their multiplicities
    `c′_W` in `P′_{s_V}`; `V` contributes `c′_V ≥ 1`. **If `n = 1`, then `I = J = {1}`**: the sandwiches of the single coset
    are non-zero in both directions.
(v) For `n ≥ 2` nothing in (i)–(iv) singles out a particular `i ∈ I`: that a given coset (for instance the first one in
    the order of `35_lib.cosets_upto`, which the computation of §3.2 tries first) has a non-zero sandwich is **not**
    proved.
*Proof.* (i) By (H1), the freeness of `K_0` on the classes of the indecomposables up to shift (40 §0′.3; 30 Thm 30.1(b))
[after R35b, repair 2: citation added — it is what turns (H1), an identity of classes, into an isomorphism of modules]
and graded Krull–Schmidt, `P′_x ≅ P′_T ⊕ ⊕_{W∈S} P′_W` (each once, in degree 0, self-dual shifts),
and `Ag_V⟨N_{s_V}⟩ ≅ P′_V` by (H2) and (S1). So `Hom(P′_x, P′_V)_0 = ⊕_{W ∈ S∪{T}} Hom(P′_W, P′_V)_0 = κ`, because
`Hom(P′_W, P′_V)_0 = δ_{WV}κ` (30 Thm 30.1(d′)) and `V ∈ S` occurs once and `V ≠ T`; likewise `Hom(P′_V, P′_x)_0 = κ`. Let
`p: P′_x → P′_V` and `ι: P′_V → P′_x` be the projection onto and the inclusion of the summand `P′_V` (degree 0); "first
`ι`, then `p`" is `id_{P′_V}`. Both are non-zero, so they span the two lines, and any non-zero `a = cp`, `b = c′ι` give
"first `b`, then `a`" `= cc′·id_{P′_V} ≠ 0`. As an element: `ba ∈ (g_VAg_V)_0 = End(P′_V)_0 = κg_V` (positivity, `P′_V`
indecomposable), non-zero.
(ii) *No coset `x → s_V` has `δ < 0`*: by (H1), (H2′) and positivity, `G_{xs_V} = ⟨m_x, m_{s_V}⟩ = Σ_{W,W′}c_Wc′_{W′}C′_{WW′}
∈ ℕ + qℕ[[q]]`, and by 26 Lemma 26.2 `G_{xs_V} = Σ_D q^{δ(D)}H_D` with `H_D ∈ 1 + q²ℕ[[q²]]` (no cancellation), so every
`δ(D) ≥ 0`; the same for `s_V → x` (inversion of cosets preserves `δ`). So by 38 Cor. 38.7′ with `k = 0`, `{Φ_{D_i}}` is a
basis of `Hom(P′_x, P′_{s_V})_0` and `{Φ_{D′_j}}` of `Hom(P′_{s_V}, P′_x)_0`. Since `g_V ∈ (g_{s_V}Ag_{s_V})_0` is an
idempotent, `g_xAg_V = (g_xAg_{s_V})g_V` (every `φ ∈ g_xAg_V` satisfies `φ = φg_V` and lies in `g_xAg_{s_V}` because
`g_V = g_Vg_{s_V}`), and `P′_V` carries the shift of `P′_{s_V}`, so `φ ↦ φg_V` maps `Hom(P′_x, P′_{s_V})_0` **onto**
`Hom(P′_x, P′_V)_0`. A spanning set is mapped to a spanning set: the `α_i` span the line, which is non-zero by (i), so
some `α_i ≠ 0`. Likewise `φ ↦ g_Vφ` and the `β_j`.
(iii) `β_jα_i ∈ κg_V` is non-zero by (i); the rest is linear algebra on the two lines; `ε_V` is idempotent because
`α_ig_V = α_i`: `ε_V² = α_i(β_jα_i)β_j/λ_{ij}² = ε_V`.
(iv) `[q^0]G_{xs_V} = #{D : δ(D) = 0}` (26 Lemma 26.2, no negative `δ`) and `[q^0]C′_{WW′} = δ_{WW′}`, which gives the sum;
`c′_V ≥ 1` because `g_V` cuts `P′_V` out of `P′_{s_V}`. If `n = 1`, then `Hom(P′_x, P′_{s_V})_0` is one-dimensional,
spanned by `Φ_{D_1} ≠ 0` (Prop. 38.7), and the surjection `φ ↦ φg_V` of (ii) onto the non-zero line `Hom(P′_x, P′_V)_0`
is a bijection, so `α_1 ≠ 0`; likewise `β_1 ≠ 0`.
[after R35b, repair 4 (optional) — a shorter argument suffices: by (ii) the single `α_1` spans the non-zero line
`Hom(P′_x, P′_V)_0`, so `α_1 ≠ 0`; the appeal to Prop. 38.7 and the "bijection" are not needed (R35b §2.1 (iv): harmless).
The argument above is correct and kept. R35b also confirmed `n = Σ_W c′_W` combinatorially at all 53 + 38 complement
summands, with `c′_T = 0` throughout (`U` is never a summand of `P′_{s_V}` in the data; `R35b_logs/cosets_{A5_w3,D5_w5}.log`).]
(v) is a remark; (vi) below shows that it is not an empty one. ∎
*Provenance.* The existence of *some* pair (part of (ii)) is what R38 §2 (iii), (iv) confirm for 35.2(b) (given (H2′));
that *any* two non-zero sandwiches pair to `λ ≠ 0` ((i), (iii)) is the pairing argument R35 §2.2 confirmed ("once
`a_V, b_V` are non-zero elements of the one-dimensional spaces …, the pairing argument gives `λ_V ≠ 0`"). New here, and
not refereed: the statement as a whole, the surjectivity argument written out, (iv) and (v). The lemma uses nothing
computed except (H1), (H2′).
[after R35b: **refereed by R35b §2.1** — (i)–(iv) correct as stated, the pairing proved, not assumed; (v) correct as a
remark; this provenance paragraph accurate. Every graded-dimension fact used is a refereed theorem in the form cited
(R35b §2.0). Where multiplicity one enters: exactly in (i) — see the next paragraph.]

*Without (H1)/(H2′): multiplicity `≥ 2` and degree shifts* [after R35b, repair 9 (optional); **proved by R35b §5 (short
arguments there); entered by the fixer; argued, not tested** — the two cases computed here have no multiplicities at
source states, and `35_idem.split_multi` has never run on data].
1. *`V` of multiplicity `c ≥ 2` in `P′_x`, all summands of `P′_x` in degree 0.* (ii) survives verbatim (the `α_i` span
   `Hom(P′_x, P′_V)_0 ≅ κ^c`, the `β_j` span `Hom(P′_V, P′_x)_0 ≅ κ^c`). **(i) and (iii) are false**, not just unproved: the
   pairing is non-degenerate but has isotropic vectors (with inclusions `ι_k` and projections `p_l` of the `c` copies,
   `ι_1` and `p_2` are non-zero and compose to 0), so two non-zero sandwiches can give `β_jα_i = 0`, and a single
   `α_iβ_j/λ` (when `λ ≠ 0`) is a rank-one, **non-canonical** idempotent. The correct statement: choose `c` of the `α`'s and
   `c` of the `β`'s whose pairing matrix `M` (`β_lα_k = M_{lk}g_V`) is invertible (possible: spanning sets of dually
   paired spaces); then `ε_V^{(c)} = Σ_{k,l}α_k(M^{−1})_{kl}β_l` is the identity of the `Mat_c(κ)` block of
   `(g_xAg_x)_0 ≅ Π_W Mat_{c_W}(κ)` — **canonical** (the only idempotent with image `≅ P′_V^{⊕c}`). This is what
   `35_idem.split_multi` computes (R35b read it: its `M[l][k]`, `Mi[k, l]` agree with the formula). **The single-pair
   procedure `35_idem.split_summand` (§3.2, "Consequences" above) must not be used there.**
2. *`T` itself of multiplicity `≥ 2` in `P′_x`.* `g_x − Σ_Vε_V^{(c_V)}` is then the idempotent of the `T`-block, of rank
   `c_T`; there is no canonical primitive idempotent, and the formula does not cut `P′_T` without a further
   (non-canonical) choice. (H1) must keep "`T` once".
3. *Shifted summands of `P′_x`* (`P′_W⟨±1⟩`, as at leading states). (i) fails (`Hom(P′_x, P′_V)_0` picks up
   `Hom(P′_W, P′_V)_1`, non-zero when `W — V` is an arrow), `End(P′_x)_0` is not semisimple and there is no canonical
   idempotent: **nothing of the lemma survives**; the tool is Prop. 35.3 (triangular, non-canonical), as §2′ says below.
4. *Shifted summands only in `P′_{s_V}`* (`x` with (H1); `V` unshifted in `P′_{s_V}`; `g_V` any idempotent of
   `(g_{s_V}Ag_{s_V})_0` with `Ag_V⟨N_{s_V}⟩ ≅ P′_V`, e.g. from Prop. 35.3 at a leading state). (i), (iii) use only (H1) at
   `x` and (H2), so they hold ((S1) holds: the class of `Ag_V⟨N_{s_V}⟩` is still a difference of `Ψ`-invariant classes).
   (ii) holds **if every coset `x → s_V` has `δ ≥ −1`**, by 40 Lemma 40.8(a) with `k = 0` (refereed R40) in place of 38 Cor.
   38.7′ — a `δ = −1` coset contributes `[q¹]H_D = 0` to `Hom_0` — a finite check (the lowest exponent of `G_{xs_V}`), true
   e.g. whenever `P′_{s_V}` has no shifts beyond `±1`. Then (iii) gives the same canonical `ε_V`, although `g_V` itself is
   not canonical. In (iv) the count `n` changes (`[q^0]G_{xs_V}` picks up products of the `q^{∓1}` coefficients of the
   shifted multiplicities with the `q^{±1}` coefficients of `C′`), but "`n = 1` ⇒ `α_1 ≠ 0`" stays true. **So (H2′) may be
   weakened to "(H2) and every coset `x → s_V` (equivalently `s_V → x`) has `δ ≥ −1`"**, which admits complements cut at
   leading states.
5. *Prop. 35.4′ (b′), (c′) with shifts.* A shifted summand in `y` or `x` adjacent to the other end produces `δ = −1`
   cosets `y → x`, and neither Cor. 38.7′ (`k = 1`) nor 40 Lemma 40.8(a) (which needs `δ ≥ 0` there) applies: the existence
   of a non-zero sandwich among the `δ = 1` push–pulls is then **not proved**.

*Consequences for the computation of §3.2 [proved here after R38; refereed by R35b (§2.3): correct — after R35b; until
then tagged "not refereed"; R35b checked the description against `35_idem.split_summand`].* The procedure of §3.2
(`35_idem.split_summand`: in each direction, the first `δ = 0` coset in the order of `35_lib.cosets_upto` whose sandwich
is non-zero) **always finds a coset in each direction** (Lemma 35.2″(ii)), its assertion "`λ ≠ 0`" **cannot fail**
((iii)), and the `ε_V` and `g_T` it returns **do not depend on which cosets it finds** ((iii) and Theorem 35.2(c)). So at
complement summands the non-vanishing is **no longer a computed hypothesis of the formula**: the formula is a theorem
modulo (d′), (H1), (H2′). What is still computed there: *which* cosets give a non-zero sandwich (an exact finite
computation in the faithful representation, whose success is guaranteed), the value of `λ_V` (no closed formula at
complement summands), and the decompositions (H1), (H2′) (Gram series). That the **first** coset in the order already
works — in both directions at 53/53 and 38/38 summands (35's runs; the referee's order `(δ, length, d)` likewise, R35
§3.1) — is a computed fact, a theorem only at the 12 `D_5 ω_5` summands with `n = 1` ((iv)).
[after R35b, repair 3: the `λ_V` the procedure **returns** is `λ_{ij}` for the cosets it found and depends on them
(Lemma 35.2″ (iii)); "the value of `λ_V`" is a property of the code's choice, not of `V` — so the complement `λ`'s of §3.2,
§3.3 and the agreement of complement `λ`'s in R35 §3.3 refer to the first pair (35's and R35's orders pick the same first
coset, R35b §2.3). The recursion is sound given (H1), (H2′) at `x` and recursively at `s_V`, so that the cached `g_V` is an
idempotent as in (H2) (R35b §2.3).]
[after R35b, repair 7 — **sources and split** (R35b §3.1). For `D_5 ω_5`, R35's 38/38 is 37 in
`R35_logs/idem_D5_w5_p1_ctl.log` plus 1 (type 1623) in `R35_logs/idem_D5_w5_p1_ctl_type1623_deg5.log` (lines "complement
summand: first coset works", read by the fixer; both logs end "watchdog: exit 0"). The 53 + 38 summands split as follows
(R35b's coset counts, `R35b_logs/cosets_{A5_w3,D5_w5}.log`, read by the fixer):

| summands (`sl_6 ω_3` + `D_5 ω_5`) | count | status of "the first coset gives a non-zero sandwich" |
|---|---|---|
| `n = 1` | 0 + 12 | **theorem** (Lemma 35.2″ (iv)) |
| `δ(D_0) = 0` (then the first coset **is** `D_0`, proved below) | 40 + 14 | computed — the `D_0` observation below |
| `n ≥ 2` and `δ(D_0) ≠ 0` | 13 + 12 | computed, **no structural reason known** |

(`δ(D_0) = 2` at 13 + 13 summands and `4` at 0 + 11; the 12 with `n = 1` are among these 24 of `D_5 ω_5`.) Since `D_0` is
the Bruhat minimum (below), **both** orders — 35's `(δ, d)` and R35's `(δ, length, d)` — begin with `D_0` whenever
`δ(D_0) = 0`, so at those 40 + 14 summands 35's and R35's runs are not two independent observations.]
*Is (v) a real gap? — (vi) a computed check* [computed by the fixer, `checks/35_sandwich_all.py`, logs
`35_logs/sandwich_all_A5_w3.log` (188 s) and `sandwich_all_D5_w5.log` (123 s), both "watchdog: exit 0"; parameters 1;
the formula idempotents `g_V` from the front-35 cache `35_parts/G_CASE_p1.pkl`, read-only]: at every complement summand,
all `δ = 0` sandwiches in both directions, and `β_jα_i` for every pair of non-zero ones.
[after R35b, repair 7 (R35b §3.2) — **what (vi) tests**: R35b read the script and both logs in full: a sound exact test
(an element of `g_xA` is determined by its operator on `M_x`), counts accurate. (1) It uses **35's formula `g_V`** (the
cache), so it is not independent of 35's construction (R35b's own test below uses the stored `g_V` and klrw). (2) It tests
the **non-vanishing half** of Lemma 35.2″ (iii) — `λ_{ij} ≠ 0` for every pair of non-zero sandwiches — **not the
independence half** (that the non-zero `α`'s are proportional and all `ε_{ij}` coincide), which has content only at the
3 + 3 summands with two non-zero sandwiches; R35b checked that half there exactly (below). (3) Parameters 1 only, but **the
zero pattern is the same at every unit parameter point** [proved by R35b §3.2; entered by the fixer]: the rescaling
isomorphism `F_p` of 40 Thm 40.5(c) (refereed R40) maps each `Φ_D` to a unit times `Φ_D` and `g_s` to `g_s`, and maps `g_V`
to an idempotent of `(g_{s_V}Ag_{s_V})_0 ≅ κ^{1+|S_V|}` with image `≅ P′_V`, i.e. to `g_V` itself (unique, by (H1) at
`s_V`); R35b's klrw run at generic parameters agrees.]
* Every `Φ_D` is non-zero (157 + 157 cosets in `sl_6 ω_3`, 88 + 88 in `D_5 ω_5`; Prop. 38.7).
* **Most sandwiches vanish**: exactly one non-zero sandwich in each direction at 50 of the 53 `sl_6 ω_3` summands and two
  at 3 (the summands with 4 or 6 cosets: 1 + 2); in `D_5 ω_5` exactly one at 35 of 38 (incl. the 12 with `n = 1`) and two
  at 3 (with `n = 2`). So a random `δ = 0` coset gives 0 most of the time, and "the first coset works" is a non-trivial
  computed fact, not a consequence of Lemma 35.2″.
  [after R35b (R35b §3.1 (b)): fair, but the first coset is not a random one — at 54 of the 91 summands it is the
  `≼`-minimal coset `D_0`; the genuinely unexplained cases are the 13 + 12 of the table above.]
* Every pair of non-zero sandwiches gives `β_jα_i = λg_V` with `λ ≠ 0`: 62 / 62 pairs (`λ = +1` 36, `−1` 26) and 47 / 47
  (`+1` 29, `−1` 18) — as (iii) says (a check of the arithmetic). The first coset is non-zero in both directions at 53/53
  and 38/38.
* The canonical coset `D_0` (37 Lemma 37.6) is a `δ = 0` coset `x → s_V` at 40 of 53 and 14 of 38 summands, and **its
  sandwich is non-zero at all 40 and 14** (both directions). Since `d_0` is the lexicographically smallest
  colour-preserving bijection [proved: if `d ≠ d_0` and `p` is the first position where they differ, `d(p)` is a position
  of the colour of `p` not among the first `k − 1` such positions (taken by the earlier strands of that colour), where
  `p` is the `k`-th strand of its colour, so `d(p) > d_0(p)`], `D_0` is the first coset in the order of §3.2 whenever
  `δ(D_0) = 0`. *Observation (computed, not proved):* "if `δ(D_0(x, s_V)) = 0`, then `Φ_{D_0}g_V ≠ 0` and `g_VΦ_{D_0^{−1}}
  ≠ 0`" held at every instance (40 + 14); at the other 13 + 24 summands the first coset (not `D_0`) worked.
  [after R35b, repair 7 (R35b §2.7) — the bracketed proof is correct, and **more is true: `d_0` is the Bruhat minimum of
  the colour-preserving bijections** [proved by R35b §2.7; entered by the fixer]: if a colour-preserving `w` inverts a
  same-colour pair `p < q`, then `w∘(p q) < w` is again colour-preserving; iterating ends at the colour-preserving
  bijection without same-colour inversion, `d_0`. So `D_0` is the `≼`-minimum of the double cosets and comes first in
  **every** order refining length — which is why R35's order `(δ, length, d)` also starts with `D_0` whenever
  `δ(D_0) = 0`. Confirmed by R35b on the data: `d_0` is a run-minimal representative, lexicographically below all
  representatives, the only one with `ncc = 0`, and first in both orders at all 40 + 14 summands with `δ(D_0) = 0`
  (`R35b_logs/cosets_{A5_w3,D5_w5}.log`). The observation itself stays "computed, not proved" (R35b: correctly labelled).
  Of "the other 13 + 24", the 12 `D_5 ω_5` summands with `n = 1` are covered by Lemma 35.2″ (iv); 13 + 12 remain.]

**Criterion (which `δ = 0` sandwiches vanish, from products of two push–pulls) [proved by R35b §3.1; entered by the
fixer — after R35b, repair 8 (optional); the `k = 0` analogue of 38 Prop. 38.9].** In the setting of Lemma 35.2″, write
`g_{s_V} = g_V + Σ_{W∈S_V} ε′_W` (Theorem 35.2′ (c) at `s_V`; `S_V` the other summands of `P′_{s_V}`). Then the kernel `F_0`
of `φ ↦ φg_V` on `Hom(P′_x, P′_{s_V})_0` is `⊕_W κ·ρ_W`, over the summands `W ∈ S_V` that are also summands of `P′_x`, with
`ρ_W = Φ_{x→t_W}Φ_{t_W→s_V}` (the two unique `δ = 0` push–pulls) for whole `W`, and `ρ_W = (Φ_{x→s_W}g_W)(g_WΦ_{s_W→s_V})`
(any non-zero sandwiches) for a complement `W`. Writing `ρ_W = Σ_iP_{Wi}Φ_{D_i}` in the basis of 38 Cor. 38.7′ (`P` has
`n − 1` rows), **`α_i ≠ 0` iff the `i`-th coordinate of a generator of `ker P` is non-zero**, and the non-zero `α_i` are
proportional with the ratios of that generator. Likewise for the `β_j`, with `ρ′_W = Φ_{s_V→t_W}Φ_{t_W→x}`.
*Proof:* R35b §3.1 (complete there). In short: `φ = φg_V + Σ_Wφε′_W` and `ε′_Wg_V = 0`, so `F_0 = ⊕_W Hom_0·ε′_W`; for whole
`W` (`ε′_W = a′_Wb′_W/λ′_W`) one has `Hom_0·ε′_W = Hom(P′_x, P′_{t_W})_0·b′_W`, of dimension `c_W ∈ {0, 1}` by (H1) and
spanned by `ρ_W` when `c_W = 1`; for a complement `W` the same with the sandwiches and the line of Lemma 35.2″ (i) at `W`.
Then `α_i = Φ_{D_i}g_V` is the image of `Φ_{D_i}` in the line `Hom_0/F_0`, i.e. a fixed generator times the value at
`Φ_{D_i}` of the linear form with kernel `F_0`, which spans `ker P` (38 Prop. 38.9(b), verbatim). ∎
*Scope.* "Exactly one non-zero sandwich" (50 + 35 summands) means that `ker P` is a coordinate line; two non-zero
sandwiches come from Mackey sums (`D_5 ω_5`, `U = 1574`: one row `Φ_{D_1} + Φ_{D_2}`, kernel `(1, −1)`, both sandwiches
non-zero with ratio `−1`). The coordinates of the `ρ_W` are class coefficients (the triangular solve of 40 Lemma 40.8(c)),
so the zero pattern is computable from the states alone at the 47 + 38 summands whose common summands are all whole (at 6
`sl_6 ω_3` summands a common summand is a complement, and its row needs `g_W`). **It does not prove that the first coset
works.** *Tested by R35b* (§4 (K); by exact linear algebra on test-polynomial evaluations, not by the class-coefficient
computation from the states): predicted = observed on both sides at 7/7 `D_5 ω_5` summands, and at 10/10 (`α` side) and
9/9 (`β` side) `sl_6 ω_3` summands, including the six with a complement common summand; at `sl_6 ω_3` 1042/1041 the `β`
side is undecided (test evaluations of rank 4 < 5) — 33 of 34 sides decided, all agreeing
(`R35b_logs/sandwich_{D5_w5,A5_w3}.log`, last lines read by the fixer).

*Checked by R35b with independent code and exact klrw products* [after R35b; R35b §4 — the referee's computation, not
mine; counts read by the fixer from the last lines of the logs]. `checks/R35b_sandwich.py` (imports nothing from `35_*`;
R35's polynomial library and R35's exact klrw element builder over `ℚ[parameters]`, klrw through `alg.py`; the
**stored** klrw idempotent `g_V` of 26, not this file's formula) at 7 `D_5 ω_5` and 10 `sl_6 ω_3` complement summands —
all 3 + 3 with two non-zero sandwiches among them, 2 + 2 of the unexplained row of the table above, and the six `sl_6 ω_3`
summands with a complement common summand: the zero patterns of the sandwiches **as klrw elements** (generic parameters)
= on the test polynomials = check (vi), at 7/7 and 10/10 (66 vanishing sandwiches in all, 5 + 5 and 28 + 28);
`β_jα_i == λ_{ij}g_V` exactly for 16/16 and 19/19 pairs of non-zero sandwiches; `ε_{ij} == ε_{first}` **exactly, as
elements**, 9/9 and 9/9 (every other pair at the 3 + 3 two-sandwich summands); `ε_{ij}² == ε_{ij}` 16/16 and 19/19; the
full `g_U` built with every choice of pair equals the stored `g_U` 16/16 and 19/19; controls (`ε_V` omitted; its sign
flipped) detected 7/7 + 7/7 and 4/4 + 4/4 (`R35b_logs/sandwich_D5_w5.log`, 110 s, 0.35 GB; `sandwich_A5_w3.log`, 335 s,
0.32 GB; both "watchdog: exit 0"). With parameters kept (R35b §4 (P)): `λ_{ij} = λ_{00}(−m)^{i+j}` at the three `D_5 ω_5`
two-sandwich summands and `λ_{ij} = λ_{00}m^{i+j}` at the three `sl_6 ω_3` ones, with one Laurent monomial `m` per summand
(e.g. `D_5 ω_5` 1574/1573: `λ_{00} = r_3t_{32}`, `m = r_3²t_{34}t_{35}`; `sl_6 ω_3` 1052/1050: `λ_{00} = r_3t_{32}`,
`m = r_4t_{45}`), as `λ_{ij} = c_ic′_jλ_0` predicts (Lemma 35.2″ (iii)). This also builds, at the element
level in klrw and for every choice of pair, 4 of the 47 `sl_6 ω_3` and 7 of the 38 `D_5 ω_5` complements with a complement
summand, which R35 §3.2 had not built.

**Proposition 35.4′ (Proposition 35.4 after R38).** Setting of Prop. 35.4: `T` cut from `x` as in Theorem 35.2′ ((H1),
(H2′)); `V ∉ S ∪ {T}` with state `y` — a whole state of `V`, or a state from which `V` is cut as in Theorem 35.2′ — and
idempotent `g_V`; `[q^1]C′_{VT} = 1` ((F5) of 26, computed).
(a) as in Prop. 35.4 (R35 §2.5: correct) — no coset `y → x` (or `x → y`) has `δ ≤ 0`.
(b′) [**as confirmed by R38 §2 (iv)**] The `Φ_D`, `D: y → x` with `δ(D) = 1`, are a basis of `Hom(P′_y, P′_x)_1`, **with
     no hypothesis on `ncc`** (38 Cor. 38.7′ with `k = 1`; "no `δ < 1`" is (a)); likewise `x → y`.
(c′) [**proved here after R38; refereed by R35b (§2.4): correct as stated** — after R35b; until then tagged "not
     refereed in this combined form" — it combines R35 §2.5 ("the existence clause of (c)
     needs exactly the spanning of (b)") with R38 §2 (iv) ("(b) holds without `ncc = 0`")]
     `α_{VT} = κ_D^{−1}·g_VΦ_Dg_T` for every `D` with `g_VΦ_Dg_T ≠ 0` (R35: unconditionally correct), **and such `D` exist
     at every arrow**, in both directions.
*Proof of (c′).* `φ ↦ g_Vφg_T` maps `Hom(P′_y, P′_x)_1` onto `Hom(P′_V, P′_T)_1` (the projection to the `(V, T)` block,
Prop. 35.4(c); R35 §2.5: correct), which is non-zero (`[q^1]C′_{VT} = 1`; for existence `≥ 1` suffices). By (b′) the `Φ_D`
span the source, so their images span the non-zero target, and some `g_VΦ_Dg_T ≠ 0`. The same with `x → y` and
`g_Tφg_V`. ∎
So the existence clause, proved in the first version only at the arrows with a single `δ = 1` coset that is `D_0`
(**576 of 2246** in `sl_6 ω_3`, **794 of 1970** in `D_5 ω_5`; R35 E2, `R35_logs/d0.log`), now holds at **all 2246 + 1970**
arrows (modulo positivity and (F5)).
[after R35b, repair 5 — **wording corrected** (R35b §2.4): read "(modulo positivity and the computed (H1), (H2′) at `x`
and at `y` — true at 26's source states, §3.1; (F5) is not needed for existence, only for '`= κ_D·α_{VT}`')". Existence
needs only `[q¹]C′_{VT} ≥ 1`, as the proof of (c′) says; (F5) (`= 1`) is needed only for "every non-zero sandwich is
`κ_D·α_{VT}`". The first wording, "(modulo positivity and (F5))", named an input existence does not use and omitted two
that it does.] What remains computed for the maps: *which* cosets give `Z_D ≠ 0` (a criterion in
terms of products of two push–pulls is 38 Prop. 38.9 — (a), (b) refereed correct, (c) with the hypothesis that the
adjacent summands are whole; not developed here), the values `κ_D ∈ {0, ±1}`, and Rule SHORT (`κ = 1` at the rule's coset,
a statement about klrw's normal forms, §5.1).

*Remark (3) after Theorem 35.2, corrected* (R38 §2 (iii), §7 item 1): see the marked text there — (H3) was used for
`Φ ≠ 0`, for the basis in (b) and for the closed formula of `λ_V`; after R38 only the last use remains.

*The `D_6 ω_6` cover (§7)* is the case (a′) with `ncc(d_V) = 1` (R38 §2 (iii) names it): `a, b ≠ 0` by Prop. 38.7,
`ba = λg_t` with `λ ≠ 0` by the pairing argument; so **`λ ≠ 0` is no longer a computed input**; its value is computed
(§7; confirmed by the referee with three reduced words and in klrw).
[after R35b: correct (R35b §2.6) — (H1) at `s_c` from `[q^0]G_{s_cs_c} = 2` with no negative exponent (26 Lemma 26.8, whose
hypothesis is now a theorem by 30) and `[q^0]G_{s_ct} = 1`.]

*What R38's account does not cover, and is not claimed here:* Prop. 35.3 (leading states with shifted slots). Cor. 38.7′
is a statement about the **lowest** degree `k` occurring between two states; at a shifted pair `P′_V⟨1⟩ ⊕ P′_V⟨−1⟩` the
maps of balanced degree `+1` (`b` of the slot `(V, +1)`, `a` of `(V, −1)`) are not in the lowest degree (there is a
`δ = −1` coset, whose dotted elements contribute in degree `+1`, §4), so Cor. 38.7′ says nothing about them; the
existence of `a_j, b_j` among push–pulls (times one dot) stays computed (§4, "Existence of `a_j, b_j` …"; P35.5).
[after R35b: correct (R35b §2.6); 40 Lemma 40.8(a) does not cover these maps either (it needs `δ ≥ k − 1 = 0` for maps of
degree `k = 1`, and there is a `δ = −1` coset).]

*Scope at `D_6 ω_6`: multiplicities and shifts* [after R35b; from R35b §5 — see "Without (H1)/(H2′)" after Lemma 35.2″;
argued there, not tested, nothing computed at `D_6 ω_6`]. The statements of §2′ are proved only where their hypotheses
hold, and at `D_6 ω_6` (where front 42, in progress and not read here, prepares states with multiplicities and shifts —
R35b §1, from its STATUS row) they must be checked state by state: (1) at a state `x` with every summand once in degree 0
((H1)) and, for complement summands, `s_V` with all summands in degree 0 ((H2′)), Theorem 35.2′ and Lemma 35.2″ apply as
they stand — e.g. the cover state `s_c` of §7 (two summands, `P′_t` whole: Theorem 35.2′ (a′)); (2) if a summand `V ≠ T` has
multiplicity `c ≥ 2` in `P′_x`, the single-pair procedure (`split_summand`) **must not be used** — the matrix version
(`split_multi`, canonical) is the correct one, and it has never been run on data; if `T` itself has multiplicity `≥ 2` the
formula does not cut `P′_T` without a non-canonical choice; (3) if `P′_x` has shifted summands, nothing of Lemma 35.2″
survives and only Prop. 35.3 (non-canonical, existence of the maps computed) is available; (4) if only `P′_{s_V}` has shifted
summands (complements cut at leading states), Lemma 35.2″ survives with (H2′) weakened to "(H2) and every coset `x → s_V`
has `δ ≥ −1`" (a finite check), and `ε_V` is still canonical; (5) for the arrows (e.g. the 124 arrows out of the cover),
Prop. 35.4′ (c′) is proved under its hypotheses (each end whole or cut as in Theorem 35.2′); if a shifted summand at `y`
or `x` adjacent to the other end produces a `δ = −1` coset `y → x`, neither 38 Cor. 38.7′ nor 40 Lemma 40.8(a) applies and
the existence of a non-zero `δ = 1` sandwich is **not proved** — and (F5) is not computed at `D_6 ω_6` (§7).

## 3. sl_6 ω_3: the decompositions, and the formula against the stored idempotents

### 3.1 Which other summands occur [computed: `checks/35_decomp.py A5_w3`, log `35_logs/decomp_A5_w3.log`, data `35_data/decomp_A5_w3.json`; Gram series only]

For each of the 117 complement types `U`, at two states: 26's **source state** `x` (the state 26 cut
the stored `g_U` from; 26 canon) and 29's **leading state** `l` (Def. 29.2, 29's natural order;
`29_data/tri_A5_w3_V2.json.gz`, mapped to the stored indexing by `[q^0]⟨b, b′⟩ = δ`, a permutation).
In all 117 cases the source state and the leading state are **different** states.

| | source states (26) | leading states (29) |
|---|---|---|
| other summands per type | 1–9 (3, 30, 23, 31, 16, 5, 6, 0, 3 types with 1, …, 9) | 1–9 |
| whole summands, multiplicity `1` (degree 0) | 382 | 425 |
| whole summands, multiplicity `q + q^{-1}` | 0 | 15 (in 8 types: 1045, 1046, 1065, 1067, 1068, 1095, 1108, 1118) |
| complement summands (all multiplicity `1`) | 53 (in 47 types) | 51 (in 45 types) |
| other multiplicities (`≥ 2` in one degree, shifts `≥ 2`) | none | none |
| whole summand: `#{δ = 0 cosets} = [q^0]c_V`, none with `δ < 0`, `ncc = 0` | 382 of 382 | 417 of 425; the 15 shifted ones have one `δ = −1` coset (`ncc = 0`); in the 8 types above one whole summand has a second `δ = 0` coset, with `ncc = 2` (it is accounted for by the shifted neighbour: `[q^0]G_{lt} = c_V(0) + Σ_W [q^1]C′_{VW}[q^{-1}]c_W`) |

So at the **source states every hypothesis of Theorem 35.2 holds** ((H1) by the table, (H3) for the
whole summands; for the complement summands (H3) is checked in §3.2), with a recursion: 70 complements
have only whole summands, 38 need one level of recursion, 9 two levels.
[after R35, E1 — **"(H3) … checked in §3.2" is wrong**: §3.2 did not record (H3) at complement summands, and (H3)
**fails at all 53** (each has a `δ = 0` coset `x → s_V` with a same-colour inversion; at 13 of them both or all `δ = 0`
cosets have one, i.e. `D_0` is not a `δ = 0` coset — R35 §2.2, `R35_logs/h3.log`; structurally by 37 Lemma 37.6 as soon
as there are two `δ = 0` cosets, which is the case at all 53). So (H1), (H2′) and (H3) for the whole summands hold at
the source states; at the complement summands the non-vanishing of the sandwiches was a computed input in the first
version (it held at all 53, §3.2). (H2′) holds because every `s_V` is itself a 26 source state, with all summands in
degree 0 (table). [after R38: (H3) at complement summands is no longer needed; Theorem 35.2′ applies as it stands at
all 117 source states; §2′.]] At the **leading states**
Theorem 35.2 applies to the 109 types without shifted summands (with the recursion); the 8 others need
the triangular version of §4.

### 3.0 The sl_3 model [computed: `checks/35_model.py`, log `35_logs/model.log`; all parameters kept]

sl_3, black strands `1, 2, 1`, no red strand, `x = (1,2,1)`: the only double coset `x → t = (1,1,2)` has `δ = 0`,
`ncc = 0`; `λ = −r_1t_{12}` from the operator of `ba` and from the Gysin formula; `g_T = e − ab/λ = ψ_1ψ_2ψ_1/(r_1t_{12})`
and `ε = −ψ_2ψ_1ψ_2/(r_1t_{12})` exactly, both idempotent, orthogonal; splitting off `(2,1,1)` instead gives
`λ′ = +r_1t_{12}` and `e − ε′ = −ψ_2ψ_1ψ_2/(r_1t_{12})`. Controls (sign of `λ` flipped; the other summand used in place of
`(1,1,2)`) detected. So the general formula reproduces the classical decomposition of `e_{121}`.

### 3.2 The formula against the stored idempotents [computed: `checks/35_idem.py A5_w3 --controls`, log `35_logs/idem_A5_w3_p1_ctl.log`, data `35_data/idem_A5_w3_p1_0_117_ctl.json`; 678 s, 0.30 GB; parameters 1]

The formula of Theorem 35.2, from 26's source states, with the recursion for complement summands (`a_V = Φ_Dg_V`,
`b_V = g_VΦ_{D′}` with the first `δ = 0` cosets giving non-zero sandwiches), computed in the polynomial
representation (no KLRW product), compared with the operator of the stored klrw element `g_json` on `M_x`:
* **`g_U(formula) = g_U(stored)` exactly for all 117 complement types**; all 117 idempotent.
* whole summands: 382; `λ_V = +1` (186) or `−1` (196) at parameters 1; **the closed Gysin formula equals `λ_V` at all
  382**; every `δ = 0` move inversion-free ((H3)).
* complement summands: 53; `λ_V = +1` (27) or `−1` (26). There are 2–6 double cosets `x → s_V` (and as many back)
  with `δ = 0` (24 × 3, 19 × 2, 5 × 4, 3 × 5, 2 × 6), as Theorem 35.2(b) says (`[q^0]G_{x s_V}` = number of common
  summands); **in all 53 the first coset in each direction (order of `35_lib.cosets_upto`: by `δ`, then `d`
  lexicographically) already gives a non-zero sandwich** and `b_Va_V = λ_Vg_V`. (H3) for these cosets was not
  recorded; the non-vanishing that (H3) would guarantee was computed instead.
  [after R35, E1: (H3) **fails at all 53** (`R35_logs/h3.log`), so this non-vanishing was a computed input of the
  first version, not a consequence of the theorem; the referee confirmed it with his own code and his own coset order
  (first coset works in both directions at 53/53, `R35_logs/idem_A5_w3_p1_ctl.log`). (The fixer re-read 35's data
  `35_data/idem_A5_w3_p1_0_117_ctl.json`: `a_coset = b_coset = 0` at all 53.)] [after R38: the *existence* of a coset
  with non-zero sandwich in each direction, and `λ_V ≠ 0` for every such pair, are now a theorem (Lemma 35.2″ (ii),
  (iii)); that the **first** coset works is still computed — and not automatic: at 50 of the 53 summands exactly one
  `δ = 0` coset has a non-zero sandwich in each direction (§2′ (vi)).] [after R35b: the counts `λ_V = +1` (27) / `−1` (26)
  are those of the pair chosen here (the first one); `λ_V` at a complement summand depends on the pair, `ε_V` does not
  (Lemma 35.2″ (iii)). The split of the 53 by why the first coset works (`D_0` at 40; no structural reason at 13): §2′.]
* negative controls: `λ_V` doubled for one summand: detected 435/435; one summand omitted: 435/435; the push–pull of a
  `δ = 2` coset in place of the `δ = 0` one: 206/206 (176 summands have no `δ = 2` coset).
By Remark (1) after Theorem 35.2 equality is forced once (H1)–(H3) hold; what this run adds is that the inputs are as
stated (decomposition, cosets, non-vanishing), and a check of both computations (26's klrw construction and mine).
[after R35 (R35 §8.2): (H3) does not hold at complement summands; in the first version equality is forced once (H1)
holds and the sandwiches are non-zero. After R38: once (H1) and (H2′) hold (Theorem 35.2′, Lemma 35.2″).]

### 3.3 The splitting scalars with all parameters kept [computed: `checks/35_idem.py A5_w3 --keep`, log `35_logs/idem_A5_w3_params.log`, data `35_data/idem_A5_w3_params_0_117.json`; `checks/35_lamrule.py`, log `35_logs/lamrule_A5_w3.log`]

With `r_c, t_{cc′}, u_k` kept as indeterminates: again `g_U(formula) = g_U(stored)` for all 117 (over `ℚ(params)`, the
stored elements read with their Laurent monomials), all idempotent; the closed Gysin formula equals `λ_V` at all 382
whole summands. **Every `λ_V` (whole and complement summands) is a signed monomial** in `r, t, u`, e.g. `−r_3^3u_3t_{32}^2`,
`r_2r_3t_{21}t_{32}`, `r_3^3r_4u_3^2t_{32}t_{45}`. [after R35b: at complement summands this is the `λ_V` of the pair the
code chose (the first one); other non-zero pairs give `λ_{ij} = c_ic′_jλ_0`, differing by Laurent monomials (R35b §4,
exact in klrw at the 3 + 3 two-sandwich summands); Lemma 35.2″ (iii).] A rule for them:

**Lemma 35.5 (the splitting scalar of a pure split) [proved].** In Theorem 35.2(a) suppose the move `d′ = d_V^{-1}:
t → x` merges nothing (`f_x = 0`: every run of `x` receives strands from one run of `t` only). Call a strand of `t`
*integrated* if its run of `t` is cut into `≥ 2` pieces by `d′`, and for such a run `R` let `f_R` = number of pairs of
`R` in different pieces (`Σ_R f_R = f_t`). The bigons of the move are the pairs `p < q` of `t` inverted by `d′` with
`Q_{t_pt_q} ≠ 1`; write `Q = c_p y_p + c_q y_q` (`c_p = t_{t_pt_q}`, `c_q = t_{t_qt_p}`; for a red pair only the black
strand's `u_k`). An *assignment* `A` chooses for every bigon one of its strands that is integrated, such that every split
run `R` is chosen exactly `f_R` times. Then
  **`λ_V = r^{f_t} · Σ_A (Π_{bigons} c_{A(bigon)}) · π̃^t(Π_{bigons} y_{A(bigon)})`**,
where `π̃^t(h) := |S_K|^{-1} Σ_{w ∈ S_t} w(h/e^t_K)` (the linear extension of the Gysin map `π^t_*` to all polynomials;
`= ∂_{w_0}(hΔ_K)/|S_K|` run by run, a polynomial of degree `deg h − f_t`), so each `π̃^t(monomial)` is a rational number.
*Proof.* `λ_V = r^{f_t}π^t_*(E_{tx})` (Lemma 35.1(c) with `e^x_K = 1`), and `π^t_*(E) = π̃^t(E)` because `E` is
piece-symmetric. `π̃^t = Π_R π̃^R` over the split runs (disjoint variables); `π̃^R` is linear over polynomials in the
other variables and lowers the degree in the variables of `R` by `f_R`, so it kills every polynomial of degree `< f_R`
in them. Expand `E = Π (c_py_p + c_qy_q)` (with the factors of red pairs) into monomials: as the total degree is
`ess = f_t` (`δ = 0`, `ncc = 0`), a monomial survives only if it has degree exactly `f_R` in the variables of every split
run, i.e. it comes from an assignment. ∎
**[computed]** At sl_6 ω_3 all 382 moves are pure splits (no merge), and the lemma's value equals `λ_V` at all 382:
344 have exactly one assignment, 38 have two, one of which has integral 0; every non-zero integral is `±1` (186 `+1`, 196
`−1`). (A first version of the analysis summed over coset representatives instead of `π̃`, which is not well defined
on non-symmetric monomials; it gave the same numbers; log `lamrule_A5_w3_v1_coset_sum.log`.) So at sl_6 ω_3 **`λ_V = ± r^{f_t} · Π_{bigons} c_{A(bigon)}`** for the unique contributing assignment, the sign
being that Gysin integral. (The simpler rule "take the coefficient of the strand whose run is split" decides only 148
of the 382 moves — all correctly — the others have a bigon between two integrated strands, where the run counts decide.)
[after R35: the scalars with parameters kept were **confirmed independently by the referee** — `λ_V` = this file's value
at all 382 + 291 whole summands, and at the complement summands of samples of 30 + 15 types (§3.5). Lemma 35.5 itself was
checked as a proof (R35 §2.4: correct; hypotheses `ncc = 0`, `f_x = 0`, both stated); its assignment sums were not
recomputed by the referee. After R38: Lemma 35.5 still needs `ncc(d_V) = 0` (it rests on the closed formula).]

### 3.4 Further checks on sl_6 ω_3 — NOT RUN at hand-back

Written and queued behind the D_5 ω_5 battery (`<scratchpad>/35_parts/run_A5_extra.sh`, waits for
`35_logs/battery_D5_w5b.done`), not run at hand-back because the machine was mostly asleep from about 16:45 (§ RESUME
NOTES): `35_klrw.py A5_w3 12` (the formula idempotents of 12 complements built as klrw elements over the Laurent ring
and compared with the stored ones — an element-level check independent of the polynomial representation);
`35_idem.py A5_w3 --generic` (the code path for multiplicities `≥ 2`, `split_multi`, which never occurred in the data);
`35_arrows_ctl.py A5_w3 200` (negative controls for Rule SHORT: idempotent left out, twice the element, longest
non-zero coset). Their logs will be `35_logs/{klrw,idem_A5_w3_generic,arrows_ctl}_A5_w3.log` if they run.
[after R35: still not run by me (no new computation in this revision; the logs above do not exist). **The element-level
klrw check was done by the referee with his own code** (`R35_klrw.py`): the formula idempotents as klrw elements over
the Laurent ring, equal **term by term** to the stored `g_json` at **all 70** `sl_6 ω_3` complements whose source
summands are all whole (and all 38 of `D_5 ω_5`), with controls — §3.5 below; the 47 + 38 complements with a
complement summand were not built in klrw (they would need the recursion as klrw elements). For negative controls of
Rule SHORT that can fail, the referee's "Rule LONG" (longest non-zero coset) fails exactly at the 20 decisive arrows
(§3.5, §5.1). The `split_multi` path (multiplicities `≥ 2`) remains untested; it never occurs in the data.]

### 3.5 Confirmed independently by the referee [after R35; R35 §§1, 3, 7 — the referee's work, with his own code, not mine]

Own code of the referee (`checks/R35_lib.py` and `R35_*.py`; imports nothing from `35_*`, `R32_lib`, `26_*`, `32_*`): a
polynomial representation that applies elements to explicit polynomials letter by letter (a different method from
`R32_lib`), own double cosets, run-minimal representatives, `δ`, `ncc`, block reversal, and a **different reduced word**
for `ψ_d` (right insertion). Validated before use (`R35_logs/selftest.log` (*): the relations, incl. braid defects, on
random (state, polynomial) pairs of types `A_5`, `D_5` — e.g. 400 + 396 bigon tests, 376 + 373 exact braid relations,
20 + 19 braid defects `(c, c′, c)`, 0 failures, wrong-sign controls detected; the run idempotents equal 26's stored ones on non-symmetric polynomials, 0 mismatches in 75 + 75; the
stored complement idempotents lie in `g_xAg_x`, 24 + 24 tests). Equality on test polynomials was turned into equality
of elements by checking that the tests see every coordinate of `κ^{1+|S|}` (R35 §1). Each count below was read by the
fixer from the last lines of the log named; logs marked (*) have no watchdog line (run outside the watchdog; complete
output).
* **Theorem 35.2, formula = stored** (R35 §3.1): `sl_6 ω_3` **117/117** (`R35_logs/idem_A5_w3_p1_ctl.log`, 5428 s,
  "exit 0": (H1) certified by own coset counts 117/117, formula = stored and idempotent 117/117, every summand coordinate
  seen 117/117); `D_5 ω_5` **76/76** (`idem_D5_w5_p1_ctl.log`, 11 721 s: 75/75, the type 1623 not built there because of
  the test set — "FORMULA FAILED" 1 in that log; rerun with test polynomials of degree `≤ 5`,
  `idem_D5_w5_p1_ctl_type1623_deg5.log`, 186 s: formula = stored). Whole summands 382 / 286 + 5, each with exactly one
  coset `δ ≤ 0`, `δ = 0`, `ncc = 0`; complement summands 53 / 37 + 1, (H3) fails at all, the first coset (referee's order
  `(δ, length, d)`) works in both directions at all; `λ_V` counts as in §3.2 / P35.2 (`sl_6`: whole `+1` 186, `−1` 196,
  complement 27 / 26). Controls (`λ` doubled, summand omitted) 435/435 and 323/323 + 6/6 detected; the referee's third
  control (`δ = 2` coset) was broken in the `sl_6` run (R35 §3.1) and is reported only for `D_5` (60/60, and 1/1 in
  the rerun of 1623).
* **Element level in klrw** (R35 §3.2; `klrw_A5_w3.log`, `klrw_D5_w5.log` (*)): for every complement whose source
  summands are all whole — **70 of 117** and **38 of 76** — `g_x − Σ_V a_Vb_V/λ_V` built **as a klrw element over
  `ℚ[params^{±1}]`** (all parameters kept, right-insertion words, run idempotents in 26's stored form; `λ_V` taken from the
  referee's representation) equals the stored `g_json` **term by term in klrw's normal form**: "element-level equality in
  klrw: 70 of 70", "38 of 38". Controls: one `λ` negated — non-zero difference 70/70, 38/38; one summand omitted — 67/67,
  34/34 (types with `|S| ≥ 2`).
* **Scalars with parameters kept** (R35 §3.3): at **all whole summands**, `ba` acts as a constant, a signed monomial, and
  **`λ_V` = this file's value at 382/382 and 291/291** (`lam_A5_w3.log`, `lam_D5_w5.log`, "exit 0"; e.g. `U = 1554`,
  `V = 952`: `−r_2r_3^2r_4u_4t_{21}t_{32}t_{34}`). With the full formula on random samples of 30 + 15 complements
  (`idem_A5_w3_params_sample30.log`, `idem_D5_w5_params_sample15.log`): formula = stored over `ℚ(params)` 30/30, 15/15;
  every `λ_V` a signed monomial and equal to this file's: whole 95/95 + 55/55, complement 17/17 + 6/6 (`cmp_lambda.log`
  (*)) — for complement summands not forced, since cosets and words differ.
* **Rule SHORT** (R35 §3.4): own cosets, idempotents and push–pulls; `κ_D` from one test polynomial with `f·α ≠ 0`
  (exact, `Hom¹` a line). `sl_6 ω_3`: 60 random arrows + this file's 58 "shortest gives 0" arrows
  (`arrows_A5_w3_sample60_zero35.log`; 109 of 116 decided, 7 skipped for the test set) and a rerun on **all 58 + 20
  decisive arrows** with tests of degree `≤ 5` (`arrows_A5_w3_zero35_minus35_deg5.log`, 825 s): **78/78 decided, no tie
  among the non-zero cosets, `κ = 1` at the rule's coset at 78/78**; of the 58: 22 with every minimal coset zero, 36 with
  a zero/non-zero tie (E4); control **Rule LONG gives `κ = −1` at 20 of the 56 arrows with two or more non-zero cosets**
  (so the rule is discriminated from its opposite exactly at the 20 arrows with a `κ = −1` coset). In all **135 distinct
  `sl_6 ω_3` arrows** (109 + 78 − 52). `D_5 ω_5`: 60 random arrows (`arrows_D5_w5_sample60_v2.log`): 60/60 decided, no
  tie, `κ = 1` at 60/60; Rule LONG `κ = −1` at 4 of 6 arrows with `≥ 2` non-zero cosets.
* **The `D_6 ω_6` cover** (R35 §§3.5, 3.8): own coset enumeration reproduces `[q^0]G_{s_cs_c} = 2`, `[q^0]G_{s_ct} = 1`,
  the 72 cosets `s_c → t` with `δ`-histogram `0:1, 2:7, 4:17, 6:22, 8:17, 10:7`, this file's `d` (`ncc = 1`, length 21) and
  printed words; **`λ = 2·r_3^3r_4^3r_5r_6t_{32}^2t_{34}t_{43}t_{45}t_{46}t_{54}t_{64}` for three different reduced words**
  (this file's bubble sort, right insertion, a random one), `λ = 2` at parameters 1 (`d6.log` (*)); idempotency and
  controls (`λ → −λ`, the 7 `δ = 2` cosets) detected. **In klrw at 17 positions, all parameters kept: `b·a = λ·g_t`
  exactly, as elements** (`klrw_d6.log`, 3 s, "exit 0"; control detected).
* **Leading states** (R35 §3.6): shifted pairs — exactly one `δ = −1` coset and none `δ = +1` in either direction at
  28/28 (`D_5`) and 15/15 (`sl_6`); leading-state idempotents without shifted slots at random samples of 10 + 10 types:
  idempotent and isomorphic to the stored complement 10/10 + 10/10 (`lead_A5_w3_sample10_v2.log`,
  `lead_D5_w5_sample10_v2.log`). The 15 + 8 types with shifted slots were not rebuilt with the referee's code.
* **2-cycles** (R35 §3.7; a different certificate: `D(T)` must annihilate the evaluated 2-cycles and the rank must be
  `|N(T)| − dim D(T)`): certificate holds at the complement types 1606, 1618 of `D_5 ω_5` (`cycles_D5_w5_C_only1606_1618.log`)
  and at the whole types 173, 816 (`cycles_D5_w5_W_sample4_v2_crashed_arrow_1570_875_untested.log`, which then stopped at
  875). A larger sample was killed for memory. `sl_6 ω_3` §6.1 was not re-run.
* **Proofs read line by line** (R35 §2): Lemma 35.1 (a)–(c) correct, (d) correct and vacuous; Theorem 35.2 correct as a
  conditional statement (E1, E3); Prop. 35.3, Lemma 35.5, Certificate 35.6 correct; Prop. 35.4 (a) correct, (b), (c) as
  in E2; §7 correct as stated; 37 Lemma 37.6 checked by hand and on the data (`d0.log` (*)).

### 3.6 Computed by the referee, not by me [after R35; R35 §§2.5′, 3.9, 4 — results that are not this file's]

* **(H3) at complement summands** (`R35_h3.py`, `R35_logs/h3.log` (*)): fails at **53/53** (`sl_6 ω_3`) and **38/38**
  (`D_5 ω_5`); distribution of `δ = 0` cosets `x → s_V` and of those with an inversion in the log (e.g. `sl_6`: 2 cosets,
  1 with inversion, 7; 2 / 2, 12; 3 / 2, 24; …; `D_5`: 1 / 1, 12). No coset with `δ < 0` at any of them.
* **37 Lemma 37.6 on the data** (`R35_d0.py`, `d0.log` (*)): exactly one inversion-free coset, `D_0`, at all 435 + 329
  (source state, summand) pairs, all 2246 + 1970 arrows with a complement end and 2000 + 2000 random pairs of states;
  arrows with a single `δ = 1` coset that is `D_0`: **576 / 794**; with a single coset that is not `D_0`: 498 / 372; with two
  or more: 1172 / 804; whole summands: the unique `δ = 0` coset is `D_0` at 382 / 291; complement summands: `≥ 2` cosets at
  53 / 26, a single coset that is not `D_0` at 0 / 12.
* **Spanning by exact ranks** (`R35_span.py`, `span_{A5_w3,D5_w5}_v2.log`, "exit 0"; first runs with tests of degree
  `≤ 4` left 1 + 3 summands and 7 + 2 arrows undecided — "independent: False" there means only "rank deficient on these
  tests", `span_*.log`): the push–pulls `Φ_D` of all `δ = 0` cosets `x → s_V`
  are linearly independent, hence a basis of `Hom(P′_x, P′_{s_V})_0`, at **53/53** (2–6 cosets) and **38/38** (1–5
  cosets) complement summands; at random arrows with two or more `δ = 1` cosets the `Φ_D` are a basis of `Hom^1` at
  **60/60** (of 1172) and **60/60** (of 804); every single `Φ_D` non-zero, also with up to 5 same-colour inversions.
  [after R38: a theorem now (38 Cor. 38.7′; §2′); these ranks are a confirmation.]
* **The blind test P35.4–P35.6** with this file's scripts (Predictions section).
* **Git facts** for the blind status (Predictions section, E8).

## 4. Leading states: shifted summands (the triangular version)

**Proposition 35.3 (splitting with shifted summands) [proved, modulo 30 Thm 30.1(d′)].** Let `x` be a state and
`m_x = b_T + Σ_j b_{V_j}q^{k_j}`, one *slot* `j = (V_j, k_j)` per copy of `P'_{V_j}⟨k_j⟩`, all `V_j ≠ T`, and no two
slots with the same type in the same degree. Let `a_j ∈ Hom(P'_x, P'_{V_j})_{−k_j}`, `b_j ∈ Hom(P'_{V_j}, P'_x)_{k_j}`
(elements of `g_xAg_{V_j}`, `g_{V_j}Ag_x`; `g_{V_j}` the idempotent of `V_j`) with `b_ja_j = λ_jg_{V_j}`, `λ_j ≠ 0`. Put
`N_{ij} := b_ia_j ∈ Hom(P'_{V_i}, P'_{V_j})_{k_i−k_j}`. Then `N_{ij} = 0` if `k_i < k_j`, or `k_i = k_j` and `i ≠ j`; so
`N = Λ + U` (`Λ = diag(λ_j g_{V_j})`, `U` nilpotent: strictly triangular for the order by decreasing `k`), `N` is
invertible with `N^{-1} = Σ_{m ≥ 0}(−Λ^{-1}U)^mΛ^{-1}` (a finite sum), and
  **`g_T := g_x − Σ_{i,j} a_j (N^{-1})_{ji} b_i`**
is an idempotent of `(g_xAg_x)_0` with `Ag_T⟨N_x⟩ ≅ P'_T`. If all `k_j = 0` this is Theorem 35.2 (`U = 0`).
*Proof.* `Hom(P'_V, P'_W)_k = 0` for `k < 0`, and for `k = 0`, `V ≠ W` (positivity); this gives the vanishing of
`N_{ij}`. With `Y = ⊕_j P'_{V_j}⟨k_j⟩`, `α = (a_j): P'_x → Y`, `β = (b_i): Y → P'_x`, "first `β`, then `α`" is `N`
(right action), and `ε = αN^{-1}β` satisfies `ε² = αN^{-1}(βα)N^{-1}β = ε`; `β` is a split injection (`β·α·N^{-1} = 1_Y`),
so `Im ε ≅ Y`, `P'_x = Im ε ⊕ Im(1 − ε)` and `[Im(1 − ε)] = m_x − [Y] = b_T`; graded Krull–Schmidt and the linear
independence of the classes of the indecomposable projectives give `Im(1−ε) ≅ P'_T`. ∎
*Existence of `a_j, b_j` among push–pull elements* is not proved in general (the push–pull elements of the
`δ = −k_j` cosets need not span `Hom(P'_x, P'_{V_j})_{−k_j}` when cosets with `δ < −k_j` exist: those contribute with
dots); it is **computed** below: in every slot the first suitable pair of push–pull elements (in the order of
`35_lib.cosets_upto`) is found and recorded. Unlike Theorem 35.2, `g_T` here is **not canonical** (when `T` is
adjacent to a slot `(V, −1)`, `Hom(P'_T, P'_V⟨−1⟩)_0 = Hom(P'_T,P'_V)_1 ≠ 0` and degree-0 idempotents with image
`≅ P'_T` are only unique up to conjugation); it is compared with the stored idempotent by an isomorphism test.

### 4.1 sl_6 ω_3 [computed: `checks/35_lead.py A5_w3`; logs `35_logs/lead_A5_w3_v1_no_dot_candidates.log` (first run), `35_logs/lead_A5_w3.log` (second run); data `35_data/lead_A5_w3_p1{_v1,}.json`; parameters 1]

Complement idempotents cut from the **leading states** (29 Def. 29.2, natural order), complement summands recursively
from their own leading states, compared with the stored idempotents (other states) by the isomorphism test
(`u = g^{lead}Φ_Dg^{stored}`, `v = g^{stored}Φ_{D′}g^{lead}` for the first `δ = 0` cosets with non-zero result; `uv = c·g^{lead}`,
`c ≠ 0` proves `Ag^{lead} ≅ Ag^{stored}` up to shift, both being indecomposable with `End_0 = κ`).
*First run:* candidates for `a_j, b_j` only push–pulls of cosets with `δ = ∓k_j`. **103 of the 117 built; all 103
idempotent and isomorphic to the stored complement** (`c = ±1`); `N` diagonal for all 103 (no shifted slots there);
`λ_j = ±1` (whole slots 180 + 180, complement slots 23 + 22); the first coset pair always works. **Not built: the 8 types
with a shifted summand** (1045, 1046, 1065, 1067, 1068, 1095, 1108, 1118 — at the slot `(V, +1)` no `δ = +1` push–pull `b`
pairs non-trivially with the `δ = −1` push–pull `a`) and 6 types whose leading state contains one of them. As
anticipated in Prop. 35.3, a map of balanced degree `+1` can also come from a `δ = −1` coset times a dot (the `q²` term
of `H_D` in 26 Lemma 26.2).
*Second run* (dot at the target end only) stopped at type 1045 (`…_v2_stopped_dot_at_target_only.log`): the slot
`(V, −1)` needs the dot at the source end. *Third run* (`lead_A5_w3.log`, 1671 s, 0.31 GB): **all 117 leading-state
idempotents built; all 117 idempotent and isomorphic to the stored complements** (`c = ±1`). Structure found:
* every shifted pair `P′_V⟨1⟩ ⊕ P′_V⟨−1⟩` (15 pairs in the 8 types) comes with **exactly one** double coset `D: l → t_V`
  with `δ = −1` and **no** coset with `δ = +1` in either direction; the four maps are
  `a_{(V,+1)} = Φ_D`, `b_{(V,+1)} = Φ_{D^{-1}}·x_q·g_l`, `a_{(V,−1)} = g_l x_q·Φ_D`, `b_{(V,−1)} = Φ_{D^{-1}}`,
  with `x_q` the dot on the leftmost strand `q` of the leading state for which the pairing is non-zero (in all 15: the
  first strand of the colour of the repeated root block — position 0 or 2), and `λ = ±1` at parameters 1 — the
  nil-Hecke pattern `NH_2 = P⟨1⟩ ⊕ P⟨−1⟩` transported along the push–pull;
* `N` has non-zero off-diagonal entries exactly in these 8 types (`b_{(V,+1)}a_{(V,−1)}` and cross terms of degree 2
  between slots of different shift); **control**: with `N` replaced by its diagonal the result is not idempotent, 8/8;
* unshifted slots: `λ = ±1` (whole 215/210, complement 27/24), the first coset pair always works.
So at the leading states the formula is Proposition 35.3 with push–pull elements and, for the shifted pairs, push–pull
elements times one dot; the idempotent is not canonical there (Prop. 35.3), but it is explicit and cuts out the right
type.
[after R35: Prop. 35.3 **correct** (R35 §2.3). `D_5 ω_5` (P35.5) **completed by the referee: 76/76** leading-state
idempotents built, idempotent and isomorphic, the same structure (28 shifted pairs, one `δ = −1` coset and no `δ = +1`
coset each; `N` non-diagonal in 15 types, diagonal control detected 15/15) — Predictions section. Own spot checks of the
referee: §3.5. Whether the non-canonicity actually occurs at the 8 + 15 types with shifted slots was not checked (not
needed; R35 §2.3).]

## 5. Degree-1 maps into and out of complement types: what is proved

**Proposition 35.4 [proved, modulo 30 Thm 30.1(d′)].** [after R35 (R35 §2.5): also uses `[q^1]C′_{VT} = 1` ((F5),
computed; in the statement); (a) correct; (b) correct but **empty beyond a single coset**; (c) "such `D` exist" proved
only where (b)'s hypothesis holds — E2, marked below. After R38: (b) and the existence in (c) hold at every arrow —
Proposition 35.4′ in §2′.] Let `T` be a type cut from a state `x` as in
Theorem 35.2 (`m_x = b_T + Σ_{W∈S} b_W`), `g_T` its idempotent, and `V` a type with a state `y` and
idempotent `g_V` (`g_y` if `V` is whole), `V ∉ S ∪ {T}`, joined to `T` by an arrow (`[q^1]C′_{VT} = 1`).
(a) No double coset `y → x` has `δ ≤ 0`, and `#{D: y → x, δ(D) = 1} = Σ_{V′, W′} [q^1]C′_{V′W′}`, the sum over
    the summands `V′` of `P'_y` and `W′` of `P'_x` (for whole `V`: `1 + Σ_{W ∈ S} [q^1]C′_{VW}`); the same for `x → y`.
    (Here `y` is a whole state of `V`, or a state from which `V` is cut as in Theorem 35.2.)
(b) If these cosets have `ncc = 0`, the `Φ_D` (`δ(D) = 1`) are a basis of `Hom(P'_y, P'_x)_1`.
    [after R35, E2 — **correct but empty beyond one coset** (R35 §2.5′): by 37 Lemma 37.6 the hypothesis can hold only
    when there is a **single** `δ = 1` coset and it is `D_0`; then the "basis" is one element. That is the case at **576 of
    the 2246** arrows of `sl_6 ω_3` and **794 of the 1970** of `D_5 ω_5`; at the other 1670 / 1176 (1172 / 804 with two or
    more cosets, 498 / 372 with one coset that is not `D_0`) (b) says nothing (`R35_logs/d0.log`). The spanning itself was
    found **true by exact ranks** at 60 + 60 sampled multi-coset arrows (R35 §3.9; §3.6).] [after R38: (b) holds
    **without** the hypothesis `ncc = 0` (38 Cor. 38.7′, `k = 1`; R38 §2 (iv)) — Proposition 35.4′ (b′).]
(c) `φ ↦ g_Vφg_T` maps `Hom(P'_y, P'_x)_1` onto `Hom(P'_V, P'_T)_1`, which is one-dimensional; hence
    **`α_{VT} = κ_D^{-1}·g_VΦ_Dg_T` for every `D` with `g_VΦ_Dg_T ≠ 0`**, and such `D` exist. Likewise
    `α_{TV} = κ′_{D}^{-1}·g_TΦ_{D}g_V` for `D: x → y`.
    [after R35, E2: the first half ("for every `D` with non-zero sandwich") is unconditionally correct; **"and such `D`
    exist" needs the spanning of (b)**, so in the first version it is proved only at the **576 / 794** arrows above and
    was **computed** at the other 1670 / 1176 (it held at every arrow: §5.1, P35.4).] [after R38: **proved at every
    arrow** — Proposition 35.4′ (c′), §2′ [proved here after R38; not refereed in this combined form] [after R35b:
    refereed by R35b §2.4 — correct as stated; existence needs (H1), (H2′) at `x`, `y` and `[q¹]C′ ≥ 1`, not (F5)].]
*Proof.* (a) `G_{yx} = ⟨m_y, m_x⟩ = Σ_{V′,W′} C′_{V′W′}`. A common summand `V′ = W′` would give a `q^0` term, hence
(26 Lemma 26.4: all `δ(D)`, `D: y → x`, have one parity) no odd term at all, contradicting
`[q^1]G_{yx} ≥ [q^1]C′_{VT} = 1`; so all `V′ ≠ W′` and `G_{yx} ∈ qℕ[[q]]` (positivity). By 26 Lemma 26.2 (no
cancellation) every `δ ≥ 1` and `#{δ = 1} = [q^1]G_{yx}`. (b) Lemma
35.1(a), (d) and the dimension count. [after R35: Lemma 35.1(d) is vacuous, so this proves (b) only for a single coset
`D_0` (E2); after R38: 38 Cor. 38.7′ with `k = 1` and (a).] (c) `Hom(P'_y, P'_x)_1 = ⊕_{V′,W′} Hom(P'_{V′}, P'_{W′})_1` over the summands
of `P'_y` and `P'_x`; `g_V · g_T` is the projection onto the `(V, T)` part, which is `Hom(P'_V, P'_T)_1`, of
dimension `[q^1]C′_{VT} = 1`. ∎
(A neighbour `V` of `T` is never a summand of `P'_x`: if it were, `G_{yx}` would have a `q^0` term, hence (26
Lemma 26.4, one parity per pair of states) no odd terms, so `[q^1]C′_{VT} ≤ [q^1]G_{yx} = 0`.)

So the maps into and out of complements are push–pull elements sandwiched by the complement idempotents,
exactly as for whole types, **but** (i) there are in general several `δ = 1` cosets, (ii) some of them may give
0 after the sandwich, (iii) the non-zero ones give multiples `κ_Dα` with scalars `κ_D` that the proposition does
not determine.
The cosets, which of them are non-zero, and the scalars are computed in §5.1.
[after R35, E5: "exactly as for whole types" — for the shape of the elements only (see §0); for whole types the arrow
is the unique `δ = 1` push–pull, here a computed choice among up to 10 cosets.]

### 5.1 sl_6 ω_3 [computed: `checks/35_arrows.py A5_w3`, log `35_logs/arrows_A5_w3_p1.log` (2317 s, 0.33 GB), data `35_data/arrows_A5_w3_p1.json`; summary `checks/35_summ.py arrows`; rule table `checks/35_arrowrule.py`, log `35_logs/arrowrule_A5_w3.log`; parameters 1]

All 2246 stored arrows with a complement end (1079 whole → complement, 1079 complement → whole, 88 complement →
complement; 13 772 arrows in all). The complement idempotents are those of the formula (§3.2, no stored element used);
the stored canonical arrow (klrw element, 26 §4) is read only to compare. For each arrow `T_1 → T_2` with stored states
`x_1, x_2` and every double coset `D: x_1 → x_2` with `δ(D) = 1`: `Z_D := g_{T_1}Φ_Dg_{T_2}` and `Z_D = κ_Dα_{T_1T_2}`.
* No coset with `δ ≤ 0` at any arrow (Prop. 35.4(a)); the number of `δ = 1` cosets is 1 (537 + 537 arrows) to 10.
* **Every `Z_D` is proportional to the stored arrow**, `κ_D ∈ {0, 1, −1}`: at 2036 arrows exactly one coset gives a
  non-zero `Z_D`; at 210 two or three do, all with `κ = 1` except at 20 arrows (10 + 10), where one of them has `κ = −1`.
* **Rule SHORT [computed, 2246 of 2246]: let `D*` be the `δ = 1` coset with `Z_D ≠ 0` whose shortest dot-free braid in
  the arrow degree is shortest, i.e. with `ℓ(d) − N_d` minimal (26 Lemma 26.2: that braid has `ℓ(d) + N_{x_2} − N_d`
  crossings). It is unique (no ties) and `α_{T_1T_2} = g_{T_1}Φ_{D*}g_{T_2}` exactly, scalar 1.**
  At 2188 arrows `D*` is simply the shortest `δ = 1` coset; at 58 (29 + 29) the shortest coset gives `Z = 0` and `D*` is
  the next one. 680 of the `D*` (340 + 340) have a same-colour inversion.
  [after R35, E4 — **inaccurate; corrected**: "the shortest coset" is not well defined at 36 of these arrows. In this
  file's data (`35_data/arrows_A5_w3_p1.json`), **at 22 arrows (11 + 11) every `δ = 1` coset of minimal `ℓ(d) − N_d`
  gives `Z = 0`, and at 36 arrows (18 + 18) two cosets tie at the minimal `ℓ(d) − N_d`, one giving 0 and the other being
  `D*`**; 22 + 36 = 58. Ties among *all* `δ = 1` cosets occur (these 36, all of this zero/non-zero kind), none among the
  **non-zero** cosets — and Rule SHORT is stated for the non-zero cosets, so the rule and "no ties" stand. Verified by the
  fixer: read-only recount on the data file (22, 36; no tie among non-zero cosets; 680 `D*` with an inversion), and the
  referee's log `R35_logs/arrows_A5_w3_zero35_minus35_deg5.log` ("front-35 'shortest gives 0' arrows: own shortest coset
  kappa ['0']" 22, "['0', '1']" 36). Same pattern in the blind `D_5 ω_5` run: 26 (13 + 13) + 12 (6 + 6) = 38.]
* Scalar 1 is the same normalisation as 32 Finding 32.3 for whole types: klrw's canonical arrow is "the first basis braid
  (fewest crossings, then fewest dots) with non-zero sandwich", and the push–pull of that braid's coset reproduces it
  exactly. So, as there, "scalar 1" is a statement about klrw's normal forms and the stored idempotents (here: the
  formula's idempotents, equal to the stored ones), not an invariant.
  [after R35, E7 — **an interpretation, not a checked statement**: this file does not record which basis braid klrw
  used for each arrow, and at 20 arrows the leading braid of the stored element lies in another coset (next bullets but
  one). The precise account is now 38 §2.2 ("What 'the canonical arrow' is, and what '`λ = 1`' means", in 38's
  statement (b)): the canonical arrow is the sandwich of the first klrw basis element of the arrow degree, in the order
  (crossings, dots, word string, dot tuple), with non-zero sandwich at parameters 1; for whole types "`λ = 1`" follows
  from three statements (P1)–(P3) about that first element, computed in small cases, not proved; R38 §5 confirms the
  account as accurate (with a tie-break detail between the code's two modes) and the implication "(P1)–(P3) ⇒ `λ = 1`"
  as trivially proved. For complement ends the analogous statement is part of Rule SHORT; 38 Prop. 38.9 (v) says the
  same — not proved.]
* *Compatibility with the `±1` normalisation of 31/R31:* the arrows given by Rule SHORT **are** the stored canonical
  arrows, so the relation coefficients in that normalisation are R31's (`±1` off the diagonal, by R31's result). Moreover
  every other non-zero `Z_D` is `±α`, so any choice of a non-zero coset gives the canonical arrows up to signs only.
* The leading braid of the stored element (fewest crossings among its klrw terms) lies in `D*` with `κ = 1` at 2226
  arrows, but at 20 it lies in a coset with `κ = −1` (the sandwich changes the leading term), so "the coset of the
  leading term" is not the right description; Rule SHORT is.
* What is computed, not combinatorial: whether `Z_D = 0` (needed at 58 arrows to skip the shortest coset). A purely
  combinatorial criterion for `Z_D = 0` was not found.
  [after R38: 38 Prop. 38.9 characterises the zero pattern and the ratios of the `κ_D` by the kernel of a matrix `P` whose
  rows, for a whole end and whole adjacent summands, are coordinates of products of two push–pulls (refereed: (a), (b)
  correct, (c) with that hypothesis; R38 §1); "purely combinatorial" only where `P` is monomial, which is itself computed
  (R38 §6). Not developed here.]
Negative control: the comparison is an exact equality of operators (a wrong scalar or the complement idempotent left out
changes it; the latter is used as control (n2) in §6).
[after R35, E9 — **not a control that could fail, and the evidence is narrower than "2246 of 2246"** (R35 §5 E9): at most
arrows every non-zero coset gives `κ = 1`, so any choice of a non-zero coset gives the stored arrow there. Rule SHORT's
*choice* is tested only at the arrows with a coset of `κ = −1` — **20** in `sl_6 ω_3` (10 + 10), **126** in the blind
`D_5 ω_5` run (61 + 61 + 4) — and its *zero test* only where a coset of minimal `ℓ(d) − N_d` gives 0 — **58** (22 + 36,
E4) and **38** (26 + 12). So the honest count of decisive arrows is **20 + 58 in `sl_6 ω_3` and 126 + 38 in `D_5 ω_5`**
(fixer's recount on the data files: 20, 58; 126, 38). `35_arrows_ctl.py` was not run. A control that can fail was run
by the referee: "Rule LONG" (the longest non-zero coset) gives `κ = −1` at exactly the 20 `sl_6 ω_3` arrows (of 56 with two
or more non-zero cosets, `R35_logs/arrows_A5_w3_zero35_minus35_deg5.log`) and at 4 of 6 sampled `D_5 ω_5` arrows — so at
these arrows Rule SHORT is discriminated from its opposite and is right (R35 §3.4; §3.5 above).]
[after R35 — `D_5 ω_5` (P35.4): **held at all 1970 arrows** in the referee's blind run (Predictions section).]

## 6. The 2-cycles through complements; Rule 32.8 beyond the covered types

**Certificate 35.6 [proved; the argument of 32 / R32 §4, unchanged].** Let `T` be any type with a state `x_T` and
idempotent `g_T` (whole, or Theorem 35.2), `N(T)` its neighbours, and for `U ∈ N(T)` let `Z_{TU} ∈ g_TAg_U`,
`Z_{UT} ∈ g_UAg_T` be non-zero elements of degree 1 (so `Z_{TU} = κ_{TU}α_{TU}` with `κ_{TU} ≠ 0`, `Hom¹` being
one-dimensional when `[q^1]C′_{TU} = 1`). Let `Id(z)` be the coefficient of the identity substitution of the operator of
`z ∈ g_TAg_T` on `M_{x_T}`, and `M` the exact evaluation matrix of `U ↦ Id(Z_{TU}Z_{UT})` at integer points. Then
`rank M ≤ dim span{Z_{TU}Z_{UT}} ≤ dim B_2(T,T) = [q²]C′_{TT}`, and if `rank M = [q²]C′_{TT}` then
`{ν : Σ_U ν_U Z_{TU}Z_{UT} = 0} = ker M`, i.e. **`D(T) = {μ : (μ_U/(κ_{TU}κ_{UT}))_U ∈ ker M}`** — the diagonal relations
in the canonical normalisation, as soon as the scalars `κ` are known. (For whole `T` the bound `[q²]C′_{TT}` is Lemma
32.0's count.) If the identity components do not reach the rank, the same certificate with all components of the
operators (still no KLRW product) can be tried.
So with the maps of §5 (and their scalars) Rule 32.8 extends to every type at which the certificate holds; the test
against R31's stored `D(T)` is at the same time a test of the products `κ_{TU}κ_{UT}`.
[after R35: Certificate 35.6 **correct** (R35 §2.6; for a complement `T`, "`B_2(T,T)`" means `End(P′_T)_2`, of dimension
`[q²]C′_{TT}`).]
[after R38 — **"identity components suffice" (P32.2) is false in general** (R38 §0, §2 (v), §3.10): at a whole state of
`E_7 ω_7` a `δ = 2` self coset `D` has a run-minimal representative with a 4-cycle (hypothesis (HI) fails), and
`Ψ_D − Ψ_{D^{−1}}`, non-zero by 38 Thm 38.2, has identity component 0 (computed, probabilistically: rank deficit modulo two
primes and vanishing at fresh random points; not a symbolic proof). "Identity components suffice" holds **under (HI)**
(38 Thm 38.4, proved, for whole types), and (HI) holds — checked by 38 and independently by R38 — at every whole class of
the twelve scanned cases, which include `sl_6 ω_3` and `D_5 ω_5` (R38 §3.2), so in the cases this file treats there is no
conflict. **What Certificate 35.6 does and does not depend on.** It is a **per-type certificate**: `rank M =
[q²]C′_{TT}` is checked at the type, and *then* `{ν : Σ_U ν_U Z_{TU}Z_{UT} = 0} = ker M` follows from `rank M ≤ dim
span{Z_{TU}Z_{UT}} ≤ [q²]C′_{TT}`. It does **not** use P32.2, (HI) or 38 Thm 38.4 (none of which covers complement types
anyway: Thm 38.4 is about whole `T`). At a type where identity components do not separate `B_2(T,T)` — as at the
`E_7 ω_7` type — the certificate cannot pass (`rank M = [q²]C′_{TT}` forces both that the 2-cycles span `B_2(T,T)` and
that `Id` is injective on it, since `rank M ≤ dim Id(span{Z_{TU}Z_{UT}})`), so it is never wrong, only inconclusive;
then all components of the operators
(or another class coefficient, e.g. that of `[d]`, which separates `D` from `D^{−1}`, R38 §3.10) must be used — the
fall-back named above. It **does** depend on: the exact identity components at integer points (computed); the dimension
`[q²]C′_{TT}` (from the computed Gram series of the stored families); `Z_{TU}, Z_{UT} ≠ 0` of degree 1 (here Rule
SHORT's sandwiches, computed non-zero; their existence is now Prop. 35.4′ (c′)); `[q^1]C′_{TU} = 1` ((F5), computed) for
`Z = κα`; and, for the comparison with R31's `D(T)` in the canonical normalisation, the scalars `κ_{TU}κ_{UT}` (= 1 by
Rule SHORT, computed). So the statements "Rule 32.8 (identity-component form) holds at all 117 + 150 types of `sl_6 ω_3`
and 76 + 150 of `D_5 ω_5`" are type-by-type certificates; they must **not** be read as evidence that identity
components suffice in general, and beyond the scanned cases (HI) or the certificate has to be checked at each type.]

### 6.1 sl_6 ω_3 [computed: `checks/35_cycles.py A5_w3 --types C` (log `35_logs/cycles_A5_w3_C.log`, 1640 s; a first run without per-type lines was stopped, `…_C_v1_stopped_no_progress_lines.log`) and `--types W --max 150` (log `35_logs/cycles_A5_w3_W150.log`); data `35_data/cycles_A5_w3_{C,W}.json`; parameters 1]

The arrows are those of Rule SHORT with `κ := 1` (table `35_data/arrowrule_A5_w3.json`; whole–whole arrows: `Φ_{TU}`,
32 Finding 32.3), the complement idempotents those of the formula — **no stored element is used**; `D(T)` of R31
(from R26b's klrw products, canonical normalisation) is read only for the comparison.
* **Complement types, all 117: the identity components of the 2-cycles reach `rank = [q²]C′_{TT}` at every type
  (Certificate 35.6 with identity components; the fall-back to full operators was never needed), and the kernel equals
  R31's `D(T)` at all 117.** (`|N(T)|` up to 12, `dim D(T) = |N(T)| − [q²]C′_{TT}`, 1 in the examples looked at.)
  So Rule 32.8 holds at the complement types, with the identity component taken on `M_{x_T}` of the source state.
  [after R38: certified type by type (Certificate 35.6), not as an instance of "identity components suffice", which is
  false in general — see the marked paragraph after Certificate 35.6.]
* Control (n1), one 2-cycle negated (`U` in the support of `D(T)`): detected 117/117.
* Control (n2), the complement idempotent of the neighbour left out in one 2-cycle: **not detected** (21 of 21 cases where
  it applied). This is not a failure of the rule but shows that the control is vacuous there: `g_TΦ_Dε_W = (g_TΦ_Da_W)b_W/λ_W`
  and `g_TΦ_Da_W ∈ Hom¹(P′_T, P′_W)`, which is 0 unless `W` is a neighbour of `T`; in these 21 cases the omitted summands
  contribute nothing. A wrong-summand control (n3: `ε_W` of another summand of the neighbour's source in place of
  `g_U`) was added for the whole-type run.
* **Whole types with a complement neighbour, random sample of 150 (of 540, seed 35): certificate with identity
  components at all 150, kernel = R31's `D(T)` at all 150** (1595 s). Controls: (n1) detected 142/144 (the 2 misses: the
  negated 2-cycle has identity component 0 at the evaluation points' level, so negating it changes nothing); (n3) wrong
  summand detected 129/133; (n2) idempotent of the complement neighbour omitted: detected 63/133 only (vacuous where the
  other summands of the neighbour's source are not adjacent to `T`, as above).
So **Rule 32.8 extends, certified type by type, to the complement types (all 117) and to the whole types with
complement neighbours (150 of 540 tested)**, with 2-cycles computed from the states alone through the explicit
idempotents and Rule SHORT. Not tested: the other 390 whole types with complement neighbours (R32 already certified
injectivity of `Id` at all of them with the stored 2-cycles).
[after R35: `D_5 ω_5` (P35.6) **held — 76/76 complement types and 150/150 sampled whole types**, controls (n1), (n3)
above 90 % (referee's blind run; Predictions section). `sl_6 ω_3` §6.1 was not re-run by the referee (R35 §7). After
R38: for the whole types of this section, injectivity of `Id` on `B_2(T,T)` is a theorem at every state where (HI)
holds (38 Thm 38.4), and (HI) was checked at every whole class of `sl_6 ω_3` and `D_5 ω_5` at the scanned states (38;
R38 §3.2); at the complement types it remains a per-type certificate.]

## 7. The threshold: the cover idempotent at D_6 ω_6 [computed: `checks/35_d6.py`, logs `35_logs/d6_cover.log` (v2) and `35_logs/d6_cover_v1_Gseries_truncated.log` (first run; its G-series lines are empty because of a too small window, everything else valid); all parameters kept; polynomial representation only, no KLRW product]

*Data.* Cover state `s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` (no runs, so `g_{s_c} = e_{s_c}`, `N_{s_c} = 0`); 29 §4.9:
`m_{s_c} = b_{17033} + b_{32805}`, `17033` whole with state `t = W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6` (runs `6 6`, `3 3 3`,
`5 5`, `4 4`; `N_t = 6`), and `P′_{32805}` is the projective cover of the cup (Prop. 29.3; it is also the leading state of
its label `(ν, 0, ∅)`, Def. 29.2, so this is the leading-state formula). The stored class of 32805 is
`m_{s_c} − m_t` (`29_data/types_D6_w6.json.gz`).
*(H1) re-derived cheaply:* `[q^0]G_{s_cs_c} = 2` with no negative exponent, `[q^0]G_{s_ct} = 1`, `[q^0]G_{tt} = 1`
(`26_whole.g0`, all 3456 bijections). With positivity this alone gives `m_{s_c} = b_t + b_X`, `X` indecomposable,
`X ≠ 17033` (Lemma 26.8: two summands of multiplicity one in degree 0, one of them `P′_t`); `X = 32805` is 29's
identification.
*The move.* Exactly one double coset `s_c → t` has `δ = 0` (the next ones have `δ = 2`; seven of them); its
run-minimal representative `d = [0, 4, 6, 7, 1, 2, 11, 3, 8, 10, 5, 13, 9, 12, 14, 15, 16]` (strand at position `p` goes to
`d[p]`, 0-based) has **one same-colour inversion** (`ncc = 1`), so (H3) fails and the closed Gysin formula does not
apply (it returns a non-constant rational function there, as it must). Words (1-based letters, bubble sort):
`ψ_d = ψ_4ψ_5ψ_7ψ_8ψ_9ψ_{10}ψ_{12}ψ_{13}ψ_3ψ_4ψ_6ψ_9ψ_{11}ψ_2ψ_3ψ_5ψ_8ψ_{10}ψ_4ψ_7ψ_6`, `ψ_{w^t} = ψ_5ψ_8ψ_9ψ_{12}ψ_{14}ψ_8`,
`ψ_{d^{-1}} = ψ_4ψ_6ψ_7ψ_8ψ_{10}ψ_{11}ψ_{13}ψ_3ψ_5ψ_6ψ_9ψ_{10}ψ_{12}ψ_2ψ_4ψ_5ψ_9ψ_3ψ_4ψ_8ψ_7`, `ψ_{w^{s_c}} = 1`.
*Result.* With `a = e_{s_c}ψ_dψ_{w^t}g_t`, `b = g_tψ_{d^{-1}}e_{s_c}`: the operator of `ba` on `M_t` is the constant
  **`λ = 2·r_3^3 r_4^3 r_5 r_6 · t_{32}^2 t_{34} t_{43} t_{45} t_{46} t_{54} t_{64}`**
(non-zero; so `a, b ≠ 0`, computed — not guaranteed by Lemma 35.1(b) because of the inversion) [after R38: `a, b ≠ 0`
and `λ ≠ 0` are now guaranteed — 38 Prop. 38.7 and Theorem 35.2′ (a′); see "What is proved" below], and
  **`g_{32805} = e_{s_c} − (1/λ)·e_{s_c}ψ_dψ_{w^t}g_tψ_{d^{-1}}e_{s_c}`**,
`g_t` the product of the divided-power idempotents of the runs of `t` (§1). Checks: `ε = ab/λ` is idempotent as an
operator on `V_{s_c}` (48 components), `e − ε` is idempotent and `(e − ε)ε = 0`. Controls: `λ → −λ` gives a
non-idempotent (detected); a `δ = 2` coset in place of the `δ = 0` one gives `b′a′` not a multiple of `g_t` (detected).
*What is proved.* Given 30 Thm 30.1(d′) (positivity) and Prop. 29.3 (the cover is the summand other than `P′_t`;
29's proof uses 29's computed decompositions and KIHRT), Theorem 35.2 makes `g_{32805}` above **the idempotent of the
projective cover of the cup at `D_6 ω_6`** — *provided* `λ ≠ 0`, which is the one computed input (exact rational
arithmetic in the polynomial representation, faithful by 01 Thm A.5(v); implementation R32_lib, validated against klrw
in R32 §2.0 but never at 17 strands or in type `D_6`). (H1) is the three Gram coefficients above (exact). Idempotency
of `ε` is then automatic; its check here is a check of the arithmetic.
[after R35: "correct as stated" (R35 §2.7).] [after R38 — **`λ ≠ 0` is no longer a computed input**: this is Theorem
35.2′ (a′) with `ncc(d_V) = 1` (R38 §2 (iii) names this case): `a = Φ_D` and `b = Φ_{D^{−1}}` are non-zero by 38 Prop.
38.7 despite the same-colour inversion, both have balanced degree 0, and the pairing argument gives `ba = λg_t` with
`λ ≠ 0`. So, given (d′), 29 Prop. 29.3 and the three exact Gram coefficients, `g_{32805} = e_{s_c} − ab/λ` is the cover
idempotent **for the constant `λ` with `ba = λg_t`**, whatever its value; only the **value** of `λ` displayed above is
computed (and the closed Gysin formula is unavailable, `ncc = 1`).]
*What would have to be computed to confirm it independently:* the same element in klrw (one product of about 50
generators and the run idempotents of `t` at 17 strands; not attempted, heavy), or `λ` by a second implementation.
[after R35 — **both done by the referee** (R35 §§3.5, 3.8): `λ` by his own implementation, identical, for three different
reduced words of `d` and `d^{−1}` (this file's bubble sort, right insertion, a random reduced word; `R35_logs/d6.log`,
which has no watchdog line), and **`b·a = λ·g_t` exactly as klrw elements at 17 positions with all parameters kept**
(`R35_logs/klrw_d6.log`, 3 s, "exit 0"; the product took 0.2 s, not "heavy"); hence `ε = ab/λ` is an idempotent element.
The independence of `λ` from the reduced word despite the inversion is computed, not proved (R35 §3.5).]
Not done: the 124 arrows out of the cover (each is `g_{32805}Φ_Dg_V` for some `δ = 1` coset, Prop. 35.4, but the
coset/scalar rule of §5 would be needed), anything else of the `D_6 ω_6` resolution.
[after R38: that some `δ = 1` coset gives a non-zero sandwich at each such arrow is now Prop. 35.4′ (c′) (for a neighbour
with a whole state, or one cut as in Theorem 35.2′); that the sandwich is the arrow up to a scalar needs
`[q^1]C′ = 1`, i.e. (F5), which is **not computed at `D_6 ω_6`** (38 §3: the `26_f4.py` run was killed). Still not done.]
[after R35b: (c′) needs the neighbour's state to be whole or cut as in Theorem 35.2′; where a shifted summand produces a
`δ = −1` coset, existence is not proved; with multiplicities `≥ 2` the single-pair splitting must not be used — §2′,
"Scope at `D_6 ω_6`" (R35b §5).]
*Alternative states (v2, `--alt`).* Among 4492 states of the commutation class of `t` (breadth-first search, capped
at 4000 visited; every state checked for wholeness by `g0`), **none** has a unique inversion-free `δ = 0` move from
`s_c`; so the closed Gysin formula is not available for this splitting with any of these states, and `λ` is known
only from the operator computation. (The factor 2 in `λ` does not occur in sl_6 ω_3, where every splitting scalar
is `±1` at parameters 1, §3.2; whether it is tied to the same-colour inversion is not known.)

## 8. Status (at hand-back, 2026-12-03 about 02:50 PST)

### 8.0 Status after R35 and R38 [after R35, R38 — supersedes the bullets of the first hand-back below where they differ; updated after R35b, marked]

* **Blind test at `D_5 ω_5`: held in full** — P35.1–P35.6, every clause (P35.1–P35.3 by me; P35.4–P35.6 completed by
  the referee with my scripts and the unchanged prediction file, R35 §4; Predictions section). Blind with respect to git
  for P35.4–P35.6; for P35.1–P35.3 the order "prediction before run" rests on the logs' own time stamps and hash lines
  (E8).
* **Proved** (modulo 30 Thm 30.1(d′) and the stated computed hypotheses): Lemma 35.1 (a)–(c) (and (d), vacuous); **Theorem
  35.2′** — the splitting formula at a multiplicity-free state with (H1), (H2′), no (H3); `λ_V ≠ 0` at every summand;
  the closed Gysin formula for `λ_V` where `ncc(d_V) = 0` (all whole summands of `sl_6 ω_3`, `D_5 ω_5`); canonical
  (refereed: R35 §2.2, R38 §2 (iii), (iv)) [after R35b: that is for (a′), (c) and the existence of *some* pair; the proof
  of (b′) is Lemma 35.2″, refereed by R35b, not by R38; R35b §2.2: (a′), (b′), (c) correct]; **Lemma 35.2″** — at a
  complement summand the push–pull sandwiches contain a non-zero one in each direction and every pair of non-zero ones
  has `λ ≠ 0` and gives the same `ε_V`; a single coset's sandwich is non-zero
  [proved here after R38; not refereed] [after R35b: **refereed by R35b (§2.1): correct as stated**; without multiplicity
  one its parts (i), (iii) are false (§2′, "Without (H1)/(H2′)")]; Proposition 35.3; Lemma 35.5; **Proposition 35.4′** —
  (a); (b′) the `δ = 1` push–pulls are a basis (refereed, R38 §2 (iv)); (c′) a non-zero sandwich exists at every arrow
  [proved here after R38; not refereed in this combined form] [after R35b: **refereed by R35b (§2.4): correct as stated**;
  modulo positivity and (H1), (H2′) at both ends, not (F5)]; the remark after Lemma 35.1 [after R35b: refereed, correct;
  = the independence half of 40 Lemma 40.8(a)]; [after R35b, entered from R35b's proofs:] `ε_V` independent of the pair,
  of `g_V` and of `s_V`; `d_0` the Bruhat minimum; the zero pattern of the sandwiches independent of the unit parameter
  point; a criterion for the zero pattern from products of two push–pulls (`k = 0` analogue of 38 Prop. 38.9); (H2′)
  weakened to "(H2) and every coset `x → s_V` has `δ ≥ −1`"; Certificate 35.6; the `D_6 ω_6` cover idempotent given (d′), 29 Prop. 29.3 and
  three Gram coefficients, now with `λ ≠ 0` proved (value computed).
* **Computed inputs, where used:** the decompositions (H1), (H2′) (Gram series over the stored families); `ncc(d_V) = 0`
  where the closed formula of `λ_V` is used; at complement summands *which* `δ = 0` cosets have non-zero sandwiches (the
  first one worked at 53/53 and 38/38; most others give 0, §2′ (vi)) and the value of `λ_V`; `[q^1]C′ = 1` at arrows
  ((F5)); the value of `λ` at `D_6 ω_6`. [after R35b: the value of `λ_V` at a complement summand is that of the pair
  the code chose — it depends on the pair, `ε_V` does not (Lemma 35.2″ (iii)); (F5) is needed for "`Z_D = κ_Dα`", not for
  the existence of a non-zero sandwich.]
* **Computed only (rules without proof):** Rule SHORT (choice of coset and scalar 1 against klrw's canonical arrows) —
  decisive evidence at 20 + 58 (`sl_6 ω_3`) and 126 + 38 (`D_5 ω_5`) arrows (E9), confirmed independently by the referee
  at 135 + 60 arrows incl. all 78 decisive `sl_6` ones; `κ_D ∈ {0, ±1}`; `λ = ±1` at parameters 1; that the first `δ = 0`
  coset in the order of §3.2 has a non-zero sandwich (and the observation that `D_0`'s does whenever `δ(D_0) = 0`)
  [after R35b: a theorem at the 0 + 12 summands with `n = 1`; the first coset is `D_0` at 40 + 14; no structural reason
  at 13 + 12 (§2′)];
  push–pulls (times one dot) at leading states with shifted pairs; Rule 32.8 at complement types and whole types with
  complement neighbours (per-type certificates; "identity components suffice" is false in general, R38 §3.10).
* **Confirmed independently by the referee** (§3.5): formula = stored 117/117 and 76/76 (own code), **in klrw** at the
  70 + 38 complements with only whole source summands; `λ_V` with parameters at 382 + 291 whole summands; Rule SHORT at
  135 + 60 arrows; the `D_6 ω_6` `λ` (three words) and `ba = λg_t` in klrw at 17 strands; leading states 10 + 10;
  2-cycles at 2 + 2 types; spanning by exact ranks (§3.6).
* **[after R35b] Refereed by R35b** (`R35b_referee.md`): §2′ — no mathematical error; every statement in its scope
  correct as stated (table in R35b §0); repairs applied (REVISION NOTES after R35b). **Checked by R35b with independent
  code, exactly in klrw** (§2′): at 7 + 10 complement summands, incl. all 3 + 3 where the choice of pair matters, every
  non-zero pair gives the same `ε_V` as an element, the full `g_U` = stored for every choice of pair, the vanishing
  sandwiches recognised as exact zeros (66), the criterion's prediction = observed at 33 of 34 sides (one undecided).
* **Not checked:** the 47 + 38 complements with a complement summand in klrw (polynomial representation only) [after R35b:
  4 + 7 of them now built in klrw by R35b, for every choice of pair]; the
  `split_multi` path [after R35b: it is the correct, canonical procedure at multiplicity `≥ 2`, where `split_summand`
  must not be used (§2′); still never run on data]; `35_arrows_ctl.py`; the 390 untested whole types of `sl_6 ω_3`; `sl_6 ω_3` §6.1 not re-run by the
  referee; the 124 arrows out of the `D_6 ω_6` cover; anything at `D_6 ω_6` beyond §7, `E_6 ω_1`, `sl_8 ω_4`; a proof of
  Rule SHORT, of a criterion for `Z_D = 0` beyond 38 Prop. 38.9, or of the `D_0` observation. [after R35b: also not
  checked — the criterion of §2′ by the class-coefficient computation from the states (R35b tested it on test-polynomial
  evaluations); Prop. 35.4′ (c′) by a new run (35's and R35's arrow runs found a non-zero sandwich at every arrow); the
  statements without (H1)/(H2′) (argued by R35b, not tested); anything at `D_6 ω_6` beyond §7.]

### 8.1 Status at the first hand-back (kept as the record)

* **Blind test on D_5 ω_5 (predictions recorded 15:45:07, before any D_5 ω_5 run; every log starts with the prediction
  file and its SHA-256):** P35.1, P35.2, P35.3 **held** completely. P35.4 (Rule SHORT for the maps), P35.5 (leading
  states) and P35.6 (diagonal rule at complement types and whole types with complement neighbours) are **not decided**:
  their first runs were cut by the watchdog's wall-clock timeouts during machine sleeps, and the reruns (`run_D5b.sh`)
  got almost no CPU time (the machine was suspended most of the time from about 16:45; measured: about 10 s of CPU per
  15 min of wall time), so I stopped them at 02:46. Partial outcomes, both consistent with the predictions: P35.4 on
  the first 200 of 1970 arrows (Rule SHORT exact at all 200, `κ ∈ {0, ±1}`, no tie, no `δ ≤ 0` coset); P35.5 on 16 of
  76 types. P35.6 was not run. Nothing of mine is running.
  [after R35: superseded — P35.4–P35.6 completed by the referee, **all held** (§8.0).]
* **Proved** (modulo 30 Thm 30.1(d′), i.e. positivity in the self-dual normalisation, and the stated computed
  hypotheses): Lemma 35.1 (push–pull elements between arbitrary states: degree, non-vanishing and closed operator
  formulas for inversion-free moves, linear independence of the push–pulls of distinct cosets); Theorem 35.2
  (splitting formula at a multiplicity-free state; canonical); Proposition 35.3 (triangular version with shifted
  summands); Lemma 35.5 (the splitting scalar of a pure split as a sum over assignments of bigons); Proposition 35.4
  (maps into and out of complements are sandwiched push–pulls, up to scalars); Certificate 35.6.
  [after R35: "linear independence of the push–pulls of distinct cosets" — Lemma 35.1(d) is vacuous (E2); Theorem 35.2
  at complement summands only with the non-vanishing as computed input (E1, E3); Prop. 35.4 (b), (c) as in E2. After
  R38: §8.0.]
* **Hypotheses that are computed, not proved, where used:** the decompositions `m_x = Σ c_V b_V` (exact Gram-series
  computations; they rest on the stored families being the classes of the indecomposables, 26/29/30); (H3)
  (inversion-free `δ = 0` moves: computed at every whole summand of sl_6 ω_3 and D_5 ω_5; FAILS at the `D_6 ω_6` cover,
  where `λ ≠ 0` was computed instead); `[q^1]C′ = 1` at arrows (26 (F5), computed). [after R35: (H3) also **fails at
  every complement summand** (53 + 38), where the non-vanishing of the sandwiches was the computed input (E1). After
  R38: (H3) only for the closed formula; §8.0.] Uses of stored elements: none as
  input to any formula; the stored `g_json`, `arrow_json` and R31's relation spaces are read only to compare (and
  `κ` in §5.1 is measured against the stored arrows — Rule SHORT itself uses no stored element).
* **Computed only (rules without proof):** Rule SHORT for the arrows (which coset, and scalar 1 against klrw's
  canonical arrows); `κ_D ∈ {0, ±1}`; `λ = ±1` at parameters 1 and the uniqueness of the contributing assignment in
  Lemma 35.5; that the first `δ = 0` coset pair always works for complement summands; that push–pull elements (times
  one dot for shifted pairs) suffice at the leading states; Rule 32.8 at complement types and at whole types with
  complement neighbours (certified type by type, Certificate 35.6, not proved in general).
* **Failed / corrected along the way:** the leading-state construction with push–pull candidates only (14 of 117
  sl_6 ω_3 types not built; repaired by push–pull-times-dot candidates, §4.1); the "coset of the leading klrw term"
  description of the arrows (wrong at 20 arrows; Rule SHORT replaces it); the closed Gysin formula at the `D_6 ω_6`
  cover (not applicable: inversion; no inversion-free alternative state among 4492 tried); control (n2) of §6 is
  vacuous in part (explained there).
* **Not checked:** element-level (klrw) equality of the formula idempotents beyond what the polynomial representation
  gives (the representation is faithful, and R32 validated the implementation against klrw products, but not on these
  elements) — the klrw sample of §3.4 was not run; the 390 untested whole types with complement neighbours of
  sl_6 ω_3; on D_5 ω_5 the maps, leading states and diagonal relations (runs pending, above); multiplicities `≥ 2` in
  one degree (never occurred; the code path `split_multi` is untested, §3.4); negative controls for Rule SHORT beyond
  exact equality (§3.4, not run); the 124 arrows out of the
  `D_6 ω_6` cover and anything else at `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`; the signs of the quadratic relations (front 34);
  E-type or other cases; a proof of Rule SHORT or of a combinatorial criterion for `Z_D = 0`.
  [after R35: the klrw sample, the `D_5 ω_5` runs and a control of Rule SHORT that can fail were done by the referee
  (§§3.5, 3.6, Predictions); the rest stands (§8.0).]

## 9. Files

All new, nothing else edited: `proofs/35_complement_types.md`; in `proofs/checks/`: `35_lib.py` (library),
`35_decomp.py`, `35_idem.py`, `35_model.py`, `35_lamrule.py`, `35_lead.py`, `35_arrows.py`, `35_arrowrule.py`,
`35_arrows_ctl.py`, `35_cycles.py`, `35_d6.py`, `35_klrw.py`, `35_summ.py`, `35_blind.py`; logs `35_logs/` (superseded
or interrupted runs kept, with a note at their end); data `35_data/` (incl. the prediction file `pred_D5_w5.txt`).
Scratch (regenerable, not needed by the write-up): `<scratchpad>/35_parts/` — `G_{A5_w3,D5_w5}_p1.pkl` (cache of the
formula idempotents, `35_idem.build_all`), the battery scripts `run_D5.sh`, `run_D5b.sh`, `run_A5_extra.sh` (copies
`*_used.sh`), exploration scripts `peek.py`, `amb.py`. Imported read-only: `R32_lib.py`, `26_whole.py`, `26_terms.py`,
`R26b_d2.py` (Laurent wrapper over `alg.py` / klrw), `22_watch.py` (watchdog). No `_local` names, no `.c` files, no file
above 20 MB in the repository.
[after R35, R38 — files of the revision: this file (edited); **new** `proofs/checks/35_sandwich_all.py` (the fixer's check
of Lemma 35.2″, §2′ (vi); imports `35_lib` read-only, reads the cache `<scratchpad>/35_parts/G_{A5_w3,D5_w5}_p1.pkl`
read-only, writes only its log) and its logs `proofs/checks/35_logs/sandwich_all_{A5_w3,D5_w5}.log` (both "watchdog:
exit 0"). Nothing else was written; the referee's files (`R35_*`, `R38_*`) and data were only read. Referee logs cited
here that were produced outside the watchdog (no watchdog line, complete output): `R35_logs/{d0,h3,d6,klrw_A5_w3,
klrw_D5_w5,cmp_lambda,selftest}.log`.]
[after R35b — files of this revision: only this file was edited (Edit tool only). Read, not written: `R35b_referee.md`,
R35b's logs `checks/R35b_logs/{cosets_A5_w3,cosets_D5_w5,sandwich_D5_w5,sandwich_A5_w3}.log` (all end "watchdog: exit 0"),
R35's logs `idem_D5_w5_p1_ctl.log`, `idem_D5_w5_p1_ctl_type1623_deg5.log`, and the cited passages of 30, 40, R40. No new
script, no computation, no git command.]
