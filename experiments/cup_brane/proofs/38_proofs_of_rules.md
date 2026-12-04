# 38 — Proofs of computed rules (front 38)

> **[after R38] Correction of record — hypothesis (HI) and "identity components suffice" (P32.2) are FALSE in
> general.** The referee (`R38_referee.md` §3.10) found whole states of `E_7 ω_7` with a `δ = 2` self double coset `D`
> whose run-minimal representative `d` has a **4-cycle** (so (HI) fails; so do (HCyc) and the referee's further
> weakening). At one such state, `Ψ_D − Ψ_{D^{−1}}` is non-zero (Theorem 38.2, proved) but its **identity component
> vanishes** — computed, and only **probabilistically**: a rank deficit modulo two primes and vanishing of the
> combination at 40 fresh random points per prime (parameters 1), not a symbolic proof. State, coset and counts: at
> Theorem 38.4, "Scope after R38". **Theorem 38.4 itself stands**: it is correct under (HI); (HI) is *proved* only when
> every colour occurs at most twice (Cor. 38.4′) and *checked* at every whole class of the twelve scanned cases (38's
> scan and the referee's independent rescan); it is not a theorem beyond them. **Practical consequence (R38 §3.10,
> §2 (v)): no computed case of the project is affected; beyond the scanned cases (HI) must be checked at the type, or the
> full operators (another class coefficient, e.g. that of `[d]`, which separates `D` from `D^{−1}`) used instead of the
> identity component.** With the observed — computed, not proved — symmetry `Id(Ψ_D) = Id(Ψ_{D^{−1}})`, P32.2 at a whole
> state is *equivalent* to (HI) there (referee's one-line argument, at Theorem 38.4). The other proofs of this file
> were confirmed by the referee (R38 §0), after small gaps were closed, hypotheses made explicit and one consequence for
> 35 corrected (REVISION NOTES; §6.1–§6.6; what the referee did not check is listed at the end of §6.2).

## RESUME NOTES (keep at the top; updated after every step)

### CURRENT STATE (`date`: 2026-12-03 15:16 PST) — HANDED BACK [after R38: revised 18:03–, see the first bullet]

* **[after R38] 2026-12-03 18:03 PST (by `date`): revision started** by a fixer after the referee report
  `R38_referee.md` (verdict: no error in the main theorems 38.2, 38.4 under (HI), 38.7, 38.7′; **(HI) and P32.2 fail in
  `E_7 ω_7`**; small gaps, unstated hypotheses and one overstated consequence, R38 §7; repair list R38 §8, items
  1–12). Every change is marked
  "[after R38]"; weakened or withdrawn statements stay on record. Progress: REVISION NOTES below (one entry per item,
  updated after each item). Only this file is edited; no new computation; no git command. Nothing of mine is running.
* **[after R38] 18:14 PST: revision FINISHED** — all twelve repair items applied, none declined (REVISION NOTES).
  Main changes: box at the top and "Scope after R38" at Theorem 38.4 (the `E_7 ω_7` counterexample to (HI) and to P32.2,
  probabilistic; the reformulation "(HI) ⟺ every `δ = 2` self coset is self-inverse"; the conjectural equivalence
  "P32.2 ⟺ (HI)"; scope; practical consequence); gaps closed in Lemma 38.1(a) and Cor. 38.11(a) (the latter extended by
  me to all four cosets); hypotheses explicit in Theorem 38.2 (`[q⁰]G_ss = 1`) and Prop. 38.9(c); (H3) consequence for
  35 corrected; new §§6.1–6.6 (consequences with the referee's verdicts; referee's confirmations and own computations;
  literature; logs outside the watchdog; withdrawn/corrected list); Remark 38.4‴. **Nothing of mine is running** (I
  started no process; the `34_prop.py` and `R35_*` jobs are other agents' and were not touched). Natural next steps:
  a symbolic check of `Id(Ψ_D) = Id(Ψ_{D^{−1}})` at the `E_7 ω_7` state (would make the P32.2 failure a proof); a proof
  of the symmetry; (HI) — equivalently self-inverse `δ = 2` cosets — as a criterion to be checked per type before using
  Rule 32.8 in identity-component form; rerunning the 25 non-watchdog logs if wanted (all small).
* **15:16: front 38 finished and handed back. Nothing of mine is running.** All runs ended with "watchdog: exit 0" and
  are entered (§§1.4, 2, 3.1, 4.1, 5.1); §6 is the status. Not refereed. Summary: (a) basis theorem (no hypothesis) and
  identity-component injectivity under (HI) — unconditional when every colour occurs at most twice, (HI) verified at
  every whole class of twelve cases [after R38: **(HI) is false in general** — it fails at whole states of `E_7 ω_7`, and
  P32.2 fails there too (box at the top; Theorem 38.4, "Scope after R38"); "verified at every whole class of twelve
  cases" is not evidence for (HI) in general; "All runs ended with 'watchdog: exit 0'" in this bullet is inaccurate —
  25 of the logs were produced outside the watchdog (§6.5); "no hypothesis" — see R6 in the REVISION NOTES];
  (b) `Φ ≠ 0` for every move, word independence given `[q¹]C′ = 1`, `λ = 1` reduced
  to (P1)–(P3) (computed, not proved); (c) not proved, no counterexample; (d) criterion Prop. 38.9 (proved), tested
  332/332; (e) Lemma 38.10 / Cor. 38.11 (proved), tested on 15 140 squares.
* **14:52:** all of batch 3 done and entered except the last job, `38_cert_a.py A7_w4` — finished 15:15, entered.

* **14:21:** batch 2 finished (all "exit 0"); §§4.1, 5.1 filled. **Running (started 14:20):**
  `sh SCRATCH/38_parts/run_batch3.sh` — under the watchdog, one at a time: `38_test_b.py` on `sl_5 ω_2` (`--lower`),
  `D_5 ω_1` (inversion arrows), `sl_6 ω_3`, `D_5 ω_5` (150 inversion arrows each), then `38_cert_a.py` at three
  `D_6 ω_6` states and one `sl_8 ω_4` state (logs `checks/38_logs/test_b_*.log`, `cert_a_*.log`). Remaining: enter these
  in §§2.1–2.2, 1.4; final report.

* **14:10:** §3.1 filled (no (F5) counterexample in samples of `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`, `sl_7 ω_3`). Batch 2 now
  at `38_test_d.py A5_w3` (332 arrows, started 14:09), then `38_test_e.py` on four cases; batch 3 not started.

* **Started** 2026-12-03 12:44 PST (by `date`). Session restarted by the coordinator at about 13:15; resumed 13:17.
  Read: README_FOR_PROVERS, CONVENTIONS, STATUS rows 26, 30–35, 32 and R32 (all), 26 §§1, 4, 7.1, 35 §§1, 2, 5,
  31 §§0–1.2, `R32_lib.py`, 37 §2 (Prop. 37.2).
* **Proved and written (§1):** Lemma 38.0/38.1 (top term of any push–pull element, inversions allowed; `Φ_D ≠ 0`
  always); **Theorem 38.2** (basis `{e_1(R)g_T} ∪ {Ψ_D}` of `B_2(T,T)`, no hypothesis; also makes 37's `det N ≠ 0`
  automatic); Lemmas 38.A, 38.5, 38.6; **Theorem 38.4** (identity component injective on `B_2(T,T)` under (HI): every
  `δ = 2` self-coset has an involutive run-minimal `d`). (HI) holds at every `δ = 2` coset of all whole classes of the
  seven cases, `D_6 ω_1`, `sl_7 ω_3` (logs `checks/38_logs/hm_scan_*.log`); weaker (HR), (HC) fail in threshold cases.
* **§2 written (13:33):** Prop. 38.7 (`Φ_D ≠ 0` for every double coset, inversions allowed), Cor. 38.7′ (push–pull
  bases in the lowest degree: removes the `ncc = 0` hypotheses of 35 Thm 35.2(b), Prop. 35.4(b)), Prop. 38.8
  (independence of the reduced word given `[q¹]C′ = 1`), §2.2 (what "canonical arrow" and "`λ = 1`" mean; `λ = 1`
  reduced to (P1)–(P3), computed on `sl_4 ω_2`, `D_4 ω_1`, not proved).
* **13:38:** §1.4 complete: (HI) holds at **every whole class of all twelve cases** (incl. `D_6 ω_6`, `E_6 ω_1`,
  `sl_8 ω_4` in full); lemma tests pass with controls in seven cases. §3 (c: not proved; reformulation, failed mechanism,
  search running), §4 (d: Prop. 38.9 criterion, proved; test running), §5 (e: Lemma 38.10 + Cor. 38.11, proved; tested
  on three cases, four running) written.
* **Running (started 13:37):** `sh SCRATCH/38_parts/run_batch2.sh` — sequentially under the watchdog: (F5) searches
  `38_f5_search.py` on `D_6 ω_6` (900 states), `E_6 ω_1` (600), `sl_8 ω_4` (600), `sl_7 ω_3` (400) (logs
  `checks/38_logs/f5_search_*`), then `38_test_d.py A5_w3` (all eligible arrows, log `test_d_A5_w3_all.log`), then
  `38_test_e.py` on `sl_6 ω_2`, `D_5 ω_1`, `sl_6 ω_3`, `D_5 ω_5` (logs `test_e_*.log`). If killed: rerun the remaining
  lines of that script (deterministic, seeds fixed).
* **13:44:** §6 Status written; Remark 38.4″ ((HCyc), weaker than (HI)) and Cor. 38.4′ (P32.2 unconditional when every
  colour occurs at most twice) added; a route to (HI) for run-free states tested and found to need more (§1.3, end).
* **Still to do:** fill §§3.1, 4.1, 5.1 from the batch-2 logs; then run `SCRATCH/38_parts/run_batch3.sh` ((b) checks
  (B1)–(B5) on `sl_5 ω_2`, `D_5 ω_1` inversion arrows, samples of inversion arrows of `sl_6 ω_3`, `D_5 ω_5`; then
  the direct certificate `38_cert_a.py` at three `D_6 ω_6` and one `sl_8 ω_4` whole state where (HC) fails; logs
  `checks/38_logs/test_b_*.log`, `cert_a_*.log`) and enter them in §§1.4, 2; final report.
* **To resume:** check the last lines of the logs named in §1.4; rerun a killed job with the same command (the scripts
  are deterministic; seeds fixed).
* **Files of this front:** this file; scripts `checks/38_lib.py`, `38_hm_scan.py`, `38_test_a.py`, `38_test_b.py`,
  `38_test_d.py`, `38_test_e.py`, `38_f5_search.py`, `38_triangle.py`, `38_factor_check.py`, `38_cert_a.py`; logs
  `checks/38_logs/`; data `checks/38_data/` (empty);
  scratch `SCRATCH/38_parts/` with SCRATCH =
  `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`.
* **To resume:** read this block, then the section of the statement in progress.

## REVISION NOTES (after R38)

*Fixer for the referee report `R38_referee.md`, started 2026-12-03 18:03 PST. Every changed passage is marked
"[after R38]". Results that are the referee's, not the author's, are labelled as such and cited to `R38_referee.md`
(section) and its logs `checks/R38_logs/`; before quoting a number the fixer read the last lines of the log named. A
closing argument of the referee is tagged [proved] only where the fixer checked it line by line (said so at each).
Withdrawn or weakened statements are kept in place, marked; nothing was deleted. Status of each item of the repair list
R38 §8 (numbering of R38):*

* R1 ((H3) of 35 Thm 35.2 — overstated consequence) — **applied** (§2.1 after Prop. 38.7: old clause struck, kept,
  corrected with the exception for the closed formula of `λ_V` and what replaces it; §6 "Proved completely" bullet; §6
  closing paragraph; §6.1). Checked against 35 Thm 35.2 (statement and proof: (H3) "only used to know `Φ ≠ 0`" in the
  statement, but the closed formula in (a) is Lemma 35.1(c), which needs `ncc = 0`) and 35 §7 (the `D_6 ω_6` cover with
  `ncc = 1`, where the closed formula does not apply and `λ_V` was computed in the representation).
* R2 (Prop. 38.9(c): adjacent summands whole; `F` direct, `m − 1` rows) — **applied** (tag of Prop. 38.9; a marked
  paragraph after (c); §6 bullet). Checked: the proof of (c) uses `ε_W = a_Wb_W/λ_W` with `a_W = Φ_{x→t_W}` and
  `Hom(P′_y,P′_{t_W})_1` spanned by a push–pull — both need a whole `W` with whole state; directness from distinct
  blocks, `dim F = m − 1` from (a). §4.1's scope sentence ("whole, multiplicity-free source summands") is within the
  corrected statement.
* R3 (Cor. 38.11(a): the segment-preserving `δ = 1` cosets) — **applied** (proof of Cor. 38.11: marked paragraph after
  "Likewise for `b`"; tag of the corollary; §6 bullet). Checked by the fixer line by line: additivity of `δ` and
  `δ^X(id) = 0` (`N_{id} = N_X`); a non-identity self coset of a whole state has `δ ≥ 2` (positive by 26 Prop. 26.2, even
  by 26 Lemma 26.4); `e_A ⊔ id_B` is run-minimal with `δ = δ^A(e_A)`; positivity excludes `δ ≤ −1`; uniqueness from
  `[q¹]C′ = 1`. *Found by the fixer, not in R38:* the same gap sits in the proof's first sentence — "the `δ = 1` coset
  `s → u_1` has representative `a ⊔ id_B`" (and, by "likewise", `s → u_2`) — and the referee's closing for `u_2 → v`
  ("`e_A = a` by uniqueness") presupposes it. Closed by the same argument with the wholeness of `T` and positivity at
  `(U_2, V)`, `(U_1, V)`; all within the corollary's hypotheses (four whole types). So "whole" is used for `T, U_1, U_2`,
  not only `U_1, U_2` as R38 §8 item 3 says.
* R4 (Lemma 38.1(a): Gysin and idempotent formulas on rational functions) — **applied** (a marked paragraph in the proof
  of Lemma 38.1, before "This is (a)"). Checked by the fixer before tagging [proved]: both routes of R38 §1. For the
  Dedekind route I made the domain precise — 32 Lemma 32.C is an identity only on block-symmetric arguments, so the
  argument runs on `R = V^G` (`G` the block, resp. run, group): coset sums of coefficients are determined on `R`
  (distinct cosets give distinct characters), and `Frac(R) = Frac(V)^G`. R38's wording ("holds on `Frac(V)` as soon as it
  holds on `V`") is right for the classical identity and the idempotent formula, and needs this reading for 32.C.
* R5 (Theorem 38.4: the displayed restriction; "in `𝒪_Λ`") — **applied** (proof of Theorem 38.4: old display struck and
  kept; corrected display with the factors `Π′` of the other inverted same-colour pairs, the sign `(−1)^k` and
  "`Δ_Λc′_d ∈ 𝒪_Λ` with non-zero residue in `K(Λ)`"). Checked: `Δ_Λ·Π_i r/(y_{q_i} − y_{p_i}) = (−1)^kΠ_i r_{c_i}`; the
  `Π′` forms do not vanish on `Λ` by the proof's own count; conclusion unchanged.
* R6 ("no positivity", "no hypothesis": wholeness in the sense `[q⁰]G_ss = 1`) — **applied** (§1.2 heading; Theorem
  38.2 statement; Theorem 38.4 "What the proof uses"; §6 Theorem 38.2 bullet; the RESUME NOTES summary bullet points
  here). Checked against 26 Prop. 26.2 (statement: whole ⟺ `[q⁰]G_ss = 1` ⟺ `δ(D) > 0` for every non-identity self
  coset; "only if" uses positivity) and the proof of Theorem 38.2 (wholeness enters only through 32 Lemma 32.0's count).
  Wording follows R38 §6 / §8 item 6; R38 §6's "non-zero parameters in a field `⊇ ℚ`" was already in §0 and is now
  repeated at Theorem 38.2.
* R7 (Prop. 38.9 (iv): "purely combinatorial") — **applied** (after the sentence in (iv); original kept). The count
  90 of 332 non-monomial is 38's own (§4.1: monomial at 242, not monomial at 90).
* R8 (§2.2: tie-break of the arrow code) — **applied** (marked paragraph after the definition of the canonical arrow).
  Checked by the fixer in `26_koszul.py` (`basis`: `outb.sort` on `(len(word), sum(de), str(word), tuple(de))`;
  `lazy_basis`: sort on the first three, then `combinations_with_replacement` order) and `26_koszul4.py` (`lazy_basis`, the
  same as the fast mode). Added: why the difference does not matter under (P2) (same preceding set in both orders).
* R9 (§0 (B1), (B2): literature) — **applied** (§0: "cited from memory" struck, R38 §4's references with "read by the
  referee", the remark that the double-coset minimum is only an exercise in Björner–Brenti, the referee's descent
  argument; §6 "Proved completely" header; Theorem 38.4 "What the proof uses" points to §6.4; new §6.4 with the list of
  what was read and what was not re-read — Chevalley, absolute irreducibility, Kostant–Kumar, Geck–Pfeiffer, Bourbaki).
  The descent argument was checked by the fixer: it needs "the only element of `D` without left descents in `S_t` and
  right descents in `S_s` is `d`", which in `S_n` is the uniqueness of the run-minimal element (26 Lemma 26.2,
  refereed) together with the descent characterisation recalled in R38 §1 (Lemma 38.0(c)); the length bookkeeping is the
  triangle inequality. I did not consult the book myself; the theorem numbers are the referee's.
* R10 (optional: weakened hypothesis after Theorem 38.4) — **applied** as Remark 38.4‴ (after Remark 38.4″), attributed
  to R38, with its failure at the `E_7 ω_7` state (`R38_logs/weak_E7_a.log`: 36 864 of 36 864 `(v,u)` fail, for both
  non-involutive cosets). Checked by the fixer line by line: `c_{[v∘d]} = β_Dr^f(top(d)/e_K)^v` by maximality and Lemma
  38.1(a); `γ_u = γ_e^u` from the run-factor formula; the denominator forms of `c′_x` are `v(Cov(d))` (the `Δ_R^x` forms are
  `v`-images of source-run pairs because `u` preserves runs); the three classes of `Cov(d)` are disjoint (inverted pairs
  of a run-minimal `d` lie in different source and different target runs; `e_K` pairs come from different blocks);
  bigons and monomials do not vanish on `Λ`; `x ∈ W_Λ`. No gap found.
* R11 (logs produced outside the watchdog) — **applied by marking, not by rerunning** (R38 allows "rerun (or mark)"; this
  revision runs no new computation): new §6.5 lists all 25 logs; markers at §1.4 (hm_scan), §1.3 (factor_check), §2.1
  (test_b), §3 (f5_search, triangle), §5.1 ("each 'exit 0'" was inaccurate), and in the RESUME NOTES summary bullet ("All
  runs ended with 'watchdog: exit 0'"). Checked by the fixer: a loop over `checks/38_logs/*.log` finds exactly these 25
  without any "watchdog" line (R38 §6's list, expanded: `hm_scan_{A3_w2,…,D6_w1}*` = 8 + 7 `_stored` logs), plus the
  superseded `hm_scan_D6_w6_all_v1_killed_by_session_restart.log`; the last lines of each of the 25 show a complete
  RESULT block.
* R12 ((HI) and P32.2 fail in `E_7 ω_7`; reformulation; scope of Theorem 38.4) — **applied**: box at the top; RESUME
  NOTES summary bullet; statement list (a); after the definition of (HI) (the reformulation `d` involution ⟺ `D = D^{−1}`,
  checked by the fixer: uniqueness of the minimal-length element, 26 Lemma 26.2); a block "Scope after R38" between the
  statement and the proof of Theorem 38.4 (the state, `d`, its cycles, the failures of (HCyc) and of the weakening, the
  class scan, the counts, the probabilistic P32.2 failure with its two primes, rank deficit and 40 fresh points, the
  observed symmetry at 395 pairs, the referee's one-line equivalence tagged "given the conjecture", the practical
  consequence); Remark 38.4″ (the referee's (HCyc) scan); Cor. 38.4′; "Without (HI)" (old sentence struck, kept,
  superseded); §1.4 (referee's confirmation; "not evidence in general"); §6 Status (Theorem 38.4 bullet; "Computed only").
  Every number checked against the last lines of `R38_logs/verify_ce_E7_a.log`, `verify_ce_E7_a_id.log`,
  `kernel_E7_a.log`, `weak_E7_a.log`, `class_hi_E7_a.log`, `walk_*.log` (the 30 printed NON-INVOLUTION lines of the `E_7`
  walk show 15 distinct states), `inverse_sym_*_params*.log` (97 + 96 + 65 + 69 + 49 + 14 + 5 = 395; controls
  4 + 61 + 71 + 2 + 36 + 55 + 32 = 261), `prune_check_*.log` (243 + 261 + 115 = 619), `hi_scan_*.log`. The one-line
  equivalence was checked by the fixer (⇐ Theorem 38.4; ⇒ Theorem 38.2 + the conjecture; second ⟺ the reformulation).
  *Fixer's precisions, not in R38:* (i) the rank and kernel runs for the `E_7` state are at parameters 1 (script
  docstrings); (ii) the 608 256 self double cosets of the `E_7` state include the identity coset (`R38_verify_ce.py`
  counts all cosets; R38 §3.10 says "all 608 256 non-identity"); (iii) the 395 symmetry pairs all have `δ ≥ 4` — in the
  cases sampled there is no non-self-inverse `δ = 2` coset — so the conjecture is applied at `δ = 2` by extrapolation;
  (iv) `D_8 ω_8` also has a colour occurring six times (content 1, 2, 3, 4, 5, 6, 3, 4) and showed no failure, so R38's
  "`E_7 ω_7`, the first case scanned where a colour occurs six times" holds only in the order of the runs.
* R38 §2 (consequences for 32, 35, 37 restated with the referee's verdicts) — **applied**: new §6.1, one bullet per
  consequence, worded as R38 §2 confirmed it — 32 Lemma 32.0 a basis theorem; 37's `det N ≠ 0` for every pair of states,
  **`T ≠ V` included (confirmed by the referee)**, R37's "(H-d) only when `Δ_2 ⊆ {D_0}`" superseded; `Φ ≠ 0` dropped from
  Rule 32.8, R32's certificate and **37's (H-c)** (the last not named in 38's first version), so 37 Thm 37.3′ needs only
  (H-a), (H-b); (H3) of 35.2 dropped except for the closed `λ_V` formula; `ncc = 0` of 35.2(b), 35.4(b) dropped; P32.2
  follows where (HI) holds and fails in general. Markers at §1.2 "Consequences", Cor. 38.7′, §2.1, §6. 32, 35, 37 not
  edited.
* R38 §3 (the referee's own computations) — **applied**: new §6.2 "Confirmed independently by the referee" and §6.3
  "Computed by the referee, not by me" (the extended (F5) search over 53 501 arrows; the (HI) search beyond the twelve
  cases; word independence outside the hypothesis of Prop. 38.8; the triangular, non-diagonal `N` at 490 pairs), with
  pointers to R38 sections and to `checks/R38_logs/`. Pointers from §1.4, §3, §3.1, Prop. 38.8, §1.2. Every number
  checked by the fixer against the last lines of its log: `f5_*.log` (arrows 6374 + 11 960 + 10 610 + 11 156 + 13 401 =
  53 501; `t` whole per case = sum of the three move types; no "COUNTEREXAMPLE" or "min delta < 0" key, which
  `R38_f5.py` prints only when non-zero), `words*_all.log` (27 524, 55 785, 827, 1001; arrows 248 + 6), `ops_offdiag_*.log`
  (490 = 123 + 135 + 106 + 78 + 28 + 11 + 5 + 4; non-diagonal 486), `ops_self_*.log`, `ops_pairs_*.log`, `klrw_*.log`
  (K1 `δ` counts 15 / 24 / 23 / 24 / 44; K2 inversion squares 19 + 8 + 9 = 36), `lemmas_*.log`, `hi_scan_*.log`. *Fixer's
  precision:* R38's "triangular non-diagonal `N` at 490 pairs" — `N` is triangular at all 490 and not diagonal at 486
  (R38 §3.6's own table; stated so in §6.3).
* R38 §§4, 6 (literature not re-read; remaining wording items) — **applied**: §6.4 (literature), the R38 §6 dependency
  list (after "Computed only" in §6), the referee's remark on Lemma 38.5 (after its proof; checked by the fixer), §6.6
  ("Withdrawn or corrected after R38"), §6 closing paragraph ("Nothing … found wrong", "Not refereed" superseded). The
  tags R38 §6 confirmed ("[proved]" for Lemmas 38.0, 38.1, 38.A, 38.5, 38.6, 38.10, Prop. 38.7, Cor. 38.7′; "[proved,
  given `[q¹]C′_{TU} = 1`]" for Prop. 38.8; "[proved under (HI)]" for Theorem 38.4; Cor. 38.4′) are unchanged.

**Revision finished 2026-12-03 18:14 PST: all twelve items of R38 §8 applied (R10, optional, included; R11 by marking,
not rerunning), and R38 §§2–4, 6 carried over; no item declined.** No claim was strengthened beyond the referee's
verdicts; the closing arguments of R38 (R3, R4, R9's descent line, R10, R12's reformulation and one-line equivalence,
the remark on Lemma 38.5) were checked line by line by the fixer before being tagged [proved]. *Points found by the
fixer, not in R38* (recorded where they apply): (a) Cor. 38.11(a) has the same gap at the cosets `s → u_1`, `s → u_2`
as at `u_2 → v`, `u_1 → v`, and R38's closing presupposes the former; closed by the same argument, with the wholeness of
`T` (R3). (b) The `E_7 ω_7` rank and kernel computations are at parameters 1 (R12). (c) The 608 256 self cosets of the
`E_7` state include the identity coset; R38 says "non-identity" (R12). (d) The 395 symmetry pairs all have `δ ≥ 4`, so
the conjectural equivalence rests on extrapolating the symmetry to `δ = 2` (R12). (e) `D_8 ω_8` also has a colour six
times (R12). (f) For 32 Lemma 32.C, R38's Dedekind sentence needs the domain "block-symmetric" (R4). (g) "Triangular
non-diagonal `N` at 490 pairs": non-diagonal at 486 of the 490 (R38 §3.6). Only this file was edited; no new
computation, no git command; nothing of mine is running.

## Statements (front 38)

(a) identity components suffice (P32.2 of 32) [after R38: **false in general** — fails in `E_7 ω_7`; proved under (HI),
Theorem 38.4]; (b) the scalar of the push–pull arrow; (c) `[q¹]C′_{TU} ≤ 1`;
(d) the arrow rule at complement types (Rule SHORT of 35 §5); (e) the shape rule for commuting squares (Conjecture 31.3,
simplest shape).

## 0. Setting and conventions

As in 32 §3 and 35 §1 (README, CONVENTIONS, 01 Def. A.2). `κ ⊇ ℚ` a field, all parameters `r_c, t_{cc′}, u_k` non-zero
elements of `κ`. Products `ab` = first `a`, then `b`. `V = ⊕_s V_s`, `V_s = κ[y_p : p a black position of s]`, the
polynomial representation with the **right** action (faithful: 01 Thm A.5(v)). Positions are `0, …, n−1`.

* **Substitutions.** For a bijection `π` of the positions, `f^π(y) := f(y_{π(0)}, …, y_{π(n−1)})`; then
  `(f^π)^σ = f^{σ∘π}`. For a word `ψ_{i_1}⋯ψ_{i_L}` the relevant `π` is the bijection of the diagram (the strand at `p`
  ends at `π(p)`). This is the convention of the referee's library `checks/R32_lib.py` (validated against klrw, R32 §2.0),
  which every script of this front imports read-only.
* `W_{s,t}` := the colour-preserving bijections `s → t` (reds in order), `W_s := W_{s,s}`; `S_s ⊆ W_s` the run group
  (generated by the adjacent transpositions inside the runs of `s`; a standard parabolic subgroup of `S_n`).
* **Operators.** Every `a ∈ e_sAe_t` acts on `V_s` by `f ↦ f·a = Σ_{π ∈ W_{s,t}} c_π(a)·f^π` with `c_π(a) ∈ Frac(V_t)`
  (Lemma 38.0(a)); the `c_π` are unique (Dedekind's lemma: distinct `π` give distinct characters `f ↦ f^π` of `V_s`).
  On `M_s := V_s^{S_s}` (run-symmetric inputs) `f^π` depends only on the **class** `[π] := πS_s`, and the operator is
  `Σ_{[π]} c_{[π]} f^π` with `c_{[π]} = Σ_{π′ ∈ πS_s} c_{π′}`, again unique (32 §3). The **identity component** of
  `a ∈ g_sAg_s` is `Id(a) := c_{[e]}(a)` (32 §3, R32 §1).
* **Double cosets** `D = S_t d S_s ⊆ W_{s,t}`, `d` the run-minimal representative = the unique element of minimal length
  of `D` in `S_n` (26 Lemma 26.2); `δ(D) = deg ψ_d − N_s − N_t + 2N_d`. **Bruhat order** `≤` is that of `S_n`; for
  double cosets `D′ ≼ D :⟺ d′ ≤ d`. Standard facts used ~~[lit, cited from memory, not re-read for this front]~~
  [after R38, R9: references checked in the source **by the referee** (R38 §4), as given below; not re-read by me]:
  (B1) *subword property*: if `i_1⋯i_L` is a reduced word of `w`, the product of any subword is `≤ w`
  (Björner–Brenti, *Combinatorics of Coxeter groups*, Thm 2.2.2 with the deletion property); (B2) every `x ∈ D` can be
  written `x = u·d·v` with `u ∈ S_t`, `v ∈ S_s` and `ℓ(x) = ℓ(u) + ℓ(d) + ℓ(v)` (the parabolic double-coset
  decomposition already used in 26 Lemma 26.2, Geck–Pfeiffer 2.1.7), hence `d ≤ x` by (B1).
  [after R38, R9 — precise references (R38 §4; "read" = read by the referee). (B1): Björner–Brenti, *Combinatorics of
  Coxeter Groups*, GTM 231 (2005), **Thm 2.2.2** (`u ≤ w` iff a reduced word of `w` contains a *reduced* subword for `u`)
  and **Cor. 2.2.3** [read]; since Lemma 38.0 deletes several letters, the subword may be non-reduced: by **Cor.
  1.4.8(i)** — a consequence of the **Deletion Property, Prop. 1.4.7** [read] — it contains a reduced expression of its
  product as a subword, which is then a reduced subword of the reduced word of `w`, and Thm 2.2.2 applies. (B2): the
  unique element of minimal length of a parabolic double coset is Björner–Brenti **Exercise 2.15** [read; **only an
  exercise there**]; the one-sided factorisation with lengths adding is **Prop. 2.4.4** [read]; Bourbaki, *Lie*, ch. IV
  §1 Ex. 3, and Geck–Pfeiffer (2000) §2.1 (Prop. 2.1.7, as cited by 26 Lemma 26.2) [not re-read]. The length-additive
  factorisation follows by the referee's **descent argument** [proved; checked by the fixer]: by induction on `ℓ(x)`.
  If `x = d`, take `u = v = e`. If `x ≠ d`, then `x` is not run-minimal (the run-minimal element of `D` is unique, 26
  Lemma 26.2), so it has a left descent `s_i ∈ S_t` (`ℓ(s_ix) < ℓ(x)`, i.e. `x^{−1}(i) > x^{−1}(i+1)` with `i, i+1` in
  one run of `t`) or a right descent `s_j ∈ S_s` (`x(j) > x(j+1)`, `j, j+1` in one run of `s`); say left. Then
  `s_ix ∈ D`, `ℓ(s_ix) = ℓ(x) − 1`, by induction `s_ix = u′dv′` with lengths adding, and `x = (s_iu′)dv′` with
  `ℓ(x) = 1 + ℓ(u′) + ℓ(d) + ℓ(v′) ≥ ℓ(s_iu′) + ℓ(d) + ℓ(v′) ≥ ℓ(x)`, so the lengths add; right descents likewise. The
  hypotheses (standard parabolic subgroups, `S_t` on the left, `S_s` on the right, ordinary length of `S_n`) are those
  of Lemma 38.0(c) (R38 §1, §4). Other literature: §6.4.]
* `ncc(d)` = the number of same-colour pairs inverted by `d`; pieces `K`, `f_t`, `e_K`, `w^t` (block reversal) as in 32 §2
  and 35 §1; `Φ_D := g_sψ_dψ_{w^t}g_t` the **push–pull element** of `D` (any reduced word of `d`, bubble sort for `w^t`);
  for `s = t` write `Ψ_D`. Idempotents `g_s` are products over the runs of factors `r_c^{−ℓ(w_0)}x^aψ_{w_0}` (26 §4,
  32 Lemma 32.A); for every state `f·g_s = f` on `M_s` and `V_s·g_s = M_s` (32 Lemma 32.A; 35 Lemma 35.1's proof notes
  that wholeness is not used).

## 1. Statement (a): `B_2(T,T)` and its identity components

### 1.1 Top terms of push–pull elements (inversions allowed)

**Lemma 38.0 [proved].** Let `s, t` be states and `i_1 ⋯ i_L` a word from `s` to `t`.
(a) The operator of `ψ_{i_1}⋯ψ_{i_L}` on `V_s` is a sum over the subsets `J` of the same-colour letters, the term of `J`
being `c_J·f^{π_J}` with `π_J ∈ W_{s,t}` the product of the letters not in `J`; every denominator of every `c_J` is a
product of linear forms `y_x − y_z` with `x, z` positions of `t` of the same colour.
(b) If the word is a reduced word of `d ∈ W_{s,t}`, then `π_J < d` (strictly, in Bruhat order) for `J ≠ ∅`, and the
coefficient of `f^d` is
  **`top(d) := Π_{p<q, d(p)>d(q)} τ_{pq}`**, with `τ_{pq} = r_c/(y_{d(p)} − y_{d(q)})` if `s_p = s_q = c` (black),
  `τ_{pq} = 1` if the crossing goes up in the colour order (`key(s_p) < key(s_q)`), and
  `τ_{pq} = Q_{s_q s_p}(y_{d(q)}, y_{d(p)})` (the bigon of the target pair, 01 Def. A.2) otherwise;
in particular it does not depend on the reduced word.
(c) If moreover `d` is the run-minimal representative of its double coset `D`, then `π_J ∉ D` for `J ≠ ∅`.
*Proof.* (a) 01 Def. A.2: a same-colour letter at positions `j, j+1` acts by `r_c(f − f^{(j\,j+1)})/(y_j − y_{j+1})`,
i.e. it has an identity term and a swap term; a different-colour letter (or black–red) acts by `f^{(j\,j+1)}` times `1`
or a bigon polynomial. Deleting a same-colour letter does not change the intermediate states (it swaps two equal
letters), so every subword is a word from `s` to `t` and `π_J ∈ W_{s,t}`. Composition substitutes the earlier
coefficients by the later substitutions (`(f^π)^σ = f^{σ∘π}`), which are colour-preserving bijections; so the form
`y_j − y_{j+1}` of a same-colour letter becomes `y_{σ(j)} − y_{σ(j+1)}` with `σ(j), σ(j+1)` positions of one colour in `t`.
(b) `π_J` is the product of a subword with `L − |J| < L = ℓ(d)` letters, so `ℓ(π_J) < ℓ(d)` and (B1) gives `π_J ≤ d`,
`π_J ≠ d`. The term `J = ∅` is the product of the swap coefficients of all letters, each transported by the later
substitutions: in a reduced word every inverted pair `p < q` crosses exactly once, with `p` on the left before the
crossing; the later letters send position `j` (now holding `q`) to `d(q)` and `j+1` (holding `p`) to `d(p)`. So the
same-colour letter `−r_c/(y_j − y_{j+1})` becomes `r_c/(y_{d(p)} − y_{d(q)})`, and the bigon `Q_{s_qs_p}(y_j, y_{j+1})`
becomes `Q_{s_qs_p}(y_{d(q)}, y_{d(p)})`. The product runs over the inverted pairs only, so it is word-independent.
(c) If `π_J ∈ D` then `d ≤ π_J` by (B2), contradicting (b). ∎
[computed: `top(d)` = the coefficient of `d` in the operator of the bubble-sort word at all 112 + 15 `δ = 2` cosets of
`D_4 ω_1`, `sl_4 ω_2` with all parameters kept (check (L2) of `checks/38_test_a.py`, logs
`checks/38_logs/test_a_{D4_w1,A3_w2}_params.log`); a first version of the script had the opposite sign for the
same-colour factor and failed this check at 15 of 16 cosets — the sign written above is the one that passed.]

**Lemma 38.1 (push–pull elements, any double coset) [proved].** Let `s, t` be states, `D: s → t` a double coset with
run-minimal `d`. Then on `M_s`:
(a) the part of the operator of `Φ_D` supported on the classes inside `D` is
    `f ↦ r^{f_t} Σ_{v ∈ S_t/S_K} v(top(d)/e_K) · f^{v∘d}`;
    in particular **the coefficient of the class `[d]` is `r^{f_t}·top(d)/e_K ≠ 0`, and `Φ_D ≠ 0`**;
(b) every class occurring in the operator of `Φ_D` lies in a double coset `D′` with `D′ ≼ D`;
(c) `deg Φ_D = δ(D) + N_s − N_t` (35 Lemma 35.1(a) = 32 Lemma 32.2's computation, valid for any double coset).
*Proof.* For `f ∈ M_s`, `f·g_s = f`. By Lemma 38.0, `f·ψ_d = top(d)·f^d + Σ_{J≠∅} c_J f^{π_J}`, with every `π_J` in a
double coset `≺ D` (its minimal element is `≤ π_J < d`, by (B2), (B1)). The operators of `ψ_{w^t}` and `g_t` have all
their substitutions in `S_t` (their letters are same-colour crossings inside runs of `t`, and dots), and composing with
`u ∈ S_t` on the target side keeps the double coset (`[u∘π]` and `π` lie in the same `S_t × S_s` double coset). This
proves (b), and shows that the `D`-part of the operator is `(top(d)·f^d)·ψ_{w^t}·g_t`.
*Block symmetry.* Let `K` be a piece (strands of a source run `R` sent into a target run `R′`). Pieces are intervals in
`s` and in `t` (32 §2, after R32). If `q ∉ R` is inverted with some `p ∈ K`, it is inverted with every `p′ ∈ K`: say
`p < q`; `q ∉ R` and `R` is an interval, so `q > max R ≥ p′`; `d(q) < d(p)` and `d(q) ∉ R′` (if `d(q) ∈ R′`, then
`d^{−1}` increasing on `R′` would give `q < p`), so `d(q) < min R′ ≤ d(p′)` (the case `q < p` is symmetric); and two
strands of one piece are never inverted (`d` is increasing on `R`). So `top(d)` is a product over pieces `K` and strands
`q` (or pairs of pieces) of factors symmetric in `{y_{d(p)} : p ∈ K}`, i.e. symmetric in every **block** `d(K)`; `f^d`
is block-symmetric because `f` is symmetric in the source runs. — Lemma 32.C (Gysin formula, proved in 32 after R32)
applied run by run gives `(top(d)f^d)·ψ_{w^t} = r^{f_t}Σ_{v∈S_t/S_K} v(top(d)f^d/e_K)`, which is `S_t`-symmetric; a run
factor of `g_t` acts on rational functions by `F ↦ ∂_{w_0}(y^aF)` (32 Lemma 32.A), which is the identity on symmetric `F`
(`∂_{w_0}` is linear over symmetric rational functions and `∂_{w_0}(y^a) = 1`, 32 Lemma 32.A).
[after R38, R4 — *the missing line* (R38 §1, Lemma 38.1; argument of the referee, checked by the fixer) [proved]: 32 Lemma
32.C and the run-factor formula are stated and proved in 32 for polynomials, but are applied here to the **rational**
function `top(d)·f^d`. They hold for rational arguments. Here the operator of a word on `Frac(V)` means the composite of
the generators' formulas of 01 Def. A.2 extended to `Frac(V)` (its restriction to `V` is the polynomial representation);
it has the form `F ↦ Σ_π c_πF^π`, `c_π ∈ Frac(V)`, and so do the right-hand sides `Σ_{v∈S_t/S_K}v(F/e_K)` and
`F ↦ F`. Let `G` be the block group (resp. the run group) and `R = V^G`. For `F` `G`-invariant, `F^π` depends only on the
coset `πG`, so on `Frac(V)^G` each side is `Σ_{[π]}C_{[π]}F^π` with `C_{[π]}` the coset sums of its coefficients; distinct
cosets give distinct characters `R → Frac(V)`, so by Dedekind's lemma the coset sums are determined by the values on
`R`, where the two sides agree (32 Lemmas 32.C, 32.A). Hence they agree on `Frac(R) = Frac(V)^G` (a `G`-invariant `a/b`
equals `(a·Π_{g≠e}b^g)/Π_g b^g`, with invariant numerator and denominator), which contains `top(d)·f^d` (block-symmetric,
above). Alternatively, rerun 32's proofs: they use only the classical identity for `∂_{w_0}`, `∂_{uv} = ∂_u∂_v` for
length-additive products and the linearity of `∂_i` over `s_i`-invariant rational functions, all valid on `Frac(V)`.]
This is (a); the classes
`[v∘d]`, `v ∈ S_t/S_K`, are pairwise distinct (`[v∘d] = [d]` iff `v ∈ dS_sd^{−1} ∩ S_t = S_K`, 32 Prop. 32.4(a)), so
the coefficient of `[d]` is the `v = 1` term. `top(d) ≠ 0` (non-zero parameters, `Q ≠ 0`), so by Dedekind's lemma
`Φ_D ≠ 0`. ∎
*Remark.* For `ncc(d) = 0` this is 32 Prop. 32.4(a) / 35 Lemma 35.1(b) (where the `D`-part is the whole operator). The
new point is that with same-colour inversions the lower subwords land in strictly lower double cosets, so the top part is
still computable and non-zero.
[computed, check (L1), (L2) of `checks/38_test_a.py`: support in double cosets `≼ D` and the coefficient of `[d]` at
every `δ = 2` self-coset of all whole types of `sl_4 ω_2`, `D_4 ω_1` (parameters kept) — see §1.4 for the other cases.]

### 1.2 A basis of `B_2(T,T)` (no hypothesis) [after R38: other than wholeness in the sense `[q⁰]G_ss = 1`; see below]

**Theorem 38.2 (basis) [proved].** Let `T` be a whole type with state `s` and idempotent `g_T` (32 (H1)).
[after R38, R6: "whole" here in the **combinatorial sense `[q⁰]G_ss = 1`**, i.e. every non-identity self double coset of
`s` has `δ > 0` (26 Prop. 26.2) — this is what the count of 32 Lemma 32.0 uses. If "whole" is read as "`Ag_s`
indecomposable", `δ > 0` is the "only if" of 26 Prop. 26.2, which uses positivity. The independence part of the proof
holds at any state. Parameters non-zero in a field `κ ⊇ ℚ` (§0), so that `top(d) ≠ 0`.] Then
    `{e_1(R)·g_T : R a run of s} ∪ {Ψ_D : D ≠ S_s a self double coset of s with δ(D) = 2}`
is a basis of `B_2(T,T) = (g_TAg_T)_2`, for any choice of the reduced words of the `d_D`.
*Proof.* Degrees: `e_1(R)` has degree 2; `deg Ψ_D = δ(D) = 2` (Lemma 38.1(c) with `s = t`). Independence: let
`p·g_T + Σ_D β_DΨ_D = 0` with `p ∈ span{e_1(R)}`, `β_D ∈ κ`. If some `β_D ≠ 0`, choose `D` maximal for `≼` among them.
The coefficient of the class `[d]` in the operator on `M_s`: `p·g_T` acts by multiplication by `p` (identity class only,
and `[d] ≠ [e]` as `D ≠ S_s`); `Ψ_{D′}` with `β_{D′} ≠ 0`, `D′ ≠ D` has no class in `D` (Lemma 38.1(b): its classes lie
in double cosets `≼ D′`, and `D ≼ D′` would contradict maximality); so the coefficient is
`β_D r^f top(d)/e_K ≠ 0` (Lemma 38.1(a)) — a contradiction. Hence all `β_D = 0`, and `p = 0` since `p·g_T` acts by
multiplication by `p` (faithfulness; the `e_1(R)` are linearly independent polynomials). The number of elements is
`#runs + #{δ = 2}` `= dim B_2(T,T)` (32 Lemma 32.0, proved). ∎
*Consequences.* (i) 32 Lemma 32.0 is upgraded from a dimension formula to a basis theorem (R32 Errors 5, R5 asked for
this): R32's computed basis certificate (R32 §1 (iii)) is now a theorem. (ii) The same triangularity shows, for whole
`T ≠ V`, that front 37's matrix `N = (c_{D′}(Ψ_D))_{D,D′ ∈ Δ_2}` (37 Prop. 37.2) is triangular for any linear extension of
`≼` with non-zero diagonal (Lemma 38.1(a), (b)): **`det N ≠ 0` always**, so 37 Prop. 37.2(a) holds without its
hypothesis and without (I2). (Stated here only as a corollary of Lemma 38.1; the statement and its use are 37's.)
[after R38: both consequences **confirmed by the referee** (R38 §2 (i), (ii)). (i) holds at every whole type `T` (in the
sense of R6, Theorem 38.2) with idempotent of 32's form (H1), for any reduced words. (ii) holds for **any pair of states**,
in particular for pairs `T ≠ V`: 37 §1's `c_D(x)` is exactly the class coefficient of Lemma 38.1, which is stated and
proved for arbitrary `s → t`, so `N` is triangular for any linear extension of `≼` with diagonal entries
`N_{D,D} = r^f top(d)/e_K ≠ 0`, and `det N = Π_D N_{D,D} ≠ 0` as a rational function (the points with `det N(p) ≠ 0` are
those where no diagonal entry vanishes). R37's verdict "(H-d) proved only when `Δ_2 ⊆ {D_0}`" is superseded, and 37
Theorem 37.3′ holds with (H-d) dropped. The referee computed `N` triangular with non-zero diagonal at 490 pairs `T ≠ V`
with two or more `δ = 2` cosets — not diagonal at 486 of them (§6.3). All consequences are collected in §6.1.]

### 1.3 The identity component is injective (under (HI))

**Lemma 38.A (separation of residue classes) [proved].** Let `M` be a commutative `κ`-algebra, `(A, 𝔫)` a commutative
local `κ`-algebra with `𝔫^N = 0` and residue field `k = A/𝔫`, and `χ_1, …, χ_m : M → A` homomorphisms of `κ`-algebras.
Group the indices by the residue characters `χ̄_i : M → k`. If `F_1, …, F_m ∈ A` satisfy `Σ_i F_iχ_i(f) = 0` for all
`f ∈ M`, then for every group `G` there are units `ν_i ∈ A^×` (`i ∈ G`) with **one common residue** `ν̄_G ≠ 0` such that
`Σ_{i∈G} F_iν_iχ_i(f) = 0` for all `f ∈ M`.
*Proof.* The distinct residue characters are distinct `κ`-linear maps `M → k`; `κ` is infinite, so some `a ∈ M` has
pairwise distinct values `χ̄_G(a)` on the groups (avoid finitely many proper subspaces `ker(χ̄_G − χ̄_{G′})`). Choose
lifts `λ_{G′} ∈ A` of `χ̄_{G′}(a)` and put `P(T) = Π_{G′ ≠ G}(T − λ_{G′})^N ∈ A[T]`, `P = Σ_k p_kT^k`. Then
`Σ_i F_iP(χ_i(a))χ_i(f) = Σ_k p_k Σ_i F_iχ_i(a^kf) = 0`. For `i ∈ G′ ≠ G`, `χ_i(a) − λ_{G′} ∈ 𝔫`, so `P(χ_i(a)) = 0`;
for `i ∈ G`, `ν_i := P(χ_i(a))` has residue `Π_{G′≠G}(χ̄_G(a) − χ̄_{G′}(a))^N ≠ 0`, the same for all `i ∈ G`. ∎

**Lemma 38.5 (simple poles) [proved].** Let `O = Σ_{π ∈ W_{s,t}} c_π f^π` be an operator `V_s → Frac(V_t)` whose
coefficients have denominators that are products of same-colour forms `y_x − y_z`, and suppose `O(V_s) ⊆ V_t`. Let
`a ≠ b` be positions of one colour of `t`, `H = {y_a = y_b}`, `α = y_a − y_b`, `τ = (a\,b)`. Then every `c_π` has at most a
simple pole along `H`, and `Res_H c_π + Res_H c_{τ∘π} = 0` (`Res_H c := (αc)|_H`). Consequently
`Δ_c(t)·c_π ∈ V_t`, `Δ_c(t) := Π_{x<z, same colour in t}(y_x − y_z)`. In particular this holds for the operator of every
element of `e_sAe_t` (Lemma 38.0(a)).
*Proof.* Let `𝒪_H` be the local ring of `V_t` at the prime `(α)` (a discrete valuation ring with residue field
`K(H) = Frac(V_t/α)`), `m := max_π ord_H(c_π)` the largest pole order. Suppose `m ≥ 2`. Put `F_π := α^m c_π ∈ 𝒪_H` and
`A := 𝒪_H/(α²)`, `χ_π(f) := f^π mod α²` (`f ∈ V_s`). Then `Σ_π F_πχ_π(f) = α^m O(f) ≡ 0` in `A`. The residue characters
`f ↦ f^π|_H` and `f ↦ f^{π′}|_H` agree iff `π′ ∈ {π, τ∘π}` (apply them to the coordinate functions: `y_{π(i)}|_H =
y_{π′(i)}|_H` for all `i` iff `π′(i) = π(i)` or `{π(i), π′(i)} = {a, b}`). By Lemma 38.A,
`F_πν f^π + F_{τπ}ν′ f^{τπ} ≡ 0 (mod α²)` for all `f`, with `ν̄ = ν̄′ ≠ 0`. Take `f = 1`: `F_πν + F_{τπ}ν′ ≡ 0 (mod α²)`.
Take `f` with `f^π = α` (`f = y_{π^{−1}(a)} − y_{π^{−1}(b)}`); then `f^{τπ} = (f^π)^τ = −α`, so
`(F_πν − F_{τπ}ν′)α ≡ 0 (mod α²)`, i.e. `F_πν − F_{τπ}ν′ ∈ α𝒪_H`. Reducing both mod `α`: `F̄_π + F̄_{τπ} = 0` and
`F̄_π − F̄_{τπ} = 0`, so `F̄_π = F̄_{τπ} = 0` — every `c_π` has pole order `< m` along `H`, contradicting the choice of `m`.
So `m ≤ 1`; then `f = 1` and `A = 𝒪_H/(α)` give `F̄_π + F̄_{τπ} = 0`, the residue relation. Each `c_π` thus has a
denominator dividing `Δ_c(t)` (its factors are same-colour forms, each at most once). ∎
[after R38 — referee's remark (R38 §1, §7 "suggestions"; checked by the fixer): the hypothesis on the denominators is
automatic for every operator `Σ c_πf^π` mapping `V_s` into `V_t`. For any other prime divisor `H` of `V_t` the residue
characters `f ↦ f^π|_H` (`π ∈ W_{s,t}`) are pairwise distinct — for `H = {y_a = y_b}` with `a, b` of different colours
because `τπ` is not colour-preserving, and for `H` not of this form because `y_{π(i)}|_H = y_{π′(i)}|_H` for all `i`
forces `π = π′` — so Lemma 38.A with singleton groups lowers any pole order along `H` as above. This is the local form
of the Kostant–Kumar description of the nil-Hecke ring (§6.4); the proof here does not need it.]

**Lemma 38.6 (the sign character near a diagonal) [proved].** Let `O = Σ_{π ∈ W_s} c_π f^π : V_s → V_s` with
`Δ_c(s)c_π ∈ V_s` for all `π` (Lemma 38.5). Let `𝒞` be a family of pairwise disjoint sets of positions, each of one
colour; `Λ := {y : y constant on every C ∈ 𝒞}`; `W_Λ := Π_{C∈𝒞} Sym(C) ⊆ W_s`; `N := Σ_C C(|C|,2)`;
`Δ_Λ := Π_C Π_{x<z ∈ C}(y_x − y_z)`; and for `h` with `Δ_c(s)h ∈ V_s` put `ρ_Λ(h) := (Δ_Λh)|_Λ` (well defined: the
factors of `Δ_c(s)` that vanish on `Λ` are exactly those of `Δ_Λ`). Then
    **`ρ_Λ(c_v) = sgn(v)·ρ_Λ(c_e)` for every `v ∈ W_Λ`.**
*Proof.* Let `𝒪_Λ` be the local ring of `V_s` at the prime `𝔭` of `Λ` (generated by the differences `y_x − y_z`,
`x, z ∈ C ∈ 𝒞`; a regular local ring, `gr_𝔪𝒪_Λ = K(Λ)[normal coordinates]`, `𝔪 = 𝔭𝒪_Λ`). `F_π := Δ_Λc_π ∈ 𝒪_Λ`, and
`Σ_π F_πf^π = Δ_ΛO(f) ∈ 𝔪^N`. Apply Lemma 38.A with `A = 𝒪_Λ/𝔪^N`, `χ_π(f) = f^π mod 𝔪^N`: the residue characters
`f ↦ f^π|_Λ` of `π, π′` agree iff `π′π^{−1}` maps every block (the sets `C` and the remaining single positions) into
itself, i.e. iff `π′ ∈ W_Λπ` (same coordinate argument as above). For the group `W_Λ = W_Λe`: `Σ_{v∈W_Λ} G_vf^v ∈ 𝔪^N`
for all `f`, with `G_v = F_vν_v`, `Ḡ_v = ν̄F̄_v`, `ν̄ ≠ 0`. Let `h_Λ` be the `κ`-span of the differences inside the blocks
(the reflection representation of `W_Λ`, a direct sum of the standard representations of the `Sym(C)`). For
`f ∈ Sym^k(h_Λ)`, `k < N`, every `f^v` (`v ∈ W_Λ`) lies in `𝔪^k`, and in `𝔪^k/𝔪^{k+1} = K(Λ) ⊗ Sym^k(h_Λ)` the relation
reads `Σ_v Ḡ_v·(v·f) = 0` (`W_Λ` fixes `Λ` pointwise, so it acts trivially on `K(Λ)` and by permutation of the
differences on `gr`). So `a := Σ_v Ḡ_v v ∈ K(Λ)[W_Λ]` annihilates `K(Λ) ⊗ Sym^k(h_Λ)` for all `k < N`. The coinvariant
algebra of `W_Λ` on `h_Λ` is the regular representation (Chevalley), graded in degrees `0, …, N`, with one-dimensional
top degree spanned by `Δ_Λ`, on which `W_Λ` acts by `sgn`; hence every irreducible `ρ ≠ sgn` occurs in some degree
`k < N`, and (characteristic 0) as a summand of `Sym^k(h_Λ)`. Irreducible representations of products of symmetric
groups are absolutely irreducible over `ℚ`, so `K(Λ)[W_Λ] ≅ Π_ρ End(ρ ⊗ K(Λ))` and `a` lies in the factor of `sgn`:
`Ḡ_v = λ·sgn(v)`. Dividing by `ν̄`: `F̄_v = sgn(v)F̄_e`. ∎
(Only the case "`𝒞` = disjoint pairs" is used below; then `W_Λ ≅ (ℤ/2)^k` and the lemma can also be read off from
Lemma 38.5 applied pair by pair along transversal hyperplanes; the general form is kept because it also covers the
reversal of three strands without passing to 2-cycles.)

**Hypothesis (HI) at a whole state `s`.** For every self double coset `D` of `s` with `δ(D) = 2`, the run-minimal `d` is
an **involution**.
*[after R38] Reformulation (the referee's, R38 §1 at Theorem 38.4) [proved; checked by the fixer].* For a self double
coset `D = S_s d S_s` with run-minimal `d`: **`d` is an involution iff `D = D^{−1}`.** (If `d = d^{−1}`, then
`D^{−1} = S_s d^{−1} S_s = D`. Conversely, if `D = D^{−1}`, then `d^{−1} ∈ D` and `ℓ(d^{−1}) = ℓ(d)` is the minimal length
in `D`, so `d^{−1} = d` by uniqueness of the minimal-length element, 26 Lemma 26.2.) Since `D^{−1}` is again a self double
coset with `δ(D^{−1}) = δ(D)`, **(HI) says: inversion `D ↦ D^{−1}` fixes every `δ = 2` self double coset of `s`.**
**(HI) is false in general** — it fails at whole states of `E_7 ω_7` (Theorem 38.4, "Scope after R38").
*Remark 38.3 [proved].* If `d ∈ W_s` is an involution and run-minimal, its 2-cycles `(p\,q)` (`p < q`) are same-colour
pairs inverted by `d` (`d(p) = q > p = d(q)`), with `p, q` in different runs of `s` (inverted pairs of a run-minimal
element lie in different source runs and in different target runs). — (HI) is strictly weaker than the condition (HR)
of this front's first version (about 13:05–13:15 by the clock; the CURRENT STATE block then carried a wrong time stamp
"13:40"): every component of the same-colour inversion graph is a clique; then `d` is the
product of the reversals of the components, an involution), and (HR) fails in `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (§1.4)
while (HI) does not, in every case scanned.

**Theorem 38.4 (identity components suffice) [proved under (HI)].** Let `T` be a whole type with whole state `s` and
idempotent `g_T` (32 (H1)), and assume (HI) at `s`. Then `Id: B_2(T,T) → Frac(V_s)` is injective. Consequently 32's
P32.2 holds at `T`: for a whole type with whole neighbours (and `[q¹]C′_{TU} = 1`, `Φ_{TU} ≠ 0` at its arrows),
`D(T) = {μ : Σ_U μ_Uλ_{TU}λ_{UT}Id(Φ_{TU}Φ_{UT}) = 0}`.

*[after R38] Scope after R38 — (HI) and the conclusion of Theorem 38.4 fail in `E_7 ω_7`.* The theorem is correct
**under (HI)** (R38 §0, §1), and — given the observed but unproved symmetry of point 4 — (HI) is exactly the right
hypothesis at a whole state, not an artefact of the proof. Everything in points
1–4 is the referee's work (R38 §3.10), not mine; I read the logs named and checked the numbers against them.
1. *The counterexample to (HI)* [computed by the referee; full contingency enumeration, not the search that found it;
   `R38_logs/verify_ce_E7_a.log`, "exit 0"]. `E_7 ω_7` (content of `ω + ω*`: 2, 3, 4, 6, 5, 4, 3), state (positions 0–28)

       s = 3 6 1 4 5 5 3 7 7 2 6 4 4 4 W7 5 5 2 2 6 3 7 W7 4 4 1 5 3 6

   is whole: of its 608 256 self double cosets (identity included) every non-identity one has `δ ≥ 2`. Exactly 232 have
   `δ = 2`, and exactly two of these are not self-inverse: `D` and `D^{−1}`. `D` has run-minimal representative

       d = (6, 1, 25, 23, 4, 15, 0, 7, 8, 17, 19, 3, 11, 24, 14, 5, 26, 9, 18, 10, 27, 21, 22, 12, 13, 2, 16, 20, 28)

   (colour-preserving, reds fixed, increasing on every run of `s`, `d^{−1}` increasing on every run; `deg ψ_d = 14`,
   `N_s = 8`, `N_d = 2`, `δ = 14 − 16 + 4 = 2`; 13 same-colour inversions), with cycles
   `(0 6)(2 25)(5 15)(9 17)(10 19)(13 24)(16 26)(20 27)` and the **4-cycle `3 → 23 → 12 → 11 → 3`** on the colour-4 strands
   (colour 4 sits at `3 | 11 12 13 | 23 24`: a singleton, a 3-run, a 2-run); `D^{−1}` has the same cycles with the 4-cycle
   reversed, as the reformulation of (HI) predicts. **(HCyc) fails** (Remark 38.4″): the pair `{11, 23}` lies in one
   cycle, is not inverted, lies in different source runs and lands in different target runs. **The referee's weakening
   fails too** (Remark 38.4‴): no `x = v∘d∘u ∈ D` satisfies its cycle condition — all 36 864 pairs `(v, u)` of the run group
   (`|S_s| = 192`), for `D` and for `D^{−1}` (`R38_logs/weak_E7_a.log`). Since the theorem needs (HI) at only *one* state of
   the type, the referee also scanned states of this type reached from `s` by exchanging adjacent letters with an
   invertible crossing: 2223 states visited (cap 3000; the class not exhausted), 298 of them whole, each with 232 `δ = 2`
   cosets, **none** satisfying (HI) or (HCyc) (`R38_logs/class_hi_E7_a.log`). So the argument of Theorem 38.4 does not
   reach this type.
2. *Counts* [computed by the referee; Metropolis walks on states, `R38_hi_walk.py --anneal`, every whole state met analysed;
   logs `R38_logs/walk_CASE_*.log`, "exit 0"]. **`E_7 ω_7`** (one walk of 40 000 steps): 4658 distinct whole states,
   192 096 `δ = 2` self cosets, of which **262 non-involutive** (at 15 or more distinct states; all of cycle type
   `2^8·4`). **None** at any whole class of the twelve cases of §1.4 (38's scan, confirmed by the referee's independent
   rescan — also at a second listed state of every class that has one, R38 §3.2; §6.2 below), and none in the further
   walk samples: `sl_9 ω_4` (two walks; 23 281 + 18 703 whole states; 507 445 + 500 939 `δ = 2` cosets), `sl_10 ω_5`
   (21 919 + 16 638; 1 573 657 + 833 126), `D_7 ω_7` (18 024 + 12 500; 616 966 + 334 522), `D_8 ω_8` (4853; 193 033),
   `sl_11 ω_5` (8115; 1 200 136). The walks visit states, not isomorphism classes, and are biased towards states with
   many runs (they start at the sorted state). [Fixer's note: `D_8 ω_8` (content 1, 2, 3, 4, 5, 6, 3, 4) also has a colour
   occurring six times; R38's phrase "`E_7 ω_7`, the first case scanned where a colour occurs six times" is true in the
   order of the runs only.]
3. *P32.2 fails at this state* [computed by the referee; **probabilistic**; logs `R38_logs/verify_ce_E7_a_id.log`,
   `R38_logs/kernel_E7_a.log`, "exit 0"]. *Reduction* [proved, from this theorem's own argument; checked by the fixer]: if
   `b = p·g_T + Σβ_DΨ_D` has `Id(b) = 0`, every `≼`-maximal `D` with `β_D ≠ 0` has a non-involutive `d` (otherwise the
   proof below, which uses (HI) only for that `D`, gives a contradiction); so `ker Id` lies in the span of the 20 run sums
   and the `Ψ_D` of the 72 (of 232) `δ = 2` cosets in the Bruhat down-set of `D` and `D^{−1}`. *Rank:* these 92 identity
   components at 96 random points modulo `2^61 − 1` have rank **91** (parameters 1; control: a duplicated row gives rank
   91 of 93). *Kernel:* for each of the primes `2^61 − 1` and `2^31 − 1` (98 points each), rank 91, kernel of dimension 1,
   spanned by **`Ψ_D − Ψ_{D^{−1}}`** (coefficients `±1`; support exactly the two non-involutive cosets, the `≼`-maximal
   ones the reduction allows); the combination vanishes at **40 fresh random points** for each prime, and changing one
   coefficient destroys the vanishing (control). (Identity components by a pruned recursion, validated against the full
   operator — with and without the left idempotent — at 243 + 261 + 115 = 619 `δ = 2` cosets of `sl_6 ω_3`, `D_5 ω_5`,
   `D_6 ω_6`, `R38_logs/prune_check_*.log`.) Since `Ψ_D − Ψ_{D^{−1}} ≠ 0` in `B_2(T,T)` by Theorem 38.2 (proved, no (HI)),
   **`Id` is not injective on `B_2(T,T)` at this state** — up to the probabilistic nature of the vanishing (a non-zero
   rational function vanishes at a random point of `F_p^{29}` with probability at most degree/`p`; a symbolic check of
   `Id(Ψ_D) = Id(Ψ_{D^{−1}})` would make it a proof; not done). [Fixer's precision: the rank and kernel runs are at
   parameters 1 (docstrings of `R38_verify_ce.py`, `R38_kernel.py`), which R38 §3.10 does not say; a failure at
   parameters 1 suffices to refute P32.2 as a general statement.]
4. *The observed symmetry and the equivalence* [computed by the referee, **not proved**; logs
   `R38_logs/inverse_sym_*_params*.log`, "exit 0"]. At random whole states of `sl_6 ω_3`, `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`,
   `E_6 ω_1`, for **every** self double coset `D ≠ D^{−1}` with `ℓ(d) ≤ 18`, at random parameter values:
   **`Id(Ψ_D) = Id(Ψ_{D^{−1}})` at 395 of 395 pairs** (97 + 65 + 96 + 69 + 49 in the 200-type runs, 14 + 5 in two smaller
   runs; these pairs have `δ = 4`, `6` or `> 6` — in these cases there is no `δ = 2` pair, since (HI) holds); control:
   another coset of the same `δ` gives a different value at 261 of 261. **Conjecture (computed, not proved): the identity
   component does not distinguish `D` from `D^{−1}`.** *Referee's one-line argument* [proved **given the conjecture**;
   checked by the fixer]: at a whole state `s` of `T`,
   **`Id` injective on `B_2(T,T)` (P32.2 at `s`) ⟺ (HI) at `s` ⟺ every `δ = 2` self coset of `s` is self-inverse.**
   (⇐ is Theorem 38.4. ⇒: if some `δ = 2` self coset `D` has a non-involutive `d`, then `D ≠ D^{−1}` and `D^{−1}` is
   another `δ = 2` self coset (reformulation after the definition of (HI)), so `Ψ_D − Ψ_{D^{−1}} ≠ 0` by Theorem 38.2,
   while `Id(Ψ_D − Ψ_{D^{−1}}) = 0` by the conjecture. The second ⟺ is that reformulation, proved.)
5. *Scope and practical consequence.* Theorem 38.4 applies in the twelve scanned cases (at the scanned states; with no
   scan in the colour-≤-2 cases, Cor. 38.4′) and at any whole state where (HI) — or (HCyc), Remark 38.4″ — is checked;
   it does **not** cover all minuscule pairs. For 32 (R38 §2 (v), §3.10): at a type where (HI) fails, Rule 32.8 in its
   identity-component form (`D(T) = ker(U ↦ Id(c_{TU}))`) can give a space strictly larger than `D(T)`; there the full
   operators (or another class coefficient, e.g. that of `[d]`, which separates `D` from `D^{−1}`) must be used. **No
   computed case of the project is affected** (all twelve satisfy (HI)); **beyond the scanned cases, (HI) (or 32's
   certificate) must be checked at the type, or the full components used.**

*Proof.* Let `b ∈ B_2(T,T)` with `Id(b) = 0`. By Theorem 38.2, `b = p·g_T + Σ_Dβ_DΨ_D`. Suppose some `β_D ≠ 0`; choose
`D` maximal for `≼` among them, `d` its run-minimal representative, an involution by (HI): `d = τ_1⋯τ_k`, `τ_i = (p_i\,q_i)`
disjoint same-colour transpositions, `k ≥ 1` (`D ≠ S_s`), with `p_i, q_i` in different runs (Remark 38.3).
*Operators.* Let `O = Σ_{π∈W_s} c′_π f^π` be the operator of `b` on all of `V_s`, and `Σ_{[π]} c_{[π]} f^π` its
operator on `M_s`. Since `b = g_Tb`, `f·b = (f·g_T)·b` with `f·g_T ∈ M_s`, and `f·g_T = Σ_{u∈S_s}γ_u f^u`
(the operator of `g_T`, substitutions in `S_s`), so `O(f) = Σ_{[σ]}c_{[σ]}(Σ_uγ_uf^u)^σ = Σ_σΣ_u c_{[σ]}γ_u^σ f^{σ∘u}`
(`σ` running over fixed representatives of the classes); by uniqueness, **`c′_{σ∘u} = c_{[σ]}·γ_u^σ`**. In particular
`c′_e = Id(b)·γ_e = 0` and `c′_d = c_{[d]}·γ_e^d`, where `γ_e = Π_{runs}y^{a_R}/Δ_R` is the identity coefficient of the
operator of `g_T` (`Δ_R = Π_{x<z∈R}(y_x − y_z)`; the run factor acts by `F ↦ ∂_{w_0}(y^aF) = Σ_{u∈S_R}u(y^aF/Δ_R)`,
the classical identity of 32 Lemma 32.C's proof, whose `u = e` term is `y^aF/Δ_R`). [computed, check (L2′) of
`38_test_a.py`: `c′_d = c_{[d]}γ_e^d` and `c′_e = c_{[e]}γ_e` at every `δ = 2` coset tested, §1.4.] By maximality of `D`, `c_{[d]} = β_D·r^f top(d)/e_K` (as in the proof of
Theorem 38.2: only `Ψ_D` contributes to the class `[d]`).
*The diagonal.* Take `𝒞 = {{p_1,q_1}, …, {p_k,q_k}}` in Lemma 38.6 (`O` satisfies its hypothesis by Lemma 38.5), so
`Λ = ∩_i{y_{p_i} = y_{q_i}}`, `W_Λ = ⟨τ_1, …, τ_k⟩ ∋ d`, `Δ_Λ = Π_i(y_{p_i} − y_{q_i})`. Lemma 38.6:
`ρ_Λ(c′_d) = sgn(d)ρ_Λ(c′_e) = 0`. On the other hand `Δ_Λc′_d = β_D r^f Δ_Λ top(d) γ_e^d/e_K`, and we count the linear
forms vanishing on `Λ` (the forms `±(y_{p_i} − y_{q_i})`; `Λ` identifies only the pairs `{p_i,q_i}`): in `top(d)` the pair
`(p_i,q_i)` contributes `r/(y_{d(p_i)} − y_{d(q_i)}) = r/(y_{q_i} − y_{p_i})` — exactly once, since another inverted pair
`(x,z)` gives `y_{d(x)} − y_{d(z)}`, which vanishes on `Λ` only if `{d(x),d(z)} = {p_i,q_i}`, i.e. `{x,z} = {p_i,q_i}`
(`d` an involution); the bigon factors of `top(d)` involve variables of two different colours, which `Λ` never
identifies, so they do not vanish on `Λ`; `e_K` and `Δ_R^d` (in `γ_e^d`) are products of `y_x − y_z` with `x, z`, resp.
`d^{−1}(x), d^{−1}(z)`, in one run — never a pair `{p_i,q_i}` (different runs); the monomial `(y^{a})^d` and the
parameters do not vanish. Hence ~~`Δ_Λc′_d` is regular on `Λ` with restriction
`±β_D·(a monomial in the r_c)·(bigons·(y^a)^d/(e_K·Δ_s^d))|_Λ`~~, non-zero since `β_D ≠ 0`.
[after R38, R5 — presentation slip corrected (R38 §1): the struck display omitted the factors of the *other* same-colour
pairs inverted by `d`, and "regular on `Λ`" is inaccurate (other poles of `c′_d` meet `Λ`). Correctly:
**`Δ_Λc′_d ∈ 𝒪_Λ` (the local ring at the prime of `Λ`) with non-zero residue in `K(Λ)`**,
    `ρ_Λ(c′_d) = (−1)^k β_D r^f Π_i r_{c_i} · ( Π′_{(x,z)} r_{c(x)}/(y_{d(x)} − y_{d(z)}) · bigons · (y^a)^d / (e_K·Π_RΔ_R^d) )|_Λ`,
where `c_i` is the colour of the pair `{p_i, q_i}`, `Δ_Λ·Π_i r_{c_i}/(y_{q_i} − y_{p_i}) = (−1)^kΠ_i r_{c_i}`, and `Π′` runs over
the same-colour pairs `(x, z)` inverted by `d` other than the 2-cycles `{p_i, q_i}` (e.g. for `s = c x c y c z c`,
`d = (0 6)` also inverts `(0, 2)`, R38's example). By the count above none of these forms vanishes on `Λ`, so the
conclusion is unchanged.] This contradicts `ρ_Λ(c′_d) = 0`. So all `β_D = 0`, and then `0 = Id(b) = p`, `b = 0`. ∎
*What the proof uses, with status:* 01 Def. A.2 and faithfulness (01 Thm A.5, refereed); 32 Lemmas 32.0 (proved,
refereed), 32.A, 32.C (proved, refereed; 32.C's orientation closed after R32); 26 Lemma 26.2 (proved, refereed); (B1),
(B2) [lit, standard]; Chevalley's theorem on coinvariants and the absolute irreducibility of the representations of
symmetric groups [lit, standard] [after R38: precise references and what was read — §0 and §6.4]. **No positivity, no
(F5), no KLRW product.** [after R38, R6: for states with `[q⁰]G_ss = 1` (the combinatorial wholeness criterion;
otherwise 26 Prop. 26.2's "only if", which uses positivity) — wholeness enters through 32 Lemma 32.0, the dimension count
of Theorem 38.2.] (The consequence for `D(T)` uses in
addition what 32's Rule 32.8 uses: `[q¹]C′_{TU} = 1` and `Φ_{TU} ≠ 0`; the latter is now proved for every move, §2.)
*Remark 38.4″ (a weaker hypothesis) [proved].* The proof works verbatim with `𝒞` := the set of **cycles** of `d` (as a
permutation of positions; each cycle lies in one colour, and `d ∈ W_Λ` always): the denominator forms of `c′_d` that
vanish on `Λ` are those of the strand pairs `{x, z}` inside one cycle that are inverted by `d` (from `top(d)`), lie in one
target run (from `e_K`) or lie in one source run (from `Δ_s^d`) — each pair in at most one of these classes — so
`ρ_Λ(c′_d) ≠ 0` iff **(HCyc)** every pair of strands in one cycle of `d` is inverted by `d`, or lies in one source run,
or lies in one target run. Theorem 38.4 holds under (HCyc) for all `δ = 2` cosets. For an involution every cycle is a
single inverted pair, so (HI) ⇒ (HCyc). (A cycle of length `≥ 3` always has a non-inverted pair, since a permutation of
a cycle's strands with all pairs inverted is a reversal, an involution; so (HCyc) allows longer cycles only through
run-sharing pairs.) Since (HI) holds in every case scanned, (HCyc) was not scanned separately. [after R38: the referee
checked this remark (correct; the three classes of vanishing forms are pairwise disjoint, R38 §1) and scanned (HCyc)
with independent code: it holds at every `δ = 2` coset of every whole class of the twelve cases (R38 §3.2), and it
**fails** at the `E_7 ω_7` state of "Scope after R38" (pair `{11, 23}`), and at all 298 whole states of that type the
referee reached (`R38_logs/class_hi_E7_a.log`). So (HCyc) does not extend the scope of Theorem 38.4 to that type.]

*[after R38] Remark 38.4‴ (a further weakening; the referee's, R38 §1 and §8 item 10) [proved — argument of R38,
checked line by line by the fixer; not checked by computation in any case where (HI) fails, and it fails in `E_7 ω_7`].*
By maximality of `D`, **every** class of `D` receives its coefficient from `Ψ_D` alone: `c_{[v∘d]}(b) =
β_D r^f (top(d)/e_K)^v` for `v ∈ S_s/S_K` (Lemma 38.1(a)). With `c′_{σ∘u} = c_{[σ]}γ_u^σ` (proof of Theorem 38.4) and
`γ_u = γ_e^u` (the run factor acts by `F ↦ Σ_{u∈S_R}u(y^aF/Δ_R)`)
one gets `c′_x = β_D r^f (top(d)/e_K)^v γ_e^x` for every `x = v∘d∘u ∈ D` (`v, u ∈ S_s`). So the argument of Theorem 38.4
runs with any `x ∈ D` in place of `d` and `Λ` = the diagonal of the cycles of `x` (`x ∈ W_Λ`, Lemma 38.6 applies). Let
`Cov(d)` be the set of pairs of target positions `{d(a), d(b)}` with `(a, b)` a same-colour pair inverted by `d` or lying
in one source run, together with the pairs in one target run from different blocks (three pairwise disjoint classes:
the same-colour forms of `top(d)`, the factors of `Δ_R^x` — which are `v`-images of pairs `{d(a), d(b)}`, `a, b` in one
source run, since `u` preserves the runs — and those of `e_K`). The denominator forms of `c′_x` are the `v`-images of
`Cov(d)`, each once; the forms vanishing on `Λ` are the same-colour pairs inside one cycle of `x`. Hence
`ρ_Λ(c′_x) ≠ 0` if **for some `x = v∘d∘u ∈ D`, every same-colour pair inside a cycle of `x` lies in `v(Cov(d))`**; for
`x = d` this is (HCyc). (With a single `Λ`, the cycles of the chosen element are the optimal blocks: coarser blocks only add
factors to `Δ_Λ`.) [computed by the referee: at the `E_7 ω_7` state of "Scope after R38" this condition fails for every
one of the 36 864 elements `x` of `D` and of `D^{−1}`, `R38_logs/weak_E7_a.log` — consistent with point 4 there, which
says that no argument of this kind can reach that state.]

**Corollary 38.4′ (unconditional cases) [proved].** If every colour occurs at most twice among the black strands, then
every colour-preserving self-bijection induces on each colour a permutation of at most two strands, hence is an
involution; so (HI) holds at every whole state, and **P32.2 (identity components suffice) holds at every whole type** —
in particular for `sl_n ω_1`, `sl_n ω_2`, `D_n ω_1` and all of `D_4` (README_FOR_PROVERS, "New facts"), and so in five of the seven computed
cases (`sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`, `sl_6 ω_2`, `D_5 ω_1`) and in `D_6 ω_1`, with no computation. In the cases
with a colour three or more times (`sl_6 ω_3`, `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`) (HI) is a finite
combinatorial check, done in §1.4. [after R38: and confirmed by the referee with independent code, R38 §3.2. Beyond these
cases (HI) is a check, not a theorem: it fails in `E_7 ω_7` ("Scope after R38" at Theorem 38.4).]
*Without (HI)* the argument breaks at the last step only: Lemma 38.6 always relates `c′_d` to `c′_e` when `d ∈ W_Λ`, but
for `Λ` = the diagonal of the components of the inversion graph `ρ_Λ(c′_d)` can vanish (a pair of strands in one
component that is neither inverted nor in one run leaves an uncancelled factor of `Δ_Λ`). ~~No `δ = 2` coset without (HI)
has been found (§1.4), so there is no candidate counterexample to test.~~ [after R38: **superseded** (R38 §7 item 0, §8
item 12). The referee found `δ = 2` cosets without (HI) at whole states of `E_7 ω_7` (262 in a walk of 40 000 steps;
none in the twelve cases nor in the samples of `sl_9 ω_4`, `sl_10 ω_5`, `sl_11 ω_5`, `D_7 ω_7`, `D_8 ω_8`), and there the
conclusion of Theorem 38.4 fails as well: `Id(Ψ_D − Ψ_{D^{−1}}) = 0` with `Ψ_D − Ψ_{D^{−1}} ≠ 0` (computed,
probabilistic). Details, the reformulation "(HI) ⟺ every `δ = 2` self coset is self-inverse" and the conjectural
equivalence "P32.2 at `s` ⟺ (HI) at `s`": "Scope after R38" at Theorem 38.4.]
*A route to (HI), not completed.* For a run-free whole state (`N_s = 0`, `S_s = 1`) one has `δ(D) = deg ψ_d`, and `deg ψ`
is additive on length-additive products (`Inv(w_1w_2) = Inv(w_2) ⊔ w_2^{−1}Inv(w_1)` with colours transported). If
`d = w_1w_2` with `w_1, w_2 ∈ W_s ∖ {e}` and `ℓ(d) = ℓ(w_1) + ℓ(w_2)`, wholeness gives `deg ψ_{w_i} ≥ 2` (positive and
even, 26 Lemma 26.4), so `δ(D) ≥ 4`. Hence (HI) for run-free states would follow from the purely Coxeter-theoretic claim
"every non-involution of `W_s` has a length-additive factorisation into two non-trivial colour-preserving factors"
(equivalently: some `w_2 ∈ W_s ∖ {e, d}` has `Inv(w_2) ⊆ Inv(d)`). It holds for the two 3-cycles of the colour-`c`
strands of `c x c y c` (factor `(2\,4)` resp. `(0\,2)`), but **it is false in general**: among 41 410 non-involutions of
`W_s` for 300 random words of length 4–9 in three colours, 26 have no such factorisation, e.g. `s = 1 3 2 3 1 3 2 1`,
`d = (0,3,6,5,7,1,2,4)` (a 3-cycle on the colour-3 strands interleaved with a swap in each of the colours 1, 2)
[computed, `checks/38_factor_check.py`, log `checks/38_logs/factor_check_300_9.log` [after R38, R11: produced outside
the watchdog; §6.5]]. So the route would also have to use
the weights (which letters are adjacent, the minuscule content), and with runs the terms `−2(N_s − N_d)` are not
additive either. Not pursued further.

### 1.4 Computations for (a) (filled in as the runs finish)

* **(HI), (HC), (HR) at all `δ = 2` self-cosets** [computed, pure combinatorics, `checks/38_hm_scan.py`; one state per
  whole isomorphism class from `26_data/iso_CASE.json.gz` (logs `checks/38_logs/hm_scan_CASE.log` for the eight smaller
  cases, `…_all.log` for the four larger ones, each ending "watchdog: exit 0" where run under the watchdog), and, for
  the seven cases, also at the **stored** whole states of the part files that 32/R32/35 use (`--stored`, logs
  `hm_scan_CASE_stored.log`; same counts, (HI) everywhere)]:

| case | whole classes | `δ = 2` cosets | (HI) involution | (HC) | (HR) clique components | (HM) matching |
|---|---|---|---|---|---|---|
| `sl_4 ω_2` | 34 | 15 | all | all | all | all |
| `D_4 ω_1` | 124 | 112 | all | all | all | all |
| `sl_5 ω_2` | 143 | 134 | all | all | all | all |
| `sl_6 ω_2` | 561 | 788 | all | all | all | all |
| `D_5 ω_1` | 449 | 601 | all | all | all | all |
| `sl_6 ω_3` | 1003 | 2317 | all | all | all | 1964 |
| `D_5 ω_5` | 1554 | 4065 | all | all | all | 3596 |
| `D_6 ω_1` | 1624 | 2845 | all | all | all | all |
| `sl_7 ω_3` | 6636 | 24 241 | all | all | all | 19 607 |
| `D_6 ω_6` | 22 764 | 117 218 | **all** | 116 573 | 112 122 | 92 215 |
| `E_6 ω_1` | 40 051 | 202 884 | **all** | 202 059 | 194 666 | 164 062 |
| `sl_8 ω_4` | 64 598 | 410 419 | **all** | 399 183 | 388 527 | 285 375 |

  The `δ = 2` counts of the seven cases equal R32's (`R32_logs/cosets*.log`: 15, 112, 134, 601, 788, 2317, 4065) — a
  check of the enumeration. So **(HI) holds at every whole class of all twelve cases**, and Theorem 38.4 proves P32.2 at
  every whole type of them (at the scanned state; for the seven cases at the stored states). [after R38: **confirmed
  independently** by the referee's own code (`R38_hi_scan.py`, logs `R38_logs/hi_scan_CASE_{first,last}.log`, all "exit
  0"): the same counts of whole classes and `δ = 2` cosets in all twelve cases, (HI) and (HCyc) at every coset, also at
  a second listed state of every class that has one (200 / 413 / 2078 / 10 478 / 20 401 / 29 166 classes of `sl_6 ω_3`,
  `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`). This is **not evidence for (HI) in general**: (HI) fails in
  `E_7 ω_7` ("Scope after R38" at Theorem 38.4). Log status: the `hm_scan` logs of the eight smaller cases and the seven
  `_stored` logs were produced outside the watchdog and have no "exit 0" line (§6.5); they end with complete RESULT
  blocks, and their counts are reproduced by the referee's scan.] (HR) and (HC), the
  hypotheses of my first two versions, fail in the three threshold cases (examples in the logs: in `D_6 ω_6`, the
  colour-4 strands at positions 3, 6, 11, 14 of `1 2 2 4 3 5 4 6 6 W6 W6 4 5 6 4 3 3` form one component with five of six
  pairs inverted: `d` is the transposition of the outer two, `4231` on these strands — an involution, not a reversal).
  Superseded scan logs (before (HC), (HI) were added; runs killed by the session restart) are kept with suffixes
  `_v1_without_HC`, `_v2_without_HI`, `_v1_killed_by_session_restart`.
* **Lemma tests** (`checks/38_test_a.py`, logs `checks/38_logs/test_a_*.log`): (L1) support of `Ψ_D` in double cosets
  `≼ D`; (L2) coefficient of `[d]`; (L2′) `c′_d = c_{[d]}γ_e^d`, `c′_e = c_{[e]}γ_e`; (L3) denominators on `V_s` divide
  `Δ_c`; (L4) `ρ_Λ(c′_v) = sgn(v)ρ_Λ(c′_e)` on `W_Λ` (2-cycles of `d`) and `ρ_Λ(c′_d) ≠ 0`; controls (n1) the `D`-part
  alone violates (L4), (n2) the trivial character instead of `sgn` violates (L4). **All checks pass and both controls
  are detected at every coset tested:** `sl_4 ω_2` (all, parameters kept) 15; `D_4 ω_1` (all, parameters kept) 112;
  `sl_5 ω_2` (all) 134; `D_5 ω_1` (120 random whole types) 157; `sl_6 ω_2` (120) 159; `sl_6 ω_3` (150) 392; `D_5 ω_5`
  (150) 416 `δ = 2` cosets (parameters 1 except where said; seeds 38; all under the watchdog, "exit 0", except the
  `D_4 ω_1` run, 22 s, run directly). In the triple-colour samples the cosets include runs of length 2 and 3 and
  2-cycles between a run and a singleton.
* **Direct certificate in a threshold case** (`checks/38_cert_a.py`, log `checks/38_logs/cert_a_D6_w6.log`, 1473 s,
  exit 0; parameters 1; R32's certificate: rank of the identity components of the basis of Theorem 38.2 at random
  integer points `= #runs + #{δ = 2}`): at the three `D_6 ω_6` whole states `1 2 2 4 3 5 4 6 6 W6 W6 4 5 6 4 3 3`,
  `1 2 2 3 3 4 5 5 4 6 6 W6 W6 4 3 6 4`, `1 2 2 3 3 4 5 6 W6 W6 4 6 6 4 3 5 4` — chosen because (HC) and (HR) fail there —
  `dim B_2 = 41, 26, 41` (12 / 11 / 12 runs, 29 / 15 / 29 cosets of `δ = 2`, all involutions) and `rank(Id) = 41, 26, 41`:
  the identity component is injective on `B_2(T,T)`, as Theorem 38.4 predicts. Likewise at the `sl_8 ω_4` whole state
  `1 2 2 3 3 4 5 5 4 W4 6 6 5 4 W4 3 4 7` ((HC) fails there): `dim B_2 = 27`, `rank(Id) = 27` (log
  `checks/38_logs/cert_a_A7_w4.log`, 1481 s, exit 0).

## 2. Statement (b): the push–pull arrow

### 2.1 Non-vanishing for every move, independence of the reduced word

**Proposition 38.7 (`Φ ≠ 0`) [proved].** For all states `s, t` (whole or not) and every double coset `D: s → t`, the
push–pull element `Φ_D = g_sψ_dψ_{w^t}g_t` is non-zero, **with or without same-colour inversions**; its operator on
`M_s` has the coefficient `r^{f_t}top(d)/e_K` at the class `[d]`. In particular, for whole `T, U` joined by an arrow,
`Φ_{TU} ≠ 0`, and if `[q¹]C′_{TU} = 1` then `α_{TU} = λ_{TU}Φ_{TU}` with `λ_{TU} ≠ 0`.
*Proof.* Lemma 38.1(a); the last sentence as in 32 Prop. 32.4(b) (`Φ_{TU}` has the arrow degree by 32 Lemma 32.2 and
`dim Hom¹(P′_T, P′_U) = [q¹]C′_{TU}`). ∎
This removes the computed hypothesis "`Φ_{TU} ≠ 0` at inversion arrows" from 32 Rule 32.8 and from the certificate of
32 §4 (R32 §1, §4), ~~and the hypothesis (H3) from 35 Theorem 35.2 (there used "only to know `Φ ≠ 0` without computing
it", 35 Remark (3))~~. [after R38, R1 — **overstated; corrected**: Prop. 38.7 removes (H3) from 35 Thm 35.2 **except for
the closed formula of `λ_V` in (a)**, `λ_V = r^{f_x+f_t}π^t_*(E_{tx}/e^x_K)` (35 Lemma 35.1(c) = 32 Prop. 32.4(c)), **which
still needs `ncc(d_V) = 0`**; without (H3), `b_Va_V = λ_Vg_{t_V}` with `λ_V ≠ 0` still holds, and `λ_V` is the identity
component of the operator of `b_Va_V` on `M_{t_V}`, computed in the representation (as 35 §7 did for the `D_6 ω_6` cover
with `ncc = 1`) — but not given by the Gysin formula. (H3) is used in 35 for three things, not only for `Φ ≠ 0` as 35's
Remark (3) says (R38 §2 (iii)): `a_V, b_V ≠ 0` in (a) — now Prop. 38.7; the basis of `Hom(P′_x, P′_{s_V})_0` in (b) — now
Cor. 38.7′ with `k = 0`; the closed formula for `λ_V` — still needs `ncc = 0`. 35.2(c) (the idempotent formula) does not
use the closed formula and holds without (H3). The same proposition also removes `Φ ≠ 0` from 37's hypothesis (H-c)
(R38 §2 (iii)). §6.1.] [Checked: (B1) of `checks/38_test_b.py` — the coefficient of `[d]` equals `r^{f_U}top(d)/e_K` at all
180 arrows of `sl_4 ω_2` with parameters kept and at all 948 arrows of `D_4 ω_1` (924 inversion-free, 24 with
inversions), logs `checks/38_logs/test_b_A3_w2_params_lower.log`, `test_b_D4_w1_lower.log` [after R38, R11: both
produced outside the watchdog, no "exit 0" line; complete RESULT blocks; §6.5].]

**Corollary 38.7′ (push–pull bases in the lowest degree) [proved].** Let `x, y` be states and `k` an integer such that no
double coset `x → y` has `δ < k`. Then `{Φ_D : δ(D) = k}` is a basis of `Hom(P′_x, P′_y)_k`.
*Proof.* Independence: the triangularity argument of Theorem 38.2 (a `≼`-maximal `D` with non-zero coefficient is
detected at the class `[d]`, Lemma 38.1(a), (b)). Dimension: `dim Hom(P′_x,P′_y)_k = Σ_D [q^{k−δ(D)}]H_D = #{δ(D) = k}`
(26 Lemma 26.2, `H_D ∈ 1 + q²ℕ[[q²]]`, all `δ ≥ k`). ∎
So 35 Theorem 35.2(b) (`k = 0`) and 35 Prop. 35.4(b) (`k = 1`) hold **without** their hypothesis `ncc = 0`, and the
basis there may be used with inversion cosets. (Their remaining hypotheses — the decomposition (H1) and positivity for
"no `δ < k`" — are unchanged.) [after R38: **confirmed** (R38 §2 (iv)); the "no `δ < k`" inputs are 35's own (Thm 35.2's
proof of (b); Prop. 35.4(a)). Note (R37 §1.2, quoted by R38): by 37 Lemma 37.6 at most one coset between two states is
inversion-free, so the old `ncc = 0` hypotheses made these basis statements nearly vacuous when there are several
cosets; Cor. 38.7′ makes them real statements. Cor. 38.7′ holds for arbitrary states `x, y`.]

**Proposition 38.8 (independence of the reduced word) [proved, given `[q¹]C′_{TU} = 1`].** Let `T ≠ U` be whole types
with `[q¹]C′_{TU} = 1`, `D` the `δ = 1` coset, `d` its run-minimal representative. For any two reduced words of `d` (and
of `w^U`), the two elements `Φ_{TU}` coincide.
*Proof.* Both lie in `Hom¹(P′_T, P′_U)`, which is one-dimensional, so `Φ′ = μΦ`; both are non-zero with the same
coefficient `r^{f_U}top(d)/e_K` at `[d]` (Lemma 38.1(a) holds for every reduced word, and `top(d)` does not depend on the
word, Lemma 38.0(b)); so `μ = 1`. For `w^U` the operator is `r^{ℓ}∂_{w^U}` (32, after R32). ∎
*Without* `[q¹]C′_{TU} = 1`: the difference `Φ′ − Φ` lies in `Hom¹`, has zero `D`-part and is supported in double cosets
`≺ D`; when another `δ = 1` coset lies below `D` it could be a non-zero multiple of that coset's push–pull element. No
such example is known; in the seven cases `[q¹]C′ ≤ 1` (computed), so the proposition covers them. [after R38: the
referee observed word independence also where this argument does not apply — at about 85 000 `δ = 1` cosets with a
same-colour inversion and `t` not whole, in four cases, no counterexample (computed by the referee, not by me; an
observation, not a claim of 38; §6.3). The proposition itself is confirmed as stated (R38 §1).]
[Checked: (B2) of `38_test_b.py` — a second reduced word (strands inserted from the right, `R32_lib.other_reduced_word`)
gives the same `Φ` at 48 + 333 inversion-free and 16 inversion arrows of `sl_4 ω_2`, `D_4 ω_1` where the two words
differ; R32 §2.1 had 192 inversion arrows.]

### 2.2 What "the canonical arrow" is, and what "`λ = 1`" means

*Definition in the code* (`checks/26_koszul.py`, `lazy_basis` and the fast mode; `26_koszul4.py` identical): for an arrow
pair `(T, U)` (`[q¹]C′_{TU} = 1`) and `m = 1 + o_T − o_U`, the klrw basis elements `x^β ψ_b` of `e_{s_T}Ae_{s_U}` of
degree `m` (dots on the left state, `ψ_b` klrw's canonical reduced word of a colour-preserving bijection `b`,
`26_koszul.canon_word`) are ordered by (number of crossings `ℓ(b)`, number of dots `|β|`, the string of the word, the dot
tuple); the canonical arrow is `α_{TU} := g_T x^βψ_b g_U` for the **first** of them whose sandwich is non-zero at
parameters 1. (R31 and 31 use exactly these arrows; 31 §0 "canonical arrows".) It is **not** normalised by a leading
coefficient: it is a sandwich of a basis element with coefficient 1.
[after R38, R8 — a detail not in the first version (R38 §1, §5; checked by the fixer in the code): the **dot-tuple
tie-break differs between the modes**. The full mode (`basis`, `26_koszul.py` lines 112–128) sorts by the key above with
the dot tuple ascending; the fast mode (`lazy_basis`, lines 132–146) and `26_koszul4.py` (`lazy_basis`, lines 145–158)
sort the braids by (crossings, dots, string of the word) and then emit the dot tuples in `combinations_with_replacement`
order, i.e. descending — the reverse. So "`26_koszul4.py` identical" holds for the fast mode only. The difference is
irrelevant whenever (P2) below holds: the elements before a dot-free `ψ_{canon(x_0)}` are the same set in both orders
(fewer crossings, or the same length, no dots and a smaller word string); the tie-break only reorders elements with the
same braid and at least one dot.]

*What is invariant.* `Hom¹(P′_T, P′_U)` is a line; `α_{TU}` and `Φ_{TU}` are two non-zero vectors in it
(Prop. 38.7), `α = λΦ`. The number `λ` depends on klrw's canonical words, on the order above and on the stored `g_T, g_U`;
it has no meaning independent of these conventions (as R32 §3 and 35 §5.1 say). Once the conventions are fixed it is a
definite number for each arrow — so "`λ = 1`" is **a real statement about the code's normal forms**, neither a
convention nor (as far as I can see) a consequence of leading terms alone. What *is* proved: `λ ≠ 0` for every arrow
(Prop. 38.7), and the formula
    **`λ_{TU} = c_{[d]}(α_{TU}) · e_K / (r^{f_U}·top(d))`**
(the class-`[d]` coefficient of the canonical arrow's operator on `M_{s_T}`, Lemma 38.1(a)), which reduces `λ` to one
coefficient.

*A reduction of `λ = 1` to three statements about the first basis element, all observed.* Let `x_0 := w^U∘d`, so
`ψ_dψ_{w^U}` is a reduced word of `x_0` (32 Lemma 32.2, after R32) and `ℓ(x_0) = ℓ(d) + f_U`. Then `λ = 1` follows from
 (P1) no basis element `x^βψ_b` of degree `m` with `ℓ(b) < ℓ(x_0)` has a non-zero sandwich;
 (P2) the first element of length `ℓ(x_0)` with a non-zero sandwich is `ψ_{canon(x_0)}` (no dots);
 (P3) `g_Tψ_{canon(x_0)}g_U = Φ_{TU}`, i.e. independence of the reduced word of `x_0` (Prop. 38.8 covers only the
      words of the form (word of `d`)(word of `w^U`)).
[computed, `38_test_b.py`: (P1) — check (B5), exhaustive over all bijections `b` with `ℓ(b) < ℓ(x_0)`, `deg ψ_b ≤ m`, and
all dot monomials of the right degree: no non-zero sandwich at all 180 arrows of `sl_4 ω_2` (parameters kept), all
948 of `D_4 ω_1` and all 1126 of `sl_5 ω_2` (16 with inversions; log `test_b_A4_w2_lower.log`, 105 s); (P3) — check
(B4): equality at all of them and at all 138 inversion arrows of `D_5 ω_1` (`test_b_D5_w1_inv.log`); `λ = 1` — check
(B3): at all of them (as R32); (B1), (B2) likewise at all of them (second reduced word different at 10 + 92 inversion
arrows of `sl_5 ω_2`, `D_5 ω_1`). Triple-colour samples, 150 random inversion arrows each (seed 38; logs
`test_b_A5_w3_inv150.log`, `test_b_D5_w5_inv150.log`): (B1), (B3) `λ = 1`, (B4) at 150 / 150 in `sl_6 ω_3` and in
`D_5 ω_5`; (B2) at the 131 resp. 125 arrows where the second reduced word differs. (B5) was not run there (exhaustive
search too large).] (P2) was
not checked separately (it follows from (P1) and (B3), (B4) where those hold, since `λ = 1` and (B4) give
`α = g_Tψ_{canon(x_0)}g_U`). I did not find proofs of (P1)–(P3). The obstacle in each: (P1) a basis braid `b` outside
`D` with fewer crossings can still have subwords in `D` (the sandwich is non-zero iff its `D`-part is, and the
`D`-part of `ψ_b` is a sum over subwords, which can cancel or not); (P3) different reduced words of `x_0` differ by braid
moves on triples `(c, c′, c)`, whose correction terms have permutations `x_0∘(p\,q)` that can lie above `d` in Bruhat
order, so their `D`-parts are not excluded by Lemma 38.0(c).

**Consequence for the resolution.** Only `λ ≠ 0` matters there (any non-zero vector of the line is an arrow); that is now
a theorem for every arrow between whole types, given `[q¹]C′_{TU} = 1`. `λ = 1` matters only for comparing Rule 32.8's
`D(T)` (in `Φ`-normalisation) with stored data and with Rule G (canonical normalisation): with `λ` unknown, `D(T)` is
determined up to `μ_U ↦ μ_U/(λ_{TU}λ_{UT})`, the freedom of rescaling the arrows (32 Rule 32.8).

## 3. Statement (c): `[q¹]C′_{TU} ≤ 1` ("at most one arrow", (F5) of 26 §7.1)

**Outcome: not proved; no counterexample found.** What is proved is the reformulation; the obvious combinatorial route
fails (below), and I know no source for the statement.

*Reformulation [proved].* For whole `T ≠ U` with states `s, t`: `[q¹]C′_{TU} = #{D: s → t : δ(D) = 1}` and no `D` has
`δ ≤ 0` (32 Lemma 32.1 after R32, using positivity, 30 Thm 30.1(d′)); by Cor. 38.7′ the push–pulls `Φ_D` of these
cosets are a **basis** of `Hom¹(P′_T, P′_U)` (no `ncc` hypothesis). For a complement end (35 Prop. 35.4(a)) the number of
`δ = 1` cosets between the states is `Σ_{V′,W′}[q¹]C′_{V′W′}` over the summands, so (F5) is a statement about the types,
not the states: e.g. in `D_5 ω_5`, 2177 of the 10 361 pairs `(s, t)` with `s` whole and `t` obtained by moving one
strand have two or more `δ = 1` cosets — and at every one of them `t` is not whole (`checks/38_f5_search.py`, log
`checks/38_logs/f5_search_D5_w5_s150.log`, 150 sampled whole classes [after R38, R11: produced outside the watchdog,
like `f5_search_D4_w1_all.log` and `triangle_D5_w5_60.log` below; §6.5]). So "at most one arrow" depends on the wholeness of
**both** ends; any proof has to use it.

*Where it is known.* Computed: the seven cases (26 §7.1 (F5); R32 `scope.log` for whole types) and **`sl_7 ω_3`, all 7914
types including the 1278 complements** (`checks/26_logs/f4_A6_w3.log`, read-only: "max `[q^1]C′` 1", run of
2026-11-30, by 26's `26_f4.py`; not mentioned in 26 §7.1 or STATUS as far as I read). Not computed: `D_6 ω_6` (the
`26_f4.py` run was killed at 8 GB, `26_logs/f4_D6_w6.log`), `E_6 ω_1`, `sl_8 ω_4`.

*A failed mechanism (the smallest example of why the obvious argument fails).* The natural idea: two different cosets
`D_1 ≠ D_2: s → t` of `δ = 1` should produce a non-trivial self-coset of `t` (or `s`) among the products `d_2uD_1^{−1}`
(`u ∈ S_s`) with `δ ≤ δ(D_1) + δ(D_2) − 2 = 0`, contradicting wholeness ("triangle inequality for `δ`"). This is false:
in `D_5 ω_5`, among the 1154 single-strand pairs with two `δ = 1` cosets and `min δ ≥ 1` met from 60 sampled whole
states, the composites `d_2uD_1^{−1}` reach only `δ ≥ 2` at 465 pairs (`δ = 2`: 429, `δ = 4`: 36), although `t` is
non-whole at all of them — its non-wholeness comes from a self-coset unrelated to the two moves
(`checks/38_triangle.py`, log `checks/38_logs/triangle_D5_w5_60.log`). `δ` behaves like a codimension of orbits in
`F_s ×_E F_t`, and codimensions are not subadditive under composition of correspondences in the needed direction (the
fibre dimension enters with the wrong sign), which is consistent with this failure.
*Geometric reading, not used.* By Theorem 30.1 `C′_{TU} = (b_T, b_U)` for canonical basis elements, and `[q¹]` is the
dimension of `Ext¹` between the corresponding simple modules of the basic algebra when `B` is generated in degree 1 —
I know of no theorem bounding it by 1 (literature not searched beyond memory).
*Counterexample search* (single-strand moves from sampled whole classes of the threshold cases, where (F5) is not
known): see §3.1 when the runs have finished.

### 3.1 Counterexample search (filled in when the runs finish)

[computed, `checks/38_f5_search.py`: whole states `s` sampled from the whole classes (seed 38), every `t` obtained by
moving one black strand; a counterexample would be `t` whole, `min δ(s→t) ≥ 1`, two or more `δ = 1` cosets. The
control line counts the arrows found (`t` whole, exactly one `δ = 1` coset). Limitation: single-strand moves only.]

| case (log) | sampled whole classes | pairs `(s,t)` | `≥ 1` coset of `δ = 1` | `≥ 2` cosets (all with `t` non-whole or `min δ ≤ 0`) | arrows found (control) | counterexamples |
|---|---|---|---|---|---|---|
| `D_5 ω_5` (`f5_search_D5_w5_s150.log`, F5 known) | 150 | 10 361 | 4440 | 2177 | 1413 | 0 |
| `D_6 ω_6` (`f5_search_D6_w6_s900.log`, 818 s, exit 0) | 900 | 122 504 | 51 974 | 30 178 | 10 796 | **0** |
| `E_6 ω_1` (`f5_search_E6_w1_s600.log`, 443 s, exit 0) | 600 | 88 768 | 37 762 | 22 023 | 7098 | **0** |
| `sl_8 ω_4` (`f5_search_A7_w4_s600.log`, 623 s, exit 0) | 600 | 99 373 | 42 414 | 24 070 | 9479 | **0** |
| `sl_7 ω_3` (`f5_search_A6_w3_s400.log`, 29 s, exit 0; F5 known from 26_f4) | 400 | 40 015 | 17 136 | 8116 | 4988 | 0 |

So in the three threshold cases, where (F5) had not been computed, no counterexample among 2100 sampled whole classes
and their single-strand moves (27 373 arrows met); pairs with two or more `δ = 1` cosets are frequent (about one pair in
four) but always end at a non-whole state. This is evidence, not a proof; moves of several strands at once were not
searched. [after R38: the referee extended the search with own code to exchanges of two letters at any distance and
random two-letter moves (`D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`; 53 501 arrows met): no counterexample,
and no pair of whole states with `min δ < 0` — computed by the referee, not by me, §6.3.]

## 4. Statement (d): the arrows at complement types (Rule SHORT of 35 §5)

Setting of 35 §§2, 5. `T` a type with a state `x` and an idempotent `g_T ∈ (g_xAg_x)_0` such that
    `g_x = g_T + Σ_{W∈S} ε_W`   (pairwise orthogonal degree-0 idempotents, `Aε_W⟨N_x⟩ ≅ P′_W`, `W ≠ T`),
— for a complement cut as in 35 Thm 35.2, `ε_W = a_Wb_W/λ_W` with `a_W = Φ_{x→t_W}`, `b_W = Φ_{t_W→x}` the `δ = 0`
push–pulls (whole `W`, state `t_W`); `S = ∅` and `g_T = g_x` for a whole type. Likewise `V` with state `y`,
`g_y = g_V + Σ_{W′∈S′}ε′_{W′}`. Assume `[q¹]C′_{VT} = 1` and that no double coset `y → x` has `δ ≤ 0` (35 Prop. 35.4(a),
from positivity). Let `D_1, …, D_m` be the `δ = 1` cosets `y → x`, `Z_{D} := g_VΦ_Dg_T = κ_Dα_{VT}` (35 Prop. 35.4(c)).

**Proposition 38.9 (which sandwiches vanish, and their ratios) [proved, given 35 Thm 35.2's decomposition and
positivity]** [after R38, R2: (c) needs in addition that the summands `W ∈ S` adjacent to `V` are whole — an
unstated hypothesis in the first version (R38 §1, §7 item 2); see (c)]. Let `F ⊆ Hom(P′_y, P′_x)_1` be the span of the maps that factor through one of the other summands:
    `F = Σ_{W∈S} Hom(P′_y,P′_x)_1·ε_W + Σ_{W′∈S′} ε′_{W′}·Hom(P′_y,P′_x)_1`.
(a) `φ ↦ g_Vφg_T` maps `Hom(P′_y, P′_x)_1` onto the line `Hom(P′_V, P′_T)_1` with kernel `F`; so `dim F = m − 1`.
(b) In the push–pull basis `{Φ_{D_i}}` (Cor. 38.7′; no `ncc` hypothesis) the vector `κ = (κ_{D_i})_i` spans the
    annihilator of `F`: if `F` is spanned by `f_1, …, f_{m−1}` with coordinates `P = (P_{ji})`
    (`f_j = Σ_i P_{ji}Φ_{D_i}`), then `κ` spans `ker P`. In particular **`Z_{D_i} = 0` iff the `i`-th coordinate of a
    generator of `ker P` vanishes**, and the non-zero `Z_D` are pairwise proportional with ratios `κ_D/κ_{D′}` read off
    `ker P`.
(c) For `T` a complement cut from `x` and `V` whole (`S′ = ∅`, `y` a whole state of `V`): `F = Σ_W κ·Φ_{y→t_W}b_W` over the
    summands `W ∈ S` adjacent to `V`, where `Φ_{y→t_W}` is the push–pull of the unique `δ = 1` coset `y → t_W`
    (given `[q¹]C′_{VW} ≤ 1`); so the rows of `P` are the coordinates of the **products of two push–pulls**
    `Φ_{y→t_W}Φ_{t_W→x}` — numbers computable from the states (class coefficients, Lemma 38.1, as in 37 §2), no KLRW
    product and no complement idempotent needed. The same with left and right exchanged for `T` whole, `V` a
    complement.
    [after R38, R2 — **hypothesis made explicit**: (c) holds when, in addition, **every `W ∈ S` adjacent to `V` is whole,
    with whole state `t_W`, and `a_W, b_W` are the `δ = 0` push–pulls of 35 Thm 35.2(a)** (and `[q¹]C′_{VW} ≤ 1`, as
    stated). The proof identifies `Hom_1·ε_W` with `Hom(P′_y, P′_{t_W})_1·b_W` and that space with `κΦ_{y→t_W}`; for a
    complement summand `W ∈ S` (35 Thm 35.2 allows them, recursively) `Hom(P′_y, P′_W)_1` is a sandwich space and the rows
    of `P` are not products of two push–pulls. The sum `F = ⊕_W κΦ_{y→t_W}b_W` is **direct** (the summands lie in distinct
    blocks `(V, W)`), so `P` has exactly `Σ_W [q¹]C′_{VW} = m − 1` rows. The computation of §4.1 is restricted to whole,
    multiplicity-free source summands, so it lies within the corrected statement.]
*Proof.* (a) `Hom(P′_y,P′_x) = ⊕_{V″,T″}Hom(P′_{V″},P′_{T″})` over the summands (`g_V, ε′` on the left, `g_T, ε` on
the right); `φ ↦ g_Vφg_T` is the projection to the `(V,T)` block, whose kernel is the sum of the other blocks, which is
`F` (each `φ = Σ e′φe` over the idempotents; the blocks other than `(V,T)` are `ε′_{W′}φ…` or `…φε_W`). The `(V,T)` block
in degree 1 is `[q¹]C′_{VT} = 1`-dimensional, and `dim Hom(P′_y,P′_x)_1 = m` (Cor. 38.7′). (b) `κ_D` is the value on `Φ_D`
of the linear form `φ ↦ (g_Vφg_T)/α_{VT}`, whose kernel is `F` by (a). (c) `Hom_1·ε_W = Hom_1·a_Wb_W` and
`φ ↦ φa_W` maps `Hom(P′_y,P′_x)_1` onto `Hom(P′_y, P′_{t_W})_1` (`(ψb_W)a_W = λ_Wψ`); for whole `V` the latter is
`[q¹]C′_{VW}`-dimensional, spanned by `Φ_{y→t_W}` when non-zero (Prop. 38.7), and right multiplication by `b_W` is
injective on it (`b_Wa_W = λ_Wg_{t_W}`, `λ_W ≠ 0`). ∎
*What this settles and what not.* (i) **"Every non-zero sandwich is a multiple of the same element"** is exactly the
one-dimensionality of `Hom(P′_V,P′_T)_1` (35 Prop. 35.4(c)) — nothing more is needed for proportionality. (ii)
**"± the same element"** is *not* a consequence of one-dimensionality: it says that `ker P` is spanned by a vector with
entries in `{0, ±1}`, and that the canonical arrow (klrw's first basis element, §2.2) is one of the `±Z_D`. The first is a
statement about the integers `P_{ji}` (Prop. 38.9 makes it checkable from the states); the second is a statement about
klrw's normal forms, like `λ = 1` in §2.2. (iii) **What determines the sign:** the relative signs are those of the kernel
vector of `P`, i.e. of the coordinates of the products `Φ_{y→t_W}Φ_{t_W→x}` in the push–pull basis; the overall sign is
fixed by the code's normalisation of `α`. (iv) **A criterion for `Z_D = 0`:** Prop. 38.9(b), in terms of `P`; the
special case "`P` monomial" — every product `Φ_{y→t_W}Φ_{t_W→x}` a non-zero multiple of a single `Φ_{D(W)}` — gives
the purely combinatorial rule **`Z_D = 0` iff `D = D(W)` for some adjacent summand `W`**, and then exactly one coset is
non-zero. [after R38, R7: "purely combinatorial" **once `P` is known to be monomial, which is itself computed** — and it
is not always: 90 of the 332 arrows of `sl_6 ω_3` in §4.1 have a non-monomial `P`.] When some product is a sum of two or more push–pulls (Mackey terms), several cosets are non-zero. A closed rule
for the coordinates of a product of two push–pulls is front 37's subject (its "Mackey sums", 37 §2); I did not derive
one. (v) **Rule SHORT** ("the shortest non-zero coset gives the canonical arrow with scalar 1") combines (iv) with a
statement about klrw's normal form of the same kind as (P1)–(P3) of §2.2; it is not proved here.
[computed: `checks/38_test_d.py` on `sl_6 ω_3` — first 12 sampled whole→complement arrows with ≥ 2 cosets: `ker P` is
one-dimensional and spanned by 35's stored `κ` at 12/12; `P` monomial at 8, with entries in `{0, ±1}` at all 12; full run
in §4.1.]

### 4.1 Computations for (d)

[computed, `checks/38_test_d.py A5_w3`, log `checks/38_logs/test_d_A5_w3_all.log` (635 s, exit 0); parameters 1; 35's
stored `κ` (`35_data/arrows_A5_w3_p1.json`, computed by 35 with its formula idempotents) read only to compare.] All
332 whole → complement arrows of `sl_6 ω_3` with at least two `δ = 1` cosets and whole, multiplicity-free source
summands (the scope of Prop. 38.9(c)): `m − n = 1` at all (35 Prop. 35.4(a)); the coordinates of the products are
constants (two points agree) at all; **`ker P` is one-dimensional and spanned by 35's `κ` at 332 / 332**. `P` is
monomial at 242 (entries `0, 1`), not monomial at 90 (entries `{−1,0,1}` at 82, `{−1,1}` at 4, `{1}` at 4); control —
one non-zero `κ` negated — detected at all 24 arrows with two or more non-zero `κ`. So at this scope the zero pattern
and the signs of the non-zero sandwiches are computed from the states alone (products of two push–pulls in the
polynomial representation), as Prop. 38.9 says. Not run: complement → whole arrows (the mirror case of (c)),
complement → complement arrows, `D_5 ω_5`, arrows whose source state has a complement summand.

## 5. Statement (e): squares of two moves on separated segments

**Lemma 38.10 (separated squares commute) [proved].** Let `s, u_1, u_2, v` be states and `0 < c < n` a cut with
    `s = A·B,  u_1 = A′·B,  u_2 = A·B′,  v = A′·B′`   (`A, A′` the first `c` letters),
such that no run of any of the four states contains both positions `c−1` and `c` (0-based). Let `a: A → A′`,
`b: B → B′` be run-minimal colour-preserving bijections (of the substates), and consider the four push–pull elements
    `Φ_{s→u_1} := Φ_{a⊔id_B}`, `Φ_{u_1→v} := Φ_{id_{A′}⊔b}`, `Φ_{s→u_2} := Φ_{id_A⊔b}`, `Φ_{u_2→v} := Φ_{a⊔id_{B′}}`.
Then **`Φ_{s→u_1}Φ_{u_1→v} = Φ_{s→u_2}Φ_{u_2→v} = Φ_{a⊔b} ≠ 0`.**
*Proof.* (1) *Factorisation.* `a ⊔ id_B` is run-minimal for `s → u_1` (runs do not straddle the cut, so the run
conditions are checked on each side), its block reversal `w^{u_1}` is `w^{A′}(a) ⊔ id` (every run of `B` receives one
block), and a reduced word of `a ⊔ id_B` is a reduced word of `a`, all of whose letters `ψ_i` have `i ≤ c − 1`
(1-based: they cross positions `≤ c`); similarly for `b` with letters `ψ_i`, `i ≥ c + 1`. The idempotents factor:
`g_s = g_A g_B` (product of run factors on each side; they commute). (2) *Commutation.* A generator supported in `A`
(letters `ψ_i`, `i ≤ c−1`, dots on strands at positions `< c`) commutes with one supported in `B` (letters `ψ_j`,
`j ≥ c+1`; dots at positions `≥ c`): far commutation `ψ_iψ_j = ψ_jψ_i` for `|i − j| ≥ 2`, and dots commute with each
other and with crossings of other strands (CONVENTIONS §3, 01 Def. A.1). Put `X := g_Aψ_aψ_{w^{A′}}g_{A′}` (an
`A`-word) and `Y := g_Bψ_bψ_{w^{B′}}g_{B′}` (a `B`-word), each read at whatever state the other side carries. Then
`Φ_{s→u_1} = g_Ag_B·ψ_aψ_{w^{A′}}·g_{A′}g_B = X·g_B`, `Φ_{u_1→v} = g_{A′}·Y`, so
`Φ_{s→u_1}Φ_{u_1→v} = Xg_Bg_{A′}Y = Xg_{A′}·g_BY = XY`, and in the same way `Φ_{s→u_2}Φ_{u_2→v} = YX = XY`.
`XY = Φ_{a⊔b}` by (1). (3) *Non-zero.* For `f = f_Af_B` (`f_A` in the variables of `A`, symmetric in its runs; `f_B`
likewise) the `A`-generators act on the variables of `A` only (01 Def. A.2: a letter acts on the two variables of its
strands, with bigons in these variables; dots multiply), so `f·XY = (f_A·X)(f_B·Y)`; by Prop. 38.7 (applied to the
states `A → A′` and `B → B′`, which is allowed: Lemma 38.1 is about arbitrary states) both factors are non-zero for
suitable `f_A, f_B`, and a product of non-zero polynomials in disjoint variables is non-zero. ∎

**Corollary 38.11 (the simplest shape) [proved, given positivity and `[q¹]C′ = 1` at the four arrows]** [after R38: and
the wholeness of `T, U_1, U_2` — assumed in the statement — used in (a) through 26 Prop. 26.2; (a) had a gap, closed in
the proof below]. Let `T, U_1,
U_2, V` be whole types with states `s, u_1, u_2, v` forming a separated square as in Lemma 38.10, where the run-minimal
representatives of the four `δ = 1` cosets (the arrows) preserve the segments. Then:
(a) the four arrows are the push–pulls of Lemma 38.10 (with the same `a` on both `A`-sides and the same `b` on both
    `B`-sides), and **`Φ_{TU_1}Φ_{U_1V} = Φ_{TU_2}Φ_{U_2V} ≠ 0`**: in the canonical normalisation
    `p_{U_1} = (λ_{TU_1}λ_{U_1V}/λ_{TU_2}λ_{U_2V})·p_{U_2}`, i.e. **`p_{U_1} = p_{U_2}`** where `λ = 1` at the four arrows
    (32 Finding 32.3, computed); in particular `b := [q²]C′_{TV} ≥ 1`, the pair is not of shape (Z) or (F) of Conj. 31.3,
    and the square **commutes** (sign `+1`), it does not anticommute;
(b) if moreover every `δ = 2` double coset `s → v` preserves the segments, then `b = 1`; so a pair with exactly `k = 2`
    middles that form such a square has shape (P) with the relation `p_{U_1} − p_{U_2} = 0` (Φ-normalisation).
*Proof.* (a) The `δ = 1` coset `s → u_1` has representative `a ⊔ id_B` with `a: A → A′` run-minimal; δ is additive over
segment-preserving bijections when runs do not straddle the cut (no inversion between the two sides; `N_s = N_A + N_B`,
`N_{u_1} = N_{A′} + N_B`, `N_d` likewise), so `δ^A(a) = 1`. The `δ = 1` coset `u_2 → v` has representative `a′ ⊔ id_{B′}`
with `δ^A(a′) = 1`; then `a′ ⊔ id_B` is a `δ = 1` coset `s → u_1`, so `a′ = a` by `[q¹]C′_{TU_1} = 1` (32 Lemma 32.1).
Likewise for `b`.
[after R38, R3 — **gap closed**. The hypothesis says only that the four run-minimal representatives *preserve the
segments*, i.e. each is `e_A ⊔ e_B`; that the part on the unchanged segment is the identity was asserted, not proved.
R38 (§1, §7 item 3) flagged this for `u_2 → v` (and, "likewise", `u_1 → v`) and closed it; the same assertion in the
first sentence, for `s → u_1` (and `s → u_2`), is closed by the same argument (fixer's extension, not in R38). Write
`δ^X` for `δ` of a bijection of segments; `δ(e_A ⊔ e_B) = δ^A(e_A) + δ^B(e_B)` (additivity, above) and `δ^X(id) = 0`.
Every non-identity self double coset of a whole state has positive (wholeness: 26 Prop. 26.2) and even (26 Lemma 26.4)
`δ`, so `δ ≥ 2`; every coset between two of the four whole types joined by an arrow has `δ ≥ 1` (positivity, 32 Lemma
32.1). (i) *`s → u_1`* is `f_A ⊔ f_B`, `f_A: A → A′`, `f_B: B → B`, `δ^A(f_A) + δ^B(f_B) = 1`. If `f_B ≠ id` (not in the run
group), `id_A ⊔ f_B` is a non-identity self double coset of the whole state `s`, so `δ^B(f_B) ≥ 2`; then
`f_A ⊔ id_{B′}: u_2 → v` has `δ = δ^A(f_A) ≤ −1`, contradicting positivity at `(U_2, V)`. So `f_B = id`; `a := f_A`.
(ii) *`s → u_2`* likewise (`g_A ⊔ id_B` a self coset of `s`; `id_{A′} ⊔ g_B: u_1 → v`; positivity at `(U_1, V)`); `b := g_B`.
(iii) *`u_2 → v`* (the referee's case) is `e_A ⊔ e_B`, `e_A: A → A′`, `e_B: B′ → B′`. If `e_B ≠ id`, `id_A ⊔ e_B` is a
non-identity self double coset of the whole state `u_2`, so `δ^{B′}(e_B) ≥ 2`; then `e_A ⊔ id_B: s → u_1` has
`δ ≤ −1`, contradicting positivity at `(T, U_1)`. So `e_B = id`, and `e_A = a` by uniqueness (`[q¹]C′_{TU_1} = 1`).
(iv) *`u_1 → v`* likewise (wholeness of `U_1`, positivity at `(T, U_2)`, uniqueness at `(T, U_2)`). [proved — (iii) is
R38's argument, (i), (ii), (iv) the same argument; checked line by line by the fixer.] **Used in addition:** the
wholeness of `T, U_1, U_2` (assumed in the statement; through 26 Prop. 26.2, whose "only if" uses positivity), parity
(26 Lemma 26.4), positivity at all four pairs.]
Lemma 38.10 and Prop. 38.7. (b) All cosets `s → v` have `δ` of the parity of `δ(a ⊔ b) = 2`
(26 Lemma 26.4) and `δ ≥ 1` (positivity, `T ≠ V`), so `δ ≥ 2` and `b = #{δ = 2 cosets s → v}` (26 Lemma 26.2). A
segment-preserving `δ = 2` coset is `e_A ⊔ e_B` with `δ^A(e_A) + δ^B(e_B) = 2`; `e_A ⊔ id_B: s → u_1` has `δ = δ^A(e_A)`,
which is `≥ 1` and odd (positivity and parity for the pair `T ≠ U_1`), likewise `δ^B(e_B)`; so both are 1 and
`e_A = a`, `e_B = b` by uniqueness. So `b = 1`, spanned by `Φ_{a⊔b}`. ∎
*Scope.* This is the commuting square of 31 §1.2 in its simplest form; it is a statement in the Φ-normalisation, so it
does not decide the signs of the canonical arrows beyond `λ`, and it says nothing about squares whose moves interleave
(strands of one move crossing strands of the other), which is front 37's territory.
[computed, `checks/38_test_e.py` (pure python, R31's relation spaces from R26b's klrw products, canonical normalisation):
every separated square among the stored whole states (detected with the segment-preserving `δ = 1` cosets of Cor.
38.11) has `p_{U_1} − p_{U_2} ∈ R(T,V)`, control `p_{U_1} + p_{U_2}` not in `R(T,V)`: `sl_4 ω_2` 16/16, `D_4 ω_1` 260/260
(8 at pairs with `k = 3`), `sl_5 ω_2` 252/252 (4 with `k = 3`) (logs `checks/38_logs/test_e_{A3_w2,D4_w1,A4_w2}.log`);
the hypothesis of Cor. 38.11(b) holds and `b = 1` at all of them; the other four cases in §5.1.]

### 5.1 Computations for (e)

[computed, `checks/38_test_e.py`, logs `checks/38_logs/test_e_CASE.log`, each "exit 0" [after R38, R11: inaccurate —
`test_e_{A3_w2,A4_w2,D4_w1}.log` were produced outside the watchdog and have no "exit 0" line; they end with complete
RESULT blocks; §6.5]; R31's relation spaces,
canonical normalisation.] Separated squares among the stored whole states, `p_{U_1} − p_{U_2} ∈ R(T,V)` / control
`p_{U_1} + p_{U_2} ∉ R(T,V)` / hypothesis of Cor. 38.11(b) and `b = 1`:

| case | separated squares | at pairs with `k` = 2 / 3 / 4 | `p_{U_1} = p_{U_2}` | control detected | Cor. 38.11(b) hyp., `b = 1` |
|---|---|---|---|---|---|
| `sl_4 ω_2` | 16 | 16 / 0 / 0 | 16 | 16 | 16 |
| `D_4 ω_1` | 260 | 252 / 8 / 0 | 260 | 260 | 260 |
| `sl_5 ω_2` | 252 | 248 / 4 / 0 | 252 | 252 | 252 |
| `sl_6 ω_2` | 3060 | 3030 / 30 / 0 | 3060 | 3060 | 3060 |
| `D_5 ω_1` | 2760 | 2714 / 46 / 0 | 2760 | 2760 | 2760 |
| `sl_6 ω_3` | 4052 | 3864 / 172 / 16 | 4052 | 4052 | 4052 |
| `D_5 ω_5` | 4740 | 4318 / 422 / 0 | 4740 | 4740 | 4740 |

The relation predicted by Lemma 38.10 holds with sign `+1` in the canonical normalisation at all 15 140 separated squares
(which also confirms `λ_{TU_1}λ_{U_1V} = λ_{TU_2}λ_{U_2V}` there); the hypothesis of Cor. 38.11(b) held at all of them.
(Squares are detected only when the stored states themselves have the separated form; squares that are separated only
for other representatives of the types are not counted.)

## 6. Status

**Proved completely** (hypotheses as stated; standing facts: 01 Def. A.2 and faithfulness, 01 Thm A.5 [refereed]; 26
Lemmas 26.2, 26.4 [refereed]; 32 Lemmas 32.0, 32.A, 32.C [refereed in R32]; [lit, standard, ~~cited from memory, not
re-read~~ [after R38: precise references in §0 and §6.4 — Björner–Brenti read by the referee; Chevalley, absolute
irreducibility, Kostant–Kumar not re-read]]: subword property and the parabolic double-coset decomposition in `S_n`
(Björner–Brenti Thm 2.2.2 [after R38: with Cor. 2.2.3, Cor. 1.4.8(i), Prop. 1.4.7; Exercise 2.15, Prop. 2.4.4];
Geck–Pfeiffer 2.1.7), Chevalley's theorem that the coinvariant algebra of a finite reflection group affords the regular
representation, absolute irreducibility of the representations of symmetric groups over `ℚ`):
* Lemma 38.0, Lemma 38.1 — top term of any push–pull element, support in Bruhat-lower double cosets;
* **Theorem 38.2** — basis `{e_1(R)g_T} ∪ {Ψ_D : δ(D) = 2}` of `B_2(T,T)` (no hypothesis [after R38: other than `T`
  whole in the combinatorial sense `[q⁰]G_ss = 1`; otherwise positivity enters through 26 Prop. 26.2]; upgrades 32 Lemma
  32.0 to a basis theorem; makes 37's `det N ≠ 0` automatic [after R38: for pairs `T ≠ V` too — confirmed by the
  referee, §6.1]);
* Lemmas 38.A, 38.5, 38.6 — separation of residue classes; simple poles of polynomial-preserving operators; the sign
  character near a diagonal;
* **Corollary 38.4′** — identity components suffice (P32.2) at every whole type when every colour occurs at most twice;
* **Proposition 38.7, Corollary 38.7′** — `Φ_D ≠ 0` for every double coset (same-colour inversions allowed); push–pull
  bases of `Hom_k` when no coset has `δ < k` (removes the `ncc = 0` hypotheses of 35 Thm 35.2(b), Prop. 35.4(b), and
  the computed hypothesis `Φ_{TU} ≠ 0` from 32 Rule 32.8) [after R38: confirmed; also from R32's certificate and from
  37's (H-c); and (H3) from 35 Thm 35.2 **except** for the closed formula of `λ_V` in (a), §6.1];
* **Lemma 38.10** — separated squares commute: both 2-paths equal `Φ_{a⊔b} ≠ 0`.

**Proved under explicit hypotheses:**
* **Theorem 38.4** — identity components injective on `B_2(T,T)` under (HI) (every `δ = 2` self-coset has an involutive
  run-minimal representative). (HI) is a finite combinatorial check; it holds at every whole class of all twelve cases
  scanned, including all of `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (§1.4). Not proved in general. **[after R38: (HI) is FALSE
  in general** — it fails at whole states of `E_7 ω_7` (a `δ = 2` coset whose run-minimal `d` has a 4-cycle; (HCyc) and
  the referee's weakening fail too), **and the conclusion fails there as well**: `Id(Ψ_D − Ψ_{D^{−1}}) = 0` with
  `Ψ_D − Ψ_{D^{−1}} ≠ 0` (computed by the referee, probabilistic — two primes, a rank deficit, vanishing at 40 fresh
  random points per prime; not a symbolic proof). Reformulation [proved]: (HI) ⟺ every `δ = 2` self coset is
  self-inverse; given the observed symmetry `Id(Ψ_D) = Id(Ψ_{D^{−1}})` (computed at 395 pairs, not proved), P32.2 at a
  whole state ⟺ (HI) there. Scope: the twelve scanned cases (confirmed by the referee's rescan), colours ≤ 2
  (Cor. 38.4′), and wherever (HI)/(HCyc) is checked. No computed case of the project is affected; beyond the scanned
  cases (HI) must be checked at the type, or the full components used. "Scope after R38" at Theorem 38.4.]
* **Proposition 38.8** — independence of the reduced word of `d`, given `[q¹]C′_{TU} = 1` ((F5); computed in eight cases).
* **Proposition 38.9** — `Z_D = 0` iff the `D`-coordinate of the kernel vector of the product matrix `P` vanishes; the
  ratios of the non-zero sandwiches are read off `ker P` — given 35 Thm 35.2's decomposition (multiplicity-free source
  state) and positivity (30 Thm 30.1(d′), theorem mod literature) [after R38: (c) — rows of `P` = products of two
  push–pulls — needs in addition that the summands adjacent to `V` are whole (whole `t_W`, `a_W, b_W` the `δ = 0`
  push–pulls) and `[q¹]C′_{VW} ≤ 1`; (a), (b) confirmed as stated (R38 §1)].
* **Corollary 38.11** — the simplest shape of Conj. 31.3: separated squares give `p_{U_1} = p_{U_2}` in the
  Φ-normalisation, `b ≥ 1`, and `b = 1` if every `δ = 2` coset `s → v` preserves the cut — given positivity and
  `[q¹]C′ = 1` at the four arrows [after R38: and the wholeness of `T, U_1, U_2` (26 Prop. 26.2), used to close the gap
  in (a) (R38 §1; extended by the fixer to all four cosets); confirmed by the referee after that line].

**Computed only (not proved):** (HI) beyond the twelve cases [after R38: **refuted** beyond them — false in `E_7 ω_7`;
no failure in the referee's walks of `sl_9 ω_4`, `sl_10 ω_5`, `sl_11 ω_5`, `D_7 ω_7`, `D_8 ω_8` (samples, not
classifications); the symmetry `Id(Ψ_D) = Id(Ψ_{D^{−1}})` is a further computed, unproved observation (R38 §3.10)]; `λ = 1` (reduced to (P1)–(P3) of §2.2; (P1) checked
exhaustively on all arrows of `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`; (P3) and `λ = 1` also on all inversion arrows of
`D_5 ω_1` and 150 sampled inversion arrows each of `sl_6 ω_3`, `D_5 ω_5`); "`κ_D ∈ {0, ±1}`" and Rule SHORT at complement types (35's data; Prop. 38.9 makes the zero
pattern and the ratios a finite check from the states, done at all 332 arrows of its scope in `sl_6 ω_3`, §4.1);
`[q¹]C′ ≤ 1` ((F5): eight cases incl. `sl_7 ω_3`; no counterexample in single-strand-move searches of `D_6 ω_6`,
`E_6 ω_1`, `sl_8 ω_4`, §3.1) [after R38: nor in the referee's extended search with two-letter exchanges and moves
(53 501 arrows met, §6.3); the referee's attempt at a proof found no route either (R38 §5)].

*[after R38] Dependencies (R38 §6, confirmed by the referee).* **Positivity** (30 Thm 30.1(d′), mod literature):
uniqueness of the arrow coset and "no `δ ≤ 0`" in Prop. 38.7's arrow clause, Prop. 38.8, the applications of Cor.
38.7′ to 35, Prop. 38.9, Cor. 38.11; and the wholeness of non-combinatorially certified states (R6). **(F5)**
(`[q¹]C′ = 1`, computed in eight cases): Prop. 38.7's arrow clause, Prop. 38.8, Prop. 38.9(c), Cor. 38.11, the
consequence of Theorem 38.4 for `D(T)`. **Computed facts:** (HI) outside the colour-≤-2 cases (and false in `E_7 ω_7`),
`λ = 1`, `P` monomial / `κ ∈ {0, ±1}`.

**Failed attempts and why.** (1) First hypothesis for (a), (HM) "the inverted same-colour pairs form a matching": fails
at triangles of three equal-coloured strands (353 / 469 `δ = 2` cosets of `sl_6 ω_3` / `D_5 ω_5`). (2) Second, (HR)
"components of the inversion graph are cliques" with a sign-character argument on the whole component: true in the
seven cases but false in the threshold cases (components meeting a run twice, `4231` patterns); and the intermediate
(HC) fails too. Both were replaced by (HI), which needs only the 2-cycles of `d` (§1.3). (3) For (c), the "triangle
inequality for `δ`" route fails (§3). (4) For `λ = 1`, a proof by leading terms fails at (P1), (P3) (§2.2).

~~**Nothing in 32, 35 or 37 was found wrong.**~~ [after R38: superseded — through the referee's work on this file,
32's P32.2 ("identity components suffice") is false as a general statement (it fails at an `E_7 ω_7` whole type; no
computed case affected), and 35's Remark (3) after Thm 35.2 ("(H3) only used to know `Φ ≠ 0`") is inaccurate in the
same way as this file's own consequence (R38 §7 item 1). 32, 35 and 37 are not edited here.] Two statements become
stronger: 32 Lemma 32.0 (now a basis) and the hypotheses of 35 Thm 35.2 (H3), Prop. 35.4(b) and 37 Prop. 37.2(a)
(`det N ≠ 0`), which are no longer needed [after R38: **except** the closed formula for `λ_V` in 35 Thm 35.2(a), which
still needs `ncc(d_V) = 0`; precise list in §6.1]. ~~Not refereed.~~ [after R38: refereed, `R38_referee.md`; revised
after it (REVISION NOTES).]

### 6.1 Consequences for 32, 35, 37 [after R38; the referee's verdicts, R38 §0 and §2]

Each item states exactly what the referee confirmed. 32, 35 and 37 themselves are not edited here.
* **32 Lemma 32.0 becomes a basis theorem — follows** (Theorem 38.2): at every whole type `T` (in the sense
  `[q⁰]G_ss = 1`) with idempotent of 32's form (H1), `{e_1(R)g_T} ∪ {Ψ_D : δ(D) = 2}` is a basis of `B_2(T,T)`, for any
  reduced words. R32's computed basis certificate (R32 §1 (iii); 32 §1 after R32, R5) is now a theorem. No positivity,
  no (F5).
* **37's `det N ≠ 0` always holds — follows, for pairs `T ≠ V` too (indeed for any pair of states); confirmed by the
  referee.** Lemma 38.1 is stated and proved for arbitrary states, so `N_{D,D′} = c_{D′}(Ψ_D) = 0` unless `D′ ≼ D` and
  `N_{D,D} = r^f top(d)/e_K ≠ 0`; `det N = Π_D N_{D,D} ≠ 0` as a rational function; the points with `det N(p) ≠ 0` are
  those where no diagonal entry vanishes. R37's verdict "(H-d) proved only when `Δ_2 ⊆ {D_0}`" is superseded; 37
  Theorem 37.3′ holds with (H-d) dropped. [Computed by the referee: `N` triangular with non-zero diagonal at 490 pairs
  `T ≠ V` with `b ≥ 2`, not diagonal at 486 of them, §6.3.]
* **The computed hypothesis `Φ ≠ 0` can be dropped — follows** (Prop. 38.7): from 32 Rule 32.8 and from the Certificate
  for P32.2 (32 §4 after R32; R32 §§1, 4) — the arrow element is the push–pull of the `δ = 1` coset, and the certificate
  then needs only `[q¹]C′_{TU} = 1` at the arrows; and from **37's (H-c)** (Prop. 38.7 at the arrows `T → U`, `U → V`).
  So 37 Theorem 37.3′ holds with (H-c) and (H-d) dropped; its remaining hypotheses are (H-a) (`min δ ≥ 1`; positivity
  or a finite check) and (H-b) (`[q¹]C′ = 1` at the arrows used).
* **(H3) of 35 Thm 35.2 can be dropped — except for the closed formula of `λ_V` in 35.2(a)**, `λ_V =
  r^{f_x+f_t}π^t_*(E_{tx}/e^x_K)` (35 Lemma 35.1(c) = 32 Prop. 32.4(c)), **which still needs `ncc(d_V) = 0`**. Without
  (H3): `a_V, b_V ≠ 0` (Prop. 38.7), `b_Va_V = λ_Vg_{t_V}` with `λ_V ≠ 0`, `λ_V` = the identity component of the operator
  of `b_Va_V` on `M_{t_V}`, computable in the representation (as 35 §7 did for the `D_6 ω_6` cover with `ncc = 1`); the
  basis in (b) (Cor. 38.7′, `k = 0`); the idempotent formula (c). This file's first version said "(H3) can be dropped"
  without the exception — **overstated** (R38 §7 item 1).
* **The `ncc = 0` hypotheses of 35 Thm 35.2(b) and Prop. 35.4(b) can be dropped — follows** (Cor. 38.7′ with `k = 0`,
  resp. `k = 1`; the "no `δ < k`" inputs are 35's own, from positivity).
* **P32.2 for 32 — follows where (HI) holds, fails in general** (R38 §2 (v)). Theorem 38.4 with the (HI) scans (38's and
  the referee's) proves P32.2 at every whole type of the twelve cases (at the scanned state; Cor. 38.4′ needs no scan in
  the colour-≤-2 cases), so 32's Certificate for P32.2 is no longer needed there, and its other input (`Φ ≠ 0`) is now a
  theorem. At an `E_7 ω_7` whole type P32.2 is false (computed, probabilistic; "Scope after R38" at Theorem 38.4), so
  Rule 32.8 in identity-component form must not be used beyond the scanned cases without checking (HI) (or the
  certificate) at the type.

### 6.2 Confirmed independently by the referee [after R38; R38 §§0, 1, 3, 9 — the referee's work, not mine]

*Proofs, read line by line* (R38 §1): Lemma 38.0 (with the precise meaning of "minimal": `d` is the Bruhat **minimum**
of `D`), Lemma 38.1 (after the missing line R4), Theorem 38.2, Lemmas 38.A, 38.5 (whose denominator hypothesis is in
fact automatic — referee's remark: for a prime divisor `{y_a = y_b}` with `a, b` of different colours the residue
characters on `W_{s,t}` are pairwise distinct, so Lemma 38.A gives no pole), 38.6 (Chevalley applied to `W_Λ = Π Sym(C)`
on `h_Λ`; sign = determinant), Theorem 38.4 under (HI) ((HI) used in exactly two places, sufficient not necessary),
Remark 38.4″, Cor. 38.4′, Prop. 38.7, Cor. 38.7′, Prop. 38.8, Prop. 38.9 (a), (b), Lemma 38.10, Cor. 38.11 (after the
closing of (a)); the accounts of §2.2 (accurate; "(P1)–(P3) ⇒ `λ = 1`" trivially proved) and of (c) (the obstruction is
real). *Computations*, with the referee's own code `checks/R38_lib.py` (imports nothing of 38's), logs in
`checks/R38_logs/`, each read to its last line by the fixer and ending "watchdog: exit 0":
* (HI) and (HCyc) at every `δ = 2` coset of every whole class of all twelve cases, with 38's counts, also at a second
  listed state of every class that has one (R38 §3.2; `hi_scan_CASE_{first,last}.log`).
* Lemma 38.1 ((L1) support in cosets `≼ D`, (L2) the `[d]`-coefficient), Theorem 38.2 (independence) and the full rank of
  the identity components at every whole type of nine cases and at 600 / 500 / 400 random whole types of `D_6 ω_6`,
  `E_6 ω_1`, `sl_8 ω_4` (3078 / 2677 / 2997 `δ = 2` cosets) — 1500 further whole types of the threshold cases, where 38
  had certified four states (R38 §3.3; `ops_self_*.log`).
* Prop. 38.7 and Lemmas 38.0–38.1 at random pairs of states (not whole, mostly not neighbours), every double coset of
  every `δ`, random parameter values: 569 / 977 / 1501 / 2525 / 4538 / 5952 cosets of `sl_4 ω_2`, `D_4 ω_1`, `sl_6 ω_3`,
  `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6` (R38 §3.5; `ops_pairs_*_params.log`).
* At the element level through klrw: `Φ_D ≠ 0` in `A` for random cosets with same-colour inversions (60 / 40 / 30 in
  `D_4 ω_1`, `sl_6 ω_3`, `D_5 ω_5`; `δ` from `≤ 0` to `≥ 4`); Lemma 38.10 **exactly in `A`** at 60 / 40 / 30 random
  separated squares (36 with a same-colour inversion), controls detected (R38 §3.7; `klrw_*.log`).
* Lemmas 38.5, 38.6 and the non-vanishing in Theorem 38.4 on full operators: `D_4 ω_1` (112 cosets) and random whole
  types of `sl_6 ω_3`, `D_5 ω_5`, `D_6 ω_6`, `sl_8 ω_4` (499 / 613 / 230 / 190 cosets), controls detected (R38 §3.8;
  `lemmas_*.log`).
* Prop. 38.8 at 254 inversion arrows (248 of `sl_6 ω_3`, 6 of `D_4 ω_1`) (R38 §3.4; `words2_A5_w3_all.log`,
  `words3_D4_w1_all.log`).
* 38's (F5) search: no counterexample, confirmed by an extended search (§6.3).
*Not checked by the referee* (R38 §9): Chevalley's theorem, Kostant–Kumar, absolute irreducibility, Geck–Pfeiffer /
Bourbaki in the sources (§6.4); 38's tests `38_test_d.py` (Prop. 38.9) and `38_test_e.py` (Cor. 38.11) were not rerun;
the claims of §2.2 about (P1)–(P3) were not recomputed.

### 6.3 Computed by the referee, not by me [after R38; R38 §3 — results that are not 38's]

* **(HI) beyond the twelve cases** (R38 §3.10; `walk_*.log`, `verify_ce_E7_a*.log`, `kernel_E7_a.log`,
  `weak_E7_a.log`, `class_hi_E7_a.log`, `inverse_sym_*_params*.log`, `prune_check_*.log`): the `E_7 ω_7` counterexample to
  (HI), (HCyc) and the weakening; the probabilistic failure of P32.2 there; the walk samples of `sl_9 ω_4`, `sl_10 ω_5`,
  `sl_11 ω_5`, `D_7 ω_7`, `D_8 ω_8` with no failure; the observed symmetry `Id(Ψ_D) = Id(Ψ_{D^{−1}})` at 395 / 395 pairs.
  All numbers: "Scope after R38" at Theorem 38.4.
* **Extended (F5) search** (R38 §3.9; `f5_{D5_w5_s400,A6_w3_s600,D6_w6_s600,E6_w1_s600,A7_w4_s600}.log`): from 400 / 600
  / 600 / 600 / 600 sampled whole classes of `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (seed 3838), all `t`
  obtained by moving one letter, by **exchanging two letters at any distance**, and 100 random **two-letter moves** per
  `s` (the last two not covered by 38's search), `t` whole: 23 166 / 43 884 / 41 787 / 42 727 / 52 001 pairs with `t`
  whole; arrows met 6374 / 11 960 / 10 610 / 11 156 / 13 401 — **53 501 in all**; **no counterexample** (both whole,
  `min δ ≥ 1`, two or more `δ = 1` cosets), and **no pair of whole states with `min δ < 0`** (a check of positivity at
  these pairs). Evidence for (F5), not a proof.
* **Word independence outside the hypothesis of Prop. 38.8** (R38 §3.4; `words_D5_w5_all.log`, `words2_A5_w3_all.log`,
  `words3_{D4_w1,A4_w2}_all.log`, random parameters mod `p`): at every `δ = 1` coset with a same-colour inversion where
  the bubble-sort and the right-insertion reduced words of `d` differ, the two push–pulls have the same operator also at
  27 524 / 55 785 / 827 / 1001 pairs `(s, t)` of `sl_6 ω_3` / `D_5 ω_5` / `D_4 ω_1` / `sl_5 ω_2` with `t` **not whole**,
  where Prop. 38.8's argument does not apply (`Hom¹` need not be a line). Observation (not a claim of 38): word
  independence seems to hold without `[q¹]C′ = 1`; no counterexample in about 85 000 cosets.
* **37's `N` at pairs `T ≠ V`** (R38 §3.6; `ops_offdiag_*_params.log`; random pairs of whole classes with `min δ ≥ 1`
  and two or more `δ = 2` cosets, at most 12, random parameters): `N_{D,D′} ≠ 0` only if `d′ ≤ d`, diagonal non-zero,
  `det N ≠ 0` at **490 pairs** (123 / 135 / 106 / 78 / 28 / 11 / 5 / 4 in `sl_6 ω_2`, `D_5 ω_1`, `sl_6 ω_3`, `D_5 ω_5`,
  `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`); `N` **not diagonal** at 486 of them (123 / 135 / 104 / 78 / 28 / 10 / 5 /
  3), so the triangularity is not vacuous.
* Also (R38 §3.1, §3.7): an independent polynomial representation validated against klrw at random parameter values, and
  the element-level checks listed in §6.2.

### 6.4 Literature [after R38, R9; R38 §4 — "read" means read by the referee in the source, not by me]

* (B1) Subword property: Björner–Brenti, *Combinatorics of Coxeter Groups* (GTM 231, 2005), **Thm 2.2.2** (`u ≤ w` iff a
  reduced word of `w` contains a reduced subword for `u`) and **Cor. 2.2.3** [read by the referee]; for the
  *non-reduced* subwords of Lemma 38.0, **Cor. 1.4.8(i)** (every expression contains a reduced expression for its product
  as a subword), a consequence of the **Deletion Property, Prop. 1.4.7** [read by the referee]. Bruhat order of `S_n`
  by ranks, **Thm 2.1.5** [read by the referee; used in the referee's code, not by 38].
* (B2) Parabolic double cosets: the unique element of minimal length of `W_I w W_J` — Björner–Brenti **Exercise 2.15**
  [read by the referee; stated there **only as an exercise**]; one-sided factorisation with lengths adding — **Prop.
  2.4.4** [read by the referee]; Bourbaki, *Lie*, ch. IV §1 Ex. 3, and Geck–Pfeiffer, *Characters of finite Coxeter groups
  and Iwahori–Hecke algebras* (2000), §2.1 (Prop. 2.1.7 as cited by 26 Lemma 26.2) [not re-read]; the projection `P^J` is
  order-preserving, Prop. 2.5.1 [read by the referee; not used]. The length-additive `x = u·d·v` by the referee's descent
  argument (§0, (B2)).
* **Not re-read** (by the referee nor by me): **Chevalley's theorem** (C. Chevalley, *Invariants of finite groups
  generated by reflections*, Amer. J. Math. 77 (1955); Bourbaki, *Lie*, ch. V §5 no. 2; top degree spanned by the product
  of the reflecting forms, affording `det` — Steinberg 1964), used in Lemma 38.6 for `W_Λ = Π Sym(C)` on `h_Λ`
  (hypotheses checked by the referee; elementary in the case used, disjoint pairs); **absolute irreducibility** of the
  irreducible `ℚ`-representations of symmetric groups and their products (James, *The representation theory of the
  symmetric groups*, LNM 682, ch. 4); **Kostant–Kumar** (*The nil Hecke ring and cohomology of `G/P` for a Kac–Moody
  group `G`*, Adv. Math. 62 (1986), §4) — not cited by the first version, relevant: Lemma 38.5 is the local form of their
  description of the nil-Hecke ring; the proof here is self-contained. Standard, not re-read: Dedekind–Artin independence
  of characters. For (c): Kazhdan–Lusztig `μ ∈ {0, 1}` for Hermitian symmetric parabolics (Lascoux–Schützenberger; Boe,
  Trans. AMS 1988) [not re-read] — not a proof of (F5) here (R38 §5).

### 6.5 Logs produced outside the watchdog [after R38, R11; R38 §6]

These 25 logs of `checks/38_logs/` have no "watchdog: exit 0" line (checked by the fixer: no "watchdog" line at all);
each ends with a complete RESULT block (last lines read by the fixer); they were **not rerun** (no new computation in
this revision): `hm_scan_{A3_w2,A4_w2,A5_w2,A5_w3,D4_w1,D5_w1,D5_w5}.log` and their seven `_stored` versions,
`hm_scan_D6_w1.log`; `test_a_D4_w1_params.log` (said in §1.4); `test_b_A3_w2_params_lower.log`, `test_b_D4_w1_lower.log`
(§2.1, §2.2); `test_e_{A3_w2,A4_w2,D4_w1}.log` (§5, §5.1 — where "each 'exit 0'" was inaccurate for these three);
`f5_search_D4_w1_all.log`, `f5_search_D5_w5_s150.log` (§3); `triangle_D5_w5_60.log` (§3); `factor_check_300_9.log`
(§1.3). The (HI) counts of all `hm_scan` logs are reproduced by the referee's independent scan under the watchdog
(§6.2). The killed `hm_scan_D6_w6_all_v1_killed_by_session_restart.log` is a superseded run (said in §1.4).

### 6.6 Withdrawn or corrected after R38 (each kept in place, struck or marked)

(1) "No `δ = 2` coset without (HI) has been found …, so there is no candidate counterexample to test" (§1.3) —
superseded by the `E_7 ω_7` counterexample. (2) "(HI) … not proved in general" (§6) — now: false in general. (3) "removes
… the hypothesis (H3) from 35 Theorem 35.2" (§2.1, §6) — corrected: except the closed formula of `λ_V`. (4) The displayed
restriction in the proof of Theorem 38.4 and "regular on `Λ`" — corrected (R5). (5) Prop. 38.9(c) — an unstated
hypothesis made explicit (R2). (6) Cor. 38.11(a) — a gap closed (R3). (7) "purely combinatorial" (Prop. 38.9 (iv)) —
qualified (R7). (8) "No positivity", "no hypothesis" — qualified (R6). (9) "Nothing in 32, 35 or 37 was found wrong",
"Not refereed" (§6) — superseded. (10) "All runs ended with 'watchdog: exit 0'" (RESUME NOTES) and "each 'exit 0'"
(§5.1) — inaccurate (§6.5). (11) "[lit, cited from memory, not re-read]" (§0, §6) — replaced by §6.4.
