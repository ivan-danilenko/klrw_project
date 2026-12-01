# 26 — The minimal resolution of the cup from whole states, without a brane

## REVISION NOTES (after R29 §6, the referee report `R29_referee.md` on front 29 with an audit of 26; R29 fixer, 2026-12-01; changed text marked "[after R29]")

R29 found that the cover state `s_c` is **not whole** at D_6 ω_6, E_6 ω_1, sl_8 ω_4 (`[q^0]G_{s_cs_c} = 2`), so the cup's
projective cover is not `Ae_{s_c}` there (D_6 ω_6: type 32 805, not 17 033). No conclusion of this file changes; small
marked edits only (R29 P-26.1–4, E7):
* **P-26.1** §7.1: (F3) replaced by **(F3′)** "`c ∈ 𝒯` with `L` a quotient of `P′_c`" (= `p_0([P′_c]) = v_{w_0ω} ⊗ v′_{ω*}`); the
  old "`g_c = e_{s_c}`" is unsatisfiable at the three thresholds; "KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` *is* `Ae_{s_c}`" corrected to "is
  `T^+e_{s_c}`, the image of `Ae_{s_c}`"; citation 25 §2.7 → **25 §2.6** step 3(e) (E7; also in the R26b notes below).
* **P-26.2** Thm 26.12: stated under (F3′); one sentence that the proof is unchanged.
* **P-26.3** Prop. 26.13(a): the one-line gap of its proof at the thresholds closed (R29 §3.2's argument; (a) holds for every
  minuscule pair); the Remark's "`Ae_{s_c}` indecomposable … true in every computed case" struck (false at the three
  thresholds); the same in §12′ and in the R26b notes' "Optional point".
* **P-26.4** §10.1: a warning at the terms code — `26_thresh.py` / `26_terms.cover_state` pick the wrong cover at the three
  thresholds; use `29_thresh.py --cover T` with `T` chosen by (F3′). §10.3 (3): the aborted D_6 ω_6 run also used the wrong
  cover. §10.3 and §12′: the D_6 ω_6 type list is now complete (front 29, refereed R29); pointers to 29's terms.
The scripts `26_*.py` are not edited.

## REVISION NOTES (after R26b, the referee report `R26b_referee.md` on §§7–12; fixer = round 4, 2026-11-30 from 17:00; changed text marked "[after R26b]")

R26b's verdict: Theorem 26.12 is a theorem (modulo the literature behind 25 Cor. 25.7 and (F2), (F3)) after repairs; no step
of the proof fails; one false sentence (positivity), one missing argument (Laurent ring → field), Prop. 26.13 after minor
fixes, status defects (no §12′, no §10.3, an unreported failed prediction). The repair list was used as it stood at 17:00
(the referee is finishing its last recomputation in parallel and writes only its own file). **All repairs applied; none
declined; no point of disagreement.** Where:
* **R1 (E1, positivity).** The sentence "No appeal to Webster's positivity theorem or to (S) is needed for (a)–(d) once the
  idempotents are explicit" is **false** and is struck through in §7.1, replaced by: (S) is not used; **positivity (24
  Thm 24.2, char 0) is used in (b)** — through Cor. 25.7 (proved from Thm 24.2, 25 §2.7 step 4) and through 24 Lemma 24.3
  (which needs Webster's normalisation to be positive) — hence in (c), (d); (a) uses neither. Thm 24.2 added to the
  theorem's list of sources; the proof of (b) says where it enters. §0 and §12′ say the same.
* **R2 (E2, Laurent ring → field).** Theorem 26.12's setting now says `κ ⊇ ℚ`, `p ∈ (κ^×)^m` (incl. `ℚ(params)`). New §7.1′:
  **Lemma 26.15** = R26b's Lemma R26b.2 (certificate: a complex of the right shape with components in `B_1`, `d² = 0`,
  injective generator maps and the counts (26.6) *is* the minimal resolution), **checked by me line by line** (proof
  written out in five steps; nothing to correct), and **Corollary 26.16** = R26b's specialisation paragraph, with its
  hypotheses (s1)–(s6) made explicit. §§8.2 and 9.1 restated: for every `κ ⊇ ℚ` and every `p ∈ (κ^×)^m` the specialisation
  of the stored file at `p` is the minimal resolution over `A_p`; the same over `ℚ(params)`. Which of the needed
  computations a referee has reproduced is stated per case (§7.1′, §12′).
* **R3 (E3, E9, §7 of R26b).** §12′ written (final status table, one row per case); §12 marked superseded in place, its
  "pending" list corrected; §10.3 (D_6 ω_6) written — **the completion failed (32 788 of 32 948), P26.4 failed for
  D_6 ω_6**, recorded in §0, §1.4, §5 Open, §10.0 (outcomes table), §10.3, §11, §12′; §8.3 fibre results entered with their
  caveats; E9 ("totals palindromic unconditionally") corrected in §7.2 and §10.0: for the true table yes, for the
  *computed* sl_7 ω_3 totals only given (S).
* **R4 (E4, E5).** Prop. 26.13(b): the Ext-duality `Ext^k_A(X, Y) ≅ Ext^k_A(Y^⊛, X^⊛)` (finite-dimensional `Y`) is now proved
  via `Ext^k_A(X, DM) ≅ D Tor_k^A(M, X)`; the old one-line argument (Yoneda Ext in finite-dimensional modules) is struck
  through. (c): the complement step is redone with `g = e_s` (`⋆(e_s) = e_s`, `H(Ae_s) = H(Ag_s)`); the argument now covers
  whole types and complements alike.
* **R5 (E7, E8).** (b)'s clause "it is 0 because `P_0 = P'_c` with `L` in degree 0 in both normalisations" struck through
  (a global constant shifts every summand equally). (a)–(c) need only (F1)–(F4), (F5)/(F6) only (d) — stated in the theorem.
  (F1) stated as `[q^{≤0}]C′ = I` and symmetry. Orthogonality of the `ε_T` for different `T`: the char-0 trace argument
  written out (§7.1). (F3): one line identifying KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` with `Ae_{s_c}`, and "head" reduced to "`L` is a
  quotient of `Ae_{s_c}`". (The identification is R26b's reading of KIHRT together with 25 §2.7 step 3(e) [after R29: §2.6
  step 3(e); and KIHRT's projective is `T^+e_{s_c}`, the image of `Ae_{s_c}`, not `Ae_{s_c}` — §7.1 (F3′)]; I did not have
  the paper's text in this round and did not re-read it.)
* **R6 (E6).** §8.1: front 21's minimal model is a resolution of `L` because the sl_6 ω_3 brane is one (22 §R3.8, at
  parameters 1, given computed inputs whose loader re-check was at 6 of 8 slices when the session stopped); "by Theorem
  26.12(d) both are minimal resolutions" removed.
* **Optional point (applied).** Prop. 26.13(a) stated for every minuscule pair (Remark after its proof): it needs only (F3)
  and indecomposability of `Ae_{s_c}`, true whenever `s_c` is whole; this makes 25's "computed" `k = 0` (R25 E2) a theorem
  there. [after R29: `s_c` is not whole at D_6 ω_6, E_6 ω_1, sl_8 ω_4; the proof of (a) is repaired without
  indecomposability, so (a) holds for every minuscule pair — §7.2.]
* **sl_7 ω_3 label (R26b §6(iii)).** §10.2, §0, §12′: the sl_7 ω_3 terms hold **only given self-dual simples (S)**; building
  its 1278 complement idempotents (degree-0 klrw products only) would remove that condition, exactly as for D_5 ω_5. Not done.
* **Part B (logs entered, no new mathematics).** §8.3: the D_5 ω_1 and sl_6 ω_2 fibre results, worded as R26b §7:
  **exactness is proved only at the 8 sampled non-support states (D_5 ω_1: 4, sl_6 ω_2: 4); at the 5 cup states the
  binomial pattern is only necessary; at the 3 sl_6 ω_2 cup states the negative control was not detected**; the sl_6 ω_3
  fibre check rerun in round 4 — **not obtained** (killed by the watchdog at 6 GB after 10 742 s, no state finished; not
  rerun with a larger limit, §8.3). §10.3: the D_6 ω_6 failure, facts only (no diagnosis, no new search); the list of
  the 38 leftover candidates is handed to front 29 (`29_missing_projectives.md`). Scripts: every reader of a stored
  complex accepts `X.json` or `X.json.gz` (`checks/26_jsonio.py`), so a fresh checkout works.
* **Reconciled with R26b's final report (19:20, committed `a8f87ba`; "Final repair list" R1–R8).** R1–R6, R8 and the
  optional point are the items above. **R7 (labels after the referee's complete recomputation)** applied in §0, §7.1′
  (Cor. 26.16), §7.3 (new row), §8.2, §9.1, §12′: for the seven stored complexes (`kosz26_A3_w2`, `kosz26L_D4_w1`,
  `kosz26_A4_w2`, `kosz26_D5_w1`, `kosz26_A5_w2`, `kosz26L_A5_w3`, `kosz26L_D5_w5`) "the stored file is the minimal resolution"
  is a theorem given Cor. 25.7, (F2), (F3) [lit] and **the correctness of klrw's products**; every other computation was
  reproduced independently and completely (combinatorics: R26; idempotents incl. all 117 + 76 complements, all arrows,
  `d² = 0` at all sources, `rank B_1⊗B_1→B_2` at all pairs, Koszul spaces: R26b) — per-case numbers from R26b §6(ii) in the
  §12′ table. Not fully re-checked: `kosz26_D4_w1.json` (older twin, static only), `kosz26p1_A5_w3.json` (R26's sample).
  **R3(a)** details: 38 candidates left, terms run aborted at `h = 5`, `f4_D6_w6` killed at 8 GB, **G3 refuted as
  sufficient for D_6 ω_6** (§10.3 (5), §10.0, the R26 notes' G3 line). **R3(b)** wording as above. **R3(c)** = E9 (applied).
  Nothing in the final report contradicts the round-4 edits made from the 17:00 list; no point declined.

## REVISION NOTES (after R26, the referee report `R26_referee.md` on §§0–6; fixer = round 3, 2026-11-30; changed text marked "[after R26]")

R26's verdict: no fatal error; every number of §§1–4 that R26 recomputed is right; the errors are in proofs of auxiliary
steps, in conventions and in status labels. All repairs are applied except one optional point (repair 10, reason below).
New check script of this round: `checks/26_r3checks.py` (log `26_logs/r3checks.log`, 40 s, 0.3 GB: all checks pass).
* **E1 (Remark (iii) of Thm 26.5 false).** Replaced by **Lemma 26.5′** (§1.3): the lexicographic normal form of a whole state
  is whole, with the same runs, the same gap weights and `P'_{lexnf(s)} ≅ P'_s` — R26's three-step proof, written out and
  checked; the false sentences are quoted and marked false, with R26's D_4 ω_1 counterexample. §1.5 (completeness of the
  enumeration) now cites Lemma 26.5′. Re-checked (`26_r3checks.py`): counterexample confirmed (`[q^0]G = 1` vs `6`, same
  class); on all whole states of D_4 ω_1 (2104), sl_6 ω_2 (47 932), D_5 ω_1 (47 932) every `lexnf(s)` is whole with the same
  runs (0 exceptions), `[q^0]G_{s,lexnf(s)} = 1` on 400 samples each, and the mixed classes are 49 / 436 / 374 (= R26).
* **E2 (sl_4 ω_2 exactness at the 2 support states).** §4 now says that the coinvariant criterion is only necessary there,
  quotes R26's counterexample to sufficiency, and adds **Lemma 26.R1** (= R26's Lemma R26.1, proof re-checked and written
  out) with R26's degree-wise check (`J = 16 ≥ Σa_i = 10`, both support states, logs re-read). §0, the §4 table, the §4
  comparison paragraph, §5 and §6 changed accordingly. The derived statement (both sl_4 ω_2 complexes are *the* minimal
  resolution) stands.
* **E3 (shift).** `Ag_s` is the bottom summand: `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s`. Definition of the balanced projective
  `P'_s := Ag_s⟨N_s⟩` added in §1.1 (with the `NH_2` computation `ψ·x_1ψ = ψ` and R26's klrw check); `G_st = dim_q Hom(P'_s,P'_t)
  = q^{N_t−N_s}dim_q g_sAg_t` in §0, Def. 26.1, Lemma 26.1 and its proof, Prop. 26.3 ("`k = 0`" for `P'`; `Ag_s ≅ Ag_t⟨N_t−N_s⟩`),
  Prop. 26.2's proof, Lemma 26.8, Lemma 26.11, §4 step 1, §5, §6, §7.1 (setting of Thm 26.12), Prop. 26.13(c), §8.3. No
  number changes (all computations used `P'`).
* **E4 (Lemma 26.4).** "non-zero iff `m ≤ 0`" → "iff `m ≤ 0` and `m` even", with a proof that the parity of `deg ψ_w` is
  constant on the bijections `s → t`. Re-checked (`26_r3checks.py`): R26's example (`m = −1`, `[q^0]G = 0`); 900 random pairs
  in D_4 ω_1, sl_6 ω_3, D_5 ω_5: parity constant, corrected criterion exact, 26 pairs with odd negative `m`.
* **E5 (P26.2).** Relabelled everywhere (§0, §3.0 heading and status paragraph, §3.2 table, §3.3 heading, §5, §6, §7.3):
  **"computed without the brane; equal to 21 §13 type by type" — an independent computation, not a certified prediction.**
  §3.0 now records that front 21's result was committed at **02:14:08** (`f601a50`, numbers in the commit message; verified
  with `git log`) and that 21 §0 in that commit carried "56 438 → 12 366", which this file says was read at 02:05; and that no
  26 script read 21's data before 02:28. The 02:27 text is kept below the new status paragraph.
* **E6 ((S)).** "(S) [lit]" removed everywhere (§1 preamble, Lemmas 26.7–26.9, §5, §6, §7.2, §7.3, §10.2): (S) is a
  **hypothesis**, **proved by Prop. 26.13** for every type that occurs in a family with explicit idempotents — all types of
  the five old cups, D_5 ω_1, sl_6 ω_2, D_6 ω_1 (all whole; every type occurs, checked in the terms files), sl_6 ω_3 and D_5 ω_5
  (explicit complements, §§8.2, 9) — and a hypothesis for sl_7 ω_3 and the threshold cases (complements without idempotents).
* **Repairs 7–9.** 7: linearity → 25 Cor. 25.7 in §3.1 Remark (ii) (with the connectivity (F4) that Lemma 24.3 needs), §4
  (two "given that the brane resolves `L`" passages), §5, §6 Open (6) (closed). 8: "sufficient in nine cases" → all states of
  the six scanned blocks and of D_5 ω_5, D_6 ω_1 (R26), all H_loc normal forms of sl_7 ω_3 (§0, Thm 26.5(b)). 9: Lemma 26.8's
  proof now says why `[P'_s]` is bar-invariant.
* **Repair 10 — declined in the suggested form.** R26 suggests citing Gordon–Green for "graded indecomposable ⇒
  indecomposable" in Prop. 26.2. Reason: the statement is not needed (types are graded indecomposables up to shift
  throughout), and Gordon–Green prove it for graded *Artin* algebras, which `A` is not. Added instead (§1.2): the direct
  argument when positivity holds (`End = κ ⊕ End_{>0}` has no non-trivial idempotents, graded or not).
* **Cosmetic points of R26 §4** applied: Thm 26.5 (b), (c) marked as observations; §3.0 heading on one line; "control" →
  "negative control" in §4; one sentence for the uniqueness of the double coset in Lemma 26.11; the E_7 ω_7 cost row now
  states the content `(2,3,4,6,5,4,3)` and corrects `≈ 3.6·10^{10}` to `3 583 180 800 ≈ 3.6·10^9` bijections per pair.
* **Gaps.** G1 (exactness of the large complexes): by Thm 26.12(d) (= R26 §3.4 items 1–4) exactness needs no direct check;
  the direct fibre checks (R24b Lemma R1) of round 3 are checks of the computation, §8.3 — at sampled non-support states they
  prove exactness there, at cup states the binomial pattern is only necessary (sufficient by Lemma R1(b) only once *all*
  non-support states are acyclic, which is not checked); R26's Lemma R26.1 route at the support states needs degree-wise
  complexes up to `J = 22` (D_5 ω_1, sl_6 ω_2) or `28` (sl_6 ω_3), estimated at ≥ 10^6-dimensional linear algebra per degree —
  not attempted. G2 ((S)): closed for sl_6 ω_3 and D_5 ω_5 by the explicit complements (Thm 26.12; §§8.2, 9); open for sl_7 ω_3
  and the thresholds (labelled). G3 (≤ 2-defect candidate set): observed in three cases, certified a posteriori by reaching
  Webster's count — label unchanged [after R26b, R3(a): **refuted as sufficient for D_6 ω_6**, §10.3]. G4 (script versions of the 02:26 run): recorded in §3.0 (never committed; reproduced by
  the later scripts and by R26). G5 (parameters): sl_6 ω_3 is now over the Laurent ring (§8.2, round 2); D_5 ω_5 too (§9).
* **What Cor. 25.7 makes unconditional** (§3.4, §7.3): the terms of every all-whole family — five old cups, D_5 ω_1,
  sl_6 ω_2 and **D_6 ω_1 (14 020): neither (S) nor a brane** — are theorems given the exact computation and (F2), (F3) [lit];
  sl_6 ω_3 (12 366) and D_5 ω_5 (20 108) likewise, via their explicit complement idempotents; sl_7 ω_3 (191 770) given (S).
* Not refereed by R26 (outside its scope): §§7–11 (round 2: Thm 26.12, Prop. 26.13, the threshold method).

## RESUME NOTES (keep up to date; saved after every finished result)

**Round 4 (2026-11-30, from 17:00, after the relaunch; new agent = fixer for `R26b_referee.md` + entering the logs):**
* 17:00 read README_FOR_PROVERS, RELAUNCH.md, `R26b_referee.md` in full (its repair list as it stood at 17:00; the referee
  is resuming its `R26b_full.py` recomputation in parallel), this file in full.
* 17:03 `ps`: no `26_` job; the referee's `R26b_full.py --products` (D_5 ω_5) had just started (allowed). **B3 started:**
  sl_6 ω_3 fibre check rerun, `python3 22_watch.py --mem-gb 6 --timeout 21600 --log 26_logs/fibre_A5_w3.log -- sage -python
  26_fibre.py A5_w3 26_data/kosz26L_A5_w3.json.gz --states cup+random:1 --ncup 1 --seed 1 --neg` (from `proofs/checks`); the
  killed run's log is kept as `26_logs/fibre_A5_w3_v2_killed_shutdown.log`.
* 17:15 `.gz` readers: new `checks/26_jsonio.py` (`load`: `X.json` ⟷ `X.json.gz` interchangeable; `dump`: gzip above 2 MB),
  used by `26_fibre.py`, `26_exactK.py`, `26_typesjson.py` (reads) and `26_koszul.py`, `26_koszul3.py` (writes). Tested on a
  simulated fresh checkout (only git-tracked data files, scratchpad): all stored complexes load; `26_typesjson.py D5_w1`
  reads `kosz26_D5_w1.json.gz`, 0 mismatches. The three local uncompressed copies are byte-identical to the committed `.gz`.
* 17:20 `checks/26_canon_fast.py`: options `--out PATH`, `--left PATH` (list the candidates still active at the end; the
  run's own bookkeeping). Validated on D_5 ω_5: output identical to the stored `canonfast_D5_w5.json.gz`, 0 left.
  ~~Queued after B3: the identical D_6 ω_6 completion with `--left`~~ — **handed to front 29 (`29_missing_projectives.md`)**
  on the coordinator's instruction (≈19:30): front 29 runs `python3 26_canon_fast.py D6_w6 --threads 2 --out PATH1 --left
  PATH2` (under the watchdog; `--out` = classes, not overwriting the stored file; `--left` = JSON of the leftover
  candidates with `[q^0]G_ss`, `d(s)` before/after, summand counts) and tabulates the 38 leftover candidates there.
  **`26_canon_fast.py` is not to be edited further by front 26** (the other agent runs it).
* 17:14 **Part A done** (all R26b repairs R1–R6 + the optional point + the sl_7 ω_3 label; REVISION NOTES (after R26b) at
  the top; new §7.1′ with Lemma 26.15 / Cor. 26.16). **B1 done** (§8.3 table for D_5 ω_1, sl_6 ω_2 + what it establishes).
  **B2 done** (§10.3; outcomes in §0, §1.4, §5, §10.0, §11, §12′; the leftover list handed to front 29). **B4 written**
  (§12′; one cell PENDING: sl_6 ω_3 fibre). Waiting for the B3 job.
* 19:20–19:35 **reconciled with R26b's final report** (committed `a8f87ba`; repair list R1–R8): R7 labels — the seven
  stored complexes fully recomputed by the referee, so they are theorems given [lit] and klrw's products (§0, §7.1′,
  §7.3, §8.2, §9.1, §12′ table); R3(a) — G3 refuted as sufficient for D_6 ω_6 (§10.3 (5), §10.0, R26 notes G3); R3(b) —
  §8.3, §0, §12′ worded as R26b §7 (exact only at the 8 sampled non-support states; cup states necessary only; control not
  detected at the 3 sl_6 ω_2 cup states); R3(c), R8 already applied. 19:20 the B3 job: 2 h 17 min, 5.63 GB, no state
  finished yet; if the watchdog kills it at 6 GB, record "not obtained" (coordinator), no rerun.
* **≈20:02 B3 ended: KILLED by the watchdog at 6.00 GB after 10 742 s (started 17:03), no state finished**
  (`26_logs/fibre_A5_w3.log`). Recorded as **not obtained** in §8.3, §0, §12′ and the REVISION NOTES; not rerun.
  **Round 4 finished: no job of mine is running.** (Front 29's `26_canon_fast.py D6_w6` run is theirs.) Not done here,
  by instruction: the D_6 ω_6 leftover list (front 29), any D_6 ω_6 diagnosis.

**Round 3 (2026-11-30, from 06:34; new agent = fixer for R26 + completion of round 2's runs):**
* 06:34 read README_FOR_PROVERS, this file in full, `R26_referee.md` in full, 25 §0.0. **Not opened** (on purpose, until the
  D_5 ω_5 numbers are recorded as final here): 23 §§ ≥ 23 and `23_data/thr_D5_w5*`.
* 06:34 `ps`: running `26_batch_koszul4.sh` (D_5 ω_5 part 1/6 since 06:24; part 0 done), waiting `26_batch_round2.sh`,
  `26_batch_d6terms.sh`. **06:38 the two waiting queues were stopped (nothing of theirs had started) and replaced by
  `checks/26_batch_round3.sh`** (same jobs, same order: types JSON D_5 ω_5 → D_6 ω_6 completion 8 GB → `26_f4.py D6_w6` →
  fibre D_5 ω_1, sl_6 ω_2, sl_6 ω_3 at 6 GB; the E_6 ω_1 / sl_8 ω_4 completions removed — they run only after D_6 ω_6, by hand)
  **and `checks/26_batch_d6terms2.sh`** (= old d6terms, but keyed to round3; light 1 GB while round3 lives, else 8 GB,
  checkpoint per level, resumes itself). Outputs `26_logs/batch_round3.out`, `batch_d6terms2.out`.
  If interrupted: `ps aux | grep 26_`; restart only what is missing (each step's log says whether it finished).
* 06:46 **Part A (R26 repairs) applied** — see REVISION NOTES; `checks/26_r3checks.py` (E1, E4 re-checked, all pass,
  `26_logs/r3checks.log`).
* **06:48 D_5 ω_5 numbers recorded as FINAL, before opening anything of front 23's D_5 ω_5 work:** 1630 types (1554 whole +
  76 complements), Ext polynomials type by type = `26_data/terms_D5_w5.json` (mtime 03:17:08, committed in `daf787d` 04:39,
  unchanged since; sha256 `6673a373…f0a7ce`), 33 distinct Ext polynomials, terms by `h` `1,26,109,211,496,773,1312,1567,2253,
  2103,2406,…,1` = 20108 (P26.3, recorded 03:19; reproduced by `26_thresh.py` 05:17 and by R26). At 06:47 `23_data/thr_D5_w5*`
  does **not exist**; of 23 §§ ≥ 23 I have seen only the section headings (`grep "^##"`: §23.1 D_6 ω_1, §23.3 E_6 ω_1).
* 07:22 D_5 ω_5 Koszul parts 1–3 done (52398 / 50772 / 51514 products; peaks 4.85 / 4.71 / 4.14 GB; ~18–21 min each);
  parts 4, 5 and the assembly follow in `26_batch_koszul4.sh`.
* **07:50 D_5 ω_5 complex DONE (§9.1):** 20 108 summands, 318 706 components, **`d² = 0` over the Laurent ring**, Koszul spaces
  = (26.6) for all `(T, h)`, rank `= [q^2]C′` everywhere, control at 48 targets; `26_data/kosz26L_D5_w5.json.gz`;
  `26_data/types_D5_w5.json` written (0 mismatches). My D_5 ω_5 numbers are final (as recorded at 06:48; the complex adds
  only the differential). 07:50 `26_canon_fast.py D6_w6` started by `26_batch_round3.sh` (8 GB).
* 07:51 **now opening front 23's D_5 ω_5 result for the first time** (`23_data/thr_D5_w5.json`, mtime 07:26; 23 §23.5).
* **07:53 HAND-BACK forced by the coordinator's harness while jobs run (not by choice).** Running/queued, all mine, one heavy
  job at a time: `26_batch_round3.sh` → `26_canon_fast.py D6_w6` (8 GB, started 07:50, log `26_logs/canonfast_D6_w6.log`) →
  `26_f4.py D6_w6` → fibre D_5 ω_1, sl_6 ω_2, sl_6 ω_3 (logs `26_logs/fibre_{D5_w1,A5_w2,A5_w3}.log`); `26_batch_d6terms2.sh`
  (D_6 ω_6 terms after the completion; 1 GB while round3 lives, else 8 GB; checkpoint
  `26_data/terms_D6_w6.json.gz.partial.gz`; manual resume command in the script header and above). **Next on resume:** enter
  the fibre results in §8.3 (caveat: at cup states the binomial pattern is only necessary, see REVISION NOTES G1), the D_6 ω_6
  completion count (P26.4: 10 184 complements predicted) and terms levels in a new §10.3, then a final §12′ Status at the end
  of the file; E_6 ω_1 / sl_8 ω_4 completions only after D_6 ω_6 (`python3 22_watch.py --mem-gb 8 --timeout 14400 --log
  26_logs/canonfast_E6_w1.log -- python3 26_canon_fast.py E6_w1 --threads 2`, likewise `A7_w4`).
* 07:52 §9.2 written (`checks/26_cmp23.py`, `26_logs/cmp23_D5_w5.log`): 23 is partial (1479/1630 components, IP for 1354);
  Ext multisets **equal for `dim K ≤ 5`** (1075 components/types), 23's `dim K = 6–8` part a sub-multiset of mine, 0 conflicts.

**Round 2 (2026-11-30, from 04:45; new material only in §§7 ff.; §§0–6 are left as they were for the referee):**
* 04:45 read README_FOR_PROVERS, 26 §§0–6, 25 §0, §2.6–2.7, R25 §§0–1, 3.7, 6, 8, R24b §2.3 (Lemma R1, fibre criterion),
  21 §4.4 (Lemma 4.4). Not read (on purpose, Task 3): front 23's §§ ≥ 23 and `23_data/thr_*`.
* 04:53 `checks/26_koszul4.py` (Laurent version of 26_koszul3: complements and `NH_3` over `ℚ[params^{±1}]`, potential,
  `d²` over the Laurent ring) validated on D_4 ω_1 (554 summands, 3888 components, `d² = 0` Laurent, control fires; logs
  `26_logs/koszul4_D4_w1_*.log`). 04:56 batch `checks/26_batch_koszul4.sh` started: sl_6 ω_3 (3 parts + assembly), then
  D_5 ω_5 (6 parts + assembly; 1630 types, 21354 arrows, 306628 2-paths, 315 types with an `NH_3` run, all `c_T = 1`).
  Output `26_data/kosz26L_CASE.json.gz`. If interrupted: check `ps`, rerun the missing parts (part files in the
  scratchpad `koszul4_parts/`), then `--assemble M`.
* 05:00 §7 written (Theorem 26.12: brane-free complex = minimal resolution, exact hypotheses (F1)–(F6); Prop. 26.13:
  `L^⊛ ≅ L`, types `⋆`-fixed, palindromic Ext type by type; label table §7.3). (F4) computed: `26_logs/connect.log`.
* 05:05–05:18 C kernel `checks/26_pairs.c` + `checks/26_kern.py` (exact series of Lemma 26.1 by DP over used-label masks,
  edge lower bound; selftest = 26_terms.Pairing on 2000 pairs, `26_logs/kern_selftest_D5_w5.log`); `checks/26_canon_fast.py`
  (Algorithm 26.9′ with the kernel): reproduces round 1's complements **identically** for D_5 ω_5 (76), sl_6 ω_3 (117),
  sl_7 ω_3 (1278, 28 s instead of 437 s); `checks/26_thresh.py` (terms level by level, no Cartan matrix stored) reproduces
  `terms_{D5_w5,A5_w3}.json` type by type (1630/1630, 1120/1120; logs `26_logs/thresh_*_validate.log`).
* **05:20 PREDICTIONS P26.4 recorded (§10.0).** 05:19 `26_canon_fast.py D6_w6` running (1 GB cap).
* 05:30 **sl_7 ω_3 terms (new): 191 770 summands** (§10.2, `26_data/terms_A6_w3.json`); P26.4 holds for sl_7 ω_3.
  (F1) to degree 1 and (F4) for D_5 ω_5 and sl_7 ω_3 by the kernel (`checks/26_f4.py`, logs `26_logs/f4_*.log`).
* 05:31 §8.1: sl_6 ω_3 per envelope against front 21 (`checks/26_envcompare.py`): all 8612 (type, envelope) pairs agree.
* 05:27 fibre-criterion checker `checks/26_fibre.py` (R24b Lemma R1) validated on D_4 ω_1 (2 cup + 6 random states, control
  fires; `26_logs/fibre_D4_w1*.log`); queue `checks/26_batch_fibre.sh` waits for the Koszul batch, then D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3 (+ controls). `checks/26_typesjson.py` writes `26_data/types_CASE.json` (for front 23) — run it for D5_w5 after
  the D_5 ω_5 complex exists.
* 05:47 running/queued (all under the watchdog): `26_batch_koszul4.sh` (heavy; sl_6 ω_3 part 2, then assembly, then D_5 ω_5
  6 parts + assembly); `26_canon_fast.py D6_w6` (1 GB) → `26_batch_d6.sh` (then `26_f4.py D6_w6`, then `26_thresh.py D6_w6
  --hmax 16`, checkpoint `26_data/terms_D6_w6.json.gz.partial.gz` after every level); `26_batch_canon2.sh` (E_6 ω_1, then
  sl_8 ω_4 completions after D_6's); `26_batch_fibre.sh` (D_5 ω_1, sl_6 ω_2 now at 1 GB; sl_6 ω_3 after the Koszul batch).
  Fibre runs evaluate the negative control in the same run (`--neg`).
* 05:58 **resumed on the coordinator's request** (the hand-back at 05:52 was premature). sl_6 ω_3 Laurent complex done:
  **`d² = 0` over the Laurent ring** (§8.2). The C kernel's source of record is now `checks/26_pairs_c_source.txt` (the
  repository ignores `*.c`; `26_kern.lib()` copies it to the scratchpad and compiles it with `/usr/bin/clang -O3 -shared -fPIC`).
  Memory rule: the 1 GB-capped D_6 ω_6 / E_6 ω_1 completions and the fibre runs (killed at 1 GB: `…_v1_killed_mem.log`) were
  stopped; **all heavy jobs now run one at a time in `checks/26_batch_round2.sh`** (after the Koszul batch: types JSON for
  D_5 ω_5; D_6 ω_6 completion `--mem-gb 8`; `26_f4.py D6_w6`; fibre D_5 ω_1, sl_6 ω_2, sl_6 ω_3 at 6 GB with in-run controls;
  E_6 ω_1 and sl_8 ω_4 completions at 8 GB). **D_6 ω_6 terms: `checks/26_batch_d6terms.sh`** (waits for the completion; light
  1 GB job while the main queue lives, otherwise 8 GB; checkpoint after every level; resumes itself). **Manual resume command:**
  `cd proofs/checks; python3 22_watch.py --mem-gb 8 --timeout 172800 --log 26_logs/thresh_D6_w6.log -- python3 26_thresh.py
  D6_w6 --hmax 16 --types canonfast --threads 3 --out 26_data/terms_D6_w6.json.gz --resume` (alone; checkpoint
  `26_data/terms_D6_w6.json.gz.partial.gz`).
* 06:25 D_5 ω_5 part 0/6 done (21354 arrows, 51438 products, 1794 s; `26_logs/koszul4_D5_w5_part0.log`); parts 1–5 (reusing
  part 0's arrows) and the assembly follow in `26_batch_koszul4.sh`.
* 05:52 (superseded) HANDED BACK while jobs run (results not yet entered in §§8.2, 8.3, 9, 10.3–10.5; §11 construction/costs and §12
  Status not yet written).** sl_6 ω_3 Laurent assembly: 13772 arrows, 180352 2-paths, rank = `[q^2]C′` everywhere, Koszul
  spaces = (26.6) (12366), potential with all arrows on the lattice; `d²` over the Laurent ring was running
  (`26_logs/koszul4_A5_w3_assemble.log`). D_6 ω_6 completion: three runs killed at the 1 GB cap (logs `…_v1/v2/v3/v4_killed_mem`;
  summand search done in run v4: 86.9 M exact tests, 2.9 M non-zero, 221 362 candidates unexplained by whole classes); run v5 with
  smaller blocks and RSS logging restarted 05:51 (`26_logs/canonfast_D6_w6.log`); if killed again, run it as the single heavy
  job with `--mem-gb 4` after the Koszul batch. Next on resume: read the logs named above, fill §§8.2, 8.3, 9 (run
  `26_typesjson.py D5_w5` after `kosz26L_D5_w5.json.gz` exists), 10.3 (D_6 ω_6: `26_logs/f4_D6_w6.log`, `thresh_D6_w6.log`,
  checkpoint `26_data/terms_D6_w6.json.gz.partial.gz`; check with `26_termscheck.py` and `26_schubert.py D6_w6 FILE`), E_6/sl_8
  completions (`26_logs/canonfast_{E6_w1,A7_w4}.log`), then §11 and §12.

* 2026-11-30 02:05, start (front 26, new agent). Read: README_FOR_PROVERS; 23 §§0, 2, 10, 18–19 and the resume notes;
  21 §§0, 1, 4 (Lemma 4.4), 12 (positivity, Lemma 12.1); 24 §0, §3.1 (Theorem 24.2, Lemma 24.3). **Not read** (on purpose,
  until the sl_6 ω_3 prediction of §3 is recorded): 21 §13 and its Status section, `21_data/r8_*`, `21_logs/r8_*`.
* Scripts `checks/26_*.py`, data `checks/26_data/`, logs `checks/26_logs/`.
* 02:05–02:08 `checks/26_whole.py` (pure python3 + numpy): the combinatorial criterion `[q^0]G_ss = 1` (§1) reproduces
  round 5's whole + divided-whole states **exactly** in all five cups (132, 2104, 2104, 47932, 47932 states), and the
  isomorphism test `[q^0]G_ss' ≠ 0` reproduces round 5's typing exactly (34, 124, 143, 561, 449 classes; commutation
  classes per type as in round 5). No run on any unreached case yet.
* **02:09 PREDICTIONS P26.1 recorded (§1.6) before any computation on the unreached cases.**
* 02:15–02:20 Task 2 machinery `checks/26_terms.py`: formula (26.6) `E_U(t) = [C'(−t)^{-1}]_{U,cover}` from the
  combinatorial Cartan matrix of whole states reproduces **all Ext polynomials type by type** in the five cups (34, 124,
  143, 561, 449 types; 100, 554, 692, 4273, 2854 summands; logs `26_logs/terms_CASE.log`); controls fire.
* 02:11 **sl_6 ω_3: P26.1 FAILS** — 831600 block states, 96484 whole states (runs up to length 3), 1251 commutation
  classes, **1003 isomorphism classes, not 1120** (log `checks/26_logs/whole_A5_w3.log`, rerun with stored members
  `…_rerun.log`; data `checks/26_data/whole_A5_w3.json`). So (W) fails for 117 simples of the block. Plan: complete the
  basis by the bar-invariant almost-orthonormal (Lusztig-type) characterisation of the indecomposable classes, purely from
  the combinatorial Gram matrix (§1.7), validated by dropping known whole types in the five cups.
* 02:22 `checks/26_canon.py A5_w3`: **exactly 117 further classes found** (states with two degree-0 summands, one of
  them new), total **1120 = the number of simples** (log `26_logs/canon_A5_w3_v1.log`, data `26_data/canon_A5_w3.json`).
  Validation on sl_6 ω_2: nothing new with all 561 known; with 40 whole classes dropped, 27 rediscovered, each equal to one
  dropped class (the other 13 occur in no two-summand state).
* 02:26 Task 2 for sl_6 ω_3 (`26_terms.py A5_w3`): 12366 summands, prediction P26.2 recorded 02:27 (§3.0) before reading
  front 21's round 8. 02:28 read 21 §13 + `21_data/r8_types_A5_w3.json`: **P26.2 confirmed** — totals by `h` identical;
  `checks/26_compare_r8.py`: **all 1120 types matched by their full vertex footprints, all 1120 Ext polynomials equal**,
  the 117 non-monomial classes among them (log `26_logs/compare_r8_A5_w3.log`).
* 02:35 the local criterion H_loc (Theorem 26.5: consecutive runs `c^(a) u c^(b)` need `⟨wt(u), α_c^∨⟩ ≥ a+b`)
  is **equivalent to wholeness on all 1.6 M states of the six blocks** (necessity proved; sufficiency computed).
* 02:36–02:45 `checks/26_dfs.py` (normal forms + H_loc, seconds even for the threshold cases) and
  `checks/26_isocount.py` (iso classes at scale: invariant buckets + exact test), both validated on the six blocks
  (identical classes). Whole-state classes: D_6 ω_1 **1624 = 1624**; D_5 ω_5 1554 (of 1630); sl_7 ω_3 6636 (of 7914);
  D_6 ω_6 23256 (of 32948); sl_8 ω_4 65016 (of 97301). E_6 ω_1 running (02:46).
* 02:50 **Correction:** sampling (`26_hloc.py sample`, log `26_logs/hloc_samples.log`) shows H_loc is **not sufficient** in the
  threshold cases (non-whole H_loc normal forms: D_6 ω_6 7/400, E_6 10/400, sl_8 ω_4 1/400; the violating double cosets
  exchange two groups of strands of equal content). Theorem 26.5(b) withdrawn (§1.3); every count now uses the exact
  filter (Lemma 26.4 over all self-bijections) on every normal form; the H_loc-only logs are kept in
  `26_logs/old_hloc_only/` (superseded). Recounts: D_5 ω_5, D_6 ω_1, sl_7 ω_3 unchanged (all their H_loc forms are whole);
  D_6 ω_6 22764 (45001 of 46027 forms whole); sl_8 ω_4, E_6 ω_1 recount running (03:05).
* 02:52–03:01 Task 3: `checks/26_koszul.py` (Koszul complex from whole states; arrows = `[q^1]C'`) validated on sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2 (arrows 180/948/1126 one-dimensional, `rank B_1⊗B_1→B_2 = [q^2]C'` everywhere, Koszul spaces = Ext of
  (26.6), d² = 0 at parameters 1; over the Laurent ring only for D_4 ω_1, see §4); `checks/26_exactK.py` (copy of 23_exactK,
  generalised): sl_4 ω_2 complex exact at all 180 states, `H_0 = L`; control fires. Memory fix: klrw's
  `braids_by_states` caches all braids with a given left state (1.8 M for 10 strands); replaced by braids built from the
  bijections with klrw's canonical reduced word (`canon_word`, equal on 200 random D_4 pairs): D_4 run 99 s / 3.2 GB → 21 s /
  0.45 GB. D_5 ω_1 run started 03:02 (`26_logs/koszul_D5_w1_fast.log`).
* 03:05 **D_5 ω_1: explicit brane-free complex, 2854 summands, 27217 components, d² = 0 over the Laurent ring** (210 s, 2.2 GB);
  `Σ dim B_2 = 23152` = F21c's brane value. Exactness run on 6 states stopped at 03:12 (overlap with a second heavy job; log
  `26_logs/exactK_D5_w1_r4_stopped_overlap.log`), to be rerun alone.
* 03:10 the Laurent lift needs the right `Q` (arrows into the cover are not congruent mod the parameter lattice): fixed, all
  four validation cases now `d² = 0` over the Laurent ring.
* 03:16 D_5 ω_5 completion: **+76 → 1630** (`26_logs/canon_D5_w5.log`). 03:16–03:18 Task 2 for D_5 ω_5 and D_6 ω_1;
  **P26.3 recorded 03:19** (§3.4): 20108 and 14020 summands; D_6 ω_1 equals 23's geometric model as a multiset (observed).
* 03:18–03:23 sl_6 ω_2 brane-free complex: 4273 summands, 43054 components, d² = 0 over the Laurent ring; `Σ dim B_2 = 31409`
  = F21c. sl_8 ω_4 recount: 120265 of 120683 forms whole, **64598 classes** (of 97301).
* 03:23 `checks/26_koszul3.py A5_w3` (parameters 1; complements as idempotents `g_s − Σ ε_T`): 117 complement idempotents
  built and checked (idempotent, orthogonal; `a·b ∈ κ g_T`), 147 whole types with an `NH_3` run; all 13772 arrows found.
  First run killed by the watchdog at 6.0 GB during the products (`26_logs/koszul3_A5_w3_killed_mem.log`), second stopped
  by me at 5.0 GB (`…_v2_stopped_mem.log`: klrw's cached methods grow ~30 KB per product); third run with cache clearing
  from 03:43 (`…_v3.log`).
* 03:30–03:45 E_6 ω_1 recount: 89314 of 91007 forms whole, **40051 classes** (of 50604). `checks/26_canon_dfs.py`
  (Algorithm 26.9′: completion without scanning the block — candidates from a DFS allowing ≤ 2 H_loc pairs missed by one):
  sl_6 ω_3 **+117 → 1120**, D_5 ω_5 **+76 → 1630** (logs `26_logs/canondfs_*_v2.log`); sl_7 ω_3 running (first version too
  slow, stopped: `canondfs_A6_w3_stopped_slow.log`).
* 03:50–04:06 runs stopped or killed and replaced (all logs kept): `canondfs_A6_w3_v2_killed_mem.log` (3 GB, unchunked
  series), `…_v3_stopped_slow.log` (6 s per new class); current `canondfs_A6_w3_v4.log` (invariant-filtered pairings).
  sl_6 ω_3 complex: memory grows ~35 KB per klrw product even with cache clearing (`koszul3_A5_w3_v3/v4_stopped_mem.log`);
  now run in 3 parts (`--part k 3`, products pickled in the scratchpad) + `--assemble 3` (no klrw product), validated on
  D_4 ω_1 (identical numbers).
* 04:14 **sl_7 ω_3 completion: 6636 + 1278 = 7914** (no block scan; `canondfs_A6_w3_v4.log`).
* 04:38 **sl_6 ω_3 brane-free complex done** (3 parts, 11–12 min and ≤ 3.9 GB each, + assembly 53 s; logs
  `26_logs/koszul3_A5_w3_part{0,1,2}.log`, `…_assemble.log`; data `26_data/kosz26p1_A5_w3.json`, parameters 1): 12366
  summands, 170887 components, d² = 0, Koszul spaces = Ext of (26.6), `rank = [q^2]C'` everywhere (`Σ dim B_2 = 89202`, 180352
  2-paths = front 21 §13.6). `26_data/kosz26p1_D4_w1.json` is the D_4 ω_1 validation output of the split mode.
* **State at hand-back (04:40): no process of mine running.** If resumed: Task 2 for sl_7 ω_3 (chunked column of `C'^{−1}`);
  exactness at sampled states of the D_5 ω_1 / sl_6 ω_2 / sl_6 ω_3 complexes (26_exactK, alone; > 9 min per state for
  D_5, and colours of multiplicity 3 need a Sym_3-coinvariant reduction); a correct local wholeness criterion; E_7. Numerical Koszulity (§3.5): all five cups pass; totals 1668 / 38450 / 47972 = 23 §5.1.

## 0. Summary

* **[after 30 / R30] What front 30 changes here (details in the note at the head of §12′).** (1) **(S) is no longer a
  hypothesis** [after R30b, N1: in 24 §3.1's form, `L_T^⊛ ≅ L_T⟨k_T⟩`, with `k_T = 0` in the self-dual normalisation; the
  form "graded characters palindromic in Webster's normalisation" of §1 below is **not** proved and not needed (R30's E2
  caveat, 30 Cor. 30.10(a))]: 30 Cor. 30.8(b) — every simple of the block, as the head of its `⊛`-self-dual projective cover in degree 0,
  is `⊛`-self-dual — and 30 Thm 30.1(d′) — every indecomposable has a unique self-dual shift, and these are positive,
  `Hom(P′,P″) ∈ δ + qℕ[[q]]` — hold for every minuscule pair over any field of characteristic 0 at any non-zero parameters,
  modulo 30's literature, **without** Webster's Thm 7.4 (30 §5.3; refereed in R30). So Lemmas 26.7, 26.8 and Algorithms
  26.9/26.9′ are proved without the hypothesis (S). (2) Hence **the sl_7 ω_3 terms (7914 types, 191 770 summands, the table
  by `h` in §10.2) are no longer "given (S)"**: they are a theorem given 26's exact computations for sl_7 ω_3 (candidate
  enumeration, the completion of Algorithm 26.9′ reaching 7914 = Webster's count, the Cartan data, the Ext levels
  `h ≤ 13`), the palindromic completion above `h = 13` being 30 Cor. 30.10(d); these computations have still **not been
  reproduced independently**. (3) **(F4) is no longer needed for Theorem 26.12(b)** for 26's families (all in the
  self-dual normalisation): linearity in that normalisation is 30 Cor. 30.10(b) (positivity Cor. 30.8(a) + 25 Cor. 25.7 (CY)
  + 24 Prop. 24.19's argument; no Lemma 24.3, no (F4)).
* **[Round 4, after R26b — current status; the full table is §12′ at the end of the file.]** (1) **Theorem 26.12** (the
  brane-free Koszul complex is the minimal resolution) is a theorem after R26b's repairs, **modulo Cor. 25.7 and Webster's
  positivity (24 Thm 24.2) — positivity *is* used (in (b)), contrary to a sentence of round 2 — and (F2), (F3) [lit]**;
  with Lemma 26.15 / Cor. 26.16 (§7.1′) each stored Laurent complex is the minimal resolution **at every non-zero
  parameter point of every field of characteristic 0**. Explicit complexes: sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1,
  sl_6 ω_2, sl_6 ω_3, D_5 ω_5 — for all seven, a theorem given [lit] and **the correctness of klrw's products**; every
  other computation was reproduced independently and completely (combinatorics: R26; idempotents, all arrows, `d²` at
  all sources, ranks of `B_1⊗B_1→B_2`, Koszul spaces: R26b's final report). (2) **sl_7 ω_3 terms (191 770): only given (S)**; building its
  1278 complement idempotents would remove (S). (3) **D_6 ω_6: FAILED — Algorithm 26.9′ stalls at 32 788 of 32 948 types
  (160 missing); P26.4 failed there; no D_6 ω_6 terms or complex exist** (§10.3). (4) Fibre checks (checks of the
  computation, not of the theory): exactness is proved only at the 8 sampled non-support states (D_5 ω_1: 4, sl_6 ω_2: 4);
  at the 5 cup states the binomial pattern is only necessary, and at the 3 sl_6 ω_2 cup states the negative control was
  not detected; **sl_6 ω_3: not obtained** (the run was killed by the watchdog at 6 GB after 3 h, no state finished; §8.3).
* **Criterion (proved).** With `G_st(q) = dim_q Hom(P'_s, P'_t) = q^{N_t−N_s} dim_q g_sAg_t`, `P'_s := Ag_s⟨N_s⟩` [after R26, E3],
  computed from the basis theorem (Lemma 26.1: a sum over
  colour-preserving bijections, divided by `(1−q²)^n` and the run factorials), a state `s` is whole iff `[q^0]G_ss = 1`, iff
  every non-identity double coset of self-bijections (modulo the run groups) has `δ = deg ψ_d − 2N_s + 2N_d > 0`
  (Prop. 26.2; "⇒" uses Webster's positivity). Two whole states give isomorphic balanced projectives `P'_s ≅ P'_t` iff
  `[q^0]G_st ≠ 0`, and then without shift (Prop. 26.3; i.e. `Ag_s ≅ Ag_t⟨N_t − N_s⟩`). Necessary local condition (proved):
  consecutive runs `c^(a) u c^(b)` need `⟨wt(u), α_c^∨⟩ ≥ a + b`; it is also sufficient (computed) on all states of the six
  scanned blocks and — R26 — of D_5 ω_5 and D_6 ω_1, and on all H_loc normal forms of sl_7 ω_3 [after R26, repair 8], but not
  in D_6 ω_6, E_6 ω_1, sl_8 ω_4.
* **(W) fails beyond multiplicity two.** Whole-state classes / simples: 34/34, 124/124, 143/143, 561/561, 449/449,
  **D_6 ω_1 1624/1624**, sl_6 ω_3 1003/1120, D_5 ω_5 1554/1630, sl_7 ω_3 6636/7914, D_6 ω_6 22764/32948, sl_8 ω_4 64598/97301,
  E_6 ω_1 40051/50604. The missing types are **complements** `g_s − Σ ε_T` in states `s` that miss the local condition by one
  (non-monomial canonical basis elements); they are found from the Gram matrix alone (Algorithm 26.9: bar-invariance +
  almost-orthonormality): sl_6 ω_3 1003 + 117 = 1120, D_5 ω_5 1554 + 76 = 1630, **sl_7 ω_3 6636 + 1278 = 7914** (the last
  without scanning its 3·10^8-state block) — every simple of the block is reached in all three.
* **Terms (Task 2).** `E_U(t) = [C'(−t)^{−1}]_{U,cover}` given linearity (Lemma 26.6; linearity is now 25 Cor. 25.7, so
  (26.6) is a theorem for every family satisfying §7.1's (F1)–(F4)); reproduces all five known cups type by
  type; **sl_6 ω_3 computed without the brane (02:26: 1120 types, 12366 summands, by `h` 1,21,62,…) and equal to front 21's
  brane computation (21 §13) type by type** — an independent computation, *not* a certified prediction [after R26, E5:
  front 21's totals were in the repository from 02:14, §3.0]; predictions (P26.3, 03:19) for D_5 ω_5 (20108) and D_6 ω_1
  (14020, = 23's geometric model) — [after R26] now theorems given the exact computation (Thm 26.12 with Cor. 25.7; D_6 ω_1
  uses neither (S) nor a brane, D_5 ω_5 its explicit complement idempotents, §3.4).
* **Differential (Task 3).** The Koszul complex from whole states (arrows = `[q^1]C'`, exact products in `B_2`): validated on
  sl_4 ω_2, D_4 ω_1, sl_5 ω_2; **new explicit complexes over `A` for D_5 ω_1 (2854 summands) and sl_6 ω_2 (4273)**, `d² = 0` over
  the Laurent ring; **and for sl_6 ω_3 (12366 summands, 170887 components)**, the first with complement idempotents
  `g_s − Σ ε_T` (117 types) and `NH_3` divided powers (147 types), `d² = 0` at parameters 1 (round 2: over the Laurent ring,
  §8.2), Koszul spaces = (26.6),
  `B_2 = B_1·B_1` everywhere. Numerical Koszulity (all columns of `C'(−t)^{−1}` in `ℕ[t]`) holds in all six cases tested.
  [after R26, E2] Direct exactness: sl_4 ω_2 at all 180 states, `H_0 = L` — at the 178 states outside `supp L` by the
  coinvariant criterion, at the 2 support states by R26's Lemma R26.1 (= Lemma 26.R1, §4) with R26's degree-wise check.
* **Threshold cases.** Whole-state enumeration and classification reach sl_8 ω_4, E_6 ω_1, D_6 ω_6 in minutes; the
  completion, the Cartan matrix (`10^9–10^10` pairs) and the products (`~10^7` at 18 strands) do not yet (§5).
  [after R26b, round 4: the completion **was** run for D_6 ω_6 in round 3 and **failed to find every type** (32 788 of
  32 948; §10.3); E_6 ω_1, sl_8 ω_4 completions not run.]

## 1. Whole states (Task 1)

Setting and conventions: 21 §1, §12.0 (left modules `P_s = Ae_s`, components act by right multiplication; `P⟨k⟩` has its
generator in degree `k`; `Hom(P⟨k⟩, P'⟨k'⟩)_d = (gAg')_{d+k−k'}`); `A` the deformed KLRW algebra of the cup at generic
parameters (a field `κ` of characteristic 0, non-zero parameters), which is the standard non-cyclotomic KLRW algebra
`T̃ ⊗ κ` up to rescaling (21 Remark 1.2). States `s` = words in black letters `c` (colours, content `ω + ω*` in simple roots)
and the two red letters `W_k`, `W_{k*}` (left one first). Crossing degrees `d(x, y)` as in README / `F21c_positivity.Block`:
`−2` (equal black colours), `1` (adjacent black colours, or `W_k` with black `k`), `0` otherwise. `n` = number of black strands.
Standing facts used: (F1) basis theorem; positivity (Webster, 24 Thm 24.2: the basic algebra regraded by suitable
offsets is non-negatively graded with semisimple degree-0 part); (S) self-dual simples (graded characters palindromic in
Webster's normalisation). **[after R26, E6] (S) is not from the literature:** it is a **hypothesis** (24 §3.1 "[expected, not
proved here]"), computed for sl_4 ω_2, D_4 ω_1, sl_5 ω_2 at all states (24 §3.1) and at the vertex states of the brane cups
(21 §§12–13); and it is **proved** by Prop. 26.13 (§7.2) for every type of a family with explicit idempotents (whole types,
explicit complements) that occurs in the resolution — in particular for all types of the five old cups, D_5 ω_1, sl_6 ω_2,
D_6 ω_1, sl_6 ω_3 and D_5 ω_5 (§12). Where a statement below says "given (S)", (S) is a hypothesis unless one of these
cases applies.

### 1.1 Runs, divided powers, the series `G`

**Definition 26.1.** A *run* of a state `s` is a maximal block `c^k` of equal adjacent black letters (reds break runs);
`N_s = Σ_runs k(k−1)/2`, `R_s(u) = Π_runs [k]!_u` with `[k]!_u = Π_{j≤k}(1−u^j)/(1−u)`, `F_s(q) = q^{−N_s}R_s(q²) = Π_runs [k]!`
(balanced quantum factorials). `g_s = Π_runs e_{c,k}`, `e_{c,k}` the divided-power idempotent of the nil-Hecke algebra `NH_k`
of the run (for `k = 2`: `r_c^{−1}x_iψ_i`, 23 §18.2), a degree-0 idempotent with `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s` [after R26, E3;
was `Ag_s ⊗ F_s`, see the correction below] (standard: after the
rescaling `ψ_{cc} ↦ ψ_{cc}/r_c` the run carries the ordinary nil-Hecke algebra, `NH_k ≅ Mat_{[k]!}(Sym_k)`, Khovanov–Lauda
2009 §2.2) [lit]. `s` is **whole** if `Ag_s` is indecomposable. (For runs of length ≤ 2 this is round 5's "whole or
divided-whole", Definition 18.1, by Krull–Schmidt.)
**[after R26, E3] Correction of the shift.** `Ae_s ≅ Ag_s ⊗ F_s` is false as a graded statement when `N_s ≠ 0`: `Ag_s` is the
*bottom* summand. For `k = 2` (rescaled, `g = x_1ψ`): `ψg = ψx_1ψ = ψ` (from `ψx_1 = x_2ψ + 1`), so `NH_2g` contains `ψ` in degree
`−2`, while `NH_2(1−g)` starts in degree 0; hence `NH_2 = NH_2g ⊕ NH_2g⟨2⟩`, and in general (the same for `r^{−3}x^δψ_{w_0}`)
`Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s`. **Definition.** The *balanced projective* of `s` is `P'_s := Ag_s⟨N_s⟩`; then `Ae_s ≅ P'_s ⊗ F_s` with
`F_s` palindromic, and `Hom(P'_s, P'_t)_d = (g_sAg_t)_{d+N_s−N_t}`. Everything in §§1–3 is a statement about `G_st` and holds for
`P'` (and §4 uses exactly these offsets, `o_T = N_{s_T}`, arrows in element degree `1 + o_T − o_U`), so no number changes; the
statements below are corrected to `P'`. Checked in klrw by R26 (`R26_klrwdim.py`; logs `R26_logs/klrwdim_{A3_w2,D4_w1}.log`):
for all pairs of Foata representatives of whole states of sl_4 ω_2 (1156) and D_4 ω_1 (18496), `dim(g_sAg_t)_e =
[q^{e−N_s+N_t}]G_st` with 0 mismatches, against 1416 / 12353 mismatches for the literal `dim(g_sAg_t)_e = [q^e]G_st`.

**Lemma 26.1 [proved].** `G_{st}(q) := dim_q Hom(P'_s, P'_t) = q^{N_t−N_s} dim_q g_sAg_t = q^{N_s+N_t} (Σ_{w: s→t} q^{deg ψ_w}) /
((1−q²)^n R_s(q²) R_t(q²))` [after R26, E3: was "`dim_q g_sAg_t`"], the sum over
the colour-preserving bijections (reds in order), `deg ψ_w = Σ_{pairs inverted by w} d(x, y)`. In particular `G_{st} = G_{ts}`.
*Proof.* (F1): `dim_q e_sAe_t = Σ_w q^{deg ψ_w}/(1−q²)^n`; `e_sAe_t ≅ Hom(P'_s ⊗ F_s, P'_t ⊗ F_t)` has graded dimension
`F_s(q^{−1})F_t(q)G_{st}`, and `F` is palindromic. `w ↦ w^{−1}` preserves the set of inverted pairs. ∎

**Lemma 26.2 (double cosets) [proved].** Let `S_s`, `S_t` be the run groups (products of symmetric groups on the runs). Every
`S_t × S_s` double coset `D` of bijections `s → t` has a unique *run-minimal* element `d` (order-preserving inside every
source run and inside every target run), and with `m_{RR'}` = number of strands of the source run `R` sent into the target
run `R'`, `N_d = Σ C(m_{RR'}, 2)`, `R_d = Π [m_{RR'}]!_u`:
`G_{st} = Σ_D q^{δ(D)} H_D(q)`, `δ(D) = deg ψ_d − N_s − N_t + 2N_d`, `H_D = 1/((1−q²)^n R_d(q²))` (the Hilbert series of the
`S_d`-invariant polynomials: non-negative, constant term 1, positive in every even degree). Moreover
`min_D δ(D) = min_w (deg ψ_w + N_s + N_t)`.
*Proof.* Identify bijections with elements of `Π_c S_{n_c}` via the labels "i-th strand of colour c". Standard parabolic
double-coset theory (e.g. Bourbaki, Lie IV §1 Ex. 3; Geck–Pfeiffer 2.1.7): `w = x d y` uniquely with `x ∈ S_t`, `y` a minimal
coset representative of `(S_t^d ∩ S_s)\S_s` (`S_d := S_t^d ∩ S_s`), and lengths add; for a reduced product the inversion set
is `Inv(y) ⊔ y^{−1}Inv(d) ⊔ (dy)^{−1}Inv(x)`. Pairs in `Inv(y)` lie in one source run, pairs in `(dy)^{−1}Inv(x)` go into one
target run (both: equal colours, weight −2), and `y` preserves colours, so `deg ψ_w = deg ψ_d − 2ℓ(x) − 2ℓ(y)`. Summing,
`Σ_{x∈S_t} q^{−2ℓ(x)} = q^{−2N_t}R_t(q²)` and `Σ_y q^{−2ℓ(y)} = q^{−2N_s+2N_d}R_s(q²)/R_d(q²)`; insert in Lemma 26.1. For the last
statement: `deg ψ_w + N_s + N_t = δ(D) + 2(N_t − ℓ(x)) + 2(N_s − N_d − ℓ(y)) ≥ δ(D)`, with equality for the longest `x`, `y`. ∎

**Lemma 26.4 [proved; second clause corrected after R26, E4].** `[q^0]G_{st} = Σ_{D: δ(D) ≤ 0}[q^{−δ(D)}]H_D`. The parity of
`deg ψ_w` is the same for all bijections `w: s → t`, and `δ(D) ≡ deg ψ_d + N_s + N_t (mod 2)`; so `[q^0]G_st` is non-zero iff
`m := min_w(deg ψ_w + N_s + N_t) ≤ 0` **and `m` is even** (was: "iff `m ≤ 0`", false for odd `m`; R26's example in D_4 ω_1:
`s = 3 W1 4 2 2 W1 1 1`, `t = 3 4 2 W1 2 1 W1 1`, `m = −1`, `[q^0]G_st = 0`; 1412 such pairs among 90 000 random pairs,
`R26_logs/misc.log`). *Proof of the parity statement.* Bijections `s → t` differ by transpositions of two source strands
`i, j` of one colour `c`. Such a swap changes the inversion status of the pair `{i, j}` (weight `d(c,c) = −2`, even) and, for
every third strand `k`, replaces `[σ_iτ_i < 0] + [σ_jτ_j < 0]` by `[σ_iτ_j < 0] + [σ_jτ_i < 0]` (`σ_a`, `τ_a` the signs of
`k`'s position relative to `a` in source and target); both are `≡ [σ_i<0]+[σ_j<0]+[τ_i<0]+[τ_j<0] (mod 2)`, so the weighted
count with `k` changes by an even amount. `H_D ∈ ℤ[[q²]]` with every even coefficient positive, and `min_D δ(D) = m` (Lemma 26.2).
∎ For `s = t` (the identity has degree 0, so `m` is even) and for whole `s, t` (Prop. 26.3: then `m ≥ 0`) the old clause is
right, so no result is affected. For `s = t`
the identity coset `S_s` has `δ = 0` and contributes exactly 1, so **`[q^0]G_ss = 1` iff `deg ψ_w + 2N_s > 0` for every
bijection `w ∉ S_s`** (the vectorised test of `26_whole.py whole_in_block`, checked equal to the series computation on the
five cups, `26_whole.py blockcheck`).

### 1.2 The criterion

**Proposition 26.2 [proved; "only if" uses positivity].** `s` is whole iff `[q^0]G_ss = 1`, i.e. iff `δ(D) > 0` for every
non-identity double coset of self-bijections of `s`. Then `G_ss ∈ 1 + qℤ_{≥0}[[q]]`.
*Proof.* `[q^0]G_ss = dim End(P'_s)_0 = dim End(Ag_s)_0`. If it is 1, a graded decomposition `Ag_s = X ⊕ Y` would give two linearly
independent degree-0 idempotents: so `Ag_s` is indecomposable as a graded module — the sense used throughout (types are
graded indecomposable projectives up to shift; graded Krull–Schmidt) — no positivity needed. [after R26, repair 10: R26
suggests citing Gordon–Green for "graded indecomposable ⇒ indecomposable"; that statement is not needed here, and
Gordon–Green prove it for graded Artin algebras, which `A` is not. When positivity holds, `End(Ag_s) = κ ⊕ End_{>0}` and
an ungraded idempotent `e = e_0 + e_{>0}` has `e_0 ∈ {0, 1}`, so `e` or `1 − e` lies in `⋂_n End_{≥n} = 0`: then `Ag_s` is
also indecomposable ungraded, directly.] Conversely if `Ag_s ≅ P_T⟨a⟩`,
`End(Ag_s) ≅ End(P_T)` (graded), and positivity gives `End(P_T)_{<0} = 0`, `End(P_T)_0 = κ` (the offset cancels on the
diagonal). ∎

**Proposition 26.3 (isomorphism) [proved, using positivity; stated for `P'` after R26, E3].** For whole `s`, `t`:
`P'_s ≅ P'_t⟨k⟩` for some `k` iff
`[q^0]G_st ≠ 0` iff `min_w(deg ψ_w + N_s + N_t) ≤ 0`; then `k = 0`, the minimum is 0 and `G_st = G_ss ∈ 1 + qℕ[[q]]`.
In terms of the unshifted modules: `Ag_s ≅ Ag_t⟨N_t − N_s⟩` (the old wording "`Ag_s ≅ Ag_t⟨k⟩` … then `k = 0`" is false when
`N_s ≠ N_t`). In the proof below read `Ag` as `P'`.
*Proof.* Let `Ag_s ≅ P_T⟨a⟩`, `Ag_t ≅ P_U⟨b⟩`, and `c` positivity offsets, `C_{TU} = q^{c_T−c_U}C'_{TU}`,
`C' ∈ δ + qℕ[[q]]`. Then `G_st = q^{(b−c_U)−(a−c_T)}C'_{TU}` and `G_ts = q^{(a−c_T)−(b−c_U)}C'_{UT}`. These are equal (Lemma 26.1).
If `T ≠ U` both start in degree ≥ 1 + (their exponent), so `G_st` starts in degree `≥ |(b−c_U)−(a−c_T)| + 1 ≥ 1`. If `T = U`,
`q^{2(b−a)}C'_{TT} = C'_{TT}` forces `a = b`, and `G_st = C'_{TT}`. ∎

**Corollary 26.3′ [proved].** With one whole state `s_T` per type, `C'_{TU} := G_{s_T s_U}` is symmetric and lies in
`δ_{TU} + qℕ[[q]]`: the *balanced normalisation* of whole states is a positivity normalisation; by 24 Lemma 24.3 (its
symmetry hypothesis holds since `C'` is symmetric) it is Webster's up to one constant per connected component of the arrow
quiver. (Round 5's "all whole ordinary projectives sit in the same normalised degree" and `c_T = k_T` are instances.)

### 1.3 The local criterion

**Theorem 26.5.** Let `s` be a state. For two consecutive runs of the same colour, `c^(a) u c^(b)` (`u` without the letter
`c`), put `wt_c(u) = Σ_{x ∈ u} d(c, x) = ⟨λ(u) − β(u), α_c^∨⟩` (`λ(u)` = sum of the fundamental weights of the reds in `u`,
`β(u)` = sum of the simple roots of its black letters). Then
(a) **[proved]** if `s` is whole, `wt_c(u) ≥ a + b` for every such pair (H_loc);
(b) **[computed]** conversely H_loc implies whole on **all** 1 600 152 states of the blocks sl_4 ω_2, D_4 ω_1, sl_5 ω_2,
sl_6 ω_2, D_5 ω_1, sl_6 ω_3 (`26_hloc.py block`, log `26_logs/hloc_blocks.log`: only the pairs (whole, H_loc) = (T,T), (F,F)
occur), and for **every** H_loc normal form of D_5 ω_5, D_6 ω_1, sl_7 ω_3 (exact filter of `26_isocount.py`); [after R26]
R26 checked all states of D_5 ω_5 (4 989 600) and D_6 ω_1 (14 968 800): H_loc ⟺ whole, 0 exceptions
(`R26_logs/scan_{D5_w5,D6_w1}.log`). *Labels [after R26, cosmetic remark of R26 §4]: only (a) is a theorem; (b) and (c) are
observations [computed].*
(c) **[computed] but (b) is FALSE in general**: among the H_loc normal forms, 1026 of 46027 (D_6 ω_6), 1693 of 91007
(E_6 ω_1) and 418 of 120683 (sl_8 ω_4) are not whole. In the 11 failing examples inspected (`26_hloc.py sample` + a scratch
analysis: 6 in E_6, 1 in sl_8, 4 in D_6 ω_6) there is exactly one violating double coset, with `δ = 0`, and it exchanges two
disjoint groups of strands of the same content `β` (plus, sometimes, a permutation inside a run). E.g. E_6 ω_1,
`1 W1 4 2 3 5 4 4 2 3 1 5 4 3 6 W6 5 6`: the strands at positions 2–6 (`4 2 3 5 4`) and 7–9, 11, 12 (`4 2 3 · 5 4`) exchange,
`β = α_2+α_3+2α_4+α_5` (the highest root of the `D_4` subdiagram); D_6 ω_6, `W6 2 6 W6 4 5 6 4 3 3 3 2 1 4 5 6 4`: the groups
`4 5 6 4` at positions 4–7 and 13–16, `β = 2α_4+α_5+α_6 = 2ε_4` (not a root, `(β,β) = 4`). For two contiguous blocks of content
`β` exchanged across a run-free `u`, `δ = 2⟨wt(u), β⟩ − (β,β)`; H_loc is the case `β = α_c` (with run multiplicities). A correct
local criterion would have to control all such block exchanges; I did not formulate one.
*Proof of (a).* The *transfer* `d`: the last strand of the first run and the first strand of the second run exchange
places, everything else fixed. It is run-minimal; its inverted pairs are the two moving strands (−2) and each moving strand
with each letter of `u` (`2 wt_c(u)`); `N_d = C(a−1,2) + C(b−1,2) +` (the other runs), so
`δ = −2 + 2wt_c(u) − 2(a−1) − 2(b−1) = 2(wt_c(u) − a − b + 1)`. Proposition 26.2 requires `δ > 0`, and `δ` is even. ∎
*Remarks.* (i) For runs-free `s` the condition is "between two consecutive `c`'s, at least two neighbours of `c` (a red `W_c`
counts as a neighbour)". (ii) Transfers of `j` strands give `δ = 2j(wt − a − b + j)`, transfers across an intermediate run
`c^(m)` give `2(wt(u) + wt(v) − 2m − a − b + 1)`; both are ≥ 2 under H_loc. (c) shows that several colours moving at once
can be cheaper; H_loc is a fast *necessary* filter, wholeness is then decided exactly (Lemma 26.4).
(iii) **[replaced after R26, E1.]** *The old remark was false:* "H_loc is invariant under commutations … runs never merge …
a whole state's commutation class has the same run lengths throughout". A letter commuting with `c` can move *into* a run:
in D_4 ω_1, `W1 W1 1 1 3 2 2 4` is whole and the commutation-equivalent `W1 W1 1 3 1 2 2 4` violates H_loc and is not whole;
whole commutation classes with mixed run patterns: 49 of 136 (D_4 ω_1), 436 of 689 (sl_6 ω_2), 374 of 562 (D_5 ω_1) (R26,
`R26_misc.py`, `R26_logs/misc.log`). What the enumeration (§1.5) uses is the following, which is true.
**Lemma 26.5′ [proved; R26's argument, checked here].** Let `s` be whole and `s° = lexnf(s)` the lexicographic normal form of
its commutation class. Then `s°` has the same runs as `s` (the same occurrences of each colour grouped into runs of the
same lengths), every gap `u` between consecutive runs of one colour has the same `wt_c(u)`, `P'_{s°} ≅ P'_s`, and `s°` is
whole and satisfies H_loc.
*Proof.* "Commuting" letters: different, non-interacting (black `c, c'` non-adjacent, or `W_k` and `c ≠ k`); so a letter
`x ≠ c` fails to commute with `c` iff `d(c, x) = 1`, and equal letters never swap, so the `i`-th occurrence of `c` is
well defined on the whole class.
(1) In a lexicographically minimal word, two occurrences of `c` separated only by letters commuting with `c` are adjacent:
in `… c u_1 … u_m c …` with `m ≥ 1` and all `u_i` commuting with `c`, if `u_1 < c` swapping `c, u_1` gives a smaller word of
the class, and if `u_1 > c` moving the second `c` left past `u_m, …, u_1` gives `… c c u_1 … u_m …`, again smaller.
(2) For the `i`-th and `(i+1)`-th occurrences of `c`, "some letter not commuting with `c` lies between them" holds in one word
of the class iff in all: the relative order of two non-commuting letter occurrences is the same throughout a commutation
class (an adjacent swap only exchanges commuting letters).
(3) `s` whole ⇒ H_loc (Thm 26.5(a)) ⇒ every gap `u` between consecutive runs has `wt_c(u) ≥ a + b ≥ 2 > 0`, so contains a
letter with `d(c, x) = 1`; and inside a run consecutive occurrences are adjacent. So in `s`, consecutive occurrences of `c`
are in the same run iff no non-commuting letter lies between them. By (2) the same holds in `s°`, and by (1) occurrences
with no non-commuting letter between them are adjacent in `s°`. Hence the runs of `s°` are those of `s`, `N_{s°} = N_s`,
`R_{s°} = R_s`, `F_{s°} = F_s`. The letters with `d(c, x) = 1` between two runs are the same in `s` and `s°` (by (2)), and the
others contribute 0 to `wt_c`, so every gap has the same `wt_c`. Commutations give `Ae_s ≅ Ae_{s°}` (degree-0 invertible
crossings, `ψ² = 1`), so `dim_q e_sAe_s = dim_q e_{s°}Ae_{s°}` and, with the same `N, R`, Lemma 26.1 gives `G_{s°s°} = G_{ss} = G_{ss°}`;
so `[q^0]G_{s°s°} = 1` (whole, Prop. 26.2) and `P'_{s°} ≅ P'_s` (Prop. 26.3); H_loc for `s°` follows from (a) or from the gaps. ∎
Checked (R26): 0 exceptions to "lexnf of a whole state is whole with the same runs" among all whole states of D_4 ω_1,
sl_6 ω_2, D_5 ω_1, D_5 ω_5 (289 212), D_6 ω_1 (1 481 112).

### 1.4 Results: whole-state classes against the number of simples [computed; exact]

`26_dfs.py` → `26_isocount.py` (exact wholeness filter, invariant buckets, exact isomorphism test), validated against the
brute force over whole blocks (`26_whole.py run`) in the first six cases (identical classes); completion by Algorithm 26.9
(`26_canon.py`) where the block can be scanned. Logs `26_logs/{dfs,isocount,canon,whole}_CASE.log`.

| case | strands (black + red) | whole normal forms (H_loc / exactly whole) | **iso classes of whole states** | simples of the block (Webster) | deficit | completion (Alg. 26.9) |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | 4+2 | 34 / 34 | 34 | 34 | 0 | — |
| D_4 ω_1 | 6+2 | 136 / 136 | 124 | 124 | 0 | — |
| sl_5 ω_2 | 6+2 | 155 / 155 | 143 | 143 | 0 | — |
| sl_6 ω_2 | 8+2 | 689 / 689 | 561 | 561 | 0 | nothing new (control) |
| D_5 ω_1 | 8+2 | 562 / 562 | 449 | 449 | 0 | — |
| **sl_6 ω_3** | 9+2 | 1251 / 1251 | **1003** | 1120 | **117** | **+117 → 1120** |
| **D_5 ω_5** | 10+2 | 2216 / 2216 | **1554** | 1630 | **76** | **+76 → 1630** |
| **D_6 ω_1** | 10+2 | 2352 / 2352 | **1624** | 1624 | **0** | — |
| **sl_7 ω_3** | 12+2 | 9614 / 9614 | **6636** | 7914 | **1278** | **+1278 → 7914** (Alg. 26.9′, no block scan) |
| **D_6 ω_6** | 15+2 | 46027 / 45001 | **22764** | 32948 | **10184** | — [after R26b: Alg. 26.9′ run in round 3 **stalled: +10 024 → 32 788, 160 short** — §10.3] |
| **E_6 ω_1** | 16+2 | 91007 / 89314 | **40051** | 50604 | **10553** | — |
| **sl_8 ω_4** | 16+2 | 120683 / 120265 | **64598** | 97301 | **32703** | — |

[after R26, §4] The column "whole normal forms" counts lexicographic normal forms, i.e. commutation classes that contain a
whole state (Lemma 26.5′); R26's Foata counts agree (34, 136, 155, 689, 562, 1251; 2216, 2352 for D_5 ω_5, D_6 ω_1).
So **P26.1 holds only for D_6 ω_1** (the multiplicity-≤-2 case), and fails in every case where a colour occurs ≥ 3 times;
the failure is not a matter of `NH_3` (runs of length 3 are included and occur in whole states) but of non-monomial
canonical basis elements. Where the block can be scanned (sl_6 ω_3, D_5 ω_5), the missing types are exactly recovered as
complements (Algorithm 26.9), giving the right number of simples. The cup uses every simple in all cases where (26.6) was
evaluated (no `E_U = 0`).

### 1.5 Enumeration without the block (`26_dfs.py`, `26_isocount.py`)

*Normal forms.* Commutation (adjacent swap of different, non-interacting letters: black `c, c'` non-adjacent, or `W_k`
and `c ≠ k`) gives isomorphic `Ae_s` (degree-0 invertible crossing). Words are generated letter by letter in the
lexicographic normal form of their trace (Anisimov–Knuth: `wa` is normal iff every letter of the maximal suffix of `w`
commuting with `a` is smaller than `a`), keeping only prefixes satisfying H_loc on closed pairs of runs (H_loc is a
condition on the prefix, so pruning is exact for the *necessary* filter). By Thm 26.5(a) and Lemma 26.5′ [after R26, E1;
was "Remark (iii)"], every whole state `s` has a whole H_loc normal form `lexnf(s)` with the same runs and `P'_{lexnf(s)} ≅ P'_s`,
and the prefixes of a normal form are normal forms satisfying H_loc on their closed pairs of runs, so the enumeration
is complete (it finds every commutation class that contains a whole state; such a class may also contain non-whole
words, E1); non-whole forms are then removed by the exact test of Lemma 26.4 (all self-bijections). Validated: the
normal forms equal `{lexnf(s): s whole}` from the brute force over the whole block in the six cases with a scannable block.
*Isomorphism classes.* **Lemma 26.11 [proved].** For a "sorted thick" state `v` (all strands of each colour adjacent,
colour blocks in some order, reds placed between blocks) the double coset of bijections `s → v` is unique, with
run-minimal representative `d` = order-preserving on every colour, so `G_{sv} = q^{δ(s,v)}/((1−q²)^n R_s(q²))`,
`δ(s,v) = deg ψ_d − N_v + N_s` (Lemma 26.2 with `N_d = N_s`; the double coset is unique because every colour of `v` is a single
run, so any two colour-preserving bijections `s → v` differ by an element of `S_v` [sentence added after R26, §4]).
`G_{sv} = dim_q Hom(P'_s, P'_v)` [after R26, E3: `P'`, not `Ag`] depends only on the
isomorphism class of `P'_s` (no shift, Prop. 26.3), so `(δ(s, v))_v` together with `R_s` is an isomorphism invariant.
With 60 random such `v` it separates all but 10–20 % of the classes; inside each bucket every pair is decided by
Prop. 26.3 (min over all bijections). Different buckets are provably different classes, so the count is exact.
(Validated: identical partition to the all-pairs brute force in the six scannable cases.)

### 1.6 Predictions P26.1, recorded 2026-11-30 02:09 — before any computation on these cases

For every case below, the number of isomorphism classes of whole states (Definition 26.1, criterion of Prop. 26.2,
isomorphism by Prop. 26.3; runs of any length, divided powers of `NH_k`) **equals** the number of simples of the block
(the dimension of the zero weight space of `U(n⁻) ⊗ V(ω) ⊗ V(ω*)`, Webster; 23 §10), i.e. (W) holds:

| case | predicted number of whole-state classes |
|---|---|
| sl_6 ω_3 | 1120 |
| D_5 ω_5 | 1630 |
| D_6 ω_1 | 1624 |
| sl_7 ω_3 | 7914 |
| D_6 ω_6 | 32 948 |
| E_6 ω_1 | 50 604 |
| sl_8 ω_4 | 97 301 |

Confidence (mine, for the record): ~75 % for the multiplicity-≤-2 case D_6 ω_1, ~60 % for the cases with a colour three or
more times (sl_6 ω_3, D_5 ω_5, sl_7 ω_3), ~50 % for the others; the alternative I expect if it fails: a few types whose
projective needs an idempotent of `NH_3` other than the divided power (e.g. `e_{c^{(2)}c}`-type, i.e. a run `c c c` with a
"partial" divided power), visible as a deficit concentrated at states with a run of length 3.

### 1.7 When (W) fails: the missing types are complements, found from the Gram matrix alone

(W) is the statement that every indecomposable projective is `Ag_s` for a state `s` — in Lusztig's language, that every
canonical basis element of `U(n⁻) ⊗ V(ω) ⊗ V(ω*)` in this weight is a *monomial* (a tensor-product word in divided powers).
Non-monomial canonical basis elements are classical in larger rank, so the failure is not a surprise in hindsight. What
replaces (W):

**Lemma 26.7 (characterisation) [proved, given positivity; R26: (S) is not used inside the proof, only through the
hypothesis that the `c_T` are palindromic].** Let `b_T = [P'_T]` (balanced/self-dual normalisation)
in `K_0` of graded projectives, with the form `⟨x, y⟩ = dim_q Hom` (sesquilinear). Let `x = Σ_T c_T b_T` with `c_T ∈ ℤ[q^{±1}]`
palindromic. If `⟨x, x⟩ ∈ 1 + qℤ[[q]]`, then `x = ±b_U` for one `U`.
*Proof.* Let `K = max |exponents|` occurring in the `c_T`. Positivity: `⟨b_T, b_U⟩ ∈ δ + qℕ[[q]]`. The term `q^{−2K}` of `⟨x, x⟩`
comes only from the diagonal (`c_T(q^{−1})c_T(q)`), with coefficient `Σ_T c_{T,K}² > 0` if `K ≥ 1` — impossible. So `K = 0`,
`c_T ∈ ℤ`, and `[q^0]⟨x,x⟩ = Σ c_T² = 1`. ∎

**Lemma 26.8 [proved, given positivity and (S) (hypothesis, see §1 preamble)].** If `G_ss` has no term of negative degree,
then all summands of `P'_s` [after R26, E3: was `Ag_s`] sit in degree 0: `m_s := [P'_s] = Σ_T c_T b_T` with `c_T ∈ ℕ`,
`[q^0]G_ss = Σ c_T²`, and `c_T = [q^0]⟨b_T, m_s⟩` for every `T`.
*Proof.* [Sentence added after R26, repair 9:] `[P'_s]` is bar-invariant: `e_s` is fixed by the flip anti-involution `⋆`, so
`Ae_s` is `⊛`-self-dual, `[Ae_s] = F_s[P'_s]` with `F_s` palindromic, and `K_0` is free over `ℤ[q^{±1}]`; so `[P'_s]` is
bar-invariant (this is also why the balanced `P'_s`, not `Ag_s`, is the right object: `Ag_s^⊛ ≅ Ag_s⟨2N_s⟩`). By (S) every
`b_T` is bar-invariant, so the multiplicity polynomials are palindromic; a summand `P'_T⟨k⟩`, `k ≠ 0`, comes with `P'_T⟨−k⟩` and
`Hom(P'_T⟨k⟩, P'_T⟨−k⟩)` contributes `q^{−2|k|}` (all contributions to `G_ss` are non-negative). Then
`⟨b_T, m_s⟩ = Σ_U C'_{TU}c_U ∈ c_T + qℕ[[q]]`. ∎

**Algorithm 26.9 (completion) [proved correct, given positivity and (S) (hypothesis; R26: sound and deterministic — it acts
only on `d(s) = 1`, sequentially, so it cannot miscount, only fail to complete, which is detected)].** Start with `𝒦` = the
whole-state classes. For a
state `s` with `G_ss` free of negative degrees put `d(s) = [q^0]G_ss − Σ_{T ∈ 𝒦}([q^0]⟨b_T, m_s⟩)²` (= `Σ_{U ∉ 𝒦} c_U²` by
Lemma 26.8). If `d(s) = 1`, then `r = m_s − Σ_{T∈𝒦} c_T b_T` is `b_U` for a new type `U` (Lemma 26.7, or directly), expressed as an
integral combination of state classes; add it to `𝒦` (its pairings with any state are `⟨m_s, ·⟩ − Σ c_T⟨b_T, ·⟩`) and repeat.
All pairings are values of Lemma 26.1: **no KLRW product, no brane.** Stop when no `s` has `d(s) ≥ 1`; if then
`|𝒦|` = the number of simples, `𝒦` is the whole basis.
*Module-level meaning:* `P_U` is the complement in `Ag_s` of the summands `P_T` (`T ∈ 𝒦`, all in degree 0 of `P'_s`
[after R26, E3: balanced degree], multiplicities
`c_T`): `g_U = g_s − Σ_T ε_T`, with `ε_T` the idempotents of the `c_T` copies of `P_T` — each copy split off by the
`c_T`-dimensional spaces `Hom(P'_{s_T}, P'_s)_0 = (g_{s_T}Ag_s)_{N_{s_T}−N_s}`, `Hom(P'_s, P'_{s_T})_0` (balanced degree 0, where
the pairing is non-degenerate; round 1 wrote `(g_{s_T}Ag_s)_0`, which is right only when `N_{s_T} = N_s`). So the
explicit idempotent needs KLRW products in degree 0 only.

`checks/26_canon.py` (candidates: one state per commutation class among the states with `G_ss` free of negative degrees
and `[q^0]G_ss ≥ 2`):

| case | candidates | known at start | new classes found | total | simples (Webster) |
|---|---|---|---|---|---|
| sl_6 ω_2 (positive control) | 1383 | 561 | 0 | 561 | 561 |
| sl_6 ω_2, 40 whole classes dropped (seed 3) | 1383 | 521 | 27, each = one dropped class | 548 | 561 |
| **sl_6 ω_3** | 4250 (962 not explained by whole classes) | 1003 | **117** | **1120** | **1120** |
| **D_5 ω_5** | 9574 (584 not explained) | 1554 | **76** | **1630** | **1630** |

(logs `26_logs/canon_*.log`; data `26_data/canon_A5_w3.json`.) The 117 new classes have 2–8 terms (e.g.
`b = m(W3 W3 2 1 3 2 4 3 3 5 4) − m(W3 W3 1 2 2 4 3 3 3 5 4) − m(W3 W3 2 2 1 4 3 3 3 5 4)`: the source state violates H_loc at
one pair by exactly one, `wt = a + b − 1`, so that transfer has `δ = 0`). Over all sources: H_loc defects `(1)` for 95 and
`(1, 1)` for 22 of the 117 (sl_6 ω_3), `(1)` for 71 and `(1, 1)` for 5 of the 76 (D_5 ω_5) — every complement type sits at a
state that misses H_loc by one at one or two pairs (a candidate generator for unscannable blocks).

**Algorithm 26.9′ (completion without the block) — `checks/26_canon_dfs.py`.** Candidates = lexicographic normal forms that
satisfy H_loc except at 1–2 pairs missed by exactly one (DFS as in §1.5), kept if `G_ss` has no negative degree and
`[q^0]G_ss ≥ 2` (exact). Summands are searched with the invariant of Lemma 26.11: if `b_T` is a summand of `Ag_s` in degree 0
then `δ(t_T, v) ≥ δ(s, v)` for every sorted-thick `v` (lowest exponents of non-negative series); only those `T` are tested
exactly. Then the loop of Algorithm 26.9; the pairings of a new class `b_U = m_s − Σ c_T b_T` with the remaining candidates are
`[q^0]⟨m_s, m_t⟩ − Σ c_T[q^0]⟨b_T, m_t⟩` (one vectorised series per new class), restricted to the candidates `t` with
`δ(t, v) ≤ lowest(G_{b_U, v})` for all `v` (the right side computed exactly from the closed forms of Lemma 26.11 for the states
of the combination; necessary for `b_U` to be a summand of `Ag_t`). Validation without any block scan: sl_6 ω_3 — 4164
candidates, **117 complements, total 1120**; D_5 ω_5 — 9108 candidates, **76 complements, total 1630** (identical to the block
scans; logs `26_logs/canondfs_{A5_w3,D5_w5}.log`, `…_v2.log`). **sl_7 ω_3** (block of 3·10^8 states, never scanned):
91562 normal forms with ≤ 2 defects, 58320 candidates, 3.66 M exact summand tests, 14944 candidates not explained by whole
classes, **1278 complements, total 7914 = the number of simples**, nothing left unexplained (`26_logs/canondfs_A6_w3_v4.log`,
437 s, data `26_data/canondfs_A6_w3.json`).
The resulting 1120 classes have a symmetric Cartan matrix in `δ + qℕ[[q]]` (§3), and **their decomposition of every vertex
state of front 21's brane equals front 21's trace-form decomposition, type by type** (§3.3).

## 2. (Section numbers: §1 = Task 1, §3 = Task 2, §4 = Task 3, §5 = Task 4; §2 is unused.)

## 3. Terms from the Cartan matrix (Task 2)

### 3.0 P26.2 — the sl_6 ω_3 terms, computed without the brane, recorded 2026-11-30 02:27 [relabelled after R26, E5: an independent computation, NOT a certified prediction]

**[after R26, E5] Status.** This was headed "PREDICTION … before reading anything of the other agent's sl_6 ω_3
computation". That status **cannot be certified**: front 21's result was committed at **02:14:08** (`f601a50`, "… 1120 types
…; 56438 brane summands -> 12366; terms 1,21,62,171,377,670,1028,1353,1678,1644,…" in the commit message — verified again
with `git log` in round 3), and 21 §0 in that commit already carried "the minimal model is linear: 56 438 → 12 366
summands"; this file says (RESUME NOTES, 02:05) that I read 21 §0 at the start. Whether §0 carried the round-8 sentence at
02:05 cannot be decided from git (21's working copy was edited 01:40–02:14); it certainly did from 02:14, 13 minutes before
the stamp. What *can* be certified (R26 §3.3(b), from git, mtimes and the scripts): the **computation is independent** —
no 26 script read front 21's sl_6 ω_3 data before 02:28 (`26_compare_r8.py`, the only reader of `21_data/r8_types_A5_w3.json`,
was written between 02:27 and 02:28), the numbers below are the output of a fixed formula with no tunable input
(`26_terms.py`, log 02:26:31), and R26 reproduced them with its own code. So: **P26.2 = an independent computation of the
sl_6 ω_3 terms, agreeing with 21 §13 type by type (§3.3); its status as a prediction cannot be certified.**
(Reproducibility, R26 G4: the 02:26 versions of `26_whole.py`, `26_canon.py`, `26_terms.py` were never committed — all
26 scripts entered git first in `daf787d`, 04:39 — and `canon_A5_w3.json` was overwritten at 03:09 by a later version;
the stored `terms_A5_w3.json` (02:26) is from the earlier versions. It is reproduced type by type by the later scripts
(`26_canon_fast.py`: the same 117 complements in the same order; `26_thresh.py`: `terms_A5_w3.json` type by type, §10.1)
and by R26's independent code (permutation matrix of `[q^0]⟨b, b′⟩`, Ext equal 1120/1120).)

(Timing as written at 02:27: the files `21_data/r8_types_A5_w3.json` (mtime 01:52), `r8_pos_…` (02:00), `r8_char0_…` (02:02) and
`21_data/r8/` (02:13) already existed when this was recorded; I had not read them. My computation uses no input
from them: `26_whole.py run A5_w3` (whole states, 02:11), `26_canon.py A5_w3` (117 further classes, 02:22),
`26_terms.py A5_w3` (02:26; log `checks/26_logs/terms_A5_w3.log`, data `checks/26_data/terms_A5_w3.json`).)

Hypotheses used at 02:27: positivity (Webster, theorem), self-dual simples (S), and **linearity** of the minimal resolution of `L`
(not known for this cup then). [after R26: linearity is now 25 Cor. 25.7 (theorem mod lit.); (S) is a hypothesis, which
the explicit complement idempotents of §§4, 8.2 make unnecessary (Thm 26.12, Prop. 26.13).] Computed (as recorded at 02:27):

* **1120 types** occur (every simple of the block; no type has `E_U = 0`): the 1003 whole-state classes and 117
  non-monomial classes of §1.7.
* **Terms by `h`** (`h = 0 … 18`): `1, 21, 62, 171, 377, 670, 1028, 1353, 1678, 1644, 1678, 1353, 1028, 670, 377, 171, 62, 21, 1`;
  **12366 summands** in total.
* Every Ext polynomial has the geometric shape `t^z P(t²)` with `P` palindromic and `z + deg P = 9 = dim Gr(3,6)`; 22 distinct
  polynomials; by `deg P` (= `dim K_T`): 20, 90, 150, 235, 224, 192, 126, 61, 21, 1; the cover (whole state
  `W3 3 2 1 4 3 2 5 4 3 W3`) has `[6 choose 3]_{t²}` = `1,1,2,3,3,3,3,2,1,1`.
* The 117 non-monomial types have `dim K` = 1 (38, all `t^8(1+t^2)`), 2 (16), 3 (3), 4 (24), 5 (28), 6 (4), 7 (2), 8 (2).
* Type by type: the Ext polynomial of every type (identified by a whole state, or by its combination of state classes) as
  in `checks/26_data/terms_A5_w3.json` (written 02:26, before this paragraph).

### 3.1 The formula and its proof

**Lemma 26.6 [proved].** Let `𝒯` be the set of types of the block with representatives `b_T = [P'_T]` in a positivity
normalisation (e.g. the balanced one of Cor. 26.3′), `C'(q) = (dim_q Hom(P'_T, P'_U))` (`C'_0 = I`), and `c` the type of the
projective cover of `L`. If the minimal projective resolution `P_• → L` is **linear** in this normalisation
(`P_h = ⊕_U P'_U⟨h⟩^{e_{U,h}}`), then `E_U(t) := Σ_h e_{U,h}t^h = Σ_h dim Ext^h(L, L_U) t^h` satisfies `C'(q)E(−q) = e_c`, i.e.
    **`E_U(t) = [C'(−t)^{−1}]_{U c}`.**                                                                                      (26.6)
*Proof.* `Hom(P'_T, −) = g_T(−)` is exact and `dim_q Hom(P'_T, P'_U⟨h⟩) = q^h C'_{TU}(q)` (21 §12.0). `L` is the simple head of
`P'_c` in degree 0, so `dim_q Hom(P'_T, L) = δ_{Tc}`. Taking the graded Euler characteristic of `g_T P_• → g_T L` (finite: `P_•`
is bounded, `P_h = 0` for `h > 2N` in all cases; in general use the `q`-adic topology, `C'` is invertible in `Mat(ℤ[[q]])`):
`Σ_h (−1)^h Σ_U e_{U,h} q^h C'_{TU}(q) = δ_{Tc}`. Linearity is what makes `(−1)^h q^h` determine `h`: no cancellation. ∎
*Remarks.* (i) Which normalisation: by Lemma 24.3 and Cor. 26.3′ a positivity normalisation with symmetric arrows is unique up to
a constant on each connected component of the arrow quiver, so "linear" has an unambiguous meaning, and the constant is fixed
by `H_0 = L` in degree 0 — this needs the arrow quiver to be connected [after R26: computed, one component, in sl_4 ω_2,
D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5, D_6 ω_1 (`26_logs/connect.log`, and independently R26) and in sl_7 ω_3
(`26_logs/f4_A6_w3.log`); this is (F4) of §7.1]. (ii) Linearity itself is the hypothesis (a theorem only at the chamber types, 24 Thm 24.16 given
(†b), and computed in the known cases). [after R26, repair 7: **linearity is now a theorem at every type, 25 Cor. 25.7**
(refereed in R25, modulo the literature), so (26.6) holds for every family satisfying (F1)–(F4) of §7.1 — Thm 26.12(c).] Necessary conditions it imposes, all checked below: the right side of (26.6) is a
polynomial with non-negative coefficients. (iii) The other columns of `C'(−t)^{−1}` are the Ext polynomials of the other
simples under the corresponding linearity — non-negativity of all columns is the numerical shadow of Koszulity of `B'`
(observed: control (a) of the tables never produces a negative coefficient).

### 3.2 Validation and results [computed, exact over ℤ; no KLRW product]

`checks/26_terms.py` (logs `26_logs/terms_CASE.log`, data `26_data/terms_CASE.json`); the Cartan matrix is that of §1
(whole states; for sl_6 ω_3 completed by §1.7), truncated at `q^{2N+2}`.

| case | types | arrows (`[q^1]C'`) | Ext from (26.6) vs known data | terms by `h`; total | controls: no sign `(−1)^h` / one type shifted by `q` |
|---|---|---|---|---|---|
| sl_4 ω_2 | 34 | 180 | **34/34 type by type**; multiset = 21_data/types.json | `1,6,10,24,18,24,10,6,1`; 100 | 48 / 47 negative coefficients |
| D_4 ω_1 | 124 | 948 | **124/124**; = types.json | `1,9,26,35,83,76,94,76,83,35,26,9,1`; 554 | 198 / 171 |
| sl_5 ω_2 | 143 | 1126 | **143/143**; = types.json | `1,10,21,57,77,129,102,129,77,57,21,10,1`; 692 | 268 / 325 |
| sl_6 ω_2 | 561 | 5766 | **561/561** (round-5 labels, = 21's certified data) | …; 4273 | 1296 / 1319 |
| D_5 ω_1 | 449 | 4412 | **449/449** | …; 2854 | 1082 / 858 |
| **sl_6 ω_3** | 1120 (1003 + 117) | 13772 | **computed 02:26 without the brane (P26.2); equal to 21 §13 type by type, 1120/1120** (§3.3; not a certified prediction, §3.0) | `1,21,62,171,377,670,1028,1353,1678,1644,1678,…,1`; **12366** | 2661 / 4893 |

"Type by type" for the first five: my class ↔ round-5's component label (whole states are shared), Ext of the label =
`t^{codim}IP(K_T)` (23's model, which equals the KLRW Ext data in these cases, 23 §0); arrows equal F21c's counts.

### 3.3 Comparison with front 21's brane computation of the sl_6 ω_3 cup (after P26.2 was recorded; an agreement of two independent computations, not the confirmation of a certified prediction — §3.0, R26 E5)

`checks/26_compare_r8.py` (log `26_logs/compare_r8_A5_w3.log`): for each of the 3264 commutation classes of front 21's
vertex states, `[Ae_s]` is decomposed into my 1120 classes by the level algorithm (positivity: the coefficient of `q^{−k}` of
`⟨b_T, x⟩` is the multiplicity of `b_T` at level `k`, from the top level down; residual 0 at all 3264 classes) and multiplied
by `F_s`. **All 1120 of front 21's types are matched to one of my classes by their full vertex footprint (multiplicities and
centred shifts at every vertex state class), and all 1120 Ext polynomials agree**; the 117 non-monomial classes are matched
to 117 of front 21's types. Front 21's totals (21 §13.3: 12 366, by `h` as predicted; 13 772 arrows) agree as well. This
compares two independent computations: front 21 decomposes trace forms on `V̄` mod p from the brane; mine uses only the
basis theorem and positivity.

### 3.4 PREDICTIONS P26.3, recorded 2026-11-30 03:19 (no brane computation of these cups exists)

[after R26 — labels now: **D_6 ω_1 (14 020): theorem** given the exact computation (all 1624 types whole; (F1), (F4)
computed) and (F2), (F3) [lit], by Thm 26.12(c) with Cor. 25.7 — **neither (S) nor a brane is used**; reproduced
independently by R26 (own full block scan, 1624 classes, 14020, Ext equal type by type). **D_5 ω_5 (20 108): theorem** given
the exact computation including the explicit complement idempotents of §9 (built and checked over the Laurent ring:
then the family satisfies (F1)–(F4) with Cartan matrix bilinear in Lemma 26.1's series, and (S) is not needed); without
those idempotents it would rest on (S) through Lemma 26.7–26.9. Their timing status is as recorded at 03:19 (R26 did not
contest it; for D_6 ω_1 the comparison with 23's existing model is labelled "observed", below; the D_5 ω_5 comparison with
23's geometric result is in §9.2).] At 03:19: same hypotheses as P26.2 (positivity, (S), linearity). Data `checks/26_data/terms_{D5_w5,D6_w1}.json`, logs
`26_logs/terms_{D5_w5,D6_w1}.log` (computed 03:16–03:18).
* **D_5 ω_5 (`OGr(5,10)`):** 1630 types (1554 whole + 76 non-monomial, §1.7), all occurring; **20108 summands**, by `h = 0…20`:
  `1, 26, 109, 211, 496, 773, 1312, 1567, 2253, 2103, 2406, 2103, 2253, 1567, 1312, 773, 496, 211, 109, 26, 1`; every Ext polynomial of
  shape `t^z P(t²)`, `P` palindromic, `z + deg P = 10`; 33 distinct; by `dim K`: 16, 80, 170, 206, 315, 288, 255, 165, 108, 26, 1; cover
  (`W5 5 3 2 1 4 3 2 5 3 4 W4`) `= P(OGr(5,10)) = 1,1,1,2,2,2,2,2,1,1,1`; 21354 arrows.
* **D_6 ω_1 (`Q^{10}`):** 1624 types, all whole; **14020 summands**, by `h = 0…20`:
  `1, 15, 87, 251, 427, 612, 971, 1250, 1349, 1364, 1366, 1364, 1349, 1250, 971, 612, 427, 251, 87, 15, 1`; 19366 arrows; cover
  `1,1,1,1,1,2,1,1,1,1,1 = P(Q^{10})`.
  *Observed (not a prediction — the model existed):* the multiset of the 1624 Ext polynomials equals that of front 23's geometric
  model `t^{codim}IP(K)` over the 1624 components of the zero fibre in `T^*Q^{10}` (`23_modelD.py`; 14020 summands); same check
  for D_5 ω_1: equal (2854). Two independent routes (KLRW combinatorics + linearity vs. geometry of `Λ`) agree.

### 3.5 Numerical Koszulity of the whole basic algebra [computed, exact]

If `B'` is Koszul, every simple `L_V` has a linear resolution and the `V`-th column of `C'(−t)^{−1}` is its Ext series
(Lemma 26.6 for `L_V`), so **all entries of `C'(−t)^{−1}` lie in `ℤ_{≥0}[t]`** — a necessary condition (`checks/26_numkoszul.py`,
log `26_logs/numkoszul_small.log`):

| case | types | negative coefficients among all entries up to `t^{2N+2}` | top degree | `Σ` all entries at `t = 1` (= `dim B^!` if Koszul) |
|---|---|---|---|---|
| sl_4 ω_2 | 34 | **0** | 8 = 2N | **1668** |
| D_4 ω_1 | 124 | **0** | 12 | **38450** |
| sl_5 ω_2 | 143 | **0** | 12 | **47972** |
| sl_6 ω_2 | 561 | **0** | 16 | 1 220 409 |
| D_5 ω_1 | 449 | **0** | 16 | 817 462 |
| sl_6 ω_3 (1003 whole + 117 complements) | 1120 | **0** | 18 | 7 675 738 |

The first three totals are exactly 23 §5.1's `dim B^!` (1668, 38450, 47972), computed there from KLRW Koszul spaces at every
target type — an independent consistency check of the Cartan matrices. The last three are predictions of `dim B^!`
(log of sl_6 ω_3: `26_logs/numkoszul_A5_w3.log`; 1.23 GB peak, run while a part of the sl_6 ω_3 complex was running — a
short overlap of two jobs above 1 GB, my oversight).

## 4. The differential without a brane (Task 3)

**Construction (`checks/26_koszul.py CASE [--fast]`).** Input: one whole state `s_T` per type (§1), the combinatorial
Cartan matrix in degrees ≤ 2 (`26_terms.Pairing`), the cover type (class of the heap state `W_k w W_{k*}`), the predicted Ext
polynomials (§3). KLRW products (klrw read-only, through `23_laur.py`, exact over `ℚ[params^{±1}]`):
1. `g_T` = product over the runs of `s_T` of the divided-power idempotents (length 2: `r_c^{−1}x_iψ_i`; length 3: the first
   idempotent among six normalisations of `r_c^{−3}x^{δ}ψ_{w_0}` — not needed in the cases run); `g_T² = g_T` checked; offset
   `o_T = N_{s_T}` (position of `Ag_T` in `Ae_{s_T}` relative to the balanced centre; [after R26, E3] precisely: `Ag_T` is the
   bottom summand of `Ae_{s_T}` and `P'_T = Ag_T⟨o_T⟩` is the balanced one, `Ae_{s_T} ≅ P'_T ⊗ F_{s_T}`).
2. Arrow pairs = `{(T, U): [q^1]C'_{TU} = 1}` — **from the basis theorem alone**. `α_{TU} = g_Tψ_wg_U`, `ψ_w` the first klrw basis
   element (fewest crossings, then fewest dots, then the word) in element degree `1 + o_T − o_U` with non-zero sandwich.
   Full mode (validation): the space there has rank 1 and the degree below is 0. Fast mode: first non-zero sandwich only
   (justified by `[q^0]C' = 0`, `[q^1]C' = 1` and the offsets, validated in the full mode). Basis braids are built from the
   colour-preserving bijections with klrw's canonical reduced word (`canon_word`; equal to `KLRWBraid.braids_by_states` on
   200 random D_4 pairs) — klrw's own enumeration caches all braids with a given left state (1.8 M for 10 strands), which
   is what killed the first D_5 run at 6 GB (`26_logs/koszul_D5_w1.log`).
3. Products of all 2-paths; quadratic relations; check `rank(B_1 ⊗ B_1 → B_2)(T, V) = [q^2]C'_{TV}` (degree-2 generation).
4. Koszul spaces `K_h e_cover` (first-two-letters recursion of 21 §4.2′ / 23_closedD), compared with (26.6).
5. The complex `P_h = ⊕_T Ag_T ⊗ (K_h e_cover)_T^*`, `d = Σ α ⊗ a^∨` (21 Lemma 4.4(b)); Laurent monomials from a potential
   (23 Lemma 18.3); `d² = 0` over `ℚ[params^{±1}]` and at parameters 1; negative control (one component doubled).
Output `26_data/kosz26_CASE.json` (format of `23_data/kosz_CASE.json`). Exactness: `checks/26_exactK.py` (23_exactK's
coinvariant criterion, Lemma 18.5, generalised to any case; supp `L` = heap states).

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 | **D_5 ω_1** |
|---|---|---|---|---|
| `g_T`: 0 / 1 / 2 / 3 runs | 22 / 12 / – / – | 47 / 53 / 24 / – | 55 / 60 / 28 / – | 96 / 163 / 142 / 48 |
| arrows (`[q^1]C'`); one-dimensional in degree `1+o_T−o_U`, nothing below | 180; all (full) | 948; all (full and fast) | 1126; all (full) | 4412 (fast) |
| 2-paths / relations; `rank = [q^2]C'` at all pairs; `Σ dim B_2` | 980 / 425; yes; 555 | 7526 / 3565; yes; 3961 | 9196 / 4364; yes; 4832 | **45528 / 22376; yes; 23152** |
| Koszul spaces = Ext of (26.6), all `(T, h)` | yes (100) | yes (554) | yes (692) | **yes (2854)** |
| components; `d² = 0` at parameters 1 | 432; yes | 3888; yes | 4847; yes | **27217; yes** |
| `d² = 0` over the Laurent ring (potential) | **yes** | **yes** | **yes** | **yes** |
| control (one component doubled): `d² ≠ 0` at | 8 targets | 14 | 14 | 15 |
| exactness (coinvariant criterion) | **all 180 states exact, `H_0 = L`** [after R26, E2: the coinvariant criterion proves exactness at the 178 states outside `supp L`; at the 2 support states its pattern `[1,4,6,4,1]` is only necessary — exactness there by Lemma 26.R1 below with R26's degree-wise check]; negative control (one component doubled): `d² ≠ 0` at 144 | — | — | not done: the run on 2 support + 4 random states had finished no state after 9 min and was stopped (overlap with another job, `26_logs/exactK_D5_w1_r4_stopped_overlap.log`); not rerun |
| time, memory | 2 s | 21 s, 0.45 GB | 42 s, 0.52 GB | 210 s, 2.2 GB |

*Comparison with round 5's complexes* (`23_data/kosz_{A3_w2,D4_w1,A4_w2}.json`; their summand states mapped to my types by the
isomorphism test of Prop. 26.3): the multiplicities of the pairs (type, h) agree exactly (100, 554, 692 summands). Isomorphism of
the complexes: both are linear (hence minimal) complexes of projectives; mine is exact with `H_0 = L` at all states for sl_4 ω_2
(above; at the two support states by Lemma 26.R1 [after R26, E2]), so for sl_4 ω_2 both are *the* minimal resolution and are
isomorphic [proved, given the two exactness checks — round 5's for its complex, and for mine the coinvariant check at 178
states plus R26's degree-wise check at the 2 support states; all at parameters 1]; for
D_4 ω_1, sl_5 ω_2 the same follows from 21 Lemma 4.4(b) given linearity (now 25 Cor. 25.7: Thm 26.12(d)). (Round 4's `closed_A3_w2.json` uses non-whole states
with other idempotents, so its states cannot be typed by Prop. 26.3; not compared.)

**Exactness at the support states [added after R26, E2].** The coinvariant criterion (23 Lemma 18.5, used by
`26_exactK.py`) proves exactness of `e_uP_•` only where `C ⊗_Λ κ` is acyclic (`C = e_uP_•`, `Λ` = the symmetric polynomials in
the dots of each colour at `u`). At a support state `u` of `L` it gives `dim H(C ⊗_Λ κ) = 2^r`, which is **necessary but not
sufficient**, even together with `H_0 = κ`, the bigraded Tor pattern and generic exactness (R26 §3.4′: over `κ[x,y,z]` the
minimal complex `Λ(−6) → Λ(−4)³ → Λ(−2)³ → Λ`, `d_1 = (x,y,z)`, `d_2 = (s_1, s_2, 0)` (two Koszul syzygies), `d_3 = (0,0,z)^T`
has all four properties and `H_1 ∋ [s_3] ≠ 0`). The script's own docstring says "a necessary condition"; round 1's text
claimed more. What suffices:
**Lemma 26.R1 (= R26's Lemma R26.1) [proved in R26; proof checked here].** Let `Λ` be a positively graded polynomial ring
with generators of degrees `a_1, …, a_r`, `C` a bounded complex of finitely generated graded free `Λ`-modules, and
`J ≥ a_1 + … + a_r`. If (i) `dim H_*(C ⊗_Λ κ) = 2^r` and (ii) in every internal degree `j ≤ J`, `H_*(C)_j = κ` for `(h, j) = (0, 0)`
and `0` otherwise, then `C` is a resolution of `κ` (in degree 0).
*Proof.* `H_0 = κ ⊕ H_0^{>J}` as `Λ`-modules (`Λ_+` maps degree 0 into degrees `a_i ≤ J`, where `H_0` vanishes except in degree 0).
The universal-coefficient spectral sequence `E²_{pq} = Tor_p^Λ(H_q(C), κ) ⇒ H_{p+q}(C ⊗_Λ κ)` (`C` is a bounded complex of
frees) preserves the internal degree. `Tor_p(κ, κ) = Λ^p(κ^r)` lives in internal degrees `≤ Σa_i ≤ J` and in the row `q = 0`;
everything else (`X_0 = H_0^{>J}`, `X_q = H_q` for `q ≥ 1`, all in degrees `> J` by (ii)) gives `Tor_p(X_q, κ)` in degrees `> J`
(Koszul resolution). So no differential connects the two parts, and the part `Tor_*(κ,κ)` (total `2^r`) survives. If some
`X_q ≠ 0`, take `q` minimal: `E²_{0,q} = X_q ⊗_Λ κ ≠ 0` (graded Nakayama; `X_q` is finitely generated and bounded below),
nothing enters it (sources `E_{r, q−r+1}` with `q−r+1 < q` vanish in degrees `> J`) and nothing leaves it (`p = 0`), so it
survives and `dim H(C ⊗ κ) > 2^r`, contradicting (i). So `H_0 = κ` and `H_{≥1} = 0`. ∎
Then `H_0(P_•)` is a quotient of `P'_c` (head `L`) with one-dimensional `e_u`-parts at the support states and zero elsewhere,
which is the character of `L` (computed, 20 §5), so `H_0(P_•) = L`.
*Applied to sl_4 ω_2* (`r = 4`, `a = (2, 2, 2, 4)`, `Σa_i = 10`) by R26 (own code, parameters 1): (i) `R26_exact.py coinv`:
`[1,4,6,4,1]` at both support states, the other 178 acyclic (`R26_logs/exact_A3_w2_coinv_all.log`); (ii) `R26_exact.py degree
--J 16` at both support states `W2 2 1 3 2 W2`, `W2 2 3 1 2 W2`: the finite complexes `(e_uP_•)_j`, `j ≤ 16`, computed exactly
(chain dimensions up to 2128 in degree 16), homology only `H_0 = κ` in degree 0 (logs
`R26_logs/exact_A3_w2_degree_J16_W2_2_1_3_2_W2.log`, `…_W2_2_3_1_2_W2.log`; I re-read both logs: "non-zero only at {0: {0: 1}}").
Since `16 ≥ 10`, **the sl_4 ω_2 complex is exact with `H_0 = L` at all 180 states** [computed (ℚ, parameters 1) + Lemma 26.R1].
(Independently, by Theorem 26.12(d) the same holds for every complex built by Construction 26.14 whose computation is
right; the direct checks are checks of the computation, §7.1.)
(`Σ dim B_2` and the relation counts equal 21 §4.2′ / F21c §12.1 — 555, 3961, 4832, **23152** — computed there from the brane.)
**sl_6 ω_2** (`26_logs/koszul_A5_w2_fast.log`, fast mode, 295 s, 2.75 GB): 561 types (`g_T` with 0/1/2/3 runs: 124/201/176/60),
5766 arrows, 62158 2-paths, 30749 relations, `rank = [q^2]C'` at every pair, `Σ dim B_2 = 31409` (= F21c), Koszul spaces = (26.6)
(4273, by `h` `1,15,42,118,207,367,481,619,573,619,…,1`), 43054 components, **`d² = 0` over the Laurent ring**, control fires
(22 targets). Data `26_data/kosz26_A5_w2.json`.
**sl_6 ω_3** (`checks/26_koszul3.py`, parameters 1; logs `26_logs/koszul3_A5_w3_*`): types = 1003 whole + 117 complements
(§1.7). For each complement `U` with source `s`: the multiplicities `c_T` of the earlier types in `Ag_s` from the Cartan
matrix; `c_T` independent elements `a_i ∈ (g_TAg_s)`, `b_j ∈ (g_sAg_T)` in balanced degree 0; `M = (a_ib_j) ∈ κg_T` (checked);
`ε_T = Σ b_j(M^{−1})_{ji}a_i`; `g_U = g_s − Σ ε_T` — all 117 idempotent and orthogonal to the `ε_T` (checked, 43 s). 147 whole
types use an `NH_3` run; the idempotent `r^{−3}x_i²x_{i+1}ψ_iψ_{i+1}ψ_i`-type candidate passing `g² = g` is used, offset 3.
All 13772 arrow pairs of `[q^1]C'` give a non-zero sandwich in degree `1 + o_T − o_U`. 180352 products of 2-paths (computed in
3 parts of ~60000 because klrw's memory grows ~35 KB per product; runs `…_killed_mem`, `…_v2/v3/v4_stopped_mem` kept);
91150 relations; **`rank = [q^2]C'` at every pair, `Σ dim B_2 = 89202` (= front 21 §13.6), Koszul spaces = Ext of (26.6) for
all `(T, h)` (12366, by `h` as P26.2), 170887 components, `d² = 0`**; control (one component doubled) fires at 17 targets.
By 21 Lemma 4.4(b) and 21 §13.6's linearity this is the minimal resolution of the sl_6 ω_3 cup, given that the brane resolves
`L` (22, 5 states) — built without the brane. Exactness not checked directly. [after R26, repair 7: superseded — by 25
Cor. 25.7 + 24 Lemma 24.3 + 21 Lemma 4.4(b) (Theorem 26.12(d)) it is the minimal resolution given the exact computation
(R26 §3.4 items 1–4); no brane and no direct exactness check is needed. Over the Laurent ring: §8.2; fibre checks: §8.3.]
**D_5 ω_1 is the first explicit complex over `A` for this cup** (round 5 had only sl_4 ω_2, D_4 ω_1, sl_5 ω_2): 2854 summands =
the terms of 21 §11.5, built without the brane.
*Why it is the minimal resolution* (given that `L` has a linear minimal resolution): 21 Lemma 4.4(b) [proved] says the
linear minimal resolution is `B ⊗_{B_0} K_• e_cover` for any basis of `B_1`; here `B_1`, `B_2` and the products are computed
exactly. Linearity is computed for D_5 ω_1 (21 §12), so for D_5 ω_1 the complex is the minimal resolution given that the brane
resolves `L` (22, 5 states). Independently, exactness is checked directly at sampled states (above). [after R26, repair 7:
superseded by Theorem 26.12 — linearity is 25 Cor. 25.7, the arrow quiver is connected (computed), so the complex is the
minimal resolution given the exact computation; the brane is not used. Direct checks at sampled states: §8.3.]
*Laurent lift.* The potential ansatz `Δ(T, h) = Δ_T + hQ` needs the right `Q`: the arrows into the cover are **not** all
congruent modulo the parameter lattice; with `Q` = the degree of the first of them (round 5's choice, and my first version)
96 / 612 arrows of sl_4 ω_2 / sl_5 ω_2 fell off the lattice (first runs; `26_logs/koszul_A4_w2.log` kept); trying every arrow
into the cover finds a `Q` with all arrows on the lattice in all cases run (`26_logs/koszul_A3_w2.log`, `koszul_A4_w2_v2.log`,
`koszul_D4_w1_fast2.log`, `koszul_D5_w1_fast.log`, `koszul_A5_w2_fast.log`).

## 5. The construction (Task 4)

**Construction 26.10.** *Input:* a simply-laced `g`, a minuscule `ω` (reds `W_ω`, `W_{ω*}`; black content `ω + ω*`).
*Output:* a complex of projective `A`-modules `P_•`, with every term `⊕ Ag ⊗ (vector space)` for explicit idempotents `g`
and every component an explicit element of `A`.
1. **Types.** (a) Enumerate the commutation classes of whole states: lexicographic normal forms built letter by letter with
   the necessary local filter H_loc (Thm 26.5(a)), then the exact test of Lemma 26.4 (degrees of all self-bijections;
   pure combinatorics). (b) Isomorphism classes by Prop. 26.3 (exact test inside the buckets of the invariant of
   `26_isocount.py`). (c) If their number is smaller than `dim(U(n⁻) ⊗ V(ω) ⊗ V(ω*))_0`, complete by Algorithm 26.9
   (states with `G_ss ∈ ℕ + qℕ[[q]]` and `d(s) = 1`; new type = complement `g_s − Σ ε_T`).
2. **Cartan matrix and terms.** `C'_{TU} = ⟨b_T, b_U⟩` from Lemma 26.1 (bilinear in the state expansions of the classes);
   cover = the class of `W_ω w W_{ω*}` (`w` a linear extension of the minuscule heap); multiplicities
   `E_U(t) = [C'(−t)^{−1}]_{U c}` (26.6).
3. **Arrows and relations.** Arrow pairs = `[q^1]C'`; arrow elements `α_{TU} = g_Tψ_wg_U` (first basis braid in degree
   `1 + o_T − o_U`); products of 2-paths; Koszul spaces `K_h e_c` (dims must equal (26.6)).
4. **The complex** `P_h = ⊕_T Ag_T ⊗ (K_h e_c)_T^*`, `d = Σ_α α ⊗ α^∨⌟` (+ Laurent monomials by a potential).

*Status of the claim "`P_•` is the minimal projective resolution of `L`":*

| ingredient | status |
|---|---|
| Lemmas 26.1, 26.2, 26.4 (series, double cosets, `q^0` coefficient) | **proved** (basis theorem, parabolic double cosets); [after R26] for the balanced `P'_s = Ag_s⟨N_s⟩` (E3), Lemma 26.4's "iff" with the parity condition (E4) |
| Prop. 26.2, 26.3 (whole ⇔ `[q^0]G_ss = 1`; isomorphism ⇔ `[q^0]G_st ≠ 0`, no shift for `P'`) | **proved**, using Webster's positivity (theorem, 24 Thm 24.2) |
| Thm 26.5(a): H_loc necessary | **proved**; Lemma 26.5′ (lex normal forms of whole states are whole, same runs) **proved** [after R26, E1; replaces the false Remark (iii)]; (b) sufficiency computed (all states of six blocks + D_5 ω_5, D_6 ω_1; normal forms of sl_7 ω_3), **false** in D_6 ω_6, E_6 ω_1, sl_8 ω_4 |
| (W): every type has a whole state | **computed true** for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, **D_6 ω_1**; **false** for sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6, E_6 ω_1, sl_8 ω_4 (§1.4) |
| Algorithm 26.9 / 26.9′ (complement types) | **proved correct** given positivity and (S) — (S) a **hypothesis** [after R26, E6; not "[lit]"], made unnecessary wherever the complements are built as explicit idempotents (sl_6 ω_3, D_5 ω_5; Thm 26.12); **complete** (reaches all simples) computed for sl_6 ω_3, D_5 ω_5, sl_7 ω_3 |
| (26.6) Ext from the Cartan matrix | **proved given linearity**; linearity computed in all cups with brane data (21 §§2, 12, 13), a theorem only at chamber types (24). [after R26, repair 7: linearity is a theorem at every type, 25 Cor. 25.7; with (F4) connectivity (computed) (26.6) is **proved** for every family of §7.1 — Thm 26.12(c)] |
| arrows one-dimensional, `B_2` generated by `B_1` | **computed** (sl_4 ω_2, D_4 ω_1, sl_5 ω_2 full; D_5 ω_1, sl_6 ω_2, sl_6 ω_3: arrows non-zero in the predicted degree, `rank B_1⊗B_1 → B_2 = [q^2]C'` everywhere) |
| Koszul complex = minimal resolution | **proved given linearity** (21 Lemma 4.4(b)); exactness checked directly: sl_4 ω_2 all states. [after R26: **proved** given the exact computation (Thm 26.12(d), with Cor. 25.7); the direct sl_4 ω_2 check is complete only with Lemma 26.R1 at the 2 support states (E2); sampled fibre checks for D_5 ω_1, sl_6 ω_2, sl_6 ω_3 in §8.3] |

**Costs (measured / estimated) for the threshold cases** (one core, Python + numpy; klrw through 23_laur):

| step | sl_8 ω_4 | E_6 ω_1 | D_6 ω_6 | E_7 ω_7 |
|---|---|---|---|---|
| strands; bijections per pair | 16+2; 3456 | 16+2; 6912 | 15+2; 3456 | 27+2; `2!3!4!6!5!4!3! ≈ 3.6·10^9` [after R26 §4: content of `2ω_7` = `(2,3,4,6,5,4,3)` in Bourbaki numbering (`ω_7 = ½(2,3,4,6,5,4,3)`, height 27 = `dim E_7/P_7`); the product is `3 583 180 800`, not `3.6·10^10` as first written] |
| 1(a) DFS (H_loc) normal forms / nodes / time | 120 683 / 4.7 M / 31 s | 91 007 / 3.5 M / 20 s | 46 027 / 1.7 M / 10 s | not run (≫ 10^9 nodes expected) |
| 1(a) exact filter | 12 min | 11 min | 4 min | impossible by enumeration of bijections; needs a DP / branch-and-bound over double cosets |
| 1(b) iso classes | 6.5 min | 7.5 min | 2 min | — |
| 1(c) completion: missing types | 32 703 | 10 553 | 10 184 | — |
| 1(c) candidates | block scan impossible (9·10^11 states); Algorithm 26.9′ (DFS for ≤ 2 defects + invariant-filtered summand search) not run at this size; sl_7 ω_3 (58 320 candidates, 3.7 M exact tests, 7 min, complete) is the largest done; extrapolated: ~10^6 candidates × ~100 filtered tests × 3456 bijections — hours in numpy, and completeness of the ≤ 2-defect candidate set is only observed | same | same | — |
| 2. Cartan matrix up to `q^{2N}` | `≈ 10^{10}` pairs × 3456 bijections — days in C, months in numpy | `2.6·10^9` pairs × 6912 | `1.1·10^9` × 3456 | — |
| 3. products of 2-paths | `~10^7` klrw products at 18 strands (D_5 at 10 strands: 3 ms each; sl_6 ω_3 at 11 strands with complements: 11 ms each, and klrw's memory grows ~35 KB per product, so the run must be split) — weeks | similar | similar | — |

*sl_7 ω_3* (between the reached and the threshold cases): all 7914 types are now known as combinations of state classes,
but Task 2 needs `C'` up to `q^{26}` for `7914²` pairs (`1.7·10^9` coefficients, 6.8 GB as int32; 144 bijections per pair) —
not attempted here; a chunked computation of the single column `C'^{−1}e_c` (26 passes over row blocks) is the obvious next step.
So the brane-free route reaches, at present, (W)-cases up to `~10^3` types completely (D_5 ω_1: explicit complex in 3.5 min),
the triple-colour case sl_6 ω_3 completely (types, terms — equal to 21 §13 type by type [after R26, E5: not "confirmed"] — and the explicit complex, 12366 summands), sl_7 ω_3
through step 1 (all 7914 types), and the threshold cases only through step 1(a)–(b).

## 6. Status

*[after R26: this is round 1's status, with the R26 corrections marked; the current status is ~~§12~~ **§12′** (round 4,
after R26b) at the end of the file.]*

**Proved** (full arguments above; standing facts: basis theorem (F1), parabolic double cosets, Webster's positivity
(24 Thm 24.2), and where stated (S) = self-dual simples — **a hypothesis, not [lit]** [after R26, E6]):
* Lemma 26.1 (graded dimensions `G_st = dim_q Hom(P'_s, P'_t)`, `P'_s = Ag_s⟨N_s⟩` [after R26, E3], from bijections), Lemma 26.2 (double-coset decomposition
  `G_st = Σ_D q^{δ(D)}H_D`), Lemma 26.4 (`[q^0]G_ss = 1` ⇔ `deg ψ_w + 2N_s > 0` off the run group; for `s ≠ t` with the parity condition, E4).
* Prop. 26.2: `s` whole ⇔ `[q^0]G_ss = 1` ("⇐" unconditional, "⇒" by positivity). Prop. 26.3: whole `s, t` give isomorphic
  balanced projectives `P'_s ≅ P'_t` ⇔ `[q^0]G_st ≠ 0`, and then without shift (positivity + the symmetry `G_st = G_ts`). Cor. 26.3′: the balanced
  normalisation of whole states is a positivity normalisation with symmetric Cartan matrix.
* Thm 26.5(a): H_loc is necessary for wholeness; ~~Remark (iii): H_loc is commutation invariant~~ [false, E1] — replaced by
  Lemma 26.5′: the lexicographic normal form of a whole state is whole with the same runs (so normal forms suffice).
* Lemma 26.6: under linearity, `E_U(t) = [C'(−t)^{−1}]_{U,cover}` (linearity: 25 Cor. 25.7, so Thm 26.12(c)).
* Lemma 26.7 (bar-invariant + `⟨x,x⟩ ∈ 1 + qℤ[[q]]` ⇒ `x = ±b_U`), Lemma 26.8, Algorithm 26.9 (complements) — given positivity
  and (S). Lemma 26.11 (sorted-thick invariants).
* [after R26] Lemma 26.R1 (R26's closing lemma for exactness at support states).

**Computed** (exact unless stated; scripts and logs in the sections):
* The criterion reproduces round 5's whole states and typing in all five cups; the H_loc normal-form enumeration + exact
  filter + invariant buckets reproduces the brute force in six blocks.
* **Whole-state classes vs simples (§1.4): equal for the five old cups and D_6 ω_1; deficits 117 (sl_6 ω_3), 76 (D_5 ω_5),
  1278 (sl_7 ω_3), 10184 (D_6 ω_6), 32703 (sl_8 ω_4), 10553 (E_6 ω_1).** Completion by complements closes the deficit
  exactly in sl_6 ω_3 (1120), D_5 ω_5 (1630) and — without a block scan — sl_7 ω_3 (7914).
* Task 2: (26.6) reproduces all Ext polynomials of the five cups type by type; **sl_6 ω_3 computed without the brane (02:26)
  and equal type by type to front 21's independent brane computation (1120/1120 footprints and Ext; 12366)** [after R26, E5:
  an independent computation, not a certified prediction, §3.0]; predictions
  P26.3 for D_5 ω_5 (20108) and D_6 ω_1 (14020; equal to 23's geometric model as a multiset).
* Task 3: brane-free Koszul complexes with exact `B_1`, `B_2`: sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (validation), **D_5 ω_1 (2854 summands),
  sl_6 ω_2 (4273) — `d² = 0` over the Laurent ring — and sl_6 ω_3 (12366; complements + `NH_3`; `d² = 0` at parameters 1)**;
  Koszul spaces = (26.6); `rank(B_1⊗B_1→B_2) = [q^2]C'` at every pair; exactness by the coinvariant criterion at the 178
  non-support states of sl_4 ω_2, and at its 2 support states by Lemma 26.R1 with R26's degree-wise check [after R26, E2].
* Numerical Koszulity (§3.5) in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3; totals = 23's `dim B^!` where known.

**Refuted / withdrawn.** P26.1 ("every type has a whole state") for sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6, E_6 ω_1, sl_8 ω_4
(holds only for D_6 ω_1). Thm 26.5(b) (H_loc sufficient) in D_6 ω_6, E_6 ω_1, sl_8 ω_4 (exchanges of two blocks of equal content).

**Open.** (1) A proof of H_loc-sufficiency in the cases where it holds, and the correct local criterion in general
(exchanges of two blocks of equal content). (2) Completion at threshold scale: Algorithm 26.9′ works without a block scan (sl_7 ω_3 complete),
but why every complement type sits at a state with ≤ 2 defects of size one is only observed (3 cases), and the cost grows to
hours (§5). [after R26b, round 4: **for D_6 ω_6 the algorithm stalls 160 types short** (§10.3) — so the ≤ 2-defect
completion is not complete in general; open, and the project's next task.] (3) The Cartan matrix at threshold scale (`10^9–10^10`
pairs). (4) Faster products for `B_2` at 16–18 strands. (5) Exactness at all states of the larger explicit complexes.
(6) Linearity (the hypothesis of (26.6) and of the identification Koszul complex = minimal resolution) beyond the chamber types.
[after R26: (6) **closed** by 25 Cor. 25.7; (5) is a check of the computation only (Thm 26.12(d)); sampled in §8.3.]

---------------------------------------------------------------------------------------------------------------------------

# Round 2 (appended 2026-11-30; §§0–6 above are unchanged — their labels are superseded where §7.4 says so)

## 7. What Corollary 25.7 changes

Front 25 proved, and R25 confirmed as a theorem modulo the cited literature: **for every simply-laced minuscule pair, over a
field of characteristic 0, the minimal graded projective resolution of the cup `L` is finite of length `2N` and linear at
every type in Webster's positive normalisation (Cor. 25.7), and `dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, L⟨2N⟩)` for every
finite-dimensional graded `Y` (CY).** It uses neither the brane nor property (S). Below: what this gives for the brane-free
construction, with the exact hypotheses that remain. Notation as in §1 and 21 §12.0 (`P⟨k⟩` has its generator in degree `k`).

### 7.1 Theorem 26.12 (the brane-free complex is the minimal resolution)

**Setting.** `A` = the project's algebra at non-zero parameters over a field `κ` of characteristic 0 (≅ `T̃^{(ω,ω*)}_{ω+ω*} ⊗ κ`
by rescaling, 21 Remark 1.2). [after R26b, R2] Precisely: `κ ⊇ ℚ` is any field and `p ∈ (κ^×)^m` any point of the parameters
`r_c, t_{cc′}, u_k`; `A = A_p` is the algebra at `p` (this includes `κ = ℚ(params)` with `p` the generic point). The stored
complexes are over `ℚ[params^{±1}]`; how they specialise is Lemma 26.15 and Corollary 26.16 in §7.1′ below. A *family* is a finite set `𝒯` of degree-0 idempotents `g_T ∈ e_{s_T}Ae_{s_T}` with integers
`o_T`; `P'_T := Ag_T⟨o_T⟩` is `Ag_T` regraded by its offset `o_T` (the balanced normalisation of §1: `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s =
P'_s ⊗ F_s` [after R26, E3; was "`Ae_s ≅ Ag_s ⊗ F_s`"], `o_T = N_{s_T}`, so that `Hom(P'_T, P'_U)_d = (g_TAg_U)_{d+o_T−o_U}`), and
`C′_{TU}(q) := dim_q Hom_A(P'_T, P'_U)`. Hypotheses:

* **(F1) positivity of the family:** `C′(q) ∈ I + qℤ_{≥0}[[q]]` entrywise, and `C′` is symmetric; [after R26b, E8(ii)] the
  content is `[q^{≤0}]C′ = I` (no negative powers, identity in degree 0) and symmetry — non-negativity of the higher
  coefficients is automatic, since they are dimensions of graded pieces of `Hom` spaces;
* **(F2) count:** `|𝒯|` = the number of graded simple `A`-modules up to shift (Webster: `dim` of the zero weight space of
  `U(n⁻) ⊗ V(ω) ⊗ V(ω*)`; 23 §10, [lit]);
* **(F3) cover:** ~~`c ∈ 𝒯` with `g_c = e_{s_c}`~~, `s_c = W_ω w W_{ω*}` (`w` a linear extension of the minuscule heap; run-free),
  and `L` is ~~the head of~~ [after R29: a quotient of] `Ae_{s_c}` ([lit] KIHRT 1309.3796 Lemma 7.3: `L_co` is the head of `P^{(0,2ρ^∨)}_{i_λ}`, R25 §2 E2;
  also computed, 20 §5); `L` is graded so that this head sits in degree 0; [after R26b, E8(iv)] KIHRT's projective
  `P^{(0,2ρ^∨)}_{i_λ}` ~~*is* `Ae_{s_c}`~~ [after R29: is the cyclotomic projective `T^+e_{s_c} = Ae_{s_c}/Γ_+e_{s_c}`, the image of
  `Ae_{s_c}` (as 27 §5.1′ says)]: KIHRT's position vector (their `κ`, not the field) `(0, 2ρ^∨(ω)) = (0, N)` (`N` =
  the number of black strands `= dim G/P`, 25 §2.0) places the first red strand left of all `N` black strands
  and the second right of them, `i_λ` is a reduced path, i.e. a linear extension `w` of the heap, and `⋆` turns KIHRT's
  right module into the left module ~~`Ae_{s_c}`~~ [after R29: `T^+e_{s_c}`] (25 ~~§2.7~~ [after R29: §2.6] step 3(e)); and only "`L` is a quotient of `Ae_{s_c}`" is used —
  (F1) makes `P'_c` indecomposable, so `L` is then its head;
  **[after R29, P-26.1] (F3′) cover — the form used from now on:** `c ∈ 𝒯` with `L` a quotient of `P′_c` (`L` graded so
  that this head is in degree 0) — equivalently `p_0([P′_c]) = v_{w_0ω} ⊗ v′_{ω*}` (`p_0` the cyclotomic projection), i.e.
  `[P′_c]` is the canonical basis element with Lusztig label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (R29 §§3.1, 3.3; 29 Prop. 29.3). When
  `s_c` is whole this is `g_c = e_{s_c}` (the old form); **the old form is unsatisfiable at D_6 ω_6, E_6 ω_1, sl_8 ω_4**, where
  `[q^0]G_{s_cs_c} = 2` and `Ae_{s_c} ≅ P′_c ⊕ Q` with `T^+ ⊗_A Q = 0` (R29 §3.1; at D_6 ω_6, `P′_c = P′_{32805}`, `Q = P′_{17033}`).
  (F3′) holds for every minuscule pair: `L` is a quotient of `Ae_{s_c}` (KIHRT Lemma 7.3), hence of exactly one of its
  indecomposable summands, the one surviving modulo `Γ_+` (R29 §3.1). Statements below that still say "(F3)" are to be
  read with (F3′);
* **(F4) connectivity:** the arrow quiver `{(T, U): [q^1]C′_{TU} ≠ 0}` is connected;
* **(F5) arrows:** `[q^1]C′ ≤ 1` entrywise, and for every arrow pair an element `0 ≠ α_{TU} ∈ g_TAg_U` of degree
  `1 + o_T − o_U` is given;
* **(F6) products:** the products `α_{TU}α_{UV}` are computed exactly in `A`; `R := ker(V ⊗_{B_0} V → B_2)` (`V` = span of the
  `α`), `K_0 = κe_c`, `K_1 e_c = V e_c`, `K_h e_c = (V ⊗ K_{h−1}e_c) ∩ (R ⊗ V^{⊗(h−2)} e_c)`; `P^K_h := ⊕_T P'_T⟨h⟩ ⊗ e_TK_he_c`
  with the Koszul differential `d(b ⊗ k) = Σ_a b·a ⊗ (a^∨ ⌟ k)` (right multiplication by the arrows).

**Theorem 26.12 [proved here, from Cor. 25.7 (theorem mod lit., R25), 21 Lemma 4.4 (proved), 24 Lemma 24.3 (proved),
Webster's positivity 24 Thm 24.2 [lit, characteristic 0] (added to this list after R26b, R1: it enters (b) through
Cor. 25.7 and through Lemma 24.3), the basis theorem, and (F2), (F3) [lit]]; refereed in R26b: a theorem after repairs
R1–R5, applied in round 4.** Under (F1)–(F6) — [after R26b, E8(i)] **(a)–(c) use only (F1)–(F4); (F5), (F6) enter only
in (d)** (this is how D_6 ω_1 and sl_7 ω_3, which have no complex, are used):
(a) `{P'_T}` is a complete irredundant set of indecomposable graded projectives up to shift, and the basic algebra
`B := End_A(⊕_T P'_T)^{op}` is non-negatively graded with `B_0 = ∏_T κe_T` (the family's grading is a positivity normalisation);
(b) the minimal projective resolution `P_•` of `L` is linear in this normalisation: `P_h = ⊕_U P'_U⟨h⟩^{e_{U,h}}`;
(c) `E_U(t) := Σ_h e_{U,h}t^h = [C′(−t)^{−1}]_{U c}` (26.6);
(d) `P^K_• ≅ P_•`; in particular `P^K_•` is exact in degrees `≥ 1` and `H_0(P^K_•) = L`.
[after R29, P-26.2] **The theorem is stated under (F3′)** (§7.1 above) in place of (F3); as first written it did not apply at
D_6 ω_6, E_6 ω_1, sl_8 ω_4 (hypothesis unsatisfiable there; nothing false was asserted). **The proof is unchanged:** (a), (b)
do not use (F3); (c) uses only "`L` is the head of `P′_c` in degree 0", which is (F3′); (d) starts the Koszul recursion at
`e_c` (`K_0 = κe_c`, the idempotent of `B` at the type `c`), again only (F3′).

*Proof.* (a) A graded decomposition of `P'_T` gives a non-trivial idempotent in `End(P'_T)_0`, which is `κ` by (F1); so
`P'_T` is indecomposable. If `P'_T ≅ P'_U⟨k⟩` for `T ≠ U`, there are non-zero `φ ∈ Hom(P'_T, P'_U)` of degree `k` and
`ψ ∈ Hom(P'_U, P'_T)` of degree `−k`, but by (F1) both degrees are `≥ 1`: impossible. Graded Krull–Schmidt holds for
finitely generated graded `A`-modules (`A` is locally finite and bounded below in each block), every indecomposable graded
projective is the projective cover of its simple head, and distinct `T` have distinct heads; by (F2) every simple is
reached. `B_{<0} = 0` and `B_0 = ∏κe_T` are (F1) read entrywise.
(b) By Cor. 25.7, `P_•` is linear in Webster's positive normalisation (offsets `c^W`). Ours (offsets `o`) is positive by (a),
and its arrow relation is symmetric by (F1) (`C′` symmetric). 24 Lemma 24.3 gives `c^W − o` constant on each connected
component of the arrow quiver; by (F4) it is one constant, ~~and it is 0 because `P_0 = P'_c` with `L` in degree 0 in both
normalisations (F3)~~ [after R26b, E7: that clause presupposed its conclusion and is not needed] and a global constant
shifts every summand equally, so linearity transfers from `c^W` to `o`. (Positivity of `c^W` — 24 Thm 24.2 — is a
hypothesis of Lemma 24.3, and Cor. 25.7 is itself proved from Thm 24.2 (25 §2.7 step 4): **this is where positivity is
used**, R26b E1. (F4) is used exactly here: on a disconnected quiver, different constants on different components could
make a linear complex non-linear.)
(c) Lemma 26.6 (proved in §3.1), whose only hypothesis was (b).
(d) Transport by the graded Morita equivalence `Hom_A(⊕P'_T, −)` to `B`-modules: `B` is locally finite with `B_0 = ∏κe_T`
(a), `V = B_1` (by (F5): `dim B_1(T,U) = [q^1]C′_{TU} ≤ 1` and `α_{TU} ≠ 0`), and `R` is the kernel of the multiplication
`B_1 ⊗ B_1 → B_2` (F6). The recursion of (F6) computes `⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j} e_c` (tensoring over `B_0` is exact
and commutes with intersections, so `V ⊗ K_{h−1} = ⋂_{i≥1} V^{⊗i}RV^{⊗j}`). By (b) the resolution is linear, and 21 Lemma
4.4(b) says that it is `B ⊗_{B_0} K_•e_c` with the Koszul differential; back in `A`, this is `P^K_•`. ∎

*What is computation and what is theory.* For a given case, (F1), (F4), (F5) and the products of (F6) are **finite exact
computations** (ℤ-coefficient series from the basis theorem; klrw products over `ℚ[params^{±1}]`); (F2), (F3) are [lit].
Everything else is theory. Consequently the checks run in round 1 and here — Koszul spaces = (26.6), `rank(B_1 ⊗ B_1 → B_2) =
[q^2]C′`, `d² = 0`, and exactness at sampled states — are **checks of the computation, not of the mathematics**: Lemma 4.4(a)
forces `dim e_TK_he_c = e_{T,h}`, `B_2 ⊇ B_1·B_1` has dimension `[q^2]C′` exactly when degree-2 generation holds (not needed),
the Koszul complex satisfies `d² = 0` by construction, and it is exact by (d). A failure of any of them would locate an
error in the code or in a klrw product. (Generation of `B_2` by `B_1` is *not* a hypothesis of (d); it was observed in every
case.)

*For whole types* `g_T = g_{s_T}` (divided powers), `o_T = N_{s_T}`, and (F1) is the combinatorial Cartan matrix of
Lemma 26.1 — symmetric by Lemma 26.1, positivity read off the exact series. *For complements* (Algorithm 26.9 made explicit)
`g_U = g_s − Σ_T ε_T` with `Aε_T ≅ (Ag_T)^{c_T}` (by construction: `ε_T = Σ b_j(M^{−1})_{ji}a_i` with `a_ib_j = M_{ij}g_T`), so
`Ag_s = Ag_U ⊕ ⊕_T (Ag_T)^{c_T}` up to shifts — precisely `P'_s = P'_U ⊕ ⊕_T (P'_T)^{c_T}` [E3] — and `[P'_U] = m_s − Σ c_Tb_T` in `K_0`: `C′` is again bilinear in Lemma 26.1's series, exact.
[after R26b, E8(iii)] *Orthogonality of the `ε_T` for different `T`* (needed for the direct sum; the code checks only
`g_U² = g_U` and `g_Uε = εg_U = 0` for `ε = Σ_T ε_T`). Each `ε_T` is idempotent by construction (`ε_T² = Σ b_j(NMN)_{jk}a_k = ε_T`,
`N = M^{−1}`, using `a_ib_l = M_{il}g_T` and `g_Ta_k = a_k`), and `ε = g_s − g_U` is idempotent because `g_U` is and
`g_sg_U = g_Ug_s = g_U`. In characteristic 0, idempotents `p_1, …, p_k` of a finite-dimensional space whose sum `p` is
idempotent are pairwise orthogonal: `rank p = tr p = Σ tr p_i = Σ rank p_i`, and `im p ⊆ Σ im p_i`, so the sum of the images
is direct and equals `im p`; then for every `v`, `p_jv ∈ im p` gives `p_jv = p(p_jv) = Σ_i p_ip_jv = p_jv + Σ_{i≠j}p_ip_jv`, and
directness forces `p_ip_jv = 0` for `i ≠ j`. Apply this to the right multiplications by the `ε_T` (degree 0) on each graded
piece `(Ae_s)_d`, which is finite-dimensional (finitely many states, basis theorem); right multiplication is faithful on
`Ae_s` (`x = e_s·x` for `x ∈ e_sAe_s`), so `ε_Tε_{T′} = 0` for `T ≠ T′`.
~~**No appeal to Webster's positivity theorem or to (S) is needed for (a)–(d) once the idempotents are explicit**~~ [after
R26b, E1: **false for positivity**.] Corrected statement: **(S) is not used** once the idempotents are explicit (round 1's
Lemmas 26.7–26.8 and Algorithm 26.9 used (S) to *find* the complements; the explicit idempotents certify them).
**Webster's positivity (24 Thm 24.2, characteristic 0) is used in (b)** — through Cor. 25.7, which is proved from
Thm 24.2 (25 §2.7 step 4), and through 24 Lemma 24.3, which needs Webster's normalisation to be positive — **and hence in
(c) and (d); (a) uses neither positivity nor (S).** (Characteristic 0 also enters the orthogonality argument just above;
there it could be replaced by an explicit check.)

### 7.1′ The Laurent ring and every parameter point; a certificate (added after R26b, repair R2)

R26b E2: Theorem 26.12 is a statement over a field; the stored complexes are over `ℚ[params^{±1}]`, and §§8.2, 9.1 concluded
"this complex **is** the minimal resolution" without saying what that means for a Laurent object or why every
specialisation is the minimal resolution. The referee's Lemma R26b.2 and its specialisation paragraph close this; both
are reproduced here with my line-by-line check.

**Lemma 26.15 (certificate; = R26b's Lemma R26b.2) [proved; checked line by line in round 4].** Let `κ ⊇ ℚ`, `p ∈ (κ^×)^m`,
and let a family satisfy (F1)–(F4), so that Theorem 26.12(a)–(c) hold. Write `B_1(T, U) := (g_TAg_U)_{1+o_T−o_U}`
(`= Hom(P'_T⟨h⟩, P'_U⟨h−1⟩)_0`, by `Hom(P⟨k⟩, P'⟨k′⟩)_d = (gAg′)_{d+k−k′}`). Let `X` be a complex with
`X_h = ⊕_T P'_T⟨h⟩ ⊗ E_h(T)` (finite-dimensional `E_h(T)`), `X_0 = P'_c`, such that
1. every component `P'_T⟨h⟩ → P'_U⟨h−1⟩` is right multiplication by an element of `B_1(T, U)`;
2. `d² = 0`;
3. for `h ≥ 1` the generator maps `ι_h : E_h(T) → ⊕_U B_1(T, U) ⊗ E_{h−1}(U)` (the components, written in a basis of `B_1`)
   are injective;
4. `dim E_h(T) = [t^h]E_T(t)` of (26.6) for all `T, h`.
Then `X ≅ P_•`, the minimal graded projective resolution of `L`. It needs neither the computed relation space `R` nor the
computed Koszul spaces to be right — only `d² = 0`, the components lying in `B_1`, injectivity (finite rank computations)
and the counts (26.6) (exact combinatorics).
*Proof (R26b §2.4, with the steps written out).* Transport by the graded Morita equivalence of the proof of Thm 26.12(d)
(it needs only (a): `⊕P'_T` is a progenerator) to `B = End(⊕P'_T)^{op}`; here `V := B_1` and `R := ker(μ : V ⊗_{B_0} V → B_2)` are
the **true** ones and `K_h := ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}` — (F5), (F6) are not assumed: `X_h = B ⊗_{B_0} E_h` with `E_h = ⊕_T E_h(T)` in internal degree `h`, and by 1 the differential maps
`E_h` into the degree-`h` part `B_1 ⊗_{B_0} E_{h−1}` of `X_{h−1}`; on generators it is `ι_h`, and `d(b ⊗ e) = b·ι_h(e)`.
Put `V = B_1` (Thm 26.12(a): `B_{<0} = 0`, `B_0 = ∏κe_T`; tensoring over the semisimple `B_0` is exact).
(i) *Embedding.* `j_0 : E_0 = κe_c → V^{⊗0}e_c` the identity; `j_h := (id_V ⊗ j_{h−1}) ∘ ι_h : E_h → V^{⊗h}e_c`. By 3 and exactness
of `V ⊗_{B_0} −`, every `j_h` is injective, and it is `B_0`-linear (respects the `T`-decomposition).
(ii) *The image lies in `R ⊗ V^{⊗(h−2)}`* (`h ≥ 2`). For `e ∈ E_h`: `0 = d²(e) = (μ ⊗ id)(id_V ⊗ ι_{h−1})ι_h(e) ∈ B_2 ⊗ E_{h−2}` (`μ` the
product `V ⊗ V → B_2`). Apply the injective map `id_{B_2} ⊗ j_{h−2}`: `(id ⊗ j_{h−2})(μ ⊗ id)(id ⊗ ι_{h−1}) = (μ ⊗ id_{V^{⊗(h−2)}})(id_V ⊗ id_V ⊗ j_{h−2})(id_V ⊗ ι_{h−1})
= (μ ⊗ id)(id_V ⊗ j_{h−1})`, so `(μ ⊗ id)j_h(e) = 0`, i.e. `j_h(e) ∈ ker(μ ⊗ id_{V^{⊗(h−2)}}) = R ⊗ V^{⊗(h−2)}` (exactness again).
(iii) *Induction.* `j_1(E_1) ⊆ Ve_c = K_1e_c`. If `j_{h−1}(E_{h−1}) ⊆ K_{h−1}e_c`, then `j_h(E_h) ⊆ V ⊗ j_{h−1}(E_{h−1}) ⊆ V ⊗ K_{h−1}e_c`,
and with (ii) `j_h(E_h) ⊆ (V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)}) e_c = K_he_c` (the recursion of (F6), §2.1 of R26b).
(iv) *Equality.* By 21 Lemma 4.4(a), `dim e_TK_he_c` is the number of degree-`h` generators at `T` of `P_h`; by Thm 26.12(b)
all generators of `P_h` have degree `h`, so this is `e_{T,h} = [t^h]E_T` (Thm 26.12(c)). With 4 and injectivity,
`j_h(E_h(T)) = e_TK_he_c` for every `T, h`.
(v) *Complexes.* The Koszul differential on `K_he_c ⊆ V ⊗ K_{h−1}e_c` is "the element itself, read in `V ⊗ K_{h−1}`", and
`(id_V ⊗ j_{h−1})ι_h = j_h`; so `id_B ⊗ j_• : X → B ⊗_{B_0} K_•e_c` commutes with the differentials on generators, hence is an
isomorphism of complexes of `B`-modules. By Thm 26.12(b) the resolution is linear, so 21 Lemma 4.4(b) identifies
`B ⊗_{B_0} K_•e_c` with `P_•`; back in `A`, `X ≅ P_•`. ∎
*My check.* Each step re-derived: (i) composition of injective maps; (ii) the identity of composites is the naturality of
`μ ⊗ −` in the second factor, and `ker(μ ⊗ id_W) = ker μ ⊗ W` for any `B_0`-module `W` (`B_0` semisimple); (iii) uses
`V ⊗ K_{h−1} = ⋂_{i≥1} V^{⊗i} ⊗ R ⊗ V^{⊗j}` (exactness, intersections commute with `V ⊗ −`), as in the proof of Thm 26.12(d); (iv)
needs `B_0`-linearity of `j_h`, true since `ι_h` is a sum over target types. No hypothesis beyond (F1)–(F4) and 1–4 is used;
in particular not (F5), (F6), and not the stored Koszul vectors. I found nothing to correct.

**Corollary 26.16 (specialisation of the stored Laurent complexes) [proved, given the static facts listed, which R26b
verified for every stored file].** Let `F` be a stored complex over `ℚ[params^{±1}]` for a family satisfying (F1)–(F4) with
`[q^1]C′ ≤ 1`, such that
(s1) for every type pair `(T, U)`, every component over `(T, U)` is `c_{xy}·α_{TU}` with `c_{xy} ∈ ℚ` and one Laurent element
   `α_{TU}` (the arrow with its potential monomial) whose coefficients in the KLRW basis are Laurent **monomials** (one per
   basis key);
(s2) `g_Tα_{TU} = α_{TU} = α_{TU}g_U` over the Laurent ring, and `α_{TU}` has degree `1 + o_T − o_U`;
(s3) `d² = 0` over `ℚ[params^{±1}]`;
(s4) the generator maps `ι_h`, written in the basis `{α_{TU}}`, are injective (these are matrices with entries `c_{xy} ∈ ℚ`);
(s5) the summand counts are (26.6);
(s6) the idempotents specialise: whole `g_T` are products of divided-power idempotents (`r_c^{−1}x_iψ_i`, `r_c^{−3}x^δψ_{w_0}`),
   defined at every `p`; for a complement, `a_ib_j = λ_{ij}g_T` with `λ_{ij}` a Laurent monomial and `M = D_αM_0D_β` (§9 step 2),
   so `M(p)` is invertible and `g_U(p)` realises the same `K_0` class `m_s − Σc_Tb_T`.
Then **for every field `κ ⊇ ℚ` and every `p ∈ (κ^×)^m`, the specialisation `F(p)` is the minimal graded projective
resolution of the cup `L` over `A_p`; the same over `ℚ(params)`.**
*Proof.* Evaluation `ℚ[params^{±1}] → κ` at `p` is a ring map compatible with the KLRW basis (the structure constants of `A`
lie in `ℤ[params^{±1}]`), so (s2), (s3) and the idempotent identities of (s6) hold at `p`. By (s6) the family at `p` has the same
`K_0` classes, hence the same `C′` (Lemma 26.1 is parameter-free and `C′` is bilinear in it): (F1), (F4) hold at `p`; (F2),
(F3) [lit] hold at every non-zero parameter point. `α_{TU}(p) ≠ 0` by (s1) (a non-zero monomial on each basis key), and
`dim B_1(T,U) = [q^1]C′_{TU} = 1`, so `α_{TU}(p)` is a basis of `B_1(T,U)(p)`; in this basis `ι_h(p)` is the same rational matrix
as at `p = 1`, injective over `κ` by (s4) (rank over `ℚ` = rank over `κ`). With (s5), Lemma 26.15 applies at `p`. ∎
The static facts (s1), (s4), (s5) and the levels/targets are verified by R26b (`R26b_static.py`, R26b §5.1) for **every**
stored Laurent file: `kosz26_A3_w2.json`, `kosz26_D4_w1.json`, `kosz26L_D4_w1.json.gz`, `kosz26_A4_w2.json`, `kosz26_D5_w1.json(.gz)`,
`kosz26_A5_w2.json(.gz)`, `kosz26L_A5_w3.json.gz`, `kosz26L_D5_w5.json.gz` (e.g. D_5 ω_5: 318 706 / 318 706 components a rational
multiple of their pair's arrow, one monomial per key, injectivity at all 9160 `(T, h)` blocks). [after R26b's final report,
R7] **(s2), (s3) and the idempotents of (s6) are reproduced by R26b completely, not by sampling, for seven files**
(`R26b_full.py`, `R26b_compl.py`; R26b §§5.4–5.5, §6(ii)): all stored idempotents `g² = g`, every arrow in `g_TAg_U` of degree
`1 + o_T − o_U`, `d² = 0` exactly over `ℚ[params^{±1}]` at **every** source, `rank(B_1⊗B_1→B_2) = [q^2]C′` at every pair and
the referee's own Koszul recursion equal to the stored counts at every `(T, h)` — for `kosz26_A3_w2.json` (93 sources),
`kosz26L_D4_w1.json.gz` (544), `kosz26_A4_w2.json` (681), `kosz26_D5_w1.json` (2841), `kosz26_A5_w2.json` (4257),
`kosz26L_A5_w3.json.gz` (12 344 sources; all 117 complement idempotents, C0–C4) and `kosz26L_D5_w5.json.gz` (20 081 sources,
138 220 rank pairs, 12 291 Koszul blocks; all 76 complement idempotents, C0–C5). Not fully re-checked by a referee:
`kosz26_D4_w1.json` (the older twin of the D_4 ω_1 file; static checks only) and `kosz26p1_A5_w3.json(.gz)` (R26's
300-source `d²` sample only; superseded by the Laurent file). (s6) by construction (§§4, 8.2, 9). `kosz26p1_A5_w3.json(.gz)` (parameters 1, no Laurent monomials)
gives the statement at `p = 1` only. **So, in the sense of Corollary 26.16, the stored files are the minimal resolution at
every parameter point of every field of characteristic 0** — conditional on Cor. 25.7, (F2), (F3) [lit] and **the
correctness of klrw's implementation of the KLRW products** (used by every computation, 26's and the referees'; an error
there would be common to all); every *other* computation it needs is reproduced independently and completely — the
combinatorics (types, `C′`, (F4), terms) by R26, the idempotents, arrows, `d²`, ranks and Koszul spaces by R26b — for the
seven files above (R26b §6(ii) verdict; per-case table in §12′).

### 7.2 Proposition 26.13 (self-duality of the types; palindromic Ext type by type)

Let `⋆` be the flip anti-involution (fixes every `e(s)`, 24 §3.1; 25 §2.0), `M^⊛ = D(M)` through `⋆`, and for each type `U`
let `U^⋆` and `k_U` be defined by `L_U^⊛ ≅ L_{U^⋆}⟨k_U⟩`.

**Proposition 26.13 [proved here, from Cor. 25.7 (CY) and linearity; R26b: (a) a theorem (for every minuscule pair, see the
Remark), (b) a theorem after repair E4, (c) after repair E5 — both applied in round 4].** In the setting of Theorem 26.12:
(a) `L^⊛ ≅ L` (no shift);
(b) for every `U` with `E_U ≠ 0`: `k_U = 0` and `E_{U,h} = E_{U^⋆,2N−h}` for all `h`;
(c) `U^⋆ = U` for every whole type, and for every complement type whose earlier types (in the order of Algorithm 26.9)
are all `⋆`-fixed; hence, for the families of §§1.7, 4 built from whole states by explicit complements, **every type is
`⋆`-fixed, `L_U^⊛ ≅ L_U` for every `U` that occurs, and `E_U(t) = t^{2N}E_U(t^{−1})`** (palindromic about `t^N`).
In particular property (S) of 24 §3.1 holds for every simple of the block in every case where the family of 26 exists and
every type occurs (computed: the five old cups, D_6 ω_1, sl_6 ω_3; D_5 ω_5 in §9).
*Proof.* (a) `g_c = e_{s_c}` is `⋆`-fixed and `e_{s_c}L^⊛ = D(e_{s_c}L)`; `e_{s_c}L = Hom(P'_c, L) = End(L) = κ` sits in degree
0, so `Hom(P'_c, L^⊛) ≠ 0` in degree 0 and the simple module `L^⊛` is the head of `P'_c` unshifted, i.e. `L`. (This replaces the
computed support of `L` used in 25's parenthetical, R25 E2.) [after R26b §3(a), sharper:] `End(L) = κ` is not needed:
`e_{s_c}L = ⊕_j Hom(P'_c, L⟨j⟩)` is concentrated in degree 0 because `P'_c` is the projective cover of `L` ((F1)+(F3)) and
`L⟨j⟩ ≇ L` for `j ≠ 0` (`L` is finite-dimensional); so `L^⊛` (simple) is a degree-0 quotient of `P'_c`, i.e. `L`.
[after R29, P-26.3 — the first line uses `g_c = e_{s_c}`, which fails at D_6 ω_6, E_6 ω_1, sl_8 ω_4 (§7.1 (F3′)); the gap is
closed without it:] `e_{s_c}` is `⋆`-fixed, `e_{s_c}L^⊛ = D(e_{s_c}L)`, and `e_{s_c}L = Hom(Ae_{s_c}, L)` is `κ`, in degree 0 (`L` a
quotient of `Ae_{s_c}`, (F3′), and exactly one indecomposable summand of `Ae_{s_c}` has head `L`, the others having heads not
killed by `Γ_+`, R29 §3.1). So `L^⊛` is a degree-0 simple quotient of `Ae_{s_c}`, i.e. `L` or the head of another summand; the
latter is not killed by `Γ_+`, while `L^⊛` is (`⋆` preserves `Γ_+`, the ideal generated by the idempotents of the states with
a black strand left of the first red strand — `⋆` fixes every `e(s)`); so `L^⊛ ≅ L`. (Also 30 Cor. 30.8(b), 30.10(a).) **(a)
holds for every minuscule pair.**
*Remark [after R26b, optional point].* (a) holds **for every minuscule pair**, with or without a family: it uses only that
`L` is a quotient of `Ae_{s_c}` (KIHRT Lemma 7.3) ~~and that `Ae_{s_c}` is indecomposable (then `L` is its head)~~ [after R29: and the
argument just given]. `s_c` is always
run-free (`w` is a reduced word, so no two equal adjacent letters), and `Ae_{s_c}` is indecomposable whenever `s_c` is whole
(`[q^0]G_{s_cs_c} = 1`, Prop. 26.2) ~~— true in every computed case~~ [after R29: **false in general** — `s_c` is **not** whole
at D_6 ω_6, E_6 ω_1, sl_8 ω_4 (`[q^0]G_{s_cs_c} = 2`; 29 §4.9, R29 §3.1), where `Ae_{s_c}` has two non-isomorphic indecomposable
summands; whole in the nine other computed cases]. So 25's "computed, not proved" normalisation `k = 0` (R25
E2) is a theorem ~~wherever `s_c` is whole~~ [after R29: for every minuscule pair, by the repaired proof of (a)], modulo (F3) [lit] (in the part "`L` with `e_{s_c}L` in degree 0 is `⊛`-self-dual"; see §12′ for the part that is Webster's normalisation).
(b) [after R26b, E4: the first sentence below was not a proof] ~~`⊛` is an exact contravariant auto-equivalence of
finite-dimensional graded modules with `(Y⟨a⟩)^⊛ = Y^⊛⟨−a⟩`, so `Ext^k(X, Y) ≅ Ext^k(Y^⊛, X^⊛)`~~ — that gives the statement
for Yoneda Ext *in the subcategory of finite-dimensional modules*, which is not a priori the `Ext_A` (projective resolutions
in `A`-gmod) used by Cor. 25.7 and Thm 26.12. **Ext-duality, proved via Tor (R26b E4):** for a graded right module `M` and a
graded left module `X`, `Hom_A(X, DM) ≅ D(M ⊗_A X)` (adjunction; `D` = graded dual, exact), so with a projective resolution of
`X`: `Ext^k_A(X, DM) ≅ D Tor_k^A(M, X)`; resolving `M` instead, `Ext^k_{A^{op}}(M, DX) ≅ D Tor_k^A(M, X)`. For finite-dimensional
`Y`, `Y = D(DY)`, hence `Ext^k_A(X, Y) ≅ D Tor_k^A(DY, X) ≅ Ext^k_{A^{op}}(DY, DX)`, and the anti-involution `⋆` identifies right
with left modules, `(DY)^⋆ = Y^⊛`: **`Ext^k_A(X, Y) ≅ Ext^k_A(Y^⊛, X^⊛)`** (graded version identical, `(Y⟨a⟩)^⊛ = Y^⊛⟨−a⟩`).
Used below with `X = L_U⟨j⟩`, `Y = L⟨2N⟩`, both finite-dimensional. By (CY) and (a), for all `h, j`:
`dim Ext^h(L, L_U⟨j⟩) = dim Ext^{2N−h}(L_U⟨j⟩, L⟨2N⟩) = dim Ext^{2N−h}(L⟨−2N⟩, L_{U^⋆}⟨k_U − j⟩) = dim Ext^{2N−h}(L, L_{U^⋆}⟨k_U − j + 2N⟩)`.
By linearity (Theorem 26.12(b)) the left side is `δ_{jh}E_{U,h}` and the right side is `δ_{k_U−j+2N, 2N−h}E_{U^⋆,2N−h}`. If
`E_{U,h} ≠ 0` for some `h`, taking `j = h` forces `k_U = 0`; then both sides agree for all `h`.
(c) `Hom(Ag, L_V^⊛) = gD(L_V) = D(⋆(g)L_V)` for an idempotent `g`. `⋆(g_s)` is a primitive idempotent of `e_sAe_s` (⋆ is an
anti-automorphism) with `A⋆(g_s)` an indecomposable summand of `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s` [E3], hence `A⋆(g_s) ≅ Ag_s⟨k⟩` by Krull–Schmidt
(a shift can occur: in `NH_2`, `x_1ψ` and `ψx_1` differ by `⟨2⟩`). So `{V : gL_V^⊛ ≠ 0} = {V: Hom(A⋆(g), L_V) ≠ 0}` = the set
of head types of `Ag`. For `g = g_s` whole this set is `{U}`, so `L_U^⊛` is `L_U` up to shift: `U^⋆ = U`. For a complement,
`Ag_s = Ag_U ⊕ ⊕_T(Ag_T)^{c_T}`; `⋆` permutes the head types `{U} ∪ {T: c_T > 0}` of `Ag_s`, fixes the `T` by assumption, so
fixes `U`. Induction along the order of Algorithm 26.9; then (b). ∎
[after R26b, E5: the complement step above used `H(A⋆(g_s)) = H(Ag_s)`, which for a non-primitive `g_s` was not justified
("`A⋆(g_s)` is an indecomposable summand" was shown only for whole `s`).] **Repaired argument (for whole types and
complements alike): use `g = e_s`.** `⋆(e_s) = e_s`, so `Hom(Ae_s, L_V^⊛) = D(e_sL_V)`; hence `V^⋆ ∈ H(Ae_s)` ⟺
`Hom(Ae_s, L_{V^⋆}) ≠ 0` ⟺ `Hom(Ae_s, L_V^⊛) ≠ 0` ⟺ `e_sL_V ≠ 0` ⟺ `V ∈ H(Ae_s)`: `⋆` permutes the set `H(Ae_s)` of head
types of `Ae_s`. And `H(Ae_s) = H(Ag_s)` because `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s` [E3]. For whole `s`, `H(Ag_s) = {U}`, so `U^⋆ = U`; for
a complement `U` with source `s`, `H(Ag_s) = {U} ∪ {T : c_T > 0}` (the `ε_T` are orthogonal, §7.1), the `T` are `⋆`-fixed by
induction along the order of Algorithm 26.9, so the bijection `⋆` of `H(Ae_s)` fixes `U` too. ∎

*Consequence for the threshold computations (§10):* the column `E` needs to be computed only for `h ≤ N`; the totals by `h`
are palindromic unconditionally (`Σ_U E_{U,h} = Σ_U E_{U^⋆,2N−h}`, `⋆` a bijection) [after R26b, E9: this holds for the
**true** Ext table (Cor. 25.7 + (b)); the **computed** totals of a family whose complements are not explicit idempotents —
sl_7 ω_3 — equal the true ones only if its complement classes are right, i.e. given (S); so for sl_7 ω_3 the palindromic
completion of the totals above `h = 13` is also "given (S)"], type by type for every `⋆`-fixed type —
which, for complements found only combinatorially (Algorithm 26.9′, no idempotent), I can claim only given (S) (a
**hypothesis** [after R26, E6; was "[lit]"]) (or Lemma 26.7–26.8's identification, which uses (S) anyway).

### 7.3 Label updates for §§0–6 (round 1's statements)

| statement (round 1) | old label | **new label** |
|---|---|---|
| Lemma 26.6 / (26.6), `E_U = [C′(−t)^{−1}]_{Uc}` | proved given linearity | **proved** (Thm 26.12(c)) for any family satisfying (F1)–(F4); hypothesis "linearity" removed |
| P26.2 (sl_6 ω_3 terms, 12366) | prediction, confirmed against front 21 [after R26, E5: an independent computation agreeing with 21 §13; its prediction status cannot be certified, §3.0] | **theorem** given the exact computation of §§1.7, 3 (family: 1003 whole + 117 complements, explicit idempotents in §4/§8) and (F2), (F3) [lit] |
| P26.3 D_6 ω_1 terms (14020) | prediction under linearity | **proved** given the exact computation (all 1624 types whole; (F1), (F4) computed) and (F2), (F3) [lit] |
| P26.3 D_5 ω_5 terms (20108) | prediction under linearity | **proved** given the exact computation, (F2), (F3), and the identification of the 76 complements by Lemma 26.7 (positivity + (S), a hypothesis [after R26, E6]); **without (S)** once the explicit idempotents of §9 are built (built and checked over the Laurent ring in round 2, §9; so: **without (S)**) |
| P26.3 D_6 ω_1 / five old cups / D_5 ω_1 / sl_6 ω_2 (all types whole) | — | [after R26] **neither (S) nor a brane is used**: theorem given the exact computation (enumeration, (F1), (F4)) and (F2), (F3) [lit] |
| (26.6) in the five old cups, type by type | computed (= KLRW data) | **proved** (Thm 26.12) given the computation |
| §4: "Koszul complex = minimal resolution" (D_5 ω_1, sl_6 ω_2, sl_6 ω_3) | proved given linearity (and "given that the brane resolves `L`") | **proved** (Thm 26.12(d)) given the exact computation of `B_1`, the products in `B_2` and (F2), (F3) [lit]; the brane is not used |
| §4 exactness checks | the only direct evidence | checks of the computation (§7.1); results in §8 |
| §3.5 numerical Koszulity | necessary condition for Koszulity of `B′` | unchanged (Cor. 25.7 is about `L` only, not the other simples) |
| §5 table row "(26.6) … linearity computed in all cups with brane data, a theorem only at chamber types" | — | **theorem at every type** (Cor. 25.7) |
| §6 Open (6) "Linearity beyond the chamber types" | open | **closed** by Cor. 25.7 |
| (S) for the types of 26's families | [lit], used in Lemmas 26.7–26.8 [after R26, E6: the "[lit]" was wrong; (S) is a hypothesis in the project] | **proved** for every type that occurs (Prop. 26.13), whole types always (for those that occur); a hypothesis for complements without explicit idempotents (sl_7 ω_3, D_6 ω_6) |
| [after R26b, R7] the stored complexes `kosz26_A3_w2.json`, `kosz26L_D4_w1.json.gz`, `kosz26_A4_w2.json`, `kosz26_D5_w1.json(.gz)`, `kosz26_A5_w2.json(.gz)`, `kosz26L_A5_w3.json.gz`, `kosz26L_D5_w5.json.gz` | "is the minimal resolution" (by Thm 26.12(d), over a field, given 26's computation) | **the minimal resolution at every `p ∈ (κ^×)^m`, every `κ ⊇ ℚ`, and over `ℚ(params)` (Cor. 26.16) — a theorem given Cor. 25.7, Thm 24.2, (F2), (F3) [lit] and the correctness of klrw's products; every other computation reproduced independently and completely (combinatorics: R26; idempotents, arrows, `d²` at all sources, ranks, Koszul spaces: R26b)**. `kosz26_D4_w1.json` (older twin) and `kosz26p1_A5_w3.json(.gz)` (parameters 1): static checks / R26's sample only |

(F4) — connectivity of the arrow quiver — **computed** for all eight families with a Cartan matrix: sl_4 ω_2, D_4 ω_1,
sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5, D_6 ω_1: one component each (`checks/26_connect.py`, log
`26_logs/connect.log`; (F1) re-checked there up to `q^2`, and up to `q^{2N+2}` in `26_terms.py`).

## 8. The open checks of round 1 (Task 1)

### 8.1 sl_6 ω_3 against front 21's minimal model, envelope by envelope [computed, exact]

`checks/26_envcompare.py` (log `26_logs/envcompare_A5_w3.log`; inputs: front 21's `21_data/r8_types_A5_w3.json`, the brane's
vertex list `22_data/brane_A5_w3.json.gz`). Every brane vertex `v` sits at position `a_v = −eq_v[0] = h_v` (all 10240). For a
type `T` and an envelope `k`, the class of the envelope's vertices in `K_0`, `Σ_{v∈k} (−1)^{h_v}q^{a_v}[Ae_{s_v}]`, projected to
`T` by front 21's spans — which round 1 showed to be **exactly my decomposition of `Ae_s` into my 1120 classes** at every vertex
state (`26_compare_r8.py`, full footprints) — was compared with front 21's minimal model of envelope `k` alone:
* **all 8612 (type, envelope) pairs agree** (the per-envelope minimal models are the `K_0` classes of the envelopes,
  decomposed into my types);
* every per-envelope minimal model is linear (one offset `a − h` per type and envelope: 0 exceptions), so no cancellation
  inside an envelope;
* for all 1120 types the sum over the 20 envelopes of the per-envelope minimal models is the cup's minimal model (no
  cancellation between envelopes), and the multiset of these sums equals the multiset of my Ext polynomials.
So, envelope by envelope, front 21's minimal model is determined by my types and their decomposition of the vertex states,
and the cup's terms are the disjoint union of the envelopes' terms (types per envelope: 354, 404, 430, …, 457, …, 404, 354 —
symmetric under `k ↔ 19 − k`). What this does *not* compare: the differentials (my Koszul complex vs. front 21's minimal
model); ~~by Theorem 26.12(d) both are minimal resolutions of `L`, hence isomorphic~~ [after R26b, E6: Theorem 26.12 is
about 26's Koszul complex only] my complex is the minimal resolution by Theorem 26.12(d) and Corollary 26.16; front 21's
minimal model is a resolution of `L` because the sl_6 ω_3 brane is one (22 §R3.8: at parameters 1, given computed inputs,
among them the loader's re-check of `D² = 0` from the file, which had passed 6 of 8 slices when the session was stopped,
RELAUNCH.md item 4) — so, *given 22 §R3.8*, both are minimal resolutions of `L` and hence isomorphic; no explicit isomorphism
was computed.

### 8.2 `d² = 0` of the complexes with complements over the Laurent ring

**sl_6 ω_3 [computed, exact over `ℚ[params^{±1}]`]** (`checks/26_koszul4.py`, logs `26_logs/koszul4_A5_w3_part{0,1,2}.log`,
`…_assemble.log`, 05:52): the 117 complement idempotents rebuilt over the Laurent ring (all 435 multiplicities `c_T = 1`;
`a_ib_j` a Laurent monomial times `g_T`; `g_U² = g_U`, `g_Uε = εg_U = 0` over the Laurent ring); 13772 arrows, all
multidegree-homogeneous; 180352 products over the Laurent ring; 91150 relations, `rank = [q^2]C′` at every pair; Koszul spaces
= (26.6) for all `(T, h)` (12366); potential: all arrows on the parameter lattice; **12366 summands, 170887 components, `d² = 0`
over the Laurent ring and at parameters 1; negative control (one component doubled) non-zero at 17 targets.** Output
`26_data/kosz26L_A5_w3.json.gz`. This closes round 1's open check (parameters 1 only).
[after R26b, R2] **Meaning:** by Corollary 26.16 (whose static hypotheses (s1), (s4), (s5) R26b verified for this file:
170 887 / 170 887 components a rational multiple of their pair's arrow, injectivity at all 5430 `(T, h)` blocks), **for every
field `κ ⊇ ℚ` and every `p ∈ (κ^×)^m`, the specialisation of `kosz26L_A5_w3.json.gz` at `p` is the minimal graded projective
resolution of the sl_6 ω_3 cup over `A_p`; the same over `ℚ(params)`** — a theorem given Cor. 25.7, (F2), (F3) [lit] and
the correctness of klrw's products [label after R26b's final report, R7]: every computation it uses was reproduced
independently — types, `C′`, (F4), terms: R26 (and front 21's brane computation, type by type); all 117 complement
idempotents (C0–C4), all 13 772 arrows, `d² = 0` at all 12 344 sources exactly over the Laurent ring, `rank(B_1⊗B_1→B_2)` at
all 79 784 pairs (Σ 89 202), the Koszul recursion at all 7725 blocks: R26b (§§5.5, 6(ii)). (Superseded wording of round 4's
first pass: "not yet reproduced by a referee".)

### 8.3 Exactness at sampled states (fibre criterion)

`checks/26_fibre.py` (R24b Lemma R1, proved there): at a state `s`, `F_s = e_sP_• ⊗_{S_s} κ` (all left dots set to 0) is
computed from the dot-free basis braids `s → state(x)`, one klrw product `b·α` per (braid, arrow), ranks over `GF(2^31−1)`;
`dim F_s(P_x) = rank_{S_s} e_sAg_x` is combinatorial (`Ae_t = Ag_t ⊗ F_t` up to the shift `⟨N_t⟩` of E3, which does not
affect ranks). Acyclic `F_s` ⟺ `e_sP_•` exact; at cup states
the pattern `binom(n, k)` is the resolution pattern (Lemma R1(b),(c), total dimensions only). The negative control (one
component doubled) is evaluated in the same run at every state (`--neg`, products reused).
* **D_4 ω_1** (`kosz26L_D4_w1.json.gz`; `26_logs/fibre_D4_w1.log`, `…_neg.log`): both cup states `H(F_s) = binom(6,k)`, six
  random states acyclic, `D² = 0` everywhere; the control is detected at both states tested with it.
* D_5 ω_1, sl_6 ω_2 (35 k / 46 k products per state), sl_6 ω_3 (330 k per state): the first attempts were killed at a 1 GB cap
  (klrw's caches; `…_v1_killed_mem.log`); now with cache clearing, queued in `26_batch_round2.sh` at 6 GB, one at a time.
  ~~**Results pending at hand-back**~~ [superseded: results below, entered in round 4 from the logs].
* D_5 ω_5: ~1 M klrw products per state (21354 arrows × 48 braids), ≈ 3 h per state — not scheduled.

**In plain words (R26b §7, R3(b)): exactness is proved only at the 8 sampled non-support states — D_5 ω_1: 4, sl_6 ω_2:
4. At the 5 cup states (D_5 ω_1: 2, sl_6 ω_2: 3) the binomial pattern is only a necessary condition, not a proof of
exactness. At the 3 sl_6 ω_2 cup states the negative control was NOT detected, so those three lines test nothing by
themselves. "6 / 7 states, all exact" would overstate these runs.** They are author's runs (front 26), not reproduced
by a referee.

**Results (round 3's runs, entered in round 4 from the logs) [computed: parameters 1, ranks over `GF(2^31−1)`].** All runs
under the watchdog (6 GB), one at a time, negative control evaluated at every state in the same run (`--neg`: one component
of the stored complex doubled, products reused). States: all or a few cup states (= the states `W_ω w W_{ω*}` of the support
of `L`, `w` a linear extension of the heap) plus random states of the block (seed 1), labelled `[other]` in the logs.
| case, file | log | states tested | `H(F_s)` | `D² = 0` | negative control | cost |
|---|---|---|---|---|---|---|
| **D_5 ω_1**, `kosz26_D5_w1.json.gz` (2854 summands, 27 217 components; `n = 8`) | `26_logs/fibre_D5_w1.log` (08:13–08:34) | **2 cup states of 2** (`W1 1 2 3 4 5 3 2 1 W1`, `W1 1 2 3 5 4 3 2 1 W1`) + **4 random** (`2 4 1 3 5 1 3 W1 2 W1`, `2 3 1 3 4 5 1 W1 2 W1`, `1 4 5 3 2 1 3 2 W1 W1`, `5 3 2 1 2 1 3 W1 4 W1`) | cup: `binom(8,k)` = `1,8,28,56,70,56,28,8,1` at both; random: **0 (acyclic) at all 4** | at all 6 | component `1427 → 916` doubled: **detected at all 6** (`D² ≠ 0`; cup states `…,28,6,−1`, random `…,−2,−2,…`) | 35 296 products per state, 1306 s, 2.64 GB |
| **sl_6 ω_2**, `kosz26_A5_w2.json.gz` (4273 summands, 43 054 components; `n = 8`) | `26_logs/fibre_A5_w2.log` (08:35–09:25) | **3 cup states of 14** (`W2 2 1 3 2 4 3 5 4 W4`, `W2 2 1 3 2 4 5 3 4 W4`, `W2 2 1 3 4 2 3 5 4 W4`) + **4 random** (`3 4 2 4 5 1 3 W2 2 W4`, `2 3 2 4 4 5 1 W2 3 W4`, `2 4 5 4 2 1 3 3 W2 W4`, `5 3 2 1 3 2 4 W2 4 W4`) | cup: `binom(8,k)` at all 3; random: **0 (acyclic) at all 4** | at all 7 | component `2137 → 1345` doubled: **detected at the 4 random states; NOT DETECTED at the 3 cup states** (there `H` and `D² = 0` unchanged: the doubled component does not reach these fibres) | 46 128 products per state, 3021 s, 3.10 GB |
| **sl_6 ω_3**, `kosz26L_A5_w3.json.gz` (12 366 summands, 170 887 components; `n = 9`) | `26_logs/fibre_A5_w3.log` | 1 cup state (of 42) + 1 random | **NOT OBTAINED.** Round-4 rerun (17:03, same command, watchdog 6 GB): **killed by the watchdog at 6.00 GB after 10 742 s, no state finished** (`26_logs/fibre_A5_w3.log`); the round-3 run had been killed by the shutdown after 67 min, also with no state finished (`fibre_A5_w3_v2_killed_shutdown.log`). Not rerun with a larger limit (coordinator's instruction). | — | — | ≈ 330 k klrw products per state; > 3 h and > 6 GB before the first state finished |

*What these checks establish, given Theorem 26.12 (R26b §7; R26 §3.4′).* By Thm 26.12(d) and Corollary 26.16 the stored
complexes are the minimal resolution **as soon as 26's computation is right**; exactness needs no direct check. So these
runs are **checks of the computation** (the code, the klrw products, the stored files), **not of the theory**. Precisely:
* At a **random (non-support) state** `s`, an acyclic fibre **proves** that `e_sP_•` is exact (R24b Lemma R1(a)) — for the
  complex at parameters 1 over `ℚ`: the ranks of the projections `π_x` are combinatorial (exact) and a rank over `GF(p)` is
  at most the rank over `ℚ`, so `dim H_h(F_s ⊗ ℚ) ≤ dim H_h(F_s ⊗ GF(p)) = 0`. Established: **exactness at 4 + 4 = 8 sampled
  non-support states** (D_5 ω_1, sl_6 ω_2), with the negative control detected at each of them.
* At a **cup state** the pattern `H(F_s) = binom(n, k)` is **only a necessary condition** — not sufficient even together
  with `H_0 = κ`, the bigraded Tor pattern and generic exactness (R26's counterexample, §4 above). Sufficiency would need
  either Lemma R1(b) (`H(e_sP_•)` finite-dimensional, which follows only once *all* non-support states are acyclic — not
  checked) or Lemma 26.R1 (= R26's Lemma R26.1) with a degree-wise computation up to `J ≥ Σa_i` (`J = 22` for D_5 ω_1 and
  sl_6 ω_2; estimated ≥ 10^6-dimensional linear algebra per degree — not attempted). Moreover, for sl_6 ω_2 the negative
  control was **not detected at the cup states**, so those three lines test nothing by themselves. The cup-state lines are
  consistency checks only (and over `GF(p)` they give `dim H_h(F_s ⊗ ℚ) ≤ binom(n, h)`, no more).
* `D² = 0` at every tested state is implied by the global `d² = 0` over the Laurent ring (§§4, 8.2) and adds nothing new
  except that the loader and the fibre code agree with the stored file.

## 9. D_5 ω_5 — the first cup built with no brane at all (Task 2)

*Method* (`checks/26_koszul4.py`, Laurent version of 26_koszul3; batch `checks/26_batch_koszul4.sh`, logs
`26_logs/koszul4_D5_w5_*.log`). Types: the 1554 whole classes and the 76 complements of §1.7 (`26_data/canon_D5_w5.json`,
reproduced identically by `26_canon_fast.py`, §10.1). Everything over `ℚ[params^{±1}]` (23_laur), choices at parameters 1:
1. whole idempotents `g_T` (divided powers; 315 types with a run of length 3);
2. complement idempotents `g_U = g_s − Σ_T ε_T`, `ε_T = Σ b_j(M^{−1})_{ji}a_i`, with `a_ib_j = λ_{ij}g_T` checked to be a Laurent
   *monomial* times `g_T` and `M = D_αM_0D_β` (so `M^{−1}` is Laurent); `g_U² = g_U`, `g_Uε = εg_U = 0` over the Laurent ring;
3. arrows `α_{TU}` for the 21 354 pairs with `[q^1]C′ = 1` (first basis element in degree `1 + o_T − o_U` with a non-zero
   sandwich), multidegree-homogeneous (checked);
4. the 306 628 products of 2-paths over the Laurent ring (6 parts: klrw's memory grows per product);
5. assembly: relations, `rank = [q^2]C′`, Koszul spaces vs P26.3, Laurent monomials from a potential, `d² = 0` over the
   Laurent ring and at parameters 1, negative control.

*State at hand-back (05:58)* [superseded by §9.1 (round 3, 07:50): all steps done; and the whole D_5 ω_5 brane mentioned
at the end of this paragraph was stopped on cost (22 §R2.5b; RELAUNCH.md), so it gives no check]: step 1 done (1554 whole idempotents); **step 2 done: all 76 complement idempotents over the
Laurent ring pass every check (329 multiplicities, all `c_T = 1`)** (`26_logs/koszul4_D5_w5_part0.log`); step 3 running
(part 0); parts 1–5 reuse part 0's arrows (validated on D_4 ω_1: identical complex file). **Pending:** products, assembly
(`d²`, Koszul spaces vs P26.3), and `26_data/types_D5_w5.json` for front 23 (`26_typesjson.py D5_w5`, run automatically by
`26_batch_round2.sh` after the assembly). Independently checked already: the terms of P26.3 (20108, type by type,
palindromic, cover = `P(OGr(5,10))`) by `26_thresh.py` (§10.1), (F1) to degree 1 and (F4) (`26_logs/f4_D5_w5.log`), all 16
Schubert polynomials (`26_logs/schubert_validation.log`). The whole D_5 ω_5 brane is being built by the pipeline
(`22_logs/D5_w5_whole.log`) and will give an independent check.

### 9.1 Result (round 3, 07:50) [computed, exact over `ℚ[params^{±1}]`; all D_5 ω_5 steps without any brane]

Runs (all under the watchdog, one at a time; logs `26_logs/koszul4_D5_w5_part{0,…,5}.log`, `…_assemble.log`):
| part | products | time | peak memory |
|---|---|---|---|
| 0 (idempotents, arrows, products) | 51 438 | 1879 s | 5.76 GB |
| 1 / 2 / 3 / 4 / 5 (arrows of part 0) | 52 398 / 50 772 / 51 514 / 49 636 / 50 870 | 1254 / 1091 / 1123 / 758 / 802 s | 4.85 / 4.71 / 4.14 / 3.96 / 4.69 GB |
| assembly | — | 127 s | 2.18 GB |
Total 306 628 products = the number of 2-paths; no failure, no restart.
* **Idempotents (F1 made explicit):** 1554 whole `g_T` (315 with a run of length 3) and **76 complement idempotents over the
  Laurent ring**, 329 multiplicities, all `c_T = 1`, failed checks: none (part 0).
* **Arrows (F5):** 21 354 = the pairs with `[q^1]C′ = 1`; a non-zero element in degree `1 + o_T − o_U` for every pair ("none found
  at 0"), all multidegree-homogeneous.
* **Products (F6), relations:** 306 628 2-paths, 161 005 relations; `rank(B_1 ⊗ B_1 → B_2) = [q^2]C′` at every pair (exceptions:
  0; pairs with `B_2 ≠ 0` and no 2-path: 0), `Σ dim B_2 = 145 623 = Σ[q^2]C′`.
* **Koszul spaces at the cover: 20 108, `= E_U` of (26.6) for all `(T, h)`**, by `h` `1, 26, 109, 211, 496, 773, 1312, 1567, 2253,
  2103, 2406, 2103, 2253, 1567, 1312, 773, 496, 211, 109, 26, 1` (= P26.3).
* **Potential:** `Q` from the arrow `(877, 1312)` into the cover; arrows off the parameter lattice: 0; non-trivial Laurent
  monomials on 19 156 of 21 354 arrows.
* **The complex: 20 108 summands, 318 706 components; `d² = 0` over the Laurent ring (non-zero at 0 targets) and at
  parameters 1 (0); negative control (component `(8382, 6098)` doubled): non-zero at 48 targets (Laurent and parameters 1).**
* Output `26_data/kosz26L_D5_w5.json.gz` (4.7 MB, gzipped); `26_data/types_D5_w5.json` (`26_typesjson.py`, 0.67 MB): 1630
  types (1554 whole, 76 complements), 20 108 summands, summands per `(type, h)` read off the explicit complex = Ext of (26.6),
  **0 mismatches**.
*Status.* By Theorem 26.12(d) this complex **is the minimal projective resolution of the D_5 ω_5 cup** [proved, given this
exact computation and (F2), (F3) [lit]; Cor. 25.7] — [after R26b, R2] precisely, by Corollary 26.16: **for every field
`κ ⊇ ℚ` and every `p ∈ (κ^×)^m`, the specialisation of `kosz26L_D5_w5.json.gz` at `p` is the minimal graded projective
resolution of the D_5 ω_5 cup over `A_p`; the same over `ℚ(params)`**. [Label after R26b's final report, R7:] **the
stored file is the minimal resolution — a theorem given Cor. 25.7, (F2), (F3) [lit] and the correctness of klrw's
products; every computation it uses was reproduced independently and completely: types, `C′`, (F4), terms by R26 (own
completion, 1630/1630); all 76 complement idempotents (C0–C5, checked in `A`), all 1630 `g² = g`, all 21 354 arrows in
`g_TAg_U` of degree `1 + o_T − o_U`, `d² = 0` at all 20 081 sources exactly over `ℚ[params^{±1}]`, `rank(B_1⊗B_1→B_2) = [q^2]C′`
at all 138 220 pairs (so `B_2` is generated by `B_1`), and the referee's own Koszul recursion = the stored counts at all
12 291 `(T, h)` blocks, by R26b** (§§5.1–5.4 there; static facts of Cor. 26.16: 318 706 / 318 706 components a rational
multiple of their pair's arrow, one monomial per basis key, injectivity at all 9160 `(T, h)` blocks). Direct exactness at a
D_5 ω_5 state: not done (by anyone). In the round's own words: (F1) is the combinatorial Cartan matrix of the explicit family (whole
idempotents + explicit complements, so **(S) is not used**), (F4) computed (`26_logs/f4_D5_w5.log`), (F5), (F6) above. It is the
first cup whose minimal resolution was obtained with no brane at any step (types, terms and differential). The checks
(Koszul dimensions, rank, `d²`) are checks of the computation (§7.1). Not done: direct exactness at D_5 ω_5 states (fibre
criterion ≈ 1 M klrw products per state, §8.3).

### 9.2 Comparison with front 23's geometric result for D_5 ω_5 (blind on both sides) [computed; observed agreement]

*Timing.* My D_5 ω_5 numbers (types, Ext polynomials type by type, 20 108) are those of P26.3 (recorded 03:19, data
`terms_D5_w5.json` 03:17:08, committed 04:39); they were recorded here as final at 06:48 (RESUME NOTES, with the file's
sha256), and the complex of §9.1 (07:50) only adds the differential. I opened front 23's D_5 ω_5 result (`23 §23.5`,
`23_data/thr_D5_w5.json`, recorded 07:26:06) for the first time at 07:51. Front 23 states (23 RESUME NOTES, round 7, from
04:40) that it read none of 26's §7 ff. or `26_data/terms_*`, and knew only 26's round-1 total 20 108 (and §3.4 of round 1
gives the distribution by `dim K`, not the polynomials); its per-component Ext polynomials are `t^{codim}IP(K)(t²)` from the
geometry (cells mod 32003, hyperbolic stalks). Neither side used the other's per-type data.
*Front 23's state:* **partial** — 1479 of 1630 components found (cells of dim ≤ 8 complete; 9-cell 345/354; 10-cell 480/622),
IP for 1354 of them (26 distinct Ext polynomials, 12 072 summands).
*Comparison* (`checks/26_cmp23.py D5_w5`, log `26_logs/cmp23_D5_w5.log`; by multisets — 23's components carry no KLRW state,
so no type-by-type map exists for this cup):
| `dim K` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 26: types (Ext classes) | 16 (1) | 80 (1) | 170 (2) | 206 (2) | 315 (4) | 288 (4) | 255 (7) | 165 (5) | 108 (4) | 26 (2) | 1 (1) |
| 23: components found | 16 | 80 | 170 | 206 | 315 | 288 | 242 | 128 | 34 | 0 | 0 |
| 23: with IP (classes) | 16 (1) | 80 (1) | 170 (2) | 206 (2) | 315 (4) | 288 (4) | 208 (7) | 67 (4) | 4 (1) | 0 | 0 |
| Ext multisets | **equal** | **equal** | **equal** | **equal** | **equal** | **equal** | 23 ⊂ 26 | 23 ⊂ 26 | 23 ⊂ 26 | — | — |
* **For `dim K ≤ 5` (1075 components = 1075 types, 14 distinct Ext polynomials, 7608 summands) the two multisets are equal,
  polynomial by polynomial.** The number of components found per `dim K` never exceeds my number of types.
* For `dim K = 6, 7, 8` the 279 geometric components with IP form a sub-multiset of mine: **no geometric Ext polynomial outside
  my list, no multiplicity above mine** (0 exceptions); every geometric polynomial has the shape `t^z P(t²)`, `P` palindromic,
  `z + deg P = 10`, as Prop. 26.13 and Theorem 26.12 require of mine.
* Not comparable yet: the 151 unfound components (among them `X = OGr(5,10)` itself, `dim K = 10`, my cover type with Ext
  `P(OGr(5,10))`) and the 125 found without IP. Front 23's partial total 12 072 ≤ 20 108, as it must be.
So, as far as the geometric side reaches, the two independent routes agree; this is an observed agreement on 1354 of 1630
components (complete in `dim K ≤ 5`), not a type-by-type match.

## 12. Status (round 2; at hand-back, with jobs still running) [superseded by §12′ at the end of the file]

*[Round 4: §12′ now exists (it did not when R26b read this file, E3). Below, "Pending at hand-back" is out of date: the
D_5 ω_5 products, assembly and types JSON were done in round 3 (§9.1); the fibre checks of D_5 ω_1 and sl_6 ω_2 finished
(§8.3), sl_6 ω_3 was rerun in round 4 (§8.3); the D_6 ω_6 completion ran and **failed** (§10.3), its (F4) run was killed at
8 GB, its terms run aborted; the E_6 ω_1, sl_8 ω_4 completions were not run. "Proved" below is to be read with R26b's
repairs (§7.1, §7.1′, §7.2): positivity is used in Thm 26.12(b).]*

**Proved** (from Cor. 25.7 [theorem mod lit., R25], 21 Lemma 4.4, 24 Lemma 24.3, the basis theorem, and [lit]: Webster's count of
simples, KIHRT Lemma 7.3 for the cover):
* Theorem 26.12: for a family satisfying (F1)–(F6) (finite exact computations), the brane-free Koszul complex is the minimal
  resolution of `L`; (26.6) holds without any linearity hypothesis.
* Prop. 26.13: `L^⊛ ≅ L`; for every type that occurs, `L_U^⊛ ≅ L_{U^⋆}` without shift and `E_{U,h} = E_{U^⋆,2N−h}`; whole types and
  explicit complements are `⋆`-fixed; hence palindromic Ext type by type and (S) for those types.
* The kernel's algorithm (exact DP over used-label masks) and the edge lower bound (§10.1).

**Computed** (exact; scripts and logs in the sections):
* (F4) for all eight families with a Cartan matrix and for sl_7 ω_3 (one component each).
* sl_6 ω_3: per-envelope agreement with front 21 (8612/8612); **Laurent complex with complements, `d² = 0` over the Laurent ring**
  (12366 summands, 170887 components; control detected).
* sl_7 ω_3: **191 770 summands**, terms by `h` in §10.2; P26.4 holds (all types occur, parity, palindromic at `h = 11/13`, cover,
  all 35 Schubert polynomials).
* D_5 ω_5: complement idempotents over the Laurent ring (76, all checks pass); terms of P26.3 confirmed by a second program.
* Fast completion reproduces round 1 identically (76, 117, 1278).

**Pending at hand-back (queued, one heavy job at a time):** D_5 ω_5 products, assembly and types JSON; fibre checks for D_5 ω_1,
sl_6 ω_2, sl_6 ω_3; D_6 ω_6 completion at 8 GB (first prediction of P26.4), then its (F1)/(F4) and the terms `h ≤ 16` (resumable,
command in the RESUME NOTES); E_6 ω_1 and sl_8 ω_4 completions.

**Not done / blocked.** Full threshold complexes (klrw products, §11); full D_6 ω_6 terms in-session (estimated ≥ a day of CPU at
the measured kernel cost); E_6 ω_1 and sl_8 ω_4 terms (3–10× D_6); exactness at D_5 ω_5 states (≈ 3 h per state).

## 10. Terms at the thresholds without the Cartan matrix (Task 3)

### 10.0 PREDICTIONS P26.4, recorded 2026-11-30 05:20 — before any terms computation for these cases

(Honest timing: the completion run `26_canon_fast.py D6_w6` — which can refute the first bullet for D_6 ω_6 — was started at
05:19 (a first attempt at 05:08 was killed by the 1 GB cap before any result, `26_logs/canonfast_D6_w6_v1_killed_mem.log`);
I have seen none of its output beyond its first line. No terms computation for any case below has been run.)

Hypotheses: none beyond Theorem 26.12 / Prop. 26.13 and the literature they use; the predictions test the *computation*
(types, Cartan data, the solver), and the first bullet tests the completeness of Algorithm 26.9′'s candidate set.
| case | `G/P` | `N` | types predicted (= simples, Webster) | whole classes (round 1) | complements predicted from ≤ 2-defect candidates | cover Ext = `P(G/P)(t²)` (coefficients of `t^0, t^2, …, t^{2N}`) |
|---|---|---|---|---|---|---|
| sl_7 ω_3 | `Gr(3,7)` | 12 | 7914 | 6636 | 1278 (found in round 1) | `1,1,2,3,4,4,5,4,4,3,2,1,1` |
| D_6 ω_6 | `OGr(6,12)` | 15 | 32 948 | 22 764 | **10 184** | `1,1,1,2,2,3,3,3,3,3,3,2,2,1,1,1` (= `∏_{i=1}^{5}(1+q^i)`) |
| E_6 ω_1 | Cayley plane `E_6/P_1` | 16 | 50 604 | 40 051 | **10 553** | `1,1,1,1,2,2,2,2,3,2,2,2,2,1,1,1,1` |
| sl_8 ω_4 | `Gr(4,8)` | 16 | 97 301 | 64 598 | **32 703** | `1,1,2,3,5,5,7,7,8,7,7,5,5,3,2,1,1` (`= [8 choose 4]_q`) |

and, for every case: (i) all Ext coefficients `≥ 0`, and **every type occurs** (`E_U ≠ 0`); (ii) **parity**: each `E_U` is
`t^{z}P(t²)` (only one parity of `h`); (iii) **palindromic** type by type about `t^N` (Prop. 26.13: proved for whole types,
for complements given (S)) — tested on the levels `h = N−1` vs `N+1` (the solver computes `h ≤ N+1`); the totals by `h`
are then completed by palindromicity (unconditional for totals, Prop. 26.13 [after R26b, E9: for the *true* totals; the
*computed* totals of a family with complements found only combinatorially equal them only given (S)]); (iv) the cover's Ext polynomial as in the
table (the cover is the whole heap state; its column is `P(G/P)` by 24 Prop. 24.6 at the type of `L`); (v) the Schubert
types: by 24 Prop. 24.6, `2|W/W_P| − 1` types (`Irr T^±`) have `E = t^{codim X_w} IP(X_w)(t²)` — I have no independent `IP`
computation for these flag varieties, so (v) is recorded but will be tested only as far as `IP` is available (§10.4).
No prediction for the total number of summands (new numbers; front 23 is to predict them geometrically).

**OUTCOMES of P26.4 (entered after R26b, round 4; the predictions above are unchanged):**
| case | outcome |
|---|---|
| sl_7 ω_3 | **held** (§10.2): 7914 types, all occur; (i)–(v) as predicted; the terms are a theorem **given (S)** (R26b §6(iii)) |
| **D_6 ω_6** | **FAILED** in the first bullet: the completion stops at 22 764 + **10 024** = **32 788 of 32 948** (160 types missing; 38 candidates left with `d(s) > 0`), not 10 184 complements (§10.3, `26_logs/canonfast_D6_w6.log`, 08:02). G3 (≤ 2-defect candidates suffice) **refuted as sufficient** for D_6 ω_6. (i)–(v) **never tested**: the terms run on the incomplete family aborted at `h = 5` on negative coefficients, as its control must; `26_f4.py` was killed at 8 GB (§10.3). |
| E_6 ω_1, sl_8 ω_4 | **not tested** (completions not run) |

### 10.1 Method [algorithms proved correct; implementation validated]

*The kernel* (`checks/26_pairs.c`, called from `checks/26_kern.py`). For a pair of states `(s, t)` the numbers of
colour-preserving bijections `s → t` of each exponent `e = deg ψ_w + N_s + N_t ≤ θ` are computed **exactly** without
enumerating bijections: fill the positions of `t` from left to right with unused source labels of the right colour; placing
label `y` makes exactly the pairs `{x, y}` with `x` unused and left of `y` in `s` inverted, so the increment depends only on
the set of used labels (a bitmask) and `y`. A backward min-plus pass over the reachable masks gives the exact lowest exponent
and the least completion of every mask; a forward pass with counts keeps only (mask, partial degree) that can still end
`≤ θ` (exact pruning). The series `G_{st}` of Lemma 26.1 follows by multiplying with `1/((1−q²)^n R_s R_t)`.
*Edge bound* (a proved lower bound for the lowest exponent). For each pair of colour classes `e = {k, k′}` with crossing
degree 1 (adjacent colours, or `W_k`/`k`) and weights `λ_{k,e} = 1/deg(k)`:
`deg ψ_w = Σ_e [cross_e(w) − 2λ_{k,e} inv_k(w) − 2λ_{k′,e} inv_{k′}(w)]` (every same-colour inversion is shared among the edges
at its colour; pairs of non-adjacent different colours contribute 0), and each bracket depends only on the restriction of
`w` to the two-letter subwords, so `min_w deg ψ_w ≥ Σ_e T_e[subword_e(s)][subword_e(t)]` with `T_e` tabulated by brute force
over the restricted bijections (≤ 144 each). It needs every colour of multiplicity ≥ 2 to have an edge (true here).
*Validation* [computed]: kernel series = `26_terms.Pairing.series` (vectorised enumeration) on 2000 random pairs of D_5 ω_5
type states up to `q^{12}`, lowest exponents equal, edge bound never above the lowest exponent (`26_logs/kern_selftest_D5_w5.log`;
also 0 violations in 200 000 whole/candidate pairs). Speed (one thread): 3.4 µs per pair (D_5 ω_5, `θ = 10`), 19 µs (D_6 ω_6
random whole pairs, `θ = 15`); edge bound 11–17 ns per pair.

*Algorithm 26.9′ with the kernel* (`checks/26_canon_fast.py`; same mathematics as round 1's `26_canon_dfs.py`): exact
`[q^0]G_ss` and summand tests by the kernel at threshold 0, pairs pre-filtered by the edge bound and the sorted-thick
invariants inside the C loop. **Reproduces round 1's complements identically, in the same order and with the same
combinations**: D_5 ω_5 76 (2.4 s), sl_6 ω_3 117 (1.3 s), sl_7 ω_3 1278 (28 s; round 1: 437 s) (`26_logs/canonfast_*.log`).

*Terms without the Cartan matrix* (`checks/26_thresh.py`). With `b_U = Σ_s M_{sU} m_s` and `F_k = ME_k` (vectors over the
states), `E_h = −M^T z_h`, `z_h(s) = Σ_t Σ_{k<h} (−1)^{h−k} [q^{h−k}]G_{st} F_k(t)` (this is `E_h = −Σ_j(−1)^jC′_jE_{h−j}`,
Lemma 26.6/Thm 26.12(c), with `C′_j = M^TG_jM`). At level `h` only pairs with lowest exponent `≤ h − kmin(t)` contribute
(`kmin(t)` = first `k` with `F_k(t) ≠ 0`): edge filter, then the kernel at that threshold; nothing of size `|S|²` is stored,
the pair series are recomputed at every level. Checks built in: `E_h ≥ 0` (else abort), cover column = `P(G/P)(t²)`, and the
palindromic completion of the totals. *Validation* [computed]: `terms_D5_w5.json` and `terms_A5_w3.json` (round 1, full Cartan
matrix) reproduced **type by type** for all `h ≤ 2N` (1630/1630, 1120/1120; palindromic type by type; logs
`26_logs/thresh_{D5_w5,A5_w3}_validate.log`).
**[after R29, P-26.4] WARNING — the cover.** `26_thresh.py` (and `26_terms.cover_state`) takes as cover "the whole class
isomorphic to the cover state" `s_c = W_ω w W_{ω*}` (the unique whole class with lowest exponent `≤ 0` against `s_c`). This
presupposes that `s_c` is whole, i.e. (F3) in its old form; it is **wrong at D_6 ω_6, E_6 ω_1 and sl_8 ω_4**, where `s_c` is
not whole (`[q^0]G_{s_cs_c} = 2`) and the cover is the *other* summand of `Ae_{s_c}`, a non-whole type (D_6 ω_6: it picks
17 033; the cover is 32 805 — 29 Prop. 29.3, R29 §3.1). The scripts `26_*.py` are unchanged. **Use `29_thresh.py --cover T`**
(front 29; `T` = the cover type, given explicitly; `29_thresh.py` without `--cover` behaves like `26_thresh.py`), with `T`
chosen by (F3′) of §7.1: the type with `p_0(b_T) = v_{w_0ω} ⊗ v′_{ω*}`, i.e. Lusztig label `(ν, 0, ∅)` /
`1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (29 §4.9; R29 §3.1 computes `p_0` with `R29_qimage.py`). At the nine other computed cases `s_c` is whole
and the old choice is correct.

*Test of P26.4(v)* (`checks/26_schubert.py`, computed 05:47, logs `26_logs/schubert_*.log`). `IP(X_μ)` for all Schubert
varieties of the minuscule `G/P` from the parabolic Kazhdan–Lusztig basis of the module induced from the trivial `H_J`-module
(Soergel's conventions; left action on the orbit `W·ω`; `IP(X_μ) = Σ_ν q^{ℓ(ν)}P_{ν,μ}(q)`). Checks: Gr(2,4) gives the singular
divisor `1 + 2q + 2q² + q³` ✓; against round 1's data (scratchpad reruns of `terms_{A5_w3,D5_w5}`): **Gr(3,6) 20/20, `OGr(5,10)`
16/16** Schubert polynomials `t^{N−ℓ(μ)}IP(X_μ)(t²)` occur among the Ext polynomials with multiplicity ≥ 2 (top cell ≥ 1),
as 24 Prop. 24.6 says (`26_logs/schubert_validation.log`). (Also a cheaper partial version in `26_termscheck.py`: only the
rationally smooth `X_μ`, for which `IP = P` by Carrell–Peterson: Gr(3,6) 10/10, `OGr(5,10)` 8/8.) The `IP` lists for
`OGr(6,12)`, `E_6/P_1`, `Gr(4,8)` were written (`26_logs/schubert_ip_{D6_w6,E6_w1,A7_w4}.log`) before any terms computation for
these cases.

### 10.2 sl_7 ω_3 (`Gr(3,7)`, 7914 types) — new [computed, exact over ℤ; given the completion of round 1]

`checks/26_thresh.py A6_w3 --hmax 13` (436 s, 2 threads, 0.66 GB; log `26_logs/thresh_A6_w3.log`, data
`26_data/terms_A6_w3.json`; checks `26_logs/termscheck_A6_w3.log`): levels `h ≤ 13 = N + 1` computed, the rest by
palindromicity (Prop. 26.13).
* **Terms by `h` (h = 0 … 24): `1, 42, 172, 499, 1306, 2601, 5024, 7807, 11972, 15112, 19334, 20817, 22396, 20817, 19334, 15112,
  11972, 7807, 5024, 2601, 1306, 499, 172, 42, 1` — 191 770 summands.**
* P26.4 for sl_7 ω_3: all 7914 types occur (every type has `E_U ≠ 0` at some `h ≤ 12`); no negative coefficient; one parity per
  type; `E_{13} = E_{11}` type by type; cover `= [7 choose 3]_{t²}` ✓; **P26.4(v): all 35 Schubert polynomials
  `t^{codim}IP(X_μ)(t²)` of `Gr(3,7)` occur with multiplicity ≥ 2 (top ≥ 1)** on the levels `h ≤ 13` (`26_logs/schubert_A6_w3.log`). (F1) to degree 1 and (F4): 132 140 arrows, symmetric, all `[q^1]C′ ≤ 1`, one component
  (`checks/26_f4.py`, `26_logs/f4_A6_w3.log`). First level with `E_U ≠ 0`, by number of types:
  `0:1, 1:42, 2:171, 3:394, 4:736, 5:1062, 6:1338, 7:1374, 8:1193, 9:903, 10:455, 11:210, 12:35`.
* Status: the terms are **proved** given the exact computation, Theorem 26.12(c) and the identification of the 1278 complements
  by Lemma 26.7 (positivity + (S); no explicit idempotents for sl_7 ω_3) — **so the sl_7 ω_3 terms are proved given (S), a
  hypothesis** [after R26, E6; was "(S) [lit]"]; type-by-type palindromicity above `h = 13` is
  Prop. 26.13 (whole types proved; complements given (S)).
* [after R26b, §6(iii), E9] **Label: the sl_7 ω_3 terms (7914 types, 191 770 summands, the table by `h`) hold only given
  (S)** — and so does the palindromic completion of the totals above `h = 13` (E9: the *computed* totals equal the true
  ones only if the 1278 complement classes are right). *Without (S)* (mod the literature and the exact enumeration, which
  no referee has reproduced for sl_7 ω_3): the 6636 whole-state classes are pairwise non-isomorphic indecomposable
  projectives (Props 26.2, 26.3), each `⋆`-fixed (Prop. 26.13(c)); 1278 further types exist (Webster's count); the true
  resolution is linear of length 24 with `P_0 = P_{24}⟨−24⟩` the cover and palindromic totals (Cor. 25.7, Prop. 26.13(b)).
  The *numbers* depend on the 1278 classes, hence on (S). **How to remove (S):** Thm 26.12(a)–(c) needs only (F1)–(F4), and
  (F1) for a complement is certified by its explicit idempotent `g_U = g_s − Σ ε_T` (§9 step 2, `M` invertible). **Building
  the 1278 sl_7 ω_3 complement idempotents** (klrw products in degree 0 only — no arrows, no 2-path products; §11 estimates
  this step as "not run") **would make the sl_7 ω_3 terms a theorem given the computation, exactly as for D_5 ω_5**; if some
  `M` were singular, the construction would fail visibly, which would itself be information. Not done in round 4.
  Independent reproduction of the sl_7 ω_3 numbers: none (R26 and R26b did not treat this case).
* **[after 30 / R30] (S) removed.** The two uses of (S) here — Lemma 26.8 inside Algorithm 26.9′ (the 1278 complement
  classes) and the palindromic completion above `h = 13` (E9) — are now covered by front 30 without Webster's Thm 7.4:
  Lemma 26.8 needs that every type's class in the balanced normalisation is bar-invariant (the type's projective is
  self-dual: 30 Thm 30.1(d′); for whole types also 26 §1.1) and positivity in that normalisation (30 Cor. 30.8(a)); the
  completion is 30 Cor. 30.10(d) (`m_T(h) = m_T(2N−h)` for every type). **So the sl_7 ω_3 terms — 7914 types, 191 770
  summands, the table by `h` above — are a theorem given 26's exact computations** (Algorithm 26.9′'s run
  `26_logs/canondfs_A6_w3_v4.log`: candidates, exact summand tests, 1278 complements, total 7914 = Webster's count, so the
  type list is complete as computed; `26_thresh.py` for `h ≤ 13`), modulo the literature of 25 Cor. 25.7 and of 30.
  **Still open:** no independent reproduction of these computations (neither 26's combinatorics for sl_7 ω_3 nor the Ext
  levels); no explicit complement idempotents (no longer needed for the terms; needed for an explicit complex). An
  independent route now exists but was **not run**: 30 Cor. 30.10(c) (which uses 30 Thm 30.1(c), i.e. Webster's Thm 7.4 or
  30's Prop. 30.7′) gives the terms as the coefficients of the invariant vector in Lusztig's canonical basis of `𝕍_0`
  (27's code has no sl_7 entry). (F4) for sl_7 ω_3 (one component, computed) is no longer needed (30 Cor. 30.10(b)).

### 10.3 D_6 ω_6 (`OGr(6,12)`, 32 948 simples) — **the completion FAILED; prediction P26.4 failed; no terms exist** (written in round 4 from round 3's logs; R26b E3, §7)

[after R29] **Later status (pointer; the record below is unchanged):** the D_6 ω_6 type list is now **complete** — front 29
found the 160 missing types (146 from leading states outside 26's ≤ 2-defect candidates, 14 by a level algorithm for shifted
summands; 29 §§3–4) and certified the family (32 948 = Webster's count; (F1) to degree 1 and (F4) for all pairs; 29 §6);
R29 found it correct and complete as far as tested (own Gram sample, cyclotomic projections of all 32 948 classes, pairwise
distinctness; R29 §1). By 30 Thm 30.1(c) the classes are Lusztig's canonical basis `B_0`. **The cover is type 32 805, not
the whole class 17 033 of the cover state** (the cover state is not whole here; 29 Prop. 29.3, R29 §3.1). Terms with that
cover: `h ≤ 10` in 29 §6 (totals `1, 124, 677, …, 82 639`; R29 reproduced `h = 1, 2` and 1931 types for `h ≤ 10` from the quantum
side), levels `h = 11 … 16` and the palindromic completion in 29 §6.1: **1 666 274 summands**, every one of the 32 948 types
occurs, P26.4 (i)–(v) hold for D_6 ω_6 ((iii) tested as `E_14 = E_16` type by type; the first bullet of P26.4 stays failed).

**Outcome.** Algorithm 26.9′ (`26_canon_fast.py`, the method that completed sl_6 ω_3, D_5 ω_5 and sl_7 ω_3) **does not find
every type of D_6 ω_6: it stops at 22 764 whole classes + 10 024 complements = 32 788, 160 short of Webster's 32 948.**
So **P26.4 failed for D_6 ω_6** in its first bullet ("complements predicted from ≤ 2-defect candidates: 10 184") — i.e.
in "the completion finds every type". The outcome was in the logs at 08:02, after round 3's hand-back (07:53), and was
not entered until now (R26b E3: an omission of the hand-back, not a suppression). Since the family is incomplete, (F2)
fails for it, Theorem 26.12 does not apply, and **no D_6 ω_6 terms, Cartan data or complex exist**. Parts (i)–(v) of P26.4
for D_6 ω_6 were never tested. The facts, from the logs and the stored data only (no diagnosis, no new search):

*(1) The completion* — `26_logs/canonfast_D6_w6.log` (`python3 26_canon_fast.py D6_w6 --threads 2`, watchdog 8 GB;
07:50:34–08:02, 711 s, peak 1.13 GB; exit 0):
| step | count |
|---|---|
| whole-state classes (`26_isocount`, §1.4) | 22 764 (deficit 10 184) |
| normal forms with 1–2 H_loc pairs missed by exactly one | 919 675 |
| of these with `G_ss` having a negative-degree term (excluded: Algorithm 26.9 needs `G_ss` free of negative degrees) | 496 343 |
| candidates (`lowest(G_ss) = 0`, `[q^0]G_ss ≥ 2`) | 423 332 (`[q^0]G_ss` from 2 to 78) |
| summand search: exact tests / pairs / non-zero | 86 936 189 / 9 636 729 648 / 2 897 482 |
| candidates not explained by the whole classes (`d(s) > 0` after the whole classes) | 221 362 |
| complements found by the loop (each from a candidate with `d(s) = 1`) | **10 024** |
| **total** | **32 788 ≠ 32 948 ("DIFFERENT"); 160 missing** |
| active candidates with `d(s) > 0` left when the loop stopped | **38** |
The loop acts only on candidates with `d(s) = 1` and stops when none is left; so at the end each of the 38 has `d(s) ≥ 2`
(or `d(s) < 0`, which would signal an inconsistency); their list and values: (4), handed to front 29.

*(2) The stored data* — `26_data/canonfast_D6_w6.json.gz` (08:02): the 22 764 whole representatives and the 10 024
complements (source state with coefficient `+1`, 10 024 distinct sources) as integral combinations of 2 to 1673 state
classes (median 18; 145 of them with 2 terms); coefficients of the subtracted states between `−7` and `+8`. The file does **not**
store the leftover candidates (the script logged only their number).

*(3) What ran on the incomplete family* (both started by round 3's queues before anyone read the completion's result):
* `26_f4.py D6_w6 --types canonfast` ((F1) to degree 1 and (F4)): **killed by the watchdog at 8.02 GB > 8 GB after 632 s**, at
  row 11 520 of 32 788 (772 812 live pairs so far) — `26_logs/f4_D6_w6.log`. Nothing of (F1)/(F4) for D_6 ω_6 is known.
* `26_thresh.py D6_w6 --hmax 16 --types canonfast` (terms, 1 GB cap; 08:13–08:19) — `26_logs/thresh_D6_w6.log`: cover state
  `W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` → type 17033; levels `h = 1, 2, 3, 4`: 20, 224, 1922, 9846 terms (20, 183, 1083, 3487
  types), no negative entry; **level `h = 5`: 30 028 terms, 4 negative entries → abort "negative Ext coefficient: the types or
  the Cartan data are wrong"** (the built-in control; it must fire on an incomplete family, since a column of `C′(−t)^{−1}`
  restricted to a proper subset of the types is not the Ext column). Checkpoint `26_data/terms_D6_w6.json.gz.partial.gz`
  (levels ≤ 4). **These level counts are not results**: they are computed from an incomplete family and carry no meaning
  for the true resolution. [after R29, P-26.4] **A second reason:** this run also used the **wrong cover** — "the whole class
  isomorphic to the cover state" (type 17 033) — because the D_6 ω_6 cover state is not whole (`[q^0]G_{s_cs_c} = 2`, `Ae_{s_c} =
  P′_{17033} ⊕ P′_{32805}`); the cup's projective cover is the complement type 32 805 (29 Prop. 29.3, R29 §3.1).

*(4) The 38 leftover candidates* — not in the stored data (the run logged only their number); **handed to front 29
(`29_missing_projectives.md`)**, which reruns the identical completion with the output option added in round 4 and
tabulates them there. Invocation (from `proofs/checks`, under the watchdog, ≈ 12 min, ≈ 1.1 GB): `python3 26_canon_fast.py
D6_w6 --threads 2 --out PATH1 --left PATH2` — `--out` writes the classes (same format as `canonfast_CASE.json.gz`) to PATH1
instead of overwriting `26_data/canonfast_D6_w6.json.gz`; `--left` writes a JSON with, for each candidate still active at
the end, the state, `[q^0]G_ss`, `d(s)` after the whole classes, `d(s)` at the end, and the numbers of whole / new classes
among its degree-0 summands (validated on D_5 ω_5: output identical to the stored file, 0 left).

*(5) Status of G3 (R26's gap: "the ≤ 2-defect candidate set suffices") [after R26b's final report, R3(a)]:* observed in
sl_6 ω_3, D_5 ω_5, sl_7 ω_3 (certified there a posteriori by reaching Webster's count) — **refuted as sufficient for
D_6 ω_6**: with this candidate set Algorithm 26.9′ does not reach Webster's count. (Whether the candidate set is too small
or the remaining sources have `d ≥ 2` is not decided here.)

*Not done, by instruction:* any diagnosis of the 160 missing types (second-level complements? a larger candidate set?
types with multiplicity in a state projective?) and any new search. That is the next task of the project (RELAUNCH.md,
"Suggested order" item 4), assigned to front 29 (`29_missing_projectives.md`). The E_6 ω_1 and sl_8 ω_4 completions were not run (they were to
follow D_6 ω_6; `26_logs/canonfast_E6_w1_stopped_memrule.log` is a run stopped at 05:51 under the memory rule, with no result).

## 11. The construction, updated (Task 4)

**Construction 26.14** (supersedes 26.10; every step brane-free; by Theorem 26.12 its output is the minimal resolution of `L`
as soon as the checks marked (F·) pass).
1. **Types.** (a) Whole states: lexicographic normal forms with the necessary filter H_loc, then the exact test of Lemma 26.4
   (`26_dfs.py`, `26_isocount.py`; or the kernel at threshold 0). (b) Isomorphism classes: Prop. 26.3 inside invariant
   buckets. (c) Complements: Algorithm 26.9′ with the kernel (`26_canon_fast.py`). (d) **(F2)**: the number of classes equals
   Webster's number of simples. [after R26b, round 4: (d) **fails for D_6 ω_6** (32 788 ≠ 32 948, §10.3); there the
   construction stops at step 1 — it is a certifying procedure, not a terminating algorithm (R26b §6(i)).]
2. **Cartan data in degrees ≤ 2 only** — this is all the complex needs: `[q^0]` (the multiplicities `c_T` of the complements),
   `[q^1]C′` (arrows; (F1) to degree 1, **(F4)** connectivity; `26_f4.py`), `[q^2]C′` (the rank check). The kernel computes them
   for all pairs whose edge bound allows the degree. The full column `E = C′(−t)^{−1}e_c` (`26_thresh.py`) is *not* needed
   for the complex — by 21 Lemma 4.4(a) the Koszul recursion produces the terms itself — and serves as an independent check.
3. **Idempotents** over `ℚ[params^{±1}]`: divided powers for whole types; `g_U = g_s − Σ_T ε_T` for complements, with
   `ε_T = Σ b_j(M^{−1})_{ji}a_i` from degree-0 elements (`M` a matrix of Laurent monomials, `M = D_αM_0D_β`).
4. **Arrows** `α_{TU} = g_Tψ_wg_U` (first basis element in degree `1 + o_T − o_U` with a non-zero sandwich) — **(F5)**; one
   computation, shared by all parts of the product run.
5. **Products of 2-paths** over the Laurent ring — **(F6)** — in parts (klrw's memory grows ~35 KB per product).
6. **Koszul spaces** `K_he_c` by the first-two-letters recursion, the complex `P_h = ⊕_T P′_T⟨h⟩ ⊗ e_TK_he_c`, Laurent monomials
   on the arrows from a potential, `d² = 0` over the Laurent ring (a check of steps 3–5), negative control.
7. **Optional checks** of the computation: Koszul dims = (26.6); exactness at sampled states (fibre criterion, `26_fibre.py`).

**Measured costs** (one job at a time on a machine shared with other heavy jobs; wall-clock):
| step | sl_6 ω_3 | D_5 ω_5 | sl_7 ω_3 | D_6 ω_6 |
|---|---|---|---|---|
| strands; bijections per pair | 9+2; 24 | 10+2; 48 | 12+2; 144 | 15+2; 3456 |
| types: whole / complements | 1003 / 117 | 1554 / 76 | 6636 / 1278 | 22764 / 10184 predicted — [round 4] **found 10 024; 160 types missing** (§10.3) |
| 1(c) completion (kernel) | 1.3 s | 2.4 s | 28–43 s | summand search 12 min (87 M exact tests, 2.9 M hits); loop: see §10.3 [round 4: whole run 711 s, 1.13 GB; stalled] |
| 2 arrows / 2-paths (kernel, `26_f4.py`) | 13772 / 180352 | 21354 / 306628 | 132140 / 2 418 982 (40 s) | see §10.3 |
| 3 complement idempotents (klrw, Laurent) | 117 in 27 s | 76 in 114 s | not run (1278) | not run |
| 4 arrows (klrw) | 13772 in ~3 min | 21354 in ~8 min | est. 1–2 h | est. ≥ 1 day |
| 5 products (klrw) | 180352 in 3 × 12–22 min | 306628 in 6 parts (§9) | est. 2.4 M × ≥ 10 ms ≈ 7 h + 40 parts | est. ≥ 2·10^7 × ≥ 20 ms ≈ 5 days; klrw hits Python's recursion limit on long braids at 17 strands (`26_logs/klrw_rate_D6.log`) |
| 6 Koszul recursion + `d²` | 4 min | §9 | est. < 1 h | — |
| terms via `26_thresh.py` (no complex) | 30 s (all `h`) | 84 s (all `h`) | 436 s (`h ≤ 13`) | §10.3 |

So the brane-free *complex* is now limited by klrw products (steps 4–5), not by the combinatorics: types, Cartan data in degree
≤ 2 and the terms are cheap up to sl_7 ω_3 and reachable (hours to a day) for D_6 ω_6. [after R26b, round 4: **superseded
for D_6 ω_6** — the combinatorics is the limit there too: step 1(c) does not find every type (§10.3).] A dedicated product routine for
"arrow × arrow" (both factors of degree ≤ 1 + offsets, short braids) would be the next step for the thresholds.

## 12′. Status (round 4, after R26b; supersedes §§6 and 12)

**[after 30 / R30] Note on what `30_canonical_basis_proof.md` (refereed in R30) establishes for this file.** Statement
numbers are 30's; "no Thm 7.4" means the statement does not use Webster's Thm 7.4 (WebCB), whose proof is a sketch at one
condition (30 §5.3, §5.2).
* **(S) (24 §3.1)** holds for every simple of the block, every minuscule pair, every field of characteristic 0, every
  non-zero parameter point: 30 Cor. 30.8(b), with `k_T = 0` in the self-dual normalisation; it rests on 30 Thm 30.1(d′)
  (each indecomposable has a unique `⊛`-self-dual shift; these are positive: `Hom(P′,P″)_{<0} = 0`, `Hom_0 = δκ`) — no Thm
  7.4. Hence Lemmas 26.7, 26.8 and Algorithms 26.9/26.9′ hold **without** the hypothesis (S) (the positivity they use, in
  the self-dual normalisation, is 30 Cor. 30.8(a)); for 26's complements, a Ψ-invariant class `m_s − Σc_Tb_T` is the class
  of a self-dual indecomposable, so all of 26's families are in the self-dual normalisation.
* **sl_7 ω_3 terms** (7914 types, 191 770 summands, §10.2): no longer "given (S)" — a theorem given 26's exact
  computations for sl_7 ω_3 (Algorithm 26.9′ run, complete at 7914 = Webster's count; `26_thresh.py` levels `h ≤ 13`) and
  the literature (25 Cor. 25.7; 30 Cor. 30.8, 30.10(b),(d)); the palindromic completion above `h = 13` is 30 Cor. 30.10(d).
  Still **not reproduced independently** (no referee has rerun the sl_7 ω_3 combinatorics or Ext levels), and no explicit
  complement idempotents or complex exist. A second, independent route (Lusztig's canonical basis of `𝕍_0` for sl_7 ω_3,
  30 Cor. 30.10(c), which needs 30 Thm 30.1(c): Thm 7.4 or 30's Prop. 30.7′) was not run.
* **(F4)** is no longer needed for Theorem 26.12(b) for families in the self-dual normalisation — i.e. for every family
  of this file: linearity is 30 Cor. 30.10(b) (30 Cor. 30.8(a) + 25 Cor. 25.7 (CY) + 24 Prop. 24.19's argument; no 24 Lemma
  24.3, no (F4)); also (F1) for such families is a theorem (30 Thm 30.1(d′)), not only a computation. Theorem 26.12(d),
  Lemma 26.15 and Corollary 26.16 are unchanged (they still need each case's computed complex).
* **Prop. 26.13(a) / "closes 25's computed `k = 0`"** (table below): as for 30 Cor. 30.10(a) (R30 E2), what is closed is
  that `L`, with `e_{s_c}L` in degree 0, is `⊛`-self-dual; that this grading is Webster's geometric positive normalisation
  (the second half of 25 §2.6's `k = 0`) still needs (F4) or WebCB Prop. 8.6 with Verdier self-duality — and nothing here
  needs it.
* With 30 Thm 30.1(c) (Thm 7.4 or 30's Prop. 30.7′), the classes of every family here are Lusztig's canonical basis
  `B_0` (27 Conjecture 27.1(II), now 30 Thm 30.1(c)); 27 §10 computed this equality in seven cases.

Abbreviations: **[lit]** = 25 Cor. 25.7 (theorem modulo the cited literature, R25), Webster's positivity 24 Thm 24.2
(characteristic 0), (F2) Webster's count of simples, (F3) KIHRT Lemma 7.3; **comp.** = 26's exact computations for the case
(enumeration and classes, Cartan data `[q^{≤2}]C′`, (F1), (F4), the Ext column (26.6), and for a complex: idempotents,
arrows, products, `d²`, injectivity of the generator maps); all computations, 26's and the referees', use klrw's
implementation of the basis theorem. [Final, after R26b's report of 19:20:] for the seven stored complexes every part of
comp. is reproduced independently and completely (R26 + R26b), so "comp." there reduces to **the correctness of klrw's
products**. "Theorem" below always means: by Theorem 26.12 (+ Lemma 26.15 / Cor. 26.16 for the
stored complexes), conditional on [lit] and comp.

| case (`G/P`, `N`) | types found / Webster | complements | terms (total) | explicit complex: file; `d² = 0` over; direct exactness checked at | independently reproduced by | conditional on |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (`Gr(2,4)`, 4) | 34 / 34 | 0 | 100 | yes: `kosz26_A3_w2.json`; Laurent ring; **all 180 states** (coinvariant criterion at 178, Lemma 26.R1 + R26's degree-wise check at the 2 support states; params 1) | R26: types, Ext 34/34, `d²` at all 93 sources (random point), exactness at all 180 states; **R26b: full recomputation — 34 `g²=g`, 180/180 arrows, `d² = 0` at all 93 sources (Laurent), 414/414 ranks, 130 Koszul blocks** | [lit] + klrw's products (everything else reproduced); no (S), no brane; the exactness check alone (params 1) does not even need Thm 26.12 |
| D_4 ω_1 (`Q^6`, 6) | 124 / 124 | 0 | 554 | yes: `kosz26_D4_w1.json`, `kosz26L_D4_w1.json.gz`; Laurent; fibre check: 6 random states exact, 2 cup states binomial (necessary only) | R26: types, Ext 124/124; **R26b: full recomputation of `kosz26L_D4_w1.json.gz` — 124 `g²=g`, 948/948 arrows, `d² = 0` at all 544 sources, 3214/3214 ranks, 641 Koszul blocks**; `kosz26_D4_w1.json` (older twin): static checks only | [lit] + klrw's products (everything else reproduced, for the L file); no (S), no brane |
| sl_5 ω_2 (`Gr(2,5)`, 6) | 143 / 143 | 0 | 692 | yes: `kosz26_A4_w2.json`; Laurent; none | R26: types, Ext 143/143; **R26b: full recomputation — 143 `g²=g`, 1126/1126 arrows, `d² = 0` at all 681 sources, 3959/3959 ranks, 691 Koszul blocks** | [lit] + klrw's products (everything else reproduced); no (S), no brane |
| D_5 ω_1 (`Q^8`, 8) | 449 / 449 | 0 | 2854 | yes: `kosz26_D5_w1.json.gz`; Laurent; fibre: **4 random states exact**, 2 cup states (of 2) binomial (§8.3) | R26: types, Ext 449/449, `d²` at 440 sources; **R26b: full recomputation — 449 `g²=g`, 4412/4412 arrows, `d² = 0` at all 2841 sources, 20 069/20 069 ranks, 2919 Koszul blocks**; fibre results: author's, unrefereed | [lit] + klrw's products (everything else reproduced); no (S), no brane |
| sl_6 ω_2 (`Gr(2,6)`, 8) | 561 / 561 | 0 | 4273 | yes: `kosz26_A5_w2.json.gz`; Laurent; fibre: **4 random states exact**, 3 cup states (of 14) binomial, control not detected there (§8.3) | R26: types, Ext 561/561, `d²` at 400 sources; **R26b: full recomputation — 561 `g²=g`, 5766/5766 arrows, `d² = 0` at all 4257 sources, 27 625/27 625 ranks, 3283 Koszul blocks**; fibre results: author's, unrefereed | [lit] + klrw's products (everything else reproduced); no (S), no brane |
| sl_6 ω_3 (`Gr(3,6)`, 9) | 1120 / 1120 | 117 (explicit idempotents) | 12 366 | yes: `kosz26L_A5_w3.json.gz` (Laurent) and `kosz26p1_A5_w3.json.gz` (params 1); fibre: **not obtained** (killed at 6 GB after 3 h, no state finished; §8.3) | R26: types, Ext 1120/1120 (+ front 21's brane computation, type by type), `d²` at 300 sources of the **p1** file; **R26b: full recomputation of the Laurent file — all 117 complement idempotents (C0–C4), 1120 `g²=g`, 13 772/13 772 arrows, `d² = 0` at all 12 344 sources, 79 784/79 784 ranks (Σ 89 202), 7725 Koszul blocks**; p1 file: R26's sample only | [lit] + klrw's products (everything else reproduced, Laurent file); no (S), no brane |
| D_5 ω_5 (`OGr(5,10)`, 10) | 1630 / 1630 | 76 (explicit idempotents) | 20 108 | yes: `kosz26L_D5_w5.json.gz`; Laurent; none (≈ 3 h per state, not run) | R26: types, Ext 1630/1630 (own completion); **R26b: full recomputation — all 76 complement idempotents (C0–C5), all 1630 `g² = g`, all 21 354 arrows, `d² = 0` at all 20 081 sources (Laurent, exact), 138 220/138 220 ranks, 12 291 Koszul blocks** | [lit] + klrw's products (everything else reproduced); no (S), no brane; front 23's geometry agrees on 1354 of 1630 components (§9.2, observed) |
| D_6 ω_1 (`Q^{10}`, 10) | 1624 / 1624 | 0 | 14 020 | **no** | R26: own full block scan, 1624 classes, 14 020, Ext type by type | [lit] + comp. (types, (F1), (F4)); no (S), no brane; equal to 23's geometric model as a multiset (observed) |
| sl_7 ω_3 (`Gr(3,7)`, 12) | 7914 / 7914 | 1278 (**combinatorial only**, no idempotents) | 191 770 (levels ≤ 13 computed, rest by palindromicity) | **no** | **none** | ~~**given (S)** (for the 1278 classes and the palindromic completion, E9) + [lit] + comp.; building the 1278 complement idempotents would remove (S) (§10.2)~~ **[after 30 / R30]** [lit] (incl. 30 Cor. 30.8, 30.10(b),(d); no Thm 7.4) + comp. (not reproduced independently); (S) no longer needed (note at the head of §12′) |
| **D_6 ω_6** (`OGr(6,12)`, 15) | **32 788 / 32 948 — FAILED (160 missing)** [after R29: **completed by front 29: 32 948 / 32 948** (22 764 whole + 10 166 integral complements + 18 with Laurent coefficients; `29_data/types_D6_w6.json.gz`); refereed in R29: correct and complete as far as tested] | 10 024 found (10 184 predicted) [after R29: 10 184 non-whole types, of which 160 found by 29's leading states, not by Algorithm 26.9′] | **none** (terms run aborted at `h = 5`, negative coefficients) [after R29: that run also used the **wrong cover** (17 033); with the correct cover 32 805: **1 666 274** summands (29 §6.1: levels `h ≤ 15` computed, `16 … 30` by 30 Cor. 30.10(d); `h ≤ 10` partly reproduced by R29)] | **no** | R26b §7 found the failure in the logs; [after R29] R29 reproduced parts of 29's family and terms (R29 §§1, 3.4) | — (no theorem; P26.4 failed, §10.3) [after R29: the terms are a theorem modulo 25 Cor. 25.7, 30 Thm 30.1(d′)/Cor. 30.8/Cor. 30.10 and 29's computations (29 §6)] |
| E_6 ω_1 (`E_6/P_1`, 16) | whole classes only: 40 051 / 50 604 | completion not run | none | no | — | — |
| sl_8 ω_4 (`Gr(4,8)`, 16) | whole classes only: 64 598 / 97 301 | completion not run | none | no | — | — |

**Proved** (full arguments in the sections; standing facts: basis theorem, parabolic double cosets, [lit]):
* Theorem 26.12 (a)–(d) after R26b's repairs R1–R5: (a)–(c) from (F1)–(F4), (d) also (F5), (F6); **positivity (24 Thm 24.2)
  is used in (b)** (through Cor. 25.7 and Lemma 24.3), (S) is not. Lemma 26.15 (certificate; R26b's Lemma R26b.2, checked line
  by line) and Corollary 26.16 (every stored Laurent complex is the minimal resolution at every `p ∈ (κ^×)^m`, every
  `κ ⊇ ℚ`, and over `ℚ(params)`, given its static facts, which R26b verified for every stored file; and given its
  computations, which R26b's final report reproduced completely for seven files — so the only computational input not
  reproduced independently is klrw's implementation of the KLRW products, common to every computation).
* Proposition 26.13: (a) `L^⊛ ≅ L` — for every minuscule pair ~~once `Ae_{s_c}` is indecomposable (true whenever `s_c` is whole,
  in all computed cases)~~ [after R29: without condition, by the repaired proof (§7.2); `Ae_{s_c}` is **not** indecomposable at
  D_6 ω_6, E_6 ω_1, sl_8 ω_4], which closes 25's "computed" `k = 0`; (b) with the Tor proof of Ext-duality (E4); (c) with `e_s` (E5).
* [after R29] Theorem 26.12 is stated under (F3′) (§7.1: `L` a quotient of `P′_c`); the old (F3) "`g_c = e_{s_c}`" fails at the
  three thresholds; the proof is unchanged.
  Hence (S) for every type of the eight families with explicit idempotents (the first seven rows with a complex, and D_6 ω_1).
* Round 1's lemmas (§6, with R26's repairs): Lemmas 26.1, 26.2, 26.4, 26.5′, 26.6, 26.7–26.8 (given (S)), 26.11, 26.R1; Props
  26.2, 26.3; Thm 26.5(a).

**Theorem given the computation** (conditional as in the table's last column): the terms and, where a file exists, the
explicit minimal resolution, for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5 (complexes) and D_6 ω_1
(terms only). ~~**Given (S) in addition:** the sl_7 ω_3 terms.~~ **[after 30 / R30]** Also the sl_7 ω_3 terms (no longer
given (S); the computation is not independently reproduced).

**Computed only (checks of the computation, not of the theory; author's runs, unrefereed):** exactness is proved only at
the sampled non-support states — D_5 ω_1: 4, sl_6 ω_2: 4 (and D_4 ω_1: 6, round 2); at the cup states (D_4 ω_1: 2, D_5 ω_1: 2,
sl_6 ω_2: 3) the binomial pattern is only a necessary condition, and at the 3 sl_6 ω_2 cup states the negative control
was not detected; sl_6 ω_3: not obtained (killed at 6 GB, §8.3). Numerical Koszulity (§3.5) in six cases.

**Failed.** P26.1 (W) beyond multiplicity two (§1.4); Thm 26.5(b) in D_6 ω_6, E_6 ω_1, sl_8 ω_4; **P26.4 for D_6 ω_6: the
completion by Algorithm 26.9′ stalls at 32 788 of 32 948 types (§10.3)**; the round-2 sentence "no appeal to positivity is
needed" (false, R26b E1; corrected in §7.1).

**Open.** (1) The 160 missing D_6 ω_6 types — handed to front 29 (`29_missing_projectives.md`), including the table of the
38 leftover candidates (§10.3 (4): `26_canon_fast.py D6_w6 --out PATH1 --left PATH2`); not started here. [after R29: **closed
by front 29** — the type list is complete (32 948; 29 §§4, 6; refereed R29); terms in 29 §§6, 6.1.] (2) E_6 ω_1, sl_8 ω_4 completions
[after R29: any terms run there must take the cover by `p_0` / the label `(ν, 0, ∅)` — the cover state is not whole; §10.1].
(3) The 1278 sl_7 ω_3 complement idempotents ~~(removes (S) for sl_7 ω_3)~~ [after 30 / R30: (S) is already removed by 30;
the idempotents would now serve only an explicit complex and an independent check of the classes]. (4) ~~Referee reproduction of `d²` and arrows
for 26's D_4 ω_1, sl_5 ω_2 files and the sl_6 ω_3 Laurent file~~ — **done** by R26b after all (18:25–19:18, §§5.5, 6(ii) of
its final report); open only: a full check of `kosz26_D4_w1.json` (older twin) and any independent check of klrw's
products themselves. (5) A complex beyond D_5 ω_5 (klrw
products, §11). (6) Direct exactness at the support states of the larger complexes (Lemma 26.R1 route, `J ≥ 22`), and at any
D_5 ω_5 state — checks of the computation only.

