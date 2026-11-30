# 21 — Can the cup brane be resolved directly, as a linear (Koszul-type) resolution of a simple module?

## REVISION NOTES (after R21c, the referee report `R21c_referee.md` on §§9–11; fixer, 2026-11-29; marked "[after R21c]")

All items of R21c §H were applied; none was declined. Text changes (§H.1–H.5):
* **H.1 "linear" → one offset per type.** §9.1: the "linearity test" is renamed *one-offset test*, the false claim "this is the
  definition of §1 / §2.2" is struck, and the caveat is stated (one offset is necessary; linearity in the §1 / Lemma 4.4 sense
  needs positivity of the basic algebra regraded by the offsets); "linear" in §§9–11 and in the data files is declared to mean
  "one offset". §11.5: the conclusion is rewritten with the counts of single-term types (10/449, 15/561, 230/354, 230/354,
  recounted from the stored rows; every type has survivors) and the offset ranges (`−1…3`, `0…3`, `−2…5`, `−3…5`); "(one
  offset)" added to the headline results. For the stacks, "linear minimal resolution of the envelope" (a Koszul module) is
  named as the statement at stake (§0, §11.5). §0 gets a bullet for rounds 4–7 and a Verdict item (iii).
* **H.2 characteristic 0.** "Mod-p ranks at random parameters can only be lower than the generic ones" is struck in §11.5 and
  replaced by R21c §B.4 (parameters irrelevant, only the prime matters; transfer to characteristic 0 iff the exact ℚ-ranks of the
  trace forms at parameters 1 equal the mod-p ranks at every vertex state; passes for both cups, which are therefore stated in
  characteristic 0 at generic parameters, computed, one-offset sense). Status round 6 updated.
* **H.3 §11.5 D_5 ω_1.** The failed in-run Λ-rank certificate of `r6_missing_D5_w1_s23.log` (2476/2560, 64 inconsistent) is
  reported as failed, with its cause (Λ-ranks `{1: 7, 2: 8, 4: 7}` instead of `{1: 11, 2: 8, 4: 3}`), and the valid runs
  (`r6_final_D5_w1_s23.log`, `…_v5.log`) are cited — all re-checked by me in the logs and in `new_rows[*].block.k`. "Λ-rank 1 or 2"
  → "1, 2 or 4 (11, 8, 3)". "Hence no probe of the form `T(t)`" → "the constant vector at the decomposed state does not see
  them"; the same overstatement in the §11.4 calibration (sl_4 ω_2, where distance-one probes *do* see the two types) corrected.
* **H.4 superseded totals marked in place** in §§9.3, 9.5 (twice), 9.7, 10.2, 10.3, with pointers to §11.5; "converging as on
  D_4" struck and "palindromic at every stage" declared no evidence (§9.5, Status); §0 (Summary and Verdict) updated; the round-2
  "Open" item of the Status and the "Not done" paragraph updated; "one specialisation each" → "one prime each", with the
  primes per case and R21c's further prime (whole D_5 ω_1 cup; D_5 ω_5 vertex level and new types) (§11.5, §10.2, Status).
* **H.5 minor.** §11.2: "spanning set of the image `Ē(s)` (Artin dots, Lemma 11.0)" with the reason; §11.4: window
  `N_0 + 1 + d_max − d_min` (also in the Status), a Cyrillic letter (U+0435) in `tr(eze)` replaced by a Latin `e`; §1 and Status: rounds 4–6 use the 28-/27-bit
  primes; **Lemma 9.1: the proof of the pairing statement added** (R21c §B.1, with the parity step).
* **New, round 7 (§12):** the two computations R21c asks for. (1) The positivity test of the regraded basic algebra (all
  ordered pairs of types, all regraded degrees ≤ 0, from exact graded Cartan matrices recovered from the certified vertex
  multiplicities, Lemma 12.1): **passes** for the D_5 ω_1 and sl_6 ω_2 cups and both triple-colour stacks (0 violations);
  validated on sl_4 ω_2, D_4 ω_1, D_4 ω_3 (new probe run, 124 types), sl_5 ω_2, where it reproduces §2.2's arrow counts and
  §4.2's `dim B_2` exactly, and with negative controls that fire. (2) Characteristic 0 for the two stacks (multi-modular
  certified ℚ-ranks of the trace forms at parameters 1): **passes at 512/512 states each**. Consequently all four minimal models
  are linear in the §1 sense, also in characteristic 0. Scripts `checks/F21c_*.py`, logs `checks/F21c_logs/`, data
  `checks/F21c_data/`.
* *Not applied / disagreements:* none. One precision beyond R21c: R21c §H.1 suggests "lower bounds suffice to refute, exact
  values needed to confirm"; §12.1 obtains exact values for all pairs, so the test is complete, not sampled. Also, the
  orientation matters: with the right-module Hom `Hom(g_TA, g_{T′}A) = g_{T′}Ag_T` the condition reads `m < c_{T′} − c_T` (as in
  the brief), with `g_TAg_{T′}` it reads `m < c_T − c_{T′}`; §12.0 fixes the left-module convention of §1 and shows (negative
  control) that the other orientation fails.

## REVISION NOTES (after the referee report `R21_referee.md`, 2026-11-29; changed statements are marked "[Revised after R21]")

* **R1** (Koszul-space comparison is not independent evidence): new **Lemma 4.4** (= R21's Lemma R1, proof checked and
  reproduced in §4.4); §0, Prop. 2.3 (now for all n), §4.2′ "Consequence" restated; the BGS-from-memory citation replaced by
  MOS Prop. 17 + Lemma 4.4(b).
* **R2** (literature): the ω_1 block **is Koszul** by BLPW, *Hypertoric category O*, arXiv:1010.2001, Lemma 8.25 (the
  algebra of BLPW 2010 Def. 3.1 with A1 deleted; *after R21b:* the `sl_{n+1}` ω_1 block only, over any field of
  characteristic 0 with non-zero parameters; cite v5); "Koszulity proved only in the cyclotomic case" corrected in §0, §5, Status.
  Webster's hypothesis is (✠) (not (‡)); Cor. 4.7 needs (†). Aganagic §5.4 does discuss the equivariant parameters, as a choice of
  chamber (not as a deformation). "The only grading with parameters in degree 0" holds only among gradings induced by (F2).
  The BLPW 2010 obstruction is A1, not the polarization.
* **R3** (refuted): "every Ext polynomial is `t^z` × (product of projective spaces, quadrics, Grassmannians)" is **false**: 8 types
  of D_4 ω_1 and of D_4 ω_3 have `t(1+s)(1+s²)²`, `s = t²` (R21 §B.4). Withdrawn in §0, §2.2, §6, Status, together with the Status
  conjecture "Ext polynomials = shifted cohomology of products of partial flag varieties".
* **R4** (exchange terms): in sl_4 ω_2 the 8 exchange components restrict to single arrows, but **both their endpoints are
  indecomposable** — the reason given in §3.2 was wrong; in D_4 ω_1 (8 of 96) and sl_5 ω_2 (20 of 136) exchange components also
  restrict to isomorphisms and to degree-2 maps (R21 §B.4), so the general statement of §0/§6 is false. Restated.
* **R5** (positivity): 21_top checked normalised degrees ≥ −4 only; R21 checked the complete range (from the minimal braid
  degree) in all five branes — positivity holds. Cited in §2.2.
* **R6** (verdict): "no higher-order corrections" is automatic for every linear complex over a non-negatively graded algebra;
  "closed form" is so far a restatement, since `B`, `B^!` have no description beyond ω_1. §0, §6 toned down.
* **New (R21):** `B_2` is spanned by products of arrows in all four computed cases with repeated colours (checked by R21; in 21
  only for sl_4 ω_2). Cosmetic points C4 (a field is needed for "local/minimal/Ext"), C7 (type offsets are not invariants), C8
  ("not minimal once a colour repeats" is a generalisation from three cases), C9 (the "Reading" paragraph of Prop. 2.3) applied.

## REVISION NOTES (after R21b, the referee report `R21b_referee.md` on §7; fixer, 2026-11-29; marked "[revised after R21b]")

* **Applied (§§0–7, Status).** H1: §7.4 cancellation rule replaced (pairs with offsets `{±2, ±1}` or `{±1, 0}`; 12 / 16
  summands at ±2 in D_4 ω_1 / sl_5 ω_2; two D_4 ω_1 blocks with no diagonal summand; clarifying parenthesis in §2.2).
  H2: alternating formula = consequence of linearity + Euler characteristic, not equivalent, not a closed form. H3: §7.2 D_5 ω_1
  counts are "idempotents found", lower bounds at 4 states (corners of dim 253). H4: §7.3 rewritten ring by ring (Laurent:
  `d² = 0`, idempotents, (H2); not `ℚ[r,t,u]`; exact with `H_0 = L` over ℚ at parameters 1 and what follows; minimality;
  homotopy equivalence by the elimination lemma or the comparison theorem; "dots enter through the corrections" removed).
  H5: "6 types only as divided powers" and "forced" corrected. H6: every BLPW statement restricted to `sl_{n+1}` ω_1, over a
  field of characteristic 0 with non-zero parameters, v5 cited (§0, §4.4, §5 twice, Status, R2 above; convention line in §2.1).
  H7: errors 9–13 (§7.1, §7.3), C3 (§3.1), C4 (Prop. 2.1, 2.2, §0, Remark 1.2, §5), Prop. 2.3 header, §4.2′ "Consequence"
  replaced. Also: §6 "where `r^{±1}`, dots … come from" and §6 item 1(b) (offsets ±2) corrected.
* **New computation** (`checks/F21b_onestep.py`, logs `checks/F21b_logs/onestep_{main,twinpsix,neg}.log`, 7 s, 0.3 GB): the
  values of the stored minimal complex are recomputed from the brane over the Laurent ring without 21_top / 21_minres. The
  one-step formula reproduces all 455 pairs (440 stored components + 15 removed) exactly; 65 corrections (2 changed, 48
  created, 15 removed), 0 cross components, pivots = 12 envelope δ₀ moves + 4 order-1 gluing components (confirms the
  author's unrefereed claim). Found beyond R21b: the elimination is **not unique even with the survivors fixed** (four role
  assignments of four ambiguous Serre summands, four different complexes, the stored one among them); 14 of the 16 twin
  summands have isomorphism components to 2–4 brane summands; "82 correction products" is decomposition-dependent (72 here).
  Also: the D_5 ω_1 memory figure of §7.2 was wrong too (13.0 GB maximum resident set, not 12.7).
* **Not applied (outside the fixer's remit: author's scripts and §8):** fixing `21_types.py` to test all blocks; CRT splitting
  in `21_top.primitive_idempotents`; the docstring of `21_exact.py` (§7.3 now says what that script does); §8.1 (same splitter
  warnings, 7) and §8.2 item 2 (alternating formula) — both flagged from §7.2 / §7.4 instead.

## RESUME NOTES (keep up to date; saved after every result)

* 2026-11-29, start. Skeleton written. Read: README_FOR_PROVERS, PROOFS §1, GLUING §§1–2, 02 (all), 15 §§1, 5,
  `klrw/simple_module.py` (the E-brane: the simple module covered by `P(W_L, chain, W_R)` for every maximal chain),
  `klrw/resolution_guess.py` (a brute-force syzygy builder already in the library).
* Plan: (A) ω_1 by the combinatorics of 02 (pure Python); stored branes by klrw (states, hdeg, q-shift, graded
  endomorphism rings of the vertex projectives). (B) degree bookkeeping of the components. (C) quadratic dual of the
  basic algebra for ω_1 (hypertoric-type quiver algebra), then sl_4 ω_2. (D) literature. (E) verdict.
* Done: §2.1 (ω_1: proved minimal + linear; B^! computed n ≤ 4, Koszul shape n ≤ 7); §2.2 sl_4 ω_2 (brane not minimal,
  16 cancelling pairs at adjacent-twin vertices; minimal resolution linear, 100 summands, 34 types); §4 sl_4 ω_2 quadratic
  dual reproduces the minimal resolution; §5 literature.
* Done since: D_4 ω_1, sl_5 ω_2 minimal models (linear, offsets per type, positivity after renormalisation for D_4);
  Task B classification (sl_4 ω_2); whole sl_4 ω_2 block = 34 types; ω_1 path-vector identification with the Koszul
  complex (n = 2, 3); §§0, 3, 5, 6, Status written.
* D_4 ω_1, sl_5 ω_2 quadratic duals done (`--nogen --rec`, 80–90 s, 1.3–1.4 GB; earlier attempts killed at 24 GB and 9 GB:
  dense degree-2 cache, then full path expansion — both replaced). Entered in §2.2, §4.2′, §0, Status.
* **Round 2 (coordinator, after commit):** (1) linearity of single envelopes beyond the tree formula (colour three times;
  cyclic words via `13_lib.Rec`) — `21_env.py`, §7.1; (2) D_5 ω_1, sl_6 ω_2 whole branes, §7.2; (3) explicit exact minimal
  resolution of sl_4 ω_2 in the project's presentation, §7.3; (4) combinatorics of the types, §7.4. Memory: one heavy job,
  kill above 12 GB. `21_top.run` was split into `run` + `run_core` (same behaviour).
* sl_5 ω_2 canonical chains and D_4 ω_3 done (§2.2, consistency checks pass). Round 1 finished and reported.
* Round 2 state: referee repairs R1–R6 + cosmetic done (REVISION NOTES, Lemma 4.4). §7.3 done (exact minimal resolution of
  sl_4 ω_2, `21_minres.py`, all checks pass). §7.4 done (`21_types.py`). §7.1: cyclic `1221122`, `2132213` recursion exact but
  minimal model not computed (dense `E_0` splitting too large); triple-colour stacks not run. §7.2: D_5 ω_1 killed at 12.7 GB
  in the type search (vertex level linear); sl_6 ω_2 not attempted. **Round 2 reported.** If resumed: replace `21_top`'s
  dense structure-constant caches by R21's pairing ranks + nil-Hecke divided-power idempotents, then rerun §7.1 / §7.2.
* Round 3: lazy bounded caches done (memory fixed); sl_6 ω_3 stack vertex-linear, minimal model timed out (1 h, 1.7 GB).
  Undecided: (a)–(d). Next: divided-power pre-splitting + pairing ranks (§8.2).
  Not attempted: D_5 ω_1, sl_6 ω_2 (memory; the pipeline is `21_dual.py FILE --nogen --rec`, ~1.4 GB for 640 vertices).
  If resumed: (1) a combinatorial model of the types (test the Crawley-Boevey canonical-basis guess, §6 item 2);
  (2) prove Koszulity of the cup along BLPW's standard-module route (§6 item 1(c)); (3) D_5 ω_1 / a cyclic word.

* **Round 4 (2026-11-29, new agent).** New tool `checks/21_probe.py` (§9.1): no decomposition at all; a probe state t
  gives the character chi_t(z) = 1_t . z of E_0(t) on the constant of the polynomial representation, hence one type T(t),
  and the pairing ranks / top-complex ranks are computed by applying operators to polynomials (mod p = 268435399; Singular
  cannot divide above 2^29). Validated on sl_4 ω_2 (log `21_logs/probe_A3_w2_near.log`, 21 s): with probes = vertex states +
  distance-one states, **34 types, 132 brane summands, 100 minimal summands, all linear, Ext polynomials as in §2.2** —
  exactly the known numbers. Self-check rho(ab) = rho(b)rho(a) vs klrw: 40/40; chi multiplicative 48/48.
  Next: (a) sl_6 ω_3 envelope, then (d), (c), (b).
* Round 4 engineering: pure-Python dict polynomials (sl_4 ω_2 in 3 s instead of 21 s), `--workers N` (fork pool,
  `maxtasksperchild=25`). Two memory leaks found and fixed (unbounded caches of bases and of reduced words across probes:
  runs killed at 6–12 GB, logs `*_killed_cache*.log`, results there are valid but partial). sl_6 ω_3 `321432543`: 1226 probes
  (460 vertex classes + 766 at distance one); partial serial run (90 probes) all linear. Running: `probe_A5_w3_321432543.log`.
  2132213: partial (112/216 probes, all linear; most probe types absent from the minimal model) in
  `probe_A3_r2_2132213_killed_cache.log`; to be rerun.
* **Results so far (§9.3, §9.4):** (a) sl_6 ω_3 envelope: 1226 probes / 258 types, all linear, 404 minimal summands; coverage
  NOT saturated (distance one added 89 types to 169) — distance-two run `probe_A5_w3_321432543_near2.log` started.
  (c) 2132213: 216 probes / 41 types, minimal model 0 on all of them (contractible on the probed types). 1221122 running
  (`probe_A2_r2_1221122.log`). Then (d) D_5 ω_1 via `brane22 22_data/brane_D5_w1.json.gz` (adapter validated on sl_4 ω_2).
  (b) not started.
* **Round 4 finished (§9.7).** All probes linear in every case: sl_6 ω_3 envelope 296 types / 453 minimal summands; D_5 ω_1
  cup 427 / 2762 (cover `H^*(Q⁸)`); sl_6 ω_2 cup 557 / 4261 (cover `H^*(Gr(2,6))`); 2132213 envelope minimal model 0 on 41
  types; D_4 ω_1 calibration complete (124 / 1018 / 554). Coverage not certified on the new cases. 1221122 killed (4.1 GB, no
  result); (b), D_5 ω_5 not run. No process left running. If resumed: (1) a coverage certificate or distance-three probes;
  (2) fix the memory of 1221122 (stream the smaller side); (3) (b) on a truncated cube; (4) a second seed/prime.
* **Round 5 (§10).** `--cert` added (Lemma 10.1: rigorous upper bound on missing summands per vertex). Sharp on sl_4 ω_2 (96/96),
  not sharp on D_4 ω_1 (artefact deficit 1 at 32 vertices: `1_t·A` is a proper quotient of `g_tA` for some types). D_5 ω_1 seed 23 /
  p 134217689: identical to round 4; certificate equality at 1909/2560. Batch `21_logs/round5_batch.sh` running: sl_6 ω_2 (seed 23,
  cert), D_5 ω_5 `532143253` (cert), sl_6 ω_3 (seed 23, cert). (b), 1221122 not started.
* **Round 5 finished.** sl_6 ω_2 seed 23: identical to round 4 (557 types, 4261 minimal, all linear); cert 3037/3840.
  D_5 ω_5 stack: 1627 probes all linear, 279 types, 430 minimal; cert 163/512 (deficits ~½ dim E_0 at triple-colour states:
  certificate uninformative there). sl_6 ω_3 seed 23: **stopped by me at 219 of 1828 probes** (context budget), all 219
  linear; log `cert_A5_w3_321432543_s23.log`, rerun with `round5_batch.sh`'s last line. (b), 1221122: not run. No process left.
* **Round 6 (§11, new agent).** Sharp certificate found and implemented (`checks/21_rankcert.py`, hooked into `21_probe.py` as
  `--tracecert`, `--lamrank`, `--vbcheck N`, `--rows-from JSON`): the **coinvariant module** `V̄ = V/Λ_+V` (Λ = colour-symmetric
  polynomials; dim `V̄_s = ∏ n_c!` = 2, 4, 8, 8, 24, 24) contains every simple `E_0(s)`-module (Lemma 11.1), so
  `dim E_0(s)/rad` = rank of the trace form of `V̄_s` (cheap), and `∏ n_c! = Σ m_T(v)·rk_Λ(Vg_T)` (Lemma 11.3). Calibration:
  sl_4 ω_2 96/96 both, D_4 ω_1 **512/512 both** (old certificate: artefact deficit at 32); negative controls (vertex probes
  only) detect the missing types: sl_4 4 vertices, D_4 72 vertices (trace deficit 118 = the 118 missed brane summands). Logs
  `21_logs/r6_tracecert_*.log`. Stray `21_logs/.log` renamed `cert_vertexonly_badargs_failed.log`. Next: D_5 ω_1, sl_6 ω_2
  (`--rows-from 21_data/cert_*_s23.json`), D_5 ω_5, then sl_6 ω_3 seed-23 rerun.
* §11.1–11.4 written (Lemmas 11.0–11.4). `--missing`: decompose `Ē(s)` (certified: Σ size² = rank τ) at deficit states and probe
  every block (Lemma 11.4, computed in `V̄` with the degree window). **D_5 ω_1 (seed 23, p 134217689) DECIDED: round-4/5 coverage
  was incomplete** (trace deficit at 111 vertices); `--missing` found **22 new types, all linear** (152 brane / 92 minimal
  summands); then both certificates hold at **2560/2560**: **449 types, 7390 → 2854 summands, all linear**, by h
  `1,12,52,105,145,279,316,352,330,352,316,279,145,105,52,12,1` (palindromic), cover `H^*(Q⁸)`. Logs
  `r6_missing_D5_w1_s23.log`, `r6_final_D5_w1_s23.log`; data `21_data/r6_missing_D5_w1_s23.json`. Next: sl_6 ω_2.
* **sl_6 ω_2 (seed 23, p 134217689) DECIDED:** deficit at 13 vertices; 4 new types (all linear, 16 / 12 summands); then both
  certificates **3840/3840**: **561 types, 11325 → 4273 summands, all linear**, by h
  `1,15,42,118,207,367,481,619,573,619,481,367,207,118,42,15,1` (palindromic), cover `H^*(Gr(2,6))` (log
  `r6_missing_A5_w2_s23.log`, data `21_data/r6_missing_A5_w2_s23.json`, 103 s, 0.6 GB). `--vbar` mode added to `21_probe.py`
  (χ_t probes computed in `V̄`): identical to the `V` probes on all 298 D_4 ω_1 probes (`r6_vbar_D4_w1_test.log`). Running:
  D_5 ω_5 `--missing` (`r6_missing_D5_w5_532143253.log`). Then: sl_6 ω_3 seed 23 with `--vbar`.
* D_5 ω_5 round 0: trace deficit at **183 of 512** vertices (total 626) — much larger gap. First run stopped (Sage generic
  matrices for p > 2^26: ~2 min per state; log `…_slow_sage_stopped.log`); `ebar_blocks` rewritten with numpy bulk products
  (reproduces sl_4 and D_5 ω_1 exactly, `r6_missing_*_v2.log`); rerun started. Seeds 11/23 agree probe by probe on the 200
  sl_6 ω_3 rows of the stopped round-5 run. `--hmax H` (truncated cube, multiplicities kept only for `h < H`) added for task (b).
* `missing_types` made incremental (largest deficit first, deficits of all vertices updated after each state, class probes in
  parallel) and `vprobe_run` made fast (reduce to a basis of span{U·x} ⊂ V̄_v first, then stream the y's): identical results on
  D_4 ω_1 (298/298 probes) and D_5 ω_1 (`r6_missing_D5_w1_s23_v3.log`, `_v4.log`).
* **D_5 ω_5 stack `532143253` (seed 11, p 268435399) DECIDED:** 46 states decomposed, **75 new types, all linear** (502 brane /
  90 minimal summands); then both certificates **512/512**: **354 types, 4056 → 520 summands, all linear**, by h
  `1,19,54,77,109,109,77,54,19,1` (palindromic). Log `r6_missing_D5_w5_532143253.log` (741 s, 0.84 GB), data
  `21_data/r6_missing_D5_w5_532143253.json`. Running: sl_6 ω_3 seed 23 `--vbar --missing` (`r6_vbar_A5_w3_321432543_s23.log`).
* **Task 2 done:** sl_6 ω_3 `321432543`, seed 23, p 134217689, all 1828 probes (`--vbar`, 23 min, data
  `21_data/r6_vbar_A5_w3_321432543_s23.json`): footprint and survivors **identical probe by probe** to the seed-11 run of round 4
  (1828/1828) and to the 200 V-probe rows of the stopped round-5 run; 296 types, 3785 → 453, all linear. Trace certificate at
  start: deficit at 111 of 512 vertices (total 311). `--missing` running.
* **sl_6 ω_3 stack DECIDED:** 58 new types, all linear; both certificates 512/512; **354 types, 4056 → 520, all linear**, by h
  `1,20,45,87,107,107,87,45,20,1`. (Same totals as D_5 ω_5, different minimal model — observation, §11.5.) **Task 1 is done for
  all four cases.** Next: task (b) cost measurement `checks/21_threshold_cost.py` (sl_8 ω_4), then `1221122` if cheap.
* Task (b), sl_8 ω_4 (`4321543265437654`, red 4): `21_threshold_cost.py` (log `r6_threshold_cost_A7_w4.log`): D(16, I) 0.2 s per
  vertex; at the cyclic top `{6,12,15,16}` it differs from the tree formula, at its 15 proper subsets not; dim V̄ = 3456, N_0 = 14;
  3456 colour-preserving bijections per pair of states. Truncated cube h ≤ 4 (`--hmax 4`, log `r6_threshold_A7_w4_h4_vertexlevel.log`):
  2517 vertices, 14119 components, 0 non-divisible, **Δ_q = h at all 2517 vertices** (vertex-linear, cyclic components included).
  New: `basis_bar` (Artin monomials as dots: same spans in `V̄`, validated D_4 298/298, D_5 identical), `--probe-verts`. One
  probe (state of `{12,15,16}`) **killed at the 1800 s limit** (2.74 GB): minimal model of sl_8 ω_4 **undecided** (§11.6 written).
  Running: `1221122` with `--vbar --tracecert --missing` (log `r6_vbar_A2_r2_1221122.log`, limit 1800 s).
* `1221122` (task 4): **probes done** (`--vbar`, 26 vertex classes, ~16 min): 8 types, 5760 brane summands, **minimal model 0 on
  all of them** (data `21_data/r6_vbar_A2_r2_1221122.json`). The certificate in the same run was killed at 14 GB (the probe pool
  was never closed — fixed in `analyse`), then at 12.35 GB with 3 workers (`…_killed_3workers.log`): `trace_rank` needs 6.6 GB
  at `1 1 1 W2 2 2 2 2` (`dim Ē = 3248 = Σ c_d²`; diagnosis `r6_mem_A2_r2_1221122_diag.log`). Rerunning serially
  (`r6_tracecert_A2_r2_1221122.log`).
* `1221122` serial certificate: **deficit at 72 of 128 vertices (Σm² deficit 4128)** — the 8 types are a small part. `--missing`
  stopped by me after ~8 min in the first block decomposition (144-dim `V̄`, slow Sage generic matrices for p > 2^26). Undecided
  (§11.7).
* **Round 6 finished; no process left running.** State for a successor: task 1 decided for D_5 ω_1, sl_6 ω_2 (cups) and both
  triple-colour stacks — all linear, coverage certified by the trace certificate (and the Λ-rank one), one specialisation each;
  rounds 4–5 had missed 22 / 4 / 58 / 75 types. Task 2 done (seed 23 = seed 11 probe by probe). Task (b) sl_8 ω_4: vertex-linear on
  `h ≤ 4`, minimal model undecided (probe cost). Task (c) `1221122`: undecided. If resumed: (1) a second prime/seed for the new
  types (`--rows-from 21_data/r6_missing_*.json --tracecert` at another seed re-uses the footprints only if the seed is the same —
  rerun `--missing` instead); (2) a prime `< 2^26` and a numpy Fitting decomposition for `1221122`; (3) a compiled `V̄` action for
  sl_8 ω_4, or probes restricted to the types meeting the cyclic top `{6,12,15,16}`.
* **Round 7 (fixer after R21c, 2026-11-29).** Part A (text repairs R21c §H.1–H.5) done, listed in the REVISION NOTES at the top.
  Part B: (1) positivity test (§12.1, `checks/F21c_positivity.py`), (2) characteristic 0 for the stacks (§12.2,
  `checks/F21c_char0stack.py`). Progress lines below; every heavy job under `22_watch.py --mem-gb 8`, one at a time.
  * 23:20 — method of §12.1 implemented (`F21c_positivity.py`: graded Cartan matrix of the types from the vertex
    multiplicities, Krull–Schmidt identity (12.1), interpolation mod `2^31 − 1`, verification at all state pairs). **Validation
    done:** sl_4 ω_2 (probe rows and 21_top data), D_4 ω_1 (both), sl_5 ω_2 (21_top), D_4 ω_3 (new probe run
    `F21c_logs/probe_D4_w3.log`: 124 types, 1018 → 554, trace certificate 512/512): **positivity holds in all four**, arrows
    180 / 948 / 1126 / 948 = §2.2; negative controls fire (negated offsets 76 / 1125 / 50 / 1149 violations; one offset ±1:
    7 / 10 / 11 / 10; R21c's path algebra: 2). Logs `F21c_logs/pos_*.log`.
  * **23:22 — predictions before the large runs** (recorded before running): D_5 ω_1 and sl_6 ω_2 cups: **pass** (confidence
    ~85%: the four exact cups pass, 23's geometric model predicts pure Ext, and canonical-basis projectives of KLR-type
    algebras are almost orthonormal); triple-colour stacks: **pass** (~65%: the same reasons, but an envelope resolves a
    standard-type module, not a simple one, and 230 of 354 types are single-term, so their offsets are pinned by one summand
    each and nothing else has constrained them). Cost: minutes, < 1 GB each. Failure mode to watch: `M` without full column
    rank (then the Cartan matrix is not determined by vertex multiplicities alone).
  * **23:24 — §12.1 DONE: positivity holds in all four large cases** (all ordered pairs of types, all regraded degrees ≤ 0;
    no sample): D_5 ω_1 cup (449 types, 0 violations of 201601 pairs, 4412 arrows; 12 s, 0.43 GB), sl_6 ω_2 cup (561, 0 of
    314721, 5766 arrows; 31 s, 0.68 GB), D_5 ω_5 stack and sl_6 ω_3 stack (354 each, 0 of 125316, 3282 arrows each — the
    `B'_1`, `B'_2` distributions of the two stacks coincide). `M` has full column rank in every case; the identity (12.1) holds
    at all pairs of vertex states; every `dim B'_1 ≤ 1`; controls fire (negated offsets 12289 / 19810 / 12205 / 12330
    violations; one offset ±1: 15 / 15 / 20 / 20). Logs `F21c_logs/pos_{D5_w1,A5_w2,D5_w5_532143253,A5_w3_321432543}.log`,
    data `F21c_data/pos_*.json`. Predictions confirmed. Next: §12.2 (characteristic 0 for the stacks).
  * **23:28 — §12.2 DONE: characteristic 0 holds for both stacks.** `F21c_char0stack.py` (candidates = basis braids × Artin
    dots as products of cached integer generator matrices on `V̄′` at parameters 1; ℚ-ranks certified multi-modularly with the
    Hadamard bound). Validation = R21c: sl_4 ω_2 56/56, D_4 ω_1 288/288, D_5 ω_1 1408/1408 states (author's `Σm²` at 96/96,
    512/512, 2560/2560 vertices). **D_5 ω_5 stack: 512/512 states, 512/512 vertices; sl_6 ω_3 stack: 512/512, 512/512**
    (certified rank over ℚ = rank over the author's `F_p` at parameters 1 = author's `Σm²`; `Σ = 5940` each; `dim Ē ≤ 132`; 11 s
    and 10 s, 0.19 GB). Logs `F21c_logs/char0_{D5_w5_532143253,A5_w3_321432543,D5_w1}.log`, data `F21c_data/char0_*.json`.
    Next: write §12, Status.
  * 23:40 — extra checks: `dim B′_2 ≤ #2-paths` everywhere (`F21c_logs/gen_deg2_necessary.log`; exact cases reproduce §4.2's
    `Σ dim B_2` = paths − relations); every type has in- and out-arrows, so positivity pins each offset
    (`F21c_logs/offsets_pinned.log`); stacks compared by colour refinement (`F21c_logs/stackcompare.log`). (A first version of
    the positivity log called the degree-2 generator count `X′_2` "dim B′_2"; relabelled and all ten runs repeated, same results.)
  * **Round 7 finished; no process left running.** §12 written; §0, Verdict, §4.4, §11.5, Status, Scripts, REVISION NOTES updated.
    State for a successor: positivity and characteristic 0 settled (computed) for the four large cases. Open: Koszulity of the
    basic algebras `B′` (other simples), quadraticity / generation in degree 1 (needs products, not only dimensions);
    exactness of the cup branes at all states (22 checks 5) and of the envelopes; the stack coincidence; sl_8 ω_4 and `1221122`.
* **Round 8 (2026-11-30, new agent): the whole sl_6 ω_3 cup (§13).** Input `22_data/brane_A5_w3.json.gz` (10 240 vertices).
  New script `checks/21_r8cup.py` (no klrw products; brane compiled from the file; restricted probes, §13.1): decompose `Ē(s)`
  at every vertex-state class, signature filter, local tests, probes only at candidate (state, shift) pairs. Data
  `checks/21_data/r8/<case>/`, logs `checks/21_logs/r8_*.log`. Every heavy job under `22_watch.py --mem-gb 12`, one at a time.
  * 01:40 — predictions recorded (§13.0). Validation done (§13.2): sl_4 ω_2, D_4 ω_1, **sl_6 ω_2** reproduce the known types,
    totals, terms by `h`, per-envelope numbers of 23 §9.3, both certificates at every vertex (sl_6 ω_2: 40 s instead of
    round 6's hour). Pool fix: no `maxtasksperchild` (a replaced fork worker deadlocked once; run killed, results kept).
  * 01:41–01:52 — sl_6 ω_3 (p = 134217689, seed 23): `check` passes (D² = 0 on V at 400 sources, negative control,
    compiler = klrw on 40 entries; `r8_check_A5_w3.log`); `decompose` 3264 / 3264 state classes complete (220 s, 4.97 GB,
    6 workers; `r8_decomp_A5_w3.log`); `types` **1120 types** in 277 s (7.2 GB, 8 workers; `r8_types_A5_w3.log`); `report`
    (`r8_report_A5_w3.log`) and `21_r8analyse.py` (`r8_analyse_A5_w3.log`): **trace and Λ-rank certificates 10240 / 10240;
    56 438 brane summands → 12 366; every type one offset and with survivors; by h
    `1,21,62,171,377,670,1028,1353,1678,1644,1678,…,1` (palindromic); cover = H^*(Gr(3,6)); envelopes 0, 19 = 354 / 4056 /
    520 (19 type by type = the stack); P1′ 1120 / 1120; 20 + 20 − 1 steady/costeady types with Ext = Schubert IP multiset;
    c_T = k_T (self-dual centre of the vertex characters) for all 1120.** Data file `21_data/r8_types_A5_w3.json`.
  * 01:55–02:02 — negative controls (analyse `--drop-type 313 / 48`: deficits exactly at the type's vertices; `types
    --drop-type 313`: re-found with one probe); validation logs rerun (`r8_validate_{A3_w2,D4_w1}.log`), `21_r8compare.py`:
    sl_6 ω_2 561/561, D_4 ω_1 124/124 types identical to round 6; **positivity 0 violations of 1 254 400 pairs, 13 772 arrows,
    (12.1) at all 6240² state pairs** (`r8_pos_A5_w3.log`, 490 s, 4.9 GB); **char 0: 6240/6240 states, 10240/10240 vertices**
    (`r8_char0_A5_w3.log`, 69 s). §§13.1–13.9 written.
  * 02:13 — second prime (p = 268435399, seed 11; `r8_secondprime_A5_w3.log`, 636 s): D² = 0 on V at all 10 240 sources,
    1120 types, certificates 10240/10240, **type by type identical to the first run** (`r8_compare_primes_A5_w3.log`). Entered
    in §13.3. **Round 8 finished; no process of mine left running.** State for a successor: §13 complete (predictions §13.0
    all confirmed, §13.8). Open: 23's P1 per envelope (data in `21_data/r8_types_A5_w3.json`), Koszulity of `B′`, exactness
    of the brane; the same pipeline should run unchanged on the D_5 ω_5 cup once front 22 has its whole brane.

## 0. Summary

* **Negative findings first.** (1) The iterated cone of stable envelopes is **not minimal** once a colour repeats: in sl_4 ω_2
  32 of 132 indecomposable summands cancel, in D_4 ω_1 464 of 1018, in sl_5 ω_2 592 of 1284 **[computed]**. (2) Its terms are
  therefore **not** the Koszul-dual basis, and the Koszul-dual basis is **not** indexed by the cube vertices (100 summands vs 96
  vertices for sl_4 ω_2). (3) "Koszul over `ℤ[r,t,u]` with parameters of positive degree" is the wrong notion: it would
  resolve a module of the degenerate algebra, the polynomial brane is not linear in any such grading, and over `R_pol` the
  algebra is not generated in degree 1 **[proved for ω_1]**. (4) The Koszulity theorems in the literature (Webster, arXiv:1409.4461
  Thm. 5.5) are for the **cyclotomic** tensor product algebra; the cup is resolved over the non-cyclotomic one, for which only a
  criterion is available **[literature, verified]**. *[Revised after R21: wrong for ω_1 — the ω_1 block is Koszul by BLPW, arXiv:1010.2001, Lemma 8.25; beyond ω_1 no Koszulity theorem for the non-cyclotomic algebra is known.]* *[Precision after R21b: this is the `sl_{n+1}` ω_1 block of §2.1 (not the `D_n` ω_1 branes of §2.2, §7.2), and it is Koszul **over any field of characteristic 0 with non-zero parameters** (BLPW at parameters 1, a real arrangement; transport by 20 Lemma 1.1, which needs (H1); Koszulity is invariant under field extension) — nothing over `ℚ[r,t,u]`, and over the Laurent ring "Koszul" has no meaning (`B_0` is not semisimple); cite arXiv:1010.2001v5, which corrects the proof of Lemma 8.25.]* (5) No closed combinatorial formula for the types and `B^!` beyond ω_1.
* **Positive findings.** With generic parameters (a field with non-zero numerical parameters; *[revised after R21 C4 / R21b:]*
  by 20 Lemma 1.1 the dimensions are those at parameters 1 and, gradewise, those over the Laurent ring, but "indecomposable /
  minimal / `dim Ext`" are statements over a field, not over the Laurent ring; `q`-grading, which is the only grading
  with parameters in degree 0 *among those induced by (F2)* [Revised after R21]):
  * ω_1, all `n`: the I-brane is the minimal **linear** resolution of the cup; the basic algebra is a hypertoric-type quiver
    algebra (orientations of `W_1–1–⋯–n–W_n`, the BLPW algebra of `n+1` generic hyperplanes without the boundedness relation),
    `Ext^*(L, L_b) = t^{z(b)}(1 + t² + ⋯ + t^{2(|b|−1)})` **[proved]**; its terms are the quadratic dual and its differential is the
    Koszul differential "one arrow at a time" — the (iii) terms of `GLUING.md` §2 are the contraction terms with an `ω` **[computed:
    n ≤ 4 resp. n ≤ 7]**.
  * sl_4 ω_2, D_4 ω_1, sl_5 ω_2: the **minimal model of the brane is linear**; all off-diagonal summands (divided-power shifts
    `±1, ±2` at vertices with adjacent or non-interacting twins) cancel; the cover multiplicities are `H^*(Gr(2,4))`, `H^*(Q⁶)`,
    `H^*(Gr(2,5))` (the unknot); ~~every other type has `t^z·H^*(product of projective spaces/Grassmannians)`~~ **[refuted, R21: 8 types of D_4 ω_1, ω_3 have `t(1+s)(1+s²)²`; withdrawn]**.
  * sl_4 ω_2, D_4 ω_1, sl_5 ω_2: the quadratic dual of the basic algebra on the types (180 / 948 / 1126 arrows, all
    `Hom_1` between types of dimension ≤ 1; 425 / 3565 / 4364 quadratic relations) has Koszul spaces at the cover equal to the
    terms of the minimal resolution, type by type and degree by degree **[computed]**; so the cup's minimal resolution is the
    Koszul complex `B ⊗ (B^!)^* e_cover`. *[Revised after R21: by Lemma 4.4(a) this match is equivalent to linearity (a check of the
    code, not further evidence); the identification with the Koszul complex is Lemma 4.4(b) applied to the linear minimal model.]* For sl_4 ω_2 the block has exactly 34 indecomposables, all used by the cup.
  * The tree formula's exchange terms `r_c t_{cc'}` are arrows of the basic algebra written in the non-basic presentation; the
    non-linear part of the brane is exactly the contractible part at the off-diagonal summands **[computed, sl_4 ω_2]**.
    *[Revised after R21: true for sl_4 ω_2 only, and there both endpoints are indecomposable; in D_4 ω_1 and sl_5 ω_2 some exchange
    components restrict to isomorphisms and degree-2 maps.]*
  * *[Added after R21c; rounds 4–7, §§9–12.]* **Beyond multiplicity two.** For the D_5 ω_1 cup (449 types, 7390 → 2854
    summands), the sl_6 ω_2 cup (561 types, 11325 → 4273) and the two triple-colour stacks D_5 ω_5 `532143253` and sl_6 ω_3
    `321432543` (single envelopes; 354 types, 4056 → 520 each) the coverage of the types is certified (trace certificate,
    Lemma 11.1, Cor. 11.2) and **every type of the minimal model has a single offset `a − h`** **[computed over `GF(p)`, one prime
    each in the author's runs (§11.5); R21c reproduced the whole D_5 ω_1 cup and the D_5 ω_5 stack (vertex level, new types)
    at another prime]**. A single offset per type is *necessary* for linearity in the sense of §1; linearity, and with it the
    identification with the Koszul complex of Lemma 4.4, needs in addition *positivity* of the basic algebra regraded by the
    offsets (R21c §C). **Round 7 (§12): positivity holds in all four cases** (all ordered pairs of types; exact graded Cartan
    matrices recovered from the certified multiplicities; validated on the four exact cases with negative controls), and **the
    decomposition into types is that of characteristic 0 at generic parameters in all four** (exact ℚ-ranks of the trace forms at
    parameters 1 equal the mod-p ranks at every vertex state: cups R21c §B.4, stacks §12.2) **[computed]**. So the minimal
    models of the two cups and the two stacks are **linear in the §1 sense**, also in characteristic 0; for the cups this makes
    the minimal resolution the Koszul complex `B′ ⊗ K_• e_cover` (Lemma 4.4(b)), given that the brane resolves `L` (22, checked
    at 5 states per brane). For the stacks the statement is "the envelope's minimal model is a linear complex", i.e. a linear
    minimal resolution of the envelope's `H_0` (a Koszul module) if the envelope is exact in positive degrees — not "the Koszul
    complex of a simple module": an envelope resolves a standard-type module (23), not a simple one.
  * *[Round 8, §13.]* **The whole sl_6 ω_3 cup** (front 22's brane, 10 240 vertices; the first cup with a colour three times):
    **1120 types** (= 23's prediction), coverage certified at every vertex, characteristic 0 at every vertex state; every
    type one offset, positivity holds, so **the minimal model is linear: 56 438 → 12 366 summands**, palindromic, cover
    `H^*(Gr(3,6))`; per envelope linear, the single stack reappears as envelopes 0 and 19, P1′ holds type by type; the 39
    types of `Irr T^±` carry the Schubert `IP` polynomials of `Gr(3,6)`; `c_T = k_T` (Webster's normalisation) for all
    types **[computed]**. New method: restricted probes (Lemmas 13.1–13.3), ~5 min instead of days.
* **Verdict.** *[Revised after R21]* (i) Generic parameters: viable **for the cup module**: its minimal resolution is linear, hence is
  the Koszul complex of the basic algebra (Lemma 4.4) — proved for ω_1, exact computation (R21) for sl_4 ω_2, D_4 ω_1, D_4 ω_3,
  sl_5 ω_2; Koszulity of the algebra beyond `sl_{n+1}` ω_1 (BLPW, over a field, §5) is untested, and "closed form" is so far a restatement, since `B` and `B^!` are
  only computed (≤ 143 types). Original wording: the cup is (computationally) a Koszul module, and its resolution in closed form
  is the Koszul complex of the basic algebra; what is missing is a combinatorial model of the basic algebra and of `B^!e_cover`
  (done for ω_1) and a proof of Koszulity (routes in §6). (ii) Polynomial parameters: not in the classical sense; obtain the
  polynomial model from the Laurent one by rescaling. *[Added after R21c]* (iii) Beyond multiplicity two (D_5 ω_1, sl_6 ω_2
  cups; triple-colour stacks): one offset per type with certified coverage **[computed, mod p]**, and positivity of the
  regraded basic algebra **[computed, §12.1]**, hence linear in the §1 sense; characteristic 0 at generic parameters for all
  four **[computed: cups R21c §B.4, stacks §12.2]**. For the cups the minimal resolution is the Koszul complex of the basic
  algebra (Lemma 4.4(b); given that the brane resolves `L`). Koszulity of the basic algebras themselves is untested.

## 1. Setting and the notion of Koszulity used

Algebra, gradings, cube and brane conventions: `PROOFS.md` §1, `02` §1, `15` §§0–1. Throughout, *generic* means: a
field `κ` (in the computations: ℚ for ω_1, `GF(p)` with `p ≈ 2^{31}` and random parameter values for the stored branes; *[after R21c:]* rounds 4–6 use the 28-/27-bit primes `p = 268435399`, `134217689`) and a ring map `R → κ` sending every `r_c, t_{cc'}, u_c` to a non-zero number;
"over `R`" means the Laurent ring. A *component* of a map between sums of `P_v = Ae_v⟨−Δ(v)⟩` is an element of
`e_vAe_w` of degree `Δ(v) − Δ(w)`. *Linear* (for a complex of graded projectives over a graded algebra whose basic
algebra `B` is non-negatively graded with `B_0` semisimple): after decomposing every term into indecomposables
`P_b⟨s⟩`, the summands in homological degree `h` all have `s = h + const`. A linear complex of such projectives is
automatically minimal (all components have degree 1, hence lie in the radical).

**Remark 1.1 (which gradings can make a complex linear) [proved].** Let `φ` be a functional on the grading group of
(F2) under which every parameter has degree 0. Then `φ(deg r_c) = 0` gives `φ(σ_c) = −φ(δ_c)`, `φ(deg t_{cc'}) = 0`
gives `φ(δ_c) = 2φ(ε_{cc'})`, `φ(deg u_c) = 0` gives `φ(δ_c) = 2φ(ε_{cW})`. On a connected diagram all `φ(ε)` are then equal,
to `b` say, and `φ(q) + b =: a` is the `φ`-degree of a crossing of adjacent colours, so
`φ(dot) = 2a`, `φ(same-colour crossing) = −2a`, `φ(red–black crossing of colour k) = a`. Hence **in every grading in which the
parameters have degree 0, the generators have degrees proportional to their `q`-degrees**: the `q`-grading is the only
candidate when the parameters are specialised to numbers, and specialising loses nothing of it (parameters have `q`-degree
0). Gradings in which some parameter has non-zero degree are discussed in §3.

*Cross-reference.* Front 20 (`20_module_level.md` Lemma 1.1, not refereed) proves the cleaner form of the next remark by a
character `χ : G → κ^×` (κ algebraically closed), and computes (§5 there, parameters 1) that the sl_4 ω_2, D_4 ω_1 and
sl_5 ω_2 branes are exact in positive degrees with `H_0` the simple module one-dimensional at the states `W_L w W_R`
(`w` a linear extension), and that over `R_pol` they are not resolutions. Below, "the brane resolves the cup" uses this
for those cases and `02` Thm. 8.1 for ω_1.

**Remark 1.2 (generic parameters are a trivial deformation) [proved, standard].** Over `R` (or generic `κ`) the algebra
is isomorphic, by a rescaling of generators that is homogeneous for the full multigrading, to the base change of the
standard KLRW algebra (`r = t = u = 1`): `ψ_{cc} ↦ ψ_{cc}/r_c` removes `r` (`PROOFS.md` §1.1, last line), on a forest
the dots can be rescaled by `λ_c` with `λ_c/λ_{c'} = −t_{c'c}/t_{cc'}` so that `Q_{cc'} ∝ x_c − x_{c'}` and the crossings absorb
the rest, and the red–black crossings absorb `u`; the braid constants `r t`, `r u` follow. So "Koszul with the parameters
switched on" over generic `κ` (over `R` only in the gradewise sense of 20 Lemma 1.1(b): "Koszul" needs a field, R21b §E) is the Koszulity question for the standard (non-cyclotomic) KLRW algebra in its
`q`-grading; the parameters only re-enter as the monomials forced by the multidegree (as in `02` Cor. 6.4(c)). The genuine
deformation is the passage to the polynomial ring `R_pol`, where the parameters may vanish (§3).

## 2. Task A — minimality and linearity of the resolutions we have

### 2.1 ω_1

(Throughout, a bare "ω_1" means the `sl_{n+1}` ω_1 setting of `02`, colours `1..n`; the `D_n` ω_1 branes of §2.2, §7.2 are
always written with their type.) Notation of `02`: labels `0 = W_1, 1, …, n, n+1 = W_n`, edges `x = 0..n` (the pairs `{x, x+1}`), order bits `o_x(s)`.
For a vertex `v = (k; A, C)` write `b(v) = o(e_v) ∈ {0,1}^{n+1}`.

**Proposition 2.1 (the basic algebra of the ω_1 block) [proved, from `02` Lemmas 2.3, 2.6 and Prop. 6.1].** Over a field `κ`
with non-zero parameters (generic `κ`), in the `q`-grading. *[R21 C4, applied after R21b: "over `R` or generic `κ`" before;
"local" and the classification of the indecomposables are statements over a field; over the Laurent ring `R` only the
gradewise dimension statements transfer, 20 Lemma 1.1(b).]*
1. `P_s ≅ P_{s'}` (by a homogeneous isomorphism of degree 0) iff `o(s) = o(s')`; `End(P_s) = e(s)Ae(s) = S = κ[x_1..x_n]`
   (dots in degree 2), so every `P_s` is indecomposable, and the indecomposable projectives of the block up to shift
   are `P_b`, `b ∈ {0,1}^{n+1} ∖ {0…0}` (`2^{n+1} − 1` of them).
2. The basic algebra `B` has `e_bBe_{b'} = S·a_{bb'}` with `a_{bb'} = β(s_b, s_{b'})` (fixed representative states `s_b`),
   `deg_q a_{bb'} = #{x : b_x ≠ b'_x}`, and `a_{bb'}a_{b'b''} = Q_{D}a_{bb''}`, `D` = edges flipped twice. It is generated in
   degree 1 by the arrows `b → b ⊕ e_x` (flip one edge), with the quadratic relations: squares commute; at each `b` the
   2-cycles `p_x = a_{b,b⊕e_x}a_{b⊕e_x,b} = Q_x e_b` satisfy exactly the linear relations of the available `Q_x`
   (one relation `Σ_x (−1)^x T_x p_x = 0` if all `n+1` neighbours exist, none if `b` is a unit vector).
3. (So `B` is a hypertoric-type quiver algebra: chambers `b` of `n+1` generic affine hyperplanes in `κ^n`, all chambers
   except one, the 2-cycle through hyperplane `x` equal to the linear form `Q_x`; cf. §5.)

*Proof.* (1) By `02` Lemma 2.6, `e(s)Ae(s') = S·β(s,s')`, and by Prop. 6.1 the `q`-degree of `β(s,s')` is the number of edges `x`
with `o_x(s) ≠ o_x(s')`. If `o(s) = o(s')`, Lemma 2.3 gives `β(s,s')β(s',s) = e(s)` (no edge crosses twice): an isomorphism of
degree 0. If not, every element of `e(s)Ae(s')Ae(s)` has `q`-degree ≥ 2 while `End(P_s)_0 = κ`, so there is no isomorphism.
`End(P_s) = S` is non-negatively graded with degree-0 part `κ`, hence local. An orientation `b` of the path `0–1–⋯–(n+1)` is
realised by a state iff some linear extension puts `0` before `n+1`, i.e. iff `b ≠ 0…0`. (2) The product rule is Lemma 2.3
transported by the isomorphisms of (1) (the transport adds no double crossings, since the representatives have the same
order bits). Degree 1: arrows flip one edge; dots: every `b ≠ 0` has at least `n` realised neighbours, and any `n` of
`Q_0..Q_n` are linearly independent (the unique relation, `02` Lemma 5.1, has all coefficients non-zero), so the 2-cycles
span `S_1 e_b`. The kernel of `B_1 ⊗_{B_0} B_1 → B_2` is spanned by the listed relations (distance-2 paths all map to the same
basis element `a_{bb''}`; 2-cycles map to `Q_x e_b ∈ S_1`). ∎ (That `B` is *presented* by these quadratic relations is not
needed below; it is consistent with the computations of Prop. 2.3.)

**Proposition 2.2 (the ω_1 I-brane is the minimal linear resolution) [proved].** For every `n ≥ 1`, over a field `κ` with
non-zero parameters (generic `κ`; *[R21 C4, applied after R21b]* items 1 and 2 do not depend on the ring, but "minimal" and
`dim Ext` in item 3 need a field; over the Laurent ring `R` only gradewise statements are available, 20 Lemma 1.1(b)):
1. every term of the formula flips exactly one edge (`b(w) = b(v) ⊕ e_x`), so every component is a Laurent monomial times
   the arrow `a_{b(v)b(w)}` of `B_1`; no component is an isomorphism;
2. `Δ_q(v) = hdeg(v) + n + 1` for every vertex;
3. hence the I-brane is a linear, minimal projective resolution of the cup `L` (`02` Thm. 8.1), and
   `dim Ext^h(L, L_b) = #{v : b(v) = b, hdeg(v) = h}`; explicitly the vertices with `b(v) = b` are in bijection with the
   positions `k` of the ones of `b` (`v = (k; {x+1 : x<k, b_x=0}, {x : x>k, b_x=0})`), so
   
       Σ_h dim Ext^h(L, L_b) t^h = t^{z(b)} (1 + t² + ⋯ + t^{2(|b|−1)}),   z(b) = #zeros of b, |b| = #ones,
   
   and `Ext^*(L, L) = ⊕_{k=0}^n κ[−2k]` (the graded dimension of `H^*(ℙ^n)`, the `sl_{n+1}` unknot).

*Proof.* (1) is in the proof of `02` Lemma 3.4 (for each type the edges with changed order bit are listed: exactly one).
(2) `Δ_q(v) = Σ_x m_x(v) = Σ_x o_x(v) + 2k + 2|C|` (`02` Def. 6.2); `o_x = 0` iff `x+1 ∈ A` or `x ∈ C`, never both (that would need
`x+1 ≤ k < x`), so `Σ_x o_x = n+1−|A|−|C|`, and `hdeg = 2k − |A| + |C|`. (3) Components of degree 1 between the
indecomposables of Prop. 2.1 lie in the radical, so the resolution is minimal, and minimal resolutions compute Ext. For
the bijection: `o_x = 0` forces `x+1 ∈ A` (possible iff `x < k`) or `x ∈ C` (iff `x > k`); so `b_k = 1`, and `b` and `k` determine
`A, C`. Then `hdeg = 2·#{x<k : b_x = 1} + z(b)`. ∎ Checked: `21_omega1.py` (a), (b), `n ≤ 7` (log `21_logs/omega1_abd_n7.log`).

**Proposition 2.3 (the terms are the quadratic dual; the differential is the Koszul differential) [(1), (2′): proved for every
`n` (Prop. 2.2 + Lemma 4.4), computed for `n ≤ 4` resp. `n = 2, 3`; (2): computed, `n ≤ 7`; (3): computed, `n ≤ 4`, superseded
by BLPW 2012 Lemma 8.25 (§5)].** *[Header revised after R21b; it read "[computed, `n ≤ 4`; shape `n ≤ 7`]".]* (`21_omega1.py`,
logs `21_logs/omega1_full_n4.log`, `omega1_abd_n7.log`.)
1. With `K_h = ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}` (`V = B_1`, `R` the quadratic relations of Prop. 2.1(2), generic rational
   parameters), `dim e_b K_h e_{1…1}` equals the table of Prop. 2.2(3) for every `b` and `h`, `n ≤ 4`. `dim K = dim B^! =
   8, 48, 256, 1280 = (n+1)4^n` for `n = 1..4`. *Negative control:* without the 2-cycle relations the spaces collapse
   (`K_h = 0` for `h > n+1`) and the comparison fails.
2. Label `v ↔ (b(v), j(v))`, `j = #{x < k : b_x = 1}` (a bijection onto `{(b, j) : 0 ≤ j < |b|}`). Every term of the formula
   flipping edge `x` goes `(b, j) → (b ⊕ e_x, j)` if `b_x = 0` and `(b, j) → (b ⊕ e_x, j − 1)` if `b_x = 1`, and conversely every such
   pair with both ends existing is a term: 4, 24, 96, 320, 960, 2688, 7168 terms for `n = 1..7`, all of them.
2′. *The I-brane is the Koszul complex, with coefficients* (`21_omega1.py` (f), log `21_logs/omega1_full_n3_f.log`, `n = 2, 3`):
   define for each vertex the path vector `p(v) = Σ_w c_{vw} · (a_{b(v)b(w)} ⊗ p(w))` (the actual signed Laurent coefficients of the
   formula, parameters evaluated at the same random values as `B`), `p(cover) = e_{1…1}`. Then every `p(v)` lies in `K_{h(v)}`, and
   the `p(v)` with `b(v) = b`, `h(v) = h` form a basis of `e_bK_he_{1…1}`. Since the Koszul differential is "peel off the first
   letter", `v ↦ p(v)` is an isomorphism of the I-brane onto the Koszul complex. *Negative control:* one coefficient doubled
   puts 4 path vectors outside `K_h`.
3. `B` satisfies the numerical Koszul identity `H_B(t)·H_{B^!}(−t) = 1` (matrix Hilbert series, `H_B(t)_{bb'} = t^{d(b,b')}/(1−t²)^n`)
   up to `t^{2n+4}`, `n ≤ 4` — consistent with `B` being Koszul (not proved; only `L = L_{1…1}` is proved to have a linear
   resolution).

*Reading* (consistent with the dimensions and with item 2; not checked element by element). `e_bB^!e_{1…1}` has the basis `ω^j a_b` (`a_b` = the product of the dual arrows flipping the zeros of `b`, `ω` = the class
of a 2-cycle, all 2-cycles being proportional to it with factors `±T_x`), `0 ≤ j < |b|`; a term with `b_x = 0` deletes the flip
of `x` from `a_b`, a term with `b_x = 1` uses one `ω` to flip `x`. In the language of `02`: internal moves, (i) and (ii) change
`b` in a zero-creating or zero-removing way at the boundary of the block, and the terms (iii) — "a second colour raised" —
are exactly the contraction terms `b_x = 1` at an edge `x` outside the block, i.e. **the whole ω_1 formula is the Koszul
differential "one generator at a time"**. Since both complexes are minimal linear resolutions of `L`, they are isomorphic
(uniqueness of minimal resolutions) *[Revised after R21: this presupposed exactness of the Koszul complex; it now follows from
Lemma 4.4(b) (and from BLPW 2012 Lemma 8.25), and items 1, 2′ hold for every `n` by Prop. 2.2 + Lemma 4.4]*; the term-by-term match of item 2 says that the isomorphism can be taken diagonal in
these bases (it was not computed with coefficients; the support match and the uniqueness of the coefficient monomials, `02`
Cor. 6.4(c), make that a routine check).

### 2.2 The stored whole branes

**Method** (`21_branes.py`, `21_top.py`; generic parameters = random non-zero residues mod a prime, `q`-grading).
1. *Vertices.* `h(k, U) = |J_k| + |U|`; every stored component lowers it by 1. The full multidegree `Δ` of every vertex is
   obtained by propagating klrw's degrees of the stored components; consistency is checked on every component.
2. *Decomposition.* For every state `s` of the brane: `E_0 = (e_sAe_s)_0` on the basis `x^βψ_w` of the basis theorem,
   products by klrw, parameters evaluated mod `p`; a complete set of primitive orthogonal idempotents by iterated splitting
   with random elements; each corner checked local.
3. *Types.* `g ≅ g_T⟨ρ⟩` iff the composition pairing `(g_TAg)_ρ × (gAg_T)_{−ρ} → (g_TAg_T)_0` is non-zero; `(g_TAg_T)_0 = κ g_T` is
   checked for every representative. A summand `g` of the vertex `v` sits at the *position* `a = Δ_q(v) + ρ`.
4. *Top complex* `T = P ⊗_A A/J`: for a component `d` and summands of the same type at the same position, the entry is the
   coefficient of `g_T` in `c_g d c'_{g'}` (`c, c'` the stored isomorphisms). `H_h(T)` at `(T, a)` is the multiplicity of
   `P_T⟨a⟩` in degree `h` of the **minimal** resolution (`= dim Ext^h(L, L_T⟨a⟩)`). Checks: `top(d)² = 0`; negative control:
   one entry doubled makes `top(d)² ≠ 0`; a second seed and a second prime give the same numbers; *positivity*: in the
   normalisation of the representatives, `Hom(P_T, P_{T'})_m = 0` for `m < 0` and `= κδ_{TT'}` for `m = 0` (so this is a
   grading of the basic algebra in which "linear" has its Koszul meaning, §1).

**sl_4 ω_2** (`brane_A3_w2.json`; logs `21_logs/top_A3_w2_seed11.log`, `…_seed5.log`; data `21_data/top_A3_w2.json`)
**[computed]**:
* 96 vertices, 452 components; `Δ_q(v) = h(v)` at every vertex (so every component has `q`-degree 1); the vertex degrees in
  the full multigrading are consistent.
* 56 distinct states; 32 give indecomposable `P_s`, 24 split into two summands: 18 "Serre-type" states (two twins separated
  by one adjacent strand or by the red strand of their colour: `2 1 2`, `2 3 2`, `2 W2 2`; `End_0` 2-dimensional; 28 vertices)
  into two summands at the **same** shift, and 6 states with **adjacent twins** (`… 2 2 …`; `End_{−2} ≠ 0`; 8 vertices) into
  `P'⟨h+1⟩ ⊕ P'⟨h−1⟩`. In all, 132 indecomposable summands, of 34 types.
* **The brane is not minimal.** 32 summands cancel in the top complex, in 16 pairs: every summand of every adjacent-twin
  vertex cancels against a Serre-type summand of a neighbouring vertex (`h ± 1`); nothing else cancels. Example: type 8 at
  position 7: `2 2 W2 1 3 W2` (h = 6) against `2 W2 2 1 3 W2` (h = 7).
* **The minimal resolution is linear.** 100 summands; every surviving summand of every type sits at position `a = h`.
  Positivity holds, and `dim Hom(P_T, P_{T'})_1 ∈ {0, 1}` for all 34² pairs (180 non-zero).
* *Multiplicities* `Σ_h dim Ext^h(L, L_T) t^h` (34 types): the cover `W2 2 1 3 2 W2`: `1 + t² + 2t⁴ + t⁶ + t⁸` (the Poincaré
  polynomial of `Gr(2,4)`, i.e. the `sl_4`, `ω_2` unknot — an independent check); 12 types `t³(1+t²)`; 6 types
  `t(1+t²)(1+t²+t⁴)`; 8 types `t²(1+t²+t⁴)`; 6 types `t⁴`; 1 type `t²(1+t²)²`. Total `100`. (Full list in the log.)
  In every case `t^{z_T}·P_T(t²)` with `P_T` the Poincaré polynomial of a product of projective spaces or `Gr(2,4)`, as for `ω_1`
  (`t^{z(b)}·[ℙ^{|b|−1}]`) (observation; `z_T` is not the quiver distance to the cover, §4.3).

**D_4 ω_1 and sl_5 ω_2** (`brane_D4_w1.json`, `brane_A4_w2.json` = dump chains; logs `21_logs/top_*_seed11.log`,
`21_logs/dual_*.log`; data `21_data/top_*.json`) **[computed]**:

| | D_4 ω_1 | sl_5 ω_2 |
|---|---|---|
| vertices / components | 512 / 4048 | 640 / 5381 |
| `Δ_q − h` | 0 at every vertex | 0 at every vertex |
| distinct states (split into 1/2/3/4 summands) | 288 (90/110/58/30) | 372 (115/139/74/44) |
| indecomposable summands in the brane | 1018 | 1284 |
| summands of the minimal resolution | **554** (464 cancel) | **692** (592 cancel) |
| types | 124 | 143 |
| one offset `a − h` per type | yes (offsets 0, +1, −1 for 118, 4, 2 types) | yes (0, +1, −1 for 141, 1, 1) |
| positivity after normalising each type by its offset | yes | yes |
| `dim B_1(T, T')` | 0 or 1 (948 arrows) | 0 or 1 (1126 arrows) |
| terms of the minimal resolution by `h` | `1,9,26,35,83,76,94,76,83,35,26,9,1` | `1,10,21,57,77,129,102,129,77,57,21,10,1` |
| cover: `Σ_h dim Ext^h(L, L) t^h` | `1+t²+t⁴+2t⁶+t⁸+t¹⁰+t¹²` = `H^*(Q⁶)`, `Q⁶ = D_4/P_1` ✓ | `1+t²+2t⁴+2t⁶+2t⁸+t¹⁰+t¹²` = `H^*(Gr(2,5))` ✓ |
| distinct Ext polynomials | 11 | 11 |

*Two consistency checks* (logs `21_logs/dual_A4_w2_canon.log`, `dual_D4_w3.log`) **[computed]**: the sl_5 ω_2 brane with the
*canonical* chains (a different complex: 5405 components, other gluing maps) has the same minimal resolution — 692 summands,
the same multiset of 143 Ext polynomials, same counts by `h`, same Koszul-space agreement — as it must, minimal resolutions
being unique; D_4 ω_3 gives exactly the numbers of D_4 ω_1 (triality), with all offsets 0.

*Where the non-linearity sits.* Normalised offsets `a − s_T − h` of all summands of the brane: sl_4 ω_2 `{0: 116, ±1: 8}` (8 of
96 vertices off the diagonal), D_4 ω_1 `{0: 774, ±1: 116, ±2: 6}` (102 of 512 vertices), sl_5 ω_2 `{0: 972, ±1: 148, ±2: 8}`
(128 of 640 vertices). The off-diagonal summands come in `±` pairs (quantum-number multiplicities `q + q^{−1}`,
`q² + 2 + q^{−2}` of divided powers), **all of them cancel**, each against a summand of the neighbouring degree with offset one
closer to 0 (as pairs: every cancelling pair has offsets `{±2, ±1}` or `{±1, 0}`; in D_4 ω_1 two blocks have no diagonal summand
at all, §7.4), and the remaining cancellations are forced by that count (D_4 ω_1: `2(6 + 110 + 6 + 110) = 464`). So "the
minimal model is linear" is equivalent here to "every off-diagonal summand of a vertex projective cancels".

So **in all three cases with repeated colours the iterated cone is far from minimal (about half of the summands cancel) and
its minimal model is linear** *(three cases computed; R21 C8)*. ~~Every type's Ext polynomial is again `t^z` times the Poincaré polynomial of a product of
projective spaces, quadrics or Grassmannians~~ **[refuted, R21 §B.4: 8 types of D_4 ω_1 and ω_3 have `t(1+s)(1+s²)²`, `s = t²`
(`b_2 = 1`, 8 cells in dimension 5: no such product); withdrawn]** (examples that do factor: `t(1+t²)²(1+t²+t⁴+t⁶)`, `ℙ¹×ℙ¹×ℙ³`, in D_4 ω_1; `t(1+t²+t⁴)(1+t²+t⁴+t⁶)`,
`ℙ²×ℙ³`, in sl_5 ω_2). (A type's offset ≠ 0 only means that its representative was found as a shifted summand; after
renormalising, every surviving summand sits at position `h`. The offsets depend on the representative and are not invariants, R21 C7.)
*[Added after R21:]* positivity was checked here only for normalised degrees `≥ −4`; R21 checked the complete range in all five
branes (positivity holds), and found `B_2` spanned by products of arrows in all four cases (exact over ℚ, `R21_sl4.py --extra`).

## 3. Task B — what the components of the differential are

**3.1 The grading.** By Remark 1.1, *among the gradings induced by functionals on the (F2) grading group* (R21 C3, applied after
R21b: inner regradings, which shift the idempotents, also give the parameters degree 0, and §2.2 uses one — the type offsets),
the only grading in which the parameters have degree 0 is the `q`-grading (up to
functionals vanishing on all generators), and in it every stored brane is linear *at the level of the vertex projectives*:
`Δ_q(v) = h(v) + const` at every vertex of every brane computed (ω_1: proved, Prop. 2.2(2); sl_4 ω_2, D_4 ω_1, sl_5 ω_2:
computed, §2.2). So every component is an element of `q`-degree exactly 1 of `e_vAe_w`.

*Gradings with parameters of positive degree* (option "Koszul over the graded base ring") **[proved for ω_1]**. For ω_1 the
functionals `φ` with `φ(Δ(v) − Δ(w)) = 1` for every term are exactly those with `φ(q + ε_x) = 1` for all edges `x` (every edge is
flipped by an internal term with coefficient 1; the vertex degrees lie in the span of the `E_x = q + ε_x`, `21_omega1.py` (a)).
Such a `φ` can give `t, u` positive degree (e.g. `φ(q) = 1, φ(ε) = 0, φ(δ_c) = −1`: arrows, dots, `t`, `u` all of degree 1, and the
relations `ψ² = t x + t' x'` homogeneous). But in the Laurent formula the coefficients `∏τ^{±1}` have `φ`-degree 0, and in the
polynomial model (`02` Cor. 6.5) the rescaling `f(k)` of `S_k` has `φ`-degree `φ(f(k)) ≠ 0` as soon as `φ(t) > 0`, so a gluing term
`S_k → S_l` gets degree `1 + φ(f(k)/f(l)) > 1`: **in any grading with parameters of positive degree the polynomial brane is not
linear** — its gluing terms are positive-degree parameter multiples of arrows. Moreover the simple module of such a
"Koszul over `ℤ[r,t,u]`" theory is the one on which the parameters act by 0, i.e. a module over the degenerate algebra
(`r = t = u = 0`), not the cup. Over `R_pol` with parameters in degree 0 the algebra is not generated in degree 1 (for `n = 1`:
at the vertex `01` the only 2-cycle is `u_1x_1`, and `x_1 ∉ ℤ[u_1]·u_1x_1`), so classical Koszul theory does not apply there.
**Conclusion: the Koszulity at stake is that of the algebra over a field with generic numerical parameters, `q`-graded**
(option (i) of the brief); the `q`-grading is not lost by specialising. The polynomial deformation is a separate question
(§6).

**3.2 What the components are, as elements of the algebra** (`21_compB.py`, log `21_logs/compB_A3_w2.log`) **[computed,
sl_4 ω_2]**. In the presentation by the cube idempotents the components are *not* single crossings: δ₀ moves are long braids
(one strand passes `W` and all earlier slots: degree-0 crossings, `+1` for adjacent colours, `−2` for its own colour), exchange
terms carry `r_c t_{cc'}` and same-colour crossings, gluing components carry dots and `r^{±1}`; all of `q`-degree 1. On
indecomposable summands (types `T` normalised as in §2.2) every component restricts to one of: a scalar multiple of the unique
arrow of `B_1(T, T')` (`dim ≤ 1`), a degree-0 isomorphism between equal types (the cancelling pairs), or a degree-2 map between
the shifted summands `P'⟨h ± 1⟩` of the adjacent-twin vertices. Counts (components / restrictions):

| origin | components | arrow restrictions | isomorphisms (in components) | degree-2 restrictions |
|---|---|---|---|---|
| δ₀ (envelope, no pair) | 192 | 232 | 28 (28) | 60 |
| exchange term (envelope, `r t`) | 8 | 8 | 0 | 0 |
| gluing, order 1 | 154 | 178 | 16 (16) | 34 |
| gluing, order 2 | 82 | 62 | 0 | 24 |
| gluing, order 3 | 16 | 10 | 0 | 6 |

So: **the exchange terms `r_c t_{cc'}` of the tree formula are arrows of the basic algebra** (every one of them restricts to a
non-zero multiple of an arrow between two types and to nothing else); with generic parameters `r t` is just a non-zero scalar.
~~needed because the cube vertex `P_I` is a sum of two indecomposables when a twin pair is separated by a single linker~~
*[Revised after R21: in all 8 cases both endpoints are indecomposable, so this reason is wrong; and in D_4 ω_1 (8 of 96) and sl_5 ω_2
(20 of 136) exchange components also restrict to degree-0 isomorphisms and degree-2 maps (R21 §B.4). What is true: in sl_4 ω_2 every
exchange component is a scalar multiple of a single arrow between two indecomposable vertex projectives.]* The
non-linear part of the brane consists exactly of the components touching the 8 adjacent-twin vertices (isomorphisms and
degree-2 pieces); it is contractible (§2.2) and disappears in the minimal model.

## 4. Task C — the quadratic dual, locally

**4.1 ω_1 (`sl_2 … sl_5`)**: Prop. 2.1–2.3. The algebra is quadratic, the quadratic dual is computed exactly, its Koszul spaces
at the cover are the I-brane's terms, and the I-brane's differential is the Koszul differential term by term (support).

**4.2 sl_4 ω_2** (`21_dual.py`, log `21_logs/dual_A3_w2.log`) **[computed, generic parameters mod p]**. `B := eAe`, `e` = the sum
of the representatives of the 34 types of the minimal resolution (§2.2), graded by `q` (normalised; positivity checked).
* `B_1`: 180 arrows (each `Hom(P_T, P_{T'})_1` is 0- or 1-dimensional). `B` is generated in degree 1 up to degree 2 (every
  `(eAe)_2` between types is spanned by products of arrows).
* Quadratic relations `R = ker(B_1 ⊗ B_1 → B_2)`: 980 length-2 paths, 425 relations: 52 single paths that vanish (zero
  relations), 100 commuting squares (2 paths, 1 relation), 160 blocks with 3 paths (88 with 1, 72 with 2 relations), and 28
  blocks of 2-cycles at a type (4–7 cycles with 1–3 relations — the analogue of `Σ(−1)^xT_xQ_x = 0`).
* Koszul spaces `K_h = ⋂ V^iRV^j`: total dimensions `180, 425, 452, 353, 156, 55, 12, 1` for `h = 1..8` (all endpoints).
* **`dim e_T K_h e_cover` equals the multiplicity of `P_T` in degree `h` of the minimal resolution, for all 34 types and all `h`.**
  Negative control: dropping the 2-cycle relations destroys the agreement.

**4.2′ D_4 ω_1 and sl_5 ω_2** (`21_dual.py --nogen --rec`, logs `21_logs/dual_D4_w1.log`, `dual_A4_w2.log`) **[computed]**. Same
construction on the 124 resp. 143 types (948 resp. 1126 arrows, all `B_1(T,T')` of dimension ≤ 1; 7526 resp. 9196 length-2
paths; 3565 resp. 4364 quadratic relations). The Koszul spaces ending at the cover are computed recursively (a vector of
`K_he` is stored in coordinates over `V ⊗ (basis of K_{h−1}e)`, and only the condition on the first two letters is imposed —
equivalent to the intersection formula, checked to give the same result on sl_4 ω_2; the full path expansion is exponential
and was abandoned after it reached 9 GB). **`dim e_TK_he_cover` = the multiplicity of `P_T` in degree `h` of the minimal
resolution, for all types and all `h`, in both cases.** Negative control (2-cycle relations dropped): disagreement in both.
Not checked here: that `eAe` is generated in degree 1 in degree 2 (switched off for memory; checked for sl_4 ω_2).
*Observation:* the term counts by `h` are palindromic in all cases (sl_4 ω_2 `1,6,10,24,18,24,10,6,1`; table of §2.2; ω_1:
`Σ_b t^{z(b)}[|b|]_{t²}` is palindromic of degree `2n`).

*Consequence* **[computed + Lemma 4.4]** *(replaced after R21b; the earlier version paraphrased BGS 1996 from memory and added
an unchecked hypothesis, degree-1 generation)*: the minimal resolution of the cup is linear (§2.2), hence by Lemma 4.4(b) — which
needs neither generation in degree 1 nor quadraticity — it **is** the Koszul complex `B ⊗_{B_0} K_• e_cover`, with the Koszul
differential (`k ↦ Σ a ⊗ (a^*⌟k)`, one arrow at a time). (The general statement "diagonal Ext = quadratic dual" is
Mazorchuk–Ovsienko–Stroppel 2009, Prop. 17; BGS Thm. 2.10.1 is for Koszul rings only.) The Koszul complex was not built and
tested for exactness independently; it is exact because it is isomorphic to the minimal model of the brane, and the brane is a
resolution of `L` (front 20 §5: the D_4 ω_1 and sl_5 ω_2 branes are exact in positive degrees with `H_0 = L`, at parameters 1).

*The whole block* (`21_block.py`, all 180 states of the block decomposed) **[computed]**: 288 summands, **34 types — exactly
the 34 types of the cup's minimal resolution**. So `e = 1` up to Morita equivalence, `B` above is the full basic algebra of the
block, and every indecomposable projective of the block occurs in the cup's resolution (for ω_1 too: every orientation
`b ≠ 0` has `|b| ≥ 1` ones, so `Ext^*(L, L_b) ≠ 0`).

**4.3 Is the basis indexed by the cube vertices?** **No [computed].** For ω_1 it is (vertices ↔ `(b, j)`), but for sl_4 ω_2 the
minimal resolution has 100 indecomposable summands while the brane has 96 vertices, and the correspondence is not a
bijection: the 8 adjacent-twin vertices contribute nothing, the 28 vertices of Serre type contribute 2 summands each minus
the 16 that cancel, the other 60 vertices one each (`60 + 56 − 16 = 100`). A basis of `e_T B^! e_cover` is indexed by
"vertices of the cubes after splitting the Serre-type vertices and deleting the adjacent-twin ones", which is not a closed
form. What *is* uniform is the shape of the multiplicities: `t^{z_T}·P_T(t²)` with `P_T` the Poincaré polynomial of
`Gr(2,4)` (the cover), `ℙ¹×ℙ²`, `ℙ¹×ℙ¹`, `ℙ²`, `ℙ¹` or a point (observation; for ω_1 `t^{z(b)}[ℙ^{|b|−1}]`, proved). `z_T` is **not**
the distance from `T` to the cover in the arrow quiver (checked: false for some types).

**4.4 Lemma 4.4 (= R21 Lemma R1) [proved; added after R21, proof checked].** Let `B = ⊕_{m≥0} B_m` be locally finite over a
field `κ`, `B_0 = ∏_T κe_T`, `L = L_c` the simple at `c`, `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`,
`K_h = ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}` (`K_0 = B_0`, `K_1 = V`).
(a) In the minimal graded projective resolution `P_• → L`, `P_h` is generated in internal degrees `≥ h`, and its generators of
degree exactly `h` at `T` number `dim e_T K_h e_c`.
(b) If `P_•` is linear, then `P_• ≅ B ⊗_{B_0} K_• e_c` with the Koszul differential `d(b ⊗ k) = Σ_a b a ⊗ (a^∨ ⌟ k)`.

*Proof.* (a) For a minimal resolution `P_h ⊗_B B_0 ≅ Tor_h^B(B_0, L)`, computed by the normalised bar complex
`B_+^{⊗h} ⊗_{B_0} L` (tensor products over `B_0`). As `B_+` lives in degrees `≥ 1` and `L` in degree 0, the bar term of homological
degree `h` lives in degrees `≥ h`, with degree-`h` part `V^{⊗h} e_c`, and the term of degree `h+1` has nothing in degree `h`. The
bar differential multiplies adjacent factors and lets the last factor act on `L`, which it does by 0. So `Tor_h(B_0, L)_h` is the
set of `x ∈ V^{⊗h}e_c` all of whose adjacent products vanish, i.e. `K_h e_c`, and `Tor_h(B_0,L)_m = 0` for `m < h`.
(b) Let `E_h` be the degree-`h` generators, `P_h = B ⊗ E_h`. Then `d(E_h) ⊂ (P_{h−1})_h = V ⊗ E_{h−1}`. For `h ≥ 1`, `d` is injective on
`E_h`: a cycle of internal degree `h` in homological degree `h ≥ 1` is a boundary from `(P_{h+1})_h = 0`. Iterating,
`E_h ↪ V^{⊗h} e_c`; `d² = 0` says that the image of `E_h` in `V ⊗ V ⊗ E_{h−2}` maps to 0 in `B_2 ⊗ E_{h−2}`, i.e. its first two letters lie
in `R`, and by induction `E_h ⊂ K_h e_c`. By (a) this is an equality, and the differential on generators is "peel off the first
letter", the Koszul differential. ∎

Neither part needs `B` generated in degree 1 or quadratic. (a) is Mazorchuk–Ovsienko–Stroppel 2009, Prop. 17, in Tor form
(referee's citation). *Consequences:* (i) the comparisons of §§4.2, 4.2′ ("Koszul spaces = multiplicities") are equivalent to the
linearity computed in §2.2 — they test the code, not the mathematics; (ii) wherever the minimal resolution of the cup is linear
and positivity holds — ω_1 (proved, Prop. 2.2; all `n`, so Prop. 2.3(1), (2′) hold for every `n`) and sl_4 ω_2, D_4 ω_1, D_4 ω_3,
sl_5 ω_2 (computed; exact over ℚ by R21) *[after R21c: and the D_5 ω_1, sl_6 ω_2 cups (§12, computed; given that the brane
resolves `L`)]* — **the cup's minimal resolution is the Koszul complex `B ⊗ K_• e_cover` with the Koszul
differential**; (iii) not shown: Koszulity of `B` (other simples) beyond `sl_{n+1}` ω_1 (where it holds by BLPW 2012 Lemma 8.25,
over any field of characteristic 0 with non-zero parameters; not for `D_n` ω_1),
quadraticity of `B`, generation in degree 1 beyond degree 2 (R21: `B_2` is generated by arrows in all four cases).

## 5. Task D — literature

Read for this front (text extracted from the arXiv PDFs or HTML; quotations paraphrased or short):

* **[literature, verified]** B. Webster, *On generalized category O for a quiver variety*, Math. Ann. 368 (2017) 483–536,
  arXiv:1409.4461 (v3). Thm. 4.6 (citing his *Weighted KLR algebras*): the reduced weighted KLR algebra is an Ext algebra
  `Ext^*(L, L)` of a semisimple complex on the representation stack (geometric realisation; this is what makes the
  basic algebra non-negatively graded with semisimple degree 0). Cor. 4.7 / Cor. 5.4: `D O_g ≃ T^λ-dg-mod` (the
  **cyclotomic** tensor product algebra) and `D pO_g ≃ T̃^λ-dg-mod` (the **non-cyclotomic** one). Thm. 2.19: under a geometric
  hypothesis (✠) *[Revised after R21: not (‡); Cor. 4.7 needs (†)]*, `D^b(O_g) → D O_g` is a quasi-equivalence iff `O_g` is Koszul, and likewise for `pO_g`. Cor. 2.20 / **Thm. 5.5:
  if all weights of λ are minuscule, `T^λ` is Koszul** (isolated fixed points). Theorem B of the introduction: the same, "a new
  proof … that categorifications of minuscule tensor products in types D and E are Koszul". *No statement about Koszulity of
  `T̃^λ` / `pO_g`* — only the criterion of Thm. 2.19.
* **[literature, verified]** B. Webster, *Tensor product algebras in type A are Koszul*, arXiv:1209.2777 (v1, 2012): Koszulity of
  `T^λ` for `sl_n` and fundamental weights via a graded Morita equivalence with blocks of category O; v2 (2016) withdrawn as
  superseded by arXiv:1409.4461.
* **[literature, verified]** T. Braden, A. Licata, N. Proudfoot, B. Webster, *Gale duality and Koszul duality*, Adv. Math. 225
  (2010), arXiv:0806.3256. Def. 3.1: `A(V)` = path algebra of the quiver on the feasible sign vectors `F`, tensor `Sym V*`,
  modulo A1 (`e_α = 0` for `α ∈ F ∖ P`, `P` = feasible and bounded), A2 (squares commute), A3 (`p(α,β,α) = t_i e_α`). Thm. 5.24:
  for a polarized arrangement `A(V)` and `B(V)` are Koszul and Koszul dual. Their proof goes through **linear cube-shaped
  resolutions of the standard modules** (`Π = ⊕_{S ⊆ a} P_{α_S}`), then a standard-Koszul criterion — the exact analogue of
  "stable envelopes resolve standard objects, the I-brane is glued from them". **Comparison with §2.1:** the ω_1 basic
  algebra `B` of Prop. 2.1 is literally `P(Q_F) ⊗ Sym V*/(A2, A3)` for the arrangement of `n+1` generic affine hyperplanes in
  `κ^n` (`t_x = Q_x`), *without* A1, i.e. with every feasible chamber kept — infinite-dimensional, so Thm. 5.24 does not apply
  as stated (it needs a generic polarization). That `B` is Koszul is consistent with Prop. 2.3(3), not proved here.
  *[Revised after R21: the obstruction is A1, not the polarization; and BLPW, *Hypertoric category O*, Adv. Math. 231 (2012),
  arXiv:1010.2001, proof of Thm. 8.24 / **Lemma 8.25** (read by the referee), proves that the A1-deleted algebra is **Koszul** (Koszul
  dual the finite-dimensional extended algebra), with `e_αAe_β` free of rank one over the centre. So the ω_1 basic algebra `B` is
  Koszul by the literature, and Prop. 2.3(3) is superseded.]* *[Precision after R21b §E. (1) This is the **`sl_{n+1}` ω_1**
  block of §2.1 (through the identification Prop. 2.1(3), checked by R21); the `D_n` ω_1 branes of §2.2, §7.2 are **not**
  covered. (2) Hypotheses: BLPW need a real (rational) arrangement — take parameters 1; transport to other non-zero
  parameters by 20 Lemma 1.1(a), which needs (H1); Koszulity is invariant under field extension. So the statement is: the
  `sl_{n+1}` ω_1 block is Koszul **over any field of characteristic 0 with non-zero parameters**. It gives nothing over
  `ℚ[r,t,u]`, and over the Laurent ring "Koszul" has no meaning (`B_0` is not semisimple). (3) Cite arXiv:1010.2001v5, which
  corrects the proof of Lemma 8.25 (R21 §A).]*
* **[literature, read through a tool summary of the ar5iv HTML; statements not checked line by line]** M. Aganagic, *Knot
  categorification from mirror symmetry, Part II: Lagrangians*, arXiv:2105.06039. §1.2.4, §5.4: the algebra `A` of the left
  thimbles and the algebra `A^∨` of the right thimbles (vanishing cycles) are "related by Koszul duality", `A^∨ = A^!`, via the
  exchange of projectives and simples (citing Beilinson–Ginzburg–Soergel and Keller); the consequences are presented as
  expected, not proved; the cap brane is a right thimble, i.e. a simple `A`-module; the cup brane is a complex of thimbles
  (left thimbles = projectives). ~~The equivariant parameters are not discussed in connection with the duality.~~ *[Revised after R21: §5.4 defines the thimble bases in a fixed chamber of the equivariant parameters and exchanges them by moving to the opposite chamber — a chamber choice, not a deformation.]* So the
  Koszul route is the physics expectation: *the terms of the cup's resolution are `A^! e_cup`*.
* **[project file, read]** `experiments/2024-02-07-knot_homology_computations.pdf` (draft note): constructs the cup as an
  iterated cone of stable envelopes, conjectures uniqueness of each gluing map, says that for `ω_1` the maps are forced by
  exactness and "the cup is a projective resolution of a simple module", and describes the order-by-order `ħ` ansatz. It
  contains no statement about Koszul duality.
* **[literature, from memory, unverified]** S. Kato, *PBW bases and KLR algebras*, Duke Math. J. 163 (2014), arXiv:1203.5254
  (finite global dimension of finite-type ADE KLR algebras; the search summary confirms Thm. A is this statement, nothing about
  Koszulity); Brundan–Kleshchev–McNamara, arXiv:1210.6900 (affine quasi-hereditary structure; Koszul-type resolutions of some
  standard modules); Brundan–Losev–Webster (uniqueness of tensor product categorifications, Koszulity of category O for
  `gl_{m|n}`); BGS 1996 and Mazorchuk–Ovsienko–Stroppel 2009 for the general theory used in §1 (diagonal part of Ext = quadratic
  dual; a module with a linear minimal resolution is resolved by its Koszul complex). Webster, *Koszul duality between Higgs
  and Coulomb categories O*, arXiv:1611.06541: abstract read only (a Koszul duality functor, an equivalence for Nakajima quiver
  varieties and smooth hypertoric varieties).

*What applies with the parameters switched on.* Over generic `κ` the deformed algebra is the standard one (Remark
1.2), so every statement above applies verbatim in the `q`-grading, with parameters reinserted by degree. *[After R21b: over a
field; over the Laurent ring `R` only gradewise dimension statements transfer (20 Lemma 1.1(b)), and Koszulity is not defined
there.]* None of the papers
read treats the polynomial deformation (parameters allowed to vanish). **The gap for this project:** the Koszulity theorem
in the literature is for the cyclotomic `T^λ` *(and, for `sl_{n+1}` ω_1 only, BLPW 2012 Lemma 8.25 above, over a field;
annotation added after R21b)*; the cup brane lives over the non-cyclotomic `T̃^λ` (black strands left of
`W_L` occur, e.g. `2 3 1 2 W2 W2` in the sl_4 ω_2 brane), for which only Webster's criterion (Thm. 2.19) is available. The
computations of §2.2 test the non-cyclotomic statement for the cup directly.

## 6. Task E — verdict and plan

**(i) Generic (equivalently: invertible) parameters, `q`-grading: the direct route is viable.**
* ω_1: the I-brane *is* the Koszul complex of the cup over the hypertoric-type algebra `B` of Prop. 2.1 (proved: minimal,
  linear, resolution; computed: terms = quadratic dual for `n ≤ 4`, differential = Koszul shape for `n ≤ 7`).
* sl_4 ω_2 (and the further cases of §2.2): the iterated cone is **not** minimal, but its minimal model is **linear**; for sl_4 ω_2
  it coincides, term by term, with the Koszul complex of the quadratic dual of the basic algebra on the types that occur.
  The non-minimal part is explicit and local: the vertices with adjacent twins, each `P'⟨h+1⟩ ⊕ P'⟨h−1⟩`, cancel against
  Serre-split summands of their neighbours.
* So the closed form to aim for is
  
      cup  =  B ⊗_{B_0} (B^!)^*·e_cover,   d(b ⊗ k) = Σ_{arrows a} b·a ⊗ (a^* ⌟ k),
  
  with `B` the basic algebra of the block (indecomposable projectives = types, arrows = `B_1`, quadratic relations) and
  `(B^!)^* e_cover = ⊕_T Ext^*(L, L_T)^*`. The differential is linear in generators ("one arrow at a time", `dim B_1(T,T') ≤ 1`
  where computed with normalised degrees); there are **no higher-order corrections** in this presentation. *[Revised after R21: automatic for any linear complex over a non-negatively graded algebra (degree-1 components lie in `B_1`), so this adds nothing to linearity; the complexity sits in the passage from the basic presentation back to the cube presentation, for which nothing closed is offered (but see §7.3).]*

**(ii) With the parameters as polynomial variables (`R_pol`).** Not in the classical sense. Over `R` the deformation is
trivial (Remark 1.2), so the Koszul complex over `R` is the base change of (i) with coefficients forced by the multidegree.
Over `R_pol`: the algebra is not generated in degree 1, the brane is not a resolution (front 20), and in gradings with
parameters of positive degree the polynomial brane is not linear (§3.1). A "Koszul over `ℤ[r,t,u]`" theory would resolve the
module of the degenerate algebra, not the cup. The polynomial model has to be obtained from the Laurent complex by a
rescaling (as `02` Cor. 6.5 does for ω_1) — a separate, combinatorial question.

**How this compares with the tree formula and the gluing maps.** The two presentations differ by (a) a change of
idempotents — cube vertices `e_I` are decomposable (Serre-type twins give two summands, adjacent twins two shifted ones),
and (b) the contractible pieces at the adjacent-twin vertices. Under (a), the exchange terms `r_c t_{cc'}` of the tree formula
are just arrows between Serre summands, written in the non-basic presentation (§3.2: all 8 exchange components of sl_4 ω_2
restrict to arrows and nothing else). *[Revised after R21: false as a general statement (R4); true only that in sl_4 ω_2 each
exchange component is one arrow between indecomposable vertex projectives. The homotopy-freedom remark is provable: in a linear
minimal model with positivity, degree-0 homotopies sit in normalised degree −1 and vanish, so every homotopy of the brane involves
the contractible part (R21 §C).]* Under (b), Gaussian elimination of the 16 cancelling pairs adds zig-zag terms
`−d_{•X}(d_{YX})^{−1}d_{Y•}`; ~~this is where `r^{±1}`, dots and the large spaces of null-homotopic gluing maps come from~~
*[revised after R21b: computed for sl_4 ω_2 (§7.3), the minimal complex has **no dots**, and its negative Laurent exponents come
mostly from the Serre idempotents, not from the zig-zag terms; the explicit minimal complex is not unique either (four
eliminations, §7.3)]* — the
minimal model is unique up to isomorphism, the iterated cone is not. The "cyclic corrections" of the tree formula (words
where it fails, `03`, `08`) have no counterpart in the Koszul presentation, which is defined uniformly; but no cyclic case
was computed here (no stored brane), so whether the cup is Koszul there is untested.

**What would have to be proved.**
1. *Koszulity of the cup* (linear minimal resolution) over the non-cyclotomic algebra with minuscule red strands. Routes:
   (a) Webster's criterion (arXiv:1409.4461 Thm. 2.19) for `pO_g`, i.e. `D^b(pO_g) → D pO_g` an equivalence for the relevant
   quiver variety; (b) from the brane: it is a resolution (gluing theorems of fronts 14–19 + exactness, front 20), its vertex
   projectives decompose with summands only at positions `h, h ± 1` *(and `h ± 2` in D_4 ω_1 and sl_5 ω_2, §7.4; correction
   after R21b)*, the basic algebra is positively graded with semisimple
   degree 0 (geometric: Webster's Thm. 4.6 + purity), and the off-diagonal summands (`h ± 1`, `h ± 2`, divided powers) cancel; the
   computations here say that this is exactly what happens; (c) directly: write down `B` and `B^!` and prove exactness of the
   Koszul complex (as BLPW do for hypertoric algebras through standard modules and cube resolutions — the analogue of the
   stable envelopes; the BLPW route "standard objects have linear cube resolutions ⇒ Koszul" is the most promising, since
   the stable envelopes *are* such resolutions once their adjacent-twin vertices are cancelled).
2. *A combinatorial model of the types and of `e_TB^!e_cover`.* For ω_1 this is done (orientations `b`, basis `(b, j)`). For
   sl_4 ω_2 the multiplicities have the shape `t^{z_T}·(Poincaré polynomial of a product of Grassmannians)`; the cover gives
   `H^*(Gr(2,4))`. A natural guess is that the types are labelled by a canonical basis of the relevant weight space of `U^-`
   for the Crawley-Boevey quiver of the block, minus the elements forced to have `W_R` left of `W_L`: for ω_1 the quiver is the
   path `W_1–1–⋯–n–W_n` (type `A_{n+2}`) at its highest root, `dim U^-_θ = 2^{n+1}` and there are `2^{n+1} − 1` types (proved);
   for sl_4 ω_2 it is the affine `D̃_4` at `δ` (D_4 ω_1 and sl_5 ω_2: `D̃_5` at `δ`), where `dim U^-_δ = 45 + 4 = 49` (Kostant
   partitions; computed) against 34 types — so the excluded set would have 15 elements. **[conjectured; only these counts
   tested]**; and `Ext^*(L, L_T)` the cohomology of a fibre (the Ext polynomials of §2.2) — **[conjectured]** *[Revised after R21: the shape "products of flag varieties" is refuted (R3); 'cohomology of some fibre' remains only a vague expectation]*.
3. Without 2, the Koszul route gives an *algorithm* (compute types, arrows, relations, `B^!`), not a formula; its cost is the
   decomposition of the vertex projectives, which here was cheap (seconds to minutes) compared with the gluing solver.

## 7. Round 2 (appended 2026-11-29; earlier numbering unchanged)

### 7.1 Linearity where the tree formula does not hold (single envelopes)

*Method.* `21_env.py`: one stack, one red strand, the differential of `13_lib.Rec` (tree formula on cycle-free prefixes,
the recursion of `13` §6 on cyclic ones); `d² = 0` checked exactly on the whole cube; then the minimal-model analysis of
§2.2 (`21_top.run_core`).

**Results so far.** Neither (a) nor (b) was decided: the minimal model was not computed for any single envelope.
* **(b) Cyclic words** (the 8 length-7 classes of `13_data/list_regress_first.txt`). *[Revised after R21b: the two words
  tested are cyclic **and not minuscule**, so they test (c) (non-minuscule) as much as (b); neither Webster's theorem nor the
  cup setting suggests linearity for them.]*
  * `1221122` (A_2, red 2; log `21_logs/env_A2_r2_1221122.log`) and `2132213` (A_3, red 2; `env_A3_r2_2132213.log`). In both,
    the recursion runs through on the whole cube with no non-divisible component (128 vertices; 681 resp. 609 components,
    0 non-divisible components; "exact" here means exact arithmetic, not acyclicity), and `d² = 0` holds exactly.
  * At the vertex level neither envelope is linear: `Δ_q − h` takes the 12 values `−10 … 1` for `1221122`, and `{0, −2}` (64
    vertices each) for `2132213`.
  * Whether the *minimal model* is linear is **not decided**. The decomposition step failed in both cases:
    * `1221122` has states with four adjacent strands of one colour. Their degree-0 endomorphism algebras have dimension in the
      thousands, and the run was killed (maximum resident set 12 787 187 712 bytes ≈ 12.8 GB, `time` output in the log).
    * `2132213` (a colour three times) did not finish the splitting in 30 min CPU and was stopped.
    * The method splits `(e_sAe_s)_0` with dense structure constants. That is too slow beyond two twins per colour. What would
      make it feasible: split off the nil-Hecke divided-power idempotents of adjacent blocks first, or use R21's pairing-rank
      method for the multiplicities (no per-vertex decomposition). Not done.
  * The minimal cyclic minuscule stacks (sl_8 ω_4 at 15 slots, D_6 ω_6 at 13) have cubes of `2^{13}`–`2^{15}` vertices: not
    attempted.
* **(a) Cycle-free words with a colour three times.** The smallest cases are the whole sl_6 ω_3 word `321432543` and the
  D_5 ω_5 prefix `532143253` (9 slots each, 512 vertices). Not run, for the same reason (blocks `333` of three equal colours).
* So the round-2 question "do the cyclic corrections also disappear into the contractible part?" remains **open**.
  Linearity is known only for the five branes of §2.2 (at most two twins per colour) and for ω_1. D_5 ω_1 (§7.2) is linear at the
  vertex level only.

### 7.2 D_5 ω_1 and sl_6 ω_2 whole branes

* **D_5 ω_1** (`21_dual.py --nogen --rec`, log `21_logs/dual_D5_w1.log`) **[computed, partial]**:
  * 2560 vertices and 29 754 components. Every component lowers `h` by 1, the degrees are consistent, and **`Δ_q = h` holds at
    all 2560 vertices** (linear at the vertex level only: in every computed case about half of the summands of a
    vertex-linear brane sit off the diagonal before cancellation, R21b §D).
  * 1408 states, 1172 of them with non-trivial `End_{≤0}`. *[Revised after R21b]* Orthogonal idempotents **found** per state
    (number of idempotents: number of states): `{1: 240, 2: 384, 3: 258, 4: 330, 5: 32, 6: 138, 8: 26}` — **incomplete at 4
    states**: the log has 4 warnings "corner of dim 253 … not split and not visibly local" (states `1 3 3 1 W1 2 4 5 2 W1`,
    `2 5 4 2 W1 1 3 3 1 W1`, `W1 1 3 3 1 W1 2 5 4 2`, `W1 2 4 5 2 W1 1 3 3 1`; the minimal polynomials of the test elements have
    4–8 distinct factors, so these corners are not local and the idempotents returned there are not primitive). At these 4
    states the counts are lower bounds for the number of summands. Cause: `21_top.primitive_idempotents` splits with a random
    element only if *all* factors of its minimal polynomial are linear; a CRT splitting along any coprime factorisation would
    work (not done). The same warnings occur in the sl_6 ω_3 run of §8.1 (7 of them in `env_A5_r3_321432543.log`).
  * The run was **killed** during the identification of types (maximum resident set 13 025 067 008 bytes ≈ 13.0 GB, 2614 s;
    `time` output in the log), so the minimal model is **not computed**. The cause is the dense, unbounded cache of
    basis-product structure constants in `21_top.Lin`.
* **sl_6 ω_2:** not attempted (larger than D_5 ω_1).
* To finish both, the type search must use R21's pairing-rank method with bounded caches.

### 7.3 An explicit minimal resolution for sl_4 ω_2

`21_minres.py` (log `21_logs/minres_A3_w2.log`, data `21_data/minres_A3_w2.json`) **[computed, exact; checked independently
by R21b and F21b — the ring is stated for each claim]**. *[Revised after R21b.]*
*Setting:* the construction runs in exact arithmetic over ℚ at parameters 1. Every saved term carries the Laurent monomial
forced by its multidegree (field `laurent`; the solve is asserted integral). (A direct Laurent computation was attempted:
klrw's invertible-parameter algebra fails to construct, `AttributeError … '_R'`, over ℚ and over ℤ. `21_exact.py`, whose
docstring says "over the Laurent ring", in fact runs at parameters 1 and stops in its own exact solve, `ValueError: matrix
equation has no solutions`, `21_logs/exact_A3_w2.log`; it is a failed attempt and produced nothing that is used here.)
What is established, ring by ring:
* **Over the Laurent ring `ℚ[params^{±1}]`** (checked directly by the referee: `checks/R21b_minres.py`, log
  `R21b_logs/minres.log`, negative control `minres_neg.log`): every `g_a` is an idempotent on one state; every component lies
  in `g_aAg_b` and lowers `h` by 1; **`d² = 0`** (0 of 1899 paths of length 2 non-zero); every component is homogeneous for the
  full multigrading, the degrees come from a consistent potential with `Δ_q = h`, idempotents have degree 0, and the 10
  parameter degrees are independent (so (H2) of 20 Lemma 1.1 holds for this complex).
* **Not over `ℚ[r,t,u]`.** The idempotents are 60 × `e_s`, 20 × `(r_2x)^{−1}ψψψ` and 20 × `e_s − (r_2x)^{−1}ψψψ` with
  `x ∈ {u_2, t_21, t_23}`, so they need `(r_2u_2)^{−1}`, `(r_2t_21)^{−1}`, `(r_2t_23)^{−1}`. The components have exponents
  `r_2^{−3…2}`, `t_21^{±1}`, `t_23^{±1}`, `u_2^{−1…2}` (187 component terms and 40 idempotent terms with a negative exponent). A
  diagonal rescaling of the summands by Laurent monomials can make all components polynomial, but not the idempotents (they
  are invariant under it). So the complex is defined over any ring in which `r_2, u_2, t_21, t_23` are invertible, and not over
  `ℚ[r,t,u]`.
* **Exactness and `H_0 = L`, over ℚ at parameters 1** (`checks/R21b_exact.py`, Singular, all 180 states of the block, all
  degrees; log `R21b_logs/exact.log`; negative controls: one component doubled breaks `d² = 0` at 180/180 states,
  `exact_neg.log`; `Φ_8` dropped gives `H_7 ≠ 0` at 180/180): `H_h = 0` for `h = 1…8`, and `H_0` is one-dimensional at
  `W2 2 1 3 2 W2` and `W2 2 3 1 2 W2` and zero at every other state. `H_0` is a quotient of `P_0 = Ae_{W2 2 3 1 2 W2}`, whose
  `End_0` is one-dimensional, so it has a simple top; and `H_0` is simple, because the crossing `1 ↔ 3` between the two states
  is invertible (`ψ² = 1`). So `H_0 = top(P_0) = L`, the module of 20 §5. Consequences:
  * over every field `κ ⊇ ℚ` with non-zero parameters `c` the same dimensions hold (over `κ̄` the specialised complex is
    isomorphic to the one at parameters 1 by 20 Lemma 1.1(a), and ranks are invariant under field extension); an isomorphism
    of complexes `C_c ≅ C_1` over `κ` itself needs (H1), e.g. `κ` algebraically closed; over ℚ with arbitrary non-zero values
    only the numerical statements transfer;
  * over the Laurent ring, gradewise (20 Lemma 1.1(b), with (H2) verified above): exact in degrees `h ≥ 1`, with `H_0 = L_R`
    free of rank one over `R` at the two states — a resolution of `L_R`, which is not a simple module.

  The same acyclicity also follows from 20 §5 (the brane is exact with `H_0 = L`, at parameters 1, reproduced by R20) through
  the homotopy equivalence below.
* **Minimality** (R21b_minres F, parameters 1): `dim (g_aAg_a)_0 = 1` for all 100 summands, and for every component `a → b`
  every braid `s_b → s_a` has `q`-degree `≥ 1`, so `(e_{s_b}Ae_{s_a})_{−1} = 0` and no component is invertible. Together with
  exactness: the stored complex **is** the minimal projective resolution of `L` (over ℚ at parameters 1; over any field ⊇ ℚ with
  non-zero parameters by the first consequence above).
* **Summands.** Each summand is `A·g` for an explicit primitive idempotent `g` of `(e_sAe_s)_0`, where `s` is a state of the brane
  (`alg.py`'s two-red-strand algebra):
  * `g = e_s` at the 60 indecomposable vertices;
  * the two Serre idempotents at the 28 Serre-type vertices;
  * for adjacent twins the divided-power idempotents. These do not survive.
* **Arrows.** Each arrow is an explicit element `g_a·x·g_b`, given as basis terms (braid word with dots at the source) with
  rational coefficients.
* **Construction.** The brane in summand form has 132 summands and 658 components. Gaussian elimination cancels the 16 pivots
  (each a component that is an isomorphism `c'_Y λ c_X`, with inverse `λ^{−1}c'_Xc_Y`). The comparison maps
  `G : min → brane` and `F : brane → min` are tracked throughout.
* **Checks (all exact, parameters 1; author's run).**
  * `d_min² = 0`;
  * `d_brane² = 0` in summand form;
  * `G` and `F` are chain maps, and `F∘G = id_min`;
  * negative control: one component doubled breaks both `d² = 0` and the chain-map property.
* **Homotopy equivalence with the brane** *[revised after R21b: `F∘G = id_min` alone only says that the minimal complex is a
  retract]*. Two arguments:
  * *Elimination lemma.* Gaussian elimination of a component that is an isomorphism replaces a complex by a homotopy
    equivalent one, with an explicit homotopy `G∘F ≃ id_brane` (not computed here). Its hypotheses hold: `d²_brane = 0` in
    summand form (checked), and every pivot is invertible — the run checks `d·u = g_Y`; since `(g_XAg_X)_0 = κg_X`, `u·d` is an
    idempotent of `κg_X`, non-zero because `d = d(u·d)`, hence `u·d = g_X` (F21b, with its own idempotents at the twin
    vertices, checks both identities for its pivots over the Laurent ring).
  * *Comparison theorem.* Both complexes are bounded complexes of projectives resolving `L` (the minimal one by R21b_exact
    above, the brane by 20 §5 and R20, with the same `H_0`), so they are homotopy equivalent.

  Both arguments work at parameters 1 over ℚ (and over any field with non-zero parameters); since all data are homogeneous
  ((H2)), the statement transfers gradewise to the Laurent ring.
* **Size.**

  | | summands | components | basis terms |
  |---|---|---|---|
  | minimal resolution | **100** (by `h`: 1, 6, 10, 24, 18, 24, 10, 6, 1) | **440** | 524 |
  | iterated cone | 96 vertex projectives = 132 summands | 452 (658 between summands) | — |

* **Formula or elimination?** **By formula** in this case:
  * all 16 pivots are components of the brane itself: 12 envelope-internal δ₀ moves and 4 order-1 gluing components
    (confirmed by F21b, which classifies the pivots by origin: 12 tree-formula terms without pairs, 4 gluing components with
    `|J_k| − |J_m| = 1`);
  * no component goes from one pivot's source to another pivot's target. So the pivot matrix is block-diagonal, and the
    reduction is the one-step formula `d_min = d_SS − d_{S,X}·U·d_{Y,S}`, `U = diag(λ_i^{−1}c'_{X_i}c_{Y_i})`, with no iterated zig-zags;
  * ~~82 correction products are non-zero. These are where dots and `r^{±1}`-type coefficients enter the minimal complex.~~
    *[Revised after R21b and F21b]* The net effect on the surviving summands: **65 pairs `(a, b)` get a non-zero correction**
    (2 components changed, 48 created, 15 removed; one non-zero correction product each); the other 390 stored components are
    the brane's components restricted to the summands, Laurent monomials included (R21b_onestep). The author's "82" counts the
    non-zero products of the sequential run, including updates of components to or from summands eliminated later; it
    depends on the decomposition (72 with the idempotents of F21b) and is not an invariant. The stored complex has **no dots**
    (0 of 524 basis terms), and the negative Laurent exponents do not come from the corrections: 143 of the 390 uncorrected
    components carry them already (through the Serre idempotents), as do 42 of the 50 corrected ones.
  * **The values, recomputed** (`checks/F21b_onestep.py`, logs `F21b_logs/onestep_main.log`, `onestep_twinpsix.log`, negative
    control `onestep_neg.log`; nothing of 21_top / 21_minres used, products over the Laurent ring). Cancelled summands: the
    complements `e_v − g_a` at the 16 Serre vertices that keep one summand, and the nil-Hecke idempotents
    `r_2^{−1}x_iψ_i`, `e − r_2^{−1}x_iψ_i` (or `r_2^{−1}ψ_ix_i`, `e − r_2^{−1}ψ_ix_i`: same results) at the 8 adjacent-twin vertices.
    With the pivots found there and inverses `u_i` solved exactly (`p_iu_i = g_Y`, `u_ip_i = g_X` over the Laurent ring), there
    are 0 cross components, and **the one-step formula reproduces all 440 stored components and the 15 removed ones exactly
    over the Laurent ring** (455 of 455 pairs; with one `u_i` doubled, 1 pair disagrees).
  * **The elimination is not unique, even with the survivors fixed** (F21b). Four of the cancelled Serre summands (two in
    `h = 3`, two in `h = 5`) have isomorphism components both to a cancelled twin summand below and from one above, so each can
    serve as pivot source or target. Of the role assignments with as many sources as targets, four eliminate all 32 cancelled
    summands; all four give complexes with `d² = 0`, and they differ from the stored one in 0, 14, 22 and 36 components. The
    stored complex is the one of these four that the author's greedy order picked. (Isomorphic, by uniqueness of minimal
    resolutions; the explicit components depend on the choice.)

  Whether the pivots stay independent in larger cases is untested.

### 7.4 Combinatorics of the types

`21_types.py` (pure Python on the stored data; log `21_logs/types.log`, table `21_data/types.json`) **[computed]**.
* **The alternating formula — a consequence of linearity, not a closed form** *[revised after R21b]*. For every type `T` and
  degree `h`,
  `mult_min(T, h) = Σ_{h'} (−1)^{h−h'} #{summands of P_{v} of type T at position h + s_T, h(v) = h'}`.
  * *What it is.* Fix a block `(T, a)` and put `h = a − s_T`; let `N(h')` be the number of brane summands of the block in
    degree `h'` and `M(h')` the minimal multiplicities. The Euler characteristic of a block is invariant under homotopy
    equivalence, `Σ_{h'} (−1)^{h'} N(h') = Σ_{h'} (−1)^{h'} M(h')`, so the formula `M(h) = Σ_{h'} (−1)^{h−h'} N(h')` holds iff
    `Σ_{h'≠h} (−1)^{h'} M(h') = 0`. Linearity (`M` concentrated at `h' = h`) implies this; the converse fails (e.g.
    `M(h+1) = M(h+2) = 1`). So the formula is **implied by** linearity (with Euler-characteristic invariance), **not equivalent**
    to it, and it is not a test of linearity.
  * *What was checked.* `21_types.py` compares it only on rows with non-zero minimal multiplicity, so it does not test the
    off-diagonal blocks. R21b (`checks/R21b_types.py`, log `R21b_logs/types.log`) checked all 88 / 459 / 512 blocks of sl_4 ω_2,
    D_4 ω_1, sl_5 ω_2: the minimal multiplicity is concentrated on the diagonal and equals the alternating sum — which is the
    linearity of §2.2 again.
  * *Status.* A computed consistency check that follows from linearity; not a theorem with independent content, and **not a
    closed form**: it needs the graded decomposition numbers `[P_v : P_T⟨a⟩]` of the cube vertices and the offsets `s_T`, which
    come from the minimal model itself or from the positivity normalisation. (§8.2 item 2 uses it; that use is legitimate only
    after the off-diagonal blocks have been shown to cancel and `s_T` has been fixed independently.)
* **Which vertices survive.** By the offsets of their summands, the vertices are:

  | | only diagonal summands | with off-diagonal summands |
  |---|---|---|
  | sl_4 ω_2 | 60 with `(0)`, 28 with `(0,0)` | 8 with `(−1,1)` |
  | D_4 ω_1 | 182 `(0)`, 140 `(0,0)`, 72 `(0,0,0)`, 16 `(0,0,0,0)` | 56 `(−1,1)`, 20 `(−1,0,1)`, 20 `(−1,−1,1,1)`, 6 `(−2,0,0,2)` |
  | sl_5 ω_2 | 228, 172, 88, 24 (same shapes) | 68 `(−1,1)`, 24 `(−1,0,1)`, 28 `(−1,−1,1,1)`, 8 `(−2,0,0,2)` |

  The off-diagonal summands come in `±` pairs at each vertex, and all of them cancel (that is linearity). *[Revised after R21b:
  the rule stated here before — "every off-diagonal summand cancels, against a diagonal summand of the same type and position
  one degree away", called the complete description in all three cases — is **false for D_4 ω_1 and sl_5 ω_2**.]* What holds
  (R21b_types):
  * Normalised offsets of all summands: sl_4 ω_2 `{0: 116, ±1: 8}`; D_4 ω_1 `{0: 774, ±1: 116, ±2: 6}`; sl_5 ω_2
    `{0: 972, ±1: 148, ±2: 8}`.
  * Cancelling partners lie in one block, one homological degree apart, so their offsets differ by 1. The summands at offset
    ±2 (**12** in D_4 ω_1, **16** in sl_5 ω_2) can therefore cancel only against summands at ±1 (there is no offset ±3), and only
    the remaining ±1 summands (220 resp. 280) cancel against diagonal ones: every cancelling pair has offsets `{±2, ±1}` or
    `{±1, 0}`. This is the wording of §2.2 ("against a summand one degree away whose offset is one closer to 0"), read as a
    statement about the pairs; in each block the ranks of the top complex are forced by the counts once linearity holds.
  * Totals: `2(12 + 220) = 464` and `2(16 + 280) = 592` cancelled summands — not the `2·244 = 488` and `2·312 = 624` that
    "against a diagonal summand" would give.
  * D_4 ω_1 has two blocks `(T, a)` **without any diagonal summand**, of shapes `{+1: 1, +2: 1}` and `{−2: 1, −1: 1}`; there
    the two off-diagonal summands cancel against each other.
  * For sl_4 ω_2, where all offsets are 0 or ±1, every off-diagonal summand does cancel against a diagonal one.

  Which summands are cancelled is a choice. In sl_4 ω_2 the choice of §7.3 cancels exactly one Serre summand at each of 16
  Serre vertices and both summands at each of the 8 twin vertices, and nothing else; the cancelled Serre summands sit at
  vertices adjacent to twin vertices. ~~In sl_4 ω_2 it is forced (the 16 pivots of §7.3 are independent)~~ *[revised after R21b:
  **found, not forced**]*: independence of the pivots (no cross components) is not uniqueness of the choice. In 12 of the 14
  cancelling blocks there are 2–4 diagonal Serre summands for 1–2 twin summands, so the counts do not force which Serre summand
  cancels (R21b_types); nor do the components: with the stored survivors, their complements and either nil-Hecke splitting
  at the twin vertices (the decomposition of F21b), 14 of the 16 twin summands have isomorphism
  components with 2–4 summands of the brane, 24 of these incidences being with summands that survive in the stored complex, and
  only 2 twin summands have a unique partner (F21b_onestep). Even with the survivors fixed, four eliminations are possible
  (§7.3).
* **Types as words (sl_4 ω_2, the whole block = 34 types).**
  * 22 are whole vertex projectives (a state up to commutation).
  * 6 never occur as a whole vertex projective; they occur **both** as divided powers at the twin vertices (labelled by the
    adjacent-twin state with `2 2 → 2^{(2)}`, e.g. `2^{(2)} W2 1 3 W2`) **and** as Serre summands. Since every twin summand
    cancels, they survive in the minimal resolution only through their Serre realisations. *[Revised after R21b: "6 occur only as
    divided powers" was wrong.]*
  * 6 occur in the brane only as summands of Serre-type states (`2 1 2`, `2 W2 2`, …).
  * Realisations of the 34 types: `{whole: 22, Serre + twin: 6, Serre only: 6}` (R21b_types).
  * The full list with Ext polynomials is in the log.
* **Guess 1 (canonical-basis count), tested by counts only.**
  * ω_1: `2^{n+1} − 1` types against `dim U^-_θ(A_{n+2}) = 2^{n+1}`: a match after removing one element.
  * sl_4 ω_2: 34 types in the whole block against `dim U^-_δ(D̃_4) = 45 + 4 = 49`.
  * D_4 ω_1, sl_5 ω_2: 124 resp. 143 types in the cup's resolution against `dim U^-_δ(D̃_5) = 169 + 5 = 174` (the block totals
    were not computed).
  * The guess would need an excluded set of 15 (sl_4) with a rule ("forced `W_R` left of `W_L`"). It was not found, so this guess
    is **untested beyond the counts and not supported by them**.
* **Guess 2 (`t^z·H^*(products of flag varieties)`).** **Refuted** (R21 §B.4). D_4 ω_1 has 8 types with `t(1+s)(1+s²)²` (in the
  table: `8 × t^1·[1,1,2,2,1,1]`); sl_4 ω_2 and sl_5 ω_2 are consistent with it. Every Ext polynomial is palindromic in `s`.
  The shift `z_T` and the degree `deg_s` satisfy `z_T + 2 deg_s ≤ top` (observation).

## 8. Round 3: is the minimal model linear beyond multiplicity two? (appended)

*Engineering.* `21_top.Lin.mul` now computes products of basis elements lazily and caches them sparsely, with a bounded cache
(`KOSZUL21_MAXCACHE`). There are no dense structure constants any more. The sl_4 ω_2 numbers are unchanged (exact, parameters 1).
Two further steps were **not done**: R21's pairing-rank multiplicities, and splitting off the nil-Hecke divided-power idempotents
before the `E_0` splitting. `21_env.py` now runs exactly over ℚ at parameters 1.

### 8.1 (a) Triple-colour minuscule stacks

**sl_6 ω_3, `321432543`** (log `21_logs/env_A5_r3_321432543.log`) **[computed, partial]**:
* Colour multiplicities `{3: 3, 2: 2, 4: 2, 1: 1, 5: 1}`; the word is cycle-free.
* Tree formula: 512 vertices, 3232 components, `d² = 0` exactly.
* **Vertex-linear:** `Δ_q = h` at all 512 vertices. So every component has `q`-degree 1, as in the multiplicity-two cases.
* The minimal model was not obtained (see the update below).

*Update:* the run **timed out at 1 h** while splitting `E_0` (exact over ℚ), with peak memory only **1.66 GB**. The lazy caches fixed
the memory problem; the bottleneck is now time. Splitting states with a block `333` costs `O(d²)` klrw products for `dim E_0 = d`.
**Minimal model: undecided.** D_5 ω_5 `532143253`: not run (same structure, slower).

### 8.2 (b)–(d)

Not attempted in this round.

*What would decide them.*
1. Speed up the decomposition. Split off the nil-Hecke divided-power idempotent of every block of `k` adjacent equal colours
   first (`P(c^k) = [k]!·P(c^{(k)})`), and split only the remaining corner. Then take multiplicities by R21's pairing ranks
   instead of per-vertex splitting.
2. *Local test for (b)* (designed, not run). On a vertex-linear cube, linearity of the minimal model is equivalent to: for every
   type `T` and every internal degree `a ≠ h + s_T`, the rank of the top differential cancels all summands at `(T, a)`. That is
   one rank computation per block `(T, a)` with off-diagonal summands. The rest is given by the alternating formula of §7.4.
   This needs the types and isomorphisms only for the types that occur off the diagonal, and only on the vertices carrying them.
   It shows linearity of the minimal model of the piece computed. It says nothing about vertices outside the piece, and on a
   truncated cube the boundary degrees are not meaningful.
3. *(c)* needs the same speed-up. The non-minuscule envelopes are not vertex-linear (`Δ_q − h ∈ {0, −2}` for `2132213`), so the
   question is whether the summands' shifts compensate.
4. *(d)* `22_data/brane_D5_w1.json.gz`, `brane_A5_w2.json.gz` (loader `22_load.py`). The D_5 ω_1 type search ran out of memory
   before the lazy caches (§7.2). It should now fit in memory; time is untested.

## 9. Round 4: linearity beyond multiplicity two, by probes (appended)

### 9.1 The method: probes in the polynomial representation (no decomposition)

The bottleneck of rounds 2–3 was the splitting of `E_0(s) = (e_sAe_s)_0`. For the sl_6 ω_3 stack `321432543` these algebras have
dimension up to **4774** (all 512 vertex states are distinct; `dim E_0 ≥ 1000` for 16 of them), so any method that needs their
structure constants (`d²` klrw products, 1.6 ms each) is out of reach. The divided-power pre-splitting of §8.2 was **not**
implemented; it is replaced by the following, which never computes an idempotent.

*Setting.* `V = ⊕_s V_s`, `V_s = κ[y_1..y_n]`, the polynomial representation of `01_polyrep.py` (right action: dots multiply,
same-colour crossings act by `r_c·∂_i`, other crossings by `s_i` or `Q·s_i` according to the colour order, red–black of the
red's colour by `u·y`), `κ = GF(p)`, `p = 268435399`, all parameters random non-zero residues (the same as generic parameters,
R21 §B.1; one prime and seed per run).

**Lemma 9.1 (probe types) [proved, from the grading of V].** For a state `t`, every `z ∈ E_0(t)` maps the constant `1_t` to a
multiple `χ_t(z)·1_t` (the operators are homogeneous and `1_t` spans the lowest degree of `V_t`). `χ_t` is a character of `E_0(t)`
with `χ_t(e_t) = 1`, so it factors through a `1×1` block of `E_0(t)/rad`: it singles out one indecomposable summand
`P_{T(t)}` of `P_t` (multiplicity one at its shift), with primitive idempotent `g_t`, `χ_t(g_t) = 1`, and on the local algebra
`(g_tAg_t)_0` the map `χ_t` is the residue map. Hence, with `φ_T := χ_t` in R21's method:
(a) for `x ∈ (e_tAe_v)_m`, `y ∈ (e_vAe_t)_{−m}`, the rank of `[χ_t(xy)] = [((1_t.x).y)]` is the multiplicity of `P_{T(t)}` at
    position `a = Δ(v) + m` in `P_v`;
(b) the rank of `[χ_t(x d_{vw} y)] = [(((1_t.x).d_{vw}).y)]` (`x` at the vertices of degree `h`, `y` at those of degree `h−1`,
    same `a`) is the rank of the top complex `L_T ⊗_A P_•` of the block `(T(t), a)` (`L_T` = right simple of `T`); `a` is conserved
    because `d_{vw}` has degree `Δ(v) − Δ(w)`;
(c) the multiplicity of `P_{T(t)}⟨a⟩` in degree `h` of the minimal model is `Σ_v rank(a) − rk_h − rk_{h+1}`.
*Proof.* (a), (b) are R21 §B.2 with `φ_T(z) = χ_t(g_tzg_t) = χ_t(z)`: `g_t z g_t = χ_t(z)g_t + (radical)`; the rank of
`(x, y) ↦ φ_T(xy)` is the multiplicity (R21, from graded Krull–Schmidt), and for (b) the rows of `x` in the left kernel of (a)
vanish, so the rank is that of the induced map on multiplicity spaces. ∎ Only spans are needed: the rows are reduced to a
basis of `span{1_t.x}`, the columns to pivots of (a).

*[Added after R21c §B.1: the proof of the pairing statement, which "R21 §B.2" (an algorithm) does not contain.]*
* `χ_t(z) = χ_t(g_tzg_t)`: write `e_t = Σ_i g_i` (primitive orthogonal idempotents of `E_0(t)`). A character takes the
  values `0, 1` on idempotents and `Σ_i χ_t(g_i) = χ_t(e_t) = 1`, so exactly one of them, `g_1 =: g_t`, has `χ_t(g_1) = 1`; then
  `χ_t(g_izg_j) = χ_t(g_i)χ_t(z)χ_t(g_j) = 0` unless `i = j = 1`, and `χ_t(z) = Σ_{i,j} χ_t(g_izg_j) = χ_t(g_tzg_t)`.
* (a) Decompose `e_v = Σ_i g'_i` (primitive, orthogonal, homogeneous of degree 0). Then `xy = Σ_i (xg'_i)(g'_iy)`, so the
  pairing is block-diagonal over `i`. The block of `g'_i` factors through `(g_tAg'_i)_m × (g'_iAg_t)_{−m} → (g_tAg_t)_0 → κ`.
  This composite lies in the radical of the local ring `(g_tAg_t)_0` unless `Ag'_i ≅ Ag_t` with the shift `m` (graded
  Krull–Schmidt: a composite `g_t → g'_i → g_t` outside the radical is an isomorphism onto a summand). In that case
  `(g_tAg'_i)_m = u·(g'_iAg'_i)_0` for an isomorphism `u`, and the pairing is `(a, b) ↦ res(a)·res(b)`, of rank 1. Hence the rank
  is the number of `i` with `Ag'_i ≅ Ag_t` at shift `m`, the multiplicity. (`P_T ≇ P_T⟨k⟩` for `k ≠ 0`, because `e_sAe_t` is
  bounded below by the minimal braid degree; so the shift is well defined.)
* (b) The rows of `x` in the left kernel of (a) vanish, because `d_{vw}y ∈ (e_vAe_t)_{−m}` (degree bookkeeping
  `a = Δ(v) + m = Δ(w) + m′`); the same holds for the columns. So the matrix factors through the multiplicity spaces, on which
  the pairings of (a) are perfect. (c) is standard: the top functor is additive, kills contractible pairs, and has
  differential `0` on a minimal complex.
* The step of 2 in `m` (`(m − lo) % 2` in `21_probe.run`) is legitimate: for fixed states the `q`-degrees of all bijections have
  one parity (R21c §B.1).

*One-offset test (called "linearity test" in rounds 4–6; renamed after R21c).* For a probe type `T`, the scripts decide
`linear = (len(offs) ≤ 1)`, i.e. every surviving `(h, a)` has the same offset `c_T := a − h` (the type offset can then be
renormalised to put it on the diagonal). Off-diagonal summands of the brane appear as several values of `a − h` among the brane
summands of `T` (column "offsets a−h" in the logs). ~~this is the definition of §1 / §2.2~~ *[Corrected after R21c §A.1, §C:]*
**every type has a single offset `a − h`; this is necessary for linearity, but linearity in the sense of §1 / Lemma 4.4 needs,
in addition, positivity of the basic algebra regraded by these offsets** (`Hom(P_T⟨c_T⟩, P_{T′}⟨c_{T′}⟩)` zero in negative
degrees and `κδ_{TT′}` in degree 0) — not checked in rounds 4–6; tested in §12. The `c_T` are free per type (not compared
between types), and for a type whose survivors all lie in one homological degree the test is empty. Throughout §§9–11 (and in
the `linear` field of the data files) "linear" means **one offset per type** in this sense. R21c §C gives a three-vertex path
algebra whose non-linear minimal resolution passes the one-offset test; positivity detects it.

*No splitting step (coordinator note / R21b, point 1).* The probe method computes no idempotent and declares no corner
local: that `χ_t` sees a single indecomposable summand with `End_0 = κ` residue is Lemma 9.1, not a heuristic. So the
"unsplit, not visibly local" warnings of `21_top` (§7.2, §8.1, where primitive-idempotent counts are only lower bounds) do not
arise here. The alternating formula of §7.4 is not used as a test of linearity anywhere in §9.

*Coverage (not certified).* Only types of the form `T(t)` for a probe state `t` are tested. Probes: one state per commutation
class of the vertex states (commuting adjacent strands that do not interact gives `T(t) = T(t′)`, since the crossing acts by
`s_i`), plus (`--probes near`) the states one adjacent transposition away. Distinct types are counted by their footprint
(the list of `(v, m, rank)`) — a heuristic for counting only; it plays no role in the linearity verdict of a probe.

*Implementation and checks* (`checks/21_probe.py`; polynomials as Python dicts mod p, bases of `(e_sAe_t)_m` from the basis
theorem with klrw's reduced words, no klrw product in the main loop; components `d_{vw}` are klrw elements compiled to operators).
Built-in checks: `ρ(ab) = ρ(b)∘ρ(a)` for random klrw basis elements `a, b` and random test polynomials (klrw products); `χ_t`
multiplicative and constant-valued on `E_0(t)`; the klrw-free bases have the dimensions of `21_top.Lin`'s bases.

### 9.2 Validation on sl_4 ω_2 **[computed, mod p]**

`sage -python 21_probe.py brane 15_data/brane_A3_w2.json --probes near --check 60` (log `21_logs/probe_A3_w2_near.log`,
data `21_data/probe_A3_w2_near.json`; 3 s): self-checks 60/60 and 48/48 pass; 44 vertex classes + 8 distance-one probes;
**34 distinct probe types, carrying all 132 summands of the brane, 100 summands in the minimal model, every probe linear**, Ext
polynomials (cover `H^*(Gr(2,4))`; 12 × `t³(1+t²)`, 6 × `t(1+t²)(1+t²+t⁴)`, 8 × `t²(1+t²+t⁴)`, 6 × `t⁴`, 1 × `t²(1+t²)²`) — exactly
§2.2 / R21. With vertex probes only, 32 of the 34 types are found (two `t³(1+t²)` types are not of the form `T(v)`).
So the probe set "vertex classes + distance one" was complete here; this is the only evidence for coverage elsewhere.
The same numbers (34 types, 132 → 100, all linear) come out of the *verified* round-22 brane with its different gluing
maps (`21_probe.py brane22 22_data/brane_A3_w2.json.gz --probes near --check 30`, 96 projectives, 457 entries; log
`21_logs/probe22_A3_w2.log`), as they must (uniqueness of minimal models).

*Engineering notes.* The pairing of Lemma 9.1(a) is computed by streaming over `x ∈ (e_tAe_v)_m` and keeping only rows that
raise the rank (memory `O(dim (e_vAe_t)_{−m})`); three earlier runs on sl_6 ω_3 / 2132213 were killed by the watchdog because
whole bases of the large spaces `(e_tAe_v)_m` (up to ~10⁴ elements for the top degrees allowed by the minimal braid degrees) and
the reduced words of all bijections were cached (logs `21_logs/*_killed_cache*.log`; their probe lines are valid but partial).
A further test, the homology of `V ⊗_A P` (`--vtest`), turned out not to discriminate: it vanishes in total degrees ≤ 12 for
the sl_4 ω_2 cup brane itself (`21_logs/vtest_A3_w2.log`), i.e. `V ⊗_A L = 0`. It is not used.

### 9.3 (a) sl_6 ω_3, single envelope of `321432543` **[computed, mod p; coverage not certified]**

`sage -python 21_probe.py env A 5 3 321432543 --check 40 --probes near --workers 5` (log
`21_logs/probe_A5_w3_321432543.log`, data `21_data/probe_A5_w3_321432543.json`; 24 min, peak 5.3 GB summed over 6 processes).
* Cube: 512 vertices, 3232 components (tree formula, `d² = 0` exact — §8.1), `Δ_q = h` at every vertex. Self-checks 40/40, 48/48.
* Probes: 460 commutation classes of vertex states + 766 classes at distance one = 1226 probes.
* **Every one of the 1226 probes is linear**: for each probe type all surviving summands have one offset `a − h`, although in the
  brane the same types occur with up to 11 different offsets (number of distinct brane offsets per type: 1 → 97 types, 3 → 103,
  5 → 39, 7 → 13, 9 → 4, 11 → 2; e.g. probe `2 4 2 W3 3 1 3 5 4 3`: 54 brane summands at offsets 0…6, minimal model 2 summands
  at offset 3). So all off-diagonal summands of these types cancel, also those of the divided powers `3^{(3)}`.
* *[After R21c: the totals of this section (258 / 296 types, 404 / 453 minimal summands, terms by `h`) are **superseded** — the
  coverage was incomplete; complete numbers in §11.5: 354 types, 4056 → 520.]*
* Distinct probe types (footprints): **258**; they carry 3560 summands of the brane and **404** summands of the minimal model;
  minimal terms by `h`: `1, 18, 41, 73, 90, 81, 57, 30, 12, 1` (one summand in degree 0 = the top of `P_∅`, one in degree 9).
  Ext polynomials: 1 × `1` (degree 0), 159 types with a single term `t^z`, the others `t^z(1+t²)`, `t^z(1+t²+t⁴)`, `t^z(1+t²)²`.
* **Coverage is not saturated**: the vertex classes alone give 169 types (2396 brane summands, 260 minimal); the distance-one
  probes add 89 types (+1164, +144). So the brane has types that no probe in this set sees, and the result is: *linear for the
  258 types found* — not a proof that the whole minimal model is linear.
* *Distance two* (`--probes near --near2 --near2only`, 602 further probes; log `21_logs/probe_A5_w3_321432543_near2.log`, data
  `…_near2.json`; 7 min): **all 602 linear**; 38 new types (+225 brane summands, +49 minimal). Cumulative: **296 types, 3785
  brane summands, 453 minimal summands, all linear**; minimal terms by `h`: `1, 20, 45, 79, 101, 94, 63, 35, 14, 1`. Coverage
  grows 169 → 258 → 296 (increments 89, 38): still not saturated, so the totals are lower bounds and the terms by `h` are
  incomplete (not palindromic; no reason they should be for a single envelope).
* Not compared with an independent decomposition (21_top cannot split `E_0` here, §8.1).
* **Verdict (a), sl_6 ω_3:** no non-linearity found among 296 types (2428 probes); every off-diagonal summand of those types,
  including all those coming from the triple colour `3`, cancels. Undecided for the types not reached by the probes.
  *[After R21c: "linear" here = one offset per type (§9.1); the 296 are superseded by the 354 of §11.5.]*
  D_5 ω_5 `532143253`: **not run** (time went to (d)).

### 9.4 (c) cyclic non-minuscule words

**`2132213`** (A_3, red 2; `--probes near --workers 2`; log `21_logs/probe_A3_r2_2132213.log`, data
`21_data/probe_A3_r2_2132213.json`; 8 min, 1.05 GB) **[computed, mod p; coverage not certified]**: recursion of `13_lib.Rec`
exact (0 non-divisible components), `Δ_q − h ∈ {0: 64, −2: 64}`, self-checks pass; 96 vertex classes + 128 at distance one = 216
probes, 41 distinct probe types carrying 1144 summands of the envelope — and **for every one of them the minimal model is
zero** (all brane summands of the type cancel; e.g. `3 2 2 3 W2 2 1 1`: 72 summands at offsets −2…6, nothing survives).
Reading: on the probed types the envelope is contractible; the vertex-level non-linearity (`Δ_q − h = −2` at half the
vertices) is entirely in the contractible part. This is consistent with the weight `ω_2 − 2α_1 − 3α_2 − 2α_3` not being a weight
of `V(ω_2)` (so the cyclotomic image of the envelope is 0) — an expectation, not checked. So for `2132213` the question
"renormalised offsets vs genuine failure" has the answer **neither: the minimal model (on 41 types) is 0, trivially linear**.

### 9.5 (d) whole cups from the verified round-22 branes **[computed, mod p; coverage not certified]**

*Coverage calibration on D_4 ω_1* (`brane22 22_data/brane_D4_w1_stored.json.gz --probes near --near2`; log
`21_logs/probe22_D4_w1_near2.log`; 7 s): vertex classes 206 probes → 107 types (900 brane summands, 492 minimal); + distance one
(72) → 121 (1010, 546); + distance two (20) → **124 types, 1018 brane summands, 554 minimal, all linear = exactly the known
numbers** (§2.2, R21). So on D_4 ω_1 distance two saturates, with increments 14, 3.

**D_5 ω_1** (`brane22 22_data/brane_D5_w1.json.gz`, 2560 projectives, 33683 entries, `Δ_q = h` everywhere; self-checks 30/30,
48/48; logs `21_logs/probe22_D5_w1.log` (vertex classes, 95 s), `probe22_D5_w1_near.log`, `probe22_D5_w1_near2.log`; data
`21_data/probe22_D5_w1*.json`):
* probes: 942 vertex classes, +460 at distance one, +154 at distance two — **all 1556 linear**;
* distinct types 347 → 410 → **427** (increments 63, 17, ~~converging as on D_4~~); brane summands carried 7238; **minimal model
  2762 summands**, by `h`: `1, 12, 52, 103, 145, 262, 310, 334, 324, 334, 310, 262, 145, 103, 52, 12, 1` (palindromic at every
  stage, as in all earlier cups);
  *[After R21c: **superseded** — 22 types were missing; complete numbers in §11.5: 449 types, 7390 → 2854. "Converging" was not
  evidence of completeness, and neither is palindromicity: these incomplete counts were palindromic too.]*
* cover: `1 + t² + t⁴ + t⁶ + 2t⁸ + t¹⁰ + t¹² + t¹⁴ + t¹⁶ = H^*(Q⁸)`, `Q⁸ = D_5/P_1` (the so_10 vector unknot) — an independent
  check;
* the round-2 failure (§7.2: killed at 12.7 GB in the type search) does not recur: no decomposition is computed.
* **Verdict: the D_5 ω_1 minimal model is linear on all 427 types found**; total counts are lower bounds if coverage is
  incomplete (on D_4 ω_1 the same procedure was complete). *[After R21c: on D_5 ω_1 it was **not** complete (22 types missing,
  §11.5); "linear" = one offset per type (§9.1).]*
* *One-step reduction `d_min = d − d_{•X}·U·d_{Y•}` (§7.3):* **not addressed** — the probe method gives the terms and the ranks of
  the minimal model, not the elimination itself.

**sl_6 ω_2** (cup with red strands `W2 … W4`; `brane22 22_data/brane_A5_w2.json.gz`, 3840 projectives, 56629 entries, `Δ_q = h`
everywhere; self-checks 20/20, 48/48; logs `21_logs/probe22_A5_w2_near.log` (5 min), `probe22_A5_w2_near2.log`; data
`21_data/probe22_A5_w2_near*.json`):
* probes: 1244 vertex classes, +744 at distance one, +196 at distance two — **all 2184 linear**;
* distinct types 417 → 530 → **557** (increments 113, 27); brane summands carried 11309; **minimal model 4261 summands**, by `h`:
  `1, 15, 42, 118, 207, 366, 481, 614, 573, 614, 481, 366, 207, 118, 42, 15, 1` (palindromic);
* cover: `1 + t² + 2t⁴ + 2t⁶ + 3t⁸ + 2t¹⁰ + 2t¹² + t¹⁴ + t¹⁶ = H^*(Gr(2,6))` ✓;
* **Verdict: linear on all 557 types found**; coverage not certified (still +27 at distance two).
  *[After R21c: **superseded** — 4 types were missing; complete numbers in §11.5: 561 types, 11325 → 4273; "linear" = one offset
  per type (§9.1).]*

### 9.6 (c) `1221122` and (b): not decided

* **`1221122`** (A_2, red 2; `Δ_q − h` takes 10 values `0 … −9` here): the probe run was **killed by the watchdog at 4.1 GB after
  21 min with no probe finished** (log `21_logs/probe_A2_r2_1221122.log`). Cause (not verified in detail): with four strands of
  colour 2 the degree windows `[mbd(t,v), −mbd(v,t)]` are wide and the stored column bases `(e_vAe_t)_{−m}` become very large.
  What would fix it: stream the smaller of the two sides, or bound the window by the support of the decomposition numbers.
  **Undecided.**
* **(b)** (Λ⁴ℂ⁸, D_6 half-spin, E_6 27, local test on a piece): **not run**. The probe method applies to a truncated cube
  without change (homology in degrees `< H` of the piece `h ≤ H` is correct); that is the natural next step.
* D_5 ω_5 `532143253` (second item of (a)): not run.

### 9.7 Status of round 4

* **Proved:** Lemma 9.1 (probe characters; pairing and top-complex ranks via `χ_t`), from the grading of the polynomial
  representation and R21's pairing lemma.
* **Computed (mod p = 268435399, random parameters, one seed; checks: `ρ(ab) = ρ(b)ρ(a)` against klrw, `χ_t` multiplicative):**
  validation on sl_4 ω_2 (two branes) and D_4 ω_1 — complete agreement with the known exact numbers; **no non-linear probe type
  in any case**: sl_6 ω_3 envelope (296 types, 453 minimal summands), D_5 ω_1 cup (427 types, 2762), sl_6 ω_2 cup (557 types,
  4261), `2132213` envelope (41 types, minimal model 0 on all). *[After R21c: these totals are **superseded** by §11.5 (354 /
  449 / 561 types; 520 / 2854 / 4273 summands); "non-linear" = more than one offset (§9.1).]*
* **Not certified:** coverage — only types of the form `T(t)` (t within distance two of a vertex state) are tested; on sl_4 ω_2 and
  D_4 ω_1 this was complete, on the new cases the type counts were still growing (increments: sl_6 ω_3 89, 38; D_5 ω_1 63, 17;
  sl_6 ω_2 113, 27). Mod p: one prime, one seed (a second seed was not run).
* **Conjectural (supported):** the minimal models of the cups D_5 ω_1, sl_6 ω_2 and of the sl_6 ω_3 envelope are linear.
* **Failed / not run:** `1221122` (memory, no result), (b), D_5 ω_5, the one-step reduction question of (d), a second seed.

## 10. Round 5 (appended): a coverage certificate, D_5 ω_5, second specialisation

### 10.1 The coverage certificate

*The suggested test `Σ_{T,k} m_{T,k}(s)² = dim End(P_s)_0` is not valid.* With complete coverage it fails whenever a type occurs
at two shifts: `Hom(P_T⟨k⟩, P_{T′}⟨k′⟩)_0 = Hom(P_T, P_{T′})_{k′−k}` contributes for `k′ > k`. Counterexample: sl_4 ω_2, state
`1 W2 2 2 W2 3` = `P′⟨1⟩ ⊕ P′⟨−1⟩`, so `Σ m² = 2`, but `dim E_0 = 5` (§2.2 table; coverage there is complete). The correct
identity is `Σ_{T,k} m_{T,k}(s)² · f_T = dim E_0(s)/rad E_0(s)` [proved: graded Krull–Schmidt, `E_0/rad = ∏ M_{m_{T,k}}(residue field)`],
with `f_T = 1` for the probe types. It needs `rad E_0`, i.e. structure constants or a faithful trace form, which is the cost the
probes avoid. **Not computed.**

*What was implemented (`21_probe.py --cert`).* For a vertex `v`, the summands `c′·g_tA⟨−m⟩` of the right module `e_vA` found
by the probes contribute `Σ_{T,m} m_T(v,m)·dim (g_tAe_v)_m` to `dim (e_vAe_v)_0`, and a missing summand `g_0A` contributes at
least 1 (it contains `g_0`). The script computes `S_T(v,m) = dim span{1_t.x : x ∈ (e_tAe_v)_m} ≤ dim (g_tAe_v)_m` (maximum over
the probes of one type) and compares:

> **Lemma 10.1 [proved].** `dim (e_vAe_v)_0 ≥ Σ_{T,m} m_T(v,m)·S_T(v,m)`, and the number of missing summands at `v` is at most the
> difference `def(v)`. Equality certifies that the probe types exhaust `P_v`. (Mod-p rank drops only lower the right side.)

*Calibration.*
* sl_4 ω_2 (`--probes near --cert`, log `21_logs/cert_A3_w2.log`): **equality at 96 of 96 vertices** — complete, certified.
* D_4 ω_1 (`--probes near --near2 --cert`, log `21_logs/cert_D4_w1.log`): equality at 480 of 512 vertices; `def = 1` at 32 vertices
  (states of `dim E_0 = 9`, e.g. `W1 3 4 2 W1 1 2 1`), total 32. Coverage is known complete here (124 types, 1018 summands = R21).
  So the deficit is an artefact: **for some types the map `g_tA → V`, `a ↦ 1_t.a`, is not injective** (`1_t·A` is a proper quotient
  of `g_tA`). This is a structural fact about the polynomial representation, not a missing type. The certificate is therefore
  sufficient but not sharp: its deficits are upper bounds, not evidence of missing types.

*D_5 ω_1* (`brane22 22_data/brane_D5_w1.json.gz --probes near --near2 --cert --seed 23 --p 134217689`; log
`21_logs/cert_D5_w1_s23.log`, data `21_data/cert_D5_w1_s23.json`; 3 min): **equality at 1909 of 2560 vertices** (coverage
certified there); total deficit 1297 (at most 11 at a vertex, e.g. `W1 3 5 3 2 W1 1 4 2 1`, `dim E_0 = 22`). So at most 1297
summands (against 7238 found) can be missing, and on D_4 the analogous deficit was entirely artefact. **Not decided** whether
anything is missing.

### 10.2 Second specialisation

D_5 ω_1 with seed 23 and `p = 134217689` (same run as 10.1): **identical to round 4** (seed 11, `p = 268435399`): 1556 probes,
all linear, 427 types, 7238 brane summands, 2762 minimal, terms by `h` identical.

sl_6 ω_2 with seed 23 and `p = 134217689` (`brane22 22_data/brane_A5_w2.json.gz --probes near --near2 --cert`; log
`21_logs/cert_A5_w2_s23.log`; 6 min, 2.1 GB): **identical to round 4**: 2184 probes, all linear, 557 types, 11309 brane
summands, 4261 minimal. Certificate: equality at 3037 of 3840 vertices, total deficit 1571 (at most 11 at a vertex).

*[After R21c: the totals of this section (427 / 557 types, 2762 / 4261 summands) are **superseded** by §11.5. A second seed at a
different prime is a second **prime**: by the rescaling isomorphism (R21 §B.1) the parameter values are irrelevant over `F̄_p`,
so a second seed at the same prime would only test the code (R21c §B.4).]*

### 10.3 D_5 ω_5 stack `532143253` **[computed, mod p, seed 11; coverage not certified]**

`env D 5 5 532143253 --probes near --near2 --cert --workers 5` (log `21_logs/cert_D5_w5_532143253.log`, data
`21_data/cert_D5_w5_532143253.json`; 33 min, 6.3 GB summed): tree formula, 512 vertices, 3240 components, 0 non-divisible,
`Δ_q = h` everywhere; self-checks 30/30, 48/48. 512 + 694 + 473 = 1627 probes, **all linear**; 279 types (brane offsets per type
spread over up to 11 values, as for sl_6 ω_3), 3554 brane summands, **430 minimal**, by `h`: `1, 19, 54, 72, 91, 90, 54, 35, 13, 1`.
Certificate: equality at only 163 of 512 vertices, total deficit 7473; the largest deficits are about half of `dim E_0` at
triple-colour states (e.g. `5 2 4 2 W5 5 3 1 3 3`: 1198 of 2396). This pattern suggests that `1_t·A` is far from `g_tA`
for the divided-power types of `3^{(3)}`, so with triple colours the certificate is uninformative.
*[After R21c: the totals of this section (279 types, 430 minimal summands, terms by `h`) are **superseded** — 75 types were
missing; complete numbers in §11.5: 354 types, 4056 → 520.]*

### 10.4 Not done in round 5

(b) the truncated threshold cube: not run (R13_referee.md not read). `1221122`: not rerun. The sl_6 ω_3 rerun with seed 23 is
the last job of `21_logs/round5_batch.sh` (log `21_logs/cert_A5_w3_321432543_s23.log`); see the resume notes for its outcome.

## 11. Round 6 (appended): a sharp coverage certificate, and the missing types

*Script* `checks/21_rankcert.py`, called from `21_probe.py` with `--tracecert` (§11.2), `--lamrank` (§11.3), `--missing`
(§11.4), `--vbcheck N` (self-checks of §11.1), `--rows-from FILE` (reuse the probe rows, with spans, of an earlier run with the
same prime, seed and probe set). Logs `checks/21_logs/r6_*.log`, data `checks/21_data/r6_*.json`. All computations are over
`κ = GF(p)` with the random non-zero parameter values of the run (seed, prime as stated per case); "computed" below means: exact
arithmetic over that `κ`, for those values.

### 11.1 The coinvariant module

Fix the block (colour content: `n_c` black strands of colour `c`; the red strands). `V = ⊕_s V_s`, `V_s = κ[y_p : p black in s]`,
is the polynomial representation of `01` Def. A.6 (right action; the operators of `21_probe.PR`). Let
`Λ = ⊗_c κ[z_{c,1}, …, z_{c,n_c}]^{S_{n_c}}`; in every state `s` it is embedded in `V_s` by sending the variables of colour `c` to
the `y_p` at the positions of colour `c` (symmetric functions do not depend on the order). `N_0 := Σ_c n_c(n_c − 1)/2`.

**Lemma 11.0 (Λ-linearity) [proved; checked].** For `a ∈ e_sAe_t`, `f ∈ V_s`, `h ∈ Λ`: `(h·f).a = h·(f.a)`. Hence `Λ_+V` is an
`A`-submodule and `V̄ := V/Λ_+V` is a graded right `A`-module with `V̄_s = ⊗_c (coinvariant algebra of S_{n_c})`,
`dim V̄_s = ∏_c n_c!`, basis the Artin monomials (at the positions `p_1 < ⋯ < p_r` of a colour, exponents `a_k ≤ k − 1`), in
`y`-degrees `0 … N_0`.
*Proof.* On generators: a dot multiplies by `y_p`; a crossing of equal colours acts by `r_c∂_i`, and `h` is symmetric in
`y_i, y_{i+1}`, so `∂_i(hf) = h∂_if` (the state does not change); every other crossing acts by `s_i` or `Q·s_i` or `u·y·s_i`, and
`s_i` maps the colour-`c` variables of `s` to those of `s_i s`, so `s_i(h_s) = h_{s_is}`. The coinvariant statement is Artin's
basis theorem for `κ[z_1..z_r]` over its symmetric polynomials (valid over any field). ∎ *Checks* (`--vbcheck`, every log):
`reduce(f.x) = reduce(f).x` and `x(h f) = h·x(f)` (`h = e_1` of a random colour) for random basis elements `x` and random `f`,
0 failures; the reduction tables are built by linear algebra in every degree `≤ r(r−1)/2 + 2` and assert that the Artin
monomials complement the ideal (dimensions of the coinvariant algebra); the grading check of `delta` (§11.4) 0 violations.

**Lemma 11.1 (every summand is seen by `V̄`) [proved].** Let `s` be a state, `E_0(s) = (e_sAe_s)_0 = End(P_s)_0`, and
`0 ≠ g ∈ E_0(s)` an idempotent. Then `V̄_s·g ≠ 0`. Consequently:
(i) every simple right `E_0(s)`-module is a composition factor of `V̄_s`;
(ii) the kernel of `E_0(s) → End_κ(V̄_s)` lies in `rad E_0(s)`; so for the image `Ē(s)`, `Ē(s)/rad Ē(s) = E_0(s)/rad E_0(s)`;
(iii) the trace form `τ(a, b) = tr_{V̄_s}(ab)` on `Ē(s)` has rank `dim E_0(s)/rad E_0(s) = Σ_{(T,k)} m_{T,k}(s)²·f_T`, where
`m_{T,k}(s)` is the multiplicity of `P_T⟨k⟩` in `P_s` and `f_T` the degree over `κ` of the residue field `End(P_T)_0/rad`.
*Proof.* `V` is faithful (`01` Thm. A.5(v), with Remark A.5′ for two red strands — its caveat: for `N ≥ 2` red strands `01`
did not check the identification with klrw numerically; here `21_probe --check` checks `ρ(ab) = ρ(b)∘ρ(a)` against klrw
products on these very algebras in every run. The proof of A.5(ii) uses only that the leading coefficients `r_c, t, u` are
non-zero in a domain, so it applies verbatim over `κ` with non-zero parameter values). So `V_sg = Vg ≠ 0`. By Lemma 11.0, `ρ(g)` is a
`Λ`-linear idempotent of `V_s`, so `V_s = V_sg ⊕ V_s(1 − g)` as graded `Λ`-modules and `Λ_+V_s ∩ V_sg = Λ_+(V_sg)`. `V_sg` is a
non-zero graded `Λ`-module bounded below (`y`-degrees `≥ 0`; `g` has degree 0), so `Λ_+(V_sg) ≠ V_sg` (graded Nakayama), i.e.
`V̄_sg ≠ 0`. (i) If `S` is simple with projective cover `gE_0(s)` (`g` primitive), `Hom(gE_0, V̄_s) = V̄_sg ≠ 0`, and by exactness of
`Hom(gE_0, −)` along a composition series, `[V̄_s : S] ≥ 1`. (ii) An element acting by 0 on `V̄_s` acts by 0 on every composition
factor, hence on every simple module by (i), so it lies in the radical. (iii) `V̄_s` is a faithful `Ē(s)`-module in which every
simple occurs (by (i)) with multiplicity `≤ dim V̄_s < p`. `τ` vanishes on `rad Ē` (nilpotent products), and on
`Ē/rad = ∏_i M_{n_i}(K_i)` (`K_i` finite fields, separable over `κ`) it equals `Σ_i [V̄_s : S_i]·Tr_{K_i/κ}∘tr`, which is
non-degenerate. So `rank τ = dim Ē/rad = dim E_0/rad` by (ii), and `E_0(s)/rad = ∏_{(T,k)} M_{m_{T,k}}(K_T)` by graded
Krull–Schmidt. ∎

So the decomposition numbers of a vertex projective are visible in a module of dimension `∏ n_c!` (2, 4, 8, 8, 24, 24 for
sl_4 ω_2, D_4 ω_1, D_5 ω_1, sl_6 ω_2, sl_6 ω_3 `321432543`, D_5 ω_5 `532143253`), instead of the `E_0` of dimension up to 4774.
Note that `V̄_s` is in general **not** faithful for `E_0(s)` (e.g. D_5 ω_1, `W1 3 5 3 2 W1 1 4 2 1`: `dim E_0 = 22`, `dim Ē = 9`);
only the radical is lost.

### 11.2 The trace certificate

**Corollary 11.2 [proved].** Let `F` be a set of pairwise non-isomorphic types with `f_T = 1` and known multiplicities
`m_{T,k}(v)`. Then `Σ_{T∈F, k} m_{T,k}(v)² ≤ rank τ_v`, with equality iff every indecomposable summand of `P_v` has a type in `F`
(a missing summand class adds `m²f ≥ 1`).
For the probe types: `f_T = 1` (the residue is the character `χ_t` with values in `κ`, Lemma 9.1); the multiplicities are those of
Lemma 9.1(a); probes with different footprints have different types (the footprint is a function of the type); if two different
types had one footprint, the certificate would undercount — it can fail spuriously, never succeed falsely. *Computation*
(`--tracecert`): for one state per commutation class, the matrices on `V̄_s` of a ~~basis of `E_0(s)`~~ *[corrected after
R21c §A.6:]* **spanning set of the image `Ē(s)`**: basis braids times **Artin** dot monomials only (`basis_bar`; legitimate by
Lemma 11.0: `y^α = Σ_β c_β y^β` with `c_β ∈ Λ` and the `y^β` Artin monomials, and `Λ_+` acts by 0 on `V̄`, so `x^αψ_w` and
`Σ_β c_β(0)x^βψ_w` have the same image) (degree by degree, normal form after every generator — legitimate by Lemma 11.0), a
row basis of their span, the Gram matrix of `τ`, its rank mod `p`. (One state per commutation class is legitimate:
non-interacting crossings are degree-0 isomorphisms `P_s ≅ P_{s′}`.)

*Calibration* **[computed]**:
* sl_4 ω_2 (`brane22 22_data/brane_A3_w2.json.gz --probes near`, seed 11, `p = 268435399`; log `21_logs/r6_tracecert_A3_w2.log`):
  equality at **96 of 96** vertices.
* D_4 ω_1 (`brane22 22_data/brane_D4_w1_stored.json.gz --probes near --near2`; log `r6_tracecert_D4_w1.log`; 9 s, 0.85 GB):
  equality at **512 of 512** vertices — sharp where the round-5 certificate (Lemma 10.1) had its artefact deficit at 32 vertices.
* *Negative controls* (vertex-class probes only, where coverage is known to be incomplete): sl_4 ω_2 (32 of 34 types;
  `r6_tracecert_A3_w2_vertexonly_negctrl.log`): deficits at exactly 4 vertices (total 4); D_4 ω_1 (107 of 124 types;
  `r6_tracecert_D4_w1_vertexonly_negctrl.log`): deficits at 72 vertices, total deficit **118 = the number of brane summands of
  the 17 missed types** (1018 − 900).

### 11.3 The Λ-rank certificate (independent second check)

**Lemma 11.3 [proved].** For an idempotent `g ∈ E_0(t)`, `V_tg` is a free graded `Λ`-module of rank `r(g) = dim V̄_tg ≥ 1`, and
`r` depends only on the isomorphism type of `gA` (not on the shift). Hence for every vertex `v`:
`∏_c n_c! = dim V̄_v = Σ_{(T,k)} m_{T,k}(v)·r_T`. For the probe type `T(t)`, `r_T = [V̄_t : κ_{χ_t}]` (composition multiplicity of
the character `χ_t` in the `E_0(t)`-module `V̄_t`).
*Proof.* `V_tg` is a graded direct summand of the free module `V_t` (Lemma 11.0), hence graded projective, hence free (graded
Nakayama); `r(g) ≥ 1` by Lemma 11.1. An isomorphism `gA ≅ g′A⟨k⟩` is given by `u ∈ gAg′`, `u′ ∈ g′Ag` with `uu′ = g`, `u′u = g′`;
right multiplication by them gives `Λ`-linear inverse isomorphisms `V g ≅ V g′` (shifted). `V̄_ve_v = ⊕ V̄ g_i` over a
decomposition `e_v = Σ g_i`. For `g_t` with residue `χ_t` (a one-dimensional simple `κ_{χ_t}`), `dim V̄_tg_t = [V̄_t : κ_{χ_t}]`. ∎
*Computation* (`--lamrank`, `char_mult`): in each degree piece `V̄_t^{(d)}`, the Fitting idempotent `e` of a random element `z` of
`Ē_d` for the eigenvalue `χ_t(z)`, **accepted only if** the trace form on `eĒ_de` has rank 1 (then `e` is primitive with residue
field `κ`); then `[V̄_t^{(d)} : κ_{χ_t}] = rank e` if `tr(exe) = χ_t(x)·tr(e)` for every basis element `x`, else 0 (if `κ_{χ_t}` occurs,
the primitive `e` must be its idempotent, because `e` acts by `p(λ) = 1` on it). Rigorous given the arithmetic; random only in the
choice of `z` (retried if the rank test fails).
*Calibration* **[computed]**: sl_4 ω_2 96/96 (types of Λ-rank 1 / 2: 12 / 22 — the 22 whole vertex projectives of §7.4 have rank 2);
D_4 ω_1 512/512 (ranks 1, 2, 4: 24, 53, 47 types); negative controls: the same deficit vertices as the trace certificate (sl_4: 4,
total 4; D_4: 72, total 126).

### 11.4 Finding the missing types: probes from the blocks of `Ē(s)`

**Lemma 11.4 (generalised probes) [proved].** Let `e ∈ Ē(s)` be an idempotent with `rank τ|_{eĒ(s)e} = 1`. Then
`φ(z) := tr_{V̄_s}(e·z·e)/tr(e)` (`z ∈ E_0(s)`) is the residue map `z ↦ res(gzg)` of a primitive idempotent `g ∈ E_0(s)` lifting `e`
modulo the radical, so Lemma 9.1(a)–(c) hold with `χ_t` replaced by `φ` and `T(t)` by the type of `gA`. In coordinates: `e = CR` with
`RC = 1` (`R` a basis `U_1..U_k` of `V̄_se`), `φ(xy) ∝ Σ_i C_i(U_i.x.y)`, computed in `V̄`.
*Proof.* By Lemma 11.1(ii), `ē` is a rank-one idempotent `ε` of a split block `M_n(κ)` of `E_0(s)/rad` (rank of `τ` on the corner
= 1); lift it to a primitive idempotent `g`. For `z ∈ E_0(s)`, `εz̄ε = res(gzg)·ε`, and `tr_{V̄_s}(eze) = Σ_i [V̄_s : S_i]·tr_{S_i}(εz̄ε)
= [V̄_s : S]·res(gzg)`, `tr e = [V̄_s : S] ≠ 0` in `κ`. Then R21's pairing lemma applies with `φ_T = res`, as in the proof of 9.1. ∎

**Degree window.** `U_i.x ∈ V̄_v` lives in `q`-degrees `δ(v) … δ(v) + 2N_0` (`δ(s)` = `q`-degree of `1_s`, `deg y = 2`), so the
pairing vanishes unless `m ∈ [δ(v) − 2d_max − δ(s), δ(v) + 2N_0 − 2d_min − δ(s)]` (`d` = the `y`-degrees of the `U_i`): a window of
~~`N_0 + 1`~~ *[corrected after R21c §A.6:]* `N_0 + 1 + (d_max − d_min)` values (`N_0 + 1` for homogeneous `U`) instead of
`[mbd(s, v), −mbd(v, s)]`. For the original probes (`U = 1_t`, `C = 1`) the values are the same
in `V` and in `V̄` (the constant term of `(1_t.x).y` does not see `Λ_+V`): *checked* — the `V̄` probe reproduces footprint and
survivors of the stored `V` probe for the first three vertex probes in every run of §11.5 (`validation: … True`).

*Decomposition of `Ē(s)`* (`ebar_blocks`, Sage, parent process): split the identity recursively with Fitting idempotents of random
elements of the current corner (one per irreducible factor of the characteristic polynomial) until every idempotent has trace-form
rank 1 on its corner; group them by the trace pairing `eĒf × fĒe → κ` (non-zero iff same block); **accept the decomposition only
if `Σ (class size)² = rank τ`** ("decomposition complete True" in the logs). The classes are then exactly the summand classes
`(T, k)` of `P_s` with their multiplicities. So probing every class at every vertex state reaches every type of the brane by
construction; `--missing` does it only at the vertex states with a deficit: it takes the state (commutation class) with the
largest current deficit, decomposes `Ē(s)`, runs the probes of all its classes (in parallel), adds the classes with a new
footprint, updates the deficits of **all** vertices from their spans, and repeats until no deficit is left or every deficit
state has been decomposed; finally the trace certificate is recomputed from scratch. (A first version decomposed all deficit
states of a round before updating — same results on sl_4 ω_2 and D_5 ω_1, but 51 instead of 20 decompositions on D_5 ω_1 and
too slow for D_5 ω_5: logs `r6_missing_*_v2.log`, `r6_missing_D5_w5_532143253_serial_stopped.log`.)
*Calibration* **[computed]**: sl_4 ω_2 from vertex probes only (`r6_missing_A3_w2_vertexonly_negctrl.log`): the 2 missing types are
found (both live in `V̄`-degree 1: ~~no constant vector sees them~~ *[corrected after R21c §A.4:]* the constant vector at the
decomposed state does not see them — constant vectors at distance-one states do, §9.2), both linear; after adding them both certificates hold at 96/96 and
the totals are the known ones (34 types, 132 → 100 summands).

### 11.5 Results

Command pattern: `21_probe.py … --rows-from <round-5 rows> --missing --missing-json 21_data/r6_missing_<case>.json --lamrank`
(the probe rows are those of §10, same prime and seed); `--rows-from 21_data/r6_missing_<case>.json --summary --tracecert
--lamrank` recomputes everything from the completed rows. Self-checks in every log: `--vbcheck` 0 failures, grading check 0
violations, `V̄`-probe validation `True` (3 of 3).

**D_5 ω_1 cup** (`brane22 22_data/brane_D5_w1.json.gz`, seed 23, `p = 134217689`; logs `r6_missing_D5_w1_s23.log`,
`r6_final_D5_w1_s23.log`; 145 s, 0.45 GB) **[computed; coverage certified]**:
* With the 427 probe types of rounds 4–5 the trace certificate **fails** at 111 of 2560 vertices (total deficit 152) — so the
  round-4/5 coverage was **incomplete** (the Lemma 10.1 certificate could not tell; its equality count 1909/2560 mixed real
  gaps and artefacts). The Λ-rank certificate fails at the same 111 vertices (total 212).
* `--missing`: 51 deficit states, all decompositions of `Ē(s)` complete; **22 new types**, ~~all of Λ-rank 1 or 2~~ *[corrected
  after R21c §A.4:]* of Λ-rank 1, 2 or 4 (11, 8, 3 types; `new_rows[*].block.k` of `21_data/r6_missing_D5_w1_s23.json`), seen
  only in `V̄`-degrees ≥ 1 (~~no constant vector — hence no probe of the form `T(t)` — sees them~~ *[corrected:]* the constant
  vector at the decomposed state does not see them; a constant vector at another state may); **all 22 linear** (one offset); they
  carry 152 brane summands and **92 summands of the minimal model** (each the Ext polynomial `t^z(1 + t² + t⁴ + t⁶)` or similar,
  e.g. 4 copies of `[(5,5,1),(7,7,1),(9,9,1),(11,11,1)]`).
* *[Added after R21c §A.3.]* **The in-run Λ-rank certificate of `r6_missing_D5_w1_s23.log` failed**: its line `LAMBDA-RANK
  CERTIFICATE … with the new types` reports equality at only 2476 of 2560 vertices, deficits at 20 (total 27) and **64
  inconsistent** vertices (found sum > `dim V̄`). Cause: in that run the new types got Λ-ranks `{1: 7, 2: 8, 4: 7}` (histogram
  `{1: 44, 2: 142, 4: 167, 8: 96}`) instead of the `{1: 11, 2: 8, 4: 3}` of the stored block idempotents — four rank-1 block types
  were evaluated as rank 4, presumably by the probe-state path of `lam_certificate`. The trace certificate of the same run (round
  1) was 2560/2560. **Valid runs:** `r6_final_D5_w1_s23.log` and `r6_missing_D5_w1_s23_v5.log`, both 2560/2560 for both
  certificates, Λ-rank histogram `{1: 48, 2: 142, 4: 163, 8: 96}`.
* After adding them: trace certificate **2560 / 2560**, Λ-rank certificate **2560 / 2560** (valid runs as just stated). Complete
  result: **449 types, all linear (one offset); 7390 brane summands → 2854 summands of the minimal model**, by `h`: `1, 12, 52, 105,
  145, 279, 316, 352, 330, 352, 316, 279, 145, 105, 52, 12, 1` (palindromic); cover `1 + t² + t⁴ + t⁶ + 2t⁸ + t¹⁰ + t¹² + t¹⁴ + t¹⁶
  = H^*(Q⁸)`; Λ-ranks of the types 1, 2, 4, 8: 48, 142, 163, 96.

**sl_6 ω_2 cup** (`brane22 22_data/brane_A5_w2.json.gz`, seed 23, `p = 134217689`; log `r6_missing_A5_w2_s23.log`; 103 s,
0.58 GB) **[computed; coverage certified]**:
* With the 557 round-4/5 types: deficit at 13 of 3840 vertices (total 16), the same 13 for the Λ-rank certificate.
* `--missing`: 11 deficit states, **4 new types, all linear** (16 brane / 12 minimal summands).
* After adding them: both certificates **3840 / 3840**. Complete result: **561 types, all linear (one offset, §9.1); 11325 → 4273 summands**, by `h`:
  `1, 15, 42, 118, 207, 367, 481, 619, 573, 619, 481, 367, 207, 118, 42, 15, 1` (palindromic); cover `H^*(Gr(2,6))`.

**D_5 ω_5 stack `532143253`** (single envelope, tree formula; `env D 5 5 532143253`, seed 11, `p = 268435399`; log
`r6_missing_D5_w5_532143253.log`; 741 s, 0.84 GB; data `21_data/r6_missing_D5_w5_532143253.json`) **[computed; coverage
certified]**:
* With the 279 round-5 types: trace deficit at **183 of 512** vertices (total 626); Λ-rank deficit at the same 183 (total 1065).
  The round-5 coverage of the triple-colour stack was far from complete.
* `--missing`: 46 states decomposed (all decompositions complete), **75 new types, all linear**; they carry 502 brane summands
  and 90 summands of the minimal model. The largest gaps were at the triple-colour states: e.g. `5 2 4 2 W5 5 3 1 3 3`
  (`dim E_0 = 2396`, `dim Ē = 102`, `dim E_0/rad = 72`) has 10 summand classes of sizes `3,3,3,3,4,4,1,1,1,1`, all of Λ-rank 1;
  the probes of rounds 4–5 had seen only the four classes of size 3.
* After adding them: trace and Λ-rank certificates **512 / 512**. Complete result: **354 types, all linear (one offset, §9.1); 4056 brane summands
  → 520 summands of the minimal model**, by `h`: `1, 19, 54, 77, 109, 109, 77, 54, 19, 1` (palindromic — the round-5 counts
  `1, 19, 54, 72, 91, 90, 54, 35, 13, 1` were not, because of the missing types); Λ-ranks 1, 2, 3, 4, 6, 8, 12, 24 occur
  (32, 48, 56, 34, 104, 20, 40, 20 types).

**sl_6 ω_3 stack `321432543`** (single envelope; `env A 5 3 321432543 --probes near --near2 --vbar`, seed 23,
`p = 134217689`; log `r6_vbar_A5_w3_321432543_s23.log`; 1945 s in all, 0.78 GB; data `21_data/r6_vbar_A5_w3_321432543_s23.json`
(probes), `21_data/r6_missing_A5_w3_321432543_s23.json` (all types)) **[computed; coverage certified]** — this is also task 2 of
round 6 (the second-seed run):
* *Second seed:* all 1828 probes (computed in `V̄`) give footprints and survivors **identical, probe by probe, to the seed-11 run
  of §9.3** (1828 / 1828) and to the 200 `V`-probe rows of the stopped round-5 run; 296 types, 3785 → 453, all linear; klrw
  self-checks 20/20, 48/48.
* With these 296 types: trace deficit at **111 of 512** vertices (total 311), Λ-rank deficit at the same 111 (total 567).
* `--missing`: 40 states decomposed, **58 new types, all linear** (271 brane / 67 minimal summands).
* After adding them: both certificates **512 / 512**. Complete result: **354 types, all linear (one offset, §9.1); 4056 → 520 summands**, by `h`:
  `1, 20, 45, 87, 107, 107, 87, 45, 20, 1` (palindromic; §9.3's `1, 20, 45, 79, 101, 94, 63, 35, 14, 1` was incomplete).
* *Observation.* The two triple-colour stacks have the same number of types (354), of brane summands (4056) and of minimal
  summands (520), the same `Σ m² = 5940` and even the same multiset of per-vertex summand counts — but different minimal models
  (by `h` above; 22 resp. 26 distinct Ext polynomials). Not explained; the two computations share no data (different words,
  Cartan types, seeds and primes).

~~So for both cups and for both triple-colour stacks, "the minimal model is linear" is now a computed statement with certified
coverage, each over one specialisation: the cups and the sl_6 ω_3 stack over `GF(134217689)` at the seed-23 parameter values
(seed 11, `p = 268435399` agrees on all old types: 427, 557, 296; the new types were computed at seed 23 only), the D_5 ω_5 stack
over `GF(268435399)` at seed 11 (one specialisation only). Mod-p ranks at random parameters can only be lower than the generic ones;
the generic statement is therefore not proved, only supported (as in rounds 4–5).~~ *[Replaced after R21c §A.1, §A.2, §B.4, §H.1–H.2,
H.4:]*

So for both cups and for both triple-colour stacks, **"every type of the minimal model has a single offset `a − h`" is a computed
statement with certified coverage** (types, multiplicities, minimal model as stated), each at **one prime** in the author's runs:
* the cups and the sl_6 ω_3 stack over `GF(134217689)` (seed 23); the old types (427, 557, 296) were also seen at
  `p = 268435399` (seed 11), the new types (22, 4, 58) only at `134217689`; the D_5 ω_5 stack (all 354 types) only at
  `268435399`;
* R21c added a further prime (`2147483629`, own representation `V′`, own code) for the **whole D_5 ω_1 cup** (449/449 types
  identical, new types included), for the **D_5 ω_5 stack's vertex level** (`Σm² = rank τ` at 512/512 vertices) and for **all 75
  new types of the D_5 ω_5 stack** (R21c §E.3).

*What the one-offset statement does and does not give.* A single offset per type is **necessary for linearity, not sufficient**:
linearity in the sense of §1 (and Lemma 4.4(b), the identification with the Koszul complex) needs, in addition, positivity of the
basic algebra regraded by the offsets `c_T` (R21c §C; a three-vertex counterexample there). The fitted offsets range over
`−1…3` (D_5 ω_1), `0…3` (sl_6 ω_2), `−2…5` (D_5 ω_5) and `−3…5` (sl_6 ω_3), so positivity is a real condition; and for a type whose
survivors lie in one homological degree the one-offset test is empty: **10 of 449** (D_5 ω_1) and **15 of 561** (sl_6 ω_2)
types, and **230 of 354 in each triple-colour stack**, each with a single summand (recounted from the stored rows; every type has
survivors). Positivity is tested in §12. For the stacks (single envelopes) the statement at stake is "the envelope has a **linear
minimal resolution**" (a Koszul module), not "the Koszul complex of a simple module": Lemma 4.4 is about a simple module.

*Parameters, primes and characteristic 0 (R21c §B.4).* (1) Within one run every statement is exact over `κ = GF(p)` at those
parameter values. (2) The parameter values (the seed) are mathematically irrelevant: by the rescaling isomorphism (R21 §B.1;
20 Lemma 1.1) algebra and brane over `F̄_p` are those at parameters 1, and certified coverage gives `f_T = 1` for all types, so
`GF(p) → F̄_p` changes nothing; **only the prime matters**. (3) From `p` to characteristic 0: lifting idempotents over `ℤ_p` shows
`dim E_0(s)_{ℚ̄}/rad ≥ Σ_T m_T(s)²` (char-`p` multiplicities), with equality iff the decomposition matrix is a permutation
matrix; so types, multiplicities and coverage transfer from `p` to characteristic 0 **if and only if the exact trace-form ranks
over ℚ at parameters 1 equal the mod-p ranks at every vertex state** — no direction is valid without this (characteristic 0
could split further). If they are equal, the one-offset minimal model transfers too (semicontinuity of the top-complex ranks
per block, with equal Euler characteristic; R21c §B.4). ~~Mod-p ranks at random parameters can only be lower than the generic
ones~~ (true for the ranks of a fixed integral matrix, but types are not such ranks). R21c ran this test: it **passes for both
cups** (D_5 ω_1: 1408/1408 states, sl_6 ω_2: 2272/2272; logs `R21c_logs/char0_{D5_w1,A5_w2}.log`), so **for the two cups the
types, multiplicities and one-offset minimal models above hold in characteristic 0 at generic parameters** **[computed; one-offset
sense; resting on the rescaling isomorphism, idempotent lifting over `ℤ_p`, and the correctness of the two implementations]**.
For the two stacks: §12.2.

### 11.6 (b) The threshold cyclic stack sl_8 ω_4 on a truncated cube: vertex level only

Stack `Λ⁴ℂ⁸`: `env A 7 4 minuscule` = word `4321543265437654`, red 4, 16 slots, differential of `13_lib.Rec` (the only minuscule
cyclic stack in R13 §D in which the recursion meets no uncovered configuration; R13 §D: exactly one cyclic pure pair
configuration, at step 16). Colour multiplicities `4⁴ 3³ 5³ 2² 6² 1 7`, so `dim V̄ = 4!·3!²·2!² = 3456`, `N_0 = 14`.
* *Cost measurement* (`checks/21_threshold_cost.py`, log `21_logs/r6_threshold_cost_A7_w4.log`, 13 s, 0.36 GB): `D(16, I)` costs
  0.2 s per vertex; at the cyclic top `{6,12,15,16}` it **differs from the tree formula** (24 components), at its 15 proper subsets
  it equals it; one minimal-braid-degree computation enumerates 3456 colour-preserving bijections (0.07 s).
* *Truncated cube `h = |I| ≤ 4`* (`21_probe.py env A 7 4 minuscule --hmax 4`, log `r6_threshold_A7_w4_h4_vertexlevel.log`;
  200 s): 2517 vertices, 14119 components, **0 non-divisible components** (the recursion is exact on the whole truncated cube),
  and **`Δ_q = h` at all 2517 vertices** **[computed, exact: klrw arithmetic and degrees, no specialisation]**: the truncated envelope is linear at
  the level of the vertex projectives, the cyclic components (from `{6,12,15,16}` into `h = 3`) included. The minimal
  multiplicities of this piece are those of the whole envelope in degrees `h ≤ 3` (the piece is a subcomplex containing all
  vertices of degree ≤ 4).
* *The minimal model was not computed.* One `χ_t` probe (state of `{12,15,16}`, computed in `V̄` with the degree window and the
  Artin-dot spanning sets) was **killed by the watchdog at the 1800 s limit** (about 27 min of probing after the 195 s setup; peak
  2.74 GB; log `r6_threshold_A7_w4_h4_oneprobe.log`) without finishing, and the piece has about 2500 vertex states. The cost is the pairing spaces: per pair of states up to 3456 bijections times Artin monomials of the right degree,
  acting on polynomials with up to 3456 terms. **Undecided.** What would make it feasible: a compiled implementation of the
  action on `V̄`, or restricting the probes to the types that meet the cyclic component (the states of `{6,12,15,16}` and of the
  targets of its 24 components) and the vertices near them.

### 11.7 (c) `1221122` (A_2, red 2; cyclic, not minuscule): probes run, coverage far from complete

`21_probe.py env A 2 2 1221122 --vbar` (log `r6_vbar_A2_r2_1221122.log`, data `21_data/r6_vbar_A2_r2_1221122.json`; seed 11,
`p = 268435399`; `dim V̄ = 3!·4! = 144`, `N_0 = 9`) **[computed, mod p; coverage NOT complete]**:
* The round-4 failure (killed at 4.1 GB, no probe finished) does not recur: the 26 vertex-class probes finish in about 16 min
  (degree window of `V̄`, Artin-dot spanning sets, span reduction of §11.4).
* **8 probe types, carrying 5760 brane summands; for every one of them the minimal model is 0** (all summands cancel; e.g. probe
  `1 1 1 W2 2 2 2 2`: 1152 brane summands at offsets `a − h` from −6 to 14, nothing survives) — the same pattern as `2132213`
  (§9.4).
* *Trace certificate* (serial run, log `r6_tracecert_A2_r2_1221122.log`; about 40 s per state, up to 6.6 GB at
  `1 1 1 W2 2 2 2 2`, where `Ē` is the full algebra `∏_d M_{c_d}(κ)`, `dim 3248`): **deficit at 72 of 128 vertices, total
  Σm²-deficit 4128** — the 8 types are a small part of the brane (e.g. `2 2 W2 1 2 2 1 1`: `dim E_0/rad = 474`, found 202 with 40
  summands). Earlier attempts of the certificate were killed by the watchdog at 14 GB (the probe pool of `analyse` was not closed;
  fixed) and at 12.35 GB (3 parallel workers; log `r6_tracecert_A2_r2_1221122_killed_3workers.log`).
* So for `1221122` the question "is the minimal model 0 / linear" is **undecided**: no non-zero, let alone non-linear, piece
  was found, but most types were not tested. The missing-type search (`--missing`) was started after the certificate and
  **stopped by me** after about 8 min inside the block decomposition of the first deficit state (`2 2 W2 1 2 2 1 1`,
  `dim E_0/rad = 474`): with `dim V̄ = 144` the Sage parts of `ebar_blocks` (characteristic polynomials, kernels of 144 × 144
  matrices over `GF(p)`, `p > 2^26`, generic implementation) are too slow. What would fix it: a prime below `2^26` (Sage's fast
  modular matrices) or a pure numpy Fitting decomposition.

## 12. Round 7 (appended; fixer after R21c): positivity and characteristic 0

Scripts `checks/F21c_positivity.py`, `F21c_char0stack.py`, `F21c_stackcompare.py`, `F21c_dumpstates.py` (plain python3 +
numpy except the last, which uses Sage and `13_lib` read-only to list the vertex states of an envelope in the vertex order of
`21_probe.main_env`). Logs `checks/F21c_logs/`, data `checks/F21c_data/`. Inputs: the author's stored rows (types = footprints,
spans `(v, m, rank)`, survivors `(h, a, mult)`) and the vertex states. No klrw product and no idempotent is computed.

### 12.0 Conventions and the statement tested

As in §1 and the 22 entry convention: **left** modules `P_s = Ae_s`; a component `P_v → P_w` is right multiplication by an
element of `e_vAe_w`; `P_T = Ag_T` (`g_T` primitive, degree 0); `P⟨k⟩` = `P` with its generator in degree `k`; the **position**
of a summand is the degree of its generator (so the brane summand found by a probe at `(v, m)` sits at `a = Δ(v) + m`, Lemma
9.1(a)). Then `Hom(P_T⟨k⟩, P_{T′}⟨k′⟩)_d = (g_TAg_{T′})_{d+k−k′}`. A survivor `(h, a)` of type `T` is `P_T⟨a⟩` in homological degree
`h`; one offset per type means `a = h + c_T`. Put `P′_T := P_T⟨c_T⟩` and `B′ := ⊕_{T,T′} Hom(P′_T, P′_{T′})`, graded by the
degree of maps; `Hom(P′_T, P′_{T′})_d = (g_TAg_{T′})_{d + c_T − c_{T′}}`. The linear part of a component of the minimal model,
from `P′_T⟨h⟩` to `P′_{T′}⟨h−1⟩`, has regraded degree 1.

> **Positivity (R21c §C).** `(g_TAg_{T′})_m = 0` for `m < c_T − c_{T′}`, and `(g_TAg_{T′})_{c_T − c_{T′}} = κ·δ_{TT′}`
> (i.e. `B′ = ⊕_{d≥0} B′_d` with `B′_0 = ∏_T κ e_T`: no maps of negative regraded degree, no regraded-degree-0 maps between
> different types, `End(P′_T)_{≤0} = κ`).

(Written with the right-module Hom, `Hom(P_T, P_{T′}) := Hom_A(g_TA, g_{T′}A) = g_{T′}Ag_T`, and the same offsets, the
condition reads "`Hom(P_T, P_{T′})_m = 0` for `m < c_{T′} − c_T`" — the form in the fixer's brief. Applied to `g_TAg_{T′}`
instead, that form is the test with all offsets negated; this negative control of §12.1 fails in every case with a non-zero
offset, so the orientation matters, and the one above is the one dictated by the brane's convention.)

**Lemma 12.0 [proved].** If every type of the minimal model has one offset and positivity holds, the minimal model is linear in
the sense of §1 over the non-negatively graded basic algebra `B′` (with `B′_0` semisimple). For a cup whose brane is a
projective resolution of `L`, Lemma 4.4(b) then identifies the minimal model with the Koszul complex `B′ ⊗_{B′_0} K_• e_cover`
with the Koszul differential.
*Proof.* `add(⊕_T P′_T)` is equivalent to the projective graded `B′`-modules (`Hom(⊕P′_T, −)`); in homological degree `h` the
minimal model is `⊕ P′_T⟨h⟩`, generated in degree `h`: linear. `B′` is locally finite (finite-dimensional graded pieces) and
`B′_0 = ∏ κe_T`; `Hom(⊕P′_T, −)` is exact on projectives, so it carries a projective resolution of `L` to one of the simple
`B′`-module at the cover. Lemma 4.4(b) applies. ∎ (All types of the four large cases have survivors, so `B′` is the basic
algebra of all types of the brane.)

### 12.1 Positivity: the graded Cartan matrix of the types from the vertex multiplicities

Write `M_{sT}(q) = Σ_k m_{T,k}(s) q^k` (multiplicity of `P_T⟨k⟩` in `Ae_s`, from the spans) and `C_{TT′}(q) = dim_q g_TAg_{T′}`.

**Lemma 12.1 [proved].**
(a) For all states `s, s′` of the block: `dim_q e_sAe_{s′} = Σ_{T,T′} M_{sT}(q^{−1}) C_{TT′}(q) M_{s′T′}(q)`.   (12.1)
(b) `N_{ss′}(q) := D(q)·dim_q e_sAe_{s′} = (Σ_w q^{deg ψ_w}) · ∏_c [n_c]!_{q²}` (sum over the colour-preserving bijections
    `w : s → s′`, `D(q) = ∏_c ∏_{k=1}^{n_c} (1 − q^{2k})`), and `X_{TT′}(q) := D(q)·C_{TT′}(q)` is a Laurent polynomial with
    non-negative integer coefficients (the number of free `Λ`-generators of `g_TAg_{T′}` by degree).
(c) If `P_T⟨k⟩` is a summand of `Ae_s` and `P_{T′}⟨k′⟩` one of `Ae_{s′}`, then `q^{k′−k}X_{TT′} ≤ N_{ss′}` coefficientwise; so
    `X_{TT′}` is supported in `[mbd(s,s′) + k − k′, maxdeg(s,s′) + 2N_0 + k − k′]` and its coefficients are at most
    `#bijections · max coeff ∏_c[n_c]!_{q²}`.
(d) If the matrix `M` (vertex states × types) has full column rank over `ℚ(q)`, `X` is the unique solution of (12.1).
(e) Positivity ⇔ for all `T, T′`: `q^{c_{T′} − c_T} X_{TT′}(q) ∈ δ_{TT′} + q·ℤ_{≥0}[q]`. Moreover `dim B′_1(T, T′)` is the
    coefficient of `q^1` there, and `dim B′_2(T,T′)` is the coefficient of `q²` plus `(#colours)·δ_{TT′}`.

*Proof.* (a) Graded Krull–Schmidt `Ae_s ≅ ⊕ P_T⟨k⟩^{m_{T,k}(s)}`, `Hom_A(Ae_s, Ae_{s′}) = e_sAe_{s′}` (right multiplication), and
`dim_q Hom(P_T⟨k⟩, P_{T′}⟨k′⟩) = q^{k′−k} C_{TT′}(q)` (convention of §12.0). (b) Basis theorem (F1): `e_sAe_{s′}` has the basis
`ψ_w x^β`, so `dim_q = Σ_w q^{deg ψ_w}/(1−q²)^n`, with `deg ψ_w` the sum of the crossing degrees of the pairs of strands that
`w` inverts; `D(q)/(1−q²)^n = ∏_c [n_c]!_{q²}`. `Λ` (symmetric polynomials in the dots of each colour) is central — for the
deformed relations `(x_1 + x_2)ψ = ψ(x_1 + x_2)` and `x_1x_2ψ = ψx_1x_2` on `(c, c)` follow from `x_1ψ − ψx_2 = r_c = ψx_1 − x_2ψ`,
and dots commute with all other crossings — so left multiplication by `g_T` and right multiplication by `g_{T′}` are
`Λ`-linear idempotents, and `g_TAg_{T′}` is a graded direct summand of the `Λ`-module `e_sAe_{s′}`, which is free (free over
`κ[x]`, which is free over `Λ`). A graded direct summand of a bounded-below graded free module is free (graded Nakayama), of
finite rank, so `C_{TT′} = X_{TT′}/D` with `X_{TT′}` the generator series. (c) All terms of (12.1) times `D` are non-negative.
(d) Linear algebra over the field `ℚ(q)`. (e) `1/D = 1 + (#colours)q² + …` has non-negative coefficients and constant term 1,
so `q^{c_{T′}−c_T}C_{TT′}` and `q^{c_{T′}−c_T}X_{TT′}` have the same lowest term, and their coefficients agree in regraded degree
`≤ 1`; positivity is a statement about regraded degrees `≤ 0` (§12.0). ∎

*Computation* (`F21c_positivity.py`). (1) Multiplicities per distinct vertex state from one row per footprint (checked: equal at
all vertices with the same state). (2) Bijection degrees vectorised (`deg ψ_w = Σ_{x<y} cd(x,y)[w inverts x,y]`), checked
against the independent enumeration of `R21c_cert.Algebra.bijections` on 200 random pairs (0 mismatches). (3) Over `GF(ℓ)`,
`ℓ = 2^31 − 1`: rows `R` with `M_R(q_0)` invertible; at `W + 1 + 4` random points `q_j` (`W` = the window width of (c)) the
values `X(q_j) = M_R(q_j^{−1})^{−1} N_{RR}(q_j) M_R(q_j)^{−T}`; interpolation in the window of (c). Since the true `X` satisfies
(12.1), the computed values are its values mod `ℓ` wherever `M_R(q_j)` is invertible, and its coefficients lie in
`[0, bound] ⊂ [0, ℓ)`, so the lift is **exact** (no probabilistic step). Checks: the 4 extra points; no coefficient outside the
window or above the bound (a negative or non-integral `X` would show here); and **(12.1) at all pairs of distinct vertex states**
at 3 fresh random points (the system is overdetermined, so this tests the stored multiplicities). (4) Positivity, `dim B′_1`,
`dim B′_2` by Lemma 12.1(e), for **all ordered pairs of types and all regraded degrees ≤ 0** (no sample). (5) Negative controls:
all offsets negated (= the wrong convention); one offset (of the type with most arrows) changed by `±1`; R21c's three-vertex
path algebra (`α, θ` of degree 1, `δ` of degree 3, offsets `0, 0, 2`).

*Validation on the four exact cases* (positivity known, §2.2 / R21) and with a second, independent source of multiplicities
(the explicit idempotents of `21_top`, data `21_data/top_*.json`):

| case (multiplicities from) | types / states | `M` full rank; (12.1) at all state pairs | violations | arrows (`dim B′_1 ≤ 1`) | `Σ dim B′_2` / 2-paths | controls: negated; one offset ±1 |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (probe rows `r6_probe_A3_w2`) | 34 / 56 | yes; 0 of 9408 | **0** | **180** | **555 / 980** | 76; 7 |
| sl_4 ω_2 (21_top) | 34 / 56 | yes; 0 | **0** | 180 | 555 / 980 | 0 (all `c_T = 0`); 7 |
| D_4 ω_1 (probe rows `r6_probe_D4_w1`) | 124 / 288 | yes; 0 of 248832 | **0** | **948** | **3961 / 7526** | 1125; 10 |
| D_4 ω_1 (21_top) | 124 / 288 | yes; 0 | **0** | 948 | 3961 / 7526 | 130; 10 |
| D_4 ω_3 (new probe run, below) | 124 / 288 | yes; 0 | **0** | 948 | 3961 / 7526 | 1149; 10 |
| sl_5 ω_2 (21_top) | 143 / 372 | yes; 0 of 415152 | **0** | **1126** | **4832 / 9196** | 50; 11 |

The arrow counts are those of §2.2 (180, 948, 1126), and the 2-path counts and `Σ dim B′_2` are exactly §4.2's independent
numbers (980 − 425 = 555, 7526 − 3565 = 3961, 9196 − 4364 = 4832: length-2 paths minus quadratic relations, `21_dual.py`). R21c's
path algebra gives the two violations of R21c §C (`θ` in regraded degree −1, `αθ` in degree 0). *D_4 ω_3* had no stored type
data: `21_probe.py brane22 22_data/brane_D4_w3_stored.json.gz --probes near --near2 --check 20 --tracecert --missing` (log
`F21c_logs/probe_D4_w3.log`, 14 s, 0.30 GB; self-check 20/20): 122 probe types, trace deficit at 6 vertices, 2 more types from
the block search, then trace certificate **512/512**: **124 types, 1018 → 554**, by `h` `1,9,26,35,83,76,94,76,83,35,26,9,1`, all
one-offset — the numbers of D_4 ω_1 (triality) **[computed, mod 268435399, seed 11]**.

*Predictions recorded before the large runs* (resume notes, 23:22): pass for the cups (~85%), pass for the stacks (~65%).

**Results (the four large cases)** **[computed: exact integer graded Cartan matrices determined by the author's certified
multiplicities over `GF(134217689)` (cups, sl_6 ω_3) resp. `GF(268435399)` (D_5 ω_5); linear algebra mod `2^31 − 1`, exact by the
argument above; all pairs, no sample]**:

| case (rows) | types / distinct vertex states | `W` | (12.1) at all state pairs | **violations** | arrows; `dim B′_1` | `Σ dim B′_2` / 2-paths | controls: negated; one offset ±1 | time, memory |
|---|---|---|---|---|---|---|---|---|
| D_5 ω_1 cup (`r6_missing_D5_w1_s23`) | 449 / 1408 | 16 | 0 of 5947392 | **0** of 201601 pairs | 4412; all ≤ 1 | 23152 / 45528 | 12289; 15 | 13 s, 0.46 GB |
| sl_6 ω_2 cup (`r6_missing_A5_w2_s23`) | 561 / 2272 | 16 | 0 of 15485952 | **0** of 314721 | 5766; all ≤ 1 | 31409 / 62158 | 19810; 15 | 29 s, 0.64 GB |
| D_5 ω_5 stack `532143253` (`r6_missing_D5_w5_532143253`) | 354 / 512 | 20 | 0 of 786432 | **0** of 125316 | 3282; all ≤ 1 | 16998 / 34254 | 12205; 20 | 7 s, 0.38 GB |
| sl_6 ω_3 stack `321432543` (`r6_missing_A5_w3_321432543_s23`) | 354 / 512 | 20 | 0 of 786432 | **0** of 125316 | 3282; all ≤ 1 | 16998 / 34254 | 12330; 20 | 7 s, 0.36 GB |

(Logs `F21c_logs/pos_*.log`, data `F21c_data/pos_*.json` with the regraded `B′_1` and degree-2 data of every pair. The vertex
states of the stacks come from `F21c_dumpstates.py`; for D_5 ω_5 they agree with R21c's dump, 512/512.) **Positivity holds in all
four cases**; in every case `M` has full column rank, so the Cartan matrix of the types is determined by the vertex
multiplicities, and `End(P′_T)_{≤0} = κ` for every type. Also `dim B′_2(T, T′) ≤ #(2-paths T → T″ → T′)` for every pair in all ten
data sets (`F21c_logs/gen_deg2_necessary.log`): a necessary condition for `B′` to be generated in degree 1 in degree 2, not a
proof of it.

**Consequences.**
* **Cups D_5 ω_1, sl_6 ω_2:** one offset per type (§11.5) + positivity ⇒ the minimal model of the cup brane is **linear in the
  sense of §1** **[computed, over `F̄_p` at generic parameters]**. By R21c §B.4 the types and multiplicities are those of
  characteristic 0; since (12.1) has a characteristic-free left side and a unique solution, the Cartan matrix and hence
  positivity are the same in characteristic 0: **linear in characteristic 0 at generic parameters** **[computed]**. Hence, by
  Lemma 12.0 / Lemma 4.4(b), the minimal model is the Koszul complex `B′ ⊗ K_• e_cover` with the Koszul differential —
  **provided the brane is a projective resolution of `L`**, which 22 checks with `--h0` at 5 states per brane (22 H6: "[computed]
  where `--h0` was run, [conjectured] in general"); not rechecked here.
* **Stacks D_5 ω_5, sl_6 ω_3 (single envelopes):** the minimal model of each envelope is a **linear complex** (§1 sense) of
  projectives over the non-negatively graded `B′` with semisimple `B′_0` **[computed; in characteristic 0 by §12.2]**. If the
  envelope is exact in positive degrees (it resolves a standard-type module, 23; not checked here), its `H_0` has a linear
  minimal projective resolution (a Koszul module). It is **not** the Koszul complex of a simple module.
* For the 230 single-term types of each stack (and 10 / 15 in the cups), whose one-offset test was empty (R21c §A.1),
  positivity is a non-trivial test: in all eight data sets **every type has an outgoing and an incoming arrow** (`B′_1(T, U) ≠ 0`
  and `B′_1(U′, T) ≠ 0` for some `U, U′ ≠ T`), and raising `c_T` by 1 moves its outgoing arrows, lowering it moves its incoming
  arrows, to regraded degree 0. So, the other offsets fixed, positivity holds for exactly one value of each `c_T` — the fitted one
  (`F21c_logs/offsets_pinned.log`; the single-shift controls of the tables are instances).
* *Not shown:* Koszulity of `B′` (linear resolutions of the other simples), quadraticity, generation in degree 1 (only the
  necessary inequality above), exactness of the envelopes.

*Observation (the two stacks).* The regraded basic algebras of the two triple-colour stacks have the same statistics in degrees
1 and 2 (3282 arrows, identical distributions of `dim B′_1`, of the degree-2 generator counts and of `dim B′_2`), and colour
refinement of the arrow quiver with edge labels `(dim B′_1, X′_2)` ends with identical histograms (44 classes; positive
control D_4 ω_1 vs D_4 ω_3: equal, 25 classes; negative control D_4 ω_1 vs sl_5 ω_2: different) (`F21c_stackcompare.py`, log
`F21c_logs/stackcompare.log`). This is evidence, not proof, that a type bijection matches `B′_1` and the degree-2 data of the two
blocks; their minimal models differ (§11.5). It extends the coincidence of §11.5 / R21c §E.4 from vertex multisets to the
regraded basic algebras in low degree. **Unexplained.**

### 12.2 Characteristic 0 for the two triple-colour stacks

Test of R21c §B.4: the exact rank over ℚ of the trace form of `V̄_s` at parameters 1, against the rank mod the author's prime and
the author's `Σ m²`, at every vertex state. `R21c_char0.py` uses the full basis of `E_0(s)` (up to 4774 elements) and Fraction
arithmetic, too slow at `dim V̄ = 24`; `F21c_char0stack.py` changes three things (and reuses R21c's representation `V′` and
Gröbner reduction, parameters 1):
1. *Spanning set:* basis braids times **Artin** dot monomials (§11.2: they span the image `Ē(s)` over ℤ, hence over ℚ and over
   every `F_p`, by Lemma 11.0 and Artin's basis theorem over ℤ); at most 132 candidates per state here.
2. *Matrices:* products of cached **integer** generator matrices on `V̄_s` (one per (state, crossing) and per (state, dot
   monomial); legitimate because `V̄` is an `A`-module, Lemma 11.0), in `int64` with an overflow guard (never triggered:
   `max |entry| = 2`, Gram entries `≤ 24`).
3. *Exact ranks over ℚ, certified multi-modularly.* **Lemma 12.2 [proved, standard].** Let `Z` be an integer matrix, `r ≥ 0`, and
   `ℓ_1, …, ℓ_k` distinct primes with `rank_{F_{ℓ_i}} Z ≤ r` for all `i` and `∏ ℓ_i > H`, `H` = the product of the `r + 1` largest
   row norms of `Z`. Then `rank_ℚ Z ≤ r`. *Proof.* Every `(r+1)`-minor `μ` vanishes mod every `ℓ_i`, so `∏ℓ_i | μ`, and
   `|μ| ≤ H` (Hadamard); hence `μ = 0`. ∎ With `rank_{F_ℓ} ≤ rank_ℚ` for every prime this gives the exact rank: first for the
   candidate matrix `X` (so the rows chosen independent mod a prime are a ℚ-basis of `Ē_ℚ`), then for the Gram matrix
   `G = [tr(M_iM_j)]` on that basis, `rank_ℚ G = rank_ℚ τ = dim E_0(s)_ℚ/rad` (Lemma 11.1 over ℚ). Over `F_p` (author's prime,
   parameters 1): the Gram matrix on a basis mod `p` of the span of the candidates mod `p`.

*Validation (= R21c):* sl_4 ω_2 56/56 states, D_4 ω_1 288/288, **D_5 ω_1 cup 1408/1408** (author's `Σm²` = rank at 96/96,
512/512, 2560/2560 vertices; log `F21c_logs/char0_D5_w1.log`, 3 s).

**Results** **[computed: rank over ℚ exact (Lemma 12.2), parameters 1; rank over `F_p` exact]**:

| stack | states | rank_ℚ = rank_{F_p} (p = author's prime) | author's `Σm²` = rank | `dim Ē_ℚ = dim Ē_{F_p}` | `Σ_v rank` | largest `dim Ē`, rank | time, memory |
|---|---|---|---|---|---|---|---|
| D_5 ω_5 `532143253` (p = 268435399) | 512 | **512 / 512** | **512 / 512 vertices** | 512 / 512 | 5940 | 132, 132 | 11 s, 0.19 GB |
| sl_6 ω_3 `321432543` (p = 134217689) | 512 | **512 / 512** | **512 / 512 vertices** | 512 / 512 | 5940 | 132, 132 | 10 s, 0.19 GB |

(Logs `F21c_logs/char0_{D5_w5_532143253,A5_w3_321432543}.log`, data `F21c_data/char0_*.json`. The worst state of §11.5,
`5 2 4 2 W5 5 3 1 3 3`: `dim Ē = 102`, rank 72 over ℚ and over `F_p`, as stated there. The two stacks have the same multiset
of per-state ranks, as R21c §E.4 found for the author's data.)

**Consequence** (R21c §B.4). At every vertex state the decomposition matrix from `F_p` to characteristic 0 is a permutation
matrix: **for both stacks the types (354 each), their multiplicities and the one-offset minimal models of §11.5 are those of
characteristic 0 at generic parameters** **[computed; resting on the rescaling isomorphism (20 Lemma 1.1), the lifting of
idempotents over `ℤ_p` (`E_0(s)_ℤ` free by the basis theorem; the envelopes' coefficients are `p`-integral), and the correctness
of the implementations: the author's for the multiplicities, R21c's `V′` and Gröbner reduction, and mine for the ranks]**.
With §12.1 (whose Cartan matrix is determined by the multiplicities through (12.1)), the minimal models of both stacks are
linear in the §1 sense in characteristic 0 too.

### 12.3 Status of round 7

* *Proved:* Lemma 12.0 (one offset + positivity ⇒ linear; for a cup resolving `L`, the Koszul complex); Lemma 12.1 (the Cartan
  matrix of the types from vertex multiplicities; positivity criterion); Lemma 12.2 (multi-modular rank certificate).
* *Computed:* positivity of the regraded basic algebra for all ordered pairs of types in the D_5 ω_1 and sl_6 ω_2 cups and both
  triple-colour stacks (0 violations; exact Cartan matrices from the certified mod-p multiplicities), validated on sl_4 ω_2,
  D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two independent multiplicity sources; arrows and `Σ dim B′_2` = §2.2, §4.2) with three kinds of
  negative controls; characteristic 0 for both stacks (512/512 states each). Hence: **the minimal models of the two cups and of
  the two stacks are linear in the §1 sense, over `F̄_p` and in characteristic 0 at generic parameters**; for the cups this is
  the Koszul complex of the cup module, given that the brane resolves `L` (22, checked at 5 states each).
* *Observation:* the two stacks' regraded basic algebras agree in all degree-1 and degree-2 statistics and under colour
  refinement (unexplained).
* *Not done:* Koszulity of `B′`, quadraticity, generation in degree 1; exactness of the envelopes; positivity for sl_8 ω_4 and
  `1221122` (their types are not known, §§11.6–11.7).

## 13. Round 8: the sl_6 ω_3 cup

Input: the whole cup brane of sl_6 ω_3 built and verified by front 22 (`checks/22_data/brane_A5_w3.json.gz`; 20 envelopes ×
512 vertices = 10 240 projectives, 232 710 entries; `D² = 0` over `ℚ[r,t,u]` at every source; `H_0` test at 5 state classes;
22 §R2.5a). Envelope 19 is the left stack `321432543` of the left red strand with the right red strand at the far right
(right word empty); envelope 0 is its mirror (right stack `345234123`, left red at the far left). Script
`checks/21_r8cup.py` (new; modes `check`, `decompose`, `types`, `report`), logs `checks/21_logs/r8_*.log`, data
`checks/21_data/r8/<case>/` (`decomp.jsonl`, `types.jsonl`, `tested.jsonl`) and the per-type file of §13.7.

### 13.0 Predictions, recorded 2026-11-30 01:40 — before any computation on the sl_6 ω_3 cup

(The validation runs of §13.2 on sl_4 ω_2, D_4 ω_1 and sl_6 ω_2 had been made; nothing on `brane_A5_w3` had been run.)
On record from other fronts (not adjusted): **1120 types** (23 §10; Webster's count of simples, all used by the cup only
observed); linear at the **39 types of `Irr T^+ ∪ Irr T^-`** with Ext `t^{codim}IP(X_w)` and offsets = Webster's
normalisation (24 Prop. 24.6, R24); total Ext palindromic, cover `H^*(Gr(3,6))` = `1,1,2,3,3,3,3,2,1,1` (analogy).
My additional predictions:
* **Q1** one offset per type for all types, and positivity of the regraded basic algebra (0 violations) — ~85%.
* **Q2** total of the minimal model: **12 000 ± 1000 summands** (my extrapolation, not a model: the ratio (cup total) /
  (extremal envelope) per envelope was 1.04, 1.08, 1.08, 1.11 in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2; with ~1.15 and the
  extremal envelope 520: ≈ 12 000). **The model of 23 does not give the total**: it needs `IP(K_T)` of all 1120 components of
  the zero fibre of `T^*Gr(3,6)`, of which only the 354 through one fixed point are known (23 §§10, 14.4). Terms by `h`
  palindromic, `h = 0 … 18`.
* **Q3** envelopes 19 and 0 each reproduce the single stack (`354` types, `520` summands, by `h` `1,20,45,87,107,107,87,45,20,1`,
  from `h = |J|`): for envelope 19 because the algebra of states with the right red strand at the far right is the one-red
  algebra (basis theorem), for envelope 0 by the mirror symmetry — ~90%.
* **Q4** P1′ of front 23: the cup's minimal model is, type by type, the sum of the envelopes' minimal models (no cancellation
  between envelopes) — ~85%; and the envelope data are symmetric under `J ↦` its dual (equal totals, reversed `h`-sequences),
  as in sl_6 ω_2 — ~80%.
* **Q5** every type has survivors (the cup uses all 1120 simples) — ~80%; the characteristic-0 test (exact ℚ-rank of the
  trace form = rank mod p at every vertex state) passes — ~90%.

### 13.1 Method: restricted probes, with the trace certificate at every vertex

Rounds 4–6 probed every vertex class and then searched the deficit states; for 10 240 vertices that would cost days (§11.5:
one hour for the 3840 vertices of sl_6 ω_2). Round 8 turns it around: **decompose first, probe only where a type can
be.** Notation of §§9.1, 11.1, 12.0; all computations over `κ = GF(p)` at random non-zero parameter values.

*Step 1 (decomposition).* For one state `s` per commutation class of the vertex states, `Ē(s)` is split by
`21_rankcert.ebar_blocks` (§11.4): primitive idempotents with residue field `κ` (trace form of rank 1 on the corner),
grouped into classes by the trace pairing, **accepted only if `Σ (class size)² = rank τ_s`** (`= dim E_0(s)/rad`, Lemma
11.1). A class is one summand class `(T, k)` of `P_s`, its size the multiplicity `m_{T,k}(s)` (§11.4). The **signature** of a
class `e` is the `q`-graded dimension of `V̄_s e` (`y`-degree `d` in `q`-degree `2d + δ(s)`), its **shape** the signature
shifted to start in degree 0, `q_min(e)` its lowest degree; `dim V̄_s e` is the Λ-rank `r_T` (Lemma 11.3).

**Lemma 13.1 (the signature is a type invariant) [proved].** Let `φ` be the residue functional of a type `T` at a state `t`
(Lemma 11.4; from a class `e_T` of `Ē(t)`), `s` a state and `m ∈ ℤ`. If the pairing `(x, y) ↦ φ(xy)`, `x ∈ (e_tAe_s)_m`,
`y ∈ (e_sAe_t)_{−m}`, is non-zero (i.e. `P_T⟨m⟩` is a summand of `P_s`, Lemma 9.1(a)), then `Ē(s)` has a class `e` with
signature `q^m·σ(e_T)`; so the shape is an invariant of `T` and `m = q_min(e) − q_min(e_T)`.
*Proof.* Let `g_t, g` be primitive idempotents of `E_0(t)`, `E_0(s)` lifting `e_T` and the class of the summand found, and
`u = g_txg`, `u′ = gyg_t` with `φ(uu′) ≠ 0` (Lemma 9.1(a)). `(g_tAg_t)_0` is local with residue map `φ`, so `uu′` is a unit;
`u′u ∈ (gAg)_0` is not nilpotent (`(u′u)^{n+1} = u′(uu′)^nu`, and `u(u′u)^{n+1}u′ = (uu′)^{n+2} ≠ 0`), hence a unit of the local
ring `(gAg)_0`. Right multiplication by `u`, `u′` gives Λ-linear maps `Vg_t ⇄ Vg` (Lemma 11.0) of degrees `m`, `−m` whose
composites are invertible, so `Vg_t ≅ Vg⟨m⟩` as graded Λ-modules and `V̄g_t ≅ V̄g` with the `q`-degree raised by `m`. Finally
`ρ(g)` and the class idempotent `e` are idempotents of `Ē(s)` with the same image in `Ē(s)/rad`, hence conjugate by a unit of
`Ē(s)`, which preserves the `y`-degree; so `dim_q V̄_s e = dim_q V̄_s ρ(g)`. ∎

So the multiplicity of `T` at `(s, m)` vanishes unless `s` has a class of the shape of `T` with `q_min = q_min(e_T) + m`: the
probe of `T` is computed only at these **candidate pairs**. (This is also verified *a posteriori*: an omitted non-zero
multiplicity would make `Σ_found m² < rank τ` at its vertex, since every computed multiplicity is exact.)

**Lemma 13.2 (one degree of `V̄` suffices) [proved].** Let `e` be a class at `s`, `d` a `y`-degree with
`n_d := dim V̄_s^{(d)}e ≥ 1`, `g` a primitive idempotent of `E_0(s)` lifting `e`. Then for `z ∈ E_0(s)`:
`φ_{e,d}(z) := tr_{V̄_s^{(d)}}(eze) = n_d · res_g(z)`, and `n_d ≤ 24 < p`. So Lemma 9.1(a)–(c) hold for `φ_{e,d}`. With `e = CR`,
`RC = 1`, `R` the reduced echelon basis of the row space (its rows are homogeneous because `e` is block-diagonal in the
`y`-degree): `φ_{e,d}(z) = Σ_{deg R_i = d} C_i(R_i·z)`.
*Proof.* `V̄_s^{(d)}` is an `E_0(s)`-module (degree-0 elements preserve the `y`-degree). A trace is the sum of the traces on
the composition factors, on which `rad E_0(s)` acts by 0; on the simple `S_e` (residue field `κ`, f = 1) `ēz̄ē = res_g(z)ē`, and on
the others `ē` acts by 0; `[V̄_s^{(d)} : S_e] = dim V̄_s^{(d)}e = n_d`. Then as Lemma 11.4. ∎
The script uses the degree with the fewest rows (ties: the lowest): the probes act on `n_d` vectors (1 for most classes)
instead of `r_T` (up to 24).

**Lemma 13.3 (local test) [proved].** Let `e_1` (at `s_1`) and `e_2` (at `s_2`) be classes of the same shape,
`m = q_min(e_2) − q_min(e_1)`, `φ = φ_{e_1,d_1}`, `g_2 ∈ E_0(s_2)` a primitive idempotent with image `e_2`. The pairing
`(x, y) ↦ φ(x g_2 y)`, `x ∈ (e_{s_1}Ae_{s_2})_m`, `y ∈ (e_{s_2}Ae_{s_1})_{−m}`, has rank 1 if `e_1` and `e_2` belong to the same
type, else 0. In `V̄` it is computed by inserting `f ↦ f·e_2 = Σ_j C^{(2)}_j(f)R^{(2)}_j` after `x`; only the rows of `e_2` in
the `y`-degree reached are needed, and that degree is `e_2`'s own `d_2` (equal shapes, same rule).
*Proof.* A preimage `z ∈ E_0(s_2)` of `e_2` is idempotent modulo `ker ρ ⊂ rad E_0(s_2)` (Lemma 11.1(ii)), so a polynomial in
`z` is an idempotent `g_2` with `ρ(g_2) = e_2`, primitive since `ρ` is injective on idempotents. The pairing lemma for the
summand `Ag_2` of `Ae_{s_2}` gives rank = multiplicity of the type of `e_1` in `Ag_2` at shift `m` ∈ {0, 1}; if the types agree,
the shift is the one of Lemma 13.1. ∎
(Without the projection the test would only say "the type of `e_1` is *some* class of the group of `e_2`" — the first version
of the script had this flaw; it was corrected before any run on sl_6 ω_3.)

*Step 2 (type search, `21_r8cup.py types`).* A **group** is (commutation class of a vertex state, shape, `q_min`); the classes
of a group are pairwise different types (same state, same shift). A group is **explained** when the multiset of its class
sizes equals the multiset of the multiplicities of the found types there. Each round: (a) up to 12 unexplained, unmatched
classes per shape are tested (Lemma 13.3) against the found types of equal size in their group; (b) the remaining ones of one
shape are tested pairwise (no test within a group), and a greedy set of pairwise different types is accepted (classes of
different shapes are different types by Lemma 13.1); (c) each accepted class is probed with `φ_{e,d}` at all candidate pairs
of its shape outside explained groups (Lemma 13.1: a new type cannot sit in an explained group), and the multiplicities are
recorded. The search stops when every group is explained; the trace certificate then holds by construction and is
**recomputed from the stored rows alone** (`report`, and independently `21_r8analyse.py`). Checkpoints: `decomp.jsonl`,
`types.jsonl`, `tested.jsonl` (append-only; rerunning the same command resumes).

*Step 3 (minimal model).* Lemma 9.1(b), (c) with the whole brane; **per envelope** the same top-complex matrices restricted to
the rows and columns of envelope `k`, whose entries are exactly its internal components (as `23_envprobe.py`): the minimal
model of the envelope alone.

*Implementation and checks.* No klrw product anywhere: the brane file is compiled directly into operators on `V`
(`21_probe.PR`). `21_r8cup.py check`: `D² = 0` as operators on `V` (random polynomials; `V` is faithful) at random sources —
400 here, all 10 240 in the second-prime run; a negative control (one coefficient doubled) is detected; the compiled operators
equal `21_probe.PR.compile` of the klrw elements built by `22_load.py` on 40 random entries; the `V̄` self-checks of §11.1
(`reduce(f·x) = reduce(f)·x`, Λ-linearity, grading) pass. Fork pools without worker replacement (a replaced worker deadlocked
once in the sl_6 ω_2 validation; the results were already written).

### 13.2 Validation on the cups with known answers **[computed, mod p = 134217689, seed 23]**

| cup (brane file) | vertices / state classes / classes | types | brane → minimal; by `h` | certificates | per envelope; P1′ | time, memory |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (`brane_A3_w2`) | 96 / 44 / 66 | **34** | 132 → **100**; `1,6,10,24,18,24,10,6,1` | 96/96 both | 16,17,17,17,17,16 with 23 §9.2's `h`-sequences; 34/34 | 1 s |
| D_4 ω_1 (`brane_D4_w1_stored`) | 512 / 206 / — | **124** | 1018 → **554**; `1,9,26,35,83,76,94,76,83,35,26,9,1` | 512/512 both | 64,69,72,72,72,72,69,64 = 23 §9.2; 124/124 | 12 s |
| sl_6 ω_2 (`brane_A5_w2`) | 3840 / 1244 / 4189 | **561** | 11325 → **4273**; = §11.5 | 3840/3840 both | 256 … 301 (all 15); 561/561 | 40 s, < 2 GB |

All numbers are the known ones (§2.2, §11.5, 23 §§9.2–9.3). Moreover, type by type (`checks/21_r8compare.py`: normalised
footprints and survivors): **sl_6 ω_2 561/561 types identical to round 6** (`r6_missing_A5_w2_s23.json`), **D_4 ω_1
124/124 identical** to the round-6 run at the other prime (`r6_probe_D4_w1.json`, p = 268435399). Logs
`21_logs/r8_validate_{A3_w2,D4_w1,A5_w2,A5_w2_report}.log`; data `21_data/r8/{A3_w2,D4_w1,A5_w2}/`. (The raw offsets
`a − h` depend on the probe state chosen for a type — sl_4 ω_2 gave `{0: 34}` in a first run and `{0: 28, 1: 6}` after the
search order changed; they are normalisations, §9.1. §13.5 uses the normalisation-free self-dual one.)

### 13.3 The sl_6 ω_3 cup: types, certificate, minimal model **[computed, mod p = 134217689, seed 23; coverage certified]**

Runs (each alone under `22_watch.py --mem-gb 12`): `check` (`r8_check_A5_w3.log`, 11 s, 0.85 GB); `decompose`
(`r8_decomp_A5_w3.log`): 10 240 vertices, 6240 distinct states, **3264 commutation classes, all 3264 decompositions complete**
(`Σ size² = rank τ`; `dim Ē ≤ 132`), 20 175 summand classes, 10 shapes; 220 s, 4.97 GB with 6 workers; `types`
(`r8_types_A5_w3.log`): 44 rounds, 1120 probes, 277 s, 7.21 GB with 8 workers; `report` (`r8_report_A5_w3.log`) and the
independent re-count `21_r8analyse.py` (`r8_analyse_A5_w3.log`). Data `21_data/r8/A5_w3/`, per-type file
`21_data/r8_types_A5_w3.json` (§13.7).

* **1120 types**, pairwise distinct (1120 distinct footprints; no probe of the search returned a known footprint). Search:
  44 rounds, 583 local tests (292 matches), 8731 pairwise tests, 1120 probes; no inconsistency flagged (every computed
  multiplicity matched a class of its group; equal ranks at all vertex states of a commutation class).
* **Trace certificate `Σ_T m_T(v)² = rank τ(s(v))` at 10 240 of 10 240 vertices; Λ-rank certificate
  `Σ_T m_T(v) r_T = dim V̄ = 24` at 10 240 of 10 240** (recomputed from the stored rows; `Σ_v rank τ = 68 234`).
  *Negative controls* (`r8_negctrl_analyse_A5_w3.log`): dropping type 313 (992 brane summands) breaks the certificate at
  exactly its 315 vertices, total deficit 2208 = its `Σ m²`; dropping type 48: 9 vertices, deficit 10. `types --drop-type 313`
  (`r8_negctrl_types_A5_w3.log`) finds the missing type again with one probe (same probe state, 992 brane summands, same
  survivors).
* **Second prime** (`21_logs/r8_secondprime_A5_w3.sh`, p = 268435399, seed 11, other parameter values; log
  `r8_secondprime_A5_w3.log`, 636 s, 5.57 GB; data `21_data/r8/A5_w3_p268435399_s11/`): `D² = 0` on `V` at **all 10 240
  sources**; 3264/3264 decompositions complete; 1120 types; both certificates 10 240/10 240; and **type by type identical**
  to the first run (`21_r8compare.py`, log `r8_compare_primes_A5_w3.log`: 1120 common normalised footprints, 1120 equal
  minimal models), including every statement of §§13.4–13.5 (envelopes, stack, P1′, duality, steady types, `c_T = k_T`).
* **Every type has survivors, and every type has a single offset `a − h`** (20 types have all survivors in one homological
  degree, where the one-offset test is empty). Raw offsets (probe normalisation) `{0: 355, 1: 494, 2: 188, 3: 59, 4: 20,
  5: 4}`; in the self-dual normalisation all are 0 (§13.5).
* **Brane 56 438 summands → minimal model 12 366**, by `h = 0 … 18`:
  `1, 21, 62, 171, 377, 670, 1028, 1353, 1678, 1644, 1678, 1353, 1028, 670, 377, 171, 62, 21, 1` (**palindromic**).
* **Cover** (the type with a survivor in `h = 0`, probe state `W3 3 2 1 4 3 2 5 4 3 W3`): `1 + t² + 2t⁴ + 3t⁶ + 3t⁸ + 3t¹⁰ +
  3t¹² + 2t¹⁴ + t¹⁶ + t¹⁸ = H^*(Gr(3,6))`.
* Λ-ranks `r_T` = 1, 2, 3, 4, 6, 8, 12, 24 for 48, 88, 144, 83, 320, 45, 248, 144 types.
* **Ext polynomials** (`t^{h_0}·Σ mult·t^{h−h_0}`; 22 distinct), with their counts:

| `h_0` | `Σ mult·t^{h−h_0}` (coefficients of `t^0, t^2, t^4, …`) | types |
|---|---|---|
| 0 | 1,1,2,3,3,3,3,2,1,1 (the cover) | 1 |
| 1 | 1,2,4,5,6,5,4,2,1 | 20 |
| 1 | 1,5,12,19,22,19,12,5,1 | 1 |
| 2 | 1,2,3,4,4,3,2,1 | 30 |
| 2 | 1,3,6,8,8,6,3,1 | 1 |
| 2 | 1,4,8,11,11,8,4,1 | 30 |
| 3 | 1,1,2,2,2,1,1 | 12 |
| 3 | 1,3,5,6,5,3,1 | 114 |
| 4 | 1,2,3,3,2,1 | 142 |
| 4 | 1,3,4,4,3,1 | 30 |
| 4 | 1,4,7,7,4,1 | 20 |
| 5 | 1,1,2,1,1 | 30 |
| 5 | 1,2,2,2,1 | 120 |
| 5 | 1,2,3,2,1 | 2 |
| 5 | 1,3,4,3,1 | 72 |
| 6 | 1,1,1,1 | 30 |
| 6 | 1,2,2,1 | 204 |
| 6 | 1,3,3,1 | 1 |
| 7 | 1,1,1 | 120 |
| 7 | 1,2,1 | 30 |
| 8 | 1,1 | 90 |
| 9 | 1 | 20 |

Every Ext polynomial is `t^{h_0}·(palindromic polynomial in t²)` with top degree `h_0 + 2·(length − 1) = 18 − h_0`, i.e. each is
symmetric about `h = 9`. (So `Ext(L, L_T)` is "Poincaré-dual" type by type — an observation, as in the smaller cups.)

### 13.4 Envelopes: the single stack inside the cup, P1′, duality **[computed, same run]**

Minimal model of each envelope alone (top complex restricted to the envelope and its internal components; `h` counted in the
cup, starting at `|J_k|`):

| `k` | `|J|` | types | brane | minimal | by `h` from `|J|` | `k` | `|J|` | types | brane | minimal | by `h` from `|J|` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 354 | 4056 | **520** | 1,20,45,87,107,107,87,45,20,1 | 19 | 9 | 354 | 4056 | **520** | 1,20,45,87,107,107,87,45,20,1 |
| 1 | 1 | 404 | 3471 | 587 | 1,15,51,106,138,137,85,43,10,1 | 18 | 8 | 404 | 3471 | 587 | 1,10,43,85,137,138,106,51,15,1 |
| 2 | 2 | 430 | 2826 | 618 | 1,15,57,111,149,138,99,37,10,1 | 16 | 7 | 430 | 2826 | 618 | 1,10,37,99,138,149,111,57,15,1 |
| 3 | 2 | 430 | 2826 | 618 | 1,15,57,111,149,138,99,37,10,1 | 17 | 7 | 430 | 2826 | 618 | 1,10,37,99,138,149,111,57,15,1 |
| 4 | 3 | 430 | 2826 | 618 | 1,19,56,97,133,143,93,56,19,1 | 13 | 6 | 430 | 2826 | 618 | 1,19,56,93,143,133,97,56,19,1 |
| 5 | 3 | 457 | 2347 | 651 | 1,9,51,123,170,158,93,39,6,1 | 14 | 6 | 457 | 2347 | 651 | 1,6,39,93,158,170,123,51,9,1 |
| 6 | 3 | 430 | 2826 | 618 | 1,19,56,97,133,143,93,56,19,1 | 15 | 6 | 430 | 2826 | 618 | 1,19,56,93,143,133,97,56,19,1 |
| 7 | 4 | 457 | 2347 | 651 | 1,11,46,108,155,154,117,47,11,1 | 10 | 5 | 457 | 2347 | 651 | 1,11,47,117,154,155,108,46,11,1 |
| 8 | 4 | 457 | 2347 | 651 | 1,15,58,117,177,150,80,38,14,1 | 11 | 5 | 457 | 2347 | 651 | 1,14,38,80,150,177,117,58,15,1 |
| 9 | 4 | 457 | 2347 | 651 | 1,11,46,108,155,154,117,47,11,1 | 12 | 5 | 457 | 2347 | 651 | 1,11,47,117,154,155,108,46,11,1 |

* **Every envelope's minimal model has one offset per type, equal to the type's offset in the cup** (all 20).
* **The single stack reappears exactly.** Envelope 19 (left stack `321432543`, right red strand at the far right): its 512
  vertex states are the stack's (21 §11.5, `F21c_data/states_A5_w3_321432543.json.gz`) with `W3` appended, `h` shifted by 9.
  **354 / 354 stack types are matched to exactly one cup type by the footprint on envelope 19, and for all 354 the envelope
  survivors are the stack survivors** (`h + 9`, one position shift per type); 4056 brane summands, 520 minimal, as in §11.5.
  This compares two independent computations (other brane — 22's pipeline vs `13_lib`; other algebra — two red strands vs
  one; other code; same prime). Envelope 0 (right stack `345234123` = the diagram automorphism `i ↦ 6 − i` of `321432543`,
  mirrored; left red at the far left): the multiset of its 354 Ext polynomials equals the stack's.
  *Why envelope 19 must agree* [proved, standard]: for states `s, s′` with the right red strand last, the basis theorem gives
  `e_{sW}A_2e_{s′W} = e_sA_1e_{s′}` (no reduced diagram crosses a red strand that ends where it starts with nothing to its
  right), compatibly with products, so the Homs between the envelope's projectives, hence its minimal model, are the stack's —
  given that the two envelope differentials agree up to isomorphism (both are the tree formula; not compared entry by entry).
* **P1′ (front 23) holds type by type**: for all 1120 types `Σ_k (envelope k survivors) = cup survivors`, position by position;
  `Σ_k` envelope minimal models = 12 366 = the cup. So nothing cancels between envelopes after each is minimised.
* **Duality**: the envelopes pair up as `(0,19), (1,18), (2,16), (3,17), (4,13), (5,14), (6,15), (7,10), (8,11), (9,12)`
  (`|J| + |J′| = 9`), with equal numbers of types, brane and minimal summands and reversed `h`-sequences — all 20.
* Per-type envelope data (brane and minimal multiplicities per envelope; the set of envelopes where a type survives =
  front 23's fixed-point set `p_J ∈ K_T` under P1) are in the data file (§13.7) for front 23's matching. Statistics: 8612
  (type, envelope) pairs with survivors, and **no type occurs in an envelope's brane without surviving there**; number of
  envelopes per type 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20 for 20, 90, 120, 60, 180, 54, 120, 61, 122,
  44, 32, 20, 90, 24, 30, 31, 20, 2 types; survivors per (type, envelope) 1, 2, 3, 4, 5, 6 in 5834, 2338, 40, 272, 120, 8
  pairs (under P1 every smooth point `p_J` of `K_T` gives a single summand; the converse is not claimed).

### 13.5 The 39 Schubert types; the self-dual normalisation **[computed + Prop. 24.1]**

*Steady types.* Call a type **steady** if every vertex state at which it occurs has no black strand left of the first red
strand, **costeady** if none has a black strand right of the last red strand (`21_r8analyse.py` (5)). Result: **20 steady,
20 costeady, one both (the cover)** — 39 types.
*They are `Irr T^+` and `Irr T^-`* [proved, given the computation]: a simple of `T^+` vanishes on every unsteady idempotent, so
its type (it occurs in the brane, below) is steady; hence `Irr T^+ ⊆ {steady}`. All simples of the block occur in the brane:
the block has exactly 1120 simples (Webster, 23 §10(a)), and the brane has 1120 pairwise non-isomorphic types. With
`|Irr T^+| = |W/W_P| = 20` (Prop. 24.1) and 20 steady types, `Irr T^+ = {steady}`; likewise `Irr T^- = {costeady}`, and the
intersection is the cover, as Prop. 24.1 says.
*Ext polynomials.* The multiset of the Ext polynomials of the 20 steady types **equals** the Schubert multiset
`{t^{codim X_w} IP(X_w; t²)}` of `Gr(3,6)` (20 Schubert varieties; `IP` from Kazhdan–Lusztig polynomials, `R24_types_test.schubert_ip`,
imported read-only): codims and `IP` coefficients
`0:(1,1,2,3,3,3,3,2,1,1)`, `1:(1,2,4,5,6,5,4,2,1)`, `2:(1,2,3,4,4,3,2,1)²`, `3:(1,1,2,2,2,1,1)²`, `3:(1,3,5,6,5,3,1)`,
`4:(1,2,3,3,2,1)³`, `5:(1,1,2,1,1)`, `5:(1,2,2,2,1)²`, `6:(1,1,1,1)²`, `6:(1,2,2,1)`, `7:(1,1,1)²`, `8:(1,1)`, `9:(1)`;
**the same for the 20 costeady types.** All 39 are linear (one offset), as Prop. 24.6 says.
*Self-dual normalisation.* At a vertex state `s` the graded character of `L_T` is the multiset of shifts `m` with
`P_T⟨m⟩ | Ae_s`. **For all 1120 types every vertex character is symmetric about one and the same centre `k_T`**, and
**`c_T = k_T` for all 1120 types**: in the normalisation in which the vertex characters are bar-invariant (Webster's
self-dual normalisation, as far as vertex states see it), every type has offset 0, i.e. `P_T⟨j⟩` occurs in `P_h` only for
`j = h`. For the 39 types this is Prop. 24.6's normalisation statement; for all types it is front 23's `c_T = k_T` (23 §18.8,
there with `k_T` from a whole state), now in a triple-colour cup. (Raw offsets `{0: 19, 1: 1}` on the steady types; the one
with `c_T = 1` has `k_T = 1`.) *Why `k_T` is Webster's shift* [proved, given the existence of self-dual graded lifts of the
simples (Webster, literature)]: the self-dual lift has a bar-invariant character at every state, in particular at the vertex
states, and one non-zero symmetric character already fixes the shift; so `c_T − k_T` is the offset in Webster's
normalisation. Only vertex states are used.

### 13.6 Positivity, characteristic 0 **[computed]**

*Positivity* (`F21c_positivity.py 22_data/brane_A5_w3.json.gz 21_data/r8_types_A5_w3.json --controls`, log
`r8_pos_A5_w3.log`, data `21_data/r8_pos_A5_w3.json`; 490 s, 4.86 GB; method §12.1, unchanged script): `M` (6240 vertex
states × 1120 types) has **full column rank**; interpolation exact (extra points 0, outside window 0, above bound 0); **(12.1) at
all 6240 × 6240 pairs of vertex states at 3 fresh points: 0 mismatches of 116 812 800**; **POSITIVITY: 0 violations among all
1 254 400 ordered pairs of types**, `End(P′_T)_{≤0} = κ` for all; `dim B′_1 ≤ 1` everywhere, **13 772 arrows**; `Σ dim B′_2 =
89 202`, 2-paths 180 352, `dim B′_2(T,T′) ≤ #2-paths(T → T′)` at every pair; every type has in- and out-arrows (so each offset is
the only one compatible with positivity, as in §12.1). Negative controls fire: offsets negated 75 743 violations, one offset
±1: 22 / 22, R21c's path algebra 2.
*Characteristic 0* (`F21c_char0stack.py … 134217689`, log `r8_char0_A5_w3.log`, data `21_data/r8_char0_A5_w3.json`; 69 s,
1.48 GB; unchanged script, R21c's representation `V′` and Lemma 12.2): **certified ℚ-rank of the trace form at parameters 1 =
rank over `F_{134217689}` at 6240 of 6240 vertex states; = my `Σ m²` at 10 240 of 10 240 vertices**; `dim Ē_ℚ = dim Ē_{F_p}` at
all states; largest rank 132. By R21c §B.4 (§11.5) the decomposition matrix from `F_p` to characteristic 0 is a permutation
matrix at every vertex state: **types, multiplicities and the one-offset minimal model hold in characteristic 0 at generic
parameters**, and with the Cartan matrix determined by (12.1), positivity too.
*Consequence* (Lemma 12.0): **the minimal model of the sl_6 ω_3 cup brane is linear in the sense of §1, over `F̄_p` and in
characteristic 0 at generic parameters** **[computed]**; by Lemma 4.4(b) it is the Koszul complex `B′ ⊗ K_• e_cover` —
provided the brane is a projective resolution of `L` (22 §R2.5a: `H_0` test at 5 state classes; [conjectured] in general).

### 13.7 The per-type data file (for front 23)

`checks/21_data/r8_types_A5_w3.json` (written by `21_r8analyse.py … --out`; 2.0 MB), format `"21-r8-types-v1"`, documented in
its field `description`. Top level: `elements`, `ideals`, `levels` (copied from the brane file: the poset and the order ideal
`J_k` of envelope `k`), `certificates`, `totals`, and `rows`, one per type:
* `tid`; `probe` — a state `s_T` with `P_T | Ae_{s_T}` (token form: integers = black colours, `W3` = red; the commutation-class
  representative where the type was found); `probe_class` — `size` (multiplicity there), `lam_rank` (`r_T`), `qsig`
  (`q`-graded dimension of `V̄_{s_T}g_T`);
* `surviving` — `[h, a, mult]`: `P_T⟨a⟩` occurs `mult` times in degree `h` of the cup's minimal model (= `dim Ext^h(L, L_T⟨a⟩)`);
  `offset` (`a − h`, one value); `selfdual_shift` (`k_T` of §13.5; `offset − selfdual_shift = 0` for all); `ext` = `[h_0,
  [[h − h_0, mult], …]]`;
* `env` — `{k: {brane, surviving}}`: number of brane summands of type `T` in envelope `k`, and the minimal model of envelope
  `k` alone (`h` counted in the cup); `fixed_points` — the `k` with envelope survivors, `fixed_point_ideals` — their `J_k`;
* `steady`, `costeady` (§13.5: `Irr T^+`, `Irr T^-`); `spans` — `[v, m, rank]` (multiplicity of `P_T⟨m⟩` at vertex `v`; positions
  `a = Δ(v) + m`, `Δ(v) = h(v)` here), from which the character of `L_T` at every vertex state can be read.
The same file is the `ROWS` input of `F21c_positivity.py` and `F21c_char0stack.py` (it was used so in §13.6). The raw run
data are `checks/21_data/r8/A5_w3/{decomp,types,tested}.jsonl` (`decomp`: for every state class the classes of `Ē(s)` with
size, Λ-rank, signature and the rows `U`, `Cf` of the probe functional; `types`: the full probe output per type).

### 13.8 The predictions (§13.0) against the outcome

| prediction | outcome |
|---|---|
| 23 §10: **1120 types** | **confirmed**: 1120, certified at every vertex, characteristic 0 |
| 24 Prop. 24.6: linear at the 39 types of `Irr T^±` | **confirmed** (all 1120 are linear) |
| 24 / R24: their Ext = `t^{codim}IP(X_w)` of the Schubert varieties of `Gr(3,6)` | **confirmed**, as multisets, for `Irr T^+` and for `Irr T^-` (§13.5) |
| 24: offsets = Webster's normalisation | **confirmed**: `c_T = k_T` for all 1120 types (§13.5) |
| total Ext palindromic; cover `H^*(Gr(3,6))` = `1,1,2,3,3,3,3,2,1,1` | **confirmed** |
| Q1 one offset per type; positivity | **confirmed** (0 of 1 254 400 pairs) |
| Q2 total `12 000 ± 1000` (extrapolation; 23's model does not give it) | **12 366** — inside the range (point estimate 3% low) |
| Q3 envelopes 0 and 19 = the stack (354 / 520 / `1,20,45,87,107,107,87,45,20,1`) | **confirmed**; envelope 19 type by type |
| Q4 P1′ type by type; duality of the envelope data | **confirmed** (1120 / 1120; 20 / 20 envelopes) |
| Q5 every type has survivors; characteristic 0 | **confirmed** (1120 / 1120; 6240 / 6240 states) |

No prediction failed. Not predicted, observed: each type's Ext polynomial is symmetric about `h = 9` (§13.3); the brane has
56 438 summands (4.6 per surviving summand; sl_6 ω_2: 2.7).

### 13.9 Status of round 8

* *Proved:* Lemma 13.1 (the signature of a summand class is a type invariant up to shift), Lemma 13.2 (a probe functional on one
  `y`-degree of `V̄`), Lemma 13.3 (the local test `rank φ(x g_2 y) ∈ {0, 1}`); `Irr T^± = ` the steady / costeady types, given
  the computed counts (§13.5); envelope 19's Homs are the stack's (basis theorem).
* *Computed, mod p = 134217689 (seed 23), coverage certified at all 10 240 vertices (trace and Λ-rank certificates), in
  characteristic 0 by the exact trace-form ranks at all 6240 vertex states:* the sl_6 ω_3 cup has **1120 types**, every one with
  survivors and a single offset; positivity of the regraded basic algebra (0 violations; 13 772 arrows); hence **the minimal
  model is linear in the §1 sense**: **12 366 summands**, by `h` `1,21,62,171,377,670,1028,1353,1678,1644,1678,…,21,1`
  (palindromic), cover `H^*(Gr(3,6))`; Ext polynomials of all types (§13.3); per-envelope minimal models (all linear with the
  cup's offsets; envelopes 0, 19 = the single stack; P1′ type by type; duality); the 39 Schubert types and their `IP`
  polynomials; `c_T = k_T` for all types. Validation: sl_4 ω_2, D_4 ω_1, sl_6 ω_2 reproduced (the last two type by type).
* *Not done:* front 23's P1 per envelope (hyperbolic stalks — needs the components of `Λ ⊂ T^*Gr(3,6)`; the data are in §13.7);
  Koszulity of `B′` (other simples), quadraticity, generation in degree 1 (only the necessary inequality in degree 2 holds);
  exactness of the brane beyond 22's `H_0` test; the D_5 ω_5 cup (no whole brane yet).

## Status

**Proved** (from `02` and the standing facts, no computer):
* Remark 1.1 (parameters of degree 0 ⇒ the `q`-grading); Remark 1.2 (generic/invertible parameters are a trivial
  deformation; sketch — see front 20 Lemma 1.1 for a complete version);
* Prop. 2.1 (ω_1: indecomposables = orientations `b ≠ 0`, `End = Sym`, the basic algebra and its quadratic relations,
  generation in degree 1);
* Prop. 2.2 (the ω_1 I-brane is a minimal linear resolution; `Ext^*(L, L_b) = t^{z(b)}(1+t²+⋯+t^{2(|b|−1)})`);
* §3.1 for ω_1: no grading with parameters of positive degree makes the polynomial brane linear; over `R_pol` the algebra
  is not generated in degree 1.

**Computed** (exact over ℚ for ω_1; mod a 31-bit prime with random parameters, two seeds/primes for sl_4 ω_2, otherwise
(rounds 1–3); *[after R21c:]* rounds 4–6 mod the 28-/27-bit primes `268435399`, `134217689`, see the round-6 entry):
* ω_1: quadratic dual = terms (`n ≤ 4`), Koszul shape of the differential (`n ≤ 7`), numerical Koszulity of `B` (`n ≤ 4`);
* sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain sets): brane not minimal; minimal model linear; types, multiplicities;
  cover = unknot cohomology; positivity of the basic algebra on the types; `dim B_1 ≤ 1`; the two sl_5 ω_2 branes have the
  same minimal resolution;
* sl_4 ω_2, D_4 ω_1, sl_5 ω_2: Koszul spaces of the quadratic dual on the types = terms of the minimal resolution;
  sl_4 ω_2: the whole block has 34 types; Task B classification; ω_1 (`n = 2, 3`): the I-brane's path vectors are a basis of
  the Koszul spaces (an explicit isomorphism with the Koszul complex).

**Literature** (§5): Koszulity known for the *cyclotomic* minuscule `T^λ` (Webster, arXiv:1409.4461 Thm. 5.5), not for the
non-cyclotomic algebra over which the cup is resolved. *[Revised after R21: except ω_1, whose block is Koszul by BLPW 2012 Lemma 8.25.]* *[Precision after R21b: `sl_{n+1}` ω_1 only (not `D_n` ω_1), over any field of characteristic 0 with non-zero parameters (parameters 1 + 20 Lemma 1.1(a) with (H1) + field extension); nothing over `ℚ[r,t,u]` or "over the Laurent ring"; arXiv:1010.2001v5.]*

**Conjectured**: the cup is Koszul (linear minimal resolution) over the non-cyclotomic algebra for every minuscule pair,
and the brane's minimal model is the Koszul complex; types ↔ a canonical basis for the Crawley-Boevey quiver of the block;
~~Ext polynomials = shifted cohomology of products of partial flag varieties~~ **[refuted, R21 §B.4; withdrawn]**.

**Round 2:**
* *Computed:* ~~the exact minimal resolution of sl_4 ω_2 (§7.3: 100 summands, 440 components, homotopy equivalent to the brane;
  checks exact; the reduction is a one-step formula); the alternating decomposition-number formula for the terms and the survival
  pattern (§7.4).~~ *[Restated after R21b, with the ring of each claim:]*
  * an explicit minimal projective resolution of the sl_4 ω_2 cup (§7.3; 100 summands, 440 components): a complex **over the
    Laurent ring** (`d² = 0` and the idempotents checked there, R21b_minres), **not over `ℚ[r,t,u]`** (the Serre idempotents need
    `(r_2u_2)^{−1}`, `(r_2t_21)^{−1}`, `(r_2t_23)^{−1}`); **exact with `H_0 = L` over ℚ at parameters 1** (R21b_exact, all 180
    states, all degrees), hence numerically over every field ⊇ ℚ with non-zero parameters (an isomorphism of complexes with
    the one at parameters 1 only under (H1)) and
    gradewise over the Laurent ring (resolving `L_R`); minimal (no invertible component, `End_0 = κ`); homotopy equivalent to the
    brane (elimination lemma, or comparison theorem — `F∘G = id` alone is only a retraction); its values are given by the
    one-step formula, recomputed exactly over the Laurent ring (F21b_onestep: 455/455 pairs, 65 corrected); the explicit
    complex depends on choices (four eliminations with the same survivors);
  * the survival pattern of §7.4 (cancelling pairs have offsets `{±2, ±1}` or `{±1, 0}`; D_4 ω_1 has blocks without a
    diagonal summand); the alternating formula of §7.4 is a consequence of linearity, checked on all blocks by R21b — not an
    independent result and not a closed form.
* *Refuted:* the Ext-polynomial shape (R3).
* *Open:* linearity for triple colours and cyclic words (§7.1: recursion without non-divisible components, minimal model not computed); D_5 ω_1, sl_6 ω_2
  minimal models (§7.2); the canonical-basis count guess (§7.4). *[Updated after R21c: the D_5 ω_1 and sl_6 ω_2 minimal models and
  those of the two triple-colour stacks were computed in round 6 (§11.5: certified coverage, one offset per type, mod p); their
  linearity in the §1 sense (positivity) is round 7 (§12); cyclic words remain open (§§11.6–11.7).]*
* *Corrected after R21b:* §7.4 "every off-diagonal summand cancels against a diagonal one" (false for D_4 ω_1, sl_5 ω_2);
  "6 types only as divided powers" (they also occur as Serre summands); "forced" (found, not forced); §7.2 D_5 ω_1 idempotent
  counts (lower bounds at 4 states); §7.3 "dots and `r^{±1}` enter through the corrections" (no dots; exponents mostly from
  the idempotents).

**Not done / failed**: no closed combinatorial description of the types and of `B^!` beyond ω_1; the Koszul complex was not
built and tested for exactness independently of the brane (its terms were compared, its exactness is inherited from the
identification with the minimal model, which rests on standard theory, §4.2); no cyclic word; the sl_6 ω_2, D_5 ω_1, D_4 ω_3
branes (see the resume notes; *[after R21c: D_5 ω_1 and sl_6 ω_2 done in round 6, §11.5]*); the polynomial deformation.

**Round 6 (§11):**
* *Proved:* Lemma 11.0 (Λ-linearity of the polynomial representation; `V̄ = V/Λ_+V` is an `A`-module of dimension `∏ n_c!` per
  state); Lemma 11.1 (every summand of `P_s` is seen by `V̄_s`; `dim E_0(s)/rad` = rank of the trace form of `V̄_s`), using the
  faithfulness of `V` (`01` Thm. A.5(v), Remark A.5′, over a field with non-zero parameters); Corollary 11.2 (the trace
  certificate is sharp); Lemma 11.3 (`V g_T` is `Λ`-free, `∏ n_c! = Σ m_T r_T`); Lemma 11.4 (probes from primitive idempotents of
  `Ē(s)`; degree window ~~`N_0 + 1`~~ `N_0 + 1 + d_max − d_min`, after R21c). Lemma 9.1 now with the proof of the pairing
  statement (added after R21c §B.1).
* *Computed, with certified coverage (one **prime** each in the author's runs, see §11.5):* ~~**linear minimal models**~~
  *[after R21c:]* **minimal models with one offset per type** of the D_5 ω_1 cup (449 types, 2854 summands), the sl_6 ω_2 cup
  (561, 4273), the D_5 ω_5 stack `532143253` (354, 520), the sl_6 ω_3 stack `321432543` (354, 520; second seed identical probe by
  probe to the first, at a second prime for the 296 old types); calibration sl_4 ω_2, D_4 ω_1 (both certificates complete;
  negative controls detected). One offset is necessary, not sufficient, for linearity (§9.1); the test is empty for 10/449,
  15/561 and 230/354, 230/354 types (single summand); offsets range over `−1…3`, `0…3`, `−2…5`, `−3…5`. R21c reproduced the whole
  D_5 ω_1 cup and the D_5 ω_5 stack (vertex level, 75 new types) at a further prime. The D_5 ω_1 in-run Λ-rank certificate of
  `r6_missing_D5_w1_s23.log` **failed** (64 inconsistent vertices); valid: `r6_final_D5_w1_s23.log`, `…_v5.log` (§11.5).
* *Computed, characteristic 0 (R21c §B.4):* for the two **cups**, exact ℚ-ranks of the trace forms at parameters 1 equal the
  mod-p ranks at every vertex state, so types, multiplicities and the one-offset minimal models hold in characteristic 0 at
  generic parameters. For the stacks: round 7 (§12.2).
* *Corrected:* the round-4/5 type counts (427, 557, 279, 296) and minimal-model totals (2762, 4261, 430, 453) were
  **incomplete** — 22, 4, 75 and 58 types had been missed (all of them with one offset); the totals above replace them (marked
  in place in §§9.3, 9.5, 9.7, 10.2, 10.3 after R21c). "Palindromic" and "converging" were no evidence of completeness.
* *Not proved:* ~~anything for generic parameters or characteristic 0 (mod-p ranks at one specialisation)~~ *[after R21c:]*
  characteristic 0 for the stacks before round 7 (parameters are irrelevant, the prime is what matters; §11.5); positivity of the
  basic algebra in the normalisation by the offsets (checked in §2.2 only for the five exact cases) — round 7 (§12.1). *[Both
  settled by computation in round 7, below.]*
* *(b) sl_8 ω_4 threshold stack:* only the vertex level — on the truncated cube `h ≤ 4` (2517 vertices) the recursion is exact
  (0 non-divisible components) and `Δ_q = h` everywhere, cyclic components included **[computed, exact]**; the minimal model is
  **undecided** (one probe did not finish in 27 min).
* *(c) `1221122`:* 8 probe types, all with minimal model 0; coverage certificate fails at 72 of 128 vertices **[computed, mod p]**;
  **undecided**.

**Round 7 (§12; fixer after R21c):**
* *Proved:* Lemma 12.0 (one offset + positivity ⇒ linear in the §1 sense; for a cup whose brane resolves `L`, the minimal model
  is the Koszul complex `B′ ⊗ K_• e_cover`, by Lemma 4.4(b)); Lemma 12.1 (the graded Cartan matrix of the types is determined by
  the vertex multiplicities when `M` has full column rank; positivity ⇔ `q^{c_{T′}−c_T}X_{TT′} ∈ δ + qℤ_{≥0}[q]`); Lemma 12.2
  (multi-modular certificate for ℚ-ranks).
* *Computed, positivity (§12.1):* **0 violations** for all ordered pairs of types and all regraded degrees `≤ 0` in the D_5 ω_1
  cup (449 types), the sl_6 ω_2 cup (561), the D_5 ω_5 stack and the sl_6 ω_3 stack (354 each); exact Cartan matrices from the
  author's certified mod-p multiplicities (`M` of full column rank, identity (12.1) re-verified at all pairs of vertex states);
  every `dim B′_1 ≤ 1`; every type has incoming and outgoing arrows, so each offset is the only one compatible with positivity.
  Validated on sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two independent sources of multiplicities; arrows 180 / 948 / 948 / 1126 and
  `Σ dim B′_2` 555 / 3961 / 3961 / 4832 = §2.2, §4.2) with negative controls (negated offsets, one offset ±1, R21c's path
  algebra), all of which fire.
* *Computed, characteristic 0 (§12.2):* both stacks pass R21c's test at **512/512 states** (certified ℚ-rank at parameters 1 =
  rank over the author's `F_p` = author's `Σm²`; 512/512 vertices); validated = R21c on sl_4 ω_2, D_4 ω_1 and the D_5 ω_1 cup.
* *Hence (computed):* the minimal models of the two cups and of the two triple-colour stacks are **linear in the sense of §1**,
  over `F̄_p` and in characteristic 0 at generic parameters. For the cups this is the Koszul complex of the cup module *provided
  the brane is a resolution of `L`* (22's `--h0`, checked at 5 states per brane; [conjectured] in general, 22 H6). For the stacks:
  a linear complex over `B′`; a linear resolution of the envelope's `H_0` (a Koszul module) *if* the envelope is exact in
  positive degrees (23; not checked here) — not the Koszul complex of a simple module.
* *Observation:* the two stacks' regraded basic algebras agree in all degree-1 and degree-2 statistics and under colour
  refinement (unexplained; evidence, not proof, of an isomorphism in low degree).
* *Not done:* Koszulity of `B′` (other simples), quadraticity, generation in degree 1 (only a necessary inequality in degree 2
  holds); exactness of the envelopes; sl_8 ω_4 and `1221122` (types unknown, §§11.6–11.7).

**Round 8 (§13; the sl_6 ω_3 cup):**
* *Proved:* Lemmas 13.1–13.3 (signature of a summand class is a type invariant; one-degree probe functionals; exact local
  test); `Irr T^±` = steady / costeady types given the counts.
* *Computed (mod 134217689, coverage certified at all 10 240 vertices; characteristic 0 at all 6240 vertex states; second
  prime §13.3):* **1120 types**, all with survivors and one offset; positivity (0 violations); **linear minimal model, 56 438 →
  12 366 summands**, palindromic, cover `H^*(Gr(3,6))`; per envelope linear, envelopes 0 / 19 = the single stack (19 type by
  type), P1′ type by type; the 39 types of `Irr T^±` have the Schubert `IP` polynomials; `c_T = k_T` for all. Validation on
  sl_4 ω_2, D_4 ω_1, sl_6 ω_2 (type by type = round 6).
* *Not done:* 23's P1 per envelope; Koszulity of `B′`; exactness of the brane beyond 22's `H_0` test.

## Scripts

| script | what | run |
|---|---|---|
| `checks/21_omega1.py` | ω_1: vertices, degrees, minimality/linearity, Ext table, quadratic dual, Koszul shape, numerical Koszulity | `python3 21_omega1.py NMAX CMAX` |
| `checks/21_branes.py` | stored branes: `h`, full multidegrees, `Δ_q − h`, graded `End(P_s)` in degrees ≤ 0 (basis theorem) | `sage -python 21_branes.py FILE` |
| `checks/21_top.py` | decomposition into types, top complex, minimal resolution, linearity, positivity, `dim B_1` | `sage -python 21_top.py FILE [--seed --p --json]` |
| `checks/21_dual.py` | quadratic dual on the types, Koszul spaces vs minimal resolution, negative control | `sage -python 21_dual.py FILE` |
| `checks/21_compB.py` | Task B: what each component does on summands | `sage -python 21_compB.py FILE` |
| `checks/21_block.py` | all indecomposables of the block (every state decomposed) | `sage -python 21_block.py FILE` |
| `checks/21_probe.py` | probes (§9); round 6 options `--vbar`, `--tracecert`, `--lamrank`, `--missing [--missing-json F]`, `--rows-from F`, `--summary`, `--vbcheck N`, `--hmax H`, `--probe-hmax h` | `sage -python 21_probe.py brane22 FILE …` / `env TYPE RANK RED WORD …` |
| `checks/21_rankcert.py` | §11: coinvariant module `V̄`, trace and Λ-rank certificates, block decomposition of `Ē(s)`, generalised probes, missing-type search | imported by `21_probe.py` |
| `checks/F21c_positivity.py` | §12.1: graded Cartan matrix of the types from the vertex multiplicities (Lemma 12.1), positivity of the regraded basic algebra, `dim B′_1`, `dim B′_2`, negative controls | `python3 F21c_positivity.py STATES ROWS [--top] [--controls] [--out F]` |
| `checks/F21c_char0stack.py` | §12.2: certified ℚ-ranks of the trace forms at parameters 1 vs the author's prime and `Σm²` (Artin-dot spanning set, cached integer generator matrices, Lemma 12.2) | `python3 F21c_char0stack.py STATES ROWS PRIME [--json F]` |
| `checks/F21c_stackcompare.py` | §12.1 observation: colour refinement of two regraded arrow quivers | `python3 F21c_stackcompare.py POS1 POS2` |
| `checks/F21c_dumpstates.py` | vertex states of an envelope in `21_probe.main_env` order (Sage, `13_lib` read-only) | `sage -python F21c_dumpstates.py TYPE RANK RED WORD OUT` |
| `checks/21_r8cup.py` | §13: whole cup brane compiled to operators (no klrw products); `check` (D² = 0 on V, negative control, compiler vs klrw, V̄ self-checks); `decompose` (`Ē(s)` at every vertex-state class, signatures); `types` (restricted probes, local tests, resumable; `--drop-type N` negative control); `report` (certificates, minimal model, per envelope) | `sage -python 21_r8cup.py MODE BRANE --dir DIR [--workers W] [--p P --seed S]` |
| `checks/21_r8analyse.py` | §13: independent re-count from the stored data (certificates, minimal model, envelopes, P1′, duality, stack comparison, steady types vs Schubert `IP`, self-dual shifts); per-type data file | `python3 21_r8analyse.py BRANE DIR [--stack ROWS STATES] [--out F] [--drop-type N]` |
| `checks/21_r8compare.py` | §13: two runs on one brane, type by type (normalised footprints, survivors) | `python3 21_r8compare.py A B` |

`21_dual.py` options: `--nogen` (skip the degree-2 generation check, needed for memory beyond sl_4 ω_2), `--rec` (Koszul spaces
at the cover, recursive coordinates; the default intersection method expands full paths and is only usable for sl_4 ω_2),
`--atcover` (intermediate version, full paths, also exponential). Data: `checks/21_data/` (`top_*.json`: types, multiplicities,
summands of every vertex; `brane_A3_w2_vertices.json`).
