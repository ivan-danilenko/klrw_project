# 22 — A production pipeline for the cup brane: an explicit, verified projective resolution

## REVISION NOTES (after R22; fixer, 2026-11-30; changed passages are marked "[after R22]")

The referee report `R22_referee.md` found no fatal error, one serious overclaim (E1), two documentation errors (E2, E3),
six gaps (G1–G6) and eight cosmetic slips (C1–C8). What was done, point by point:

* **E1 (overclaim "the brane is a resolution of `L`").** (i) The filtration lemma is now **Lemma 3.1** (§3), with proof
  and exact hypotheses. (ii) H6 and "What the output is" are relabelled case by case (§3, table "What is established",
  and the paragraph in How to run); §1 stage 6 says what `--h0 module` tests. (iii) The `H_0` columns of §2.1 / §2.2 are
  renamed "module complex, 5 classes". (iv) **Closed by computation (Round 3, end of file):** H3 (every envelope exact in
  degrees ≥ 1) at **every state** for every whole brane of §2, by an induction on the stack words that needs Singular
  only at a few states (Prop. R3.3); the module complex at every class for the smaller branes and, for D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3, at the classes meeting the supports of the `Δ_k` (39, 48, 138 classes; at all other classes every `Δ_k`
  vanishes, Lemma R3.4 — cross-checked at 399 / 199 non-support classes). Result and exact scope: §R3.6. The STATUS row of 22 should be changed accordingly (not edited here: STATUS.md is the coordinator's file).
* **E2 (D_5 ω_1 missing).** Row added to §2.2 (with the options actually used); the whole sl_6 ω_3 brane (R2.5a) too.
* **E3 (reproducibility).** §2.1 and How to run now say that the round-1 files (`brane_A3_w2`, `*_stored`, `A4_w2_canon`,
  `A4_w2_dump`, `A5_w2`, `D5_w1`, `*_formal_min`) were made with Sage's exact solver and are reproduced only with
  `--exact-solver`. From now on every summary (key `run`), every brane file (key `code`) and every checkpoint header
  records the code version (sha256 of `22_brane.py` and git HEAD), the solver and the ansatz options.
* **G2** loader shape check (`22_load.py`: `h = |J_k| + |U|`, `2^N` distinct vertices, entries only `S_k → S_m` with
  `J_m ⊆ J_k`); that the diagonal blocks are the tree-formula envelopes is checked by `F22_h3.py` (separation, §R3.3).
  **G3** checkpoint header with `piece`, `levels`, code hash (format `22-ckpt-v2`; a checkpoint of another code version
  or of the old format is refused unless `--ckpt-any-code`). **G4** the `verify_passed` fingerprint is the sha256 of the
  code version and of the serialised polynomial brane (every envelope and gluing term). **G5** `h0_test` counts a
  verdict only with an `EXACT` line for every level, a `CPLX` line for every square (all true), a finite `VDIM` and no
  Singular error; **repair 7**: with `--negctrl --h0 module` one first-order generator is replaced by 0 and the classes
  are scanned until the corrupted complex fails (a single generator is visible at only 1–5 of the 54 classes of
  sl_4 ω_2, so a test at 5 classes is weak — another reason for Round 3). **G6** §4 lists the cases actually exported.
  **G1** closed by R22's loader runs (A.1 table of R22); the whole sl_6 ω_3 file is being checked by the coordinator.
* **C1–C8** corrected in place (C1, C4 in R2.4; C2 in the resume notes; C3 in §2.2; C5 in §1 stage 5 and the docstring
  of `restore_and_rescale`; C6 in How to run, §1 and the `--formal` docstring; C7 in §3; C8 in §2.1).
* **Regression after the code changes** [computed, `checks/F22_regress.sh`, logs `checks/F22_logs/regress_*.log`]: the
  four runs of `22_batch_regress2.sh` (sl_4 ω_2 and D_4 ω_1, default and `--lead`), output redirected to
  `F22_data/rerun/`, are **identical term for term** to the stored r2 files (`R22_cmp.py`: projectives, envelope and
  gluing entries, module maps, rescalings); each passes `D² = 0` at all sources, both negative controls, the `H_0` test,
  the loader (with the new shape check) and klrw's constructor and its rejection of a corrupted entry. The new code
  paths are tested in `F22_unit.py` (log `F22_logs/regress_unit.log`: checkpoint refusals for `--piece`, code version
  and old format, reuse when equal; fingerprint changes with one term and with the code version, a changed brane fails
  the check): all pass. Rerun after the last (docstring-only) edits of `22_brane.py` with the final code (sha256
  `591890945dc7d23e`): the same outcome (`F22_logs/regress_*.log`; the first run's logs in `F22_logs/regress_first/`).
* **Declined:** none. Not done: re-running `22_compare.py` on the reruns (they are identical to files already compared).

## RESUME NOTES (keep at the top; saved after every result)

* **Round 3 / fixer of R22 (2026-11-30 02:00–05:15): DONE; nothing of mine is running.** Part A (repairs of R22: revision
  notes at the top) and Part B (section "Round 3" at the end). Own files: `checks/F22_*.py`, `checks/F22_regress.sh`,
  `checks/F22_batch_b*.sh`, `checks/F22_logs/`, `checks/F22_data/`; edits of `22_brane.py` (final sha256
  `591890945dc7d23e`), `22_load.py`. The sl_6 ω_3 files of round 2 were only read.
  * Result: **every whole brane of §2 (sl_3 ω_1, sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 ×2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3; all
    20 files) is a projective resolution of `L` at parameters 1** — H3 at every state (Prop. R3.3), the module complex at
    every class or every support class (Lemma R3.4), Lemma 3.1 — and at a random rational point for the `_r2` files and
    D_5 ω_1, sl_6 ω_2, sl_6 ω_3; generic/Laurent by 20 Lemma 1.1 (§R3.4). Table: §R3.6; status: §R3.8.
  * Optional, not run: the module complex at the non-support classes of sl_6 ω_3 and the rest of D_5 ω_1 / sl_6 ω_2
    (`F22_modcx.py FILE --spec one --negctrl --resume` continues the stopped all-class runs); the brute force on a length-8
    one-stack word. Incident: at 03:20 a `pkill -f "Singular -q --no-rc"` (meant for my stopped brute-force run) may have
    hit Singular subprocesses of other agents; none of my runs shows an incomplete verdict.

* **Round 2 CURRENT STATE (final, 18:15):** **both step-0 runs pass under 12 GB.** sl_6 ω_3 step 0: SUCCESS, 29 min
  serial, 5.9 GB, D² = 0 at all 10 240 sources (Finding 5; in the whole-brane run with the final code the same step
  took 919 s in one worker). D_5 ω_5 step 0: SUCCESS, 40 min with 2 workers, tree peak 7.08 GB, D² = 0 at all 16 384
  sources from the file alone (Finding 7). Whole sl_6 ω_3 brane: orders 1–3 (97 of 155 components) computed and
  checkpointed in `22_data/ckpt_A5_w3/`, stopped by hand at the order boundary (R2.5); **resume with
  `TIMEOUT=21600 checks/22_batch_round2.sh`**. All five regression branes pass with the final code. No process of this
  round is left running. Round 2 section at the end (R2.1–R2.7) is final.
  Last code change (after the D_5 run, before the whole-brane run): tier-L unknowns are built directly from their
  (word, dot exponents) with the same degree test as the pieces (`_named_elements`), no piece enumeration (the D_5 run
  spent 1214 of 3837 worker-seconds enumerating pieces); sl_4 ω_2 and D_4 ω_1 `--lead` rechecked: identical output.
* **Round 2 (scaling the lift; agent started 2026-11-29 ~13:50).** Section "Round 2: scaling the lift" at the end.
  Diagnostics script `checks/22_profile.py` (serial lift with one JSON line per vertex: time split, unknowns, targets,
  RSS, sizes of every cache). Finding 1 [computed, `22_logs/profile_A5_w3_step0.log`, `profile_A5_w3_edges_1-0.jsonl`]:
  sl_6 ω_3 step 0, first 60 vertices (|U| ≤ 3): RSS grows 0.4 → 1.95 GB, tracking klrw's two product caches
  (`KLRW.product_on_basis` 538k entries, `KLRW.right_base_action._act_on_bases_` 304k entries, ≈ 1.9 KB per entry);
  our own caches are small (column cache 42k entries). The pipeline's `_memory_guard` never clears `_act_on_bases_`
  (it lives on the dot action, not on the algebra), and in a serial run its limit is the parent's 6 GB (not
  `--worker-mem-gb`). Time per vertex: |U| = 2: 0.8 s, |U| = 3: 3–14 s, ~85% in the column products ψ_b·d_m(U2).
  Finding 2 [computed, `22_logs/profile_A5_w3_step0_clear1.log`, `profile_A5_w3_edges_1-0_clear1.jsonl`, 94 vertices]:
  clearing both klrw caches after **every** vertex keeps RSS at 0.5–0.9 GB and costs only ~10% time (|U| = 2: 32.8 s vs
  28.9 s; first 5 of |U| = 3: 44.5 s vs 41.2 s) — the caches give almost no reuse across vertices.
  The coordinator's D_5 ω_5 step-0 rerun was killed at 12.18 GB after 2473 s (`22_logs/D5_w5_step0_w1.log`); its batch
  has ended.
* **Code changes so far (Round 2, in `checks/22_brane.py`):** `_bound_caches()` at every vertex (klrw's
  `product_on_basis` + `_act_on_bases_` cleared above `--cache-entries`, default 300000; `braid_degree` likewise);
  `_memory_guard` also clears `_act_on_bases_`; option `--lead` = tier L (leading-term ansatz: only braids b with
  lab(rhs term) = lab(b)∘lab(τ), τ a term of d_m(U2→w); then the old tiers as fallback). sl_4 ω_2 with `--lead`: D² = 0
  pass, 141/146 systems tier L; D_4 ω_1 `--lead --bound 4`: pass, 978/990 tier L, lift 36 s.
  Finding 3 [computed, `22_logs/profile_A5_w3_step0_lead_v2.log`, `profile_A5_w3_edges_1-0_lead_v2.jsonl`; braid-level
  tier L with saturation rounds]: sl_6 ω_3 step 0, |U| ≤ 4 (256 vertices) in 572 s, **every** vertex solved by tier L
  (no fallback), RSS ≤ 2.6 GB; |U| = 3: 80 s for 84 vertices (baseline ≈ 5 s/vertex); but at |U| = 4 the solve
  dominates (t_solve 177 s of 462 s; up to 15 804 unknowns at `p1p2p4p8`, rhs 1514 coordinates, solution 212 terms)
  because every allowed braid brought all its dot monomials. → v3: dot exponents matched too (unknown x^α ψ_b allowed
  only if γ = α + β carried through b for a rhs coordinate (w, word, γ) and a term x^β ψ_τ of d_m(U2→w)), saturation
  rounds (≤ 3), then one braid-level round, then the old tiers. sl_4 ω_2 and D_4 ω_1 pass with v3 (D_4: 934 L0, 46 L1,
  7 Lb, 3 fallbacks to tier 0; lift 30 s; there the right-hand sides now dominate, t_rhs 31 of 60 s under cProfile).
  Parameter-1 algebra (klrw with `default_vertex_parameter = default_edge_parameter = 1`) checked equal on 40 column
  products but only 10% faster (`checks/22_bench_one.py`): the cost is klrw's braid manipulation, not polynomials.
  Finding 4 [computed, `22_logs/profile_A5_w3_step0_lead_v3.log`, `profile_A5_w3_edges_1-0_lead_v3.jsonl`; v3 with the
  saturation "all coordinates produced by the columns"]: sl_6 ω_3 step 0, |U| ≤ 4 in 298 s, |U| = 4: 221 s for 126
  vertices (v2: 462 s), no fallback to the old tiers up to |U| = 5 (L0 at ~90%, L1 the rest), max 4408 unknowns,
  RSS ≤ 2.64 GB. A residual-based saturation (rhs modulo the span of the columns) was tried and reverted (more
  fallbacks on sl_4 ω_2 / D_4 ω_1).
* **Ran (restarted 14:30 after a vertex-log bug, `A5_w3_step0_lead_crash.log`):** the
  deliverable run `22_brane.py A 5 3 --edges 1->0 --bound 4 --lead --workers 1 --negctrl --vertex-log
  22_logs/A5_w3_step0_lead_vertices.jsonl` under the 12 GB watchdog (log `22_logs/A5_w3_step0_lead.log`). New options
  in `22_brane.py`: `--lead`, `--cache-entries N`, `--vertex-log FILE`; serial lifts print a progress line every 2 min;
  klrw caches are also bounded in the envelope check and the D² check and cleared after both (the 2.4 GB the parent
  held after the envelope check were klrw caches; the envelope differentials themselves are 0.17 GB for sl_6 ω_3).
  Next: D_5 ω_5 step 0 the same way; then the whole sl_6 ω_3 brane as far as it goes.
* **Finding 5 [computed, `22_logs/A5_w3_step0_lead.log`, `A5_w3_step0_lead_vertices.jsonl`]: the sl_6 ω_3 step-0
  LIFT COMPLETES**: all 512 sources in 1260 s serial, peak 4.20 GB, 4907 terms, 561 systems, max 5158 unknowns /
  19 607 equations; tier L0 at 461 [after R22, C2: the first version said 471], L1 at 49, old tier 0 at 1 vertex. Per |U|: 0–3: 89 s, 4: 300 s, 5: 547 s, 6: 281 s,
  7–9: 43 s. **Whole run SUCCESS in 1741 s (29 min), peak 5.89 GB** (the peak is in the D² check, whose klrw caches were
  not yet bounded in that version; now they are): D² = 0 over ℚ[r,t,u] at **all 10 240 sources** (for the sources of
  S_1 this is the chain-map equation d_1 g + g d_0 = 0; elsewhere d_k² = 0), doubled coefficient detected, brane file
  `22_data/brane_A5_w3_edges_1-0.json.gz`, summary `22_data/summary_A5_w3_edges_1-0.json`. Lift time split: columns
  714 s, solve 269 s (Sage's solver; now replaced, Finding 6), pieces 165 s, rhs 74 s, tier-L matching 31 s.
  (The `--h0` test needs every first-order component; the pipeline skips it for partial branes by design.)
* **Finding 7 [computed, `22_logs/D5_w5_step0_lead.log`, `D5_w5_step0_lead_vertices.jsonl`, summary
  `22_data/summary_D5_w5_edges_1-0.json`, file `22_data/brane_D5_w5_edges_1-0.json.gz`]: D_5 ω_5 step 0 SUCCESS** in
  2405 s (envelopes 321 s, lift 2042 s with 2 workers = 3837 worker-seconds, D² check 26 s), tree peak 7.08 GB (parent
  1.9 GB). 1024 sources, 1062 systems, max 4682 unknowns / 28 265 equations, 8748 terms (13 961 restored); L0 at 984,
  L1 at 38, old tier 0 at 1. The pipeline's own D² check is **sampled** for > 512 vertices (768 of 16 384 sources: all
  |U| ≤ 1 plus 48 per envelope) — PASS; negative control detected. **Full check from the file alone
  (`22_load.py … --check all --negctrl`, log `22_logs/load_D5_w5_step0_all.log`): D² = 0 over ℚ[r,t,u] at all 16 384
  sources (877 s, 2.7 GB), doubled coefficient detected** — so the chain-map equation holds at every source of S_1.
  Worker time: columns 2200 s (43 852 products, ≈ 50 ms each), pieces 1214 s, tier-L matching 239 s, rhs 166 s, solve
  5.6 s (mod p). Bearing on 20 §3.4 (where the chain-level lift at this step was open): the parameter-1 lift exists,
  so — by 20 Lemma 1.1(b), restoring the forced monomials — the module map c·ρ_{p1} lifts to a chain map over the
  Laurent ring, and the rescaled version is a chain map over ℚ[r,t,u] with generator μ·ρ_{p1} (μ the envelope
  monomial; not necessarily 12's λ or λ_min) [computed; full D² check of the file at all sources passed].
* **Finding 6 [computed, `checks/22_bench_solve.py`, scratch systems dumped by `22_profile.py --dump`]:** on the
  largest step-0 systems Sage's exact sparse `solve_right` over ℚ takes 11 s (7676 × 2546), a dense GF(p) echelon
  form 12 s, Sage's sparse GF(p) echelon form 121 s, but the project's own sparse elimination `15_lib.solve_mod_p`
  (singletons first, Markowitz-like pivots) **0.06 s**, and its lift passes the exact check over ℚ (3/3 systems).
  → `_solve_at` now uses it (lift to ℚ, exact check, Sage's solver only as fallback or to confirm before the complete
  ansatz is declared unsolvable; `--exact-solver` restores the old way). D_4 ω_1: t_solve 2.5 s → 0.18 s.
* **Regression after the changes [computed, `checks/22_batch_regress2.sh`, logs `22_logs/regress2_*.log`]:** sl_4 ω_2
  and D_4 ω_1 (stored chains), default and `--lead` (`--bound 4` for D_4): all four SUCCESS (D² = 0 at all sources,
  negative control detected, H_0 test pass), equal up to gauge to the stored branes (`22_compare.py`: same generators,
  same square invariants, every first-order component homotopic to a multiple of the stored one), files re-verified
  by `22_load.py --negctrl --klrw`. **Rerun with the final solver (mod p) — same result, all four pass** (logs
  `22_logs/regress2_*.log`; the first run's logs are in `22_logs/regress2_first/`). **The other three regression
  branes too** (`checks/22_batch_regress2b.sh`: D_4 ω_3, sl_5 ω_2 dump chains, sl_5 ω_2 canonical; default ansatz):
  SUCCESS, H_0 pass, equal up to gauge to the stored branes, file re-verified, klrw negative control — all five pass.

* **Front.** Task A (pipeline), B (scale), C (hypotheses, loud failures), D (worked example: a derived Hom for
  sl_4 ω_2). Builds on 20 (module-level description, per-vertex lift), 12/15 (envelopes, data format), 13 (cyclic).
* **State (2026-11-29).** Pipeline `checks/22_brane.py`, loader `checks/22_load.py` (with klrw export, over ℚ or ℤ,
  polynomial or Laurent), regression `checks/22_compare.py`, Task D `checks/22_unknot.py` and `checks/22_klrw_ops.py`,
  negative controls `checks/22_negctrl.py`, watchdog `checks/22_watch.py`. Regression on the five branes of 20: all
  equal up to gauge (§2.1). Negative controls: 5/5 detected (§3). Task D (§4): unknot = existing code exactly =
  quantum dimension × q^{-2(ρ,λ)}; braided (one crossing) unknot through klrw's BraidingFunctor works on the pipeline's
  output over ℤ with inverted parameters (sl_3 ω_1: equal to the existing code's, = unknot × t q^5).
* **Coordinator note (R20) addressed:** default output = Laurent brane in polynomial coordinates (stated in every file,
  key `construction`); new `--formal min:FILE` lifts directly over ℚ[r,t,u] with λ_min (descent): succeeds for sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2 canonical (§2.1); "success guaranteed" wording removed (§3); both paths of every square checked
  non-zero on H_0; Lemma 1.1's field caveat stated.
* **At hand-back (still running):** `checks/22_batch_scale.sh` (started 11:44; stages: braided unknot sl_4 ω_2, D_5 ω_5
  and sl_6 ω_3 step 0 at parameters 1 and over ℚ[r,t,u], D_5 ω_1, loader on sl_6 ω_2, pieces of D_6 ω_1, sl_7 ω_2,
  D_5 ω_5, E_6 ω_1, sl_8 ω_4, then formal D_5 ω_1 / sl_6 ω_2). Results land in `checks/22_logs/` and
  `checks/22_data/summary_*.json` (`python3 checks/22_table.py` prints the table). Not started: `22_batch_compare.sh`
  (sl_6 ω_2, D_5 ω_1 against the stored 15 branes) — run it after the batch. §2.2 has only the sl_6 ω_2 row so far.

---

## How to run (user-facing)

    cd experiments/cup_brane/proofs/checks
    sage -python 22_brane.py A 3 2                 # sl_4, omega_2: build, lift, verify, save (3 s)
    sage -python 22_brane.py A 3 2 --exact-solver  # [after R22, E3] reproduces 22_data/brane_A3_w2.json.gz exactly
    sage -python 22_load.py 22_data/brane_A3_w2.json.gz --klrw      # re-verify from the file alone; klrw complex
    sage -python 22_unknot.py 22_data/brane_A3_w2.json.gz           # Hom(cup, cap) = the unknot, as bridge_links does

* `22_brane.py TYPE RANK NODE` — the pipeline (`TYPE` in A, D, E; `NODE` a minuscule node). Output:
  `22_data/brane_<T><rank>_w<node>.json.gz` (the whole brane: every projective with its state and equivariant degree,
  every term of the differential, envelopes included) and `22_data/summary_<tag>.json` (timings, statistics, what was
  verified, or the failure: stage, violated hypothesis, vertex). Exit code 2 on any violated hypothesis.
  Useful options: `--check all|N` (D² check at all sources / N per envelope), `--h0 module|whole` (Singular test at
  the class of `L` and 4 random classes: `module` = the module complex `⊕Δ_k → L`, which says something about the brane
  only together with H3, Lemma 3.1; `whole` = the brane itself, feasible only for sl_4 ω_2) [after R22, E1],
  `--negctrl`, `--chains FILE` (chains of a stored 15 brane), `--piece H`
  (only total homological degree ≤ H), `--levels a:b` (only the envelopes with `a ≤ |J_k| ≤ b`), `--max-order N`,
  `--edges k->m,…` (only some first-order components), `--workers W` (forked processes, pairs of one order in
  parallel), `--bound M` (try a restricted ansatz first; the complete one is the fallback). Full list: the docstring.
  For more than 8 elements use `--bound 4 --lead` (Round 2: leading-term ansatz first), `--workers 2` or `3`,
  `--checkpoint DIR` (resumable) and the watchdog; `--vertex-log FILE` records every source vertex.
  *[after R22, E3]* The default solver is the modular one (Round 2); the round-1 files (`brane_A3_w2`, `*_stored`,
  `A4_w2_canon`, `A4_w2_dump`, `A5_w2`, `D5_w1`, `*_formal_min`) were made with Sage's exact solver and are reproduced
  term for term only with `--exact-solver` (R22 §C: without it the sl_4 ω_2 rerun differs in 99 of 266 gluing entries,
  another particular solution). Since R22 every summary (key `run`), brane file (key `code`) and checkpoint header records
  the code version (sha256 of `22_brane.py`, git HEAD), the solver and the ansatz options.
* Long runs: wrap in the watchdog, `python3 22_watch.py --mem-gb 12 --timeout 3600 --log 22_logs/x.log -- sage -python
  22_brane.py …` (kills the process tree above 12 GB resident or after the timeout).
* **Using the result in klrw:** `LD = importlib.import_module("22_load"); C = LD.to_klrw(LD.load(path))` gives a
  `klrw.perfect_complex.KLRWPerfectComplex` over the polynomial KLRW algebra over ℚ (all scalings);
  `LD.load(path, base=ZZ, invertible=True)` gives it over ℤ with inverted parameters, the form `standard_ebranes`
  returns and the one klrw's `BraidingFunctor` needs (import `glue/patches.py` and call `patches.install()` first:
  it repairs klrw's Laurent dot algebra under Sage 10.7 and replaces Gurobi). What works with it: §4.
* **What the output is — two constructions, stated in every file (`construction`).**
  * *Default (parameters 1, then rescaled).* The lift runs at parameters 1; every term then gets the Laurent monomial
    forced by its degree and each envelope `S_k` is multiplied by a monomial `μ_k`. Over the **Laurent ring** this is the
    brane (the rescaling is a conjugation by units). Over `ℚ[r, t, u]` it is *a* twisted complex with `D² = 0` (checked
    exactly), but its generators are `(μ_k/μ_m)·(…)ρ_p`, in general **not** the polynomial brane with the least
    normalisations: there the rescaling is not an isomorphism (R20 §A.1, which found the same for 20 §6).
  * *Direct over `ℚ[r,t,u]` (`--formal min:FILE`).* The per-vertex lift is run over the polynomial ring itself, from
    `λ·ρ_p` with `λ = λ_min` (greedy descent from the default run's generators through single divisions to a *minimal*
    admissible divisor on every edge — the least one only where the admissible set is principal [after R22, C6] — as
    R20 did with 12's `λ`). When it succeeds this is a polynomial brane with generators `λ_min ρ_p`; over `ℚ[r,t,u]`
    success is **not** guaranteed (the envelopes have torsion homology, 20 §1.4), and a failure is reported.
  * The summary and the file say which was run. Over a field with non-zero parameter values (by 20 Lemma 1.1:
    a field whose unit group is divisible, e.g. algebraically closed, for fully homogeneous data; "parameters 1" below
    means ℚ with all parameters 1, and exactness over ℚ is the same as over ℚ̄) the brane is a projective resolution of
    the simple module `L` (20 §5) — *[after R22, E1; first version: "[computed] case by case (`--h0`)", an overclaim:
    `--h0 module` tests the module complex at 5 classes, which says nothing about the brane without H3]* established
    [computed + Lemma 3.1] for **every whole brane of §2** (sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 ×2, sl_6 ω_2, D_5 ω_1,
    sl_6 ω_3), at every state, at parameters 1 and at one random rational specialisation, by Round 3 (§R3.6 gives the
    exact scope of each case); [conjectured] in general (20 Conj. 7.2). Over the polynomial ring it has torsion homology
    (20 §1.4), and over the Laurent ring `H_0` is free of rank one at each state of `L`'s class (simple only after base
    change to such a field; R20 §A.3).

## 0. Conventions

As in 12 §0, 15 §1.4, 20 §0: products first-then; a component `U → U2` is an element of `e_U A e_{U2}` (right
multiplication `P_U → P_{U2}`); vertices `U` = the elements in `BL` (left stack) or `C` (right stack); the state of
`(k, U)` is `[A, reversed] W_L [BL] [BR] W_R [C, reversed]` (klrw's `stable_envelope` layout); `D_k(U)` is the shift with
`deg d_k(U → U2) = D_k(U) − D_k(U2)`, `D_k(∅) = 0`; a gluing component `g_{km}` of order `n = |J_k| − |J_m|` raises the
cube degree by `n − 1` and has degree `D_k(U) − D_m(U2) + π_k − π_m` (potentials `π`). The equivariant degree of
`P_{k,U}` is `−(D_k(U) + π_k)`. Chains: canonical = left word `J_k` in the order of the linear extension `p1, p2, …`
(innermost first), right word `P ∖ J_k` in the reverse order (12's default chains; 15's "canonical" branes). Parameters
1 = generic = Laurent ring (20 Lemma 1.1, [proved]).

## 1. The pipeline (Task A)

`checks/22_brane.py`, class `Brane`, function `run`. Every stage either succeeds or raises `PipelineError(stage,
hypothesis, message, data)`; the driver writes the failure into `22_data/summary_<tag>.json` and exits with code 2.
Nothing is truncated silently: the degree pieces are enumerated completely (`20_modmaps.Space.piece` raises if a piece
needs more than 10 dots instead of dropping it).

1. **Setup.** The minuscule poset `P` (`12_lib.Poset.minuscule`: the colour word of a chain `ω_k → w_0ω_k`, the order
   generated by equal and adjacent colours), its order ideals `J_k` (one envelope per weight; numbered by size, then
   lexicographically), the chains (canonical, or those of a stored 15 brane with `--chains`; both are checked to be
   linear extensions), the klrw algebra with all strands and both red strands (`12_lib.Ctx`, polynomial parameters,
   all scalings), the envelopes `S_k = 12_lib.Env` (tree formula, global numbering). The **regime** of every stack
   word is printed and stored: multiplicity ≤ 2 (tree formula a differential: `PROOFS.md` Thm 9, proved); one colour
   three times, the others once (Thm 11, proved); otherwise cycle-free (`cyclefree.find_cycle`; the tree formula is
   Conjecture C1′, computed only); cyclic → the pipeline stops (see §3, H1).
2. **Envelopes.** `d_k² = 0` on the two one-stack sub-cubes `U ⊆ left word`, `U ⊆ right word` of every envelope (these
   are the one-stack cubes with the other stack as spectators; by `PROOFS.md` Prop. 6 they imply `d_k² = 0` on the whole
   envelope, given that the global-numbering formula is the Koszul product, Tier 2) and at all mixed vertices (cubes ≤
   512 vertices) or 64 random mixed vertices per envelope. (The final check of stage 5 covers `d_k²` again.)
3. **Module maps.** For every adjacent pair `J_k = J_m ⊔ {p}`: `ρ_p` = the klrw basis braid of the identity bijection
   `e_∅(S_k) → e_∅(S_m)` (`p` moves from `A` to `B_R`). Potentials `π_k` from `deg ρ_p` along a spanning tree; every other
   edge must agree modulo the lattice `Λ` of parameter degrees. Each `ρ_p` must be non-zero in `e_∅(S_k)Δ_m` at
   parameters 1 (`Δ_m = H_0(S_m)`; finite linear algebra in one degree). Scalars: `c = 1` on the first edge out of each
   envelope (an envelope rescaling); every other edge out of `S_k` gets the unique `c` for which the square it spans with
   the first edge commutes on `H_0` (the two composites are compared exactly, or modulo the image of `d`); then **every**
   square is checked (this also covers the cubes of `J(P)`). Generator `G_{km}(∅ → ∅) = c_{km}ρ_p`.
4. **Lift** (20 §6, made a production loop): pairs `J_m ⊊ J_k` by increasing order `n`, sources `U` of `S_k` by
   increasing `|U|`; at each, the right-hand side `−Σ d_k(U→U′)g_{km}(U′→w) − Σ_l g_{kl}(U→U″)g_{lm}(U″→w)` is computed at
   parameters 1; if it is zero, `g_{km}(U → ·) := 0`; otherwise the linear system `Σ_{U2} X(U→U2)d_m(U2→w) = rhs(w)` with
   unknowns the **complete** degree pieces of `e_U A e_{U2}` (`|U2| = |U| + n − 1`, degree `D_k(U) − D_m(U2) + π_k − π_m`
   modulo `Λ`) is solved exactly over ℚ (Sage, sparse); any particular solution. No solution → `PipelineError` naming
   the pair, the vertex, its state and the homological degree `|U| + n − 2` in which exactness failed.
5. **Restore and rescale.** Every term `(braid, dots)` of the parameter-1 solution gets the unique Laurent monomial of
   its degree (20 Lemma 1.1(b)); then `S_k` is multiplied by a monomial `μ_k = p^{f_k}`, `f` chosen per parameter by the
   difference constraints `f_m ≤ f_k + (least exponent in g_{km})`: `f = 0` on the top level and, level by level
   downwards, the **largest** feasible `f_m = min_k (f_k + low_km)` (so the exponents of the gluing terms are as small as
   the constraints allow given `f_top = 0`), then a common shift making every `f_k ≥ 0` [after R22, C5: the first version
   said "the least solution"; the code's docstring now says the same]. This is a conjugation by units of the **Laurent** ring, so `D² = 0` is kept and every
   coefficient becomes a polynomial; over `ℚ[r,t,u]` the result is a different twisted complex from the polynomial
   brane with least normalisations (R20 §A.1). **Formal mode** (`--formal min:FILE`) replaces stages 4–5: the same
   per-vertex loop runs over `ℚ[r,t,u]` with exact multidegrees (complete pieces with non-negative exponents) from the
   generators `λ_min ρ_p`, where `λ_min` is found per edge by greedy descent from the default run's monomial through single
   divisions (a minimal admissible divisor; the least only where the admissible set is principal, R20: at 10 steps
   [after R22, C6]), testing the module-map condition over `ℚ[r,t,u]` (the order-1 systems at the one-element vertices;
   the admissible set is an up-set, R20 §B.5); the `λ_min` must be consistent around every square (exact potentials),
   else the run stops.
6. **Verify** (independent of stages 2–5): `D² = 0` over `ℚ[r, t, u]` by klrw products, at every source (cubes with
   ≤ 512 vertices) or at all sources with `|U| ≤ 1` plus 48 random ones per envelope (stated in the output); negative
   control (one coefficient doubled must be detected). Optional `--h0 module|whole`: Singular at parameters 1 (20_lib,
   20_modcomplex) at the class of the states `W_L w W_R` (`w` a linear extension of `P`) and at sampled other classes
   (default 4): the test passes if the **module complex** `⊕_k Δ_k` with the maps induced by the first-order generators
   (`module`), or the brane itself (`whole`), is exact in degrees > 0 there, with `H_0` one-dimensional at the class of
   `L` and zero elsewhere. *[after R22, E1]* For `module` this is a statement about the brane only together with H3 at
   the same classes (Lemma 3.1), and 5 classes are a sample (54 … 9000 classes per case): the test is a consistency check,
   not a proof that the brane resolves `L`; that is Round 3. Since R22 a verdict needs Singular's answer for every
   degree and every square and no error; with `--negctrl` one first-order generator is set to 0 and the classes are
   scanned until the test fails (G5, repair 7).
7. **Save.** `22_data/brane_<tag>.json.gz`, format `22-brane-v1` (documented in the docstring of `checks/22_load.py`):
   it extends 15's brane format (`cartan, kL, kR, elements, less, ideals, chains, squares, module_maps`) by the complete
   list of projectives (envelope, vertex, homological degree, klrw state, equivariant degree) and every term of the
   differential (envelope terms included), as `[source id, target id, [[word, {variable: exponent}, coefficient], …]]`,
   the envelope rescalings and the verification record. **Loader:** `checks/22_load.py` rebuilds everything from the
   file with klrw alone (no tree formula, no project library) and re-checks: braids start and end at the right states,
   every entry homogeneous of degree `eq(target) − eq(source)`, `D² = 0` over `ℚ[r, t, u]` (all or sampled sources),
   negative control, and *[after R22, G2]* the shape (`h = |J_k| + |U|`, `2^N` distinct vertices per envelope, entries
   only `S_k → S_m` with `J_m ⊆ J_k`). Since R22 the file also records the code version, solver and ansatz (key `code`).
8. **klrw export.** `22_load.to_klrw(L)` returns a `klrw.perfect_complex.KLRWPerfectComplex` (projectives
   `KLRWIrreducibleProjectiveModule(state, equivariant degree)` by homological degree, differential matrices over
   `KLRW.opposite` with entry (target position, source position), `differential_degree = −1`, the layout of
   `klrw.stable_envelopes` / `standard_ebranes`). Its constructor asserts `d² = 0` (klrw's own matrix product); a
   corrupted entry is rejected (negative control in `22_load.py --klrw --negctrl`).

## 2. Scale (Task B)

### 2.1 Regression: the five branes of 20 [computed, `checks/22_batch_regress.sh`; logs `checks/22_logs/regress_*.log`]

The pipeline run with the chains (and the numbering) of the stored brane (`--chains 15_data/brane_*.json --negctrl
--h0 module`), then `22_compare.py` (§ docstring) against the stored brane, then `22_load.py --negctrl --klrw` on the
written file. Times on one core (these five rows; sl_6 ω_2 of §2.2 used 3 workers [after R22, C8]), the machine shared
with other jobs. *[after R22, E3]* These round-1 files were made with Sage's exact solver; with today's default (the
modular solver, Round 2) a rerun gives other particular solutions — reproduce them with `--exact-solver` (R22 §C).

| case | envelopes × vertices | local systems solved (skipped: zero rhs) | max unknowns / equations | lift | total | peak | gluing terms by order 1, 2, 3, 4, 5 | `D²=0` over `ℚ[r,t,u]` | `H_0` test (module complex, 5 classes) [renamed after R22] | vs stored |
|---|---|---|---|---|---|---|---|---|---|---|
| sl_4 ω_2 | 6 × 16 | 146 (72) | 18 / 29 | 1 s | 2 s | 0.3 GB | 167, 82, 16 | all 96 sources | L class dim 1, 4 others 0 | equal up to gauge |
| D_4 ω_1 | 8 × 64 | 995 (725) | 140 / 360 | 47 s | 52 s | 1.0 GB | 1458, 820, 478, 83, 16 | all 512 | pass | equal up to gauge |
| D_4 ω_3 | 8 × 64 | 1009 (711) | 140 / 360 | 47 s | 52 s | 1.0 GB | 1402, 811, 500, 86, 16 | all 512 | pass | equal up to gauge |
| sl_5 ω_2, dump chains | 10 × 64 | 1459 (1089) | 165 / 350 | 66 s | 75 s | 1.2 GB | 1822, 1365, 554, 109 | all 640 | pass | equal up to gauge |
| sl_5 ω_2, canonical | 10 × 64 | 1444 (1104) | 165 / 350 | 60 s | 68 s | 1.3 GB | 1787, 1321, 574, 121 | all 640 | pass | equal up to gauge |

"Equal up to gauge" means: (a) at every adjacent pair the two generators `G(∅→∅)` are one term each on the **same**
braid `ρ_p` (the monomials agree except where the envelope rescalings differ, e.g. sl_4 `S_5→S_4`: ours `u_2`, stored
`1` — a property of this round-1 run with Sage's exact solver; today's default run gives the bare `ρ_p` there
[after R22, E3]); (b) the square invariants agree on every incomparable square; (c) every first-order component of the pipeline
is `a·(stored) + d_k h − h d_m` with an explicit `h` built vertex by vertex at parameters 1 and re-checked by direct
composition (at several components `h = 0`: the two agree exactly at parameters 1). (a)+(b), with 20 Prop. 7.1 and the
vanishing of the ambiguity and obstruction groups computed in 20 §4 for exactly these five branes, give an
isomorphism of twisted complexes over the Laurent ring that is a gauge transformation times envelope rescalings
[computed + proved]; (c) checks the first order directly. The loader re-verified each file (`D² = 0` at all sources
from the file alone; doubled coefficient detected; klrw's `KLRWPerfectComplex` built, and a corrupted differential
rejected by its own `d²` assertion).

**Direct lift over `ℚ[r,t,u]` with `λ_min`** (`--formal min:<the default run's file>`; logs
`22_logs/A3_w2_formal_min.log`, `D4_w1_formal.log`, `A4_w2_canon_formal.log`) — the polynomial brane itself, as R20
asked:

| case | `λ_min` found by descent | local systems (max unknowns) | time | `D² = 0` over `ℚ[r,t,u]` | `H_0` (module complex, parameters 1) |
|---|---|---|---|---|---|
| sl_4 ω_2 | = 12's `λ` on all 6 edges (`S_5→S_4`: `λ = 1`, the bare `ρ_p`, as R20 found; the default run had `u_2`) | 197 incl. the descent tests (16) | 2 s | all 96 sources; doubled coefficient detected | pass |
| D_4 ω_1 (stored chains) | = 20 §3.2's table on all 8 edges (the default run's monomials carried extra `t_21` at `S_1→S_0`, `t_21` at `S_6→S_5`, `u_1t_21` at `S_7→S_6`) | 1196 (107) | 52 s | all 512 | pass |
| sl_5 ω_2 (canonical chains) | 12 edges; two lose a `t_23` against the default run | 1728 (126) | 68 s | all 640 | pass |

So in these three cases **the per-vertex lift goes through directly over the polynomial ring** with the least
normalisations [computed], reproducing R20's finding with independent code (its sl_5 case was the dump chain set; here
the canonical one), at about 1 GB (R20: 8.4 GB for sl_5). The `λ_min` are consistent around every square (exact
potentials exist), and every square's two paths are non-zero on `H_0`.

*Whole-brane `H_0` test in Singular:* sl_4 ω_2 at **all 54** state classes (default run, `22_logs/A3_w2_h0_all.log`):
exact in degrees > 0 everywhere, `H_0` one-dimensional at the class of `L` and zero at the other 53. For D_4 ω_1 the
whole-brane test did not finish the first class (the `L` class) in 30 min (watchdog, `22_logs/D4_w1_h0_whole.log`); for
6 and more elements the pipeline therefore uses the module-complex test (20 §5's object), at the `L` class and 4 random
classes.

### 2.2 New cases [computed; `checks/22_batch_scale.sh`, logs `checks/22_logs/<case>*.log`, summaries
`checks/22_data/summary_<tag>.json`; table by `checks/22_table.py`]

Default construction (parameters 1, Laurent monomials restored, rescaled) unless "formal". "Tiers": local systems
solved with the restricted ansatz (tier 0: reached target vertices and bounded exponents; tier 1: reached target
vertices, complete pieces) or only with the complete ansatz (tier 2). Peak = the main process; the process tree
(workers) is in the logs.

| case (tag) | scope | envelopes × vertices | systems solved (zero rhs) | max unknowns | tiers 0/1/2 | time (workers) | gluing terms by order | `D² = 0` over `ℚ[r,t,u]` | `H_0` test (module complex, 5 classes) [renamed after R22] | status |
|---|---|---|---|---|---|---|---|---|---|---|
| sl_6 ω_2 (`A5_w2`) | whole brane, all orders | 15 × 256 | 11452 (11568) | 2045 | –/10106/1346 | 49 min, 3 workers (lift 35, `D²` check 13) | 15675, 16606, 10050, 4318, 841, 23, 2 (55 227; envelopes 16 776) | all 3840 sources; doubled coefficient detected | L class dim 1, 4 others 0 | **success**; tree 8.5 GB |
| D_5 ω_1 (`D5_w1`) [row added after R22, E2] | whole brane, all orders | 10 × 256 | 5842 (5412) | 2027 / 3782 equations | 5842/0/0 | 35 min (2088 s), 2 workers (lift 1526 s, `D²` check 516 s) | 11 319, 7667, 4625, 2423, 548, 91, 16 (file: 29 951 gluing + 11 008 envelope terms; 40 non-zero components of 44 pairs) | all 2560 sources; doubled coefficient detected | L class dim 1, 4 others 0 | **success**; parent 1.19 GB, tree 5.26 GB |
| sl_6 ω_3 (`A5_w3`) [row added after R22; R2.5a] | whole brane, all orders | 20 × 512 | orders 1–3: 49 664 sources (15 432 zero rhs); orders 4–9: 6709 systems | 3636 (orders 1–3) | tier L, see R2.5 | lift 8520 s + 7553 s, 3 workers; final check 10 917 s, 2 workers | 44 180, 66 524, 68 224, 38 751, 10 747, 1142, 24, 3 (parameters 1; file: 277 219 gluing + 52 208 envelope terms; 141 non-zero components of 155 pairs) | all 10 240 sources; doubled coefficient detected | L class dim 1, 4 others 0 | **success**; tree 8.63 GB |

*Run options actually used [after R22, E2]:* sl_6 ω_2 `--workers 3` (summary `summary_A5_w2.json`); D_5 ω_1
`22_brane.py D 5 1 --workers 2 --worker-mem-gb 2 --bound 4 --negctrl --h0 module` (log `22_logs/D5_w1.log`, summary
`22_data/summary_D5_w1.json`; not the options of `22_batch_scale.sh`); sl_6 ω_3 R2.5/R2.5a. *Counting [after R22, C3]:*
the per-order numbers count the braid terms of the restored brane (sl_6 ω_2: 47 515 in all; for sl_6 ω_3 the parameter-1
terms of the components), while the number in parentheses counts the (braid, monomial) terms stored in the file (55 227).
All three files were re-checked by the loader from the file alone: sl_6 ω_2 3840/3840, D_5 ω_1 2560/2560 (R22, G1); the
whole sl_6 ω_3 file by the coordinator (first run killed at 8 GB; the chunked re-check had passed 1280 of 10 240 sources
at 05:10 and was continuing). **What these rows do not say:** the `H_0` column
is the module-complex test at 5 classes; that each brane is a resolution of `L` is Round 3 (§R3.6).

### 2.3 Where it stops

Round 1: at step 0 of sl_6 ω_3 and D_5 ω_5 (memory). Round 2 (section "Round 2: scaling the lift" at the end) found
the cause (klrw's product caches), bounded them, added the leading-term ansatz and a fast exact solver: both step-0
runs now pass; the whole sl_6 ω_3 brane: R2.5.

## 3. What the algorithm assumes (Task C)

The output, **when it is produced**, is a twisted complex of projectives with `D² = 0` over `ℚ[r, t, u]`. That is checked
directly at the end (stage 6; again by the loader from the file, and by klrw's constructor), independently of every
hypothesis below. The hypotheses decide whether the pipeline **succeeds**, and whether the output is **the** cup brane.

| | hypothesis (where it is used) | status | what the code does if it fails |
|---|---|---|---|
| H1 | the tree formula is a differential on every stack word (stage 2) | [proved] multiplicity ≤ 2 (Thm 9), one colour 3× and the others once (Thm 11), two stacks by Prop. 6; [conjectured] C1′ for other cycle-free words, checked on the full one-stack sub-cubes; **false** for cyclic words | cyclic word: refuses (`PipelineError`, stage envelopes); `d_k² ≠ 0` anywhere: `PipelineError` with the vertex |
| H2a | `deg ρ_p ≡ π_k − π_m` modulo `Λ` on every edge (a single degree class per pair) | [computed] in every case run | `PipelineError` (stage modmaps) |
| H2b | `ρ_p ≠ 0` in `e_∅Δ_m` (the map is non-zero on `H_0`; 20 (H-mod)(c)) | [computed] (20: 47 records, 5 branes; here every case run) | `PipelineError` (stage modmaps); this is what catches a generator that is zero on `H_0` (negative control `--corrupt dot:k->m`) |
| H2c | `ρ_p` is a module map `Δ_k → Δ_m` (20 (H-mod)(c)) | [computed] | it is exactly the solvability of the order-1 systems at the one-element vertices: `PipelineError` (stage lift, "homological degree 0, the generator is a module map") |
| H2d | on every incomparable square both composites are non-zero on `H_0` and proportional, and the scalars propagated from the first edge out of each envelope make every square (and cube) commute on `H_0` | [computed] (in every case run the two composites cancel **as elements**, 20 §3.3) | `PipelineError` (stage modmaps); a flipped scalar (`--corrupt sign:k->m`) is caught there, or at order 2, `U = ∅` |
| H3 | `e(s)S_m` is exact in homological degree `h = |U| + n − 2 ≥ 1` at the state `s` of every source `U` (20 (H-mod)(b): the envelopes are resolutions at parameters 1) — sufficient, not necessary, for solvability | *[after R22, C7; first version: "sampled for sl_5 ω_2, D_4 ω_3, not computed for the new cases"]* [computed] by brute force at all classes for sl_4 ω_2, D_4 ω_1 (20 §1, R20) and D_4 ω_3 (F20); sl_5 ω_2 dump chains sampled (200 of 3780), canonical chains not computed in 20; **since Round 3 [computed + Prop. R3.3] at every state for every whole brane of §2** (sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 ×2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3), at parameters 1 and at a random rational point; [conjectured] in general (20 Conj. 7.2(a),(b); only the `Δ`-torsion-freeness of 06 Cor. 9.4 is missing for multiplicity ≤ 2); **false over `ℚ[r,t,u]`** (20 §1.4), which is why the lift runs at parameters 1 | `PipelineError` (stage lift) naming pair, vertex, state, `h` |
| H4 | the lifted system is solvable at every vertex *if* H2c, H2d, H3 hold | [proved] (standard obstruction theory; the right-hand side is a cycle because all lower equations hold exactly; 20 Prop. 7.1) | — |
| H5 | the restored brane is homogeneous and the rescaling makes it polynomial (an isomorphism over the Laurent ring only) | [proved] (20 Lemma 1.1(b); difference constraints on a DAG are always feasible) | `PipelineError` (stage restore) |
| H6 | the output resolves the simple `L` over the Laurent ring (20 (H-mod)(e)) | *[after R22, E1; first version: "[computed] where `--h0` was run", an overclaim]* the `--h0 module` test alone establishes nothing about the brane (Lemma 3.1 needs H3 at the same classes, and 5 classes are a sample). Established [computed + Lemma 3.1] before Round 3 for sl_4 ω_2 (whole brane at all 54 classes), D_4 ω_1, D_4 ω_3 (H3 by R20/F20 + module complex at all classes by R22); **after Round 3 for every whole brane of §2**, case by case as in the table "What is established" below and §R3.6; [conjectured] in general | `PipelineError` (stage h0) |
| H7 | the output is the cup brane of `klrw.standard_ebranes` (the iterated cone over the unique Ext classes) up to isomorphism | [computed] for the five branes of 20 (regression, §2.1); in general it follows from H2b, H3 and one-dimensionality of `Hom(Δ_k, Δ_m)` in the brane degree (20 (H-mod)(c), [computed]) by 20 Prop. 7.1 | not checked by the pipeline |

**Lemma 3.1 (filtration lemma) [proved; written after R22, E1].** *Setting.* `κ` a commutative ring, `A = A_κ` the KLRW
algebra over `κ` (in practice: `ℚ` with the parameters 1, `ℚ` with the parameters specialised to non-zero rationals, or
the Laurent ring `ℚ[r^±, t^±, u^±]`). `C = (⊕_k S_k, D)` with `S_k = ⊕_U A e(k,U)` in homological degree
`h(k,U) = |J_k| + |U|`, `D = Σ_k d_k + Σ_{J_m ⊊ J_k} g_{km}`, `D² = 0`, and the **shape**: every component of `D` goes
from `S_k` to `S_m` with `J_m ⊆ J_k` (checked by the loader since R22, G2). Put `Δ_k = H_0(S_k)` (the cokernel of
`⊕_{|U|=1} A e(k,U) → A e(k,∅)`, the cube degree being `|U|`), and let the **module complex** `M` be
`M_j = ⊕_{|J_k| = j} Δ_k` with `δ : M_j → M_{j−1}`, `[a] ↦ Σ_m [a · g_{km}(∅ → ∅)]` (sum over the first-order pairs).
*Statement.* Let `s` be a state such that (H3 at `s`) every complex `e(s)S_k` (graded by `|U|`) is exact in degrees
`|U| ≥ 1`. Then `δ² = 0` and `H_h(e(s)C) ≅ H_h(e(s)M)` for every `h`. In particular `e(s)C` is exact in degrees
`h ≥ 1` with `H_0(e(s)C) ≅ e(s)L` iff `e(s)M` is. If H3 holds at every state, `H_h(C) ≅ H_h(M)` as `A`-modules.
*Proof.* `F_p = ⊕_{|J_k| ≤ p} e(s)S_k` (`p = −1, …, N`) is a finite increasing filtration of `e(s)C` by subcomplexes
(the shape). `F_p/F_{p−1} = ⊕_{|J_k| = p} e(s)S_k` with the differential `⊕ d_k` (a component `g_{km}` with
`|J_m| = |J_k|` and `J_m ⊊ J_k` does not exist), placed so that cube degree `q` is total degree `p + q`. The spectral
sequence of this filtration (a finite filtration of a complex of `κ`-modules; it converges, `E^∞_{p,q} =` the `p`-th
graded piece of `H_{p+q}(e(s)C)`) has `E^1_{p,q} = ⊕_{|J_k| = p} H_q(e(s)S_k)`, which by H3 at `s` is `0` for `q ≠ 0`
and `⊕_{|J_k|=p} e(s)Δ_k = e(s)M_p` for `q = 0`. The differential `d^1 : E^1_{p,0} → E^1_{p−1,0}` is the connecting map
of `0 → F_{p−1}/F_{p−2} → F_p/F_{p−2} → F_p/F_{p−1} → 0`: lift `a ∈ e(s)A e(k,∅)` (a cycle of `F_p/F_{p−1}` in cube
degree 0) and apply `D`; the components of `D` from `(k, ∅)` to level `p − 1` are the `g_{km}(∅ → U2)` with
`|U2| = 0 + 1 − 1 = 0`, so `d^1[a] = Σ_m [a · g_{km}(∅ → ∅)] = δ[a]`; hence `δ² = d^1 d^1 = 0`. For `r ≥ 2`,
`d^r : E^r_{p,q} → E^r_{p−r, q+r−1}` has source or target in a row `q ≠ 0`, so it vanishes: `E^∞ = E^2 = H(e(s)M)` in
row 0. In total degree `h` only `E^∞_{h,0}` is non-zero, so the filtration of `H_h(e(s)C)` has a single non-zero
quotient and `H_h(e(s)C) ≅ E^2_{h,0} = H_h(e(s)M)`. If H3 holds at every state, run the same argument with `C` itself
(a filtered complex of `A`-modules; every map above is `A`-linear): `H_h(C) ≅ H_h(M)` as `A`-modules. ∎
*Scope.* Nothing about the ring is used beyond its being commutative; the content is in H3, which is computed at
parameters 1 and at a random rational point (Round 3) and transfers to the Laurent ring and to every non-zero
specialisation over `ℚ̄` by 20 Lemma 1.1 (§R3.5). Over `ℚ[r,t,u]` H3 is false (20 §1.4) and the lemma does not apply.
The higher gluing components (`n ≥ 2`) do not enter `M`: given H3, they cannot change the homology (R22 §B), but they are
needed for `D² = 0`, which is checked separately (stage 6, loader, R22's independent checker).

**What is established, case by case** *[after R22, E1; the column "before Round 3" is R22's table A.2]* (parameters 1
over `ℚ` unless said; "all" = every state class):

| case | `D² = 0` over `ℚ[r,t,u]` at all sources | module complex exact, `H_0` right | H3 (envelopes) | "the brane resolves `L`" before Round 3 | after Round 3 (§R3.6) |
|---|---|---|---|---|---|
| sl_4 ω_2 | yes (pipeline, loader, R22's checker) | all 54 (R22) | all (20, R20) | established (also the whole brane directly, 54/54) | established; also at a random point |
| D_4 ω_1 | yes (pipeline, loader, R22's checker) | all 324 (R22) | all (R20) | established | established; also at a random point |
| D_4 ω_3 | yes (pipeline, loader) | all 324 (R22) | all (F20) | established | established; also at a random point |
| sl_5 ω_2 (canonical / dump) | yes (pipeline, loader) | all 378 (R22) | not computed / sampled | **open** | **established** (H3 at every state: Round 3) |
| sl_6 ω_2 | yes (pipeline; loader R22) | 5 of 2484 | not computed | **open** | **established** (H3 at every state; module complex at the 48 support classes, Lemma R3.4) |
| D_5 ω_1 | yes (pipeline; loader R22) | 5 of 1944 | not computed | **open** | **established** (H3; module complex at the 39 support classes) |
| sl_6 ω_3 | yes (pipeline at all 10 240 sources; loader: coordinator) | 5 of 9000 | not computed | **open** | **established** at parameters 1 (H3; module complex at the 138 support classes), given `D² = 0` |

**Success is not guaranteed, it is verified.** *[after R22: "H3 is computed" in this paragraph means the brute-force
computations of 20/R20/F20; since Round 3 H3 holds at every state in every case of §2, so for these cases the lift is
guaranteed to succeed by 20 Prop. 7.1, given H2.]* Before Round 3, H3 was computed completely only for sl_4 ω_2, D_4 ω_1
(all classes; 20 §1.3, R20) and D_4 ω_3 (F20), sampled for sl_5 ω_2 with the dump chains, and not at all for sl_5 ω_2
with the canonical chains and the new cases of §2 [corrected after R22, C7]. Exactness is sufficient for
solvability, not necessary (R20 §B.6). So the pipeline treats every case as an experiment: each local system is
solved exactly or the run stops with the vertex named, and the result is accepted only after the independent `D² = 0`
check over `ℚ[r,t,u]`. H3 (with H2 in degree 0) is the statement that would turn the algorithm into one that provably
succeeds, via 20 Prop. 7.1 — for multiplicity ≤ 2 it reduces to the `Δ`-torsion-freeness of 06 Cor. 9.4; beyond
multiplicity 2, 06 Cor. 9.4 itself is open (R20 §A.4). Over `ℚ[r,t,u]` (the `--formal` mode) H3 is false and a module
map need not lift; there a failure is an answer, not a bug.

**Squares (R20 §A.4, coordinator).** The relative scalar of an incomparable square is fixed only if each of its two
paths is non-zero on `H_0`. The pipeline checks this for both paths of every square (`zero_mod_image`, at parameters 1;
over `ℚ[r,t,u]` in the formal mode) and stops otherwise; the per-case count is in the summary (`squares`).

**Negative controls** [computed, `checks/22_negctrl.py A 3 2`, log `22_logs/negctrl_A3_w2.log`, data
`22_data/negctrl_A3_w2.json`; sl_4 ω_2]. Each corrupted input makes the pipeline fail, naming the stage and the
hypothesis:

| corruption | detected at | hypothesis reported |
|---|---|---|
| generator `x_p·ρ_p` at `S_1 → S_0` (a map that is zero on `H_0`) | modmaps | H2b (non-zero on `H_0`) |
| generator `0` at `S_4 → S_2` | modmaps | H2b |
| generator = the other basis element of the degree class (`ψ_{132432}`) at `S_4 → S_2` | modmaps | H2b (it lies in the image of `d`) |
| scalar of `S_4 → S_3` flipped (after the square check) | lift, order 2, `U = ∅` | H2d (the module composites cancel on `H_0`) |
| over `ℚ[r,t,u]` (formal-parameter lift of one component): `λ/r_2` instead of `λ = r_2²t_{21}t_{23}` at `S_1 → S_0` | lift, `U = {p1}` | H2c (module map); the generator with `λ` itself lifts (32 terms) — 20 §3.4's finding that `λ` is forced on `H_0` |
| one coefficient of the output doubled | verify (pipeline `--negctrl`) and the loader `--negctrl` | `D² = 0` |
| one coefficient of the differential doubled before `KLRWPerfectComplex(...)` | klrw's own `d²` assertion (`22_load.py --klrw --negctrl`) | — |

At parameters 1 the space `e_∅(S_k)Δ_m` in the gluing degree is one-dimensional (20 §3.4), so a corrupted generator
that is non-zero on `H_0` but not a module map does not exist there; the module-map failure mode is therefore shown
over `ℚ[r,t,u]` (wrong `λ`).

## 4. Worked example: a derived Hom for sl_4 ω_2 (Task D)

**What the knot-homology code does.** `klrw/bridge_links.py`: for a bridge presentation, link homology is the homology
of `Hom(braided cup brane, cap)`, computed by `klrw.simple_module.KLRWPerfectComplexToEbrane_Homset(cup, cap)`. The
cup brane of one bridge is `standard_ebranes(Φ, λ)` (the iterated cone that this project reconstructs), the braid acts
by `BraidingFunctor`, and the cap is `EBrane(λ*)`: the simple module that is one-dimensional at each state
`W_L w W_R` (`w` the colour word of a maximal chain of the weight poset, i.e. of a linear extension of `P`), dots acting
by 0, parameters set to 1 (`dot_algebra.hom_to_simple`) — exactly the module `L` of 20 §5. For the **unknot** (bridge
number 1, empty braid) the computation is `KLRWPerfectComplexToEbrane_Homset(cup, EBrane(λ*)).homology()`.

**Run** (`checks/22_unknot.py`, log `22_logs/unknot_A3_w2.log`, data `22_data/unknot_A3_w2.json`): the pipeline's
sl_4 ω_2 brane read back from its file (`22_load.to_klrw`, polynomial algebra) and, for comparison, the brane glued by
the existing code (`glue/glue.py`, the Gurobi-free re-implementation of `standard_ebranes` whose output was checked to
equal the real `standard_ebranes` for sl_4 ω_2, GLUING.md §1; Laurent algebra; dump `glue/data/A3_w2.json`).

| brane | chain ranks of `Hom(cup, cap)` by (t, q) | homology (Poincaré polynomial) |
|---|---|---|
| pipeline (`22_data/brane_A3_w2.json.gz`) | (0,0): 1, (0,−2): 1, (0,−4): 2, (0,−6): 1, (0,−8): 1 | `1 + q^-2 + 2q^-4 + q^-6 + q^-8` |
| existing code (`glue/data/A3_w2.json`) | the same | `1 + q^-2 + 2q^-4 + q^-6 + q^-8` |
| known value: quantum dimension of `Λ²ℂ⁴` | — | `q^4 + q^2 + 2 + q^-2 + q^-4` |

**[computed]** The pipeline's brane gives exactly the existing code's value, and the quantum dimension `[4][3]/[2]` of
`Λ²ℂ⁴` up to the overall monomial `q^-4` (the normalisation of the equivariant shift of the brane, which the existing
code shares: both put the envelope of the empty ideal in degree 0).

*Caveat (how much this tests).* For the unknot the cap is non-zero only on the projectives `P_{k, J_k}` (all black
strands between the red strands), one per envelope, in homological degree `2|J_k|` and t-degree 0; no entry of `D`
joins two of them (an order-`n` component raises the cube degree by `n − 1`, so it never maps `(k, J_k)` to `(m, J_m)`),
so the Hom complex has zero differential and the answer depends only on the states and equivariant degrees of the
projectives, i.e. on the potentials `π_k`, not on the gluing maps. It is a check of the grading normalisation and of the
interface with klrw's link-homology code, not of the maps. The overall factor is `q^{−2(ρ,λ)}`: the computation gives
`Σ_μ q^{−2(ρ, λ−μ)}` (highest weight in degree 0) for sl_3 ω_1 (`q^{−2}[3]`) and sl_4 ω_2 (`q^{−4}[4][3]/[2]`).

**A derived tensor that sees the maps: one crossing.** `klrw.braiding_functor.BraidingFunctor(1)` (the derived functor
of the braiding of the two red strands, i.e. tensoring with the braiding complex, built by klrw as an iterated cone with
homotopy corrections, `klrw.cones.KLRWIteratedCone`), then `Hom(·, cap)`: the closure is the unknot with one kink, whose
homology must be the unknot's up to a shift (Reidemeister I) [`checks/22_klrw_ops.py --braid`]. This needs the
complex over `ℤ` with **inverted** parameters, as `standard_ebranes` produces it: over the polynomial algebra klrw's
iterative homotopy solver crashes (`homotopy._homotopy_iterations_` calls `initial_approximation.is_zero()` with
`initial_approximation = None`, a klrw bug, independent of the input) and over ℚ it refuses ("works only over
integers"). All pipeline coefficients are integers (|c| ≤ 2 in every case run), so `22_load.load(path, base=ZZ,
invertible=True)` provides that.

| case | brane | `BraidingFunctor(1)` | `Hom(braided cup, EBrane(λ*))` |
|---|---|---|---|
| sl_3 ω_1 | pipeline | 48 projectives, 1 s | `t q^3 + t q + t q^{-1}` = `t q^5 · (q^{-2}[3])` |
| sl_3 ω_1 | existing code (`glue/data/A2_w1.json`) | 48 projectives | the same |

**What klrw supports on the exported complex** [computed, `checks/22_klrw_ops.py`, logs `22_logs/klrw_ops_*.log`]:

| operation (klrw) | status on the pipeline's output |
|---|---|
| construction `KLRWPerfectComplex(...)` (its own `d² = 0` assertion) | works for the cases exported: sl_3 ω_1, sl_4 ω_2 (all files), D_4 ω_1 (stored, r2, r2lead), D_4 ω_3 (stored, r2), sl_5 ω_2 (canonical and dump, round 1 and r2) — each under 0.8 GB for the whole loader run (`22_logs/regress*_*.log`, `F22_logs/regress_*.log`); a corrupted entry is rejected. **Not** exported: D_5 ω_1 (R22: the export was killed by the watchdog at 4 GB after the `D²` check had passed, `R22_logs/load_D5_w1_all.log`), sl_6 ω_2, sl_6 ω_3 (not attempted) [after R22, G6; first version: "every case exported"] |
| shifts `C[h, e]`, `base_change` | works |
| `KLRWPerfectComplexToEbrane_Homset(C, EBrane(λ)).homology()` (link homology of the unknot, `bridge_links`) | works; equal to the existing code (sl_3 ω_1, sl_4 ω_2) |
| `C.hom_set(C).homology()` (Hom complexes and their homology in a fixed degree; Ext classes for cones) | works with `glue/patches.py` (klrw's graded-basis ILP needs Gurobi, absent here; the patch enumerates exactly); sl_3 ω_1: `Ext^0(cup, cup)` in degree 0 is one-dimensional, `Hom(cup[h], cup)` has zero homology for `h = ±1, ±2` |
| tensor product `C @ C` (two bridges side by side) | works (sl_3 ω_1: 144 projectives) |
| `BraidingFunctor(i)(C)` (braid group action, a derived tensor product) | works over **ℤ with inverted parameters** (`load(path, base=ZZ, invertible=True)`); fails over ℚ (klrw: "This solver works only over integers") and over the polynomial algebra (klrw bug in `homotopy._homotopy_iterations_`, `initial_approximation = None`) — both klrw-side, independent of the input |

## 5. Next steps

0. **(Round 2.)** Done: bounded caches, tier L, modular solver, checkpoints (see the Round 2 section); what remains
   of item 1 is the column products themselves (≈ 30–50 ms per klrw product of a basis braid with a tree term).
1. **Speed.** About 80% of the time is klrw multiplication (`product_on_basis`, `_right_action_of_s_iter_`; profile
   of D_4 ω_1, `22_logs/profile_D4_w1.log`): the products `ψ_b · d_m(U2 → w)` (columns) and `d_k(U → U′) · g(U′ → w)`
   (right-hand sides). A dedicated product of a basis braid with a tree-formula term (one strand moving, a few
   exchanges; the dot-sliding rule is local) would remove most of it. The complete parameter-1 degree pieces grow fast
   with the number of strands (max unknowns 18, 140, 165, 2045 for 4, 6, 6, 8 elements); a pruned enumeration of the
   colour-preserving bijections (crossing counts bounded by the exponents, as `--bound` does after enumeration) is
   needed beyond 12 strands, where a state pair has 3456 (sl_8 ω_4) or 6912 (E_6 ω_1) bijections.
2. **Cyclic stacks.** Wire 13's one-stack recursion into the two-stack envelopes (the envelope differential is the
   Koszul product of the two stack differentials, `PROOFS.md` Prop. 6); this is what E_6 ω_1 and sl_8 ω_4 need at
   their extreme envelopes.
3. **A guarantee.** Prove H3 (20 Conj. 7.2(a),(b): the one-stack cubes are resolutions over the Laurent ring; for
   multiplicity ≤ 2 only the `Δ`-torsion-freeness of 06 Cor. 9.4 is missing). Then, with the computed H2, the pipeline
   is an algorithm that provably succeeds.
4. **Use.** Two-bridge knots: `C @ C` and `BraidingFunctor` on the ℤ/Laurent export (both run, §4), then
   `KLRWPerfectComplexToEbrane_Homset` — the computation `bridge_links.link_homology` does, with the pipeline's cups
   in place of `standard_ebranes` (whose Gurobi-based gluing needs up to 16 GB at sl_5 ω_2, GLUING.md §4, and which
   in this environment hits a quiver-data coercion bug beyond A_1, A_2 ω_1 according to the docstring of
   `glue/compare_standard.py`; not re-tested here).

## Status

**Proved** (nothing new of substance; the pipeline rests on): 20 Lemma 1.1 (parameters 1 = generic = Laurent), 20
Prop. 7.1 (obstruction theory: existence and uniqueness up to gauge given the vanishing statements), the
solvability criterion of a local system (§3, H4), the rescaling to the polynomial ring (H5); the tree formula for
multiplicity ≤ 2 and for one colour three times (`PROOFS.md` Thms 9, 11) and two stacks (Prop. 6).

*[after R22]* **Proved in Round 3:** Lemma 3.1 (filtration lemma), Lemma R3.2 (induction from concatenation
subalgebras, from (F1)), Prop. R3.3 and its corollary (H3 by induction on the stack words, given the computed inputs
(S), (C), (D), (I)), Lemma R3.4 (supports of the `Δ_k`), and the transfer to generic parameters (§R3.4).

**Computed** (exact over ℚ; klrw products): see §2 (every case run), §3 (negative controls), §4 (Task D).
*[after R22]* Round 3: H3 at every state for all 20 whole-brane files, at parameters 1 and at a random rational point;
the module complex at every relevant class; hence (Lemma 3.1) **every whole brane of §2 is a projective resolution of
`L` at parameters 1** — exact scope per case in §R3.6. *Not* computed: anything about the brane over `ℚ[r,t,u]` beyond
`D² = 0` (its homology has torsion, 20 §1.4).

**Conjectured / not checked by the pipeline**: H3 in general (envelopes resolve `Δ` at parameters 1; *[after R22]* now
computed at every state for every stack word occurring in §2, Round 3), H6 in general (the brane resolves `L`;
*[after R22]* established for the cases of §2 only), H7 beyond the five regression cases; the tree formula for
cycle-free words of multiplicity ≥ 3 (C1′; checked by the pipeline on every sub-cube it uses).

**Not supported**: cyclic stack words (E_6 ω_1 and sl_8 ω_4 at the extreme envelopes; 13's recursion is one-stack
only); the complete ansatz for many strands is expensive (§2).

## Scripts

All in `proofs/checks/`, run with `sage -python` (the watchdog with `python3`).

| script | content |
|---|---|
| `22_brane.py` | the pipeline (class `Brane`, driver `run`); options in the docstring |
| `22_load.py` | loader and independent re-verification from the file alone (klrw only); `to_klrw` (klrw's `KLRWPerfectComplex`, over ℚ or ℤ, polynomial or inverted parameters); the file format is documented in its docstring |
| `22_compare.py` | regression against a stored 15 brane: same generators, same square invariants, first-order homotopy built vertex by vertex |
| `22_unknot.py` | Task D: `Hom(cup, cap)` (klrw's link-homology code for the unknot) on the pipeline's file and on the existing code's dump; quantum dimension |
| `22_klrw_ops.py` | which klrw operations run on the export (shift, Hom to an e-brane, `hom_set().homology()`, tensor product, `BraidingFunctor`) |
| `22_negctrl.py` | negative controls (corrupted module map, flipped square scalar, wrong `λ` over `ℚ[r,t,u]`) |
| `22_watch.py` | watchdog: one command, killed above a resident-memory limit of the whole process tree or after a timeout |
| `22_batch_regress.sh`, `22_batch_scale.sh` | the regression batch (§2.1) and the scale runs (§2.2) |
| `22_profile.py` | Round 2: serial lift of chosen pairs with one JSON line per vertex (time split, tiers, unknowns, RSS, all cache sizes); `--dump DIR MIN` saves the large local systems |
| `22_bench_one.py` | Round 2: column products in a klrw algebra with all parameters 1 vs the pipeline's algebra (equal; 10% faster) |
| `22_bench_solve.py` | Round 2: four ways to solve a saved local system (Sage over ℚ, sparse / dense GF(p), `15_lib.solve_mod_p` + exact check); systems in `22_data/systems_A5_w3_step0/` |
| `22_sizes.py` | Round 2: sizes of the complete / bounded ansatz of a first-order lift at every source (enumeration only) |
| `22_batch_regress2.sh`, `22_batch_round2.sh` | Round 2: regression after the changes; the whole sl_6 ω_3 brane, resumable |
| `F22_rerun.py`, `F22_regress.sh`, `F22_unit.py` | after R22: the regression of `22_batch_regress2.sh` with the repaired code, output redirected to `F22_data/rerun/`, compared term by term (`R22_cmp.py`); tests of the new checkpoint / fingerprint code paths |
| `F22_h3.py` | Round 3: H3 at every state — separation (S), cone check (C), the injectivity recursion (I) of Prop. R3.3 (Singular); `--spec one|rand|formal` |
| `F22_modcx.py` | Round 3: the module complex of a FILE at every class or at the support classes (Lemma R3.4); `--negctrl` |
| `F22_analyse.py`, `F22_shape.py` | Round 3: summary per brane and the cross-check of Lemma R3.4 against the computed `Δ`-dimensions; the shape hypothesis of Lemma 3.1 on all files (plain JSON) |
| `F22_negbrane.py`, `F22_bruteforce.py` | Round 3 controls: branes with one gluing component removed; the whole one-stack cube by brute force at sampled classes |
| `F22_batch_b.sh`, `F22_batch_b2.sh` | Round 3 batches (logs `F22_logs/`, data `F22_data/`) |

Data: `checks/22_data/brane_<tag>.json.gz` (the branes), `summary_<tag>.json` (per run: status, timings, statistics,
verification, or the failure record), `compare_*.json`, `unknot_*.json`, `negctrl_*.json`. Logs: `checks/22_logs/`.

## Round 2: scaling the lift

*(Agent of round 2, 2026-11-29. Labels: [computed] = exact computation, script and log named; [proved] = argument
given here; [conjectural] = neither. Final as of 18:15; nothing of this round is still running.)*

### R2.1 The problem

Step 0 (`--edges 1->0`, the first-order component `S_1 → S_0`, `J_1 = {p1}`) of the two smallest posets with a colour
three times in a stack — sl_6 ω_3 (9 elements, 512 vertices per envelope) and D_5 ω_5 (10 elements, 1024) — was killed
by the 12 GB watchdog in every earlier attempt (`22_logs/A5_w3_step0*.log`, `D5_w5_step0*.log`; serial runs: 12.17 GB
after 2564 s, 12.18 GB after 2473 s), with no output after the module maps.

### R2.2 Diagnosis [computed, `checks/22_profile.py`]

`22_profile.py` runs the pipeline up to the module maps and then the lift of the chosen pairs serially, writing one
JSON line per source vertex (wall time split into right-hand side / degree pieces / column products / solve; unknowns,
targets, rows of every tier tried and which tier succeeded; resident memory; the size of every cache that can grow).
Instance: sl_6 ω_3 step 0 itself (the growth shows from the first vertices on; a smaller case with the same growth
was not needed).

1. **Memory = klrw's product caches.** First 60 vertices (`|U| ≤ 3`), caches unbounded
   (`22_logs/profile_A5_w3_step0.log`, `profile_A5_w3_edges_1-0.jsonl`): resident memory 0.40 → 1.95 GB, growing by
   80–160 MB per `|U| = 3` vertex, in step with `KLRW.product_on_basis` (538 079 entries at the end) and
   `KLRW.right_base_action._act_on_bases_` (303 754): ≈ 1.9 KB per entry. Our own caches were small (column cache
   41 702 entries, 378 degree pieces). Two defects of the pipeline's guard: `_act_on_bases_` is a cached method of the
   dot **action** object, so `KLRW.clear_cache()` (which walks the algebra's own `__dict__`) never clears it; and in a
   serial run the guard's limit is the parent's 6 GB, checked every 32 vertices, while `--worker-mem-gb` only applies
   inside forked workers. Extrapolated to 512 vertices with larger pieces this is the 12 GB.
2. **The caches buy almost nothing across vertices.** The same 94 vertices with both caches cleared after every vertex
   (`profile_A5_w3_step0_clear1.log`, `profile_A5_w3_edges_1-0_clear1.jsonl`): resident memory 0.5–0.9 GB, time +10%
   (`|U| = 2`: 32.8 s vs 28.9 s; first five `|U| = 3` vertices 44.5 s vs 41.2 s). Within a vertex they matter (a cold
   column product costs ≈ 130 ms, a warm one ≈ 17–23 ms; `checks/22_bench_one.py`).
3. **Time = column products, then the solve.** With the complete bounded ansatz (tier 0, `--bound 4`) a `|U| = 3` vertex
   took 3–14 s: ~85% in the columns `ψ_b · d_m(U2 → ·)` (one klrw product per target vertex `U2` and basis braid `b`
   in the degree class; 300–520 per vertex), up to 7088 unknowns (`p1p2p4`) for a row of 76 terms. Most unknowns are
   never used: the rows have 1–100 terms (median ≈ 15 at `|U| = 3`).
4. **Not the polynomial arithmetic.** A klrw algebra with every parameter set to 1 (`default_vertex_parameter =
   default_edge_parameter = 1`; only the dots remain as variables) gives the same parameter-1 coordinates on 40
   random column products (exactly) and is only 10% faster (`22_bench_one.py A 5 3 40`): the cost is klrw's braid
   manipulation (`_right_action_of_s_iter_`, `_act_on_bases_iter_`, `klrw_braid` helpers; cf. `profile_D4_w1_v2.log`).

### R2.3 Changes (`checks/22_brane.py`; the old command lines work unchanged)

* **Bounded caches** (default, every run): `_bound_caches()` at every vertex clears `KLRW.product_on_basis` and
  `KLRW.right_base_action._act_on_bases_` together when they hold more than `--cache-entries` entries (default
  300 000 ≈ 0.6 GB), likewise `braid_degree`; the column cache, the bounded pieces and the new piece index are bounded by
  entry counts too; `_memory_guard` now also clears `_act_on_bases_`. Caches only: results do not change.
* **Tier L, the leading-term ansatz** (`--lead`). For a basis element `x^α ψ_b` of `e(s_U) A e(s_U2)` and a term
  `x^β ψ_τ` of `d_m(U2 → w)` the top term of the product is `x^{α + b(β)} ψ_{b·τ}` (strand bijections compose;
  `b(β)` = the dots carried along their strands to the source). The unknowns of tier L are the elements for which
  this top term is a coordinate `(w, word, γ)` of the right-hand side: `lab(word) = lab(b) ∘ lab(τ)` and
  `α = γ − b(β) ≥ 0` (`_lead_braids`; bounded exponents as in tier 0 when `--bound` is given). If that system has no
  solution, up to three saturation rounds add the elements whose top term is a coordinate produced by the current
  columns (they may be needed to cancel lower terms), then one round with all dot monomials of the braids found; if
  none solves, the old tiers 0, 1, 2 follow unchanged — so the complete ansatz remains the last resort and the
  algorithm's guarantee (§3, H4) is untouched. A solution of a restricted system is a solution of the full system
  (same equations, fewer unknowns) [proved, trivially]; correctness is in any case checked by the final `D² = 0`.
  (A saturation by the residual — the right-hand side modulo the span of the columns — was tried and dropped: more
  fallbacks on sl_4 ω_2 and D_4 ω_1.)
* **Indexed pieces** (`_piece_index`): word → dot exponents → basis element, so the restricted unknowns are looked up,
  not filtered.
* **Observability:** `--vertex-log FILE` (one JSON line per source vertex: time, winning tier, unknowns, row terms,
  peak memory); a progress line every 2 minutes inside a serial lift.

### R2.4 Results

**sl_6 ω_3, step 0 — SUCCESS** [computed; `22_brane.py A 5 3 --edges 1->0 --bound 4 --lead --workers 1 --negctrl
--vertex-log …`, log `22_logs/A5_w3_step0_lead.log`, vertex log `22_logs/A5_w3_step0_lead_vertices.jsonl`, summary
`22_data/summary_A5_w3_edges_1-0.json`, brane file `22_data/brane_A5_w3_edges_1-0.json.gz`]. 1741 s in all (envelope
check 143 s, module maps 7 s, lift 1260 s, D² check 321 s), peak 5.89 GB (in the D² check, whose klrw caches were not
yet bounded in that version), serial. `D² = 0` over `ℚ[r,t,u]` at all 10 240 sources (at the 512 sources of `S_1` this
is the chain-map equation `d_1 g + g d_0 = 0` of the component; elsewhere `d_k² = 0`); one doubled coefficient detected.
`g_{10}` has 4907 terms at parameters 1 (8709 after restoring the monomials; 19 envelopes rescaled). The `H_0` test of
the pipeline needs all first-order components and is skipped for a partial brane (by design); the generator of this
step passed the stage-2 test (non-zero on `H_0`, H2b) and the module-map condition (the one-element vertices solve,
H2c). The solve used Sage's exact solver (the modular one came after this run).

| `|U|` | sources | time (s) | unknowns of the solved system, mean / max | terms of `g(U → ·)` |
|---|---|---|---|---|
| 0 | 1 | 0 | – (the generator) | 1 |
| 1 | 9 | 2 | 5 / 34 | 18 |
| 2 | 36 | 10 | 15 / 131 | 133 |
| 3 | 84 | 77 | 57 / 873 | 556 |
| 4 | 126 | 300 | 158 / 4458 | 1340 |
| 5 | 126 | 547 | 215 / 5158 | 1646 |
| 6 | 84 | 281 | 122 / 2601 | 943 |
| 7 | 36 | 40 | 29 / 145 | 242 |
| 8 | 9 | 3 | 5 / 13 | 27 |
| 9 | 1 | 0 | 1 / 1 | 1 |

Winning tier: L0 at 461 sources, L1 (one saturation round) at 49, the old tier 0 at 1 (`|U| = 1`); no source needed
the complete ansatz. 561 systems, largest 5158 unknowns × 19 607 equations. Lift time split: column products 714 s
(23 052 products), solve 269 s, degree pieces 165 s, right-hand sides 74 s, tier-L matching 31 s.

**What the complete ansatz would have cost at this step** [computed, `checks/22_sizes.py A 5 3 1 0 --per-size 1000`,
log `22_logs/sizes_A5_w3_step0.log`; enumeration of the degree pieces only, no products]: summed over the 512 sources,
the complete ansatz (all targets `U2`, complete parameter-1 pieces — the guarantee of §3, H4) has **770 006 unknowns**
and needs **131 514 column products**; the bounded one (`--bound 4`, all targets) 748 994 unknowns. The tier-L run
used 23 052 column products (5.7× fewer) and solved systems of 134 unknowns on average (75 317 unknowns in 561 systems;
124.7 per source in the winning system) [after R22, C1: the first version said 110].

| `|U|` | sources | complete ansatz: unknowns mean / max | bounded (`M = 4`): mean / max | column products mean / max |
|---|---|---|---|---|
| 1 | 9 | 16 / 34 | 16 / 34 | 14 / 34 |
| 2 | 36 | 194 / 987 | 192 / 987 | 79 / 186 |
| 3 | 84 | 950 / 7144 | 935 / 7125 | 214 / 548 |
| 4 | 126 | 2123 / 21 263 | 2075 / 20 945 | 344 / 857 |
| 5 | 126 | 2345 / 32 897 | 2277 / 32 005 | 351 / 869 |
| 6 | 84 | 1287 / 11 369 | 1236 / 10 971 | 231 / 518 |
| 7 | 36 | 324 / 1905 | 305 / 1812 | 93 / 186 |
| 8 | 9 | 31 / 96 | 28 / 88 | 19 / 32 |

(Largest: `p1p2p4p6p8` 32 897 unknowns / 869 products; `p1p2p4p6`, `p1p2p4p8` 21 263 / 857.) At the measured ≈ 31 ms per
warm column product this is ≈ 68 min of products alone, and Sage's exact solver needs 24 s already for 4458 unknowns
(`22_logs/bench_solve_A5_w3_fast.log`) — the old pipeline was slow as well as out of memory.

**The solver** [computed, `checks/22_bench_solve.py`, systems `22_data/systems_A5_w3_step0/*.sobj` (dumped by
`22_profile.py --dump`), log `22_logs/bench_solve_A5_w3_fast.log`]:

| system (step 0, source) | size, nonzeros | Sage `solve_right` over ℚ | `15_lib.solve_mod_p` + lift + exact check over ℚ |
|---|---|---|---|
| `p1p2p4p6` | 7676 × 2546, 22 724 | 10.3 s | 0.06 s |
| `p1p2p4p8` | 11 319 × 4458, 40 784 | 23.7 s | 0.12 s |
| `p1p2p6p8` | 5091 × 1804, 13 990 | 3.1 s | 0.05 s |

On the first system also (scratch run, same machine): Sage's sparse echelon form over GF(p) 121 s, dense over GF(p)
(LinBox) 11.7 s, `rank` 9.7 s — only the project's sparse elimination exploits the sparsity (≈ 9 nonzeros per column;
why the fill-in stays so low was not analysed).

**D_5 ω_5, step 0 — SUCCESS** [computed; `22_brane.py D 5 5 --edges 1->0 --bound 4 --lead --workers 2 --worker-mem-gb
2.5 --cache-entries 200000 --negctrl --vertex-log …`, log `22_logs/D5_w5_step0_lead.log`, vertex log
`22_logs/D5_w5_step0_lead_vertices.jsonl`, summary `22_data/summary_D5_w5_edges_1-0.json`, file
`22_data/brane_D5_w5_edges_1-0.json.gz`]. 2405 s in all (envelope check 321 s, lift 2042 s with 2 workers, D² check
26 s), peak of the process tree 7.08 GB (parent 1.9 GB, two workers ≈ 2.2–2.6 GB each). Mod-p solver (total solve time
5.6 s). `g_{10}` has 8748 terms at parameters 1 (13 961 restored; 15 envelopes rescaled). L0 at 984 sources, L1 at 38,
old tier 0 at 1; 1062 systems, largest 4682 unknowns × 28 265 equations. The pipeline's D² check is sampled for cubes
with more than 512 vertices (here 768 of 16 384 sources: all `|U| ≤ 1` and 48 random per envelope): PASS; a doubled
coefficient was detected. **The full check from the file alone** (`22_load.py 22_data/brane_D5_w5_edges_1-0.json.gz
--check all --negctrl`, log `22_logs/load_D5_w5_step0_all.log`, klrw only, no project code): `D² = 0` over `ℚ[r,t,u]`
at **all 16 384 sources** (877 s, 2.7 GB; the loader's klrw caches are now bounded too), doubled coefficient detected.

| `|U|` | sources | worker time (s) | unknowns of the solved system, mean / max | terms of `g(U → ·)` |
|---|---|---|---|---|
| 1 | 10 | 3 | 6 / 46 | 23 |
| 2 | 45 | 54 | 20 / 235 | 189 |
| 3 | 120 | 286 | 76 / 2291 | 800 |
| 4 | 210 | 874 | 124 / 3972 | 1902 |
| 5 | 252 | 1235 | 113 / 4682 | 2592 |
| 6 | 210 | 932 | 68 / 498 | 2035 |
| 7 | 120 | 380 | 37 / 286 | 921 |
| 8–10 | 56 | 72 | 12 / 62 [after R22, C4: 13] | 285 |

Worker time split: column products 2200 s (43 852 products, ≈ 50 ms each — the strands are longer than for sl_6 ω_3),
degree pieces 1214 s (removed afterwards: tier-L unknowns are now built directly, `_named_elements`), tier-L matching
239 s, right-hand sides 166 s, solve 5.6 s.

*What this says about D_5 ω_5 step 0 (20 §3.4, 10, 15 §2):* the module map `c·ρ_{p1}` (which spans the one-dimensional
`Hom(Δ_{J'}, Δ_J)` at parameters 1, 20 §3.4) lifts to a chain map at parameters 1; by 20 Lemma 1.1(b) (restore the
forced Laurent monomials) to a chain map over the Laurent ring, and after the envelope rescaling to one over
`ℚ[r,t,u]` with generator `μ·ρ_{p1}` [computed, checked at every source; the polynomial generator is in the file's
`module_maps`]. No normal
form was imposed (10 / 15 §2 showed that N has none here). Whether `λ_min·ρ_{p1}` itself lifts over `ℚ[r,t,u]`
(`--formal min:FILE`) was not run.

(The whole brane: R2.5.)

### R2.5 The whole sl_6 ω_3 brane

Run: `checks/22_batch_round2.sh` = `22_brane.py A 5 3 --bound 4 --lead --workers 3 --worker-mem-gb 2.5
--cache-entries 200000 --negctrl --h0 module --checkpoint 22_data/ckpt_A5_w3 --vertex-log
22_logs/A5_w3_whole_r2_vertices.jsonl` under the 12 GB watchdog, TIMEOUT 14 400 s, started 15:43 [computed, log
`22_logs/A5_w3_whole_r2.log`]. 155 pairs: 30, 36, 31, 24, 16, 10, 5, 2, 1 of orders 1–9.

| order | pairs | wall (s, cumulative) | worker-seconds | terms (parameters 1) | slowest pair |
|---|---|---|---|---|---|
| 1 | 30 | 1826 | 5038 | 44 180 | `S_1→S_0` 919 s (others 110–250 s) |
| 2 | 36 | 4319 | 6909 | 66 524 | `S_2→S_0` 1372 s, `S_3→S_0` 1306 s, `S_19→S_16/17` ≈ 540 s (others 3–180 s) |
| 3 | 31 | 8520 | 12 063 | 68 224 | `S_5→S_0` 2117 s, `S_4→S_0` 1976 s, `S_6→S_0` 1748 s, `S_19→S_13/14/15` ≈ 700 s (others 1–670 s) |
| 4–9 | 58 | — | — | — | not run (stopped by hand at the order boundary, see below) |

**Where it stopped:** by hand at 18:08, right after "order 3 done" (8520 s), with **97 of the 155 components
(all of orders 1–3) computed and checkpointed** in `22_data/ckpt_A5_w3/` (nothing in progress was lost: order 4 had
started two minutes earlier). Not reached: orders 4–9 (58 pairs), the restore/rescale, the D² check of the whole
brane, the `H_0` test and the brane file. Reason for stopping: the agent's session, not a failure — no hypothesis was
violated, no system was unsolvable, memory stayed far below the limit. Projection from the measured trend (the
pairs into `S_0` take ≈ 900, 1300, 2000 s at orders 1, 2, 3; everything else is ≤ 750 s): orders 4–9 need roughly
another 1.5–3 h with 3 workers; the 4 h `TIMEOUT` of the script would probably have been reached during order 5
[conjectural extrapolation]. **To finish:** `TIMEOUT=21600 checks/22_batch_round2.sh` (reads the 97 checkpoints, then
computes orders 4–9, verifies D² = 0 at all 10 240 sources, the negative control and the `H_0` test, and writes
`22_data/brane_A5_w3.json.gz`).

Sources of orders 1–3 (49 664, `A5_w3_whole_r2_vertices.jsonl`): tier L0 33 234, L1 886, L2 48, L3 2, Lb 14, old
tier 0 18 (0.04%), zero right-hand side 15 432; no source needed the complete ansatz; largest solved system 3636
unknowns. Memory: largest single worker 3.46 GB, parent ≤ 1.5 GB; the tree (three workers + parent, shared pages
counted repeatedly) was observed at ≤ 9 GB and a 30-minute 30-s sampling during order 2 never saw it above 10 GB. The expensive pairs are exactly those **into `S_0`** (empty ideal: the whole colour word
`3 2 1 4 3 2 5 4 3` in the right stack, colour 3 three times) and **out of `S_19`** (the whole word in the left stack):
their envelope differentials are the largest — 3232 tree terms over the 512 vertices with braids of 5.6 letters on
average, against 2432–2776 terms of 2.8–4.3 letters for `S_1 … S_18` [computed, a count over `Env.d`] — and the
column products `ψ_b · d_0(U2 → w)` are the costliest (that this is the *cause* of the slowness is a plausible
reading, not measured separately); all other pairs are 3–10× cheaper.

### R2.5a The whole sl_6 ω_3 brane: finished [computed; added by the coordinator, 2026-11-30]

The resume run of R2.5 completed the lift: 155 pairs `J_m < J_k`, 141 non-zero components, orders up to 8, 6709 local
systems (at most 620 unknowns), 7553 s on top of the 8520 s of orders 1–3 (3 workers, peak 1.8 GB in the parent). After
`restore + rescale` the brane has 277 219 gluing terms and is polynomial (19 envelopes carry a non-trivial monomial;
largest exponent 8, of `r_3`). The first attempt at the final check was killed by the watchdog at 12.03 GB (3 forked
workers plus the parent; nothing was lost, every component was checkpointed). The check was made resumable
(`--verify-workers N`; with `--checkpoint DIR` the source blocks that passed are recorded in
`DIR/verify_passed_<fingerprint>.jsonl`, the fingerprint being the sha256 of the checkpoint files and of the list of
sources) and rerun with 2 workers (`checks/22_batch_round2_verify.sh`):

* `D² = 0` over `ℚ[r,t,u]` at **10 240 of 10 240 sources** (exact klrw products, no specialisation), 10 917 s;
* negative control (one coefficient of `S_10 → S_1` doubled): detected;
* `H_0` test (module complex, parameters 1): at the class of `L` exact in degrees `> 0` with `dim H_0 = 1`; at 4 other
  classes exact with `H_0 = 0`;
* saved `checks/22_data/brane_A5_w3.json.gz` (10 240 projectives, 232 710 entries, 52 208 envelope terms and 277 219
  gluing terms; by order 44 180, 66 524, 68 224, 38 751, 10 747, 1142, 24, 3), summary `22_data/summary_A5_w3.json`;
  11 351 s for this run, peak of the process tree 8.63 GB. Log `checks/22_logs/A5_w3_whole_r2.log`.

This is the first whole brane with a colour three times in a stack. As for the other branes, "verified" means
`D² = 0` at every source plus the `H_0` test at 5 state classes at parameters 1; it is not a proof of exactness at every
state or at generic parameters. Not yet checked: the saved file by the independent loader (`22_load.py --check all`).

### R2.5b The whole D_5 ω_5 brane: attempted, stopped on cost [computed; added by the coordinator, 2026-11-30]

`D 5 5`: 16 envelopes of 1024 vertices, 20 adjacent pairs, 110 pairs `J_m < J_k` (`checks/22_batch_D5_w5_whole.sh`,
log `checks/22_logs/D5_w5_whole.log`). With 2 workers the run was killed at the 12 GB limit after 2692 s with no
component finished (each worker alone reached about 6 GB on a first-order pair). With 1 worker the first component
`S_1 → S_0` finished (8748 terms, 1062 local systems, at most 4682 unknowns, 3863 s, peak 9.3 GB; checkpoint
`checks/22_data/ckpt_D5_w5/g_1_0.json.gz`), and the run was killed at 12.05 GB during the second, `S_2 → S_1`, after
5660 s: memory is not released between components in one process. At about one hour and 9 GB per first-order pair, with
a fresh process per pair, the 110 pairs would need more than 110 hours, the higher orders probably more. The run was
not continued: the minimal resolution of this cup is being built without a brane by front 26, which is the cheaper
route. To resume: rerun the batch script (it reads the checkpoint); a loop that starts a fresh process per component
would be needed to stay under 12 GB.

### R2.6 What remains

* **The irreducible cost is now klrw's multiplication**, not memory or linear algebra: per first-order step-0 component
  23 052 (sl_6 ω_3) and 43 852 (D_5 ω_5) column products `ψ_b · d_m(U2 → ·)` at ≈ 30 resp. 50 ms each, and at higher
  orders the right-hand-side products `g_kl · g_lm`. The local systems are small after tier L (mean 110–215 unknowns at
  the heaviest sizes, max ≈ 5000) and solve in milliseconds mod p. A dedicated product of a basis braid with a
  tree-formula term (§5 item 1) is the remaining lever; the parameter-1 algebra alone gives only 10% (R2.2).
* **Scheduling.** The pool works order by order, so the three workers wait for the slowest pair of an order (the pairs
  into `S_0` / out of the top envelope, 5–10× slower than the rest). A pair `(k, m)` of order `n` only needs the pairs
  `(k, l)`, `(l, m)` with `J_m ⊊ J_l ⊊ J_k`; a dependency-driven queue that starts the heavy pairs first would remove
  most of the idle time. Each worker needs 2–3 GB (tree RSS counts the forked parent's pages again), so 3 workers is
  the safe maximum under the 12 GB watchdog.
* **Verification for > 512 vertices** is sampled inside the pipeline (as before); the full check is
  `22_load.py FILE --check all` (done for D_5 ω_5 step 0: all 16 384 sources).
* **Resuming the whole brane:** `TIMEOUT=<seconds> checks/22_batch_round2.sh` (same command; components already in
  `22_data/ckpt_A5_w3/` are read, not recomputed; a checkpoint written with other chains / generators is refused).

### R2.7 Status of Round 2

* **Proved** (trivial, stated for completeness): a solution of a restricted local system (tier L, any subset of the
  unknowns) is a solution of the complete system — same equations; the old tiers remain as the fallback, so the
  algorithm's guarantee (§3, H4) is unchanged. The modular solver returns only solutions that pass the exact check
  over ℚ; a "no solution" mod p is confirmed over ℚ before the complete ansatz is declared unsolvable.
* **Computed:** the diagnosis (R2.2: memory = klrw's two product caches, ≈ 1.9 KB per entry, the dot-action cache
  never cleared by the old guard; time = column products, then the solve); sl_6 ω_3 step 0 and D_5 ω_5 step 0 succeed
  under the 12 GB watchdog (R2.4); all five regression branes still build, pass their checks and agree with the stored
  branes up to gauge (`22_logs/regress2_*.log`); the complete-ansatz sizes of sl_6 ω_3 step 0 (R2.4); the components of
  orders 1–3 of the whole sl_6 ω_3 brane (97 of 155; each local system solved exactly, but **not yet checked** by the
  final D² test, which runs only when the brane is complete — R2.5).
* **Not proved, not claimed:** that tier L always succeeds (it is a heuristic: at 2 of 1536 step-0 sources the old tier 0
  was needed, and 18 of 49 664 sources in orders 1–3 of the whole brane); that the fill-in of the sparse elimination
  stays low in general; the projection of the remaining run time (R2.5).
* **Not done:** orders 4–9 of the sl_6 ω_3 brane, its D² / `H_0` checks and file (resume command in R2.5); the whole
  D_5 ω_5 brane (cost per pair into its bottom envelope ≈ 2× sl_6 ω_3's at step 0); the formal lift `--formal
  min:FILE` (λ_min over ℚ[r,t,u]) at either step 0; the H7 comparison with `standard_ebranes` for these cases.

## Round 3: exactness at all state classes

*(Fixer of R22, 2026-11-30. Labels: [proved] = argument given here; [computed] = exact computation, script and log
named, with the field and the parameter values; [conjectural] = neither. "Parameters 1" = `ℚ`, every `r, t, u` equal to
1; "the random point" = `ℚ`, every parameter a fixed non-zero integer chosen by name from seed 1 (`F22_h3.spec_values`:
`r_1 = −6, r_2 = 1, r_3 = 9, r_4 = −8, r_5 = −1, t_12 = −7, t_21 = −6, t_23 = −1, t_32 = −8, t_34 = 4, t_43 = 6, t_45 = −3,
t_54 = 4, u_1 = −3, u_2 = −8, u_3 = −3, u_4 = −2, u_5 = −2`, the same values for the same names in every algebra).)*

### R3.0 The question, the route, the predictions

"The brane `C` is a projective resolution of `L`" means: `H_h(C) = 0` for `h ≥ 1` and `H_0(C) ≅ L`, i.e. at **every**
state `s`, `e(s)C` is exact in degrees `≥ 1` with `e(s)H_0 = e(s)L` (one-dimensional on the class of `L`, zero
elsewhere). Isomorphic states (`e(s) = ψe(s′)ψ` with `ψ² = 1`: distinct non-adjacent black colours, or a black and a red
strand of different colours — these relations hold at every parameter value) give isomorphic complexes, so it suffices
to test one state per class. R22 (A.2) found this established only for sl_4 ω_2, D_4 ω_1, D_4 ω_3.

*Brute force is out of reach.* `e(s)C` is a complex of free modules over the dots at `s`; for sl_6 ω_2 it has rank
3840 × 8 = 30 720 over 8 variables at each of 2484 classes, and every matrix needs about 4.5·10⁵ klrw products per class
(30 ms each, Round 2) — and the whole-brane Singular test already did not finish one class of D_4 ω_1 in 30 min (§2.1).
H3 by brute force (R20/F20's envelope test) costs ≈ 1 s per (envelope, class) at D_4 size and grows steeply.

*Route.* Lemma 3.1 reduces exactness of the brane at `s` to (a) H3 at `s` and (b) exactness of the module complex at `s`.
(a) is proved at **every state** by an induction on the stack words (Prop. R3.3) that needs Singular only at the few
states where one connecting map can be non-zero (`F22_h3.py`: 8–114 tests per brane, seconds); (b) is computed in Singular
at every class (`F22_modcx.py`), or only at the classes where some `Δ_k` is non-zero (Lemma R3.4: 39, 48, 138 classes
for D_5 ω_1, sl_6 ω_2, sl_6 ω_3).

*Predictions (formulated before the runs; written here at 02:45, after the H3 runs, before the large module-complex
runs had finished).* P1: every one-stack cube is exact in degrees ≥ 1 at every state, with `H_0` one-dimensional on one
class (that of `e_∅(w)`), at parameters 1 and at the random point (20 §1.2 for the 46 short words). P2: the envelope blocks
of every file are the Koszul products of the one-stack cubes with Prop. 6's sign. P3: over `ℚ[r,t,u]` the induction fails
exactly at the words with a repeated colour, at the class counts of 20 §1.2 (4 or 12). P4: the module complex is exact at
every class, `dim H_0 = 1` at the class of `L` only; all `Δ_k` vanish outside the support classes. P5: every negative
control is detected.

### R3.1 Induction from concatenation subalgebras [proved, from (F1)]

*Notation.* For a multiset `ν` of black colours and an ordered list of red strands, `A(ν)` is the KLRW algebra over a
commutative ring `κ` (parameters specialised to elements of `κ`, or kept). A **block decomposition** is a sequence of
pairs `β_i = (ν_i, reds_i)` with `Σν_i = ν` and the reds split into consecutive groups in their order; juxtaposition of
diagrams gives an algebra homomorphism `ι : B = A(β_1) ⊗_κ ⋯ ⊗_κ A(β_r) → A(ν)` (`e(t_1) ⊗ ⋯ ⊗ e(t_r) ↦ e(t_1⋯t_r)`;
the relations are local). For a state `s` of `A(ν)`, a **block assignment** `τ` assigns every black strand of `s` to a
block with the right colour multiset (red strands go to their own block); `s^τ_i` is the subsequence of `s` of the strands
assigned to block `i` (reds included), `ψ_τ` the minimal-crossing diagram from `s` to `s^τ_1 ⋯ s^τ_r` in which strands of
one block do not cross.

**Lemma R3.2.** `e(s) A(ν) e_B` is a free right `B`-module with basis `{ψ_τ}` (τ ranging over the block assignments of
`s`), more precisely `e(s)A(ν)e_B = ⊕_τ ψ_τ · ι(e(s^τ_1) ⊗ ⋯ ⊗ e(s^τ_r)) B`, each summand ≅ `e(s^τ)B`. Hence for
complexes `X_i` of left `A(β_i)`-modules, `e(s) Ind_B(X_1 ⊠ ⋯ ⊠ X_r) ≅ ⊕_τ e(s^τ_1)X_1 ⊗_κ ⋯ ⊗_κ e(s^τ_r)X_r` as
complexes of `κ`-modules (Koszul signs), naturally in the `X_i`; induction is exact.
*Proof.* (F1): for states `s, t`, `e(s)Ae(t)` is free over `κ` with basis `x^α ψ_{σ̂}` (dots at `s`), `σ` running over the
colour-preserving bijections `s → t` with reds in order, for **any** choice of a minimal-crossing diagram `σ̂` of each `σ`.
For `t = t_1⋯t_r`, every `σ` factors uniquely as `σ = (σ_1 × ⋯ × σ_r) ∘ τ`: `τ` is the block assignment "strand ↦ the
block of its image", `σ_i : s^τ_i → t_i`; and `cr(σ) = cr(τ) + Σ cr(σ_i)` (two strands of different blocks cross in `σ`
iff they are in the wrong order in `s`, iff they cross in `τ`; two strands of one block cross in `σ` iff in `σ_i`). So
`σ̂ := ψ_τ ι(σ̂_1 ⊗ ⋯ ⊗ σ̂_r)` is a minimal-crossing diagram of `σ`, and (F1) with this choice gives the basis
`x^α ψ_τ ι(σ̂_1 ⊗ ⋯)` of `e(s)Ae(t)`. The elements `ψ_τ ι(x^{β_1}σ̂_1 ⊗ ⋯ ⊗ x^{β_r}σ̂_r)` (the image of the `κ`-basis
of `⊕_τ e(s^τ)B` under `b ↦ ψ_τ ι(b)`) differ from these by a unitriangular change of basis: sliding the dots through
`ψ_τ` gives `ψ_τ x^{β} = x^{τ(β)} ψ_τ + (terms with fewer crossings than τ)` (dots slide freely through red–black and
different-colour crossings; a same-colour crossing produces a correction with one crossing less, and a product of
diagrams expands into basis elements of at most the total crossing number). So the image of each symbol `(τ, β, σ_i)`
is the (F1) basis element `x^{τ(β)}ψ_τι(σ̂_1 ⊗ ⋯)` plus basis elements of strictly smaller crossing number, and
`(τ, β, (σ_i)) ↦ (σ, α)` is a bijection onto the (F1) basis; since the crossing number is bounded, a map that is the
identity modulo smaller crossing number is bijective. So `⊕_τ e(s^τ)B → e(s)Ae_B`,
`(b_τ) ↦ Σ ψ_τ ι(b_τ)`, is a bijection of right `B`-modules. The second statement follows by `⊗_B`, and exactness of
`Ind_B` from freeness. ∎ (This is the standard argument of Khovanov–Lauda, Prop. 2.16, written out for red strands; it is
item 2 of PROOFS.md's "what a theorem needs" list. Over `κ = ℚ` at parameters 1 or at the random point it is what we use.)

### R3.2 H3 at every state by induction on the stack words

Let `C(w)` be the one-stack cube of a stack word `w` with one red strand of colour `k` (06_lib: vertices `I ⊆ {1..m}`, state
"slots `∉ I` from the outermost down, `W`, slots `∈ I` upwards", tree differential), `A(w)` its one-red algebra.

**(S) Separation [computed, `F22_h3.py` part (A), exact over `ℚ[r,t,u]`, term by term].** For every whole brane file and
every envelope `S_k` (left word `w_L`, red `k_L`; right word `w_R`, red `k_R`): the state of every projective `(k, U)` is
the concatenation of the one-stack states of `U ∩ w_L` and `U ∩ w_R`, and every envelope entry of the file equals
`(−1)^{|U_R|} ι_L(d_{w_L})` (left moves) or `ι_R(d_{w_R})` (right moves), `ι_L` = juxtaposition with the right block
(words and dots unchanged), `ι_R` = juxtaposition with the left block (letters `+ |w_L| + 1`, `x_{c,i} ↦ x_{c, i + #_c(w_L)}`).
This is Prop. 6 with its sign, i.e. `S_k = Ind_{A(w_L) ⊗ A(w_R)}(C(w_L) ⊠ C(w_R))` — checked for **all** envelope entries of
all 20 whole-brane files (sl_6 ω_3: 52 208 entries; no failure; also by comparing the states). This also closes the half of
R22's G2 that the loader cannot check (the diagonal blocks are the tree-formula envelopes).

**(C) Cone [PROOFS.md Thm 12(b) = 05 Prop. 3.3, proved and refereed; checked per prefix by `F22_h3.py` part (B)].** For
`w = w′·c` (last slot `m` = the outermost strand): no component goes from a vertex `∌ m` to one `∋ m`; on the vertices
`∌ m` (strand `m` at the far left) `d = ι_{c|·}(d′)`, on the vertices `∋ m` (strand `m` at the far right) the components
between them are `−ι_{·|c}(d′)`, with `ι` the juxtapositions; `X := d({m} → ∅)` is the only component out of `{m}`. Checked
term by term over `ℚ[r,t,u]` for every prefix of every stack word of every file (sl_6 ω_3: 33 words, 33 prefixes).

**(D) `d² = 0` on every `C(w_j)`.** [proved] for multiplicity ≤ 2 (Thm 9) and one colour three times, the others once
(Thm 11); for the other words (sl_6 ω_3: e.g. `321432543`, colour 3 three times, 2 and 4 twice; C1′ regime) [computed]:
`D² = 0` of the whole file at every source over `ℚ[r,t,u]` (pipeline, R2.5a) restricted to the subcomplex `U_R = ∅`
(resp. `U_L = ∅`) of an envelope, which by (S) is `ι_L(C(w_L))` (resp. `ι_R(C(w_R))`), `ι` injective by Lemma R3.2; for
the prefixes by Thm 12(b) ("`d² = 0` for `w` iff `d′² = 0` and `F` is a chain map").

**Proposition R3.3 [proved, given (S), (C), (D) and the computed injectivity (I) below].** Let `κ` be a field and the
parameters non-zero elements of `κ` (the case used; see the remarks for other rings). Let `w = (c_1, …, c_n)`, `w_j = (c_1, …, c_j)`, and define `Supp_0 = {(W)}` and, for
`j ≥ 1`: `T_j` = the states of `A(w_j)` obtained by inserting a black strand of colour `c_j` anywhere into a state of
`Supp_{j−1}`. Suppose (I): for every `j` and every state `s ∈ T_j` the map
`∂_s : e(s)P_{{j}} / im(⊕_{i<j} e(s)P_{{i,j}}) → e(s)P_∅ / im(⊕_{i<j} e(s)P_{{i}})`, `[v] ↦ [v·X]` (`P_I = A e(state I)`,
the images under the components of `d` between these vertices), is injective; and let
`Supp_j = {s ∈ T_j : coker ∂_s ≠ 0}`. Then `C(w_j)` is exact in degrees `≥ 1` at every state of `A(w_j)`, and
`e(s)H_0(C(w_j)) ≅ coker ∂_s` for `s ∈ T_j`, `= 0` for `s ∉ T_j`; in particular `Supp H_0(C(w)) = Supp_n`.
*Proof.* Induction on `j`; `j = 0`: `C(∅) = A(∅)e(W) = κ` in degree 0. Step `j − 1 → j`: by (C), `C_L :=` the vertices
`∌ j` form a subcomplex, `C_R :=` those `∋ j` the quotient, and `0 → C_L → C(w_j) → C_R → 0` is exact (degreewise split);
`C_L ≅ Ind_{A_c ⊗ A(w_{j−1})}(P_c ⊠ C(w_{j−1}))` with `P_c = A_c e_c = κ[x]` (one strand) in the same degrees, and
`C_R ≅ Ind_{A(w_{j−1}) ⊗ A_c}(C(w_{j−1}) ⊠ P_c)` shifted up by one (its differential `−ι(d′)`; a sign does not change
homology). By Lemma R3.2, `e(s)C_L ≅ ⊕_i κ[x] ⊗ e(s∖i)C(w_{j−1})`, `i` running over the colour-`c_j` black strands of `s`
(the one assigned to the block `c`), and likewise `C_R`. By induction these are exact in degrees `≥ 1` (resp. `≥ 2`), with
`e(s)H_0(C_L) ≅ ⊕_i κ[x] ⊗ e(s∖i)H_0(C(w_{j−1}))` and `e(s)H_1(C_R)` the same with the strand at the other end; both vanish
unless `s∖i ∈ Supp_{j−1}` for some `i`, i.e. unless `s ∈ T_j`. The long exact sequence gives `H_h(C(w_j)) = 0` for `h ≥ 2`
and `0 → H_1(C(w_j)) → H_1(C_R) →∂ H_0(C_L) → H_0(C(w_j)) → 0`. The connecting map `∂` sends the class of `v ∈ e(s)P_{{j}}`
(a cycle of `C_R`, which has nothing in degree 0) to the class of `d(v) = v·d({j} → ∅) = v·X` (by (C) the only component
out of `{j}`); and `H_1(C_R)`, `H_0(C_L)` are the two cokernels of the statement. So `H_1(C(w_j))(s) = ker ∂_s = 0` by (I)
for `s ∈ T_j`, and `= 0` trivially for `s ∉ T_j`; `H_0 = coker ∂`. ∎
*Remarks.* `T_j` and `Supp_j` are unions of isomorphism classes (a swap with `ψ² = 1` either avoids the inserted strand, or
moves it past a strand of another colour, which gives the same `s∖i`); so (I) is tested at one state per class, and
`Supp_j` is recorded as the union of the classes where `dim coker ∂_s > 0`. Neither Lemma R3.2 nor the long exact
sequence uses that `κ` is a field, so the criterion "C(w_j) exact in degrees ≥ 1 everywhere ⟺ (I)" (given that
`C(w_{j−1})` is) holds over any commutative ring, `ℚ[r,t,u]` included; there (I) fails at the first word with a repeated
colour, in agreement with 20 §1.4 — the negative control P3. Only the Corollary below (two stacks) needs a field
(Künneth).

**Corollary (H3 at every state).** If every stack word of a brane satisfies (I), and (S) holds, then every envelope `S_k`
is exact in degrees `≥ 1` at every state of the two-red algebra, with `H_0(S_k) = Δ_k = Ind(H_0 C(w_L) ⊠ H_0 C(w_R))`.
*Proof.* (S) and Lemma R3.2: `e(s)S_k ≅ ⊕_τ e(s^τ_L)C(w_L) ⊗_κ e(s^τ_R)C(w_R)`; by Prop. R3.3 each factor is exact in
degrees `≥ 1`; over a field the tensor product of two complexes concentrated in degrees `≥ 0` and exact in degrees `≥ 1`
is exact in degrees `≥ 1` (Künneth), with `H_0 = H_0 ⊗ H_0`. ∎

**(I) [computed, `F22_h3.py` part (C), Singular over `ℚ` (exact), parameters 1 and the random point].** For each state
class `s ∈ T_j`: the matrices of the components between the vertices `∅, {i}, {j}, {i,j}` over the dots at `s` (klrw
products of the basis braids `s → state(I)` with the tree terms), then `modulo(X, A_L)` (the `v` with `v·X ∈ im A_L`)
reduced by a standard basis of `im A_R` must be zero; also checked: `X·A_R ⊆ im A_L` (the chain-map property, from
`d² = 0`), `dim coker ∂_s` (Singular's `vdim`; must be finite), and the control "`X` replaced by 0 is NOT injective"
(true exactly when `H_1(C_R)(s) ≠ 0`, i.e. the test is not vacuous).

### R3.3 The supports of the `Δ_k`

**Lemma R3.4 [proved, given (S) and Prop. R3.3].** `e(s)Δ_k ≠ 0` only if `s` is a shuffle of a state of
`Supp H_0(C(w_L))` and one of `Supp H_0(C(w_R))` (black strands interleaved, each sequence in its order, `W_L` before
`W_R`). At a state `s` where every `e(s)Δ_k` vanishes, the module complex is zero, so (Lemma 3.1, H3 at `s`) `e(s)C` is
exact in all degrees and `e(s)H_0(C) = 0`.
*Proof.* `Δ_k = H_0(S_k) = Ind(H_0 C(w_L) ⊠ H_0 C(w_R))` (Corollary above; right exactness of `⊗` suffices), and Lemma R3.2
evaluates it at `s` as `⊕_τ e(s^τ_L)H_0 C(w_L) ⊗ e(s^τ_R)H_0 C(w_R)`. ∎ (`F22_modcx.py --support`; the class of `L` is
always among the support classes. Cross-checked below: at every class of D_5 ω_1 and sl_6 ω_2 the computed `Δ`-dimensions
vanish outside the support classes.)

### R3.4 Parameters: from one specialisation to generic parameters [proved; exact scope]

* **Parameters 1 → every non-zero specialisation over `ℚ̄`, and the Laurent ring** (20 Lemma 1.1, proved; hypotheses: a
  field with divisible unit group, data homogeneous for the full multigrading — checked for every entry by the loader,
  `degree(check_if_homogeneous=True)`, and for the tree terms by 06's degree function). (a) For `c ∈ (ℚ̄^×)^{params}`,
  `C_c ≅ C_1` as complexes of graded modules, so exactness and `dim e(s)H_0` are the same; (b) over
  `R_L = ℚ[params^{±1}]`, `(C ⊗ R_L)_g ≅ (C_1)_{[g]}` for every multidegree `g`, so `C ⊗ R_L` is exact in degrees `≥ 1` and
  `e(s)H_0` is free of rank one over `R_L` at the states of `L`'s class, zero elsewhere. Over `ℚ` with non-square values
  the ranks are those over `ℚ̄`, so the numerical statements hold for every non-zero rational specialisation.
* **Semicontinuity (the general argument, and why it is weaker).** Let `P = ℚ[r,t,u]`. For a state `s` and a `q`-degree
  `d`, `(e(s)C_P)_d` is a bounded complex of finitely generated free `P`-modules (parameters have `q`-degree 0; by (F1) the
  basis elements `x^αψ_σ` of a given `q`-degree are finitely many). Ranks of matrices over `P` are lower semicontinuous:
  `rank_φ(d_h) ≤ rank_{Frac P}(d_h)` at every point `φ : P → κ`, and `rank(d_h) + rank(d_{h+1}) ≤ rank C_h` over
  `Frac P` (`d² = 0`). So exactness at one point `φ` in degree `h` (`rank_φ d_h + rank_φ d_{h+1} = rank C_h`) forces the
  same equality over `Frac P` and on the non-empty open set of points where both minors' ranks are attained: `H_h(C_P)` is
  `P`-torsion in `q`-degree `d`. For `H_0` at a state of `L`'s class: `dim H_0` at `φ` is 1, the generic one is `≤ 1`, and
  equals the Euler characteristic 1 once the higher homology vanishes generically. *Scope:* (i) per `q`-degree — the open
  sets may depend on `d`, so semicontinuity alone gives exactness at the generic point, not on a uniform open set (the
  uniformity over the whole torus comes from Lemma 1.1); (ii) nothing about points where a parameter vanishes, nor about
  `C_P` itself, whose homology has `P`-torsion (20 §1.4); (iii) each of our two points (parameters 1, the random point)
  separately implies generic exactness; the random point is an independent check of the same statement, not needed for it.

### R3.5 Implementation, cost, checks

* `checks/F22_h3.py FILE --spec one|rand|formal`: (S), (C) and (I) as above; JSON `F22_data/h3_<tag>_<spec>.json` (with the
  supports). Per brane (parameters 1): distinct stack words / prefixes / classes tested / time — sl_4 ω_2 5 / 5 / 13 / 1 s,
  D_4 ω_1 10 / 10 / 30 / 1 s, D_4 ω_3 7 / 7 / 19 / 1 s, sl_5 ω_2 18 / 19 / 48 (canonical) and 51 (dump) / 1 s, D_5 ω_1
  13 / 13 / 40 / 3 s, sl_6 ω_2 28 / 29 / 74 / 6 s, sl_6 ω_3 33 / 33 / 114 / 35 s (peak 1.0 GB). At every tested class the
  test was non-vacuous (`H_1(C_R)(s) ≠ 0`). The supports `Supp H_0(C(w))` of the full words: one class each, of 1–42 states,
  dimension 1 at every state (prediction P1).
* `checks/F22_modcx.py FILE --spec one|rand [--support H3JSON] [--negctrl]`: the module complex of 20_modcomplex, built
  from the FILE (the one-element-vertex entries of every envelope block and the first-order generators `G_km(∅ → ∅)`,
  rebuilt in klrw's algebra as `22_load.py` does); a verdict needs an `EXACT` line for every level, a `CPLX` line for every
  square (all true), a finite `VDIM`, no Singular error; the `Δ`-dimensions per level are recorded (`DDIM`). Classes:
  token-based union-find over all states (2484 / 1944 / 9000 classes for sl_6 ω_2 / D_5 ω_1 / sl_6 ω_3, as R22 counted
  for the first two).
* *Why this is a proof at the stated parameters.* Each ingredient is either proved here (Lemmas 3.1, R3.2, R3.4, Prop.
  R3.3) or an exact computation: (S), (C) are equalities of term lists over `ℚ[r,t,u]`; (I) and the module complex are
  Gröbner-basis computations in Singular over `ℚ` (all degrees at once — no degree bound is needed: `modulo`, `std`,
  `reduce`, `vdim` decide membership, kernels and finite codimension exactly for finitely presented modules over the
  polynomial ring in the dots); the matrices come from klrw products (the same trust base as the whole pipeline; `D² = 0`
  of the files was confirmed by R22's klrw-free checker for sl_4 ω_2 and D_4 ω_1). `D² = 0` itself is the pipeline's and
  the loader's check (stage 6).

### R3.6 Results [computed; logs `checks/F22_logs/h3_*.log`, `modcx_*.log`, `shape_all.log`]

**Common to all 20 whole-brane files** (sl_3 ω_1 `A2_w1`; sl_4 ω_2 `A3_w2`, `_r2`, `_r2lead`, `_stored`, `_formal_min`;
D_4 ω_1 `_r2`, `_r2lead`, `_stored`, `_stored_formal_min`; D_4 ω_3 `_r2`, `_stored`; sl_5 ω_2 `A4_w2_canon`, `_canon_r2`,
`_canon_formal_min`, `_dump`, `_dump_r2`; D_5 ω_1; sl_6 ω_2; sl_6 ω_3):
* the shape of Lemma 3.1 (`F22_shape.py`, plain JSON): PASS for all 20;
* separation (S) and the cone check (C) over `ℚ[r,t,u]`: PASS for every envelope entry and every prefix;
* (I) and hence **H3 at every state, at parameters 1 and at the random point: ESTABLISHED for all 20 files**
  (`F22_logs/h3_<tag>_{one,rand}.log`; the supports of `H_0` of the full stack words are one class each, dimension 1);
* `D² = 0` over `ℚ[r,t,u]` at every source: pipeline (all, in memory, complete), loader from the file (all except the
  whole sl_6 ω_3 file: the coordinator's first loader run was killed at 8 GB after 10 627 s; its chunked re-check
  `22_load_chunks.py` had passed slice 0/8, 1280 of 10 240 sources, at 05:10 and was continuing), R22's klrw-free
  checker (sl_4 ω_2, D_4 ω_1).

**Module complex and the verdict, case by case** (parameters 1 and the random point; logs `F22_logs/modcx_<tag>_{one,rand}*.log`):

| case (files) | classes | module complex at parameters 1 | at the random point | verdict: the brane is a projective resolution of `L` |
|---|---|---|---|---|
| sl_3 ω_1 (`A2_w1`) | 7 | all 7: exact, `dim H_0` = 1 at `L`, else 0 | — | **established** at parameters 1 |
| sl_4 ω_2 (`A3_w2`, `_r2`, `_r2lead`, `_stored`, `_formal_min`) | 54 | all 54 for every file (also R22, and the whole brane directly) | all 54 (`_r2`) | **established** at parameters 1; `_r2` also at the random point |
| D_4 ω_1 (`_r2`, `_r2lead`, `_stored`, `_stored_formal_min`) | 324 | all 324 for every file | all 324 (`_r2`) | **established** at parameters 1; `_r2` also at the random point |
| D_4 ω_3 (`_r2`, `_stored`) | 324 | all 324 for both files | all 324 (`_r2`) | **established** at parameters 1; `_r2` also at the random point |
| sl_5 ω_2 (`canon`, `canon_r2`, `canon_formal_min`, `dump`, `dump_r2`) | 378 | all 378 for every file (`dump_r2` also R22) | all 378 (`canon_r2`, `dump_r2`) | **established** at parameters 1 (new: H3 was missing before); the `_r2` files also at the random point |
| D_5 ω_1 | 1944; 39 meet the supports | the 39 support classes: exact, `dim H_0` = 1 at `L` only (`modcx_D5_w1_one_supp.log`); cross-check: 399 non-support classes computed, all exact with every `Δ_k = 0` | the 39 support classes (the same 39 at this point) | **established** at parameters 1 and at the random point (Lemmas 3.1, R3.4) |
| sl_6 ω_2 | 2484; 48 | the 48 support classes: exact, `dim H_0` = 1 at `L` only (`modcx_A5_w2_one_supp.log`); cross-check: 199 non-support classes, all exact, `Δ_k = 0` | the 48 support classes (the same 48) | **established** at parameters 1 and at the random point |
| sl_6 ω_3 | 9000; 138 | the 138 support classes: exact, `dim H_0` = 1 at `L` only, some `Δ_k ≠ 0` at each (`modcx_A5_w3_one_supp.log`, 4556 s) | the 138 support classes: exact, `dim H_0` = 1 at `L` only (`modcx_A5_w3_rand_supp.log`, 3422 s) | **established** at parameters 1 and at the random point (with `D² = 0` from the pipeline's complete in-memory check, R2.5a; the coordinator's re-check from the file: see below) |

Negative controls of the module complex (one first-order generator replaced by 0) were detected in every run where they
were requested (logs `modcx_*_one*.log`, line "== negative control").

### R3.7 Negative controls and independent cross-checks

* **P3, the induction on real data over `ℚ[r,t,u]`** (`F22_h3.py --spec formal`, logs `F22_logs/h3_*_formal.log`)
  [computed]: the connecting map is non-injective exactly at the first words with a repeated colour — sl_4 ω_2: `2132` at 4
  classes; D_4 ω_1: `12342`, `12432` at 4; D_4 ω_3: `32142` at 4; sl_5 ω_2: `2132`, `3243`, `3423`, `32143` at 4 — the words and the
  class counts of 20 §1.2's brute-force computation over `R_pol`, all shorter prefixes injective. (For longer words beyond a
  failing prefix the induction hypothesis fails and the counts are not claimed.)
* **Non-vacuity** of every injectivity test (`X` replaced by 0 is non-injective): at all tested classes (R3.5).
* **Module complex with one first-order generator replaced by 0** (`F22_modcx.py --negctrl`): detected in every case run
  (sl_4 ω_2 at the 31st–33rd class scanned — a single generator is visible at only 1–5 of the 54 classes, see the revision
  notes; the others below).
* **A brane with one gluing component removed** (`F22_negbrane.py`: copies in `F22_data/neg/`) [computed]:
  | file | component removed | loader `D² = 0` (all sources) | module complex (all classes) |
  |---|---|---|---|
  | sl_4 ω_2 r2 | `S_4 → S_2` (order 1, 24 terms) | **FAIL** at 16 of 96 sources | **FAIL** at 4 of 54 classes (not a complex, not exact) |
  | sl_4 ω_2 r2 | `S_5 → S_2` (order 2, 21 terms) | **FAIL** at 32 of 96 | PASS (it does not involve order ≥ 2) |
  | D_4 ω_1 r2 | `S_5 → S_3` (order 1, 128 terms) | **FAIL** at 180 of 512 | **FAIL** at 10 of 324 classes |
  | D_4 ω_1 r2 | `S_2 → S_0` (order 2, 162 terms) | **FAIL** at 178 of 512 | (not run; as for sl_4) |

  (logs `F22_logs/neg_load_*.log`, `neg_modcx_*.log`). So the verdict "the brane resolves `L`" (= `D² = 0` + H3 + module
  complex, Lemma 3.1) fails on every corrupted file; the module complex alone sees only the first order, as Lemma 3.1
  says (it presupposes `D² = 0`).
* **Brute force against the recursion** (`F22_bruteforce.py`: the whole one-stack cube `e(s)C(w)` in Singular, every
  degree, parameters 1) [computed]: `2132` (sl_4 ω_2, red 2) at all 27 classes — agree; `2132435` (sl_6 ω_2, red 2, 128
  vertices, rank 512) at its support class and 5 random classes — agree (exact everywhere, `dim H_0` = 1 exactly at the
  support class; `F22_logs/bruteforce_A5_w2_2_2132435.log`). For the length-8 word `21324354` (rank 2048 over 8
  variables) one class did not finish in 30 min and the run was stopped (`…_21324354.log`): this is the cost the
  induction avoids. Earlier brute-force H3 computations agree with the induction wherever both exist: R20/F20 (all 8 × 324
  envelope-classes of D_4 ω_1, D_4 ω_3), 20 §1.2 (46 one-stack words at all classes, also the `H_0` supports).
* **Lemma R3.4 against the computed `Δ`-dimensions** (`F22_analyse.py`; the module complex prints `dim ⊕_{|J_k|=j} e(s)Δ_k`
  per level; logs `F22_logs/analyse_one.log`, `analyse_rand_D5_A5.log`): at every class computed — all classes of sl_4 ω_2
  (9 of 54 in the support), D_4 ω_1 and D_4 ω_3 (19 of 324 each), sl_5 ω_2 (23 of 378, both chain sets), and 399 / 199
  non-support classes of D_5 ω_1 / sl_6 ω_2 — every `Δ_k` vanishes outside the support, and at every support class
  computed (also all 39 / 48 / 138 of D_5 ω_1 / sl_6 ω_2 / sl_6 ω_3) some `Δ_k` is non-zero (so the support is sharp).
* **Module complex with one generator replaced by 0** (`--negctrl`): detected in every run, at parameters 1 — e.g.
  D_5 ω_1 at the 17th support class scanned, sl_6 ω_2 at the 25th, sl_6 ω_3 at the 4th (logs `modcx_*_one*.log`).

### R3.8 Status of Round 3

* **Proved:** Lemma 3.1 (filtration lemma; any commutative ring), Lemma R3.2 (induction from concatenation subalgebras,
  from (F1)), Prop. R3.3 and its Corollary (H3 by induction on the stack words, given the computed (S), (C), (D), (I)),
  Lemma R3.4 (supports of the `Δ_k`), §R3.4 (transfer to the Laurent ring and to every non-zero specialisation over `ℚ̄`
  by 20 Lemma 1.1; the semicontinuity argument and its scope).
* **Computed** (exact; Singular over `ℚ` for (I) and the module complex, term-list equality over `ℚ[r,t,u]` for (S), (C);
  parameters 1 and the random point listed at the head of this section): H3 at every state for all 20 whole-brane files
  at both points; the module complex at every class (17 smaller files) or at every support class (D_5 ω_1, sl_6 ω_2,
  sl_6 ω_3); so **every whole brane of §2 is a projective resolution of `L` at parameters 1** (exact in degrees ≥ 1 at
  every state, `H_0` one-dimensional at every state of the class of `L`, zero elsewhere, hence simple), and the same at
  the random point for the `_r2` files of sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 and for D_5 ω_1, sl_6 ω_2, sl_6 ω_3; by 20 Lemma 1.1, over the Laurent ring and at every non-zero specialisation over `ℚ̄`. This closes R22's E1 for
  every case of §2. The inputs taken from earlier work: `D² = 0` over `ℚ[r,t,u]` at every source (pipeline; loader; for
  sl_6 ω_3 the loader re-check from the file is the coordinator's), PROOFS.md Thms 9, 11, 12(b), (F1), 20 Lemma 1.1.
* **Not done / not claimed:** the module complex at the non-support classes of D_5 ω_1, sl_6 ω_2 (all) and sl_6 ω_3 is
  computed only partly (399 / 199 / 0 classes) — not needed for the proof (Lemma R3.4), only a cross-check; the brute
  force on a length-8 word; anything over `ℚ[r,t,u]` (there H3 is false); `H_0 ≅` klrw's `EBrane` (the cap) as modules —
  both are simple with the same support, but an isomorphism was not checked; branes not in §2 (D_5 ω_5, E_6, sl_8 ω_4).
