# 34. Joint propagation of the quadratic relations (front 34)

## REVISION NOTES (after R34)

*Fixer for the referee report `R34_referee.md`, started 2026-12-03 ≈ 16:38 (machine clock). Every changed passage below is
marked "[after R34]". Results that are the referee's, not the author's, are labelled **[computed by the referee]** or
**[proved by the referee]** and cited to `R34_referee.md` (section) and its scripts `checks/R34_*.py` / logs
`checks/R34_logs/`; they were not re-derived here. Before quoting a number the fixer read the corresponding log.
Withdrawn or weakened statements are kept in place, marked; nothing was deleted. No git command was run (statements
about commits are the referee's, R34 §3.2). Only this file was edited; new files: `checks/34_data/pred_P34_7.txt`, the
logs `checks/34_logs/{prop,verify}_A5_w3_scratch.log` and the data `checks/34_data/recon_A5_w3_scratch.json.gz` of the
one run of item 1. The scripts `34_*.py` were run as committed, not changed. Status of each item of the repair list
(R34 §8; numbered as there) — ticked off as done:*

* R1 (reproducibility of the sl_6 ω_3 result; "computed" wording) — **applied, option (a)** (run from scratch with the
  committed code). Prediction P34.7 written and hashed before the run (file mtime 16:41:30, run start 16:41:43; hash in
  the log). **Outcome: complete without branching, every part of P34.7 held** — `34_logs/prop_A5_w3_scratch.log`
  (watchdog exit 0 after 2702 s, peak 5.03 GB): round 0 66 836 / 87 600 bits pinned, round 1 all bits and 455 `D`'s,
  rounds 2–3 the remaining 182 `D`'s; all admissible sets affine; existence at 258 890 / 258 890 pairs;
  `verify_A5_w3_scratch.log` (exit 0): equal to the stored `R` up to an arrow sign change; read-only comparison: bit for
  bit and `D` for `D` equal to `recon_A5_w3_bb`. Written up in §4.2′; the "computed by which code" statement and the
  lost code versions in §4.2 (baseline `34_lib.py` lost; baseline `34_prop.py` only in the scratchpad, hash recorded);
  conclusion wording in §0, §4.2, §4.4 (D_5 ω_5: computed by the code as it stood at the run; the current
  `34_prop.py` is newer — mtime 2026-12-03 12:40:06 — a point R34 does not make), §8 "Computed", "Not checked". Option
  (b) (committing the baseline's code) is not the fixer's to do (no git); the backup's path and hash are in §4.2. The
  STATUS row is not this fixer's file.
* R2 (hypotheses) — **applied** (§8 "Conjectural inputs": the old list kept, a complete list added — (H1), (H2),
  (H3) with Rule 32.8's own inputs (Prop. 32.4, `Φ ≠ 0` at inversion arrows, the stored `g_T`, Lemma 32.0), (H-λ),
  (H-span) "the 2-cycles span `B_2(T,T)`" at the uncovered types, (H-pos) positivity and `[q^1]C′ ≤ 1` — each with
  where it is used and its status; pointers in §0 "What is proved and what is assumed", §2 "Hypotheses used", §7).
  Checked by the fixer: that the referee's numerical check of (H-span) includes the diagonal (`R34_cartan_vs_r31.py`
  docstring "T = V included"; log `cartan_vs_r31.log`: 0 mismatches in all seven cases); that `34_prop.py`'s
  `process_bounded` uses `C.dimD[X]` (the number fixed by (H-span)).
* R3 ("products-free") — **applied** (§1.4: corrected statement, the old sentence kept; every other occurrence to be
  read in the corrected sense, the main ones marked: §0, §2 "Input" and (iii) — "no product of arrows" withdrawn —,
  §3, §7). Counts verified in `34_logs/rule_*.log` ("covered: with inversion arrows"): D_5 ω_5 344 / 930 (= the
  referee's), sl_6 ω_3 108 / 463 (not given by the referee; fixer's reading), all-whole cases 0 / 10 / 16 / 88 / 71.
  The composite is at `34_rule.py` line 118 (`R.comp(Phi(T, U, M), Phi(U, T, MU))`). The STATUS row is not this
  fixer's file and was not edited.
* R4 (non-affine sets; 426 838) — **applied** (§4.4 "The run that decided it": count corrected and the exactness
  caveat with the referee's exact re-decision at the ten listed pairs; round-0 bullet; §0 D_5 ω_5 and Rule G bullets;
  §8 "Computed"). Verified: `prop_D5_w5.log` "stats" (414 243 + 21 = 414 264 exact; 12 574 bounded, all affine);
  `prop_D5_w5_v{1,2}*.log` round 0 (394 461 affine + 15 not; 11 644 bounded); `R34_logs/nonaff_D5_w5.log` (ten pairs,
  "EXACT admissible classes 3 -> NOT AFFINE", 22–24 bits, gauge 12–13, quotient 10–11, `R′` admissible; exit 0).
* R5 (§4.1: 54 537 / 85 981) — **applied** (§4.1, old sentence kept and marked). Verified in `prop_A5_w3.log`:
  "round 0 done: … pinned bits 54537 / 87600" and "round 1: … pinned bits 85981 / 87600".
* R6 (one-line corollary for Rule G) — **applied** (§0, Rule G bullet). The argument is the referee's (R34 §5.4).
* R7 (predictions) — **applied**: P34.2 untested at D_5 ω_5 (note under P34.2; checked: every `prop_D5_w5*.log`
  header has `--bounds`); P34.3(i) "void" corrected to "not run; as written it would not have been detected (gauge
  change)" (checked against the text of `pred_P34_3.txt`, which carries the gauge caveat); P34.6(d) has no record
  (checked: no hash in `flip_*.log`; starts 12:41:12 / 12:41:21); blind status of every prediction in a new paragraph
  after P34.7, copied from R34 §3.2 (git facts are the referee's; the fixer re-checked file times and the hash line of
  every `--pred` log).
* R8 (§6) — **applied in part**: the single flips are now described as a rigidity test of `R′`, not of the procedure
  (§6, §3); the referee's assessment of every control added (§6 summary). **Not applied:** logging the D_4 ω_1 flip
  run and the verifier controls — a new run outside the fixer's brief (one run only); noted in §6 and §8.
* R9 (optional controls: wrong `D` at D_5 ω_5, `--no-rule`) — **not applied**, same reason; noted in §6 and §8.
* (also) "Proved by the referee, not by me" and "Confirmed independently by the referee" — **added** to §8 (before
  "Computed"), each item with its pointer to R34 and its log. Every number quoted was re-read in `R34_logs/`
  (`region_A5_w3_r0.log`: 7132 free bits, 30 386 + 642 = 31 028 pairs, 53 400 equations, 362 = image(H), `H` 1482,
  28 / 28; `region_A5_w3_r1.log`: 29 244, 1500, `H` 2620, 229 328 equations; `region_D5_w5_r2{,_slicerefine}.log`:
  34 264, 1925 / 1915, `H` 3545, round 1 dim 10 and 121 `D`'s, round 2 dim 0 and 10 `D`'s, 373 663 equations,
  131 / 131; `recon_*_all.log`: 258 890, 491 348, 12 652, 19 724, 78 664 + 1120, 136 590 + 1630, 5924, 10 218;
  `x37_*.log`: 56 028, 113 296, ranks 10 523 / 17 830; `slice_sizes.log`: 9019, 12 396, 10 139, 14 026). Also
  added (not on the numbered list): §3's slice sizes confirmed by the referee and its brute-force confirmation of three
  all-whole cases; §5 the CPU-time and elimination-bound caveats of R34 §5.7.

## RESUME NOTES (keep current)

### CURRENT STATE [after R34] (fixer, updated 2026-12-03 17:29 by `date`)

* **Revision after R34 done; nothing of the fixer's is running.** Every item of R34 §8 is applied except R8 (logs of
  the D_4 ω_1 flip run and the verifier controls) and R9 (optional controls), which need new runs outside the fixer's
  brief — see REVISION NOTES.
* **From-scratch sl_6 ω_3 run DONE** (16:41:43–17:26:45): from `experiments/cup_brane`, `caffeinate -i python3
  proofs/checks/22_watch.py --mem-gb 8 --timeout 28800 --log proofs/checks/34_logs/prop_A5_w3_scratch.log -- sage
  -python proofs/checks/34_prop.py A5_w3 --bounds --branch 6 --tag scratch --pred P34_7` (exit 0, 2702 s, 5.03 GB;
  COMPLETE, no branching), then `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log
  proofs/checks/34_logs/verify_A5_w3_scratch.log -- python3 proofs/checks/34_verify.py A5_w3 --tag scratch` (exit 0;
  EQUALS stored up to arrow signs). §4.2′. To regenerate: the same two commands.

### CURRENT STATE (updated 2026-12-03 12:42; superseded by the block above)

* **D_5 ω_5 DONE**: the 06:46 run finished by itself (log `34_logs/prop_D5_w5.log`, wall 15 011 s — mostly machine
  sleep; 5.56 GB): COMPLETE (1630/1630 D, 148 092/148 092 bits, freedom 0), existence at all 491 348 pairs, verify
  EQUALS stored up to arrow signs (`34_logs/verify_D5_w5.log`). §4.4.
* 12:40 P34.6 written (`34_data/pred_P34_6.txt`, SHA-256 5aee8e34…d1a8). Controls done: sl_5 ω_2 non-gauge wrong D
  (0,18) DETECTED (`34_logs/ctl_A4_w2_wrongD_nongauge.log`); single flips on the sl_6 ω_3 / D_5 ω_5 reconstructions all
  detected (`34_logs/flip_{A5_w3,D5_w5}.log`).
* Control batch `sh proofs/checks/34_batch_controls.sh` (12:41–14:39): sl_6 ω_3 wrong D (7,17) detected in round 1;
  wrong `[q^3]C′` at (1003,2) detected in round 0 at source 1003 (run stopped by me after the detection, 14:39). Added
  `checks/34_gaugecheck.py` (gauge criterion, §6).
* **FINAL (14:45): nothing of mine is running. Front 34 handed back.** Not done: P34.3(iii) (`--no-rule`), wrong-input
  controls on D_5 ω_5, a from-scratch sl_6 ω_3 run with step 2′.
* Then: §6, final notes, hand-back.
* 13:15 the coordinator's session restarted; 13:17 resumed. The control batch was unaffected (round 0 of the wrong-D
  run, ~35 CPU-min, no outcome yet). Renamed the two logs with `_local` in their names (git-ignored):
  `prop_D5_w5_v2_stopped_slow_loc.log`, `prop_D5_w5_v3_stopped_loc_too_weak.log`; scratch test `t_local.py` →
  `t_locpin.py`; references updated.

### CURRENT STATE as of 2026-12-03 06:47 (superseded)

* **Cause of the lost runs since 16:45:** the machine sleeps after one minute of idle time; jobs stall while the
  watchdog's wall clock keeps counting. Every long job is now wrapped in `caffeinate -i` (coordinator's instruction).
* **RUNNING (mine, alone), started 06:46:** `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 21600
  --log proofs/checks/34_logs/prop_D5_w5.log -- sage -python proofs/checks/34_prop.py D5_w5 --bounds --branch 8
  --elim-every 100000 --cap 12 --compress --elim-once-per-round --load-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl
  --pred P34_5`, then (same shell) `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log
  proofs/checks/34_logs/verify_D5_w5.log -- python3 proofs/checks/34_verify.py D5_w5`. If it dies: rerun exactly this
  (from `experiments/cup_brane`).
* **After 20:50 (2026-12-02):** the 16:43 job got only ~8 CPU-minutes in 7.7 h (machine asleep); stopped by me 00:34,
  log `34_logs/prop_D5_w5_v5_stopped_machine_asleep.log` (only the checkpoint load). Light controls on sl_5 ω_2 run
  02:35–02:48 (`34_logs/ctl_A4_w2_{wrongD,wrongc3}.log`, §6): the wrong `[q^3]C′` was detected (empty admissible set at
  the pair); the "wrong D(0)" (2-cycle through type 2 flipped) was NOT detected — and is not wrong up to gauge: `{0}` is a
  singleton matroid component of `D(2)`, so that flip is a gauge change; the run reconstructed `R` equal to the stored
  one up to signs (`34_verify.py A4_w2 --tag ctl_wrongD`). A non-gauge flip is needed for that control (types 18 or 31
  of `N(0)`, where 0 lies in a component of size ≥ 2).

### State at 20:50 on 2026-12-02 (superseded by the block above)

* **Done:** all-whole validation (P34.1 held, §3); sl_6 ω_3 baseline stalled (§4.1), sl_6 ω_3 with `--bounds`
  COMPLETE and EQUAL to stored up to arrow signs (§4.2); C′ (all seven), Rule 32.8 (all seven), ±1-uniqueness (all
  seven). D_5 ω_5: round 0 done and checkpointed (`SCRATCH/34_parts/round0_D5_w5_bounds.pkl`, SCRATCH = the session
  scratchpad `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`).
* **RUNNING (mine, alone):** pid 48555 under the watchdog (pid 48554), started 16:43, wall-clock timeout 28 800 s (four
  hours of it lost to the sleep), log `checks/34_logs/prop_D5_w5.log`; afterwards the same shell runs
  `34_verify.py D5_w5` into `checks/34_logs/verify_D5_w5.log`. (Another agent's job `35_logs/lead_D5_w5` also runs; not
  mine, not touched.)
* **Exact resume command if it dies** (from `experiments/cup_brane`):
  `python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 28800 --log proofs/checks/34_logs/prop_D5_w5.log -- sage -python
  proofs/checks/34_prop.py D5_w5 --bounds --branch 8 --elim-every 100000 --cap 12 --compress --elim-once-per-round
  --load-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl --pred P34_5`, then
  `python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log proofs/checks/34_logs/verify_D5_w5.log -- python3
  proofs/checks/34_verify.py D5_w5`. (If the checkpoint is gone: the same without `--load-round0 …` but with
  `--save-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl`; round 0 then takes ~45–55 min.)
* **Still to do after it:** negative controls `sh proofs/checks/34_batch_controls.sh` (sl_6 ω_3; ~1–1.5 h, one job at a
  time), §4.4 (D_5 ω_5 result), Status section, final report.

### History (chronological; clock times of the machine, checked against the watchdog headers of the logs)

- 2026-12-02 ~09:20: started. Read README_FOR_PROVERS, STATUS rows 26/31/32/33, 31, R31, R32, and the code
  R31_lib, R31_ruleg, R31_diag, R32_combo, R32_rule, R32_lib (headers), R26b_comb, R31_cartan.
- 09:33 written `checks/34_cartan.py` (C' mod q^4 from the states, R26b's series code; no product) and
  `checks/34_batch_cartan.sh`; batch started (from `experiments/cup_brane`: `sh proofs/checks/34_batch_cartan.sh`,
  skips finished cases; logs `checks/34_logs/cartan_*.log`, data `checks/34_data/cartan_*.json.gz`).
  Six cases done (sums equal R31's: arrows, sum [q^2], sum [q^3]); D5_w5 running (~15 min).
- Written `checks/34_rule.py` (Rule 32.8 at whole types, saves D_rule; R32_lib imported read-only).
- 09:49 cartan batch DONE (all seven). `34_rescale.py` run on all seven (logs `34_logs/rescale_*.log`): +-1
  normalisation unique in all seven, new for sl_6 w3 (12 652) and D_5 w5 (19 724).
- Written `checks/34_lib.py`, `34_prop.py` (propagation), `34_verify.py` (verification only, reads R31_data);
  tested on A3_w2 (complete, equals stored up to signs; verifier controls detected). Prediction P34.1 written
  (`34_data/pred_P34_1.txt`).
- 09:49 RUNNING: `sh proofs/checks/34_batch_rule.sh` (from experiments/cup_brane; Rule 32.8 at all whole types, all
  seven cases, skips finished; logs `34_logs/rule_*.log`, data `34_data/rule_*.json.gz`; A5_w3 ~15 min, D5_w5 ~50 min).
- 09:50–09:56 P34.1 runs: A3_w2, A4_w2, D4_w1, D5_w1 complete and EQUAL to stored up to signs (logs
  `34_logs/prop_*.log`, `verify_*.log`). P34.2 written 09:52 (`34_data/pred_P34_2.txt`).
- Rule overlap (recorded): `prop D5_w1` (224 s, 0.63 GB) ran while `rule A5_w3` (0.3 GB, ~16 min) was running — two
  jobs of "a few minutes" at once. Then the batch shell was stopped by me (kill of my own `sh 34_batch_rule.sh`, pid 322)
  so that `rule D5_w5` does not start by itself; `rule A5_w3` continues alone (pid 2312).
- ~10:00 added `--partial` (gauge also preserves the partial-rule subspaces) and `--oracle FILE` (extra input from the
  stored truth, labelled NOT products-free; writer `34_oracle.py`) to 34_prop; written `34_flip.py` (single-flip
  rigidity control on a reconstruction).
- **Network interruption ~10:15; resumed 10:36** (coordinator's message). `rule A5_w3` had finished by itself
  (exit 0 after 1303 s, 0.32 GB; data `34_data/rule_A5_w3.json.gz` 10:13): certificate holds at all 463 covered types;
  at uncovered whole types the partial rule (whole-neighbour 2-cycles span `B_2(T,T)`) holds at 297 of 540.
  Nothing of mine running at 10:36. Files up to ~10:00 were committed by the coordinator.
- 10:37–10:44 prop/verify A5_w2: complete, EQUAL (P34.1 held in all four test cases; §3).
- 10:44 first A5_w3 run started; P34.3 (controls) written 10:44. **10:50 that run was stopped by me in round 0**
  (log kept: `34_logs/prop_A5_w3_v1_stopped_solverbug.log`; no outcome had been read beyond round-0 progress lines):
  a unit test of the GF(2) solver (`SCRATCH/34_parts/t_solver*.py`, against brute force and sage) showed that
  `free_dim` was wrong and the residual RREF was not maintained correctly (sound — every row a valid consequence — but
  pinned-bit detection could be incomplete). Fixed: residual elimination by M4RI (sage), compaction of the residual to
  its RREF, periodic elimination every 100 sources; tests now 300/300 and 200/200. The all-whole runs were not affected
  in substance (their residual was empty: every bit was pinned by the union-find alone; free_dim 0 is then correct).
- 10:53 second start; **stopped by me at 10:56** (elimination too slow: the dense RREF rows were extracted into python;
  log `34_logs/prop_A5_w3_v2_stopped_slow_elimination.log`, round-0 progress only). Fixed: the RREF stays in C (M4RI;
  only rank and rows with ≤ 2 unknowns are read), residual keeps the sparse original equations; elimination every 300
  sources. Tests 300/300, 200/200 again.
- ~10:58 third start; **stopped by me after 33 min** (round 0 at ~600 sources; M4RI's "m4ri" echelon on ~170k x 78k
  too slow, peak 5.2 GB; log `34_logs/prop_A5_w3_v3_stopped_slow_m4ri.log`; progress lines only: at 300 sources
  10 124 of 87 600 bits pinned, residual rank 41 879). Fixed: peeling (2-core) before the dense elimination, PLE
  algorithm, and exact pinning by back-substitution (every residual root as an affine function of the free variables;
  peeling alone loses pinning information — found by the unit test, 6/200 failures, fixed: 0/200, 0/300, 3 large
  tests exact against sage).
- 11:30 fourth start; **stopped by me at 11:50** (the elimination at 600 sources ran > 12 min, 5.4 GB, batches of
  stacked PLE; log `34_logs/prop_A5_w3_v4_stopped_slow_batches.log`; at 300 sources: pinned 10 124 — the same number as
  the third run, now with exact pinning, so the low pinning is genuine at that stage, not a solver artefact). Fixed:
  duplicate residual equations dropped, one PLE on the whole core when it fits in 3 GB, elimination every 400 sources.
  Added option `--bounds` (step 2′ in §2; NOT used in the baseline run).
- 12:20 fifth run DONE: STALL (1092/1120 D known, 858 bits unpinned, sign freedom 4); determined part agrees with
  stored (§4.1). 34_prop.py restructured (Engine class; `--resume RECON`, `--branch K`, bounds applied in rounds;
  backup of the previous version `SCRATCH/34_parts/34_prop_v1_backup.py`); tested on A3_w2. P34.4 written 12:24
  (`34_data/pred_P34_4.txt`, SHA-256 d79dd516…aac).
- 12:25 RUNNING detached: `python3 proofs/checks/22_watch.py --mem-gb 7 --timeout 14400 --log
  proofs/checks/34_logs/prop_A5_w3_bb.log -- sage -python proofs/checks/34_prop.py A5_w3 --resume
  proofs/checks/34_data/recon_A5_w3.json.gz --bounds --branch 6 --tag bb --pred P34_4` (from experiments/cup_brane).
- 12:25 extended run DONE in 45 s: COMPLETE (all bits pinned by the bounded pairs, all 28 remaining D certified),
  existence at all 258 890 pairs, verify: EQUALS stored up to arrow signs (§4.2).
- P34.5 (D5_w5, from scratch with `--bounds --branch 8`) written 12:25 (`34_data/pred_P34_5.txt`, SHA-256
  d506119e…7520), before any rule/prop run on D5_w5.
- 13:01 rule D5_w5 DONE (2114 s, 0.42 GB): certificate at all 930 covered types (344 with inversion arrows); partial
  rule at 458 of 624 uncovered whole types. `34_lib` elimination extended by weight-2 merging (structured elimination;
  tests 0/300, 0/200, 3 large exact). 
- 13:01 first D5_w5 run (`--bounds --branch 8 --elim-every 2000`): round 0 done after 2646 s (491 348 pairs; 12 574
  waiting; residual 586 457 equations; **15 admissible sets NOT affine** — affine hull used, valid; no inconsistency);
  then **KILLED by the watchdog at 8.02 GB** in the global elimination (batched PLE on ~130k columns), 3715 s; log
  `34_logs/prop_D5_w5_v1_killed_mem.log`. No outcome beyond round 0.
- Added: `--local MAXEQ` (sound local pinning: exact analysis of the subsystem of <= MAXEQ residual equations reachable
  from the bits needed by the certificate, then a sweep over all unpinned bits; tested: pins ⊆ global pins, values
  right, 3 large tests complete), `--save-round0/--load-round0` (pickled round-0 state in SCRATCH/34_parts),
  `--stop-on-inconsistency` (controls).
- 14:06 RUNNING detached: `python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 28800 --log
  proofs/checks/34_logs/prop_D5_w5.log -- sage -python proofs/checks/34_prop.py D5_w5 --bounds --branch 8 --elim-every
  100000 --local 4000 --save-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl --pred P34_5`, then `34_verify.py D5_w5`.
  If interrupted after round 0: rerun with `--load-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl` instead of
  `--save-round0 …` (same other options).
- 15:01 round 0 of the second D5_w5 run done (identical numbers to the first: deterministic), checkpoint written
  (42 MB). 15:01–15:38 local pinning without visible progress (subsystems uncapped inside a BFS layer: roots of large
  union-find classes pulled in very many equations); **stopped by me at 15:38**, log
  `34_logs/prop_D5_w5_v2_stopped_slow_loc.log` (renamed from `…_slow_local.log` on 2026-12-03 13:17: `_local` names are git-ignored). Fixed: strict cap of the subsystem size, progress lines; batched
  global elimination now in one re-used matrix (constant memory; tested).
- 15:39–15:46 third D5_w5 run (from the checkpoint, `--local 4000`): local pinning too weak — only 5176 roots
  newly pinned, 117 810 bits still unpinned; **stopped by me** (log `34_logs/prop_D5_w5_v3_stopped_loc_too_weak.log` (renamed from `…_local_too_weak.log` for the same reason)).
  Structure of the round-0 residual (scratch analysis `SCRATCH/34_parts/t_core.py`, log `t_core.log`): 586 457
  equations of length 3–17 on 108 085 roots, every root in ≥ 7 equations (so no peeling/merging possible); a dense
  core of 6.3·10^10 bits (7.9 GB). Added `--compress` (rows = random GF(2) combinations of the equations, each equation
  in 3 of `nc + 4000` rows: SOUND — every row a valid equation — but pins may be missed, the reported freedom is an
  upper bound; tested) and `--elim-once-per-round`.
- 15:47 RUNNING detached: `python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 28800 --log
  proofs/checks/34_logs/prop_D5_w5.log -- sage -python proofs/checks/34_prop.py D5_w5 --bounds --branch 8 --elim-every
  100000 --compress --elim-once-per-round --load-round0 SCRATCH/34_parts/round0_D5_w5_bounds.pkl --pred P34_5`, then
  `34_verify.py D5_w5` into `34_logs/verify_D5_w5.log`.
- 15:47–16:43 fourth D5_w5 run: the compressed elimination worked (510 s; two passes; the residual shrank from 108k to
  78k roots), but round 1 then spent > 45 min without output in the 7214 deferred pairs (cap 2^16); **stopped by me**
  (log `34_logs/prop_D5_w5_v4_stopped_slow_deferred.log`). Added progress lines for deferred pairs.
- 16:43 RUNNING detached: the same command with `--cap 12` (log `34_logs/prop_D5_w5.log`), then `34_verify.py D5_w5`.
- 16:45–20:40 the machine slept (network interruption); resumed 20:45 (coordinator's message): the 16:43 job was
  still running, having used ~4 min of CPU. Files up to ~16:40 committed by the coordinator.
- *Older notes kept below for the record (written out of order earlier in the day; superseded by the entries above):*
- (done) 12:26 `rule D5_w5` (`python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 10800 --log
  proofs/checks/34_logs/rule_D5_w5.log -- sage -python proofs/checks/34_rule.py D5_w5`, ~50 min). NEXT: `python3
  proofs/checks/22_watch.py --mem-gb 7 --timeout 21600 --log proofs/checks/34_logs/prop_D5_w5.log -- sage -python
  proofs/checks/34_prop.py D5_w5 --bounds --branch 8 --elim-every 2000 --pred P34_5`, then `34_verify.py D5_w5`.
- Fifth run, progress (log): 400 sources: pinned 10 931 / 87 600, residual rank 53 377, core 99k x 47k, elim 171 s;
  800 sources: pinned 17 472, rank 58 079, core 215k x 58k, elim 552 s, no inconsistency, all admissible sets affine.
- 11:51 fifth start (baseline, P34.2 as predicted: no `--bounds`, no `--partial`), RUNNING detached (no task
  notification): `python3 proofs/checks/22_watch.py --mem-gb 7 --timeout 14400 --log proofs/checks/34_logs/prop_A5_w3.log
  -- sage -python proofs/checks/34_prop.py A5_w3 --pred P34_2`, then `34_verify.py A5_w3` into `verify_A5_w3.log`.
- (third start command) prop + verify A5_w3 (`python3 proofs/checks/22_watch.py --mem-gb 6 --timeout 14400 --log
  proofs/checks/34_logs/prop_A5_w3.log -- sage -python proofs/checks/34_prop.py A5_w3 --pred P34_2`, then
  `python3 proofs/checks/34_verify.py A5_w3` into `34_logs/verify_A5_w3.log`). If interrupted: rerun both (from
  experiments/cup_brane). 34_prop must now run under `sage -python` (M4RI).
- ORDER from here (one job at a time): rule A5_w3 (DONE) -> prop/verify A5_w2 (DONE) -> prop/verify A5_w3 -> rule D5_w5
  (`python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 10800 --log proofs/checks/34_logs/rule_D5_w5.log -- sage
  -python proofs/checks/34_rule.py D5_w5`, ~50 min) -> prop/verify D5_w5 -> controls.

## Question

In the two stored triple-colour cases sl_6 w3 and D_5 w5: can the full quadratic relation
space R of B be determined up to gauge from the combinatorial input alone (types, states,
arrows, graded Cartan matrix C' through degree 3), without any stored product of arrows?

## 0. Answer (kept current; details in §§3–4)

* **sl_6 ω_3: yes** — in the precise sense of §1.4: with the input of §2 (C′ mod q⁴ from the states, the shapes of
  Conj. 31.3 with ±1 coefficients, Rule 32.8 at the 463 covered types) the set of all candidate relation spaces
  satisfying `dim A_3 = [q^3]C′` at every pair is **one orbit of the arrow-sign group** [after R34 (R34 §5.2): precisely,
  any two elements of `S` differ by an arrow sign change, necessarily in the subgroup `G₀` preserving Rule 32.8's
  spaces — only `G₀` acts on `S`]; its point `R′` was computed
  (all 87 600 signs, all 1120 diagonal spaces including the 117 complements), satisfies every degree-3 number, and
  **equals the stored `R` up to an arrow sign change** (verified separately). This needs the rank-interval step 2′
  (§2), added after the procedure as first predicted (P34.2) had stalled with 28 unknown diagonal spaces and a
  4-dimensional sign freedom (§4.1); with it, everything is determined without branching (§4.2).
  **[after R34] Status of this conclusion:** `S ∩ slice = {R′}` was *computed* — every step a valid deduction (proved by
  the referee, R34 §1) — by the code of `34_prop.py` / `34_lib.py`. As first reported (§4.2) it resumed deductions made by
  earlier code versions that are **not in the repository** (the baseline's `34_lib.py` is lost; its `34_prop.py`
  survives only in the scratchpad; §4.2). It has now been **reproduced from scratch with the committed code** (§4.2′,
  P34.7: complete without branching in 45 min, 5.03 GB; existence at all 258 890 pairs; equal to the stored `R` up to an
  arrow sign change; bit for bit equal to the earlier `R′`). Independently, the referee confirmed existence and equality
  at every pair, and uniqueness on regions around the 28 stall types (§8).
* **D_5 ω_5: yes**, in the same sense: with the same input (Rule 32.8 at 930 covered types) and step 2′, the candidate
  set is one sign-orbit; its point (148 092 signs, 1630 diagonal spaces including the 76 complements) satisfies every
  degree-3 number and **equals the stored `R` up to an arrow sign change** (§4.4) [after R34: computed by the code of
  `34_prop.py` / `34_lib.py` as it stood at the run (2026-12-03 06:46), continuing a round-0 checkpoint written by the
  14:06 code of 2026-12-02; the current `34_prop.py` was modified afterwards (mtime 2026-12-03 12:40:06), so that run's
  `34_prop.py` was not byte-identical to the committed one — not compared by the fixer; existence, equality and
  regional uniqueness confirmed independently by the referee, §8]. The exact elimination did not fit in
  8 GB; a sound random-compression elimination was used, and because it nevertheless ended with everything pinned, the
  conclusion is exact (§4.4, "In which sense"). 21 admissible sets were not affine (affine hulls used, valid).
  **[after R34]** As computed, "not affine" came from one-sided modular ranks (supersets), so it was not exact; the
  referee re-decided the ten pairs listed in the log exactly: 3 admissible classes each, not affine (R34 §2.5; §4.4
  below). The other 11 were not re-decided. "21 of the 426 838" in §4.4 should read "21 of the 414 264 exact sets".
* **Rule G** (signs from `[q^3]C′` given the diagonal spaces) is thereby confirmed globally in both triple-colour
  cases as part of the joint problem (R31 had it in four multiplicity-two cases only) — but its "linearity" observation
  fails in D_5 ω_5 (21 non-affine admissible sets).
  **[after R34] Why the joint result gives Rule G (the one-line corollary, R34 §5.4):** let `b` be a sign vector that
  has the same diagonal spaces as `R′` at every type and satisfies `dim A_3 = [q^3]C′` at every pair; then `b ∈ S`,
  so `b = g·R′` with `g ∈ G₀`; and `g` maps the `D`'s of `R′` to those of `b`, which are the same, so `g` preserves
  every `D(T)` of `R′`. Hence the sign set with all `D(T)` fixed at `R′`'s (= the stored ones up to signs) is one orbit
  of the group of sign changes preserving all `D(T)` — which is Rule G for these diagonal spaces. **"Fails
  linearity"** is meant in R31's sense (the per-pair admissible sets are not all affine); as computed it rested on
  modular supersets, and it is now established exactly at 10 pairs by the referee (R34 §2.5; §4.4).
* All-whole cases (validation): the procedure reconstructs `R` up to signs in all five (§3), including the first global
  test of Rule G on sl_6 ω_2.
* **The five sub-questions of the brief, in one line each:** (1) unknowns, gauge and the checkable statement: §1
  (effective gauge = arrow signs, by the uniqueness of the `±1` normalisation, now computed in all seven cases; arrows
  at complements carry no normalisation beyond it; non-`±1` coefficients occur only in the diagonal spaces);
  (2) procedure: §2 (slice, exact sign equations, certificate, step 2′), stall and its cure: §§4.1–4.3; (3) verified
  against the stored relations in all seven cases: §§3, 4.2, 4.4; (4) negative controls: §6; (5) algorithm with its
  hypotheses: §7, cost at D_6 ω_6: §5.
* **What is proved and what is assumed.** "The candidate set is one sign-orbit" is an exact computation (every step a
  valid deduction; §§1.4, 2, 4.4) about the class of relation spaces with the shapes of Conj. 31.3 and `±1` off-diagonal
  coefficients. That the *true* `R` of `B` lies in that class with Rule 32.8's `D(T)` at the covered types — so that
  `R′ ≅ R` follows without any product [after R34: read "without any stored product or `klrw` multiplication"; Rule
  32.8 composes push–pull operators at inversion arrows, §1.4] — rests on Conj. 31.3, on `dim A_3 = [q^3]C′` for `B`, and on Rule 32.8 with its
  normalisation (all computed in the seven cases, conjectural in general; §7) [after R34: this list was incomplete — the
  complete list of conjectural or computed inputs, with where each is used, is in §8 "Conjectural inputs"; it adds
  (H-λ), "the 2-cycles span `B_2(T,T)`" at the types Rule 32.8 does not cover, positivity with `[q^1]C′ ≤ 1`, and Rule
  32.8's own inputs]. The comparison with the stored `R`
  (made only after the reconstruction, `34_verify.py`) confirms it in both cases. Uniqueness of the `±1` normalisation
  in both cases: §1.5.

## 1. Set-up: unknowns, gauge, and what "determined up to gauge" means

Notation as in 31 and R31: `B = End(⊕_T P′_T)^op`, quiver `Q` with vertices the types `T` and one arrow `α_TU` for each
pair with `[q^1]C′_TU = 1` (at most one, (F5) of 26 §7.1, computed in the seven cases; `C′` symmetric, so the quiver is
symmetric), `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`, `A = T_{B_0}(V)/(R)` the quadratic algebra. `R = ⊕ R(T,V)`.

**1.1 The gauge group (all of it).** Since `dim e_T V e_U ≤ 1`, a graded automorphism of `T_{B_0}(V)` fixing every
`e_T` is a rescaling `α ↦ λ_α α`, `λ ∈ (ℚ^×)^{arrows}`, and quadratic algebras on `Q` are isomorphic (by an isomorphism
fixing the vertices and the grading) iff their relation spaces are in one orbit of this torus `𝒢`. [proved: elementary]
So "`R` determined up to gauge" means: determined up to the action of `𝒢`. (Isomorphisms permuting the vertices are not
needed: the types are labelled by the input.)

**1.2 The `±1` normalisation and the residual gauge.** By the invariant form of Conjecture 31.3 (R31 §1.2) there is a
`λ ∈ 𝒢` after which every off-diagonal coefficient is `±1`; the canonical arrows are one such choice in all seven cases
[computed, R31 §1.1: 87 600 / 148 092 ratios in sl_6 ω_3 / D_5 ω_5, all of absolute value 1 — complement arrows
included]. The subgroup `𝒢_±` of `𝒢` preserving "all off-diagonal coefficients `±1`" contains the vertex rescalings
`α_TU ↦ μ_T α_TU μ_U^{-1}` and a common scalar (both act trivially on `R`: every 2-path of a block `(T,V)` is multiplied
by the same `μ_T μ_V^{-1}λ²`) and the sign changes `(±1)^{arrows}`. Whether `𝒢_±` is *only* this (uniqueness of the
normalisation up to vertex rescaling, common scalar and signs) was computed by R31 in the five all-whole cases and not
in sl_6 ω_3, D_5 ω_5; it is a statement about the shapes alone (the system "`|ratio| = 1`" in `log|λ|` only depends on
which 2-paths share a block) and is checked here (§1.5). Given it, the **effective gauge on `R` in the `±1`
normalisation is the sign group `ε ∈ GF(2)^{arrows}`**, acting on an off-diagonal coefficient of the path pair
`(α_TUα_UV, α_TU₀α_U₀V)` by `(−1)^{ε_TU+ε_UV+ε_TU₀+ε_U₀V}` and on the diagonal space `D(T) ⊂ ℚ^{N(T)}` by the coordinate
signs `(−1)^{ε_TU+ε_UT}`. Vertex flips and the flip of all arrows act trivially.

**1.3 Near complement types.** Arrows into and out of complement types are not push–pull elements (32 does not apply);
in the products-free setting they carry no normalisation except the one above: their scale is fixed (up to the trivial
part) by "off-diagonal coefficients `±1`", and their sign is gauge. Concretely the unknowns of the problem are:
* one **absolute sign bit per off-diagonal coefficient** beyond the first of a block of shape (P) or (C) (31 §1.2) —
  *including* the blocks through complement types. Shapes from `(k, [q^2]C′)` by Conj. 31.3; in the `±1` normalisation
  no off-diagonal coefficient other than `±1` occurs (computed, R31), so the bits are all there is off the diagonal;
* the **diagonal relation spaces** `D(T) ⊂ ℚ^{N(T)}` (dimension `|N(T)| − [q^2]C′_TT`, known) at every type not
  covered by Rule 32.8. These are where the coefficients `2, ½, 3, 5/2, 4` live (R31 §5.2): they are not sign data
  and are not normalised away (R31 §1.2: they are invariants once the off-diagonal coefficients are `±1`, in the cases
  where the normalisation is unique). At covered types `D(T)` is given by Rule 32.8 *in the push–pull normalisation*
  `Φ_TU`; using it together with the `±1` normalisation needs `λ_TU = 1` (canonical arrow `= Φ_TU`) at the arrows between
  whole types, which is **computed** (32 §5, R32 §3: all 11 526 whole arrows of sl_6 ω_3; samples of D_5 ω_5), not
  proved — hypothesis (H-λ) below.

**1.4 The checkable statement.** Let `K₀` = the types whose `D(T)` is known from the input (Rule 32.8 at covered types;
`D = 0` or `D = ℚ^{N(T)}` where the dimension forces it). The **candidate set** `S` is the set of all
`(bits, (D(T))_{T∉K₀})` such that, with the shapes of Conj. 31.3 and `D(T)` from the input for `T ∈ K₀`,
`dim A_3(T,W) = [q^3]C′_TW` at every pair `(T,W)`. The group `G₀` of sign changes that preserve `D(T)` for all `T ∈ K₀`
acts on `S`. Choose an echelon basis of the image of `G₀` on the bits and let `F` be its pivot positions; every
`G₀`-orbit of bit vectors meets the **slice** `{b : b_F = 0}` exactly once [proved: the projection of `G₀`'s image onto
`F` is bijective]. **"`R` is determined up to gauge by the input" := `S ∩ slice` is a single point `R′`** (then
`S = G₀·R′`), and **"the procedure gives the truth" := the stored `R` lies in `G₀·R′`, i.e. `ε·R′ = R_stored` for some
arrow sign change `ε`** (`34_verify.py`; one affine GF(2) system in `ε`). This is checkable by exact computation, and
everything the procedure deduces is a deduction valid for every element of `S ∩ slice` (§2), so no step is a guess.
"Without products" here means: the input is `C′` mod `q^4` (from the states, `34_cartan.py`), the shapes, and Rule 32.8
(polynomial representation, `34_rule.py`); stored relations and products are read only by `34_verify.py`.
**[after R34: "without products" / "products-free" corrected; the old wording above and elsewhere in this file is kept
on record]** The accurate statement is: **no stored product and no `klrw` multiplication is used**. It is *not* true
that no product of arrows is computed: at every arrow with a same-colour inversion, Rule 32.8 (`34_rule.py`, line 118:
`R.comp(Phi(T, U, M), Phi(U, T, MU))`) evaluates the identity component of the composite operator `Φ_TU ∘ Φ_UT` in the
polynomial representation — a product of two push–pull arrows, computed in a faithful representation (R34 §1.10, §5.1).
Counts (logs `34_logs/rule_*.log`, "covered: with inversion arrows"): **344 of the 930 covered types of D_5 ω_5** (the
referee's count) and **108 of the 463 covered types of sl_6 ω_3** (fixer's reading of `rule_A5_w3.log`); in the
all-whole cases 0 / 34 (sl_4 ω_2), 10 / 143 (sl_5 ω_2), 16 / 124 (D_4 ω_1), 88 / 449 (D_5 ω_1), 71 / 561 (sl_6 ω_2).
Further inputs that are not "the combinatorics alone": the stored idempotents `g_T` of the whole types; and
`R32_lib.load_case` unpickles the part file *including* its stored `products` entry and then discards it (read, not
used — R34 §1.10; the docstring of `34_rule.py` says "dropped unread", which is inaccurate). The decisive runs used no
`--oracle` and no `--partial` (watchdog headers; confirmed by R34 §1.10). **Every occurrence of "products-free" /
"no product" elsewhere in this file (§§0, 1.3, 2, 3, 5, 6, 7, 8, the history in the RESUME NOTES) is to be read in this
corrected sense**; the main ones are marked in place.

**1.5 Uniqueness of the `±1` normalisation in the triple-colour cases [computed, exact; `checks/34_rescale.py`, logs
`checks/34_logs/rescale_*.log`].** The system "every off-diagonal ratio has absolute value 1" in `x_a = log|λ_a|` has one
equation `x(T,U_i) + x(U_i,V) − x(T,U_0) − x(U_0,V) = 0` per sign bit; its matrix `M` (entries `±1`) depends only on the
shapes. Its kernel contains the vertex rescalings and the common scalar, so `rank_ℚ M ≤ #arrows − #types` (connected
quiver). The rank of `M` mod 2 is the dimension of the image of all arrow sign changes on the bits, computed by echelon
reduction of bitsets; since `rank_2 ≤ rank_ℚ`, **`rank_2 = #arrows − #types` proves uniqueness** [proved: elementary].
Results: sl_4 ω_2 146, sl_5 ω_2 983, D_4 ω_1 824, D_5 ω_1 3963, sl_6 ω_2 5205 (= R31's numbers, there obtained mod large
primes), **sl_6 ω_3 12 652 = 13 772 − 1120, D_5 ω_5 19 724 = 21 354 − 1630** (both new; R31's sl_6 ω_3 run had been
stopped as too slow, D_5 ω_5 not attempted). So in both triple-colour cases the `±1` normalisation is unique up to
vertex rescaling, a common scalar and signs — given the shapes of Conj. 31.3 (which agree with the stored data, R31) —
hence the effective gauge is the sign group, and the diagonal coefficients (`2, ½, 4` in sl_6 ω_3; `3, 5/2` in D_5 ω_5)
are invariants up to sign (R31 §1.2's argument), which R31 had left open for these two cases.

*Also computed:* `C′` mod `q^4` from the states for all pairs in all seven cases (`34_cartan.py`, logs
`34_logs/cartan_*.log`; D_5 ω_5 745 s, 0.15 GB): `q^0 = δ`, no negative powers, `[q^1] ≤ 1`, and the sums
`#arrows`, `Σ[q^2]`, `Σ[q^3]` equal R31's (e.g. D_5 ω_5: 21 354, 145 623, 661 612; sl_6 ω_3: 13 772, 89 202, 381 282).

## 2. The procedure (`checks/34_prop.py`, library `checks/34_lib.py`)

**Input** (products-free [after R34: corrected — read "no stored product and no `klrw` multiplication; at inversion
arrows Rule 32.8 composes `Φ_TU Φ_UT` in the polynomial representation", §1.4]): (i) `C′` mod `q^4` for all pairs of types (`34_cartan.py`, R26b's series code, imported
read-only; types = integer combinations of states from `26_data/terms_CASE.json`); arrows = `{[q^1]C′ = 1}` (checked equal
to the part files' arrow list in `34_rule.py`); (ii) the shapes from `(k, [q^2]C′)` with all off-diagonal coefficients
`±1` (Conj. 31.3); (iii) `D_rule(T)` at the covered types (`34_rule.py`: Rule 32.8 with R32's certificate
`rank(Id) = dim B_2(T,T)`; uses the states and the stored idempotents `g_T` of the whole types, no product of arrows
[after R34: **withdrawn** — at arrows with a same-colour inversion it computes the composite `Φ_TU ∘ Φ_UT` in the
polynomial representation: 108 of 463 covered types in sl_6 ω_3, 344 of 930 in D_5 ω_5; no stored product, no `klrw`
multiplication; §1.4]);
`D(T) = 0` / `D(T) = ℚ^{N(T)}` where `dim D(T) = |N(T)| − [q^2]C′_TT` forces it.

**Hypotheses used** (H1) Conj. 31.3 (shapes and the existence of the `±1` normalisation) — computed in the seven cases,
conjectural in general; (H2) `dim A_3 = [q^3]C′` at every pair, i.e. `B` agrees with its quadratic algebra in degree 3
numerically — computed in the seven cases (31 §2.2, R31 §6), conjectural in general (it would follow from Koszulity);
(H3) Rule 32.8 at covered types: proved for inversion-free arrows given the push–pull description of the arrows, with
`Φ_TU ≠ 0` computed at inversion arrows, P32.2 certified type by type (R32 §4); (H-λ) the push–pull normalisation `Φ_TU`
of the arrows between whole types is compatible with the `±1` normalisation (`λ = 1`, computed, R32 §3). Rule G is
**not** a hypothesis here: the procedure does not assume that the degree-3 numbers determine the signs, it tests it.
**[after R34] Two hypotheses were used but not listed:** (H-span) *the 2-cycles at `T` span `B_2(T,T)` at every type
not covered by Rule 32.8*, i.e. the true `D(T)` has dimension `|N(T)| − [q^2]C′_TT` — this number is used in the
definition of `S`, in the forced cases `D = 0` / `D = all`, in the rank interval of step 2′ (number of dropped rows) and
in the certificate (step 3); (H-pos) *positivity*: `B` positively graded with `B_0 = ⊕ k e_T` (`[q^0]C′ = δ`, no
negative powers) and `[q^1]C′ ≤ 1` — used for the quiver (arrows = `{[q^1]C′ = 1}`) and for the torus description of
the gauge (§1.1). The complete list, with where each input is used and its status, is in §8 "Conjectural inputs".

**Steps.** Unknowns, candidate set `S`, gauge `G₀` and slice as in §1.4.
1. *Slice.* Compute `G₀` = sign changes `ε` with `ε_TU + ε_UT` constant on every matroid component of `D(T)`, `T ∈ K₀`
   (components = union of the supports of the RREF rows; R31 §3.1); generators: per edge `{T,U}` the flip of both arrows,
   per class of edges (union of `{T,U}, {T,U′}` for `U, U′` in one component at a known `T`) the flip of one orientation
   of every edge of the class. Echelon basis of its image on the bits; pivots `F`; equations `b_j = 0`, `j ∈ F`.
2. *Sign equations* at every pair `(T,W)` joined by 3-paths whose diagonal spaces (`D(T)`, `D(W)` if `T → W`) are known:
   the admissible set `{b|_p : rank of the degree-3 rows = #3-paths − [q^3]C′_TW}` inside the current projection of the
   solution set is computed **exactly** — enumeration of a complement of the projection of the local gauge (sign changes
   preserving the diagonal spaces occurring at the pair), which is exact because the admissible set is invariant under it
   (R31 §3.1) — and the **affine hull** of the admissible set is added as GF(2) equations. The affine hull is a valid
   consequence whether or not the admissible set is affine (affineness is recorded, not assumed). Ranks: modulo
   `2^31 − 1`, a second prime, and exactly over ℚ whenever a rank falls below the target (R31_ruleg's `batch_rank` with
   `EXACT_LOW`; a modular rank can only err towards "admissible", which weakens, never falsifies, an equation).
   Pairs whose enumeration exceeds `2^{e1}` are deferred and retried on later, smaller projections (cap `2^{cap}`).
   Solver: GF(2) union-find with parities for equations with ≤ 2 unknowns after substitution, residual longer equations
   watched by their roots and eliminated by Gaussian elimination when needed.
2′. *Bounded pairs* (option `--bounds`; added at 11:36 after the round-0 numbers of the stopped sl_6 ω_3 runs had
   shown that few bits get pinned without them — so it is a change of the procedure made after seeing partial output of
   the decisive case, recorded as such): at a pair whose diagonal space(s) `D(X)` are still unknown, drop those rows;
   for **every** candidate the rank of the remaining rows lies in `[r0 − Σ dim D(X), r0]` (`r0 = #3-paths − [q^3]C′`;
   adding the `dim D(X)` rows `D(X) ⊗ α` raises the rank by at most `dim D(X)` and the full rank is `r0`) [proved:
   elementary]. The affine hull of the bit assignments satisfying this interval (enumerated exactly modulo the local
   gauge that preserves the *known* diagonal spaces of the pair) is added as equations — a valid relaxation. Modular
   ranks: above `r0` → inadmissible for certain; below the lower end modulo two primes → decided exactly over ℚ.
3. *Certificate* (R31 §5.3, R32 §6) at an unknown `T`: for every pair `(T,W)` (resp. `(X,T)`) with `D(W)` (resp. `D(X)`)
   known and **all its bits pinned**, `Z` = the 2-cycle combinations `d` with `d ⊗ α_TW` in the span of the other rows,
   and `m = rank(other rows) + dim D(T) − (#3-paths − [q^3]C′)` — this number equals `dim(D(T) ∩ Z)` for **every**
   candidate [proved: linear algebra, R31 §5.3]. Lower bound `Σ{Z : m = dim Z} ⊆ D(T)`, upper bound
   `⋂{Z : m = dim D(T)} ⊇ D(T)`; if either has dimension `dim D(T)`, `D(T)` is determined. Consistency checks:
   `max(0, dim D + dim Z − |N|) ≤ m ≤ min(dim Z, dim D)`, lower bound ⊆ `D(T)`-dimension.
4. Newly known `D(T)` make more pairs usable in step 2; repeat 2–3 until nothing changes.
5. *Output.* If every `D(T)` is known and every bit pinned: `S ∩ slice = {R′}`, i.e. **`R` is determined up to `G₀` by the
   input**. *Existence*: `dim A_3(R′) = [q^3]C′` is then checked at every pair (exact over ℚ), so `R′ ∈ S`.
   Otherwise the unknown types and the dimension of the remaining sign freedom are reported.
6. *Verification* (separate script `34_verify.py`, reads `R31_data/rel_CASE.json.gz`): is `ε·R′ = R_stored` for some arrow
   sign change `ε`? (One affine GF(2) system; diagonal blocks compared after RREF in the same column order: same pivots,
   supports and absolute values, then one sign equation per entry.) Negative controls of the verifier: one bit of `R′`
   flipped / one 2-cycle sign flipped in one `D′(T)` must be reported as a mismatch (sl_4 ω_2: both reported, 32 and 3
   inconsistent equations).

## 3. Validation on the all-whole cases (P34.1)

[computed; `34_rule.py`, `34_prop.py --pred P34_1`, `34_verify.py`; logs `34_logs/{rule,prop,verify}_CASE.log`; data
`34_data/{rule,recon}_CASE.json.gz`]. In these cases every type is covered, so the procedure is: Rule 32.8 everywhere
(certificate `rank(Id) = dim B_2(T,T)` at every type: 34 / 143 / 124 / 449 / 561), then the sign equations in the slice —
a products-free [after R34: no stored product, no `klrw` multiplication; §1.4] version of Rule G (R31's runs used the stored `D(T)` and measured the signs relative to the truth; here the
`D(T)` come from the states and the bits are absolute, so the truth is never used before verification).

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 |
|---|---|---|---|---|---|
| sign bits | 420 | 4254 | 3488 | 21 496 | 29 328 |
| `G₀` (generators; image on the bits = slice size) | 96; 62 | 564; 421 | 481; 357 | 2215; 1766 | 2884; 2323 |
| pairs joined by 3-paths (with bits) | 576 (504) | 7894 (6886) | 6070 (5542) | 51 084 (47 660) | 74 814 (67 060) |
| admissible sets enumerated / affine | 504 / 504 | 6886 / 6886 | 5542 / 5542 | 47 660 / 47 660 | 67 060 / 67 060 |
| bits pinned in the slice | 420 / 420 | 4254 / 4254 | 3488 / 3488 | 21 496 / 21 496 | 29 328 / 29 328 |
| existence: `dim A_3(R′) = [q^3]C′` | 576 / 576 | 7894 / 7894 | 6070 / 6070 | 51 084 / 51 084 | 74 814 / 74 814 |
| `R′` = stored `R` up to arrow signs (`34_verify.py`) | yes | yes | yes | yes | yes |
| time, memory | 1 s | 30 s | 17 s | 224 s, 0.63 GB | 414 s, 0.80 GB |

The slice sizes 62, 421, 357, 1766 are R31's gauge-image dimensions `dim G` (R31 §3.2), as they must be (same group).
[after R34: 62, 357, 421 confirmed with the referee's own `G₀`, R34 §2.2, §5.8.]
**Outcome of P34.1: held in all four test cases** ((a)–(e); and in the finding case sl_4 ω_2). In particular **Rule G
holds globally on sl_6 ω_2** (first test there; R31 had four cases): with the `D(T)` from the states, the degree-3 numbers
pin all 29 328 sign bits up to the 2323-dimensional diagonal-preserving gauge. "Admissible sets affine" here is on the
domain actually enumerated (the current projection of the solution set, modulo the local gauge), not on the full space of
each pair's bits; for pairs enumerated while few bits were pinned this is the full space modulo gauge.
Verifier controls (sl_4 ω_2): one bit of `R′` flipped → 32 inconsistent equations; one 2-cycle sign flipped in `D′(0)`
→ 3; both reported as mismatches. Single-flip rigidity of the reconstruction (`34_flip.py D4_w1`): 300 / 300 random bit
flips and 116 / 116 single 2-cycle sign flips change some `dim A_3` (direct exact ranks, not the solver).
[after R34: both are console runs without a log (author's word); the flip run tests rigidity of `R′`, not the
procedure — §6.] **[after R34] Confirmed independently by the referee** (R34 §2.2, `checks/R34_brute.py`, logs
`R34_logs/brute_{A3_w2,D4_w1,A4_w2}.log`, watchdog exit 0): in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, with the *stored* `D(T)`,
the set of all sign vectors with the shapes and `dim A_3 = [q^3]C′` everywhere — computed by a different procedure
(every pair's admissible set on its **full** local space modulo its local gauge) — is **one `G₀`-orbit, the orbit of
the stored `R`** (`dim X_hull = dim image(G₀)` = 62, 357, 421, equal to the slice sizes above). D_5 ω_1 and sl_6 ω_2
were not re-run by the referee. The referee's own `G₀` also gives 62, 357, 421 (R34 §5.8).

## 4. The triple-colour cases

### 4.1 sl_6 ω_3, the procedure as predicted (P34.2; no `--bounds`, no `--partial`)

[computed; `sage -python 34_prop.py A5_w3 --pred P34_2` (fifth start, the first four were stopped for solver speed /
a solver bug before any outcome, RESUME NOTES), log `34_logs/prop_A5_w3.log`, 1830 s, 4.7 GB; data
`34_data/recon_A5_w3.json.gz`; diagnostics `34_diag.py A5_w3`; verification `34_logs/verify_A5_w3.log`].
* Start: 483 known `D(T)` (463 Rule 32.8, 20 with `D = 0`); 637 unknown (117 complements, 520 whole); 87 600 sign bits;
  `G₀` image (slice) 9019; no shape outside Conj. 31.3.
* Round 0 (all 258 890 pairs joined by 3-paths except the 9892 adjacent ones with an unknown diagonal end): 203 202
  admissible sets enumerated, **all affine**, no empty one; after elimination of the residual system **85 981 of the
  87 600 bits pinned**. **[after R34: corrected]** The number "85 981" is the one *after round 1* (deferred pairs and
  the 3932 newly usable pairs included), not after round 0. Log `34_logs/prop_A5_w3.log`: "round 0 done: … pinned bits
  **54 537** / 87600" (1639 s), then "round 1: … pinned bits **85 981** / 87600" (1803 s). So: after round 0, 54 537
  pinned; after round 1, 85 981 (R34 §5.8).
* Rounds 1–4: `D(T)` certified at 304, 252, 51, 2 types (sum form 595, intersection form 14); each round's new
  pairs consistent; **stall after round 4**: known 1092 / 1120, **28 types unknown** (27 whole — 9 of them with a partial
  rule available — and 1 complement), forming one component of 24 types and 4 isolated types; **858 bits unpinned**,
  and the remaining sign freedom in the slice has **dimension 4** (the 858 bits are affine functions of 4 free
  parameters); 642 pairs still wait for an unknown `D`. No inconsistency anywhere.
* Unpinned bits by block: 798 in blocks touching an unknown type (136 of them through complement types), 60 in blocks
  whose four types are all known (their pairs involve unknown types).
* **Verification**: the determined part — 86 742 bits and 1092 diagonal spaces — **agrees with the stored `R` up to an
  arrow sign change** (`34_verify.py`: 97 962 equations, consistent).

**Outcome of P34.2 for sl_6 ω_3 (baseline procedure): (a) held; (b) FAILED — the propagation stalls with 28 unknown
diagonal spaces and a 4-dimensional residual sign freedom (it does not show that the input fails to determine `R`, only
that this procedure does not reach it); (c) not applicable (incomplete); (d) held for the determined part; (e) held
(every admissible set enumerated was affine); (f) held (4 productive rounds).**

### 4.2 sl_6 ω_3 with the rank-interval step (`--bounds`; P34.4)

[computed; `sage -python 34_prop.py A5_w3 --resume 34_data/recon_A5_w3.json.gz --bounds --branch 6 --tag bb --pred
P34_4`, log `34_logs/prop_A5_w3_bb.log`, 45 s, 0.47 GB; data `34_data/recon_A5_w3_bb.json.gz`; verification
`34_logs/verify_A5_w3_bb.log`]. Resumed from the baseline's deductions (its 609 certified `D(T)` and 86 742 pinned bits,
valid consequences of the same input in the same slice; the 5177 pairs containing an unpinned bit were re-collected).
* Round 1: the 642 waiting pairs, each with its unknown diagonal rows dropped and the rank interval
  `[r0 − Σ dim D, r0]` (step 2′): 642 admissible sets, **all affine**; afterwards **all 87 600 bits pinned**; then all 28
  remaining `D(T)` certified (sum form), the 642 pairs processed exactly — consistent. Round 2: nothing new.
* **Complete: every `D(T)` (1120, the 117 complements included) known, every bit pinned in the slice; no branching was
  needed.** Existence: `dim A_3(R′) = [q^3]C′` at **all 258 890** pairs (exact over ℚ).
* **Verification: `R′` equals the stored `R` up to an arrow sign change** (`34_verify.py`: all 87 600 off-diagonal
  coefficients compared, all 1120 diagonal spaces equal up to coordinate signs with the same absolute values — so the
  coefficients `2, ½, 4` of the stored diagonal relations are reproduced — 99 002 equations in the arrow signs,
  consistent).

**So in sl_6 ω_3 the answer is yes** (in the sense of §1.4): *the candidate set `S` — all relation spaces with the shapes
of Conj. 31.3 and `±1` off-diagonal coefficients, Rule 32.8's `D(T)` at the 463 covered types, and
`dim A_3 = [q^3]C′` at every pair — is a single orbit `G₀·R′` of the sign group, and `R′` is the stored `R` up to an
arrow sign change* [computed: every step is an exact deduction (enumeration modulo gauge, exact ranks or one-sided modular
ranks, exact GF(2) elimination, the certificate of R31 §5.3), plus the existence check; the hypotheses are those of §2].
[after R34: "computed" by code partly not in the repository, as explained below; reproduced from scratch with the
committed code in §4.2′; the hypotheses of §2 are completed in §8.]
**Outcome of P34.4: (b), (c) held in a stronger form — exactly one point and complete, reached without any branching
(the branching step, which P34.4 was about, was not needed); (a) void.**

**[after R34] Which code produced this result, and what is lost (R34 §1.9, §5.6, §7 item 1).** The result above was
*computed* — `S ∩ slice = {R′}` — but **not by the code that is in the repository**:
* the deductions it resumed (609 certified `D(T)`, 86 742 pinned bits; `recon_A5_w3.json.gz`) were made by the baseline
  run of 2026-12-02 11:50–12:20 (§4.1) with the **pre-restructuring `34_prop.py`** — a copy survives only in the
  session scratchpad, `SCRATCH/34_parts/34_prop_v1_backup.py` (written 12:22:34, SHA-256
  `de2bdd6e6b39390683cf4bb421399e4dbc4c6d406858646f4d0dd9a9652052d3`; volatile, not in the repository; per R34 it
  differs from the 11:16 commit by the `--bounds` additions) — and with the **`34_lib.py` of that time**, which was
  changed afterwards (weight-2 merging 13:01, random compression 15:47) and of which **no copy exists: that version is
  lost** (R34 §1.9: "in no commit");
* the resumed run `bb` itself (12:24, 45 s) used the restructured `34_prop.py` of 12:22 and, as far as the history
  above records (no change between 11:50 and 13:01), the same `34_lib.py`; both files were changed again before their
  committed versions (`34_prop.py`: `--local`, `--save-round0`/`--load-round0`, `--stop-on-inconsistency`,
  `--compress`, `--elim-once-per-round`, progress lines; `34_lib.py` as above). Whether that 12:24 state is in a commit
  was not checked by the fixer (no git); R34 names only the baseline's versions as lost.
So the decisive sl_6 ω_3 result as first reported **rested on code versions that cannot be regenerated from the
repository**; it was logically sound if that code was right (R34 §1.9: resuming carries all the baseline's
information; the slice check on resume compares only the *size* of `F`, harmless since `F` is recomputed
deterministically, but not a check). It is now backed (i) by the referee's independent regional re-derivation (§8
"Confirmed independently by the referee") and (ii) by the from-scratch run with the committed code, §4.2′.

### 4.2′ sl_6 ω_3 from scratch with the committed code (P34.7) [after R34]

[computed by the fixer; `sage -python 34_prop.py A5_w3 --bounds --branch 6 --tag scratch --pred P34_7` (no `--oracle`,
`--partial`, `--resume`, `--load-round0`, `--compress`; defaults `--e1 12 --cap 16 --elim-every 400`), under the
watchdog with `caffeinate -i`, log `34_logs/prop_A5_w3_scratch.log` (start 2026-12-03 16:41:43, **"# watchdog: exit 0
after 2702 s, peak resident memory of the process tree 5.03 GB"**; CPU time ≈ wall time — 37:53 CPU-minutes at 37:56 of
wall, the machine stayed awake); data `34_data/recon_A5_w3_scratch.json.gz`; verification
`34_logs/verify_A5_w3_scratch.log` (watchdog exit 0 after 14 s, 0.99 GB)]. The scripts were run **as they are in the
repository** (the git status at the start of the fixer's session showed no change to any `34_*.py`; none was edited
since): `34_prop.py` SHA-256 `6690af2e61762befd51b3045f04583da0c6d32cfbea47109c19ea0fde0ca2d3e` (mtime 2026-12-03
12:40:06), `34_lib.py` `54f16f966ac10045c1c2d69bd98a10af01925d8b134a5255be9f2f58c33e056a` (mtime 2026-12-02 15:47:12),
`34_verify.py` `d1a1902edd036ae19e9b37f4ac1cb18e7b0aad48b1814af345e7b56681f92ece`; helpers `R31_ruleg.py` `ebd5253d…`,
`R31_lib.py` `03629db3…` (hashes for matching against a commit; the fixer ran no git command).
* Start as in §4.1: 483 known `D(T)` (463 Rule 32.8, 20 with `D = 0`), 637 unknown (117 complements); `G₀` 10 139
  generators, image (slice) **9019** — the same slice size as the earlier runs.
* **Round 0** (all 258 890 pairs, rank-interval sets at the pairs with an unknown diagonal end; elimination every 400
  sources: 129 s, 501 s): 203 270 exact admissible sets and 9398 bounded ones, **all affine**; 9892 pairs waiting for
  an unknown `D`, 2252 deferred (> 2^12); 350 344 equations, residual 67 924; **66 836 / 87 600 bits pinned** (the
  baseline without step 2′ had 54 537 at this point, §4.1); inconsistent 0; 2602 s.
* **Round 1** (57 s): the 2252 deferred pairs (none left) and the 494 bounded pairs deferred in round 0; **all 87 600
  bits pinned**; **455 `D(T)` certified** (439 sum form, 16 intersection form), known 938 / 1120; 6464 pairs newly
  usable, processed exactly. **Round 2**: 181 more (sum form), known 1119; **round 3**: the last one (sum form), known
  1120; round 4: nothing new. No inconsistency anywhere; no branching (the `--branch 6` step was not triggered).
* **FINAL: complete** — all 1120 `D(T)` (the 117 complements included; 637 certified: 621 sum form, 16 intersection
  form), all 87 600 bits pinned, remaining sign freedom 0. Totals: 215 414 exact admissible sets and 9892 bounded ones,
  **every one affine**. **Existence: `dim A_3(R′) = [q^3]C′` at 258 890 / 258 890 pairs** (exact over ℚ, 25 s).
* **Verification** (`34_verify.py A5_w3 --tag scratch`): **`R′` equals the stored `R` up to an arrow sign change** —
  41 072 P and 12 292 C blocks read, 17 586 Z and 7714 F blocks equal, all 1120 `D(T)` equal up to coordinate signs;
  99 002 equations in the arrow signs, consistent.
* **Equal to the earlier result, exactly** (read-only inline comparison of `recon_A5_w3_scratch` with `recon_A5_w3_bb`):
  same slice (9019), **all 87 600 bits identical** (0 differences), **all 1120 `D(T)` equal as subspaces** (exact rank
  of the union over ℚ); controls of the comparison: one flipped bit and one flipped coordinate sign of `D(0)` are both
  detected.

**Outcome of P34.7: every part held.** (a) no inconsistency; (b) complete *without* branching ((b′) not needed);
(c) existence at all 258 890 pairs; (d) equal to the stored `R` up to an arrow sign change; (e) equal to `recon_A5_w3_bb`
bit for bit and `D` for `D`; (f) every admissible set affine; (g) 3 productive rounds after round 0; (h) 5.03 GB, 45 min.
The main risk named in advance (bounded pairs processed once, in round 0, with wider intervals and coarser projections)
did not materialise: in this run the rank-interval sets of round 0 together with the exact ones already pinned 66 836
bits, and round 1 pinned the rest before most diagonal spaces were certified — a different order of deductions from the
baseline-plus-resume path (which stalled at 28 types before step 2′ was applied), ending at the same point.

**Consequence.** The sl_6 ω_3 result of §4.2 — `S ∩ slice = {R′}`, `R′` = the stored `R` up to an arrow sign change —
is now **reproducible from the code in the repository, from scratch**, in one run of 45 minutes; it no longer rests on
the lost baseline code versions (§4.2, "Which code produced this result"). What the from-scratch run does *not* add: it
is the same algorithm, so it does not test the soundness of the code independently (that is the referee's regional
re-derivation, §8 "Confirmed independently by the referee", and his proofs of each step); and the hypotheses for
"`R′` ≅ the true `R`" are unchanged (§8 "Conjectural inputs").

### 4.3 Why the rank-interval step closes the gap (heuristic reading of §§4.1–4.2)

In the baseline, the only information about the signs near an unknown `T` came from pairs not adjacent to `T`; the 642
pairs adjacent to the 28 last unknown types were skipped altogether, and with them every constraint on the 858 bits that
only occur there. Dropping the unknown rows `D(T) ⊗ α` from such a pair does not make it useless: a wrong sign typically
makes the *remaining* rows more independent, pushing their rank above `r0`, which no choice of `D(T)` can repair (adding
rows never lowers a rank). That one-sided condition pinned all 858 bits at once; with all bits pinned the certificate
then determined every remaining `D(T)`. (This is an observation about these runs, not a proof that it must happen.)

### 4.4 D_5 ω_5 (P34.5)

[computed so far; logs `34_logs/prop_D5_w5_v*.log`; round-0 checkpoint `SCRATCH/34_parts/round0_D5_w5_bounds.pkl`,
regenerable with the command in the RESUME NOTES and `--save-round0`].
* Input: 1630 types (1554 whole, 76 complements), 21 354 arrows, 148 092 sign bits, shapes Z 37 548 / P 69 456 /
  C 19 894 / F 9692 blocks, none outside Conj. 31.3; Rule 32.8 certified at all 930 covered types (`34_rule.py`;
  2114 s); known at the start 940 `D(T)` (924 by the rule, 16 with `D = 0`), unknown 690 (76 complements); slice 12 396.
* **Round 0 (with step 2′), computed twice with identical numbers:** all 491 348 pairs joined by 3-paths; 394 461
  exact admissible sets enumerated (**15 of them NOT affine** — their affine hulls were used, which is valid
  [after R34: "not affine" as computed with one-sided modular ranks, i.e. on possible supersets; see the correction
  under "The run that decided it" below]), 11 644
  bounded pairs (all affine), 12 574 pairs waiting for an unknown `D`, 7214 deferred (> 2^12); **no inconsistency**;
  631 802 equations, of which 586 457 remain in the residual system on 108 085 union-find roots (lengths 3–17, every
  root in ≥ 7 equations). 2646–3325 s, ≤ 1.7 GB.
* **Elimination is the obstacle.** The exact dense core is 586 457 × 108 085 bits (7.9 GB): the batched exact
  elimination was killed at 8 GB; local elimination (subsystems of ≤ 4000 equations) is sound but pinned only 5176
  roots; the random-compression elimination (`--compress`: sound, possibly incomplete) ran in 510 s and reduced the
  residual roots from 108 085 to 78 246 in two passes — the remainder of that run (round 1: 7214 deferred pairs with
  cap 2^16) did not finish in 45 min and was stopped; the reruns with cap 2^12 have been stalled by the machine sleeping
  (RESUME NOTES).
* **The run that decided it** (`sage -python 34_prop.py D5_w5 --bounds --branch 8 --elim-every 100000 --cap 12
  --compress --elim-once-per-round --load-round0 … --pred P34_5`, log `34_logs/prop_D5_w5.log`, started 06:46, wall
  15 011 s of which most was machine sleep, peak 5.56 GB; data `34_data/recon_D5_w5.json.gz`):
  - compressed elimination of the round-0 residual (two passes; roots 108 085 → 78 246);
  - round 1: 7214 deferred pairs (990 still > 2^12), 930 bounded pairs; **559 `D(T)` certified** (526 sum form, 33
    intersection form); known 1499 / 1630; 9474 pairs newly usable; **147 840 / 148 092 bits pinned**; consistent;
  - round 2: the 990 deferred pairs; **121 more `D(T)`**; known 1620; **all 148 092 bits pinned**; round 3: the last
    **10 `D(T)`**; round 4: nothing new;
  - **COMPLETE: all 1630 diagonal spaces (the 76 complements included) and all 148 092 signs, remaining sign freedom
    0, no branching**; inconsistent 0; 21 of the 426 838 exact admissible sets (plus 12 574 bounded ones) were **not
    affine** (pairs such as (135, 136), (136, 279), (650, 651), (651, 854), (1388, 1395): 3 admissible points in a
    domain of dimension 4–11; their affine hulls were used);
    **[after R34: two corrections]** (1) *Count:* "426 838" double counts — it is the sum 414 264 exact + 12 574
    bounded. Log `34_logs/prop_D5_w5.log`, line "stats": `'enumerated, affine': 414243`, `'enumerated, NOT affine': 21`,
    `'bounded pair enumerated, affine': 12574`. Correct: **21 of the 414 264 exact admissible sets were not affine; the
    12 574 bounded sets were all affine** (R34 §5.8). (2) *Exactness:* as computed by this run, "not affine" was **not
    an exact statement**: the admissible sets were found with one-sided modular ranks inside the then-current
    projection, and a false modular admission can turn a 2-point set into a 3-point one, so the run's sets are
    supersets (R34 §1.5). **[computed by the referee]** (R34 §2.5, `checks/R34_nonaff.py`, log
    `R34_logs/nonaff_D5_w5.log`, watchdog exit 0): at the **ten pairs listed in the log** — (135,136), (136,135),
    (136,279), (279,136), (650,651), (651,650), (651,854), (854,651), (1388,1395), (1388,1400) — the admissible set
    re-decided on the **full** local space modulo the local gauge with an **exact** rank over ℚ for every coset
    representative has **exactly 3 admissible classes** (22–24 bits, local gauge 12–13, quotient of dimension 10–11;
    affine span of dimension 2), so it is **not affine, exactly**, and `R′` is admissible at all ten. The other 11 of
    the 21 sets were not listed in the log and have not been re-decided exactly. So the failure of linearity
    (P34.5(e)) **stands** — established exactly at 10 pairs.
  - **existence: `dim A_3(R′) = [q^3]C′` at all 491 348 pairs** (exact over ℚ);
  - **verification (`34_verify.py D5_w5`, log `34_logs/verify_D5_w5.log`): `R′` equals the stored `R` up to an arrow
    sign change** — all 148 092 off-diagonal coefficients and all 1630 diagonal spaces (same pivots, supports and
    absolute values, so the stored coefficients `3, 5/2, 2, ½` are reproduced), 168 722 equations in the arrow signs,
    consistent.
* **In which sense this is a determination.** Every deduction of the run is valid for every candidate in the slice:
  (i) an affine hull of an admissible set contains the set, whether or not the set is affine — so the 21 non-affine
  sets weaken the equations, never falsify them; (ii) a row produced by the random compression is a GF(2) sum of
  collected equations, hence a valid equation — compression can only make the elimination *miss* consequences (fewer
  pins), never produce a false one; (iii) one-sided modular ranks only err towards "admissible". The procedure ended with
  *every* bit pinned and *every* `D(T)` certified, so whatever compression may have missed was not needed: the slice
  contains at most the one point `R′`, and the existence check shows it contains `R′`. **Hence `S ∩ slice = {R′}`
  exactly, in the same sense as for sl_6 ω_3** — the weaker tools affect only whether completeness is reached, not the
  strength of the conclusion once it is. (Randomness: the compression uses a fixed seed; nothing depends on it except
  the speed of reaching the conclusion.)

## 5. Scale of D_6 ω_6 (for the cost estimate; nothing of D_6 ω_6 was run except counting)

[computed, light; from `29_data/arrows_D6_w6.json.gz` and `29_data/types_D6_w6.json.gz`, read-only]:
32 948 types, 715 130 ordered arrows (connected; = 29's count), maximal degree 139 (sl_6 ω_3: 22; D_5 ω_5: 26),
`Σ deg² = 19 436 234` 2-paths (D_5 ω_5: 306 628, i.e. ×63) and `5.38·10^8` 3-paths (D_5 ω_5: 4.41·10^6, ×122).
**Covered types: 248 of 32 948 (0.75 %)** — with the 22 764 whole types at the indices `0 … 22 763` (29's family order:
`29_fam.py` lists `whole`, then `new`, then `new_laurent`; that the arrow file uses this order is assumed, not traced); sl_6 ω_3: 463 / 1120 (41 %), D_5 ω_5: 930 / 1630
(57 %). So at D_6 ω_6 the seeds of Rule 32.8 are sparse and the complements are 31 % of the types.

**Cost estimate for D_6 ω_6 (not run).** Measured, single core: sl_6 ω_3 — round 0 at about 250–300 pairs/s (258 890
pairs in ≈ 15 min, ≤ 2^12 points each), elimination of the residual (dense core 215k × 58k) 552 s, peak 4.7 GB, total
≈ 30 min; D_5 ω_5 — round 0 ≈ 45–55 min (491 348 pairs plus 11 644 bounded pairs, ≈ 160 pairs/s), residual 586 457
equations on 108 085 roots (exact dense core 7.9 GB: does not fit in 8 GB), compressed elimination ≈ 510 s per pass,
rounds 1–3 ≈ 15–20 min, existence check 34 s, peak 5.6 GB, total ≈ 1.5 CPU-hours. So the cost grows faster than the
number of pairs (×1.9 pairs, ×3 time) and the elimination becomes the binding constraint already at D_5 ω_5.
[after R34 (R34 §5.7): the D_5 ω_5 CPU time was not logged — the decisive run's wall time was 15 011 s, mostly machine
sleep — so "≈ 1.5 CPU-hours" is the author's reconstruction from the parts; the elimination bound "`(10^6)^2` bits"
below assumes ≈ 10^6 residual roots, an extrapolation. The counts of the next paragraph were confirmed by the referee
from the stored files (R34 §2.6). For the measured sl_6 ω_3 from-scratch cost with `--bounds` see §4.2′.]
Scaling to D_6 ω_6:
1. *Input.* `C′` mod `q^4` at all pairs joined by ≤ 3 arrows. `34_cartan.py` costs 0.56 ms per pair at D_5 ω_5 (12
   strands); at D_6 ω_6 (17 strands, colour multiplicities up to 4, complement types that are combinations of several
   states, 18 of them with Laurent coefficients) a pair costs one to two orders of magnitude more, and there are of the
   order of `10^7–10^8` pairs within distance 3 (`5.4·10^8` 3-paths): **of the order of 10^3 CPU-hours** if done this
   way (embarrassingly parallel); front 29 computed `C′` for its terms and may already hold it (not checked).
   Rule 32.8 at the 248 covered types: minutes to an hour (2 s per type at D_5 ω_5, more with 17 strands).
2. *Sign bits and pairs.* About half of the off-diagonal 2-paths carry a bit: `≈ 9·10^6` bits (D_5 ω_5: 148 092);
   pairs joined by 3-paths `≈ 5·10^7` (≈ 9–11 3-paths per pair in the computed cases; more per pair at D_6 ω_6 since the
   degree is larger, so possibly fewer pairs with larger, slower enumerations). Enumeration: `≈ 5·10^7 / 300 s^{-1}
   ≈ 50` CPU-hours, parallel by source type.
3. *Elimination.* **This is where the present implementation does not scale**: the dense core would have millions of
   columns (`(10^6)^2` bits = 125 GB), far beyond memory. A D_6 ω_6 run needs a different exact solver — e.g. the
   union-find with peeling/merging as here, followed by elimination region by region along the quiver (the equations are
   local: every equation involves blocks within distance 3 of one pair), or a sparse block-Wiedemann/M4RI-on-blocks
   scheme. Its cost cannot be estimated reliably without building it.
4. *Will it even propagate?* Unknown. With 0.75 % of the types covered (sl_6 ω_3: 41 %), the certificate step needs
   long chains; the partial rule (whole-neighbour 2-cycles spanning `B_2(T,T)`; at sl_6 ω_3 297 / 540 and D_5 ω_5
   458 / 624 uncovered whole types qualify) would probably be needed as additional products-free input. Not tested.
So a D_6 ω_6 attempt would cost at least on the order of `10^2–10^3` CPU-hours for input and enumeration, plus a new
elimination method, with no guarantee that the propagation reaches all types.

## 6. Negative controls

* **Verifier** (sl_4 ω_2): one bit of `R′` flipped → mismatch (32 inconsistent sign equations); one 2-cycle sign flipped
  in one `D′(T)` → mismatch (3). [computed; console runs, §2 step 6]
* **Single-flip rigidity of a reconstruction** (`34_flip.py`, direct exact ranks, independent of the solver): D_4 ω_1:
  300 / 300 random bit flips and 116 / 116 single 2-cycle sign flips change some `dim A_3` (console run, not logged).
  **sl_6 ω_3** (`34_logs/flip_A5_w3.log`, reconstruction `recon_A5_w3_bb`): 300 / 300 random bits, 300 / 300 bits of
  blocks through complement types, 200 / 200 single 2-cycle sign flips (79 at rule types, 121 at certified types)
  detected. **D_5 ω_5** (`34_logs/flip_D5_w5.log`): 300 / 300, 300 / 300, 200 / 200 (106 rule, 94 certified) detected.
  [P34.6(d): held]
  **[after R34: what these two controls test]** The single-flip runs are a **rigidity test of the reconstruction
  `R′`**, not of the procedure: they show that no candidate lies at Hamming distance one from `R′` (one bit, or one
  2-cycle sign of one `D(T)`), by direct exact ranks; they test neither the propagation's deductions nor the verifier,
  and a second candidate far from `R′` would not be found by them (R34 §3.1). The verifier controls test `34_verify.py`
  only. **Not logged:** the D_4 ω_1 flip run and the two sl_4 ω_2 verifier controls were console runs — their numbers
  are by the author's word. (R34 §8 item 8 asks to log them; not done in this revision — the fixer's brief allowed one
  run only, item 1's. They are seconds-long console runs and can be logged later.)
* **Wrong diagonal space, non-gauge, sl_5 ω_2** (`--seed-wrong-D 0,18`; 0 lies in the component `{0, 1, 59}` of `D(18)`;
  log `34_logs/ctl_A4_w2_wrongD_nongauge.log`): **detected** in round 0 at source 49 (empty admissible sets at
  (49, 28), (49, 30), (49, 64), (49, 73), (32, 38), …). [P34.6(a): held]
* **Wrong input, sl_5 ω_2** (`34_prop.py A4_w2 --seed-wrong-c3 5,3`, log `34_logs/ctl_A4_w2_wrongc3.log`): `[q^3]C′` at
  the non-adjacent pair (5, 3) raised by one → **detected**: the admissible set of that pair is empty, the run reports
  an inconsistency and does not produce a reconstruction.
* **"Wrong" diagonal space, sl_5 ω_2** (`--seed-wrong-D 0`, log `34_logs/ctl_A4_w2_wrongD.log`): the sign of the
  2-cycle through type 2 flipped in `D_rule(0)` → **not detected, and rightly so**: the run is complete and consistent
  and its output equals the stored `R` up to an arrow sign change (`34_verify.py A4_w2 --tag ctl_wrongD`). Reason
  [proved: §1.2]: `{0}` is a singleton matroid component of `D(2)` (components at 2: `{0}, {4,5,21,56}, {8}, {24}`),
  so flipping `ε_{0→2} + ε_{2→0}` changes `D(0)` exactly by this coordinate sign and leaves every other `D` unchanged —
  the "wrong" input is a gauge transform of the right one. Lesson for controls: a seeded diagonal error is an error
  only if the flipped 2-cycle `(T, U)` lies in a component of size ≥ 2 at `U` as well (here `U = 18` or `31`).
  **Exact criterion** (`checks/34_gaugecheck.py`, products-free): the flip of the 2-cycle `(T, U)` in `D(T)` is a gauge
  change of the input iff the parity system "`s` constant on every matroid component of every *known* `D(X)`, `X ≠ T`;
  `s + [e = {T,U}]` constant on every component of `D(T)`" in the edge variables `s_e = ε_a + ε_{a′}` is consistent
  (unknown `D`'s impose nothing — an error there is absorbed into the unknowns). Results: sl_5 ω_2 `(0, 2)` gauge,
  `(0, 18)` genuine; sl_6 ω_3 `(2, 7)` gauge (so P34.3(i) as written would have been void), `(7, 17)` genuine,
  `(8, 18)` genuine.
* **Wrong diagonal space, non-gauge, sl_6 ω_3** (`--seed-wrong-D 7,17 --bounds`, log `34_logs/ctl_A5_w3_wrongD_7_17.log`,
  5139 s, 4.9 GB): round 0 (258 890 pairs, 9376 bounded) and the first elimination raised nothing — the error sits next
  to unknown types and is not caught by round-0 equations alone; in **round 1 it is detected massively**: 765 certificate
  checks `dim(D ∩ Z)` out of range, 12 lower bounds larger than `dim D`, 1 lower bound outside the upper bound, empty
  admissible sets (e.g. pairs (93, 132), (115, 118), (118, 123), …), and 96 269 contradictory GF(2) equations; no
  reconstruction is produced. [P34.6(b): held — detected, though only in round 1]
* **Wrong `[q^3]C′`, sl_6 ω_3** (`--seed-wrong-c3 1003,2 --bounds`, log `34_logs/ctl_A5_w3_wrongc3.log`): **detected** in
  round 0 while processing source 1003 (the complement type; 1754 s): the admissible set of the pair (1003, 2) is
  empty. The run was then stopped by me (14:39) because, after `--stop-on-inconsistency`, the script still enters the
  rounds and would have spent another elimination; the log therefore has no watchdog exit line. [P34.3(ii) = P34.6(c):
  held]
* **Summary of the controls:** every *genuine* seeded error (wrong `[q^3]C′` in sl_5 ω_2 and sl_6 ω_3, non-gauge wrong
  `D(T)` in sl_5 ω_2 and sl_6 ω_3, every sampled single flip on both triple-colour reconstructions) was detected; the
  one undetected seeded "error" was a gauge transform of the input, as the exact criterion shows. P34.3(iii)
  (`--no-rule`) was not run.
  **[after R34] Assessment of the controls by the referee (R34 §3.1):** real — wrong `[q^3]C′` (sl_5 ω_2, sl_6 ω_3;
  a mild test: almost any check sees a pair with no admissible assignment) and the non-gauge wrong `D` (sl_5 ω_2
  (0, 18), sl_6 ω_3 (7, 17); non-gauge status confirmed with the referee's own criterion, `R34_logs/gauge_controls.log`);
  vacuous — sl_5 ω_2 (0, 2) (a gauge change, confirmed); single flips — real but testing only local rigidity of `R′`.
  **Missing, and named by the referee:** a control that the *rank-interval step* (the decisive one) does not pin a wrong
  value (e.g. the `bb` resume with one seeded wrong `D` among the certified ones; the from-scratch (7, 17) run with
  `--bounds` is the closest and was detected); any wrong-input control on D_5 ω_5; the `--no-rule` control. R34 §8 item
  9 lists the D_5 ω_5 wrong-`D` control and `--no-rule` as optional — **not run in this revision** (one run only in the
  fixer's brief).

## 7. The procedure as an algorithm (what a D_6 ω_6 attempt would run)

**Input:** the type list (states / integer combinations of states), the idempotents `g_T` of the whole types; nothing
else. [after R34: "nothing else" as *stored* input; step 3 computes composites `Φ_TU ∘ Φ_UT` in the polynomial
representation at inversion arrows (§1.4).] **Output:** either relation spaces `R′` (signs and all `D(T)`) together with a certificate that every candidate
is a sign transform of `R′`, or the exact set of undetermined data.
1. `C′` mod `q^4` at all pairs within quiver distance 3 (Lemma 26.1 series); arrows `= {[q^1]C′ = 1}`.
2. Shapes of the off-diagonal blocks from `(k, [q^2]C′)` (Conj. 31.3 — **conjecture**); abort if a block is outside
   the four shapes. Check uniqueness of the `±1` normalisation by the mod-2 rank (§1.5; **computed**, here exact).
3. Rule 32.8 at the covered types, with R32's certificate `rank(Id) = dim B_2(T,T)` (**proved** for inversion-free
   arrows given Prop. 32.4; `Φ ≠ 0` at inversion arrows **computed**); `D = 0` / `D = all` where forced.
4. Gauge `G₀` and slice (§1.4).
5. Round 0: exact admissible sets of every pair with known diagonal spaces; rank-interval sets (step 2′) of the others;
   affine hulls as GF(2) equations.
6. Exact GF(2) elimination (union-find + peeling/merging + dense core), pinned bits.
7. Rounds: certificates (R31 §5.3) at unknown types from pairs with pinned bits and known other end; newly usable pairs
   exactly; deferred pairs; elimination; until nothing changes.
8. If incomplete and the remaining sign freedom is small: branch (each branch propagated; inconsistent branches
   discarded).
9. Existence: `dim A_3(R′) = [q^3]C′` at every pair.
**Hypotheses for "`R′` ≅ the true `R`":** Conj. 31.3 (shapes and `±1`), `dim A_3 = [q^3]C′` for the true `B` (computed
in the seven cases; would follow from Koszulity), Rule 32.8's correctness at the covered types and the compatibility
(H-λ) of its normalisation with the `±1` one (computed). **Not a hypothesis:** Rule G — the procedure decides it. The
uniqueness statement "`S` is one orbit" needs none of these beyond the definition of `S`; it is a computation.
[after R34: the list of hypotheses for "`R′` ≅ the true `R`" above is incomplete; add (H-span) "the 2-cycles span
`B_2(T,T)`" at the uncovered types, (H-pos) positivity with `[q^1]C′ ≤ 1`, and Rule 32.8's own inputs (Prop. 32.4,
`Φ ≠ 0` at inversion arrows, the stored `g_T`, Lemma 32.0) — complete list in §8. The uniqueness computation needs the
code that ran to be right (R34 §1, §5.5).]

## Predictions

* [after R34: the blind status of each prediction — verifiable from git, author's word backed by the hash in the log,
  or no record — is given after the last prediction, below P34.7.]
* **P34.1** (written 2026-12-02 09:44, file `checks/34_data/pred_P34_1.txt`, SHA-256
  `5a14d03db17d87756d81a35e7e7c08e7645cb099404d716ace105d28e93f8f84`; before any run of `34_prop.py` / `34_verify.py` on
  D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2; sl_4 ω_2 had been run as a code test and is a finding case): in each of these
  four all-whole cases (a) no inconsistency; (b) every sign bit pinned in the slice; (c) existence check holds at every
  pair; (d) the reconstruction equals the stored `R` up to an arrow sign change; (e) every admissible set enumerated is
  affine. (sl_6 ω_2 is the first global test of Rule G there.)
* **P34.2** (written 2026-12-02 09:52, file `checks/34_data/pred_P34_2.txt`, SHA-256
  `8a6586b80b75031ed1372d170a45b0dac2655a611aa7fb700a92fc5bc58d82d5` — the first version of the file, hashed at 09:52,
  had the clock time wrongly as "about 10:25"; corrected within the same minute, before any run used it): in **both**
  sl_6 ω_3 and D_5 ω_5, (a) no inconsistency; (b) complete — `D(T)` certified at every type, every bit pinned in the
  slice, i.e. `R` determined up to an arrow sign change by the input; (c) existence at every pair; (d) equal to the
  stored `R` up to an arrow sign change; (e) every admissible set affine; (f) at most 6 rounds after round 0.
  Control: with `--no-rule` nothing is certified (≥ 1000 types unknown). Subjective confidence: (b) ≈ 65 %, (e) ≈ 80 %,
  (f) ≈ 70 %. Written before any `34_prop.py` run on either case (only `34_cartan.py`, `34_rescale.py` had run; `34_rule.py`
  was running on sl_6 ω_3).
  **[after R34] P34.2 was never tested at D_5 ω_5.** The procedure was changed (step 2′, `--bounds`, added at 11:36
  after the stopped sl_6 ω_3 starts, and made the plan for D_5 ω_5 in P34.5 at 12:25) before any `34_prop.py` run on
  D_5 ω_5; every D_5 ω_5 propagation used `--bounds` (watchdog headers of `34_logs/prop_D5_w5*.log`). So the D_5 ω_5
  half of P34.2 (the baseline procedure) was **abandoned untested**, and its `--no-rule` control was not run either. The
  outcome given in §4.1 is for sl_6 ω_3 only; earlier versions of this file did not say so (R34 §3.2).
* **P34.3** (negative controls; written 2026-12-02 10:44, file `checks/34_data/pred_P34_3.txt`, SHA-256
  `d812c19a4f2cf3edf1b96560349b082d76c70f1e9dc178c0b46660aa48ed67a9`; written 20 s after the start of the main sl_6 ω_3
  run, whose output had not been read; before any control run): on sl_6 ω_3 (i) `--seed-wrong-D 2` (one 2-cycle sign
  flipped in the rule space of the covered type 2, next to unknown types) is detected as an inconsistency; (ii)
  `--seed-wrong-c3 1003,2` (`[q^3]C′` + 1 at a non-adjacent pair from a complement type) is detected; (iii) `--no-rule`
  stalls with ≥ 1000 types unknown; (iv) `34_flip.py` on the reconstruction: every sampled single bit flip and single
  2-cycle sign flip changes some `dim A_3`. The same (i), (ii), (iv) for D_5 ω_5 with the analogous choices.
  **Outcome:** (i) void as written — the automatic choice flips the 2-cycle (2, 7), a gauge change of the input
  (`34_gaugecheck.py`); replaced by P34.6(b), detected; (ii) **held** (detected in round 0); (iii) **not run**;
  (iv) **held** for sl_6 ω_3 and D_5 ω_5 (single flips); (i), (ii) for D_5 ω_5 **not run**.
  **[after R34: (i) corrected]** "void" was too generous. Accurate: **(i) not run; as written it would not have been
  detected** — the automatic choice flips the 2-cycle (2, 7), and `{2}` is a singleton matroid component of `D(7)`, so
  the seeded input is a gauge transform of the true one (`34_gaugecheck.py`; confirmed with the referee's own criterion,
  `R34_logs/gauge_controls.log`, a console log without watchdog line). The prediction "detected" would therefore have
  failed — for the reason its own text anticipated ("unless the flipped space is gauge-equivalent to the true one").
  The non-gauge replacement is P34.6(b) (detected).
* **P34.4** (written 2026-12-02 12:24 after the baseline sl_6 ω_3 stall, before any `--bounds`/`--branch` run; file
  `checks/34_data/pred_P34_4.txt`, SHA-256 `d79dd51665350d4c35d158c2425673a6828bd43198feedd011c68498ac8daaac`; the first
  hash `2b975c61…` belonged to the same text with the clock time wrongly "about 12:45", corrected within the minute
  before the run): resumed from the baseline with `--bounds --branch 6`, exactly one branch survives, complete,
  existence holds, equal to the stored `R` up to signs. **Outcome: held in a stronger form (complete without branching),
  §4.2.**
* **P34.5** (written 2026-12-02 12:25, before any `34_rule.py` / `34_prop.py` run on D_5 ω_5; file
  `checks/34_data/pred_P34_5.txt`, SHA-256 `d506119eadd77601ec21cd5b816bdd25b155876e19f95c157d60f22605587520`): D_5 ω_5 from
  scratch with `--bounds --branch 8`: (a) no inconsistency; (b) complete without branching; (c) existence at every pair;
  (d) equal to the stored `R` up to signs; (e) every admissible set affine. Confidence (b) ≈ 70 %.
  **Outcome (run `34_logs/prop_D5_w5.log`, verification `verify_D5_w5.log`): (a) HELD — no inconsistency anywhere;
  (b) HELD — complete without branching (1630 / 1630, 148 092 / 148 092, freedom 0), in 3 productive rounds after round
  0; (c) HELD — existence at all 491 348 pairs; (d) HELD — equal to the stored `R` up to an arrow sign change;
  (e) FAILED — 21 admissible sets were not affine (15 already in round 0).** Deviations from the predicted command, all
  recorded in the RESUME NOTES: the run that decided it resumed from the round-0 checkpoint of an earlier run of the same
  command, and used `--cap 12 --compress --elim-once-per-round` (forced by memory and time; `--compress` is sound but
  may miss pins, which did not matter because everything was pinned, §4.4); `--branch 8` was not triggered.
* **P34.6** (controls; written 2026-12-03 12:40 after the D_5 ω_5 result and the sl_5 ω_2 controls of 02:35–02:48,
  before the runs below; file `checks/34_data/pred_P34_6.txt`, SHA-256
  `5aee8e345356ce858a379641172b28791be95901bf37f3dfbb6a8ef16973d1a8`): P34.3(i) as written is a gauge change (void) and is
  replaced by (b); (a) sl_5 ω_2 `--seed-wrong-D 0,18` detected; (b) sl_6 ω_3 `--seed-wrong-D 7,17` detected; (c) sl_6 ω_3
  `--seed-wrong-c3 1003,2` (= P34.3(ii)) detected; (d) every sampled single flip on the two complete triple-colour
  reconstructions detected. **Outcomes: (a), (b), (c), (d) all held** (§6).
  **[after R34] P34.6(d) has no recorded link to its run:** `34_flip.py` takes no `--pred`, the logs
  `34_logs/flip_{A5_w3,D5_w5}.log` (started 12:41:12 and 12:41:21, i.e. after the file's mtime 12:40:31) carry no hash, and
  the file was first committed at 13:16 (R34 §3.2). So (d) "held" is an outcome, but that it was predicted before those
  runs is by the author's word only. (The hashed text's "P34.3(i) … void" is the wording corrected under P34.3 above.)
* **P34.7** [after R34] (the from-scratch reproducibility run asked for by R34 §8 item 1; written by the fixer
  2026-12-03, file `checks/34_data/pred_P34_7.txt` last written 16:41:30 (mtime), the run started 16:41:43 (watchdog
  header) — so "before" is by 13 seconds and, as for P34.4 / P34.5, by the writer's word plus the hash; the clock time
  *inside* the file, "16:43", is a wrong estimate written in advance and was left uncorrected because the hash was
  already fixed; SHA-256 `557c06017707f6486e2bec93ab864a427ba0701a3f67a9f54af0c52ce18a450d`, printed at the top of the
  run's log `34_logs/prop_A5_w3_scratch.log`): sl_6 ω_3
  **from scratch** with the committed code, `sage -python 34_prop.py A5_w3 --bounds --branch 6 --tag scratch --pred
  P34_7` (no `--oracle`, `--partial`, `--resume`, `--load-round0`, `--compress`; defaults `--e1 12 --cap 16
  --elim-every 400`), then `34_verify.py A5_w3 --tag scratch`: (a) no inconsistency; (b) complete **without branching**
  (1120 / 1120 `D(T)`, 87 600 / 87 600 bits, freedom 0, slice 9019); (b′) if not, a stall with sign freedom ≤ 6 that
  the branching step closes with exactly one complete surviving leaf; (c) existence at all 258 890 pairs; (d) equal to
  the stored `R` up to an arrow sign change; (e) equal to `recon_A5_w3_bb` exactly (bits bit for bit, `D(T)` as
  subspaces; read-only comparison); (f) every admissible set affine; (g) ≤ 6 productive rounds after round 0; (h) under
  8 GB and 3 h. Main risk named in advance: a bounded pair is processed once (here in round 0, with a possibly wider
  interval and a coarser projection) and not re-processed until both ends are known, whereas the resumed run `bb`
  processed the 642 last waiting pairs only when every other bit was pinned — so a stall is possible. Confidence: (b)
  ≈ 50 %, (b) or (b′) ≈ 70 %, (f) ≈ 85 %. **Outcome (run `34_logs/prop_A5_w3_scratch.log`, watchdog exit 0 after
  2702 s, 5.03 GB; verification `verify_A5_w3_scratch.log`; §4.2′): ALL HELD** — (a) no inconsistency; (b) complete
  without branching (1120 / 1120, 87 600 / 87 600, freedom 0, slice 9019; (b′) not needed); (c) existence at
  258 890 / 258 890 pairs; (d) equal to the stored `R` up to an arrow sign change (99 002 equations, consistent);
  (e) bit for bit and `D` for `D` equal to `recon_A5_w3_bb`; (f) all 215 414 exact and 9892 bounded admissible sets
  affine; (g) 3 productive rounds after round 0; (h) 5.03 GB, 45 min. The risk named in advance did not materialise.

**Blind status of each prediction [after R34]** (the referee's assessment, R34 §3.2, from read-only `git log` /
`git show` — the fixer ran no git command — plus file times and the hash lines of the logs, which the fixer re-read:
every `--pred` run log prints the SHA-256 of its prediction file, equal to the hash quoted here; the six files'
mtimes are P34.1 12-02 09:44:43, P34.2 09:52:34, P34.3 10:44:24, P34.4 12:24:22, P34.5 12:25:52, P34.6 12-03 12:40:31).
Three levels: **verifiable from git** (the file is in a commit made before the runs it predicts); **author's word,
backed by the hash in the run log** (the log shows that the run used exactly this text, but not when the text was
written); **no record**.
* P34.1 — **verifiable from git for sl_6 ω_2 only** (first commit f41fda0, 12-02 10:01; the sl_6 ω_2 run 10:36). For
  sl_5 ω_2, D_4 ω_1, D_5 ω_1 (runs 09:50–09:56, in the same commit): **author's word + hash** in their logs. sl_4 ω_2 is a
  finding case.
* P34.2 — **verifiable from git** (f41fda0, before every A5_w3 propagation, first start 10:43:56). (Untested at D_5 ω_5,
  see above.)
* P34.3 — **verifiable from git** (6643953, 12-02 11:16; the controls ran 12-03).
* P34.4 — **author's word + hash**: mtime 12:24:22 = the start second of the `bb` run; first commit e5b750b 15:20.
* P34.5 — **author's word + hash**: mtime 12:25:52 = the start second of `rule D5_w5`; the hash is in the header of the
  first D_5 ω_5 propagation log (13:01, `prop_D5_w5_v1_killed_mem.log`) before any propagation output; first commit
  e5b750b 15:20.
* P34.6 — **(b), (c) verifiable from git** (1b93cae, 12-03 13:16: at that time the (7, 17) log held only its header,
  and (c) started 14:07); **(a) author's word + hash** (`ctl_A4_w2_wrongD_nongauge.log`, start 12:40:39); **(d) no record**
  (no hash in the flip logs).
* P34.7 (the fixer's) — **writer's word + hash**: file mtime 16:41:30, run start 16:41:43, hash in
  `prop_A5_w3_scratch.log`; not committed before the run (the coordinator commits).
* The two clock-time corrections disclosed above (P34.2, P34.4) are by the author's word (the uncorrected versions were
  never committed or hashed in a log); the referee found no third correction (R34 §3.2).

## 8. Status

**Proved** (elementary, in this file): the gauge description (§1.1–1.2); the slice lemma (every `G₀`-orbit meets the
slice once, §1.4); exactness of the enumeration modulo the local gauge (R31 §3.1, restated); validity of affine hulls
and of the rank-interval relaxation (step 2′); the certificate identity `dim(D ∩ Z) = rank(other) + dim D − (#paths −
[q^3]C′)` (R31 §5.3); `rank_2 ≤ rank_ℚ` for the uniqueness of the `±1` normalisation (§1.5).

**Proved by the referee, not by me [after R34]** — the soundness of each step *as coded*, proved in `R34_referee.md`
§1 (the referee read `34_lib.py`, `34_prop.py` and the helpers they import, line by line); quoted here, not re-proved:
* **Gauge and slice** (Lemma R34.1, R34 §1.1): for a subspace `D ⊂ ℚ^N`, the classes of "share the support of an RREF
  row" are the connected components of the matroid of `D`, `D` is the direct sum of its parts on them, and a coordinate
  sign change preserves `D` iff it is constant on every class. Hence `G₀` as computed (flip both arrows of an edge; flip
  one orientation of every edge of a class) is exactly the group of arrow sign changes preserving the known `D`'s. Every
  coset `b + L` meets the slice `{b_F = 0}` once; the slice is fixed once from `K₀`, later types are deduced, never
  gauge-fixed again.
* **Local enumeration modulo the local gauge** (Lemma R34.2, §1.2): the rank of a pair's degree-3 rows is invariant
  under the image of the sign changes preserving the `D`'s in its rows; `enumerate_pair`'s reduction and bit order are
  right — nothing is excluded that should not be. **Affine hulls and "pinned"** (§1.3): valid with non-affine sets.
* **Rank-interval step 2′** (Lemma R34.3, §1.4): `rank(A ∪ B) − |B| ≤ rank A ≤ rank(A ∪ B)`; the number of dropped
  rows is `d_X` because the candidates in `S` have `dim D(X) = d_X` by definition (this is where (H-span) enters for the
  true `R`); `process_bounded` excludes only on a modular rank above `r0` or an exact rank below the lower end.
* **Safe direction of modular ranks** (§1.5): `rank mod p ≤ rank_ℚ`; exclusions only in the certain direction; the
  consequence is that admissible sets are *supersets* — hence "not affine" was not exact (§4.4).
* **Random compression** (§1.6): every compressed row is a GF(2) sum of residual equations, hence valid; compression can
  only lose pins and under-report the rank; a contradiction in the compressed core is genuine; the conclusion "every
  bit pinned" is as exact as an uncompressed one, given the code is correct.
* **Certificate** (Lemma R34.4, §1.7; = R31 §5.3): `dim(D(T) ∩ Z) = rank O + d_T − r0` for every candidate; the code
  requires every bit of the pair pinned, computes `Z` by an exact left kernel, counts out-of-range `m` as an
  inconsistency; `zcache` is sound.
* **Completeness of the existence check** (§1.8): it looks only at pairs joined by 3-paths; this is complete because
  `[q^3]C′ = 0` at every pair not joined by 3-paths in all seven cases [computed by the referee,
  `R34_logs/cartan_vs_r31.log`]. **Resume / checkpoint** (§1.9): sound provided the earlier deductions were valid.
* Referee's verdict (R34 §1): every step, as coded, is a valid deduction; what the result rests on beyond the logic is
  the correctness of the code that actually ran — for sl_6 ω_3 partly a version that is not in the repository (§4.2).

**Confirmed independently by the referee [after R34]** (own scripts `checks/R34_*.py`, none importing `34_*`; exact
arithmetic; every log cited ends with "# watchdog: exit 0" unless said otherwise; numbers re-read by the fixer in the
logs):
* `C′` mod `q^4`: the referee's own implementation of Lemma 26.1 equals 34's files entry by entry in sl_4 ω_2, D_4 ω_1,
  sl_5 ω_2 (`R34_logs/cartan_{A3_w2,D4_w1,A4_w2}.log`); 34's files equal R31's product-based arrows, `#2-paths − dim R`
  (diagonal included) and `dim A_3` at every pair of all seven cases (`cartan_vs_r31.log`, a plain log).
* `rank_2 M` = 12 652 / 19 724 (uniqueness of the `±1` normalisation) in sl_6 ω_3 / D_5 ω_5
  (`R34_logs/recon_{A5_w3_bb,D5_w5}_all.log`).
* All-whole cases sl_4 ω_2, D_4 ω_1, sl_5 ω_2: one `G₀`-orbit, the stored one (§3; `brute_*.log`).
* **Existence at every pair:** `dim A_3(R′) = [q^3]C′` exactly (sage over ℚ) at **258 890 / 258 890** (sl_6 ω_3,
  `recon_A5_w3_bb`) and **491 348 / 491 348** (D_5 ω_5) pairs (`recon_A5_w3_bb_all.log`, `recon_D5_w5_all.log`).
* **Equality with the stored relations** up to an arrow sign change: own GF(2) solve for `ε` (consistent, rank 12 652 /
  19 724), then every block compared **exactly**: 78 664 off-diagonal + 1120 diagonal blocks equal (sl_6 ω_3; 5924 arrows
  flipped), 136 590 + 1630 equal (D_5 ω_5; 10 218 arrows flipped) (same logs).
* **Uniqueness, on regions only** (R34 §2.4; `checks/R34_region.py`):
  - sl_6 ω_3, radius 0 (`region_A5_w3_r0.log`, 231 s, 1.62 GB): free = the **7132** bits of the 2-path blocks touching
    the 28 stall types Σ (the 858 baseline-unpinned bits included) and the 28 `D(X)`, `X ∈ Σ`; the other 80 468 bits
    and 1092 `D`'s fixed at `R′`. 31 028 pairs with a free bit (642 by the rank interval), 53 400 equations, consistent;
    solution space of dimension **362 = dim image(H)** (`H` of dim 1482); all 28 `D`'s certified, equal to `R′`'s:
    **`R′` is the only solution up to gauge in the region.**
  - sl_6 ω_3, radius 1 (`region_A5_w3_r1.log`, 1004 s, 3.11 GB): free = **29 244** bits (blocks touching Σ or its
    neighbours) and the 28 `D`'s; 229 328 equations; solution space **1500 = dim image(H)** (`H` of dim 2620); in the
    slice of `H` all 29 244 bits pinned and 28 / 28 `D`'s certified, equal to `R′`'s: **unique up to gauge.**
  - D_5 ω_5 (`region_D5_w5_r2.log`, 1811 s, then `region_D5_w5_r2_slicerefine.log`, 473 s): Σ = the 131 types certified
    in rounds 2–3 of the decisive run (all 76 complements and 55 whole types); free = **34 264** bits of the blocks
    touching Σ and the 131 `D`'s. One pass leaves a solution space of dim 1925 against `dim image(H)` = 1915 (`H` of dim
    3545): 10 extra dimensions, as in 34's own round 1. Iterated in the slice of `H` (`--slice-refine`): round 1 dim 10,
    121 `D`'s; round 2 **dim 0**, the last 10 `D`'s; `R′` satisfies all 373 663 equations; 131 / 131 `D`'s equal to
    `R′`'s: **unique up to gauge in the region.**
  - **Scope:** these are uniqueness statements on regions — a second candidate that differs from `R′` also outside the
    region is not excluded by them. **Uniqueness over a whole case rests on the author's runs** (every step valid, as
    proved by the referee), and for sl_6 ω_3 now also on the from-scratch run with the committed code, §4.2′ (complete,
    single point in the slice, equal to the earlier `R′` bit for bit). That run is the author's algorithm again, not an
    independent check of it.
* Non-affine sets of D_5 ω_5: exactly 3 admissible classes at each of the 10 listed pairs (`nonaff_D5_w5.log`; §4.4).
* Slice sizes 9019 / 12 396 and `dim G₀` 10 139 / 14 026 (`R34_logs/slice_sizes.log`, a console log without watchdog
  line); the gauge status of every seeded-`D` control (`gauge_controls.log`, console); the D_6 ω_6 counts of §5 (from the
  stored files; R34 §2.6; console).
* **Cross-check with front 37** (R34 §4, `checks/R34_x37.py`, `R34_logs/x37_{A5_w3,D5_w5}.log`): at **all 56 028**
  (sl_6 ω_3) and **all 113 296** (D_5 ω_5) whole pairs, 37's rule and 34's `R′` have the same middles and dimensions,
  coefficients `±1`, and **agree up to one global arrow sign change** (GF(2) system consistent, rank 10 523 / 17 830;
  every block equal after `ε`, exact). Neither front is ground truth; the inputs of the two methods are independent
  (34: `C′` and Rule 32.8 at covered types; 37: push–pull coordinates).
* *Not re-run by the referee:* the all-whole cases D_5 ω_1, sl_6 ω_2; the 11 unlisted non-affine sets; the baseline's
  lost `34_lib.py`; the D_4 ω_1 flip run and the verifier controls (no logs) (R34 §9).

**Computed** (exact; scripts and logs named at each statement):
* `C′` mod `q^4` from the states in all seven cases (sums = R31's); Rule 32.8 certificates at every covered type of all
  seven cases (and the partial rule at 297 / 540 and 458 / 624 uncovered whole types of sl_6 ω_3 / D_5 ω_5).
* Uniqueness of the `±1` normalisation (up to vertex rescaling, common scalar, signs) in all seven cases — new for
  sl_6 ω_3 and D_5 ω_5; hence the diagonal coefficients `4` (sl_6 ω_3) and `3, 5/2` (D_5 ω_5) are invariants up to sign.
* All-whole cases: the products-free procedure determines `R` up to arrow signs and reproduces the stored `R` (five
  cases; first global test of Rule G on sl_6 ω_2).
* **sl_6 ω_3: the candidate set is a single sign-orbit and equals the stored `R` up to signs** (§4.2), with step 2′; the
  procedure without step 2′ stalls (§4.1).
  [after R34: as first computed (§4.2) by resuming deductions of code versions not in the repository; **reproduced from
  scratch with the committed code** (§4.2′, P34.7: complete without branching, 2702 s, 5.03 GB, existence at all
  258 890 pairs, equal to the stored `R` up to an arrow sign change and bit for bit equal to `recon_A5_w3_bb`).]
* **D_5 ω_5: the same** (§4.4), with step 2′ and a sound random-compression elimination; 21 non-affine admissible sets.
  [after R34: "21 non-affine" as computed with one-sided modular ranks (supersets); exactly non-affine at the 10 listed
  pairs (referee, R34 §2.5); 21 of 414 264 exact sets, not of 426 838. The run continued from a round-0 checkpoint
  written by the 14:06 run of 2026-12-02 (`34_lib.py` before the compression of 15:47; round-0 numbers identical to
  the 13:01 run's); the checkpoint is in the volatile scratchpad and is regenerable with the committed code
  (`--save-round0`); the referee found this sound, `inputs_sig` enforcing the same input options (R34 §1.9).]
* Controls: §6.

**Conjectural inputs** (used, not proved): Conj. 31.3 (shapes and existence of the `±1` normalisation), `dim A_3 =
[q^3]C′` for the true `B` in general (computed in the seven cases), Rule 32.8 beyond the computed cases.
**[after R34: the list above was incomplete (R34 §5.5, §7 item 2). Complete list of the conjectural or computed inputs
needed for "the true `R` lies in `S`", hence for `R′ ≅ R` without the stored relations; for each, where it is used and
its status:]**
* **(H1) Conj. 31.3** — shapes of the off-diagonal blocks from `(k, [q^2]C′)` and the existence of the `±1`
  normalisation. *Used:* definition of the unknowns and of `S` (§1.3–1.4, step 2), the gauge description (§1.2). *Status:*
  computed in the seven cases (R31), conjectural in general.
* **(H2) `dim A_3 = [q^3]C′`** for the true `B` at every pair. *Used:* the defining condition of `S`; the certificate
  (step 3: `m` is read off `[q^3]C′`); the rank interval (step 2′: `r0`). *Status:* computed in the seven cases
  (31 §2.2, R31 §6; the referee checked `[q^3]C′` = R31's `dim A_3` at every pair joined by 3-paths and `[q^3] = 0`
  elsewhere, all seven cases, `R34_logs/cartan_vs_r31.log`); conjectural in general (would follow from Koszulity).
* **(H3) Rule 32.8 at the covered types, with its own inputs:** Prop. 32.4 for inversion-free arrows (proved, given the
  push–pull description of the arrows); `Φ_TU ≠ 0` at inversion arrows (computed); the stored idempotents `g_T`;
  Lemma 32.0 (`rank(Id) ≤ dim B_2(T,T)`, so the evaluated certificate `rank(Id) = dim B_2(T,T)` forces the true
  `D(T)`, R34 §6). *Used:* the known diagonal spaces `K₀` at the start, hence `G₀`, the slice, and every pair with a
  covered end. *Status:* certified type by type in the seven cases (`34_logs/rule_*.log`); conjectural beyond them.
* **(H-λ) compatibility of the push–pull normalisation with the `±1` normalisation** (`λ_TU = 1`: canonical arrow
  `= Φ_TU` at the arrows between whole types). *Used:* so that Rule 32.8's `D(T)` (given in the `Φ` normalisation) is
  the `D(T)` of the true `R` in the `±1` normalisation (§1.3; R34 §1.1 "one point the write-up does not make"). Not
  needed at complement arrows (their scale is free). *Status:* computed (R32 §3: all 11 526 whole arrows of sl_6 ω_3;
  samples of D_5 ω_5); named in §§1.3, 2, 7 but **missing from this list before the revision**.
* **(H-span) the 2-cycles at `T` span `B_2(T,T)`** at every type **not** covered by Rule 32.8 — this is what makes the
  true `D(T)` have dimension `d_T = |N(T)| − [q^2]C′_TT`. *Used:* in the definition of `S` (the unknown `D(T)` have
  dimension `d_T`); in the forced cases `D = 0` / `D = ℚ^{N(T)}` (part of `K₀`); in the rank-interval step 2′ (the
  number `Σ d_X` of dropped rows, Lemma R34.3); in the certificate (`d_T` in `m` and in the sum / intersection
  comparisons, Lemma R34.4). At covered types it is *proved* by Rule 32.8's certificate. *Status:* not stated before
  the revision; true numerically in all seven cases [computed by the referee: `[q^2]C′_TT = #2-cycles − dim D_stored(T)`
  at every type, the comparison of `R34_cartan_vs_r31.py` including `T = V`, log `R34_logs/cartan_vs_r31.log` — a
  check against the stored relations, not an input]; conjectural in general.
* **(H-pos) positivity and `[q^1]C′ ≤ 1`:** `B` positively graded with `B_0 = ⊕ k e_T` (`[q^0]C′ = δ`, no negative
  powers), and at most one arrow per ordered pair. *Used:* the quiver (arrows = `{[q^1]C′ = 1}`), the torus
  description of the gauge (§1.1, "since `dim e_T V e_U ≤ 1`"), (F5) of 26 §7.1. *Status:* computed in the seven cases
  (`34_cartan.py`, §1.5 "Also computed"; the referee recomputed `C′` from the states in sl_4 ω_2, D_4 ω_1, sl_5 ω_2,
  R34 §2.1); not proved in general (front 38 works on it).
* *Not an input:* Rule G (decided, §0). The certificate (step 3) needs nothing for the true `R` beyond (H2) and
  (H-span) (R34 §5.5). The uniqueness computation "`S ∩ slice = {R′}`" needs none of these — it is about `S` as defined —
  but it needs the code that ran to be right (R34 §1 Verdict; for sl_6 ω_3 see §4.2 on the code versions).

**Failed or withdrawn:** P34.2(b) for the procedure as first designed (stall on sl_6 ω_3); P34.5(e) (non-affine
admissible sets exist in D_5 ω_5); my first solver (`free_dim` wrong, incomplete pinning; found by unit tests and
fixed before any outcome was used); four stopped sl_6 ω_3 starts and five stopped / killed D_5 ω_5 runs (RESUME NOTES).

**Not checked / not done:** the D_6 ω_6 run (out of scope; §5 estimates); a referee's re-derivation of the slice
formalism and of the scripts; P34.3(i) as written (shown to be a gauge change, hence void, and replaced by the non-gauge
control (7, 17), §6); P34.3(iii) (`--no-rule` on sl_6 ω_3: not run within the time box — R32's combination run already
showed that without Rule 32.8 the certificate does not start); wrong-input controls on D_5 ω_5 (only the single-flip
controls on its reconstruction were run); a
from-scratch sl_6 ω_3 run with step 2′ (the complete result was obtained by resuming the baseline's deductions)
[after R34: now done, §4.2′ — complete and equal];
the 15 non-affine admissible sets of D_5 ω_5 were not analysed; `--partial` and `--branch` were implemented and tested
on small cases but not needed / not used in a decisive run.
**[after R34] Updates to this list:** the referee's re-derivation of the slice formalism and of the scripts has now
been made (R34 §1; "Proved by the referee" above); the from-scratch sl_6 ω_3 run with step 2′ has now been made with the
committed code (§4.2′, P34.7); of the 21 non-affine sets of D_5 ω_5, 10 were re-decided exactly by the referee (3
classes each, not affine; R34 §2.5), the other 11 not; still not done: P34.3(iii) `--no-rule`, wrong-input controls on
D_5 ω_5, a control of the rank-interval step with a seeded wrong `D`, logs of the D_4 ω_1 flip run and of the verifier
controls (R34 §8 items 8, 9; outside the fixer's brief, which allowed one run).

**Rules broken (recorded):** two jobs of "a few minutes" overlapped once (`prop D5_w1` with `rule A5_w3`, 2026-12-02
09:52); a few solver unit tests of seconds ran beside a heavy job; two log files were first named with `_local`
(renamed, see RESUME NOTES); the write-up was occasionally changed by a scripted text replacement or an append instead
of the Edit tool (targeted replacements, never a rewrite of the file); long jobs before 2026-12-03 06:46 ran without
`caffeinate -i`, which cost several runs to machine sleep.

**[after R34] Fixer's record.** Files added in the revision: `checks/34_data/pred_P34_7.txt`; the logs
`checks/34_logs/prop_A5_w3_scratch.log`, `verify_A5_w3_scratch.log`; the data `checks/34_data/recon_A5_w3_scratch.json.gz`
(the branching step was not triggered, so no leaf files). No script changed; the comparison for P34.7(e) was an inline,
read-only Python command (not saved as a file; its output is quoted in §4.2′). Slips of the fixer, recorded: the clock
time inside `pred_P34_7.txt` ("16:43") is wrong (file written 16:41:30; left as is because the hash was fixed); two
CURRENT STATE timestamps were first written ahead of the clock and corrected.

**Files** (all new): scripts `checks/34_cartan.py`, `34_rule.py`, `34_rescale.py`, `34_lib.py`, `34_prop.py`,
`34_verify.py` (verification only), `34_flip.py`, `34_diag.py`, `34_gaugecheck.py`, `34_oracle.py` (not used), batches
`34_batch_cartan.sh`, `34_batch_rule.sh`, `34_batch_controls.sh`; data `checks/34_data/` (cartan, rule, recon, pred
files); logs `checks/34_logs/`; scratch (regenerable) `SCRATCH/34_parts/` (round-0 checkpoint, solver unit tests
`t_solver*.py`, `t_locpin.py`, `t_core.py`).
