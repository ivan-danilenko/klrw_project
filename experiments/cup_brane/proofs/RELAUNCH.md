# Relaunch notes

## State saved 2026-12-03 about 15:40 PST (progress save on the owner's request; the session is running — nothing was stopped)

**Read this section first; the sections below are older and are history (the updates of 2026-12-03 inside the section
of 2026-12-02 16:40 give the details and the briefs of the fronts started since).** Everything on disk is committed and
pushed on `claude/youthful-ride-a6dudi`. The machine is on mains power; every long job is wrapped in `caffeinate -i`
under the watchdog. If the coordinator's session is restarted, the agents stop with it and can be resumed with their
context by a message to each (their jobs keep running).

Handed back since the save of 2026-12-02 (each has a STATUS row beginning with the current verdicts):
| front | subject | state |
|---|---|---|
| 34 | joint propagation of the relations | **refereed 16:38 (`R34`): correct in its exact sense; existence and equality confirmed independently, uniqueness on regions; repaired about 17:30, with a from-scratch `sl_6 ω_3` run from the committed code that completed and equals the stored relations** |
| 35 | complement types: idempotents and maps | **refereed 20:08 (`R35`): the formula is a conditional theorem; hypothesis (H3) fails at complement summands (non-vanishing computed there); the blind test at `D_5 ω_5` held in full; repaired about 20:27, with a new unrefereed §2′ (the formula without (H3), after `R38`)** |
| 36 | end-to-end: the minimal resolution for `D_6 ω_1` (new case) at parameters 1 | **refereed 16:35 (`R36`): confirmed with independent code, modulo the literature behind Thm 26.12; repaired about 17:00, with a new unrefereed corollary: every non-zero parameter point by an explicit rescaling isomorphism (36 §6′)** |
| 37 | local rule for the off-diagonal relations | refereed (`R37`) and repaired |
| 38 | proofs of the computed rules | **refereed 17:55 (`R38`): basis theorem and `Φ ≠ 0` are theorems; 'identity components suffice' holds only under (HI), which fails in `E_7 ω_7` (counterexample); the hypotheses `Φ ≠ 0`, `det N ≠ 0` of 32 / 35 / 37 can be dropped; repaired about 18:15** |

Running at this save: the four referees `R34`, `R35`, `R36`, `R38` (reports `R3x_referee.md`, each with RESUME NOTES at
its top; scripts `checks/R3x_*`). Each was asked at 15:40 to bring its notes up to date. When a referee hands back:
verify its key claims against the logs, update the STATUS row, commit, and start a fixer for the write-up (brief as for
the fixers of 32, 33, 37: apply the repair list, edit only the write-up, mark changes "[after R3x]", keep withdrawn
statements on record).

Where the project stands (unrefereed parts marked): terms — theorem (30); leading-state rule — theorem modulo
literature in the six project cases (33); idempotents at complement types — explicit formula (35, referee running);
relations — a local rule at whole pairs, a conditional theorem (37), global determination in the two stored
triple-colour cases (34, referee running); proofs removing computed hypotheses (38, referee running); **first new
resolution by the new method: `D_6 ω_1` at parameters 1 (36, referee running)**. Not reached: any case with complement
types beyond the stored ones (`sl_7 ω_3` is out of reach of the global propagation; the local rule plus 35's elements
is the route), the three threshold cases, parameters kept in the new case, Lean.

**Standing instruction of the owner, 2026-12-03 about 17:58: "Keep independently launching new agents to make progress
as you see fit", and "I won't be able to prioritize new work for the next 12 hours".** So from now on new lines of
work, referees and fixers are started on the coordinator's judgement and recorded here (this replaces "ask the owner
before starting"; the earlier limit of two agents at a time is lifted for now — "for the next 12 hours we don't have
to worry about tokens", said about 12:45).

Started about 18:00 on that basis:
* **Front 39, `sl_7 ω_3` by local rules** — `39_sl7_w3.md`, `checks/39_*`: a fully local pipeline for the relations
  (off-diagonal by 37's rule, diagonal by full coordinates in the basis of Thm 38.2 — not the identity-component
  shortcut, which `R38` showed false in general —, complement types by 35's elements), validated on the stored cases
  and `D_6 ω_1`; then the first new case with complement types, `sl_7 ω_3` (7914 types, 1278 complements), built and
  verified to the standard of Lemma 26.15 as far as resources allow. Up to 6 parallel workers, 24 GB.
* **Front 40, the main theorem consolidated** — `40_main_theorem.md`, `checks/40_*` (small tests only): one clean
  statement of what is proved about the resolution of the cup; whether the Koszul form needs (F4), (F5) (the
  coordinator's draft says no — to be proved or refuted); a referee pass on 36 §6′ (the rescaling isomorphism) and its
  general version for every simply-laced type; the explicit form with exact hypotheses; a dependency table.
* **Fixer for 38** after `R38` (edits only `38_proofs_of_rules.md`).
* **By the coordinator directly:** a from-scratch rerun of the `D_5 ω_5` propagation with the committed code
  (`34_prop.py D5_w5 --bounds --branch 8 --elim-every 100000 --cap 12 --compress --elim-once-per-round --tag scratch
  --pred P34_5`, then `34_verify.py D5_w5 --tag scratch`; logs `checks/34_logs/prop_D5_w5_scratch.log`,
  `verify_D5_w5_scratch.log`; under the watchdog, 8 GB), to close the loose end found by the fixer for 34 (the script
  was modified after the decisive run had started). Hashes of the scripts at the start are in the coordinator's log.
  **Finished 19:44: complete, equal to the stored relations, identical to the earlier reconstruction except for the
  tag** (STATUS row 34).
* still running: referee `R35`.
**Front 40 handed back about 18:33** (STATUS row 40): Theorem 40.1, the single statement on the resolution of the cup
for every minuscule pair, claimed unconditional modulo literature; Lemma 40.2 (linear ⇒ Koszul complex at the vertex)
removes (F4), (F5); Theorem 40.5, the rescaling isomorphism for every forest over any ring with invertible parameters;
36 §6′ found correct. **Referee `R40` started about 18:37** (report `R40_referee.md`, scripts `checks/R40_*`).
**`R40` handed back about 19:03:** Theorem 40.1 is a theorem for every minuscule pair modulo the listed literature; the
rescaling theorem and the Laurent-ring corollary confirmed (independent derivation and test); defects of provenance,
citation and wording only; repair list in `R40_referee.md` §9; **fixer for 40 ran about 19:05–19:23: all items applied**; the file
now has a "Setting and notation" section, Theorem 40.1 in the referee's wording (§2.1) and the `sl_2` illustration.
**`40_main_theorem.md` is the statement of record of the project's main theorem.**
**Front 39 handed back 23:37** (STATUS row 39): the `sl_7 ω_3` complex is built by local rules (191 770 summands) and
satisfies conditions 1, 3, 4 of Lemma 26.15 exactly; condition 2 is exact on a 5 % sample (klrw) and probabilistic
elsewhere (evaluation form modulo a prime), so the agent does not claim the minimal resolution. The local pipeline
reproduces all stored relation blocks of eight cases. Coordinator's check of the logs at 23:38: all exit 0, nothing running.
**Started about 23:41 on the coordinator's judgement (four agents, limits 4 + 4 + 3 + 1 processes, 12 + 14 + 9 + 2 GB):**
* **Referee `R39`** — `R39_referee.md`, `checks/R39_*`: independent check of 39 with its own code (conditions 1–4 from
  the data files, exact relations at blocks outside 39's sample, the stage-1 claim on a stored case, the hypotheses,
  the cost model); asked independently whether the evaluation checks can be made a proof; told not to read `41_*`.
* **Front 41, exact certificate** — `41_exact_certificate.md`, `checks/41_*`: prove or refute the sketch "one exact
  evaluation point with `R̃·M = 0`, rank `M ≥ b = [q²]C′` and `dim R̃ = n − b` gives `R̃` = the true relation space",
  then run it on all blocks of `sl_7 ω_3`; fallback: exact symbolic check or prioritised klrw products.
* **Front 42, `D_6 ω_6` preparation** — `42_d6w6_preparation.md`, `checks/42_*`: missing theory (run-length-4
  idempotent; complement idempotents with shifted summands / multiplicity), a faster engine, Cartan data, a pilot on
  about 100 first types, a production plan; the full run is not to be started by it.
* **Referee `R35b`** — `R35b_referee.md`, `checks/R35b_*`: the unrefereed 35 §2′ (Theorem 35.2′, Lemma 35.2″,
  Prop. 35.4′(c′), check (vi)).
**`R35b` handed back 2026-12-04 00:05:** no mathematical error in 35 §2′; repair list of 9 items; its §5 says what fails
at multiplicity ≥ 2 or with shifts (relevant to `D_6 ω_6`; front 42 was told about 00:06 to read it). **Fixer for 35 after
`R35b` started about 00:06** (edits only `35_complement_types.md`).
**Fixer for 35 handed back 00:14: all 9 items applied.** 35 is now refereed throughout (R35, R38, R35b) and repaired.
**`R39` handed back 2026-12-04 01:26** (STATUS row 39): 39's answer confirmed (conditions 1, 3, 4 exact; condition 2 not
proved over ℚ outside the klrw samples); main finding: the re-check modulo the same prime cannot detect a wrong
rational reconstruction; the referee proves independently that one exact integer point per block plus the rank
certificate would close the gap (the method front 41 is running). **Fixer for 39 started about 01:28** (edits only
`39_sl7_w3.md`; told not to read 41). Front 41's decisive run: 24 of 93 chunks certified at 01:03, expected end
about 02:15. Front 42 running.
**Fixer for 39 handed back 01:36: all 11 items applied.** 39 is refereed and repaired; its gap (condition 2 over ℚ) is
front 41's subject.
**Front 42 handed back 2026-12-04 02:03** (STATUS row 42): `D_6 ω_6` ready for production except 14 types with shifted
summands; new non-recursive idempotent formula (Thm 42.2, unrefereed); engine about 300× faster per arrow, relations
about 111 CPU-hours; pilot of 100 first types held; a diagonal-block failure traced to too few value sets and fixed.
Not ready: the 14 types, the Koszul complex at 1.67 million summands, verification / exact certificate. **The
production run is NOT started; the owner is to be asked first** (said to him at 23:45).
**Front 41 handed back 2026-12-04 02:04** (STATUS row 41): all 1 115 500 blocks of `sl_7 ω_3` certified exactly
(`R̃ = R`), so it claims the complex of 39 is the minimal resolution at parameters 1. **Started about 02:05–02:06:
referee `R42`** (`R42_referee.md`, `checks/R42_*`; must answer whether the `D_6 ω_6` production run may start as
planned) **and referee `R41`** (`R41_referee.md`, `checks/R41_*`). Limits 4 processes / 14 GB each.
Next, when they hand back: fixers for 41 and 42; if `R41` confirms, enter the result in 39 (title, §0, §7) and STATUS;
then one agent for the pieces `D_6 ω_6` still lacks (the 14 shifted types by Prop. 42.3, a level-by-level Koszul
complex for 1.67 million summands, verification by the exact certificate of 41). The production run itself
(about 110–180 CPU-hours) waits for the owner's word.
**Owner's instruction 2026-12-04 about 02:10: "try and start the D6 ω6 production run once the referee approves, use
CPUs as you like but check back with me for big token spend".** So: when `R42` says the run may start (after any
'before production' fixes), the coordinator starts it directly from the shell with `42_prod.py` (42 §5.2b: stages
cartan → idem → rel, parts under the watchdog with `caffeinate -i`, resumable chunk by chunk; `status` to check), with
as many processes as memory allows (3.5 GB each at the relation stage); no agent is needed to drive it. Agents beyond
the normal referee / fixer loop (several at once, or a new line of work) are to be put to the owner first.
**`R42` handed back 2026-12-04 03:22** (STATUS row 42): the production run may start after small code fixes (per-block
failure flag, atomic writes, complete idempotent files, a durable root, launch settings); the mathematics of 42 is
correct. **Fixer for 42 started about 03:24** (code `checks/42_*` and the write-up; tests in the scratch folder
`42fix_parts/`; it writes only the plan into the production root). **Production root: `proofs/prod_D6_w6/`** — inside
the project so that it survives a reboot, untracked, NEVER to be committed (about 1–2 GB; do not use `git add -A`).
A first attempt to name the root with `_local` (git-ignored) was refused by the permission system, in line with the
standing rule against `_local` names. When the fixer hands back: check its tests, commit the code, then start the
stages cartan → idem → rel with its exact commands (as many parts as memory allows; `R41` is still running with up to
4 processes / 14 GB), each part under `caffeinate -i` and the watchdog; check with `42_prod.py status`.
**`R41` handed back 2026-12-04 04:36** (STATUS row 41): verdict yes — the `sl_7 ω_3` complex of 39 is a verified
minimal resolution of the cup at parameters 1, modulo (1) the family hypotheses and literature behind 26 Lemma 26.15,
26 Thm 26.12, 40 Thm 40.1, (2) the classes of the complement modules by 39 §6 (A′), (3) 41's engine at values nobody
else computed; no mathematical error; 10 repair items (citations, provenance of pickles, parameters section).
**Fixer for 41 started 04:37** (edits `41_exact_certificate.md`; enters the result in `39_sl7_w3.md` with marks
"[after R41]"; at most one sentence in 40; one process, 2 GB). **It handed back 04:54**: all 10 items applied, the
result entered in 39 (§0, §4′, §6, §7) and in 40 §4.4 (one sentence); STATUS rows 39 and 41 updated. Front 41 and
`sl_7 ω_3` are closed for now; nothing of it is running.
**Fixer for 42 handed back 2026-12-04 04:36** (STATUS row 42; 42 §5.5–5.8; code committed as `a2b307c`): repairs 1, 2,
3, 6, 7, 9–12 applied, 4 in part; open (42 §5.8): exact certificate of the 10 170 idempotents, arrow cosets equal
across chunks at the merge, the 14 types with K > 0. Relation chunks are now cut by a memory budget: 659 cartan
chunks, 757 relation chunks, 10 idempotent lists.
**PRODUCTION RUN OF `D_6 ω_6` STARTED 2026-12-04 04:38–04:39 by the coordinator from the shell.**
* **Root: `proofs/prod_D6_w6.nosync/`** (NOT `proofs/prod_D6_w6/`, which was removed): `~/Documents` is synced by
  iCloud, and the fixer saw the sync bring back deleted lists as conflict copies; iCloud skips names ending in
  `.nosync`. The plan there is identical to the fixer's (`diff -rq` of the lists; manifests equal except the time;
  `42_plancheck.py check`: all hold; logs `42_logs/prod_plan_nosync.log`, `prod_plan_check_nosync.log`). **Every
  command needs `--root proofs/prod_D6_w6.nosync`** (without it the driver finds no manifest in the default root and
  stops). Untracked, NEVER to be committed.
* Running since 04:38–04:39: `idem` in 3 parts (`42_logs/prod_idem_{0,1,2}of3.log`), `cartan` in 7 parts
  (`prod_cartan_{0..6}of7.log`); expected about 1 hour. Commands as in 42 §5.7 with `--root proofs/prod_D6_w6.nosync`
  appended after `--part i/N`.
* **`idem` and `cartan` FINISHED** (all 10 logs end `# watchdog: exit 0`; idem 2491–3209 s per part, peak 1.24 GB;
  cartan 5656–6006 s per part, peak 2.74 GB, about 11.4 process-hours with ten processes running). `status` at 06:19
  (`42_logs/prod_status_1204_0619.log`): cartan 659/659 complete with all checks true, idem 10/10 with rows 10 170
  built, certified, (Y-i) 10 170.
* **`rel` STARTED 2026-12-04 06:19 in 12 parts** (`--mem-gb 4 --timeout 259200`, logs `prod_rel_{0..11}of12.log`);
  about 111 CPU-hours, so expected to end between about 16:00 and 21:00 on 2026-12-04. Never two processes on the
  same part, never the same stage with two different N at once (a restart of `rel` must use N = 12).
* **`rel` FINISHED 2026-12-04 about 16:43** (all 12 logs end `# watchdog: exit 0`; 34 232–37 463 s per part, in all
  about 118.8 process-hours; peak 2.39 GB). **Final `status` at 16:44 (`42_logs/prod_status_1204_1644.log`): cartan
  659/659, idem 10/10, rel 757/757; "ALL CHUNKS DONE: blocks 9470210 (expected 9470210: W 4787094, D 22133,
  C 4660983); skipped 105868 (expected 105868)"; FLAGGED blocks 0; healed by a retry 0; first types skipped 0;
  "VERDICT: all stages complete, nothing flagged"; every check line true.** Nothing of the production run is running.
  The root `proofs/prod_D6_w6.nosync/` holds 498 MB (cartan 86 MB, rel 413 MB, idem 1 MB) and must be kept.
* What these relation blocks are and are not: computed modulo `P = 2³¹ − 1` with rational reconstruction and rank
  certificates, as in 39 before 41 — not yet exact over ℚ. Still to do for `D_6 ω_6` (42 §5.8): the 14 types with
  K > 0 (105 868 blocks), arrow cosets equal across chunks at the merge, the level-wise Koszul complex (1 666 274
  summands), the exact certificate of the relations (41's method) and of the 10 170 idempotents, a referee.
* **If the session or machine went down:** rename the logs that do not end with `# watchdog: exit 0` so that the name
  says why, then start the same commands again (same N per stage as before: idem 3, cartan 7, rel 12); finished chunks
  are skipped.
* After `rel`: final `status` must give the lines of 42 §5.7 ("ALL CHUNKS DONE: blocks 9470210 … skipped 105868",
  "VERDICT: all stages complete, nothing flagged"). Then the remaining pieces (the 14 types with K > 0, level-wise
  Koszul complex, exact certificate, exact idempotents) need an agent — **to be put to the owner first** (token spend).
(Older plan, superseded:) When they hand back: fixer for 39 after `R39` (and enter 41's result in 39's status); referee for 41 if it claims the
gap closed; fixer for 35 §2′ after `R35b`; referee for 42, then the decision on the `D_6 ω_6` production run (days of
machine time — tell the owner before starting it).
(Older queue line, superseded:) Queue: fixer for 35 when `R35` hands back; referees for 39 and 40 when they hand back; then, by the outcome of 39,
the threshold `D_6 ω_6` (complement idempotents at scale, runs of length 4).

Earlier list (superseded): fixers after the four referees; then, by the outcome, `sl_7 ω_3` by the local rule
with 35's elements (the first new case with complement types); a consolidation of the hypotheses across 32, 35, 37, 38
if `R38` confirms the proofs; a Laurent (parameters kept) version of the `D_6 ω_1` complex.

## State saved 2026-12-02 about 16:40 PST (progress save on the owner's request; the session is running — nothing was stopped)

**Read this section first; the sections below are older (the section of 10:00 the same day describes how fronts 34 and
35 were started and their briefs).** Everything written up to this save is committed and pushed on
`claude/youthful-ride-a6dudi`, including the partial work of the two running agents. Nothing of fronts 34, 35 has been
handed back, checked by the coordinator beyond the log lines named here, or refereed.

Two agents are running:
* **Front 34, joint propagation** (`34_joint_propagation.md`; RESUME NOTES at its top — they are not in chronological
  order, read all of them). By its notes and logs:
  * the five all-whole cases: complete, equal to the stored relations up to arrow signs (prediction P34.1 held);
  * **`sl_6 ω_3`: complete** — all 1120 diagonal spaces and all 87 600 sign bits determined without products, equal to
    the stored relations up to an arrow sign change (final lines of `checks/34_logs/prop_A5_w3_bb.log` and
    `verify_A5_w3_bb.log`, read by the coordinator). The procedure as first predicted stalled (28 types unknown,
    prediction P34.2(b) failed); a rank-interval step at pairs next to unknown types (`--bounds`) closed it (P34.4);
  * **`D_5 ω_5`: not decided.** Round 0 (55 min) is stored as a checkpoint in the scratchpad
    (`34_parts/round0_D5_w5_bounds.pkl`, regenerable); it has 15 admissible sets that are not affine. Three attempts at
    the later rounds were stopped by the agent (memory, speed, local pinning too weak; logs `prop_D5_w5_v*_*.log`).
    Running at the save: `34_prop.py D5_w5 --bounds --branch 8 …` from the checkpoint, under the watchdog (8 GB), log
    `checks/34_logs/prop_D5_w5.log`; then `34_verify.py D5_w5`, then the negative controls
    (`checks/34_batch_controls.sh`).
* **Front 35, complement types** (`35_complement_types.md`; RESUME NOTES at its top). By its notes and logs:
  * a splitting formula for the idempotent of a complement type (Theorem 35.2: the idempotent of a source or leading
    state minus the other summands, each split off by a push–pull pair), with a recursion when a summand is itself a
    complement; equal to the stored idempotent at all 117 complement types of `sl_6 ω_3`;
  * a rule for the degree-1 maps with a complement end ("Rule SHORT"), 2246 of 2246 arrows of `sl_6 ω_3`;
  * the cover idempotent of `D_6 ω_6` (class 32805) written by the formula, polynomial representation only;
  * **blind test on `D_5 ω_5` in progress**: predictions P35.1–P35.6 recorded 15:45 (`checks/35_data/pred_D5_w5.txt`);
    the battery `run_D5.sh` (scratchpad `35_parts/`, copy `run_D5_used.sh`) runs one job at a time through
    `checks/35_blind.py`; finished so far: decomposition, idempotents (formula = stored at all 76 complement types,
    controls detected — last lines of `checks/35_logs/idem_D5_w5_p1_ctl.log`, read by the coordinator), scalars;
    running at the save: `35_arrows.py D5_w5`; the battery is finished when `checks/35_logs/battery_D5_w5.done` exists.
**Update 2026-12-03 about 09:00.** The machine is set to sleep after one minute of idle time and was asleep most of
the night (on battery; `caffeinate -i` did not prevent it). Jobs stalled while the watchdog's wall clock kept counting,
and both agents were interrupted several times and resumed by the coordinator. Long runs only advance while the
machine is awake.
* **Front 35 handed back about 09:00** (STATUS row 35): idempotent formula and shape of the maps claimed proved modulo
  positivity; blind test on `D_5 ω_5` held for the idempotents and scalars (P35.1–P35.3), unfinished for the maps,
  the leading states and the diagonal rule (P35.4–P35.6; exact commands in the RESUME NOTES of 35, battery scripts in
  the scratchpad `35_parts/`). Nothing of 35 is running. **Referee `R35` started about 09:10** (report
  `R35_referee.md`, scripts `checks/R35_*`); it is also to finish P35.4–P35.6 under the recorded predictions.
* **Front 34**: `D_5 ω_5` still undecided; a run from the round-0 checkpoint was started 06:46 under `caffeinate -i`
  (log `checks/34_logs/prop_D5_w5.log`, wall-clock limit 21600 s) and had about two minutes of CPU time by 09:00;
  earlier attempts are kept as `prop_D5_w5_v1…v5_*.log`. Its RESUME NOTES begin with a "CURRENT STATE" block.

**Update 2026-12-03 about 12:40.** The machine is on mains power. **Front 34: the propagation is complete at
`D_5 ω_5`** (all 1630 diagonal spaces and 148 092 signs; equal to the stored relations up to an arrow sign change;
`checks/34_logs/prop_D5_w5.log`, `verify_D5_w5.log`, final lines read by the coordinator; 4.2 h, 5.6 GB; it used random
compression in the elimination and met 21 non-affine admissible sets — the agent is to say in what sense this is a
determination). The agent is writing up (controls, cost estimate for `D_6 ω_6`, final report). Referee `R35` is running
(its battery finishing the blind test of 35 at `D_5 ω_5`; proofs not yet checked).
**Decision of the owner, 2026-12-03 (asked "What agents should run next?", chose three of four lines offered):**
1. *End-to-end in a new case*: build a minimal resolution entirely by the new method (types, idempotents, maps,
   relations from the rules; then `d² = 0` and exactness) in a case never computed by brute force — `D_6 ω_1` first
   (all types whole), then `sl_7 ω_3` (first new case with complement types).
2. *Local sign rule*: a closed or local rule for the off-diagonal signs (and a proof of Rule G), from the two fully
   reconstructed triple-colour cases; the propagation's cost (4.2 h for 1630 types) puts `D_6 ω_6` (32 948 types) out of
   reach as it stands.
3. *Proofs of the computed rules*: the shape rule 31.3, "identity components suffice" (P32.2), Rule SHORT of 35, the
   scalar 1 of the push–pull arrows.
Not chosen: contracting-homotopy certificates for Lean.
**All three were started 2026-12-03 about 12:45 on the owner's instruction ("For the next 12 hours we don't have to
worry about tokens. Start all three agents I selected now"), so five agents run at once for now:**
* **Front 36, end-to-end** — `36_end_to_end.md`, `checks/36_*`: dry run of the whole product-free pipeline on a stored
  case, then `D_6 ω_1` (new), then `sl_7 ω_3` if in reach; verification by `d² = 0`, the tests of 28 and brute-force
  spot checks. Jobs up to 6 GB.
* **Front 37, local rule for the off-diagonal relations** — `37_offdiag_relations.md`, `checks/37_*`: components of the
  2-paths `Φ_TU Φ_UV` over the double cosets between the states of `T` and `V`; `R(T,V)` as a kernel, signs included;
  the shape rule and a closed sign formula; cost at `D_6 ω_6`. Jobs up to 4 GB.
* **Front 38, proofs of the computed rules** — `38_proofs_of_rules.md`, `checks/38_*` (small computations only):
  (a) identity components suffice (P32.2), (b) the scalar of the push–pull arrow and `Φ ≠ 0` at inversion arrows,
  (c) `[q¹]C′_TU ≤ 1`, (d) the arrow rule at complement types, (e) the simplest case of the shape rule.
* still running: front 34 (writing up; hand-back expected) and referee `R35`.
**2026-12-03 about 13:15: the coordinator's session was restarted; all five agents were stopped with it and resumed
at 13:20 with their context** (their jobs under the watchdog had kept running). The write-up of front 37 was first
named `37_local_relations.md` by the coordinator's mistake; that name is git-ignored (`*_local*`), so the agent was told
to rename it to `37_offdiag_relations.md`; until it has, the file exists only on disk. State at the restart, by the
agents' notes: 34 — `D_5 ω_5` done, controls running, hand-back near; R35 — blind predictions P35.4 (1970/1970), P35.5
(76/76) and the complement part of P35.6 (76/76) held, proofs not yet checked; 36 — dry run on `D_5 ω_1` held (P36.1),
`D_6 ω_1` next; 37 — in the three small cases the kernel of the `δ = 2` components of the 2-paths equals the stored
`R(T,V)` at every pair, signs included, and a basis statement (Prop. 37.2) is written; blind tests on four cases
started; 38 — a basis theorem for `B_2(T,T)` and `Φ_TU ≠ 0` for every move announced, proofs not yet in the file.
**Front 37 handed back about 13:45** (STATUS row 37; write-up renamed and now committed): a local rule for the
off-diagonal relations with signs, claimed proved under stated hypotheses, equal to the stored relations at every pair
tested (all pairs of six cases, the whole pairs of `D_5 ω_5`); one sub-prediction failed (P37.2(b)). Nothing of 37 is
running. **Referee `R37` started about 13:55** (report `R37_referee.md`, scripts `checks/R37_*`).
**Front 34 handed back about 14:40** (STATUS row 34): the relations of `sl_6 ω_3` and `D_5 ω_5` are determined up to
arrow signs by product-free input and equal the stored ones; cost estimate says the global propagation does not scale
to `D_6 ω_6`. Nothing of 34 is running. **Referee `R34` started about 14:50** (report `R34_referee.md`, scripts
`checks/R34_*`).
**`R37` handed back about 15:00** (STATUS row 37 has its verdicts): proofs correct; the local rule is a theorem in a
conditional form and reproduces the stored relations with signs wherever checked (independent code); overstatements
listed; 14 repair items, **all applied by the fixer (about 15:04–15:17)**. Nothing of R37 or its fixer is running.
**Front 38 handed back 15:16** (STATUS row 38): a basis theorem for `B_2(T,T)`, `Φ ≠ 0` for every move, "identity
components suffice" under a combinatorial hypothesis (HI) checked in twelve cases incl. the three thresholds, a
criterion for the arrows at complement types, commuting separated squares; `[q¹]C′ ≤ 1` not proved. If these stand they
remove computed hypotheses from 32, 35 and 37. Nothing of 38 is running. **Referee `R38` started about 15:17** (report
`R38_referee.md`, scripts `checks/R38_*`).
**Front 36 handed back about 15:30** (STATUS row 36): the minimal resolution of the cup for `D_6 ω_1` (never computed
before; 1624 types, 14 020 summands) built by the new method at parameters 1 and verified (`d² = 0` exactly through
klrw at every relation; the conditions of 26 Lemma 26.15); `sl_7 ω_3` out of reach with the global propagation.
Nothing of 36 is running. **Referee `R36` started about 15:35** (report `R36_referee.md`, scripts `checks/R36_*`).
Each write-up has RESUME NOTES with a "CURRENT STATE" block at its top; every long job is wrapped in `caffeinate -i`
under the watchdog. When 34 hands back: start referee `R34`; when `R35` hands back: start the fixer for 35.

If the session dies: for each front start a fresh agent (model Opus) with `README_FOR_PROVERS.md`, the write-up and its
scripts, and let it continue from the RESUME NOTES; briefs and rules as in the section of 10:00 below and under
"Standing decisions of the owner".

Also since 10:00: `experiments/cup_brane/CONVENTIONS.md` (parameters `r, t, u`, relations with signs, grading,
dictionary to the literature; a remark on `t_{cc'}` versus `t_{c'c}`, not refereed), written on the owner's request.
A page with strand diagrams of the lowest square of the first gluing step of `sl_4 ω_2` was made for the owner
(generator and check script only in the scratchpad folder `sq/`, not in the repository).

Next, not started (ask the owner first): referees for 34 and 35 after their hand-backs; then, if both hold at
`D_5 ω_5`, an end-to-end run of the product-free pipeline in a case never computed by brute force (`D_6 ω_1` or
`sl_7 ω_2`). Other open lines as listed in the section of 10:00.

## State saved 2026-12-02 about 10:00 PST (progress save on the owner's request; the session is running — nothing was stopped)

**Read this section first; everything below it is older and is history (the section of 2026-12-01 still holds for the
fronts not named here).** Everything written up to this save is committed and pushed on `claude/youthful-ride-a6dudi`,
including the partial work of the one running agent.

Finished since the save of 2026-12-01 (details in the STATUS rows, each of which begins with a note written after its
referee):
* **31 (off-diagonal relations):** refereed (`R31`) and repaired.
* **32 (diagonal relations):** refereed (`R32`, 2026-12-01 18:22) and repaired (all twelve items). The rule is correct at
  whole types with whole neighbours; with R31's linear certificate it reaches every type of `sl_6 ω_3` and `D_5 ω_5`
  *given the off-diagonal relations and `[q³]C′`*; what is missing near the complement types is the off-diagonal signs.
* **33 (leading-state rule, Conjecture 29.A):** refereed (`R33`, 17:32) and repaired (R1–R7). A theorem modulo the cited
  literature in all six project cases for every alphabet order; open only for `D_n` spin, `n ≥ 9`, general orders.
* **29:** the `D_6 ω_6` terms are complete (1 666 274 summands).

Running (two agents since about 12:15; at the save of 10:00 only the first; the owner chose "Joint propagation" on 2026-12-02 when asked for the next line of work):
* **Front 34, joint propagation** — write-up `34_joint_propagation.md` (RESUME NOTES at its top, with the exact order of
  the remaining runs), scripts `checks/34_*.py`, logs `checks/34_logs/`, data `checks/34_data/`. Question: in `sl_6 ω_3`
  and `D_5 ω_5`, are all quadratic relations of `B` determined up to rescaling of arrows by the types, states, arrows
  and `C′` through degree 3, without stored products (shape rule 31.3 + Rule G + Rule 32.8 + R31's certificate)? State
  at the save, by its notes: `C′` mod `q⁴` recomputed from the states in all seven cases; the propagation reproduces the
  stored relations up to signs in `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `D_5 ω_1` (prediction P34.1; not yet checked by
  me or a referee); job running: `34_rule.py A5_w3` under the watchdog (log `34_logs/rule_A5_w3.log`); then, one at a
  time: propagation and verification at `sl_6 ω_2`, `sl_6 ω_3`, Rule 32.8 at `D_5 ω_5` (about 50 min), propagation
  there, negative controls. Predictions are in `34_data/pred_*.txt`. The agent recorded one overlap of two jobs.
  If the session dies: start a fresh agent (model Opus) with `README_FOR_PROVERS.md`, the write-up and its scripts, and
  let it continue from the RESUME NOTES; the brief is the question above plus the "Rules for agents" under
  "Standing decisions of the owner" below (write only `34_*` files; no git; heavy jobs alone under `22_watch.py`).

* **Front 35, complement types** — started 2026-12-02 about 12:15 after the owner's "Can you start another agent if it
  makes sense?" (my choice among the lines offered: it is on the critical path, since the cover of the cup at all three
  threshold cases is a complement type, and it does not depend on front 34's code). Write-up `35_complement_types.md`
  (RESUME NOTES at its top once it exists), scripts `checks/35_*.py`, logs `checks/35_logs/`, data `checks/35_data/`.
  Question: explicit idempotents for complement types (leading-state divided-power idempotent minus the other
  summands, each split off by a push–pull pair) and explicit degree-1 maps into and out of them; derive on `sl_6 ω_3`,
  blind test on `D_5 ω_5`; extension of Rule 32.8 to types with complement neighbours; the formula for the cover type
  32805 of `D_6 ω_6`. Jobs of this agent: at most 4 GB under the watchdog. Front 34 had one network interruption
  (about 10:15, resumed 10:36 with its context).

Next, not started (ask the owner before starting; he was offered these on 2026-12-02 and chose only the first):
joint propagation (running); an end-to-end run of the product-free pipeline in a new all-whole case (`D_6 ω_1` or
`sl_7 ω_2`); the split–cross–merge form of the arrows at complement types; contracting-homotopy certificates for a Lean
statement (`sl_4 ω_2`, `D_4 ω_1`). Also open: a referee for 34 once it hands back; referee passes for 28, 22 Round 3,
21 rounds 7–8; loader slices 6–7. Out of scope by the owner's decision: braiding and link invariants, whole branes,
gluing formulas, Conjecture H; no reply to the outside experts is being sent.

## State saved 2026-12-01 (progress save on the owner's request; the session was still running — nothing was stopped)

**Read this section first; the sections below it are the state at the stop of 2026-11-30 10:35 and are history.**
Everything written up to this save is committed and pushed on `claude/youthful-ride-a6dudi`, including the partial work of
the two running agents. `STATUS.md` has one row per write-up (rows 26, 27 carry a dated note in the header of the file
rather than a rewritten row).

Results since the relaunch of 2026-11-30 17:00:
* **26 (Koszul construction):** refereed (`R26b`) and repaired; the seven stored complexes through `D_5 ω_5` are the minimal
  resolutions, every computation reproduced independently.
* **27 (terms):** repaired after `R27`; Lusztig's canonical basis computed from the quantum group alone equals 26's
  family in all seven cases (`checks/27_cb_*.py`).
* **30 (new): Theorem 30.1 — the classes of the indecomposable projectives are Lusztig's canonical basis**, for any
  simply-laced type and dominant red labels; refereed twice (`R30`, `R30b`), repaired; independent of Webster's sketched
  Thm 7.4. Corollary: for every minuscule pair the terms of the minimal resolution are the coefficients of the invariant
  vector in the canonical basis; self-dual simples (S) are a theorem.
* **29 (new): the `D_6 ω_6` type list is complete** (32 948); refereed (`R29`: correct and complete as far as tested).
  Leading-state rule = Conjecture 29.A (computed in four cases; given 30.1 it is a statement about Lusztig's basis of
  `U⁻`; Kleshchev–Ram's theorem when no root repeats; repeated roots open). At `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` the cover
  state is not whole; the cup's cover is a complement type (class 32 805 at `D_6 ω_6`).

Running at the time of the save (two agents; at most two at a time, by the owner's decision):
1. **Fixer for `R29`** — repairs in 29 and marked "[after R29]" notes in 25, 26, 27, 30 (in progress, partly written); and
   the `D_6 ω_6` terms, levels `h = 11–16` (levels ≤ 10 done: 1, 124, 677, 1877, 4472, 9069, 17080, 28878, 44410, 62490,
   82639). Job, from `proofs/checks` (resumes from the per-level checkpoint; `--cover 32805` is essential):
   `python3 22_watch.py --mem-gb 8 --timeout 43200 --log 29_logs/thresh_D6_w6.log -- python3 29_thresh.py D6_w6 --family 29_data/types_D6_w6.json.gz --cover 32805 --hmax 16 --threads 4 --out 29_data/terms_D6_w6.json.gz --resume`
   If the session dies: rerun that command, then finish R29's repair lists (§§5, 6 of `R29_referee.md`) and enter the
   terms in 29 §6. **FINISHED 2026-12-01 early afternoon; handed back; nothing of it is running.** The `D_6 ω_6` minimal
   resolution has 1 666 274 summands (levels in STATUS row 29 and 29 §6.1; file `checks/29_data/terms_D6_w6.json.gz`);
   all of R29's repair lists applied (29, and marked notes in 25, 26, 27, 30). The command above need not be rerun.
2. **Front 31, "toward the differential"** (`31_differential.md`, the owner's choice of 2026-12-01): describe the quadratic
   relations of the basic algebra / the differential of the minimal resolution without case-by-case KLRW products.
   **Handed back 2026-12-01 afternoon; nothing of it is running; not refereed** (STATUS row 31): a shape rule for the
   off-diagonal relations (Conjecture 31.3, blind test held), signs determined up to gauge by the degree-3 Cartan numbers
   in three cases (no closed rule; undecided on `D_5 ω_1`, where the global solve was killed at 9 GB — a leaner
   elimination, about an hour, would decide it), no rule for the diagonal relations. **Caution:**
   it reads the products of 2-paths from pickles in the session scratchpad (`…/scratchpad/koszul4_parts`, `31_parts`),
   which a reboot may clear; they are recomputable with `checks/31_batch_prod.sh` and `26_koszul4.py`.
3. **Front 32, "diagonal relations"** (the owner's choice of 2026-12-01 afternoon, taken over the recommended proof of
   Conjecture 29.A; started in the slot freed by front 31): find a rule for the relations among the 2-cycles
   `α_{TU}α_{UT}` at one type — the part of the differential for which 31 found none — or describe the obstruction
   precisely. Write-up `32_diagonal_relations.md` (RESUME NOTES at its top once it exists), scripts `checks/32_*.py`.
   Plan in its brief: the 2-cycles as explicit elements; classify arrows by move type and look for a closed formula per
   type (thick calculus); the braid part of `B_2(T,T)`; predictions before blind tests on `D_5 ω_1`, `sl_6 ω_2`, then
   `sl_6 ω_3`, `D_5 ω_5`; proofs. Just started at this save; nothing written yet. It reads 31's product pickles.
   **Handed back 2026-12-01 about 15:40** (STATUS row 32; not refereed; **referee `R32` started right after**, report
   `R32_referee.md`): a rule for the diagonal relations at whole types all of whose neighbours are whole (arrows =
   push–pull elements written from the states; 2-cycles by a Gysin formula), blind tests held; complement types not
   covered; no sign rule for arrows with same-colour inversions. One job of front 32 was still running at hand-back:
   `32_phirule.py A5_w3 --nocycle` (under the watchdog; log `checks/32_logs/phirule_A5_w3.log`; it tests "canonical
   arrow = push–pull element" on all 11 526 whole arrows of `sl_6 ω_3`; the write-up has only the sample).
   That run finished 15:57 (holds on all 11 526 arrows; entered in 32 §5).
   **`R32` handed back 2026-12-01 about 18:22** (STATUS row 32 has its verdicts): the rule and its proved core are
   correct; the conclusion "combining with R31's certificate does not close the gap" is wrong (it reaches every type
   of `sl_6 ω_3` and `D_5 ω_5`, given the off-diagonal relations and `[q³]C′`); P32.2 certified type by type; P32.3′
   fails also on `sl_6 ω_3` and is ill-posed; consequences for the resolution overstated. Repair list R1–R12 in
   `R32_referee.md`; **fixer for 32 ran about 18:27–18:42: all twelve items applied** (changes marked
   "[after R32]" in `32_diagonal_relations.md`). Nothing of R32 or of the fixer is running. With R31, R32 and R33
   back and repaired, fronts 31, 32, 33 are refereed.
   **2026-12-02 about 09:30: front 34 started on the owner's choice ("Joint propagation")** — write-up
   `34_joint_propagation.md`, scripts `checks/34_*`: in `sl_6 ω_3` and `D_5 ω_5`, can the off-diagonal signs and the
   diagonal relations at and near the complement types be determined together from the states and `C′` alone (Conj.
   31.3 shapes + Rule G + Rule 32.8 + R31's linear certificate), without KLRW products; checked against stored data.
   It is the only agent running.
4. **Front 33, proof of Conjecture 29.A for repeated roots** and 5. **referee `R31` for front 31** — both started
   2026-12-01 about 14:15 on the owner's explicit request ("Start agents working on the proof you recommended, and a
   referee pass for front 4"), so four agents run at once for now. Write-ups `33_leading_state_proof.md` (route:
   `R29_referee.md` §§2.4–2.5; literature read verbatim from arXiv sources) and `R31_referee.md` (own recomputation of
   the relation spaces; is to decide the open sign test P31.6 at `D_5 ω_1`). Each has RESUME NOTES at its top once it
   exists. Each agent may run one job above 1 GB at a time under `22_watch.py`.
   **`R31` handed back 2026-12-01 about 15:30** (STATUS row 31 has its verdicts): numbers of 31 confirmed, P31.6
   decided (Rule G holds on `D_5 ω_1`), three statements of 31 wrong or overstated; repair list R1–R13 in
   `R31_referee.md`; the fixer for 31 **finished about 15:48: all thirteen items applied**, nothing of it is running.
   **Front 33 handed back 2026-12-01 about 15:40** (STATUS row 33): claims 29.A as a theorem modulo literature in all
   six cases of the project for every alphabet order; open only for `D_n` spin, `n ≥ 9`, general orders. Not refereed;
   **referee `R33` started right after** (report `R33_referee.md`, scripts `checks/R33_*`). Nothing of 33 is running.
   **`R33` handed back 2026-12-01 about 17:32** (STATUS row 33 has its verdicts): no mathematical error in 33; 29.A is
   a theorem modulo the cited literature in the six project cases for every alphabet order; six minor defects, repair
   list R1–R8 in `R33_referee.md` §11; **fixer for 33 ran about 17:34–17:40: R1–R7 and the wording items applied**
   (changes marked "[after R33]" in `33_leading_state_proof.md`). Nothing of R33 or of the fixer is running.

Next, not started (ask the owner before starting; his order so far: referee loop → `D_6` → canonical basis → prove the
identification → toward the differential → diagonal relations): a referee pass for 31 (with the undecided sign test at
`D_5 ω_1`); a proof of Conjecture 29.A for repeated roots (route in `R29_referee.md` §2);
canonical-basis terms at `sl_7 ω_3` / the thresholds by a scalable method (R29's projection test is a start); referee
passes for 28, 22 Round 3, 21 rounds 7–8; loader slices 6–7. Out of scope by the owner's decision: braiding and link
invariants, whole branes, gluing formulas, Conjecture H; no reply to the outside experts is being drafted.
Large raw files kept only locally are listed in `checks/26_data/README_large_files.txt` and
`checks/29_data/README_large_files.txt`; `checks/31_data/rel_A5_w3.json` and `rel_D5_w5.json` are committed as `.json.gz`.

---------------------------------------------------------------------------------------------------------------------------

# Relaunch notes of the stop (state saved 2026-11-30, about 10:35 PST)

All agents and compute jobs of the session were stopped on the owner's request; everything is committed and pushed on
branch `claude/youthful-ride-a6dudi`. This file says what was running, what is unfinished, and how to resume.
The full state of every front is `STATUS.md` (one row per write-up); every write-up has RESUME NOTES at its top.

## Standing decisions of the owner

* The **minimal projective resolution of the cup** is the deliverable; stable envelopes, gluing maps and whole branes are
  not the main target (2026-11-30). Purpose: explicit derived functors; any explicit representative will do.
* Conjecture H (front 07) is paused.
* Sub-agents run on Opus, a few at a time, and save their write-ups incrementally. Nothing under `klrw/` is modified;
  the PDF in `experiments/` stays untracked; work only on this branch.
* Rules for agents: write only inside `proofs/`; no commits by agents; no package installs; no `_local` in file names
  (git-ignored) and no `.c` files (git-ignored; keep C sources as `.txt`); every job above about 1 GB runs alone under
  `python3 proofs/checks/22_watch.py --mem-gb N --timeout S --log LOG -- CMD`.

## Where the mathematics stands (one line each; details in STATUS.md)

* **Theorem (25, refereed, modulo cited literature):** for every simply-laced minuscule pair the minimal resolution of the
  cup has length `2N`, is linear at every type and is self-dual.
* **Construction (26):** the minimal resolution as the Koszul complex built from the indecomposable projectives, the
  degree-1 maps and their degree-2 products; explicit complexes with `d² = 0` over the Laurent ring through `D_5 ω_5`
  (20 108 summands). Its main theorem (26.12) is **under referee** (`R26b`, unfinished, see below).
* **Terms (27):** the `Ext` polynomial of a type is the coefficient of `[P_T]` in the invariant vector — a theorem after
  two repairs; that `[P_T]` is Lusztig's canonical basis is unproved for the non-cyclotomic algebra and verified in three
  small cups only. Fixer unfinished (see below).
* **Using it (28, not refereed):** loader and derived Hom / Tor from the minimal resolutions, equal to the brane in every
  test; no braided invariant yet (`klrw`'s braiding functor needs `glue/patches.py`, which agents may now apply, see below).
* **Geometric model (23):** conjectural; verified type by type through `sl_6 ω_3`; no threshold case complete.

## What was running when the session was stopped

1. **Referee `R26b`** (Theorem 26.12, Prop. 26.13, the `D_5 ω_5` complex) — stopped at 10:32 with its verdicts written
   in `R26b_referee.md`: **Theorem 26.12 is a theorem (modulo the literature behind 25 Cor. 25.7 and the two cited inputs)
   after six repairs; no step of the proof fails**; the sentence "no positivity needed" is false; the step from the
   Laurent ring to a field was missing and is closed by the referee's Lemma R26b.2; Prop. 26.13 holds after minor fixes.
   `D_5 ω_5` checked with the referee's own code: all counts, `d² = 0` exactly at 460 sampled sources, all 21 354 arrows,
   all 1630 idempotents. **Unfinished:** `d²` at all sources and the independent rank / Koszul recomputation (12 of 40
   product chunks done; killed) — resume commands in the RESUME NOTES of the report. **Next: a fixer for `R26b`** (the six
   repairs; the missing §§10.3, 12′; the unreported failure of prediction P26.4 at `D_6 ω_6`, see item 3). Also from the
   referee: the `sl_7 ω_3` terms hold only given self-dual simples; building its 1278 complement idempotents would remove
   that condition.
2. **Fixer for `R27`** (terms formula): had been started 20 minutes before the stop and had written nothing yet —
   `27_terms_formula.md` is still the unrepaired version. To do from scratch: Part A, the repair list of `R27_referee.md`
   (above all E1: the write-up's "quantum-group check" never computed a canonical basis; E2: split the theorem into the
   coefficient formula and the unproved canonical-basis identification; E3: derive the normalisation from Webster
   1309.3796 Prop. 7.5); Part B, a genuine canonical-basis computation, independent of fronts 26 and 21, for `sl_6 ω_3`
   (the first case with complements), validated first against the referee's `checks/R27_cb.py` on the three small cups.
3. **Front 26, queued jobs** (no live agent; write-up §§8.3, 10.3 and a final status still to be filled in from the logs):
   * exactness by the fibre criterion (`checks/26_fibre.py`): **`D_5 ω_1` done — 6 states, all exact, negative control
     detected** (`26_logs/fibre_D5_w1.log`); **`sl_6 ω_2` done — 7 states, all exact** (`26_logs/fibre_A5_w2.log`);
     `sl_6 ω_3` was killed 67 min into its run — rerun:
     `python3 22_watch.py --mem-gb 6 --timeout 21600 --log 26_logs/fibre_A5_w3.log -- sage -python 26_fibre.py A5_w3 26_data/kosz26L_A5_w3.json.gz --states cup+random:1 --ncup 1 --seed 1 --neg`
     (from `proofs/checks`). None of these results is entered in the write-up yet.
   * **`D_6 ω_6` (half-spin): the type list came out incomplete.** `26_canon_fast.py` found 22 764 whole-state classes +
     10 024 complements = 32 788, against 32 948 simples (160 missing; `26_logs/canonfast_D6_w6.log`), and the terms run
     then stopped with "negative Ext coefficient: the types or the Cartan data are wrong" (`26_logs/thresh_D6_w6.log`).
     So the complement algorithm does not find every type at this threshold case. Not analysed, not in the write-up.
     **This is a new open problem, not a finished computation.** No `D_6 ω_6` terms exist.
4. **Loader check of the whole `sl_6 ω_3` brane file** (`checks/22_batch_loadcheck_A5_w3.sh`): slices 0–5 of 8 passed
   (7680 of 10 240 sources, no defect; `22_data/loadcheck_brane_A5_w3.jsonl`); slice 6 was killed in progress. Rerunning
   the script skips the finished slices. Low priority (the builder's own check passed at all sources).

## Not running, by decision

* Whole `D_5 ω_5` brane: stopped on cost (22 §R2.5b); one component checkpointed.
* `E_6 ω_1`, `sl_8 ω_4` terms: not started.

## Order of work after the relaunch (set by the owner, 2026-11-30 about 17:00; replaces the list written at the stop)

At most **two agents at a time**; the owner is asked before a new line of work is started.
1. **Referee loop on 26.** `R26b` finished 2026-11-30 evening (verdicts and the full recomputation through `D_5 ω_5`:
   `R26b_referee.md`; the "what was running" item 1 above is the state at the stop). Its fixer (repairs R1–R8, §§8.3, 10.3,
   12′ of 26, the `sl_6 ω_3` fibre rerun) was running when this was written.
2. **The 160 missing `D_6 ω_6` types** — front 29, `29_missing_projectives.md`, started 2026-11-30 evening. Approach agreed
   with the owner: a leading state for every type (Kleshchev–Ram good word of the Kostant partition, in divided-power root
   blocks, then the two red strands with their minuscule words) and a triangular recipe from Gram pairings; tested first
   on `sl_6 ω_3` and `D_5 ω_5`.
3. **Canonical-basis test of 27** (the `R27` fixer, item 2 above): not started.
* **Out of scope by the owner's decision:** braiding and link invariants ("we are after a most-general most-efficient
  resolution of just the cup brane"), whole branes, gluing formulas, Conjecture H. No reply to the outside expert for now.
* Lower priority, unassigned: loader slices 6–7 (item 4 above); referee passes for 28, for 22 Round 3, for 21 rounds 7–8.
* Answered by the owner after the stop (2026-11-30): **agents may apply `glue/patches.py`** (a runtime monkeypatch,
   `import patches; patches.install()`, Gurobi-free replacements for three solver calls; `klrw/` itself stays unmodified)
   — so the braided test of 28 §4.4 can be run; and the tracked files with `_local` in their names **have been renamed**
   (`_local` → `_loc`: 21 files, references updated in 45 write-ups and scripts; contents of old logs left as they were).
   Still unanswered: whether the Gelfand–Tsetlin zero-fibre description is a known or expected statement.
