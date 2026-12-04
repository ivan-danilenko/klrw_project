# 41. An exact certificate for the relations by evaluation at finitely many integer points (sl_7 ω_3, condition 2)

## RESUME NOTES

### CURRENT STATE [after R41] (`date`: 2026-12-04 04:53 PST — revision FINISHED; nothing of the fixer is running)

* **Refereed status** (§0, top): R41 (`R41_referee.md`, handed back 2026-12-04 04:36): the sl_7 ω_3 complex
  `39_data/kosz_A6_w3.json.gz` is a verified minimal resolution of the cup at parameters 1 (over every field of
  characteristic 0), **modulo** (1) the family hypotheses and literature behind 26 Lemma 26.15, 26 Thm 26.12 and 40 Thm
  40.1; (2) the classes of the complement modules `AG_T` via 39 §6 (A′); (3) the correctness of this file's engine at
  the values nobody else computed. No mathematical error. Other parameter points: §6 "Parameters".
* Revision after R41: fixer started 04:37 PST, finished 04:53 PST (by `date`). **All ten repair items applied** (REVISION
  NOTES below, item by item); none declined. Every changed passage is marked "[after R41]". The result was entered in
  `39_sl7_w3.md` (CURRENT STATE after R41, §0, §4′, §5, §6, §7, §8) and in one sentence of `40_main_theorem.md` §4.4.
  No computation was run; no script, log or data file was changed; read-only `git log` / `git diff` / `git status`,
  `ls -lT` and `stat` only.
* *To resume:* nothing pending for this file. Open for whoever continues: as in the block below (D_6 ω_6).

### CURRENT STATE (2026-12-04 02:02; superseded by the block above) — DONE; nothing running

* All tasks of the brief done (started 2026-12-03 23:41). §2 lemma and proof; §3 implementation; §4 tests and controls;
  §5 the decisive run: **all 1 115 500 blocks of sl_7 ω_3 certified `R̃ = R` exactly** (00:17–02:01, 93 chunks, every log
  `# watchdog: exit 0`; totals `41_logs/aggregate_A6_w3.log`); the linear half recomputed exactly; predictions
  (`41_data/pred_41_A6_w3.txt`, written 00:11, SHA-256 `a5439d6eb57eabf43202f44eec60f298685035ad103cfc8a39d4d64c64f719ff`)
  all held. §7 D_6 ω_6 cost sample (`cost_d6.log`, `cost_d6_diag.log`). Nothing of mine is running.
* **To reproduce** (from CB, each under `22_watch.py`): `41_idem.py A6_w3 --engine A1` and `--engine B8` (complement
  idempotents into the scratch folder `41_parts/`), then `python3 proofs/checks/41_batch.py
  proofs/checks/41_data/jobs_A6_w3.txt proofs/checks/41_data/batch_N_cert.txt` (resumable: finished chunks skipped,
  unfinished logs renamed `_v<k>_failed_or_cut`), then `python3 proofs/checks/41_aggregate.py
  proofs/checks/41_data/jobs_A6_w3.txt proofs/checks/41_data/pred_41_A6_w3.txt`; the linear half by the job file
  `41_data/jobs_A6_w3_d2.txt`. About 5 process-hours at load ≈ 20.
* Open, for whoever continues: D_6 ω_6 (§7: the point-economical evaluation (i)–(iii) and the complement idempotents)
  [after R41 (item 6): and the classes of the `AG_T` at D_6 ω_6, §7.1]; ~~an independent recomputation of the `[q²]C′`
  table at (C) blocks (§2.5(3)).~~ [after R41 (item 2): removed from the open items — already done: R39 recomputed `C′`
  mod `q³` from all `7914²` Gram series with his own code, equal to 39's `c2` at all 822 008 non-zero pairs (R39 §3.6),
  and R41 compared the stored `c2` with R39's file at every block (R41 Q3(iv), E2).]

## REVISION NOTES (after R41)

*Fixer for the referee report `R41_referee.md`, started 2026-12-04 04:37 PST (by `date`). Every changed passage is marked
"[after R41]". Statements and checks that R41 makes are entered as R41's, with the section of the report and R41's
grading ([verified independently] / [checked by reading] / [not checked]); nothing is added beyond what R41 proves,
computes or reads, except facts of record (file times, git history, log lines) established by the fixer where R41's
items 3 and 5 ask for them — each such fact says how it was established. Only this file, `39_sl7_w3.md` and one sentence
of `40_main_theorem.md` were edited, with the Edit tool. Status of each item of R41's repair list:*

* **R41-1 (E1; cite 39 §6 (A′) for `[AG_T]`, 35 Thm 35.2′ only as an alternative with its R35b status; the exact `λ`
  check a consequence of `G_T² = G_T` and `μ_W ≠ 0`)** — **applied**: §0 (status block; bracket in the second bullet;
  bracket after the sl_7 ω_3 bullet), §2.4 "(C), a complement end" (new paragraph: (A′), its inputs, the alternative
  route and its status), §2.5(3) (bracket), §5 conclusion (i) (bracket list after the conclusion), §6 "The value of `b`
  at (C) blocks" (marked superseded), §8 row "with a complement end (C)". *Also*, not named in the item but carrying
  the same stale route: §3.1 "Exact idempotent checks" (the line `ℚg_W` for complement `W` also by (A′), R41 Q1), §4.1
  last bullet (what the (C)-block value of `b` needs; R41's third exact proof of the idempotents), §8 row "family
  hypotheses". The 35-based sentences are kept in place, with the brackets.
* **R41-2 (E2; "modulo (ii)" replaced by the equality with R39's recomputation; the RESUME "open" item removed)** —
  **applied**: §5 conclusion, item (ii) of the bracket list after the conclusion (the original sentence kept above it);
  RESUME NOTES of 02:02, the open item struck through with a bracket (struck rather than deleted, so that the record of
  what was open at hand-back stays visible). *Also*: §0 (bracket after the sl_7 ω_3 bullet), §2.5(3) (bracket), §8 row
  "the stored table `[q²]C′`".
* **R41-3 (E3; declare the provenance of the cached complement idempotents)** — **applied**: §4.1 (bracket: what was
  undeclared, and R41's closing comparison) and §9 (d) (the facts, with how each was established: log headers and last
  lines, file times of all 2556 pickles, `git log` / `git diff`). Everything R41 asks to declare is declared. Beyond
  R41's wording, the fixer established from the record: the A1 run built all 1278 A1 pickles itself; the B8 pickles fall
  into five time windows (189 / 97 / 240 / 458 / 294) whose builders are named, with what cannot be attributed (the 24
  pickles of types 7000–7399 at 00:07:45–00:08:00: v2 recursively or the console test; v1's end time); and that the
  committed versions of `Gstore` before HEAD wrote through one shared temporary file name while up to three B8 builders
  ran at once — whether that ever collided is not recorded (flagged as not in R41).
* **R41-4 (E8; §6 "Parameters": the transport by 40 Cor. 40.6 / 40.7(b))** — **applied**: §6 "Parameters" (bracket:
  every non-zero point over a field of characteristic 0 by 40 Cor. 40.6 with `Θ = F_p`, components `c·F_p(Z_TU)`,
  idempotents `F_p(g_T)`; over every commutative ℚ-algebra with unit parameters as in 40 Cor. 40.7(b); nothing at a zero
  parameter, nothing over ℤ; the same "modulo" list). Also one sentence in the §0 status block. *Reading note:* 40 Cor.
  40.7(b) is stated for the complex of its part (a) (`D_6 ω_1`); R41 Q2 applies it "verbatim" to this complex; the
  write-up says so rather than citing it as if it named sl_7 ω_3.
* **R41-5 (E4; list the logs that predate a modification of their script, with the closest committed version)** —
  **applied**: §9 (e) (a table: every such log, the script(s) modified after its start, the closest committed version
  and its difference from HEAD; R41's assessment). Facts from the log headers, `ls -lT`, `git log` and `git diff`
  (read-only). Two differences from R41's list of ten: `klrwtest_A6_w3_v1_no_diagonal_blocks_sampled.log` (a superseded
  run) also predates its script (it is in `R41_logs/house_41.log`, not in R41's E4 list); and `41_klrwtest.py` imports
  `41_cert.py`, modified after both `klrwtest_A5_w3` logs (not flagged in `house_41.log`). Where the version that ran is
  not recorded, the table says so ("closest", never "equal").
* **R41-6 (E5; §7.1: the classes of the `AG_T` are also needed at D_6 ω_6)** — **applied**: §7.1 (bracket in the
  proviso, with R41's reason and its "wrong `b`" control), and the open items of the RESUME NOTES of 02:02.
* **R41-7 (E6; "8 orbits" generic, certified per block, not a theorem)** — **applied**: §2.4 "Points" (bracket with
  R41's wording and reason).
* **R41-8 (E7; §7.2: wall-clock seconds at load 13–28, not CPU; run-4 and complement types not sampled)** —
  **applied**: §7.2 (a bracket at its head with both points and R41's remarks on sample size; "CPU-h" replaced by
  "h (wall clock)" in the four bullets that extrapolate, each marked; the "tens of CPU-hours" estimate kept, it was
  already labelled "not measured"); §0 D_6 ω_6 bullet (bracket). 39's own figure "≈ 1300 CPU-h" is 39's and left as
  quoted.
* **R41-9 (E9; `Σ (n − b)` → `Σ b`)** — **applied**: §5 "Consistency" (old formula struck, corrected one written).
* **R41-10 (optional; §5 conclusion (iii): R41's independent cross-checks)** — **applied**: §5, item (iii) of the
  bracket list after the conclusion (R41 Q3 (i), (i′), (ii), (iii), (iv), with what R41 did not check); also the line
  "not in the list but harmless" (R41 Q2). And §0 (status block, item 3).

## 0. Answer (kept current)

**Status after R41 (refereed; report handed back 2026-12-04 04:36) [after R41].** Referee report `R41_referee.md`,
Verdict, in its wording: *Is the sl_7 ω_3 complex (`39_data/kosz_A6_w3.json.gz`) now a verified minimal resolution of
the cup at parameters 1? **Yes, modulo** the following, and nothing else that [R41] could find:*
1. *the family hypotheses and literature that 26 Lemma 26.15, 26 Thm 26.12 and 40 Thm 40.1 rest on — the basis theorem,
   positivity, (F2), (F3′), the count of simples — with (F1), (F4), (H1) and conditions 1, 3, 4 computed exactly by 39
   and recomputed by R39;* (for condition 1, R39's own grading, as entered in 39 §0, is "checked by R39 by reading for
   all arrows and exactly in klrw on his sample"; conditions 3, 4, (F1), (F4), (H1) were recomputed by R39 with his own
   code, 39 §3.6)
2. *the classes of the complement modules `AG_T`, which give `b = dim B_2` at blocks with a complement end. They follow
   from **39 §6 (A′)** (refereed by R39) together with the exact `G_T² = G_T` and `λ`'s (re-proved [by R41] with [its]
   own code at all 1278 complements);* (this file first cited 35 Thm 35.2′ with a stale status — corrected, item R41-1
   of the REVISION NOTES above; R41: "a citation repair, not a gap");
3. *the correctness of 41's engine at the values nobody else computed — the same proviso 41 itself states.* R41: 41's
   engine agrees with R41's independent engine at **every** value compared — all 2556 stored complement idempotents
   (1278 of engine A1, 1278 of engine B8, at sampled points; only some at every point of their orbits, R41 "What I did
   not check"), and every 2-path and 2-cycle of R41's 1970 sampled blocks (232 710 class values, 0 differences); R41's
   own exact certificate, with its own engine and points, passes at all 1970 sampled blocks of every kind (R41 Q3(i)).

*R41's findings otherwise:* **no mathematical error**; Lemmas 41.0, 41.1 and Corollary 41.2 correct; the arithmetic exact
(no float, no integer overflow in the modular projection); `b ≥ dim B_2` a theorem at all four kinds of block; R41's
recount of all 93 chunks confirms that the 1 115 500 records cover every block exactly once, all certified, with the
totals of §5. Two moderate defects (E1 stale citation of 35; E3 undeclared provenance of the cached complement
idempotents, closed by R41's comparison of every pickle with its own engine) and seven minor ones (E2, E4–E9); R41's
ten repair items are applied in this file as recorded item by item in the REVISION NOTES above. "Over every field of characteristic 0" holds (R41 Q2,
[checked by reading]). **Other parameter points** (R41 Q2; §6 "Parameters"): by 40 Cor. 40.6 with `Θ = F_p` (Thm 40.5)
at every point with all parameters non-zero over every field of characteristic 0, and over every commutative ℚ-algebra
with unit parameters by 40 Cor. 40.7(b) as R41 applies it (exact in positive degrees, `H_0` free with cup fibres) — with the same
"modulo" list; nothing at a zero parameter, nothing over ℤ.

*The answer as written at hand-back (02:02), with the corrections of R41 marked in place:*

* **The one-point sketch, attacked.** Its linear algebra is right, but its decisive step must be an *exact* vanishing,
  and one prime never gives that (`μ + P·e_U` passes modulo `P` and is not a relation; such vectors were built and
  rejected, §4.3); and the rank condition is necessary (at a degenerate point wrong relations vanish exactly, §4.3).
  [proved here]
* **Repaired and proved: Lemma 41.1 (exact certificate by finitely many points).** Evaluate the 2-paths' class
  coefficients **exactly** at integer points (rationals with denominators powers of `L = 2`, Lemma 41.0). If the rank
  reaches `b = [q²]C′_TV ≥ dim B_2(T, V)` (a rank modulo a prime is a valid lower bound), the evaluation is injective on
  the span of the 2-paths and `R` is exactly the left kernel; then exact vanishing of the stored rows gives `R̃ ⊆ R`,
  and `dim R̃ = n − b` gives `R̃ = R`. `R̃ ⊆ R` alone suffices for `d² = 0` (Cor. 41.2). No faithfulness of the polynomial
  representation, no randomness, no klrw. `b` is known by theory at (W) and (D) blocks (26 Lemma 26.1/26.2) and at (C)
  blocks through 35 Thm 35.2′, whose scalars `λ` are now checked exactly [after R41 (item 1): at (C) and Cdiag blocks
  through **39 §6 (A′)** (proved by R39 Q2) — `[AG_T]` is 26's combination, from the exact `G_T² = G_T`, `μ_W ≠ 0`, (H1),
  (F1), (F2), with no part of 35; 35 Thm 35.2′ is an alternative route (refereed by R35b: correct under (H1), (H2′),
  30 Thm 30.1(d′)); §2.4]. Any finite set of admissible points is allowed
  (the `G`-orbit is not needed as such); one base point sufficed at every off-diagonal block, diagonal blocks use all
  points of 8 orbits (one orbit loses the colour-wise run sums). [proved here; the sufficiency of the points: computed]
* **sl_7 ω_3 — condition 2 is now exact at every block.** All **1 115 500** blocks are certified `R̃ = R` by exact
  integer evaluation (803 294 W, 6636 D, 304 292 C, 1278 complement diagonals; no failure, no fallback), and the
  membership of all 39 416 205 non-zero `d²` coefficient vectors in `R̃` was recomputed exactly with own code. So
  **`d² = 0` holds exactly at all 50 639 376 components**, all four conditions of 26 Lemma 26.15 hold exactly, and 39's
  complex is the minimal graded projective resolution of the cup for sl_7 ω_3 at parameters 1 — modulo the family
  hypotheses of 39 §7 (35 Thm 35.2′ / positivity / literature), the stored `[q²]C′` table, and the correctness of the
  engine code (tested against 39's engine, against klrw on 151 products of all kinds, on two stored cases; §5 end,
  §8). No block is uncovered. [computed, exact; the inference: proved here] [after R41 (items 1, 2, 10): the "modulo"
  list now reads as in R41's verdict (top of this section): the family hypotheses and literature, with (F1), (F4), (H1)
  computed exactly by 39 and recomputed by R39; the classes of the `AG_T` by 39 §6 (A′) — not 35; the correctness of
  the engine at the values nobody else computed, now cross-checked against R41's independent engine. "The stored
  `[q²]C′` table" is no longer a separate item: it equals R39's independent recomputation at every block (R39 §3.6;
  recounted by R41 Q3(iv)), and `b ≥ dim B_2` is a theorem at every kind of block (R41 Q1).]
* **D_6 ω_6:** the same lemma *constructs* the relations exactly (left kernel at points where the rank is `b`) and needs
  no `N` matrices. Measured: arrows as cheap as 39's (mean 0.38 s, exact), one base point suffices at 30 / 30 sampled W
  blocks; with the present code the diagonal (arrows on 6 full orbits, ≈ 140 s per type) dominates — several hundred
  CPU-h for the whole types [after R41 (item 8): wall-clock hours at load 13–28, not CPU time, from a sample that
  excludes every type with a run of 4 and every complement type — §7.2], reducible by evaluating products only at the
  points needed (§7). Complement idempotents
  of D_6 ω_6 are not implemented.

## 1. The question

Front 39 built a complex `X` for sl_7 ω_3 at `r = t = u = 1` (`39_data/kosz_A6_w3.json.gz`) and verified conditions 1, 3,
4 of 26 Lemma 26.15 exactly. For condition 2 (`d² = 0`) it proved exactly that the coefficient vector of every `d²`
component lies in the stored relation space `R̃(T, V)` (`39_data/rel_A6_w3.json.gz`), but that **every row of `R̃(T, V)`
is a true relation among the explicit elements** only (i) exactly in klrw at 5.9 % of the blocks and (ii) in the
"evaluation form" everywhere (values modulo `P = 2³¹ − 1` at random points; probabilistic). The brief proposed a one-point
argument; this file attacks it, repairs it, proves it (§2), implements it with exact integer arithmetic (§3), tests it
(§4) and runs it on all 1 115 500 blocks (§5).

Notation (39 §1, 40 §0′). `A` = the algebra at parameters 1 over ℚ; types `T` with source state `x_T`, degree-0
idempotent `g_T` (divided powers for whole types, 35 Thm 35.2′'s formula idempotent for complements) and offset `o_T`;
`P′_T = Ag_T⟨o_T⟩`, `B_k(T, V) = Hom(P′_T, P′_V)_k = (g_TAg_V)_{k+o_T−o_V}`, `C′_TV = dim_q Hom(P′_T, P′_V)`. For a block
`(T, V)` with middles `U_1 < … < U_n`, the 2-paths are `P_i := Z_{TU_i}Z_{U_iV}` (39's explicit arrow elements, "first,
then"), `R(T, V) := {μ ∈ ℚⁿ : Σ μ_iP_i = 0 in A}` the true relation space, `R̃(T, V)` the stored one, `b := [q²]C′_TV`.
The polynomial representation `ρ` (01 Def. A.2, a right module by 01 Prop. A.3): for `a ∈ e(s)Ae(t)` and `f ∈ ℚ[y_s]`,
`f·a = Σ_π c_π(a)·π(f)`, `π` over the colour-preserving bijections `s → t`, `c_π(a)` rational functions of the
variables of `t`.

## 2. The lemma and its proof

### 2.1 The proposed argument, attacked

* **The hole.** The sketch is right in its linear algebra but its decisive step — "`R̃·M(y₀) = 0` at one point" — must be
  an *exact* vanishing of rational numbers. Front 39's evaluation form computes the entries modulo one prime `P`; a
  vector with `μ·M(y₀) ≡ 0 (mod P)` need not satisfy `μ·M(y₀) = 0`. Concretely, if `μ ∈ R` and `P_U ≠ 0`, then
  `μ + P·e_U` passes every test modulo `P` at every integer point and is not a relation. This is not hypothetical: §4.3
  constructs such wrong relations and they pass modulo `P` (20/20) and are rejected by the exact test (20/20). Equally,
  "`R̃ mod P = ker M(y₀) mod P`" does not give `R̃ = R` over ℚ (`[1, 0]` and `[1, P]` have the same reduction). So one prime
  never suffices without a bound on the size of the numbers. [proved here]
* **Repair chosen here: exact arithmetic at integer points, no modulus.** At an integer point all coefficients are
  rationals with denominators dividing a power of `L = lcm` of the same-colour differences (here `L = 2`), so the engine
  can carry exact integer numerators and one denominator per operator (§3). This needs no a-priori height bound and no
  "shadow" computation; the multi-prime-with-height-bound variant of the brief would also work but needs a rigorous
  bound, which is more code to trust for no gain at this size (§3.4 compares the costs).
* **The rank condition is necessary**, not decoration: at a degenerate integer point `M(y₀)` can lose rank, and then
  vectors outside `R` vanish exactly at `y₀`. §4.3: at the point with values centred at 0, 4955 of 9216 off-diagonal
  blocks of sl_6 ω_3 (first types 0–199) lose rank, and at every one of them a vector outside `R̃` vanishes exactly there
  and is non-zero at the good point (so it is not a relation); the certificate rejects all of them because its rank
  condition fails.
* **Faithfulness is not used.** Front 36/R36 turned "the operator vanishes" into "the element vanishes" by the
  faithfulness of `ρ` (01 Thm A.5(v)). The dimension count does this job here: once the evaluation has rank `b` on a
  space of dimension `≤ b`, it is injective there (Lemma 41.1(i)). What is used about `ρ` is only that it is a
  representation (01 Prop. A.3).

### 2.2 Where the coefficients live

**Lemma 41.0 [proved here].** Let `Δ_t := Π (y_p − y_q)` over the pairs `p < q` of black positions of `t` of the same
colour. For every `a ∈ e(s)Ae(t)`:
(a) `ρ(a)` has a unique expansion `f ↦ Σ_π c_π(a)·π(f)` with `c_π(a) ∈ ℚ(y_t)`, and `a ↦ c_π(a)` is ℚ-linear;
(b) every `c_π(a)` lies in `ℤ[y_t][Δ_t^{−1}]` if `a` is a ℤ-combination of words in the generators (in
`ℚ[y_t][Δ_t^{−1}]` in general);
(c) for a point `z` (a value for every black strand of `t`) whose same-colour coordinates are pairwise distinct, and for
a set `κ` of bijections `s → t`, `φ_{κ,z}(a) := Σ_{π∈κ} c_π(a)(z)` is a well-defined ℚ-linear functional on `e(s)Ae(t)`;
if `z` is integral, `φ_{κ,z}(a)` is a rational number with denominator dividing `D·L^m` for some `m`, where `D` is a common
denominator of the scalar coefficients used to write `a` and `L` the lcm of the same-colour differences of `z`.
*Proof.* (a) Existence for generators: a dot multiplies by `y_p`; a same-colour crossing is `(f − s_if)/(y_i − y_{i+1})`
(two terms, coefficients `±1/(y_i − y_{i+1})`); any other crossing is `Q·s_if` with `Q ∈ {1, y_i + y_{i+1}, y_i, y_{i+1}}`
at parameters 1 (01 Def. A.2). If `f·a = Σ_π c_π(a)π(f)` and `g·b = Σ_σ c_σ(b)σ(g)`, then
`f·(ab) = (f·a)·b = Σ_{σ,π} c_σ(b)·σ(c_π(a))·(σ∘π)(f)` — a composite of the same form; so every word, hence every element,
has such an expansion. Uniqueness: the maps `f ↦ π(f)` are pairwise distinct homomorphisms of the multiplicative monoid
`ℚ[y_s] ∖ 0` into `ℚ(y_t)^×` (distinct substitutions of variables), hence linearly independent over `ℚ(y_t)` (Artin's lemma,
as in the proof of 01 Thm A.5(ii)). So `c_π(a)` is determined by `ρ(a)`, which is determined by `a` because `ρ` is a
representation of `A` (01 Prop. A.3), and linearity is clear. (b) The generators' coefficients lie in
`ℤ[y][Δ^{−1}]`; in the composition formula, `σ` is colour-preserving, so `σ(Δ_t) = ±Δ_{t′}` and `σ(c_π(a))` stays in
the localised ring; sums and products stay in it. (c) Evaluation at `z` is a ring homomorphism `ℚ[y_t][Δ_t^{−1}] → ℚ`
because `Δ_t(z) ≠ 0`. For integral `z`, each word's coefficient at `z` is a product of integers and of factors
`±1/(z_p − z_q)` (one per same-colour letter), and `1/(z_p − z_q) ∈ L^{−1}ℤ`. ∎
*Remark.* The functionals front 39's engine computes are exactly these: `φ_{κ,z}` with `κ` a right coset `πS_{x_T}` of the
run group of the source state ("classes on `M_{x_T}`") and `z` a point of the `G`-orbit of a base point (39 §1.1). That the
engine's composition of class-summed operators returns `φ_{κ,z}` of the product is a property of the code (it uses that
the first factor ends with the idempotent of `x_U`, so its image is run-symmetric); it is tested exactly against klrw
products expanded generator by generator, where no class sum is taken before the end (§4.2).

### 2.3 The certificate

**Lemma 41.1 (exact certificate by finitely many points) [proved here].** Let `P_1, …, P_n` be elements of a subspace
`W ⊆ e(s)Ae(t)` with `dim_ℚ W ≤ b`. Let `F = (φ_1, …, φ_m)` be linear functionals as in Lemma 41.0(c) (any finite set of
classes and admissible points), and `M := (φ_j(P_i)) ∈ ℚ^{n×m}`. Put `R := {μ ∈ ℚⁿ : Σ μ_iP_i = 0}`.
(i) If `rank_ℚ M ≥ b`, then `rank_ℚ M = dim span(P_i) = b`, `F` is injective on `span(P_i)`, and `R = {μ : μM = 0}`;
in particular `dim R = n − b`.
(ii) If in addition `R̃ ⊆ ℚⁿ` is a subspace with `μM = 0` for every `μ` in a spanning set of `R̃` (exact equality of
rational numbers), then `R̃ ⊆ R`. If moreover `dim R̃ = n − b`, then `R̃ = R`.
(iii) For a prime `p` dividing no denominator of `M`, `rank_{𝔽_p}(M mod p) ≤ rank_ℚ M`; and `rank(M̄Π) ≤ rank M̄` for every
matrix `Π` over `𝔽_p`. So (i)'s hypothesis may be certified by a rank computed modulo `p`, of `M` or of any projection of it.
*Proof.* (i) `M` is the matrix of the linear map `ℚⁿ → ℚ^m`, `μ ↦ F(Σ μ_iP_i)`, which factors through
`ℚⁿ → span(P_i) → ℚ^m`. Hence `b ≤ rank M ≤ dim span(P_i) ≤ dim W ≤ b`: equality throughout, and the second factor
`F|_{span(P_i)}` has rank `= dim span(P_i)`, i.e. it is injective. So `Σ μ_iP_i = 0 ⟺ F(Σ μ_iP_i) = 0 ⟺ μM = 0`, and
`dim R = n − rank M = n − b`. (ii) By (i), `μM = 0` gives `μ ∈ R`; a spanning set of `R̃` in `R` gives `R̃ ⊆ R`; equal
dimensions give equality. (iii) A non-zero `r × r` minor of `M mod p` is the reduction of the same minor of `M`, which is
therefore non-zero; and `rank(XY) ≤ rank X`. ∎

**Corollary 41.2 (condition 2 of Lemma 26.15) [proved here].** Let `X` be a complex whose components are `c·Z_TU` and
such that, for every source summand `x` (type `T_0`, level `≥ 2`) and target `z` (type `T_2`), the coefficient vector
`v(T_1) = Σ_{y of type T_1} c_{xy}c_{yz}` lies in `R̃(T_0, T_2)`. If at every block `(T, V)` the hypotheses of Lemma 41.1(i),
(ii) hold with `P_i = Z_{TU_i}Z_{U_iV}` and `W = B_2(T, V)`, then `d² = 0`. (`R̃ ⊆ R` suffices; the equality `R̃ = R` is not
needed.) *Proof.* `d²(x)_z` is right multiplication by `Σ_{T_1} v(T_1)Z_{T_0T_1}Z_{T_1T_2}`, which is `0` because `v ∈ R̃ ⊆ R`. ∎

**What the equality `R̃ = R` adds.** Nothing for Lemma 26.15 or Cor. 40.4 (they use only `d² = 0` and the three other
conditions). It says that the relation spaces from which 39 built `X` are the true kernels of `B_1 ⊗ B_1 → B_2`, so that
39's Koszul spaces are literally Theorem 40.1(4)'s `K_h` (not just spaces of the right dimension), and it confirms 39's
construction of `R` itself (§7.1).

### 2.4 The hypotheses of Lemma 41.1 at the three kinds of block

The only kind-dependent inputs are `W ∋ P_i` with `dim W ≤ b`, and a choice of points at which the rank reaches `b`.
* `W = B_2(T, V) = (g_TAg_V)_{2+o_T−o_V}`: each `Z_TU` lies in `g_TAg_U` and has degree `1 + o_T − o_U` (its coset has
  `δ = 1`, 35 Lemma 35.1(a); checked at every arrow by 39), so `P_i ∈ W`. And `dim W = [q²]C′_TV` by the definition of
  `C′`. What makes `b` a **number known in advance** is the computation of `C′`:
* **(W) and (D), whole `T, V`:** `C′_TV = G_{x_Tx_V}` of 26 Lemma 26.1 [proved in 26, refereed R26/R26b], from the basis
  theorem (01 Thm A.5, KIHRT Prop. 4.16) and the divided-power decomposition `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s` [lit, KL]. By 26
  Lemma 26.2, `[q²]G = |Δ_2|` (the `δ = 2` double cosets) when `T ≠ V` and no coset has `δ ≤ 0`, and
  `#runs + |Δ_2|` when `T = V` (the identity coset contributes `[q²]H_{id} = #runs`) — the same numbers as 37 Thm 37.3′ and
  38 Thm 38.2 (39 checked `b = [q²]C′_TV` at every whole block). No positivity is needed here.
* **(C), a complement end:** `C′_TV` is bilinear in the classes `[P′_T]`, which are 26's combinations
  `m_x − Σ_W c_W[P′_W]` **provided** `g_T` is the idempotent of 35 Thm 35.2′(c) [proved in 35, modulo 30 Thm 30.1(d′)
  (positivity), (H1), (H2′); refereed R35/R38 except Lemma 35.2″]. The formula `g_T = g_x − Σ_W a_Wb_W/λ_W` is that idempotent
  when every recorded `λ_W` equals the true scalar of `b_Wa_W = λ_Wg_W`. **This is now checked exactly** (§4.1, 9962 / 9962
  scalars, by Lemma 41.1 with `b = 1`: `b_Wa_W` lies in the line `(g_WAg_W)_0`, so one exact evaluation at a point where
  `g_W` is non-zero determines its scalar). So at (C) blocks `b` rests on exactly the input on which 39's (F1) and the
  family hypotheses of Cor. 40.4 already rest; nothing new is assumed. (For the certificate only `dim W ≤ b` is used.)
  **[after R41 (item 1; R41 E1, Q1) — the route of record is 39 §6 (A′), not 35.]** The status "refereed R35/R38 except
  Lemma 35.2″" above is stale, and 35 is not needed. *(A′)* (39 §6 (A′), proved by R39 Q2, refereed with 39): the
  classes `m_x − Σ_W c_W[P′_W]` (26's combinations) are certified as the classes of the indecomposable projectives by
  (F1), (F2) (26 Thm 26.12, refereed; [lit] positivity, count of simples); (H1) with multiplicity 1 (exact; re-verified
  by R39) and graded Krull–Schmidt give `P′_x ≅ P_T ⊕ ⊕_W P_W`; with the exact `G_T² = G_T` and `b_Wa_W = μ_Wg_W`,
  `μ_W ≠ 0`, it follows that `μ_W = λ_W` and that `[AG_T⟨o_T⟩]` is 26's combination. Hence, by bilinearity, the
  `[q²]C′_TV` computed from 26's combinations — the stored `b` — equals `dim B_2(T, V)` at (C) and Cdiag blocks. The
  exact inputs: `G_T² = G_T` at all 1278 complements (39
  §3.5 (iii) in klrw; §4.1 here; re-proved by R41 with its own engine at its own points, R41 Q3(i′)). *With (A′) the
  exact `λ` check of §4.1 is a consequence* of `G_T² = G_T` and `μ_W ≠ 0` — still a useful independent check. *The
  alternative route* through 35 Thm 35.2′ is complete for sl_7 ω_3 too (R41 Q1: (H1) with multiplicity 1; (H2′) because
  every complement source is a 26 source state with (H1); the exact `λ` check identifies the true scalars); its status
  is **refereed by R35b (correct under (H1), (H2′), 30 Thm 30.1(d′))**, and it needs (H2′) and positivity 30 Thm
  30.1(d′) as extra named inputs, which (A′) does not.
* **Points.** Any finite set of admissible points is allowed; the `G`-orbit is not needed as such. *Off the diagonal* the
  classes at the base point of **one** integer value set reach `b` at every block of sl_6 ω_3, D_5 ω_5 and sl_7 ω_3 (§4,
  §5) — the first factor is still evaluated on its whole orbit, because evaluating a product at `z` needs the first factor
  at the points `z∘σ`. *On the diagonal* one orbit is not enough: the identity class of a 2-cycle carries the linear form
  `Σ_R p_R e_1(R)` in the run sums (38 Thm 38.2), and on one orbit the colour-wise sums `Σ_{R of colour c} e_1(R)` are
  constant, which loses up to `#colours − 1` dimensions (39 §5(d) met exactly this). So diagonal blocks use all classes at
  all points of 8 orbits (8 ≥ 6 colours). [after R41 (item 7; R41 E6, Q4): read "8 orbits suffice generically (the
  colour sums must be separated: `Q ≥ #colours`); sufficiency at each block is certified by (a), not proved in
  advance". With `Q` orbits the lost directions are the `(a_c)` with `Σ_c a_cS_c(q) = 0` for `q = 1, …, Q`, which is `0`
  as soon as the `Q × #colours` matrix `(S_c(q))` has rank `#colours`; whether the other classes then reach `b` is not
  proved for all blocks — condition (a) checks it at every block, which is all that soundness needs (R41 Q4).]
* **Complement elements.** The elements at (C) blocks involve `1/λ_W` (here `±1`), the recorded cosets, and the arrows by
  Rule SHORT; all enter as exact rationals. Rule SHORT's choice and its scalar do not matter for the certificate (any
  non-zero element of the line `B_1(T, U)` gives a valid component; 39 §6(B)).

### 2.5 What the correctness of the conclusion rests on

(1) Lemma 41.0/41.1 [proved here]; (2) `ρ` is a representation (01 Prop. A.3, refereed R01); (3) `dim B_2(T, V) ≤ b`:
26 Lemma 26.1 (whole), plus 35 Thm 35.2′ with the exact `λ`'s at complements (§2.4) — and that the number `b` the code
reads, the stored table `[q²]C′` (`39_data/cartan_A6_w3.json.gz`, from `39_cartan.py`, exact), is that dimension: at
whole blocks 39 compared it with 26 Lemma 26.2's coset count at every block (39 §3.3, P39.c1, P39.c2: `min δ ≥ 1` and
`b = |Δ_2|` off the diagonal, `#runs + |Δ_2|` on it); at (C) blocks it is the bilinear form of 26's classes. Only one
direction matters: a stored `b` larger than `dim B_2` makes (a) fail (rank `≤ dim B_2`), which is safe; a smaller one
would not be detected [after R41 (items 1, 2): at complements read "plus **39 §6 (A′)** at complements (§2.4; 35 Thm
35.2′, refereed by R35b, only as an alternative)". A too-small stored `b` is excluded (R41 Q1): `b = dim B_2` is a
theorem at all four kinds of block (26 Lemma 26.1/26.2 at whole blocks; (A′) and bilinearity at complement blocks),
applied to a table that 39 computed and R39 recomputed with his own code from all `7914²` Gram series (equal at all
822 008 non-zero pairs, sum 1 143 779; R39 §3.6), and R41's recount compares the stored `c2` with R39's file at every
block (R41 Q3(iv))]; (4) **the engine code**: that it
computes `φ_{κ,z}` of the given products exactly — the letters of 01 Def. A.2, composition, class sums (ported from 39,
tested against 39's engine at the same points, against klrw products, and on the stored cases; §4); (5) that the stored
data are read correctly (relations, cosets of the arrows, decompositions and `λ`'s); (6) Python's integer arithmetic. Not
used: randomness, faithfulness of `ρ`, klrw (used only as a test), the evaluation form modulo `P`.

## 3. Implementation

### 3.1 The exact engine (`checks/41_lib.py`, class `XEng`)

A port of 39's evaluation engine (`39_lib.Eng`; copied and rewritten, not imported; SHA-256 of the sources recorded in the
file header) from residues modulo `P = 2³¹ − 1` at random points to **exact integers at chosen integer points**:
* **Points.** `Q` value sets, each giving every colour `c` a list of `n_c` distinct integers; the point `g ∈ G = Π_c S_{n_c}`
  of a state gives the `k`-th strand of colour `c` the value `V[q][c][g_c(k)]` (39's orbit convention, 39 §1.1). Scheme A
  (`Q = 1`, off-diagonal blocks): `1; 5, 4; 8, 9, 7; 10, 12, 11; 13, 14; 16` for colours 1–6 of sl_7 ω_3. Scheme B (`Q = 8`,
  diagonal blocks and fallbacks): eight such sets with values up to 55. In both, the values of one colour are
  consecutive, so `L = lcm|same-colour differences| = 2`.
* **Operators** `Op(d, den)`: `d[π]` an object array (`Q × |G|`) of Python integers, value `c_π(point) = d[π]/den` exactly.
  A Demazure letter (same-colour crossing) multiplies the numerators by `L/(y_j − y_{j+1})` (an integer, `±1` or `±2`
  here) and `den` by `L`; the other letters multiply by the polynomial `Q_{ij}` at the point (01 Def. A.2, parameters 1);
  composition "first `A`, then `B`" is `C[σ∘π][:, g] += A[π][:, g∘σ]·B[σ][:, g]`, `den_C = den_A·den_B`; class sums over
  right cosets of the run group (`sym`); `comp_base` evaluates a product only at the base point of each value set (the
  first factor on its full orbit, as composition requires). `normalize` divides numerators and `den` by their gcd (the
  value is unchanged). Equality is `A.d·B.den = B.d·A.den`, entry by entry. Nothing is reduced modulo anything.
* **Elements.** As in 39: arrows `Z_TU = G_T Φ_D G_U` with 39's recorded run-minimal coset `D` (Rule SHORT's coset at
  complement ends; `39_data/arrows_A6_w3*.json.gz`), push–pulls by bubble-sort words, divided-power idempotents for runs
  ≤ 3, and at complement types the formula idempotent `G_T = 1 − Σ_W a_Wb_W/λ_W` of 35 Thm 35.2′(c) with 39's
  **recorded** cosets and scalars (`39_data/idem_A6_w3.json.gz`), built exactly (`build_G`).
* **Exact idempotent checks** (`build_G`, run by `41_idem.py` for every complement type and each set of points): for every
  summand `W`, `a_W, b_W ≠ 0` and `b_Wa_W = λ_W·g_W` **exactly** at all classes and points — since `b_Wa_W` lies in
  `(g_WAg_W)_0`, which is the line `ℚg_W` (26 Lemma 26.1/26.4 for whole `W`; 35 Lemma 35.2″(i) for complement `W` [after
  R41: or 39 §6 (A′) itself, by induction over the complement types, summands first; R41 Q1]), this
  identifies the true scalar; then `dim(g_xAg_x)_0 = #{δ = 0 self cosets of x} = 1 + #summands` (26 Lemma 26.2) and the
  evaluation of `{1} ∪ {a_Wb_W}` has rank `= dim` there (Lemma 41.1(iii)), so the evaluation is injective on
  `(g_xAg_x)_0`, and `G_T² = G_T`, `G_T ≠ 0` hold in `A` because they hold exactly at the points.

### 3.2 The certificate (`checks/41_cert.py`)

For each first type `T` in a range and each block `(T, V)` (the middles recomputed from 39's arrow table and compared with
the stored `mids`): `n` 2-paths `P_i`, `b = [q²]C′_TV` (from 34/36/39's `c2` table), the stored rows of `R̃(T, V)`.
* **Off the diagonal**, the class coefficients of `P_i` at the base point of value set A (`comp_base`); if the rank falls
  short of `b`: the base points of the 8 value sets B; then all points of the 8 orbits B.
* **On the diagonal**, all classes at all points of the 8 orbits B (`ED.sym(ED.comp(Z_TU, Z_UT))`).
* (a) `rank_lower(M) ≥ b`, with `rank_lower` = the rank modulo `2⁶¹ − 1` of the integer numerator matrix (≤ 400 columns) or
  modulo `2³¹ − 1` of a random projection to `b + 8` columns (else the full rank modulo `2⁶¹ − 1`): always `≤ rank_ℚ M` by
  Lemma 41.1(iii) — the randomness can only make (a) fail, never pass wrongly; (b) for every stored row `μ`,
  `Σ μ_i·(numerators of P_i)·(D/den_i) = 0` as integers (`D` a common denominator); (c) `rank_ℚ R̃ = n − b` by exact
  Gaussian elimination over ℚ (`fractions.Fraction`). Kinds: W (whole off-diagonal), D (whole diagonal), C (a complement
  end, off the diagonal), Cdiag. A block with `rank_lower > b` is reported as IMPOSSIBLE (it would contradict
  `dim B_2 ≤ b`).
* Output: `41_parts/<case>_cert/<lo>_<hi>.json.gz` (one record per block: `T, V`, kind, `n`, `b`, the rank bound, `#rows`,
  (a), (b), (c), the stage), and the log with counts by kind and stage and the list of blocks not certified.
* Controls built in: `--ctl-flip` (the second coefficient of the first relation with ≥ 2 terms negated) and `--ctl-plusP`
  (that coefficient changed by `2³¹ − 1`).

### 3.3 The linear half, recomputed (`checks/41_d2member.py`)

39 proved exactly that every `d²` coefficient vector lies in `R̃`; to make Cor. 41.2 independent of 39's verification code,
this is recomputed with own code: for every source `x` (level ≥ 2) and target `z`, `v(T_1) = Σ_y c_xyc_yz`, and `v ∈ R̃(T_0,
T_2)` is tested exactly by orthogonality to a basis of the right kernel of `R̃` over ℚ. Control `--ctl-double`.

### 3.4 Why exact integers rather than several primes

The brief's alternative — evaluation modulo several primes with a rigorous a-priori bound `H` on the numerators, CRT
beyond `2H` — is also correct, but needs a proof of `H` through every word, composition and class sum, which is more code
to trust. At integer points with `L = 2` the exact numbers stay small (values ≤ 55; denominators `2^k`), Python integers
cost a constant factor over `int64` residues, and no bound is needed. Measured cost in §5.

## 4. Tests and controls

All logs in `checks/41_logs/`, each ending `# watchdog: exit 0` unless said otherwise.

### 4.1 The complement idempotents, exactly [computed, exact]

* `idem_A6_w3_A1.log` (points A, 407 s): all **1278** complement idempotents of sl_7 ω_3 pass every exact check of §3.1:
  `G_T ≠ 0`, `G_T² = G_T`, `dim(g_xAg_x)_0 = 1 + #summands`, evaluation injective there, and **9962 / 9962 recorded
  scalars `λ_W` are the true ones** (all `±1`: 5020 × `−1`, 4942 × `+1`; every summand has multiplicity 1, 1 to 19
  summands per complement). Engine B8 (the 8 value sets B, all orbits; the idempotents used at diagonal blocks): built
  for types < 7000 in `idem_A6_w3_B8_v2_stopped_by_me_overlapped_parts_7000_7914.log` (stopped by me when it ran into
  the range of the two parts below; every build in it had passed; a few types < 7000 were built earlier, in the
  stopped first run `…_v1_stopped_by_me_slow_rank_check.log` and in a console timing test), for 7000–7399 and 7400–7913 in
  `idem_A6_w3_B8_part7000.log`, `…_part7400.log`; the read-back of all 1278 stored checks, `idem_A6_w3_B8.log`: again
  **1278 / 1278** pass every check, **9962 / 9962** `λ` exact (P41.3 held). Control `--ctl-lam 5`
  (`idem_A6_w3_A1_ctl_lam.log`): one `λ` negated at each of 5 complements — the `λ` check fails and `G_T² ≠ G_T` at all 5.
  [after R41 (item 3; R41 E3, Q5) — **provenance, undeclared at hand-back.** These pickles are the complement
  idempotents that the decisive run of §5 read (A1 at every C block, B8 at every Cdiag block — and at every block with
  a complement middle, off resp. on the diagonal). The A1 pickles were built
  by `idem_A6_w3_A1.log` with a version of `41_lib.py` from before its rewrite at 00:04:52 that was never committed; some
  B8 pickles were built in a run without a watchdog line (`…_v1_…`), a killed run (`…_v2_…`, exit −15) and a console
  test; and the "read-back" `idem_A6_w3_B8.log` re-reads the check flags stored in the pickles at build time — it does
  not re-verify the pickled values. Details and the file times: §9 (d). The gap is closed by R41's comparison of the
  values of all 1278 + 1278 pickles with its independent engine (R41 Q3(iii)): A1 1278 / 1278 equal at all compared
  points, B8 1278 / 1278 equal (1277 at 2 random points each, the 1278th at 4 points; 22 B8 pickles and 8 A1 pickles at
  every point of their orbits).]
* Since `b_Wa_W` lies in a line spanned by `g_W` (§3.1), the exact `λ` check at one point is a proof, not a sample. 39
  had already shown in klrw that all 1278 `G_T` are non-zero idempotents (39 §3.5(iii), `39_klrw_idem.py`); what is new
  here is that **every recorded `λ_W` is the true scalar of `b_Wa_W = λ_Wg_W`** — so each `a_Wb_W/λ_W` is itself an
  idempotent and `g_T` is literally 35 Thm 35.2′(c)'s idempotent, which is what the (C)-block value of `b` needs (§2.4) —
  and a second, independent exact check of `G_T² = G_T` (own code, no klrw). [after R41 (item 1): the (C)-block value of
  `b` needs only `G_T² = G_T` and `μ_W ≠ 0`, by 39 §6 (A′) (§2.4); the exact `λ`'s are then a consequence, kept as an
  independent check. A third exact proof, with R41's own engine at R41's own points, at all 1278 complements: (H1),
  `dim(g_xAg_x)_0 = 1 + #summands`, injectivity there, `G_T² = G_T`, `G_T ≠ 0, g_x`, and `b_Wa_W = λ_Wg_W` (resp.
  `λ_WG_W`) at all 9962 summands (R41 Q3(i′), `R41_logs/idem_A6_w3_all.log`).]

### 4.2 The port and the products [computed, exact]

* **Port** (`41_porttest.py`, `porttest_A5_w3` in the console and `porttest_A6_w3.log`): 39's engine, unchanged and
  imported read-only, run **at the same integer points** (reduced mod `P`), against the exact engine reduced mod `P`:
  sl_7 ω_3, seed 41 — 20 + 20 whole arrows (with and without same-colour inversions), 6 + 5 + 6 + 3 arrows with a complement
  end (with and without inversion), 10 complement idempotents (exact formula with recorded `λ` vs 39's own `build`, which
  determines the scalars itself), 120 2-paths at the base point: **all equal**. Controls: a value changed by `+1` is
  detected; a value changed by `+P` is not detected modulo `P` and is detected exactly.
* **klrw** (`41_klrwtest.py`, `sage -python`, `klrwtest_A5_w3.log`; the first run `…_v1_no_diagonal_blocks_sampled.log`
  sampled no diagonal block and was redone with a wider filter): 25 blocks of sl_6 ω_3, every 2-path computed in klrw
  (39_klrw's `K`, imported read-only), converted generator by generator into an operator at the points (no class sum
  before the end), compared **exactly** with the exact engine's product: 17 whole off-diagonal, 13 with a complement,
  15 whole diagonal, 61 diagonal with a complement — **all equal**; the stored relations hold exactly in klrw (7 + 8 + 4 +
  14 rows), `rank_ℚ` of the klrw products `= b = n − #rows` at all 25 blocks; a doubled product is detected.
  **sl_7 ω_3** (`klrwtest_A6_w3.log`, `--maxdiag 12`, 2092 s, 2.5 GB; the first run
  `klrwtest_A6_w3_v1_no_diagonal_blocks_sampled.log` had the sl_6 filter, under which no diagonal block of sl_7 ω_3
  qualifies — they all have ≥ 9 middles — and was redone): 25 blocks, **151 2-paths, all equal exactly** — 20 whole
  off-diagonal, 12 with a complement, 11 whole diagonal, **108 diagonal with a complement** (the kind with the
  heaviest elements: formula idempotents at both ends); the stored relations hold exactly in klrw (10 + 7 + 3 + 22
  rows); `rank_ℚ` of the klrw products `= b = n − #rows` at all 25; the doubled product is detected (P41.5 held).

### 4.3 Negative controls [computed, exact]

* **(deg) a degenerate point** (`41_controls.py`; values `0; 0, −1; 1, 0, −1; …` centred at 0). sl_6 ω_3, first types
  0–199 (`controls_A5_w3_0_200.log`): of 9216 off-diagonal blocks with `b > 0`, **4955** have `rank_ℚ M(y₀) < b`; at each
  of them a vector `v` of the exact left kernel of `M(y₀)` outside `R̃` exists, `v·M(y₀) = 0` **exactly**, `v` is non-zero
  at the good point (so `v` is not a relation), the certificate rejects the block at `y₀` because (a) fails, and the
  certificate holds at the good point. sl_7 ω_3, first types 2000–2039 (`controls_A6_w3_2000_2040.log`): **2939 of 5789**,
  the same behaviour. This is why condition (a) is needed and why one cannot use "any" point.
* **(p) one prime is not enough.** A relation coefficient changed by `2³¹ − 1`: passes modulo `2³¹ − 1`, rejected by the
  exact test — 20 / 20 in each of the two runs above.
* **In-run controls of the certificate** (`41_cert.py`): `--ctl-flip` on sl_7 ω_3 types 2000–2001
  (`cert_A6_w3_ctl_flip_2000_2002.log`): exactly the block `(2000, 81)` is not certified, by (b), the 349 other blocks
  are; `--ctl-plusP` on the complement types 6640–6641 (`cert_A6_w3_ctl_plusP_6640_6642.log`): exactly the block
  `(6640, 4)` (kind C) is not certified, by (b), although the change is `≡ 0 (mod 2³¹ − 1)`; the other 258 blocks are.
* **Idempotents** (`--ctl-lam`): §4.1. **Linear half** (`41_d2member.py --ctl-double`): one component of the complex
  doubled in memory makes `d²` components fail — sl_6 ω_3 types 500–599 (console): 5; sl_7 ω_3 types 500–599
  (`d2member_A6_w3_ctl_double_500_600.log`): **6** of 147 947 non-zero vectors leave `R̃`, all others stay in.

### 4.4 The stored cases [computed, exact]

* **sl_6 ω_3** (`cert_A5_w3_all.log`, 74 s, 0.27 GB): all **79 784** blocks of 39's `rel_A5_w3` CERTIFIED `R̃ = R` —
  W 64 650 and C 14 014 at the base point of one value set, D 1003 and Cdiag 117 on 8 orbits; no rank bound `> b`.
* **D_5 ω_5 against relations computed in klrw** (`cert_D5_w5_all_R31stored.log`, `--rel R31_data/rel_D5_w5.json.gz`,
  248 s): all **138 220** blocks CERTIFIED `R̃ = R` (W 124 072, C 12 518, D 1554, Cdiag 76). The relations here were not
  produced by the evaluation form but exactly in klrw by front R31: two independent constructions agree with the
  certificate.
* **Linear half, sl_6 ω_3** (`d2member_A5_w3_all.log`): 1 208 396 (source, target) components, 202 223 with zero coefficient
  vector, all **1 006 173** others in `R̃` exactly — 39's numbers.

## 5. The sl_7 ω_3 run

**Predictions** were written to `checks/41_data/pred_41_A6_w3.txt` at 00:11 (machine clock), SHA-256 `a5439d6e…`, before
the decisive run (first chunk started 00:17:21) and before the sl_7 ω_3 port, klrw and control tests of §4 (the port test
started 00:13); the engine-A1 idempotent run and a console timing test of 10 first types preceded it and are named in the
file as inputs. Every chunk log prints the file and its SHA-256, and the aggregation checks it in all 93 logs.

**The run** [computed, exact]: `41_batch.py` on `41_data/jobs_A6_w3.txt` — 67 chunks of 100 whole first types and 26 of
50 complement first types, `41_cert.py A6_w3 --types lo:hi --pred …`, 2–4 at a time under the watchdog, 00:17:21–02:01:31;
driver log `batch_A6_w3_cert.log` (exit 0, 93 OK, 0 FAIL); chunk logs `cert_A6_w3_<lo>_<hi>.log`, all ending
`# watchdog: exit 0`; totals by `41_aggregate.py` (`aggregate_A6_w3.log`, `41_data/cert_A6_w3_summary.json`):

| kind | blocks | 2-paths | relation rows | `b = 0` | (a) at | **certified `R̃ = R`** |
|---|---|---|---|---|---|---|
| W (whole, off the diagonal) | 803 294 | 1 688 770 | 919 034 | 209 246 | base point of 1 value set: all | **803 294** |
| D (whole diagonal) | 6636 | 113 294 | 28 787 | — | all points of 8 orbits | **6636** |
| C (a complement end, off the diagonal) | 304 292 | 598 072 | 323 816 | 84 246 | base point of 1 value set: all | **304 292** |
| Cdiag (complement diagonal) | 1278 | 18 846 | 3566 | — | all points of 8 orbits | **1278** |
| **all** | **1 115 500** | **2 418 982** | **1 275 203** | | | **1 115 500** |

* **Every block is certified: (a) rank `≥ b`, (b) every stored relation row vanishes exactly, (c) `dim R̃ = n − b`.**
  No block failed, no rank bound exceeded `b`, no fallback stage was needed off the diagonal.
* Coverage: the blocks are exactly the 1 115 500 keys of 39's `rel_A6_w3.json.gz` (none missing, none twice), every first
  type 0–7913 once, one relation file (SHA-256 `9253d5c9…`) and one set of points in all chunks.
* Consistency: ~~`Σ (n − b) = 2 418 982 − 1 275 203 = 1 143 779 = Σ[q²]C′`~~ [after R41 (item 9; R41 E9, Q3(iv)) —
  typo: the left side is `Σ b`, and `Σ (n − b) = Σ #rows = 1 275 203`; corrected:] `Σ b = Σ n − Σ #rows = 2 418 982 −
  1 275 203 = 1 143 779 = Σ[q²]C′` (39 §3.1's total).
* Two complement idempotents of engine B8 were built inside chunk 500–599 (it started before `…_part7400` had finished;
  their checks passed, 21 `λ`'s exact; the read-back `idem_A6_w3_B8.log` covers the stored ones).
* **The linear half** (`d2member_A6_w3_{0_2000,2000_4000,4000_6000,6000_7914}.log`, own code): **50 639 376** (source,
  target) components of `d∘d`, **11 223 171** with zero coefficient vector, all other **39 416 205** in `R̃` exactly — 39's
  numbers.
* **Cost** [computed]: 18 729 process-seconds (5.2 h) for the 93 chunks, 1 h 44 min of wall clock on 2–4 processes on a
  machine with load 13–40 on 14 cores: 2.04 s per whole first type, 4.05 s per complement first type, 7.7 ms per 2-path
  (39's modular construction: 4.3 ms per 2-path at lower load); ≤ 2.26 GB per process. The linear half: 4 × ≈ 70 s,
  2.2 GB.

| prediction | outcome |
|---|---|
| P41.1 all 1 115 500 blocks certified (a)+(b)+(c); no rank bound `> b` | **held** |
| P41.2 off the diagonal (a) at the base point of value set A (fallbacks < 1 %); diagonal on 8 orbits at all 7914 | **held** (no fallback at all) |
| P41.3 1278 / 1278 idempotents exact in engine B8 as in A1, 9962 / 9962 `λ` | **held** (§4.1) |
| P41.4 controls (negated coefficient; `+ (2³¹ − 1)`; degenerate point; negated `λ`) detected | **held** (§4.3, §4.1) |
| P41.5 exact engine = 39's engine at the same points; = klrw products exactly | **held** (§4.2: 120 2-paths + 60 arrows + 10 idempotents; 151 klrw products) |
| P41.6 linear half: 50 639 376 / 11 223 171 / 39 416 205, all in `R̃` | **held** |
| P41.7 1–3 s per first type (complements up to 3× slower), 3–8 CPU-h, ≤ 3 GB | **held** (2.04 / 4.05 s, 5.2 process-hours, 2.26 GB) |

**Conclusion.** By Lemma 41.1 at each of the 1 115 500 blocks, `R̃(T, V) = R(T, V)`: every stored relation is a true
relation among the explicit elements, **exactly** [proved here, from the exact computation]. With the exact membership
of every `d²` coefficient vector in `R̃` (39, and independently here), Cor. 41.2 gives **`d² = 0` exactly at all
50 639 376 components**. So condition 2 of 26 Lemma 26.15 now holds exactly, like conditions 1, 3 and 4 (39 §7), and
**the complex `39_data/kosz_A6_w3.json.gz` is the minimal graded projective resolution of the cup module for sl_7 ω_3 at
parameters 1 (over ℚ, hence over every field ⊇ ℚ)** — modulo exactly: (i) the family hypotheses under which 39 §7 applies
Lemma 26.15 / Cor. 40.4 — (F1), (F4) computed exactly in 39 (F1 through 35 Thm 35.2′, i.e. positivity 30 Thm 30.1(d′),
(H1), (H2′)), (F2), (F3′) and Theorem 40.1's inputs [literature]; (ii) the stored table `[q²]C′` not being smaller than
`dim B_2` (§2.5(3); at whole blocks checked against 26 Lemma 26.2 by 39); (iii) the correctness of the engine code and
of the reading of 39's data (tested, §4; not proved). Nothing probabilistic is left in condition 2, and no block is
uncovered.

[after R41 (items 1, 2, 10) — the "modulo" list as corrected after R41 (R41 Q2, "Is the 'modulo' list … complete and
accurately worded?"); the conclusion itself is confirmed by R41 (Q2, [checked by reading]):]
* **(i)** (F1), (F4) computed exactly (39; recomputed by R39); the classes of the complement idempotents by 39 §6 (A′)
  (from the exact `G_T² = G_T`, `μ_W ≠ 0`, (H1), (F1), (F2) — no 35; §2.4); (F2), (F3′), positivity, and the inputs of
  26 Thm 26.12 / 40 Thm 40.1 [literature]. (35 Thm 35.2′ remains an alternative route, refereed by R35b: correct under
  (H1), (H2′), 30 Thm 30.1(d′).)
* **(ii)** is no longer an independent hypothesis: the stored `[q²]C′` table equals R39's independent recomputation at
  every block (R39 §3.6; recounted by R41, Q3(iv)). In R41's words (Q2): it is a theorem (26 Lemma 26.1/26.2 at whole
  blocks; (A′) and bilinearity at complement blocks) applied to a table that 39 computed and R39 recomputed with his own
  code from all `7914²` Gram series (equal at all 822 008 non-zero pairs), and that R41's recount compares with R39's
  file at every block.
* **(iii)** the correctness of the engine code and of the reading of 39's data (tested, §4; not proved) — now with the
  values cross-checked against an independent engine, at the values nobody else computed still an input. *R41's
  independent checks (R41 Q3; all its decisive logs end with `# watchdog: exit 0`):* (a) R41's own exact certificate,
  with its own engine (`R41_eng.py`, point distributions pulled back generator by generator, `Fraction`s, no class sum
  before the end) and its own points, on a stratified sample of 1970 blocks of all seven kinds (W 600, Wc 300, D 120,
  CT 350, CV 350, CC 150, Cdiag 100): (a)–(c) of Lemma 41.1, its own exact left kernel equal to the stored rows, and the
  `d²` coefficient vectors read directly from the complex file vanish exactly on its 2-paths — all hold at all 1970
  blocks (Q3(i)); (b) the complement idempotents exact with its own engine at all 1278 complements (Q3(i′)); (c) 41's
  engine equals R41's at every compared value: all 1278 A1 and 1278 B8 pickles at sampled points (some at every point
  of their orbits), every 2-path and 2-cycle of the 1970 sampled blocks — 232 710 class values and 768 arrows, 0
  differences (Q3(iii)); (d) a recount of all 93 chunk logs and outputs: coverage recomputed from the arrow list, every
  record consistent, totals equal to the table above (Q3(iv)); (e) negative controls of its own design detected
  (Q3(ii)). R41 did **not** run its engine at every block, nor klrw (R41 "What I did not check").
* Not in the list but harmless (R41 Q2): Python's integer arithmetic (§8), and the identity of the data files — R41
  records the SHA-256 of `kosz_A6_w3.json.gz`, `rel_A6_w3.json.gz`, `cartan_A6_w3.json.gz` and `idem_A6_w3.json.gz`, all
  committed and unmodified.

## 6. What is not covered

* **Parameters.** Everything is at `r = t = u = 1` over ℚ (hence over every field `⊇ ℚ` by base change). The complex over
  `ℚ[params^{±1}]` or at other points is not addressed (39 §5 for the twist argument and its gaps). [after R41 (item 4;
  R41 E8, Q2) — **out of date; what the refereed 40 §3.3 now gives** (R41 Q2, [checked by reading 40 §3]); the
  computations are still all at `r = t = u = 1`:
  1. *Every non-zero point over a field* — 40 Cor. 40.6 (transport of structure) with `Θ = F_p`, the isomorphism
     `F_p: A_1 ⊗ κ → A_p` of 40 Thm 40.5(a): for every field `κ` of characteristic 0 and every point `p` with all `r_c`,
     `t_{cc′}` and `u_k` (here `u_3`, `u_4`) in `κ^×`, the complex with summands `A_pF_p(g_T)⟨o_T + h⟩ ⊗ E_h(T)` and
     components right multiplication by `c_{xy}·F_p(Z_TU)` is the minimal graded projective resolution of the cup `L_p`.
     Explicitly (R41 Q2): `F_p(g_T) = g_T^{(p)}` for whole `T` (Thm 40.5(c)); `F_p(Φ_D) = m_D(p)Φ_D^{(p)}`, so
     `F_p(Z_TU) = m_D(p)·Z_TU^{(p)}` at whole arrows; `F_p(G_T)` is 39's formula with every push–pull multiplied by its
     `m(p)` (still an idempotent, `F_p` being a ring isomorphism).
  2. *Over the Laurent ring* — 40 Cor. 40.7(b), which R41 applies verbatim to this complex (40 states it for the
     complex of 40 Cor. 40.7(a), `D_6 ω_1`): for every commutative ℚ-algebra `S` and unit point `p` of `S` (e.g.
     `S = ℚ[params^{±1}]`), `F_{p*}(X ⊗_ℚ S)` is a complex of finitely generated projective `A_p`-modules, **exact in
     positive degrees**, with `H_0` free over `S` in each state and degree and with fibre the cup at every point.
  3. **Nothing** at a point with a parameter `0` (Thm 40.5 needs units), and **nothing over ℤ**.
  The transported statements carry the **same "modulo" list** as at `p = 1` (§0, R41's verdict), since transport
  presupposes the statement at `p = 1` (compare 40 Cor. 40.7(a) and R40's caveat E6).]
* **The engine is tested, not proved.** Lemma 41.1 turns exact numbers into a proof; that the numbers are the class
  coefficients of the stated products rests on the code (§2.5(4)): tested against 39's engine at the same points
  (§4.2), against klrw products generator by generator on sl_6 ω_3 and sl_7 ω_3 (all kinds of block), and on two stored
  cases, one with relations computed in klrw by another front (§4.4). A bug that changes every product consistently
  with klrw on the samples and with the stored relations everywhere is not excluded by these tests. [after R41 (item
  10): the values are now also cross-checked against R41's independent engine — every stored complement idempotent
  of both engines at sampled points, and every 2-path and 2-cycle of 1970 sampled blocks, 0 differences (R41 Q3(iii));
  R41 states the same proviso: a bug that shows at none of the compared values is not excluded (R41 "What I did not
  check").]
* **The value of `b` at (C) blocks** is as good as 35 Thm 35.2′ (positivity 30 Thm 30.1(d′), (H1), (H2′)) — the same
  input as the family hypothesis (F1) on which the final conclusion rests anyway. The exact `λ`'s remove the last
  numerical input there. [after R41 (item 1): **superseded.** The value of `b` at (C) and Cdiag blocks rests on 39 §6
  (A′) (proved by R39 Q2): the exact `G_T² = G_T`, `μ_W ≠ 0`, (H1), (F1), (F2) — no part of 35 (§2.4). 35 Thm 35.2′ is
  an alternative, refereed by R35b (correct under (H1), (H2′), 30 Thm 30.1(d′)). With (A′) the exact `λ`'s are a
  consequence of `G_T² = G_T` and `μ_W ≠ 0` (still a useful independent check).]
* **The data.** The relations, the arrow table and the idempotent records are read from 39's files (SHA-256 in every
  log). The middles of every block are recomputed from the arrow list and compared with the stored ones (assertion);
  the arrow table is compared with the arrow list (assertion). The kinds of the components of the complex (the
  `c · Z_TU`) are 39's; that they lie in `B_1` is 39's condition 1.
* **Not used and not needed:** randomness (the random projections and seeds can only make the rank test fail), the
  faithfulness of the polynomial representation, klrw (only a test), the evaluation form modulo `P`.
* **D_6 ω_6** is not run (§7: a cost sample only).

## 7. D_6 ω_6: cost, and exact construction of the relations

### 7.1 Exact construction of the relations by the same lemma [proved here]

Lemma 41.1(i) does more than certify: **if the exact evaluation matrix `M` of the 2-paths at the chosen points has
`rank_ℚ M = b`, then `R(T, V) = {μ : μM = 0}` exactly**, so the relation space can be *constructed* as the exact left
kernel of `M` (rational Gaussian elimination on an `n × m` integer matrix; `n` ≤ 42 here), with no separate
verification, no klrw and no faithfulness. Construction and certificate are one computation; the only failure mode is
`rank < b` at the chosen points, which is detected and repaired by adding points (any admissible points are allowed). 37's
route (coordinates in the push–pull basis `Ψ_D` of `B_2`, exact when `det N(p) ≠ 0` at one point; 37 Thm 37.3′) needs the
`N` matrices — the push–pulls of all `δ = 2` cosets — which is what 39 §4 extrapolated to ≈ 1300 CPU-h at D_6 ω_6; the
one-point route needs only the 2-paths themselves and the number `b` (a count of double cosets for whole blocks, 26
Lemma 26.2; from `C′` at complements). So for D_6 ω_6 **the relations can be made exact the same way, and more cheaply
than by the `N`-matrix route**, provided the complement idempotents of D_6 ω_6 (Laurent / shifted summands, multiplicity
≥ 2 — 35 Prop. 35.3, not implemented; 42's subject) are available as exact elements [after R41 (item 6; R41 E5, Q4):
**and the classes of the `AG_T` are known (an extension of 39 §6 (A′) to multiplicities ≥ 2 and shifted summands)**,
since `b` at blocks with a complement end is computed from those classes. (A′) as written — and the route through 35
under (H1), (H2′) — assumes that every summand of `m_x` occurs once and in degree 0, which is not the situation of
D_6 ω_6; 35's paragraph "Without (H1)/(H2′)" and R35b §5 are the starting point (R41 Q4). In this construction mode
nothing else checks `b ≥ dim B_2` (the stored-rows test (c) of the certification mode is absent): with a claimed `b`
one too small, the left kernel at a degenerate point — which contains a non-relation — would be "certified" (R41
Q3(ii), control "wrong `b`")]. 

A by-product [proved here, from Lemma 41.1(i)]: at every block where the certificate holds, `rank M = b = dim B_2(T, V)`
forces `span(P_i) = B_2(T, V)`: the 2-paths span `B_2`, i.e. `⊕_U B_1(T, U) ⊗ B_1(U, V) → B_2(T, V)` is surjective.

### 7.2 Cost at D_6 ω_6 (order of magnitude)

[computed; `41_cost_d6.py`, log `cost_d6.log` (40 arrows, 30 W blocks, 3 D blocks, seed 41; whole types with runs ≤ 3
only — the run-4 idempotent and the complement idempotents of D_6 ω_6 are not implemented); single process on a machine
loaded 13–28 on 14 cores; nothing of D_6 ω_6 is certified. The first run, `cost_d6_v1_middles_from_one_arrow_direction_only.log`,
built the middles from 29's arrow file, which lists each arrow pair **once** (357 565 pairs, none in both directions;
in sl_7 ω_3 all 132 140 arrows come in both directions), so it missed middles and found blocks with `b > n`; it was
redone with arrows in both directions.]
[after R41 (item 8; R41 E7, Q4) — **what the figures are.** (1) Every time below is **wall-clock seconds at load 13–28**
on 14 cores (`time.time()` in `41_cost_d6.py`), not CPU time; R41: at that load "CPU-h" overstates CPU time by up to
≈ 2× (harmless as an upper bound, but it is not CPU time). The unit "CPU-h" of the first version is therefore replaced
below by "h (wall clock)". (2) **The sample excludes the likely most expensive types:** only whole types with runs ≤ 3
are sampled — every type with a run of 4 and every complement type (10 184, a third of them with Laurent / shifted
summands) is absent — so the figures are for a subset that excludes the likely most expensive types. (3) The samples are
small (40 arrows, 30 W blocks with `n ≤ 5`, 3 + 4 diagonal types) and the diagonal times are heavy-tailed (7 s to
465 s per type), so a mean from 7 types is uncertain by about its own size: order of magnitude only (R41 Q4). The
arithmetic of the extrapolations was checked by R41 ✓; the arrow sample uses both directions ✓; `cost_d6.log` predates
the last modification of `41_cost_d6.py` (§9 (e)).]
* D_6 ω_6: 17 strands (15 black), `|G| = 3456`, 32 948 types (22 764 whole), 715 130 arrows (both directions),
  ≈ 9.5·10⁶ pairs `(T, V)` joined by 2-paths (39 §4); integer points with `L = lcm(1, 2, 3) = 6` (a colour has 4 strands).
* **Arrows** (exact, full orbit of one value set): median 0.041 s, mean 0.38 s, max 7.2 s (≤ 54 classes) — the same as
  39's modular engine at 8 value sets (median 0.039 s, mean 0.51 s). Every arrow is needed once as a first factor on
  the full orbit and once at the base point as a second factor: ≈ 715 130 × 0.38 s ≈ **75 h (wall clock)** [after R41:
  "CPU-h" replaced], twice that if the
  base-point values are recomputed rather than tabulated once.
* **W blocks** (30 random whole pairs with whole middles, `n` ≤ 5, `b` ≤ 4): **the base point of one value set reached `b`
  at 30 / 30**; the 2-paths at the base point plus the rank cost 0.2 ms per block, so ≈ 9.5·10⁶ × 0.2 ms ≈ 0.5 h (wall
  clock) [after R41: "CPU-h" replaced] on top of the arrows.
* **D blocks** (3 whole types, `n` ≈ 18, `b` ≈ 15, all classes on 6 orbits): rank `≥ b` at 3 / 3, but **132 s per block**
  (max 358 s); × 22 764 whole types ≈ **830 h (wall clock)** [after R41: "CPU-h" replaced; R41 computes 835 h] — with
  the present code the diagonal dominates. (Timing split:
  below.)
* **Timing split of the diagonal** (`cost_d6_diag.log`, 4 more whole types, `n` = 12–25, `b` = 9–22): rank `≥ b` on 6
  orbits at 4 / 4; the time is the **arrows on 6 orbits** (465 s at a type with same-colour inversions, 7–41 s at the
  others), not the products (2–13 s); the base points of the 6 value sets alone give rank 7–16 `< b` at 4 / 4 (as
  expected: the identity class alone needs ≈ `#runs` = 8–12 independent points, §2.4).
* So with the present code, whole blocks only: ≈ 75–150 h (wall clock) off the diagonal + several hundred h (wall clock)
  on the diagonal [after R41: "CPU-h" replaced twice] (≈ 140 s per type in the sample, dominated by rare inversion arrows
  on 6 orbits); the complement types (10 184, a third with Laurent / shifted summands) add their own idempotents [after
  R41: and neither they nor the whole types with a run of 4 are in the sample — see the bracket at the head of §7.2]. Compare 39's extrapolation of ≈ 1300 CPU-h for the `N`
  matrices alone.
* **What would bring it down** (not implemented): (i) evaluate a product only where it is needed — the second factor at
  the base point and the first factor at the points `z∘σ`, `σ` a key of the second (a word is needed at ≤ `2^k` points
  for `k` same-colour crossings), instead of whole orbits; (ii) on the diagonal, base points of `Q ≥ #runs` value sets
  (the identity-class coefficients of the 2-paths are linear forms in the `#runs` run sums; `#runs ≤ 15` at D_6 ω_6,
  which has 15 black strands) with (i), instead of 6 full orbits — Lemma 41.1 allows any admissible points, and the
  certificate says at each block whether they were enough; (iii) tabulate every arrow's base-point values once.
  With (i)–(iii) the cost is the arrows at a few points each, plus 0.2 ms per block: tens of CPU-hours, not hundreds
  [order of magnitude; not measured] [after R41: correctly labelled "not measured" (R41 Q4); the caveats of the bracket at
  the head of §7.2 apply to the sample it starts from].

## 8. Hypotheses with status

| input | used for | status |
|---|---|---|
| `ρ` is a right representation of `A` at parameters 1 | Lemma 41.0(a): `c_π(a)` determined by `a` | [literature / proved in 01 Prop. A.3, refereed R01] |
| Artin's lemma (independence of distinct characters) | uniqueness of the `c_π` | [literature] |
| generators' coefficients in `ℤ[y][Δ^{−1}]`; colour-preserving substitutions | Lemma 41.0(b),(c) | [proved here] |
| faithfulness of `ρ` (01 Thm A.5(v)) | — | **not used** |
| `dim B_2(T, V) = [q²]C′_TV`, whole `T, V` (W, D) | Lemma 41.1 hypothesis `dim W ≤ b` | [proved in 26 Lemma 26.1/26.2 from the basis theorem, refereed R26/R26b; literature: KIHRT Prop. 4.16, KL] |
| `dim B_2(T, V) = [q²]C′_TV` with a complement end (C) | the same | [proved in 35 Thm 35.2′ modulo positivity (30 Thm 30.1(d′)), (H1), (H2′); the recorded `λ`'s **[computed, exact]** here, §4.1] — the same input as (F1) [after R41 (item 1): **by 39 §6 (A′)** (proved by R39 Q2): `[AG_T]` is 26's combination from the exact `G_T² = G_T` (39 §3.5 (iii); §4.1; R41 Q3(i′)), `μ_W ≠ 0`, (H1), (F1), (F2) — no 35; then bilinearity. Alternative: 35 Thm 35.2′, refereed by R35b (correct under (H1), (H2′), 30 Thm 30.1(d′)). With (A′) the exact `λ`'s are a consequence of `G_T² = G_T` and `μ_W ≠ 0`; §2.4] |
| the stored table `[q²]C′` (`39_data/cartan_A6_w3.json.gz`) is not smaller than `dim B_2` | the number `b` the code reads | [computed, exact in 39: `39_cartan.py`; at whole blocks equal to 26 Lemma 26.2's coset count at every block, 39 §3.3 P39.c1/c2]; a larger value would only make blocks fail [after R41 (item 2): no longer an independent hypothesis — the stored table equals R39's independent recomputation at every block (R39 §3.6; recounted by R41 Q3(iv)), and `b = dim B_2` is a theorem at every kind of block (26 Lemma 26.1/26.2; 39 §6 (A′) and bilinearity; R41 Q1)] |
| `P_i ∈ B_2(T, V)` (each `Z_TU` in `g_TAg_U` of degree `1 + o_T − o_U`) | Lemma 41.1 | [computed, exact in 39: `δ = 1` at all 132 140 arrows; idempotents exact, 39 §3.5(iii) and §4.1 here] |
| the engine computes `φ_{κ,z}` of the stated products | (a), (b) | [computed: tested, §4.2, §4.4; not proved] |
| the stored data are read correctly | everything | [assertions on middles and arrow list; SHA-256 logged] |
| (d2)(i): every `d²` coefficient vector in `R̃` | Cor. 41.2 | [computed, exact] in 39 and independently here (§5) |
| conditions 1, 3, 4 of 26 Lemma 26.15 | the conclusion | [computed, exact] in 39 (39 §7) |
| family hypotheses (F1)–(F4) of 26 Lemma 26.15, or Cor. 40.4's (self-dual idempotents) | the conclusion | as in 39 §7: (F1), (F4) [computed, exact in 39; F1 through 35 Thm 35.2′], (F2), (F3′) [literature]; Thm 40.1's inputs [literature + 30 Thm 30.1(d′)] [after R41 (item 1): (F1), (F4) computed exactly in 39 and recomputed by R39; the classes of the complement idempotents by 39 §6 (A′), not through 35 (§2.4)] |
| Python integer arithmetic, `fractions.Fraction` | everything | [assumed] |

## 9. Files

* Write-up: `proofs/41_exact_certificate.md`.
* Scripts (`proofs/checks/`): `41_lib.py` (exact engine, case data, exact idempotents, rank bounds), `41_cert.py` (the
  certificate; `Gstore` = exact idempotents cached as pickles), `41_idem.py` (all complement idempotents of one engine,
  exact checks, read-back, `--ctl-lam`), `41_porttest.py` (exact engine vs 39's engine at the same points),
  `41_klrwtest.py` (vs klrw products; `sage -python`), `41_controls.py` (degenerate point; one prime),
  `41_d2member.py` (the linear half, recomputed), `41_batch.py` (resumable driver), `41_aggregate.py` (totals and
  coverage of the decisive run), `41_cost_d6.py` (D_6 ω_6 cost sample).
* Data (`proofs/checks/41_data/`): `pred_41_A6_w3.txt` (predictions, SHA-256 `a5439d6e…`), `jobs_A6_w3.txt`,
  `jobs_A6_w3_d2.txt` (job files), `batch_N_cert.txt`, `batch_N_d2.txt` (process limits read by the driver),
  `idemchk_A6_w3_A1.json.gz`, `idemchk_A6_w3_B8.json.gz` (every exact idempotent check), `cert_A6_w3_summary.json` (totals
  of the decisive run, every non-certified block).
* Logs (`proofs/checks/41_logs/`): named in §§4–5 and 7; stopped or redone runs keep a name saying why
  (`…_v1_stopped_by_me_slow_rank_check`, `…_v2_stopped_by_me_overlapped_parts_7000_7914`,
  `…_v1_no_diagonal_blocks_sampled`, `cost_d6_v1_middles_from_one_arrow_direction_only`).
* Scratch (not in the repository; regenerable by the commands of the logs): `41_parts/<case>_G_<engine>/` (exact
  idempotents as pickles), `41_parts/<case>_cert[_tag]/<lo>_<hi>.json.gz` (one record per block; `A6_w3_cert_test` and
  `A6_w3_cert_ctl` hold console tests and the controls, not part of the result).
* **Departures from the rules, for the record.** (a) Development tests ran in the console without the watchdog: the sl_6
  ω_3 port test, a first `41_d2member.py` run on sl_6 ω_3 and its control, certificate tests on a few first types (sl_6
  ω_3 types 0–59, 5 s; sl_7 ω_3 types 100–103, **87 s — over the one-minute limit**; sl_7 ω_3 types 2000–2009), and part
  of the sl_6 ω_3 / D_5 ω_5 idempotent pickles; not all of these were timed. Every number in this file comes
  from a logged run, except the console figures of §4.2 (port test sl_6 ω_3) and §4.3 (sl_6 ω_3 `--ctl-double`: 5), which
  have logged sl_7 ω_3 counterparts. (b) Twice for ≈ 10 s a fifth short Python process of mine (a count over the
  relation file; a test of `41_aggregate.py` on three chunks) ran while four of my jobs ran. (c) Edits to my own
  scripts were partly made by small Python replacement scripts; the write-up only with the Edit tool. Stopped and redone
  runs are kept under names saying why (above).
* **[after R41 (item 3; R41 E3, Q5)] (d) Provenance of the cached complement idempotents — undeclared at hand-back.**
  The decisive run (§5) read every complement idempotent from pickles in the scratch folder `41_parts/A6_w3_G_A1/` (used
  at every off-diagonal block with a complement end or middle) and `41_parts/A6_w3_G_B8/` (used at every diagonal block
  with a complement end or middle) — by reading `41_cert.py` (`Z1`/`G1` off the diagonal, `ZD`/`GD` on it); `Gstore`
  builds a pickle only if the file is absent. The facts below were established by the
  fixer from the log headers and last lines, `ls -lT` / `stat` of the 1278 + 1278 pickle files (modification times,
  machine clock, read 2026-12-04 ≈ 04:45), and `git log` / `git diff` of the scripts (read-only); times are file
  modification times unless a log line is cited.
  - *What the decisive run used, by version.* `41_lib.py` (file time 00:04:52) and `41_cert.py` (00:16:28) are
    byte-identical to HEAD; the decisive chunks (from 00:17:21) ran them (R41 Q5). `41_idem.py` (00:00:16) has one
    committed version, 127a171 (00:06:32), equal to HEAD; it was not changed during any run below.
  - *A1 (1278 pickles).* All were built by `idem_A6_w3_A1.log` (start 00:00:22, exit 0 after 407 s): its last progress
    line counts 1278 idempotents built in that run, and all 1278 files have times 00:00:24–00:07:09, inside it. That
    process loaded `41_lib.py` at 00:00:22, before its rewrite at 00:04:52; the only committed version of `41_lib.py`
    (127a171, 00:06:32) is the rewritten one, so **the library that built the A1 pickles was never committed**. Its
    `41_cert.py` (`Gstore`) was the file on disk at 00:00:22, before the first commit of `41_cert.py` (127a171); whether
    it equals that commit is not recorded.
  - *B8 (1278 pickles), by modification time.* (1) **189** (types 6636–6824, the first 189 complements), 00:00:24–
    00:04:27, times increasing with the type: the window of `idem_A6_w3_B8_v1_stopped_by_me_slow_rank_check.log` (start
    00:00:22, the same pre-00:04:52 library; last log line at 148.6 s ≈ 00:02:51, "150 / 1278"; **no watchdog line**, so
    when it stopped is not recorded). `…_v2_…` logged at its start that exactly these were present (the first 150, and
    39 of the next 50). That the last 37 (00:02:53–00:04:27, after v1's last log line) were written by v1 is consistent
    with v1's loop order but not recorded. (2) **97**, 00:05:09–00:08:31 (73 of types < 7000; 24 of types 7000–7399,
    00:07:45–00:08:00): `idem_A6_w3_B8_v2_stopped_by_me_overlapped_parts_7000_7914.log` (start 00:04:58, **exit −15**
    after 482 s; `41_lib.py` the committed one) and the **console** timing test of the certificate on types 2000–2009
    (no log; its output `41_parts/A6_w3_cert_test/2000_2010.json.gz` has time 00:08:00, and the prediction file gives
    1.7 s per type, i.e. ≈ 17 s). v2's own loop was below type 6886 until 00:08:06 (its "250 / 1278" line), so the 24
    pickles of types 7000–7399 were built either recursively (as summands) by v2 or by the console test; which, is not
    recorded. (3) **240**, 00:08:35–00:13:00: v2, `idem_A6_w3_B8_part7000.log` and `…_part7400.log` (both started
    00:08:32) concurrently. (4) **458**, 00:13:03–00:19:30: part7000 and part7400. (5) **294** (types 7400–7913),
    00:19:34–00:32:31: part7400 (exit 0 at ≈ 00:32:32) — and from 00:26:57 the decisive chunk 500–599, whose log counts 2
    idempotents built in that run (§5; it is the only one of the 93 chunk logs with such a line); `klrwtest_A6_w3.log`
    (start 00:24:48) and its `_v1_` (00:22:33) also open a B8 `Gstore`, and `41_klrwtest.py` does not log builds, so
    whether they built any B8 pickle is not recorded. The versions of `41_cert.py` that v2, the console test, part7000 and part7400
    loaded (00:04:58 to 00:08:32) are not recorded; the commits around them are 127a171 (00:06:32) and 2be522c
    (00:15:16), both different from HEAD (R41 Q5).
  - *A fact found while establishing these (not in R41):* in both committed versions 127a171 and 2be522c, `Gstore`
    writes through the one temporary name `<T>.pkl.tmp` for every process; the per-process name `<T>.pkl.tmp<pid>`
    ("concurrent builders do not collide", in its comment) appears only in the file of 00:16:28 (HEAD). Windows (2)–(4)
    had up to three recorded B8 builders at once (with versions of `41_cert.py` from before 00:16:28), and part7400's
    log counts 568 idempotents built for the 514 types of its range
    (so it also built summand types outside it). Whether two processes ever wrote the same temporary file at the same
    time is not recorded. All 1278 B8 pickles loaded without error in the read-back and in the decisive run.
  - *The read-back.* `idem_A6_w3_B8.log` (00:32:41, 5 s) and the RESULT lines of the build logs re-read the check flags
    stored in each pickle at build time (`41_idem.py`, the loop after "read back every pickle's checks"); they do not
    re-verify the pickled values.
  - *How the gap is closed* (R41 Q3(iii), [verified independently by R41]): R41 recomputed 41's values with 41's own
    code from **the same pickles** (read-only, nothing written) and compared them exactly with its own engine — A1:
    1278 / 1278 pickles equal (the base point and 4 random orbit points each; 8 pickles at all 144 points of orbit A);
    B8: 1277 / 1278 equal at 2 random points of random orbits each, the 1278th (type 7052) equal at 4 random points
    (`cmpx_41046.log`), and 22 B8 pickles equal at all 1152 points of the 8 orbits B (`cmpx_41046.log`,
    `cmpx_41048.log`). With 41's own build-time exact checks on the same tables, R41 calls the gap closed "for practical
    purposes": a single corrupted entry at an uncompared point of an uncompared orbit is not excluded (R41 Q3(iii)).
* **[after R41 (item 5; R41 E4, Q5)] (e) Logs older than their scripts — undeclared at hand-back.** Established by the
  fixer from the start times in the log headers, the file times of the scripts (`ls -lT`; R41's
  `R41_logs/house_41.log` lists the same) and `git log --format='%h %ad' --date=iso` / `git diff` of the scripts. Commits
  that contain `41_*` scripts: 127a171 (00:06:32), 2be522c (00:15:16), 88c7b98 (01:10:01); every `41_*` script in the
  working tree is unmodified against HEAD, its last commit being 127a171 (`41_lib.py`, `41_idem.py`, `41_controls.py`,
  `41_porttest.py`) or 88c7b98 (the others). Python loads a script and its imports at the start of a run, so "older
  than its script" means that the run used an earlier state of the file; that state is recorded only where it equals a
  commit, which is never established here — hence "closest committed version".

  | log (start) | modified after the start | closest committed version, and its difference from HEAD |
  |---|---|---|
  | `cert_A5_w3_all.log` (23:58:11); `cert_D5_w5_all_R31stored.log` (23:58:11) — §4.4 | `41_cert.py` (00:16:28), `41_lib.py` (00:04:52) | 127a171 (00:06:32), the first commit of both. Its `41_lib.py` is the rewritten file of 00:04:52, so the library these runs used was an earlier, never-committed state; 127a171's `41_cert.py` differs from HEAD only in the cache size of the B8 `Gstore` in `main` (`maxn=50`, added in 2be522c) and in `Gstore`'s temporary file name |
  | `cert_A6_w3_ctl_flip_2000_2002.log` (00:14:59) — §4.3 | `41_cert.py` (00:16:28) | 2be522c (00:15:16, 17 s after the start); differs from HEAD only in `Gstore`'s temporary file name |
  | `cert_A6_w3_ctl_plusP_6640_6642.log` (00:15:24) — §4.3 | `41_cert.py` (00:16:28) | 2be522c (00:15:16, 8 s before the start); the same difference |
  | `controls_A5_w3_0_200.log` (00:13:24); `controls_A6_w3_2000_2040.log` (00:14:00) — §4.3 | `41_cert.py` (00:16:28), imported (`points`, `Gstore`, `rows_of`, `vanish_exact`); `41_controls.py` itself (00:04:08) and `41_lib.py` are the committed versions | 2be522c (00:15:16) for `41_cert.py` (127a171 before it); 2be522c differs from HEAD only in `Gstore`'s temporary file name, 127a171 also in the B8 cache size in `main` |
  | `klrwtest_A5_w3_v1_no_diagonal_blocks_sampled.log` (00:01:49); `klrwtest_A5_w3.log` (00:02:46) — §4.2 | `41_klrwtest.py` (00:24:36), `41_lib.py` (00:04:52), and the imported `41_cert.py` (00:16:28; not flagged in `house_41.log`) | 127a171 (00:06:32) for all three; its `41_klrwtest.py` differs from HEAD only by the option `--maxdiag` (HEAD's default 8 = 127a171's fixed bound); the `41_lib.py` used was a never-committed earlier state (as above). The two runs used different states of `41_klrwtest.py`: identical command lines, 15 and 25 blocks sampled (§4.2: "redone with a wider filter") |
  | `klrwtest_A6_w3_v1_no_diagonal_blocks_sampled.log` (00:22:33) — §4.2, superseded run | `41_klrwtest.py` (00:24:36) | 127a171 (only `--maxdiag` differs). *Not in R41's list of ten*; `house_41.log` lists it |
  | `cost_d6_v1_middles_from_one_arrow_direction_only.log` (00:33:16); `cost_d6.log` (00:40:16) — §7.2 | `41_cost_d6.py` (00:50:48) | none earlier: the only commit, 88c7b98 (01:10:01), holds the file of 00:50:48; the versions that ran were never committed. (`cost_d6_diag.log`, started 00:50:55, ran the committed file.) |
  | `idem_A6_w3_A1.log`, `idem_A6_w3_B8_v1_…`, `…_v2_…`, `…_part7000.log`, `…_part7400.log` — §4.1 | `41_lib.py` (00:04:52; A1, v1), `41_cert.py` (00:16:28; all five) | see (d) |

  R41's assessment (Q5): the diffs between the committed versions are harmless (a cache size, a per-process temporary
  file name); the controls remain valid as evidence about the method, but they are not runs of the code that made the
  decisive run. No decisive certificate log is affected: the 93 chunk logs started after the last modification of
  `41_lib.py` and `41_cert.py` (R41 Q5).
