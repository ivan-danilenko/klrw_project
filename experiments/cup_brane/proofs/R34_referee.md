# R34 — Referee report on 34_joint_propagation.md

## RESUME NOTES

**FINAL STATE (2026-12-03 16:40): report complete (§§0–10); nothing of mine running; handed back.** The log below is
the history of the session (machine clock), kept for the record.

CURRENT STATE (2026-12-03, machine clock; latest entry last): (14:45) read 34, README, CONVENTIONS, STATUS rows,
34_lib.py, 34_prop.py, 34_rule.py, 34_cartan.py, 34_verify.py, R31_ruleg/R31_lib helpers, decisive logs. Findings
(now in §§1, 5): (1) write-up double counts "21 of the 426 838 exact admissible sets (plus 12 574
bounded)" — 426 838 = 414 264 exact + 12 574 bounded; (2) "Round 0 … 85 981 pinned" is the number after round 1
(log: 54 537 after round 0); (3) at inversion arrows Rule 32.8 composes Phi_TU Phi_UT in the polynomial representation
(a product of arrows computed in a faithful rep) — "no product of arrows" overstated; (4) hypothesis "2-cycles span
B_2(T,T)" (dim D(T) = |N| − [q²]C′_TT at unknown types) not in the hypothesis list.
Plan: own scripts R34_cartan.py (B1), R34_lib.py (own model), R34_brute.py (B2), R34_recon.py (B3), R34_region.py (B4),
R34_x37.py (D); git log for C.
DONE (15:00): B1 (R34_cartan.py A3_w2/D4_w1/A4_w2: equal to 34's cartan files; R34_cartan_vs_r31.py: 34's cartan =
R31's product data at every pair of all 7 cases, [q^3] = 0 off 3-path pairs; logs R34_logs/cartan_*.log,
cartan_vs_r31.log). B3 (R34_recon.py, logs R34_logs/recon_{A5_w3_bb,D5_w5}{,_all}.log): shapes fine, dim A_3 exact
at ALL 258 890 / 491 348 pairs, equal to stored R up to arrow signs by exact block comparison after own GF(2) solve,
rank_2 M = 12 652 / 19 724 confirmed; checker controls detected (A3_w2 --flip 17, --flipD 0).
C: prediction hashes unchanged since first commit; git-verifiable: P34.1 only for sl_6 w2 (A5_w2 run 10:36 after
commit f41fda0 10:01), P34.2 (f41fda0 before all A5_w3/D5_w5 runs), P34.3 (controls next day), P34.6(b),(c)
(1b93cae 13:16; wrongD 7,17 log had only the header then; wrongc3 started 14:07). Not git-verifiable: P34.1 for
A4_w2/D4_w1/D5_w1 (same commit as the runs), P34.4, P34.5 (mtime = start second of the runs they precede: bb 12:24:22,
rule_D5_w5 12:25:52), P34.6(a),(d) (flip logs carry no hash).
DONE (15:10): B2 brute A3_w2/D4_w1/A4_w2 one orbit (logs brute_*.log, controls brute_A3_w2_controls.log); D x37
agree at all 56 028 / 113 296 whole pairs (x37_*.log); exact non-affine re-decision at the 10 listed D5_w5 pairs:
3 classes each, NOT affine (nonaff_D5_w5.log); gauge criterion of the controls reproduced (gauge_controls.log).
Report §1 (A) and §2.1–2.3 written.
15:10: report §§0–10 drafted (all but §2.4). First region run stopped by me (qmax 16 too slow; log kept as
region_A5_w3_r0_v1_stopped_qmax16_slow.log).
(15:14) region run v2 KILLED at 4.49 GB in the gauge-H step (sparse kernel); log kept as
region_A5_w3_r0_v2_killed_mem_sparse_kernel.log; its sign stage: 49 774 equations, solution space of the 7132 free
bits has dim 362 (after the 266 deferred pairs too). Code changed to dense kernels / RREF-based kernel.
(15:20) region sl_6 w3 radius 0 DONE: unique up to H (362 = 362), all 28 D certified = R' (log region_A5_w3_r0.log);
§2.4 written for it.
(15:40) SAVE POINT. D_5 w5 region run (131 types certified in rounds 2-3 of 34's run, 34 264 free bits) KILLED by the
watchdog at 4.26 GB after 1168 s, in the gauge-H step (dense kernel of ~120k x 21k); before that, verified: 180 188
pairs with free bits (177 088 exact, 3100 interval = 34's "still waiting 3100"), 32 non-affine sets on the full local
space, 1328 deferred pairs done in the projection, 258 752 equations consistent, R' violates none, solution space of the
free bits dim 1925 — dim image(H) NOT yet computed, so no verdict for D5 yet. Log renamed to
region_D5_w5_r2_v1_killed_mem_gauge.log. Fix in progress: H via chunked RREF (gf2_solve) and eqs freed before it.
NOTHING of mine was running at this save point.
(15:42) RUNNING (mine): the D5 region test again with the memory fix, started ~15:42 (from experiments/cup_brane):
`caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 14400 --log
proofs/checks/R34_logs/region_D5_w5_r2.log -- sage -python proofs/checks/R34_region.py --case D5_w5 --sigma-rounds 2
--radius 0 --qmax 10 --save-eqs SCRATCH/R34_parts/eqs_D5_w5_r2.pkl` (SCRATCH = the session scratchpad). If it dies
after "equations saved": rerun with `--load-eqs SCRATCH/R34_parts/eqs_D5_w5_r2.pkl` instead of `--save-eqs …`
(skips the ~20-min first pass; log name e.g. region_D5_w5_r2_resumed.log).
All findings so far are written in §§0-10 (verdict table, soundness A with Lemmas R34.1-R34.4, recomputations
B1-B3, B4 for sl_6 w3, non-affine exact check, D_6 w6 counts, controls/predictions, x37, wording, errors, repairs).
(16:11) D5 region rerun DONE (region_D5_w5_r2.log, exit 0): one pass leaves sign freedom 1925 vs gauge image 1915
(10 extra dims, as 34's own round 1 left 252 bits unpinned); 129/131 D certified with R' bits (sum form). Written in
§2.4. Added `--slice-refine` (H-slice at R', pinned bits, certificate both forms, re-processing; = 34's rounds).
(16:13) RUNNING (mine): `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 7200 --log
proofs/checks/R34_logs/region_D5_w5_r2_slicerefine.log -- sage -python proofs/checks/R34_region.py --case D5_w5
--sigma-rounds 2 --radius 0 --qmax 10 --load-eqs SCRATCH/R34_parts/eqs_D5_w5_r2.pkl --slice-refine` (from
experiments/cup_brane; rerun the same if it dies; the pickle is regenerated by the --save-eqs command above).
(16:21) D5 slice-refine DONE: UNIQUE in the region (dim 0, 131/131 D = R'); written in §2.4 and §0.
(16:21) RUNNING (mine): sl_6 w3 radius 1 (29 244 free bits = all bits of blocks touching Sigma + N(Sigma)):
`caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 10800 --log
proofs/checks/R34_logs/region_A5_w3_r1.log -- sage -python proofs/checks/R34_region.py --radius 1 --qmax 10
--slice-refine` (from experiments/cup_brane; rerun the same if it dies; optional — the report is complete without it).
(16:38) sl_6 w3 radius 1 DONE: UNIQUE in the region (29 244 free bits, 1500 = image(H), 28/28 D = R'); written in
§2.4 and §0. NOTHING of mine is running. Report complete; final pass and hand-back.
Files of mine: this report; proofs/checks/R34_*.py; proofs/checks/R34_logs/; proofs/checks/R34_data/;
scratch R34_parts/ in the session scratchpad.

---

## §0 Verdict table

| claim of 34 | verdict |
|---|---|
| `C′` mod `q⁴` from the states, all seven cases (sums = R31's) | **confirmed independently**: own implementation of Lemma 26.1 equals 34's files entry by entry in sl_4 ω_2, D_4 ω_1, sl_5 ω_2; 34's files equal R31's product-based arrows, `#2-paths − dim R` and `dim A_3` at every pair of all seven cases; `[q³] = 0` off 3-path pairs (§2.1) |
| uniqueness of the `±1` normalisation (`rank_2 M = #arrows − #types`), sl_6 ω_3 12 652, D_5 ω_5 19 724 | **confirmed independently** (own mod-2 rank of the sign rows, §2.3); the lemma `rank_2 ≤ rank_ℚ ⇒` uniqueness is right |
| every step of the propagation is a valid deduction (gauge/slice, enumeration mod local gauge, affine hulls, rank interval, one-sided modular ranks, random compression, certificate, existence) | **confirmed by proof** of each step (Lemmas R34.1–R34.4, §1) and by reading the code; no unsound step found |
| input products-free; no `--oracle`/`--partial` in decisive runs | **confirmed for the decisive runs**; **weaker than stated** for Rule 32.8 at inversion arrows (a composite `Φ_TU Φ_UT` computed in the polynomial representation) (§1.10, §5.1) |
| all-whole cases: `R` determined up to arrow signs and = stored | **confirmed independently** in sl_4 ω_2, D_4 ω_1, sl_5 ω_2 with stored `D`'s (own full-local-space determination, one `G₀`-orbit = the stored one) (§2.2); D_5 ω_1, sl_6 ω_2 with the author's data only |
| sl_6 ω_3, D_5 ω_5: existence (`R′` satisfies every degree-3 number) | **confirmed independently**, exact, at **all** 258 890 / 491 348 pairs (§2.3) |
| sl_6 ω_3, D_5 ω_5: `R′` = stored `R` up to an arrow sign change (diagonal coefficients 2, ½, 4 / 3, 5/2 included) | **confirmed independently** (own GF(2) solve, then exact block-by-block comparison) (§2.3) |
| sl_6 ω_3, D_5 ω_5: `S` is a single orbit (uniqueness) | **every step valid (§1); global statement with the author's runs only**; **confirmed independently on regions** (§2.4): sl_6 ω_3 — all 7132 bits touching the 28 stall types (and, in a second run, all 29 244 bits touching them or their neighbours) and their 28 `D`'s free, the rest fixed at `R′`: `R′` is the only solution up to gauge; D_5 ω_5 — all 34 264 bits touching the 131 types certified last (all 76 complements among them) and their 131 `D`'s free: `R′` is the only solution up to gauge |
| D_5 ω_5: 21 non-affine admissible sets ("linearity of Rule G fails") | **confirmed independently and exactly** at the 10 listed pairs (3 classes each); as computed by 34 it was a modular superset, not exact (§2.5) |
| Rule G "not assumed; decided", confirmed globally in the triple-colour cases | **right**, needs a one-line corollary argument (§5.4) |
| list of conjectural inputs (§8) | **incomplete**: (H-λ), "2-cycles span `B_2(T,T)`" at uncovered types, positivity / `[q¹]C′ ≤ 1`, Rule 32.8's own inputs missing there (§5.5) |
| sl_6 ω_3 result by resuming the baseline | **logically sound; not reproducible** from committed code (baseline code version not preserved) (§1.9, §5.6) |
| controls | real: wrong `[q³]` (two cases), non-gauge wrong `D` (two cases); **vacuous**: sl_5 ω_2 (0,2) (gauge — confirmed with my criterion); single flips: real but test only local rigidity of `R′` (§3.1) |
| predictions recorded before their runs | git-verifiable: P34.2, P34.3, P34.6(b),(c), P34.1 for sl_6 ω_2 only; author's word (+ hash in run logs): P34.1 (three cases), P34.4, P34.5, P34.6(a); **no record**: P34.6(d) (§3.2) |
| failures reported fairly | **mostly**: P34.2(b), P34.5(e) yes; P34.2 at D_5 ω_5 silently untested; P34.3(i) "void" is generous (§3.2) |
| cross-check with front 37 at whole pairs | **agreement** at all 56 028 / 113 296 whole pairs, one global sign change (§4) |
| D_6 ω_6 counts (32 948 types, 715 130 arrows, max degree 139, 19 436 234 2-paths, 5.38·10⁸ 3-paths, 248 covered) | **confirmed** from the stored files (§2.6); timings are estimates |
| two numbers in §4.1 / §4.4 | **wrong** (minor): 85 981 pinned is after round 1, not round 0; "426 838 exact" double counts the 12 574 bounded sets (§5.8) |

## §1 Soundness of the deduction (task A)

Code read: `checks/34_lib.py` (901 lines), `checks/34_prop.py` (628 lines), the helpers it imports from
`R31_ruleg.py` (`batch_rank`, `admissible_batch`, `exact_qrank`, `span_basis`, `annihilator`) and `R31_lib.py` (`rank`,
`rref`, `left_kernel`), `34_rule.py`, `34_cartan.py`, `34_verify.py`, `34_flip.py`; the decisive logs
`34_logs/prop_A5_w3.log` (baseline), `prop_A5_w3_bb.log`, `prop_D5_w5.log` and the round-0 logs `prop_D5_w5_v1`, `_v2`.

**Setting (as I read 34 §1.3–1.4 and the code).** Quiver from `[q¹]C′ = 1`; for every block `(T,V)`, `T ≠ V`, the shape
from `k` and `b = [q²]C′_TV` (Z / F / P / C, nothing else allowed); one absolute bit per P/C coefficient beyond the first
middle `U_0 = min`; `D(T) ⊂ ℚ^{N(T)}` of dimension `d_T := |N(T)| − [q²]C′_TT`, fixed to Rule 32.8's space at the covered
types, forced where `d_T ∈ {0, |N(T)|}`, unknown elsewhere. `S` = all (bits, unknown `D`'s) with `dim A_3 = [q³]C′` at
every pair. The code implements exactly this (`Case.build_offdiag`, `make_pair`); the bit convention of the code
(`P`: row `p_U − (−1)^bit p_{U0}`; `C`: row `p_{U0} + Σ(−1)^bit p_U`) is the one stated, and the degree-3 rows at
`(T,W)` are `R(T,V)⊗α_VW` (with `D(T)` for `V = T`) and `α_TU⊗R(U,W)` (with `D(W)` for `U = W`) — checked line by line,
and independently re-implemented in `R34_lib.py` (which reproduces every number below).

### 1.1 Gauge group, components, slice

**Lemma R34.1 [proved].** Let `D ⊂ ℚ^N` be a subspace and `C_1, …, C_m` the classes of the relation "share the support of
an RREF row" (transitively closed; any column order). (a) `D = ⊕_i (D ∩ ℚ^{C_i})`, and the `C_i` are the connected
components of the matroid whose circuits are the minimal supports of `D`. (b) A coordinate sign change `S = diag(s)`
satisfies `SD = D` iff `s` is constant on every `C_i`.
*Proof.* (a) The RREF rows are a basis and each lies in one `C_i`, so `D = ⊕ span(rows in C_i) ⊆ ⊕ D∩ℚ^{C_i} ⊆ D`. A
vector of `D` whose support meets two classes has its projections in `D` (direct sum) with smaller support, so every
minimal support lies in one class; each RREF row has minimal support (a vector of `D` supported in it is determined by
its single pivot coordinate), so the classes are connected through circuits, i.e. they are the matroid components.
(b) If `s` is constant (`±1`) on each `C_i`, `S` preserves each summand. Conversely, for an RREF row `r`, `Sr ∈ D` has the
support of `r`, which is minimal, so `Sr = λr`, i.e. `s` is constant on `supp r`, hence on each class. ∎

So `G₀ = {ε : ε_TU + ε_UT constant on every component of D(T), T ∈ K₀}` (34 §2 step 1, `global_gauge_images`) is exactly
the group of arrow sign changes preserving the known diagonal spaces; the generators used (flip both arrows of an edge;
flip one orientation of every edge of a class of the union-find of "same component at a known `T`") generate it: an
element is determined by its edge parities `s_e = ε_a + ε_{a′}`, which must be constant on the classes, plus arbitrary
"both arrows" flips. [checked in the code; independently: my `R34_brute.py` computes `G₀` as the kernel of the
constraint matrix (components from the RREF in REVERSED column order) and finds the same dimensions of `G₀` and of its
image on the bits as 34 §3 in the three all-whole cases I ran: 96/62, 481/357, 564/421; and `R34_slice.py` (rule spaces
at the 463 / 930 covered types plus the forced ones, as in 34's runs) gives `dim G₀` 10 139 / 14 026 and **slice sizes
9019 / 12 396 for sl_6 ω_3 / D_5 ω_5, equal to 34's logs** (`R34_logs/slice_sizes.log`).]

**Slice.** `G₀` acts on the bits by translation by its image `L`; with `F` the pivots of an echelon basis of `L`, each
coset `b + L` meets `{b_F = 0}` exactly once [proved; elementary]. `G₀` also acts on the unknown `D`'s (coordinate signs);
this does not matter: if every candidate in the slice has the same bits and the same `D`'s, then `S = G₀·R′` because
`G₀` preserves `S` (it preserves the shapes, the known `D`'s and every rank). The slice is fixed once, from `K₀`; types
certified later are *deduced*, never gauge-fixed again, so no second gauge choice is made. **Sound.**

One point the write-up does not make: for "the true `R` lies in `S`" one needs an arrow basis of the true `B` in which the
off-diagonal coefficients are `±1` **and** `D(T)` equals Rule 32.8's space at the covered types. The `Φ_TU` basis at whole
arrows gives the second by Rule 32.8; the first needs (H-λ) plus Conj. 31.3, and nothing is needed at complement arrows
beyond Conj. 31.3 (their scale is free). The write-up's (H-λ) covers this. Fine.

### 1.2 Local enumeration modulo the local gauge (step 2)

At a pair `p`, `local_gauge` returns the image on `p`'s bits of the sign changes preserving the `D`'s occurring in `p`'s
rows (`D(T)`, `D(W)` for adjacent pairs, only the known ones). **Lemma R34.2 [proved].** The rank of the degree-3 rows of
`p` is invariant under this image: for such `ε`, the rows of `p` with bits `b + Mε` are obtained from those with bits `b`
by multiplying column `(U,V)` by `(−1)^{ε_TU+ε_UV+ε_VW}` and each row by a sign (a P row `p_U − σp_{U0}` becomes, after the
change, proportional to `p_U − σ s_U s_{U0} p_{U0}`; a C row likewise; Z rows and the `D` rows are preserved because `ε`
preserves `D(T)`, `D(W)`). ∎ `enumerate_pair` enumerates `y0 + C`, `C` a complement of `Γ_p` in `span(Γ_p ∪ P)`, where
`y0 + span(P)` (union-find roots of the bits, `projection`) contains the projection of the current solution set (the
union-find alone; residual equations ignored — a superset, fine). Admissible set inside `y0 + span(Γ_p ∪ P)` = (admissible
representatives) `+ Γ_p`; its affine hull is `a_0 + span(Γ_p ∪ diffs)` and the equations are the annihilator of that span.
I checked the reduction loop (`comp` collects the original `b` but pivots the reduced `v`; the span is right) and the bit
ordering of `adm` (position 0 = least significant). **Nothing is excluded that should not be.**

### 1.3 Affine hulls and "pinned"

The hull of a set contains it, so every hull equation holds for every candidate in the slice; a bit constant on the
solution set of a system of valid equations is constant on the candidates. "Pinned" therefore remains a valid conclusion
with non-affine sets (it can only be reached less often). **Sound.** Caveat for the *opposite* kind of claim (next
item and §5): the admissible sets are supersets (modular ranks), so "this set is NOT affine" is not established by the
run.

### 1.4 The rank-interval step (2′)

**Lemma R34.3 [proved].** Let the rows of a pair split as `A ∪ B` with `|B| = δ` rows. Then
`rank(A∪B) − δ ≤ rank A ≤ rank(A∪B)`. For a candidate, `rank(A∪B) = r0 = #3-paths − [q³]C′`; the dropped rows are
`D(T)⊗α_TW` (`d_T` rows) and/or `α_TW⊗D(W)` (`d_W` rows), so `rank A ∈ [r0 − Σ_{X missing} d_X, r0]`. ∎
The code (`process_bounded`) uses `lo = p.r0 − Σ C.dimD[X] for X in p.missing` with `dimD[X] = |N(X)| − [q²]C′_XX` read
from the input, and `admissible_interval` excludes only on `rank mod P > r0` (certain, `rank_P ≤ rank_ℚ`) or on an exact
rank `< lo`. The number of dropped rows equals `d_X` **because the candidates in `S` have `dim D(X) = d_X` by
definition** — this is where the hypothesis "the 2-cycles span `B_2(X,X)`" (so that the true `D(X)` has dimension
`|N(X)| − [q²]C′_XX`) enters for the true `R`; see §5. The local gauge used for these pairs preserves only the *known*
`D`'s of the pair — correct, the unknown rows are absent. Bounded pairs processed once are not re-processed with a
tighter interval when one end becomes known (`bdone`), but are re-processed exactly once both ends are known (weaker,
fine). **Sound.**

### 1.5 Modular ranks

`rank mod p ≤ rank_ℚ` for rational matrices whose denominators are units mod `p` (every minor reduces). `admissible_batch`
(with `EXACT_LOW = True`, set in `34_lib`) and `admissible_interval` use the modular rank only to (a) exclude when it
exceeds `r0` — certain; (b) admit when it lies in the target range — possibly a false admission, which enlarges the
admissible set and weakens the equations; (c) recompute over `ℚ` whenever it is below the lower end modulo both primes.
**Only the safe direction is used for exclusions.** The consequence that the write-up overlooks: the *admissible sets*
are supersets, so "21 admissible sets are NOT affine" is not an exact statement (a false admission can turn a 2-point
set into a 3-point set) — I re-decided this exactly, §2.5.

### 1.6 Random compression (D_5 ω_5)

`Solver._param` with `COMPRESS`: every compressed row is a GF(2) sum of the residual equations assigned to it (each equation
added to 3 random rows; `cur[i,c] += 1`), hence a valid equation. Peeled equations are original equations. The expression
matrix parametrises the solution set of (compressed core ∪ peeled equations), a superset of the true residual solution set;
a root with constant expression is constant on the true set; a contradiction `0 = 1` in the compressed core is a genuine
contradiction. **Sound; can only lose pins and under-report the rank.** The final claim rests on "every bit pinned", not on
the reported freedom, so the compressed run's conclusion is as exact as an uncompressed one *given the code is correct*.

### 1.7 The certificate (step 3)

**Lemma R34.4 [proved] (R31 §5.3).** At an adjacent pair `(T,W)` with `D(W)` known and all bits pinned, let `O` be the
other rows and `Z = {d : d⊗α_TW ∈ span O}`. For every candidate, `r0 = rank(O ∪ D(T)⊗α_TW) = rank O + d_T −
dim(D(T)⊗α ∩ span O)`, and `d ↦ d⊗α_TW` is injective (distinct columns `(U,T)`), so `dim(D(T) ∩ Z) = rank O + d_T − r0
=: m`, a number. If `m = dim Z` then `Z ⊆ D(T)`; if `m = d_T` then `D(T) ⊆ Z`. The same for `(X,T)` with `α_XT⊗D(T)`. ∎
Code (`rounds`): the pairs are `(T,W)`, `W ∈ N(T)` known, and `(X,T)`, `X ∈ N(T)` known; `S.pinned(j)` is required for
every bit of the pair (`pair skipped: bits not pinned` otherwise); `zspace` drops exactly the `("D",T)` rows (none are
present anyway since `D(T)` is unknown) and computes `Z` by an exact left kernel; the sum form requires `dim Lo = d_T`,
the intersection form `dim I = d_T` and `Lo ⊆ I`; out-of-range `m` is counted as an inconsistency. Pinned values are
valid for every candidate in the slice, so the certified `D(T)` is the `D(T)` of every candidate in the slice.
**Sound.** (`zcache` caches `(Z, m)`; both depend only on known `D`'s and pinned bits, which never change. Sound.)

### 1.8 Existence check and completeness of condition (iii)

`summary` recomputes the exact rank (`R31_lib.rank`, Fractions) at every pair joined by 3-paths. Condition (iii) at
pairs *not* joined by 3-paths needs `[q³]C′ = 0` there; the run does not check it. I did: `[q³]C′ = 0` at every pair not
joined by 3-paths in all seven cases (`R34_cartan_vs_r31.py`, log `R34_logs/cartan_vs_r31.log`). Also `[q²]C′ = 0` at
pairs without 2-paths (all seven). So `R′ ∈ S` is complete. [computed]

### 1.9 Resume and checkpoint

* `--resume` (the decisive sl_6 ω_3 run): takes over the certified `D`'s and the pinned bits of the baseline file as facts
  and re-collects every pair containing an unpinned bit. The baseline's residual equations all involve unpinned bits
  (they would otherwise be satisfied or contradictory), so the resumed state carries all the baseline's information.
  **Sound, provided the baseline's deductions were valid.** Two weaknesses: the slice compatibility check is only
  `rec["slice"] == self.slice` (the *size* of `F`; the positions are recomputed deterministically from the same input,
  so this is harmless but not a check); and the code that produced the baseline is not the committed one — the baseline
  ran 11:51–12:20 on 2026-12-02 with the pre-restructuring `34_prop.py` (kept only in the scratchpad,
  `34_parts/34_prop_v1_backup.py`; it differs from the 11:16 commit by the `--bounds` additions) and with a `34_lib.py`
  that was changed afterwards (weight-2 merging at 13:01, compression at 15:47) and is in no commit. The baseline's
  deductions are therefore not reproducible from the repository. My regional test (§2.4) re-derives the decisive step
  with independent code.
* `--load-round0` (the decisive D_5 ω_5 run): the checkpoint was written by the 14:06 run of 2026-12-02 (log `_v2`), whose
  round-0 numbers equal those of the 13:01 run (`_v1`) to the unit (631 802 equations, 586 457 residual, 18 893 pinned,
  394 461 + 15 + 11 644 enumerated); `inputs_sig` enforces the same input options (`--bounds` only; no `--oracle`,
  `--partial`, `--seed-*`, `--no-rule`). The pickled `Solver` state is re-used with the *current* methods. Fine.

### 1.10 Is the input products-free?

* `34_lib.Case` reads only `34_data/cartan_CASE` and `34_data/rule_CASE` (grep of all `34_*.py`; `--oracle` is the only
  other input path of `34_prop`, labelled). `34_verify.py` alone reads `R31_data/rel_*`. `34_flip.py` reads the recon and
  cartan files only.
* Decisive runs (commands in the watchdog headers): baseline `34_prop.py A5_w3 --pred P34_2`; `--resume … --bounds
  --branch 6 --tag bb --pred P34_4`; D_5 ω_5 `--bounds --branch 8 --elim-every 100000 --cap 12 --compress
  --elim-once-per-round --load-round0 … --pred P34_5`, checkpoint from `--bounds --branch 8 --elim-every 100000 --local 4000
  --save-round0 … --pred P34_5`. **No `--oracle`, no `--partial`; `--branch` was given but never triggered** (no
  BRANCHING line; the runs were complete).
* **But "no product of arrows" is too strong for Rule 32.8 at inversion arrows.** `34_rule.py` computes, at every arrow
  with a same-colour inversion (344 of the 930 covered types of D_5 ω_5 have one), the identity component of the
  composite operator `Φ_TU ∘ Φ_UT` in the polynomial representation (`R.comp(Phi(T,U), Phi(U,T))`) — that is the
  product of two (push–pull) arrows, computed in a faithful representation. It reads no stored product and runs no
  `klrw` multiplication, but it is a product computation. Also, `R32_lib.load_case` unpickles the part file *including*
  its stored `products` entry and then discards it (read, not used). And the stored idempotents `g_T` are an input. The
  accurate phrase is: "no stored product and no `klrw` product; Rule 32.8 composes push–pull operators in the polynomial
  representation at inversion arrows" (R32 said the same).

**Verdict on A.** Every step, as coded, is a valid deduction (Lemmas R34.1–R34.4 and §§1.5–1.6), the final state of both
decisive runs is "all `D` certified, all bits pinned, inconsistent 0", and the existence check is complete. The logical
structure of "`S ∩ slice = {R′}`" is therefore sound. What it rests on beyond the logic is the *correctness of the code
that actually ran* (for sl_6 ω_3 partly an unpreserved version); my independent tests of that are in §2.

## §2 Independent recomputations (task B)

All scripts are mine (`checks/R34_*.py`); none imports `34_*`. They read 34's data files as data. Exact arithmetic is
`sage` over `ℚ` or Python `Fraction`; GF(2) systems are solved by `sage` (M4RI). Runs under the watchdog with
`caffeinate -i`; every log cited ends with "# watchdog: exit 0" unless said otherwise.

### 2.1 C′ through degree 3 (B1)

* `R34_cartan.py` implements 26 Lemma 26.1 from its statement only, with a different series formula
  (`1/((1−u)^n R_s R_t) = (1−u)^n / Π_{runs}Π_{j≤k}(1−u^j)`, since `R_s = Π_runs Π_j(1−u^j)/(1−u)^n`), its own bijection
  enumeration and its own degree function from CONVENTIONS §4. **sl_4 ω_2, D_4 ω_1, sl_5 ω_2: arrows, every `[q²]` and
  every `[q³]` entry equal to `34_data/cartan_*`** (180 / 948 / 1126 arrows; Σ[q²] 555 / 3961 / 4832; Σ[q³] 1188 /
  11 636 / 14 350); `q⁰ = δ`, no negative powers, `[q¹] ∈ {0,1}`. [computed; `R34_logs/cartan_{A3_w2,D4_w1,A4_w2}.log`]
* `R34_cartan_vs_r31.py` compares 34's C′ files of **all seven cases** with R31's *product-based* data: arrow lists
  equal; `[q²]C′_TV = #2-paths − dim R(T,V)` at every pair joined by 2-paths (diagonal included; 414 … 138 220 pairs) and
  `[q²] = 0` elsewhere; `[q³]C′ = R31's dim A_3` at every pair joined by 3-paths (576 … 491 348) and **`[q³] = 0` at
  every pair not joined by 3-paths** (so 34's existence check, which only looks at pairs joined by 3-paths, is complete).
  0 mismatches anywhere. [computed; `R34_logs/cartan_vs_r31.log`]

### 2.2 Brute-force determination in the all-whole cases (B2)

`R34_brute.py`: the candidate set `X` of all bit vectors satisfying the shapes with `±1` and `dim A_3 = [q³]C′` at every
pair, with the **stored** `D(T)` (R31_data) at every type. Every pair's admissible set is computed on its **full** local
space modulo its local gauge (all `2^q` coset representatives; `q ≤ 16` sufficed everywhere; one-sided modular ranks,
exact below `r0`), not inside a projection of a current solution — a different procedure from 34's; `G₀` computed as a
kernel (components from RREF in reversed column order). Conclusion test: `b* ∈ X_hull`, `dim X_hull = dim image(G₀)`,
`image(G₀) ⊆ dir X_hull`, and the stored `R` admissible at every pair (exact) — then `X = b* + image(G₀)` exactly.

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 |
|---|---|---|---|
| bits / pairs joined by 3-paths | 420 / 576 | 3488 / 6070 | 4254 / 7894 |
| admissible sets (all affine on the full local space) | 504 | 5542 | 6886 |
| `dim G₀`; image on the bits | 96; 62 | 481; 357 | 564; 421 |
| rank of the hull system; `dim X_hull` | 358; 62 | 3131; 357 | 3833; 421 |
| stored `R`: admissible at every pair (exact) | yes | yes | yes |
| **`X` = one `G₀`-orbit, the orbit of the stored `R`** | **yes** | **yes** | **yes** |

[computed; `R34_logs/brute_{A3_w2,D4_w1,A4_w2}.log`, 3 s / 140 s / 236 s]. The image dimensions equal 34's slice sizes
(62, 357, 421). Controls (`R34_logs/brute_A3_w2_controls.log`): coordinate 5 of the stored `D(0)` negated (non-gauge:
`5` and `0` lie in components of size ≥ 2 of `D(0)` and `D(5)`) → hull system inconsistent; `[q³]C′_(0,31) + 1` → the
stored `R` fails at that pair (the pair carries no bit, so only the existence check sees it — my enumeration does not
flag bit-free pairs; noted as a limitation of my script, irrelevant for the verdict). This is Rule G with exact final
checks, i.e. the all-whole part of 34's claim, independently: **confirmed** in three of the five all-whole cases
(D_5 ω_1, sl_6 ω_2 not run by me).

### 2.3 The two triple-colour reconstructions (B3)

`R34_recon.py` on `recon_A5_w3_bb.json.gz` and `recon_D5_w5.json.gz` (own model and bit reader; logs
`R34_logs/recon_{A5_w3_bb,D5_w5}.log` with the requested 5000-pair samples, and `…_all.log` with **every** pair):

| | sl_6 ω_3 (`bb`) | D_5 ω_5 |
|---|---|---|
| blocks Z / P / C / F; outside the four shapes | 17 586 / 41 072 / 12 292 / 7714; 0 | 37 548 / 69 456 / 19 894 / 9692; 0 |
| `D(T)` known, `dim = |N| − [q²]C′_TT`, independent rows | 1120 / 1120 | 1630 / 1630 |
| `D(T)` = Rule 32.8's input at the covered types | 463 / 463 | 930 / 930 |
| `dim A_3 = [q³]C′`, exact (sage over ℚ): 5000 random pairs | 5000 / 5000 | 5000 / 5000 |
| … and **all** pairs joined by 3-paths | **258 890 / 258 890** | **491 348 / 491 348** |
| sign equations (off-diagonal + diagonal RREF entries) | 87 600 + 11 402 | 148 092 + 20 630 |
| mod-2 rank of the off-diagonal rows alone (`rank_2 M`, 34 §1.5) | 12 652 = 13 772 − 1120 | 19 724 = 21 354 − 1630 |
| GF(2) system in the arrow signs | consistent, rank 12 652 | consistent, rank 19 724 |
| `ε` applied, every block compared **exactly** with R31's stored block | 78 664 off-diag. + 1120 diag. equal | 136 590 + 1630 equal |

So **existence (`R′ ∈ S`), equality with the stored `R` up to an arrow sign change (5924 resp. 10 218 arrows flipped),
and the uniqueness of the `±1` normalisation (34 §1.5: `rank_2 M = #arrows − #types`) are confirmed independently.**
The last block-by-block comparison alone decides equality (the GF(2) solve only produces `ε`). Checker controls on
sl_4 ω_2 (`--flip 17`, `--flipD 0`): both give an inconsistent system and failing pairs. [computed]

### 2.4 Uniqueness on a region (B4)

**Design.** `R34_region.py` (own code). Σ = the 28 types whose `D(T)` the baseline left unknown (27 whole, the
complement 1031). **Free:** every sign bit of a 2-path block touching Σ (`{T,V,U,U_0} ∩ Σ ≠ ∅`), plus the 858 bits the
baseline left unpinned (60 of them are not in such blocks): **7132 free bits**; and `D(X)` for `X ∈ Σ`. **Fixed** at the
complete reconstruction `R′` (`recon_A5_w3_bb`): the other 80 468 bits and all other 1092 `D`'s. Question: is there a
solution of (i)–(iii) other than `R′` up to the gauge `H` (arrow sign changes fixing every fixed bit and preserving every
fixed `D`)?
**Method.** (1) Every pair whose rows contain a free bit: its own local gauge `Γ_p` (sign changes fixing the pair's
fixed bits and preserving its known `D`'s), all `2^q` coset representatives of the *full* free local space (`q ≤ 10`
first; larger pairs afterwards inside the projection of the current solution space); exact condition `rank = r0` at
pairs with known `D`'s, the rank interval (Lemma R34.3) at pairs adjacent to Σ; one-sided modular ranks, exact below
the target; affine hulls. (2) Own GF(2) solve (sage) over the free bits; compare the solution space with `R′ + image(H)`
(`H` computed as a kernel over all 13 772 arrows). (3) If the signs are unique up to `H`: `D(X)`, `X ∈ Σ`, by my own
certificate (Lemma R34.4: `Z` from an exact left kernel; lower bound `Σ{Z : m = dim Z}`; iterated), compared with `R′`;
then every pair involving a `D(X)` checked exactly. This re-derives the decisive step of 34 (from the stall to
completion) with independent code, on a region eight times larger than the 858 bits that step pinned.

**Result, sl_6 ω_3** [computed; `R34_logs/region_A5_w3_r0.log`, 231 s, 1.6 GB; two earlier attempts of mine stopped /
killed for speed and memory, logs kept with the reason in their names]:
* 31 028 pairs contain a free bit: 30 386 with known `D`'s (exact condition), **642 adjacent to Σ (rank interval —
  the same 642 pairs as 34's "waiting" pairs)**; 30 762 enumerated on the full local space (`q ≤ 10`), 266 more inside
  the projection of the solution space; **every admissible set affine**; 53 400 equations, consistent;
* the solution space of the 7132 free bits has dimension **362 = dim image(H)** (`H` of dimension 1482), `image(H)`
  lies in its direction space, `R′` satisfies every equation: **the signs in the region are unique up to `H`, equal to
  `R′`'s**;
* my certificate then determines **all 28 `D(X)`, `X ∈ Σ`, in one iteration (sum form), each equal to `R′`'s**, and all
  642 pairs involving them hold exactly.

**Larger region, radius 1** [computed; `R34_logs/region_A5_w3_r1.log`, `--radius 1 --slice-refine`, 1004 s, 3.1 GB]:
free = all **29 244** bits of blocks touching Σ ∪ N(Σ) (182 types; a third of all bits) and the 28 `D(X)`; 102 402
pairs with a free bit (642 interval), 2632 of them inside the projection; 229 328 equations, consistent; solution
space **1500 = dim image(H)** (`H` of dim 2620) already before refinement; in the slice of `H` all 29 244 bits pinned and
all 28 `D`'s certified in one round (sum form), equal to `R′`'s; all 642 pairs involving them exact; `R′` violates no
equation. **`R′` is the only solution up to gauge in this region as well.**

**So no solution of (i)–(iii) other than `R′` (up to gauge) differs from `R′` only in the bits touching the 28 stall
types and their neighbours and in the 28 stall types' diagonal spaces.** This independently confirms the decisive step of 34 (the rank-interval step
closing the stall) and the soundness of its outcome on that region. It does *not* exclude a second candidate that
differs from `R′` also outside the region; global uniqueness rests on 34's runs (whose steps are all valid, §1).

**D_5 ω_5 region.** Σ = the 131 types whose `D(T)` 34's decisive run certified only in rounds 2–3 (Dsrc of
`recon_D5_w5`; **all 76 complement types** and 55 whole types); free: all 34 264 bits of blocks touching Σ and the 131
`D`'s; fixed: the other 113 828 bits and 1499 `D`'s at `R′`. First run (log
`R34_logs/region_D5_w5_r2_v1_killed_mem_gauge.log`, killed by the watchdog at 4.26 GB in the gauge step): 180 188 pairs
with a free bit — 177 088 exact, **3100 rank-interval pairs (= 34's "still waiting 3100" after its round 1)** —, 32
admissible sets non-affine on the full local space, 1328 pairs done inside the projection, 258 752 equations,
consistent, `R′` violates none; solution space of the free bits of dimension 1925. Rerun with a memory fix (log
`R34_logs/region_D5_w5_r2.log`, 1811 s, 3.8 GB; identical numbers up to there): `H` of dimension 3545, **image on the free
bits of dimension 1915**, contained in the direction space. So **one pass of exact + rank-interval equations leaves 10
dimensions of sign freedom beyond the gauge** — exactly as in 34's own run, where 252 bits were still unpinned after its
round 1 and were pinned only after more `D`'s had been certified. With `R′`'s bits my certificate (sum form only, in
that run) determines 129 of the 131 `D`'s (all equal to `R′`'s); the other two need the intersection form (34 used it
for 2 types in its round 2). The test therefore has to iterate like 34's rounds (gauge slice for `H`, pinned bits,
certificate in both forms, re-processing of the interval pairs): implemented as `--slice-refine`, run from the saved
equations of that run.

**Result, D_5 ω_5** [computed; `R34_logs/region_D5_w5_r2_slicerefine.log`, 473 s, 3.5 GB; equations from
`region_D5_w5_r2.log` via a pickle in the scratchpad]: slice of `H` = 1915 free bits fixed at `R′`'s values (every
`H`-orbit meets it once); then
* round 1: solution space of dimension 10, 34 108 / 34 264 free bits pinned; **121 `D`'s certified**; 2886 pairs
  re-processed (exact or tighter interval) inside the projection;
* round 2: **solution space of dimension 0** (all 34 264 bits pinned); **the last 10 `D`'s certified**; 260 pairs
  re-processed; round 3: nothing new;
* end: consistent, `R′` satisfies all 373 663 equations, **all 131 `D`'s certified and equal to `R′`'s**, all 3100 pairs
  involving them hold exactly with `R′`'s bits; no certificate inconsistency.

(The counts 121 and 10 coincide with 34's rounds 2 and 3 — expected, since the region is exactly what 34 still had open
after its round 1 — but they come from independent code.) **So in D_5 ω_5, no solution of (i)–(iii) other than `R′` up
to gauge differs from `R′` only in the 34 264 bits touching the 131 types certified last (all 76 complement types among
them) and in their 131 diagonal spaces.** Same caveat as for sl_6 ω_3: this is uniqueness on a region, not globally.

### 2.5 The non-affine admissible sets of D_5 ω_5, decided exactly

34 reports 21 non-affine admissible sets at D_5 ω_5 (log lists ten pairs), found with one-sided modular ranks inside the
then-current projection — so, as computed, they could be artefacts of a false modular admission (§1.5). `R34_nonaff.py`
recomputes, at the ten listed pairs, the admissible set on the **full** local space modulo the local gauge with an
**exact** rank over `ℚ` for every coset representative (`D`'s from the reconstruction, = stored up to signs): at all ten
— (135,136), (136,135), (136,279), (279,136), (650,651), (651,650), (651,854), (854,651), (1388,1395), (1388,1400) —
**exactly 3 admissible classes** in a quotient of dimension 10–11 (22–24 bits, local gauge 12–13), affine span of
dimension 2: **not affine, exactly**, and the reconstruction's bits are among the three. [computed;
`R34_logs/nonaff_D5_w5.log`] So P34.5(e) failed genuinely and "the sign condition is not a GF(2)-linear system at
D_5 ω_5" is right — for the per-pair admissible sets (R31's sense of "linearity"). The other 11 sets were not listed in
the log and were not re-decided.

### 2.6 Scale numbers of D_6 ω_6 (§5 of 34)

From `29_data/arrows_D6_w6.json.gz` (read-only; 357 565 unordered arrows, all of multiplicity 1, one component): 32 948
types, **715 130 ordered arrows, maximal degree 139, Σ deg² = 19 436 234 2-paths, Σ_{U→V} deg U · deg V = 537 760 380
3-paths**; with the whole types at indices `0 … 22 763` (`types_D6_w6.json.gz`: 22 764 whole, 10 166 `new`, 18
`new_laurent` = 32 948), **248 covered types**. All equal to 34's numbers. [computed; console, from the stored files] The
index convention (whole types first in the arrow file) I did not trace either; the counts of the type file are
consistent with it.

## §3 Controls and predictions (task C)

### 3.1 Which controls are real

| control (34 §6) | what it tests | verdict |
|---|---|---|
| verifier: one bit of `R′` flipped / one 2-cycle sign in `D′(T)` (sl_4 ω_2) | `34_verify.py` only | real for the verifier; console runs, **no log** — by the author's word |
| single-flip rigidity (`34_flip.py`) on the finished reconstructions | that no candidate lies at Hamming distance one (one bit, or one 2-cycle sign of one `D(T)`) from `R′`; direct exact ranks | real but **weak for uniqueness**: it tests neither the propagation's deductions nor the verifier; a second candidate far from `R′` would not be found. D_4 ω_1 run not logged |
| wrong `[q³]C′` at (5,3) sl_5 ω_2, at (1003,2) sl_6 ω_3 | that an inconsistent input is reported (empty admissible set) | real, detected (round 0); a mild test — almost any check sees a pair with no admissible assignment |
| "wrong" `D(0)`, 2-cycle (0,2), sl_5 ω_2 | — | **vacuous: a gauge change of the input.** Verified with my own parity criterion (`R34_gauge.py`, log `R34_logs/gauge_controls.log`): `{0}` is a singleton component of `D(2)`, the system is consistent → the seeded input is `ε·`(input) for an arrow sign change `ε`, so the run must output `ε·R` (it did). The author's reasoning is right |
| non-gauge `D(0)`, 2-cycle (0,18), sl_5 ω_2 | detection of a genuine diagonal error | real; my criterion: not a gauge change (0 ∈ {0,1,59} at 18; 18 ∈ {2,7,18,31,55,58,82} at 0); detected in round 0 |
| non-gauge `D(7)`, 2-cycle (7,17), sl_6 ω_3, with `--bounds` | the same, next to unknown types | real; my criterion confirms non-gauge; detected only in round 1, massively |
| P34.3(i) as written, `D(2)`, 2-cycle (2,7), sl_6 ω_3 | — | gauge change (my criterion agrees: `{2}` singleton at 7); not run |
| P34.3(iii) `--no-rule`; wrong-input controls at D_5 ω_5 | — | not run (stated in 34) |

Missing and useful: a control that the *rank-interval step* (the decisive one) does not pin a wrong value — e.g. the
P34.4 resume with one seeded wrong `D` among the 1092 certified ones; the (7,17) run (with `--bounds`, from scratch) is
the closest and was detected. No control on D_5 ω_5 other than single flips.

### 3.2 Which predictions are verifiably recorded before their runs

Read-only `git log`/`git show` on the prediction files (`34_data/pred_P34_*.txt`) and the logs; all six prediction files
have the same SHA-256 in every commit since their first one (equal to the hashes quoted in 34), and every `--pred` run log
prints the SHA-256 of the file at its start. File modification times: P34.1 09:44:43, P34.2 09:52:34, P34.3 10:44:24,
P34.4 12:24:22, P34.5 12:25:52 (2026-12-02), P34.6 12:40:31 (2026-12-03).

| prediction | first commit containing it | runs it predicts | verifiable before the runs? |
|---|---|---|---|
| P34.1 | f41fda0, 12-02 10:01 | A3_w2 (finding case), A4_w2, D4_w1, D5_w1 at 09:50–09:52; A5_w2 at 10:36 | **only for sl_6 ω_2** by git; the other three logs are in the same commit (hash in their headers: author's word that logs are authentic) |
| P34.2 | f41fda0, 10:01 | every A5_w3 propagation (first start 10:43:56) | **yes** |
| P34.3 | 6643953, 11:16 | the controls (12-03) | **yes** |
| P34.4 | e5b750b, 15:20 | the `bb` run 12:24:22 | no — the file's mtime is the run's start second; hash in the run log only |
| P34.5 | e5b750b, 15:20 | `rule D5_w5` 12:25:52, first D5_w5 propagation 13:01:25 | no — mtime equals the rule run's start second; the hash is in the 13:01 log header, before any propagation output |
| P34.6 | 1b93cae, 12-03 13:16 | (a) 12:40:39, (d) 12:41, (b) 12:41:32, (c) 14:07:11 | **(b), (c) yes** (at 13:16 the (7,17) log held only its header lines; (c) started later); (a) hash in the log only; **(d) no record at all** (`34_flip.py` takes no `--pred`) |

**Reporting of failures.** P34.2(b) failure (stall at sl_6 ω_3) and P34.5(e) failure (non-affine sets) are reported
prominently and fairly; I confirmed the latter exactly (§2.5). Two omissions: (1) **P34.2 was never tested at D_5 ω_5**
(every D_5 ω_5 run used `--bounds`); the write-up gives the P34.2 outcome "for sl_6 ω_3" but does not say that the
D_5 ω_5 half of P34.2 (the baseline procedure) was abandoned untested, nor its `--no-rule` control; (2) P34.3(i) is called
"void"; by its own text ("prediction: detected", with the gauge caveat) the automatic choice would *not* have been
detected — "not run; as written it would have failed for a reason the prediction itself anticipated" is more accurate.
P34.4 "held in a stronger form": acceptable (the prediction allowed `--bounds` to pin some freedom).

**The clock-time corrections.** 34 discloses two (P34.2: first text said "about 10:25"; P34.4: first hash `2b975c61…`,
"about 12:45"). The current files and every run log that names them carry the corrected texts' hashes, so the runs used
the corrected files, and the corrections can only have touched the stated time if the author's description is right;
the uncorrected versions were never committed or hashed in a log, so that is the author's word. I find no third
correction in the record (the mtimes agree with the times stated in 34 to the minute). The P34.4 and P34.5 files were
last written in the same second as the run they precede started — consistent with "written, then launched", but it
means "before" is by seconds and only by the author's word.

## §4 Cross-check with front 37 (task D)

`R34_x37.py`: 37's records `37_data/rule_CASE.json.gz` give, at every whole pair `(T,V)` (`T`, `V`, all middles whole),
the middles and the coordinates `X(U)` of the 2-paths in a basis of `B_2(T,V)` (Φ normalisation); `R_37(T,V)` = left
kernel. For every P/C block one sign equation per coefficient against 34's bits, one GF(2) solve over all arrows, then
`ε` applied to `R′` and every block compared exactly.

| | sl_6 ω_3 (`recon_A5_w3_bb`) | D_5 ω_5 |
|---|---|---|
| whole pairs in 37's file | 56 028 (P 29 176, Z 12 932, F 6316, C 7604) | 113 296 (P 56 564, Z 33 014, F 8632, C 15 086) |
| middles equal; dimension = 34's shape; coefficients `±1` | all | all |
| one global arrow sign change | exists (rank 10 523) | exists (rank 17 830) |
| blocks equal after `ε` (exact) | **56 028 / 56 028** | **113 296 / 113 296** |

**Agreement, no disagreement.** [computed; `R34_logs/x37_{A5_w3,D5_w5}.log`] Since 34's `R′` equals the stored `R` up to
signs (§2.3), this also says 37's rule equals the stored `R` up to one sign change at these pairs (37 claims equality
with signs included in the Φ normalisation; my test is the weaker "up to signs"). Neither front is ground truth; the two
methods are independent in their inputs (34: `C′` and Rule 32.8 at covered types; 37: push–pull coordinates).

## §5 Wording and consequences (task E)

1. **"determined … by the product-free input" (§0, status row).** In the sense of 34 §1.4 (`S ∩ slice` is one point) the
   statement is right as a computation, conditional on the code that ran (§1, §2.4). "Product-free" is too strong in one
   place: at inversion arrows Rule 32.8 is evaluated as the identity component of `Φ_TU ∘ Φ_UT` in the polynomial
   representation (`34_rule.py`), i.e. a product of two push–pull arrows computed in a faithful representation (344 of
   the 930 covered types of D_5 ω_5 involve such arrows); the stored idempotents `g_T` are an input; the part pickle is
   loaded with its products (discarded). Accurate: "no stored product and no `klrw` multiplication".
2. **"S is a single orbit of the arrow-sign group".** Only the subgroup `G₀` preserving Rule 32.8's spaces acts on `S`;
   "any two elements of `S` differ by an arrow sign change (necessarily in `G₀`)" is the precise form. Harmless.
3. **"exact".** The D_5 ω_5 conclusion is exact given completion (compression only loses pins; §1.6) — the write-up's
   argument (§4.4 "In which sense") is correct. But "21 admissible sets were NOT affine" was, as computed, a statement
   about modular supersets and not exact; I confirmed it exactly at the ten listed pairs (§2.5). The other eleven remain
   as computed.
4. **Rule G, "not assumed; decided".** Correct: no step assumes that the degree-3 numbers determine the signs.
   "Confirmed globally in both triple-colour cases" follows from the joint result by a one-line argument the write-up
   should give: if `b` has the same `D`'s as `R′` everywhere and lies in `S`, then `b = g·R′` with `g ∈ G₀`, and `g`
   preserves every `D(T)` of `R′` (both have the same `D`'s), so the sign set with all `D` fixed is one orbit of the group
   preserving all `D`'s — Rule G with `R′`'s (= stored up to signs) diagonal spaces. "Its linearity fails at D_5 ω_5":
   **confirmed exactly** (§2.5), in R31's sense (per-pair admissible sets are not affine). In the triple-colour sl_6 ω_3
   every enumerated set was affine (not re-checked exactly by me).
5. **The conjectural inputs are not completely listed in §8.** §8 names Conj. 31.3, `dim A_3 = [q³]C′`, Rule 32.8 beyond
   the computed cases. Also used for "the true `R` lies in `S`":
   (a) **(H-λ)**, the compatibility of the Φ normalisation of the whole arrows with the `±1` normalisation (named in §2 and
   §7, missing from §8);
   (b) **the 2-cycles span `B_2(T,T)`** at every type not covered by Rule 32.8 — this is what makes the true `D(T)` have
   dimension `|N(T)| − [q²]C′_TT`, used in the definition of `S`, in the rank interval (number of dropped rows) and in the
   certificate (`d_T`). At covered types Rule 32.8's certificate proves it; elsewhere it is not stated. It holds
   numerically in all seven cases (my comparison of `[q²]C′_TT` with `#2-cycles − dim D_stored(T)` at every type,
   `R34_cartan_vs_r31.log`);
   (c) **positivity and `[q¹]C′ ≤ 1`**: `B` positively graded with `B_0 = ⊕ k e_T` (`[q⁰]C′ = δ`, no negative powers) so that
   the arrows are `{[q¹]C′ = 1}` with one arrow per pair — needed for the quiver, for the torus description of the gauge
   (§1.1 "since `dim e_T V e_U ≤ 1`") and for (F5); computed in the seven cases, not proved in general (front 38 works on
   it);
   (d) Rule 32.8's own inputs (H3): Prop. 32.4 for inversion-free arrows (proved), `Φ_TU ≠ 0` at inversion arrows
   (computed), the stored `g_T`, Lemma 32.0 — §2 lists (H3), §8 lists only "Rule 32.8 beyond the computed cases".
   The certificate (step 3) needs nothing beyond (H2) and (b). The uniqueness computation itself needs none of these
   (it is about `S` as defined), but it needs the code to be right.
6. **"resumed the baseline run's deductions" (§4.2).** Logically sound (§1.9). A from-scratch run was not *logically*
   needed, but it is needed for *reproducibility*: the baseline's code (pre-restructuring `34_prop.py`, kept only in
   the scratchpad; a `34_lib.py` changed twice afterwards and never committed in that form) is not in the repository, so
   the deductions on which the sl_6 ω_3 result rests (86 742 pinned bits, 609 certified `D`'s) cannot be regenerated from
   the committed code. 34 lists the from-scratch run as "not done"; it should say why it matters.
7. **Cost estimate for D_6 ω_6.** All counts check (§2.6). The timing statements are estimates: the D_5 ω_5 run's CPU
   time was not logged (wall 15 011 s, mostly sleep); "≈ 1.5 CPU-hours" is the author's reconstruction. The elimination
   bound "`(10^6)²` bits = 125 GB" assumes ~10⁶ residual roots, an extrapolation. Reasonable as an order of magnitude.
   (Status row 37 quotes "front 34's global propagation needed 4.2 h" — that is wall time including sleep.)
8. **Numerical slips** (all minor): §4.1 "Round 0 … after elimination of the residual system 85 981 of the 87 600 bits
   pinned" — the log has **54 537** pinned after round 0; 85 981 is after round 1 (deferred pairs and 3932 newly usable
   pairs included). §4.4 "21 of the **426 838** exact admissible sets (plus 12 574 bounded ones)" — 426 838 = 414 264
   exact + 12 574 bounded; it should read "21 of the 414 264 exact admissible sets". §3 "the slice sizes … are R31's
   gauge-image dimensions" — I confirm 62, 357, 421 with my own `G₀`.

## §6 Other findings (task F)

* **Rule 32.8's evaluation is sound by its certificate.** `34_rule.py` evaluates the identity components at
  `|N(T)| + 8` random integer points; the evaluated rank is a lower bound of the functional rank, which is at most
  `dim B_2(T,T)` (Lemma 32.0), so `rank = dim B_2(T,T)` forces equality everywhere and the evaluated kernel is the true
  `D(T)`. Good design; I note it because it is the reason no exact symbolic kernel is needed.
* **`34_verify.py` ran under plain `python3`**, so its GF(2) elimination used the bitset fallback of `Solver._param`
  (exact). Fine; my own solve agrees.
* **Slice check on resume** compares only the size of `F` (§1.9).
* **`free_dim` with compression is an upper bound** (documented); irrelevant for the final claims.
* **Flip controls without `--pred`**: P34.6(d) has no recorded link between prediction and run (§3.2).
* **My own limitation**: `R34_brute.py` skips bit-free pairs in the enumeration (they are covered only by the final
  existence check); harmless for its verdicts, as the control shows.

## §7 Errors and weaknesses, ranked

1. **(Moderate — reproducibility of the decisive sl_6 ω_3 run.)** The sl_6 ω_3 result rests, through `--resume`, on
   deductions made by code that is not in the repository (pre-restructuring `34_prop.py` in the scratchpad only; an
   intermediate `34_lib.py` never committed). Logically valid if that code was right; not regenerable. Mitigated by my
   regional test (§2.4) and by the independent existence/equality checks (§2.3).
2. **(Moderate — incomplete list of hypotheses.)** §8 omits (H-λ), "the 2-cycles span `B_2(T,T)`" at uncovered types
   (used for `dim D(T)` in `S`, in step 2′ and in the certificate), positivity / `[q¹]C′ ≤ 1`, and Rule 32.8's own inputs
   (§5.5).
3. **(Minor–moderate — "product-free".)** Rule 32.8 at inversion arrows composes two push–pull operators in the
   polynomial representation (§5.1).
4. **(Minor — exactness of the non-affine claim.)** As computed, "21 non-affine sets" came from one-sided modular ranks;
   now confirmed exactly at 10 of them (§2.5).
5. **(Minor — prediction bookkeeping.)** P34.2's D_5 ω_5 half silently untested; P34.3(i) "void" generous; P34.6(d) and
   three P34.1 cases without a verifiable record; clock-time corrections by the author's word (§3.2).
6. **(Minor — numbers.)** §4.1's 85 981 (after round 1, not round 0); §4.4's 426 838 (double count) (§5.8).
7. **(Minor — controls.)** Single flips test only local rigidity of `R′`; no wrong-input control at D_5 ω_5; no
   `--no-rule` control (§3.1).

No mathematical error was found in the deduction: every step is valid (§1), and every number I recomputed agrees.

## §8 Repair list for the author

1. State the conclusion of §§0, 4.2, 4.4 and the status row as: "`S ∩ slice = {R′}` was computed (code of
   `34_prop.py`/`34_lib.py`; for sl_6 ω_3 partly an earlier version, see …)"; and either (a) run sl_6 ω_3 from scratch
   with `--bounds` and the committed code, or (b) commit the baseline's code version (`34_parts/34_prop_v1_backup.py`
   and the matching `34_lib.py`, if recoverable) and say that the intermediate lib version is lost.
2. Add to §8 "Conjectural inputs" (and §0's "what is assumed"): (H-λ); "the 2-cycles at `T` span `B_2(T,T)`" at every
   type not covered by Rule 32.8 (true numerically in the seven cases); positivity with `[q⁰]C′ = δ` and `[q¹]C′ ≤ 1`;
   Rule 32.8's inputs (Prop. 32.4, `Φ ≠ 0` at inversion arrows, the stored `g_T`).
3. Replace "products-free / no product of arrows" by "no stored product and no `klrw` multiplication; at inversion
   arrows Rule 32.8 composes `Φ_TU Φ_UT` in the polynomial representation" (§§1.4, 2, 7, status row).
4. §4.4 / §0: say that the non-affine sets were found with one-sided modular ranks, and cite the exact confirmation
   (R34 §2.5) or re-decide them exactly; correct "426 838" to "414 264".
5. §4.1: "after round 0: 54 537 pinned; after round 1: 85 981".
6. Give the one-line corollary for "Rule G confirmed globally" (§5.4 of this report).
7. Predictions: state that P34.2 was not tested at D_5 ω_5 (procedure changed before any D_5 ω_5 propagation); call
   P34.3(i) "not run; as written it would not have been detected (gauge change)"; record P34.6(d)'s link to its run
   (or say there is none); note which predictions are verifiable by git and which by the log hash only.
8. §6: describe the single-flip runs as a rigidity test of `R′`, not of the procedure; log the D_4 ω_1 flip run and the
   verifier controls (currently "console run, not logged").
9. Optional: a wrong-`D` control at D_5 ω_5 and the `--no-rule` control (cheap: round 0 only).

## §9 What I verified independently, and what I could not check

**Independently (own code, exact):** C′ mod `q⁴` (three cases from the states; all seven against product data);
`[q³] = 0` off 3-path pairs; `rank_2 M` (both triple-colour cases); the all-whole determination with stored `D`'s (three
cases: one orbit, the stored one); existence of `R′` at every pair and its equality with the stored `R` up to an arrow
sign change (both triple-colour cases); non-affineness at ten D_5 ω_5 pairs; the gauge status of every seeded-`D`
control; agreement with front 37 at all whole pairs; the D_6 ω_6 counts; the soundness of each step (proofs, §1);
regional uniqueness (§2.4: sl_6 ω_3 around the 28 stall types, radius 0 and 1; D_5 ω_5 around the 131 types certified
last); 34's slice sizes 9019 / 12 396.
**With the author's data only:** uniqueness on all of sl_6 ω_3 and D_5 ω_5 outside my regions (the author's runs); the
all-whole cases D_5 ω_1 and sl_6 ω_2; the remaining eleven non-affine sets; P34.1 for three cases, P34.4, P34.5.
**Not checked:** the baseline's lost `34_lib.py` version; the D_4 ω_1 flip run and the verifier controls (no logs);
the type-index convention of `29_data/arrows_D6_w6`; the CPU-time figures of §5.

## §10 Files and rules

Scripts (new, mine): `checks/R34_cartan.py`, `R34_cartan_vs_r31.py`, `R34_lib.py`, `R34_brute.py`, `R34_recon.py`,
`R34_region.py`, `R34_nonaff.py`, `R34_gauge.py`, `R34_slice.py`, `R34_x37.py`. Logs: `checks/R34_logs/`
(`cartan_*.log`, `cartan_vs_r31.log`, `brute_*.log`, `recon_*.log`, `region_*.log`, `nonaff_D5_w5.log`,
`gauge_controls.log`, `slice_sizes.log`, `x37_*.log`). Data: `checks/R34_data/cartan_{A3_w2,D4_w1,A4_w2}.json.gz`.
Scratch (session scratchpad): two small sizing scripts (`R34_edist.py`, `R34_regsize.py`) and
`R34_parts/eqs_D5_w5_r2.pkl` (5 MB, the D_5 ω_5 region's equations; regenerable with `--save-eqs`). Git: read-only
`git log` / `git show` only. No file of another front edited. Rules: none broken that I know of. Stopped or killed runs
of mine are kept with the reason in the name (`region_A5_w3_r0_v1_stopped_qmax16_slow.log`,
`region_A5_w3_r0_v2_killed_mem_sparse_kernel.log`, `region_D5_w5_r2_v1_killed_mem_gauge.log`); two light checks
(`R34_gauge.py`, `R34_slice.py`, about a minute each) ran beside one heavy job of mine; the scripts `R34_region.py` and
`R34_lib.py` were edited between runs (each log's command line names the mode used).



