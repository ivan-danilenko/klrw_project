# 34. Joint propagation of the quadratic relations (front 34)

## RESUME NOTES (keep current)

- (Times below: clock times of the machine, checked against the watchdog headers of the logs.)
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
- ~10:58 third start, RUNNING: prop + verify A5_w3 (`python3 proofs/checks/22_watch.py --mem-gb 6 --timeout 14400 --log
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

**Input** (products-free): (i) `C′` mod `q^4` for all pairs of types (`34_cartan.py`, R26b's series code, imported
read-only; types = integer combinations of states from `26_data/terms_CASE.json`); arrows = `{[q^1]C′ = 1}` (checked equal
to the part files' arrow list in `34_rule.py`); (ii) the shapes from `(k, [q^2]C′)` with all off-diagonal coefficients
`±1` (Conj. 31.3); (iii) `D_rule(T)` at the covered types (`34_rule.py`: Rule 32.8 with R32's certificate
`rank(Id) = dim B_2(T,T)`; uses the states and the stored idempotents `g_T` of the whole types, no product of arrows);
`D(T) = 0` / `D(T) = ℚ^{N(T)}` where `dim D(T) = |N(T)| − [q^2]C′_TT` forces it.

**Hypotheses used** (H1) Conj. 31.3 (shapes and the existence of the `±1` normalisation) — computed in the seven cases,
conjectural in general; (H2) `dim A_3 = [q^3]C′` at every pair, i.e. `B` agrees with its quadratic algebra in degree 3
numerically — computed in the seven cases (31 §2.2, R31 §6), conjectural in general (it would follow from Koszulity);
(H3) Rule 32.8 at covered types: proved for inversion-free arrows given the push–pull description of the arrows, with
`Φ_TU ≠ 0` computed at inversion arrows, P32.2 certified type by type (R32 §4); (H-λ) the push–pull normalisation `Φ_TU`
of the arrows between whole types is compatible with the `±1` normalisation (`λ = 1`, computed, R32 §3). Rule G is
**not** a hypothesis here: the procedure does not assume that the degree-3 numbers determine the signs, it tests it.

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
a products-free version of Rule G (R31's runs used the stored `D(T)` and measured the signs relative to the truth; here the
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
**Outcome of P34.1: held in all four test cases** ((a)–(e); and in the finding case sl_4 ω_2). In particular **Rule G
holds globally on sl_6 ω_2** (first test there; R31 had four cases): with the `D(T)` from the states, the degree-3 numbers
pin all 29 328 sign bits up to the 2323-dimensional diagonal-preserving gauge. "Admissible sets affine" here is on the
domain actually enumerated (the current projection of the solution set, modulo the local gauge), not on the full space of
each pair's bits; for pairs enumerated while few bits were pinned this is the full space modulo gauge.
Verifier controls (sl_4 ω_2): one bit of `R′` flipped → 32 inconsistent equations; one 2-cycle sign flipped in `D′(0)`
→ 3; both reported as mismatches. Single-flip rigidity of the reconstruction (`34_flip.py D4_w1`): 300 / 300 random bit
flips and 116 / 116 single 2-cycle sign flips change some `dim A_3` (direct exact ranks, not the solver).

## Predictions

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
* **P34.3** (negative controls; written 2026-12-02 10:44, file `checks/34_data/pred_P34_3.txt`, SHA-256
  `d812c19a4f2cf3edf1b96560349b082d76c70f1e9dc178c0b46660aa48ed67a9`; written 20 s after the start of the main sl_6 ω_3
  run, whose output had not been read; before any control run): on sl_6 ω_3 (i) `--seed-wrong-D 2` (one 2-cycle sign
  flipped in the rule space of the covered type 2, next to unknown types) is detected as an inconsistency; (ii)
  `--seed-wrong-c3 1003,2` (`[q^3]C′` + 1 at a non-adjacent pair from a complement type) is detected; (iii) `--no-rule`
  stalls with ≥ 1000 types unknown; (iv) `34_flip.py` on the reconstruction: every sampled single bit flip and single
  2-cycle sign flip changes some `dim A_3`. The same (i), (ii), (iv) for D_5 ω_5 with the analogous choices.
