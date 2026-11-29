# 22 — A production pipeline for the cup brane: an explicit, verified projective resolution

## RESUME NOTES (keep at the top; saved after every result)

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
    sage -python 22_load.py 22_data/brane_A3_w2.json.gz --klrw      # re-verify from the file alone; klrw complex
    sage -python 22_unknot.py 22_data/brane_A3_w2.json.gz           # Hom(cup, cap) = the unknot, as bridge_links does

* `22_brane.py TYPE RANK NODE` — the pipeline (`TYPE` in A, D, E; `NODE` a minuscule node). Output:
  `22_data/brane_<T><rank>_w<node>.json.gz` (the whole brane: every projective with its state and equivariant degree,
  every term of the differential, envelopes included) and `22_data/summary_<tag>.json` (timings, statistics, what was
  verified, or the failure: stage, violated hypothesis, vertex). Exit code 2 on any violated hypothesis.
  Useful options: `--check all|N` (D² check at all sources / N per envelope), `--h0 module|whole` (Singular test that
  the brane resolves the simple module L), `--negctrl`, `--chains FILE` (chains of a stored 15 brane), `--piece H`
  (only total homological degree ≤ H), `--levels a:b` (only the envelopes with `a ≤ |J_k| ≤ b`), `--max-order N`,
  `--edges k->m,…` (only some first-order components), `--workers W` (forked processes, pairs of one order in
  parallel), `--bound M` (try a restricted ansatz first; the complete one is the fallback). Full list: the docstring.
  For more than 8 elements use `--workers 3 --bound 4` and the watchdog.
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
    `λ·ρ_p` with `λ = λ_min` (descent from the default run's generators to the least admissible divisor on every edge, as
    R20 did with 12's `λ`). When it succeeds this is a polynomial brane with generators `λ_min ρ_p`; over `ℚ[r,t,u]`
    success is **not** guaranteed (the envelopes have torsion homology, 20 §1.4), and a failure is reported.
  * The summary and the file say which was run. Over a field with non-zero parameter values (by 20 Lemma 1.1:
    a field whose unit group is divisible, e.g. algebraically closed, for fully homogeneous data; "parameters 1" below
    means ℚ with all parameters 1, and exactness over ℚ is the same as over ℚ̄) the brane is a projective resolution of
    the simple module `L` (20 §5) — [computed] case by case (`--h0`), [conjectured] in general (20 Conj. 7.2); over the
    polynomial ring it has torsion homology (20 §1.4), and over the Laurent ring `H_0` is free of rank one at each state
    of `L`'s class (simple only after base change to such a field; R20 §A.3).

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
   its degree (20 Lemma 1.1(b)); then `S_k` is multiplied by a monomial `μ_k = p^{f_k}` with `f` the least solution of
   the difference constraints `f_m ≤ f_k + (least exponent in g_{km})` (per parameter; `f = 0` on the top envelope, then
   shifted to be `≥ 0`). This is a conjugation by units of the **Laurent** ring, so `D² = 0` is kept and every
   coefficient becomes a polynomial; over `ℚ[r,t,u]` the result is a different twisted complex from the polynomial
   brane with least normalisations (R20 §A.1). **Formal mode** (`--formal min:FILE`) replaces stages 4–5: the same
   per-vertex loop runs over `ℚ[r,t,u]` with exact multidegrees (complete pieces with non-negative exponents) from the
   generators `λ_min ρ_p`, where `λ_min` is found per edge by descent from the default run's monomial through single
   divisions, testing the module-map condition over `ℚ[r,t,u]` (the order-1 systems at the one-element vertices;
   the admissible set is an up-set, R20 §B.5); the `λ_min` must be consistent around every square (exact potentials),
   else the run stops.
6. **Verify** (independent of stages 2–5): `D² = 0` over `ℚ[r, t, u]` by klrw products, at every source (cubes with
   ≤ 512 vertices) or at all sources with `|U| ≤ 1` plus 48 random ones per envelope (stated in the output); negative
   control (one coefficient doubled must be detected). Optional `--h0 module|whole`: Singular at parameters 1 (20_lib,
   20_modcomplex) at the class of the states `W_L w W_R` (`w` a linear extension of `P`) and at sampled other classes:
   exact in degrees > 0, `H_0` one-dimensional at the class of `L`, zero elsewhere.
7. **Save.** `22_data/brane_<tag>.json.gz`, format `22-brane-v1` (documented in the docstring of `checks/22_load.py`):
   it extends 15's brane format (`cartan, kL, kR, elements, less, ideals, chains, squares, module_maps`) by the complete
   list of projectives (envelope, vertex, homological degree, klrw state, equivariant degree) and every term of the
   differential (envelope terms included), as `[source id, target id, [[word, {variable: exponent}, coefficient], …]]`,
   the envelope rescalings and the verification record. **Loader:** `checks/22_load.py` rebuilds everything from the
   file with klrw alone (no tree formula, no project library) and re-checks: braids start and end at the right states,
   every entry homogeneous of degree `eq(target) − eq(source)`, `D² = 0` over `ℚ[r, t, u]` (all or sampled sources),
   negative control.
8. **klrw export.** `22_load.to_klrw(L)` returns a `klrw.perfect_complex.KLRWPerfectComplex` (projectives
   `KLRWIrreducibleProjectiveModule(state, equivariant degree)` by homological degree, differential matrices over
   `KLRW.opposite` with entry (target position, source position), `differential_degree = −1`, the layout of
   `klrw.stable_envelopes` / `standard_ebranes`). Its constructor asserts `d² = 0` (klrw's own matrix product); a
   corrupted entry is rejected (negative control in `22_load.py --klrw --negctrl`).

## 2. Scale (Task B)

### 2.1 Regression: the five branes of 20 [computed, `checks/22_batch_regress.sh`; logs `checks/22_logs/regress_*.log`]

The pipeline run with the chains (and the numbering) of the stored brane (`--chains 15_data/brane_*.json --negctrl
--h0 module`), then `22_compare.py` (§ docstring) against the stored brane, then `22_load.py --negctrl --klrw` on the
written file. Times on one core, the machine shared with other jobs.

| case | envelopes × vertices | local systems solved (skipped: zero rhs) | max unknowns / equations | lift | total | peak | gluing terms by order 1, 2, 3, 4, 5 | `D²=0` over `ℚ[r,t,u]` | `H_0` (module complex) | vs stored |
|---|---|---|---|---|---|---|---|---|---|---|
| sl_4 ω_2 | 6 × 16 | 146 (72) | 18 / 29 | 1 s | 2 s | 0.3 GB | 167, 82, 16 | all 96 sources | L class dim 1, 4 others 0 | equal up to gauge |
| D_4 ω_1 | 8 × 64 | 995 (725) | 140 / 360 | 47 s | 52 s | 1.0 GB | 1458, 820, 478, 83, 16 | all 512 | pass | equal up to gauge |
| D_4 ω_3 | 8 × 64 | 1009 (711) | 140 / 360 | 47 s | 52 s | 1.0 GB | 1402, 811, 500, 86, 16 | all 512 | pass | equal up to gauge |
| sl_5 ω_2, dump chains | 10 × 64 | 1459 (1089) | 165 / 350 | 66 s | 75 s | 1.2 GB | 1822, 1365, 554, 109 | all 640 | pass | equal up to gauge |
| sl_5 ω_2, canonical | 10 × 64 | 1444 (1104) | 165 / 350 | 60 s | 68 s | 1.3 GB | 1787, 1321, 574, 121 | all 640 | pass | equal up to gauge |

"Equal up to gauge" means: (a) at every adjacent pair the two generators `G(∅→∅)` are one term each on the **same**
braid `ρ_p` (the monomials agree except where the envelope rescalings differ, e.g. sl_4 `S_5→S_4`: ours `u_2`, stored
`1`); (b) the square invariants agree on every incomparable square; (c) every first-order component of the pipeline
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

| case (tag) | scope | envelopes × vertices | systems solved (zero rhs) | max unknowns | tiers 0/1/2 | time (3 workers) | gluing terms by order | `D² = 0` over `ℚ[r,t,u]` | `H_0` (module complex) | status |
|---|---|---|---|---|---|---|---|---|---|---|
| sl_6 ω_2 (`A5_w2`) | whole brane, all orders | 15 × 256 | 11452 (11568) | 2045 | –/10106/1346 | 49 min (lift 35, `D²` check 13) | 15675, 16606, 10050, 4318, 841, 23, 2 (55 227; envelopes 16 776) | all 3840 sources; doubled coefficient detected | L class dim 1, 4 others 0 | **success**; tree 8.5 GB |

(more rows below as the batch finishes)

### 2.3 Where it stops

(being filled)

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
| H3 | `e(s)S_m` is exact in homological degree `h = |U| + n − 2 ≥ 1` at the state `s` of every source `U` (20 (H-mod)(b): the envelopes are resolutions at parameters 1) — sufficient, not necessary, for solvability | [computed] completely for sl_4 ω_2 and D_4 ω_1 (20 §1, R20), sampled for sl_5 ω_2, D_4 ω_3, not computed for the new cases; [conjectured] in general (20 Conj. 7.2(a),(b); only the `Δ`-torsion-freeness of 06 Cor. 9.4 is missing for multiplicity ≤ 2); **false over `ℚ[r,t,u]`** (20 §1.4), which is why the lift runs at parameters 1 | `PipelineError` (stage lift) naming pair, vertex, state, `h` |
| H4 | the lifted system is solvable at every vertex *if* H2c, H2d, H3 hold | [proved] (standard obstruction theory; the right-hand side is a cycle because all lower equations hold exactly; 20 Prop. 7.1) | — |
| H5 | the restored brane is homogeneous and the rescaling makes it polynomial (an isomorphism over the Laurent ring only) | [proved] (20 Lemma 1.1(b); difference constraints on a DAG are always feasible) | `PipelineError` (stage restore) |
| H6 | the output resolves the simple `L` over the Laurent ring (20 (H-mod)(e)) | [computed] where `--h0` was run (§2); [conjectured] in general | `PipelineError` (stage h0) |
| H7 | the output is the cup brane of `klrw.standard_ebranes` (the iterated cone over the unique Ext classes) up to isomorphism | [computed] for the five branes of 20 (regression, §2.1); in general it follows from H2b, H3 and one-dimensionality of `Hom(Δ_k, Δ_m)` in the brane degree (20 (H-mod)(c), [computed]) by 20 Prop. 7.1 | not checked by the pipeline |

**Success is not guaranteed, it is verified.** H3 is computed completely only for sl_4 ω_2 and D_4 ω_1 (all classes;
20 §1.3, R20), sampled for sl_5 ω_2 and D_4 ω_3, and not at all for the new cases of §2. Exactness is sufficient for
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
| construction `KLRWPerfectComplex(...)` (its own `d² = 0` assertion) | works (every case exported; a corrupted entry is rejected) |
| shifts `C[h, e]`, `base_change` | works |
| `KLRWPerfectComplexToEbrane_Homset(C, EBrane(λ)).homology()` (link homology of the unknot, `bridge_links`) | works; equal to the existing code (sl_3 ω_1, sl_4 ω_2) |
| `C.hom_set(C).homology()` (Hom complexes and their homology in a fixed degree; Ext classes for cones) | works with `glue/patches.py` (klrw's graded-basis ILP needs Gurobi, absent here; the patch enumerates exactly); sl_3 ω_1: `Ext^0(cup, cup)` in degree 0 is one-dimensional, `Hom(cup[h], cup)` has zero homology for `h = ±1, ±2` |
| tensor product `C @ C` (two bridges side by side) | works (sl_3 ω_1: 144 projectives) |
| `BraidingFunctor(i)(C)` (braid group action, a derived tensor product) | works over **ℤ with inverted parameters** (`load(path, base=ZZ, invertible=True)`); fails over ℚ (klrw: "This solver works only over integers") and over the polynomial algebra (klrw bug in `homotopy._homotopy_iterations_`, `initial_approximation = None`) — both klrw-side, independent of the input |

## 5. Next steps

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

**Computed** (exact over ℚ; klrw products): see §2 (every case run), §3 (negative controls), §4 (Task D).

**Conjectured / not checked by the pipeline**: H3 in general (envelopes resolve `Δ` at parameters 1), H6 in general
(the brane resolves `L`), H7 beyond the five regression cases; the tree formula for cycle-free words of multiplicity
≥ 3 (C1′; checked by the pipeline on every sub-cube it uses).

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

Data: `checks/22_data/brane_<tag>.json.gz` (the branes), `summary_<tag>.json` (per run: status, timings, statistics,
verification, or the failure record), `compare_*.json`, `unknot_*.json`, `negctrl_*.json`. Logs: `checks/22_logs/`.
