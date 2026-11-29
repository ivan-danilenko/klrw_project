# 15 — Data on the true gluing maps of the cup brane where the term rule of 12 fails, and on higher components

## REVISION NOTES (after the referee report `R14_15_referee.md`, 2026-11-29)

No fatal error was found. Below, each point of the report (§C) with what I changed. Statement and table numbering is
unchanged. The new lemma is post-referee, not refereed. New scripts: `checks/F14_*.py`; logs in `checks/F14_logs/`.

* **C.5, mod-p logic (§1.2, §2, §5.3).** Mod-p inconsistency or a mod-p kernel no longer stands for a statement over
  ℚ. Every such claim now has a ℚ certificate or is marked "mod p":
  * *D_5 ω_5 step 0, non-existence of N:* all of 15's runs were redone with logs (point C.8). Each inconsistency is
    certified exactly over ℚ by a combination of 2 or 3 original rows, re-verified on the original columns
    (`F14_d5w5_rerun.py`). This adds to the referee's two-row certificate (`R14_logs/d5w5_certificate.log`).
  * *Higher components of `sl_5 ω_2`* (both chain choices, every component of order ≥ 2, all seven linker
    conventions): solved exactly over ℚ (`F14_massey_exact.py`). Every entry of `conventions_tried` (no solution /
    kernel) is confirmed over ℚ; the referee had certified three kernel vectors (`R14_logs/kernel_*.log`). The same
    holds for `sl_6 ω_2` `S_2→S_0`: no solution in any of the five linker conventions (certificates of 1–2 rows), a
    5-dimensional `mono` family over ℚ.
  * *Remaining mod-p statements:* the higher components of the other branes (all "kernel 0"; that direction needs no
    certificate) and the `conventions_tried` of the other `sl_6 ω_2` components.
  * *"Unique in the sense of 10"* now has a stated argument, Lemma 1.2′ (post-referee): kernel 0 plus "G not
    null-homotopic" (12's `H_0` criterion). The `H_0` test was run exactly at all 47 first-order records
    (`F14_h0.py`). The span at the empty vertex is empty at 46 of them. At `D_5 ω_5` step 17 it has rank 1 and does not
    contain `G(∅ → ∅)`. So all 47 pass. The referee showed the span empty at `D_5 ω_5` step 0.
* **C.6, Rule A (§4.1).**
  * The degree filter is now part of the rule: a proposed child is added only if the degree principle gives a
    polynomial parameter monomial. The two shapes it drops are listed: undotted T1, T2, AT1, AT2 parents with connector
    `z_in(π_2)` (inner member), and undotted T3 parents with connector `z_out(π_2)` (outer member).
  * The false sentence "the monomial is always `m(T)·r t`" is replaced by the correct monomials for undotted and for
    dotted parents.
  * The ambiguity of "outer member of its pair" (when `z` belongs to two pairs) is noted, together with the reading the
    code uses.
  * The referee's tests are added to the support counts: six components not used for fitting (four at all 4096
    sources), negative controls detected, and two new positive instances of rule M3.
* **C.7, non-root components (§5, §6).**
  * The claim "non-root components are non-zero in N" is restricted to order 2. There the component is unique over ℚ
    and the right-hand side is non-zero, so it is forced.
  * At order 4 the components depend on the choice made inside non-unique lower components, and are not invariants of
    "N".
  * The misreported sentence of §5.3 about `S_3→S_0`, `S_6→S_2`, `S_9→S_7` is corrected from the data (now exact over
    ℚ).
* **C.8, D_5 ω_5 step 0 (§2).**
  * The scope of the non-existence claim is stated exactly: 12's chains; the degree of `λ` and five enlargements; up to
    8 dots; five linker conventions; a gluing class with `(i)(∅) ≠ 0`.
  * "No type-II-free chain exists" is corrected to "none found in 200 random tries" (what the code does).
  * The runs had no logs. All were rerun with logs (`F14_logs/d5w5_rerun_D5w5s0_K2.log`, 23 s;
    `F14_logs/obstruct_D5w5s0_K2_{in,out}.log`), with a positive control (`sl_5 ω_2` step 0,
    `F14_logs/d5w5_rerun_control_A4w2s0_K2.log`).
* **Cosmetic.**
  * *Stale loader log.* The old `15_logs/load_all.log` (04:31) said `brane_A4_w2.json: … False`; the file has since
    passed. It is kept as `15_logs/superseded/load_all_0431_stale.log`. The loader was rerun on all 55 data files
    (`F14_load_all.sh`, timeout 3600 s per file), and `15_logs/load_all.log` is now that rerun. Every file passes,
    with negative controls detected. That includes the 28 MB `brane_A5_w2.json` (sl_6 ω_2) in full (1342 s): all its
    non-zero components and the cancellation on the zero ones. The referee's run had reached 72 of its components.
  * *Loader fixes.* The loader's `__main__` now reports the no-solution record instead of crashing, and checks a piece
    record on its piece only. The library functions are unchanged.
  * *The count "131".* It is replaced by a count I made myself (`F14_count.py`, log `F14_logs/count.log`):
    * 123 first-order records in the non-exploratory files: 47 `first_*` records with an N (one of them a piece), plus
      76 first-order brane components;
    * 109 distinct components (step × pair of chains);
    * 159 records with the three exploratory branes, which add no distinct component.
  * *"Running" entries* (sl_7 ω_2 step 29, the sl_6 ω_2 brane, campaign 4, the E_6 ω_1 part of campaign 1) are
    replaced by their results from the logs.

I agree with every point of the report. One addition beyond it: the E_6 ω_1 part of the first campaign had finished.
At 11 of its 12 steps (0–10) it fails; these are steps where no type-II-free chain was found. Step 11 passes. 15 had
said "not reached".

## RESUME NOTES (keep up to date; saved after every result)

* **Plan.**
  1. `checks/15_lib.py`: a hom-space builder restricted by the degree principle (10 Prop. 5.3) and by the
     normal-form conditions of 10 Def. 5.2 (strand-monotone + Xin5) — enumerates the coordinates of
     `M_N` directly (no klrw hom enumeration), assembles the chain-map condition `d G + G d = 0` (12's
     convention, tree-formula envelopes, direct products) as a sparse linear system, solves it mod a
     large prime, lifts, and **verifies the lift exactly over ℚ by direct composition** (12_lib.check_all).
     Uniqueness: kernel dimension mod p (≥ the ℚ-dimension) = 0 ⇒ N unique.
  2. Validation: sl_4 ω_2, sl_5 ω_2 `S_9→S_8` with the data chain — must reproduce 10's N.
  3. Task A: the failing components of 12 §7. Correction `C = N − G_12` annotated term by term.
  4. Task B: rules for the corrections, put into the generator, tested on steps not fitted.
  5. Task C: second-order components (Massey equation) in N; ω_1 part vs exchange terms; support.
  6. Task D: coverage table. Data: `checks/15_data/*.json` + loader `checks/15_load.py`.
* **Done (2026-11-29):** builder `15_lib.py` + drivers `15_first.py` (first order), `15_brane.py` (whole brane,
  all orders), validated against 10 (§1.3); N at the failing steps of 12 §7 (§2; D_5 ω_5 step 0: **N does not
  exist**); corrections analysed (§3); corrected generator `15_gen.py` with rule A (attached swaps) and rule M3
  (multiplicity), tested (§4); whole branes sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain choices), D_5 ω_1 (§5);
  loader `15_load.py` (every data file re-checked: `15_logs/load_all.log`, rerun after R14_15, all pass), data format
  §1.4; coverage §6.
* **Running at hand-back — all finished since** (results entered in §§2, 4, 5 in the revision after R14_15):
  `15_brane.py A 5 2` (sl_6 ω_2 whole brane, `brane_A5_w2.json`), `15_first.py A 6 2 --step 29` (`first_A6_w2_s29.json`),
  `15_campaign4.sh` (logs `campaign4_*.log`), `15_campaign.sh` (E_6 ω_1 part, `campaign_E6_w1.log`).
* **Next (if resumed):** type-II rule at the own pair (§4.3.1: the spectator's terms move onto the own exchange);
  exchanges with a non-consecutive same-colour element and 3-cycles (sl_6 ω_3 step 0); the σ-transported failures
  (sl_6 ω_2 s19, sl_6 ω_3 s27); a linker convention for D_5 ω_5 step 0 and for the higher components (§2, §5.3);
  a rule for the second-order exchange terms; a gauge search for the non-root components of sl_5 ω_2.

---

## 0. Conventions

Everything as in 12 §0 (and `PROOFS.md` §1): tree-formula envelopes with global numbering (12_lib), klrw
basis braids, products first-then, a component `U → U2` is an element of `e_U A e_{U2}`, vertices = sets `U`
of elements with `ε = 1` (states `A/BL` in the left stack, `BR/C` in the right stack). A first-order
component satisfies `d_{S_{J'}} G + G d_{S_J} = 0` (12's convention; 10's stored maps differ by the vertex
twist `(−1)^{|U|}` on tree records, by a vertex coboundary on klrw records). A higher component satisfies
`d_k g_{km} + g_{km} d_m = −Σ_l g_{kl} g_{lm}` (twisted complex `D = Σ d_k + Σ g`, `D² = 0`).

## 1. The builder (`checks/15_lib.py`, driver `checks/15_first.py`)

### 1.1 Coordinates
A coordinate of `Hom(S, T)` is `(U, U2, σ, dots)`: source vertex, target vertex, colour-preserving strand
bijection `σ` (the strand of `q` ends at the target slot of `σ(q)`), a dot monomial at the source (`x_{c,k}` = dot
on the `k`-th strand of colour `c` from the left of the source state); the element is the klrw basis braid of
`σ` (12_lib.braid) times the dots times the **parameter monomial forced by the degree** (10 Prop. 5.3): with
`R = deg_T(U2) − deg_S(U) + offset − deg(braid)`, the number of dots is `R_q/2` and the parameter exponents are the
unique solution of `Σ e_i deg(param_i) = R − deg(dots)` (integral linear algebra; the coordinate exists iff the
solution is integral and `≥ 0`). The braid degree is computed combinatorially (sum of klrw's crossing gradings over
the inverted pairs of the reduced braid); on 30 random coordinates per run the element's klrw degree is asserted
to equal the prescribed one. Restrictions (10 Def. 5.2 = normal form N): strand-monotone (`region(source) ≤
region(target)` for every strand, `A < B < C`) and Xin5 (10_nf `x_notin5`, re-implemented literally: movers =
elements changing stack, depth = position in the stack of the *source* envelope).

### 1.2 Solving
Unknowns = coordinates of `M_N` on the chosen sources; equations = all coordinates (component, braid, monomial)
of `d_S X + X d_T` at those sources, by klrw products; normalisation: the coefficient of `(i)` at the empty vertex
is fixed to that of 12's σ-generator (first order) or the right-hand side `−Σ g g` (higher order). Sparse Gaussian
elimination mod `p = 2147483629`; the solution is lifted (integers / rational reconstruction) and **checked
exactly over ℚ** by direct composition at every source (12_lib.check_all).

*Uniqueness.* The column entries are integers, and rank mod `p` ≤ rank over ℚ. So the kernel mod `p` has dimension ≥
the kernel over ℚ, and kernel 0 mod `p` ⇒ kernel 0 over ℚ: the anti-chain maps in `M_N` with this normalisation form
at most one point.

*The converse direction is not available mod `p` (repaired after R14_15).* "Inconsistent mod `p`" does not imply
"inconsistent over ℚ". Nor does "kernel ≥ 1 mod `p`" imply "kernel ≥ 1 over ℚ" (the rank may drop mod `p`). Every
statement of this file of the form "no solution" or "kernel ≥ 1" is therefore either certified over ℚ or marked mod
`p`.
* *Certified over ℚ.* An exact elimination with Python fractions (`F14_d5w5_rerun.exact_solve`) tracks the
  combination of original rows behind every reduced row. An inconsistency comes with a certificate `y` (`yA = 0`,
  `y·b ≠ 0`), which is re-verified on the original columns; a consistent system comes with its exact rank. With this:
  * D_5 ω_5 step 0 (§2);
  * every higher component of both `sl_5 ω_2` branes, in all seven conventions (`F14_massey_exact.py`, §5.3);
  * `sl_6 ω_2` `S_2 → S_0`;
  * by the referee's own solver: D_5 ω_5 step 0 and three kernel vectors (R14_15 §§E.3, E.5).
* *Mod `p` only.* The `conventions_tried` entries of the other higher components of `sl_6 ω_2`. (The chance of a wrong
  answer with this `p` is negligible, but it is not a proof.)

**Lemma 1.2′ (uniqueness in the sense of 10) [proved; post-referee].** Let `G ∈ M_N` be an anti-chain map with
normalisation `(i)(∅) = λ ≠ 0`, let the homogeneous system on `M_N` (with the `(i)(∅)`-coordinate set to 0) have kernel
0, and let `G` not be null-homotopic over the polynomial algebra. Then `G` is the only anti-chain map in `M_N` homotopic
to a non-zero multiple of `G`, up to that multiple. In other words, the class of `G` has exactly one representative in
N, which is 10's notion.

*Proof.* Let `G' ∈ M_N` be anti-chain with `G' ≃ cG`, `c ≠ 0`. `M_N` is a coordinate subspace, so `X := G' − cG ∈ M_N`,
and `X` is anti-chain and null-homotopic. If the `(i)(∅)`-coordinate of `X` is 0, then `X` lies in the kernel, so
`X = 0`. Otherwise it is some `s ≠ 0`. Then `G − (λ/s)X` is anti-chain with `(i)(∅)`-coordinate 0, so it lies in the
kernel and vanishes, i.e. `G = (λ/s)X` is null-homotopic, a contradiction. ∎

*Non-triviality* is 12's `H_0` criterion: if `G(∅ → ∅)` does not lie in the span of the `K(∅ → w')d_J(w' → ∅)`,
`|w'| = 1`, then `G` is not null-homotopic. If that span is empty (no element of the degree), then the `(i)(∅)`
coordinate is moreover an invariant of the homotopy class.
* *Run exactly at all 47 first-order records of `15_data`* (`F14_h0.py`, log `F14_logs/h0_all.log`; complete
  homogeneous hom space `e_∅Ae_{w'}`, no normal-form restriction). The span is empty at 46 records. At `D_5 ω_5` step 17
  it has rank 1 and does not contain `G(∅ → ∅)`.
* `12_unique.h0_test` had been run at the 37 records with ≤ 512 sources, all positive.
* So every stored first-order N is not null-homotopic, and by Lemma 1.2′ it is unique in the sense of 10 wherever its
  kernel is 0. That is every record; on the piece record, uniqueness is local to the piece.

Negative control in every run: doubling one coefficient of the solution is detected by direct composition. *Caveat:* coordinates with more than 4 dots are not enumerated (counted as `too_many_dots`); this
happened only at sl_6 ω_3 step 0 (6 coordinates) and D_5 ω_5 steps 0, 1 (64, 13; the pieces: 4) — there the
uniqueness statement is "unique among maps with ≤ 4 dots per term" (existence is unaffected: the solution is
checked exactly). *Pieces* (`--maxup K`): the sources with at most `K` elements up form a set closed under the
envelope differential (each tree term lowers exactly one element), so the chain-map condition at these sources is a
self-contained system (08 §2.2): any global solution restricts to a solution there; uniqueness on a piece is local.

### 1.3 Validation [computed]
* sl_4 ω_2 `S_1 → S_0` (tree record of 10): `M_N` has 46 coordinates, kernel 0, solution = 10's N (37 terms, same
  support, signs = 10's up to the vertex twist), = 12's generator exactly.
* sl_5 ω_2 `S_9 → S_8`, the data's chains (klrw record of 10): `M_N` 548 coordinates, 2235 equations, kernel 0,
  exact check 64/64, H_0 positive; **= 10's N: 234/234 coordinates, same support, coefficients equal up to a
  vertex coboundary.** (Log: `15_logs/` not kept for these two test runs; JSON `15_data/first_test_A3_s1.json`,
  `first_A4_w2_S9S8_data.json`.)

### 1.4 Data format (`checks/15_data/`, loader `checks/15_load.py`)

* `first_<tag>.json` — one first-order component `S_{J'} → S_J` in N. Top-level keys: `tag`, `case` (`[type, rank,
  node]`; missing in the first records, then the tag `<T><rank>_w<node>_…` is parsed), `p`, `J`, `chains`
  (`src` = `[left, right]` of `S_{J'}`, `tgt` of `S_J`, element names innermost first), `how` (chain choice),
  `nsources`, `coords` (dimension of `M_N`), `rows`, `kernel` (0 = N unique), `exact_pass`, `h0_nontrivial`
  (when run), `negctrl_double_one_coeff`, `vs_generator` / `generator_pass` / `n_corrections` (when run),
  `stage`; for components of 10's data `data = [case, k, j]` (dump naming, poset from `12_data.CaseInfo`).
  `N_terms`: the terms of N; `corrections`: the coordinates of `C = N − G_12` (with `N_coeff`, `gen_coeff`).
* `brane_<tag>.json` — a whole brane: `cartan`, `kL`, `kR`, `elements` (`[name, colour]`), `less` (all pairs
  `a < b`), `ideals` (`k → J_k`), `chains` (`k → [left, right]`, innermost first), `linker` (first-order convention),
  `squares` (incomparable squares, relative sign, how decided), `components`: `"k->m" →` record with `order`,
  `movers`, `root` (is `Σ_{y ∈ J_k ∖ J_m} α_{c(y)}` a positive root), `kernel`, `convention`, `conventions_tried`,
  `terms`, `zero` (when the lower products cancel), `terms_list`.
* A **term record** (both kinds): `source`, `target` (state of every element at the source vertex of the source
  envelope / at the target vertex of the target envelope: `A, BL, BR, C`), `sigma` (non-trivial part of the strand
  bijection: the strand starting at `x` ends at the target slot of `sigma[x]`), `word` (klrw basis braid, 1-based
  letters, read from the source state), `params` (exponents of `r_c, t_c_c', u_c`), `dots` (exponents of `x_c_k` =
  dot on the `k`-th strand of colour `c` from the left of the **source** state), `dots_on` (the same by element),
  `coeff` (rational, as a string), `moves` (10's poset notation `q:X>Y(z)`), `exchanged_cycles`, `crossing`
  (strands changing region, `A/B/C`), `strand_sign` (12 §6.1), `kappa` (= coeff × strand_sign), `movers`.
  The element of a term is `coeff · ∏ params · ∏ dots · ψ_word` in `e_{source} A e_{target}` (dots at the source).
* `15_load.py FILE` rebuilds every map from the JSON alone (12_lib envelopes, no solver, no 15_lib) and checks
  `d G + G d = 0` (first order) or `D² = 0` on every component of a brane (Massey equation, and the cancellation of
  the lower products on the zero components), with a negative control (one coefficient doubled). Since R14_15 a
  no-solution record (`first_D5_w5_s0_piece3.json`) is reported as such instead of crashing the loader, and a piece
  record is checked on its piece; before, the 210 sources outside the piece were reported as "failures". As a library:
  `load_first(path)`, `load_brane(path)` return the maps as dicts `U → {U2: element}` (vertex = frozenset of the
  elements in `BL`/`C`), with the 12_lib `StepData` / `Env` objects to compose them with. Conventions: 12's (twisted
  complex, `d G + G d = 0`); 10's stored maps = these × `(−1)^{|U|}` (tree envelopes).

## 2. Task A — the true adjacent components at the failing steps [computed, `checks/15_first.py`]

Each row: N computed on **all** sources, unique (kernel 0 mod `p`), exact check of `d G + G d = 0` over ℚ at every
source, negative control detected. H_0 non-triviality (12 §0) run where marked. *After R14_15* the exact `H_0` test
of `F14_h0.py` was run at every row with an N, and all are positive: the span at `∅` is empty except at D_5 ω_5
step 17, where `G(∅→∅)` is not in it. So every row with an N is unique in the sense of 10 (Lemma 1.2′). Chains: those
of 12 (12_scale's choice, `Random(0)`), or the data's.

| step (12 §7 item) | configuration (right stack unless said) | sources | `dim M_N` | equations | N terms | H_0 | 12 generator | 15 generator (§4) |
|---|---|---|---|---|---|---|---|---|
| sl_5 ω_2 `S_9→S_8`, data chain (1) | type II, **left** stack: own `(p3,p6)` ~ `(p1,p4)` | 64 | 548 | 2235 | 234 (= 10's N) | + | 20/64; `C`: 118 coords | 20/64 (type II open) |
| sl_6 ω_2 step 0, `p1` (2) | two type-I interlacings `(p4,p1)~(p6,p3)~(p8,p5)` | 256 | 6838 | 35428 | 1132 | + | 128/256; `C`: 84 | **= N** (rules A + M3) |
| sl_6 ω_2 step 19, `p8` (2, mirror) | the same on the left stack | 256 | 6838 | 35503 | 1132 | + | 128/256; `C`: 84 | 240/256; 4 coords missing |
| D_5 ω_1 step 0, `p1` (3) | nesting `(p8,p1) ⊃ (p7,p2) ⊃ (p6,p3)` | 256 | 6476 | 34245 | 1164 | + | 234/256; `C`: 6 (all over-predicted) | **= N** (rule A) |
| sl_6 ω_3 step 2, `p4` (4) | type I `(p8,p4)~(p9,p5)` + type II `(p6,p2)~(p9,p5)` | 512 | 8216 | 50992 | 1864 | + | 416/512; `C`: 56 | **= N** (rule A) |
| sl_6 ω_3 step 1, `p2` (4) | own pair type II: `(p6,p2)~(p9,p5)` | 512 | 8210 | 51106 | 2056 | — | fails | 256/512 (type II open) |
| sl_6 ω_3 step 0, `p1` (4) | colour 3 three times (`p1<p5<p9`), 2 × type I, 2 × type II | 512 | 90416 | 532322 | 4608 | + | 256/512; `C`: 3126 | 256/512 (open: §4.4) |
| D_5 ω_5 step 3, `p5` (5) | one type-I interlacing `(p7,p3)~(p9,p6)`, `b'=p3` incomparable with `p` | 1024 | 19020 | 129569 | 4064 | — | fails | **= N** (rule A) |
| D_5 ω_5 step 2, `p3` (5) | type I `(p7,p3)~(p9,p6)`; `(p10,p5)` with `b'` incomparable with `p` | 1024 | 24464 | 164911 | 4160 | — | fails | **= N** (rule A; M must not fire) |
| D_5 ω_5 step 16, `p8` (5, mirror of 3) | one type-I interlacing, left stack | 1024 | 19212 | — | 3904 | — | fails | **= N** (rule A) |
| D_5 ω_5 step 17, `p7` (5, mirror of 2) | type I on the left stack | 1024 | 24476 | — | 4160 | — | fails | **= N** (rule A) |
| D_5 ω_5 step 1, `p2` (1) | type II `(p7,p3)~(p9,p6)`, `(p6,p2)~(p10,p5)`, type I; colour 3 three times | **piece**: 176 (≤ 3 up) | 11904 | — | 977 (on the piece) | — | fails | fails (type II) |
| **D_5 ω_5 step 0**, `p1` (1) | mixed + 2 × type II + type I | **piece**: 56 (≤ 2 up) | 2890 | 4051 | **no N exists** (below; certified over ℚ) | span at `∅` empty (referee) | fails | fails |
| sl_7 ω_2 step 0, `p1` (2) | three type-I interlacings in a chain | 1024 | 87624 | — | 5676 | — | fails | **= N** (rules A + M3) |
| sl_7 ω_2 steps 24, 28 | two type-I interlacings, left stack | 1024 | 30508 | — | 4784 | — | fail | fail (sampled) |
| sl_7 ω_2 step 29 | three interlacings, left stack | 1024 | 87624 | 550589 | 5676 (finished after hand-back; re-verified by the referee, R14_15 §E.1, and by the loader rerun) | + (span empty, `F14_h0.py`) | — | fail (sampled, campaign 4) |

**D_5 ω_5 step 0: no normal form N with `(i)(∅) ≠ 0`** [computed; exact over ℚ; scope stated after R14_15].

*The runs.*
* They are 15's own pipeline: `15_first.setup_step` (12's chains for this step), `15_lib.Problem`, and the
  normalisation of 12's σ-generator.
* The first version cited `15_obstruct.py` and `15_first.py --maxup 2` without logs. They were rerun with logs, and
  every system was also solved exactly over ℚ with a re-verified certificate: `checks/F14_d5w5_rerun.py all`, log
  `F14_logs/d5w5_rerun_D5w5s0_K2.log`, 23 s; `F14_logs/obstruct_D5w5s0_K2_in.log`, `…_out.log`.
* Positive control with the same pipeline (`sl_5 ω_2` step 0, the same piece): consistent, kernel 0 exactly
  (`F14_logs/d5w5_rerun_control_A4w2s0_K2.log`).
* The referee confirmed the main case independently, with an own enumeration and solver (R14_15 §B.2(b), §E.3;
  `R14_logs/d5w5_*.log`).

*The piece.* The 56 sources with at most two elements up are closed under the differential; each tree term lowers
exactly one element. So any global representative restricts to a solution on the piece, and non-existence on the
piece is global.

*The result.* The system with `(i)(∅)` fixed to its value in 12's σ-generator is **inconsistent over ℚ** in each of the
following cases:

| variant | coordinates | rows | certificate (original rows, re-verified) |
|---|---|---|---|
| Xin5 (`in,src`, 10's N) | 2890 | 4051 | 2 |
| `in,src,avail` | 3033 | 4170 | 3 |
| `in,sigma` | 3033 | 4170 | 3 |
| `out,src` | 2773 | 3910 | 2 |
| `out,sigma` | 3033 | 4170 | 3 |
| Xin5, degree × `r_5` / × `u_5` / × `r_3` / × `t_5_3` | 2890 / 2890 / 2896 / 2890 | 4051 / 4051 / 4057 / 4051 | 2 each |
| Xin5, degree × `r_3r_5t_5_3t_3_5u_5` | 3654 | 5076 | 2 |
| Xin5, up to 8 dots per term | 2890 (no coordinate with more than 4 dots on the piece) | 4051 | 2 |

* The Xin5 certificate consists of two rows:
  * the row at `{p1} → ∅`, containing the fixed `(i)` and the double-exchange coordinate
    `p1:BL>BR(p8) p6:BR>BR(p9) p7:BR>C p8:BR>BR(p1) p9:BR>BR(p6)`;
  * the row at `{p1,p8} → {p7}`, in which that coordinate is the only Xin5 coordinate.

  This is the referee's two-row certificate.
* *Strand-monotone alone* (no linker condition) the system is consistent: rank 3305 of 3326, an exact **21**-dimensional
  family over ℚ.
* In every monotone solution two Xin5-violating coordinates are forced, with coefficient 1 (`15_obstruct.py`, mod p;
  the referee found the same two exactly): `p1:BL>BR p6:BR>BR(p9) p7:BR>C p9:BR>BR(p6)` (dots `x_{3,1}` resp.
  `x_{5,1}`), at the source `p1=BL, p8=C`, all others `BR`. Here the pair `(p9,p6)` is exchanged with its outer linker
  `p7` crossing, while the inner linker `p8` is up and cannot cross.
* With `out` the forced violations are `p1:BL>BR p5:BR>BR(p10) p9:BR>C p10:BR>BR(p5)` (coefficient −1, sources `p2=C`
  resp. `p3=C`).

*The conclusion, with its exact scope.* By linearity no anti-chain map in `M_N` (in any of the variants above) has a
non-zero `(i)` coefficient at the empty vertex. The `H_0` span at the empty vertex is empty in the degree (the referee:
0 of 480 candidate homotopy components, R14_15 §B.2(b)). So the `(i)(∅)` coefficient is an invariant of the homotopy
class. Hence:

> If the gluing class at this step has a representative of one of these degrees with `(i)(∅) ≠ 0`, it has **no
> representative in N**, and **10's Conjecture 9.1 fails at first order** at this step.

This holds for 12's chains, the degree of `λ` (= 12's normalisation = 14 Prop. 4.2's closed formula; the referee
checked the equality), the five enlargements listed, up to 8 dots, and the five linker conventions of the table.

The scope matters in three ways:
* *Chains.* N depends on them through the linker depths. 12's chooser found no type-II-free chain at this step in 200
  random tries; the first version said "no type-II-free chain exists", which was not checked.
* *Representatives.* That the true gluing class has a representative with `(i)(∅) ≠ 0` is assumed, not computed. No
  global solution of any kind was computed at this step: the 1024-source run `first_D5_w5_s0.log` stops during
  assembly. Every adjacent gluing class computed so far has `(i)` at every source (10 Rule 8.1, 34/34; §6 here).
* *Degrees.* Other degrees are not covered.

This is the smallest failure of Conjecture 9.1 found.

All 12 steps of sl_5 ω_2 (12's chains), all 20 of sl_6 ω_2 and, through the brane runs, all first-order components of
sl_5 ω_2 (two chain choices), D_5 ω_1, D_4 ω_1, D_4 ω_3, sl_4 ω_2 were computed as well (all unique, exact;
`first_A4_w2_s*.json`, `first_A5_w2_s*.json`, `brane_*.json`); they are the regression set of §4. 10's N at sl_4 ω_2,
D_4 ω_1, sl_5 ω_2 (data chains) is reproduced (§1.3, §5). **N exists and is unique at every first-order component
computed except D_5 ω_5 step 0**, where it does not exist (above); including multiplicity 3, type II, nesting depth
3 and the other D_5 ω_5 steps (step 1 only on a piece).

*What "exists and is unique" means here (made precise after R14_15).*
* *Existence:* checked exactly over ℚ by direct composition at every source.
* *Kernel 0:* holds mod `p`, hence over ℚ (§1.2).
* *Not null-homotopic:* by the exact `H_0` test (`F14_h0.py`).
  * At all 47 `first_*` records with an N: the span at `∅` is empty at 46 of them; at `D_5 ω_5` step 17 it has rank 1
    and misses `G(∅ → ∅)`.
  * At the 56 first-order components of the branes `sl_4 ω_2`, `sl_5 ω_2` (both chain choices), `D_4 ω_1`, `D_4 ω_3`,
    `D_5 ω_1` (span empty at all; `F14_logs/h0_branes.log`).
  * At the 20 of `sl_6 ω_2` (`F14_logs/h0_brane_A5_w2.log`).
* *Uniqueness in the sense of 10:* follows by Lemma 1.2′.

Caveats:
* At `sl_6 ω_3` step 0 and `D_5 ω_5` steps 0, 1, uniqueness is among maps with at most 4 dots per term.
* On the piece record (`D_5 ω_5` step 1), existence and uniqueness are on the piece only.

## 3. What the corrections are [computed; `checks/15_show.py`, `15_roles.py`, `15_attach.py`, `15_connect.py`]

Notation (12 §6.1): right stack of `S_J`, depth = position (1 = innermost); a pair `π = (a, b')`, `a` inner,
`b'` outer, linkers `z_in, z_out` by depth; down = `BR`, up = `C`. A pair is in the **tree state** at a source if
`a` is down and `b'` is up (the state in which the tree formula exchanges it). A **swap** of `π` = the bijection
`(a b')` with both strands keeping their regions (target `U2 − b' + a`): exactly the pair decoration of the tree
formula. All corrections found on the right stack are of two kinds:

1. **Attached swaps** (all steps with interlacings or nesting). A term `T∘swap(π_2)` = a term `T` of the Y part
   together with the swap of a further pair `π_2` in the tree state. Inspection of all R-side records
   (`15_attach.py`, `15_connect.py`, log `15_logs/connect_R.log`) suggests, and the generator test of §4 confirms
   on the steps listed there: the attached pair is linked to `T` through a **member** of an exchanged pair of
   `T` that is a linker of `π_2` (exactly one such member; never through a raised strand alone or through a
   linker of `T`'s own pair); for a dotted `T` that member must carry a dot of `T`, and the child is undotted
   (the dot is consumed); the relative sign `κ(child)/κ(T)` (`κ` = coefficient × strand sign of 12 §6.1) is
   `−1` exactly when the connector is the **outer** member of its pair. Children are themselves parents (chains
   of interlacings give chains of attached swaps: sl_6 ω_2 step 0, `T1(own) → swap(p3,p6) → swap(p5,p8)`).
   (The parent/child statistics of `15_connect.py` are not a clean test by themselves: a dotted parent has several
   coordinates, one per dot, and the tool pairs a child with each of them; the decisive test is §4.)
   *12's dot completion DX is the special case* "connector = `z_in(π_2)`, inner member"; its sign rule
   (`same sign`) is right only because there the connector was inner. Where 12 fails:
   * sl_6 ω_3 step 2 (type II): the connector `p5` is the outer member `b'` of `(p9,p5)` and `z_in(p6,p2)`: 12 adds
     the completion with `+`, N has `−` (16 coordinates), and 12 completes dots on **non-members** (`z_out` of the
     own pair) where N has nothing (16 coordinates); N has 24 attached swaps 12 lacks.
   * D_5 ω_1 step 0 (depth-3 nesting): the parent's pair `(p6,p3)` is nested in `π_2 = (p7,p2)`, i.e. **both**
     members are linkers of `π_2`: N has no child (12 adds 6).
   * sl_6 ω_2 step 0 (two interlacings): second-level attachments (16 + 4 coordinates) that 12 lacks.
2. **A role multiplicity**: `μ_N(p6) = μ_12(p6) − 1` at all 64 sources with `p6` down at sl_6 ω_2 step 0, where `p6`
   is the inner member `a` of the spectator pair `(p6,p3)` and at the same time `z_in` of the pair `(p8,p5)` (table:
   `15_logs/roles_A5_w2_s0.log`); the same for `p6` and `p8` at sl_7 ω_2 step 0. All other `μ(q)` of the R-side
   records agree with 12 (§4.2).

## 4. Task B — rules for the corrections, put into the generator [`checks/15_gen.py`]

`15_gen.py` = 12's σ-symmetric generator (12_sigma + 12_full) with 12's dot completion DX switched off and the
two rules below added on the Y side (the X side is, as in 12, the σ-image of the Y side of the mirrored step, so
the rules act on both stacks). Test = direct composition at all (or sampled) sources, and term-by-term comparison
with N where N exists.

### 4.1 Rule A (attached swaps) [computed]

Let `T` be a Y-side term of the generator (12's terms (ii), (iii q), T1–T4 of the own pair and of the spectator
pairs with `b'` comparable with `p`, and, recursively, the terms produced by this rule). Let `E(T)` be the set of
members of the exchanged pairs of `T` (2-cycles of its bijection). For every pair `π_2 = (a_2, b_2)` of the right
stack (`a_2` inner) with `a_2` down and `b_2` up at the source (tree state), `a_2, b_2 ∉ E(T) ∪ {p}`, neither moved by
`T`, such that **exactly one** element `z ∈ E(T)` is a linker of `π_2`, and — if `T` is dotted — `z` carries a dot of `T`,
**and such that the degree principle gives a polynomial parameter monomial for the child** *(degree filter; this clause
was applied by `15_gen.py` — its `bad_degree` count — but missing from the first version of the text, R14_15 §B.2(d))*:
add the term `T∘swap(π_2)` (same source; target `U2 − b_2 + a_2`; bijection `σ_T∘(a_2 b_2)`; no dots; parameter
monomial from the degree), with

    κ(T∘swap(π_2)) = κ(T) · (−1)^{[z is the outer member of its pair]}        (κ = coeff · strand_sign),

each set of attached pairs once (this clause never decided anything in the data, R14_15).

*The degree filter.* Two shapes of proposed child fail the degree filter, so they are dropped:
* undotted parents of the shapes T1, T2, AT1, AT2, with connector `z = z_in(π_2)` (the inner member);
* undotted parents of the shape T3, with connector `z = z_out(π_2)` (the outer member).

These are all the dropped candidates in the referee's classification (`R14_logs/ruleA_mono2.log`):
* `sl_6 ω_2` step 0: 32 of 76;
* `sl_8 ω_2` step 5: 512 of 1216;
* `sl_8 ω_2` step 0: 1184 of 2892.

*The monomial* (corrected after R14_15; the first version said "always `m(T)·r t`", which is false for the dropped
children):
* For an **undotted** parent that passes the filter, the child's monomial is `m(T)·r_{c(π_2)}t_{c(π_2),c(z)}`.
* For a **dotted** parent, the child is obtained from the parent's `x_z`-summand: remove `x_z` together with its
  `t`-coefficient in the dot polynomial, then multiply by `r_{c(π_2)}t_{c(π_2),c(z)}`. So the child's monomial is
  (`x_z`-summand)` · r_{c(π_2)}t_{c(π_2),c(z)} / (x_z t_{c(z),c(π_2)})`.

In both cases this is the pair factor of the tree formula with connector `z`. The sign is the tree formula's
`(−1)^{[connector in I]}` in all instances; the outer member of a pair in the tree state is the one that is up. 12's DX
is the case `z = z_in(π_2)`, inner member.

*"Outer member of its pair"* is ambiguous when `z` belongs to two consecutive same-colour pairs. `15_gen.py` uses one
global table, in which the last pair listed wins. The two readings differ only at type-II or multiplicity-3 steps
(D_5 ω_5 steps 0, 1, 18, 19; sl_6 ω_3 steps 0, 29; sl_7 ω_3 steps 0, 1, 2, 4, 7; R14_15), all outside the verified
scope of the rule.

*Fitted on* (the rule was read off from): sl_6 ω_3 step 2 (sign of outer connectors; dots on non-members not
completed), D_5 ω_1 step 0 ("exactly one connector"), sl_6 ω_2 step 0 (recursion).
*Tested on steps not used for fitting, generator = N term by term (signs included) and `D² = 0` at all sources*
(campaign logs `15_logs/campaign_*.log`, comparisons `15_logs/gencmp_*.log`): **D_5 ω_5 step 3** (4064/4064 terms;
12 failed here — 12 §7 item 5), **D_5 ω_5 step 2** (4160/4160, with the comparability clause of rule M), **sl_6 ω_2
steps 2 and 3** (912/912 each; rule A adds 64 Y-side terms at each), **sl_5 ω_2 step 0** (212/212; the 16 attached
terms are 12's DX terms), and as regression the remaining steps of sl_5 ω_2 (12/12 = N) and sl_6 ω_2 steps 1, 4–18
(= N, rule A firing only on the X side or not at all); `D² = 0` at all steps of sl_4 ω_2, D_4 ω_1, D_4 ω_3, D_5 ω_1
(10/10; step 9 = σ-image of step 0). **D_5 ω_5 steps 16, 17** (σ-images of 3, 2 with their own chains:
3904/3904 and 4160/4160, the latter up to the global sign of the normalisation), **sl_7 ω_2 step 0** (5676/5676, §4.2).
*`D² = 0` only (no N), sampled sources:* sl_7 ω_2 steps 2, 3 (both failed with 12). **Independent instances**
(components where rule A adds terms, verified, not used in fitting): 8 with N (D_5 ω_5 s2, s3, s16, s17; sl_6 ω_2
s2, s3; sl_5 ω_2 s0; sl_7 ω_2 s0 with 750 attached terms) + 2 by `D² = 0` (sl_7 ω_2 s2, s3). One failure: sl_6 ω_2
step 19 (§4.3.3). Final campaign with rules A + M3 (`15_campaign4.sh`, logs `15_logs/campaign4_*.log`): sl_4 ω_2 6/6,
sl_5 ω_2 12/12 (= N), D_4 ω_1 8/8, D_4 ω_3 8/8, D_6 ω_1 12/12, D_5 ω_5 steps 2, 3, 16, 17 = N, sl_7 ω_2 0, 2, 3 pass.
The runs still going at hand-back have finished (results read from the logs after R14_15):
* sl_6 ω_2 19/20, all sources: step 19 fails at 16/256 sources, with 4 coordinates of N missing;
* D_5 ω_1 10/10;
* sl_7 ω_2, 64 sampled sources: 27/30, failing at steps 24, 28, 29;
* sl_6 ω_3, 64 sampled: 25/30, failing at steps 0, 1, 27, 28, 29;
* D_5 ω_5, 96 sampled: 16/20, failing at the type-II steps 0, 1, 18, 19.

*Independent test by the referee (R14_15 §B.2(d), §E.6; `R14_ruleA.py`, an implementation of the rule from the text
of this section, with the degree filter; logs `R14_logs/ruleA_*.log`).*
* *Agreement with `15_gen.py`:* the referee's implementation equals it term by term at sl_6 ω_2 steps 0, 2, sl_6 ω_3
  step 2 (all sources), and sl_8 ω_2 steps 5, 9 (64 sampled sources).
* *Six components not used for fitting,* each checked by direct composition `d_{J'}G + Gd_J = 0`:

  | component | sources | rule A children added | M3 fires | result |
  |---|---|---|---|---|
  | sl_8 ω_2 step 9 | all 4096 | 256 | — | pass |
  | sl_8 ω_2 step 5 | all 4096 | 704, two levels | yes | pass |
  | sl_7 ω_3 step 16 | all 4096 | 256 | — | pass |
  | sl_7 ω_3 step 11 | all 4096 | 704 | yes | pass |
  | sl_8 ω_2 step 0 | 150 sampled | 1708, up to four levels | — | pass |
  | sl_8 ω_2 step 15 (X side via σ) | 150 sampled | not counted | — | pass |

* *Negative controls,* 150 sampled sources each, all detected:
  * rule A off: 22, 22 and 74 failing sources;
  * the outer-connector sign flipped: 15 and 10;
  * M3 off: 85 at sl_8 ω_2 step 5 and 77 at sl_7 ω_3 step 11. So M3 is needed at both, which makes them positive
    instances of rule M3 (§4.2).

*First campaign on whole cases* (rules A + `mu1`, the first version of rule M, `15_campaign.sh`, logs `15_logs/campaign_*.log`; all sources up to 256
vertices, 96–128 sampled sources above): sl_4 ω_2 6/6, sl_5 ω_2 12/12, D_4 ω_1 8/8, D_4 ω_3 8/8, D_5 ω_1 10/10,
sl_6 ω_2 19/20 (step 19), **D_5 ω_5 16/20** (fails exactly at the type-II steps 0, 1, 18, 19; 12: 12/20),
**D_6 ω_1 12/12** (a case no rule was fitted on; nesting depth 4), **sl_7 ω_2 26/30** (fails at 0, 24, 28, 29, the
steps with three interlacings or two on the left; 12: 24/30), **sl_6 ω_3 25/30** (fails at 0, 1 — type II / multiplicity 3 —
and at their σ-images 27, 28, 29; step 27 is the σ-image of the passing step 2 with another chain, like sl_6 ω_2
step 19; 12: 24/30). **E_6 ω_1**: the first version said "not reached", but the log `campaign_E6_w1.log` is complete for
the steps it was asked for (0–11, 48 sampled sources). Step 11, with a type-II-free chain, passes. Steps 0–10, where
the chooser found no type-II-free chain in 200 tries, fail (21–26 of 48 sources at steps 0, 1). These are outside the
scope of the rules; read off the log after R14_15, not analysed.

### 4.2 Rule M (role multiplicity of an element with roles in two interlaced pairs) [computed; few instances]

12's multiplicity `μ(q)` of `(iii q)` is the sum of the role values (12 §6.2). **Rule M3 (flag `mu3`, the version
kept):** if `q` is the inner member `a` of a spectator pair `π` and at the same time `z_in` of a spectator pair `π'`
**interlaced with `π` through `q`** (`b'(π')` is a linker of `π`, type I), and **both roles count** (`b'(π)` and
`b'(π')` comparable with `p`, 12 §6.2), then the `a`-role of `q` contributes `(value − 1)` instead of `value`.
*Instances* (`15_roles.py`, tables in `15_logs/roles_A5_w2_s0.log`): sl_6 ω_2 step 0 (`q = p6`, `μ_N = μ_12 − 1` at all
64 sources); sl_7 ω_2 step 0 (`q = p6` and `q = p8`, `μ_N = μ_12 − 1` at all 256 sources each). *Negative instances*
(same two roles, no correction in N): D_5 ω_5 step 2 (`q = p9`; `(p10,p5)` is not interlaced with `(p9,p6)` and its
`b'` is incomparable with `p`), D_5 ω_1 step 0 (`q = p6`; `(p6,p3)` is **nested** in `(p7,p2)`, not interlaced) and
D_5 ω_5 step 3 (`q = p7` = `a(p7,p3)` = `z_in(p9,p6)`, interlaced through `p7`, but `b'(p7,p3) = p3` is incomparable with
`p = p5`, so the `a`-role does not count in the first place). *History (all recorded in `15_gen.py`):* `mu1` demanded "`π` interlaced with the own
pair" — wrong for `p8` at sl_7 ω_2 step 0; `mu2` dropped all conditions — wrong at D_5 ω_1 steps 0, 1, 8, 9 and
D_5 ω_5 steps 3, 16 (logs `15_logs/superseded/campaign2_*.log`, `15_logs/campaign3_*.log`); `mu3` without the comparability of `b'(π)` was wrong at
D_5 ω_5 steps 3, 16 (`15_logs/superseded/campaign4_*_mu3a.log`); `mu3` as stated is consistent with all data. **3 positive elements in 2 components: fewer than five independent instances — a
candidate.** *Added after R14_15:* the referee found **two further positive components**, not used for fitting:
sl_8 ω_2 step 5 and sl_7 ω_3 step 11. At both, the generator with A + M3 satisfies `D² = 0` at all 4096 sources, and
with M3 switched off it fails at 85 resp. 77 of 150 sampled sources (`R14_logs/ruleA_noM3_cmp.log`,
`ruleA_m3_readings.log`). These are tests by `D² = 0` only: there is no N there, and the elements `q` are not listed.
So the count is 4 positive components (3 identified elements in 2 of them) plus the negative instances above. Rule M3
is still a candidate. With rules A + M3 the generator equals N **term by term at sl_7 ω_2 step 0** (5676/5676 terms, 750
attached terms in chains of up to three swaps, `D² = 0` at all 1024 sources) — the μ-correction there was read off
before the comparison, the 750 attached terms were not.

### 4.3 What the rules do not cover (smallest examples)

1. **Own pair in a type-II interlacing** (sl_6 ω_3 step 1, `p = p2`, own `(p6,p2)`, `a = p6 = z_out(p9,p5)`,
   `b'(p9,p5) = p5 = z_in(p6,p2)`): 256 of 512 sources fail. Difference to N (summary in `15_logs/gencmp_A5_w3_s1.log`;
   1444 differing coordinates, grouped by move pattern with the inline comparison of `15_gen.py`): the T1–T4 terms of the spectator `(p9,p5)` and the raises of `p8 = z_in(p9,p5)`,
   `p9 = a(p9,p5)` occur in N **only composed with the own exchange** `p2:BL>BR(p6) p6:BR>BR(p2)` (the
   originals are absent: 56 + 48 + 32 + 32 + 24 + 16 coordinates of the generator not in N; 120 + 48 + 24 × 6 + 16 × 6 + 12
   coordinates of N not in the generator), and T2/T4 of the own pair have the opposite sign (96 + 64). This is the
   type-II mechanism of 12 §3.5 ("recursive trees of corrected raises"): the spectator pair's terms are *moved*
   onto the own exchange, not copied. Same at sl_5 `S_9→S_8` (data chain, left stack: 20/64 pass).
2. **Multiplicity three with both higher same-coloured elements in the block** (sl_6 ω_3 step 0, `p1 < p5 < p9`
   of colour 3, `p = p1`): N contains exchanges of `p` with the **non-consecutive** element `p9` (`p1:BL>C(p9)
   p9:BR>BR(p1)`, 456 coordinates) and **3-cycles** `p1 → p9 → p5 → p1` (`p1:BL>C(p9) p5:BR>BR(p1) p9:BR>BR(p5)`, 180),
   absent from every rule so far (pairs are consecutive by definition). 256/512 sources fail.
3. sl_6 ω_2 step 19 (σ-image of step 0 with another chain): 4 coordinates of N missing (a double exchange on the
   left stack together with the own exchange), 16 of 256 sources fail — the σ-transported rule M or A does not
   fire for that chain; not analysed further.
4. Steps with the type-II own pair or mixed interlacings in D_5 ω_5 (0, 1, 18, 19) fail (sampled); at step 0 N itself
   does not exist (§2). sl_7 ω_2 steps 24, 28, 29 (two or three interlacings on the left stack) fail at 4–46 of 96
   sampled sources; their N (24, 28) exist and are stored, not yet compared term by term.

## 5. Task C — the whole brane in N, all orders [computed, `checks/15_brane.py`]

`15_brane.py` computes every component `S_k → S_m` (`J_m ⊊ J_k`) with one fixed chain per envelope: first order
in N (Xin5, normalised by `(i)` at `∅` = the monomial of 12's normalisation), then component signs fixed on the
incomparable squares (GF(2) system; for squares whose two composites are not proportional, the relative sign is
the one for which the Massey equation is solvable in the full polynomial hom space), then the Massey equation
`d g + g d = −Σ_l g_kl g_lm` order by order, solved in `M_N` (strand-monotone + a linker convention; the first of
`in,src` (= Xin5), `in,sigma`, `in,src,avail`, `out,src`, `out,sigma`, `mono`, `none` with a unique solution is taken,
else the first solvable one, flagged) and checked exactly at every source.

*Linker conventions for higher components* (`15_lib.Problem.xin5_violated`): `in,src` = 10's Xin5 (inner free linker,
depth in the source envelope); `avail` = only linkers that cross or are down at the source; `sigma` = the σ-symmetric
version (right stack: depth in the source, available = crossing or `BR` at the source; left stack: depth in the
target, available = crossing or `BL` at the target); `out` = outermost.

**Validation.** sl_4 ω_2 and D_4 ω_1 with the dump chains: all 12 resp. 24 non-zero components have exactly the
term counts of 10's full N-gluings (`batch_*_nfin5.json`), all unique (kernel 0), all with Xin5.

| case (chains) | nested pairs | non-zero (by order) | not unique | Massey exact | non-root non-zero |
|---|---|---|---|---|---|
| sl_4 ω_2 (dump) | 14 | 12 (6, 4, 2) | — | all | none: support = root pairs |
| D_4 ω_1 (dump) | 27 | 24 (8, 6, 6, 2, 2) | — | all | none |
| D_4 ω_3 (local2 chains) | 27 | 24 (8, 6, 6, 2, 2) | — | all | none |
| D_5 ω_1 (canonical) | 44 | 40 (10, 8, 8, 6, 4, 2, 2) | — | all | none (orders up to 7; the order-8 top component is non-root and vanishes) |
| sl_5 ω_2 (dump) | 40 | 33 (12, 10, 6, 5) | `7→4`, `9→6`, `9→7` (1-dim families) | all | **`8→5` ({p4,p5}), `7→0` ({p1..p4}), `9→4` ({p3..p6})** |
| sl_5 ω_2 (canonical) | 40 | 34 (12, 11, 6, 5) | `3→0`, `6→2`, `9→6`, `9→7` | all | **`4→1` ({p2,p3}), `8→4` ({p4,p5}), `6→0` ({p1..p4}), `9→2` ({p3..p6})** |
| sl_6 ω_2 (canonical; finished after hand-back) | 90 | 78 (20, 21, 16, 11, 8, 2) | 19 components with a kernel (mod p), e.g. `2→0`: no linker convention solvable, `mono` 5-dim (both **exact over ℚ**, `F14_massey_exact.py`); everything above `2→0` rests on one arbitrary point of that family | all (exact check in `15_brane.py`; reloaded by `15_load.py`, §1.4) | 18 (5 of order 2: `4→1`, `7→3`, `9→4`, `12→7`, `13→9`) |

Every root-type component is non-zero in every brane. **sl_5 ω_2:** in N the incomparable squares need not
commute strictly: with canonical chains both squares `S_4→S_2→S_1 / S_4→S_3→S_1` (movers `p2, p3`) and
`S_8→S_6→S_4 / S_8→S_7→S_4` (`p4, p5`) have non-proportional composites (the relative sign is decided by
solvability), and the four non-root components 09 Obs. 6.2 found in the klrw dump (`{p2,p3}`, `{p4,p5}`,
`{p1..p4}`, `{p3..p6}`, 6 / 6 / 7 / 4 terms) are all non-zero; with the dump chains the square `{p2,p3}` commutes
and three of the four remain.

*Which of these are invariants of "N" (restricted after R14_15).*
* **Order 2: forced.** The non-root components `8→5` (dump), `4→1` and `8→4` (canonical) are unique over ℚ in every
  convention (`F14_massey_exact.py`, log `F14_logs/massey_exact_brane_A4_w2*.log`; Xin5 kernel 0 already mod `p`).
  Their right-hand side `Σ g g` is a sum of products of first-order components, which are unique by Lemma 1.2′. It is
  non-zero: 40 terms (`8→5`, dump), and 32 and 40 terms (`4→1`, `8→4`, canonical), counted by `F14_massey_exact.py`. So, given the first-order N and the square signs fixed by
  `15_brane.py`, these components cannot vanish, in any convention.
* **Order 4: not invariants.** `7→0`, `9→4` (dump) and `6→0`, `9→2` (canonical) are unique given their lower
  components. But among those lower components are non-unique ones: `7→4`, `9→6`, `9→7` resp. `3→0`, `6→2`, `9→6`,
  `9→7`, all with kernel ≥ 1 over ℚ. 15_brane took one particular solution (free unknowns = 0) there, so these order-4
  components depend on that choice.

So **in N the support is not of root type for sl_5 ω_2 at order 2**, in both chain choices, and likewise for sl_6 ω_2,
whose five order-2 non-root components are unique given the first-order N (kernel 0, mod `p`). Which non-root
components survive depends on the chains. At order ≥ 3 a statement "in N" is not meaningful where lower components
are not unique. The conjecture "root support in a suitable gauge" (09) is neither confirmed nor refuted: no gauge
search was made, and a gauge may change the first-order components by null-homotopic maps outside N.

In sl_4, D_4 ω_1, D_4 ω_3, D_5 ω_1 (no interlaced pairs) the support in N is exactly the set of root pairs at every
order; there every component is unique (kernel 0 mod `p`, hence over ℚ).

### 5.2 The ω_1 part and the exchange terms of the higher components [computed, `checks/15_higher_an.py`]

Every term of every higher component of the five branes is classified (logs: run `python3 15_higher_an.py
15_data/brane_<case>.json`):

| brane | order 2: (i)₂ / (ii)₂ / (iii)₂ | order 2: exchange terms | no-exchange terms of another shape (order 2) | orders ≥ 3 (terms) |
|---|---|---|---|---|
| sl_4 ω_2 | 16 / 16 / 8 | 42, all mover ↔ partner | 0 | order 3: 16 |
| D_4 ω_1 | 96 / 96 / 148 | 414 (394 single, 20 double mover ↔ partner) | 0 | 3: 500, 4: 90, 5: 16 |
| D_4 ω_3 | 96 / 96 / 148 | 414 (same) | 0 | same as ω_1 |
| sl_5 ω_2 (canonical) | 144 / 144 / 148 | 893: 702 mover ↔ partner, 191 with a spectator exchange | 0 | 3: 595, 4: 119 |
| D_5 ω_1 | 512 / 512 / 1308 | 3154: 2826 mover ↔ partner, 328 with a spectator exchange | 0 | 3: 4152, 4: 2522, 5: 554, 6: 90, 7: 16 |

* **10's Rule 8.3 holds on all five branes:** the exchange-free part of every second-order component is exactly
  `(i)₂, (ii)₂, (iii)₂` (no other exchange-free shape occurs) — 3 new cases (sl_5 ω_2, D_5 ω_1, D_4 ω_3) beyond
  10's sl_4 / D_4 ω_1.
* **Third and higher orders occur** at every root-type pair: up to order 5 in D_4, 4 in sl_5 ω_2, 7 in D_5 ω_1
  (the top component of D_5 ω_1, order 8, is non-root and vanishes).
* *Exchange terms:* in sl_4 and D_4 every exchange of a second-order component exchanges a **mover with its
  partner** (in sl_4 `S_2→S_0`: the T1/T2 shapes of the first order applied to `(i)₂, (ii)₂, (iii)₂` with respect to
  the lower mover's pair `(p1,p4)`, whose linkers are `p2` and the upper mover `p3`); in sl_5 and D_5 ω_1 also
  spectator exchanges occur (191, 328 terms). **No rule for the exchange terms was formulated** (only this
  classification); the attachment rule A was not tried on them.

### 5.3 Uniqueness of N for higher components [computed]

With 10's Xin5 the higher components of sl_4 ω_2, D_4 ω_1, D_4 ω_3, D_5 ω_1 exist and are unique (all
components). **For sl_5 ω_2 Xin5 fails at higher order:** e.g. `S_4→S_0` (dump chains, movers `p1 < p2`) has no
Xin5 solution; strand-monotone alone leaves a 1-dimensional family, and its forced (rigid) terms
`p1:A>BR p2:A>BR p3:BR>BR(p6) p5:BR>C p6:BR>BR(p3)` cross the outer linker `p5` of `(p3,p6)` while the inner one,
`p4`, is up (`C`) and cannot cross. The variants "available linkers only" (`avail`) and the σ-symmetric
`in,sigma` (right stack by source depth / down at the source, left stack by target depth / up at the target) are
unique at most components, but not at all of them.

*Corrected after R14_15.* The first version said that at `S_3→S_0`, `S_6→S_2`, `S_9→S_7` (canonical chains) "every
convention tried, even `mono` alone, leaves a 1-dimensional family". The data say otherwise. Now **exact over ℚ, every
convention**, with the stored lower components (`F14_massey_exact.py`, logs
`F14_logs/massey_exact_brane_A4_w2_canon.log`, `…_brane_A4_w2.log`; every entry of 15's `conventions_tried` is
confirmed):

| component (chains) | `in,src` (Xin5) | `in,sigma` | `in,src,avail` | `out,src` | `out,sigma` | `mono` | `none` |
|---|---|---|---|---|---|---|---|
| `3→0` (canonical) | no solution | 1 | 1 | no solution | 1 | **2** | 24 |
| `6→2` (canonical) | 1 | 1 | 1 | 1 | 1 | 1 | 9 |
| `9→7` (canonical) | no solution | 1 | no solution | no solution | 1 | **2** | 24 |
| `9→6` (canonical) | no solution | no solution | no solution | no solution | no solution | 1 | 28 |
| `4→0` (dump) | no solution | 0 | 0 | no solution | 0 | 1 | 28 |
| `7→4` (dump) | 1 | 1 | 1 | 1 | 1 | 1 | 9 |
| `9→6` (dump) | no solution | 1 | no solution | no solution | 1 | 2 | 24 |
| `9→7` (dump) | no solution | no solution | no solution | no solution | no solution | 1 | 28 |

The entries are kernel dimensions over ℚ; "no solution" means inconsistent over ℚ, with a re-verified certificate.

So at `3→0` and `9→7` Xin5 has **no** solution, `in,sigma` leaves a 1-dimensional family and `mono` a 2-dimensional
one. Only at `6→2` are all conventions 1-dimensional. `S_9→S_6` has a solution only without linker condition.

The kernel dimensions are those of the homogeneous system, so they do not depend on the lower components. The
existence statements do: they use the stored lower components, which are one choice where those are not unique.

In sl_6 ω_2 the second-order `S_2→S_0` (rhs from the unique first-order N) has, **exactly over ℚ**
(`F14_logs/massey_exact_brane_A5_w2_2_0.log`):
* no solution in any of the five linker conventions (certificates of 1 or 2 rows);
* a 5-dimensional `mono` family;
* a 1031-dimensional family without any condition.

So **Conjecture 9.1 of 10 (N unique, and existing, in all components) is false beyond first order for sl_5 ω_2 and
sl_6 ω_2**:
* *uniqueness* fails: kernel ≥ 1 over ℚ in Xin5 at `7→4` (dump) and `6→2` (canonical);
* *existence* fails in Xin5: e.g. `4→0` (dump) and `3→0` (canonical), both of order 2, so their right-hand sides
  come from the unique first-order N; and `sl_6 ω_2` `2→0` in every linker convention.

At first order it holds everywhere computed except D_5 ω_5 step 0 (§2).

## 6. Task D — coverage

**Term types × instances** (independent instance = a distinct component in which the type occurs; "verified" =
generator equal to N or `D² = 0` at all checked sources).

| term type | rule | components with the type (computed data) | status |
|---|---|---|---|
| (i), (ii) at every source | 10 Rule 8.1, 12 | all 123 first-order records of the non-exploratory data files (47 `first_*` records with an N, one a piece, + 76 first-order brane components; 109 distinct components = step × chains; `F14_count.py`; the first version said "131", not reproduced) | holds everywhere |
| (iii q), roles without interlacing | 12 §6.2 | all | holds |
| (iii q), element with roles `a(π)` and `z_in(π')` | rule M3 (§4.2) | 3 elements in 2 components (sl_6 ω_2 s0, sl_7 ω_2 s0) + 2 components by the referee (sl_8 ω_2 s5, sl_7 ω_3 s11; `D² = 0`, M3 off fails) + negatives (D_5 ω_5 s2, D_5 ω_1 s0) | **candidate, 4 positive components** |
| T1–T4 of the own pair / spectators | 12 §3.2 | ≥ 20 | holds except type II at the own pair |
| dot completion (12 DX) | special case of rule A | sl_5 s0, s2, s9, s11, sl_6 ω_2, D_5 ω_1, … | **12's version wrong** at sl_6 ω_3 s2 (sign), D_5 ω_1 s0 (two connectors) |
| attached swaps, one level | rule A | sl_6 ω_3 s2, D_5 ω_1 s0 (fitted); D_5 ω_5 s2, s3, s16, s17, sl_6 ω_2 s2, s3, sl_5 ω_2 s0 (= N), sl_7 ω_2 s2, s3 (`D² = 0`); **referee (own implementation, `D² = 0`):** sl_8 ω_2 s9, sl_7 ω_3 s16, s11 (all 4096 sources) | verified on 12 unfitted components |
| attached swaps, two and more levels (chains) | rule A | sl_6 ω_2 s0 (= N, fitted), sl_7 ω_2 s0 (= N, 750 terms, not fitted), sl_6 ω_2 s19 (4 coords missing); **referee:** sl_8 ω_2 s5 (two levels, all 4096 sources), s0 (up to four levels, 150 sampled), s15 (X side via σ, 150 sampled) | 5 verified + 1 failure |
| own pair in type II | none | sl_6 ω_3 s1, s0, sl_5 `S_9→S_8` (data chain), D_5 ω_5 s0, s1 | open (§4.3.1) |
| exchange with a non-consecutive same-colour element; 3-cycles | none | sl_6 ω_3 s0 | open (§4.3.2), 1 instance |
| second order (i)₂, (ii)₂, (iii)₂ | 10 Rule 8.3 | 35 non-zero second-order components in 5 branes | holds everywhere |
| second order exchange terms | none | 35 components | classified only (§5.2) |
| non-root higher components | — | sl_5 ω_2 canonical: `S_4→S_1`, `S_8→S_4` (order 2), `S_6→S_0`, `S_9→S_2` (order 4); dump: `S_8→S_5` (order 2), `S_7→S_0`, `S_9→S_4` (order 4); sl_6 ω_2: 18 (5 of order 2) | **root support false in N at order 2** (forced, unique over ℚ); order ≥ 3 depends on choices in non-unique lower components (§5) |

**Rule status.**
* *Rule A* (with the degree filter, §4.1): formulated and fitted on 3 components.
  * It equals N on 8 further components where it acts and that were not used for fitting: D_5 ω_5 s2, s3, s16, s17;
    sl_6 ω_2 s2, s3; sl_5 ω_2 s0; sl_7 ω_2 s0.
  * `D² = 0` on 2 more without data, and on all of D_6 ω_1 (12/12, sampled).
  * **Referee's independent tests:** 6 further components (sl_8 ω_2 s9, s5, s0, s15; sl_7 ω_3 s16, s11; four of them
    at all 4096 sources), with negative controls detected.
  * One failure, on a mirrored chain: sl_6 ω_2 s19, 4 coordinates.
* *Rule M3:* a candidate. 4 positive components (3 identified elements in 2 of them; 2 components found by the
  referee), 2 negative instances; two earlier versions refuted. Type II at the own pair, non-consecutive exchanges,
second-order exchange terms: no rule.

## Status

*Revised after the referee report `R14_15` (2026-11-29); see the REVISION NOTES at the top.*

**Proved.** Nothing of substance (this is a data and rule-extraction file).
* The uniqueness criterion of §1.2: kernel mod `p` ≥ kernel over ℚ, because the matrices are integral. This passed the
  referee pass; the converse direction is not used any more without a ℚ certificate.
* **Post-referee:** Lemma 1.2′ — kernel 0 and `G` not null-homotopic ⇒ N is unique in the sense of 10.

**Verified by exact computation** (base ℚ, polynomial algebra, tree-formula envelopes, direct composition):
* *Reproduction of 10's N:* the builder reproduces it at sl_4 ω_2 (all 12 components of the brane), D_4 ω_1 (all 24),
  and sl_5 ω_2 `S_9→S_8` (data chain, 234/234 coordinates).
* *First order, existence and uniqueness:* N exists and is unique in the sense of 10 at every first-order component
  computed, except D_5 ω_5 step 0. That covers 123 first-order records = 109 distinct components (§6); existence is
  checked by direct composition, kernel 0, and `H_0` positive at all 47 `first_*` records and all 76 first-order brane
  components (`F14_h0.py`). Caveats: unique among maps with ≤ 4 dots per term at three steps; the piece record only
  on its piece.
* *First order, D_5 ω_5 step 0:* **no N-representative with `(i)(∅) ≠ 0`**, in the scope of §2. That scope is
  * 12's chains;
  * the degree of `λ` and five enlargements;
  * up to 8 dots;
  * the linker conventions `in,src`, `in,src,avail`, `in,sigma`, `out,src`, `out,sigma`.

  The proof is non-existence on a piece closed under `d`, hence global, certified over ℚ for each variant, with the
  `H_0` span at `∅` empty (referee). If the gluing class has a representative with `(i)(∅) ≠ 0`, this is a
  counterexample to 10's Conjecture 9.1 at first order.
* *Rule A:* it reproduces N exactly at D_5 ω_5 steps 2, 3, 16, 17, sl_6 ω_2 steps 2, 3 (not fitted), sl_6 ω_3 step 2,
  D_5 ω_1 step 0, all of sl_5 ω_2, and sl_6 ω_2 steps 1–18. Rules A + M3 reproduce it at sl_6 ω_2 step 0 and sl_7 ω_2
  step 0 (5676 terms). `D² = 0` holds at the further steps of §4.1, and at the referee's six new components.
* *10's Rule 8.1* ((i), (ii) at every source) holds on all 123 first-order records of the non-exploratory data files.
* *Whole branes* (all orders, Massey equation exact at every source): sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain
  choices), D_5 ω_1, sl_6 ω_2. The support is exactly the root pairs for sl_4, D_4 (both), D_5 ω_1. It is **not** for
  sl_5 ω_2 and sl_6 ω_2 in N **at order 2**: those components are forced, unique over ℚ for sl_5. At higher order,
  where the lower components are not unique, there is no statement.
* *Higher components of sl_5 ω_2:* exact over ℚ in all conventions (§5.3). N is not unique (Xin5 kernel 1 at `7→4`
  dump, `6→2` canonical) and does not always exist (Xin5: `4→0` dump, `3→0` canonical). For sl_6 ω_2 `S_2→S_0` there is
  no solution in any linker convention, exact.
* *10's Rule 8.3* (ω_1 part of the second-order components) holds on all five branes it was tested on.

**Mod p only** (not certified over ℚ): the `conventions_tried` entries of the higher components of sl_6 ω_2 other than
`S_2→S_0`.

**Conjectured.** Rule A in general (with the restriction "exactly one connector" and the degree filter); rule M3 (a
candidate). Not supported: the root support of the higher components in N for sl_5 ω_2 and sl_6 ω_2 (false in N at
order 2; "in a suitable gauge" open).

**Failed / open (smallest examples).**
* N itself at D_5 ω_5 step 0: a forced exchange of `(p9,p6)` with its outer linker `p7` crossing while the inner one,
  `p8`, is up.
* Own pair in type II (sl_6 ω_3 step 1).
* Non-consecutive exchanges and 3-cycles (sl_6 ω_3 step 0).
* sl_6 ω_2 step 19 (4 coordinates).
* Higher-order N not unique or not existing with any linker convention (sl_5 ω_2 `S_9→S_6`, `S_9→S_7`; sl_6 ω_2
  `S_2→S_0`).
* No rule for the second-order exchange terms.
* 12's dot completion DX is wrong in sign when the connector is an outer member (sl_6 ω_3 step 2), and must not be
  applied when both members of the parent's pair are linkers of the attached pair (D_5 ω_1 step 0).
* E_6 ω_1 steps 0–10 (no type-II-free chain found): the rules fail (first campaign, sampled), not analysed.

**Not done.**
* A global solution of any kind at D_5 ω_5 step 0, and the existence of a gluing class there with `(i)(∅) ≠ 0`.
* Other chains at that step.
* The D_5 ω_5 steps 1, 18, 19 globally.
* A gauge test whether the non-root components of sl_5 can be removed by a first-order homotopy.
* σ-image analysis of rule M.

(The `H_0` test at the 1024-vertex steps, listed here before, was done after R14_15: `F14_h0.py`.)

## 7. Scripts (`proofs/checks/`, `python3` = sage's python)

| script | content |
|---|---|
| `15_lib.py` | degree arithmetic (`Grad`), `Problem` (enumeration of `M_N`: degree principle, monotone, linker conventions; assembly of the chain-map / Massey system), sparse solver mod `p`, lift, term records |
| `15_first.py` | one first-order component in N; vs 12's generator; JSON `first_<tag>.json` |
| `15_batch.sh` | `15_first.py` on a list of steps |
| `15_brane.py` | whole brane in N, all orders, signs on squares, convention cascade, root support; `brane_<tag>.json` |
| `15_probe.py` | one higher component with relaxed conditions / scalings / families |
| `15_load.py` | loader and independent checker of all data files |
| `15_show.py`, `15_roles.py`, `15_attach.py`, `15_connect.py` (pure python except `15_roles`, `15_connect`) | corrections by move pattern; multiplicities `μ`; attached swaps and connectors |
| `15_gen.py` | 12's generator with rules A, M; tests and comparison with N |
| `15_campaign.sh` | the test campaign of §4 |
| `15_higher_an.py` (pure python) | classification of the higher components |
| `F14_d5w5_rerun.py` (post-referee, the fixer's) | D_5 ω_5 step 0 on the piece, all variants of §2, with 15's pipeline; exact elimination over ℚ with re-verified certificates; logs `F14_logs/d5w5_rerun_*.log` |
| `F14_massey_exact.py` (post-referee) | higher components of a brane, all seven conventions, exactly over ℚ (certificates / exact kernels); logs `F14_logs/massey_exact_*.log` |
| `F14_h0.py` (post-referee) | `H_0` span at the empty vertex in the complete hom space, exactly; logs `F14_logs/h0_*.log` |
| `F14_count.py` (post-referee) | the count of first-order components (records / distinct); log `F14_logs/count.log` |
| `F14_load_all.sh`, `F14_load_one.sh` (post-referee) | `15_load.py` on every data file, 4 in parallel, timeout 3600 s; writes `15_logs/load_all.log` |
