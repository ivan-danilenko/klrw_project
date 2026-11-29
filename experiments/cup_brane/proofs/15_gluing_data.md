# 15 — Data on the true gluing maps of the cup brane where the term rule of 12 fails, and on higher components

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
  loader `15_load.py` (every data file re-checked: `15_logs/load_all.log`), data format §1.4; coverage §6.
* **Running at hand-back** (background, each with a timeout; results land in `checks/15_data/`, logs in
  `checks/15_logs/`): `15_brane.py A 5 2` (sl_6 ω_2 whole brane, log `brane_A5_w2.log`; slow because the higher
  components need the `mono`/`none` fallbacks), `15_first.py A 6 2 --step 29`, `15_campaign4.sh` (final test of
  rules A + M3, logs `campaign4_*.log`), `15_campaign.sh` (first campaign, E_6 ω_1 part).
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
exactly over ℚ** by direct composition at every source (12_lib.check_all). *Uniqueness:* the kernel mod `p` has
dimension ≥ the kernel over ℚ, so kernel 0 mod `p` ⇒ the N-representative with this normalisation is unique
(and, since the null-homotopic maps in `M_N` lie in that kernel, N is unique in the sense of 10). Non-triviality:
12's H_0 test. Negative control in every run: doubling one coefficient of the solution is detected by direct
composition. *Caveat:* coordinates with more than 4 dots are not enumerated (counted as `too_many_dots`); this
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
  the lower products on the zero components), with a negative control (one coefficient doubled). As a library:
  `load_first(path)`, `load_brane(path)` return the maps as dicts `U → {U2: element}` (vertex = frozenset of the
  elements in `BL`/`C`), with the 12_lib `StepData` / `Env` objects to compose them with. Conventions: 12's (twisted
  complex, `d G + G d = 0`); 10's stored maps = these × `(−1)^{|U|}` (tree envelopes).

## 2. Task A — the true adjacent components at the failing steps [computed, `checks/15_first.py`]

Each row: N computed on **all** sources, unique (kernel 0 mod `p`), exact check of `d G + G d = 0` over ℚ at every
source, negative control detected. H_0 non-triviality (12 §0) run where marked. Chains: those of 12 (12_scale's
choice, `Random(0)`), or the data's.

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
| **D_5 ω_5 step 0**, `p1` (1) | mixed + 2 × type II + type I | **piece**: 56 (≤ 2 up) | 2890 | — | **no N exists** (below) | | fails | fails |
| sl_7 ω_2 step 0, `p1` (2) | three type-I interlacings in a chain | 1024 | 87624 | — | 5676 | — | fails | **= N** (rules A + M3) |
| sl_7 ω_2 steps 24, 28 | two type-I interlacings, left stack | 1024 | 30508 | — | 4784 | — | fail | fail (sampled) |
| sl_7 ω_2 step 29 | three interlacings, left stack | 1024 | 87624 | | (running) | | | |

**D_5 ω_5 step 0: the normal form N of 10 does not exist** [computed, `checks/15_obstruct.py`, `15_first.py
--maxup 2`]. On the piece of the 56 sources with at most two elements up (closed under the differential, so any
global representative restricts to a solution there) the system has **no** solution in `M_N` (Xin5), none with the
`avail`, `in,sigma` or `out` linker conventions, none after enlarging the normalisation by `r_5, u_5, r_3, t_5_3` or
`r_3r_5t_5_3t_3_5u_5`, none with up to 8 dots; strand-monotone alone has solutions (21-dimensional on the piece).
With Xin5 two coordinates are forced in every monotone solution: `p1:BL>BR p6:BR>BR(p9) p7:BR>C p9:BR>BR(p6)`
(dots `x_{3,1}` resp. `x_{5,1}`) at the source `p1=BL, p8=C`, all others `BR` — the pair `(p9,p6)` exchanged with its
outer linker `p7` crossing while the inner linker `p8` is up and cannot cross; with `out` the forced violations are
`p1:BL>BR p5:BR>BR(p10) p9:BR>C p10:BR>BR(p5)` (sources `p2=C` resp. `p3=C`). So **10's Conjecture 9.1 fails at first
order** at this step (12's chain; no type-II-free chain exists there). The smallest such failure found.

All 12 steps of sl_5 ω_2 (12's chains), all 20 of sl_6 ω_2 and, through the brane runs, all first-order components of
sl_5 ω_2 (two chain choices), D_5 ω_1, D_4 ω_1, D_4 ω_3, sl_4 ω_2 were computed as well (all unique, exact;
`first_A4_w2_s*.json`, `first_A5_w2_s*.json`, `brane_*.json`); they are the regression set of §4. 10's N at sl_4 ω_2,
D_4 ω_1, sl_5 ω_2 (data chains) is reproduced (§1.3, §5). **N exists and is unique at every first-order component
computed except D_5 ω_5 step 0**, where it does not exist (above); including multiplicity 3, type II, nesting depth
3 and the other D_5 ω_5 steps (step 1 only on a piece).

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
`T`, such that **exactly one** element `z ∈ E(T)` is a linker of `π_2`, and — if `T` is dotted — `z` carries a dot of `T`:
add the term `T∘swap(π_2)` (same source; target `U2 − b_2 + a_2`; bijection `σ_T∘(a_2 b_2)`; no dots; parameter
monomial from the degree), with

    κ(T∘swap(π_2)) = κ(T) · (−1)^{[z is the outer member of its pair]}        (κ = coeff · strand_sign),

each set of attached pairs once. The monomial is always `m(T) · r_{c(π_2)} t_{c(π_2), c(z)}` (divided by the dot
`x_z` if `T` is dotted) — the pair factor of the tree formula with connector `z`; the sign is the tree formula's
`(−1)^{[connector in I]}` in all instances (the outer member of a pair in the tree state is the one that is up).
12's DX is the case `z = z_in(π_2)` inner.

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
sl_5 ω_2 12/12 (= N), D_4 ω_1 8/8, D_4 ω_3 8/8, D_6 ω_1 12/12, D_5 ω_5 steps 2, 3, 16, 17 = N, sl_7 ω_2 0, 2, 3 pass;
sl_6 ω_2, D_5 ω_1 (compare), sl_7 ω_2 / sl_6 ω_3 / D_5 ω_5 sampled: still running at hand-back.

*First campaign on whole cases* (rules A + `mu1`, the first version of rule M, `15_campaign.sh`, logs `15_logs/campaign_*.log`; all sources up to 256
vertices, 96–128 sampled sources above): sl_4 ω_2 6/6, sl_5 ω_2 12/12, D_4 ω_1 8/8, D_4 ω_3 8/8, D_5 ω_1 10/10,
sl_6 ω_2 19/20 (step 19), **D_5 ω_5 16/20** (fails exactly at the type-II steps 0, 1, 18, 19; 12: 12/20),
**D_6 ω_1 12/12** (a case no rule was fitted on; nesting depth 4), **sl_7 ω_2 26/30** (fails at 0, 24, 28, 29, the
steps with three interlacings or two on the left; 12: 24/30), **sl_6 ω_3 25/30** (fails at 0, 1 — type II / multiplicity 3 —
and at their σ-images 27, 28, 29; step 27 is the σ-image of the passing step 2 with another chain, like sl_6 ω_2
step 19; 12: 24/30), E_6 ω_1: not reached.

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
candidate.** With rules A + M3 the generator equals N **term by term at sl_7 ω_2 step 0** (5676/5676 terms, 750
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
| sl_6 ω_2 (canonical) | | (running at hand-back; log `15_logs/brane_A5_w2.log`) | e.g. `2→0`: no linker convention solvable, `mono` 5-dim | | e.g. `12→7` ({p4,p7}) non-zero |

Every root-type component is non-zero in every brane. **sl_5 ω_2:** in N the incomparable squares need not
commute strictly: with canonical chains both squares `S_4→S_2→S_1 / S_4→S_3→S_1` (movers `p2, p3`) and
`S_8→S_6→S_4 / S_8→S_7→S_4` (`p4, p5`) have non-proportional composites (the relative sign is decided by
solvability), and the four non-root components 09 Obs. 6.2 found in the klrw dump (`{p2,p3}`, `{p4,p5}`,
`{p1..p4}`, `{p3..p6}`, 6 / 6 / 7 / 4 terms) are all non-zero; with the dump chains the square `{p2,p3}` commutes
and three of the four remain. So **in N the support is not of root type for sl_5 ω_2 (and sl_6 ω_2)**, and which
non-root components survive depends on the chains; the conjecture "root support in a suitable gauge" is neither
confirmed nor refuted (no gauge search was made). In sl_4, D_4 ω_1, D_4 ω_3, D_5 ω_1 (no interlaced pairs) the
support in N is exactly the set of root pairs at every order.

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
unique at most components, but at `S_3→S_0`, `S_6→S_2`, `S_9→S_7` (canonical chains) every convention tried,
even `mono` alone, leaves a 1-dimensional family, and `S_9→S_6` has a solution only without linker condition. In
sl_6 ω_2 (running) the second-order `S_2→S_0` has no solution with any linker condition and a 5-dimensional
monotone family. So **Conjecture 9.1 of 10 (N unique in all components) is false beyond first order for sl_5 ω_2
and sl_6 ω_2**, while it holds at first order everywhere computed.

## 6. Task D — coverage

**Term types × instances** (independent instance = a distinct component in which the type occurs; "verified" =
generator equal to N or `D² = 0` at all checked sources).

| term type | rule | components with the type (computed data) | status |
|---|---|---|---|
| (i), (ii) at every source | 10 Rule 8.1, 12 | all 131 first-order components of the data files (several chain choices) | holds everywhere |
| (iii q), roles without interlacing | 12 §6.2 | all | holds |
| (iii q), element with roles `a(π)` and `z_in(π')` | rule M3 (§4.2) | 3 elements in 2 components (sl_6 ω_2 s0, sl_7 ω_2 s0) + negatives (D_5 ω_5 s2, D_5 ω_1 s0) | **candidate, < 5 instances** |
| T1–T4 of the own pair / spectators | 12 §3.2 | ≥ 20 | holds except type II at the own pair |
| dot completion (12 DX) | special case of rule A | sl_5 s0, s2, s9, s11, sl_6 ω_2, D_5 ω_1, … | **12's version wrong** at sl_6 ω_3 s2 (sign), D_5 ω_1 s0 (two connectors) |
| attached swaps, one level | rule A | sl_6 ω_3 s2, D_5 ω_1 s0 (fitted); D_5 ω_5 s2, s3, s16, s17, sl_6 ω_2 s2, s3, sl_5 ω_2 s0 (= N), sl_7 ω_2 s2, s3 (`D² = 0`) | verified on 9 unfitted components |
| attached swaps, two and three levels (chains) | rule A | sl_6 ω_2 s0 (= N, fitted), sl_7 ω_2 s0 (= N, 750 terms, not fitted), sl_6 ω_2 s19 (4 coords missing) | 2 verified + 1 failure |
| own pair in type II | none | sl_6 ω_3 s1, s0, sl_5 `S_9→S_8` (data chain), D_5 ω_5 s0, s1 | open (§4.3.1) |
| exchange with a non-consecutive same-colour element; 3-cycles | none | sl_6 ω_3 s0 | open (§4.3.2), 1 instance |
| second order (i)₂, (ii)₂, (iii)₂ | 10 Rule 8.3 | 35 non-zero second-order components in 5 branes | holds everywhere |
| second order exchange terms | none | 35 components | classified only (§5.2) |
| non-root higher components | — | sl_5 ω_2: `S_4→S_1`, `S_8→S_4` (order 2), `S_6→S_0`, `S_9→S_2` (order 4) | **support conjecture false in N** (§5) |

**Rule status.** Rule A: formulated, fitted on 3 components, = N on 8 further components where it acts and that were
not used (D_5 ω_5 s2, s3, s16, s17; sl_6 ω_2 s2, s3; sl_5 ω_2 s0; sl_7 ω_2 s0), `D² = 0` on 2 more without data
and on all of D_6 ω_1 (12/12, sampled); one failure on a mirrored
chain (sl_6 ω_2 s19, 4 coordinates). Rule M3: candidate, 2 components (3 elements) + 2 negative instances; two earlier versions refuted. Type II at the own pair, non-consecutive exchanges,
second-order exchange terms: no rule.

## Status

**Proved.** Nothing new in this file (it is a data and rule-extraction file). The one statement with a complete
argument is the uniqueness criterion of §1.2 (kernel mod `p` ≥ kernel over ℚ; integer matrices).

**Verified by exact computation** (base ℚ, polynomial algebra, tree-formula envelopes, direct composition):
* the builder reproduces 10's N at sl_4 ω_2 (all 12 components of the brane), D_4 ω_1 (all 24), sl_5 ω_2 `S_9→S_8`
  (data chain, 234/234 coordinates);
* N exists and is unique at every first-order component computed (§2: the failing components of 12 and the
  regression components; 131 components in all data files) **except at D_5 ω_5 step 0, where N does not exist**
  (non-existence on a piece closed under `d`, hence global; robust under 5 enlargements of the normalisation, under
  up to 8 dots and under the linker variants `avail`, `in,sigma`, `out`): a counterexample to 10's Conjecture 9.1 at
  first order;
* rule A reproduces N exactly at D_5 ω_5 steps 2, 3, 16, 17, sl_6 ω_2 steps 2, 3 (not fitted), sl_6 ω_3 step 2, D_5 ω_1 step 0,
  all of sl_5 ω_2, sl_6 ω_2 steps 1–18; rules A + M3 at sl_6 ω_2 step 0 and sl_7 ω_2 step 0 (5676 terms); `D² = 0` at the further steps of §4.1;
* 10's Rule 8.1 ((i), (ii) at every source) on all 131 first-order components of the data files;
* whole branes (all orders, Massey equation exact at every source): sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain
  choices), D_5 ω_1; root support exactly for sl_4, D_4 (both), D_5 ω_1; **not** for sl_5 ω_2 in N;
* 10's Rule 8.3 (ω_1 part of the second-order components) on all five branes.

**Conjectured.** Rule A in general (with the restriction "exactly one connector"); rule M3 (candidate). Not
supported: the root support of the higher components in N for sl_5 ω_2 (false in N; "in a suitable gauge" open).

**Failed / open (smallest examples).** N itself at D_5 ω_5 step 0 (a forced exchange of `(p9,p6)` with its outer
linker `p7` crossing while the inner one, `p8`, is up); own pair in type II (sl_6 ω_3 step 1); non-consecutive exchanges and
3-cycles (sl_6 ω_3 step 0); sl_6 ω_2 step 19 (4 coordinates); higher-order N not unique or not existing with any
linker convention (sl_5 ω_2 `S_3→S_0`, `S_9→S_6`; sl_6 ω_2 `S_2→S_0`); no rule for the second-order exchange terms.
12's dot completion DX is wrong in sign when the connector is an outer member (sl_6 ω_3 step 2) and must not be
applied when both members of the parent's pair are linkers of the attached pair (D_5 ω_1 step 0).

**Not done.** H_0 non-triviality at the 1024-vertex steps (too slow in 12_unique's monomial enumeration); the
D_5 ω_5 steps 0, 1, 16–19 and sl_7 ω_2 N's (running); a gauge test whether the non-root components of sl_5 can be
removed by a first-order homotopy; σ-image analysis of rule M.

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
