# 28 — Using the minimal resolution of the cup: loader, derived Hom, knot-homology functors

## RESUME NOTES (keep up to date; saved after every finished result)

* 2026-11-30 09:05 start (front 28, new agent). Read: README_FOR_PROVERS; 26 §§0, 1.1, 4, 5, 7, 9; 22 "How to run", §4;
  22_load.py, 22_unknot.py, 22_klrw_ops.py, 23_laur.py; klrw: perfect_complex.py (outline), simple_module.py (EBrane,
  KLRWPerfectComplexToEbrane_Homset), derived_functor.py, braiding_functor.py, braided_projectives.py (BraidedProjective),
  homotopy.py (solver), bridge_links.py; 25 §0.0, Cor. 25.3.
* Files of this front: `proofs/28_using_minres.md`, scripts `proofs/checks/28_*.py`, data `proofs/checks/28_data/`, logs
  `proofs/checks/28_logs/`. Nothing else is written.
* Machine shared: other fronts' jobs running at 09:05 (22_load_chunks 6.8 GB, 26_fibre 2 GB, R26b_d2 1.7 GB). Every job of mine
  above ~1 GB runs alone under `22_watch.py`.
* 09:10 environment facts [computed, `28_logs/env.log` to be written]: Sage 10.7; `gurobipy` absent; klrw with inverted
  parameters fails to construct without `glue/patches.py` (`'…invertible_parameters…' has no attribute '_R'`); klrw's
  `BraidingFunctor(1)` on the sl_3 ω_1 brane over the polynomial algebra fails (`'NoneType' object has no attribute
  'is_zero'`, the klrw bug named in 22 §4). Per the rules I do NOT install `glue/patches.py`; so: exact Laurent arithmetic
  is done by exponent bookkeeping on top of klrw's polynomial algebra (as 23_laur.py), linear algebra at parameters 1 and
  at random rational points; klrw's braiding functor is unavailable here (Task 3, §4).
* 09:12 `checks/28_load.py` written and run on the four sl_4 ω_2 files (26 kosz26, 23 kosz, 23 closed, 22 brane): all
  checks pass in ≤ 1.1 s each (§2).
* **09:13:47 PREDICTIONS P28.1–P28.4 recorded (§0)** before any Hom / Ext computation from a minimal resolution.
* 09:14:50 **P28.1 holds** (`28_logs/ebrane_A3_w2.log`): all three sl_4 ω_2 minimal complexes and the brane give chain ranks
  `{(0,0):1,(0,−2):1,(0,−4):2,(0,−6):1,(0,−8):1}`, zero differential, homology `1+q^-2+2q^-4+q^-6+q^-8`, at parameters 1 and at
  a random point; klrw's own `KLRWPerfectComplexToEbrane_Homset` on the exported state complex gives the same (no `Q`-classes).
* 09:25:37 **P28.3, P28.4 hold for sl_4 ω_2** (`28_logs/batch_A3.log`, data `28_data/ext_A3_w2.jsonl`): `Ext(L, Ae_u)` at 6
  states, `j ∈ [−12, 6]`, minimal resolution and brane identical (non-zero only `Ext^8_{−8} = κ` at the 2 support states);
  random point and 23's closed complex the same; `Tor(e_uA, L)`, `j ∈ [−6, 16]`, only `(0,0)` at support states. Adapter
  identity `H(P^st) = H(P) ⊕ Q` holds at every `(h, j)` (and `Q` contributes: the naive state complex is NOT a resolution).
* 09:22 `checks/28_extLL.py` written (Ext(L,L) with klrw-free gradings, `FastDegree` validated = klrw degree on all entries
  of the sl_4, D_4, sl_5 files, `28_logs/load_small.log`).
* 09:27:15 **P28.2 holds in all seven cases and for the four branes run** (`28_data/extLL.jsonl`, `28_logs/extLL_*.log`,
  batch `checks/28_batch_extLL.sh`): Betti numbers of `G/P_ω`, `t`-degree 0, zero differential, parameters 1 and random point;
  D_5 ω_5 (20 108 summands, 318 706 entries) in 10 s / 1.16 GB; every entry of every file grading-consistent and every type
  linear (one offset per type).
* 09:28 klrw unknot + unlink: first run (not under the watchdog, by mistake) killed by me at 3.7 GB during `P^st @ P^st`;
  the brane part had finished (brane @ brane 9216 projectives, 183 s, homology = square of the unknot). Rerun as
  `checks/28_batch_unlink.sh` under the watchdog (8 GB), started 09:31; nothing else of mine runs meanwhile.
* 09:36 klrw's own `Hom(cup, cap)` on brane vs exported minimal resolution + adapter: equal for sl_4 ω_2, D_4 ω_1, sl_5 ω_2
  (`28_logs/klrw_unknot_*.log`, `28_data/klrw_unknot.jsonl`); brane route 1.2 / 27.5 / 35.9 s, minimal 0.4 / 10 / 12.7 s.
  The sl_4 unlink brane half had finished again (186 s) but its JSON record failed (Sage Integer; fixed); the minres half
  then had no reference (logs kept as `…_v1_jsonfail.log`, `…_v1_noprev.log`).
* **09:36:53 running `checks/28_batch_round2.sh`** (log `28_logs/batch_round2.out`, prints ROUND2_DONE): sl_4 unlink brane →
  minres (8 GB watchdog) → `28_braidsize.py` (sizes of the braided complexes, no solver) → `28_batch_ext_D4_A4.sh`
  (`Ext(L, Ae_u)` for D_4 ω_1, sl_5 ω_2, `j ∈ [−16, −8]`, data `28_data/ext_D4_A4.jsonl`). If interrupted: rerun the missing steps
  (each log ends with a watchdog line).
* 09:42 **sl_4 ω_2 2-component unlink through klrw** (`28_logs/klrw_unlink_A3_w2_{brane,minres}.log`): brane @ brane (9216
  projectives) 194.5 s / 3.40 GB; minimal `P^st @ P^st` (10 000) + adapter 81 s / 1.63 GB; both `(1+q^-2+2q^-4+q^-6+q^-8)^2`.
  09:39 queued `checks/28_batch_round3.sh` (after round 2: `28_env.py` → `28_logs/env.log`; klrw export + Hom-to-cap of the
  D_5 ω_1 and sl_6 ω_2 minimal resolutions, 8 GB watchdog).
* 09:42 braided-complex sizes (`28_logs/braidsize.log`; method reproduces 22's 1536): `F(P^st)` is LARGER than `F(brane)`
  in every case (sl_4 1744 vs 1536 … sl_6 ω_3 14.9 M vs 5.2 M) — §4.4. D_4 / sl_5 `Ext(L, Ae_u)` in `j ∈ [−16, −8]`: P28.3
  holds (`28_logs/ext_{D4_w1,A4_w2}_*.log`); window too narrow, so **round 4** queued 09:42:50
  (`checks/28_batch_round4.sh`, waits for ROUND3_DONE; `j ∈ [−16, 0]`, minimal + brane, seed, Tor; data
  `28_data/ext_D4_A4_wide.jsonl`, logs `28_logs/extw_*.log`).
* 09:43 env.log written (§4.2: blockers confirmed); §§1–6 written.
* 09:49 round 3 done: klrw export + Hom-to-cap of the D_5 ω_1 (169 s, 2.13 GB) and sl_6 ω_2 (231 s, 2.67 GB) minimal
  resolutions, = direct = H^*(G/P) (`28_logs/klrw_export_*.log`; §4.5). Round 4 (wide windows D_4 / sl_5) running; when done:
  write §3.5 (insert before §4), update §6 if anything fails.
* 09:56 round 4 stopped by me: the slice `j = 0` of D_4 ω_1 took > 6 min and 2 GB (chain dimension ~ 12 000 at `j = −2`,
  164 s); log kept as `28_logs/extw_D4_w1_supp_minres_v1_stopped_j0.log` (all `j ∈ [−16, −1]` finished there, P28.3 pattern).
  **Round 5 running** (`checks/28_batch_round5.sh`, prints ROUND5_DONE in `28_logs/batch_round5.out`): same runs with
  `j ≤ −2` (D_4) / `j ≤ −4` (sl_5), Tor `j ∈ [−4, 10]`; data `28_data/ext_D4_A4_wide.jsonl`, logs `28_logs/extw_*.log`.
* 10:04 round 5, first two runs: D_4 ω_1 at `W1 1 2 3 4 2 1 W1`, `j ∈ [−16, −2]`: minimal and brane both `Ext^12_{−12} = κ`
  only (minimal: chain dim 16 331, 185 s, 1.13 GB; brane: 25 917, 257 s, 2.06 GB). Remaining runs going.
* 10:17 **round 5 done; P28.3, P28.4 hold for D_4 ω_1 and sl_5 ω_2** (§3.5 written): support / second support / inside /
  outside states, random point, Tor; minimal = brane at both support states (sl_5: minimal 36 s, brane 421 s).
  10:15 queued round 6 (`checks/28_batch_round6.sh`: sl_5 support state, slices `j = −3, −2`, minimal and brane; logs
  `28_logs/extw_A4_w2_supp_*_j-3-2.log`); if it does not finish, §3.5 stands with `j ≤ −4` for sl_5.
* 10:27 round 6: minimal resolution, sl_5 support state, `j = −3, −2`: 0 (593 s, 1.27 GB; added to §3.5). The brane slice
  (expected ≫ 10 min, the brane being 12× slower on sl_5) was stopped by me (`…_brane_j-3-2_stopped.log`). **Nothing of mine
  runs any more.** Final report sent after this note.
* Shutdown request (coordinator, after 10:27): checked with `ps` — no job of this front is running (no `28_*` process, no
  waiting batch loop). The only unfinished piece is the stopped brane slice of round 6, optional. To rerun it alone:
  `cd proofs/checks; python3 22_watch.py --mem-gb 4 --timeout 7200 --log 28_logs/extw_A4_w2_supp_brane_j-3-2.log -- sage
  -python 28_hom.py 22_data/brane_A4_w2_canon.json.gz --brane proj "W2 2 1 3 2 4 3 W3" --jmin -3 --jmax -2 --json
  28_data/ext_D4_A4_wide.jsonl` (expected: zero cohomology, as for the minimal resolution).

## 0. Predictions (recorded 2026-11-30 09:13:47, before any Hom / Ext computation of this front)

Notation: `N = dim G/P_ω` (= half the length of the resolution); klrw's link-homology bigrading of a class of
`Hom(P_•, L)` coming from a summand in homological degree `h` with equivariant degree `eq` is `(t, q) = (h + eq, eq)`
(`klrw.simple_module.KLRWPerfectComplexToEbrane_Homset`); `L` = klrw's E-brane `EBrane(ω)` (22 §4: the cap of
`bridge_links`, = the cup `L` of 20 §5). `Ext^h(L, M)_j` = cohomology of `Hom(P_•, M)` in internal degree `j` (§1.3) [reference corrected afterwards: the conventions are in §3].

* **P28.1 (22 §4 reproduced from the minimal resolution).** For sl_4 ω_2, `Hom(P_•, L)` computed from each of the three
  stored minimal complexes (`26_data/kosz26_A3_w2.json`, `23_data/kosz_A3_w2.json`, `23_data/closed_A3_w2.json`) has
  chain ranks by `(t, q)` exactly `{(0,0): 1, (0,−2): 1, (0,−4): 2, (0,−6): 1, (0,−8): 1}`, zero differential, and
  homology `1 + q^-2 + 2q^-4 + q^-6 + q^-8` — the brane's numbers in 22 §4, in every bigrading. The same at parameters 1
  and at a random rational point. Through klrw's own `KLRWPerfectComplexToEbrane_Homset` on the exported state complex,
  minus the classes of `Q` (§1.2), the same polynomial.
* **P28.2 (`Ext^*(L, L) = H^*(G/P_ω)`).** In every case computed, `Hom(P_•, L)` has zero differential, only summands of
  the cover type contribute, all classes sit in `t`-degree 0, and the homology is `Σ_μ q^{−2(ρ, ω − μ)}` (μ over the weights
  of `V(ω)`), i.e. `Ext^{2i}(L, L⟨2i⟩)` = number of Schubert cells of dimension `i`:
  sl_4 ω_2 `Gr(2,4)`: 1,1,2,1,1; D_4 ω_1 `Q^6`: 1,1,1,2,1,1,1; sl_5 ω_2 `Gr(2,5)`: 1,1,2,2,2,1,1; D_5 ω_1 `Q^8`:
  1,1,1,1,2,1,1,1,1; sl_6 ω_2 `Gr(2,6)`: 1,1,2,2,3,2,2,1,1; sl_6 ω_3 `Gr(3,6)`: 1,1,2,3,3,3,3,2,1,1; D_5 ω_5 `OGr(5,10)`:
  1,1,1,2,2,2,2,2,1,1,1. For D_4 ω_1 and sl_5 ω_2 also equal, bigrading by bigrading, to klrw's `Hom(brane, cap)` on the
  stored branes (`22_data/brane_D4_w1_stored.json.gz`, `brane_A4_w2_canon.json.gz`).
* **P28.3 (`Ext^*(L, A e_u)`, Thm 25.6 + Cor. 25.3).** In the window of internal degrees computed: for `u` in the support
  of `L` (cover states `W_ω w W_{ω*}`), `Ext^h(L, Ae_u)_j` is one-dimensional at `(h, j) = (2N, −2N)` and zero elsewhere;
  for every other state `u` (with all black strands between the reds, or with a black strand outside them) it is zero.
  sl_4 ω_2 (`2N = 8`) from the minimal resolution and from the brane (same numbers); D_4 ω_1, sl_5 ω_2 (`2N = 12`) at one
  support state and one other state.
* **P28.4 (`Tor_*(e_u A, L)`: exactness).** `H_h(e_u A ⊗_A P_•)_j = κ` for `(h, j) = (0, 0)` if `u` is a cover state and 0
  otherwise, in the window computed (sl_4 ω_2).

## 1. How a summand `A·g` is represented (Task 1, the design decision)

**Data.** Every stored summand is a triple `(s, g, h)`: a state `s`, a degree-0 idempotent `g ∈ e_sAe_s` (the state
idempotent, a product of nil-Hecke divided-power idempotents `r_c^{−1}x_iψ_i`, `NH_3` idempotents, or a complement
`g_s − Σε_T`), and the homological degree `h`. The module is `Ag` (left module; an entry `a: P_src → P_tgt` is right
multiplication, products first-then, 26 §4). klrw's complex class `KLRWPerfectComplex` knows only `Ae_s`
(`KLRWIrreducibleProjectiveModule(state, degree)`); klrw has no notion of an idempotent other than `e_s`
(`grep idempotent klrw/*.py`).

**Lemma 28.1 [proved here].** Let `P = (⊕_i Ag_i[h_i], d)` be a complex whose entries satisfy `a_{ij} ∈ g_iAg_j` (checked
for every stored entry, §2), and let `P^st := (⊕_i Ae_{s_i}[h_i], d)` be the complex of state projectives with the *same*
entries. Then `P^st = P ⊕ Q` as complexes, `Q := ⊕_i A(e_{s_i} − g_i)[h_i]` with zero differential.
*Proof.* `Ae_s = Ag ⊕ A(e_s − g)` since `g` is an idempotent of `e_sAe_s`. For `x ∈ Ae_{s_i}`, `x·a_{ij} = x·g_ia_{ij}g_j`: on
`A(e − g_i)` this is `x(e − g_i)g_i a g_j = 0`, and its image lies in `Ag_j`. So `d` is block diagonal for the two
decompositions, with block `0` on `Q`. ∎
*Consequences.* (i) Option (a) of the brief — keep `Ae_s` and put `g` into the maps — gives a complex of projectives
that is **not** a resolution of `L` whenever some `g_i ≠ e_{s_i}`: `H(P^st) = L ⊕ ⊕_i A(e_{s_i} − g_i)[h_i]`, non-zero in
degrees `h_i ≥ 1` (computed: §3.3, the `Q` column — e.g. sl_4 ω_2 at `u = W2 2 1 3 2 W2`, `j = −8`: `Ext(L, Ae_u)` is
`κ` in degree 8, the naive state complex gives `κ` in degree 8 plus `κ^4` in degree 7). The cure by a contractible
complement `A(e − g) → A(e − g)` only moves the problem one degree up (to make the new term a state projective one needs
`Ag` again, and so on): the Eilenberg-swindle complex `… → Ae_s → Ae_s → …` (maps `g`, `1 − g` alternately) is
unbounded, so it is not available. A bounded complex of state projectives homotopy equivalent to `P` exists (the brane is
one), but there is no general recipe to obtain it from `P`. (ii) Option (a) **is** the right *adapter* for functors that
accept only state projectives: for any additive functor `F` on complexes of projectives (all derived functors are),
`F(P^st) ≅ F(P) ⊕ F(Q)`, and `F(Q) = ⊕_i F(A(e_{s_i} − g_i))[h_i]` can be removed summand by summand; on homology,
`H(F(A(e − g))) = (1 − F(g))·H(F(Ae_s))`, because the homotopy class `F(g)` acts on `H(F(Ae_s))` as an idempotent. For
`F = Hom_A(−, M)` this is just `(e − g)M`.

**Choice for the deliverable: option (b) [proved here; standard].** `Hom_A(Ag, M) = gM` (`f ↦ f(g)`, inverse `m ↦ (x ↦ xm)`)
and `N ⊗_A Ag = Ng` (`n ⊗ xg ↦ nxg`). An entry `a ∈ g_iAg_j` (right multiplication `Ag_i → Ag_j`) induces
`Hom(Ag_j, M) → Hom(Ag_i, M)`, `m ↦ a·m`, and `Ng_i → Ng_j`, `n ↦ n·a`. Hence for any left module `M` (resp. right module `N`)
given by its action,
  `RHom_A(L, M) = H(⊕_i g_iM ⊗ (shifts), m ↦ a m)`,   `N ⊗^L_A L = H(⊕_i Ng_i, n ↦ n a)`,
with no complex class at all: only the products `g·m`, `a·m` (resp. `n·g`, `n·a`) are needed. Implemented for `M = L` (klrw's
own E-brane module), `M = Ae_u` and `N = e_uA` degree by degree (`checks/28_hom.py`), and on klrw's side through the adapter
of (ii) (`28_load.MinRes.state_complex`, `28_hom.klrw_hom_to_ebrane`, `28_klrw_unknot.py`). This is correct (Lemma 28.1 and the
two identities) and simplest (no new complex class, no homotopy idempotents to split).

## 2. The loader `checks/28_load.py` (Task 1)

*Input formats* (all read by `MinRes.from_minres_file`): 26's `kosz26_CASE.json`, `kosz26L_CASE.json.gz`,
`kosz26p1_CASE.json[.gz]` and 23's `kosz_CASE.json`, `closed_A3_w2.json` (keys `summands` = list of `{id, type, h, state,
idempotent}`, `differential` = list of `{src, tgt, element}`; an element is a list of terms `{right_state, word, dots, coeff,
laurent}` meaning `coeff · laurent-monomial · dots(at the left state) · KLRWBraid(right_state, word)`); and 22's branes
(`MinRes.from_brane_file`, format `22-brane-v1`, all `g = e_s`), so that every computation below runs on both with the same
code. Gzipped files are read directly (no `gunzip` needed).

*Objects.* `R = load(path)` gives `R.summands[i] = {id, h, type, state (klrw state), text, g (exact Laurent idempotent or None
for e_s), eq}`, `R.entry(src, tgt)` (exact element over `ℚ[params^{±1}]`, parsed lazily), `R.by_h`, `R.out`, `R.inc`, `R.cover`.
A Laurent element is `{(klrw braid, dot exponents): {parameter exponents: c ∈ ℚ}}`; products use klrw's polynomial
algebra over ℚ (all scalings on) on parameter-free basis terms and add parameter exponents, exactly as 23_laur.py
(23 round 5) does; `R.ctx.at(x, point)` evaluates at a point of `(ℚ^×)^params` (`point()` = all 1, `point(seed=…)` a random
non-zero rational point). klrw's own Laurent algebra is not used: under Sage 10.7 it needs `glue/patches.py`, which this
front does not install (§0 RESUME NOTES 09:10).

*Grading shifts* (not stored in the files) are recovered by `R.gradings()`: `eq(cover) = 0` and `deg(entry) = eq(tgt) −
eq(src)` (klrw's convention, 22_load), propagated through all entries; every entry must be consistent, and for every type
`T` the number `−(h + eq)` must be the same for all summands of type `T` (linearity, Cor. 25.7): this is the offset
`o_T` of `P'_T = Ag_T⟨o_T⟩`. `gradings(fast=True)` computes entry degrees combinatorially from the stored terms
(`FastDegree`: crossing degrees `−(α_i, α_j)`, red–black `+1` on equal colour, dots `2`), equal to klrw's degree on every
entry of the sl_4, D_4, sl_5 files.

*Checks run by `sage -python 28_load.py FILE [--check all|N] [--klrw] [--negctrl]`* [computed, exact over `ℚ[params^{±1}]`;
logs `28_logs/load_small.log`, `ebrane_A3_w2.log`]:

| file | summands / entries / non-trivial `g` | (2) `g² = g` | (3) `a ∈ gAg'` | (4) `d² = 0` (Laurent) | (5) grading consistent, linear; offsets `o_T` | (6) klrw accepts `P^st` | time |
|---|---|---|---|---|---|---|---|
| `26_data/kosz26_A3_w2.json` | 100 / 432 / 40 | 12/12 | 262/262 | 99/99 sources | yes; `0`: 22 types, `1`: 12 | yes | 3 s |
| `23_data/kosz_A3_w2.json` | 100 / 451 / 40 | 12/12 | 271/271 | 99/99 | yes; 22 / 12 | yes | 3 s |
| `23_data/closed_A3_w2.json` | 100 / 438 / 40 | 12/12 | 268/268 | 99/99 | yes; all 34 types `0` (one-term Serre idempotents at non-whole states) | yes | 3 s |
| `22_data/brane_A3_w2.json.gz` (brane) | 96 / 457 / 0 | — | — | 95/95 | yes, = the file's `eq` at all 96 | yes | 3 s |
| `26_data/kosz26L_D4_w1.json.gz` | 554 / 3888 / 372 | 77/77 | 300 sampled | 300 sampled | yes; 47 / 53 / 24 (`o = 0/1/2`) | yes | 22 s |
| `26_data/kosz26_D4_w1.json` | 554 / 3888 / 372 | 77/77 | 300 sampled | 300 sampled | yes; 47 / 53 / 24 | yes | 22 s |
| `26_data/kosz26_A4_w2.json` | 692 / 4847 / 464 | 88/88 | 300 sampled | 300 sampled | yes; 55 / 60 / 28 | yes | 25 s |
| D_5 ω_1, sl_6 ω_2, sl_6 ω_3 (`kosz26L`), D_5 ω_5 (`kosz26L`), branes D_5 ω_1, sl_6 ω_2, sl_6 ω_3 | 2854 / 27 217; 4273 / 43 054; 12 366 / 170 887; 20 108 / 318 706; 2560 / 33 683; 3840 / 56 629; 10 240 / 232 710 | — | — | — | (5) with `fast=True`: yes at every entry (`28_logs/extLL_*.log`) | — | ≤ 10 s, ≤ 1.2 GB |

The negative control (one entry doubled) is caught by (4) (`--negctrl`, sl_4 ω_2). `d² = 0` for the large files was
checked by front 26 (over the Laurent ring); it is not repeated here.

## 3. Validation: derived Hom from the minimal resolution (Task 2)

Conventions (klrw's; `checks/28_hom.py` docstring). Summand `i` in homological degree `h_i` with equivariant degree `eq_i`
(§2); `P(s, eq)` has `x ∈ Ae_s` in internal degree `deg x − eq`, so `Hom(P_i, M)_j = (g_iM)_{j−eq_i}` and
`(N ⊗ P_i)_j = (Ng_i)_{j+eq_i}`. `Ext^h(L, M)_j := H^h(Hom(P_•, M)_j)`. klrw's link-homology bigrading of a class of
`Hom(P_•, L)` from summand `i` is `(t, q) = (h_i + eq_i, eq_i)`. All linear algebra exact over ℚ at a point of `(ℚ^×)^params`:
all parameters 1 (klrw's convention for E-branes) and one random rational point (`seed 7`: `r_1 = 3/4, r_2 = −2/7, …`). By
20 Lemma 1.1 (all data multi-homogeneous) parameters 1 is generic; the random point checks the Laurent coefficients
independently.

### 3.1 22 §4 reproduced: `Hom(cup, cap)` for sl_4 ω_2 (P28.1) [computed; `28_logs/ebrane_A3_w2.log`, `klrw_unknot_A3_w2.log`]

What 22 §4 computed: klrw's `KLRWPerfectComplexToEbrane_Homset(brane, EBrane(ω_2)).homology()` — the unknot of
`bridge_links`, i.e. `Hom(cup, cap)` with the cap = the simple module `L` — on the brane `22_data/brane_A3_w2.json.gz`:
chain ranks `{(0,0):1,(0,−2):1,(0,−4):2,(0,−6):1,(0,−8):1}`, homology `1 + q^-2 + 2q^-4 + q^-6 + q^-8` (= `q^{-4}[4][3]/[2]`).

| complex | route | chain ranks by `(t, q)` | differential | homology |
|---|---|---|---|---|
| brane (22 §4, re-run here) | klrw `KLRWPerfectComplexToEbrane_Homset` | `(0,0):1, (0,−2):1, (0,−4):2, (0,−6):1, (0,−8):1` | 0 | `1+q^-2+2q^-4+q^-6+q^-8` |
| brane | `28_hom.py` (direct), parameters 1 / random point | the same | 0 | the same |
| `26_data/kosz26_A3_w2.json` (minimal) | direct, parameters 1 / random point | the same | 0 | the same |
| same | klrw's interface on `P^st` + adapter (`Q`-classes: none) | the same | 0 | the same |
| `23_data/kosz_A3_w2.json`, `23_data/closed_A3_w2.json` (minimal) | direct (both points) and klrw + adapter | the same | 0 | the same |

**P28.1 holds** in every bigrading. Only the 6 summands of the cover type (`h = 0, 2, 4, 4, 6, 8`) sit at cover states; at
each, `g` acts by 1 on `e_sL`. *How much this tests* (as 22 §4 says for the brane): `Hom(P_•, L)` has zero differential for
degree reasons (no entry joins two cover-type summands), so the value depends only on the states, the idempotents' action on
`L` and the gradings recovered in §2 — a check of the grading normalisation, the idempotent handling and the interface, not
of the maps. The maps are tested in §3.3–3.4.

### 3.2 `Ext^*(L, L) = H^*(G/P_ω)` in every stored case (P28.2) [computed; `28_data/extLL.jsonl`, `28_logs/extLL_*.log`]

`checks/28_extLL.py` (gradings by `FastDegree`; klrw only for the E-brane basis and the actions); batch
`checks/28_batch_extLL.sh` under the watchdog.

| case | complex | summands / entries | Betti numbers of `Ext^{2i}(L, L⟨2i⟩)`, `i = 0, 1, …` | = P28.2 (both points) | load + compute | peak RSS |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | minimal (26) / brane | 100 / 432; 96 / 457 | 1,1,2,1,1 | yes / yes | 0.6 s / 0.7 s | 0.35 GB |
| D_4 ω_1 | minimal (26L) / brane `stored` | 554 / 3888; 512 / 4235 | 1,1,1,2,1,1,1 | yes / yes | 0.7 s / 0.8 s | 0.35 GB |
| sl_5 ω_2 | minimal (26) / brane `canon` | 692 / 4847; 640 / 5548 | 1,1,2,2,2,1,1 | yes / yes | 0.8 s / 0.8 s | 0.36 GB |
| D_5 ω_1 | minimal (26) / brane | 2854 / 27 217; 2560 / 33 683 | 1,1,1,1,2,1,1,1,1 | yes / yes | 1.0 s / 1.3 s | 0.40 / 0.42 GB |
| sl_6 ω_2 | minimal (26) / brane | 4273 / 43 054; 3840 / 56 629 | 1,1,2,2,3,2,2,1,1 | yes / yes | 1.4 s / 2.0 s | 0.43 / 0.47 GB |
| sl_6 ω_3 | minimal (26L) / brane | 12 366 / 170 887; 10 240 / 232 710 | 1,1,2,3,3,3,3,2,1,1 | yes / yes | 3.7 s / 6.2 s | 0.76 / 0.96 GB |
| **D_5 ω_5** | minimal (26L); **no whole brane exists** (22 R2.5b) | 20 108 / 318 706 | 1,1,1,2,2,2,2,2,1,1,1 | yes | 6.7 s | 1.16 GB |

In every case: all classes in `t`-degree 0, zero differential, only cover-type summands at cover states (8, 10, 10, 15,
20, 16 of them), `g` acting by 1 there; every entry grading-consistent and every type linear. Same caveat as §3.1.

### 3.3 `Ext^*(L, Ae_u)` degree by degree (P28.3) — a test that sees the maps [computed; `28_data/ext_A3_w2.jsonl`, `28_logs/batch_A3.log`]

`sage -python 28_hom.py FILE proj "STATE" --jmin a --jmax b`: for every internal degree `j` the finite complex
`⊕_i (g_iAe_u)_{j−eq_i}` (klrw basis: one braid per colour-preserving bijection × dot monomials at the left state; images of
`g_i` computed), differential `y ↦ a·y`, cohomology by exact ranks over ℚ. Built-in checks at every `j`: every product lands
in the enumerated basis, `d² = 0`, `G·Δ·G = Δ·G` and `Δ·G = Δ` (the differential preserves the images of the idempotents
and kills their kernels — Lemma 28.1 numerically), and the adapter identity `H(P^st) = H(P) ⊕ Q` (column "naive").
Theorem 25.6 + Cor. 25.3 predict: `κ` at `(h, j) = (8, −8)` for the two support states, 0 elsewhere.

| `u` (sl_4 ω_2) | kind | minimal resolution: non-zero `Ext^h_j`, `j ∈ [−12, 6]` | brane: same window | chain dim. minimal / brane | naive `P^st` (minimal, `g` ignored) at `j = −8` | time minimal / brane |
|---|---|---|---|---|---|---|
| `W2 2 1 3 2 W2` | support | `Ext^8_{−8} = κ` only | `Ext^8_{−8} = κ` only | 12 409 / 15 351 | `h=7: κ^4, h=8: κ` (wrong) | 23 s / 19 s |
| `W2 2 3 1 2 W2` | support | `Ext^8_{−8} = κ` only | the same | 12 409 / 15 351 | the same | 23 s / 19 s |
| `W2 2 2 1 3 W2` | all blacks inside, not in supp `L` | 0 | 0 | 12 994 / 16 156 | non-zero | 22 s / 19 s |
| `W2 1 2 3 2 W2` | inside, not in supp `L` | 0 | 0 | 9 240 / 11 526 | non-zero | 14 s / 15 s |
| `2 W2 1 3 2 W2` | black strand left of `W_L` (Cor. 25.3) | 0 | 0 | 7 964 / 9 728 | non-zero | 13 s / 11 s |
| `W2 2 1 3 W2 2` | black strand right of `W_R` (Cor. 25.3, mirror) | 0 | 0 | 7 964 / 9 606 | non-zero | 14 s / 12 s |

Also: random rational point (`seed 7`) and 23's `closed_A3_w2.json` at the first and third state, `j ∈ [−12, 2]`: the same.
**P28.3 holds for sl_4 ω_2; the minimal resolution and the brane give the same cohomology in all 6 × 19 degrees computed.**
The window covers every degree in which the complex is non-zero up to `j = 6`, i.e. element degrees up to 6 in `P_0`
and up to 14 in `P_8`; it is a finite check, not a proof of vanishing for all `j` (that is Thm 25.6).

### 3.4 `Tor_*(e_uA, L)`: exactness of the minimal resolution, degree by degree (P28.4) [computed; same files]

`… tor "STATE"`: `H_h(e_uA ⊗_A P_•)_j = H_h(e_uP_•)_j`, complexes `⊕_i (e_uAg_i)_{j+eq_i}`, differential `y ↦ y·a`.

| `u` | minimal, `j ∈ [−6, 16]` | brane, `j ∈ [−6, 16]` | chain dim. minimal / brane | time |
|---|---|---|---|---|
| `W2 2 1 3 2 W2` (support) | `H_0 = κ` in `j = 0` only | the same | 21 685 / 26 727 | 22 s / 27 s |
| `W2 2 3 1 2 W2` (support) | `H_0 = κ` in `j = 0` only (window `[−6, 8]`) | — | 1 213 | 0.6 s |
| `W2 2 2 1 3 W2` | 0 | 0 | 22 464 / 27 924 | 24 s / 30 s |
| `2 W2 1 3 2 W2` | 0 | 0 | 14 734 / 17 786 | 13 s / 15 s |

**P28.4 holds**: in these windows `e_uP_•` is exact except `H_0 = e_uL`, for the minimal resolution and the brane alike.
(This is a direct, degree-wise exactness check of the stored complex, independent of 26's coinvariant / fibre criteria.)

### 3.5 D_4 ω_1 and sl_5 ω_2: `Ext^*(L, Ae_u)` and `Tor_*(e_uA, L)` (P28.3, P28.4; `2N = 12`) [computed; `28_data/ext_D4_A4_wide.jsonl`, `28_logs/extw_*.log`, batch `checks/28_batch_round5.sh`]

Prediction (P28.3): `κ` at `(h, j) = (12, −12)` at support states, 0 elsewhere; (P28.4) `H_0 = κ` at `j = 0` at support states.
Windows end at `j = −2` (D_4) / `−4` (sl_5): the slice `j = 0` of D_4 ω_1 did not finish in 6 min at 2 GB and was stopped
(`…_v1_stopped_j0.log`, all `j ≤ −1` of that run as predicted).

| case, `u` | kind | complex | window | non-zero cohomology | chain dim. | time, peak RSS |
|---|---|---|---|---|---|---|
| D_4 ω_1 `W1 1 2 3 4 2 1 W1` | support | minimal (26L) | `Ext`, `[−16, −2]` | `Ext^12_{−12} = κ` only | 16 331 | 185 s, 1.13 GB |
| same | support | **brane** (`stored`) | `[−16, −2]` | `Ext^12_{−12} = κ` only | 25 917 | 257 s, 2.06 GB |
| same | support | minimal, random point | `[−16, −4]` | `Ext^12_{−12} = κ` only | 4 607 | 28 s |
| D_4 ω_1 `W1 1 2 4 3 2 1 W1` | support | minimal | `[−16, −4]` | `Ext^12_{−12} = κ` only | 4 607 | 25 s |
| D_4 ω_1 `W1 2 1 3 4 2 1 W1` | inside, not in supp `L` | minimal | `[−16, −2]` | 0 | 9 678 | 88 s |
| D_4 ω_1 `1 W1 2 3 4 2 1 W1` | black left of `W_L` | minimal | `[−16, −2]` | 0 | 6 824 | 40 s |
| sl_5 ω_2 `W2 2 1 3 2 4 3 W3` | support | minimal (26) | `[−16, −4]` | `Ext^12_{−12} = κ` only | 5 521 | 36 s, 0.58 GB |
| same, slices `j = −3, −2` (round 6) | support | minimal | `[−3, −2]` | 0 | 14 164 | 593 s, 1.27 GB |
| same | support | **brane** (`canon`) | `[−16, −4]` | `Ext^12_{−12} = κ` only | 8 615 | 421 s, 0.65 GB |
| sl_5 ω_2 `W2 1 2 3 2 4 3 W3` | inside, not in supp `L` | minimal | `[−16, −4]` | 0 | 2 980 | 15 s |
| sl_5 ω_2 `2 W2 1 3 2 4 3 W3` | black left of `W_L` | minimal | `[−16, −4]` | 0 | 1 980 | 9 s |
| D_4 ω_1 `W1 1 2 3 4 2 1 W1` | support | minimal | `Tor`, `[−4, 10]` | `H_0 = κ` at `j = 0` only | 16 331 | 33 s |
| sl_5 ω_2 `W2 2 1 3 2 4 3 W3` | support | minimal | `Tor`, `[−4, 10]` | `H_0 = κ` at `j = 0` only | 19 685 | 49 s |

**P28.3 and P28.4 hold for D_4 ω_1 and sl_5 ω_2** in every degree computed; minimal resolution = brane at both support
states; the adapter identity `H(P^st) = H(P) ⊕ Q` holds at every `(h, j)` of every run.

## 4. Knot-homology functors: what klrw offers, what runs here, what the minimal resolution needs (Task 3)

### 4.1 How klrw computes link homology [read in `klrw/` (read-only)]

`klrw/bridge_links.py` (`ColoredOrientedBridgeLink.link_homology`): for a bridge presentation with `b` bridges and a braid
word, (1) the cup brane `standard_ebranes(Φ, λ)` per bridge, combined by the exterior tensor product `@`
(`KLRWPerfectComplex.__matmul__`); (2) for each letter `i` of the braid, `BraidingFunctor(i)` (`klrw/braiding_functor.py`):
a `KLRWDerivedFunctor` (`klrw/derived_functor.py`) that replaces every state projective `Ae_s` by klrw's `BraidedProjective`
(`klrw/braided_projectives.py`, a complex of projectives; for the red-red crossing it has `_component_rank_(n)` terms, `n` =
black strands between the two reds) and every entry by a chain map (`on_klrw_elements`: products of Ext⁰ classes of
crossing / dot chain maps, representatives), then assembles the image as an iterated cone with homotopy corrections
(`klrw/cones.KLRWIteratedCone`, solving for homotopies in `klrw/homotopy.py`); (3) the cap `EBrane(colours)` (the simple
module, one-dimensional at each cover state, dots and parameters acting by 0 / 1) and
`KLRWPerfectComplexToEbrane_Homset(cup, cap).homology()`. All interfaces take a `KLRWPerfectComplex`, i.e. **state
projectives only**.

### 4.2 What runs in this environment without `glue/patches.py` [computed; `28_logs/env.log`, `checks/28_env.py`]

| klrw operation | here (no `glue/patches.py`) |
|---|---|
| `KLRWAlgebra(…, invertible_parameters=True)` (Laurent dot algebra) | **fails** under Sage 10.7 (`… has no attribute '_R'`) |
| `import gurobipy` (needed by `homotopy.solve_system`, `perfect_complex_corrections.solve_system`) | **absent** |
| `KLRWPerfectComplex` over the polynomial algebra (its `d² = 0` assertion) | works |
| exterior tensor product `C @ C` | works |
| `KLRWPerfectComplexToEbrane_Homset(C, EBrane(…)).homology()` (link homology for an empty braid) | works |
| `BraidingFunctor(1)(C)` over `ℤ[params]` | **fails** (klrw bug: `NoneType` has no `is_zero`, `homotopy._homotopy_iterations_` via `cones._find_homotopy_`) — already for the sl_3 ω_1 brane |
| `C.hom_set(C).homology()` (graded basis by klrw's ILP) | **fails** (`NotImplementedError`; the ILP is Gurobi-based) |

### 4.3 Computed through klrw's own link-homology interface: unknot and 2-component unlink [computed; `28_data/klrw_unknot.jsonl`, `28_logs/klrw_unknot_*.log`, `klrw_unlink_A3_w2_*.log`]

`sage -python 28_klrw_unknot.py MINRES BRANE [--unlink]`: the brane through 22's loader (`22_load.to_klrw`), the minimal
resolution through `state_complex()` (Lemma 28.1) and the adapter; then exactly what `bridge_links` does for an empty braid
(`KLRWPerfectComplexToEbrane_Homset(…, EBrane(λ[, λ])).homology()`, parameters 1, homology over ℚ).

| invariant | case | brane: projectives, time, peak RSS | minimal resolution (`P^st`, adapter): summands, time, peak RSS | homology (both) |
|---|---|---|---|---|
| unknot `Hom(cup, cap)` | sl_4 ω_2 | 96, 1.2 s | 100, 0.4 s; `Q`-classes 0 | `1+q^-2+2q^-4+q^-6+q^-8` |
| unknot | D_4 ω_1 | 512, 27.5 s | 554, 10 s; 0 | `1+q^-2+q^-4+2q^-6+q^-8+q^-10+q^-12` |
| unknot | sl_5 ω_2 | 640, 35.9 s | 692, 12.7 s; 0 | `1+q^-2+2q^-4+2q^-6+2q^-8+q^-10+q^-12` |
| 2-component unlink `Hom(cup@cup, cap@cap)` | sl_4 ω_2 | 9216, 194.5 s, 3.40 GB | 10 000, 81 s, 1.63 GB; 0 | `(1+q^-2+2q^-4+q^-6+q^-8)^2` |

(Peak RSS of the single-bridge runs ≤ 1.03 GB for the whole script.) **The minimal resolution reproduces the brane's
values in klrw's own interface**, at 0.4–0.5 of the time and memory. As in §3.1 these values do not see the maps
(no entry joins two summands at cover states, for both inputs).

### 4.4 The braiding functor: not runnable here; what the minimal resolution needs

**Blocked [computed, `28_logs/env.log`].** klrw's `BraidingFunctor` cannot run in this environment without
`glue/patches.py`: over the polynomial parameter ring the homotopy iteration crashes on the klrw bug of 22 §4
(`initial_approximation = None` in `homotopy._homotopy_iterations_`) already for the sl_3 ω_1 brane; with inverted parameters
klrw's Laurent dot algebra does not construct under Sage 10.7; and every homotopy correction (iterated cone, and the
braided projectives whose middle colour is adjacent to colours on both sides) calls `solve_system`, i.e. `gurobipy`, which is
not installed. 22 §4 ran it only with `glue/patches.py` installed (sl_4 ω_2 brane: 1536 projectives, 74 s, 1.13 GB,
`Hom(braided cup, cap) = t^2q^6(1+q^-2+2q^-4+q^-6+q^-8)`, `22_logs/klrw_ops_A3_w2.log`). This front does not install it
(rules), so **no braided invariant is computed from the minimal resolution here.**

**The adapter that is needed, precisely** (built: `state_complex()`; the remaining step is one klrw call per summand).
For `F = BraidingFunctor(i)` and a cap `E`:
1. `cx, pos, mdeg = R.state_complex()` (klrw's `KLRWPerfectComplex` of `P^st`; for `BraidingFunctor` it must be built over ℤ
   with inverted parameters — `g_i` contains `r^{−1}` — i.e. in the patched environment of 22 §4; klrw's solver also needs
   integer coefficients: the sl_4 ω_2, sl_5 ω_2 and sl_6 ω_3 files are integral, `kosz26L_D4_w1` has `±1/2` and would need a
   rescaling of summands);
2. `B = F(cx)`, `H = KLRWPerfectComplexToEbrane_Homset(B, E).homology()` = `H(Hom(F(P), E)) ⊕ ⊕_i H(Hom(F(A(e − g_i)), E))[h_i]`
   (Lemma 28.1 + additivity of `F`);
3. for every summand with `g_i ≠ e_{s_i}` (40 of 100 for sl_4 ω_2): `φ_i = F.on_klrw_elements(g_i, representative=True)` (a chain
   endomorphism of klrw's `BraidedProjective(s_i)`, idempotent up to homotopy), its action on `Hom(F(Ae_{s_i}), E)` entrywise
   by `KLRWProjectivesToEBrane_Homset._functor_on_morphism_betweem_projectives_`, and `dim (1 − φ_i^*)·H(Hom(F(Ae_{s_i}), E))` by
   bidegree; subtract these, shifted by the bidegree of summand `i`, from `H`.
*Prediction for whoever runs it (recorded here 09:43, not run by this front):* sl_4 ω_2, one crossing, `Hom(F(P), EBrane(λ*))` =
`t^2q^6 + t^2q^4 + 2t^2q^2 + t^2 + t^2q^-2`, the brane's value — `P ≃ brane` as complexes of projectives (two bounded
projective resolutions of `L`), so `F(P) ≃ F(brane)`; a difference would locate an error in the data or the adapter.

**Cost: for klrw's braiding the minimal resolution is not cheaper** [computed, `checks/28_braidsize.py`,
`28_logs/braidsize.log`; the count method reproduces 22's real sl_4 ω_2 run, 1536]. klrw's image of `Ae_s` has `3^n`
projectives, `n` = black strands between the two reds, and the summands of the minimal resolution are concentrated at
`n = 0` (types with black strands outside the reds) and at large `n`:

| case | brane: projectives → `F(brane)` | minimal: summands → `F(P^st)` | braided projectives needing klrw's corrections (Gurobi), brane / minimal |
|---|---|---|---|
| sl_4 ω_2 | 96 → 1 536 | 100 → 1 744 | 18 / 6 |
| D_4 ω_1 | 512 → 32 768 | 554 → 42 522 | 216 / 160 |
| sl_5 ω_2 | 640 → 40 960 | 692 → 73 122 | 240 / 152 |
| D_5 ω_1 | 2 560 → 655 360 | 2 854 → 962 854 | 1 440 / 760 |
| sl_6 ω_2 | 3 840 → 983 040 | 4 273 → 3 307 547 | 2 085 / 1 347 |
| sl_6 ω_3 | 10 240 → 5 242 880 | 12 366 → 14 919 938 | 6 460 / 3 844 |
| D_5 ω_5 | no whole brane | 20 108 → 109 964 266 | — / 6 669 |

So the advantage of the minimal resolution is for `RHom(L, −)`, `− ⊗^L L` and Hom into simple caps (§§3, 4.3), not for
klrw's braiding as implemented. Two ways to make it pay off (not done): (a) re-choose the representative state of each type
with the fewest black strands between the reds (26 Prop. 26.3 gives all whole states of a type; the entries must then be
transported along explicit isomorphisms `Ag_s ≅ Ag_{s'}`); (b) a braiding functor on summands `Ag` directly (images of
homotopy idempotents), which klrw does not have.

### 4.5 Cost summary: minimal resolution versus brane [computed; all numbers from the logs named above]

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| brane: state projectives / entries | 96 / 457 | 512 / 4235 | 640 / 5548 | 2560 / 33 683 | 3840 / 56 629 | 10 240 / 232 710 | — (stopped on cost, 22 R2.5b) |
| minimal: indecomposable summands / entries | 100 / 432 | 554 / 3888 | 692 / 4847 | 2854 / 27 217 | 4273 / 43 054 | 12 366 / 170 887 | 20 108 / 318 706 |
| `Ext(L, L)` (load + compute), brane / minimal | 0.7 / 0.6 s | 0.8 / 0.7 s | 0.8 / 0.8 s | 1.3 / 1.0 s | 2.0 / 1.4 s | 6.2 / 3.7 s | — / 6.7 s (1.16 GB) |
| `Hom(cup, cap)` in klrw, brane / minimal (adapter) | 1.2 / 0.4 s | 27.5 / 10 s | 35.9 / 12.7 s | brane export killed at 4 GB (R22) / **169 s, 2.13 GB** | not attempted / **231 s, 2.67 GB** | — | — |
| `Ext(L, Ae_u)` at a support state: chain dim., time, brane / minimal | 15 351, 19 s / 12 409, 23 s (`j ≤ 6`) | 25 917, 257 s, 2.06 GB / 16 331, 185 s, 1.13 GB (`j ≤ −2`) | 8 615, 421 s / 5 521, 36 s (`j ≤ −4`) | — | — | — | — |

The D_5 ω_1 and sl_6 ω_2 cells of the klrw row (`28_logs/klrw_export_{D5_w1,A5_w2}.log`): the whole minimal resolution is built as klrw's `KLRWPerfectComplex` (its constructor re-checks `d² = 0` with klrw's own matrix products, over the polynomial ring after the rescaling of §2) and klrw's `Hom(cup, cap)` gives `H^*(Q^8)`, `H^*(Gr(2,6))` — as far as 22 §4 records, the first klrw export of these two cups (22's D_5 ω_1 brane export died at 4 GB; sl_6 ω_2 was not attempted).

Remarks. The brane's state projectives are decomposable (`Ae_s ≅ P'_s ⊗ F_s` and more), so "96 vs 100" undercounts the
brane: its Hom complexes are larger (sl_4: 15 351 vs 12 409 in `Hom(−, Ae_u)`, 26 727 vs 21 685 in `e_u ⊗ −`), and its
entries carry more terms. Time for `Ext(L, Ae_u)` is comparable (the minimal resolution saves products but pays for the
images of the idempotents). Building: the minimal resolutions of 26 cost minutes to 2 h (D_5 ω_5, 26 §9.1); the brane of
D_5 ω_5 was not completed (22 R2.5b).

## 5. How to use the minimal resolution (user-facing)

**The files.** One explicit complex per case, `P_h = ⊕_i Ag_i⟨h + o_{T(i)}⟩`, every summand with its state, idempotent and
type, every entry an exact KLRW element with Laurent-monomial coefficients (format: §2).

| case (`G/P_ω`, `2N`) | file (all in `proofs/checks/`) | summands / entries | coefficients | idempotents |
|---|---|---|---|---|
| sl_4 ω_2 (`Gr(2,4)`, 8) | `26_data/kosz26_A3_w2.json`; also `23_data/kosz_A3_w2.json`, `23_data/closed_A3_w2.json` | 100 / 432 | `ℚ[params^{±1}]` | whole (`NH_2`); 23's closed: one-term Serre |
| D_4 ω_1 (`Q^6`, 12) | `26_data/kosz26L_D4_w1.json.gz` (or `kosz26_D4_w1.json`, round 1; same summands and statistics) | 554 / 3888 | Laurent | whole |
| sl_5 ω_2 (`Gr(2,5)`, 12) | `26_data/kosz26_A4_w2.json` | 692 / 4847 | Laurent | whole |
| D_5 ω_1 (`Q^8`, 16) | `26_data/kosz26_D5_w1.json` (`.gz`) | 2854 / 27 217 | Laurent | whole |
| sl_6 ω_2 (`Gr(2,6)`, 16) | `26_data/kosz26_A5_w2.json` (`.gz`) | 4273 / 43 054 | Laurent | whole |
| sl_6 ω_3 (`Gr(3,6)`, 18) | `26_data/kosz26L_A5_w3.json.gz` (**not** `kosz26p1_*`: parameters 1 only) | 12 366 / 170 887 | Laurent | whole + 117 complements + `NH_3` |
| D_5 ω_5 (`OGr(5,10)`, 20) | `26_data/kosz26L_D5_w5.json.gz` | 20 108 / 318 706 | Laurent | whole + 76 complements + `NH_3` |

**Commands** (`cd experiments/cup_brane/proofs/checks`; `sage -python`, never plain python; nothing to unzip):

    sage -python 28_load.py FILE --check all --klrw      # load, verify (g² = g, a ∈ gAg', d² = 0 Laurent, gradings, klrw export)
    sage -python 28_extLL.py FILE                        # Ext^*(L, L) = Hom(P, cap), klrw bigrading; seconds even for D_5 ω_5
    sage -python 28_hom.py FILE ebrane                   # Hom(P, L), chain ranks + homology by (t, q)
    sage -python 28_hom.py FILE klrw_ebrane              # the same through klrw's KLRWPerfectComplexToEbrane_Homset + adapter
    sage -python 28_hom.py FILE proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax -8 [--seed 7] [--json OUT]   # Ext^h(L, Ae_u)_j
    sage -python 28_hom.py FILE tor  "W1 1 2 3 4 2 1 W1" --jmin -6 --jmax 16                             # Tor_h(e_uA, L)_j
    sage -python 28_klrw_unknot.py MINRES_FILE BRANE_FILE [--unlink]   # unknot / 2-component unlink in klrw, both inputs
    (any of these on a 22 brane: add --brane)
Large files: under the watchdog, e.g. `python3 22_watch.py --mem-gb 4 --timeout 3600 --log 28_logs/x.log -- sage -python
28_extLL.py 26_data/kosz26L_D5_w5.json.gz` (1.2 GB).

**In Python:**

    import importlib; LD = importlib.import_module("28_load"); HM = importlib.import_module("28_hom")
    R = LD.load("26_data/kosz26L_D4_w1.json.gz")      # LD.load(path, brane=True) for a 22 brane
    R.gradings()                                      # sets R.summands[i]["eq"]; checks consistency + linearity
    s = R.summands[i]                                 # s["state"] (klrw state), s["g"] (exact idempotent, None = e_s), s["h"], s["type"]
    a = R.entry(src, tgt)                             # exact element of g_src A g_tgt over Q[params^{±1}]
    R.ctx.mul(a, b); R.ctx.at(a, R.ctx.point())       # exact product; evaluation at parameters 1 (point(seed=…): random)
    HM.hom_to_ebrane(R, R.ctx.point())                # RHom(L, L) with chain data
    HM.ext_to_projective(R, "W1 1 2 3 4 2 1 W1", -16, -8, R.ctx.point(), side="left")   # Ext(L, Ae_u); side="right": Tor(e_uA, L)
    cx, pos, mdeg = R.state_complex()                 # klrw KLRWPerfectComplex P^st = P ⊕ Q  (adapter, Lemma 28.1)
*Your own module `M`:* `RHom(L, M)` is the cohomology of `⊕_i g_iM` with `m ↦ a·m` (§1); only the action of `g_i` and of the
entries on `M` is needed. *Your own functor `F` on state projectives (klrw):* apply it to `P^st` and remove
`F(Q) = ⊕_i F(A(e_{s_i} − g_i))[h_i]` (§1 (ii)); never feed `P^st` to a derived functor without this correction — `P^st` is
not a resolution of `L` (§3.3).

**What is guaranteed.**
* Each listed complex **is the minimal graded projective resolution of the cup `L`** over the project's algebra `A` at
  non-zero parameters over a field of characteristic 0: Theorem 26.12(d) (26 §7.1) [proved from Cor. 25.7 (theorem modulo
  the cited literature, R25), 21 Lemma 4.4, 24 Lemma 24.3, (F2), (F3) [lit]], **given the exact computer algebra** of 26
  ((F1) the combinatorial Cartan matrix of the family, (F4) connectivity, (F5) the arrows, (F6) the products in `B_2`); for
  sl_6 ω_3 and D_5 ω_5 the complement idempotents are explicit, so property (S) is not used (26 §7.3). sl_4 ω_2 is in
  addition checked exact at all 180 states (26 §4 with R26's Lemma 26.R1). The checks of §§2–3 (`g² = g`, `a ∈ gAg'`, `d² = 0`,
  linearity, `Ext(L, L)`, `Ext(L, Ae_u)`, `Tor(e_uA, L)`) are checks of the data and of this code, not of the mathematics.
* *Parameters.* The coefficients are exact over `ℚ[params^{±1}]`, and every entry is homogeneous in klrw's full multigrading
  (checked for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 by `state_complex()`), so by 20 Lemma 1.1 the specialisation at parameters 1 and at
  any point of `(κ̄^×)^params` are related by a rescaling; computations here are at parameters 1 and at one random rational
  point, with identical results. `kosz26p1_A5_w3.json` is valid at parameters 1 only.
* Gradings: `P'_T = Ag_T⟨o_T⟩`, `P_h = ⊕ P'_T⟨h⟩`, cover in `P_0` in degree 0, `L` with its head in degree 0 (Theorem
  26.12(b), recovered and checked by `gradings()`).

**What is NOT covered.**
* Any parameter equal to 0 (e.g. `r = 0`, the degenerate algebra): the idempotents contain `r_c^{−1}`, the complements
  `M^{−1}`; the theorems (Cor. 25.7, KIHRT) do not apply there (25 §0.0).
* The polynomial ring `ℚ[params]` itself: not even defined there (idempotents), and over `ℚ[params]` no resolution
  statement is made; 22's branes have torsion homology there (20 §1.4).
* Positive characteristic (Cor. 25.7 and positivity are characteristic 0; the complements have rational coefficients).
* Simples other than the cup, more than two red strands except by exterior products (`@`), and the braiding functor (§4.4).
* `d² = 0` of the large files and their exactness are not re-verified here (26 did `d²` over the Laurent ring; exactness is
  Theorem 26.12(d), sampled in 26 §8.3).

## 6. Status

**Proved here.** Lemma 28.1 (`P^st = P ⊕ Q`, `Q` with zero differential; hence the naive state complex is not a resolution,
and any additive functor on state projectives can be corrected summand by summand); the identities `Hom_A(Ag, M) = gM`,
`N ⊗_A Ag = Ng` with the induced differentials (standard). Nothing else is claimed as proved.

**Theorem status of the deliverable (cited, not new).** Each file of §5 is the minimal graded projective resolution of the cup
`L` at non-zero parameters, characteristic 0: Theorem 26.12(d), given 26's exact computer algebra and (F2), (F3) [lit],
Cor. 25.7 (theorem modulo the cited literature, R25).

**Computed** (exact over ℚ at parameters 1 and at one random rational point; Laurent arithmetic exact; scripts and logs in
§§2–4):
* Loader checks (§2): idempotents, `a ∈ gAg'`, `d² = 0` over `ℚ[params^{±1}]` (small files, all or 300 sampled sources),
  gradings consistent at every entry of every file (318 706 for D_5 ω_5), linearity type by type, klrw accepts the export.
* P28.1 (§3.1): 22 §4's `Hom(cup, cap)` reproduced from all three sl_4 ω_2 minimal complexes, bigrading by bigrading, also
  through klrw's own interface. **Holds.**
* P28.2 (§3.2): `Ext^*(L, L) = H^*(G/P_ω)` for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5 (the last
  with no brane in existence), equal to the branes' values where they exist. **Holds.**
* P28.3 (§3.3): `Ext^*(L, Ae_u)` degree by degree — sl_4 ω_2 at 6 states, `j ∈ [−12, 6]`, minimal = brane; D_4 ω_1 and
  sl_5 ω_2 at support (minimal and brane) / inside / outside states (§3.5). **Holds** in every degree computed.
* P28.4 (§§3.4–3.5): `Tor_*(e_uA, L)`, sl_4 ω_2 (`j ∈ [−6, 16]`, minimal = brane), D_4 ω_1 and sl_5 ω_2 (`j ∈ [−4, 10]`):
  exact except `H_0 = e_uL`. **Holds.**
* Adapter identity `H(P^st) = H(P) ⊕ Q` at every degree computed (§3.3); klrw's own unknot and unlink on the minimal
  resolution = on the brane (§4.3).
* **No mismatch between the minimal resolution and the brane anywhere.**

**Not done / blocked.**
* The braiding functor (Task 3 proper): blocked in this environment (§4.2: klrw bug on the polynomial path; Laurent
  algebra and Gurobi only via `glue/patches.py`, not installed by rule). The adapter is specified (§4.4) and its first half
  built (`state_complex()`), the per-summand correction is not implemented (it needs the braided projectives, which need the
  solver). Prediction recorded (§4.4). Size estimate: through `P^st` klrw's braiding is *more* expensive than on the brane.
* `Ext(L, Ae_u)` only in finite windows (vanishing for all `j` is Thm 25.6, not checked); not run for D_5 ω_1 and larger.
* `d² = 0` and exactness of the large files are not re-verified here (26 did `d²`; exactness is Thm 26.12(d)).
* Every Hom-to-cap computation (here and in 22 §4) has zero differential for degree reasons: it tests gradings, idempotents
  and interfaces, not maps; the maps are tested by `Ext(L, Ae_u)` and `Tor(e_uA, L)` (§§3.3–3.5).

**Process note.** One run (09:28, klrw `P^st @ P^st` for sl_4 ω_2) was started outside the watchdog by mistake and killed by
me at 3.7 GB; everything else above 1 GB ran alone under `22_watch.py`.

**Scripts and data of this front** (all in `proofs/checks/`): `28_load.py` (loader, checks, klrw export), `28_hom.py` (Hom /
tensor with idempotent summands; E-brane, `Ae_u`, `e_uA`; klrw route + adapter), `28_extLL.py` (Ext(L, L), large files),
`28_klrw_unknot.py` (klrw's unknot / unlink on both inputs), `28_braidsize.py` (sizes of klrw's braided complexes),
`28_env.py` (what klrw can do here); batches `28_batch_A3.sh`, `28_batch_extLL.sh`, `28_batch_unlink.sh`,
`28_batch_ext_D4_A4.sh`, `28_batch_round{2,3,5,6}.sh` (`28_batch_round4.sh`: stopped and superseded by round 5); data
`28_data/*.jsonl` (one JSON record per run: homology by degree, chain dimensions, adapter check, time, products); logs
`28_logs/`.
