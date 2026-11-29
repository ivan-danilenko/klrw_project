# 17 — The one-stack ingredients of a gluing map when the moving element has two or more twins, or no free linker

## RESUME NOTES (keep at the top; updated after every result)

* **State (2026-11-29, end of round 1).** Main results (details §§1–5):
  1. [proved, Lemma 1.1] in a minuscule stack, if `m` has `N ≥ 2` twins then **no linker of the consecutive arc
     `(a_N, m)` is free**; its innermost linker `z` has its twin `z_0 < a_N`. So (T2) always contains (NF).
  2. [computed, exact over ℚ, at the words tested; conjectured in general] **Normalisation** (Conjecture N, §1.3/§2.3):
     the edge exists with bare coefficient `ν` exactly for `ν ∈ (ν_z)`, `ν_z = e_z/t_{c(z),c}`, `z` a linker of `(a_N, m)` with **one** twin (constant renormalised bigon of `z`
     without its factor at `a`); `ν = 1` never. Not squares, not discriminants. Exact scans: D_5 ω_5 s0 `(r_3²t_32t_34)`
     (only one of 2380 monomials), sl_6 ω_3 s0 `(r_2²t_21t_23, r_4²t_43t_45)` (only two of 1820). Campaigns: 90/90
     minuscule-type words; actual stack words: sl_6 ω_3 2/2, D_5 ω_5 4/4, sl_7 ω_3 8/8, D_6 ω_6 20/22, E_6 ω_1 16/20.
     Failures: `N = 3` (4 words), nested NF (2 E_6 words; recursive Conjecture N′ fits both, 1 unfitted), arcs whose
     linkers all have two twins (4 words: no prediction); linkers with two twins never give a generator (0 of 22).
  3. [computed] **Existence for any multiplicity by local lifting** (`17_lift.py`): edge, `k` (`νΨ = ζ'R + d_Lk − kd_R`)
     and `H`; the stored true edge of sl_6 ω_3 s0 **is** `−ν_8·R_{ν_6}`; `R̃F ≃ νQ`; the two generators give homotopic edges.
  4. [computed] **Rule E** (§3.2): closed formula for the edge (13 term types, `N ≤ 2`, non-nested): exact on all 90
     minuscule-type words (signs fitted across words) and on 28/28 actual stack words of ≤ 11 letters, 21 of them not used
     in fitting (sl_7 ω_3, D_6 ω_6, E_6 ω_1); fails outside its scope (12-letter words where `(a_1, a)` has no
     second free linker, 856/2048 sources) (§3.3); homotopic to the stored true edge at sl_6 ω_3 s0, equal to the lifted
     edge at D_5 ω_5 s0.
  5. [computed] **Ports** (§4): sl_6 ω_3 step 0 — `D² = 0` at 64/64 sampled sources (12's `check_all`), H_0 non-trivial,
     negative controls; D_5 ω_5 step 0 (N does not exist) — one-stack Y-datum exact (512/512), two-stack `D² = 0` at 12/12
     sampled sources, other `s_X` fails; the H_0 test did not complete (the process ended without output inside it,
     after the hand-back; probably memory).
  6. Open: a formula for `k`; `N = 3`; arcs without one-twin linker; proofs of Rule E / Conjecture N.
* **After hand-back:** `17_port.py D 5 5 steps=0 sample=12 nother=4 --progress --negctrl` (log
  `17_logs/port_D5_w5_s0_sample12.log`) ended without output inside the H_0 test (no watchdog kill recorded). The first run (24 sampled
  sources) was killed by its 1 h timeout after the exact one-stack Y-datum, evidently inside the H_0 test (the rerun shows
  that the 12-source `check_all` takes 1 s) (`port_D5_w5_s0_sample24_timeout.log`).
* **Next (if resumed):** read that log into §4; a role ansatz for `k` (its leading term is known, §2.2) to prove Rule E
  via Prop. 5.2(b); the `N = 3` normalisation (D_6 ω_6 step 1 R, 14 letters: the H_0-level scan is cheap); Rule E for
  nested arcs (E_6 step 0 R) and for 12–16 letter words (direct composition needs ~2–8k sources); ports of sl_6 ω_3 step 29
  (X side, lifted X-datum, untested) and D_5 ω_5 steps 1, 18, 19 (one at a time).
* **Where:** scripts `checks/17_*.py`, data `checks/17_data/`, logs `checks/17_logs/` (drivers in `17_logs/drivers/`).
* **Memory:** the two-stack port runs reach 22–26 GB (12_lib caches): one at a time, sampled.

---

## 0. Conventions

As in 14 §0 and 16 §0–1: one stack word `w = w'·m`, red `k`, `c = c(m)`, `Same = {a_1 < … < a_N}` (the twins of `m`),
`a = a_N` the **consecutive twin**; `C_L` (`m ∉ I`, strand `m` far left), `C_R` (`m ∈ I`, far right),
`d_L = 1 ⊗ d'`, `d_R = −d' ⊗ 1`, `F : C_R → C_L`; `Ψ : C_L → C_R` the rightward natural move (φ at every crossing of `m`
with a twin), `ζ' = ∏_{a∈Same}(x_m − x_a)`, `P_j` the labelled bigon of the slot `j`, `e_j` its leading coefficient in
`x_j` (`= lc_j`), `Q = ⌊P/ζζ'⌋ = e x_m + c_0`. A *linker* of an arc `(b, j)` is a slot `z`, `b < z < j`, `c(z) ∼ c(j)`;
it is *free* if no slot of colour `c(z)` lies below `z` (14 Def. 3.2). Maps are families of components `I → K`
(right multiplication, first-then); `[d, X] = dX + Xd`; `κ(I; l, h) = (−1)^{#{i ∈ I : l < i < h}}`.
Shapes of terms are written as in 14/16 (`s:u>u(t)`: the strand starting in slot `s`, up, ends in slot `t`, up).
*Minuscule-type word*: the pairing identity `δ_{c(j),k} + A_j − 2N_j = 1` holds at every slot (all stack words of
minuscule cup branes; `checks/17_words.py … allpair`).

## 1. What exists and what is forced (Task A)

### 1.1 The consecutive arc has no free linker when `N ≥ 2`

**Lemma 1.1 [proved].** Let `w` be minuscule-type, `m` its last slot with twins `a_1 < … < a_N`, `a = a_N`.
(i) The arc `(a, m)` has exactly two linkers. (ii) If `N ≥ 2`, every linker `z` of `(a, m)` has a twin, and the
innermost linker `z` of each colour has its consecutive twin `z_0 < a`. (iii) If `N = 1` and the arc `(a, m)` has no free
linker, the innermost linker of each colour has its consecutive twin below `a`.

*Proof.* (i) The pairing identities at `m` and at `a` give `A_m − A_a = 2(N_m − N_a) = 2`, and `A_m − A_a` is the
number of slots of a colour adjacent to `c` in `[a, m)`; `a` itself has colour `c`. (ii) Let `z` be a linker, `d = c(z)`.
All of `a_1, …, a_N` lie below `z` and have the adjacent colour `c`, so `A_z ≥ N ≥ 2`; the pairing identity at `z` gives
`2N_z = δ_{d,k} + A_z − 1 ≥ 1`, so `N_z ≥ 1`. Let `z_0` be the consecutive twin of `z` (the largest slot below `z` of
colour `d`). If `z_0 > a`, `z_0` would be a second linker of colour `d` and the innermost one, and the same argument gives
it a twin `z_{00}`, which cannot exceed `a` (by (i) there is no third linker); so for the innermost linker of colour `d`,
`z_0 < a`. (iii) Every linker has a twin (none is free); if the innermost linker `z` of colour `d` had its twin `z_0 > a`,
`z_0` would be a linker of colour `d` inner to `z`, a contradiction. ∎

So the situation (T2) always contains the situation (NF) at its consecutive arc. *Check* (`17_words.py A 5 9 2 allpair`,
`D 5 9 2 allpair`): 42 of 42 resp. 24 of 24 minuscule-type words of length 9 with `N = 2` have no free linker in
`(a_N, m)`; none exists for `A_3, A_4, D_4` up to length 9.

### 1.2 Small (non-minuscule) words, complete ansatz  **[computed]**

Complete homogeneous ansatz (`checks/17_lib.py` `Stack.edge_test`, `Stack.division`; scan `17_edge_scan.py`; logs
`edge_test_2132132.log`, `scan_2132132.log`, `scan_12112.log`, `division_scan_2132132.log`, `twotwin_free_nu1.log`):

| word (red) | `N` | consecutive arc | edge at `ν = 1` | minimal `ν` with an edge (deg ≤ 3–4) | division `νΨ = ζ'R + [d,k]` solvable for |
|---|---|---|---|---|---|
| `2132132` (2) | 2 | no free linker | none (`dim Z/B = 0` at the bare degree) | `r_1t_12`, `r_3t_32` (`dim Z/B = 3` at `r_1²t_12`) | `r_1²t_12`, `r_3²t_32`; not `r_1t_12`, `r_3t_32` |
| `12112` (1, A_2) | 1 | no free linker | none | `r_1t_12` (`Z/B = 1`), `r_1²u_1` | `r_1²u_1`; not `r_1t_12`, `r_1²t_12²`, … |
| `2112132`, `2112312` (2) | 2 | one free linker | none (`Z/B = 0`) | — | not at `ν = 1` |
| `2123132` (2) | 2 | one free linker | exists (`Z/B = 1`) | `1` | not at `ν = 1` |

These words do **not** satisfy the pairing identity at the linkers, and their normalisations differ from the
minuscule ones (§1.3): e.g. at `12112` the renormalised bigon of the linker `z = 3` is a constant. They are kept as
counterexamples to naive statements (in particular "two twins with free linkers needs no normalisation" is false at
`2112132`), not as models.

### 1.3 Minuscule words: the normalisation  **[computed, exact over ℚ]**

*Method* (`17_h0scan.py`, `17_lift.py h0_test`). The components of `d_LR + Rd_R = 0` at the sources `|I| ≤ 1` involve
only the components of `R` at sources `|I| ≤ 1`: a closed subsystem. Its complete ansatz (all colour-preserving
bijections, all monomials of the degree; at these sources no unknown has a dot) is solved exactly over ℚ with the bare
coefficient fixed to `ν`. Non-solvability is a proof that no edge with bare coefficient `ν` exists; solvability is
completed by the full lift (§2).

* **D_5 ω_5 step 0, right stack `4352341235`** (red 4; `a = 3`, linkers `z = 5`, `z' = 9` of colour 3, `z_0 = 2`; 14's and
  15's case "no free linker"): **among all 2380 monomials of degree ≤ 4 in `r_2…r_5, t_35, t_53, t_32, t_23, t_34, t_43,
  u_3, u_4, u_5`, the only minimal solvable one is `r_3²t_32t_34 = e_5/t_35`** (`h0scan_D5w5_s0.log`). (`e_9/t_35 =
  r_3⁴t_32²t_34²` is a multiple.)
* **sl_6 ω_3 step 0, right stack `345234123`** (red 3; twins `1, 5`; linkers of `(5, 9)`: `z = 6` (colour 4, `z_0 = 2`),
  `z' = 8` (colour 2, `z_0' = 4`)): **among all 1820 monomials of degree ≤ 4 in 12 parameters, the minimal solvable ones
  are exactly `r_4²t_43t_45 = e_6/t_43` and `r_2²t_21t_23 = e_8/t_23`** (`h0scan_A5w3_s0.log`). Not `1`, not `r_4t_43`,
  `r_2t_23`, `r_4²t_43`, nor `r_4t_43r_2t_23` (`h0_minuscule_full.log`). The stored true edge has bare coefficient
  `μ₀ = −(e_6/t_43)(e_8/t_23)` — one factor per linker; §2.2 shows it is `−(e_8/t_23)·R_{ν_6}`.

**Conjecture N (normalisation of the rightward edge).** For a minuscule-type word, the bare coefficients of the
anti-chain maps `R : C_L → C_R` of the degree of the bare move (times monomials) form the monomial ideal generated by
`ν_z := e_z / t_{c(z), c}`, `z` over the linkers of the consecutive arc `(a_N, m)` **with at most one twin of their own**
(`ν_z = 1` if `z` is free, `N_z = 0`). *Correction found during the campaign (§2.3):* a linker with two twins gives no
generator of this form — at sl_7 ω_3 step 0 R (`456345234123`, linker 9 with twins 1, 5) and step 59 L (`321432543654`,
linker 9 with twins 1, 5) `e_9/t_{c(9),c}` and its multiples by any single parameter are **not** normalisations (monotone
ansatz, levels `≤ 1`, exact over ℚ; log `h0_A6w3_s0.log`), while the generator of the other linker (one twin) is. For each
generator the division `ν_zΨ = ζ'R + d_Lk − kd_R` has a solution. *Meaning:* `e_z/t_{c(z),c}` is the leading coefficient
of `P_z/q_{z,a}`, the bigon of `z` without its factor at the consecutive twin `a`; by the pairing identity at `z` this
has `x_z`-degree `2N_z`, so it is the (constant) renormalised bigon of `z` in the word with `a` deleted. In the one-twin
free case `ν_z = 1` (14).

*Evidence:* the two steps above; the campaign of §2.3.

## 2. Construction for any multiplicity: local lifting  **[computed]**

### 2.1 The algorithm (`checks/17_lift.py`)

`R` is built source by source in increasing `|I|`. At the source `I` the unknowns are the components `R(I → K)`; the
equations are the components `I → L` of `d_LR + Rd_R = 0`, whose `d_LR` part involves only lower sources. Levels `0, 1`
are solved jointly with the bare coefficient fixed to `ν` (this is where the normalisation is decided, §1.3); every
higher source is a small local linear system (the lifting property of a resolution; it never failed). Ansatz per
component: all colour-preserving **strand-monotone** bijections (a strand that is up stays up), the klrw basis braid,
all monomials of the degree. Local solutions: mod-p search with sparsification (`17_sparse.py`), exact rational re-solve
on the support; the assembled `R` is re-checked over ℚ by direct composition at every source. The same routine
(`GenLifter`) lifts `k` (`d_Lk − kd_R = νΨ − ζ'R`) and the homotopy `H` (§4).

### 2.2 Results at the two minuscule failing steps

| step, stack | `ν` | `R` (terms; anti-chain, direct composition) | `k` (terms; `(νΨ − d_Lk + kd_R)/ζ' = R`) | neg. control `k → −k` |
|---|---|---|---|---|
| D_5 ω_5 s0, `4352341235` | `r_3²t_32t_34` | 800; 512/512 | 704; 512/512 | fails at 512 |
| sl_6 ω_3 s0, `345234123` | `r_4²t_43t_45` | 528; 256/256 | 1182; 256/256 | fails at 256 |
| sl_6 ω_3 s0, `345234123` | `r_2²t_21t_23` | 528; 256/256 | 1406; 256/256 | fails at 256 |

(logs `lift_D5w5_s0.log`, `check_k_D5w5_s0.log`, `lift_A5w3_s0.log`, `cmp_A5w3_s0.log`; data `17_data/lift_*.json`,
`liftk_*.json`.) **The stored true edge of sl_6 ω_3 step 0 (15's data, 16's test set) equals `−r_2²t_21t_23 · R_{ν=r_4²t_43t_45}`
term by term at all 256 sources**; the lift with the other generator is a different representative (differs from
`−r_4²t_43t_45·R_{ν_8}` at 120 sources). At D_5 ω_5 step 0 the normal form N of the whole gluing component does not
exist (15 §2, certified over ℚ in R14_15 §E.3); the edge found here is strand-monotone (Xin5 not tested), and the
gluing component built from it is in §4.
*The two normalisations at sl_6 ω_3 s0 give one class:* `ν_8·R_{ν_6} − ν_6·R_{ν_8} = d_Lg − gd_R` has a solution (local lift,
monotone ansatz), the opposite relative sign has none (`homotopy_A5_nu6_nu8.log`). So the edge is unique up to homotopy
and scalar at this step in the sense that matters, although its normalisation ideal has two generators.
*The homotopy `k`* (D_5 ω_5 s0, 704 terms, `17_shapes.py … k`): its leading part is 14's `k` with the **non-free** linker
`z`, `±r_c·[a's strand into m's slot, m's strand into a's slot (a down), z raised]` (128 terms) and the same with `a` up
(both up, 128 terms); the rest (14 shapes × 32 terms) exchanges the pair `(z_0, z)` with `y` or `z` raised, coefficients
`±r_c r_d t_{d,·}`. No closed formula for `k` was fitted (Rule E for `R`, §3, makes it unnecessary for the generator;
a formula for `k` would give a proof of Rule E via Prop. 5.2(b)).

### 2.3 Campaign on minuscule-type words  (`17_campaign.py`; logs `campaign_*.log`)

For every minuscule-type word (pairing identity at every slot, cycle-free; `17_words.scan(..., allpair=True)`) the
predicted generators `ν_z` are computed from the word alone; tests, exact over ℚ on the closed subsystem `|I| ≤ 1`
(all bijections): (P) every predicted generator is solvable; (M) for every generator `ν_z` and every variable `v | ν_z`,
`ν_z/v` is **not** solvable (unless another generator divides it); (1) `ν = 1` is not solvable; and for the first words
the full lift of `R` (anti-chain by direct composition at every source) and of `k` (division exact at every source).

| family | words | (P) | (M) | `ν = 1` fails | full lift `R` / `k` |
|---|---|---|---|---|---|
| A_5, length 9, `N = 2` (red 3) | 42 | 42/42 | 42/42 (6 divisors each) | 42/42 | 6/6 / 6/6 |
| D_5, length 9, `N = 2` (red 4) | 24 | 24/24 | 24/24 | 24/24 | 6/6 / 6/6 |
| D_5, length 10, `N = 1` without free linker (red 4) | 24 | 24/24 | 24/24 (3 divisors each) | 24/24 | 4/4 / 4/4 |

**Actual stack words** (`17_campaign.py stacks`, 12's default chains, every left and right stack of every step with
`N ≥ 2`, or `N = 1` without free linker; logs `stacks_h0_*.log`). Here (P) is tested in the strand-monotone ansatz (all
strands may move) and in the structured ansatz (only `{m} ∪ Same ∪ {z, z_0}` move); (M) and `ν = 1` in the monotone ansatz
(a non-solvability there is a statement about monotone edges only); the predicted generators are those of the linkers
with **one** twin (Conjecture N as corrected); for the linkers with two or more twins `e_z/t_{c(z),c}` is tested too.

| case | words | `N` | (P) monotone / structured | (M) | `ν = 1` fails | `e_z/t` of linkers with `N_z ≥ 2` solvable |
|---|---|---|---|---|---|---|
| sl_6 ω_3 | 2 | 2 | 2/2 / 2/2 | 2/2 | 2/2 | — |
| D_5 ω_5 | 4 | 1 (2), 2 (2) | 4/4 / 4/4 | 4/4 | 4/4 | — |
| sl_7 ω_3 | 8 | 2 | 8/8 / 8/8 | 8/8 | 8/8 | 0 of 2 |
| D_6 ω_6 | 22 | 1 (8), 2 (12), 3 (2) | **20/22** / 20/22 | 22/22 | 22/22 | 0 of 10 |
| E_6 ω_1 | 20 | 1 (8), 2 (10), 3 (2) | **16/20** / 16/20 | 20/20 | 20/20 | 0 of 10 |

The two D_6 failures of (P) are the two words with **`N = 3`** (step 1 R `64534623451234`, step 46 L `64321543264354`): there
the only linker of `(a_3, m)` with one twin gives `ν_z = r_5²t_54²`, which is **not** a normalisation; and at two `N = 2` words
(step 0 R `645346234512346`, step 47 L `643215432643546`, 15 letters) every linker of the consecutive arc has two twins, so
Conjecture N predicts no generator (and none of the `e_z/t` is one). These are the limits of Conjecture N. At E_6 ω_1 the four failures of (P) are: two `N = 3` words (step 2 R
`65432456134524`, step 33 L `13425431654234`) and two `N = 1` words (step 0 R `6543245613452431`, step 35 L
`1342543165423456`, 16 letters) in which **the arc `(z_0, z)` of the linker itself has no free linker other than `a`**
(nested NF); steps 1 R and 34 L (`N = 2`) have no one-twin linker.

**Conjecture N′ (recursive normalisation)** (`17_campaign.nu_recursive`). `ν(w) := (e_z/t_{c(z),c})·ν(u)`, `z` a linker of
`(a, m)` with one twin `z_0`, `u` = the word `w_{≤ z}` with the slot `a` deleted (last slot `z`, consecutive twin `z_0`),
`ν(u) := 1` if the arc `(z_0, z)` has a free linker in `u` (the non-nested case: `ν(w) = ν_z`), else the same recursion in
`u`. *Evidence* (levels `≤ 1`, monotone ansatz, exact over ℚ; logs `h0_E6w1_s0.log`, `h0_recursive_E6.log`): E_6 ω_1 step 0 R:
`ν = r_3²t_34²·r_4²t_42t_45` solvable, its four single-variable divisors and `r_3²t_34·r_4²t_42t_45` not (fitted here);
step 35 L (**not used**): `ν = r_4²r_5²t_42t_43t_54²` solvable, all 5 divisors not. It agrees with `ν_z` at every
non-nested word. *Not* the answer for `N = 3`: at D_6 ω_6 step 1 R the analogous product `r_5²t_54²·r_4²t_43t_46` and its
divisors are not normalisations (`h0_D6w6_s1.log`); `N = 3` remains open.

### 2.4 The class of `R̃F`: the division part with the normalisation `ν`  (`17_hdiv.py`)

With the lifted edge `R̃` (bare `ν`), the equation `R̃F + [d_L, H_div] = ν·Q` (16's (Div), multiplied by `ν`) has a
solution on `C_L`, found by local lifting and re-checked by direct composition: D_5 ω_5 s0 512/512, sl_6 ω_3 s0
(`ν = r_4²t_43t_45`) 256/256; negative control `νQ → ν e x_m` (constant term dropped): not solvable in both
(logs `hdiv_D5w5_s0.log`, `hdiv_A5w3_s0.log`). So **the class of `R̃F` is `ν·Q`**, exactly as for one twin (16 §1), with
`Q = e x_m + c_0` the renormalised bigon; the rest of the Y-datum is the dot lemma for `μc_0` (16 Prop. 1.4).

## 3. The edge in closed form: Rule E (Task B)

### 3.1 What the lifted edges look like  **[computed]**

Shape census of the lifted edges (`17_shapes.py`, `17_signfit.py`; logs `shapes_R_*.log`, `signfit_R_*.log`): at D_5 ω_5
s0 (800 terms) and sl_6 ω_3 s0 (528 terms) every term is one of a few shapes, and only the strands of `{m} ∪ Same ∪ {z_0, z}`
ever change slots. **Structured ansatz** (`17_structured.py`; local lift with all other strands fixed in their slots,
one slot raised per term): the edge exists there with `ν_z` for the innermost linker of each colour — D_5 ω_5 s0
(`z = 5`), sl_6 ω_3 s0 (`z = 6` and `z = 8`). **Role ansatz** (`17_rule_e.py`): only the bijections and raised slots of the
table below; the lifted edge exists and is **unique** in it (all local kernels 0) at all 66 `N = 2` (42 A_5, 24 D_5) and
the first 12 `N = 1` D_5 minuscule-type words (logs `rule_e_fit_*_v2.log`, `rule_e_fit_D5_len10_N1.log`). Its coefficients
are the predicted monomials up to sign in every term; the signs were fitted across all these words at once
(`17_signfit_cross.py`, logs `signfit_cross_D5_N1.log`, `signfit_cross_N2_v2.log`): one rule per shape, a product of at
most two interval signs (one, after the roles were fixed uniformly).

### 3.2 Rule E

*Roles* (`17_rule_e.roles`): `a = a_N` the consecutive twin; `z` the innermost linker of `(a, m)` (of a colour carrying a
generator `ν = ν_z`, i.e. with one twin), chosen with its twin `z_0` between `a_{N−1}` and `a` when possible, `d = c(z)`;
`y` the innermost free linker of the arc `(z_0, z)` other than `a` (not a twin of `m`); for `N = 2`: `a_1` the other twin
and `z_1` the linker of `(a_1, a)` other than `z_0` (free). `X := r_c·lc_a` (`lc_j` = leading coefficient of the bigon
`P_j`), `ε := (−1)^{N−1}`, `κ(p, q) := κ(I; min(p,q), max(p,q))`, `β(I → K; σ)` = klrw basis braid of the slot bijection
`σ`. For `I ∈ C_L`:

| term | present iff | target `K` | bijection `σ` | coefficient |
|---|---|---|---|---|
| E0 | always | `I + m` | id | `ν` |
| E1 | `a ∈ I`, `z ∉ I` | `I − a + m + z` | `(a m)` | `ε κ(a,z) · X` |
| E2 | `a, y ∈ I`; `z_0, z ∉ I` | `I − a + m + z_0` | `(a m)(z_0 z)` | `ε κ(z_0,a) · X r_d t_{d,c(y)}` |
| E3 | `a, z ∈ I`; `z_0, y ∉ I` | `I − a + m + z_0` | `(a m)(z_0 z)` | `−ε κ(z_0,a) · X r_d t_{d,c(y)}` |
| E4 | `a ∈ I`; `z_0, y, z ∉ I` | `I − a + m + y` | `(a m)(z_0 z)` | `ε κ(y,a) · X r_d lc_{z_0}` |
| E5 | `a, z_0 ∈ I`; `y, z ∉ I` | `I − a − z_0 + m + z + y` | `(a m)(z_0 z)` | `ε κ(z_0,z)κ(y,a) · X r_d lc_{z_0}` |
| E6 | `a, z_0, z ∈ I`; `y ∉ I` | `I − a + m + y` | `(a m)(z_0 z)` | `−ε κ(y,a) · X r_d lc_{z_0}` |
| E7 (`N=2`) | `a_1 ∈ I`, `z_1 ∉ I` | `I − a_1 + m + z_1` | `(a_1 m)` | `−κ(a_1,z_1) · ν r_c lc_{a_1}` |
| C+a1 | `a, z_1, z_0 ∈ I`; `a_1 ∉ I` | `I − a + m + a_1` | `a_1→a→m→a_1` | `κ(a_1,a) · ν lc_a/lc_{a_1}` |
| C+z1 | `a, z_0 ∈ I`; `a_1, z_1 ∉ I` | `I − a + m + z_1` | `a_1→a→m→a_1` | `κ(a,z_1) · ν lc_a/t_{c,c(z_1)}` |
| C−m | `a ∈ I`; `a_1, z_1, z_0 ∉ I` | `I − a + m + a_1` | `a_1→m, a→a_1, m→a` | `−κ(a_1,a) · ν lc_a/lc_{a_1}` |
| C−z1 | `a, a_1 ∈ I`; `z_1, z_0 ∉ I` | `I − a + m + z_1` | `a_1→m, a→a_1, m→a` | `−κ(a,z_1) · ν lc_a/t_{c,c(z_1)}` |

(`σ` as a map of slots: "the strand starting in slot `s` ends in slot `σ(s)`"; `a_1→a→m→a_1` means `σ(a_1) = a`,
`σ(a) = m`, `σ(m) = a_1`.) *Reading.* E0 is the bare move with the normalisation; E7 is 14's free-linker hand-over of the
non-consecutive twin, times `ν`; E1 is the hand-over of the consecutive twin with the non-free linker `z` raised, **not**
multiplied by `ν` — this is why `R/ν` has denominators (the 144 non-`μ₀`-divisible terms of the stored edge, 16 §5); E2–E6
are E1 with the pair `(z_0, z)` exchanged, i.e. the hand-over composed with the renormalised raise of `z` (E5 is 14's
hand-over `[z_0: up→down into the slot of z, y raised]` of the one-twin edge of `z`, with coefficient `r_d lc_{z_0}`);
the C-terms are the double hand-overs (3-cycles) of the two twins, with `ν lc_a/lc_{a_1}` resp. `ν lc_a/t_{c,c(z_1)}`.
`ν = e_z/t_{d,c}` is the constant renormalised bigon of `z` without its factor at `a` (§1.3).

### 3.3 Tests of Rule E (direct composition, `17_rule_e_formula.py`)

`d_LR + Rd_R = 0` is checked at every source of `C_L` (06_lib cube, klrw products); negative control: the sign of each
term type flipped separately.

| family | words | exact | fitting status | negative controls |
|---|---|---|---|---|
| D_5 length 10, `N = 1`, no free linker | 24 | **24/24** | signs fitted on the first 12 (cross-word), 12 not used | each of E1–E6 flipped: 72–256 failing sources (D_5 ω_5 s0) |
| D_5 length 9, `N = 2` | 24 | **24/24** | signs fitted on these and the A_5 words (66 at once) | — |
| A_5 length 9, `N = 2` | 42 | **42/42** | idem | each of 11 types flipped: 32–180 failing sources (sl_6 ω_3 s0) |
| actual stack words ≤ 11 letters (sl_6 ω_3 2, D_5 ω_5 4, sl_7 ω_3 6, D_6 ω_6 10, E_6 ω_1 6) | 28 | **28/28** | **21 not used** (sl_7 ω_3 5, D_6 ω_6 10, E_6 ω_1 6; the other 7 lie in the fitted families) | — |

*Identity with the lifted edges:* at D_5 ω_5 s0 Rule E **equals** the lifted edge term by term (512/512); at sl_6 ω_3 s0
Rule E (`z = 6`, `z_1 = 4`) differs from the stored true edge `/ (−ν_8)` at 128 of 256 sources but is **homotopic** to it:
`RuleE − R_{lift, ν_6} = d_Lg − gd_R` has a solution, the opposite sign none (`rule_e_vs_data.log`,
`homotopy_rule_e_A5.log`). So Rule E times `−ν_8` is a representative of the true edge of 15's data.
(logs `rule_e_formula_*.log`; first versions with the sign of E5 and the 3-cycle signs fitted on fewer words, which failed
at 4 of 24 resp. most `N = 2` D_5 words, are kept as `*_oldE5.log` and in `rule_e_fit_*` (v1) for the record.)
*Scope of Rule E:* the consecutive arc has a linker `z` with one twin `z_0`, the arc `(z_0, z)` has a free linker `y ∉ Same`
(non-nested case), and for `N = 2` the arc `(a_1, a)` has a free linker `z_1 ≠ z_0`. It does not cover the nested words of
E_6 (§2.3), `N = 3`, nor linkers with two twins. **Smallest failures outside the scope** (12 letters, direct composition,
log `rule_e_formula_len12_scope_failures.log`): sl_7 ω_3 step 59 L `321432543654` and D_6 ω_6 step 6 R `645346234123` —
there the other linker of `(a_1, a)` has a twin (the role function falls back to `z_1 = z_0`), and Rule E fails at 856 of
2048 sources in both; the normalisation `ν_z` is still solvable at levels `≤ 1` there (§2.3), and the full local lift of the edge
at `645346234123` with `ν = r_2²t_21t_23` succeeds (anti-chain at 2048/2048 sources by direct composition, 4224 terms;
`lift_D6w6_s6R.log`), so the edge exists there and only the closed formula is missing.

## 4. The homotopy `H` and the port (Task C)

**Y-datum by lifting** (`17_port.py`, `LiftDatum`): `μ` = 16's normalisation of the step (`16_port.normalisations`, with
`M_Y = lcm(ν, M_dot)`, `M_dot` the least monomial of 16 Prop. 1.4 for `c_0`), `scale = μ/ν` (a polynomial), and
`H : C_L → C_L` lifted from `[d_L, H] = μ e x_m − scale·R̃F`; the equation is re-checked by direct composition. The X-datum
is lifted the same way on `C_R` (`FR̃`), or taken from 16 when the left stack has `N ≤ 1` with a free linker. The gluing
component is assembled exactly as in 16 §3.5 (`16_port.Port.G`: far blocks re-inserted with the Koszul sign, X vertex sign
`(−1)^{|K|}`, `s_X = (−1)^{N_X+N_Y}`) and tested with 12's `check_all` (direct composition in the two-stack envelopes,
independent of 06_lib), 12's H_0 test, a negative control (one coefficient doubled at the base vertex) and the opposite `s_X`.

| step | Y stack (N, `ν`) | `μ` | Y equation | `D² = 0` (sources) | H_0 | neg. control / other `s_X` |
|---|---|---|---|---|---|---|
| **sl_6 ω_3 step 0** (12 §7 item 4, 15: 12's rule fails) | `345234123` (2, `r_4²t_43t_45`) | `r_2²r_4²t_21t_23t_43t_45` (= 15's `μ₀`) | 256/256 | **64/64 sampled of 512** | non-trivial | detected / fails |
| **D_5 ω_5 step 0** (N does not exist) | `4352341235` (1, `r_3²t_32t_34`) | `r_2²r_3⁴r_4²u_4u_5t_21t_23t_32²t_34²t_43` | **512/512** | **12/12 sampled of 1024** | **not completed** (the process ended without output inside 12's H_0 test, twice) | — / other `s_X` fails (4 sources) |

By 14 Prop. 1.1 (main statement; correct as written per R14_15) the one-stack Y-datum of D_5 ω_5 step 0 together with the
trivial X-datum (`J = ∅`, X word `5`) gives a gluing component, **provided** the identification of one-stack data with
the two-stack envelopes (16 §2's Koszul signs, validated by 16 on 83 stored components and by the sl_6 ω_3 port above)
applies; the direct two-stack check confirms it at 12 of 12 sampled sources (the opposite `s_X` fails), the H_0 test did not
complete (the first run, 24 sampled sources, spent its whole 1 h in the H_0 test after the Y-datum and
was killed). So **a gluing component at D_5 ω_5 step 0 exists outside 10/15's normal form N** [computed: one-stack data
exact at every source, two-stack `D² = 0` at the sampled sources; non-triviality (H_0) pending]; its edge is Rule E
(= the lifted edge, strand-monotone; Xin5 not checked).
(logs `port_A5_w3_s0_sample64.log`, `port_D5_w5_s0_sample24_timeout.log`, `port_D5_w5_s0_sample12.log`. Memory: the sl_6 ω_3 run reached 22 GB resident with
64 sampled sources — 12_lib's envelope caches — so the runs are sampled and run one at a time.)

## 5. Statement, coverage, status (Task D)

### 5.1 The statement

**Definition 5.1 (the edge with normalisation).** For a minuscule-type stack word `w = w'·m` with `N ≥ 1` twins of `m`,
let `a = a_N`. If the arc `(a, m)` has a free linker, `ν := 1` and `R` is 14's division edge (`N = 1`, 14 Def. 3.2).
Otherwise choose the innermost linker `z` of one colour `d`, put `ν := ν_z = e_z/t_{d,c}` and `R := ` Rule E (§3.2)
(`N ≤ 2`), or the local lift (§2.1) with bare coefficient `ν` (any `N`).

**Proposition 5.2 [proved].** (a) Lemma 1.1. (b) *(rightward analogue of 14 Prop. 3.1 with a normalisation)* If `ν` is a
non-zero polynomial in the parameters and `k : C_L → C_R` is any family such that `νΨ − d_Lk + kd_R` is coefficientwise
divisible by `ζ'`, and `d'² = 0`, then the quotient `R` is an anti-chain map.
*Proof of (b).* `ν` is central and commutes with `d_L, d_R`; `ζ'` commutes with `d_L, d_R` (14 Prop. 3.1, 06 Prop. 4.4);
`ζ'(d_LR + Rd_R) = ν(d_LΨ + Ψd_R) + (−d_L²k + d_Lkd_R − d_Lkd_R + kd_R²) = 0` by naturality of `Ψ` (14 Prop. 2.1's proof)
and `d'² = 0`, and left multiplication by `ζ'` is injective (F1′). ∎ (The bare coefficient of the quotient is not
controlled by this argument; for the lifted `k` of §2.2 it is `ν` by construction.)
(c) *(the Y-datum from (Div) and the dot lemma)* 16 §1's splitting holds verbatim with `R` replaced by `R̃ = νR_K`:
if `R̃F + [d_L, H_div] = νQ` and `[d', K] = μc_0` with `ν | μ`, then `H^Y := (μ/ν)H_div − 1⊗K` satisfies
`(μ/ν)R̃F + [d_L, H^Y] = μ e x_m`. (Immediate.)

**Conjecture 5.3 (any multiplicity).** For every minuscule-type stack word: (i) the bare coefficients of anti-chain edges
form the monomial ideal generated by the `ν_z` (Conjecture N); (ii) for each generator the edge is unique up to homotopy and
scalar, the division `ν_zΨ = ζ'R + [d, k]` has a solution, and `R̃F ≃ ν_zQ` (`(Div)` holds); (iii) for `N ≤ 2` Rule E is an
anti-chain edge; (iv) the gluing component of 16 §3.6 with `R̃` in place of the division edge and `μ` a multiple of
`lcm(ν, M_dot)` passes `D² = 0` and H_0.

### 5.2 Coverage (term type × instances × cases)

| item | instances | fitted on | not used in fitting | cases |
|---|---|---|---|---|
| Lemma 1.1 (no free linker for `N ≥ 2`) | proof; 66 minuscule-type words | — | — | A_5, D_5 |
| Conjecture N, necessity (`ν = 1` and proper divisors fail, exact, all bijections, levels ≤ 1) | 90 minuscule-type words (42 + 24 + 24) | — | 90 | A_5, D_5 |
| Conjecture N, `ν_z` solvable at levels ≤ 1 | 90 words + 36 stack words with `N ≤ 2` | 2 (D_5 ω_5 s0, sl_6 ω_3 s0) | 124 | A_5, D_5, A_6, D_6 (E_6 running) |
| Conjecture N, full lift of `R` (and `k`) (all sources, direct composition) | 16 words + the 2 failing steps + D_6 ω_6 step 6 R (`R` only) | — | 17 | A_5, D_5, D_6 |
| `R̃F ≃ νQ` (Div) | 2 | — | 2 | sl_6 ω_3 s0, D_5 ω_5 s0 |
| linkers with two twins give no generator | 12 linkers (2 + 10) | — | 12 | A_6, D_6 |
| Rule E, `N = 1` (E0–E6) | 24 D_5 words | 12 (signs) | 12 | D_5 |
| Rule E, `N = 2` (E0–E7, C±) | 66 words + 28 stack words (N = 1 and 2) | 66 (signs, uniform) | 21 stack words | A_5, D_5, A_6, D_6, E_6 |
| Port (two-stack `D² = 0` + H_0) | sl_6 ω_3 s0 (64 sampled) | — | 1 | A_5 (D_5 ω_5 s0: §4) |

Smallest failing cases: Conjecture N for `N = 3` (D_6 ω_6 step 1 R `64534623451234`, 14 letters); Conjecture N without a
one-twin linker (D_6 ω_6 step 0 R `645346234512346`); Rule E outside its role configuration (sl_7 ω_3 step 59 L
`321432543654`, D_6 ω_6 step 6 R `645346234123`, 12 letters: 856/2048 failing sources, §3.3); naive rules K / NF (§1.2,
`213221` and D_5 ω_5 s0).

### 5.3 Status

**Proved.** Lemma 1.1; Prop. 5.2 (b) (exact division with a normalisation ⇒ anti-chain, given `d'² = 0`) and (c) (the
Y-datum from (Div) + dot lemma with `ν | μ`); the non-existence statements of §1.3/§2.3 are exact finite certificates
(non-solvability over ℚ of the closed subsystem `|I| ≤ 1` in the complete ansatz) for the words listed.
**Computed (exact; scripts and logs named in each section; negative controls everywhere).** §1.2 (small words), §1.3
(minuscule normalisations), §2 (local lifting: edges, `k`, `H`; identity with the stored edge; homotopy between the two
generators), §2.3 (campaigns), §2.4 (class of `R̃F`), §3 (structured/role ansatz, Rule E), §4 (ports).
**Conjectured.** Conjecture N (as corrected), Conjecture 5.3, Rule E beyond the tested words.
**Fitted on few instances.** The signs of Rule E were fitted on all the words of the role-ansatz runs (12 for `N = 1`,
66 for `N = 2`) and then tested on unfitted words (§3.3); the shapes and coefficient monomials were read off at 2 words
(D_5 ω_5 s0, sl_6 ω_3 s0) and confirmed by the uniqueness of the role-ansatz solution at all 90 words.
**Failed / open.** (1) A closed formula for `k` (only its leading term is identified, §2.2). (2) `N = 3`: the normalisation
is not `ν_z`. (3) Arcs whose linkers all have two twins: no predicted normalisation. (4) Proofs of Rule E and of Conjecture N.
(5) The two-stack ports at more steps (memory: 22–26 GB per sampled run).

## 6. Scripts (`proofs/checks/`, `sage -python`)

| script | content |
|---|---|
| `17_lib.py` | `Stack` (one stack word, degrees `o_R`, bare move), complete-ansatz `edge_test(ν)` and `division(ν)` |
| `17_edge_scan.py` | Task A: minimal normalisations in the complete ansatz (small words) |
| `17_words.py` | test words: pairing identity at `m` / at every slot (`allpair`), cycle-free, arcs and free linkers |
| `17_khom.py`, `17_ksparse.py`, `17_sparse.py` | division equation, sparsest `k` (mod-p search, exact re-solve), sparse linear algebra |
| `17_rdiv.py` | division edge for a given `k` (`Division`), candidate rules K and NF for one twin (failed beyond degenerate words, §1.2) |
| `17_lift.py` | **local lifting**: `Lifter` (edge with bare `ν`; `moving=` structured, `allowed=` role ansatz), `GenLifter` (`k`, `H`), `h0_test` |
| `17_h0scan.py` | the normalisation ideal at levels `≤ 1`, exact over ℚ, all bijections |
| `17_campaign.py` | Conjecture N on minuscule-type words (`words`) and on actual stack words (`stacks`) |
| `17_hdiv.py` | the class of `R̃F` (`(Div)` with the normalisation `ν`) |
| `17_structured.py` | the edge in the structured ansatz (moving strands `{m} ∪ Same ∪ {z_0, z}`) |
| `17_rule_e.py`, `17_rule_e_fit.py`, `17_signfit.py`, `17_signfit_cross.py`, `17_shapes.py` | role ansatz, canonical edges, shapes, sign fits (per word and across words) |
| `17_rule_e_formula.py` | **Rule E** (closed formula), tests by direct composition (`word`, `words`, `stacks`), negative controls |
| `17_edge_data.py` | census of the stored two-twin edge (sl_6 ω_3 s0) |
| `17_port.py` | Task C: `LiftDatum` (edge + `H` by lifting, Y or X side), port to two-stack envelopes, `check_all`, H_0 |
| `17_logs/drivers/*.py` | small drivers behind individual logs |
