# 16 — The one-stack ingredients of a gluing map: the rightward edge and the null-homotopy of the renormalised bigon

## RESUME NOTES (keep at the top; updated after every result)

* **State (2026-11-29, round 1):** Task B done (§2: 83 components, all split exactly, test set stored). Task A done (§1;
  **dot-lemma criterion Prop. 1.4: 163/163**). Task C: Rule D (division homotopy on `C_L`, one twin) 25/25 (19 unfitted);
  **σ-self-duality of the division edge and Rule X′ = σ(Rule D) on `C_R`: 40/40**; recursive dot lemma with the transport
  2-cell (Lemma 3.3); full solver-free one-stack data for all 106 `N ≤ 1` problems of the test set, Rules D/X′ also on 46
  new words (D_6 ω_1, sl_7 ω_3, sl_8 ω_2); generator ported to two-stack envelopes: sl_4 ω_2 6/6, sl_5 ω_2 12/12 (+ the
  type-II data chain of `S_9→S_8`), D_4 ω_1 8/8, D_4 ω_3 8/8, D_5 ω_1 10/10, sl_6 ω_2 20/20 whole steps (`check_all` all
  sources + H_0), sl_6 ω_3 step 2 (sampled). Task D: order-2 non-root components = linker-gauge homotopies in 6 of 8 (§4).
  Referee corrections R14_15 recorded at the end of §4.
* **Nothing running at hand-back** (`python3 checks/16_port_summary.py` summarises the port logs). The two-stack run of
  D_5 ω_5 step 3 (48 sampled sources) was stopped at 30 GB resident after 6 min (log moved to
  `16_logs/superseded/killed_memory/`); its one-stack data are exact (§3.5). **Memory:** each port process on a 512/1024-vertex case grows to 10–14 GB (12_lib caches the
  envelopes); a parallel launch of seven such runs thrashed the machine and was killed (`16_logs/superseded/killed_memory/`)
  — run them one at a time. Superseded runs (κ = 0, Rule X) in `16_logs/superseded/`.
* **Next (if resumed):** two twins (§5 item 1: start from the stored true edge of `345234123`, which is not `μ₀`-divisible);
  a proof of Rule D (it is short: D1–D4 + completion; the identity to prove is `RF + [d, H_div] = Q` on `C_L`); the
  σ-self-duality of `R_div` as a lemma; an explicit second-order formula (§4).
* **Plan.**
  1. §1 intrinsic statements (Task A): definitions of `R`, `Q`, `H^Y`, `H^X`, the dot lemma; what is forced
     (Hom / Ext dimensions in small cases, complete ansatz: `checks/16_dims.py`), what is a choice.
  2. §2 the test set (Task B): `checks/16_extract.py` splits every stored first-order component (15's
     `first_*.json`, first-order components of `brane_*.json`) into `G_AB, G_BC, G_BB^X, G_BB^Y` (+ diagnostics:
     `G_AC`, mixed and diagonal `G_BB` terms, tensor structure), converts the pieces into one-stack maps
     (06_lib cube of the stack word), checks the one-stack equations there, recomposes; stores
     `checks/16_data/onestack_*.json`.
  3. §3 recursion (Task C): the dot lemma by recursion on the word (cone of the last slot), first for words
     with every colour at most twice, then two twins; the rightward edge by recursion; tests on words not
     used; port to two-stack envelopes, `12_lib.check_all`, H_0.
  4. §4 higher components (Task D): test of the "coherent dots" reading on the stored branes.
* **Where:** scripts `checks/16_*.py`, data `checks/16_data/`, logs `checks/16_logs/`.

---

## 0. Conventions

As in `PROOFS.md` §1, `README_FOR_PROVERS.md`, 14 §0 (one stack `w = w'·m`, `C_L`, `C_R`, `F`, `d_L`, `d_R`,
`Ψ`, `h`, `ζ`, `ζ'`, `P`, `Q`), 15 §1.4 (data format), 12 §0 (two-stack envelopes, `d_{J'}G + Gd_J = 0`).

## 1. The one-stack problems, intrinsically (Task A)

Fix a stack word `w = w'·m` (more generally any cycle-free word satisfying the pairing identity `δ_{c,k} + A − 2N = 1`
at `m`), red colour `k`, `c = c(m)`, `Same = {a < m : c(a) = c}`, `N = |Same|`. `C(w) = Cone(F : C_R → C_L)` with
`C_L = 1_c ⊗ C(w')` (strand `m` at the far left, `d_L = 1 ⊗ d'`), `C_R = C(w') ⊗ 1_c` (far right, `d_R = −d' ⊗ 1`), 05 §3.
Maps are families of components `I → K`, right multiplication by `e_I a e_K` (first-then); `[d, X] := dX + Xd`.

**Definition 1.1 (rightward edge).** A *rightward edge* of `w` is `R : C_L → C_R` with components `I → K`,
`|K| = |I| + 1`, homogeneous of the degree `o_R := deg Ψ − N·deg(dot_c)` (the degree of the bare reverse move
`∅ → {m}`, i.e. of `Ψ/ζ'`), such that
  `d_L R + R d_R = 0`  (equivalently `(1 ⊗ d') R = R (d' ⊗ 1)`: a chain map `1_c ⊗ C(w') → C(w') ⊗ 1_c`),
normalised by: the bare move `∅ → {m}` has coefficient 1. In module terms (`C(w')` resolving `M_{w'}`) it lifts the
renormalised R-matrix `L(c) ∘ M_{w'} → M_{w'} ∘ L(c)`; `F` lifts the one in the other direction.

**Definition 1.2 (renormalised bigon, `c_0`).** `P = ∏_{z ≠ m} q_{mz}` (labelled), `Q := ⌊P/ζζ'⌋_{x_m} = e·x_m + c_0`
(14 §0, Lemma 4.1): `e` the leading coefficient (a monomial), `c_0` a linear form in the dots of `w'`, **symmetric in the
dots of each colour** (the numerator `P` is a product over all strands of each adjacent colour, the divisor symmetric in
the twins), hence a *central* linear form on `C(w')`.

**Definition 1.3 (the homotopies).** *Y-datum* of normalisation `μ` (a monomial): `H^Y : C_L → C_L`, `|K| = |I| + 1`,
with `μ R F + [d_L, H^Y] = μ e · x_m` on `C_L`. *X-datum*: `H^X : C_R → C_R` with `λ F R + [d_R, H^X] = λ e' · x_m` on
`C_R`. (14 Def. 1.0 / Prop. 1.1: the gluing component is `λR^X + μR^Y + λH^X + μH^Y` with `R^X, H^X` the X-datum of the
left stack `J·p`, `R^Y, H^Y` the Y-datum of the right stack `K'·p`; §2 shows that all stored components are of this form.)

**Splitting of the Y-datum.** Write `H^Y = μ H_div − 1 ⊗ K` with
  (Div)  `R F + [d_L, H_div] = Q`   on `C_L`   (*the division part*: a statement about the strand `m` and its twins),
  (Dot)  `[d', K] = μ·c_0 · id`   on `C(w')`   (*the dot lemma* for the central linear form `μc_0` on the prefix).
(Div) + (Dot) give a Y-datum. (Div) has an explicit solution for the division edge (§3.1, `N ≤ 1`), hence for every edge
homotopic to it. Conversely a Y-datum and (Div) give `[d_L, H^Y − μH_div] = −μc_0`, i.e. `μc_0 ≃ 0` on `C_L = 1 ⊗ C(w')`.
So, given (Div), **a Y-datum with normalisation `μ` exists iff `μc_0 ≃ 0` on `C_L`** (and `μc_0 ≃ 0` on `C(w')` suffices).

**What is forced [computed].** Complete homogeneous ansatz (`checks/16_dims.py`; every klrw basis braid × every monomial
of the degree), at the exact degrees of the problem:

| word (red) | `N` | `dim (anti-chain R)/(d_Lk − kd_R)` at `o_R` | `dim H^1(End C_L)` at deg `H` | `dim H^1(End C_R)` | `dim H^0(End C_L)` at deg `RF` |
|---|---|---|---|---|---|
| `2312` (2) | 1 | 1 (Z = 2, B = 1) | 0 (Z = B = 3) | 0 | 1 (Z = 29, B = 28) |
| `2132` (2) | 1 | 1 | 0 | 0 | 1 |
| `213` (2), `M = u_2` | 0 | 1 (Z = 1, B = 0) | 0 | 0 | 1 |
| `12432` (1), `M = u_1` | 1 | 1 (Z = 3, B = 2) | 0 (Z = B = 8) | 0 (Z = B = 8) | 1 (Z = 80, B = 79) |
| `3243` (3), `M = u_2` | 1 | 1 | 0 (Z = B = 3) | 0 | 1 |
| `3423` (3), `M = u_2` | 1 | 1 | 0 | 0 | 1 |
| `32142` (3), `M = u_3` | 1 | 1 | 0 (Z = B = 8) | 0 | 1 |
| `32143` (3), `M = u_2` | 1 | 1 | 0 (Z = B = 6) | 0 | 1 |
| `124321` (1), `M = r_2²t_23t_24` | 1 | 1 (Z = 1, B = 0) | 0 (Z = B = 89, 623 unknowns) | — | 1 (Z = 535, B = 534) |
| `321432` (3), `M = r_3²u_2t_34u_3` | 1 | 1 | 0 (Z = B = 88) | — | — |

(log `16_logs/dims.log`, `16_dims_batch.sh`). So: `R` is unique up to homotopy and scalar; `H^Y`, `H^X` are
unique up to homotopy (`[d, K_2]`, `K_2` of shift 2) once `R` is fixed; the class of `RF` in `H^0(End C_L)` is
one-dimensional in its degree (it is the class of `Q`, 14 §4.1). **Choices:** the representative of `R` (the free
linker `z` in 14 Def. 3.2, the homotopy `k`), the representative of `H` (normal form N of 10/15 = one choice), the
normalisation monomial `μ` (forced to be a multiple of the least one, below), and the sign conventions.

**Proposition 1.4 (the dot lemma criterion) [computed; conjectured in general].** Let `u` be a stack word (red `k`),
`f` a central linear form on `C(u)`, and `f = Σ_j γ_j Q_j` its (unique, triangular) expansion in the renormalised
bigons `Q_j` of the slots of `u` (14 Lemma 4.1), `γ_j ∈ ℚ(r,t,u)`. Then
  **`f · id_{C(u)}` is null-homotopic over the polynomial ring `ℤ[r,t,u]` iff every `γ_j` is a polynomial.**
*Evidence* (`checks/16_dotlemma.py`, log `16_logs/dotlemma.log`; complete homogeneous ansatz for the homotopy on all
vertices, equation `[d, K] = f·id`): 163 tests on 9 words (`213`, `231` (sl_4), `12432`, `1243` (D_4), `3243`, `21324`,
`32143` (sl_5), `32142` (D_4 ω_3), `1235432` (D_5, with a twin pair in the prefix)): for `f = M·c_0` of the next slot with
`M` = the predicted least monomial (= lcm of the denominators of the `γ_j`) and `M/v` for every variable `v | M`, and for
`f = M_c·s_c` (`s_c` = sum of the dots of colour `c`) with `M_c` predicted and `M_c/v`: **163 of 163 agree** (null-homotopic
exactly when the criterion says so; in particular every proper divisor of the predicted `M` fails). Consequences:
(i) the normalisation monomials of 14 Prop. 4.2 (12's `λ, μ`) are the annihilator monomials of `c_0` in the dot lemma;
(ii) at D_5 ω_1 step 0 the smaller predicted monomial is the least one (12's has an extra `t_32`, 14 §4.2).
*Remark.* If `C(u)` is a projective resolution of `M_u = H_0(C(u))`, `f ≃ 0` iff `f` annihilates the generator `e_∅` of
`M_u` (12's H_0 test), so Prop. 1.4 describes the torsion of `M_u` over `ℤ[r,t,u]` in degree one: `M_u ⊗ ℚ(r,t,u)` kills
every dot, but over the polynomial ring `γ_j`'s denominators survive.

## 2. The true `R` and `H` extracted from the data (Task B)  **[computed]**

**Procedure** (`checks/16_extract.py`, library `checks/16_lib.py`; driver `checks/16_extract_all.sh`, logs
`16_logs/extract_*.log`). For a stored first-order component `G : S_{J'} → S_J` (15's `first_*.json`, and the order-1
components of `brane_*.json` whose chains have `p` outermost on both sides), every klrw basis term is classified by
the **vertex** membership of `p` (source `A`/`BL`, target `BR`/`C`) and by the set of other elements whose strand
changes state or label: `G_AB`, `G_BC`, `G_AC`, and `G_BB` split into `X` (only elements of `J` move), `Y` (only
elements of `K'`), `0` (nothing else moves), `mix`. Then:
* *tensor test*: every `Y` piece at a source with left block in state `U_J` is compared (after dropping the uncrossed
  far block, which is legitimate by 05 Lemma 3.1 and the klrw basis-braid convention 05 §3) with the piece at
  `U_J = ∅`; likewise every `X` piece in `U_K`;
* *one-stack data*: `Y` side on the cube of the right stack word `K'·p` (red `kR`, 06_lib), from the sources with
  `U_J = ∅`: `R̃ := G_BC`, `H̃ := G_BB^Y`; `X` side on the cube of `J·p` (red `kL`), sources with `U_K = ∅`:
  `R̃ := (−1)^{|target|} G_AB`, `H̃ := (−1)^{|target|} G_BB^X` (the identification `ι : b'' ≅ C_R` of 14 Prop. 1.1; with
  this sign `d_R = −d_J` is absorbed, §0);
* *checks on the one-stack cube* (06_lib tree formula, independent of 12_lib): `d_L R̃ + R̃ d_R = 0` at every source
  of `C_L`; `R̃F + [d_L, H̃]` (Y) resp. `FR̃ + [d_R, H̃]` (X) is diagonal, the identity braid times `b · x_m` with **one**
  constant `b` at every source; `μ₀` := the coefficient of the bare move `∅ → {m}` in `R̃`.

**Results** (`16_logs/extract_*.log`; summary by a short script over `16_data/`):
* **83 first-order components** processed (sl_4 ω_2, sl_5 ω_2 (two chain sets + the data chain of `S_9→S_8`),
  D_4 ω_1, D_4 ω_3, D_5 ω_1 (brane + step 0), sl_6 ω_2 (all 20 steps), sl_6 ω_3 steps 0, 1, 2, D_5 ω_5 steps 2, 3, 16,
  17 and the piece of step 1, sl_7 ω_2 steps 0, 24, 28, 29); 19 brane components skipped because their chains do not
  have `p` outermost (the one-stack picture needs it).
* **Every component splits exactly:** no `G_AC` term, no `mix` term, no `G_BB` term moving `p` alone, in 72 607
  classified terms (`AB` 11 002 + 1 048 with `p` exchanged, `BC` 11 195 + 1 325, `BB^X` 20 922 + 2 963, `BB^Y`
  21 452 + 3 701). So the converse of 14 Prop. 1.1 holds on all stored data: `G = λR^X + μR^Y + λH^X + μH^Y`.
* **Tensor structure** holds at every source of every component, with the Koszul sign `(−1)^{|U_far|}` (166 of 166
  `R`- and `H`-pieces where a far block exists; no mismatch).
* **One-stack equations hold for all 166 sides** (83 Y + 83 X): `R̃` is an anti-chain map and `R̃F + [d,H̃] = b·x_m`
  resp. `FR̃ + [d,H̃] = b·x_m` with a single monomial `b` (the piece of D_5 ω_5 step 1: on the 37 sources of the piece).
  With `R := R̃/μ₀` (bare move coefficient 1) this is the Y- resp. X-problem of §1 with normalisation `μ₀` and
  `b = μ₀·e`.

**The test set** (`checks/16_data/onestack_<source>.json`; per component: `record` (tag, `p`, `J`, chains, term
counts, and per side: word, red, `N`, `μ₀`, `b`, check results) and `maps` (`R̃`, `H̃` as lists of
`{src, tgt, terms: [{word, mono, coeff}]}` in the one-stack algebra of 06_lib; loader `16_lib.map_from_json`, viewer
`16_show.py`). Distinct one-stack problems (word, red, side): N = 0: 32 Y + 24 X with multiplicity-free prefix, 4 Y + 3 X
with twins in the prefix; N = 1: 11 Y + 6 X with multiplicity-free prefix, 14 Y + 12 X with twins in the prefix (among
them the failing steps of 12: D_5 ω_1 step 0 `12354321`, sl_6 ω_2 step 0 `5432651432`, sl_6 ω_3 step 2 `34523124`,
D_5 ω_5 step 3 `43215324`, sl_5 `S_9→S_8` X side `213243`); N = 2: 2 Y (sl_6 ω_3 step 0 `345234123`, D_5 ω_5 step 1
`435234123`, piece). D_5 ω_5 step 0 is absent (N does not exist there, 15 §2).

## 3. Construction by recursion on the word (Task C)

### 3.0 The recursion, structurally

By §1 the Y-datum of `w = w'·m` is `H^Y = μ H_div − 1 ⊗ K_{μc_0}` with `K_f` a null-homotopy of the central linear form
`f` on `C(w')`. `K_f` is built by recursion on `w'` through the cone of its last slot `n` (`C(w') = Cone(F_n)`), using the
expansion `f = γ_n Q_n + g` (`g` central on `C(w_{<n})`, Lemma 4.1 of 14):

    K_f = [[ γ_n H^X_{n,div} − K_g ⊗ 1 ,   κ_n ],          (rows: from C_R(n), from C_L(n); columns: to C_R(n), to C_L(n))
           [ γ_n R_n                    ,   γ_n H^Y_{n,div} + 1 ⊗ K_g ]]

where `R_n, H^Y_{n,div}, H^X_{n,div}` are the edge and the two division homotopies of the prefix `w_{≤n}` (Defs. 1.1,
1.3, (Div)), and `κ_n : C_R(n) → C_L(n)` (a "2-cell") solves `d_R κ_n + κ_n d_L = −(F_n K_LL + K_RR F_n)`. The diagonal
blocks of `[D, K_f]` are `f` by construction ((Div) on both halves; the X-side renormalised bigon of `F_nR_n` is the
same linear form `Q_n`, checked on every X record of the test set, §2), the `C_L → C_R` block vanishes because `R_n` is an
anti-chain map, and the 2-cell kills the `C_R → C_L` block. **For a slot with `N_n = 0`** everything is explicit and
proved: `R_n = Ψ_n` (bare reverse move), `H_{n,div} = 0` (`Ψ_nX_n = X_nΨ_n = P_n = Q_n` by the product rule, no
same-colour crossing), `F_n = X_n = Φ_n` is natural (06 Prop. 4.2) so `F_n(1 ⊗ K_g) = (K_g ⊗ 1)F_n` and `κ_n = 0`. Hence
for a **multiplicity-free** prefix `K_f = Σ_j γ_j h_j` (Koszul reverse moves, 09 Prop. 8.2) — this is 12 Thm. 2.3. So the
recursion needs, at each slot with a twin, three local pieces — the edge (14 §3), the two division homotopies (§3.1–3.2
below) — and the 2-cell (§3.4, open).

*Reading of 12's term rules in these terms* [observation from the shapes; the identification of the spectator terms is
not tested term by term]: 12's `(ii)` = the bare move of `R^Y`; the hand-over terms of `G_BC` = the `k`-part of 14's
division; `(iii q)` with the expansion coefficients = the Koszul part `γ_q h_q`; the own-pair `T1`, `T2` = the terms
`D4`, `D3` of `H^Y_div` below; the twin raise with `μe/lc(q_a)` (14 Obs. 4.3 (a)) = `D1`; the spectator `T1/T2` (b' down)
and `T3/T4` (b' up) = `H^Y_{n,div}` and `H^X_{n,div}` of the spectator's slot `n = b'` inside `K_{μc_0}`; 15's attached
swaps (rule A) = the dot completion and attachment of §3.1 (and, for spectators, of the 2-cells).

### 3.1 The division homotopy on `C_L`, one twin: Rule D  **[computed: 25/25 words, 19 not used for fitting]**

Let `N = 1`, `Same = {a}`, `z` the innermost free linker of `(a, m)` (14 Def. 3.2), `z'` the other linker, `R` the
division edge of 14 with this `z`. Notation: `e`, `Q` of Def. 1.2; `lc_a` = the `x_a`-coefficient of the bigon `P_a` of
`a` (one factor `u_c x_a` or `t_{c,c(y)}x_a + t x_y`, by the pairing identity at `a`); `κ(I,s) = (−1)^{#{i∈I : i>s}}`;
`q(s,y) = t_{c(s)c(y)}x_s + t_{c(y)c(s)}x_y` (labelled dots at the source); `β(I→J; σ)` the klrw basis braid; `Ψ_s` the
bare reverse elementary move of `s`. For `I ∈ C_L`:

| term | present iff | target, bijection | coefficient |
|---|---|---|---|
| D1 | `a ∉ I` | `I + a`, bare move `Ψ_a` | `(e/lc_a) κ(I,a)` |
| D2 | `z, z' ∉ I` | `I + z`, `Ψ_z` | `(e/t_{c,c(z)}) κ(I,z)` |
| D3 | `a, z ∉ I` | `I + z`, `(a m)` (exchange, both down) | `r_c lc_a · (1 if z' ∉ I, q(a,z') if z' ∈ I) · κ(I,z)` |
| D4 | `a ∉ I`, `z` or `z' ∈ I` | `I + a`, `(a m)` (the strand of `m` up into `a`'s slot) | `r_c · q_4 · κ(I,a)`, `q_4 = t_{c,c(y)}` if only `y ∈ {z,z'}` is in `I`, `t_{c,c(z')}q(m,z) + t_{c,c(z)}q(a,z')` if both |

**Completion (twins in the prefix).** (A1) *Dot completion:* in every term `T` (target `J`), each labelled dot `x_b` on the
outer member of a twin pair `(y, b)` of the word in the tree state at the source (`y ∉ I`, `b ∈ I`; `y, b` neither
exchanged nor moved by `T`) is replaced by `x_b + (−1)^{#{i∈J : y<i<b}} r_{c(b)}·swap(y,b)` (the term with target
`J − b + y`, bijection composed with `(y b)`, coefficient the `x_b`-coefficient of `T` times `r_{c(b)}` and the sign).
(A2) *Attached swaps* (15's rule A, on the children): a child `T'` with exchange set `E` gets, for every twin pair `(y,b)`
in the tree state disjoint from `E` and the moved elements, with **exactly one** linker `ξ ∈ E`, the child
`T'∘swap(y,b)` with coefficient `× r_{c(b)} t_{c(b),c(ξ)} (−1)^{#{i∈J':y<i<b}} (−1)^{[ξ is the outer member of its pair]}`,
recursively.

**Computation 3.1** (`checks/16_rules.py hdiv-testset --negctrl`, log `16_logs/hdiv_testset.log`; direct composition
on the 06_lib cube, no solver): `R F + [d_L, H_div] = Q` holds **at every source of `C_L` for all 25 one-twin Y words
of the test set**: the 11 with multiplicity-free prefix and 14 with twins in the prefix — nested (`124321` D_4 step 0,
`12354321` **D_5 ω_1 step 0**, `1235432`, `321423`, `43215324` **D_5 ω_5 step 3**), one interlacing of type I
(`321432`, `432543`, `4325143`, `43215342`) or type II (`342312`), two interlacings (`43251432` **sl_6 ω_2 step 0**), three
(`5432651432` **sl_7 ω_2 step 0**), type I + type II (`34523124` **sl_6 ω_3 step 2**, `34523412` sl_6 ω_3 step 1).
*Fitted on:* D1–D4 on `2132`, `12432` (read off from the data, §2, after subtracting the Koszul dot part); the sign of
(A1) on `321432` (from a structured solve, `checks/16_fitcorr.py`), its type-II form (the in-place sign counts the target)
on `342312`; (A2) is 15's rule A transcribed (its outer-member sign chosen among 4 variants on `34523124`/`34523412`).
**Not used in fitting: 19 words** (including the three-interlacing word and the failing steps of 12 above).
*Negative controls:* flipping the sign of any one of D1–D4 fails at 6–32 sources on every word ≤ 6 letters; flipping
(A1) fails at 12 of 32 sources where it fires (`321432`, `342312`, `432543`).
**Cases without any stored data** (`checks/16_newwords.py`, logs `16_logs/newwords_*.log`; every left and right stack word
of every step with `N = 1`, default chains): D_6 ω_1 (≤ 9 letters) 6 words, sl_7 ω_3 (≤ 8) 32 words, sl_8 ω_2 (≤ 8) 18 words;
**46 of them not in the test set; Rule D and Rule X′ (§3.2′) exact on all 56.**

### 3.2 The division homotopy on `C_R`: Rule X  **[computed: 11/18]**

For `I ∈ C_R` (`m ∈ I`), the X-side shapes are the mirror images (12's `T3`, `T4`):

| term | present iff | target, bijection | coefficient |
|---|---|---|---|
| X1 | `a ∉ I`, `[z∈I] = [z'∈I]` | `I + a`, `Ψ_a` | `(e/lc_a) κ(I,a)` |
| X2 | `z ∉ I`, `[a∈I] ≠ [z'∈I]` | `I + z`, `Ψ_z` | `(e/t_{c,c(z)}) κ(I,z)` |
| X3 | `a ∉ I`, not both `z, z' ∈ I` | `I + a`, `(a m)` (`a`'s strand up into `m`'s slot) | `−r_c q_3 κ(I,a)`, `q_3 = t_{c,c(z')}q(m,z) + t_{c,c(z)}q(a,z')` (both down), `t_{c,c(y)}` (`y` the unique linker down) |
| X4 | `a ∈ I`, `z ∉ I` | `I + z`, `(a m)` (exchange, both up) | `−r_c lc_a (q(m,z') if z' ∉ I, else 1) κ(I,z)` |

**Computation 3.2** (`16_rules.py hdivX-testset`, log `16_logs/hdivX_testset.log`): `F R + [d_R, H^X_div] = Q` at every
source of `C_R` for **11 of the 18** one-twin X words: all 6 with multiplicity-free prefix (fitted on `2132`; signs
confirmed on `12342`; 4 independent: `32142`, `21342`, `123453`, `213452`) and all 5 with nested twins (`123421`,
`321423`, `1234532`, `12345321`, `53214325`) — none used in fitting. **Fails for the 7 interlaced X words** (`213243` =
the X stack of sl_5 `S_9→S_8`, `231423`, `2314523`, `23145234`, `53214352`, `231456234`, `2314562345`): on `C_R` the
completion of §3.1 does not fire (the dotted factors carry `x_{z'}` only when `z'` is down) and the missing terms are not
attached swaps alone: at `213243` the least correction (structured solve) has 17 terms, among them rule-A children of
`X3` but also changed coefficients of `X1`, `X3` at sources where the spectator pair `(y, z')` is in the *reversed*
state (`y` up, `z'` down) — the type-II mechanism of 12 §3.5 / 15 §4.3.1. Open.

### 3.2′ The division homotopy on `C_R` by the symmetry σ: Rule X′  **[computed: 40/40]**

σ = mirror ∘ transpose (10 §3, 12 §3.3) on one stack (`checks/16_sigma1.py`): `e_I A e_K → e_{K^c} A e_{I^c}` (the
mirrored labelled state of `I` is that of the complement `I^c`), word reversed with letters `i ↦ N − i` (`N = m+1`), a sign
`−1` per crossing of two black strands of one colour, dots moved to the other end with mirrored indices; it is an
anti-automorphism fixing `r, t, u` and the labelled polynomials, and it exchanges `C_L` and `C_R`.

**Computation 3.2′** (`16_sigma1.py testset`, log `16_logs/sigma1_testset.log`; all 40 distinct one-twin words of the test
set, both sides): (a) `σ(d) = ε d ε` for vertex signs `ε` (determined along a spanning tree; **0 inconsistent components
in 40 words**); (b) **the division edge of 14 (innermost free linker) is σ-self-dual: `ε σ(R_div) ε = R_div` at every
source, 40/40**; (c) consequently `H^X_div := ε σ(H^Y_div) ε` (Rule D mirrored) satisfies `F R_div + [d_R, H^X_div] = Q`
at every source of `C_R`: **40/40, including all 7 interlaced X words where Rule X fails** (`213243`, `231423`, `2314523`,
`23145234`, `53214352`, `231456234`, `2314562345`). (Given (a), (b) and Rule D, (c) is formal: apply σ to
`R F + [d_L, H] = Q`.) So Rule X is superseded by Rule X′, and the X side of every one-twin problem is reduced to Rule D.
*Negative controls* (log `16_logs/sigma1_negctrl.log`, words `213243`, `231423`, `123421`): flipping the sign of D1 or D3
before mirroring fails at 16–32 sources, flipping (A1) at 12 (where it fires), omitting the vertex signs `ε` at 12–32.

### 3.3 The full one-stack datum without twins in the prefix  **[computed: 73/73; proved for `N = 0`]**

For a word whose prefix is multiplicity-free: `R` = `Ψ` (`N = 0`) or 14's division edge (`N = 1`), `M` = the least
monomial of Prop. 1.4 (lcm of the denominators of the `γ_j(c_0)`), `K = Σ_j Mγ_j h_j` (Koszul), and

    H^Y = M·H_div − K   (Y side, Rule D),        H^X = M·H^X_div − K   (X side, Rule X),

satisfy `M R F + [d_L, H^Y] = M e x_m` resp. `M F R + [d_R, H^X] = M e x_m` (`checks/16_rules.py datum-testset`, log
`16_logs/datum_testset.log`): **73 of 73** test-set words (56 with `N = 0`, 17 with `N = 1`). For `N = 0` this is a
theorem (product rule + 09 Prop. 8.2, as in 12 Thm. 2.3).

### 3.4 The dot lemma through twin slots: the 2-cell is the transport formula  **[derived; computed]**

`checks/16_dotrec.py` implements the recursion of §3.0 literally (`DotRec`: `K(u, f)` from `K(u', g)` transported by
`ι_L`, `ι_R` (05 Lemma 3.1; the klrw basis braids are compatible, 05 §3: letters `+1` resp. unchanged, dot indices of the
colour `c(n)` shifted by one for `ι_L`), the edge `R_n`, Rule D / Rule X′ for `H^{Y,X}_{n,div}`, and the 2-cell below),
and `FullDatum`: `H^Y = M·H_div − ι_L K(w', M c_0)`, `H^X = M·H^X_div + ι_R K(w', M c_0)`. Both the dot lemma on `C(w')`
(all four blocks of `[D, K] = f`, at every vertex, at every level of the recursion) and the defining equation of the datum
are checked by direct composition.

**Lemma 3.3 (the 2-cell) [proved given (★) and multiplicity ≤ 2 of `c(n)` in `u`].** Let `N_n = 1` (twin `a`), `A = ι_L K_g`,
`B = ι_R K_g` with `[d', K_g] = g` on `C(u')`, `h` the transport row of 11 Def. 4.5 at the slot `n` (so that (★)
`Φ_n = ζF_n + h d_L − d_R h`, 14 §0), and assume `[h, g] = 0`. Then
  `ζ·(B F_n − F_n A) = −(d_R ω + ω d_L)`,   `ω := h A + B h`   (`C_R → C_L`),
so if `ω` is divisible by `ζ = x_a − x_n` coefficientwise, `κ_n := −ζ^{-1} ω` solves the `C_R → C_L` block of the extension
of `K_g` through `n`: `d_R κ_n + κ_n d_L = BF_n − F_nA`.
*Proof.* Naturality of the intertwiner move (06 Prop. 4.2, any element of the prefix algebra): `B Φ_n = Φ_n A`. Insert (★)
and use `d_L A = g − A d_L`, `B d_R = −g − d_R B` (`d_L = ι_L d'`, `d_R = −ι_R d'`) and that `ζ` commutes with `A`, `B`
(`x_a` is the only dot of colour `c(n)` in `u'`): `ζ(BF − FA) = hg − gh − (hA + Bh)d_L − d_R(hA + Bh)`. ∎ This is 14 §5.2's
"conjugated homotopy" `ω = ζ^{-1}(𝔨h − h𝔨)`, made precise; the left multiplication by `ζ` is injective (F1′), and exact
divisibility then gives the block equation as in 14 Prop. 3.1.

*Computation.* With `κ_n := −ζ^{-1}(hA + Bh)` (the γ_n-part of the block, `γ_n(F H^Y_div + H^X_div F)`, needs no 2-cell in
any case met): at D_4 (`12432`) `κ = 0`; at the levels where the extension through a twin slot with `γ_n = 0` failed with
`κ = 0` (`345234` inside sl_6 ω_3 step 1, 14 of 64 sources; `4321532` inside **D_5 ω_5 step 3**, 28 of 128) the division by
`ζ` is **exact** and the recursion passes at every level; the opposite sign of `κ` fails (28 sources) — negative control.

**Computation 3.5** (`16_dotrec.py testset 10 --all`, log `16_logs/dotrec_testset.log`): the full, solver-free Y- and X-data
(edge + homotopy, least normalisation) of **every `N ≤ 1` problem of the test set: 106 of 106 exact** — Y: 32 + 4 (`N = 0`,
prefix multiplicity-free / with twins), 11 + 14 (`N = 1`); X: 24 + 3, 6 + 12 — the dot lemma on `C(w')` exact at every level of
the recursion in all of them. Among them the Y stacks of D_4 ω_1 step 0 (`124321`), **D_5 ω_1 step 0** (`12354321`), **sl_6 ω_2
step 0** (`43251432`), **sl_7 ω_2 step 0** (`5432651432`), **sl_6 ω_3 steps 1, 2** (`34523412`, `34523124`), **D_5 ω_5 steps 2, 3**
(`43215342`, `43215324`), and the X stacks of sl_5 `S_9→S_8` (`213243`, type II), sl_6/sl_7 ω_2 (`23145234`, `2314562345`) and
D_5 ω_5 steps 16, 17. (Earlier, incomplete runs with Rule X instead of X′ and with `κ = 0` are kept in `16_logs/superseded/`;
with `κ = 0` the words `34523124`, `34523412`, `43215324`, `43251432` fail, at 28–48 sources.)

### 3.5 Port to the two-stack envelopes: whole steps  **[computed]**

`checks/16_port.py` assembles, for an adjacent step with 12's default chains, `G = s_X λ (R^X, H^X) + μ (R^Y, H^Y)` from the
one-stack data of the left stack `J·p` (X, red `kL`) and the right stack `K'·p` (Y, red `kR`): `R^Y` = Ψ or 14's division
edge, `H^Y` = Rule D + recursive dot lemma; `R^X` the same edge, `H^X` = Rule X′ + dot lemma; inverse of the conversion of
§2 (far block re-inserted, Koszul sign `(−1)^{|U_far|}`, X vertex sign `(−1)^{|K|}`); `λ = e_Y m/g`, `μ = e_X m/g` with `m`
least such that `λ` is a multiple of `M_X` and `μ` of `M_Y` (Prop. 1.4); **`s_X = (−1)^{N_X + N_Y}`** (the signs `(−1)^N` of
the renormalised bigons; no fitting per step). Tests: `12_lib.check_all` (direct composition `d_{J'}G + Gd_J = 0`, 12's
tree-formula envelopes, independent of 06_lib), 12's H_0 test (`12_unique.h0_test`), negative controls (one coefficient
doubled at the base vertex; the opposite `s_X`). Batch `checks/16_port_batch.sh`, logs `16_logs/port_<case>.log`.

| case | steps | covered (`N_X, N_Y ≤ 1`) | `D² = 0` (sources) | H_0 non-trivial | negative controls |
|---|---|---|---|---|---|
| sl_4 ω_2 | 6 | 6 | 6/6 (all 16) | 6/6 | detected (both kinds) |
| sl_5 ω_2 | 12 | 12 | 12/12 (all 64) | 12/12 | detected |
| D_4 ω_1 | 8 | 8 | 8/8 (all 64) | 8/8 | detected |
| D_4 ω_3 | 8 | 8 | 8/8 (all 64) | 8/8 | detected |
| D_5 ω_1 | 10 | 10 | **10/10** (all 256) | 10/10 | other `s_X` fails at each |
| sl_6 ω_2 | 20 | 20 | **20/20** (all 256; `port_A5_w2_part1..3.log`) | 20/20 | other `s_X` fails at each |
| sl_6 ω_3 | 30 | step 2 run | 1/1 (64 sampled of 512; `port_A5_w3_s2.log`) | 1/1 | other `s_X` fails |
| (D_5 ω_5, sl_7 ω_2, D_6 ω_1; rest of sl_6 ω_3) | | | not run to the end (memory; see RESUME NOTES) | | |

**The failing steps of 12 §7** (all sources unless said): item 1, **sl_5 ω_2 `S_9→S_8` with the data's type-II chain**
(`16_port.py file=15_data/first_A4_w2_S9S8_data.json --negctrl`, log `16_logs/port_A4_w2_S9S8_data.log`): X word `213243`
(type II, Rule X′), **`D² = 0` at 64/64, H_0 non-trivial, negative controls detected**; item 3, **D_5 ω_1 step 0** (log
`port_D5_w1.log`): Y word `12354321` (nesting depth 3), **256/256, H_0 non-trivial**, with the least normalisation
`μ = r_2²r_3²t_23²t_34t_35` (12 needed an extra `t_32`); item 2, **sl_6 ω_2 step 0** (log `port_A5_w2.log`; default chains,
Y word `45342312`, two type-I interlacings): **256/256, H_0 non-trivial**, other sign fails; item 4, **sl_6 ω_3 step 2**
(type II unavoidable, Y word `34523124`): **64/64 sampled sources, H_0 non-trivial**, other sign fails. Item 5 (D_5 ω_5 step
3) and sl_7 ω_2 step 0: their one-stack data are exact (§3.4–3.5: `43215324`, `5432651432`), but the two-stack runs were
not completed (memory: > 30 GB for the 1024-vertex envelopes; RESUME NOTES). Not tested.

### 3.6 The generator as it stands (self-contained)

*Input:* a minuscule poset, an adjacent step `J' = J ⊔ {p}`, chains (left stack word `J·p`, red `kL`; right stack word
`K'·p`, red `kR`), with `p` having at most one twin in each stack and the twin arcs having a free linker. *Output:* the
gluing component `G : S_{J'} → S_J`, solver-free:
1. For each stack word `u` (both `J·p` and `K'·p`, and recursively all prefixes `w_{≤n}` with a twin at `n`): the edge `R_u`
   (`Ψ` if no twin; 14 Def. 3.2 division with the innermost free linker otherwise), `H^Y_{u,div}` by Rule D (§3.1, with dot
   completion and attached swaps), `H^X_{u,div} = ε σ(H^Y_{u,div}) ε` (§3.2′).
2. The dot lemma `K(u', f)` on the prefix by the recursion of §3.0/§3.4 (Koszul reverse moves at slots without twin; at a
   twin slot `γ_nR_n`, `γ_nH^{Y,X}_{n,div}`, the transported `K(u'', g)` and the 2-cell `−ζ^{-1}(hA + Bh)` of Lemma 3.3).
3. `M` = least monomial of Prop. 1.4; `H^Y = M H_div − ι_L K(w', Mc_0)`, `H^X = M H^X_div + ι_R K(w', Mc_0)`.
4. `λ = e_Y m/g`, `μ = e_X m/g` (least `m` with `M_X | λ`, `M_Y | μ`); `G = (−1)^{N_X+N_Y} λ (R^X, H^X) + μ (R^Y, H^Y)` in the
   two-stack envelope (far blocks re-inserted with the Koszul sign `(−1)^{|U_far|}`, X vertex sign `(−1)^{|K|}`).
*Not covered:* a moving element with two twins on one side (`N = 2`), and an arc without free linker.

## 4. Higher components: the coherent-dots reading (Task D)

*The reading to test.* First order = the null-homotopies of the dots (`G_p` factors through `Kos(x_p)`, §1), second order =
homotopies between `H_pH_q` and `−H_qH_p` (corrected by edges), and so on — an action of the dots up to coherent homotopy.
For **comparable** movers `q > p` only one path `S_k → S_l → S_m` exists (`q` must leave first), so the second-order
component is a null-homotopy of the single composite `G_qG_p`; the "commutator" form applies only to **incomparable**
squares, where both paths exist and the Massey equation is `[d, g] = −(G_qG_p + G_pG_q)`.

**Classification of the stored higher components** (`checks/16_higher.py`, pure python on the JSON term records; logs
`16_logs/higher_<brane>.log`; per term: the region change of each mover (`A`, `B`, `C`) and the set of other elements
moving or exchanged, classified X / Y / mixed / none) [computed]:
* *A single mover crossing both red strands* (`A → C`) occurs in every higher component of every brane (e.g. sl_4 ω_2
  `S_2→S_0`: patterns `(p1: A→C, p3: A→B)` 5 terms, `(p1: B→C, p3: A→C)` 5 terms), and never at first order (§2: no
  `G_AC`). In the Koszul picture such a term is the composite `R^X_p R^Y_p` of the two edges of one mover — the "edge
  correction" of the reading; its coefficients are smaller than the products of the first-order normalisations (sl_4
  `(i)₂`: `t_23` against `λ_{p3}λ_{p1}μ_{p1} = u_2 r_2²t_21t_23`), so the second order is a *renormalised* (divided)
  product, as `R = Ψ/ζ'` is at first order.
* Terms moving elements of **both** blocks (besides the movers) occur at order 2–4 in D_4 (32 at order 2), sl_5 ω_2
  (74–88 at order 2, 38–42 at order 3), D_5 ω_1 (304, 220, 48); none in sl_4 ω_2.
* **The non-root components.** *Only order 2 is meaningful* (R14_15 §(c): at order 4 the components depend on choices in
  non-unique lower components); the order-2 ones are forced (Xin5 kernel 0, non-zero right-hand side). sl_5 ω_2: `8→5`
  (dump), `4→1`, `8→4` (canonical), 6 terms each: **every term (18 of 18)** has one and the same motif — the exchange of
  exactly one twin pair (`(p3,p6)` or `(p1,p4)`) with **both** of its linkers (`p4, p5` resp. `p2, p3`) moving up, and no
  other element moving except the movers, which only change region (`B`, passive). sl_6 ω_2 (brane finished after 15;
  log `16_logs/higher_motif_order2.log`): `12→7` (24/24), `7→3` (24/24), `9→4` (48/48) consist of the motif; **`4→1` and
  `13→9` do not**: 40 of 108 resp. 114 terms are the motif, 20 more the motif with an attached swap of the interlaced pair
  (`(p5,p8)` resp. `(p1,p4)`), the other 48 resp. 54 are double exchanges of the interlaced chain in which a linker of the
  gauged pair is itself exchanged — not classified. (The order-4 sl_5 components `7→0`, `9→4`, `6→0`, `9→2` also consist of
  the motif, 19/19 terms, but are not invariants.) This is exactly the shape of the homotopy
  between the two division edges with the two different free linkers (14 §3.3: `R_{z} − R_{z'} = d_Lκ − κd_R`,
  `κ = ±r·[hand-over of the pair, both linkers raised]`; the gauge between 10's `Xin5` and `Xout5`). [computed: 6 of the 8
  order-2 non-root components entirely, 2 partly; `16_higher.py --motif`, logs `16_logs/higher_motif*.log`; coefficients not
  compared.] *Negative control:* the same test on the root higher components of the two sl_5 branes: 533 of 1983 and 524 of
  2020 terms (≈ 26%) have the motif, none of the 36 components consists of it alone.

**Verdict.** The data do **not** contradict the coherent-dots reading, but they sharpen it in two ways. (1) The order-2
non-root components are not homotopies between two different dot actions `H_pH_q` and `H_qH_p`: in 6 of 8 one mover is
passive and the component is, term for term, of the shape of the *linker gauge homotopy of the other mover's edge* — the
two paths of the square use different chains, hence different normal-form representatives of the same edge, and the
second-order component is (in shape) the homotopy between them; in the remaining 2 (sl_6 ω_2 `4→1`, `13→9`, an interlaced
chain) this accounts for about half of the terms only. This explains why they depend on the chains (15 §5.1) and why the
higher components are not unique (the gauge freedom of §1: `R` is unique only up to homotopy). (2) For comparable movers
the second-order component is a null-homotopy of one composite, containing the `A→C` composite of the two edges of the
lower mover, renormalised. **Not done:** an explicit formula recovering the second-order components from the first-order
one-stack data (no candidate was tested by direct composition); so the reading remains a heuristic, consistent with all
stored data, with the refinement (1) as its only quantitatively checked content.

**Corrections received from the referee of 14/15 (`R14_15_referee.md`) and where this file depends on them.**
(1) 14 Prop. 1.1's "Equivalently" clause: the Koszul complex is `Kos(f) = (b' ⊕ b'', d_{b'} − d_{b''} + fι)`, `ι = (−1)^{|U∩J|}`;
this file uses only the main statement (`G = λR^X + μR^Y + λH^X + μH^Y` is anti-chain) and its converse, verified directly
(§2). The sign `ι` agrees with §2's identification: the X-side vertex sign `(−1)^{|K|}` there is `(−1)^{|U∩J|}` up to a
global sign. Where §1/§4 say "`G_p` factors through `Kos(x_p)`" the corrected differential is meant. (2) The hypothesis
"`p` outermost in both stacks" is used throughout; §2 skipped exactly the 19 brane components violating it (among them
D_4 ω_1 `S_4→S_2`), and `16_port.py` uses 12's default chains, which satisfy it. (3) 14 Prop. 3.1 needs `d'² = 0` for the
prefix tree formula: for the words used here this is a theorem when every colour occurs at most twice (PROOFS §2.2) and is
otherwise computed (every cube used is checked indirectly by the direct-composition tests; the anti-chain property of the
edges is checked directly in §2 and in every port run, components `a → b''`, `b' → c`). (4) Existence of `H` for `N = 0`
is proved here only for multiplicity-free prefixes (§3.3 says so). (5) 14 §4.2's Gröbner statement is not used. (6) 15's
count is 123 first-order components; this file counts its own (83 processed + 19 skipped, §2) and does not use 15's.
"Non-root" is used at order 2 only (above).

## 5. Status

**Proved (in this file).**
* §1 the splitting `H^Y = μH_div − 1⊗K` (Div)+(Dot) ⇒ Y-datum (immediate); for `N = 0` the full datum (`R = Ψ`, `H_div = 0`,
  Koszul dot part) for multiplicity-free prefixes (product rule, 09 Prop. 8.2) and the recursion through slots with `N_n = 0`
  (`κ = 0` by naturality of `X_n = Φ_n`, 06 Prop. 4.2).
* Lemma 3.3: the 2-cell through a twin slot is `−ζ^{-1}(hA + Bh)`, given (★), `[h, g] = 0`, colour multiplicity ≤ 2 and
  exact divisibility (the identity itself is proved).
* §3.2′ (c) is formal given (a), (b) and Rule D.

**Computed (exact arithmetic over ℚ[r,t,u]; scripts named in each section; negative controls in every test).**
* Task B: 83 stored first-order components split exactly as `λR^X + μR^Y + λH^X + μH^Y` (no `A→C`, mixed or diagonal
  terms; tensor structure with Koszul sign); 166 one-stack data (Y and X) satisfy their equations on the 06_lib cube; test set
  stored (`16_data/`).
* Task A: `R` unique up to homotopy and scalar, `H^{Y,X}` unique up to homotopy (`H^1(End) = 0`), the class of `RF`
  one-dimensional — 10 words (`16_logs/dims.log`); **Prop. 1.4 (dot-lemma criterion): 163/163 tests on 9 words.**
* Task C: **Rule D** (`H_div` on `C_L`, one twin, with dot completion and attached swaps): **25/25** one-twin Y words, 19 not
  used for fitting (incl. D_5 ω_1 step 0, D_5 ω_5 step 3, sl_6 ω_2 step 0, sl_7 ω_2 step 0, sl_6 ω_3 steps 1, 2). **σ:**
  `σ(d) = εdε` and the division edge is σ-self-dual on 40/40 one-twin words; **Rule X′ = σ(Rule D): 40/40** (Rule X proper:
  11/18, fails on interlaced X words); Rules D and X′ also on 46 new one-twin words of D_6 ω_1, sl_7 ω_3, sl_8 ω_2 (no data).
  Full solver-free data (recursive dot lemma with the transport 2-cell): **106/106** `N ≤ 1` problems of the test set. Port to
  two-stack envelopes: every step tested passes `check_all` and H_0 (§3.5 table: 6 + 12 + 1 + 8 + 8 + 10 + 20 steps at all
  sources, 1 sampled; incl. the failing steps 1–4 of 12 §7).
* Task D: of the 8 order-2 non-root components (sl_5 ω_2: 3, sl_6 ω_2: 5), 6 consist entirely of terms of the shape of the
  linker-gauge homotopy of one mover's edge, 2 (sl_6 ω_2 `4→1`, `13→9`) only partly (negative control: ≈ 26% of the terms of
  root components).

**Conjectured.** Rule D (+ completion) and Rule X′ for every one-twin step of a minuscule cup brane; Prop. 1.4 for every stack
word; the σ-self-duality of the division edge; the transport 2-cell (Lemma 3.3) is exact whenever needed.

**Fitted on few instances (marked).** D1–D4 read off from 2 words (`2132`, `12432`); the completion sign from 2 (`321432`,
`342312`); the outer-member sign of the attached swaps chosen among 4 variants on 2 words (`34523124`, `34523412`) — it is
15's rule A sign; the relative sign `s_X = (−1)^{N_X+N_Y}` read off from sl_4 ω_2 and then applied without search. All
other words of §3.1–3.5 were not used for fitting.

**Failed / open (smallest cases).**
1. **Two twins (`N = 2`)**: no rule. The true edge exists (test set: sl_6 ω_3 step 0, `345234123`; D_5 ω_5 step 1 piece,
   `435234123`) and contains all permutations of the three colour-`c` strands (64 hand-overs with the consecutive twin, 64 with
   the non-consecutive one, 64 three-cycles, 80 double exchanges, 256 bare moves); moreover `G_BC/μ₀` is **not polynomial**
   there (144 of 528 coefficients not divisible by `μ₀`; at `435234123`: 15 of 66) — the normalisation enters the edge itself,
   which explains 14's failure in ansätze with bare coefficient 1. Smallest case: `345234123` (sl_6 ω_3 step 0, right stack).
   The stored two-twin edge is nevertheless **σ-self-dual** (`ε σ(R̃) ε = R̃` at 256/256 sources of `345234123`; scratch check
   with `16_sigma1.Sigma1` on the test-set map), so also for `N = 2` the X side reduces to the Y side by σ.
2. **No free linker** (D_5 ω_5 step 0, `4352341235`): not in the test set (N does not exist there, 15 §2); untouched.
3. Rule X proper fails for interlaced pairs on `C_R` (superseded by Rule X′, so not a gap of the generator).
4. The higher components: no explicit formula from first-order data (§4).
5. Proofs: Rule D, the σ-self-duality and the dot-lemma criterion are computed only.

## 6. Scripts (`proofs/checks/`, `sage -python`)

| script | content |
|---|---|
| `16_lib.py` | conversion two-stack ↔ one-stack (`Converter`), one-stack equation checks, (de)serialisation, `Bigons` (`P_j`, `Q_j`, `e`, `c_0`, triangular expansion) |
| `16_extract.py`, `16_extract_all.sh` | Task B: split every stored first-order component, check, store `16_data/onestack_*.json` |
| `16_show.py`, `16_hdiv.py` | view a test-set record; the division part `H_div` of the data after subtracting the Koszul dot part (Y and X) |
| `16_dims.py`, `16_dims_batch.sh` | Task A: Hom/Ext dimensions in the complete ansatz |
| `16_dotlemma.py`, `16_dotlemma_batch.sh` | Task A: the dot-lemma criterion (Prop. 1.4) against complete-ansatz null-homotopies |
| `16_rules.py` | Task C: Rule D (`OneTwin`), Rule X (`OneTwinX`), dot completion / attached swaps, `Datum` (multiplicity-free prefix); modes `hdiv-testset`, `hdivX-testset`, `datum-testset` |
| `16_fitcorr.py` | discovery only: least correction to Rule D / X in a structured ansatz |
| `16_sigma1.py` | σ on one stack, vertex signs, σ-self-duality of `R_div`, Rule X′ (`OneTwinXsigma`), mode `testset` |
| `16_twocell.py` | discovery: the 2-cell by a complete-ansatz solve |
| `16_dotrec.py` | the recursive dot lemma (`DotRec`, `Transport`, 2-cell of Lemma 3.3) and `FullDatum`; mode `testset` |
| `16_port.py`, `16_port_batch.sh`, `16_port_queue.sh`, `16_port_summary.py` | the generator in 12's two-stack envelopes; `check_all`, H_0, negative controls; mode `file=` (a data file's own chains); summary of the logs (`16_port_parallel.sh`: do not use, memory) |
| `16_newwords.py` | Rules D and X′ on one-twin words of cases without stored data |
| `16_higher.py` | Task D: classification of higher components; `--motif` (gauge motif of non-root components) |
