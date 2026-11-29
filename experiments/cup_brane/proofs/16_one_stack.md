# 16 — The one-stack ingredients of a gluing map: the rightward edge and the null-homotopy of the renormalised bigon

## REVISION NOTES (after the referee report `R16_referee.md`; 2026-11-29)

The referee found **no fatal error**. Every point of the report was repaired; nothing was renumbered. New or rewritten proofs
are marked *post-referee* (not refereed). Fixer's scripts: `checks/F16_*.py`, logs `checks/F16_logs/`.

1. **Lemma 3.3 used beyond its hypothesis** (R16 A.1, B.2, C.2 item 1, §E) → §3.4 rewritten. The lemma is restated with its true
   scope: (a) the identity (as before, refereed); (b) `hg − gh = −g_aζh`; (c) `g_a = −γ_ne`, hence **`[h, g] = 0 ⟺ γ_n = 0`**
   (15 of the 50 twin levels of the 106 problems; 35 have `γ_n ≠ 0`); (d) `κ_n = −ζ^{-1}ω` solves the block of §3.0 at `γ_n = 0`,
   and at `γ_n ≠ 0` iff the identity **(Θ) `F H^Y_div + H^X_div F = e·h`**, which is stated as **[computed, not proved]** with the
   counts (R16: 41 words, directly on 9; 18: 13 words, 9 of them further). (b)–(d) are post-referee (from 18 §4 and R16 §E). The
   sentence "the γ_n-part needs no 2-cell in any case met" is deleted as false. It is now said explicitly that `16_dotrec.py`
   uses `κ = −ζ^{-1}(hA + Bh)` at every level, that "106/106" is a valid computation but not covered by Lemma 3.3 at 35 levels,
   and that what it computes is **18 Theorem 4.4** (cited as proved in 18, not refereed). §§3.0, 3.6, 5 adjusted.
2. **Rule D not implementable from the text** (R16 A.2, B.1, B.3, C.2 items 2–3) → Def. 1.2 now defines `e` as the
   `x_m`-coefficient of `Q` and states `e = (−1)^N e^{(14)}`; §3.1 rewritten: exactly two linkers (pairing identity), "free"
   and "innermost" made explicit, twin pair / outer member / linker / exchange and moved sets defined, (A1) applied to D1–D4
   only, **(A2) only to (A1)-children and their (A2)-descendants** (equivalently 15's degree filter on the 25 words), the sign
   of (A2) made explicit. *Fresh-reader test:* a separate reader implemented Rule D from the revised text alone
   (`checks/F16_ruled.py`, primitives `F16_fresh_api.py`, harness `F16_fresh_cmp.py`): **equal to `16_rules.py` term by term at
   every source of the 25 test words and of the referee's 13 new words**, equation exact everywhere; the reader's two
   remarks (the meaning of "free"; "outer member of the 2-cycle") were made explicit in the text. The referee's 13 new words
   and the 3 default-chain words were added to the support counts as referee tests (§3.1, §5).
3. **Scope of the generator** (R16 B.2, C.2 item 4) → §3.6 excludes prefix slots with two earlier twins: `D_5 ω_5` steps 0, 19,
   `sl_7 ω_3` steps 1, 3, 53, 57; recounted (`F16_scope.py`): no other excluded step among eleven cases.
4. **Overstated interpretations** (R16 A.3, B.5, C.2 item 5) → §5 item 1: the 144/528 count is about the stored representative,
   "consistent with", not "explains", 14's failure (the missing colour-4 factors recorded); §4: "`A→C` in every higher component"
   → "in every root higher component" (false at the 3 non-root order-2 components of sl_5 ω_2); the motif analysis is stated
   as a shape test, its interpretations as conjectural; "movers passive" removed.
5. **Cosmetic** (R16 C.3, C.2 item 6) → §2: 64 571 classified terms (recounted from the logs), "+ p exchanged" are subsets;
   wrong word labels (sl_7 ω_2 step 0 `5432651432`; data vs. default chains named everywhere); Prop. 1.4: over `ℚ[r,t,u]`, 160
   distinct tests of 163 lines, 27 decided by degree, the crashed `A_4` run noted, the referee's 143/143 added; "checked at every
   level" → "at the top level", with the silent division in `DotRec.kappa` noted; the two `K`s of §§3.3/3.4; `e'` in Def. 1.3;
   `N` in §3.2′; the referee's closed form of `ε(I)` (proved by hand for the `δ₀` terms, otherwise computed) and σ tests on the
   new words; the referee's port reruns and new negative control; the default-chain words of the failing steps (§3.5);
   centrality of `g` in the recursion (§3.0, R16 B.2 "small gap"); the two-twin σ check now has a log (referee).

*Points where the fixer departs from the report.* (i) R16 §D.2 says the negative controls on the 13 new words "fail at
25–100 % of the sources"; the log gives 12.5 % for (A2) (37.5 % for (A1), 75 % for D2–D4, 100 % for D1); the text gives the
exact figures. (ii) 18's text says that `[h, g] = 0` "never holds when the lemma is needed"; the referee's count (it holds at
15 of the 50 levels, among them the two where `κ ≠ 0` is needed) is the correct one and is the one used here. No disagreement
with the referee's verdicts.

## RESUME NOTES (keep at the top; updated after every result)

* **State (2026-11-29, round 1; see REVISION NOTES for the corrections after R16):** Task B done (§2: 83 components, all split
  exactly, test set stored). Task A done (§1; **dot-lemma criterion Prop. 1.4: 160/160 distinct tests**). Task C: Rule D
  (division homotopy on `C_L`, one twin) 25/25 (19 unfitted) + 13 referee words;
  **σ-self-duality of the division edge and Rule X′ = σ(Rule D) on `C_R`: 40/40**; recursive dot lemma with the transport
  2-cell (Lemma 3.3; at twin slots with `γ_n ≠ 0` it rests on the computed identity (Θ)); full solver-free one-stack data for all 106 `N ≤ 1` problems of the test set, Rules D/X′ also on 46
  new words (D_6 ω_1, sl_7 ω_3, sl_8 ω_2); generator ported to two-stack envelopes: sl_4 ω_2 6/6, sl_5 ω_2 12/12 (+ the
  type-II data chain of `S_9→S_8`), D_4 ω_1 8/8, D_4 ω_3 8/8, D_5 ω_1 10/10, sl_6 ω_2 20/20 whole steps (`check_all` all
  sources + H_0), sl_6 ω_3 step 2 (sampled). Task D: order-2 non-root components have the *shape* of linker-gauge
  homotopies in 6 of 8 (§4; coefficients not compared).
  Referee corrections R14_15 recorded at the end of §4.
* **Nothing running at hand-back** (`python3 checks/16_port_summary.py` summarises the port logs). The two-stack run of
  D_5 ω_5 step 3 (48 sampled sources) was stopped at 30 GB resident after 6 min (log moved to
  `16_logs/superseded/killed_memory/`); its one-stack data are exact (§3.5; for the default-chain word `43523124` tested by
  the referee). **Memory:** each port process on a 512/1024-vertex case grows to 10–14 GB (12_lib caches the
  envelopes); a parallel launch of seven such runs thrashed the machine and was killed (`16_logs/superseded/killed_memory/`)
  — run them one at a time. Superseded runs (κ = 0, Rule X) in `16_logs/superseded/`.
* **Next (if resumed):** a proof of (Θ) (§3.4; `Θ − e·h` is a cycle, R16 §E) — with Rule D and Rule X′ this is 18's (Div*);
  two twins (§5 item 1: start from the stored true edge of `345234123`, whose stored representative is not `μ₀`-divisible;
  front 17 works on it); a proof of Rule D (it is short: D1–D4 + completion; the identity to prove is `RF + [d, H_div] = Q` on
  `C_L`); the σ-self-duality of `R_div` as a lemma; an explicit second-order formula (§4).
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
`|K| = |I| + 1`, homogeneous of the degree `o_R := deg Ψ − N·deg(dot_c)` (i.e. a degree-preserving map shifted by `o_R`,
the degree of the bare reverse move `∅ → {m}`, i.e. of `Ψ/ζ'`), such that
  `d_L R + R d_R = 0`  (equivalently `(1 ⊗ d') R = R (d' ⊗ 1)`: a chain map `1_c ⊗ C(w') → C(w') ⊗ 1_c`),
normalised by: the bare move `∅ → {m}` has coefficient 1. In module terms (`C(w')` resolving `M_{w'}`) it lifts the
renormalised R-matrix `L(c) ∘ M_{w'} → M_{w'} ∘ L(c)`; `F` lifts the one in the other direction.

**Definition 1.2 (renormalised bigon, `e`, `c_0`) [sign convention fixed after R16].** `P = ∏_{z ≠ m} q_{mz}` (labelled;
`q_{ma} = r_c²` for a twin `a`, `q_{mz} = t_{c,c(z)}x_m + t_{c(z),c}x_z` for `c(z) ∼ c`, `q_{mW} = u_cx_m` if `c = k`, `1`
otherwise), `Q := ⌊P/ζζ'⌋_{x_m}` (Euclidean division in the variable `x_m` by `ζζ' = (−1)^N∏_{a∈Same}(x_a − x_m)²`; 14 §0,
Lemma 4.1). **In this file `e` denotes the `x_m`-coefficient of `Q`, and `c_0 := Q − e·x_m`**, so that `Q = e·x_m + c_0`.
*Relation to 14.* In 14's notation (as corrected after R14_15) `Q = (−1)^N(e^{(14)}x_m + c_0^{(14)})`, with `e^{(14)}` the
`x_m`-leading coefficient of `P` (a monomial with coefficient `+1`, = `e_Y` resp. `e_X` of 09 §2). Hence
**`e = (−1)^N e^{(14)}`, `c_0 = (−1)^N c_0^{(14)}`**; for `N = 1`, `e = −e^{(14)}`. This is the convention of
`checks/16_lib.Bigons.e_c0`, of Rule D (D1, D2, §3.1) and of every formula of this file. (The first version cited 14 for
`Q = e x_m + c_0` and left the sign open; with `e^{(14)}` in D1, D2 Rule D fails at every source of `2132`, 8 of 8, R16 B.1.)
`c_0` is a linear form in the dots of `w'`, **symmetric in the dots of each colour** (`P` does not depend on `x_a`; it is
a product over all strands of each adjacent colour, and the divisor is symmetric in the twins), hence a *central* linear
form on `C(w')`. For `N = 1` the Euclidean division gives `Q = e·x_m + 2e·x_a + (symmetric in the other colours)`: the
`x_a`-coefficient of `Q` is `2e` (R16 B.1; used in §3.4).

**Definition 1.3 (the homotopies).** *Y-datum* of normalisation `μ` (a monomial): `H^Y : C_L → C_L`, `|K| = |I| + 1`,
with `μ R F + [d_L, H^Y] = μ e · x_m` on `C_L`. *X-datum*: `H^X : C_R → C_R` with `λ F R + [d_R, H^X] = λ e · x_m` on
`C_R`, with the same `e` of Def. 1.2 for the word `w` (the X-side renormalised bigon of `FR` is the same `Q`, §3.0; the first
version wrote an undefined `e'` here). (14 Def. 1.0 / Prop. 1.1: the gluing component is `λR^X + μR^Y + λH^X + μH^Y` with
`R^X, H^X` the X-datum of the left stack `J·p`, `R^Y, H^Y` the Y-datum of the right stack `K'·p`; §2 shows that all stored
components are of this form. For the left stack `e = (−1)^{N_X}e_X`, for the right one `e = (−1)^{N_Y}e_Y`, `e_X, e_Y` as in
09 §2.)

**Splitting of the Y-datum.** Write `H^Y = μ H_div − 1 ⊗ K` with
  (Div)  `R F + [d_L, H_div] = Q`   on `C_L`   (*the division part*: a statement about the strand `m` and its twins),
  (Dot)  `[d', K] = μ·c_0 · id`   on `C(w')`   (*the dot lemma* for the central linear form `μc_0` on the prefix).
(Div) + (Dot) give a Y-datum. (Div) has an explicit solution for the division edge (§3.1, `N ≤ 1`; **computed** on the
words listed there, not proved), hence for every edge homotopic to it (if `R' = R + d_Lκ − κd_R`, then
`R'F = RF + [d_L, κF]` because `d_RF = −Fd_L`). Conversely a Y-datum and (Div) give `[d_L, H^Y − μH_div] = −μc_0`, i.e. `μc_0 ≃ 0` on `C_L = 1 ⊗ C(w')`.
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

**Proposition 1.4 (the dot lemma criterion) [computed; conjectured in general; the "if" half for multiplicity-free `u` is
proved in 18 Prop. 4.1, not refereed].** Let `u` be a stack word (red `k`),
`f` a central linear form on `C(u)`, and `f = Σ_j γ_j Q_j` its (unique, triangular) expansion in the renormalised
bigons `Q_j` of the slots of `u` (14 Lemma 4.1), `γ_j ∈ ℚ(r,t,u)`. Then
  **`f · id_{C(u)}` is null-homotopic over the polynomial ring `ℚ[r,t,u]` iff every `γ_j` is a polynomial.**
(The first version wrote `ℤ[r,t,u]`; the solver works over `ℚ`, R16 B.1. Integrality is not examined.)
*Evidence* (`checks/16_dotlemma.py`, log `16_logs/dotlemma.log`; complete homogeneous ansatz for the homotopy on all
vertices, equation `[d, K] = f·id`): **160 distinct tests on 9 words** (`213`, `231` (sl_4), `12432`, `1243` (D_4), `3243`,
`21324`, `32143` (sl_5), `32142` (D_4 ω_3), `1235432` (D_5, with a twin pair in the prefix)): for `f = M·c_0` of the next slot with
`M` = the predicted least monomial (= lcm of the denominators of the `γ_j`) and `M/v` for every variable `v | M`, and for
`f = M_c·s_c` (`s_c` = sum of the dots of colour `c`) with `M_c` predicted and `M_c/v`: **160 of 160 agree** (null-homotopic
exactly when the criterion says so; in particular every proper divisor of the predicted `M` fails). *Counting* (corrected
after R16; recounted from the log by the fixer): the log has 163 test lines, of which 3 are duplicates (`M = 1` tested
twice where `M_pred = 1` at `213`, `231`, or `M_pred/v = 1` at `1243`); **27 of the 160 are decided by degree alone** (the
ansatz has 0 unknowns, so `f ≃ 0` iff `f = 0`). The batch script `16_dotlemma_batch.sh` also lists `3214` with next
letter 2 in type `A_4` (red 3); that run crashed (in `A_4` the word `32142` violates the pairing identity at its last slot,
and the expansion of `c_0` leaves a remainder; it is not the `D_4 ω_3` word `32142` of the list) and is not counted. *Independent test* (R16 §D.4, own complete-ansatz solver `R16_dotlemma.py` built on
`06_lib.ChainMapSystem`, not on `16_dims`): it reproduces the unknown counts at `12432`, and on 5 new prefixes (`134254`+3,
`1342546`+5 (E_6 ω_1), `643254`+3 (D_6 ω_6), `5674534`+6 (sl_8 ω_3), `786754`+6 (sl_9 ω_2)) **143 of 143** tests agree with
the criterion, 20 of them decided by degree alone. Consequences:
(i) the normalisation monomials of 14 Prop. 4.2 (12's `λ, μ`) are the annihilator monomials of `c_0` in the dot lemma;
(ii) at D_5 ω_1 step 0 the smaller predicted monomial is the least one (12's has an extra `t_32`, 14 §4.2).
*Remark.* If `C(u)` is a projective resolution of `M_u = H_0(C(u))`, `f ≃ 0` iff `f` annihilates the generator `e_∅` of
`M_u` (12's H_0 test), so Prop. 1.4 describes the torsion of `M_u` over `ℚ[r,t,u]` in degree one: `M_u ⊗ ℚ(r,t,u)` kills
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
* **Every component splits exactly:** no `G_AC` term, no `mix` term, no `G_BB` term moving `p` alone, in **64 571**
  classified klrw terms (`AB` 11 002, `BC` 11 195, `BB^X` 20 922, `BB^Y` 21 452; among them 1 048, 1 325, 2 963, 3 701
  respectively with `p` exchanged — these are subsets, not addends). (Corrected after R16: the first version wrote "72 607",
  which matches no sum; recounted by the fixer from the 83 `counts` lines of `16_logs/extract_*.log`. The referee's own
  recount from the JSON alone, `R16_split.py`, `R16_logs/split.log`, gives the same `AB`, `BC` and 0 terms of the excluded
  kinds; it counts `BB` per monomial, 25 854 / 27 558, instead of per klrw term.) So the converse of 14 Prop. 1.1 holds on
  all stored data: `G = λR^X + μR^Y + λH^X + μH^Y`.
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
them the failing steps of 12, all with the chains of 15's data: D_5 ω_1 step 0 `12354321`, sl_6 ω_2 step 0 `43251432`,
sl_7 ω_2 step 0 `5432651432` (the first version labelled it sl_6 ω_2), sl_6 ω_3 step 2 `34523124`, D_5 ω_5 step 3
`43215324`, sl_5 `S_9→S_8` X side `213243`; with 12's default chains the right stack words of sl_6 ω_2 step 0, D_5 ω_5
step 3 and sl_7 ω_2 step 0 are `45342312`, `43523124`, `5645342312`); N = 2: 2 Y (sl_6 ω_3 step 0 `345234123`, D_5 ω_5 step 1
`435234123`, piece). D_5 ω_5 step 0 is absent (N does not exist there, 15 §2).

## 3. Construction by recursion on the word (Task C)

### 3.0 The recursion, structurally

By §1 the Y-datum of `w = w'·m` is `H^Y = μ H_div − 1 ⊗ K_{μc_0}` with `K_f` a null-homotopy of the central linear form
`f` on `C(w')`. `K_f` is built by recursion on `w'` through the cone of its last slot `n` (`C(w') = Cone(F_n)`), using the
expansion `f = γ_n Q_n + g` (14 Lemma 4.1; `γ_n` is fixed by: `g` contains no `x_n`). *Why `g` is central on `C(w_{<n})`*
(added after R16 B.2, which noted that 14 Lemma 4.1 does not say it): `f` is central, hence symmetric in the dots of each
colour; the constant term of `Q_n` is central — for `N_n = 1` by Def. 1.2, for `N_n = 0` because `Q_n = P_n` is one linear
factor (`A_n = 1 − δ` by the pairing identity) whose partner `y` is the only strand of its colour in `w_{<n}` (a second
one would also be adjacent to `c(n)`, giving `A_n ≥ 2`); and the colour `c(n)` has in `w_{<n}` either no strand or exactly
one (the twin `a_n`, for multiplicity ≤ 2), whose dot is central for the algebra of `w_{<n}`. So `g` is a symmetric linear form
in the dots of every colour of `w_{<n}`, i.e. central.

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
below) — and the 2-cell (§3.4: the formula `κ_n = −ζ^{-1}(hA + Bh)`; it solves the block at `γ_n = 0` by Lemma 3.3 and in
general **if and only if** the identity (Θ) of §3.4 holds, which is computed, not proved).

*Reading of 12's term rules in these terms* [observation from the shapes; the identification of the spectator terms is
not tested term by term]: 12's `(ii)` = the bare move of `R^Y`; the hand-over terms of `G_BC` = the `k`-part of 14's
division; `(iii q)` with the expansion coefficients = the Koszul part `γ_q h_q`; the own-pair `T1`, `T2` = the terms
`D4`, `D3` of `H^Y_div` below; the twin raise with `μe/lc(q_a)` (14 Obs. 4.3 (a)) = `D1`; the spectator `T1/T2` (b' down)
and `T3/T4` (b' up) = `H^Y_{n,div}` and `H^X_{n,div}` of the spectator's slot `n = b'` inside `K_{μc_0}`; 15's attached
swaps (rule A) = the dot completion and attachment of §3.1 (and, for spectators, of the 2-cells).

### 3.1 The division homotopy on `C_L`, one twin: Rule D  **[computed: 25/25 words, 19 not used for fitting; + 13 referee words; text revised after R16]**

*Data of the word.* Let `N = 1`, `Same = {a}`. The *linkers* of the arc `(a, m)` are the slots `y` with `a < y < m` and
`c(y) ∼ c`; by the pairing identities at `a` and at `m` there are exactly two (`A_m − A_a = 2(N_m − N_a) = 2`; 18 Lemma
2.1(a), not refereed; R16 B.3). A linker `y` is *free* if no slot `s < y` **anywhere in the word** (also `s < a`) has the
colour `c(y)` (14 Def. 3.2; the reading "no such slot between `a` and `y`" gives another `z` at 2 of the 25 and 9 of the 13
words below, F16); under (M2) and the pairing identity at the linkers a free linker exists (18 Lemma 2.1(b), not refereed),
and it does in every word of this section (otherwise Rule D is not defined, §3.6). `z` := the free linker with the
**smallest** slot number (14's "innermost"), `z'` := the other linker. `R` = the division edge of 14
Def. 3.2 with this `z`. Notation:
* `e` = **the `x_m`-coefficient of `Q`** (Def. 1.2), i.e. `e = (−1)^N e^{(14)} = −e^{(14)}`, where `e^{(14)}` is 14's `e`
  (the leading coefficient of `P`); with `e^{(14)}` in place of `e` the rule fails (R16 B.1);
* `lc_a` = the `x_a`-coefficient of the bigon `P_a = q_{aW}∏_{y<a}q_{ay}` of `a` (by the pairing identity at `a`, `P_a` is a
  single linear factor, `u_c x_a` or `t_{c,c(y)}x_a + t_{c(y),c}x_y`);
* `κ(I,s) = (−1)^{#{i∈I : i>s}}`; `q(s,y) = t_{c(s)c(y)}x_s + t_{c(y)c(s)}x_y`;
* every coefficient is a labelled polynomial: `x_s` is the dot on the strand labelled `s`, read in the source state `I`,
  and the coefficient is placed at the source (left end) of the diagram;
* `β(I→J; σ)` = the klrw basis braid from the state `I` to the state `J` with strand bijection `σ` (in Rule D every `σ` is
  a product of disjoint transpositions of slots); the *bare move* of `s` is `β(I → I+s; id)` — only the strand of `s`
  moves, up; for `s ∈ {a, z}` no two strands of one colour cross in it (no earlier slot of the colour of `s`), so it is
  also the bracket `𝒟(std I → std(I+s))` (`06_lib.Dlab`, used by `16_rules.py`).

For `I ∈ C_L` (`m ∉ I`) the *primary terms* are:

| term | present iff | target, bijection | coefficient |
|---|---|---|---|
| D1 | `a ∉ I` | `I + a`, bare move of `a` | `(e/lc_a) κ(I,a)` |
| D2 | `z, z' ∉ I` | `I + z`, bare move of `z` | `(e/t_{c,c(z)}) κ(I,z)` |
| D3 | `a, z ∉ I` | `I + z`, `(a m)` (exchange, both down) | `r_c lc_a · (1 if z' ∉ I, q(a,z') if z' ∈ I) · κ(I,z)` |
| D4 | `a ∉ I`, `z` or `z' ∈ I` | `I + a`, `(a m)` (the strand of `m` up into `a`'s slot) | `r_c · q_4 · κ(I,a)`, `q_4 = t_{c,c(y)}` if only `y ∈ {z,z'}` is in `I`, `t_{c,c(z')}q(m,z) + t_{c,c(z)}q(a,z')` if both |

**Completion (twins in the prefix)** [rewritten after R16 for implementability; the rule is unchanged, it is the rule of
`16_rules.OneTwin`]. A *twin pair* is a pair of slots `y < b < m` of one colour with no slot of that colour strictly between
them; `b` is its *outer member*. It is *in the tree state at the source* if `y ∉ I` and `b ∈ I`. A *linker* of `(y, b)` is a
slot `ξ` with `y < ξ < b` and `c(ξ) ∼ c(b)`. Each term `T` carries: its target `J`, bijection `σ`, labelled coefficient `f`,
*exchange set* `E` (the slots in the 2-cycles of `σ`) and *moved set* `V` (the slots raised by `T`): D1 `E = ∅, V = {a}`; D2
`E = ∅, V = {z}`; D3, D4 `E = {a, m}`, `V = {z}` resp. `{a}`. For a twin pair `(y, b)` in the tree state at the source with
`y, b ∉ E ∪ V`, the *swap child* `T∘swap(y,b)` has target `J − b + y`, bijection `σ∘(y b)`, exchange set `E ∪ {y, b}`,
moved set `V`, and the coefficient given in (A1) resp. (A2).
* **(A1) Dot completion — applied once, to each of D1–D4 and to nothing else.** For every twin pair `(y, b)` as above whose
  labelled dot `x_b` occurs in `f`, add the swap child with coefficient `r_{c(b)}·(−1)^{#{i∈J : y<i<b}}·∂f/∂x_b` (`f` is
  linear in the dots, so `∂f/∂x_b` is the `x_b`-coefficient). In words: `x_b` is replaced by
  `x_b + (−1)^{#{i∈J:y<i<b}} r_{c(b)}·swap(y,b)`; the term `T` itself stays.
* **(A2) Attached swaps (15's rule A) — applied to every child produced by (A1) and, recursively, to every child produced
  by (A2); not to D1–D4 themselves.** For such a child `T'` (target `J'`, coefficient `f'`, exchange set `E'`, moved set `V`)
  and every twin pair `(y, b)` in the tree state at the source with `y, b ∉ E' ∪ V` that has **exactly one** linker `ξ` in
  `E'`, add the swap child `T'∘swap(y,b)` with coefficient
  `f'·r_{c(b)}t_{c(b),c(ξ)}·(−1)^{#{i∈J' : y<i<b}}·(−1)^{[ξ is the larger slot of the 2-cycle of σ' that contains it]}`
  (the sign is `−1` exactly when `ξ` is the outer member `b_1` of an earlier swap `(y_1, b_1)`; `ξ = a`, in the exchange
  `(a m)`, gives `+1`), and apply (A2) to it in turn.

`H_div(I)` is the sum of the primary terms and all their children, each term `f(x at I)·β(I → J; σ)`.
*Remarks on the reading.* (i) The count `#{i∈J' : y<i<b}` is the same before and after the swap. (ii) In all 25 + 13 words
below no child is reached along two different orders of attachment (`checks/F16_a2order.py`, logs
`F16_logs/a2order_*.log`; at most 3 attachments occur, at `5432651432`), so "recursively" may be read as sequences of
attachments or as sets. (iii) Restricting (A2) to children is equivalent, on the 25 words of Computation 3.1, to applying it
to every term and keeping only the children whose degree is that of `H_div` (15's degree filter): the referee's
implementations of the two readings agree with `16_rules.py` term by term at every source (R16 B.3); the children the
filter removes are exactly `D4∘swap(y,b)` with `ξ = a` (undotted children carried by the inner connector). *What was wrong
in the first version* (R16 A.2): it did not say that `e` is the `x_m`-coefficient of `Q` (with 14's `e`, D1 and D2 change
sign), and it did not say that (A2) acts only on children — read literally on D3 and D4 as well, it adds the wrong-degree
children `D4∘swap(y,b)` and fails at 9 of the 25 words (`R16_logs/ruled_testset_keep.log`).

**Computation 3.1** (`checks/16_rules.py hdiv-testset --negctrl`, log `16_logs/hdiv_testset.log`; direct composition
on the 06_lib cube, no solver): `R F + [d_L, H_div] = Q` holds **at every source of `C_L` for all 25 one-twin Y words
of the test set**: the 11 with multiplicity-free prefix and 14 with twins in the prefix — nested (`124321` D_4 step 0,
`12354321` **D_5 ω_1 step 0**, `1235432`, `321423`, `43215324` **D_5 ω_5 step 3**, data chain), one interlacing of type I
(`321432`, `432543`, `4325143`, `43215342` = D_5 ω_5 step 2, data chain) or type II (`342312`), two interlacings (`43251432`
**sl_6 ω_2 step 0**, data chain), three (`5432651432` **sl_7 ω_2 step 0**, data chain), type I + type II (`34523124`
**sl_6 ω_3 step 2**, `34523412` sl_6 ω_3 step 1). (The words of these steps with 12's default chains, which §3.5 uses, are
different; they were tested by the referee, below.)
*Fitted on:* D1–D4 on `2132`, `12432` (read off from the data, §2, after subtracting the Koszul dot part); the sign of
(A1) on `321432` (from a structured solve, `checks/16_fitcorr.py`), its type-II form (the in-place sign counts the target)
on `342312`; (A2) is 15's rule A transcribed (its outer-member sign chosen among 4 variants on `34523124`/`34523412`).
**Not used in fitting: 19 words** (including the three-interlacing word and the failing steps of 12 above).
*Negative controls:* flipping the sign of any one of D1–D4 fails at 6–32 sources on every word ≤ 6 letters; flipping
(A1) fails at 12 of 32 sources where it fires (`321432`, `342312`, `432543`).
**Cases without any stored data** (`checks/16_newwords.py`, logs `16_logs/newwords_*.log`; every left and right stack word
of every step with `N = 1`, default chains): D_6 ω_1 (≤ 9 letters) 6 words, sl_7 ω_3 (≤ 8) 32 words, sl_8 ω_2 (≤ 8) 18 words;
**46 of them not in the test set; Rule D and Rule X′ (§3.2′) exact on all 56.**
**Independent tests of the rule from the text** (added after R16; none of these words was used in fitting):
* *The referee's implementation from the text* (`checks/R16_ruled.py`, own code on 14's infrastructure; R16 §D.2), with the
  two repairs above: equal to `16_rules.py` **term by term at every source of the 25 words** (`R16_logs/cmp_rules_deg.log`,
  `cmp_rules_a2only.log`; the literal first-version reading differs at 74 sources, `cmp_rules_nodeg.log`).
* **13 new one-twin words** chosen by the referee, of types not in the data (`R16_logs/ruled_newwords.log`): `13425465`,
  `134254365`, `1342543165` (E_6 ω_1), `6543245136` (E_6 ω_6); `64534213`, `643215432`, `645346213`, `6432154362`
  (D_6 ω_6); `1234567543` (D_7 ω_1); `321432564`, `567456324` (sl_8 ω_3); `213243564`, `786756435` (sl_9 ω_2) — up to 10
  letters, up to 4 interlacings, with (A1) firing in 11 and (A2) in 6 of them: **exact at every source of all 13**; flipping
  the sign of D1 fails at 100 %, of D2, D3, D4 at 75 %, of (A1) at 37.5 % and of (A2) at 12.5 % of the sources of every word
  where the term occurs (read off from the log; R16 §D.2 says "25–100 %", which is not right for (A2)).
* *The default-chain words of the failing steps* (the words the port of §3.5 actually uses, not in any author log;
  `R16_logs/ruled_defaultchain.log`): `43523412` (D_5 ω_5 step 2), `43523124` (step 3), `5645342312` (sl_7 ω_2 step 0):
  **exact**, negative controls detected.
* *A second reimplementation from the revised text* (by a reader who saw only §0, Def. 1.2 and this subsection and a
  primitives module, `checks/F16_fresh_api.py`, not the code; `checks/F16_ruled.py`, harness `checks/F16_fresh_cmp.py`, logs
  `F16_logs/fresh_testset.log`, `fresh_newwords.log`): **equal to `16_rules.py` at every source of the 25 + 13 words**, and
  `RF + [d_L, H_div] = Q` at every source. The reader reported two underdetermined phrases of the first revision ("free"
  without "anywhere in the word"; "outer member of the 2-cycle"), now made explicit above; with the other readings `z`
  changes at 2 + 9 words resp. `H_div` changes at 4 sources of each of `43251432`, `34523412`, `34523124`.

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
mirrored labelled state of `I` is that of the complement `I^c`), word reversed with letters `i ↦ n − i` (`n = m+1`; the
first version wrote `N`, which is the twin count elsewhere), a sign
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
*The vertex signs in closed form* (found by the referee, R16 B.3, §D.5; not used by the code, which determines `ε` along a
spanning tree): **`ε(I) = (−1)^{Σ_{i∈I}(m − i + N_i)}`** up to a global sign, `N_i = #{a < i : c(a) = c(i)}`. Status: fits all
38 words (25 + 13 below) [computed]; for the `δ₀` (elementary-move) components it follows by hand (the Koszul sign of the
mover `j` changes by `(−1)^{m−j}` under `I ↦ I^c`, and σ contributes `(−1)^{N_j}` from the same-colour crossings of the
move) [proved by the referee for these terms only, not written out here]; for the pair terms of the tree formula no proof.
*Independent tests* (R16 §D.5, `R16_sigma.py`, logs `R16_logs/sigma_testset.log`, `sigma_newwords.log`): on the 25 Y words
and on the **13 new words** of §3.1 (E_6, D_6 ω_6, D_7, sl_8 ω_3, sl_9 ω_2): `σ(d) = εdε` (0 inconsistent components), the
closed form of `ε` (38/38), σ is an anti-automorphism on products of actual components (about 1 200–2 300 products per
word, 0 failures), `R_div` σ-self-dual (38/38) and **Rule X′ exact (38/38)**; without `ε` Rule X′ fails on every word except
`64534213`, where that control is uninformative.

### 3.3 The full one-stack datum without twins in the prefix  **[computed: 73/73; proved for `N = 0`]**

For a word whose prefix is multiplicity-free: `R` = `Ψ` (`N = 0`) or 14's division edge (`N = 1`), `M` = the least
monomial of Prop. 1.4 (lcm of the denominators of the `γ_j(c_0)`), `K = Σ_j Mγ_j h_j` (Koszul), and

    H^Y = M·H_div − K   (Y side, Rule D),        H^X = M·H^X_div − K   (X side, Rule X),

(on the Y side `K` stands for `1 ⊗ K = ι_L K` on `C_L`; on the X side for the map of `C_R` with `[d_R, K] = Mc_0`, i.e.
`−ι_R K` since `d_R = −ι_R d'` — this is `16_hdiv.dot_part_R`; §3.4 writes the same X-side map as `H^X = M·H^X_div + ι_R K`,
R16 C.3) satisfy `M R F + [d_L, H^Y] = M e x_m` resp. `M F R + [d_R, H^X] = M e x_m` (`checks/16_rules.py datum-testset`, log
`16_logs/datum_testset.log`): **73 of 73** test-set words (56 with `N = 0`, 17 with `N = 1`). For `N = 0` this is a
theorem (product rule + 09 Prop. 8.2, as in 12 Thm. 2.3).

### 3.4 The dot lemma through twin slots: the 2-cell  **[the identity proved; the recursion through a twin slot with `γ_n ≠ 0` rests on the unproved identity (Θ); computed. Rewritten after R16]**

`checks/16_dotrec.py` implements the recursion of §3.0 literally (`DotRec`: `K(u, f)` from `K(u', g)` transported by
`ι_L`, `ι_R` (05 Lemma 3.1; the klrw basis braids are compatible, 05 §3: letters `+1` resp. unchanged, dot indices of the
colour `c(n)` shifted by one for `ι_L`), the edge `R_n`, Rule D / Rule X′ for `H^{Y,X}_{n,div}`, and at **every** twin slot
the 2-cell `κ_n := −ζ^{-1}(hA + Bh)`, whatever `γ_n` is), and `FullDatum`: `H^Y = M·H_div − ι_L K(w', M c_0)`,
`H^X = M·H^X_div + ι_R K(w', M c_0)`. Checked by direct composition: the dot lemma `[D, K] = f` on `C(w')` (all four blocks,
at every vertex) **at the top level of the recursion**, and the defining equation of the datum. (The first version said
"at every level"; the lower levels are not checked separately — they are blocks of the top-level identity only given
(Div) — R16 C.3. The code divides `ω` by `ζ` and would silently drop a non-divisible remainder; the referee checked that
no term was dropped in any run, R16 §D.3; the code does not log it.)

**Lemma 3.3 (the 2-cell) [identity (a) proved in the first version and refereed (R16: correct); (b)–(d) post-referee, from
18 §4 and R16 §E, not refereed].** Let `u = u'·n` with `N_n = 1` (twin `a`; then `x_a` is the only dot of colour `c(n)` in
`u'`), `g` a central linear form on `C(u')`, `K_g` with `[d', K_g] = g` on `C(u')`, `A = ι_L K_g`, `B = ι_R K_g`, `h` the transport
row of 11 Def. 4.5 at the slot `n` (so that (★) `Φ_n = ζF_n + h d_L − d_R h`, 14 §0), `ζ = x_a − x_n`, `ω := h A + B h`
(`C_R → C_L`).
* **(a)** `ζ·(B F_n − F_n A) = (hg − gh) − (d_R ω + ω d_L)`.
* **(b)** If every colour occurs at most twice in `u`: `hg − gh = −g_a·ζ·h`, where `g_a` is the `x_a`-coefficient of `g`.
* **(c)** In the recursion (`g = f − γ_nQ_n`, `f` central on `C(u)`): `g_a = −γ_n·e`, `e` the `x_n`-coefficient of `Q_n`
  (Def. 1.2). Hence **`[h, g] = 0` holds if and only if `γ_n = 0`**.
* **(d)** Suppose `ω` is divisible by `ζ` coefficientwise and put `κ_n := −ζ^{-1}ω`. Then `d_Rκ_n + κ_nd_L = BF_n − F_nA − γ_n e·h`.
  The `C_R → C_L` block equation of §3.0 is `d_Rκ_n + κ_nd_L = BF_n − F_nA − γ_nΘ_n` with
  `Θ_n := F_nH^Y_{n,div} + H^X_{n,div}F_n`. So: if `γ_n = 0`, `κ_n` solves the block (this is the original Lemma 3.3, whose
  hypothesis `[h, g] = 0` is exactly `γ_n = 0`); if `γ_n ≠ 0`, `κ_n` solves the block **if and only if**

      (Θ)   F_n H^Y_{n,div} + H^X_{n,div} F_n = e·h    (maps C_R(n) → C_L(n) of the cube of w_{≤n}),

  an identity between the two division homotopies of the slot `n` (Rule D, Rule X′), its edge and the transport row,
  independent of `f`. **(Θ) is not proved.** (Equivalently, R16 §E: `Ξ_n := ζΘ_n + [h, Q_n] = ζ(Θ_n − e·h) = 0`; front 18
  writes it as `γ_nΘ_n = −g_ah`, 18 §4.)

*Proof.* (a) Naturality of the intertwiner move (06 Prop. 4.2, any element of the prefix algebra): `B Φ_n = Φ_n A`. Insert (★)
and use `d_L A = g − A d_L`, `B d_R = −g − d_R B` (`d_L = ι_L d'`, `d_R = −ι_R d'`) and that `ζ` commutes with `A`, `B`
(`x_a` is the only dot of colour `c(n)` in `u'`): `ζ(BF − FA) = hg − gh − (hA + Bh)d_L − d_R(hA + Bh)`. (This is 14 §5.2's
"conjugated homotopy" `ω = ζ^{-1}(𝔨h − h𝔨)`, made precise.)
(b) [post-referee; the argument of 18 §4 and Lemma 4.2, and R16 §E] Write `g = g_a x_a + s`, `s` symmetric in the dots of each
colour `≠ c(n)`. Under multiplicity ≤ 2 every term of `h` is the exchange `(a n)` with forests of exchanged pairs of colours
`≠ c(n)` hanging from it, without a crossing of two strands of one colour; it carries the strand of slot `a` to slot `n` and
that of `n` to `a`, and permutes the strands of every other colour among themselves. Dots slide along strands through
crossings of different colours and `W` ((R2)), and symmetric functions of one colour through permutations of that colour;
so `h·s = s·h` and `h·x_a = x_n·h` (first-then products: on the left the dot is read at the target of `h`, on the right at
its source), i.e. `hg − gh = g_a(x_n − x_a)h = −g_aζh`. (c) `f` is symmetric in `x_a, x_n`, so its `x_a`- and `x_n`-coefficients are equal, and `g` has no `x_n`: both equal
`γ_n e`. The `x_a`-coefficient of `Q_n` is `2e` (Def. 1.2), so `g_a = γ_ne − 2γ_ne = −γ_ne`. As `e ≠ 0`, `h ≠ 0` and `ζ` is a
non-zero-divisor (F1′), `[h,g] = γ_neζh` vanishes iff `γ_n = 0`. (d) By (a)–(c),
`ζ(d_Rκ_n + κ_nd_L) = −(d_Rω + ωd_L) = ζ(BF − FA) + g_aζh = ζ(BF − FA − γ_neh)`; cancel `ζ` (F1′). The block equation is the
`C_R → C_L` block of `[D, K_f] = f` for the `K_f` of §3.0 (`−(F_nK_{LL} + K_{RR}F_n)` with `K_{LL} = γ_nH^Y_{n,div} + A`,
`K_{RR} = γ_nH^X_{n,div} − B`). ∎

*Checks.* (a) holds exactly at every source (R16, `R16_twocell.py`, column "Lemma-3.3 identity"). (b) `[h, x_a] = −ζh` at every
source of 6 words (R16) and of the non-commuting components of `2312`, `124321`, `32142` (18, `18_hg.py`). (c) `g_a = −γ_ne` at
**all 50 twin levels** of the 106 problems of Computation 3.5 (`R16_levels.py`, `R16_logs/levels.log`): **`γ_n = 0` at 15
levels, `γ_n ≠ 0` at 35.** The first version's hypothesis `[h,g] = 0` therefore fails at 35 of the 50 levels at which the
recursion was run, and its sentence "the γ_n-part `γ_n(F H^Y_div + H^X_div F)` needs no 2-cell in any case met" was
**false**: `Θ_n ≠ 0` at half of the sources (e.g. inside `124321`, `12354321`: R16), and what makes `κ_n` work there is (Θ).
At `γ_n = 0` the residual `[h,g] − ζγ_nΘ` vanishes trivially and the lemma applies as stated; the two levels cited in the
first version, where `κ = 0` fails and `κ_n ≠ 0` is needed, are of this kind (`345234` inside sl_6 ω_3 step 1, 14 of 64
sources fail with `κ = 0`; `4321532` inside **D_5 ω_5 step 3**, 28 of 128): there the division by `ζ` is **exact**, and the
opposite sign of `κ` fails (28 sources) — negative control.

**The identity (Θ) [computed, not proved].** Exact at every source of `C_R`:
* directly (`Θ = e·h`) on 9 words — `2132`, `124321`, `32142`, `342312`, `12354321`, `34523124` (R16, `R16_logs/theta_eh.log`) and
  the three default-chain words `43523412`, `43523124`, `5645342312` (`xi_defaultchain.log`);
* in the equivalent form `Ξ = 0` on **41 words**: the 25 Y words of the test set, the 13 new words of §3.1 and the 3
  default-chain words (`R16_logs/xi_testset.log`, `xi_newwords.log`, `xi_defaultchain.log`); the opposite sign of `[h, Q_n]`
  fails at half of the sources of every word (negative control);
* by front 18 (`checks/18_zeh.py`, log `18_logs/zeh.log`, own code, 16's Rule D / Rule X′ and 11's `h`): `Z = e·h` with scalar 1
  on 13 words, 9 of them not among the 41 (`2312`, `32412`, `324123`, `213243`, `5645`, `564534`, `5645324`, `1234654`,
  `12346543`); `H^X_div` with the opposite sign or `0` fails at 16 of 16 sources (`zeh_negctrl.log`);
* indirectly, at the 35 levels with `γ_n ≠ 0` of Computation 3.5 (the recursion passes there only because (Θ) holds).

*Towards a proof* (R16 §E; 18 Prop. 4.3): `d_RΞ = Ξd_L` follows from (★), the naturality of `Φ_n`, (Div) on both sides and the
fact that `Q_n` commutes with `d_L`, `d_R`. So `Θ − e·h` is a cycle of anti-chain type `C_R → C_L`; a uniqueness or degree
argument for such cycles would prove (Θ).

**What the recursion computes: 18 Theorem 4.4** (proved in `18_gluing_mult2.md` §4.3, **not refereed**; 18 is still being
extended). With `Γ = [[ζ, h],[0, 1]] : Cone(Φ_n) → C(u)` (06 Prop. 5.2), 18 Lemma 4.2 (conjugated dots: `Γ^{-1}fΓ = f + δf·h`,
`δf = ζ^{-1}(f − f^τ)`; so `Q̃_n := Q_n + e·h` is a chain endomorphism of `C(u)`) and 18 Prop. 4.3 (`[D, R_n + diag(H^X_{n,div},
H^Y_{n,div})] = Q̃_n` **iff** (Div) on both sides and (Θ)), Theorem 4.4 states: if (i) `[D, 𝔨_n] = Q̃_n` for some `𝔨_n` and (ii) `ω`
is divisible by `ζ`, then `K_f := γ_n𝔨_n + [[−B, −ζ^{-1}ω],[0, A]]` is polynomial and `[D, K_f] = f·id` on `C(u)`. With
`𝔨_n = R_n + diag(H^X_{n,div}, H^Y_{n,div})` this `K_f` is **exactly** the `K_f` of §3.0 with `κ_n = −ζ^{-1}ω`, i.e. what
`16_dotrec.py` computes. (18 calls the existence of such a `𝔨_n` with block `C_L → C_R` equal to `R_n` the statement (Div*);
18 Prop. 3.6 allows in addition a block `c : C_R → C_L`, i.e. (Θ) only up to `d_Rc + cd_L`; this file's data have `c = 0`.) So, at a twin slot, the recursion of this file is a proof (by 18 Theorem 4.4) once (Div) on both
sides, (Θ) and the divisibility of `ω` are known at that slot; (Div) and (Θ) are computed (Rule D, Rule X′; above), the
divisibility is checked in each run and proved for a multiplicity-free prefix (`ω = 0`, 18 Prop. 4.5, not refereed).
**"106/106" (Computation 3.5) is therefore a valid computation by direct composition, but at its 35 levels with `γ_n ≠ 0` it
is evidence for (Θ), not an application of Lemma 3.3.**

**Computation 3.5** (`16_dotrec.py testset 10 --all`, log `16_logs/dotrec_testset.log`): the full, solver-free Y- and X-data
(edge + homotopy, least normalisation) of **every `N ≤ 1` problem of the test set: 106 of 106 exact** — Y: 32 + 4 (`N = 0`,
prefix multiplicity-free / with twins), 11 + 14 (`N = 1`); X: 24 + 3, 6 + 12 — the dot lemma on `C(w')` exact (checked at the
top level of the recursion, above) in all of them. These 106 problems contain **50 twin levels**, 15 with `γ_n = 0` and 35
with `γ_n ≠ 0` (R16, `levels.log`); at the latter the result rests on (Θ) (Lemma 3.3(d)). (The script's SUMMARY line
says "106 words with twins in the prefix"; it counts all 106 problems, R16 C.3.) Among them the Y stacks of D_4 ω_1 step 0 (`124321`), **D_5 ω_1 step 0** (`12354321`), **sl_6 ω_2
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
the renormalised bigons; no fitting per step). Here `e_X`, `e_Y` are the **unsigned** monomials (`16_port.normalisations` takes
the monomial of `e`), i.e. 14's `e^{(14)}`, not the signed `e` of Def. 1.2; the sign `s_X` compensates for this (R16 B.1;
18 Prop. 5.2 derives it as the sign of `α` relative to `e_X`, not refereed). Tests: `12_lib.check_all` (direct composition `d_{J'}G + Gd_J = 0`, 12's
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
3) and sl_7 ω_2 step 0: the two-stack runs were not completed (memory: > 30 GB for the 1024-vertex envelopes; RESUME NOTES);
**not tested as whole steps.** *One-stack data at these steps* (corrected after R16): the first version said "their one-stack
data are exact (`43215324`, `5432651432`)" — these are the words of the **data chains** (and `43215342` for step 2), while the
port uses 12's **default chains**, whose right stack words `43523412` (D_5 ω_5 step 2), `43523124` (step 3), `5645342312`
(sl_7 ω_2 step 0) appear in no log of the first version. The referee tested them (R16 §D.7): Rule D exact on all three
(`ruled_defaultchain.log`, negative controls detected); the full one-stack datum (recursive dot lemma, 2-cell, Rule X′) exact
for `43523124` (128 sources) and `5645342312` (512 sources; dot lemma 512/512) (`dotrec_default_*.log`); (Θ) on all three
(`xi_defaultchain.log`).
*Referee's reruns of the port* (R16 §D.6, the author's `16_port.py`, `R16_logs/port_rerun_*.log`): sl_4 ω_2 6/6 and D_4 ω_3 8/8
(all sources, `H_0`, both negative controls), sl_5 `S_9→S_8` (data chain) 64/64, D_5 ω_1 step 0 256/256 — identical to the logs.
**New negative control:** the `S_9→S_8` step with Rule X instead of Rule X′ (`XRULE=X`) fails at 12 of 64 sources
(`port_rerun_S9S8_ruleX_negctrl.log`).

### 3.6 The generator as it stands (self-contained)

*Input:* a minuscule poset, an adjacent step `J' = J ⊔ {p}`, chains (left stack word `J·p`, red `kL`; right stack word
`K'·p`, red `kR`), with `p` having at most one twin in each stack and the twin arcs having a free linker. *Output:* the
gluing component `G : S_{J'} → S_J`, solver-free:
1. For each stack word `u` (both `J·p` and `K'·p`, and recursively all prefixes `w_{≤n}` with a twin at `n`): the edge `R_u`
   (`Ψ` if no twin; 14 Def. 3.2 division with the innermost free linker otherwise), `H^Y_{u,div}` by Rule D (§3.1, with dot
   completion and attached swaps), `H^X_{u,div} = ε σ(H^Y_{u,div}) ε` (§3.2′).
2. The dot lemma `K(u', f)` on the prefix by the recursion of §3.0/§3.4 (Koszul reverse moves at slots without twin; at a
   twin slot `γ_nR_n`, `γ_nH^{Y,X}_{n,div}`, the transported `K(u'', g)` and the 2-cell `−ζ^{-1}(hA + Bh)` — justified by
   Lemma 3.3 where `γ_n = 0`, and otherwise by (Θ), which is computed, not proved; 18 Theorem 4.4).
3. `M` = least monomial of Prop. 1.4; `H^Y = M H_div − ι_L K(w', Mc_0)`, `H^X = M H^X_div + ι_R K(w', Mc_0)`.
4. `λ = e_Y m/g`, `μ = e_X m/g` (least `m` with `M_X | λ`, `M_Y | μ`); `G = (−1)^{N_X+N_Y} λ (R^X, H^X) + μ (R^Y, H^Y)` in the
   two-stack envelope (far blocks re-inserted with the Koszul sign `(−1)^{|U_far|}`, X vertex sign `(−1)^{|K|}`).
*Not covered:* a moving element with two twins on one side (`N = 2`); an arc without free linker; and (added after R16
B.2) **a slot of a prefix with two earlier twins** (`N_n ≥ 2` at a slot `n` of `w'`; `DotRec` raises an error there), even
when `N_X, N_Y ≤ 1`. This excludes `D_5 ω_5` steps 0 and 19 (which also lack a free linker) and `sl_7 ω_3` steps 1, 3, 53,
57 (R16 B.2, as listed there). None of the steps of the §3.5 table is affected. *Recount* (`checks/F16_scope.py`, log
`F16_logs/scope.log`; pure combinatorics on 12's default chains): among the steps with `N_X, N_Y ≤ 1` these six are the only
excluded ones in sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_4 ω_3, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5, sl_7 ω_2, sl_7 ω_3, D_6 ω_1; the
steps with `N_X` or `N_Y ≥ 2` (not covered for the first reason) are 2 in sl_6 ω_3, 2 in D_5 ω_5, 8 in sl_7 ω_3.

## 4. Higher components: the coherent-dots reading (Task D)

*The reading to test.* First order = the null-homotopies of the dots (`G_p` factors through `Kos(x_p)`, §1), second order =
homotopies between `H_pH_q` and `−H_qH_p` (corrected by edges), and so on — an action of the dots up to coherent homotopy.
For **comparable** movers `q > p` only one path `S_k → S_l → S_m` exists (`q` must leave first), so the second-order
component is a null-homotopy of the single composite `G_qG_p`; the "commutator" form applies only to **incomparable**
squares, where both paths exist and the Massey equation is `[d, g] = −(G_qG_p + G_pG_q)`.

**Classification of the stored higher components** (`checks/16_higher.py`, pure python on the JSON term records; logs
`16_logs/higher_<brane>.log`; per term: the region change of each mover (`A`, `B`, `C`) and the set of other elements
moving or exchanged, classified X / Y / mixed / none) [computed]:
* *A single mover crossing both red strands* (`A → C`) occurs in every **root** higher component of every brane (108
  components; e.g. sl_4 ω_2 `S_2→S_0`: patterns `(p1: A→C, p3: A→B)` 5 terms, `(p1: B→C, p3: A→C)` 5 terms), and never at
  first order (§2: no `G_AC`). (Corrected after R16 B.5: the first version said "in every higher component"; it does not
  occur in the 3 non-root order-2 components of sl_5 ω_2, `8→5` (dump), `4→1`, `8→4` (canonical), `higher_A4_w2*.log`.) In the Koszul picture such a term is the composite `R^X_p R^Y_p` of the two edges of one mover — the "edge
  correction" of the reading; its coefficients are smaller than the products of the first-order normalisations (sl_4
  `(i)₂`: `t_23` against `λ_{p3}λ_{p1}μ_{p1} = u_2 r_2²t_21t_23`), so the second order is a *renormalised* (divided)
  product, as `R = Ψ/ζ'` is at first order.
* Terms moving elements of **both** blocks (besides the movers) occur at order 2–4 in D_4 (32 at order 2), sl_5 ω_2
  (74–88 at order 2, 38–42 at order 3), D_5 ω_1 (304, 220, 48); none in sl_4 ω_2.
* **The non-root components.** *Only order 2 is meaningful* (R14_15 §(c): at order 4 the components depend on choices in
  non-unique lower components); the order-2 ones are forced (Xin5 kernel 0, non-zero right-hand side). sl_5 ω_2: `8→5`
  (dump), `4→1`, `8→4` (canonical), 6 terms each: **every term (18 of 18)** has one and the same *shape* — the exchange of
  exactly one twin pair (`(p3,p6)` or `(p1,p4)`) with **both** of its linkers (`p4, p5` resp. `p2, p3`) moving up, and no
  other element moving except the movers. (The first version added "which only change region (`B`, passive)"; the motif
  test does not examine the movers, and the logs show mover regions `AA`, `AB`, `BB`, `BC` in these components, R16 B.5.) sl_6 ω_2 (brane finished after 15;
  log `16_logs/higher_motif_order2.log`): `12→7` (24/24), `7→3` (24/24), `9→4` (48/48) consist of the motif; **`4→1` and
  `13→9` do not**: 40 of 108 resp. 114 terms are the motif, 20 more the motif with an attached swap of the interlaced pair
  (`(p5,p8)` resp. `(p1,p4)`), the other 48 resp. 54 are double exchanges of the interlaced chain in which a linker of the
  gauged pair is itself exchanged — not classified. (The order-4 sl_5 components `7→0`, `9→4`, `6→0`, `9→2` also consist of
  the motif, 19/19 terms, but are not invariants.) This is the shape (support class: which pair is exchanged, which
  elements move) of the homotopy between the two division edges with the two different free linkers (14 §3.3:
  `R_{z} − R_{z'} = d_Lκ − κd_R`, `κ = ±r·[hand-over of the pair, both linkers raised]`; the gauge between 10's `Xin5` and
  `Xout5`). [computed, **shapes only**: 6 of the 8 order-2 non-root components entirely, 2 partly; `16_higher.py --motif`,
  logs `16_logs/higher_motif*.log`; the motif counts were reproduced by the referee from the logs (R16 B.5); **coefficients
  were not compared**, and no prediction of a coefficient was tested.] *Negative control:* the same test on the root higher
  components of the two sl_5 branes: 533 of 1983 and 524 of 2020 terms (≈ 26%) have the motif, none of the 36 components
  consists of it alone. (`16_higher.py --motif` labels these root components "non-root" in its output; cosmetic, R16 C.3.)

**Verdict** [revised after R16 B.5: the first version claimed more than the data show]. The data do **not** contradict the
coherent-dots reading, and they suggest two refinements, both at the level of **shapes**: (1) in 6 of the 8 order-2 non-root
components every term has the shape of the *linker gauge homotopy of a mover's edge* (in the other 2, sl_6 ω_2 `4→1`, `13→9`,
an interlaced chain, about half of the terms), which would fit the picture that the two paths of the square use different
chains, hence different normal-form representatives of the same edge, and that the second-order component is the homotopy
between them. **This is not established**: the test compares supports only (and 26 % of the terms of root components have the
same shape), so the statements "the second-order component is the homotopy between them" and "this explains why they depend
on the chains (15 §5.1) and why the higher components are not unique" are **conjectural readings**, not results. (2) For
comparable movers the second-order component is a null-homotopy of one composite; in the root components it contains
`A→C` terms (one mover crossing both red strands), whose shape is that of the composite of the two edges of the lower mover,
with coefficients smaller than the product of the first-order normalisations (one instance compared, sl_4 `(i)₂`).
**Not done:** an explicit formula recovering the second-order components from the first-order one-stack data (no candidate
was tested by direct composition); so the reading remains a heuristic with no quantitative prediction tested. "Consistent
with all stored data" carries little weight for this reason.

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

**Proved (in this file).** (Refereed in R16 unless marked post-referee.)
* §1 the splitting `H^Y = μH_div − 1⊗K` (Div)+(Dot) ⇒ Y-datum (immediate); for `N = 0` the full datum (`R = Ψ`, `H_div = 0`,
  Koszul dot part) for multiplicity-free prefixes (product rule, 09 Prop. 8.2) and the recursion through slots with `N_n = 0`
  (`κ = 0` by naturality of `X_n = Φ_n`, 06 Prop. 4.2), with the centrality of `g` now justified (§3.0; post-referee wording).
* Lemma 3.3 (a): the identity `ζ(BF_n − F_nA) = (hg − gh) − (d_Rω + ωd_L)`, given (★).
* *Post-referee* (not refereed; from 18 §4 and R16 §E): Lemma 3.3 (b) `hg − gh = −g_aζh` (multiplicity ≤ 2), (c) `g_a = −γ_ne`,
  so `[h, g] = 0 ⟺ γ_n = 0`, and (d): `κ_n = −ζ^{-1}ω` solves the block of §3.0 when `γ_n = 0`, and when `γ_n ≠ 0` iff (Θ).
  Consequently the recursion of §3.0 is **proved** through slots with `N_n = 0`, and through twin slots with `γ_n = 0`
  given the exact divisibility of `ω` by `ζ` (checked in every run). Through twin slots with `γ_n ≠ 0` it is a proof **only
  given** (Div) on both sides (computed: Rule D, Rule X′) and (Θ) (computed, not proved) at that slot — this is 18 Theorem 4.4
  (proved there, not refereed).
* §3.2′ (c) is formal given (a), (b) and Rule D.

**Computed (exact arithmetic over ℚ[r,t,u]; scripts named in each section; negative controls in every test).**
* Task B: 83 stored first-order components split exactly as `λR^X + μR^Y + λH^X + μH^Y` (no `A→C`, mixed or diagonal
  terms, in 64 571 classified klrw terms; tensor structure with Koszul sign); 166 one-stack data (Y and X) satisfy their
  equations on the 06_lib cube; test set stored (`16_data/`). Recounted independently from the JSON by the referee.
* Task A: `R` unique up to homotopy and scalar, `H^{Y,X}` unique up to homotopy (`H^1(End) = 0`), the class of `RF`
  one-dimensional — 10 words (`16_logs/dims.log`); **Prop. 1.4 (dot-lemma criterion, over `ℚ[r,t,u]`): 160/160 distinct tests
  on 9 words** (27 of them decided by degree alone); **the referee's own solver: 143/143 on 5 new prefixes** (E_6, D_6 ω_6,
  sl_8 ω_3, sl_9 ω_2; 20 decided by degree).
* Task C: **Rule D** (`H_div` on `C_L`, one twin, with dot completion and attached swaps; text repaired after R16):
  **25/25** one-twin Y words, 19 not used for fitting (incl. D_5 ω_1 step 0, D_5 ω_5 step 3, sl_6 ω_2 step 0, sl_7 ω_2 step 0,
  sl_6 ω_3 steps 1, 2); **referee's tests: 13/13 new words** (E_6 ω_1, E_6 ω_6, D_6 ω_6, D_7 ω_1, sl_8 ω_3, sl_9 ω_2) and the 3
  default-chain words of the failing steps; two independent implementations from the text (the referee's; a fresh reader's,
  F16) equal `16_rules.py` term by term at every source of the 25 (+ 13) words. **σ:** `σ(d) = εdε` and the division edge is
  σ-self-dual on 40/40 one-twin words (referee: 38/38 incl. the 13 new words, and the closed form
  `ε(I) = (−1)^{Σ_{i∈I}(m−i+N_i)}`, proved by hand for the `δ₀` terms only); **Rule X′ = σ(Rule D): 40/40** (referee 38/38;
  Rule X proper: 11/18, fails on interlaced X words); Rules D and X′ also on 46 new one-twin words of D_6 ω_1, sl_7 ω_3,
  sl_8 ω_2 (no data). **(Θ) `F H^Y_div + H^X_div F = e·h`:** exact at every source of `C_R` on 41 words (R16; directly on 9) and
  on 13 words of 18 (9 further). Full solver-free data (recursive dot lemma with the 2-cell `−ζ^{-1}ω`): **106/106** `N ≤ 1`
  problems of the test set (50 twin levels; at the 35 with `γ_n ≠ 0` this is evidence for (Θ), not a use of Lemma 3.3); full
  datum also on the default-chain words `43523124`, `5645342312` (referee). Port to two-stack envelopes: every step tested
  passes `check_all` and H_0 (§3.5 table: 6 + 12 + 1 + 8 + 8 + 10 + 20 steps at all sources, 1 sampled; incl. the failing steps
  1–4 of 12 §7; 4 cases rerun identically by the referee, plus the new negative control Rule X ⇒ fails).
* Task D (shapes only, coefficients not compared): of the 8 order-2 non-root components (sl_5 ω_2: 3, sl_6 ω_2: 5), 6 consist
  entirely of terms of the shape of the linker-gauge homotopy of one mover's edge, 2 (sl_6 ω_2 `4→1`, `13→9`) only partly
  (negative control: ≈ 26% of the terms of root components). `A→C` terms occur in every root higher component (108), in none
  of the 3 non-root order-2 components of sl_5 ω_2.

**Conjectured.** Rule D (+ completion) and Rule X′ for every one-twin step of a minuscule cup brane; Prop. 1.4 for every stack
word; the σ-self-duality of the division edge; **the identity (Θ) at every one-twin slot** (with Rule D, Rule X′ this is
18's (Div*)); the exact divisibility of `ω = hA + Bh` by `ζ` at every twin slot; the closed form of `ε`.

**Fitted on few instances (marked).** D1–D4 read off from 2 words (`2132`, `12432`); the completion sign from 2 (`321432`,
`342312`); the outer-member sign of the attached swaps chosen among 4 variants on 2 words (`34523124`, `34523412`) — it is
15's rule A sign; the relative sign `s_X = (−1)^{N_X+N_Y}` read off from sl_4 ω_2 and then applied without search. All
other words of §3.1–3.5 were not used for fitting.

**Failed / open (smallest cases).**
1. **Two twins (`N = 2`)**: no rule. The true edge exists (test set: sl_6 ω_3 step 0, `345234123`; D_5 ω_5 step 1 piece,
   `435234123`) and contains all permutations of the three colour-`c` strands (64 hand-overs with the consecutive twin, 64 with
   the non-consecutive one, 64 three-cycles, 80 double exchanges, 256 bare moves; these add up to the 528 terms); moreover
   **the stored representative** `G_BC/μ₀` is not polynomial there (144 of 528 coefficients not divisible by `μ₀`; at
   `435234123`: 15 of 66; reproduced by the referee, `R16_mu0div.py`, `R16_logs/mu0div.log`; the non-divisible terms lack
   exactly the colour-4 part of `μ₀` — `r_4²t_43t_45` (64 terms), `r_4t_45` (48), `r_4t_43` (32) — are dot-free and spread over
   source sizes 1–7). *Interpretation, corrected after R16 B.5:* this is a statement about N's representative of the edge, not
   about its homotopy class — a homotopic representative `G_BC + d_Lκ − κd_R` might be divisible (14's structured ansatz found
   none; the complete-ansatz run timed out). So it is **consistent with**, but does not explain, 14's failure in ansätze with
   bare coefficient 1 (the first version said "the normalisation enters the edge itself, which explains 14's failure"). Front 17
   (in progress, not refereed) finds that for `N ≥ 2` the bare coefficient must lie in a monomial ideal (`(r_2²t_21t_23,
   r_4²t_43t_45)` at `345234123`). Smallest case: `345234123` (sl_6 ω_3 step 0, right stack). The stored two-twin edge is
   nevertheless **σ-self-dual** (`ε σ(R̃) ε = R̃` at 256/256 sources of `345234123`; first a scratch check without log, now
   confirmed with a log by the referee: `R16_twotwin_sigma.py`, `twotwin_sigma.log`, also `R̃` anti-chain at 256/256; without `ε`
   140 sources differ), so also for `N = 2` the X side would reduce to the Y side by σ. (At the D_5 ω_5 piece the test is
   meaningless — σ maps the piece to its complement — and is not claimed.)
2. **No free linker** (D_5 ω_5 step 0, `4352341235`): not in the test set (N does not exist there, 15 §2); untouched here
   (front 17, in progress).
2′. **Prefix slots with two earlier twins** (`D_5 ω_5` steps 0, 19; `sl_7 ω_3` steps 1, 3, 53, 57; §3.6): not covered by the
   recursion of §3.0 (added after R16).
2″. **The identity (Θ)** at a twin slot with `γ_n ≠ 0` (Lemma 3.3(d)): computed on 50 words, not proved; with it the
   recursion is a proof (18 Theorem 4.4). Partial result: `Θ − e·h` is a cycle (R16 §E).
3. Rule X proper fails for interlaced pairs on `C_R` (superseded by Rule X′, so not a gap of the generator).
4. The higher components: no explicit formula from first-order data (§4).
5. Proofs: Rule D, the σ-self-duality, (Θ) and the dot-lemma criterion are computed only. (Front 18, not refereed, proves the
   edge by exact division for every (M2) one-twin word with a free linker, 18 Theorem 2.8, and the "if" half of Prop. 1.4 for
   multiplicity-free prefixes, 18 Prop. 4.1; the second division of (Div) is open there.)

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
| *after R16 (fixer):* `F16_a2order.py` | whether a child of (A1)/(A2) is reached along two orders of attachment (never, 25 + 13 words); logs `F16_logs/a2order_*.log` |
| `F16_fresh_api.py`, `F16_ruled.py`, `F16_fresh_cmp.py` | primitives for a reimplementation of Rule D from the text; that reimplementation (written by a separate reader from §3.1 only); term-by-term comparison with `16_rules.py` and the equation check; logs `F16_logs/fresh_*.log` |
| `F16_scope.py` | the steps excluded from the generator's scope (§3.6), pure combinatorics; log `F16_logs/scope.log` |
| *referee's scripts* `R16_*.py` | independent implementations and tests (R16 §D); logs `R16_logs/` |
