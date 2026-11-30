# 25 — Self-duality of the cup's resolution (Conjecture 24.22)

## RESUME NOTES (keep at the top; saved after every finished result)

* 2026-11-30 02:26, start. Read: README_FOR_PROVERS, STATUS, 24 (§0, §3.1, §§6–8 in full), PROOFS.md §§1–2.2,
  22 (How to run, §§0–1, §3), 22_load.py docstring, 24_selfdual.py and its log.
* Plan. Part 1 (evidence): `checks/25_dual.py` — load a brane file (22-brane-v1), apply the flip anti-involution `⋆`
  to every entry, transpose, and test at chosen states whether the dual complex is exact except at the top, with top
  homology `≅ L` (Singular over `κ[x_s]` as in 24_selfdual, and a cheap certificate by the dots-to-zero complex,
  §1.2 below). Part 2 (proof): the homological route (b) — reduce `RHom_{T̃}(L, T̃)` to `RHom_{T^+}(L, T^+)` (KIHRT's
  Serre functor) by a vanishing `RHom_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand outside the red
  strands, which follows from an induction/coinduction lemma (`T̃e_{(i|·)} ≅ CoInd_R`, proved from the basis theorem).
* Literature reader (subagent) launched 02:30 for: KIHRT Serre functor / finite global dimension statements, global
  dimension of `T̃`, stratifying ideals.

* 02:55 Coordinator: R24b (referee of 24 §§6–8) has a proved fibre criterion (R24b §2.3, Lemma R1) and code
  `checks/R24b_sdfiber.py` (run on the minimal/Koszul complexes of 23, not on the branes); Lemma 24.21 needs finiteness of
  the resolution as a hypothesis. Literature readers' reports (02:45, 03:05) in §L below. `25_dual.py` = R24b's fibre
  criterion adapted to the 22-brane format (functions copied, attributed).

* 03:35 DONE so far. (a) sl_4 ω_2 whole brane, all 180 states, parameters 1 (mod p) and random parameters (over ℚ):
  (P1), (P2) confirmed exactly (`25_logs/dual_A3_w2_all_one.log`, `dual_A3_w2_all_rand1_QQ.log`). (b) Negative control
  (brane without the top envelope): dual non-acyclic at 8 non-cup states — (P3) confirmed. (c) Single envelopes of sl_4:
  (P4) confirmed at all 180 states for all 6 envelopes, internal shift −4 = −N (`25_envcompare.py`); chain level:
  `τ⋆(x) = ±(partner entry)` for all 200 envelope entries, signs = a vertex gauge (`25_logs/envchain_A3_w2.log`);
  gluing entries: 226 of 257 map to scalar multiples of brane entries. (d) PROOF FOUND (route (b)): Lemma 25.2
  (`Ae_{(i|·)} ≅ Hom_B(e_{(·|i)}A, B)`, from the basis theorem + Bruhat support lemma 25.1), Cor. 25.3, Lemma 25.4
  (homological epimorphism ⇒ stratifying ideal), Prop. 25.5 (pd L < ∞: Webster 1611.06541 Lemma 2.34 + Brundan
  2305.05122 Lemma 11.2 `logs` + KIHRT Prop. 8.3), Theorem 25.6 (SD for every minuscule pair). Checks of Lemma 25.2's
  ingredients: `25_indcoind.py` (logs `25_logs/indcoind_*.log`; 0 failures; D_4 run killed at 3 GB — rerun later).
  Batch `25_batch1.sh` (D_4 ω_1, D_4 ω_3, sl_5 ω_2 samples) running since 03:03. NEXT: write §2 (proof) in full, then
  §1 tables, then larger branes (sl_6 ω_2, D_5 ω_1, sl_6 ω_3 at cup states).

* 04:20 Proof written in full (§2), repaired after an internal pre-referee read (Opus sub-agent; report in the session
  scratchpad `preref25.md`: no fatal error; G1 shift/normalisation of `L^⊛`, G2 cite the Tor proof of Lemma 24.21 and
  relabel the palindromic remark, G3 length 2N, G4 sign of the Serre shift — all applied). §1 written (tables), §3, §L.
  24 now has Lemma 24.23 (= Prop. 25.5). Batch 1 done (D_4 ω_1, D_4 ω_3, sl_5 ω_2: as predicted). Batch 2 running
  (`25_batch2.sh`: envchain D_4 ω_1, sl_5 ω_2; D_5 ω_1 and sl_6 ω_2 at one cup state, dual only; indcoind D_4).
  If resumed: fill the placeholder RESULTS_BIG in §1 from the D_5 ω_1 / sl_6 ω_2 logs; then hand back.
* 04:55 Chain-level envelope duality done for sl_5 ω_2 (all 2056 entries) and D_4 ω_1 (matched part); §1.4 filled. The
  D_5 ω_1 cup run of batch 2 was killed at 6 GB (klrw product caches; `25_dual.py` now clears them inside the fibre
  loop); rerun queued as `25_batch3.sh` after the sl_6 ω_2 run (`dual_A5_w2_cup1_dual.log`). sl_6 ω_3 not attempted
  (estimated millions of klrw products per state).

**PREDICTIONS (recorded before the first run of `25_dual.py`, whose log starts 02:57:55; the label "03:10" first written here was a wrong guess of the clock, corrected at 03:50).**
* (P1) For every brane file (sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3), at parameters 1 and at a
  random non-zero rational specialisation of `r, t, u`: the `⋆`-dual of the brane has acyclic dots-to-zero fibre at
  every state `s` that is not a cup state (in particular at every state with a black strand left of `W_L` or right of
  `W_R` — this part is *forced* by Lemma 25.3 below, given that the brane resolves `L`); at each cup state `W_L w W_R`
  the fibre homology is `binom(N, k)` in fibre-homological degree `k`, internal degree `d_0 + 2k`, with
  `d_0 = −2N` when the brane's projective at `(J = ∅, U = ∅)` is placed in degree 0. I.e.
  `RHom_{T̃}(L, T̃) ≅ (L⟨−2N⟩)^⋆[−2N]`.
* (P2) The original brane passes the same test with `d_0 = 0` (control of the machinery).
* (P3) Negative controls: the dual of the truncated brane (envelope of `J = P` removed) and the dual of the single
  envelope `S_∅` are **not** resolutions of `L` (some non-cup fibre is not acyclic, or the cup pattern fails).
* (P4) Single envelopes: `D(S_J)` has fibre homology only in fibre-degrees `≤ N` (i.e. `Ext^i(Δ_J, T̃) = 0` for
  `i ≠ N`), and at every state `s` its graded fibre homology equals that of the *original* envelope `S_{J'}`,
  `J' := w_0J` (the order ideal of the weight `w_0 μ_J`), at the mirrored state `τ(s)`, up to one overall internal
  shift: `D(S_J) ≅ τ(S_{J'})` up to shift.

**Labels.** [lit] theorem in the literature (citation, hypotheses checked); [proved] full argument here; [computed]
(field / prime, which states); [expected]; [open].

## 0. Results in brief

* **Theorem 25.6 (self-duality) [proved here, from cited theorems].** For every simply-laced `g` and every minuscule `ω`
  — `Λ⁴ℂ⁸`, the half-spin representations, `E_6`, `E_7` included — and a field `κ` of characteristic 0:
  `Ext^i_{T̃}(L, T̃) = 0` for `i ≠ 2N`, and `R := Ext^{2N}_{T̃}(L, T̃) ≅ D(L)` up to an internal shift, as right modules
  (`D = Hom_κ(−, κ)`). Equivalently: `Hom_{T̃}(P_•, T̃)^⋆` is again a (minimal) projective resolution of `L^⊛ ≅ L` up to
  shift, placed in homological degrees `0, …, 2N`; with `L` in degree 0 of Webster's positive normalisation,
  `D(R) ≅ L⟨2N⟩`. This is Conjecture 24.22, for all minuscule pairs (finiteness of the resolution: Prop. 25.5 = 24
  Lemma 24.23).
  * *Inputs from the literature:* KIHRT's Serre functor for the cyclotomic algebra `T^+ = T^{(ω,ω*)}`
    (1309.3796 Thm. 8.11 + Prop. `fin-dim`), the homological embedding `T̃ → T^+` (24 Thm. 24.4: Webster 1611.06541 +
    Brundan 2305.05122 Lemma 7.2), the basis theorem, and for finiteness Brundan's Lemmas 11.1–11.2 (as in 24
    Lemma 24.23).
  * *New here:* **Lemma 25.2** — for every KLRW algebra and every colour `i`, induction with a new strand at the far
    left equals coinduction with the new strand at the far right (an isomorphism of left modules
    `T̃e_{(i|·)} ≅ Hom_B(e_{(·|i)}T̃, B)`), proved from the basis theorem and a Bruhat-support lemma; hence
    `RHom_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand left of `W_L` (Cor. 25.3). With the stratifying
    property of `Γ_+` (Lemma 25.4) this gives `RHom_{T̃}(L, T̃) ≅ RHom_{T^+}(L, T^+)`, and KIHRT computes the right side.
* **Corollary 25.7 (linearity at every type) [proved, from Thm. 25.6 and 24 Prop. 24.19, the Tor argument of Lemma
  24.21, Thm. 24.2, Prop. 24.6].** For every minuscule pair, over a field of characteristic 0, the minimal graded projective resolution of
  the cup over `T̃` (Webster's positive normalisation) is linear at **every** type: `P_T⟨j⟩` occurs in `P_h` only for
  `j = h`. It uses only the abstract module `L` — **not** that the brane resolves `L`.
* **Evidence (Part 1, §1) [computed].** The `⋆`-dual of the whole brane is a resolution of `L⟨−2N⟩` at every state
  tested: sl_4 ω_2 all 180 states (parameters 1 mod p, and random parameters over ℚ), and the samples of §1.2; negative
  controls detected. Single envelopes: `D(S_J) ≅ τ(S_{w_0J})` — the dual of the envelope of `J` is the mirror of the
  envelope of the dual weight `w_0J` — at the level of fibre homology at all 180 states of sl_4 ω_2 (all 6 envelopes)
  and **as complexes** (every envelope entry maps to ± an envelope entry, signs a vertex gauge); the dual gluing maps
  agree with the brane's up to scalars at 226 of 257 components in sl_4 ω_2 (2974 of 3342 in sl_5 ω_2); the others
  differ (not analysed further; both complexes resolve `L`).

## 1. Evidence (Part 1): the dual of every brane, of single envelopes, and of the gluing maps

### 1.1 Method [proved criterion; computed]

`checks/25_dual.py` reads a brane file (format `22-brane-v1`) and dualises the complex **as it is**: every entry `x`
(right multiplication `P_a → P_b`) is replaced by `⋆(x)` (flip anti-involution: braid word reversed, dots carried to the
other end), arrows are reversed and the homological degree becomes `H − h` (`H = 2N` for the whole brane). Exactness is
tested by the **fibre criterion** of the referee R24b (R24b §2.3, Lemma R1, proved there; functions copied from
`R24b_sdfiber.py`, input changed to the brane files): at a state `s`, `e_sQ` is a bounded complex of free modules over
the polynomial ring of the dots at `s`; its fibre `F_s` (all dots `:= 0`) is a finite complex of vector spaces
(basis: dot-free klrw braids `s → s_a`). (a) `H(F_s) = 0` iff `e_sQ` is exact; (b)+(c) if `H(e_sQ)` is finite-dimensional
and `H(F_s)` is `binom(N, k)` in fibre degree `k` and internal degree `d_0 + 2k`, then `e_sQ` is exact in degrees `≥ 1`
with `H_0 = κ⟨d_0⟩`. For the dual, (b) needs `H(Q)` finite-dimensional, which holds if the brane resolves `L`; the same
test on the original brane is the control (and, run at *all* states, a proof that the brane resolves `L`). Ranks mod
`p = 2^31 − 1` (a mod-`p` rank is at most the rational one, so "acyclic" and the cup pattern mod `p` imply the same over
ℚ, by the Euler characteristic in each internal degree), or over ℚ (`--field QQ`). Parameters `r, t, u` := 1, or random
non-zero integers in `[−9, 9]` (`--params rand:SEED`). Controls per state: `d² = 0` on the fibre; dropping the top map
must create homology.

### 1.2 Whole branes [computed; logs `checks/25_logs/dual_<tag>.log`, data `checks/25_data/dual_<tag>.json`]

Prediction (P1)/(P2) recorded before the first run (RESUME NOTES). "cup" = every cup state `W_L w W_R` (`w` a linear
extension of the minuscule poset); at each, both complexes gave exactly the predicted `Λ^•(κ^N)` pattern, internal
degrees `0, 2, …, 2N` (original) and `−2N, …, −2, 0` (dual), i.e. `H_0 = L⟨−2N⟩^{(⋆)}` at the cup states.

| case (brane file) | `N` | states tested | parameters / field | original: acyclic / cup | dual: acyclic / cup | time |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (`brane_A3_w2`) | 4 | **all 180** | 1 / GF(p) | 178 / 2 | 178 / 2 | 98 s |
| sl_4 ω_2 | 4 | **all 180** | random (seed 1) / ℚ | 178 / 2 | 178 / 2 | 102 s |
| D_4 ω_1 (`brane_D4_w1_r2`) | 6 | 2 cup + 12 random + 6 between (of 5040) | 1 / GF(p) | 18 / 2 | 18 / 2 | 626 s |
| D_4 ω_1 | 6 | 2 cup | random (seed 2) / GF(p) | – / 2 | – / 2 | 56 s |
| D_4 ω_3 (`brane_D4_w3_r2`) | 6 | 2 cup + 12 + 6 (of 5040) | 1 / GF(p) | 18 / 2 | 18 / 2 | 545 s |
| sl_5 ω_2 (`brane_A4_w2_canon_r2`) | 6 | 5 cup + 12 + 6 (of 5040) | 1 / GF(p) | 18 / 5 | 18 / 5 | 790 s |
| sl_5 ω_2 | 6 | 5 cup | random (seed 3) / GF(p) | – / 5 | – / 5 | |
| D_5 ω_1 (`brane_D5_w1`) | 8 | 1 cup state, dual only | 1 / GF(p) | – | first run killed at 6 GB (klrw caches); rerun `25_batch3.sh` → `dual_D5_w1_cup1_dual_rerun.log`, **running at hand-back** | |
| sl_6 ω_2 (`brane_A5_w2`) | 8 | 1 cup state, dual only | 1 / GF(p) | – | `dual_A5_w2_cup1_dual.log`, **running at hand-back** | |
| sl_6 ω_3 (`brane_A5_w3`) | 9 | not run (estimated millions of klrw products per state) | | | | |

*Which states are covered.* sl_4 ω_2: all 180 states — so, by Lemma R1 applied at every state, the brane **is** a
resolution of `L` and its `⋆`-dual **is** a resolution of `L⟨−8⟩`: (SD) for the sl_4 brane is a complete finite
computation (mod p, and over ℚ at random parameters), independently of Theorem 25.6. For D_4 ω_1, D_4 ω_3, sl_5 ω_2 the
states listed (random states with seeds 1, 2, 3; "between" = all black strands between the red strands) — together with
R24b's 98 / 37 states on the minimal complexes of 23 — are evidence; the full statement is Theorem 25.6. Every random
state with a black strand outside `[W_L, W_R]` is acyclic for the dual, as Cor. 25.3 forces.

### 1.3 Negative controls [computed]

* Brane without the top envelope (`J = P`; `--sub drop:5`, sl_4 ω_2, all 180 states): the original has 2 extra
  non-acyclic states (`2 1 3 2 W2 W2`, `2 3 1 2 W2 W2`: the missing envelope's `Δ`), the dual has **8 non-acyclic
  non-cup states** — not a resolution of `L`; (P3) confirmed. (`--sub upto:3` is the same subcomplex for sl_4, same result.)
* Single envelope `S_∅` (`--sub env:0`): its dual is not a resolution of `L` (§1.4: it is `τ(Δ_P)`).
* Per state: dropping the top map creates homology at every state tested (all runs); `--neg` (one entry doubled) is
  available and is detected by the `d²` check (R24b's runs of the same functions).

### 1.4 Single envelopes and gluing maps [computed]

**Fibre level** (`25_envcompare.py`, sl_4 ω_2, all 6 envelopes × all 180 states, data `25_data/dual_A3_w2_env<k>_one.json`):
for every `J` and every state `s`, the graded fibre homology of `D(S_J)` at `s` equals that of the *original* envelope
`S_{J'}`, `J' = w_0J`, at the mirrored state `τ(s)`, with one internal shift `−4 = −N` throughout (1080 of 1080
comparisons; non-zero homology at 2 / 8 / 8 / 8 / 18 / 10 states). The pairing is `∅ ↔ P`, `{p1} ↔ {p1,p2,p3}`, and the
two ideals of size 2 are self-dual. The dual homology sits in fibre degrees `≤ N`, as it must (Remark 2.8.2: concentration
in one degree is automatic for a resolution of length `N`).

**Chain level** (`25_envchain.py`, log `25_logs/envchain_<case>.log`): vertices are matched by `a ↦ a′` = the vertex of
`S_{w_0J}` with state `τ(s_a)` (a bijection reversing the cube degree, `|U| + |U′| = N`), and every entry is compared.
* sl_4 ω_2: **all 200 envelope entries** satisfy `τ⋆(x_{ab}) = ±x_{b′a′}` (116 signs `−1`, 84 `+1`), and the signs are a
  vertex gauge (no inconsistent edge): **`D(S_J) ≅ τ(S_{w_0J})` as complexes**, for all six envelopes.
* sl_5 ω_2 (`brane_A4_w2_canon_r2`): vertex matching defined at all 640 vertices; **all 2056 envelope entries** are
  `±` their partners (1172 signs `−1`), signs a vertex gauge: `D(S_J) ≅ τ(S_{w_0J})` as complexes for all 10 envelopes.
  Gluing entries: 2974 scalar multiples of the partner entry, 186 different, 182 without partner.
* D_4 ω_1 (`brane_D4_w1_r2`): the matching by **exact** state is defined at 320 of 512 vertices; at the others `τ(s_a)`
  differs from a state of `S_{w_0J}` by reordering neighbouring black strands of non-adjacent colours (checked for all
  192: they match after such reorderings; the chains of `J` and of `θ(P∖J)` order the incomparable `p3, p4`
  differently) — isomorphic idempotents through invertible crossings (`ψ² = 1`); these entries were not compared. On the matched part all 784 envelope entries are `±` their partners, signs a
  vertex gauge; gluing entries (matched part): 924 scalar multiples, 58 different, 52 without partner.
* Gluing maps: for sl_4 ω_2, of the 257 gluing entries, `τ⋆(x)` is a scalar multiple of the brane's entry between the
  matched vertices at 226, differs at 10, and has no partner entry at 21. So `τ^{-1}D(brane)` is a twisted complex on the
  same envelopes, in the brane's order, which agrees with the brane on most gluing components and differs on the others
  (not analysed; both resolve `L`, §1.2; where 20 Prop. 7.1's uniqueness applies they are gauge-equivalent). Answer to the question "is the dual of the gluing map again a gluing
  map": yes up to homotopy — `τ⋆` maps the first-order gluing class `S_J → S_{J−p}` to a gluing class
  `S_{w_0(J−p)} → S_{w_0J}` of the brane (Prop. 25.8 and Remark 2.8.3); literally equal at most components.

## 2. The proof (Part 2)

### 2.0 Setting and conventions

* `κ` a field; for Cor. 25.7 `char κ = 0`. `A := T̃ := T̃^{(ω,ω^*)}_ν` (Webster's KLRW algebra, red strands `W_L`
  labelled `ω`, `W_R` labelled `ω^* = −w_0ω`, black strands of total weight `ν = ω + ω^*`). The project's algebra at
  non-zero parameters is isomorphic to it by an explicit rescaling (21 Remark 1.2; 24 §1.1). Grading: Webster's = the
  project's `q`-grading. Number of strands `n = N + 2`, where `N := ht(ν) = 2⟨ρ^∨, ω⟩ = dim G/P_ω` is the number of
  black strands (24 §8; e.g. 4 for sl_4 ω_2, 6 for D_4 ω_1, 9 for sl_6 ω_3).
* Products `ab` = first `a`, then `b`; `e(s)Ae(s')` = diagrams from `s` to `s'`; left modules; `Ae` is projective.
* For a colour `i`: `e^i_L := Σ_{t'} e(i·t')` (leftmost strand black of colour `i`), `e^i_R := Σ_{t'} e(t'·i)`.
  `e_+ := Σ_i e^i_L` (= sum of `e(s)` over the states whose leftmost strand is black, i.e. with a black strand left of
  `W_L`), `e_- := Σ_i e^i_R`. `Γ_± := Ae_±A`, `T^± := A/Γ_±`. `T^+` is KIHRT's cyclotomic algebra `T^{(ω,ω*)}`: KIHRT
  Def. 4.3 calls a black strand *violating* if it is the leftmost strand at some horizontal slice, and `T^λ := T̃/K`, `K`
  the ideal generated by violated diagrams; such a diagram factors through `e_+`, so `K = Γ_+`.
* `L` = the cup: the unique simple module killed by `Γ_+ + Γ_-` (24 Prop. 24.1), finite-dimensional, supported on the
  states `W_L w W_R`. In particular `e_+L = 0 = e_-L`.
* `⋆` = the flip anti-involution (reflection in a horizontal line; 24 §3.1; it fixes every `e(s)`, preserves the
  grading, and maps `Γ_±` to itself). `D(M) := Hom_κ(M, κ)` (graded dual; a right module if `M` is a left module);
  `M^⊛ := D(M)` made a left module through `⋆`. For a right module `R`, `R^⋆` is the left module with `a·r := r⋆(a)`.
* **Basis theorem (F1)** for two non-crossing red strands: 01 Theorem A.5 with Remark A.5′ (any number of red strands;
  post-referee, not checked numerically), and KIHRT 1309.3796 (basis of `T̃`, Prop. 4.16 as identified by the
  literature reader — not re-read by me). For states `s, s'` let `Bij(s, s') ⊂ S_n` be the colour-preserving bijections
  that keep the red strands in order, written as permutations `v` of `{1, …, n}`: `v(a)` = position in `s'` of the strand
  at position `a` of `s`. For every `v` fix any reduced word `ψ_v`. Then `e(s)Ae(s')` is free over `κ` on
  `{x^α ψ_v}`, `α` running over the monomials in the dots of `s` (dots at the left), and the analogous statement holds
  with the dots at the right.

### 2.1 Lemma 25.1 (Bruhat support)

For a word `a = (a_1, …, a_k)` in `{1, …, n−1}` let `π(a) := s_{a_k} ⋯ s_{a_1} ∈ S_n` (the permutation of positions after
the crossings `ψ_{a_1}, …, ψ_{a_k}`, applied in this order) and `Dem(a)` its *Demazure product*: `Dem(∅) = 1`,
`Dem(a·c) = s_c Dem(a)` if `ℓ(s_c Dem(a)) > ℓ(Dem(a))`, and `Dem(a·c) = Dem(a)` otherwise. Bruhat order `≤` on `S_n`.

*Standard facts* (0-Hecke monoid; Björner–Brenti, *Combinatorics of Coxeter groups*, Thm. 2.1.5 (criterion), Thm.
2.2.2 (subword property), Prop. 2.2.7 (lifting property); Knutson–Miller, Adv. Math. 2004, §3 (Demazure products) —
recalled, not re-read):
* (D1) if `a` is reduced, `Dem(a) = π(a)`; `Dem(a)` is the Bruhat-maximum of `{π(b) : b a subword of a}`;
* (D2) `Dem(b) ≤ Dem(a)` for every subword `b` of `a`; `Dem` is unchanged by braid and commutation moves;
* (D3) if `v ≤ Dem(a)` and `ℓ(s_cv) > ℓ(v)`, then `s_cv ≤ Dem(a·c)` (lifting property: `Dem(a·c) = max(y, s_cy)` for
  `y = Dem(a)`, and `v ≤ y` implies `s_cv ≤ max(y, s_cy)`).
* (D4) **Upper set.** `{v ∈ S_n : v(n) = 1}` is an upper set: if `v ≤ x` and `v(n) = 1` then `x(n) = 1`. *Proof.* By the
  criterion (BB Thm. 2.1.5), `v ≤ x` implies `#{a ≤ n−1 : v(a) ≥ 2} ≤ #{a ≤ n−1 : x(a) ≥ 2}`. The left side is `n − 1`
  iff `v(n) = 1`; then the right side is `n − 1`, i.e. `x(n) = 1`. ∎

**Lemma 25.1 [proved].** Let `s` be a state, `a = (a_1, …, a_k)` a word none of whose letters crosses two red strands
(read from `s`), and `z = x^{α_0}ψ_{a_1}x^{α_1}ψ_{a_2} ⋯ ψ_{a_k}x^{α_k}` (any dot monomials, any parameters). Then in the
basis (F1), `z` is a combination of `x^βψ_v` with `v ≤ Dem(a)` only.

*Proof.* Induction on `k`, the statement being for all states, words of length `k` and dot monomials.
1. *Dots to the left.* By the dot-sliding relations (README; `PROOFS.md` (R2)) a dot passes a crossing and lands on the
   other side of it, plus — only when the two crossing strands are black of one colour — a term `±r·(the same product with
   that crossing and that dot deleted)`. Deleting a letter does not increase `Dem` (D2), and the deleted terms have
   shorter words, so by induction they lie in the asserted span. Hence we may assume `z = x^α ψ_{a_1}⋯ψ_{a_k}`.
2. *The last letter.* Put `a' = (a_1, …, a_{k−1})`, `c = a_k`. By induction `ψ_{a'} = Σ μ x^β ψ_v` with `v ≤ Dem(a')`,
   so `z = Σ μ x^{α+β} ψ_vψ_c` and it suffices to treat `ψ_vψ_c` for one `v ≤ Dem(a')`.
3. *Case `ℓ(s_cv) > ℓ(v)`.* The word `(ψ_v's word)·c` is reduced for `s_cv`. By Matsumoto (F3) it is connected to the
   fixed reduced word of `s_cv` by commutation moves (exact relations) and braid moves; a braid move is exact except on the
   bad states of (R4), where it adds `±(r t or r u)·(the word with these three letters deleted)`. These defect words
   have length `ℓ(s_cv) − 3 < k` and `Dem ≤ s_cv` (D2), so by induction they lie in `span{x^βψ_u : u ≤ s_cv}`. Hence
   `ψ_vψ_c ∈ span{x^βψ_u : u ≤ s_cv}`, and `s_cv ≤ Dem(a)` by (D3).
4. *Case `ℓ(s_cv) < ℓ(v)`.* Then `v` has a reduced word ending in `c`, say `(u-word)·c` with `u = s_cv`. As in 3, the
   fixed word of `v` equals `ψ_uψ_c` plus defect words of length `ℓ(v) − 3` with `Dem ≤ v`. So
   `ψ_vψ_c = ψ_u ψ_cψ_c + Σ (defect word)·ψ_c`. Now `ψ_cψ_c` is `0`, `1`, `t x + t′x′` or `u x` (R3): a polynomial in the
   dots; moving these dots to the left through `ψ_u` (step 1) gives terms with words that are subwords of `u`'s word,
   all `≤ u < v`. Each defect word is a subword of an intermediate reduced word `r` of `v`, so `(defect word)·c` is a
   subword of `r·c`, whose `Dem` is `v` (since `ℓ(s_cv) < ℓ(v)`); by (D2) `Dem((defect word)·c) ≤ v`, and these words
   have length `ℓ(v) − 2 < k`, so by induction they lie in `span{u′ ≤ v}`. Finally `v ≤ Dem(a') ≤ Dem(a)`. ∎

*Remark.* The lemma is the familiar statement that the KLR(W) basis is triangular with respect to the Bruhat order; the
proof uses only the shape of the relations: every correction term is (a polynomial in the dots) × (the word with some
letters deleted). This is so for every KLRW algebra (any polynomials `Q_{cc′}`, any red labels: red bigons `x^{⟨λ,α^∨⟩}`,
braid defects polynomials in the dots times the identity on three strands), and the induction already allows dots; so
Lemmas 25.1–25.2 and Cor. 25.3 hold for every KLRW algebra.

### 2.2 Lemma 25.2 (left induction = right coinduction)

Fix a colour `i`. Let `T̃′` be the KLRW algebra with the same red strands and the black strands of weight `ν − α_i`,
and `B := T̃′ ⊗ κ[y]`, `deg y = 2`. Two embeddings (all states of `B` are states `t'` of `T̃′`):
* `ι_R : B → e^i_R A e^i_R`: a diagram of `T̃′` drawn on positions `1, …, n−1`, the extra strand of colour `i` vertical at
  position `n`, `y` = a dot on it;
* `ι_L : B → e^i_L A e^i_L`: the same on positions `2, …, n`, the extra strand at position `1`.
Both are injective algebra maps, and `e^i_RA` (resp. `Ae^i_L`) is a left (resp. right) `B`-module through them.
Let `θ := Σ_{t'} θ_{t'}`, `θ_{t'} ∈ e(t'·i)Ae(i·t')` the diagram in which the strand at position `n` moves to position 1
crossing every other strand once (word `ψ_{n−1}ψ_{n−2}⋯ψ_1`, which is the only reduced word of this permutation, `θ̄`
say). `deg θ_{t'} = d_i := Σ_{strands x of t'} (crossing degree of i with x)` depends only on `ν − α_i` and the reds.

**Lemma 25.2 [proved].** There is a degree-preserving ring automorphism `φ` of `B` fixing every idempotent `e(t')` and an
isomorphism of graded left `A`-modules
`Φ : Ae^i_L ⟶ Hom_B(e^i_RA, B)⟨d_i⟩` with `Φ(g·ι_L(b)) = Φ(g)·φ(b)`.
In particular `Ae(i·t') ≅ Hom_B(e^i_RA, Be(t'))⟨d_i⟩` for every state `t'` of `T̃′`, and `e^i_RA` is a finitely
generated projective left `B`-module. (Here `Hom_B(e^i_RA, N)` is a left `A`-module by `(a·f)(x) = f(xa)`.)

*Proof.* Write `e_R = e^i_R`, `e_L = e^i_L`.
1. *`e_RA` is f.g. projective over `B`.* Let `s` be a state and `p` a position of a black strand of colour `i` in `s`;
   `s∖p` = `s` without it. Let `ρ^s_p ∈ e((s∖p)·i)Ae(s)` be the diagram moving the strand at position `n` to position
   `p` (word `ψ_{n−1}⋯ψ_p`), the others keeping their order. Every `w ∈ Bij(t'·i, s)` has `w(n) = p` for exactly one such
   `p`, and `w = ρ̄_p ∘ u` with `u ∈ Bij(t', s∖p) ⊂ S_{n−1}` (first `u`, then `ρ̄_p`) and `ℓ(w) = ℓ(u) + (n − p)` (the
   inversions of `w` are those of `u` and the `n − p` pairs `(a, n)` with `w(a) > p`). So `(u-word)·(ρ_p-word)` is a
   reduced word of `w`, and choosing these words in (F1) gives the basis `{x^α ι_R(ψ_u) ρ^s_p} = {ι_R(x^αψ_u)ρ^s_p}`
   (`α` including the dot `y` on the strand at position `n`). Hence `e_RAe(s) = ⊕_p ι_R(Be(s∖p)) ρ^s_p`, a direct sum
   of the projective left modules `Be(s∖p)`, and `e_RA` is f.g. projective (finitely many states).
2. *`Ae_L` is free over `B`.* Symmetrically, let `λ^s_q ∈ e(s)Ae(i·(s∖q))` move the strand at position `q` (black, colour
   `i`) to position 1 (word `ψ_{q−1}⋯ψ_1`). The words `(λ_q-word)·(u-word shifted by one)` are reduced and give the basis
   `{x^αλ^s_q ι_L(ψ_u)}` of `e(s)Ae_L`. **Claim:** `{λ^s_q ι_L(x^βψ_u)}` is also a basis. Moving the dots `ι_L(x^β)`
   to the left through `λ_q` gives `x^{β′}λ_qι_L(ψ_u)` (`β ↦ β′` a bijection of monomials) plus, for every crossing of the
   moving strand with a black strand of colour `i` at a position `j < q`, a term in which that crossing is deleted: the
   moving strand then stops at `j + 1`, and the strand from `j` goes on to position 1 — the deleted word equals
   `(λ_j-word)·(letters ≥ 2)` up to commutation of disjoint letters, i.e. a term of the form `λ_jι_L(b′)`, `j < q`. So the
   transition matrix is unitriangular for the order by `q`, which proves the claim. Hence
   `e(s)Ae_L = ⊕_q λ^s_q ι_L(e(s∖q)B)`.
3. *The filtration.* Let `M := e_RAe_L`, and `M_rest := span{x^αψ_w : w(n) ≠ 1}` (the strand from position `n` does not
   end at position 1). By Lemma 25.1 and (D4), `M_rest` does not depend on the choice of reduced words. **`M_rest` is a
   `B`-sub-bimodule** (left via `ι_R`, right via `ι_L`): for `ι_R(x^γψ_u)·x^αψ_w` with `w(n) ≠ 1`, apply Lemma 25.1
   (which allows dots inside the word) to the word `(u-word)·(w-word)`. By (D1) its
   `Dem` is `π(b) = π(b_w)∘π(b_u)` for a subword `b = b_u·b_w`; `π(b_u)` fixes `n` (letters `≤ n − 2`), and
   `π(b_w) ≤ w` (D1, D2) has `π(b_w)(n) ≠ 1` by (D4). So `Dem(n) ≠ 1`, and every basis term `v ≤ Dem` has `v(n) ≠ 1`, again
   by (D4). On the right, `x^αψ_w·ι_L(x^γψ_u)`: the dots `ι_L(x^γ)` move left through `ψ_w`, producing words
   `(w-subword)·(u-word shifted)`; for a subword `b = b_w·b_u` of such a word, `π(b)(n) = π(b_u)(π(b_w)(n)) ≠ 1` because
   `π(b_w)(n) ≠ 1` (D4) and `π(b_u)` fixes position 1 (letters `≥ 2`); Lemma 25.1 and (D4) conclude.
4. *The quotient is free of rank one on both sides.* `Q := M/M_rest`. For `w` with `w(n) = 1`, `w = θ̄ ∘ u` with
   `u ∈ S_{n−1}` and `ℓ(w) = ℓ(u) + n − 1`; choosing the words `(u-word)·θ`, the classes of `ι_R(x^αψ_u)θ` form a basis
   of `Q`: **`Q = ι_R(B)θ̄` is free of rank one as a left `B`-module.** Also `w = (u shifted) ∘ θ̄` with the reduced word
   `θ·(u-word shifted)`; and `θι_L(x^βψ_u) ≡ x^{β′}θι_L(ψ_u) (mod M_rest)`: moving a dot of `ι_L(x^β)` left through `θ`
   creates, at a crossing of the moving strand with a black strand of colour `i` at position `j`, a term whose word is
   `θ` with that letter deleted (a reduced word, distinct letters, of a permutation `v_0` with `v_0(n) = j + 1 ≠ 1`)
   followed by `ι_L(…)`; as in 3 all its terms lie in `M_rest`. So **`Q = θ̄ι_L(B)` is free of rank one as a right
   `B`-module** as well.
5. *The twist `φ`.* For `b ∈ B` there is a unique `φ(b) ∈ B` with `θ̄·b = φ(b)·θ̄` in `Q`. Since the two actions
   commute, `φ(bb′)θ̄ = θ̄bb′ = φ(b)θ̄b′ = φ(b)φ(b′)θ̄`, so `φ` is a ring endomorphism; it is bijective because
   `b ↦ θ̄b` and `b ↦ bθ̄` are both bijections `B → Q`; it preserves degrees (θ homogeneous) and `φ(e(t')) = e(t')`
   (`θ̄ι_L(e(t')) = θ̄_{t'} = ι_R(e(t'))θ̄`). *(Computed: `φ = id` on all generators in the cases of the Checks below; not needed.)*
6. *The pairing.* Define `π : M → B` by `z ≡ ι_R(π(z))θ̄ (mod M_rest)`. Then `π(ι_R(c) z ι_L(b)) = c·π(z)·φ(b)` (by 3 and
   5), and `π` has degree `−d_i`. Put `Φ(g)(f) := π(fg)` for `g ∈ Ae_L`, `f ∈ e_RA`. Then `Φ(g)` is left `B`-linear,
   `Φ(ag) = a·Φ(g)` (`Φ(ag)(f) = π(fag) = Φ(g)(fa)`), and `Φ(gι_L(b)) = Φ(g)φ(b)`.
7. *`Φ` is bijective.* Both sides decompose over states `s`: `e(s)Ae_L → Hom_B(e_RAe(s), B) = ⊕_p Hom_B(Be(s∖p)ρ^s_p, B)
   ≅ ⊕_p e(s∖p)B` (`f ↦ f(ρ^s_p)`). In the bases of 1 and 2, `Φ(Σ_q λ_q b_q) = (Σ_q G_{pq} φ(b_q))_p` with the Gram matrix
   `G_{pq} := π(ρ^s_p λ^s_q)`. **`G_{pp} = e(s∖p)`**: `ρ_pλ_p` is the word `ψ_{n−1}⋯ψ_pψ_{p−1}⋯ψ_1 = θ`.
   **`G_{pq} = 0` for `p > q`**: in `ρ_pλ_q` the strand from `n` stops at `p`, the strand from `q < p` goes to 1, no two
   strands cross twice, so the word is reduced for a permutation `v` with `v(n) = p ≠ 1`, and by Lemma 25.1 and (D4)
   `ρ_pλ_q ∈ M_rest`. So `G` is unitriangular, and `Φ` is bijective because `φ` is. ∎

*Checks* (`checks/25_indcoind.py`, klrw, over ℚ; logs `25_logs/indcoind_*.log`): closure of `M_rest` under random
`ι_R(B)`, `ι_L(B)` generators (142 + 997 + 775 products in sl_4 ω_2 (`i = 2`), `A_2` "W1 1 1 2 1 W2" (`i = 1`, three
strands of colour 1), `A_2` "W1 1 2 1 2 W1" (`i = 2`)), `G_{pq} ∈ M_rest` for `q < p` at all states (180 + 180 + 90
pairs), `φ = id` on all generators (228–456 per case): **0 failures**.

### 2.3 Corollary 25.3 (the cup does not see the induced projectives)

**Corollary 25.3 [proved].** Let `t` be a state whose leftmost strand is black. Then `Ext^n_{T̃}(L, T̃e(t)) = 0` for all
`n ≥ 0`. More generally `Ext^n_{T̃}(M, T̃e(t)) = 0` for every `T̃`-module `M` with `e_-M = 0`; and, by the mirror
argument (`μ` of 24 Thm. 24.13(d)), `Ext^n(M, T̃e(t)) = 0` for `t` with rightmost strand black and `e_+M = 0`.

*Proof.* `t = i·t'`. By Lemma 25.2, `T̃e(t) ≅ Hom_B(e^i_RT̃, Be(t'))⟨d_i⟩ =: CoInd(N)`, `N = Be(t')`. Let `P_• → M` be a
projective resolution. By the tensor–Hom adjunction `Hom_{T̃}(P_k, Hom_B(e_RT̃, N)) ≅ Hom_B(e_RP_k, N)`, naturally in
`k`. `e_RP_•` is a complex of projective `B`-modules (step 1 of Lemma 25.2: `e_RT̃e(s)` is `B`-projective) and a
resolution of `e_RM = 0` (`e_R` is exact), i.e. an exact complex of projectives, bounded on the right (homological degrees
`≥ 0`), hence split exact. So `Hom_B(e_RP_•, N)` is exact. ∎

### 2.4 Lemma 25.4 (a homological epimorphism onto `A/AeA` makes `AeA` stratifying)

**Lemma 25.4 [proved; standard, e.g. Cline–Parshall–Scott Mem. AMS 591 Rmk. 2.1.2, Geigle–Lenzing 1991 Thm. 4.4 for
finite-dimensional algebras — recalled; the proof below is for any ring].** Let `A` be a ring, `e` an idempotent,
`J = AeA`, `Ā = A/J`, `C = eAe`. If `Tor^A_n(Ā, Ā) = 0` for `n ≥ 1`, then the multiplication `Ae ⊗^L_C eA → J` is a
quasi-isomorphism (of complexes of left `A`-modules).

*Proof.* Let `X := Ae ⊗^L_C eA` (cohomological degrees `≤ 0`) and `μ : X → A` the multiplication, `Z := cone(μ)`, which is
bounded above, with `H^0(Z) = A/J = Ā`.
1. `eX = eAe ⊗^L_C eA = eA` and `eμ = id`, so `eZ ≃ 0`: every `H^j(Z)` is killed by `e`, hence by `J`; it is an
   `Ā`-module.
2. `Ā ⊗^L_A X = (Ā ⊗^L_A Ae) ⊗^L_C eA = 0`, since `Ae` is projective and `Ā ⊗_A Ae = Āe = 0`. So the triangle
   `X → A → Z` gives `Ā ⊗^L_A Z ≅ Ā ⊗^L_A A = Ā` (the map induced by `A → Z`).
3. For an `Ā`-module `V`, `Ā ⊗^L_A V ≅ Ā ⊗^L_A Ā ⊗^L_Ā V ≅ V` because `Ā ⊗^L_A Ā ≅ Ā` (the hypothesis). By induction on
   the number of non-zero cohomology groups this holds for bounded complexes with `Ā`-module cohomology, and for the
   bounded-above `Z`: `H^m(Ā ⊗^L Z) = H^m(Ā ⊗^L τ^{≥m}Z)` (the tensor product of a complex in degrees `≤ m − 1` lives in
   degrees `≤ m − 1`), and `τ^{≥m}Z` is bounded. So the natural map `Z → Ā ⊗^L_A Z` is an isomorphism.
4. By 2 and 3, `Z ≅ Ā`, i.e. `H^{<0}(Z) = 0`; so `X → A` has cone `Ā = A/J`, i.e. `X ≃ J`. ∎

### 2.5 Proposition 25.5 (the cup has finite projective dimension over `T̃`)

**Proposition 25.5 [lit, a chain of cited statements; the chain is assembled here; = 24 Lemma 24.23, written
independently by 24's fixer via Brundan's Lemma 11.1 and a change of rings].** `L` has a finite graded projective
resolution by finitely generated projective `T̃`-modules; its minimal graded projective resolution is finite.

*Argument.*
1. `T̃` is graded Morita equivalent to Webster's Steinberg algebra `A_{I′_φ}` of the Crawley-Boevey quiver with the framed
   group (1611.06541 `thm:wKLR`; reduced form 1409.4461 §5.1), and that algebra has a **graded triangular basis** in
   Brundan's sense indexed by the Kirwan–Ness strata (1611.06541 Lemma 2.34, `lem:E-filtration`: "The data above define a
   graded triangular basis"). This is the same input as in 24 Thm. 24.4 (refereed in R24 and R24b).
2. The stratum `0` is the unique Kirwan–Ness-minimal stratum, i.e. Brundan-**maximal** (the orders are opposite; 24 Thm.
   24.4 step 4, R24b §1), and `A_{≥0} = A/I_{>0} = T^+` (1611.06541 `thm:steadied`, first sentence). Brundan's Cartan
   algebra `A_0 = ē_0T^+ē_0` is Morita equivalent to `T^+`: by axiom (A1) every basis element of `A_{≥0}` is a product
   `xhy` through a special idempotent of stratum 0, so `T^+ē_0T^+ = T^+`. Hence the standardization `j^0_!` is an
   equivalence `A_0`-gmod ≃ `T^+`-gmod and every `T^+`-module, `L` included, is a `Δ̄`-layer of type 0 (`L = j^0_!(ē_0L)`).
3. Brundan 2305.05122 Lemma 11.2 (`logs`, read in the TeX): "Suppose that we are given λ ∈ Λ such that A_λ has finite
   left graded global dimension d(λ). Then any Δ̄-layer of type λ has finite graded projective dimension that is
   ≤ ℓ(λ) + d(λ)." Its proof uses no Noetherian hypothesis. `ℓ(0)` is finite (finitely many strata).
4. `T^+` has finite (graded) global dimension: KIHRT 1309.3796 Prop. `fin-dim` (proof): for minuscule labels `T^λ-mod`
   is a highest weight category with finitely many simples.
5. So the graded projective dimension of `L` is finite; `T̃` is graded Noetherian (finite over the central polynomial ring
   of colour-symmetric dots), so the minimal graded resolution is by f.g. projectives and has that length. ∎

*Status of the chain.* Brundan works over an algebraically closed field `κ̄`; for finitely generated graded modules over
the Noetherian `T̃` the minimal graded resolution over `κ` becomes, after `⊗_κ κ̄`, a graded resolution over `T̃_κ̄` which
is again minimal (in characteristic 0 the radical of the graded basic algebra commutes with the field extension), so
`pd` is the same over `κ ⊇ ℚ` and over `κ̄`. The literature also
asserts the stronger "`T̃^{(j,j*)}` has finite global dimension" (Webster arXiv:2211.02099 Lemma 3.5, citing KIHRT Prop.
8.3, whose proof covers only `T^λ` — reader's report). *[computed]* In every case where a brane is a finite resolution of
`L` (sl_4 ω_2 at all states, §1.2), `pd L = 2N` directly.

### 2.6 Theorem 25.6 (self-duality)

**Theorem 25.6 [proved, from the cited theorems].** Let `ω` be a minuscule fundamental weight of a simply-laced `g`,
`κ` a field of characteristic 0, `A = T̃^{(ω,ω*)}_{ω+ω*}`, `L` the cup, `N = dim G/P_ω`. Then, as right `A`-modules,
`Ext^i_A(L, A) = 0` for `i ≠ 2N`, and `R := Ext^{2N}_A(L, A) ≅ D(L)⟨c⟩` for some `c ∈ ℤ`. Equivalently, if `P_•` is
the minimal graded projective resolution of `L` (finite, Prop. 25.5), then `Hom_A(P_•, A)^⋆` is a minimal graded
projective resolution of `R^⋆ ≅ D(L)^⋆⟨c⟩ = L^⊛⟨c⟩`, of length `2N`; and `L^⊛ ≅ L⟨k⟩` for some `k` (Prop. 24.1: `L^⊛`
is simple and killed by `Γ_+ + Γ_-`). With `L` in degree 0 of the positive normalisation of Theorem 24.2,
`D(R) ≅ L⟨2N⟩` (Cor. 25.7's proof), and `L^⊛ ≅ L`, so `R^⋆ ≅ L⟨−2N⟩`. This is Conjecture 24.22 / (SD) of 24 Lemma
24.21. *(`L^⊛ ≅ L` with `L` in degree 0: `L` is one-dimensional at each cup state `W_L w W_R` and zero elsewhere (20 §5,
22 §4 — the cup of klrw's `EBrane`; KIHRT Lemma 7.3); two linear extensions of the minuscule poset are connected by
swaps of adjacent incomparable elements, which have distinct non-adjacent colours, so the swapping crossing has degree 0
and `ψ² = 1`; hence all `e(s)L` sit in one internal degree, and a module concentrated in degree 0 is `⊛`-self-dual.)*

*Proof.*
1. *Reduction to `T^+`.* The triangle `Γ_+ → A → T^+ →` of `A`-bimodules gives a triangle
   `RHom_A(L, Γ_+) → RHom_A(L, A) → RHom_A(L, T^+) →` in the derived category of right `A`-modules. We show
   `RHom_A(L, Γ_+) = 0`.
   * `A → T^+` is a homological epimorphism, `Tor^A_{>0}(T^+, T^+) = 0` [lit: 24 Thm. 24.4 step 4 — Brundan 2305.05122
     Lemma 7.2 `previousl` applied to the graded triangular basis of 1611.06541 Lemma 2.34; refereed in R24, R24b].
   * By Lemma 25.4 (with `e = e_+`), `Γ_+ ≃ Ae_+ ⊗^L_C e_+A`, `C = e_+Ae_+`. Let `F_• → e_+A` be a resolution by projective
     left `C`-modules; then `Ae_+ ⊗_C F_•` is a complex of direct summands of direct sums of `Ae(t)`, `t` with leftmost
     strand black, quasi-isomorphic to `Γ_+`.
   * Let `P_•` be a finite resolution of `L` by f.g. projectives (Prop. 25.5). For f.g. projective `P`,
     `Hom_A(P, Ae_+ ⊗_C F) = Hom_A(P, Ae_+) ⊗_C F`. So `Hom_A(P_•, Ae_+ ⊗_C F_•) = Hom_A(P_•, Ae_+) ⊗_C F_•`, the tensor
     product of a **bounded acyclic** complex of right `C`-modules (`H(Hom_A(P_•, Ae_+)) = ⊕_t Ext(L, Ae(t)) = 0` by
     Cor. 25.3, `t ∈ e_+`, finitely many) with a complex `F_•` of projectives in homological degrees `≥ 0`; each column
     `Hom_A(P_•, Ae_+) ⊗_C F_q` is acyclic (`F_q` is flat), and in each total degree only finitely many columns contribute
     (the first factor is bounded), so the total complex is acyclic (finite filtration by `q` in each degree). Hence
     `RHom_A(L, Γ_+) = 0`.
2. *The homological embedding.* For `T^+`-modules `M, V`, `RHom_A(M, V) ≅ RHom_{T^+}(M, V)` (from
   `T^+ ⊗^L_A T^+ ≅ T^+`, as in Lemma 25.4 step 3). So `RHom_A(L, A) ≅ RHom_{T^+}(L, T^+)`, compatibly with the right
   `A`-action (through `A → T^+`).
3. *KIHRT.* `T^+` is finite-dimensional of finite global dimension (Prop. `fin-dim`), so `D^b(T^+) = per(T^+)` has a
   Serre functor `𝔖`, unique up to isomorphism (Nakayama functor `D(T^+) ⊗^L_{T^+} −`), and KIHRT 1309.3796 Theorem 8.11
   (§"Functoriality", read in the TeX): "For a minuscule weights λ, we have a canonical isomorphism 𝔖L_co ≅
   L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)] … In particular, Ext^{4⟨λ,ρ⟩}(L_co, L_co) ≅ Hom(L_co, L_co)^*". Here `4ρ^∨(ω) = 2N`. The sign
   of the homological shift does not depend on KIHRT's conventions: `𝔖L = D(T^+) ⊗^L_{T^+} L` has cohomology only in
   degrees `≤ 0`, so `𝔖L ≅ L⟨a⟩[2N]` with `[1]` the cohomological shift (`H^{−2N}(𝔖L) ≅ L⟨a⟩`), consistent with KIHRT's
   "in particular" (Serre duality `Hom(L, L) ≅ D Hom(L, 𝔖L) = D Ext^{2N}(L, L⟨a⟩)`). KIHRT's modules are right modules;
   `⋆` identifies right and left `T^+`-modules and Serre functors, and sends KIHRT's `L_co` (simple, killed by all `E_i`,
   `lem:Lco-simple`) to a simple left module killed by `Γ_+ + Γ_-`, i.e. to `L` up to shift (Prop. 24.1). Then for every
   `j`, by Serre duality and naturality in the second
   argument, `Ext^i_{T^+}(L, T^+⟨j⟩) = Hom(L, T^+⟨j⟩[i]) ≅ D Hom(T^+⟨j⟩[i], L⟨a⟩[2N]) = D H^{2N−i}(L)_{a−j}`, which
   vanishes for `i ≠ 2N`, and `⊕_j Ext^{2N}_{T^+}(L, T^+⟨j⟩) ≅ D(L)⟨c⟩` as right `T^+`-modules.
4. *Minimality and length.* By step 3 and Prop. 25.5, `Hom_A(P_•, A)` (cohomological degrees `0, …, ℓ`, `ℓ = ` the
   length of `P_•`) has cohomology only in degree `2N`, so it is a resolution of `R` by f.g. projective right modules; its
   components are radical because those of `P_•` are (minimality). If `ℓ > 2N`, the last map `Hom(P_{ℓ−1}, A) →
   Hom(P_ℓ, A)` would be surjective (no cohomology in degree `ℓ`) and radical, so `Hom(P_ℓ, A) = 0` by graded Nakayama,
   contradicting minimality; so `ℓ = 2N` (`pd L = 2N`). The shift: see the statement and Cor. 25.7. ∎

*What is used, exactly.* (i) the basis theorem for `T̃` (Lemmas 25.1, 25.2); (ii) `A → T^+` is a homological epimorphism
[lit]; (iii) KIHRT Thm. 8.11 and Prop. `fin-dim` [lit]; (iv) Prop. 25.5 [lit chain]; (v) Prop. 24.1 (the cup is the
unique simple killed by `Γ_+ + Γ_-`) for `e_±L = 0` and `L^⊛ ≅ L⟨k⟩`. No property of the brane, of the envelopes, or of the
gluing maps is used, and no computation.

### 2.7 Corollary 25.7 (linearity at every type)

**Corollary 25.7 [proved, from Thm. 25.6, Prop. 25.5, and 24's Thm. 24.2, Prop. 24.6, Prop. 24.19, Lemma 24.21].** For
every simply-laced `g` and minuscule `ω`, over a field of characteristic 0, the minimal graded projective resolution
`P_•` of the cup over `T̃^{(ω,ω*)}_{ω+ω*}` is finite of length `2N` and **linear at every type**: in the positive
normalisation of Theorem 24.2 (Webster 1611.06541 `cor:pos-grading`; every simple in degree 0, `L` included),
`P_T⟨j⟩` is a summand of `P_h` only if `j = h`. Moreover (CY) holds: `dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, L⟨2N⟩)` for
every finite-dimensional graded `Y` (graded Ext, degree-0 maps).

*Proof (the Tor argument of 24 Lemma 24.21, written out; it does not use any ⋆-self-duality of the normalisation).*
1. `P_•` is finite (Prop. 25.5) and `Hom_A(P_•, A)` is a projective resolution of `R` placed in degree `2N` (Thm. 25.6).
   For finite-dimensional `Y`, `Hom_A(P_h, Y) = Hom_A(P_h, A) ⊗_A Y` (`P_h` f.g. projective), so
   `EXT^h(L, Y) ≅ Tor^A_{2N−h}(R, Y)` (graded spaces, grading by the degree of maps).
2. Graded tensor–Hom adjunction: `Tor_k(R, Y)^* ≅ EXT^k(Y, D(R))`, `D(R) = Hom_κ(R, κ)` a left module (duals of
   projective right modules are injective left modules). So `dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, D(R))` in each degree.
3. `D(R) ≅ D(D(L)⟨c⟩) = L⟨−c⟩ =: L⟨m⟩`. Take `Y = L`, `h = 0`: `Ext^{2N}(L, L⟨m⟩) ≠ 0`. By Prop. 24.6 (linearity at the
   type of `L`, a theorem since `L ∈ Irr T^+`), in the positive normalisation with `L` in degree 0, `m = 2N`.
4. 24 Prop. 24.19 — positivity of the minimal resolutions of `L` and of `S` (Theorem 24.2), and only the dimension
   equalities of step 2 with `Y = S⟨j⟩` (R24b §2.1) — gives `j = h` at every simple `S`. ∎

*Hypotheses, answered.* The statement concerns the **abstract** module `L` and its minimal resolution. It does **not**
need that the brane resolves `L` (which is computed only); nor Koszulity of `T̃`, nor (†b)_ξ, nor the geometric model of
23. What it needs: Theorem 25.6's inputs (§2.6), positivity (Theorem 24.2, characteristic 0, [lit]) and Prop. 24.6 (for
the shift; KIHRT's explicit shift `4⟨ω,ρ⟩` gives the same). *Not used:* R24b's shorter route (24 Lemma 24.21's main proof
after R24b), which needs `Hom(P_T⟨j⟩, T̃)^⋆ ≅ P_{T^⋆}⟨−j⟩` with `T^⋆ = T` in the positive normalisation — expected (24
§3.1, property (S)), computed in three cases, not proved. *Consequences.* (a) With 21 Lemma 4.4 (= R21's Lemma R1),
the minimal resolution is the Koszul complex of `L`: `P_h = ⊕_T P_T ⊗ Ext^h(L, L_T)^*` with `(B^!)e_L = ⊕_T Ext^*(L,
L_T)` (24 Thm. 24.10, now in full, not only the diagonal part). (b) This includes the threshold cases `Λ⁴ℂ⁸` (97 301
types), `D_6` half-spin, `E_6` (50 604 types), `E_7` (15 302 509 types) — 24 §7's "extra types" are covered. (c) It is
**not** Koszulity of the algebra (resolutions of the other simples are not addressed).

### 2.8 Remarks

1. **Generality of the mechanism [proved].** Steps 1–2 of Theorem 25.6 use nothing about minuscule labels: *for any
   sequence of red labels `λ`, any weight space, and any `T̃^λ`-module `M` with `e_+M = 0 = e_-M` (i.e. a `T^0`-module: a
   finite-dimensional weight module of the Coulomb branch, KTWWY) and `pd_{T̃} M < ∞`, and whenever `T̃ → T^λ` is a
   homological epimorphism, `RHom_{T̃}(M, T̃) ≅ RHom_{T^λ}(M, T^λ)`* (Lemma 25.2 and Cor. 25.3 hold for every KLRW algebra).
   If moreover `T^λ` has finite global dimension, `Ext^i_{T^λ}(M, T^λ) ≅ D H^{−i}(𝔖M)` (Serre duality), i.e. the right side
   is governed by KIHRT's Serre functor `𝔖` (the full twist of the red strands, Prop. 6.21). Self-duality of the cup over `T̃` is thus the shadow, on the non-cyclotomic
   algebra, of `𝔖L_co ≅ L_co⟨−2N⟩[2N]` on the cyclotomic one — the "Calabi–Yau property of the cup" asked for in 24 §8.2(b).
2. **Why the statement is not formal [proved].** `T̃` is free of finite rank over the central ring `Z` of colour-symmetric
   dots, of Krull dimension `N` (the number of black strands). For a finite-dimensional module `M` with a projective
   resolution of length `ℓ ≤ N`, `Hom(P_•, T̃e(s))` is a complex of free graded modules over the polynomial ring of the
   dots at `s` (dimension `N`), of length `ℓ`, with finite-length homology (killed by `Z_+`); by the acyclicity lemma
   (Peskine–Szpiro; or R24b Lemma R1(b): the corner term `Tor_N` would sit in degree `> ℓ`) it is exact except at the
   end: **`Ext^i(M, T̃) = 0` for `i ≠ ℓ` automatically.** This applies to the standard modules `Δ_J` resolved by the
   envelopes (length `N`), so the concentration part of envelope duality (§1.4) is formal. For the cup `ℓ = 2N > N` and
   nothing formal applies (R24b §2.2: `T̃` is not a Gorenstein `Z`-order); Theorem 25.6 needs the cyclotomic input.
3. **Route (a) (structural, from the brane) [status].** It would need: (i) envelope duality `D(S_J) ≅ τ(S_{w_0J})` as
   complexes (Prop. 25.8 below: proved up to signs where 01 Thm. B.6 applies, signs a gauge computed); (ii) that the
   induced module maps of `τ^{-1}D(brane)` are non-zero; (iii) 20 Prop. 7.1's uniqueness of twisted complexes, which needs
   the vanishing of its ambiguity and obstruction groups — **computed for five branes only, not proved** (20 §4); and (iv)
   that the brane resolves `L` (computed). Route (b) needs none of these, so route (a) is not pursued as a proof. Conversely,
   Theorem 25.6 *implies* the duality of gluing maps at the level of twisted complexes: wherever the brane resolves `L` and
   (i) holds, `τ^{-1}D(brane)` is a twisted complex on the same envelopes, in the brane's order, resolving `L`; where 20's
   uniqueness applies it is gauge-equivalent to the brane.
4. **Route (c) (centre).** By Remark 2 a Koszul argument over `Z` alone gives the wrong degree (`N` instead of `2N`); the
   missing `N` comes from the cyclotomic quotient (KIHRT). Not pursued.
5. **Consequences for the data.** (a) [proved, given Thm. 25.6 and property (S) of 24 §3.1 (`L_T^⊛ ≅ L_T` up to shift,
   so `T^⋆ = T`) in the positive normalisation — (S) is computed in three cases, not proved] the multiplicity table of the
   minimal resolution is symmetric under `h ↦ 2N − h` (Ext polynomials palindromic about `t^N`), as R24b observed for 34
   / 143 / 124 types and 21 §13 for the 1120 types of sl_6 ω_3 (terms palindromic about `h = 9 = N`). (b) [proved, given
   that the dual complex is that of a resolution of `L`]
   `Ext^*_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand outside `[W_L, W_R]` (Cor. 25.3) and for every
   state between the red strands that is not a cup state (since `D(L)e(t) = 0`): **the dual of any resolution of `L` has
   acyclic fibre at every non-cup state**, which is what §1 observes.

**Proposition 25.8 (envelope duality) [configurations and coefficients proved; diagrams proved where 01 Thm. B.6 applies;
signs computed].** Let `w` be a stack word with one red strand `W` (colour `k`), `C_w` its tree-formula cube (vertices
`I ⊆ {1, …, m}`), and `θ(w)` the word with colours `θ = −w_0` and red colour `θ(k)`. Then `τ := θ∘μ` maps the state `e_I`
of `w` to the state `e_{I^c}` of `θ(w)` (same slot order), and `τ⋆` maps the tree term of the configuration `(I; j, F)`
(target `J`) to `± ` the tree term of the configuration `(J^c; j, F)` of `θ(w)` (target `I^c`).
*Proof of what is proved.* (1) `pos_I(s) = ±s` and `μ` negates positions, so `τ(e_I) = e_{I^c}`. (2) `(J^c; j, F)` is a
configuration: `j ∈ J^c`, `a_p ∉ J^c`, `b_p ∈ J^c`, and its target is `(J^c ∖ ({j} ∪ {b_p})) ∪ {a_p} = I^c`; links and
blocks depend only on slots and colours, and `θ` preserves equality and adjacency, so admissibility and the trees agree.
(3) The connector `x_p` (a slot of the tree) lies in `I` iff it lies in `J^c` (`x_p ∈ {j} ∪ {a_q} ∪ {b_q}`), so the factor
`(−1)^{#{p : x_p ∈ I}}` agrees, and `∏ r_{c(p)}t_{c(p),c(x_p)}` agrees after relabelling the parameters by `θ`.
(4) `τ⋆(β(I; j, F))` is a reduced diagram (rotation by 180°) from `e_{J^c}` to `e_{I^c}` of the same bijection
`σ = ∏(a_p b_p)`, times the sign `(−1)^{#(same-colour black crossings)}` of `μ`; where 01 Thm. B.6 applies (no bad
triple: every colour at most twice, or cycle-free with multiplicities ≤ 3) it equals `β(J^c; j, F)`. (5) The Koszul signs
`κ` and the `μ`-signs: not proved to form a vertex gauge — **computed** (§1.4). For envelopes (two stacks, Koszul product,
`PROOFS.md` Prop. 6) `τ` exchanges the two stacks, so `D(S_J) ≅ τ(S_{J'})` with left word `J' = θ(P∖J)` read through the
order-reversing involution of the minuscule poset, i.e. `J' = w_0J`. ∎ (partial)

## L. Literature used, with what was checked

Two sub-readers read the arXiv TeX sources (session scratchpad, never executed); I re-read myself the statements marked (✓).
* **KIHRT, Webster arXiv:1309.3796** (✓ §6.2, Prop. 8.3, Thm. 8.11). Def. 4.3: a black strand is *violating* if it is the
  leftmost strand at some slice; `T^λ = T̃^λ/K`. Modules are right modules; `(n)` internal, `[n]` homological shift.
  Prop. 6.21 (`serre`): "The right Serre functor of 𝒞^λ_per is given by 𝔖 = 𝔑𝔖′" (full twist of the red strands times
  an internal shift). Prop. 8.3 (`fin-dim`), proof: for minuscule labels "T^λ-mod is a highest weight category. Any
  highest weight category with finitely many simples has finite homological dimension". Thm. 8.11 (§ Functoriality):
  "For a minuscule weights λ, we have a canonical isomorphism 𝔖L_co ≅ L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)]. … In particular,
  Ext^{4⟨λ,ρ⟩}(L_co, L_co) ≅ Hom(L_co, L_co)^*" — for the cyclotomic `T^{(λ,λ*)}`, two red strands. Cor. 5.23
  (`tilde-SS`): `T̃^λ` is standardly stratified (CPS sense); no finite-global-dimension statement for `T̃` in KIHRT.
  No statement relating left induction and right coinduction for `T̃` (Lemma 25.2 is new as far as the readers found).
* **Webster arXiv:1611.06541.** Lemma 2.34 (`lem:E-filtration`): "The data above define a graded triangular basis";
  Lemma 2.36 (`lem:stratification`): `Ext^i_{A/I_{>β}}(M,N) ≅ Ext^i_A(M,N)` (via Brundan Lemma 7.4); `thm:steadied`. No
  global-dimension statement.
* **Brundan arXiv:2305.05122** (✓ §11). Lemma 11.2 (`logs`): pd of a `Δ̄`-layer of type λ `≤ ℓ(λ) + d(λ)` if `A_λ` has
  finite graded global dimension `d(λ)`; Thm. 11.6 (`birdie`): unital, graded Noetherian on both sides, all `A_λ` of
  finite graded global dimension ⇒ finite graded global dimension. Lemma 7.2 (`previousl`): `Tor^A_m(1_iÂ, V) = 0` for
  `V` with a Δ-flag — the input of the homological epimorphism (24 Thm. 24.4, R24b). Standing assumption: `κ`
  algebraically closed.
* **Webster arXiv:2211.02099** (Coulomb branches II, §3; as reported): Lemma 3.5 asserts "if j = (j, j*), then the ring
  T̃^j has finite global dimension, so the simple L_0 has a finite length projective resolution", citing KIHRT Prop. 8.3,
  whose proof covers only the cyclotomic algebra. Def. 3.7 uses `∩ = ∪^*[−m](−m) = ∪^![m](m)` "by [KIHRT, Thm 8.11]" for
  the *cylindrical* algebra — the closest statement to Theorem 25.6 found; not for `T̃`, and justified there only by the
  cyclotomic theorem.
* **Lauda–Vazirani arXiv:0909.1810 Thm. 2.2** (as reported): for KLR algebras (no red strands)
  `Ind_{ν,η}(A ⊠ B) ≅ coInd_{η,ν}(B ⊠ A)` up to shift, by a "bump function" on the longest shuffle and a leading-term
  argument — the model for Lemma 25.2 (which adds red strands and uses a Bruhat filtration instead of their dimension
  count for finite-dimensional modules).
* **Stratifying ideals.** Cline–Parshall–Scott, Mem. AMS 591 (1996) Rmk. 2.1.2; Santana–Yudin arXiv:1409.5989 Prop. 2.3
  (finite-dimensional algebras); Hermann arXiv:1411.0836 (one direction); Lemma 25.4 is proved here for any ring.
* **Finite-type KLR algebras** have finite global dimension (Brundan–Kleshchev–McNamara arXiv:1210.6900, App.; Kato;
  McNamara) — not needed for the route of Prop. 25.5, which uses only the top stratum.
* Not found anywhere: a relative Calabi–Yau, Gorenstein or Serre-duality statement over the non-cyclotomic `T̃`; any
  statement that `RHom_{T̃}(L, T̃)` is concentrated in one degree.

## 3. Status

**Proved here (complete arguments; not yet refereed — one internal pre-referee read, no fatal error, its repairs G1–G4
and cosmetic points applied).**
* Lemma 25.1 (Bruhat support of products in the KLRW basis) — any KLRW algebra.
* **Lemma 25.2** (left induction ≅ right coinduction: `T̃e^i_L ≅ Hom_B(e^i_RT̃, B)` as left modules, twisted by an
  automorphism `φ` of `B` on the right) — any KLRW algebra, any colour.
* Cor. 25.3 (`Ext_{T̃}(M, T̃e(t)) = 0` for `e_-M = 0` and `t` with leftmost strand black; mirror statement).
* Lemma 25.4 (homological epimorphism `A → A/AeA` ⇒ `AeA` stratifying), any ring.
* **Theorem 25.6 (self-duality, Conjecture 24.22) for every minuscule pair**, characteristic 0, given the literature:
  KIHRT Thm. 8.11 and Prop. 8.3 (`fin-dim`); the homological epimorphism `T̃ → T^+` (24 Thm. 24.4); Prop. 25.5
  (= 24 Lemma 24.23); the basis theorem for two red strands.
* **Corollary 25.7 (linearity of the cup's minimal resolution at every type) for every minuscule pair**, characteristic
  0, given in addition Theorem 24.2 (positivity, Webster) and Prop. 24.6; via the Tor argument of 24 Lemma 24.21 and Prop.
  24.19. It does not use that the brane resolves `L`.
* Remark 2.8.1 (the mechanism for any red labels: `RHom_{T̃}(M, T̃) ≅ RHom_{T^λ}(M, T^λ)` for perfect `T^0`-modules `M`,
  given the homological epimorphism); Remark 2.8.2 (concentration in one degree is automatic for `pd ≤ N`; not for `L`).
* Prop. 25.8, parts (1)–(4): configurations, coefficients and diagrams of the dual envelope (diagrams where 01 Thm. B.6
  applies).

**Proved from the literature (a chain assembled here):** Prop. 25.5, `pd_{T̃} L < ∞` (Webster 1611.06541 Lemma 2.34 +
Brundan 2305.05122 Lemma 11.2 + KIHRT Prop. 8.3; = 24 Lemma 24.23).

**Computed.**
* sl_4 ω_2 whole brane, all 180 states: the brane resolves `L`, its `⋆`-dual resolves `L⟨−8⟩` (mod p at parameters 1,
  over ℚ at random parameters) — a complete finite verification of (SD) for that brane.
* D_4 ω_1, D_4 ω_3, sl_5 ω_2 whole branes: all cup states (also at random parameters for D_4 ω_1, sl_5 ω_2) and 18
  random states each: as predicted. Larger branes: §1.2 table.
* Envelope duality `D(S_J) ≅ τ(S_{w_0J})`: fibre level at all states of sl_4 ω_2; chain level (signs a vertex gauge) in
  the cases of §1.4. Gluing maps: dual = brane's up to scalars at most components.
* Lemma 25.2's ingredients (closure of `M_rest`, Gram triangularity, `φ = id` on generators) in 4–5 small algebras
  (`25_indcoind.py`), 0 failures.

**Open / not done.**
* Prop. 25.8 part (5): that the Koszul and mirror signs form a vertex gauge in general (computed only). Not needed for
  Theorem 25.6.
* The literature inputs were read in the TeX by the sub-readers and, for KIHRT Thm. 8.11 / Prop. 8.3, Brundan §11, by me;
  KIHRT's basis theorem for `T̃` (Prop. 4.16) and Webster's Lemma 2.34 data were not re-read by me (24 and R24b did).
* `gl.dim T̃ < ∞` (stronger than Prop. 25.5): asserted by Webster 2211.02099 Lemma 3.5 with an inapplicable citation;
  not needed.
* Koszulity of `T̃` (other simples) remains open; so does the geometric model of 23.
* The whole-brane test for sl_6 ω_3 (10 240 projectives) was not run (estimated millions of klrw products per state);
  21 §13 has the numerical shadow (palindromic minimal model, envelope duality as reversed `h`-sequences).

**Failed attempts / not used.** Route (a) (structural, via 20's uniqueness) needs the vanishing of 20's obstruction groups,
computed only — superseded by route (b). Route (c) (Koszul over the centre) gives the wrong degree (`N`, Remark 2.8.2).
