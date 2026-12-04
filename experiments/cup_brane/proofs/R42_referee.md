# R42 — referee report on 42 (preparation of D_6 ω_6)

## RESUME NOTES

CURRENT STATE (2026-12-04 03:23 PST, machine clock; an earlier version of this note carried a guessed time "02:40"
written at about 02:17 — corrected): **DONE.** All sections written. Nothing of mine is running (the last job, the
sample-1 idempotent re-run stuck in type 25178, was stopped by me at 03:22 and its log renamed to say so).
How to resume: nothing to resume. Optional follow-up: the 3 unchecked sample-1 idempotent types (Q3 i) with more
memory and time: `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 6 --timeout 7200 --log
proofs/checks/R42_logs/klrw_idem_p1of2_rerun.log -- sage -python proofs/checks/R42_klrw.py idem --part 1/2`.
Original plan: (1) predictions file `checks/R42_data/pred_R42.txt`; (2) `R42_klrw.py` (own klrw builder,
exact: idempotent sample incl. multiplicity 2; relation blocks W/D/C/S from the pilot with my seed; rank over Q of the
products); (3) `R42_stage1.py` (own comparison of 42's outputs with stored relations: D5_w5, D6_w1);
(4) QD robustness (done instead with my own code over all whole states, `R42_runsum.py`); (5) production smoke test;
(6) housekeeping script (`R42_house.py`).

---

## Verdict

**May the production run start as planned? Yes, after these fixes** — all small, none mathematical: (1) a per-block
failure flag at W and D blocks (now a failed guard stores wrong rows without a mark), (2) atomic writes and "idempotent
files complete" as the precondition of the relation stage, (3) a durable output root instead of the session scratch
folder, (7) launch settings: a part timeout well above ≈ 37 h and `--mem-gb` ≈ 6 (a 100-type chunk of complement types
should peak near 3.5–4 GB; 42's 2.6 GB was measured on 33-type processes). Recommended with them: (6) record the rank of
`x̄` mod `P`, and run a short first idempotent part with the present `42_idem.py` and look at it (repair 11).

**The mathematics is right.** Thm 42.2 (the idempotent of every `K = 0` complement type is the unit of the `κ_T`
factor of `A_0`, multiplicity 2 included, with a sound mod-`P` certificate — sound because (Y-i) holds, which 42 should
say), Prop. 42.1 and Prop. 42.3 are correct; 42's explanation of the `Q = 4` failure is right as the main effect, and
8 value sets suffice at all 22 764 whole states in my test (with 6, 143 states fail in my draw — an effect 42
missed; my prediction that 6 would do failed).
**The computation is right where I checked it, exactly:** my own klrw construction confirms 42's idempotents and
relation blocks of every kind (sample sizes and counts in Q3 (i), (ii); no failure); my own comparison confirms 251 690
reproduced stored blocks; 42's present code, run as production would run it on the 100 pilot types, reproduces all
32 030 pilot blocks exactly over ℚ; the cost (≈ 111 CPU-h, ± 7 %) and the skipped-block count (105 868, 1.1 %) are
reproduced. What remains modulo one prime (R39 E1) is said plainly in 42 except in three places (Q4); the exact
certificate is a later stage and needs exact idempotents first (repair 5) and must not be 39's verification (repair 9).

## Findings by question

### Q1. Theorem 42.2, Propositions 42.1, 42.3 — [checked by reading, line by line]

**Facts used, and their status.** 30 Thm 30.1(d′) (`Hom(P_V,P_W)_d = 0` for `d < 0`, `= δ_{VW}κ` for `d = 0`, for the
self-dual indecomposables), graded Krull–Schmidt and freeness of `K_0` (30 Thm 30.1(b), 40 §0′.3), 26 Lemma 26.2
(`G_st = Σ_D q^{δ(D)}H_D`, `H_D ∈ 1 + q²ℕ[[q²]]`), 38 Cor. 38.7′ ("no coset with `δ < k`" ⇒ `{Φ_D : δ(D) = k}` is a
basis of `Hom_k`; I re-read its statement, 38 line 727). All are theorems in exactly the cited form (R35b §2.0's table
covers the same list; I agree with it). Nothing about canonical bases is used.

**Theorem 42.2 — correct as stated.**
* (a) `K(x) = 0` ⇔ all `c_W(q)` constant: if some `c_W` had a term `q^k`, `k ≠ 0`, it has `q^{−k}` too (bar
  invariance) and `c_W(q)²C′_WW` contributes `q^{−2|k|}` with a positive coefficient; so the lowest exponent of `G_xx` is
  `−2K`. With `K = 0`, `G_xx ∈ ℕ[[q]]` has no negative power; every `H_D` has constant term 1 and non-negative
  coefficients, so no coset has `δ < 0` and `#{δ = 0} = [q^0]G_xx = Σ_{V,W}c_Vc_W[q^0]C′_VW = Σc_W²` (with `c_T = 1`).
  Cor. 38.7′ with `k = 0` gives the basis. `End_0 = Π Mat_{c_W}(κ)` because (d′) makes degree-0 maps block-diagonal in
  any Krull–Schmidt decomposition and `End(P_W)_0 = κ`. Correct.
* (b) An idempotent of a product is a tuple of idempotents; the image is `⊕ P_W^{rk e_W}`; `≅ P_T` forces `e_T = 1`,
  `e_W = 0`. Unique. The claimed equalities with 35's / 39's idempotents follow from uniqueness (each is an idempotent of
  `A_0` with image `≅ P_T` by its own refereed theorem). Correct. It **requires `c_T = 1`** (R35b §5 point 2), which 42
  checks (10 184/10 184) and states.
* (c) First half: `a = αg_T`, `ab` factors through `P_T`, and `Hom(P_T, P′_y)_0 = 0` needs both (Y-i) and that all
  summands of `P′_y` are unshifted — that is what `Y_1` (= `K(y) = 0`) provides. For `y ∉ Y_1`: `g_T(bc) = g_T(bc)g_T`
  because `g_T` is central and `bc ∈ A_0` — the text writes this step without the word "central"; it is right. A
  non-zero scalar would split `P_T` off `P′_y` in degree 0, against (Y-i). Second half (with (Y-ii) and full `Hom_0`):
  correct (columns `b` resp. products `bc` span the `W`-block).
* (d) correct.
* **The rank certificate** — correct, and its logic is tighter than the text says: the computed matrix is the
  reduction mod `P` of `a_i ↦ (a_ib)` composed with evaluation, so `rank_P ≤ rank_ℚ`; (c) gives `rank_ℚ ≤ n_0 − 1`;
  equality forces the computed kernel to be the reduction of the rational kernel `κg_T`; `μ ≢ 0` (checked) makes the
  `γ_D` `P`-integral, so `γ mod P` is exact. **One point the text does not make, and which matters:** the certificate is
  sound only because (Y-i) holds. With early stopping (the code stops as soon as the rank reaches `n_0 − 1`) and a
  hypothetical failure of (Y-i), the computed one-dimensional kernel could be `κε_W` for a factor `W` with `c_W = 1` whose
  state was not yet visited (`Ann` with subsets `B_y` is a left ideal of `A_0`; a one-dimensional left ideal is the unit
  line of a one-dimensional factor) — a wrong idempotent with a valid-looking certificate. (Y-i) is automatic for whole
  `W` and is the exact "no cycles" computation of §2.1 for complement `W`; so the construction is sound **as run**, but
  "no cycles" is a hypothesis of the certificate, not a side remark, and production should re-assert it per type.
* **Is the formula's idempotent the right one, also at multiplicity 2?** Yes: it is the unit of the `κ_T` factor, the
  unique idempotent with image `P_T`; no splitting pair, no recursion. My exact klrw checks (Q3(i)) confirm it on a new
  sample including multiplicity 2.
* **Consistency with R35b §5.** Point 1 (multiplicity ≥ 2: only the pairing-matrix idempotent is canonical) — 42.2(b) is
  the same statement in a shorter form. Point 2 (`T` itself must occur once) — required and checked. Point 3 (shifted
  summands in `P′_x`: no canonical idempotent) — 42 excludes these 14 types and Prop. 42.3 agrees. Point 4 (shifts only
  in `P′_{s_V}`) — 42 handles them by the two-sided condition, which needs no hypothesis on `δ(x → y)`. Point 5
  (existence of a non-zero sandwich with shifts) — not needed for the idempotent; for the **arrows** at complement ends
  see the next item. Consistent throughout.
* **Remark (a strengthening 42 does not state).** For every arrow `T — U` with `K(x_T) = K(x_U) = 0`, Rule SHORT is
  defined *by a theorem*, not only "computed 35 843/35 843": `min δ(x_T → x_U) ≥ 0` by (d′); all `δ` have one parity
  (26 Lemma 26.4) and `Hom_1 ≠ 0` forces it odd, so `min δ = 1`; by Cor. 38.7′ (`k = 1`) the `δ = 1` push–pulls span
  `Hom(P′_{x_T},P′_{x_U})_1`, hence their sandwiches span `Hom(P_T,P_U)_1 ≠ 0` and one is non-zero. Likewise "exactly one
  `δ = 1` coset" at whole arrows follows from `[q¹]C′ = 1` (29's log) and Cor. 38.7′. So the two `assert`s in
  `42_rel.Pipe.arrow` cannot fire on the production types (only through a false zero of the evaluation, probability
  negligible).

**Proposition 42.1 — correct.** The run subalgebra is the image of the nil-Hecke algebra (`ψ_i/r_c ↦ ∂_i`): `ψ_i² = 0`,
braid relation without correction for three strands of one colour, `x_pψ_i − ψ_ix_{s_i p} ∈ {±r_c, 0}`. (i) Matsumoto;
(ii) `∂_{w_0}y^δ∂_{w_0} = ∂_{w_0}` (standard, from `∂_{w_0}(y^δ) = 1` and symmetry of `∂_{w_0}f`) gives `e_k² = e_k` with the
factor `r_c^{−ℓ}` exactly as written; (iii) as stated. The operator argument is an identity in `A` because the polynomial
representation is faithful. Independent confirmation: my klrw construction uses a *different* reduced word of `w_0`
for `k = 3, 4` (`s_2s_1s_2`, `s_1s_2s_3s_1s_2s_1`), every run-4 `g_s` I built is idempotent exactly, and with these
words every relation row and idempotent of 42 that I checked holds exactly (Q3(i), (ii)).

**Proposition 42.3 — correct, with a cleaner proof available; not implemented.** `J` (maps factoring through
`add{P′_y⟨k⟩}`) equals the kernel of the `(T,T)`-corner map `π: A_0 → End(P_T)_0 = κ`: π is multiplicative because a
degree-0 composite `P_T → R → P_T` through the other summands `R` is a non-isomorphism (else `P_T` would be a degree-0
summand of `R`; shifted copies `P_T⟨k⟩`, `k ≠ 0`, compose through a negative degree) hence 0; `ker π ⊆ J` since the
off-corner parts factor through `R`; `J ⊆ ker π` by (Y-i) for all shifts. So `A_0/J ≅ κ`, `rad ⊆ J`, and any idempotent
`e` with `π(e) = 1` and `Ae` indecomposable has image `≅ P_T` directly (`P_T → P′_x → P_T` is the identity) — the
conjugacy-of-lifts argument is not needed. Dickson's criterion mod `P` is valid since `P > dim A_0` (traces of powers
of `L_a` vanish ⇒ nilpotent when the characteristic exceeds the size). Status as 42 says: proved, not implemented, the
14 types skipped.

### Q2. The engine, the diagonal-block failure, and the guards

**The walker is a correct computation of base-point values — [checked by reading `42_lib.Eng`].** With 39's
composition rule `C[σ∘π](g) = A[π](g∘σ)·B[σ](g)` ("first A then B"), induction gives
`(F_1⋯F_m)[σ_m∘⋯∘σ_1](e) = Π_i F_i[σ_i](σ_m∘⋯∘σ_{i+1})`, and the walker's update `S′[h∘σ] += S[h]·F[σ](h)` processed
right to left realises exactly this (I checked `letter`: a same-colour crossing gives `h ↦ h` with `1/(y_k − y_{k+1})` at
`h` and `h ↦ h∘τ` with the negative — the Demazure operator; a different-colour crossing is the identity of `G` and
multiplies by `Q` at `h` when it goes down; a dot multiplies by `y` at `h`; red–black as in 01 Def. A.2). Starting from
`{g: 1}` and re-keying by `g^{−1}` gives the operator at the point `g`. The class sums over `hS_s` give the operator on
`M_s`, which determines `g_sAg_t`-elements (faithfulness of `V` and Artin's independence of the distinct coset actions).
Evidence that the code does what the formula says: 42's comparisons with 39's engine; the reproduction of 251 690
stored blocks (Q3(iii), my comparison); my exact klrw checks (Q3(ii)).

**Which functionals are computed, per block kind** [checked by reading `42_rel.py`, `42_idem.py`]:

| object | functionals | what must be separated | guard in the code | per-block record of a failure |
|---|---|---|---|---|
| W (`T ≠ V` whole) | class coefficients at the base point, at the `b` classes of the `δ = 2` cosets (matrix `N`), `Q` value sets | `B_2(T,V)` (basis `Ψ_D`) | `N` invertible mod `P` at every value set; coordinates equal at all value sets; then `x = cN^{−1}` is the true coordinate vector mod `P` | **none** (only a run statistic "COORDINATES NOT CONSTANT or N singular"; the block is stored with **zeroed coordinates** and wrong rows) |
| D (`T = V` whole) | as W for the `Ψ_D` part; identity components at points `(g, q)`, `g` random, for the run-sum part | `B_2(T,T)` (`Ψ_D` and `e_1(R)g_T`) | the run-sum system must have full column rank (`lsq_mod` returns `None` otherwise) | only `idsame` and the shape `#rows = k − bfull` can be read off; the statistic "NOT A LINEAR FORM" is not per block; rows **stored with zeroed run-sum coordinates** |
| C, `T ≠ V` | all class coefficients at the base point (more points if short), random projection to `[q²]C′ + 8` | `B_2(T,V)` | rank `= [q²]C′` (a proof mod `P`: `rank_P ≤ rank_ℚ ≤ dim B_2`) | `cert` per block ✓; `rmod` when reconstruction fails ✓ |
| C, `T = V` | all classes at `e` + 5 random `g` (+4·round more) | `B_2(T,T)` incl. `s_c g_T` | same certificate | ✓ |
| idempotent | class coefficients of `Φ_{D_i}b` (resp. `Φ_{D_i}bc`) at the base point, randomly projected | `A_0` modulo `Ann` | rank `n_0 − 1`, `a² = μa` | per type ✓ (`cert`) |

So **every block kind has a guard that turns an under-determined evaluation into a detected failure; none can be
silently wrong modulo `P` when its guard passed** (W: `N` invertible ⇒ coordinates unique, and the 2-path lies in the
span of the basis by Thm 38.2 / Cor. 38.7′; C: the rank certificate; D: `N` plus full column rank of the run-sum system).
But at W and D blocks a failed guard is recorded only as a counter in `meta.stat`, the block is stored anyway with
coordinates set to zero, and nothing in the block's record says so. `42_prod.py status` would flag the counter
(`BAD` contains "NOT "), but not *which* blocks; the stored rows of those blocks are wrong. My `rel_D6_w1_vs36_Q4`
comparison shows exactly this: 100 wrong D blocks stored with relation rows. **Fix before production** (repair 1).

**The failure of P4/P5 and its explanation (42 §4.3) — the proof is right, but incomplete; [verified independently].**
The argument (the runs of colour `c` cover its strands, so `Σ_R e_1(R)` over the runs of colour `c` is `G`-invariant, its
column depends on `q` only, and 6 such columns live in a `Q`-dimensional space) is correct and explains the loss of
`6 − 4 = 2` dimensions. What it misses: **the start points `g` are random and few** (`ng = ⌈max(3R+8, 2k+8, 40)/Q⌉`, i.e.
5–12 points), and a colour whose strands are split into several runs contributes further `q`-only directions whenever
the sampled `g` do not separate its non-trivial isotypic part — e.g. for colours 2 and 5 (two strands, two singleton
runs) the difference of the two run sums is `±(q_0 − q_1)·sgn(g_c)`; if all sampled `g` have the same `g_c`, it is one
more `q`-only column. My exhaustive test (`R42_runsum.py`, all 22 764 whole states, my random points and value sets,
42's point counts; log `R42_logs/runsum_all_whole.log`, exit 0):

| `Q` (value sets for D) | run-sum columns of full rank | rank `= #runs − max(0, 6 − Q)` exactly |
|---|---|---|
| 4 | 0 / 22 764 | 22 754 (10 lose a third dimension) |
| 5 | 0 / 22 764 | 22 722 (42 lose a second dimension) |
| 6 | **22 621 / 22 764 (143 fail)** | 22 621 |
| 8 | **22 764 / 22 764** | 22 764 |

(the 143 failures at `Q = 6` disappear with another draw of the points: the cause is the points, not the states.)
So: 42's explanation is the main effect; my prediction PR4 "at `Q = 6` every D block holds" **failed** (143 of 22 764),
which shows the second effect; **8 value sets suffice at every whole state of `D_6 ω_6` with 42's point counts** in my
draw — a margin of 2 over the colour count, which is what absorbs the sign-type coincidences. (Heuristic, not a
theorem: with margin 2 a failure needs three such coincidences at one state, each of probability about `2^{−(N−1)}`
or `3^{−(N−1)}` for `N ≥ 5` start points — an expected number of failing states in all of `D_6 ω_6` well below 1.
The C blocks with `T = V` heal themselves — a failed certificate adds start points, which removes exactly these
coincidences — the D blocks do not.) In production, a residual
failure would be caught by the `lsq_mod` guard (and then needs the per-block flag of repair 1 to be found and re-run).
Recommended (repair 4, can wait): on a guard failure at D, add points and retry, as the C blocks already do.

**Can the same defect corrupt off-diagonal or complement blocks silently?** No, given the guards: for `T ≠ V`,
`Hom(P_T,P_V)_0 = 0`, so `B_2(T,V)` contains no (central degree-2) × (degree 0) element — the `q`-only directions
`s_c·a_0` do not exist there; W blocks are protected by `N`, C blocks by the certificate (the 18 048 C certificates that
held in the pilot are valid proofs mod `P`). For C blocks with `T = V` the `q`-only part is `span{s_c g_T}` (dimension
6, central degree-2 elements times the unit of `End(P_T)_0 = κ`), which is why they lost exactly 2 at `Q = 4`; at
`QD = 8` the 37 pilot blocks hold, and failures add points automatically and are flagged per block.

**What the guards do not cover** (all mod-`P` statements): a *wrong rational reconstruction* (R39 E1) — see Q4.

### Q4. Everything is modulo one prime: said plainly? Is the storage enough for an exact certificate? — [checked by reading]

**Said plainly — mostly yes.** 42 tags the idempotent coefficients "exact mod `P`", their lifts "rational
reconstruction [probabilistic]", the pilot "[certificates exact mod `P`, W/D coordinates by rational reconstruction]",
and separates the klrw checks as "[computed, exact at parameters 1]". Three places overstate or mislead:
(a) §7 calls `X` "the exact coordinate matrix `X` (rationals …)" — it is the rational reconstruction of a mod-`P`
solve, exact only if the reconstruction is right (the next sentence of §7 says so; the adjective should go);
(b) §5.3 / §5.2 stage (6) plans "verification (39's `39_verify.py`: `d² = 0` in the evaluation form …)" — R39 E1 showed
that this re-check, modulo the same prime, **cannot** detect a wrong reconstruction; 42 did not read R39 (its resume
notes say so). Stage (6) must be an exact certificate in the sense of R39 Prop. C / front 41 (integer points, rank
bound), not 39's verification; (c) "W blocks: `rank X = b`" is computed over ℚ on the reconstructed `X`; R39 Prop. A
needs the rank of `x̄` **mod `P`** — at `sl_7 ω_3` R39 could deduce it by Hadamard because `b ≤ 10`; at `D_6 ω_6`
`b` reaches 21 (W) and `b + #runs` 92 (D), so Hadamard no longer gives it. Record the rank mod `P` (cheap; repair 6).

**Is the stored data sufficient for an exact certificate afterwards (R39 Prop. C, front 41)?** The certificate needs,
per block, the explicit 2-path elements, the number `b = [q²]C′_TV`, and the candidate rows; then an exact evaluation at
integer points with a rank bound. 42 stores: middles; `b` (C) / the coset count and `bfull` (W, D) — `[q²]C′` itself is
in the Cartan output; the rows as rationals; the arrow cosets `d` per run; the idempotents' `γ_D` and `D` per run. That
is enough to rebuild every element and to run 41's method — **with four provisos**:
1. **The idempotents must be certified exactly first.** The `γ_D` are reconstructions. A wrong `γ` makes `g̃_T`
   a non-idempotent, and an exact certificate of `Σ r_U Z̃_TU Z̃_UV = 0` with the wrong `Z̃` proves nothing about the
   true arrows. Needed: for every one of the 10 170 types, `g̃² = g̃` and `g̃b = 0` exactly — e.g. exact evaluation at
   integer points where the evaluation is injective on `A_0` (rank `n_0`) and on the relevant `Hom_0` (both checkable
   by a rank mod a prime), or klrw (my klrw rate: seconds to minutes per type).
2. **D blocks and C blocks with `T = V` need at least 6, better 8, integer value sets** — one orbit loses the colour
   sums (Q2; 41 uses 8 orbits for exactly this reason). The mod-`P` "points" 42 stores (`pts`, `proj`) are useless for
   the exact pass (they are random residues); harmless.
3. **Blocks stored with `rmod`** (reconstruction failed) have no rational candidate; they must be recomputed exactly.
   Production must count them (it does: "not reconstructed" is flagged).
4. **Blocks whose W/D guard failed** are stored with wrong rows and no per-block flag (Q2) — they must be identifiable.
So the storage is sufficient in kind, provided repairs 1 and 5 are made; the exact certificate itself is a separate
stage (and will not be cheap at 9.6·10⁶ blocks — 41's rate at `sl_7 ω_3` should be measured on the pilot first).

### Q3 (i), (ii). Exact checks in klrw with my own code — [verified independently]

**Method** (`R42_klrw.py`; no 42_* import; `klrw` read-only, run with `sage -python`; predictions PR2, PR3 in
`R42_data/pred_R42.txt` written first, SHA-256 `a9620523…6ed9c` printed at the head of every log). My own element
construction at parameters 1 (17 strands, the cover state of 29): divided-power idempotents `g_s` with **my own reduced
words** of `w_0` for runs of length 3, 4 (`s_2s_1s_2`, `s_1s_2s_3s_1s_2s_1`), dots `x^δ`, push–pulls `Φ_D` built from
`R32_lib.double_cosets` (my enumeration, sorted by `(δ, d)`), the complement idempotent `g = Σ γ_D Φ_D` with 42's stored
`γ_D` and `D`, arrow elements `Z = g_T Φ_d g_U` with 42's stored cosets. The samples were drawn with my seeds (20421,
20422; `R42_sample.py`) from 42's **data** (the pilot sets' 5755 idempotents; the repaired pilot's blocks, pilot0–2
overridden by pilotD, pilotS as 42 §4.3 prescribes), excluding the 10 idempotent types and 17 blocks 42 checked itself.

**(i) Idempotents.** Per type: my `δ = 0` self cosets of the source = 42's list `ds`, and `#ds = 1 + Σ c_W²`; `g ≠ 0`;
`g² = g` exactly; `g` central in `A_0` (`gΦ_D = Φ_Dg` for every `δ = 0` coset); `gΦ_D ∈ ℚg` for every `D` (so `g` is
the unit of a one-dimensional factor); the class test (`min δ(x → y_W) ≥ 0` and `g b = 0` for every `δ = 0`
push–pull `b` to the state of each whole summand; `g b c = 0` for complement summands, capped at 4 × 4 products);
controls: one `γ_D + 12345` → not idempotent, and `g_x − g` → fails the class test.
Results: **every check True at every type, both controls detected at every type**:
* sample 2 (`klrw2_idem.log`, exit 0, 2443 s): **24 / 24** types — 12 with a multiplicity-2 summand (`n_0` = 24–68,
  `g` with up to 10 terms in klrw's basis; 351 products `g b`, 729 products `g b c`) and 12 with multiplicity 1
  (`n_0` = 2–32);
* sample 1 (`klrw_idem_p0of2.log`, exit 0): 4 types (2 multiplicity 2, 2 multiplicity 1), all True. The other half
  is **not checked**: the first attempt was killed by its 3 GB limit inside type 25178 (multiplicity 2, `n_0` = 28)
  after 3 types had passed (`klrw_idem_KILLED_mem3GB_at_type25178.log`); the re-run at 5 GB was stopped by me inside
  the same type after 19 min, to hand back (`klrw_idem_p1of2_mem5GB_STOPPED_by_me_type25178_too_slow_for_handback.log`).
  Types 25178, 24544, 29824 are therefore unchecked; 22911 passed in both stopped logs but is not counted.
  The slowness is of my klrw products at that type, not a finding about 42.
So **28 idempotent types verified exactly** (14 with a multiplicity-2 summand), none failed.

**(ii) Relation blocks.** Per block: the middles equal `{U : T–U, U–V arrows of 29}`; every stored whole–whole
coset is my unique `δ = 1` coset (and `min δ ≥ 1`); every stored complement-end coset is a `δ = 1` coset; every arrow
element non-zero and homogeneous; **every stored relation row vanishes exactly**; the rank over ℚ of the `k` products
`= k − #rows` (rows independent, hence the stored rows span the whole relation space) **`= [q²]C′_TV` of 42's Cartan
file**; control: the first row with its first non-zero coefficient + 1 must not vanish.

| sample | W (of which with a complement middle) | C, `T ≠ V` (CT / CV / CC) | D | C, `T = V` | with a multiplicity-2 type | all checks |
|---|---|---|---|---|---|---|
| 1 (seed 20421) | 7 (3) | 8 (3 / 3 / 2) | 2 | 1 (`k` = 16) | 4 of the 18 | **18 / 18**, every check True |
| 2 (seed 20422) | 48 (24) | 68 (24 / 24 / 20) | 10 (`k` = 16–88; 3 with a multiplicity-2 middle) | 6 (`k` = 15–63; 3 with a multiplicity-2 type) | 38 of the 132 | **132 / 132**, every check True |

(Logs: sample 1 `klrw_main.log`, `klrw_D.log`, `klrw_S.log`; sample 2 `klrw2_main_p0of2.log`, `klrw2_main_p1of2.log`,
`klrw2_D.log`, `klrw2_S.log`; all "# watchdog: exit 0".)
The control was "False" (the modified row still vanishes) at 18 of the 116 main blocks of sample 2 (W 10, C 8), and at
1 W block of sample 1. This
is not a failure: since the stored rows span the full relation space, the modified row vanishes iff the unit vector
`e_j` lies in the row space, i.e. iff the 2-path through middle `j` is itself zero (e.g. `k = 1` blocks with one
relation). `R42_ctrl.py` (exact, from the data alone) predicts exactly these 18 blocks, part by part (part 0: W 4,
C 3; part 1: W 6, C 5; sample 1: W 1 — equal to the logs; log `R42_logs/ctrl_explained.log`). The control is
informative at the other 92 main blocks of sample 2 (6 have no relation) and at the 14 others of sample 1, at all D
and `T = V` blocks, and detected the change every time. (A weakness of my control design, noted rather than repaired after the fact.)

### Q3 (iii). The pipeline reproduces stored relation spaces — [verified independently]

`R42_stage1.py` (own code, no 42_* import: own exact RREF over ℚ with Fractions, middles compared, the block sets
compared in both directions, a control of one stored coefficient + 1 in 2 % of the blocks with `0 < #rows < k`),
42's output files against the stored relation files (predictions PR1 written first; logs `R42_logs/stage1_*.log`,
all "# watchdog: exit 0"):

| 42 output | stored file | blocks | equal over ℚ | missing / extra | controls detected |
|---|---|---|---|---|---|
| `rel_D5_w5_vsR31` (all 1630 first types) | `R31_data/rel_D5_w5` (klrw products) | 138 220 | W 124 072, D 1554, C 12 594 — **all** | 0 / 0 | 300/300 |
| `rel_A5_w3_A5_w3_all_handback` (hand-back code, all 1120) | `R31_data/rel_A5_w3` (klrw products) | 79 784 | W 64 650, D 1003, C 14 131 — **all** | 0 / 0 | 300/300 |
| `rel_D6_w1_vs36` (400 first types) | `36_data/rel_D6_w1` | 26 949 | W 26 549, D 400 — **all** | 0 / 0 | 300/300 |
| `rel_D6_w1_vs36_Q4_QD8` (100) | `36_data/rel_D6_w1` | 6737 | W 6637, D 100 — **all** | 0 / 0 | 118/118 |
| `rel_D6_w1_vs36_Q4` (100; the failing `Q = 4` run of 42 §4.3) | `36_data/rel_D6_w1` | 6737 | W 6637 equal; **D 0/100 equal** (as 42 says) | 0 / 0 | 118/118 |

So 42's claim (c), "the pipeline reproduces the stored relation spaces on four cases, 286 877 blocks", is confirmed
for the files on disk (138 220 + 79 784 + 26 949 + 6737 = 251 690 blocks compared by me; the `sl_7 ω_3` comparison
against 39's own output I did not redo). Two cautions: (1) the reference for `sl_6 ω_3` and `D_5 ω_5` is the stored
klrw relation set, for `D_6 ω_1` 36's refereed relations — all three independent of 42's engine; (2) the last row
shows that a run whose evaluation is under-determined **still writes relation rows for the failing blocks**, and that
nothing in the block records marks them (see Q2).

### Q5. Production plan, cost model, checkpointing, memory, the 14 skipped types

**Cost model — [verified independently]** (`R42_cost.py`, reads 42's pilot outputs only; log `R42_logs/cost_model.log`,
a run of a few seconds without the watchdog). Per first type, with the D and `T = V` blocks replaced by their `QD = 8`
re-runs:

| stratum | types | pilot n | mean s / type (sd, s.e.) | CPU-h (pilot means) | CPU-h (size-adjusted) |
|---|---|---|---|---|---|
| whole | 22 764 | 60 | 9.0 (6.8, 0.9) | 56.6 | 50.5 |
| complement, multiplicity 1 | 9692 | 30 | 17.5 (9.4, 1.7) | 47.1 | 47.7 |
| complement, multiplicity 2 | 478 | 10 | 54.9 (26.5, 8.4) | 7.3 | 6.5 |
| **total** | 32 934 | 100 | | **111.0** (± 7.4 at one s.e.) | **104.8** |

42's ≈ 111 CPU-h is reproduced. "Size-adjusted" scales each stratum's time per 2-path by the population's mean number
of 2-paths (from 29's arrows): the pilot's whole types have 12 % more 2-paths than the population (mean 668 vs 597),
its multiplicity-2 types 11 % more, so the pilot slightly overestimates. The pilot ran 3 processes on a shared machine,
so the times are upper-side, as 42 says. The 14 `K > 0` types are not in the model (they have ≈ 3× the population's
2-paths; ≈ 1.1 % of the blocks). The whole estimate rests on 100 first types; the standard errors above are the honest
uncertainty (≈ ± 7 %), not the sd of the strata.

**Driver, chunks, checkpoints — [checked by reading `42_prod.py`]** The design is right: chunks of 100 first types,
**each in a fresh subprocess**, a chunk is skipped if its output exists, so an interruption (sleep, kill, reboot) loses
at most the chunk in progress of each part (≈ 10–15 min for a whole chunk, ≈ 30 min for a complement chunk, up to
≈ 1.5 h for a chunk dense in multiplicity-2 types). Defects:
(a) **the default root is the session scratch folder** (`<scratch>/42_parts/prod_D6_w6`), which a reboot or routine
cleanup can clear — ≈ 37 h of work at risk (repair 3);
(b) **writes are not atomic** (`L.jdump` writes the `.gz` in place): a kill during the write leaves a truncated file
that `run` then treats as done (it exists) and on which `status` and the merge crash; for the idempotent stage, a
truncated checkpoint makes `--resume` crash and the whole part restart from nothing (repair 2);
(c) **the relation stage checks only that the idempotent files exist**, but `42_idem.py` writes a partial file every
200 types: a relation chunk started before the idempotent stage has finished (or after an idempotent part crashed)
skips its first types ("first type skipped (an idempotent not built …)") — `status` flags the counter, but the chunk is
never re-run because its output exists (repair 2);
(d) `run` stops a part at the first failed chunk (SystemExit): with 3 parts, a single failure idles a third of the
run until someone looks (repair 12, optional);
(e) `caffeinate -i` prevents idle sleep only, not a closed lid or a reboot — acceptable given the checkpoints, once (a)
is fixed;
(f) the watchdog's `--timeout` applies to a whole part (≈ 37 h at 3 parts, longer on a shared machine); 42 gives no
value; a too short timeout kills a part mid-chunk (recoverable, but wasteful) (repair 7);
(g) the seed is fixed (no `--seed` pass-through): re-running a chunk reproduces the same evaluation points, so a block
whose W/D guard failed fails again on a re-run (relevant for repairs 1 and 4).

**Memory and the production configuration — smoke test** [a reproduction with 42's code, labelled as such; the
comparison is my own code]. 42's **current** `42_rel.py` (= commit `8ab99be`), exactly as `42_prod.py` calls it
(`--Q 4 --QD 8`, `--c2`, `--idem` with the pilot's two idempotent files), on **all 100 pilot first types in one process**
— i.e. one production-size chunk — output to `R42_data/smoke_rel.json.gz` (log
`R42_logs/smoke_prodconfig_100types.log`, exit 0, 1537 s, peak 2.84 GB). Compared with the repaired pilot by
`R42_smokecmp.py` (my exact RREF over ℚ; log `R42_logs/smokecmp_100types.log`, exit 0; negative control: one coefficient
+ 1 in 200 random smoke blocks → 200/200 detected, `R42_logs/smokecmp_negative_control.log`):

| | result |
|---|---|
| block set | 32 030 = 32 030, none missing, none extra; 914 skipped (as in the pilot) |
| row spaces equal over ℚ | W 13 892/13 892, C 18 048/18 048, D 53/53, C with `T = V` 37/37 |
| certificates / guards of the smoke run | all C and `T = V` certificates hold; D: `idsame` and `#rows = k − (b + #runs)` at 53/53; no statistic with a failure word |
| arrow cosets | 61 879/61 879 equal to the pilot's |
| time | 1520 s against the pilot's repaired 1612 s for the same types (ratio 0.94, on a loaded machine) |

The random choices differ from the pilot's (one process instead of three; D and `T = V` blocks on one engine
sequence), so this is a genuine re-computation of the random parts (the value sets are fixed by the seed). It also
closes the version question of Q6 for `42_rel.py`: the present code reproduces the pilot. My prediction PR5 (made for
4 types) holds for 100.

**Memory grows within a chunk** (caches are kept for the whole chunk): 1.04 GB after 10 types, 1.87 GB after the 60
whole types, 2.84 GB after the 40 complement types — about 25 MB per complement first type. 42's "≤ 2.6 GB measured"
came from processes of ≈ 33 types. A production chunk of 100 **complement** types (chunks 228–329 contain only
complement types) should therefore peak near **3.5–4 GB**, more with all 10 170 idempotents loaded instead of 5755.
So: `--mem-gb 6` per part, or chunks of 50 for the complement types, and look at the first complement chunk's peak
before starting more parts (repair 7).

**The 14 `K > 0` types — skipping them is safe [checked by reading `42_rel.Pipe.blocks`].** A block `(T, V)` is skipped
as a whole when `T`, `V` or any middle has `K > 0`, *before* any of its arrows is chosen; a block that is not skipped
uses only arrows between `K = 0` types. So the production output for the other ≈ 98.9 % does not depend on how the 14
types are treated later, and the missing blocks can be added afterwards (Prop. 42.3 or otherwise) without touching the
rest — provided the arrows incident to the 14 types are chosen once and used consistently in those later blocks. The
skipped blocks are counted per chunk. The resolution is incomplete until they are done; that is a precondition for the
Koszul stage, not for the relation run. **Count [verified independently]** (`R42_kpos.py`, from 29's arrows and 42's
decomposition only; log `R42_logs/kpos_skipped_blocks.log`, exit 0, 10 s): 9 576 078 blocks (W 4 827 578, D 22 764,
C 4 725 736) and 105 868 skipped (1.1055 %: C 64 753, **W 40 484, D 631** — whole–whole blocks are skipped too when a
middle has `K > 0`) — exactly 42 §5.1's numbers. So the audit after the run can check "skipped = 105 868" exactly.

### Q6. Housekeeping — [verified independently] (`R42_house.py`, log `R42_logs/house_42.log`; `git log`/`git diff` read-only)

**Logs.** 46 logs in `42_logs/`. 36 end with "# watchdog: exit 0". Of the other 10, 7 are failed or stopped runs **kept
under names that say why** (`…_STOPPED_by_me_slow_projection` ×2, `…_STOPPED_by_me_memory_near_limit` ×2,
`…_FAILED_namebug`, `…_FAILED_recursion`, `…_KILLED_mem4GB`) — as the rules ask; 42 cites none of them as evidence.
3 have no watchdog line: `count_D6_w6.log` (6.5 s), `selftest_cosets_A6_w3.log` (4 s), `selftest_cosets_D6_w6.log`
(29 s) — all under a minute, so the watchdog rule does not strictly apply, but 42 §3 cites the two `selftest_cosets`
logs as "[computed, exact]" evidence for `cosets_low`; they end with their RESULT line, so I accept them (minor).
Every log 42 cites for a decisive claim (pilot0–2, pilotD, pilotS, idem pilot sets a/b, cartan, decomp, recut,
klrw_*, rel_*_vs*) ends with "# watchdog: exit 0". **[verified]**

**Prediction file.** `pred_D6_w6_pilot.txt` (mtime 00:19:53, SHA-256 `11945e38…20c0`) predates every pilot run
(first attempt 00:19:54; pilot0–2 at 01:26–01:29), and each pilot log prints the same SHA at its head. **[verified]**
The D / `T = V` re-runs (pilotD 01:41, pilotS 01:43) had no prediction file — they were repairs, and 42 says so.

**Scripts changed after decisive logs** (mtime after the log's start; versions reconstructed from the commits
`f4b49f5` 01:27, `ee898a9` 01:36, `8ab99be` 02:06; the working tree equals `8ab99be` for all 42 scripts):
| script (mtime) | decisive logs started before the change | what changed (git diff) | consequence |
|---|---|---|---|
| `42_rel.py` (01:41:53; also 01:36) | pilot0–2 (01:26–01:29), pilotD (01:41:19), D6_w1_Q4 / Q4_QD8 (01:40:58), A6_w3_vs39, D5_w5_vsR31, D6_w1_vs36, A5_w3_all_final | `--kinds`, `--QD` (second engine for D and `T = V`), kind "S"; the skip test for `K > 0` moved below the kind test — the default W/C path is unchanged by reading | the pilot's W/C blocks come from an earlier version; my smoke test (Q5) re-ran the **current** version on all 100 pilot types: all 32 030 blocks reproduced exactly |
| `42_lib.py` (00:37:03) | all four `selftest_*`, `idem_*_stored`, `idem_D6_w6_sample`, `rel_A6_w3_vs39`, `rel_D5_w5_vsR31` (started 00:33:26), cartan pilot, `time_D6_w6_whole`, early klrw logs | not separable (one commit 00:06 → 01:10) | the `sl_6 ω_3` (`A6_w3`) and `D_5 ω_5` reproductions ran on the **old** lib; only `rel_A5_w3_all_handback` (01:55) and the `D_6 ω_1` runs (00:40, 01:40) ran on the current lib. My stage-1 comparison (Q3 iii) checks the files, i.e. whichever version made them |
| `42_idem.py` (01:00:38) | **idem pilot sets a/b (00:42)** | `load` (pre-built idempotents), `--list`, `--resume`, partial dumps every 200 types, `--recut`, whole summands first, accumulated random projection with early stop (part of this before 00:42 — not separable) | the production idempotent stage runs a version that has **not been run on `D_6 ω_6`** in its present form; my klrw checks test the pilot sets' coefficients, not the current code. Low risk (bookkeeping changes), but the production should start with a short idem part and check it (repair 11) |
| `42_klrw.py` (01:48:50) | `klrw_rel_D6_w6_pilot` (01:47:00) | recursion limit 20 000; block selection now excludes failed certificates and requires `0 < #rows < k`; `--kmax` | 42's own klrw relation check ran on an earlier selection rule; my own klrw checks (Q3 ii) do not depend on it |

So my prediction PR6 holds in substance but was incomplete: besides `42_rel.py`, also `42_idem.py`, `42_lib.py` and
`42_klrw.py` changed after logs that 42 cites. None of the changes alters a stored result that I could find; the one
that matters for production is the untested present form of the idempotent stage (for `42_rel.py` my smoke test
settles it). Not a rule violation by the letter (I found no sign that a log was rewritten), but it should be stated in
42 (repair 10).

### My predictions (`R42_data/pred_R42.txt`, written 02:17:43 before every decisive run) — outcome

| | prediction | outcome |
|---|---|---|
| PR1 | 42's outputs reproduce the stored relations (4 files), the `Q = 4` D blocks differ | **holds** (251 690 blocks; D 0/100 at `Q = 4`) |
| PR2 | klrw: idempotents, incl. multiplicity 2 | **holds** at the 28 types checked; 3 types of sample 1 unchecked (my run too slow at type 25178; Q3 i) |
| PR3 | klrw: relation blocks of every kind | **holds** (all blocks); my control design is vacuous where a 2-path is 0 (explained exactly, Q3 ii) |
| PR4 | with 42's code on fresh blocks: `QD = 8` and `QD = 6` hold, `QD = 5` fails | tested instead with my own code on all whole states: `QD = 8` holds, `QD = 5` fails everywhere, **`QD = 6` fails at 143 of 22 764 — prediction wrong** |
| PR5 | smoke test on 4 types: equal rows, certificates hold, peak < 3 GB | run on 100 types instead: **holds** (2.84 GB) — but a complement-only chunk will exceed 3 GB (Q5) |
| PR6 | housekeeping | holds in substance; incomplete (more scripts changed after cited logs than I predicted, Q6) |

## Errors with severity

No mathematical error in Thm 42.2, Prop. 42.1 or Prop. 42.3. The errors are in the production code, in the plan for
the exact stage, and in what the text leaves unsaid.

| # | error | where | severity |
|---|---|---|---|
| E1 | At W and D blocks a failed guard (`N` singular / coordinates not constant; run-sum system not of full rank) is recorded only as a counter; the block is stored **with zeroed coordinates, i.e. wrong relation rows, and no per-block mark** (shown on 42's own `rel_D6_w1_vs36_Q4`: 100 wrong D blocks with rows). Re-running reproduces the failure (fixed seed). | `42_rel.py`, `Pipe.blocks` (`bad`, `lsq_mod` → `None`) | **high for production** (silent wrong data unless every counter is watched; no way to find the blocks) |
| E2 | Non-atomic writes; a truncated output counts as done; the relation stage accepts partial idempotent files (written every 200 types), so first types can be skipped for good. | `42_lib.jdump`, `42_prod.run` | **medium-high for production** (incompleteness or a crash after hours; detectable, but recovery is manual) |
| E3 | Production root in the session scratch folder (cleared by reboot / routine cleanup). | `42_prod.py` default `--root` | **medium for production** (≈ 37 h of work at risk) |
| E4 | The plan's stage (6) "verification with 39's `39_verify.py`" cannot detect a wrong rational reconstruction (R39 E1); §7 calls the reconstructed `X` "exact". | 42 §5.3, §5.2 table row (6), §7 | **medium for the final claim** (not for the relation run itself) |
| E5 | The 10 170 idempotent coefficients are rational reconstructions with a mod-`P` certificate only; an exact certificate of the relations presupposes exact idempotents. Not said. | 42 §4.1, §7 | medium for the exact stage (can wait) |
| E6 | "W: rank X = b" is checked over ℚ on the reconstructed `X`; R39 Prop. A needs the rank of `x̄` mod `P`; Hadamard no longer gives it at `b` up to 21 (W) / 92 (D). | `42_rel.py`, 42 §7 | low (cheap to record) |
| E7 | The certificate of Thm 42.2 is sound only because (Y-i) holds (with early stopping a failure of (Y-i) could certify a wrong idempotent); the text treats (Y-i) as a side computation. | 42 §2.2 | low (true for all 10 170 types by 42's exact §2.1 computation; an exposition defect) |
| E8 | §4.3's explanation of the `Q = 4` failure is the main effect but not the whole story: with few random start points, sign-type parts of colours split into several runs can also be lost; at margin 0 (`QD = 6`) 143 of 22 764 whole states fail in my draw. `QD = 8` held everywhere in my draw; the guard catches residual failures (with E1 fixed). For `sl_8 ω_4` (7 colours) the planned `QD = 8` has margin 1 only. | 42 §4.3, §8 table | low (now), medium for later cases |
| E9 | Scripts changed after logs that 42 cites (`42_rel`, `42_idem`, `42_lib`, `42_klrw`), not stated; the present form of the idempotent stage has not been run on `D_6 ω_6`. | 42 §3, §4 | low |
| E10 | Three cited logs without a watchdog line (all < 1 min). | `42_logs/` | very low |

## Repair list

**Before the production run** (all small):
1. **Per-block failure flag at W and D blocks** (`rec["fail"] = "…"`, no rows stored — or rows plus the flag), counted
   by `status`; better, with repair 4, retry such a block with more points / another seed inside the chunk. *Minimum
   acceptable without code change:* every chunk whose statistics contain "COORDINATES NOT CONSTANT" or "NOT A LINEAR
   FORM" is deleted and re-run with a different seed (which `42_prod.command` must then pass through).
2. **Atomic writes** in `L.jdump` (write `path.tmp`, then `os.replace`), and in `42_prod.run` for the relation stage
   require every idempotent file to be **complete** (`not partial`, and the number of rows = the number of its types).
3. **A durable `--root`** (outside the session scratch folder; the owner decides where, given the 50 MB-per-file rule —
   chunk files are ≈ 2 MB each, ≈ 0.6–0.7 GB in all).
6. Record `rank x̄ mod P` (W, D) per block — two lines, saves a pass later (R39 Prop. A).
7. **Launch settings**: `--timeout` of each part well above its expected duration (≈ 37 h at 3 parts: e.g. 60–72 h),
   or more, shorter parts; `--mem-gb` from the measured peak (smoke test, Q5) plus a margin.
11. A production-configuration smoke test of the current code (done by me, Q5 — see the result there) and a first
   short idempotent part with the present `42_idem.py` checked before the rest of the idempotent stage.

**Can wait** (before the exact certificate / Koszul stage):
4. D blocks: on a guard failure, add start points / value sets and retry (as the C blocks already do); make `QD`
   default to `#colours + 2` (and ≥ 8) for the later cases.
5. An exact certificate of all 10 170 idempotents (`g̃² = g̃`, `g̃b = 0` exactly; klrw at seconds–minutes per type in
   my runs, or exact evaluation at integer points with an injectivity rank check).
8. At the merge: check that every arrow `(U, V)` has the same coset in every chunk that used it (deterministic by
   Rule SHORT, up to a false zero of the evaluation).
9. Stage (6) must be an exact certificate in the sense of R39 Prop. C / front 41 (integer points, rank bound, ≥ 6,
   better 8, integer value sets at D and `T = V` blocks) — not `39_verify.py`.
10. Text of 42: drop "exact" for `X` in §7; say plainly in §4.1/§7 that the `γ_D` are reconstructions; state (Y-i) as
   a hypothesis of the certificate in §2.2; add the start-point effect to §4.3; list the script changes after cited
   logs (Q6).
12. (Optional) `42_prod.run`: on a failed chunk, log it and continue with the next chunk instead of stopping the part.
13. The 14 `K > 0` types (Prop. 42.3 or another route) before the Koszul stage; choose their arrows once.

## What I did not check

* The decomposition (`42_decomp.py`: `c_W`, `K`, (Y-i) "no cycles") as a whole — I used it as input; at the sampled
  types `#ds = 1 + Σc_W²` agrees with it, and the class tests passed, which they would not with a wrong `c_W` for those
  types.
* The Cartan stage (`42_cartan.py`) as code; but at every sampled block my exact rank over ℚ equals 42's stored
  `[q²]C′_TV`, an independent check of those values.
* `42_lib.cosets_low` (vectorised coset enumeration) beyond its agreement with my `R32_lib.double_cosets` enumeration
  at every arrow and idempotent of my samples; the walker's code beyond `letter`, the composition rule and the class
  sums (Q2).
* The present form of `42_idem.py` on `D_6 ω_6` (only its pilot-set outputs, see Q6).
* Idempotent types 25178, 24544, 29824 of my sample 1 (my klrw check did not finish 25178 in time or within 3 GB).
* The 14 `K > 0` types (nothing is implemented for them; Prop. 42.3 checked by reading only).
* 42's `sl_7 ω_3` comparison with 39's output (not redone); 42's speed-up factor against 39 (only the pilot's own
  times, through the cost model, and one smoke-test timing).
* The Koszul-stage and verification-stage estimates of §5.3 and the other cases of §8 (read, not checked).
* Anything at parameters other than 1, and anything about the exact certificate beyond what its storage needs (Q4).
