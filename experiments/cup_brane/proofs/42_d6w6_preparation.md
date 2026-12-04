# 42. D_6 ω_6 (so_12, half-spin): theory, engine, pilot and production plan for the local pipeline

## RESUME NOTES

### CURRENT STATE (2026-12-04 02:03 by `date`) — all sections written; front 42 handed back; nothing running

* Front 42 ran 2026-12-03 23:48 – 2026-12-04 ≈ 02:00 (clock). Read: 39 (all), STATUS rows 26, 29–40, 35 (§§0–7),
  29 §§4.4–6.1, 26 §1.1, CONVENTIONS; R35b §§2–5 (at the coordinator's request, 00:10). Not read: `41_*`, `R39_*`.
* Done: §0 answer; §1 run-4 idempotent; §2 Theorem 42.2 (non-recursive complement idempotents, any multiplicity) and
  its validation, §2.3 the 14 `K > 0` types (open; re-cut search done); §3 walker + pipeline, equal relation spaces on
  4 cases; §4 pilot of 100 first types — P4/P5 failed through 4 value sets (proved, repaired by `--QD 8`, re-run, all
  checks hold), exact `klrw` checks 9/9 + one repaired `T = V` block (§4.4); §5 production plan with measured
  costs and the driver `42_prod.py` (only `plan`, `status` run); §6 Cartan rows (+ calibration); §7 storage.
* The repaired pilot = `42_data/rel_D6_w6_pilot{0,1,2}.json.gz` with `rel_D6_w6_pilotD` (D blocks) and
  `rel_D6_w6_pilotS` (C blocks with `T = V`) read after them.
* Nothing of this front is running (last job, the exact `klrw` check of a repaired `T = V` block, ended 02:03 with
  "watchdog: exit 0"; §4.4).
* To resume production: §5.2b (`python3 proofs/checks/42_prod.py plan`, then `run cartan`, `run idem`, `run rel` parts
  under the watchdog; `status`). Open before production: Proposition 42.3 for the 14 `K > 0` types (§2.3), the
  level-wise Koszul code (§5.3).
* Rules broken by this front: two profiling runs of 110–115 s in the foreground without the watchdog (before 00:40;
  `42_logs/prof_132.log`, scratch `42_parts/prof1.py`).
* Files of this front: this write-up; scripts `proofs/checks/42_*.py` (`42_lib, 42_idem, 42_rel, 42_klrw, 42_cartan,
  42_decomp, 42_count, 42_selftest, 42_time, 42_recut, 42_prod`); logs `proofs/checks/42_logs/`; data
  `proofs/checks/42_data/`; scratch `<scratchpad>/42_parts/` (production lists in `42_parts/prod_D6_w6/`).

## 0. Task and answer (kept current)

*Task.* Prepare `D_6 ω_6` (`so_12` half-spin; 15 black + 2 red strands; 32 948 types; `|G| = 3456`) for front 39's local
pipeline — theory, a fast engine, validation, a pilot, a production plan — without starting production.

*Answer.*
* **Ready.** (a) The run-4 divided-power idempotent (§1) [proved here; exact `klrw` checks]. (b) Theorem 42.2 (§2.2):
  a **non-recursive** idempotent for every complement type whose source has no shifted summand (`K = 0`: 10 170 of the
  10 184), **any multiplicities** (478 sources have a `c_W = 2`), with a rank certificate that makes the coefficients
  exact mod `P` [proved here]; equal to the stored / front-39 idempotents on 117 + 76 + 1278 types; exact in `klrw` at
  `D_6 ω_6` 10/10 (5 with multiplicity 2) [computed, exact]; 5755 built at `D_6 ω_6`, all certified. (c) The walker
  engine (§3.1: ≈ 300× per whole arrow / 2-path) and the pipeline `42_rel.py`, which reproduces the stored relation spaces
  exactly on 4 cases, 286 877 blocks (§3.3). (d) Cartan rows `[q^{≤3}]C′` for any list of first types, with checks
  (§6); types and classes on disk complete and certified (29). (e) What production stores for a later exact certificate
  (§7). Pilot of 100 random first types (§4): every rule held; **two predictions failed** (P4 D blocks, P5 at the 37
  C blocks with `T = V`) through an evaluation artefact — 4 value sets cannot separate the 6 colour sums of run sums
  [proved here, §4.3] — repaired (`--QD 8`) and re-run: all checks hold; exact `klrw` checks of pilot blocks (§4.4).
  Production driver `42_prod.py` (chunks, checkpoints, status; §5.2b).
* **Not ready.** The **14 types with shifted sources** (`K > 0`): Proposition 42.3 (lift of the central idempotent
  modulo the radical) is proved but not implemented; a re-cut at another state exists for at most 3 of them (§2.3);
  their blocks (1.1 % of all) are skipped. The Koszul complex at 1 666 274 summands needs a level-wise rewrite of 39's
  code to fit memory; the verification and the exact (rational) certificate are not prepared (§5.3, §7).
* **Cost** (§5.2): relations ≈ 111 CPU-h — ≈ 12× below front 39's ≈ 1300 CPU-h, **not the 30× asked**; the
  complement first types (31 % of the types; `n_0` push–pulls of `g_T` on every 2-path) take half of it; three unvalidated
  improvements are listed. All stages ≈ 170–180 CPU-h: ≈ 60–70 h wall on 3 processes, ≈ 27–33 h on 6–8.
  `D_6 ω_6` is the cheapest of `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (§5.4).

## 1. Item (a): the divided-power idempotent for runs of length 4

**Data.** At `D_6 ω_6` the colour multiplicities are `(n_1, …, n_6) = (1, 2, 3, 4, 2, 3)` (15 black strands), so runs
have length `≤ 4`; 2400 of the 22 764 whole states have a run of length 4 (colour 4) [computed, exact].

**Definition (26 Def. 26.1, extended).** For a run of `k` equal black colours `c` at positions `p_0, …, p_0 + k − 1`,
`e_k = r_c^{−ℓ(w_0)} x_{p_0}^{k−1} x_{p_0+1}^{k−2} ⋯ x_{p_0+k−2} ψ_{w_0}` (dots first, then a reduced word of the longest
element `w_0 ∈ S_k` in the same-colour crossings of the run), `g_s = Π_runs e_k`. For `k = 4`:
`e_4 = r_c^{−6} x_{p_0}^3 x_{p_0+1}^2 x_{p_0+2} ψ_1ψ_2ψ_1ψ_3ψ_2ψ_1` (indices shifted by `p_0 − 1`).

**Proposition 42.1 [proved here; it is the standard nil-Hecke fact, literature: e.g. the idempotent `x^δ ∂_{w_0}` of
the nil-Hecke ring].** For every `k`: (i) `ψ_{w_0}` does not depend on the reduced word; (ii) `e_k² = e_k ≠ 0`;
(iii) on the polynomial representation `f·e_k = ∂_{w_0}(y^δ f)` (`y^δ = y_{p_0}^{k−1}⋯y_{p_0+k−2}`), so `V_s g_s = M_s`
(polynomials symmetric in every run) and `f·g_s = f` for `f ∈ M_s` (Lemma 32.A for all run lengths).
*Proof.* Inside one run all strands have the same colour and are adjacent, so the local relations among the `x_p` and the
same-colour `ψ_i` of the run are the nil-Hecke relations with `ψ_i/r_c` in place of `∂_i`: `ψ_i² = 0`, the braid
relation `ψ_iψ_{i+1}ψ_i = ψ_{i+1}ψ_iψ_{i+1}` holds without correction term (the correction occurs only when the middle
strand has another colour), distant crossings commute, and `x_pψ_i − ψ_ix_{s_i(p)}` is `±r_c` or `0`. (i) is Matsumoto's
theorem in the nil-Hecke ring. (ii) In the nil-Hecke ring `ψ_{w_0} x^δ ψ_{w_0} = r_c^{ℓ(w_0)} ψ_{w_0}` (because
`∂_{w_0}(y^δ) = 1` and `∂_{w_0}(y^δ ∂_{w_0} f) = ∂_{w_0}(y^δ)∂_{w_0} f` as `∂_{w_0}f` is symmetric); multiply by
`r_c^{−2ℓ} x^δ` on the left. `e_k ≠ 0` since `1·e_k = ∂_{w_0}(y^δ) = 1`. (iii) the action of `ψ_i` is `r_c∂_i` (CONVENTIONS
§5); `∂_{w_0}` maps onto the symmetric polynomials and `∂_{w_0}(y^δ f) = f ∂_{w_0}(y^δ) = f` for symmetric `f`. The proof
does not use `k ≤ 3`. ∎

**Engine.** `42_lib.Eng.gdiv` walks the word `W0WORD[k]` (`k ≤ 4`, `[1,2,1,3,2,1]` for `k = 4`) and the dots; a run of
length `> 4` raises an error (none occurs in the cases treated).

**Checks.**
* **Exact, in `klrw` (17 strands, generic parameters, Laurent monomial `r_4^{−6}`)**, `42_klrw.py run4 6`,
  log `42_logs/klrw_run4_D6_w6.log` (watchdog exit 0, 12 s, 0.92 GB) [computed, exact]: at 6 random whole states of
  `D_6 ω_6` with a run of length 4: `e_4 ≠ 0` 6/6, `e_4² = e_4` 6/6, the second reduced word `s_1s_2s_3s_1s_2s_1` gives
  the same element 6/6, `g_s` (all runs) idempotent 6/6; negative control (dot exponents `(3,2,0,1)`): not idempotent 6/6.
* **The engine's operator = the `klrw` element's** [computed, probabilistic: equality of base-point values at 4 random
  value sets mod `P = 2^31 − 1`]: the walker evaluation of the `klrw` normal form of `e_4` equals the walker's own
  word-and-dots evaluation, 6/6.
* **Push–pulls into states with a run of length 4** (`42_klrw.py pp 12`, log `42_logs/klrw_pp_D6_w6.log`, exit 0):
  the `klrw` normal form of `ψ_d ψ_{w^t} g_t` (built letter by letter, `g_t` with `e_4`), walked by the engine = the
  engine's push–pull, 12/12 [computed, probabilistic]. *Weakness:* the 12 sampled cosets all had `δ = 1` and no
  same-colour inversion, and the negative control (one `klrw` term dropped) was **not** detected — the dropped term
  vanishes on `M_s` (a term starting with a crossing inside a run of `s`; the comparison is on `M_s`). The control is
  not informative; the push–pull comparison with inversions is covered by §3.1 (34 cosets with inversions, `D_6 ω_6`,
  against front 39's engine, whose `k ≤ 3` idempotents were checked against `klrw`), so run-4 push–pulls with
  inversions are checked only through `e_4` itself.

## 2. Item (b): complement types whose source is not multiplicity-free or has shifted summands

### 2.1 The decompositions at `D_6 ω_6` (all 10 184 complement types)

`42_decomp.py` (log `42_logs/decomp_D6_w6.log`, exit 0, 275 s, 1.8 GB; data `42_data/decomp_D6_w6.json.gz`) decomposes
the balanced projective of the source state `x` of every complement type `T`,
`[P′_x] = [P_T] + Σ_{W≠T} c_W(q)[P_W]`, over the certified family of 29 (32 948 classes), exactly from the Gram series
(no KLRW product): `K(x) = −(lowest exponent of G_xx)/2`; for `K = 0`, `c_W = [q^0]⟨b_W, m_x⟩` (positivity), with the exact
check `Σ_W c_W² = [q^0]G_xx`; for `K > 0` the level algorithm of 29 §4.4 (`29_shift.py`, imported read-only) and the
residual check of 29 Lemma 29.1(iii). [computed, exact]

| | count |
|---|---|
| sources with `K = 0`, multiplicity-free (35's (H1)) | 9 692 |
| sources with `K = 0` and some `c_W = 2` (no `c_W ≥ 3`) | 478 |
| sources with shifted summands (`K = 1`: 11, `K = 2`: 3) — types 32930–32937, 32942–32947 | 14 |
| checks: `Σc_W² = [q^0]G_xx` (`K = 0`) 10 170/10 170; residual 0 (`K > 0`) 14/14; `c_T = 1` in degree 0 | 10 184/10 184 |
| summands `W ≠ T` per source: mean 13.3, max 65; complement summands: mean 3.4, max 34; only whole summands | 1 727 sources |
| summand occurrences: whole ×1 99 899, whole ×2 570, complement ×1 34 710, complement ×2 19 | |
| shifted occurrences: `q^{−1}+q` whole 91 / complement 14; `q^{−2}+2+q^2` 2, `q^{−2}+3+q^2` 4 (whole) | |
| depth of the recursion "complement summand of a complement source" (1 = only whole summands) | 1 … 46 (1: 1727, 2: 1106, …, 46: 1) |
| `T` a summand of the source of one of its own complement summands | 0 (no cycles) |

Two corrections to earlier statements [computed, exact]: (i) 39 §4 says "a third" of the `D_6 ω_6` complements need
Laurent coefficients — only **18** classes of 29's family carry Laurent coefficients, and only **14** sources have
shifted summands; (ii) the multiplicity case is **not** rare: 478 sources (4.7 %), so 35's (H1) fails at 492 of the
10 184 complement types. The recursion depth 46 means that 35/39's recursive formula `g_T = g_x − Σ a_V g_V b_V/λ_V`,
expanded as an expression (which the walker needs), would be exponentially long; 39 avoided this by storing every `g_T`
on full orbits, which at `|G| = 3456` costs `(#classes) × Q × 3456` numbers per type. Hence a non-recursive
construction.

### 2.2 Theorem 42.2: the idempotent of a complement type when `K(x) = 0` (any multiplicities)

*Setting.* `x` a state, `P′_x = Ag_x⟨N_x⟩` (balanced, self-dual shift), `[P′_x] = [P_T] + Σ_{W≠T} c_W[P_W]` with all
`c_W ∈ ℕ` (i.e. `K(x) = 0`), `c_T = 1`. Facts used: 30 Thm 30.1(d′) (`Hom(P_V,P_W)_d = 0` for `d < 0`, `δ_{VW}κ` for
`d = 0`, self-dual indecomposables), graded Krull–Schmidt and freeness of `K_0` (30 Thm 30.1(b), 40 §0′.3), 26 Lemma 26.2,
38 Cor. 38.7′ (lowest-`δ` push–pulls are a basis) — all refereed (R35b §2.0's table).

**Theorem 42.2 [proved here].**
(a) `A_0 := End(P′_x)_0 = (g_xAg_x)_{deg 0}` has the basis `{Φ_D : D ∈ S_x\G/S_x, δ(D) = 0}`, of size
`n_0 = 1 + Σ_W c_W²`, and `A_0 ≅ κ × Π_{W≠T} Mat_{c_W}(κ)`.
(b) There is exactly one idempotent `g_T ∈ A_0` with `Ag_T⟨N_x⟩ ≅ P_T`; it is the unit of the factor `κ`, central in
`A_0`. In particular 35's `g_x − Σ_V ε_V` (Thm 35.2′), `split_multi`'s version (R35b §5.1) and 39's stored idempotents
are all equal to it.
(c) Let `Y` be a finite set of states such that **(Y-i)** `P_T` is not a degree-0 summand of any `P′_y`, `y ∈ Y`, and let
`Y_1 ⊆ Y` be the states with `K(y) = 0`. For subsets `B_y ⊆ Hom(P′_x,P′_y)_0`, `C_y ⊆ Hom(P′_y,P′_x)_0` put
`Ann = {a ∈ A_0 : ab = 0 (b ∈ B_y, y ∈ Y_1), abc = 0 (b ∈ B_y, c ∈ C_y, y ∈ Y∖Y_1)}` ("first `a`, then `b`"). Then
`κg_T ⊆ Ann`. If moreover **(Y-ii)** every `W ≠ T` with `c_W > 0` is a degree-0 summand of some `P′_y` and the `B_y`,
`C_y` are all of `Hom_0`, then `Ann = κg_T`.
(d) If `a` spans `Ann`, then `a² = μa` with `μ ≠ 0` and `g_T = a/μ`.

*Proof.* (a) `G_xx = Σ_{V,W} c_Vc_W C′_{VW}` with constant `c`'s and `C′ ∈ δ + qℕ[[q]]` (d′), so no coset has `δ < 0` and
`#{δ(D) = 0} = [q^0]G_xx = Σ c_W²` (26 Lemma 26.2: every `H_D` has constant term 1); the basis is Cor. 38.7′ with `k = 0`.
By Krull–Schmidt `P′_x ≅ P_T ⊕ ⊕_W P_W^{c_W}` and by (d′) `End_0 = Π Mat_{c_W}(κ)` (no maps of degree 0 between distinct
indecomposables). (b) An idempotent `e` of `κ × Π Mat_{c_W}(κ)` is a sum of idempotents `e_W` of the factors and
`Ae ≅ ⊕ P_W^{rk e_W}`; `Ae ≅ P_T` forces `e_W = 0` for `W ≠ T` and `e_T = 1`. (c) `g_T` is central, so for
`a = αg_T`: `ab = αg_Tb` is a degree-0 map that factors through `P_T`; for `y ∈ Y_1`,
`Hom(P_T,P′_y)_0 = ⊕_Z Hom(P_T,P_Z)_0 = 0` (all summands `Z ≠ T` of `P′_y` unshifted, (Y-i), (d′)). For `y ∉ Y_1`,
`abc = αg_T(bc)g_T ∈ End(P_T)_0 = κ` factors through `P′_y`; a non-zero scalar would make `P_T` a degree-0 summand of
`P′_y`, against (Y-i). Conversely let `a = αg_T + Σ_W a_W` (`a_W ∈ Mat_{c_W}`), `W ≠ T`, `P_W` a degree-0 summand of
`P′_y`. If `y ∈ Y_1`, the maps `b = e_Wb` that are zero off the `W`-block and land in that summand give `a_Wb`, and
`a_Wb = 0` for all columns `b ∈ κ^{c_W}` forces `a_W = 0`; if `y ∉ Y_1`, the products `bc` of such maps and their
transposes span `Mat_{c_W}(κ)`, so `a_W Mat_{c_W} = 0`, `a_W = 0`. (d) `a = αg_T`, `μ = α`. ∎

*Choice of `Y` in the code* (`42_idem.py`): the states of the summands `W ≠ T` (whole `W`: its state, `P′_t = P_W`;
complement `W`: its source). (Y-ii) holds by construction (`W` is cut from its source in degree 0); (Y-i) holds because
`P′_t` is indecomposable for whole `W`, and because no `T` is a summand of the source of one of its complement summands
(§2.1, "no cycles", computed exactly). `Y_1`: no shifted summand and `min δ(x → y) ≥ 0`; `B_y` = the `δ = 0` push–pulls
(= all of `Hom_0` for `y ∈ Y_1`, by (a)'s argument); for the rare `y ∉ Y_1` only `δ = 0` push–pulls are used.

**The rank certificate [proved here].** The code evaluates `a_i b` (`a_i = Φ_{D_i}`, `b ∈ B_y`; resp. `a_ibc`) by the
walker at the base point (class coefficients on `M_x`, `Q` value sets), and computes the rank `r` of the `n_0 × (…)`
evaluation matrix mod `P` (after a random projection). Evaluation and reduction mod `P` can only lower ranks, and the
true rank is `≤ n_0 − 1` by (c). So **`r = n_0 − 1` proves `dim Ann = 1`** and the computed kernel vector is the reduction
mod `P` of the true rational coefficient vector of `g_T` (up to scale); the normalisation `μ` is read off `a² = μa`.
Hence the coefficients `γ_D` of `g_T = Σ_D γ_DΦ_D` are **exact mod `P`** [computed, exact mod P]; their rational lifts are
obtained by rational reconstruction [computed, probabilistic; exact `klrw` checks in §2.4].

*Consequences.* No `g_W` is needed (no recursion, no depth 46), no splitting pair is chosen (R35b's warning that
`split_summand` must not be used at multiplicity `≥ 2` does not concern this construction), and the multiplicity case is
covered by the same formula. In the walker, applying `g_T` costs `n_0` push–pulls (`n_0` = mean 14 at `D_6 ω_6`).

**How R35b §5 was used.** Its points 1–2 (multiplicity `≥ 2`: pairing-matrix idempotent canonical; `T` must occur once)
agree with Theorem 42.2(b) — a shorter proof here: uniqueness of an idempotent with image `P_T` in a semisimple
`κ × Π Mat`. Its point 3 (shifted summands in `P′_x`: no canonical idempotent) is §2.3 below. Its point 4 (shifts only in
`P′_{s_V}`) concerns the recursion through `g_V`, which this construction does not use; the corresponding situation
here is a `y ∉ Y_1` (two-sided products), covered by (c) without any hypothesis on `δ(x → y)`. Its criterion for
vanishing sandwiches (§3.1 there) is not needed: no sandwich is formed.

### 2.3 Sources with shifted summands (`K(x) > 0`; 14 types at `D_6 ω_6`)

**What is true [proved here, short].** `A_0 = End(P′_x)_0` is no longer semisimple (degree-0 maps `P_W⟨k⟩ → P_V⟨l⟩`
are maps of degree `l − k` and need not vanish); the idempotents `e ∈ A_0` with `Ae ≅ P_T` form one conjugacy class
under `A_0^×` and are **not unique** (R35b §5.3 agrees). Let `J ⊆ A_0` be the ideal of maps factoring through
`add{P′_y⟨k⟩ : y ∈ Y, k ∈ ℤ}` (`Y` as above, now with (Y-i) for all shifts). Then `rad A_0 ⊆ J` and `A_0/J ≅ κ` (in
the decomposition `P′_x = P_T ⊕ R`, `J` is the set of maps with zero `(T,T)`-corner: such a corner of a map through
`add(R)` lies in `rad End(P_T)_0 = 0`). **Proposition 42.3.** *Let `z̄` be the central idempotent of the semisimple
algebra `A_0/rad A_0` with `z̄J = 0` (unique; `rad` computable by Dickson's trace-form criterion since `char ≫ dim`). Any
idempotent lift `e` of `z̄` (Newton iteration `e ← 3e² − 2e³`, finite since `rad` is nilpotent) satisfies `Ae ≅ P_T`.*
[proved here: `ē = z̄` is primitive with the image of `P_T` in the semisimple quotient, and idempotents lifting the same
idempotent modulo a nilpotent ideal are conjugate.] A basis of `A_0` now includes the dotted push–pulls `Φ_D·m` with
`δ(D) < 0` and `m` an `S_d`-invariant polynomial of degree `−δ(D)` (26 Lemma 26.2), so `n_0 = [q^0]G_xx` and the
structure constants are `n_0²` walker products. Alternative: cut `T` at another state `x′` with `K(x′) = 0` and
`c_T(x′) = 1` if one exists (then Theorem 42.2 applies; the arrows of `T` change by isomorphisms, harmless for a minimal
resolution) — a search over states with the decomposition code of §2.1.
**Status: [open] — Proposition 42.3 is not implemented; the second route was tried and fails on the states tried.**
The 14 types are `32930–32937, 32942–32947`; every block that has one of them as an end or a middle is skipped (and
counted) by the pipeline of §3.

*The second route, tried* (`42_recut.py`, exact from the Gram series; `K(y) = 0` iff `[q^e]⟨b_V, m_y⟩ = 0` for all `V`
and `e < 0` — by positivity a shifted summand `P_W⟨±k⟩` of `P′_y` gives a non-zero `[q^{−k}]⟨b_W, m_y⟩`; then
`c_T(y) = [q^0]⟨b_T, m_y⟩`) [computed, exact]:
(i) over the 1853 states of the combinations `b_T` of the 14 types (log `42_logs/recut_D6_w6.log`, exit 0, 91 s; a
first run without diagnostics `recut_D6_w6_first_nodiag.log`): 1839 have `K = 0`, and at **every** one of them
`[q^e]⟨b_T, m_y⟩ = 0` for all `e ≤ 0` — `P_T` is not a summand of `P′_y` at all; the states of the combination with a
non-zero `[q^{≤0}]⟨b_T, m_y⟩` are 1–4 states per type, **all with `K > 0`** (among them the source), with
`[q^0]⟨b_T, m_y⟩` between 1 and 13 (at a source: `c_T = 1` plus the `q^{+1}` terms of `C′` against the `q^{−1}`-shifted
summands). So the combination's states are useless for a re-cut.
(ii) over all 32 948 states of the family's combinations (`42_recut.py --all`, log `42_logs/recut_D6_w6_all.log`, exit 0,
1156 s, 1.77 GB, 2.17·10⁸ pairs; output `42_data/recut_D6_w6.json`): 32 934 states have `K = 0`. For **11** of the 14
types every state with `P_T` as a summand (`[q^{≤0}]⟨b_T, m_y⟩ ≠ 0`) has `K > 0` — 1–4 states per type, among them
the source (32932, 32934–32937, 32942–32947). For **3** types there is a `K = 0` state `x′` with `c_T(x′) = 1`: 32930, 32931,
32933 — and in each case `x′` is the source of another Laurent-coefficient type with `K = 0` (32938, 32939, 32941
respectively), `P′_{x′} = P_{T′} ⊕ P_T ⊕` (2 resp. 5 whole summands, multiplicity-free, `n_0` = 4 resp. 7). There the
code's choice of `Y` violates (Y-i) (the complement summand `T′` is cut at `x′` itself), but Theorem 42.2(c) still
applies with `B_{x′} = {g_{T′}}` in place of the source of `T′` (the condition `a·g_{T′} = 0` kills exactly the
`T′`-factor of `A_0 = κ × κ × κ^{n_0−2}`; `g_{T′}` is built by Theorem 42.2 at `x′`) [proved here, by the proof of (c);
not implemented]. So the second route can cover at most 3 of the 14 types; the other 11 need Proposition 42.3.

What remains for the 14 types: Proposition 42.3 (dotted push–pulls with `δ(D) ∈ {−2, −4}`, the radical by the trace
form, the central idempotent of the quotient, Newton lift; structure constants by `n_0²` walker products — `n_0` is
`[q^0]G_xx` of the 14 sources, the only non-trivial part being the dotted basis), or a search for `x′` over states
outside the family's combinations. Estimated work: half a day of coding; compute time negligible (14 types).

### 2.4 Validation of Theorem 42.2's construction

`42_idem.py` (logs `42_logs/idem_*.log`, all "watchdog: exit 0") [computed; equalities at the base points of all
value sets mod `P`, i.e. probabilistic as identities of elements, except where marked exact]:

| case | types built | rank certificate `n_0 − 1` | `n_0 = 1 + Σc²` | `g² = g`, `g ≠ 0` | equal to | control | time / type (median, mean, max) |
|---|---|---|---|---|---|---|---|
| `sl_6 ω_3` | 117/117 | 117 | 117 | 117 | the **stored** idempotents of 26 (`klrw` json, walked): 117/117 | 20/20 | 8 ms, 11 ms, 68 ms |
| `D_5 ω_5` | 76/76 | 76 | 76 | 76 | the stored idempotents of 26: 76/76 | 20/20 | 12 ms, 17 ms, 0.1 s |
| `sl_7 ω_3` | 1278/1278 | 1278 | 1278 | 1278 | front 39's formula idempotents (`39_parts/A6_w3_G`, base point, `Q = 8`): 1278/1278 | 20/20 | 45 ms, 96 ms, 1.3 s |
| `D_6 ω_6` (random 150 of the 10 170 with `K = 0`) | 150/150 | 150 | 150 | 150 | — | 20/20 | 0.30 s, 1.2 s, 20 s |

(control: one coefficient changed by 12345 → not idempotent.)

**Exact checks in `klrw` at `D_6 ω_6`** (`42_klrw.py idem 10`, 17 strands, log `42_logs/klrw_idem_D6_w6.log`, exit 0,
55 s) [computed, exact at parameters 1]: `g_T = Σ_D γ_DΦ_D` built in `klrw` from the reconstructed rational `γ_D`
(`Φ_D = g_xψ_dψ_{w^x}g_x` generator by generator), parameters specialised to 1 (a ring homomorphism), for 5 types with a
multiplicity-2 summand (`T` = 22952, 32324, 23198, 27572, 31692; `n_0` = 26, 28, 34, 34, 36) and 5 multiplicity-free
ones (`n_0` = 2, 2, 2, 3, 3): `g ≠ 0` 10/10, **`g·g = g` exactly 10/10**, `g_x g = g = g g_x` (so `g ∈ g_xAg_x`) 10/10,
`g·b = 0` exactly for `b` the `δ = 0` push–pull to the state of a whole summand (Theorem 42.2(c)) 10/10 (`b ≠ 0`);
control (one `γ` + 12345) not idempotent 10/10. (A first run with the control "+1" detected only 3 of 6: adding `Φ_D`
can produce the other idempotent when `Φ_D = ε_W`; log kept as `klrw_idem_D6_w6_weakcontrol.log`.) The normal forms are
short: `g_T` has 1–4 `klrw` terms although `n_0` is up to 36. Exact checks with generic parameters were not done (the
`γ_D` were computed at parameters 1).

At `D_6 ω_6` the slowest types have `n_0` = 56–68
(`T` = 26247: `n_0 = 68`, 61 states in `Y`, 167 chains, 20 s). All 10 170 `K = 0` idempotents: ≈ 3.4 CPU-h at this
sample's mean; the pilot's 5755 (§4.1, all certified, mean 0.86 s) give ≈ 2.4 CPU-h (not run for all).

## 3. Item (c): the engine

### 3.1 The walker (right-to-left base-point evaluation)

An element is a product of letters `F_1 ⋯ F_m` (dots, crossings, `g`'s), each acting on the polynomial representation as
`Σ_σ F_i[σ](y)·σ` (CONVENTIONS §5). Front 39's engine stores every factor on the full `G`-orbit of each random value set
(arrays `(Q, |G|)` per key) and composes them. Only the **base point** of the final product is ever used for the
relations (39 §1: class coefficients at the base points), and
`(F_1⋯F_m)[σ_m∘⋯∘σ_1](e) = Π_i F_i[σ_i](σ_m∘⋯∘σ_{i+1})` (each factor is evaluated at the point reached by the factors to
its right). The walker processes the factors **right to left**, keeping a sparse vector `{h ∈ G: (Q,)}` (`h` = the
partial key = the next evaluation point): a same-colour crossing splits each `h` into `h, h∘τ` with `±1/(y_j − y_{j+1})`
at `h`, a crossing going down multiplies by `Q(y)` at `h`, a dot by `y_p` at `h`. No full orbit is stored; the cost is
`Σ` (state size) per letter. At the end, keys are summed over the right cosets `hS_s` (classes on `M_s`, as in 39).
Starting from `{g: 1}` instead of `{e: 1}` gives the product at the point `g` (keys `g^{−1}∘h`).
[`42_lib.Eng`; mathematically identical to 39's base-point values, proved by the displayed formula.]

**Validation against front 39's engine** (`42_selftest.py`, same `G` ordering and same random value sets, seed 39)
[computed, probabilistic; equality mod `P` at all value sets]:

| case | push–pulls of random cosets (first 20 in 39's order) | 2-paths of whole arrows | control | time walker / 39 (median; mean) |
|---|---|---|---|---|
| `sl_6 ω_3` (`Q = 8`) | 30/30 (16 with a same-colour inversion) | 30/30 | detected | 0.4 / 0.5 ms; 0.4 / 0.7 ms |
| `D_5 ω_5` | 30/30 (21) | 30/30 | detected | 0.5 / 0.9 ms; 0.5 / 1.7 ms |
| `sl_7 ω_3` | 30/30 (20) | 30/30 | detected | 0.6 / 1.8 ms; 0.6 / 4.8 ms |
| `D_6 ω_6` (`Q = 4`, runs `≤ 3`) | 40/40 (34) | 40/40 | detected | 1.7 / 167 ms; 2.2 ms / 1.48 s (max 14 ms / 23.8 s) |

(logs `42_logs/selftest_<case>.log`, all exit 0; `D_6 ω_6` 942 s — the time is front 39's engine.)

**Coset enumeration.** `42_lib.cosets_low` enumerates the double cosets with `δ ≤ 2` (and `min δ`) as
`R32_lib.double_cosets` does, with `deg ψ_d` vectorised over all cosets: identical lists (`d`, `δ`, `N_d`, order) and
`min δ` at 1000/1000 pairs of `D_6 ω_6` (`(T,V)`, `(T,U)`, `(T,T)`, `(V,T)` of random 2-paths) and 1200/1200 of
`sl_7 ω_3`, 9.5× faster at `D_6 ω_6` (logs `42_logs/selftest_cosets_*.log`) [computed, exact].

**Speed at `D_6 ω_6`** (`42_time.py D6_w6 1000`, `Q = 4`, log `42_logs/time_D6_w6_whole.log`) [computed]:

| quantity (1000 random whole arrows / 2-paths) | median | mean | p90 | p99 | max |
|---|---|---|---|---|---|
| coset enumeration `s → u` (R32_lib, all cosets; median 24, max 1728 cosets) | 1.0 ms | 2.3 ms | 5.2 ms | 21 ms | 101 ms |
| whole arrow (`δ = 1` push–pull, classes on `M_s`) | 0.8 ms | 1.6 ms | 3.4 ms | 14 ms | 40 ms |
| whole 2-path (two push–pulls at the base point) | 1.0 ms | 1.6 ms | 3.2 ms | 9.5 ms | 20 ms |

Front 39 measured 0.05 s median, 0.46–0.51 s mean, ≈ 10 s max per arrow and per pair at `D_6 ω_6` (39 §4). Speed-up
on the mean: **≈ 300×** per arrow / pair (≈ 670× on the selftest's mix of cosets); the set-up is 3 s instead of 27–31 s.
Every arrow sampled had exactly one `δ = 1` coset and `min δ = 1` ((H-a), (H-b) at the arrow) 1000/1000.

### 3.2 The pipeline on the walker (`42_rel.py`)

`42_rel.py` rewrites 39's local pipeline (`39_rel.py`, read; not imported) on the walker: the same three block kinds
W / D / C and rules, the same normalisation (whole arrows: the unique `δ = 1` push–pull; complement ends: Rule SHORT,
first non-zero sandwich in 39's order, `κ = 1`), the same certificates (W: `rank X = b`; D: rank `= b + #runs`; C: rank
`= [q²]C′`). Differences: (i) complement idempotents are Theorem 42.2's `Σγ_DΦ_D` (walked: `n_0` push–pulls per
application), equal to 39's (§2.4); (ii) where 39 used the full orbit (D blocks: identity components at all points; C
blocks with `T = V`: 24 random points of the full orbits) the walker is started at `≥ max(3·#runs + 8, 2k + 8, 40)/Q`
random points `g` (D) or 6 points (C, `T = V`), and C blocks add points while the rank is below `[q²]C′` (evaluation
can only lower the rank, so this does not affect soundness); (iii) a block that has a type with a shifted source
(`K > 0`, §2.3) as an end or middle is skipped and counted; (iv) self-controls on `D_6 ω_6` (one 2-path negated must
change the kernel); (v) the right part `g_U Z_UV g_V` of a 2-path at the base point is cached (LRU, ≤ 3·10⁶ walker
points), since it does not depend on the first type; (vi) at `D_6 ω_6` the D blocks and the C blocks with `T = V` run
on 8 value sets, the rest on 4 (`--QD 8`, §4.3). Storage: §7.

### 3.3 Validation of the pipeline: equal relation spaces

[computed; relation spaces compared exactly over `ℚ` (RREF of the reconstructed rows) — no gauge, no rescaling]

| case | first types | blocks W / D / C | equal to the reference relation spaces | certificates | controls (one 2-path negated) detected |
|---|---|---|---|---|---|
| `sl_6 ω_3` (`39_data/rel_A5_w3`), **final code** | **all 1120** | 64 650 / 1003 / 14 131 | **79 784/79 784** | all | 44 396/44 396, 983/1003, 9085/9085 |
| `sl_7 ω_3` (`39_data/rel_A6_w3`) | 300 random (of 7914) | 29 369 / 245 / 12 310 | **41 924/41 924** | all | 19 334/19 334, 243/245, 7729/7729 |
| `D_5 ω_5` (stored, `R31_data/rel_D5_w5`) | **all 1630** | 124 072 / 1554 / 12 594 | **138 220/138 220** (= R31's stored relations) | all | 80 650/80 650, 1538/1554, 8776/8776 |
| `D_6 ω_1` (stored, `36_data/rel_D6_w1`) | 400 random | 26 549 / 400 / 0 | **26 949/26 949** | all | 21 352/21 352, 395/400, — |

(logs `42_logs/rel_A5_w3_all_final.log` (exit 0, 0.15 s per first type; right parts reused 166 786 times, computed
13 772), `rel_A6_w3_vs39.log` (exit 0, 493 s, 2.7 GB), `rel_D5_w5_vsR31.log` (exit 0, 412 s), `rel_D6_w1_vs36.log`
(exit 0, 59 s); an earlier 60-type `sl_6 ω_3` test with the first version, 4309/4309 equal, was run in the foreground
without a log.) The undetected D controls are blocks where negating the chosen 2-path leaves the kernel unchanged (as
in 39's own control statistics). Also at every block: (H-a) at W, `b = [q²]C′` at W and D, (HI) at D, identity-component
kernel = full kernel at D, `#relations = k − b` (W), `k − (b + #runs)` (D), `k − [q²]C′` (C), Rule SHORT defined at every
arrow with a complement end. **Speed at small `|G|`:** `sl_7 ω_3` 1.54 s per first type (including building 1269
complement idempotents on the way) against 39's 1.30 s; `D_5 ω_5` 0.23 s — the walker gives **no** speed-up at
`|G| ≤ 144`; its advantage is at large `|G|` (§3.1). (The `sl_7 ω_3`, `D_5 ω_5`, `D_6 ω_1` runs used R32_lib's coset
enumerator, and only `D_6 ω_1` had the right-part cache; the `sl_6 ω_3` run is the code of the pilot.) **Hand-back
code** (with `--kinds`, `--QD`, `--out`; 01:55): `sl_6 ω_3`, all 1120 first types, again **79 784/79 784** equal
(W 64 650, D 1003, C 14 131), controls 44 396 / 983 / 9085, 0.105 s per first type (log
`42_logs/rel_A5_w3_all_handback.log`, exit 0, 131 s); `D_6 ω_1` with `--Q 4 --QD 8`: 6737/6737 equal (§4.3).

## 4. The pilot at `D_6 ω_6`

### 4.1 Design

* **First types** (`42_data/pilot_types_D6_w6.txt`, seed 4242): 60 random whole types, 30 random multiplicity-free
  complement types and 10 random complement types whose source has a multiplicity-2 summand (all `K = 0`).
* **Cartan data** (`42_cartan.py --list … --emax 3`, log `42_logs/cartan_D6_w6_pilot.log`, exit 0, 122 s, 1.3 GB;
  `42_data/cartan_D6_w6_pilot.json.gz`) [computed, exact]: rows `[q^e]C′_{T,·}`, `e ≤ 3`, for the 100 first types over all
  32 948 types (series of the 2029 states of their combinations, 103 s). Checks: no negative power 100/100;
  `[q^0]C′_{T·} = δ` 100/100; `[q^1]C′_{T·}` = the arrows of 29 (values 1) 100/100; symmetry `C′_{TV} = C′_{VT}` at
  `q^0…q^3` on all 4950 pairs of first types. 19 020 non-zero `[q²]C′` and 75 115 non-zero `[q³]C′` entries in the 100
  rows; the largest `[q²]C′` of a row is 7–92 (the diagonal `b + #runs` and large `C`-blocks).
* **Idempotents**: every complement type within distance 2 of a first type — 19 418 types are within distance 2 of the
  100 first types, among them 5755 complement types with `K = 0` and 13 with `K > 0` — precomputed by `42_idem.py`
  (two processes, `--list 42_data/pilot_idem_list_{a,b}.txt`, logs `42_logs/idem_D6_w6_pilotset_{a,b}.log`, exit 0
  after 2517 s and 2626 s, peak 1.58 / 1.61 GB; data `42_data/idem_D6_w6_pilotset_{a,b}.json.gz`) and loaded by
  `42_rel.py --idem`. **Result** [computed; certificate exact mod `P`, the rest at the base points of all value sets]:
  5755/5755 built; `n_0 = 1 + Σc²` 5755/5755; rank certificate `n_0 − 1` 5755/5755; `a² = μa`, `μ ≠ 0` 5755/5755;
  coefficients reconstructed as fractions 5755/5755; `g ≠ 0`, `g² = g` 5755/5755; controls (+12345) 40/40. Time per
  idempotent: median 0.25 s, mean 0.86 s, p90 2.0 s, max 41 s (the machine was shared; one process ran at ≈ 65–85 %
  CPU). All 10 170 `K = 0` idempotents: ≈ 2.4 CPU-h (the 5755 of the pilot can be reused: ≈ 1.1 CPU-h left).
  (Two earlier attempts were stopped by me — slow random projection, then memory near the limit; logs kept as
  `idem_D6_w6_pilotset_*_STOPPED_*.log`.)
* **Predictions** written first: `42_data/pred_D6_w6_pilot.txt` (SHA-256 `11945e38…ffff0fd6abc20c0`, 00:19 by the clock;
  printed at the head of the log): P1 arrows, P2 idempotents, P3 W blocks ((H-a), `b = [q²]C′`, `rank X = b`), P4 D
  blocks, P5 C-block certificates, P6 no rule fails (blocks at the 14 `K > 0` types skipped, < 1 %), P7 controls, P8 cost
  3–30 s per first type.

### 4.2 The run and the predictions

Three processes, `42_rel.py D6_w6 --list 42_data/pilot_types_D6_w6_part{0,1,2}.txt` (`Q = 4`, seed 4242, the 5755
pre-built idempotents), started 01:26–01:29; logs `42_logs/rel_D6_w6_pilot{0,1,2}.log`, all "watchdog: exit 0" after
797 / 773 / 790 s, peak 1.67 / 1.91 / 2.53 GB; outputs `42_data/rel_D6_w6_pilot{0,1,2}.json.gz` (2.0 MB together).
**32 030 blocks** computed (W 13 892, D 53, C 18 085; 914 skipped, §2.3); relations W 17 847, C 18 927 (the latter
before the repair of §4.3).
[computed; certificates exact mod `P`, W/D coordinates by rational reconstruction]

| prediction | outcome |
|---|---|
| P1 arrows | **held**: whole arrows with exactly one `δ = 1` coset and `min δ ≥ 1` 31 079/31 079; Rule SHORT defined at 35 843/35 843 arrows with a complement end |
| P2 idempotents | **held**: 5755/5755 (§4.1) |
| P3 W blocks | **held**: (H-a) 13 892/13 892, `b = [q²]C′` 13 892/13 892, `rank X = b` 13 892/13 892, `#rel = k − b` 13 892/13 892 (`b` up to 21) |
| P4 D blocks | **failed at `Q = 4`**: (HI) 53/53 and `b + #runs = [q²]C′` 53/53 hold, but the run-sum part was undetermined at all 1227 middles, so `rank ≠ b + #runs` and `D_id ≠ D` at 53/53. Cause and repair §4.3: an evaluation artefact; with 8 value sets for the D blocks **all checks hold 53/53** |
| P5 C certificates | **held at 18 048/18 085**; **failed at 37** — exactly the 37 C blocks with `T = V` (2-cycles at a complement first type), each with rank `= [q²]C′ − 2` after 4 rounds of points. Same cause (§4.3); repaired with 8 value sets |
| P6 no rule fails, skipped < 1 % | no rule of the pipeline (arrows, Rule SHORT, (H-a), (HI), `b = [q²]C′`) failed; the failures of P4/P5 are of the evaluation, not of the rules. Skipped blocks: 914 of 32 944 = **2.8 %** in the pilot (prediction < 1 % wrong for this sample: the 100 first types have 13 `K > 0` types within distance 2); over all blocks the exact count is 1.1 % (§5.1) |
| P7 controls | **held**: one 2-path negated changes the kernel W 6259/6259, C 9162/9162 (blocks with `0 < #rel < k`); D 53/53 and C(`T = V`) all after the repair |
| P8 cost | **mixed**: mean over the 100 first types 23.4 s (in 3–30 s) and whole < complement as predicted; but complement first types with a multiplicity-2 summand cost 96 s mean; mean W block 16 ms (< 20 ms, held) |

**Timings** (`Q = 4`, three processes on the shared machine; per first type, from `meta.time_per_type`; analysis script
`<scratch>/42_parts/pilot_an.py`) [computed]:

| first types | n | median | mean | p90 | max | blocks per type | of which the failing `T = V` C block |
|---|---|---|---|---|---|---|---|
| whole | 60 | 7.3 s | 9.3 s | 22 s | 33 s | W 231.5, C 87.6, D 0.9 | — |
| complement, multiplicity-free | 30 | 22 s | 27 s | 53 s | 72 s | C 274 | 14 s of the 27 s |
| complement, a multiplicity-2 summand | 10 | 95 s | 96 s | 174 s | 174 s | C 460 | 57 s of the 96 s |

Per block: W median 6 ms, mean 16 ms (max 1.2 s); C with a whole first type median 28 ms, mean 47 ms; C with a
complement first type median 27–57 ms, mean 0.10–0.21 s (max 111 s: the failing `T = V` blocks, 30 points); D (at
`Q = 4`) median 0.8 s, mean 1.6 s. The C blocks with a complement first type pay `n_0(T)` push–pulls for `g_T` on every
2-path, the dominant cost. The right-part cache was reused only 1023 times against 64 750 computed (random first types
share few `(U, V)`). Storage: 64 bytes per block (gzip), i.e. ≈ 0.6 GB for all 9.58·10⁶ blocks.

### 4.3 The failure of P4 and P5: exact blocks, reduction, explanation, repair

*Where.* Every D block (first: `T = V = 132`, state `1 2 2 3 3 6 W6 W6 4 4 5 5 6 6 4 4 3`, 13 middles — the run-sum
system had no unique solution at each middle) and every C block with `T = V` (first: `T = V = 22914`, source
`1 2 2 3 4 3 5 4 6 W6 6 W6 4 3 5 4 6`, 30 middles, rank 25 against `[q²]C′ = 27` after 30 points); nothing else.

*Reduction to a known case* [computed]: `D_6 ω_1` (stored relations of 36; `|G| = 16`) run with `Q = 4` instead of 8
reproduces it — D blocks 100/100 differ from the stored ones, 1158 middles "not a linear form in the run sums", while W
6637/6637 equal the stored ones (log `42_logs/rel_D6_w1_vs36_Q4.log`); the same run with the D blocks on 8 value sets
(`--Q 4 --QD 8`) gives D 100/100 and W 6637/6637 equal to the stored relations, all D checks true (log
`rel_D6_w1_vs36_Q4_QD8.log`; both exit 0, 14 s).

*Explanation* [proved here]. The run-sum part of a D block is solved from the identity components at points `g` and value
sets `q`, with one unknown per run. For a colour `c`, the sum of the run sums of all runs of colour `c` evaluated at
`(g, q)` is `Σ_k V_q(c)_{g_c(k)} = Σ_k V_q(c)_k` — the same at every `g`. So these vectors (one per colour present)
lie in the `Q`-dimensional space of functions of `q` alone. `D_6 ω_6` has 6 colours and the pilot used `Q = 4`: the run-sum
columns satisfy at least 2 linear relations at **every** D block, and the solve (which needs full column rank) fails.
The C blocks with `T = V` contain the same run sums of the source state in their degree-2 span, and lose exactly these
2 dimensions (rank `= [q²]C′ − 2` at all 37). W blocks and C blocks with `T ≠ V` do not involve the identity coset;
their certificates held (and an evaluation can only lower a rank, so a held certificate is valid regardless). Front 39
and the validations of §3.3 used `Q = 8 ≥` the number of colours (`D_6 ω_6` took `Q = 4` from 39's memory-bound
setting of the full-orbit engine). Hence: **no rule failed; the evaluation was not faithful** for the identity coset.

*Repair* (`42_rel.py --QD 8`): D blocks and C blocks with `T = V` are computed on a second engine with 8 value sets (the
first 4 are the main engine's; the same idempotent coefficients, cosets and arrow choices). Re-run on the pilot
[computed]:
* D blocks of the 60 whole first types (`--kinds D`, log `42_logs/rel_D6_w6_pilotD.log`, exit 0, 69 s, 0.92 GB; output
  `42_data/rel_D6_w6_pilotD.json.gz`): (HI), `b + #runs = [q²]C′`, `rank = b + #runs`, `D_id = D`, `#rel = k − (b +
  #runs)` **53/53**; controls 53/53; 0.56 s median, 1.17 s mean per D block (`b + #runs` up to 92, `k` up to 88).
* C blocks with `T = V` of the 40 complement first types (`--kinds S`, log `rel_D6_w6_pilotS.log`, exit 0, 285 s,
  1.19 GB; output `rel_D6_w6_pilotS.json.gz`): certificate `rank = [q²]C′` **37/37** in the first round (6 points),
  `#rel = k − [q²]C′` 37/37, controls 37/37; 4.5 s mean per block (multiplicity-free first types, `k` mean 20) and
  15.7 s (multiplicity 2, `k` mean 43), against 15 s and 57 s for the failing runs.
The repaired pilot = `rel_D6_w6_pilot{0,1,2}` with the D blocks of `pilotD` and the `T = V` blocks of `pilotS` in
place of theirs (in this order of reading). `42_prod.py` passes `--Q 4 --QD 8`.

*Cost with the repair* (pilot times with the D and `T = V` blocks replaced by the re-runs): whole first types ≈ 8.9 s,
complement multiplicity-free ≈ 17.5 s, multiplicity 2 ≈ 55 s per first type; the 100 first types ≈ 1610 s, i.e.
≈ 24 ms per 2-path and ≈ 50 ms per block (all included: arrows, idempotent applications, linear algebra).

### 4.4 Exact checks of pilot blocks in `klrw`

`sage -python 42_klrw.py rel 9 --from rel_D6_w6_pilot{0,1,2},rel_D6_w6_pilotD` (log `42_logs/klrw_rel_D6_w6_pilot.log`,
exit 0, 368 s, 1.38 GB) [computed, exact at parameters 1]: the arrow elements `Z_TU` of the run (the stored cosets;
complement ends `g_TΦg_U` with the stored rational `γ`) built in `klrw` generator by generator, the 2-paths multiplied,
parameters specialised to 1, and every stored relation row `Σ_U r_U Z_TU Z_UV` reduced to normal form. Blocks: random
among those with `0 < #relations < k` whose own checks hold (W and C with `k ≤ 6`; D among the smallest `k`):
W (6059,5897), (11284,10864), (10061,9883); C (27612,28904), (27147,5943), (27048,16932) — complement first types
and a complement end; D (132,132) `k = 13`, (11650,11650) `k = 14`, (21900,21900) `k = 14` (the repaired D blocks).
**Every relation row vanishes exactly: 9/9 blocks**; control (one coefficient + 1) does not vanish 9/9. (A first
attempt stopped at the third D block with a recursion-depth error inside `klrw`'s product — braid words of the
2-cycles are long; log kept as `klrw_rel_D6_w6_pilot_FAILED_recursion.log`; its 8 finished blocks also vanished, but its
controls included blocks with `#relations = k`, where a control cannot fail. Fixed by raising Python's recursion
limit in `42_klrw.py`.) Cost: 0–31 s per block, 288 s for the last D block.

A repaired C block with `T = V` (`42_klrw.py rel 1 --kmax 13 --from rel_D6_w6_pilotS`, log
`42_logs/klrw_rel_D6_w6_pilotS.log`, exit 0, 879 s, 2.02 GB) [computed, exact at parameters 1]: block (29359, 29359),
complement first type, `k = 12`, 3 relations — every relation row vanishes exactly, control (+1) does not vanish
(867 s: `g_T` on both ends of 12 2-paths).

## 5. Production plan (nothing of it started)

### 5.1 Sizes [computed, exact; `42_count.py`, output `42_data/count_D6_w6.json` (a run of < 1 min, no log file)]

32 948 types (22 764 whole, 10 170 complements with `K = 0`, 14 with `K > 0`); 715 130 ordered arrows (out-degree mean
21.7, max 139); 19 436 234 2-paths (per first type mean 590, max 3760); **9 576 078 blocks** (W 4 827 578, D 22 764,
C 4 725 736); blocks touching one of the 14 `K > 0` types: 105 868 (1.1 %), with 238 887 2-paths, 1034 unordered (2068 ordered)
arrows (recounted at hand-back, inline, < 1 min). Koszul
complex: (26.6) gives **1 666 274 summands** (29's terms, `29_data/terms_D6_w6.json.gz`; levels `h = 0…30`, largest
147 102 at `h = 15`) against 191 770 at `sl_7 ω_3` (× 8.7).

### 5.2 Cost of each stage

[computed on the pilot, extrapolated by strata — 22 764 whole, 9692 multiplicity-free and 478 multiplicity-2
complement first types; the 14 `K > 0` first types excluded; the machine was shared (my processes ran at ≈ 65–100 %
of a core), so the CPU-h are upper-side]

| stage | per unit (measured) | CPU-h | memory per process | wall, 3 processes | wall, 6 / 8 processes |
|---|---|---|---|---|---|
| (1) Cartan rows `[q^{≤3}]C′` (§6) | 100 complement first types 433 s; 100 whole ≈ 30 s | ≈ 12 (≈ 1.5 with the per-state pass, not implemented) | ≤ 1.6 GB | ≈ 4 h | ≈ 2 h / 1.5 h |
| (2) idempotents, 10 170 with `K = 0` (§4.1) | 0.86 s mean | ≈ 2.4 (≈ 1.1 if the pilot's 5755 are reused — by hand: the driver recomputes them) | ≤ 1.6 GB | ≈ 0.4 h | ≈ 0.2 h |
| (3) relations, `--QD 8` (§4.2–4.3) | whole 8.9 s, compl. 17.5 s, mult-2 55 s per first type | **≈ 111** | ≤ 2.6 GB measured (allow 3.5 GB: all 10 170 idempotents loaded) | **≈ 37 h** | ≈ 19 h / 14 h |
| (4) merge/check (`42_prod.py status`, exact rank/shape counts) | — | < 0.5 | < 2 GB | < 1 h | — |
| (5) Koszul complex (§5.3) | — | 4–12 (estimate; needs the level-wise rewrite) | target < 9 GB | 4–12 h (one process) | same |
| (6) verification (§5.3) | — | ≈ 40 (estimate) | ≈ 2–4 GB | ≈ 13 h | ≈ 7 h / 5 h |
| **total** | | **≈ 170–180** | | **≈ 60–70 h** | **≈ 33 h / 27 h** |

**Against front 39's estimate** (≈ 0.5 s per pair, ≈ 1300 CPU-h for the relations): the walker is ≈ 300× faster per
whole arrow and per whole 2-path in isolation (§3.1), but the relation stage as a whole is **≈ 12× cheaper (111 vs
1300 CPU-h), not 30×**: per 2-path ≈ 24 ms, per block ≈ 50 ms, all included. Where the time goes (repaired pilot):
whole first types 33 % (W blocks 14 %, C blocks with a complement middle or end 15 %, D 4 %), complement first types
67 % — every 2-path of a complement first type ends with `g_T`, i.e. `n_0(T)` push–pulls on a large walker state
(`n_0` mean 14, up to 68). Improvements not made (each would need validation as in §3.3): (i) the short normal forms of
the `g_T` (1–4 `klrw` terms at the 10 types checked in §2.4, against `n_0` up to 36) as walker words instead of `n_0`
push–pulls — up to `n_0/#terms` on the dominant part; (ii) for `T` complement, `V` whole, the anti-involution of the
algebra puts `g_T` on the right, where it acts on the one-point start state once per first type; (iii) consecutive
chunks reuse right parts (`g_U Z_UV g_V`): 1.6 % reuse with the pilot's random first types, 92 % on all of `sl_6 ω_3`.

**Storage** [measured]: 64 bytes per block (gzip) → ≈ 0.6 GB of relation chunks (330 files of ≈ 2 MB, scratch folder);
Cartan output ≈ 6.6·10⁶ `[q²]` and 2.7·10⁷ `[q³]` entries (scratch); idempotents ≈ 1 MB (`42_data`).

### 5.2b Stages, chunks, checkpoints (`42_prod.py`; only `plan` and `status` were run)

`python3 proofs/checks/42_prod.py plan` writes the chunk lists and a manifest under `ROOT = <scratch>/42_parts/prod_D6_w6/`
(written 01:13: 330 cartan chunks and 330 relation chunks of 100 consecutive first types, 3 idempotent lists of
3390 types each; the 14 `K > 0` types listed as skipped). Each stage part runs as
`caffeinate -i python3 proofs/checks/22_watch.py --mem-gb G --timeout S --log proofs/checks/42_logs/prod_<stage>_<i>of<n>.log -- python3 proofs/checks/42_prod.py run <stage> --part <i>/<n>`
from CB; a part runs its chunks (index ≡ i mod n) one after the other, **each chunk in a fresh subprocess** (memory is
returned between chunks), and skips chunks whose output exists — the checkpoint is one finished chunk (≤ a few minutes
of work lost on an interruption; the idempotent stage uses `42_idem.py`'s own checkpoints every 200 types, `--resume`).
`python3 proofs/checks/42_prod.py status` sums the per-chunk statistics and flags any statistic whose text says
`False`/`FAIL`/`NOT` (rule failures). Order: **(1) cartan → (2) idem → (3) rel → (4) merge/check → (5) Koszul →
(6) verification**; (1) and (2) are independent and can share the processes.

### 5.3 Koszul complex and verification [estimates, not measured]

* *Koszul complex* (39's `39_koszul.py` design: spaces `K_h(T)` level by level from the relation blocks, exact rational
  linear algebra): 39 measured 1515 s and 4.3 GB at 191 770 summands / 4.34·10⁶ components. At `D_6 ω_6`: × 8.7 summands,
  components ≈ 8.7 × (21.7/16.7) × 4.34·10⁶ ≈ 4.9·10⁷. Linear scaling gives ≈ 4 h and ≈ 40 GB **in 39's data layout —
  above the 9 GB budget**; required changes: process level by level keeping only levels `h−1, h` in memory (the
  largest two levels are 18 % of the summands), store components as compact integer arrays (≈ 40 bytes each: ≈ 2 GB
  in all) and write each level to disk. Then ≈ 4–12 h on one core (the blocks are larger than at `sl_7 ω_3`; `b` up to
  92), parallel over first types within a level if needed.
* *Verification* (39's `39_verify.py`: `d² = 0` in the evaluation form and exact membership): 39 needed ≈ 31 min wall on
  5 processes (≈ 2.6 CPU-h) for 5.06·10⁷ `d²` components; at `D_6 ω_6` ≈ 8.7 × 1.7 × 5.06·10⁷ ≈ 7·10⁸ components, i.e.
  ≈ 40 CPU-h at 39's per-component rate if the evaluation is done with the walker (per-product costs are ≈ the same as at
  `sl_7 ω_3`, §3.1, §3.3); 39's per-process memory (≈ 4 GB, it holds the complex) must be reduced by reading the complex
  by levels.

### 5.4 Which case is cheapest: `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (by counts)

| | `D_6 ω_6` | `E_6 ω_1` | `sl_8 ω_4` |
|---|---|---|---|
| types (simples) | 32 948 | 50 604 | 97 301 |
| whole / complement | 22 764 / 10 184 | 40 051 / 10 553 | 64 598 / 32 703 |
| black strands, colour counts | 15: (1,2,3,4,2,3) | 16: (2,2,3,4,3,2) | 16: (1,2,3,4,3,2,1) |
| `|G|` (walker state size bound) | 3456 | 6912 | 3456 |
| longest run | 4 | 4 | 4 |
| dimension of the variety (top `h`/2) | 15 (`OG(6,12)`) | 16 (`E_6/P_1`) | 16 (`Gr(4,8)`) |
| Koszul summands | 1 666 274 (exact) | not computed (29 §7: terms run 2.5–5 × `D_6 ω_6`) | not computed (10–30 ×) |
| blocks (if the out-degree is similar, ∝ types) | 9.6·10⁶ (exact) | ≈ 1.5·10⁷ | ≈ 2.8·10⁷ |
| colours (value sets for D / `T = V` blocks must exceed this, §4.3) | 6 (`QD = 8`) | 6 (`QD = 8`) | 7 (`QD = 8`, or 10 for margin) |
| relations, CPU-h (D6 measured; others scaled by blocks, complements and state size — estimates) | ≈ 111 | ≈ 250–350 | ≈ 350–450 |

(colour counts and `|G|` read off the cover states of 29 §4.9; type counts 26 §1.4 / 29 §7.) **`D_6 ω_6` is the cheapest
of the three on every count**: fewest types, fewest complements in absolute number except `E_6 ω_1` (similar), smallest
`|G|` together with `sl_8 ω_4`, one strand less. `E_6 ω_1` is next (≈ 1.5 × the blocks, `|G|` doubled, so walker states
up to twice as large); `sl_8 ω_4` is ≈ 3 × in types and blocks and has three times the complements — and neither has
its family certified to the extent of 29 (29 §7: estimates only).

## 6. Item (d): Cartan data, types and classes

* **Types and classes on disk** (`29_data/types_D6_w6.json.gz`): 32 948 classes = the number of simples (26 §1.4):
  22 764 whole states, 10 166 integral complement combinations, 18 with Laurent coefficients; each with its source state.
  **Complete and certified** [literature/refereed]: every class is certified as the class of an indecomposable
  projective in its self-dual shift by 29's procedure (Lemma 29.1, Thm 29.B; R29) on top of 30 Thm 30.1 (positivity,
  self-duality; R30, R30b); completeness = the count; the leading-state rule 29.A is a theorem modulo literature in all six
  project cases (33, R33) — and is not needed for the certification of the outputs (29 §8). (F1) to degree 1 and (F4)
  hold for all classes (`29_logs/f4_D6_w6.log`: `[q^1]C′ ≤ 1`, 715 130 ordered arrows, connected). [Note: STATUS row 35
  and 35 §2′ say "(F5) not computed at `D_6 ω_6`"; the first half of (F5), `[q¹]C′ ≤ 1`, *is* in 29's log.] Not on disk
  before this front: the decompositions of the sources (now `42_data/decomp_D6_w6.json.gz`, §2.1) and `[q^{2,3}]C′`.
* **`[q^k]C′`, `k ≤ 3`, on the pairs that matter** (`42_cartan.py`): rows `[q^e]C′_{T,·}`, `e = 0…3`, for any list of
  first types `T` over all 32 948 types `V`, from the Gram series of the states in the combinations of the `T`'s
  (29_fam / 26_kern, read-only) — never the dense `32 948²` matrix. Measured on the pilot's 100 rows: 2029 states, 103 s
  of series (2 threads), 1.3 GB; all checks hold (§4.1). The pairs that matter for the relations are the 9.58·10⁶ block
  pairs (`T`, `V` joined by a 2-path; `[q²]C′` is the C-block certificate and the W/D check `b = [q²]C′`); `[q³]C′`
  (for the next step of the resolution) is stored for the same rows. **Calibration on 100 complement first types**
  (types 30000–30099; log `42_logs/cartan_D6_w6_calib_compl100.log`, exit 0, 433 s, 1.56 GB, one thread on the shared
  machine) [computed, exact]: 3230 states in their combinations (32 per complement type: almost no sharing inside a
  chunk), 4.53·10⁷ pairs, series 404 s (8.9 µs per pair); all checks hold (no negative power, `[q^0]` = δ, `[q^1]` = the
  arrows, symmetry on 4950 pairs at `q^0…q^3`); 19 979 non-zero `[q²]C′`, 81 945 non-zero `[q³]C′` (200 and 820 per
  row). **Production estimate:** (i) as run here, per chunk of 100 first types: whole first types cost one state each
  (22 764 states, ≈ 47 CPU-min), complement first types ≈ 32 states each (≈ 3.3·10⁵ state series, ≈ 11.4 CPU-h) —
  ≈ 12 CPU-h in all, ≈ 4 h wall on 3 processes, ≤ 1.6 GB each (`42_prod.py run cartan`); (ii) cheaper, not implemented:
  one series pass over the 32 948 states of all combinations (≈ 4.6·10⁸ pairs, ≈ 70 CPU-min), keeping `[q^{0…3}]` per
  state (≈ 1100 non-zeros per state, ≈ 0.4 GB in compact arrays) and summing the rows of each combination — the 18
  Laurent types by (i). Output ≈ 200 non-zero `[q²]C′` and ≈ 800 `[q³]C′` per row: ≈ 6.6·10⁶ and 2.7·10⁷ entries in all
  (≈ 80 MB and ≈ 320 MB as compact arrays; in the scratch folder by the 50 MB rule).

## 7. Item (e): what production stores for a later exact certificate

Per block (`42_rel.py`, record of `"T,V"`): kind; middles; `b`; for W/D the exact coordinate matrix `X` (rationals,
constant over the value sets — the relation space is its left kernel, exact given `X`); for D also `bfull`, the start
points `g` used for the run-sum part; for C: rank mod `P`, the certificate flag, the start points `g`, the seed of the
random projection (`proj`), and the reconstructed relation rows (or the mod-`P` kernel `rmod` where reconstruction failed);
for all: the relation rows (rationals). Per run (`meta`): value-set seed (39), `Q` and `QD` (the D blocks and the C
blocks with `T = V` use the `QD = 8` value sets, whose first 4 are the main ones; their stored points refer to these),
the block kinds run, the run seed, the time per first type, the coset `d` of every arrow element used (so the elements
`Z_TU` are explicit), and for every complement type **used by the stored blocks** the idempotent coefficients `γ_D`
with their cosets `D` (`n_0`, rank certificate). What is already exact: the C-block rank certificate (rank mod `P` of
an evaluation ≤ true rank, `≤ [q²]C′` by the basis count) makes the kernel exact **mod `P`**; the W/D coordinates are exact
if their reconstruction is right; the idempotents are exact mod `P` (§2.2). What remains for an exact certificate: the
rational lifts (relation rows, `X`, `γ`) — e.g. by an exact evaluation over `ℚ` of the stored 2-path elements at the
stored points, or by `klrw` products (≈ 0.2–0.6 s per product at `sl_7 ω_3`, 39 §4; at `D_6 ω_6` 0–31 s per small
block and 288 s for a D block with `k = 14`, §4.4 — too slow for all 9.6·10⁶ blocks, so the evaluation route).

