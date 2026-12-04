# 42. D_6 ω_6 (so_12, half-spin): theory, engine, pilot and production plan for the local pipeline

## RESUME NOTES

### CURRENT STATE (2026-12-04 00:15) — §1 (run 4) done; §3.1 walker done; decompositions done; engine for complements next

* Front 42 started 2026-12-03 23:48 (clock). Read: 39 (all), STATUS rows 26, 29–40, 35 (§§0–7), 29 §§4.4–6.1, 26 §1.1,
  CONVENTIONS; R35b §§2–5 (at the coordinator's request, 00:10).
* Done: §1 (run-4 idempotent, exact `klrw` checks); §3.1 (walker validated against 39's engine at `D_6 ω_6`, speed
  ≈ 300×); 42_decomp (all 10 184 complement sources decomposed exactly, `42_data/decomp_D6_w6.json.gz`).
* Running: selftests A5_w3, D5_w5, A6_w3 (short; logs `42_logs/selftest_<case>.log`).
* Next: `42_idem.py` (complement idempotents by the annihilator construction of §2), `42_rel.py` (walker pipeline),
  validation against 39 / stored blocks, Cartan `[q²]C′` for the pilot, pilot, production plan.
* Files of this front: this write-up; scripts `proofs/checks/42_*.py`; logs `proofs/checks/42_logs/`; data
  `proofs/checks/42_data/`; scratch `<scratchpad>/42_parts/`.

## 0. Task and answer (kept current)

(to be filled)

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
[`42_lib.Eng`; mathematically identical to 39's base-point values, proved by the displayed formula.]

**Validation against front 39's engine** (`42_selftest.py`, same `G` ordering and same random value sets, seed 39)
[computed, probabilistic; equality mod `P` at all value sets]:

| case | push–pulls of random cosets (first 20 in 39's order) | 2-paths of whole arrows | control | time walker / 39 (median) |
|---|---|---|---|---|
| `D_6 ω_6` (`Q = 4`, runs `≤ 3`) | 40/40 (34 with a same-colour inversion) | 40/40 | detected | 1.7 ms / 167 ms; mean 2.2 ms / 1.48 s; max 14 ms / 23.8 s |

(log `42_logs/selftest_D6_w6.log`, exit 0 after 942 s — the time is front 39's engine). The smaller cases are in §3.4.

**Speed at `D_6 ω_6`** (`42_time.py D6_w6 1000`, `Q = 4`, log `42_logs/time_D6_w6_whole.log`) [computed]:

| quantity (1000 random whole arrows / 2-paths) | median | mean | p90 | p99 | max |
|---|---|---|---|---|---|
| coset enumeration `s → u` (all cosets; median 24, max 1728 cosets) | 1.0 ms | 2.3 ms | 5.2 ms | 21 ms | 101 ms |
| whole arrow (`δ = 1` push–pull, classes on `M_s`) | 0.8 ms | 1.6 ms | 3.4 ms | 14 ms | 40 ms |
| whole 2-path (two push–pulls at the base point) | 1.0 ms | 1.6 ms | 3.2 ms | 9.5 ms | 20 ms |

Front 39 measured 0.05 s median, 0.46–0.51 s mean, ≈ 10 s max per arrow and per pair at `D_6 ω_6` (39 §4). Speed-up
on the mean: **≈ 300×** per arrow / pair (≈ 670× on the selftest's mix of cosets); the set-up is 3 s instead of 27–31 s.
Every arrow sampled had exactly one `δ = 1` coset and `min δ = 1` ((H-a), (H-b) at the arrow) 1000/1000.
