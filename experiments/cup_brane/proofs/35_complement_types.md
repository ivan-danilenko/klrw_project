# 35. Complement types: explicit idempotents and degree-1 maps

## RESUME NOTES (keep current)

**State at hand-back, 2026-12-03 about 02:50 PST. Nothing of mine is running** (I stopped my battery jobs at 02:46: the
machine was asleep most of the time since about 16:45 on 12-02 — about 10 s of CPU per 15 min of wall time — and the
watchdog's wall-clock timeouts would only have cut the runs again).
* Done and recorded: sl_6 ω_3 everything except §3.4 (decompositions; idempotents = stored, p1 with controls and with
  parameters; scalar Lemma 35.5; sl_3 model; arrows, Rule SHORT; leading states; 2-cycles C 117/117, W 150/150);
  D_6 ω_6 cover (§7); D_5 ω_5 blind: P35.1–P35.3 held, P35.4 consistent on 200 of 1970 arrows, P35.5 16/76 consistent,
  P35.6 not run.
* **To finish the D_5 ω_5 blind test** (prediction file `checks/35_data/pred_D5_w5.txt`, SHA-256
  `8819c9f075c2131736fc533effba57d1741d54e66e6b5e314887a1c0c4f6dc61`, unchanged): from `experiments/cup_brane`, on an
  awake machine, one at a time (the scratch copy `<scratchpad>/35_parts/run_D5b.sh` contains exactly these lines; it
  needs the formula-idempotent cache `<scratchpad>/35_parts/G_D5_w5_p1.pkl`, rebuilt automatically if missing):
  `python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 21600 --log proofs/checks/35_logs/arrows_D5_w5_p1.log -- python3 proofs/checks/35_blind.py proofs/checks/35_data/pred_D5_w5.txt -- sage -python proofs/checks/35_arrows.py D5_w5`
  (about 40 CPU-min), then `35_arrowrule.py D5_w5 proofs/checks/35_data/arrows_D5_w5_p1.json`, then
  `35_cycles.py D5_w5 --types C`, `35_cycles.py D5_w5 --types W --max 150`, `35_lead.py D5_w5` — each through
  `35_blind.py` with the same prediction file, under the watchdog.
* sl_6 ω_3 §3.4 (not run): `sage -python proofs/checks/35_arrows_ctl.py A5_w3 200`,
  `sage -python proofs/checks/35_idem.py A5_w3 --generic`, `sage -python proofs/checks/35_klrw.py A5_w3 12` (each under the
  watchdog, logs `35_logs/{arrows_ctl,idem_A5_w3_generic,klrw}_A5_w3.log`).
* Interrupted / superseded logs are kept with a note at their end (`*_v1_*`, `*_v2_*`, `*_stopped_*`, `*_killed_*`,
  `*_failed_*`).
* History: started 2026-12-02 about 12:15; read 26, 29, 30, 32, 33, R32; all predictions for D_5 ω_5 recorded at
  15:45:07 before any D_5 ω_5 run; interrupted by machine sleep from about 16:45; resumed 20:45 on the coordinator's
  message.

## 0. Summary

**Answer.** Yes, in every case computed: the complement idempotents, and the degree-1 maps into and out of complement
types, have an explicit split–cross–merge form written from the states, exactly as for whole types. What is not read
off the states is (i) the decomposition of the chosen state's projective (an exact Gram-series computation), and (ii) in
a few places whether a push–pull element is non-zero.
1. **Idempotents — Theorem 35.2, proved modulo 30 Thm 30.1(d′) (positivity).** If a state `x` contains the type `T`
   once and every other summand `V` once, in degree 0, then
   `g_T = g_x − Σ_V Φ_{x→V}Φ_{V→x}/λ_V`, with `Φ` the push–pull elements `g ψ_d ψ_w g` of the unique `δ = 0` double cosets
   (times the idempotent `g_V` when `V` is itself a complement: a recursion, depth ≤ 3 in sl_6 ω_3), and `λ_V` the scalar
   of `Φ_{V→x}Φ_{x→V} = λ_V g_V`; for whole `V` and an inversion-free move `λ_V = r^{f}·π_*(E/e_K)`, a Gysin integral,
   which for a pure split is `r^{f_t} Σ_A Π(bigon coefficients)·π̃(monomial)` (Lemma 35.5). `g_T` is canonical (the unique
   primitive idempotent of `End(P′_x)_0 ≅ κ^{1+|S|}` with image `P′_T`), so it does not depend on any choice. 26's source
   states satisfy the hypothesis in both triple-colour cases (all other summands multiplicity one, degree 0; whole ones
   with a unique inversion-free `δ = 0` move). **Computed: the formula equals the stored idempotents for all 117
   complements of sl_6 ω_3 and — blind — all 76 of D_5 ω_5, exactly, at parameters 1 and with all parameters kept**;
   every `λ_V` is a signed monomial in `r, t, u`, `±1` at parameters 1; negative controls (wrong scalar, omitted
   summand, wrong coset) detected 1076/1076 and 805/805. The sl_3 model `e_{121}` is reproduced exactly.
   *Leading states:* they differ from 26's source states in all 193 cases; they contain shifted pairs `P′_V⟨1⟩ ⊕
   P′_V⟨−1⟩` (8 types of sl_6 ω_3, 28 shifted summands at D_5 ω_5), never other multiplicities. Proposition 35.3
   (triangular version, proved) handles them; the needed maps are push–pull elements and, for a shifted pair, the
   push–pull of its unique `δ = −1` coset times one dot (computed). All 117 leading-state idempotents of sl_6 ω_3 built,
   idempotent and isomorphic to the stored types (D_5 ω_5: 16 of 76 before the run was cut, all fine). At the leading
   states the idempotent is explicit but not canonical.
2. **Maps — Proposition 35.4 (proved): every map between `T` and a neighbour is `g_TΦ_Dg_U` up to a scalar, for
   any `δ = 1` coset `D` with non-zero sandwich; Rule SHORT (computed): the coset with non-zero sandwich and shortest
   braid gives the stored canonical arrow exactly, scalar 1, at all 2246 arrows with a complement end in sl_6 ω_3**;
   every other coset gives `0` or `±α`. So the `±1` normalisation of 31/R31 is the one these elements give (signs only
   between cosets). Not proved; the D_5 ω_5 blind test of it was cut by the machine sleeping: consistent (exact,
   `κ = 1`) on the first 200 of its 1970 arrows, the rest not run.
3. **Diagonal relations.** With these maps and idempotents and no stored element, Rule 32.8 (`D(T)` = kernel of the
   identity components of the 2-cycles) holds, certified type by type (rank = `[q²]C′_{TT}`), at all 117 complement
   types of sl_6 ω_3 and at 150 random whole types with a complement neighbour (of 540); equal to R31's `D(T)` at all.
   D_5 ω_5: not decided (run pending).
4. **Threshold.** The idempotent of the projective cover of the cup at `D_6 ω_6` (type 32805, cut from the cover
   state `s_c`, which is also its leading state): `g = e_{s_c} − e_{s_c}ψ_dψ_{w^t}g_tψ_{d^{-1}}e_{s_c}/λ`, `t` the whole state
   of 17033, `λ = 2·r_3^3r_4^3r_5r_6·t_{32}^2t_{34}t_{43}t_{45}t_{46}t_{54}t_{64}` (computed from the operator; the move has a
   same-colour inversion, so the closed formula does not apply and `λ ≠ 0` is a computed input). With 29's
   decomposition (re-derived here from three exact Gram coefficients) and Prop. 29.3 it is a theorem that this is the
   cover idempotent, given `λ ≠ 0`; idempotency was checked in the polynomial representation; no klrw check at 17
   strands, no arrows out of the cover.
**Where it fails or is open:** no proof of Rule SHORT, of `κ, λ ∈ {±1}` at parameters 1, or of a combinatorial
criterion for a vanishing sandwich; at leading states the idempotent is not canonical; at `D_6 ω_6` the closed Gysin
formula is not available; the D_5 ω_5 blind tests of the maps (200/1970 done), leading states (16/76) and
diagonal rule (not started) are unfinished; the element-level klrw sample and the controls of §3.4 were not run.

## Predictions

(D_5 w5 predictions are written here, and into `checks/35_data/pred_<name>.txt`, before any D_5 w5
complement data is read or any D_5 w5 run of a front-35 test script is made. Every front-35 script run on D_5 ω_5
is started through `checks/35_blind.py`, which prints the SHA-256 and the contents of the prediction file at the top of
the log before starting the test.)

**Recorded 2026-12-02 15:45:07 PST** in `checks/35_data/pred_D5_w5.txt` (SHA-256
`8819c9f075c2131736fc533effba57d1741d54e66e6b5e314887a1c0c4f6dc61`), before any front-35 script touched D_5 ω_5 and
before any D_5 ω_5 complement data (types, decompositions, idempotents, arrows, relation spaces) was opened by me.
Everything that was found on sl_6 ω_3 was known at that time (§§3–6.1). The file is the authoritative wording; summary:
* **P35.1** (source states): every other summand multiplicity 1 in degree 0; whole summands: one `δ = 0` coset, none
  `< 0`, inversion-free; complement summands occur (recursion needed). Leading states: multiplicities `1` or `q + q^{-1}`.
* **P35.2**: the formula of Theorem 35.2 equals the stored `g_U` for all 76, idempotent; all controls detected.
* **P35.3**: `λ_V = ±1` at parameters 1; with parameters: formula = stored, every `λ_V` a signed monomial, closed Gysin
  formula = `λ_V`, every whole-summand move a pure split, Lemma 35.5's assignment sum = `λ_V`, non-zero integrals `±1`.
* **P35.4**: at every arrow with a complement end: no `δ ≤ 0` coset; `κ_D ∈ {0, ±1}`; Rule SHORT without ties gives the
  stored arrow exactly.
* **P35.5**: leading-state idempotents (Prop. 35.3, push–pull and push–pull-times-dot candidates) exist for all 76, are
  idempotent and isomorphic to the stored types; shifted pairs have exactly one `δ = −1` and no `δ = +1` coset.
* **P35.6**: at all 76 complement types and 150 sampled whole types with a complement neighbour, certificate 35.6 with
  identity components holds and the kernel equals R31's `D(T)` (arrows by Rule SHORT, no stored element); controls
  (n1), (n3) detected at more than 90 % of the types where they apply.

### Outcomes (D_5 ω_5; recorded as they came, the predictions above unchanged)

* **P35.1 HELD** [`35_logs/decomp_D5_w5.log`, 259 s, 1.61 GB; data `35_data/decomp_D5_w5.json`; the log begins with the
  prediction file and its SHA-256]. Source states: 1–10 other summands per type; 291 whole summands, all multiplicity 1
  in degree 0, each with exactly one `δ = 0` coset, none `< 0`, none with an inversion; 38 complement summands (all
  multiplicity 1, degree 0). Leading states: 361 whole summands of multiplicity 1, 28 with `q + q^{-1}`, 34 complement
  summands; no other multiplicities. As in sl_6 ω_3, source state ≠ leading state for all 76.
* **P35.2 HELD** [`35_logs/idem_D5_w5_p1_ctl.log`, 1410 s, 0.33 GB; data `35_data/idem_D5_w5_p1_0_76_ctl.json`]:
  **`g_U(formula) = g_U(stored)` exactly for all 76**, all idempotent; controls detected: `λ` doubled 329/329, summand
  omitted 329/329, `δ = 2` coset instead 147/147 (144 summands without a `δ = 2` coset). `λ_V = ±1` at parameters 1
  (whole 155 `+1` / 136 `−1`; complement 26 / 12); closed Gysin formula = `λ_V` at all 291 whole summands (first half of
  P35.3 held).
* **P35.3 HELD** [`35_logs/idem_D5_w5_params.log`, 804 s; `35_logs/lamrule_D5_w5.log`, 27 s]: with all parameters
  kept, formula = stored for all 76, idempotent; every `λ_V` (whole and complement summands) is a signed monomial, e.g.
  `−r_3^3r_5u_5t_{32}^2t_{34}`, `r_2^2r_3^2t_{21}t_{23}t_{32}t_{35}`; closed Gysin formula = `λ_V` at all 291 whole
  summands; all 291 moves are pure splits; Lemma 35.5's assignment sum = `λ_V` at all 291 (252 with one assignment, 39
  with two of which one has integral 0); non-zero integrals `+1` (155) / `−1` (136).
* P35.4, P35.5, P35.6: the first runs were cut by the wall-clock timeouts during machine sleeps (logs
  `arrows_D5_w5_p1_v1_killed_wallclock_during_sleep.log`: 800 of 1970 arrows, no result printed;
  `lead_D5_w5_v1_killed_wallclock.log`: 16 of 76 leading-state idempotents built before the kill, **all 16 idempotent
  and isomorphic to the stored types**, all slots unshifted); rerun in `run_D5b.sh` (see RESUME NOTES).
* **P35.4 — partial, consistent (not decided)** [rerun `35_logs/arrows_D5_w5_p1_v2_stopped_by_me_machine_asleep.log`
  (begins with the prediction and its SHA-256), stopped by me at 02:46 because the machine was asleep most of the time
  (13 051 s wall for 200 arrows) and the wall-clock timeout would have cut it; partial data
  `35_data/arrows_D5_w5_partial.json`, summary `35_logs/summ_arrows_D5_w5_partial200.log`]: on the **first 200 of the
  1970 arrows** (in sorted order; all of them whole → complement): no coset with `δ ≤ 0`; every `Z_D` proportional to
  the stored arrow with `κ_D ∈ {0, 1, −1}`; **Rule SHORT has no tie and gives the stored arrow exactly (`κ = 1`) at all
  200**; at 1 of them the shortest coset gives 0 and Rule SHORT takes the next; 29 of the 200 `D*` have a same-colour
  inversion. The other 1770 arrows (incl. all complement → whole and complement → complement ones) were not reached.
* **P35.5, P35.6 — not decided**: not run to the end (P35.5: 16 of 76 done, all as predicted; P35.6: never started,
  it needs the arrow table of the full P35.4 run).

## 1. Setting, notation, standing facts

Conventions of README / 01 / 26 / 32: product `ab` = first `a`, then `b`; left modules, `P_s = Ae_s`,
maps act by right multiplication, so `a ∈ g_xAg_y` is a map `Ag_x → Ag_y`. For a state `x`: runs, `N_x`,
`g_x` = product over the runs of the stored divided-power idempotents (`r^{-1}x_iψ_i`, resp.
`r^{-3}x_i^2x_{i+1}ψ_iψ_{i+1}ψ_i` on runs of length 2, 3: 26 §4, `26_koszul.nh_idempotent`),
`P'_x = Ag_x⟨N_x⟩` (balanced), `m_x = [P'_x]`, `G_{xy} = dim_q Hom(P'_x, P'_y)` (26 Lemma 26.1),
`Hom(P'_x, P'_y)_k = (g_xAg_y)_{k+N_x−N_y}` ("balanced degree `k`"). Double cosets `D: x → y`, run-minimal
representative `d`, `δ(D) = deg ψ_d − N_x − N_y + 2N_d` (26 Lemma 26.2), `ncc(d)` = number of
same-colour pairs inverted by `d`. Push–pull element of `D` (32 §2, bubble-sort words):
`Φ_D := g_x ψ_d ψ_{w^y} g_y`, `w^y` = the block reversal inside the runs of `y`.
Polynomial representation `V = ⊕ V_x` (01 Def. A.2, right action, faithful, 01 Thm A.5(v));
`M_x ⊂ V_x` the polynomials symmetric in every run of `x`; for `a ∈ g_xAg_y` its operator `M_x → M_y`
is `f ↦ Σ_σ c_σ f^σ` (`σ` substitutions modulo `S_x` on the input side; unique by Dedekind's lemma, 32 §3).
Implementation: `checks/R32_lib.py` (the referee's independent representation, validated against
klrw products in R32 §2.0), used read-only through `checks/35_lib.py`.

Standing facts used (with their status): (F1) basis theorem; positivity and self-duality in the
self-dual normalisation, `Hom(P'_V, P'_W) ∈ δ_{VW} + qℕ[[q]]` for indecomposable `P'_V, P'_W`
(30 Thm 30.1(d′), a theorem modulo 30's literature); the classes `b_V` of the types are the stored
families (26/29; certified, = Lusztig's canonical basis by 30 Thm 30.1), so decompositions
`m_x = Σ_V c_V(q) b_V` are computed exactly as `c = C′^{-1}⟨b, m_x⟩` from the Gram series (no KLRW
product). The word *type* means an isomorphism class of indecomposable graded projectives up to
shift; *whole*, *complement* as in 26 §1.7.

## 2. The splitting formula (proved)

**Lemma 35.1 [proved].** Let `x, y` be states (not necessarily whole) and `D: x → y` a double coset
with run-minimal representative `d`.
(a) `deg Φ_D = δ(D) + N_x − N_y`, i.e. `Φ_D ∈ Hom(P'_x, P'_y)_{δ(D)}`.
(b) If `ncc(d) = 0`, then `Φ_D ≠ 0` and it acts on `M_x` by `f ↦ r^{f_y} π^y_*(A_d·f∘τ_d)`
(notation of 32 Prop. 32.4(a)).
(c) If `ncc(d) = 0`, the identity component of the operator of `Φ_DΦ_{D^{-1}}` on `M_x` is
`r^{f_x+f_y} π^x_*(E_{xy}/e^y_K)` (32 Prop. 32.4(c)).
(d) If `D_1, …, D_m` are distinct double cosets `x → y` with `ncc = 0`, the operators of
`Φ_{D_1}, …, Φ_{D_m}` on `M_x` are linearly independent over `κ`.
*Proof.* (a) is the computation of 32 Lemma 32.2, which uses only `δ = ess − 2ncc − f_x − f_y`
(26 Lemma 26.2 with `N_x = N_K + f_x`, `N_y = N_K + f_y`), `deg ψ_d = ess − 2ncc` and
`deg ψ_{w^y} = −2f_y`; no wholeness and no arrow is used. (b), (c) are 32 Prop. 32.4(a), (c): their proofs
(checked by R32 §1) use Lemma 32.A only in the form "`V_x g_x = M_x` and `f·g_x = f` on `M_x`", which
holds for every state because every run factor of `g_x` is `r^{-ℓ(w_0)}x^aψ_{w_0}` (the wholeness in
32's hypothesis (H1) is used nowhere in (a), (c)), and Lemmas 32.B, 32.C, which are about arbitrary
states. (d) The operator of `Φ_{D_i}` is `Σ_{v ∈ S_y/S_K} c_v·(f ↦ v(f∘τ_{d_i}))` with all `c_v ≠ 0`
(proof of (b)); the substitutions `v τ_{d_i}` lie in the double coset `S_y τ_{d_i} S_x`, and substitutions
from different double cosets define different characters `f ↦ f∘σ` of `M_x ∖ 0` (they agree on
`M_x` iff they differ by `S_x` on the right). By Dedekind's lemma all these characters are
linearly independent over `Frac(V_y)`, so operators supported on disjoint sets of them are
independent. ∎

**Theorem 35.2 (splitting at a multiplicity-free state) [proved, modulo 30 Thm 30.1(d′)].** Let `x`
be a state and `T` a type with
  (H1) `m_x = b_T + Σ_{V ∈ S} b_V`, `S` a set of types `≠ T` (every summand once, in degree 0);
  (H2) every `V ∈ S` is whole with a whole state `t_V`, or a complement for which an idempotent
       `g_V ∈ (g_{s_V}Ag_{s_V})_0` with `Ag_V⟨N_{s_V}⟩ ≅ P'_V` is given (recursion);
  (H3) every double coset `x → t_V` (`V ∈ S` whole) and `x ↔ s_V` (`V ∈ S` complement) with
       `δ = 0` has `ncc = 0` (only used to know `Φ ≠ 0` without computing it).
Then:
(a) *Whole `V`:* there is exactly one double coset `D_V: x → t_V` with `δ = 0`, and none with `δ < 0`.
    With `a_V := Φ_{D_V}` and `b_V := Φ_{D_V^{-1}}`: `b_Va_V = λ_V g_{t_V}` with
      **`λ_V = r^{f_x+f_t} · π^{t}_*(E_{t x} / e^{x}_K)`** (`t = t_V`; Lemma 35.1(c) for the move `d_V^{-1}`),
    a non-zero constant.
(b) *Complement `V`:* the `Φ_D`, `D: x → s_V` with `δ(D) = 0`, span `Hom(P'_x, P'_{s_V})_0`; for some
    such `D` and some `D′: s_V → x` with `δ = 0`, `a_V := Φ_Dg_V ≠ 0`, `b_V := g_VΦ_{D′} ≠ 0`, and then
    `b_Va_V = λ_Vg_V` with `λ_V ∈ κ^×`.
(c) `ε_V := a_Vb_V/λ_V` (`V ∈ S`) are pairwise orthogonal idempotents of `(g_xAg_x)_0`, and
      **`g_T := g_x − Σ_{V ∈ S} a_Vb_V/λ_V`**
    is an idempotent with `Ag_T⟨N_x⟩ ≅ P'_T`. It is the unique primitive idempotent of
    `(g_xAg_x)_0 ≅ κ^{1+|S|}` (a product of fields) with image `≅ P'_T`; in particular **it does not
    depend on any choice** (cosets in (b), reduced words, scalings of `a_V, b_V`).
*Proof.* `End(P'_x)_0 = ⊕_{V,W ∈ S∪{T}} Hom(P'_V, P'_W)_0 = κ^{1+|S|}` by (H1) and positivity
(`Hom(P'_V,P'_W)_0 = δ_{VW}κ`); its idempotents are the 0/1-vectors.
(a) `G_{x t} = ⟨m_x, b_V⟩ = C′_{VV} + Σ_{W ≠ V} C′_{WV} ∈ 1 + qℕ[[q]]` (C′ symmetric, (H1), positivity);
by 26 Lemma 26.2, `G_{xt} = Σ_D q^{δ(D)}H_D` with `H_D ∈ 1 + q²ℕ[[q²]]`, no cancellation; so `δ(D) ≥ 0` for
all `D` and exactly one `D` has `δ = 0`. `a_V, b_V` have balanced degree 0 (Lemma 35.1(a)) and are
non-zero (Lemma 35.1(b), (H3)); `Hom(P'_x, P'_t)_0` and `Hom(P'_t, P'_x)_0` are one-dimensional
(`[q^0]G = 1`) and `P'_t ≅ P'_V` is a direct summand of `P'_x`, so the composition pairing between
them is non-degenerate: `b_Va_V = λ_V g_t` with `λ_V ≠ 0` (`End(P'_t)_0 = κ`). Since `g_t` acts as the
identity on `M_t`, `λ_V` is the identity component of the operator of `b_Va_V`, which is Lemma
35.1(c) for the move `d_V^{-1}: t → x`.
(b) `Hom(P'_x, P'_{s_V})_0` has dimension `[q^0]G_{x s_V} = #{D : δ(D) = 0}` (no negative `δ`, as in (a):
both `m_x` and `m_{s_V}` have all summands in degree 0); by Lemma 35.1(d) and (H3) the `Φ_D` are a basis.
`φ ↦ φ g_V` maps it onto `Hom(P'_x, P'_V)_0 ≠ 0`, so some `Φ_Dg_V ≠ 0`; likewise on the other side;
the pairing argument of (a) gives `λ_V ≠ 0`.
(c) `ε_V² = a_V(b_Va_V)b_V/λ_V² = ε_V`; `ε_Vε_W = a_V(b_Va_W)b_W/(λ_Vλ_W)` and `b_Va_W ∈ Hom(P'_V, P'_W)_0 = 0`
for `V ≠ W`. `Aε_V ≅ P'_V` (shifted): `a_V, b_V/λ_V` are inverse isomorphisms between `Aε_V` and
`Ag_{t_V}` resp. `Ag_V`. So `ε_V` is the coordinate idempotent of `V` in `κ^{1+|S|}`, and `g_x − Σ ε_V`
is the coordinate idempotent of `T`. ∎

*Remarks.* (1) The theorem says nothing about a "normalisation": `g_T` is canonical, so 26's stored
`g_T` (built with klrw basis elements, 26 §4) must be equal to it whenever 26's source state
satisfies (H1); the comparison below is a check of the computation. (2) `λ_V` is a Gysin
integral of degree 0 (the push-forward along the fibre of the run splitting `t → x` of the product of
the bigons of the move divided by the Euler class of the merge). (3) Only (H3) is a computed input
besides (H1); without (H3) `Φ ≠ 0` and the spanning in (b) have to be computed. (4) The sl_3 model:
`x = 121`, `T = 2 1^{(2)}`, `S = {1^{(2)} 2}`, `t = 112`: the move `d = (1)(2 3)` has `δ = 1 − 0 − 1 = 0`,
`a = ψ_2ψ_1g_t = ψ_2ψ_1` (`ψ_1 x_1ψ_1 = r_1ψ_1`), `b = g_tψ_2`, `ba = g_tψ_2²ψ_1g_t =
g_t(t_{12}x_2 + t_{21}x_3)ψ_1g_t`, acting on symmetric `f` by `r_1∂_1((t_{12}y_2 + t_{21}y_3)f) = −r_1t_{12}f`;
so `λ = −r_1t_{12}` = the Gysin formula `r_1π_*(Q_{12}(y_2,y_3)/(y_1 − y_2))`, `ε = ab/λ = −ψ_2ψ_1ψ_2/(r_1t_{12})`
(`ψ_2ψ_1g_tψ_2 = ψ_2ψ_1ψ_2`), and by the braid relation `ψ_1ψ_2ψ_1 − ψ_2ψ_1ψ_2 = r_1t_{12}e` on `121`
(README) `g_T = e + ψ_2ψ_1ψ_2/(r_1t_{12}) = ψ_1ψ_2ψ_1/(r_1t_{12})`: the two classical idempotents
`ψ_1ψ_2ψ_1/(r_1t_{12})` and `−ψ_2ψ_1ψ_2/(r_1t_{12})` of `e_{121}`. (Hand computation, written out here;
machine check in §3.0.)

## 3. sl_6 ω_3: the decompositions, and the formula against the stored idempotents

### 3.1 Which other summands occur [computed: `checks/35_decomp.py A5_w3`, log `35_logs/decomp_A5_w3.log`, data `35_data/decomp_A5_w3.json`; Gram series only]

For each of the 117 complement types `U`, at two states: 26's **source state** `x` (the state 26 cut
the stored `g_U` from; 26 canon) and 29's **leading state** `l` (Def. 29.2, 29's natural order;
`29_data/tri_A5_w3_V2.json.gz`, mapped to the stored indexing by `[q^0]⟨b, b′⟩ = δ`, a permutation).
In all 117 cases the source state and the leading state are **different** states.

| | source states (26) | leading states (29) |
|---|---|---|
| other summands per type | 1–9 (3, 30, 23, 31, 16, 5, 6, 0, 3 types with 1, …, 9) | 1–9 |
| whole summands, multiplicity `1` (degree 0) | 382 | 425 |
| whole summands, multiplicity `q + q^{-1}` | 0 | 15 (in 8 types: 1045, 1046, 1065, 1067, 1068, 1095, 1108, 1118) |
| complement summands (all multiplicity `1`) | 53 (in 47 types) | 51 (in 45 types) |
| other multiplicities (`≥ 2` in one degree, shifts `≥ 2`) | none | none |
| whole summand: `#{δ = 0 cosets} = [q^0]c_V`, none with `δ < 0`, `ncc = 0` | 382 of 382 | 417 of 425; the 15 shifted ones have one `δ = −1` coset (`ncc = 0`); in the 8 types above one whole summand has a second `δ = 0` coset, with `ncc = 2` (it is accounted for by the shifted neighbour: `[q^0]G_{lt} = c_V(0) + Σ_W [q^1]C′_{VW}[q^{-1}]c_W`) |

So at the **source states every hypothesis of Theorem 35.2 holds** ((H1) by the table, (H3) for the
whole summands; for the complement summands (H3) is checked in §3.2), with a recursion: 70 complements
have only whole summands, 38 need one level of recursion, 9 two levels. At the **leading states**
Theorem 35.2 applies to the 109 types without shifted summands (with the recursion); the 8 others need
the triangular version of §4.

### 3.0 The sl_3 model [computed: `checks/35_model.py`, log `35_logs/model.log`; all parameters kept]

sl_3, black strands `1, 2, 1`, no red strand, `x = (1,2,1)`: the only double coset `x → t = (1,1,2)` has `δ = 0`,
`ncc = 0`; `λ = −r_1t_{12}` from the operator of `ba` and from the Gysin formula; `g_T = e − ab/λ = ψ_1ψ_2ψ_1/(r_1t_{12})`
and `ε = −ψ_2ψ_1ψ_2/(r_1t_{12})` exactly, both idempotent, orthogonal; splitting off `(2,1,1)` instead gives
`λ′ = +r_1t_{12}` and `e − ε′ = −ψ_2ψ_1ψ_2/(r_1t_{12})`. Controls (sign of `λ` flipped; the other summand used in place of
`(1,1,2)`) detected. So the general formula reproduces the classical decomposition of `e_{121}`.

### 3.2 The formula against the stored idempotents [computed: `checks/35_idem.py A5_w3 --controls`, log `35_logs/idem_A5_w3_p1_ctl.log`, data `35_data/idem_A5_w3_p1_0_117_ctl.json`; 678 s, 0.30 GB; parameters 1]

The formula of Theorem 35.2, from 26's source states, with the recursion for complement summands (`a_V = Φ_Dg_V`,
`b_V = g_VΦ_{D′}` with the first `δ = 0` cosets giving non-zero sandwiches), computed in the polynomial
representation (no KLRW product), compared with the operator of the stored klrw element `g_json` on `M_x`:
* **`g_U(formula) = g_U(stored)` exactly for all 117 complement types**; all 117 idempotent.
* whole summands: 382; `λ_V = +1` (186) or `−1` (196) at parameters 1; **the closed Gysin formula equals `λ_V` at all
  382**; every `δ = 0` move inversion-free ((H3)).
* complement summands: 53; `λ_V = +1` (27) or `−1` (26). There are 2–6 double cosets `x → s_V` (and as many back)
  with `δ = 0` (24 × 3, 19 × 2, 5 × 4, 3 × 5, 2 × 6), as Theorem 35.2(b) says (`[q^0]G_{x s_V}` = number of common
  summands); **in all 53 the first coset in each direction (order of `35_lib.cosets_upto`: by `δ`, then `d`
  lexicographically) already gives a non-zero sandwich** and `b_Va_V = λ_Vg_V`. (H3) for these cosets was not
  recorded; the non-vanishing that (H3) would guarantee was computed instead.
* negative controls: `λ_V` doubled for one summand: detected 435/435; one summand omitted: 435/435; the push–pull of a
  `δ = 2` coset in place of the `δ = 0` one: 206/206 (176 summands have no `δ = 2` coset).
By Remark (1) after Theorem 35.2 equality is forced once (H1)–(H3) hold; what this run adds is that the inputs are as
stated (decomposition, cosets, non-vanishing), and a check of both computations (26's klrw construction and mine).

### 3.3 The splitting scalars with all parameters kept [computed: `checks/35_idem.py A5_w3 --keep`, log `35_logs/idem_A5_w3_params.log`, data `35_data/idem_A5_w3_params_0_117.json`; `checks/35_lamrule.py`, log `35_logs/lamrule_A5_w3.log`]

With `r_c, t_{cc′}, u_k` kept as indeterminates: again `g_U(formula) = g_U(stored)` for all 117 (over `ℚ(params)`, the
stored elements read with their Laurent monomials), all idempotent; the closed Gysin formula equals `λ_V` at all 382
whole summands. **Every `λ_V` (whole and complement summands) is a signed monomial** in `r, t, u`, e.g. `−r_3^3u_3t_{32}^2`,
`r_2r_3t_{21}t_{32}`, `r_3^3r_4u_3^2t_{32}t_{45}`. A rule for them:

**Lemma 35.5 (the splitting scalar of a pure split) [proved].** In Theorem 35.2(a) suppose the move `d′ = d_V^{-1}:
t → x` merges nothing (`f_x = 0`: every run of `x` receives strands from one run of `t` only). Call a strand of `t`
*integrated* if its run of `t` is cut into `≥ 2` pieces by `d′`, and for such a run `R` let `f_R` = number of pairs of
`R` in different pieces (`Σ_R f_R = f_t`). The bigons of the move are the pairs `p < q` of `t` inverted by `d′` with
`Q_{t_pt_q} ≠ 1`; write `Q = c_p y_p + c_q y_q` (`c_p = t_{t_pt_q}`, `c_q = t_{t_qt_p}`; for a red pair only the black
strand's `u_k`). An *assignment* `A` chooses for every bigon one of its strands that is integrated, such that every split
run `R` is chosen exactly `f_R` times. Then
  **`λ_V = r^{f_t} · Σ_A (Π_{bigons} c_{A(bigon)}) · π̃^t(Π_{bigons} y_{A(bigon)})`**,
where `π̃^t(h) := |S_K|^{-1} Σ_{w ∈ S_t} w(h/e^t_K)` (the linear extension of the Gysin map `π^t_*` to all polynomials;
`= ∂_{w_0}(hΔ_K)/|S_K|` run by run, a polynomial of degree `deg h − f_t`), so each `π̃^t(monomial)` is a rational number.
*Proof.* `λ_V = r^{f_t}π^t_*(E_{tx})` (Lemma 35.1(c) with `e^x_K = 1`), and `π^t_*(E) = π̃^t(E)` because `E` is
piece-symmetric. `π̃^t = Π_R π̃^R` over the split runs (disjoint variables); `π̃^R` is linear over polynomials in the
other variables and lowers the degree in the variables of `R` by `f_R`, so it kills every polynomial of degree `< f_R`
in them. Expand `E = Π (c_py_p + c_qy_q)` (with the factors of red pairs) into monomials: as the total degree is
`ess = f_t` (`δ = 0`, `ncc = 0`), a monomial survives only if it has degree exactly `f_R` in the variables of every split
run, i.e. it comes from an assignment. ∎
**[computed]** At sl_6 ω_3 all 382 moves are pure splits (no merge), and the lemma's value equals `λ_V` at all 382:
344 have exactly one assignment, 38 have two, one of which has integral 0; every non-zero integral is `±1` (186 `+1`, 196
`−1`). (A first version of the analysis summed over coset representatives instead of `π̃`, which is not well defined
on non-symmetric monomials; it gave the same numbers; log `lamrule_A5_w3_v1_coset_sum.log`.) So at sl_6 ω_3 **`λ_V = ± r^{f_t} · Π_{bigons} c_{A(bigon)}`** for the unique contributing assignment, the sign
being that Gysin integral. (The simpler rule "take the coefficient of the strand whose run is split" decides only 148
of the 382 moves — all correctly — the others have a bigon between two integrated strands, where the run counts decide.)

### 3.4 Further checks on sl_6 ω_3 — NOT RUN at hand-back

Written and queued behind the D_5 ω_5 battery (`<scratchpad>/35_parts/run_A5_extra.sh`, waits for
`35_logs/battery_D5_w5b.done`), not run at hand-back because the machine was mostly asleep from about 16:45 (§ RESUME
NOTES): `35_klrw.py A5_w3 12` (the formula idempotents of 12 complements built as klrw elements over the Laurent ring
and compared with the stored ones — an element-level check independent of the polynomial representation);
`35_idem.py A5_w3 --generic` (the code path for multiplicities `≥ 2`, `split_multi`, which never occurred in the data);
`35_arrows_ctl.py A5_w3 200` (negative controls for Rule SHORT: idempotent left out, twice the element, longest
non-zero coset). Their logs will be `35_logs/{klrw,idem_A5_w3_generic,arrows_ctl}_A5_w3.log` if they run.

## 4. Leading states: shifted summands (the triangular version)

**Proposition 35.3 (splitting with shifted summands) [proved, modulo 30 Thm 30.1(d′)].** Let `x` be a state and
`m_x = b_T + Σ_j b_{V_j}q^{k_j}`, one *slot* `j = (V_j, k_j)` per copy of `P'_{V_j}⟨k_j⟩`, all `V_j ≠ T`, and no two
slots with the same type in the same degree. Let `a_j ∈ Hom(P'_x, P'_{V_j})_{−k_j}`, `b_j ∈ Hom(P'_{V_j}, P'_x)_{k_j}`
(elements of `g_xAg_{V_j}`, `g_{V_j}Ag_x`; `g_{V_j}` the idempotent of `V_j`) with `b_ja_j = λ_jg_{V_j}`, `λ_j ≠ 0`. Put
`N_{ij} := b_ia_j ∈ Hom(P'_{V_i}, P'_{V_j})_{k_i−k_j}`. Then `N_{ij} = 0` if `k_i < k_j`, or `k_i = k_j` and `i ≠ j`; so
`N = Λ + U` (`Λ = diag(λ_j g_{V_j})`, `U` nilpotent: strictly triangular for the order by decreasing `k`), `N` is
invertible with `N^{-1} = Σ_{m ≥ 0}(−Λ^{-1}U)^mΛ^{-1}` (a finite sum), and
  **`g_T := g_x − Σ_{i,j} a_j (N^{-1})_{ji} b_i`**
is an idempotent of `(g_xAg_x)_0` with `Ag_T⟨N_x⟩ ≅ P'_T`. If all `k_j = 0` this is Theorem 35.2 (`U = 0`).
*Proof.* `Hom(P'_V, P'_W)_k = 0` for `k < 0`, and for `k = 0`, `V ≠ W` (positivity); this gives the vanishing of
`N_{ij}`. With `Y = ⊕_j P'_{V_j}⟨k_j⟩`, `α = (a_j): P'_x → Y`, `β = (b_i): Y → P'_x`, "first `β`, then `α`" is `N`
(right action), and `ε = αN^{-1}β` satisfies `ε² = αN^{-1}(βα)N^{-1}β = ε`; `β` is a split injection (`β·α·N^{-1} = 1_Y`),
so `Im ε ≅ Y`, `P'_x = Im ε ⊕ Im(1 − ε)` and `[Im(1 − ε)] = m_x − [Y] = b_T`; graded Krull–Schmidt and the linear
independence of the classes of the indecomposable projectives give `Im(1−ε) ≅ P'_T`. ∎
*Existence of `a_j, b_j` among push–pull elements* is not proved in general (the push–pull elements of the
`δ = −k_j` cosets need not span `Hom(P'_x, P'_{V_j})_{−k_j}` when cosets with `δ < −k_j` exist: those contribute with
dots); it is **computed** below: in every slot the first suitable pair of push–pull elements (in the order of
`35_lib.cosets_upto`) is found and recorded. Unlike Theorem 35.2, `g_T` here is **not canonical** (when `T` is
adjacent to a slot `(V, −1)`, `Hom(P'_T, P'_V⟨−1⟩)_0 = Hom(P'_T,P'_V)_1 ≠ 0` and degree-0 idempotents with image
`≅ P'_T` are only unique up to conjugation); it is compared with the stored idempotent by an isomorphism test.

### 4.1 sl_6 ω_3 [computed: `checks/35_lead.py A5_w3`; logs `35_logs/lead_A5_w3_v1_no_dot_candidates.log` (first run), `35_logs/lead_A5_w3.log` (second run); data `35_data/lead_A5_w3_p1{_v1,}.json`; parameters 1]

Complement idempotents cut from the **leading states** (29 Def. 29.2, natural order), complement summands recursively
from their own leading states, compared with the stored idempotents (other states) by the isomorphism test
(`u = g^{lead}Φ_Dg^{stored}`, `v = g^{stored}Φ_{D′}g^{lead}` for the first `δ = 0` cosets with non-zero result; `uv = c·g^{lead}`,
`c ≠ 0` proves `Ag^{lead} ≅ Ag^{stored}` up to shift, both being indecomposable with `End_0 = κ`).
*First run:* candidates for `a_j, b_j` only push–pulls of cosets with `δ = ∓k_j`. **103 of the 117 built; all 103
idempotent and isomorphic to the stored complement** (`c = ±1`); `N` diagonal for all 103 (no shifted slots there);
`λ_j = ±1` (whole slots 180 + 180, complement slots 23 + 22); the first coset pair always works. **Not built: the 8 types
with a shifted summand** (1045, 1046, 1065, 1067, 1068, 1095, 1108, 1118 — at the slot `(V, +1)` no `δ = +1` push–pull `b`
pairs non-trivially with the `δ = −1` push–pull `a`) and 6 types whose leading state contains one of them. As
anticipated in Prop. 35.3, a map of balanced degree `+1` can also come from a `δ = −1` coset times a dot (the `q²` term
of `H_D` in 26 Lemma 26.2).
*Second run* (dot at the target end only) stopped at type 1045 (`…_v2_stopped_dot_at_target_only.log`): the slot
`(V, −1)` needs the dot at the source end. *Third run* (`lead_A5_w3.log`, 1671 s, 0.31 GB): **all 117 leading-state
idempotents built; all 117 idempotent and isomorphic to the stored complements** (`c = ±1`). Structure found:
* every shifted pair `P′_V⟨1⟩ ⊕ P′_V⟨−1⟩` (15 pairs in the 8 types) comes with **exactly one** double coset `D: l → t_V`
  with `δ = −1` and **no** coset with `δ = +1` in either direction; the four maps are
  `a_{(V,+1)} = Φ_D`, `b_{(V,+1)} = Φ_{D^{-1}}·x_q·g_l`, `a_{(V,−1)} = g_l x_q·Φ_D`, `b_{(V,−1)} = Φ_{D^{-1}}`,
  with `x_q` the dot on the leftmost strand `q` of the leading state for which the pairing is non-zero (in all 15: the
  first strand of the colour of the repeated root block — position 0 or 2), and `λ = ±1` at parameters 1 — the
  nil-Hecke pattern `NH_2 = P⟨1⟩ ⊕ P⟨−1⟩` transported along the push–pull;
* `N` has non-zero off-diagonal entries exactly in these 8 types (`b_{(V,+1)}a_{(V,−1)}` and cross terms of degree 2
  between slots of different shift); **control**: with `N` replaced by its diagonal the result is not idempotent, 8/8;
* unshifted slots: `λ = ±1` (whole 215/210, complement 27/24), the first coset pair always works.
So at the leading states the formula is Proposition 35.3 with push–pull elements and, for the shifted pairs, push–pull
elements times one dot; the idempotent is not canonical there (Prop. 35.3), but it is explicit and cuts out the right
type.

## 5. Degree-1 maps into and out of complement types: what is proved

**Proposition 35.4 [proved, modulo 30 Thm 30.1(d′)].** Let `T` be a type cut from a state `x` as in
Theorem 35.2 (`m_x = b_T + Σ_{W∈S} b_W`), `g_T` its idempotent, and `V` a type with a state `y` and
idempotent `g_V` (`g_y` if `V` is whole), `V ∉ S ∪ {T}`, joined to `T` by an arrow (`[q^1]C′_{VT} = 1`).
(a) No double coset `y → x` has `δ ≤ 0`, and `#{D: y → x, δ(D) = 1} = Σ_{V′, W′} [q^1]C′_{V′W′}`, the sum over
    the summands `V′` of `P'_y` and `W′` of `P'_x` (for whole `V`: `1 + Σ_{W ∈ S} [q^1]C′_{VW}`); the same for `x → y`.
    (Here `y` is a whole state of `V`, or a state from which `V` is cut as in Theorem 35.2.)
(b) If these cosets have `ncc = 0`, the `Φ_D` (`δ(D) = 1`) are a basis of `Hom(P'_y, P'_x)_1`.
(c) `φ ↦ g_Vφg_T` maps `Hom(P'_y, P'_x)_1` onto `Hom(P'_V, P'_T)_1`, which is one-dimensional; hence
    **`α_{VT} = κ_D^{-1}·g_VΦ_Dg_T` for every `D` with `g_VΦ_Dg_T ≠ 0`**, and such `D` exist. Likewise
    `α_{TV} = κ′_{D}^{-1}·g_TΦ_{D}g_V` for `D: x → y`.
*Proof.* (a) `G_{yx} = ⟨m_y, m_x⟩ = Σ_{V′,W′} C′_{V′W′}`. A common summand `V′ = W′` would give a `q^0` term, hence
(26 Lemma 26.4: all `δ(D)`, `D: y → x`, have one parity) no odd term at all, contradicting
`[q^1]G_{yx} ≥ [q^1]C′_{VT} = 1`; so all `V′ ≠ W′` and `G_{yx} ∈ qℕ[[q]]` (positivity). By 26 Lemma 26.2 (no
cancellation) every `δ ≥ 1` and `#{δ = 1} = [q^1]G_{yx}`. (b) Lemma
35.1(a), (d) and the dimension count. (c) `Hom(P'_y, P'_x)_1 = ⊕_{V′,W′} Hom(P'_{V′}, P'_{W′})_1` over the summands
of `P'_y` and `P'_x`; `g_V · g_T` is the projection onto the `(V, T)` part, which is `Hom(P'_V, P'_T)_1`, of
dimension `[q^1]C′_{VT} = 1`. ∎
(A neighbour `V` of `T` is never a summand of `P'_x`: if it were, `G_{yx}` would have a `q^0` term, hence (26
Lemma 26.4, one parity per pair of states) no odd terms, so `[q^1]C′_{VT} ≤ [q^1]G_{yx} = 0`.)

So the maps into and out of complements are push–pull elements sandwiched by the complement idempotents,
exactly as for whole types, **but** (i) there are in general several `δ = 1` cosets, (ii) some of them may give
0 after the sandwich, (iii) the non-zero ones give multiples `κ_Dα` with scalars `κ_D` that the proposition does
not determine.
The cosets, which of them are non-zero, and the scalars are computed in §5.1.

### 5.1 sl_6 ω_3 [computed: `checks/35_arrows.py A5_w3`, log `35_logs/arrows_A5_w3_p1.log` (2317 s, 0.33 GB), data `35_data/arrows_A5_w3_p1.json`; summary `checks/35_summ.py arrows`; rule table `checks/35_arrowrule.py`, log `35_logs/arrowrule_A5_w3.log`; parameters 1]

All 2246 stored arrows with a complement end (1079 whole → complement, 1079 complement → whole, 88 complement →
complement; 13 772 arrows in all). The complement idempotents are those of the formula (§3.2, no stored element used);
the stored canonical arrow (klrw element, 26 §4) is read only to compare. For each arrow `T_1 → T_2` with stored states
`x_1, x_2` and every double coset `D: x_1 → x_2` with `δ(D) = 1`: `Z_D := g_{T_1}Φ_Dg_{T_2}` and `Z_D = κ_Dα_{T_1T_2}`.
* No coset with `δ ≤ 0` at any arrow (Prop. 35.4(a)); the number of `δ = 1` cosets is 1 (537 + 537 arrows) to 10.
* **Every `Z_D` is proportional to the stored arrow**, `κ_D ∈ {0, 1, −1}`: at 2036 arrows exactly one coset gives a
  non-zero `Z_D`; at 210 two or three do, all with `κ = 1` except at 20 arrows (10 + 10), where one of them has `κ = −1`.
* **Rule SHORT [computed, 2246 of 2246]: let `D*` be the `δ = 1` coset with `Z_D ≠ 0` whose shortest dot-free braid in
  the arrow degree is shortest, i.e. with `ℓ(d) − N_d` minimal (26 Lemma 26.2: that braid has `ℓ(d) + N_{x_2} − N_d`
  crossings). It is unique (no ties) and `α_{T_1T_2} = g_{T_1}Φ_{D*}g_{T_2}` exactly, scalar 1.**
  At 2188 arrows `D*` is simply the shortest `δ = 1` coset; at 58 (29 + 29) the shortest coset gives `Z = 0` and `D*` is
  the next one. 680 of the `D*` (340 + 340) have a same-colour inversion.
* Scalar 1 is the same normalisation as 32 Finding 32.3 for whole types: klrw's canonical arrow is "the first basis braid
  (fewest crossings, then fewest dots) with non-zero sandwich", and the push–pull of that braid's coset reproduces it
  exactly. So, as there, "scalar 1" is a statement about klrw's normal forms and the stored idempotents (here: the
  formula's idempotents, equal to the stored ones), not an invariant.
* *Compatibility with the `±1` normalisation of 31/R31:* the arrows given by Rule SHORT **are** the stored canonical
  arrows, so the relation coefficients in that normalisation are R31's (`±1` off the diagonal, by R31's result). Moreover
  every other non-zero `Z_D` is `±α`, so any choice of a non-zero coset gives the canonical arrows up to signs only.
* The leading braid of the stored element (fewest crossings among its klrw terms) lies in `D*` with `κ = 1` at 2226
  arrows, but at 20 it lies in a coset with `κ = −1` (the sandwich changes the leading term), so "the coset of the
  leading term" is not the right description; Rule SHORT is.
* What is computed, not combinatorial: whether `Z_D = 0` (needed at 58 arrows to skip the shortest coset). A purely
  combinatorial criterion for `Z_D = 0` was not found.
Negative control: the comparison is an exact equality of operators (a wrong scalar or the complement idempotent left out
changes it; the latter is used as control (n2) in §6).

## 6. The 2-cycles through complements; Rule 32.8 beyond the covered types

**Certificate 35.6 [proved; the argument of 32 / R32 §4, unchanged].** Let `T` be any type with a state `x_T` and
idempotent `g_T` (whole, or Theorem 35.2), `N(T)` its neighbours, and for `U ∈ N(T)` let `Z_{TU} ∈ g_TAg_U`,
`Z_{UT} ∈ g_UAg_T` be non-zero elements of degree 1 (so `Z_{TU} = κ_{TU}α_{TU}` with `κ_{TU} ≠ 0`, `Hom¹` being
one-dimensional when `[q^1]C′_{TU} = 1`). Let `Id(z)` be the coefficient of the identity substitution of the operator of
`z ∈ g_TAg_T` on `M_{x_T}`, and `M` the exact evaluation matrix of `U ↦ Id(Z_{TU}Z_{UT})` at integer points. Then
`rank M ≤ dim span{Z_{TU}Z_{UT}} ≤ dim B_2(T,T) = [q²]C′_{TT}`, and if `rank M = [q²]C′_{TT}` then
`{ν : Σ_U ν_U Z_{TU}Z_{UT} = 0} = ker M`, i.e. **`D(T) = {μ : (μ_U/(κ_{TU}κ_{UT}))_U ∈ ker M}`** — the diagonal relations
in the canonical normalisation, as soon as the scalars `κ` are known. (For whole `T` the bound `[q²]C′_{TT}` is Lemma
32.0's count.) If the identity components do not reach the rank, the same certificate with all components of the
operators (still no KLRW product) can be tried.
So with the maps of §5 (and their scalars) Rule 32.8 extends to every type at which the certificate holds; the test
against R31's stored `D(T)` is at the same time a test of the products `κ_{TU}κ_{UT}`.

### 6.1 sl_6 ω_3 [computed: `checks/35_cycles.py A5_w3 --types C` (log `35_logs/cycles_A5_w3_C.log`, 1640 s; a first run without per-type lines was stopped, `…_C_v1_stopped_no_progress_lines.log`) and `--types W --max 150` (log `35_logs/cycles_A5_w3_W150.log`); data `35_data/cycles_A5_w3_{C,W}.json`; parameters 1]

The arrows are those of Rule SHORT with `κ := 1` (table `35_data/arrowrule_A5_w3.json`; whole–whole arrows: `Φ_{TU}`,
32 Finding 32.3), the complement idempotents those of the formula — **no stored element is used**; `D(T)` of R31
(from R26b's klrw products, canonical normalisation) is read only for the comparison.
* **Complement types, all 117: the identity components of the 2-cycles reach `rank = [q²]C′_{TT}` at every type
  (Certificate 35.6 with identity components; the fall-back to full operators was never needed), and the kernel equals
  R31's `D(T)` at all 117.** (`|N(T)|` up to 12, `dim D(T) = |N(T)| − [q²]C′_{TT}`, 1 in the examples looked at.)
  So Rule 32.8 holds at the complement types, with the identity component taken on `M_{x_T}` of the source state.
* Control (n1), one 2-cycle negated (`U` in the support of `D(T)`): detected 117/117.
* Control (n2), the complement idempotent of the neighbour left out in one 2-cycle: **not detected** (21 of 21 cases where
  it applied). This is not a failure of the rule but shows that the control is vacuous there: `g_TΦ_Dε_W = (g_TΦ_Da_W)b_W/λ_W`
  and `g_TΦ_Da_W ∈ Hom¹(P′_T, P′_W)`, which is 0 unless `W` is a neighbour of `T`; in these 21 cases the omitted summands
  contribute nothing. A wrong-summand control (n3: `ε_W` of another summand of the neighbour's source in place of
  `g_U`) was added for the whole-type run.
* **Whole types with a complement neighbour, random sample of 150 (of 540, seed 35): certificate with identity
  components at all 150, kernel = R31's `D(T)` at all 150** (1595 s). Controls: (n1) detected 142/144 (the 2 misses: the
  negated 2-cycle has identity component 0 at the evaluation points' level, so negating it changes nothing); (n3) wrong
  summand detected 129/133; (n2) idempotent of the complement neighbour omitted: detected 63/133 only (vacuous where the
  other summands of the neighbour's source are not adjacent to `T`, as above).
So **Rule 32.8 extends, certified type by type, to the complement types (all 117) and to the whole types with
complement neighbours (150 of 540 tested)**, with 2-cycles computed from the states alone through the explicit
idempotents and Rule SHORT. Not tested: the other 390 whole types with complement neighbours (R32 already certified
injectivity of `Id` at all of them with the stored 2-cycles).

## 7. The threshold: the cover idempotent at D_6 ω_6 [computed: `checks/35_d6.py`, logs `35_logs/d6_cover.log` (v2) and `35_logs/d6_cover_v1_Gseries_truncated.log` (first run; its G-series lines are empty because of a too small window, everything else valid); all parameters kept; polynomial representation only, no KLRW product]

*Data.* Cover state `s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` (no runs, so `g_{s_c} = e_{s_c}`, `N_{s_c} = 0`); 29 §4.9:
`m_{s_c} = b_{17033} + b_{32805}`, `17033` whole with state `t = W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6` (runs `6 6`, `3 3 3`,
`5 5`, `4 4`; `N_t = 6`), and `P′_{32805}` is the projective cover of the cup (Prop. 29.3; it is also the leading state of
its label `(ν, 0, ∅)`, Def. 29.2, so this is the leading-state formula). The stored class of 32805 is
`m_{s_c} − m_t` (`29_data/types_D6_w6.json.gz`).
*(H1) re-derived cheaply:* `[q^0]G_{s_cs_c} = 2` with no negative exponent, `[q^0]G_{s_ct} = 1`, `[q^0]G_{tt} = 1`
(`26_whole.g0`, all 3456 bijections). With positivity this alone gives `m_{s_c} = b_t + b_X`, `X` indecomposable,
`X ≠ 17033` (Lemma 26.8: two summands of multiplicity one in degree 0, one of them `P′_t`); `X = 32805` is 29's
identification.
*The move.* Exactly one double coset `s_c → t` has `δ = 0` (the next ones have `δ = 2`; seven of them); its
run-minimal representative `d = [0, 4, 6, 7, 1, 2, 11, 3, 8, 10, 5, 13, 9, 12, 14, 15, 16]` (strand at position `p` goes to
`d[p]`, 0-based) has **one same-colour inversion** (`ncc = 1`), so (H3) fails and the closed Gysin formula does not
apply (it returns a non-constant rational function there, as it must). Words (1-based letters, bubble sort):
`ψ_d = ψ_4ψ_5ψ_7ψ_8ψ_9ψ_{10}ψ_{12}ψ_{13}ψ_3ψ_4ψ_6ψ_9ψ_{11}ψ_2ψ_3ψ_5ψ_8ψ_{10}ψ_4ψ_7ψ_6`, `ψ_{w^t} = ψ_5ψ_8ψ_9ψ_{12}ψ_{14}ψ_8`,
`ψ_{d^{-1}} = ψ_4ψ_6ψ_7ψ_8ψ_{10}ψ_{11}ψ_{13}ψ_3ψ_5ψ_6ψ_9ψ_{10}ψ_{12}ψ_2ψ_4ψ_5ψ_9ψ_3ψ_4ψ_8ψ_7`, `ψ_{w^{s_c}} = 1`.
*Result.* With `a = e_{s_c}ψ_dψ_{w^t}g_t`, `b = g_tψ_{d^{-1}}e_{s_c}`: the operator of `ba` on `M_t` is the constant
  **`λ = 2·r_3^3 r_4^3 r_5 r_6 · t_{32}^2 t_{34} t_{43} t_{45} t_{46} t_{54} t_{64}`**
(non-zero; so `a, b ≠ 0`, computed — not guaranteed by Lemma 35.1(b) because of the inversion), and
  **`g_{32805} = e_{s_c} − (1/λ)·e_{s_c}ψ_dψ_{w^t}g_tψ_{d^{-1}}e_{s_c}`**,
`g_t` the product of the divided-power idempotents of the runs of `t` (§1). Checks: `ε = ab/λ` is idempotent as an
operator on `V_{s_c}` (48 components), `e − ε` is idempotent and `(e − ε)ε = 0`. Controls: `λ → −λ` gives a
non-idempotent (detected); a `δ = 2` coset in place of the `δ = 0` one gives `b′a′` not a multiple of `g_t` (detected).
*What is proved.* Given 30 Thm 30.1(d′) (positivity) and Prop. 29.3 (the cover is the summand other than `P′_t`;
29's proof uses 29's computed decompositions and KIHRT), Theorem 35.2 makes `g_{32805}` above **the idempotent of the
projective cover of the cup at `D_6 ω_6`** — *provided* `λ ≠ 0`, which is the one computed input (exact rational
arithmetic in the polynomial representation, faithful by 01 Thm A.5(v); implementation R32_lib, validated against klrw
in R32 §2.0 but never at 17 strands or in type `D_6`). (H1) is the three Gram coefficients above (exact). Idempotency
of `ε` is then automatic; its check here is a check of the arithmetic.
*What would have to be computed to confirm it independently:* the same element in klrw (one product of about 50
generators and the run idempotents of `t` at 17 strands; not attempted, heavy), or `λ` by a second implementation.
Not done: the 124 arrows out of the cover (each is `g_{32805}Φ_Dg_V` for some `δ = 1` coset, Prop. 35.4, but the
coset/scalar rule of §5 would be needed), anything else of the `D_6 ω_6` resolution.
*Alternative states (v2, `--alt`).* Among 4492 states of the commutation class of `t` (breadth-first search, capped
at 4000 visited; every state checked for wholeness by `g0`), **none** has a unique inversion-free `δ = 0` move from
`s_c`; so the closed Gysin formula is not available for this splitting with any of these states, and `λ` is known
only from the operator computation. (The factor 2 in `λ` does not occur in sl_6 ω_3, where every splitting scalar
is `±1` at parameters 1, §3.2; whether it is tied to the same-colour inversion is not known.)

## 8. Status (at hand-back, 2026-12-03 about 02:50 PST)

* **Blind test on D_5 ω_5 (predictions recorded 15:45:07, before any D_5 ω_5 run; every log starts with the prediction
  file and its SHA-256):** P35.1, P35.2, P35.3 **held** completely. P35.4 (Rule SHORT for the maps), P35.5 (leading
  states) and P35.6 (diagonal rule at complement types and whole types with complement neighbours) are **not decided**:
  their first runs were cut by the watchdog's wall-clock timeouts during machine sleeps, and the reruns (`run_D5b.sh`)
  got almost no CPU time (the machine was suspended most of the time from about 16:45; measured: about 10 s of CPU per
  15 min of wall time), so I stopped them at 02:46. Partial outcomes, both consistent with the predictions: P35.4 on
  the first 200 of 1970 arrows (Rule SHORT exact at all 200, `κ ∈ {0, ±1}`, no tie, no `δ ≤ 0` coset); P35.5 on 16 of
  76 types. P35.6 was not run. Nothing of mine is running.
* **Proved** (modulo 30 Thm 30.1(d′), i.e. positivity in the self-dual normalisation, and the stated computed
  hypotheses): Lemma 35.1 (push–pull elements between arbitrary states: degree, non-vanishing and closed operator
  formulas for inversion-free moves, linear independence of the push–pulls of distinct cosets); Theorem 35.2
  (splitting formula at a multiplicity-free state; canonical); Proposition 35.3 (triangular version with shifted
  summands); Lemma 35.5 (the splitting scalar of a pure split as a sum over assignments of bigons); Proposition 35.4
  (maps into and out of complements are sandwiched push–pulls, up to scalars); Certificate 35.6.
* **Hypotheses that are computed, not proved, where used:** the decompositions `m_x = Σ c_V b_V` (exact Gram-series
  computations; they rest on the stored families being the classes of the indecomposables, 26/29/30); (H3)
  (inversion-free `δ = 0` moves: computed at every whole summand of sl_6 ω_3 and D_5 ω_5; FAILS at the `D_6 ω_6` cover,
  where `λ ≠ 0` was computed instead); `[q^1]C′ = 1` at arrows (26 (F5), computed). Uses of stored elements: none as
  input to any formula; the stored `g_json`, `arrow_json` and R31's relation spaces are read only to compare (and
  `κ` in §5.1 is measured against the stored arrows — Rule SHORT itself uses no stored element).
* **Computed only (rules without proof):** Rule SHORT for the arrows (which coset, and scalar 1 against klrw's
  canonical arrows); `κ_D ∈ {0, ±1}`; `λ = ±1` at parameters 1 and the uniqueness of the contributing assignment in
  Lemma 35.5; that the first `δ = 0` coset pair always works for complement summands; that push–pull elements (times
  one dot for shifted pairs) suffice at the leading states; Rule 32.8 at complement types and at whole types with
  complement neighbours (certified type by type, Certificate 35.6, not proved in general).
* **Failed / corrected along the way:** the leading-state construction with push–pull candidates only (14 of 117
  sl_6 ω_3 types not built; repaired by push–pull-times-dot candidates, §4.1); the "coset of the leading klrw term"
  description of the arrows (wrong at 20 arrows; Rule SHORT replaces it); the closed Gysin formula at the `D_6 ω_6`
  cover (not applicable: inversion; no inversion-free alternative state among 4492 tried); control (n2) of §6 is
  vacuous in part (explained there).
* **Not checked:** element-level (klrw) equality of the formula idempotents beyond what the polynomial representation
  gives (the representation is faithful, and R32 validated the implementation against klrw products, but not on these
  elements) — the klrw sample of §3.4 was not run; the 390 untested whole types with complement neighbours of
  sl_6 ω_3; on D_5 ω_5 the maps, leading states and diagonal relations (runs pending, above); multiplicities `≥ 2` in
  one degree (never occurred; the code path `split_multi` is untested, §3.4); negative controls for Rule SHORT beyond
  exact equality (§3.4, not run); the 124 arrows out of the
  `D_6 ω_6` cover and anything else at `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`; the signs of the quadratic relations (front 34);
  E-type or other cases; a proof of Rule SHORT or of a combinatorial criterion for `Z_D = 0`.

## 9. Files

All new, nothing else edited: `proofs/35_complement_types.md`; in `proofs/checks/`: `35_lib.py` (library),
`35_decomp.py`, `35_idem.py`, `35_model.py`, `35_lamrule.py`, `35_lead.py`, `35_arrows.py`, `35_arrowrule.py`,
`35_arrows_ctl.py`, `35_cycles.py`, `35_d6.py`, `35_klrw.py`, `35_summ.py`, `35_blind.py`; logs `35_logs/` (superseded
or interrupted runs kept, with a note at their end); data `35_data/` (incl. the prediction file `pred_D5_w5.txt`).
Scratch (regenerable, not needed by the write-up): `<scratchpad>/35_parts/` — `G_{A5_w3,D5_w5}_p1.pkl` (cache of the
formula idempotents, `35_idem.build_all`), the battery scripts `run_D5.sh`, `run_D5b.sh`, `run_A5_extra.sh` (copies
`*_used.sh`), exploration scripts `peek.py`, `amb.py`. Imported read-only: `R32_lib.py`, `26_whole.py`, `26_terms.py`,
`R26b_d2.py` (Laurent wrapper over `alg.py` / klrw), `22_watch.py` (watchdog). No `_local` names, no `.c` files, no file
above 20 MB in the repository.
