# 36. End to end: a minimal resolution of the cup by the new method alone

## RESUME NOTES

### CURRENT STATE (2026-12-03 13:13)

* **Dry run D_5 ω_1 DONE, all of P36.1 held** (logs `checks/36_logs/{rule,prop,gauge,koszul,verify,compare,klrw}_D5_w1.log`,
  controls `ctl_*_D5_w1.log`): relations of the explicit arrows equal the stored ones exactly (20 069 blocks), complex
  isomorphic to `kosz26_D5_w1.json`, d² = 0, klrw sample exact. Write-up §2 to be written.
* P36.2 (D_6 ω_1) written 13:07 (`36_data/pred_D6_w1.txt`, SHA-256 fa4db37b…029f).
* Next: D_6 ω_1: `36_rule.py D6_w1`, `36_prop.py D6_w1 --pred D6_w1`, `36_gauge.py D6_w1`, `36_koszul.py D6_w1`,
  `36_verify.py D6_w1 --pred D6_w1`, controls, `36_klrw.py D6_w1 …`.

### CURRENT STATE (2026-12-03 13:01; superseded)

* Done: reading; scripts written (`36_lib.py`, `36_types.py`, `36_cartan.py`, `36_rule.py`, `36_prop.py` + `36_lib34.py`
  (frozen copies of front 34's code, provenance in their headers), `36_gauge.py`, `36_koszul.py`, `36_verify.py`);
  `36_types.py` on A3_w2, D4_w1, A5_w2, D5_w1, D6_w1 ((F2) count holds in all); `36_cartan.py D5_w1` (= 34's file);
  the evaluation form of the polynomial representation validated against R32_lib on 6 random arrows and one 2-cycle of
  D_6 ω_1 (scratch test `36_parts/t_eval.py`). Prediction P36.1 (dry run) written 13:00 (`36_data/pred_dry_D5_w1.txt`,
  SHA-256 6549d164…2a81).
* Running: `36_cartan.py D6_w1` (log `checks/36_logs/cartan_D6_w1.log`).
* Next (one job at a time, from `experiments/cup_brane`, each as
  `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb N --timeout S --log proofs/checks/36_logs/NAME.log -- CMD`):
  dry run D5_w1: `sage -python proofs/checks/36_rule.py D5_w1`; `sage -python proofs/checks/36_prop.py D5_w1 --pred dry_D5_w1`;
  `sage -python proofs/checks/36_gauge.py D5_w1`; `sage -python proofs/checks/36_koszul.py D5_w1`;
  `sage -python proofs/checks/36_verify.py D5_w1 --pred dry_D5_w1`; comparison with the stored complex (script to write).
* Files of this front: `proofs/36_end_to_end.md`, `proofs/checks/36_*.py|sh`, `proofs/checks/36_logs/`,
  `proofs/checks/36_data/`, scratch `…/scratchpad/36_parts/`.

## 0. Task

Produce a minimal projective resolution of the cup entirely by the new method (no brute-force KLRW products as
input) in a case never computed (`D_6 ω_1`), after a dry run on a stored case, and verify it non-circularly.
Conventions: those of `CONVENTIONS.md` and 26 (left modules, components act by right multiplication, products
first-then, `P′_T = Ag_T⟨o_T⟩`, `o_T = N_{s_T}`). **All computations of this front are at the parameter point
`r = t = u = 1`** (a point of `(ℚ^×)^m`, where 26 Thm 26.12 and Lemma 26.15 apply); no Laurent lift is made (§6).

## 1. The pipeline (scripts `checks/36_*.py`)

| step | script | what it does | input | products of arrows? |
|---|---|---|---|---|
| 1 types, states | `36_types.py` | 26's type list (whole states by H_loc normal forms + the exact criterion, classes by Prop. 26.3); the divided-power idempotents `g_T` written from the runs (`r_c^{−1}x_iψ_i`); offsets `o_T = N_{s_T}`; (F2) count of simples from the root system (Kostant partition function, own code) | `26_data/terms_CASE.json` | none |
| 2 `C′` mod `q⁴` | `36_cartan.py` | copy of `34_cartan.py` (R26b's series of Lemma 26.1); arrows `= {[q¹]C′ = 1}`; checks `[q⁰] = δ`, no negative powers, `[q¹] ≤ 1`, (F4) connectivity | states | none |
| 3 arrows | `36_lib.PhiData`, `36_gauge.Arrows` | `Φ_TU = g_Tψ_dψ_{w^U}g_U` (32 Prop. 32.4: `d` the run-minimal representative of the unique `δ = 1` double coset, `w^U` the block reversal; R32_lib's combinatorics, read-only) | states | none |
| 4 diagonal relations | `36_rule.py` | copy of `34_rule.py`: Rule 32.8 with R32's certificate `rank(Id) = dim B₂(T,T)`; identity components by the closed Gysin formula (inversion-free moves) or by the 2-cycle `Φ_TUΦ_UT` in the polynomial representation (moves with a same-colour inversion — as in 34) | states, `g_T`, arrows | 2-cycles at inversion arrows only (as 34) |
| 5 all relations up to gauge | `36_prop.py` + `36_lib34.py` | frozen copies of `34_prop.py` / `34_lib.py` (versions in their headers): shapes of Conj. 31.3, Rule G as a GF(2) system tested against `[q³]C′`, R31's certificate; output `R′` in the slice of the gauge `G₀` | `C′` mod `q⁴`, Rule 32.8 | none |
| 6 gauge fixing | `36_gauge.py` | `R(Φ) = g·R′` for the unique `g ∈ G₀` whose pivot bits agree with the true pivot bits of the explicit arrows (34 §1.4: the projection of `G₀`'s image onto the pivots is bijective) | `R′`, the products `Φ_TXΦ_XV` in the blocks of the pivot bits only | **yes: one block per pivot bit** (§1.1) |
| 7 Koszul complex | `36_koszul.py` | `B₂(T,V)` replaced by `ℚ^{2-paths}/R(Φ)(T,V)`; the Koszul recursion of 26 §4 (`K_h = (V⊗K_{h−1}) ∩ (R⊗V^{⊗(h−2)})`); components `c·Φ_{TU}` | `R(Φ)`, cover | none |
| 8 verification | `36_verify.py`, `36_klrw.py`, `36_compare.py` (dry run), `36_export.py` + front 28's tools | §1.2 | — | (verification only) |

**1.1 Why step 6 is needed, and its cost.** Front 34 determines `R` only up to the group `G₀` of arrow sign changes that
preserve the known diagonal spaces: its output `R′` is the unique candidate in a slice (34 §1.4). The relations of the
*explicit elements* `Φ_TU` are `g·R′` for some unknown `g ∈ G₀`; to write the differential as matrices of KLRW elements
one needs `g`. It is fixed by the true values of the `|F|` pivot bits (`|F|` = dimension of `G₀`'s image on the bits),
each read from the products `Φ_TXΦ_XV` of one block (`P` shape: compare two products; `C` shape: the kernel of the
block's products). This is the one place where products of arrows enter the construction, and they are few (D_5 ω_1:
3395 of 45 528 two-path products, 7.5 %; D_6 ω_1: §3). A ratio other than `±1` would have falsified (H-λ) / Conj. 31.3;
none occurred. A local sign rule (another front's task) would remove this step.

**1.2 Verification (not used to build anything).**
* *Evaluation form of the faithful polynomial representation* (`36_lib.EvalRep`, my own code; validated against the
  referee's symbolic library `R32_lib` on random arrows and a 2-cycle of D_6 ω_1, and against klrw, §2): an operator
  `f ↦ Σ_π c_π(y) f^π` (π the colour-preserving bijections, indexed by `G = Π_c S_{n_c}`) is stored by the values of the
  `c_π` on the `G`-orbit of random value sets, modulo two primes `≈ 2^31`, three value sets each; composition is exact
  modulo `p` (the orbit is closed under the substitutions). By faithfulness (01 Thm A.5) and independence of distinct
  substitutions over `ℚ(y)`, an element is `0` iff all `c_π = 0`. **A non-zero value proves non-vanishing exactly; a
  vanishing array proves vanishing only with probability `≥ 1 − (D/p)^6` per identity** (Schwartz–Zippel, `D` the degree
  of a numerator, `p ≈ 2·10⁹`; six independent random points per identity), i.e. with negligible error, but not as a proof.
* *klrw* (ground truth, exact over ℚ, parameters set to 1 after the product): random samples (`36_klrw.py`).
* *Lemma 26.15 (26 §7.1′; certificate, proved, refereed in R26b)*: a complex `X` with `X_h = ⊕ P′_T⟨h⟩ ⊗ E_h(T)`, `X_0 = P′_c`,
  whose components are right multiplications by elements of `B₁(T,U)`, with `d² = 0`, injective generator maps `ι_h`,
  and `dim E_h(T) = [t^h]E_T(t)` of (26.6), **is** the minimal graded projective resolution of `L` — whatever produced it,
  given (F1)–(F4) and Theorem 26.12(a)–(c) (Cor. 25.7, Webster's positivity, (F2), (F3) [lit]). So the rules used in
  steps 4–6 need not be correct for the conclusion: only the four conditions, (F1)–(F4) and `Φ_TU ≠ 0` (so that the
  `Φ_TU` form a basis of the one-dimensional `B₁(T,U)`) are needed, and all of them are checked.

## 2. Dry run on D_5 ω_1 (P36.1)

[computed; logs `checks/36_logs/{types,cartan,rule,prop,gauge,koszul,verify,compare,klrw}_D5_w1.log`; controls
`ctl_koszul_D5_w1.log`, `ctl_verify_D5_w1.log`, `ctl_double_D5_w1.log`; data `checks/36_data/*_D5_w1.json.gz`]

| step | result | time, memory |
|---|---|---|
| types | 449, all whole; (F2) 449 = number of simples (root system) | < 1 s |
| `C′` mod `q⁴` | 4412 arrows, `Σ[q²] = 23 152`, `Σ[q³] = 85 364`; no failed check; connected; **file equal to 34's `cartan_D5_w1`** | 11 s |
| Rule 32.8 | certificate at 449 / 449 types (361 inversion-free, 88 with inversion arrows); **`D_rule` equal to 34's at 449 / 449** (34 used the stored idempotents, 36 its own) | 69 s, 0.25 GB |
| propagation | complete: 21 496 / 21 496 bits pinned, freedom 0, existence at 51 084 / 51 084 pairs, all admissible sets affine; slice 1766 | 294 s, 0.77 GB |
| gauge fixing | 1766 pivot bits from 1515 blocks (1269 P, 246 C), **3395 products of 2-paths (of 45 528)**, every ratio `±1`; 9318 of 21 496 bits of `R′` change | 5 s |
| Koszul | quotient dimensions `= [q²]C′` at all 20 069 blocks; **2854 summands = (26.6) at every `(T, h)`**; `ι_h` injective everywhere; 27 217 components; all 4412 arrows used | 11 s, 0.31 GB |
| verification (evaluation form) | `g_T² = g_T` (449), `Φ ≠ 0`, degree `1 + o_T − o_U`, `g_TΦg_U = Φ` (4412; 138 with same-colour inversions); all 22 376 relations of `R(Φ)` hold; rank of the products `= #paths − dim R` at all 19 620 off-diagonal and 449 diagonal blocks; **`d² = 0` at all 125 384 (source, target) components** | 37 s, 0.55 GB |
| comparison with the stored data | **`R(Φ)` equals the stored `R` (R31_data, klrw products) exactly at all 20 069 blocks — no gauge left**; every stored component is `c·Φ_TU`; same multiplicities; **the stored complex `kosz26_D5_w1.json` and 36's are isomorphic by a change of basis of the multiplicity spaces `E_h(T)` (2066 blocks), identity on the arrows** | 46 s |
| klrw (exact) | 40 / 40 sampled arrows: klrw's `Φ_TU` = 36's operator; 40 blocks: 49 / 49 relations hold, rank as above; `d² = 0` at 15 / 15 sampled sources; control detected | 8 s |
| negative controls | (i) one coefficient of the relation of the block (79, 136) flipped: Koszul spaces 535 instead of 2854 (differ at 1659 `(T, h)`), and `d² ≠ 0`; (ii) one component doubled: `d² ≠ 0` at 11 sources | — |

**Outcome of P36.1: (a)–(e) all held.** A remark on the diagonal rank check: with three value sets the orbit points see
run-symmetric functions only three times, so the first run reported the diagonal ranks as "smaller" (a weakness of the
evaluation, not of the data: with 8 value sets the ranks reached `[q²]C′_TT`); the check now uses 24 value sets for
the diagonal blocks (`36_verify.py`; first run kept in `verify_D5_w1.log` above the final one). Zero tests are not
affected: one random point per identity suffices for Schwartz–Zippel.

## 4. The method as an algorithm, with its hypotheses (task item 4)

**Input:** a simply-laced `g`, a minuscule `ω` with dual `ω*`; nothing else. **Output:** a complex `X` of projective
`A`-modules (`A` at the parameter point 1), `X_h = ⊕_T P′_T⟨h⟩ ⊗ E_h(T)`, every component `c·Φ_TU` with `c ∈ ℚ` and
`Φ_TU = g_Tψ_dψ_{w^U}g_U` an explicit KLRW element; plus a certificate that `X` is the minimal resolution of the cup.

| # | step | status of the statement it relies on |
|---|---|---|
| A1 | whole states up to commutation (H_loc normal forms, exact test of Lemma 26.4), classes by Prop. 26.3 | **proved** (26, refereed R26/R26b; Prop. 26.2/26.3 use Webster's positivity [lit]) |
| A2 | completeness of the type list: `|types|` = number of simples | count **[lit]** (Webster); the number computed here from the root system; equality checked |
| A3 | (if some type is not whole) complement idempotents (35, Thm 35.2) and leading states (29/33) | 35: claimed proved modulo positivity, **not refereed**; 33: theorem mod lit. — **not needed for D_6 ω_1** |
| A4 | `C′` mod `q⁴` from Lemma 26.1; arrows `[q¹]C′ = 1`; (F1) low part, (F4) | **proved** formula, exact computation |
| A5 | terms `m_T(h)` = coefficients of the invariant vector (26.6) / canonical basis (30 Thm 30.1) | **theorem** mod lit. (26.12(c), 30); here read from 26's exact computation |
| A6 | arrows `Φ_TU`; `Φ_TU` spans `B₁(T,U)` | degree **proved** (32, R32); `Φ ≠ 0` **computed** here at every arrow (exact: a non-zero value) |
| A7 | diagonal relations `D(T)` (Rule 32.8 + R32's certificate) | **proved** for inversion-free moves given Prop. 32.4; at inversion arrows a computation in the polynomial representation; P32.2 **certified** type by type |
| A8 | off-diagonal shapes, `±1` coefficients | **Conjecture 31.3** (computed in 7 + 1 cases) |
| A9 | `dim A₃ = [q³]C′` for the true `B` (used as the constraint of the propagation) | **computed** (would follow from Koszulity); conjectural in general |
| A10 | joint propagation (34): the candidate set is one sign orbit; its point `R′` | each deduction **proved** valid (34 §8); that it completes is **computed** case by case |
| A11 | `λ = 1` (H-λ): push-pull normalisation compatible with the `±1` one | **computed** (R32 §3; here every gauge-fixing ratio is `±1`) |
| A12 | gauge fixing: `R(Φ) = g·R′` from `|F|` sign evaluations | **proved** (slice lemma, 34 §1.4) given that `R(Φ)` lies in the candidate set (i.e. given A7–A9, A11); **uses products of arrows in `|F|` blocks** |
| A13 | Koszul spaces from `R(Φ)` by exact linear algebra | **proved** construction (26 §4, 21 Lemma 4.4) |
| V1 | `d² = 0` | verified by multiplication (evaluation form: probabilistic, error negligible; klrw: exact on samples / in full where run) |
| V2 | components in `B₁(T,U)`, `ι_h` injective, counts = (26.6) | exact checks |
| V3 | conclusion "`X` is the minimal resolution" | **26 Lemma 26.15** (proved, refereed) from V1, V2, (F1)–(F4) and Thm 26.12(a)–(c) (Cor. 25.7, Webster's positivity, (F2), (F3) [lit]) |

So the rules A7–A12 are used only to *find* `X`; once V1 and V2 hold, `X` is the minimal resolution regardless of
their status. Minimality: `X` is linear (every component has positive degree in `B`, no isomorphism components), and
Lemma 26.15 identifies it with the minimal resolution. The one gap in this standard is that V1 is, in full, a
Schwartz–Zippel verification (§1.2) unless the full exact klrw check of §3 has been run.

## Predictions

* **P36.1** (dry run D_5 ω_1; written 13:00, `checks/36_data/pred_dry_D5_w1.txt`, SHA-256
  `6549d164301c81799807004b3ac0cef6b8e486eb7fca258cafd04a5874942a81`; the first version of the file had the clock time
  wrongly as 13:05 and was corrected within the minute, before any run read it). Outcome: held (§2).
* **P36.2** (D_6 ω_1; written 13:07, `checks/36_data/pred_D6_w1.txt`, SHA-256
  `fa4db37b098b523b9a5e4a1301244128901cbd27551ca683045ff20cf6bc029f`; first version with the time wrongly 13:12,
  corrected within the minute before any run). Outcome: §3.

## Status

(to be written)
