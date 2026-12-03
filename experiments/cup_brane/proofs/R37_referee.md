# R37 — referee report on `37_offdiag_relations.md` (front 37: a local rule for the off-diagonal quadratic relations)

## RESUME NOTES

**FINAL STATE (2026-12-03 ~15:03): REPORT COMPLETE; NOTHING OF MINE IS RUNNING.** All runs finished with
"# watchdog: exit 0": full sl_6 ω_3 (56 028 / 56 028 equal), D_5 ω_5 at all 15 090 pairs with `b ≥ 2` (all equal),
klrw element samples (2228 2-paths, all hold), params-kept sl_5 ω_2 (all) and D_5 ω_1 (1000) (all equal; de-duplicated
after a double start — §Rules). Large data files gzip-compressed (`*_all.jsonl.gz`, `rule_D5_w5_b2.jsonl.gz`).
Older notes follow.
CURRENT STATE (2026-12-03 14:01): read 37, README, CONVENTIONS, STATUS rows, 26 §1.1, 32 §§1–3, R32 §§0–5, 35 §§1–2, 5,
37's scripts (37_lib, 37_rule, 37_compl, 37_cost), git history (task D done: see §4). Own library `checks/R37_lib.py`
(cosets/representatives/δ own code; representation = R32_lib.Rep; stored g_json; words only) validated by brute force
(`R37_validate.py`, logs `R37_logs/validate_*.log`, all OK). Batch 1 (`R37_batch_rule.sh`, 14:00:55–14:05:50) DONE, all
logs exit 0: rule = stored R at every pair of sl_4 ω_2 (p1 and params kept), D_4 ω_1 (p1 and params kept), sl_5 ω_2,
and at the samples D_5 ω_1 (2000), sl_6 ω_3 (2087 incl. all 88 F), D_5 ω_5 (2004 incl. 4 F); klrw element level
sl_4 ω_2 (60), D_4 ω_1 (80) with params: identity holds. Batch 2 (`R37_batch2.sh`, 14:06:50): compl sample (400, all
hold), klrw 40 × 4 cases (all hold), FULL rule runs D_5 ω_1 (19 620) and sl_6 ω_2 (27 064) done (all equal); its shell
was stopped by me at 14:14 so that its last line (D5_w5 full) does not overlap batch 3. D6 counts and shape side-check
done (`R37_cost.py`, `R37_shape_d6.py`). **RUNNING (mine):** `R37_rule.py A5_w3 --tag A5_w3_all` (started ~14:11,
log `R37_logs/rule_A5_w3_all.log`), and a background waiting loop (tool task, output `SCRATCH/R37_parts/batch3.out`) that
starts `sh proofs/checks/R37_batch3.sh` when that log ends: klrw 400 (A3, D4 params), 300 (D5_w1, A5_w2, A5_w3, D5_w5),
then params-kept runs sl_5 ω_2 (all) and D_5 ω_1 (sample 1000), then the D5_w5 rule run at ALL whole pairs with `b ≥ 2`
(`--bmin 2 --tag D5_w5_b2`, restartable). If interrupted: rerun the remaining lines of `R37_batch3.sh` by hand (finished
pairs are skipped). Report complete except: §2.1′ (full sl_6 ω_3, D_5 ω_5 `b ≥ 2`, params sl_5 ω_2 / D_5 ω_1) and §2.2′
(klrw 400/300 samples) to fill in from the logs, and the counts "340" in §0 to update. `R37_cmpX.py`, `R37_patterns.py`
done (logs `cmpX.log`, `patterns.log`).

Plan: (1) read 37 + background; (2) referee the proofs (Lemma 37.0, Prop 37.2, Cor 37.3, Lemma 37.6, other [proved]); (3) own code `checks/R37_*.py` on top of `checks/R32_lib.py` (referee library) — symbolic parameters for sl_4 w2, D_4 w1; parameters 1 for sl_5 w2; samples >= 2000 for D_5 w1, sl_6 w3 whole, D_5 w5 whole; 300 complement pairs of sl_6 w3; element-level check via klrw; negative controls; (4) blindness from git log; (5) wording, cost estimate.

Files of mine: this report; `checks/R37_*.py`; `checks/R37_logs/`; `checks/R37_data/`; scratch `R37_parts/` in the scratchpad.

---

## §0 Verdicts

**Bottom line.** The local rule is a theorem in the following conditional form, and its proof in 37 is correct: for
whole `T ≠ V`, if (H-a) every double coset `s_T → s_V` has `δ ≥ 1`, (H-b) every arrow `T → U`, `U → V` used has
`[q^1]C′ = 1`, (H-c) `Φ_TU ≠ 0` at every arrow used, and (H-d) `det N ≠ 0`, then `R(T,V)` in the Φ normalisation is
**exactly** (neither a sub- nor a superspace) the left kernel of the coordinate matrix `X`. Status of the hypotheses: (H-a)
follows from positivity (30 Thm 30.1(d′), modulo literature) and is in any case a finite check on the cosets of the
pair; (H-b) is (F5), computed, and also a finite check on cosets at whole pairs (one `δ = 1` coset, `min δ ≥ 1`); (H-c) is
proved for inversion-free moves (32 Prop. 32.4(a)) and computed otherwise; (H-d) is **proved only when `b ≤ 1`** (by
Lemma 37.6, "all `δ = 2` cosets inversion-free" forces `b ≤ 1`) and is otherwise an exact per-pair certificate — so at
every pair with `b ≥ 2` (every (C) and (F) block) the rule is "proved given a computed certificate", the same status as
32's P32.2 after R32, not more. Passing to the stored relations (canonical normalisation) uses (λ) `λ_TU = 1` (computed,
not proved; strictly only `λ_TUλ_UV` independent of `U` at each pair is needed). **With my own code the rule reproduces
the stored `R(T,V)`, signs included, at every pair I checked** — **all** whole pairs of sl_4 ω_2, D_4 ω_1, sl_5 ω_2,
D_5 ω_1, sl_6 ω_2 and sl_6 ω_3 (109 998 pairs, full runs; my coordinate matrices equal 37's stored ones pair by pair),
**all 15 090 whole pairs of D_5 ω_5 with `b ≥ 2`** (every pair that needs the certificate) plus a random 2004 — and with **all parameters kept** at every pair of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and at 1000
pairs of D_5 ω_1 against relation spaces computed from klrw products with parameters; the operator identity
`Φ_TUΦ_UV = Σ x_DΨ_D` holds **as an identity of elements of A (klrw products)** at every one of 2228 sampled 2-paths in
six cases (exactly over the Laurent ring in sl_4 ω_2, D_4 ω_1). No failing pair, no pair violating a hypothesis.

| statement of 37 | verdict |
|---|---|
| Lemma 37.0 (`dim B_2(T,V) = [q²]C′ = #{δ = 2}`, all `δ ≥ 1`) | **confirmed independently** (proof correct; (Pos) can be replaced at each pair by the finite check `min δ ≥ 1`, which I ran at every pair: §2) |
| Lemma 37.1 (a), (b) | correct (= 35 Lemma 35.1(a), (b), i.e. 32 Lemma 32.2 / Prop. 32.4(a), refereed in R32) |
| Lemma 37.1 (c) / 35 Lemma 35.1(d) | correct but **vacuous**: by Lemma 37.6 a pair of states has only one inversion-free double coset |
| Prop. 37.2(a) (certificate ⇒ basis, constant coordinates computable at one point) | **confirmed** (proof correct; rests on the basis theorem through Lemma 37.0 and on `det N ≠ 0`, not on a degree argument; faithfulness indeed not needed) |
| Prop. 37.2(b) ("(I2) ⇒ `N` diagonal and invertible, no certificate needed") | correct, but **weaker than presented**: (I2) ⇒ `b ≤ 1` (Lemma 37.6), so (b) is the `1 × 1` case; every pair with `b ≥ 2` needs the certificate |
| Remark (2) after Prop. 37.2 ("proves for `T ≠ V` what 32 could only certify type by type") | **overstated** (§1.3); it does not prove P32.2 for `T = V` either |
| Cor. 37.3 (the rule) | **confirmed** (proof correct; gives `R(T,V)` exactly); hypotheses complete as listed in 37 §1 except that "`det N ≠ 0`" belongs to them at `b ≥ 2` |
| Lemma 37.4 (orientation of common Euler factors) | confirmed (proof correct) |
| permanent formula for iterated divided differences over disjoint pairs | confirmed (proof correct) |
| Lemma 37.6 (unique inversion-free run-minimal representative) | **confirmed**, independently by brute force (all pairs and arrows of three cases, 3000 random ones in each of four more); the statement is elementary |
| "the rule = stored `R(T,V)`, signs included" (223 294 whole pairs) | **confirmed independently** at every pair I ran (§2 tables: all 109 998 whole pairs of the five all-whole cases and of sl_6 ω_3; all 15 090 D_5 ω_5 pairs with `b ≥ 2` and a random 2004); with parameters kept at all pairs of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and 1000 of D_5 ω_1 |
| "every coordinate is 0 or ±1" | **true at parameters 1, a normalisation statement**: with parameters kept the coordinates are `0` or signed Laurent monomials (`1`, `±r_2u_2`, `±r_2t_{21}`, `−r_1r_2t_{12}t_{21}`, …); every `−1` at parameters 1 comes from a non-trivial monomial (§2.3) |
| exact operator identity `Φ_TUΦ_UV = Σ x_DΨ_D` | **confirmed independently** at the level of operators on all components (every pair run) and of **elements** (klrw, 2228 2-paths, parameters kept in sl_4 ω_2, D_4 ω_1) |
| P37.3: all 22 636 complement pairs of sl_6 ω_3 | **confirmed on a sample of 400** (≥ 26 of each of the 7 kinds) with my own Rule SHORT and the stored idempotents; "local" only with qualifications (§3) |
| Observation 37.5, orbit rule, sign formulas, square statistics, (C)/(F) patterns | not re-derived (computed claims; P37.2(b) failure reported fairly, the post-hoc form is labelled as such — §4) |
| blindness of P37.1–P37.3 | P37.1/P37.2 on D_5 ω_5 and P37.3 **verifiably blind** (git); D_5 ω_1, sl_6 ω_2, sl_6 ω_3 blind by the internal records of the logs and the author's word only; the 300 D_5 ω_1 pairs and the P37.3 hash story are consistent with all records (§4) |
| "no C′ at whole pairs", "no global step", "no KLRW product" | correct with qualifications (§5): the middles, i.e. which neighbours are complements, still come from the type list and `[q¹]C′`; the operators are products in the faithful polynomial representation |
| cost estimate D_6 ω_6 | counts **confirmed independently** (all of them), the assumed type order of the arrow file **confirmed** on 600 pairs; the inversion share at whole pairs is 40 % (D_5 ω_5: 45 %), as assumed; the factor 3–30 per pair is a guess (no D_6 ω_6 timing exists) |

---------------------------------------------------------------------------------------------------------------------------

## 1. The proofs, line by line

Conventions checked against README, CONVENTIONS §5 and 26 §1.1: `B = End(⊕P′_T)^op`, product "first `a`, then `b`",
`P′_s = Ag_s⟨N_s⟩`, `Hom(P′_s,P′_t)_d = (g_sAg_t)_{d+N_s−N_t}`, `C′_TV := G_{s_Ts_V}` for whole types (26 Cor. 26.3′),
right action on the polynomial representation. 37 uses exactly these.

### 1.1 Lemma 37.0 — correct [proved]

`B_2(T,V) = Hom(P′_T,P′_V)_2`, and for whole types `dim_q Hom(P′_T,P′_V) = G_{s_Ts_V}` (26 Lemma 26.1, basis theorem)
`= C′_TV` (definition, 26 Cor. 26.3′). 26 Lemma 26.2: `G = Σ_D q^{δ(D)}H_D` with `H_D ∈ 1 + q²ℕ[[q²]]` — no cancellation.
If some `D` had `δ(D) ≤ 0`, `G` would have a non-zero coefficient in degree `≤ 0`, contradicting `[q^{≤0}]C′_TV = 0`
(positivity, `T ≠ V`; 26 Prop. 26.3 / Cor. 26.3′). With all `δ ≥ 1`: `[q²]G = Σ_D [q^{2−δ(D)}]H_D = #{δ = 2}` (only
`δ = 2` has `2 − δ ∈ {0, 2, 4, …}`). The parity clause (26 Lemma 26.4) is not even needed for the count. ✔

*Remark (sharper than 37 states).* (Pos) enters only through "`min δ ≥ 1`", which at a given pair is a **finite check on
the double cosets** (no `C′`): if `min_D δ(D) ≥ 1` is verified, the lemma holds at that pair unconditionally (the basis
theorem is the only input). `37_rule.py` performs exactly this check at every pair ("min delta >= 1"); so for every
computed pair Lemma 37.0 is unconditional. The same remark applies to (F5) at whole arrows: "exactly one `δ = 1` coset and
`min δ ≥ 1`" is equivalent to `[q^1]C′_TU = 1` (same argument one degree lower). Both checks hold at every pair and every
arrow I ran [computed; `R37_validate.py` (brute force over all bijections) and `R37_rule.py` (fields `mindelta`,
`moves_ok`), §2].

### 1.2 Lemma 37.1 — (a), (b) correct; (c) vacuous

(a) is 32 Lemma 32.2's computation (`δ = deg ψ_d − f_s − f_v`, `deg ψ_{w^v} = −2f_v`, balanced shift `N_s − N_v`), which
uses no inversion hypothesis: `Ψ_D` has balanced degree `δ(D)` for **every** coset, also with same-colour inversions. ✔
(b) is 32 Prop. 32.4(a) for an arbitrary inversion-free run-minimal `d` between states (R32 §1: (a) needs neither the
arrow nor (F5)). The component at `D` is the `w = 1` term because `wτ_d ∈ τ_dS_s` iff `w ∈ S_K` — the line given. ✔
(c) "push–pulls of distinct inversion-free double cosets are independent" (35 Lemma 35.1(d)) is correct but **empty for a
fixed pair of states**: by Lemma 37.6 a pair `(s,v)` has exactly one double coset with an inversion-free run-minimal
representative. (The same remark hits 35: Lemma 35.1(d) and the basis statement of Prop. 35.4(b) — "if these `δ = 1`
cosets have `ncc = 0`, the `Φ_D` are a basis" — have a non-empty hypothesis only when there is a single `δ = 1` coset;
likewise (H3) of Thm 35.2(b) can hold only when there is one `δ = 0` coset `x → s_V`. Not an error, but the referee of 35
should know it.)

### 1.3 Proposition 37.2 — (a) correct; (b) correct but only the case `b ≤ 1`

(a) `Ψ_D ∈ B_2(T,V)` by Lemma 37.1(a). The components `c_{D′}` are well defined (Dedekind uniqueness of the
decomposition over the right cosets `σS_s`, 32 §3) and linear in the element (the representation is a representation).
`Σλ_DΨ_D = 0` ⇒ `λN = 0` ⇒ `λ = 0` if `det N ≠ 0`; `b` independent elements in the `b`-dimensional `B_2(T,V)` (Lemma
37.0) form a basis. For `x ∈ B_2(T,V)`, `x = Σx_DΨ_D` with `x_D ∈ κ` **because** the `Ψ_D` span `B_2(T,V)` over `κ`;
then `c(x) = xN` as vectors of rational functions and `x = c(x)(p)N(p)^{−1}` at any `p` where all entries are defined and
`det N(p) ≠ 0`. ✔

*What "constant coordinates, computable at a single point" rests on:* (i) the basis theorem, through the dimension count
of Lemma 37.0 (and `min δ ≥ 1`), and (ii) `det N ≠ 0`. It is **not** a degree argument: the coordinates are scalars because
`B_2(T,V)` is a finite-dimensional `κ`-space spanned by the `Ψ_D`. *Is "`det N(p) ≠ 0` at one point" a certificate in the
exact sense claimed?* Yes: `N(p)` is the exact evaluation (over ℚ) of rational functions at a point where all denominators
are non-zero; a non-zero value of `det N` at one point proves `det N ≠ 0` in `Frac`. `37_rule.py` evaluates exactly
(Fractions / Sage `QQ`) and avoids poles (`37_lib.points` checks every denominator; the fast path uses points with distinct
positive coordinates, at which no factor `y_i − y_j`, `y_i + y_j`, `y_i` vanishes). The second evaluation point used by
37 is a consistency check, not part of the proof. Remark (1) (faithfulness not needed) is right.

(b) Under (I2) `N` is diagonal with non-zero entries (Lemma 37.1(b)). ✔ **But** by Lemma 37.6 at most one double coset
`s_T → s_V` is inversion-free, so (I2) forces `b ≤ 1`: (b) is the statement "if the only `δ = 2` coset is `D_0` then
`{Ψ_{D_0}}` is a basis", and the "diagonal matrix" is `1 × 1`. 37 noticed `b ≤ 1` (Lemma 37.6(b), "P37.1(f) was a
theorem") but did not revise §0, Prop. 37.2(b) and Remark (2), which still present (b) as the case "proved, no
certificate needed" against the case "certified otherwise". Counted [computed, `R37_rule.py`]: the pairs covered by (b)
with `b = 1` are 200 / 1776 / 2154 of 380 / 3090 / 3816 (sl_4 ω_2, D_4 ω_1, sl_5 ω_2); every (C) and (F) block, and the
(P) blocks whose single `δ = 2` coset has an inversion (40 / 262 / 304), are outside (b).

*Remark (2) ("Under (I2) this proves for `T ≠ V` what 32 could only certify type by type for `T = V` (P32.2)") is
overstated*, for three reasons: (i) under (I2) the space is at most one-dimensional and "the `δ = 2` components are
injective" reduces to `Ψ_{D_0} ≠ 0`, which was already 32 Prop. 32.4(a); (ii) wherever injectivity is a real statement
(`b ≥ 2`) it is certified pair by pair by `det N(p) ≠ 0` — exactly the status R32 gave P32.2 ("certified type by type,
not proved"); (iii) for `T = V` the argument does not transfer: `D_0(s,s)` is the identity coset (`δ = 0`), so by Lemma
37.6 **every** `δ = 2` self-coset has a same-colour inversion, and P32.2 is a statement about the identity component alone
(the `δ = 0` coset), on which the run elements `e_1(R)g_T` and the `Ψ_D` all have components; Prop. 37.2's argument
gives at best "the components at the identity and the `δ = 2` cosets are injective, given a certificate". So the argument
**does not prove P32.2**, and what it gives for `T ≠ V` beyond `b ≤ 1` is a certificate, like 32's.

### 1.4 Corollary 37.3 — correct; it gives `R(T,V)` exactly

`α_TU = λ_TUΦ_TU` with `λ_TU ≠ 0` needs `Φ_TU ∈ Hom^1(P′_T,P′_U)` (Lemma 32.2), `dim Hom^1 = 1` ((F5)) and `Φ_TU ≠ 0`
((Φ≠0)); then `Σ_Uμ_Uα_TUα_UV = Σ_D(Σ_Uμ_Uλ_TUλ_UVx_D(U))Ψ_D`, and since the `Ψ_D` are a **basis** this vanishes iff all
coefficients vanish. So the set is exactly `R(T,V)` — not a subspace (that would follow from a spanning set only) nor a
superspace (that would follow from evaluating at too few components). ✔ Hypotheses: (Pos) (for `b = dim B_2`, or the
local check), (F5), (Φ≠0) at every arrow used, **and `det N ≠ 0` when `b ≥ 2`** — 37 states the latter in the
corollary ("with `det N ≠ 0`"), but §0 and §8 list only (Pos), (F5), (Φ≠0). The statement does not need that the 2-paths
span `B_2(T,V)` (degree-2 generation); that enters only in "rank `X = b`", which 37 checks.

*Where `λ = 1` is used.* Only in the passage from the kernel of `(λ_TUλ_UVx_D(U))` to the left kernel of `X`, i.e. in the
comparison with the stored relations (canonical arrows). 37 says so (§1, Cor. 37.3, §0). Strictly, the comparison needs
only that `λ_TUλ_UV` is independent of `U` at each pair (vertex rescalings and a common factor are invisible) — 37 notes
this at D_5 ω_5. Nothing in 37 uses `λ = 1` silently; but **P37.3 uses its complement analogue** (Rule SHORT with scalar
1, computed by 35) as an input of the elements, not only of the comparison (§3).

### 1.5 §2 "How the coordinates are computed", Lemma 37.4, the permanent formula — correct

The Mackey sum is the composite of the two closed push–pull operators (substitution convention of R32_lib:
`(cf^σ)^τ = c^τf^{τσ}`) restricted to the keys of `D`. ✔ Lemma 37.4: an Euler factor of `t_0` is `(y_{d_2(p)} − y_{d_2(q)})`
with `p < q` in one run of `u` (`d_2` increasing on runs of `u`) or `(y_a − y_b)`, `a < b` in one run of `v`; `e_D` orients
pairs of one run of `v` by position; so common factors agree in orientation. ✔ Permanent formula: for a product of `m`
linear forms and `m` disjoint pairs, Leibniz `∂_e(fg) = ∂_e(f)g + s_e(f)∂_e(g)` distributes each `∂_{e_k}` onto one factor;
`∂` of a constant is 0, so each factor is hit exactly once; `s_{e′}` does not change the coefficients at a disjoint pair;
hence `Σ_bijections Π (a_{i_e} − a_{j_e}) = perm M`. ✔ (A bigon contains at most one strand of an excursion pair — the two
have the same colour — so `M[e][t] ∈ {0, ±(coefficient)}`.) The statements "no excursion ⇒ `x = +1`" and "one excursion ⇒
`±1` by the travelling member" are proved **given the orbit rule** at that 2-path (constancy + unique factorisation +
Lemma 37.4); the orbit rule itself is computed, as 37 says.

### 1.6 Lemma 37.6 — correct [proved]

A colour-preserving bijection (reds in order) without same-colour inversion is increasing on every colour, hence unique
(`d_0`). The run-minimal representative of a double coset is its unique element increasing on the runs of `s` whose
inverse is increasing on the runs of `v` (parabolic double cosets of Young subgroups, colour by colour; 26 Lemma 26.2); `d_0`
has both properties; so `D_0` is the only coset with an inversion-free representative. ✔ Consequences (a)–(d) ✔.
[computed, own code `R37_validate.py`, logs `R37_logs/validate_*.log`: at every pair `T ≠ V` joined by 2-paths and every
arrow of sl_4 ω_2 (560), D_4 ω_1 (4038), sl_5 ω_2 (4942) and at 3000 random ones each of D_5 ω_1, sl_6 ω_2, sl_6 ω_3,
D_5 ω_5: exactly one coset with an inversion-free representative, equal to the coset of `d_0`; my coset enumeration equals
brute force over **all** bijections (coset set, representative = unique element increasing both ways, `δ = min_{w∈D}deg ψ_w +
N_s + N_v`) and equals `R32_lib.double_cosets`; control "`N_d` omitted in `δ`" detected at 92 / 1208 / 1512 / 1314 / 1352
/ 1517 / 2035 pairs.]

### 1.7 §5 "Proved" (i)–(iii), §6 certificate — correct

(i) = Lemma 37.0; (ii) `b = 0` ⇒ `B_2 = 0` ⇒ every 2-path zero ✔; (iii) correct as a conditional (given the orbit rule).
The complement certificate of §6 (`rank ≤ dim span ≤ dim B_2 = b`, so rank `= b` makes the evaluation injective on the span
of the 2-paths and the kernel exact) is correct and needs no faithfulness. ✔ (In `37_compl.py` the `b = 0` pairs are not
computed — the kernel is set to "everything" from `[q²]C′ = 0`; correct by the same argument, but no element is tested
at those 4654 pairs. My spot check computes them: §3.)

---------------------------------------------------------------------------------------------------------------------------

## 2. Independent recomputation of the rule at whole pairs

### 2.0 Method and independence

Own code `checks/R37_lib.py`, `R37_rule.py`; nothing imported from `37_*` or `35_*` (37's code read only for comparison).
* *Representation:* `R32_lib.Rep` — the referee of 32's polynomial representation from 01 Def. A.2 (right action),
  validated against klrw products in R32 §2.0 (parameters kept in sl_4 ω_2, D_4 ω_1, with negative controls `t_{ab} ↔
  t_{ba}`, `r → −r`). 37 also builds on `R32_lib`, so this layer is shared; the **element-level check of §2.2 uses klrw
  directly** and does not depend on it.
* *Own:* the double-coset enumeration (contingency tables), run-minimal representatives, `δ`, `ncc`, block reversals,
  bubble words — validated by brute force over all bijections (§1.6). `Ψ_D = g_Tψ_{d_D}ψ_{w^V}g_V` and `Φ_TU` are **always
  built from words with the stored idempotents `g_json`** — no closed push–pull formula, no Mackey sum, no formula
  idempotent (37 uses the closed formula on the "fast path" and its own `gdiv`).
* *Coordinates:* `x(U)` solves `op(Φ_TUΦ_UV) = Σ_D x_D(U) op(Ψ_D)` on **all components** (the union of the keys of all
  operators), not only on the run-minimal representatives; an inconsistent system would refute the operator identity.
  At parameters 1: exact over ℚ at two random integer points (`x` must agree). With `--params`: the parameters `r_c,
  t_{cc′}, u_c` kept as indeterminates; `b` keys chosen at a random point, the `b × b` system solved over `ℚ(y, r, t, u)`,
  then the identity verified **symbolically on every key** and `x` checked free of `y`.
* Also computed: 37's own certificate `det N(p) ≠ 0` (components at the run-minimal representatives); `Ψ_D ≠ 0`;
  `Φ ≠ 0` at every arrow used; `min δ ≥ 1` and "one `δ = 1` coset" at every move; at `b = 0` the 2-path operators are
  computed and checked to be **zero** (37 only infers this from `b = 0`).
* *Comparison:* R31's stored `R(T,V)` (from R26b's klrw products, canonical normalisation, parameters 1). With
  `--params` also the relation space with **parameters kept**, computed here from R26b's Laurent products (via R31_lib's
  loader) converted to the canonical arrows by R31's canonical scalars **with their monomials**.
* *Controls:* (n1) one non-zero coordinate of a 2-path in the stored support negated ("wrong sign"); (n2) one `Ψ_D` with
  a non-zero coordinate replaced by the push–pull of a coset with `δ ≠ 2` ("wrong coset": the solve must fail or change);
  (n2b) `ψ_{w^V}` omitted in one used `Ψ_D` with a merge; (n3) one non-zero 2-path dropped (set to 0). Vacuous cases are
  counted separately: (n1), (n3) are vacuous where the stored `R` is 0 or everything (shape Z, `k = 1`, F); (n2) where no
  coset with `δ ≠ 2` exists or no coordinate is non-zero; (n2b) where no used coset has a merge.

### 2.1 Results [computed; `R37_rule.py`, logs `R37_logs/rule_*.log`, data `R37_data/rule_<tag>.jsonl`, the large
full runs gzip-compressed as `rule_{D5_w1,A5_w2,A5_w3}_all.jsonl.gz` (and `rule_D5_w5_b2.jsonl.gz`); every log ends with
"# watchdog: exit 0"]

| case (run) | pairs | `b > 0` | inversion coset / `N` not diag. | inversion move | status ok (identity consistent, `x` constant) | `det N(p) ≠ 0` | **rule = stored R** | (n1) det. / vac. | (n2) det. / vac. | (n2b) det. / vac. | (n3) det. / vac. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sl_4 ω_2, all, p = 1 | 380 | 328 | 128 / 88 | 0 | 380 | 328 | **380** | 260 / 120 | 120 / 208 | 40 / 288 | 260 / 120 |
| sl_4 ω_2, all, **params kept** | 380 | 328 | 128 / 88 | 0 | 380 | 328 | **380 (also with params: 380)** | 260 / 120 | — | — | 260 / 120 |
| D_4 ω_1, all, p = 1 | 3090 | 2590 | 814 / 552 | 272 | 3090 | 2590 | **3090** | 2360 / 730 | 1566 / 1024 | 916 / 1674 | 2360 / 730 |
| D_4 ω_1, all, **params kept** | 3090 | 2590 | 814 / 552 | 272 | 3090 | 2590 | **3090 (also with params: 3090)** | 2360 / 730 | — | — | 2360 / 730 |
| sl_5 ω_2, all, p = 1 | 3816 | 3152 | 998 / 694 | 184 | 3816 | 3152 | **3816** | 2734 / 1082 | 1944 / 1208 | 1096 / 2056 | 2734 / 1082 |
| D_5 ω_1, **all**, p = 1 | 19 620 | 16 326 | 4322 / 2816 | 1756 | 19 620 | 16 326 | **19 620** | 15 548 / 4072 | 12 326 / 4000 | 7816 / 8510 | 15 548 / 4072 |
| sl_6 ω_2, **all**, p = 1 | 27 064 | 22 114 | 5824 / 4016 | 1512 | 27 064 | 22 114 | **27 064** | 20 176 / 6888 | 16 794 / 5320 | 10 330 / 11 784 | 20 176 / 6888 |
| D_5 ω_1, sample (seed 3701) | 2000 | 1667 | 415 / 277 | 178 | 2000 | 1667 | **2000** | 1579 / 421 | 1242 / 425 | 801 / 866 | 1579 / 421 |
| sl_6 ω_3 whole, sample 2000 + all 88 F (seed 3703) | 2087 | 1638 | 619 / 279 | 352 | 2087 | 1638 | **2087** | 1307 / 780 | 1552 / 86 | 876 / 762 | 1307 / 780 |
| D_5 ω_5 whole, sample 2000 + all 4 F (seed 3705) | 2004 | 1452 | 501 / 262 | 362 | 2004 | 1452 | **2004** | 1272 / 732 | 1372 / 80 | 918 / 534 | 1272 / 732 |

**§2.1′ Further runs.**

| case (run) | pairs | `b > 0` | inversion coset / `N` not diag. | inversion move | status ok | `det N(p) ≠ 0` | **rule = stored R** | (n1) det. / vac. | (n2) det. / vac. | (n2b) det. / vac. | (n3) det. / vac. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sl_6 ω_3, **all 56 028 whole pairs**, p = 1 (913 s, 0.41 GB) | 56 028 | 43 096 | 15 110 / 7588 | 8984 | 56 028 | 43 096 | **56 028** | 36 780 / 19 248 | 40 680 / 2416 | 23 892 / 19 204 | 36 780 / 19 248 |

| sl_5 ω_2, all, **params kept** | 3816 | 3152 | 998 / 694 | 184 | 3816 | 3152 | **3816 (also with params: 3816)** | 2734 / 1082 | — | — | 2734 / 1082 |
| D_5 ω_1, 1000 random, **params kept** (seed 3702) | 1000 | 828 | 205 / 140 | 84 | 1000 | 828 | **1000 (also with params: 1000)** | 793 / 207 | — | — | 793 / 207 |

(The two parameter-kept runs were, by an error of mine, started twice concurrently — a waiting loop I believed dead
was alive, §Rules; the duplicate records were identical (0 of 268 resp. 1000 differ) and were removed; the summaries
are recomputed from the de-duplicated data: `R37_logs/rule_{A4_w2_params,D5_w1_params_s1000}_dedup_summary.log`.)

| D_5 ω_5, **all 15 090 whole pairs with `b ≥ 2`** (every (C) and (F) block; 1913 s, 0.55 GB) | 15 090 | 15 090 | 15 090 / 14 994 | 4128 | 15 090 | 15 090 | **15 090** | 15 086 / 4 | 14 202 / 888 | 9310 / 5780 | 15 086 / 4 |

D_5 ω_5 at `b ≥ 2` (`rule_D5_w5_b2.log`, data `rule_D5_w5_b2.jsonl.gz`): these are exactly the pairs at which the rule
needs the certificate; all certified, all equal to the stored `R(T,V)`; shapes C `k = 3…6` (9686 / 3474 / 1676 / 250) and
F `k = 3` (4) identical to 37's counts; `X` equal to 37's stored `X` up to column order at all 15 090 (`cmpX.log`);
coordinates `1 / −1 / 0` = 54 844 / 20 796 / 65 220 (all of 37's 65 220 zero coordinates of D_5 ω_5 lie at these pairs).
With the 2004-pair sample (which contains 264 of them), D_5 ω_5 is checked at 15 090 + 1740 = 16 830 distinct whole pairs;
the remaining ≈ 96 500 whole pairs have `b ≤ 1` (shape Z or P, where the rule is certificate-free) and were checked only
on the sample.

sl_6 ω_3 in full: coordinates `1 / −1 / 0` = 92 268 / 20 916 / 30 168 and the shapes (incl. F `k = 2`: 88, Z `k = 2`:
160, C `k = 6`: 80) identical to 37's log; `X` equal to 37's stored `X` up to column order at all 43 096 pairs with
`b > 0` (`cmpX.log`); patterns (`patterns.log`): all 27 986 (I2) pairs have `b = 1` and no zero coordinate; in all 7188
(C) blocks with `D_0` exactly 2 paths meet it; 416 (C) blocks without `D_0`, all with an inversion move; the 88 (F)
blocks have no `D_0` (40 of them without any inversion move) — as 37 reports for sl_6 ω_3.

In every run: `min δ ≥ 1` at every pair, every move has exactly one `δ = 1` coset and `min δ ≥ 1` ((F5) locally), every
`Φ` used and every `Ψ_D` is non-zero, `rank X = b` at every pair with `b > 0`, at every `b = 0` pair all 2-path operators
are zero, and no control was "not detected". Shapes and coordinate values coincide with 37's: e.g. coordinates `1 / −1 / 0`
= 696 / 140 / 176 (sl_4 ω_2), 5506 / 1188 / 1360 (D_4 ω_1), 6774 / 1436 / 1828 (sl_5 ω_2), 34 378 / 6668 / 7584
(D_5 ω_1), 47 154 / 9040 / 11 600 (sl_6 ω_2) — **identical to 37's logs**; shapes (Z, P, C, F with their `k`) identical
to 37's in the full runs; the samples contain every shape that occurs (sl_6 ω_3: Z `k = 1, 2`, P `k = 1…5`, C `k = 3…6`,
F `k = 2`; D_5 ω_5: also F `k = 3`).
**Coordinates themselves, not only kernels** [computed; `R37_cmpX.py`, log `R37_logs/cmpX.log`, pure Python]: my matrix
`X` equals 37's stored `X` (`37_data/rule_CASE.json.gz`) up to the order of the `δ = 2` cosets at **every** pair compared —
328 / 2590 / 3152 / 16 326 / 22 114 pairs with `b > 0` of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 (all) and the
1452 of the D_5 ω_5 sample; `b = 0` in both at all other pairs.

### 2.2 The operator identity at the level of elements (klrw) [computed; `R37_klrw.py`, logs `R37_logs/klrw_*.log`]

`Φ_TU`, `Φ_UV` and the `Ψ_D` built as elements of `A` one generator at a time (R26b's Laurent wrapper over `alg.py`,
stored `g_json`), the product `Φ_TU·Φ_UV` computed by klrw, compared with `Σ_D x_D(U)Ψ_D` (`x` from §2.1's operator
solve). sl_4 ω_2 and D_4 ω_1 **exactly over `ℚ[r, t, u]^{±1}`** with the monomial coordinates; the other cases after
specialising all parameters to 1 (a ring map; the klrw basis stays a basis). Sample: pairs with `b ≥ 2` (exchange cosets)
and with `b = 1`, one random middle each.

| case | 2-paths | `b = 1` (of which inversion coset) | `b ≥ 2` | identity holds | (c1) `x_D` negated: det. | (c2) `ψ_{w^V}` omitted: det. / vac. | (c3) wrong coset: det. / vac. |
|---|---|---|---|---|---|---|---|
| sl_4 ω_2, params kept | 60 | 30 (6) | 30 | **60** | 60 | 3 / 57 | 52 / 8 |
| D_4 ω_1, params kept | 80 | 40 (5) | 40 | **80** | 80 | 28 / 52 | 61 / 19 |
| D_5 ω_1 | 40 | 20 (0) | 20 | **40** | 40 | 20 / 20 | 36 / 4 |
| sl_6 ω_2 | 40 | 20 (2) | 20 | **40** | 40 | 19 / 21 | 35 / 5 |
| sl_6 ω_3 | 40 | 20 (5) | 20 | **40** | 40 | 23 / 17 | 40 / 0 |
| D_5 ω_5 | 40 | 20 (2) | 20 | **40** | 40 | 23 / 17 | 39 / 1 |

**§2.2′ Larger samples** (seed 3791; logs `klrw_{A3_w2,D4_w1}_400_params.log`, `klrw_{D5_w1,A5_w2,A5_w3,D5_w5}_300.log`;
they may overlap with the first round):

| case | 2-paths | `b = 1` (of which inversion coset) | `b ≥ 2` (max `b`) | identity holds | (c1) det. | (c2) det. / vac. | (c3) det. / vac. |
|---|---|---|---|---|---|---|---|
| sl_4 ω_2, params kept (one 2-path at **every** pair with `b > 0`) | 328 | 240 (40) | 88 (2) | **328** | 328 | 40 / 288 | 208 / 120 |
| D_4 ω_1, params kept | 400 | 200 (28) | 200 (3) | **400** | 400 | 126 / 274 | 324 / 76 |
| D_5 ω_1 | 300 | 150 (12) | 150 (4) | **300** | 300 | 128 / 172 | 272 / 28 |
| sl_6 ω_2 | 300 | 150 (20) | 150 (4) | **300** | 300 | 122 / 178 | 268 / 32 |
| sl_6 ω_3 | 300 | 150 (38) | 150 (5) | **300** | 300 | 171 / 129 | 290 / 10 |
| D_5 ω_5 | 300 | 150 (26) | 150 (5) | **300** | 300 | 183 / 117 | 294 / 6 |

So the operator identity `Φ_TUΦ_UV = Σ_D x_D(U)Ψ_D` holds **as an identity of elements of A** (klrw products) at all
1928 + 300 sampled 2-paths, exactly over the Laurent ring in sl_4 ω_2 and D_4 ω_1; no control was "not detected"
(vacuous: (c2) where the coset has no merge, (c3) where the pair has a single coset).

### 2.3 Parameters kept: what "0 or ±1" means [computed; `rule_{A3_w2,D4_w1}_params.log`, data
`R37_data/rule_{A3_w2,D4_w1}_params.jsonl`]

With `r, t, u` symbolic, every coordinate at every pair of sl_4 ω_2 (1012 coordinates), D_4 ω_1 (8054), sl_5 ω_2
(10 038) and at 1000 random pairs of D_5 ω_1 (2455) is constant in `y` and is `0` or a **signed Laurent monomial**
(8, 21, 27, 39 distinct values; the bare constant `−1` never occurs in any of the four), and the rule's relation space
equals the one computed from klrw products with parameters at all 380 + 3090 + 3816 + 1000 pairs. In detail: sl_4 ω_2 — `1` (644), `0` (176), `−r_2u_2` (72), `−r_2t_{23}` (34),
`−r_2t_{21}` (34), `r_2u_2` (24), `r_2t_{21}` (14), `r_2t_{23}` (14); D_4 ω_1 — 21 distinct values, e.g. `1` (5006),
`−r_1u_1` (282), `−r_1t_{12}` (258), `−r_1r_2t_{12}t_{21}` (120). The rule's relation space equals the relation space of
the canonical 2-paths computed from **klrw products with parameters kept** (R26b) at all 380 + 3090 pairs. So: (i) "every
coordinate is 0 or ±1" is the specialisation at parameters 1 of "every coordinate is 0 or a signed monomial" — a
statement about the normalisation of the `Ψ_D` and of the parameters (a rescaling of `Ψ_D` rescales its column; the sign
convention `t_{c′c} = −t_{cc′}` of CONVENTIONS §1 would change signs); (ii) **every `−1` at parameters 1 carries a
non-trivial monomial** (in these two cases the bare constant `−1` never occurs; of the `+1`'s at parameters 1, 644 of 696
resp. 5006 of 5506 are the constant `1`, the rest are positive monomials), consistent with 37's reading that signs come from excursions (a strand crossing twice brings a bigon
`t·y`, the divided difference a factor `r`); (iii) the relation coefficients are monomials, as R31's Laurent
factorisation says. 37's sign formulas of §4 are therefore statements at parameters 1; with parameters they hold for the
sign of the monomial.

---------------------------------------------------------------------------------------------------------------------------

## 3. The complement pairs of sl_6 ω_3 (P37.3)

*What `37_compl.py` uses* (read): (1) front 35's formula idempotents from the cache `SCRATCH/35_parts/G_A5_w3_p1.pkl`
(35 Thm 35.2; "proved modulo positivity", equal to the stored ones by 35's computation); (2) the arrow cosets from 35's
table `35_data/arrowrule_A5_w3.json` (Rule SHORT; the coset index into the `δ = 1` cosets sorted by `(δ, d)`; the
table asserts `κ = 1` at every entry, which 35 obtained by comparison with the stored arrows); 37 does not re-run the
non-vanishing test that defines Rule SHORT; (3) `b = [q²]C′_TV` from 34's `cartan` file (Gram series); (4) the
divided-power idempotent of the state on the right of whole-to-complement moves. At `b = 0` (4654 pairs) nothing is
computed: the kernel is set to "everything" from `[q²]C′ = 0` (correct by §6's certificate argument, but these pairs
test no element). The certificate argument of §6 is correct (§1.7).

*Is "local" justified?* Per pair, yes; but the inputs are not "from the states": the complement idempotent of `T` is
`g_x − Σ_V a_Vb_V/λ_V` over the other summands of a source state (35), whose identification needs the Gram series and the
type list, and the arrow needs Rule SHORT, a **computed** rule (with a non-vanishing test, and the scalar 1 — the
complement analogue of `λ = 1` — used here as an input of the elements, not only of the comparison). So P37.3 shows:
*given 35's elements and `C′`, the relations at complement pairs follow pair by pair from a rank certificate.* Since the
stored `R(T,V)` was computed from klrw products of the stored canonical arrows, and 35 found its elements equal to the
stored ones, P37.3(b) is largely a re-confirmation of 35's equalities in product form; the new content is (a) and (c)
(rank `= b` already from the `δ ≤ 2` components).

*My spot check* [computed; `checks/R37_compl.py A5_w3 400 --seed 3733`, log `R37_logs/compl_A5_w3_400.log`, 68 s, 0.4 GB;
own code: stored idempotents `g_json` for every type (no 35 cache in the computation), **Rule SHORT re-implemented from 35
§5.1** (the `δ = 1` cosets `x_T → x_U` ordered by `ℓ(d) − N_d`, the first with `G_TΦ_DG_U ≠ 0`), own cosets, own
components, `b` from 34's `cartan` (read-only), kernel compared with R31's stored `R(T,V)`]. Sample: 400 of the 22 636
pairs, at least 25 of each of the seven kinds (corners W/C, middles W/C).

| | CC-midC | CC-midW | CW-midC | CW-midW | WC-midC | WC-midW | WW-midC | all |
|---|---|---|---|---|---|---|---|---|
| pairs | 26 | 39 | 38 | 83 | 31 | 78 | 105 | **400** |
| of which `b = 0` (2-path operators computed: all zero) | 0 | 7 | 0 | 29 | 0 | 20 | 11 | 67 |
| certificate rank `= [q²]C′` | 26 | 39 | 38 | 83 | 31 | 78 | 105 | 400 |
| kernel = stored `R(T,V)` | 26 | 39 | 38 | 83 | 31 | 78 | 105 | **400** |

* The `δ ≤ 2` components sufficed at all 333 pairs with `b > 0` (as 37's (c)).
* **Arrows** (757 complement-end arrows met): my Rule SHORT gives an operator equal to the stored canonical arrow with
  **`κ = 1` at all 757**; the chosen coset is the shortest `δ = 1` coset at 747 and the second at 10 (the shortest has a zero
  sandwich there); 410 of the 757 arrows have 2–10 `δ = 1` cosets; ties in `ℓ(d) − N_d` occur at 6 arrows but only with
  zero-sandwich cosets, so Rule SHORT's choice is unambiguous on the sample (as 35 states).
* **35's formula idempotents** (the cache 37 uses) **equal the stored `g_json` as operators on `M_x` at all 112
  complement types met** (of 117).
* Controls: (c1) one 2-path in the stored support negated — detected 299 / 299. (c3) at one complement arrow of a support
  path, another `δ = 1` coset instead of Rule SHORT's — detected 223, **not detected 44**, vacuous 32 (one coset only); the
  44 are presumably the arrows where the other coset also gives `+α` (35 §5.1: a second non-zero coset gives `±α`; with
  `+α` the kernel cannot change) — not verified individually. (c2) all
  complement idempotents of the pair replaced by the plain state idempotents `g_x` — detected only 117 of 333: **a weak
  control** (dropping the projection onto the complement summand often leaves the rank and kernel at the `δ ≤ 2` keys
  unchanged), reported for completeness, not as evidence.

So P37.3 is **confirmed on 400 pairs with independent code** (and with an independent implementation of Rule SHORT and
the stored instead of the formula idempotents); the full 22 636 rest on the author's run.

---------------------------------------------------------------------------------------------------------------------------

## 4. Predictions and blindness (read-only `git log` / `git show --stat`, file times, the logs' own headers)

*Records.* The first commit containing anything of front 37 is `1b93cae` (2026-12-03 13:16:38): it contains
`pred_P37_1.txt` and `pred_P37_3.txt` (SHA-256 recomputed by me: `71a41149…6a01` and `861c57ae…0803`, as stated), the
scripts `37_lib.py`, `37_rule.py`, `37_struct.py`, `37_compl.py` (unchanged since: `git diff 1b93cae HEAD` empty for
them), the finished test logs `rule_{D5_w1,A5_w2,A5_w3}.log`, `struct_{D5_w1,A5_w2,A5_w3}.log`, the 20-pair debug sample
of `37_compl.py`, and the D_5 ω_5 rule log as it stood when cut (header + one progress line at pair 2000 of 136 590,
showing "R_rule(T,V) = stored R(T,V): 1594" for the first 1594 whole pairs). The handback commit `4b446b8` (13:47:52)
adds the D_5 ω_5 rule rerun (watchdog start 13:17:35), `struct_D5_w5.log` (13:35:10) and `compl_A5_w3.log` (13:36:12).
File times (not tamper-proof, but consistent): `37_lib.py`, `37_rule.py` 13:02:09; `pred_P37_1.txt` 13:06:40;
`37_struct.py` 13:07:31 (after the hash — disclosed by 37 as a change of reporting only); `37_compl.py` 13:09:14;
`pred_P37_3.txt` 13:09:33; `compl_A5_w3_sample.json.gz` 13:09:51. Every decisive log contains exactly one run, starts
with the SHA-256 of the prediction file and the watchdog start time: D_5 ω_1 13:07:49, sl_6 ω_2 13:08:46, sl_6 ω_3
13:10:24, D_5 ω_5 13:17:35, struct runs 13:08:38 / 13:10:11 / 13:15:05 / 13:35:10, P37.3 13:36:12 — all after the
stated hash times.

| prediction / case | verdict |
|---|---|
| P37.1, P37.2 on D_5 ω_1, sl_6 ω_2, sl_6 ω_3 | **blind by the internal records only** (hash header printed by the script before the outcome in a single-run log, run start after the hash time, scripts unchanged since); not verifiable from git (prediction and outcome first appear in the same commit) |
| P37.1, P37.2 on D_5 ω_5 | **verifiably blind** (prediction committed at 13:16:38; the rerun and the struct run started afterwards). The 1594 pairs visible in the committed cut log were also computed after the prediction (same hash header, start 13:15:38) |
| P37.3 (sl_6 ω_3 complement pairs) | **verifiably blind** for the full run (13:36:12 > commit); the 20-pair debug sample (13:09:51) is after the stated hash time by the file times |
| the 300 D_5 ω_1 pairs seen before P37.1 | **consistent with the records**: the profile `SCRATCH/37_parts/prof.out` (13:01:47) shows one `37_rule.py` run over exactly 300 pairs (`stored` and `delta2` called 300 times, 23 s); 37 excludes them from "blind" — correct and fair |
| P37.3's first hash "with a wrong clock time" | **author's word only** (the first version is not kept); nothing contradicts it, and the error (a later time, "13:20") did not favour the author |
| failure of P37.2(b) | **reported fairly**: in §Outcomes, the outcome summary, §4, §8 "Failed", STATUS row 37; the generalised orbit rule is labelled "post hoc, not blind" in §4 and §Outcomes and "post hoc" in §8 and in the logs' script (`37_orbit2.py`, written 13:18 after the failure). One place blurs it: §0 says "Signs in closed form (Observation 37.5, computed; blind on four cases in the form of §4(c), the orbit rule needed a correction for runs of length 3)" — accurate but terse; the "Gysin push-forward" sentence of §0 is the post-hoc form and is not marked there |

Two further remarks. (i) The content of P37.1 was largely forced before the tests: (a) and (f) are theorems (Lemma 37.0,
37.6), (b) at (I2) pairs is a theorem, (c) is implied by Prop. 37.2(a) once (b) holds; the real predictions were (b) at
pairs with exchange cosets, (d) and (e). (ii) Of the "223 294 pairs reproduced", **73 786** have a stored `R(T,V)` equal to 0 or to everything
(shape Z, `k = 1`, or shape F), where "signs included" is empty and the comparison tests only `b` or `rank X = k`; the
pairs at which the comparison tests ratios and signs are those counted by 37's control (c1): 260 + 2360 + 2734 + 15 548 +
20 176 + 36 780 + 71 650 = **149 508** (my own counts agree, §2). That is still a strong test; the headline should say so.

---------------------------------------------------------------------------------------------------------------------------

## 5. Wording and consequences

* **"proved, not only computed, modulo standing hypotheses" (§0).** True for the statement "certificate ⇒ rule"; but
  `det N ≠ 0` is a per-pair computed certificate at every pair with `b ≥ 2` (all (C), (F) blocks and the inversion-coset
  (P) blocks need at least a non-vanishing computation), and §0's "proved … whenever these cosets have no same-colour
  inversion" is the case `b ≤ 1` only (§1.3). §0 should list `det N ≠ 0` among the hypotheses and say that the proved,
  certificate-free case is `b ≤ 1` with `Δ_2 ⊆ {D_0}`.
* **"rule".** Fair: an algorithm from the states with a per-pair exact certificate, whose output is provably `R(T,V)` when
  the certificate succeeds. It is not a closed formula: at inversion moves and inversion cosets the coordinates come from
  composing operators (words) in the polynomial representation.
* **"local".** Correct at whole pairs: the computation at `(T,V)` uses `s_T`, `s_V`, the middles' states, and the arrows.
  At complement pairs (§3) it additionally uses the complement idempotents (built from the decomposition of a source
  state, i.e. from the Gram series and the neighbouring summands), Rule SHORT (a computed rule with scalar 1) and
  `[q²]C′_TV` for the certificate — local per pair, but with inputs that are themselves products of other computations.
* **"no KLRW product".** Literally true (klrw is never called); the operators are compositions of words in the faithful
  polynomial representation, i.e. products computed in another model. "No global elimination" is correct.
* **"the rule needs no C′ at whole pairs".** Correct for `b` (= `#{δ = 2}`, Lemma 37.0, with `min δ ≥ 1` checkable on
  cosets) and for the arrows between whole types (one `δ = 1` coset). Not quite for deciding *which* pairs are whole pairs:
  that needs the type list and the arrows to complement types, i.e. `[q¹]C′` for complements (from the Gram series). In the
  five all-whole cases nothing beyond the states is needed. 37's code does read `C′` (34's `cartan` file) — only to check
  `b = [q²]C′` and the arrow list.
* **"the T ≠ V analogue of 'identity components suffice', which in 32 was only certified type by type"** — overstated;
  it does not prove P32.2 for `T = V` (§1.3: under (I2) the claim is trivial, elsewhere it is a certificate as in 32, and
  for `T = V` all `δ = 2` self-cosets have inversions and P32.2 is about the identity component).
* **"Every coordinate is 0 or ±1"** — a statement at parameters 1 in the normalisation of the `Ψ_D` (bubble-sort words,
  divided-power idempotents `r^{−1}xψ`, no `r^{−f}` rescaling). With parameters kept the coordinates are signed Laurent
  monomials; rescaling a `Ψ_D` rescales its column. The invariant content is the relation space.
* **"The sign of a square is therefore a product of 2-path quantities, not of arrow quantities" (§0, §4).** Expressing `σ`
  through 2-path quantities does not show that it is *not* a product of arrow quantities (that is the coboundary question,
  which 37 itself calls open: "I did not find an invariant"). Should read "is given by 2-path quantities; whether it is a
  coboundary of arrow signs is not decided here".
* **"D_5 ω_5's 113 296 whole pairs took 18 minutes and 0.8 GB (34's joint propagation: 4.2 hours, 5.6 GB, all pairs at
  once)."** The two computations are not comparable: 34 determines all relations (diagonal and complement pairs included)
  from `C′` without any element, up to arrow signs; 37 computes the off-diagonal relations at whole pairs only, from
  elements (operators) — closer in kind to the product computation it replaces. The comparison should be qualified.
* **Numbers.** "(P) blocks whose unique `δ = 2` coset has an inversion: 40 / 262 / **356** / 1506 / 1808" — 37's own
  shape log gives **304** for sl_5 ω_2 (`shapes_A4_w2.log`: 232 + 8 + 64), as does my count; the other four agree.
  "223 294 pairs" includes 73 786 pairs where the stored `R` is 0 or everything (§4).

### 5.1 The cost estimate for D_6 ω_6 [computed; `checks/R37_cost.py`, log `R37_logs/cost.log`; own counting code]

* **Counts reproduced exactly** from `29_data/arrows_D6_w6.json.gz`, `types_D6_w6.json.gz`: 32 948 types = 22 764 whole +
  10 166 new + 18 new_laurent; 357 565 arrow records, all of multiplicity 1, 715 130 ordered arrows, 349 266 with a
  complement end; 9 543 130 pairs `T ≠ V` joined by 2-paths, 18 721 104 2-paths; 2 366 244 whole pairs with 4 250 556
  2-paths; largest `k` = 31; whole states by longest run {1: 87, 2: 7946, 3: 12 331, 4: 2400}; 17 strands.
* **The assumed type order of the arrow file ("whole, new, new_laurent") is confirmed** for the whole part: at 300 random
  whole–whole arrows the two whole states have exactly one `δ = 1` coset and `min δ ≥ 1`, and at 300 random whole–whole
  non-arrows no `δ = 1` coset; control (target index shifted by one) violates this at 97 of 100.
* **Share of whole pairs needing operators** (2000 random whole pairs of D_6 ω_6, cosets only): `b = 0` 697, `b ≥ 1` 1303,
  of which 524 (40 %) have an inversion coset or an inversion move (D_5 ω_5: 35 932 / 80 282 = 45 %); `b` up to 10, `k` up
  to ≥ 9 in the sample. So "a similar share of inversion pairs" is right.
* **The extrapolation.** The arithmetic is right (1052 s / 113 296 pairs ≈ 9.3 ms per pair; × 2.37·10⁶ ≈ 6 h; × 3–30 ⇒
  18–180 CPU-hours), but the factor 3–30 is not measured: no pair of D_6 ω_6 was timed, and the operator cost grows with
  the orbit sizes (runs of length 4: `|S_4| = 24` terms per merge, products of two such for a 2-path) and with `b` (up to 10:
  `N` of size 10). It is an order-of-magnitude guess and should be labelled so (one could time 200 pairs; the run-length-4
  idempotent is the only missing piece). The statement "the bottleneck is the 75 % of pairs with complements" is right.
* **Arithmetic slip in (iii):** "34 §5 estimated the series at 1–2 orders of magnitude above 0.56 ms per pair at D_6 ω_6,
  i.e. roughly 1–40 CPU-hours for these pairs" — with 7.18·10⁶ pairs, 5.6–56 ms per pair gives **≈ 11–110 CPU-hours**
  (1 h would be 0.56 ms per pair, i.e. no increase).
* **Side result (beyond 37's scope; cosets only, no element)** [computed; `checks/R37_shape_d6.py`, log
  `R37_logs/shape_d6_s20000.log`]: at 20 000 random whole pairs of D_6 ω_6, `min δ ≥ 1` everywhere and `b = #{δ = 2}`
  satisfies **`b ≤ k` and `b ∈ {0, 1, k−1, k}` at every pair** (Z 6995, P 10 980, C 1915, F 110; exactly one or zero
  inversion-free `δ = 2` cosets, 10 003 / 9997). Since `b = dim B_2(T,V)` (Lemma 37.0) and `k` comes from the arrow file,
  this is a products-free test of the counting part of Conjecture 31.3 (and of `b ≤ k`, which degree-2 generation needs)
  in a case where no relation has ever been computed.

---------------------------------------------------------------------------------------------------------------------------

## 6. Anything else

* **No failing pair and no pair violating a hypothesis** in any of my runs: `min δ ≥ 1`, one `δ = 1` coset per move,
  `Φ ≠ 0` at every arrow used (also at all inversion arrows met), `Ψ_D ≠ 0`, `det N(p) ≠ 0`, `rank X = b`, and the
  operator identity consistent on all components at every pair with `b > 0`. 37's own code checks `min δ ≥ 1` and the
  moves but **not `Φ ≠ 0` at inversion arrows** (a zero `Φ` would only show up as a mismatch); my runs supply that check.
* **Consequence of Lemma 37.6 for front 35** (to be passed to R35): 35 Lemma 35.1(d), the basis clause of Prop. 35.4(b)
  and hypothesis (H3) of Thm 35.2(b) can be non-vacuous only when the relevant set of cosets has one element, because a
  pair of states has exactly one double coset with an inversion-free representative.
* **D_6 ω_6 side check** (§5.1): the counting part of the shape rule, `b ∈ {0, 1, k−1, k}`, and `b ≤ k` hold at 20 000
  random whole pairs, computed from states and the arrow file only.
* **§5's (C)-block pattern, re-derived from my own `X`** [computed; `R37_patterns.py`, log `R37_logs/patterns.log`]: at
  every (I2) pair `b = 1` and no coordinate is 0; every (P) block has no zero 2-path; every coordinate is in `{0, ±1}`
  (parameters 1); in every (C) block containing `D_0`, exactly 2 paths meet it (sl_4 ω_2 88, D_4 ω_1 552, sl_5 ω_2 694,
  D_5 ω_1 2800, sl_6 ω_2 4000 — all of them). **But** 37's sentence "(the exception: 16 + 16 + 16 blocks of D_4 ω_1,
  sl_5 ω_2, sl_6 ω_2 and 16 of D_5 ω_1 with no inversion-free coset, all with an inversion move)" misattributes: in D_4 ω_1
  and sl_5 ω_2 **every** (C) block contains `D_0` (their 16 + 16 special blocks contain `D_0` and an inversion move —
  37's own `shapes_{D4_w1,A4_w2}.log`); the blocks without `D_0` are 16 in D_5 ω_1 and 16 in sl_6 ω_2 (my count agrees),
  416 in sl_6 ω_3 and **1218 in D_5 ω_5, of which 32 have no inversion move at all** (37's `shapes_D5_w5.log`: "C k=3
  b=2: 0 inversion-free delta2 coset(s): 32"; confirmed from my own `X` at all D_5 ω_5 pairs with `b ≥ 2`: 13 868 (C)
  blocks with `D_0`, each met by exactly 2 paths; 1218 without, 32 of them with no inversion move; `patterns.log`; e.g. `T = 235 → V = 192`, middles 165, 238, 1040, both `δ = 2`
  cosets with inversions (`ncc = 2, 1`), all moves inversion-free, `X = ((0,1),(1,−1),(1,0))`). So §5's summary "shape
  (C) is `D_0` met by two paths plus `b − 1` exchange cosets" does not describe 1634 of the (C) blocks of the two
  triple-colour cases, and the reduction of Conj. 31.3 in §5 (a)–(c) has to cover (C) blocks made of exchange cosets only
  (for inversion-free 2-paths there, the identity Mackey term lies in `D_0`, which is then not a `δ = 2` coset). "2552 /
  2724 C blocks of D_5 ω_1 with `D_0`" should read 2800 of 2816.
* The control (c2) of `37_rule.py` ("Euler classes of one move reversed") is implemented as the negation of a row of `X`,
  i.e. it is the same operation as (c1) on another path; it tests the comparison, not the orientation convention.
  Harmless, but it should not be described as an independent control of the Euler orientation.

---------------------------------------------------------------------------------------------------------------------------

## Errors, ranked

No mathematical error in the proofs. Overstatements and slips, most important first:

1. **The certificate-free case is only `b ≤ 1`.** §0 ("proved (given positivity) whenever these cosets have no
   same-colour inversion, and certified … otherwise"), Prop. 37.2(b), Remark (2), §8 and STATUS row 37 present (I2) as a
   substantial proved case; by 37's own Lemma 37.6 it is the case `Δ_2 ⊆ {D_0}`, `b ≤ 1`. At every pair with `b ≥ 2` (all
   (C) and (F) blocks: 88 / 552 / 694 / 2816 / 4016 / 7692 / 15 090 pairs in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1,
   sl_6 ω_2, sl_6 ω_3, D_5 ω_5, from 37's shape logs) and at the (P) blocks whose coset has an inversion (40 / 262 / 304 /
   1506 / 1808 / 7418 / 11 880), the rule's correctness rests on a computed per-pair certificate; `det N ≠ 0` is missing from the hypothesis lists of §0, §8 and STATUS.
2. **"The `T ≠ V` analogue of 'identity components suffice' (P32.2), which 32 could only certify"** — not an analogue
   that is proved: trivial under (I2), certified per pair elsewhere (as 32), and nothing for `T = V`, where every `δ = 2`
   self-coset has an inversion and P32.2 concerns the identity component. It does not prove P32.2.
3. **"Every coordinate is 0 or ±1"** is a statement at parameters 1 in a fixed normalisation of the `Ψ_D`; with parameters
   the coordinates are signed Laurent monomials (`±r_2u_2`, `−r_1r_2t_{12}t_{21}`, …) and every `−1` carries a monomial.
4. **P37.3 "local"**: the elements at complement pairs are inputs computed by 35 (formula idempotents; Rule SHORT with
   scalar 1 — the complement analogue of `λ = 1`, here used to build the elements, not only to compare), and `b` needs the
   Gram series; the 4654 `b = 0` complement pairs are not computed at all.
5. **Headline count**: 73 786 of the 223 294 pairs have stored `R` = 0 or everything and do not test signs; 149 508 do.
6. **"The sign of a square is a product of 2-path quantities, not of arrow quantities"** does not follow (the coboundary
   question is open, as 37 says elsewhere).
7. **Comparisons of cost** with 34 (different outputs) and the factor 3–30 for D_6 ω_6 (a guess, no timing).
8. **"No C′ at whole pairs"**: true for `b` and the whole–whole arrows; the classification of pairs as "whole pairs" needs
   the complement arrows. **"No KLRW product"**: the operators are products in the polynomial representation.
9. §5's (C)-block description: the "16 + 16 + 16 exceptions" are misattributed (none without `D_0` in D_4 ω_1, sl_5 ω_2),
   and 1634 (C) blocks of sl_6 ω_3 / D_5 ω_5 have no `D_0`, 32 of them without any inversion move (§6) — the summary
   "(C) = `D_0` met by two paths plus exchange cosets" and the reduction (a)–(c) of Conj. 31.3 do not cover them.
10. Slips: "356" for sl_5 ω_2 (37's own log: 304); "2552 / 2724" (D_5 ω_1 C blocks with `D_0`: 2800 of 2816); §7 (iii)
   "1–40 CPU-hours" (from 34's figures: ≈ 11–110); Lemma 37.1(c) is vacuous; the "Gysin push-forward" sentence of §0 is the
   post-hoc form and is not marked so there; the blindness of the D_5 ω_1, sl_6 ω_2, sl_6 ω_3 tests rests on the logs'
   internal records, which §Predictions should say (git cannot separate prediction and outcome there).

## Repair list for 37 (I do not edit 37)

* **R1.** §0, §8, STATUS row 37: add "`det N ≠ 0` at the pair (an exact one-point certificate; automatic only when the
  `δ = 2` cosets are inversion-free, which by Lemma 37.6 means `Δ_2 ⊆ {D_0}`, `b ≤ 1`)" to the hypotheses of the rule;
  replace "proved … whenever these cosets have no same-colour inversion" accordingly; give the number of pairs with
  `b ≥ 2` per case.
* **R2.** Prop. 37.2(b): restate as the case `Δ_2 = {D_0}`; Remark (2): withdraw the comparison with P32.2 or rewrite it
  as "for `b ≥ 2` a per-pair certificate, as 32's after R32; nothing for `T = V`" (R37 §1.3).
* **R3.** Lemma 37.1(c): note that it is vacuous for a fixed pair of states (Lemma 37.6), or drop it.
* **R4.** Wherever "0 or ±1" appears (§0, §3, §8, P37.1(d) outcomes): "at parameters 1, in the normalisation of the
  `Ψ_D`; with parameters kept, 0 or a signed Laurent monomial (R37 §2.3)". Say the same for the closed sign formulas of §4.
* **R5.** §0, §4: "is given by 2-path quantities; whether it is a coboundary of arrow signs is not decided".
* **R6.** §0, §Outcomes: report the 149 508 pairs at which the comparison tests ratios and signs (and 73 786 at which the
  stored `R` is 0 or everything).
* **R7.** §5: 356 → 304 (sl_5 ω_2); §7 (iii): "1–40 CPU-hours" → ≈ 11–110 CPU-hours (7.18·10⁶ pairs × 5.6–56 ms).
* **R8.** §0: qualify "no `C′`" (classifying pairs as whole needs the complement arrows) and "no KLRW product" (operators
  in the faithful polynomial representation); qualify the comparison with 34's 4.2 h.
* **R9.** §6 / P37.3: list the inputs (35's idempotent cache, 35's Rule SHORT table with `κ = 1` asserted, 34's `[q²]C′`),
  say that the `b = 0` pairs are not computed, and write "obtained pair by pair given 35's elements and `C′`" instead of
  "obtained locally".
* **R10.** §7: label the factor 3–30 as a guess; add the measured inversion share at D_6 ω_6 whole pairs (40 %, R37 §5.1)
  and that `b` reaches 10.
* **R11.** §Predictions: say which tests are verifiable from git (D_5 ω_5, P37.3) and which rest on the logs' internal
  hash headers (D_5 ω_1, sl_6 ω_2, sl_6 ω_3; prediction and outcomes first committed together in `1b93cae`).
* **R12.** §0: mark the "Gysin push-forward / generalised orbit" sentence as post hoc; in Observation 37.5 say that "no
  excursion ⇒ +1" and "one excursion ⇒ ±1" are proved *given the orbit rule* at the 2-path.
* **R14.** §5: correct the (C)-block exception sentence (R37 §6), report the (C) blocks without `D_0` in sl_6 ω_3 (416) and
  D_5 ω_5 (1218, 32 without inversion moves), and extend the reduction (a)–(c) of Conj. 31.3 to them; "2552 / 2724" → 2800
  of 2816.
* **R13.** `37_rule.py` docstring / §3: control (c2) is a second instance of (c1) (row negation), not a test of the Euler
  orientation; optionally add an explicit `Φ ≠ 0` check at inversion arrows.

## What I verified independently, what I could not check

**Verified with my own code** (scripts `checks/R37_*.py`, logs `checks/R37_logs/`, data `checks/R37_data/`):
the proofs of Lemmas 37.0, 37.1, 37.4, 37.6, Prop. 37.2, Cor. 37.3 and the permanent formula, by hand; Lemma 37.6 and the
coset machinery by brute force (`validate_*`); the rule = stored `R(T,V)` with signs at **every** whole pair of sl_4 ω_2,
D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3 (109 998 pairs) and at all 15 090 D_5 ω_5 pairs with `b ≥ 2` plus a random 2004, my coordinate
matrices equal to 37's stored ones pair by pair; with **parameters kept** at every pair of sl_4 ω_2, D_4 ω_1, sl_5 ω_2
and 1000 of D_5 ω_1 against klrw products with parameters; the operator identity at the element level (klrw) on 2228
sampled 2-paths of six cases (§2.2/§2.2′); P37.3 on 400 complement pairs with my own Rule SHORT and the stored idempotents; 35's cached
idempotents = stored ones at the 112 complement types met; all counts of §7 and the type-order assumption; the share of
inversion pairs at D_6 ω_6; the D_6 ω_6 shape-count side check; the blindness records (git, file times, log headers,
the 300-pair profile).

**Confirmed with the author's data only / not checked:** the remaining 22 236 complement pairs of P37.3; Observation 37.5
(orbit rule, excursion signs), the generalised orbit rule, the square statistics (13 780 commuting squares) and the
(C)/(F) pattern statistics of §5 — computed claims, not re-derived; R31's stored relation spaces themselves (refereed in
R31) and R26b's products (refereed in R26b) are the ground truth of my comparisons; the literature behind positivity (30).
Only sampled: the ≈ 96 500 D_5 ω_5 whole pairs with `b ≤ 1` (1740 of them in my random sample; these are the
certificate-free pairs); parameters kept only in sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (all) and D_5 ω_1 (1000 pairs). Not checked
at all: D_5 ω_5 complement pairs (no arrow table; 37 did not run them either); a full D_6 ω_6 shape count (the 20 000
sample took 24 s; `R37_shape_d6.py --all` would take about 50 min).

**Rules.** I wrote only `proofs/R37_referee.md`, `proofs/checks/R37_*.py`, `R37_*.sh`, `R37_logs/`, `R37_data/` and
`SCRATCH/R37_parts/`; read-only git (`log`, `show --stat`, `show <commit>:<file>`, `diff --stat`). One job of mine at a
time, except light (< 0.6 GB, < 1 min) checks run while a light rule job was running (`R37_cost.py`, `R37_shape_d6.py`,
the first klrw tests). An attempt to start further klrw runs while a rule job was running was refused by the permission
system; I moved them into a sequential batch instead. I stopped my own batch shell `R37_batch2.sh` (pid 67905) so that its
last job would not overlap the next batch. **A slip of mine broke "one job at a time" for about two minutes
(14:28–14:30):** a nohup waiting loop for `R37_batch3.sh` that I wrongly believed dead was alive, and I started a second
one, so batch 3 ran twice in parallel (light jobs, < 0.5 GB each). Effects: the klrw logs of batch 3 contain two
identical runs (same seed, same results); the two parameter-kept rule runs were duplicated (records identical, removed,
summaries recomputed — §2.1′); the duplicated D_5 ω_5 `b ≥ 2` run was killed by me within seconds (its watchdog header
remains in `rule_D5_w5_b2.log`; only the surviving run wrote results). I killed only processes I had started. No file of
another front was edited. One change to this report (two sentence replacements in §0 and in the last section, at the end)
was made with a small Python string replacement instead of the Edit tool — the content change is only those two
sentences. At the coordinator's request the large data files were gzip-compressed (§Files).

## Files

* Report: `proofs/R37_referee.md`.
* Scripts (`proofs/checks/`): `R37_lib.py` (library: cosets, representatives, push–pulls by words, solve, comparisons),
  `R37_validate.py` (brute-force validation, Lemma 37.6, Lemma 37.0 inputs), `R37_rule.py` (the rule at whole pairs,
  parameters 1 or kept, controls), `R37_klrw.py` (element-level identity through klrw), `R37_compl.py` (complement pairs,
  own Rule SHORT), `R37_cost.py` (D_6 ω_6 counts, type order, inversion share), `R37_shape_d6.py` (D_6 ω_6 shape counts);
  batches `R37_batch_rule.sh`, `R37_batch2.sh`, `R37_batch3.sh`.
* Logs: `proofs/checks/R37_logs/` (`validate_*`, `rule_*`, `klrw_*`, `compl_A5_w3_400.log`, `cost.log`,
  `shape_d6_s20000.log`; all end with "# watchdog: exit 0" — except `cmpX.log`, `patterns.log` and the two
  `*_dedup_summary.log`, which are the direct output of seconds-long pure-Python / summary runs made without the
  watchdog). Data: `proofs/checks/R37_data/rule_<tag>.jsonl` (one record per pair: `X`, statuses,
  controls); the full runs `rule_{D5_w1,A5_w2,A5_w3}_all.jsonl.gz` and `rule_D5_w5_b2.jsonl.gz` are gzip-compressed
  (coordinator's request; the uncompressed `rule_A5_w3_all.jsonl`, 20.7 MB, had already been committed in a progress save
  and was replaced by the `.gz`). All my readers (`R37_lib.open_jsonl`) accept either form; regenerable with the
  commands in `R37_batch2.sh` / `R37_batch3.sh`.
* Scratch: `SCRATCH/R37_parts/` (batch outputs; `cost_v1_doublecount.log`, a first run of `R37_cost.py` whose "b=0" count
  was doubled by a label clash — superseded by `R37_logs/cost.log`).
