# 38 — Proofs of computed rules (front 38)

## RESUME NOTES (keep at the top; updated after every step)

### CURRENT STATE (`date`: 2026-12-03 15:16 PST) — HANDED BACK

* **15:16: front 38 finished and handed back. Nothing of mine is running.** All runs ended with "watchdog: exit 0" and
  are entered (§§1.4, 2, 3.1, 4.1, 5.1); §6 is the status. Not refereed. Summary: (a) basis theorem (no hypothesis) and
  identity-component injectivity under (HI) — unconditional when every colour occurs at most twice, (HI) verified at
  every whole class of twelve cases; (b) `Φ ≠ 0` for every move, word independence given `[q¹]C′ = 1`, `λ = 1` reduced
  to (P1)–(P3) (computed, not proved); (c) not proved, no counterexample; (d) criterion Prop. 38.9 (proved), tested
  332/332; (e) Lemma 38.10 / Cor. 38.11 (proved), tested on 15 140 squares.
* **14:52:** all of batch 3 done and entered except the last job, `38_cert_a.py A7_w4` — finished 15:15, entered.

* **14:21:** batch 2 finished (all "exit 0"); §§4.1, 5.1 filled. **Running (started 14:20):**
  `sh SCRATCH/38_parts/run_batch3.sh` — under the watchdog, one at a time: `38_test_b.py` on `sl_5 ω_2` (`--lower`),
  `D_5 ω_1` (inversion arrows), `sl_6 ω_3`, `D_5 ω_5` (150 inversion arrows each), then `38_cert_a.py` at three
  `D_6 ω_6` states and one `sl_8 ω_4` state (logs `checks/38_logs/test_b_*.log`, `cert_a_*.log`). Remaining: enter these
  in §§2.1–2.2, 1.4; final report.

* **14:10:** §3.1 filled (no (F5) counterexample in samples of `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`, `sl_7 ω_3`). Batch 2 now
  at `38_test_d.py A5_w3` (332 arrows, started 14:09), then `38_test_e.py` on four cases; batch 3 not started.

* **Started** 2026-12-03 12:44 PST (by `date`). Session restarted by the coordinator at about 13:15; resumed 13:17.
  Read: README_FOR_PROVERS, CONVENTIONS, STATUS rows 26, 30–35, 32 and R32 (all), 26 §§1, 4, 7.1, 35 §§1, 2, 5,
  31 §§0–1.2, `R32_lib.py`, 37 §2 (Prop. 37.2).
* **Proved and written (§1):** Lemma 38.0/38.1 (top term of any push–pull element, inversions allowed; `Φ_D ≠ 0`
  always); **Theorem 38.2** (basis `{e_1(R)g_T} ∪ {Ψ_D}` of `B_2(T,T)`, no hypothesis; also makes 37's `det N ≠ 0`
  automatic); Lemmas 38.A, 38.5, 38.6; **Theorem 38.4** (identity component injective on `B_2(T,T)` under (HI): every
  `δ = 2` self-coset has an involutive run-minimal `d`). (HI) holds at every `δ = 2` coset of all whole classes of the
  seven cases, `D_6 ω_1`, `sl_7 ω_3` (logs `checks/38_logs/hm_scan_*.log`); weaker (HR), (HC) fail in threshold cases.
* **§2 written (13:33):** Prop. 38.7 (`Φ_D ≠ 0` for every double coset, inversions allowed), Cor. 38.7′ (push–pull
  bases in the lowest degree: removes the `ncc = 0` hypotheses of 35 Thm 35.2(b), Prop. 35.4(b)), Prop. 38.8
  (independence of the reduced word given `[q¹]C′ = 1`), §2.2 (what "canonical arrow" and "`λ = 1`" mean; `λ = 1`
  reduced to (P1)–(P3), computed on `sl_4 ω_2`, `D_4 ω_1`, not proved).
* **13:38:** §1.4 complete: (HI) holds at **every whole class of all twelve cases** (incl. `D_6 ω_6`, `E_6 ω_1`,
  `sl_8 ω_4` in full); lemma tests pass with controls in seven cases. §3 (c: not proved; reformulation, failed mechanism,
  search running), §4 (d: Prop. 38.9 criterion, proved; test running), §5 (e: Lemma 38.10 + Cor. 38.11, proved; tested
  on three cases, four running) written.
* **Running (started 13:37):** `sh SCRATCH/38_parts/run_batch2.sh` — sequentially under the watchdog: (F5) searches
  `38_f5_search.py` on `D_6 ω_6` (900 states), `E_6 ω_1` (600), `sl_8 ω_4` (600), `sl_7 ω_3` (400) (logs
  `checks/38_logs/f5_search_*`), then `38_test_d.py A5_w3` (all eligible arrows, log `test_d_A5_w3_all.log`), then
  `38_test_e.py` on `sl_6 ω_2`, `D_5 ω_1`, `sl_6 ω_3`, `D_5 ω_5` (logs `test_e_*.log`). If killed: rerun the remaining
  lines of that script (deterministic, seeds fixed).
* **13:44:** §6 Status written; Remark 38.4″ ((HCyc), weaker than (HI)) and Cor. 38.4′ (P32.2 unconditional when every
  colour occurs at most twice) added; a route to (HI) for run-free states tested and found to need more (§1.3, end).
* **Still to do:** fill §§3.1, 4.1, 5.1 from the batch-2 logs; then run `SCRATCH/38_parts/run_batch3.sh` ((b) checks
  (B1)–(B5) on `sl_5 ω_2`, `D_5 ω_1` inversion arrows, samples of inversion arrows of `sl_6 ω_3`, `D_5 ω_5`; then
  the direct certificate `38_cert_a.py` at three `D_6 ω_6` and one `sl_8 ω_4` whole state where (HC) fails; logs
  `checks/38_logs/test_b_*.log`, `cert_a_*.log`) and enter them in §§1.4, 2; final report.
* **To resume:** check the last lines of the logs named in §1.4; rerun a killed job with the same command (the scripts
  are deterministic; seeds fixed).
* **Files of this front:** this file; scripts `checks/38_lib.py`, `38_hm_scan.py`, `38_test_a.py`, `38_test_b.py`,
  `38_test_d.py`, `38_test_e.py`, `38_f5_search.py`, `38_triangle.py`, `38_factor_check.py`, `38_cert_a.py`; logs
  `checks/38_logs/`; data `checks/38_data/` (empty);
  scratch `SCRATCH/38_parts/` with SCRATCH =
  `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`.
* **To resume:** read this block, then the section of the statement in progress.

## Statements (front 38)

(a) identity components suffice (P32.2 of 32); (b) the scalar of the push–pull arrow; (c) `[q¹]C′_{TU} ≤ 1`;
(d) the arrow rule at complement types (Rule SHORT of 35 §5); (e) the shape rule for commuting squares (Conjecture 31.3,
simplest shape).

## 0. Setting and conventions

As in 32 §3 and 35 §1 (README, CONVENTIONS, 01 Def. A.2). `κ ⊇ ℚ` a field, all parameters `r_c, t_{cc′}, u_k` non-zero
elements of `κ`. Products `ab` = first `a`, then `b`. `V = ⊕_s V_s`, `V_s = κ[y_p : p a black position of s]`, the
polynomial representation with the **right** action (faithful: 01 Thm A.5(v)). Positions are `0, …, n−1`.

* **Substitutions.** For a bijection `π` of the positions, `f^π(y) := f(y_{π(0)}, …, y_{π(n−1)})`; then
  `(f^π)^σ = f^{σ∘π}`. For a word `ψ_{i_1}⋯ψ_{i_L}` the relevant `π` is the bijection of the diagram (the strand at `p`
  ends at `π(p)`). This is the convention of the referee's library `checks/R32_lib.py` (validated against klrw, R32 §2.0),
  which every script of this front imports read-only.
* `W_{s,t}` := the colour-preserving bijections `s → t` (reds in order), `W_s := W_{s,s}`; `S_s ⊆ W_s` the run group
  (generated by the adjacent transpositions inside the runs of `s`; a standard parabolic subgroup of `S_n`).
* **Operators.** Every `a ∈ e_sAe_t` acts on `V_s` by `f ↦ f·a = Σ_{π ∈ W_{s,t}} c_π(a)·f^π` with `c_π(a) ∈ Frac(V_t)`
  (Lemma 38.0(a)); the `c_π` are unique (Dedekind's lemma: distinct `π` give distinct characters `f ↦ f^π` of `V_s`).
  On `M_s := V_s^{S_s}` (run-symmetric inputs) `f^π` depends only on the **class** `[π] := πS_s`, and the operator is
  `Σ_{[π]} c_{[π]} f^π` with `c_{[π]} = Σ_{π′ ∈ πS_s} c_{π′}`, again unique (32 §3). The **identity component** of
  `a ∈ g_sAg_s` is `Id(a) := c_{[e]}(a)` (32 §3, R32 §1).
* **Double cosets** `D = S_t d S_s ⊆ W_{s,t}`, `d` the run-minimal representative = the unique element of minimal length
  of `D` in `S_n` (26 Lemma 26.2); `δ(D) = deg ψ_d − N_s − N_t + 2N_d`. **Bruhat order** `≤` is that of `S_n`; for
  double cosets `D′ ≼ D :⟺ d′ ≤ d`. Standard facts used [lit, cited from memory, not re-read for this front]:
  (B1) *subword property*: if `i_1⋯i_L` is a reduced word of `w`, the product of any subword is `≤ w`
  (Björner–Brenti, *Combinatorics of Coxeter groups*, Thm 2.2.2 with the deletion property); (B2) every `x ∈ D` can be
  written `x = u·d·v` with `u ∈ S_t`, `v ∈ S_s` and `ℓ(x) = ℓ(u) + ℓ(d) + ℓ(v)` (the parabolic double-coset
  decomposition already used in 26 Lemma 26.2, Geck–Pfeiffer 2.1.7), hence `d ≤ x` by (B1).
* `ncc(d)` = the number of same-colour pairs inverted by `d`; pieces `K`, `f_t`, `e_K`, `w^t` (block reversal) as in 32 §2
  and 35 §1; `Φ_D := g_sψ_dψ_{w^t}g_t` the **push–pull element** of `D` (any reduced word of `d`, bubble sort for `w^t`);
  for `s = t` write `Ψ_D`. Idempotents `g_s` are products over the runs of factors `r_c^{−ℓ(w_0)}x^aψ_{w_0}` (26 §4,
  32 Lemma 32.A); for every state `f·g_s = f` on `M_s` and `V_s·g_s = M_s` (32 Lemma 32.A; 35 Lemma 35.1's proof notes
  that wholeness is not used).

## 1. Statement (a): `B_2(T,T)` and its identity components

### 1.1 Top terms of push–pull elements (inversions allowed)

**Lemma 38.0 [proved].** Let `s, t` be states and `i_1 ⋯ i_L` a word from `s` to `t`.
(a) The operator of `ψ_{i_1}⋯ψ_{i_L}` on `V_s` is a sum over the subsets `J` of the same-colour letters, the term of `J`
being `c_J·f^{π_J}` with `π_J ∈ W_{s,t}` the product of the letters not in `J`; every denominator of every `c_J` is a
product of linear forms `y_x − y_z` with `x, z` positions of `t` of the same colour.
(b) If the word is a reduced word of `d ∈ W_{s,t}`, then `π_J < d` (strictly, in Bruhat order) for `J ≠ ∅`, and the
coefficient of `f^d` is
  **`top(d) := Π_{p<q, d(p)>d(q)} τ_{pq}`**, with `τ_{pq} = r_c/(y_{d(p)} − y_{d(q)})` if `s_p = s_q = c` (black),
  `τ_{pq} = 1` if the crossing goes up in the colour order (`key(s_p) < key(s_q)`), and
  `τ_{pq} = Q_{s_q s_p}(y_{d(q)}, y_{d(p)})` (the bigon of the target pair, 01 Def. A.2) otherwise;
in particular it does not depend on the reduced word.
(c) If moreover `d` is the run-minimal representative of its double coset `D`, then `π_J ∉ D` for `J ≠ ∅`.
*Proof.* (a) 01 Def. A.2: a same-colour letter at positions `j, j+1` acts by `r_c(f − f^{(j\,j+1)})/(y_j − y_{j+1})`,
i.e. it has an identity term and a swap term; a different-colour letter (or black–red) acts by `f^{(j\,j+1)}` times `1`
or a bigon polynomial. Deleting a same-colour letter does not change the intermediate states (it swaps two equal
letters), so every subword is a word from `s` to `t` and `π_J ∈ W_{s,t}`. Composition substitutes the earlier
coefficients by the later substitutions (`(f^π)^σ = f^{σ∘π}`), which are colour-preserving bijections; so the form
`y_j − y_{j+1}` of a same-colour letter becomes `y_{σ(j)} − y_{σ(j+1)}` with `σ(j), σ(j+1)` positions of one colour in `t`.
(b) `π_J` is the product of a subword with `L − |J| < L = ℓ(d)` letters, so `ℓ(π_J) < ℓ(d)` and (B1) gives `π_J ≤ d`,
`π_J ≠ d`. The term `J = ∅` is the product of the swap coefficients of all letters, each transported by the later
substitutions: in a reduced word every inverted pair `p < q` crosses exactly once, with `p` on the left before the
crossing; the later letters send position `j` (now holding `q`) to `d(q)` and `j+1` (holding `p`) to `d(p)`. So the
same-colour letter `−r_c/(y_j − y_{j+1})` becomes `r_c/(y_{d(p)} − y_{d(q)})`, and the bigon `Q_{s_qs_p}(y_j, y_{j+1})`
becomes `Q_{s_qs_p}(y_{d(q)}, y_{d(p)})`. The product runs over the inverted pairs only, so it is word-independent.
(c) If `π_J ∈ D` then `d ≤ π_J` by (B2), contradicting (b). ∎
[computed: `top(d)` = the coefficient of `d` in the operator of the bubble-sort word at all 112 + 15 `δ = 2` cosets of
`D_4 ω_1`, `sl_4 ω_2` with all parameters kept (check (L2) of `checks/38_test_a.py`, logs
`checks/38_logs/test_a_{D4_w1,A3_w2}_params.log`); a first version of the script had the opposite sign for the
same-colour factor and failed this check at 15 of 16 cosets — the sign written above is the one that passed.]

**Lemma 38.1 (push–pull elements, any double coset) [proved].** Let `s, t` be states, `D: s → t` a double coset with
run-minimal `d`. Then on `M_s`:
(a) the part of the operator of `Φ_D` supported on the classes inside `D` is
    `f ↦ r^{f_t} Σ_{v ∈ S_t/S_K} v(top(d)/e_K) · f^{v∘d}`;
    in particular **the coefficient of the class `[d]` is `r^{f_t}·top(d)/e_K ≠ 0`, and `Φ_D ≠ 0`**;
(b) every class occurring in the operator of `Φ_D` lies in a double coset `D′` with `D′ ≼ D`;
(c) `deg Φ_D = δ(D) + N_s − N_t` (35 Lemma 35.1(a) = 32 Lemma 32.2's computation, valid for any double coset).
*Proof.* For `f ∈ M_s`, `f·g_s = f`. By Lemma 38.0, `f·ψ_d = top(d)·f^d + Σ_{J≠∅} c_J f^{π_J}`, with every `π_J` in a
double coset `≺ D` (its minimal element is `≤ π_J < d`, by (B2), (B1)). The operators of `ψ_{w^t}` and `g_t` have all
their substitutions in `S_t` (their letters are same-colour crossings inside runs of `t`, and dots), and composing with
`u ∈ S_t` on the target side keeps the double coset (`[u∘π]` and `π` lie in the same `S_t × S_s` double coset). This
proves (b), and shows that the `D`-part of the operator is `(top(d)·f^d)·ψ_{w^t}·g_t`.
*Block symmetry.* Let `K` be a piece (strands of a source run `R` sent into a target run `R′`). Pieces are intervals in
`s` and in `t` (32 §2, after R32). If `q ∉ R` is inverted with some `p ∈ K`, it is inverted with every `p′ ∈ K`: say
`p < q`; `q ∉ R` and `R` is an interval, so `q > max R ≥ p′`; `d(q) < d(p)` and `d(q) ∉ R′` (if `d(q) ∈ R′`, then
`d^{−1}` increasing on `R′` would give `q < p`), so `d(q) < min R′ ≤ d(p′)` (the case `q < p` is symmetric); and two
strands of one piece are never inverted (`d` is increasing on `R`). So `top(d)` is a product over pieces `K` and strands
`q` (or pairs of pieces) of factors symmetric in `{y_{d(p)} : p ∈ K}`, i.e. symmetric in every **block** `d(K)`; `f^d`
is block-symmetric because `f` is symmetric in the source runs. — Lemma 32.C (Gysin formula, proved in 32 after R32)
applied run by run gives `(top(d)f^d)·ψ_{w^t} = r^{f_t}Σ_{v∈S_t/S_K} v(top(d)f^d/e_K)`, which is `S_t`-symmetric; a run
factor of `g_t` acts on rational functions by `F ↦ ∂_{w_0}(y^aF)` (32 Lemma 32.A), which is the identity on symmetric `F`
(`∂_{w_0}` is linear over symmetric rational functions and `∂_{w_0}(y^a) = 1`, 32 Lemma 32.A). This is (a); the classes
`[v∘d]`, `v ∈ S_t/S_K`, are pairwise distinct (`[v∘d] = [d]` iff `v ∈ dS_sd^{−1} ∩ S_t = S_K`, 32 Prop. 32.4(a)), so
the coefficient of `[d]` is the `v = 1` term. `top(d) ≠ 0` (non-zero parameters, `Q ≠ 0`), so by Dedekind's lemma
`Φ_D ≠ 0`. ∎
*Remark.* For `ncc(d) = 0` this is 32 Prop. 32.4(a) / 35 Lemma 35.1(b) (where the `D`-part is the whole operator). The
new point is that with same-colour inversions the lower subwords land in strictly lower double cosets, so the top part is
still computable and non-zero.
[computed, check (L1), (L2) of `checks/38_test_a.py`: support in double cosets `≼ D` and the coefficient of `[d]` at
every `δ = 2` self-coset of all whole types of `sl_4 ω_2`, `D_4 ω_1` (parameters kept) — see §1.4 for the other cases.]

### 1.2 A basis of `B_2(T,T)` (no hypothesis)

**Theorem 38.2 (basis) [proved].** Let `T` be a whole type with state `s` and idempotent `g_T` (32 (H1)). Then
    `{e_1(R)·g_T : R a run of s} ∪ {Ψ_D : D ≠ S_s a self double coset of s with δ(D) = 2}`
is a basis of `B_2(T,T) = (g_TAg_T)_2`, for any choice of the reduced words of the `d_D`.
*Proof.* Degrees: `e_1(R)` has degree 2; `deg Ψ_D = δ(D) = 2` (Lemma 38.1(c) with `s = t`). Independence: let
`p·g_T + Σ_D β_DΨ_D = 0` with `p ∈ span{e_1(R)}`, `β_D ∈ κ`. If some `β_D ≠ 0`, choose `D` maximal for `≼` among them.
The coefficient of the class `[d]` in the operator on `M_s`: `p·g_T` acts by multiplication by `p` (identity class only,
and `[d] ≠ [e]` as `D ≠ S_s`); `Ψ_{D′}` with `β_{D′} ≠ 0`, `D′ ≠ D` has no class in `D` (Lemma 38.1(b): its classes lie
in double cosets `≼ D′`, and `D ≼ D′` would contradict maximality); so the coefficient is
`β_D r^f top(d)/e_K ≠ 0` (Lemma 38.1(a)) — a contradiction. Hence all `β_D = 0`, and `p = 0` since `p·g_T` acts by
multiplication by `p` (faithfulness; the `e_1(R)` are linearly independent polynomials). The number of elements is
`#runs + #{δ = 2}` `= dim B_2(T,T)` (32 Lemma 32.0, proved). ∎
*Consequences.* (i) 32 Lemma 32.0 is upgraded from a dimension formula to a basis theorem (R32 Errors 5, R5 asked for
this): R32's computed basis certificate (R32 §1 (iii)) is now a theorem. (ii) The same triangularity shows, for whole
`T ≠ V`, that front 37's matrix `N = (c_{D′}(Ψ_D))_{D,D′ ∈ Δ_2}` (37 Prop. 37.2) is triangular for any linear extension of
`≼` with non-zero diagonal (Lemma 38.1(a), (b)): **`det N ≠ 0` always**, so 37 Prop. 37.2(a) holds without its
hypothesis and without (I2). (Stated here only as a corollary of Lemma 38.1; the statement and its use are 37's.)

### 1.3 The identity component is injective (under (HI))

**Lemma 38.A (separation of residue classes) [proved].** Let `M` be a commutative `κ`-algebra, `(A, 𝔫)` a commutative
local `κ`-algebra with `𝔫^N = 0` and residue field `k = A/𝔫`, and `χ_1, …, χ_m : M → A` homomorphisms of `κ`-algebras.
Group the indices by the residue characters `χ̄_i : M → k`. If `F_1, …, F_m ∈ A` satisfy `Σ_i F_iχ_i(f) = 0` for all
`f ∈ M`, then for every group `G` there are units `ν_i ∈ A^×` (`i ∈ G`) with **one common residue** `ν̄_G ≠ 0` such that
`Σ_{i∈G} F_iν_iχ_i(f) = 0` for all `f ∈ M`.
*Proof.* The distinct residue characters are distinct `κ`-linear maps `M → k`; `κ` is infinite, so some `a ∈ M` has
pairwise distinct values `χ̄_G(a)` on the groups (avoid finitely many proper subspaces `ker(χ̄_G − χ̄_{G′})`). Choose
lifts `λ_{G′} ∈ A` of `χ̄_{G′}(a)` and put `P(T) = Π_{G′ ≠ G}(T − λ_{G′})^N ∈ A[T]`, `P = Σ_k p_kT^k`. Then
`Σ_i F_iP(χ_i(a))χ_i(f) = Σ_k p_k Σ_i F_iχ_i(a^kf) = 0`. For `i ∈ G′ ≠ G`, `χ_i(a) − λ_{G′} ∈ 𝔫`, so `P(χ_i(a)) = 0`;
for `i ∈ G`, `ν_i := P(χ_i(a))` has residue `Π_{G′≠G}(χ̄_G(a) − χ̄_{G′}(a))^N ≠ 0`, the same for all `i ∈ G`. ∎

**Lemma 38.5 (simple poles) [proved].** Let `O = Σ_{π ∈ W_{s,t}} c_π f^π` be an operator `V_s → Frac(V_t)` whose
coefficients have denominators that are products of same-colour forms `y_x − y_z`, and suppose `O(V_s) ⊆ V_t`. Let
`a ≠ b` be positions of one colour of `t`, `H = {y_a = y_b}`, `α = y_a − y_b`, `τ = (a\,b)`. Then every `c_π` has at most a
simple pole along `H`, and `Res_H c_π + Res_H c_{τ∘π} = 0` (`Res_H c := (αc)|_H`). Consequently
`Δ_c(t)·c_π ∈ V_t`, `Δ_c(t) := Π_{x<z, same colour in t}(y_x − y_z)`. In particular this holds for the operator of every
element of `e_sAe_t` (Lemma 38.0(a)).
*Proof.* Let `𝒪_H` be the local ring of `V_t` at the prime `(α)` (a discrete valuation ring with residue field
`K(H) = Frac(V_t/α)`), `m := max_π ord_H(c_π)` the largest pole order. Suppose `m ≥ 2`. Put `F_π := α^m c_π ∈ 𝒪_H` and
`A := 𝒪_H/(α²)`, `χ_π(f) := f^π mod α²` (`f ∈ V_s`). Then `Σ_π F_πχ_π(f) = α^m O(f) ≡ 0` in `A`. The residue characters
`f ↦ f^π|_H` and `f ↦ f^{π′}|_H` agree iff `π′ ∈ {π, τ∘π}` (apply them to the coordinate functions: `y_{π(i)}|_H =
y_{π′(i)}|_H` for all `i` iff `π′(i) = π(i)` or `{π(i), π′(i)} = {a, b}`). By Lemma 38.A,
`F_πν f^π + F_{τπ}ν′ f^{τπ} ≡ 0 (mod α²)` for all `f`, with `ν̄ = ν̄′ ≠ 0`. Take `f = 1`: `F_πν + F_{τπ}ν′ ≡ 0 (mod α²)`.
Take `f` with `f^π = α` (`f = y_{π^{−1}(a)} − y_{π^{−1}(b)}`); then `f^{τπ} = (f^π)^τ = −α`, so
`(F_πν − F_{τπ}ν′)α ≡ 0 (mod α²)`, i.e. `F_πν − F_{τπ}ν′ ∈ α𝒪_H`. Reducing both mod `α`: `F̄_π + F̄_{τπ} = 0` and
`F̄_π − F̄_{τπ} = 0`, so `F̄_π = F̄_{τπ} = 0` — every `c_π` has pole order `< m` along `H`, contradicting the choice of `m`.
So `m ≤ 1`; then `f = 1` and `A = 𝒪_H/(α)` give `F̄_π + F̄_{τπ} = 0`, the residue relation. Each `c_π` thus has a
denominator dividing `Δ_c(t)` (its factors are same-colour forms, each at most once). ∎

**Lemma 38.6 (the sign character near a diagonal) [proved].** Let `O = Σ_{π ∈ W_s} c_π f^π : V_s → V_s` with
`Δ_c(s)c_π ∈ V_s` for all `π` (Lemma 38.5). Let `𝒞` be a family of pairwise disjoint sets of positions, each of one
colour; `Λ := {y : y constant on every C ∈ 𝒞}`; `W_Λ := Π_{C∈𝒞} Sym(C) ⊆ W_s`; `N := Σ_C C(|C|,2)`;
`Δ_Λ := Π_C Π_{x<z ∈ C}(y_x − y_z)`; and for `h` with `Δ_c(s)h ∈ V_s` put `ρ_Λ(h) := (Δ_Λh)|_Λ` (well defined: the
factors of `Δ_c(s)` that vanish on `Λ` are exactly those of `Δ_Λ`). Then
    **`ρ_Λ(c_v) = sgn(v)·ρ_Λ(c_e)` for every `v ∈ W_Λ`.**
*Proof.* Let `𝒪_Λ` be the local ring of `V_s` at the prime `𝔭` of `Λ` (generated by the differences `y_x − y_z`,
`x, z ∈ C ∈ 𝒞`; a regular local ring, `gr_𝔪𝒪_Λ = K(Λ)[normal coordinates]`, `𝔪 = 𝔭𝒪_Λ`). `F_π := Δ_Λc_π ∈ 𝒪_Λ`, and
`Σ_π F_πf^π = Δ_ΛO(f) ∈ 𝔪^N`. Apply Lemma 38.A with `A = 𝒪_Λ/𝔪^N`, `χ_π(f) = f^π mod 𝔪^N`: the residue characters
`f ↦ f^π|_Λ` of `π, π′` agree iff `π′π^{−1}` maps every block (the sets `C` and the remaining single positions) into
itself, i.e. iff `π′ ∈ W_Λπ` (same coordinate argument as above). For the group `W_Λ = W_Λe`: `Σ_{v∈W_Λ} G_vf^v ∈ 𝔪^N`
for all `f`, with `G_v = F_vν_v`, `Ḡ_v = ν̄F̄_v`, `ν̄ ≠ 0`. Let `h_Λ` be the `κ`-span of the differences inside the blocks
(the reflection representation of `W_Λ`, a direct sum of the standard representations of the `Sym(C)`). For
`f ∈ Sym^k(h_Λ)`, `k < N`, every `f^v` (`v ∈ W_Λ`) lies in `𝔪^k`, and in `𝔪^k/𝔪^{k+1} = K(Λ) ⊗ Sym^k(h_Λ)` the relation
reads `Σ_v Ḡ_v·(v·f) = 0` (`W_Λ` fixes `Λ` pointwise, so it acts trivially on `K(Λ)` and by permutation of the
differences on `gr`). So `a := Σ_v Ḡ_v v ∈ K(Λ)[W_Λ]` annihilates `K(Λ) ⊗ Sym^k(h_Λ)` for all `k < N`. The coinvariant
algebra of `W_Λ` on `h_Λ` is the regular representation (Chevalley), graded in degrees `0, …, N`, with one-dimensional
top degree spanned by `Δ_Λ`, on which `W_Λ` acts by `sgn`; hence every irreducible `ρ ≠ sgn` occurs in some degree
`k < N`, and (characteristic 0) as a summand of `Sym^k(h_Λ)`. Irreducible representations of products of symmetric
groups are absolutely irreducible over `ℚ`, so `K(Λ)[W_Λ] ≅ Π_ρ End(ρ ⊗ K(Λ))` and `a` lies in the factor of `sgn`:
`Ḡ_v = λ·sgn(v)`. Dividing by `ν̄`: `F̄_v = sgn(v)F̄_e`. ∎
(Only the case "`𝒞` = disjoint pairs" is used below; then `W_Λ ≅ (ℤ/2)^k` and the lemma can also be read off from
Lemma 38.5 applied pair by pair along transversal hyperplanes; the general form is kept because it also covers the
reversal of three strands without passing to 2-cycles.)

**Hypothesis (HI) at a whole state `s`.** For every self double coset `D` of `s` with `δ(D) = 2`, the run-minimal `d` is
an **involution**.
*Remark 38.3 [proved].* If `d ∈ W_s` is an involution and run-minimal, its 2-cycles `(p\,q)` (`p < q`) are same-colour
pairs inverted by `d` (`d(p) = q > p = d(q)`), with `p, q` in different runs of `s` (inverted pairs of a run-minimal
element lie in different source runs and in different target runs). — (HI) is strictly weaker than the condition (HR)
of this front's first version (about 13:05–13:15 by the clock; the CURRENT STATE block then carried a wrong time stamp
"13:40"): every component of the same-colour inversion graph is a clique; then `d` is the
product of the reversals of the components, an involution), and (HR) fails in `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (§1.4)
while (HI) does not, in every case scanned.

**Theorem 38.4 (identity components suffice) [proved under (HI)].** Let `T` be a whole type with whole state `s` and
idempotent `g_T` (32 (H1)), and assume (HI) at `s`. Then `Id: B_2(T,T) → Frac(V_s)` is injective. Consequently 32's
P32.2 holds at `T`: for a whole type with whole neighbours (and `[q¹]C′_{TU} = 1`, `Φ_{TU} ≠ 0` at its arrows),
`D(T) = {μ : Σ_U μ_Uλ_{TU}λ_{UT}Id(Φ_{TU}Φ_{UT}) = 0}`.
*Proof.* Let `b ∈ B_2(T,T)` with `Id(b) = 0`. By Theorem 38.2, `b = p·g_T + Σ_Dβ_DΨ_D`. Suppose some `β_D ≠ 0`; choose
`D` maximal for `≼` among them, `d` its run-minimal representative, an involution by (HI): `d = τ_1⋯τ_k`, `τ_i = (p_i\,q_i)`
disjoint same-colour transpositions, `k ≥ 1` (`D ≠ S_s`), with `p_i, q_i` in different runs (Remark 38.3).
*Operators.* Let `O = Σ_{π∈W_s} c′_π f^π` be the operator of `b` on all of `V_s`, and `Σ_{[π]} c_{[π]} f^π` its
operator on `M_s`. Since `b = g_Tb`, `f·b = (f·g_T)·b` with `f·g_T ∈ M_s`, and `f·g_T = Σ_{u∈S_s}γ_u f^u`
(the operator of `g_T`, substitutions in `S_s`), so `O(f) = Σ_{[σ]}c_{[σ]}(Σ_uγ_uf^u)^σ = Σ_σΣ_u c_{[σ]}γ_u^σ f^{σ∘u}`
(`σ` running over fixed representatives of the classes); by uniqueness, **`c′_{σ∘u} = c_{[σ]}·γ_u^σ`**. In particular
`c′_e = Id(b)·γ_e = 0` and `c′_d = c_{[d]}·γ_e^d`, where `γ_e = Π_{runs}y^{a_R}/Δ_R` is the identity coefficient of the
operator of `g_T` (`Δ_R = Π_{x<z∈R}(y_x − y_z)`; the run factor acts by `F ↦ ∂_{w_0}(y^aF) = Σ_{u∈S_R}u(y^aF/Δ_R)`,
the classical identity of 32 Lemma 32.C's proof, whose `u = e` term is `y^aF/Δ_R`). [computed, check (L2′) of
`38_test_a.py`: `c′_d = c_{[d]}γ_e^d` and `c′_e = c_{[e]}γ_e` at every `δ = 2` coset tested, §1.4.] By maximality of `D`, `c_{[d]} = β_D·r^f top(d)/e_K` (as in the proof of
Theorem 38.2: only `Ψ_D` contributes to the class `[d]`).
*The diagonal.* Take `𝒞 = {{p_1,q_1}, …, {p_k,q_k}}` in Lemma 38.6 (`O` satisfies its hypothesis by Lemma 38.5), so
`Λ = ∩_i{y_{p_i} = y_{q_i}}`, `W_Λ = ⟨τ_1, …, τ_k⟩ ∋ d`, `Δ_Λ = Π_i(y_{p_i} − y_{q_i})`. Lemma 38.6:
`ρ_Λ(c′_d) = sgn(d)ρ_Λ(c′_e) = 0`. On the other hand `Δ_Λc′_d = β_D r^f Δ_Λ top(d) γ_e^d/e_K`, and we count the linear
forms vanishing on `Λ` (the forms `±(y_{p_i} − y_{q_i})`; `Λ` identifies only the pairs `{p_i,q_i}`): in `top(d)` the pair
`(p_i,q_i)` contributes `r/(y_{d(p_i)} − y_{d(q_i)}) = r/(y_{q_i} − y_{p_i})` — exactly once, since another inverted pair
`(x,z)` gives `y_{d(x)} − y_{d(z)}`, which vanishes on `Λ` only if `{d(x),d(z)} = {p_i,q_i}`, i.e. `{x,z} = {p_i,q_i}`
(`d` an involution); the bigon factors of `top(d)` involve variables of two different colours, which `Λ` never
identifies, so they do not vanish on `Λ`; `e_K` and `Δ_R^d` (in `γ_e^d`) are products of `y_x − y_z` with `x, z`, resp.
`d^{−1}(x), d^{−1}(z)`, in one run — never a pair `{p_i,q_i}` (different runs); the monomial `(y^{a})^d` and the
parameters do not vanish. Hence `Δ_Λc′_d` is regular on `Λ` with restriction
`±β_D·(a monomial in the r_c)·(bigons·(y^a)^d/(e_K·Δ_s^d))|_Λ`, non-zero since `β_D ≠ 0`. This contradicts `ρ_Λ(c′_d) = 0`. So all `β_D = 0`, and then `0 = Id(b) = p`, `b = 0`. ∎
*What the proof uses, with status:* 01 Def. A.2 and faithfulness (01 Thm A.5, refereed); 32 Lemmas 32.0 (proved,
refereed), 32.A, 32.C (proved, refereed; 32.C's orientation closed after R32); 26 Lemma 26.2 (proved, refereed); (B1),
(B2) [lit, standard]; Chevalley's theorem on coinvariants and the absolute irreducibility of the representations of
symmetric groups [lit, standard]. **No positivity, no (F5), no KLRW product.** (The consequence for `D(T)` uses in
addition what 32's Rule 32.8 uses: `[q¹]C′_{TU} = 1` and `Φ_{TU} ≠ 0`; the latter is now proved for every move, §2.)
*Remark 38.4″ (a weaker hypothesis) [proved].* The proof works verbatim with `𝒞` := the set of **cycles** of `d` (as a
permutation of positions; each cycle lies in one colour, and `d ∈ W_Λ` always): the denominator forms of `c′_d` that
vanish on `Λ` are those of the strand pairs `{x, z}` inside one cycle that are inverted by `d` (from `top(d)`), lie in one
target run (from `e_K`) or lie in one source run (from `Δ_s^d`) — each pair in at most one of these classes — so
`ρ_Λ(c′_d) ≠ 0` iff **(HCyc)** every pair of strands in one cycle of `d` is inverted by `d`, or lies in one source run,
or lies in one target run. Theorem 38.4 holds under (HCyc) for all `δ = 2` cosets. For an involution every cycle is a
single inverted pair, so (HI) ⇒ (HCyc). (A cycle of length `≥ 3` always has a non-inverted pair, since a permutation of
a cycle's strands with all pairs inverted is a reversal, an involution; so (HCyc) allows longer cycles only through
run-sharing pairs.) Since (HI) holds in every case scanned, (HCyc) was not scanned separately.

**Corollary 38.4′ (unconditional cases) [proved].** If every colour occurs at most twice among the black strands, then
every colour-preserving self-bijection induces on each colour a permutation of at most two strands, hence is an
involution; so (HI) holds at every whole state, and **P32.2 (identity components suffice) holds at every whole type** —
in particular for `sl_n ω_1`, `sl_n ω_2`, `D_n ω_1` and all of `D_4` (README_FOR_PROVERS, "New facts"), and so in five of the seven computed
cases (`sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`, `sl_6 ω_2`, `D_5 ω_1`) and in `D_6 ω_1`, with no computation. In the cases
with a colour three or more times (`sl_6 ω_3`, `D_5 ω_5`, `sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`) (HI) is a finite
combinatorial check, done in §1.4.
*Without (HI)* the argument breaks at the last step only: Lemma 38.6 always relates `c′_d` to `c′_e` when `d ∈ W_Λ`, but
for `Λ` = the diagonal of the components of the inversion graph `ρ_Λ(c′_d)` can vanish (a pair of strands in one
component that is neither inverted nor in one run leaves an uncancelled factor of `Δ_Λ`). No `δ = 2` coset without (HI)
has been found (§1.4), so there is no candidate counterexample to test.
*A route to (HI), not completed.* For a run-free whole state (`N_s = 0`, `S_s = 1`) one has `δ(D) = deg ψ_d`, and `deg ψ`
is additive on length-additive products (`Inv(w_1w_2) = Inv(w_2) ⊔ w_2^{−1}Inv(w_1)` with colours transported). If
`d = w_1w_2` with `w_1, w_2 ∈ W_s ∖ {e}` and `ℓ(d) = ℓ(w_1) + ℓ(w_2)`, wholeness gives `deg ψ_{w_i} ≥ 2` (positive and
even, 26 Lemma 26.4), so `δ(D) ≥ 4`. Hence (HI) for run-free states would follow from the purely Coxeter-theoretic claim
"every non-involution of `W_s` has a length-additive factorisation into two non-trivial colour-preserving factors"
(equivalently: some `w_2 ∈ W_s ∖ {e, d}` has `Inv(w_2) ⊆ Inv(d)`). It holds for the two 3-cycles of the colour-`c`
strands of `c x c y c` (factor `(2\,4)` resp. `(0\,2)`), but **it is false in general**: among 41 410 non-involutions of
`W_s` for 300 random words of length 4–9 in three colours, 26 have no such factorisation, e.g. `s = 1 3 2 3 1 3 2 1`,
`d = (0,3,6,5,7,1,2,4)` (a 3-cycle on the colour-3 strands interleaved with a swap in each of the colours 1, 2)
[computed, `checks/38_factor_check.py`, log `checks/38_logs/factor_check_300_9.log`]. So the route would also have to use
the weights (which letters are adjacent, the minuscule content), and with runs the terms `−2(N_s − N_d)` are not
additive either. Not pursued further.

### 1.4 Computations for (a) (filled in as the runs finish)

* **(HI), (HC), (HR) at all `δ = 2` self-cosets** [computed, pure combinatorics, `checks/38_hm_scan.py`; one state per
  whole isomorphism class from `26_data/iso_CASE.json.gz` (logs `checks/38_logs/hm_scan_CASE.log` for the eight smaller
  cases, `…_all.log` for the four larger ones, each ending "watchdog: exit 0" where run under the watchdog), and, for
  the seven cases, also at the **stored** whole states of the part files that 32/R32/35 use (`--stored`, logs
  `hm_scan_CASE_stored.log`; same counts, (HI) everywhere)]:

| case | whole classes | `δ = 2` cosets | (HI) involution | (HC) | (HR) clique components | (HM) matching |
|---|---|---|---|---|---|---|
| `sl_4 ω_2` | 34 | 15 | all | all | all | all |
| `D_4 ω_1` | 124 | 112 | all | all | all | all |
| `sl_5 ω_2` | 143 | 134 | all | all | all | all |
| `sl_6 ω_2` | 561 | 788 | all | all | all | all |
| `D_5 ω_1` | 449 | 601 | all | all | all | all |
| `sl_6 ω_3` | 1003 | 2317 | all | all | all | 1964 |
| `D_5 ω_5` | 1554 | 4065 | all | all | all | 3596 |
| `D_6 ω_1` | 1624 | 2845 | all | all | all | all |
| `sl_7 ω_3` | 6636 | 24 241 | all | all | all | 19 607 |
| `D_6 ω_6` | 22 764 | 117 218 | **all** | 116 573 | 112 122 | 92 215 |
| `E_6 ω_1` | 40 051 | 202 884 | **all** | 202 059 | 194 666 | 164 062 |
| `sl_8 ω_4` | 64 598 | 410 419 | **all** | 399 183 | 388 527 | 285 375 |

  The `δ = 2` counts of the seven cases equal R32's (`R32_logs/cosets*.log`: 15, 112, 134, 601, 788, 2317, 4065) — a
  check of the enumeration. So **(HI) holds at every whole class of all twelve cases**, and Theorem 38.4 proves P32.2 at
  every whole type of them (at the scanned state; for the seven cases at the stored states). (HR) and (HC), the
  hypotheses of my first two versions, fail in the three threshold cases (examples in the logs: in `D_6 ω_6`, the
  colour-4 strands at positions 3, 6, 11, 14 of `1 2 2 4 3 5 4 6 6 W6 W6 4 5 6 4 3 3` form one component with five of six
  pairs inverted: `d` is the transposition of the outer two, `4231` on these strands — an involution, not a reversal).
  Superseded scan logs (before (HC), (HI) were added; runs killed by the session restart) are kept with suffixes
  `_v1_without_HC`, `_v2_without_HI`, `_v1_killed_by_session_restart`.
* **Lemma tests** (`checks/38_test_a.py`, logs `checks/38_logs/test_a_*.log`): (L1) support of `Ψ_D` in double cosets
  `≼ D`; (L2) coefficient of `[d]`; (L2′) `c′_d = c_{[d]}γ_e^d`, `c′_e = c_{[e]}γ_e`; (L3) denominators on `V_s` divide
  `Δ_c`; (L4) `ρ_Λ(c′_v) = sgn(v)ρ_Λ(c′_e)` on `W_Λ` (2-cycles of `d`) and `ρ_Λ(c′_d) ≠ 0`; controls (n1) the `D`-part
  alone violates (L4), (n2) the trivial character instead of `sgn` violates (L4). **All checks pass and both controls
  are detected at every coset tested:** `sl_4 ω_2` (all, parameters kept) 15; `D_4 ω_1` (all, parameters kept) 112;
  `sl_5 ω_2` (all) 134; `D_5 ω_1` (120 random whole types) 157; `sl_6 ω_2` (120) 159; `sl_6 ω_3` (150) 392; `D_5 ω_5`
  (150) 416 `δ = 2` cosets (parameters 1 except where said; seeds 38; all under the watchdog, "exit 0", except the
  `D_4 ω_1` run, 22 s, run directly). In the triple-colour samples the cosets include runs of length 2 and 3 and
  2-cycles between a run and a singleton.
* **Direct certificate in a threshold case** (`checks/38_cert_a.py`, log `checks/38_logs/cert_a_D6_w6.log`, 1473 s,
  exit 0; parameters 1; R32's certificate: rank of the identity components of the basis of Theorem 38.2 at random
  integer points `= #runs + #{δ = 2}`): at the three `D_6 ω_6` whole states `1 2 2 4 3 5 4 6 6 W6 W6 4 5 6 4 3 3`,
  `1 2 2 3 3 4 5 5 4 6 6 W6 W6 4 3 6 4`, `1 2 2 3 3 4 5 6 W6 W6 4 6 6 4 3 5 4` — chosen because (HC) and (HR) fail there —
  `dim B_2 = 41, 26, 41` (12 / 11 / 12 runs, 29 / 15 / 29 cosets of `δ = 2`, all involutions) and `rank(Id) = 41, 26, 41`:
  the identity component is injective on `B_2(T,T)`, as Theorem 38.4 predicts. Likewise at the `sl_8 ω_4` whole state
  `1 2 2 3 3 4 5 5 4 W4 6 6 5 4 W4 3 4 7` ((HC) fails there): `dim B_2 = 27`, `rank(Id) = 27` (log
  `checks/38_logs/cert_a_A7_w4.log`, 1481 s, exit 0).

## 2. Statement (b): the push–pull arrow

### 2.1 Non-vanishing for every move, independence of the reduced word

**Proposition 38.7 (`Φ ≠ 0`) [proved].** For all states `s, t` (whole or not) and every double coset `D: s → t`, the
push–pull element `Φ_D = g_sψ_dψ_{w^t}g_t` is non-zero, **with or without same-colour inversions**; its operator on
`M_s` has the coefficient `r^{f_t}top(d)/e_K` at the class `[d]`. In particular, for whole `T, U` joined by an arrow,
`Φ_{TU} ≠ 0`, and if `[q¹]C′_{TU} = 1` then `α_{TU} = λ_{TU}Φ_{TU}` with `λ_{TU} ≠ 0`.
*Proof.* Lemma 38.1(a); the last sentence as in 32 Prop. 32.4(b) (`Φ_{TU}` has the arrow degree by 32 Lemma 32.2 and
`dim Hom¹(P′_T, P′_U) = [q¹]C′_{TU}`). ∎
This removes the computed hypothesis "`Φ_{TU} ≠ 0` at inversion arrows" from 32 Rule 32.8 and from the certificate of
32 §4 (R32 §1, §4), and the hypothesis (H3) from 35 Theorem 35.2 (there used "only to know `Φ ≠ 0` without computing
it", 35 Remark (3)). [Checked: (B1) of `checks/38_test_b.py` — the coefficient of `[d]` equals `r^{f_U}top(d)/e_K` at all
180 arrows of `sl_4 ω_2` with parameters kept and at all 948 arrows of `D_4 ω_1` (924 inversion-free, 24 with
inversions), logs `checks/38_logs/test_b_A3_w2_params_lower.log`, `test_b_D4_w1_lower.log`.]

**Corollary 38.7′ (push–pull bases in the lowest degree) [proved].** Let `x, y` be states and `k` an integer such that no
double coset `x → y` has `δ < k`. Then `{Φ_D : δ(D) = k}` is a basis of `Hom(P′_x, P′_y)_k`.
*Proof.* Independence: the triangularity argument of Theorem 38.2 (a `≼`-maximal `D` with non-zero coefficient is
detected at the class `[d]`, Lemma 38.1(a), (b)). Dimension: `dim Hom(P′_x,P′_y)_k = Σ_D [q^{k−δ(D)}]H_D = #{δ(D) = k}`
(26 Lemma 26.2, `H_D ∈ 1 + q²ℕ[[q²]]`, all `δ ≥ k`). ∎
So 35 Theorem 35.2(b) (`k = 0`) and 35 Prop. 35.4(b) (`k = 1`) hold **without** their hypothesis `ncc = 0`, and the
basis there may be used with inversion cosets. (Their remaining hypotheses — the decomposition (H1) and positivity for
"no `δ < k`" — are unchanged.)

**Proposition 38.8 (independence of the reduced word) [proved, given `[q¹]C′_{TU} = 1`].** Let `T ≠ U` be whole types
with `[q¹]C′_{TU} = 1`, `D` the `δ = 1` coset, `d` its run-minimal representative. For any two reduced words of `d` (and
of `w^U`), the two elements `Φ_{TU}` coincide.
*Proof.* Both lie in `Hom¹(P′_T, P′_U)`, which is one-dimensional, so `Φ′ = μΦ`; both are non-zero with the same
coefficient `r^{f_U}top(d)/e_K` at `[d]` (Lemma 38.1(a) holds for every reduced word, and `top(d)` does not depend on the
word, Lemma 38.0(b)); so `μ = 1`. For `w^U` the operator is `r^{ℓ}∂_{w^U}` (32, after R32). ∎
*Without* `[q¹]C′_{TU} = 1`: the difference `Φ′ − Φ` lies in `Hom¹`, has zero `D`-part and is supported in double cosets
`≺ D`; when another `δ = 1` coset lies below `D` it could be a non-zero multiple of that coset's push–pull element. No
such example is known; in the seven cases `[q¹]C′ ≤ 1` (computed), so the proposition covers them.
[Checked: (B2) of `38_test_b.py` — a second reduced word (strands inserted from the right, `R32_lib.other_reduced_word`)
gives the same `Φ` at 48 + 333 inversion-free and 16 inversion arrows of `sl_4 ω_2`, `D_4 ω_1` where the two words
differ; R32 §2.1 had 192 inversion arrows.]

### 2.2 What "the canonical arrow" is, and what "`λ = 1`" means

*Definition in the code* (`checks/26_koszul.py`, `lazy_basis` and the fast mode; `26_koszul4.py` identical): for an arrow
pair `(T, U)` (`[q¹]C′_{TU} = 1`) and `m = 1 + o_T − o_U`, the klrw basis elements `x^β ψ_b` of `e_{s_T}Ae_{s_U}` of
degree `m` (dots on the left state, `ψ_b` klrw's canonical reduced word of a colour-preserving bijection `b`,
`26_koszul.canon_word`) are ordered by (number of crossings `ℓ(b)`, number of dots `|β|`, the string of the word, the dot
tuple); the canonical arrow is `α_{TU} := g_T x^βψ_b g_U` for the **first** of them whose sandwich is non-zero at
parameters 1. (R31 and 31 use exactly these arrows; 31 §0 "canonical arrows".) It is **not** normalised by a leading
coefficient: it is a sandwich of a basis element with coefficient 1.

*What is invariant.* `Hom¹(P′_T, P′_U)` is a line; `α_{TU}` and `Φ_{TU}` are two non-zero vectors in it
(Prop. 38.7), `α = λΦ`. The number `λ` depends on klrw's canonical words, on the order above and on the stored `g_T, g_U`;
it has no meaning independent of these conventions (as R32 §3 and 35 §5.1 say). Once the conventions are fixed it is a
definite number for each arrow — so "`λ = 1`" is **a real statement about the code's normal forms**, neither a
convention nor (as far as I can see) a consequence of leading terms alone. What *is* proved: `λ ≠ 0` for every arrow
(Prop. 38.7), and the formula
    **`λ_{TU} = c_{[d]}(α_{TU}) · e_K / (r^{f_U}·top(d))`**
(the class-`[d]` coefficient of the canonical arrow's operator on `M_{s_T}`, Lemma 38.1(a)), which reduces `λ` to one
coefficient.

*A reduction of `λ = 1` to three statements about the first basis element, all observed.* Let `x_0 := w^U∘d`, so
`ψ_dψ_{w^U}` is a reduced word of `x_0` (32 Lemma 32.2, after R32) and `ℓ(x_0) = ℓ(d) + f_U`. Then `λ = 1` follows from
 (P1) no basis element `x^βψ_b` of degree `m` with `ℓ(b) < ℓ(x_0)` has a non-zero sandwich;
 (P2) the first element of length `ℓ(x_0)` with a non-zero sandwich is `ψ_{canon(x_0)}` (no dots);
 (P3) `g_Tψ_{canon(x_0)}g_U = Φ_{TU}`, i.e. independence of the reduced word of `x_0` (Prop. 38.8 covers only the
      words of the form (word of `d`)(word of `w^U`)).
[computed, `38_test_b.py`: (P1) — check (B5), exhaustive over all bijections `b` with `ℓ(b) < ℓ(x_0)`, `deg ψ_b ≤ m`, and
all dot monomials of the right degree: no non-zero sandwich at all 180 arrows of `sl_4 ω_2` (parameters kept), all
948 of `D_4 ω_1` and all 1126 of `sl_5 ω_2` (16 with inversions; log `test_b_A4_w2_lower.log`, 105 s); (P3) — check
(B4): equality at all of them and at all 138 inversion arrows of `D_5 ω_1` (`test_b_D5_w1_inv.log`); `λ = 1` — check
(B3): at all of them (as R32); (B1), (B2) likewise at all of them (second reduced word different at 10 + 92 inversion
arrows of `sl_5 ω_2`, `D_5 ω_1`). Triple-colour samples, 150 random inversion arrows each (seed 38; logs
`test_b_A5_w3_inv150.log`, `test_b_D5_w5_inv150.log`): (B1), (B3) `λ = 1`, (B4) at 150 / 150 in `sl_6 ω_3` and in
`D_5 ω_5`; (B2) at the 131 resp. 125 arrows where the second reduced word differs. (B5) was not run there (exhaustive
search too large).] (P2) was
not checked separately (it follows from (P1) and (B3), (B4) where those hold, since `λ = 1` and (B4) give
`α = g_Tψ_{canon(x_0)}g_U`). I did not find proofs of (P1)–(P3). The obstacle in each: (P1) a basis braid `b` outside
`D` with fewer crossings can still have subwords in `D` (the sandwich is non-zero iff its `D`-part is, and the
`D`-part of `ψ_b` is a sum over subwords, which can cancel or not); (P3) different reduced words of `x_0` differ by braid
moves on triples `(c, c′, c)`, whose correction terms have permutations `x_0∘(p\,q)` that can lie above `d` in Bruhat
order, so their `D`-parts are not excluded by Lemma 38.0(c).

**Consequence for the resolution.** Only `λ ≠ 0` matters there (any non-zero vector of the line is an arrow); that is now
a theorem for every arrow between whole types, given `[q¹]C′_{TU} = 1`. `λ = 1` matters only for comparing Rule 32.8's
`D(T)` (in `Φ`-normalisation) with stored data and with Rule G (canonical normalisation): with `λ` unknown, `D(T)` is
determined up to `μ_U ↦ μ_U/(λ_{TU}λ_{UT})`, the freedom of rescaling the arrows (32 Rule 32.8).

## 3. Statement (c): `[q¹]C′_{TU} ≤ 1` ("at most one arrow", (F5) of 26 §7.1)

**Outcome: not proved; no counterexample found.** What is proved is the reformulation; the obvious combinatorial route
fails (below), and I know no source for the statement.

*Reformulation [proved].* For whole `T ≠ U` with states `s, t`: `[q¹]C′_{TU} = #{D: s → t : δ(D) = 1}` and no `D` has
`δ ≤ 0` (32 Lemma 32.1 after R32, using positivity, 30 Thm 30.1(d′)); by Cor. 38.7′ the push–pulls `Φ_D` of these
cosets are a **basis** of `Hom¹(P′_T, P′_U)` (no `ncc` hypothesis). For a complement end (35 Prop. 35.4(a)) the number of
`δ = 1` cosets between the states is `Σ_{V′,W′}[q¹]C′_{V′W′}` over the summands, so (F5) is a statement about the types,
not the states: e.g. in `D_5 ω_5`, 2177 of the 10 361 pairs `(s, t)` with `s` whole and `t` obtained by moving one
strand have two or more `δ = 1` cosets — and at every one of them `t` is not whole (`checks/38_f5_search.py`, log
`checks/38_logs/f5_search_D5_w5_s150.log`, 150 sampled whole classes). So "at most one arrow" depends on the wholeness of
**both** ends; any proof has to use it.

*Where it is known.* Computed: the seven cases (26 §7.1 (F5); R32 `scope.log` for whole types) and **`sl_7 ω_3`, all 7914
types including the 1278 complements** (`checks/26_logs/f4_A6_w3.log`, read-only: "max `[q^1]C′` 1", run of
2026-11-30, by 26's `26_f4.py`; not mentioned in 26 §7.1 or STATUS as far as I read). Not computed: `D_6 ω_6` (the
`26_f4.py` run was killed at 8 GB, `26_logs/f4_D6_w6.log`), `E_6 ω_1`, `sl_8 ω_4`.

*A failed mechanism (the smallest example of why the obvious argument fails).* The natural idea: two different cosets
`D_1 ≠ D_2: s → t` of `δ = 1` should produce a non-trivial self-coset of `t` (or `s`) among the products `d_2uD_1^{−1}`
(`u ∈ S_s`) with `δ ≤ δ(D_1) + δ(D_2) − 2 = 0`, contradicting wholeness ("triangle inequality for `δ`"). This is false:
in `D_5 ω_5`, among the 1154 single-strand pairs with two `δ = 1` cosets and `min δ ≥ 1` met from 60 sampled whole
states, the composites `d_2uD_1^{−1}` reach only `δ ≥ 2` at 465 pairs (`δ = 2`: 429, `δ = 4`: 36), although `t` is
non-whole at all of them — its non-wholeness comes from a self-coset unrelated to the two moves
(`checks/38_triangle.py`, log `checks/38_logs/triangle_D5_w5_60.log`). `δ` behaves like a codimension of orbits in
`F_s ×_E F_t`, and codimensions are not subadditive under composition of correspondences in the needed direction (the
fibre dimension enters with the wrong sign), which is consistent with this failure.
*Geometric reading, not used.* By Theorem 30.1 `C′_{TU} = (b_T, b_U)` for canonical basis elements, and `[q¹]` is the
dimension of `Ext¹` between the corresponding simple modules of the basic algebra when `B` is generated in degree 1 —
I know of no theorem bounding it by 1 (literature not searched beyond memory).
*Counterexample search* (single-strand moves from sampled whole classes of the threshold cases, where (F5) is not
known): see §3.1 when the runs have finished.

### 3.1 Counterexample search (filled in when the runs finish)

[computed, `checks/38_f5_search.py`: whole states `s` sampled from the whole classes (seed 38), every `t` obtained by
moving one black strand; a counterexample would be `t` whole, `min δ(s→t) ≥ 1`, two or more `δ = 1` cosets. The
control line counts the arrows found (`t` whole, exactly one `δ = 1` coset). Limitation: single-strand moves only.]

| case (log) | sampled whole classes | pairs `(s,t)` | `≥ 1` coset of `δ = 1` | `≥ 2` cosets (all with `t` non-whole or `min δ ≤ 0`) | arrows found (control) | counterexamples |
|---|---|---|---|---|---|---|
| `D_5 ω_5` (`f5_search_D5_w5_s150.log`, F5 known) | 150 | 10 361 | 4440 | 2177 | 1413 | 0 |
| `D_6 ω_6` (`f5_search_D6_w6_s900.log`, 818 s, exit 0) | 900 | 122 504 | 51 974 | 30 178 | 10 796 | **0** |
| `E_6 ω_1` (`f5_search_E6_w1_s600.log`, 443 s, exit 0) | 600 | 88 768 | 37 762 | 22 023 | 7098 | **0** |
| `sl_8 ω_4` (`f5_search_A7_w4_s600.log`, 623 s, exit 0) | 600 | 99 373 | 42 414 | 24 070 | 9479 | **0** |
| `sl_7 ω_3` (`f5_search_A6_w3_s400.log`, 29 s, exit 0; F5 known from 26_f4) | 400 | 40 015 | 17 136 | 8116 | 4988 | 0 |

So in the three threshold cases, where (F5) had not been computed, no counterexample among 2100 sampled whole classes
and their single-strand moves (27 373 arrows met); pairs with two or more `δ = 1` cosets are frequent (about one pair in
four) but always end at a non-whole state. This is evidence, not a proof; moves of several strands at once were not
searched.

## 4. Statement (d): the arrows at complement types (Rule SHORT of 35 §5)

Setting of 35 §§2, 5. `T` a type with a state `x` and an idempotent `g_T ∈ (g_xAg_x)_0` such that
    `g_x = g_T + Σ_{W∈S} ε_W`   (pairwise orthogonal degree-0 idempotents, `Aε_W⟨N_x⟩ ≅ P′_W`, `W ≠ T`),
— for a complement cut as in 35 Thm 35.2, `ε_W = a_Wb_W/λ_W` with `a_W = Φ_{x→t_W}`, `b_W = Φ_{t_W→x}` the `δ = 0`
push–pulls (whole `W`, state `t_W`); `S = ∅` and `g_T = g_x` for a whole type. Likewise `V` with state `y`,
`g_y = g_V + Σ_{W′∈S′}ε′_{W′}`. Assume `[q¹]C′_{VT} = 1` and that no double coset `y → x` has `δ ≤ 0` (35 Prop. 35.4(a),
from positivity). Let `D_1, …, D_m` be the `δ = 1` cosets `y → x`, `Z_{D} := g_VΦ_Dg_T = κ_Dα_{VT}` (35 Prop. 35.4(c)).

**Proposition 38.9 (which sandwiches vanish, and their ratios) [proved, given 35 Thm 35.2's decomposition and
positivity].** Let `F ⊆ Hom(P′_y, P′_x)_1` be the span of the maps that factor through one of the other summands:
    `F = Σ_{W∈S} Hom(P′_y,P′_x)_1·ε_W + Σ_{W′∈S′} ε′_{W′}·Hom(P′_y,P′_x)_1`.
(a) `φ ↦ g_Vφg_T` maps `Hom(P′_y, P′_x)_1` onto the line `Hom(P′_V, P′_T)_1` with kernel `F`; so `dim F = m − 1`.
(b) In the push–pull basis `{Φ_{D_i}}` (Cor. 38.7′; no `ncc` hypothesis) the vector `κ = (κ_{D_i})_i` spans the
    annihilator of `F`: if `F` is spanned by `f_1, …, f_{m−1}` with coordinates `P = (P_{ji})`
    (`f_j = Σ_i P_{ji}Φ_{D_i}`), then `κ` spans `ker P`. In particular **`Z_{D_i} = 0` iff the `i`-th coordinate of a
    generator of `ker P` vanishes**, and the non-zero `Z_D` are pairwise proportional with ratios `κ_D/κ_{D′}` read off
    `ker P`.
(c) For `T` a complement cut from `x` and `V` whole (`S′ = ∅`, `y` a whole state of `V`): `F = Σ_W κ·Φ_{y→t_W}b_W` over the
    summands `W ∈ S` adjacent to `V`, where `Φ_{y→t_W}` is the push–pull of the unique `δ = 1` coset `y → t_W`
    (given `[q¹]C′_{VW} ≤ 1`); so the rows of `P` are the coordinates of the **products of two push–pulls**
    `Φ_{y→t_W}Φ_{t_W→x}` — numbers computable from the states (class coefficients, Lemma 38.1, as in 37 §2), no KLRW
    product and no complement idempotent needed. The same with left and right exchanged for `T` whole, `V` a
    complement.
*Proof.* (a) `Hom(P′_y,P′_x) = ⊕_{V″,T″}Hom(P′_{V″},P′_{T″})` over the summands (`g_V, ε′` on the left, `g_T, ε` on
the right); `φ ↦ g_Vφg_T` is the projection to the `(V,T)` block, whose kernel is the sum of the other blocks, which is
`F` (each `φ = Σ e′φe` over the idempotents; the blocks other than `(V,T)` are `ε′_{W′}φ…` or `…φε_W`). The `(V,T)` block
in degree 1 is `[q¹]C′_{VT} = 1`-dimensional, and `dim Hom(P′_y,P′_x)_1 = m` (Cor. 38.7′). (b) `κ_D` is the value on `Φ_D`
of the linear form `φ ↦ (g_Vφg_T)/α_{VT}`, whose kernel is `F` by (a). (c) `Hom_1·ε_W = Hom_1·a_Wb_W` and
`φ ↦ φa_W` maps `Hom(P′_y,P′_x)_1` onto `Hom(P′_y, P′_{t_W})_1` (`(ψb_W)a_W = λ_Wψ`); for whole `V` the latter is
`[q¹]C′_{VW}`-dimensional, spanned by `Φ_{y→t_W}` when non-zero (Prop. 38.7), and right multiplication by `b_W` is
injective on it (`b_Wa_W = λ_Wg_{t_W}`, `λ_W ≠ 0`). ∎
*What this settles and what not.* (i) **"Every non-zero sandwich is a multiple of the same element"** is exactly the
one-dimensionality of `Hom(P′_V,P′_T)_1` (35 Prop. 35.4(c)) — nothing more is needed for proportionality. (ii)
**"± the same element"** is *not* a consequence of one-dimensionality: it says that `ker P` is spanned by a vector with
entries in `{0, ±1}`, and that the canonical arrow (klrw's first basis element, §2.2) is one of the `±Z_D`. The first is a
statement about the integers `P_{ji}` (Prop. 38.9 makes it checkable from the states); the second is a statement about
klrw's normal forms, like `λ = 1` in §2.2. (iii) **What determines the sign:** the relative signs are those of the kernel
vector of `P`, i.e. of the coordinates of the products `Φ_{y→t_W}Φ_{t_W→x}` in the push–pull basis; the overall sign is
fixed by the code's normalisation of `α`. (iv) **A criterion for `Z_D = 0`:** Prop. 38.9(b), in terms of `P`; the
special case "`P` monomial" — every product `Φ_{y→t_W}Φ_{t_W→x}` a non-zero multiple of a single `Φ_{D(W)}` — gives
the purely combinatorial rule **`Z_D = 0` iff `D = D(W)` for some adjacent summand `W`**, and then exactly one coset is
non-zero. When some product is a sum of two or more push–pulls (Mackey terms), several cosets are non-zero. A closed rule
for the coordinates of a product of two push–pulls is front 37's subject (its "Mackey sums", 37 §2); I did not derive
one. (v) **Rule SHORT** ("the shortest non-zero coset gives the canonical arrow with scalar 1") combines (iv) with a
statement about klrw's normal form of the same kind as (P1)–(P3) of §2.2; it is not proved here.
[computed: `checks/38_test_d.py` on `sl_6 ω_3` — first 12 sampled whole→complement arrows with ≥ 2 cosets: `ker P` is
one-dimensional and spanned by 35's stored `κ` at 12/12; `P` monomial at 8, with entries in `{0, ±1}` at all 12; full run
in §4.1.]

### 4.1 Computations for (d)

[computed, `checks/38_test_d.py A5_w3`, log `checks/38_logs/test_d_A5_w3_all.log` (635 s, exit 0); parameters 1; 35's
stored `κ` (`35_data/arrows_A5_w3_p1.json`, computed by 35 with its formula idempotents) read only to compare.] All
332 whole → complement arrows of `sl_6 ω_3` with at least two `δ = 1` cosets and whole, multiplicity-free source
summands (the scope of Prop. 38.9(c)): `m − n = 1` at all (35 Prop. 35.4(a)); the coordinates of the products are
constants (two points agree) at all; **`ker P` is one-dimensional and spanned by 35's `κ` at 332 / 332**. `P` is
monomial at 242 (entries `0, 1`), not monomial at 90 (entries `{−1,0,1}` at 82, `{−1,1}` at 4, `{1}` at 4); control —
one non-zero `κ` negated — detected at all 24 arrows with two or more non-zero `κ`. So at this scope the zero pattern
and the signs of the non-zero sandwiches are computed from the states alone (products of two push–pulls in the
polynomial representation), as Prop. 38.9 says. Not run: complement → whole arrows (the mirror case of (c)),
complement → complement arrows, `D_5 ω_5`, arrows whose source state has a complement summand.

## 5. Statement (e): squares of two moves on separated segments

**Lemma 38.10 (separated squares commute) [proved].** Let `s, u_1, u_2, v` be states and `0 < c < n` a cut with
    `s = A·B,  u_1 = A′·B,  u_2 = A·B′,  v = A′·B′`   (`A, A′` the first `c` letters),
such that no run of any of the four states contains both positions `c−1` and `c` (0-based). Let `a: A → A′`,
`b: B → B′` be run-minimal colour-preserving bijections (of the substates), and consider the four push–pull elements
    `Φ_{s→u_1} := Φ_{a⊔id_B}`, `Φ_{u_1→v} := Φ_{id_{A′}⊔b}`, `Φ_{s→u_2} := Φ_{id_A⊔b}`, `Φ_{u_2→v} := Φ_{a⊔id_{B′}}`.
Then **`Φ_{s→u_1}Φ_{u_1→v} = Φ_{s→u_2}Φ_{u_2→v} = Φ_{a⊔b} ≠ 0`.**
*Proof.* (1) *Factorisation.* `a ⊔ id_B` is run-minimal for `s → u_1` (runs do not straddle the cut, so the run
conditions are checked on each side), its block reversal `w^{u_1}` is `w^{A′}(a) ⊔ id` (every run of `B` receives one
block), and a reduced word of `a ⊔ id_B` is a reduced word of `a`, all of whose letters `ψ_i` have `i ≤ c − 1`
(1-based: they cross positions `≤ c`); similarly for `b` with letters `ψ_i`, `i ≥ c + 1`. The idempotents factor:
`g_s = g_A g_B` (product of run factors on each side; they commute). (2) *Commutation.* A generator supported in `A`
(letters `ψ_i`, `i ≤ c−1`, dots on strands at positions `< c`) commutes with one supported in `B` (letters `ψ_j`,
`j ≥ c+1`; dots at positions `≥ c`): far commutation `ψ_iψ_j = ψ_jψ_i` for `|i − j| ≥ 2`, and dots commute with each
other and with crossings of other strands (CONVENTIONS §3, 01 Def. A.1). Put `X := g_Aψ_aψ_{w^{A′}}g_{A′}` (an
`A`-word) and `Y := g_Bψ_bψ_{w^{B′}}g_{B′}` (a `B`-word), each read at whatever state the other side carries. Then
`Φ_{s→u_1} = g_Ag_B·ψ_aψ_{w^{A′}}·g_{A′}g_B = X·g_B`, `Φ_{u_1→v} = g_{A′}·Y`, so
`Φ_{s→u_1}Φ_{u_1→v} = Xg_Bg_{A′}Y = Xg_{A′}·g_BY = XY`, and in the same way `Φ_{s→u_2}Φ_{u_2→v} = YX = XY`.
`XY = Φ_{a⊔b}` by (1). (3) *Non-zero.* For `f = f_Af_B` (`f_A` in the variables of `A`, symmetric in its runs; `f_B`
likewise) the `A`-generators act on the variables of `A` only (01 Def. A.2: a letter acts on the two variables of its
strands, with bigons in these variables; dots multiply), so `f·XY = (f_A·X)(f_B·Y)`; by Prop. 38.7 (applied to the
states `A → A′` and `B → B′`, which is allowed: Lemma 38.1 is about arbitrary states) both factors are non-zero for
suitable `f_A, f_B`, and a product of non-zero polynomials in disjoint variables is non-zero. ∎

**Corollary 38.11 (the simplest shape) [proved, given positivity and `[q¹]C′ = 1` at the four arrows].** Let `T, U_1,
U_2, V` be whole types with states `s, u_1, u_2, v` forming a separated square as in Lemma 38.10, where the run-minimal
representatives of the four `δ = 1` cosets (the arrows) preserve the segments. Then:
(a) the four arrows are the push–pulls of Lemma 38.10 (with the same `a` on both `A`-sides and the same `b` on both
    `B`-sides), and **`Φ_{TU_1}Φ_{U_1V} = Φ_{TU_2}Φ_{U_2V} ≠ 0`**: in the canonical normalisation
    `p_{U_1} = (λ_{TU_1}λ_{U_1V}/λ_{TU_2}λ_{U_2V})·p_{U_2}`, i.e. **`p_{U_1} = p_{U_2}`** where `λ = 1` at the four arrows
    (32 Finding 32.3, computed); in particular `b := [q²]C′_{TV} ≥ 1`, the pair is not of shape (Z) or (F) of Conj. 31.3,
    and the square **commutes** (sign `+1`), it does not anticommute;
(b) if moreover every `δ = 2` double coset `s → v` preserves the segments, then `b = 1`; so a pair with exactly `k = 2`
    middles that form such a square has shape (P) with the relation `p_{U_1} − p_{U_2} = 0` (Φ-normalisation).
*Proof.* (a) The `δ = 1` coset `s → u_1` has representative `a ⊔ id_B` with `a: A → A′` run-minimal; δ is additive over
segment-preserving bijections when runs do not straddle the cut (no inversion between the two sides; `N_s = N_A + N_B`,
`N_{u_1} = N_{A′} + N_B`, `N_d` likewise), so `δ^A(a) = 1`. The `δ = 1` coset `u_2 → v` has representative `a′ ⊔ id_{B′}`
with `δ^A(a′) = 1`; then `a′ ⊔ id_B` is a `δ = 1` coset `s → u_1`, so `a′ = a` by `[q¹]C′_{TU_1} = 1` (32 Lemma 32.1).
Likewise for `b`. Lemma 38.10 and Prop. 38.7. (b) All cosets `s → v` have `δ` of the parity of `δ(a ⊔ b) = 2`
(26 Lemma 26.4) and `δ ≥ 1` (positivity, `T ≠ V`), so `δ ≥ 2` and `b = #{δ = 2 cosets s → v}` (26 Lemma 26.2). A
segment-preserving `δ = 2` coset is `e_A ⊔ e_B` with `δ^A(e_A) + δ^B(e_B) = 2`; `e_A ⊔ id_B: s → u_1` has `δ = δ^A(e_A)`,
which is `≥ 1` and odd (positivity and parity for the pair `T ≠ U_1`), likewise `δ^B(e_B)`; so both are 1 and
`e_A = a`, `e_B = b` by uniqueness. So `b = 1`, spanned by `Φ_{a⊔b}`. ∎
*Scope.* This is the commuting square of 31 §1.2 in its simplest form; it is a statement in the Φ-normalisation, so it
does not decide the signs of the canonical arrows beyond `λ`, and it says nothing about squares whose moves interleave
(strands of one move crossing strands of the other), which is front 37's territory.
[computed, `checks/38_test_e.py` (pure python, R31's relation spaces from R26b's klrw products, canonical normalisation):
every separated square among the stored whole states (detected with the segment-preserving `δ = 1` cosets of Cor.
38.11) has `p_{U_1} − p_{U_2} ∈ R(T,V)`, control `p_{U_1} + p_{U_2}` not in `R(T,V)`: `sl_4 ω_2` 16/16, `D_4 ω_1` 260/260
(8 at pairs with `k = 3`), `sl_5 ω_2` 252/252 (4 with `k = 3`) (logs `checks/38_logs/test_e_{A3_w2,D4_w1,A4_w2}.log`);
the hypothesis of Cor. 38.11(b) holds and `b = 1` at all of them; the other four cases in §5.1.]

### 5.1 Computations for (e)

[computed, `checks/38_test_e.py`, logs `checks/38_logs/test_e_CASE.log`, each "exit 0"; R31's relation spaces,
canonical normalisation.] Separated squares among the stored whole states, `p_{U_1} − p_{U_2} ∈ R(T,V)` / control
`p_{U_1} + p_{U_2} ∉ R(T,V)` / hypothesis of Cor. 38.11(b) and `b = 1`:

| case | separated squares | at pairs with `k` = 2 / 3 / 4 | `p_{U_1} = p_{U_2}` | control detected | Cor. 38.11(b) hyp., `b = 1` |
|---|---|---|---|---|---|
| `sl_4 ω_2` | 16 | 16 / 0 / 0 | 16 | 16 | 16 |
| `D_4 ω_1` | 260 | 252 / 8 / 0 | 260 | 260 | 260 |
| `sl_5 ω_2` | 252 | 248 / 4 / 0 | 252 | 252 | 252 |
| `sl_6 ω_2` | 3060 | 3030 / 30 / 0 | 3060 | 3060 | 3060 |
| `D_5 ω_1` | 2760 | 2714 / 46 / 0 | 2760 | 2760 | 2760 |
| `sl_6 ω_3` | 4052 | 3864 / 172 / 16 | 4052 | 4052 | 4052 |
| `D_5 ω_5` | 4740 | 4318 / 422 / 0 | 4740 | 4740 | 4740 |

The relation predicted by Lemma 38.10 holds with sign `+1` in the canonical normalisation at all 15 140 separated squares
(which also confirms `λ_{TU_1}λ_{U_1V} = λ_{TU_2}λ_{U_2V}` there); the hypothesis of Cor. 38.11(b) held at all of them.
(Squares are detected only when the stored states themselves have the separated form; squares that are separated only
for other representatives of the types are not counted.)

## 6. Status

**Proved completely** (hypotheses as stated; standing facts: 01 Def. A.2 and faithfulness, 01 Thm A.5 [refereed]; 26
Lemmas 26.2, 26.4 [refereed]; 32 Lemmas 32.0, 32.A, 32.C [refereed in R32]; [lit, standard, cited from memory, not
re-read]: subword property and the parabolic double-coset decomposition in `S_n` (Björner–Brenti Thm 2.2.2;
Geck–Pfeiffer 2.1.7), Chevalley's theorem that the coinvariant algebra of a finite reflection group affords the regular
representation, absolute irreducibility of the representations of symmetric groups over `ℚ`):
* Lemma 38.0, Lemma 38.1 — top term of any push–pull element, support in Bruhat-lower double cosets;
* **Theorem 38.2** — basis `{e_1(R)g_T} ∪ {Ψ_D : δ(D) = 2}` of `B_2(T,T)` (no hypothesis; upgrades 32 Lemma 32.0 to a
  basis theorem; makes 37's `det N ≠ 0` automatic);
* Lemmas 38.A, 38.5, 38.6 — separation of residue classes; simple poles of polynomial-preserving operators; the sign
  character near a diagonal;
* **Corollary 38.4′** — identity components suffice (P32.2) at every whole type when every colour occurs at most twice;
* **Proposition 38.7, Corollary 38.7′** — `Φ_D ≠ 0` for every double coset (same-colour inversions allowed); push–pull
  bases of `Hom_k` when no coset has `δ < k` (removes the `ncc = 0` hypotheses of 35 Thm 35.2(b), Prop. 35.4(b), and
  the computed hypothesis `Φ_{TU} ≠ 0` from 32 Rule 32.8);
* **Lemma 38.10** — separated squares commute: both 2-paths equal `Φ_{a⊔b} ≠ 0`.

**Proved under explicit hypotheses:**
* **Theorem 38.4** — identity components injective on `B_2(T,T)` under (HI) (every `δ = 2` self-coset has an involutive
  run-minimal representative). (HI) is a finite combinatorial check; it holds at every whole class of all twelve cases
  scanned, including all of `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (§1.4). Not proved in general.
* **Proposition 38.8** — independence of the reduced word of `d`, given `[q¹]C′_{TU} = 1` ((F5); computed in eight cases).
* **Proposition 38.9** — `Z_D = 0` iff the `D`-coordinate of the kernel vector of the product matrix `P` vanishes; the
  ratios of the non-zero sandwiches are read off `ker P` — given 35 Thm 35.2's decomposition (multiplicity-free source
  state) and positivity (30 Thm 30.1(d′), theorem mod literature).
* **Corollary 38.11** — the simplest shape of Conj. 31.3: separated squares give `p_{U_1} = p_{U_2}` in the
  Φ-normalisation, `b ≥ 1`, and `b = 1` if every `δ = 2` coset `s → v` preserves the cut — given positivity and
  `[q¹]C′ = 1` at the four arrows.

**Computed only (not proved):** (HI) beyond the twelve cases; `λ = 1` (reduced to (P1)–(P3) of §2.2; (P1) checked
exhaustively on all arrows of `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`; (P3) and `λ = 1` also on all inversion arrows of
`D_5 ω_1` and 150 sampled inversion arrows each of `sl_6 ω_3`, `D_5 ω_5`); "`κ_D ∈ {0, ±1}`" and Rule SHORT at complement types (35's data; Prop. 38.9 makes the zero
pattern and the ratios a finite check from the states, done at all 332 arrows of its scope in `sl_6 ω_3`, §4.1);
`[q¹]C′ ≤ 1` ((F5): eight cases incl. `sl_7 ω_3`; no counterexample in single-strand-move searches of `D_6 ω_6`,
`E_6 ω_1`, `sl_8 ω_4`, §3.1).

**Failed attempts and why.** (1) First hypothesis for (a), (HM) "the inverted same-colour pairs form a matching": fails
at triangles of three equal-coloured strands (353 / 469 `δ = 2` cosets of `sl_6 ω_3` / `D_5 ω_5`). (2) Second, (HR)
"components of the inversion graph are cliques" with a sign-character argument on the whole component: true in the
seven cases but false in the threshold cases (components meeting a run twice, `4231` patterns); and the intermediate
(HC) fails too. Both were replaced by (HI), which needs only the 2-cycles of `d` (§1.3). (3) For (c), the "triangle
inequality for `δ`" route fails (§3). (4) For `λ = 1`, a proof by leading terms fails at (P1), (P3) (§2.2).

**Nothing in 32, 35 or 37 was found wrong.** Two statements become stronger: 32 Lemma 32.0 (now a basis) and the
hypotheses of 35 Thm 35.2 (H3), Prop. 35.4(b) and 37 Prop. 37.2(a) (`det N ≠ 0`), which are no longer needed. Not
refereed.
