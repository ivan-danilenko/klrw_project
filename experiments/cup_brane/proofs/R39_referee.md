# R39. Referee report on 39 (sl_7 ω_3: a fully local pipeline for the relations)

## RESUME NOTES

### CURRENT STATE (2026-12-04 01:26) — REPORT COMPLETE; nothing of mine is running

* All runs finished; every log in `checks/R39_logs/` ends with "# watchdog: exit 0" except
  `terms_A6_w3_v1_killed_mem_F1_postprocessing.log` (named so) and `house_39.log` (the plain output of the seconds-long
  `R39_house.py`, run without the watchdog). Klrw sample 3940: 900 / 900 blocks done, no failure.
* Nothing to resume. The verdict is below; the repair list for 39 is after the errors.

### CURRENT STATE (2026-12-04 01:03; superseded)

* Done since 00:38: `static_A6_w3.log` (exit 0; all 50 639 376 components, 0 not in R); `terms_A5_w3.log` and its
  control; all report sections except the verdict and the 3940 row of Q3(b).
* RUNNING (mine, from CB): the three parts of klrw sample 3940 (commands below, started 00:33:45 / 00:33:45 /
  00:37:51, budget 3600 s); `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 5 --timeout 1800 --log
  proofs/checks/R39_logs/terms_A6_w3_ctl_3905.log -- python3 proofs/checks/R39_terms.py A6_w3 --K 30 --ctl 3905`
  (negative control of condition 4 on sl_7 ω_3, started 00:54:52).
* To resume: rerun any of these whose log does not end with "# watchdog: exit 0"; fill in the 3940 row and the verdict.

### CURRENT STATE (2026-12-04 00:38; superseded)

* Done since 00:25: klrw sample 3939 (440 blocks, both parts exit 0); second sample `R39_data/klrw_sample_3940.json.gz`
  (900 blocks, `klrw_prep_3940.log`); report sections Q1, Q2, Q4–Q8, errors, repair list, not checked.
* RUNNING (mine, from CB): (1) `R39_static.py` as below (≈ 4500 / 7914 at 00:30, 0 failures); (2)–(4)
  `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 4800 --log
  proofs/checks/R39_logs/klrw_s3940_p{0,1,2}of3.log -- sage -python proofs/checks/R39_klrw.py
  proofs/checks/R39_data/klrw_sample_3940.json.gz --part {0,1,2} 3 --budget 3600` (parts 0, 1 started 00:33:45,
  part 2 after the end of `klrw_s3939_p0of2`).
* To resume: rerun any of these whose log does not end with "# watchdog: exit 0"; fill in Q3 and the verdict.

### CURRENT STATE (2026-12-04 00:25; superseded)

* Done (logs exit 0): `R39_terms.py` (condition 4, (F1), (F4), (H1)); stage-1 rechecks (`stage1_*.log`); rerun of 39's
  own stage-1 scripts on sl_6 ω_3 into my scratch (`rerun39_*_A5_w3.log`, `stage1_A5_w3_rerun.log`); negative controls
  of the static checks (`static_ctl_double_3901.log`, `static_ctl_rel_3902.log`, `injctl_3903.log`); housekeeping
  (`house_39.log`); heights of the reconstructed constants (`heights_A6_w3.log`); size counts for the D_6 ω_6 cost model
  (`cost_sizes.log`).
* RUNNING (mine, from CB): (1) `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 6 --timeout 7200 --log
  proofs/checks/R39_logs/static_A6_w3.log -- python3 proofs/checks/R39_static.py` (started 23:55; at 3500 / 7914 first
  types at 00:21, 0 failures); (2) and (3) `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 8400
  --log proofs/checks/R39_logs/klrw_s3939_p{0,1}of2.log -- sage -python proofs/checks/R39_klrw.py
  proofs/checks/R39_data/klrw_sample_3939.json.gz --part {0,1} 2 --budget 6600` (started 00:07).
* To resume: rerun any of these commands whose log does not end with "# watchdog: exit 0"; then fill in §3 (final
  counts) and the verdict.

### CURRENT STATE (2026-12-04 00:06; superseded)

* Predictions written 23:52: `checks/R39_data/pred_R39.txt` (SHA-256 `3dd35959…7927`).
* RUNNING (mine, from CB): (1) `caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 6 --timeout 7200 --log
  proofs/checks/R39_logs/static_A6_w3.log -- python3 proofs/checks/R39_static.py` (started 23:55; structure, injectivity,
  exact d² membership at all components); (2) `... --mem-gb 6 --timeout 7200 --log proofs/checks/R39_logs/terms_A6_w3.log
  -- python3 proofs/checks/R39_terms.py A6_w3 --K 30` (started 00:05; a first run was killed at 5 GB in its
  post-processing after the decisive identity had printed, log kept as `terms_A6_w3_v1_killed_mem_F1_postprocessing.log`);
  (3) a console test of `R39_klrw.py` (part 0 of 60 of `R39_data/klrw_sample_3939.json.gz`).
* To resume: rerun any of these commands whose log does not end with "# watchdog: exit 0".
* Next: klrw jobs (3 parts of the sample, budget-limited), stage-1 comparison, reading of 35/37/38/40, report.
* Files of this referee: `proofs/R39_referee.md`, `proofs/checks/R39_*`, `proofs/checks/R39_logs/`,
  `proofs/checks/R39_data/`, scratch `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R39_parts/`.

## Verdict

**39's own answer is right: conditions 1, 3 and 4 of 26 Lemma 26.15 hold exactly, condition 2 is not proved over ℚ
outside the klrw samples, so the minimal resolution of the cup for sl_7 ω_3 is not established — and 39 does not claim
it.** No mathematical error; every number of 39 that I recomputed with my own code agrees (counts (26.6) at all 7914
types from my own Gram series; injectivity at all 50 464 blocks; (F1), (F4), arrows, `[q²]C′`; exact membership of
all 39 416 205 non-zero `d²` vectors; stage 1 on sl_6 ω_3 and D_5 ω_5, and a rerun; the relations and `d²` exactly in
klrw at 1340 further blocks of every kind outside 39's sample — 805 with a complement end, 170 diagonal —, with my own
construction of the elements, Q3(b)).
**One substantive misdescription (E1):** the "probabilistic evaluation-form" check of the relations at all blocks is
modulo the same prime used for the rational reconstruction and cannot detect a wrong lift. What 39's computations do
prove, without randomness (given the correctness of the evaluation code and the KLRW basis theorem over `ℤ_(P)`), is
`d² = 0` **modulo `P = 2³¹ − 1`** at every component (Proposition A);
over ℚ the relations are exact only on the klrw samples and rest elsewhere on rational reconstruction (all 2.6 million
coefficients of height ≤ 3 — a strong heuristic, not a proof). The gap can be closed rigorously by one exact
evaluation per block at an integer point plus the existing rank certificate (Proposition C, a few to ≈ 20 CPU-hours).
Minor: stale citation of 35; 36 §6′ should be the refereed 40 Thm 40.5; undeclared script changes; details of the
D_6 ω_6 cost model.

## How I worked

Own scripts only for the decisive checks (none imports a `39_*.py`; `R39_rerun39.py` deliberately runs 39's own code for
a reproduction and is labelled so). Predictions were written before any decisive run (`checks/R39_data/pred_R39.txt`,
23:52, SHA-256 `3dd35959bd78967cb9b4d7f359247127239bdaea32bf66bb1a35090e4f818927`; its hash is printed at the top of the
`R39_static` and `R39_terms` logs; the klrw and stage-1 scripts do not print it, their runs started after 23:52 by the
watchdog headers). All eight predictions PR1–PR8 held. Every decisive check has a negative control, and every
control was detected. All logs are in
`checks/R39_logs/` and end with "# watchdog: exit 0" unless their name says otherwise.

## Q1. Is the claimed status exactly right?

**Mostly, with one substantive misdescription.** 39 claims conditions 1, 3, 4 "fully verified, exactly" and condition 2
"exact in its linear-algebra half everywhere, the relations verified in a probabilistic evaluation form everywhere and
exactly in klrw on a 5.1 % sample", and therefore does not claim the minimal resolution. Conditions 1, 3, 4 are right
(Q2). For condition 2 the description of *what the evaluation form verifies* is wrong, and several "exact over ℚ"
phrases in §1.4 and §6 are stronger than what is computed. In detail [checked by reading `39_lib.py`, `39_rel.py`,
`39_verify.py`; the consequences verified by me where marked]:

1. **Everything is computed modulo the one prime `P = 2³¹ − 1` and then lifted to ℚ by rational reconstruction
   (`ratrec`, `39_lib.py`).** (W), (D): the coordinates (`x = cN⁻¹`, and `β`, `p`) are reconstructed entry by entry
   (`39_rel.py` lines 122, 264), and the kernels are then computed exactly over ℚ *from the reconstructed coordinate
   matrices*; (C): the kernel is computed mod `P` and its rows are reconstructed (line 326); likewise the splitting
   scalars `λ`. Rational reconstruction returns the true rational only if its height is below `√(P/2) ≈ 3.3·10⁴`;
   nothing in 39 bounds the heights of the true values. So the rational relation rows in `rel_A6_w3.json.gz` are
   **reconstructions**, not exact results, at every block outside the klrw samples. (For (W), (D) the reconstructed
   coordinates are integers in `{0, ±1, ±2}`; a wrong lift would need a true structure constant `≡` one of these mod
   `P` but different, i.e. of absolute value `≥ P − 2`.)
2. **What is rigorous is the statement modulo `P`** (my Proposition A in Q6): given the rank certificates (C), the
   rank of the coordinates mod `P` (W) and of the identity components mod `P` (D) — all recorded by 39 at every
   block — the residues of 39's rows span *exactly* the relation space of `A ⊗ F_P` at every block, by a dimension
   count, not by Schwartz–Zippel. 39's sentence in §1.4 (C) "then the
   kernel is exactly the relation space" is true **over `F_P`**; over ℚ the certificate proves only
   `dim R_ℚ(T,V) = k − b`.
3. **The re-check with the new seed 4039 (`39_verify.py` (R) and (d2)(ii)) cannot detect a wrong lift.** It reduces the
   stored rational coefficients modulo the *same* prime (`fr_mod`, line 136) and evaluates at new points mod `P`. A
   wrongly reconstructed row `r̃` has the same residues as the true one, so `Σ r̃_U Z_TU Z_UV` is `≡ 0 mod P` and passes
   at every point. 39's probability estimate (§7.2: "a non-zero element would have a non-zero class coefficient … whose
   numerator, if not divisible by `P`, vanishes at a random point with probability ≤ deg/`P`") is correct as stated,
   but its exception "if not divisible by `P`" is **exactly** the failure mode of a wrong reconstruction. Given the
   certificate of point 2, the (R) and (d2)(ii) checks are consistency checks of the code (worth having: they would
   catch an engine or bookkeeping error), not evidence for the relations over ℚ. **So "verified at all 1 115 500
   blocks in a probabilistic evaluation form" misdescribes the evidence**: the relations hold modulo `P` everywhere
   (rigorously, given the code), and over ℚ they are verified exactly only at the klrw samples (39's 66 255 blocks;
   mine, Q3(b)); elsewhere they rest on rational reconstruction.
4. **How plausible is the reconstruction?** [verified independently, `R39_heights.py`, `heights_A6_w3.log`] All
   2 578 079 non-zero coefficients of the 1 275 203 stored relation rows have height `max(|num|, den) ≤ 3`
   (2 570 933 of height 1, 7137 of height 2, 9 of height 3). If a reconstructed `c/d` with `|c|, |d| ≤ 3` differed from
   the true entry `a/b`, then `ad − bc` would be a non-zero multiple of `P`, so `max(|a|, |b|) ≥ P/6 ≈ 3.6·10⁸`. A
   true relation coefficient of that size next to millions of coefficients of height ≤ 3 is implausible — but this is
   a heuristic, not a proof; no prime-independent bound is available (Q6).
5. **(W) "the coordinates are the same constants at all 8 value sets"** (§1.4, P39.c1, §3.3) is automatic modulo `P`
   (the coordinates are constants by 37 Thm 37.3′, so their residues agree at every point if the code is right): a
   check of the code, not of the lift. Likewise "full coordinates and identity components give the same `D(T)`" is a
   mod-`P` consistency check.
6. **Exact claims that are right.** Condition 3 (exact rank over ℚ; I re-proved it mod `2⁶¹ − 1`); condition 4 and
   (F1)/(F4) (exact integer computations; reproduced); condition 1 (a non-zero value mod `P` does prove a non-zero
   element — the evaluation is a ring homomorphism from the ℤ-form); (d2)(i) "the coefficient vectors lie in the
   relation spaces exactly" — exact **relative to the stored (reconstructed) rows**, reproduced at all components
   (Q3(a)). The exact klrw sample (66 255 blocks, 5.1 % of the components) is a genuine exact check.
7. **The engine** (composition `C[σπ][:, g] += A[π][:, gσ]·B[σ][:, g]` on full orbits, base-point composition
   `comp_base`, classes of right cosets) [checked by reading]: consistent; it is validated by 39 against `R32_lib` and
   klrw, and — independently of 39's validation — by my klrw run, whose arrows, idempotents and products are built by
   my own code (`R39_klrw.py`) and which confirms 39's relation rows exactly at 1340 further blocks.
8. **Does the d²-membership test what Lemma 26.15 needs?** Yes: the component `(x, z)` of `d∘d` is right
   multiplication by `Σ_y c_xy c_yz Z_{T₀T₁}Z_{T₁T₂}`; it vanishes if the coefficient vector `v(T₁) = Σ_{y of type T₁}
   c_xy c_yz` lies in the span of rows that are true relations. With exact membership (done) the only open input is
   that the rows are true relations over ℚ — point 3.

## Q2. Conditions 1, 3, 4 of Lemma 26.15, rechecked independently

**Condition 4 (counts = (26.6)) — [verified independently], holds.** `R39_terms.py` (own code: the Gram series of 26
Lemma 26.1 from the degree rule — same colour −2, adjacent colours or black `k` with red `W_k` +1, otherwise 0 —, a
vectorised degree count self-tested against a direct count on 30 random (pair, bijection); 26's combinations for the
complement types). Instead of inverting `C′` I test the defining identity in the form
`Σ_U C′_TU(q) E_U(−q) = δ_{T,cover}` mod `q^30` for every type `T`, with `E_U(t) = Σ_h dim E_h(U) t^h` read from 39's
complex file (float64 matrix products with an a-priori bound `3.1·10⁹ < 2⁵²` asserted, so exact). Result
(`terms_A6_w3.log`): **holds at 7914 / 7914 types**. Since the complex stops at `h = 24`, the identity also confirms
`[t^h]E_T = 0` for `25 ≤ h ≤ 29`; vanishing for `h ≥ 30` is the length `2N = 24` of 40 Thm 40.1 [checked by reading].
Validation of the same code on 39's sl_6 ω_3 complex (`terms_A5_w3.log`): 1120 / 1120 types, 13 772 arrows,
`Σ[q²]C′ = 89 202` (= R31's value); control (`terms_A5_w3_ctl_3904.log`: one count `(T,h) = (981,5)` raised by 1)
detected (the identity then fails at all 1120 types). Control on sl_7 ω_3 (`terms_A6_w3_ctl_3905.log`: the count at
`(2625, 22)` raised by 1): the identity fails at 3092 of the 7914 types — detected. (The summary line of my script
prints "FAILS at 7914 types", i.e. the number of types *checked*; the detailed line above it has the count.)

**(F1), (F4), arrows, `[q²]C′` — [verified independently].** Same run: lowest exponent of all `7914²` state-pair Gram
series 0; `[q⁰]C′ = I` (symmetric, entries 0/1); `[q¹]C′ ∈ {0,1}`; the arrow set `{[q¹]C′ = 1}` = 39's 132 140 arrows
exactly (symmetric difference 0); `[q²]C′` = 39's `c2` at all 822 008 pairs (sum 1 143 779); arrow quiver connected.

**(H1) decompositions — [verified independently].** For all 1278 complement types, 26's combination of `T` equals
`[x_T] − Σ_W c_W·combination(W)` with the summands of `39_data/idem_A6_w3.json.gz`, and every `c_W = 1`.

**Condition 3 (injective generator maps) — [verified independently], holds.** `R39_static.py`: the matrix of `ι_h` at
every `(T, h ≥ 1)` (rows: the summands `(T,h,r)`, columns: level `h−1`, entries `c`) has rank = #rows modulo
`p = 2⁶¹ − 1`, at **50 464 / 50 464 blocks**. A non-zero maximal minor mod `p` of a rational matrix with denominators
prime to `p` (here lcm of all denominators = 2) is a non-zero rational minor, so this **proves** full row rank over ℚ
(and over every field of characteristic 0). Control (`injctl_3903.log`, 40 random blocks with ≥ 3 rows): a duplicated
row and a row replaced by `3·row₁ − 2·row_last` are detected 40 / 40 each; the uncorrupted blocks have full rank 40 / 40.

**Structure — [verified independently].** 191 770 summands, 4 339 666 components, all well formed (types as in the
summands, level `h → h−1`, non-zero coefficient, an arrow of the Cartan file, at most one component per pair); level 0 is
the cover 5679 alone; no summand of level ≥ 1 without a component; all 132 140 arrows used; cover row
1, 1, 2, 3, 4, 4, 5, 4, 4, 3, 2, 1, 1; lcm of the coefficient denominators 2.

**Condition 1 (components in `B_1`) — [checked by reading] for all arrows, [verified independently] on a sample.** That
`Z_TU ≠ 0` at all 132 140 arrows rests on 39's evaluation (a non-zero value mod `P` is a proof that the element is
non-zero — correct). That `Z_TU` is homogeneous of degree `1 + o_T − o_U` and in `g_TAg_U` I checked exactly in klrw on my
sample (§Q3(b)): every sampled arrow is non-zero and homogeneous of the right degree, and its coset is the `δ = 1` one.
Since `[q¹]C′_TU = 1` (verified above), a non-zero element spans `B_1(T,U)`.

**Complement idempotents — [verified independently] on a sample, [checked by reading] for the class argument.** In my
klrw runs every sampled `G_T` satisfies, exactly over ℚ: `G_T² = G_T`, `G_T ≠ 0`, `G_T ≠ g_x`, `g_xG_T = G_T = G_Tg_x`,
and `b_Wa_W = λ_Wg_W` for every summand `W` with 39's `λ_W = ±1`. The class `[AG_T]` = 26's combination then follows
without 35's spanning statement (b′) or Lemma 35.2″, by induction over the complement types (summands first). The
classes (26's combinations) are certified as the classes of the indecomposable projectives by (F1), (F2) (26 Thm
26.12), independently of any idempotent; by (H1) and graded Krull–Schmidt, `P′_x ≅ P_T ⊕ ⊕_W P_W`, all in degree 0,
with distinct summands. Hence `Hom(P_W, P_{W′})` vanishes in negative degrees and in degree 0 unless `W = W′`, where it
is `κ` ((F1): `[q^{<0}]C′ = 0`, `[q⁰]C′ = I`). The non-zero `a_W ∈ g_xAg_W`, `b_W ∈ g_WAg_x` (by induction `Ag_W ≅ P_W`)
therefore have degree 0, `b_Wa_W = μ_Wg_W` for a scalar `μ_W`, which is non-zero (39's non-zero value mod `P`), and
`b_Wa_{W′} = 0` for `W ≠ W′`. So the `e_W = a_Wb_W/μ_W` are orthogonal idempotents with `Ae_W ≅ Ag_W ≅ P_W`, and
`G_T = g_x − Σ_W (μ_W/λ_W)e_W` satisfies `G_T² = G_T` (exact) only if `μ_W/λ_W ∈ {0, 1}`, i.e. `μ_W = λ_W` exactly; then
`Ag_x = AG_T ⊕ ⊕_W Ae_W` and `[AG_T]` = `[P′_x] − Σ_W [P_W]` = the combination of `T`. 39 states this only as "by Thm 35.2's construction given the computed non-zero splitting scalars" (§6 (A));
the conclusion is right, the argument should be written out (repair item 5). 39's claim that all 1278 are exact
idempotents in klrw (§3.5 (iii)) I did not rerun in full; its two all-range logs (`klrwidem_A6_w3_all_6636_7100.log`,
`…_7100_7914.log`, exit 0) report 464 + 814 = 1278 exact idempotents `≠ 0` with `g_xG = G = Gg_x`, and a detected
control — [checked by reading the logs].

## Q3. Condition 2 (`d² = 0`)

### (a) Exact membership of every `d²` coefficient vector in the stored relation spaces — [verified independently]

`R39_static.py`, own exact linear algebra, all components: for each block `(T₀, T₂)` a basis `u_j` of the right null
space of 39's relation matrix `R(T₀,T₂)` is computed over ℚ (Fractions, then scaled to integers); a vector `v` is in
the row space iff `v·u_j = 0` for all `j`. With `P_U = C₁|_{y of type U} · C₂` (integer sparse products of the scaled
component matrices) the test is the integer identity `Σ_U u_j(U)·P_U = 0` on the columns of type `T₂`, evaluated with
an a-priori bound `< 2⁶²` asserted on every entry (no overflow; the largest bound met was 876). Result
(`static_A6_w3.log`, exit 0 after 3529 s): **50 639 376 (source, target) components reachable by a 2-path; 11 223 171
with an identically zero coefficient vector; the other 39 416 205 in the row space of the stored `R(T₀,T₂)` exactly;
0 not in it** (1 017 673 blocks used) — exactly the numbers predicted (PR3) and claimed by 39. Controls: one component doubled (`static_ctl_double_3901.log`) — 20
components fail, detected; one relation coefficient changed (`static_ctl_rel_3902.log`, block `3962,2074`) — detected.

### (b) The relations themselves, exactly, at blocks outside 39's klrw sample — [verified independently]

`R39_klrw.py` (`sage -python`, klrw's products with parameters set to 1 after each product; **my own construction** of
every element from klrw generators: divided-power idempotents, push–pulls `ψ_dψ_w` between states, the complement
idempotents `G_T = g_x − Σ_W a_Wb_W/λ_W` from 39's recorded cosets and `λ`, the arrows `Z_TU = G_TΦ_DG_U`). Blocks
chosen with my seed among first types that occur in **none** of 39's klrw logs (481 types excluded), stratified:
W (whole ends and middles), Wc (whole ends, a complement middle), D (whole diagonal), CT (`T` complement), CV (`V`
complement), CD (complement diagonal). At every block: every stored relation row checked exactly over ℚ; the rank of
the products over ℚ equal to `k − dim R` (so the stored rows span the whole relation space); and every distinct
non-zero `d²` coefficient vector of the complex at that block checked directly (`Σ_U v_U Z_TUZ_UV = 0` in klrw), which
does not use 39's rows at all. Along the way: every arrow used non-zero and homogeneous of degree `1 + o_T − o_U` with a
`δ = 1` run-minimal coset; every complement idempotent used exactly idempotent, `≠ 0`, `≠ g_x`, `g_xG = G = Gg_x`,
`b_Wa_W = λ_Wg_W` at every summand. Control: one relation coefficient negated, detected in each part.

| sample (seed) | blocks W / Wc / D / CT / CV / CD | 2-paths | relation rows exact | rank = `k − dim R` | `d²` vectors = 0 exactly | (x, z) components covered | logs |
|---|---|---|---|---|---|---|---|
| 3939 | 120 / 60 / 25 / 120 / 100 / 15 = 440 | 1485 | 607 / 607 | 440 / 440 | 2814 / 2814 | 21 151 | `klrw_s3939_p{0,1}of2.log` |
| 3940 (blocks of 3939 excluded) | 150 / 120 / 60 / 250 / 250 / 70 = 900 | 3606 | 1288 / 1288 | 900 / 900 | 5176 / 5176 | 41 055 | `klrw_s3940_p{0,1,2}of3.log` |
| **total** | 270 / 180 / 85 / 370 / 350 / 85 = **1340** | 5091 | 1895 / 1895 | 1340 / 1340 | 7990 / 7990 | 62 206 | 5 logs, all exit 0, no FAILURE line |

**So condition 2 holds exactly at every one of the 1340 sampled blocks**, with no failure (all three budgets were
enough to finish every block; negative controls detected 5 / 5). 39's relation rows are confirmed exactly — they hold,
and they span the whole relation space — at blocks of every kind: 805 with a complement end (85 of them complement
diagonals), 180 more with a complement middle, 85 whole diagonals. Together with
39's own klrw sample (66 255 blocks of 455 first types, which I did not rerun) this is exact evidence at ≈ 6 % of the
blocks. It is not a proof at the remaining blocks (Q6).

## Q5. Hypotheses (39 §6): are the citations right in their post-referee form? [checked by reading]

* **26 Lemma 26.15, Thm 26.12 (a)–(c)** — correctly cited (refereed R26/R26b; modulo 25 Cor. 25.7 and the literature,
  as STATUS row 26 says). The four conditions are the ones 39 checks. One point of reading: condition 4 is an equality
  of power series in `t`; the computations (26's, 39's, mine) confirm it through `t^24` (mine through `t^29`), and the
  vanishing beyond follows from the length `2N = 24` of the resolution (40 Thm 40.1); 39 should say so in one line.
* **37 Thm 37.3′ (W)** — correctly cited: after R37/R38, (H-c) `Φ ≠ 0` (38 Prop. 38.7) and (H-d) `det N ≠ 0` (triangularity
  of `N`, confirmed by R38 for `T ≠ V`) are theorems; (H-a) is checked at every pair and (H-b) holds by the exact `C′`.
  Note that 37 asks for coordinates over ℚ; 39 obtains them modulo `P` (Q1).
* **38 Thm 38.2 (D)** — correctly cited (refereed R38) for whole `T`; (HI) not used. Correct.
* **35 Thm 35.2 (complement idempotents)** — **stale.** §6 (B) says "R35 (current report, referee still running)". Since
  then R35 was handed back, 35 repaired, and R35b (STATUS row 35, 2026-12-04 00:05) found Theorem 35.2′, Lemma 35.2″ and
  Prop. 35.4′ (c′) correct under (H1), (H2′) and 30 Thm 30.1(d′). 39 handed back before R35b, so this is an update, not
  an error of 39. More importantly, **39's conclusion needs none of 35's theorems**: the class of `AG_T` follows from the
  computed facts (exact `G_T² = G_T`, a non-zero `μ_W`) by the short argument in Q2, given 26's certification of the
  family of classes; Rule SHORT and Prop. 35.4′ only choose a non-zero element of a one-dimensional `B_1(T,U)`, whose
  non-vanishing is computed. 39 should write this argument out instead of "by Thm 35.2's construction".
* **36 §6′ (other parameter points, 39 §4′)** — 39 cites the unrefereed Prop. 36.6 / Cor. 36.7. **The refereed
  Theorem 40.5** (R40: correct after one false phrase in (c) was corrected; an explicit graded isomorphism
  `A_1 → A_p` for every simply-laced finite type, any red labels, any commutative ring, unit parameters; it transports
  resolutions computed at parameters 1) does the same job and should be cited instead. With it, 39's caveat that "the transport of the complement
  idempotents and of the scalars `λ_W` was not written out" is unnecessary: an algebra isomorphism `F_p: A_1 → A_p`
  maps the idempotent `G_T` to an idempotent `F_p(G_T)` with `A_pF_p(G_T) ≅` the transported projective, and the
  complex to a complex with the same four properties; no formula idempotent at `p` is needed.
* **40 Cor. 40.4** (drops (F4), (F5) for the self-dual family) is not cited; harmless, since (F4) is computed.

**If condition 2 were exact everywhere**, the following would be established (assuming the rest as checked here):
*the complex `39_data/kosz_A6_w3.json.gz` — summands `P′_T⟨h⟩ ⊗ E_h(T)`, components `c·Z_TU` with `Z_TU` the explicit
elements of 39 §1.3 and the idempotents of §1.2 — is the minimal graded projective resolution of the cup module `L`
for `sl_7 ω_3` over every field of characteristic 0 at `r = t = u = 1`* (26 Lemma 26.15 with (F1)–(F4); base change from
ℚ preserves all four conditions), and, by 40 Thm 40.5, *its transport is the minimal resolution at every point with
all `r_c`, `t_{cc′}`, `u_3`, `u_4` non-zero* (explicit monomial scalars on the words). Nothing else is in the way, apart
from what Lemma 26.15 already rests on ((F2), (F3′), Webster's positivity [lit]) and the correctness of the code that
performs the exact check (klrw or the evaluation engine). The statement would be at parameter points, not over the
Laurent ring (40 Cor. 40.7's argument for the stored complexes was not made for this one).

## Q6. Own judgement: can the evaluation checks prove the relations exactly at all blocks?

**Short answer: not as they stand, and not by any re-run modulo the same prime. They do prove the relations modulo
`P` (Proposition A). A cheap, rigorous strengthening exists — an exact evaluation at one integer point per block plus
the rank certificate (Proposition C) — at a cost of a small multiple of the mod-`P` pipeline (a few to ≈ 20 CPU-hours,
against ≈ 200 for klrw).** I have not run it (the brief assigns closing the gap to another front; I did not read any
`41_*` file).

**Setting.** `A_ℤ` = the KLRW algebra over ℤ at `r = t = u = 1`; `S = ℤ_(P)`. All elements used by 39 lie in `A_ℤ`:
divided-power idempotents, push–pulls `Φ_D`, the complement idempotents `G_T = g_x − Σ_W a_Wb_W/λ_W` (`λ_W = ±1`), the
arrows `Z_TU`. For a block `(T,V)` with middles `U_1, …, U_k` let `p_U = Z_TUZ_UV` and `B_S = (g_TA_Sg_V)` in degree
`2 + o_T − o_V`. `B_S` is a free `S`-module of rank `b = [q²]C′_TV`: for whole `T, V` by the basis theorem of KLRW
algebras over any commutative ring; for complements because `G_TA_SG_V` is a direct summand of a free module over a
local ring, of the rank of its rationalisation (Q2: `[AG_T]` = 26's combination). Let `ev: A_S → F_P^N` be 39's
evaluation (the action in the polynomial representation, coefficient functions of the permutations at the chosen
points, reduced mod `P`); it is `S`-linear and kills `P·A_S`, so it factors through `A ⊗ F_P`.

**Proposition A (the relations hold modulo `P`).** If the `k × N` matrix `M = (ev(p_U))_U` has rank `b` over `F_P`,
then for `r̄ ∈ F_P^k`: `Σ_U r̄_U p̄_U = 0` in `B ⊗ F_P` ⇔ `r̄M = 0`.
*Proof.* ⇒ is clear. The `p̄_U` lie in `B ⊗ F_P` (dimension `b`) and their images under `ev` span a space of dimension
`b`; so they span `B ⊗ F_P` and `ev` is injective on it. Hence `r̄M = ev(Σ r̄_U p̄_U) = 0` forces `Σ r̄_U p̄_U = 0`. ∎
The hypothesis holds at every block of 39's run (39's logs: every certificate holds), with one step added by me for
(W): (C) blocks — it is 39's certificate (rank mod `P` = `b`). (W) blocks — the mod-`P` coordinates are `x̄ = c̄N̄⁻¹`
with `c̄` the evaluations at the classes, so `rank M ≥ rank x̄`; 39 checked `rank X = b` over ℚ on the reconstructed
`X` (entries 0, ±1), and since `b ≤ 10` at every W block (my `c2` file) every `b × b` minor is an integer of absolute
value `≤ 10⁵ < P` (Hadamard), so the rank is also `b` mod `P`. (D) blocks — the identity components alone have rank
`b` mod `P` (39's check "identity components give the same `D(T)`", a mod-`P` rank, holds at all 6636). No randomness
is used anywhere in this argument.
*Corollary A′.* With the exact membership of every `d²` coefficient vector in the span of the stored rows (Q3(a)), and
the residues of the stored rows lying in the mod-`P` kernels, the complex reduced modulo `P` (coefficients have
denominator ≤ 2) satisfies `d² = 0` over `F_P` exactly — modulo the correctness of 39's evaluation code (deterministic
arithmetic, cross-validated against klrw). This is not a statement in characteristic 0 and gives no theorem by itself
(26 and 40 are stated in characteristic 0).

**Why this does not lift to ℚ (Proposition B).** By A, the true relation space `R_ℚ` and the stored `R̃` both have
dimension `k − b` and the same reduction modulo `P` (the saturated lattice `R_ℚ ∩ S^k` reduces onto the mod-`P` kernel).
Infinitely many rational subspaces share that reduction; which one is `R_ℚ` is not determined by residues modulo one
prime, nor modulo finitely many primes, without an a-priori bound on the heights of the true RREF entries (ratios of
minors of the coordinate matrix, i.e. of structure constants of `A_ℤ` — no such bound is known here). A re-check
modulo the same `P` at new points cannot see the difference (Q1, point 3). So 39's evaluation checks prove the
relations exactly only if supplemented.

**Proposition C (an exact certificate from one integer point).** Let `y₀` be an integer point at which the operators of
the polynomial representation are defined (distinct values on strands of the same colour; e.g. values with
same-colour differences in `{±1, ±2, ±3}`, so that every denominator divides a power of 6), and `E: A_ℚ → ℚ^N` the
exact evaluation at the `G`-orbit of `y₀` (or only at the classes 39 uses). Suppose, for a block `(T,V)`:
(i) the integer matrix `E(p_U)` (after clearing the power of 6) has rank `b` modulo some prime, and
(ii) `E(Σ_U r̃_U p_U) = 0` exactly in `ℚ^N` for each stored row `r̃`.
Then the stored rows span `R_ℚ(T,V)` exactly.
*Proof.* (i) gives `rank_ℚ E(p_U) ≥ b`; since the `p_U` lie in `B_ℚ` (dimension `b`, Q2), they span `B_ℚ` and `E` is
injective on `B_ℚ`. By (ii) every stored row is a true relation; the stored rows are independent (RREF) and number
`k − b = dim R_ℚ`. ∎
(ii) can be done without big integers: compute `E(Σ r̃_U p_U)` modulo several 31-bit primes with 39's int64 engine at
`y₀ mod P_j`, and bound its entries `H` by running the same composition on absolute values in floating point (upper
bounds); if all residues vanish and `∏ P_j > 2H`, the value is 0. Cost: (number of primes + 1) passes of the (R)
computation at one orbit instead of `Q = 8` — the whole mod-`P` relation and verification passes took 2.9 + 2.5
CPU-hours (Q7), so a few to ≈ 20 CPU-hours in total, depending on `H`. If (i) fails at one point (rank `< b`), add
points. Remarks: (a) with C at every block and the exact membership (Q3(a)), condition 2 holds exactly at every
component; (b) the proof uses no Schwartz–Zippel, no `ratrec` bound and no klrw — but it makes the correctness of the
evaluation engine (the polynomial representation code) an input, exactly as klrw's correctness is an input of the klrw
checks; (c) Proposition C is the lemma described in STATUS row 41 (I state and prove it independently).

## Q4. Stage 1: the pipeline reproduces the stored relations — [verified independently] on two cases with complements

`R39_stage1.py` (own comparison: row spaces over ℚ by my own RREF with Fractions, no gauge, no rescaling, middles must
agree, every stored block must be present) against the stored relations `R31_data/rel_CASE.json.gz` (klrw products of
the stored canonical arrows):

| 39's output compared | blocks | equal | by kind | controls (one stored coefficient + 1) |
|---|---|---|---|---|
| sl_6 ω_3, 39's stored output (`39_parts`) | 79 784 | 79 784 | C 14 131, D 1003, W 64 650 | 200 / 200 detected |
| D_5 ω_5, 39's stored output | 138 220 | 138 220 | C 12 594, D 1554, W 124 072 | 200 / 200 detected |
| sl_6 ω_3, **rerun** of 39's `39_idem.py`, `39_arrows.py`, `39_rel.py` (unchanged, output redirected to my scratch by `R39_rerun39.py`) | 79 784 | 79 784 | as above | 200 / 200 detected |

No block of 39's output is missing from or extra to the stored files. The rerun (`rerun39_{idem,arrows,rel}_A5_w3.log`,
exit 0, 9 s + 17 s + 114 s) reproduces 39's own statistics (e.g. `λ`: 213 × +1, 222 × −1; (C) certificate at 14 131
blocks; (D) "identity components give the same D(T)" at 1003). So stage 1 is reproducible, and the comparison does not
depend on 39's comparison code. (The rerun is a reproduction with 39's code, not an independent computation; the
independent element is the comparison and the stored klrw relations.)

## Q8. Housekeeping — [verified independently] (`R39_house.py`, `house_39.log`)

* **Decisive logs.** All 80 chunk logs of `rel_A6_w3_*` and all 80 decisive chunk logs of `verify_A6_w3_*` end with
  "# watchdog: exit 0"; so do `koszul_A6_w3`, the merge, `terms_A6_w3`, `types_A6_w3`, `cartan_A6_w3`, the decisive
  klrw sample logs (one killed log, `klrwsample_A6_w3_r2c1_killed_mem_klrw_caches.log`, is named as such) and the two
  all-range `klrwidem` logs. Some logs named `…_v2_stopped_by_me_…` end with exit 0 although their names say
  stopped (harmless: they are superseded and not cited as decisive, but the names mislead).
* **Scripts changed after decisive logs started** — beyond the exceptions 39 lists in §5 (g):
  - `idem_A6_w3.log` (start 18:26:46) predates the last modification of `39_idem.py` (18:33:33). `git diff` between the
    commits around it shows only `--pred`, `--seed` and the output name changed — harmless, but not declared.
  - the `arrows_A6_w3` chunk logs started at 18:33:33, the same second as that modification of `39_idem.py` (which
    `39_arrows.py` imports): cannot be ordered by the clock; harmless by the same diff.
  - `39_arrows.py` was changed (`--pred` added) after the stage-1 arrow logs (sl_4 ω_2 … sl_6 ω_3, D_4 ω_1, D_5 ω_1).
  - `klrwidem_A6_w3.log` (the 60-sample, start 22:16:15) predates the last modification of `39_klrw_idem.py`
    (22:18:26); the script is untracked, so no diff exists. The all-range log that 39 cites as decisive is later.
  - `cost_d6.log` started the same second as the last modification of `39_cost_d6.py`.
  - `39_rel.py` was modified at 18:24:29 during `rel_A5_w3` (start 18:22:45) — declared by 39.
* **Prediction files.** `pred_A6_w3_ab.txt` (18:20:53) is first printed in `types_A6_w3.log` (start 18:21:23);
  `pred_A6_w3_cd.txt` (18:27:48) first in a `koszul_A6_w3_v1_failed_…` log (start 18:35:36). Both predate the runs
  they predict by file time; there is no git record of them (they are untracked), so file times are the only evidence.
  Prediction P39.c1 says the (W) coordinates are "the same constants at all 8 value sets" — a prediction that cannot
  fail (see Q1), harmless.
* **§4 quotes two logs as one:** the arrow timings (0.05 s median, 0.46 s mean, 9.9 s max, set-up 31 s) are from
  `cost_d6_v2_arrows_only.log`; the W-block timings from `cost_d6.log`, whose own arrow line reads 0.039 / 0.513 /
  11.7 s. Immaterial for an order-of-magnitude estimate, but the citation should name both logs.
* `39_cartan.py` was changed after `cartan_A6_w3.log` (declared in §5 (g); `git diff` 8ab19c7 → 968c532: an optional
  `dtype` argument with the old default — harmless, as declared).

## Q7. Cost model for D_6 ω_6 (39 §4) — measurements sound, extrapolation reasonable as an order of magnitude

[checked by reading `39_cost_d6.py` and its three logs; sizes verified independently with `R39_cost.py`,
`cost_sizes.log`]

* **sl_7 ω_3 rates** recomputed from 39's chunk logs: the 80 relation chunks sum to 10 325 s (= 1.30 s / type,
  9.3 ms / block, 4.3 ms / 2-path, as stated); the 80 decisive verification chunks to 8 830 s. Correct.
* **Sizes.** My count from the arrow lists: sl_7 ω_3 has 2 418 982 2-paths in 1 115 500 blocks (W 803 294, C 304 292,
  D 6636, complement diagonals 1278) — 39's numbers. For D_6 ω_6 the stored arrow list (`29_data/arrows_D6_w6.json.gz`)
  holds every arrow **once, with `T < U`** (357 565 entries); symmetrised: 715 130 ordered arrows, **19 436 234
  2-paths in 9 576 078 blocks** (W 4 827 578, C 4 715 552, D 22 764, complement diagonals 10 184). So 39's "9.5·10⁶
  pairs" is right — provided one symmetrises; `39_cost_d6.py` itself samples arrows from the unsymmetrised list
  (only `T < U` arrows are timed), which biases the arrow sample in an unknown direction but not by orders of magnitude.
* **The timings** (40 arrows, 30 pairs; runs ≤ 3 only) are measured correctly, but the distributions are heavy-tailed:
  for the 30 pairs the median is 0.046 s and the mean 0.513 s, of which one pair (10.06 s) contributes 0.34 s. With 30
  samples the mean is uncertain by a factor of 2–3 either way, and states with a run of length 4 (not implementable) are
  excluded, which biases the sample towards cheap pairs. 39 labels the result "order of magnitude only" — appropriate.
* **The extrapolation** multiplies all 9.5·10⁶ blocks by the whole-pair rate; only the 4.8·10⁶ W blocks use `N`
  matrices, the 4.7·10⁶ complement blocks use the (C) certificate (cost per 2-path, not measured at D_6 ω_6), so
  "≈ 1300 CPU-hours for the `N` matrices" should read ≈ 650 CPU-hours for the W blocks plus an unmeasured complement
  part. The conclusion — the present engine is too slow and the full-orbit representation (0.8 GB per operator with all
  3456 classes) must be avoided — is sound. Not addressed in §4: the cost of the exact (klrw) checks at D_6 ω_6, and
  the cost of an exact certificate of the kind discussed in Q6 (whose cost is a small multiple of the mod-`P` pipeline).

## Errors, with severity

* **E1 (substantive for the status, not for the conclusion).** The evidence for "the relations hold among the explicit
  elements" outside the klrw sample is misdescribed as "verified in a probabilistic evaluation form (independent
  seed)". The re-check is modulo the same prime and cannot detect an error of rational reconstruction; what the mod-`P`
  computations establish — rigorously, via the rank certificates, at all 1 115 500 blocks (39's logs: C 305 570, W
  803 294, D 6636, every certificate holds) — is that the relations hold **modulo `P`** (Q6, Proposition A). Over ℚ the
  relations are verified only at the klrw samples; elsewhere they are rational reconstructions (all coefficients of
  height ≤ 3). 39's negative conclusion ("no minimal resolution claimed") stands; the description of the gap changes:
  it is the lift from `F_P` to ℚ, and a check modulo another prime or at new points modulo `P` would not close it
  (Proposition B); an exact evaluation with the rank certificate would (Proposition C).
* **E2 (minor, wording).** "Exact over ℚ" for the (W), (D) coordinates and the (C) kernels (§1.4, §6 (B)); "the
  kernel is exactly the relation space" (true over `F_P`); "same constants at all 8 value sets" presented as a check
  (automatic modulo `P`).
* **E3 (minor, citations).** 35 cited in a stale state (§6 (B)); the class of `AG_T` attributed to "Thm 35.2's
  construction" where a short direct argument from the computed facts is available and avoids 35's (b′); 36 §6′
  (unrefereed) cited in §4′ where 40 Thm 40.5 (refereed) applies.
* **E4 (minor, housekeeping).** Undeclared script changes after logs (`idem_A6_w3.log`; the 60-sample
  `klrwidem_A6_w3.log`; `39_arrows.py` after the stage-1 arrow logs; same-second starts for `arrows_A6_w3` and
  `cost_d6.log`), all harmless by the diffs or not decisive; exit-0 logs named `…_stopped_by_me_…`; §4 cites one log
  for numbers from two.
* **E5 (minor, cost model).** The 9.5·10⁶ blocks are priced at the whole-pair `N` rate although half of them are
  complement blocks; the arrow sample is drawn from a list that stores each arrow once (`T < U`).

No mathematical error was found in what 39 claims as proved; no computed number of 39 that I recomputed differs.

## Repair list

1. §0, §3 (condition 2), §6 (B) row (C), §7.2 (ii): replace "verified in a probabilistic evaluation form" by "hold
   modulo `P = 2³¹ − 1` at every block (rank certificates; a dimension argument, no randomness); over ℚ verified
   exactly in klrw at the sampled blocks; elsewhere the rational rows are reconstructions (heights ≤ 3) — the re-check
   with seed 4039 is modulo the same prime and does not test the reconstruction".
2. §1.4: "exact over ℚ" → "modulo `P`, lifted by rational reconstruction"; (C): "exactly the relation space over
   `F_P`; over ℚ the certificate gives `dim R = k − b`".
3. §3.3 and P39.c1: label "the same constants at all 8 value sets" as a consistency check of the code.
4. §7.2 (ii): correct the probability remark — its exception ("numerator divisible by `P`") is the failure mode of a
   wrong reconstruction.
5. §6 (A) (F1) and §7.1: write out the argument that `[AG_T]` is 26's combination from exact `G_T² = G_T`, `μ_W ≠ 0`
   and the certified family (Q2), so that no part of 35 is needed for the conclusion.
6. §6 (B): cite 35 in its post-R35b form (Thm 35.2′, Lemma 35.2″, Prop. 35.4′ (c′) correct under (H1), (H2′), 30 Thm
   30.1(d′)), and say that the conclusion does not depend on them.
7. §4′: cite 40 Thm 40.5 instead of 36 §6′; drop the caveat about transporting the complement idempotents and `λ_W`
   (an algebra isomorphism transports them).
8. §5 (g): add the undeclared exceptions of Q8; note that the `…_v2_stopped_by_me_…` verify logs end with exit 0 and
   are superseded.
9. §4: name both cost logs; price W blocks (`N` matrices) and complement blocks separately; note that
   `29_data/arrows_D6_w6.json.gz` stores each arrow once.
10. Condition 4: one line that `[t^h]E_T = 0` for `h > 24` is the length of 40 Thm 40.1 (the checks cover `h ≤ 24`).
11. (Optional) State Proposition A / Corollary A′ as what is proved now, and Proposition C as the closing step.

## What I did not check

* 39's exact klrw check of all 1278 complement idempotents (§3.5 (iii)) — only my sample (Q2, Q3(b)).
* 39's exactness state by state, `Ext(L, L)` and the non-support runs (`39_exact.py`) — not rerun.
* The content of 39's klrw sample logs beyond their exit status and the list of sampled first types.
* The count of simples from the root system (P39.a1), (F2), (F3′) [lit]; 26's combinations themselves (input to every
  computation, mine included).
* The (D) linear-form solve and the (C) random projection in detail (read, not re-implemented); the (W)/(D)/(C)
  certificate statistics at all blocks are taken from 39's logs (all hold), my independent relation checks are the
  klrw samples.
* The D_6 ω_6 timings (not re-measured).
* The basis theorem of KLRW algebras over `ℤ_(P)` (used in Proposition A for `dim B ⊗ F_P = b`) — I rely on the
  literature (the standard basis is defined over ℤ) without having checked the reference.

## Deviations from the rules (mine)

* At 00:19:43, for 3 s, five processes of mine ran at once (`R39_cost.py` started while `R39_static.py`, its control
  run and two klrw parts were running); limit 4. Memory stayed below 12 GB.
* Before the first decisive klrw run, a ≈ 5 min console test of `R39_klrw.py` (part 0 of 60, 8 blocks) ran outside the
  watchdog; it is not cited as evidence. The first sample file `klrw_sample_3939.json.gz` was written by a run of
  `R39_klrw_prep.py` without a log (under a minute; the file records its seed and the excluded first types).
* `R39_klrw_prep.py` got an optional `--exclude` argument (default unchanged) after it had written sample 3939;
  `R39_cost.py` was changed (symmetrised arrow list) after its first log, which is kept as
  `cost_sizes_v1_D6_arrows_not_symmetrised.log`. The first full `R39_terms.py` run was killed at 5 GB in its
  post-processing (after the decisive identity had printed); kept as `terms_A6_w3_v1_killed_mem_F1_postprocessing.log`,
  rerun with the lean version. My scripts were edited with `sed` / scripted replacements once (`R39_static.py`, before
  its decisive run); the report only with the Edit tool.
* Nothing else: no git command that changes anything, nothing under `klrw/` touched, no install, no `.c` file, no
  `_local` name, no web access, no `41_*` file read.

## Files

* Report: `proofs/R39_referee.md`. Predictions: `proofs/checks/R39_data/pred_R39.txt`.
* Scripts: `proofs/checks/R39_static.py` (structure, condition 3, exact `d²` membership, controls), `R39_injctl.py`
  (control of condition 3), `R39_terms.py` (condition 4, (F1), (F4), (H1), arrows, `[q²]C′`), `R39_klrw_prep.py` and
  `R39_klrw.py` (exact klrw samples), `R39_stage1.py` (stage-1 comparison), `R39_rerun39.py` (rerun of 39's stage-1
  scripts into my scratch), `R39_house.py` (housekeeping), `R39_heights.py` (heights of the reconstructed constants),
  `R39_cost.py` (sizes for the cost model).
* Logs: `proofs/checks/R39_logs/` (all decisive logs end with "# watchdog: exit 0"). Data: `proofs/checks/R39_data/`
  (`klrw_sample_3939.json.gz`, `klrw_sample_3940.json.gz`, `c2_A6_w3.json.gz`, `pred_R39.txt`). Scratch (rerun of 39's
  scripts): `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R39_parts/`.
