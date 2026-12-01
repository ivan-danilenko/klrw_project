# R26b — Referee report on `26_whole_states.md` §§7–12 (rounds 2 and 3): Theorem 26.12, Prop. 26.13, the D_5 ω_5 complex

## RESUME NOTES (referee; saved after every finished step)

* 2026-11-30 (start ≈ 08:45). Read: README_FOR_PROVERS; 26 in full (REVISION NOTES, RESUME NOTES, §§0–11; the file ends
  after §11 — **no §10.3 and no §12′ exist**, although §12's heading says "superseded by §12′ at the end of the file");
  R26 in full; 25 §0.0, §§2.6–2.7; 21 §1, §4 (Lemma 4.4); 24 §1, Prop. 24.1, Thm 24.2, Lemma 24.3; R23e rows 1–4; R24b §2.
* Code read: `26_koszul4.py` (construction of the D_5 ω_5 / sl_6 ω_3 Laurent complexes), `23_laur.py`, `R26_d2.py`, `alg.py`.
* Jobs of others at start (not touched): `27_qgroup_fast.py`, `26_fibre.py A5_w2` (watchdog 6 GB), `22_load_chunks.py` (8 GB).
* 08:56 `R26b_static.py` D_5 ω_5: all static checks pass (`R26b_logs/static_D5_w5.log`).
* 08:58 `R26b_d2.py` D_5 ω_5 started (460 sources, exact over the Laurent ring). `R26b_comb.py` (own `G_st`) validated.
* ≈09:05 report body (theory, §§1–3, §7) written.
* 09:12 d² DONE: 460 sources (400 uniform + 60 of complement type), 137 099 2-paths, exact over `ℚ[params^{±1}]`: 0
  failures; 358 stored idempotents `g² = g`; 400 components in `g_aAg_b` with degree `1 + o_a − o_b`; control fires
  (`R26b_logs/d2_D5_w5.log`). Complement trial (3 types) passes (`compl_D5_w5_trial.log`).
* 09:13 chained background job (one heavy job at a time): `R26b_compl.py` (all 76) → `R26b_full.py --arrows --products`
  (all 21 354 arrows, all 306 628 2-path products; chunks in scratchpad `R26b_full/`, resumable by rerunning) →
  `R26b_full.py --analyse`. Logs `R26b_logs/compl_D5_w5.log`, `full_D5_w5_products.log`, `full_D5_w5_analyse.log`.
  If interrupted: rerun the missing step(s) with the same command line (see the logs' first lines).
* Found in front 26's logs (not in the write-up): D_6 ω_6 completion stalled at 32 788 / 32 948 (P26.4 fails there), §7.
* 09:16 static checks of all other stored complexes: all pass (§5.1).
* 09:40 `R26b_compl.py` DONE, all 76 complements pass C0–C5 (`R26b_logs/compl_D5_w5.log`, 1630 s, 1.3 GB), §5.3.
  09:40 `R26b_full.py --arrows --products` started (chain continues with `--analyse`). Afterwards: queue for the other
  cases, script `…/scratchpad/R26b_queue_others.sh` (full checks A3_w2, D4_w1 (both files), A4_w2, D5_w1, A5_w2; compl +
  full for A5_w3 Laurent).
* 09:44 `--arrows` DONE: all 1630 stored idempotents `g² = g`; all 21 354 arrows `g_Tα = α = αg_U`, degree
  `1 + o_T − o_U`, 0 failures (`full_D5_w5_products.log`). Products (40 chunks) running.

* **10:32 STOPPED on the coordinator's request (machine shutdown).** State: `R26b_full.py --products` had finished
  **12 of 40 chunks** (91 992 of 306 628 two-path products; chunk pickles in the session scratchpad
  `…/scratchpad/R26b_full/kosz26L_D5_w5_chunk_0NN_of_040.pkl`, which a reboot may delete); `--analyse` (d² at ALL
  sources, ranks vs own `[q²]C′`, own Koszul recursion) **not run**; the queue for the other cases **not started**.
  The chained `--analyse` then started on the incomplete product set and stopped at its own assertion (`len(prod) == npaths`; log `full_D5_w5_analyse.log`, expected, not a finding). No job of mine is running. Everything else in this report is final.
* **Exact commands to resume** (from `proofs/checks`, one heavy job at a time; chunks already present are skipped):
  1. `python3 22_watch.py --mem-gb 6 --timeout 21600 --log R26b_logs/full_D5_w5_products2.log -- sage -python R26b_full.py 26_data/kosz26L_D5_w5.json.gz D 5 --products --chunks 40`
     (≈ 190 s per chunk, ≈ 3.2 GB; ≈ 2 h for 40 chunks if the scratchpad was cleared);
  2. `python3 22_watch.py --mem-gb 6 --timeout 10800 --log R26b_logs/full_D5_w5_analyse.log -- sage -python R26b_full.py 26_data/kosz26L_D5_w5.json.gz D 5 --analyse --terms 26_data/terms_D5_w5.json`;
  3. other cases, each `python3 22_watch.py --mem-gb 6 --timeout 14400 --log R26b_logs/full_TAG.log -- sage -python R26b_full.py 26_data/FILE CT RANK --arrows --products --chunks 20 --analyse --terms 26_data/terms_CASE.json`
     for (FILE, CT RANK, CASE, TAG) = (`kosz26_A3_w2.json`, A 3, A3_w2, A3_w2), (`kosz26L_D4_w1.json.gz`, D 4, D4_w1,
     D4_w1L), (`kosz26_A4_w2.json`, A 4, A4_w2, A4_w2), (`kosz26_D5_w1.json`, D 5, D5_w1, D5_w1), (`kosz26_A5_w2.json`,
     A 5, A5_w2, A5_w2), (`kosz26L_A5_w3.json.gz`, A 5, A5_w3, A5_w3L); and before the last one
     `python3 22_watch.py --mem-gb 6 --timeout 7200 --log R26b_logs/compl_A5_w3.log -- sage -python R26b_compl.py 26_data/kosz26L_A5_w3.json.gz 26_data/terms_A5_w3.json A 5 --seed 5`.
  4. Then fill the table in §6(ii) and §5.4 (done at 19:20).
* **17:02 RESUMED (coordinator: finish (1) D_5 ω_5 recomputation, (2) final verdicts + question 4, (3) final repairs; the
  other cases' full checks are not requested).** The 12 chunks survived. 17:03 started (background, one job):
  `--products` (remaining 28 chunks, log `full_D5_w5_products2.log`) then `--analyse` (log `full_D5_w5_analyse.log`,
  appended after the aborted 10:32 section). New facts read: front 26's fibre logs (D_5 ω_1 6 states, sl_6 ω_2 7 states), §7.
* 18:20 products DONE: all 306 628 two-path products over the Laurent ring (40 chunks; 4717 s, peak 4.99 GB;
  `full_D5_w5_products2.log`). 18:21 `--analyse` running (`full_D5_w5_analyse.log`, section starting 18:21).
* 18:24 D_5 ω_5 analysis DONE (§5.4): `d² = 0` at all 20 081 sources (exact, Laurent), ranks = own `[q²]C′` at all
  138 220 pairs, own Koszul recursion = stored counts at all 12 291 blocks. 18:25–18:40 the same full check for sl_4 ω_2,
  D_4 ω_1 (Laurent file), sl_5 ω_2, D_5 ω_1, sl_6 ω_2 (all pass, §5.5), complement idempotents of sl_6 ω_3 (117/117);
  18:44–19:18 full check of the sl_6 ω_3 Laurent file: all pass (`full_A5_w3L.log`).
* **19:20 FINAL. No job of mine is running. The report is complete.** (Not done, by decision: direct exactness at a D_5 ω_5
  state; full check of `kosz26_D4_w1.json` and of the p1 file — static checks only; sl_7 ω_3 not reproduced.)
---------------------------------------------------------------------------------------------------------------------------

## Verdict table

| statement | verdict |
|---|---|
| **21 Lemma 4.4** (the tool behind Thm 26.12(d)) | **Correct** (re-proved line by line, §2.1): a *linear* minimal resolution of *one* simple is the Koszul complex built from `B_0`, `B_1` and `μ: B_1 ⊗ B_1 → B_2` alone (`K_•e_c = ((qB)^!e_c)^*` of the quadratic part, acted on by the true `B`); no Koszulity, quadraticity or degree-1 generation of `B` is used; exactness in all internal degrees follows from linearity of the true resolution. 26's implementation computes exactly `K_h = ker(V ⊗ K_{h−1} → B_2 ⊗ K_{h−2})`. |
| **Theorem 26.12** | **Theorem — modulo the literature behind 25 Cor. 25.7 (refereed R25) and (F2), (F3) [lit] — after repairs R1–R5 (§4).** No step fails. As written: one false sentence (positivity *is* used, E1), the Laurent-ring → field passage missing (E2; closed here by Lemma R26b.2 + verified static facts), minor justifications (E4, E5, E7, E8). Hypothesis list complete otherwise: occurrence of every simple and (S) are not used; char 0 only through Cor. 25.7. |
| **Prop. 26.13** | (a) **theorem for every minuscule pair** (only (F3) and indecomposability of `Ae_{s_c}`); (b) **theorem after E4**; (c) **theorem after E5**. Unconditional (mod lit + exact computation, no (S)) for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, D_6 ω_1, sl_6 ω_3, D_5 ω_5; for sl_7 ω_3 and the thresholds only for the whole types. |
| **§9 D_5 ω_5** | **The stored file (every non-zero specialisation, any field ⊇ ℚ) is the minimal resolution of `L` — a theorem given Cor. 25.7, (F2), (F3) and klrw's products; every computation it needs is now reproduced independently and completely** (R26: types, `C′`, (F4), terms; R26b: all 76 complement idempotents, all 21 354 arrows, all 1630 `g²=g`, `d² = 0` at all 20 081 sources exactly over the Laurent ring, `rank B_1⊗B_1→B_2 = [q²]C′` at all 138 220 pairs, own Koszul recursion = stored counts at all 12 291 `(T,h)`). Direct exactness at a state: not done. |
| **§8 sl_6 ω_3** | §8.1: fine as an observation, one mis-attribution (E6). §8.2 Laurent complex: see §5.5 / §6(ii). §8.3: front 26's fibre results now exist (D_5 ω_1, sl_6 ω_2) — exact at the sampled non-support states only (§7). |
| **§10 sl_7 ω_3** | Terms (191 770) = a theorem **given (S)** and the exact combinatorics; not reproduced by any referee; (S) removable by building the 1278 complement idempotents (§6(iii)). |
| **Status discipline of §§7–12** | Predictions timed and failures kept in rounds 1–2. Defects: E1 (positivity overclaim); E3 (§12′, §10.3 missing; §12 outdated; **the D_6 ω_6 completion failed — P26.4 — and is not reported**); E9. |

---------------------------------------------------------------------------------------------------------------------------

## 1. Errors, ranked by severity

No fatal error. Nothing claimed as computed was found wrong (§5). The errors are in one overclaim, one missing argument
(Laurent ring vs field), and status/presentation.

* **E1 (moderate, status; §7.1 after the proof).** "**No appeal to Webster's positivity theorem or to (S) is needed for
  (a)–(d) once the idempotents are explicit**" is **false for positivity**. Part (b) transfers linearity from Webster's
  normalisation to the family's by 24 Lemma 24.3, whose step 3 *is* positivity of Webster's normalisation (24 Thm 24.2),
  and Cor. 25.7 itself is proved from Thm 24.2 (25 §2.7 step 4). Correct statement: *(S) is not used; positivity
  (Thm 24.2, char 0) is used in (b) (hence in (c), (d)) through Cor. 25.7 and Lemma 24.3; (a) uses neither.* The
  theorem's own header (citing Cor. 25.7 and Lemma 24.3) is right; only this sentence overclaims.
* **E2 (moderate, missing argument; §7.1 Setting vs §§8.2, 9.1).** Theorem 26.12 is stated over a field `κ` of
  characteristic 0; the D_5 ω_5 and sl_6 ω_3 complexes are stored over `ℚ[params^{±1}]` (relations and Koszul spaces
  computed at parameters 1, Laurent monomials added by a potential), and §9.1 concludes "by Theorem 26.12(d) this complex
  **is** the minimal projective resolution". What the Laurent object means and why every specialisation is the minimal
  resolution is not argued anywhere in 26. **Closed here**: Lemma R26b.2 (§2.4) + the static fact (checked, §5.1) that
  every stored component is a *rational* multiple of one arrow element per type pair, so the generator matrices are
  the same rational matrices at every parameter point. Repair R2: add the lemma and the statement of §6(ii).
* **E3 (moderate, status discipline).** §12's heading says "[superseded by §12′ at the end of the file]" — there is no
  §12′; §10.0 announces §§10.3 (D_6 ω_6), 10.4, 10.5 — none exists; §12 still lists "D_5 ω_5 products, assembly and types
  JSON" as pending although §9.1 reports them done. A reader looking for the current status of round 3 finds it only
  scattered over REVISION NOTES, RESUME NOTES and §9.1. And the one prediction of §10.0 whose outcome is now in the logs
  — the D_6 ω_6 completion — **failed** (completion stalled at 32 788 of 32 948, §7) and is not reported (the run ended
  at 08:02, after the 07:53 hand-back, so this is an omission of the hand-back, not a suppression; but it must be
  entered). Repair R3: write §12′ (or update §12) — §§6, 7 below can be used.
* **E4 (minor, gap in a proof; Prop. 26.13(b)).** "`⊛` is an exact contravariant auto-equivalence of finite-dimensional
  graded modules, so `Ext^k(X, Y) ≅ Ext^k(Y^⊛, X^⊛)`" — this gives the statement for Yoneda Ext *in the subcategory of
  finite-dimensional modules*, which is not a priori the `Ext_A` (projective resolutions in `A`-gmod) that Cor. 25.7 and
  Thm 26.12 use. The statement is true; proof: for a right module `M` and left `X`, `Ext^k_A(X, D M) ≅ D Tor^A_k(M, X)`
  (adjunction, `D` exact); with `Y` finite-dimensional, `Y = D(DY)`, so `Ext^k_A(X, Y) ≅ D Tor_k^A(DY, X) ≅
  Ext^k_{A^{op}}(DY, DX)`, and `⋆` identifies right with left modules: `= Ext^k_A(Y^⊛, X^⊛)` (graded version identical).
* **E5 (minor, gap in a proof; Prop. 26.13(c), complements).** The proof shows `{V : g L_V^⊛ ≠ 0} = H(A⋆(g))` (head
  types) and then uses `H(A⋆(g_s)) = H(Ag_s)`, which for a non-primitive `g_s` is not justified ("`A⋆(g_s)` is an
  indecomposable summand" is said only for whole `s`). Repair: use `g = e_s` (`⋆(e_s) = e_s`, and `H(Ae_s) = H(Ag_s)`
  because `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s`); then `⋆` permutes `H(Ag_s) = {U} ∪ {T : c_T > 0}` exactly as claimed.
* **E6 (minor, mis-attribution; §8.1 last sentence).** "by Theorem 26.12(d) both are minimal resolutions of `L`, hence
  isomorphic" — Theorem 26.12 is about 26's Koszul complex only. Front 21's minimal model is the minimal model of the
  *brane*; it is a resolution of `L` because (and only as far as) the sl_6 ω_3 brane is one, which is 22 §R3.8's claim
  (at parameters 1, given computed inputs; its input "`D² = 0` re-checked from the file by the loader" was still running —
  slices 0, 1 of 8 passed — when this report was written). Repair: cite 22 §R3.8 for front 21's half.
* **E7 (minor; Thm 26.12(b) proof).** "it is 0 because `P_0 = P'_c` with `L` in degree 0 in both normalisations" — the
  value of the constant is irrelevant (a global shift does not affect linearity), and "`L` in degree 0 in both
  normalisations" presupposes that the constant is 0. Repair: delete the clause, or say "a global constant shifts every
  summand equally, so linearity transfers".
* **E8 (minor, hypothesis bookkeeping; §7.1).** (i) (a)–(c) need only (F1)–(F4); (F5), (F6) enter only in (d) — this is
  exactly how D_6 ω_1 and sl_7 ω_3 (no complex) are used, so say it. (ii) (F1)'s content is `[q^{≤0}]C′ = I` and symmetry
  (non-negativity of the higher coefficients is automatic for a `dim_q Hom`). (iii) For complements, "`Ag_s = Ag_U ⊕
  ⊕_T(Ag_T)^{c_T}`" needs the `ε_T` for *different* `T` to be orthogonal; the code checks only `g_U² = g_U` and
  `g_U ε = ε g_U = 0` for `ε = Σ_T ε_T`. It is automatic in characteristic 0 (idempotents with idempotent sum are
  orthogonal: compare trace = rank on each finite-dimensional graded piece of `Ae_s`); one sentence. (iv) (F3): that
  KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` is `Ae_{s_c}` (κ = (0, N) places the reds at the two ends; `i_λ` a reduced path = a linear
  extension of the heap) deserves one line; and "head" only needs `L` to be a quotient of `Ae_{s_c}`, since (F1) makes
  `P'_c` indecomposable.
* **E9 (minor, status; §7.2 "Consequence", §10.2).** "the totals by `h` are palindromic unconditionally" — true for the
  *true* Ext table (Cor. 25.7 + Prop. 26.13(b), `⋆` a bijection), but the *computed* totals of sl_7 ω_3 equal the true ones
  only if the 1278 complement classes are right, i.e. given (S). So for sl_7 ω_3 the palindromic completion of the totals
  above `h = 13` is also "given (S)".

---------------------------------------------------------------------------------------------------------------------------

## 2. Theorem 26.12, line by line (question 1)

### 2.1 The tool: 21 Lemma 4.4 (question 1(a))

Setting: `B = ⊕_{m≥0}B_m` locally finite over `κ`, `B_0 = ∏_T κe_T`, `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`,
`K_h = ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}`; `L = L_c`.

(a) *checked.* `P_h ⊗_B B_0 ≅ Tor_h^B(B_0, L)` for the minimal resolution (graded Nakayama; `B` locally finite, bounded
below, `B_0` semisimple). Normalised bar complex `B_+^{⊗h} ⊗_{B_0} L`: homological degree `h` lives in internal degrees `≥ h`;
its degree-`h` part is `V^{⊗h}e_c`; the degree-`h` part of `B_+^{⊗(h+1)}` is 0. The differential `Σ_i ±μ_{i,i+1}` (the last
factor acts on `L` by 0, the first is killed by `B_0 = B/B_+`) maps `V^{⊗h}` into `⊕_i V^{⊗(i−1)} ⊗ B_2 ⊗ V^{⊗(h−i−1)}` — the
summands are distinct (position of the degree-2 factor), so the kernel is `⋂_i ker μ_{i,i+1} = K_he_c`. Hence
`#{degree-h generators of P_h at T} = dim e_TK_he_c`, and no generator has degree `< h`. ✔.

(b) *checked.* If `P_•` is linear, `E_h := (P_h)_h` are the generators and `P_h = B ⊗_{B_0} E_h`. `d(E_h) ⊂ (P_{h−1})_h =
V ⊗ E_{h−1}`. `d|E_h` is injective for `h ≥ 1` (a cycle of internal degree `h` in homological degree `h` bounds an element of
`(P_{h+1})_h = 0`). Iterating (`V ⊗_{B_0} −` is exact) gives `j_h : E_h ↪ V^{⊗h}e_c`. `d² = 0` on `E_h` says
`(μ ⊗ id)(id ⊗ d)d(e) = 0` in `B_2 ⊗ E_{h−2}`, hence (as `E_{h−2} ↪ V^{⊗(h−2)}`) `j_h(e) ∈ R ⊗ V^{⊗(h−2)}`; with
`j_h(E_h) ⊂ V ⊗ j_{h−1}(E_{h−1})` and induction, `j_h(E_h) ⊂ K_he_c`; equality by (a). The differential on generators is
"peel off the first letter". ✔. **Nothing uses that `B` is Koszul, quadratic or generated in degree 1**: the complex is
`B ⊗_{B_0} K_•e_c` with `K_•e_c = ((qB)^!e_c)^*` determined by the *quadratic part* `qB = T_{B_0}(V)/(R)`, while the
algebra acting is the true `B` (so `P_h` involves all of `B_{≥3}`).

**Exactness in high internal degrees (the question in 1(a)).** It is automatic, and here is the argument: let `P_•` be the
true minimal resolution. If it is linear (Thm 26.12(b)), (b) gives an isomorphism of complexes `P_• ≅ B ⊗_{B_0} K_•e_c`
(the generator spaces are identified with `K_he_c` compatibly with the maps `E_h → V ⊗ E_{h−1}`, and the differential is
determined by these maps and the `B`-module structure). `P_•` is exact in every internal degree, hence so is the Koszul
complex. There is no gap: the only input is linearity of the *true* resolution, which is Cor. 25.7 (transferred in (b)).

**What is implemented** (`26_koszul4.py`, `assemble`): unknowns at `(T0, h)` are pairs (arrow `T0→T1`, basis vector `i` of
`K_{h−1}(T1)`); every basis vector of `K_{h−1}(T1)` is stored in coordinates over `V ⊗ K_{h−2}`; the equations are the
`B_2 ⊗ K_{h−2}` coordinates of `Σ x_{(T0T1),i} Σ_{((T1T2),j)} v^{(i)}_{(T1T2),j} α_{T0T1}α_{T1T2}`. That is exactly
`K_h = ker(V ⊗ K_{h−1} → B_2 ⊗ K_{h−2})`, which equals `(V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)})` because `K_{h−2} ↪ V^{⊗(h−2)}` and
tensoring over the semisimple `B_0` is exact. Products and kernels at parameters 1, exact over `ℚ` (sage). ✔.

### 2.2 The proof of (a)–(d)

* **(a)** ✔. Indecomposability from `End(P'_T)_0 = κ` (`[q^0]C′_TT = 1`), non-isomorphism from `[q^{≤0}]C′_{TU} = 0`
  (an isomorphism of degree `k` and its inverse of degree `−k` cannot both have degree `≥ 1`); graded Krull–Schmidt holds
  (finitely many states; each `e_sAe_t` bounded below with finite-dimensional pieces, so `End_0` of a f.g. graded module is
  finite-dimensional); distinct types have distinct heads; (F2) (KIHRT `tilde-iso`: `K_0(T̃) ≅ U_q^− ⊗ V(ω) ⊗ V(ω*)`, rank
  = number of indecomposable projectives up to shift) gives completeness. For complements, (F1) is a statement about the
  explicit modules `Ag_U⟨N_s⟩`: it is computed from `[P'_U] = m_s − Σ_T c_T b_T`, which holds *because the idempotents
  are explicit* (`Aε_T ≅ (P'_T)^{c_T}` via `x ↦ (xb_j)_j`, inverse `(y_j) ↦ Σ y_jN_{ji}a_i`, `N = M^{−1}`; shift
  `−deg b_j = o_T − N_s`, i.e. balanced degree 0 ✔; orthogonality E8(iii)). This is the precise answer to 1(b):
  **indecomposability and pairwise non-isomorphism of the 76 complement summands are proved, not assumed** — from the
  exact Gram data (reproduced by R26) *plus* the explicit idempotents realising the `K_0` classes (verified here, §5.3).
  Without the idempotents they would rest on (S) (Lemmas 26.7–26.8).
* **(b)** ✔ with E7. Cor. 25.7 gives linearity in Webster's positive normalisation `c^W`. The family's offsets `o` are a
  positivity normalisation by (a), with symmetric arrow relation (`C′` symmetric: Lemma 26.1 is symmetric and the
  complement classes are bilinear combinations). 24 Lemma 24.3 needs symmetry in *one* of the two normalisations (here
  `o`) and positivity in both (here `c^W` by Thm 24.2): `c^W − o` is constant on each component of the arrow quiver of `o`.
  **(F4) is used exactly here**: on a disconnected quiver different constants on different components could turn a
  linear complex non-linear. The constant itself is irrelevant (E7).
* **(c)** ✔ (= Lemma 26.6; R26 checked signs). Uses (F3) to know which column (`c`) and that `dim_q Hom(P'_T, L) = δ_{Tc}`;
  `P_•` bounded by Cor. 25.7 (length `2N`).
* **(d)** ✔. Morita: `F = Hom_A(⊕P'_T, −)` identifies `A`-gmod with `B`-gmod, `B = End(⊕P'_T)^{op} = ⊕_{T,U} g_TAg_U` with
  `A`'s product (precomposition with right multiplication by `b ∈ g_UAg_V` acts on `g_VM` by left multiplication, so
  `F(M) = ⊕ g_TM` as a left `B`-module and `F(P'_T) = Be_T`). `V = B_1` by (F5); `R` by (F6); the recursion of (F6)
  computes `K_he_c` (§2.1). Back in `A`, `B ⊗_{B_0} K_he_c = ⊕_T P'_T⟨h⟩ ⊗ e_TK_he_c` and the Koszul differential is right
  multiplication by the first letter — exactly the stored convention ("component `a → b` is right multiplication").
  Gradings: `Hom(P'_T⟨h⟩, P'_U⟨h−1⟩)_0 = (g_TAg_U)_{1+o_T−o_U}` ✔ (checked on all stored arrows of every file, §§5.4–5.5).

### 2.3 Question 1(c), 1(e): the role of (F3), (F4) and completeness of the hypothesis list

* **(F4)** is used only in (b) (Lemma 24.3). **(F3)** is used in (b) (to start at `P_0 = P'_c`), in (c) (the column `c`),
  in (d) (`K_0 = κe_c`) and in Prop. 26.13(a). Both are needed.
* **Hidden hypotheses?** (i) *Every simple occurs in the resolution*: not used anywhere in Thm 26.12 (Lemma 4.4 is for the
  whole `B`; types with `E_U = 0` simply carry no summand). Prop. 26.13(b)'s "`k_U = 0`" needs `E_U ≠ 0`, as stated.
  (ii) *(S)*: not used, once the complements are explicit idempotents (true for D_5 ω_5, sl_6 ω_3). (iii)
  *Characteristic 0*: used through Cor. 25.7 (positivity, 24 Thm 24.2) — nothing beyond what 25 needs; E8(iii)'s
  orthogonality argument also uses char 0 but can be replaced by an explicit check. (iv) *Laurent ring vs field*: not
  addressed (E2) — closed in §2.4. (v) *Positivity*: used (E1).

### 2.4 The Laurent ring, and a certificate that does not trust the Koszul linear algebra

**Lemma R26b.2 (certificate) [proved here].** Let `κ` be a field of characteristic 0, parameters in `κ^×`, and let a family
satisfy (F1)–(F4) (so Thm 26.12(a)–(c) hold). Let `X` be a complex with `X_h = ⊕_T P'_T⟨h⟩ ⊗ E_h(T)` (finite-dimensional
`E_h(T)`), `X_0 = P'_c`, such that
1. every component `P'_T⟨h⟩ → P'_U⟨h−1⟩` is right multiplication by an element of `B_1(T, U) = (g_TAg_U)_{1+o_T−o_U}`;
2. `d² = 0`;
3. for `h ≥ 1` the generator maps `ι_h : E_h → ⊕_U B_1(T,U) ⊗ E_{h−1}(U)` (coefficients of the components in a basis of
   `B_1`) are injective;
4. `dim E_h(T) = [t^h]E_T(t)` of (26.6) for all `T, h`.

Then `X ≅ P_•`, the minimal graded projective resolution of `L`.
*Proof.* As in §2.1(b), 1–3 give injective `j_h : E_h → V^{⊗h}e_c` with image in `K_he_c` (induction on `h`; `d² = 0` puts
the first two letters into `R`). By Lemma 4.4(a) and Thm 26.12(b),(c), `dim e_TK_he_c = [t^h]E_T`, so 4 forces
`j_h(E_h) = K_he_c`, i.e. `X` is the Koszul complex, which is `P_•` by Lemma 4.4(b). ∎
*Use.* The lemma needs neither the computed `R` nor the computed Koszul spaces to be right: only `d² = 0` (exact), the
components in `B_1`, injectivity (finite rank computations) and the counts (26.6) (exact combinatorics).
**Specialisations.** For the stored Laurent complexes: if every component over the type pair `(T, U)` is `c_{xy} · α_{TU}`
with `c_{xy} ∈ ℚ` and one Laurent element `α_{TU}` whose basis coefficients are Laurent *monomials* (so `α_{TU}(p) ≠ 0` for
every `p ∈ (κ^×)^m`), then `ι_h(p) = ι_h(1)` for every `p`, `d²(p) = 0` follows from `d² = 0` over `ℚ[params^{±1}]`, and
`dim B_1(T,U) = [q^1]C′_{TU} = 1` is parameter-free; the family itself specialises (whole `g_T` are products of
divided powers; for a complement `a_ib_j = λ_{ij}g_T` with `λ_{ij}` a Laurent monomial, so `M(p)` is invertible and
`g_U(p)` realises the same `K_0` class), and the identities `g_Tα = α = αg_U` hold over the Laurent ring; so the lemma
applies at **every** point `p` of every field `κ ⊇ ℚ` (and over `ℚ(params)`). For D_5 ω_5 all of this is verified (§5.1: 318 706 / 318 706 components have a rational ratio to
the arrow of their pair; one monomial per basis key; injectivity at all 9160 `(T, h)` blocks).

---------------------------------------------------------------------------------------------------------------------------

## 3. Proposition 26.13 (question 2)

* **(a) `L^⊛ ≅ L`** ✔. `⋆(e_{s_c}) = e_{s_c}`, so `e_{s_c}L^⊛ = D(e_{s_c}L)`; `e_{s_c}L = ⊕_j Hom(P'_c, L⟨j⟩)` is concentrated in
  degree 0 (`P'_c` is the projective cover of `L`, (F1)+(F3)); so `L^⊛` (simple) is a degree-0 quotient of `P'_c`, i.e. `L`.
  `End(L) = κ` is not even needed. **This holds for every minuscule pair**: it uses only that `L` is a quotient of
  `Ae_{s_c}` (KIHRT Lemma 7.3) and that `Ae_{s_c}` is indecomposable (true whenever `s_c` is whole — in all computed cases —
  or, more simply, replace "projective cover" by "`L` is the head of `Ae_{s_c}`", which is what KIHRT gives for `T^+` and
  pulls back when `Ae_{s_c}` is indecomposable). It replaces 25's computed normalisation `k = 0` (R25 E2) by a proof
  (modulo (F3) and indecomposability of `Ae_{s_c}`).
* **(b)** ✔ after E4. The displayed chain is right: CY (any grading of `L`: both sides shift together), `⊛`-duality of Ext
  (E4), (a), linearity in the family's normalisation (Thm 26.12(b)); taking `j = h` with `E_{U,h} ≠ 0` gives `k_U = 0`, then
  `E_{U,h} = E_{U^⋆,2N−h}` for all `h`. Remark: the identity `E_{U,h} = E_{U^⋆,2N−h}` holds in *any* positivity
  normalisation in which the resolution is linear (Webster's included, by Cor. 25.7 alone); only "`k_U = 0`" depends on
  placing `L` in degree 0 of the same normalisation.
* **(c)** ✔ after E5. Whole types: `A⋆(g_s)` is an indecomposable summand of `Ae_s ≅ ⊕ Ag_s⟨·⟩`, so `≅ Ag_s⟨k⟩`, and
  `{V : V^⋆ ∈ H(Ag_s)} = H(A⋆(g_s)) = {U}` gives `U^⋆ = U`. This uses no computation beyond wholeness and holds for **every
  whole type of every minuscule pair** (occurring or not). Complements: with `e_s` (E5), `⋆` permutes `H(Ag_s) =
  {U} ∪ {T : c_T > 0}`; induction along the order of Algorithm 26.9.
* **In which cases unconditional** (= modulo Cor. 25.7, (F2), (F3) [lit] and the exact computation of the family; no (S)):
  every family all of whose types are whole or explicit complements: **sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1,
  D_6 ω_1** (all whole) and **sl_6 ω_3, D_5 ω_5** (explicit complements). There: every type is `⋆`-fixed, `L_U^⊛ ≅ L_U`
  (no shift) for every type (all occur), Ext palindromic about `t^N` type by type, and (S) holds for every simple of the
  block. **sl_7 ω_3, D_6 ω_6, E_6 ω_1, sl_8 ω_4**: unconditional for the whole types (`U^⋆ = U`; and the *true* Ext of a
  whole type is palindromic once it occurs), complements given (S).

---------------------------------------------------------------------------------------------------------------------------

## 4. Final repair list for the fixer (edits to `26_whole_states.md`; Theorem 26.12 is a theorem after R1–R5)

Ranked by importance. None changes a number.
* **R1 (E1, moderate).** §7.1 after the proof: replace "No appeal to Webster's positivity theorem or to (S) is needed for
  (a)–(d) once the idempotents are explicit" by "(S) is not used. Webster's positivity (24 Thm 24.2) is used in (b) —
  inside Cor. 25.7 and in Lemma 24.3, which needs Webster's normalisation to be positive — hence in (c), (d); (a) uses
  neither." Add Thm 24.2 to the sources in the theorem's header.
* **R2 (E2, moderate).** State Theorem 26.12 over a field `κ ⊇ ℚ` at a parameter point `p ∈ (κ^×)^m`; add the certificate
  Lemma R26b.2 and the specialisation paragraph (§2.4 here); restate §§8.2, 9.1 (and §0) as "for every `κ ⊇ ℚ`, every
  `p ∈ (κ^×)^m` and over `ℚ(params)`, the specialisation of the stored file is the minimal graded projective resolution of
  `L` over `A_p`" — with the static facts this needs (one Laurent monomial per basis key; every component a *rational*
  multiple of one arrow per type pair), verified for every stored file in R26b §5.1.
* **R3 (E3, E9; status — moderate).** Write §12′ (current status) and §10.3: (a) **P26.4 failed for D_6 ω_6** — the
  completion stalled at 22 764 + 10 024 = 32 788 of 32 948 types, 38 candidates with `d ≥ 2` left
  (`26_logs/canonfast_D6_w6.log`); the terms run on the incomplete family aborted at `h = 5` on its negative-coefficient
  check (`thresh_D6_w6.log`); `f4_D6_w6` was killed at 8 GB; record this as a failed prediction in §10.0's table, and G3
  (≤ 2-defect candidate set) as refuted-as-sufficient for D_6 ω_6. (b) The §8.3 fibre results, worded as in R26b §7:
  *exact* at the 8 sampled non-support states (D_5 ω_1: 4, sl_6 ω_2: 4); at the 5 cup states the binomial pattern is only
  necessary, and at the 3 sl_6 ω_2 cup states the negative control was not detected. (c) "Totals palindromic
  unconditionally" (§7.2 Consequence, §10.2): for the *computed* sl_7 ω_3 totals this is "given (S)". (d) Remove "§12
  superseded by §12′" or supply §12′; drop the finished D_5 ω_5 items from §12's "pending" list.
* **R4 (E4, E5; minor).** Prop. 26.13(b): justify `Ext^k_A(X,Y) ≅ Ext^k_A(Y^⊛, X^⊛)` by `Ext^k_A(X, DM) ≅ D Tor^A_k(M, X)`
  (not by "auto-equivalence of finite-dimensional modules"). (c): for complements use `e_s` (`⋆(e_s) = e_s`,
  `H(Ae_s) = H(Ag_s)`), not `g_s`.
* **R5 (E7, E8; minor).** (b)'s proof: delete "it is 0 because `P_0 = P'_c` …" (a global constant is harmless). Say that
  (a)–(c) need (F1)–(F4) only. State (F1) as "`[q^{≤0}]C′ = I`, `C′` symmetric". One sentence: the `ε_T` of different `T`
  are orthogonal (char 0: idempotents with idempotent sum are orthogonal, trace = rank gradewise) — or check it. One line
  identifying KIHRT's `P^{(0,2ρ^∨)}_{i_λ}` with `Ae_{s_c}`.
* **R6 (E6; minor).** §8.1 last sentence: front 21's minimal model resolves `L` because the brane does (22 §R3.8, at
  parameters 1), not by Theorem 26.12(d).
* **R7 (labels, after R26b).** §9.1 / §0 / §7.3: D_5 ω_5 — "the stored file is the minimal resolution: theorem given
  Cor. 25.7, (F2), (F3) [lit] and the correctness of klrw's products; every computation it uses was reproduced
  independently (types, `C′`, (F4), terms: R26; complement idempotents, all arrows, `d² = 0` at all sources, `rank B_1⊗B_1 →
  B_2`, all Koszul spaces: R26b)". Likewise the other stored files according to the table of R26b §6(ii).
* **R8 (sl_7 ω_3; optional but cheap).** Keep "given (S)"; add that building the 1278 complement idempotents (no arrows,
  no products of 2-paths) would remove (S) from the sl_7 ω_3 terms (Thm 26.12(a)–(c) needs only (F1)–(F4)).
* Optional: state Prop. 26.13(a) for every minuscule pair (it uses only (F3) and indecomposability of `Ae_{s_c}`); it
  turns 25's computed `k = 0` (R25 E2) into a proof wherever `s_c` is whole.

---------------------------------------------------------------------------------------------------------------------------

## 5. Verified independently (question 3; scripts `checks/R26b_*.py`, logs `checks/R26b_logs/`)

All scripts are the referee's. They import nothing from `26_*` / `23_*`; klrw is used read-only through `alg.py` (klrw
products of basis terms; the stored Laurent monomials are carried as exponent vectors — own bookkeeping, `R26b_d2.Lau`);
the combinatorics (`G_st`, bijections, reduced words) is own code (`R26b_comb.py`, validated: whole and complement
`C′_UU`, 40 arrow and 40 non-arrow pairs of D_5 ω_5 against the stored data). Front 26's stored files are read only.
The checks are independent of 26's code, **not of klrw** (as for every earlier referee).

### 5.1 Static checks of every stored complex (`R26b_static.py`; no product)

| file | summands by `(T,h)` = `terms_CASE.json` | ends `P_0 = P_{2N}` = cover; Ext palindromic per type | components: level, target state, one monomial per basis key | every component = rational × one arrow element per type pair | generator maps `ι_h` injective (all `(T,h)` blocks; `p = 1` and random, two primes) |
|---|---|---|---|---|---|
| `kosz26_A3_w2.json` (sl_4 ω_2) | 0 mismatches (100) | yes; 34/34 | ok | 432/432 | 85/85 |
| `kosz26_D4_w1.json`, `kosz26L_D4_w1.json.gz` | 0 (554) | yes; 124/124 | ok | 3888/3888 (both) | 436/436 (both) |
| `kosz26_A4_w2.json` (sl_5 ω_2) | 0 (692) | yes; 143/143 | ok | 4847/4847 | 489/489 |
| `kosz26_D5_w1.json` | 0 (2854) | yes; 449/449 | ok | 27217/27217 | 2065/2065 |
| `kosz26_A5_w2.json` (sl_6 ω_2) | 0 (4273) | yes; 561/561 | ok | 43054/43054 | 2461/2461 |
| `kosz26L_A5_w3.json.gz` (sl_6 ω_3) | 0 (12366) | yes; 1120/1120 | ok | 170887/170887 | 5430/5430 |
| **`kosz26L_D5_w5.json.gz`** | **0 (20108; by `h` as P26.3)** | **yes; 1630/1630 occur** | **ok** | **318706/318706 (21 354 arrow pairs = all pairs with `[q^1]C′ = 1`)** | **9160/9160** |

(`terms_CASE.json` is front 26's; R26 reproduced every one of these Ext tables type by type with its own code, so
column 2 compares the stored complexes with independently confirmed (26.6).) Column 5 has a consequence beyond
bookkeeping: the matrices of `ι_h` are the *same rational matrices at every parameter point* (no Laurent monomial in any
ratio), which is what makes Lemma R26b.2 applicable at every specialisation (§2.4).

### 5.2 D_5 ω_5: `d² = 0` on a random sample, exactly over `ℚ[params^{±1}]` (`R26b_d2.py`, log `d2_D5_w5.log`)

460 sources (400 uniform among the 20 081 summands with `h ≥ 2` and a 2-path, seed 2026, + 60 of complement type; every
`h = 2…18` represented), **137 099 two-paths, every target coefficient zero over `ℚ[params^{±1}]`** (58 742 klrw basis
products). The stored idempotents of the 358 types met: `g² = g` exactly. 400 random components of these sources: `g_a·c =
c = c·g_b` and every term of q-degree `1 + o_a − o_b` (`o = N` of the summand's state). Negative control (one component
doubled): non-zero at 17 targets. 850 s, 2.3 GB.

### 5.3 D_5 ω_5: the 76 complement idempotents, all of them (`R26b_compl.py`, log `compl_D5_w5.log`)

For every complement `U` (source state `s`, stored idempotent `g_U`), at a random rational parameter point for ranks, exact
Laurent arithmetic for identities:
| check | result |
|---|---|
| C0: `c_T := [q^0]⟨b_T, m_s⟩` (own series) for all earlier types; stored combination of `U` = `m_s − Σ_{T<U} c_T b_T` | **76/76**; 329 subtracted pairs `(U, T)`, all `c_T = 1` (= 26's "329 multiplicities") |
| C1: `g_U² = g_U` (Laurent); `g_s g_U = g_U = g_U g_s` for the referee's own divided-power `g_s` | **76/76** |
| C2: `dim(g_sAg_s)_d = 0` for every even `d < 0` down to the lowest degree of `e_sAe_s` (32 non-empty negative degrees tested), `dim(g_sAg_s)_0 = [q^0]G_ss = 1 + Σ c_T²`, from **all** KLRW basis elements of those degrees (own reduced words) | **76/76** |
| C3: `dim(g_UAg_U)_0 = 1` — `P′_U` non-zero and indecomposable, read in `A` directly | **76/76** |
| C4: for each subtracted `T`: `dim(g_sAg_T)_{bal 0} = dim(g_TAg_s)_{bal 0} = c_T`, and `g_U` kills both spaces (no degree-0 map between `P′_U` and `P′_T` either way) | **329/329** |
| C5: `dim(g_UAg_U)_2 = [q^2]C′_UU` (10–12; `(g_sAg_s)_2` = 46–88 = `[q^2]G_ss`) | **76/76** |

So the complement summands are what 26 says they are, checked in `A` and not only through the `K_0` bookkeeping. (For
whole types with a run of length 3 — 315 types — the offset `N_s = 3` is right for any idempotent of the form
`x^aψ_{w_0}` with `∂_{w_0}(x^a) = 1`, since `ψ_{w_0}·x^aψ_{w_0} = ψ_{w_0}` puts an element of degree `−2N_s` into `Ag`;
the arrows and degrees of §5.2/§5.4 confirm the offsets in use.)

### 5.4 D_5 ω_5: full independent recomputation of the degree-1 and degree-2 data (`R26b_full.py`)

Own product loop, exact over `ℚ[params^{±1}]`; the arrow elements are the stored ones (one per type pair, §5.1 S4).
Logs `full_D5_w5_products.log` (arrows, 10:32 stop), `full_D5_w5_products2.log` (products), `full_D5_w5_analyse.log`
(section from 18:21).

| check | result |
|---|---|
| all 1630 stored idempotents `g_T² = g_T` (exact) | **1630/1630** |
| all 21 354 arrows: `g_Tα = α = αg_U` exactly, every term of q-degree `1 + o_T − o_U` — (F5) for every arrow | **21 354/21 354** |
| all 306 628 two-path products `α_{TU}α_{UW}` over `ℚ[params^{±1}]` (341 724 klrw basis products, 40 chunks, 3056 s + 4717 s, ≤ 5.0 GB) | done |
| **A1: `d² = 0` at every source** (all 20 081 summands with `h ≥ 2`; 5 876 518 component 2-paths), exact over `ℚ[params^{±1}]`, from the stored ratios and my products | **0 non-zero**; control (one component doubled) non-zero |
| **A2: `rank(B_1 ⊗ B_1 → B_2)(T, W) = [q^2]C′_{TW}`** (my series) at every pair with a 2-path (rank mod `p = 2^31−1` at a random point; rank ≤ `dim B_2 = [q^2]C′`, so equality certifies it) | **138 220/138 220**; `Σ = 145 623` (= 26's `Σ dim B_2`) — `B_2` is generated by `B_1` everywhere |
| **A3: own Koszul recursion** `K_h(T) = ker(V ⊗ E_{h−1} → B_2 ⊗ E_{h−2})` (stored `E` as bases, my products, mod `p` at a random point) vs the stored number of summands, every `(T, h)`, `h = 1…21` | **12 291 blocks, 0 mismatches; `K_21 = 0`** |

*Meaning.* With §5.1 (injectivity, counts = (26.6) as reproduced by R26) and §5.3 (complements), every hypothesis of
Lemma R26b.2 is now verified **by referee code, completely, not by sampling**: components in `B_1` (all arrows), `d² = 0`
(all sources), injective generator maps, counts. A2 + A3 also show, independently of the lemma, that 26's relation spaces
and Koszul spaces are right: the stored `V_2 = E_2` is all of `ker(B_1⊗B_1→B_2)` at the cover (A3, `h = 2`: 145 blocks), and
every stored `E_h` has the dimension of the true kernel (by A1 and injectivity it lies inside it, so it equals it). For
D_5 ω_5 the brief's question "check a sample of the degree-2 relation spaces against the stored `V_2`" is answered for
**all** of them.
*Not done:* direct exactness at a D_5 ω_5 state (fibre criterion ≈ 10^6 klrw products ≈ 3 h per state). By Theorem 26.12 +
Lemma R26b.2 it is not needed for the conclusion; it would test the theoretical chain (Cor. 25.7 etc.), not the computation.

### 5.5 The other stored complexes: the same full recomputation (`R26b_full.py`, logs `full_<TAG>.log`)

| file | idempotents `g²=g` | arrows (sandwich + degree) | A1 `d²=0`, all sources (Laurent, exact) | A2 rank = own `[q²]C′`, all pairs | A3 own Koszul recursion vs stored counts |
|---|---|---|---|---|---|
| `kosz26_A3_w2.json` (sl_4 ω_2) | 34/34 | 180/180 | 93 sources (1836 2-paths): 0 | 414/414 (Σ 555) | 130 blocks, 0 mismatches |
| `kosz26L_D4_w1.json.gz` (D_4 ω_1) | 124/124 | 948/948 | 544 (28 691): 0 | 3214/3214 (Σ 3961) | 641, 0 |
| `kosz26_A4_w2.json` (sl_5 ω_2) | 143/143 | 1126/1126 | 681 (35 398): 0 | 3959/3959 (Σ 4832) | 691, 0 |
| `kosz26_D5_w1.json` (D_5 ω_1) | 449/449 | 4412/4412 | 2841 (279 293): 0 | 20 069/20 069 (Σ 23 152) | 2919, 0 |
| `kosz26_A5_w2.json` (sl_6 ω_2) | 561/561 | 5766/5766 | 4257 (461 517): 0 | 27 625/27 625 (Σ 31 409) | 3283, 0 |
| `kosz26L_A5_w3.json.gz` (sl_6 ω_3, Laurent) | 1120/1120 | 13 772/13 772 | 12 344 (2 660 582): 0 | 79 784/79 784 (Σ 89 202 = 21 §13.6) | 7725, 0 |

Every control fires. The `Σ dim B_2` values equal F21c's brane values (555, 3961, 4832, 23 152, 31 409) quoted in 26 §4.
(`kosz26_D4_w1.json`, the older twin of the D_4 ω_1 file, passes the static checks; its full check was not run.)
**sl_6 ω_3, complement idempotents** (`R26b_compl.py` on `kosz26L_A5_w3.json.gz`, log `compl_A5_w3.log`, 379 s): C0–C4 pass
for **all 117** complements (435 subtracted pairs, all `c_T = 1` = 26 §8.2's "435 multiplicities"; 39 non-empty negative
degrees of `g_sAg_s` tested, all 0; `dim(g_UAg_U)_0 = 1` for all). C5 (degree 2) not run for sl_6 ω_3.

---------------------------------------------------------------------------------------------------------------------------

## 6. What may be claimed (question 4)

**(i) Every minuscule pair — a theorem with finite, checkable inputs (a certifying procedure, not a terminating
algorithm).**
> **Theorem.** Let `g` be simply laced, `ω` minuscule, `κ ⊇ ℚ` a field, all parameters in `κ^×`, `A = T̃^{(ω,ω*)}_{ω+ω*}`,
> `L` the cup, `N = dim G/P_ω`. Let `(g_T, o_T)_{T ∈ 𝒯}` be a finite family of degree-0 idempotents of `A` with integer offsets,
> `P′_T = Ag_T⟨o_T⟩`, `C′_{TU} = dim_q Hom(P′_T, P′_U)`, such that **(F1)** `[q^{≤0}]C′ = I` and `C′` is symmetric; **(F2)**
> `|𝒯| = dim(U(n⁻) ⊗ V(ω) ⊗ V(ω*))_0`; **(F3)** `g_c = e_{s_c}` for some `c`, `s_c = W_ω w W_{ω*}` (`w` a linear extension of
> the minuscule heap); **(F4)** the graph `{(T,U): [q^1]C′_{TU} ≠ 0}` is connected. Then the `P′_T` are all indecomposable
> graded projectives up to shift, the minimal graded projective resolution of `L` is `P_h = ⊕_T P′_T⟨h⟩^{E_{T,h}}` with
> `Σ_h E_{T,h}t^h = [C′(−t)^{−1}]_{Tc}` (length `2N`, `P_0 = P_{2N}⟨−2N⟩ = P′_c`), and it is the Koszul complex
> `B ⊗_{B_0} K_•e_c` of `B = End(⊕P′_T)^{op}` (determined by `B_1` and `B_1 ⊗ B_1 → B_2`). Moreover any complex `X` of the
> shape `⊕ P′_T⟨h⟩ ⊗ E_h(T)` with components in `B_1`, `d² = 0`, injective generator maps and `dim E_h(T) = E_{T,h}` **is**
> that resolution (Lemma R26b.2).
> *Proof:* Thm 26.12 with the repairs of §4, Lemma R26b.2. *Literature:* 25 Cor. 25.7 (KIHRT Lemma 7.3, Props 6.21, 7.11,
> 8.3; Webster 1611.06541 positivity and graded triangular basis; Brundan 2305.05122 Lemmas 7.2, 11.1), KIHRT `tilde-iso`.

*Finite inputs:* `[q^{≤1}]C′` for all pairs (and `[q^{≤2N}]` of one column for the terms), computable by Lemma 26.1 as
soon as the `K_0` class of every `P′_T` is a known combination of state classes — true for whole types and for
complements given as explicit idempotents `g_s − Σε_T`. *What is not guaranteed:* that Construction 26.14 finds all types
(Algorithm 26.9′'s candidate set is heuristic; it **stalled** for D_6 ω_6, §7). So: when the procedure terminates with
Webster's count and explicit idempotents, its output is certified; termination is not proved.

**(ii) The computed cases — "the stored file is the minimal resolution".**
> **Statement.** Let `F` be one of the stored files `26_data/kosz26_A3_w2.json` (sl_4 ω_2), `kosz26_D4_w1.json` and
> `kosz26L_D4_w1.json.gz` (D_4 ω_1), `kosz26_A4_w2.json` (sl_5 ω_2), `kosz26_D5_w1.json` (D_5 ω_1), `kosz26_A5_w2.json`
> (sl_6 ω_2), `kosz26L_A5_w3.json.gz` (sl_6 ω_3), `kosz26L_D5_w5.json.gz` (D_5 ω_5). For every field `κ ⊇ ℚ`, every point
> `p ∈ (κ^×)^m` of the parameters `r_c, t_{cc′}, u_k`, and over `ℚ(params)`, the specialisation `F(p)` is the minimal graded
> projective resolution of the cup `L` over `A_p` (summands `Ag_T⟨N_{s_T} + h⟩`, components = right multiplications).
> (`kosz26p1_A5_w3.json`: the same at `p = 1` only.)
>
> It is a **theorem conditional only on**: (1) 25 Cor. 25.7 (a theorem modulo the cited literature, R25) and (F2), (F3)
> [lit: KIHRT `tilde-iso`, Lemma 7.3]; (2) the correctness of the following exact computations — (a) the combinatorial
> Cartan data of the family (`[q^{≤1}]C′`, (F1), (F4)) and the Ext column (26.6); (b) for sl_6 ω_3 and D_5 ω_5 the
> complement idempotents; (c) `d² = 0` over `ℚ[params^{±1}]` at every source; (d) every component in `B_1(T,U)` (sandwich,
> degree); (e) injectivity of the generator maps and the counts — through Thm 26.12 + Lemma R26b.2. It does **not** need
> the computed relations `R` or Koszul spaces to be right, nor any brane, nor (S). Beyond that, it relies on klrw's
> implementation of the basis theorem (all computations, 26's and the referees', use klrw).

*Which of the needed computations are reproduced independently, and by whom (final):*

| case, file | (a) types, `C′`, (F4), (26.6) | (b) complement idempotents | (c) `d² = 0` | (d) components in `B_1` | (e) injectivity, counts; `R`, Koszul spaces | direct exactness |
|---|---|---|---|---|---|---|
| sl_4 ω_2, `kosz26_A3_w2.json` | R26 (own code, 34/34) | — | R26 (all 93 sources, random point); **R26b all, Laurent** | **R26b all 180** | **R26b** (static; ranks, recursion) | **R26: all 180 states** (params 1) |
| D_4 ω_1, `kosz26L_D4_w1.json.gz` | R26 (124/124) | — | **R26b all 544 sources** | **R26b all 948** | **R26b** | none for 26's file (R24b: 98 states of 23's complex) |
| sl_5 ω_2, `kosz26_A4_w2.json` | R26 (143/143) | — | **R26b all 681** | **R26b all 1126** | **R26b** | none for 26's file (R24b: 37 states of 23's) |
| D_5 ω_1, `kosz26_D5_w1.json` | R26 (449/449) | — | R26 (440 sampled); **R26b all 2841** | **R26b all 4412** | **R26b** | front 26 §8.3: exact at 4 non-support states (cup states: pattern only) — author's, unrefereed |
| sl_6 ω_2, `kosz26_A5_w2.json` | R26 (561/561) | — | R26 (400 sampled); **R26b all 4257** | **R26b all 5766** | **R26b** | front 26 §8.3: exact at 4 non-support states — author's, unrefereed |
| sl_6 ω_3, `kosz26L_A5_w3.json.gz` | R26 (1120/1120, and = front 21 type by type) | **R26b all 117 (C0–C4)** | R26 (300 sampled, **p1** file); **R26b all 12 344 sources of the Laurent file** | **R26b all 13 772** | **R26b** (79 784 ranks, Σ 89 202; 7725 Koszul blocks) | none |
| **D_5 ω_5, `kosz26L_D5_w5.json.gz`** | R26 (1630/1630, own completion) | **R26b all 76 (C0–C5)** | **R26b all 20 081 (Laurent, exact)** | **R26b all 21 354** | **R26b** (138 220 ranks, 12 291 Koszul blocks) | none (≈ 3 h per state) |

**Verdict (ii).** For every file in the table the statement above is a theorem conditional only on Cor. 25.7, (F2), (F3)
[lit] and on **klrw's implementation of the KLRW products** (which every computation — 26's, R26's, mine — uses; an
error there would be common to all). Every *other* computation it needs has been reproduced independently and completely
— the combinatorics by R26, the idempotents, arrows, `d²`, ranks and Koszul spaces by R26b, for all seven files. For sl_4 ω_2
there is in addition a direct, complete exactness check (R26). (The parameter-1 file `kosz26p1_A5_w3.json`: R26's
300-source `d²` sample only; it is superseded by the Laurent file.)

**(iii) sl_7 ω_3 (7914 types, 191 770 summands).**
> **Statement (conditional).** *Given (S)* (24 §3.1: every simple satisfies `L_T^⊛ ≅ L_T⟨k_T⟩`; a hypothesis), the 7914
> classes of `26_data/canondfs_A6_w3.json` (6636 whole-state classes + 1278 combinations found by Algorithm 26.9′) are the
> classes of all indecomposable graded projectives of the block, and the minimal graded projective resolution of the
> sl_7 ω_3 cup has, type by type, the multiplicities of `26_data/terms_A6_w3.json`: 191 770 summands, by `h = 0…24`
> `1, 42, 172, 499, 1306, 2601, 5024, 7807, 11972, 15112, 19334, 20817, 22396, 20817, …, 42, 1`.
> Inputs: Cor. 25.7, (F2), (F3) [lit]; Lemmas 26.7–26.8 / Algorithm 26.9 (positivity + (S)) for the 1278 classes; the
> exact combinatorial computations of 26 §10 (levels `h ≤ 13` computed, `h ≥ 14` by palindromicity — type by type, which
> for complements is again (S); (F1) to degree 1 and (F4) computed, `f4_A6_w3.log`).

*What is established without (S)* (mod the literature and the exact enumeration, which no referee has reproduced for
sl_7 ω_3): the 6636 whole-state classes are pairwise non-isomorphic indecomposable projectives (Props 26.2, 26.3), every
one of them `⋆`-fixed (Prop. 26.13(c)); 1278 further types exist (Webster's count); the true resolution is linear of
length 24 with `P_0 = P_{24}⟨−24⟩` the cover and palindromic totals (Cor. 25.7, Prop. 26.13(b)). The *numbers* (which
types, which multiplicities, 191 770) all depend on the 1278 classes, hence on (S).
*How to remove (S) cheaply:* Thm 26.12(a)–(c) needs only (F1)–(F4), and (F1) for a complement is certified by its explicit
idempotent (26 §9 step 2: `g_U = g_s − Σε_T`, `M` invertible). Building the 1278 sl_7 ω_3 complement idempotents — no
arrows, no 2-path products — would make the sl_7 ω_3 terms a theorem given the computation, exactly as for D_5 ω_5. (If
some `M` is singular, the construction fails visibly; then (S)-free certification of that class fails, which is itself
information.)
*Independent reproduction:* none (R26 did not treat sl_7 ω_3; I did not either).

---------------------------------------------------------------------------------------------------------------------------

## 7. Status discipline of §§7–12; what is unfinished (question 5)

Not waited for (as instructed); read-only inspection of front 26's logs at ≈ 09:10, fibre logs re-read at 17:05.
* **§8.3 (fibre checks) — front 26's results, read from its logs, not reproduced by me.** `26_logs/fibre_D5_w1.log`
  (`kosz26_D5_w1.json.gz`, finished 08:34): 4 random non-support states with acyclic fibre — so `e_sP_•` is exact there
  (R24b Lemma R1(a)) — and both cup states with `H(F_s) = binom(8,k)`; the negative control (one component doubled) is
  detected at all 6 states. `26_logs/fibre_A5_w2.log` (`kosz26_A5_w2.json.gz`, finished ≈ 09:25): 4 random non-support
  states acyclic (exact there; control detected), 3 cup states with `binom(8,k)` — **there the negative control is "NOT
  DETECTED"** (doubling one component left `d² = 0` and the fibre homology unchanged at those states), so the cup-state
  lines of sl_6 ω_2 test nothing by themselves. Calling these "6 / 7 states, all exact" (as the relaunch message does)
  overstates them: exactness is *proved* at the 8 sampled non-support states; at the 5 cup states the binomial pattern is
  only necessary (R24b Lemma R1(b),(c) need *all* non-support states acyclic). As checks of the computation they are
  consistent with Theorem 26.12, which already gives exactness everywhere. sl_6 ω_3: restarted 17:03
  (`26_logs/fibre_A5_w3.log`), outcome not known to me. None of this is in 26 yet.
* **§10.3 (D_6 ω_6) — missing, and the logs contain a failed prediction.** `26_logs/canonfast_D6_w6.log` (finished 08:02,
  after the 07:53 hand-back): **whole 22 764 + complements 10 024 = 32 788 ≠ 32 948 simples: "DIFFERENT"; 38 active
  candidates with `d(s) > 0` left.** So P26.4's first bullet for D_6 ω_6 ("10 184 complements from ≤ 2-defect candidates")
  **fails**: Algorithm 26.9′ stalls 160 types short (either the ≤ 2-defect candidate set is incomplete — G3 of R26 — or the
  remaining sources have `d ≥ 2`). `26_logs/thresh_D6_w6.log` (08:13–08:19): the terms run on the incomplete family
  aborted at `h = 5` with "negative Ext coefficient: the types or the Cartan data are wrong" — the built-in control fired,
  as it must for an incomplete family (good). `26_logs/f4_D6_w6.log`: killed by the watchdog at 8 GB (row 11 520 of 32 788).
  None of this is in 26; §10.0's prediction table must get its outcome ("failed for D_6 ω_6: 32 788 of 32 948"), per the
  project's rules for predictions.
* **§12′** does not exist (E3); §12 is outdated.
* **Not done (honestly labelled in 26):** direct exactness at D_5 ω_5 states; E_6 ω_1, sl_8 ω_4 completions; any complex
  beyond D_5 ω_5.

---------------------------------------------------------------------------------------------------------------------------

## 8. Scripts and logs (all `checks/R26b_*`; nothing imported from `26_*` / `23_*`; klrw read-only via `alg.py`)

* `R26b_comb.py` — own combinatorics: crossing degrees, colour-preserving bijections, reduced words, `G_st` (Lemma 26.1),
  `C′` of state combinations. Validated against the stored D_5 ω_5 data (scratch test; whole and complement `C′_UU`, 40 arrow
  and 40 non-arrow pairs).
* `R26b_static.py FILE TERMS` — static checks S1–S5 (counts vs terms, structure, one monomial per key, rational ratios,
  injectivity of `ι_h`). Logs `static_D5_w5.log`, `static_kosz26*_*.log` (all stored files).
* `R26b_d2.py FILE CT RANK …` — own Laurent element class (`Lau`), `d²` on sampled sources exactly over `ℚ[params^{±1}]`,
  `g² = g`, sandwich/degree, control. Logs `d2_D5_w5.log`, `d2_D5_w5_trial.log`.
* `R26b_compl.py FILE TERMS CT RANK [--deg2]` — complement idempotents C0–C5. Logs `compl_D5_w5.log` (all 76),
  `compl_D5_w5_trial.log`, `compl_A5_w3.log`.
* `R26b_full.py FILE CT RANK [--arrows] [--products --chunks M] [--analyse --terms TERMS]` — all arrows, all 2-path products
  (pickled chunks in the session scratchpad `R26b_full/`, resumable), A1 `d²` at all sources, A2 ranks vs own `[q²]C′`, A3
  own Koszul recursion. Logs `full_D5_w5_products.log` (arrows; products 1–12), `full_D5_w5_products2.log` (products
  13–40), `full_D5_w5_analyse.log` (the section starting 18:21; the first section is the aborted 10:32 attempt),
  `full_{A3_w2,D4_w1L,A4_w2,D5_w1,A5_w2,A5_w3L}.log`.
