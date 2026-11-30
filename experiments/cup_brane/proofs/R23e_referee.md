# R23e — Referee report on round 5 of `23_minres_combinatorics.md` (REVISION NOTES after R23d, §§18–19, R23d-repair passages)

## RESUME NOTES (referee; saved after every step)

* 2026-11-30 01:58, start. **Reviewed version: commit `a1c2659`** (working copy identical to HEAD; md5 of
  `23_minres_combinatorics.md` = `97f73a03…`, 1946 lines). Read README_FOR_PROVERS, R23d (verdict, E1–E10, repair list),
  the four revision blocks, the round-5 resume notes, §§16–19. Own scripts `checks/R23e_*.py`, logs `checks/R23e_logs/`.
* 02:07 `R23e_proj.py` (own klrw code; input = the representative states and their labels only): sl_4 ω_2 — `g_T² = g_T`
  34/34; no positivity violation at any ordered pair in regraded degree ≤ 0; regraded degree 1 = exactly 23's 180 arrows,
  each one-dimensional; stored arrow elements 180/180 non-zero and proportional to `n_Tψ_wn_T'`. Negative control
  (`e_s` for two divided types, one offset changed) fires (`proj_A3_w2_neg.log`).
* 02:09–02:11 the same for D_4 ω_1 (7044 spaces) and sl_5 ω_2 (8749 spaces), watchdog 4 GB, one job at a time (peak 3.4 /
  3.9 GB): 124/124 and 143/143 idempotents; **no positivity violation**; regraded degree 1 = exactly 23's 948 / 1126 arrows,
  all one-dimensional; stored arrow elements all fine.
* 02:13 `R23e_mono.py`: Lemma 18.3's "natural" weights fit the monomials for sl_4 ω_2 only; for sl_5 ω_2 and D_4 ω_1 no
  reading fits (0/8). Weights derived from klrw's grading fit all four files exactly.
* 02:14 `R23e_squares.py`: σ reproduced on 100 / 1296 / 1324 squares; D_4 GF(2) system inconsistent (certificate of 113
  squares), sl_4 / sl_5 consistent.
* 02:16 `R23e_dsq.py`: `kosz_{A3_w2,D4_w1,A4_w2}.json` — d² = 0 over ℚ[params^{±1}] at all sources (2002 / 28050 / 40087
  paths), idempotents and component placement OK, negative control fires.
* 02:18 `R23e_whole.py`: classification re-derived from 23's characters (counts, representatives, classes).
* 02:19–02:24 `R23e_proj.py --maxreg 2`: regraded degree 2 equals F21c's Cartan data at **all** ordered pairs (1156 /
  15376 / 20449). `R23e_classes.py`: 54 / 324 / 378 invertible-swap classes; 23's exactness sample covers 18 / 10 of the 323 /
  377 non-support classes.
* Reading done: R22 table A.2 and STATUS (the brane resolves `L` is **not established for sl_5 ω_2**); job timeline of
  round 5 reconstructed from the watchdog lines in `23_logs/`; R23d repair list checked item by item.
* 02:30 report body written. **No job of mine is running.** I edited no file outside `R23e_*` (this report, my scripts
  `checks/R23e_*.py`, logs and small data in `checks/R23e_logs/`).

## Verdict in brief

No fatal error. The central computational claims of round 5 hold, and I confirmed the most important ones with code of my
own, using only klrw products:

* **Whole states (rule 1).** In sl_4 ω_2, D_4 ω_1 and sl_5 ω_2 the 301 representative idempotents are idempotents.
  `g_TAg_T` is local, and no two `Ag_T` are isomorphic in any shift. So, with Webster's count of simples, the `Ag_T` are all
  the indecomposable projectives.
* **Offsets and arrows.** The offsets are `c_T` = number of runs. In regraded degree 1 the spaces are exactly 23's arrows,
  each one-dimensional. In regraded degree 2 the dimensions equal F21c's Cartan data at every ordered pair.
* **The stored complexes.** All three satisfy d² = 0 over ℚ[params^{±1}].
* **Square signs.** σ is reproduced on every square, and the D_4 sign obstruction is real.

The problems are of status and precision, plus one wrong explicit formula:

1. **sl_5 ω_2 is not established as a resolution of `L`** (E1). The argument "Lemma 4.4(b) + 21's linearity" needs "the
   brane resolves `L`". R22 lists this premise as *not established* for sl_5 ω_2. The direct check covers 10 of the 377
   non-support state classes.
2. **Lemma 18.3's explicit weights are wrong in general** (E2). The "natural complement" weights cannot hold when two
   colours carry same-colour or red crossings, and they fail on the D_4 and sl_5 data. Conjecture 18.4 clause 5 states
   them as [P].
3. Several **timing and overlap records do not match the logs** (E4): the run times of the D_5 / sl_6 jobs, a 9-minute
   overlap of two jobs of more than 3 GB, and the sl_5 start time. A few **R23d repairs were left out** (E7). Conjecture
   18.4 has **precision gaps and one overclaim** (the D_5 ω_5 stack in clause 1, E3).

## Verdict table

| # | claim (place) | verdict | how checked |
|---|---|---|---|
| 1a | "whole" decided numerically (§18.1, Def. 18.1): how, and is it rigorous? | **Rigorous given the inputs, but the argument is not written** (E5). `M_s = q^kδ_T` ⇒ `Ae_s ≅ P_T⟨k⟩` is graded Krull–Schmidt with `[Ae_s : P_T⟨k⟩] = dim (e_sL_T)_{±k}`. The divided case follows from the `NH_2` decomposition `e_s = g + (e_s − g)` with `A(e_s−g) ≅ Ag⟨2⟩`. Solving (12.1) for `M_s` is valid only if the types are **all** indecomposable projectives of the weight space. That holds by Webster's count (§10(a): 34/124/143/449/561 = number of simples), but §18.1 does not say so. Inputs: exact cases use 21_top's exact multiplicities, so `X` is exact by Lemma 12.1(d) plus the exact-lift argument. D_5 / sl_6 use certified mod-p rows, transferred to characteristic 0 by R21c §B.4 (rank_ℚ = rank_p at all 1408 / 2272 vertex states). The window detection (4 extra points mod one prime) is probabilistic, but the coefficients are exact. | reading; R21c, F21c |
| 1b | every type has a whole / divided-whole state; 34/34, 124/124, 143/143 | **confirmed independently** (KLRW only, all pairs): `g_T² = g_T` (symbolic parameters); `(g_TAg_{T'})_m = 0` in regraded degree < 0; `(g_TAg_T)_0 = ℚ`; nothing in regraded degree 0 between different types (so `g_TAg_T` is local, the `Ag_T` are pairwise non-isomorphic in every shift, hence by the count all indecomposable projectives); regraded degree 2 equal to F21c's `X2gen + #colours·δ` at 1156 / 15376 / 20449 pairs. Labels: consistent with 23's arrow quiver (948 = 948 pairs etc.), not otherwise tested | `R23e_proj.py` (`proj_*_R2.log`; negative control `proj_A3_w2_neg.log`) |
| 1b′ | counts 22/12, 47/77, 55/88; 72+60, 736+1368 whole states; representatives; "one class up to invertible swaps for 34, 112, 131" | **reproduced** from 23's characters with my own decision rule — **provided** "class" means chains through *arbitrary* states (a swap can break a run, `c c c′ → c c′ c`). Restricted to whole states the classes are finer (D_4: 63 types with one class) — say which | `R23e_whole.py` (`whole.log`) |
| 1c | `r_c^{−1}x_iψ_i` idempotent; right graded dimension of `g_TAg_T` | **yes**: `(x_iψ_i)² = r_c x_iψ_i` checked in klrw for all 301 representatives (dot index `x_{c,1}` = left strand; the stored idempotents agree). Graded dimension of `g_TAg_{T'}` checked through regraded degree 2 at all pairs (row 1b) | `R23e_proj.py` |
| 1d | R3 (449/449, 561/561) "recorded 01:02 before the runs" | **order consistent with the logs; the stated run times are wrong** (E4). Logs: validation runs 01:02:16–01:02:26; D_5 first run 01:04:13 (crash), sl_6 01:04:14–01:13:30, D_5 restart 01:04:38, final D_5 run 01:13:36–01:19:10. The text says "started 01:08–01:10". The 01:02 recording time itself cannot be verified from files. The `k_T` convention (centre of `[2]^r`) was changed between 01:02:26 and 01:04:03, i.e. before the D_5 / sl_6 runs: no fitting. But the stored sl_4 / sl_5 validation logs still print the old form (`c_T − k_T = −runs`, "constant: False") | `23_logs/charsbig_*.log` |
| 2 | arrows `α = g_Tψ_wg_{T'}`, lowest degree one-dimensional on all 180 / 948 / 1126 pairs; `α ≠ 0` | **confirmed for all pairs, not a sample.** Moreover, regraded degree 1 is zero for **every** non-arrow pair, so arrow pair = non-zero regraded degree 1. Stored elements are non-zero after the idempotents, proportional to `n_Tψ_wn_{T'}`, of degree `1 + c_T − c_{T'}` | `R23e_proj.py` |
| 3a | Lemma 18.3 (monomials = multidegree bookkeeping) | **lemma correct but tautological; the explicit weights are wrong in general** (E2). See "Lemma 18.3, line by line" below | `R23e_mono.py` (`mono.log`) |
| 3b | `λ = ±1` on all canonical arrows | **as stated: in `GF(p)^*`, at one prime (8388287)**, KLRW side exact over ℚ, geometry mod p. "Canonical" (`23_canon.py`: restriction `1 ↦ 1`, Gysin `1 ↦ [K]` by localisation) is defined without KLRW data. The orientation fix of 00:55 was triggered by a geometric check (8 anti-commuting geometric squares). The ±1 result is the same before and after the fix (`scalars_A3_w2_and_D4_w1_v1_unoriented.log`: True). So nothing was fitted. Not recomputed by me | logs |
| 3c | D_4: no sign convention on the arrows makes all σ = +1 | **confirmed**: GF(2) rank 711, 712 with the σ column; certificate = 113 squares whose arrow incidences cancel mod 2 with 19 (odd) σ = −1. It is a genuine ℤ/2-cohomological obstruction of the square cochain. sl_4 / sl_5 consistent. All σ ∈ {±1} and equal to 23's on 100 / 1296 / 1324 squares; σ = −1 only with ≥ 2 divided corners. (23's log prints "rank 680" for D_4: the partial rank where its solver stopped; cosmetic) | `R23e_squares.py` (`squares_*.log`) |
| 4a | `kosz_*.json`: d² = 0 over ℚ[params^{±1}] | **confirmed for all sources** (2002 / 28050 / 40087 paths), symbolically (one clearing monomial). Also every idempotent `g² = g`, every component in `g_aAg_b` with `h − 1`; negative control fires | `R23e_dsq.py` (`dsq_*.log`) |
| 4b | Lemma 18.5 (coinvariant criterion) | **correct** (line by line below); its use mod p is valid because d² = 0 over ℚ holds | reading |
| 4c | "explicit minimal resolutions over `A`" for D_4 / sl_5 | **D_4: established** via Koszul complex + 21's linearity + "brane resolves L" (R22: established for D_4 by the filtration lemma). **sl_5: not established** (E1): the premise is open (R22 table A.2), and the direct check covers 10 / 377 non-support classes. Support class: only the necessary Tor condition | R22, `R23e_classes.py` |
| 5 | Conjecture 18.4 | **testable in outline**; precision gaps (E6); clause 1 overclaims D_5 ω_5 (E3); clause 5 wrong in general (E2); the closing "exactness [C] … sl_5 by Lemma 4.4(b)" wrong (E1) | reading |
| 6 | status discipline (§§18–19, §0, overlaps) | **mostly good** (R1/R2 relabelled observed for D_4, `GF(p)^*` stated, refutations recorded). New: E1, E4, E7, E8 | logs, reading |

### Lemma 18.3, line by line

* **What G and Π are.** klrw's grading group has basis `d_0` (q), `d_{Vc,d}` (dot of colour c), `d_{Vc,c}` (same-colour
  crossing), and one class per edge (`d_{Vc--Vc′}`, `d_{Vc--Wc}`). Its degrees, read off in Sage:
  * `x_c = 2d_0 + d_{Vc,d}`, `ψ_{cc} = −2d_0 + d_{Vc,c}`, `ψ_{cc′} = d_0 + d_{Vc--Vc′}`;
  * `r_c = d_{Vc,c} + d_{Vc,d}`, `t_{cc′} = 2d_{Vc--Vc′} − d_{Vc,d}`, `u_c = 2d_{Vc--Wc} − d_{Vc,d}`.

  Π is spanned by the parameter degrees.
* **Homogeneity.** It means: there are `Δ_T ∈ G` and `Q ∈ G` such that `m_α + deg ψ_w = Δ_T − Δ_{T′} + Q`
  (`deg g_T = 0` since `deg r_c = deg x_c + deg ψ_cc`). Applying π (the identity on Π) gives the formula. The proof is
  correct; the statement is a tautology once a homogeneous structure exists, which closedD constructs ("not in the
  parameter lattice: 0").
* **"Up to a potential"** means the term `μ_T − μ_{T′}`. It is changed by rescaling `Ag_T` by `μ_T`; fractional exponents
  are needed (ℚ[params^{±1/2}]).
* **Where it goes wrong.** "With the natural complement (dots of q-degree 2 and no parameter part)" asks for
  `π(x_c) = 0` for every colour. But `x_c − x_{c′} = t_{c′c} − t_{cc′} ∈ Π` for adjacent colours, so this is possible for
  at most one colour class.
  * Then `π(ψ_cc) = r_c` and `π(ψ_{cW_c}) = u_c^{1/2}` cannot both hold for two colours: D_4 ω_1 has colours 1 and 2,
    sl_5 ω_2 has colours 2 and 3.
  * "`π(ψ_{cc′}) = t_{cc′}^{1/2}`" is also ambiguous: `t_{cc′}` or `t_{c′c}`.
  * Data: with const and potential free, the stated weights fit sl_4 ω_2 (with `t_{2c′}`) but **no** reading fits sl_5 ω_2
    or D_4 ω_1 (0 of 8 orientations).
* **The correct general weights** fit all four files exactly. With `π(x_c) − π(x_{c′}) = t_{c′c} − t_{cc′}` and one
  reference colour `c_0` with `π(x_{c_0}) = 0`:
  * `π(ψ_cc) = r_c − π(x_c)`;
  * `π(ψ_{cW_c}) = (u_c + π(x_c))/2`;
  * `π(ψ_{cc′}) = (t_{cc′} + π(x_c))/2`;
  * 0 for degree-0 crossings.

  Changing `c_0` changes the sum by `v·(q-degree of w)/2`, which const and potential absorb.
* "`π(Q) = u_k^{1/2}`" is undefined for sl_5 ω_2, which has two reds (`W2`, `W3`).
* The claims "the natural ansatz is exact on round 4's data" and "least-squares residual ≠ 0" are **not in `mfit.log`**.
  `23_mfit.py` never tests the natural ansatz, although its docstring says it reports it.

### Lemma 18.5, line by line

* **Λ.** Λ (colour-symmetric dot polynomials) is central — 21 Lemma 12.1(b) checks this for the deformed relations. It is
  a graded polynomial ring with `Λ_0 = ℚ` (the dots have degree 2).
* **Parameters have q-degree 0** (verified from the klrw degrees above), so at parameters 1 the complex stays q-graded.
* **Freeness.** `e_sAe_t` is free over `κ[x]` (basis braids) and hence over Λ, of finite rank (#bijections × ∏ n_c!).
  `e_sAg_a` is a graded summand, so it is graded projective, hence free (graded Nakayama).
* **The differential.** It is right multiplication, so it is Λ-linear and homogeneous after the shifts.
* **Splitting.** A bounded complex of f.g. graded free modules over such a ring splits as `C_min ⊕ (contractible)`
  (split off the unit entries; graded Nakayama). `C_min ⊗ ℚ` has zero differential, so
  `H(C ⊗_Λ ℚ) = C_min ⊗ ℚ`. Acyclic ⇒ `C_min ⊗ ℚ = 0` ⇒ `C_min = 0` ⇒ `C` is contractible: exact in all degrees, with
  `H_0 = 0`. **Correct.**
* **Mod-p ranks.** `rank_p ≤ rank_ℚ` plus d² = 0 over ℚ (verified, 4a) give: acyclic mod p ⇒ acyclic over ℚ.
  **Correct.**
* **The coinvariant basis** (Artin monomial × basis braid) needs dots written at the left state — klrw's normal form. The
  reduction rule in `23_exactK.py` (`x_{c,2} = −x_{c,1}`, `x_{c,1}² = 0`, single strands 0) is right for colours occurring
  at most twice.
* **What it gives.**
  * Exactness at the tested states outside `supp ch(L)`.
  * At support states, only the necessary condition `Tor^Λ(ℚ, ℚ)`; this does not prove exactness there.
  * Exactness is constant on invertible-swap classes (left multiplication by an invertible `ψ` is an isomorphism of
    complexes), so the checked material is **18 of 323** (D_4) and **10 of 377** (sl_5) non-support classes, plus the
    necessary condition at the one support class.
  * This is evidence, not exactness of the complex. For D_4 exactness follows from the theory route; for sl_5 nothing
    closes it (E1).

## Errors, ranked by severity

1. **E1 (moderate–serious, status; §18.3 "Why the rational Koszul complex is the minimal resolution" (l. 1727–1731),
   §19 Computed "(task 1) explicit minimal resolutions over A … exactness: … D_4 / sl_5 by Lemma 4.4(b) + 21's linearity",
   Conjecture 18.4 last sentence (l. 1866–1867), §0 last sentence).**
   * The identification "Koszul complex = minimal resolution of `L`" needs the minimal resolution of `L` to be linear. That
     is known only if the brane (whose minimal model 21 computed linear) **is a resolution of `L`**.
   * R22 (table A.2) and STATUS: established for sl_4 ω_2, D_4 ω_1, D_4 ω_3; **not established for sl_5 ω_2** (H3 sampled
     200/3780, or not computed for the canonical brane). 21 §12.1 states the same proviso; 23 drops it ("given that the
     brane resolves `L` (front 20 §5)" is written as if it were known).
   * The direct check (§18.6) covers 10 of the 377 non-support invertible-swap classes, and only the Tor condition at the
     support class.
   * So for sl_5 ω_2, `kosz_A4_w2.json` is a minimal complex with d² = 0 over the Laurent ring (confirmed) and Koszul spaces
     = IH. It is **not yet a certified resolution of `L`**. This matters for the project goal (derived functors from *some*
     certified resolution).

   *Repair:*
   * Relabel sl_5 as "explicit minimal complex; a resolution of `L` if the sl_5 brane resolves `L` (R22: open) — checked
     directly at 10 + 1 of 378 classes".
   * Better, close it. Run `23_exactK.py` at one state per non-support class (377 states; about 68 s/state in the stored
     run, ≈ 7 h, one job). Add a direct exactness / `H_0` check at one support state, e.g. the Singular presentation of
     `23_exactD.py` at one state, or by any other exact method. Or close R22's H3 for sl_5.
   * The same class-wise run for D_4 (323 classes) would make D_4 independent of R22.
2. **E2 (moderate; §18.4 "with the natural complement … the weights are …" (l. 1748–1750), "there is one with
   half-integral exponents in which `m_α = u_k^{1/2}∏π(x)^{−1}`" (l. 1757), Conjecture 18.4 clause 5 [P] (l. 1859–1860),
   §19 Proved first bullet).**
   * The explicit weights are impossible as soon as two colours have same-colour or red crossings, and they are refuted by
     the stored D_4 ω_1 and sl_5 ω_2 monomials (`R23e_mono.py`: 0 of 8 readings fit; sl_4: 1 of 4).
   * `u_k` is undefined with two reds.
   * The cited fit of the natural ansatz is not in `mfit.log`.

   *Repair:*
   * Keep Lemma 18.3 in its abstract form (π of the klrw degrees).
   * Replace the weights by the correct ones (Lemma 18.3 section above), or restrict the explicit form to sl_4 ω_2.
   * Change clause 5 accordingly.
   * Fix the `23_mfit.py` docstring, or make the script test what it promises.
3. **E3 (minor–moderate; Conjecture 18.4 clause 1 (l. 1844–1845)).** "[C] … sl_6 ω_3 / D_5 ω_5 stacks (multisets)".
   * For D_5 ω_5 only 342 of 354 components were found (§14.5; §0 table: "partial").
   * The stacks are single envelopes, not the cup.

   *Repair:* "[C] sl_6 ω_3 stack (multiset; one envelope); D_5 ω_5 stack partial (342/354)".
4. **E4 (minor, status / records; §18.0 last bracket (l. 1611), resume notes l. 272–279, §18.8 "validated on the three
   exact cases", §18.0 R1/R2 bracket).**
   * **Run times.** D_5 / sl_6 runs started 01:04:13 / 01:04:14 (D_5 restart 01:04:38, stopped 01:04:49), not
     "01:08–01:10"; "01:09 the D_5 run failed" → 01:04:13.
   * **Overlaps.** The recorded overlap ("~40 s, 0.9 + 1.2 GB") omits the real one: `23_exactD.py D4_w1` (00:59:36–01:14:18,
     watchdog peak **3.34 GB**, not "2.4 GB") ran **in parallel with `23_charsbig.py A5_w2` (01:04:14–01:13:30, 3.32 GB) for
     ≈ 9 min** and with the final D_5 run (01:13:36–) for ≈ 40 s.
   * **sl_5 start time.** The sl_5 closedD run started 00:36:41, not 00:43. The prediction status is unaffected
     (00:34 < 00:36:41).
   * **Validation logs.** The sl_4 / sl_5 validation logs of `23_charsbig.py` (01:02) still print the pre-change offset
     form; only D_4 was rerun with the centred `k_T`.

   *Repair:* correct the times and the overlap record from the watchdog lines; rerun `23_charsbig.py A3_w2 / A4_w2` with
   the current code and cite.
5. **E5 (minor, rigor of the write-up; §18.1 Method (l. 1629–1634), Definition 18.1 (l. 1650–1655), §18.2).**
   * "Whole" is defined as an isomorphism but decided from multiplicities. Two sentences are missing:
     * graded Krull–Schmidt gives `M_s = q^kδ_T ⇒ Ae_s ≅ P_T⟨k⟩` (divided case via the `NH_2` decomposition);
     * (12.1) must run over **all** indecomposable projectives of the weight space, which is why the solve needs #types =
       #simples (Webster's count, §10(a), plus pairwise distinct types).
   * The random-pair test (d) is a consistency check, not a substitute.

   *Repair:* add these sentences; cite R23e's direct KLRW confirmation (positivity at all pairs + count) for the three
   exact cases.
6. **E6 (minor, precision of Conjecture 18.4).**
   * **Clause 3.**
     * Should also assert `(g_TAg_{T′})_{≤ 1+c_T−c_{T′}} = 0` for non-arrow pairs (positivity; verified here for all pairs).
     * Should name the category of `Ext¹` (`D^b_T(X)`? constructible with respect to which stratification?).
     * Should state the full-faithfulness assumption `Hom¹_Z = Ext¹` (R23d E6) and `dim Ext¹ ≤ 1`.
   * **Clauses 4 and 6.** The μ-pair maps and the 9 + 5 Gysin maps into components without a one-point fixed point are
     free, so the conjecture says nothing testable about their scalars. Say so in the statement.
   * **§18.5.** "every scalar is `ε·m`" (l. 1788–1789) → "every scalar on a canonical arrow".
   * **Clause 2.** Say what "unique up to invertible swaps" means (classes of the whole block; see row 1b′).
7. **E7 (minor; R23d repairs not fully applied).**
   * l. 217 resume notes: "22:40 predictions recorded in §16.0 before any run" (R23d R3).
   * l. 353 §0: "Signs explained on commuting squares only" (R23d R4, "described").
   * l. 1585 and l. 1591 §17: "squares are explained", "explained on squares only" (R4).
   * l. 1570 §17: the black-strand rule as a rule, without the E5 qualification (R5).
   * l. 1579 §17 Task-3 bullet: "all quadratic relations of `B^!` = geometric Yoneda relations" without the E2 note
     "implied by the module isomorphism" (R2).

   The rest of R1–R11 is applied (checked item by item: E1, E3, E4, E6, E7, E8, E9, E10 notes present at the named places;
   E2 in §§0, 16.3, 16.5; cosmetic R11 in §16.1 step 2).
8. **E8 (minor; §0 last sentence).** "representatives given by a rule (whole states)": the whole state is a
   characterisation found from the characters; the rule `K_T ↦ s_T` is open (§18.2). Also "explicit complexes for all three
   cases" needs the sl_5 proviso of E1.

## Gaps (not errors)

* **G1.** Exactness at all invertible-swap classes (D_4: 323, sl_5: 377) and a direct exactness check at the support
  class. Required for sl_5 (E1); optional for D_4.
* **G2.** `λ = ±1` is shown in `GF(p)^*` at one prime. A second prime is cheap. Over ℚ / `F̄_p` one needs the ℤ-elementary
  divisors (R23d E7, still open). "`d² = 0` alone fixes `[λ]`" for D_4 / sl_5 is not checked (stated).
* **G3.** Labels of the whole states. My KLRW check confirms the projectives and their arrow quiver, not the component
  labels beyond quiver consistency. In D_5 the two `Q⁸` joins may be swapped, which matters for clause 2's assignment, not
  for existence.
* **G4.** No closed rule `K_T ↦ s_T`, no sign rule beyond squares (stated honestly).

## Cosmetic

* `23_logs/sqsign.log`: "GF(2) rank 680" for D_4 is the rank reached when the solver aborted. The full rank is 711 (712
  with σ).
* `23_logs/exactD_kosz_D4_w1_random6.sing` (31 MB) and `exactD_kosz_A3_w2_all.sing` (9.9 MB) are large for the repository.
* "**Closed form (sl_4 ω_2) [computed].**" (l. 1343) still carries the old bold label, with the correction only in the note.
* The swap-class sentence (§18.2, l. 1661) could state that chains may pass through non-whole states.

## Repair list for a fixer

* **R1 (E1)** §18.3, §19, Conj. 18.4 end, §0:
  * sl_5 ω_2 is "a minimal complex, d² = 0 over ℚ[params^{±1}]; a resolution of `L` conditional on R22's open premise;
    exact at 10 + 1 of 378 classes";
  * or run `23_exactK.py` at one state per non-support class (list from `checks/R23e_classes.py`'s union-find), plus a
    direct check at one support state, and cite.
* **R2 (E2)** §18.4, Conj. 18.4 clause 5, §19: replace the "natural" weights by the correct ones (or restrict to
  sl_4 ω_2); remove `u_k^{1/2}` for two reds; log the claimed ansatz test or drop it; fix the `23_mfit.py` docstring. Cite
  `R23e_mono.py`.
* **R3 (E3)** Conj. 18.4 clause 1: D_5 ω_5 partial; stacks ≠ cup.
* **R4 (E4)** §18.0, resume notes: times from the watchdog lines; record the 9-minute overlap (exactD 3.34 GB ∥ charsbig
  sl_6 3.32 GB); sl_5 closedD start 00:36:41; rerun the sl_4 / sl_5 charsbig validation with the current `k_T` and cite it.
* **R5 (E5)** §18.1 / Def. 18.1: add Krull–Schmidt and the completeness-of-types hypothesis (Webster's count); cite
  `R23e_proj.py` for the KLRW confirmation.
* **R6 (E6)** Conj. 18.4 clauses 2–6 and §18.5 as listed in E6.
* **R7 (E7)** apply the leftover R23d repairs at l. 217, 353, 1570, 1579, 1585, 1591.
* **R8 (E8)** §0 wording.
* **R9 (cosmetic)** sqsign rank; big `.sing` files; bold label l. 1343.

## What I verified independently (scripts `checks/R23e_*.py`, logs `checks/R23e_logs/`)

| claim | script | result | log |
|---|---|---|---|
| idempotents `r^{−runs}∏x_iψ_i` (symbolic parameters), stored idempotents | `R23e_proj.py` | 34 / 124 / 143 OK | `proj_*_R2.log` |
| positivity at **all** ordered pairs, regraded degree ≤ 0 (local `g_TAg_T`, pairwise non-isomorphic `Ag_T`) | `R23e_proj.py` | no violation (sl_4, D_4, sl_5) | `proj_*_R2.log` |
| regraded degree 1 = arrows, one-dimensional; stored arrow elements | `R23e_proj.py` | 180 / 948 / 1126, exactly 23's pairs; elements OK | `proj_*_R2.log` |
| regraded degree 2 vs F21c's Cartan data | `R23e_proj.py --maxreg 2` | 1156/1156, 15376/15376, 20449/20449 | `proj_*_R2.log` |
| negative control of the above | `R23e_proj.py --neg` | fires (End_0 ≠ ℚ, wrong arrows) | `proj_A3_w2_neg.log` |
| whole-state classification from 23's characters, classes | `R23e_whole.py` | counts reproduced; class notion clarified | `whole.log` |
| invertible-swap classes; classes hit by 23's exactness sample | `R23e_classes.py` | 54 / 324 / 378; sample 18 / 10 classes | `classes.log` |
| Lemma 18.3 weights | `R23e_mono.py` | natural weights: sl_4 only; corrected weights: all exact | `mono.log` |
| square signs σ, D_4 GF(2) obstruction | `R23e_squares.py` | σ reproduced 100/1296/1324; D_4 inconsistent (certificate 113 squares) | `squares_*.log` |
| `kosz_*.json`: d² = 0 over ℚ[params^{±1}], idempotents, placement | `R23e_dsq.py` | all sources, 2002 / 28050 / 40087 paths; control fires | `dsq_*.log` |
| job timeline / overlaps of round 5 | watchdog lines of `23_logs/` | E4 | — |
| R23d repairs E1–E10, R11 | reading | applied except E7's list | — |

Not rerun by me: the geometric side of §18.5 (`23_canon.py`, `23_scalars.py`, mod p); the exactness runs of §18.6; the
D_5 / sl_6 character runs (§18.8; inputs and method reviewed, see row 1a).
