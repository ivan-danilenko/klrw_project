# R26 — Referee report on `26_whole_states.md` §§0–6 (round 1)

## RESUME NOTES (referee; keep up to date)

* 2026-11-30 (start). Read README_FOR_PROVERS, 26 §§0–6 in full. Scripts `checks/R26_*.py`, logs `checks/R26_logs/`.
* Timing check (claim 3) done first, from git: see §3 below. KEY FACT: front 21's round-8 sl_6 ω_3 result was committed
  at **02:14:08** (f601a50), not 03:40; the commit message carries the full by-`h` sequence and 12366; 21 §0 in that commit
  contains "56 438 → 12 366 summands". P26.2 is stamped 02:27.
* Own library `checks/R26_gst.py` (no import of 26_*), block scan + completion `checks/R26_block.py`. Done (logs
  `R26_logs/block_{A3_w2,D4_w1,A4_w2,A5_w2,D5_w1,A5_w3}.log`): whole classes 34/124/143/561/449 = simples (Kostant count,
  own code); **sl_6 ω_3: 96484 whole states, 1003 classes, 1251 commutation (Foata) classes, 4250 candidates, 962 with
  d > 0, own Algorithm 26.9 → +117 = 1120 = Kostant count** (d-distribution before completion {0: 3288, 1: 606, 2: 324,
  4: 32}; all d → 0; all pairings ≥ 0 asserted).
* Next: Cartan matrix + (26.6) for sl_6 ω_3 with my classes; footprint comparison with `21_data/r8_types_A5_w3.json`.
* Found: **Remark (iii) of Thm 26.5 is false as stated** ("H_loc is invariant under commutations", "a whole state's
  commutation class has the same run lengths throughout"): D_4 ω_1 `W1 W1 1 1 3 2 2 4` (whole) ~ `W1 W1 1 3 1 2 2 4`
  (commutation, not whole, violates H_loc); 49/136 (D_4), 436/689 (sl_6 ω_2), 374/562 (D_5 ω_1) whole commutation classes
  mix run patterns. The conclusion (lex normal form of a whole state is whole, same runs) is TRUE — 0 exceptions, and a
  correct proof exists (lex-minimality merges c's separated only by commuting letters). Written up in §3 below.
* Theory notes done: Def. 26.1 / Lemma 26.1 "Ae_s ≅ Ag_s ⊗ F_s", "G_st = dim_q g_sAg_t" literally wrong by the shift
  ⟨N_s⟩ (A g_s sits at the bottom, not the centre, for g = r^{-1}x_iψ_i); correct for P'_s = Ag_s⟨N_s⟩ (which §4 uses).
  klrw test `R26_klrwdim.py` written, to run.
* 05:35 done: klrw dims (E3 confirmed: 0 mismatches balanced, 1416/12353 literal), own coinvariant check sl_4 ω_2 (178 acyclic,
  2 support [1,4,6,4,1]), d² = 0 sl_4 ω_2 all 93 sources (random parameter point), degree-wise J=8 at one support state.
  Running: `terms_A5_w3` (numerical Koszulity then r8 footprint comparison), degree J=16 at both support states,
  `thresh_D6_w6`. To do: `R26_scan.py D5_w5` (+completion, then terms), `D6_w1 --nocomplete`, d² samples for D5_w1 / A5_w2 /
  A5_w3 (`R26_d2.py`), final write-up.
* 05:57 done: **r8 type-by-type match 1120/1120 (footprints + Ext)**, sl_6 ω_3 numerical Koszulity 7 675 738; degree-wise
  exactness at support state `W2 2 1 3 2 W2` up to internal degree 16 (closes E2 with Lemma R26.1); D_6 ω_6: 45001/46027
  forms whole (own test). Running: second support state, `thresh_D6_w6` (iso classes, completeness probe), `scan_D5_w5`.
  Still to do: D_6 ω_1 scan (`--nocomplete`), terms for D_5 ω_5, d² samples (D5_w1, A5_w2, A5_w3), verdict table.
* sl_4 ω_2 exactness: 26_exactK's coinvariant criterion gives only a NECESSARY condition at the 2 support states (the
  script's own docstring says so); §4/§0/§6 claim "exact at all 180 states, H_0 = L". Counterexample to sufficiency of
  "H(C⊗κ) = Tor bigraded + H_0 = κ + generic exactness" written in §3.
* 06:30 done also: second support state (exact ≤ 16 ⇒ Lemma R26.1 closes sl_4 ω_2), D_6 ω_6 (22764, identical partition;
  completeness probe 293/293), D_5 ω_5 full scan + completion + terms (1554 + 76, 20108), D_6 ω_1 full scan + terms (1624,
  14020), d² samples D_5 ω_1 (400 sources), sl_6 ω_2 (400), sl_6 ω_3 (300): all zero.
* **State at hand-back (06:33): report complete; no process of mine running.** Not done: E_6 ω_1 / sl_8 ω_4 recounts,
  direct exactness of the three large complexes (G1).

## Verdict table

| claim | verdict |
|---|---|
| 1. Whole-state criterion (Lemmas 26.1, 26.2, 26.4; Props. 26.2, 26.3; Cor. 26.3′) | **Correct in substance; proved given F1 + positivity.** Two errors of statement: E3 (the shift `⟨N_s⟩`: `G_st` is `dim_q Hom(Ag_s⟨N_s⟩, Ag_t⟨N_t⟩)`, not `dim_q g_sAg_t`; Prop. 26.3's "`k = 0`" only for these), E4 (Lemma 26.4's "iff `min ≤ 0`" fails for odd parity). Divided powers need `r_c` invertible (fine). No radical issue in Prop. 26.3. Recomputed independently; klrw dimensions agree with the corrected statement on 19 652 pairs. |
| 2. §1.7 complements / Algorithm 26.9 | **Sound and deterministic given positivity and (S); cannot miscount** (acts only on `d(s) = 1`, sequential). (S) is mislabelled "[lit]" (E6) — it is a hypothesis computed in some cases. **1003 + 117 = 1120 reproduced by own code and matched to front 21's brane types 1120/1120 by full vertex footprint, Ext equal 1120/1120.** |
| 3. (26.6) and P26.2 | **(26.6) proved given linearity** (signs and normalisation checked; needs the arrow quiver connected — true in all six cases); linearity is now 25 Cor. 25.7. Terms reproduced in six cups incl. sl_6 ω_3 (12366, same sequence). **P26.2's "prediction" status not certifiable** (E5): 21's result incl. the sequence was committed at 02:14 (not 03:40), 21 §0 carried 12 366; no 26 script read 21's data before 02:28. |
| 4. Brane-free complexes | sl_4 ω_2: **`d² = 0` and exact with `H_0 = L`, verified** (own code; the write-up's argument was incomplete at 2 support states, E2; closed by Lemma R26.1). D_5 ω_1, sl_6 ω_2, sl_6 ω_3: summand counts by `h` = front 21, per-type Ext = (26.6); `d²` sampled (§6). Exactness: **follows from Cor. 25.7 + Lemma 4.4(b) given the computer algebra** (precise statement §3.4); no direct check. |
| 5. Local criterion and class counts | Thm 26.5(a) proved; **Remark (iii) false as stated (E1)**, conclusion true (new proof). Counts recomputed: sl_6 ω_3 (block), D_5 ω_5, D_6 ω_1 (block scans), D_6 ω_6 (from 26's normal forms + completeness probe) — §3.5. |
| 6. Status discipline | Failed predictions reported as failed; no after-the-fact relabelling of a failure. Over-labels: E2, E5, E6, "sufficient in nine cases". Under-labels: linearity (Cor. 25.7 now available). |

## 1. Errors, ranked by severity

No fatal error: every number of §§1–4 that the referee recomputed is right. The errors are in proofs of auxiliary steps,
in conventions, and in status labels.

* **E1 (moderate; §1.3 Remark (iii), used in §1.5 for the completeness of the enumeration).** "H_loc is invariant under
  commutations … runs never merge … a whole state's commutation class has the same run lengths throughout" is **false**: a
  letter commuting with `c` can move *into* a run. D_4 ω_1: `W1 W1 1 1 3 2 2 4` is whole, the commutation-equivalent
  `W1 W1 1 3 1 2 2 4` violates H_loc and is not whole; whole commutation classes with mixed run patterns: 49/136 (D_4 ω_1),
  436/689 (sl_6 ω_2), 374/562 (D_5 ω_1) (referee, own Foata classes). The *conclusion* actually used — the lexicographic
  normal form of a whole state is whole, with the same runs — is **true** (0 exceptions among all whole states of D_4 ω_1,
  sl_6 ω_2, D_5 ω_1, D_5 ω_5 (289 212), D_6 ω_1 (1 481 112)) and has a short
  correct proof: (1) in a lex-minimal word, two occurrences of `c` separated only by letters commuting with `c` are adjacent
  (if `c u_1…u_m c` with all `u_i` commuting with `c`: `u_1 < c` contradicts minimality by swapping `c, u_1`, and `u_1 > c`
  contradicts it by moving the second `c` left to `c c u_1…`); (2) two consecutive `c`'s are separated by a non-commuting
  letter in one word of the class iff in all; (3) for whole `s`, by Thm 26.5(a) consecutive runs are separated by a letter
  with `d(c,x) = 1`; so the runs of `lexnf(s)` are those of `s`, `F` is unchanged, `[P'_{lexnf(s)}] = [P'_s]`, and the gaps have
  the same `wt_c`. Repair: replace Remark (iii) by (1)–(3).
* **E2 (moderate; §0, §4 table, §4 comparison paragraph, §5 table, §6): "sl_4 ω_2 complex exact at all 180 states, `H_0 = L`"
  is not established by the argument given.** 23 Lemma 18.5 (used by `26_exactK.py`) proves exactness only where
  `C ⊗_Λ κ` is acyclic (178 states); at the 2 support states `dim H(C⊗κ) = 16` is only necessary (the script's own docstring
  says "a necessary condition, reported"), and it is not sufficient even with `H_0 = κ`, the bigraded Tor-match and generic
  exactness (counterexample in §3.4′). The claim is nevertheless **true**: referee's Lemma R26.1 + degree-wise computation
  at both support states (§3.4′, §6). Repair: cite Lemma R26.1 (or Lemma 4.4(b) + Cor. 25.7) for the support states; the
  derived statement "both complexes are *the* minimal resolution … [proved, given the two exactness checks]" then stands.
* **E3 (moderate, conventions; Def. 26.1, Lemma 26.1, Prop. 26.3).** `Ae_s ≅ Ag_s ⊗ F_s` and `G_st = dim_q g_sAg_t` are
  false when `N_s ≠ N_t`: with `g = r^{−1}x_iψ_i` (and `r^{−3}x^δψ_{w_0}`) `Ag_s` is the *lowest* summand, `Ae_s ≅ Ag_s⟨N_s⟩ ⊗
  F_s`, and `G_st = dim_q Hom(P'_s, P'_t)` for `P'_s := Ag_s⟨N_s⟩`, i.e. `dim_q g_sAg_t = q^{N_s−N_t}G_st`. klrw confirms
  this on all 1156 + 18496 representative pairs of sl_4 ω_2 / D_4 ω_1 (0 mismatches; 1416 / 12353 mismatches for the
  literal statement). Prop. 26.3's "then `k = 0`" holds for `P'`, not for `Ag` (`Ag_s ≅ Ag_t⟨N_t − N_s⟩`). All computations
  use `P'` (§4's offsets `o_T = N_{s_T}`), so no number changes. Repair: define `P'_s` in Def. 26.1 and restate.
* **E4 (minor; Lemma 26.4).** "`[q^0]G_st ≠ 0` iff `min_w(deg ψ_w + N_s + N_t) ≤ 0`" fails for odd parity (D_4 ω_1 example in
  §3.1; 1412 of 90 000 random pairs). Harmless for `s = t` and for whole pairs. Repair: add "and even" or restrict.
* **E5 (status; §0, §3.0, §3.2, §3.3, §6): P26.2 is not a certifiable prediction.** Front 21's result (1120 types, 12 366, the
  full by-`h` sequence) was committed at 02:14:08 (`f601a50`, sequence in the commit message), 21 §0 of that commit states
  "56 438 → 12 366 summands", and 26 says it read 21 §0 at the start (02:05). The brief's "committed at about 03:40" is wrong.
  The *computation* is independent (no 26 script reads 21's sl_6 ω_3 data before 02:28; the referee reproduces it from
  scratch). Repair: call it "an independent computation, agreeing with 21 §13 type by type", not a confirmed prediction.
* **E6 (status; §1 preamble): (S) is tagged "[lit]".** The project's record (24 §3.1 Application, R24b) has (S) as a hypothesis,
  "[expected, not proved here]", computed in three exact cases and at vertex states of the brane cups. Repair: "(S) hypothesis".

## 2. Gaps

* **G1 (exactness of the large complexes).** For D_5 ω_1, sl_6 ω_2, sl_6 ω_3 nothing beyond `d² = 0` and dimension counts was
  checked; the identification with the minimal resolution rests on Cor. 25.7 + Lemma 24.3 + 21 Lemma 4.4(b) + correctness of
  the products and of the Koszul-space linear algebra (§3.4). Recommended cheap closure: Lemma R26.1 at a handful of states
  (coinvariant check + degree-wise check up to `J = Σ deg` of the `Λ` generators `= Σ_c n_c(n_c+1)`: 10 for sl_4 ω_2, 22 for
  D_5 ω_1 and sl_6 ω_2, 28 for sl_6 ω_3), affordable at a few states at most; outside `supp L` Lemma 18.5 alone suffices.
* **G2 ((S)).** Algorithm 26.9 (and so the 76 / 1278 complements of D_5 ω_5 / sl_7 ω_3, P26.3 for D_5 ω_5) depends on (S),
  which is not proved in the project. For sl_6 ω_3 it is bypassed a posteriori by the match with front 21.
* **G3 (Algorithm 26.9′'s candidate set).** That every complement type sits at a state with ≤ 2 H_loc defects of size one
  is observed (3 cases); completeness for sl_7 ω_3 is certified only a posteriori by reaching Webster's count. Fine as
  labelled ("computed").
* **G4 (the 02:26 run is not reproducible from the current scripts):** `26_canon.py`/`26_whole.py` were changed after P26.2
  and `canon_A5_w3.json` overwritten (03:09). The referee's permutation-matrix match against the stored `terms_A5_w3.json`
  shows the 02:26 classes equal the current ones, so nothing is lost; but the write-up should say which script versions
  produced the stored files.
* **G5 (parameters).** The sl_6 ω_3 complex is at parameters 1 only (stated). D_5 ω_1 and sl_6 ω_2 are over the Laurent ring
  (referee: sampled at a random rational point, §6).

## 3. Claim-by-claim

### 3.1 Claim 1: the whole-state criterion (§1.1–1.2), line by line

* **Basis theorem / Lemma 26.1.** `dim_q e_sAe_t = Σ_w q^{deg ψ_w}/(1−q²)^n` (F1; dots only on black strands; reds never cross;
  black–red crossing degree `(α_c, ω_k) = δ_{ck}`) — correct. `w ↦ w^{−1}` gives `G_st = G_ts` — correct. Independent
  recomputation: `R26_gst.py` (own label/inversion formula `deg = C0 − Σ cd·O_s·O_t^π`, checked against explicit
  bijections on 900 random sl_6 ω_3 pairs, 0 mismatches).
* **Divided powers in the deformed algebra.** On a run the relations are `ψ² = 0`, `x_1ψ − ψx_2 = r_c = ψx_1 − x_2ψ`, and the
  braid relation is exact on `(c,c,c)` (README); so `ψ ↦ ψ/r_c` gives the ordinary nil-Hecke algebra, and
  `e_{c,k} = r_c^{−N}x^δψ_{w_0}` exists **after inverting `r_c`** (fine over the field `κ` with non-zero parameters, and over
  `ℤ[r^{±1}]`; not over `ℤ[r]`). Any `r^{−3}x^aψ_{w_0}` with `∂_{w_0}(x^a) = 1` is a rank-one idempotent of the same graded
  type, so "first of six normalisations with `g² = g`" (§4) is legitimate.
* **ERROR (precision; E3 below): the position of `Ag_s` in `Ae_s`.** Def. 26.1 says `Ae_s ≅ Ag_s ⊗ F_s` (balanced) and Lemma
  26.1 says `G_st = dim_q g_sAg_t`. For `g = r^{−1}x_iψ_i`: `ψ·g = ψx_iψ = ψ` (from `ψx_1 = x_2ψ + r`), so `NH_2·g` contains `ψ`
  in degree −2 while `NH_2(1−g)` does not; hence `NH_2 = NH_2g ⊕ NH_2g⟨2⟩` and in general **`Ae_s ≅ Ag_s ⊗ q^{N_s}F_s =
  Ag_s⟨N_s⟩ ⊗ F_s`**: `Ag_s` is the *bottom* summand. Consequently `G_st = q^{N_t−N_s}·dim_q g_sAg_t = dim_q Hom(P'_s, P'_t)`
  with `P'_s := Ag_s⟨N_s⟩`. Checked in klrw (`R26_klrwdim.py`, §6 below). Everything in §§1–3 is correct *for `P'_s`* (all
  statements are about `G`), and §4 uses exactly these offsets (`o_T = N_{s_T}`, arrows in element degree `1 + o_T − o_U`).
  But Prop. 26.3's "`Ag_s ≅ Ag_t⟨k⟩` … then `k = 0`" is literally false when `N_s ≠ N_t` (then `Ag_s ≅ Ag_t⟨N_t − N_s⟩`); it
  holds for `P'_s ≅ P'_t`. Repair: define `P'_s := Ag_s⟨N_s⟩` in Def. 26.1 and state Lemma 26.1 and Prop. 26.3 for `P'`.
* **Lemma 26.2** (parabolic double cosets): checked. Inversion set of a reduced product `xdy` as stated; pairs in `Inv(y)` and
  in `(dy)^{−1}Inv(x)` are same-colour (−2); `S_t^d ∩ S_s` is the Young subgroup with blocks `m_{RR'}`; the sums over `x` and
  over minimal `y` are `q^{−2N_t}R_t(q²)` and `q^{−2N_s+2N_d}R_s/R_d`. Correct.
* **ERROR (minor; E4): Lemma 26.4, second clause.** "`[q^0]G_st ≠ 0` iff `min_w(deg ψ_w + N_s + N_t) ≤ 0`" is false: the parity
  of `deg ψ_w` is constant over the bijections `s → t` (swapping the images of two equal-colour strands changes the inversion
  count with every third strand by an even amount) but can be odd, and `H_D ∈ ℤ[[q²]]`. Example (D_4 ω_1, own search):
  `s = 3 W1 4 2 2 W1 1 1`, `t = 3 4 2 W1 2 1 W1 1`: minimum −1, `[q^0]G_st = 0`; 1412 such pairs among 90 000 random pairs.
  For `s = t` (even parity, identity of degree 0) the clause is right, and for whole `s, t` Prop. 26.3's proof excludes odd
  negative minima (positivity), so no result is affected. Repair: "… iff some `D` with `δ(D) ≤ 0` and `δ(D)` even", or restrict
  to `s = t` / whole pairs.
* **Prop. 26.2.** "⇐": `[q^0]G_ss = dim End(P'_s)_0 = 1` excludes a graded decomposition (graded indecomposable = indecomposable
  for f.g. graded modules over this locally finite, bounded-below algebra; Gordon–Green — worth a citation). "⇒": positivity
  gives `End(P_T)_{<0} = 0`, `End(P_T)_0 = κ`; `End_0 = κ` (not just a division algebra) uses that the degree-0 part of the basic
  algebra is `∏ κ`, which is how 24 Thm 24.2 is stated (`B_0 = ∏_T κ`, base change to `κ ⊇ ℚ` justified there). Correct;
  positivity is used exactly in "⇒" and in Prop. 26.3.
* **Prop. 26.3.** The argument uses only `G_st = G_ts` and positivity for *all* pairs of types (`C' ∈ δ + qℕ[[q]]`): if `T ≠ U`,
  `G_st = q^mC'_{TU} = q^{−m}C'_{UT}` starts in degree `≥ |m| + 1`; if `T = U`, `q^{2m}C'_{TT} = C'_{TT}` forces `m = 0`. So
  "`[q^0] ≠ 0` ⇒ isomorphic" needs nothing more: there is no radical issue, because `[q^0]G_st ≠ 0` forces `T = U` and shift 0,
  and then an isomorphism exists abstractly (the write-up never needs a specific degree-0 map to be invertible; §4's
  complement construction does, and checks `M = (a_ib_j)` invertible). Correct, modulo E3's shift convention.
* **Cor. 26.3′** follows. **Lemma 26.6's normalisation remark** is fine; the arrow quiver is connected in all six cases
  recomputed (`R26_logs/terms_*.log`: 1 component), so Lemma 24.3 leaves one global constant, fixed by `H_0 = L`.
* **Independent recomputation of `G_st` (all pairs).** `R26_terms.py` builds `C'` for all type pairs from the referee's own
  classes and matches front 26's types by `[q^0]⟨b_mine, b_theirs⟩` = permutation matrix: sl_4 ω_2 34/34, D_4 ω_1 124/124,
  sl_5 ω_2 143/143, sl_6 ω_2 561/561, D_5 ω_1 449/449 (Ext polynomials equal type by type in all five), sl_6 ω_3 see 3.2.
  Arrows 180/948/1126/5766/4412 = F21c. klrw-based dimensions: §6.

### 3.2 Claim 2: §1.7, complements from the Gram matrix

* **Lemma 26.7** is correct and in fact uses only positivity (`C'_{TU} ∈ δ + qℕ[[q]]` for the true basis) and palindromic
  coefficients; (S) is not used inside it. **Lemma 26.8** needs (a) `[P'_s]` bar-invariant and (b) every `b_T` bar-invariant
  (= (S) in the positivity normalisation). (a) is not stated: it holds because `e_s` is fixed by the flip `⋆`, so
  `D(Ae_s) ≅ Ae_s`, `[Ae_s] = F_s[P'_s]` with `F_s` palindromic and `K_0` free over `ℤ[q^{±1}]` — one sentence to add (and it is
  another reason why the balanced `P'_s = Ag_s⟨N_s⟩`, not `Ag_s`, is the right object: by the computation of E3, `D(Ag_s) = Ag_s^⋆ ≅ Ag_s⟨2N_s⟩`).
* **Algorithm 26.9 is sound and deterministic.** It only ever acts on a candidate with `d(s) = 1`; then exactly one unknown
  type has `c_U = 1` and `r = b_U`; after adding `U`, every other source of `U` drops to `d = 0`, so `U` cannot be added twice
  (the update is sequential, `26_canon.py` recomputes `d` after each addition). Sources containing a missing type with
  multiplicity 2 (`d = 4`) or two missing types (`d = 2`) are never used directly; they are explained later or the algorithm
  stalls with `d ≥ 2` left — which is detected ("left: 0" in the logs). So it cannot miscount; it can only fail to complete.
  Referee's run (own code, `R26_block.py`, sl_6 ω_3): before completion `d` takes the values {0: 3288, 1: 606, 2: 324,
  4: 32} on the 4250 candidates — the `d = 2, 4` cases occur and are resolved; all pairings ≥ 0 and all `d ≥ 0` asserted at
  every step; **+117 → 1120**, nothing left.
* **Label of (S).** §1 tags (S) "[lit]". The project's own record does not support this: 24 §3.1 (Application of Lemma 24.3)
  states (S) as a hypothesis, "[expected, not proved here]", computed in three exact cases; 21 §13 computed `c_T = k_T` (vertex
  characters palindromic) for the 1120 sl_6 ω_3 types; R24b repeats this. So "[lit]" must go: (S) is a **hypothesis**, computed
  for sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (all states, 24 §3.1) and at the vertex states of the brane cups (21 §§12–13). Lemma 26.7–26.9 are
  correctly labelled "given positivity and (S)". For sl_6 ω_3 the dependence on (S) is removed a posteriori by the type-by-type
  match with front 21 (which does not use (S)); for D_5 ω_5 (+76) and sl_7 ω_3 (+1278) it is not.
* **1003 + 117 = 1120 against the brane, type by type**: see §6 (`R26_terms.py --r8`).

### 3.3 Claim 3 (a): Lemma 26.6 (terms from the Cartan matrix)

Proof checked: `Hom(P'_T, −)` exact; `dim_q Hom(P'_T, P'_U⟨h⟩) = q^hC'_{TU}` (convention `Hom(P⟨k⟩,P'⟨k'⟩)_d = (gAg')_{d+k−k'}`);
`dim_q Hom(P'_T, L) = δ_{Tc}` (L in degree 0, head of `P'_c`); Euler characteristic of the bounded complex gives
`Σ_h (−1)^h q^h Σ_U C'_{TU}e_{U,h} = δ_{Tc}`, i.e. `C'(q)E(−q) = e_c`, `E(t) = C'(−t)^{−1}e_c`; linearity makes the sign `(−1)^h` and
the power `q^h` determine `h`. Signs and regrading correct. Two remarks: (i) "linear in this normalisation" requires that the
balanced normalisation of *all* classes (incl. complements) is a positivity normalisation and that Lemma 24.3 leaves one
constant — i.e. the arrow quiver is connected; the write-up's Remark (i) says this, but the connectivity was not checked:
it holds (1 component) in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5, D_6 ω_1 (referee). (ii) With Cor. 25.7
the hypothesis "linearity" is a theorem, so (26.6) is proved for these cups modulo the literature (and (S) where complements
occur). Recomputed from the referee's own `C'`: §6 (all six cups + D_5 ω_5 + D_6 ω_1; P26.2 and both P26.3 numbers reproduced).

### 3.3 Claim 3 (b): was P26.2 recorded before front 21's result could be seen? (git, mtimes, scripts)

Facts (from `git log --date=iso`, all times −0800, 2026-11-30):
* `f601a50` **02:14:08** "Koszul route (21) round 8 — the sl_6 w3 cup …: 1120 types …; 56438 brane summands -> 12366; terms
  1,21,62,171,377,670,1028,1353,1678,1644,1678,1353,1028,670,377,171,62,21,1; …" — adds `21_data/r8_types_A5_w3.json` and
  modifies `21_koszul_route.md`; `e520726` 02:14:23 updates STATUS.md. **The brief's "committed at about 03:40" is not what
  git says**: the round-8 result was in the repository 13 minutes before the 02:27 stamp, with the full sequence in the
  commit message.
* In that commit, 21's **§0 (Summary)** already contains "the minimal model is linear: 56 438 → 12 366 summands, palindromic,
  cover `H^*(Gr(3,6))`" (line 327), and 21's RESUME NOTES (lines 263–264) the full by-`h` sequence. Front 26's own resume note
  says it read "21 §§0, 1, 4, 12" at 02:05 (and *not* §13, `r8_*`). Whether §0 already carried the round-8 bullet at 02:05
  cannot be decided from git (21's working copy was being edited 01:40–02:14); it certainly did by 02:14.
* 26's §3.0 states the mtimes of the r8 files honestly (01:52–02:13) but not the 02:14 commit nor the §0 sentence; its
  heading "before reading anything of the other agent's sl_6 ω_3 computation" cannot be certified.
* Scripts: no 26 script used for P26.2 reads front 21's sl_6 ω_3 data. `grep` over `26_*.py`: only `26_compare_r8.py` reads
  `21_data/r8_types_A5_w3.json`; its mtime is 02:28:13 = the start of its run (log `compare_r8_A5_w3.log`), i.e. it was written
  between 02:27 and 02:28. `26_terms.py` (mtime 02:26:05) reads only `26_data/whole_*`, `canon_*` (and `23_data/wholebig_*`,
  `21_data/types.json` under `--validate`, not used for A5_w3: the log shows `--controls`). `26_canon.py`, `26_whole.py` read
  no 21 data. The numbers of P26.2 are the output `26_logs/terms_A5_w3.log` (02:26:31) of a fixed formula with no tunable
  input; Webster's count 1120 is public (and was predicted in P26.1 at 02:09 from the Kostant count).
* Caveat on reproducibility of the 02:26 run: `26_canon.py` and `26_whole.py` were modified after the prediction (03:08,
  03:09) and `canon_A5_w3.json` was overwritten at 03:09; the stored `terms_A5_w3.json` (02:26) is from the earlier version.
  This does not matter, because the referee recomputed everything independently (below).

**Verdict.** The *content* of P26.2 is sound: the referee's independent code (no 26 module, own completion, own linear
extension of the heap, own Foata classes) reproduces 1120 types, 12366 summands and the sequence exactly
(`R26_logs/terms_A5_w3.log`). But the *prediction status* ("recorded before reading anything of the other agent's
computation") is not certifiable and probably false in spirit: the total 12 366 was in 21 §0 and in the git log from 02:14,
and the agent declared it read §0. Repair: relabel P26.2 as "computed independently of the brane; agrees with 21 §13 type by
type" and drop "prediction … confirmed"; keep the timing paragraph and add the 02:14 commit and the §0 sentence.

### 3.4 Claim 4: the brane-free complexes — what is and is not established

**Precise statement (referee).** Fix a cup (simply-laced `g`, minuscule `ω`, char-0 field, non-zero parameters — the point 1
is allowed). Let `{g_T}` be the idempotents of §4 (whole: products of divided powers; complements: `g_s − Σ ε_T`), `P'_T =
Ag_T⟨o_T⟩`, `B = End(⊕P'_T)^{op}` graded by these offsets, `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`, `K_• e_c` as in 21 Lemma 4.4.
Then **the stored complex `⊕_T Ag_T ⊗ (K_h e_c)_T^* , d = Σ α ⊗ α^∨⌟` is the minimal projective resolution of `L`** provided
1. `{g_T}` is a complete set of primitive idempotents up to isomorphism and the regrading is a positivity normalisation
   (`B_0 = ∏κ`, `B_{<0} = 0`): proved for whole types (Prop. 26.2/26.3), for complements given (S) (Alg. 26.9) — and in all
   cases *computed* (`C'_0 = I`, no negative coefficient, number of classes = Webster's count);
2. the arrow quiver of this grading is connected (computed: 1 component in all eight cases recomputed, `R26_logs/terms_*.log`), so by
   Lemma 24.3 it is Webster's normalisation up to one constant, fixed by `H_0 = L` in degree 0;
3. **linearity of the minimal resolution in Webster's normalisation — now a theorem (25 Cor. 25.7, refereed R25, modulo the
   literature)**; then 21 Lemma 4.4(b) identifies the minimal resolution with `B ⊗_{B_0} K_• e_c`;
4. the computer algebra is right: each `α_{TU}` is a non-zero element of the one-dimensional `B_1(T,U)` (element degree
   `1 + o_T − o_U`, `[q^1]C'_{TU} = 1`), the 2-path products are exact, `R` and `K_h e_c` are computed correctly.
Nothing else is needed — in particular **no direct exactness check and no brane** (§4's "given that the brane resolves `L`
(22, 5 states)" and "21 §13.6's linearity" are superseded by Cor. 25.7, which is about the true minimal resolution). The
consistency checks performed (`d² = 0`; `dim K_h e_c` = (26.6) for every `(T,h)`, which Lemma 4.4(a) forces; `rank(B_1⊗B_1 →
B_2) = [q^2]C'`, which is *not* needed) test item 4 only partially: `d² = 0` and the Koszul dimensions would also hold for a
wrong but consistent `R` only by accident, so they are good evidence, not proof, of item 4.
**Not established:** item 4 is a computation (unrefereed until now; sampled below); for sl_6 ω_3 everything is at parameters 1
only; for D_5 ω_5, D_6 ω_1, sl_7 ω_3 there is no complex. **Direct exactness** was checked by 26 only for sl_4 ω_2 and only at
the 178 states outside `supp L` (E2); the referee closed the two support states (§3.4′).

### 3.4′ Exactness at the support states — a closing lemma (referee)

The coinvariant criterion (23 Lemma 18.5) at a support state `u` only gives `dim H(C ⊗_Λ κ) = 2^r` (`C = e_uP_•`). This is
**not sufficient**, even together with `H_0(C) = κ`, the bigraded Tor-match and generic exactness: over `Λ = κ[x,y,z]` the
minimal complex `Λ(−6) → Λ(−4)^3 → Λ(−2)^3 → Λ` with `d_1 = (x,y,z)`, `d_2 = (s_1, s_2, 0)` (two Koszul syzygies), `d_3 =
(0,0,z)^T` has `d² = 0`, all four properties, and `H_1 ∋ [s_3] ≠ 0`. What does suffice:

**Lemma R26.1.** Let `Λ` be a positively graded polynomial ring with generators of degrees `a_1,…,a_r`, `C` a bounded complex of
f.g. graded free `Λ`-modules, `J ≥ a_1 + … + a_r`. If (i) `dim H_*(C ⊗_Λ κ) = 2^r` and (ii) in every internal degree `j ≤ J`,
`H_*(C)_j = κ` for `(h, j) = (0, 0)` and `0` otherwise, then `C` is a resolution of `κ`.
*Proof.* `H_0 = κ ⊕ H_0^{>J}` (`Λ_+` maps degree 0 into degrees `a_i ≤ J`, where `H_0` vanishes). Universal-coefficient
spectral sequence `E²_{pq} = Tor_p^Λ(H_q(C), κ) ⇒ H_{p+q}(C ⊗ κ)`, internal degree preserved. The part `Tor_p(κ,κ)` lives in
internal degrees `≤ Σa_i ≤ J`, everything else (`X_0 = H_0^{>J}`, `X_q = H_q`, `q ≥ 1`) in degrees `> J`; so no differential
connects the two parts and `Tor_*(κ,κ)` (total `2^r`) survives. If some `X_q ≠ 0`, take `q` minimal: `E²_{0,q} = X_q ⊗ κ ≠ 0`
(Nakayama), nothing can hit it (sources `E_{r, q−r+1}` have `q−r+1 < q`) and nothing leaves it (`p = 0`); so it survives and
`dim H(C⊗κ) > 2^r`, contradicting (i). ∎
Then `H_0(P_•)` is a quotient of `P'_c` with the character of `L`, hence `= L`.

**Applied to sl_4 ω_2** (`r = 4`, `a = (2,2,2,4)`, `J = 10` suffices): (i) `R26_exact.py coinv` gives `[1,4,6,4,1]` at both
support states and acyclicity at the other 178 (log `R26_logs/exact_A3_w2_coinv_all.log`); (ii) `R26_exact.py degree --J 16`
at both support states (logs `R26_logs/exact_A3_w2_degree_J16_*.log`, see §6). So **front 26's sl_4 ω_2 complex is exact
with `H_0 = L`** (given the exactness of klrw's products, at parameters 1) — the write-up's claim is true, but its argument
was incomplete at 2 of the 180 states. The same lemma closes 23's support states wherever (ii) can be computed.

### 3.5 Claim 5: the local criterion and the class counts

* **Thm 26.5(a)** (H_loc necessary): proof checked — the transfer `d` is run-minimal, its inversions are the pair (−2) and
  both moving strands against `u` (`2wt_c(u)`), `m_{RR'} = a−1, 1, 1, b−1`, `δ = 2(wt − a − b + 1)`, and Prop. 26.2 needs `δ > 0`.
  Correct. Remark (ii) (other transfers) not re-derived. **Remark (iii) is false as stated (E1).**
* **H_loc ⟺ whole, all states** (referee, vectorised H_loc checked against a direct implementation on 6000 random states):
  **D_5 ω_5, all 4 989 600 states: 0 exceptions either way** (`R26_logs/scan_D5_w5.log`); D_6 ω_1 see below. So (b)'s
  "sufficient" holds on all states there, not only on normal forms.
* **Counts recomputed:**

| case | method (referee) | whole states | commutation classes | iso classes | completion | 26 |
|---|---|---|---|---|---|---|
| sl_6 ω_3 | full block (831 600) | 96 484 | 1251 | **1003** | +117 = 1120 | same |
| D_5 ω_5 | full block (4 989 600), streaming | 289 212 | 2216 | **1554** | +76 = 1630 (9574 candidates, 584 unexplained, `d` ∈ {1: 448, 2: 136}) | same |
| D_6 ω_6 | 26's 46 027 H_loc normal forms, own exact test + own invariants | 45 001 of 46 027 whole | — | **22 764, identical partition** | — | same |

  D_6 ω_6 completeness probe: 300 random words whose closed run pairs satisfy H_loc (not restricted to normal forms): 293
  whole, and **every one has its lexicographic normal form in 26's list** (whole); 7 not whole (`R26_logs/thresh_D6_w6.log`).
  E_6 ω_1 and sl_8 ω_4 were not recomputed (the exact filter is 2–4× D_6 ω_6's 22 min in the referee's numpy).
* The 1026 non-whole H_loc forms of D_6 ω_6 all have `[q^0]G_ss = 2` (referee): consistent with 26's description (one extra
  double coset with `δ = 0`).

### 3.6 Claim 6: status discipline

* P26.1 (02:09) failed in 6 of 7 cases and is reported as failed (§1.4, §6 "Refuted"); the expected failure mode stated
  with it (NH_3 idempotents) was wrong, and §1.4 says so. Thm 26.5(b) was withdrawn after sampling and the H_loc-only logs
  kept as superseded. No after-the-fact relabelling of a failed prediction found.
* Over-labels: (S) "[lit]" (§1 preamble); "exact at all 180 states, `H_0 = L`" (§0, §4 table, §5 table, §6); P26.2 "predicted
  … then confirmed" (§0, §3.0, §3.2, §6); Theorem 26.5 "sufficient in nine cases" (§0) — for D_5 ω_5, D_6 ω_1, sl_7 ω_3 it is
  checked on H_loc normal forms only, not on all states (the referee checked all states of D_5 ω_5 and D_6 ω_1, §6).
* Under-labels (now outdated): §3.1 Remark (ii), §5 table and §6 "(26.6) proved given linearity; linearity … a theorem only at
  chamber types": after 25 Cor. 25.7 (committed 04:38, one minute before 26) (26.6) holds for every cup whose classes form a
  connected positivity normalisation. P26.3 (D_5 ω_5 20108, D_6 ω_1 14020) is then no longer conditional on linearity; D_6 ω_1
  (all types whole) needs neither (S) nor a brane, D_5 ω_5 still needs (S) for its 76 complements.
* Remark (iii) of Thm 26.5 states two false claims as facts (E1).

## 4. Cosmetic

* "Theorem 26.5" mixes a proved part (a), a computed part (b) and a refuted part (c); call (a) the theorem and move (b), (c)
  to an observation.
* §1.1 "`F_s(q) = q^{−N_s}R_s(q²)`" and "`Ae_s ≅ Ag_s ⊗ F_s`": see E3; the same sentence calls `F` "balanced" — the module
  is not.
* §1.4 table: column "whole normal forms (H_loc / exactly whole)" — for the six scanned blocks these are commutation classes
  of whole states (the referee's Foata counts agree: 34, 136, 155, 689, 562, 1251, and 2216, 2352 for D_5 ω_5, D_6 ω_1).
* §3.0 heading spans two lines with `###` twice.
* §4: "Exactness … control `d² ≠ 0` at 144" — the control is for `d²`, not for exactness; say "negative control".
* §5 costs table: E_7 ω_7 row "`2!3!4!6!5!4!3!`" — content of `ω_7 + ω_7` in E_7 should be stated; not checked.
* Lemma 26.11 calls `v` "sorted thick"; the proof that the double coset is unique (each colour is one run of `v`, so
  `S_v` = all colour-preserving bijections) deserves one sentence.

## 5. Repair list for a fixer

1. Def. 26.1 / Lemma 26.1 / Prop. 26.3 / Lemma 26.8 (E3): define `P'_s := Ag_s⟨N_s⟩` (`Ae_s ≅ P'_s ⊗ F_s`, `F_s` balanced),
   state `G_st = dim_q Hom(P'_s, P'_t) = q^{N_t−N_s} dim_q g_sAg_t`, and "isomorphic without shift" for `P'`. Cite the klrw check.
2. Lemma 26.4 (E4): "non-zero iff some double coset has `δ(D) ≤ 0` *and even*"; note the parity of `deg ψ_w` is constant on
   bijections `s → t` (one line), so for `s = t` the stated criterion is right.
3. Thm 26.5 Remark (iii) (E1): replace by the three-step lex-normal-form argument; delete "H_loc is invariant under
   commutations" and "the same run lengths throughout"; keep "its lexicographic normal form is whole" (now proved).
4. §0, §4, §5, §6 (E2): "exact at all 180 states" → "exact at the 178 states outside `supp L` by Lemma 18.5; at the two
   support states by Lemma R26.1 (referee) with the degree-wise check `R26_exact.py`"; or by Lemma 4.4(b) + Cor. 25.7.
5. §1 preamble (E6): (S) is a hypothesis, not [lit].
6. P26.2 (E5): retitle §3.0/§3.3 "independent computation", add the 02:14 commit and the 21 §0 sentence to the timing
   paragraph; in §0/§6 replace "predicted … then confirmed" by "computed without the brane; equal to 21 §13 type by type".
7. Linearity (§3.1 Remark (ii), §4 "given that the brane resolves L", §5 table, §6 Open (6)): replace by 25 Cor. 25.7 and
   state the precise theorem of §3.4 (items 1–4); note the arrow-quiver connectivity (computed) needed for Lemma 24.3.
8. §0 "sufficient in nine cases": "on all states of the six scanned blocks and of D_5 ω_5, D_6 ω_1 (referee), on all H_loc
   normal forms of sl_7 ω_3".
9. Lemma 26.8: add the sentence why `[P'_s]` is bar-invariant (`e_s` fixed by `⋆`, so `D(Ae_s) ≅ Ae_s`, `F_s` palindromic).
10. Optional: Prop. 26.2 — cite graded Krull–Schmidt / Gordon–Green for "graded indecomposable ⇒ indecomposable".

## 6. Verified independently (scripts, logs)

All scripts are the referee's (`checks/R26_*.py`), import no `26_*` / `23_*` module, and read front 26/21 files read-only.
* `R26_gst.py` — library: Cartan data, content `ω_k + ω_{k*}`, **Kostant-partition count of simples** (34, 143, 561, 124,
  449, 1120, 1630, 1624, 7914, and 32948, 50604, 97301 for D_6 ω_6, E_6 ω_1, sl_8 ω_4 (`misc.log`) — equal to the numbers
  used by 26), crossing degrees, own vectorised degree formula (checked
  against explicit bijections, 900 random sl_6 ω_3 pairs, 0 mismatches), series `G_st`, Foata normal forms.
* `R26_block.py` (logs `R26_logs/block_*.log`) — full block scans: whole states / iso classes / commutation classes / completion:
  sl_4 ω_2 132 / 34 / 34 / —; D_4 ω_1 2104 / 124 / 136 / —; sl_5 ω_2 2104 / 143 / 155 / —; sl_6 ω_2 47932 / 561 / 689 / 0 new
  (1383 candidates); D_5 ω_1 47932 / 449 / 562 / 0 new; **sl_6 ω_3 96484 / 1003 / 1251 / +117 = 1120** (4250 candidates, 962
  unexplained before completion). Identity `[q^0]` matrix on representatives, off-diagonal lowest exponent ≥ 1 everywhere.
* `R26_terms.py` (logs `R26_logs/terms_*.log`) — `C'` from the referee's own classes, (26.6) with the referee's own linear
  extension of the heap: sl_4 ω_2 100, D_4 ω_1 554, sl_5 ω_2 692, sl_6 ω_2 4273, D_5 ω_1 2854, **sl_6 ω_3 12366 with
  `1,21,62,171,377,670,1028,1353,1678,1644,…`**; types matched to 26's by a permutation matrix of `[q^0]⟨b, b'⟩` and Ext equal
  type by type (five small cases); arrows 180/948/1126/5766/4412/13772; arrow quiver connected in all six; numerical
  Koszulity totals 1668 / 38450 / 47972 / 1 220 409 / 817 462 (= 26 §3.5), no negative coefficient.
* **sl_6 ω_3 against front 21, type by type** (`R26_terms.py A5_w3 --r8`, log `R26_logs/terms_A5_w3.log`): the referee's 1120
  classes (1003 whole + 117 own complements) vs front 26's 1120 (`26_data/terms_A5_w3.json`): `[q^0]⟨b, b'⟩` is a permutation
  matrix, Ext equal 1120/1120. Every one of the 3264 Foata classes of the 6240 vertex states of `22_data/brane_A5_w3.json.gz`
  decomposed as `[P'_v] = Σ c_U(q) b_U` by solving `C'(q)c = ⟨b, m_v⟩` (all 3264 at once): all `c_U` non-negative, palindromic and
  terminating; footprints (`F_v·c_U`, per vertex-state class) all distinct (1120); front 21's footprints from `spans` centred
  by `selfdual_shift` (no type with `None`; all vertices of one state class agree): all distinct (1120). **Matched 1120/1120
  by the full vertex footprint, Ext polynomial equal 1120/1120**; 21's totals recomputed from its rows: 12366 with the same
  sequence. Numerical Koszulity of the 1120 classes: 0 negative coefficients, total 7 675 738 (= 26 §3.5) (log
  `R26_logs/terms_A5_w3_r8slow_stopped.log`, the first run, stopped by the referee in the slow footprint loop; rerun vectorised).
* **sl_4 ω_2 complex `26_data/kosz26_A3_w2.json`**: `R26_d2.py` — `d² = 0` at all 93 sources with `h ≥ 2` (1836 2-paths) at a
  random rational parameter point (the file is over the Laurent ring), stored idempotents `g² = g`, control (one component
  doubled) fires (log `R26_logs/d2_A3_w2.log`); `R26_exact.py coinv` (own coinvariant reduction, parameters 1) — 178 states
  acyclic, both support states `[1,4,6,4,1]` (log `exact_A3_w2_coinv_all.log`); `R26_exact.py degree --J 16` at both support
  states — the finite complexes `(e_uP_•)_j`, `j ≤ 16`, computed exactly (chain dimensions up to 2128): homology only
  `H_0 = κ` in degree 0 (logs `exact_A3_w2_degree_J16_W2_2_1_3_2_W2.log`, `…_W2_2_3_1_2_W2.log`). With Lemma R26.1 (`Σa_i = 10 ≤
  16`): **the complex is exact with `H_0 = L`** (parameters 1). Per-type Ext multiset of the file = referee's (26.6).
* **D_5 ω_5** (`R26_scan.py`, `R26_terms.py`; logs `scan_D5_w5.log`, `terms_D5_w5.log`): full block, 289 212 whole states,
  H_loc ⟺ whole on all 4 989 600 states, 2216 Foata classes, 1554 iso classes, own completion +76 = 1630 (Kostant count);
  `C' ∈ I + qℕ[[q]]` symmetric, 21354 arrows, connected; **(26.6): 20108 summands, `1,26,109,211,496,773,1312,1567,2253,2103,
  2406,…`** = P26.3; types = 26's by a permutation matrix, Ext equal 1630/1630.
* **D_6 ω_1** (logs `scan_D6_w1.log`, `terms_D6_w1.log`; first attempt killed by the watchdog at 4 GB while classifying all
  1.48 M whole states, `scan_D6_w1_killed_mem.log`; rerun on one whole state per Foata class): 14 968 800 states, 1 481 112
  whole, H_loc ⟺ whole on all states, 2352 Foata classes, **1624 classes = Kostant count**; `C'` positive, 19366 arrows,
  connected; **(26.6): 14020, `1,15,87,251,427,612,971,1250,1349,1364,1366,…`** = P26.3; Ext equal type by type 1624/1624. Since
  all types are whole here, (26.6) needs neither (S) nor a brane: with Cor. 25.7 the D_6 ω_1 terms are a theorem modulo the
  literature and the correctness of this enumeration.
* **Large complexes, `d²` sampled with the referee's product loop** (`R26_d2.py`, klrw products, the stored Laurent
  coefficients evaluated at a random non-zero rational point for the Laurent-ring files): D_5 ω_1 (`kosz26_D5_w1.json`) 400
  random sources with `h ≥ 2`, 39 547 2-paths: `d² = 0` everywhere, `g² = g` for all 400 stored idempotents, control fires
  (log `d2_D5_w1_400.log`; also 40 sources at another point, `d2_D5_w1.log`); sl_6 ω_2 (`kosz26_A5_w2.json`) 400 sources,
  45 182 2-paths: `d² = 0`, `g² = g`, control fires (`d2_A5_w2_400.log`); **sl_6 ω_3** (`kosz26p1_A5_w3.json`, parameters 1)
  300 random sources, 65 851 2-paths: `d² = 0` everywhere, the stored idempotents of all 300 sampled summands (whole, `NH_3`
  runs, complements `g_s − Σε_T`) satisfy `g² = g`, control fires at 14 targets (`d2_A5_w3_300.log`). Summands by `h`: D_5 ω_1 `1,12,52,105,145,279,316,352,330,…` (2854), sl_6 ω_2 `1,15,42,118,207,367,481,619,573,…`
  (4273), sl_6 ω_3 `1,21,62,…,1644,…` (12366) — **equal to front 21's minimal models** (21 §11.5, §13); per-type Ext multisets
  of the files = the referee's (26.6) (D_5 ω_1, sl_6 ω_2, sl_4 ω_2).
* `R26_thresh.py D6_w6` (log `thresh_D6_w6.log`, 22 min, 0.17 GB): own exact wholeness test on 26's 46 027 H_loc normal forms
  (45 001 whole, the other 1026 have `[q^0]G_ss = 2`); own invariants (`δ(s,v)` for 60 random sorted-thick `v`, one bijection
  each) + exact tests (46 734) → 22 764 classes, **partition identical** to `26_data/iso_D6_w6.json.gz`; completeness probe
  (random H_loc words, 293 whole, all with lex normal form in 26's list).
* `R26_misc.py` (log `misc.log`): E1's counterexamples to Remark (iii) (D_4 ω_1, sl_6 ω_2, D_5 ω_1; lex normal forms always
  whole) and E4's counterexample to Lemma 26.4 (parity constant, 1412 / 90 000 pairs).
* `R26_klrwdim.py` (logs `R26_logs/klrwdim_{A3_w2,D4_w1}.log`) — **graded dimensions of `g_sAg_t` computed in klrw** (rank of
  `g_s·basis·g_t`, parameters at random non-zero rationals, `g = r^{−1}x_iψ_i`, `g² = g` checked) against the combinatorial
  `G_st`, for all pairs of Foata-class representatives of whole states (sl_4 ω_2: 1156 pairs, D_4 ω_1: 18496 pairs) in element
  degrees −3…3/4: **0 mismatches with `dim(g_sAg_t)_e = [q^{e−N_s+N_t}]G_st`; 1416 resp. 12353 mismatches with the literal
  `dim(g_sAg_t)_e = [q^e]G_st`** (all at pairs with `N_s ≠ N_t`). Example: `s = W2 W2 1 2 2 3`, `t = W2 2 1 3 2 W2`:
  `G_st = q^3 + 4q^5 + …`, `dim_q g_sAg_t = q^4 + …`, `dim_q g_tAg_s = q^2 + 4q^4 + …`. This confirms Lemma 26.1 for the
  balanced `P'_s = Ag_s⟨N_s⟩` and E3.
