# 08 — A normal form of the differential for cyclic words

## REVISION NOTES (after the referee report `R08_11_referee.md`, 2026-11-29)

The referee found no fatal error; Props. 1.3 and 1.4 are correct (R08_11 §A.1), the latter with a gap.
What was changed, by point of the report (§ "Errors, by severity"):
* **Point 3 (Prop. 1.4, repairable gap).** The existence of the dot-free monomial was not argued. The
  hypothesis "single cycle" is now "connected, with exactly one cycle" (`L = |F|`), and the existence is
  proved by orienting the cycle cyclically and every other link towards it (the referee's one-line repair,
  written out in the proof, paragraph *Existence*). **Post-referee, not refereed:** that paragraph. The rest
  of the proof of 1.4 (the deficit, monotonicity, homological degree) passed the referee pass and is
  unchanged. Check: `checks/F08_prop14.py` (log `checks/F08_logs/prop14.log`: 542 connected unblocked pure
  families with `L = |F|` at random vertices of 240 random words, 80 of them with tails; deficit by the
  referee's degree calculus, the orientation monomial satisfies the conditions and is the unique dot-free
  solution in every case; 0 failures).
* **Point 6 (Prop. 1.3, cosmetic).** "a configuration whose link graph has a cycle" → "whose link graph is
  connected and has a cycle" (without "connected" the sentence is false: a pure pair-4-cycle together with a
  mover linked to nothing has `L = |F|`); one sentence added on the vacuous case (`L < |F|` or some `a_c < 0`:
  no homogeneous element). Proof unchanged (passed the referee pass).
* **Point 7 (counts at length 9, cosmetic).** Re-read `checks/08_logs/hres_Hplus_9.log` (the kernel line of
  `08_hsolve.py` is printed *before* the header line of its word, source lines 127/133, which is how the
  first reading went wrong) and the kernel sizes stored in the 15 data files: the run stopped after 15 `A_2`
  words; **13 of 15 exact; the exceptions are `112212212` (kernel 2, 43 residual components) and
  `112221212` (kernel 12, 39), both with `|Same| = 4`; `112212112` is exact.** 9 of the 15 words have a
  kernel (`111212112` 4, `111221112` 2, `111221212` 12, `112112112` 4, `112121112` 4, `112122112` 2,
  `112212112` 2, `112212212` 2, `112221212` 12); in 7 of them the `H⁺` quotient is the G-representative, the
  other two are the two exceptions. Corrected in §0 (row 8.1), §8 (Computation 8.1, end of §8), §9 and §10;
  Remark 8.4 was already right. Added, from the referee's independent runs (R08_11 §D.3,
  `checks/R08_logs/json_div9.log`, `json_len9.log`): with 11's transport formula in place of `H⁺` the division is
  exact and its quotient is the stored `N_T^mon` (the G-representative) for all 15 `A_2` words of length 9
  with stored files, including the two `H⁺` exceptions and all 9 with a kernel, and for the 14 `D_4` words of
  length 8 of `list_division9.txt` [computed, by the referee].
* Nothing else was changed. The [computed] statements are unchanged apart from the counts above; the
  resume notes below are kept as they were at hand-over (the runs they list as running were not resumed).

## RESUME NOTES (keep at the top; updated after every result)

* **Finished (logs `checks/08_logs/`, data `checks/08_data/`):**
  * Tools: `08_comb.py` (degree calculus, DFS enumeration of homogeneous elements, pure Python), `08_alg.py`,
    `08_solve.py` (dot-free completions), `08_dotted.py` (`N_T`, `--monotone`, gauge condition G), `08_local.py`
    and `08_pieces.py` (closed local pieces), `08_gauge.py`, `08_gen.py` (drawing generator), `08_hsolve.py`
    (residual of 06 (★) for `h = H⁺` and the missing homotopy terms), `08_hplus2.py` (homotopy `H⁺'`),
    `08_local_division.py` (division at the thresholds), `08_dataset.py`, `08_coverage.py`, `08_space.py`,
    `08_leading.py`, `08_verify.py`, `08_batch.py`, `08_typesearch.py`, `08_prop13.py`.
  * §3: no dot-free normal form (fails at length 7 and at every minuscule threshold).
  * §4/§10: normal form `N_T^mon` (+ gauge condition G); unique iff no pure pair-4-cycle at length ≤ 8;
    further gauges from length 9.
  * §5: dot-free forms = `N_T` conjugated by unique two-term gauges (3 classes).
  * §6: Prop. 6.2 (leading dotted part), > 1000 components; drawing generator limited (§7).
  * **§8: `N_T^mon` = quotient of the division of 06 with `H⁺'` (Definition 8.3) for 75/78 words of length
    7–8 with cycle-free prefix; with `H⁺` at the `sl_8 ω_4` and `D_6` thresholds and the B-configurations of
    `E_6`, `E_7` (closed pieces); not at the N-configurations of `E_6`, `E_7`.**
  * §10: data set v2 (7542 annotated records, 201 files), coverage table.
* **§11 (lead's priority 2, beyond the first cyclic step):** all 28 length-8 words `p·c` solved; transport
  rule Conjecture 11.2 (9/9 instances; tested on 28 length-8 and 9 length-9 words); `N_T^mon` stops being unique one slot beyond
  every threshold (pure pair-4-cycle created by the new slot, 03 Lemma 2.4); pieces one slot beyond stored.
* **Verification:** `08_verify.py` on 383 stored files so far (`08_logs/verify_all.log`, `verify_all_2.log`,
  `verify_kernel_files.log`): `d² = 0` exactly in all, homogeneous, all tree terms present, no `u`.
* **Still running when this was written (results go to the logs; not used in the text unless stated):**
  `08_logs/batch_beyond9_mon.log`, `batch_beyond9b_mon.log` (72 length-9 words `p·c·c'`, ~10 done; rerun
  `211221112` from `08_data/list_rerun.txt`, it failed before the integrality fix of G),
  `08_logs/pieces08.log` (E6 15/16, E7 16, D7 16 still queued), `08_logs/pieces08_beyond.log` (D6 15, E7 17),
  `08_logs/pieces08_types.log`, `08_logs/local_division.log` (remaining threshold tops), `08_logs/verify_all_2.log`.
* **Next:** (1) `python3 08_transport_check.py 08_data/list_beyond9_all.txt` when the length-9 batch is done
  (test of Conjecture 11.2 with two appended letters); (2) `08_beyond.py`, `08_dataset.py`, `08_coverage.py` on
  all files; (3) a structural gauge condition replacing G for pure pair-4-cycles (beyond the thresholds);
  (4) homotopy terms for non-tree hanging graphs (`12121122`, `12321322`, `21212211`, E6/E7 N-thresholds).

---

Notation and conventions: `../PROOFS.md` §1, `README_FOR_PROVERS.md` (products `ab` = first `a`;
the signs of the tree formula are those of `../formula.py`), `04_first_order.md` §§1, 7 (vertices,
`D(I)`, Prop. 7.1, Cor. 7.2). All computations are exact (over `ℤ`/`ℚ`) in the `klrw` implementation;
"[computed]" marks statements that are verified only by such computations, "[proved]" marks complete
arguments. Scripts are in `proofs/checks/`, run from there with `sage -python` (pure-Python ones with
`python3`).

## 0. Results at a glance

| # | statement | status |
|---|---|---|
| 1.3 | In the component of a configuration `(j,F)` and with its own bijection, every homogeneous basis element has exactly `#links − #pairs` dots. So a cyclic configuration never has a dot-free term of its own shape. | **proved** (from 04 Cor. 7.2 and PROOFS Prop. 3; passed the referee pass R08_11) |
| 1.4 | A family of pairs (no mover) whose link graph is connected with exactly one cycle (e.g. a 4-cycle) gives a dot-free homogeneous element of homological degree 0 (a gauge direction; at `r⁴` for a 4-cycle). | **proved** (same; passed R08_11 except the existence of the dot-free monomial, written out after it: post-referee) |
| 3.1 | **No dot-free normal form in general.** A dot-free completion `δ₀+δ₁+ε` (`ε` dot-free, `ε ∈ (r)²`) exists for only 3 of the 8 cyclic heap classes of length 7 (`1221122`, `2112211`, `2132213`), for 3 of the 16 cyclic `A_2` classes of length 8, and **for none of the minuscule thresholds** (`sl_8 ω_4` 15 slots, `D_6` half-spin 13, `E_6` 14 (`ω_1` and `ω_6`), `E_7` 15). The obstruction is always at `r³`. | computed (exact, complete solution sets) |
| 4.1 | **Normal form `N_T^mon`:** `d ≡ d_T mod (r)³` (all tree terms with ≤ 2 pairs fixed), arbitrary (dotted) monotone terms at `r ≥ 3`. Exists in every case tested (≈ 300 full cubes and pieces); contains every tree term; **unique iff the word has no pure pair-4-cycle, in every tested case of length 7–8** (117 systematic classes with red = first letter, and 121 earlier cases incl. degenerate reds; kernel = 1 = number of pair-4-cycles otherwise); from length 9 on further dot-free degree-0 hand-over gauges appear; data fixed by the stated gauge condition G (fewest terms). | computed |
| 5.1 | Where the dot-free completion `d_F` exists (length 7), `d_F = (1+h) N_T (1+h)^{-1}` for a **unique** `h` (dots allowed in the ansatz), which has 2 dot-free terms, no strand crossing `W`: the dotted cyclic terms are a normal-form artefact exactly as in 04 Thm 9.1(f). | computed |
| 6.2 | Leading dotted part of the cyclic terms of `N_T` for a 4-cycle configuration: `Σ_e sign(C−e) mono(C−e) (t x + t x)` with an explicit rule for the strands (sources/sinks: one dot on each strand; in-between nodes: none; mover: both). | computed (576 components, 186 files) |
| 6.4 | Generator = tree formula + NOTES §6 cyclic element (`cycle3.py`, variant `mix`) + **hand-over rule H**: reproduces `N_T` exactly at length 7 (all classes), on all 8 minimal threshold pieces, and passes 72/72 targeted vertices of the `sl_8 ω_4` threshold. | computed |
| 7 | The generator is **not** complete: it fails on 6/12 targeted vertices of `D_6`, 10–12/16 of `E_6`, `E_7`, and on 51 of 89 length-8 words; four missing families are identified by exact local solutions (hand-over with a tail, pure pair-4-cycles, several pair choices among ≥ 4 slots of one colour, cyclic configurations propagated to vertices where a cycle pair is replaced). | computed |
| 8.1 | **`N_T^mon` is the quotient of the intertwiner division of 06** (`ζ_m F = Φ_m − (d'⊗1)h − h(1⊗d')`, `d'` the tree formula of the cycle-free prefix) with the homotopy `h = H⁺` of 06 Def. 8.1 for 68/78 words of length 7–8 with a cycle-free prefix (always when the last colour occurs ≤ 3 times: 37/37), and with the variant **`H⁺'`** (shared pairs ignore the chain arcs) for **75/78**; with `H⁺` for 13 of the 15 length-9 words run (9 of them with a kernel, of which 7 give the G-representative; exceptions `112212212`, `112221212`, both with four earlier slots of the last colour); with 11's transport formula for all 15 (referee, R08_11 §D.3). A closed formula (chains + hanging forests + one division) producing all dotted terms, coefficients 2 and hand-over terms, including those the drawing rule misses. Exceptions: 3 words of length 8 (non-tree hanging graphs; one missing term solved exactly). | computed |
| 8.2 | **Minuscule thresholds** (closed pieces): the `H⁺` quotient equals `N_T^mon` for `sl_8 ω_4` (15 slots), `D_6` (13), and the B-configurations of `E_6`, `E_7`; it does **not** for the N-configurations of `E_6`, `E_7` (3 components, a missing homotopy term with a bigon factor). | computed |
| 10 | Annotated data set in one normal form (`08_dataset.py`), coverage table; Prop. 6.2 re-verified on 489 further components including all threshold pieces. | computed |
| 11 | **Beyond the first cyclic step** (`w = p·c`, `p` a cyclic class of length 7; all 28 words): `N_T^mon` unique iff no pair-4-cycle (22 unique, 6 with kernel 1); when `c` creates no new cyclic configuration, the connecting map `F` has 0 or exactly 1 term beyond the tree formula; the single term is a **transport of the prefix's cyclic configuration through the new strand** with an explicit coefficient (Observation 11.1: 5/5 instances, predicted exactly by a rule with no over-prediction on all 28 words). Length 9 and the pieces beyond the thresholds: running. | computed |

So the answer to the question of the task: **no dot-free normal form** (it fails already at length 7 and
at every minuscule threshold); **the right normal form is `N_T^mon`** — the tree formula untouched modulo
`(r)³`, monotone — whose cyclic terms carry forced dots (Prop. 1.3); its leading dotted part has a closed
spanning-tree formula (Prop. 6.2); and **its general closed formula, at the first cyclic step, is the
intertwiner division of 06 with the homotopy `H⁺'`** (Computations 8.1, 8.2), which reproduces `N_T^mon`
term by term in 75/78 words of length 7–8 and at the `sl_8 ω_4`, `D_6` thresholds and the B-configurations
of `E_6`, `E_7`, while the diagrammatic generator (NOTES §6 rule + rule H) is exact only for single cycles in
sparse words. Open: the homotopy terms for non-tree hanging graphs (3 words of length 8, the N-configurations
of the `E_6`, `E_7` thresholds), the homotopy after a cyclic prefix, and normal forms for words with large
gauge freedom (length ≥ 9).

---

## 1. Set-up

### 1.1 Differentials, gauges, normal forms

A *differential* is a map `d` of homological degree `−1` on the cube (components `d_{IJ} ∈ e_I A e_J`,
`|J| = |I| − 1`, homogeneous of degree `D(I) − D(J)`), with `d² = 0` and `d ≡ δ₀ mod (r)` (H1 of 04 §8).
Every coefficient of every homogeneous basis element is then `±` an integer times a fixed monomial in
`r, t` (04 Cor. 7.2: for a fixed basis element `x^α β_σ` the monomial is unique), and `u` never occurs.

*Basis.* "Basis element", "dot-free", "the `r`-degree-`k` part" refer to the `klrw` basis: `β_σ` =
`fast.braid_for` (the Lehmer-code insertion word of `klrw.stable_envelopes.braid_from_marked_state`),
dots at the source end, named `x_{c,k}` (k-th strand of colour `c` from the left of the source state).
This is basis-dependent (04 §9). Two other bases were tested (`08_comb.WordData.reduced_word`, modes
`left`, `right`: bubble sorts that always cross the leftmost/rightmost inverted adjacent pair), with
the same answers (§3).

*Gauge group.* `𝒢 = { g = 1 + h }`, `h` of homological degree 0, homogeneous of degree `D(I) − D(J)` in
every component, every coefficient divisible by some `r_c` (`h ∈ (r)`). Then `h` is nilpotent (the
`r`-degree of a homogeneous element in a fixed component is bounded, 04 Thm 8.1(c)), `g` is invertible
and `g d g^{-1}` is again a differential, with the same `δ₀`. Sub-conditions that occur below: *dot-free*
`h`, *monotone* `h` (no strand crosses `W` from left to right). The gauge problem is **linear**:
`d_B = g d_A g^{-1}` ⟺ `h d_A − d_B h = d_B − d_A` (`08_gauge.py`).

*Monotone.* A basis element is monotone if no strand crosses `W` from left to right (`LR(σ) = ∅`,
04 §7). The tree formula, all cyclic terms found here and all gauges of §5 are monotone.

*Normal forms considered.*
* `N_df`: `d = δ₀ + δ₁ + ε`, `ε` a `ℚ`-combination of dot-free basis elements of `r`-degree ≥ 2
  (`δ₁` = the one-pair tree terms). (The first-order part is fixed: by 04 Ex. 8.3 it is otherwise not
  unique, even for cycle-free words.)
* `N_T`: `d ≡ d_T mod (r)³`, i.e. `d = δ₀ + δ₁ + δ₂ + ε` (`δ₂` = tree terms with two pairs), `ε` an
  arbitrary combination of homogeneous basis elements (dots allowed) of `r`-degree ≥ 3.
* `N_T^mon`: as `N_T`, with `ε` monotone.

### 1.2 Degree calculus (what can occur)

Crossing content (NOTES §3): `s_c` (crossing of two strands of colour `c`), `e_{cc'}` (adjacent colours),
`w` (a strand of the red colour crosses `W`); `r_c t_{cc'} ↔ s_c + 2e_{cc'}`, and a dot of colour `c`
together with a `t_{cc'}` ↔ `2e_{cc'}`. A basis element `μ x^α β_σ : e_I → e_J` is homogeneous of degree
`D(I) − D(J)` iff the *deficit* `Δ(I,J,σ) = D(I) − D(J) − content(β_σ)` is the content of `μ x^α`;
by 04 Cor. 7.2 this means `n_c = Δ_{s_c} ≥ 0`, `Δ_w = 0`, `Δ_{e_{cc'}} = 2(m_{cc'} + m_{c'c})`,
`a_c = Σ_{c'∼c} m_{cc'} − n_c ≥ 0`, and for `α` fixed the monomial is unique (forest elimination).

`08_comb.WordData.candidates(h, sources, rmin, rmax, monotone, dots)` enumerates **all** homogeneous basis
elements of homological degree `h` by a DFS over the colour-preserving bijections `σ`, pruned because the
content of `β_σ` only grows when strands are added (a pair of strands contributes when its second strand
is placed), followed by the forest elimination. Checks: for `1221122` red 2 it reproduces 04 Thm 9.1(a)
(dot-free elements of homological degree −1 by `r`-degree: 2447, 1464, 204, 0, 7) and the referee's
counts in homological degree 0 (290 at `r¹`, 8 at `r²`, R04 §4.6); every tree term is a candidate.

**Lemma 1.2 (deficit of a configuration; PROOFS Prop. 3, NOTES §3).** For a configuration `(j, F)` at
`I` (`j, b_p ∈ I`, `a_p ∉ I`, pairwise disjoint, `j ∉ p`) with target `J` and bijection `σ = σ(j,F)`,
`Δ = Σ_{p∈F} s_{c(p)} + Σ_{p: a_p<j<b_p} 2[c(j),c(p)] + Σ_{p,q interlaced} 2[c(p),c(q)]`.

**Proposition 1.3 [proved, using 04 Cor. 7.2 (F1) and Lemma 1.2].** If `(j,F)` is unblocked and its link
graph has `L` links, then every homogeneous basis element `μ x^α β_σ` of `e_I A e_J` with `σ = σ(j,F)` has
`r`-degree `|F|` and exactly `|α| = L − |F|` dots. In particular a configuration whose link graph is
connected and has a cycle (then `L > |F|`; e.g. every cyclic configuration) has **no** dot-free
homogeneous element of its own shape, and a connected link graph with exactly one cycle forces exactly
one dot. (If `L < |F|` — the link graph on `{mover} ⊔ F` is then disconnected — or if the conditions of
04 Cor. 7.2 force some `a_c < 0`, there is no homogeneous element with this bijection at all, and the
statement is vacuous.) [R08_11 point 6: "connected" added; without it the sentence is false, e.g. a pure
pair-4-cycle together with a mover linked to nothing has `L = |F|`.]

*Proof.* Unblocked: every non-zero bracket in the second and third sums of Lemma 1.2 is an `e`
(a link), so `Δ = Σ_p s_{c(p)} + 2Σ_{links} e_{c_u c_v}`. By Cor. 7.2, `n_c = #{p : c(p) = c}`, and
`Σ_{c'} (m_{cc'} + m_{c'c})` over all edges equals `L`. Summing `a_c = Σ_{c'} m_{cc'} − n_c` over `c`
gives `Σ_c a_c = Σ_{c,c'} m_{cc'} − Σ_c n_c = L − |F|`. ∎

This explains why the dot-free normal forms of 04 Thm 9.1(e) need *other bijections* (hand-overs): the
cyclic configuration itself can only carry dotted terms.

**Proposition 1.4 [proved, same inputs; the existence paragraph post-referee].** Let `F` be an unblocked
family of pairs (no mover) with
`a_p ∉ I`, `b_p ∈ I`, `J = I ∖ {b_p} ∪ {a_p}`, `σ = ∏_p (a_p b_p)`. Then homogeneous elements of
`e_I A e_J` with bijection `σ` (homological degree 0) have exactly `L − |F|` dots. If the link graph of
`F` is **connected, with exactly one cycle** (equivalently: connected and `L = |F|`; e.g. a single cycle),
there is exactly one dot-free homogeneous element `μ β_σ` (up to a scalar), and it is a **dot-free,
monotone, homogeneous element of homological degree 0 and `r`-degree `|F|`** — a gauge direction.

*Proof.* As 1.3, without the mover term (the deficit of `σ_F` alone is `Σ_p s_{c(p)} + Σ_{p,q interlaced}
2[c(p),c(q)]`: the computation of PROOFS Prop. 3 with the mover's crossings left out; checked by
`08_prop13.py`, and redone by hand in R08_11 §A.1). So `Δ = Σ_p s_{c(p)} + 2Σ_{links} e_{c_u c_v}`, and by 04
Cor. 7.2 a homogeneous element `μ x^α β_σ` has `n_c = #{p : c(p) = c}`, `m_{cc'} + m_{c'c} = L_{cc'}` (the number
of links between a pair of colour `c` and one of colour `c'`; links join adjacent, hence different, colours),
no `u`, and `a_c = Σ_{c'∼c} m_{cc'} − n_c` dots of colour `c`, `Σ_c a_c = L − |F|`; for fixed `α` the monomial `μ` is
unique. No strand crosses `W`: the strand of `a_p` goes from the left (`a_p ∉ I`) to slot `b_p`
on the left (`b_p ∉ J`), that of `b_p` stays on the right, all others are fixed.

*Existence* [post-referee, R08_11 point 3; not refereed]. Let the link graph be connected with exactly one
cycle. Removing the edges of the cycle leaves trees, each containing exactly one node of the cycle; orient
every edge of such a tree towards that node, and orient the cycle cyclically (it has length ≥ 4: the
colouring `p ↦ c(p)` maps links to edges of the Dynkin forest, so every cycle of the link graph has even
length, and the link graph has no multiple edges). Then every node `p` has **exactly one outgoing edge**
`p → q(p)`: a node off the cycle the edge towards its tree's root, a node on the cycle its cycle successor
(tree edges at a cycle node point into it). Put `μ = ∏_{p∈F} r_{c(p)} t_{c(p),c(q(p))}`, i.e. `m_{cc'} =
#{p : c(p) = c, c(q(p)) = c'}`. Every link is oriented exactly once, so `m_{cc'} + m_{c'c} = L_{cc'}`; every pair
of colour `c` has exactly one outgoing edge, so `Σ_{c'} m_{cc'} = n_c`, i.e. `a_c = 0` for every `c`. Hence all
conditions of 04 Cor. 7.2 hold with `α = 0`: `μβ_σ` is homogeneous of degree `D(I) − D(J)` and dot-free, and
by the uniqueness in Cor. 7.2 it is the only dot-free homogeneous element with this bijection (up to a
scalar). It is non-zero, being a monomial times a basis element (F1). [Check: `checks/F08_prop14.py`, log
`checks/F08_logs/prop14.log`: 542 connected unblocked pure families with `L = |F|` (462 pure 4-cycles, 80
cycles with one or two tails) at random vertices of 240 random words of types `A_2`, `A_3`, `D_4`, lengths
12–14; the referee's degree calculus `R08_prop13.Deg` gives the deficit above, the orientation monomial
satisfies both conditions and is the unique dot-free solution (brute force) in every case; also the
referee's Part C (`R08_logs/prop13_C.log`: 8 pure single cycles) and Part B (klrw grading, the pure
pair-4-cycle of `112231122`).] For a *disconnected* family with `L = |F|` the argument does not apply as stated
(a component may have two cycles and another none), and existence is not claimed. ∎

For 4 pairs forming a 4-cycle ("pure pair-4-cycle", e.g. `(1,6),(2,5),(3,8),(4,7)` in `11221122`) this is
a gauge at `r⁴`; it is the source of every non-uniqueness of `N_T^mon` found (§4).

### 1.3 Which bijections occur (classification of the extra terms)

All terms outside the tree formula found in this work (§§3–6, 7) are of the following kinds, written
with the bijection `σ` and the strand `s*` that crosses `W`:
1. **cyclic terms**: `σ = σ(j,F)` for a cyclic configuration, with one dot (Prop. 1.3);
2. **dot-sliding corrections**: `σ = σ(j,F)` followed by a transposition of two strands of equal colour
   that cross in `β_{σ(j,F)}` (a "hand-over" in the sense of NOTES §6: e.g. `(1 4)(2 6 3 7)` instead
   of `(1 4)(2 7)(3 6)` — two nested pairs of one colour exchange their left (or right) strands; or
   `(1 5 4)` instead of `(1 4)` with mover 5 — the mover's strand ends in `b_p` and the strand of `a_p`
   in `j`), `r`-degree `|F|+1`, dot-free;
3. **hand-overs to a pair above the mover** (rule H, §6.3): `j ↦ a_p ↦ b_p ↦ j` or `a_p ↦ j ↦ b_p ↦ a_p`
   in the neighbouring components `I → J ∖ a_p ∪ j`, `I ∖ j ∪ a_p → J`;
4. at `r²` in the dot-free forms only: `[h, δ₀]` for the gauge `h` of §5 (bijection `σ(j,F)` with the
   mover's strand replaced by a strand of `p`: the 8 resp. 12 terms of 04 Thm 9.1(e) and §3);
5. (missing in the generator, §7) hand-overs carrying a further tree pair, and terms with the
   bijection of a pure pair-4-cycle and one strand of it crossing `W`.

---

## 2. Method

**2.1 The solver (`08_solve.complete`).** Unknowns: one rational coefficient `λ_c` for every candidate
basis element `c` (dot-free ones for `N_df`, all for `N_T`). The coefficient of every basis element of
`d²` has a fixed `r`-degree; order by order in it, the solution set is kept as an affine space
`p + span(K)` over the candidates of smaller `r`-degree. At order `n` the unknowns are the coordinates
`λ` of `K` and the new candidates `x_n`; the equation
`(d_p²)_n + Σ λ_i [d_p, K_i]_n + [δ₀, x_n]_n + Σ λ_iλ_k (K_iK_k + K_kK_i)_n = 0`
is linear as long as the quadratic products vanish, which is checked (it never failed). **No
minimisation, no choice**: the result is the complete solution set; "unique" means kernel 0 at every
order. (Unlike the solver of `cupbrane.correct_differential`, which picks an `ℓ¹`-minimal solution
at every parameter monomial, and unlike `04_cyclic7_dotfree.py`, all products `δ_k · κ` are included:
the referee's bug G0 of R04 cannot occur.) The linear systems are split into the connected blocks of
their incidence graph and solved exactly over `ℚ` (`08_alg.solve_affine`).

*Check against known data:* `08_solve.py A 2 2 1221122` returns exactly `d_F` of 04 Thm 9.1(e) (unique,
692 terms, 12 extra), `08_dotted.py A 2 2 1221122` exactly `d_X` of 04 Thm 9.1(d) (unique, 10 extra).

**2.2 Local pieces (`08_local.py`).** For a big stack, `P` = the set of vertices reachable from given
top vertices by homogeneous basis elements of homological degree −1 (any `r`-degree, dots allowed).
`P` is closed under the targets of every possible term, so (i) `d²=0` on `P` is a self-contained
system, and (ii) **any global differential of the form considered restricts to one on `P`**. Hence
non-existence on `P` is a global non-existence statement; uniqueness on `P` is a local statement only
(a gauge whose source lies above `P` is invisible on `P`: this is what the non-monotone kernels on the
E6/E7 pieces are, §4).

**2.3 What the computations assume.** Correctness of the `klrw` products and basis expansion; the
basis theorem (F1, `01_foundations.md` Thm A.5) for "every homogeneous element is a combination of
homogeneous basis elements"; completeness of the enumeration `08_comb.candidates` (an exhaustive DFS;
it agrees with 04's independent enumeration where both exist).

**2.4 Independent verification.** Every stored differential is re-checked by `08_verify.py`, which
reads only the JSON file, rebuilds the elements from `fast.braid_for`, and checks `d² = 0` by direct
multiplication, homogeneity for `klrw`'s own grading (`cupbrane.Cube.eq_degree`; full cubes), and
reports dots / `u` / monotonicity / presence of all tree terms. Log: `08_logs/verify_all.log`.

---

## 3. Dot-free completions of `δ₀ + δ₁`

### 3.1 Small words

Cyclic words up to heap equivalence (commutation of non-adjacent letters) and diagram automorphisms
(`08_batch.classes`): none of length ≤ 6; length 7: 8 classes in `A_3` (they are also all classes in
`D_4`): `1122112, 1221122, 1221322, 1322132, 2112211, 2132213, 2211221, 2213221`; length 8 in `A_2`:
16 classes. Patterns (03 §1.5) by the minimal cyclic configuration (unique in each length-7 word):

| word | min. cyclic configuration | pattern | dot-free completion of `δ₀+δ₁` (every red colour; `D_4` red 4 too) |
|---|---|---|---|
| `1221122` | mover 5; (1,4),(2,7),(3,6) | N, same-colour pair below the mover | **exists, unique** (12 extra terms) |
| `2112211` | mover 5; (1,4),(2,7),(3,6) | N, same-colour pair below | **exists, unique** (12) |
| `2132213` | mover 5; (1,4),(2,6),(3,7) | T | **exists, unique** (14) |
| `1122112` | mover 3; (1,6),(2,5),(4,7) | N, same-colour pair above | none (inconsistent at `r³`) |
| `2211221` | mover 3; (1,6),(2,5),(4,7) | N, pair above | none |
| `1221322` | mover 5; (1,4),(2,7),(3,6) | N, `e ≠ c` | none |
| `2213221` | mover 4; (1,6),(2,5),(3,7) | N, `e ≠ c` | none |
| `1322132` | mover 3; (1,5),(2,6),(4,7) | B | none |

(`08_batch.py len7`, log `08_logs/batch_len7.log`, data `08_data/A3_W*_{1221122,2112211,2132213}.json`,
`D4_W4_2132213.json`.) The answer does not depend on the red colour, and is the same in the bases
`left`, `right` (`08_solve.py … --basis left|right`, checked on `1221122` and `1322132`).

*Reading of the table.* By Prop. 1.3 the cyclic component itself admits no dot-free term; a dot-free
completion must use degree-allowed bijections of other shapes. They exist (at `r²`, in the components
of the cyclic configuration with the mover replaced by a strand of `p`) exactly when the pair `p` of the
mover's colour lies *below* the mover with `b_p = j − 1` (the hand-over 3-cycle `(a_p j b_p)` is then
homogeneous): `1221122`, `2112211`, `2132213`. In all failing words the obstruction `(d_T²)_3` (one dot,
04 Thm 9.1(b)) is not in the span of `[δ₀+δ₁, κ]` (`κ` the dot-free `r²`-cocycles) plus `[δ₀, dot-free r³]`.

`A_2`, length 8, both reds (`08_batch.py a2len8`, log `08_logs/batch_a2len8.log`): a dot-free completion
exists only for `12112211`, `12121122`, `12211222`; it is unique only for `12211222` (for the other two
the solution space has dimension 10–181: dot-free gauges at `r²`); for the 13 other classes it does
not exist (inconsistent at `r³`). (Appending a letter can destroy existence: `1221122·1` fails, its
suffix `2211221` being a failing class.)

### 3.2 The minuscule thresholds

**Computation 3.1.** On the closed piece `P` generated by `I₀ = {j} ∪ {b_p}` of each minimal cyclic
configuration, `δ₀ + δ₁` has no dot-free completion; the system is inconsistent at `r³`
(`08_local.py … --dotfree`). By §2.2 **none of these stacks has a dot-free completion of `δ₀+δ₁`**.

| stack (word, red) | slots | min. cyclic configuration (pattern) | piece `I₀` | `|P|` | result |
|---|---|---|---|---|---|
| `sl_8 ω_4`, `432154326543765`, 4 | 15 | mover 11; (1,6),(2,12),(5,15) (T) | `{6,11,12,15}` | 73 | none (`r³`) |
| `D_6` half-spin, `6432154326435`, 6 | 13 | mover 11; (2,7),(3,12),(6,13) (T) | `{7,11,12,13}` | 57 | none |
| — | | | `{6,7,10,11,12,13}` | 255 | none |
| `E_6 ω_1`, `13425431654234`, 1 | 14 | mover 6; (2,13),(4,12),(11,14) (B) | `{6,12,13,14}` | 75 | none |
| — | | mover 10; (2,7),(3,14),(6,11) (N) | `{7,10,11,14}` | 66 | none |
| `E_6 ω_6`, `65423143542654`, 6 | 14 | mover 7 (B) / mover 8 (N) | `{7,11,13,14}`, `{8,9,10,14}` | 75, 66 | none, none |
| `E_7 ω_7`, `765423143542654`, 7 | 15 | mover 8 (B) / mover 9 (N) | `{8,12,14,15}`, `{9,10,11,15}` | 75, 66 | none, none |

(The words are the prefixes of `words.json` that are exactly the minimal cyclic ideals, `08_comb`
check; the configurations agree with 03 §§3–5.) Note that even the T-pattern thresholds fail: there
`b_p` and `j` are far apart (`b_p = 6, j = 11` in `sl_8`), so the hand-over of `2132213` is not
homogeneous.

**Conclusion of §3.** A dot-free normal form exists only by accident of small words; it exists at none
of the minuscule thresholds, and where it exists it need not be unique.

---

## 4. The normal form `N_T`

**Computation 4.1 (existence and uniqueness).**
* Length 7, all 28 cases (8 classes × reds): `N_T` exists and is **unique** (kernel 0 in the complete
  dotted ansatz at every order `≥ 3`); it contains every tree term; extra terms: 7/10/9/5/10/8/7/5
  (classes in the order `1122112, 1221122, 1221322, 1322132, 2112211, 2132213, 2211221, 2213221`;
  independent of the red colour). `08_batch.py len7 --dotted`, log `08_logs/batch_len7_dotted.log`,
  data `08_data/*_dotted_R3.json`.
* Length 8: the 89 classes obtained from the length-7 classes by inserting one letter (`08_data/list_ins8.txt`,
  red 1): `N_T` exists in all 89; non-monotone ansatz: unique for 54 (kernels 1–150 otherwise, mostly
  for words whose first letter is not the red colour — then the cube is contractible, 06 §7.1);
  **monotone ansatz: unique for 81; the other 8 (`11221122, 12211221, 12213223` and five words with
  first letter ≠ red) are exactly the words containing a pure pair-4-cycle, each with a 1-dimensional
  kernel** (logs `08_logs/batch_ins8_dotted.log`, `batch_ins8_dotted_mon.log`, data `*_mon_dotted_R3.json`).
  For `11221122` the kernel vector is `[h_C, δ₀]` for the gauge `h_C` of Prop. 1.4,
  `C = (1,6),(2,5),(3,8),(4,7)`, `h_C : {5,6,7,8} → {1,2,3,4}` (components `{5,6,7,8}→{1,2,4}`,
  `{5,6,7,8}→{2,3,4}`, `{1,5,6,7,8}→{1,2,3,4}`, `{3,5,6,7,8}→{1,2,3,4}`, bijection `(1 6)(2 5)(3 8)(4 7)`).
* `A_2`, length 8 (`08_logs/batch_a2len8_dotted.log`): red 1 (non-degenerate) unique for 12 of 16; the
  other four are `11221122, 12122112, 12211221` (kernel 1) and `12221122` (36). **Monotone ansatz**
  (`08_logs/batch_a2len8_dotted_mon.log`, both reds): unique in 28 of 32; the other 4 are `11221122`,
  `12211221` (both reds), exactly the two classes with a pure pair-4-cycle, kernel 1.
* Together (`08_prop13`-style search for pure pair-4-cycles over the 121 length-8 cases): **`N_T^mon` is
  unique iff the word has no pure pair-4-cycle; with one, the kernel is 1-dimensional** — no exception,
  also for degenerate (contractible) cubes.
* Threshold pieces (§3.2 table, `08_local.py … --monotone`, logs `08_logs/local_NT_thresholds.log`,
  `local_NTmon_thresholds.log`, data `08_data/*_piece_*.json`): `N_T^mon` exists and is unique on all
  8 minimal pieces and on the 255-vertex D6 piece. Without monotonicity the E6/E7 pieces have a
  1-dimensional kernel: a non-monotone element `h : I₀ → L` (`L = I₀ ∖ {j, b_p} ∪ {a_p}` plus one strand
  crossing `W` from left to right) whose `δ₀ ∘ h`-part lies above the piece — a local artefact.

* **Systematic lists** (red = first letter, `08_batch.py sys7|sys8|sys8d4 --dotted --monotone`, logs
  `08_logs/batch_sys*_mon.log`): `N_T^mon` exists for all 8 + 91 + 18 classes; it is unique exactly for the
  109 classes without a pure pair-4-cycle; the 8 others have one each and kernel 1. Length 9 (`sys9a2`,
  running): kernels also without pair-4-cycles (§10).

So `N_T^mon` is a genuine normal form on everything of length ≤ 8 tested except in the presence of pure
pair-4-cycles, where the gauge `h_C` of Prop. 1.4 (dot-free, monotone, degree 0, `r⁴`) acts and has to
be fixed by a further convention (none was chosen).

## 5. Dot-free forms are gauge transforms of `N_T`

**Computation 5.1.** For the three length-7 classes with a dot-free completion, `08_gauge.py` solves
`h N_T − d_F h = d_F − N_T` in the complete ansatz (all homogeneous elements of homological degree 0
and `r`-degree ≥ 1, dots allowed: 142, 64, 298 unknowns): the solution is **unique** and
`(1+h) N_T = d_F (1+h)` holds exactly (re-checked by multiplication). In all three cases
(red 1; slot 5 the mover, `(1,4)` the pair of its colour)

    h = ε · μ · ( β_{(1 5 4)σ'} : {4,6,7} → {1,2,3}   +   β_{(1 4 5)σ'} : {4,5,6,7} → {1,2,3,5} ),

`σ'` the exchange of the two other pairs, `μ` the product of `r_{c(q)} t_{c(q), c(j)}` over those two
pairs (`−r_2²t_21²` for `1221122`, `−r_1²t_12²` for `2112211`, `+r_1r_3t_12t_32` for `2132213`):
dot-free, monotone, no strand crosses `W`. For `1221122` this is the referee's `h_g` (R04 G0). The
`r²` hand-over terms of `d_F` are exactly `[h, δ₀]`. So in every case where a dot-free form exists it is
the `N_T` normal form conjugated by an explicit two-term gauge; the dotted terms of `N_T` are traded for
`r²` hand-over terms. This settles the open item of 04 §11 ("are the dotted cyclic terms removable?")
negatively in general: they are removable by a dot-free gauge exactly in the three length-7 classes
above, and not at all (by any dot-free completion) at the thresholds.

---

## 6. A closed formula for the single-cycle part of `N_T`

### 6.1 The leading dotted part

Let `C = (j; F)` be a configuration whose link graph is a 4-cycle (3 pairs, through the mover), admissible
at `I`, `J = J(j,F)`. For a link `e = (v, w)` of `C` put `T_e = C − e` (a spanning tree: a tree
configuration of the tree formula), `sign(T_e)` and `mono(T_e)` its sign and monomial (`formula.Stack`),
and `c_e(v) := sign(T_e)·mono(T_e)·t_{c(v),c(w)}`. Order the nodes by `b` (`b(M) = j`): a node is a
*source/sink* if it is smaller/larger than both neighbours, *in-between* otherwise.

**Proposition 6.2 [computed].** In `N_T` (and `N_T^mon`) the dotted part of the component `I → J` with
bijection `σ(j,F)` is `Σ_{v} D_v · β_{σ(j,F)}` (dots at the source), where for the two links `e, e'` at `v`:
* `v = M` (always a source, since every neighbour of `M` contains `j`): `D_M = (c_e(M) + c_{e'}(M)) x_j`;
* `v = p` a source or sink: `c_e(p) = c_{e'}(p)` and `D_p = c_e(p) (x_{a_p} + x_{b_p})`;
* `v = p` in-between: `c_e(p) = −c_{e'}(p)` and `D_p = 0`;

and there are no other dotted terms with this bijection. Equivalently: the dotted part is
`Σ_{e=(v,w)} sign(T_e) mono(T_e) (t_{c_v c_w} y_v^e + t_{c_w c_v} y_w^e)` (NOTES §6), each link putting its
dot on one strand of each end, the two links at a source/sink on different strands, at an in-between
node on the same strand (so they cancel). The monomials `mono(T_e) t_{c_v c_w}` are the unique monomials
of Prop. 1.3 with one dot of colour `c_v`. *Verification:* `08_leading.py` on all stored unique `N_T`
(length 7, length 8, `A_2` length 8): 576 components, 0 exceptions; on the systematic data (sys7, sys8,
sys8d4, first sys9a2 words, red = first letter) and all threshold pieces (A7 15/16, D6 13/14, E6, E7): 489
components (153 files with unique `N_T^mon`), 0 exceptions.

### 6.3 The generator

`08_gen.Gen(ct, red, word).row(I)` returns `2·d(I → ·)` as `klrw` elements:
1. **tree terms** (`formula.Stack.terms_from`);
2. **cyclic elements**: for every mover `j ∈ I` and every connected unblocked configuration `F` at
   `(I, j)` with exactly one cycle (`../cycle.py configurations(max_b1=1)`), the element
   `../cycle3.py cyclic_element(…, variant="mix")`: the NOTES §6 rule — sum over the spanning trees
   `T_e`, `e` on the cycle, of `sign(T_e) mono(T_e)` times the bigon polynomial of `e`, the dots placed
   at the touching points of the time-ordered drawing (sources/sinks) or right before/after the node's
   own move (in-between nodes). Its leading part is Prop. 6.2; its `klrw` expansion produces the
   dot-sliding corrections (kind 2 of §1.3), e.g. `(1 4)(2 6 3 7)`, `(1 5 4)(2 7)(3 6)` of 04 Thm 9.1(d);
3. **rule H (hand-overs to a pair above the mover)** [new]: for every pair `p ∈ F` with
   `c(p) = c(j)` and `a_p > j` (pattern B, and N with `e = c` and `p` above `j`), with
   `μ_M := ½·(coefficient of x_j in Prop. 6.2) = c_e(M)`:

       −μ_M r_{c(j)} · β : I ∖ {j} ∪ {a_p} → J,        a_p ↦ j,  j ↦ b_p,  b_p ↦ a_p   (other slots as in σ(j,F)),
       −μ_M r_{c(j)} · β : I → J ∖ {a_p} ∪ {j},         j ↦ a_p,  a_p ↦ b_p,  b_p ↦ j,

   dot-free, monotone, `r`-degree `|F| + 1`. (For `a_p = j + 1` the source/target have the same
   idempotent as `I`/`J`: these are then literally copies of the cyclic diagram in a neighbouring
   component; for `a_p > j + 1`, as at the `E_6`, `E_7` thresholds, they are not.)

**Computation 6.4.**
* `08_gen.py compare`: equal to `N_T` in **every component** for all 8 length-7 classes (red 1).
* All 8 minimal threshold pieces (`sl_8 ω_4`, `D_6`, `E_6 ω_1`, `E_6 ω_6`, `E_7`, both configurations
  where there are two): equal to the unique `N_T^mon` in every component (`08_local.py … --monotone`).
  Without rule H the `E_6`/`E_7` B-pieces differ in one component (the target hand-over).
* `sl_8 ω_4` threshold (15 slots): `d² e_I = 0` at **72/72** vertices near the cyclic configuration
  (`08_gen.py targeted`, `I = {j} ∪ {b_p} ∪ S`, `S` random, sometimes `∪ {a_p}`; logs
  `targeted_A7w4_15.log`, `targeted_A7w4_15_b.log`; rule H is void there).

## 7. Where the generator fails (missing families)

* **`D_6` threshold**: 6/12 targeted vertices fail (`targeted_D6w6_13.log`). On the 255-vertex piece from
  `{6,7,10,11,12,13}` (`N_T` unique) the generator differs in exactly one component:
  `N_T ∋ −r_3r_4³r_5r_6 t_34t_43t_45t_46t_54t_64 · β : {7,10,11,12,13} → {1,2,3,6}`,
  `σ = (1 10)(2 11)(3 12)(6 13)`: the strand of 7 crosses `W`, `11 ↦ 2`, `2 ↦ 11`. It is the in-component
  hand-over `(2 11 7)` of the cyclic configuration `(11; (2,7),(3,12),(6,13))` (present in the generator,
  coefficient `+r_3r_4²r_5t_34t_43t_45t_54`) *with the pair `(1,10)` hanging from the new crossing strand
  7* (`1 < 7 < 10`, colours 6 ∼ 4; `(1,10)` is not linked to the original configuration). It cancels in
  `d²` the product of the two tree terms `(6; (2,11),(3,12))` and `(7; (1,10),(6,13))`, whose union is
  "cyclic through a block". **Family 1: hand-over terms carry their own tree extensions.**
* **`E_6`, `E_7` thresholds**: 12/16, 10/16, 12/16 targeted vertices fail (`targeted_*_ruleH.log`),
  although the minimal pieces are exact; the failing vertices contain further slots of colours on the
  cycle (presumably family 1 and 3).
* **Pure pair-4-cycles** (`11221122`): the generator misses terms with the bijection of the pair-cycle
  `(1 6)(2 5)(3 8)(4 7)` in the four components of the kernel vector of §4 (one strand of the cycle
  crossing `W`, `b = j` or `a = j`: "a pair starting or ending at the mover", the `H⁺` situation of
  06 Def. 8.1); the generator's output is not in the `N_T` family. **Family 2.**
* **Several pair choices among ≥ 4 slots of one colour** (`11122112`, unique `N_T`): four components
  `{4,6,7,8} → {1,3,5}, {1,2,5}`, `{2,4,6,7,8}, {3,4,6,7,8} → {1,2,3,5}` at `r_1³r_2t_12³t_21`
  (`08_classify.py`): the dot-sliding corrections of the cyclic elements for the different choices of
  the colour-1 pairs (they share idempotents) do not add up as `cycle3` assumes. **Family 3.**
* **Length 8 in general** (`08_logs/gen_compare_mon.log`, all 89 inserted words vs `N_T^mon`): the generator
  is exact on **38**, differs on **51** (in 1 component: 15 words, 2: 13, 3–6: 23; 8 of the 51 have a
  pair-4-cycle). Typical single-component failure (`12112211`, unique `N_T`, `08_classify.py`):
  `N_T ∋ −r_1³r_2t_12³t_21 · β : {3,5,6,7,8} → {1,2,3,4}`, `σ = (1 8 3)(2 5)(4 7)` — the tree configuration
  `(6; (1,8),(4,7),(2,5))` with the right strand of `(1,8)` handed over to the unaffected strand 3 of its
  colour on the right. It belongs to the cyclic configuration `(6; (2,5),(3,8),(4,7))`, which is
  admissible only when `3 ∉ I`: at `I ∋ 3` the cycle pair `(3,8)` is replaced by `(1,8)` (a tree), and the
  correction survives. Same shape for `12132213`, `13221321`, `11221121`. **Family 4: cyclic configurations
  propagate to neighbouring vertices at which a cycle pair is replaced by a same-coloured pair with an
  outer left end; the replaced tree term carries an `r·t` hand-over correction.** (NOTES §6 described this
  correction for in-between nodes; the generator does not produce it at these vertices.)

---

## 8. The normal form is the quotient of the intertwiner division (06) — at the first cyclic step

06 Prop. 5.2 (★): for `w = w'·c` (last slot `m`) and `Γ = (ζ_m on C_R, 1 on C_L, h)`,
`ζ_I F(I→K) = Φ_m(I)[K = I∖m] + Σ_J d'_R(I→J) h(J→K) − Σ_J h(I→J) d'_L(J→K)` (`m ∈ I`, `m ∉ K`). Given a
differential `d` of the cube of `w`, take `F` = its components `C_R → C_L` and `d'_R, d'_L` = its components
inside `C_R`, `C_L` (they fix slot `m`); then `d` is the quotient of the division with the homotopy `h`
iff the **residual** of (★) vanishes. `08_hsolve.py --residual-only` computes this residual for `d = N_T^mon`
and `h = h⁺` (Definition 8.1 of 06, `06_lib.step_formula_row` with `SHARED`) in a few seconds; `08_division.py`
does the division itself (`06_divide.divide`) and compares the quotient with `N_T^mon` (slower; same answers).

**Computation 8.1 [computed].** For words whose prefix `w'` is cycle-free (so that `d'` is the tree
formula), compare the quotient of the `H⁺` division with `N_T^mon` (+ G):
* **all 78 words of length 7–8 with a cycle-free prefix** of the systematic lists (`08_data/list_division.txt`:
  the 8 length-7 classes and the sys8 classes, red = first letter; log `08_logs/hres_Hplus.log`; the 8
  length-7 classes also by the full division, `08_logs/division_Hplus.log`): the quotient **equals
  `N_T^mon` in every component for 68 words**, including `11122112`, `12112211`, `12132213`, where the
  `cycle3`-generator fails (§7). By the number `|Same|` of earlier slots of the last colour:
  `|Same| = 1`: 16/16, `= 2`: 21/21, `= 3`: 28/31, `= 4`: 3/10 exact. **Never a failure with
  `|Same| ≤ 2`.**
* length 9 (`A_2`, `08_data/list_division9.txt`, log `08_logs/hres_Hplus_9.log`; the run stopped after the
  first 15 of the 41 `A_2` words): **13 of 15 exact**. 9 of the 15 have a kernel (`111212112` 4, `111221112` 2,
  `111221212` 12, `112112112` 4, `112121112` 4, `112122112` 2, `112212112` 2, `112212212` 2, `112221212` 12);
  in 7 of them the quotient is exactly the G-representative. The two exceptions are **`112212212`** (43
  residual components, shape `(3 7 4 6 9)`: chain `(3,4,6)` with the shared pair `(4,7)`, as in `12212322`)
  and **`112221212`** (39 components, shape `(3 7 4 5 9)`), both with `|Same| = 4`; no member of their
  `N_T^mon` family is the `H⁺` quotient. [Corrected after R08_11 §E.1: the first version named `112212112`,
  which is exact, and only one exception; in the log the kernel line of `08_hsolve.py` precedes the header
  of its word.] With 11's transport formula instead of `H⁺` (referee's own implementation,
  `R08_logs/json_div9.log`, `json_len9.log`) the division is exact and its quotient is the stored `N_T^mon`
  for all 15 words, the two exceptions included, and for the 14 `D_4` words of length 8 of the same list.
* the 10 failures: `12121122, 12212122, 12212322, 12221122, 12221322, 12232122, 12321322, 21112211,
  21121211, 21212211` (residual non-zero in 7–21 components). They are *not* characterised by cyclic
  hanging graphs: `08_cyclic_hanging.py` (log `08_logs/cyclic_hanging.log`) finds `H⁺`-configurations with a
  cyclic hanging graph in 5 of the 10 failing words but also in 18 of the 68 exact ones (there the tree
  condition correctly omits them). Example `12121122`: the residual lives in
  `{5,6,7,8} → {1,2,4}, {1,3,4}, {2,3,4}`, `{x,5,6,7,8} → {1,2,3,4}` with bijection `(1 6)(3 5)(2 7 4 8)`
  (chain `(2,4)`, the shared pair `(4,7)` of `H⁺`, colour-1 pairs `(1,6)`, `(3,5)`; `(3,5)` is interlaced
  with both arcs `(2,4)`, `(4,8)`) and factor `(x_7 − x_8)`.

Solving (★) for the correction `dh = h − h⁺` (`08_hsolve.py A 3 1 12121122 --comps "5,6,7,8>1,2,3,4"`): the
solution is **unique** and is the single term

    dh : {5,6,7,8} → {1,2,3,4},   σ = (1 6)(3 5)(2 7 4 8),   coefficient  r_1² r_2³ t_12² t_21 · (x_7 − x_8)

— exactly the `H`-coefficient `(−r_2)^2 ∏_{a∈Same∖𝔠}(x_a − x_m) ∏_{p∈F} r_p t_{c(p),c(x_p)}` of the chain
`(2,4)` with the forest `{(1,6), (3,5), (4,7)}` (`(4,7)` the shared pair of `H⁺`), whose hanging graph is
**not a tree** (`(3,5)` is interlaced with both arcs; `(4,7)` is linked to `(1,6)` and `(3,5)`). So the
missing term is `H⁺` with the tree condition dropped, with the ordinary product coefficient (one term,
no extra bigon factor) — in this instance. The other failures are being solved the same way
(`08_logs/run_hfix.sh`, log `08_logs/hfix.log`, restricted to the components near the residual). Second
instance, `12212322` (`m = 8`, `Same = {2,3,5,7}`): again **unique**, two terms (the unaffected slot 6
free), `dh : {4,7,8} → {1,2,3}` and `{4,6,7,8} → {1,2,3,6}`, `σ = (1 4)(2 7 3 5 8)`, coefficient
`−r_1r_2⁴t_12t_21·(x_7 − x_8)`: the chain `(2,3,5)` with the shared pair `(3,7)` and the pair `(1,4)`, with the
`H`-coefficient `(−r_2)³(x_7 − x_8)·r_2t_21·r_1t_12` — but here `H⁺` rejects it because the shared pair
`(3,7)` is **blocked by the arc `(5,8)`** (interlaced, same colour), not because of a cycle. So the two
instances violate *different* admissibility conditions of `H⁺` while carrying the standard coefficient;
no rule is proposed from two instances.

**Definition 8.3 (the homotopy `H⁺'`).** `w = w'·c`, last slot `m`, `Same = {a < m : c(a) = c}`, `I ∋ m`. Terms
`(𝔠, F)`: a chain `𝔠 = (a_1 < ⋯ < a_s)` in `Same ∖ I` (`s ≥ 0`; arcs `(a_1,a_2), …, (a_s, m)`), and a set `F`
of pairwise disjoint pairs, disjoint from `{a_1, m}`, of two kinds: *ordinary* pairs `p = (a_p < b_p)`,
`a_p ∉ I`, `b_p ∈ I`, `b_p < m`, `a_p ∉ 𝔠`, and *shared* pairs `(a_i, b)`, `i ≥ 2`, `b ∈ I`, `a_i < b < m`,
`c(b) = c` (at most one per `a_i`). Admissible iff (i) no ordinary pair is interlaced with an arc and of
colour `c`; (ii) no two pairs of `F` of equal colour are interlaced; (iii) the graph on `{root} ⊔ F` with an
edge `root — p` for every arc interlaced with an *ordinary* pair `p` of adjacent colour (connector: the arc's
end inside `p`) and an edge `p — q` for linked pairs is a **tree**. Bijection, target, sign and coefficient
`ε · (−r_c)^s ∏_{a ∈ Same∖𝔠}(x_a − x_m) ∏_{p∈F} r_p t_{c(p),c(x_p)} ε_p` exactly as in 06 Conjecture H / Def. 8.1.
The only change from `H⁺` (06 Def. 8.1, `06_lib` with `SHARED`): shared pairs are not compared with the
chain arcs at all (06 exempts only the arcs ending or starting at `a_i`). Implementation: `08_hplus2.py`
(monkeypatches `06_lib._hanging_parents`, nothing in 06 is modified).

**Modification `H⁺'` (`08_hplus2.py`, tested, not yet a rule):** in `H⁺`, a hanging pair that starts at
a chain slot (the shared pairs of 06 Def. 8.1) is neither blocked by nor linked to any chain arc (06 only
exempts the arcs ending or starting at that slot); everything else unchanged (tree condition kept). **Result
(`08_logs/run_hres_prime.sh` → `08_logs/hres_Hprime.log`): on all 78 words of length 7–8 with a cycle-free
prefix, the `H⁺'` quotient equals `N_T^mon` for 75** — the 68 `H⁺`-exact words stay exact, and 7 of the 10
exceptions (`12212122, 12212322, 12221122, 12221322, 12232122, 21112211, 21121211`) become exact. The 3
remaining exceptions `12121122`, `12321322`, `21212211` all have a 7-component residual of the same shape
(for `12121122` the missing term is the non-tree hanging graph solved above). So **`H⁺'` is the better
homotopy**; `H⁺` is the special case where no shared pair meets a later arc. (Length 9 under `H⁺'`: running
in the same log.) At the `E_6`/`E_7` N-thresholds `H⁺'` does not help (Computation 8.2).

**Computation 8.2 (the division at the minuscule thresholds) [computed].** The minimal cyclic stacks have a
cycle-free prefix, so (★) applies with `d'` = tree formula. `08_local_division.py` takes the piece closed under
the targets of all homogeneous elements of homological degree −1 *and* of the rows of `h⁺` (so that every
term of (★) at a vertex of the piece is known), solves `N_T^mon` there and computes the residual
(log `08_logs/local_division.log`):

| threshold, top | piece | `N_T^mon` | residual of (★) with `h⁺` |
|---|---|---|---|
| `sl_8 ω_4` 15, `{6,11,12,15}` (T) | 96 | unique | **0** of 130 components |
| `D_6` 13, `{7,11,12,13}` (T) | 68 | unique | **0** of 80 |
| `E_6 ω_1` 14, `{6,12,13,14}` (B) | 92 | unique | **0** of 127 |
| `E_6 ω_1` 14, `{7,10,11,14}` (N) | 84 | unique | 3 of 161 non-zero |
| `E_7` 15, `{8,12,14,15}` (B) | 92 | unique | **0** of 127 |
| `E_7` 15, `{9,10,11,15}` (N) | 84 | unique | 3 of 161 non-zero |

So at the `sl_8`, `D_6` thresholds and for the B-configurations of `E_6`, `E_7` the normal form is, on these
pieces, exactly the quotient of the `H⁺` division. For the N-configurations of `E_6`/`E_7` (last colour 4
with `Same = {3,6,11}`: the case `|Same| = 3`) it is not: the residual in `{7,10,11,14} → {2,3,6}, {3,5,6},
{2,5,6}` has bijections `(2 7)(5 10)(3 11 6 14)` (chain `(3,6)` with the shared pair `(6,11)`) and
`(2 7)(3 11)(5 10)(6 14)`, and contains the factor `(x_{4,3} − x_{4,4})` and, in one component, a bigon factor
`(t_45 x_{4,4} + t_54 x_{5,2})` — a missing homotopy term with a cyclic hanging graph and one bigon factor
(the local `dh` solve is running: `08_logs/local_division_E6_N_solve.log`). `H⁺'` does not remove it.

*Failed attempt:* dropping the tree condition altogether (`08_hplus.py`: every connected hanging graph,
coefficient from a breadth-first spanning tree) makes things worse: residual in 159 components for
`12121122` and 222 for `12112211` (which `H⁺` gets right). So cyclic hanging graphs need their own rule;
one instance is not enough to propose it (the other 9 are being solved).

So, at the first cyclic step, **"`N_T^mon` = quotient of the division with `H⁺`" is a closed formula**
(chains + hanging forests + one division by `ζ_m`) in 68 of 78 words of length 7–8 and 13 of the 15 of
length 9 that were run (the two exceptions have `|Same| = 4`), and always, in these data, when the last
colour has at most 3 occurrences; the dotted terms, the coefficients 2 and all hand-over terms (including the families 1, 3, 4 of §7
that the `cycle3` generator misses) are its expansion. What remains: (i) `H⁺` with cyclic hanging graphs
(the 6 exceptions); (ii) steps after a cyclic prefix (`12211221`: `08_hsolve.py A 3 1 12211221`, running),
where `d'` itself has cyclic terms.

**Remark 8.4 (why a division produces exactly `N_T`, and not another gauge).** Where `N_T^mon` is unique
(§4: every word of length ≤ 8 without a pure pair-4-cycle, all threshold pieces), it is *characterised* by
two properties: `d ≡ d_T mod (r)³` and monotonicity. A quotient of an exact division has both as soon as the
homotopy is monotone and built from tree data (as `H⁺`, `H⁺'` and the transport homotopy of
`11_comparison_map.md` Conjecture T are): monotone because every factor is; and equal to the tree formula
modulo `(r)³` because a cycle needs at least three pairs, so modulo `(r)³` only configurations with ≤ 2 pairs
enter (★), exactly as for a cycle-free word, where the quotient is the tree formula (06 §7, 07, 11). The
last step is a heuristic, not a proof (it needs the division to be compatible with reduction modulo
`(r)³`, i.e. that `ζ_m F ≡ R mod (r)³` determines `F mod (r)³`, which holds because `ζ_m` has no `r` and is a
non-zero-divisor — 06 Prop. 4.4 — but the identification of the low-order part of `R` with the cycle-free
computation was not written out). So **uniqueness of `N_T^mon` (computed) is the reason** the division
returns it; where `N_T^mon` is not unique (pair-4-cycles, length ≥ 9) the division picks one member of the
family — in 7 of the 9 non-unique length-9 cases checked so far it is exactly the G-representative (the other two are `H⁺`-exceptions with `|Same| = 4`); with the transport formula of 11 in place of `H⁺`, in all 9 (referee's
computation, R08_11 §D.3, `R08_logs/json_div9.log`). *Cross-check with
`11_comparison_map.md`:* the transport homotopy (Conjecture T) of that front reproduces `N_T^mon` in the
same cases; its Prop. 4.6 identifies the terms by which it exceeds `H⁺` as hand-overs at shared-pair slots —
the same terms that the variant `H⁺'` (Definition 8.3) adds, which explains why `H⁺'` repairs 7 of the 10
`H⁺` failures.

## 9. Status

**Proved:** Prop. 1.3 (a configuration with `L` links on `|F|` pairs has only `(L − |F|)`-dotted
homogeneous elements of its own shape) and Prop. 1.4 (pure pair families whose link graph is connected with
exactly one cycle give dot-free monotone gauges), from PROOFS Prop. 3 and 04 Cor. 7.2 (which uses F1);
numerically re-checked (`08_prop13.py`; the referee's `R08_prop13.py`; `F08_prop14.py`). Both passed one referee
pass (R08_11: correct), except the existence paragraph of 1.4, which was written after the report
(post-referee, not refereed).

**Computed (exact; complete solution sets, no minimisation; all stored data re-verified by `08_verify.py`):**
* §3: non-existence of dot-free completions of `δ₀+δ₁` for 5 of 8 length-7 classes, 13 of 16 `A_2`
  length-8 classes and **at all four minuscule thresholds** (closed local pieces, a global statement by
  §2.2); existence and uniqueness for `1221122`, `2112211`, `2132213`.
* §4: existence of `N_T^mon` everywhere tested; uniqueness iff no pure pair-4-cycle at length ≤ 8;
  uniqueness on all minimal threshold pieces.
* §5: gauge equivalence `d_F = (1+h)N_T(1+h)^{-1}` with unique explicit two-term `h` (3 classes).
* §6: Prop. 6.2 (leading dotted part) on > 1000 components; exactness of the drawing generator at
  length 7 and on the minimal threshold pieces; 72/72 targeted vertices at the `sl_8 ω_4` threshold.
* §8: `N_T^mon` = quotient of the `H⁺` division for 68/78 words of length 7–8 with cycle-free prefix
  (all 37 with ≤ 3 occurrences of the last colour), 13 of the 15 `A_2` words of length 9 that were run (9 with
  a kernel, of which 7 give the G-representative; exceptions `112212212`, `112221212`, `|Same| = 4`; with 11's
  transport formula all 15, referee R08_11 §D.3); with `H⁺'` (Definition 8.3)
  for 75/78; at the thresholds (closed pieces) for `sl_8 ω_4` 15, `D_6` 13 and the B-configurations of
  `E_6`, `E_7`; the missing homotopy terms of `12121122` and `12212322` (unique).

* §11: data beyond the first cyclic step (all 28 words of length 8 with a cyclic length-7 prefix, the first
  length-9 words, pieces one slot beyond the thresholds); `N_T^mon` unique iff no pure pair-4-cycle there
  too; it stops being unique one slot beyond every threshold (pair-4-cycle by 03 Lemma 2.4); the transport
  rule (Conjecture 11.2) on 9/9 instances.

**Conjectured:** (C1) `N_T^mon` exists for every word. (C2) At a step `w = w'·c` with `w'` cycle-free and
`c` occurring at most 3 times in `w`, `N_T^mon(w)` is the quotient of the `H⁺` division (in particular the
division is exact). (C2') The `H⁺'` division (Definition 8.3) is exact and gives `N_T^mon` for every step with a cycle-free
prefix except for a class of configurations not yet characterised (exceptions found: `12121122`, `12321322`,
`21212211`, the N-configurations of the `E_6`, `E_7` thresholds; the missing homotopy terms are known
exactly only for `12121122`). (C3) Prop. 6.2 for every 4-cycle configuration. (C5) Conjecture 11.2 (transport rule at the second step). (C4) At length ≤ 8, `N_T^mon` is
unique iff there is no pure pair-4-cycle.

**Failed / open (smallest counterexamples):**
* The dot-free normal form (the hope of the task): does not exist — smallest counterexamples the
  length-7 classes `1122112, 2211221, 1221322, 2213221, 1322132` (every red), and every threshold.
* `N_T^mon` without a gauge condition: not unique from `11221122` (pair-4-cycle) and from length 9 on
  without pair-4-cycles (`111212112`, kernel 4).
* The drawing generator (NOTES §6 rule + rule H): smallest failures `12112211`, `11221121` (one
  component each, §7 family 4), `11122112` (family 3), `11221122` (family 2); at thresholds `D_6` 13
  (family 1, 6/12 vertices), `E_6`, `E_7` (10–12/16 vertices); beyond the thresholds (16-slot `sl_8`,
  15-slot `D_6`) almost every targeted vertex fails.
* `H⁺` division: fails for 10 words of length 8 (smallest `12121122`, `12321322`); `H⁺'` repairs 7 of
  them; dropping the tree condition of the hanging graph altogether is wrong (`08_hplus.py`: 159 / 222
  residual components for `12121122` / `12112211`); the N-configurations of the `E_6`, `E_7` thresholds
  are not given by `H⁺` or `H⁺'` (3 residual components, with a bigon factor). After a cyclic prefix
  (`12211221`): the homotopy was not determined (solve still running).
* Not done: prediction of the cyclic terms from the Sliding Lemma of 05; types with fewer than 5 instances
  in the data (tadpoles, two cycles, 6-cycles) — no rule proposed for them.

## 10. The data set (one normal form, annotated) and its coverage

**Normal form of the data.** `N_T^mon` (tree terms with ≤ 2 pairs fixed; complete monotone dotted ansatz at
`r ≥ 3`) with the **gauge condition G**: if the solution space `p + span(K)` is not a point, the
representative with the fewest non-zero coefficients (ties: smallest `ℓ¹`), exact for `dim K = 1`, greedy
otherwise; the kernel is stored in each file (`kernel_terms`). Uniqueness without G: §4. **At length 9
`N_T^mon` is no longer unique without pure pair-4-cycles** (`A_2`: `111212112` kernel 4, `111221112` 2,
`111221212` 12, `112112112` 4, `112121112` 4, …): the kernel vectors are `[h, δ₀]` for dot-free degree-0
elements `h` with long hand-over cycles, e.g. `(1 8 2 5 7 3)(4 6 9)` at `r_1r_2²t_12t_21²`
(`08_data/A2_W1_111212112_mon_dotted_R3.json`, `kernel_terms`). So G is a genuine extra convention from
length 9 on; where the `H⁺` division applies, its quotient picks a member of the family: of the 15 `A_2`
words of length 9 run with `H⁺` (§8), 9 have a kernel, and in 7 of them the quotient is the
G-representative (the other two, `112212212`, `112221212`, are `H⁺` failures); with 11's transport formula
the quotient is the G-representative in all 9 (referee, R08_11 §D.3). [Corrected after R08_11 §E.1: the first
version said "in all 9 length-9 cases tested so far", a state after 9 words of which 5 had a kernel.]

**Files.** Full cubes: `08_data/<T><n>_W<red>_<word>_mon_dotted_R3.json` (systematic lists `sys7` (8),
`sys8` (91 `A_3` classes), `sys8d4` (18 `D_4` classes with the trivalent node), `sys9a2` (72 `A_2` classes of
length 9; running), red = first letter; logs `08_logs/batch_sys*_mon.log`). Pieces:
`08_data/pieces08/<name>__<top>.json` (threshold words from several tops: `08_logs/pieces08.log`;
configuration types: `08_logs/pieces08_types.log`, list `08_data/list_types.txt` from `08_typesearch.py`).
Every stored differential is checked by `08_verify.py` (log `08_logs/verify_all.log`).

**Annotated records.** `08_dataset.py` writes one JSON record per term that is not a tree term with its
tree coefficient: word, type, red, source, target, bijection and its cycles, monomial, `r`-degree, dots (as
source slots), coefficient, the strands crossing `W`, the shape (`config` = mover + exchange pairs, with
the configuration's links, blocks, Betti number and type; or `handover`), and the nearest cyclic
configuration (at the same vertex or one differing by a same-coloured swap or one slot) with the set of
slots where the two diagrams differ. **`08_data/dataset_v3.jsonl`: 10 008 records from 226 files** (all `N_T^mon` files with red = first letter,
including the 28 words beyond the first cyclic step, and all pieces; list `08_data/dataset_files.txt`;
per-word summaries `08_data/dataset_v3_words.jsonl`; v1, v2 are earlier subsets). Composition: 5 505 dotted
terms with the bijection of a cyclic configuration (N 4280, T 679, B 324, tadpole 123, 4-cycle+tail 75,
two cycles 21, blocked 3) and 4 503 dot-free hand-over terms; for 3 715 of the hand-overs the diagram differs
from the nearest cyclic configuration in exactly 2 slots (a same-colour transposition: dot-sliding
corrections and rule H), for 704 in 3 (e.g. the transport terms of §11), for 84 in 4–6. No record changes a tree term (every tree term is present with its coefficient in every file).

**Coverage** (`08_coverage.py`, instance = (word, `(j,F)`) with the cyclic component inside the data;
`08_logs/coverage_v3.log`; data set `08_data/dataset_v3.jsonl`, 10 008 records, 226 files, 182 words):

| configuration type | instances | words |
|---|---|---|
| 4-cycle through the mover, pattern N | 340 | 149 |
| pure pair-4-cycle (gauge, Prop. 1.4) | 36 | 23 |
| 4-cycle, pattern T | 30 | 22 |
| 4-cycle, pattern B | 28 | 22 |
| 4-cycle through the mover + one tail pair | 22 | 14 |
| tadpole (mover off the 4-cycle, tail 1) | 9 | 5 |
| two cycles (Betti 2, sharing a path) | 2 | 2 |
| 6-cycles, tails ≥ 2 | 0 (type pieces still running) | |

Colour multiplicities in the data: 1–7 (most often 3–4). Types with fewer than 5 instances (two cycles,
6-cycles) are not covered well enough to propose a rule, and none is proposed.

**The homogeneous space of a cyclic component** (`08_space.py`; task step 2(c)): e.g. at the `sl_8 ω_4`
threshold the component `{6,11,12,15} → {1,2,5}` of the cyclic configuration has 13 homogeneous basis
elements in 5 bijections: 9 with the own bijection (one dot on any of the 9 strands of the configuration,
Prop. 1.3) of which `N_T` uses 7 (Prop. 6.2: mover, both strands of the source/sink pairs), and 4 dot-free
hand-overs of which `N_T` uses one, `(1 11 6)(2 12)(5 15)` (the mover hands over to `b_p = 6`). For
`1322132` (B): 26 elements in 6 bijections, `N_T` uses 3 (the own bijection only; the hand-overs of rule H
sit in neighbouring components). For `1221122`: 15 elements in 9 bijections, `N_T` uses 10.

## 11. Beyond the first cyclic step: data (lead's priority 2)

The recursion (06 §5, 11 Conjecture T) explains `N_T^mon` at the first cyclic step; the open problem is the
step after it, where `d'` = `N_T^mon` of a cyclic prefix. Data in the same normal form (`N_T^mon` + G),
full cubes, red = first letter (`08_batch.py … --dotted --monotone`):
* `08_data/list_beyond8.txt`: the 8 cyclic length-7 classes `p` followed by one letter (`A_3`: 24 words;
  `D_4`: the 4 classes using colour 3 followed by 4) — log `08_logs/batch_beyond8_mon.log`;
* `08_data/list_beyond9_all.txt`: `p` followed by two letters (72 words, in two halves
  `list_beyond9a.txt`, `list_beyond9b.txt`) — logs `08_logs/batch_beyond9_mon.log`, `batch_beyond9b_mon.log`;
* local pieces one and two slots beyond the thresholds: `sl_8 ω_4` 16 slots (`A7w4_16`), `D_6` 14 and 15
  (`D6w6_14`, `D6w6_15`), `E_6` 15 and 16 (`E6w1_15`, `E6w1_16`), `E_7` 16 and 17 (`E7w7_16`, `E7w7_17`),
  `D_7` 16 (threshold) — `08_logs/pieces08.log`, `08_logs/pieces08_beyond.log`, data `08_data/pieces08/`.
Each solved file is annotated by `08_dataset.py` (configuration of every term) and summarised below.
(`sys9a2`, the cycle-free-prefix length-9 list, was stopped at 29/72 to free the machine for these runs.)

**First results (length 8, prefix = a cyclic length-7 class; `08_beyond.py`, `08_data/beyond_summary.json`).**
For `w = p·c` write `F` for the terms of `N_T^mon(w)` from `C_R` to `C_L` (the connecting map of the cone,
which the recursion must produce) and "inherited" for the terms fixing the last slot (they should be `N_T^mon(p)` on `C_L` and on `C_R`;
their number is exactly twice the number of extra terms of `N_T^mon(p)` in every row).

| `w` (red) | kernel (pair-4-cycles) | extra terms | extra terms in `F` | cyclic configurations through `m` |
|---|---|---|---|---|
| `11221123` (1), `12211223` (1), `21122113` (2), `22112213` (2), `12213224`, `13221324`, `21322134`, `22132214` (`D_4`) | 0 (0) | 14–20 | **0** | none |
| `11221121` (1), `13221321` (1), `13221323` (1), `22112212` (2), `22132212` (2) | 0 (0) | 11–15 | **1** | none |
| `22132211` (2), `12213221` (1) | 0 (0) | 21, 30 | 11, 12 | 2 (N) |
| `21322131`, `21322133` (2) | 0 (0) | 33 | 17 | 2 (T) |
| `12211222`, `12213222`, `21122111` | 0 (0) | 56–62 | 38–42 | 4 (N) |
| `11221122`, `22112211` | 1 (1) | 71 | 57 | 6 (N) |
| `12211221`, `21122112`, `12213223`, `13221322`, `21322132`, `22132213` | 1 (1) | 29–58 | 12–48 | 2–6 (N, B, T) |

*The one-term case is the cleanest instance of the second step:* no new cyclic configuration, yet `F`
has exactly one term beyond the tree formula, always of the same shape (5/5 instances): with
`C = (j; F_C)` the cyclic configuration of the prefix and `q = (a_q, b_q) ∈ F_C` its pair of the new colour
(`c(m) = c(q)`), the term is at `I = I_C ∖ {b_q} ∪ {m}`, `J = J_C`, with the bijection of `C` in which the
transposition `(a_q b_q)` is replaced by the 3-cycle `(a_q b_q m)` (`m ↦ a_q` on the right, `a_q ↦ b_q`,
`b_q ↦ m` on the left: the strand of `m` takes over the role of `b_q`, the left strand at `b_q` is pushed
out to `m`), dot-free, coefficient `−mono(T_e)·r_{c(q)}t_{c(q),c'}` (the magnitude of the dot-sliding
corrections of §1.3), and in all five instances `q` is an **in-between** node of the cycle (Prop. 6.2: its
leading dots cancel):

| `w` | `C` (prefix) | term | coefficient |
|---|---|---|---|
| `11221121` | `(3; (1,6),(2,5),(4,7))` N | `{3,5,7,8} → {1,2,4}`, `(1 6 8)(2 5)(4 7)` | `−r_1³r_2t_12³t_21` |
| `13221321` | `(3; (1,5),(2,6),(4,7))` B | `{3,6,7,8} → {1,2,4}`, `(1 5 8)(2 6)(4 7)` | `−r_1²r_2r_3t_12²t_23t_32` |
| `22112212` | `(3; (1,6),(2,5),(4,7))` N | `{3,5,7,8} → {1,2,4}`, `(1 6 8)(2 5)(4 7)` | `−r_1r_2³t_12t_21³` |
| `22132212` | `(4; (1,6),(2,5),(3,7))` N | `{4,5,7,8} → {1,2,3}`, `(1 6 8)(2 5)(3 7)` | `−r_1r_2³t_12t_21t_23²` |

| `13221323` | `(3; (1,5),(2,6),(4,7))` B | `{3,5,7,8} → {1,2,4}`, `(1 5)(2 6 8)(4 7)` | `+r_1r_2r_3²t_12t_21t_32²` |

(The fifth instance, `13221323`, completes the length-8 data: `08_logs/batch_beyond8_mon.log`, all 28 words
solved; the other two new words `21322131`, `21322133` have new T-configurations through `m`, 17 extra
terms in `F` each.)

**Observation 11.1 (transport term; 5/5 instances, computed).** In each case the coefficient is

    (−1)^{#{x ∈ I_C : b_q < x < m}} · r_{c(q)} · c_{e_<}(q),

where `c_{e_<}(q) = sign(T_{e_<}) mono(T_{e_<}) t_{c(q), c(v_<)}` is the coefficient of Prop. 6.2 for the link
`e_<` from `q` to its neighbour `v_<` on the cycle with the *smaller* `b` (for an in-between node the two
links give opposite values, so the choice matters). Signs: `11221121`: `(−1)·(+1)`; `13221321`: `(+1)·(−1)`;
`13221323`: `(−1)·(−1)`; `22112212`: `(−1)·(+1)`; `22132212`: `(−1)·(+1)` — all as observed. This is
§7's family 4 ("a cyclic configuration propagated to a vertex where a cycle pair is replaced") seen from
the recursion: the transport of the prefix's cyclic terms through the new strand (cf. 11 §4.7, where the
correction for `12211221` consists of transports of the cyclic terms of `N_T(prefix)` plus one further
component). Five instances, all of length 8 and with no unaffected slot.

**Test as a rule (`08_transport_check.py`).** Predict, for every word `w = w'·c` and every vertex `I_C ∌ m`,
every 4-cycle configuration `C` of `w'` admissible at `I_C` and every in-between pair `q` of `C` with
`c(q) = c(m)`, the transport term above. Over-prediction found at once: in `11221121`, `22112212`,
`22132212` the *inner* in-between pair `q' = (2,5)` gets no term. The condition that separates them:
**no slot of the configuration `C` of colour `c(q)` lies strictly between `b_q` and `m`** (for `q' = (2,5)`
the slot `6 = b_q` of the outer pair lies in between; in pattern N the transported pair is the outer one).
Two stricter variants were refuted by the length-9 word `112211211`: "`m` is the next slot of colour `c(q)`
after `b_q`" and "no slot of `I_C` of that colour in between" both miss its two transport terms
(`{3,5,7,9} → {1,2,4}` and `{3,5,7,8,9} → {1,2,4,8}`, bijection `(1 6 9)(2 5)(4 7)`, with the unaffected slot 8
of colour 1 on the left resp. on the right — the sign `(−1)^{#{x∈I_C : b_q<x<m}}` accounts for it). With the
configuration condition (default of `08_transport_check.py`), on all 28 length-8 words and the first 9
length-9 words `p·c·c'`: **9 predictions, 9 found with the right coefficient, 0 wrong, 0 missing**; terms of `F` not explained by the tree formula, the transport rule or a cyclic
configuration through `m` (or a neighbouring vertex): none in the 22 words with unique `N_T^mon`, 1–2 in each
of the 6 words with a pair-4-cycle (gauge-fixed by G; e.g. `11221122`: `{4,5,6,8} → {1,2,4}`,
`(1 6)(2 5)(3 8 4)`). The remaining length-9 data (running) are the test proper: `python3 08_transport_check.py 08_data/list_beyond9_all.txt`.

**Conjecture 11.2 (transport rule at the step after a cyclic prefix; computed on 9/9 instances, no
counterexample among the 22 + 3 words with unique `N_T^mon`).** Let `w = w'·c`, `m` the last slot, `w'` with
cyclic 4-cycle configurations. For every vertex `I_C ∌ m` of the cube of `w`, every 4-cycle configuration
`C = (j; F_C)` of `w'` admissible at `I_C`, and every pair `q = (a_q, b_q) ∈ F_C` such that (i) `c(q) = c(m)`,
(ii) `q` is an in-between node of the cycle (order by `b`, `b(M) = j`), (iii) no slot of `C` of colour `c(q)` lies
in `(b_q, m)`, the normal form `N_T^mon(w)` contains the dot-free term

    (−1)^{#{x ∈ I_C : b_q < x < m}} · r_{c(q)} · c_{e_<}(q) · β_σ :  I_C ∖ {b_q} ∪ {m}  →  J_C,
    σ = σ_C with the transposition (a_q b_q) replaced by  a_q ↦ b_q ↦ m ↦ a_q,

`c_{e_<}(q)` the Prop. 6.2 coefficient of the link from `q` to its neighbour with the smaller `b`; and, when
no cyclic configuration of `w` passes through `m`, these are all the terms of the connecting map `F` beyond
the tree formula. (Scope of the evidence: 4-cycles of length-7 prefixes; the transport of the *dotted* and
hand-over terms of `N_T(w')` in general — 11 §4.7 — is not described by this rule.)

**Where `N_T^mon` stops being unique: one slot beyond every threshold (computed + 03 Lemma 2.4).** At the
four thresholds there is no pure pair-4-cycle and `N_T^mon` is unique on every piece solved (§4). One slot
beyond (`D_6` 14, `sl_8 ω_4` 16, `E_6 ω_1` 15, `E_7` 16, and `D_6` 15) the new slot `m` has the colour of the
mover of a threshold configuration `C = (j; F)` and lies beyond all its slots, so by 03 Lemma 2.4 (the mover
is a chord to `+∞`) `F ∪ {(j, m)}` is a **pure pair-4-cycle** (`08_coverage.pure_pair_cycles`: `D_6` 14:
`(2,7),(3,12),(6,13),(11,14)`; `sl_8` 16: `(1,6),(2,12),(5,15),(11,16)`; `E_6` 15: `(2,7),(3,14),(6,11),(10,15)`;
`E_7` 16: `(3,10),(4,15),(8,11),(9,16)`), and its dot-free monotone degree-0 element `h_C` (Prop. 1.4) is a
gauge of `N_T^mon`. Accordingly the pieces one slot beyond the thresholds (`08_logs/pieces08.log`) have
kernels: `D_6` 14: 0 for the tops of the old configuration `(11; …)` and `(8; …)`, 1–11 for the tops of the
configurations through slot 14; `sl_8` 16: 0 for `{6,11,12,15}`, 1–9 for the others (on a piece the kernel
also contains the boundary gauges of the top vertex, so the local dimension is an upper bound for the
global one). All these pieces are stored with the gauge condition G (`08_data/pieces08/`, kernels in the
files). So: **`N_T^mon` is the normal form up to and including the minuscule thresholds; beyond them the
pair-4-cycle gauge `h_C` must be fixed by a further convention** (G is a stated but not a structural one; a division, where it is exact, picks one member — beyond
the thresholds the prefix is cyclic and no homotopy is known).

*Length 9 (first 9 of 72 words `p·c·c'`, `08_logs/batch_beyond9*_mon.log`):* kernels of `N_T^mon` 0 (5 words),
2, 16, 16, 32 (not analysed; presumably pair-cycle and hand-over gauges at several vertices, cf. §10),
all fixed by G; the transport rule has no exception on them.

