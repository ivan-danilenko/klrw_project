# 08 — A normal form of the differential for cyclic words

## RESUME NOTES (keep at the top; updated after every result)

* **Finished:**
  * `checks/08_comb.py` (pure Python): word data, degree calculus (crossing content, Prop. 7.1 of 04),
    DFS enumeration of all dot-free homogeneous basis elements of any homological degree
    (reproduces 04 Thm 9.1(a): 2447, 1464, 204, 0, 7 for `1221122` red 2; hom. degree 0:
    290 at `r¹`, 8 at `r²`, as R04).
  * `checks/08_alg.py` (sage): maps on the cube, compose, vectorise; `d_T²` of `1221122` red 2
    in 1 s (28 coefficients at `r³`, 14 at `r⁴`, as R04).
  * `checks/08_solve.py`: complete solution set of `δ₀ + δ₁ + ε`, `ε` dot-free of `r`-degree ≥ 2,
    `d² = 0` (deferred-kernel order-by-order solver, no minimisation). Reproduces `d_F` of
    04 Thm 9.1(e) for `1221122` red 2 exactly (unique; 692 terms; 12 extra) in 5 s.
  * **Length 7, all 8 heap classes × all reds (28 cases), `08_batch.py len7`, log `08_logs/batch_len7.log`:**
    a dot-free completion of `δ₀+δ₁` exists (and is unique) only for `1221122`, `2112211`
    (pattern N, same-colour pair *below* the mover) and `2132213` (pattern T); it does **not**
    exist for `1122112`, `2211221`, `1221322`, `2213221` (N) and `1322132` (B): inconsistent at
    `r³`. Independent of the red colour. Same answer with two other reduced-word bases
    (`--basis left|right`, checked on `1221122`, `1322132`).
  * **Normal form `N_T`** (tree terms with ≤ 2 pairs fixed, complete dotted ansatz at `r ≥ 3`,
    `08_dotted.py`, `08_batch.py len7 --dotted`, log `08_logs/batch_len7_dotted.log`): exists and
    is **unique (kernel 0 at every order)** in all 28 cases; keeps every tree term of `r ≥ 3`;
    extra terms: 10/7/9/5/10/8/7/5 (classes in the order of the log), all at the cyclic
    configuration's own component plus a few hand-over terms. Data `08_data/*_dotted_R3.json`.
  * **Generator** `checks/08_gen.py` = tree formula + `../../cycle3.py` `cyclic_element(variant="mix")`
    (NOTES §6 rule: spanning trees × bigon, dots at the touching points) for every unicyclic
    configuration + **rule C (copies)**: for a pair `p` of the mover's colour with `a_p = j+1`, two
    copies of the cyclic diagram, from `I − j + a_p` to `J` and from `I` to `J − a_p + j`, each with
    coefficient `−½(mover's dot coefficient)·r_{c(j)}`. Reproduces `N_T` **exactly in all 8 length-7
    classes** (`08_gen.py compare`).
  * Length 8: `N_T` is NOT always unique: `11221122` red 1 has a 1-dim kernel at `r⁴` (a gauge
    direction `[h, δ₀]`, `h : {5,6,7,8} → {1,2,3,4}`, `σ = (1 6)(2 5)(3 8)(4 7)`), and the
    generator FAILS there (4 vertices): terms with all four pairs of a pair-4-cycle exchanged
    (cycle not through the mover) are missing. Words with a first letter ≠ red are degenerate
    (contractible cube, big kernels): use red = first letter.
  * **MAIN NEGATIVE RESULT (computed): at all minuscule thresholds there is no dot-free completion of
    `δ₀+δ₁`.** `08_local.py … --dotfree` on the piece `P` = vertices reachable from
    `I₀ = {j} ∪ {b_p}` by homogeneous elements (closed, so a global completion would restrict to
    `P`): inconsistent at `r³` for `A_7 ω_4` 15 slots (`{6,11,12,15}`, 73 vertices), `D_6` 13 slots
    (`{7,11,12,13}`, 57; `{6,7,10,11,12,13}`, 255), `E_6 ω_1` 14 (`{6,12,13,14}`, 75; `{7,10,11,14}`, 66),
    `E_6 ω_6` 14 (`{7,11,13,14}`, `{8,9,10,14}`), `E_7` 15 (`{8,12,14,15}`, 75; `{9,10,11,15}`, 66).
  * Generator at the thresholds: `A_7 ω_4` 15: 12/12 targeted vertices OK; `D_6` 13: 6/12 FAIL.
    Local `N_T` on the D6 piece from `{6,7,10,11,12,13}` (255 vertices) is unique and differs from
    the generator in ONE component `{7,10,11,12,13} → {1,2,3,6}`, `σ = (1 10)(2 11)(3 12)(6 13)`,
    coefficient `−r_3r_4³r_5r_6t_34t_43t_45t_46t_54t_64` (hand-over 7 ↔ 11 with the pair (1,10)
    hanging from the new mover 7). Data `08_data/D6_W6_6432154326435_piece_6-7-10-11-12-13.json`.
  * `11122112` (unique `N_T`): generator misses 4 'copies' (components with the same idempotents
    as other cyclic components, several pair choices among 5 colour-1 slots) — `08_classify.py`.
* **Doing now:** batch `08_logs/batch_ins8_dotted.log` (89 words of length 8 = length-7 classes
  with one inserted letter, red 1); `08_logs/batch_a2len8.log` (dot-free, A_2 length 8: all
  inconsistent at `r³` up to case 14; `12112211` solved, non-unique);
  threshold tests `08_logs/targeted_A7w4_15.log`, `targeted_D6w6_13.log` (generator, vertices near
  the cyclic configuration).
* **Next:** fix the generator for two overlapping patterns; E_6/E_7 thresholds; write-up.
* **Where things are:** scripts `checks/08_*.py`, data `checks/08_data/`, logs `checks/08_logs/`.
