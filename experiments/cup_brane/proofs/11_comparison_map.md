# 11 — The comparison map `G : C_Φ → C` for every word

## RESUME NOTES (keep at the top; updated after every result)

* **Finished:**
  * Tools: `checks/11_lib.py` (klrw element → labelled basis of 06 §3, composite
    `G = Γ^{(1)}⋯Γ^{(m)}` of the one-step maps of Conjecture H / `H⁺`, chain-map check),
    `11_explore.py` (print `G` in the labelled basis), `11_print_klrw.py` (print `G` in the klrw
    basis), `11_scan.py` (factor structure of all bracket coefficients).
  * First observation (computed): in the labelled (bracket) basis every coefficient of `G` is a
    product of linear factors `(x_a − x_b)^{±1}` (equal colours), bigon polynomials `Q` and
    parameters, on `111, 1111, 11111, 1121, 1211, 12121, 11211, 2112, 1212` (A_2). It is **not**
    polynomial in general: denominators `(x_a − x_b)` with `a, b ∉ I` (left strands) occur from
    multiplicity 3 on.
  * **Conjecture H is false as stated (computed):** for the cycle-free word `122122` (A_2, red 1;
    `find_cycle` finds no cyclic configuration) the formula of Conjecture H fails at the last step
    (`06_check_step_formula.py A 2 1 122122` → `YYYYYN`), the formula `H⁺` (06 Def. 8.1) holds at every
    step (`… plus` → `YYYYYY`), and the composite with `H⁺` is the comparison map. Also: there the
    space of chain maps `C_Φ → C` has dimension 701, of which 700 null-homotopic (`11_solve.py`), and
    for `12212` (red 1) dimension 16, 15 null-homotopic: uniqueness of `G` holds only up to homotopy
    for these non-degenerate cycle-free words (06 §7.1 claimed dim 1 on its list).
  * Cyclic, division with `H⁺`, compared with 08's `N_T`: `1221122` (red 1) and `1122112` (red 1):
    exact, quotient = `N_T` in every component (`11_logs/divide_len7_Hplus.log`).
  * Bracket algebra engine `checks/11_br.py` (composition by 06 (6.1), triangular inverse); checked:
    `d_Φ G = G d_T` and `G^{-1} d_Φ G = d_T` in brackets for `1111`.
* **Doing now (background):** `11_solve.py` on all 491 classes of length ≤ 6 (`11_data/list_len6*.txt`,
  logs `11_logs/solve_len6_part*.log`); `11_Hcheck.py` (H vs H⁺) on the same list
  (`11_logs/Hcheck_len6.log`); `11_divide.py … plus` on the 8 cyclic classes of length 7
  (`11_logs/divide_len7_Hplus.log`); `11_step.py A 3 1 1221122 rmin=3 l1` (last step with `h` and `F`
  both unknown, `11_logs/step_A3_W1_1221122_r3.log`).
* **Next:** closed form of the bracket coefficients; threshold pieces by local division
  (`11_local.py`, to write); the step after a cyclic step (`12211221`).

---
