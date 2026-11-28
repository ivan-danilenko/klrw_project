# 11 — The comparison map `G : C_Φ → C` for every word

## RESUME NOTES (keep at the top; updated after every result)

* **Finished** (all logs in `checks/11_logs/`, data in `checks/11_data/`; every statement below is
  labelled in the body):
  * Tools: `11_lib.py` (klrw element → labelled basis; composite `G = Γ^{(1)}⋯Γ^{(m)}` with H / H⁺;
    chain-map test; mixed basis), `11_br.py` (maps in the labelled basis over the fraction field:
    composition by 06 (6.1), triangular inverse), `11_solve.py` (complete ansatz: chain maps,
    null-homotopic maps, `G`, storage), `11_Hcheck.py`, `11_Hdiff.py`, `11_star_plus.py` (H vs H⁺;
    the last one in 07's klrw-independent engine), `11_divide.py` (iterated division, comparison
    with 08's `N_T`), `11_step.py` (last step with `h` and `F` both unknown), `11_local.py` (local
    division on pieces of big stacks / with an arbitrary prefix differential), `11_repair.py`
    (local search for the missing terms of `h`), `11_scan.py`, `11_explore.py`, `11_print_klrw.py`,
    `11_analyse.py`, `11_words.py`.
  * §2 **Conjecture H is false; H⁺ repairs it** (cycle-free `122122`, `211211`).
  * §4 First cyclic step: division with `H⁺` gives exactly 08's `N_T` on all 8 cyclic classes of
    length 7, on 41 of 44 length-8 words with cycle-free prefix, on the T and B threshold pieces;
    fails on the three E-type N threshold pieces and on 3 length-8 words; the missing terms found
    (§4.5); after a cyclic step (`12211221`) the missing terms are the transports of the cyclic
    terms of the prefix's `N_T` (§4.6).
* **Doing now (background):** `11_solve.py` on the 491 classes of length ≤ 6 (sorted by
  multiplicity, timeout 400 s, `11_logs/solve_len6.log`); `11_local.py` on the 44 length-8 words
  (`11_logs/local8_Hplus.log`); `11_step.py` rmin=2 on `1221122` (`11_logs/step_A3_W1_1221122_r2.log`);
  repairs of `12212122`, `12212322` (`11_logs/repair_1221*.log`).
* **Next:** when the batches finish: rerun `11_analyse.py` (coverage table of §3), fill in the
  length-8 table, and test the transport rule of §4.7 as a generator.

---
