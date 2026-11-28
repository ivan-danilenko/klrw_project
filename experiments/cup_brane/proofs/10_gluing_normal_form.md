# 10 — Normal forms for the gluing maps of the cup (I-) brane when colours repeat

## RESUME NOTES (keep up to date)

* **Finished:** reading (README, GLUING, NOTES §§1–2, 02 §§0–1, 7, 04 §9, R04 G0, 06 Rem. 8.0,
  glue/*.py). Framework `checks/10_lib.py` (one step over the polynomial algebra, explicit
  spaces M, H, Z, B with keys and poset descriptions; full `C_{<k}` as codomain); runs in seconds
  for `sl_4 ω_2`. First facts at `sl_4 ω_2` step 1 (§2 below).
* **Doing now:** step 1 / step 5 of `sl_4 ω_2`: candidate normal forms (`checks/10_nf.py`).
* **Next:** symmetry σ (mirror ∘ transpose, `p ↦ p*`) on the unique steps, then on steps 1/5;
  rule; D_4; sl_5 ω_2; higher components.
* **Intermediate results:** logs in `checks/10_logs/` (`explore_A3w2_s1.log`, `nf_A3w2_s1.log`).

## 1. Set-up (framework)

`checks/10_lib.py`: `Case(case)` builds the polynomial (non-inverted) algebra over ℚ, the
envelopes and the shifts exactly as `glue/glue_poly.py` (envelope `S_k` rescaled by the unit
monomial of `glue_analyze.nonneg_rescaling`); `Glued` = iterated cone with provenance; `Step(case,
k, glued)` = the spaces

* `M` = graded maps `S_k[shift] → C_{<k}` of homological degree 0, coordinates
  `(target envelope, target vertex, source vertex, klrw basis braid, parameter monomial, dot monomial)`;
* `H` = graded maps `S_k[shift] → C_{<k}[−1]` (homotopies), same kind of coordinates;
* `Dn : M → M'` (`Z = ker Dn` = chain maps), `Dp : H → M` (`B = im Dp` = null-homotopic maps).

Poset language as in `glue/poset_table.py`: each element is in state `A`, `BL` (in the ideal; left /
right of `W`), `BR`, `C` (not in the ideal; left / right of `W'`); `p:X>Y(q)` = the strand starting at
element `p` in state `X` ends at the position of element `q` in state `Y` (label exchange when `q ≠ p`).

## 2. `sl_4 ω_2`, step 1 (`p1` changes stack)

(work in progress)
