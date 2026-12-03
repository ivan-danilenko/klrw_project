# 38 — Proofs of computed rules (front 38)

## RESUME NOTES (keep at the top; updated after every step)

### CURRENT STATE (2026-12-03 12:45 PST)

* **Started** 2026-12-03 about 12:40 PST. Read: README_FOR_PROVERS, CONVENTIONS, STATUS rows 26, 30–35, 32 and R32
  (all), 26 §§1, 4, 7.1, 35 §§1, 2, 5, 31 §§0–1.2, `R32_lib.py`.
* **Found (13:40), proofs being written into §1:** (a) a basis theorem for `B_2(T,T)` by Bruhat triangularity (no
  hypothesis), and injectivity of the identity component under a combinatorial hypothesis (HR) on the `δ = 2` cosets,
  via a sign-character argument near the diagonal `Λ` of the inverted strands; (HR) holds at every `δ = 2` coset of
  all whole types of the seven cases and of `D_6 ω_1` (`checks/38_hm_scan.py`, logs `checks/38_logs/hm_scan_*.log`).
  (b) `Φ_{TU} ≠ 0` for every move (inversions allowed) and independence of the reduced word given `[q¹]C′_{TU} = 1`,
  by the same top-coset argument.
* **Proved so far (written below):** see §1 (in progress).
* **Running:** see the next bullet when started.
* **Files of this front:** this file; scripts `checks/38_*.py` (none yet); logs `checks/38_logs/`; data `checks/38_data/`;
  scratch `SCRATCH/38_parts/` with SCRATCH =
  `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`.
* **To resume:** read this block, then the section of the statement in progress.

## Statements (front 38)

(a) identity components suffice (P32.2 of 32); (b) the scalar of the push–pull arrow; (c) `[q¹]C′_{TU} ≤ 1`;
(d) the arrow rule at complement types (Rule SHORT of 35 §5); (e) the shape rule for commuting squares (Conjecture 31.3,
simplest shape).
