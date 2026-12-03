# R34 — Referee report on 34_joint_propagation.md

## RESUME NOTES

CURRENT STATE (2026-12-03, ~15:30): read 34, README, CONVENTIONS, STATUS rows, 34_lib.py, 34_prop.py, 34_rule.py,
34_cartan.py, 34_verify.py, R31_ruleg/R31_lib helpers, decisive logs. Soundness reading of A done in my head (notes
below to be written). Findings so far: (1) write-up double counts "21 of the 426 838 exact admissible sets (plus 12 574
bounded)" — 426 838 = 414 264 exact + 12 574 bounded; (2) "Round 0 … 85 981 pinned" is the number after round 1
(log: 54 537 after round 0); (3) at inversion arrows Rule 32.8 composes Phi_TU Phi_UT in the polynomial representation
(a product of arrows computed in a faithful rep) — "no product of arrows" overstated; (4) hypothesis "2-cycles span
B_2(T,T)" (dim D(T) = |N| − [q²]C′_TT at unknown types) not in the hypothesis list.
Plan: own scripts R34_cartan.py (B1), R34_lib.py (own model), R34_brute.py (B2), R34_recon.py (B3), R34_region.py (B4),
R34_x37.py (D); git log for C.
DONE (15:00): B1 (R34_cartan.py A3_w2/D4_w1/A4_w2: equal to 34's cartan files; R34_cartan_vs_r31.py: 34's cartan =
R31's product data at every pair of all 7 cases, [q^3] = 0 off 3-path pairs; logs R34_logs/cartan_*.log,
cartan_vs_r31.log). B3 (R34_recon.py, logs R34_logs/recon_{A5_w3_bb,D5_w5}{,_all}.log): shapes fine, dim A_3 exact
at ALL 258 890 / 491 348 pairs, equal to stored R up to arrow signs by exact block comparison after own GF(2) solve,
rank_2 M = 12 652 / 19 724 confirmed; checker controls detected (A3_w2 --flip 17, --flipD 0).
C: prediction hashes unchanged since first commit; git-verifiable: P34.1 only for sl_6 w2 (A5_w2 run 10:36 after
commit f41fda0 10:01), P34.2 (f41fda0 before all A5_w3/D5_w5 runs), P34.3 (controls next day), P34.6(b),(c)
(1b93cae 13:16; wrongD 7,17 log had only the header then; wrongc3 started 14:07). Not git-verifiable: P34.1 for
A4_w2/D4_w1/D5_w1 (same commit as the runs), P34.4, P34.5 (mtime = start second of the runs they precede: bb 12:24:22,
rule_D5_w5 12:25:52), P34.6(a),(d) (flip logs carry no hash).
NEXT: R34_brute.py (written, untested) on A3_w2, D4_w1, A4_w2; then region test; then x37; then write report.
Running jobs of mine: none.
Files of mine: this report; proofs/checks/R34_*.py; proofs/checks/R34_logs/; proofs/checks/R34_data/;
scratch R34_parts/ in the session scratchpad.

---

## §0 Verdict table

(to be filled)

## §1 Soundness of the deduction (task A)

Code read: `checks/34_lib.py` (901 lines), `checks/34_prop.py` (628 lines), the helpers it imports from
`R31_ruleg.py` (`batch_rank`, `admissible_batch`, `exact_qrank`, `span_basis`, `annihilator`) and `R31_lib.py` (`rank`,
`rref`, `left_kernel`), `34_rule.py`, `34_cartan.py`, `34_verify.py`, `34_flip.py`; the decisive logs
`34_logs/prop_A5_w3.log` (baseline), `prop_A5_w3_bb.log`, `prop_D5_w5.log` and the round-0 logs `prop_D5_w5_v1`, `_v2`.

**Setting (as I read 34 §1.3–1.4 and the code).** Quiver from `[q¹]C′ = 1`; for every block `(T,V)`, `T ≠ V`, the shape
from `k` and `b = [q²]C′_TV` (Z / F / P / C, nothing else allowed); one absolute bit per P/C coefficient beyond the first
middle `U_0 = min`; `D(T) ⊂ ℚ^{N(T)}` of dimension `d_T := |N(T)| − [q²]C′_TT`, fixed to Rule 32.8's space at the covered
types, forced where `d_T ∈ {0, |N(T)|}`, unknown elsewhere. `S` = all (bits, unknown `D`'s) with `dim A_3 = [q³]C′` at
every pair. The code implements exactly this (`Case.build_offdiag`, `make_pair`); the bit convention of the code
(`P`: row `p_U − (−1)^bit p_{U0}`; `C`: row `p_{U0} + Σ(−1)^bit p_U`) is the one stated, and the degree-3 rows at
`(T,W)` are `R(T,V)⊗α_VW` (with `D(T)` for `V = T`) and `α_TU⊗R(U,W)` (with `D(W)` for `U = W`) — checked line by line,
and independently re-implemented in `R34_lib.py` (which reproduces every number below).

### 1.1 Gauge group, components, slice

**Lemma R34.1 [proved].** Let `D ⊂ ℚ^N` be a subspace and `C_1, …, C_m` the classes of the relation "share the support of
an RREF row" (transitively closed; any column order). (a) `D = ⊕_i (D ∩ ℚ^{C_i})`, and the `C_i` are the connected
components of the matroid whose circuits are the minimal supports of `D`. (b) A coordinate sign change `S = diag(s)`
satisfies `SD = D` iff `s` is constant on every `C_i`.
*Proof.* (a) The RREF rows are a basis and each lies in one `C_i`, so `D = ⊕ span(rows in C_i) ⊆ ⊕ D∩ℚ^{C_i} ⊆ D`. A
vector of `D` whose support meets two classes has its projections in `D` (direct sum) with smaller support, so every
minimal support lies in one class; each RREF row has minimal support (a vector of `D` supported in it is determined by
its single pivot coordinate), so the classes are connected through circuits, i.e. they are the matroid components.
(b) If `s` is constant (`±1`) on each `C_i`, `S` preserves each summand. Conversely, for an RREF row `r`, `Sr ∈ D` has the
support of `r`, which is minimal, so `Sr = λr`, i.e. `s` is constant on `supp r`, hence on each class. ∎

So `G₀ = {ε : ε_TU + ε_UT constant on every component of D(T), T ∈ K₀}` (34 §2 step 1, `global_gauge_images`) is exactly
the group of arrow sign changes preserving the known diagonal spaces; the generators used (flip both arrows of an edge;
flip one orientation of every edge of a class of the union-find of "same component at a known `T`") generate it: an
element is determined by its edge parities `s_e = ε_a + ε_{a′}`, which must be constant on the classes, plus arbitrary
"both arrows" flips. [checked in the code; independently: my `R34_brute.py` computes `G₀` as the kernel of the
constraint matrix (components from the RREF in REVERSED column order) and finds the same dimensions of `G₀` and of its
image on the bits as 34 §3 in the three all-whole cases I ran: 96/62, 481/357, 564/421.]

**Slice.** `G₀` acts on the bits by translation by its image `L`; with `F` the pivots of an echelon basis of `L`, each
coset `b + L` meets `{b_F = 0}` exactly once [proved; elementary]. `G₀` also acts on the unknown `D`'s (coordinate signs);
this does not matter: if every candidate in the slice has the same bits and the same `D`'s, then `S = G₀·R′` because
`G₀` preserves `S` (it preserves the shapes, the known `D`'s and every rank). The slice is fixed once, from `K₀`; types
certified later are *deduced*, never gauge-fixed again, so no second gauge choice is made. **Sound.**

One point the write-up does not make: for "the true `R` lies in `S`" one needs an arrow basis of the true `B` in which the
off-diagonal coefficients are `±1` **and** `D(T)` equals Rule 32.8's space at the covered types. The `Φ_TU` basis at whole
arrows gives the second by Rule 32.8; the first needs (H-λ) plus Conj. 31.3, and nothing is needed at complement arrows
beyond Conj. 31.3 (their scale is free). The write-up's (H-λ) covers this. Fine.

### 1.2 Local enumeration modulo the local gauge (step 2)

At a pair `p`, `local_gauge` returns the image on `p`'s bits of the sign changes preserving the `D`'s occurring in `p`'s
rows (`D(T)`, `D(W)` for adjacent pairs, only the known ones). **Lemma R34.2 [proved].** The rank of the degree-3 rows of
`p` is invariant under this image: for such `ε`, the rows of `p` with bits `b + Mε` are obtained from those with bits `b`
by multiplying column `(U,V)` by `(−1)^{ε_TU+ε_UV+ε_VW}` and each row by a sign (a P row `p_U − σp_{U0}` becomes, after the
change, proportional to `p_U − σ s_U s_{U0} p_{U0}`; a C row likewise; Z rows and the `D` rows are preserved because `ε`
preserves `D(T)`, `D(W)`). ∎ `enumerate_pair` enumerates `y0 + C`, `C` a complement of `Γ_p` in `span(Γ_p ∪ P)`, where
`y0 + span(P)` (union-find roots of the bits, `projection`) contains the projection of the current solution set (the
union-find alone; residual equations ignored — a superset, fine). Admissible set inside `y0 + span(Γ_p ∪ P)` = (admissible
representatives) `+ Γ_p`; its affine hull is `a_0 + span(Γ_p ∪ diffs)` and the equations are the annihilator of that span.
I checked the reduction loop (`comp` collects the original `b` but pivots the reduced `v`; the span is right) and the bit
ordering of `adm` (position 0 = least significant). **Nothing is excluded that should not be.**

### 1.3 Affine hulls and "pinned"

The hull of a set contains it, so every hull equation holds for every candidate in the slice; a bit constant on the
solution set of a system of valid equations is constant on the candidates. "Pinned" therefore remains a valid conclusion
with non-affine sets (it can only be reached less often). **Sound.** Caveat for the *opposite* kind of claim (next
item and §5): the admissible sets are supersets (modular ranks), so "this set is NOT affine" is not established by the
run.

### 1.4 The rank-interval step (2′)

**Lemma R34.3 [proved].** Let the rows of a pair split as `A ∪ B` with `|B| = δ` rows. Then
`rank(A∪B) − δ ≤ rank A ≤ rank(A∪B)`. For a candidate, `rank(A∪B) = r0 = #3-paths − [q³]C′`; the dropped rows are
`D(T)⊗α_TW` (`d_T` rows) and/or `α_TW⊗D(W)` (`d_W` rows), so `rank A ∈ [r0 − Σ_{X missing} d_X, r0]`. ∎
The code (`process_bounded`) uses `lo = p.r0 − Σ C.dimD[X] for X in p.missing` with `dimD[X] = |N(X)| − [q²]C′_XX` read
from the input, and `admissible_interval` excludes only on `rank mod P > r0` (certain, `rank_P ≤ rank_ℚ`) or on an exact
rank `< lo`. The number of dropped rows equals `d_X` **because the candidates in `S` have `dim D(X) = d_X` by
definition** — this is where the hypothesis "the 2-cycles span `B_2(X,X)`" (so that the true `D(X)` has dimension
`|N(X)| − [q²]C′_XX`) enters for the true `R`; see §5. The local gauge used for these pairs preserves only the *known*
`D`'s of the pair — correct, the unknown rows are absent. Bounded pairs processed once are not re-processed with a
tighter interval when one end becomes known (`bdone`), but are re-processed exactly once both ends are known (weaker,
fine). **Sound.**

### 1.5 Modular ranks

`rank mod p ≤ rank_ℚ` for rational matrices whose denominators are units mod `p` (every minor reduces). `admissible_batch`
(with `EXACT_LOW = True`, set in `34_lib`) and `admissible_interval` use the modular rank only to (a) exclude when it
exceeds `r0` — certain; (b) admit when it lies in the target range — possibly a false admission, which enlarges the
admissible set and weakens the equations; (c) recompute over `ℚ` whenever it is below the lower end modulo both primes.
**Only the safe direction is used for exclusions.** The consequence that the write-up overlooks: the *admissible sets*
are supersets, so "21 admissible sets are NOT affine" is not an exact statement (a false admission can turn a 2-point
set into a 3-point set) — I re-decided this exactly, §2.6.

### 1.6 Random compression (D_5 ω_5)

`Solver._param` with `COMPRESS`: every compressed row is a GF(2) sum of the residual equations assigned to it (each equation
added to 3 random rows; `cur[i,c] += 1`), hence a valid equation. Peeled equations are original equations. The expression
matrix parametrises the solution set of (compressed core ∪ peeled equations), a superset of the true residual solution set;
a root with constant expression is constant on the true set; a contradiction `0 = 1` in the compressed core is a genuine
contradiction. **Sound; can only lose pins and under-report the rank.** The final claim rests on "every bit pinned", not on
the reported freedom, so the compressed run's conclusion is as exact as an uncompressed one *given the code is correct*.

### 1.7 The certificate (step 3)

**Lemma R34.4 [proved] (R31 §5.3).** At an adjacent pair `(T,W)` with `D(W)` known and all bits pinned, let `O` be the
other rows and `Z = {d : d⊗α_TW ∈ span O}`. For every candidate, `r0 = rank(O ∪ D(T)⊗α_TW) = rank O + d_T −
dim(D(T)⊗α ∩ span O)`, and `d ↦ d⊗α_TW` is injective (distinct columns `(U,T)`), so `dim(D(T) ∩ Z) = rank O + d_T − r0
=: m`, a number. If `m = dim Z` then `Z ⊆ D(T)`; if `m = d_T` then `D(T) ⊆ Z`. The same for `(X,T)` with `α_XT⊗D(T)`. ∎
Code (`rounds`): the pairs are `(T,W)`, `W ∈ N(T)` known, and `(X,T)`, `X ∈ N(T)` known; `S.pinned(j)` is required for
every bit of the pair (`pair skipped: bits not pinned` otherwise); `zspace` drops exactly the `("D",T)` rows (none are
present anyway since `D(T)` is unknown) and computes `Z` by an exact left kernel; the sum form requires `dim Lo = d_T`,
the intersection form `dim I = d_T` and `Lo ⊆ I`; out-of-range `m` is counted as an inconsistency. Pinned values are
valid for every candidate in the slice, so the certified `D(T)` is the `D(T)` of every candidate in the slice.
**Sound.** (`zcache` caches `(Z, m)`; both depend only on known `D`'s and pinned bits, which never change. Sound.)

### 1.8 Existence check and completeness of condition (iii)

`summary` recomputes the exact rank (`R31_lib.rank`, Fractions) at every pair joined by 3-paths. Condition (iii) at
pairs *not* joined by 3-paths needs `[q³]C′ = 0` there; the run does not check it. I did: `[q³]C′ = 0` at every pair not
joined by 3-paths in all seven cases (`R34_cartan_vs_r31.py`, log `R34_logs/cartan_vs_r31.log`). Also `[q²]C′ = 0` at
pairs without 2-paths (all seven). So `R′ ∈ S` is complete. [computed]

### 1.9 Resume and checkpoint

* `--resume` (the decisive sl_6 ω_3 run): takes over the certified `D`'s and the pinned bits of the baseline file as facts
  and re-collects every pair containing an unpinned bit. The baseline's residual equations all involve unpinned bits
  (they would otherwise be satisfied or contradictory), so the resumed state carries all the baseline's information.
  **Sound, provided the baseline's deductions were valid.** Two weaknesses: the slice compatibility check is only
  `rec["slice"] == self.slice` (the *size* of `F`; the positions are recomputed deterministically from the same input,
  so this is harmless but not a check); and the code that produced the baseline is not the committed one — the baseline
  ran 11:51–12:20 on 2026-12-02 with the pre-restructuring `34_prop.py` (kept only in the scratchpad,
  `34_parts/34_prop_v1_backup.py`; it differs from the 11:16 commit by the `--bounds` additions) and with a `34_lib.py`
  that was changed afterwards (weight-2 merging at 13:01, compression at 15:47) and is in no commit. The baseline's
  deductions are therefore not reproducible from the repository. My regional test (§2.4) re-derives the decisive step
  with independent code.
* `--load-round0` (the decisive D_5 ω_5 run): the checkpoint was written by the 14:06 run of 2026-12-02 (log `_v2`), whose
  round-0 numbers equal those of the 13:01 run (`_v1`) to the unit (631 802 equations, 586 457 residual, 18 893 pinned,
  394 461 + 15 + 11 644 enumerated); `inputs_sig` enforces the same input options (`--bounds` only; no `--oracle`,
  `--partial`, `--seed-*`, `--no-rule`). The pickled `Solver` state is re-used with the *current* methods. Fine.

### 1.10 Is the input products-free?

* `34_lib.Case` reads only `34_data/cartan_CASE` and `34_data/rule_CASE` (grep of all `34_*.py`; `--oracle` is the only
  other input path of `34_prop`, labelled). `34_verify.py` alone reads `R31_data/rel_*`. `34_flip.py` reads the recon and
  cartan files only.
* Decisive runs (commands in the watchdog headers): baseline `34_prop.py A5_w3 --pred P34_2`; `--resume … --bounds
  --branch 6 --tag bb --pred P34_4`; D_5 ω_5 `--bounds --branch 8 --elim-every 100000 --cap 12 --compress
  --elim-once-per-round --load-round0 … --pred P34_5`, checkpoint from `--bounds --branch 8 --elim-every 100000 --local 4000
  --save-round0 … --pred P34_5`. **No `--oracle`, no `--partial`; `--branch` was given but never triggered** (no
  BRANCHING line; the runs were complete).
* **But "no product of arrows" is too strong for Rule 32.8 at inversion arrows.** `34_rule.py` computes, at every arrow
  with a same-colour inversion (344 of the 930 covered types of D_5 ω_5 have one), the identity component of the
  composite operator `Φ_TU ∘ Φ_UT` in the polynomial representation (`R.comp(Phi(T,U), Phi(U,T))`) — that is the
  product of two (push–pull) arrows, computed in a faithful representation. It reads no stored product and runs no
  `klrw` multiplication, but it is a product computation. Also, `R32_lib.load_case` unpickles the part file *including*
  its stored `products` entry and then discards it (read, not used). And the stored idempotents `g_T` are an input. The
  accurate phrase is: "no stored product and no `klrw` product; Rule 32.8 composes push–pull operators in the polynomial
  representation at inversion arrows" (R32 said the same).

**Verdict on A.** Every step, as coded, is a valid deduction (Lemmas R34.1–R34.4 and §§1.5–1.6), the final state of both
decisive runs is "all `D` certified, all bits pinned, inconsistent 0", and the existence check is complete. The logical
structure of "`S ∩ slice = {R′}`" is therefore sound. What it rests on beyond the logic is the *correctness of the code
that actually ran* (for sl_6 ω_3 partly an unpreserved version); my independent tests of that are in §2.

