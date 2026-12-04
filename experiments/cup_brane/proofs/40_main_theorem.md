# 40. The main theorem on the resolution of the cup module (consolidation)

## CURRENT STATE (resume notes; keep current)

- **[after R40] 2026-12-03 19:05 PST (clock): revision started** by a fixer after the referee report `R40_referee.md`
  (verdict: Theorem 40.1 is a theorem for every minuscule pair, modulo the listed literature; no mathematical error; one
  false phrase in Theorem 40.5(c); defects of provenance, citation and wording; repair list R40 §9, items 1–11, cosmetic
  points R40 §8 E8). Tasks: apply the repair list; adopt the referee's wording of Theorem 40.1 (R40 §7); add a
  self-contained "Setting and notation" section (§0′) with the `sl_2` illustration; a block "Confirmed independently by
  the referee" (§7′). Every change is marked "[after R40]"; corrected statements stay on record. Progress: **REVISION
  NOTES (after R40) at the end of this file** (one entry per item). Only this file is edited; no git command.
- **[after R40] 19:23 PST (clock): revision FINISHED. Nothing of mine is running** (I started no process; no computation
  was run). All eleven repair items of R40 §9 and the cosmetic points E8 applied, except E8's request that
  `40_rescale.py` print "vacuous" (a script; not editable in this revision — §3.5 names the five logs instead). Theorem
  40.1 now stands in the referee's wording (§2.1) with "What this rests on"; the author's seven-clause statement is kept as
  its "detailed form" (the clause numbers used elsewhere). New: §0′ (self-contained setting and notation, `sl_2`
  illustration checked by hand), §7′ (the referee's independent confirmations, numbers checked against the 145 logs).
  Found while revising (not in R40, no consequence): `D_4 ω_1` also has fibre checks at 6 sampled states (26 §8.3).
- Started 2026-12-03 18:00 PST (machine clock, `date`). Front 40: consolidation (tasks A, B, C, D of the brief).
- *Correction of record (18:33, clock):* the intermediate times first written in these notes (18:40, 19:20, 19:55, 20:40,
  20:55, 21:00) were estimates, not clock readings, and were wrong; the clock read 18:33 when the work below was done.
  The order of the steps was as listed; the log files carry their own modification times (tests 18:17–18:19, grading
  checks 18:29–18:31).
- §§1–2 (setting; Theorem 40.1 = the abstract main theorem; Lemma 40.2 "linear ⇒ Koszul complex at a vertex" with full
  proof; Lemma 40.3 Morita; proof of 40.1; Cor. 40.4 = the certificate without (F4), (F5); hypothesis table; literature).
  **Outcome of A: the draft statement is a theorem for every minuscule pair, modulo the literature of 30, 25, 27 — (F4),
  (F5) are not needed.**
- §3 (task B): referee report on 36 §6′ (**correct; no error**; Cor. 36.7 follows by transport alone; Remark 36.8
  upgradable), Theorem 40.5 (general rescaling, any forest, any red labels, any ring with unit parameters; word-independent
  scalars `m_D`; the transported multigrading), Cor. 40.6 (transport), Cor. 40.7 (every point; exactness over the Laurent
  ring for D_6 ω_1 and for the seven stored Laurent files via Lemma 40.7′), §3.4 (CONVENTIONS §1 remark correct as
  written, three imprecisions). Tests: `checks/40_rescale.py`, all logs "exit 0", all pass, controls detected (§3.5).
- §4 (task C): Lemma 40.8, Theorem 40.9 (i)/(ii)/(iii), table of the eight established objects. R35 used as of its 15:40
  save point (provisional; its file was touched at 18:04 and 18:25 but its resume notes and verdict table still read
  15:40, with no reference to R38).
- §§5–7 (dependency table, names, supersessions; not proved; status); one re-read pass with fixes; grading check of
  Theorem 40.5(d) (a first buggy version's logs kept as `*_v1_bug.log`); introduction for outside readers in §0.
- **18:33 (clock) — FINISHED, handed back. Nothing of mine is running.** Rule note: two probe runs of the klrw interface
  (`40_parts/try1.py` in the scratchpad, a few seconds each, before 18:17) were run with `timeout` but not under the
  watchdog.
- To resume (if anything is to be added): the file is complete; candidates for further work are listed in §6.

---

# Mathematical content (readers outside the project: start here)

> **[after R40] Status after refereeing.** This file was refereed in `R40_referee.md` (2026-12-03; one pass by a separate
> agent of the project — nobody outside the project has checked anything). Verdict: **Theorem 40.1 is a theorem** for
> every minuscule pair, over every field of characteristic 0, at every parameter point at which all `r_c`, both `t_{cc′}`
> of every edge and the two `u` of the red colours are non-zero, modulo the literature listed after the statement
> (§2.1) and in §2.6; the new steps of this file (Lemmas 40.2, 40.3, Theorem 40.5, Cor. 40.6) are correct; nothing in the
> statement is stronger than its proof. One phrase in Theorem 40.5(c) was false and is corrected there (nothing
> downstream is affected); the other repairs concern provenance, citations and wording (REVISION NOTES at the end).
> *Reading guide:* §0 (what the file is); **§0′ (setting and notation, self-contained, with the smallest example)**;
> **§2.1 (Theorem 40.1 as the referee would sign it, and what it rests on)**; §§1–2 (the technical setting and the
> proofs); §3 (the rescaling isomorphism between parameter points); §4 (how explicit the resolution is); §5 (dependency
> table); §7′ (what the referee confirmed independently).

## 0. What this file is

A consolidation of fronts 21–38: one statement of what is proved about the minimal projective resolution of the cup
module, with exact hypotheses and status, the proofs of the connecting lemmas that were missing (§2: "a linear minimal
resolution of a simple module is the Koszul complex at its vertex", with no hypothesis on `dim B_1`; §3: the rescaling
isomorphism between all points with non-zero parameters, for every simply-laced finite type and every set of red labels),
a referee report on 36 §6′ (§3.1), the explicit form of the resolution as far as it is established (§4), and a dependency
table (§5). Nothing in another file was edited.

*Context, for a reader outside the project.* For a simply-laced `g` and a minuscule fundamental weight `ω`, the
Khovanov–Lauda–Rouquier–Webster (KLRW, "tensor product") algebra `A` with two red strands labelled `ω` and `ω* = −w_0ω` and
black strands of total weight `ω + ω*` categorifies the zero weight space of `U⁻ ⊗ V(ω) ⊗ V(ω*)`. It has a distinguished
finite-dimensional simple module `L`, the *cup* (Webster's `L_co`), which categorifies the invariant vector of
`V(ω) ⊗ V(ω*)` and plays the role of the unknot/cup in link homology; geometrically it corresponds to `G/P_ω` (for
instance `Ext^*(L, L)` has the Betti numbers of `G/P_ω` in all seven stored cases and in `D_6 ω_1` [computed, 28, R36]). The project's algebra carries deformation parameters `r, t, u`; at non-zero values it is
Webster's algebra (§3). The question is: what is the minimal projective resolution of `L`, as explicitly as possible?

*Results in brief.* (1) **Theorem 40.1**: for every minuscule pair, over any field of characteristic 0 and at any
non-zero parameters [after R40: precisely — every field of characteristic 0, algebraic closure not needed, and every
point at which all `r_c`, both `t_{cc′}` of every edge and `u_k`, `u_{k*}` of the two red colours are non-zero; §0′, §2.1],
the minimal resolution of `L` is the Koszul complex at the cover vertex [after R40: the *cover* `c` is the type whose
indecomposable projective has `L` as its head, §0′] of the basic algebra `B` of
`A` (in the self-dual normalisation of the indecomposable projectives, which are indexed by Lusztig's canonical basis),
with `R` the kernel of the multiplication `B_1 ⊗ B_1 → B_2`; it has length `2N = 2 dim G/P_ω`, begins and ends at the
cover, and its multiplicities are the canonical-basis coefficients of the invariant vector. Unconditional modulo the
literature (Webster's papers and the canonical-basis literature, §2.6); the former hypotheses "(F4) connected quiver" and
"(F5) `[q¹]C′ ≤ 1`" are not needed. (2) **Theorem 40.5**: an explicit graded isomorphism `A_1 → A_p` for every point
with unit parameters, for every simply-laced finite type and every set of red labels, over any commutative ring; it
transports every resolution computed at parameters 1 to every non-zero point with explicit monomial scalars, and it
~~makes the stored Laurent complexes resolutions over the Laurent ring itself (Cor. 40.7)~~ **[after R40, E4 — misattribution
corrected]** makes the transported `D_6 ω_1` complex a resolution over every commutative `ℚ`-algebra with unit parameters,
`ℚ[params^{±1}]` included (Cor. 40.7(b)). *Separately, and not by Theorem 40.5:* the seven stored Laurent complexes of 26
are exact in positive degrees over `ℚ[params^{±1}]` itself — the Laurent ring over `ℚ`, **not over `ℤ`** — by 26
Cor. 26.16 at every prime of that ring together with Lemma 40.7′ (Cor. 40.7(c)); this is conditional exactly as 26.16 is:
on the literature behind Theorem 40.1, on R26b's checks of the static facts of exactly these seven files, and on the
correctness of klrw's products. (3) **§4**: what of the
resolution is explicit for every minuscule pair (terms; whole types; leading states; push–pull bases of the arrow spaces
between whole types; the relations at whole triples), what needs finite checks (all types whole; 35's multiplicity-free
source states; (HI)), and what is only observed (`λ = 1`, Rule SHORT, the shape rule).

**Tags.** `[proved here]` — complete proof in this file; `[proved in NN, refereed RNN]` — written in `NN_*.md`, checked
by the referee report `RNN_referee.md` (one pass by a separate agent inside the project; nobody outside has checked
anything); `[lit]` — a statement of the literature, with the source and who read it; `[computed]` — an exact finite
computation, with script and log; *conjecture* / *computed rule* — observed, not proved. "Modulo literature" means: the
proof is complete given the cited statements.

## 0′. Setting and notation for the statement (self-contained) [after R40]

This section defines everything Theorem 40.1 (§2.1) uses. Each convention is the one fixed in the write-up cited; where
two write-ups of the project differ, this is said at the end (0′.9) together with the choice made here. §1 repeats the
setting in the generality the proofs need (any number of red strands, the base ring `ℤ[r, t, u]`). *Abbreviations:*
**KIHRT** = Webster, *Knot invariants and higher representation theory*, arXiv:1309.3796 v3; **WebCB** = Webster,
*Canonical bases and higher representation theory*, arXiv:1209.0051 v5 (Compositio Math. 151 (2015)); the other sources
are listed in §2.6. Numbers like "30 Thm 30.1" refer to the project's write-ups `NN_*.md` in this folder.

**0′.1 Lie data.** `g` is simple of type A, D or E; its Dynkin diagram `Γ` is a tree whose nodes are called *colours*;
`α_c`, `ω_c` are the simple roots and fundamental weights, `W` the Weyl group, `w_0` its longest element,
`ht(Σ_c m_cα_c) := Σ_c m_c`. A fundamental weight `ω = ω_k` is *minuscule* if the weights of `V(ω)` form one `W`-orbit;
the minuscule pairs are: `sl_n` with any `ω_i`; `D_n` with `ω_1, ω_{n−1}, ω_n`; `E_6` with `ω_1, ω_6`; `E_7` with `ω_7`.
`ω* := −w_0ω = ω_{k*}` (again minuscule) and `N := ht(ω − w_0ω) = 2⟨ρ^∨, ω⟩ = dim G/P_ω` (§1.3; 30 Cor. 30.10).

**0′.2 The algebra `A`.** Fix a field `κ` of characteristic 0. A *state* is a left-to-right sequence of two red strands
`W_L` (colour `k`, label `ω`) and `W_R` (colour `k*`, label `ω*`), with `W_L` left of `W_R`, and `N` black strands whose
colours form the multiset `ν` with `Σ_c ν(c)α_c = ω + ω*`. `A` is the `κ`-algebra generated by the idempotents `e(s)`,
the dots `x_{j,s}` (on the black strand at position `j` of `s`) and the crossings `ψ_{i,s}: s → s_is` (positions `i, i+1`,
not both red), with the relations of `CONVENTIONS.md` §3 (= 01 Def. A.1/A.1′) at a point of the parameters: `r_c` (one per
colour; a dot moving through a crossing of two strands of colour `c` costs `r_c`), `t_{cc′}` (one per *ordered* pair of
adjacent colours; the bigon of colours `c, c′` is `t_{cc′}x_c + t_{c′c}x_{c′}`), and `u_k`, `u_{k*}` (the bigon of a black
strand of colour `k` with a red strand of colour `k` is `u_k` times its dot); the braid relation holds up to the defects
`r_ct_{cc′}` on `(c, c′, c)` and `r_ku_k` on `(k, W, k)`. **Products: `a·b` means first `a`, then `b`.** Theorem 40.1
assumes that **all `r_c`, both `t_{cc′}` and `t_{c′c}` of every edge, and `u_k`, `u_{k*}` are non-zero** (a `u_c` of another
colour occurs in no relation). At such a point `A` is isomorphic, by an explicit rescaling of the generators that fixes
every `e(s)` (Theorem 40.5), to the algebra with all parameters `1`, and hence to Webster's KLRW algebra
`T̃^{(ω,ω*)}_{ω+ω*}` (KIHRT Def. 4.5, 4.7) for some admissible choice of its polynomials `Q` (21 Remark 1.2, 24 §1.1; by
Theorem 40.5 the sign conventions of `T̃` do not matter, R40 §3.1). `A` has a basis of diagrams (one reduced word for each
colour-preserving bijection of strands, times dot monomials; 01 Thm A.5, KIHRT Prop. 4.16), so every `e(s)A_de(t)` is
finite-dimensional. **Grading** (the `q`-grading; 24 §1.1 = Webster's grading for minuscule red labels): dot `2`; crossing
of two strands of one colour `−2`; of adjacent colours `1`; of a black strand of colour `k` with a red strand of colour `k`
`1`; every other crossing `0`.

**0′.3 Graded modules and projectives.** Modules are left graded `A`-modules. `M⟨h⟩_d := M_{d−h}` (so `Ae(s)⟨h⟩` has its
generator in degree `h`); `Hom(M, M′)_d` = homogeneous maps raising degrees by `d`, `dim_q Hom(M, M′) := Σ_d dim
Hom(M, M′)_d q^d`; for degree-0 idempotents `g, g′`, `Hom(Ag, Ag′)_d ≅ (gAg′)_d`, a map being right multiplication by an
element. A *graded projective* is a direct summand of a finite sum of modules `Ae(s)⟨h⟩`; graded Krull–Schmidt holds.
`K_0(A)` is the split Grothendieck group of graded projectives, a free `ℤ[q^{±1}]`-module on the indecomposables up to
shift, with **`[P⟨h⟩] = q^h[P]`** (30 §1.2).

**0′.4 Duality.** `⋆` is the diagram flip (reflection of diagrams in a horizontal line): the anti-automorphism of `A` that
fixes every `e(s)` and every dot and sends `ψ_{i,s}: s → s_is` to `ψ_{i,s_is}: s_is → s`; it preserves the grading (24 §3.1,
§1.4 below; reading the relations of `CONVENTIONS.md` §3 upside down exchanges the two same-colour dot rules and leaves the
bigons and braid relations unchanged, so no sign is needed — KIHRT's flip carries a sign on same-label crossings, 30
§1.1). For a finite-dimensional graded module, `M^⊛ := Hom_κ(M, κ)` with `(M^⊛)_d = Hom_κ(M_{−d}, κ)` and `A` acting
through `⋆`. **For a graded projective `P`, `P^⊛ := Hom_A(P, A)`** (graded Homs, a right module) **made a left module
through `⋆`** (30 Prop. 30.3(iii); WebCB Lemma 1.3); thus `(Ag)^⊛ ≅ A⋆(g)`, `Ae(s)^⊛ ≅ Ae(s)`, `(P⟨h⟩)^⊛ ≅ P^⊛⟨−h⟩`. `P` is
*self-dual* if `P ≅ P^⊛`; every indecomposable graded projective has exactly one self-dual shift (30 Thm 30.1(d′), from
WebCB Prop. 5.16, Thm 5.17).

**0′.5 The cup.** A *cup state* is `s_c := W_L w W_R` with `w` a reduced word of the minimal-length representative of `w_0`
in `W/W_ω` (`W_ω` the stabiliser of `ω`), read as a sequence of colours (equivalently, a linear extension of the minuscule
heap). **The cup `L`** is the unique (up to isomorphism and shift) simple graded `A`-module annihilated by every `e(s)`
whose state has a black strand left of `W_L` or right of `W_R` (24 Prop. 24.1, from KIHRT Lemma 7.3; it is Webster's
`L_co`). It is finite-dimensional, `e(s_c)L` is one-dimensional (R29 §3.1; 30 Cor. 30.10(a)), and **`L` is graded so that
`e(s_c)L` sits in degree 0** (27 §5.1′, 30 Cor. 30.10).

**0′.6 The quantum-group side** (30 §§1.2–1.4, 27 §5.1′). `v` is an indeterminate, `U_v(g)` Lusztig's quantum group with
coproduct `Δ(E_i) = E_i ⊗ 1 + K̃_i ⊗ E_i`, `Δ(F_i) = F_i ⊗ K̃_{−i} + 1 ⊗ F_i` (Lusztig 3.1.4), `f ≅ U_v^−(g)` Lusztig's algebra
with its canonical basis `B(∞)`, `V(λ)` the irreducible module of highest weight `λ`. For minuscule `ω` every weight space
of `V(ω)` is a line; **`v_λ` (`λ ∈ Wω`) is the canonical basis vector of weight `λ`**: `v_ω` is the highest weight vector
and every `E_i`, `F_i` acts by a 0/1 matrix in this basis (the canonical basis `B(ω)` of `V(ω)`, which here is also the
dual canonical basis; 30 §1.3, R27 §1.3). Likewise `v′_μ` (`μ ∈ Wω* = −Wω`) in `V(ω*)`; `v′_{ω*}` is its highest weight
vector. **`𝕍 := f ⊗ V(ω) ⊗ V(ω*)`**, with `F_i` acting on `f` by left multiplication and on `𝕍` through the iterated
coproduct (`K̃` never acts on the `f` factor); `y ⊗ w` has weight `−|y| + wt(w)`; `𝕍_0` is the weight-zero space. Its
*standard basis* is `S := (B(∞) ⊗ B(ω) ⊗ B(ω*)) ∩ 𝕍_0` (pure tensors; finite), `ℒ := ℤ[v^{−1}]·S`, `𝕍^ℤ_0 := ℤ[v^{±1}]·S`.
* *Monomials of states.* For a state `s`, `m^{full}_s` is obtained from `1 ∈ f` by reading `s` from left to right: a black
  letter `i` applies `F_i` to the vector built so far, `W_L` tensors `v_ω` on the right, `W_R` tensors `v′_{ω*}` on the right;
  `m_s` is the same with divided powers `F_i^{(a)}` on maximal runs `i^a`, so `m^{full}_s = Π_{runs}[a]!·m_s`.
* *The class map* (30 Thm 30.1(b)): the unique `ℤ[q^{±1}]`-linear isomorphism `κ: K_0(A) → 𝕍^ℤ_0` with **`q ↦ v^{−1}`**
  and `κ[Ae(s)] = m^{full}_s` for every state `s`. (As in 30, the letter `κ` also denotes the field; context decides.)
  `q = v^{−1}` because Webster's grading variable `q_W` is Lusztig's `v` while the project's shift raises degrees (30 §1.2,
  R27 §1.1).
* *The bar involution* (30 Def. 30.0): `Ψ: 𝕍_0 → 𝕍_0` is the unique additive map with `Ψ(ax) = ā·Ψ(x)` for `a ∈ ℚ(v)`
  (`v̄ = v^{−1}`) and `Ψ(m_s) = m_s` for every state `s` (existence and uniqueness: 30 Lemma 30.5; it equals Lusztig's
  `Θ ∘ (‾ ⊗ Ψ_{V(ω)⊗V(ω*)})`, `Θ` the quasi-R-matrix — Lusztig 27.3.1, as restated by Fang–He and Bao–Wang; 30 §1.4).
* *Lusztig's canonical basis* (30 Def. 30.0; Lusztig 27.3.2; existence and uniqueness: Bao–Wang Thm 2.9, 30 Thm 30.1(a)):
  **`𝔹_0 := {b ∈ 𝕍_0 : Ψ(b) = b and b − e ∈ v^{−1}ℒ for some e ∈ S}`**; `e` is the *leading term* of `b`, and `b ↦ e` is a
  bijection `𝔹_0 → S` (30 Cor. 30.11(a)). [30 writes `B_0` for `𝔹_0`; here `B_0` is the degree-0 part of `B`, 0′.8.]
* *The invariant vector* (30 Lemma 30.9, 27 §5.1′): `x := Σ_{λ ∈ Wω} (−v)^{ht(ω − λ)} 1 ⊗ v_λ ⊗ v′_{−λ}`, the vector of
  `1 ⊗ (V(ω) ⊗ V(ω*))_0` killed by every `E_i`, normalised by `1` at `1 ⊗ v_ω ⊗ v′_{−ω}`; it is `Ψ`-invariant (30 Lemma
  30.9), and with `q = v^{−1}`, `(−q)^N x = Σ_λ (−q)^{ht(λ − w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}`, which is `κ[L]` (27 Thm 27.1(I)(b)).
  The signs depend on the normalisation of `v_λ`, `v′_{−λ}` fixed above.

**0′.7 The self-dual projectives and the cover.** For `b ∈ 𝔹_0`, **`P_b`** (written `P′_b` in §§1–5) denotes the
indecomposable graded projective with `κ[P_b] = b`; Theorem 40.1(1) says that it exists, is unique and self-dual. **The
cover** `c ∈ 𝔹_0` is the element with leading term `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; Theorem 40.1(2) says that `L` is the head of
`P_c`.

**0′.8 The basic algebra and the Koszul complex at a vertex** (26 §7.1 (F6), 21 Lemma 4.4; §1.5, Lemma 40.2 below). Choose
degree-0 idempotents `g_b` and integers `o_b` with `P_b ≅ Ag_b⟨o_b⟩`. **`B := End_A(⊕_b P_b)^{op}`** `= ⊕_{b,b′} B(b, b′)`,
`B_d(b, b′) := Hom(P_b, P_{b′})_d = (g_bAg_{b′})_{d+o_b−o_{b′}}`, with the product of `A` (first, then); `e_b ∈ B_0(b, b)` is
the identity of `P_b`. Put **`V := B_1`**, a `B_0`-bimodule with `e_bVe_{b′} = B_1(b, b′)` (the degree-1 maps `P_b → P_{b′}`;
**any dimension**); all tensor products are over `B_0`; `V^{⊗h}` is the space of paths of length `h` (the first factor at
the left end); `μ: V ⊗ V → B_2` is the product and **`R := ker μ`**. The **Koszul spaces at the vertex `c`** are
`K_0 := κe_c`, `K_1 := Ve_c`, `K_h := (V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)})` for `h ≥ 2` — equivalently
`K_h = ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j}e_c` (Lemma 40.2(b)) — spaces of paths ending at `c`; `e_bK_h` are those starting at
`b`. **The Koszul complex of `B` at `c`:** `𝒦_h := ⊕_b P_b⟨h⟩ ⊗_κ e_bK_h` with `d(y ⊗ a ⊗ k) := ya ⊗ k` for `a ∈ e_bVe_{b′}`,
`k ∈ e_{b′}K_{h−1}` (right multiplication by `a`, a map `P_b⟨h⟩ → P_{b′}⟨h−1⟩`: "peel off the first letter"), augmented by
`𝒦_0 = P_c → L`; `d² = 0` because the first two letters of an element of `K_h` lie in `R`. `R` is the kernel of the
multiplication of `B` itself: no quadratic dual is involved, and `B` is not assumed quadratic, generated in degree 1 or
Koszul.

**0′.9 Where the project's write-ups differ, and what is used here.** (i) *Projectives:* 26 and 27 §5.1′ use the
"balanced" normalisation `P′_s = Ag_s⟨N_s⟩` of whole states; 30 the self-dual one; they agree for every family of 26 (§2.4).
25 Cor. 25.7 and 27 §2 state linearity in Webster's geometric positive normalisation (24 Thm 24.2), which may differ from
the self-dual one by a constant on each connected component of the arrow quiver (24 Lemma 24.3, 30 Cor. 30.8(c)) —
Theorem 40.1 uses the **self-dual** one. (ii) *The cup:* 25 §2.6 placed `L` in degree 0 of Webster's geometric positive
normalisation; 27 §5.1′ and 30 Cor. 30.10 grade it by `e(s_c)L` in degree 0; that the two agree is known only given (F4)
(computed in the seven cases of 26) or given further geometric input (30 Cor. 30.10(a)) — Theorem 40.1 uses **`e(s_c)L` in
degree 0**. (iii) *Shifts and `q`:* Webster's `M(1)` lowers degrees and
`[M(1)] = q_W[M]`; the project's `⟨1⟩` raises them, `[P⟨1⟩] = q[P]`, so `P⟨h⟩ = P(−h)` and `q = q_W^{−1} = v^{−1}` (30 §1.2,
§1.5) — used here: **`⟨·⟩` and `q = v^{−1}`**. (iv) *Sides:* KIHRT uses right modules, the project left modules; KIHRT's
statements are transported by `⋆` (30 §1.1, §1.5). (v) *The `f` factor:* KIHRT builds it by right multiplication, 27 and
30 by left multiplication; the two models are intertwined by the word-reversing anti-automorphism of `f`, and nothing
depends on the choice (27 §5.1′, 30 §1.5) — used here: **left multiplication**. (vi) *Names:* 30 writes `B_0` for the
canonical basis `𝔹_0`; 21 writes the Koszul complex as `B ⊗ (B^!)^*e_c` (the same when `B` is quadratic, which is not
known); §1.5 below and 21 Lemma 4.4 set `K_0 := B_0`, 26 §7.1 and 0′.8 `K_0 := κe_c` — only `K_0e_c = κe_c` is ever used.

**0′.10 Illustration: `sl_2`, `ω = ω_1`** [illustration, not used anywhere; the complex is 02 §9 and 21 Props 2.1–2.2 with
`n = 1`; checked against Theorem 40.1 by hand for this revision]. One colour `1`; `ω = ω* = ω_1`, `ν = {1}` (`α_1 = 2ω_1`),
`N = 1 = dim ℙ¹`. Three states, `s_1 = 1W_LW_R`, `s_c = W_L1W_R` (the cup state), `s_3 = W_LW_R1`; generators: the dot `x`
on the black strand and the crossings `ψ_1: s_1 ⇄ s_c`, `ψ_2: s_c ⇄ s_3` (one in each direction, degree 1). Relations:
every bigon equals `u_1x` (a black strand of colour 1 with a red strand of colour 1, in either order), dots slide through
every crossing, and there is no braid relation (each triple contains both red strands). So `e(s)Ae(t) = κ[x]·ψ_{st}` with
`ψ_{st}` the crossing word from `s` to `t` (02 Lemma 2.6; 21 Prop. 2.1), of degree the number of red strands passed.
* *Types.* `End(Ae(s)) = κ[x]`, so each `Ae(s)` is indecomposable; `Ae(s)^⊛ ≅ Ae(s)`; no two are isomorphic up to shift
  (maps between different states have degree `≥ 1`). With `v_± := v_{±ω}`, `v′_± := v′_{±ω}`:
  `m_{s_1} = F_1 ⊗ v_+ ⊗ v′_+`, `m_{s_c} = 1 ⊗ v_− ⊗ v′_+ + v^{−1}F_1 ⊗ v_+ ⊗ v′_+`,
  `m_{s_3} = 1 ⊗ v_+ ⊗ v′_− + v^{−1}·1 ⊗ v_− ⊗ v′_+ + v^{−2}F_1 ⊗ v_+ ⊗ v′_+`. Each is `Ψ`-invariant (as every `m_s`) and a pure
  tensor modulo `v^{−1}ℒ`, so `𝔹_0 = {m_{s_1}, m_{s_c}, m_{s_3}}` (`dim 𝕍_0 = 3`), `P_b = Ae(s)` for the three states, and
  the cover is `c = m_{s_c}` (leading term `1 ⊗ v_{w_0ω} ⊗ v′_{ω*} = 1 ⊗ v_− ⊗ v′_+`). `L = κ` at `s_c`, in degree 0.
* *Multiplicities (clause 3).* `(−q)^N x = 1 ⊗ v_− ⊗ v′_+ − q·1 ⊗ v_+ ⊗ v′_− = −q·m_{s_1} + (1 + q²)·m_{s_c} − q·m_{s_3}`
  (`q = v^{−1}`), so `m_c(0) = m_c(2) = 1`, `m_{s_1}(1) = m_{s_3}(1) = 1`, all others 0: length `2 = 2N`, `P_0 = P_c`,
  `P_2 = P_c⟨2⟩`, palindromic.
* *Koszul form (clause 4).* `B = A`; `V = B_1` has the basis `a_{1c} = e(s_1)ψ_1`, `a_{c1} = e(s_c)ψ_1`, `a_{c3} = e(s_c)ψ_2`,
  `a_{3c} = e(s_3)ψ_2`. The products of paths of length 2 are `a_{1c}a_{c1} = u_1x e(s_1)`, `a_{c1}a_{1c} = a_{c3}a_{3c} =
  u_1x e(s_c)`, `a_{3c}a_{c3} = u_1x e(s_3)`, `a_{1c}a_{c3} = ψ_1ψ_2`, `a_{3c}a_{c1} = ψ_2ψ_1`, all non-zero, so
  `R = κ·(a_{c1} ⊗ a_{1c} − a_{c3} ⊗ a_{3c})`. Hence `K_0 = κe_c`, `K_1 = κa_{1c} ⊕ κa_{3c}`, `K_2 = R` (at `c`), `K_3 = 0`
  (`V ⊗ K_2` consists of paths starting at `s_1` or `s_3`, `R ⊗ V` of paths starting at `s_c`): `dim e_bK_h = m_b(h)`. The
  Koszul complex is
      `0 → Ae(s_c)⟨2⟩ —d_2→ Ae(s_1)⟨1⟩ ⊕ Ae(s_3)⟨1⟩ —d_1→ Ae(s_c) → L → 0`,  `d_2(y) = (yψ_1, −yψ_2)`,  `d_1(y_1, y_3) = y_1ψ_1 + y_3ψ_2`;
  `d_1d_2(y) = y(u_1x − u_1x) = 0`. It is exact: `d_2` is injective and the image of `d_1` is the kernel of `Ae(s_c) → L`
  (read off the basis), and the graded Euler characteristic is `(1 + 2q) − 2q(1 + q + q²) + q²(1 + 2q)` over `1 − q²`,
  i.e. `1 = dim_q L` (`dim_q Ae(s_c) = (1 + 2q)/(1 − q²)`, `dim_q Ae(s_1) = dim_q Ae(s_3) = (1 + q + q²)/(1 − q²)`). 02 §9
  obtained the same complex from the I-brane, with `d_2 = (−ψ_1, +ψ_2)` (isomorphic: change the sign of the last term), and
  02 Thm 8.1 proved it a resolution of `L`; by 21 Prop. 2.2 (`n = 1`), `Ext^*(L, L)` has the graded dimension of
  `H^*(ℙ¹)`.

## 1. Setting and notation

*[after R40] The technical setting used by the proofs (any number of red strands, the base ring `R = ℤ[r, t, u]`, points
over rings). For reading the statement of Theorem 40.1, §0′ suffices; where the two overlap they agree.*

**1.1 The algebra.** `Γ` is a simply-laced Dynkin diagram of finite type (a tree; its nodes are the *colours*). There are
red strands `W_1, …, W_n` (never crossing each other, no dots) with colours `k_1, …, k_n ∈ Γ`, and a multiset `ν` of black
colours. `A = A_R` is the algebra of 01 Def. A.1/A.1′ (= `CONVENTIONS.md` §§2–3) over `R = ℤ[r_c, t_{cc′}, u_c]`: generators
the idempotents `e(s)` of the *states* `s` (sequences of the black colours of `ν` and the red strands, reds in their fixed
order), dots `x_{p,s}`, crossings `ψ_{i,s}: s → s_is`; relations (A0)–(A6) — far commutation, dots sliding, the dot rule
`x_iψ_i − ψ_ix_{i+1} = r_c = ψ_ix_i − x_{i+1}ψ_i` on two strands of colour `c`, the bigon `ψ_iψ_i = Q_{s_is_{i+1}}(x_i,x_{i+1})`
(`0`; `t_{cc′}x_i + t_{c′c}x_{i+1}` for adjacent colours; `1` for distinct non-adjacent; `u_kx` for black `k` next to red of
colour `k`; `1` for black `c` next to red of colour `k ≠ c`), and the braid relation with defect `r_ct_{cc′}` on
`(c, c′, c)`, `c ∼ c′`, and `r_ku_k` on `(k, W, k)`, `W` red of colour `k`, exact otherwise. **Products `a·b` mean "first
`a`, then `b`".** For a commutative ring `S` and a *point* `p` (a value in `S` for every parameter), `A_p := A ⊗_R S`; `A_1`
is the point with all parameters `1`. A point is *non-zero* (over a field) or a *unit point* (over a ring) if all
parameters are non-zero, resp. units. The basis theorem (01 Thm A.5 [proved in 01, refereed R01]; KIHRT Prop. 4.16 [lit]):
`A` is free over `R` on diagrams (a reduced word for each colour-preserving bijection of strands, times dot monomials), so
`A_p` is free over `S` with the same basis and every graded piece `e(s)(A_p)_d e(t)` is finite free.

**1.2 Grading.** `A_p` is graded by the *`q`-grading*: dot `2`, crossing of two strands of one colour `−2`, of adjacent
colours `1`, of black `k` with red of colour `k` `1`, every other crossing `0` (= Webster's KLRW grading for minuscule red
labels, 24 §1.1). The multigrading of `CONVENTIONS.md` §4 exists over `R` and over its Laurent localisation only
(Theorem 40.5(d)).

**1.3 The cup.** `ω = ω_k` minuscule, `ω* = −w_0ω = ω_{k*}`; two red strands `W_L` (colour `k`) left of `W_R` (colour `k*`);
`ν` with `Σ_c ν(c)α_c = ω + ω*`; `N := |ν| = 2⟨ρ^∨, ω⟩ = dim G/P_ω`. `Γ_+` (`Γ_−`) is the two-sided ideal generated by the
`e(s)` with a black strand left of `W_L` (right of `W_R`). A *cup state* is `s_c = W_L w W_R` with `w` [after R40: a reduced
word of the minimal coset representative of `w_0` in `W/W_ω`, read as colours — equivalently] a linear extension of
the minuscule heap ~~(a reduced word of the minimal coset representative of `w_0` in `W/W_ω`, read as colours)~~. **The cup
`L`** is the unique (up to isomorphism and shift) simple graded `A_p`-module killed by `Γ_+ + Γ_−` (24 Prop. 24.1 [proved in
24, refereed R24]; it is KIHRT's `L_co`, KIHRT Lemma 7.3 [lit]), graded so that `e(s_c)L` sits in degree 0.

**1.4 Modules.** All modules are left graded modules; `M⟨h⟩` has its generator in degree `h` (`M⟨h⟩_d = M_{d−h}`);
`Hom(M, M′)_d` = homogeneous maps raising degree by `d`. For idempotents `g, g′` of degree 0,
`Hom_A(Ag⟨o⟩, Ag′⟨o′⟩)_d ≅ (gAg′)_{d+o−o′}`, `φ ↦ φ(g)`, and the map is right multiplication by that element; composition
"first `φ`, then `φ′`" corresponds to the product in `A` in the same order. `D = Hom_κ(−, κ)`; `⋆` is the diagram flip
(an anti-automorphism of `A_p` fixing every `e(s)`; 24 §3.1); `M^⊛ := D(M)` with `A` acting through `⋆` [after R40: this is
the duality of *finite-dimensional* modules]. **[after R40, repair 6]** For a finitely generated graded *projective* `P`,
`P^⊛ := Hom_A(P, A)` (graded Homs, a right module) made a left module through `⋆` (30 Prop. 30.3(iii); WebCB Lemma 1.3);
so `(Ag⟨o⟩)^⊛ ≅ A⋆(g)⟨−o⟩`. "Self-dual" for a projective (§1.5, Theorem 40.1(1)) refers to this duality; for the cup
(Theorem 40.1(2): `L^⊛ ≅ L`) to `D(−)` with `⋆`. (R40 §2, precision point (i).)

**1.5 Types and the basic algebra.** A *type* is an isomorphism class of indecomposable graded projective modules up to
shift. By 30 Thm 30.1(d′) [proved in 30, refereed R30, R30b] each type has exactly one `⊛`-self-dual member; call it
`P′_b`. By 30 Thm 30.1(b),(c) the types are in bijection with Lusztig's canonical basis `𝔹_0` of the weight-zero space
`𝕍_0` of `𝕍 = U⁻ ⊗ V(ω) ⊗ V(ω*)` (30's `f ⊗ V(ω) ⊗ V(ω*)`; `q = v^{−1}`, 30 §1.2), by `b = κ[P′_b]` (`κ: K_0(A) → 𝕍_0`
is 30's map, not the field). The *cover* `c ∈ 𝔹_0`
is the element with leading pure tensor `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (30, remark after Cor. 30.10 [after R40: that remark was
written into 30 by the R29 fixer on 2026-12-01, after R30 and R30b, from R29's argument (R29 §§3.1–3.3, table V12); it was
re-checked in R40 §2, not by R30/R30b]). Choose degree-0
idempotents `g_b` and offsets `o_b` with `P′_b ≅ Ag_b⟨o_b⟩`, `g := Σ_b g_b`, and put
    `B := End_A(⊕_b P′_b)^{op}`,  concretely  `B = ⊕_{b,b′} B(b, b′)`, `B_d(b, b′) := Hom(P′_b, P′_{b′})_d = (g_bAg_{b′})_{d+o_b−o_{b′}}`,
with the product of `A` (so `B ≅ gAg`, regraded). `e_b := g_b ∈ B_0(b,b)`. **`V := B_1`**, a `B_0`-bimodule with
`e_bVe_{b′} = B_1(b, b′)`, of dimension `[q¹]C′_{bb′}` where `C′_{bb′}(q) := dim_q Hom(P′_b, P′_{b′})` — **any dimension**. All
tensor products below are over `B_0`; `V^{⊗h}` is the space of paths of length `h` (the first factor starts at the left
end). `μ: V ⊗ V → B_2` is the product and **`R := ker μ`**. The **Koszul spaces** are
    `K_0 := B_0`, `K_1 := V`, `K_h := ⋂_{i+j=h−2} V^{⊗i} ⊗ R ⊗ V^{⊗j} ⊆ V^{⊗h}`, and `K_h(b) := e_bK_he_c`.
(Neither quadraticity nor generation in degree 1 of `B` is assumed anywhere; `R` is the kernel of the multiplication.)
[after R40, E8: only `K_he_c` is used; in particular `K_0e_c = κe_c`, which is what Theorem 40.1(4) and §0′.8 write as
"`K_0 = κe_c`".]

## 2. The abstract main theorem (task A)

### 2.1 Statement

*[after R40] The statement below is the wording the referee would sign (R40 §7), with notation from §0′; it has the same
content as the detailed form further down (clauses 1–7), nothing added. Provenance is given after it, not inside it.*

**Theorem 40.1 (the minimal resolution of the cup).** Let `g` be simple of type A, D or E and `ω` a minuscule
fundamental weight — that is, `(g, ω)` is one of `(sl_n, ω_i)` for any `i`, `(D_n, ω_1)`, `(D_n, ω_{n−1})`, `(D_n, ω_n)`,
`(E_6, ω_1)`, `(E_6, ω_6)`, `(E_7, ω_7)` — let `ω* = −w_0ω` and `N = dim G/P_ω = 2⟨ρ^∨, ω⟩`. Let `κ` be any field of
characteristic 0 (algebraic closure is not needed) and `A` the KLRW algebra over `κ` with red strands labelled `ω` (left)
and `ω*` (right) and black strands of total weight `ω + ω*`, with the relations of §0′.2 at parameter values such that
**every `r_c`, both `t_{cc′}` and `t_{c′c}` of every edge `c — c′`, and `u_k`, `u_{k*}` (the two red colours) are non-zero**,
graded by the `q`-grading. Let `L` be the unique simple graded `A`-module annihilated by every `e(s)` whose state has a
black strand outside the red strands, graded so that `e(s_c)L` is in degree 0 for a cup state `s_c` (§0′.5). Let
`𝕍 = U_v^−(g) ⊗ V(ω) ⊗ V(ω*)`, `𝔹_0` Lusztig's canonical basis of its weight-zero space `𝕍_0`, and `κ: K_0(A) → 𝕍_0`,
`[Ae(s)] ↦ m^{full}_s`, with `q = v^{−1}` (§0′.6).
1. For every `b ∈ 𝔹_0` there is an indecomposable graded projective `P_b`, unique up to isomorphism, with `κ[P_b] = b`;
   `P_b` is self-dual (§0′.4), and every indecomposable graded projective is `P_b⟨k⟩` for a unique pair `(b, k)`.
   `Hom(P_b, P_{b′})` vanishes in negative degrees and is `δ_{bb′}κ` in degree 0. Hence `B := End_A(⊕_b P_b)^{op}` is
   non-negatively graded with `B_0 = ∏_b κe_b`, and graded `A`-modules are equivalent to graded `B`-modules.
2. `L` is self-dual and is the head of `P_c` in degree 0, where `c ∈ 𝔹_0` is the element with leading term
   `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`.
3. The minimal graded projective resolution `P_• → L` has `P_h ≅ ⊕_b P_b⟨h⟩^{m_b(h)}` (it is linear), length `2N`,
   `P_0 = P_c`, `P_{2N} = P_c⟨2N⟩`, `m_b(h) = m_b(2N − h)`, and `Σ_h m_b(h)(−q)^h` is the coefficient of `b` in
   `Σ_{λ ∈ wt V(ω)} (−q)^{ht(λ − w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}`.
4. Let `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`, `K_0 = κe_c`, `K_1 = Ve_c`, `K_h = (V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)})` for
   `h ≥ 2`. Then `P_•` is isomorphic, as an augmented complex, to the Koszul complex `P_h = ⊕_b P_b⟨h⟩ ⊗ e_bK_h` with
   `d(y ⊗ a ⊗ k) = ya ⊗ k` (`a ∈ e_bVe_{b′}` acting by right multiplication; §0′.8); in particular `m_b(h) = dim e_bK_h`.
5. For two parameter points `p, p′` over `κ` as above, the isomorphism `A_p → A_{p′}` of Theorem 40.5 fixes every `e(s)`,
   preserves the grading and carries `L`, the `P_b`, `B` and `P_•` at `p` to those at `p′`.

No hypothesis on `dim B_1`, on quadraticity or on generation of `B` in degree 1 is made.

*What this rests on* (R40 §0 and §2; details: §2.6, dependency table §5.1). **Literature:** KIHRT (Defs 4.3–4.7,
Prop. 4.16, Lemmas 4.36, 4.37, Thm 4.38, Lemma 7.3, Props 6.21, 7.11, 8.3, Thm 8.11, §5); WebCB (Prop. 5.16, Thm 5.17,
Cor. 8.10, Thm 7.8, Lemma 8.9, Prop. 7.3, Prop. 1.10); Webster arXiv:1611.06541 (Lemma 2.34, `cor:pos-grading`, with base
change from `ℂ`); Webster arXiv:1409.4461 Thm 5.5; Brundan arXiv:2305.05122 (Lemmas 7.2, 11.1/11.2); Varagnolo–Vasserot
arXiv:0901.3992 Thm 4.5 (only for the indexing by `𝔹_0` in 1, the leading term of `c` in 2 and the multiplicity formula
in 3); Bao–Wang arXiv:1403.0039 Thm 2.9; Lusztig's *Introduction to quantum groups* through the restatements of Fang–He
(arXiv:2510.12154) and Bao–Wang. All were read in the arXiv TeX sources by agents of the project, **except** Lusztig's book
(read by nobody), the geometric input of Varagnolo–Vasserot (not checked), and one inclusion in KIHRT §5's
standard-filtration proposition, which KIHRT asserts without argument (flagged by 30's fixer; unresolved). Lusztig's bar
involution, as restated, enters clauses 2–4 (through 30 Cor. 30.10(a) and Lemma 30.9) even where the canonical basis does
not. **Earlier refereed results of the project:** 30 (refereed R30, R30b; the cover's leading term by R29, re-checked by
R40), 25 (R25), 24 (R24, R24b), 27 Thm 27.1(I)(b) (R27), and the identification of `A` at parameters 1 with Webster's `T̃`
(21 Remark 1.2, 24 §1.1; R21, R24). **New in this file:** Lemmas 40.2, 40.3, Theorem 40.5, Cor. 40.6 — checked by R40.
**Referee report:** `R40_referee.md` (verdict §0; clause by clause §2; this wording §7). All refereeing is internal to
the project: nobody outside it has checked anything.

**Theorem 40.1, detailed form** [after R40: the author's statement, kept; same content as the statement above, clause by
clause with provenance; tags corrected after R40]. *In the rest of this file, in `R40_referee.md` and in `STATUS.md`,
"Theorem 40.1(k)", `k = 1, …, 7`, refers to the clauses of this form.* Correspondence with the statement above: clause 1 →
1; 2 → 2; 3, 5, 6 → 3; 4 → 4; 7 → 5. *Hypotheses:* `g` simply-laced of finite type; `ω` minuscule,
`ω* = −w_0ω`, `N = dim G/P_ω`; `κ` a field of characteristic 0; `A = A_p` the project's algebra with two red strands
`(ω, ω*)` and black weight `ω + ω*` at a point `p` with every parameter `r_c, t_{cc′}, u_k` in `κ^×`; the `q`-grading;
`L` the cup of §1.3; `P′_b`, `B`, `V`, `R`, `K_h` as in §1.5. *Conclusions:*
1. **(types, positivity)** `{P′_b : b ∈ 𝔹_0}` is a complete irredundant set of indecomposable graded projectives up to
   shift; `B` is non-negatively graded, locally finite, `B_0 = ∏_b κe_b`; every `P′_b` is absolutely indecomposable.
   [proved in 30 (Thm 30.1(c),(d′), Cor. 30.8(a)), refereed R30, R30b; the indexing by `𝔹_0` (30.1(c)) uses in addition
   the literature of Prop. 30.7′, the rest (30.1(d′)) does not]
2. **(the cover)** `L` is the head of `P′_c` in degree 0, and `L^⊛ ≅ L`. [proved in 30 (Cor. 30.10(a) and the remark after
   it), ~~refereed R30, R30b~~ **[after R40, E1]** Cor. 30.10(a): refereed R30, R30b; the remark after it (the cover is the
   canonical basis element with leading term `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`): R29's argument (R29 §§3.1–3.3, table V12), written
   into 30 by the R29 fixer after R30b, re-derived in R40 §2 — not checked by R30, R30b]
3. **(linearity)** The minimal graded projective resolution `P_• → L` has `P_h ≅ ⊕_b P′_b⟨h⟩^{m_b(h)}`. [proved in 30
   (Cor. 30.10(b)), refereed R30b — from 25 Cor. 25.7 (CY) and 24 Prop. 24.19's argument; **no (F4)**]
4. **(Koszul form)** `P_•` is isomorphic, as an augmented complex, to the **Koszul complex of `B` at `c`**:
       `P^K_h = ⊕_b P′_b⟨h⟩ ⊗_κ K_h(b)`,  `d(x ⊗ k) = Σ_a x·a ⊗ (a^∨ ⌟ k)`,
   where `a` runs over a basis of `V` (each `a ∈ B_1(b, b′)` acts `P′_b⟨h⟩ → P′_{b′}⟨h−1⟩` by right multiplication) and
   `a^∨ ⌟` removes the first tensor factor against the dual basis; `P^K_0 = P′_c → L` the projection. Equivalently
   `K_0 = κe_c` [after R40: i.e. `K_0e_c = κe_c`; §1.5 defines `K_0 := B_0`], `K_1(b) = B_1(b, c)` and, for `h ≥ 2`, `K_he_c = (V ⊗ K_{h−1}e_c) ∩ (R ⊗ V^{⊗(h−2)})e_c`. In particular
   `m_b(h) = dim K_h(b)`. [**proved here**: Lemma 40.2 + Lemma 40.3 applied to 1–3; no hypothesis on `dim B_1`, i.e. **no
   (F5)**]
5. **(length, ends, symmetry)** `K_he_c = 0` for `h > 2N`; `P_0 = P′_c`, `P_{2N} = P′_c⟨2N⟩` (so `K_{2N}e_c = K_{2N}(c)` is a
   line); `m_b(h) = m_b(2N − h)`. [proved in 25 (Thm 25.6, Cor. 25.7), refereed R25; and 30 Cor. 30.10(b),(d), refereed R30b]
6. **(the multiplicities)** `Σ_h dim K_h(b)·(−q)^h` is the coefficient of `b` in
   `Σ_{λ ∈ wt V(ω)} (−q)^{ht(λ − w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}` (`q = v^{−1}`, Lusztig's coproduct, 30 §1.3).
   [proved in 30 (Cor. 30.10(c)), refereed R30, R30b; + Lemma 40.2(a) for "`dim K_h(b)`"]
7. **(independence of the point)** For two non-zero points `p, p′` over `κ`, the explicit isomorphism
   `F_{p′}∘F_p^{−1}: A_p → A_{p′}` of Theorem 40.5 (§3) fixes every `e(s)`, preserves the `q`-grading, maps `L_p` to `L_{p′}`,
   `P′_b` to `P′_b`, `B_p` onto `B_{p′}` and the resolution at `p` onto the resolution at `p′`. [**proved here**, §3]

*Status of the whole.* **Unconditional for every minuscule pair** (`sl_n` all `ω_i`; `D_n ω_1, ω_{n−1}, ω_n`; `E_6 ω_1, ω_6`;
`E_7 ω_7`), **modulo the literature listed in §2.6** [after R40: and the earlier refereed project results listed under
"What this rests on" above]. Clauses 1 (the indexing by `𝔹_0`), 2 (the identification of the
cover by its leading tensor) and 6 use 30 Thm 30.1(c), i.e. the cyclotomic canonical-basis theorem (WebCB Cor. 8.10 with
Prop. 30.7′: VV Thm 4.5, KIHRT §5, Bao–Wang Thm 2.9); clauses 1 (without the indexing), 3, 4, 5, 7 do not. **[after R40,
E3]** They do not avoid all quantum-group input, however: clause 2's "`L` in degree 0" (30 Cor. 30.10(a), the argument
giving `k = 0`) uses 30 Lemma 30.9 (Lusztig 24.1.2 as restated by Fang–He; 30 Lemma 30.5(c), i.e. Lusztig 27.3.6 via
Bao–Wang §2.3; WebCB Prop. 7.3) and 27 Thm 27.1(I)(b) (KIHRT Lemma 4.36), and clauses 3–5 are stated with `L` in that
degree. So **clauses 2–5 use Lusztig's bar involution as restated** (his book was read by nobody in the project), even
where they do not use the canonical basis (R40 §2).

*What is not claimed.* Koszulity of `B` (resolutions of the other simples), quadraticity of `B`, generation of `B` in
degree 1 (observed: `B_2 = B_1B_1` in every computed case), a closed formula for `R` or for the coefficients of `d`, and
anything for a parameter equal to 0, in positive characteristic, over a ring, or for non-minuscule labels.

### 2.2 The missing link: a linear minimal resolution of a simple module is the Koszul complex at its vertex

**Lemma 40.2 [proved here].** Let `κ` be any field and `B = ⊕_{m≥0} B_m` a graded `κ`-algebra with `dim B_m < ∞` for all
`m` and `B_0 = ∏_{b∈I} κe_b` (`I` finite, `e_b` orthogonal idempotents summing to 1). Let `c ∈ I`, `S_c := Be_c/B_{≥1}e_c`
(the simple module `κe_c`, in degree 0), `V := B_1`, `μ: V ⊗_{B_0} V → B_2` the product, `R := ker μ`, and `K_h` as in §1.5.
(a) Let `Q_• → S_c` be a minimal graded projective resolution. Then `Q_h` is generated in degrees `≥ h`, and the number of
    its generators of degree exactly `h` at `b` (i.e. the multiplicity of `Be_b⟨h⟩` in `Q_h`) is `dim e_bK_he_c`.
(b) `𝒦_h := B ⊗_{B_0} K_he_c` with `d(β ⊗ k) := (m ⊗ id)(β ⊗ k)` — here `k ∈ K_he_c ⊆ V ⊗ K_{h−1}e_c` and
    `m: B ⊗_{B_0} V → B` is the product — is a complex of graded projective `B`-modules (`K_h` in internal degree `h`),
    augmented by `𝒦_0 = Be_c → S_c`, and `K_h = (V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)})` for `h ≥ 2`.
(c) If `Q_•` is linear (every `Q_h` generated in degree `h`), there is an isomorphism of augmented complexes `Q_• ≅ 𝒦_•`.
    Conversely, if `𝒦_• → S_c` is exact, it is the minimal resolution and it is linear.
No hypothesis on `dim V` (in particular not "`dim e_bVe_{b′} ≤ 1`"), on generation of `B` in degree 1, on quadraticity, or
on Koszulity of `B` is made.

*[after R40] Not new in substance.* The statement is that of 21 Lemma 4.4 (= R21's Lemma R1; proved in 21, refereed R21),
which already has no condition on `dim B_1`. What this file adds: the identification of the complexes written out step
by step (21's proof of 4.4(b) is a sketch of a few lines), the converse in (c), and the explicit remark that no condition on
`dim B_1` is needed — which matters because 26 Thm 26.12(d) invoked the lemma under (F5) (`dim B_1(b, b′) ≤ 1`, §2.4).
Confirmed by the referee line by line, per vertex, over any field; R40 §1.1 also checks it on three small quiver
algebras (§7′).

*Proof.* **Preliminaries.** (P1) `B_0` is semisimple, so every `B_0`-module is projective, hence flat; for every
`B_0`-bimodule `X` the functors `X ⊗_{B_0} −` and `− ⊗_{B_0} X` are exact. An exact functor preserves finite
intersections of submodules (`Y ∩ Y′ = ker(M → M/Y ⊕ M/Y′)`), so `X ⊗ (⋂ Y_i) = ⋂ (X ⊗ Y_i)` for finitely many `Y_i ⊆ M`, and
`ker(f ⊗ id_X) = ker(f) ⊗ X`. (P2) `B ⊗_{B_0} Y` is a projective `B`-module for every `B_0`-module `Y` (`Y` is a direct sum
of copies of the `κe_b`, and `B ⊗_{B_0} κe_b = Be_b`). (P3) *Graded Nakayama.* `B_+ := B_{≥1}`. For a graded module `M`
bounded below, `B_+M = M` implies `M = 0` (look at the lowest degree). If `Q` is graded projective and bounded below and
`E ⊆ Q` a graded `B_0`-submodule mapping isomorphically onto `Q/B_+Q` (such `E` exists: the projection `Q → Q/B_+Q` has a
graded `B_0`-linear section by (P1)), then `B ⊗_{B_0} E → Q` is an isomorphism: it is surjective by Nakayama applied to its
cokernel; it splits since `Q` is projective; its kernel `K` is then a direct summand with `K/B_+K = 0` (apply ~~`− ⊗_B B_0`~~
`B_0 ⊗_B −` [after R40, E8: side corrected; for left modules `B_0 ⊗_B M = M/B_+M`, `B_0 = B/B_+` as a right module],
which sends `B ⊗ E → Q` to the isomorphism `E → Q/B_+Q`), so `K = 0`. Minimal graded resolutions of bounded-below modules
exist (projective cover `B ⊗_{B_0} (M/B_+M) → M` built from such a section) and are unique up to isomorphism; *minimal*
means `d(Q_h) ⊆ B_+Q_{h−1}`.
**(a)** For a minimal resolution ~~`Q_h ⊗_B B_0`~~ `B_0 ⊗_B Q_h` [after R40, E8] `= Q_h/B_+Q_h` and the induced differentials are 0, so
`Q_h/B_+Q_h ≅ Tor^B_h(B_0, S_c)` (graded `B_0`-modules). Compute `Tor` with the normalised bar resolution of `S_c` relative
to `B_0`: `Bar_h = B ⊗_{B_0} B_+^{⊗h} ⊗_{B_0} S_c`, `∂(β ⊗ x_1 ⊗ ⋯ ⊗ x_h ⊗ s) = βx_1 ⊗ x_2 ⊗ ⋯ ⊗ s + Σ_{i=1}^{h−1} (−1)^i β ⊗ ⋯ ⊗
x_ix_{i+1} ⊗ ⋯ ⊗ s + (−1)^h β ⊗ x_1 ⊗ ⋯ ⊗ x_{h−1} ⊗ x_hs`; it is a resolution by projectives (P2), with the `κ`-linear
contracting homotopy `β ⊗ x_1 ⊗ ⋯ ↦ 1 ⊗ β_+ ⊗ x_1 ⊗ ⋯` (`β_+` the component of `β` in `B_+`; well defined over `⊗_{B_0}`
because `B = B_0 ⊕ B_+` as `B_0`-bimodules) — the standard relative bar resolution. Applying `B_0 ⊗_B −`: `C_h :=
B_+^{⊗h} ⊗_{B_0} S_c` with `∂ = Σ_{i=1}^{h−1} (−1)^i(⋯ x_ix_{i+1} ⋯)` (the first term dies because `B_+` acts by 0 on `B_0`, the
last because `B_+S_c = 0`). `B_+` lives in degrees `≥ 1` and `S_c` in degree 0, so `C_h` lives in degrees `≥ h`,
`(C_h)_h = V^{⊗h}e_c`, `(C_{h+1})_h = 0`, and `(C_{h−1})_h = ⊕_{i=1}^{h−1} V^{⊗(i−1)} ⊗ B_2 ⊗ V^{⊗(h−1−i)}e_c`, the `i`-th term of `∂`
landing in the `i`-th summand as `±(id ⊗ μ ⊗ id)`. Hence `Tor_h(B_0, S_c)_j = 0` for `j < h` and, by (P1),
`Tor_h(B_0, S_c)_h = ⋂_i ker(id^{⊗(i−1)} ⊗ μ ⊗ id^{⊗(h−1−i)}) = ⋂_i V^{⊗(i−1)} ⊗ R ⊗ V^{⊗(h−1−i)} e_c = K_he_c`. By (P3),
`Q_h ≅ B ⊗_{B_0} Tor_h(B_0, S_c)`, which gives both claims.
**(b)** `K_h ⊆ V ⊗ K_{h−1}`: by (P1), `V ⊗ K_{h−1} = ⋂_{i+j=h−3} V^{⊗(i+1)} ⊗ R ⊗ V^{⊗j}`, i.e. the intersection of the terms of
`K_h` with `i ≥ 1`; intersecting with the term `i = 0` gives the displayed recursion. So `d` is defined, `B`-linear and of
degree 0 (`K_h` sits in degree `h`, a letter of `V` in degree 1). `d∘d(β ⊗ k) = β·(μ ⊗ id)(k)` for `k ∈ K_h ⊆ V ⊗ V ⊗ K_{h−2}`,
and `(μ ⊗ id)(k) = 0` because `k ∈ R ⊗ V^{⊗(h−2)}`. `d(𝒦_1) = BVe_c ⊆ B_+e_c = ker(Be_c → S_c)`. Projectivity: (P2).
**(c)** Let `Q_•` be linear. By (a) and (P3), `Q_h = B ⊗_{B_0} E_h` with `E_h ⊆ Q_h` a `B_0`-submodule in degree `h`,
`E_h ≅ K_he_c`; `E_0 = κe_c` (`Q_0 = Be_c`, the projective cover of `S_c`). The differential sends `E_h` into
`(Q_{h−1})_h = B_1 ⊗ E_{h−1} = V ⊗_{B_0} E_{h−1}`; write `ι_h: E_h → V ⊗ E_{h−1}` for this restriction (it is left `B_0`-linear).
*Injectivity.* For `h ≥ 1`, if `e ∈ E_h` and `ι_h(e) = 0`, then `e` is a cycle in `Q_h` of internal degree `h`; by exactness
`e = d(y)` with `y ∈ (Q_{h+1})_h = 0` (`Q_{h+1}` is generated in degree `h+1` and `B_{<0} = 0`); so `e = 0`.
*Embedding.* `j_0 := ` the identity `E_0 → V^{⊗0}e_c = κe_c`, `j_h := (id_V ⊗ j_{h−1})∘ι_h: E_h → V^{⊗h}e_c`; injective by
induction and (P1).
*The image lies in `K_he_c`.* For `h = 1`: `j_1(E_1) ⊆ Ve_c = K_1e_c`. Let `h ≥ 2`, `e ∈ E_h`, `ι_h(e) = Σ_i v_i ⊗ e_i`. Then
`d(d(e)) = Σ_i v_i·ι_{h−1}(e_i)`, which is the element `(μ ⊗ id_{E_{h−2}})(id_V ⊗ ι_{h−1})ι_h(e)` of `B_2 ⊗ E_{h−2} = (Q_{h−2})_h`. It
is 0. Apply the injective map `id_{B_2} ⊗ j_{h−2}` and use naturality of `μ ⊗ −` in the second factor:
`0 = (μ ⊗ id_{V^{⊗(h−2)}})(id_{V⊗V} ⊗ j_{h−2})(id_V ⊗ ι_{h−1})ι_h(e) = (μ ⊗ id)(id_V ⊗ j_{h−1})ι_h(e) = (μ ⊗ id)j_h(e)`.
So `j_h(e) ∈ ker(μ ⊗ id_{V^{⊗(h−2)}}) = R ⊗ V^{⊗(h−2)}` (P1). By induction `j_{h−1}(E_{h−1}) ⊆ K_{h−1}e_c`, hence
`j_h(E_h) ⊆ V ⊗ K_{h−1}e_c`, and by (b) `j_h(E_h) ⊆ K_he_c`.
*Equality.* `j_h` is injective and `B_0`-linear, and `dim e_bE_h = dim e_bK_he_c` for every `b` by (a) (all generators of
`Q_h` have degree `h`). So `j_h: E_h → K_he_c` is an isomorphism of `B_0`-modules.
*Chain map.* `Φ_h := id_B ⊗ j_h: Q_h = B ⊗ E_h → 𝒦_h` is an isomorphism of graded `B`-modules. On a generator `e ∈ E_h`:
`Φ_{h−1}(d e) = Φ_{h−1}(Σ_i v_ie_i) = Σ_i v_i ⊗ j_{h−1}(e_i)`, and `d(Φ_h(e)) = d(1 ⊗ j_h(e)) = (m ⊗ id)(1 ⊗ (id_V ⊗ j_{h−1})ι_h(e)) =
Σ_i v_i ⊗ j_{h−1}(e_i)`. Both sides are `B`-linear, so `Φ_•` is a chain isomorphism; `Φ_0` is the identity of `Be_c`,
compatible with the augmentations. *Converse.* If `𝒦_• → S_c` is exact it is a graded projective resolution with every
`𝒦_h` generated in degree `h` and `d(𝒦_h) ⊆ B_1𝒦_{h−1} ⊆ B_+𝒦_{h−1}`: a minimal resolution, linear. ∎

*Remarks.* (1) Lemma 40.2 is 21 Lemma 4.4 (= R21's Lemma R1 [proved in 21, refereed R21]) with the identification of the
complexes written out; the "embedding" steps are those of 26 Lemma 26.15's proof [~~proved in 26, refereed R26b~~ **[after
R40, E1]** Lemma 26.15 is R26b's own lemma (R26b's Lemma R26b.2), written by that referee and checked line by line by
26's fixer; its first independent check is R40 §1.1, §6.1], which
proves the stronger certificate statement. Part (a) is Mazorchuk–Ovsienko–Stroppel's Prop. 17 in `Tor` form (as cited in
21; not re-read). (2) The resolution is *not* the Koszul complex of the quadratic dual in the sense of a Koszul algebra:
`R` is the kernel of the multiplication of `B` itself, and the complex is `B ⊗ K_•`, which is exact here because the
resolution is linear, whether or not `B` is quadratic. (3) Nothing needs `κ` of characteristic 0 or algebraically closed.

**Lemma 40.3 (graded Morita reduction) [proved here; standard].** In the setting of Theorem 40.1, assume clause 1. Then
`𝔽(M) := ⊕_b Hom_A(P′_b, M)` (graded Homs; as a vector space `⊕_b g_bM`, the summand of `b` regraded by `o_b`), a left
`B`-module by precomposition — for `β ∈ B(b,b′) ⊆ g_bAg_{b′}` and `m ∈ g_{b′}M`, `β·m = βm` — is an equivalence from graded
`A`-modules to graded `B`-modules with `𝔽(P′_b⟨h⟩) = Be_b⟨h⟩`; it sends a map `P′_b⟨h⟩ → P′_{b′}⟨h′⟩` given by right
multiplication by `a ∈ (g_bAg_{b′})_{h′−h+o_b−o_{b′}}` to right multiplication by `a ∈ B_{h′−h}(b, b′)`, and `𝔽(L) = S_c` given
clause 2. It sends minimal resolutions to minimal resolutions and linear ones to linear ones.
*Proof.* Every `Ae(s)` is a finite direct sum of shifts of the `P′_b`: `(e(s)Ae(s))_0` is finite-dimensional, so graded
Krull–Schmidt holds for the finitely generated graded projectives (a Hom-finite Karoubian category), and every
indecomposable summand is a shift of some `P′_b` (clause 1). Hence `⊕_b P′_b` is a graded progenerator and standard graded
Morita theory applies (`AgA = A` for `g = Σ_b g_b`; inverse `N ↦ Ag ⊗_{gAg} N`). `𝔽(P′_b⟨h⟩) = ⊕_{b′}Hom(P′_{b′}, P′_b⟨h⟩) =
Be_b⟨h⟩` by the definition of the grading of `B` (§1.5). `𝔽(L) = ⊕_b Hom(P′_b, L)`; this is 0 for `b ≠ c` (the head of `P′_b`
is not a shift of `L`) and, for `b = c`, is `κ` in degree 0 (`L` is the head of `P′_c` in degree 0, clause 2, and `L⟨j⟩ ≇ L`
for `j ≠ 0`, `L` being finite-dimensional). Minimality (`d(Q_h) ⊆ rad Q_{h−1}`) and generation degrees are preserved by an
equivalence that commutes with shifts. ∎

### 2.3 Proof of Theorem 40.1

Clause 1 is 30 Thm 30.1(c),(d′) and Cor. 30.8(a): (d′) gives a unique self-dual shift of every indecomposable, `Hom(P′, P″)_d
= 0` for `d < 0` and `= δ_{P′P″}κ` for `d = 0`, and absolute indecomposability; (b),(c) give the bijection with `𝔹_0`; local
finiteness is the basis theorem (finitely many states, finite-dimensional graded pieces). Clause 2 is Cor. 30.10(a) (the
grading of `L` by `e(s_c)L` in degree 0 is the head of `P′_c` in degree 0; `L^⊛ ≅ L`) and the remark after Cor. 30.10 for the
leading tensor of the cover's class. Clause 3 is Cor. 30.10(b). Clause 4: by Lemma 40.3 the minimal resolution of `L` is
carried to the minimal resolution `Q_•` of `S_c` over `B`, which is linear by clause 3; `B` satisfies the hypotheses of
Lemma 40.2 by clause 1; Lemma 40.2(c) gives `Q_• ≅ 𝒦_•`, and `𝔽^{−1}(𝒦_h) = ⊕_b P′_b⟨h⟩ ⊗ K_h(b)` with the differential
described (a basis element `a ∈ B_1(b, b′)` of `V` acts by right multiplication). `m_b(h) = dim K_h(b)` by Lemma 40.2(a).
Clause 5: 25 Thm 25.6 gives `pd L = 2N` and the end terms (25 Cor. 25.7, "End terms"; the computation there uses only (CY)
and is valid in any normalisation in which `L` and the `L_b` sit in degree 0, i.e. in the self-dual one by clauses 1–2);
palindromicity is Cor. 30.10(d); `K_he_c = 0` for `h > 2N` and `dim K_{2N}e_c = 1` then follow from `m_b(h) = dim K_h(b)`.
Clause 6 is Cor. 30.10(c) combined with `m_b(h) = dim K_h(b)`. Clause 7 is Theorem 40.5 and Corollary 40.6 (§3). ∎

### 2.4 Where 26.12 used (F4) and (F5), and why they are not needed

* **(F5)** (`[q¹]C′ ≤ 1` and one chosen arrow per pair) enters 26 Thm 26.12 only in (d), to say that the span of the chosen
  arrows `α_{TU}` is `B_1`. Lemma 40.2 works with `V = B_1` of any dimension, so (F5) is not needed for the Koszul form.
  (F5) remains relevant only for *explicit* descriptions that name one arrow per pair (§4), and even there it can be
  replaced by a basis of push–pull elements (Lemma 40.8).
* **(F4)** (the degree-1 quiver is connected) enters 26.12 only in (b), through 24 Lemma 24.3: 26 knew linearity in
  Webster's normalisation (25 Cor. 25.7) and transferred it to the family's normalisation, which differs by a constant on
  each connected component of the arrow quiver; (F4) makes that one constant. 30 Cor. 30.10(b) proves linearity directly
  in the self-dual normalisation (24 Prop. 24.19's argument needs only positivity of the normalisation used and the
  dimension equalities (CY), which are normalisation-free once `L` is fixed), so (F4) is not needed **for any family whose
  members are the self-dual `P′_b`**. Every family of 26 is of this kind: a whole type has class `m_s`, which is
  `Ψ`-invariant by definition (30 Def. 30.0), hence self-dual (30 Thm 30.1(d′), "Ψ-invariance ⟺ self-duality"); a
  complement of 26/35 has class `m_s − Σ c_Tb_T` with palindromic `c_T`, again `Ψ`-invariant (30, Remark (i) after
  Cor. 30.10). So 30 Remark (i) is right: (F4) can be dropped from 26.12(b)–(d) for these families. [after R40, R40 §1.3
  (cosmetic): 30 Remark (i) proves only "a `Ψ`-invariant class is the class of a self-dual indecomposable"; the reason the
  complements are self-dual is that 26 §7.1 gives `P′_s = P′_U ⊕ ⊕_T (P′_T)^{c_T}` with integer `c_T` and all summands
  unshifted, so `[P′_U] = m_s − Σc_Tb_T` is `Ψ`-invariant. The referee's cleaner reason, valid even with shifted summands:
  `P′_s` is self-dual, so the multiset of its indecomposable summands with shifts is `⊛`-stable, and a summand alone in its
  shift orbit is self-dual.]
* **(F1)** becomes automatic for a self-dual family (30 Cor. 30.8(a)); **(F2)** (completeness) remains a hypothesis on a
  family, but is a count; **(F3′)** is Theorem 40.1(2).

**Corollary 40.4 (the certificate, without (F4), (F5)) [proved here, from Theorem 40.1 and the proof of 26 Lemma 26.15;
after R40: 26.15 is R26b's own lemma (R26b's Lemma R26b.2), checked by 26's fixer; R40 §1.1, §1.3, §6.1 is its first
independent check, and confirms this corollary].**
Let `κ`, `p` be as in Theorem 40.1, and let `{g_T}` be degree-0 idempotents with offsets `o_T` such that the modules
`P′_T := Ag_T⟨o_T⟩` are indecomposable, `⊛`-self-dual (equivalently: `Ψ(κ[P′_T]) = κ[P′_T]`), pairwise non-isomorphic, and as
many as `dim 𝕍_0`. Let `X` be a complex with `X_h = ⊕_T P′_T⟨h⟩ ⊗ E_h(T)`, `X_0 = P′_c`, satisfying conditions 1–4 of 26
Lemma 26.15 (components in `B_1`; `d² = 0`; the generator maps `ι_h: E_h(T) → ⊕_U B_1(T,U) ⊗ E_{h−1}(U)` injective for `h ≥ 1`;
`dim E_h(T) = m_T(h)`). Then `X` is the minimal graded projective resolution of `L`.
*Proof.* Self-dual indecomposables in distinct isomorphism classes are not shifts of each other (if `P′_T ≅ P′_U⟨k⟩`, both
self-dual, then `P′_U⟨k⟩ ≅ P′_U⟨−k⟩`, so `k = 0`), so the family is a complete set of the `P′_b` (count: 30 Thm 30.1(b)).
26 Lemma 26.15's proof uses its hypotheses (F1)–(F4) only through 26.12(a)–(c): (a) is Theorem 40.1(1), (b) is 40.1(3), (c)
(the counts `E_T(t) = [C′(−t)^{−1}]_{Tc}`) follows from linearity by 26 Lemma 26.6 (and equals 40.1(6)). The rest of that
proof (steps (i)–(v)) is the argument of Lemma 40.2(c) with `ι_h` given instead of derived; it uses no further hypothesis
(~~R26b checked it~~ [after R40, E1: R26b *wrote* it; 26's fixer checked it line by line; R40 re-derived its core
independently], and I re-derived it in Lemma 40.2). ∎
So in a new case the certificate needs: self-dual idempotents for all types (whole types: automatic), the four conditions,
and nothing about connectivity or `[q¹]C′`.

### 2.5 Every hypothesis of every cited result, against its use

| input | its hypotheses | how it is used here | match? |
|---|---|---|---|
| 30 Thm 30.1(b),(d′), Cor. 30.8 | simply-laced finite type, any dominant red labels, any weight space, `κ` char 0, KIHRT's `T̃` with any admissible `Q` | `A_p` at a non-zero point, two red labels `(ω, ω*)`, weight 0 | yes, through `A_p ≅ T̃`: Theorem 40.5 (`A_p ≅ A_1`) + 21 Rem. 1.2 / 24 §1.1 (`A_1 ≅ T̃` for some admissible `Q`; refereed R24); the product-order and left/right conventions of KIHRT are matched through `⋆` in 30 §1.1, §1.5 (refereed R30), not re-derived here. **[after R40, repair 9]** By Theorem 40.5 every sign convention of Webster's relations is covered, provided `T̃` is the project's algebra at *some* unit point (any nilHecke sign, any `Q_{cc′}` of the form `au + bv` with units `a, b`, any red-bigon unit; the braid defects are then forced by the dot rules and bigons). That is the residual input (R24 E1, 30 §1.1): nobody in the project has written KIHRT Def. 4.5 out against 01 Def. A.1′ sign by sign (R40 §3.1) |
| 30 Thm 30.1(c) (Prop. 30.7′) | as above; VV Thm 4.5 is for the geometric `Q` over a field of char 0 | indexing by `𝔹_0`; clause 6 | yes: WebCB Lemma 8.9 / Thm 7.8 change `Q` and the field for the cyclotomic quotients (30 §5); for `A` itself Theorem 40.5 does it |
| 30 Cor. 30.10(a),(b),(d) | minuscule, char 0, non-zero parameters, `L` graded by `e(s_c)L` in degree 0 | clauses 2, 3, 5 | yes |
| 25 Thm 25.6, Cor. 25.7 (CY, `pd = 2N`, end terms) | simply-laced, minuscule, char 0, `T̃` "and equally the project's presentation with all parameters non-zero" (25 §0.0) | clause 5; (CY) inside 30.10(b) | yes; the shift `2N` in (CY) is intrinsic (`Ext^{2N}(L, L⟨m⟩) ≠ 0` does not depend on how `L` is shifted), fixed by 24 Prop. 24.6 in Webster's normalisation, hence valid in the self-dual one |
| 24 Prop. 24.19's argument | positivity of the normalisation used, for the resolutions of `L` and of every simple; (CY) dimension equalities | inside 30.10(b), in the self-dual normalisation | yes: positivity there is 30 Thm 30.1(d′) |
| 27 Thm 27.1(I)(b) (`κ[L] = (−q)^N x`) | minuscule pair, the map `κ` of 30 | 30.10(a) (`L` unshifted), (c) | yes (30 §6(b) identifies the map) |
| 21 Lemma 4.4 / Lemma 40.2 | `B` non-negatively graded, locally finite, `B_0 = ∏κ`, any field | clause 4 | yes, by clause 1 (`End(P′_b)_0 = κ`, no algebraic closure needed) |
| Theorem 40.5 (§3) | any commutative ring, all parameters units | clause 7; the passage `A_p ≅ A_1 ≅ T̃` above | yes |
| Field | — | 30, 25, 24 are characteristic-0 statements (geometric inputs; base change from `ℂ` to `κ ⊇ ℚ` in 24 §3.1 "Base change", refereed R24) | the theorem is stated for char 0 only |
| Parameter points | — | the literature is about `T̃` (one `Q`); all non-zero points are reached by Theorem 40.5 | no restriction on the values; a parameter `0` is excluded |
| Grading normalisation | — | the self-dual one (`P′_b`); `L` in degree 0 = head of `P′_c` in degree 0 | Webster's positive normalisation may differ by a constant per connected component of the arrow quiver (24 Lemma 24.3); the theorem never uses it |

### 2.6 The literature the theorem rests on

Who read what is as recorded in the cited write-ups; I did not re-read any source for this file (no web access was used).
[after R40, repair 4: the "read by" entries below follow the referee's table L1–L13 (R40 §2); "read" means read in the
arXiv TeX source by the named agent of the project; nobody outside the project has checked anything. Neither the author
of 40 nor R40 re-read any source.]
* **Webster, *Knot invariants and higher representation theory*, arXiv:1309.3796 v3 (KIHRT).** Defs 4.3–4.7 (`T̃`, the
  cyclotomic `T^λ`, violated diagrams), Prop. 4.16 (basis of `T̃`), Lemma 4.37 and Thm 4.38 (`K_0(T^λ) ≅ V^ℤ_λ`), Lemma 7.3
  (`L_co` is the unique simple killed by all `E_i`; head of `P_{i_λ}`), Prop. 6.21 (Serre functor = full twist up to shift),
  Prop. 7.11 (braiding of `L_co`), proof of Prop. 8.3 (finite global dimension of `T^λ` for minuscule labels), Thm 8.11;
  §5 (standard modules: Props 5.6, 5.7, 5.21, 5.26, Thm 5.8, Cor. 5.24, Lemma 5.19). Provides: the algebra, the cup, the
  Serre functor of the cyclotomic quotient and its value on the cup (→ 25.6), the standard stratification (→ 30.7′). Read
  in the TeX source by 25/R25 and 30/R30/R30b. **[after R40, repair 4]** Also **Lemma 4.36** (the cyclotomic Euler form
  equals the form on `V_λ`), used through 27 Thm 27.1(I)(b) (`κ[L] = (−q)^Nx`) in 30 Cor. 30.10(a),(c), hence in clauses
  2–6 of the detailed form. *Who read what (R40 table L1–L5):* Defs 4.3–4.7, Prop. 4.16 — 30, R30, R25 (4.16: the number
  only; the project's 01 Thm A.5 is an independent proof of the basis theorem, R01); Lemma 7.3 — R24, R24b, R25 (statement
  and proof); Props 6.21, 7.11, 8.3, Thm 8.11 — R25 (which found Thm 8.11's proof to be one line depending on 7.11;
  repaired in 25); Lemmas 4.36, 4.37, Thm 4.38 — 30 (4.36–4.39), R30 (4.37, 4.38), R27 (4.36); §5 — 30's fixer, R30b.
  **Unresolved (R40 L5; 30 §10):** in KIHRT's proof of Prop. 5.21 the key inclusion `x_φ·U^{κ_φ}_{i_φ} ⊆ P_{>φ}` is asserted in
  one sentence without argument (flagged by 30's last fixer); it is used, as part of the cited Prop. 5.21, in 30's
  Prop. 30.7′ and hence in 30 Thm 30.1(c) (the indexing by `𝔹_0`, the cover's leading term, the multiplicity formula), and
  has not been re-proved in the project. (The support statement that KIHRT §5 only asserts is proved in 30 as
  Lemma 30.7‴.)
* **Webster, *Canonical bases and higher representation theory*, arXiv:1209.0051 v5 (WebCB).** Prop. 5.16/Thm 5.17
  (unique self-dual shift of each indecomposable projective of the cyclotomic `T^λ`), **Cor. 8.10** (finite simply-laced,
  char 0, any `Q`: the orthodox basis is canonical — mixedness, i.e. positivity, of the cyclotomic quotients), Thm 7.8,
  Lemma 8.9, Prop. 7.3, Prop. 1.10. Provides: 30 Thm 30.1(d′) (positivity and self-duality, passed from the cyclotomic
  quotient by 30's map `r_M`). Read in TeX by 30/R30. [after R40, L6: WebCB Thm 7.4 (a sketch) is bypassed by Prop. 30.7′.]
* **Webster, arXiv:1611.06541.** Lemma 2.34 (graded triangular basis), `thm:steadied`, `thm:wKLR`, `prop:ext-algebra`,
  `cor:pos-grading` (positivity in the geometric normalisation, 24 Thm 24.2). Provides: the homological epimorphism
  `A → T^+` (with Brundan) used in 25.6, and the positivity used in 24 Prop. 24.6 (→ the shift `2N` in (CY)). Read by 24/R24.
  [after R40, L9: read by 24, R24, R24b, R25; `cor:pos-grading` is stated over `ℂ`, and the base change to `κ ⊇ ℚ` is argued
  in 24 §3.1 (R24 E5).]
* **Webster, arXiv:1409.4461.** Thm 5.5 (the cyclotomic quotients `T^±` are Koszul), §5.1 (reduced weighted KLR = `T̃`).
  Provides: 24 Prop. 24.6 (linearity at the type of `L`, hence the shift `2N`); 25 §0.0 notes KIHRT's explicit shift in
  Thm 8.11 gives the same. Read by 24/R24. [after R40, L10: read by R24; replaceable by KIHRT's explicit shift plus
  positivity (R25).]
* **Brundan, *Graded triangular bases*, arXiv:2305.05122 v2.** Lemma 7.2 (`Tor^A_{>0}(T^+, T^+) = 0`), Lemma 11.1 + change of
  rings (`pd_A L < ∞`). Provides: steps 1–2 and Prop. 25.5 of 25.6. Read by 24/R24, R25. [after R40, L11: read by R24,
  R24b, R25; Lemmas 11.1/11.2.]
* **Varagnolo–Vasserot, arXiv:0901.3992, Thm 4.5** (indecomposable projectives of KLR algebras = canonical basis of `f`,
  geometric `Q`, char 0). Provides: Prop. 30.7′, hence 30 Thm 30.1(c) (clauses 1-indexing, 2-leading tensor, 6). Statement and
  §4.7 read by 30; the geometric input not checked. [after R40, L7: the geometric input = VV §§1–3, Thm 3.6, Lemma 4.8;
  checked by nobody in the project.]
* **Bao–Wang, arXiv:1403.0039, Thm 2.9** (existence, uniqueness, unitriangularity of canonical bases of tensor products,
  Lusztig's conventions). Provides: the canonical basis `𝔹_0` (30 Thm 30.1(a)). Read by 30.
* **Lusztig, *Introduction to quantum groups*** — 14.4.11, 24.1.2, 27.3.1–27.3.6, the definition of `V(λ)`: **not read**;
  used as restated in Fang–He, arXiv:2510.12154 v2, §1 (read by 30) and Bao–Wang §2. **[after R40, E3]** Not read by
  anyone in the project. Its bar-involution facts enter not only the clauses that use the canonical basis but, through
  30 Lemma 30.9 and Cor. 30.10(a), clauses 2–5 of the detailed form (§2.1, "Status of the whole").
* **[after R40, L12] The identification `A_1 ≅ T̃`** (the project's algebra at parameters 1 is Webster's for some admissible
  `Q`; product-order and side conventions matched through `⋆`): 21 Rem. 1.2 (R21), 24 §1.1 (R24 E1), 30 §1.1, §1.5 (R30).
  Not written out relation by relation against KIHRT Def. 4.5; by Theorem 40.5 only the *shape* of Webster's relations
  matters (§2.5, R40 §3.1).
* **Standard algebra** (not checked against a source in this file): graded Krull–Schmidt for Hom-finite Karoubian
  categories; graded Morita theory; the relative normalised bar resolution; for 26 Lemma 26.2: parabolic double cosets
  (Geck–Pfeiffer 2.1.7). [after R40, L13: used in Lemmas 40.2, 40.3, whose proofs write out what is needed.]
* **[after R40] Not used by Theorem 40.1** (only by Theorem 40.9 or §4.4; R40 §2): Kleshchev–Ram, Leclerc, BKM, McNamara,
  Papi, Rosso (through 33); Björner–Brenti, Geck–Pfeiffer (26, 38); KTWWY (24 Prop. 24.1 steps 5–6, counts only).
* **Mazorchuk–Ovsienko–Stroppel (2009), Prop. 17** — cited for Lemma 40.2(a) by 21; not needed, the proof is above.

## 3. Every point with non-zero parameters (task B)

### 3.1 Referee report on 36 §6′ (Prop. 36.6, Cor. 36.7, Remark 36.8)

*Read:* 36 §6′ (lines 506–624 of `36_end_to_end.md` as of 16:59), 01 Def. A.1/A.1′, `CONVENTIONS.md` §§1–4, R36 §§0, 1.1–1.2,
6.1. I did not run or import 36's scripts; my own test (§3.5) is of the general statement.

| statement | verdict |
|---|---|
| Prop. 36.6, well-definedness of `F_p` | **correct.** I re-derived every relation of 01 Def. A.1′: (A0), (A1) trivial; (A2): both sides get `ν(s_i,s_{i+1})ν(s_j,s_{j+1})` (the labels of each crossing do not depend on the order of the two far-apart letters); (A3) and (A4) for different labels: the dot keeps its strand, hence its label, so both sides get `λ_{label}·ν`; (A4) for equal colour `c`: `λ_cμ_cr_c = 1`, both equations; (A5): `ν(a,b)ν(b,a)` is `A_{cc′}` for adjacent colours in either order, `B` for `(1, W)` and `(W, 1)`, `μ_c²` (irrelevant, `Q = 0`) for equal colours, `1` otherwise, and `A_{cc′}t_{cc′} = λ_c`, `A_{cc′}t_{c′c} = λ_{c′}`, `Bu_1 = λ_1 = 1`; (A6): in both words each of the three pairs of strands crosses once with the initially left strand on the left, so both get `ν(a,b)ν(a,a′)ν(b,a′)`, and `A_{cc′}μ_c·r_ct_{cc′} = 1`, `Bμ_1·r_1u_1 = 1`. Nothing is missing: (A6) is imposed only on triples with at most one red strand, and those are all covered. |
| the inverse | **correct** (inverse scalars; the same computations read backwards). An alternative that needs no second computation: `F_p` is surjective (generators go to unit multiples of generators) and `e(s)(A_1)_de(t)`, `e(s)(A_p)_de(t)` have the same finite dimension (basis theorem), so `F_p` is bijective. |
| (a) idempotents, (b) `Φ ↦ m_{TU}(p)Φ`, (c) `B_1` and graded dimensions | **correct.** For (a) the identity `λ_c^ℓμ_c^ℓ = r_c^{−ℓ}` with `ℓ = ℓ(w_0)` = the number of dots of `x^ρ` also covers runs of any length; I checked in klrw that `r^{−1}x_1ψ_1` and `r^{−3}x_1²x_2ψ_1ψ_2ψ_1` are idempotents of `A_R` (§3.5, `idem2`, `idem3`). In (b) the scalar is in fact independent of the reduced words: see Theorem 40.5(c). |
| "the argument works on any forest" | **correct**, with `B_k := λ_k/u_k` for each red colour `k` (in 36 `λ_1 = 1`, so `B = 1/u_1`); this is Theorem 40.5 below. |
| Cor. 36.7 | **correct.** The four conditions of Lemma 26.15 do transport as written. Two remarks, neither an error: (1) condition (3) is argued in the basis `{Φ^{(p)}_{TU}}`, which uses `dim B_1(T,U) = 1` (true for `D_6 ω_1`, computed); the basis-free form `ι^{(p)}_h = (F_p ⊗ id)∘ι^{(1)}_h` needs nothing. (2) The hypothesis list ("the inputs of the statement of record, read at `(κ, p)`") is more than is needed: the conclusion follows from the statement at `p = 1` (over `κ`, by base change, R36's verdict) by transport of structure along `F_p` alone (Corollary 40.6), with no literature invoked at `p`. |
| Remark 36.8 (Laurent ring: only `d² = 0`) | **correct as stated, and can be strengthened**: over `S = ℚ[params^{±1}]` the transported complex is exact in positive degrees — it is `F_*(X ⊗_ℚ S)` and `− ⊗_ℚ S` is exact — so it is a resolution of an `A_S`-module that is free over `S` in each state and degree and specialises to the cup at every point (Corollary 40.7(b)). |
| test (`36_rescale.py`, 1000 components) | not re-run (not needed for the verdict; my own test of the isomorphism itself is §3.5); its design (parameters kept, controls including the "other split" positive control) is adequate for what it claims. |

**Verdict on 36 §6′: correct; no error found.** Prop. 36.6 and Cor. 36.7 can be entered as theorems (Cor. 36.7 modulo the
statement at `p = 1`, which is R36's verdict); Remark 36.8 can be upgraded as in Cor. 40.7(b).

### 3.2 The general rescaling isomorphism

**Theorem 40.5 (rescaling) [proved here; tested in §3.5].** Let `Γ` be a finite forest with a fixed total order on its nodes
and a fixed *root* in each connected component (every simply-laced Dynkin diagram of finite type is a tree); let red labels
`k_1, …, k_n` (any colours, any number) and a black multiset `ν` be given; `A` as in §1.1. Let `S` be a commutative ring and
`p` a unit point: every `r_c`, `t_{cc′}`, `u_c` is a unit of `S`. Define units of `S`:
* `λ_ρ := 1` at each root, and `λ_{c′} := λ_c·t_{c′c}/t_{cc′}` along each edge `c — c′` directed away from the root;
* `μ_c := 1/(λ_cr_c)`; `A_{cc′} := λ_c/t_{cc′}` for `c ∼ c′` — then `A_{cc′} = A_{c′c}` (for the edge directed `c → c′`,
  `λ_{c′}/t_{c′c} = λ_c/t_{cc′}`); `B_k := λ_k/u_k`;
* for a crossing whose left strand (before the crossing) has label `a` and right strand label `b`:
  `ν(a,b) := μ_c` if `a = b = c`; `A_{ab}` if `a ∼ b`, `a < b`; `1` if `a ∼ b`, `a > b`; `B_k` if `a = k` is black and `b` is a
  red strand of colour `k`; `1` in every other case.
Then:
**(a)** `e(s) ↦ e(s)`, `x_{j,s} ↦ λ_{s_j}x_{j,s}` [after R40, E8: position index renamed from `q`, which is the grading
variable], `ψ_{i,s} ↦ ν(s_i, s_{i+1})ψ_{i,s}` extends to an isomorphism of `S`-algebras
`F_p : A_1 ⊗_ℤ S → A_p`, with inverse given by the inverse scalars. It fixes every `e(s)` and preserves the `q`-grading.
**(b)** Any other split of `A_{cc′}` and `B_k` between the two orientations of a crossing (any units `α, β` with
`αβ = A_{cc′}`, resp. `B_k`), any other roots or order, gives another isomorphism `F′_p`; `F′_p∘F_p^{−1}` multiplies every
generator by a unit and fixes every `e(s)`.
**(c)** *Standard elements.* ~~For every state `s`: `F_p(g^{(1)}_s) = g^{(p)}_s`, where `g_s = Π_{runs} e_{c,k}` with
`e_{c,k} = r_c^{−ℓ}x^{δ}ψ_{w_0}` (`ℓ = k(k−1)/2`, `x^δ` any dot monomial of degree `ℓ` on the run, `ψ_{w_0}` any reduced word of
the longest element of the run) — whatever choice of `δ` and word is used at both points.~~
**[after R40, E2 — corrected; the struck text calls `r_c^{−ℓ}x^δψ_{w_0}` "the divided-power idempotent" for *any* dot
monomial `x^δ` of degree `ℓ`, which is false: on the state `(c, c)`, `ψx_2 = x_1ψ − r_c` and `ψψ = 0` give
`(x_2ψ)² = x_2(x_1ψ − r_c)ψ = −r_c·x_2ψ`, so `r_c^{−1}x_2ψ` is not an idempotent (its negative is), and `x_1x_2x_3ψ_{w_0}` is not
an idempotent multiple either (R40 §3.1).]** For every run `c^k` of a state, with `ℓ = k(k−1)/2`, every dot monomial
`x^δ` of degree `ℓ` on the run and every reduced word `ψ_{w_0}` of the longest element of the run (the same choices at both
points): `F_p(r_c^{−ℓ}x^δψ_{w_0}) = r_c^{−ℓ}x^δψ_{w_0}`. In particular `F_p(g^{(1)}_s) = g^{(p)}_s` for the divided-power
idempotents `g_s = Π_{runs} e_{c,k}`, `e_{c,k} = r_c^{−ℓ}x^δψ_{w_0}` with `δ = (k−1, …, 1, 0)` (26 Def. 26.1; `k = 2`:
`r_c^{−1}x_iψ_i`). (The transport identity holds for every monomial, so nothing that uses (c) is affected: 26, 32, 36, 38 and
this file use `δ = (k−1, …, 1, 0)`.) For every double coset `D: s → t`
the push–pull element (32, 38 §0) satisfies `F_p(Φ^{(1)}_D) = m_D(p)·Φ^{(p)}_D` with the **word-independent** unit
    `m_D(p) = Π_{j<j′ inverted by d} ν(s_j, s_{j′}) · Π_c μ_c^{ℓ_c(w^t)}`
[after R40, E8: positions renamed from `p′ < q′`],
`d` the run-minimal representative, `w^t` the block reversal, `ℓ_c(w^t)` its number of crossings of colour `c`.
**(d)** *Gradings.* For `S = R^± := ℤ[r_c^{±1}, t_{cc′}^{±1}, u_c^{±1}]` (the universal unit point) [after R40, E8: with `u_c`
only for the colours `c` that carry a red strand — a `u_c` of another colour occurs in no relation and has no degree in
`CONVENTIONS.md` §4, which has `ε_{cW}` only for such `c`], `A_{R^±}` carries the
multigrading of `CONVENTIONS.md` §4 (parameters homogeneous units). If `Γ` is connected with root `ρ`, `F` is homogeneous of
degree 0 when `A_1 ⊗ R^±` is given the grading
    `deg_T(a ⊗ m) := n(a)·(q + ½δ_ρ) + J(s,t) + deg m`,  `J(s,t) := Σ_e (½δ_ρ − ε_e)(N_e(s) − N_e(t))`
[after R40, E8: as written `deg_T` takes values in the grading group `⊗ ℤ[½]`; on each `e(s)A_1e(t)` it is integral, since
`n(a) ≡ Σ_e |N_e(s) − N_e(t)|` mod 2 (R40 §4.1)],
for `a ∈ e(s)A_1e(t)` of `q`-degree `n(a)` and `m` a Laurent monomial, where `e` runs over the edges of the framed diagram
(`{c, c′}` with `c < c′`, and `{k, W}` for each red colour `k`) and `N_e(s)` is the number of pairs of positions `i < j` of `s`
with `(s_i, s_j) = (c, c′)`, resp. (black `k`, red of colour `k`). Consequently every element of `e(s)A_{R^±}e(t)`
homogeneous of multidegree `d` is `m·F(a)` with `a ∈ e(s)A_1e(t)` (integer coefficients) and `m` one Laurent monomial
determined by `d`, `s`, `t`. At a point over a field no grading in which some parameter has non-zero degree survives (21
Remark 1.1), and `F_p` preserves exactly the `q`-grading.

*Proof.* (a) *Well defined.* We check that the images satisfy every relation of `A_1` in `A_p` (01 Def. A.1′; the relations
of `A_1` are those of `A_p` with every parameter `1`). A word of generators read from a state `s` is sent to the product of
the scalars of its letters, each read at the state where it acts, times the same word. (A0), (A1): trivial. (A2) `ψ_iψ_j =
ψ_jψ_i`, `|i−j| ≥ 2`: the two crossings involve the same two label pairs on both sides, in the same left/right order; both
sides get the same scalar. (A3), (A4) with different labels: a dot stays on its strand through a crossing, so its label, hence
its `λ`, is the same on both sides, and the crossing is the same. (A4) with both strands of colour `c`: the image of
`x_iψ_i − ψ_ix_{i+1} − e(s)` is `λ_cμ_c(x_iψ_i − ψ_ix_{i+1}) − e(s) = (λ_cμ_cr_c − 1)e(s) = 0`; the other equation likewise. (A5) on
`(a, b)`: the image of `ψ_iψ_i` is `ν(a,b)ν(b,a)ψ_iψ_i = ν(a,b)ν(b,a)Q^{(p)}_{ab}(x_i,x_{i+1})`; the image of `Q^{(1)}_{ab}(x_i,x_{i+1})`
is `Q^{(1)}_{ab}(λ_ax_i, λ_bx_{i+1})`. Equal colours: `0 = 0`. Adjacent: `ν(a,b)ν(b,a) = A_{ab}` and `A_{ab}(t_{ab}x_i + t_{ba}x_{i+1}) =
λ_ax_i + λ_bx_{i+1}`. Black `k`, red of colour `k`, either order: `ν·ν = B_k` and `B_ku_kx = λ_kx`. All other pairs: both `ν`
are `1` and `Q^{(p)} = Q^{(1)} = 1`. (A6) on `(a, b, a′)` with at most one red strand: in `ψ_iψ_{i+1}ψ_i` the crossings are of
the pairs `(a,b)`, `(a,a′)`, `(b,a′)` (left label first), in `ψ_{i+1}ψ_iψ_{i+1}` of `(b,a′)`, `(a,a′)`, `(a,b)`; both words get
`ν(a,b)ν(a,a′)ν(b,a′)`. So the image of the relation is `ν(a,b)ν(a,a′)ν(b,a′)C^{(p)}(a,b,a′) − C^{(1)}(a,b,a′) = 0`: for
`(c, c′, c)`, `c ∼ c′`: `A_{cc′}μ_c·r_ct_{cc′} = (λ_c/t_{cc′})(λ_cr_c)^{−1}r_ct_{cc′} = 1`; for `(k, W, k)`: `B_kμ_k·r_ku_k =
(λ_k/u_k)(λ_kr_k)^{−1}r_ku_k = 1`; otherwise both `C` are `0`. *Inverse.* `G_p: A_p → A_1 ⊗ S`, generators to the inverse unit
multiples, respects the relations of `A_p` by the same identities read backwards (e.g. (A4): `λ_c^{−1}μ_c^{−1} = r_c`; (A5)
adjacent: `A_{ab}^{−1}(x_i + x_{i+1}) = t_{ab}λ_a^{−1}x_i + t_{ba}λ_b^{−1}x_{i+1}` since `A_{ab}^{−1} = t_{ab}/λ_a = t_{ba}/λ_b`; (A6):
`(ν ν ν)^{−1}C^{(1)} = C^{(p)}`). `G_pF_p` and `F_pG_p` are the identity on generators. Each generator goes to a unit multiple
of itself, and units of `S` have `q`-degree 0, so the `q`-grading is preserved.
(b) The proof of (a) used only `ν(a,b)ν(b,a) = A_{ab}` (resp. `B_k`) and the values of `λ`, `μ`. Another admissible choice of
roots and order changes `λ` by a constant factor on each component (`λ′_c = λ_c·λ′_{ρ}` where `ρ` is the old root — the
recursion is the same), hence `A`, `B`, `μ` accordingly; in all cases each generator is multiplied by a unit.
(c) `F_p(x^δψ_{w_0}) = λ_c^ℓμ_c^ℓ x^δψ_{w_0} = r_c^{−ℓ}x^δψ_{w_0}` (all `ℓ` letters of `ψ_{w_0}` are crossings of colour `c`, and
`x^δ` has `ℓ` dots of colour `c`); factors of different runs act on disjoint positions. For a reduced word of a permutation
`d`, every pair of strands inverted by `d` crosses exactly once, the strand that starts on the left being on the left before
the crossing, and no other pair crosses (38 Lemma 38.0(b), standard); as `ν` depends only on the two labels in that order,
the scalar of `ψ_d` is the product over the inverted pairs, for any reduced word. The same for `ψ_{w^t}`, all of whose
crossings are of equal colours. With (c) for `g_s`, `g_t`: `F_p(g_sψ_dψ_{w^t}g_t) = m_D(p)·g_sψ_dψ_{w^t}g_t`.
(d) `F` sends each generator `y` to `m_y·y` with `m_y` a Laurent monomial; homogeneity of `F` for the grading `deg_T` on the
source means `deg_T(y) = deg(m_y) + deg(y)`. Compute with `deg λ_c = δ_ρ − δ_c` (induction along the tree:
`deg(t_{c′c}/t_{cc′}) = δ_c − δ_{c′}`): dot `2q + δ_c + δ_ρ − δ_c = 2q + δ_ρ`; same-colour crossing `(−2q + σ_c) − (δ_ρ − δ_c) −
(σ_c + δ_c) = −2q − δ_ρ`; adjacent crossing carrying `A_{cc′}`: `(q + ε) + (δ_ρ − δ_c) − (2ε − δ_c) = q + δ_ρ − ε`, the other
orientation `q + ε`; black `k` left of red `k` (carrying `B_k`): `q + δ_ρ − ε_{kW}`, the other order `q + ε_{kW}`; every other
crossing `0`. These are exactly `n(y)(q + ½δ_ρ) + J`: for dots and same-colour crossings `J = 0`; a crossing carrying `A_{cc′}`
(left `c < c′`) lowers `N_e` by one (`J = ½δ_ρ − ε_e`), the other orientation raises it (`J = ε_e − ½δ_ρ`); likewise for red; other
crossings change no `N_e`. `J` is additive along products (it is a difference `f(s) − f(t)`), so `deg_T` is a grading of
`A_1 ⊗ R^±` (`F` is an isomorphism and `A_{R^±}` is graded) and `F` is homogeneous. For the consequence: let `y` be homogeneous
of multidegree `d`, `F^{−1}(y) = Σ_i a_i ⊗ m_i` with `a_i` distinct basis diagrams (all from `s` to `t`) and `m_i` Laurent
polynomials. Every monomial term `a_i ⊗ m` has `deg_T = n(a_i)(q + ½δ_ρ) + J(s,t) + deg m = d`; parameters have no `q`-component,
so `n(a_i)` is the `q`-component of `d` for all `i`, and then `deg m` is the same for all terms; the degrees of the parameters are
linearly independent over `ℤ` on a tree (CONVENTIONS §4; a direct check: a relation among `σ_c + δ_c`, `2ε_e − δ_c`,
`2ε_{kW} − δ_k` forces the coefficients of the `r`, `u` to vanish and those of the `t` to form a divergence-free antisymmetric
flow on the edges, which is 0 on a forest), so `m` is one monomial up to an integer. The last sentence is 21 Remark 1.1
[proved in 21, refereed R21] and the fact that `F_p` multiplies generators by scalars of degree 0. ∎

*Remarks.* (1) The theorem needs no root of any parameter, works over any commutative ring (no characteristic assumption),
and only the parameters that occur in some relation of the block need to be units (for the others the statement is empty);
I state it with all of them for simplicity. (2) `F_p` does **not** in general commute with the flips `⋆` of `A_1` and `A_p`
(it does iff `ν(a,b) = ν(b,a)` on every pair, which needs square roots of the `A`, `B`); nevertheless it preserves the
self-dual normalisation, because the self-dual shift of an indecomposable is the one with `Ψ`-invariant class (30 Thm
30.1(d′)) and `F_p` maps `[A_1e(s)⟨k⟩]` to `[A_pe(s)⟨k⟩]`, so it commutes with the maps `κ` of 30 to `𝕍_0` (Corollary 40.6).
(3) On a graph with a cycle, the product of the ratios `t_{cc′}/t_{c′c}` around the cycle is a monomial of multidegree 0 (the
flow argument in (d) fails exactly there), and no rescaling of this form changes it.

### 3.3 Consequences: transport of the resolutions

**Corollary 40.6 (transport of structure) [proved here].** Let `κ` be a field of characteristic 0 (the first two sentences
of the conclusion hold over any field), `p, p′` non-zero points and
`Θ := F_{p′}∘F_p^{−1}: A_p → A_{p′}` (Theorem 40.5 over `S = κ`). For an `A_p`-module `M` let `Θ_*M` be `M` with `a′·m :=
Θ^{−1}(a′)m`. Then `Θ_*` is an isomorphism of categories of graded modules, preserving shifts, projectivity, exactness and
minimality; `Θ_*(A_pg) ≅ A_{p′}Θ(g)` (`m ↦ Θ(m)`), under which right multiplication by `a` becomes right multiplication by
`Θ(a)`; `Θ_*(P′_b) ≅ P′_b` for every `b ∈ 𝔹_0`; `Θ_*(L_p) ≅ L_{p′}` (the cups, graded by `e(s_c)` in degree 0). Hence if
`X` is the minimal resolution of `L_p` with components right multiplication by `a_{xy}`, then the complex with the same
summands and components `Θ(a_{xy})` is the minimal resolution of `L_{p′}`; and `Θ(B_p) = B_{p′}` for the basic algebras of
Theorem 40.1 built with `g_b` and `Θ(g_b)`.
*Proof.* Everything except the last three identifications is formal for restriction of scalars along an isomorphism.
`Θ_*(A_pg) → A_{p′}Θ(g)`, `m ↦ Θ(m)`, is `A_{p′}`-linear and bijective, graded (Theorem 40.5(a)). *Self-dual types:* `Θ_*`
induces a `ℤ[q^{±1}]`-linear isomorphism of split Grothendieck groups sending `[A_pe(s)]` to `[A_{p′}e(s)]` (`Θ(e(s)) = e(s)`),
hence commuting with the maps `κ` of 30 Thm 30.1(b) (determined by these values); an indecomposable is determined by its
class (`K_0` is free on the indecomposables up to shift), so `Θ_*(P′_b)` is the indecomposable with class `b`, i.e. `P′_b`.
*Cup:* `Θ_*(L_p)` is simple and killed by `Γ_+ + Γ_−` (the generating idempotents are fixed by `Θ`), so it is the cup up to
shift (24 Prop. 24.1); `e(s_c)Θ_*(L_p) = e(s_c)L_p` sits in degree 0. ∎
[after R40, R40 §3.2: uniqueness can also be transported from `p` instead of invoking 24 Prop. 24.1 at `p′` — `Θ_*` is a
bijection between the simple modules killed by `Γ_+ + Γ_−` at the two points; this is what justifies "no literature
invoked at `p`" in Cor. 40.7(a).]

**Corollary 40.7 (every non-zero point; the Laurent ring) [proved here].**
(a) *`D_6 ω_1`.* Let `X` be the complex of `checks/36_data/kosz_D6_w1.json.gz` at `p = 1` (the minimal resolution over `ℚ`,
    hence over every field `κ ⊇ ℚ` by base change: R36's verdict). For every field `κ ⊇ ℚ` and non-zero point `p`, the
    complex with the same summands and components `c·m_{TU}(p)·Φ^{(p)}_{TU}` (36's notation; `m_{TU}(p) = m_D(p)` of Theorem
    40.5(c) for the arrow's coset) is the minimal resolution of the cup over `A_p`. This is Cor. 36.7; here it follows from
    Corollary 40.6 with `Θ = F_p` and Theorem 40.5(c), with no literature invoked at `p`. The same applies to the
    parameters-1 file `kosz26p1_A5_w3.json(.gz)` (superseded by the Laurent file, see (c)) [after R40, E6: **with that
    file's weaker status** — transport presupposes that the file is the minimal resolution at `p = 1`, and its `d² = 0` was
    re-checked by a referee only on R26's 300-source sample (the full check is the author's; 26 §7.1′); so the
    transported statement for `sl_6 ω_3` is as good as that sample check and no better. Harmless: the Laurent file
    `kosz26L_A5_w3.json.gz` of (c) supersedes it].
(b) *Over the Laurent ring, by transport.* Let `S` be a commutative `ℚ`-algebra and `p` a unit point of `S` (e.g.
    `S = ℚ[params^{±1}]`, `p` generic). Then `F_{p*}(X ⊗_ℚ S)` (components `c·m_{TU}(p)Φ_{TU}`) is a complex of finitely
    generated projective `A_p`-modules, exact in positive degrees, with `H_0 = L_S := F_{p*}(L_1 ⊗_ℚ S)`; `L_S` is a free
    `S`-module in each state and degree, and for every ring map `S → κ` to a field, `L_S ⊗_S κ` is the cup of `A_{p(κ)}`.
    *Proof.* `F_p: A_1 ⊗_ℚ S → A_p` is an isomorphism (Theorem 40.5), `X ⊗_ℚ S` is exact in positive degrees with `H_0 =
    L_1 ⊗ S` (`− ⊗_ℚ S` is exact), and transport along `F_p` preserves this. Fibres: `L_S ⊗_S κ = F_{p(κ)*}(L_1 ⊗_ℚ κ)`, and
    `L_1 ⊗_ℚ κ` is the cup of `A_1 ⊗ κ` (it is killed by `Γ_±`, so its composition factors are shifts of the cup, 24 Prop.
    24.1, each non-zero at `e(s_c)`; and `e(s_c)L_1 = Hom(Ae(s_c), L_1)` is one-dimensional, `L_1` being the head of the
    summand `P′_c` of `Ae(s_c)` and of no other summand, R29 §3.1, 30 Cor. 30.10(a); so there is one composition factor);
    then Corollary 40.6 over `κ`. ∎ This upgrades 36 Remark 36.8 ("not claimed: exact over `R^±`").
(c) *The seven stored Laurent files.* Let `F` be one of the stored complexes over `S = ℚ[params^{±1}]` covered by 26
    Cor. 26.16 (`kosz26_A3_w2.json`, `kosz26L_D4_w1.json.gz`, `kosz26_A4_w2.json`, `kosz26_D5_w1.json`, `kosz26_A5_w2.json`,
    `kosz26L_A5_w3.json.gz`, `kosz26L_D5_w5.json.gz`; static facts and `d² = 0` verified by R26b). Then `F` is exact in positive
    degrees over `S` itself, and `H_0(F)` is projective over `S` in each state and degree, with fibre the cup at every point.
    **[after R40, E4 — scope]** (c) does **not** use Theorem 40.5: it is 26 Cor. 26.16 at every prime plus Lemma 40.7′.
    `S` is the Laurent ring **over `ℚ`**; nothing is claimed over `ℤ[params^{±1}]` (the coefficients `c_{xy}` are rational and
    the literature is in characteristic 0). (c) is conditional exactly as 26.16 is: on the literature behind Theorem 40.1,
    on (F1)–(F4) and `[q¹]C′ ≤ 1` for these files (computed), on the static facts (s1)–(s6) as verified by R26b for exactly
    these seven files, and on the correctness of klrw's products (the one computational input not reproduced outside klrw;
    R26b). For `D_6 ω_1` the corresponding statement is (b), over every commutative `ℚ`-algebra with unit parameters, by
    Theorem 40.5 from R36's verdict at `p = 1` (whose `d² = 0` check does not use klrw's products, §4.4). R40 §3.3
    confirms (a)–(c) and Lemma 40.7′.
    *Proof.* For a state `s` and a degree `d`, `e(s)F_{•,d}` is a bounded complex (`h ∈ [0, 2N]`) of finitely generated
    projective `S`-modules (`e(s)(A_Sg_T)_d` is a direct summand of the finite free `e(s)(A_S)_de(s_T)`; the differential is
    right multiplication, so it preserves `s` and `d`). For every prime `𝔭` of `S`, `e(s)F_{•,d} ⊗ κ(𝔭)` is the specialisation at
    the point `p_𝔭 ∈ (κ(𝔭)^×)^m`, `κ(𝔭) ⊇ ℚ`, which is exact in positive degrees by 26 Cor. 26.16. Apply the following lemma. ∎
    **Lemma 40.7′ (fibrewise exactness) [proved here; standard].** Let `S` be Noetherian and `0 → C_n → ⋯ → C_0` a complex of
    finitely generated projective `S`-modules with `H_i(C ⊗_S κ(𝔭)) = 0` for all `i ≥ 1` and all primes `𝔭`. Then `H_i(C) = 0`
    for `i ≥ 1`, `H_0(C)` is finitely generated projective, and `H_0(C) ⊗ κ(𝔭) = H_0(C ⊗ κ(𝔭))`.
    *Proof.* Induction on `n`; `n = 0` is trivial. `d_n ⊗ κ(𝔭)` is injective for every `𝔭`. Over the local ring `S_𝔭`, `C_n`,
    `C_{n−1}` are free of finite rank and some maximal minor of `d_n` is non-zero modulo `𝔭`, hence a unit: `d_n` is split
    injective over `S_𝔭` with free cokernel. So `d_n` is injective and `Q := coker d_n` is finitely generated and locally free,
    hence projective, and `0 → C_n → C_{n−1} → Q → 0` splits, so `Q ⊗ κ(𝔭) = coker(d_n ⊗ κ(𝔭))`. The complex
    `0 → Q → C_{n−2} → ⋯ → C_0` has the same homology as `C` in degrees `≤ n−1`, and so do its fibres (since `d_n ⊗ κ(𝔭)` is
    injective); apply induction. ∎
    So, as far as exactness goes, the stored Laurent complexes are resolutions over the Laurent ring itself, not only at
    its points. Minimality over a ring is not defined; every specialisation is minimal.

*What holds over other rings.* Theorem 40.5 holds over any commutative ring in which the parameters are units, in any
characteristic. Nothing is claimed about resolutions outside `ℚ`-algebras: the stored complexes have rational coefficients,
and the literature behind Theorem 40.1 is in characteristic 0. Over the polynomial ring `R` no rescaling exists (the
parameters can vanish independently), and 20 found torsion there.

### 3.4 The remark in `CONVENTIONS.md` §1 and 21 Remark 1.2

*`CONVENTIONS.md` §1, "Are `t_{cc′}` and `t_{c′c}` related?" (unrefereed).* **Correct as written.** With new generators
`x̃ = λ_cx`, `ψ̃ = μ_cψ` (equal colours) and the adjacent / red–black crossings scaled so that a bigon is multiplied by
`A_{cc′}` / `B_c`, the relations become those with `r̃_c = λ_cμ_cr_c`, `t̃_{cc′} = A_{cc′}t_{cc′}/λ_c`, `ũ_c = B_cu_c/λ_c`, and the
braid defects change by `μ_cA_{cc′}`, `μ_cB_c` — I re-derived each; `t̃_{cc′}/t̃_{c′c} = (λ_{c′}/λ_c)t_{cc′}/t_{c′c}`; the choice from
a root outwards is Theorem 40.5's. The conclusion "over a ring in which the parameters are invertible, the algebras for all
values of the parameters are isomorphic" is Theorem 40.5(a). Imprecisions (none changes a result): (i) the remark does not
say that crossings of non-adjacent colours and of a black strand with a red strand of another colour are left unscaled (or
scaled with product 1) — implicit; (ii) it does not say what happens to the gradings: only the `q`-grading is preserved, the
multigrading only in the transported form of Theorem 40.5(d); (iii) "on a diagram with a cycle the product of the ratios
around the cycle would be an invariant": it is invariant under rescalings of this form (Remark (3) after Theorem 40.5); that
it is an invariant of the algebra up to isomorphism is not shown (irrelevant for Dynkin diagrams).
*21 Remark 1.2 and 24 §1.1* (refereed): the isomorphism is described as "homogeneous for the full multigrading". At a point
there is no multigrading, and over the Laurent ring the isomorphism is homogeneous only for the transported grading
`deg_T` of the source (Theorem 40.5(d)) — a wording slip, no consequence (every use is through the `q`-grading).

### 3.5 Tests of Theorem 40.5 [computed]

Script `checks/40_rescale.py` (own code; imports only `checks/alg.py`, the klrw interface; klrw over `ℤ[r, t, u]` with
**all parameters kept** as variables, no `patches.py`). For a case (Cartan type, black multiset, red labels, root) it
enumerates **every** state and every relation instance of 01 Def. A.1′ on it — (A2) every far pair, (A3) every dot away from
a crossing, (A4) both equations, (A5), (A6) on every triple with at most one red strand — and
* `selftest`: checks the relations of `A_R` with their parameters (validates the relation list against klrw, defect signs
  included), and the run idempotents `(x_1ψ_1)² = r·x_1ψ_1`, `(x_1²x_2ψ_1ψ_2ψ_1)² = r³·x_1²x_2ψ_1ψ_2ψ_1`;
* `image`: checks that the image under `F_p` of every relation of `A_1` is `0` in `A_R` (Laurent scalars, one common monomial
  cleared — a non-zero-divisor on the free `R`-module `A_R`), i.e. Theorem 40.5(a) at the generic unit point;
* controls with `image`: `ratio` (edge ratio inverted in `λ`), `B` (`B_k = 1/u_k`), `mu` (`μ_c = 1/r_c`), `sign`
  (`ν(c,c) = −μ_c`) must fail wherever they are not vacuous; `split` (the other orientation carries `A`, `B`) must pass.
All runs under the watchdog, logs `checks/40_logs/rescale_<case>_<mode>.log`, each ending "# watchdog: exit 0" (3–4 s each;
`rescale_A3b_selftest.log` contains two identical runs, the first by hand, the second from the batch
`40_parts/run_rescale.sh` in the scratchpad).

| case | type | black | red labels | root | states | selftest | image | ratio | B | mu | sign | split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D4a | `D_4` | 1 2 3 4 (trivalent node with all neighbours) | `W1` | 2 | 120 | 3120/0 | **3120/0** | 144 fail | 48 fail | vacuous | vacuous | pass |
| D4b | `D_4` | 2 1 2 | `W2` (red on the trivalent node) | 3 | 12 | 186/0 | **180/0** | 14 fail | 14 fail | 16 fail | 16 fail | pass |
| D4c | `D_4` | 2 4 2 | `W1 W3` | 1 | 30 | 579/0 | **567/0** | 24 fail | vacuous | 27 fail | 27 fail | pass |
| A3a | `A_3` | 1 2 1 3 | `W2` | 1 | 60 | 1584/0 | **1560/0** | 72 fail | 24 fail | vacuous | 54 fail | pass |
| A3b | `A_3` | 2 2 2 (run of 3) | `W2` | 1 | 4 | 68/0 | **60/0** | vacuous | 8 fail | 14 fail | 14 fail | pass |
| A2c | `A_2` | 1 2 | `W1 W2` (the `sl_3` cup block) | 2 | 12 | 110/0 | **110/0** | — | — | — | — | — |

("`n/0`" = instances passed / failed; "vacuous" = the control changes no scalar that occurs: no equal colours in D4a, so
`μ` never enters; `λ_1 = 1` at the root in A3a and D4c; no adjacent pair in A3b.) Every control is detected in at least
two cases; the positive control passes everywhere. The trivalent node is covered by D4a (all three edges at node 2, and the
red strand at a leaf with `λ_1 ≠ 1`, so `B_1 = λ_1/u_1` is tested) and D4b (red strand *on* the trivalent node, defects
`(2,1,2)` and `(2,W2,2)`, with `λ_2 ≠ 1`). Prediction recorded before the runs (in the docstring of the script and the plan
of this file): `image` passes everywhere, controls fail where not vacuous — held.
[after R40, E8] A reader of the logs alone should know that the five vacuous negative controls (`rescale_A3a_ctl_mu`,
`rescale_D4a_ctl_mu`, `rescale_D4a_ctl_sign`, `rescale_A3b_ctl_ratio`, `rescale_D4c_ctl_B`) end in "RESULT: PASS", because
the control changes no scalar that occurs there; the table above records them as vacuous, and R40 §4.4 re-derived each
vacuity. (R40 suggested that the script print "vacuous"; not done, since this revision edits no script.) This test does
not cover Theorem 40.5(c); the referee's independent test does (§7′).

*The transported grading (Theorem 40.5(d))* [computed, pure combinatorics, mode `grading` of the same script, run
18:30–18:31]: for 40 random words (crossings and dots, length 1–6) read from **every** state of each of the six cases, the
multidegree of the scalar `m_w` of `F(w) = m_w·w` plus that of `w` equals `n(w)(q + ½δ_ρ) + J(s,t)`: 4800, 480, 1200, 2400,
160, 480 words (D4a, D4b, D4c, A3a, A3b, A2c), all pass (logs `rescale_<case>_grading.log`, "exit 0"); control `J0` (the
term `J` dropped) fails at 2390 / 4800 (D4a) and 1233 / 2400 (A3a). A first version of this mode compared `{}` with
`{q: 0}` and reported spurious failures; its logs are kept as `rescale_*_grading_v1_bug.log`.

## 4. The explicit form of the resolution (task C)

### 4.1 Ingredients (recalled, with their status)

* **Runs, divided powers** (26 Def. 26.1 [refereed R26]). A run of a state `s` is a maximal block `c^k` of equal adjacent
  black letters; `N_s = Σ_runs k(k−1)/2`; `g_s := Π_runs e_{c,k}` with `e_{c,k} = r_c^{−ℓ}x^δψ_{w_0}` the divided-power idempotent
  (`k = 2`: `r_c^{−1}x_iψ_i`; [after R40] `δ = (k−1, …, 1, 0)`, not an arbitrary monomial — Theorem 40.5(c)); `P′_s := Ag_s⟨N_s⟩`, `Ae(s) ≅ P′_s ⊗ F_s` (`F_s` = product of balanced quantum factorials).
* **The series** `G_{st}(q) := dim_q Hom(P′_s, P′_t) = Σ_D q^{δ(D)}H_D(q)` over the double cosets `D = S_tdS_s` of
  colour-preserving bijections `s → t` (reds fixed), `d` run-minimal, `δ(D) = deg ψ_d − N_s − N_t + 2N_d`,
  `H_D ∈ 1 + q²ℕ[[q²]]` (26 Lemmas 26.1, 26.2 [proved, refereed R26]) — **pure combinatorics of the two states**.
* **Whole states** (26 Prop. 26.2, Lemma 26.4 [R26]; 30 Remark (iii) after Cor. 30.10 [R30]). `s` is whole iff
  `[q⁰]G_ss = 1` iff `δ(D) > 0` for every self double coset `D ≠ S_s`; then `P′_s` is indecomposable and self-dual, its class
  `m_s` lies in `𝔹_0`, and conversely every `b ∈ 𝔹_0` of the form `m_s` is a whole type. Two whole states give the same
  type iff `[q⁰]G_{st} ≠ 0` (26 Prop. 26.3 [R26], uses positivity). *Whole type* = a type `b = m_s` with `s` whole.
* **Push–pull elements** (32 §2 [R32]; 38 §0 [R38]). For a double coset `D: s → t`: `Φ_D := g_sψ_dψ_{w^t}g_t` (`w^t` the
  reversal of the blocks inside the runs of `t`). `Φ_D ≠ 0` for every `D`, same-colour inversions allowed (38 Prop. 38.7
  [proved, refereed R38]); as a map `P′_s → P′_t` it has degree `δ(D)` (38 Lemma 38.1(c)); its operator on `M_s =
  V_s^{S_s}` (the run-symmetric polynomials in the faithful polynomial representation) has the non-zero coefficient
  `r^{f_t}top(d)/e_K` at the class `[d]` and is supported on classes in double cosets `≼ D` (Bruhat order of the
  run-minimal representatives; 38 Lemma 38.1(a),(b) [R38]).
* **Leading states** (29 Conj. 29.A; 33 Thm 33.0 [proved modulo literature, refereed R33]). For a label
  `L = (γ, γ′, π)` (`π` a Kostant partition of `ν − γ − γ′`) the state `s(L) = a_π W_L b_γ W_R c_{γ′}` (`a_π` the
  Kleshchev–Ram word of `π` with each repeated root block divided letter by letter, `b_γ`, `c_{γ′}` reduced paths in the
  crystals of `V(ω)`, `V(ω*)`; 29 §2, Lemma 29.4(a)) satisfies
  `[P′_{s(L)}] = b_{U(L)} + Σ_{L′ ◁ L} c_{LL′}b_{U(L′)}` with `L ↦ U(L)` a bijection onto the types — **for Kleshchev–Ram's
  natural order in every minuscule case** (33.0(b)(ii)), for **every** order in types A, `D_n ω_1`, `D_4–D_6`, `E_6`
  (33.0(b)(i)), and, by certified computation, every order in `D_7`, `D_8` spin, `E_7 ω_7` (33.0(c)).

### 4.2 Push–pull bases (a small extension of 38 Cor. 38.7′)

**Lemma 40.8 [proved here, from 26 Lemma 26.2 and 38 Lemma 38.1; mostly a reorganisation of refereed statements].**
*Attribution:* the `B_1` clause of (b) is 38 Cor. 38.7′ with `k = 1` [R38] (positivity excludes `δ ≤ 0` between distinct
whole types); the `B_2(T,U)` clause is 37 Lemma 37.0 with 37 Prop. 37.2(a), whose hypothesis `det N ≠ 0` is 38's
triangularity [R37, R38]; (c) is 37 Thm 37.3′ (one arrow per pair) and Rule 32.8 (`T = V`) written for any number of
`δ = 1` cosets. New here: the relaxation `δ ≥ k − 1` in (a) (used in §4.3 at source states with `δ = 0` cosets) and the
observation that none of this needs `[q¹]C′ ≤ 1`. Let `κ ⊇ ℚ`, `p` a non-zero point.
(a) Let `s, t` be states and `k` an integer such that every double coset `D: s → t` has `δ(D) ≥ k − 1`. Then
    `{Φ_D : δ(D) = k}` is a basis of `Hom(P′_s, P′_t)_k`. (38 Cor. 38.7′ is the case "all `δ ≥ k`".)
(b) For whole types `T ≠ U` with whole states `s = s_T`, `t = s_U`: every `D: s → t` has `δ(D) ≥ 1`;
    `B_1(T,U)` has the basis `{Φ_D : δ(D) = 1}` and `B_2(T,U)` the basis `{Φ_D : δ(D) = 2}`; so `[q¹]C′_{TU}` is the number of
    `δ = 1` cosets. `B_1(T,T) = 0`, and `B_2(T,T)` has the basis of 38 Thm 38.2 (`{e_1(R)g_T} ∪ {Ψ_D : δ(D) = 2}`).
(c) Let `T, V` be whole types and suppose every type `U` with `B_1(T,U) ≠ 0 ≠ B_1(U,V)` is whole. Write the products
    `Φ_{D_1}Φ_{D_2}` (`D_1: s_T → s_U`, `D_2: s_U → s_V`, `δ = 1`) in the basis of (b). The coordinates are obtained by solving a
    triangular system with non-zero diagonal from the coefficients of the operators of `Φ_{D_1}Φ_{D_2}` on `M_{s_T}` at the
    classes `[d′]` of the `δ = 2` cosets `D′: s_T → s_V` (and, if `T = V`, at the identity class); hence
    `R(T, V) = ker(⊕_U B_1(T,U) ⊗ B_1(U,V) → B_2(T,V))` is computed from the states alone (operators in the polynomial
    representation, no product in `A` and no `[q¹]C′ ≤ 1`).
*Proof.* (a) By 26 Lemma 26.2, `dim Hom(P′_s, P′_t)_k = Σ_D [q^{k−δ(D)}]H_D`. Since `H_D ∈ 1 + q²ℕ[[q²]]`, a coset with
`δ(D) = k−1` contributes `[q¹]H_D = 0`, a coset with `δ(D) = k` contributes 1, and cosets with `δ(D) > k` contribute 0; so the
dimension is `#{δ(D) = k}`. Each `Φ_D` with `δ(D) = k` lies in `Hom(P′_s, P′_t)_k` (38 Lemma 38.1(c)). Independence: if
`Σ β_DΦ_D = 0` with some `β_D ≠ 0`, take `D` maximal for `≼` among those; the classes of `Φ_{D′}` lie in cosets `≼ D′`
(38.1(b)), so no `D′ ≠ D` with `β_{D′} ≠ 0` contributes to the class `[d]` (that would need `D ≼ D′`, against maximality); the
coefficient of `[d]` is `β_D r^{f_t}top(d)/e_K ≠ 0` (38.1(a)) — a contradiction (the class coefficients are unique, 38 §0).
(b) `C′_{TU} = G_{st}` (the balanced normalisation of whole states is the self-dual one, §2.4), which lies in `qℕ[[q]]` for
`T ≠ U` (30 Cor. 30.8(a)); as `G_{st} = Σ_D q^{δ(D)}H_D` with non-negative coefficients and `H_D(0) = 1`, every `δ(D) ≥ 1`. Apply
(a) with `k = 1, 2`. `B_1(T,T) = 0`: for `s = t` every `δ(D)` is even (26 Lemma 26.4: `δ(D) ≡ deg ψ_d + 2N_s`, and all bijections
`s → s` have the parity of the identity). The last clause is 38 Thm 38.2 [refereed R38].
(c) Let `Y := Φ_{D_1}Φ_{D_2} = Σ_{D′} x_{D′}Φ_{D′} (+ Σ_R y_R e_1(R)g_T if T = V)`. For each `δ = 2` coset `D″` (`≠ S_s` if `T = V`) take the
coefficient of the class `[d″]`: `c_{[d″]}(Y) = Σ_{D′} x_{D′}c_{[d″]}(Φ_{D′})` (the run sums act by multiplication, identity class
only). The matrix `N_{D″D′} = c_{[d″]}(Φ_{D′})` vanishes unless `D″ ≼ D′` and has non-zero diagonal (38.1(a),(b)), so it is
invertible and the `x` are determined; for `T = V` the identity-class coefficient then gives `Σ_R y_Re_1(R) = c_{[e]}(Y) −
Σ x_{D′}c_{[e]}(Ψ_{D′})`, and the `e_1(R)` are linearly independent. Relations among elements of `g_TAg_V` are relations among
their operators (faithfulness, 01 Thm A.5(v) [R01] [after R40, E7: 01 Thm A.5(v) is stated over `R = ℤ[r, t, u]`; at a
non-zero point over a field, faithfulness follows from the same leading-term argument over `κ(y)`, which needs the
parameters non-zero, or by transport along Theorem 40.5 — the polynomial representation at `p` pulls back to a rescaled
polynomial representation at `1`, faithful by R36's reading of 01's proof (R40 §5.1)]; an element of `g_TAg_V` is determined by its action on `M_{s_T} =
V_{s_T}·g_T`). The operators of words are explicit (01 Def. A.2; 38 Lemma 38.0). ∎
*Consequences.* (1) **Between whole types (F5) is not needed for an explicit description**: the components of the
differential are linear combinations of the `Φ_D`, `δ(D) = 1`. (2) 37 Thm 37.3′ (one arrow per pair, hypothesis (H-b)
`[q¹]C′ = 1`) is the special case of (c) with one `δ = 1` coset per pair; after R38 its (H-c), (H-d) are theorems, so 37's rule
holds under (H-a) (positivity, a theorem) and (H-b) alone, and (c) removes (H-b) [after R40, E8: for the computation of
the kernel `R(T, V)` in push–pull bases of any size; 37's local *sign* rule, stated for one arrow per middle, still has
(H-b)]. (3) Rule 32.8 in **full-operator form** —
`D(T)` = the linear relations among the operators of the 2-cycles on `M_{s_T}` — is the case `T = V` of (c) and a theorem at
every whole type with whole neighbours (no (F5), no computed `Φ ≠ 0`); in **identity-component form** it needs (HI) at the
type (38 Thm 38.4 [R38]), and (HI) fails in `E_7 ω_7` (R38 §3.10).

### 4.3 Theorem 40.9 (the explicit form, as far as it is established)

Setting of Theorem 40.1. Write `T, U, V` for types, `s_T` for a whole state of a whole type.

**(i) For every minuscule pair [theorem, modulo the literature of §2.6, and 33's literature for (i-3)]:**
* (i-1) **Terms.** For any primitive idempotents `g_b` and offsets `o_b` with `Ag_b⟨o_b⟩ ≅ P′_b`:
  `P_h = ⊕_b Ag_b⟨o_b + h⟩ ⊗ K_h(b)`, the differential being right multiplication by elements of
  `B_1(b,b′) = (g_bAg_{b′})_{1+o_b−o_{b′}}` as in Theorem 40.1(4); `Σ_h dim K_h(b)(−q)^h` from the canonical basis (40.1(6)).
* (i-2) **Whole types.** For a whole type one may take `g_T = g_{s_T}` (divided-power idempotents of a whole state),
  `o_T = N_{s_T}`; wholeness and equality of types are decided by the series `G` (combinatorics of states).
* (i-3) **Leading states.** Every type `b` occurs exactly once (in degree 0) in `P′_{s(L)}` for its label `L` in
  Kleshchev–Ram's natural order, all other summands being types of earlier labels (33.0(b)(ii)); so `g_b` can be cut from
  `g_{s(L)}` by subtracting idempotents of earlier types — explicit in the multiplicity-free situation of the (H1) row of
  (ii).
* (i-4) **Arrows between whole types.** `B_1(T,U)` has the basis `{Φ_D: D: s_T → s_U, δ(D) = 1}` (Lemma 40.8(b)); every
  component of `d` from a whole `T` to a whole `U` is `Σ_D c_DΦ_D`, `c_D ∈ κ`.
* (i-5) **Relations at whole triples.** `R(T,V)` (`T, V` whole, all middles whole) is computed from the states (Lemma 40.8(c)).
* *Not in (i):* explicit idempotents at complement types; the maps into and out of complement types; the coefficients
  `c_D` of `d` (they are the coordinates of the Koszul vectors, obtained by linear algebra from `R`, with no closed formula).

**(ii) Theorems under hypotheses that are finite checks in a given case:**

| hypothesis (finite check) | what it gives | proved where | verified in |
|---|---|---|---|
| **(W)** every type is whole (number of whole-state classes = `dim 𝕍_0`) | the whole resolution is explicit: `P_h = ⊕_T Ag_{s_T}⟨N_{s_T}+h⟩ ⊗ K_h(T)`, components `Σ_D c_DΦ_D`, `R` from the states, `K_h` by linear algebra; no product in `A` needed | (i-1)–(i-5) | `sl_4 ω_2` (34), `D_4 ω_1` (124), `sl_5 ω_2` (143), `D_5 ω_1` (449), `sl_6 ω_2` (561), `D_6 ω_1` (1624) (26 §1.4, R26; R36). **Fails** in `sl_6 ω_3` (117 complements), `D_5 ω_5` (76), `sl_7 ω_3` (1278), `D_6 ω_6` (10 184), `E_6 ω_1`, `sl_8 ω_4` (26 §1.4, 29) |
| **(H1)** of 35 Thm 35.2 at a complement `T`: a state `x` with `m_x = b_T + Σ_{V∈S}b_V`, each once, in degree 0; (H2) with R35's E3 (all summands of each `P′_{s_V}` in degree 0) | the idempotent `g_T = g_x − Σ_V a_Vb_V/λ_V` (`a_V`, `b_V` push–pull sandwiches of `δ = 0` cosets, `λ_V ∈ κ^×`), unique and choice-free; `λ_V` by the closed Gysin formula when `ncc(d_V) = 0` | 35 Thm 35.2 (theorem modulo 30.1(d′) for whole summands; at complement summands existence of a non-zero sandwich now follows from 38 Cor. 38.7′ (R38 consequence (iv)), *which* coset is a finite check) | `sl_6 ω_3` 117/117 (R35 own code; klrw element level 70), `D_5 ω_5` 76/76 (blind, R35 battery; klrw 38), the `D_6 ω_6` cover (`λ` reproduced by R35). **R35 is not finished: provisional.** |
| maps at complement types: source states `x ∋ T`, `t ∋ U` all of whose summands sit in degree 0 (e.g. (H1); a finite check on `G_{xx}`, `G_{tt}`) | then every coset `x → t` has `δ ≥ 0`, so `{Φ_D : δ(D) = 1}` is a basis of `Hom(P′_x, P′_t)_1` (Lemma 40.8(a), `k = 1`; 38 Cor. 38.7′ when no `δ = 0` coset) and `B_1(T,U)` is spanned by the sandwiches `g_TΦ_Dg_U`; which sandwiches vanish: kernel of an explicit matrix (38 Prop. 38.9, with R38's added hypothesis: adjacent summands whole) | Lemma 40.8(a); 38 [R38]; 35 Prop. 35.4 [R35 provisional] | every complement arrow of `sl_6 ω_3` (2246) and `D_5 ω_5` (1970) has a non-zero sandwich (35; R35) |
| **(HI)** at a whole type (every `δ = 2` self coset self-inverse) | Rule 32.8 in identity-component form (`D(T)` = kernel of explicit rational functions) | 38 Thm 38.4 [R38] | every whole class of twelve cases incl. `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4` (38 §1.4, R38 rescan). **False** at whole states of `E_7 ω_7` (R38 §3.10) |
| `[q¹]C′_{TU} ≤ 1` at the arrows used | statements naming "the" arrow `α_{TU}` (32 Lemma 32.1, 37 Thm 37.3′ (H-b), 38 Prop. 38.8) — **not needed** for (i)/(W) by Lemma 40.8 | — | all arrows of the seven stored cases and `D_6 ω_1`; all of `sl_7 ω_3` (38); 53 501 arrows sampled in threshold cases, no counterexample (R38 §3.9) |
| self-dual idempotents for all types + conditions 1–4 of Lemma 26.15 | the complex is the minimal resolution (Cor. 40.4; no (F4), (F5)) | Cor. 40.4 | ~~the eight objects of §4.4~~ **[after R40, E6]** the eight objects of §4.4 were certified via 26.15/26.16 (with (F1)–(F4) computed; R26b's lemmas) and, for `D_6 ω_1`, R36 — not via Cor. 40.4; their families are self-dual and the four conditions hold there, so Cor. 40.4 also applies |

**(iii) Computed rules only (observed, not proved; used to *find* complexes, never to certify them):**
* **`λ = 1`**: the code's canonical arrow `α_{TU}` (first klrw basis element with non-zero sandwich) equals `Φ_{TU}` with
  scalar 1 — a statement about normal forms (38 §2.2: reduced to (P1)–(P3), computed); computed on every arrow of the five
  all-whole 26 cases and on all 11 526 arrows between whole types of `sl_6 ω_3` (32, R32; partly by the author's runs only),
  on samples of `D_5 ω_5`; in `D_6 ω_1` every gauge-fixing ratio was `±1` (36).
* **Rule SHORT** (35 §5): at an arrow with a complement end, the shortest `δ = 1` coset with non-zero sandwich gives the
  canonical arrow with scalar 1 (2246 arrows of `sl_6 ω_3`; R35 sample 109/109; ties at 36 arrows, R35 E4).
* **Shape rule** (31 Conj. 31.3): for `T ≠ V` with `k` two-paths, `b = [q²]C′_{TV} ∈ {0, 1, k−1, k}` and `±1` coefficients
  (seven cases; `D_6 ω_1`; 20 000 random whole pairs of `D_6 ω_6`, R37). Lemma 40.8(c) computes `R(T,V)` without it.
* **Rule G** (31): signs from `dim A_3 = [q³]C′` up to gauge (four cases); **`dim A_3 = [q³]C′`** and **`B_2 = B_1B_1`**
  (computed in the seven cases); **joint propagation** (34: each deduction proved valid, completion computed).
* `[q¹]C′ ≤ 1` in general (conjecture); 29.A for general orders in `D_n` spin, `n ≥ 9` (33 Conj. 33.C); ~~(HI) and P32.2 in
  general (**false**).~~ [after R40, E8: moved to the next line — they are refuted statements, not computed rules.]

**Refuted (not rules):** (HI) and P32.2 ("identity components suffice") in general — **false** at whole states of `E_7 ω_7`
(R38 §3.10: a `δ = 2` self double coset whose run-minimal representative has a 4-cycle; the vanishing of the identity
component that refutes P32.2 there was computed only probabilistically, 38's box at the top).

### 4.4 The established objects

Each row is a complex `X` with `X_h = ⊕_T P′_T⟨h⟩ ⊗ E_h(T)` and components (rational number) × (arrow), stored in the named
file; "is the minimal resolution" means of the cup over `A_p`, in the sense of Theorem 40.1.

| case (`G/P`, `N`) | types (whole + complement) | summands | file | statement | rests on |
|---|---|---|---|---|---|
| `sl_4 ω_2` (`Gr(2,4)`, 4) | 34 + 0 | 100 | `26_data/kosz26_A3_w2.json` | minimal resolution at every non-zero point of every field `⊇ ℚ` (26 Cor. 26.16); a resolution over `ℚ[params^{±1}]` (Cor. 40.7(c)); exact at all 180 states checked directly (R26) — **[after R40, E6] the only one of the eight with a direct exactness check at all states** | Thm 40.1's literature; ~~Cor. 40.4 /~~ 26.15–26.16 [after R40: R26b's own lemmas, checked by 26's fixer, first independent check R40; Cor. 40.4 also applies]; R26b's complete recomputation; klrw's products |
| `D_4 ω_1` (`Q⁶`, 6) | 124 + 0 | 554 | `kosz26L_D4_w1.json.gz` | ~~same~~ [after R40, E6] minimal resolution at every non-zero point of every field `⊇ ℚ` (26.16); a resolution over `ℚ[params^{±1}]` (40.7(c)); exactness follows from the certificate, not from a direct check — direct exactness was checked only at 6 sampled non-support states (author's run, 26 §8.3, log `26_logs/fibre_D4_w1.log`; not counted in R26b's and R40's summaries, see REVISION NOTES) | same |
| `sl_5 ω_2` (`Gr(2,5)`, 6) | 143 + 0 | 692 | `kosz26_A4_w2.json` | ~~same~~ [after R40, E6] minimal resolution at every non-zero point (26.16); a resolution over `ℚ[params^{±1}]` (40.7(c)); exactness from the certificate; no direct exactness check of the file | same |
| `D_5 ω_1` (`Q⁸`, 8) | 449 + 0 | 2854 | `kosz26_D5_w1.json` | ~~same~~ [after R40, E6] as for `sl_5 ω_2`; direct exactness checked only at 4 sampled non-support states (author's run, 26 §8.3, R26b) | same |
| `sl_6 ω_2` (`Gr(2,6)`, 8) | 561 + 0 | 4273 | `kosz26_A5_w2.json` | ~~same~~ [after R40, E6] as for `sl_5 ω_2`; direct exactness checked only at 4 sampled non-support states (author's run, 26 §8.3, R26b) | same |
| `sl_6 ω_3` (`Gr(3,6)`, 9) | 1003 + 117 | 12 366 | `kosz26L_A5_w3.json.gz` | ~~same~~ [after R40, E6] as for `sl_5 ω_2`; no direct exactness check of the file (the fibre run was not obtained, 26 §8.3) (complement idempotents explicit, C0–C4 verified by R26b) | same |
| `D_5 ω_5` (`OGr(5,10)`, 10) | 1554 + 76 | 20 108 | `kosz26L_D5_w5.json.gz` | ~~same~~ [after R40, E6] as for `sl_5 ω_2`; no direct exactness check of the file | same |
| `D_6 ω_1` (`Q^{10}`, 10) | 1624 + 0 | 14 020 | `36_data/kosz_D6_w1.json.gz` (parameters 1) | minimal resolution at `p = 1` over every field `⊇ ℚ` (R36); at every non-zero point with components `c·m_{TU}(p)Φ_{TU}` (36 Cor. 36.7 = Cor. 40.7(a)); a resolution over every `ℚ`-algebra with unit parameters (Cor. 40.7(b)) | Thm 40.1's literature; 26.15 (= Cor. 40.4); R36's exact `d² = 0` at all 983 942 components in its own polynomial representation (so **not** klrw: faithfulness of the polynomial representation at `p = 1`, 01 Thm A.5) and injectivity at all 9307 blocks; terms reproduced by R36 |

For the seven 26 files, "klrw's products" is the one computational input not reproduced outside klrw (R26b's verdict); R32
and R37 recomputed the relation spaces `R` of six of them in their own polynomial-representation code and found them equal
(signs included at every whole pair), which supports but does not replace a `d² = 0` check outside klrw. The five 26 cases
without complements and `D_6 ω_1` are of form (W); `sl_6 ω_3` and `D_5 ω_5` have complement idempotents of 35's form (the
(H1) row of (ii): 35's formula equals the stored idempotent at all 117 and 76 complement types).
*Terms only* (no complex): `sl_7 ω_3` (7914 types, 191 770 summands; 26 §10.2, not reproduced), `D_6 ω_6` (32 948 types,
1 666 274 summands; 29 §6.1, partly reproduced). *Nothing computed*: `E_6 ω_1`, `sl_8 ω_4`, `E_7 ω_7` beyond the whole-class
counts — but Theorem 40.1 applies to them.
[after R41] `sl_7 ω_3` is now a verified case and no longer "terms only": the complex `39_data/kosz_A6_w3.json.gz` of 39
(7914 types of which 1278 complements, 191 770 summands; refereed R39), with condition 2 of 26 Lemma 26.15 made exact at
every block by 41's certificate (refereed R41), is the minimal resolution of the cup at parameters 1 over every field of
characteristic 0, modulo R41's list — the family hypotheses and literature behind 26 Lemma 26.15, 26 Thm 26.12 and
Theorem 40.1, the classes of the complement modules `AG_T` via 39 §6 (A′), and the correctness of 41's engine at the
values nobody else computed (`R41_referee.md`, Verdict; transport to other points: 39 §4′).

## 5. The logical structure on one page (task D)

### 5.1 Dependency table

"Refereed" = one pass by a separate agent of the project. Arrows "→" read "is used by". `lit` = literature (§2.6).
[after R40: R40 checked 31 entries of this table against their sources (R40 §6.1) and found them correct except the
provenance of 26.15/26.16 and of the cover remark in 30.10, corrected below; "40: none" in the column "refereed" now reads
"R40"; struck entries are kept.]

| result | where | refereed | rests on | used by |
|---|---|---|---|---|
| presentation, signs; basis theorem over `ℤ[r,t,u]`; faithful polynomial representation | 01 Def. A.1/A.1′, Thm A.5 | R01 | own proof; Rouquier 0812.5023 Thm 3.7 via the dictionary of 01 Rem. A.5″ | everything |
| klrw = the algebra of 01 | 01 §A.2 | R01 | **computation only** | all stored complexes except `D_6 ω_1`'s `d²` (R36) |
| only the `q`-grading survives at a point | 21 Rem. 1.1 | R21 | grading table | 40.5(d) |
| `A_p ≅ A_1` for all non-zero `p` (explicit) | **40 Thm 40.5**; 36 Prop. 36.6 (`D_6`, red colour 1); 21 Rem. 1.2 (sketch); CONVENTIONS §1 (remark) | 40: ~~none~~ R40 [after R40; also tested independently, §7′]; 36 §6′: refereed here (§3.1) and in R40 §3.4; 21: R21 | relations (A0)–(A6) | 40.1(7), 40.6, 40.7; the passage to `T̃` in 25, 30 |
| `A_1 ≅ T̃` (KIHRT's algebra, some admissible `Q`; order/side conventions via `⋆`) | 21 Rem. 1.2, 24 §1.1, 30 §1.1, §1.5 | R21, R24, R30 | Webster's definitions (lit) | 24, 25, 30 |
| the cup = unique simple killed by `Γ_+ + Γ_−` | 24 Prop. 24.1 | R24 | KIHRT Lemma 7.3 (lit) | 25.6, 40.6 |
| positivity in Webster's normalisation | 24 Thm 24.2 | R24 | 1611.06541 (lit), base change | 24.6 → 25.7 (shift `2N`) |
| `A → T^+` homological epimorphism | 24 Thm 24.4 | R24, R24b | 1611.06541 Lemma 2.34, `thm:steadied`; Brundan Lemma 7.2 (lit) | 24.6, 25.6 |
| `T^±` Koszul | 24 Thm 24.5 | R24 | 1409.4461 Thm 5.5 (lit) | 24.6 |
| linearity at the types of `Irr T^±` | 24 Prop. 24.6 | R24 | 24.1, 24.2, 24.4, 24.5 | 25.7 step 3 (the shift `2N`) |
| offsets unique up to a constant per component | 24 Lemma 24.3 | R24 | — | old 26.12(b) only (**not** used by 40.1) [after R40, R40 §6.1: also 30 Cor. 30.8(c), which 40.1 does not use] |
| Serre-duality criterion | 24 Prop. 24.19 | R24b | positivity + (CY) dimensions | 25.7, 30.10(b) |
| `pd L < ∞` | 25 Prop. 25.5 (= 24 Lemma 24.23) | R25, R24b | Brundan Lemma 11.1 (lit) | 25.6 |
| self-duality `Ext^i(L,A) = 0` (`i ≠ 2N`), `Ext^{2N}(L,A) ≅ D(L)` up to shift | 25 Thm 25.6 | R25 | 25.1–25.5, 24.4, KIHRT 6.21, 7.11, 7.3, 8.3 (lit) | 25.7, 30.10 |
| (CY), length `2N`, end terms, linearity in Webster's normalisation | 25 Cor. 25.7 | R25 | 25.6, 24.2, 24.6, 24.19 | 30.10, 26.12 |
| `κ[L] = (−q)^N x` | 27 Thm 27.1(I)(b) | R27 | 30 Prop. 30.3(ii) (after R30), KIHRT Lemma 4.36 | 30.10(a),(c) |
| self-dual shifts, positivity, `B_0 = ∏κ` (**no Thm 7.4**) | 30 Thm 30.1(b),(d′), Cor. 30.8 | R30, R30b | 30 Props 30.2–30.6; KIHRT 4.16, 4.37, 4.38; WebCB 5.16, 8.10; Bao–Wang 2.9 (lit) | 40.1(1), 40.4, 40.6, 35, 38, 40.8 |
| projectives = Lusztig's canonical basis | 30 Thm 30.1(c) | R30, R30b | + Prop. 30.7′ (VV Thm 4.5, KIHRT §5, Lemma 30.7‴) (lit) | 40.1 indexing, (2) leading tensor, (6); 29.4; 33 |
| linear in the self-dual normalisation (no (F4)); `L` in degree 0; palindromic; terms = canonical-basis coefficients | 30 Cor. 30.10 | R30, R30b [after R40, E1: for (a)–(e); **the cover's leading term (the remark after 30.10): R29** (§§3.1–3.3, V12), written into 30 by the R29 fixer after R30b, re-checked in R40 §2] | 30.1, 30.8, 30.9, 25.6, 25.7, 24.19, 27.1(I)(b) | 40.1(2),(3),(5),(6) |
| linear minimal resolution of a simple ⇒ Koszul complex at its vertex | 21 Lemma 4.4; **40 Lemma 40.2** | R21; 40: ~~none~~ R40 | — | 26.12(d), 26.15, **40.1(4)** |
| graded Morita reduction | **40 Lemma 40.3** | ~~none~~ R40 | standard | 40.1(4) |
| **the abstract main theorem** | **40 Thm 40.1** | ~~none~~ R40 | 30.1, 30.8, 30.10, 25.6, 25.7, 40.2, 40.3, 40.5 [after R40, R40 §6.1: and, through 30.10 and the definition of `L`, 24 Prop. 24.1, 27 Thm 27.1(I)(b), 21 Rem. 1.2] | — |
| certificate (a complex with the right shape is the resolution) | 26 Lemma 26.15; **40 Cor. 40.4** (without (F4), (F5)) | ~~R26b; 40: none~~ [after R40, E1] 26.15: R26b's own lemma (Lemma R26b.2), checked line by line by 26's fixer; first independent check R40 §1.1, §6.1; 40.4: R40 | 26.12(a)–(c) → 40.1(1),(3) | 26.16, 36 |
| specialisation of the stored Laurent files | 26 Cor. 26.16 | ~~R26b~~ [after R40, E1] R26b's own statement (its specialisation paragraph), checked by 26's fixer; its proof re-read and confirmed in R40 §3.3, §6.1 | 26.15 + static facts (R26b) | §4.4, 40.7(c) |
| exactness over the Laurent ring | **40 Cor. 40.7(b),(c)**, Lemma 40.7′ | ~~none~~ R40 | ~~40.5, 26.16~~ [after R40, E4] (b): 40.5 (from R36's verdict at `p = 1`); (c): 26.16 + Lemma 40.7′ — **not** 40.5 | §4.4 |
| series `G`, double cosets, whole states, isomorphism criterion | 26 Lemmas 26.1, 26.2, 26.4, Props 26.2, 26.3 | R26 | basis theorem; Geck–Pfeiffer 2.1.7; positivity (26.3, "only if" of 26.2) | 32–38, 40.8 |
| `L^⊛ ≅ L`; palindromic Ext type by type | 26 Prop. 26.13; 30 Cor. 30.8(b), 30.10(a),(d) | R26b; R30 | (CY), linearity | — |
| leading-state rule (29.A) | 33 Thm 33.0 (via 29 Lemma 29.4) | R33 (29.4: R29) | KR 0909.1984, Leclerc math/0209133, BKM 1210.6900, McNamara, Papi, Rosso (lit); 30.1(b),(c) | 40.9 (i-3); 29's `D_6 ω_6` types; 35 |
| `dim B_2(T,T)` (now a basis) | 32 Lemma 32.0 → 38 Thm 38.2 | R32 → R38 | 26.2; 38.1 | 40.8(b) |
| the move: one `δ = 1` coset per arrow | 32 Lemma 32.1 | R32 | positivity **and (F5)** | 32.4, 37 (superseded by 40.8 for bases) |
| localisation rule (inversion-free moves) | 32 Prop. 32.4 | R32 | 32 Lemmas 32.A–C | 37 coordinates |
| Rule 32.8 (diagonal relations) | 32 | R32 | full-operator form: theorem (after 38.7; = 40.8(c) with `T = V`); identity-component form: + (HI) (38.4) | 34, 36 |
| top terms; `Φ_D ≠ 0` for every coset; push–pull bases in lowest degree; basis of `B_2(T,T)` | 38 Lemma 38.0, 38.1, Prop. 38.7, Cor. 38.7′, Thm 38.2 | R38 | Björner–Brenti subword/deletion properties (read by R38), Geck–Pfeiffer, 26.2, 32.C | 37, 35, 40.8 |
| identity components suffice | 38 Thm 38.4 | R38 | **(HI)** — false in `E_7 ω_7` | Rule 32.8 (identity form) |
| word independence of `Φ_{TU}` | 38 Prop. 38.8 | R38 | `[q¹]C′_{TU} = 1` | 37, 36 |
| off-diagonal relations at whole pairs | 37 Thm 37.3′ | R37 (+ R38 for (H-c),(H-d)) | (H-a) positivity, (H-b) `[q¹]C′ = 1`; 38 | 36 cross-check; generalised by 40.8(c) |
| complement idempotents; maps at complements | 35 Thm 35.2, Prop. 35.3, 35.4, Lemma 35.5, Cert. 35.6 | **R35 running (provisional verdict: theorem modulo (d′) + (H1), errors of hypotheses only)** | 30.1(d′); 38.7′ (R38 (iv)) | 26/35 complement types, 40.9 (ii) |
| which sandwiches vanish | 38 Prop. 38.9 | R38 (hypothesis added: adjacent summands whole) | 35.2 | 35 |
| `D_6 ω_1` resolution at `p = 1` | 36 §§1–4 | R36 | 26.15, 40.1's literature, computation (R36 independent) | 36.7, 40.7(a) |
| `D_6 ω_1` at every non-zero point | 36 Cor. 36.7; 40 Cor. 40.7(a) | refereed here (§3.1) and in R40 §3.4; 40: ~~none~~ R40 | 36.6 / 40.5 | — |
| shape rule; Rule G; `λ = 1`; Rule SHORT; joint propagation | 31 Conj. 31.3, 31 Rule G, 32/38 §2.2, 35 §5, 34 | R31, R32, R35, R34 | **computed** | finding complexes (36) — never certifying them |

### 5.2 Names used for different things (flagged)

* **"(F1)"**: in `README_FOR_PROVERS.md` the standing facts are (F1) basis theorem, (F2) grading, (F3) Matsumoto; in 26
  §7.1 (F1)–(F6) are the hypotheses of Thm 26.12, with (F1) = positivity of the family, (F2) = the count, (F3)/(F3′) = the
  cover, (F4) = connectivity, (F5) = `[q¹]C′ ≤ 1` with chosen arrows, (F6) = products. 01, 05, 18 use the README sense, 26–38
  the 26 sense ((F5) in 32, 37, 38 is 26's).
* **"`R`"**: the base ring `ℤ[r,t,u]` (01, CONVENTIONS); the relation space `ker(V ⊗ V → B_2)` (26, 31, 34, 37, here); `R(T,V)`
  its block; `R := Ext^{2N}_A(L, A)` (25 Thm 25.6); a run `R` (`e_1(R)`, 38); `R_s(u)` (26 Def. 26.1).
* **"`B`"**: the basic algebra `End(⊕P′)^{op}` (26, 30, here); Webster's geometric basic algebra `B^{geo}` (24 Thm 24.2,
  same algebra up to regrading per component); `B(∞)`, `B(λ)`, `B_μ` canonical bases (30; the brief's `𝔹_0` is 30's `B_0` at
  `μ = 0` — **30 writes `B_0` for the canonical basis and 26/30 Cor. 30.8 write `B_0` for the degree-0 part of the basic
  algebra**); `B_k`, `B_c` the red-bigon rescaling scalar (CONVENTIONS §1, 36, here); `B_1(T,U)` the arrow spaces.
* **"`λ`"**: the arrow scalar `α_{TU} = λ_{TU}Φ_{TU}` (31, 32, 38: "`λ = 1`"); the splitting scalar `λ_V` (35); the dot rescaling
  `λ_c` (CONVENTIONS §1, 36, here); weights `λ ∈ wt V(ω)` and label sequences `λ` (27, 30, 33).
* **"`κ`"**: the field (26, here); the map `K_0 → 𝕍` (30); KIHRT's position vector (26 (F3) note); `κ_D` (R35's arrow scalar).
* **"`N`"**: `dim G/P` (25, 30, here); `N_s` (26: the number of pairs of strands in a common run of `s`); the matrix `N`
  of 37/38.
* **"`A`"**: the algebra (everywhere); the rescaling scalar `A_{cc′}` of a bigon (CONVENTIONS §1, 36, here); `A_3` the degree-3
  part of the quadratic algebra in 31's "`dim A_3 = [q³]C′`".
* **"`D`"**: a double coset (26, 32, 38); `D(T)` the diagonal relation space (31, 32); the duality `Hom_κ(−,κ)` (25, here).
* **"`Φ`"**: the push–pull element `Φ_D`/`Φ_{TU}` (32, 38, 36, here); the intertwiner chain map `Φ` of the README's tree-formula
  section; `Φ_ξ` (24 chamber functors). **"`Ψ`"**: the bar involution (30) and the self push–pull `Ψ_D` (38).
* **"`δ`"**: `δ(D)` (26, 38); the grading generators `δ_c` (CONVENTIONS §4, here §3.2(d)); the dot exponent `x^δ` (26).
* **"`c`"**: the cover type (26, here); a colour; Webster's offsets `c^W` (24, 26); multiplicities `c_T` (26).
* **"whole"**: 23 round 5 used "whole or divided-whole" (`Ae_s ≅ P_T` or `[2]^r` copies); 26 Def.: `Ag_s` indecomposable ⟺
  `[q⁰]G_ss = 1`; 38/R38: `[q⁰]G_ss = 1`. Consistent from 26 on; 23's older wording differs.
* **"linear"** depends on the normalisation: 25 Cor. 25.7 (Webster's), 26.12(b) (the family's, via (F4)), 30.10(b) and here
  (self-dual). They agree when the arrow quiver is connected; the theorem here never needs that.
* **"Koszul complex"**: 21 writes `B ⊗ (B^!)^*e_c`; here (Lemma 40.2) `B ⊗ K_•e_c` with `K_h` built from `R = ker μ` of `B` itself.
  The two agree when `B` is quadratic (open); the statement here does not need it.

### 5.3 Later reports that supersede earlier statements

* **R38 over R37 and 37**: 37's (H-c) `Φ ≠ 0` and (H-d) `det N ≠ 0` are theorems (38 Prop. 38.7, Lemma 38.1); R37's
  "`det N ≠ 0` proved only for `b ≤ 1`" is superseded. 37 Thm 37.3′ holds under (H-a), (H-b); with Lemma 40.8(c) (H-b) can
  go as well.
* **R38 over 32**: P32.2 ("identity components suffice") is **false in general** — it is equivalent at a whole state to
  (HI) (conjecturally; given the observed symmetry), and (HI) fails at whole states of `E_7 ω_7`; Rule 32.8 in identity form
  needs (HI) checked at the type. 32 Lemma 32.0 is a basis theorem (38 Thm 38.2). The computed hypothesis `Φ ≠ 0` is dropped
  from Rule 32.8 and from R32's certificate. STATUS row 32 records this; 32's own text predates it.
* **R38 over R35 (and 35)**: R35 (save point 15:40, before R38) lists as its main error E1 that the non-vanishing of the
  sandwiches at complement summands is only computed, and E2 that the spanning/basis clauses of 35.2(b), 35.4(b),(c) are
  empty beyond one coset. R38's consequence (iv) (from 38 Cor. 38.7′) makes the spanning and existence clauses theorems
  without `ncc = 0`; which coset gives a non-zero sandwich remains a finite check; (H3) stays needed for the closed
  Gysin formula of `λ_V` when `ncc(d_V) ≠ 0`. R35 should take this into account (it is still running).
* **R29 over 26 (F3)**: `g_c = e_{s_c}` fails at `D_6 ω_6`, `E_6 ω_1`, `sl_8 ω_4`; replaced by (F3′) (`L` a quotient of `P′_c`),
  which is Theorem 40.1(2).
* **30 over 25, 26, 27**: property (S) is a theorem (30.8(b)); "`k = 0` computed, not proved" (25 §0.0) is 30.10(a); 25 §0.0's
  "not claimed: the type-by-type symmetry `h ↔ 2N − h`" is 30.10(d); (F1) is a theorem for self-dual families; (F4) is not
  needed for 26.12(b) (30 Remark (i)).
* **This file over 26, 36**: (F5) is not needed for 26.12(d) (Lemma 40.2) and (F4), (F5) not for 26.15 (Cor. 40.4); 36
  Remark 36.8 ("not claimed: exact over `R^±`") and R26b E2's "meaning of a Laurent object" are settled by Cor. 40.7(b),(c).
* **R26b over 26 round 1**: "no positivity needed" was false (positivity enters 26.12(b)). **R36 over 36**: "no brute-force
  products as input" was false; the klrw dependence of the `D_6 ω_1` certificate was removed by R36's own `d²` check.
* **R31 over 31**: "`d` and `R` determine each other; no subset of the relations can compute `d`" withdrawn; "coefficients
  `±1`" is a normalisation statement.
* **Inconsistencies found here (no effect on results)**: 21 Remark 1.2 and 24 §1.1 call the rescaling "homogeneous for the
  full multigrading" (only for the transported grading, Theorem 40.5(d)); CONVENTIONS §1's cycle sentence (an invariant of
  rescalings, not shown to be an invariant of the algebra); 25 §0.0's "what is not claimed" list is out of date (see above);
  38's Prop. 38.8 and 32 Lemma 32.1 are stated with `[q¹]C′ = 1`, which Lemma 40.8 shows is not needed for bases.

## 6. What is not proved

* **Koszulity of `B`** (resolutions of the simples other than `L`), **quadraticity** of `B`, **generation in degree 1**
  (`B_2 = B_1B_1` is computed in the seven cases); Koszulity is known in the literature only for `sl_{n+1} ω_1` (BLPW, as
  reported in 21).
* **A closed formula for the differential**: the coefficients `c_D` of the components are coordinates of Koszul vectors;
  signs have no rule (31: Rule G is computed; the natural sign normalisations fail in `sl_6 ω_3`, `D_5 ω_5`).
* **The shape rule** (31 Conj. 31.3), **`λ = 1`** and **Rule SHORT** (normal-form statements about the code's canonical
  arrows), **`[q¹]C′ ≤ 1`** in general, **`dim A_3 = [q³]C′`** in general.
* **Explicit idempotents at complement types in general**: 35 Thm 35.2 needs a multiplicity-free source state (H1), checked
  case by case; no general existence of such a state is proved; leading-state idempotents (35 §4) are explicit but not
  canonical. R35 is not finished.
* **(HI) / identity components suffice** in general: false (`E_7 ω_7`); the equivalence "P32.2 at `s` ⟺ (HI) at `s`" is
  conjectural (it uses the observed symmetry `Id(Ψ_D) = Id(Ψ_{D^{−1}})`).
* **(W)** ("all types whole") has no criterion beyond the count; it fails as soon as a colour occurs three times in the
  cases computed, and no theorem says it holds when every colour occurs at most twice.
* **The leading-state rule** for general alphabet orders in `D_n` spin, `n ≥ 9` (33 Conj. 33.C) — not needed, since
  Kleshchev–Ram's natural order works for every minuscule pair.
* **Anything over the polynomial ring `R`** (where 20 found torsion), **in positive characteristic**, **at a parameter 0**,
  or **for non-minuscule labels**.
* **Literature not read by anyone in the project**: Lusztig's book (restatements only); the geometric input of VV Thm 4.5;
  Rosso's convexity, Papi, McNamara Thm 3.1 (behind 33); one inclusion in the proof of KIHRT's standard-filtration
  proposition flagged by 30's fixer as asserted without argument (STATUS row 30); WebCB Thm 7.4 is a sketch but is bypassed
  by Prop. 30.7′.
* **klrw**: that klrw implements 01's algebra is verified by computation, not proved; the seven stored 26 complexes depend
  on klrw's products (R26b), `D_6 ω_1` does not (R36).
* ~~**This file is not refereed.** In particular: Lemma 40.2 (re-proof of 21 Lemma 4.4 with the identification written out),
  Lemma 40.3, Theorem 40.1 as an assembly, Cor. 40.4, Theorem 40.5, Cor. 40.6, 40.7, Lemma 40.7′, Lemma 40.8.~~
  **[after R40]** This file has now been refereed once, inside the project (`R40_referee.md`): Lemma 40.2, Lemma 40.3,
  Theorem 40.1 as an assembly, Cor. 40.4, Theorem 40.5 (after the correction of one phrase in (c)), Cor. 40.6, 40.7,
  Lemma 40.7′ and Lemma 40.8 were found correct. Not checked by the referee (R40 §10): any literature source; the results
  32–38 behind Theorem 40.9 beyond their statements and statuses; the correctness of klrw's products; the stored data
  files themselves; the multigrading test of 40.5(d) by computation (re-derived by hand only). Nobody outside the project
  has checked anything.

## 7. Status

**Proved here (complete proofs above; ~~not refereed~~ [after R40] refereed in `R40_referee.md`, all confirmed; one phrase
of Theorem 40.5(c) corrected):**
* Lemma 40.2 (a linear minimal resolution of a simple module over a non-negatively graded locally finite algebra with
  semisimple `B_0` is the Koszul complex `B ⊗ K_•e_c`, `K` built from `R = ker(B_1 ⊗ B_1 → B_2)`; any `dim B_1`); Lemma 40.3.
* **Theorem 40.1** (the abstract main theorem; the coordinator's draft statement, for every minuscule pair, modulo the
  literature of §2.6; no (F4), no (F5)); Corollary 40.4 (the certificate without (F4), (F5)).
* **Theorem 40.5** (explicit rescaling isomorphism `A_1 ⊗ S ≅ A_p` for any forest, any red labels, any commutative ring
  with unit parameters; `q`-grading preserved; the multigrading only in transported form; word-independent scalars
  `m_D(p)` of push–pull elements; divided-power idempotents preserved); Cor. 40.6 (transport); Cor. 40.7 (`D_6 ω_1` at every
  non-zero point; exactness over the Laurent ring for `D_6 ω_1` and for the seven stored Laurent complexes [after R40, E4:
  the latter by 26 Cor. 26.16 + Lemma 40.7′, over `ℚ[params^{±1}]` only, conditional as 26.16 is — not by Theorem 40.5]);
  Lemma 40.7′.
* Lemma 40.8 (push–pull bases of `B_1`, `B_2` at whole pairs without `[q¹]C′ ≤ 1`; `R(T,V)` from the states).
**Refereed here:** 36 §6′ — Prop. 36.6, Cor. 36.7 correct, Remark 36.8 correct and strengthened (§3.1). CONVENTIONS §1
remark correct as written, three imprecisions (§3.4).
**Computed here:** `checks/40_rescale.py` — every relation of every state of six small cases (`D_4` ×3 incl. the trivalent
node, `A_3` ×2, `A_2`), with all parameters kept: the image of `A_1`'s relations under `F_p` vanishes (5597 instances),
the relation list is klrw's (selftest, 5647 instances incl. run idempotents); four negative controls detected, the
positive control passes; the transported grading of Theorem 40.5(d) on 9520 random words, control detected (§3.5).
**Not done:** a second, independent check of Lemma 40.8(c) by computation (it is a direct consequence of 38's refereed
lemmas); re-running 36's test; reading any source.

## 7′. Confirmed independently by the referee [after R40]

What follows is the referee's own work in `R40_referee.md`, not the author's. The numbers were checked against the report
and, for the computations, against the last lines of the logs in `checks/R40_logs/` (145 logs, each ending
"# watchdog: exit 0"; checked for this revision).
* **Lemma 40.2** (R40 §1.1): checked line by line, including the per-vertex form (nothing about the other simples is
  used), and tested by hand on small quiver algebras (`e_xBe_y` = paths `x → y`): (1) the path `3 → 2 → 1 → c` with the
  cubic relation `zyx = 0` — non-linear resolution `Be_3⟨3⟩ → Be_1⟨1⟩ → Be_c`, `R = 0`, `K_2e_c = 0`, and (a) correctly
  predicts no generator of degree 2 in `Q_2`; (2) a degree-1 arrow `b → c` with a degree-2 generator `z → b` (`B` not
  generated in degree 1) — linear resolution `Be_b⟨1⟩ → Be_c`, `𝒦 = Q`; (3) the square `a → b_i → c` (`i = 1, 2`) with
  `β_1α_1 = β_2α_2` — `Q_2 = Be_a⟨2⟩`, `K_2e_c = ⟨β_1 ⊗ α_1 − β_2 ⊗ α_2⟩`; with the relations `β_iα_i = 0` instead `K_2e_c` is
  2-dimensional and `Q_2 = Be_a⟨2⟩²`; with no relation `R = 0` and `Q_2 = 0`. A Kronecker pair `b ⇉ c` (`dim B_1(b, c) = 2`)
  gives `Q_1 = Be_b⟨1⟩²`: (F5) is irrelevant. Each agrees with the lemma.
* **Lemma 40.3, Cor. 40.4** (against the proof of 26.15), **Theorem 40.1 clause by clause** against the cited statements
  of 30, 25, 24, 21 (R40 §§1.2–1.3, 2); **the cover's leading term** re-derived (R40 §2: in `(−q)^Nx = Σ_T E_T(−q)b_T` one
  has `E_T(0) = δ_{Tc}` and `b_T ∈ e_T + qℤ[q]S`, so the `q⁰`-part gives `e_c = 1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`).
* **The rescaling, re-derived by hand** (R40 §4.1, written before reading `40_rescale.py`): solving relation by relation
  for all maps `e(s) ↦ e(s)`, `x ↦ λx`, `ψ ↦ νψ` gives exactly Theorem 40.5(a),(b) — `λ` with `λ_{c′}/λ_c = t_{c′c}/t_{cc′}` on
  every edge (fixed by its value at one root per component), `μ_c = 1/(λ_cr_c)`, any factorisation of `A_{cc′} = λ_c/t_{cc′}`
  and of `B_k = λ_k/u_k` over the two orientations; the triple-point defects then hold automatically; the units needed are
  exactly every `r_c`, both `t` of every edge and the `u_k` of the red colours; no square roots, no characteristic
  assumption. Also by hand: the images of the divided-power factors and of the push–pull elements (40.5(c), `m_D`
  word-independent) and the transported grading of 40.5(d).
* **The independent klrw test** (R40 §§4.2–4.3; script `checks/R40_rescale_indep.py`, the referee's own code sharing only
  `alg.py` with 40's; logs `checks/R40_logs/<case>_<mode>_<split>.log`; runs 18:47–18:56 PST, each at most 9 s and
  0.28 GB by the watchdog lines). klrw over the Laurent ring `ℤ[r^{±1}, t^{±1}, u^{±1}]` with all parameters kept — the
  universal unit point, so the test covers every unit point of every commutative ring by base change. Eight cases of types
  `A_3`, `D_4` with one or two red strands and 4–6 strands (`A3a`–`A3d`, `D4a`–`D4d`: the trivalent node of `D_4` with a
  red strand on it and on a leaf, a run of three next to a red strand of its colour, two red strands); three splits (40's;
  the flipped one; an asymmetric one) and three non-default roots. Results:
  - *relations:* 18 544 relation instances for each of the three splits, 0 failures (plus a selftest of the referee's
    relation list against klrw at symbolic parameters; the three non-default roots also pass);
  - *a global test that uses no relation list:* 150 random words per case and split, expanded in the basis of `A_1` and
    mapped term by term — 1 200 words for each of two splits, 0 failures;
  - *standard elements:* 2 398 non-zero push–pull elements (1 202 for 40's split, 1 196 for the asymmetric one), 598 of
    them with same-colour inversions, each with two reduced words of `d`: `F(g^{(1)}_s) = g^{(p)}_s` and
    `F(Φ^{(1)}_D) = m_D(p)Φ^{(p)}_D` with 40's formula, 0 failures;
  - *controls:* six negative controls of `F` (edge ratio inverted; `μ = 1/r`; `B = 1/u`; `ν(c,c) = −μ_c`; `A` on both
    orientations; `A_{cc′} = λ_{c′}/t_{cc′}`) and two of `m_D` (without the `μ`-factor; `ν` reversed), each detected wherever
    it changes a scalar that occurs. The prediction was recorded in the script's docstring before the first run; it held.
* **The dependency table** (R40 §6.1): 31 entries checked against their sources, all correct except the provenance of
  26.15/26.16 and of the cover remark in 30.10 (corrected in §5.1); the inconsistencies in other files reported in §§3.4,
  5.2–5.3 confirmed, none affecting a proof (R40 §6.2).
* **Also confirmed:** 36 §6′ (R40 §3.4); Cor. 40.6, Cor. 40.7(a)–(c), Lemma 40.7′ and the proof of 26 Cor. 26.16 (R40
  §§3.2–3.3); Lemma 40.8 and the statuses in Theorem 40.9 (R40 §5).

---

## REVISION NOTES (after R40)

*Fixer for `R40_referee.md`, started 2026-12-03 19:05 PST (clock). Placed after the mathematical content so that an outside
reader meets the mathematics first; the RESUME NOTES at the top point here. Every changed passage is marked "[after R40]";
corrected statements stay on record (struck through, with the correction next to them). Only this file was edited; no new
computation; no git command. Status of each item of the repair list R40 §9 (its numbering), of the cosmetic points E8 of
R40 §8, and of the additional tasks of the brief:*

| item | status | where |
|---|---|---|
| R1 (E1) — the cover's leading term is R29's argument, written into 30 after R30b, re-checked in R40 | **applied** | Thm 40.1 detailed form (2); §1.5; "What this rests on" (§2.1); dependency-table row 30.10 (§5.1) |
| R2 (E1) — 26.15 / 26.16 are R26b's own lemma and corollary, checked by 26's fixer; R40 is their first independent check | **applied** | Lemma 40.2 Remark (1); Cor. 40.4 (heading and proof); §4.4 "rests on"; §5.1 rows "certificate", "specialisation" |
| R3 (E2) — Theorem 40.5(c): "any dot monomial of degree `ℓ`" does not give the divided-power idempotent | **applied**: old wording struck and kept, the referee's counterexample `(x_2ψ)² = −r_c·x_2ψ` recorded, (c) restated as the referee formulates it (transport identity for every monomial; the idempotent is `δ = (k−1, …, 1, 0)`); nothing downstream affected (26, 32, 36, 38 and 40 use that `δ`) | §3.2 (c); §4.1 |
| R4 (E3) — literature: KIHRT Lemma 4.36; the unresolved inclusion in KIHRT §5 (proof of Prop. 5.21); Lusztig's bar involution in clauses 2–5; who read what | **applied** | §2.1 ("What this rests on", "Status of the whole"); §2.6 (every item with its readers, R40 L1–L13; L12, L13 and the "not used" list added) |
| R5 (E4) — the Laurent exactness of the seven files rests on 26.16 + Lemma 40.7′, not on Theorem 40.5 | **applied**, with the exact scope (`ℚ[params^{±1}]`, not `ℤ`; conditional as 26.16 is; `D_6 ω_1` over every `ℚ`-algebra with unit parameters) | §0 "Results in brief" (2); Cor. 40.7(c); §5.1 row; §7 |
| R6 (E5) — `⊛` on projectives; `Ψ`, `κ`, coproduct, `q = v^{−1}`, normalisation of `v_λ`, `v′_{−λ}` | **applied** | §1.4; §0′.4, §0′.6 |
| R7 (E6) — §4.4 "same"; Thm 40.9(ii) last row; the `kosz26p1_A5_w3` remark | **applied** (the actual statement in every row; only `sl_4 ω_2` has a direct check at all states) | §4.4; §4.3(ii); Cor. 40.7(a) |
| R8 (E7) — Lemma 40.8(c): faithfulness at a non-zero point | **applied** (the referee's sentence) | §4.2 (proof of (c)) |
| R9 — §2.5: by Theorem 40.5 every sign convention of `T̃` is covered, given `T̃` = the project's algebra at some unit point | **applied** | §2.5, first row |
| R10 (E8) — cosmetic: `B_0 ⊗_B Q_h`; `K_0e_c = κe_c`; `½δ_ρ` integral on blocks; `R^±` with the `u_k` of red colours only; position indices in 40.5; (HI)/P32.2 moved to "refuted"; "(c) removes (H-b)" qualified | **applied**, except: | §2.2; §1.5, §2.1; §3.2 (a),(c),(d); §4.2; §4.3(iii) |
| — E8: `40_rescale.py` should print "vacuous" for a negative control that changes no scalar | **not applied**: this revision may edit only `40_main_theorem.md`, not scripts; instead §3.5 now names the five vacuous-control logs that end in "RESULT: PASS" | §3.5 |
| R11 — readability: statement separated from provenance; the referee's wording; "KIHRT", "WebCB" expanded at first use; no internal file references inside the statement | **applied** | §2.1; §0′ (abbreviations at first use) |
| R40 §1.3 (cosmetic, not in §9) — reason why 26's complements are self-dual | **applied** | §2.4, (F4) bullet |
| R40 §3.2 (remark, not in §9) — Cor. 40.6 can transport uniqueness of the cup from `p` | **applied** (one sentence) | §3.3, after the proof of Cor. 40.6 |
| R40 §6.1 (cosmetic) — missing "rests on"/"used by" entries | **applied** | §5.1 rows 24 Lemma 24.3 and Thm 40.1 |
| Brief — the referee's wording of Theorem 40.1, with "What this rests on" and a pointer to R40 | **applied**; the author's seven-clause statement kept as the "detailed form" (clauses 1–7 are what the rest of the file, R40 and STATUS cite; correspondence given) | §2.1 |
| Brief — "Setting and notation" (§0′), self-contained, with the sources of each convention and the points where write-ups differ (0′.9) | **applied** | §0′ |
| Brief — `sl_2`, `ω_1` illustration | **applied**; checked against Theorem 40.1 by hand (types, `𝔹_0`, cover, multiplicities from the invariant vector, `R`, `K_h`, the complex, `d² = 0`, exactness, Euler characteristic); agrees with 02 §9 up to the sign of `d_2` and with 21 Prop. 2.2 (`n = 1`); no computation run | §0′.10 |
| Brief — "Confirmed independently by the referee" | **applied**; numbers checked against R40 and the 145 logs of `checks/R40_logs/` | §7′ |
| Top of the file: status box after R40, reading guide, heading "Mathematical content" | **applied** | before §0 |

**Found while revising (not in R40; no mathematical consequence):**
* *The fibre checks of the stored files.* R40 §5.3 (repeating R26b's summary) says that apart from `sl_4 ω_2` the direct
  fibre checks covered only 8 sampled non-support states (`D_5 ω_1`, `sl_6 ω_2`). 26 §8.3 and its log
  `checks/26_logs/fibre_D4_w1.log` also record, for `kosz26L_D4_w1.json.gz`, acyclic fibres at 6 random non-support states
  (author's run; the negative control was evaluated in a separate run at one cup state and one random state, and was
  detected). This strengthens nothing that matters — the conclusion "only `sl_4 ω_2` has a direct check at all states" is
  unchanged — and §4.4 now states it for `D_4 ω_1` (a weakening of "same", not a strengthening of any claim).
* *Resources of the referee's runs.* R40 gives "≤ 0.2 GB", "5–40 s" (§4.3) and "0.21 GB" (§10); the watchdog lines of the
  logs show at most 0.28 GB and 9 s. Immaterial; §7′ quotes the logs.
* *No error in 40 beyond those R40 lists was found.* The `sl_2` illustration agrees with every clause of Theorem 40.1.

