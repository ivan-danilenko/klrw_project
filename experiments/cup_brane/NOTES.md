# Closed form for the differential of a stable envelope (stack of U-branes)

Status of every statement is marked: **[verified]** = checked by exact computation in the
KLRW algebra (which cases: section 5), **[derived]** = pen-and-paper argument,
**[conjecture]** = extrapolation.

> **Update 2026-11-27.** This file was written before the proof effort in `proofs/`. A new mark is
> used below: **[proved]** = written proof in `proofs/` that has passed one referee pass inside
> the project. `PROOFS.md` is the master list, with the exact hypotheses. The corrections below
> are marked "Update"; everything else is the original text.

Conventions are those of `klrw/` with all three scalings switched on
(`dot_scaling`, `edge_scaling`, `vertex_scaling`), base ring ℤ. The parameters are all
independent: one `r_c` per colour (the ħ of that colour), one `t_{c c'}` for every *ordered*
pair of adjacent colours (`t_{c c'} ≠ t_{c' c}`), one `u_c` per colour.

## 1. Set-up

A *stack* is a red strand `W_k` together with a word `(i_1, …, i_m)` of colours: `m` nested
U-branes around the puncture, U-brane number 1 innermost. In the application the word is a
chain of weights `ω_k, ω_k − α_{i_1}, ω_k − α_{i_1} − α_{i_2}, …` of the minuscule
representation, so its *slots* `1, …, m` are the elements of an order ideal of the minuscule
poset, listed along a linear extension, and `c(s) = i_s` is the colour of slot `s`.

Vertices of the cube are subsets `I ⊆ {1,…,m}` (the slots whose strand is to the right of the
red strand); homological degree `|I|`. The idempotent of `I` is, read from left to right,

    [slots not in I, decreasing]   W_k   [slots in I, increasing].

The undeformed differential is `δ₀ e_I = Σ_{j∈I} ± (strand j moves to the left of W_k)`,
with the sign `(−1)^{#{i ∈ I : i > j}}` (the case `F = ∅` of the sign `κ` below).

## 2. The formula

**Scope.** The formula below is the complete differential exactly for the stacks without
cyclic configurations (section 4) **[verified, section 5]**; in general it gives a correct
part of the differential **[verified on local pieces, section 6]**. That it holds for all
`n` in the families of section 4 is a **[conjecture]**.

> **Update (scope).** *Proved:* the formula is a differential for **every** word (minuscule or
> not, any simply-laced type, any red colour) in which each colour occurs at most twice
> **[proved: `PROOFS.md` Theorem 9; two independent proofs, `proofs/05` Thm. B, `proofs/06`
> Cor. 6.3]** — this covers `sl_n` with `ω_1, ω_2` (and duals), `so_{2n}` with `ω_1`, all of `D_4`,
> for all `n`; also when one colour occurs three times and the others at most once (`05` Thm. C);
> and modulo `(r)²` for every word (`proofs/04` Thm. C). *Conjectured* (`PROOFS.md` C1′): it is a
> differential for **every word without cyclic configuration**, not only minuscule ones
> **[verified: section 5, and `proofs/checks/general_words.py`: 197 random non-cyclic words]**.
> Open minuscule cases: those with a colour three times (`Λ³ℂ^n`, `D_5` spinors, small
> `E_6`/`E_7` stacks, …), verified by computation only. For cyclic words it is not a differential.

Fix a vertex `I`. Write `c(p) = c(a_p) = c(b_p)` for the colour of a pair. A **term** of
`d e_I` is given by

* a **mover** `j ∈ I`, and
* a set `F` of pairwise disjoint **exchange pairs** `p = (a_p < b_p)` of slots with
  `c(a_p) = c(b_p)`, `a_p ∉ I`, `b_p ∈ I`, `b_p ≠ j`,

subject to the admissibility condition below. Its target is

    J = ( I ∖ ({j} ∪ {b_p : p ∈ F}) ) ∪ {a_p : p ∈ F}.

**Diagram.** `β(I; j, F) : e_I → e_J` has no dots. The mover goes from slot `j` on the right
to slot `j` on the left. For every pair, the strand sitting in slot `a_p` to the left of the
red strand moves outwards to slot `b_p` (still on the left), and the strand sitting in slot
`b_p` to the right of the red strand moves inwards to slot `a_p` (still on the right). All
other strands keep their slots. So only the mover crosses the red strand, and the two
strands of a pair "exchange their labels". Strands cross minimally; in all tested cases the
element does not depend on the reduced word chosen (`wordcheck.py`), the stored data use the
basis braid of `klrw`.

> **Update (definition of the diagram).** `β(I; j, F)` is *defined* as the `klrw` basis braid of
> the bijection (insertion-sort word, `proofs/01` Definition B.10); all data and checks use it.
> It is independent of the reduced word whenever no triple of pairwise crossing strands is bad
> (`01` Prop. B.5), in particular for colour multiplicities ≤ 2, for cycle-free words with
> multiplicities ≤ 3, and for the minuscule words of `Λ^{1,2,3}` (and duals), `so_{2n}` `ω_1`, `D_4`
> **[proved: `01` Thm. B.6]**. For other cycle-free words this is `01` Conjecture B.9 **[verified]**.
> In general it is **false**: in the cyclic word `11221121` two reduced words of one term differ
> by `r_1 t_12` times a hand-over diagram (`01` §B.7).

**Links.** Call a pair `p` *linked to the mover* if `a_p < j < b_p` and `c(j)` is adjacent to
`c(p)` in the Dynkin diagram. Call two pairs `p, q` *linked* if they are interlaced
(`a_p < a_q < b_p < b_q` or `a_q < a_p < b_q < b_p`) and their colours are adjacent.

**Admissibility.**
1. no pair of the mover's colour has `a_p < j < b_p`;
2. no two pairs of the same colour are interlaced;
3. the graph with vertices `{mover} ∪ F` and the links as edges is a **tree**
   (connected and without cycles).

Condition 1 only matters for pairs attached through other pairs (a pair of the mover's
colour is never linked to the mover). Condition 2 and repeated factors such as `r_c²` need a
colour occurring four times; they do not occur in the cycle-free stacks and are tested only
on the local pieces of section 6. *(Update: "they do not occur in the cycle-free minuscule
stacks" is **[proved]** for types A, D and computed for E, `proofs/03` Cor. 6.1; in arbitrary
cycle-free words colours may occur four times.)*

Root the tree at the mover. Every pair `p` then has a parent, and a **connector** `x_p`: the
slot of the parent that lies strictly inside the interval `(a_p, b_p)`. Explicitly `x_p = j`
if the parent is the mover; if the parent is a pair `q` then `x_p = a_q` when
`a_p < a_q < b_p < b_q` and `x_p = b_q` when `a_q < a_p < b_q < b_p`.

**Coefficient.**

    coefficient(I; j, F)  =  ε · ∏_{p ∈ F}  r_{c(p)} · t_{c(p), c(x_p)}

    ε = κ(I; j, F) · (−1)^{ #{ p ∈ F : x_p ∈ I } }

(`x_p ∈ I` means: the connector is the mover, or the right-hand slot `b_q` of the parent pair.)

where `κ` is the Koszul sign: write `I` as an increasing sequence, replace every `b_p` by
`a_p` in place, delete `j` with the sign `(−1)^{number of entries to its right}`, and
multiply by the sign of the permutation that sorts what is left.

**The differential** is the sum of all admissible terms:

    d e_I = Σ_{(j, F) admissible}  coefficient(I; j, F) · β(I; j, F).

`F = ∅` gives `δ₀`. A single pair gives the first-order corrections `∓ r_c t_{c c'}`; chains
and trees of interlaced pairs give the higher orders `∏ r t`.

Consequences:

* no dots, no `u`, and all coefficients are `± (monomial in r_c t_{cc'})`;
* a stack with pairwise distinct colours (`sl_n`, `ω_1`) has `d = δ₀`;
* the slots not involved in a term are completely free (may be on either side).

**Two punctures.** For a stable envelope `S_μ` (one stack around each puncture) number the
slots globally, stack after stack from left to right; the idempotent of a vertex is the
concatenation of the idempotents of the two stacks, each as in section 1. The differential
is given by the same formula, where pairs and links only exist inside one stack and `κ` is
computed with the global numbering. Equivalently `S_μ` is the product of its two stacks with
no cross terms, with the sign convention `d(x ⊗ y) = (−1)^{|y|} dx ⊗ y + x ⊗ dy`
(`x` in the first stack). The red colours do not enter the formula. **[verified on the 15
envelopes of `data2/`]**

Implementation: `formula.py` (`Stack.terms_from(I)`, `Stack.all_terms()`), pure Python.

## 3. Where it comes from

**Uniqueness [verified].** In the fully graded algebra the linear system for the correction
at every order has a *unique* solution in the complete ansatz (all basis elements of the
right multidegree, dots allowed): kernel 0 in every case with ≤ 6 strands, and within the
restricted ansatz of section 3 for all cases up to 10 strands. So there is no gauge freedom
and the formula is not a choice of normal form.

> **Update (uniqueness).** True as stated for the cases tested: for the seven minuscule words of
> `data/` there is not even a homogeneous gauge element of positive `r`-degree (`proofs/R04`, G1).
> Caveat: the solver only looks for corrections at orders where `d²` fails. **Not true for
> arbitrary words:** for the cycle-free non-minuscule word `1212` (red 2) a gauge `(1+h)d(1−h)`
> gives a second differential with a different first-order part (`proofs/04` Ex. 8.3); so for
> general words uniqueness can hold at best up to gauge (`PROOFS.md` C2, corrected), or under the
> extra normalisation (M₁) when every colour occurs at most twice **[proved: `04` Thm. 8.4]**. For
> cyclic words the solver's output is one normal form among several (`04` §9, `06` Rem. 8.0).

**Degree principle [verified].** Every term of `d` is a dot-free basis diagram times a
monomial in `r, t`, with coefficient ±1. If every colour occurs at most twice in the stack,
`d` is exactly the sum of *all* such elements of the correct multidegree (*Update:* in the
minuscule stacks tested; for arbitrary words with multiplicities ≤ 2 this is **[proved]** only for
the monotone elements at first order, `proofs/04` Prop. 7.4, and false in general: `1212`, red 2,
has further homogeneous dot-free elements, `04` Ex. 8.3). With a colour
occurring three times this fails (extra degree-allowed diagrams exist in which
equal-coloured strands cross, or a second strand crosses the red strand); the terms that
occur are exactly the degree-allowed ones of the shape "mover + exchange pairs" above.

**Degree count [derived; now proved: `PROOFS.md` Prop. 3, Cor. 3.1, Prop. 4].** Write the
multidegree additively in "crossing content":
`s_c` for a crossing of two strands of colour `c`, `e_{cc'}` for adjacent colours, `w` for a
strand of the red colour crossing `W`. Then `r_c t_{cc'} ↔ s_c + 2 e_{cc'}` and
`r_k u_k ↔ s_k + 2w`. For a configuration (mover, `F`) one finds

    deg(target) − deg(source) − content(β)
        =  Σ_p s_{c(p)}  +  Σ_{p : a_p < j < b_p} 2·[c(j), c(p)]  +  Σ_{p, q interlaced} 2·[c(p), c(q)]

(`[c, c']` = `s_c` if equal, `e_{cc'}` if adjacent, 0 otherwise): unaffected slots and nested
or disjoint pairs contribute nothing. This must be the content of a monomial, which forces
conditions 1 and 2 and exactly `|F|` links; for a tree the monomial is unique and is the one
in the formula. `u` can never occur: the number of red-coloured strands on the right of `W`
drops by the net flux across `W`, so the `w`-content left over is never positive.

**Mechanism [derived].** Sliding a strand of colour `c` over a crossing between another
`c`-strand and an adjacent-coloured strand `c'` fails by `−r_c t_{cc'}` times the diagram in
which nothing crosses, i.e. in which the two `c`-strands have exchanged their roles. This
is the label exchange. The triple `(V_k, W_k, V_k)` (which would produce `r_k u_k`) never
arises because only one strand crosses `W`.

## 4. Range of validity: the tree formula is complete exactly when no cycles are possible

Call a configuration (mover, `F`) *cyclic* if it has no blocked pairs, its link graph is
connected, and it has more links than pairs. `cyclefree.py` searches for such configurations.

> **Update (pattern theorem).** For **arbitrary** words (any forest `Γ`): a word is cyclic iff it
> has a cyclic configuration with exactly three pairs, iff it contains one of three explicit
> patterns **T**, **B**, **N** of at most 7 letters **[proved: `proofs/03` Thm. 2.8; patterns in
> `PROOFS.md` §1.4]**. So `find_cycle` with `max_pairs ≥ 3` is exhaustive, and the bounded searches
> below were complete. That the tree formula is complete for every non-cyclic word is
> `PROOFS.md` C1′ (proved for multiplicities ≤ 2 and a few more cases); that it fails for every
> cyclic word is observed only (C6).

| stack | cyclic configurations | status of the tree formula |
|---|---|---|
| `sl_n`, `ω_1, ω_2, ω_3` (and duals), checked `n ≤ 11` | none | complete **[verified]** |
| `so_{2n}`, vector `ω_1`, checked `n ≤ 8` | none | complete **[verified]** |
| `D_4` (all three), `D_5` spinors | none | complete **[verified]** |
| `sl_n`, `ω_k` with `4 ≤ k ≤ n−4` (first: `sl_8, ω_4`, 15 of its 16 slots) | exist | incomplete |
| `D_n` spinors, `n ≥ 6` (first 14 of 15 slots of `D_6`) | exist | incomplete |
| `E_6` (first 14 of 16 slots), `E_7` | exist | incomplete |

> **Update (table).** Row 4 read `4 ≤ k ≤ n−3` before; correct is `4 ≤ k ≤ n−4` (`sl_8, ω_5` is the
> 5×3 rectangle, not cyclic; `proofs/03` §8, R03). Column 2 is now **[proved]** for all `n` in
> rows 1–3 (`03` Cor. 3.4, Prop. 4.1, Cor. 4.4) and rows 4–5 (`03` Thms. A, D), and an exhaustive
> computation in row 6 (`03` Thm. E). Column 3: complete is **[proved]** for `ω_1, ω_2` and duals,
> `so_{2n}`, `D_4` (`PROOFS.md` Thm. 9); `ω_3`, `D_5` spinors remain **[verified]**. In row 5 the
> smallest cyclic ideal of `D_6` has 13 slots (`03` Thm. D), consistent with the second table.

### The cyclic condition in terms of the weights of the representation

Whether a stack admits a cyclic configuration depends only on its order ideal of the
minuscule poset, i.e. on the weight `μ` reached by the chain `λ → μ`, and is inherited by
larger ideals. Computed with `cyclic_weights.py` **[verified by enumeration for every weight
of the cases listed; cycles with up to 4 pairs, re-tested with up to 6 near the threshold]**
*(Update: now **[proved]** for types A and D, all ranks, `proofs/03` Thm. U; for `E_6`, `E_7` an
exhaustive computation with no bound on the number of pairs, `03` Thm. E: minimal cyclic ideals
of 14 and 15 slots. All entries of the table below are confirmed.)*:

> In every case there is a **unique minimal cyclic weight `μ_c`**: the stack of `μ` admits a
> cyclic configuration if and only if `μ ≤ μ_c` in the usual order on weights (equivalently
> `w ≥ w_c` in the Bruhat order of minimal coset representatives, or: the Schubert variety
> of `μ` in `G/P_λ` contains that of `μ_c`).

| representation | `μ_c` | `λ − μ_c` (strands) |
|---|---|---|
| `sl_8`, `Λ⁴ℂ⁸` | `−ω_3 + ω_4 − ω_5` = lowest weight `+ α_4` | (1,2,3,3,3,2,1), 15 |
| `sl_n`, `Λ^k ℂ^n`, `4 ≤ k ≤ n−4` | weight of `e_1∧…∧e_{k−4}∧e_k∧e_{k+2}∧e_{k+3}∧e_{k+4}` | the same on nodes `k−3,…,k+3`, 15 |
| `D_6`, half-spin `ω_6` | `−ω_3 + ω_4 − ω_5` = lowest weight `+ α_6 + α_4` = ½(−,−,−,+,−,+) | (1,2,3,3,2,2), 13 |
| `D_n`, half-spin, `n ≥ 6` | ½(+,…,+,−,−,−,+,−,+) (the `D_6` pattern on the last six coordinates) | 13 |
| `E_6`, `ω_1` (27) | `−ω_4 + ω_5` = lowest weight `+ α_6 + α_5` | (2,2,3,4,2,1), 14 |
| `E_7`, `ω_7` (56) | `ω_3 − ω_4 + ω_7` | (1,2,2,4,3,2,1), 15 (one step, then the `E_6` case) |

So there are three "seeds": `(A_7, ω_4)`, `(D_6, half-spin)`, `(E_6, 27)`; in each the cyclic
weights are only the lowest two or three weights of the representation, and every larger
case contains one of the seeds on a sub-diagram.

**Relation to Deodhar elements.** In types A and D the cyclic weights are exactly the
weights whose minuscule element is *not* Deodhar (Billey–Warrington's 321-hexagon avoidance;
Billey–Jones's minimal patterns on `A_7`, `D_6`, `E_6`): the hexagon heap is (4,4,4,3) minus a
corner. In type E the two notions differ: the 13-slot ideal of `E_6` is non-Deodhar but has
no cyclic configuration, and there the tree formula is a homogeneous differential with
`d² = 0` on the full complex (8192 vertices, 86 376 terms, `verify.py E 6 1 min 13`), and
passes 400 random vertices for the other `E_6` weight **[verified]**. See
`reports/KLR resolutions trees bigons Demazure.md`.

> **Update (Deodhar).** Type A: non-cyclic ⇔ Deodhar is **[proved]** (`proofs/03` Prop. 7.1,
> assuming Billey–Warrington Thm. 1). Type D: "cyclic ⇒ non-Deodhar" is **[proved]** for all `n`
> (`03` Prop. 7.3, using one exact Hecke computation in `D_6`); the converse is **[verified]** for
> `D_6 … D_9` only. Type E: the 13-slot `E_6` ideal is **not** cyclic by an exhaustive search
> (`03` Thm. E), so the mismatch is real; `E_7` has three such ideals (`03` §7).

For `sl_n`, `Λ^k ℂ^n` with basis `e_S`, `S = {s_1 < … < s_k}`: `e_S` is cyclic if and only if
the Young diagram of `S` contains the shape (4,4,4,3) — the 4×4 square without its corner —
i.e. `s_{k−2} ≥ k+2` and `s_{k−3} ≥ k` **[verified for all subsets, `sl_8 … sl_10`]**
*(Update: **[proved]** for all `n` and `k`, `proofs/03` Thm. A; for `k ≤ 3` never cyclic.)*

The minimal cyclic configuration always has the same shape: three consecutive slots
`x_1 < x_2 < x_3` of one colour `c` (the mover and one exchange pair), and one exchange pair
in each of two colours `c′, c″` adjacent to `c`, with one slot between `x_1` and `x_2` (or
below `x_1`) and the other above `x_3` (or between `x_2` and `x_3`).

> **Update (shape).** True only **at the thresholds of types A and D**, where the minimal cyclic
> configurations are of pattern T (`proofs/03` Thm. D; in type A the minimal one is unique, `03`
> Prop. 3.3). The two alternatives are coupled: either both pairs lie between
> `x_1, x_2` and above `x_3` (pattern T, mover `x_3`), or both below `x_1` and between `x_2, x_3`
> (pattern B, mover `x_1`). At the thresholds of `E_6` and `E_7` the minimal cyclic ideal has exactly
> two minimal configurations, one of pattern B and one of a third shape **N** (two nested pairs of
> one colour around the mover and a pair interlacing both), and none of pattern T (`03` Thm. E).
> In larger ideals minimal cyclic configurations are "tadpoles" with chordless cycles of length
> 4, 6, 8, …, and the mover may lie off the cycle (`03` Lemma 2.3, §3.3). The general statement is
> the pattern theorem (update at the start of this section).

In the incomplete cases every term of the tree formula is still a term of the true
differential with the right coefficient **[verified on 32 local pieces, see section 6]**;
what is missing are additional terms attached to the cyclic configurations. *(Update: "true
differential" means the solver's normal form; see the note at the start of section 6.)*

`u`-corrections do not occur inside a stable envelope in any case. They can only enter
through the gluing maps between different `S_μ` (not done).

## 5. Evidence for the tree formula

> **Update (proofs and further evidence).** Proofs: `PROOFS.md` §2 (Theorems 9–11, 14) and the
> write-ups `proofs/04_first_order.md`, `proofs/05_main_sliding.md`, `proofs/06_main_intertwiner.md`,
> with referee reports `proofs/R04`–`R06`. Further computations: `proofs/checks/general_words.py`
> (200 random arbitrary words in `A_2`, `A_3`, `D_4`: `d² = 0` exactly for the 197 non-cyclic ones);
> the referees' runs (`R05`, `R06`: every word with multiplicities ≤ 2 of length ≤ 6 or 7 in `A_3`,
> `D_4`); Conjecture H on 168 cycle-free words (`06` §7.2). The cases below with multiplicities ≤ 2
> are now covered by the proof; the others (`A_5 ω_3`, `A_6 ω_3`, `D_5` spinors, `A_7…A_9 ω_3`, `E`)
> are still evidence only.
>
> **Update 2026-11-29.** Conjecture H is **false** (`proofs/11` §2): its one-step map is not a chain
> map for the cycle-free word `122122` (`A_2`, red 1), which is not among the 168 words. Its
> replacement is Conjecture T, the transport formula of `proofs/11` §4.5 (`PROOFS.md` §4; computed,
> not proved), whose one-step maps are chain maps at every step in all cycle-free cases run, among
> them `A_5 ω_3` and `D_5 ω_5`.

* **Independent re-implementation**: `review/reimpl.py` was written from the text of
  sections 1–2 alone (by a separate agent that did not read `formula.py`) and reproduces all
  31 files of `data/`, `data_fast/`, `data2/` — 40 084 terms — exactly; `review/probe.py`
  shows which alternative readings of the text the data exclude.
* **Exact agreement with the solver** (term by term, signs included): all one-stack cases
  in `data/` and `data_fast/` (`A_3 … A_6`, `D_4, D_5, D_6`, up to 10 strands, up to 7512
  terms) and all 15 two-puncture stable envelopes in `data2/`. Run `python3 formula.py FILE`.
* **Uniqueness**: the complete ansatz (dots allowed) has a unique solution at every order
  for all cases with ≤ 6 strands; the restricted ansatz for all cases up to 10 strands.
* **`d² = 0` from the formula alone, full complex** (`verify.py`): every reduced word of
  `A_3 ω_2`, `A_4 ω_2`, `D_4 ω_1`, `A_5 ω_3` (42 words), `D_5 ω_5` (12 words);
  `A_6 ω_2`, `D_6 ω_1`, `D_5 ω_4` with other words; `A_6 ω_3` (12 strands, 4096 vertices —
  not used to find the formula).
* **`d² e_I = 0` on random vertices of large stacks** (`sample_verify.py`), none of them used
  to find the formula: `A_7 ω_3` (15 strands, 200 vertices), `A_8 ω_3` (18, 150),
  `A_9 ω_3` (21, 120), `A_{10} ω_2` (18, 150), `D_7 ω_1` (12, 200), `D_8 ω_1` (14, 200).
  No failures. A deliberately wrong sign rule is detected by the same test.
* The diagrams do not depend on the reduced word used to draw them (`wordcheck.py`).

## 6. Beyond trees: what the true differential looks like (work in progress)

> **Update — read this first.** The dotted cyclic terms described in this section were extracted
> in an **arbitrary gauge**: the normal form chosen by the solver (fewest terms at the orders where
> the local system has a kernel; this choice happens to reproduce the tree formula). They are
> **not** invariants of the complex. For the cyclic word
> `1221122` (red 2, and also red 1) a **dot-free** completion exists and is gauge-equivalent to
> the dotted one, `d_F = (1+h) d_X (1−h)` with `h` dot-free and monotone (`proofs/04` §9 Thm. 9.1(e),(f),
> found in `proofs/R04_referee.md` G0; `proofs/06` Remark 8.0). Whether the dotted terms of the 32
> pieces below are gauge artefacts as well is open, and so is the right normal form
> (`PROOFS.md` C4′; work in progress in `proofs/08_cyclic_normal_form.md`). "True differential"
> below means "the solver's normal form". The rest of this section is kept as a record.
>
> **Update 2026-11-29 (`proofs/08`, `11`, `13`; computed, not refereed, except `08` Props. 1.3, 1.4,
> which are proved but not refereed).** The two questions left open above are answered by computation.
> *Gauge artefacts:* only in small words. A dot-free completion of `δ₀ + δ₁` exists for 3 of the 8
> cyclic classes of length 7 (`1221122`, `2112211`, `2132213`; there it is `N_T` conjugated by a unique
> two-term dot-free gauge) and for **none** of the minuscule thresholds `sl_8 ω_4`, `D_6`, `E_6`, `E_7`
> (`08` §§3, 5); moreover a cyclic configuration has no dot-free homogeneous term of its own shape at all,
> and a single cycle forces exactly one dot (`08` Prop. 1.3). So at the thresholds the dotted terms are
> not removable. *Normal form:* `N_T^mon` of `08` (the tree formula kept modulo `(r)³`, arbitrary
> monotone dotted terms from `r³` on), unique on the minimal threshold pieces and, at length ≤ 8,
> exactly when the word has no pure pair-4-cycle. The findings below were extracted from the solver's
> normal form and are superseded as follows:
> * *The single-cycle rule.* Its leading dotted part is confirmed (`08` Prop. 6.2, 1065 components, no
>   exception), in the refined form of the bullet on in-between nodes: a source or sink pair gets one
>   dot on each strand, an in-between pair none (the sentence "each pair on the cycle receives one dot on
>   each of its two strands" holds only for sources and sinks). As a rule for **all** terms it is not
>   complete: even with the extra "rule H" of `08` §6.3 it fails at 6 of 12 targeted vertices of the
>   `D_6` threshold, 10–12 of 16 of the `E_6`, `E_7` thresholds and on 51 of 89 words of length 8 (four
>   missing families, `08` §7), so "this reproduces all such cases exactly" holds only on the pieces
>   it was fitted to.
> * *The hand-over terms "not yet understood".* They are classified in `08` §1.3, and at the first
>   cyclic step they — together with all dotted terms and coefficients 2 — come out of an exact
>   division by the transport homotopy of Conjecture T (`proofs/11` §§4.4–4.5), which needs no
>   description of them; after a cyclic step out of the recursion of `proofs/13` §6, which fails for
>   three configuration types (several pair choices for one cycle, a cycle through a block, a tadpole).
> * *"No complete closed formula yet outside the cycle-free range."* At the first cyclic step the
>   closed formula is that division (computed, not proved); beyond it, the recursion of `13` with the
>   failures just listed. Link graphs with two cycles remain essentially untested (2 instances in `08`'s
>   data, no rule).

Tools: `interval.py` solves for the true differential with the complete ansatz on a
down-set of the cube (a subcomplex) of a 14–16 strand stack; `cyc_batch.py` lists minimal
cyclic configurations; `pieces/` holds 32 such local solutions for `D_6`, `E_6`, `A_7 ω_4`.

Caveat: on such a piece the correction is unique at 569 of the 750 orders solved; at the
other 181 orders the local system has a kernel and the solver picks the solution with the
fewest terms, which agrees with the tree formula. The extra terms below all arise at orders
where the solution is unique given the lower orders. Totals over the pieces: 36 659 true
terms, of which 35 861 are the tree-formula terms (all present, all with the right
coefficient) and 798 are new.

Findings **[verified on those local pieces]**:

* all tree terms are present with the predicted coefficients; nothing else changes;
* each cyclic configuration contributes extra terms **with one dot**, some with
  coefficient 2, plus dot-free terms with one more power of `r`;
* for a configuration whose link graph `G` is a single 4-cycle through the mover, the extra
  terms are exactly

      Σ_{e on the cycle}  sign(G−e) · mono(G−e) · ( t_{c_x c_y} · [dot on x] + t_{c_y c_x} · [dot on y] ) · β

  i.e. a sum over the spanning trees `G − e`, the left-over link `e = (x, y)` being replaced
  by its "bigon polynomial". Each pair on the cycle receives one dot on each of its two
  strands, the mover two dots. The position of a dot along its strand is fixed by a
  time-ordering rule (`cycle3.py`: draw the events on the right of the red strand from the
  inside out and on the left from the outside in, exchange the two events of `e`, and put the
  dots where the two strands touch). This reproduces all such cases in `D_6`, `E_6`, `A_7`
  exactly;
* equivalently the dotted part is the sum over orientations of `G` in which every pair has
  at least one outgoing link, with weight `∏ t_{tail→head}` and one dot for each surplus
  outgoing link — which suggests the general shape
  `∏_p (r_p ∂_p) ∏_{links} (t_{xy} x_x + t_{yx} x_y)` with Demazure operators `∂_p`;
* in every single-cycle configuration examined, the dotted part is consistent with the same
  spanning-tree expression, with the tree signs `sign(G−e)` of section 2. A pair `X` on the
  cycle receives two dots (one from each of its cycle links). If `X` is a source or a sink of
  the cycle for the order by `b` (it has the smaller `b`, resp. the larger `b`, in both
  links) the two tree signs agree and the dots sit on its left and on its right strand. If
  `X` lies between its two neighbours the tree signs are opposite and both dots sit on the
  same strand, so that only their `r`-correction survives. In all examples the surviving term is a *hand-over*: `r` times the
  diagram in which the strand of `X` does not cross an unaffected strand of its own colour lying
  inside the interval of `X` — on the left if that strand is on the left, on the right if it
  is on the right (checked by moving such a strand across, piece `E6 … I_6-7-12-13-14`).
  The mover always gets one dot at the source and one at the target;
* **additional term type, not yet understood**: dot-free terms in which the strand that
  crosses the red strand is not the one from the mover's slot — the moving strand "hands
  over" to a strand of its own colour instead of crossing it (on the right, on the left, or
  both), so that the bijection of slots is no longer a product of transpositions. They occur
  only next to cyclic configurations, and some of them connect vertices that no
  mover-plus-pairs configuration connects;
* **not yet tested**: link graphs with two or more independent cycles (they need `D_7`, `E_7`
  or larger type `A` pieces).

`CATALOGUE_cyclic.txt` lists every true term beyond the tree formula in the 32 local pieces
(113 families): 336 dotted terms (52 of them with coefficient 2), 99 dot-free terms in which
the mover keeps its slot, 89 in which it changes slot. `cycle3.py` implements the resulting rule for a configuration with one cycle (variant
`mix`): sum over the spanning trees `G − e` with their tree signs and monomials; the left-over
link `e = (x, y)` contributes `t_{c_x c_y}·[dot on x] + t_{c_y c_x}·[dot on y]`, where

* at a source or sink of the cycle the two links of the node put their dots on different
  sides (left strand / right strand; for the mover: source / target), at the touching points
  of the time-ordered drawing;
* at an in-between node `X` each link puts a dot on both strands of `X`, right before or right
  after the move of `X` in the canonical drawing (as the node with the larger `b`: left strand
  before, right strand after; as the node with the smaller `b`: left strand after, right
  strand before). The two links come with opposite tree signs, so only hand-over terms remain.

This reproduces 95 of the 101 components that are targets of a single-cycle configuration in
the 33 local pieces: all 17 in `A_7 ω_4`, all 40 in `D_6`, 38 of 44 in `E_6`. The 6 others
(one piece and its mirror image, cycle not through the mover) involve the hand-over terms
below. About 70 further components (out of about 33 000 compared) differ only by hand-over
terms that land in vertices which are not the target of any mover-plus-pairs configuration.

So: no complete closed formula yet outside the cycle-free range; the data indicate that one
exists (unique solutions, small integer coefficients, clear graph-theoretic structure).
