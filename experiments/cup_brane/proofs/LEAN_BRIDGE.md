# Bridge to Lean: importing the computed projective resolutions

Written 2026-12-11 by the coordinating session of the cup-brane project, for the session that builds the bridge to the
Lean formalisation of KLRW algebras; revised the same day after a discussion with the owner. Repository state: branch
`claude/youthful-ride-a6dudi`, commit `e9d9db0`. **Nothing of the bridge exists yet.** There is no Lean code in this
repository, and the author of this file has not seen the Lean project. What the owner has said about it: the Lean
definition of the algebra is computable, and it currently has **no basis and no normal form**. §6 lists what else has
to be settled against it.

How to read this file. All paths are relative to this folder (`experiments/cup_brane/proofs/`). The statements in §3
are given in words, with as few symbols as possible; each one names its source, and **the source is the statement to
formalise**. A source such as "41 Lemma 41.1" means the lemma with that label in the write-up whose file name starts
with `41_`; search for the bold label (`**Lemma 41.1`) in that file. The write-ups use much more notation than this
file does.

## 1. The idea

This project computes, for a simple Lie algebra and a minuscule weight, an explicit complex of graded projective
modules over the KLRW algebra and claims that it is the minimal projective resolution of one particular simple
module, the "cup". The computation (Python, partly modulo a prime, partly with the Sage package `klrw`) is a search
and is not trusted. Lean does not repeat the search. It reads the result as a *certificate*: a data file that lists,
for each homological degree, the projective summands (each given by an idempotent of the algebra and a grading shift)
and every component of the differential as an explicit element of the algebra, that is, a rational combination of
words in the generators. The importer turns each entry into a term of the formalised algebra. Lean then checks four
finite conditions on these terms: the components have degree 1 between the right idempotents; the differential
squares to zero; the differential is injective on generators; and the number of summands of each kind equals a
predicted count. One general theorem, proved once in Lean, says that a complex satisfying the four conditions is the
minimal resolution of the cup (§3.5, item 12).

Two of these checks are equalities in the algebra (the idempotents are idempotent, and the differential squares to
zero), and they can be decided in two ways; the bridge should have both. *Directly:* give the Lean algebra a
straightening function that rewrites any word into a combination of standard elements using only the defining
relations; an element that straightens to zero is zero. This needs no assumption at all, not even the basis theorem,
and it works with symbolic parameters; it is the path for the small cases. *By evaluation:* let every element act on
polynomial rings and evaluate that action at integer points, which gives linear functionals with exact rational
values. The differential then squares to zero, block by block, if the matrix of these values has rank at least the
known dimension of the target space and the stored quadratic relations vanish on it exactly. This is far cheaper per
block and is the path that scaled in this project, but it rests on the dimension bound and so on the basis theorem.
Statements of independence (the injectivity check) need either the independence half of the basis theorem or an
evaluation witness. What stays outside the per-case check on either path is listed in §2: the structural input of the
general theorem (canonical basis, positivity, linearity of the resolution) comes from the literature and enters Lean
as explicit hypotheses until someone formalises it.

## 2. The trust boundary

| layer | content | how it enters Lean |
|---|---|---|
| per case, decided by Lean | the idempotents are idempotent; the four conditions (§3.8) | computation on imported data: straightening for the small cases, evaluation certificates and compiled evaluation beyond them |
| once, proved in Lean | straightening is sound (item 1); the evaluation layer (items 3–5); the rank certificate (items 8–10); the certificate theorem and its lemmas (items 12–15); rescaling (items 17, 18) | ordinary proofs; none uses anything beyond linear and homological algebra and the presentation |
| once, assumed at first | the independence half of the basis theorem (item 2); the structure theorem from the literature (item 16) | hypotheses of the certificate theorem, stated as a structure so that they can be discharged later |

What each check needs. "The differential squares to zero" and "the idempotents are idempotent", checked by
straightening, need nothing from the third row. The same checks by evaluation need item 2, through the dimension
bound (item 11). The conclusion "minimal resolution of the cup" needs item 16 on either path.

The result of a successful import is therefore a Lean theorem of the form "if items 2 and 16 hold for this Lie algebra
and weight, then the imported complex is the minimal graded projective resolution of the cup".

## 3. Theorems to formalise

### 3.0 Notation and vocabulary

Only the following is used in §3.

| symbol or word | meaning |
|---|---|
| `A` | the KLRW algebra, with its non-zero parameters; generated by idempotents `e(s)`, dots and crossings |
| state `s` | a left-to-right arrangement of red and coloured black strands; `e(s)` is its idempotent and `A·e(s)` its *state projective*, which is usually decomposable |
| `L` | the cup: the simple graded `A`-module that is zero at every state with a black strand outside the red strands |
| type `T`, `g_T`, `P(T)` | a *type* is a label for an indecomposable projective `P(T)`, up to isomorphism and shift. Every state projective is a sum of shifted copies of the `P(T)`, and several states can give the same type, so there are far fewer types than states (`sl_4 ω_2`: 180 states, 34 types). `g_T` is a degree-0 idempotent at one chosen state with `P(T) = A·g_T`, shifted to be self-dual (the shift is stored in the data). The write-ups write `P′_T` |
| `c` | the one type whose projective maps onto `L`: `P(c)` is the projective cover of `L`, and the resolution starts with `X_0 = P(c)` |
| `⟨k⟩` | grading shift: `M⟨k⟩` is `M` with the internal grading moved up by `k` |
| `X_h` | the term of the complex in homological degree `h`; a sum of copies of modules `P(T)⟨h⟩`. The subscript here is a degree, not a type |
| map of degree `m` from `P(T)` to `P(U)` | right multiplication by an element of `g_T·A·g_U` of the corresponding degree. Components of the differential have degree 1; products of two of them have degree 2 |
| `C` | the graded Cartan matrix of the algebra (not of the Lie algebra): a square matrix indexed by the types, whose entry at `(T, U)` is the power series in `q` with coefficient of `q^d` the number of independent maps of degree `d` from `P(T)` to `P(U)`. The write-ups write `C′` |
| block | a pair of types `(T, V)`. Its *2-step paths* are the products of a degree-1 map `T → U` and a degree-1 map `U → V`, over all middle types `U`; its *relations* are the linear relations among them |
| `N` | the dimension of the flag variety `G/P` of the weight; the resolution has length `2N` |

Vocabulary.

* The *graded radical* of a module is the intersection of its maximal graded submodules.
* The *projective cover* of `L` is the indecomposable projective whose only simple quotient is `L`.
* A resolution is *minimal* if every differential maps each term into the radical of the next, equivalently no
  component between indecomposable summands is an isomorphism. Maps from a minimal resolution to a simple module
  then form a complex with zero differential.
* A resolution of `L` is *linear* if `X_h` consists of copies of the `P(T)⟨h⟩` only: the shift equals the homological
  degree.
* Two kinds of types occur. For a *whole type* the idempotent is a short explicit element at one state. For a
  *complement type* it is what remains of a state idempotent after other summands are split off, with a longer
  formula.

### 3.1 Definitions that must agree with this project

These are not theorems, but everything depends on them.

* The presentation of `A`. Statement of record for the cup setting (two red strands):
  [40_main_theorem.md](40_main_theorem.md) §0′, in particular 0′.2 (relations), 0′.3 (graded modules, shifts), 0′.5 (the
  cup). The original presentation with one red strand and integer parameter ring:
  [01_foundations.md](01_foundations.md) §A.1. Conventions shared with the code: [../CONVENTIONS.md](../CONVENTIONS.md).
* The idempotents `g_T`. Whole types: [26_whole_states.md](26_whole_states.md) §1. Complement types:
  [39_sl7_w3.md](39_sl7_w3.md) §6 and [35_complement_types.md](35_complement_types.md); with multiplicities,
  [42_d6w6_preparation.md](42_d6w6_preparation.md) (Theorem 42.2).

### 3.2 Normal form (straightening)

The Lean algebra has no basis or normal form yet. One always exists: for two states, the elements "a monomial in the
dots, times one fixed product of crossings for each colour-matching permutation" form a basis of the elements between
them, over the parameter ring and over every specialisation. The basis depends on the fixed products of crossings and
is infinite, with finite graded pieces.

**1. Straightening is sound.** There is a computable function that rewrites any combination of words into a
combination of the standard elements, and its output equals its input in `A`. Each step is a defining relation: move
dots to the left, apply braid moves, replace a double crossing by its polynomial, and recurse on the number of
crossings. *Consequence:* an element that straightens to zero is zero. *Needs:* nothing. *Source:* the proof of 01
Theorem A.5, part (i).

**2. Independence (the basis theorem).** The standard elements are linearly independent, so straightening decides
equality in `A`. *Needs:* item 3. *Source:* 01 Theorem A.5, parts (ii)–(iv), following Webster; written there for one
red strand. Until this is formalised it is a hypothesis.

The stored data use `klrw`'s words, not a normal form of the Lean project: the importer should multiply the listed
generators and let the straightening function do the rest.

### 3.3 The evaluation layer

**3. The polynomial representation.** Dots act on polynomial rings by multiplication and crossings by explicit
operators, and these satisfy the relations of `A`. *Source:* 01 Definition A.2 and Proposition A.3.

**4. Coefficient form.** Every element acts as a finite sum of terms "coefficient times a renaming of the variables".
The coefficients are uniquely determined rational functions whose denominators are products of differences of
variables on strands of the same colour, and the coefficients of a product follow from those of the factors by an
explicit rule. *Source:* 41 Lemma 41.0, parts (a) and (b), in [41_exact_certificate.md](41_exact_certificate.md) §2.2.

**5. Evaluation functionals.** Fix a point: a value for every black strand, with different values on strands of the
same colour. Evaluating the coefficients of item 4 at the point, and summing over any chosen set of renamings, is a
well-defined linear functional on the elements between two states. At integer points its values are exact rationals.
*Needs:* item 3 only; faithfulness of the representation is not used. *Source:* 41 Lemma 41.0, part (c).

### 3.4 The differential squares to zero: two paths

**Direct path (needs item 1 only).**

**6. Component by component.** For every summand in degree `h` and every summand in degree `h − 2`, the sum of the
products of components through all middle summands straightens to zero.

**7. Block form.** For every block, each stored relation straightens to zero; and every coefficient vector of the
squared differential is a rational combination of stored relations (linear algebra, with the combination as witness).
For `sl_7 ω_3` this is 1 275 203 relations instead of 50 639 376 components (41 §5 and §3.3).

**Evaluation path (needs items 3–5 and 11).**

**8. Rank certificate (linear algebra only).** Suppose some elements lie in a space of dimension at most `b`, and we
have the matrix of values of some linear functionals on them. If the matrix has rank at least `b`, then a linear
combination of the elements is zero exactly when it is zero on the matrix. *Source:* 41 Lemma 41.1, parts (i), (ii).

**9. Rank from a prime.** The rank of a rational matrix is at least the rank of its reduction modulo a prime that
divides no denominator. (In Lean, a non-zero minor or a row reduction is the witness.) *Source:* 41 Lemma 41.1,
part (iii).

**10. The differential squares to zero.** Suppose that at every block item 8 applies to the 2-step paths, with the
functionals of item 5 and the bound of item 11; that every stored relation is zero on the matrix exactly; and that
every coefficient vector of the squared differential is a combination of stored relations. Then the differential
squares to zero. *Source:* 41 Corollary 41.2.

**11. The dimension bound.** For every block `(T, V)`, the space of degree-2 maps from `P(T)` to `P(V)` has dimension
at most the coefficient of `q²` in the Cartan entry at `(T, V)`. This must be a theorem, not an observation (§5,
finding 2). *Needs:* item 2 and the Cartan data. *Source:* 26 Lemma 26.1 and Lemma 26.2 for whole types; 39 §6 for
blocks with a complement type; the hypotheses per kind of block are collected in 41 §2.4.

**Comparison.**

| | direct (items 6, 7) | evaluation (items 8–11) |
|---|---|---|
| proved once in Lean | item 1 | items 3–5, 8–10 |
| assumptions | none | the dimension bound, hence the basis theorem and the Cartan data |
| parameters | symbolic parameters possible | numeric points only; the project ran it with all parameters equal to 1 |
| cost in this project | exact `klrw` products were used for the small cases; about 200 CPU-hours were estimated for `sl_7 ω_3` | 5.2 process-hours for all 1 115 500 blocks of `sl_7 ω_3` |
| ways to go wrong | none logically; time and memory | badly chosen points make wrong relations vanish exactly, so the rank check is essential |
| what else it gives | equalities only | independence, and that the stored relations are all the relations |

Recommended use: the direct path for the small cases, starting with `sl_4 ω_2`; the evaluation path for `sl_7 ω_3`
and beyond; both on the small cases, which tests the Lean evaluator against the algebra. How far the direct path
reaches depends on the speed of straightening in Lean, which is not known.

### 3.5 The certificate theorem

**12. Certificate.** Suppose the modules `P(T)` are indecomposable, self-dual, pairwise non-isomorphic, and as many
as there are simple graded modules up to shift. Let `X` be a complex whose term `X_h` is a sum of copies of the
`P(T)⟨h⟩`, with `X_0 = P(c)`, such that
1. every component is a map of degree 1;
2. the differential squares to zero;
3. for `h ≥ 1`, the differential is injective on the generators of `X_h` (a linear map from the multiplicity spaces
   in degree `h` to degree-1 maps tensored with the multiplicity spaces in degree `h − 1`);
4. the number of copies of each `P(T)⟨h⟩` equals the count of item 15.

Then `X` is the minimal graded projective resolution of `L`. *Needs:* items 13–16; in particular **linearity of the
resolution is an input, not an output**. *Source:* 40 Corollary 40.4 (§2.4); its proof is steps (i)–(v) of 26 Lemma
26.15.

**13. A linear resolution is a Koszul complex.** Let `B` be a non-negatively graded algebra whose degree-0 part is a
product of copies of the field, with finite-dimensional graded pieces. If a simple module has a linear minimal
resolution, that resolution is the Koszul complex built from the degree-1 part of `B` and the kernel of the
multiplication from two degree-1 factors to degree 2. *Source:* 40 Lemma 40.2 (§2.2);
[21_koszul_route.md](21_koszul_route.md) Lemma 4.4.

**14. Reduction to the basic algebra.** Graded `A`-modules are equivalent to graded modules over the endomorphism
algebra of the sum of all `P(T)`; item 16 says this algebra satisfies the hypotheses of item 13. *Source:* 40 Lemma
40.3.

**15. Counts from the Cartan matrix.** Given linearity, the generating function in `t` of the number of copies of
`P(T)⟨h⟩` in `X_h` is the entry at `(T, c)` of the inverse of `C` with `q` replaced by `−t`. *Source:* 26 Lemma 26.6;
equivalently clause 3 of 40 Theorem 40.1, which gives the same numbers as coefficients of an explicit vector in the
canonical basis.

### 3.6 Input from the literature (a hypothesis at first)

**16. Structure theorem.** (a) The `P(T)` are all the indecomposable graded projectives up to shift; they are
self-dual and correspond to Lusztig's canonical basis. (b) Between them there are no maps of negative degree, and in
degree 0 only the scalars on each one. (c) `L` is the simple quotient of `P(c)`. (d) The minimal resolution of `L` is
linear, of length `2N`. *Source:* 40 Theorem 40.1, clauses 1–3 (§2.1); what each part rests on is in 40 §2.5, §2.6 and
§5.1; inside the project, [30_canonical_basis_proof.md](30_canonical_basis_proof.md) Theorem 30.1,
[25_selfduality.md](25_selfduality.md) Corollary 25.7 and [24_literature_koszul.md](24_literature_koszul.md). What is
not proved in the project at all: 40 §6.

Item 2 is the other literature input, until it is formalised.

### 3.7 Parameters

**17. Rescaling.** For two choices of the parameters, all non-zero, there is an isomorphism between the two algebras
that fixes every `e(s)`, preserves the grading and multiplies each generator by an explicit scalar. *Source:* 40
Theorem 40.5 (§3.2).

**18. Transport.** A minimal resolution at one such choice is carried to a minimal resolution at any other. Nothing
is claimed when a parameter is zero, or over the integers. *Source:* 40 Corollary 40.6 and Corollary 40.7.

### 3.8 What the importer must decide per case

1. Each `g_T` is a degree-0 idempotent: by straightening, or by evaluation for the large cases.
2. The Cartan matrix has no negative powers of `q` and its constant term is the identity matrix; the number of types
   is right. With item 16 these give the hypotheses of item 12 on the `P(T)`. Whole types are self-dual
   automatically; complement types by 39 §6.
3. Condition 1 of item 12: each component has the form `g_T · x · g_U` with `x` homogeneous of the right degree.
4. Condition 2: item 6 or 7, or items 8–10 at every block, in exact arithmetic.
5. Condition 3: write the components in a family of degree-1 maps shown independent (by an evaluation witness, or by
   normal forms once item 2 is available), then compute a rank over the rationals.
6. Condition 4: `C`, with `q` replaced by `−t`, times the vector of counts is the unit vector at `c`, up to degree
   `2N`.

How the project checked each of these for `sl_7 ω_3`, and with what grade: 39 §7.2,
[R39_referee.md](R39_referee.md) and [R41_referee.md](R41_referee.md).

## 4. Data to import

| case | types | summands | file | status |
|---|---|---|---|---|
| `sl_4 ω_2` | 34 | 100 | [checks/26_data/kosz26_A3_w2.json](checks/26_data/kosz26_A3_w2.json) | minimal resolution; the only case with a direct exactness check at all 180 states |
| `D_4 ω_1` | 124 | 554 | `checks/26_data/kosz26L_D4_w1.json.gz` | minimal resolution by the certificate |
| `D_6 ω_1` | 1624 | 14 020 | `checks/36_data/kosz_D6_w1.json.gz` | minimal resolution with all parameters 1 |
| `sl_7 ω_3` | 7914 | 191 770 | `checks/39_data/kosz_A6_w3.json.gz` | minimal resolution with all parameters 1, modulo the three items of R41 |
| `D_6 ω_6` | 32 948 | (1 666 274 expected) | `prod_D6_w6.nosync/` | relations only, modulo a prime; no complex; not refereed |

All established cases with their exact statements: 40 §4.4. Current state of every front: [STATUS.md](STATUS.md).

* **Format of the small files** (`kosz26_*`). Two lists. `summands`: one entry per summand, with fields `id`, `type`,
  `h` (homological degree), `state` and `idempotent`. `differential`: one entry per component, with fields `src`,
  `tgt` (summand ids) and `element`. An element is a list of terms with fields `right_state`, `word` (crossings),
  `dots`, `coeff` (a rational number) and `laurent` (powers of the parameters), meaning coefficient × parameters ×
  dots × crossings. Conventions are `klrw`'s: in a product the left factor is applied first, dots sit at the source,
  and a component from summand `a` to summand `b` is right multiplication. Because of `laurent`, these files live
  over the Laurent ring in the parameters. Written by `checks/26_koszul.py`.
* **Format of the large files** (`kosz_*` of 36 and 39). Compact: summands are triples (type, degree, index);
  components are rational scalars times one fixed degree-1 map per pair of types; those maps, the idempotents, the
  relations and the Cartan data are in separate files (`arrows_*`, `idem_*`, `rel_*`, `cartan_*`). Description: 39 §1
  and §8. All parameters are 1 in these files.
* The exact certificate run for `sl_7 ω_3`: [41_exact_certificate.md](41_exact_certificate.md) §3 (code), §5 (the
  run), `checks/41_cert.py`, `checks/41_lib.py`, `checks/41_data/cert_A6_w3_summary.json`.

## 5. Findings that constrain the design

1. **Checks modulo a prime do not prove that the differential squares to zero.** A coefficient changed by a multiple
   of the prime passes every modular test. Vanishing of the stored relations must be exact. R39, finding E1, and 39
   §7.3; 41 §2.1 and §3.4.
2. **On the evaluation path the rank condition is necessary.** At badly chosen points wrong relations vanish exactly;
   the referee found this at 176 of 300 blocks tried, and at 116 of them the rank dropped by exactly one. So the bound
   in item 8 must come from a theorem (item 11). 41 §4.3; R41, question 3, check (ii).
3. **Points.** Strands of the same colour need different values (item 5). Blocks with equal end types need several
   points and at least as many independent sets of values as there are colours; whether a choice suffices is
   certified block by block, not known in advance. 41 §2.4; R41, finding E6.
4. **The Python code sums over groups of renamings before composing**, which is correct only because of a property
   of that code (41 §2.2, the remark after Lemma 41.0). A Lean evaluator should implement item 4 generator by
   generator.
5. **`klrw` against the written presentation** was verified by computation, not proved (01 §A.2). The data files use
   `klrw`'s conventions; signs and parameter conventions have to be matched on the smallest case before anything
   else. The write-ups themselves differ in side: 01 makes the polynomial representation a right module, 40 §0′.3
   works with left graded modules. Names used for different things across the write-ups: 40 §5.2 and §0′.9.
6. **Complement types.** The idempotent formula of 35 needs every summand to occur once and unshifted
   ([R35b_referee.md](R35b_referee.md)); `D_6 ω_6` has repeated and shifted summands, uses 42 Theorem 42.2, and still
   lacks 14 types.
7. **Scale.** Exact products in normal form were the bottleneck of this project: the small cases were verified with
   exact `klrw` products, while for `sl_7 ω_3` (1 115 500 blocks) the same was estimated at about 200 CPU-hours and
   the evaluation certificate took 5.2 process-hours in Python with integer arithmetic. In Lean the large cases will
   need compiled evaluation.

## 6. To settle first, and a suggested order

Known from the owner: the Lean definition of the algebra is computable; it has no basis and no normal form. Still to
settle against the Lean project (the author has not seen it): which presentation it uses (number of red strands,
parameters, order of products, left or right modules, grading); whether it has the polynomial representation; whether
it has graded modules, shifts and complexes; which base ring.

Suggested order:
1. Match conventions on `sl_4 ω_2`: import `kosz26_A3_w2.json` as terms of the Lean algebra.
2. Item 1: the straightening function with its soundness proof.
3. With item 1 alone: the idempotents, and the differential squaring to zero (item 6), for `sl_4 ω_2`. This is the
   first end-to-end result and assumes nothing.
4. Items 3–5 and an evaluator; test it against item 1 on the same case. Then items 8–10, and all of §3.8 for
   `sl_4 ω_2`, with items 2 and 16 as a structure of hypotheses.
5. Items 12–15, the certificate theorem. This is the largest proof and is independent of steps 1–4.
6. Item 2, which removes one hypothesis.
7. Items 17, 18; then the compact format and the larger cases on the evaluation path.

## 7. Related routes

* **Direct exactness for the smallest case, with no literature input beyond the basis theorem.** At each state, the
  part of the complex at that state is a bounded complex of free modules over the symmetric polynomials in the dots
  of each colour. At a state where `L` is zero, a contracting homotopy linear over those polynomials is a finite
  certificate of exactness; at a state where `L` is not zero, a homotopy equivalence with a Koszul complex is. The
  project established exactness for `sl_4 ω_2` at all 180 states by computation and 26 Lemma 26.R1 (26 §4;
  `checks/R26_exact.py`, [R26_referee.md](R26_referee.md), [R21b_referee.md](R21b_referee.md)), but no homotopy has
  been computed. This does not scale beyond the small cases.
* **The unknot needs no differential.** Because the resolution is minimal, the maps from it to `L` form a complex
  with zero differential, so the unknot homology is read off from the number of copies of `P(c)` in each term. Those
  numbers come from item 15 alone, and Lean can check that one identity. It rests on the same item 16. The answer is
  known in closed form: `P(c)` occurs only in even degrees, with the Betti numbers of `G/P` as multiplicities (the
  literature statement that the self-extensions of `L` are the cohomology of `G/P`,
  [24_literature_koszul.md](24_literature_koszul.md); it holds in the stored complexes of `sl_4 ω_2`, `D_4 ω_1` and
  `sl_7 ω_3`).
* **Other knots need the differential.** Braiding is out of scope of this project; the one note on feeding the
  resolution to `klrw`'s braiding functor is [28_using_minres.md](28_using_minres.md).

## 8. House rules of this repository

Nothing under `klrw/` is modified. The PDF in `experiments/` and the folder `prod_D6_w6.nosync/` are never committed.
Work stays on the branch named above. Further rules and the state of running work: [RELAUNCH.md](RELAUNCH.md),
[README_FOR_PROVERS.md](README_FOR_PROVERS.md).
