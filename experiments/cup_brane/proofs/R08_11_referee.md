# R08_11 — Referee report on `08_cyclic_normal_form.md` and `11_comparison_map.md`

## REVIEW NOTES (kept at the top; updated after every statement)

* 2026-11-29. Background read: README_FOR_PROVERS, PROOFS §§1–2, 06 §§1–5, 7.2, 8.0–8.3, 07 §§1–2, 9, 04 §7,
  13 Def. 2.5′ / §3.5. Scripts `checks/R08_*.py`, logs `checks/R08_logs/`. Nothing outside these and this file
  was written.
* All statements refereed (A), Def. 4.5 reimplemented from the text and tested (B, D), the `δ` question (C), the
  counts (E), the reruns (F). All background runs finished.

## Summary verdict

**No fatal error.** Every statement marked [proved] in 08 and 11 is correct; four need small repairs (two
gaps, two imprecise statements), listed below. The main computed claims reproduce, and my independent
implementation of the transport formula (from the text of 11 Def. 4.5 alone, in klrw) confirms Conjecture T on
21 new cycle-free cases (A_2–A_7, D_4–D_6, E_6; multiplicities 3–6; including `ω_3`-type stacks of `sl_6`/`sl_7`,
half-spin `D_6` stacks of 11 and 12 slots, the 13-slot `E_6 ω_1` stack) and, at the first cyclic step, on
35 cyclic words beyond 11's lists (quotient = 08's `N_T^mon`, including the G-representative in all 9 non-unique
length-9 cases). The text of 11 is not affected by 13's sign `δ`; only the definition of the term-by-term
transport `T` in §4.8 needs the sign stated. 08's length-9 counts are partly stale and name a wrong word;
11's `transport_check_A2_len7_mult4.log` is incomplete (60/93) but the claim holds after completion (91/91
cycle-free classes).

**Errors, by severity.**

*Fatal:* none.

*Repairable (gaps in proofs / statements stronger than proved):*
1. **11 Prop. 4.6** (and §0 row 4.6, §5): the identification of the `Y = ∅` part with 07 Prop. 9.2 needs, besides
   (D), that the leftmost-bubble-sort word `β_F` of Def. 4.5 and the klrw basis braid used in 07 give the same
   element; (D) does not cover this. Add it as a hypothesis (computed in 11's wordtest on 4 words; also
   consistent with all my element-level comparisons). (A.2)
2. **11 §5, "for multiplicities ≤ 3, Conjecture T is the same statement as Conjecture H"**: stated as a
   consequence of computations; the text itself says the second kind is "not proved in general". It *is*
   true (given (D) and item 1): Lemma R.1 (A.2) shows that excluded slots of either kind need a colour of
   `{c} ∪ N(c)` four times. Insert Lemma R.1 and cite it. (A.2)
3. **08 Prop. 1.4**: existence of the dot-free monomial ("the unique forest monomial") is not argued; one line
   (orient the cycle) repairs it; "single cycle" should be "connected with exactly one cycle". (A.1)
4. **11 Prop. 5.1**: the step "no forest part by hypothesis" uses 07 Lemma 9.1(b) (a forest of a longer chain
   is a forest of `(c_1)`), which is not cited; and 5.1 is relative to 07 §§2, 9 (not refereed) like Cor. 5.2.
   (A.2)

*Cosmetic / bookkeeping:*
5. 11 Lemma 4.11: the codomain must be the **unblocked** pair sets containing `(j,m)`. (A.2)
6. 08 Prop. 1.3: "a configuration whose link graph has a cycle" needs "connected". (A.1)
7. 08 §8 Comp. 8.1: the length-9 exception is **`112212212`, and also `112221212`** — not `112212112` (which is
   exact); §0, §9 ("12/13"), end of §8 ("9/9") and §10 ("all 9") are stale: final state 13/15, 9 non-unique,
   7 give the G-representative (Remark 8.4 is right). (E.1)
8. 11 Comp. 4.7 cites `transport_check_A2_len7_mult4.log` as complete; it holds 60/93 classes; completed here
   (D.2). 11 Comp. 2.2: `1221222` fails H at steps 6 and 7, not only at the last step. §0 row 4.5 "equal to `H⁺`
   … except `12121122`": also `1221222` (Comp. 2.2). (E.2)
9. 11 §4.8 / §0 row 4.8 / RESUME NOTES: state the sign `δ` of 13 Def. 2.5′ in the definition of `T`; note that
   `11_transport_cyc.py` uses the plain sign (harmless there). (C)
10. 11: "Definition 4.5" and "Lemma 4.5" share a number; script docstrings refer to old numbers (§4.7, Lemma
   4.7). Conjecture T (§0) says "08's normal form `N_T`": should be `N_T^mon` (a family where it is not unique;
   the quotient was the G-representative in every non-unique case computed). (B, D.3)

---

## A. Per-statement verdicts

### A.1 `08_cyclic_normal_form.md`

**Prop. 1.3 — correct as written** (one cosmetic imprecision).
Hypotheses: `(j,F)` a configuration at `I` (PROOFS §1.4), unblocked; `σ = σ(j,F)`, `J` its target. The proof
uses PROOFS Prop. 3 (Tier 1) for the deficit `Δ = D(I) − D(J) − deg β_σ` (its hypothesis "any reduced
diagram of `σ`" covers the klrw basis braid) and 04 Cor. 7.2 (refereed in R04) for the homogeneity
conditions. Line by line:
* unblocked ⇒ the second and third sums of Lemma 1.2 consist of brackets `[c,c′]` with `c ≠ c′`; such a
  bracket is `e_{cc′}` if `c ∼ c′` (a link) and `0` otherwise. So `Δ = Σ_p [c(p),c(p)] + 2Σ_links e`. ✓
* comparing `σ_c`: `n_c = #{p : c(p) = c}`, so the `r`-degree is `|F|`; `ε_{cc′}`: `m_{cc′} + m_{c′c} = L_{cc′}`;
  `ε_{cW}`: `l_c = 0` (also `LR(σ) = ∅`: no strand of `σ(j,F)` crosses `W` from left to right); `δ_c`:
  `a_c = Σ_{c′∼c} m_{cc′} − n_c`. Summing, `Σ a_c = L − |F|` (equivalently: the `q`-coefficient of `Δ` is
  `2(L − |F|)`). ✓
* The statement is about *every* homogeneous basis element; if `L < |F|` (disconnected link graph) or some
  `a_c < 0` there is none, and the statement is vacuous — correct, but worth one sentence.
* *Cosmetic.* "In particular a configuration whose link graph has a cycle (`L > |F|` if connected) has
  no dot-free homogeneous element": without "connected" this is false (e.g. a pure pair-4-cycle together
  with a mover that is linked to nothing has `L = |F|`, and dot-free homogeneous elements of its
  bijection exist, cf. Prop. 1.4). Replace "whose link graph has a cycle" by "whose link graph is
  connected and has a cycle (e.g. a cyclic configuration)". The table in §0 says "cyclic configuration",
  which is connected by definition, so §0 is fine.

**Prop. 1.4 — correct, with a repairable gap.**
* The deficit of `σ_F = ∏(a_p b_p)` (no mover) is `Σ_p [c_p,c_p] + Σ_{interlaced} 2[c_p,c_q]`. The proof only
  says "PROOFS Prop. 3 with the mover's crossings left out". I redid the count: `D(I) − D(J) = Σ_p (d(b_p) −
  d(a_p)) = Σ_p([c_p,c_p] + Σ_{a_p<i<b_p}[c(i),c_p])`; the crossing pairs of `σ_F` are `L_p`–unaffected `y ∉ I`
  and `R_p`–unaffected `y ∈ I` for `a_p < y < b_p`, and `L_p`–`L_q`, `R_p`–`R_q` for nested `p, q` (the strand
  of `a_p` stays left, that of `b_p` stays right, nothing crosses `W`). Nested and disjoint pairs and the
  unaffected slots match; interlaced pairs contribute `2[c_p,c_q]` with no crossing; `L_p, R_p` do not
  cross. ✓ So the dot count `L − |F|` follows exactly as in 1.3. Monotone, homological degree 0, `r`-degree
  `|F|`: ✓.
* *Gap (repairable).* "The element `μβ_σ` with the unique forest monomial" presupposes that a dot-free
  monomial **exists**; uniqueness is the forest argument, existence is not argued. Repair (one line): if
  the link graph is connected with exactly one cycle (`L = |F|`), orient the cycle cyclically and every
  other edge towards the cycle; then every pair `p` has exactly one outgoing edge `p → q`, and
  `μ = ∏_p r_{c(p)} t_{c(p),c(q)}` satisfies `m_{cc′} + m_{c′c} = L_{cc′}` and `Σ_{c′} m_{cc′} = n_c`, i.e. all
  `a_c = 0`. (Also "single cycle" should read "connected, with exactly one cycle"; for a disconnected
  family with `L = |F|` the orientation argument does not apply as stated and existence would need a
  separate argument.)
* The use of the word "gauge direction" is justified only in the sense of 08 §1.1 (`h ∈ (r)`, degree 0,
  homogeneous); that `[h_C, δ₀]` is a kernel vector of `N_T^mon` is a computation (§4), not part of 1.4. Fine.

*Independent tests* (`checks/R08_prop13.py`, own degree calculus from the grading table (F2), not using
Lemma 1.2, PROOFS Prop. 3 or 08's scripts):
* Part A (`R08_logs/prop13_A.log`): 20 000 random (type ∈ {A_2,…,A_5, D_4, D_5, E_6}, red, word of length
  5–11, vertex, unblocked `(j,F)` or pure `F`, `|F| ≤ 5`): 18 801 checked, deficit `q`-part `= 2(L − |F|)`,
  `σ`-part `= |F|`, no `ε_{cW}`-part, `ε`-parts `= 2·links` in every case; 0 failures.
* Part C (`prop13_C.log`): exhaustive over all unblocked connected `(j,F)`, `|F| ≤ 4`, and pure families at
  300 random vertices of each of 8 words not in 08's data (`A_4` `213243213`, `3243213243`, `D_5`
  `3214352313`, `D_4` `2134213242`, `A_2` `2112212112`, `E_6` `4352431465`, the `sl_8 ω_4` and `D_6`
  threshold words): 24 501 trees, 27 cyclic configurations (`L = |F|+1`), 8 pure single cycles (dot-free
  monomial exists and is unique in each); 0 failures.
* Part B (`prop13_B.log`, klrw's own grading via `Cube.eq_degree`): the pure pair-4-cycle
  `(1,7),(2,6),(3,9),(4,8)` of `A_3` `112231122` (red 3) at `{6,7,8,9}` and `{5,…,9}`: exactly one dot-free
  homogeneous monomial (`r_1²r_2²t_12²t_21²`); the cyclic configuration `(6; (1,5),(2,7),(3,8))` of `D_4`
  `213422132` (red 2): the three degree-allowed monomials all carry one dot and are homogeneous in klrw.

### A.2 `11_comparison_map.md`

**Remark 1.1 — correct as written.** With `[d′,h] := (d′⊗1)h + h(1⊗d′)` (a sum, as in 06 Remark 8.0(c);
the notation should be defined once — cosmetic), (★) reads `ζ_m F + [d′,h] = Φ`, additive in `(h, F)`;
the solution set is empty or a translate of `{(h₀,F₀) : ζ_m F₀ = −[d′,h₀]}`; `F₀` is determined by `h₀`
by 06 Prop. 4.4 (injectivity, F1′); for fixed `F` the fibre is a translate of `{h₀ : [d′,h₀] = 0}`. The gauge
`(h,F) ↦ (h − ζ_m k, F + [d′,k])` preserves (★) because `(d′⊗1)ζ_m = ζ_m(d′⊗1)` (06 Prop. 4.4: `ζ_m`
commutes with `a⊗1`, `1⊗a`); I checked the cancellation term by term. "Linear" is over `ℚ` (or `ℤ`) in the
coefficients of an ansatz, which is how `11_step.py` uses it. ✓

**Lemma 4.5 — correct as written.** Put `V = (I∖m)∪j`. The admissible pair sets coincide: `a ∉ V ⟺ a ∉ I,
a ≠ j`; `b ∈ V, b ≠ j ⟺ b ∈ I, b < m`. Interlacing with the arc `(j,m)` for `b < m` is `a < j < b` (the other
interlacing `j < a < m < b` is impossible). Hence "no pair of colour `c` interlaced with the arc" = "no pair
blocked by the mover", root edges = links to the mover, pair–pair conditions identical; connectors agree
(root child: `j`; child `q` of `p`: `b_p` if `a_p < a_q`, `a_p` otherwise = the slot of `p` inside `(a_q,b_q)`);
targets: `J = J_tree ∪ {j}`. ✓ *Remark (not an error, but it matters for 13):* the lemma does **not** say that
the signs agree, and they do not: the connector `j` of a root child lies in `V` but not in `I`, so the
`(−1)^{[x_q ∈ ·]}` factors differ by `(−1)^{n_root}`; together with the Koszul signs this is exactly 13's `δ`
(see C below). It would help to state this in the lemma. Brute-force check (`R08_lemmas.py`, G): 0 failures.

**Lemma 4.11 — correct, with a cosmetic imprecision in the statement.** Same argument: `(j,m)` is a pair at `I`
(`j ∉ I ∋ m`, same colour); `p` interlaced with `(j,m)` ⟺ `a_p < j < b_p`; blocked by the mover ⟺ blocked with
`(j,m)`; linked to the mover ⟺ linked to `(j,m)`; pair–pair relations unchanged. The codomain must be "the
**unblocked** sets of exchange pairs at `I` containing `(j,m)`" — as written ("the sets of exchange pairs …")
the map is not onto (a blocked set containing `(j,m)` has no preimage among the unblocked configurations).
"Otherwise only pairs with `b < m`" is automatic (disjointness from `(j,m)`). Repair: insert "unblocked".
Brute-force check (`R08_lemmas.py`, G): blocked ⟺ blocked, link graphs equal, 0 failures.

**Prop. 4.6 — the coefficient part is correct; the statement needs one more hypothesis than it lists.**
* The expansion is right: at the letter of `LS_j` where the strand `j` passes `y ∈ Λ_j` the state is `(y, j)`
  (both colour `c`); (S) `x_1ψ − ψx_2 = r_c` gives `ψ·(x_y − x_m)_{after} = (x_y − x_m)_{before}·ψ − r_c` (`x_m`
  commutes: strand `m` is on the right). After its letter `y` is not crossed again by `LS_j`, and the letters
  before it do not involve `y` or `m`. So `LS_j·W″ = Σ_{Y⊆Λ∖Λ′}(−r_c)^{|Y|} ∏_{y∈(Λ∖Λ′)∖Y}(x_y − x_m)_{src}·LS_j^{Y}`
  (`LS^Y`: the position word with the letters of `Y` omitted). The further expansion of `W′` through `LS^Y`
  is legitimate too: in `LS^Y` the moving strand at the letter of `y′ ∈ Λ′` may be some `y ∈ Y` instead of `j`,
  but it has colour `c`, and (S) only involves the dot of `y′` and `x_m`. ✓ The `Y = ∅` term has the
  coefficient of 07 Prop. 9.2 (`κ = ε(I;j,F)(−r_c)κ_F`, `Z_j = Z_c`, same sign `ε`). ✓
* *Gap (repairable).* The identification of the `Y = ∅` term with "07 Prop. 9.2" needs, besides (D), that
  `β_F` of Def. 4.5 (the **leftmost bubble sort** word) and `β_F` of 07 Prop. 9.2 (the **klrw basis braid**
  of the remaining permutation) give the same element. (D) as stated in 07 is about the basis braids only.
  This is the "dependence on the reduced word" of §4.5, computed on 4 words but not proved. Repair: list
  it as a second hypothesis of Prop. 4.6 (or define `β_F` in Def. 4.5 as the basis braid, which the
  wordtest shows gives the same rows in the cases tested).
* The sentence after the proof ("as far as the bijections go, H = transport minus both kinds, `H⁺` =
  transport minus the second kind; that the coefficients agree … is computed … not proved") is correctly
  labelled. My element-level comparison (`R08_compareH.py`, below) confirms it in every vertex tested.

**Prop. 5.1 — correct, with a missing citation.** `β_∅`: after `LS_j` the left block of `s_1` equals that of
`s_2` (`j` at the far left, then the left slots of `(j,m)` in decreasing order, then the left slots `< j`), so
the remaining permutation moves only the strand `m` from `+m` to `+j` past the right slots in `(j,m)`; its
reduced word has pairwise distinct, consecutive letters, hence is unique (no commutation or braid move
applies), and the bubble sort produces it: `β_∅ = Seg_0^j`. ✓ `Z_j` commutes with `LS_j` because the strands
`s ∈ I` and `s < j` keep their positions. ✓ `ε(I;j)` agrees with 07's sign. ✓ The last step, "there is no forest
part by hypothesis", uses that a hanging forest of a longer chain `𝔠 ∋ c_1 = j` is a hanging forest of `(j)`:
this is 07 Lemma 9.1(b) (proved in 07, not refereed) and should be cited. (I re-derived it: a relevant pair
above `j` with a chain point inside is interlaced with two arcs, giving either a block or two root edges;
pairs straddling `j` meet exactly one arc.) The proof also uses 07 Prop. 2.6 (not refereed). Repair: cite
07 Lemma 9.1(b) and say that 5.1 is relative to 07 §§2, 9.

**Cor. 5.2 — correct relative to 07 Theorems H1a, H1 (which the text says are not refereed).** With every
colour other than `c` at most once, every pair has colour `c`; a pair of colour `c` has no root edge and no
pair–pair edge, so the graph on `{root} ⊔ F` has no edges and is a tree only for `F = ∅`. So `𝔉_j(I) = {∅}`
everywhere and 5.1 applies. ✓

**Prop. 5.3 — correct as written** (trivial: `j, y = a_q, b_q, m` are four distinct slots of colour `c`).

**The paragraph after Prop. 5.3 and "Consequence for C1′ on minuscule stacks" — the claim is right, but it
is not established in the text; here is a proof.** The text says "An excluded slot of the second kind …
Not proved in general" and then concludes "for multiplicities ≤ 3, Conjecture T is … the same statement as
Conjecture H". As written this conclusion rests on "the computations above". It can be proved:

> **Lemma R.1.** If an excluded slot of the second kind exists for `(I, j, F)`, then either `c` occurs at least
> five times in `w`, or some colour `c′ ∼ c` occurs at least four times, or `c` occurs at least four times.
> In particular, if every colour occurs at most three times, `Λ′_j = Λ_j` for all `(I,j,F)` (with Prop. 5.3).
>
> *Proof.* Let `y ∈ Λ_j` lie inside a relevant `B ∈ F` with `a_B > j`; so `j < a_B < y < b_B < m`. If `c(B) = c`,
> then `j, a_B, y, b_B, m` are five slots of colour `c`. Otherwise `c(B) = c′ ∼ c`. `B` is nested in the arc,
> so it is not a root child; let `root – P_1 – ⋯ – P_k = B` (`k ≥ 2`) be its path in the tree. `c(P_1) ∼ c`
> (root edge) and consecutive pairs have adjacent colours. If `c(P_1) = c′`, then `P_1, B` are two disjoint
> pairs of colour `c′`: four slots of colour `c′`. If `c(P_1) ≠ c′`, the colour walk `c(P_1), …, c(P_k)`
> joins two distinct neighbours of `c` in the Dynkin forest, so it passes through `c`: some `P_i` has colour
> `c`, and `j, a_{P_i}, b_{P_i}, m` are four slots of colour `c` (`P_i ∌ j`, `b_{P_i} < m`). ∎

So for multiplicities ≤ 3 there are no excluded slots, the transport row is the compact form of 07 Prop. 9.2
summed over all `(j, F)`, i.e. the row of Conjecture H, **given (D) and the word-independence of `β_F`**
(the two diagram identities). This is what §5 wants; I propose to insert Lemma R.1 after Prop. 5.3 and to
replace "by Prop. 4.6, Prop. 5.3 and the computations above" by "by Prop. 4.6, Prop. 5.3 and Lemma R.1,
modulo (D) and the word-independence of `β_F`". Checked: `R08_excluded.py` (`R08_logs/excluded.log`) —
12 163 random vertices of random words of types A_2–A_4, D_4, D_5, E_6 (348 first-kind and 114 second-kind
excluded slots) and 46 880 vertices of all prefixes (length ≤ 15) of the minuscule words of `words.json`:
0 violations of Prop. 5.3 or Lemma R.1; in the minuscule stacks excluded slots occur only in the cyclic
prefixes `D_6` 14, `E_6` 14/15, `E_7` 15 (multiplicity 4). And element-level (`R08_compareH.py`, below):
in every multiplicity-≤3 word tested — cycle-free or cyclic — the transport row equals the H row at every
vertex.
*Observation (not a claim):* when only the last colour is bounded (`c` exactly three times) a second-kind slot
can occur with an adjacent colour four times (11's `212312231`); a random search (`R08_search2nd.py`,
`R08_logs/search2nd.log`: 25 such words in A_3, A_4, D_4, lengths 9–10) found them **only in words whose prefix
is already cyclic**, so at the first cyclic step and for cycle-free words with `c` at most three times the
transport row may always be the H row; I did not prove this.

## B. Definition 4.5 (Conjecture T): complete and unambiguous

**Verdict: complete; a reader can implement it from the text alone.** I did so (`checks/R08_transport.py`,
written from Def. 4.5 before reading `11_transport.py`, `11_transport_text.py` or `11_transport_cyc.py`), in
klrw (not in 07's labelled engine), with my own forest enumeration (all subsets of disjoint pairs, then
the three conditions), my own bubble sort and my own Koszul/connector signs, and with the tree formula from
`formula.py`/`sample_verify.element` (the authoritative statement of signs, README). The check is (★) in the
form of 07 (1.1), `E′(I→K) = Φ_m(I)[K = I∖m] + Σ_{J∋m} d_w(I→J)h(J→K) − Σ_{J∌m} h(I→J)d_w(J→K) − ζ_m(I)F(I→K)`,
with `F` = the tree formula (cycle-free) or the stored `N_T^mon` (cyclic); `E′ = 0` in every component ⟺ the
division is exact and the quotient is `F`. Only points a reader has to supply, none of them a real ambiguity:
1-based positions (implied by the `ψ_i` convention); that (★) uses `d′⊗1 = −d_w|_{C_R}` (06 Prop. 5.2 / 05
Lemma 3.2; Def. 4.5 refers to (★) of §1.2 without restating it); `ψ` (not `φ`) in `LS_j` and `β_F` (the text
says "ψ-word", correctly). The assertion "the `n` positions immediately to the left of `j` are exactly these
slots" is true (checked by an `assert` at every vertex of every run).

*Validation and negative controls* (`R08_logs/validate.log`): `111, 1111, 12121, 122122, 1221222, 1222122,
1211211` (A_2, red 1): exact at the last step (the last three are where H resp. `H⁺` fail). Forest terms
with the opposite sign: `12121`, `122122` fail; `W_j` read at the source (all hand-overs excluded):
`1111`, `122122`, `1221222` fail.

*After finishing, I read the authors' two implementations.* `11_transport.transport_row` (klrw) and
`11_transport_text.py` (07 engine) implement the same reading as mine, letter by letter: `LS_j =
(p−1, …, p−n)`, `Z_j` at the source, `W_j` at `s_1`, `κ` with `(−1)^{[x_q∈I]}`, connectors `j`/`b_p`/`a_p`, the
leftmost bubble sort to `σ^{-1}·std J`. So the three implementations correspond to the same (and only
natural) reading of the text; I found no reading on which they could differ.

*Numbering (cosmetic).* "Definition 4.5" and "Lemma 4.5" share a number (and "Computation 4.7", "Computation
4.8" sit in §§4.5, 4.7, next to sections 4.7, 4.8); the docstring of `11_transport.py` still says "11 §4.7" and
"11 Lemma 4.7". Renumber the definition (e.g. Definition 4.4).

## C. The sign `δ` of 13 Def. 2.5′: the text of 11 is not affected, only `11_transport_cyc.py`

13 Def. 2.5′ defines the term-by-term transport `T(aβ_τ) = δ·(−r_c)·a·Z_s LS_s W_s β` with `δ = ε(I, τ∘(s k))·
κ_V(τ)·(−1)^{n_root}` and reports that without `δ` (as in `11_transport_cyc.py`) `T(tree terms)` differs from the
transport row of Def. 4.5 where `δ = −1` (`221322123`, `122132213`).

*Why `δ` is forced, from 11's own text.* For a tree term `t` of `d′` at `V = (I∖m)∪j` with mover `j` and forest
`F`, its coefficient is `κ(V;j,F)·(−1)^{#{q : x_q ∈ V}}·∏ r t`; the Def. 4.5 term at `I` with the same `F` (Lemma
4.5) has `ε(I;σ)·(−1)^{#{q : x_q ∈ I}}·(−r_c)·∏ r t`. The connectors differ in membership only for `x_q = j`
(`j ∈ V`, `j ∉ I`), i.e. for the root children: `(−1)^{#{x_q∈I}} = (−1)^{#{x_q∈V}}(−1)^{n_root}`. So "Def. 4.5
term" `= (−r_c)·coeff(t)·ε·κ·(−1)^{n_root} = δ·(−r_c)·coeff(t)`: `δ` is exactly the sign that makes the
re-routing of a tree term equal to its Def. 4.5 term. Def. 4.5 and Conjecture T are therefore untouched.

*Where 11 uses term-by-term transport, and whether it matters.*
1. `11_transport_cyc.py` (§4.7(b), §4.8 "the plain recursion is false", §6 "Failed attempts"): the tree part of
   `h` is `11_transport.transport_row` (Def. 4.5, correct sign); only the transported **non-tree** terms of the
   prefix differential enter, and they enter as columns with **free** integer coefficients `λ_T`. Rank,
   solvability and "rank defect 1" are invariant under multiplying columns by `±1`, so every span/rank
   statement of 11 (including "even the span of all such transports leaves a rank defect") holds as stated.
2. The signed values reported for `12211221` (`λ_T = ±1`, "the three monomials of the dotted term get `+1, +1,
   −1`", the dot pattern `(x_1 + x_4 − 2x_5)`) are relative to the plain sign; I computed `δ` for all 10 non-tree
   terms of `N_T(1221122)` (the component `{4,5,6,7} → {1,2,3}`, mover 5): `δ = +1` for each (`ε = κ_V = ±1`
   together, `n_root = 2`). So these values are also unaffected.

*What must be changed in 11 (text):* where `T` is defined in words (§0 row 4.8, §4.8 first paragraph of "So:
after a cyclic step …", and the RESUME NOTES), replace "T re-routing every klrw term of `d_{m−1}` with mover `j`
as in Def. 4.5 (dots carried along)" by "… with the sign `δ` of 13 Def. 2.5′ (so that `T` of a tree term is
its Def. 4.5 term)", and add one sentence that `11_transport_cyc.py` uses the plain sign `(−r_c)·coeff`, which is
harmless there because the transported terms carry free coefficients and `δ = +1` on all of them for
`12211221`. *In the script:* the docstring of `11_transport_cyc.transported` should say that its sign is not
Def. 4.5's when `δ = −1` (13's `T_SIGN=delta` is the corrected version). No numerical statement of 11 changes.

## D. Independent tests of Conjecture T (own implementation `R08_transport.py`)

**D.1 Cycle-free words not in the authors' lists, quotient = tree formula.** `E′ = 0` (07 (1.1) with `F` = tree
formula) in every component; "all" = every step `k` whose colour occurs earlier (the prefix `w_{≤k}` as its own
last step; by 06 Remark 5.3 this is the chain-map property of `Γ^{(k)}`). Logs `R08_logs/tn_*.log`, `tn2_*.log`.

| type, red, word | strands | max mult (last colour) | steps | result |
|---|---|---|---|---|
| A_2, 1, `12122212` | 8 | 5 (5) | all | exact |
| A_2, 1, `12212212` | 8 | 5 (5) | all | exact (vertices with both kinds of excluded slots) |
| A_2, 1, `12112111` | 8 | 6 (6) | all | exact (both kinds) |
| A_2, 1, `121222122` | 9 | 6 (6) | last | exact (both kinds, 12 vertices) |
| A_2, 2, `12122212` (contractible cube) | 8 | 5 | all | exact |
| A_3, 2, `21321232` | 8 | 4 (4) | all | exact |
| A_3, 3, `32123213` | 8 | 3 (3) | all | exact |
| A_4, 2, `213243212` | 9 | 4 (4) | last | exact |
| A_5, 3, `3214325433` (the `sl_6 ω_3` box followed by a further 3) | 10 | 4 (4) | last | exact |
| A_6, 3, `3425316423` (`Λ³ℂ⁷`, shape (4,3,3); `ω_3`-type stack) | 10 | 3 (3) | last | exact |
| A_7, 4, `432154326543` (`sl_8 ω_4` stack, 12 slots) | 12 | 3 (3) | last | exact (23 520 components) |
| D_4, 1, `12324212` | 8 | 4 (4) | all | exact |
| D_4, 2, `21342132` | 8 | 3 (3) | all | exact |
| D_5, 3, `32143523` | 8 | 3 (3) | all | exact |
| D_5, 3, `3214352313` | 10 | 4 (4) | last | exact |
| D_6, 6, `64321543264` (half-spin stack, 11 slots) | 11 | 3 (3) | last | exact |
| D_6, 6, `643215432643` (half-spin stack, 12 slots) | 12 | 3 (3) | last | exact (23 524 components) |
| E_6, 1, `1342543165423` (`ω_1` stack, 13 slots) | 13 | 3 (3) | last | exact |
| Cor. 5.2 words: A_3, 1, `1222232`; D_4, 2, `1222432`; A_2, 2, `11111` | 7, 7, 5 | 5 | all | exact |

21 new (type, red, word) cases (at least ten were asked for), all exact; no counterexample to Conjecture T.

**D.2 The authors' list `list_A2_len7_mult4.txt`, completed.** Own implementation, all 93 classes, every step
(`R08_logs/transport_own_A2_len7_mult4.log`): the 91 cycle-free classes are exact at every step; the two cyclic
classes `1122112`, `1221122` fail only at the last step (as they must: there `F` = tree formula is not a
differential). The authors' `11_transport.py check` on the 33 classes missing from their log
(`R08_logs/transport_check_A2_len7_mult4_rest.log`): 32 cycle-free classes `YYYYYYY`, `1221122` `YYYYYYN`.
With the 60 classes of `11_logs/transport_check_A2_len7_mult4.log` (59 cycle-free, all `Y`; `1122112` `YYYYYYN`)
the claim of 11 Computation 4.7 holds for all 91 cycle-free classes.

**D.3 First cyclic step, quotient vs the stored `N_T^mon` (08), own implementation** (`R08_transport.py json`;
`E′ = 0` with `F` = the stored components `C_R → C_L` ⟺ exact division with quotient `N_T^mon`):
* new cases (not in 11's lists; `R08_logs/json_len8_new.log`): A_3 red 2 `21112211`, `21121211`, `21212211` and
  A_3 red 1 `12232122` (all four are `H⁺` failures of 08 §8), A_2 red 2 `12121122`, `12212122`, `12221122`, D_4
  `12213242`, `13242132` (red 1), `21324213` (red 2): **exact, `= N_T^mon` in every component** (486–1 340
  components each);
* A_2 length 9 (`json_len9.log`, `json_div9.log`): `112212212`, `112221212` — the two `H⁺` failures of 08's
  length-9 list, where `N_T^mon` is not unique (kernels 2 and 12): the transport division is exact and its
  quotient is **exactly the G-representative** (3 999 and 3 803 components);
* `list_division9.txt` (08): all 15 `A_2` words of length 9 with stored files (9 with a kernel) and its 14 `D_4`
  words of length 8: exact, quotient = the stored `N_T^mon` (+G) in every component (`json_div9.log`);
* reproduction of 11's cases: `12121122`, `12212322` (A_3), the 3 E-type N-pieces, `sl_8 ω_4`, `D_6`
  (`json_pieces.log`): exact, `= N_T^mon`; `1221122`: exact, `= N_T^mon`.
* negative controls in this mode (`json_negctrl.log`): forest signs flipped on `112212212`: 1 109 non-zero
  components; `W_j` at the source on the `E_6 ω_1` N-piece: 83 non-zero components (11 Computation 4.7 reports
  the same number, 83, for its own negative control on that piece).

**D.4 Element-level comparison with H and `H⁺`** (`R08_compareH.py`; `R08_logs/cmpH_*.log`; every vertex
`I ∋ m` of the last step, classified by the excluded slots of Prop. 4.6 of its `(j, F)`):

| words | vertices with trivial forests | no excluded slot | only 1st kind | both kinds |
|---|---|---|---|---|
| multiplicity ≤ 3: A_3 `32123213`, `2132213` (cyclic), `1322132` (cyclic), D_4 `21342132`, D_5 `32143523`, A_6 `3425316423`, D_6 `64321543264` | T = H = H⁺ (1 547) | T = H = H⁺ (501) | — | — |
| A_3 `21321232`, D_4 `12324212`, A_4 `213243212` (mult 4) | T = H (376) | T = H (136) | — | — |
| A_2 `12122212`, `12212212`, `12112111`, `121222122`, `122122`, `1221222` | T = H (484) | T = H (206) | T ≠ H, **T = H⁺** (29) | T ≠ H⁺ (17) |

So: Prop. 5.1 holds at all 2 407 vertices where it applies; at every vertex without excluded slots the
transport row is the H row (Prop. 4.6 + (D) + word-independence of `β_F`, in these cases); excluded slots of
the first kind only ⇒ transport = `H⁺` as elements; no "second kind only" vertex occurred.

## E. The counts, resolved from the logs

**E.1 08, length 9, `H⁺` division** (`checks/08_logs/hres_Hplus_9.log`, `08_hsolve.py --residual-only`, list
`08_data/list_division9.txt` = 41 `A_2` + 14 `D_4` words; the run stopped after 15 `A_2` words). The kernel line
of `08_hsolve.py` is printed *before* the header line of its word (source lines 127/133), which makes the log easy
to misread. Correct reading:

| word | `ker N_T^mon` | `H⁺` residual |
|---|---|---|
| `111122112`, `111222112`, `112112211`, `112121212`, `112211112`, `112221112` | 0 | 0 |
| `111212112` (4), `111221112` (2), `111221212` (12), `112112112` (4), `112121112` (4), `112122112` (2), `112212112` (2) | > 0 | 0 (quotient = the G-representative) |
| `112212212` (2) | > 0 | **43 components** (shape `(3 7 4 6 9)`, `|Same| = 4`) |
| `112221212` (12) | > 0 | **39 components** (shape `(3 7 4 5 9)`, `|Same| = 4`) |

So the final state is **13 of 15 exact**; of the **9** words with non-unique `N_T^mon`, the division gives the
G-representative in **7**, the other two are the two `H⁺` failures (`|Same| = 4`). Therefore:
* §8, Computation 8.1, length-9 bullet: "13 of the first 15 exact" is right, but "the exception `112212112`"
  is wrong twice: `112212112` is exact; the exceptions are **`112212212` and `112221212`** (both `|Same| = 4`).
* Remark 8.4 "7 of the 9 non-unique length-9 cases … (the other two are `H⁺`-exceptions with `|Same| = 4`)": right.
* §0 row 8.1 and §9 "12/13 length-9 words" and the end of §8 "9/9 of length 9 so far": stale (states after 13
  resp. 9 words). §10 "in all 9 length-9 cases tested so far this member is the G-representative": stale (it
  was true after 9 words, of which 5 had a kernel). Replace all by "13/15 (`H⁺`), 9 with a kernel, of which 7
  give the G-representative".
* `H⁺′` at length 9 (`08_logs/hres_Hprime.log`): 8 words, all exact (the two `H⁺` failures were not reached).
* **New (R08):** with the transport formula of 11 the division is exact and its quotient is exactly the
  G-representative for `112212212` and `112221212` too, and for every word of `list_division9.txt` with a stored
  `N_T^mon` file — the 15 `A_2` words of length 9 (9 with a kernel) and the 14 `D_4` words of length 8 in that
  list (`R08_logs/json_div9.log`). So "the division picks the G-representative" holds in all 9 non-unique
  length-9 cases once `H⁺` is replaced by the transport formula.
* Length 7–8 counts reproduced from the logs: `H⁺` 68/78 (`|Same|` = 1: 16/16, 2: 21/21, 3: 28/31, 4: 3/10),
  `H⁺′` 75/78, the 10 resp. 3 exceptions as listed.

**E.2 11, `transport_check_A2_len7_mult4.log`.** The log holds 60 of the 93 classes (last write 28 Nov 11:39,
no process running); 11 Computation 4.7 and §0 cite it as complete, and the RESUME NOTES as running. Completed
here (D.2): all 91 cycle-free classes are chain maps at every step (authors' script on the 33 missing classes,
and my implementation on all 93). The claim stands; the citation should point to both logs.
* `Hcheck_A2_len7_mult4.log` (93/93) reproduces Computation 2.2 exactly (H fails on the 8 listed words, `H⁺` on
  `1221222`, `1222122`). Cosmetic: "H fails (at the last step, `1221221` at step 6)" — `1221222` fails at steps 6
  **and** 7 (its prefix is `122122`).
* §0 row 4.5 "equal to `H⁺` componentwise where compared (except `12121122` …)": also `1221222` differs from `H⁺`
  (Computation 2.2 itself says so; rerun: 1 component). Cosmetic inconsistency.

## F. Reruns of the authors' scripts (`R08_logs/rerun_*.log`)

All reproduce their logs exactly:
* `08_hsolve.py A 3 1 12121122 --residual-only`: 7 components (log: 7); `A 2 1 112212212`: kernel 2, 43 components
  (log: same); `08_hplus2.py A 3 1 12212122`: 0 (log: exact with `H⁺′`), `A 3 1 12121122`: 7 (log: 7).
* `08_verify.py` on `A3_W1_12121122`, `A2_W1_112212212`, `E6_W1_14_piece_7-10-11-14_mon`, `A3_W2_2132213`:
  `d² = 0`, homogeneous, no `u`, monotone, all tree terms present.
* `11_local.py A3_W1_12121122 plus`: 366 equal, 7 not divisible (log: same). `11_transport.py local` on the
  `E_6 ω_1` N-piece: 66 equal, 0 not divisible (log: same). `11_transport.py compare`: `12121122` 1 component,
  `1221222` 1 component (logs: same). `11_transport.py exact A 2 1 121212112`: 1300 components, all divisible
  (log: same). `11_transport_text.py A 2 1 1221222`: 2525 classes, 0 non-zero. `11_Hcheck.py`: `122122`
  `H YYYYYN, H⁺ YYYYYY`; `1221222` `H YYYYYNN, H⁺ YYYYYYN` (log: same). `11_step.py A 3 2 2132213 rmin=3 l1`:
  106/9 unknowns, solution space 0, `F = N_T`, ℓ¹-minimal `h = H = H⁺` (52 terms) (§4.2 table: same).

## G. Scripts and logs written by the referee

| script | what | logs |
|---|---|---|
| `checks/R08_prop13.py` | 08 Props. 1.3, 1.4: own degree calculus (A random, C exhaustive on cyclic words), klrw homogeneity (B) | `R08_logs/prop13_{A,B,C}.log` |
| `checks/R08_transport.py` | 11 Def. 4.5 from the text (klrw); (★) at the last step / every step with `F` = tree formula; `json` mode: `F` = a stored 08 normal form; negative controls `--perturb=sign|W` | `tn_*.log`, `tn2_*.log`, `validate.log`, `transport_own_A2_len7_mult4.log`, `json_*.log` |
| `checks/R08_compareH.py` | transport row vs H and `H⁺` rows (06_lib) as elements, vertex by vertex, classified by excluded slots | `cmpH_*.log` |
| `checks/R08_excluded.py` | Prop. 5.3 and Lemma R.1 (pure Python, random words and minuscule prefixes) | `excluded.log` |
| `checks/R08_lemmas.py` | Lemmas 4.5, 4.11 by brute force (pure Python) | `lemmas.log` |
| `checks/R08_search2nd.py` | second-kind slots with the last colour three times | `search2nd.log` |
| (authors' scripts) | completion of `transport_check_A2_len7_mult4`, reruns | `transport_check_A2_len7_mult4_rest.log`, `rerun_*.log` |

`R08_lemmas.py` (`lemmas.log`): 3 360 random `(I, j)` (types A_2–A_4, D_4, D_5, E_6): the forest sets of Def. 4.5
equal `formula.Stack.admissible` of the prefix at `V` with the same connectors (3 973 forests); 9 872 pair sets
containing `(j,m)`: blocked ⟺ the prefix configuration is blocked, and otherwise the link graphs agree (8 294);
0 failures.

