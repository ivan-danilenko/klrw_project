# 14 — The gluing maps of the cup brane by division

## REVISION NOTES (after the referee report `R14_15_referee.md`, 2026-11-29)

The report found no fatal error. The repairs are listed below, by the report's numbering (§C). Statement numbers are
unchanged; inserted items have primes. Everything marked **post-referee** was written after the report and has not
been refereed. My own checks are `checks/F14_prop11.py` (log `checks/F14_logs/prop11_all.log`).

* **C.1, Prop. 1.1, "Equivalently" clause (sign error).** The first version had `Kos(f) = Cone(fι)`, with `ι`
  commuting with the differentials. Read in the twisted-complex convention, that object is not a complex. The clause
  now uses `Kos(f) = (b' ⊕ b'', D_K = d_{b'} − d_{b''} + fι)`. With it, `χ_1 = (1, λH^X, λR^X)` is a **chain map**,
  `χ_2 = (μR^Y, μH^Y, 1)` is an **anti-chain map**, and `χ_1χ_2 = G`. The clause has a new proof (component by
  component), post-referee.
  * New Lemma 1.0′ (post-referee): `ι = (−1)^{|U∩J|}·e` on tree-formula envelopes, with a proof from Prop. 6's sign.
  * New hypotheses of Prop. 1.1: (i) `p` is outermost in the left stack of `S_{J'}` and in the right stack of `S_J`;
    (ii) `α, β ≠ 0`. Also (iii): "gluing component" means an anti-chain map, and non-triviality is not claimed.
  * Counterexample to the setting without (i): `brane_D4_w1` `S_4→S_2`, `S_5→S_4` and `brane_A4_w2` `S_4→S_1`. There
    the vertices `U` and `U∖p` are different idempotents at 16, 16 and 24 of the 32 vertices of `b'`, so `ι` is not
    an identification. Among the remaining vertices, `d_{b'}ι = ιd_{b''}` fails at 16, 0 and 8.
  * Checked by my own exact computation (`F14_prop11.py`, exact elimination over ℚ, direct composition) at 8
    components. Five of them are new against the referee's 12: `sl_5 ω_2` steps 3, 6, 9 and `sl_6 ω_2` steps 5, 11.
    Of the eight, `sl_5 ω_2` step 9 has a unique moving colour, steps 3 and 5 have the twin on the Y side, and the
    other five (`sl_5 ω_2` step 6 and `S_9→S_8` with the data chain, `D_4 ω_3` `S_7→S_6`, `sl_6 ω_2` step 11, and
    `D_4 ω_1` `S_2→S_1`) have it on the X side.
* **"Splits into two one-stack problems"** (report §B.1): now said to hold up to homotopy. The Koszul twists needed to
  identify an X-datum literally with a one-stack datum of `J·p` are named as not derived.
* **C.2, Prop. 3.1 and Thm. 6.3(a): missing hypothesis.** Added: `d'² = 0`, i.e. the tree formula of the prefix is a
  differential. It is known for the stack words of most cases and only computed for those of `sl_6 ω_3` and `D_5 ω_5`
  (said in the text).
* **C.3, Cor. 1.2 and Thm. 6.3(d): overstatement.** What is proved is the reduction (`ζ = 1`, `h = k = 0`, `R = Ψ`,
  `RF = P`). The existence of the dot homotopy `H` is 12 Thm. 2.3 only when both blocks are multiplicity-free.
  Otherwise it is 12 Conj. 6.1, which is computed only.
* **C.4, §4.2 third bullet, §5.2, §7: overstated conclusion of the ideal computation.** The computation excludes only
  homotopies of Koszul form `Σ_j a_j(x)Ψ_j`, transported by the comparison map. The sentence "the true cube has
  strictly more null-homotopic central elements than the intertwiner cube" is downgraded to an unproved remark: it
  would need the Koszul property of `C_Φ`. The label "[proved by a Gröbner computation]" now applies to the ideal
  statement only. The ideal is in fact `(x_1, …, x_4, x_5³)` (report §B.1).
* **Cosmetic, §4.1.** "`c_0` is not null-homotopic" is [computed] at the words where it was computed: `124321` (14)
  and `324123` (the referee's rerun, `R14_logs/rerun_theta_D4w3_324123.log`). It is not a general fact.
* **Cosmetic, Lemma 4.1 and §0.** The `x_j`-leading coefficient of `Q_j` is `(−1)^{N_j}e_j`, because
  `ζ_jζ'_j = (−1)^{N_j}∏(x_a − x_j)²`. So `Q = (−1)^N(e x_m + c_0)`.
* **§7 Status, Thm. 6.3, resume notes:** updated accordingly. No statement was renumbered.

I agree with every point of the report.

## RESUME NOTES (keep at the top; updated after every result)

* **State: round 1 finished** (2026-11-29). §§0–8 written; every quoted number has a log in `checks/14_logs/`. One
  long run (complete ansatz at sl_6 ω_3 step 0) hit its 3500 s timeout while building the ansatz: no result.
* **Main results.**
  1. *Reduction* [proved, Prop. 1.1; hypotheses and the Koszul clause repaired after R14_15]: an adjacent gluing component
     in square form (`G_AC = 0`, `p` outermost in both stacks) is the composite of a chain map and an anti-chain map
     through the Koszul complex of `x_p` (`D_K = d_{b'} − d_{b''} + fι`, `ι = (−1)^{|U∩J|}`); the edges `G_AB, G_BC` are the
     rightward edges `R` of the stacks `J·p`, `K'·p`, and `G_BB = λH^X + μH^Y` with one-sided null-homotopies `H` of the
     renormalised bigon.
  2. *Exact natural identity* [proved given (★); computed]: `(ζΨ)F + [d_L, Ψh] = P` on `C_L` (Prop. 2.1).
  3. *Edges by division* [Def. 3.2 closed formula, Prop. 3.1 proved, computed]: one twin `a`, free linker `z`:
     `k = −r_c(−1)^{#{i∈I:i>z}}[hand-over (a m), z raised]`, `R = ζ'^{-1}(Ψ − d_Lk + kd_R)`; **exact at 68/70 one-twin stack
     words of eight cases**; with the innermost free linker `μR` = 12's `G_BC` (= N's) term by term at 25 of the 34 one-twin
     right stacks (log `cmp_edge_all.log`); at the other 9 N carries the hand-over on a linker with an inner twin (for which
     the bare formula is not exact). Two free linkers give N's two normal forms (Xin5/Xout5), explicit homotopy (§3.3).
  4. *Failures of the edge division*: two twins on one side (sl_6 ω_3 steps 0/29, D_5 ω_5 steps 1/18; complete ansatz at the
     small word `2132132`); one twin without free linker (D_5 ω_5 step 0 right stack, step 19 left).
  5. *(iii) component* [§4]: not a division phenomenon (natural candidates fail; Koszul-form homotopies `Σa_j(x)Ψ_j` of the
     intertwiner cube too weak at D_4 ω_1 step 0, an ideal computation); it is the dot lemma for the constant term `c_0` of
     `(−1)^NQ`, `Q = ⌊P/ζζ'⌋`. **Closed formula for 12's
     normalisation monomials `λ, μ`** (expansion of `c_0` in the renormalised bigons of the block): 110/114 steps; the 4
     others are failing steps of 12. **(iii) coefficients = expansion coefficients**: 98/130 base-vertex coefficients of
     12, the rest in 4 explained classes. With the division edge, the Y part exists in a small ansatz at the failing
     steps D_5 ω_1 step 0 (also with the smaller predicted normalisation) and sl_6 ω_2 step 0.
  6. *Recursion view* [§5]: Y part of the step of `y_j` = one-stack problem of the prefix `w_{≤j}` (Lemma 5.1); the (iii)
     part of a step is built (to leading order) from the edges of the steps above; the naive transport of the Koszul
     structure through the iterated division cannot give it. Whole-brane recursion not built.
* **No full solver-free generator**: the (iii) component has no formula (open), so the brief's direct-composition tests
  (a)–(c) were run only for the pieces (edges, normalisation, coefficients), not for a whole division generator.
* **Background runs (check the logs):** `14_logs/redge_full_A5w3_s0.log` (complete ansatz, anti-chain edge with `(ii)` at
  sl_6 ω_3 step 0; timed out after 3500 s without output — inconclusive), `14_logs/hsolve_A5w2_s0.log` (done: solvable), `14_logs/hsolve_D5w1_s0_pred.log`
  (done: solvable), `14_logs/cmp_edge_all.log` (done).  Only the first may still be running.  Rerun commands: §8.
* **Next (if resumed):** (a) edges for two twins / no free linker (decide whether `G_AC ≠ 0` is forced); (b) the (iii)
  component as `Σ μγ_q (1⊗(R_q+H_q))^{ext}` + division part + exchange corrections (§5.3), tested by direct composition;
  (c) port the one-stack constructions into 12's two-stack envelopes and run `12_lib.check_all` + the H_0 test.

---

## 0. Conventions

`PROOFS.md` §1, README (product `ab` = first `a`; `φ = (x_1 − x_2)ψ − r`), 06 §§1–5, 09 §§0–1, 11 §4.5,
12 §§0–1, 13 §6.

**One stack.** A stack word `w = w'·m` (innermost first, `m` the outermost = last slot), red colour `k`,
`c = c(m)`, `Same = {a < m : c(a) = c}`, `N = |Same|`. Cube `C(w)` (06_lib: vertices `I ⊆ {1..m}`,
`std(I)` = (slots not in `I` decreasing, `W`, slots of `I` increasing), tree differential `d`, klrw basis
braids, dots at the source).
* `C_L` = the vertices with `m ∉ I` (strand `m` at the far left), `C_R` = those with `m ∈ I` (far right);
  `d_L`, `d_R` = the components of `d` inside `C_L`, `C_R` (`d_L = 1 ⊗ d'`, `d_R = −d' ⊗ 1`);
  `F` = the components `C_R → C_L` (elementary move of `m` and the trees with a pair `(a, m)`).
* `Φ(I)`, `I ∈ C_R`: the leftward natural move of `m` (06 Def. 4.1); `Ψ(I) : I → I ∪ m`, `I ∈ C_L`: the
  **rightward** natural move, `Ψ(I) = 𝒟(std I → std(I ∪ m))` (φ at every crossing of `m` with a twin).
* `h` = 11's transport formula at the last step (11 Def. 4.5), components `C_R → C_L` (diagonal `ζ` removed).
* `ζ = ∏_{a∈Same}(x_a − x_m)`, `ζ' = ∏_{a∈Same}(x_m − x_a) = (−1)^N ζ` (labelled dots at the source).
* `P = ∏_{z ≠ m} q_{mz}` (06 Def. 3.4, `z` over all other strands, `W` included): the labelled bigon of `m`.
* `Q := ⌊P/ζζ'⌋_{x_m}`: the quotient of the Euclidean division of `P` by the monic (up to sign) `ζζ'` in the
  variable `x_m`, coefficients in the other dots; `Q = (−1)^N(e x_m + c_0)` with `e` the `x_m`-leading coefficient of `P`
  (= `e_Y` of 09 §2 for a right stack, `e_X` for a left stack) and `c_0` linear in the prefix dots (the sign: `ζζ' =
  (−1)^N∏_a(x_a − x_m)²` has `x_m`-leading coefficient `(−1)^N`; corrected after R14_15, the first version wrote
  `Q = e x_m + c_0`).
* `(★)` = 06 Prop. 5.2's relation `Φ = ζF + h d_L − d_R h` for the transport `h` (11 Def. 4.5; computed on all
  491 classes of length ≤ 6 and the minuscule words of 11 §4.5; re-checked here on every word used, §2).

**Two stacks (one adjacent step, 09 §1).** `J' = J ⊔ {p}`, `X` = left stack of `S_J` (word `J`, red `kL`),
`Y` = right stack of `S_{J'}` (word `K'`, red `kR`). Positions of `p`: `a` (far left), `b'` (`B_L`, in `S_{J'}`),
`b''` (`B_R`, in `S_J`), `c` (far right). `S_{J'} = Cone(F^X : b' → a)`, `S_J = Cone(F^Y : c → b'')`. The left stack of
`S_{J'}` is the stack word `J·p` (red `kL`) with `C_L = a`, `C_R = b'`; the right stack of `S_J` is `K'·p` (red `kR`)
with `C_L = b''`, `C_R = c`. So **both rightward edges are the map "`R : C_L → C_R`" of a stack word**
(`G_AB` for `J·p`, `G_BC` for `K'·p`), and only the homotopy part differs between the two sides.

---

## 1. Reduction: a gluing component is a composite of two one-stack maps  **[proved; hypotheses and the Koszul clause repaired after R14_15]**

**Standing hypothesis of §1 (made explicit after R14_15).** `p` is the **outermost** element of the left stack of
`S_{J'}` (the last letter of the word `J·p`) and of the right stack of `S_J` (the last letter of `K'·p`). This holds
for 12's chains: `12_lib.StepData` and `12_scale.choose_chains` append `p` as the last letter on both sides. These are
the chains of every component of 14 and of all 47 `first_*` records of 15, checked. It fails for many first-order
components of 15's branes, which have one chain per envelope: 2 of 8 in `D_4 ω_1`, 12 of 20 in `sl_6 ω_2`. Without it,
the identification of `b'` with `b''` is not available, and the cone decompositions `S_{J'} = Cone(F^X : b' → a)`,
`S_J = Cone(F^Y : c → b'')` of §0 need not hold: a pair `(p, b)` with `b` outer to `p` would give components `a → b'`. Example (`checks/F14_prop11.py`, log `F14_logs/prop11_all.log`): in `15_data/brane_D4_w1.json`
the components `S_4 → S_2` (`p = p4`, left stack of `S_{J'}` = `p1 p2 p4`, right stack of `S_J` = `p6 p5 p4 p3`) and
`S_5 → S_4` have `p` not outermost. There, at 16 of the 32 vertices `U` of `b'`, the idempotents `e_U` (in `S_{J'}`)
and `e_{U∖p}` (in `S_J`) are different states, because the strand of `p` sits elsewhere. So no "identification"
`ι` exists, and the signed identity fails to intertwine `d_{b'}` and `d_{b''}` at 16 vertices of `S_4 → S_2`.
`brane_A4_w2` `S_4 → S_1` behaves the same way: 24 vertices with different states, 8 failures.

**Lemma 1.0′ (the identification `ι`) [proved; post-referee].** Assume the standing hypothesis, tree-formula envelopes
(`formula.py`, global numbering, i.e. Prop. 6's sign: a term of the left stack carries `(−1)^{|U_R|}`, `U_R` = the
up elements of the right stack). For `U ∈ b'` the states of `U` in `S_{J'}` and of `U ∖ p` in `S_J` coincide. Put
`ι(U) := (−1)^{|U∩J|}·e_U : U → U ∖ p`. Then `d_{b'}ι = ιd_{b''}`, where `d_{b'}`, `d_{b''}` are the components of the
envelope differentials inside `b'` and `b''`.

*Proof.* *States.* In `S_{J'}` the left block is (down elements of `J` decreasing, `W_L`, up elements of `J·p`
increasing). Since `p` is the outermost slot and is up, `p` is the last strand of that block. In `S_J` the right block
is (down elements of `K'·p` decreasing, `W_R`, up elements increasing). Since `p` is outermost and down, `p` is the
first strand of that block. Both sequences are therefore (left block of `J` at `U_X`, then `p`, then the right block
of `K'` at `U_Y`).

*Terms.* The terms of `d_{b'}` and of `d_{b''}` are of two kinds.
* A term with mover in `J` (resp. in `K'`) involves only pairs inside `J` (resp. `K'`). A pair `(a, p)` lowers `p`;
  such a term belongs to `F^X`, not to `d_{b'}`. A pair `(p, b)` would need `b` outer to `p`.
* `p` is outside every pair of `J` and of `K'`, so it is neither a member nor a linker. Hence the configurations, link
  graphs, connectors and monomials of these terms are the same at `U` (in `S_{J'}`) and at `U ∖ p` (in `S_J`).
* The basis braids are equal. A `J`-mover lands left of `W_L` and a raised pair member lands among the up elements of
  `J`, both left of `p`. Dually, a `K'`-mover lands among the down elements of `K'`, right of `p`. So the strand of `p`
  is crossed in neither envelope, and the permutations agree on the common state sequence.

*Signs.* The sign of a term (`formula.py`, `Stack.sign`) is
* `(−1)^{#{i∈I : i after the mover}}` times the sign of the substituted permutation of `I`,
* times `(−1)` for every connector in `I`.

Only the first factor can differ.
* For a mover in `K'` the elements of `I` after it are those of `K'` in both envelopes: `p` precedes the right stack
  in `S_{J'}`, and `p ∉ I` in `S_J`.
* For a mover in `J` they are (those of `J`) + `U_Y` + one more in `S_{J'}`, namely `p ∈ I` after every slot of `J`.
  In `S_J` they are (those of `J`) + `U_Y`.

So the `K'`-terms of `d_{b'}` and `d_{b''}` are equal, and the `J`-terms are opposite. A `J`-term changes `|U ∩ J|` by
exactly one: the mover goes down, and each pair exchange inside `J` raises one element and lowers one. A `K'`-term
does not change `U ∩ J`. Hence `d_{b'}(U → W)·(−1)^{|W∩J|} = (−1)^{|U∩J|}·d_{b''}(U∖p → W∖p)` for every edge. ∎

*Check:* `F14_prop11.py` verifies `d_{b'}ι = ιd_{b''}` at every vertex of `b'`, at all 8 components of the table
below. The unsigned identity fails at 16–120 vertices, depending on the component. The referee found the same sign by
propagation along `d` at 12 components (R14_15 §E.2).

For a central polynomial `f` on `b` (e.g. `x_p`, `p` being a spectator there), `fι` commutes with the differentials.
The **Koszul complex** is

    Kos(f) := (b' ⊕ b'',  D_K = d_{b'} − d_{b''} + fι)          (fι : b' → b''),

with `D_K² = 0`, because `d_{b'}fι − fιd_{b''} = f(d_{b'}ι − ιd_{b''}) = 0`. *(Corrected after R14_15.)* The first
version defined `Kos(f) = Cone(fι)` with the total differential `d_{b'} + d_{b''} + fι`. In the twisted-complex
convention this is not a complex: `D² = 2f d_{b'}ι ≠ 0`. `F14_prop11.py` finds `D² ≠ 0` at 31/64 resp. 127/256
sources; the referee found 7/8, 31/32, 127/128 on the sources of `b'`.

**Definition 1.0.** *X-data* for the step: `R^X : a → b''` and `H^X : b' → b''` with
`d R^X + R^X d = 0` and `F^X R^X + d H^X + H^X d = α · x_p ι`. *Y-data*: `R^Y : b' → c`, `H^Y : b' → b''` with
`d R^Y + R^Y d = 0` and `R^Y F^Y + d H^Y + H^Y d = β · x_p ι` (`α, β` monomials in `r, t, u` up to sign).

**Proposition 1.1.** Assume the standing hypothesis of §1 (`p` outermost in both stacks), and let `ι` be as in Lemma
1.0′. Let X- and Y-data be given with `α, β ≠ 0` *(the last two hypotheses made explicit after R14_15)*. Put
`λ = β/g`, `μ = −α/g` (`g` = gcd), so that `λα + μβ = 0`. Then

    G := λ R^X + μ R^Y + (λ H^X + μ H^Y)        (components a → b'', b' → c, b' → b''; no a → c)

is an anti-chain map `S_{J'} → S_J` (`D_{J'}G + GD_J = 0`), i.e. a gluing component in the sense of 12 §0. That it is
not null-homotopic (12's `H_0` test) is not part of the statement.

**Equivalently** *(corrected after R14_15; the proof below is post-referee)*: put `f := λα x_p = −μβ x_p`. Then:
* `χ_1 := (1_{b'}, λH^X, λR^X) : S_{J'} → Kos(f)`, with components `b' → b'`, `b' → b''`, `a → b''`, is a **chain
  map**: `D_{J'}χ_1 = χ_1D_K`;
* `χ_2 := (μR^Y, μH^Y, 1_{b''}) : Kos(f) → S_J`, with components `b' → c`, `b' → b''`, `b'' → b''`, is an
  **anti-chain map**: `D_Kχ_2 + χ_2D_J = 0`;
* `χ_1χ_2 = G`.

Conversely, the chain-map property of `χ_1` is equivalent to the X-data equations with `f = λαx_p`, and the anti-chain
property of `χ_2` to the Y-data equations with `f = −μβx_p`. (The first version asserted that both maps are chain maps
into and out of `Cone(fι)`; that object is not a complex, see above. One may instead twist one of the two maps by the
homological sign.)

*Proof of the main statement.* The components of `D² = 0` on the cone of `G` (09 §0 twisted-complex convention):
* `a → b''`: `d G_AB + G_AB d = λ(dR^X + R^X d) = 0`;
* `b' → c`: `μ(dR^Y + R^Y d) = 0`;
* `a → c`: no path of length two (`G_AC = 0`, `d_J` has no component `b'' → c`, `d_{J'}` none `a → b'`; here the
  standing hypothesis is used);
* `b' → b''`: `F^X G_AB + G_BC F^Y + d G_BB + G_BB d = λ(α x_pι − [d,H^X]) + μ(β x_pι − [d,H^Y]) + [d, λH^X + μH^Y] = 0`.
∎

*Proof of the Koszul clause (post-referee).* Products are first-then; the components of `D_{J'}` are `d_a`, `d_{b'}`
and `F^X : b' → a`, those of `D_J` are `d_{b''}`, `d_c` and `F^Y : c → b''`, and those of `D_K` are `d_{b'}`,
`−d_{b''}` and `fι`.

*`D_{J'}χ_1 = χ_1D_K`*, component by component:
* `a → b''`: `d_a·λR^X = λR^X·(−d_{b''})`, i.e. `R^X` is anti-chain;
* `b' → b'`: `d_{b'}·1 = 1·d_{b'}`;
* `b' → b''`: `d_{b'}λH^X + F^XλR^X = 1·fι + λH^X(−d_{b''})`, i.e. `λ(F^XR^X + [d, H^X]) = fι`. This is the X-equation
  times `λ`, given `f = λαx_p`;
* there are no components `a → b'` (neither map has one), and `b' → a` is absent from `χ_1`.

*`D_Kχ_2 + χ_2D_J = 0`*, component by component:
* `b'' → b''`: `(−d_{b''})·1 + 1·d_{b''} = 0`;
* `b'' → c`: both terms vanish, since neither `D_K` nor `D_J` has a component `b'' → c`;
* `b' → c`: `d_{b'}μR^Y + μR^Yd_c = 0`, i.e. `R^Y` is anti-chain;
* `b' → b''`: `d_{b'}μH^Y + fι·1 + μH^Yd_{b''} + μR^YF^Y = 0`, i.e. `μ(R^YF^Y + [d, H^Y]) = −fι`. This is the
  Y-equation times `μ`, given `f = −μβx_p`.

*The composite.* `(χ_1χ_2)(a → ·) = λR^X·1_{b''} = λR^X` (and nothing to `c`, since `χ_2` has no component `b'' → c`).
`(χ_1χ_2)(b' → ·) = 1·(μR^Y + μH^Y) + λH^X·1 = μR^Y + (λH^X + μH^Y)`. So `χ_1χ_2 = G`. Finally, a chain map followed
by an anti-chain map is anti-chain: `D_{J'}χ_1χ_2 = χ_1D_Kχ_2 = −χ_1χ_2D_J`. This reproves the main statement. ∎

*Check (post-referee; `checks/F14_prop11.py`, log `checks/F14_logs/prop11_all.log`; own code: 15_lib's normal-form
space `b' → b''` for `H`, an own exact elimination over ℚ, direct composition).* For a stored first-order component
`G` of `15_data` (`G_AC = 0` at all 8; at all 47 first-order records by the referee's census, R14_15 §E.2):
* split `G`;
* solve `F^XG_AB + [d, H] = c·x_pι` exactly for `H` and the scalar `c`;
* put `λH^X := H`, `μH^Y := G_BB − H`;
* check by direct composition the X- and Y-equations, `D_K² = 0`, the chain-map property of `χ_1`, the anti-chain
  property of `χ_2`, and `χ_1χ_2 = G`.

| component | moving colour | `H` space (kernel) | `c` | `f/(λx_p)` | all checks | controls (failing sources) |
|---|---|---|---|---|---|---|
| `D_4 ω_1` `S_2→S_1` (brane) | twin on the Y side | 152 (0) | 1 | `e_X` | pass (64/64) | literal cone `D² ≠ 0` 31/64; `χ_1` vs literal cone 47; `χ_2` with `−1_{b''}` 32 |
| `sl_5 ω_2` step 3 (**new**) | Y side | 120 (0) | 1 | `e_X` | pass | 31; 47; 32 |
| `sl_5 ω_2` step 6 (**new**) | X side | 120 (0) | 1 | `−e_X` | pass | 31; 59; 32 |
| `sl_5 ω_2` step 9 (**new**) | unique | 48 (0) | 1 | `e_X` | pass | 31; 55; 32 |
| `sl_5 ω_2` `S_9→S_8`, data chain (type II on the X side) | X side | 361 (0) | 1 | `−e_X` | pass | 31; 62; 32 |
| `D_4 ω_3` `S_7→S_6` (brane) | X side | 317 (0) | −1 | `−e_X` | pass | 31; 62; 32 |
| `sl_6 ω_2` step 5 (**new**, 256 sources) | Y side | 736 (0) | 1 | `e_X` | pass (256/256) | 127/256; 223; 128 |
| `sl_6 ω_2` step 11 (**new**) | X side | 736 (0) | 1 | `−e_X` | pass | 127/256; 239; 128 |

"All checks" means: the X- and Y-equations at every source of `b'`; `D_K² = 0`, `χ_1` chain and `χ_2` anti-chain at
every source; `χ_1χ_2 = G` at every source of `S_{J'}`. The referee's independent implementation passed the same tests
at 12 components (R14_15 §E.2; four of them are also in this table).

So the gluing problem of a step splits into **two one-stack problems** (up to homotopy; R14_15 §B.1): for the stack
`J·p` the pair `(R^X,H^X)` ("`FR ≃ α x_m` on `C_R`"), for `K'·p` the pair `(R^Y, H^Y)` ("`RF ≃ β x_m` on `C_L`"). The
rightward edges `R` are the same kind of object on both sides (§0); the homotopies are one-sided null-homotopies of
the renormalised bigon (09 §5) on the two halves of a stack cube.

*Caveat (after R14_15).* To identify an X-datum literally with a one-stack datum `(R, H)` of the cube of `J·p`, tensored
with the Y-cube, one needs explicit Koszul twists. For example, Prop. 6 gives `F^X` the sign `(−1)^{|U_Y|}`, which
must be matched by `R ⊗ (−1)^{|U_Y|}`. These twists are not derived here (Construction 6.1: "not implemented"), and
whoever transports one-stack data into the envelopes must fix them. Prop. 1.1 itself is not affected.

In module language: `Kos(x_p) ⊠ (X ⊠ Y)` resolves the induced module "`L(p)` with dot 0", and the two maps lift the
canonical maps `M_{J'} → L(p)∘(…) → M_J` [heuristic, not proved]. 12's decomposition "Y part + σ-image of the Y part
of the mirrored step" (12 §3.3) is this splitting.

*Converse* [computed only]: given a true component with `G_AC = 0`, are `F^XG_AB` and `G_BCF^Y` homotopic to
multiples of `x_p ι`, so that `G_BB` splits?
* First version: in every computed case (09 Prop. 1.3: sl_4 ω_2, D_4) yes (09 Obs. 5.1).
* Now also at the 8 components of the table above, where `H` is unique in the normal-form ansatz (kernel 0) and
  `f = ±λe_Xx_p`.
* The referee's 12 components (R14_15 §E.2) include `D_5 ω_1` step 0 and `sl_6 ω_2` step 0, two failing steps of 12.

*Remark.* `G_AC = 0` is an assumption; §3.4 gives evidence that it may fail at steps with two twins.

**Corollary 1.2 (unique moving colour) [proved: the reduction; relabelled after R14_15].** Let `c(p)` occur once.
Then:
* `N = 0`, `ζ = 1`, `F = Φ`, and `h = 0` (no twin, so `k = 0` in §3);
* `R = Ψ` is the bare rightward move. It is an anti-chain map by naturality alone (§2), and it is the klrw basis braid,
  because its permutation has a unique reduced word;
* `RF = P = e x_p + c_0` on `C_L`, with `c_0 = t(y_0→p)x_{y_0}` for the inner slot `y_0` of adjacent colour, or
  `c_0 = 0` if the bigon is the one with the red strand.

So the step reduces to the **dot lemma**: a null-homotopy `H` of `c_0` (the telescoping chain), on each side, and
"division" is void for a unique moving colour. *What is proved here is this reduction.*

*Existence of `H`:*
* When both blocks are multiplicity-free, `H` exists: this is 12 Theorem 2.3 (= 09 Cor. 11.2), proved.
* When a block contains a repeated colour (twin pairs in the blocks), the existence of `H` is 12 Conjecture 6.1 (via
  12 Conjecture 2.4) and is **computed only**: 56/56 unique-colour steps in 12 §2.5, and 28/28 further steps with a
  repeated colour in a block, by the referee of 12 (R09_12 §B.3).

(The first version said "the whole content of the step is the dot lemma; this is 12 Theorem 2.3", which overstated
the proved part.)

---

## 2. The exact natural identity  **[proved given (★); computed]**

**Proposition 2.1.** If `(★)` holds at the last slot of `w`, then on `C_L`
`(ζΨ) F + d_L (Ψh) + (Ψh) d_L = P · id`.

*Proof.* `ΨΦ = P` on `C_L` by the product rule (06 Prop. 3.5): `Ψ(I)` inverts exactly the pairs `{m, z}`,
`z ≠ m` (`W` included), and `Φ(I ∪ m)` inverts all of them back. `Ψζ = ζΨ` (labelled polynomials slide, 06
Prop. 3.3). Naturality (06 Prop. 4.2, whose proof — Lemma 2.3 and (R1) only — applies verbatim to the move in
the other direction; 09 §4): `Ψ(d'⊗1) = (1⊗d')Ψ`, i.e. `Ψ d_R = −d_L Ψ`. Multiply `(★)` by `Ψ` on the left:
`P = ΨΦ = ζΨF + Ψh d_L − Ψd_R h = ζΨF + (Ψh)d_L + d_L(Ψh)`. ∎

*Check* (`checks/14_onestack.py identity`, log `14_logs/identity.log`): all sources of `C_L` for `2312` (sl_4
ω_2 step 0 right stack, red 2), `3423412` (A_4, red 3), `12354321` (D_5 ω_1 step 0 right stack): 0 defects;
negative controls (drop `Ψh`; `Ψh` with the opposite sign): defects at every source.

So the natural pair `(ζΨ, Ψh)` is an **exact** Y-type datum for the bigon `P` instead of `e x_m`: a chain map
`Kos(P) ⊠ C' → C(w)` lifting the identity of `C_L`, solver-free. Everything below is about renormalising
`P` to `e x_m` (equivalently `ζΨ` to `R ≈ Ψ/ζ'`).

**What does not work: Euclidean division in the spectator dot [computed].** On `C_L` the dot `x_m` of the
outermost strand is a central variable, `ζ'` and `ζζ'` are monic in it, so one may divide `Ψ` and `Ψh`
with remainder in `x_m`. If `[d, ·]` preserved `x_m`-degrees, the quotients would be chain maps and the
remainders homotopies for free. It does not: in the hand-over terms of `Ψ` (the `−r` part of `φ` at the twin `a`)
the strand of `m` ends at the slot of `a` and is moved again by `d`, which creates `q_{mW} = u x_m` (log
`14_logs/ydiv.log`: `R := quo_{x_m}(Ψ, ζ')` is not an anti-chain map at 4 of the 8 sources of `2312`, defect
`∓r_2u_2·[1:u>u(4) 4:d>d(1)]`; the analogous `H` fails at 7/8). Label exchanges with the twin destroy every
"free" variable, so an explicit homotopy is needed (§3).

---

## 3. The rightward edge by division

### 3.1 Exactness implies the chain-map property  **[proved]**

**Proposition 3.1** (rightward analogue of 06 Prop. 5.2). Assume `d'² = 0`, i.e. the tree formula of the prefix `w'`
is a differential *(hypothesis made explicit after R14_15)*. Let `k : C_L → C_R` (components `I → K`, `|K| = |I| + 2`)
be any family such that every coefficient (klrw basis, dots at the source) of `Ψ − d_L k + k d_R` is divisible by `ζ'`
at the source, and let `R` be the quotient. Then `d_L R + R d_R = 0`.

*Where the hypothesis is known.*
* *Proved* (PROOFS.md Theorems 9, 11): when every colour of `w'` occurs at most twice, or one colour three times and
  the others at most once. This covers every stack word of `sl_4 ω_2`, `sl_5 ω_2`, `sl_6 ω_2`, `D_4`, `D_5 ω_1`.
* *Computed only* (PROOFS.md §3; C1′ open): the prefixes of `sl_6 ω_3` and `D_5 ω_5` with a colour three times and
  another repeated colour.
* The runs of Computation 3.3 below re-check the anti-chain property of `R` directly in every case, so the counts
  there do not depend on the hypothesis.

*Proof.* `ζ'` is a product of differences of dots of colour `c`, symmetric in the prefix strands of colour `c`
and involving otherwise only the dot of the spectator `m`; so it commutes with `d_L` and with `d_R` (06 Prop.
4.4). Hence `ζ'(d_L R + R d_R) = d_L(Ψ − d_Lk + kd_R) + (Ψ − d_Lk + kd_R)d_R = (d_LΨ + Ψd_R) + (d_Lkd_R − d_Lkd_R)
= 0` (naturality, and `d_L² = d_R² = 0`, which is the hypothesis `d'² = 0` since `d_L = 1 ⊗ d'`, `d_R = −d' ⊗ 1`), and
left multiplication by `ζ'` is injective (F1′, 01 Thm. E.1). ∎

### 3.2 The homotopy for one twin: a closed formula

**Discovery** [computed, solvers; logs `14_logs/khom_*.log`, `khom2_*.log`]. Solving `Ψ = ζ'R + d_Lk − kd_R`
for `(R, k)` (complete homogeneous ansatz for `2312`, `124321`; structured ansatz — bijections permuting the
colour-`c` slots, one further slot changing state, monomials of the degree — for the 8-slot right stacks
`12354321` (D_5 ω_1 step 0) and `45342312` (sl_6 ω_2 step 0), i.e. two of the failing steps of 12 §7):
the solution is **unique** (kernel 0) except at `2312` (solution space of dimension 3: two free linkers, §3.3), and `k` has a single shape:
at every source with the linker `z` down, `±r_c ·` [the strand of `m` ends at the slot of the twin `a`, the
strand of `a` at the slot of `m` (`a` keeps its state), `z` raised]. The linker is `z = 2` in `124321`, `12354321`
(the inner linker; the other linker `7` has an inner twin), `z = 7` in `45342312` (the linker `6` has an inner
twin), either of `2, 3` in `2312`.

**Definition 3.2 (k for one twin).** Let `N = 1`, `Same = {a}`. A *free linker* of the arc `(a, m)` is a slot `z`
with `a < z < m`, `c(z) ∼ c`, and no slot of colour `c(z)` inner to `z`. (By the minuscule identity for `z`,
`δ_{c(z),k} + #{y<z : c(y)∼c(z)} = 1`, so `a` is then the only strand inner to `z` with which `z` has a
non-trivial bigon, and `c(z) ≠ k`.) Fix a free linker `z` and put, for `I ∈ C_L`,

    k(I) = − r_c · (−1)^{#{i ∈ I : i > z}} · β(I → I ∪ {z, m};  a ↦ m, m ↦ a)        if z ∉ I,      k(I) = 0 otherwise,

`β` = the klrw basis braid of the slot bijection exchanging `a` and `m` (all other strands fixed). In words:
**the hand-over term of `Ψ` at the twin, with the free linker detouring across the red strand.** The detour is
trivial as a bigon once the twin has been handed over (the only non-trivial bigon factor of `z`, with `a`, is
replaced by a single crossing with the strand of `m`), which is why it can cancel the hand-over modulo `ζ'`.

**Computation 3.3** (`checks/14_rdiv.py case …`, log `14_logs/rdiv_all.log`; no solver). For every left and right
stack word of every adjacent step (default chains of 12) of sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_4 ω_3, sl_6 ω_2,
D_5 ω_1, sl_6 ω_3, D_5 ω_5, with `N = 1`, and for **every** free linker `z`: the division of `Ψ − d_Lk + kd_R`
by `ζ'` is exact at every source of `C_L`, and `R` is an anti-chain map (re-checked directly, although implied by
Prop. 3.1).

| case | stack words with `N = 1` | exact | no free linker | `N = 0` (nothing to divide) | `N = 2` |
|---|---|---|---|---|---|
| sl_4 ω_2 | 2 | 2 | — | 5 | — |
| sl_5 ω_2 | 6 | 6 | — | 18 | — |
| D_4 ω_1 | 4 | 4 | — | 6 | — |
| D_4 ω_3 | 4 | 4 | — | 6 | — |
| sl_6 ω_2 | 12 | 12 | — | 28 | — |
| D_5 ω_1 | 6 | 6 | — | 7 | — |
| sl_6 ω_3 | 20 | 20 | — | 29 | 2 (steps 0 R, 29 L) |
| D_5 ω_5 | 16 | 14 | 2 (`4352341235` = step 0 R, `5321432534` = step 19 L) | 22 | 2 (steps 1 R, 18 L) |
| **total** | **70** | **68** | 2 | 121 | 4 |

(Words are counted once per `(word, red)`; the left stack of `S_{J'}` and the right stack of `S_J` of all steps.)
These include the stacks of all five failing steps of 12 §7 that have `N ≤ 1` on the relevant side (sl_6 ω_2
step 0, D_5 ω_1 step 0, sl_6 ω_3 step 2 (right stack `34523124`), D_5 ω_5 step 3 (`43523124`), and the X-side stack
`213243` of sl_5 ω_2 `S_9 → S_8`): **the rightward edges are exact divisions there**; 12's failures at these steps are not in the edges.
*Negative control* (log `rdiv_negctrl.log`): the sign of `k` flipped at the empty vertex: `2312` 4 non-divisible sources,
`124321` 6.
*Normalisation:* `R` has `(ii)` (the bare move) with coefficient 1 at every source and hand-over terms
`± r_c·lc(q_a)·[a: up→down into the slot of m, z raised]` at the sources with `a` up, `z` down, `lc(q_a)` the leading
coefficient of the bigon of `a` (`u_k` if `c = k`, else `t_{c,c(y)}` for the unique inner adjacent `y` of `a`);
this is exactly the shape of 12's `G_BC` (12 rule, sl_4 ω_2 step 0: `p1:BL>BR(p4) p3:BR>C p4:C>C(p1)`, `−r_2u_2`), i.e.
**12's hand-over terms are the remainder of the division of the intertwiner move.**

**Comparison with N [computed, `14_cmp_edge.py`, log `14_logs/cmp_edge_all.log`].** Every step of the eight cases
whose right stack has one twin of `p` (34 steps; restricted to the sources with the X block in its lowest state):
with the *innermost* free linker, `μ·R` (with 12's `μ`) equals 12's `G_BC` (= N's, 12 §3.4) **term by term up to
signs at 25 steps** (e.g. sl_4 ω_2 step 0: 10 terms; D_4 ω_1 step 0: 40; D_5 ω_1 step 0, a failing step of 12: 160;
sl_6 ω_3 step 2: 160; D_5 ω_5 step 3: 160). At **9 steps** they differ exactly in the hand-over terms (16 of 40, 32 of 80,
64 of 160): sl_5 ω_2 step 0, sl_6 ω_2 steps 0, 2, 3, sl_6 ω_3 steps 1, 5, 11, D_5 ω_5 steps 2, 6 — there 12 (= N) carries
the hand-over with a linker that has an inner twin (e.g. sl_5 step 0: `p3`, with `p6` inside), for which the bare formula
of Def. 3.2 is *not* exact (32 non-divisible sources at `342312`), while the division uses the free linker `p2`; one step
(D_5 ω_5 step 0) has no free linker. So on the edges the division output is N whenever N's linker is free, and N's
inner-linker convention (10 Def. 5.2) is the choice of the innermost free linker in `k`; otherwise it is a different
anti-chain representative (the homotopy to N was not computed). *Other free linkers*: at
`2312` the edges `R_{z=2}`, `R_{z=3}` differ, and `R_2 − R_3 = d_Lκ − κd_R` with the single term
`κ = −r_2u_2·[hand-over (1 4), both linkers 2, 3 raised]` at the source `{1}` (checked; the opposite sign fails at 3
sources) — exactly 10 §2.4's residual gauge between the inner- and outer-linker normal forms (Xin5 / Xout5).

### 3.4 Where the rightward division fails  **[computed; smallest cases]**

1. **Two twins** (`N = 2`). Small word `2132132` (A_3, red 2; not a minuscule stack, but the pairing identity
   `δ + A − 2N = 1` holds for `m`): `Ψ = ζ'R + [d,k]` has **no solution in the complete ansatz** (`14_khom.py`,
   140 + 584 unknowns, log `khom_2132132.log`), nor after multiplying by the discriminant `(x_1 − x_4)²` of the twins (structured).
   Minuscule: sl_6 ω_3 step 0, right stack `345234123` (`Same = {1, 5}`): no solution in the structured ansätze
   (colour-`c` permutations × up to two further state changes × up to two exchanged pairs of other colours ×
   up to three dots; also discriminant-multiplied; logs `khom2_A5w3_s0.log`), and **no anti-chain map
   `C_L → C_R` with the bare `(ii)` at the base vertex in the structured ansatz at all** (`14_redge.py`, log
   `redge_A5w3_s0.log`, also with
   the normalisation monomial `r_2²r_4²t_21t_23t_43t_45` of 12) — while 12's own `G_BC` at this step lies in that
   ansatz. Confirmed directly (`14_check12_bc.py A 5 3 0`, log `check12_bc_A5w3_s0.log`): 12's map has no `A → C`
   component and the `b' → c` part of `d_{J'}G + Gd_J` is non-zero at 16 of 24 sampled sources, so **12's `G_BC` is
   already not an anti-chain map at this step** (its failure there is not only in the (iii) part). The complete-ansatz
   test of existence timed out (3500 s, still enumerating the basis): inconclusive.
2. **One twin, no free linker:** D_5 ω_5 step 0 right stack `4352341235` (`a = 3`, linkers `5, 9` both of colour 3,
   which occurs at `2` inside). Here, too, the structured ansatz contains no anti-chain `R` with `(ii)` at the base
   vertex (log `redge_D5w5_s0.log`), and no `k` term has an admissible degree (`khom2_D5w5_s0.log`).
3. *An `A → C` component?* At a step with `J = ∅`, `G_AC ≠ 0` would turn the edge equation into
   `d_L R + R d_R = −u x_m Y` (`Y : C_L → C_R`, `|K| = |I|`): no shape of `Y` of the required degree exists in the
   ansätze above (`14_redge_ac.py`, log `redge_ac_D5w5_s0.log`), so this does not explain item 2 within those ansätze.
   Undecided.

So **Conjecture R of 09 §8.1 holds with an explicit `k` for one twin and a free linker (68/70), and is false or
needs new shapes beyond.**

---

## 4. The square-filling component (iii): a dot lemma, not a division

### 4.1 The renormalised bigon has a constant term  **[computed]**

With `R` from §3 (Ψ-gauge, `(ii)` coefficient 1), on `C_L`:

    R F  ≃  ±(e x_m + c_0),        e x_m + c_0 = (−1)^N Q,   Q = ⌊P/ζζ'⌋_{x_m},

with `c_0` a linear form in the prefix dots. *Scope (restricted after R14_15):* that `RF` has this form and that
`c_0` is **not** null-homotopic over the polynomial ring is **computed at two words only**, not a general fact:
* `124321` (D_4 ω_1 step 0, right stack): 14's run, below;
* `324123` (D_4 ω_3 step 0, right stack, the triality image): the referee's rerun of `14_theta.py`, log
  `R14_logs/rerun_theta_D4w3_324123.log`. The exact identity of Prop. 2.1 holds at 32/32 sources, and
  `RF ≃ −(e x_m + r_3²t_23t_32u_3(x_{2,1} + x_{2,2}))`. The only null-homotopic central form of the degree is
  `r_3²t_32²u_3x_{3,2}`.

In both cases "not null-homotopic" means: in the complete homogeneous hom space of the degree of the homotopy, with
all central linear forms of the degree as free terms. At `124321` (`14_theta.py D 4 1 124321`, log
`theta_D4w1_s0.log`; 88 unknowns for `H`), the solution set in the coordinates of the central forms is an affine line:
`RF ≃
−r_1²t_12²u_1·x_m − r_1²t_12t_21u_1(x_{2,1}+x_{2,2})`, modulo the null-homotopic `r_1²t_12²u_1 x_{1,2}`; the second
term is exactly the `x_m`-polynomial part of `P/ζζ'`, `14_bigons.py`). Consequently `M·RF + [d_L, H] = ∓M e x_m` has
**no** solution for `M ∈ {1, u_1, t_21, t_12, u_1t_21, t_12t_21}` (`14_theta2.py`, log `theta2_D4w1_s0.log`, complete
ansatz), and has one for
`M = r_2²t_23t_24` — the coefficient of `(ii)` in 12's normalisation at this step. So the normalisation monomial of
12 is what makes `M c_0` null-homotopic. The identity `ζζ'RF = P − [d_L, Ψh + ζkF]` (exact, checked on `124321`
at all 32 sources) shows that this is forced: given `k`, a Y-datum exists iff `P − ζζ'M e x_m` is null-homotopic
on `1 ⊗ C(w')` with a homotopy congruent to `M(Ψh + ζkF)` modulo `ζζ'`.

### 4.2 The natural division candidates fail  **[computed]**

* `H := quo_{x_m}(Ψh + ζkF, ζζ')` (Euclid in the spectator dot): `RF + [d_L, H] = Q` fails at 7/8 sources of `2312`
  and 28/32 of `124321` (`14_hquo.py`, log `hquo.log`); the defect contains pure exchanges of `m` and its twin.
* `τ := M(Ψh + ζkF) − ζζ'H` for the true `H` (unique in the structured ansatz at `2312`, `14_tau.py`, log
  `tau_A3w2_s0.log`) is not a
  Koszul combination `Σ c_j(x)(1⊗R_j)` of reverse moves of the prefix: it has exchange terms with coefficients
  divisible by `ζ` but not by `ζζ'`.
* *Koszul-form intertwiner homotopies are too weak* (scope restricted after R14_15).
  * *The ideal statement* [proved by an ideal computation; `14_phi_ideal.py`, log `phi_ideal.log`]: for the D_4 prefix
    `12432` (red 1), `x_2 + x_5 ∉ (P_1, …, P_5)` and `x_5 ∉ (P_1, …, P_5)`, even over `ℚ(r,t,u)`, while `x_5³ ∈`.
    This is elementary (R14_15 §B.1):
    * `P_1 = u x_1`;
    * `P_2, P_3, P_4` are linear with leading terms `t x_2`, `t x_3`, `t x_4` modulo the earlier ones;
    * `P_5 ≡ r_2²t_21t_23t_24 x_5³` modulo `(x_1, …, x_4)`;
    * so `(P_1, …, P_5) = (x_1, x_2, x_3, x_4, x_5³)` over `ℚ(r,t,u)`.
  * *What follows* [proved]: on `C_Φ(w')` the reverse moves `Ψ_j` are homotopies for the bigons `P_j` (09 Prop. 8.2).
    Homotopies of the **Koszul form** `Σ_j a_j(x)Ψ_j` (polynomial coefficients), transported by the comparison map,
    null-homotope only elements of the ideal `(P_1, …, P_{m−1})`. Since `M c_0 ∝ x_2 + x_5` is null-homotopic on the
    true cube (4.1), **such homotopies do not produce the (iii) component at D_4 ω_1 step 0**.
  * *What does not follow* (downgraded after R14_15; unproved remark): that "the true cube has strictly more
    null-homotopic central elements than the intertwiner cube". This would need every null-homotopic central element
    of `C_Φ` to lie in `(P_j)`, i.e. a Koszul (resolution) property of `C_Φ`. That property is plausible in the
    labelled category of 06 Remark 3.5(1) but is not shown. The heuristic remains that the homotopies of the true
    cube are *renormalised* (`Q_j ≈ P_j/ζ_jζ'_j`, §5).

### 4.3 What the (iii) component is: the expansion of `c_0` in the renormalised bigons of the block

**Lemma 4.1 [proved].** For every slot `j` of a stack word let `Q_j = ⌊P_j/(ζ_jζ'_j)⌋_{x_j}`. If the pairing
identity `δ_{c(j),k} + A_j − 2N_j = 1` holds (`A_j` = number of inner slots of adjacent colour; always true in a
minuscule stack), `Q_j` is a linear form `Q_j = (−1)^{N_j}e_j x_j + (linear form in the dots of the slots inner to j)`
with `e_j = r_{c(j)}^{2N_j}∏ t_{c(j),c(i)}·u^{δ}` ≠ 0 (the sign `(−1)^{N_j}` corrected after R14_15; the first version
wrote `e_j`). Hence the `Q_j` (`j < m`) are triangular with respect to the slot order,
every linear form `f` in the prefix dots has a unique expansion `f = Σ_j γ_j Q_j`, `γ_j ∈ ℚ(r,t,u)`, computed
top-down.

*Proof.* `P_j` has `x_j`-degree `A_j + δ = 2N_j + 1` and leading coefficient `e_j`; `ζ_jζ'_j = (−1)^{N_j}∏(x_a − x_j)²`
has degree `2N_j` in `x_j` and leading coefficient `(−1)^{N_j}`; the quotient of a polynomial of degree `2N+1` by one of
degree `2N` with leading coefficient `±1` is linear in `x_j` with leading coefficient `(−1)^{N_j}e_j`, and all
coefficients are polynomials in the inner dots of total degree one by homogeneity. ∎

**Proposition 4.2 (closed formula for the normalisation monomials) [computed].** Expand the constant term `c_0^Y`
of `Q_p` for the right stack `K'·p` in the `Q_j` of `K'`, and `c_0^X` for the left stack `J·p` in the `Q_j` of `J`.
With `g = gcd(e_X, e_Y)`, `λ = (e_Y/g)·m`, `μ = (e_X/g)·m` for the least monomial `m` such that `λγ^X_j` and `μγ^Y_j` are
polynomials for all `j`, **`λ, μ` are 12's coefficients of (i) and (ii)** (12 §6.3 found them only by the degree
principle; 12 §7 item 7 asked for a closed formula): `14_norm.py --compare`, every step of sl_4 ω_2 (6), D_4 ω_1 (8),
sl_5 ω_2 (12), D_4 ω_3 (8): **34/34**, up to sign (log `14_logs/norm_compare.log`); sl_6 ω_2 20/20, sl_6 ω_3 30/30,
D_5 ω_1 8/10, D_5 ω_5 18/20 (`14_logs/norm_compare_big.log`): **110 of 114 steps**. The four differences are D_5 ω_1
steps 0, 9 and D_5 ω_5 steps 2, 17 — all of them failing steps of 12 (12 §4) — and there 12's monomial is the predicted
one times one further `t` (`t_32`; `t_34`, `t_35`). At D_5 ω_1 step 0 the Y part exists also with the **predicted**,
smaller monomial (§4.4): there 12's degree-principle normalisation is not minimal and the closed formula is.
Example (D_4 ω_1 step 0, `14_bigons.py`, log `bigons.log`): `Q_6 = −(e x_6 + c_0)`, `c_0 = r_1²t_12t_21u_1(x_2+x_5) + 2e x_1`, and
`r_2²t_23t_24t_21(x_2+x_5) = r_2²t_23t_24 Q_2 − Q_5 − r_2²t_21(t_23Q_3 + t_24Q_4) − 2r_2²t_23t_24t_12x_1` (an identity of
linear forms): the denominator `r_2²t_23t_24` of the coefficient of `Q_5` is 12's `μ`.

**Observation 4.3 (the (iii) coefficients) [computed].** At the base vertex (`p` in `B_L`, all other elements in
their lowest state) the uncrossed terms `(iii q)` of 12's σ-generator have coefficient `±μγ^Y_q` (`q ∈ K'`) resp.
`±λγ^X_q` (`q ∈ J`): `14_roles.py` (log `roles.log`), all steps of the same four cases, **98 of 130** coefficients equal. The other 32
fall in four classes, each explained by a different piece of the homotopy: (a) 12 has the uncrossed raise of the
moving element's **twin** with coefficient `±μ e/lc(q_a)`, the expansion has 0 (it comes from the division part
`(Ψh + ζkF)/ζζ'`, not from `c_0`: e.g. D_4 step 0, `p6`: `−r_1²r_2²t_12²t_23t_24`); (b) the expansion puts a
coefficient on a **linker of a spectator pair** where 12 (= N) has the crossed version instead (10's inner-linker
rule; at D_4 step 0 the crossed term `X(p4)` = `[p2:BR>BR(p5) p4:BR>C p5:BR>BR(p2)]` has coefficient
`−r_1²r_2t_12u_1t_21 = (μγ_{p2})·(r_2t_21)`: the expansion coefficient of `p2` times the coefficient `r_c·lc(q_a)` of the
crossed inner-linker term `X(y_in)` (10 Rule 8.5) of **`p2`'s own Y part** — the step of `p2` has twin `p5` and free
linker `p4`; i.e. the dot homotopy of `Q_{p2}` used here is the whole Y-datum `(R_{p2}, H_{p2})` of `p2`'s step); (c) the coefficient sits on the outer **member** of a
spectator pair in 12 and on its linker in the expansion (two homotopic representatives); (d) the `±2` of D_4 step 7
(D_4 ω_3 step 7) = expansion coefficient 1 + a twin-type contribution 1 (12 §3.2's "two coinciding roles").

So the (iii) component is **the dot lemma for `c_0`**, organised by the renormalised bigons of the block: its
leading coefficients are the expansion coefficients `γ_q`, its pieces are the rightward edges of the steps of the
block elements (§5), and the exchange terms of 12 (T1–T4, X-terms) are the hand-over terms of those edges and the
corrections needed to extend them through later twin slots. This is where 12's rule fails outside (H1)–(H2): the
role multiplicities of 12 are the `γ_q` in disguise, fitted for nesting depth ≤ 2.

### 4.4 Existence of the (iii) component with the division edge at failing steps of 12  **[computed]**

Structured ansatz for `H` (`14_hsolve.py`: `C_L → C_L`, `|K| = |I|+1`, bijections = products of at most three
disjoint same-colour transpositions, one raised slot plus state changes inside the exchanged pairs, at most one dot)
with `R` = the division edge of §3 and `M` = 12's `μ` (= the closed formula of 4.2 except where stated); logs
`theta2_D4w1_s0.log`, `hsolve_D5w1_s0.log` (stopped after the solve, during the kernel computation), `hsolve_A5w2_s0.log`,
`hsolve_D5w1_s0_pred.log`:

| step (12 §7 item) | right stack | unknowns | equations | solvable |
|---|---|---|---|---|
| D_4 ω_1 step 0 (passes in 12) | `124321` | 623 (complete ansatz) | — | yes (only with `M = μ`) |
| **D_5 ω_1 step 0 (item 3, depth-3 nesting)** | `12354321` | 6321 | 35024 | **yes** |
| **sl_6 ω_2 step 0 (item 2, two interlacings)** | `45342312` | 6093 | 33013 | **yes** (one solution: 500 components, up to 7 moved/exchanged labels per term) |
| D_5 ω_1 step 0 with the *predicted* `M = r_2²r_3²t_23²t_34t_35` (4.2; 12 has an extra `t_32`) | `12354321` | 5830 | 32293 | **yes** (464 components) |

So at D_5 ω_1 step 0 and sl_6 ω_2 step 0 the full Y part exists as `M·(R_div, H)` with `H` in a small explicit ansatz
(and the X part is trivial, `J = ∅`): **12's failures there are entirely in the (iii) component** (the edges are exact
divisions, §3.3; at D_5 ω_1 step 0 the division edge is even term by term 12's). The ansatz solution was not
sparsified (the kernel computation needed 18 GB and was stopped), so no rule is read off from it.

---

## 5. The recursion view (task B)

### 5.1 The Y part of a step is the one-stack problem of a prefix  **[proved]**

**Lemma 5.1.** Let `(y_1, …, y_n)` be the right stack word of `S_J` (a reverse linear extension of `P ∖ J`). For every
`j`, `J_j := P ∖ {y_1, …, y_j}` is an order ideal, `y_j` is minimal in `P ∖ J_j`, and the right stack of `S_{J_j}` with
the induced chain is `(y_1, …, y_j)`. Hence the Y-part problem of the step `J_j ∪ {y_j} → J_j` is the one-stack
problem of the prefix `w_{≤j}`; likewise for left stacks with initial segments of the linear extension.

*Proof.* `{y_1, …, y_j}` is an initial segment of a reverse linear extension, i.e. an up-set; its complement is an
ideal; `y_j` is the last of them in the reverse order, i.e. the smallest in a linear extension among them, hence
minimal in the up-set. ∎

So the Y-data `(R_q, H_q)` of the steps of the block elements are the natural homotopies of the bigons `Q_q`
(on the half `C_L(q)` of the cube of `w_{≤q}`, `R_qF_q + [d,H_q] = Q_q` up to `q`'s normalisation), and §4.3 says that the
(iii) component of the step of `p` is, to leading order, `Σ_q μγ_q·(1 ⊗ (R_q + H_q))` — Obs. 4.3 (b) is an instance
where an `H_q`-term (the crossed inner linker of `q`'s step) appears with coefficient `μγ_q`. A recursion "element by element" for the whole brane would
compute, top-down in the poset, for every element its edge by division (§3) and its (iii) component from the
already computed edges of the elements above, plus corrections.

### 5.2 Transport of homotopies through the iterated division  **[derived; division not tested]**

In the interpolating cubes `C^{(k)}` (06 Rem. 5.3; true slots `< k`, intertwiner slots `≥ k`), conjugating a homotopy
`𝔨` of a central `f` (commuting with `h_k`) by `Γ^{(k)} = (ζ_k, 1, h_k)` gives the homotopy on `C^{(k)}` with the same
diagonal blocks and the off-diagonal block

    ω = ζ_k^{-1} ( 𝔨 h_k − h_k 𝔨 )          (C_R(k) → C_L(k)),

because `ζ_k(F_k𝔨 − 𝔨F_k) = [d, 𝔨h_k − h_k𝔨]` (naturality of `Φ_k`, `(★)`, `[d,𝔨] = f`, `[f, h_k] = 0`). Starting from the
Koszul homotopies `Ψ_j` of `C_Φ` (and their combinations `Σ a_j(x)Ψ_j`) this produces explicit (if the divisions are
exact) null-homotopies on the true cube — but only of elements of the intertwiner ideal `(P_1, …, P_n)`, which by 4.2
do not include the elements the gluing needs (`x_2 + x_5` at D_4). So the 13-style recursion does **not** extend
naively from the differential to the gluing maps, *in this Koszul form* (the restriction of 4.2, made explicit after
R14_15: other homotopies of `C_Φ` are not excluded); heuristically the dot homotopies must be renormalised (divided by
the twins' `ζζ'`), and the renormalisation is the rightward division of §3, applied to the steps of the block
elements (5.1).

### 5.3 Plan for the brane recursion (not carried out)

For a stack word `w = (y_1, …, y_n)`: for `j = 1, …, n`, (1) `R_j := ζ'^{-1}(Ψ_j − [d,k_j])` (§3; needs `k_j` beyond one
twin), (2) `H_j := ` [the (iii) part] `= Σ_{i<j} μ_jγ^{(j)}_i (1 ⊗ (R_i + H_i))^{ext} + (division part from Ψ_jh_j + ζ_jk_jF_j) +`
exchange corrections, (3) `(1⊗(R_i+H_i))^{ext}` = the extension through the slots `> i` (e.g. by the off-diagonal
formula of 5.2) with the corrections forced by later twins. Steps (2)–(3) are exactly where 12's T-terms live; whether the divisions are exact is
the open question. The tests of §4.4 bound what the answer has to be (an `H` exists in a small ansatz).

### 5.4 The whole brane and higher components

Not attempted beyond the observation that the second-order components of 12 §7 item 6 (sl_4 ω_2 `S_2 → S_0`,
21 terms in N) contain the ω_1 terms `(i)₂, (ii)₂, (iii)₂` and exchange terms `p1 ↔ p4` of the same shapes as the
hand-over terms of the rightward edge (`[p1: •>•(p4), p4: •>C(p1)]`); a division construction of `Cone(g)` as a whole
was not found.

---

## 6. The construction as it stands (self-contained statement)

**Data.** A minuscule poset `P` with colouring, red colours `kL`, `kR`, an adjacent step `J' = J ⊔ {p}`, chains as in
12 §6.1. Left stack word `u_X = J·p` (red `kL`), right stack word `u_Y = K'·p` (red `kR`); for each the notation of §0
(`Ψ`, `h`, `F`, `d_L`, `d_R`, `ζ`, `ζ'`, `P`, `Q_j`).

**Construction 6.1 (the edges by division; solver-free).** If `p` has exactly one twin `a` in the stack and the arc
`(a, p)` has a free linker `z` (Def. 3.2): `k` of Def. 3.2 and `R := ζ'^{-1}(Ψ − d_Lk + kd_R)` (exact division,
coefficientwise in the klrw basis with dots at the source). If `p` has no twin: `R := Ψ` (bare). Then `G_AB = λR^X`,
`G_BC = μR^Y` (with the vertex/exterior signs of 12 §1 when transported to the two-stack envelopes; not implemented).

**Construction 6.2 (the normalisation; closed formula).** `λ, μ` of Prop. 4.2 (expansion of `c_0` in the renormalised
bigons `Q_j` of the block; triangular, Lemma 4.1).

**Theorem 6.3 [proved; hypotheses repaired after R14_15].**
* (a) If the tree formula of the prefix is a differential (`d'² = 0`) and the division of 6.1 is exact, `R` is an
  anti-chain map (Prop. 3.1).
* (b) Let `p` be outermost in both stacks. Given X- and Y-data (Def. 1.0) with `F^XR^X + [d,H^X] = α x_pι`,
  `R^YF^Y + [d,H^Y] = β x_pι`, `α, β ≠ 0`, `ι = (−1)^{|U∩J|}` (Lemma 1.0′), the map of Prop. 1.1 is an anti-chain map
  (no `A → C` part). Equivalently it is the composite of the chain map `χ_1` into `Kos(f)` and the anti-chain map
  `χ_2` out of it, with `D_K = d_{b'} − d_{b''} + fι`.
* (c) Given `(★)`, `(ζΨ, Ψh)` is an exact Y-datum for the bigon `P` (Prop. 2.1).
* (d) For a unique moving colour 6.1 is void (`R = Ψ`), and the step reduces to the dot lemma for `c_0` (Cor. 1.2).
  That lemma holds by 12 Theorem 2.3 when both blocks are multiplicity-free, and is computed only otherwise.

**Conjecture 6.4.** (a) For every minuscule step at which the moving element has one twin on the relevant side and the
arc has a free linker, Construction 6.1 is exact and `R ≃ G_AB/λ` (resp. `G_BC/μ`). (b) The normalisation of the
adjacent gluing class is Construction 6.2. (c) The (iii) component is `Σ_q μγ_q (1⊗(R_q+H_q))^{ext}` + the division
part + exchange corrections, `(R_q, H_q)` the Y-data of the steps of the block elements (Lemma 5.1); in particular the
role multiplicities of 12 are the expansion coefficients `γ_q`.

**Coverage.**

| item | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_4 ω_3 | sl_6 ω_2 | D_5 ω_1 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|---|
| (2.1) exact identity | `2312` ✓ | — | — | — | — | `12354321` ✓ | — | — |
| 6.1 edges, `N = 1` stack words | 2/2 | 6/6 | 4/4 | 4/4 | 12/12 | 6/6 | 20/20 | 14/16 (2 without free linker) |
| edges, `N = 2` | — | — | — | — | — | — | 0/2 (fails) | 0/2 (fails) |
| 6.2 vs 12's `λ, μ` (steps) | 6/6 | 12/12 | 8/8 | 8/8 | 20/20 | 8/10 | 30/30 | 18/20 |
| 4.3 `(iii)` coefficients at the base vertex = expansion | 11/14 | 31/44 | 28/36 | 28/36 | — | — | — | — |
| edge = 12's `G_BC/μ` term by term (one-twin right stacks) | 1/1 | 2/3 | 2/2 | 2/2 | 3/6 | 3/3 | 7/10 | 5/7 (+1 no free linker) |
| Y part `M(R, H)` exists with the division `R` | step 0 ✓ | — | step 0 ✓ (complete) | — | step 0 ✓ (structured) | step 0 ✓ (structured) | — | — |

The failing cases of 12 §7: item 1 (sl_5 `S_9→S_8`, type II, X side, stack `213243`): edge exact (6.1), (iii) not
constructed; item 2 (sl_6 ω_2 step 0): edge exact, `H` exists in a small ansatz (4.4); item 3 (D_5 ω_1 step 0): edge exact, `H` exists in a small
ansatz (4.4), normalisation differs from 12's by `t_32` (4.2); item 4 (sl_6 ω_3 step 2, right stack `34523124`): edge exact;
item 5 (D_5 ω_5 step 3, right stack `43523124`): edge exact. **Nowhere is the full gluing component produced by a
solver-free formula**: the (iii) component is missing in general.

---

## 7. Status

**Proved (in this file).** All of these passed the referee pass `R14_15`, with the repairs listed in the REVISION NOTES;
parts written after it are marked post-referee (not refereed).
* Prop. 1.1 (hypotheses after R14_15: `p` outermost in both stacks, `α, β ≠ 0`): X- and Y-data give an anti-chain map
  `G` (no claim of non-triviality). **Post-referee:** the corrected Koszul clause (`D_K = d_{b'} − d_{b''} + fι`; `χ_1`
  chain, `χ_2` anti-chain, `χ_1χ_2 = G`) and Lemma 1.0′ (`ι = (−1)^{|U∩J|}`), with new proofs; checked at 8 components
  (`F14_prop11.py`) and by the referee at 12. Splitting into an X and a Y one-stack problem: up to homotopy; the literal
  identification with one-stack data needs Koszul twists not derived here.
* Cor. 1.2 (relabelled): for a unique moving colour the step reduces to the dot lemma for `c_0` (`R = Ψ`, `RF = P`); the
  dot lemma is 12 Thm. 2.3 for multiplicity-free blocks and computed only otherwise.
* Prop. 2.1: `(ζΨ)F + [d_L, Ψh] = P` on `C_L`, given `(★)` (06 Prop. 5.2's relation for the transport formula).
* Prop. 3.1 (hypothesis `d'² = 0` added after R14_15): exact rightward division ⇒ anti-chain edge (the analogue of 06
  Prop. 5.2 requested in the brief).
* Lemma 4.1 (sign `(−1)^{N_j}` corrected): the renormalised bigons are triangular linear forms; Lemma 5.1: Y-part of a
  step = one-stack problem of a prefix.
* 4.2 (third item), the ideal statement: `(P_1..P_5) = (x_1..x_4, x_5³)`, so `x_2 + x_5 ∉` for the D_4 prefix; hence
  homotopies of the Koszul form `Σ a_j(x)Ψ_j` of the intertwiner cube cannot give the (iii) component there. (That the
  true cube has strictly more null-homotopic central elements than `C_Φ` is **not** proved.)

**Computed (exact arithmetic; klrw; tree-formula cubes; scripts named in each section).**
* Identity 2.1 with negative controls (3 words). Euclidean division in `x_m` fails (defects shown).
* Conjecture R (09 §8.1) for one twin with a closed `k`: unique solution in the solvers at 4 words; the formula exact at
  **68 of 70** `N = 1` stack words of eight cases (all left and right stacks of all steps); negative controls detected.
* Conjecture R false for two twins in every ansatz tried (complete ansatz at the non-minuscule `2132132`; structured at
  sl_6 ω_3 step 0, where no anti-chain edge with `(ii)` exists in the structured ansatz at all — 12's `G_BC` there is in
  that ansatz, hence not anti-chain); and at the two D_5 ω_5 words without a free linker.
* `RF ≃ ±(e x_m + c_0)`, `c_0` not null-homotopic (complete ansatz of the degree): at `124321` (D_4 ω_1 step 0) and, by the
  referee's rerun, `324123` (D_4 ω_3 step 0) only; the Y datum exists exactly with 12's normalisation (D_4 step 0).
* Closed formula 4.2 for `λ, μ`: 110 of 114 steps of eight cases; the 4 others are failing steps of 12 (one extra `t`
  there), and at D_5 ω_1 step 0 the smaller predicted normalisation is realised (Y part exists, structured ansatz).
* (iii) coefficients = expansion coefficients: 98 of 130 at the base vertices of four cases; the other 32 in four classes.
* Y part exists with the division edge in a small ansatz at the failing steps D_5 ω_1 step 0 and sl_6 ω_2 step 0.
* Edge = 12's `G_BC/μ` term by term at 25 of the 34 one-twin right stacks; at the other 9 N uses a non-free linker.
* 12's `G_BC` is not an anti-chain map at sl_6 ω_3 step 0 (direct composition, 16/24 sampled sources).

**Conjectured.** Conjecture 6.4 (a)–(c).

**Fitted on few instances.** The choice "any free linker" (Def. 3.2) is read off from 4 solved words and then
validated on 68; the sign `−(−1)^{#{i∈I: i>z}}` likewise.

**Failed / open (smallest counterexamples).**
1. *Rightward edge with two twins:* `2132132` (A_3 red 2, complete ansatz, no `k`); minuscule: sl_6 ω_3 step 0 right stack
   `345234123` (no anti-chain `R` with `(ii)` in the structured ansatz; the complete-ansatz run timed out).
2. *One twin, no free linker:* D_5 ω_5 step 0 right stack `4352341235` (linkers `5, 9` of colour 3 with inner colour-3
   slots).
3. *The (iii) component as a formula:* the natural division candidates fail (4.2); the expansion of 4.3 gives the leading
   coefficients but not the exchange corrections; no generator for `H`. Hence no full generator, and the tests (a)–(c) of
   the brief by direct composition in the two-stack envelopes were **not run** for a division generator.
4. *`G_AC`:* whether an `A → C` part is forced at the steps of items 1, 2 is undecided (no admissible shape in the ansätze).
5. *Task B:* the element-by-element recursion for `Cone(g)` or the whole brane was not built; the naive extension
   (transport of the intertwiner homotopies of Koszul form `Σ a_j(x)Ψ_j`, 5.2) provably cannot give the (iii) component
   at D_4; other homotopies of the intertwiner cube are not excluded (R14_15).

---

## 8. Scripts (`proofs/checks/`, run with `python3` = sage's python)

| script | content |
|---|---|
| `14_onestack.py` | one-stack objects (`C_L, C_R, F, d_L, d_R, Ψ, h, ζ, P`); `identity` (Prop. 2.1, negative controls); `ydiv` (the failed Euclidean division) |
| `14_solve.py` | discovery: linear systems for unknown maps (complete ansatz), sparsification |
| `14_khom.py`, `14_khom2.py` | discovery: `Ψ = ζ'R + [d,k]`, complete / structured ansatz (options `nmove, maxdots, fpairs, fany, D`) |
| `14_rdiv.py` | **the solver-free rightward division for one twin** (Def. 3.2), `case` mode over all stack words |
| `14_redge.py`, `14_redge_full.py`, `14_redge_ac.py` | existence of anti-chain rightward edges (structured / complete; with an `A → C` part) |
| `14_mu.py`, `14_theta.py`, `14_theta2.py`, `14_bare.py` | the renormalised bigon `RF`, its constant term, normalisation multipliers |
| `14_hquo.py`, `14_tau.py` | the failed natural division candidates for `H` |
| `14_hsolve.py` | discovery: structured `H` (option `quick=1`: solvability only) |
| `14_bigons.py`, `14_phi_ideal.py` | renormalised bigons of the D_4 prefix; Gröbner test of the intertwiner ideal |
| `14_norm.py` | **closed formula for `λ, μ`** (Prop. 4.2), comparison with 12 |
| `14_roles.py` | (iii) coefficients vs. the expansion (Obs. 4.3) |
| `14_words.py` | the stack words of all steps of a case |
| `14_cmp_edge.py`, `14_cmp_edge_all.sh` | division edge vs 12's `G_BC` term by term (one step / all one-twin right stacks) |
| `14_check12_bc.py` | is 12's `G_BC` an anti-chain map on its own (direct composition, sampled) |
| `F14_prop11.py`, `F14_prop11_batch.sh` (post-referee, the fixer's) | Prop. 1.1 as revised: cone shape, `ι = (−1)^{|U∩J|}`, X-datum by exact solve, X/Y equations, `D_K² = 0`, `χ_1` chain, `χ_2` anti-chain, `χ_1χ_2 = G`; log `F14_logs/prop11_all.log` |

*Rerun commands for the logs quoted:* `python3 14_onestack.py identity A 3 2 2312 --negctrl`;
`python3 14_rdiv.py case D 5 5` (etc.); `python3 14_norm.py D 5 1 --compare`; `python3 14_roles.py D 4 1`;
`./14_cmp_edge_all.sh`; `python3 14_hsolve.py D 5 1 12354321 M=r_2^2*r_3^2*t_2_3^2*t_3_4*t_3_5 maxdots=1 npairs=3 quick=1`;
`python3 14_redge_full.py A 5 3 345234123` (long: > 1 h).
