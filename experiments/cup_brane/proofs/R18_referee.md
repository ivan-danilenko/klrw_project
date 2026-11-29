# R18 — Referee report on `18_gluing_mult2.md` (rounds 1–3)

## REVIEW NOTES (keep at the top; updated after every statement)

* 2026-11-29: started. Read README_FOR_PROVERS, PROOFS §§1–2½, 06 §§1–7.2, 14 §§0–4.3, 16 (REVISION NOTES, §§0–3.0),
  12 §§0–2, R16 (format). Scripts `checks/R18_*.py` (own code; only the algebra primitives of `06_lib` — Setup,
  brackets `D(s→s′)`, tree differential, `Phi` — are used), logs `checks/R18_logs/`.
* §2 by hand: Lemmas 2.1–2.6, Thm 2.8 re-derived line by line (positions/inversions of Lemma 2.6 recomputed; one
  inaccurate sentence, harmless). Correct.
* `R18_freelinker.py` (python3, log `freelinker.log`): Lemma 2.1 on **978** twin stack words of 31 minuscule cases ×
  both sides (sl_4…sl_12 ω_2 and duals, D_4…D_9 ω_1, all half-spins of D_4–D_7, E_6 ω_1/ω_6, E_7 ω_7, sl_7/sl_8 ω_3,
  ω_4; ideals with every colour ≤ 2): always exactly 2 linkers and ≥ 1 free, pairing identity at every slot. Brute
  force over all (M2) words of length ≤ 7 (A_3, A_4, D_4, D_5) / ≤ 6 (A_5, E_6), every red colour, with the pairing
  identity at a, m, linkers: 1398 instances, all with exactly 2 linkers and a free linker. **No counterexample.**
* `R18_l1.py` (own Ψ, X, κ_z, Y_z, G′ of 06 Def. 6.2, division; log `l1_new_small.log`): new words `23451234` (sl_8 ω_2,
  two **linked** prefix pairs), `675645`, `6756` (sl_8 ω_2 right, red 6), `421324`, `42132` (D_4 ω_4), and the
  non-minuscule (M2) words `121` (A_2 r1), `1231` (A_3 r3), `21342` (D_4 r2, **three** linkers), `412341` (A_4 r3, a
  prefix pair): (a)–(f) exact for every free linker; every non-free linker fails (b), (d), (e), (f) at every/most
  sources; sign controls detected. `l1_new_big.log`: D_6 ω_1 `1234654321` (z = 2 inner slot of the prefix pair (2,9)),
  `12346543`, sl_8 ω_2 `6756453423` (three prefix pairs, two links): all exact for the free linker, non-free fails.
* §§3–4 by hand: Prop. 3.1 (corrected) and the identity `W♯ = Ψh + ζkF + (khd_L − d_Lkh)`, Cor. 3.2, (3.1)/(3.2),
  Props. 3.3, 3.4 (the counting Π·∏_S = P_a q_{az′} redone in both cases), Prop. 3.6 (block algebra), Lemma 4.2,
  Prop. 4.3, Thm 4.4, Prop. 4.5, the identity `ζ(BF − FA) = −g_aζh − (d_Rω + ωd_L)` — re-derived; correct except:
  * **(★) is not proved for (M2) in general** (18 §3 says "for (M2) it exists and is explicit: PROOFS Thm 13(c),(d),
    06 Thm 6.2 / Rem. 5.3"; 06 §7.2 says the opposite: Conjecture H not derived from Thm 6.2). It *is* proved when
    the prefix is multiplicity-free: then 06's `G(w) = Γ` with `h = −r_cÊ` (I derived this; one line). So F1 is fine.
  * Lemma 4.2's proof uses the *shape* of `h` (pure exchanges a↔n with forests), not only (★): hypothesis missing.
  * `Q̃ = Q + e·h`, `δQ = e` need the pairing identity at n (deg_{x_n} P = 3): **counterexample** `21342` (D_4, red 2;
    (M2), one twin, free linkers, (★) holds): `Q + e·h` not a chain map (16/32 sources), `Q + (δQ)·h` is (0/32)
    (`star_21342.log`). Lemma 4.2's general formula is right; its "in particular" and Prop. 3.6(a) need the hypothesis.
* `R18_star.py` (log `star_small.log`): (★) with `−r_cÊ` exact on F1 words; with Conj. H's `h` on `675645`, `421324`,
  `412341` (prefix pairs; `−r_cÊ` alone fails at 12/32 on `675645`); Lemma 4.2 (`x_n − h`, `x_a + h`, `Q + eh`,
  `s_{c′}`) exact, controls fail at half the sources; `[h, x_a] = −ζh` exact.
* `R18_divstar.py` (complete ansatz, log `divstar_F1.log`): **(Div*) holds** (with block LR = R) on the new F1 words
  `42132` (D_4 ω_4), `6756`, `23412` (sl_8 ω_2), `532143` (D_5 ω_5), `134254` (E_6 ω_1); in all of them the block
  `c : C_R → C_L` has **no** homogeneous elements of its degree (c = 0 forced); Prop. 3.6(b) block equations read off and
  checked separately: exact. Controls (LR block 0, −R; right side Q without eh): unsolvable.
* `R18_thm44.py` (log `thm44.log`; the recursion built from the *statement* of Thm 4.4, own (Div*) solutions as (i),
  own Koszul `K_g`, own embedding `1⊗K`, `K⊗1`): `[d, K] = μf` exact on `4534`, `45342` (slot above the twin),
  `42132`, `6756`, `134254` (E_6) with `f` = sum of the colour-c dots (γ_n ≠ 0); dropping `μγ_n𝔨_n` fails at every
  source; `−B` instead of `B` makes ω non-divisible. ω = 0 at every twin level (Prop. 4.5).
* **Finding (coverage understated):** in class C (no twin at p, one prefix pair (y,b)) the coefficient γ_b of the
  twin slot in the expansion of `c_0` is **always 0** (pairing identity: no slot j ≥ b+1 without twin, nor p, is
  adjacent to c(b), else A_j ≥ 2), so Thm 4.4 at b needs **no (i)** — only (ii), which is Prop. 4.5. Checked:
  `45342`, `3423`, `2132` with `f = c_0`: γ_b = 0, and the recursion without the twin-slot term is exact. So class C is
  **proved**, and steps with both sides in {A, C} are proved outright (sl_5: +2, sl_6: +2, sl_7: +2).
* `thm44_pairs.log`: recursion through a twin slot whose prefix has a pair (beyond Prop. 4.5): `421324` (D_4 ω_4;
  level 6, prefix pair (2,5)): **ω ≠ 0 but divisible by ζ**, `[d,K] = μf` exact, dropping `−ζ^{-1}ω` fails at
  18/64 — a real test of the 2-cell block of Thm 4.4; `675645` (sl_8 ω_2): ω = 0, exact. (Div*) solvable at both
  B2-type slots (with Conj. H's h).
* `R18_coverage.py` (own classifier; hypotheses checked per step; log `coverage.log`): per-step lists identical to the
  author's; the "modulo" column (6, 10, 12, 12, 6, 6, 6) is right; every cited hypothesis holds at every step
  (pairing identity at every slot of both words, exactly two linkers with a free one at every twin, γ_b = 0 at every
  C word). Corrected "proved" column: 4, **6, 6, 6**, 4, 4, 4 (sl_5 steps 1, 9; sl_6 steps 4, 15; sl_7 steps 8, 22).
* `R18_assembly.py` (own two-stack envelopes in Prop. 6's convention, own one-stack data from `R18_rec.py`; logs
  `assembly_A3w2.log`, `assembly_more.log`): **Prop. 5.2 exact** (`D_{J′}G + GD_J = 0` at every source) at sl_4 ω_2
  steps 0 (twin on Y), 1 (A/A), 5 (twin on X), sl_5 ω_2 steps 3 (twin on Y), 9 (**class C on X**, dot lemma built
  with γ_b = 0, no (Div*)), D_4 ω_1 step 6 (twin on X); G(∅→∅) ≠ 0 at all six. Controls: unsigned ι, no
  `(−1)^{|U_Y|}`, μ → −μ fail at 8–62 sources wherever they are informative.
* `R18_prop3.py` (log `prop3.log`): Prop. 3.1 corrected identity exact on `42132`, `421324`, `6756`, `675645`, `23412`
  (round-1 form fails at every source), `W♯ = Ψh + ζkF + (khd_L − d_Lkh)` exact; Prop. 3.3 (`[d_{Φ,L}, E′] = ρ′`,
  `E′ ≡ kΦ` mod ζ′, `R_ΦΦ = Q′ − [d_{Φ,L}, H′_1]`) exact, control z↔z′ fails at 3/4 of the sources; Prop. 3.4 exact,
  opposite sign non-divisible everywhere.
* `R18_lemma51.py` (log `lemma51.log`): Lemma 5.1, **even case wrong as stated**: `d(T⊗1) − (T⊗1)d =
  (−1)^{|U_Y|}(d_1T − Td_1)⊗1`, not `(d_1T − Td_1)⊗1` (8/32 failures vs 0); odd case right. Unused in Prop. 5.2.
* `R18_factor.py` (log `factor.log`): **repair route for (★) with prefix pairs**: `G(w) = diag(G′⊗1, 1⊗G′)·Γ_H`
  (06 Def. 6.2 for w, Conj. H's Γ) holds exactly on `421324`, `675645`, `412341`, `23451234` (two linked pairs); if
  proved (a product-rule computation like Lemma 2.6), (★) for Conj. H's h follows from 06 Thm 6.2 + triangularity.
* Report complete (2026-11-29). No fatal error; four repairable points (R1–R4), nine cosmetic (C1–C9).

---

## A. Summary verdict

**No fatal error.** Every statement marked [proved] in §§2–7 was re-derived by hand; every one was tested by my own
code on words the author did not use, with negative controls. The five results another prover is building on:

* **Theorem 2.8 (with Lemmas 2.1–2.6): correct as written, and safe to use.** This includes "twin, no linker at all
  cannot happen" (under the pairing identity at a and m). I found no word in the stated range with a twin and no
  free linker: 978 minuscule stack words and 1398 brute-force words. The theorem itself does not need the pairing
  identity. It is exact on non-minuscule (M2) words, among them one with three linkers.
* **Lemma 4.2 and Prop. 3.6: correct, but with two missing hypotheses.**
  * The proof uses the *shape* of `h`, not just (★).
  * `Q̃ = Q + e·h` (and so Prop. 3.6(a)) needs the pairing identity at the twin slot n. Without it the statement is
    false: counterexample `21342` (D_4, red 2). The general form `Q + (δQ)·h` is correct.
* **(★) is not proved for (M2) in general.** The text says it is, citing 06 Thm 6.2. 06 itself says Conjecture H was
  not derived from Thm 6.2. (★) is proved when the prefix at that slot is multiplicity-free (family F1), by a
  one-line argument the text omits. That is all the coverage table needs.
* **Prop. 5.2: correct.** It only uses the odd cases of Lemma 5.1, which are right. The even, left-factor clause of
  Lemma 5.1 has a sign error, but it is unused.
* **Cor. 4.6: correct, and more is true.** For the dot lemma of a stack word whose top slot has no twin (class C),
  the twin-slot coefficient γ_b vanishes identically. So hypothesis (i) is not needed at all there.

**The coverage table understates what is proved.**
* Class C needs no (Div*). So every step with both sides in {A, C} is proved outright: 6 (not 4) steps each for
  sl_5, sl_6 and sl_7 ω_2.
* Class B needs only (Div)_X or (Div)_Y in F1, not the full (Div*).
* The "modulo" column (6, 10, 12, 12, 6, 6, 6) is right. Every cited hypothesis holds at every step.

(Div*) itself holds in the complete homogeneous ansatz on five new F1 words: D_4 ω_4, sl_8 ω_2 ×2, D_5 ω_5, E_6 ω_1.
On all five, degree forces `c = 0`.

## B. Statement-by-statement verdicts

### §2 (L1)
* **Lemma 2.1 — correct.** (a) The counting `A_m − A_a = 2` is right. (b) The exclusion of "both linkers have an
  earlier slot of their own colour" via `A_a ≥ 2` is right. The minuscule clause holds for left stacks and for right
  stacks (dual posets, red `k*`). Checked: `freelinker.log`, 0 violations of the pairing identity in 31 cases × 2 sides.
* **Lemma 2.2 — correct.** It holds for *every* reduced word: all inversions of `Ψ(I)` contain α, so `D_1` never
  touches β. Checked exactly: `Ψ = ζ′Ψ^ψ − r_cX` at every source (column (a)).
* **Lemma 2.3 — correct.** The anti-involution argument for (a) is sound: it fixes (R2) and the braid defects and sends
  `φ ↦ −φ`. (c) holds because `ζ′·e_IAe_K` is the free submodule `(ζ′)·basis`.
* **Lemma 2.4 — correct.** The signs `(−1)^{[i>z]+[z>i]}` check out, and so does the sign of m on `C_R` (column (c)).
* **Lemma 2.5 — correct.** The double-inversion count `{z, β}` gives `q_{za} = P_z`. The cancellation of
  `P_z ≢ 0 mod ζ′` is legitimate.
* **Lemma 2.6 — correct.** I recomputed all twelve inversion conditions. One sentence is inaccurate (C5); the
  conclusion is unaffected. Exact on 12 words (10 new), including linked prefix pairs and `z` the inner slot of a pair.
* **Remark 2.7 — correct.**
* **Theorem 2.8 — correct as written.** The `<_c`-induction is valid: off-diagonal entries of `1⊗G′` preserve `ζ′A`
  by Lemma 2.3(b). The citation of 14 Prop. 3.1 with `d′² = 0` from Thm 9 is right. Hypotheses: (M2), N = 1, z free —
  no pairing identity, consistent with the tests on `121`, `1231`, `21342`, `412341`.

### §3
* **Prop. 3.1 (corrected) — correct, given (★).** I re-derived (a), (b), (c) with the placement of ζ, and the
  identity `W♯ = Ψh + ζkF + (khd_L − d_Lkh)`. Exact on 5 new words; the round-1 form fails at every source. The text
  cites (★) as "existing and explicit for (M2)"; that is true only in F1 (R1).
* **Cor. 3.2 — correct (given (★)).** Also correct:
  * the formula for ρ and "ρ ∈ (P_a, P_z)" (uses `P_a′` constant, by pairing at a);
  * (3.1) and (3.2), including `Q′ = ζQ + ρ″`.
* **Prop. 3.3 — correct.** I redid the two cases of the counting `Π·∏_S = P_a q_{az′}`. Exact on 5 new words.
* **Prop. 3.4 — correct.** Exact on 5 new words; the opposite sign is non-divisible at every source.
* **Prop. 3.6.**
  * (a) Needs the pairing identity at n (R3) and the shape of `h` (R2); with them, correct.
  * (b) Correct (block algebra; and computed: the three block equations read off my (Div*) solutions hold separately).
  * (c) Correct.
  * (d) Correct (C4 on the notation `A[ζ^{-1}]`).
  * The "routes examined" are remarks/computations, not refereed as proofs. The algebra of 1(i) is right
    (`ζ^{-1}Rζ = R + 2ζ′^{-1}(d_Lk − kd_R)`).

### §4
* **Prop. 4.1 — correct.** It needs the pairing identity, which the statement includes.
* **"Correction to 16 Lemma 3.3" — the identity `hg − gh = −g_aζh` is correct.** The identity
  `ζ(BF_n − F_nA) = −g_aζh − (d_Rω + ωd_L)` is re-derived, given (★). But the sentence "its hypothesis fails in every
  case where the lemma is needed" is false (C7).
* **Lemma 4.2.** The general formula `Γ^{-1}fΓ = f + δf·h` is correct for `h` of exchange shape (R2). The
  "in particular" for `Q̃` needs the pairing identity at n (R3). `[h, x_a] = −ζh` is exact.
* **Prop. 4.3 — correct.** So is the consistency remark: `Z − eh` is a cycle, from `[D,[D,·]] = 0`.
* **Theorem 4.4 — correct, given (i), (ii) and (★) for an h of exchange shape.** "Polynomial" also needs `γ_n`
  polynomial (C3). I implemented the recursion from the statement alone. It is exact on 7 words, among them one with
  ω ≠ 0 (`421324`), where dropping the 2-cell fails at 18/64 sources.
* **Prop. 4.5 — correct.** The proof's sentence mixes up the labels (C6). ω = 0 at every twin level with a
  multiplicity-free prefix that I ran.
* **Cor. 4.6 — correct.** It needs (★) at b, which holds in F1 (the text omits the argument; R1). It is stronger than
  stated (R4).

### §5
* **Lemma 5.1.** The right-factor clause is correct for both parities. The left-factor odd clause is correct. The
  left-factor even clause is **wrong by `(−1)^{|U_Y|}`** (C1; unused).
* **Prop. 5.2 — correct** (Prop. 6's sign convention).
  * Re-derived: `F^X_{2st}G_AB + [d, X-part] = ((F^XR^X + [d_R,H^X])⊗1)ι`, and the Y analogue; ι intertwines
    `d_{b′}`, `d_{b″}`; there is no path a → c.
  * Computed by direct composition at 6 steps with own envelopes and own data.

### §6
* **Prop. 6.1 — correct.** In the two steps I ran with a twin on the X side (sl_4 ω_2 step 5, D_4 ω_1 step 6), the
  `(a p)`-part of `R^X(∅→{p})` cancels, leaving a single klrw term. "Plus terms of (a p)" should read "possibly zero" (C9). The non-null-homotopy claim is computed, not claimed
  proved — fine.

### §7
* **Theorem 18.2.**
  * (a) Correct.
  * (b) Correct.
  * (c) Correct, except for the sign of the X-side homotopy (C2). The pairing identity is implicit in "cup brane".
  * (e) Correct.
  * (d) Correct only given (★) (R1).
* **"Not proved" list.**
  * Item 1 overstates what is needed: (Div*) is needed at a prefix slot b only when γ_b ≠ 0 (R4).
  * Missing item: (★) at twin slots whose prefix has pairs (R1).
* **Coverage table.** The "modulo" column is right. The "proved" column should be 4, 6, 6, 6, 4, 4, 4 (R4). Per-step
  lists are reproduced exactly (`R18_logs/coverage.log`).

## C. Errors

**Fatal:** none.

**Repairable.**
* **R1 — (★) is claimed but not proved for (M2).**
  * *Location:* §3, opening paragraph ("for (M2) it exists and is explicit: PROOFS §2.3 Thm 13(c),(d), 06 Thm 6.2 /
    Rem. 5.3"). It is used as a hypothesis in Prop. 3.1, Cor. 3.2, Prop. 3.6, Lemma 4.2, Thm 4.4 and Thm 18.2(d), and
    tacitly in "F1: … h = −r_cÊ".
  * *What is true:* if the prefix `u′` is multiplicity-free, then 06 Def. 6.2 for `u` has `G′ = 1` and
    `G(u) = [[ζ, −r_cÊ],[0,1]] = Γ`. (The sign `ε(I,{(a,n)}) = ε_a(I∖n)` is the in-place replacement.) So 06 Thm 6.2
    *is* (★) with `h = −r_cÊ`. With prefix pairs, (★) is Conjecture H/T, computed only; 06 §7.2 says so explicitly.
  * *Repair:*
    1. Add the F1 argument.
    2. State (★) as a hypothesis beyond F1.
    3. Add it to §7 "Not proved".
  * *Suggested route for (★) with prefix pairs:* prove the factorisation `G(u) = diag(G′⊗1, 1⊗G′)·Γ_H` by the product
    rule (like Lemma 2.6). Then (★) follows from 06 Thm 6.2, the chain map `diag(G′⊗1, 1⊗G′)` (06 Thm 6.2 for `u′` and
    naturality) and its triangular injectivity. The factorisation is exact on `421324`, `675645`, `412341` and
    `23451234` (two linked pairs) (`factor.log`).
  * *Impact:* none on the coverage table, since classes A, B, C need (★) only in F1. Thm 4.4 and Prop. 3.6 at B2/X
    slots depend on it.
* **R2 — Lemma 4.2 uses the shape of `h`.**
  * *Location:* Lemma 4.2, "hf = f^τh". This holds for the terms of 06 Conjecture H / 11's transport row in (M2), and
    for `−r_cÊ`, but not for an arbitrary `h` satisfying (★). (★) leaves `h` free up to an anti-chain map `h₀`, and
    `ζ^{-1}(fh₀ − h₀f)` need not be polynomial.
  * *Repair:* add the hypothesis "every term of `h` is a polynomial times a pure exchange carrying the strand of a to
    slot n and that of n to a, permuting the strands of each other colour among themselves without same-colour
    crossings". It holds for Conjecture H's h in (M2) and for `−r_cÊ`. The same applies to Prop. 3.6 and Thm 4.4.
* **R3 — the pairing identity at n is missing for `Q̃ = Q + e·h`.**
  * *Location:* Lemma 4.2 ("In particular … Q̃ := Q + e·h", "δQ = e"), Prop. 3.6(a) (hence 3.6 as stated), §0
    (`Q = e x_m + c_0`), and Thm 4.4 ("γ_n its coefficient for Q_n" presupposes `Q_n` linear).
  * *Counterexample:* `21342` (D_4, red 2) satisfies every stated hypothesis: (M2), one twin, three free linkers, (★)
    with `−r_cÊ`. But `deg_{x_n} P = 4`, `Q` is quadratic, `δQ ≠ e`, and `Q + e·h` is **not** a chain map (16/32
    sources). `Q + (δQ)·h` is a chain map (0/32) (`star_21342.log`).
  * *Repair:* add "pairing identity at n" (true for every stack word), or define `Q̃ := Q + (δQ)·h`.
* **R4 — the coverage table and §7 item 1 understate the proved range.**
  * *Location:* §3.6 item 3 (classes and table), §7 item 1, Thm 18.2(e).
  * *Argument:* take class C (top slot p without twin, one prefix pair (y,b)), and `f = c_0 = t′x_{y′}`.
    1. No slot j > b without twin, and not p, can be adjacent to `c(b)`: it would have `A_j ≥ 2` with `N_j = 0`,
       against the pairing identity.
    2. So the top-down expansion never touches `x_y, x_b`, and `γ_b = 0`.
    3. Then Thm 4.4 at b needs no (i). `K_f = [[−B, −ζ^{-1}ω],[0,A]]` with ω = 0 (Prop. 4.5) and `δg = 0`. This is
       16 Lemma 3.3 in its valid case γ_n = 0.
    4. Hence class C is proved. It needs only (★) in F1 (R1, available).
  * *Checks:* `γ_b = 0` at every class-C word of the table (`coverage.log`). The recursion without the twin-slot term
    is exact on `45342`, `3423`, `2132` (`thm44.log`). The whole step sl_5 ω_2 step 9 (class C on X) passes the
    assembly test.
  * *Consequences:*
    * "Proved" column: sl_5 ω_2 steps 1, 9; sl_6 ω_2 steps 4, 15; sl_7 ω_2 steps 8, 22 are added, giving
      4, 6, 6, 6, 4, 4, 4.
    * Class B needs only (Div)_X (left stack) or (Div)_Y (right stack) in F1, not `Z = eh`.
    * §7 item 1: (Div*) at an outer prefix slot b is needed only when γ_b ≠ 0 (B2 and X words).

**Cosmetic.**
* **C1 — Lemma 5.1, even left-factor clause.** It should read `d(T⊗1) − (T⊗1)d = (−1)^{|U_Y|}(d_1T − Td_1)⊗1`.
  Computed: the stated form fails at 8/32 sources, the corrected one at 0 (`lemma51.log`). Unused.
* **C2 — Thm 18.2(c): "H = −1⊗K" is the Y side only.** On the X side `H^X = K⊗1` (resp. `μH^X_div + K⊗1`), because
  `d_R = −d′⊗1`.
* **C3 — Thm 4.4: "K_f is polynomial" also needs `γ_n` and `K_g` polynomial.** Write `μf`, `μγ_n` as in Cor. 4.6.
* **C4 — "A[ζ^{-1}]" (Prop. 3.6(d), §4.3).** ζ is not central in A. Read it as `A[Δ^{-1}]` of 06 §9 (Δ central), in
  which ζ is invertible.
* **C5 — Lemma 2.6 proof: "{A_p, α} — α stays left of A_p throughout" is false when `pos(a) > −b_p`.** α passes
  `A_p` in κ_z. The needed fact (not inverted by `[σ_F]`) holds.
* **C6 — Prop. 4.5 proof: the strand names α′/β′ and the two products are interchanged in one sentence.** The
  conclusion is correct (ω = 0 computed).
* **C7 — §4: "[h,g] = 0 fails in every case where the lemma is needed" is false.** It holds iff γ_n = 0: 15/50 levels
  in 16 (R16), and every class-C use (R4). 16's revision already says so; 18 should align.
* **C8 — Thm 18.1: μ is used both for the dot-lemma monomial in `H = μH_div − 1⊗K` and for the gluing coefficient.**
  With normalised R, `(R, μH_div − 1⊗K)` is not a datum. The edge must carry the normalisation: `(μ_Y R, H^Y)`.
* **C9 — Prop. 6.1: "plus terms of the bijection (a p)".** These are zero at both X-twin steps I ran. Say "possibly zero".

## D. Independent tests

The scripts are in `proofs/checks/` and the logs in `proofs/checks/R18_logs/`. All arithmetic is exact over ℚ.
Only `06_lib`'s algebra primitives are used. Ψ, X, κ_z, k, Y_z, G′, h, Q, the division, the (Div*) solver, the
recursion and the two-stack envelopes are my own code.

| claim | script / log | words (all new unless noted) | result | controls |
|---|---|---|---|---|
| Lemma 2.1 | `R18_freelinker.py` / `freelinker.log` | 978 stack words, 31 cases × 2 sides (incl. sl_12 ω_2, D_9 ω_1, E_6, E_7, half-spins); brute force: 1398 (M2) words satisfying its hypotheses | 2 linkers, ≥ 1 free, always; **no word with a twin and no free linker** | without the hypotheses most words have none (e.g. D_5: 97112 of 122288) |
| Lemmas 2.2–2.6, Thm 2.8 | `R18_l1.py` / `l1_new_small.log`, `l1_new_big.log` | sl_8 ω_2 `23451234`, `675645`, `6756`, `6756453423`; D_4 ω_4 `421324`, `42132`; D_6 ω_1 `1234654321`, `12346543`; non-minuscule `121`, `1231`, `21342` (3 linkers), `412341` | (a)–(f) exact for every free linker; `(1⊗G′)R = R_Φ(G′⊗1)` exact | non-free linkers fail (b), (d), (e), (f); k sign-flipped at ∅: 3–10 sources; globally: all |
| (★), Lemma 4.2, Prop. 3.6(a) | `R18_star.py` / `star_small.log`, `star_21342.log` | `2132`, `6756`, `675645`, `42132`, `421324`, `412341`, `21342` | (★) exact (F1: `−r_cÊ`; pairs: Conj. H); `x_n − h`, `x_a + h`, `Q + eh`, `s_{c′}` chain maps; `[h,x_a] = −ζh` | `x_n + h`, `Q`, `Q ± eh` variants, single pair dot: fail at half the sources; **`21342`: `Q + eh` fails, `Q + (δQ)h` holds** |
| Props. 3.1, 3.3, 3.4 | `R18_prop3.py` / `prop3.log` | `42132`, `421324`, `6756`, `675645`, `23412` | all exact | round-1 form of 3.1 fails everywhere; z↔z′ in E′: 75 %; −h_Φ: 100 % |
| (Div*), Prop. 3.6(b) | `R18_divstar.py` / `divstar_F1.log` | F1: `42132`, `6756`, `23412`, `532143` (D_5 ω_5), `134254` (E_6 ω_1) | solvable (complete ansatz); c = 0 forced by degree; block equations hold separately | LR block 0 or −R, right side Q: unsolvable |
| Thm 4.4, Prop. 4.5, Cor. 4.6 | `R18_thm44.py` / `thm44.log`, `thm44_pairs.log` | `4534`, `45342`, `42132`, `6756`, `134254`; prefix pairs `675645`, `421324` (ω ≠ 0); class C: `45342`, `3423`, `2132` | `[d,K] = μf` exact; ω = 0 in F1; ω divisible by ζ at `421324` | no `μγ_n𝔨_n`: fails 16–64/16–64 (γ_n ≠ 0); no 2-cell at `421324`: 18/64; −B: ω not divisible |
| Prop. 5.2, Prop. 6.1 | `R18_assembly.py` / `assembly_A3w2.log`, `assembly_more.log` | sl_4 ω_2 steps 0, 1, 5; sl_5 ω_2 steps 3, 9; D_4 ω_1 step 6 | `D_{J′}G + GD_J = 0` at every source; G(∅→∅) ≠ 0 | unsigned ι, no `(−1)^{|U_Y|}`, μ → −μ: 8–62 sources (where informative) |
| Lemma 5.1 | `R18_lemma51.py` / `lemma51.log` | `2132` ⊠ `3` | odd clauses right | even left clause wrong by `(−1)^{|U_Y|}` |
| coverage table | `R18_coverage.py` / `coverage.log` | 7 cases, all steps | lists = author's; hypotheses hold; corrected proved column | — |
| route to (★) | `R18_factor.py` / `factor.log` | `421324`, `675645`, `412341`, `23451234` | `G(u) = diag(G′⊗1,1⊗G′)·Γ_H` exact | — |

## E. For the agent building on 18

* **Theorem 2.8:** use it freely, in the stated generality: (M2), one twin, any free linker. No pairing identity is
  needed for it.
* **Lemma 4.2 / Prop. 3.6:**
  * take `h` of exchange shape satisfying (★);
  * use `Q̃ = Q + e·h` only with the pairing identity at n;
  * (★) is proved in F1 (via 06 Thm 6.2, G′ = 1); with prefix pairs it is still Conjecture H/T.
* **Prop. 5.2:** use it freely, in Prop. 6's convention. The translation to 12's global-numbering signs is computed
  only (18 §7 item 5).
* **Cor. 4.6:**
  * safe in its stated form;
  * for class C dot lemmas, neither (i) nor any (Div*) is needed (γ_b = 0);
  * (Div*) at a prefix slot is needed only for B2/X words.
