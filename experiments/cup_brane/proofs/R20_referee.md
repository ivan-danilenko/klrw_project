# R20 — Referee report on `20_module_level.md`

## REVIEW NOTES (keep at the top; updated after every statement)

* 2026-11-29: started. Read README_FOR_PROVERS, PROOFS §§1–2.8, GLUING §§1–3 and §§5–7 (updates), 15 §§0–1.4, §2
  (D_5 ω_5 step 0), §5, 12 §0 (H_0 criterion), 06 §9, 02 §8, R18 (format), the refereed file, and the scripts
  `checks/20_lib.py`, `20_counterexample.py`, `20_envelopes.py`, `20_modmaps.py`, `20_homcplx.py`, `20_modcomplex.py`,
  `20_lift.py`. My scripts: `checks/R20_*.py`; logs `checks/R20_logs/`.
* Machine: another agent's job holds 22 GB, swap nearly full. All my jobs run under `R20_guard.py` (timeout, kill at
  12 GB RSS), one at a time.
* `R20_counter.py` (log `counter.log`): S_1 of sl_4 ω_2 **built by hand** (Koszul cube of identity moves, global
  numbering p1 | p4 p2 p3; no 12_lib/20_lib), d² = 0. **Counterexample reproduced exactly**: z = x_p4 m_p1 − x_p1 m_p4
  is a cycle over R_pol; in its multidegree dim C = (3, 4), rank 3, H_1(g) = 1, z not a boundary; Laurent class
  dim C = (11, 19, 9, 1), H = 0, z a boundary. Singular (own script): H_1 ≠ 0 over R_pol, exact with params 1,
  H_0 vdim 1 at the base state; Ann(class of z) = (u_2, t_23x_22 + t_32x_31, t_12x_11 + t_21x_22) = the stated Ann H_1.
  Parameter lattice: rank 10 in a rank-12 group, G/Λ = ℤ² ⊕ (ℤ/2)⁴ (so Lemma 1.1(a) does need κ^× divisible, as
  stated).
* `R20_env.py` (logs `env_A3_w2.log`, `whole_A3_w2.log`; own e(s)C with klrw's `braids_by_states` basis, own Singular
  script, own state classes; envelopes and brane terms from 15_load). sl_4 ω_2, all 6 envelopes × all 54 classes:
  params 1 exact in degrees ≥ 1 everywhere; R_pol non-exact (degree 1) at 12, 8, 5, 5, 5, 4 classes — **exactly 20's
  numbers**; H_0 dims/q-degrees as in 20's logs; Euler characteristic Σ(−1)^h HS(C_h) = HS(H_0) at every class (so
  the H_0 dims are consistent with exactness). Whole brane (all orders): params 1 exact in degrees ≥ 1 at all 54
  classes, H_0 ≠ 0 only at the class of `W 2 1 3 2 W`, dim 1, q-degree 0; R_pol non-exact at 11 classes, degrees
  1–4. **Reproduced.**
* `R20_hom.py` (log `hom_A3_w2.log`; own Hom/Hom-complex code on 15_load data, exact ranks over ℚ, own piece
  enumerator). sl_4 ω_2, formal and params 1: placement consistent (one offset per component, potentials consistent);
  Hom(Δ_k, Δ_m) in brane degree: 1 at the 6 adjacent pairs and at S_4→S_1, 0 at the other 23 ordered pairs; every
  G(∅→∅) one term, the stated monomials, module map, non-zero mod image; no λ/v is a module map; composites as stated
  (square 4→1: each path non-zero, sum 0 exactly). Hom complex: Hom_K = 1 at 6 first-order pairs, ambiguity 0 at all 8,
  obstruction 0 except S_4→S_1 (1). **All reproduced.** Note: at order n ≥ 2 the gauge spaces X_n are **empty** in sl_4
  (dim 0 at raise n, both settings): there the higher components are not merely unique up to gauge, they are unique.
* `R20_lift.py` (log `lift_A3_w2.log`; own per-vertex lift from the six generators only). sl_4 ω_2, params 1: succeeds
  (149 non-trivial local systems, ≤ 18 unknowns), D² = 0. **But the "back to R_pol" step is choice-dependent and does
  not give the brane:** with my particular solutions M = r_2t_21t_23u_2 (20 reports M = u_2 with its own), so the
  polynomial twisted complex has G(∅→∅) = M·λρ_p (e.g. S_5→S_4: r_2t_21t_23u_2ψ_1234 instead of ψ_1234) — a different
  multidegree, not isomorphic to the stored brane over R_pol. **New positive finding:** the lift run **directly over
  R_pol** with the stored generators (12's λ) also succeeds for the whole sl_4 brane (145 systems), D² = 0 exactly over
  ℚ[r,t,u] — i.e. the stored normalisation is rebuilt; 20 did not try whole branes over R_pol.
  D_4 ω_1 (log `lift_D4_w1.log`, 200 s, 7 GB): params-1 lift succeeds (1056 systems, ≤ 140 unknowns, as 20), D² = 0;
  restored + rescaled: M = r_1r_2t_12u_1t_21t_23t_24 (20: u_1t_21), again a different object; **direct R_pol lift
  with the stored generators succeeds** (1006 systems, ≤ 107 unknowns), D² = 0 exactly over R_pol.
  sl_5 ω_2 dump (log `lift_A4_w2_formal.log`, 217 s, 8.4 GB): **direct R_pol lift with the stored generators succeeds**
  (1454 systems, ≤ 126 unknowns), D² = 0 exactly over ℚ[r,t,u].
* `R20_braidcheck.py`: my own cocode-word enumerator = klrw's `braids_by_states` on 180 random state pairs (sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2 algebras); used for the 10-strand records below.
* `R20_first.py` (logs `first_A4_w2.log`, `first_D5.log`; own Hom code on 15_load records): sl_5 ω_2 steps 0, 1 and
  D_5 ω_1 step 0: G(∅→∅) one term, Hom = 1 in both settings, module map, non-zero; bare ρ_p not a module map; sl_5
  steps 0, 1: λ is the unique minimal admissible divisor (exhaustive, 216 and 8 divisors); D_5 ω_1 step 0: complete
  descent through admissible single divisions gives the unique minimal element λ/t_32 (as 20). Remark: the
  admissible set is automatically an up-set (parameters central), so "no λ/v is a module map" already proves λ is
  the least admissible **divisor of λ**; 20's "greedy descent" caveat matters only for the per-vertex sets of §3.4.
* `R20_lambda.py` (logs `lambda_A3_w2.log`, `lambda_first.log`): the ideal I = {f ∈ ℚ[r,t,u] : fρ_p is a module map}
  computed over the **whole** polynomial ring (Singular: quotient + elimination of the dots, intersected over the
  one-element vertices; I is a monomial ideal since the parameter degrees are independent). sl_4 ω_2 (6 steps),
  sl_5 ω_2 s0, D_5 ω_1 s0, D_5 ω_5 s2, s17: **I is principal**, I = (λ) resp. (λ/t_32), (λ/t_34), (λ/t_35), and at
  every step exactly **one** one-element vertex imposes a condition. This confirms §3.4 and strengthens it (20 only
  searched the divisors of λ).
* `R20_hom.py --pairs` (log `hom_A4_w2_pairs.log`; exact ranks over ℚ, own enumerator): sl_5 ω_2 dump, the pairs of
  15 §5.3 and the non-root ones: ambiguity group 0 at 4→0, 7→4, 9→6, 9→7, 7→0, 9→4; obstruction 0 there; square
  8→5: obstruction 1, ambiguity 0 — formal and params 1, with 20's exact X-dimensions. **Reproduced over ℚ** (20: mod p).
  Here the gauge spaces X_n are non-empty (28, 9, 24, 28 at the order-2 pairs), so 15's kernels are genuine gauge.
* Whole D_4 ω_1 brane at sampled classes (`R20_env.py --whole`): **stopped** by me after ~10 min, because one class
  took > 7 min of Singular (1.5 GB). Not a result. Replaced by the all-class envelope check below.
* `R20_classes.py` (log `classes.log`): the class of the H_0 state under ψ² = 1 swaps has 2, 2, 5 states (sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2), exactly the states W_L w W_R for the linear extensions w. So "simple" in §5 follows from the
  computed dimensions.
* All-class envelope check for D_4 ω_1 at params 1 (`R20_env.py --fast`): the first attempt with klrw's enumerator
  reached 6.8 GB in 5 min, so I stopped it and restarted per envelope with my own enumerator. S_0 (log
  `env_D4_w1_S0.log`, about 8 min): **exact in degrees ≥ 1 at all 324 classes**; H_0 ≠ 0 at 3 classes, one-dimensional
  each (q^0, q, q^2), including W 1 2 3 4 2 1 W; Euler checks pass. S_1–S_7 running (`env_D4_w1_S1to7.log`).
* Reruns of 20's own scripts from a scratch copy, because they write into `20_data/` (`R20_rerun.sh`; logs
  `rerun_20_*.log`). 20_counterexample, 20_lift (M = u_2, deterministic), 20_homcplx --exact and 20_modmaps, all on
  sl_4 ω_2: identical to 20's logs. 20_stacks on D_4 ω_1 words 1234, 12342, 124321 (`rerun_20_stacks.log`): params 1
  exact at all classes; R_pol non-exact at 0, 4, 12 classes; negative controls detected — identical.
  20_modcomplex on D_4 ω_1, params 1, all 324 classes (`rerun_20_modcomplex.log`): exact at every ℓ ≥ 1,
  H_0 ≠ 0 only at the class of W 1 2 4 3 2 1 W, one-dimensional, q 0 — identical.
* D_4 ω_1 envelopes S_1–S_7 at all 324 classes, params 1 (`env_D4_w1_S1to7.log`): exact in degrees ≥ 1 everywhere,
  Euler checks pass. With S_0, **all 8 D_4 ω_1 envelopes are exact at all 324 classes**. The guard stopped the process
  at 10.2 GB just after the last summary line, while it was writing the JSON summary; the log is complete.
* 2026-11-29: report complete. No fatal error. Repairable: R1–R4. Cosmetic: C1–C8.
* Report body (§§A, B) written. Found: §3.4 "bare ρ_p never a module map" fails at sl_4 S_5→S_4 (λ = 1, I = (1));
  scope point only.

---

## A. Summary verdict

**No fatal error.** The two proved statements (Lemma 1.1, Prop. 7.1) are correct, and so is the proof that the module
composites vanish automatically (§3.3). Every sl_4 ω_2 statement of the write-up was reproduced with my own code
(envelopes and brane from 15_load, everything else own: e(s)C with klrw's `braids_by_states` basis, own piece
enumerator, own Singular scripts, own Hom / Hom-complex / lift code), with identical numbers; the counterexample over
ℚ[r,t,u] was reproduced on an envelope built by hand. Samples of the larger cases (sl_5 ω_2, D_4 ω_1, D_5 ω_1, D_5 ω_5)
also agree, and on two points I find more than the write-up claims (the normalisation ideal is principal over the whole
polynomial ring; the per-vertex lift works directly over ℚ[r,t,u]).

**What the project should not take from the write-up as stated** (all repairable, details in §C):

1. **"5 whole branes rebuilt, D² = 0 exactly over ℚ[r,t,u]" (§6, Status) is overstated.** What §6 rebuilds over
   ℚ[r,t,u] is not the brane: after restoring Laurent monomials, every order-n component is multiplied by M^n, with M a
   monomial that depends on the arbitrary particular solutions (20: M = u_2 for sl_4; my run: M = r_2t_21t_23u_2). The
   first-order generators become M·λρ_p, i.e. a different multidegree; "this is a conjugation" holds only over the
   Laurent ring, so over ℚ[r,t,u] the result is a different twisted complex, not isomorphic to the stored brane. What is
   shown is the rebuild **over the Laurent ring** (up to gauge, by Prop. 7.1 and §4). **Repair (done here):** run the
   same per-vertex lift directly over ℚ[r,t,u] with 12's λ. It succeeds for the whole sl_4 ω_2, D_4 ω_1 and sl_5 ω_2
   (dump) branes, with D² = 0 exactly over ℚ[r,t,u] (`R20_lift.py`).
2. **The algorithm's success does not rest on a computed vanishing in the cases run.** §6 says solvability "is exactly"
   the exactness of e(s_U)S_m in positive degree (it is a sufficient condition), and that "with parameters 1 both hold
   in every case computed". For D_4 ω_1 and sl_5 ω_2 the exactness of the two-stack envelopes was sampled (30 of 324,
   20 of 378 classes per envelope), not checked at the states the lift meets. The lifts succeeded, and success is
   checked by composition, so the five rebuilds stand. But they are a-posteriori facts. I have now checked all 8 D_4 ω_1
   envelopes at all 324 classes (exact). sl_5 ω_2 (both chain sets) and D_4 ω_3 remain sampled. That the algorithm
   always succeeds is Conjecture 7.2(a),(b).
3. **(e) "H_0 = L is simple" is claimed for the Laurent ring.** Over R_L, L is free of rank one at each state; it is
   simple only after base change to a field with non-zero parameters (02 Thm. 8.1 states this correctly). At parameters 1
   simplicity does follow from what was computed (§B.5).
4. **The list "what a theorem needs" (§7) is incomplete.** It omits the scalar condition at the incomparable squares,
   which uniqueness up to envelope rescaling needs. It omits the class of twisted complexes (indexed by J(P), in the
   brane's degrees). Beyond multiplicity 2 the "only new vanishing statement" is not the only one: 06 Cor. 9.4 itself
   needs 06's comparison map, which is proved only for multiplicity ≤ 2, and cyclic stacks have no tree cube. Conjecture
   7.2 claims "every minuscule (g, ω_k)", so this gap matters.
5. Smaller overstatements (§C): the D_5 ω_5 step-0 sentence "therefore a coordinate restriction" (no chain-level map is
   known there); the "confirmation" of non-zero Hom-complex values via §3.1 (not valid over ℚ[r,t,u]; harmless); the
   R_pol non-exactness of "the brane" for D_4/sl_5 (only the module complex was computed, a different object over
   ℚ[r,t,u]); and the scope of "every word with a repeated colour" and of "λ_min is the least monomial".

The module-level picture is well supported **over the Laurent ring** in the five cases. Over ℚ[r,t,u] the picture is
false (envelopes and brane have torsion homology), but the gluing data survive there (Hom-complex groups vanish; λ_min
is forced at H_0; the direct lift works in three cases). A strategy change towards "prove (H-mod) over the Laurent
ring, then descend to ℚ[r,t,u]" is consistent with the evidence. The descent step is not covered by any argument in
the write-up: the §6 rescaling does not do it, and my direct lifts are computations.

---

## B. Per-claim verdicts

### B.1 Lemma 1.1 (parameters 1 = any non-zero values = Laurent ring) — **correct as written**

* *The rescaling automorphism exists.* G is free; Λ = ⟨deg p⟩ has rank = number of parameters. I checked this in klrw's
  grading group: 10 parameters (klrw keeps u_1, u_3 although no red strand of colour 1 or 3 exists), rank 10 in ℤ¹².
  It also follows by hand from (F2): the t's and u's give a divergence-free antisymmetric flow on a forest, hence zero.
  So χ_0 : Λ → κ^× with χ_0(deg p) = c_p exists, and c reaches **every** parameter r_c, t_cc', u_c independently.
  χ_0 extends to G because κ^× is divisible. This is really needed: G/Λ = ℤ² ⊕ (ℤ/2)⁴ for sl_4 ω_2 (`counter.log`).
  Over ℚ with non-square values the algebras need not be isomorphic, but ranks are invariant under field extension, so
  the numerical conclusion holds for every non-zero rational specialisation. φ(a) = χ(deg a)a sends each defining relation
  of A_c to χ(δ)·(the relation of A_1). I checked the homogeneity of all relations in (F2) by hand, including both braid
  defects.
* *Which answers it covers.* Every dimension or rank of a ℚ-linear map assembled from **G-homogeneous** elements (all
  scalings on) with consistent vertex degrees. For a specialisation the answer is taken in a G/Λ class, i.e. q-degree
  plus a (ℤ/2)^{N−1} parity class. For the Laurent ring it is taken in a G-degree, because (C ⊗ R_L)_g ≅ (C_1)_{[g]}.
  In particular, exactness, H_0 dimensions, Hom dimensions, Hom-complex groups and the solvability of the local
  systems transfer. For the brane, the homogeneity hypothesis is Task A's placement, which I re-checked for sl_4 ω_2 and
  sl_5 ω_2. Not covered: ℚ[r,t,u]; vanishing parameters (r = 0, u = 0, …); data homogeneous only for q.
* *Cosmetic.* The remark "its second free coordinate equals q/2" depends on the choice of basis. In the obvious basis
  (q, ε_0) of the free part, dots have (2, 2) and crossings (±1, ±1)/(−2, −2). The conclusion ("only q and parity classes
  survive") is right.

### B.2 Prop. 7.1 (obstruction theory) — **correct (standard); state its class of objects**

* Existence needs: the order-2 Massey equations solvable, i.e. the class of Σ_l g_kl g_lm in H_0(Hom(S_k,S_m)) is zero.
  This is a condition on the first-order classes: it does not change under first-order homotopies, by a one-line check.
  For n ≥ 3 it needs H_{n−2} = 0 in the brane degree.
* Uniqueness up to gauge needs H_{n−1} = 0 for n ≥ 2, and first-order components homotopic to the given ones. A gauge
  parameter of order n lives at raise n. Conjugation by exp(h) (or 1 + h) leaves orders < n unchanged and changes
  order n by [d, h]. I re-derived the proof.
* The remark "if every S_m resolves Δ_m all these groups are Ext^{<0} = 0" is right, and needs less than stated. It
  needs only the **target** S_m to be a resolution, in the internal degrees that occur: Hom(S_k, S_m) ≃ Hom(S_k, Δ_m),
  which has nothing at raise ≥ 1, and Hom(Δ_k, Δ_m) at raise 0.
* *Scope (cosmetic, but it belongs in the statement).* The proposition is about twisted complexes indexed by J(P),
  i.e. with components only for J_m ⊊ J_k, homogeneous of the brane's degrees π_k − π_m. klrw glues along a linear
  extension, so a priori the cup brane could have components between incomparable envelopes. The stored branes have
  none. A uniqueness theorem must either restrict to J(P)-indexed complexes or add the vanishing of the corresponding
  groups for incomparable pairs. Over R_L these vanish by Ext^{<0} = 0; over ℚ[r,t,u] they were not computed.
* Uniqueness "up to envelope rescaling" is a separate argument (§4, cycle invariants). It needs **each path composite
  of each square to be non-zero** in the rank-one Hom(Δ_k, Δ_m). This was computed (§3.3; I confirmed it for sl_4).
  It should be a hypothesis of the theorem (§B.7).

### B.3 Module composites vanish automatically (§3.3) — **correct as written**

At the source ∅ of S_k, d_k has no component out of ∅, and the first-order components have raise 0. So the order-2
Massey equation at ∅ → ∅ reads Σ_l G_kl(∅→∅)G_lm(∅→∅) = −Σ_{|w|=1} g_km(∅→w)d_m(w→∅), which lies in the image.
Changing representatives changes G(∅→∅) by image elements. Proof checked; the numbers (single-intermediate composites
zero mod image but not zero; on the square each path non-zero, sum zero exactly) were reproduced for sl_4 ω_2.

### B.4 The counterexamples over ℚ[r,t,u] — **correct; consistent with 02 and 06 §9**

* *sl_4 ω_2, S_1, base state:* reproduced **independently** (`R20_counter.py`). I built S_1 by hand as the Koszul cube
  of identity moves: both stacks are multiplicity-free, so the tree formula is δ_0 (PROOFS Thm. 5). d² = 0.
  z = x_p4m_p1 − x_p1m_p4 is a cycle over ℚ[r,t,u]. In its multidegree, dim C = (3, 4) with rank 3, so H_1(g) = 1 and z
  is not a boundary (C_2(g) = 0). In the Laurent class, dim C = (11, 19, 9, 1), H = 0 and z is a boundary. By Singular,
  H_1 ≠ 0 over ℚ[r,t,u], and Ann(z) = (u_2, t_23x_22 + t_32x_31, t_12x_11 + t_21x_22) exactly as stated.
* *All sl_4 envelopes:* non-exact over ℚ[r,t,u] at 12, 8, 5, 5, 5, 4 classes, always in degree 1. *Whole sl_4 brane:*
  non-exact over ℚ[r,t,u] at 11 classes, in degrees 1–4. Both reproduced (`R20_env.py`).
* *"Every one-stack cube whose word repeats a colour has H_1 ≠ 0":* the write-up claims this **for the 46 words it
  tested** (§1.2, §1.4(2)), and that is what the data support. The status-table row reads like a general statement;
  restrict it. The mechanism is not tied to the red colour: in D_4 ω_1, 12342 (red 1) repeats colour 2.
* *Consistency.* 02 Thm. 8.1 is over the Laurent ring, and 02 §8 says explicitly that ℚ[r,t,u] was not computed.
  Even for sl_2 ω_1, a hand computation at the state W_1 1 W_1 over ℚ[r,t,u] gives H_{>0} = 0 there but
  H_0 = R_pol[x]/(u_1x), which is not R_pol-free.
  06 Cor. 9.4 inverts all parameters and Δ and says nothing over R. The u_2-torsion found here dies when u_2 is
  inverted. No contradiction.
* *Scope (cosmetic).* §5's "over the polynomial ring the cup brane is not a resolution" is computed for the sl_4
  brane. For D_4 ω_1 and sl_5 ω_2 only the **module complex** was computed over ℚ[r,t,u]. Over ℚ[r,t,u] that complex is
  not quasi-isomorphic to the brane, because the envelopes are not resolutions there, so those two bullets say nothing
  about the brane's homology.

### B.5 The positive computed claims at parameters 1

* *"All degrees" (§§1.2–1.3, 5):* e(s)S is a bounded complex of finitely generated free Pol(s)-modules. Pol(s) acts by
  left multiplication, which commutes with the right multiplication by d (F1(ii)). Exactness in all degrees at once is
  decided by Gröbner bases (syz/reduce, global ordering dp), so the finite procedure is valid. States are taken up to
  the degree-0 isomorphisms given by crossings with ψ² = 1. I verified this independently: own script, own state
  classes, own basis enumeration. I added an Euler-characteristic control Σ(−1)^h HS(C_h) = HS(H_0) in q (dots of degree
  2), which matched at all 6 × 54 (envelope, class) pairs of sl_4.
* *Envelopes exact in positive degrees at params 1; H_0:* **reproduced** for sl_4 ω_2 (all 6 × 54). The one-stack claim
  (H_0 one-dimensional only at the class of e_∅, q-degree 0, dots acting by 0) is reproduced in sl_4 through S_5 =
  C(2132) ⊠ W and S_0. For D_4 ω_1 and sl_5 ω_2 the two-stack statement is **sampled** in 20 (30 and 20 classes per
  envelope). I checked **all 8 D_4 ω_1 envelopes at all 324 classes**: exact in degrees ≥ 1, Euler checks pass
  (`env_D4_w1_S0.log`, `env_D4_w1_S1to7.log`). sl_5 ω_2 remains sampled.
  The one-stack computation at all classes, together with exactness of induction (the basis theorem; not re-proved),
  would extend it to all classes. That argument is sketched in §1.3 and is right in outline: over a field Künneth needs
  no Tor, and over R_L the H_0's are R_L-free by Lemma 1.1(b).
* *Hom(Δ_k, Δ_m) in the brane degree:* **reproduced** for sl_4 (all 30 ordered pairs, both settings: 1 exactly at the
  6 adjacent pairs and at the square S_4→S_1). Also at sl_5 steps 0, 1 and D_5 ω_1 step 0 (records).
  *"In the brane degree" leaves out nothing that uniqueness needs:* all components and gauge parameters of a twisted
  complex with the brane's shifts are homogeneous of degree π_k − π_m. The π's are fixed by the degrees of the
  first-order maps, since the Hasse diagram is connected. Other degrees would mean other envelope shifts, i.e. a
  different object.
* *G(∅→∅) = λρ_p, one term, module map, non-zero:* **reproduced** for the 6 sl_4 components and 3 records. The bare ρ_p
  is not a module map over ℚ[r,t,u] at the 3 records I tested.
  *Scope of "over R_pol the bare diagram ρ_p is never a module map" (§3.4):* true at the 47 records, as the
  parenthesis says, but **not in general**. At sl_4 ω_2 S_5 → S_4, λ = 1 (§3.2's own table) and I = (1)
  (`lambda_A3_w2.log`), so the bare ρ_p is a module map there. "The normalisation is forced at H_0" is right; "it is
  never trivial" is not.
* *λ_min* (§3.4): **confirmed and strengthened.** The admissible set is automatically an up-set, because parameters are
  central. So "no λ/v is a module map" already proves that λ is the least admissible **divisor** of λ. 20's
  greedy-descent caveat therefore concerns only the per-vertex sets. Over the **whole** polynomial ring, the ideal
  I = {f ∈ ℚ[r,t,u] : fρ_p is a module map} is a monomial ideal (independent parameter degrees). Computed by Singular
  (quotient + elimination), it is principal at the 6 sl_4 steps, sl_5 s0, D_5 ω_1 s0, D_5 ω_5 s2 and s17:
  I = (λ), (λ/t_32), (λ/t_34), (λ/t_35). At each, exactly one one-element vertex constrains it. So "least" holds in the
  full monomial order, not only among the divisors of λ, at these 10 steps.
* *Ambiguity and obstruction groups:* **reproduced exactly over ℚ** (20: mod p) for all 14 sl_4 pairs. For sl_5 ω_2
  (dump) at 4→0, 7→4, 9→6, 9→7, 7→0, 9→4 (ambiguity 0, obstruction 0) and at the square 8→5 (obstruction 1,
  ambiguity 0), with 20's X-dimensions in both settings. In sl_4 the gauge spaces of order ≥ 2 are **empty**, so the
  higher components are unique, not just unique up to gauge. In sl_5 they are not empty (9–28 dimensions), and 15's
  kernels are genuine gauge.
* *Module complex exact, H_0 = L:* for sl_4 I reproduced the chain-level form, the whole brane at all 54 classes: exact
  in degrees ≥ 1; H_0 non-zero only at the class of W 2 1 3 2 W, one-dimensional at q-degree 0. **"Simple" is
  shown, not only the dimension.** L is one-dimensional at every state of a single class of states joined by
  invertible crossings (ψ² = 1), and zero elsewhere, so every non-zero submodule is everything. The class is exactly
  {W_L w W_R : w a linear extension}, since incomparable neighbours in a heap commute and W_L, W_R neighbour a strand
  of their own colour. The total dimensions 2, 2, 5 are the numbers of linear extensions. This holds at parameters 1
  (any field with non-zero parameters); see §A item 3 for the Laurent ring.

### B.6 Task G (§6) — **computed at parameters 1 (reproduced); overstated over ℚ[r,t,u]**

* My own per-vertex lift, from the six (resp. eight) generators only, succeeds at parameters 1 for sl_4 ω_2 and D_4 ω_1
  (149 and 1056 non-trivial systems, ≤ 18 and ≤ 140 unknowns), with D² = 0. Matches 20.
* "Back to ℚ[r,t,u]": see §A item 1. With my particular solutions M = r_2t_21t_23u_2 (sl_4) and r_1r_2t_12u_1t_21t_23t_24
  (D_4), against 20's u_2 and u_1t_21. The resulting polynomial complexes have first-order generators M·λρ_p and are not
  the brane. D² = 0 does hold for them (checked exactly).
* **Direct lift over ℚ[r,t,u] with 12's λ** (the write-up did this only for single first-order components): succeeds
  for the whole sl_4 ω_2 (145 systems), D_4 ω_1 (1006) and sl_5 ω_2 dump (1454 systems, ≤ 126 unknowns) branes, D² = 0
  exactly. By Prop. 7.1, §4's vanishing over ℚ[r,t,u] and the H_0 test, these are gauge-equivalent to the stored branes.
  This is what §6's claim should be.
* *Solvability statement:* "exactly" should be "if". Exactness is sufficient for solvability, not necessary. "Both
  hold in every case computed" is true for sl_4 only (§A item 2).

### B.7 The interpretation (§4, §7)

* *"The brane is unique up to gauge; all non-uniqueness of the higher components is gauge":* **follows** for the five
  branes, over ℚ[r,t,u] and over R_L, from Prop. 7.1 together with the computed facts: first-order Hom_K = 1 and mapping
  non-trivially to Hom(Δ, Δ) (the H_0 test), ambiguity 0 for all pairs of order ≥ 2, obstruction 0 off the squares,
  and non-zero path composites on the squares for the scalars. This holds within the class of J(P)-indexed twisted
  complexes in the brane's degrees (§B.2). It does not follow for D_5 ω_1, sl_6 ω_2 or any other case (Task D not run
  there). The status table says so; §4's prose does not.
* *"Over R_pol: (c) holds, (d) holds in the cases computed, because the torsion misses the relevant degrees":* (d)
  holds in the five cases by the R_pol Hom-complex computation. "Because the torsion misses the relevant degrees" is a
  description, not an argument. My direct R_pol lifts are consistent with it.
* *"What a theorem needs" — not complete.* Missing:
  (i) the square condition (each path composite non-zero in the rank-one Hom(Δ_k,Δ_m)), without which the scalars
      (ℚ^×)^{b_1(Hasse)} are free;
  (ii) the class of twisted complexes (J(P)-indexed), or the vanishing for incomparable pairs;
  (iii) for Conjecture 7.2 in its stated generality ("every minuscule"), the localised exactness (06 Cor. 9.4) is
      available only for multiplicity ≤ 2. For multiplicity 3 (D_5 ω_5, sl_6 ω_3 …) one also needs 06's comparison map
      G, and for cyclic stacks the envelope is not a tree cube at all. So "no Δ-torsion is the only genuinely new
      vanishing statement" holds only for multiplicity ≤ 2;
  (iv) that the cup brane's first-order classes are non-zero. Over R_L this is automatic from Hom_K = Hom(Δ,Δ) once the
      envelopes are resolutions and the Ext class is non-zero, but it should be listed, since GLUING §7 lists it as
      open over ℚ[r,t,u].
  Items 1–3 of the list are right as far as they go. Item 4 ("Hom = 0 for non-square pairs of order 2, only for
  strictness") is indeed unnecessary.
* *For ℚ[r,t,u]* the write-up says correctly that no resolution statement is available. The theorem there would need
  the vanishing of the specific Hom-complex groups, plus existence of the lift with λ_min, which is the descent problem
  (§A).

---

## C. Errors, classified

No **fatal** error: no proved statement is false, and no computed number I re-ran differs.

**Repairable (they change what the project may rely on):**

* **R1 (§6, Status "5 whole branes, D² = 0 exactly over R_pol").** The polynomial complexes of §6 are M-rescaled:
  order-n components are multiplied by M^n, where M depends on the particular solutions (20: u_2, u_1t_21, …; mine:
  r_2t_21t_23u_2, r_1r_2t_12u_1t_21t_23t_24). They are not the stored branes, and over ℚ[r,t,u] they are not isomorphic
  to them. "This is a conjugation" is true only over R_L. *Repair:* say "rebuilt over the Laurent ring". For the
  polynomial ring, run the lift over ℚ[r,t,u] with λ_min: I did, and it succeeds for sl_4 ω_2, D_4 ω_1 and sl_5 ω_2
  (dump), D² = 0 exactly (`R20_lift.py`, logs `lift_A3_w2.log`, `lift_D4_w1.log`, `lift_A4_w2_formal.log`).
  D_4 ω_3, sl_5 canonical, D_5 ω_1 and sl_6 ω_2 were not run.
* **R2 (§6 "Solvability … is exactly …; with parameters 1 both hold in every case computed").** Exactness is a
  sufficient condition for solvability. In 20 it was checked at every relevant state only for sl_4 ω_2; for D_4 ω_1
  and sl_5 ω_2 the envelopes were sampled. I have now done D_4 ω_1 at all classes (exact). *Repair:* "solvable if …".
  Either check exactness at all classes for sl_5 ω_2 (both chain sets) and D_4 ω_3, or state that the successes there
  are verified a posteriori. "The lift is an algorithm that
  succeeds" in general = Conjecture 7.2(a),(b).
* **R3 (§7 "What a theorem needs").** Add (i) the square condition (each path composite non-zero in the rank-one
  Hom(Δ_k,Δ_m)), (ii) the class of twisted complexes (J(P)-indexed, brane degrees), (iii) that beyond multiplicity 2 the
  localised exactness of 06 Cor. 9.4 is itself unproved (and cyclic stacks have no tree cube), so for Conjecture 7.2 as
  stated "the only genuinely new vanishing statement" is false, (iv) non-triviality of the cup brane's classes. And:
  the descent from R_L to ℚ[r,t,u] has no argument (R1).
* **R4 (§3.4 D_5 ω_5 step 0: "What 15 refuted … is therefore a coordinate restriction (N), not the existence of the
  module map").** The module map exists over ℚ[r,t,u] (20) and would lift over R_L *if* S_J is a resolution there (not
  tested). Over ℚ[r,t,u] a module map need not lift, because S_J has torsion homology. No chain map with
  G(∅→∅) = λρ_{p1} is known at this step. 15 found only a consistent strand-monotone system on a 56-source piece, and
  20's lift was stopped. *Repair:* "15's result does not refute the module map. Whether it lifts over ℚ[r,t,u] is
  open."

**Cosmetic:**

* C1 (§7 (e)): "H_0 = L is simple" over R_L → "free of rank one over R_L at each state; simple after base change to a
  field with non-zero parameters".
* C2 (§4): "elsewhere they equal the module Hom of §3.1" is not a confirmation over ℚ[r,t,u]: Hom_K(S_k,S_m) =
  Hom(Δ_k,Δ_m) needs S_m to be a resolution. Harmless. Mod-p dims bound the ℚ dims from above, and first-order
  Hom_K = 1 over ℚ follows from the H_0 test. My exact ℚ runs confirm the values (sl_4 all pairs; sl_5 selected pairs).
* C3 (§5 "over R_pol … the cup brane is not a resolution"): for D_4 ω_1 and sl_5 ω_2 only the module complex was
  computed over ℚ[r,t,u], which there is not quasi-isomorphic to the brane. The statement rests on sl_4 ω_2.
* C4 (Status table, §1.4(2)): "every word with a repeated colour" means the 46 words tested.
* C5 (§3.4): "bare ρ_p is never a module map" is false in general (sl_4 ω_2 S_5→S_4, λ = 1). "λ_min is the least
  monomial" is proved there only among the divisors of λ (single divisions suffice, since the admissible set is an
  up-set). I showed it in the full monomial order at 10 steps. The "greedy descent" caveat concerns only the per-vertex
  up-sets.
* C6 (Prop. 7.1, §4 "unique up to gauge"): state the class of twisted complexes (J(P)-indexed, brane degrees). Note
  that in sl_4 ω_2 the higher components are literally unique (empty gauge spaces).
* C7 (§1.1): "the second free coordinate equals q/2" is basis-dependent.
* C8 (§6): "solvability … is exactly" → "if" (see R2).

---

## D. What I tested independently, and the outcome

Own code: `R20_lib.py` (degree lattice, piece enumerator, coordinates, e(s)C over Pol(s), Singular scripts, state
classes), `R20_counter.py`, `R20_env.py`, `R20_hom.py`, `R20_lift.py`, `R20_first.py`, `R20_lambda.py`,
`R20_braidcheck.py`, `R20_classes.py`, `R20_rerun.sh`. From the project I used only klrw (the algebra), `cupbrane.make_algebra`, and 15_load (stored
envelopes and components). Logs in `checks/R20_logs/`. All runs went through `R20_guard.py` (timeout, 10–12 GB cap);
peak use was 10.2 GB (the D_4 envelope run, stopped by the guard after its last summary line).

| claim | my test | outcome |
|---|---|---|
| Lemma 1.1 hypotheses | rank of parameter degrees; Smith form of G/Λ (sl_4) | rank 10 = #params; G/Λ = ℤ² ⊕ (ℤ/2)⁴ — divisibility needed, as stated |
| §1.4(1) counterexample | S_1 built by hand; linear algebra in the multidegree of z; Singular H_1 and Ann | **identical**: (3,4)/rank 3/H_1 = 1; Laurent (11,19,9,1)/H = 0; Ann = (u_2, t_23x_22 + t_32x_31, t_12x_11 + t_21x_22) |
| §1.2–1.3 sl_4 envelopes | 6 envelopes × 54 classes, params 1 and ℚ[r,t,u], Euler-characteristic control | params 1 exact everywhere; R_pol non-exact at 12, 8, 5, 5, 5, 4 classes — **identical** |
| §1.3 D_4 ω_1 envelopes | all 8 envelopes × **all** 324 classes, params 1 (20: 30 sampled) | exact everywhere; Euler checks pass |
| 20's own scripts (scratch copy) | 20_counterexample, 20_lift, 20_homcplx, 20_modmaps (sl_4); 20_stacks (3 D_4 words); 20_modcomplex (D_4, all classes) | identical to 20's logs |
| simplicity of L | class of the H_0 state under ψ² = 1 swaps | 2, 2, 5 states = the linear extensions (sl_4 ω_2, D_4 ω_1, sl_5 ω_2) |
| §5 sl_4 whole brane | all orders, 54 classes | params 1 exact in degrees ≥ 1, H_0 one-dimensional at W 2 1 3 2 W only; R_pol non-exact at 11 classes, degrees 1–4 — **identical** |
| §2, §3.1–3.3 sl_4 | placement; Hom in brane degree, all 30 pairs, both settings; generators; minimality; composites | **identical** |
| §4 sl_4 | Hom-complex groups, exact over ℚ, 14 pairs, both settings | **identical**; gauge spaces of order ≥ 2 empty |
| §4 sl_5 (dump) | 4→0, 7→4, 9→6, 9→7, 7→0, 9→4, 8→5, exact over ℚ | **identical** to 20's mod-p values and dimensions |
| §3.4 records | sl_5 s0, s1; D_5 ω_1 s0 (own Hom code, own braid enumerator) | **identical**; λ/t_32 at D_5 ω_1 s0 |
| §3.4 λ_min | ideal of admissible normalisations over all of ℚ[r,t,u] (Singular), 10 steps | principal = (λ_min) everywhere, one constraining vertex — **stronger than claimed** |
| §6 lift, params 1 | own lift, sl_4 ω_2, D_4 ω_1 | succeeds, D² = 0; R_pol rescaling M depends on choices — **R1** |
| §6 lift over ℚ[r,t,u] | own lift with 12's λ, whole branes | **succeeds** for sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (dump), D² = 0 exactly |
| own braid enumerator | vs klrw `braids_by_states`, 180 random pairs | equal |

---

## E. Recommendations (for the strategy change)

1. Treat the module-level description as a statement **over the Laurent ring**. There the evidence is solid in the
   five cases, and a proof needs exactly: one-stack exactness (no Δ-torsion beyond 06 Cor. 9.4); flat induction; rank-one
   Hom at adjacent pairs and at squares, with non-zero path composites; the J(P)-indexed class. Prop. 7.1 then gives
   uniqueness with no further computation.
2. Keep the descent to ℚ[r,t,u] as a **separate problem**. The data say:
   * λ_min is the generator of a principal monomial ideal, decided at one one-element vertex (`R20_lambda.py`);
   * the per-vertex lift with λ_min works directly over ℚ[r,t,u] in the three cases tried (`R20_lift.py`).
   No argument explains either. In particular the §6 rescaling is not a descent.
3. Correct §6 and the Status table as in R1/R2 before the master documents quote "5 whole branes rebuilt over
   ℚ[r,t,u]". Also correct the D_5 ω_5 step-0 sentence (R4).
