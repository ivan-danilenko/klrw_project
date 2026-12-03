# R38 — referee report on 38_proofs_of_rules.md

## RESUME NOTES

### CURRENT STATE
- 2026-12-03: report created; read 38 (all), README, CONVENTIONS, STATUS rows 26/30/32/35/37/38, 26 §1.1–1.2,
  32 §§1–4 + REVISION NOTES, R32 §§0–4, 35 §§1–2, 5, 37 REVISION NOTES + §§1–2, `26_koszul.py` (arrow choice),
  `R32_lib.py`, `38_lib.py`, `38_hm_scan.py`, the last lines of every `38_logs/*.log`.
- First pass of the proofs done (preliminary verdicts, to be written into §1 below): Lemmas 38.0, 38.1, 38.A, 38.5,
  38.6, Thms 38.2, 38.4 (under (HI)), Prop. 38.7, Cor. 38.7′, Prop. 38.8 correct (small missing lines); Prop. 38.9(c)
  has an unstated hypothesis (adjacent summands whole); Cor. 38.11(a) has a gap (closed by me); the claim "(H3) can be
  dropped from 35 Thm 35.2" is too strong for the closed formula of `λ_V`.
- Next: own library `checks/R38_lib.py` (own coset code by tree DP, own numeric polynomial representation), then the
  computations of task C. No jobs running.

