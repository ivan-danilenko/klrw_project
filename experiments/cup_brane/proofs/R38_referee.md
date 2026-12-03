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
- 15:40: own library `checks/R38_lib.py` written (cosets by contingency matrices and, independently, by a tree DP
  `LowDelta`; numeric polynomial representation, exact over Q and mod p = 2^61−1). Self-tests pass
  (`R38_logs/selftest_*.log`); klrw validation trial 20/20 (`validate_A3_w2_try.log`). (HI) re-scanned with own code:
  holds at all whole classes of all twelve cases, first and last listed states (`R38_logs/hi_scan_*`; counts equal
  38's). First run of the scan had a bug in my involution test (moved to `R38_logs/superseded/`).
- Running: `run_hi.sh` (last job `A7_w4 --which last`). Next: `R38_ops.py` (Lemma 38.1, Thm 38.2, Prop. 38.7, Id rank,
  37's N), `R38_hi_walk.py` (search in sl_9 ω_4, D_7, sl_10 ω_5, E_7), klrw element checks (Φ_D, Lemma 38.10).

