# R35 — Referee report on 35_complement_types.md

## RESUME NOTES (keep current; referee may be interrupted)

- Started 2026-12-03 09:23 PST.
- **Running (mine):** battery `R35_parts/run_D5c.sh` started 10:00:07 under `caffeinate -i` (pid of sh 71519): the author's
  scripts, unchanged, through symlinks in `R35_parts/mirror/checks/` whose `35_data/` is my own (a copy of
  `decomp_D5_w5.json`; outputs land there, nothing of the author's is overwritten), each through `35_blind.py` with the
  author's prediction file (SHA-256 8819c9f0…dc61, checked unchanged at 09:47) under the watchdog; order: arrows (P35.4),
  arrowrule, lead (P35.5), cycles C, cycles W150 (P35.6). Logs `checks/R35_logs/{arrows,arrowrule,lead,cycles}_D5_w5*.log`;
  `R35_logs/battery_D5_w5c.done` when finished. If interrupted: rerun only the missing steps (lines of run_D5c.sh).
- Scratch: `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R35_parts/`.
- Own files: this report, `checks/R35_*.py`, `checks/R35_logs/`, `checks/R35_data/`.
- Status of tasks: A (proofs) not started; B (recomputation) not started; C (blind test) not started; D (D_6 cover) not started; E (blind status) not started.

(Sections below are filled as work proceeds.)
