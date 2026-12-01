"""
31 -- products of all 2-paths of arrows of the basic algebra B (Laurent ring), for the cases whose stored product data
(scratchpad koszul4_parts, written by 26_koszul4.py) do not exist: a thin wrapper around 26_koszul4.py (read-only import)
that redirects its part files to front 31's own directory.  Method, arrows and idempotents are exactly 26_koszul4's (first
klrw basis element in degree 1 + o_T - o_U with a non-zero sandwich; divided-power / complement idempotents).

    sage -python 31_prod.py CASE --part k M          (k = 0..M-1; part 0 stores arrows, idempotents, degrees)

Output: SCRATCH/31_parts/CASE_part_k_of_M.pkl (same format as 26_koszul4's part files).
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
K4 = importlib.import_module("26_koszul4")
K4.PARTDIR = os.path.join(SCRATCH, "31_parts")

if __name__ == "__main__":
    assert "--assemble" not in sys.argv, "31_prod.py computes parts only (26_koszul4 --assemble writes into 26_data)"
    K4.main()
