"""
R39 -- rerun of 39's OWN stage-1 scripts (39_idem.py, 39_arrows.py, 39_rel.py), unchanged, with their output redirected
to my scratch folder (so that nothing of 39 is overwritten): this is a reproduction of 39's claim with 39's code, not an
independent check (the comparison with the stored relations is then made by my own R39_stage1.py).

    sage -python R39_rerun39.py MODULE ARGS...      (MODULE = 39_idem | 39_arrows | 39_rel)
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCR = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R39_parts"
X = importlib.import_module("39_lib")
X.DATA = os.path.join(SCR, "rerun39_data")
X.PARTS = os.path.join(SCR, "rerun39_parts")
os.makedirs(X.DATA, exist_ok=True)
os.makedirs(X.PARTS, exist_ok=True)
mod = importlib.import_module(sys.argv[1])
sys.argv = [mod.__file__] + sys.argv[2:]
print("R39 rerun of %s with DATA -> %s, PARTS -> %s; argv %s" % (mod.__file__, X.DATA, X.PARTS, sys.argv[1:]),
      flush=True)
mod.main()
