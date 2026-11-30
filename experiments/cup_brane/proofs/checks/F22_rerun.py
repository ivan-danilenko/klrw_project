"""
F22 (fixer of R22) -- run the pipeline 22_brane.py (the CURRENT file, unchanged by this wrapper) with every output
(summary, brane file) redirected to proofs/checks/F22_data/rerun/22_data/ (the module global HERE of 22_brane is pointed
at F22_data/rerun), so that no file in 22_data/ is touched.  Same idea as the referee's R22_rerun.py.

    sage -python F22_rerun.py TYPE RANK NODE [22_brane options]      (run from proofs/checks)
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
OUT = os.path.join(HERE, "F22_data", "rerun")
os.makedirs(os.path.join(OUT, "22_data"), exist_ok=True)
BR.HERE = OUT
if __name__ == "__main__":
    try:
        BR.run(sys.argv[1:])
    except BR.PipelineError:
        sys.exit(2)
