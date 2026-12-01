#!/usr/bin/env python3
"""
29 (after R29, Part A) -- rerun R29's quantum-side check `R29_qimage.py` (the referee's script, NOT modified) against the
finished D_6 omega_6 terms file, so that its comparison "quantum-side Ext polynomial = terms file" covers the levels
h <= 16 instead of h <= 10.  The only change is the output path of its JSON summary: R29's own data file
`R29_data/qimage_*.json` must not be overwritten, so the summary goes to `29_data/R29qimage_rerun_*.json`.  Everything else
(arguments, computation, log lines) is R29_qimage.py verbatim (read from disk and executed with its own __file__).

    python3 29_qcheck.py D6_w6 29_data/types_D6_w6.json.gz 1+5+6+5+6 --terms 29_data/terms_D6_w6.json.gz
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(HERE, "R29_qimage.py")
src = open(path).read()
old_dir = 'os.makedirs(os.path.join(HERE, "R29_data"), exist_ok=True)'
old_out = '"R29_data/qimage_%s%s.json"'
assert src.count(old_dir) == 1 and src.count(old_out) == 1, "R29_qimage.py changed; adapt the wrapper"
src = src.replace(old_dir, 'os.makedirs(os.path.join(HERE, "29_data"), exist_ok=True)')
src = src.replace(old_out, '"29_data/R29qimage_rerun_%s%s.json"')
sys.path.insert(0, HERE)
g = {"__name__": "__main__", "__file__": path}
exec(compile(src, path, "exec"), g)
