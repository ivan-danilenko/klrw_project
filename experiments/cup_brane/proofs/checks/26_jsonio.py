"""
26 (after R26b) -- JSON input/output for front 26's data files, so that a fresh checkout works.

The repository keeps every data file above 2 MB gzipped (`26_data/*.json.gz`); some scripts were written when only the
uncompressed local copy existed (e.g. `kosz26_A5_w2.json`, `kosz26_D5_w1.json`, `kosz26p1_A5_w3.json`, which are committed
only as `.json.gz`).

  load(path)          reads `path`; `.gz` decides the format; if `path` does not exist, tries `path + ".gz"` and, for a
                      `.gz` path, the uncompressed `path[:-3]`.
  resolve(path)       the existing file that load(path) would read (raises FileNotFoundError otherwise).
  dump(obj, path)     writes `path` uncompressed if the serialisation is at most 2 MB, else `path + ".gz"` (or `path` if it
                      already ends in `.gz`); returns the path written.

Pure python3; no sage needed.
"""
import gzip
import json
import os

LIMIT = 2 * 10 ** 6


def resolve(path):
    cands = [path]
    if path.endswith(".gz"):
        cands.append(path[:-3])
    else:
        cands.append(path + ".gz")
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of %s exists" % ", ".join(cands))


def load(path):
    p = resolve(path)
    if p.endswith(".gz"):
        with gzip.open(p, "rt") as fh:
            return json.load(fh)
    with open(p) as fh:
        return json.load(fh)


def dump(obj, path, limit=LIMIT):
    s = json.dumps(obj)
    if path.endswith(".gz") or len(s) > limit:
        out = path if path.endswith(".gz") else path + ".gz"
        with gzip.open(out, "wt") as fh:
            fh.write(s)
        return out
    with open(path, "w") as fh:
        fh.write(s)
    return path


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        d = load(p)
        print(resolve(p), type(d).__name__, len(d))
