"""
R13 referee: the own implementation R13_rec.Rec (13 §6 from the text, + the filter s not in K of B1) on a piece of
08 (the sources of a stored piece file), with the tree formula for cycle-free prefixes (13 Def. 2.6 allows it),
optionally with extra homotopy terms added at the last step (to test a solved correction).

    sage -python R13_piece.py PIECEFILE [extra=e6] [opt=val ...]

extra=e6 : the l1-minimal correction solved by 13 for E6w1_15__7-11-12-14-15 (13 §4.4 (2),
           13_logs/solve_E6w1_15__7-11-12-14-15_near1.log, lines 13-18), copied verbatim.
"""
import sys, os, importlib, json, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
RR = importlib.import_module("R13_rec")
L6 = importlib.import_module("06_lib")
from formula import Stack                    # noqa: E402
from cyclefree import find_cycle             # noqa: E402
from fast import braid_for                   # noqa: E402

E6_EXTRA = [  # (source, sign) ; sigma (2 7)(3 11)(4 12)(6 14)(10 15); coefficient sign * (x_5_2 - x_5_3) * mono
    ((1, 7, 11, 12, 14, 15), -1), ((5, 7, 11, 12, 14, 15), +1), ((7, 8, 11, 12, 14, 15), +1),
    ((7, 9, 11, 12, 14, 15), +1), ((7, 11, 12, 13, 14, 15), -1), ((7, 11, 12, 14, 15), -1)]


class PieceRec(RR.Rec):
    def __init__(self, ct, red, word):
        super().__init__(ct, red, word)
        self._cyc = {}
        self.extra_h = defaultdict(dict)

    def is_cyclic(self, k):
        if k not in self._cyc:
            self._cyc[k] = find_cycle(Stack(self.ct, self.word[:k]), max_pairs=4) is not None
        return self._cyc[k]

    def D(self, k, I):
        I = frozenset(I)
        if k >= 1 and not self.is_cyclic(k):
            key = ("tree", k, I)
            if key not in self._D:
                out = defaultdict(lambda: self.zero)
                for term in self.stack.terms_from(I):
                    J, sigma, mono, sign = term
                    if any(sigma[s - 1] != s for s in range(k + 1, self.m + 1)):
                        continue
                    (j,) = [s for s in I if s not in J and sigma[s - 1] == s]
                    if j > k:
                        continue
                    out[J] += L6.tree_element(self.S.cube, self.stack, I, term, self.S._mono)
                self._D[key] = {J: v for J, v in out.items() if not v.is_zero()}
            return self._D[key]
        return super().D(k, I)

    def h(self, k, I):
        I = frozenset(I)
        row = dict(super().h(k, I))
        for J, v in self.extra_h.get((k, I), {}).items():
            row[J] = row.get(J, self.zero) + v
        return row


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    for kk, vv in opts.items():
        if kk in RR.OPT:
            RR.OPT[kk] = vv if kk in ("kissmode", "koszulH", "kissorder") else int(vv)
    path = pos[0]
    if path == "tops":            # R13_piece.py tops TYPE RANK RED WORD "I0;I1;..."
        ct = [pos[1], int(pos[2])]; red = int(pos[3]); word = tuple(int(ch) for ch in pos[4])
        tops = [frozenset(int(x) for x in t.split(",")) for t in pos[5].split(";")]
        t0 = time.time()
        R = PieceRec(ct, red, word)
        m = R.m
        print("== R13_piece tops %s%d red %d %s %s OPT %s" % (ct[0], ct[1], red, pos[4], [sorted(t) for t in tops], RR.OPT), flush=True)
        for I in tops:
            row = R.D(m, I)
            print("   source %s: %d components; non-divisible so far %s  [%.0fs]" % (sorted(I), len(row),
                  {k: len(v) for k, v in R.nondiv.items() if v}, time.time() - t0), flush=True)
        for k, v in R.nondiv.items():
            for I, K in v[:12]:
                print("     step %d: %s -> %s" % (k, I, K), flush=True)
        print("   stats:", dict(R.stats), flush=True)
        print("RESULT tops: nondiv %s  [%.0fs]" % ({k: len(v) for k, v in R.nondiv.items() if v}, time.time() - t0), flush=True)
        return
    data = json.load(open(path))
    ct, red, word = list(data["cartan_type"]), data["red"], tuple(data["word"])
    t0 = time.time()
    R = PieceRec(ct, red, word)
    m = R.m
    verts = [frozenset(v) for v in data["vertices"]]
    srcs = [I for I in verts if m in I]
    print("== R13_piece %s (%d vertices, %d sources) OPT %s extra %s" % (os.path.basename(path), len(verts), len(srcs),
          RR.OPT, opts.get("extra")), flush=True)
    if opts.get("extra") == "e6":
        sigma = list(range(1, m + 1))
        for a, b in ((2, 7), (3, 11), (4, 12), (6, 14), (10, 15)):
            sigma[a - 1], sigma[b - 1] = b, a
        mono = R.S.D("t_4_3") * R.S.D("t_4_2") * R.S.D("t_3_4") * R.S.D("t_2_4") * R.S.D("r_5") * R.S.D("r_3") \
            * R.S.D("r_2") * R.S.D("t_4_5") ** 2 * R.S.D("r_4") ** 4
        for src, sg in E6_EXTRA:
            I = frozenset(src)
            J = frozenset(sigma[x - 1] for x in I)
            _, _, braid = braid_for(R.S.cube, I, J, tuple(sigma))
            R.extra_h[(m, I)][J] = R.S.KLRW.term(braid, sg * (R.S.D("x_5_2") - R.S.D("x_5_3")) * mono)
    for I in sorted(srcs, key=lambda I: (-len(I), sorted(I))):
        R.D(m, I)
    nd = {k: v for k, v in R.nondiv.items() if v}
    print("   non-divisible by step: %s  [%.0fs]" % ({k: len(v) for k, v in nd.items()}, time.time() - t0), flush=True)
    for k, v in nd.items():
        for I, K in v[:12]:
            print("     step %d: %s -> %s" % (k, I, K), flush=True)
    bad = RR.check_d2(R, verts)
    print("   d^2 != 0 at %d of %d piece vertices  [%.0fs]" % (len(bad), len(verts), time.time() - t0), flush=True)
    ref = RR.load_json(R, path)
    nc, ndf = 0, 0
    for I in srcs:
        mine = R.D(m, I)
        for K in set(mine) | set(ref[I]):
            if m in K:
                continue
            nc += 1
            if not (mine.get(K, R.zero) - ref[I].get(K, R.zero)).is_zero():
                ndf += 1
    print("   components out of the sources, moving the last slot: %d, different from the stored N_T^mon: %d (kernel dim %s)"
          % (nc, ndf, data.get("kernel_dim")), flush=True)
    print("   stats:", dict(R.stats), flush=True)
    print("RESULT %s extra=%s: nondiv %s, d2-bad %d  [%.0fs]" % (os.path.basename(path), opts.get("extra"),
          {k: len(v) for k, v in nd.items()} or 0, len(bad), time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
