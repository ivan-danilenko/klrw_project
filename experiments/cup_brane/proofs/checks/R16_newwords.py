"""
R16 -- enumerate one-twin stack words (N = 1, two linkers, a free linker) of minuscule cases, every left and right
stack word of every adjacent step (12_lib default chains) and also every prefix w_{<=j} of these words ending in a
slot with N_j = 1 (the words met inside the recursion), and drop the words the author used (any digit string in
16_logs/*.log and 16_data).  Classifies interlacing.

    sage -python R16_newwords.py TYPE RANK NODE MAXLEN > list
"""
import os, sys, re, glob, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WD = importlib.import_module("14_words")
from degree_model import edges as dynkin_edges  # noqa


def author_words():
    out = set()
    for f in glob.glob(os.path.join(HERE, "16_logs", "*.log")) + glob.glob(os.path.join(HERE, "16_logs", "*", "*.log")):
        out |= set(re.findall(r"\b\d{4,}\b", open(f, errors="ignore").read()))
    return out


def one_twin(word, E):
    m = len(word)
    c = word[-1]
    same = [i + 1 for i in range(m - 1) if word[i] == c]
    if len(same) != 1:
        return None
    a = same[0]
    adj = lambda x, y: frozenset((x, y)) in E
    lk = [y for y in range(a + 1, m) if adj(word[y - 1], c)]
    if len(lk) != 2:
        return None
    free = [y for y in lk if not any(word[i] == word[y - 1] for i in range(y - 1))]
    if not free:
        return None
    return a, lk, free


def interlacings(word):
    """pairs of consecutive same-colour slots that interlace"""
    m = len(word)
    pairs = []
    for y in range(1, m + 1):
        for b in range(y + 1, m + 1):
            if word[b - 1] == word[y - 1]:
                pairs.append((y, b))
                break
    out = []
    for p in pairs:
        for q in pairs:
            if p[0] < q[0] < p[1] < q[1]:
                out.append((p, q))
    return pairs, out


if __name__ == "__main__":
    t, rank, node, maxlen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    E = dynkin_edges([t, rank])
    used = author_words()
    P, steps = WD.step_words(t, rank, node)
    seen = set()
    for r in steps:
        for wd, red in ((r["rword"], r["kR"]), (r["lword"], r["kL"])):
            for j in range(1, len(wd) + 1):
                pre = wd[:j]
                word = [int(ch) for ch in pre]
                if (pre, red) in seen or len(word) > maxlen:
                    continue
                seen.add((pre, red))
                ot = one_twin(word, E)
                if ot is None:
                    continue
                pairs, il = interlacings(word)
                tag = "used" if pre in used else "new"
                print("%s %d %d %s   # %s a=%d linkers=%s free=%s pairs=%s interlaced=%s full=%s" % (
                    t, rank, red, pre, tag, ot[0], ot[1], ot[2], pairs, il, pre == wd))
