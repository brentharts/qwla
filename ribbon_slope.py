#!/usr/bin/env python3
"""
The slope of the ribbon word, exactly: alpha = 2 - 2 sqrt6 / 3.  (ROADMAP Stage 10i.)

Stage 10h found the turn sequence of every ribbon to be a Sturmian word of one slope, 0.3670071 +- 6e-7, and guessed
2 - 2 sqrt6 / 3. This script derives it from the two-level rule of Stage 10f.

A chain that crosses a supertile of level k spells a word from the link that enters it to the link that leaves it,
the THROUGH-WORD. Measured on every chain of the level-L network:

 1  the through-word of a level-k supertile depends only on its label (two words at the forking labels, Theta at even
    and Gamma at odd levels, with the same numbers of turns and letters);
 2  at every level k >= 2 the labels fall into two classes by their through-word's (turns, letters): the Gamma class
    and the rest;
 3  the through-word of a level-(k+2) supertile is a concatenation of through-words of level k, and in terms of the
    two classes the concatenation is the same at every level, one rule for each parity:

        even k:  Gamma(k+2) = 2 Gamma(k) + 5 other(k),   other(k+2) = 3 Gamma(k) + 8 other(k)     M_even = [[2, 3], [5, 8]]
        odd k:   Gamma(k+2) = 3 Gamma(k) + 5 other(k),   other(k+2) = 4 Gamma(k) + 7 other(k)     M_odd  = [[3, 4], [5, 7]]

    (level 2: Gamma = ys (1 turn, 2 letters), other = xss or yss (1, 3); level 3: Gamma = ysxssxss or ysxssyss (3, 8),
    other = ysxssxssyss (4, 11); so Gamma(4) has 2 x 2 + 5 x 3 = 19 letters and other(4) 30, Gamma(5) 79, other(5) 109.)

Both matrices have trace 10 and determinant 1, so the eigenvalues are 5 +- 2 sqrt6 at both parities: this is the growth
of the chains over two levels. The Perron vector gives the ratio other : Gamma of blocks along any infinite chain,
(3 + 2 sqrt6) : 3 at even levels and (1 + sqrt6) : 2 at odd levels, and with the turns and letters per block above,

        alpha  =  (g + n) / (2 g + 3 n)  =  (3 g + 4 n) / (8 g + 11 n)  =  2 - 2 sqrt6 / 3   at both parities,

the root of 3 alpha^2 - 12 alpha + 4 = 0, inside the window of Stage 10h. Every step is checked on the patch; the
algebra is exact in Q(sqrt6) (fractions, no floating point).

Usage: python3 ribbon_slope.py [--level 7] [--tests]        (level 7: about 90 s and 1.1 GB; level 6: 10 s)
Writes ribbon_slope.json.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
from scipy.spatial import cKDTree

sys.setrecursionlimit(1_000_000)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recognisability_radius as RR  # noqa: E402
import ribbon_network as RN  # noqa: E402

SH = dict(Gamma="G", Delta="D", Pi="P", Sigma="S", Lambda="L", Xi="X", Psi="Y", Phi="F", Theta="T")


# ------------------------------------------------------------------------------------------- Q(sqrt6), exactly
class Q6:
    """a + b sqrt6 with rational a, b."""
    def __init__(self, a, b=0):
        self.a, self.b = Fraction(a), Fraction(b)
    def __add__(s, o): o = o if isinstance(o, Q6) else Q6(o); return Q6(s.a + o.a, s.b + o.b)
    def __sub__(s, o): o = o if isinstance(o, Q6) else Q6(o); return Q6(s.a - o.a, s.b - o.b)
    def __mul__(s, o): o = o if isinstance(o, Q6) else Q6(o); return Q6(s.a * o.a + 6 * s.b * o.b, s.a * o.b + s.b * o.a)
    __radd__, __rmul__ = __add__, __mul__
    def inv(s): d = s.a * s.a - 6 * s.b * s.b; return Q6(s.a / d, -s.b / d)
    def __truediv__(s, o): o = o if isinstance(o, Q6) else Q6(o); return s * o.inv()
    def __eq__(s, o): o = o if isinstance(o, Q6) else Q6(o); return s.a == o.a and s.b == o.b
    def __float__(s): return float(s.a) + float(s.b) * 6 ** 0.5
    def __repr__(s): return "%s + %s sqrt6" % (s.a, s.b)


# ------------------------------------------------------------------------------------------- the patch
def through_words(level, links=None):
    """(Mystics, chains, through-words by level and label, chain words longest first) of the network of the given links."""
    links = links or RN.LINKS
    levels, leaves = RR.build(level)
    G = [i for i, (T, lab, b) in enumerate(leaves) if lab == "Gamma1"]
    P = np.array([leaves[i][0][:, 2] for i in G]); L = np.array([leaves[i][0][:, :2] for i in G])
    anc = {1: np.array([levels[0][leaves[i][2]][2] for i in G])}
    for k in range(2, level + 1):
        anc[k] = np.array([levels[k - 1][a][2] for a in anc[k - 1]])
    lab = {k: [SH[levels[k][a][1]] for a in anc[k]] for k in anc}
    tree = cKDTree(P)
    succ, pred = defaultdict(dict), {}
    for u in range(len(P)):
        for kk, (p, M) in links.items():
            for v in tree.query_ball_point(P[u] + L[u] @ p, 1e-3):
                if np.abs(L[u] @ M - L[v]).max() < 1e-6:
                    succ[u][kk[0]] = v; pred[v] = (u, kk[0])
    n = len(P)
    paths = []

    def dfs(u, path, word):
        if u not in succ:
            paths.append((np.array(path), word)); return
        for kk, v in succ[u].items():
            dfs(v, path + [v], word + kk)
    for r in [u for u in range(n) if u not in pred and u in succ]:
        dfs(r, [r], "")

    def segments(a):
        cuts = np.flatnonzero(np.diff(a) != 0) + 1
        b = np.concatenate([[0], cuts, [len(a)]])
        return list(zip(b[:-1], b[1:]))
    tw = {k: defaultdict(Counter) for k in range(1, level)}      # level -> label -> Counter(through-word)
    for path, word in paths:
        for k in range(1, level):
            A = anc[k][path]
            for i, j in segments(A):
                if i > 0 and j < len(path):                          # entered by a link and left by a link
                    tw[k][lab[k][path[i]]][word[i:j]] += 1           # inside links and the leaving link
    return n, len(paths), tw, sorted((w for p, w in paths), key=len, reverse=True)


def counts(w):
    return (sum(c != "s" for c in w), len(w))                        # (turns, letters)


def parse(w, parts):
    """Number of ways to write w as a concatenation of the words in `parts`, and one decomposition (as a Counter)."""
    n = len(w); ways = [0] * (n + 1); back = [None] * (n + 1); ways[0] = 1
    for i in range(n):
        if ways[i]:
            for p in parts:
                if w.startswith(p, i):
                    ways[i + len(p)] += ways[i]; back[i + len(p)] = (i, p)
    dec = Counter(); i = n
    while i > 0 and back[i]:
        j, p = back[i]; dec[p] += 1; i = j
    return ways[n], dec


def main():
    level = int(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 7
    n, npaths, tw, _ = through_words(level)
    out = dict(level=level, mystics=n, chains=npaths, levels={})
    print("level %d: %d Mystics, %d root-to-end chains" % (level, n, npaths))
    classes = {}
    for k in range(2, level):
        rec = {}
        for L_, cnt in sorted(tw[k].items()):
            words = sorted(cnt)
            cs = {counts(w) for w in words}
            rec[L_] = dict(words=words, occurrences=sum(cnt.values()), turns_letters=sorted(cs))
        cls = {L_: rec[L_]["turns_letters"][0] for L_ in rec}
        classes[k] = cls
        out["levels"][str(k)] = rec
        print("  level %d through-words: " % k + "; ".join("%s: %s (%d)" % (L_, "|".join(w if len(w) <= 12 else w[:9] + ".." for w in rec[L_]["words"]), rec[L_]["occurrences"]) for L_ in rec))
        print("    (turns, letters) by label: %s" % cls)
    # the decomposition two levels up
    out["decomposition"] = {}
    for k in range(2, level - 2):
        parts = sorted({w for L_ in tw[k] for w in tw[k][L_]})
        bycount = {}
        for L_ in tw[k + 2]:
            for w in tw[k + 2][L_]:
                ways, dec = parse(w, parts)
                g = sum(v for p, v in dec.items() if counts(p) == classes[k]["G"])
                o = sum(dec.values()) - g
                bycount.setdefault(L_, set()).add((ways, g, o))
        out["decomposition"]["%d->%d" % (k, k + 2)] = {L_: sorted(v) for L_, v in bycount.items()}
        print("  level %d words as concatenations of level %d words, (parses, Gamma blocks, other blocks): %s" % (k + 2, k, {L_: sorted(v) for L_, v in bycount.items()}))
    # the exact slope
    lam = Q6(5, 2)                                        # 5 + 2 sqrt6
    out["parity"] = {}
    alphas = []
    for name, M, (tg, lg), (to, lo_) in (("even", [[2, 3], [5, 8]], (1, 2), (1, 3)), ("odd", [[3, 4], [5, 7]], (3, 8), (4, 11))):
        r = (lam - M[0][0]) / M[0][1]                     # other : Gamma from (M00 - lam) g + M01 n = 0
        alpha = (tg + to * r) / (lg + lo_ * r)
        alphas.append(alpha)
        out["parity"][name] = dict(matrix=M, trace=M[0][0] + M[1][1], det=M[0][0] * M[1][1] - M[0][1] * M[1][0], other_per_gamma=repr(r), alpha=repr(alpha))
        print("  %s levels: matrix %s, trace %d, det %d; Perron eigenvalue 5 + 2 sqrt6 = %.6f; other : Gamma = %s = %.6f; alpha = (%d g + %d n) / (%d g + %d n) = %s" % (
            name, M, out["parity"][name]["trace"], out["parity"][name]["det"], float(lam), r, float(r), tg, to, lg, lo_, alpha))
    alpha = alphas[0]
    out["alpha"] = repr(alpha); out["alpha_float"] = float(alpha)
    print("  alpha = %s = %.10f;  3 alpha^2 - 12 alpha + 4 = %s" % (alpha, float(alpha), 3 * alpha * alpha - 12 * alpha + 4))
    rd = json.load(open(os.path.join(HERE, "ribbon_diffraction.json"))) if os.path.exists(os.path.join(HERE, "ribbon_diffraction.json")) else None
    if rd:
        lo, hi = rd["alpha_window"]; out["stage_10h_window"] = [lo, hi]; out["inside_window"] = bool(lo <= float(alpha) <= hi)
        print("  Stage 10h window (level %d): [%.8f, %.8f]; alpha inside: %s" % (rd["level"], lo, hi, out["inside_window"]))
    json.dump(out, open(os.path.join(HERE, "ribbon_slope.json"), "w"), indent=1)
    if "--tests" in sys.argv:
        for k in range(2, level):
            for L_, rec in out["levels"][str(k)].items():
                assert len(rec["turns_letters"]) == 1, (k, L_)                      # one (turns, letters) per label
                assert len(rec["words"]) <= 2 and (len(rec["words"]) == 1 or L_ in ("T", "G")), (k, L_)
            assert len(set(classes[k].values())) == (2 if "G" in classes[k] else 1)  # two classes, Gamma and the rest
        for key, dec in out["decomposition"].items():
            k = int(key.split("->")[0]); gexp, oexp = ((2, 5), (3, 8)) if k % 2 == 0 else ((3, 5), (4, 7))
            for L_, v in dec.items():
                assert all(ways >= 1 for ways, g, o in v), (key, L_)                # every word is a concatenation
                assert {(g, o) for ways, g, o in v} == {gexp if L_ == "G" else oexp}, (key, L_, v)
        assert all(a == Q6(2, Fraction(-2, 3)) for a in alphas) and 3 * alpha * alpha - 12 * alpha + 4 == Q6(0)
        assert lam * lam == 10 * lam - 1                                                  # 5 + 2 sqrt6 is a root of x^2 - 10 x + 1
        assert not rd or out["inside_window"]
        print("ribbon_slope: tests passed (one through-word count per label; two classes; the 2-5 / 3-8 rule at even and the 3-5 / 4-7 rule at odd levels; alpha = 2 - 2 sqrt6 / 3 exactly, inside the measured window)")


if __name__ == "__main__":
    main()
