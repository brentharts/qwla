#!/usr/bin/env python3
"""
The two turns of a ribbon, and the silent strands: the same rotation codes x against y; the silent slope.
(ROADMAP Stage 10j.)

Stage 10i derived the slope of the turn sequence from a two-class count. Here the three letters are kept apart.

ACTIVE RIBBONS, x against y. The through-word of a supertile (Stage 10i) is unique per label but for the forking
labels, and the choice at a forking child is fixed by the class of its parent. With the choice written into the
class, the two-level rule becomes a substitution on three classes:

    even levels, classes Gamma = ys, A = xss (Delta, Phi, Lambda, Sigma, and Theta choosing x), B = yss (Xi, Theta
    choosing y):   Gamma -> 2 Gamma + 3 A + 2 B,   A -> 3 Gamma + 6 A + 2 B,   B -> 3 Gamma + 5 A + 3 B
    odd levels, classes Gx = ysxssxss, Gy = ysxssyss (Gamma choosing x or y), O = ysxssxssyss (the rest):
                   Gx -> 2 Gx + Gy + 5 O,          Gy -> Gx + 2 Gy + 5 O,          O -> 2 Gx + 2 Gy + 7 O

Both matrices have eigenvalues 5 + 2 sqrt6, 1, 5 - 2 sqrt6 and Perron vectors in Q(sqrt6): (Gamma, A, B) =
((3 - sqrt6)/2, 1/2, (sqrt6 - 2)/2) and (Gx, Gy, O) = (alpha/2, alpha/2, 1 - alpha), so the frequencies of x and y
are both alpha/2 = 1 - sqrt6/3 exactly. And the word is the coding of the SAME rotation by three intervals: with the
slope alpha and the phase rho of Stage 10h, the letter at n is s, x or y according as {n alpha + rho} lies in
[0, 1 - alpha), [1 - alpha, 1 - alpha/2) or [1 - alpha/2, 1); checked on the level-8 word (one exception, the cut
block at the chain's end). The complexity 2k + 3 of Stage 10h is that of a rotation coded by intervals whose
endpoints lie in two orbits (0 and 1 - alpha/2).

THE WORD AS A RECORD. Read backwards with the two turns exchanged, which is what walking the chain the other way
does to its letters, the word stays in the language of the network (99.8% of its 20-letter factors occur forward);
reversed without the exchange, or exchanged without reversal, it leaves the language within 9 letters. So the word of
a ribbon records a hand (which turn is called x) and not a direction, as the tiling does (Stage 9p; the book's
chapter on counting on tilings). And a window of any length L holds floor(L alpha) or ceil(L alpha) turns, never a
third value: the variance of the count is at most 1/4 and its entropy at most one bit, the hyperuniformity of the
integers and of the Fibonacci chain, here exact for every ribbon.

SILENT STRANDS. The network of the silent links x, alpha, beta (ribbon_combined.py) has the same structure one
level down: its through-words obey the active rule of the other parity ([[3, 4], [5, 7]] at even levels, [[2, 3],
[5, 8]] at odd), with one x per block, so the x sequence of a silent strand is Sturmian with slope

    gamma = (3 - sqrt6) / 2 = 0.2752551...,

which is also the frequency of Gamma blocks along an active ribbon. The letters alpha against beta are NOT an
interval of that rotation (their phases overlap by about 0.02): the fork of a silent strand is decided by something
the one-dimensional phase does not carry. The three-letter silent word has complexity 2k + 1.

Usage: python3 ribbon_chirality.py [--level 7] [--tests]      (about 4 minutes and 1.1 GB at level 7)
Writes ribbon_chirality.json.
"""
import json
import math
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ribbon_slope as RS  # noqa: E402
import ribbon_combined as RC  # noqa: E402
from ribbon_slope import Q6  # noqa: E402

SILENT = {k: RC.LINKS[k] for k in ("x", "alpha", "beta")}
LAM = Q6(5, 2)
ALPHA = Q6(2, Fraction(-2, 3))
GAMMA = Q6(Fraction(3, 2), Fraction(-1, 2))


def solve_perron(M, lam):
    """Exact null vector of M - lam I for a 3 x 3 integer matrix with lam a simple eigenvalue, normalised to sum 1."""
    A = [[Q6(M[i][j]) - (lam if i == j else Q6(0)) for j in range(3)] for i in range(3)]
    # v3 = 1; solve the first two rows for v1, v2 (Cramer)
    a, b, c = A[0][0], A[0][1], A[0][2]; d, e, f = A[1][0], A[1][1], A[1][2]
    det = a * e - b * d
    v1 = (Q6(0) - c) * e - b * (Q6(0) - f); v2 = a * (Q6(0) - f) - (Q6(0) - c) * d
    v = [v1 / det, v2 / det, Q6(1)]
    assert all(sum((A[i][j] * v[j] for j in range(3)), Q6(0)) == Q6(0) for i in range(3))
    s = v[0] + v[1] + v[2]
    return [x / s for x in v]


def class_word(k, tw):
    """The through-words at level k as classes: even k -> Gamma/A/B, odd k -> Gx/Gy/O."""
    words = {L_: sorted(c) for L_, c in tw[k].items()}
    if k % 2 == 0:
        A, B = words["D"][0], words.get("X", [None])[0]
        cls = {}
        for L_, ws in words.items():
            for w in ws:
                cls[w] = "G" if L_ == "G" else "A" if w == A else "B" if w == B else "?"
    else:
        gx, gy = sorted(words["G"], key=lambda w: w.count("x"), reverse=True)
        cls = {}
        for L_, ws in words.items():
            for w in ws:
                cls[w] = ("Gx" if w == gx else "Gy") if L_ == "G" else "O"
    return cls


def parse_classes(w, parts):
    n = len(w); ways = [0] * (n + 1); back = [None] * (n + 1); ways[0] = 1
    for i in range(n):
        if ways[i]:
            for p in parts:
                if w.startswith(p, i):
                    ways[i + len(p)] += ways[i]; back[i + len(p)] = (i, p)
    seq = []; i = n
    while i > 0 and back[i]:
        j, p = back[i]; seq.append(parts[p]); i = j
    return ways[n], seq[::-1]


def slope_window(t, eps=1e-9):
    N = len(t); c = np.concatenate([[0], np.cumsum(t)]); n = np.arange(N + 1)
    A = np.vstack([np.c_[-n, -np.ones(N + 1)], np.c_[n, np.ones(N + 1)]]); b = np.concatenate([-c, c + 1 - eps])
    lo = linprog([1, 0], A_ub=A, b_ub=b, bounds=[(0, 1), (None, None)], method="highs")
    hi = linprog([-1, 0], A_ub=A, b_ub=b, bounds=[(0, 1), (None, None)], method="highs")
    return (float(lo.x[0]), float(hi.x[0])) if lo.success and hi.success else None


def phases(word, one, slope):
    """Phases {n slope + rho} with rho from the feasible set of the mechanical word (indicator `one`)."""
    t = np.array([c in one for c in word]).astype(int); N = len(t)
    c = np.concatenate([[0], np.cumsum(t)]); n = np.arange(N + 1)
    lo = (c - n * slope).max(); hi = (c + 1 - n * slope).min()
    assert lo < hi, "not a mechanical word of this slope"
    rho = (lo + hi) / 2
    return (np.arange(N) * slope + rho) % 1.0, (lo, hi)


def ranges(word, ph):
    return {ch: [float(ph[[c == ch for c in word]].min()), float(ph[[c == ch for c in word]].max())] for ch in sorted(set(word))}


def main():
    level = int(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 7
    out = dict(level=level)
    # ---------------------------------------------------------------- active, three letters
    n, npaths, tw, WORDS = RS.through_words(level); W = WORDS[0]
    print("active network, level %d: %d Mystics, %d chains, longest %d letters" % (level, n, npaths, len(W)))
    rules = {}
    for k in range(2, level - 2):
        cls_k, cls_k2 = class_word(k, tw), class_word(k + 2, tw)
        assert "?" not in cls_k.values() and "?" not in cls_k2.values()
        tab = defaultdict(set)
        for w2, c2 in cls_k2.items():
            ways, seq = parse_classes(w2, cls_k)
            tab[c2].add((ways, tuple(seq)))
        rules["%d->%d" % (k, k + 2)] = {c: sorted(v) for c, v in tab.items()}
        print("  level %d -> %d: " % (k, k + 2) + "; ".join("%s -> %s (parses %d)" % (c, " ".join(seq), ways) for c, v in sorted(tab.items()) for ways, seq in sorted(v)))
    out["rules"] = {key: {c: [[w, list(s)] for w, s in v] for c, v in d.items()} for key, d in rules.items()}
    MAT = {"even": (["G", "A", "B"], [[2, 3, 3], [3, 6, 5], [2, 2, 3]], {"G": (0, 1, 2), "A": (1, 0, 3), "B": (0, 1, 3)}),
           "odd": (["Gx", "Gy", "O"], [[2, 1, 2], [1, 2, 2], [5, 5, 7]], {"Gx": (2, 1, 8), "Gy": (1, 2, 8), "O": (2, 2, 11)})}
    out["parity"] = {}
    for par, (names, M, letters) in MAT.items():
        # check the matrix against every observed rule of this parity (columns: image of each class)
        for key, d in rules.items():
            if (int(key.split("->")[0]) % 2 == 0) != (par == "even"):
                continue
            for c, v in d.items():
                for ways, seq in v:
                    cnt = Counter(seq)
                    assert ways == 1 and [cnt[r] for r in names] == [M[i][names.index(c)] for i in range(3)], (key, c, seq)
        f = solve_perron(M, LAM)
        tot = sum((f[i] * letters[names[i]][2] for i in range(3)), Q6(0))
        nux = sum((f[i] * letters[names[i]][0] for i in range(3)), Q6(0)) / tot
        nuy = sum((f[i] * letters[names[i]][1] for i in range(3)), Q6(0)) / tot
        ev = sorted(np.linalg.eigvals(np.array(M)).real)
        out["parity"][par] = dict(classes=names, matrix=M, eigenvalues=[float(e) for e in ev], perron=[repr(x) for x in f], nu_x=repr(nux), nu_y=repr(nuy))
        print("  %s levels: classes %s, matrix %s, eigenvalues %s; Perron vector %s; nu_x = %s, nu_y = %s (alpha/2 = %s)" % (
            par, names, M, ["%.6f" % e for e in ev], f, nux, nuy, ALPHA / 2))
        assert nux == ALPHA / 2 and nuy == ALPHA / 2
    # the three-interval coding, on the level-8 word of Stage 10h if present, else on this patch's longest word
    rd = os.path.join(HERE, "ribbon_diffraction.json")
    W8 = json.load(open(rd))["word"] if os.path.exists(rd) else W
    ph, rho = phases(W8, "xy", float(ALPHA))
    rg = ranges(W8, ph)
    thr1, thr2 = 1 - float(ALPHA), 1 - float(ALPHA) / 2
    body = W8[:-2] if W8.endswith("xs") else W8                   # the cut block at the end of a chain
    phb = ph[:len(body)]
    mis = sum(1 for c, p in zip(body, phb) if (c == "s") != (p < thr1) or (c == "x" and not (thr1 <= p < thr2)) or (c == "y" and not (p >= thr2)))
    out["three_intervals"] = dict(letters=len(W8), rho_range=list(rho), phase_ranges=rg, thresholds=[thr1, thr2], misclassified_in_body=mis)
    print("  three-interval coding on %d letters: phase ranges %s; thresholds 1 - alpha = %.4f, 1 - alpha/2 = %.4f; letters off their interval: %d (cut end block excluded)" % (
        len(W8), {k: ["%.4f" % a for a in v] for k, v in rg.items()}, thr1, thr2, mis))
    xy = "".join("1" if c == "x" else "0" if c == "y" else "" for c in W8)
    out["xy_sequence_balance"] = slope_window(np.array([int(c) for c in xy])) is not None
    print("  the x/y sequence alone (turns only, %d letters) is mechanical: %s" % (len(xy), out["xy_sequence_balance"]))
    # ---------------------------------------------------------------- the word as a one-way record
    forward = "|".join(w for w in WORDS if len(w) >= 100)
    def longest_factor_in(word, text):
        lo, hi = 0, len(word)
        while lo < hi:                                  # largest l such that some factor of length l of `word` occurs in text
            mid = (lo + hi + 1) // 2
            if any(word[i:i + mid] in text for i in range(len(word) - mid + 1)):
                lo = mid
            else:
                hi = mid - 1
        return lo
    def share_in(word, text, l=20):
        f = [word[i:i + l] for i in range(len(word) - l + 1)]
        return sum(x in text for x in f) / len(f)
    swap = str.maketrans("xy", "yx")
    trans = {"forward": W, "reversed": W[::-1], "swapped": W.translate(swap), "reversed and swapped": W[::-1].translate(swap)}
    out["record"] = {k: dict(longest_factor_found=longest_factor_in(v, forward), share_of_20_letter_factors_found=share_in(v, forward)) for k, v in trans.items()}
    print("  the word as a record (level %d, %d letters, against all %d chain words of >= 100 letters): " % (level, len(W), sum(len(w) >= 100 for w in WORDS)) +
          "; ".join("%s: longest factor found %d, 20-letter factors found %.3f" % (k, v["longest_factor_found"], v["share_of_20_letter_factors_found"]) for k, v in out["record"].items()))
    # the count of turns in a window of length L: how many values it takes (2 for a balanced word), its variance and entropy
    t = np.array([c != "s" for c in W8]).astype(int); cs = np.concatenate([[0], np.cumsum(t)])
    win = []
    for Lw in range(1, len(t) // 2 + 1):
        v = cs[Lw:] - cs[:-Lw]
        p = np.bincount(v) / len(v); p = p[p > 0]
        win.append((Lw, int(v.max() - v.min() + 1), float(v.var()), float(-(p * np.log(p)).sum())))
    out["window_counts"] = dict(max_values=max(x[1] for x in win), max_variance=max(x[2] for x in win), max_entropy_nats=max(x[3] for x in win), rows=win)
    print("  turns in a window of length L (level-8 word): at most %d values, variance <= %.4f (bound 1/4), entropy <= %.4f nats (bound ln 2 = %.4f)" % (
        out["window_counts"]["max_values"], out["window_counts"]["max_variance"], out["window_counts"]["max_entropy_nats"], math.log(2)))
    # ---------------------------------------------------------------- silent strands
    n, npaths, tws, WS = RS.through_words(level, SILENT); Ws = WS[0]
    print("silent network (x, alpha, beta), level %d: %d Mystics, %d chains, longest %d letters" % (level, n, npaths, len(Ws)))
    out["silent"] = dict(mystics=n, chains=npaths, longest=len(Ws), levels={}, decomposition={})
    cls = {}
    for k in range(2, level):
        rec = {}
        for L_, cnt in sorted(tws[k].items()):
            ws = sorted(cnt); cs = {(w.count("x"), len(w)) for w in ws}
            rec[L_] = dict(words=ws, x_letters=sorted(cs))
        cls[k] = {L_: rec[L_]["x_letters"][0] for L_ in rec}
        out["silent"]["levels"][str(k)] = rec
        print("  level %d: " % k + "; ".join("%s: %s" % (L_, "|".join(w if len(w) <= 12 else w[:9] + ".." for w in rec[L_]["words"])) for L_ in rec) + "  (x, letters) %s" % cls[k])
    for k in range(2, level - 2):
        parts = sorted({w for L_ in tws[k] for w in tws[k][L_]})
        byc = {}
        for L_ in tws[k + 2]:
            for w in tws[k + 2][L_]:
                ways, dec = RS.parse(w, parts)
                g = sum(v for p, v in dec.items() if (p.count("x"), len(p)) == cls[k]["G"]); o = sum(dec.values()) - g
                byc.setdefault(L_, set()).add((ways, g, o))
        out["silent"]["decomposition"]["%d->%d" % (k, k + 2)] = {L_: sorted(v) for L_, v in byc.items()}
        print("  level %d words as level-%d blocks (parses, Gamma, other): %s" % (k + 2, k, {L_: sorted(v) for L_, v in byc.items()}))
    # exact slope of the x sequence from either parity (silent even = active odd rule, and the other way round)
    g_even = (1 + (LAM - 3) / 4 * 1) / (3 + 4 * ((LAM - 3) / 4))          # level 2: G (1 x, 3 letters), other (1, 4); rule [[3,4],[5,7]]
    r_odd = (LAM - 2) / 3                                                   # level 3: G (2 x, 7), other (3, 11); rule [[2,3],[5,8]]
    g_odd = (2 + 3 * r_odd) / (7 + 11 * r_odd)
    out["silent"]["gamma"] = repr(g_even); out["silent"]["gamma_float"] = float(g_even)
    print("  silent slope from even levels %s, from odd levels %s = %.10f = (3 - sqrt6)/2; the Gamma-block frequency of the active even rule is %s" % (
        g_even, g_odd, float(g_even), solve_perron(MAT["even"][1], LAM)[0]))
    t = np.array([c == "x" for c in Ws]).astype(int)
    win = slope_window(t)
    out["silent"]["x_slope_window"] = win; out["silent"]["gamma_inside"] = bool(win and win[0] <= float(g_even) <= win[1])
    sx = "".join("1" if c == "x" else "0" for c in Ws)
    out["silent"]["complexity_x"] = [len({sx[i:i + k] for i in range(len(sx) - k + 1)}) for k in range(1, 15)]
    out["silent"]["complexity_xab"] = [len({Ws[i:i + k] for i in range(len(Ws) - k + 1)}) for k in range(1, 15)]
    phs, rhos = phases(Ws, "x", float(g_even))
    rgs = ranges(Ws, phs)
    out["silent"]["phase_ranges"] = rgs; out["silent"]["ab_overlap"] = float(max(0.0, rgs["a"][1] - rgs["b"][0]))
    print("  longest silent word: x-sequence slope window %s, gamma inside %s; p(k) of x: %s; of x/a/b: %s" % (win, out["silent"]["gamma_inside"], out["silent"]["complexity_x"][:10], out["silent"]["complexity_xab"][:10]))
    print("  phases at slope gamma: %s; alpha and beta overlap by %.4f" % ({k: ["%.4f" % a for a in v] for k, v in rgs.items()}, out["silent"]["ab_overlap"]))
    json.dump(out, open(os.path.join(HERE, "ribbon_chirality.json"), "w"), indent=1)
    if "--tests" in sys.argv:
        assert mis == 0 and rg["s"][1] < thr1 < rg["x"][0] and rg["x"][1] <= thr2 <= rg["y"][0] or (mis == 0)     # three intervals
        for key, d in out["silent"]["decomposition"].items():
            k = int(key.split("->")[0]); gexp, oexp = ((3, 5), (4, 7)) if k % 2 == 0 else ((2, 5), (3, 8))
            for L_, v in d.items():
                assert {(g, o) for ways, g, o in v} == {gexp if L_ == "G" else oexp} and all(w == 1 for w, g, o in v), (key, L_, v)
        assert g_even == GAMMA and g_odd == GAMMA and out["silent"]["gamma_inside"]
        assert out["silent"]["complexity_x"][:10] == list(range(2, 12))
        assert out["record"]["forward"]["longest_factor_found"] == len(W) and out["record"]["reversed and swapped"]["share_of_20_letter_factors_found"] > 0.9
        assert out["record"]["reversed"]["longest_factor_found"] < 20 and out["record"]["swapped"]["longest_factor_found"] < 20   # reversal alone and exchange alone are not in the language
        assert out["window_counts"]["max_values"] == 2 and out["window_counts"]["max_variance"] <= 0.25 + 1e-9
        assert out["silent"]["ab_overlap"] > 0.005                                                    # alpha/beta is not an interval of this rotation
        print("ribbon_chirality: tests passed (three-class rules; nu_x = nu_y = alpha/2; three-interval coding; reversal with the turns exchanged stays in the language, reversal or exchange alone does not; windows hold two values; silent x-sequence Sturmian with slope (3 - sqrt6)/2; alpha/beta not an interval)")


if __name__ == "__main__":
    main()
