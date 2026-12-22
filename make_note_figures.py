#!/usr/bin/env python3
"""
Figures for the notes that had none.  Each function draws one figure and returns the numbers its caption quotes.

  orientation_parity.png   SPECTRE_QEC_CODES.md        the two orientation classes on a 559-tile patch, and how many tiles
                                                       a region needs before the majority class can be read off it
  cone_point_pairs.png     HOPF_SITES.md               the three pair classes of the 12 cone points, and <S_i.S_j> in each
  sieve_spectra.png        PRIMES_AND_MONOTILES.md     spectra of the ribbon rotation, Fibonacci, square-free numbers and
                                                       primes, and how each one's strongest peak scales with length
  corner_entropy.png       NULL_CONE_CONNECTIONS.md    entropy of all 2047 regions against the edges they cut
  seam_mirror.png          HAT_SEAM_CHIRALITY.md       mirror distance of 300 tilings against flipped rings, handedness and chi4

Everything is recomputed from the modules here except seam_mirror, which reads hat_seam_chirality_rows.json (written by
`python3 hat_seam_chirality.py 300`, which needs hexasphere).

Usage: python3 make_note_figures.py [names ...] [--out figures]        (all five: under a minute)
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.titlelocation": "left"})
ORANGE, BLUE, GREEN, VERM, GREY = "#E69F00", "#0072B2", "#009E73", "#D55E00", "#767676"
SQ15 = math.sqrt(15)


# ------------------------------------------------------------------------------------------- SPECTRE_QEC_CODES.md
def spectre_patch(level):
    """Outlines (n, 14, 2) and orientation parity (0 even, 1 odd multiple of 30 degrees) of the level-k patch."""
    import spectre_exact as SE
    unit = SE.vec(1, 0, 0, 0)
    P, par = [], []
    for T, _ in SE.build(level)[level][0]["Delta"]:
        z = [SE.to_c(v) for v in SE.outline(T)]
        P.append([(c.real, c.imag) for c in z])
        d = SE.to_c(T[0].dot(unit))
        par.append(int(round(math.degrees(math.atan2(d.imag, d.real)) / 30)) % 2)
    return np.array(P), np.array(par)


def boundary_points(P):
    """Midpoints of the unit edges that belong to one tile only."""
    mid = ((P + np.roll(P, -1, axis=1)) / 2).reshape(-1, 2)
    _, inv, n = np.unique(np.round(mid, 5), axis=0, return_inverse=True, return_counts=True)
    return mid[n[np.ravel(inv)] == 1]


def orientation_parity(out):
    from scipy.spatial import cKDTree
    P3, par3 = spectre_patch(3)
    P, par = spectre_patch(4)
    assert (len(P3), len(P)) == (559, 4401)
    minority = lambda q: min(q.sum(), len(q) - q.sum())
    assert (minority(par3), minority(par)) == (63, 496)                        # SPECTRE_PHASON_FLIPS.md, section 3
    odd3, odd = par3.sum() < len(par3) / 2, par.sum() < len(par) / 2           # is the odd class the minority?
    major = (par == 0) if odd else (par == 1)
    c = P.mean(axis=1)
    edge = cKDTree(boundary_points(P)).query(c)[0]
    sizes = np.unique(np.round(np.geomspace(2, 150, 26)).astype(int))
    dist, idx = cKDTree(c).query(c, k=sizes[-1])
    frac = np.cumsum(major[idx], axis=1) / np.arange(1, sizes[-1] + 1)
    rows = []
    for n in sizes:
        ok = dist[:, n - 1] + 2.0 < edge                                       # the n tiles lie inside the patch
        f = frac[ok, n - 1]
        rows.append((n, ok.sum(), f.mean(), f.min(), f.max()))
    R = np.array(rows, float)
    allfrac = {n: frac[dist[:, n - 1] + 2.0 < edge, n - 1].min() for n in range(2, sizes[-1] + 1)}
    safe = 1 + max([n for n, v in allfrac.items() if v <= 0.5], default=1)     # beyond this no region is misread
    f0 = (5 + SQ15) / 10

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.15]), layout="constrained")
    mino = (par3 == 1) if odd3 else (par3 == 0)
    ax.add_collection(PolyCollection(P3[~mino], facecolors="#D6E4F0", edgecolors="white", linewidths=0.3))
    ax.add_collection(PolyCollection(P3[mino], facecolors=VERM, edgecolors="white", linewidths=0.3))
    ax.autoscale_view(); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("a   559 tiles: 63 in the minority class (orange)")
    for s, col, lab, ls in ((1, BLUE, "class $LI_1$", "-"), (-1, "#7A4FA3", "class $LI_2$ (turned by 30°)", "--")):
        g = (lambda v: v) if s == 1 else (lambda v: 1 - v)
        bx.fill_between(R[:, 0], g(R[:, 3]), g(R[:, 4]), color=col, alpha=0.18, lw=0)
        bx.plot(R[:, 0], g(R[:, 2]), color=col, ls=ls, lw=1.8, label=lab)
    bx.axhline(0.5, color=GREY, lw=0.8, ls=":")
    bx.set_xscale("log"); bx.set_xticks([2, 5, 10, 20, 50, 100]); bx.set_xticklabels(["2", "5", "10", "20", "50", "100"]); bx.minorticks_off()
    bx.set_ylim(-0.02, 1.02); bx.set_xlim(2, 150)
    bx.set_xlabel("tiles in the region"); bx.set_ylabel("share of even-oriented tiles")
    bx.set_title("b   mean, and full range over all regions")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    fig.savefig(os.path.join(out, "orientation_parity.png")); plt.close(fig)
    return dict(limit=f0, gap=SQ15 / 5, minority_is_odd=dict(k3=bool(odd3), k4=bool(odd)), no_region_misread_from=int(safe),
                regions_at_that_size=int((dist[:, safe - 1] + 2.0 < edge).sum()), regions_at_150=int(R[-1, 1]), range_at_150=[R[-1, 3], R[-1, 4]])


# ------------------------------------------------------------------------------------------- HOPF_SITES.md
def cone_point_pairs(out):
    import hopf_sites as HS
    r = HS.analyse()
    P = HS.icosahedron(); _, cls = HS.classes(P)
    v = np.array([0.35, -0.9, 0.42]); v /= np.linalg.norm(v)                  # viewing direction
    x = np.cross([0, 0, 1], v); x /= np.linalg.norm(x); y = np.cross(v, x)
    Q, depth = np.c_[P @ x, P @ y], P @ v
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.35]), layout="constrained")
    ref = int(np.argmax(depth))
    col = dict(edge=BLUE, second=ORANGE, antipodal=VERM)
    for (i, j), c in cls.items():
        if c == "edge":
            back = depth[i] + depth[j] < 0
            ax.plot(*Q[[i, j]].T, color="0.82" if back else "0.6", lw=0.8, zorder=1 if back else 2)
        if ref in (i, j):
            ax.plot(*Q[[i, j]].T, color=col[c], lw=2.2, ls=dict(edge="-", second="--", antipodal=":")[c], zorder=3)
    ax.scatter(*Q.T, s=22, c="k", zorder=4); ax.scatter(*Q[ref], s=70, c="white", edgecolors="k", linewidths=1.4, zorder=5)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("a   the pairs of one cone point (open)")
    names = [("edge", "neighbours\n(30 pairs)"), ("second", "second neighbours\n(30 pairs)"), ("antipodal", "antipodal\n(6 pairs, orthogonal)")]
    for k, (c, lab) in enumerate(names):
        q, a = r["ground_correlation"][c]["mean"], -r["cos_over_4"][c]
        bx.plot([k, k], [q, a], color="0.75", lw=1.2, zorder=1)
        bx.plot(k, a, "D", ms=7, mfc="white", mec="k", zorder=3, label="classical antiferromagnet" if k == 0 else None)
        bx.plot(k, q, "o", ms=8, color=col[c], mec="k", mew=0.6, zorder=3)
        bx.annotate(f"{q:+.3f}", (k, q), xytext=(9, -3), textcoords="offset points", fontsize=8)
    bx.plot([], [], "o", ms=8, color="0.6", mec="k", mew=0.6, label="exact ground state")
    bx.axhline(0, color=GREY, lw=0.8); bx.set_xlim(-0.5, 2.6)
    bx.set_xticks(range(3)); bx.set_xticklabels([n for _, n in names]); bx.set_ylabel(r"$\langle S_i\cdot S_j\rangle$")
    bx.legend(loc="upper left"); bx.set_ylim(-0.28, 0.36)
    bx.set_title("b   the antipodal pairs have the 'wrong' sign")
    fig.savefig(os.path.join(out, "cone_point_pairs.png")); plt.close(fig)
    return {c: r["ground_correlation"][c]["mean"] for c in r["ground_correlation"]}


# ------------------------------------------------------------------------------------------- PRIMES_AND_MONOTILES.md
def rotation_word(n, alpha):
    """floor((k+1) alpha) - floor(k alpha): the coding of a circle rotation (a Sturmian word)."""
    k = np.arange(n)
    return (np.floor((k + 1) * alpha) - np.floor(k * alpha)).astype(float)


def primes_upto(n):
    s = np.ones(n, bool); s[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return s.astype(float)


def squarefree_upto(n):
    s = np.ones(n, bool); s[0] = False
    for p in range(2, int(n ** 0.5) + 1):
        s[p * p::p * p] = False
    return s.astype(float)


def sieve_spectra(out, top=22):
    alpha = 2 - 2 * math.sqrt(6) / 3; phi = (1 + math.sqrt(5)) / 2
    N = 1 << top
    seqs = [("Fibonacci word", rotation_word(N, 1 / phi), 1 / phi, GREEN, "-"),
            ("ribbon rotation, slope 2 − 2√6/3", rotation_word(N, alpha), alpha, BLUE, "-"),
            ("square-free numbers", squarefree_upto(N), 0.5, ORANGE, "--"),
            ("primes", primes_upto(N), 0.5, VERM, "-.")]
    amp = lambda w, f, n: abs(np.sum((w[:n] - w[:n].mean()) * np.exp(-2j * np.pi * ((f * np.arange(n)) % 1)))) / n
    fig = plt.figure(figsize=(7.2, 4.2), layout="constrained")
    gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1])
    n0 = 1 << 16; Ns = [1 << k for k in range(10, top + 1)]
    bx = fig.add_subplot(gs[:, 1]); res = {}
    first = None
    for i, (lab, w, f, col, ls) in enumerate(seqs):
        ax = fig.add_subplot(gs[i, 0], sharex=first, sharey=first); first = first or ax
        A = np.abs(np.fft.rfft(w[:n0] - w[:n0].mean(), 4 * n0)) / n0; fr = np.fft.rfftfreq(4 * n0)
        A[fr < 2 / n0] = 0
        b = (fr * 1200).astype(int); m = np.zeros(b.max() + 1); np.maximum.at(m, b, A)       # tallest value per pixel
        ax.vlines((np.arange(len(m)) + 0.5) / 1200, 0, m, color=col, lw=0.8)
        ax.set_title(("a   " if i == 0 else "") + lab, fontsize=8, pad=2); ax.set_ylim(0, 0.33); ax.set_yticks([0, 0.2]); ax.set_xlim(0, 0.505)
        if i < 3:
            ax.tick_params(labelbottom=False)
        best = float(fr[np.argmax(A)])
        fold = min(f % 1, 1 - f % 1)
        assert abs(best - fold) < 2 / n0, (lab, best, fold)                    # f really is the strongest peak
        y = [amp(w, f, n) for n in Ns]
        res[lab] = dict(peak_at=fold, height_first=y[0], height_last=y[-1])
        bx.plot(Ns, y, color=col, ls=ls, lw=4 if i == 0 else 1.6, alpha=0.45 if i == 0 else 1, marker="o", ms=3, label=lab.split(",")[0])
    ax.set_xlabel("frequency")
    fig.supylabel("peak height per site", fontsize=9)
    bx.plot(Ns, 1 / np.log(Ns), color="k", lw=0.8, ls=":", label="1 / ln N")
    rng = np.random.default_rng(0); sh = rng.permutation(seqs[1][1])
    ys = [np.max(np.abs(np.fft.rfft(sh[:n] - sh[:n].mean()))) / n for n in Ns]
    bx.plot(Ns, ys, color=GREY, lw=1.2, label="ribbon letters, shuffled")
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlabel("length N")
    bx.set_yticks([0.001, 0.01, 0.1]); bx.set_yticklabels(["0.001", "0.01", "0.1"]); bx.set_ylim(6e-4, 0.6)
    bx.set_title("b   strongest peak against length"); bx.legend(loc="lower left", fontsize=7.5)
    fig.savefig(os.path.join(out, "sieve_spectra.png")); plt.close(fig)
    npr = seqs[3][1].sum()
    res["primes"]["height_per_prime_last"] = res["primes"]["height_last"] * N / npr
    res["shuffled_last"] = float(ys[-1]); res["N"] = [Ns[0], N]
    return res


# ------------------------------------------------------------------------------------------- NULL_CONE_CONNECTIONS.md
def corner_entropy(out):
    import null_cone_checks as NC
    import null_cone_level2 as L2
    _, edges, _, psi = NC.ground_state()
    half = NC.entropy_table(psi, edges)
    _, e2 = L2.icosahedron(); G = L2.signed_adjacency(e2)[0] / 5 ** 0.5
    lev2 = [(m, sum((i in R) != (j in R) for i, j in e2), L2.entropy(G, R)) for m in range(1, 7)
            for R in itertools.combinations(range(12), m) if m < 6 or 0 in R]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    cm = plt.get_cmap("viridis", 7); res = {}
    for ax, rows, lab in ((axes[0], lev2, "a   level 2 (free Majoranas)"), (axes[1], half, "b   spin 1/2 (Heisenberg)")):
        D = np.array(rows, float); f = L2.fit(rows)
        assert len(D) == 2047
        for m in range(1, 7):
            s = D[D[:, 0] == m]
            ax.scatter(s[:, 1] + (m - 3.5) * 0.09, s[:, 2], s=18, color=cm(m - 1), marker="osD^vP"[m - 1], lw=0, label=str(m))
        ax.set_title(lab); ax.set_xlabel("icosahedron edges cut"); ax.set_xlim(4, 21); ax.set_ylim(0, None)
        X = np.c_[D[:, 1], np.ones(len(D))]; y = D[:, 2]; co = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - ((y - X @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        ax.text(0.97, 0.05, f"R² = {r2:.2f} from the cut alone\nR² = {f['R2_size_only']:.2f} from the size alone", transform=ax.transAxes, ha="right", fontsize=8)
        res[lab[4:]] = dict(R2_cut_only=float(r2), R2_size_only=f["R2_size_only"], R2_both=f["R2_cut_and_size"], per_cut_edge=f["per_cut_edge"], per_puncture=f["per_puncture"])
    axes[0].set_ylabel("entanglement entropy [nats]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, title="cone points in the region", markerscale=1.3, columnspacing=1.2)
    fig.savefig(os.path.join(out, "corner_entropy.png")); plt.close(fig)
    return res


# ------------------------------------------------------------------------------------------- HAT_SEAM_CHIRALITY.md
def seam_mirror(out):
    from scipy.stats import spearmanr
    path = os.path.join(HERE, "hat_seam_chirality_rows.json")
    if not os.path.exists(path):
        raise SystemExit("hat_seam_chirality_rows.json is missing; run: python3 hat_seam_chirality.py 300")
    rows = json.load(open(path)); std = json.load(open(os.path.join(HERE, "hat_seam_chirality.json")))["standard_tiling_M_deg"]
    M, D, f, c = (np.array([r[k] for r in rows]) for k in ("M", "D", "flipped", "chi4"))
    chiral = np.array([r["chiral"] for r in rows], bool)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    rng = np.random.default_rng(0)

    def strip(ax, x, v, col, mk):
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(v)), v, s=11, color=col, marker=mk, alpha=0.45, lw=0)
        if len(v) >= 3:
            ax.plot([x - 0.32, x + 0.32], [np.median(v)] * 2, color="k", lw=2, zorder=3)
    for u in np.unique(f):
        strip(ax, u, M[f == u], BLUE, "o")
    rho = float(spearmanr(f, M)[0])
    ax.axhline(std, color=GREY, lw=1, ls="--"); ax.set_ylim(0.93, None); ax.set_xticks(range(1, 12, 2))
    ax.text(11.4, std - 0.035, "standard tiling, no ring flipped", fontsize=8, color="0.35", ha="right", va="center")
    ax.set_xlabel("flipped rings, out of 12"); ax.set_ylabel("distance to mirror image, M [degrees]")
    ax.set_title(f"a   more flipped rings, less symmetric (ρ = {rho:.2f})")
    groups = [("same as its\nmirror image", ~chiral, GREY, "o"), ("handed,\n" + r"$\chi_4 = 0$", chiral & (c == 0), ORANGE, "s"),
              ("handed,\n" + r"$\chi_4 = \pm 1$", c != 0, VERM, "^")]
    res = dict(n=len(rows), rho_M_flipped=rho, M_minus_D_median={})
    for k, (lab, m, col, mk) in enumerate(groups):
        strip(bx, k, (M - D)[m], col, mk); res["M_minus_D_median"][lab.replace("\n", " ")] = [int(m.sum()), float(np.median((M - D)[m]))]
    bx.axhline(0, color=GREY, lw=0.8); bx.set_xticks(range(3)); bx.set_xticklabels([f"{g[0]}\n({g[1].sum()})" for g in groups])
    bx.set_xlabel("ring pattern (number of patterns)"); bx.set_ylabel("M − D [degrees]"); bx.set_title(r"b   the seams see handedness, not $\chi_4$")
    fig.savefig(os.path.join(out, "seam_mirror.png")); plt.close(fig)
    return res


FIGS = dict(orientation_parity=orientation_parity, cone_point_pairs=cone_point_pairs, sieve_spectra=sieve_spectra, corner_entropy=corner_entropy,
            seam_mirror=seam_mirror)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="figures to draw (default: all): " + ", ".join(FIGS))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    a = ap.parse_args()
    for name in a.names or FIGS:
        print(name, json.dumps(FIGS[name](a.out), indent=1, default=float))
