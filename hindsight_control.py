#!/usr/bin/env python3
"""
Does the Spectre tiling matter for the hindsight test?  (HINDSIGHT.md, section "Does the tiling matter?")

hindsight_pairs.py watches four pair qubits. The tiling reaches them only through the six couplings W_pq, so the question
is whether the couplings the tiling supplies do anything that those of a periodic or random arrangement do not. Here a
cluster is a pair and its three nearest pairs, and the same bump-and-dent pair (two tiles whose centroids are 3 apart) is
placed in four ways:

  spectre    every arrangement of such a cluster in the 4401-tile patch, away from its edge, weighted by how often it occurs
  periodic   square and triangular lattices with the Spectre's density of pairs: all pairs parallel, or with two (square)
             or three (triangular) alternating axes
  random     the same density, random places at least 4 apart (closer than any two pairs of the tiling), random axes
  uncoupled  W = 0

Strength and pattern are separated by also running every periodic cluster with its W multiplied by a number, so that its
rms coupling takes set values. The rms is over the six couplings, in units kappa W / J.

Two changes from hindsight_pairs.py: each run starts from a random basis state instead of |0000>, because which tile of a
pair is called A is arbitrary; and the scores are the claimed variances, which hindsight_pairs.py showed to be equal to
the scores against drawn outcomes and which are less noisy. The scored values are kept in the json as a check.

Usage: python3 hindsight_control.py [--runs 8000] [--figure] [--survey]     (about 15 minutes on two cores; --survey: seconds)
Writes hindsight_control.json and, with --figure, figures/hindsight_control.png.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hindsight_pairs as HP  # noqa: E402

RATES = (0.2, 1.0, 5.0)
STRENGTHS = (0.5, 1.25, 2.0, 2.75, 4.0, 6.0, 7.5)
UP = np.triu_indices(4, 1)


def dipole_W(P):
    """The coupling matrix of quantumspectremodel.pair_couplings for pairs given as centroids (n, 2, 2)."""
    f = lambda x, y: 1 / np.maximum(np.linalg.norm(x[:, None] - y[None], axis=2), 1e-12)
    a, b = P[:, 0], P[:, 1]
    W = f(a, a) - f(a, b) - f(b, a) + f(b, b)
    np.fill_diagonal(W, 0.0)
    return W


def rms(W):
    return float(np.sqrt(np.mean(W[UP] ** 2)))


def canonical(W):
    """One representative of W under relabelling the pairs and exchanging A and B within a pair."""
    best = None
    for p in itertools.permutations(range(4)):
        V = W[np.ix_(p, p)]
        for s in itertools.product((1, -1), repeat=3):
            q = np.array((1,) + s)
            u = tuple(np.round((V * np.outer(q, q))[UP], 6) + 0.0)
            best = u if best is None or u > best else best
    return best


def from_upper(u):
    W = np.zeros((4, 4)); W[UP] = u
    return W + W.T


def cluster(P, i):
    """The pair i and its three nearest."""
    d = np.linalg.norm(P.mean(1) - P[i].mean(0), axis=1)
    return P[np.argsort(np.round(d, 6), kind="stable")[:4]]


def spectre_clusters():
    from scipy.spatial import cKDTree
    from make_note_figures import boundary_points
    from quantumspectremodel import build_substitution_tier, pair_couplings, assign_qubits_to_patch, tile_centroid
    patch = build_substitution_tier(4)
    c = np.array([tile_centroid(t) for t in patch.tiles])
    P = np.array([[c[i], c[j]] for i, j in patch.pairs])
    assign_qubits_to_patch(patch, max_qubits=4)                              # the same W as the network's, on its own pairs
    assert np.allclose(pair_couplings(patch), dipole_W(P[patch.pair_order[:4]]), atol=1e-12)
    mid = P.mean(1)
    edge = cKDTree(boundary_points(np.array([[v.position for v in t.vertices] for t in patch.tiles]))).query(mid)[0]
    third = cKDTree(mid).query(mid, k=4)[0][:, 3]
    inside = np.flatnonzero(edge > third + 3.0)
    n = Counter(canonical(dipole_W(cluster(P, i))) for i in inside)
    density = len(P) / (len(patch.tiles) * (3 + 3 * math.sqrt(3)))
    assert np.allclose(np.linalg.norm(P[:, 0] - P[:, 1], axis=1), 3.0)
    return n, len(inside), density


def place(mid, ang):
    u = 1.5 * np.stack([np.cos(ang), np.sin(ang)], 1)
    return np.stack([mid + u, mid - u], 1)


def periodic_clusters(density):
    g = np.array([(i, j) for i in range(-4, 5) for j in range(-4, 5)])
    o = int(np.flatnonzero((g == 0).all(1))[0])
    s = density ** -0.5; t = s * (2 / math.sqrt(3)) ** 0.5
    sq, tr = g * s, g @ np.array([[1, 0], [0.5, math.sqrt(3) / 2]]) * t
    out = {"square, parallel": place(sq, np.zeros(len(g))), "square, two axes": place(sq, np.pi / 2 * (g.sum(1) % 2)),
           "triangular, parallel": place(tr, np.zeros(len(g))), "triangular, three axes": place(tr, np.pi / 3 * ((g[:, 0] - g[:, 1]) % 3))}
    return {k: dipole_W(cluster(P, o)) for k, P in out.items()}


def random_clusters(density, n, rng):
    out, L = [], 45.0
    while len(out) < n:
        pts = [np.zeros(2)]
        while len(pts) < density * L * L:
            q = rng.uniform(-L / 2, L / 2, 2)
            if min(np.linalg.norm(q - p) for p in pts) > 4.0:
                pts.append(q)
        out.append(dipole_W(cluster(place(np.array(pts), rng.uniform(0, np.pi, len(pts))), 0)))
    return out


class Watch(HP.Watch):
    """As in hindsight_pairs, but every run starts from a random basis state."""

    def start(self, runs):
        r = np.zeros((runs, 16), complex)
        r[np.arange(runs), np.random.default_rng(99).integers(0, 16, runs)] = 1.0
        return r


def score(job):
    W, J, kappa, x, runs, seed = job
    s = Watch(W, J, kappa, k=x * J, dt=0.05)
    rng = np.random.default_rng(seed)
    out = {}
    val = {m: {"c": [0.0, 0.0], "s": 0.0} for m in ("forward", "hindsight")}
    for obs in "ZX":
        for p in range(4):
            e = HP.experiment(s, obs, p, runs // 4, rng)
            for m, v in val.items():
                q = 1 - e[m] ** 2
                v["c"][0] += q.mean() / 4; v["c"][1] += q.var() / len(q) / 16; v["s"] += ((e["a"] - e[m]) ** 2).mean() / 4
    for m, v in val.items():
        out[m] = float(v["c"][0]); out[m + "_se"] = math.sqrt(v["c"][1]); out[m + "_scored"] = float(v["s"])
    return out


def compute(runs, survey):
    _, J, kappa = HP.tier()
    n, inside, density = spectre_clusters()
    tot = sum(n.values()); g = kappa / J
    rows = [dict(kind="spectre", name=f"arrangement {i + 1}", weight=m / tot, W=list(u)) for i, (u, m) in enumerate(n.most_common())]
    per = periodic_clusters(density)
    for k, W in per.items():
        rows.append(dict(kind="periodic", name=k, scaled=False, W=list(W[UP])))
        for t in STRENGTHS:
            rows.append(dict(kind="periodic", name=k, scaled=True, W=list(W[UP] * t / (g * rms(W)))))
    rows += [dict(kind="random", name=f"random {i + 1}", W=list(W[UP])) for i, W in enumerate(random_clusters(density, 16, np.random.default_rng(5)))]
    rows.append(dict(kind="uncoupled", name="uncoupled", W=[0.0] * 6))
    for r in rows:
        r["strength"] = g * rms(from_upper(r["W"]))
    print(f"{inside} clusters inside the patch, {len(n)} arrangements; pair density {density:.4f}")
    for r in rows:
        if not r.get("scaled"):
            print(f"  {r['kind']:9s} {r['name']:24s} kappa W_rms / J = {r['strength']:.2f}" + (f"   share {r['weight']:.2f}" if "weight" in r else ""))
    res = dict(J=J, kappa=kappa, runs=runs, density=density, clusters_inside=inside, rows=rows)
    if survey:
        return res
    jobs = [(from_upper(r["W"]), J, kappa, x, runs, 1000 + int(10 * x)) for r in rows for x in RATES]    # same seeds for every cluster
    with mp.get_context("spawn").Pool(min(os.cpu_count() or 1, 4)) as pool:
        got = pool.map(score, jobs, chunksize=2)
    for i, r in enumerate(rows):
        r["scores"] = {str(x): got[i * len(RATES) + j] for j, x in enumerate(RATES)}
    return res


def summarise(res):
    """Spectre against the periodic lattices at equal strength: read the periodic value off a line through its set strengths."""
    out = {}
    for x in map(str, RATES):
        sp = [r for r in res["rows"] if r["kind"] == "spectre"]
        names = sorted({r["name"] for r in res["rows"] if r["kind"] == "periodic"})
        un = next(r for r in res["rows"] if r["kind"] == "uncoupled")["scores"][x]
        out[x] = {}
        for m in ("forward", "hindsight"):
            mean = sum(r["weight"] * r["scores"][x][m] for r in sp)
            curve = {k: sorted([(0.0, un[m])] + [(r["strength"], r["scores"][x][m]) for r in res["rows"] if r["name"] == k and r["scaled"]]) for k in names}
            at = {k: float(sum(r["weight"] * np.interp(r["strength"], *zip(*curve[k])) for r in sp)) for k in names}
            nat = {r["name"]: r["scores"][x][m] for r in res["rows"] if r["kind"] == "periodic" and not r["scaled"]}
            rd = [r["scores"][x][m] for r in res["rows"] if r["kind"] == "random"]
            out[x][m] = dict(spectre=mean, spectre_range=[min(r["scores"][x][m] for r in sp), max(r["scores"][x][m] for r in sp)], uncoupled=un[m],
                             periodic_same_density=nat, periodic_same_strength=at, random_mean=float(np.mean(rd)), random_range=[min(rd), max(rd)],
                             typical_se=float(np.mean([r["scores"][x][m + "_se"] for r in res["rows"]])))
    return out


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, layout="constrained")
    look = dict(spectre=("#D55E00", "o", "Spectre (size: how common)"), periodic=("#0072B2", "s", "periodic, same density (line: W rescaled)"),
                random=("#767676", "^", "random, same density"), uncoupled=("k", "D", "uncoupled"))
    for ax, x, let in zip(axes, map(str, RATES), "abc"):
        ax.axhspan(0, 1, color="#EFF3F7", lw=0, zorder=0); ax.axhline(1, color="0.4", lw=0.8, zorder=1)
        un = next(r for r in res["rows"] if r["kind"] == "uncoupled")
        for m in ("forward", "hindsight"):
            for k in sorted({r["name"] for r in res["rows"] if r["kind"] == "periodic"}):
                c = sorted([(0.0, un["scores"][x][m])] + [(r["strength"], r["scores"][x][m]) for r in res["rows"] if r["name"] == k])
                ax.plot(*zip(*c), color=look["periodic"][0], lw=1, alpha=0.6, zorder=2)
            for r in res["rows"]:
                if r.get("scaled"):
                    continue
                col, mk, _ = look[r["kind"]]
                ax.scatter(r["strength"], r["scores"][x][m], s=12 + 110 * r["weight"] if "weight" in r else 24, marker=mk, facecolor=col if m == "hindsight" else "white",
                           edgecolor=col, linewidth=1.1, alpha=0.85, zorder=5 if r["kind"] == "spectre" else 4)
        ax.set_title(f"{let}   watched at k = {float(x):g} J"); ax.set_xlim(-0.3, 7.8); ax.set_ylim(0, 2); ax.set_xticks([0, 2, 4, 6])
    axes[1].set_xlabel("coupling strength, κ × rms(W) / J"); axes[0].set_ylabel("Var Z + Var X of the guess")
    axes[0].text(0.03, 0.03, "below the limit on predictions", transform=axes[0].transAxes, fontsize=8, color="0.3")
    h = [plt.Line2D([], [], ls="", marker=mk, color=col, ms=5.5, label=lab) for col, mk, lab in look.values()]
    h += [plt.Line2D([], [], ls="", marker="o", mfc="white", mec="0.3", ms=5.5, label="open: forward guess"), plt.Line2D([], [], ls="", marker="o", color="0.3", ms=5.5, label="filled: hindsight")]
    fig.legend(handles=h, loc="outside lower center", ncols=3, columnspacing=1.2, handletextpad=0.3)
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=8000, help="runs per cluster, rate and observable")
    ap.add_argument("--figure", action="store_true"); ap.add_argument("--survey", action="store_true", help="only list the clusters")
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    a = ap.parse_args()
    res = compute(a.runs, a.survey)
    if a.survey:
        return
    res["summary"] = summarise(res)
    json.dump(res, open(os.path.join(HERE, "hindsight_control.json"), "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))
    d = [abs(s[m + "_scored"] - s[m]) for r in res["rows"] for s in r["scores"].values() for m in ("forward", "hindsight")]
    print(f"claimed against scored: mean absolute difference {np.mean(d):.3f}, largest {max(d):.3f}")
    if a.figure:
        figure(res, os.path.join(a.out, "hindsight_control.png"))


if __name__ == "__main__":
    main()
