#!/usr/bin/env python3
"""
Majorana fermions on the corners of the Hat Trick ball: the ring bits decide where the chirality sits, and the
fermion energy is the icosahedral coupling of the 12 cone points (ROADMAP Stage 13).

The graph.  Nodes are the true corners of the 60 hats (the points where some hat has an angle other than 180);
edges join consecutive corners along each hat's outline; the faces are the 60 hats and the 12 pentagon holes.
V - E + F = 2.  With the flat vertex left out, a hat of the unflipped ball is a 13-gon (odd) and a pentagon hole a
10-gon (even).  (With every kite corner kept the graph is bipartite on any surface, because the corners of a kite
alternate midpoint / non-midpoint; no face is odd and nothing below happens.)

The model.  One Majorana per corner, H = (i/2) sum_edges A_jk gamma_j gamma_k with A = -A^T, |A_jk| = 1, a Z2
gauge field.  The flux of a face is W_f = prod over its edges, in the orientation of the face, of (i A): +-1 on
an even face and +-i on an odd one.  The energy depends only on the fluxes, and prod_f W_f = 1 on the sphere.
Lieb's rule, checked here on rings of L Majoranas, says an even face prefers W = -(-1)^(L/2) (+1 for L = 6, 10, 14)
and leaves the sign of +-i on an odd face open: this is the Yao-Kivelson situation, a spontaneous chirality.

Results (see CORNER_MAJORANA.md):
 1  the ring check: on a single ring of L Majoranas the energy is lowest at W = -(-1)^(L/2), and +-i tie for odd L.
 2  on the unflipped ball the uniform chirality (all 60 hats +i, or all -i) with the pentagons at +1 is below every
    one of 40 random flux sectors; reversing one hat costs about 0.007, two adjacent hats less than two apart
    (ferromagnetic); turning two pentagons to -1 costs about 0.10.  E(w) = E(-w) exactly in every sector
    (complex conjugation), so no property of the tiling selects the chirality.
 3  flipping one ring bit makes the 5 hats of that ring 14-gons (the flat vertex becomes a true corner) and the
    pentagon hole a 5-gon: the bit moves the odd face, and with it the +-i, from the five hats onto the cone point.
 4  over all 4096 tilings (96 orbits of the 60 rotations): the corner count is V = 380 - n_adj, n_adj the number
    of icosahedron edges with both rings flipped; the number of odd faces is 60 - 4n + 2 n_adj (n = rings flipped);
    so the uniform chirality is allowed (prod W = 1) exactly when n_adj is even.  For the 2016 tilings with n_adj
    odd one defect is forced, and the cheapest is always the flux of a single hat reversed.
 5  the ground energy in the Lieb sector (with the forced defect where needed) is
        E0 = -128.795 - 0.0994 n + 0.3457 n_adj + 0.0104 [n_adj odd]     (max residual 0.043, spread 9.5),
    the nearest-neighbour coupling of the cone points.  On the 132 singlets of ring_bits.py (n = 6 fixed,
    P n_adj P = 7.5 + (1/3) sum S_i.S_j) the first three terms are an antiferromagnetic Heisenberg model on the
    icosahedron, J = 0.3457 / 3 = 0.115, the operator that ring_bits.py obtains from counting vertices.

 6  below the bulk the unflipped ball has exactly 12 Majorana modes at one energy (gap ratio 2.64).  Written in the
    basis of the 12 cone points, h^2 = -eps^2 I and all 20 icosahedron triangles carry one flux (+i in this chirality,
    -i in the other): the structure of the level-2 model of Stage 9c.  Not its locality: second neighbours hop half as
    strongly as first, and the modes are spread over the ball, not bound to the holes.

Definitions, not results: the choice of graph (true corners), unit couplings, and the Majorana model itself.
Needs brentharts/hexasphere (a sibling folder or HEXASPHERE_DIR).  Usage: python3 corner_majorana.py [--tests]
"""
import collections
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_argv, sys.argv = sys.argv, [sys.argv[0]]
import ring_bits as RB  # noqa: E402  (imports hat_flips, which finds hexasphere)
sys.argv = _argv

N = 12


# ------------------------------------------------------------------------------------------------ the graph
def corner_faces(ball):
    """(number of corners, edges as sorted index pairs, faces as index loops): 60 hats then 12 pentagons."""
    nh = len(ball.hats)
    true = set()
    for i in range(nh):
        loop, corners, _ = ball.hat_outline(i)
        true |= {loop[j] for j in corners}
    faces = [[c for c in ball.hat_outline(i)[0] if c in true] for i in range(nh)]
    faces += [[c for c in ball.pentagon_loop(p) if c in true] for p in ball.pent]
    nodes = sorted(true, key=str)
    idx = {c: i for i, c in enumerate(nodes)}
    edges = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            edges.setdefault((min(idx[a], idx[b]), max(idx[a], idx[b])), None)
    return len(nodes), list(edges), [[idx[c] for c in f] for f in faces], nodes


class Model:
    """Majoranas on a closed surface graph with a Z2 gauge field fixed by its face fluxes W_f = i^w_f."""

    def __init__(self, n, edges, faces):
        self.n, self.edges, self.F = n, edges, faces
        eidx = {e: i for i, e in enumerate(edges)}
        self.M = np.zeros((len(faces), len(edges)), dtype=np.uint8)
        self.rev = np.zeros(len(faces), dtype=int)
        for fi, f in enumerate(faces):
            for a, b in zip(f, f[1:] + f[:1]):
                self.M[fi, eidx[(min(a, b), max(a, b))]] ^= 1
                self.rev[fi] += a > b
        self.L = np.array([len(f) for f in faces])
        A, T = self.M.copy(), np.eye(len(faces), dtype=np.uint8)
        piv, r = [], 0
        for c in range(A.shape[1]):
            pr = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
            if pr is None:
                continue
            A[[r, pr]], T[[r, pr]] = A[[pr, r]], T[[pr, r]]
            for i in range(A.shape[0]):
                if i != r and A[i, c]:
                    A[i] ^= A[r]
                    T[i] ^= T[r]
            piv.append(c)
            r += 1
        self.T, self.piv, self.rank = T, piv, r

    def signs(self, w):
        """Edge signs x (A_ab = (-1)^x for a < b) with fluxes i^w, or None when prod_f i^w_f != 1."""
        w = np.asarray(w) % 4
        assert np.all((w - self.L) % 2 == 0), "w must have the parity of the face length"
        t = (((w - self.L) // 2) % 2 + self.rev) % 2          # prod of A along the face = (-1)^t_f
        rhs = (self.T @ t.astype(np.uint8)) % 2
        if np.any(rhs[self.rank:]):
            return None
        x = np.zeros(len(self.edges), dtype=np.uint8)
        x[self.piv] = rhs[:self.rank]
        return x

    def hamiltonian(self, w):
        x = self.signs(w)
        if x is None:
            return None
        H = np.zeros((self.n, self.n))
        for (a, b), xe in zip(self.edges, x):
            H[a, b], H[b, a] = (-1.0, 1.0) if xe else (1.0, -1.0)
        return H

    def energy(self, w):
        H = self.hamiltonian(w)
        if H is None:
            return None
        ev = np.linalg.eigvalsh(1j * H)
        return float(-0.5 * ev[ev > 0].sum())

    def fluxes(self, w):
        H = self.hamiltonian(w)
        return np.array([np.prod([1j * H[a, b] for a, b in zip(f, f[1:] + f[:1])]) for f in self.F])


def lieb_sector(L, chirality=1):
    """Lieb's flux: W = -(-1)^(L/2) on even faces, W = chirality * i on odd ones (as exponents of i)."""
    L = np.asarray(L)
    return np.where(L % 2 == 1, 1 if chirality > 0 else 3, np.where((L // 2) % 2 == 1, 0, 2))


def ring_energies(L):
    """{W: ground energy} for a ring of L Majoranas, both gauge classes."""
    out = {}
    for flip in (0, 1):
        H = np.zeros((L, L))
        for a in range(L):
            s = -1.0 if (flip and a == 0) else 1.0
            H[a, (a + 1) % L] += s
            H[(a + 1) % L, a] -= s
        W = complex(np.round(np.prod([1j * H[a, (a + 1) % L] for a in range(L)]), 9))
        ev = np.linalg.eigvalsh(1j * H)
        out[W] = float(-0.5 * ev[ev > 0].sum())
    return out


# ------------------------------------------------------------------------------------------------ the ball
class Ball:
    def __init__(self):
        self.ball, self.fl, self.T0, self.rings, self.P, self.edges = RB.setup()

    def model(self, bits):
        T = RB.tiling_of(bits, self.T0, self.rings)
        self.ball.tilings.append([frozenset(self.fl.placements[i]) for i in T])
        self.ball.select(len(self.ball.tilings) - 1)
        self.ball.tilings.pop()
        n, E, F, nodes = corner_faces(self.ball)
        return Model(n, E, F)

    def ground(self, bits):
        """(energy, forced defect or None): the Lieb sector, or its cheapest single-face reversal if forbidden."""
        m = self.model(bits)
        w = lieb_sector(m.L)
        e = m.energy(w)
        if e is not None:
            return e, None, m
        best = None
        for f in range(len(m.F)):
            w2 = w.copy()
            w2[f] = (w2[f] + 2) % 4
            e2 = m.energy(w2)
            if best is None or e2 < best[0]:
                best = (e2, f)
        kind = "pentagon" if best[1] >= len(m.F) - N else "hat"
        return best[0], (kind, int(m.L[best[1]])), m


def low_modes(B, cut=0.1):
    """The low cluster of the unflipped ball, written in the basis of the 12 cone points (Loewdin-orthonormalised
    projections of the hole outlines), against the level-2 model of Stage 9c."""
    m = B.model((0,) * N)
    H = m.hamiltonian(lieb_sector(m.L))
    ev, U = np.linalg.eigh(1j * H)
    absev = np.sort(np.abs(ev))
    low = np.abs(ev) < cut
    R = np.concatenate([U[:, low].real, U[:, low].imag], axis=1)
    Q, sv, _ = np.linalg.svd(R, full_matrices=False)
    Q = Q[:, sv > 1e-8]
    holes = [set(f) for f in m.F[60:]]
    X = np.zeros((m.n, N))
    for p, f in enumerate(holes):
        X[list(f), p] = 1.0
    Pr = Q @ (Q.T @ X)
    e, V = np.linalg.eigh(Pr.T @ Pr)
    O = Pr @ V @ np.diag(e ** -0.5) @ V.T
    h = O.T @ H @ O
    hh = h @ h
    Pv = np.array([B.ball.V[p] for p in B.ball.pent])
    D = Pv @ Pv.T
    nn = [abs(h[i, j]) for i, j in itertools.combinations(range(N), 2) if 0.3 < D[i, j] < 0.9]
    nnn = [abs(h[i, j]) for i, j in itertools.combinations(range(N), 2) if -0.9 <= D[i, j] <= 0.3]
    anti = [abs(h[i, j]) for i, j in itertools.combinations(range(N), 2) if D[i, j] < -0.9]
    fluxes = set()
    for i, j, k in itertools.combinations(range(N), 3):
        if all(0.3 < D[a, b] < 0.9 for a, b in ((i, j), (j, k), (i, k))):
            a, b, c = Pv[i], Pv[j], Pv[k]
            if np.dot(np.cross(b - a, c - a), a + b + c) < 0:
                j, k = k, j
            W = (1j * h[i, j]) * (1j * h[j, k]) * (1j * h[k, i])
            fluxes.add(str(complex(np.round(W / abs(W), 6))))
    hole_corners = sorted(set().union(*holes))
    return dict(n_low=int(low.sum()), eps=float(absev[0]), gap_ratio=float(absev[2 * 6] / absev[0]),
                h_squared=float(hh[0, 0]), h_squared_offdiag=float(np.abs(hh - np.diag(np.diag(hh))).max()),
                h_squared_diag_spread=float(np.ptp(np.diag(hh))),
                nn=dict(n=len(nn), min=min(nn), max=max(nn)), nnn=dict(n=len(nnn), min=min(nnn), max=max(nnn)),
                antipodal_max=max(anti), triangle_fluxes=sorted(fluxes),
                weight_on_hole_corners=float((Q ** 2).sum(1)[hole_corners].sum() / Q.shape[1]),
                hole_corner_share=len(hole_corners) / m.n)


def analyse(verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    out = {}
    out["rings"] = {L: {str(k): v for k, v in ring_energies(L).items()} for L in range(3, 15)}

    B = Ball()
    zero = (0,) * N
    m = B.model(zero)
    out["graph"] = dict(V=m.n, E=len(m.edges), F=len(m.F), euler=m.n - len(m.edges) + len(m.F),
                        hat_lengths=dict(collections.Counter(map(int, m.L[:60]))),
                        pentagon_lengths=dict(collections.Counter(map(int, m.L[60:]))))
    w0 = lieb_sector(m.L)
    E0 = m.energy(w0)
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(40):
        w = np.concatenate([rng.choice([1, 3], 60), rng.choice([0, 2], 12)])
        e = m.energy(w)
        if e is None:
            w[60] ^= 2
            e = m.energy(w)
        rand.append(e)
    conj = max(abs(m.energy(w) - m.energy((-w) % 4)) for w in
               [np.concatenate([rng.choice([1, 3], 60), rng.choice([0, 2], 12)]) for _ in range(10)] if m.energy(w) is not None)
    fe = [set((min(a, b), max(a, b)) for a, b in zip(f, f[1:] + f[:1])) for f in m.F]
    adj, apart = [], []
    for i, j in itertools.combinations(range(60), 2):
        w = w0.copy()
        w[i] = w[j] = 3
        (adj if fe[i] & fe[j] else apart).append(m.energy(w) - E0)
    pent = []
    for i, j in itertools.combinations(range(60, 72), 2):
        w = w0.copy()
        w[i] = w[j] = 2
        pent.append(m.energy(w) - E0)
    out["unflipped"] = dict(E_uniform=E0, E_uniform_conjugate=m.energy(lieb_sector(m.L, -1)),
                            random_sectors=dict(min=min(rand), mean=float(np.mean(rand)), max=max(rand)),
                            conjugation_max_difference=conj,
                            two_hats_reversed_adjacent=dict(n=len(adj), min=min(adj), mean=float(np.mean(adj)), max=max(adj)),
                            two_hats_reversed_apart=dict(n=len(apart), min=min(apart), mean=float(np.mean(apart)), max=max(apart)),
                            two_pentagons_to_minus_one=dict(min=min(pent), max=max(pent)))
    say("unflipped ball: V %d, E %d, F %d; E0 = %.6f (uniform chirality), random sectors >= %.4f" % (m.n, len(m.edges), len(m.F), E0, min(rand)))

    m1 = B.model((1,) + (0,) * (N - 1))
    out["one_ring_flipped"] = dict(hat_lengths=dict(collections.Counter(map(int, m1.L[:60]))),
                                   pentagon_lengths=dict(collections.Counter(map(int, m1.L[60:]))))

    perms = RB.rotation_perms(B.ball, B.fl, B.T0, B.rings, B.P)
    reps = collections.Counter(min(tuple(b[p[i]] for i in range(N)) for p in perms)
                               for b in itertools.product((0, 1), repeat=N))
    rows = []
    for b, mult in sorted(reps.items()):
        e, defect, mb = B.ground(b)
        n = sum(b)
        nadj = sum(1 for i, j in B.edges if b[i] and b[j])
        rows.append(dict(bits=list(b), multiplicity=mult, n=n, n_adj=nadj, V=mb.n, odd_faces=int((mb.L % 2).sum()),
                         E0=e, defect=defect))
    out["orbits"] = rows
    out["low_modes"] = low_modes(B)
    X = np.array([[1, r["n"], r["n_adj"], r["n_adj"] % 2] for r in rows], float)
    y = np.array([r["E0"] for r in rows])
    sw = np.sqrt([r["multiplicity"] for r in rows])
    c = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    out["fit"] = dict(const=c[0], n=c[1], n_adj=c[2], n_adj_odd=c[3], max_residual=float(np.abs(X @ c - y).max()),
                      spread=float(y.max() - y.min()), heisenberg_J=c[2] / 3)
    say("E0 = %.4f %+.4f n %+.4f n_adj %+.4f [n_adj odd]; max residual %.4f of a spread %.2f; J = %.4f"
        % (c[0], c[1], c[2], c[3], out["fit"]["max_residual"], out["fit"]["spread"], c[2] / 3))
    return out


def run_tests():
    r = analyse(verbose=False)
    for L, d in r["rings"].items():
        best = min(d, key=d.get)
        if L % 2 == 0:
            assert complex(best) == complex(-(-1) ** (L // 2)), (L, d)
        else:
            assert len(d) == 2 and abs(complex(best).imag) == 1 and abs(max(d.values()) - min(d.values())) < 1e-12, (L, d)
    print("1. rings of L Majoranas: the lowest flux is W = -(-1)^(L/2) for even L (L = 4 .. 14); +i and -i tie for odd L")
    g = r["graph"]
    assert g["euler"] == 2 and g["hat_lengths"] == {13: 60} and g["pentagon_lengths"] == {10: 12}
    u = r["unflipped"]
    assert u["E_uniform"] < u["random_sectors"]["min"] and abs(u["E_uniform"] - u["E_uniform_conjugate"]) < 1e-9
    assert u["conjugation_max_difference"] < 1e-9
    assert u["two_hats_reversed_adjacent"]["min"] > 0 and u["two_hats_reversed_apart"]["min"] > 0
    assert u["two_hats_reversed_adjacent"]["mean"] < u["two_hats_reversed_apart"]["mean"]
    assert u["two_pentagons_to_minus_one"]["min"] > 5 * u["two_hats_reversed_apart"]["max"]
    print("2. unflipped ball (V %d, E %d, F %d, 13-gon hats, 10-gon holes): uniform chirality %.4f, below 40 random sectors"
          " (>= %.4f); E(w) = E(-w); every two-hat reversal costs (adjacent %.4f < apart %.4f on average); pentagons stiff (%.3f)"
          % (g["V"], g["E"], g["F"], u["E_uniform"], u["random_sectors"]["min"], u["two_hats_reversed_adjacent"]["mean"],
             u["two_hats_reversed_apart"]["mean"], u["two_pentagons_to_minus_one"]["min"]))
    o = r["one_ring_flipped"]
    assert o["hat_lengths"] == {13: 55, 14: 5} and o["pentagon_lengths"] == {5: 1, 10: 11}
    print("3. one ring flipped: its 5 hats become 14-gons and its hole a 5-gon; the odd face moves onto the cone point")
    rows = r["orbits"]
    assert len(rows) == 96 and sum(x["multiplicity"] for x in rows) == 4096
    assert all(x["V"] == 380 - x["n_adj"] for x in rows)
    assert all(x["odd_faces"] == 60 - 4 * x["n"] + 2 * x["n_adj"] for x in rows)
    assert all((x["defect"] is not None) == (x["n_adj"] % 2 == 1) for x in rows)
    nf = sum(x["multiplicity"] for x in rows if x["defect"] is not None)
    print("4. all 4096 tilings: V = 380 - n_adj, odd faces = 60 - 4n + 2 n_adj, and the uniform chirality is forbidden"
          " exactly when n_adj is odd (%d tilings; the forced defect is one reversed hat in %d of %d orbits)"
          % (nf, sum(1 for x in rows if x["defect"] and x["defect"][0] == "hat"), sum(1 for x in rows if x["defect"])))
    f = r["fit"]
    assert f["max_residual"] < 0.05 and 0.30 < f["n_adj"] < 0.40 and f["spread"] > 9
    print("5. E0 = %.3f %+.4f n %+.4f n_adj %+.4f [n_adj odd], max residual %.3f of %.2f; on the 132 singlets an"
          " antiferromagnetic Heisenberg model on the icosahedron with J = %.4f" % (f["const"], f["n"], f["n_adj"], f["n_adj_odd"],
                                                                                    f["max_residual"], f["spread"], f["heisenberg_J"]))
    lm = r["low_modes"]
    assert lm["n_low"] == 12 and lm["gap_ratio"] > 2.5
    assert abs(lm["h_squared"] + lm["eps"] ** 2) < 1e-9 and lm["h_squared_offdiag"] < 1e-12 and lm["h_squared_diag_spread"] < 1e-12
    assert len(lm["triangle_fluxes"]) == 1 and lm["nn"]["max"] - lm["nn"]["min"] < 1e-9 and lm["antipodal_max"] < 1e-4 * lm["nn"]["max"]
    print("6. unflipped ball: exactly 12 Majorana modes at |eps| = %.4f below a gap (x%.2f). In the basis of the 12 cone points"
          " h^2 = -eps^2 I and every one of the 20 icosahedron triangles has flux %s, as in the level-2 model of Stage 9c;"
          " but second neighbours hop %.2f as strongly as first, and the modes are spread (%.2f of their weight on the hole"
          " corners, which are %.2f of all corners)" % (lm["eps"], lm["gap_ratio"], lm["triangle_fluxes"][0],
                                                      lm["nnn"]["max"] / lm["nn"]["max"], lm["weight_on_hole_corners"], lm["hole_corner_share"]))
    print("all tests passed")
    return r


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = r["orbits"]
    f = r["fit"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), dpi=140)
    Ls = list(range(3, 15))
    for L in Ls:
        d = r["rings"][L]
        if L % 2 == 0:
            lo, hi = sorted(d.values())
            ax[0].bar(L, (hi - lo), color="#3498db" if complex(min(d, key=d.get)).real > 0 else "#e67e22")
        else:
            ax[0].bar(L, 0.0, color="#999999")
    ax[0].set_xlabel("ring length L")
    ax[0].set_ylabel("energy gained by the better flux")
    ax[0].set_title("(a) Lieb's rule on a ring: W = +1 (blue) at L = 2 mod 4,\nW = -1 (orange) at L = 0 mod 4, no preference at odd L", fontsize=10)
    for k, col in (("adjacent", "#e67e22"), ("apart", "#3498db")):
        u = r["unflipped"]["two_hats_reversed_" + k]
        ax[1].bar(k, u["mean"], yerr=[[u["mean"] - u["min"]], [u["max"] - u["mean"]]], color=col, capsize=6)
    pm = r["unflipped"]["two_pentagons_to_minus_one"]
    ax[1].bar("two pentagons\nto -1", pm["min"], color="#c0392b")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("energy above the uniform chirality")
    ax[1].set_title("(b) unflipped ball: reversing two hats (soft, ferromagnetic)\nagainst two pentagons (stiff)", fontsize=10)
    resid = [x["E0"] - f["const"] - f["n"] * x["n"] - f["n_adj_odd"] * (x["n_adj"] % 2) for x in rows]
    nadj = [x["n_adj"] for x in rows]
    col = ["#c0392b" if x["defect"] else "#0f9d58" for x in rows]
    ax[2].scatter(nadj, resid, c=col, s=[8 + 2 * np.sqrt(x["multiplicity"]) * 4 for x in rows], alpha=0.8)
    xs = np.array([0, max(nadj)])
    ax[2].plot(xs, f["n_adj"] * xs, "k--", lw=0.8)
    ax[2].set_xlabel("n_adj  (icosahedron edges with both rings flipped)")
    ax[2].set_ylabel("E0 - const - (n term) - (defect term)")
    ax[2].set_title("(c) 96 orbits of the 4096 tilings: slope %.3f per adjacent pair;\nred: n_adj odd, uniform chirality forbidden" % f["n_adj"], fontsize=10)
    for a in ax:
        a.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    r = run_tests()
    if "--tests" not in sys.argv:
        json.dump(r, open(os.path.join(HERE, "corner_majorana.json"), "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
        figure(r, os.path.join(HERE, "figures", "corner_majorana.png"))
        print("-> corner_majorana.json, figures/corner_majorana.png")
