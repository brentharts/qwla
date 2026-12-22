#!/usr/bin/env python3
"""
Does hindsight sharpen what is known about a pair qubit?  (HINDSIGHT.md)

Four pair qubits of a tier evolve under the network's own Hamiltonian, H = -J sum X_p + kappa sum W_pq Z_p Z_q
(tri_spectre_qc.py, flow defaults), while Z_p and X_p of every pair are watched weakly and continuously at rate k.
The record of each watched operator A over a step dt is dY = 2 sqrt(eta k) <A> dt + dW; a share 1 - eta of the
information is lost, which only dephases. At a time t one pair is really measured, Z or X, and two guesses about the
outcome are scored:

  forward     from the record before t:            P(a) = Tr(P_a rho)
  hindsight   from the records before and after t: P(a) = Tr(P_a rho P_a E) / sum_b Tr(P_b rho P_b E)

with E the effect matrix of the later record (Gammelmark, Julsgaard and Moelmer, "Past quantum states",
arXiv:1305.0681; the experiment that prompted this is Li et al., arXiv:2611.08104). Here Tr(P_a rho P_a E) is obtained
by pushing P_a rho P_a forward through the later record, which is the same number.

The yardstick. For any state of a qubit <Z>^2 + <X>^2 <= 1, so for a forward guess Var Z + Var X >= 1, whatever the
record: this is the uncertainty limit on predictions. Each variance is that of a guess about a +-1 outcome, 1 - <A>^2,
averaged over runs. Z and X are never measured in the same run.

Controls: the same runs with the later record swapped for that of another run; and the record not read at all.
Every guess is also scored against the outcome that was drawn, mean (a - <A>)^2, which equals the claimed variance if
and only if the guess is honest.

Usage: python3 hindsight_pairs.py [--runs 4000] [--tests] [--figure]       (figure and table: about 5 minutes)
Writes hindsight_pairs.json and, with --figure, figures/hindsight_pairs.png.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
N = 4
BITS = (np.arange(1 << N)[:, None] >> (N - 1 - np.arange(N))) & 1          # qubit 0 is the first bit, as in state.py
SZ = 1.0 - 2.0 * BITS                                                       # (16, 4): Z_p of each basis state
HAD = np.array([[(-1) ** int(np.sum(a * b)) for b in BITS] for a in BITS]) / 2 ** (N / 2)
FLIPS = (BITS[:, None] != BITS[None]).sum(2)                                # number of differing bits of |s><s'|


def tier(generation=2):
    """W, J and kappa of a tier of the network at the flow defaults."""
    from pair_hamiltonian import flow_parameters
    from quantumspectremodel import assign_qubits_to_patch, build_substitution_tier, pair_couplings
    patch = build_substitution_tier(generation)
    assign_qubits_to_patch(patch, max_qubits=N)
    fp = flow_parameters(0.0)
    return pair_couplings(patch), fp.J, fp.kappa


def hamiltonian(W, J, kappa):
    H = np.diag(kappa * np.einsum("sp,pq,sq->s", SZ, np.triu(W, 1), SZ)).astype(float)
    for p in range(N):
        H[np.arange(16), np.arange(16) ^ (1 << (N - 1 - p))] -= J
    return H


class Watch:
    """The watched dynamics of a batch of density matrices (runs, 16, 16), or of state vectors (runs, 16) if eta = 1."""

    def __init__(self, W, J, kappa, k, eta=1.0, dt=0.05, watch_x=True):
        w, v = np.linalg.eigh(hamiltonian(W, J, kappa))
        self.U = (v * np.exp(-1j * w * dt)) @ v.T
        self.k, self.eta, self.dt, self.watch_x = k, eta, dt, watch_x
        self.pure = eta == 1.0
        self.loss = np.exp(-2.0 * (1.0 - eta) * k * dt * FLIPS)            # unread share of the watching

    def turn(self, r, M):
        return r @ M.T if self.pure else M @ r @ M.conj().T

    def populations(self, r):
        return np.abs(r) ** 2 if self.pure else np.einsum("nii->ni", r).real

    def kick(self, r, dY):
        """Condition on dY (runs, 4) of the four commuting Z_p. Exact for finite dt, since Z^2 = 1. Not normalised."""
        g = np.exp(math.sqrt(self.eta * self.k) * dY @ SZ.T)
        return r * g if self.pure else r * g[:, :, None] * g[:, None, :] * self.loss

    def draw(self, r, rng):
        """A record increment with its true probability given r: pick a basis state, then add the noise."""
        P = self.populations(r).cumsum(1)
        s = (P < rng.random((len(r), 1)) * P[:, -1:]).sum(1)
        return 2 * math.sqrt(self.eta * self.k) * SZ[s] * self.dt + math.sqrt(self.dt) * rng.standard_normal((len(r), N))

    def weight(self, r):
        return self.populations(r).sum(1)

    def scale(self, r, w):
        return r / (np.sqrt(w)[:, None] if self.pure else w[:, None, None])

    def step(self, r, rng=None, record=None):
        """One step. Draws the record if rng is given, else follows `record`. Returns r (not normalised) and the record."""
        r = self.turn(r, self.U)
        z = self.draw(r, rng) if record is None else record[0]
        r = self.kick(r, z)
        x = None
        if self.watch_x:
            r = self.turn(r, HAD)
            x = self.draw(r, rng) if record is None else record[1]
            r = self.turn(self.kick(r, x), HAD)
        return r, (z, x)

    def start(self, runs):
        r = np.zeros((runs, 16) if self.pure else (runs, 16, 16), complex)
        r[(slice(None),) + (0,) * (r.ndim - 1)] = 1.0                       # |0000>, as the network starts
        return r

    def project(self, r, obs, p, a):
        """P_a r P_a for A = Z_p or X_p; a (runs,) of +-1."""
        if obs == "X":
            r = self.turn(r, HAD)
        m = (SZ[:, p][None] == a[:, None]).astype(float)
        r = r * m if self.pure else r * m[:, :, None] * m[:, None, :]
        return self.turn(r, HAD) if obs == "X" else r


def experiment(sys_, obs, p, runs, rng, before=8.0, after=8.0):
    """Runs with one real measurement of A = obs_p at t = before. Returns outcome and the guesses <A> of each kind."""
    r = sys_.start(runs)
    for _ in range(round(before / sys_.dt)):
        r, _ = sys_.step(r, rng)
        r = sys_.scale(r, sys_.weight(r))
    one = np.ones(runs)
    branch = [sys_.project(r, obs, p, s * one) for s in (1, -1)]
    w = np.array([sys_.weight(b) for b in branch])                          # Tr(P_a rho)
    a = np.where(rng.random(runs) * w.sum(0) < w[0], 1.0, -1.0)
    true = np.where((a > 0).reshape((-1,) + (1,) * (r.ndim - 1)), branch[0], branch[1])
    true = sys_.scale(true, sys_.weight(true))
    other = [b.copy() for b in branch]
    for _ in range(round(after / sys_.dt)):
        true, rec = sys_.step(true, rng)
        true = sys_.scale(true, sys_.weight(true))
        swapped = tuple(None if x is None else np.roll(x, 1, axis=0) for x in rec)     # the next run's later record
        for bb, rr in ((branch, rec), (other, swapped)):
            for i in range(2):
                bb[i] = sys_.step(bb[i], record=rr)[0]
            c = sys_.weight(bb[0]) + sys_.weight(bb[1])
            for i in range(2):
                bb[i] = sys_.scale(bb[i], c)                                # common factor: only the ratio matters
    mean = lambda u, v: (u - v) / (u + v)
    return dict(a=a, forward=mean(*w), hindsight=mean(*(sys_.weight(b) for b in branch)), swapped=mean(*(sys_.weight(b) for b in other)),
                unread=np.full(runs, float(mean(*w).mean())))


KINDS = ("forward", "hindsight", "swapped", "unread")


def variances(par, k, runs, seed, eta=1.0, watch_x=True, dt=0.05):
    """Var Z + Var X, claimed by each guess and scored on the outcomes, averaged over the four pairs."""
    sys_ = Watch(*par, k=k, eta=eta, dt=dt, watch_x=watch_x)
    rng = np.random.default_rng(seed)
    out = {m: dict(claimed=0.0, scored=0.0, var=0.0) for m in KINDS}
    for obs in "ZX":
        c, s = {m: [] for m in KINDS}, {m: [] for m in KINDS}
        for p in range(N):
            e = experiment(sys_, obs, p, runs // N, rng)
            for m in KINDS:
                c[m].append(1 - e[m] ** 2); s[m].append((e["a"] - e[m]) ** 2)
        for m in KINDS:
            S = np.concatenate(s[m])
            out[m][obs] = float(np.mean(np.concatenate(c[m])))
            out[m]["claimed"] += out[m][obs]; out[m]["scored"] += float(S.mean()); out[m]["var"] += float(S.var() / len(S))
    for m in KINDS:
        out[m]["scored_se"] = math.sqrt(out[m].pop("var"))
    return out


# ------------------------------------------------------------------------------------------------ checks
def run_tests(par):
    from tri_spectre_qc import exact_expectation_z
    W, J, kappa = par
    # 1  unwatched, the evolution is that of tri_spectre_qc
    s = Watch(*par, k=0.0); r = s.start(1); rng = np.random.default_rng(0)
    for _ in range(40):
        r, _ = s.step(r, rng)
    assert np.allclose(np.abs(r[0]) ** 2 @ SZ, exact_expectation_z(W, J, kappa, 2.0), atol=1e-9)
    # 2  averaged over runs, watching at rate k is dephasing: the Lindblad equation, whatever eta
    from scipy.linalg import expm
    H = hamiltonian(*par); I = np.eye(16); L = -1j * (np.kron(H, I) - np.kron(I, H.T))
    for p in range(N):
        Zp = np.diag(SZ[:, p]); Xp = HAD @ Zp @ HAD
        for A in (Zp, Xp):
            L = L + 0.3 * (np.kron(A, A.T) - np.eye(256))
    ref = (expm(L * 2.0)[:, 0]).reshape(16, 16)
    for eta, n in ((1.0, 20000), (0.5, 4000)):
        s = Watch(*par, k=0.3, eta=eta, dt=0.02); r = s.start(n)
        for _ in range(100):
            r, _ = s.step(r, rng); r = s.scale(r, s.weight(r))
        m = s.populations(r) @ SZ; mean, se = m.mean(0), m.std(0) / n ** 0.5
        assert np.all(np.abs(mean - np.diag(ref).real @ SZ) < 4 * se + 5e-3), (eta, mean, np.diag(ref).real @ SZ)
    # 3  pushing P_a rho P_a forward equals Tr(P_a rho P_a E) with E pulled back through the same record
    s = Watch(*par, k=0.4, eta=0.7); r = s.start(3)
    for _ in range(30):
        r, _ = s.step(r, rng); r = s.scale(r, s.weight(r))
    b = s.project(r, "X", 1, np.ones(3)); recs = []; t = r
    for _ in range(30):
        t, rec = s.step(t, rng); t = s.scale(t, s.weight(t)); recs.append(rec)
    f = b
    for rec in recs:
        f, _ = s.step(f, record=rec)
    E = np.broadcast_to(np.eye(16, dtype=complex), (3, 16, 16)).copy()
    for z, x in reversed(recs):                                             # the adjoint of each part, in reverse order
        E = s.turn(s.kick(s.turn(E, HAD), x), HAD)
        E = s.kick(E, z)
        E = s.U.conj().T @ E @ s.U
    lhs, rhs = s.weight(f), np.einsum("nij,nji->n", b, E).real
    assert np.allclose(lhs, rhs, rtol=1e-9), (lhs, rhs)
    # 4  a forward guess obeys the limit in every single run
    s = Watch(*par, k=1.0); r = s.start(500)
    for _ in range(160):
        r, _ = s.step(r, rng); r = s.scale(r, s.weight(r))
    z = np.abs(r) ** 2 @ SZ; x = np.abs(r @ HAD.T) ** 2 @ SZ
    assert (z ** 2 + x ** 2).max() <= 1 + 1e-9
    print("hindsight_pairs: all tests passed")


# ------------------------------------------------------------------------------------------------ figure
def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    look = dict(unread=("#767676", ":", "v", "record not read"), swapped=("#E69F00", "-.", "s", "hindsight from the wrong run"),
                forward=("#0072B2", "--", "D", "forward: earlier record only"), hindsight=("#D55E00", "-", "o", "hindsight: earlier and later record"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True, layout="constrained")
    for a, rows, key in ((ax, res["rate_scan"], "k_over_J"), (bx, res["efficiency_scan"], "eta")):
        a.axhspan(0, 1, color="#EFF3F7", lw=0, zorder=0); a.axhline(1, color="0.4", lw=0.8, zorder=1)
        x = [r[key] for r in rows]
        for m in ("unread", "swapped", "forward", "hindsight"):
            col, ls, mk, lab = look[m]
            a.plot(x, [r[m]["claimed" if m in ("forward", "hindsight") else "scored"] for r in rows], color=col, ls=ls, lw=1.6, zorder=2)
            a.errorbar(x, [r[m]["scored"] for r in rows], yerr=[2 * r[m]["scored_se"] for r in rows], fmt=mk, ms=4.5, color=col, lw=1, zorder=3, label=lab)
    ax.set_xscale("log"); t = [0.1, 0.3, 1, 3, 10]; ax.set_xticks(t); ax.set_xticklabels([str(v) for v in t]); ax.minorticks_off()
    ax.set_ylim(0, 2.25); ax.set_ylabel("Var Z + Var X of the guess")
    ax.text(0.98, 0.03, "below the limit on predictions", transform=ax.transAxes, fontsize=8.5, color="0.3", ha="right")
    ax.set_xlabel("watching rate k, in units of the tunnelling J"); ax.set_title("a   how closely the pairs are watched (nothing lost)")
    bx.set_xlabel("share of the record that is kept, η"); bx.set_title(f"b   how much of the record is kept (k = {res['efficiency_scan'][0]['k_over_J']:g} J)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=2)
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=4000, help="runs per point and per observable")
    ap.add_argument("--tests", action="store_true"); ap.add_argument("--figure", action="store_true")
    ap.add_argument("--out", default=HERE, help="folder that holds figures/")
    a = ap.parse_args()
    par = tier()
    if a.tests:
        run_tests(par)
    J = par[1]
    res = dict(J=J, kappa=par[2], runs=a.runs, rate_scan=[], efficiency_scan=[])
    show = lambda r: "  ".join(f"{m} {r[m]['claimed']:.3f}/{r[m]['scored']:.3f}+-{r[m]['scored_se']:.3f}" for m in KINDS)
    for i, x in enumerate((0.1, 0.2, 0.5, 1, 2, 5, 10)):
        r = dict(k_over_J=x, **variances(par, x * J, a.runs, seed=i, dt=0.05 if x < 5 else 0.025)); res["rate_scan"].append(r)
        print(f"k/J {x:5g}  {show(r)}", flush=True)
    r = dict(k_over_J=2, **variances(par, 2 * J, a.runs, seed=20, watch_x=False)); res["Z_only"] = r
    print(f"Z only   {show(r)}", flush=True)
    for i, e in enumerate((0.05, 0.2, 0.4, 0.6, 0.8, 1.0)):
        r = dict(eta=e, k_over_J=2, **variances(par, 2 * J, a.runs // (1 if e == 1 else 2), seed=40 + i, eta=e, dt=0.05)); res["efficiency_scan"].append(r)
        print(f"eta {e:4g}  {show(r)}", flush=True)
    json.dump(res, open(os.path.join(HERE, "hindsight_pairs.json"), "w"), indent=1)
    if a.figure:
        os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
        figure(res, os.path.join(a.out, "figures", "hindsight_pairs.png"))


if __name__ == "__main__":
    main()
