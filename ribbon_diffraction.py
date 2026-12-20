#!/usr/bin/env python3
"""
The ribbon word is Sturmian; its diffraction; the pair sites along a ribbon.  (ROADMAP Stage 10h.)

The word a ribbon spells (Stages 9v, 10f) is a sequence over s (straight), x, y (the two turns). Read as turn/straight
it is a 0/1 sequence, and this script shows that it is a Sturmian (mechanical) word: balanced, factor complexity k + 1,
and every chain word of the network is a factor of the coding of ONE circle rotation,

    t_n = floor((n + 1) alpha + rho) - floor(n alpha + rho),        alpha = 0.3670068 +- 6e-7  (level 8),

whose slope is pinned by linear programming on every chain word (the constraints c_n <= n alpha + rho < c_n + 1,
c_n the number of turns among the first n letters, are feasible if and only if the word is mechanical). The slope is
consistent with  alpha = 2 - 2 sqrt6 / 3  (root of 3 alpha^2 - 12 alpha + 4 = 0), and the longest chain grows by
sqrt2 + sqrt3 per level, (sqrt2 + sqrt3)^2 = 5 + 2 sqrt6 per two levels, the fundamental unit of Q(sqrt6): the two
agree, as they must if the word is a fixed point of a substitution.

A Sturmian word has pure point diffraction, and the intensity of the turn indicator is known exactly:

    I_N(f) / N  ->  (sin(pi m alpha) / (pi m))^2     at  f = m alpha (mod 1),  m = 1, 2, ...

This is tested against  I_N(f) = |sum_n (t_n - mean) e^{-2 pi i f n}|^2 / N  of the longest chain word, with the
periodic, Fibonacci and shuffled words as controls at the same N, and the growth of the strongest peak with N
(exponent 1 for a Bragg peak, 0 for a continuous spectrum). The three-letter word (x against y) has complexity 2k + 3.

For the pair sites of Stage 3 (figure 3c: two spacings, no period) the diffraction of the site positions along the
ribbon axis, averaged over the active ribbons, is set against the same gaps in random order and against Poisson points.

Usage: python3 ribbon_diffraction.py [--level 7] [--tests] [--figure-only]    (level 7: 1 min, 1.1 GB; level 8: 20 min, 8 GB; level 6: 10 s)
Writes ribbon_diffraction.json and figures/ribbon_diffraction.png.
"""
import glob as _glob
import json
import math
import os
import pathlib
import re
import sys
from collections import Counter

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ribbon_network as RN  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

RNG = np.random.default_rng(20251219)
PHI = (1 + math.sqrt(5)) / 2
ALPHA_STAR = 2 - 2 * math.sqrt(6) / 3           # candidate slope, 3 a^2 - 12 a + 4 = 0
UNIT6 = 5 + 2 * math.sqrt(6)                    # (sqrt2 + sqrt3)^2
NFFT = 1 << 17


# ------------------------------------------------------------------------------------------- sequences
def turns(word):
    return np.frombuffer(word.encode(), dtype=np.uint8) != ord("s")


def fibonacci_word(n):
    """The Fibonacci (Sturmian) word as 0/1: 1 where floor((k+2)/phi) - floor((k+1)/phi) = 1 (density 1/phi)."""
    k = np.arange(n)
    return (np.floor((k + 2) / PHI) - np.floor((k + 1) / PHI)).astype(float)


def centred(word_or_array, kind="turn"):
    if isinstance(word_or_array, str):
        a = np.frombuffer(word_or_array.encode(), dtype=np.uint8)
        w = (a != ord("s")).astype(float) if kind == "turn" else (a == ord("x")).astype(float) - (a == ord("y")).astype(float)
    else:
        w = np.asarray(word_or_array, float)
    return w - w.mean()


def complexity(seq, kmax):
    return [len({seq[i:i + k] for i in range(len(seq) - k + 1)}) for k in range(1, kmax + 1)]


def slope_window(word, eps=1e-9):
    """Feasible slopes of a mechanical word reproducing the turn sequence: (lo, hi), or None if the word is not balanced."""
    t = turns(word).astype(int); N = len(t)
    c = np.concatenate([[0], np.cumsum(t)]); n = np.arange(N + 1)
    A = np.vstack([np.c_[-n, -np.ones(N + 1)], np.c_[n, np.ones(N + 1)]]); b = np.concatenate([-c, c + 1 - eps])
    lo = linprog([1, 0], A_ub=A, b_ub=b, bounds=[(0, 1), (None, None)], method="highs")
    hi = linprog([-1, 0], A_ub=A, b_ub=b, bounds=[(0, 1), (None, None)], method="highs")
    return (float(lo.x[0]), float(hi.x[0])) if lo.success and hi.success else None


def balance(word):
    """max over lengths k of (max - min) number of turns in a factor of length k (1 for a Sturmian word)."""
    t = turns(word).astype(int); c = np.concatenate([[0], np.cumsum(t)]); N = len(t)
    return int(max(np.ptp(c[k:] - c[:-k]) for k in range(1, N)))


# ------------------------------------------------------------------------------------------- diffraction
def spectrum(w, nfft=NFFT):
    """I(f) = |sum w_n e^{-2 pi i f n}|^2 / N on f in [0, 1/2]."""
    F = np.fft.rfft(w, nfft)
    return np.fft.rfftfreq(nfft), (np.abs(F) ** 2) / len(w)


def growth_exponent(w, steps=4):
    """Slope of log max_f I_N against log N over prefixes N, N/2, ..., N/2^(steps-1)."""
    N = len(w); Ns, Is = [], []
    for j in range(steps):
        n = N >> j
        f, I = spectrum(w[:n] - w[:n].mean())
        Ns.append(n); Is.append(float(max(I[(f >= 2.0 / n) & (f <= 0.5 - 1.0 / n)])))
    return float(np.polyfit(np.log(Ns), np.log(Is), 1)[0]), Ns, Is


def sturmian_peaks(alpha, M=6):
    """Predicted Bragg positions (folded to [0, 1/2]) and intensities per N of the turn indicator of a rotation coding."""
    out = []
    for m in range(1, M + 1):
        f = (m * alpha) % 1.0; f = min(f, 1 - f)
        out.append((m, f, (math.sin(math.pi * m * alpha) / (math.pi * m)) ** 2))
    return out


def measured_at(f, I, f0, N):
    """Peak of I within 1/N of f0."""
    sel = abs(f - f0) <= 1.0 / N
    i = np.flatnonzero(sel)[np.argmax(I[sel])]
    return float(f[i]), float(I[i])


# ------------------------------------------------------------------------------------------- pair sites (Stage 3)
def pair_sites():
    """Site centres along the ribbon axis of every active ribbon of the Stage 3 runs (as figure 3c)."""
    seen, out = set(), []
    for delta in ("0.03", "0.06"):
        p = os.path.join(HERE, "generic_phase_d%s_R60_tile.json" % delta)
        if not os.path.exists(p):
            continue
        for x in json.load(open(p))["rows"]:
            if not (x.get("pv") and x["pv"]["len_in"] > 10):
                continue
            key = (delta, x["phase"], x["sig"])
            if key in seen:
                continue
            seen.add(key)
            t = np.sort([a for a in x["pv"]["dest"] + x["pv"]["crea"] if a is not None])
            if len(t) > 5:
                g = np.split(t, np.where(np.diff(t) > 1.0)[0] + 1)
                out.append(np.array([a.mean() for a in g]))
    return out


def point_spectrum(c, ks):
    return np.abs(np.exp(-2j * np.pi * np.outer(ks, c)).sum(1)) ** 2 / len(c)


def site_diffraction(sites, nperm=200, kmax=1.2, dk=0.002):
    ks = np.arange(0, kmax + dk / 2, dk)
    wts = np.array([len(c) for c in sites], float)

    def avg(sets):
        return sum(point_spectrum(c, ks) * w for c, w in zip(sets, wts)) / wts.sum()
    data = avg(sites)
    perm, pois = np.empty((nperm, len(ks))), np.empty((nperm, len(ks)))
    for r in range(nperm):
        sets, psets = [], []
        for c in sites:
            g = np.diff(c); RNG.shuffle(g); sets.append(np.concatenate([[c[0]], c[0] + np.cumsum(g)]))
            psets.append(np.sort(RNG.uniform(c[0], c[-1], len(c))))
        perm[r] = avg(sets); pois[r] = avg(psets)
    sel = ks >= 0.05
    dmax = float(data[sel].max()); kstar = float(ks[sel][np.argmax(data[sel])])
    pmax, qmax = perm[:, sel].max(1), pois[:, sel].max(1)
    return dict(ks=ks, data=data, perm_mean=perm.mean(0), perm_hi=np.percentile(perm, 97.5, 0), pois_hi=np.percentile(pois, 97.5, 0),
                k_peak=kstar, spacing_peak=1 / kstar, I_peak=dmax, shuffled_max_mean=float(pmax.mean()), shuffled_max_sd=float(pmax.std()),
                p_shuffled=float(np.mean(pmax >= dmax)), poisson_max_mean=float(qmax.mean()), p_poisson=float(np.mean(qmax >= dmax)),
                ribbons=len(sites), sites=int(wts.sum()), gaps=int(wts.sum() - len(sites)))


# ------------------------------------------------------------------------------------------- figure
def figure(res, W, site):
    import matplotlib.pyplot as plt
    apply_figure_style(sizes=(9, 8, 7))
    N = len(W)
    WORD, FIB, SHUF, PER, SITE = "#D55E00", "#0072B2", "#999999", "#009E73", "#CC79A7"
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(wspace=0.55, hspace=0.65))
    f, Iw = spectrum(centred(W)); _, If = spectrum(centred(fibonacci_word(N)))
    sh = np.array(list(W)); RNG.shuffle(sh); _, Is = spectrum(centred("".join(sh)))
    _, Ip = spectrum(centred(("xss" * N)[:N]))
    ax = axs[0, 0]
    ax.plot(f, Ip / N, color=PER, lw=0.7, label="periodic xss")
    ax.plot(f, If / N, color=FIB, lw=0.7, label="Fibonacci")
    ax.set_xlim(0, 0.5); ax.set_ylabel("I(f) / N"); ax.set_xlabel("frequency f (per letter)")
    ax.set_ylim(0, 1.9 * max(Ip.max(), If.max()) / N)
    ax.set_title("Controls with Bragg peaks", loc="left"); ax.legend(loc="upper left")
    ax = axs[0, 1]
    for m, f0, I0 in sturmian_peaks(res["alpha_mid"], 6):
        ax.plot([f0, f0], [0, I0], color="k", lw=2.2, alpha=0.25, solid_capstyle="butt")
    ax.plot(f, Iw / N, color=WORD, lw=0.7)
    ax.set_xlim(0, 0.5); ax.set_xlabel("frequency f (per letter)")
    ax.set_ylim(0, 1.45 * Iw.max() / N)
    ax.set_title("Ribbon word, %d letters" % N, loc="left")
    ax.text(0.03, 0.95, "grey: Sturmian prediction", transform=ax.transAxes, ha="left", va="top", fontsize=7, color="#6B6B6B")
    ax = axs[0, 2]
    ax.plot(f, Is / N, color=SHUF, lw=0.7)
    ax.set_xlim(0, 0.5); ax.set_xlabel("frequency f (per letter)"); ax.set_ylim(axs[0, 1].get_ylim())
    ax.set_title("The same letters shuffled", loc="left")
    ax = axs[1, 0]
    for key, c, lab in (("word", WORD, "ribbon word"), ("fibonacci", FIB, "Fibonacci"), ("shuffled", SHUF, "shuffled")):
        g = res["growth"][key]
        ax.plot(g["N"], g["Imax"], "o-", color=c, ms=3, lw=1, label="%s %.2f" % (lab, g["exponent"]))
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("prefix length N"); ax.set_ylabel("max I(f)")
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ * 80)
    ax.set_title("Peak grows like N (slopes)", loc="left"); ax.legend(loc="upper left", fontsize=7)
    ax = axs[1, 1]
    sw = [(lv, rec) for lv, rec in sorted(res["slope_by_level"].items(), key=lambda kv: int(kv[0])) if int(lv) >= 4]
    for i, (lv, rec) in enumerate(sw):
        lo, hi = rec["window"]
        ax.plot([lo, hi], [i, i], color=WORD, lw=3, solid_capstyle="butt")
        ax.plot([(lo + hi) / 2], [i], ".", color=WORD, ms=3)
    ax.axvline(ALPHA_STAR, color="k", lw=0.6, ls="--")
    ax.set_yticks(range(len(sw))); ax.set_yticklabels(["L%s, N=%d" % (lv, rec["letters"]) for lv, rec in sw], fontsize=7)
    ax.set_ylim(-0.7, len(sw) - 0.3); ax.set_xlim(0.362, 0.376); ax.set_xticks([0.364, 0.368, 0.372])
    ax.set_xlabel("feasible slope alpha")
    ax.text(ALPHA_STAR + 3e-4, len(sw) - 0.55, "2 - 2 sqrt6 / 3", fontsize=7, va="center")
    ax.set_title("One slope at every level", loc="left")
    ax = axs[1, 2]
    m_ = site["ks"] >= 0.05; ks = site["ks"][m_]
    ax.fill_between(ks, 0, site["perm_hi"][m_], color="#DDDDDD", lw=0, label="gaps shuffled, 97.5%")
    ax.plot(ks, site["pois_hi"][m_], color=SHUF, lw=0.7, ls=":", label="Poisson, 97.5%")
    ax.plot(ks, site["data"][m_], color=SITE, lw=0.8, label="pair sites")
    ax.set_xlim(0.05, ks[-1]); ax.set_xlabel("frequency k (per unit length)"); ax.set_ylabel("I(k), ribbon mean")
    ax.set_ylim(0, 2.6 * site["data"][m_].max())
    ax.set_title("Pair sites: order only in gaps" if site["p_shuffled"] > 0.05 else "Pair sites: order beyond gaps", loc="left")
    ax.legend(loc="upper right", fontsize=7)
    for a in axs.ravel():
        a.margins(x=0.02)
    for a, l in zip(axs.ravel(), "abcdef"):
        panel_letter(a, l, dx=-0.22)
    out = os.path.join(HERE, "figures", "ribbon_diffraction.png")
    fig.savefig(out)
    try:
        check_figure(fig, out, final_width_in=7.2, min_pt=7)
    except Exception as e:  # older helpers
        print("check:", render_check(fig, final_width_in=7.2, min_pt=7), e)
    return out


# ------------------------------------------------------------------------------------------- main
def main():
    level = int(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 7
    if "--figure-only" in sys.argv:                      # redraw from ribbon_diffraction.json
        res = json.load(open(os.path.join(HERE, "ribbon_diffraction.json")))
        print("  figure:", figure(res, res["word"], site_diffraction(pair_sites())))
        return
    res = dict(level=level, alpha_star=ALPHA_STAR, unit_sqrt6=UNIT6, slope_by_level={}, longest_by_level={})
    words = None
    for lv in range(3, level + 1):
        n, succ, pred, units = RN.network(lv)
        D, ws = RN.chains(n, pred)
        long_ = [w for w in ws if len(w) >= 100] or ws[:1]
        wins = [slope_window(w) for w in long_]
        ok = [w for w in wins if w]
        rec = dict(mystics=n, letters=len(ws[0]), words_tested=len(long_), mechanical=len(ok),
                   window=[max(w[0] for w in ok), min(w[1] for w in ok)] if ok else None)
        res["slope_by_level"][str(lv)] = rec; res["longest_by_level"][str(lv)] = len(ws[0])
        print("level %d: %d Mystics; longest chain %d letters; %d chain words of >= 100 letters, %d mechanical; common slope window %s" % (
            lv, n, len(ws[0]), len(long_), len(ok), rec["window"]))
        if lv == level:
            words = ws
    W = words[0]; N = len(W)
    cnt = Counter(W)
    blocks = re.findall(r"ys{1,3}|xs{1,3}", W); bc = Counter(blocks)
    assert "".join(blocks) == W
    lo, hi = res["slope_by_level"][str(level)]["window"]
    res["alpha_window"] = [lo, hi]; res["alpha_mid"] = (lo + hi) / 2; res["alpha_star_inside"] = bool(lo <= ALPHA_STAR <= hi)
    res["letters"] = N; res["counts"] = dict(cnt); res["blocks"] = dict(bc); res["word"] = W
    res["balance"] = balance(W)
    res["complexity_turn"] = complexity("".join("1" if c != "s" else "0" for c in W), 20)
    res["complexity_xy"] = complexity(W, 20)
    L = [res["longest_by_level"][str(k)] for k in range(3, level + 1)]
    res["two_level_ratios"] = [L[i + 2] / L[i] for i in range(len(L) - 2)]
    print("longest word, level %d: %d letters, s %d x %d y %d; blocks %s" % (level, N, cnt["s"], cnt["x"], cnt["y"], dict(bc)))
    print("  balance of the turn sequence %d; complexity p(k), turn/straight: %s" % (res["balance"], res["complexity_turn"][:12]))
    print("  complexity p(k), three letters: %s" % res["complexity_xy"][:12])
    print("  slope window at level %d: [%.7f, %.7f], width %.1e; 2 - 2 sqrt6/3 = %.7f inside: %s" % (level, lo, hi, hi - lo, ALPHA_STAR, res["alpha_star_inside"]))
    print("  longest chain by level %s; two-level ratios %s; 5 + 2 sqrt6 = %.4f" % (L, ["%.3f" % r for r in res["two_level_ratios"]], UNIT6))
    # diffraction
    res["growth"] = {}
    for key, w in (("word", centred(W)), ("word_chirality", centred(W, "chir")), ("fibonacci", centred(fibonacci_word(N))),
                   ("shuffled", None), ("periodic", centred(("xss" * N)[:N]))):
        if key == "shuffled":
            ex = []
            for r in range(20):
                sh = np.array(list(W)); RNG.shuffle(sh); ex.append(growth_exponent(centred("".join(sh))))
            res["growth"][key] = dict(exponent=float(np.mean([e[0] for e in ex])), exponent_sd=float(np.std([e[0] for e in ex])), N=ex[0][1], Imax=list(np.mean([e[2] for e in ex], 0)))
        else:
            s, Ns, Is = growth_exponent(w)
            res["growth"][key] = dict(exponent=s, N=Ns, Imax=Is)
        print("  growth of max I_N with N, %-15s exponent %.2f   (max I at N = %d: %.2f)" % (key, res["growth"][key]["exponent"], N, res["growth"][key]["Imax"][0]))
    f, I = spectrum(centred(W))
    res["sturmian_peaks"] = []
    print("  Bragg peaks of the turn sequence against the Sturmian prediction (alpha = window midpoint):")
    for m, f0, I0 in sturmian_peaks(res["alpha_mid"], 6):
        fm, Im = measured_at(f, I, f0, N)
        res["sturmian_peaks"].append(dict(m=m, f_pred=f0, I_pred=I0 * N, f_meas=fm, I_meas=Im, ratio=Im / (I0 * N)))
        print("    m %d  f %.4f  predicted I %7.2f  measured f %.4f  I %7.2f  ratio %.3f" % (m, f0, I0 * N, fm, Im, Im / (I0 * N)))
    fF, IF = spectrum(centred(fibonacci_word(N)))
    res["fibonacci_peaks"] = []
    for m, f0, I0 in sturmian_peaks(1 / PHI, 4):
        fm, Im = measured_at(fF, IF, f0, N); res["fibonacci_peaks"].append(dict(m=m, ratio=Im / (I0 * N)))
    print("  the same for Fibonacci, m = 1..4, ratios %s" % ["%.3f" % r["ratio"] for r in res["fibonacci_peaks"]])
    # pair sites
    sites = pair_sites()
    site = site_diffraction(sites) if sites else None
    if site:
        print("  pair sites: %d ribbons, %d sites, %d gaps; strongest I(k) at k %.3f (spacing %.2f): %.2f; gaps shuffled: max %.2f +- %.2f, p = %.2f; Poisson: max %.2f, p = %.3f" % (
            site["ribbons"], site["sites"], site["gaps"], site["k_peak"], site["spacing_peak"], site["I_peak"], site["shuffled_max_mean"], site["shuffled_max_sd"],
            site["p_shuffled"], site["poisson_max_mean"], site["p_poisson"]))
        res["pair_sites"] = {k: v for k, v in site.items() if not isinstance(v, np.ndarray)}
    json.dump(res, open(os.path.join(HERE, "ribbon_diffraction.json"), "w"), indent=1)
    if "--no-figure" not in sys.argv and site:
        print("  figure:", figure(res, W, site))
    if "--tests" in sys.argv:
        assert set(bc) <= {"ys", "xss", "yss", "xs"} and bc.get("xs", 0) <= 1                       # three blocks, xs only at the end
        assert res["balance"] == 1 and res["complexity_turn"][:12] == list(range(2, 14))             # Sturmian: balanced, p(k) = k + 1
        for lv, rec in res["slope_by_level"].items():
            assert rec["mechanical"] == rec["words_tested"] and rec["window"] is not None             # every chain word mechanical, one slope
        assert res["alpha_star_inside"]
        assert res["growth"]["periodic"]["exponent"] > 0.95 and res["growth"]["fibonacci"]["exponent"] > 0.9   # the method sees Bragg peaks
        assert res["growth"]["shuffled"]["exponent"] < 0.4                                               # and none in noise
        assert res["growth"]["word"]["exponent"] > 0.9                                                   # the word has them
        assert all(abs(r["ratio"] - 1) < 0.1 for r in res["sturmian_peaks"][:2])                         # at the Sturmian intensity
        print("ribbon_diffraction: tests passed (three blocks; Sturmian turn sequence with one slope at every level; Bragg peaks at the Sturmian intensities)")


if __name__ == "__main__":
    main()
