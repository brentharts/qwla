#!/usr/bin/env python3
"""
Stage 11 of ROADMAP_QUANTUM_GRAVITY.md: the seam ledger.  What the cone-point bookkeeping of Stage 7 says when one
pentagon of the Hat Trick ball is cut out and glued into a pentagonal gap of the wrapped Spectre patch
(`brentharts/spectre`, `SPECTRE_BALL_CYLINDER.md`).  Notes: `SEAM_CONES.md`.

Set-up.  Wrapping the k = 3 patch on a cylinder encloses gaps; the first gap with five corners is a flat pentagon with
interior angles `alpha_i` (multiples of 30 degrees).  The ball face has interior angles `beta` (120 degrees in the flat
model of Stage 7, 108.99 on the relaxed ball).  After gluing, the surface around seam corner `i` consists of what
surrounds the gap, `360 - alpha_i`, and what surrounds the ball face, `360 - beta`, so

    cone angle  = 720 - alpha_i - beta,      deficit  d_i = alpha_i + beta - 360.

Facts checked here (no spectre or ballgen code needed except for the Hat Trick ledger, via `cone_ledger.py`):
  * Sum of the d_i over any flat pentagon is 5 beta - 1260, i.e. -660 for beta = 120 (and -715.05 for 108.99).  **Exact**
  * Together with the 11 remaining cone points of the ball (11 x 60 = 660) the total is 0 = 2 pi chi of an annulus.  **Exact**
  * d_i is negative for alpha_i < 240, zero at 240 (smooth), positive for alpha_i > 240: a reflex gap corner can
    be a positive cone.                                                                                         **Exact**
  * The Stage 9g closure test `A + B <= 360` (A, B boundary angles of the two patches, here 360 - alpha, 360 - beta) is
    the statement d >= 0.  Every corner of a convex gap fails it.                                              **Exact**
  * Over the pentagons found for k = 2 to 5 (`seam_gap_by_k.json`, a sweep, **Counted**) every corner angle is a
    multiple of 30 degrees, so every d_i is a multiple of 30 at beta = 120.

    python3 seam_ledger.py --tests-only
    python3 seam_ledger.py                     # table of deficit against gap angle, the k table, writes seam_ledger.json
    python3 seam_ledger.py --figure            # also writes figures/seam_deficit.png
"""
import json
import math
import os
import random
import sys

BETA_FLAT = 120.0
BETA_RELAXED = 108.99            # Hat Trick ball after relaxation (spectre: spectre_ball_glue.py, summary)
HERE = os.path.dirname(os.path.abspath(__file__))


def seam_deficit(alpha, beta=BETA_FLAT):
    """Deficit (degrees) at a seam corner with gap angle alpha and ball-face angle beta."""
    return alpha + beta - 360.0


def seam_cone_angle(alpha, beta=BETA_FLAT):
    return 720.0 - alpha - beta


def pentagon_sum(alphas, beta=BETA_FLAT):
    return sum(seam_deficit(a, beta) for a in alphas)


def closes_in_9g(alpha, beta=BETA_FLAT):
    """Stage 9g condition at one vertex: A + B <= 360 with A = 360 - alpha, B = 360 - beta."""
    return (360.0 - alpha) + (360.0 - beta) <= 360.0 + 1e-9


def annulus_total(beta=BETA_FLAT, n_other=11, other_deficit=60.0, alphas=(120, 90, 120, 90, 120)):
    """Seam deficits plus the remaining cone points of the ball.  Zero for beta = 120."""
    return pentagon_sum(alphas, beta) + n_other * other_deficit


def gap_table(path=None):
    with open(path or os.path.join(HERE, "seam_gap_by_k.json")) as f:
        return json.load(f)


def classify(table):
    """Counts over every recorded gap window: convex or reflex, deficit signs at beta = 120, 9g failures."""
    out = {"windows": 0, "convex": 0, "angle_multiple_of_30": True, "angle_sum_540": True,
           "deficit_negative": 0, "deficit_zero": 0, "deficit_positive": 0, "per_k": {}}
    for k, rec in table.items():
        n = 0
        for w in rec["windows"]:
            n += 1
            out["windows"] += 1
            out["convex"] += bool(w["convex"])
            out["angle_multiple_of_30"] &= all(a % 30 == 0 for a in w["angles"])
            out["angle_sum_540"] &= sum(w["angles"]) == 540
            for a in w["angles"]:
                d = seam_deficit(a)
                out["deficit_negative" if d < 0 else "deficit_zero" if d == 0 else "deficit_positive"] += 1
        out["per_k"][k] = n
    return out


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
def test_deficit_formula_and_table():
    assert [seam_deficit(a) for a in (30, 60, 90, 120, 150, 180, 240, 270)] == [-210, -180, -150, -120, -90, -60, 0, 30]
    assert seam_cone_angle(120) == 480 and seam_cone_angle(90) == 510
    assert abs(seam_cone_angle(90, BETA_RELAXED) - 521.01) < 1e-9
    assert abs(seam_deficit(120, BETA_RELAXED) + 131.01) < 1e-9 and abs(seam_deficit(90, BETA_RELAXED) + 161.01) < 1e-9


def test_pentagon_sum_is_minus_660_for_any_flat_pentagon():
    rng = random.Random(3)
    for _ in range(200):
        cuts = sorted(rng.uniform(0, 540) for _ in range(4))
        a = [cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], cuts[3] - cuts[2], 540 - cuts[3]]
        assert abs(pentagon_sum(a) + 660) < 1e-9
        assert abs(pentagon_sum(a, BETA_RELAXED) - (5 * BETA_RELAXED - 1260)) < 1e-9
    assert abs(pentagon_sum([120, 90, 120, 90, 120], BETA_RELAXED) + 715.05) < 1e-9


def test_annulus_total_is_zero():
    assert annulus_total() == 0.0                     # 11 x 60 - 660 : chi = 0
    chi = (0 - 1) + (1 - 0)                           # cylinder minus a disc, plus (ball minus a disc, a disc), glued along a circle
    assert chi == 0


def test_sign_changes_at_240():
    assert seam_deficit(239.99) < 0 < seam_deficit(240.01) and seam_deficit(240) == 0 and seam_deficit(270) > 0


def test_9g_test_is_the_opposite_regime():
    for a in (30, 60, 90, 120, 150, 179):
        assert not closes_in_9g(a)                    # every corner of a convex gap fails A + B <= 360
    assert closes_in_9g(240) and closes_in_9g(270)
    for a in range(0, 361, 5):                        # closes_in_9g is exactly d >= 0
        assert closes_in_9g(a) == (seam_deficit(a) >= 0)


def test_recorded_gaps():
    c = classify(gap_table())
    assert c["windows"] >= 24 and c["angle_multiple_of_30"] and c["angle_sum_540"], c
    # in this sample the largest gap angle is 240: reflex corners give a smooth point, never a positive cone
    assert c["deficit_positive"] == 0 and c["deficit_zero"] > 0 and c["deficit_negative"] > c["deficit_zero"], c
    t = gap_table()
    assert t["3"]["windows"][0]["theta"] == 433.197 and t["3"]["windows"][0]["angles"] == [120, 90, 120, 90, 120]
    assert t["2"]["windows"][0]["angles"] != [120, 90, 120, 90, 120]       # first gap depends on k


def test_hat_trick_ledger_is_the_sphere_version():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import cone_ledger
    h = cone_ledger.hat_trick()
    assert h["deficits"] == [60] * 12 and h["ledger"] == 720                # sphere: 12 x 60
    assert h["ledger"] - 60 == -pentagon_sum([120, 90, 120, 90, 120])        # one pentagon removed: 660 = - seam sum


def run_tests():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} checks passed")


def main(argv):
    if "--tests-only" in argv:
        run_tests()
        return
    print("deficit at a seam corner against the gap angle (flat ball face, beta = 120; relaxed 108.99)")
    rows = []
    for a in (30, 60, 90, 120, 150, 180, 240, 270):
        rows.append({"alpha": a, "cone_angle": seam_cone_angle(a), "deficit": seam_deficit(a),
                     "deficit_relaxed": round(seam_deficit(a, BETA_RELAXED), 2), "passes_9g": closes_in_9g(a)})
        r = rows[-1]
        print(f"  alpha {a:4d}  cone {r['cone_angle']:6.1f}  deficit {r['deficit']:7.1f}  relaxed {r['deficit_relaxed']:8.2f}  9g {'pass' if r['passes_9g'] else 'fail'}")
    c = classify(gap_table())
    print("recorded gaps:", {k: v for k, v in c.items() if k != "per_k"}, c["per_k"])
    json.dump({"table": rows, "recorded_gaps": c}, open(os.path.join(HERE, "seam_ledger.json"), "w"), indent=1)
    if "--figure" in argv:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        al = list(range(0, 361, 5))
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(al, [seam_deficit(a) for a in al], label="flat face, $\\beta=120^\\circ$")
        ax.plot(al, [seam_deficit(a, BETA_RELAXED) for a in al], "--", label="relaxed face, $\\beta=108.99^\\circ$")
        ax.axhline(0, color="k", lw=.6); ax.axvline(240, color="grey", lw=.6, ls=":")
        for a in (90, 120):
            ax.plot([a], [seam_deficit(a)], "o", color="C3")
        ax.set_xlabel("gap corner angle $\\alpha$ (degrees)"); ax.set_ylabel("seam deficit $\\alpha+\\beta-360$ (degrees)")
        ax.set_title("Seam corners: deficit against gap angle (red: the k = 3 gap, 120/90)")
        ax.legend(); fig.tight_layout()
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "seam_deficit.png"), dpi=150)


if __name__ == "__main__":
    main(sys.argv[1:])
