#!/usr/bin/env python3
"""
Stage 12 of ROADMAP_QUANTUM_GRAVITY.md: the gauged joint model, the seam as a flux boundary, and hats at negative cone points.
Notes: `GAUGE_SEAM.md`.  The computations live in `spectre-monotile-py/research/toymodel_v13` (scripts `t13_*.py`, each with its own checks);
this file runs them from here, as `cone_ledger.py` does for ballgen.  Set SPECTRE_MONOTILE_DIR to a clone (default: a sibling directory).

    python3 gauge_seam.py --tests-only        # all checks of the thirteen scripts (about a minute and a half)
    python3 gauge_seam.py --list              # what each script checks

Labels as in the roadmap: **Exact**, **Counted**, **Negative**, **Hypothesis**.  Nothing here is a derivation of quantum gravity.
"""
import importlib
import os
import sys
import time

SCRIPTS = [
    ("t13_gauss", "S1", "Z2 vertex law as a Pauli algebra: 2^|E| states, the ring flip cannot be dressed on a closed sphere, the pair move can, a seam carries the flux"),
    ("t13_gauge_h", "S2", "which terms of the joint model commute with the law; the tau^z tau^z dipole does not; completeness of the gauge-invariant terms"),
    ("t13_entropy", "S3", "physical space = link fluxes; geometry-matter entropy = Shannon entropy; the area bound holds per charge sector only"),
    ("t13_seam", "S4", "octahedron minus a vertex: seam flux = charge parity, two flux sectors, string energies"),
    ("t13_level2", "S5", "the seam as a 12th spin-1/2 puncture: fusion counts, Heisenberg ground spin 1/2, an unpaired Majorana on the rim"),
    ("t13_register", "S6", "the bit register holds no curvature; cone angles of the kite grid are multiples of 60; the seam corners against them"),
    ("t13_bitkept", "S4B/S5B", "the same with the replaced pentagon's bit kept: a 13th site, one family with the variant above"),
    ("t13_cone_cover", "S7", "hats around a cone point: 480 and 540 degrees are tileable with both hands, odd valence at a hexagon centre never"),
    ("t13_zero_modes", "S8", "level-2 zero modes: det A = (perfect matchings)^2 on a triangulated sphere"),
    ("t13_pairs_general", "S10", "the pair rule (a pair on pq iff both bits are 0) on the register of any triangulation"),
    ("t13_majorana_gap", "S11", "the level-2 Majorana model on large triangulated spheres: the gap stays open, the entropy is a boundary law"),
    ("t13_couplings", "S12", "exact geodesics of the flat kite metric; dipole couplings and classical frustration on every register"),
    ("t13_square_sphere", "S9", "closed surfaces: no hole-free tiling of square-and-hexagon spheres; 2^V tilings on the (3,0) subdivision of any triangulation"),
]


def _dir():
    d = os.environ.get("SPECTRE_MONOTILE_DIR")
    here = os.path.dirname(os.path.abspath(__file__))
    for c in ([d] if d else []) + [os.path.join(here, "..", "spectre-monotile-py")]:
        p = os.path.join(c, "research", "toymodel_v13")
        if os.path.exists(os.path.join(p, "t13_gauss.py")):
            if p not in sys.path:
                sys.path.insert(0, p)
            return os.path.abspath(p)
    raise SystemExit("set SPECTRE_MONOTILE_DIR to a clone of brentharts/spectre-monotile-py (needs research/toymodel_v13)")


def run_tests():
    _dir()
    total = 0
    for name, stage, what in SCRIPTS:
        mod = importlib.import_module(name)
        tests = [v for k, v in sorted(vars(mod).items()) if k.startswith("test_") and callable(v)]
        t0 = time.time()
        for t in tests:
            t()
        total += len(tests)
        print(f"ok   {name:16s} {stage:8s} {len(tests)} checks ({time.time() - t0:.1f}s)")
    print(f"{total} checks passed")
    return total


def main(argv):
    if "--list" in argv:
        for name, stage, what in SCRIPTS:
            print(f"{stage:8s} {name}.py: {what}")
        return
    run_tests()


if __name__ == "__main__":
    main(sys.argv[1:])
