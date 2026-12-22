# Does the geometry of the seams see `chi4`?

[`HAT_TIME.md`](HAT_TIME.md) found that the hand of the hat first appears in the ring bits as the 4-ring term `chi4`, and `chi4_operator.py` turned it into an operator. All of that is about the *combinatorics* of the tilings. This note asks the geometric question: if each of the 4096 tilings is drawn on the sphere, is the mirror asymmetry of the picture related to `chi4`? The answer measured here is no for `chi4` itself, although the picture does show whether a pattern is handed at all; the caveat is that the measure used is coarse. Script: `hat_seam_chirality.py`.

Labels as in the roadmap: **Exact**, **Counted**, **Known**, **Definition**, **Not done**.

## The measures (Definitions)

For a ring pattern `b`, `N(b)` is the seam network of its tiling: the outline of every hat plus the 12 pentagon loops, as points on the unit sphere (spacing about 0.01 radian). With the improper rotation `s` of `hat_chirality.py` acting on the bits:

- `M(b)`: the mean nearest-point distance, in degrees, from `N(b)` to its own mirror image, minimised over rotations (Nelder-Mead from the 4 best of the 60 rotations that match the balls themselves, 1200 sampled points). `M = 0` for a mirror-symmetric network.
- `D(b)`: the same between `N(b)` and the mirror image of `N(s.b)`. `D = 0` would mean the tiling of `s.b` is exactly the mirror image of the tiling of `b`, so `D` is the geometric version of the question in `hat_chirality.py` (does `T(s.b)` equal the mirror image of `T(b)`?). It is even under `b <-> s.b`, as `|chi4|` is. For an achiral pattern `N(s.b)` is a rotation of `N(b)` and `D = M`.

## Results

**Corrected 2026-12-22.** Earlier versions searched from 8 random rotations. For about two thirds of the patterns that search got stuck near 2.6 degrees, at a rotation that does not match the balls, so the means given then (2.30 for `M`, 2.34 for `D`) and the correlations were mixtures of good and failed fits. The search now starts from the 60 rotations that match the balls; 40 random starts find nothing lower on any of 20 patterns tried. The runs of the `ray` fork quoted before also used random starts and are not repeated here.

**Counted** (`python3 hat_seam_chirality.py 300 --tests`, 300 random patterns, about 5 minutes):

- The standard tiling has `M` = 0.99 degrees. This is the "nearly achiral network" figure (0.96 in the `ray` fork's measurement of the same network).
- Random patterns are only somewhat further from mirror symmetric: `M` has mean 1.35 degrees (1.04 to 1.60) and `D` mean 1.32. One flipped ring gives 1.06.
- Both measures follow the number of flipped rings closely (Spearman 0.89 for `M`, 0.92 for `D`).
- **Handedness shows.** For a pattern equivalent to its mirror image `M` and `D` should agree, and they do to within the noise of the search (median of `M - D` 0.01 degrees, 218 patterns). For a handed pattern `M` is larger, by 0.07 to 0.09 degrees in the median (82 patterns; `p` < 0.0001, permutations at fixed number of flipped rings): its network is further from its own mirror image than from that of `s.b`.
- **`chi4` does not.** `M` does correlate with `|chi4|` at a fixed number of flipped rings (0.45), but only because `chi4` is non-zero on handed patterns alone. Among the handed patterns, those with `chi4` = +1 or -1 (58) and those with `chi4` = 0 (24) do not differ, in `M` (`p` = 0.19), `D` (0.88) or `M - D` (0.41).
- Checks that pass in every run: `chi4(s.b) = -chi4(b)`, and `chi4` is non-zero only on chiral patterns.

![Mirror distance of 300 tilings against flipped rings, and M minus D for unhanded and handed patterns](figures/seam_mirror.png)

**Figure.** 300 random patterns; bars are medians of groups of three or more. (a) `M` against the number of flipped rings. (b) `M - D` for patterns equivalent to their mirror image and for handed ones, without and with a `chi4` term. Points are spread sideways for clarity. Drawn by `make_note_figures.py seam_mirror` from `hat_seam_chirality_rows.json`.

## What this does and does not show

- The seam network's mirror distance tells handed patterns from unhanded ones, but does not track `chi4` beyond that on these samples. The hat's hand is not visible to this measure as the order-4 term.
- That does not show that `chi4` is invisible in the geometry. The mean nearest-point distance is dominated by the large-scale shape of the network (a flipped ring changes the outline of five hats), and `chi4` is a small effect that, by `HAT_TIME.md`, appears only in counts out to third neighbours. A **local** measure is the fair test and is **Not done**: for every pentagon, the multiset of shapes of the hats around it, compared with the mirror multiset, summed with the signs of the helical paths.
- The sample is 300 of 4096 patterns, and each distance uses 1200 sampled points, so `M` and `D` carry a noise of a few hundredths of a degree. The comparison inside the handed patterns rests on 82 of them.

## Reproduce

    HEXASPHERE_DIR=/path/to/hexasphere python3 hat_seam_chirality.py 300 --tests    # about 5 minutes
