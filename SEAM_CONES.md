# The seam of a ball glued into a wrapped patch: a cone-point ledger with one pentagon removed

Notes for Stage 11 of `ROADMAP_QUANTUM_GRAVITY.md`. Code: `seam_ledger.py` (7 checks, `--tests-only`). The geometry comes from `brentharts/spectre` (`SPECTRE_BALL_CYLINDER.md`, `spectre_gap_by_k.py`); the data used here is copied into `seam_gap_by_k.json`. Labels as in the roadmap: **Exact**, **Counted**, **Hypothesis**. Nothing here is a statement about quantum gravity; it extends the 2+1 dictionary of Stage 7 to a surface that is not a sphere.

![The wrapped patch, its first pentagon and the glued ball](figures/seam_glue_3d.png)

## 1. The object

Wrap the `k = 3` Spectre patch onto a cylinder of circumference `T = 360 W / theta`. For `theta` above 360 degrees the patch covers itself, and the union of the tiles leaves enclosed gaps. At `theta* = 433.197` degrees the first gap with five corners appears; its corner angles are 120, 90, 120, 90, 120 degrees. One pentagonal face of the Hat Trick ball (the faces that are not hats; Stage 7) is cut out and glued into this gap, with the face's five corners on the gap's five corners. The surface is flat everywhere except at the five seam corners and the 11 remaining pentagons of the ball.

## 2. The seam ledger (**Exact**)

At a seam corner with gap angle `alpha_i` and ball-face angle `beta`, the angle around the corner is what surrounds the gap, `360 - alpha_i`, plus what surrounds the face, `360 - beta`. So

    cone angle = 720 - alpha_i - beta,     deficit d_i = alpha_i + beta - 360.

* For the flat model of the ball (`beta = 120`, as in Stage 7) the `k = 3` gap gives deficits -120, -150, -120, -150, -120 (cone angles 480, 510, 480, 510, 480). On the relaxed ball (`beta = 108.99`) they are -131.01 and -161.01.
* A flat pentagon has angle sum 540, so the five deficits add to `5 beta - 1260` whatever the shape: **-660** for `beta = 120`, **-715.05** on the relaxed ball. This is the Stage 7 number with the sign reversed: a sphere of the Hat Trick has 12 cone points of +60 (720); one pentagon removed leaves 11 x 60 = **660**, and the seam carries minus that.
* Total curvature: 660 - 660 = 0, the value for an annulus (`chi = 0`; the cylinder minus a disc has `chi = -1`, the ball minus a face is a disc, `chi = +1`, and gluing along a circle adds nothing). The relaxed ball does not have flat faces, so the identity there is the formula `5 beta - 1260`, not a sum of 60s.

## 3. Where it meets Stage 9g (**Exact**)

Stage 9g closes two patches into a sphere when `A_i + B_(s-i+1) <= 360` at every glued vertex, `A` and `B` being the boundary angles of the two patches. Here `A = 360 - alpha`, `B = 360 - beta`, so the test reads `alpha + beta >= 360`, that is **d >= 0**. Every corner of a convex gap has `alpha < 180` and `beta` near 120, so every one fails: the seam is in the opposite regime, with negative deficits (cone angles above 360, a saddle). That is why the glued surface is an annulus and not a sphere: the patches of 9g close because they curve inward; this one is held open by negative curvature at the seam.

The sign is not universal. d_i is negative for `alpha < 240`, zero at 240 and positive above 240 (flat model). Over the 24 gaps recorded for `k = 2` to 5 (`seam_gap_by_k.json`; **Counted**, a sweep with step 0.25 or 0.5 degrees) the largest corner angle is 240: 114 corners have negative deficit, 6 have deficit 0 and none positive. On the relaxed ball a 240 corner is slightly negative (-11.01), so there the 9g test fails for it too.

## 4. Thurston's `n - 3` (**Exact** for the statement; the application is a **Hypothesis**)

The moduli count of Stage 7 is for flat metrics on the sphere with cone points of positive curvature. The glued surface is an annulus and some of its cones are negative, so `moduli_dim` does not apply to it. What can be said: the 11 ball cones and the 5 seam corners are 16 cone points on a surface with `chi = 0`; the seam corners are fixed by the gap, not free parameters, so the count of free moduli is not `16 - 3`. No count is claimed here. The kill criterion of Stage 7 (a flip changes the number of cone points) is unchanged, because the seam does not depend on flips of the ball.

## 5. Stage 9i and `HAT_TIME.md` (**Counted**; wording kept narrow)

The 12 cone points of `HAT_TIME.md` are the 12 pentagons of the ball, each with a ring of 5 hats and one bit. In the glued surface one of them is replaced by a gap of the wrapped patch. What is shared is the combinatorial type: a pentagon, with corner angles in multiples of 30 degrees (the same unit as the Spectre deficits of Stage 7). The gap is **not** the ball's pentagon: its sides are unequal (0.79 to 1.00 of the tile edge) and its angles are 120/90/120/90/120, not 108 or 120 throughout. The seam ledger uses the outline of the pentagon only (its five corner angles), so the ring bit of the replaced pentagon does not enter it; whether the two tilings of that ring change what can be glued is not tested.

![Area strain and shear of the ball for a rigid, a global and a local attachment](figures/seam_glue_compare.png)

**Figure.** What it costs to make the ball's pentagon meet the unequal sides of the gap: area strain (top) and shear (bottom) on the near half of the ball. Left, the rigid ball misses the gap's corners by up to 0.118 (side 0.94). Middle, one deformation of the whole ball still misses by 0.109. Right, bending near the face closes the gap exactly, with strain concentrated around the pentagon (shear ratio up to 2.17).

## 6. How much depends on `k` (**Counted**)

The first pentagonal gap is not the same for every patch order (`spectre_gap_by_k.py`; angle steps 0.25, or 0.5 for `k = 5`):

| k | tiles | first gap (degrees of wrap) | corner angles | convex |
|---|---|---|---|---|
| 2 | 71 | 371.357 | 90, 240, 30, 120, 60 | no |
| 3 | 559 | 433.197 | 120, 90, 120, 90, 120 | yes |
| 4 | 4401 | 362.481 (a sliver with a side of 0.014); first fat gap 413.25 | 120, 180, 60, 120, 60 / 120, 120, 90, 120, 90 | no / yes |
| 5 | 34649 | 371.458 | 60, 120, 150, 120, 90 | yes |

The 120/90/120/90/120 pentagon occurs for `k = 3` (433.197), `k = 4` (425.25) and `k = 5` (377.5), but it is the first gap only for `k = 3`. The seam deficits of the first gap therefore change with `k`, and the sum -660 does not. For `k = 2` the first gap has a 240 corner (deficit 0, smooth) and a 30 corner (deficit -210). Unexplained: why the face and gap have equal area only near the `k = 3` first gap.

## 6b. Can a kite complex hold this seam? (Stage 12)

Cone angles of the hat's kite grid are the multiples of 60 (`GAUGE_SEAM.md`, section 5). The seam's 480-degree corners (gap angle 120) are of that kind, and hats tile around such a point with both hands; the 510-degree corners (gap angle 90) are not. So the `k = 3` seam cannot be realised on the hat's grid, while a seam with corners of 120, 60 or 240 only could.

## 7. What is not shown

* No quantity of a quantum state is computed. The seam is classical geometry.
* The ball is bent to the gap (three ways, in the spectre repo); the deficits above are those of the flat model, not of the bent ball, whose strain is 0.54 to 1.72 in area at the seam.
* `k` up to 5 and one sweep resolution; windows can be missed between steps.

## 8. Reproduce

    BALLGEN_DIR=../ballgen python3 seam_ledger.py --tests-only     # 7 checks
    python3 seam_ledger.py --figure                                # table, seam_ledger.json, figures/seam_deficit.png
    # in brentharts/spectre:  python3 spectre_gap_by_k.py          # regenerates seam_gap_by_k.json (copy it here)
