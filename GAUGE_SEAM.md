# The gauged joint model, the seam as a flux boundary, and hats at negative cone points

Notes for Stage 12 of `ROADMAP_QUANTUM_GRAVITY.md`. The computations are in `spectre-monotile-py/research/toymodel_v13` (thirteen scripts, 61 checks; full numbers in its `README.md`); `gauge_seam.py --tests-only` runs them from here. Labels: **Exact**, **Counted**, **Negative**, **Definition**, **Hypothesis**. Nothing here is a statement about quantum gravity. The starting point is Appendix D of `quantgravbits_arealaw.tex`, which promotes the edge pair qubits of the Hat Trick sphere to Z2 links with a law at each cone point, `G_p = (-1)^(1 - sigma_p) prod_(e at p) tau^x_e = +1`.

## 1. The law as a Pauli algebra (**Exact**)

On the 12 bits and 30 edge qubits of the icosahedron:

* The 12 laws commute and are independent, so the physical space has `2^30 = 2^|E|` states (the appendix said `2^31`). Their product is the parity of the bits: only the 2048 even tilings occur.
* The ring flip dressed with the five `tau^z` at its vertex commutes with its own law and anticommutes with the laws at the 5 neighbours. No dressing of a single flip works on a closed sphere (a `tau^z` string would need odd degree at one vertex only).
* The gauge-invariant move is the **pair move** `X_p X_q tau^z_pq` on an edge: 30 of them, connecting all 2048 even tilings.
* The dipole term `tau^z_e tau^z_e'` of the joint model anticommutes with the law at every endpoint the two edges do not share (22,080 violations over the expansion). It cannot be kept. With `tau^x tau^x` in its place, the 20 triangle strings of `tau^z`, the pair moves and the diagonal terms, the model contains every gauge-invariant Pauli operator (symplectic rank 72 = 2 x 42 - 12).

## 2. Entanglement (**Exact** diagonalisation on K4 and the octahedron)

* The physical states are the `2^|E|` flux configurations of the links; the bits follow (a cone point is charged iff an odd number of its links carry flux -1). The geometry-matter entropy is therefore the Shannon entropy of the tiling distribution, in all 108 ground states computed.
* The bound of the appendix, `S(R) <= (|dR| - 1) ln 2`, fails by one `ln 2` for a single vertex (uniform flux state: `S = |dR| ln 2` exactly; violated in 46 and 49 of 54 ground states). It holds in each charge sector of `R`, so `S <= |dR| ln 2`. A random physical state breaks the sector bound: the bound belongs to ground states of local terms, not to the law.

## 3. A seam (**Exact** on the octahedron; **Definition** for how the seam enters)

Replace one cone point by a gap, as in Stage 11. Two variants:

* **A, the vertex removed** (its links dangle). The total charge parity equals the flux through the dangling links, so the closed sphere's single sector becomes two. Every single ring flip is gauge-invariant with a `tau^z` string to the seam. With the triangle term on (`K >= 0.4`, `Gamma = 1`) the two sectors are split by 0.0004 to 0.046, at most 4% of the bulk gap; the string costs 0.11 to 3.2 and grows little with length.
* **B, the bit kept** (the seam is one extra link on the replaced pentagon). The even sector is exactly the closed model; the odd sector lies below it in 19 of 20 couplings. So which sector is lower is a property of the variant, not of the seam.
* A weak coupling of the seam link (`Gamma_s` of 0.2) mixes the sectors.

## 4. The seam as a puncture (**Exact**; a consistency statement)

Icosahedron minus a vertex, 11 punctures:

* 11 spin-1/2 punctures fuse to total spin 1/2 in as many ways as 12 fuse to 0, at every level (1, 32, 89, 122, 131, 132).
* The Heisenberg ground state of the 11 spins has total spin 1/2 (-5.202); a 12th spin coupled to the rim gives a singlet for any positive coupling.
* At level 2 the uniform-flux matrix on 11 sites has an exact zero mode: the Majorana of the removed vertex, with weight 1/5 on each rim site. The other modes keep the energy `sqrt 5`.
* With the bit kept and a seam site attached by a bond `t` (variant B), the zero mode has weight `5 / (5 + t^2)` on the seam and `t^2 / (5 + t^2)` on the rim; variant A is the limit of infinite `t`.

Nothing derives `t`, and the near-degenerate pair of section 3 is not shown to be the exact degeneracy here.

## 5. Curvature and the hat grid (**Exact** for patches)

![Hats around a cone point of 480 degrees](figures/cone_480.png)

* The register holds no curvature: cone angles belong to the kite complex and are the same in all 4096 tilings.
* A cone point of the kite grid has cone angle `60 n` (hexagon centre), `120 n` (hexagon corner) or `180 n` (edge midpoint): the multiples of 60. The seam corners of the `k = 3` gap are 480 (possible) and 510 (**not** possible), so no kite complex reproduces that seam.
* **Parity.** A hat has 2 or 4 kites at a hexagon centre, so hats cover a hexagon-centre cone point only for an even number of kites: never a pentagon (300) or a heptagon (420). This is why the 12 pentagons of the Hat Trick are holes, and it accounts for `toymodel_v12`'s finding that no hat ever reaches a pentagon.
* **Negative cone points are tileable.** The cone of 480 degrees (8 kites at a hexagon centre, or 4 at a corner; deficit -120) and of 540 (at an edge midpoint) have covers by hats of both hands: the 480 cone to radius 90 in a 4-fold symmetric patch (about 2540 hats; the hat's short edge is 1). With one hand there is none. Left as a hole, an octagon carries the same two-state ring of 8 hats as a pentagon's ring of 5.
* The level-2 matrix on any triangulated sphere has `det A = (perfect matchings)^2` (Kasteleyn), so zero modes are absent iff a perfect matching exists; odd degrees are not the criterion.

## 5b. Closed surfaces (**Exact**, every search exhausted)

![The octahedral Hat Trick](figures/square_hat_trick.png)

* **No hole-free tiling.** No octahedral sphere of six squares and hexagons (`(a, b)` with `T <= 37`, 16 spheres) has a hat tiling without holes, with one hand or both. (**Negative** for the hypothesis that followed from the local covers.)
* **Hats at cone points, with two holes.** The truncated octahedron (`T = 3`) with two opposite squares open is tiled by 8 hats of one hand, in 4 ways; the other four squares are covered, two hats with two kites each.
* **The Hat Trick on any triangulated surface.** Cut every triangle of a closed oriented triangulated surface `G` into 9 and leave the tiles at its vertices open. On eight surfaces (tetrahedron, bipyramid, octahedron, a 7-vertex torus, a random sphere with heptagons, a genus-2 surface with decagons, the icosahedron, a 14-vertex sphere with octagons) there are exactly `2^|V(G)|` hat tilings of one hand, `3 |F(G)|` hats, and the hat complex has `7 |F(G)| - sum_(pq in E(G)) sigma_p sigma_q` vertices in every tiling. The figure shows `G` = octahedron: six square holes, 24 hats, 64 tilings; (a) all rings in state 0, (b) one ring of 4 hats flipped.
* **Pairs.** In every tiling of the eight surfaces two flat vertices meet exactly on the edges `pq` of `G` with both bits 0, and the hats of a ring in state 1 have their flat vertices on the hole: the slot rule and the Gauss law of sections 1 to 3 are defined on any `G`.
* **Couplings.** With the geodesic distance of the flat kite metric (a **Definition**; the earlier work on the icosahedron used the round sphere), computed exactly by unfolding, the dipole couplings give a classical unsatisfied share `f` of 0.215 (tetrahedron), 0.251, 0.280 (octahedron), 0.341 (torus), 0.283 and 0.363 (icosahedron; 0.363 and 0.368 with the round-sphere metrics). Every register is frustrated, and every term of the joint and gauged Hamiltonians is defined on any triangulated surface.
* So the 12-bit register is one member of a family with any number of bits, holes of any degree from 3 to 10 (curvature of either sign) and any genus tested. The holes still do not move.

## 5c. The level-2 gap on large triangulations (**Counted**; the model is a **Definition** away from the icosahedron)

The uniform-flux Majorana model `H_2(G)` on the `(n, 0)` and `(n, n)` subdivisions of the icosahedron, octahedron and tetrahedron, up to 4002 sites: the smallest single-particle energy converges to 1.73, 1.68 and 1.52, with no mode below 1 at any of 29 sizes. The entropy of graph balls fits `alpha |dR| + beta |R| + c` with `alpha` = 0.072 to 0.074 nats per cut edge, `|beta| <= 0.0003`, `R^2 >= 0.998`. So the gap that the paper's level-2 boundary bound assumes holds on these families, and the boundary law is seen directly. That this quadratic model is the skein Hamiltonian of a general `G` is derived only for the icosahedron.

## 6. What is not shown

* No size dependence: K4, the octahedron and the icosahedron only.
* The gauge model has no `SU(2)_k` structure; its link to the puncture model is by analogy.
* The patches around covered negative cone points are finite; on closed surfaces negative cone points appear only as holes (heptagons, octagons, decagons in section 5b).
* Quantum ground states on registers other than the icosahedron, and level-2 families with negative cone points or higher genus, are not computed.

## 7. Reproduce

    SPECTRE_MONOTILE_DIR=../spectre-monotile-py python3 gauge_seam.py --tests-only     # 61 checks, about 1.5 minutes
    python3 gauge_seam.py --list
