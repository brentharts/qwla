# Majoranas on the corners of the Hat Trick ball: where the chirality sits, and the coupling of the cone points

Notes for Stage 13 of `ROADMAP_QUANTUM_GRAVITY.md`. Code: `corner_majorana.py` (6 checks, about 2 minutes) and, for section 6, `inflation_field.py` (4 checks, seconds). Labels: **Exact**, **Numeric**, **Negative**, **Definition**, **Hypothesis**. Nothing here is a statement about quantum gravity.

Stage 9c quantises the 12 ring bits as punctures and finds, at level 2, a free Majorana model with one fermion per cone point and the same flux `-i` through all 20 faces of the icosahedron. This stage puts the fermions on the **tiling** instead of the punctures: one Majorana per corner of the 60 hats, with a Z2 gauge field on the hat edges. It asks where the flux goes, what selects its sign, and what the fermions do to the 12 bits.

![Lieb's rule on rings, the cost of reversing chirality, and the coupling of the cone points](figures/corner_majorana.png)

**Figure.** (a) A ring of `L` Majoranas prefers `W = +1` at `L = 2 mod 4` and `W = -1` at `L = 0 mod 4`, and has no preference between `+i` and `-i` at odd `L`. (b) On the unflipped ball, reversing the chirality of two hats is cheap and cheaper for neighbours; reversing two pentagons is ten times dearer. (c) The ground energy over all 4096 tilings (96 orbits), less its field and defect terms, against the number of icosahedron edges with both rings flipped; red orbits are those where uniform chirality is forbidden.

## 1. The graph (**Definition**, and one **Negative**)

The nodes are the true corners of the hats (an angle other than 180 in some hat), the edges follow each hat's outline, and the faces are the 60 hats and the 12 pentagon holes: `V = 380`, `E = 450`, `F = 72`, `V - E + F = 2`, every edge traversed once in each direction. On the unflipped ball every hat is a **13-gon** and every hole a **10-gon**.

A first idea did not survive. In the plane, `spectre-monotile-py/spectre_colors.py` and `einstein_tiling/hat_colors.py` find the vertex graph bipartite when the flat 14th vertex is kept, and not bipartite without it. One might expect the 12 pentagons to be the odd faces that frustrate that chessboard on the sphere. They are not (**Negative**): with every kite corner kept the graph is bipartite on any surface, because a kite's corners alternate midpoint / non-midpoint and so do the outlines of hats and holes (a hole is a 10-gon). The parity of a face is a property of which corners are kept, not of curvature. Keeping the true corners, as here, is what makes faces odd, and the odd faces are hats.

## 2. The model and Lieb's rule (**Definition**; the rule is **Numeric** here)

`H = (i/2) sum A_jk gamma_j gamma_k` with `A = -A^T`, `|A_jk| = 1` on the edges. The energy depends only on the face fluxes `W_f = prod (i A)` around each face: `+-1` on an even face, `+-i` on an odd one; on the sphere `prod_f W_f = 1`. Lieb proved that for a half-filled band on a planar bipartite graph with a reflection symmetry the best flux through a face of length `L` is `pi (L/2 - 1)` (Phys. Rev. Lett. 73, 2158, 1994); in this convention, `W = -(-1)^(L/2)`. The ball is not bipartite and has no such symmetry, so here the rule is a guide that is checked, not a theorem: on single rings it holds for `L = 4 .. 14`, and at odd `L` the two signs `+-i` tie exactly. This is the situation of Yao and Kivelson (arXiv:0708.0040): odd plaquettes force a choice of chirality that breaks time reversal spontaneously. Cassella et al. (Nat. Commun. 14, 6663, 2023) find the same on amorphous lattices.

## 3. The unflipped ball (**Numeric**)

* All 60 hats at `+i` (or all at `-i`) with the 12 holes at `+1` gives `E0 = -128.8044`, below each of 40 random flux sectors (the best of them `-128.6355`).
* Reversing the chirality of any two hats costs energy: `0.0077` on average when they share an edge, `0.0139` when they do not. Aligned neighbours are favoured, so the chiralities interact ferromagnetically.
* Turning two holes to `-1` costs `0.10`, an order of magnitude more: the holes' flux is stiff, the hats' chirality is soft.
* `E(w) = E(-w)` in every sector, exactly (complex conjugation of the real antisymmetric `A`). So no function of the tiling chooses the chirality, the hat's own hand included (all 60 hats on this ball have one hand). This is the computation behind the symmetry argument of Stage 9c: the hat breaks mirror symmetry, and what breaks time reversal is a choice the tiling does not make.

## 4. A ring bit moves the chirality onto the cone point (**Exact**)

Flipping one ring turns its 5 hats into **14-gons** and its hole into a **5-gon**: the flat vertices of a ring in state 1 sit on the hole (Stage 12), and the hole loses its midpoints as corners. So the bit decides where the odd face is. In state 0 the chirality lives on the five hats around the cone point; in state 1 it lives on the cone point itself. Over all 4096 tilings:

* the number of corners is `V = 380 - n_adj`, where `n_adj` counts icosahedron edges with both rings flipped: the vertex law `80 - sum n_i n_j` of `hat_flips.py`, seen on the corner graph;
* the number of odd faces is `60 - 4n + 2 n_adj` (`n` rings flipped);
* uniform chirality is allowed exactly when `n_adj` is **even**. With every odd face at `+i` and every even face at its Lieb value `+1`, `prod W = i^(60 - 4n + 2 n_adj) = (-1)^n_adj`, which must be 1. In the 2016 tilings with `n_adj` odd one defect is forced, and the cheapest is always the flux of a single hat reversed (46 of 46 orbits; in 2 of them the hat is a 14-gon whose real flux turns to `-1`).

Against the Z2 law of Stage 12, which keeps the 2048 tilings with `n` even: 1056 of those allow uniform chirality and 992 force a defect. The two parities are independent.

## 5. The fermions couple the cone points like the vertex count (**Numeric** fit, **Exact** projection)

The ground energy in the Lieb sector, with the forced defect where needed, is

    E0 = -128.795 - 0.0994 n + 0.3457 n_adj + 0.0103 [n_adj odd]

over all 4096 tilings, with largest residual `0.043` against a spread of `9.51`. So a free fermion on the corners of the tiling gives the 12 bits a nearest-neighbour coupling on the icosahedron, `+0.346` for each pair of flipped neighbours, and a small cost for the forced defect. On the 132 SU(2) singlets of `ring_bits.py`, `n = 6` is fixed and `P n_adj P = 7.5 + (1/3) sum S_i.S_j` (Stage 9b), so the first three terms project to

    P E0 P = const + 0.115 sum_<ij> S_i.S_j,

an antiferromagnetic Heisenberg model on the icosahedron. It is the same operator that `ring_bits.py` obtains from counting vertices, now with a coupling that the matter fixes: `J = 0.115` in units of the Majorana hopping. The defect term is diagonal in the bits and is not of Heisenberg form; its weight is 3% of the coupling.

## 6. One number field for the inflation and the ribbon (**Exact**, `inflation_field.py`)

* The Spectre's inflation (the block of `spectre-monotile-py/lift4d_matrix.py`) has characteristic polynomial `x^4 - 8x^2 + 1`, expanding eigenvalue `lambda = (sqrt6 + sqrt10)/2`, and `lambda^2 = 4 + sqrt15`, the fundamental unit of `Q(sqrt15)`. Its splitting field is `K = Q(sqrt6, sqrt10)`.
* The ribbon matrices of Stage 10i, `[[2,3],[5,8]]` and `[[3,4],[5,7]]`, have eigenvalue `5 + 2 sqrt6 = (sqrt2 + sqrt3)^2`, the fundamental unit of `Q(sqrt6)`, and the slope `alpha = 2 - 2 sqrt6/3` is in `Q(sqrt6)`. So the ribbon word lives in a subfield of the inflation's field.
* The Frobenius of an unramified prime `p` in `Gal(K/Q) = (Z/2)^2` is `((6/p), (10/p))`. The period of the ribbon matrices mod `p` divides `p - (6/p)` (every prime from 5 to 600); the period of the inflation mod `p` is fixed by the pair (`spectre-monotile-py/spectre_frobenius.py`, every prime below 2000). The ramified primes are 2, 3, 5 for the inflation and 2, 3 for the ribbon.
* The third quadratic subfield, `Q(sqrt10)`, has the unit `3 + sqrt10` of norm `-1`. It appears in nothing computed in this repository so far, and where it enters, if anywhere, is open.

## 7. What this does and does not say

* It gives the coupling `J` of the puncture Heisenberg model a source: integrate out a free fermion living on the corners of the tiling. That is the shape of an induced-gravity statement (the geometry's own dynamics from matter on it), at the size of 12 bits and with a definition of the matter. **Hypothesis** that this survives any other choice of graph or coupling.
* **Below the bulk, the level-2 structure (Numeric).** On the unflipped ball exactly 12 Majorana modes sit at one energy, `|eps| = 0.0708`, below a gap (the next level is 2.64 times higher). Written in the 12 cone-point orbitals (the hole outlines, projected into these modes and Loewdin-orthonormalised), their Hamiltonian satisfies `h^2 = -eps^2 I` to machine precision, and all 20 triangles of the icosahedron carry the same flux: `+i` in this chirality, `-i` in the conjugate one. That is the structure of the level-2 model of Stage 9c (one fermion level, `a^2` proportional to `-1`, uniform flux through every face). What it is not is the same local model. Second neighbours hop half as strongly as first (`0.0145` against `0.0282`; antipodes `2e-6`), and the modes are spread evenly over the ball (31% of their weight on the hole corners, which are 32% of all corners): they are not zero modes bound to the cone points. So the corner model reproduces the puncture model's symmetry content and flux at low energy, with a longer-range hopping. Whether a different graph or coupling localises them is **open**. The all-flipped ball (every hole a 5-gon) has no such cluster: one exact zero mode and no gap.
* Nothing here involves the Spectre: the Spectre has no Hat-Trick-style sphere in this repository.

Reading: E. H. Lieb, *Flux phase of the half-filled band*, PRL 73, 2158 (1994). H. Yao, S. A. Kivelson, *An exact chiral spin liquid with non-Abelian anyons*, PRL 99, 247203 (2007), arXiv:0708.0040. G. Cassella et al., *An exact chiral amorphous spin liquid*, Nat. Commun. 14, 6663 (2023). A. Kitaev, *Anyons in an exactly solved model and beyond*, Ann. Phys. 321, 2 (2006).
