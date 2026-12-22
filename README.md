## Papers
- https://doi.org/10.21203/rs.3.rs-12216505/v1 "Proto-Experience in Dead Stars? Diósi–Penrose Bounds on Superfluid Vortices and Pulsar Glitches"

## Tri-Spectre Quantum Network (a toy model)

**A Coupled Multi-Scale Quantum Simulator Built on Chiral Aperiodic Einstein Monotiles**

---

## Latest result: Majoranas on the hat corners set the coupling of the 12 cone points, and a ring bit moves the chirality onto its cone point

Put one Majorana fermion on each corner of the 60 hats of the Hat Trick ball, with a Z2 gauge field on the hat edges. A hat is a 13-gon, an odd face, so its flux is `+i` or `-i`. As in the Yao-Kivelson model the two tie exactly and the ground state picks one chirality for the whole ball (`corner_majorana.py`, Stage 13; full account in [`CORNER_MAJORANA.md`](CORNER_MAJORANA.md)).

![Lieb's rule, chirality costs, and the coupling of the cone points](figures/corner_majorana.png)

- **A ring bit moves the odd face.** Flipping a ring makes its 5 hats 14-gons and its hole a 5-gon, so the chirality moves from the hats around a cone point onto the cone point itself. Uniform chirality is allowed exactly when the number `n_adj` of flipped neighbouring pairs is even; otherwise the sphere forces one defect (2016 of 4096 tilings).
- **The fermions couple the bits like the vertex count.** Over all 4096 tilings `E0 = -128.795 - 0.099 n + 0.346 n_adj + 0.010 [n_adj odd]` (residual 0.04 of 9.5). On the 132 singlets this is the icosahedral Heisenberg model of `ring_bits.py`, with `J = 0.115` now set by the matter on the tiling.
- **Below the bulk, the level-2 structure.** Exactly 12 Majorana modes sit at one energy under a gap; in the basis of the 12 cone points their Hamiltonian squares to a multiple of the identity and puts one flux through all 20 icosahedron triangles, as the level-2 model of Stage 9c does, but with second-neighbour hopping and modes spread over the ball.
- **One number field.** The Spectre's inflation `(sqrt6 + sqrt10)/2` and the ribbon's `5 + 2 sqrt6` live in `Q(sqrt6, sqrt10)`; the ribbon's period mod `p` follows `(6/p)` (`inflation_field.py`).

Limits: the graph, the unit couplings and the fermions are definitions; one sphere; the hat only; the 12 low modes are not bound to the cone points.

---

## Latest result: the turns of a ribbon are a Sturmian word, one slope for every ribbon, and its diffraction is pure point

The word a ribbon spells (Stage 9v) is a concatenation of three blocks `ys`, `xss`, `yss`. Read as turn against straight it is balanced with complexity `k + 1`, and every chain word of the network up to level 8 (32365 words of 100 letters or more) is a factor of the coding of one circle rotation, of slope `alpha = 0.3670071 +- 0.0000006`, and the slope is derived exactly: the two-level rule of Stage 10f gives the block substitution `[[2, 3], [5, 8]]` (even levels) and `[[3, 4], [5, 7]]` (odd), both with eigenvalue `5 + 2 sqrt6 = (sqrt2 + sqrt3)^2`, the growth of the longest chain over two levels, and both with `alpha = 2 - 2 sqrt6 / 3` exactly (`ribbon_slope.py --tests`, Stage 10i). Its Bragg peaks sit at `m alpha` with the Sturmian intensities `N (sin pi m alpha / pi m)^2` to within 1%. Full account in `ROADMAP_QUANTUM_GRAVITY.md` (Stage 10h); `python3 ribbon_diffraction.py --tests` (level 7, about a minute). The note that prompted this, on primes, the monotile and shtukas, is [`PRIMES_AND_MONOTILES.md`](PRIMES_AND_MONOTILES.md).

![Diffraction of the ribbon word and of the pair sites](figures/ribbon_diffraction.png)

**Figure.** (a) A periodic word and the Fibonacci word, at the length of the ribbon word: Bragg peaks. (b) The ribbon word, turn against straight, with the Sturmian prediction in grey. (c) The same letters shuffled. (d) The strongest peak against the prefix length, slope 1 for a Bragg peak. (e) The slopes compatible with every chain word, by level, with `2 - 2 sqrt6 / 3` dashed. (f) The pair sites along the active ribbons of Stage 3: the peak at spacing 3.1 is the one the gaps' histogram gives, and shuffling the gaps keeps it.

- **The pair sites are not ordered beyond their gaps.** 576 sites on 24 ribbons: against the same gaps in random order, `p` = 0.07; against Poisson points, `p` < 0.005.
- **`x` against `y` is the same rotation** cut into three intervals, `[0, 1 - alpha)`, `[1 - alpha, 1 - alpha/2)`, `[1 - alpha/2, 1)`, with `nu_x = nu_y = alpha/2` exactly (`ribbon_chirality.py`, Stage 10j).
- **The silent strands** obey the same two-level rule with the parities exchanged: their `x` sequence is Sturmian with slope `(3 - sqrt6)/2`, but which of `alpha`, `beta` follows is not an interval of that rotation.

Limits: the rule behind the slope is checked at levels 2 to 6 and assumed to persist; spectra are of one word of 2939 letters; the pair-site sample is 552 gaps.

---

## Latest result: a Z2 Gauss law on the cone points, corrected; and hats do tile around a negative cone point

Appendix D of `quantgravbits_arealaw.tex` ties the pair qubits of the Hat Trick sphere to the cone-point bits by a Z2 law. Tested exactly (`spectre-monotile-py/research/toymodel_v13`, 61 checks, run from here by `gauge_seam.py --tests-only`), it stands with corrections, and it leads to a new fact about the hat. Full account in [`GAUGE_SEAM.md`](GAUGE_SEAM.md); labels in `ROADMAP_QUANTUM_GRAVITY.md` (Stage 12).

![Hats around a cone point of 480 degrees](figures/cone_480.png)

**Figure.** The cone of 480 degrees at a hexagon centre of the hat's kite grid (deficit -120), drawn with its angle scaled by 3/4 so that it closes in the plane. (a) Four hats share the cone point; orange hats are reflected. (b) With the 8 apex kites left open, a ring of 8 hats closes around the octagon, as the ring of 5 does around a pentagon of the Hat Trick.

- **The law.** `2^30` physical states, not `2^31`; a single ring flip cannot be made gauge-invariant on a closed sphere; the pair move `X_p X_q tau^z_pq` can; the `tau^z tau^z` dipole term cannot be kept.
- **The area bound.** `S <= (|dR| - 1) ln 2` fails by `ln 2` at single vertices and holds per charge sector, for ground states on K4 and the octahedron and not for random states.
- **The seam.** A cone point replaced by a gap (Stage 11) carries the flux and makes single ring flips gauge-invariant; in the puncture model it leaves an unpaired Majorana on the rim.
- **Curvature.** A hat has 2 or 4 kites at a hexagon centre, so pentagons and heptagons can only be holes; cone points of 480 and 540 degrees are tileable with both hands (the 480 cone to radius 90).
- **Any triangulated surface is a register.** Cut each triangle into 9 and leave the tiles at the vertices open: exactly `2^V` hat tilings, one bit per vertex, with the Hat Trick's vertex count on the edges of the triangulation (eight surfaces, genus 0 to 2, up to 14 bits; `figures/square_hat_trick.png` shows the octahedron). A sphere of squares and hexagons with no holes has no hat tiling (`T <= 37`).

- **Level 2 at scale.** On spheres with up to 4002 cone points the uniform-flux Majorana model keeps its gap and the entropy of a region is 0.073 nats per cut edge with no volume term.

Limits: the gauge results are on K4, the octahedron and the icosahedron only; covered negative cone points are finite patches (on closed surfaces they are holes); the seam's coupling is a definition.

---

## Latest result: a Hat Trick pentagon glued into a wrapped Spectre patch has a seam with total curvature -660

Wrap the `k = 3` Spectre patch around a cylinder and the covered set encloses a flat pentagonal gap, first at 433.197 degrees of wrap, with corner angles 120, 90, 120, 90, 120 (geometry in `brentharts/spectre`, `SPECTRE_BALL_CYLINDER.md`). Gluing one pentagon of the Hat Trick ball into it leaves cone points at the five seam corners with deficit `alpha + beta - 360`; for any flat pentagon they add to **-660**, minus the 11 x 60 that the ball keeps, so the total is 0 (an annulus). Full account in [`SEAM_CONES.md`](SEAM_CONES.md); labels in `ROADMAP_QUANTUM_GRAVITY.md` (Stage 11); `python3 seam_ledger.py --tests-only` (7 checks).

![The wrapped patch with a ball pentagon glued into its first gap](figures/seam_glue_3d.png)

- **Opposite regime to Stage 9g.** Its closure test `A + B <= 360` means non-negative deficits; every corner of a convex gap fails it (cone angles 480 and 510).
- **Not a sphere.** The `n - 3` moduli count of Stage 7 is for spheres; it is not applied here.
- **Depends on `k`.** The first pentagonal gap is `k = 3`-specific (`k = 2`: reflex 90/240/30/120/60 at 371.357; `k = 5`: 60/120/150/120/90 at 371.458), though 120/90/120/90/120 recurs at `k = 3, 4, 5`. The -660 does not change.

Limits: classical geometry only, flat-model deficits, `k` up to 5 on a sweep, no quantum quantity.

---

## Latest result: on the sphere, flips are 12 bits, and the hat's hand is not the arrow of the flux

On the Hat Trick ball (60 hats, 12 pentagons) every flip of the tiling is closed, and the model that follows has two separate kinds of handedness. The full account with figures is in [`HAT_TIME.md`](HAT_TIME.md); numbers and labels are in `ROADMAP_QUANTUM_GRAVITY.md` (Stage 3 and Stage 9c).

![Three tilings of the Hat Trick ball](figures/hat_time_1_rings.png)

- **Twelve ring bits.** The ring of 5 hats around each pentagon has exactly two tilings, and the ball has exactly 2^12 = 4096 hat tilings: one bit per cone point. The number of vertices is 80 minus the number of neighbouring ring pairs that are both flipped (`hat_flips.py`).
- **Bits as punctures.** Read as spins, the bits contain the 132-dimensional space of a sphere with 12 spin-1/2 punctures, and the vertex count becomes the Heisenberg model on the icosahedron there (`ring_bits.py`).
- **Quantisation levels.** That model is the large-level limit of a family obtained by the skein quantisation that Asselmeyer-Maluga and Krol use for wild embeddings (arXiv:1211.3012). At level 2 it is a free Majorana model, one Majorana per cone point, with the same flux through all 20 faces (`qdeform_punctures.py`).
- **Two kinds of handedness.** The hat has a hand, and the ring bits see it: four flipped rings on a left-handed pole-to-pole path give a different tiling from four on a right-handed one (`hat_chirality.py`). But every function of the tiling is odd under reflection only, while the flux is odd under reflection and under time reversal. So the hat breaks mirror symmetry, and the sign of the level, which the tiling does not choose, is what breaks time reversal.

Limits: one sphere and the hat, not the Spectre; reading a bit as a spin is a definition; the last point is a symmetry argument, not a computation on the quantum states; no wild embedding or 4-dimensional structure appears.

---

## Latest result: phason flips of the Spectre tiling are ribbons, and pair sites follow the window

Stage 3 asks what a flip of the tiling does to the bump-and-dent pairs that carry the qubits. At a generic phase of the cut-and-project model (radius 60, steps 0.015 to 0.06, window membership tested exactly in `exact_window.py`) there are no small local flips and no closed clusters: every flip is a **ribbon** of tiles that crosses the whole region. Details and numbers are in `ROADMAP_QUANTUM_GRAVITY.md` (Stage 3); the code is `generic_phase.py`, the figures come from `make_ribbon_figures.py`.

![A silent and an active ribbon](figures/ribbon_1_silent_vs_active.png)

**Figure 1, a silent and an active ribbon.** Each panel straightens one ribbon along its principal axis and draws the removed tiles on the tiles around them. Blue removed tiles have no pair-site leaf; orange ones do; pale orange and grey tiles are neighbours with and without a pair site; black dots mark pairs destroyed by the flip. Panel a is a 60-tile ribbon with no pair site on any of its tiles, so the flip changes no pair. Panel b is an 85-tile ribbon with pair sites all along it, where the flip destroys and creates about 0.24 pairs per unit length each (net zero on average).

![Pair status against window position](figures/ribbon_2_window_position.png)

**Figure 2, why a ribbon is silent or active.** Panel a is the O window (grey) with the window point of every removed O tile; orange points are tiles at a pair site and blue points are tiles without one. Pair sites lie on the lower edge of the window. Panel b shows the same in one coordinate: a cut at `z_y` = 0 sorts 91% of the 2462 removed O tiles correctly. Panel c gives the share of each ribbon's O tiles that lie below that cut: about 0.07 for the 11 silent ribbons and 0.33 for the 24 active ones, so a ribbon is silent when the tiles it moves sit on the upper boundary of the window.

![Ribbon statistics](figures/ribbon_3_statistics.png)

**Figure 3, how long the ribbons are and how pair sites are spaced.** Panel a plots tiles against extent for ribbons found in a region of radius 60 and one of radius 100: the longer region gives longer ribbons (up to 362 tiles), with about 0.95 tiles per unit of extent (dotted line). Panel b shows where the ribbon ends lie: always at the edge of the enumerated region (dotted lines at radius 76 and 116), so the ends are artefacts of the cut-off and the ribbons run at least that far; no ribbon closes inside the region. Panel c is the gap between neighbouring pair sites along a ribbon (552 gaps, mean 3.3, dashed): two spacings near 1 to 2 and 6 to 7, neither a single period nor a random sequence.

Limits: one tile class set (window class 0 at level 3), 3 phases and 12 directions per step size, and the same ribbon is counted at more than one step size, so the samples are not independent.

This project connects a matrix-free, functional quantum state simulator (`State`) with an editable geometric object model of the curved **Einstein Spectre monotile** (`spectremodel.py`) to create a network of three entangled quantum computers at substitution scales of **9**, **71**, and **559** tiles.

---

## Why This Project Is Unique & Interesting

1. **Aperiodic Quasi-Crystal Topology Instead of Rigid Square Grids**
   Most quantum computing architectures assume periodic 2D lattices (such as square heavy-hex or surface-code grids). Here, qubits live on the **bump-and-dent pairs** of **Einstein Spectre monotiles**—14-sided chiral tiles that tile the plane aperiodically without translational symmetry. This creates non-repeating local neighborhoods and hierarchical scale self-similarity across generations.

2. **Substitution Recurrence as Multi-Scale Quantum Hardware ($71 \to 559 \to 4401$ tiles)**
   Under the Spectre substitution system, single Spectres and 2-tile clusters (*Mystics*) inflate according to:
   * $\text{Mystic} \mapsto 1\,\text{Mystic} + 6\,\text{Singles}$ ($8$ tiles)
   * $\text{Single} \mapsto 1\,\text{Mystic} + 7\,\text{Singles}$ ($9$ tiles)
   
   Both sequences obey the exact linear recurrence:
   $$N_k = 8N_{k-1} - N_{k-2}$$
   Starting from a single Spectre ($N_0 = 1$), generations $k = 1, \dots, 4$ produce $9$, $71$, $559$ and $4401$ tiles. The 9-tile patch has no bump-and-dent pair, so the system instantiates three quantum computers (`QC-71`, `QC-559`, `QC-4401`, with $6$, $82$ and $804$ pairs) from these exact substitution tiers and entangles them across scales.

3. **Bidirectional Geometry $\leftrightarrow$ Quantum Feedback Loop**
   In `spectremodel.py`, every tile is a live cubic Bezier object with 14 vertices and 28 control handles; moving the flat vertex $P_8$ changes the exact enclosed area by $\pm a h$ (the curve strength never does).
   * **Geometry $\to$ Quantum:** Vertex twists and curvature drive local parameterized $R_Z(\theta)$ phase rotations and entangling gates on the mapped qubits.
   * **Quantum $\to$ Geometry:** Local Pauli-$Z$ expectation values $\langle Z_q \rangle$ feed back into vertex twists and `curve_strength`, physically deforming the Bezier boundaries of the monotiles and shifting their exact areas (`tile.area()`) in real time.

4. **Purely Functional, Matrix-Free Quantum Simulation**
   Rather than constructing $2^n \times 2^n$ unitary matrices, the quantum engine transforms streams of `(frozenbitarray, amplitude)` pairs using `pyfunctional` (`seq`) pipelines (`smap`, `filter`, `flatten`, `reduce_by_key`). This keeps gate logic transparent, sparse-friendly, and closely aligned with bitwise operations on vertex registers.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
|                        TriSpectreNetwork (Step 3)                       |
|                                                                         |
|   +---------------+       +----------------+       +----------------+   |
|   |     QC-71     | <===> |     QC-559     | <===> |    QC-4401     |   |
|   | (k=2, 6 pairs |  CX/  | (k=3, 82 pairs |  CX/  | (k=4, 804 pairs|   |
|   |  one State)   |  CZ   |  one State)    |  CZ   |  one State)    |   |
|   +-------+-------+       +-------+--------+       +-------+--------+   |
|           |                       |                        |            |
|           +-----------+-----------+------------------------+            |
|                       |  Bidirectional Coupling:                        |
|                       |  * Tile centroids -> dipole couplings W_pq      |
|                       |  * <Z_p> -> P8 displacement, area +-a h <Z_p>   |
|                       v                                                 |
|   +-----------------------------------------------------------------+   |
|   |             Exact Substitution & Pair Mapper (Step 2)           |   |
|   |  * Exact Z[zeta_12] patches (N_k = 8 N_{k-1} - N_{k-2})         |   |
|   |  * Finds bump-and-dent pairs (6, 82, 804 at k = 2, 3, 4)        |   |
|   |  * One qubit per pair in `vertex.data["qubit"]`                 |   |
|   +-----------------------------------------------------------------+   |
|                       |                                                 |
|                       v                                                 |
|   +-----------------------------------------------------------------+   |
|   |          Editable Spectre Monotile Geometry (spectremodel.py)   |   |
|   |  * 14 vertices, 28 Bezier handles, live twists & exact area()   |   |
|   +-----------------------------------------------------------------+   |
+-------------------------------------------------------------------------+
```

---

## Module Breakdown

| File / Module | Role | Key Components |
| :--- | :--- | :--- |
| **`spectremodel.py`** | Editable geometric model of the curved 14-vertex Spectre monotile. | `Tile`, `Vertex`, `BezHandle`, `outline()`, `area()`, live `twist` and `curve_strength`. |
| **`state.py`** | Matrix-free functional quantum state simulator (the QWLA `State`). | `State` (`x`, `z`, `s`, `t`, `phase`, `rz`, `h`, `cx`, `cz`, `ccx`, `expectation_z`, safe `measure`). |
| **`spectre_exact.py`** | Exact integer (`Z[zeta_12]`) Spectre substitution, vendored from `brentharts/spectre`. | `build()`, `outline()`. |
| **`quantumspectremodel.py`** | Exact patches as `Tile` objects, bump-and-dent pairs, pair qubits and the bit-to-geometry map. | `SubstitutionPatch`, `build_substitution_tier()`, `find_pairs()`, `assign_qubits_to_patch()`, `pair_couplings()`, `set_pair_bit()`. |
| **`make_figures.py`** | Redraws the 2D figures in `figures/`. | `fig_tiers`, `fig_bit`, `fig_dynamics`, `fig_couplings`, `fig_counts`. |
| **`make_figures_3d.py`** | Redraws the 3D figures in `figures/`. | `fig_stack`, `fig_spacetime`, `fig_relief`, `fig_lift`. |
| **`nested_tiers.py`** | Exact nesting of the substitution tiers (patch(k) = slot-1 child of patch(k+1); pairs 6 ⊂ 82 ⊂ 804) and shell-to-shell entanglement of nested pair clusters. | `embedding()`, `nested_pairs()`, `nested_cluster()`, `shell_entanglement()`. |
| **`tri_spectre_qc.py`** | Coupled three-tier network: pair-qubit Hamiltonian, Trotter evolution, bridges, geometry feedback. | `SpectreQuantumComputer`, `TriSpectreNetwork`, `trotter_step()`, `exact_expectation_z()`, `step_coupled_cycle()`. |
| **`pair_hamiltonian.py`** | Roadmap Stage 2: exact (sparse, parity-resolved) pair Hamiltonian up to about 20 pairs, entanglement measures, the matrix-free `State` Trotter evolution checked against it, and the Spectre-to-Hat flow that sets `J`, `kappa` and `h`. | `sector_hamiltonian()`, `ground_state()`, `parity_gap()`, `concurrence()`, `chsh_max()`, `entanglement_entropy()`, `trotter2()`, `tau_scan()`, `flow_parameters()`, `flow_scan()`, `tau_effective()`. |
| **`qmc_pairs.py`, `qmc_stage4.py`** | Path-integral QMC (parallel tempering) for the pair Hamiltonian, validated against exact diagonalisation up to 16 pairs; driver for 82 and 804 pairs. Large sizes are not converged (Roadmap, Stage 4). | `run_qmc()`, `run_qmc_pt()`, `exact_thermal()`. |
| **`relative_entropy.py`** | Relative entropy of regions of the flow ground state (ideas from `NariaiRelativeEntropy`): Umegaki relative entropy with support handling, first-law identity, monotonicity and Pinsker checks, boundary-versus-volume fit, and the comparison of the model's area observables (read from the tiles) and of the modular Hamiltonian with the relative entropy (Roadmap Stages 4b, 4c). | `relative_entropy()`, `first_law_terms()`, `region_relative_entropies()`, `measure()`. |
| **`entanglement_geometry.py`** | Roadmap Stage 4: mutual information against distance (with shuffled-position null and partial correlation given `abs(W)`), entanglement entropy against boundary and volume. | `mutual_information()`, `geometry_vs_null()`, `fit_area_volume()`, `random_regions()`, `measure()`. |
| **`cone_ledger.py`** | Roadmap Stage 7: the cone-point (angle deficit) ledger of the tetrahedron, the Hat Trick and closed Spectre folds, with Thurston's moduli dimension `n - 3`. Needs a clone of `ballgen` (`BALLGEN_DIR`). | `tetrahedron()`, `hat_trick()`, `spectre_survey()`, `summarise()`, `moduli_dim()`. |
| **`cone_moves.py`** | Roadmap Stage 8: one-tile add/remove/swap moves on closed Spectre folds, and what they do to the cone multiset and moduli dimension. Needs `BALLGEN_DIR`. | `survey()`, `summarise()`, `moves()`. |
| **`puncture_hilbert.py`** | Roadmap Stage 9b: singlet space of `n` spin-1/2 punctures (dimension Catalan), its `A4` decomposition at 4 and 12 punctures, and the pair-qubit dimension and locality check. | `singlet_space()`, `analyse()`, `dimension_table()`, `invariant_algebra_dim()`. |
| **`spin_sphere.py`** | Roadmap Stage 9a: spin-`j` quantisation of the Trionda flow, `T` and `I` invariance of `H3` and `H6`, Ehrenfest convergence, state counting. | `H3()`, `H6()`, `ehrenfest_error()`, `invariant_count()`. |
| **`gp_hat_scan.py`** | Roadmap Stage 10a: hat tilings of every Goldberg-Coxeter sphere `GP(m, n)`; needs the `hexasphere` repository (`HEXASPHERE_DIR`). | `gp_sphere()`, `scan_one()`, `scan()`. |
| **`make_figures_entanglement.py`** | Redraws the Stage 2 and Stage 4 figures. | `fig_tau_scan`, `fig_geometry`. |

---

## Status

Checked by running the code: `spectremodel.py` (11 tests), `quantumspectremodel.py` (12 tests), `tri_spectre_qc.py` (10 tests), `pair_hamiltonian.py` (10 tests) and `entanglement_geometry.py` (6 tests) `qmc_pairs.py` (4 tests) and `relative_entropy.py` (14 tests) all pass with `--tests-only`. What the code does now:

* **Exact patches.** Tiles are placed by the exact integer substitution of `spectre_exact.py` (vendored from `brentharts/spectre`), so patches are edge-matched Spectre tilings. An earlier version placed children by sector offsets and counted a Mystic as one tile, which is why it reported 8, 63 and 496 tiles for the sequence 9, 71, 559; a Mystic is two tiles.
* **Qubits on pairs.** One qubit per bump-and-dent pair (two tiles whose flat 14th vertices meet alone), not per vertex: a tile can carry the bit only with a partner, and a qubit per vertex of a 559-tile patch is far beyond a state simulator. The 9-tile patch has no pair (pair counts 0, 0, 6, 82, 804 at generations 0 to 4), so the default tiers are generations 2, 3, 4 (71, 559, 4401 tiles); the number of qubits per tier is a budget, with the pairs nearest the centre first.
* **Dynamics and feedback.** The tiers evolve under `H = -J sum X + kappa sum W_pq Z_p Z_q` (dipole couplings `W` from the exact tile centroids), by Trotter steps checked against dense diagonalisation. `<Z_p>` then moves the flat vertex of both tiles of pair `p` by `+-h<Z_p>`, which changes their areas by `+-a h <Z_p>` exactly and keeps the area of the pair fixed. The old feedback could never act (a Hadamard on every qubit makes `<Z>` zero for all later RZ and CZ gates) and it fed `<Z>` into `curve_strength`, which cannot change the area at all: the area of a point-symmetric Bezier tile is independent of `k`.
* **Flow defaults (`J`, `kappa`, `h`).** `TriSpectreNetwork` now takes `J`, `kappa` and `h` from the Spectre-to-Hat flow of `toymodel_v6` (spectre-monotile-py), via `pair_hamiltonian.flow_parameters`. At the Spectre end (`flow_tau = 0`, where the exact patches live) `h = sqrt(3)`, `J = exp(-3/2) = 0.223` and `kappa = 17.4`, so the tiers sit at `tau = J / (kappa w)` of 0.22 to 0.30 (four qubits per tier), inside the window where the pair qubits entangle. The earlier defaults (`J = 1`, `h = 0.3`, `kappa = 0.09`) were at `tau` of 190 to 260 (per tier): the couplings were about 1% of the tunnelling and the four pairs oscillated identically. They are still available as `TriSpectreNetwork(J=1.0, h=0.3)`. The flow is a set of definitions of `toymodel_v6` (the form of `h(tau)`, the overlap `c(tau)`, and `kappa` normalised so the strongest coupling at the Spectre end is 1), not a derivation. For `flow_tau > 0` the patch is built at `Tile(1, b(tau))`: every vertex keeps its integer vector `(p, q, r, s)` and moves to `x_b = (p + q w) + b z (r + s w)` (`quantumspectremodel.set_patch_b`, `pair_couplings_at_b`), so the couplings are exact in `b` and agree with `toymodel_v6`'s independent patch code (to 1e-14 in `W`; concurrence, CHSH and gap to six printed digits at seven flow times). The `b`-class structure is checked (8, 63, 496 odd-orientation tiles at generations 2, 3, 4 are the swapped `Tile(b, 1)`; pairs are always two `Tile(1, b)` tiles, so the area ledger baseline is `2 A(1, b)`). `pair_hamiltonian.flow_scan` still rescales one `b = 1` matrix, off by at most 0.014 in concurrence, and is labelled as the approximation; use `flow_scan_exact`. With `curve_strength = 0.5` the reflex outline stays simple at `h = sqrt(3)` (it crosses by `h = 2`); with 0.8 it crosses already at `sqrt(3)`, and the constructor warns.
* **Entanglement of the ground state (Stage 2, exact up to 16 pairs).** With `tau = J / (kappa w)` (`w` the rms nearest-neighbour coupling, about 0.05), the ground state is the even cat state for `tau` below about 0.3, an ordered phase whose cat-doublet splitting falls from 1.6e-4 (6 pairs) to 2e-13 (16 pairs), and a paramagnet above about 1. The largest pairwise concurrence peaks at an intermediate `tau` of 0.4 to 1.2 for every size from 6 to 14 pairs, but the peak does not grow with size (0.38, 0.52, 0.65, 0.51, 0.44, 0.35 for 6 to 16 pairs) and the CHSH value above 2 (up to 2.33 at 10 pairs) is gone by 16 pairs. It is a finite-size effect, not a phase. The former default `J = 1`, `kappa = 0.09` was `tau` of 190 to 260, deep in the paramagnet; the Spectre-to-Hat flow starts at `tau` of 0.24 (10 pairs) and rises to infinity at the Hat, so it sweeps this window, with the concurrence peak at flow time 0.05 (`tau` of 0.42, matching `toymodel_v6` E6.10).
* **Geometry from entanglement (Stage 4, exact up to 20 pairs).** Mutual information between pairs falls with their distance (Spearman rho of -0.62 to -0.67 at `tau = 1` for 12 to 20 pairs, about -0.85 in the paramagnet) against a shuffled-position null of 0.00 +- 0.13. A large part of this is inherited from the Hamiltonian, whose couplings are built from the same positions; controlling for `abs(W)` leaves a partial rho of -0.3 to -0.4 at `tau = 1` (2.5 to 4 standard deviations from the null). Entropy of random regions follows the boundary better than the volume (rms 0.19 against 0.23 bits at 16 pairs, 0.23 against 0.29 at 20), but 20 qubits cannot establish a scaling law. Not a result about spacetime: see Roadmap, Stage 4.
* **Still a toy.** The couplings, the tunnelling `J`, the cross-tier bridges and the Trotter schedule are definitions of this model, not derivations; see [ROADMAP_QUANTUM_GRAVITY.md](ROADMAP_QUANTUM_GRAVITY.md).

---

## Figures

`python3 make_figures.py` redraws all of them into `figures/` (about 1 minute; every number comes from the code here).

| Figure | Shows |
| :--- | :--- |
| ![tiers](figures/fig_tiers.png) | **`fig_tiers.png`** The three exact tiers (71, 559, 4401 tiles; 6, 82, 804 pairs). Red and blue are the two tiles of a bump-and-dent pair, orange outlines the pairs that carry a qubit. |
| ![bit](figures/fig_bit_geometry.png) | **`fig_bit_geometry.png`** The bit moves the flat vertex `P8` of both tiles of a pair; their areas are `A0 +- a h <tau^z>` and the pair keeps its area. |
| ![dynamics](figures/fig_dynamics.png) | **`fig_dynamics.png`** Four pairs of generation 2. (a) Trotter against exact diagonalisation at `J = 0.05`, `kappa = 1`. (b) The former default (`J = 1`, `kappa = 0.09`, `tau` of 256): the four curves coincide. (c) The flow default (`J = 0.223`, `kappa = 17.4`, `tau` of 0.30): the pairs decouple, Trotter against exact to 1.4e-4. (d) Area feedback of (c) at `h = sqrt(3)`. |
| ![couplings](figures/fig_couplings.png) | **`fig_couplings.png`** Dipole couplings `W_pq` of 120 central pairs of generation 4: both signs, falling roughly as `r^-3` (fitted slope about -2.85). |
| ![counts](figures/fig_pair_counts.png) | **`fig_pair_counts.png`** Tiles and pairs per generation (1 to 34649; 6 to 7012) and `P_k/N_k` rising toward `rho_0 = (5 - sqrt(15))/5 = 0.2254`. |

### Entanglement figures (Stages 2 and 4)

`python3 make_figures_entanglement.py` (about 15 s) draws two more into `figures/`.

| Figure | Shows |
| :--- | :--- |
| ![tau](figures/fig_stage2_tau_scan.png) | **`fig_stage2_tau_scan.png`** Largest pairwise concurrence, best CHSH value and cat-doublet splitting against `tau` for 8 to 14 central pairs of generation 3. The concurrence peak and the Bell violation do not survive growth in size. |
| ![geometry](figures/fig_stage4_geometry.png) | **`fig_stage4_geometry.png`** 16 central pairs of generation 4: mutual information against distance at `tau` = 1 and 3 with the shuffled-position control, and the entropy of random regions against the boundary they cut. |

### 3D figures

`python3 make_figures_3d.py` (about 2 minutes) draws four more into `figures/`.

| Figure | Shows |
| :--- | :--- |
| ![stack](figures/fig3d_tier_stack.png) | **`fig3d_tier_stack.png`** The three tiers as stacked planes (each scaled to the same width, so sizes are not to scale) with the CX and CZ bridges of `entangle_across_computers` drawn between the anchor pair qubits. |
| ![spacetime](figures/fig3d_spacetime.png) | **`fig3d_spacetime.png`** Time as the vertical axis: a worldline per pair qubit over the generation-2 patch, coloured by `<Z_p>`, with the two tiles of one pair outlined at five times. The `P8` displacement is small at this `h`, so the outlines change little. |
| ![relief](figures/fig3d_area_relief.png) | **`fig3d_area_relief.png`** The bit as relief: each tile of a pair is lifted or lowered by its area change `A - A0` at three times; tiles in no pair stay at 0. |
| ![lift](figures/fig3d_lift.png) | **`fig3d_lift.png`** The generation-3 patch as points of the lift lattice `Z[zeta_12] = Z^4` (left: coordinates `p, q, r`, colour `s`; right: plane position against `s`), with the 82 flat vertices marked. It shows how the 2D tiling sits inside the four-dimensional lattice; it does not draw the windows. |

**A caution from the dynamics figure.** The geometric couplings are small: `|W| <= 0.06` for the central pairs of generation 2, so with the former defaults `J = 1` and `kappa = (a h)^2 = 0.09` they were about 1% of the tunnelling and the four pairs oscillated identically (panel b). The network now defaults to the flow scale (panel c), where they do not. That scale is `toymodel_v6`'s definition, not a derivation; whether a physical argument fixes `J / kappa` is still open (Roadmap, Stage 2).

---

## Substitution Table ($N_k = 8N_{k-1} - N_{k-2}$)

| Iteration ($k$) | Starting from 1 Single Spectre | Starting from 1 Mystic (2 tiles) | Role in `TriSpectreNetwork` |
| :---: | :---: | :---: | :--- |
| $k = 0$ | $1$ | $2$ | Seed monotile |
| $k = 1$ | $9$ | $8$ | no pair, so no tier |
| $k = 2$ | **$71$** | $62$ | **`QC-71`** (6 pairs) |
| $k = 3$ | **$559$** | $488$ | **`QC-559`** (82 pairs) |
| $k = 4$ | **$4{,}401$** | $3{,}842$ | **`QC-4401`** (804 pairs) |
| $k = 5$ | $34{,}649$ | $30{,}248$ | — |
| $k = 6$ | $272{,}791$ | $238{,}142$ | — |

---

## Installation & Requirements

Install the Python dependencies required by the simulator and geometry engine:

```bash
pip install numpy bitarray pyfunctional scipy matplotlib
```

* `numpy` & `matplotlib`: Used by `spectremodel.py` for Bezier evaluation, Gauss-Legendre exact area quadrature, and rendering; `matplotlib` also draws the figures.
* `numba`: JIT for the Monte Carlo sampler in `qmc_pairs.py`.
* `scipy`: Sparse exact diagonalisation (`pair_hamiltonian.py`) and rank statistics and Delaunay links (`entanglement_geometry.py`).
* `bitarray` & `pyfunctional`: Used by `state.py` for immutable `frozenbitarray` basis keys and functional `seq` state transformations.

---

## Quick Start

### 1. Run Self-Tests on the Spectre Monotile Geometry
Verify that the editable Bezier tile model passes all geometric, twist, and exact-area checks:

```bash
python3 spectremodel.py --tests-only
```

### 2. Inspect the Three Exact Tiers (71, 559, 4401 Tiles)
Generate the generation 2, 3, 4 patches, find their bump-and-dent pairs (6, 82, 804) and bind pair-qubit indices to `vertex.data["qubit"]` and `tile.data["pair_qubit"]`; `--tests-only` checks tile counts, edge matching, pair counts and the area ledger:

```bash
python3 quantumspectremodel.py
python3 quantumspectremodel.py --tests-only
```

### 3. Run a Coupled Three-Computer Quantum-Geometry Cycle
Instantiate `QC-71`, `QC-559` and `QC-4401`, evolve the pair qubits under the dipolar transverse-field Hamiltonian, bridge anchor qubits across the tiers, and feed $\langle Z_p \rangle$ back into the areas of the two tiles of each pair (about 30 s; `--tests-only` checks the Trotter evolution against exact diagonalisation and the area ledger):

```bash
python3 tri_spectre_qc.py
python3 tri_spectre_qc.py --tests-only
```

### 4. Stage 2 and Stage 4: ground-state entanglement
Exact diagonalisation of the pair Hamiltonian, checked against the matrix-free `State` Trotter evolution, and the entanglement-geometry measurements (these need `scipy`; the figures need `matplotlib`; both are in `pyproject.toml`):

```bash
python3 pair_hamiltonian.py --tests-only      # 10 checks
python3 pair_hamiltonian.py 10                # tau scan on 10 central pairs
python3 qmc_pairs.py                          # 4 checks (sampler against exact diagonalisation, about 10 s)
python3 qmc_stage4.py run 3 82 0.05 25 1 20000   # gen, pairs, flow, beta, seed, sweeps; slow, see the roadmap for the status
python3 relative_entropy.py --tests-only      # 14 checks
python3 relative_entropy.py 8 10 12 14       # S_rel of regions: boundary vs volume fits
python3 entanglement_geometry.py --tests-only # 6 checks
python3 entanglement_geometry.py 12 14 16     # mutual information and area/volume fits
```

### Example Python Usage

```python
from tri_spectre_qc import TriSpectreNetwork

# Initialize the three coupled quantum computers (71, 559 and 4401 tiles).
# J, kappa and h come from the Spectre-to-Hat flow at flow_tau = 0 (the Spectre end);
# pass J=1.0, h=0.3 for the former weak-coupling scale.
network = TriSpectreNetwork(
    a=1.0,
    b=1.0,
    curve_strength=0.5,
    qubits_per_tier=(4, 4, 4),
    generations=(2, 3, 4),
)

# Run 3 coupled quantum-geometry feedback cycles
for step in range(3):
    network.step_coupled_cycle(dt=0.6, steps=3)
    print(f"=== Cycle {step + 1} ===")
    for row in network.summary():
        print(row)
```

---

See also [ROADMAP_QUANTUM_GRAVITY.md](ROADMAP_QUANTUM_GRAVITY.md) for the ordered plan and its stopping rules, and [SPECTRE_PHASON_FLIPS.md](SPECTRE_PHASON_FLIPS.md) for how phason flips of the tiling change the neighbour structure this network is built on.

## Future Directions & Extensions

* **Spectre to Hat deformation:** the flow sets `h`, `J` and `kappa`, and the patches are recomputed exactly at `b(tau)`; the remaining gap is that `J`, `kappa` and `h(tau)` are `toymodel_v6` definitions, not derived.
* **Flips as dynamics:** re-assign qubits when a phason flip changes the pair structure (Roadmap, Stage 3).
* **Interactive Visualization:** Render `QC-71`, `QC-559` and `QC-4401` side-by-side with `matplotlib`, coloring pairs by $\langle Z_p \rangle$ and animating the Bezier boundary deformations across cycles.

# QWLA: Quantum computing without the linear algebra

<div align="center">
  <img src="https://github.com/user-attachments/assets/5b65a96e-4fcc-4af9-b580-a09c509a38cc" width="300" />
</div>
QWLA is a tiny quantum circuit simulator written in Python.
The goal of QWLA, as the title suggests, is to present quantum computing without using linear algebra.
Instead, QWLA represents a quantum state as a dictionary and applies operations in a functional style, using map, filter, reduce, etc.

## technical details
For all technical details and an introduction to quantum computing without the linear algebra, see the [accompanying paper](https://eprint.iacr.org/2025/1091.pdf).

## structure
- The `state.py` file contains the `State` class, which is a quantum state and supports a number of operations (Clifford + T).
- There are example circuits in the `examples/` folder.


## usage
The easiest way to use QWLA is with [uv](https://docs.astral.sh/uv/getting-started/installation/).
To run an example, simply:

```bash
uv run examples/epr.py
```

## citation

```
@misc{cryptoeprint:2025/1091,
      author = {Aws Albarghouthi},
      title = {Quantum Computing without the Linear Algebra},
      howpublished = {Cryptology {ePrint} Archive, Paper 2025/1091},
      year = {2025},
      url = {https://eprint.iacr.org/2025/1091}
}
```


