# Figure index

Every figure in this folder, what it shows, the script that draws it, and the note that explains it. Limits and definitions are in the notes, not here. Stage numbers refer to [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md).

Scripts are run from the repository root. Those marked * need more than this repository: `hexasphere` for the Hat Trick ball, or dumps written by `generic_phase.py`; each script's docstring says which.

## The network and its tiers

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`fig_tiers.png`](fig_tiers.png) | The three tiers (71, 559 and 4401 tiles) with their bump-and-dent pairs | `make_figures.py` | [`README.md`](../README.md) |
| [`fig_nesting.png`](fig_nesting.png) | Each level inside the next (9, 71, 559, 4401 tiles), and 16 pair qubits taken from the nesting | `figures_geometry.py` | [`SPECTRE_QUANTUM_UNIVERSE.md`](../SPECTRE_QUANTUM_UNIVERSE.md) |
| [`fig_pair_counts.png`](fig_pair_counts.png) | Tiles and pairs per generation, and the pairs-per-tile ratio approaching its limit | `make_figures.py` | [`README.md`](../README.md) |
| [`fig_bit_geometry.png`](fig_bit_geometry.png) | How the bit moves the flat vertex of both tiles of a pair | `make_figures.py` | [`README.md`](../README.md) |
| [`fig_couplings.png`](fig_couplings.png) | Dipole couplings of 120 central pairs: both signs, falling roughly as the cube of distance | `make_figures.py` | [`README.md`](../README.md) |
| [`fig_dynamics.png`](fig_dynamics.png) | Four pairs evolving in time, Trotter steps against exact diagonalisation | `make_figures.py` | [`README.md`](../README.md) |
| [`fig3d_tier_stack.png`](fig3d_tier_stack.png) | The three tiers as stacked planes, with the bridges between them | `make_figures_3d.py` | [`README.md`](../README.md) |
| [`fig3d_spacetime.png`](fig3d_spacetime.png) | One worldline per pair qubit, with time vertical | `make_figures_3d.py` | [`README.md`](../README.md) |
| [`fig3d_area_relief.png`](fig3d_area_relief.png) | The bit as relief: tiles raised or lowered by their change in area | `make_figures_3d.py` | [`README.md`](../README.md) |
| [`fig3d_lift.png`](fig3d_lift.png) | The 559-tile patch as points of its four-dimensional lattice | `make_figures_3d.py` | [`README.md`](../README.md) |

## Entanglement

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`fig_stage2_tau_scan.png`](fig_stage2_tau_scan.png) | Concurrence, Bell value and cat splitting along the Spectre-to-Hat flow | `make_figures_entanglement.py` | [`README.md`](../README.md) |
| [`fig_window.png`](fig_window.png) | Largest pairwise concurrence along the flow, for 6, 10 and 12 central pairs | `figures_geometry.py` | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`fig_stage4_geometry.png`](fig_stage4_geometry.png) | Mutual information against distance, and entropy against the boundary cut | `make_figures_entanglement.py` | [`README.md`](../README.md) |
| [`corner_entropy.png`](corner_entropy.png) | Entropy of all 2047 regions of the 12 cone points against the edges they cut | `make_note_figures.py` | [`NULL_CONE_CONNECTIONS.md`](../NULL_CONE_CONNECTIONS.md) |
| [`hindsight_pairs.png`](hindsight_pairs.png) | How well a past measurement of a watched pair qubit can be guessed, with and without the later record | `hindsight_pairs.py` | [`HINDSIGHT.md`](../HINDSIGHT.md) |
| [`hindsight_control.png`](hindsight_control.png) | The same test for Spectre, periodic, random and uncoupled pairs: coupling strength matters, the tiling does not | `hindsight_control.py` | [`HINDSIGHT.md`](../HINDSIGHT.md) |

## Orientation classes and error correction

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`orientation_parity.png`](orientation_parity.png) | The minority orientation class on 559 tiles, and how few tiles tell the two classes apart | `make_note_figures.py` | [`SPECTRE_QEC_CODES.md`](../SPECTRE_QEC_CODES.md) |

## Flips and ribbons of the Spectre tiling

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`ribbon_1_silent_vs_active.png`](ribbon_1_silent_vs_active.png) | A ribbon that changes no pair, and one that changes many | `make_ribbon_figures.py` | [`README.md`](../README.md) |
| [`ribbon_2_window_position.png`](ribbon_2_window_position.png) | Why a ribbon is silent or active: where its tiles sit in the window | `make_ribbon_figures.py` | [`README.md`](../README.md) |
| [`ribbon_3_statistics.png`](ribbon_3_statistics.png) | Ribbon lengths, where ribbons end, and the gaps between pair sites | `make_ribbon_figures.py` | [`README.md`](../README.md) |
| [`tile_stacks.png`](tile_stacks.png) | Stacks of equally turned tiles on a patch and along ribbons | `tile_stacks.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`stack_trace.png`](stack_trace.png) | One ribbon with the direction of each stack; successive steps turn by 60 degrees | `stack_trace.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_map_forest.png`](ribbon_map_forest.png) | Every possible active ribbon on a level-5 patch, drawn as a forest of trees | `make_ribbon_maps.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_map_heat.png`](ribbon_map_heat.png) | How many step directions remove each tile, and the flipped tiles by kind | `make_ribbon_maps.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_map_phases.png`](ribbon_map_phases.png) | The same heat map at three phases, with the hub of each circled | `make_window_map.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_map_window.png`](ribbon_map_window.png) | The same tiles drawn in the window: the flipped ones are its rim | `make_window_map.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_fork_window.png`](ribbon_fork_window.png) | Which branch a ribbon takes at a fork, by the position of the fork in the window | `ribbon_fork_window.py` * | [`ROADMAP_QUANTUM_GRAVITY.md`](../ROADMAP_QUANTUM_GRAVITY.md) |
| [`ribbon_diffraction.png`](ribbon_diffraction.png) | Diffraction of the ribbon word and of the pair sites, with controls | `ribbon_diffraction.py` | [`README.md`](../README.md) |
| [`sieve_spectra.png`](sieve_spectra.png) | Ribbon rotation, Fibonacci word, square-free numbers and primes: which peaks survive at large length | `make_note_figures.py` | [`PRIMES_AND_MONOTILES.md`](../PRIMES_AND_MONOTILES.md) |

## The Hat Trick ball and its 12 cone points

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`hat_time_1_rings.png`](hat_time_1_rings.png) | Three tilings of the ball: no ring flipped, one, and two neighbours | `make_hat_time_figures.py` * | [`HAT_TIME.md`](../HAT_TIME.md) |
| [`hat_time_2_levels.png`](hat_time_2_levels.png) | Number of states per level, and the spectrum against the level | `make_hat_time_figures.py` * | [`HAT_TIME.md`](../HAT_TIME.md) |
| [`hat_time_3_chirality.png`](hat_time_3_chirality.png) | Left- and right-handed paths of flipped rings, and the values of the chiral term | `make_hat_time_figures.py` * | [`HAT_TIME.md`](../HAT_TIME.md) |
| [`cone_point_pairs.png`](cone_point_pairs.png) | The three pair classes of the cone points, and the ground-state correlation in each | `make_note_figures.py` | [`HOPF_SITES.md`](../HOPF_SITES.md) |
| [`seam_mirror.png`](seam_mirror.png) | Distance of 300 tilings from their mirror image: it grows with flipped rings and shows handedness, but not the chiral term | `make_note_figures.py` | [`HAT_SEAM_CHIRALITY.md`](../HAT_SEAM_CHIRALITY.md) |
| [`corner_majorana.png`](corner_majorana.png) | Majoranas on the hat corners: flux rule, chirality costs, and the coupling of the cone points | `corner_majorana.py` * | [`CORNER_MAJORANA.md`](../CORNER_MAJORANA.md) |

## Seams and other cone angles

| Figure | Shows | Drawn by | Explained in |
|---|---|---|---|
| [`seam_glue_3d.png`](seam_glue_3d.png) | A ball pentagon glued into the first gap of a wrapped Spectre patch | not in this repository | [`SEAM_CONES.md`](../SEAM_CONES.md) |
| [`seam_glue_compare.png`](seam_glue_compare.png) | Area strain and shear for three ways of attaching the ball: rigid, global and local bending | not in this repository | [`SEAM_CONES.md`](../SEAM_CONES.md) |
| [`seam_deficit.png`](seam_deficit.png) | Cone deficit at a seam corner against the angle of the gap | `seam_ledger.py` | [`SEAM_CONES.md`](../SEAM_CONES.md) |
| [`cone_480.png`](cone_480.png) | Hats around a cone point of 480 degrees, covered and left open | not in this repository | [`GAUGE_SEAM.md`](../GAUGE_SEAM.md) |
| [`square_hat_trick.png`](square_hat_trick.png) | The octahedral ball with six square holes, before and after one ring flip | not in this repository | [`GAUGE_SEAM.md`](../GAUGE_SEAM.md) |

