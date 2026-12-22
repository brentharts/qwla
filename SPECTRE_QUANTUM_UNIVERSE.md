# Beyond Regular Lattices: A Quantum Network on Einstein Spectre Monotiles

## Abstract

Standard architectures for quantum computation and lattice-based quantum simulation assume periodic, translationally invariant grids. Drawing on Seth Lloyd's thesis in *"The Universe as Quantum Computer"* (2013) [1], we explore what changes when the periodic lattice is replaced by a chiral, aperiodic Einstein Spectre monotile network, instantiated across three entangled substitution tiers of **71**, **559**, and **4401** tiles. The substrate is an exact aperiodic tiling; the quantum rules placed on it are definitions of a toy model.

*Updated 2026-12-22 to match the code (`quantumspectremodel.py`, `tri_spectre_qc.py`). Earlier versions described tiers of 9, 71 and 559 tiles, a qubit on every vertex, and feedback through vertex twists. None of these is what the network does now.*

---

## 1. From Periodic Quantum Cellular Automata to Aperiodic Monotiles

In *"The Universe as Quantum Computer"*, Seth Lloyd argues that while classical cellular automata (proposed by von Neumann, Ulam, Zuse, and Fredkin) fail to reproduce Bell-inequality-violating quantum correlations without exponential classical overhead $O(2^N)$, **quantum cellular automata (QCAs)** and Feynman–Lloyd universal quantum simulators naturally capture local physical dynamics [1]. Specifically, Lloyd notes that any homogeneous, local quantum dynamics maps directly onto a quantum cellular automaton.

However, physical spacetime at microscopic scales—or engineered topological quantum processors—need not be restricted to periodic square or hexagonal arrays:

* **Qubits Without Periodicity:** The Einstein **Spectre** monotile is a 14-sided chiral polygon that tiles the plane only aperiodically. A qubit sits on each **bump-and-dent pair**: two tiles whose flat 14th vertices meet each other and no other vertex. A tile can carry the bit only together with a partner, so there is one qubit per pair, not one per vertex.
* **A Difference From Lloyd's Setting:** The pairs interact through dipole couplings of both signs that fall roughly as $r^{-3}$, and every two pair qubits of a tier are coupled. The rule is therefore not strictly local, and the network is not a quantum cellular automaton in the strict sense. Truncating the couplings to neighbouring pairs would make it one; that is **not done**.
* **Discrete Cutoffs and Finite Quantum Information:** Lloyd emphasizes that a short-distance cutoff is required so that the quantum information within a finite region remains finite [1]. In our Spectre architecture the pairs provide it: a finite patch has a finite number of them (6, 82 and 804 in the three tiers), so a finite number of qubits. Each tile provides a discrete, bounded geometric cell (14 vertices and 28 cubic Bezier handles) whose inflation under substitution is governed by an exact integer recurrence.

---

## 2. Hierarchical Inflation ($71 \to 559 \to 4401$) and Multi-Scale Entanglement

Unlike periodic grids where coarse-graining simply rescales a square block by $L \times L$, the Spectre substitution system inflates single Spectres and 2-tile *Mystic* clusters according to:

$$\text{Mystic} \mapsto 1\,\text{Mystic} + 6\,\text{Singles} \quad (8\text{ tiles})$$

$$\text{Single} \mapsto 1\,\text{Mystic} + 7\,\text{Singles} \quad (9\text{ tiles})$$

Both populations satisfy the second-order linear recurrence:

$$N_k = 8N_{k-1} - N_{k-2}$$

Starting from a single Spectre ($N_0 = 1$), the substitution yields $N_1 = 9$, **$N_2 = 71$**, **$N_3 = 559$**, and **$N_4 = 4401$** tiles, with 0, 6, 82 and 804 bump-and-dent pairs. The 9-tile patch has no pair and so cannot carry a qubit, which is why the tiers start at $k = 2$. In `TriSpectreNetwork`:

1. **Three Scale-Coupled Processors (`QC-71`, `QC-559`, `QC-4401`):** Each generation $k \in \{2, 3, 4\}$ is a separate exact patch with its own pair qubits and couplings. The three registers are parts of one joint `State`, so the tiers can be entangled. A state simulator cannot hold 804 qubits, so each tier has a budget (4 by default), filled from the pair nearest the centre outwards.
2. **Cross-Scale Entanglement Bridges:** Controlled gates (`CX` and `CZ`) link chosen anchor pairs across the three tiers. The bridges are put in by hand, so the entanglement between tiers they create is a design choice and not a finding. Entanglement *within* a tier does arise from the couplings, but as a finite-size effect: the CHSH value exceeds the classical bound 2 (up to 2.33 at 10 pairs) and no longer does at 16 pairs (Roadmap, Stage 2).

![The nested levels in the 4401-tile patch, and pair qubits taken from three of them](figures/fig_nesting.png)

**Figure.** (a) The level-4 patch with the levels inside it: 9 tiles in 71 in 559 in 4401. (b) Sixteen pair qubits taken from the nesting, coloured by the level at which each pair first appears, with their dipole couplings. Drawn by `figures_geometry.py`.

---

## 3. "The Bit Meets the Erg": Bidirectional Geometry–Quantum Dynamics

A central theme of Lloyd's 2013 paper is that physical reality emerges from *"a dance between equal partners, information and energy, where first one takes the lead and then the other. The bit meets the erg, and the result is the universe"* [1].

In our Spectre monotile model (`quantumspectremodel.py` + `tri_spectre_qc.py`), geometry and quantum state act on each other in two explicit steps:

| Direction | Mechanism in `TriSpectreNetwork` | Physical / Computational Interpretation |
| :--- | :--- | :--- |
| **Geometry $\to$ Qubits** | The exact centroids of the tiles in each pair fix the couplings $W_{pq}$ in $H = -J \sum_p X_p + \kappa \sum_{p<q} W_{pq} Z_p Z_q$, which the tiers follow in Trotter steps. | Where the tiles sit decides how strongly, and with which sign, two bits interact. |
| **Qubits $\to$ Geometry** | $\langle Z_p \rangle \in [-1, 1]$ moves the flat vertex $P_8$ of both tiles of pair $p$ by $\pm h \langle Z_p \rangle$. One tile gains the area $a h \langle Z_p \rangle$ and its partner loses it. | The bit is visible as area, and the area of the pair is conserved exactly. |

The tile areas respond by a large fraction: after two default cycles the tiles of the pair qubits range from about 6.6 to 9.8, around an undisturbed area of $3 + 3\sqrt{3} = 8.196$, in all three tiers, while every pair keeps its sum. The curve strength of the Bezier edges plays no part, because the area of a tile does not depend on it.

**The loop is not closed.** The couplings $W$ are computed once, when the network is built, from the undisturbed tiles. The displaced vertices do not change them, so the geometry records the quantum state but does not steer it back. Recomputing $W$ from the displaced tiles after two default cycles would change single couplings by up to 0.015 to 0.026, against a largest coupling of 0.058, so closing the loop would matter. **Not done.**

---

## 4. Randomness, Order, and Complexity on an Aperiodic Substrate

Lloyd resolves the paradox of why simple physical laws and simple initial conditions yield a richly structured universe by invoking **quantum fluctuations as "typing monkeys" programming a universal quantum computer** [1]:

* Short, random bitstrings generated by quantum fluctuations seed algorithmic processes that unfold into intricate, ordered structures (fractals, mathematical constants, and physical hierarchies).
* In the **Tri-Spectre Quantum Computer**, the initial state is $|00\dots0\rangle$: every pair has its bump on the same side. The evolution is unitary and deterministic, driven by the tunnelling $J$ and the couplings $W$. No measurement is made during a cycle, so no quantum randomness enters it; `State.measure` is available but unused. (A separate study, [`HINDSIGHT.md`](HINDSIGHT.md), watches the pair qubits of one tier continuously, outside the network's cycle.)
* The irregularity therefore comes from the substrate. Although the tiling follows from a short deterministic grammar ($N_k = 8N_{k-1} - N_{k-2}$), no two pairs need have the same surroundings, and the couplings inherit that. Whether adding measurement would "program" such a network in Lloyd's sense, producing structural complexity from random seeds, is a question this model could test. **Not done.**

---

## 5. Summary of Conceptual Pillars

1. **Aperiodic Substrate:** Moves the idea of a universe of interacting qubits from regular lattices to chiral Einstein Spectre monotiles, with one qubit per bump-and-dent pair.
2. **Exact Tiers, Chosen Bridges:** Three exact substitution generations (**71**, **559**, and **4401** tiles) share one quantum state, linked by `CX`/`CZ` bridges set by hand.
3. **Matrix-Free Functional Execution:** Implements state evolution via `pyfunctional` streams over `frozenbitarray` basis states, keeping the algebraic action of every gate transparent.
4. **Area as a Record of the Bit:** $\langle Z_p \rangle$ moves the flat vertex of both tiles of a pair, changing their areas exactly and oppositely. The effect does not yet act back on the couplings.

---

## References

[1] **Seth Lloyd**, *"The Universe as Quantum Computer"*, `arXiv:1312.4455 [quant-ph]`, December 16, 2013. Available at: [https://arxiv.org/abs/1312.4455](https://arxiv.org/abs/1312.4455)

[2] **David Smith, Joseph Samuel Myers, Craig S. Kaplan, and Chaim Goodman-Strauss**, *"A chiral aperiodic monotile"*, `arXiv:2305.17743 [math.CO]`, 2023.
