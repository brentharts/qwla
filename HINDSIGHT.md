# Does hindsight sharpen a pair qubit?

`SPECTRE_QUANTUM_UNIVERSE.md` listed measurement as something the network does not do. This note adds it, for one tier, and asks a question taken from an experiment: Li, Duan, Jia, Moelmer and Xiao ([arXiv:2611.08104](https://arxiv.org/abs/2611.08104)) watched a large atomic spin weakly and continuously, and found that guesses about a *past* measurement of either of two conjugate variables, made with the record from before and after it, beat the limit that holds for predictions. Does the same hold for the pair qubits? It does. Script: `hindsight_pairs.py`.

Labels as in the roadmap: **Exact**, **Numeric**, **Known**, **Definition**, **Not done**. The experiment was read through an automated summary of the paper, not end to end.

## The set-up (Definitions)

- **System.** The four pair qubits nearest the centre of the 71-tile tier, with the network's own Hamiltonian and flow defaults, starting from `|0000>`. No bridges to other tiers and no geometry feedback.
- **Watching.** `Z` and `X` of every pair are watched at rate `k`: each step gives a noisy reading `dY = 2 sqrt(eta k) <A> dt + dW`, and a share `1 - eta` of the information is lost. This is a choice; nothing in the tiling says what should watch the pairs.
- **The question.** At `t = 8` one pair is really measured, `Z` in half of the runs and `X` in the other half. The *forward* guess uses the record before `t`. The *hindsight* guess also uses the 8 time units after it, through the effect matrix `E` of the past quantum state (Gammelmark, Julsgaard and Moelmer, [arXiv:1305.0681](https://arxiv.org/abs/1305.0681); **Known**).
- **The yardstick (Exact).** For any qubit state `<Z>^2 + <X>^2 <= 1`, so every forward guess has `Var Z + Var X >= 1`. No guess at all gives 2.

## Results (Numeric; 4000 runs per point and per observable)

![Var Z plus Var X of forward and hindsight guesses, against the watching rate and the share of the record kept](figures/hindsight_pairs.png)

**Figure.** Lines: the variance each guess claims. Points: its score against the outcomes drawn, with 2 standard errors. For the two controls lines and points are both the score. Shaded: below the limit on predictions.

| watching rate `k / J` | 0.1 | 0.2 | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|---|
| forward | 1.41 | 1.43 | 1.29 | 1.19 | 1.13 | 1.03 | 1.00 |
| hindsight | 1.12 | 0.97 | 0.82 | 0.73 | 0.70 | 0.58 | 0.55 |

(scores; standard error 0.02)

- **Hindsight passes the limit** from `k` of about `0.2 J` upwards, and reaches 0.55 at `10 J`. The forward guess comes down to 1 and stops there, as it must.
- **The guesses are honest.** The variance each guess claims equals its score against the drawn outcomes, to within the errors, at every point.
- **It needs the right record.** With the later record of a *different* run the score is 1.70 to 2.01, worse than ignoring the later record.
- **Loss matters.** At `k = 2 J` more than about 60% of the record must be kept: the score is 1.08 at `eta` = 0.6 and 0.82 at 0.8.
- **Both observables must be watched for the full effect.** Watching `Z` alone at `2 J` gives 0.93 in hindsight. `Z` is then known almost perfectly (0.04) and `X` hardly at all (0.88).
- **If nobody reads the record** the pairs lose their coherence just the same, and the best guess is close to a coin toss (2.00 from `k = J` up).

Checks (`--tests`): the unwatched evolution is that of `tri_spectre_qc.py`; the average over runs follows the dephasing master equation at `eta` = 1 and 0.5; the forward-pushed weights equal `Tr(P rho P E)` with `E` pulled back independently; and every single forward state obeys the limit.

## Does the tiling matter? (Numeric; negative)

`hindsight_control.py` repeats the test with the same bump-and-dent pair placed in other ways. A cluster is a pair and its three nearest pairs. All 501 such clusters away from the edge of the 4401-tile patch fall into 8 arrangements, one of which makes up 59%. They are compared with four periodic lattices of the same density of pairs, with 16 random placements of the same density, and with uncoupled pairs.

![Forward and hindsight scores of Spectre, periodic, random and uncoupled clusters, against the strength of the couplings, at three watching rates](figures/hindsight_control.png)

**Figure.** Each point is one cluster. Orange: the 8 Spectre arrangements, sized by how often they occur. Blue squares: periodic lattices; blue lines: the same lattices with all couplings multiplied by a number. Grey: random placements. Open symbols: forward guess; filled: hindsight.

Hindsight scores, the periodic lattices taken at the coupling strength of the Spectre clusters:

| watching rate `k / J` | Spectre (mean) | periodic, four lattices | random (mean) | uncoupled |
|---|---|---|---|---|
| 0.2 | 0.991 | 0.945 to 1.013 | 0.971 | 0.842 |
| 1 | 0.751 | 0.734 to 0.753 | 0.777 | 0.639 |
| 5 | 0.588 | 0.586 to 0.592 | 0.617 | 0.545 |

(standard error about 0.005; 8000 runs per cluster, rate and observable)

- **No Spectre effect.** At every rate the Spectre value lies inside the range of the periodic lattices. The same holds for the forward guess, except that at `5 J` it is 0.001 above the range, well inside the error.
- **Strength is what counts.** The scores rise with the rms coupling, and at `k = J` and above all the arrangements fall on nearly one curve. The random placements score worse on average because some of their pairs come closer and couple more strongly.
- **Coupling hurts.** Uncoupled pairs are guessed best, forward and in hindsight. A likely reason, not tested, is that coupled pairs become entangled, so that less can be said about each one alone.
- **The pattern matters a little under weak watching.** At `k = 0.2 J` periodic lattices of equal strength differ by up to 0.07. The most common Spectre arrangement (1.004) is near the triangular lattice with three axes (1.013), at the upper end. This is a difference between patterns, not between periodic and aperiodic.

**Why four pairs could not have shown more (Exact).** Any finite cluster cut from the tiling can be repeated periodically, with the same six couplings and so the same scores. Aperiodicity is a statement about how arrangements follow one another over long distances. A test of it needs a quantity that depends on many pairs at once, and a comparison with periodic approximants of the tiling itself.

Limits: 42% of the pairs have a third and a fourth neighbour at the same distance, and the choice between them is arbitrary; the 8 arrangements differ from each other by at most 0.06. Runs here start from random basis states. The scores in this section are the variances the guesses claim, which agree with the scores against drawn outcomes (mean absolute difference 0.008).

## What this does and does not show

- It does not break the uncertainty relation, which limits predictions. `Z` and `X` are never both measured in one run, and hindsight describes a guess about an outcome, not a state in which both are sharp.
- Nothing travels back in time. The later record is evidence about an earlier outcome, as in ordinary statistics. It is no support for backward-in-time effects in Orch OR or elsewhere.
- The tiling enters only through the couplings `W`, and for four pairs it makes no difference that a periodic lattice would not (previous section). The effect is one of continuous watching in general, not of the Spectre.
- **Not done:** three tiers with bridges, where the record of one tier might sharpen another; watching inside the geometry feedback; more than four qubits.

The unread record has a counterpart in gravity: Diosi's collapse dynamics has the mathematical form of a continuous watching whose record nobody has. What that means for counting reductions is worked out in [`brentharts/vo_vela`](https://github.com/brentharts/vo_vela), `scripts/counting_reductions.py`.

## Reproduce

    python3 hindsight_pairs.py --tests --figure        # about 5 minutes
    python3 hindsight_control.py --figure              # about 15 minutes on two cores
