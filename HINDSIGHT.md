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

## What this does and does not show

- It does not break the uncertainty relation, which limits predictions. `Z` and `X` are never both measured in one run, and hindsight describes a guess about an outcome, not a state in which both are sharp.
- Nothing travels back in time. The later record is evidence about an earlier outcome, as in ordinary statistics. It is no support for backward-in-time effects in Orch OR or elsewhere.
- The tiling enters only through the couplings `W`. Whether the aperiodic arrangement matters was not tested; a control with the same pairs on a periodic patch is **not done**.
- **Not done:** three tiers with bridges, where the record of one tier might sharpen another; watching inside the geometry feedback; more than four qubits.

The unread record has a counterpart in gravity: Diosi's collapse dynamics has the mathematical form of a continuous watching whose record nobody has. What that means for counting reductions is worked out in [`brentharts/vo_vela`](https://github.com/brentharts/vo_vela), `scripts/counting_reductions.py`.

## Reproduce

    python3 hindsight_pairs.py --tests --figure        # about 5 minutes
