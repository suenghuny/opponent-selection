# Opponent selection · Phase 0

Install the project in a Python 3.10+ environment and run the small verification configuration.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python main.py pilot --config configs/phase0-smoke.json --output results/phase0-smoke
python main.py pilot-report --output results/phase0-smoke
```

The smoke configuration runs three PPO iterations per trial. For a convergence pilot, supply a separate JSON configuration and output directory. The `--mode fixed` and `--mode self-play` options run the two pilot arms separately, and `--game` restricts a launch to one game. The same command and output directory resume an interrupted run from its last saved iteration. Keep the configuration and software versions fixed when resuming. Each output directory allows one writer at a time.

An iteration collects `rollout_episodes` complete episodes with alternating learner roles, then takes `optimizer_epochs` passes over those learner decisions. The snapshot starts as a frozen copy of the initial learner and is replaced after every configured interval. Each validation check uses every initial policy as a fixed reference and reuses the same held-out-from-training random scenarios across checkpoints. The report counts plateau patience in validation checks and compares the rolling mean against its last sufficiently improved value. Plateau flags are diagnostic and training continues to the configured pilot limit.

Training interactions count OpenSpiel state transitions, including chance transitions. A simultaneous joint move counts as one transition and two player decisions. The logs also store learner decisions, episodes, training wall time, raw and normalized returns, and win/draw/loss rates. Raw and normalized returns are from the learner's assigned role. Mean normalized payoff is the validation metric for the plateau report. Aggregate plots interpolate each seed's curve over the common observed interaction range and show the sample standard deviation across seeds.

The manifest stores the configuration hash, dependency versions, game parameters, feature sizes, payoff bounds and policy IDs. Each trial stores iteration records and a rolling PyTorch checkpoint containing learner, optimizer and frozen snapshot state. Results, plots and checkpoints belong under the ignored `results/` directory. The smoke settings are for verification. Use convergence curves and plateau sensitivity to decide the eventual training budget and snapshot interval.

## Initial opponents

Random is uniform over legal actions for both games. The Leduc rules below give weights in fold, call/check, raise order. Each rule removes illegal actions and renormalizes the remaining weights.

| Leduc policy | Weights |
|---|---|
| Aggressive | 0.02, 0.18, 0.80 |
| Conservative | 0.55, 0.40, 0.05 |
| Card strength | Pair or top rank: 0.02, 0.23, 0.75. Middle rank: 0.20, 0.65, 0.15. Otherwise: 0.65, 0.30, 0.05. |
| Bluff | Unpaired bottom rank: 0.12, 0.23, 0.65. Otherwise: 0.08, 0.72, 0.20. |

Goofspiel uses private bids. OpenSpiel 1.6.11's point-difference variant subtracts the mean score from each player's score. The adapter doubles the two-player return to recover the full score margin. High-card and low-card play the corresponding remaining card. Prize-matching bids the legal card nearest the public prize. Reverse-matching mirrors the prize rank across the full deck before finding the nearest legal bid. Both matching policies break ties toward the lower card.

The payoff bounds are 13 for two-player Leduc and the sum of the prize cards for Goofspiel. The adapters use OpenSpiel information-state tensors and legal masks. See the [Leduc source](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/leduc_poker/leduc_poker.cc) and [Goofspiel source](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/goofspiel/goofspiel.cc).
