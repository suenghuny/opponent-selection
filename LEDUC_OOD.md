# Frozen Leduc OOD pilot

Run these commands from the project root in the existing OpenSpiel, SciPy and PyTorch environment. The generator reads the training pool for exclusion checks and never opens the frozen friendly policy arrays. The evaluator requires a sealed panel. Both commands require fresh destinations and publish atomically after validation.

```sh
python main.py leduc-ood-generate \
  --frozen results/payoff/frozen-leduc \
  --config configs/leduc-ood.json \
  --output results/leduc-ood-population \
  --seed 20261221 --workers 8

python main.py leduc-ood \
  --frozen results/payoff/frozen-leduc \
  --population results/leduc-ood-population \
  --id-results results/payoff/leduc \
  --output results/leduc-ood-generalization \
  --workers 8
```

## Fixed design

The pilot uses 20 strategies per family. The root seed, independent child seeds, algorithm settings, actual checkpoints, rule parameters, software versions, policy hashes and archive digest are recorded in the panel manifest. Each stochastic policy uses the first uint32 from NumPy SeedSequence([root seed, zero-based family index, zero-based policy index]). A duplicate or training match within 1e-10 at every entry rejects the entire panel. No performance-based replacement is permitted.

- Vanilla CFR and CFR+ are related-algorithm shifts from MCCFR. Both use OpenSpiel full-tree alternating updates. Vanilla accumulates signed counterfactual regrets and uses regret matching on the positive part. CFR+ clips accumulated regrets to zero after each player update. Both export the solver's reach-weighted average policy at the 20 specified iteration counts. CFR+ additionally weights averages linearly by iteration. No seed variation is claimed for these deterministic solvers.
- NFSP uses 20 independent CPU self-play runs, five per checkpoint of 10k, 20k, 30k and 40k episodes. Each player has independent Q, target Q and supervised average networks with the OpenSpiel information-state tensor as input, two 64-unit ReLU layers and three outputs. Each player independently enters approximate BR mode with probability 0.1 each hand. Its legal epsilon-greedy decisions enter a uniform reservoir. Other hands sample the legal average strategy. All transitions enter FIFO replay. Rewards are terminal chips, zero between decisions. DQN uses masked target maxima, Huber loss and discount 1. The average strategy uses masked cross entropy. Adam settings, linear epsilon decay, update cadence and buffer sizes are in the JSON. Each exported row uses the acting player's supervised network with a masked softmax. CPU workers train independently. The full panel requires 500,000 NFSP episodes.
- Random Behavioral draws independent legal Dirichlet vectors at each information set, cycling through the five specified concentrations. Illegal actions have zero mass.
- Rule-based draws four independent uniform parameters from the configured ranges. With ranks divided by two, strength is 1 for a pair and otherwise 0.1 + 0.55 private + 0.13 visible (private − public). Pressure sums normalized chips to call, normalized current-round raises and the last opposing raise indicator. Fold, call and raise weights are respectively fold × (1 − strength) × (1 + pressure), call × (0.35 + strength), and aggression × (strength² + bluff × (1 − strength)) / (1 + pressure). Mask and renormalize.
- Each Best Response targets one independent legal Dirichlet policy using its recorded seed and concentration. The reference hash permits replay. Sequence-form backward induction picks the lowest legal maximizer within 1e-14, with OpenSpiel checking the optimum. These references never use the friendly strategies or selection results.

## Evaluation and interpretation

The 1,305 policies from three pools keep their original selection probabilities. K is 3, 5, 10, 15, 20, 25, 30 or 35. All uses 40. The evaluator checks each original selection and training payoff and verifies the stored ID mean against its original 40 opponents. Both seat payoffs are computed exactly, then averaged. Every OOD opponent receives 1/120. For each optimizer and pool, repeated runs are averaged before taking equal pool means. Random retains its paired selection and GP seed, with no Cartesian expansion.

The primary result in `summary.csv` is mean OOD chips per hand. The minimum family mean and population standard deviation over 120 opponent payoffs are computed per policy before aggregation. Family results also appear in `instances.csv`. The signed ID minus OOD difference can reflect opponent strength and exploitability. It does not establish overfitting. All is a finite-training baseline. Paired differences subtract the competitor from PGDM within pool and report sample SD and descriptive wins, ties and losses with the configured absolute tolerance. Three independent pools support descriptive comparisons only. Retain all signs and all families.

Policy distance is total variation averaged equally over information sets. Payoff distance is the maximum absolute chip difference over probes from the union of training and OOD strategies. The additional pairwise CSV indexes training rows by 40 × pool number + local index. Diagnostics include mean entropy in nats and mean two-seat OpenSpiel BR value against each family. They are computed after the panel is frozen and cannot change its composition. The same diagnostics apply to both optimizers.

## Extensions

Use new independent training archives and corresponding existing freeze and ID outputs, passing matching `--base` to both commands and `--additional` to evaluation when applicable. Defaults are `results/exp2-full` and `results/exp2-additional`. The pool count follows the snapshot. For each additional panel choose a fresh root seed and distinct positive `--replicate` at generation, with new destinations. Replicate r shifts deterministic CFR checkpoints by 500r, so later panels also change training stage. Keep this design difference explicit in cross-panel reporting. Do not count repeated evaluations of a training pool as new independent training pools.
