# Opponent selection

The [primary experiment and payoff tables](PAYOFF.md) use independent holdouts and native returns. Run `payoff-freeze` before `payoff` to score two independent pools and audit isolation. Win-probability experiments are archived separately and excluded from these comparisons.

## Large-scale Leduc generalization

The [Exact BR protocol](LEDUC_LARGE.md) crosses 30 training pools with 10 shared OOD populations. It uses the original selection implementations, two-seat expected chips, independent ID holdouts and no friendly GP training. The [large configuration](configs/leduc-large.json) and [smoke configuration](configs/leduc-large-smoke.json) have separate results directories. Use the existing experiment environment with OpenSpiel, NumPy, SciPy, PyTorch and Matplotlib from the repository root.

Run the following commands in order for the large study. Repeat an interrupted command with the same output and configuration to resume.

```sh
python main.py leduc-large pools --config configs/leduc-large.json --output results/leduc-large --workers 8
python main.py leduc-large freeze --config configs/leduc-large.json --output results/leduc-large --workers 8
python main.py leduc-large ood --config configs/leduc-large.json --output results/leduc-large --workers 8
python main.py leduc-large evaluate --config configs/leduc-large.json --output results/leduc-large --workers 8
python main.py leduc-large report --config configs/leduc-large.json --output results/leduc-large --workers 8
```

For a small end-to-end check, use this loop instead.

```sh
for stage in pools freeze ood evaluate report; do
  python main.py leduc-large "$stage" --config configs/leduc-large-smoke.json --output results/leduc-large-smoke --workers 2 || break
done
```

## Phase 0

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

## Static opponent selection

Install with `python -m pip install -e ".[later-phases]"`. Rows are evaluated policies and columns are candidate opponents.

```python
from selection.static import select_static

result = select_static([[1, 0, -1], [0, 1, -1]], 2, q=[.2, .3, .5],
                       method="k-medoids", weighting="cluster-mass", seed=7)
print(result.selected_ids, result.assignments, result.weights)
print(result.radius, result.weighted_mean_distance)
```

Choose `random`, `strong`, `k-center`, `k-medoids`, `diverse` (greedy pilot), or `all` (K=N). The reference q defaults to uniform. Weights follow sorted zero-based selected IDs. Assignments use original column IDs. Centers represent themselves and other ties use the smallest center ID. Reuse the same seed for Random across weightings. Optimal center sets may differ across solver versions.

Experiment 1 labels the K-center variants Uniform and Proposed. K-medoids-uniform and K-medoids-cluster-mass share a second set of centers. Both objectives use SciPy MILP. Cluster-mass W1 equals the reference-weighted mean nearest distance. Uniform W1 uses finite transport. The strict reversal rate excludes pairs tied in either ranking and is undefined when no strict pairs remain.

## Experiment 1 · Synthetic matrix games

```sh
python -m pip install -e '.[exp1]'
python main.py exp1 --config configs/exp1-smoke.json --output results/exp1-methods-default-smoke
python main.py exp1-report --output results/exp1-methods-default-smoke
```

Omit `--methods` to run all 15 methods. To run only the two greedy selectors, use the following commands.

```sh
python main.py exp1 --config configs/exp1-smoke.json --output results/exp1-methods-greedy-smoke --methods Problem-based-Greedy PGDM-Greedy --workers 2
python main.py exp1-report --output results/exp1-methods-greedy-smoke
```

Use exact method IDs separated by spaces or commas. The greedy pair uses continuous LPs for weighting and evaluation and makes zero MILP calls. Even `All` and `Exact` run only when included. To resume, use the same set of methods. Order and duplicates do not affect the configuration hash. Use a fresh output directory when changing the set.

Both Exp1 configurations automatically include Problem-based-Greedy by default. It minimizes the largest absolute probe payoff error on each tentative support. It shares PGDM-Greedy's candidate order, numerical ties, shortcuts and LP limits. Each K starts a fresh search.

```python
from selection.exp1 import Solver, problem_based_greedy

result = problem_based_greedy([[1, 0, -1], [0, 1, -1]], [.2, .3, .5], 2,
                              Solver(feasibility=1e-9, time_limit=30))
print(result.support, result.probabilities, result.objective, result.history)
```

See `figures/greedy_compression.png` and `statistics/greedy_compression.csv` for K<N, and `statistics/greedy_full_budget.csv` for K=N. Paired differences use common successful instances. The runtime table includes interrupted selection attempts. Use a fresh output path for each code revision.

PGDM-Greedy uses only probe payoffs and a supplied reference distribution. Each step adds one opponent and reoptimizes all selected probabilities with a HiGHS LP. The LP minimizes the range of probe payoff residuals on that support. Greedy support selection has no global optimality guarantee. The solver limit applies to each call, so total search budgets can differ.

```python
from selection.exp1 import Solver, pgdm_greedy

result = pgdm_greedy([[1, 0, -1], [0, 1, -1]], [.2, .3, .5], 2,
                     Solver(feasibility=1e-9, time_limit=30))
print(result.support, result.probabilities, result.objective, result.metadata)
```

Inspect `figures/gap_discrepancy.png`, `statistics/pgdm_comparisons.csv` and `report.md`. Selected IDs can include zero-weight slots. The K=N shortcut returns the reference distribution. Interrupted searches retain the last complete distribution and elapsed time in raw results. The configuration runs all methods automatically.

The distance ablation adds K-center-ranking-cluster-mass and K-medoids-ranking-cluster-mass. For standalone selection, pass `metric="ranking"` to `select_static` with `weighting="cluster-mass"`. The default remains `metric="payoff"`. Both use the same probe matrix. For each column pair, ranking distance takes the range of row payoff differences and ignores common shifts.

Inspect `tables/distance_ablation.csv` for levels, `statistics/distance_ablation.csv` for paired changes, and the distance_outcomes and distance_certificates figures. Standalone selection time includes distance construction, support selection and weighting even when shared. Evaluation overhead is separate. The tighter bound applies to fixed distributions on the measured rows.

Problem-based-probe optimizes support and probabilities using the probe matrix A. Problem-based-full is a full-information reference using pure-action payoffs C. The report compares both errors for every method. Use a fresh output directory when changing revisions.

The smoke configuration uses two independent random game instances with four actions, eight policies and opponent budgets 1, 3 and 8. Repeating the experiment command with the same output directory reuses recorded trial checkpoints. Reporting reads saved raw data and creates CSV statistics, PDF and PNG figures, LaTeX tables and a Markdown summary. Blank metrics denote missing values in CSV files.

The ordinary best response selects the lowest action index within the configured payoff tolerance of the maximum. Exact reports the optimistic cardinality-constrained payoff, as well as the ordinary and worst payoffs across its best-response tie set. The scatter uses the first configured seed and the nearest configured action count and budget when the prescribed settings are absent. Review the pilot before expanding the grid.

The larger pilot follows the proposed grid in `EXPERIMENTS.md`. It uses random, low-rank and cyclic games with 4, 10 and 50 actions, 10 instance seeds per family and size, 35 candidate policies per instance, and opponent budgets 1, 3, 5, 7, 10 and 35. The 90 instances yield 12,510 trial records, including 10 Random replicates per instance and budget. The time limit applies to each solver call.

```sh
python main.py exp1 --config configs/exp1-pilot.json --output results/exp1-pb-greedy-pilot-v2 --workers 8
python main.py exp1-report --output results/exp1-pb-greedy-pilot-v2
```

Omit `--reuse-from` for a new pilot without a prior results directory. Import uses the same configuration and compatible versions of the earlier Experiment 1 code. It recomputes trials missing the revised metrics, carries over compatible successful results and recomputes Diverse with farthest-pair greedy selection. A restart of the same output directory reuses its saved checkpoints automatically, including the source directory recorded for imports.

Each worker handles an independent instance and runs one solver thread at a time. Uniform finds the minimum feasible radius using SciPy MILP and binary search. Proposed shares the centers and assignments. Exact tests actions in descending target payoff order and stops at the first feasible distribution after proving higher-priority actions infeasible. The CSV records the call count and elapsed time for MILP and transport LP. The runtime report excludes imported trials from the new performance estimates.

## Exp2 · Genetic programming in Leduc Poker

Install with `python -m pip install -e ".[exp2]"` (OpenSpiel 1.6.11). Run the pilot in a fresh directory. The four commands below use the reviewed pilot path.

```sh
python main.py exp2-pool --config configs/exp2-pilot.json --output results/exp2-pilot-v2 --workers 4
python main.py exp2-matrix --config configs/exp2-pilot.json --output results/exp2-pilot-v2 --workers 4
python main.py exp2 --config configs/exp2-pilot.json --output results/exp2-pilot-v2 --workers 4
python main.py exp2-report --output results/exp2-pilot-v2
```

Review pool diagnostics before training. Repeating a stage validates the saved configuration, sources and environment. The training command resumes incomplete runs from the last atomic generation checkpoint. A completed failure remains recorded. Use a new directory after a configuration, code or dependency change. Existing results can be reported from their saved tables.

See `report.md`, `comparison-k3.png`, `runs.csv`, `generations.csv`, `summary.csv`, `paired.csv` and `equal_budget.csv`. Each pool stores the full probability table and information-state keys, MCCFR seeds, raw payoff and distance matrices, selection records and champion trees in generation order. See [Exp2 protocol](EXP2.md) for encodings, budgets, inference and pilot limitations. The full 390-run configuration is opt-in after review. Use `configs/exp2.json` and a separate `results/exp2-full` directory for all four stages. Exp1 configurations, including `configs/exp1-expanded.json`, are independent.

### Exact hand outcomes for saved Exp2 runs

```sh
python main.py exp2-winrate --output results/exp2-full --workers 8
```

This command reads the historical run manifest, pool tables and final champion trees. It evaluates both seats against every opponent for Soft and Hard, without training or regenerating any policies. All new files go under `winrate/`. See `report.md` and `comparison_soft.png` / `comparison_hard.png` for percentages and expected chips per hand. CSV rates are probabilities in [0,1]. Failures are recorded in `winrate/metadata.json` and give the command a nonzero exit status. Use `exp2-winrate` directly on historical results. Training commands still enforce their original source and environment checks.

### Exp2 additional budgets and combined report

The original experiment in `results/exp2-full` stays read-only. Run from the project root in the original training environment (Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, OpenSpiel 1.6.11, Matplotlib 3.11.2). On the experiment machine the matching interpreter is in the `usv_wta` Conda environment.

```sh
export PATH="/opt/miniconda3/envs/usv_wta/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python -m experiments.exp2_extend --base results/exp2-full --config configs/exp2-additional.json --output results/exp2-additional --workers 8
python main.py exp2-winrate --output results/exp2-additional --workers 8
python -m evaluation.exp2_combined --base results/exp2-full --additional results/exp2-additional --output results/exp2-combined
```

Use the extension command to resume. It checks the base metadata, configuration, environment, pool/matrix files and matched initial populations. It records a separate extension fingerprint. The normal `exp2` training command includes All, so it is not the command to use for this incremental run. The combined analysis expects the original `winrate/` artifacts and joins results by pool, method, K and replicate, checking hashes and reconstructed payoff. Open `results/exp2-combined/report.md` or the `all_k_soft`, `all_k_hard` and `all_k_cost` plots in PNG/PDF. CSV rates are probabilities.

### Exact best response for Exp2

Evaluate the frozen selections and compare against the saved GP champions in a fresh directory.

```bash
python main.py exp2-exact-br --base results/exp2-full \
  --additional results/exp2-additional --output results/exp2-exact-br
```

Omit `--additional` for the original budgets alone. See [Exp2 evaluation details](EXP2.md#exact-best-responses-to-saved-selections) for tie handling, OpenSpiel validation and paired estimates.

### Historical win-probability experiments

[Win-rate experiments and commands](WIN_OBJECTIVE.md) describe `exp1-win-br`, `exp2-win-br`, `exp2-win-gp` and `win-report`. These experiments use frozen payoff-based selections and optimize positive-return probability. The existing `exp2-winrate` command evaluates saved chip-trained champions and serves as a control.
