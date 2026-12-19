# Win probability as the downstream objective

The primary experiments record `selection_objective=expected_payoff` and
`training_objective=win_probability`. A selection file fixes the distribution
before optimization. PGDM controls probe ranking distortion for the original
payoff matrix only. Transferring these selections to win-rate optimization is an
empirical test. The payoff ranking guarantee does not extend to wins.

## Reproduction

Use the existing Exp2 environment from the repository root. On the machine used
for these runs, the Python environment is `/opt/miniconda3/envs/usv_wta`.

```bash
export PATH="/opt/miniconda3/envs/usv_wta/bin:$PATH"
export MPLCONFIGDIR=/tmp/opp-mpl
python -m pytest tests/ -q

python main.py exp1-win-br --base results/exp1-pgdm-pilot \
  --supplement results/exp1-greedy-only --workers 2 \
  --output results/win-objective/exp1-n35
python main.py win-report --input results/win-objective/exp1-n35

python main.py exp1-win-br --base results/exp1-expanded-greedy --workers 2 \
  --output results/win-objective/exp1-n100
python main.py win-report --input results/win-objective/exp1-n100

python main.py exp2-win-br --base results/exp2-full \
  --additional results/exp2-additional --output results/exp2-win-br
python main.py win-report --input results/exp2-win-br \
  --control results/exp2-exact-br/exact_br_runs.csv

python main.py exp2-win-gp --base results/exp2-full \
  --additional results/exp2-additional --reference results/exp2-win-br \
  --output results/exp2-win-gp --workers 8
python main.py win-report --input results/exp2-win-gp \
  --control results/exp2-combined/runs.csv \
  --verify-gp results/exp2-full results/exp2-additional
```

Use fresh output directories for new BR runs. To repeat the entire pipeline,
change all corresponding output, reference and report paths together. GP can
resume at completed-run boundaries using the same command. The GP manifest
pins the objective pair, configuration, training sources, original input hashes
and win BR reference. The process-local coefficient cache also keys on the
objective and pool hash. Each GP run has its own fitness cache. Omit both
`--additional` flags for original budgets only. The optional Exp2
`--control` CSV must cover exactly the same budgets and identities.

## Exp1

The existing evaluator in `experiments/exp1.py` maximizes the action values
`B P p`. Its ordinary response takes the smallest action index within the
configured payoff tolerance of the maximum. The historical Exact selector
can also report an optimistic action. For the matched control we verify and
use the ordinary training-only response, including for that selector.

The new experiment sets `W = (B > 0)` element by element. It maximizes
`W P p` and evaluates the chosen action on `W P q`. For mixed policies the
probability is `xᵀ W y`. A zero entry is a draw. This also means that tiny
positive entries in the original floating-point matrices count as wins.
Only action optimality uses the configured tolerance. The program checks the
result by summing probability mass on the winning pure pairs.

The old Exp1 files lack a historical cryptographic commitment to every
selection. We regenerate the seeded instance for comparison with the archived
arrays, check the distribution index against individual checkpoints, reconstruct
probe scores, verify the ordinary payoff response and record SHA-256 hashes.
The primary runs reuse saved selections. All always uses q. For N=35 we merge
the two sources only after checking their designs and matrices. The 66 failed
historical solver entries are listed in metadata and omitted from estimates.
The N=100 archive contains only the two Greedy methods. We add All and keep
this design separate. `--complete-baselines` can additionally construct missing
Random and cluster-mass K-medoids distributions using the original seed
schedule, distances, weighting and solver limits. This can take substantial
time. Generated distributions are stored in `constructed/`. Solver failures
are recorded individually and have no imputed target value.

## Exp2

The sample unit is a complete hand with one hidden opponent drawn from p.
The evaluator integrates that draw exactly. The two roles contribute equally.
For seat 0 it sums chance mass on positive seat-0 returns multiplied by
the opponent realization. For seat 1 it sums chance mass on negative seat-0
returns, which are positive seat-1 returns in zero-sum Leduc. Both indicators
are zero on a draw. The original signed chip coefficients remain separate.

Exact BR propagates these scores backward over legal action sequences.
The default policy chooses the lowest legal action ID within 1e-14 of the
maximum counterfactual training score. Secondary optimization propagates
pessimistic and optimistic target wins only for sensitivity analysis.
A separate traversal rebuilds the OpenSpiel history tree, propagates each
opponent's reach separately and groups histories at decision information sets.
It checks optimal training wins and fixed-policy target wins for both seats
to 1e-9. It reads the sign of each player's own terminal return. Chip-based
OpenSpiel BR values are never used as win optima.

All 315 frozen Exp2 selections were available. For missing selections,
the CLI uses a temporary directory, first checking a ZIP supplied with
`--selection-archive` and otherwise regenerating the distribution from the
saved selection configuration. It requires the historical SHA-256 digest.
For Random and All the historical selection time is available in the result.
Solver-specific timing fields can prevent exact reconstruction, in which
case an original backup is required. A present but mismatched file fails
validation. Every original and additional GP seed uses its historical
initialization hash. The existing GP engine receives the win coefficients,
so its cached fitness is the exact weighted win rate on p. It selects the
Soft champion by training fitness only. Full-pool diagnostics do not enter
selection. The same final trees are evaluated in Soft and Hard modes. Soft is
primary. The final win probabilities are independently reconstructed from
win, draw and loss masses. The report's `--verify-gp` option also traverses
the entire history tree independently for every saved champion in both seats
and execution modes, under both training and target mixtures. The GP policy class and its search both contribute
to any difference from exact BR.

## Files and interpretation

- `runs.csv` gives one row per selection for exact BR and one per matched
  optimization seed for GP. The BR rows include the target win range among
  training optima. Exp2 stores separate seat-specific wins and the policy
  actions or GP champion trees in JSON.
- `summary.csv` gives target win probabilities by pool and in aggregate.
  Exp1 also reports family and action-count combinations.
- `paired.csv` reports method minus comparator within the same pool and
  matched seed. A deterministic BR is reused across the Random selection
  seeds in its pool. `win_minus_payoff_training_*` compares target win rates
  for the two training objectives, holding the selector fixed.
  `exact_minus_gp_*` compares exact win BR with win-trained GP.
- `target_win.png` and `target_win.pdf` show the full-pool reference as a
  dashed line. Shading gives exploratory 95% bootstrap intervals.
- `metadata.json` and `report.json` record input provenance and reporting
  parameters. Estimates weight pools equally. Bootstrap intervals use 2,000
  draws with seed 570. Exp2 resamples pools and then matched seeds within
  pools. Only three pools are independent. Exp1 overall intervals resample
  the ten shared instance seeds as clusters across families and sizes.
  A single deterministic observation has no within-pool interval.

The optional objective-aligned reselection control is outside these primary
runs. No native-win selection matrix was substituted for the frozen payoff
matrix.

## Implementation report

The CLI changes are in `main.py`. The additive coefficient method is in
`games/leduc.py` and the independent history traversal is in
`games/win_tree.py`. Experiment code lives in `experiments/matrix_win.py`,
`experiments/leduc_win.py` and `experiments/win_inputs.py`. Reporting is in
`evaluation/win_report.py`. The GP engine and the selectors were reused
unchanged. The new regression tests are in `tests/test_win_objective.py`.
README.md links to this document.

The full test run passed 72 tests and 20 subtests. Coverage includes opposing
payoff and win-rate rankings, draws, mixed opponents, both seats, deterministic
tie decisions, GP fitness, independent champion checks, objective isolation,
checkpoint tampering, missing selection recovery and solver failure handling.

| Experiment | Observations | All target win rate |
| --- | ---: | ---: |
| Exp1, N=35 | 12,444 | 63.354% |
| Exp1, N=100 | 2,040 | 61.019% |
| Exp2, exact win BR | 315 | 61.618% |
| Exp2, win-trained GP Soft | 990 | 61.601% |
| Exp2, same champions in Hard mode | 990 | 61.601% |

The two GP rows refer to the same 990 training runs. The largest absolute
history-tree discrepancy was 2.34e-15 or less for exact BR and 5.45e-15 or
less across 7,920 GP seat checks. At All, the mean Soft GP target win rate
increased by 8.859 percentage points relative to the original chip-trained
Soft champions. The exploratory paired 95% interval is 7.147 to 10.573 points.
This is a comparison of optimization objectives at fixed opponent selection.

At K=3, PGDM-Greedy minus Problem-based-Greedy for Soft GP was 0.059
percentage points with a paired 95% interval from −0.018 to 0.179 points.
The three pools provide limited information about the ordering of selectors.
The optional attempt to supplement N=100 with additional K-medoids runs
encountered solver limits. Its partial artifacts under
`results/win-objective/diagnostics/` are excluded from the primary analysis.
The N=100 primary run covers every saved method. There is no historical
Random or K-medoids selection in that archive.
