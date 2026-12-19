# Matrix population generalization

Run from the repository root with the existing experiment environment and both original training archives available. The destination must be fresh. The evaluator never calls a solver, trains a policy or reads holdout outcomes.

```sh
python main.py matrix-population \
  --frozen results/matrix-generalization/frozen \
  --output results/matrix-population-generalization \
  --workers 8
```

The command verifies the snapshot fingerprint, training source hashes and selection checkpoints. It requires both optimizers for every archived selection. Unknown generator hashes, incompatible configurations or mismatches stop publication. The two reviewed versions of `experiments/exp1.py` construct each opponent stratum with `rng.dirichlet(np.full(m, alpha), size=count)`. Each component has mean α/(mα) per action. The mixture therefore has mean μ = 1/m per action. By linearity the exact payoff is aᵀBμ. The oracle is the largest component of Bμ. All uses the original finite training pool and is a separate baseline.

## Reading the files

- `runs.csv` identifies each frozen policy by instance filename stem, zero-based policy index, policy hash and selection checkpoint hash. The signed gap is training payoff minus population payoff. The absolute gap is averaged after taking absolute values. Neither gap ranks policy quality. Use population payoff and population regret.
- `mean_preservation.csv` contains one row per selection shared across optimizers. E_train and E_population are L2 distances of the selected mean from the training and population means. E_payoff and E_population_payoff are infinity norms after applying B to those differences.
- `instances.csv` averages repeats before `summary.csv`, `family_summary.csv`, `size_summary.csv` and `family_size_summary.csv` give instances equal weight. All appears once at K=35 per optimizer and group, and is reused across budgets in plots and comparisons.
- `paired_comparisons.csv` reports PGDM minus each competitor in population payoff. Positive differences favor PGDM. The sample standard deviation and win/tie/loss counts use 90 paired instance differences. Absolute differences at most 1e-9 are ties. Statistical calculations retain unrounded differences.
- `metadata.json` records source revisions, code hashes, design and analysis settings. `audit.json` includes artifact, coverage, aggregation and validation checks. Files are published together after checks pass.

## Inference and validation

Games sharing a seed can share random inputs. Treat the ten independent seed blocks as the units of resampling, retaining all nine family/size combinations per seed. Equal block sizes preserve the 90-instance point estimate. The 95% percentile intervals use 20,000 paired block bootstrap draws with seed 6703 and are pointwise. The two-sided sign-flip test enumerates all 1,024 block signs under a null of independent, symmetric zero-centered block differences. Use Holm-adjusted p-values across all 48 comparisons at 0.05 for any significance claim. With only ten blocks, inference is limited and the smallest possible two-sided p-value exceeds the first Holm cutoff. Report estimates and uncertainty without claiming superiority.

Only the validation step samples opponents. It checks all policies in three preselected instances (random 4, low-rank 10, cyclic 50, first seed), using 140,000 independent stratified draws each. For a payoff row v = aᵀB, the variance under a symmetric Dirichlet component is the variance of its m entries divided by (mα + 1). Combine independent stratum mean variances using squared mixture weights. The implementation check allows six standard errors plus 1e-12. These draws never enter the result tables.
