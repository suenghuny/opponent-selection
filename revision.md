# Revision: Static opponent selection and comparative experiments

## Scope

Update `suenghuny/opponent-selection` without modifying the Alien–Predator repository. Preserve the existing OpenSpiel adapters, PPO pilot, and phased approval process in `IMPLEMENTATION.md`. Implement and test static selection independently of Phase 0 results. Do not launch production training.

## 1. Selection methods

Add `selection/static.py` with a common interface accepting a finite payoff matrix A (rows: evaluated policies; columns: candidate opponents), K, reference probabilities q (default uniform), method, weighting, and seed.

Use the same distance for all distance-based methods:

`d(i,j) = max_n abs(A[n,i] - A[n,j])`.

- Random Fixed: sample K distinct candidates uniformly without replacement.
- Strong Fixed: select K columns with the lowest mean row payoff (zero-sum convention).
- K-center: minimize `max_i min_{r in F} d(i,r)` subject to `|F| = K`.
- K-medoids (discrete weighted K-median): minimize `sum_i q[i] min_{r in F} d(i,r)` subject to `|F| = K`.
- Preserve the previously specified Diverse Fixed, All Fixed, periodic self-play and PFSP baselines in the overall experimental plan. Do not implement dynamic baselines as part of this revision.

Use SciPy MILP for exact discrete K-center (threshold feasibility over distinct distances) and K-medoids (binary center variables and assignment variables). Check solver status and report failures; do not silently label approximate solutions exact. K-modes is not required because the distance is numerical rather than categorical.

## 2. Sampling weights

For each selected set F, support both uniform weights and nearest-center cluster-mass weights. Assign each candidate to its nearest selected center, breaking ties by smallest candidate ID, except selected centers assign to themselves. Cluster-mass weights are sums of reference probabilities assigned to each center. Return selected IDs, assignments, weights, maximum distance and weighted mean distance. Keep center selection identical across weighting variants. Document solver-dependent ties between optimal center sets.

## 3. Comparative experiment revision

Add K-medoids-uniform and K-medoids-cluster-mass to the existing Phase 3 and Experiment 1 plans. Compare both weighting variants of K-center and K-medoids; retain existing baselines. Use the same candidate pool, payoff matrix, K, reference distribution and matched seeds. Retain proposed K values 1, 3, 5, 7, 10 pending production approval. Repeat random selection over seeds.

Report coverage radius, weighted mean nearest distance, actual Wasserstein distance (solve finite transport for uniform weights), Kendall tau-b, strict pairwise reversal rate (report ties separately), pairwise gap error, certified pair fraction and target optimality gap. In later GP/PPO experiments evaluate ranking preservation on newly generated policies and held-out policies separately, with independent evaluation and matched interaction budgets. Keep training opponent distributions fixed for static methods.

## 4. Interpretation and theory

K-center minimizes worst-case nearest-representative distance; K-medoids minimizes reference-weighted mean nearest distance. For cluster-mass weighting the latter equals W1 under the specified metric. K-center does not generally minimize W1. Uniform weights need separate transport evaluation. Do not assert either method improves learning or constitutes novelty by itself.

Retain CRM as a diagnostic. For finite exact probe payoffs, the weighted radius certificate is `abs(D_qf) > 2 R(F)`; distinguish empirical estimates from exact guarantees. No strict certificate is possible when R >= 1 for payoffs in [-1,1]. Probe-based guarantees do not automatically extend to unseen GP/PPO policies. Do not claim a minimax justification for fixed proxy weights from a result that allows weights to adapt to the unknown target distribution.

Defer further theoretical claims until comparative evidence and relevant literature have been examined. Do not revise the theory PDF in this implementation step.

## 5. Acceptance tests

Add `tests/test_selection.py`. Compare both MILP objectives with exhaustive enumeration on small matrices, including nonuniform q. Verify distance properties, cardinality, nearest assignments, normalized weights, reproducible random selection, strongest ordering, duplicate payoff columns, K=1 and K=N, invalid inputs and solver failure handling. Verify that weighting variants share centers and that exact finite weighted ranking bounds hold. Use `python -m pip install -e ".[later-phases]"` and `python -m unittest discover -s tests -v`.

Update `IMPLEMENTATION.md` and README to reflect the new methods and usage. Report changed files and actual test results. Do not claim tests passed unless executed. No production runs or changes to existing pilot budgets without approval.
