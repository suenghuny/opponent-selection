# Revision: Problem-based Opponent Selection in Experiment 1

## 1. Objective

Add two opponent-selection baselines adapted from Henrion and Römisch (2022), *Problem-based optimal scenario generation and reduction in stochastic programming*, Mathematical Programming, 191, 183–205. DOI: 10.1007/s10107-018-1337-6.

The purpose is to compare problem-based payoff approximation with the proposed CRM-lower-bound-based representative opponent selection. This is an adaptation of their selection criterion, not a reproduction of their two-stage stochastic programming algorithm.

## 2. Mathematical formulation

Let N be the number of candidate opponents, K the opponent budget, q_star the target distribution, and p the selected training distribution. Let A be the probe-policy payoff matrix and C the pure-action versus opponent payoff matrix. Both matrices have N columns.

For a matrix B, solve:

$$\min_{p,z,t} t$$

subject to

$$-t\mathbf{1}\le B(p-q_*)\le t\mathbf{1},$$
$$0\le p_j\le z_j,\quad z_j\in\{0,1\},$$
$$\sum_j p_j=1,\quad \sum_j z_j\le K,\quad t\ge0.$$

### 2.1 Problem-based-probe

Set B=A. Minimize the maximum absolute expected payoff approximation error over the same probe policies available to the existing representative-selection methods.

### 2.2 Problem-based-full

Set B=C. For the full mixed-policy simplex, the identity

$$\sup_{\pi\in\Delta_m}|\pi^\top C(p-q_*)|=\|C(p-q_*)\|_\infty$$

makes this formulation exact. Treat this as a full-information reference, not a matched-information baseline when other methods only receive probe payoffs.

Both methods jointly optimize support and probability weights. Do not apply uniform or cluster-mass weighting afterward. The support budget is at most K; do not force exactly K positive weights.

## 3. Implementation

- Inspect the current repository, IMPLEMENTATION.md, EXPERIMENTS.md, configurations, selection code, evaluation code, and tests before editing. Reuse existing interfaces and conventions rather than assuming paths or signatures.
- Implement a shared SciPy MILP solver for the formulation above and register both methods in Exp1.
- Preserve all existing methods, including exact bilevel optimization, and their definitions.
- Validate matrix dimensions, finite values, probability distributions, and K. Reuse existing solver settings and tolerances where appropriate.
- Return selected support, optimized probabilities, objective value, solver status, available MIP gap, and end-to-end runtime. Determine effective support using a documented numerical tolerance; validate feasibility and objective after any numerical cleanup.
- Do not label time-limited incumbents as exact optima. Record missing feasible solutions explicitly rather than silently replacing them with another method.
- Use the same instances, target distributions, budgets, seeds, evaluation protocols, and solver time limits as the existing experiment. Do not use held-out evaluation information in the probe-based selector.
- Preserve deterministic execution where supported. Document tie handling; multiple optimal distributions may have different downstream performance.

## 4. Evaluation and reporting

Integrate both baselines into existing tables, plots, raw results, and paired comparisons. Retain existing metrics, including Wasserstein distance, coverage radius, ranking agreement, certified pair fraction, target optimality gap, and runtime, wherever already supported.

Additionally record the probe payoff approximation error ||A(p-q_star)||_infty and full payoff approximation error ||C(p-q_star)||_infty for every method, evaluated consistently. Keep probe and full-information results clearly distinguished. Compute existing CRM certificates using their original definitions; do not replace them with a new certificate.

Compare methods at identical K budgets. Report effective support size and solver success rates. Runtime must include both support selection and weight optimization. Use the existing statistical aggregation protocol and independent experimental instances as the statistical unit.

Do not assume the problem-based method optimizes CRM, ranking agreement, or final policy quality. These are empirical comparisons. Do not claim a method is superior merely because it minimizes its own design objective.

## 5. Tests and acceptance criteria

- Verify nonnegative probabilities, normalization, support budget, and MILP residuals.
- For K=N, verify objective approximately zero, since p=q_star is feasible.
- For K=1, compare with exhaustive enumeration of single opponents.
- For small instances, enumerate all supports of size at most K and solve the continuous weight LP for each support; compare the best objective with the MILP optimum.
- Verify the full-simplex objective using pure-action payoffs and verify both reported approximation errors by direct matrix multiplication.
- Check that optimal objective values are nonincreasing with K on small instances solved to optimality.
- Test solver failure/time-limit handling and regression-test existing selection methods.
- Run the existing smoke experiment with both new baselines and verify report generation before running the full pilot. Do not launch expensive experiments automatically.

## 6. Reproducibility and documentation

- Preserve previous configurations and results. Create a new revision-specific configuration/output directory if needed; do not bypass configuration or code-revision checks.
- Update IMPLEMENTATION.md with the implemented formulation, solver, interfaces, and limitations after implementation.
- Update EXPERIMENTS.md with the baseline definitions, information-access distinction, metrics, and experimental protocol.
- Update README.md if commands change. Record changes in the existing changelog if present; otherwise use the repository's existing documentation conventions.
- Return a summary of changed files, test results, unresolved issues, and exact smoke/pilot/report commands based on the actual CLI.

## 7. Scope

This revision adds two baselines to Exp1 only. Do not modify the theoretical manuscript, learning algorithms, or later experiments without separate instructions. Do not introduce additional selection objectives or alter existing baseline semantics.
