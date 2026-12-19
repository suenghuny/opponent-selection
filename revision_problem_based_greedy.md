# Revision: Problem-based Greedy Opponent Selection (Exp1)

## 1. Objective and scope

Add **Problem-based-Greedy** as a probe-based baseline to the existing `opponent-selection` repository. The purpose is to isolate the effect of the PGDM objective from the effect of replacing MILP with greedy support selection. Preserve PGDM-Greedy, Weighted K-medoids, existing Problem-based-probe/full MILP baselines, and all other methods. Do not add a full-information greedy variant or a PGDM MILP in this revision.

The existing Problem-based criterion is adapted from Henrion and Römisch (2022), *Problem-based optimal scenario generation and reduction in stochastic programming*, Mathematical Programming 191, 183–205, DOI: 10.1007/s10107-018-1337-6. The greedy solver is an experimental adaptation, not a claim that this is their original algorithm.

Inspect the current implementation of PGDM-Greedy and the existing problem-based solver before editing. The specification below defines behavior; adapt function names and interfaces to the actual repository.

## 2. Mathematical formulation

Let $A\in\mathbb R^{M\times N}$ be the probe-policy payoff matrix, $q$ the fixed reference distribution used by the selector (the existing Exp1 target distribution `q_star`, or a proxy if the configuration provides one), and $p$ the reduced distribution. Both methods receive exactly the same $A,q,K$.

Problem-based objective:

$$E(p,q)=\|A(p-q)\|_\infty.$$

PGDM objective (unchanged):

$$B_{\mathcal P}(p,q)=\max_n[A(p-q)]_n-\min_n[A(p-q)]_n.$$

Both minimize their respective objective subject to $p\in\Delta_N$ and $\|p\|_0\le K$. Neither greedy method guarantees a globally optimal support. In particular, $B_{\mathcal P}(p,q)\le 2E(p,q)$ for the same distribution, but this does not imply that greedy PGDM always achieves a smaller gap discrepancy than greedy Problem-based.

### Fixed-support LP

For a nonempty selected index set $F$, define $b=Aq$ and $A_F=A[:,F]$. Solve

$$\min_{w,t}t$$

subject to

$$-t\mathbf 1\le A_Fw-b\le t\mathbf 1,$$
$$\mathbf 1^\top w=1,\qquad w\ge0,\qquad t\ge0.$$

Recover the full vector $p$ by setting $p_F=w$ and all other entries to zero. Do not apply uniform or cluster-mass weighting after the LP.

For SciPy `linprog`, with variables `[w_1, ..., w_s, t]`, use:

```python
c = np.r_[np.zeros(s), 1.0]
A_ub = np.vstack([
    np.column_stack([A_F, -np.ones(M)]),
    np.column_stack([-A_F, -np.ones(M)]),
])
b_ub = np.r_[b, -b]
A_eq = np.r_[np.ones(s), 0.0][None, :]
b_eq = np.array([1.0])
bounds = [(0.0, None)] * (s + 1)
```

Use the existing HiGHS configuration, tolerances and thread limits. Precompute `b` once per selection run. Validate the returned distribution and recompute `max(abs(A @ p - b))` after numerical cleanup; do not trust the solver objective alone.

## 3. Greedy forward selection

Reuse the PGDM-Greedy support search, candidate ordering, tie tolerance, shortcut rules and failure policy wherever mathematically applicable. Only the fixed-support objective/LP should differ. Prefer a shared internal search routine parameterized by the objective if this can be done without changing existing PGDM behavior.

```text
F = empty set
for k = 1,...,K:
    for j in sorted(candidate_indices minus F):
        solve fixed-support Problem-based LP on F union {j}
        retain feasible optimal weights and recomputed objective
    select candidate with smallest objective (same tie rule as PGDM)
    F = F union {selected candidate}
    p = corresponding optimized full distribution
    apply the same documented early-stop rule as PGDM, if applicable
return p, F, objective, diagnostics
```

- Reoptimize ALL selected weights for every candidate, not just the new weight.
- Keep selected indices distinct from effective positive-weight support. Zero weights are allowed; do not force exactly K positive weights or silently remove indices from the greedy search path.
- For K=1, singleton enumeration may replace LP calls if PGDM uses the same shortcut. For K=N, returning q directly is valid; match PGDM's shortcut policy. If an objective reaches numerical zero, early stopping is valid; apply equivalent tolerance rules to both methods.
- Without shortcuts, the number of candidate LPs is at most $KN-K(K-1)/2$. Each LP has at most K+1 variables and 2M inequality constraints. This is a candidate-count bound, not an end-to-end runtime guarantee.
- With exact LP solves and nested supports the objective cannot increase, because the previous weights extended by zero remain feasible. Do not silently accept a material increase.
- Match existing PGDM timeout handling; record failed candidates, incomplete searches and feasible incumbents explicitly. A partial search is not a completed greedy solution. Never substitute another baseline silently. Document whether time limits are per LP or per selection run.
- No opponent distance matrix or full-action payoff matrix may be used for selection. Such matrices may still be used by the common evaluation pipeline.

## 4. Integration

Inspect and update the actual relevant files, expected to include:

- `selection/exp1.py`: register `Problem-based-Greedy` and implement/reuse the search and LP.
- `experiments/exp1.py`: execute the method on the same instances and budgets; save diagnostics and failures.
- `evaluation/exp1_report.py`: include the new method in tables, plots, paired comparisons and method ordering.
- `tests/test_pgdm.py` and/or a new `tests/test_problem_based_greedy.py`: tests below.
- `IMPLEMENTATION.md`, `EXPERIMENTS.md`, `README.md`: document method, comparison protocol and actual commands.

Preserve existing configurations, result schemas and method names where possible. Add new fields compatibly. Verify the new method is enabled by the pilot configuration or document the required configuration change. Do not modify later learning experiments or the manuscript.

## 5. Evaluation: controlled comparison

Primary comparison: **PGDM-Greedy vs Problem-based-Greedy** (same information, same support search, different objective). Secondary comparisons: existing Problem-based-probe MILP vs Problem-based-Greedy (same objective, different solver), and Weighted K-medoids vs PGDM-Greedy. Problem-based-full remains a full-information reference, not a matched-information baseline.

Use the existing Exp1 instances, seeds, target distributions, payoff matrices, K values and evaluation rules unchanged. The previous pilot used 90 instances, N=35, m in {4,10,50}, K in {1,3,5,7,10,35}; verify against the actual config. Report K=N separately from compression results.

For ALL methods retain and consistently evaluate:

- Probe and full payoff approximation error (`probe_payoff_error`, `full_payoff_error`).
- Probe and full gap discrepancy (`max_gap_error`, `full_gap_error`).
- Ranking agreement, Kendall tau-b, strict reversal rate, and all existing CRM certification metrics, including `gap_certified_fraction` with the same definition for all methods.
- Target regret, optimal policy selection rate, effective support size and existing bound violations.
- Selection runtime including objective-specific preprocessing and all candidate LP solves; report common payoff construction and evaluation time separately. Do not charge distance construction to direct selectors as selection work when it is only used for evaluation.

Record Problem-based LP call count, LP time, optimization time, completed iterations/candidates, shortcut, solver status, failure reason and objective (reuse generic fields or add clearly named `pb_greedy_*` fields). Do not mislabel these as PGDM LP calls or MILP calls. Count failed solver attempts and their time. Ensure shared/cached computation is accounted for consistently and document whether per-K runs reuse a greedy path.

Pair comparisons by instance and K, using the existing independent-instance statistical aggregation and bootstrap protocol. Report success rates on all attempted runs and paired quality/runtime on common successful runs; do not hide timeouts. Include uncertainty intervals and per-K/game-size breakdowns. Do not claim PGDM superiority in advance or attribute a runtime difference to the objective without the matched greedy comparison.

## 6. Tests and acceptance criteria

1. Fixed-support LP: verify feasibility, normalization, nonnegativity, support and direct objective computation on small deterministic examples. Cross-check with the existing Problem-based MILP restricted to the same support where practical.
2. K=1: compare to exhaustive singleton enumeration; K=N: objective approximately zero; K invalid and invalid matrix/distribution: follow existing validation behavior.
3. Nested greedy iterations: objective nonincreasing within numerical tolerance; deterministic candidate ties; effective support at most K.
4. For tiny instances enumerate supports and solve their LPs; verify the greedy objective is no smaller than the global optimum beyond tolerance. Do not require equality in general.
5. Verify $B_{\mathcal P}(p,q)\le 2E(p,q)$ for arbitrary feasible p and verify both metrics by direct computation. Include a common-shift example: residual vector `[0.2, 0.2]` has gap discrepancy zero but payoff error 0.2. For example use `A=[[0.4,0.0],[0.6,0.2]]`, `q=[0.5,0.5]`, `p=[1,0]`.
6. Test failure/time-limit handling, LP accounting, shortcut behavior and report generation. Regression-test PGDM and existing baselines; preserve their outputs on deterministic fixtures within existing tolerances.
7. Run the full unit suite and a small smoke experiment with report generation. Do not automatically launch the full pilot.

## 7. Reproducibility and execution

Keep old results untouched. Use a fresh output directory because the source revision changes; do not bypass metadata/configuration checks. After implementation and tests, expected pilot commands (verify actual CLI):

```bash
python -m pytest tests/ -v
python main.py exp1 --config configs/exp1-pilot.json --output results/exp1-pb-greedy-pilot --workers 8
python main.py exp1-report --output results/exp1-pb-greedy-pilot
```

Return a summary of changed files, exact method identifier, actual smoke/pilot/report commands, test results, solver/failure conventions, and unresolved issues. Do not commit or push automatically unless explicitly requested.
