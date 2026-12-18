# Revision: Add greedy payoff-gap discrepancy minimization (PGDM)

## 1. Scope

Extend the existing opponent-selection repository and its Exp1 synthetic-game experiments. Implement **PGDM-Greedy only** as the new selection method, consistent with the static CRM theory in `symbolic_policy_theory_crm_v18.tex`.

- Do not implement PGDM-Exact, a cardinality-constrained PGDM MILP, or a second PGDM heuristic.
- Preserve existing selectors, including weighted K-medoids with cluster-mass weighting, K-center, Random, Diverse, Problem-based-probe, Problem-based-full, Exact and All wherever already supported.
- Preserve existing distance ablations and defaults. PGDM is a new method, not a replacement distance for K-medoids.
- Do not implement adaptive CRM, changing target distributions, or RL training in this revision.
- Read the current repository's AGENTS.md (if present), README.md, IMPLEMENTATION.md, EXPERIMENTS.md, prior revision files and actual code before editing. Reuse existing interfaces, method IDs, data structures, config schema, solver/status handling, and reporting styles.

## 2. Mathematical definition

Let A be the m x N probe payoff matrix, with A[i,j] the payoff of probe policy i against opponent candidate j. Let q be the known reference/proxy distribution over the N opponents (q_star in Exp1 when the target is supplied). Let p be the selected training distribution, constrained to the probability simplex with at most K positive components.

For a fixed pair of probe policies a,b, define

    D_p(a,b) = (A[a,:] - A[b,:]) @ p
    D_q(a,b) = (A[a,:] - A[b,:]) @ q

PGDM minimizes the maximum absolute distortion of these payoff gaps:

    B_A(p,q) = max_{a,b} |D_p(a,b) - D_q(a,b)|
             = max(A @ (p-q)) - min(A @ (p-q)).

The full PGDM design objective is

    minimize B_A(p,q), subject to p >= 0, sum(p) = 1, ||p||_0 <= K.

The objective is independent of an opponent-to-opponent distance matrix. The implementation proposed here approximately solves the sparse design problem using forward greedy support selection and exactly solves the continuous weighting subproblem on each fixed support when the LP solver succeeds.

The input reference distribution is still required. In real applications where q_star is unknown, use the specified proxy q_hat; do not claim a certificate against the unknown target without an additional proxy-target discrepancy bound.

## 3. Fixed-support LP

For nonempty support S, precompute b_ref = A @ q and use variables (w, u, l), where w is a vector of |S| weights. Solve with scipy.optimize.linprog(method="highs"):

    minimize u - l
    subject to
        A[:,S] @ w - u <= b_ref
       -A[:,S] @ w + l <= -b_ref
        sum(w) = 1
        w >= 0
        u,l unrestricted in sign.

Construct LP constraint matrices without explicitly enumerating all probe pairs. Bounds for u and l must be (None, None), not the scipy default nonnegative bounds.

Return p as a length-N vector with zeros outside S. Compute the reported objective from the actual p:

    residual = A @ p - b_ref
    objective = np.ptp(residual)

Validate simplex feasibility, finite values, nonnegativity within numerical tolerance, support consistency, and the objective against the LP result. Handle solver failures explicitly, following the repository's status conventions. Do not report a failed LP as optimal.

For |S| = 1, p is concentrated on its only opponent, so the weighting subproblem can be evaluated directly without calling a solver.

## 4. PGDM-Greedy algorithm

Use the same A, q, K and candidate identities as all other probe-based methods.

    S = []
    b_ref = A @ q
    for t in range(1, K+1):
        for j in sorted(candidates not in S):
            evaluate fixed-support LP for S + [j]
        choose the candidate with smallest feasible objective
        resolve numerical ties using smallest candidate ID
        S = S + [chosen candidate]
        retain its optimized distribution
    return S, p, B_A(p,q), solver metadata

Reoptimize **all** selected weights after every addition. Do not use uniform weights or cluster-mass weighting for PGDM.

Allow any selected weight to equal zero. Distinguish selected support slots (|S|) from the positive-weight count (||p||_0). The theoretical constraint is at most K, not exactly K strictly positive weights. Do not enforce artificial epsilon weights.

In exact arithmetic, adding a candidate cannot worsen the fixed-support optimum because the candidate may receive zero weight. Assert monotonicity within numerical tolerance for completed optimal iterations. Retain the previous valid solution if an interrupted iteration would otherwise worsen the objective. Never silently treat an interrupted/incomplete candidate search as a completed greedy iteration.

When K=N, p=q is a known globally optimal solution with objective zero. A shortcut is permitted; identify it in metadata and exclude shortcut cases from claims about ordinary greedy-loop scaling.

### Complexity

Without shortcuts, the number of candidate subproblems is

    sum_{t=1}^K (N-t+1) = K*N - K*(K-1)/2.

With direct singleton evaluation, the number of actual LP calls is at most this quantity minus N. At iteration t a subproblem has t+2 variables, 2m inequalities and one equality. A crude overall bound is O(K*N*T_LP(m,K)) plus setup/evaluation costs. Do not claim O(K*N) total runtime or O(K*N^2) total runtime for PGDM just from the subproblem count.

The method is a heuristic for the global cardinality-constrained problem, not a proof of global optimality or an approximation ratio. Fixed-support LP optimality and global PGDM optimality are distinct.

## 5. Exp1 integration

Inspect and extend the existing selection and experiment modules (previous versions used selection/exp1.py, experiments/exp1.py, evaluation/exp1_report.py and tests/test_exp1.py).

- Register the public method label `PGDM-Greedy`.
- Use A and q only for selection; do not give it the full evaluation matrix C, held-out rows, or the final evaluation optimum.
- PGDM's selection does not require d, a distance matrix, transport plan or cluster assignments. Other methods and post-selection W1/CRM metrics may still require these.
- Include the method in the existing standard Exp1 comparison and allow choosing it individually if method selection is already configurable.
- Retain the existing distance ablation separately. PGDM has no distance variant; do not duplicate it as both payoff-distance PGDM and ranking-distance PGDM.
- Keep the candidate pools, reference distribution, probe information, K, seeds, instances and evaluation rule paired across methods.
- Extend the current result schema without breaking old reports. Use a fresh output directory; do not bypass configuration/code-revision/environment guards.
- Preserve the existing solver limits and baselines. If there is a per-method time budget, apply it to all candidate LP calls collectively, passing remaining time to each solver. If the code currently uses per-call limits, disclose that difference; do not represent it as an equal total budget.
- Record selected IDs, weights, effective support, objective, completed iterations, candidate/LP count, actual solver status and end-to-end selection runtime. If the budget expires, report whether a feasible solution exists and how many iterations/candidates completed. Never drop timeout cases from runtime reporting.

## 6. Evaluation and reporting

Evaluate ALL methods, not just PGDM, using the same post-selection metrics and the same p returned by each method.

Preserve existing metrics/figures for payoff error, ranking agreement, optimality gap (or target regret), representativeness, bounds and runtime.

Add or reuse the existing max_gap_error field for B_A(p,q). If it already exists, do not create an inconsistent duplicate. For full-information evaluation C, separately evaluate B_C(p,q) = ptp(C @ (p-q)), clearly distinguishing probe and full payoff gap errors.

On probe-policy pairs, a valid direct certificate is

    CRM_gap(a,b) = abs(D_p(a,b)) - B_A(p,q).

If CRM_gap > 0, the signs of D_p and D_q agree. Compute certified ranking fraction using the repository's pair/tie convention; separate empirical ranking agreement from certified agreement. Retain existing Wasserstein-based certificates under their existing assumptions and apply both certificate types to every method. Do not change previously defined constants or normalization silently.

For d_pay(r,s)=max_i |A[i,r]-A[i,s]|, the following check applies on the same probe matrix and same p,q when the Wasserstein distance is computed accurately:

    B_A(p,q) <= 2 W_1^{d_pay}(p,q).

If the ranking-distance ablation uses d_rank(r,s)=ptp(A[:,r]-A[:,s]), also check:

    B_A(p,q) <= W_1^{d_rank}(p,q) <= 2 W_1^{d_pay}(p,q).

These are fixed-distribution relationships; they do not prove that a greedy PGDM result has a higher CRM or better true policy performance than a different method's returned distribution. Assess that empirically.

Report probe and full gap error, ranking agreement, certified fraction, final target payoff/regret and selection runtime versus K. Include paired comparisons against weighted K-medoids and Problem-based-probe. Treat Problem-based-full as a privileged full-information reference, not a matched-information competitor. Preserve other existing baselines.

Separate selection runtime from shared payoff evaluation and post-selection metric calculation where the existing timing schema permits. Account for distance construction in end-to-end comparison when it is required by a selector. Compare existing solver-based baselines as implemented; if a greedy K-medoids baseline already exists, include its matched heuristic comparison as well. Do not add another new algorithm in this revision.

Keep method success/timeout denominators visible. PGDM need not outperform every method on every instance; do not impose that as a test.

## 7. Tests

Add tests using small abstract payoff matrices, reusing the current test framework and conventions.

1. Explicit all-pair gap distortion equals the residual range.
2. Fixed-support LP agrees with analytical cases, including a case with negative or positive residual extrema requiring free l,u.
3. Valid simplex weights and support; nonuniform q; K=1, K=N, identical columns, row translations that add the same constant across all opponents, column-wise common payoff offsets, row permutations, deterministic ties and zero-weight slots.
4. K=1 equals the best singleton by enumeration; K=N achieves zero discrepancy.
5. For a successful greedy run, objective history is nonincreasing within tolerance, chosen candidate minimizes the fixed-support LP among the candidates at that iteration, and reported LP count agrees with actual calls.
6. For tiny cases, enumerate supports and compare fixed-support LP results as a test oracle only: the global minimum cannot exceed the greedy result. Do not expose this as PGDM-Exact or a new experimental selector.
7. Test time-limit/failed-LP handling and validate that returned distributions remain feasible.
8. Verify direct CRM implication and the relevant distance bounds on small matrices.
9. Verify integration into Exp1 config, output, aggregation and plotting with a small smoke run; ensure existing methods and configurations continue working.

## 8. Documentation and delivery

Update IMPLEMENTATION.md, EXPERIMENTS.md and README.md to describe the selector, the LP, the complexity qualification, comparison fairness, status fields and an executable example. Keep the method name consistent across config, results and figures.

Use the repository's existing CLI. If configs/exp1-pilot.json remains the appropriate config and includes the new selector, the expected run is:

    python main.py exp1 --config configs/exp1-pilot.json --output results/exp1-pgdm-pilot --workers 8

If the actual CLI/config differs, provide the verified command instead. Run unit tests and a small smoke experiment, not the full production experiment. Report files modified, tests passed/failed, smoke results, exact commands, and any remaining limitations. Do not commit or push automatically.

Acceptance: existing experiments remain functional, one new PGDM-Greedy selector is included, it selects and jointly reweights opponents using only A and the reference q, and all methods are evaluated consistently. No production PGDM MILP is added.
