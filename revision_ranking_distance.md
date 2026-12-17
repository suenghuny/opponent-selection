# Revision: Ranking-oriented opponent distance in Experiment 1

## 1. Objective and scope

Update `suenghuny/opponent-selection` to compare the existing payoff-induced distance with a new pairwise-gap-induced distance. Preserve all existing methods, including problem-based-probe, problem-based-full and exact bilevel selection. This is a controlled distance-metric ablation, not a replacement of the existing experiment. Do not modify learning algorithms, the theory manuscript, or the Alien–Predator repository. Do not launch production experiments automatically.

## 2. Mathematical definition

Use the existing payoff matrix A, where A[n,i] = g(rho_n,rho_i) is the expected payoff of policy n against policy i. In the current symmetric-game experiment, rows and columns correspond to the same policy population. Do not introduce a separate population or require additional matches. The implementation should also accept rectangular probe-by-opponent matrices.

Existing payoff distance:

$$d(i,j)=\max_n |A_{ni}-A_{nj}|.$$

New ranking-oriented distance:

$$d_{rank}(i,j)=\max_{a,b}|(A_{ai}-A_{bi})-(A_{aj}-A_{bj})|.$$

Use the equivalent efficient expression:

$$d_{rank}(i,j)=\max_n(A_{ni}-A_{nj})-\min_n(A_{ni}-A_{nj}).$$

The existing metric measures the maximum change in individual policy payoff when the opponent changes. The new metric measures the maximum change in pairwise policy payoff gaps. A common additive shift across all rows is irrelevant to the new metric. It is a pseudometric: distinct columns can have zero distance. Do not normalize it by two, since the following bounds use the stated definition.

For distributions p and q over candidate opponents and D_q(a,b) = sum_i q_i(A[a,i]-A[b,i]),

$$|D_p(a,b)-D_q(a,b)|\le W_{1,d_{rank}}(p,q)\le 2W_{1,d}(p,q).$$

The first inequality follows by applying any coupling of p and q to the pairwise gap; the second follows from the pointwise inequality d_rank <= 2d. Both distances require O(M N^2) arithmetic for M probe rows and N opponent columns. Avoid explicitly constructing all M^2 policy pairs. These guarantees apply to the rows used to construct the distance, not automatically to unseen policies.

## 3. Implementation

- Inspect the latest repository, especially `selection/static.py`, `selection/exp1.py`, `experiments/exp1.py`, report code, configs and tests. Adapt to actual interfaces rather than assuming the uploaded snapshot is current.
- Preserve `payoff_distance` and its default behavior. Add `ranking_distance(payoff)` with equivalent input validation. Suggested implementation: `delta = A[:, :, None] - A[:, None, :]`; return `delta.max(axis=0) - delta.min(axis=0)`. Use blocked computation if needed for memory; no four-dimensional pairwise-gap tensor.
- Add an explicit metric selector, defaulting to the existing payoff metric. Reuse existing K-center and weighted K-medoids solvers and nearest-representative assignment. Do not alter their objectives except for the distance matrix supplied.
- Preserve existing deterministic assignment conventions, including self-assignment of selected representatives on zero-distance ties. Handle distinct zero-distance columns without merging or reducing the requested representative count. Record solver-dependent support ties.
- For selected support F, retain cluster-mass weights p[r] = sum of q_star[i] assigned to r. The weighted nearest distance equals W1 under the selection metric for these weights. Uniform weighting requires actual transport evaluation.

## 4. Experimental design

Primary matched ablation (cluster-mass weighting):

| Method | Distance | Support objective |
|---|---|---|
| Existing K-center-cluster-mass | payoff | worst-case nearest distance |
| K-center-ranking-cluster-mass | ranking | worst-case nearest distance |
| Existing K-medoids-cluster-mass | payoff | weighted mean nearest distance |
| K-medoids-ranking-cluster-mass | ranking | weighted mean nearest distance |

Keep all existing uniform-weight variants and other baselines unchanged. The new ranking variants use cluster mass for the primary comparison; optionally register matched ranking-uniform variants if explicitly configured. Share support computation between weighting variants of the same metric and objective, but attribute full standalone selection cost to each method.

Use identical payoff matrices, target distributions, K values, seeds, game families, evaluation sets, solver tolerances and time budgets. Preserve existing pilot settings. Use the same probe information for both distance metrics. Full-information problem-based remains a separately identified reference. Use a new output directory/configuration where needed; do not bypass configuration/revision checks.

## 5. Evaluation and certificates

Retain existing ranking agreement, Kendall tau-b, reversal/tie metrics, target optimality gap, payoff approximation errors, runtime, and existing CRM diagnostics. For EVERY method, compute both metrics on the same resulting p, independently of the metric used for selection:

- W_pay = W1 under d; W_rank = W1 under d_rank.
- R_pay and R_rank: coverage radii of the selected representative set (also report effective positive-weight support size; distinguish the two support definitions).
- Exact maximum probe gap error: max over a,b of |D_p(a,b)-D_q_star(a,b)|. Compute efficiently as max(e)-min(e), where e = A @ (p-q_star).
- Existing CRM: |D_p(a,b)| - 2 W_pay.
- Ranking CRM: |D_p(a,b)| - W_rank.
- Corresponding CRM lower bounds: |D_q_star(a,b)| - 4 W_pay and |D_q_star(a,b)| - 2 W_rank.
- Report certified pair fractions using the same eligible pairs, strict threshold and tolerance. A positive CRM certifies strict sign preservation; a nonpositive CRM is inconclusive.

For each fixed p,q_star verify exact gap error <= W_rank <= 2 W_pay, and verify the new CRM is at least the old CRM within numerical tolerance. Do not infer that the new selector necessarily achieves better ranking or CRM than the old selector, since their selected distributions differ. Do not compare raw W_rank of one method with raw W_pay of another as if they were the same objective. If full-action metrics are reported, construct the corresponding distances from C separately and label their scope.

Add matched plots/tables of ranking agreement, regret, both transport distances, exact gap error, certificate fractions and runtime. Report paired differences over identical instances, with the existing independent-instance statistical protocol. Report solver status, feasible incumbents, MIP gaps where available, missing results and success rates; do not silently discard failures. Time-limit incumbents must not be labeled exact. Include distance construction, support selection and weighting in standalone runtime; report evaluation overhead separately.

## 6. Tests and acceptance criteria

- Validate finite nonempty input, symmetry, nonnegativity, zero diagonal, triangle inequality, and d_rank <= 2d. Test rectangular matrices and a single probe row.
- Compare the efficient expression against explicit enumeration of all probe pairs on small matrices.
- Common-shift example: columns [0.8,0.6,0.4] and [0.3,0.1,-0.1] give d=0.5 and d_rank=0. This is a generic rectangular test, not an antisymmetric game matrix.
- Symmetric zero-sum example: A=[[0,0.4,-0.2],[-0.4,0,0.6],[0.2,-0.6,0]]. For columns 0 and 1, d=0.8 and d_rank=1.2.
- Verify invariance of d_rank to arbitrary column-wise additive constants and probe-row permutation.
- Verify K-center and weighted K-medoids objectives against exhaustive support enumeration for small instances under both metrics, including nonuniform q and zero-distance ties.
- Verify assignments, probability normalization, K=1 and K=N, and cluster-mass transport equality. For K=N with cluster mass, p=q_star under the existing self-assignment convention.
- Test the transport/gap bounds and both CRM certificates on random finite matrices and distributions. Test exact maximum gap error against explicit pair enumeration.
- Regression-test all existing methods and report generation. Run the existing smoke experiment with new methods before recommending the full pilot. Report actual tests executed and failures; do not claim unexecuted tests passed.

## 7. Documentation and deliverables

Update IMPLEMENTATION.md, EXPERIMENTS.md and README as appropriate. Document formulas, method names, metric scope, tie handling, runtime accounting and certificate limitations. Return changed files, actual test results, unresolved issues, and exact smoke/pilot/report commands based on the actual CLI. Preserve prior outputs. Do not start expensive runs without approval.

The final optimization structure remains classical scenario reduction / weighted K-medoids (or K-center). The proposed change is the ranking-oriented ground pseudometric and its tighter same-distribution gap bound. Novelty and empirical superiority are not established by this revision.
