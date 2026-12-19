# Experiment 1 — Synthetic Matrix Games

Status: draft experimental protocol; pilot approval required before production runs. Implement independently of the OpenSpiel PPO pilot. Do not run the full grid automatically.

## 1. Objective

Isolate opponent-distribution design from policy learning by solving the learner's best response exactly. Assess representativeness, ranking preservation, theoretical error bounds, and target optimality gap relative to an exact cardinality-constrained bilevel benchmark.

## 2. Game and population generation

Use the notation of IMPLEMENTATION.md: B is the m × m action payoff matrix and A is the N × N policy payoff matrix. (In the discussion these were called A and M, respectively.) Generate symmetric zero-sum games with B = -B^T, diagonal zero, entries in [-1,1]. Proposed pilot families: independent random (upper triangular entries uniform on [-1,1]); low-rank (B = UV^T - VU^T, U,V standard normal with two columns, scale by maximum absolute entry if nonzero); cyclic (B_ij = sin(2π(j-i)/m)). Save all matrices. Cyclic games may yield degenerate uniform targets; retain and report rather than discard.

Proposed pilot: m = 4, 10, 50; N = 35; K = 1,3,5,7,10,35; 10 independent instance seeds per family and size. Include m=100 and larger N only after pilot review. For each instance generate N mixed policies using Dirichlet concentrations 0.1,0.5,1,5, allocated 9,9,9,8 respectively. Use the same pool on both sides. Compute A_ij = p_i^T B p_j exactly; no Monte Carlo. Target q_star is uniform on the N candidates. All methods share each instance. Record seeds and matrices. These settings are proposals, not approved production settings.

### Matched distance analysis

For each distribution record both probe transports (`w1`, `w_rank`), both radii (`radius`, `radius_rank`), and the exact maximum pairwise gap error range(A(p-q_star)). Report both certified fractions over all unordered probe pairs using CRM above payoff tolerance. The payoff and ranking CRM thresholds on absolute training gaps are 2 W_pay and W_rank. Their respective lower bounds subtract 4 W_pay and 2 W_rank from absolute target gaps. Nonpositive margins are inconclusive. The full-action transport `w1_action` uses C separately.

Within each objective, subtract payoff-selector results from ranking-selector results on identical instances. Compare the same measurement across methods. Include both transports, rank agreement, regret, gap error, both certified fractions and standalone selection seconds. Bootstrap independent instances within family, size and K. Record missing pairs and solver success rates. Standalone times include distance construction and shared support plus assignment and weighting. Evaluation includes remaining distance construction and diagnostics. The same-distribution inequalities do not establish superiority across selected distributions.

## 3. Methods

| Method | Selection | Weights |
|---|---|---|
| Random | K distinct uniformly sampled candidates | 1/K |
| Strong | Top K by negative mean column payoff of A | 1/K |
| Diverse | Exact maximum sum of pairwise distances | 1/K |
| Uniform | Exact K-center | 1/K |
| Proposed | Same centers as Uniform | Nearest-center cluster mass |
| Problem-based-Greedy | Forward selection to reduce maximum absolute probe payoff error | Reoptimized on each tentative support |
| PGDM-Greedy | Forward selection to reduce maximum probe gap distortion | Reoptimized on each tentative support |
| Problem-based-probe | Minimize maximum probe payoff error using A | Jointly optimized |
| Problem-based-full | Full-information reference using C | Jointly optimized |
| K-center-ranking-cluster-mass | K-center under ranking distance | Nearest-center cluster mass |
| K-medoids-ranking-cluster-mass | Weighted K-median under ranking distance | Nearest-center cluster mass |
| K-medoids-uniform | Exact reference-weighted K-median | 1/K |
| K-medoids-cluster-mass | Same medoids | Nearest-center cluster mass |
| Exact | Cardinality-constrained bilevel optimum | Optimized |
| All | All N candidates | 1/N |

The primary comparison subtracts Problem-based-Greedy from PGDM-Greedy. Both receive identical A, q and K, rebuild the path for each K and solve a simplex LP on every nonsingleton candidate support, except for the K=N shortcut. Their objective differs. At fixed p, range(Ap−Aq) ≤ 2 max(abs(Ap−Aq)). This gives no ordering of the two selected distributions.

Secondary comparisons subtract Problem-based-Greedy from Problem-based-probe to isolate the support solver, and K-medoids-cluster-mass from PGDM-Greedy. The greedy adaptation of the Henrion and Römisch criterion is specific to this experiment. Use the full-information baseline separately. In `statistics/greedy_compression.csv` and `statistics/greedy_full_budget.csv`, differences are method minus reference within family, action count and K, with independent-instance bootstrap intervals. Pair both quality and time on joint successes. Summary success rates include all attempts. Count interrupted searches in unpaired selection times. Report K=N separately because both greedy paths return q directly.

PGDM-Greedy receives A and the same reference q as the probe methods. Each candidate LP minimizes the residual range with all selected weights free on the simplex. Selected slots may have zero mass. Keep this method outside the distance ablation. Compare it with K-medoids-cluster-mass and Problem-based-probe on matched instances and K. The file `statistics/pgdm_comparisons.csv` gives PGDM minus comparator using the existing instance bootstrap. Problem-based-full has privileged access to C.

For every method report probe discrepancy B_A = range(Ap−Aq) as max_gap_error and full-action discrepancy B_C = range(C(p−q)) as full_gap_error. The direct margin is |D_p|−B_A. Report its mean and gap_certified_fraction over all unordered probe pairs with margin strictly above payoff tolerance. Keep empirical agreement and both transport certificates separate. B_A ≤ W_rank ≤ 2 W_pay holds for fixed p and q. It implies no performance ordering across selectors. A proxy q certifies agreement against that proxy only. An unknown target requires an additional proxy-target discrepancy bound.

The solver limit applies per call, so total allowed time varies by method. Include attempted selection time for interrupted greedy searches and distinguish successful trials, timeouts and K=N shortcuts. Exclude incomplete results from performance estimates. The greedy loop solves up to KN−K(K−1)/2−N LPs, each with its own solve cost.

The problem-based methods adapt the selection criterion of Henrion and Römisch (2022), *Problem-based optimal scenario generation and reduction in stochastic programming*, [Mathematical Programming 191, 183–205](https://doi.org/10.1007/s10107-018-1337-6). They jointly optimize support and probabilities p for this game. The two-stage stochastic programming algorithm is outside this experiment.

For every method evaluate both `probe_payoff_error` = ||A(p-q_star)||∞ and `full_payoff_error` = ||C(p-q_star)||∞. Probe optimizes the former with matched information. Full optimizes the latter using pure actions unavailable to probe selectors. Every mixed policy gives a convex combination of action errors and a pure action attains the maximum absolute error. Treat Full as a full-information reference. Neither objective directly optimizes CRM, rank agreement or target performance. Retain the existing certificates.

Use identical seeds, instances, distributions, budgets and solver time limits. Report effective support after numerical cleanup, joint selection and weighting time, and the fraction of successful trials including failures in the denominator. Average replicates within each instance before bootstrap inference. Exclude failures from paired performance comparisons and report missing counts.

The default payoff distance is d(i,j)=max_n |A_ni-A_nj|. The ranking variants take the range across n of A_ni-A_nj. Match K-center-ranking-cluster-mass to Proposed and K-medoids-ranking-cluster-mass to K-medoids-cluster-mass. Use the same probe matrix without additional games. Ranking-uniform variants are outside this primary comparison. Match the pool, A, K, reference and seeds across methods. Use SciPy MILP for K-center and K-medoids. Optimal sets can vary by solver. Centers represent themselves and other nearest ties use the smallest ID. The pilot approximates Diverse by greedy farthest-pair initialization and maximum incremental gain. For K=1 Diverse uses smallest candidate ID. Random: proposed 10 selection replicates per instance, average within instance before cross-instance inference. All is a reference independent of K. Exact, PGDM-Greedy and all three problem-based methods allow at most K positive weights. Other budgeted methods select exactly K. No self-play or PFSP. Do not label Uniform as Proposed.

## 4. Exact policy and distribution optimization

Let P contain candidate policies as columns, C=BP, and q be a distribution on N candidates. J_q(pi)=pi^T Cq. Lower level maximizes J_q over the action simplex. Its KKT conditions give a pure best response at an index maximizing Cq. Use the smallest maximizing index for ordinary method evaluation (document numerical tolerance).

Upper level maximizes J_q_star(pi*(q)) subject to q>=0, sum(q)=1, and ||q||_0<=K. For each action i solve a MILP feasibility problem in q and binary z: (C_i-C_j)q>=0 for every j, 0<=q_k<=z_k, sum(q)=1, sum(z)<=K. Select the feasible action with highest (Cq_star)_i. This is the optimistic exact benchmark, not necessarily attainable under the ordinary tie rule. Record selected action, q, solver status, time and residuals. Also report the target payoff of the exact distribution under the ordinary tie rule and its worst best-response payoff. Optionally compute strict-best-response feasibility by maximizing the minimum margin over other actions; positive margin certifies tie-independent attainability. Never label a timed-out or unresolved feasibility solve exact. All gives the unconstrained target optimum max_i(Cq_star)_i. The optimistic benchmark cannot exceed All. Report support size and whether the benchmark saturates at small K; do not hide saturation.

## 5. Analyses and paper outputs

### 5.1 Representativeness

Compute R(F)=max_i min_r d(i,r) for selected support and W1(q,q_star) via finite optimal transport with cost d. Report the target-weighted mean nearest distance for all methods. For payoff cluster-mass variants, W1 equals the target-weighted nearest-center distance. Uniform requires a separate transport solve. For Exact and both problem-based methods use positive-weight support. Plot mean radius and W1 versus K, faceted by game family and action count. Radius alone favors K-center by construction; W1 distinguishes weighting effects.

### 5.2 Ranking preservation

For the N candidate row policies compute training scores Aq and target scores Aq_star. For all unordered pairs compute training and target score gaps, strict sign agreement among target-nontied pairs (training ties count as failures), and Kendall tau-b. Report strict reversals divided by the number of pairs untied in both rankings, training and target tie counts and undefined metrics as NA. For each method report fraction of all pairs certified by |D_q|>2 W1, using L=1 on this finite policy set. For payoff cluster-mass variants also report the radius-based certificate |D_q|>2R. Plot rank agreement and certified fraction versus K; provide training-vs-target scatter panels for a predetermined instance (first seed, m=10, K=5), common axes and identity line. Do not cherry-pick instances.

### 5.3 Bound verification

For each method compute max and mean absolute pairwise gap error on candidate rows. Compare maximum with 2W1; for Proposed additionally compare with 2R. Plot bound and observed maximum versus K, and report violations above numerical tolerance. For the full action simplex separately compute d_action(i,j)=max_a |C_ai-C_aj| and W1_action. Do not use candidate-row bounds for arbitrary learner policies. The full-simplex target regret is bounded by 2W1_action for an exact lower-level solution. Report this separately without changing the selection distance.

### 5.4 Target optimality and runtime (primary)

Compute target payoff J_q_star(pi*(q)), target regret max(Cq_star)-J_q_star(pi*(q)), and excess regret relative to optimistic Exact at each K. Report probability of attaining the target optimum within tolerance, plus mean regret and 95% CI. Plot regret versus K with Exact and All references; report per-family and per-size results. Include runtime table: matrix construction, selection/weighting, lower-level solve, total time; Exact includes all feasibility solves. Report solver statuses and failures. Use consistent hardware and thread settings. Do not assume Proposed outperforms other methods.

## 6. Statistics and reproducibility

Independent unit is the generated game/population instance, not a policy pair or Random selection replicate. Aggregate within instance first. Use paired instance-level bootstrap (proposed 2,000 resamples, fixed seed) for 95% CIs and paired differences in regret, rank agreement and both payoff errors versus Proposed at identical K. Report sample counts, missing values and solver failures. No pooling across families/sizes without explicit labeling. Store configuration, seeds, package/solver versions, git commit, tolerances, hardware and timing. Preserve full precision in raw data. Proposed numerical tolerance 1e-9 for payoff comparisons; separately record solver feasibility tolerance and validate residuals.

## 7. Implementation and outputs

Append `--methods Problem-based-Greedy PGDM-Greedy` to the exp1 command for the matched greedy comparison alone. Use a separate directory for each method set. The report derives its method list from recorded trials, checks it against the effective configuration when present and only emits comparisons with both participants. Exact benchmark sections and distance ablations require their corresponding methods. With a single method, summary statistics and figures remain available.

Use a fresh output directory for this revision. Run the smoke experiment and generate its report before considering the pilot.

```sh
python main.py exp1 --config configs/exp1-smoke.json --output results/exp1-methods-default-smoke
python main.py exp1-report --output results/exp1-methods-default-smoke
```

Store results under the supplied output directory:

- raw/instances/*.npz: B, P, A, C, distances, target weights.
- raw/runs.csv: instance ID, family, m, N, K, method, selection seed, all metrics, timings, solver status.
- raw/distributions.jsonl: selected IDs, assignments, weights, best-response actions, tie sets.
- statistics/summary.csv and paired_comparisons.csv.
- figures/: representativeness, ranking_agreement, ranking_scatter, bound_verification, optimality_gap, runtime; vector PDF and 300 dpi PNG, consistent method colors/markers, labeled axes, readable legends, no fabricated data.
- tables/: performance.tex, runtime.tex and corresponding CSV files; mean and CI, sample counts, captions defining metrics and tie convention. Escape LaTeX special characters.
- metadata.json and report.md: settings, failures, numerical checks and concise data-derived findings. Do not automatically write unsupported superiority claims.

Report generation must read saved raw results without rerunning experiments. Support resumable runs keyed by instance/method/K/seed and configuration hash. Keep results ignored by git.

## 8. Acceptance tests and approval gate

Smoke: m=4, N=8, K=1,3,8, two seeds, random family; verify against brute-force center subsets and support enumeration with LP feasibility. Check antisymmetry, probability sums, nearest assignments, K=1 Uniform=Proposed, K=N both=All, exact optimistic regret <= all feasible method regrets, nonnegative target regret, and finite-row bound validity. Test ties and solver failures explicitly. Generate every output from smoke data. Stop for review of pilot results, especially exact benchmark saturation, game structure, action/pool sizes and repeat count, before production runs.
