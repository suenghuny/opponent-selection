# Opponent Selection for Competitive Policy Optimization

Implementation specification for a new standalone Python project. Do not modify the Alien–Predator repository. Use OpenSpiel, NumPy, PyTorch, SciPy and a GP implementation (e.g. DEAP). Implement in phases; do not launch expensive runs until pilot results and configuration are approved.

## 1. Research objective

Evaluate whether representative fixed opponent distributions preserve policy rankings and improve policy optimization under limited training budgets. Distinguish theoretical distribution approximation from empirical learning performance. Do not assume superiority over self-play or uniform sampling.

| Experiment | Environment | Optimizer |
|---|---|---|
| 1 | Synthetic matrix games | Exact optimization |
| 2 | Leduc Poker and Goofspiel | Genetic programming (GP), symbolic policies |
| 3 | Leduc Poker and Goofspiel | PPO, neural policies |

## 2. Mathematical conventions

Let A[i,j] be the expected normalized payoff of row policy i against column policy j, with payoffs in [-1,1]. Let q_star be the target opponent distribution (uniform over the candidate pool in the primary experiment), q_f the training distribution, J_q(pi) the expected payoff, and D_q(a,b)=J_q(a)-J_q(b).

Define d(i,j)=max_n |A[n,i]-A[n,j]|. For selected centers F of size K, R(F)=max_i min_{r in F} d(i,r). Assign each candidate i to a nearest center T(i), using deterministic ties and assigning centers to themselves. Weighted sampling uses q_f(r)=sum_{i:T(i)=r} q_star(i); uniform sampling uses 1/K. The weighted construction is the pushforward of q_star under T.

Under a uniform Lipschitz assumption with constant L, weighted sampling gives |D_qf-D_qstar| <= 2 L R(F). For the exact finite payoff matrix and its row policies, L=1 by construction. A strict training gap greater than this bound certifies ranking preservation. Do not claim this certificate for unseen policies or for true expected payoffs from noisy estimates without additional assumptions or error bounds. Report empirical and exact results separately. K-center directly addresses representativeness, not discriminability.

## 3. Project layout

```text
opponent-selection/
  IMPLEMENTATION.md
  pyproject.toml
  configs/
  games/             # OpenSpiel adapters and matrix games
  policies/          # random, heuristic, neural, symbolic
  algorithms/        # PPO, GP, exact optimization
  population/        # pilots and policy generation
  evaluation/        # expected payoff, simulation, matrices
  selection/         # distances, MILP, baselines
  experiments/       # exp1, exp2, exp3
  tests/
  results/           # ignored by git
```

Provide CLI entry points for each phase, explicit configuration and seed, resumable runs, and small smoke tests. Record dependency versions, game parameters, seeds, policy IDs, checkpoints and configuration hashes. Do not commit large results.

## 4. Game interface

Use standard OpenSpiel game definitions. Policies receive only information available to the acting player. Use the information-state representation consistently across GP and PPO, with legal-action masks. Verify player indexing, chance events, simultaneous moves, terminal returns and zero-sum properties against the installed OpenSpiel version.

| Game | State features | Action | Reward |
|---|---|---|---|
| Matrix game | No state | Discrete action | Matrix entry |
| Leduc Poker | Private card, public card, round and betting history | Legal fold, call/check, raise | Terminal net payoff |
| Goofspiel | Own remaining cards, current prize, observable history and scores | Legal remaining bid card | Terminal score difference |

Intermediate rewards are zero. Configure Goofspiel card count and information visibility explicitly; verify the selected OpenSpiel reward variant actually returns score difference. Normalize using a fixed game-specific positive payoff bound, not observed extrema. Save raw and normalized returns. No hidden opponent information in features. Both algorithms use the same information and reward conventions.

## 5. Phase 0 — PPO convergence pilot

For each OpenSpiel game, train against each of the five initial policies using three independent seeds. Log training and independent evaluation curves, payoff, win/draw/loss, environment interactions and PPO iterations. Evaluate periodically on fixed validation opponents and independent chance seeds. Plot per-seed and aggregate curves.

Choose total training budget after inspecting convergence; use a configurable plateau rule (window, minimum improvement, patience) and report sensitivity. Pilot periodic self-play separately, including fixed-reference evaluation to avoid interpreting self-play payoff near zero as convergence. Select snapshot update interval T and total training budget from these pilots. Within each interval the opponent is frozen; at the boundary copy current learner parameters to opponent. This is piecewise stationary, not globally stationary.

Do not hardcode a final epoch count or T before pilot approval. Define iteration, rollout length and optimizer epochs separately. Pilot runs may be reused for fixed-play population only if the final configuration matches and no cherry-picking occurs.

## 6. Phase 1 — Policy population construction

Per game construct exactly 35 candidate policies:

| Type | Count | Method |
|---|---:|---|
| Random | 1 | Uniform legal actions |
| Heuristic | 4 | Hand-coded game-specific policies |
| Fixed-play | 15 | PPO against each of the five initial policies, three independent seeds each |
| Periodic self-play | 15 | Independent PPO runs with frozen opponent snapshots refreshed every T iterations |

Use equal final training interaction budgets for the two learned groups. Initialize independently, retain weak policies as well as strong ones, and freeze all final checkpoints. Sample or alternate player roles fairly during training.

Initial heuristic types: Leduc aggressive, conservative, card-strength-based, bluff-oriented; Goofspiel high-card, low-card, prize-matching, reverse-matching. Implement legal-action-safe rules, document exact probabilities and tie handling before production runs. These are proposed types, not finalized rules.

Use the SAME 35 policies for rows and columns of the payoff matrix. No separate probe population. Generate 20 additional held-out PPO policies per game with disjoint seeds; proposed default is 10 fixed-play (two per initial opponent) and 10 periodic self-play. Confirm this split before production. Do not use held-out policies in selection, training, tuning or pilot decisions. This evaluates generalization to unseen policies from related generators, not arbitrary strategies.

## 7. Phase 2 — Payoff matrix

For each unordered pair i<j, evaluate both player assignments and average payoff from policy i's perspective. For zero-sum games this yields a role-averaged antisymmetric matrix: A[j,i]=-A[i,j], A[i,i]=0. Verify zero-sum returns before using this shortcut. The diagonal is zero by definition of role averaging.

Prefer exact game-tree expectation if feasible, including chance probabilities, stochastic actions and simultaneous joint actions. Otherwise pilot Monte Carlo budgets 1,000, 5,000 and 10,000 total games per pair, split equally across roles. Use nested samples for convergence comparison, report uncertainty and check distance/selection stability. Final sample count requires approval. At 10,000 games per pair there are 595 pairs and 5,950,000 games per environment. Parallelize and checkpoint completed pairs. Use independent evaluation seeds, optionally shared chance scenarios across pairs with dependence documented.

Save payoff_matrix.csv/.npy, payoff_heatmap.png, uncertainty estimates, pair counts and metadata. For Monte Carlo results do not present estimated payoff certificates as exact theoretical guarantees. Optionally implement simultaneous Hoeffding intervals for bounded independent returns with appropriate union bounds.

## 8. Phase 3 — Opponent selection

Compute distance_matrix.csv/.npy using the maximum absolute difference between payoff columns. Check symmetry, nonnegativity, zero diagonal and triangle inequality (within numerical tolerance). Distinct policies may have zero distance.

Primary proposed K values: 1, 3, 5, 7, 10 (confirm before full runs). Use exact discrete K-center via SciPy MILP threshold feasibility over distinct distances. For radius r, choose K binary centers so every candidate is covered by at least one selected center within r. Search the smallest feasible radius. Verify optimality status; report solver gaps/timeouts rather than silently claiming exactness. Optimal sets may depend on the solver. Assign centers to themselves and break remaining nearest ties by smallest candidate ID. Compute nearest-center assignments in O(NK) after selection. Save selected IDs, assignments, radius and sampling weights.

| Method | Selection | Episode sampling |
|---|---|---|
| Random Fixed | K uniformly sampled distinct candidates | Uniform |
| Strong Fixed | Top K by -mean_i A[i,j] | Uniform |
| Diverse Fixed | Maximize sum of pairwise selected distances | Uniform |
| All Fixed | All 35 candidates | Uniform |
| Periodic Self-play | Current learner snapshot, refreshed periodically | Frozen between updates |
| PFSP | Historical opponent pool | Dynamic win-rate-based weights |
| Proposed 1 | K-center | Uniform |
| Proposed 2 | Same K-center centers | Nearest-center probability mass |
| K-medoids-uniform | Reference-weighted discrete K-median | Uniform |
| K-medoids-cluster-mass | Same medoids | Nearest-center probability mass |

K-medoids minimizes sum_i q_star(i) min_{r in F} d(i,r) via SciPy MILP with K binary centers and one binary assignment per candidate to an open center. This cost equals W1 for cluster-mass weights. K-center minimizes the maximum nearest distance and need not minimize W1. Compute uniform W1 separately by finite transport.

Keep CRM as a diagnostic. On exact probe rows, the cluster-mass radius certificate requires |D_qf| > 2R(F), impossible for R >= 1 with payoffs in [-1,1]. Estimated gaps and radii are empirical. Probe guarantees do not transfer automatically to new policies. A minimax result allowing weights to adapt to an unknown target cannot justify fixed proxy weights. Defer novelty, learning benefits and further theory pending comparative evidence and literature review.

The current synthetic pilot uses greedy farthest-pair Diverse. The planned exact Diverse Fixed baseline uses MILP with binary center and pair variables, linearized pair products, exact K cardinality. For K=1 diversity objective is tied; use a documented deterministic tie rule. Random Fixed must be repeated over selection seeds. Proposed 1 and 2 share identical selected centers. At K=1 they coincide; at K=N both reduce to All Fixed under uniform target weights.

PFSP details are not yet agreed: proposed initial design uses frozen historical learner snapshots, periodic updates and weights proportional to (1-win_rate)^2 with draws counted as half and uniform fallback if all weights vanish. Validate and approve before implementation of full PFSP runs. Define snapshot capacity and win-rate estimation budget explicitly. GP self-play/PFSP use frozen champion snapshots, not mutable population members; update at generation boundaries. Confirm these GP adaptations before production.

## 9. Experiment 1 — Synthetic matrix games

Generate bounded synthetic zero-sum payoff matrices with multiple structures (proposed: independent random, clustered/low-rank and cyclic/non-transitive). For square symmetric games enforce antisymmetry. Generate candidate mixed policies using Dirichlet concentrations 0.1, 0.5, 1 and 5; use a common pool for both sides. Proposed initial pool size 35, configurable action count and number of seeds. These synthetic settings require approval.

For base action payoff matrix B and candidate policy vectors p_i, compute A[i,j]=p_i^T B p_j exactly. Compare both weightings of K-center and K-medoids alongside Random, Strong, Diverse, All and the Exact benchmark. Match pool, A, K, reference distribution and seeds. Repeat Random across selection seeds. Report radius, reference-weighted mean nearest distance, W1, Kendall tau-b, strict reversal rate among pairs untied in both rankings, separate tie counts and mean and maximum absolute gap errors. Compute rankings of candidate row policies under q_f and q_star, certified pair fraction, empirical rank agreement and optimality gap. Exact optimization over the finite candidate set uses argmax of A q. Additionally report exact best response over the full action simplex (maximizing B times the opponent mixture); do not apply finite-probe certificates to this larger class without verifying the Lipschitz condition there. All Fixed is the exact target optimum for the same feasible policy class.

### Experiment 1 method selection

The optional `exp1 --methods` list is validated and deduplicated in registry order. The effective list appears in metadata under both `methods` and `config.methods`. Hash the complete effective configuration and pass it to every worker. The default list includes all registered methods. Resume and import checks require the same method set. A selected cluster-mass method can compute its own centers when its uniform counterpart is absent. Only the corresponding selected uniform method can provide cached centers. The two direct greedy methods never invoke a MILP.

### Experiment 1 Problem-based-Greedy

`selection.exp1.problem_based_greedy(A, q, k, solver)` and PGDM-Greedy use the same forward search and precompute b=Aq once. Problem-based-Greedy calls `problem_based_fixed_support(A, b, support, solver)`. On support F, minimize t subject to −t ≤ A[:,F]w−b ≤ t, sum(w)=1, w≥0 and t≥0. The LP has |F|+1 variables and 2m inequalities. Expand the cleaned simplex weights to all N columns and verify max(abs(Ap−b)) against both t and the solver objective. Only A and q enter the selection criterion. The greedy support has no global optimality guarantee.

For each K, start from scratch. Both methods continue through zero error, allow zero weights, evaluate singletons directly and return q at K=N. They select the smallest ID within the feasibility tolerance of the minimum and reject a material increase. At most KN−K(K−1)/2 candidate evaluations are needed. The number of evaluations alone does not determine runtime.

The new method records `pb_greedy_objective`, `pb_greedy_lp_calls`, `pb_greedy_lp_seconds`, `pb_greedy_lp_status` and `pb_greedy_shortcut`. Each HiGHS call uses one thread and the configured per-call limit. Selection and optimization seconds cover the entire search including preprocessing. LP seconds include failed calls. Distance construction and post-selection transport belong to evaluation for these two methods. On interruption, save the failed candidate, failure stage, reason, completed iterations and candidates, and last complete feasible distribution. Never count an unfinished iteration as successful.

### Experiment 1 PGDM-Greedy

Call `selection.exp1.pgdm_greedy(A, q, k, solver)` with the known reference or proxy. Precompute b=Aq. For each remaining ID in ascending order, append it to the ordered support S. On this tentative support minimize u−l with simplex weights w and free extrema l,u subject to l ≤ A[:,S]w−b ≤ u. SciPy linprog with HiGHS solves the fixed-support LP. Check feasibility, residual extrema and objective after numerical cleanup. Singletons use direct evaluation. Select the smallest ID within solver feasibility tolerance of the best objective. Check that adding a slot cannot increase the optimum beyond tolerance. Allow zero weights and keep the full selected ID list.

There are KN−K(K−1)/2 candidate evaluations and N fewer LP solves on a completed ordinary run. Step t has t+2 variables, 2m inequalities and one equality per candidate. A rough solver cost is O(K N T_LP(m,K)) plus construction and evaluation. K=N returns q directly and is excluded from ordinary scaling. Only fixed-support weights have LP optimality guarantees. No approximation ratio is assumed.

The result includes support, full probabilities, objective, history and metadata. Raw rows record completed_iterations, completed_candidates, pgdm_lp_calls (including failed calls), pgdm_lp_status, pgdm_shortcut, selection_seconds and solver_status. Singleton and shortcut statuses indicate no LP. A SolverFailure carries the last complete iterate in diagnostics. Checkpoints retain its weights and history, failed candidate when applicable, feasible_incumbent and failure_stage. Incomplete runs contribute to runtime and failure counts only. Time limits apply per call.

### Experiment 1 ranking distance

`selection.static.payoff_distance` and `ranking_distance` accept a finite M by N probe matrix. With delta_n=A[n,i]-A[n,j], use max |delta_n| by default or max delta_n minus min delta_n for `metric="ranking"`. The latter equals the largest absolute change in any probe pair gap. Accumulate row maxima and add the transpose to obtain the unscaled range in O(M N²) time and O(N²) workspace. Column-wise shifts cancel. Zero-distance opponents stay distinct. Keep self-assignment, then smallest ID for other nearest ties. Optimal support ties remain solver-dependent.

K-center-ranking-cluster-mass and K-medoids-ranking-cluster-mass reuse the existing objectives. For cluster mass, the nearest assignment attains W1 under its own metric since every unit of source mass must travel at least its nearest distance. Solve transport under the other metric and for uniform weights. Radii cover all selected IDs (`representative_count`), even zero-mass centers. `support_size` counts strictly positive weights after cleanup.

For any coupling, each probe gap changes by at most expected ranking cost. Since ranking cost is at most twice payoff cost pointwise, range(A(p-q_star)) <= W_rank <= 2 W_pay. For each unordered probe pair compute CRM = |D_p| - b and lower bound |D_target| - 2b with b = 2 W_pay or W_rank. Save pair means and fractions with CRM above the configured tolerance. Scores in distributions.jsonl allow reconstruction of each margin. Check both inequalities and CRM dominance on each fixed distribution. These probe guarantees do not extend automatically to unseen policies or compare different distributions. The optimization remains classical scenario reduction. Novelty and empirical superiority are open.

Charge each standalone selector its distance, support, assignment and weighting costs, including reused payoff centers. Matrix time excludes distances. Total adds matrix, standalone selection and best response. Evaluation overhead includes diagnostic transports and remaining metric construction. Solver call timings measure actual calls. Per-call MILP records retain status, checked incumbent feasibility, incumbent objective and available gap, including infeasible radius probes. Timeouts remain failures even with a feasible incumbent.

### Experiment 1 problem-based baselines

`selection.exp1.problem_based(matrix, target, k, solver)` receives only the design matrix B (A for probe, C for full), target q_star, K and the existing solver. It returns a ProblemBasedResult with original column IDs, N probabilities, achieved objective, SciPy status, MIP gap when available and elapsed seconds including model construction and cleanup. The experiment records this joint solve in selection time.

SciPy MILP minimizes t subject to -t <= B(p-q_star) <= t componentwise, 0 <= p <= z, binary z, sum(p)=1, sum(z)<=K and t>=0. Only probabilities above solver_feasibility_tolerance (1e-9 in both configurations) survive. Validate primal and integrality residuals before cleanup, then check mass, support and agreement of the normalized distribution's error with t and the solver objective. No subsequent weighting is applied.

Use one solver thread and the configured time limit. Require optimal status with zero requested gaps. For these two baselines only, accept a positive reported relative gap up to eight float64 machine epsilons when primal and dual objectives also agree within feasibility tolerance. Keep the actual gap. Failed checks and timeouts leave performance missing even with an incumbent. No secondary tie objective is used. Equally optimal distributions can lead to different rankings and best responses across solver versions.

## 10. Phase 4 — Experiments 2 and 3

For GP and PPO, match interaction budgets and freeze static opponent distributions throughout training. Independently evaluate ranking preservation separately on newly generated policies and held-out policies. Train fresh learner policies against the selected opponents. For fixed methods sample one opponent at episode start according to the specified distribution; hold it fixed throughout that episode and throughout training as a member of the frozen pool. Use common configurations and matched seeds across methods. Evaluate role-balanced performance.

### GP (Experiment 2)

Use symbolic expression trees that score legal actions from the same information-state features available to PPO, plus action identity (e.g. one-hot). Apply masked softmax to obtain stochastic actions. Proposed primitive set: addition, subtraction, multiplication, protected division, min, max, abs, negation; terminals are observation components, action indicators and bounded ephemeral constants. Bound tree depth and numerical outputs; handle nonfinite values deterministically. Use mean normalized payoff as fitness; tournament selection, subtree crossover/mutation and elitism. Use matched opponent/chance scenarios within each generation and refresh across generations. Log best and mean fitness, validation payoff, expression size and cumulative game interactions. Save executable trees and champion checkpoints. Population size, generations, rates and fitness sample counts require pilot calibration; do not substitute GA over neural weights.

### PPO (Experiment 3)

Use a masked categorical actor and value critic (proposed two-layer MLP, configurable widths). Standard clipped PPO, GAE, entropy regularization, advantage normalization and gradient clipping. Handle turn-based transitions correctly: rewards and discounting must reflect the learner's decision trajectory, including terminal rewards following opponent/chance moves. Record all hyperparameters and tune on development data only. Use the Phase 0 convergence findings to determine budgets; avoid tuning separately to favor a selection method.

### Fair comparison

Match total environment interaction budgets across selection methods within each optimizer; report episodes, decision steps, wall-clock time and selection/precomputation costs separately. Count PFSP evaluation interactions and GP fitness evaluations. Use common independent evaluation schedules. Do not claim equal compute merely from equal epochs/generations. GP and PPO are separate experiments, not a head-to-head optimizer comparison.

## 11. Phase 5 — Evaluation

Evaluate final learners against all 35 candidate policies and separately against 20 held-out policies. Use role-balanced independent evaluation with identical budgets across methods. Report normalized mean payoff (primary), win/draw/loss, learning curves versus interactions, wall time, and uncertainty across independent training seeds. Report per-opponent results and worst-case payoff as secondary metrics. Use fixed validation data for checkpoint selection; held-out results only after configurations are frozen.

For ranking analysis report R(F), actual Wasserstein distance where useful, absolute pairwise ranking-gap errors, fraction of strictly certified pairs, rank agreement (handle ties explicitly), and target optimality gap where exact optimization is available. Distinguish probe/candidate row results from unseen learner results. For weighted sampling the nearest-center transport is optimal for fixed centers with free weights; uniform weights need a separate transport calculation. Do not infer actual win probability monotonicity from expected payoff or a Cantelli lower bound.

Proposed final repeat count: 10 independent training seeds per method/configuration, subject to pilot cost and variability. Report seed-level confidence intervals and paired comparisons where applicable. Do not treat individual games as independent training replicates.

## 12. Acceptance checklist and execution order

- [ ] Standalone repository and reproducible environment; verify OpenSpiel game parameters and adapters.
- [ ] Unit tests: legal masks, hidden information exclusion, payoff normalization, role averaging, stochastic policy probabilities, GP protected operations, PPO terminal handling.
- [ ] Phase 0 pilot scripts and plots; STOP for approval of convergence budget and snapshot interval.
- [ ] Phase 1 population manifests and frozen checkpoints; separate held-out manifest.
- [ ] Phase 2 small exact/MC comparison; STOP for approval of pair evaluation budget.
- [ ] Phase 3 exact selection tests against brute force on small instances; weights sum to one, assignments nearest, radius correct, deterministic ties.
- [ ] Exp. 1 exact tests and plots; verify weighted bound on finite exact matrices.
- [ ] GP/PPO smoke runs, approve remaining hyperparameters and dynamic baseline details before full experiments.
- [ ] Final evaluation, raw results, summary tables, plots and reproducibility instructions.

Implement only the scaffolding, game adapters, initial policies and Phase 0 pilot first. Do not automatically execute the full experiment grid. Unconfirmed choices above are proposals, not finalized experimental settings.
