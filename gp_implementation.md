# Exp2: Genetic programming with reduced opponent distributions

## 1. Objective and scope
Implement Exp2 in the existing `opponent-selection` repository without changing Exp1 behavior or its results. Test whether preserving payoff gaps through PGDM improves actual evolutionary policy learning relative to alternative opponent reduction methods. Start with two-player zero-sum Leduc Poker in OpenSpiel; keep game-specific features behind an adapter for future Goofspiel experiments. Do not implement Goofspiel in this phase. Do not assume PGDM wins.

## 2. Opponent pools
Generate three independent pools of 40 fixed policies each (120 policy entries). Each pool has uniform target distribution q_star[j] = 1/40. No cross-pool reuse of learned checkpoints or MCCFR runs. The uniform random baseline is intentionally identical across pools; fixed heuristic templates may also be shared, so pools are independent in learned-policy generation, not 120 necessarily distinct strategies.

| Type | Per pool | Generation |
|---|---:|---|
| Uniform random | 1 | Uniform over legal actions |
| Heuristic | 4 | Aggressive, passive, conservative, card-strength-based |
| Early MCCFR | 10 | 100 iterations |
| Intermediate MCCFR | 10 | 1,000 iterations |
| Late MCCFR | 10 | 10,000 iterations |
| Perturbed MCCFR | 5 | Independently trained MCCFR policies with legal-action probability perturbation |

Use OpenSpiel external-sampling MCCFR, average policy, independent seeds for each learned entry. Inspect the installed API rather than assuming its seed or serialization interface. Use isolated RNG streams/processes as needed. For the five perturbed entries, provisional iteration budget 1,000 and epsilon values 0.05, 0.10, 0.20, 0.30, 0.40; mix the learned distribution with uniform legal actions. Define and document heuristic rules explicitly; use only player-visible information. Persist tabular action probabilities for both roles, policy IDs, seed, iteration count, type and perturbation. Check normalization, legal actions and coverage of reachable information states; document fallback for unseen states (uniform legal actions). Do not silently regenerate pools on resume.

Before training, report duplicate policies, pairwise payoff-profile distances, effective rank and policy strength summaries. Iteration budgets and perturbations are provisional; if diversity is inadequate, report it and propose changes before running the full experiment. Do not select pools based on PGDM performance.

## 3. Payoff matrix and exact evaluation
For each pool, use its own 40 policies as both probes and opponents. No separate probe pool. Build A[i,j] = g(rho_i,rho_j), a 40 x 40 matrix. Define g as expected return of the evaluated policy, averaged equally across the two player roles. Traverse the game tree with chance probabilities and legal action probabilities; no Monte Carlo rollout noise in the primary experiment. In a two-player zero-sum game with this role averaging, A should be antisymmetric and diagonal zero within numerical tolerance. Verify against OpenSpiel reference expected returns on small cases; do not force antisymmetry to conceal errors. Cache game topology and information-state indices, policy probability tables, and fixed opponent probabilities. Compile or vectorize evaluation where useful; test against a simple recursive reference implementation. Preserve imperfect-information constraints: a policy must return identical probabilities at states sharing its information state.

Record actual payoff evaluations and wall time, including matrix construction. Exploit antisymmetry only after validating the evaluator. Exact evaluation is the primary design; benchmark before full execution and report infeasibility rather than silently switching to rollouts.

## 4. Opponent reduction
Reuse existing Exp1 selection routines where possible; inspect their actual interfaces and verify objective equivalence. All methods use the same A, q_star and K within each pool. Selected distributions are fixed throughout GP training.

- All opponents: p = q_star, K = 40; no reduction.
- Random: sample K distinct opponents uniformly without replacement, uniform weights 1/K; seed by pool and replicate.
- Weighted K-medoids: existing payoff-profile distance d(i,j) = max_r |A[r,i]-A[r,j]|; minimize q_star-weighted nearest-medoid distance using existing solver, assign cluster probability mass to medoids. Record solver status and tie-breaking.
- Problem-based-Greedy: forward support selection with LP weight optimization minimizing max_i |[A(p-q_star)]_i|.
- PGDM-Greedy: same forward search and LP solver settings, minimizing max_i [A(p-q_star)]_i - min_i [A(p-q_star)]_i.

For both greedy methods, at each step evaluate candidate additions, reoptimize all weights on the candidate support, select the best candidate with deterministic tie-breaking. Enforce p >= 0, sum(p)=1, zero outside selected support. Record selected IDs, actual positive support size, weights, objectives, solver calls and time. Never replace optimized weights by uniform weights. If selection fails, record failure; no silent fallback. Cache deterministic selections across GP seeds; report both standalone and amortized costs.

## 5. GP policy representation
One individual contains three expression trees, one score per semantic action: Fold, Call/Check, Raise. Obtain actual action IDs from OpenSpiel and validate mapping. Use the same state features for all trees. Proposed terminal set (verify extraction against installed Leduc API):

- private card rank, public card rank (sentinel before reveal), public-card-visible indicator, pair indicator;
- betting round, pot size, amount to call, current-round raise count;
- opponent last action (one-hot including no previous action), player role, legal-action indicators;
- ephemeral numeric constants sampled uniformly from [-1,1].

Normalize numerical features with fixed game-rule-based scales; document all encodings and scales. Do not use opponent private cards, future chance outcomes, opponent identity, hidden state or target evaluation results. Test identical features for identical information states. If an optional feature cannot be reliably extracted, document and omit it rather than leak hidden information.

Function set (provisional): addition, subtraction, multiplication, protected division (return numerator when |denominator| < 1e-8), min, max, unary negation. Clip intermediate values to [-100,100] and reject nonfinite values; document exact behavior. Trees produce logits, not action IDs.

Training policy: masked stable softmax over legal actions with temperature 1.0. Subtract max legal logit before exponentiation. Illegal actions receive zero probability. Exact evaluation integrates action probabilities, not sampled actions.

Evaluation of the SAME trained individual in two modes:
- Soft: identical masked softmax.
- Hard: argmax among legal actions; deterministic smallest action ID for ties.

Do not train a second Hard GP, change trees, or choose different champions using target scores. Hard is a deterministic conversion of a Soft-trained policy, not an independently optimized policy.

## 6. GP evolution and fitness
Fitness(pi) = J_p(pi) = sum_j p[j] g(pi,rho_j), using exact role-averaged expected payoff. Maximize fitness. No complexity penalty, win-rate bonus, variance penalty or target-distribution feedback. Structural depth limit controls bloat.

Provisional defaults:

| Parameter | Value |
|---|---:|
| Population | 100 |
| Generations | 100 |
| Trees per individual | 3 |
| Initial depth | 2–4 |
| Maximum depth | 8 |
| Tournament size | 3 |
| Crossover probability | 0.8 |
| Mutation probability | 0.2 |
| Elites | 2 |
| Softmax temperature | 1.0 |

Use ramped half-and-half initialization, tournament selection, subtree crossover between corresponding action trees, subtree mutation on a randomly selected action tree. Proposed operator convention: choose crossover or mutation exclusively for each nonelite offspring with probabilities 0.8/0.2; clone if an attempted operation violates depth after bounded retries. Document exact convention, depth definition, deterministic fitness tie-breaking, and RNG streams. Keep elites unchanged. Evaluate initial population at generation 0 and offspring through generation 100. Cache identical genotypes within a run; report actual cache misses. Select final champion by highest training fitness observed, not target payoff. Save all champion trees and generation summaries. Within each pool/replicate use identical initial populations across methods and K; use matched evolutionary seeds and separate selection RNG. Do not assume identical trajectories after fitness differences.

## 7. Experiment design
Three pools; K in {3,5,10}; four reduced methods plus All. Ten GP replicates per condition. Proposed seeds: 11,29,47,71,101,137,173,211,257,307. All is run once per pool/seed, not once per K.

Total: 3 x (4 x 3 + 1) x 10 = 390 GP training runs; 390 Soft and 390 Hard final evaluations. Primary comparison is PGDM-Greedy versus Problem-based-Greedy, with weighted K-medoids, Random and All as additional baselines.

Pilot first: one pool, K=3, one seed, all five methods, population 20, generations 5 (separate config/output). Benchmark exact evaluation and verify results before launching full runs. Pilot parameters are for smoke testing, not final evidence. Full experiment requires explicit execution by user.

## 8. Evaluation and regret
Evaluate the same champion against all 40 opponents with uniform target weights in both modes. Primary metrics: target payoff (higher better) and target regret (lower better). Use a valid best response to the fixed target opponent mixture as reference, not a best response to each opponent separately. Opponent identity is hidden and sampled once per game; averaging action probabilities at each state naively is generally NOT equivalent to this mixture. Compute the role-specific best response with correct mixture reach weights and information-set constraints, e.g. by aggregating opponent/chance counterfactual reach probabilities across policies and maximizing consistently at each information set. Verify with a tiny game or independently validated solver. Average role-specific optimum values for a role-aware policy. This is an unrestricted policy optimum, not a GP-class optimum. If exact best response cannot be validated, report target payoff and mark target regret unavailable; do not substitute a heuristic reference under the same name. Check regret nonnegative within tolerance.

At generations 0,10,20,...,100 (provisional diagnostic interval), evaluate current population under q_star in Soft mode, reuse these values for ranking and tournament diagnostics. Report strict target-nontied pair ranking agreement (training ties count as failures), Kendall tau-b, payoff-gap errors, and agreement of tournament winners under p versus q_star using identical tournament candidates and tie-breaking. Use actual logged tournament candidates where available; otherwise label as diagnostic sampled tournaments. Also log target payoff of training champion over time. Diagnostics must not influence evolution, selection, stopping, or hyperparameters. If diagnostic cost is high, use a predeclared reduced interval for all methods. Report diagnostics cost separately from training cost.

Compare at equal generations and equal cumulative training payoff-evaluation budget (include initial matrix cost in end-to-end comparison). Record wall time for opponent generation, matrix, selection, GP training, diagnostic and final evaluation separately. Report standalone versus shared/precomputed cost clearly. All need not construct a matrix for its training; charge only required preprocessing to each method. Use actual evaluation counts, not K times nominal population alone. Optionally report node visits to capture exact evaluator work.

## 9. Results and statistical analysis
Persist per-run and per-generation CSV/JSON, pool and selection metadata, champion expression files, config snapshot, code revision/hash, dependency versions, seed and runtime environment. Include failure rows, no silent exclusions. Suggested metrics: target_payoff_soft/hard, target_regret_soft/hard, train_fitness, rank_agreement, kendall_tau_b, tournament_agreement, max_gap_error, support_size, training_payoff_evals, matrix_payoff_evals, diagnostic_payoff_evals, stage_seconds, tree_sizes/depths.

Report per-pool, per-K and aggregate results with paired differences on matched seeds. Plot learning curves versus generations and cost, final payoff/regret, ranking/tournament agreement and runtime. Do not treat individual policy pairs or generations as independent replicates. Seeds are nested in pools; with only three pools, inference about new pools is limited. Report pool-specific effects and uncertainty, avoid claiming general superiority from pooled seed-level significance. Distinguish primary Soft results from secondary Hard conversion results; report multiple comparisons transparently. No tuning on final target results.

## 10. Implementation layout and execution
Inspect existing repository before editing. Suggested new modules: `experiments/exp2.py`, `gp/trees.py`, `gp/evolution.py`, `gp/policy.py`, `games/leduc.py`, `evaluation/exp2_report.py`, `configs/exp2-pilot.json`, `configs/exp2.json`. Adapt paths to existing conventions; preserve Exp1 commands and tests. Add OpenSpiel dependency with documented installation and compatible version. Support multiprocessing across independent runs, configurable worker count, deterministic seeds, atomic checkpoints, resume with config/code/pool hash validation, and no concurrent writes to same run. Save pool and matrix artifacts independently of GP runs.

Proposed CLI contract (implement or document equivalent actual commands):

```bash
python main.py exp2-pool --config configs/exp2-pilot.json --output results/exp2-pilot --workers 4
python main.py exp2-matrix --config configs/exp2-pilot.json --output results/exp2-pilot --workers 4
python main.py exp2 --config configs/exp2-pilot.json --output results/exp2-pilot --workers 4
python main.py exp2-report --output results/exp2-pilot
# After pilot review, use configs/exp2.json and results/exp2-full for all four stages.
```

## 11. Acceptance tests and deliverables
- Existing Exp1 tests pass unchanged.
- Pool generation reproducible; 40 entries per pool; no shared learned-run IDs across pools.
- Probability and information-state invariance tests, legal masking, stable softmax and deterministic Hard ties.
- Exact evaluator matches reference; role averaging, zero-sum and matrix antisymmetry tests.
- Reduction weights valid; greedy objectives agree with existing implementation; K=40 uniform target reference yields zero gap error.
- GP operators preserve depth, elites and legal policies; matched initialization verified; fitness uses optimized weights; diagnostics cannot alter RNG/evolution.
- Hard/Soft evaluation uses identical serialized champion; best-response mixture tests and regret checks.
- Resume produces same results as uninterrupted run; failure handling and cost counters tested.
- Provide changed-file list, actual execution commands, tests run/results, pilot timing, diversity diagnostics, and any deviations or unresolved issues. Do not claim full experimental results unless actually executed.

Implementation order: pool + exact evaluator + matrix; reduction integration; GP; evaluation/reporting; smoke test; pilot review; full experiment. All unspecified numerical choices above are proposed defaults, not empirically tuned settings.
