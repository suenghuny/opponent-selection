# Opponent-selection revision — additional baselines and ablation study

## 1. Scope and preservation

Implement this specification in the existing `suenghuny/opponent-selection` repository. It extends the fixed-population experiments, including the Deep RL pipeline on `revision/deep-rl`. Inspect the actual local HEAD, branch, working tree, configs and implementation before editing. Preserve any newer user changes.

- Exp. 1: Leduc Poker — Exact BR, native expected chip payoff.
- Exp. 2: SlimeVolley — PPO, existing native episodic payoff.
- Exp. 3: Sumo Ants — PPO, existing native episodic payoff.
- Matrix games: supplementary, analytic BR where applicable.
- Existing adaptive PFSP and PSRO experiments remain separate and unchanged.

Add Energy Distance (ED), BR-Diversity (BR-Div), PGDM-Uniform and Random-PGDM. The last two are ablations, not new competing methods. Do not change any existing PGDM, Problem-based, K-medoids, Random, All, Nash, Nash-TOP-K or PE-Greedy definition. Preserve previous configs, results, archives and CLI compatibility. Use opt-in extended configs and separate output directories. Do not remove existing baselines based on their measured performance.

Do not run full experiments, commit, push, reset or overwrite results automatically. Implement, perform small verification tests, and return exact manual execution commands for the actual implemented CLI.

## 2. Notation and shared protocol

Let P = {rho_1,...,rho_N} be the frozen training opponent population; A = {a_1,...,a_M} a frozen friendly probe population. Define G_ij = g(a_i,rho_j), the expected native payoff. Column v_j = G[:,j] is the payoff feature of opponent j. The reference distribution is p (uniform p_j = 1/N in the current primary experiment).

A selector produces ordered distinct selected IDs F with |F| = K, and a full N-dimensional vector q satisfying q >= 0, sum(q) = 1, q_j = 0 for j outside F. Selected count and positive-weight support size are distinct. Do not force positive weights where the existing optimization permits zeros, and do not silently threshold or renormalize a valid distribution to change its support.

Use the same frozen G, p, training pool, probe population, K values, independent outer pools, learner budgets, learner seeds and OOD panels for every applicable comparison. Do not change the reference or native payoff merely to favor a method.

The friendly learner optimizes

    J_q(pi) = sum_j q_j g(pi,rho_j).

For Exact BR, optimize the true expected native payoff under the mixture. For PPO, sample one frozen opponent with probability q_j per episode and keep that opponent fixed until the episode ends; use native rewards once, without multiplying sampled rewards by q_j again. Use paired learner seeds, equal learner interaction budgets and the existing role-handling and checkpoint rules.

The OOD panel must be independently generated and frozen by the existing protocol, with no feedback into selection, training, tuning or checkpoint choice. Report mean OOD native payoff under uniform evaluation weights; do not replace these weights with q or choose OOD opponents separately for different methods.

## 3. Methods and role in the study

| Method | Selection | Weights | Role |
|---|---|---|---|
| Random | Uniform random K-subset, without replacement | Uniform over selected IDs | Main baseline |
| K-medoids | Existing weighted medoids, Chebyshev payoff-column distance | Existing cluster mass | Main baseline |
| Problem-based | Existing greedy minimization of max_i abs((G(p-q))_i) | Existing fixed-support LP | Main baseline |
| ED | Forward greedy reduction of energy distance | Convex QP | New main baseline |
| BR-Div | Greedy determinant maximization of singleton BR features | Uniform | New adapted diversity comparator |
| PGDM | Existing greedy minimization of range(G(p-q)) | Existing fixed-support LP | Proposed method |
| All | All N opponents | p | Uncompressed reference |
| Nash / Nash-TOP-K / PE-Greedy | Existing methods | Existing weights | Supplementary security-oriented comparison |
| PGDM-Uniform | Identical selected IDs as PGDM | Uniform | Weight ablation |
| Random-PGDM | Identical selected IDs as Random | PGDM fixed-support LP | Selection ablation |

Keep BR-Div in the extended result tables, identifying its adaptation and extra computational cost. The main reference-compression comparison is Random, K-medoids, Problem-based, ED, PGDM, with All as a reference rather than a K-budgeted competitor. Report BR-Div as an additional diversity-based comparison; it can be shown in the same figure with its different objective explicitly identified. Keep existing security-oriented results in supplementary outputs. PFSP and PSRO remain separately reported, not counted as fixed K-compression baselines.

Use stable machine-readable method IDs; preserve existing IDs. Proposed new IDs: `Energy-Distance-Greedy`, `BR-Diversity-Greedy`, `PGDM-Uniform`, `Random-PGDM`.

## 4. Energy Distance (ED)

Source: F. Ziel, *The Energy Distance for Ensemble and Scenario Reduction*, arXiv:2005.14670, especially the discrete energy distance and forward selection formulation.

### 4.1 Objective

Use Euclidean distance between raw payoff columns (unsquared L2 norm):

    D_jl = ||v_j - v_l||_2.

For a fixed p and candidate q, use Ziel's half-energy convention:

    ED(p,q) = p^T D q - (1/2) p^T D p - (1/2) q^T D q
            = -(1/2) (p-q)^T D (p-q).

The factor 1/2 relative to the doubled energy-distance convention does not change the minimizer. Do not confuse this with linear-kernel MMD or the squared distance between mean payoffs. In particular, do NOT use squared Euclidean distances or copy K-medoids' Chebyshev distance into ED. The unsquared Euclidean distance is of negative type and permits a convex fixed-support formulation.

Construct a positive-semidefinite matrix C using any fixed anchor r, e.g. r=0:

    C_jl = D_jr + D_lr - D_jl,
    ED(p,q) = (1/2) (p-q)^T C (p-q).

Symmetrize only numerical roundoff. Verify symmetry, zero diagonal of D, finite entries, nonnegativity of ED within a documented numerical tolerance and PSD of C within scaled numerical tolerance. Do not silently repair materially negative eigenvalues. Use the existing raw payoff scale, with no method-specific feature rescaling.

### 4.2 Greedy support and optimal weights

For a fixed candidate support S, solve the convex QP

    minimize_q    (1/2) (p-q)^T C (p-q)
    subject to    q >= 0, sum(q) = 1, q_j = 0 for j outside S.

Implement a validated simplex-constrained QP with analytic gradient; use installed numerical solvers where practical and document solver, tolerances, stopping criteria and failure handling. Validate primal feasibility, recomputed objective and simplex KKT residual (within declared scaled tolerances). A solver success flag alone is insufficient.

Start with F empty. At each step evaluate every unselected j, optimize weights on F union {j}, and choose the candidate with the lowest verified ED. Use deterministic smallest-ID tie-breaking within the common solver tolerance, following the existing greedy methods. Retain the optimized q and objective at each step. Repeat until K distinct IDs are selected. For K=N, return p directly (zero ED). For K=1, evaluate the one-hot candidates directly. Do not replace ED with nearest-neighbor assignment or uniform weights.

The optimized objective should be nonincreasing along greedy support growth up to numerical tolerance. Record per-step objective, selected IDs, full q, QP calls, solve time, status, and residuals. If a candidate fails validation, report a failed selection rather than silently skipping it or substituting another selector.

This is greedy support selection + convex QP, not an exact global MIQP. Do not claim global support optimality.

## 5. BR-Diversity (BR-Div), adapted from ZSC-Eval

Source: *ZSC-Eval: An Evaluation Toolkit and Benchmark for Multi-agent Zero-shot Coordination*, Section 4.2. Its original setting is cooperative evaluation partner selection using approximate BR behavior features and a determinantal diversity criterion. Here implement a clearly labeled competitive fixed-training-pool adaptation, not a claim to reproduce the original complete algorithm or a reference-distribution approximation.

### 5.1 Singleton best-response features

For each training opponent rho_j, compute or train a friendly singleton best response

    b_j in argmax_pi g(pi,rho_j).

- Leduc: reuse the verified existing Exact BR implementation with a one-hot opponent distribution and existing seat convention. Independently verify payoff and BR optimality with the existing checks.
- Matrix: compute the exact best action using the same deterministic tie rule.
- SlimeVolley and Sumo Ants: train an approximate singleton BR with PPO using the same learner budget, architecture, native reward and seed conventions as the fixed-population learner. This is extra selection-stage compute, not final learner training. Use a predeclared singleton-BR seed schedule independent of final learner seeds. Use existing episode/role conventions.

Freeze the singleton BRs. Evaluate each b_j against all N training opponents using exact evaluation or the common frozen train-only matchup evaluation settings. Define a row feature

    h_j = [g(b_j,rho_1), ..., g(b_j,rho_N)] in R^N.

This payoff-profile feature is an explicit adaptation of the original behavior-feature definition. Do not use existing opponent column v_j as a substitute for h_j, and do not use OOD payoff features. Cache singleton BRs and their feature matrix H across K within a pool; record the policy hashes, evaluation settings and raw payoff observations or exact verification. Do not reuse singleton BRs as final trained policies unless the existing protocol explicitly allows identical frozen policy reuse across all applicable methods.

### 5.2 Determinantal selection

Construct the raw linear Gram matrix Phi = H H^T, where Phi_jl = h_j dot h_l. Select K distinct IDs by forward greedy determinant maximization:

    F_0 = empty
    j_t = argmax_{j not in F_(t-1)} det(Phi[F_(t-1) union {j}, F_(t-1) union {j}])
    F_t = F_(t-1) union {j_t}.

Use a numerically stable PSD determinant/log-determinant calculation, comparing only determinants of equal-sized candidate submatrices. Singular matrices have determinant zero and log-determinant -infinity. Use deterministic smallest-ID ties for equal/degenerate scores. Explicitly handle the all-singular case without NaN or arbitrary selection. Record raw Gram numerical rank, number of unique singleton BR hashes, feature rank, zero-determinant steps, and chosen IDs. Do not silently add ridge/jitter, normalize feature rows or swap to an RBF kernel to make the determinant nonzero; any such variant requires a separately named and documented optional experiment. Raw Gram determinants can favor feature magnitude; document this limitation and any rank degeneracy.

Return uniform q_j = 1/K on the chosen IDs. This weight assignment is our adaptation because the original evaluation-partner selection does not define training mixture weights. K=N selects all IDs with uniform weights. State explicitly that this is a greedy determinant-based adaptation, not exact fixed-size DPP sampling or global maximization.

Count singleton BR training interactions and time, feature-evaluation interactions and time, and determinant selection time in the method's selection/preparation cost. Cache costs once per pool and distinguish actual cached incremental cost from standalone/amortized cost. Equal final PPO learner budgets do not imply equal total compute.

## 6. PGDM ablation: factorial selection x weighting design

For each pool and K, evaluate the following 2 x 2 design.

| Selected IDs | PGDM LP weights | Uniform weights |
|---|---|---|
| PGDM greedy support F_P | PGDM (original) | PGDM-Uniform (new) |
| Uniform random support F_R | Random-PGDM (new) | Random (original) |

### 6.1 PGDM-Uniform

For each original PGDM selection, reuse exactly its ordered selected IDs F_P, including IDs with zero optimized weights. Replace only q:

    q_j = 1/K if j in F_P, otherwise 0.

Do not rerun or modify selection under a uniform-weight constraint. This ablation measures the contribution of the final optimized weights conditional on the original PGDM-selected support. It does not estimate the effect of replacing the weighting rule throughout greedy selection.

### 6.2 Random-PGDM

Reuse each existing Random selection replicate's exact ordered selected IDs F_R, paired by pool/K/selection seed. Random selection is uniform without replacement from the frozen training pool; do not generate new opponent policies, resample with replacement, choose the best random seed, or sample from the OOD panel. Optimize only the PGDM weights on F_R:

    minimize_q range(G(p-q))
    subject to q >= 0, sum(q)=1, q_j=0 for j outside F_R.

Reuse `selection/exp1.py::pgdm_fixed_support(A, b_ref, support, solver)`, currently with b_ref = A @ p (A is the existing code's name for payoff matrix G). Do not implement a different LP, and do not apply the greedy support selection stage to F_R. For each Random replicate use exactly the same F_R for Random and Random-PGDM.

### 6.3 Paired comparisons

Compute these planned contrasts at each K using pool-level aggregation:

- PGDM - PGDM-Uniform: weighting effect on PGDM support.
- Random-PGDM - Random: weighting effect on random support.
- PGDM - Random-PGDM: support-selection effect with PGDM final weights.
- PGDM-Uniform - Random: support-selection effect with uniform final weights.
- Interaction (PGDM - PGDM-Uniform) - (Random-PGDM - Random), as a secondary diagnostic.

The two selection procedures are distinct packages; the PGDM greedy support procedure itself uses optimized weights. The factorial design isolates conditional effects, not a universally independent or causal contribution of each internal step. Report possible interaction and do not assert additivity.

Save parent selection ID/hash for each ablation. Check selected ID equality, q equality to the stated rule, and shared learner/OOD seed alignment. If PGDM and its uniform variant have identical weights, their payoff should agree under deterministic Exact BR (or under identical reproducible PPO execution); do not drop such observations. Preserve all Random repeats, averaging them within each pool before pool-level inference. Do not count them as independent outer pools. Avoid redundant deterministic PGDM training for each Random replicate.

## 7. Integration with existing repository

Inspect the actual code rather than blindly using this list as a file layout. At the reviewed Deep RL branch:

- `selection/exp1.py`: existing `pgdm_fixed_support`, `pgdm_greedy`, `problem_based_fixed_support`, `problem_based_greedy`, solver/GreedyResult and failure diagnostics.
- `selection/static.py`: existing distance and static selection code.
- `experiments/baseline_fixed.py`: fixed method planning, frozen archive reuse, `legacy`, `selections`, and `response` for native Exact BR.
- Deep RL registry and pipeline: follow `DEEP_RL.md` and actual implementation; stages for pools, payoff, select, train, OOD, evaluate and report.
- Existing baseline reports, experiment configs, main.py dispatch and tests.

Implement ED and BR-Div in separate modules or appropriately scoped existing modules. Use shared selection result schemas, solver bookkeeping and validation. Integrate ED and ablations through both analytic and PPO fixed-selector paths; integrate BR-Div through an explicit dependency stage that has access to frozen opponent policies and the appropriate learner/evaluator. Do not treat BR-Div as a payoff-matrix-only selector or trigger undocumented BR training inside a report.

Update expected run planning, dispatch, config validation, fingerprints, archive handling, caches, reporting, method order and tests for opt-in extended methods. In particular the existing fixed selector registry's Nash-specific NEW branch and archive completeness assumptions must not accidentally route ED/BR-Div/ablations into Nash logic or expect them in old archives.

For ablations, obtain the parent result from the exact selected IDs/weights record (archived or freshly computed). Prefer explicit dependency resolution and deterministic reuse to relying on iteration order. Check that parent pools, matrices, p, configs, budgets and selection seeds match. Do not recompute random subsets with different RNG streams. Record source hashes and parent selection IDs. Existing archives remain valid only for the original methods they actually contain.

Add opt-in configs and documentation. For primary Leduc, reuse the existing expanded experiment's frozen training pools, probe/payoff matrix, K grid, Random repeat schedule and OOD panels. Reuse original Exact BR policies/evaluations only after compatibility and integrity checks; otherwise re-evaluate on identical frozen panels in the new directory. Do not duplicate old frozen training or OOD generation when exact matching artifacts are available. For Deep RL, implement support and verification first; retain the current pilot and production approval policy. Do not increase PPO budget or change simulation dynamics in this revision.

Suggested new output roots (never overwrite existing files):

    results/main-experiments/exp1-leduc-baselines-v2/
    results/main-experiments/exp2-slimevolley-baselines-v2/
    results/main-experiments/exp3-sumo-ants-baselines-v2/
    results/main-experiments/appendix-matrix-baselines-v2/

Use the actual existing CLI/config conventions. Add fail-fast checks for stale or incompatible artifacts, and keep the original modes working.

## 8. Evaluation, statistics and reporting

OOD mean native payoff is the primary outcome. Report each K (all predeclared K, including unfavorable small-K settings), across independent pools. All is an uncompressed reference, not a K-budgeted method. Display its reference line and a planned comparison at the largest K; retain all K-wise comparisons in the output if produced by the existing protocol. Do not present a nonsignificant difference as equivalence or infer that All must generalize worse.

Preserve the existing hierarchy: roles and episodes -> opponents -> OOD panels -> learner seeds / selection replicates within each training pool -> independent training pools. Use paired pool-level differences, not individual games, opponent-level rows or repeated seeds as independent samples. If the same OOD panels are shared across pools, describe inference as conditional on those frozen panels. Maintain existing paired sign-flip tests and paired pool bootstrap intervals with their assumptions and minimum-pool checks; report effect size, uncertainty, raw p-value, Holm-adjusted p-value, and actual matched pool counts. Two-sided tests. Predeclare comparison families per game: primary fixed-comparator contrasts across the K grid, supplementary security comparisons, ablation contrasts across K, and the separate planned All reference comparison. Preserve full historical raw/adjusted results without retroactively changing their families. Do not remove comparisons after inspecting results; missing comparisons and failed runs must be surfaced, not silently discarded.

Add training-reference diagnostic metrics (not ID performance as a main result) on the same frozen probe matrix:

    e = G(p-q)
    B_G = max_i e_i - min_i e_i
    B_PB = max_i |e_i|
    ED(p,q) as defined in Section 4
    rank reversal rate over unordered distinct probe pairs

For reference gaps |D_p(a,b)| > tolerance, define strict reversal by D_p(a,b)*D_q(a,b) < 0 with both gaps outside the tie tolerance. Report reversals / eligible reference non-tied pairs, q-induced ties separately, number of eligible pairs and tie tolerance. If denominator is zero, report undefined, not zero. Also report retained-order rate and optionally CRM certificate coverage using the theory's actual certificate convention. Do not claim that lower B_G on the finite probes proves OOD performance superiority. No OOD data may be used to obtain these measures for selection.

Outputs (adapt to current schema while retaining these fields):

- Selection artifacts: F, full q, parent hash, p, solver diagnostics, objective history, effective support and timings.
- ED and BR-Div diagnostics, singleton BR hashes, feature matrix and training/evaluation costs.
- Per-policy runs, per-pool aggregates, OOD summary, family-wise OOD summary and paired comparison CSVs.
- `ablation_summary.csv`, `ablation_paired_comparisons.csv`, ranking diagnostic CSV, cost table, audit/metadata JSON.
- Paper-ready PNG/PDF OOD curves by K, uncertainty intervals, All reference; separate BR-Div/security supplement if needed; a 4-curve ablation plot and payoff-gap/reversal diagnostic plots.
- Raw and Holm-adjusted p-values clearly distinguished. Never mark raw-only significance as Holm-significant.
- Record source revision, config, dependency versions, pool/probe/panel hashes, run seeds, failures and coverage.

## 9. Verification and acceptance criteria

Add tests and run only a small smoke or pilot subset that is explicitly bounded. Do not launch production.

1. ED: compare direct distance formula to anchored QP objective; test anchor invariance, K=1 exhaustive choice, K=N p shortcut, identical columns, nonuniform p, feasible simplex solutions, KKT validation, greedy exhaustive candidate agreement on tiny matrices, deterministic ties, nonincreasing objective, and failure handling.
2. BR-Div: test known orthogonal/duplicate/zero feature rows, deterministic greedy determinant choice, numerical rank deficiency, all-singular candidates, exact K and uniform q. Verify singleton BRs are against one opponent, features against training opponents only, and selection costs recorded.
3. Ablations: on a fixed pool test exact support equality with parent; PGDM-Uniform q exactly 1/K; Random-PGDM LP result matches existing fixed-support solver and its gap objective is no larger than uniform on the same support within tolerance. Include K=1, K=N and zero-weight parent cases. Check seed pairing and identical input artifacts.
4. Regression: existing selectors, CLI defaults and archived outputs not changed. Existing Leduc Exact BR and Deep RL smoke tests still pass. No OOD leakage. All unchanged q=p. Run planner includes correct Random and Random-PGDM repeat counts, no accidental extra deterministic repeats.
5. End-to-end: tiny Leduc run with all new methods; verify native two-seat expected payoff, outputs, matched statistical unit counts and method-specific failure records. Use tiny Deep RL smoke cases to verify singleton training and feature evaluation stage, frozen opponents and final PPO training for both environments where dependencies are available. Smoke validates plumbing, not learning quality or significance.
6. Report actual commands, exit statuses and observed results. If dependencies or local frozen data are missing, state the specific blocker and commands to resolve it. Do not call unexecuted tests passed.

Final handoff: list files changed, formulas/solver choices, regression results, any deviations or unresolved issues, then provide exact copy-paste manual commands in order for environment setup, verification, Leduc extended experiment, SlimeVolley/Sumo pilot stages and report locations. Do not run full experiments or push automatically.

## References

- Ziel, F. *The Energy Distance for Ensemble and Scenario Reduction*. arXiv:2005.14670. The relevant adaptation is discrete energy-distance minimization and forward selection.
- *ZSC-Eval: An Evaluation Toolkit and Benchmark for Multi-agent Zero-shot Coordination*. NeurIPS 2024, Datasets and Benchmarks. The relevant adaptation is BR-feature determinantal partner selection; the original cooperative evaluation protocol is not reproduced here.
- Existing CRM/PGDM theory and repository specifications (`DEEP_RL.md`, baseline equations and current source) define the unchanged reference-compression and experimental protocol.
