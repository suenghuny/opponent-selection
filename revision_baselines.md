# Revision: Game-theoretic and adaptive opponent-selection baselines

**Repository:** `suenghuny/opponent-selection`  
**Mathematical specification:** `baseline_equations_v2.pdf`, Sections 1–6.  
**Purpose:** Implement additional baselines for the existing opponent-selection research without altering its existing methods, native objectives, frozen populations, or historical results.

This document is the implementation brief for Codex. Read the entire document and inspect the current repository before editing. Where the PDF marks a setting as provisional, this brief distinguishes the implementable smoke-test specification from production settings that still need approval.

## 1. Scope and non-negotiable requirements

Implement three **separate** protocols:

| Protocol | Methods | Main output | Primary use |
|---|---|---|---|
| A. Fixed-population selection | PGDM, Weighted K-medoids, Random, Problem-based, All, Nash, Nash-TOP-K, PE-Greedy | One opponent distribution and one trained friendly policy per selection | Primary matrix and Leduc native-payoff comparisons; Exact BR |
| B. Adaptive matchmaking | PFSP and matched fixed-distribution PPO controls | One trained friendly PPO policy per run | Separate RL comparison; PFSP has no native support budget |
| C. Iterative population expansion | Nash-PSRO and PSRO+PGDM | Learned populations, final Nash mixture and final BR | Separate iterative experiment; start with Exact BR in matrix games and Leduc |

- Implement and test A first. Implement B and C in separate modules/commands after the fixed-population selectors are verified. Do not merge their results into A's Exact-BR tables.
- Preserve ALL current implementations, including PGDM-Greedy, Problem-based-Greedy, K-medoids-cluster-mass, Random, All, other Exp1 methods, prior GP experiments and win-probability archives. Do not reactivate GP or win-probability optimization in the new primary runs.
- Do not change existing default method sets, manifests, CLI behavior, seeds, training/holdout generators, solver tolerances, archived method IDs, or prior results. The new experiments must be opt-in with fresh outputs.
- Use a separate working branch, e.g. `revision/baselines`. Do not force-push, reset, merge, delete results, or upload large generated artifacts.
- Run unit tests and small end-to-end smoke tests only. Full experiments are executed by the researcher via explicit CLI commands after review. Never silently invent missing production hyperparameters.
- Keep raw payoffs and the native optimization objective: matrix expected payoff; Leduc expected chip payoff (existing two-seat convention). Win probabilities are allowed solely as PFSP matchmaking inputs or supplemental diagnostics.

## 2. Repository integration and notation

### 2.1 Repository locations verified by read-only inspection

Read the latest versions of the following and the tests/configurations they reference:

- `README.md`, `IMPLEMENTATION.md`, `EXPERIMENTS.md`, `PAYOFF.md`, `LEDUC_LARGE.md`, `LEDUC_OOD.md`.
- `main.py`: existing CLI includes `exp1`, `exp1-report`, `payoff-freeze`, `payoff`, `matrix-population`, `leduc-large`, and archived/pilot commands.
- `selection/exp1.py`: existing `Solver`, `SolverFailure`, `pgdm_greedy`, `problem_based_greedy`, fixed-support optimizers.
- `selection/static.py`: `payoff_distance`, `kmedoids`, `select_static`, cluster assignments.
- `experiments/exp1.py`, `experiments/exp2.py` (including `reduce_opponents` and `REDUCED`), `experiments/payoff_freeze.py`, `experiments/leduc_large.py`.
- `evaluation/exp2_exact_br.py`, `evaluation/payoff_holdout.py`, `evaluation/leduc_ood.py`, `evaluation/leduc_large_report.py` and the existing training/BR/game adapters.
- `configs/exp1-smoke.json`, `configs/exp1-pilot.json`, `configs/leduc-large-smoke.json`, `configs/leduc-large.json` and their referenced inputs.

The paths above are starting points, not permission to assume signatures. Reuse repository interfaces and verify the actual checked-out code. Existing loaders may assume a fixed method count, square matrix, or GP records; write extension adapters rather than changing historical archive formats or weakening validation.

**Verified correction to PDF §2:** The current repository's payoff distance is Chebyshev, not Euclidean: `selection.static.payoff_distance` uses `cdist(matrix.T, matrix.T, metric="chebyshev")`; `experiments.exp2.reduce_opponents` calls that function. Preserve this exact convention for Weighted K-medoids. The Euclidean distance in the PDF was explicitly pending code verification. Do not substitute Euclidean or ranking distance.

### 2.2 Unified mathematical notation

- $A=\{a_1,\ldots,a_M\}$: friendly probe-policy population.
- $P=\{\rho_1,\ldots,\rho_N\}$: opponent candidate population; frozen in A and B.
- $G\in\mathbb{R}^{M\times N}$, $G_{ij}=g(a_i,\rho_j)$: probe payoff matrix, with friendly payoff sign (larger is better). In existing code this matrix may be called `A` or `a`; do not confuse it with the raw action payoff matrix.
- $g(\pi,\rho)$: expected native game payoff to friendly policy $\pi$ against opponent $\rho$.
- $p\in\Delta_N$: reference opponent distribution, uniform in the fixed-pool primary comparison unless the existing instance specifies another reference.
- $q\in\Delta_N$: selected training opponent distribution; **q is the output**, not the reference.
- $x\in\Delta_M$: friendly meta-strategy over probe policies, NOT the new friendly learning policy or an action vector.
- $F\subseteq P$, $|F|=K$: selected opponent IDs; $\Delta(F)=\{q\in\Delta_N:q_j=0\text{ if }\rho_j\notin F\}$.
- $J_q(\pi)=\sum_j q_jg(\pi,\rho_j)$; $e_i(q)=[G(p-q)]_i$.
- $\Delta_n=\{z\in\mathbb R^n:z\ge0,\ \mathbf1^T z=1\}$.
- Indexing is one-based in equations and zero-based in existing code. Preserve stable original policy IDs.

**Code notation mapping:** Existing selectors often name their reference argument `q` or `target`, and their output `p` or `probabilities`. Do not rename/reverse these interfaces. In this brief the mathematical reference is $p$ and output is $q$. The new selectors must return full-length probabilities aligned with the original columns, including exact zeros for unselected IDs.

## 3. Protocol A — fixed-population selection

### 3.1 Existing controls (no algorithm changes)

| Report label | Current method ID / definition |
|---|---|
| PGDM | `PGDM-Greedy` |
| Weighted K-medoids | `K-medoids-cluster-mass` |
| Random | `Random` |
| Problem-based | `Problem-based-Greedy` |
| All | `All` (full reference mixture only) |

Use the original implementations, original selection seeds and existing valid archives, where compatible. Do not introduce a new implementation of an old method.

$$\begin{aligned}
\mathrm{PB}:&\quad\min_{F:|F|=K,\ q\in\Delta(F)}\|G(p-q)\|_\infty,\\
\mathrm{PGDM}:&\quad\min_{F:|F|=K,\ q\in\Delta(F)}
\left[\max_i e_i(q)-\min_i e_i(q)\right].
\end{aligned}$$

PB/PGDM use their existing greedy support construction + fixed-support LP weight optimization, not exhaustive subset enumeration. Weighted K-medoids retains $d(\rho_j,\rho_l)=\|G_{:j}-G_{:l}\|_\infty$, minimizes $\sum_jp_j\min_{\rho_l\in F}d(\rho_j,\rho_l)$, and uses original nearest-center probability mass. Random samples K distinct policies and uses 1/K on them. All uses $F=P, q=p$.

### 3.2 New baseline: Nash (full pool)

**ID:** `Nash`. Use the same training-only matrix $G$ as the other selectors. Solve the finite two-player zero-sum meta-game:

$$
\max_{x\in\Delta_M}\min_{q\in\Delta_N}x^TGq
=\min_{q\in\Delta_N}\max_{x\in\Delta_M}x^TGq.
$$

Implement primal and dual LPs using SciPy HiGHS through the existing solver conventions, with unrestricted scalar variables $u,v$ (not constrained to nonnegative values):

$$
\begin{aligned}
\text{Row player:}\quad&\max_{x,u} u
&\text{s.t. }G^Tx\ge u\mathbf1,\ x\in\Delta_M;\\
\text{Column player:}\quad&\min_{q,v} v
&\text{s.t. }Gq\le v\mathbf1,\ q\in\Delta_N.
\end{aligned}
$$

- Solve and validate both LPs. Recompute $L=\min_j(x^TG)_j$ and $U=\max_i(Gq)_i$; require $U-L$ within the documented numerical feasibility tolerance (scaled only if required by the numeric convention). Record both objectives and residuals.
- Return $x^*,q^{NE}$, the game value bounds, and solver diagnostics. The selected set is $F=P$; the training distribution is $q^{NE}$.
- Support rectangular, nonsymmetric, negative-payoff and zero-payoff matrices. Do not assume antisymmetry, positive values, or unique equilibria.
- Allow zero Nash probabilities. Do not add smoothing, uniform blending, entropy regularization, or secondary optimization unless separately specified. Document multiple optima/solver-dependent ties.
- Cache the Nash solution once per exact matrix and solver configuration; use the same validated solution for Nash-TOP-K and PE's row-side LP. No holdout dependence.
- Nash plays the finite probe game. It is not necessarily an equilibrium over the full friendly/opponent policy spaces.

### 3.3 New baseline: Nash-TOP-K

**ID:** `Nash-TOP-K`. This is the fixed-pool Nash-weight truncation baseline corresponding to the truncation module in Tang et al. (2025), Eq. 6, as recorded in the PDF.

$$
F=\operatorname{TopK}_{\rho_j\in P}(q^{NE}_j),\qquad
q_j=\frac{q^{NE}_j\mathbf1\{\rho_j\in F\}}{\sum_{\rho_l\in F}q^{NE}_l}.
$$

- Sort by descending Nash weight, breaking exact ties by ascending original opponent ID.
- Choose exactly K IDs, even when fewer than K have positive weight. Keep zero-weight slots and report positive support size separately.
- Renormalize the retained Nash mass. The denominator is positive for a validated Nash simplex and $K\ge1$. Reject invalid input; do not silently fall back to uniform.
- Record retained mass and the untruncated Nash solution identity. Do NOT reoptimize weights on the truncated set.
- At $K=N$, the mixture must reproduce the same cached Nash mixture, NOT All's uniform reference.
- No response-diversity reward, response expansion, or additional D-PSRO components are included ($\lambda=0$ in the PDF). Label this as a truncation adaptation, not a full reproduction.

### 3.4 New baseline: PE-Greedy

**ID:** `PE-Greedy` (fixed-pool adaptation of Zhang et al., 2026; not full Global PSRO).

With $x\in\Delta_M$ and $q\in\Delta_N$, define the average two-sided finite-game regret:

$$
\epsilon_G(x,q)=\frac12\left[\max_i(Gq)_i-\min_j(x^TG)_j\right].
$$

$$
\mathrm{PE}_G(F)=\min_{x\in\Delta_M,\ q\in\Delta(F)}\epsilon_G(x,q).
$$

Because the row-side maximum-security value $L^*=\max_{x\in\Delta_M}\min_j(x^TG)_j$ does not depend on $F$, solve the friendly row-side Nash LP once and reuse $L^*$. For a tentative selected set $S$, solve exactly the following fixed-support LP:

$$
v(S)=\min_{w\in\Delta_{|S|},\ z\in\mathbb R}z
\quad\text{s.t.}\quad G_{:S}w\le z\mathbf1.
$$

Then $\mathrm{PE}_G(S)=\tfrac12[v(S)-L^*]$. The variable $z$ is unrestricted, including negative values. The weights $w$ map onto the columns of $S$ and are expanded to a full N-vector.

Use forward greedy support construction, with a fresh search for each K (consistent with existing greedy methods):

1. Start $F_0=\varnothing$.
2. At step $t=1,\ldots,K$, evaluate every remaining candidate $j$ (ascending original ID) using the fixed-support LP for $S=F_{t-1}\cup\{\rho_j\}$.
3. Select the candidate minimizing $\mathrm{PE}_G(S)$ (equivalently $v(S)$). Break numerical objective ties by smallest ID using existing greedy tolerance.
4. Set $F_t=S$ and retain the corresponding optimized weights. Reoptimize all selected probabilities at every candidate evaluation; continue through zero gap and allow zero weights.
5. Output $F_K$ and its final optimized $q$. Check simplex, support, reconstructed $v$ and PE, and nonincreasing completed-step objectives within tolerance.

Implementation details:

- Singleton objectives are computable directly as $\max_i G_{ij}$, without LP if consistent with the existing greedy convention.
- This avoids constructing an opponent distance matrix for selection. If common diagnostic metrics require distances, calculate them separately and exclude their time from PE selection runtime.
- Save support/weight history, LP call counts and times, status, failed candidate, completed steps, and feasible incumbent metadata. A failed candidate prevents certification of the greedy step; handle consistently with existing greedy failures. Never skip failed candidates silently.
- At $K=N$, the optimized objective should be zero within numerical tolerance. Due to nonunique equilibria the final $q$ may differ from Nash while attaining the same game value.
- Do not claim global optimality of the greedy support. LP optimality applies only to successfully solved fixed-support problems.

### 3.5 Fair comparison and method budget

- Budgeted methods: PGDM, Weighted K-medoids, Random, PB, Nash-TOP-K, PE-Greedy. Use the same existing K grid, pool, probe matrix, reference distribution and instance seed.
- Full-reference methods: All and Nash. Compute each once per training pool; when plotting against K, show constant full-pool reference lines with clearly marked actual budget and effective support. They are not K-constrained competitors.
- Generated policy order, historical Random replicates, selection seed schedule, normalization and original training matrices are unchanged.
- No additional pure-action/full-information payoff matrices enter selection for any comparable baseline. Exact BR may use its full action/game information **after** opponent selection, exactly as for existing methods.
- No test or holdout data enter selection, LP tie breaking, criterion choice, solver tuning, or the BR.

### 3.6 Friendly policy optimization and isolated evaluation

After selection, optimize the native objective with an independent common friendly optimizer:

$$
\pi^*\in\arg\max_{\pi\in\Pi}J_q(\pi)
=\arg\max_{\pi\in\Pi}\sum_{j=1}^N q_j g(\pi,\rho_j).
$$

- Matrix: use the existing analytic Exact BR against the selected opponent mixture. Preserve native matrix payoff units and existing BR tie rule. The new policy is an action strategy in the original game, not necessarily one of the probe rows.
- Leduc: use the existing two-seat native-chip Exact BR and verifier in `evaluation/exp2_exact_br.py`. Compute from training reaches and selected weights only; retain both seat policies/values under the original role convention. Use the existing policy representation and exact holdout scorer. No friendly GP or win-rate BR.
- Weighted expectation is applied **once**: exact aggregation uses $\sum_jq_jg(\pi,\rho_j)$; sampled learning draws $\rho\sim q$ and uses the unweighted native return (no second multiplication by $q_j$).
- Freeze selected IDs, probability arrays, training payoff, trained policy content/hash, configuration and input hashes before any holdout scoring. Keep the existing freezing/isolation audit. Do not adapt selection or policies based on evaluation results.

Evaluate the frozen friendly policy on the independently generated holdout pool $P^{test}$, uniformly:

$$J_{test}(\pi^*)=\frac1H\sum_{j=1}^H g(\pi^*,\rho_j^{test}).$$

Separate ID and OOD panels; reuse the same existing test populations for all methods in an instance and the same two-seat averaging for Leduc. Match historical source hashes/configs before reusing results. If archives are unavailable or incompatible, fail explicitly or generate a fresh **paired** study using the existing generators with explicitly configured seeds; do not mix unmatched historical and new results.

### 3.7 Integration into matrix and Leduc experiments

Design a dedicated opt-in runner (Section 6) using existing artifact readers and verified methods.

- Matrix: reuse existing Exp1 training-instance archives/generator and native-payoff freeze/evaluation adapters, e.g. data keys `B`, `P`, `C`, `A`, `target_weights`. Add new methods without changing Exp1's historical default method set. Reuse existing matrix game families, action counts, original candidate pools and K grid from the chosen config. Compute new distributions from `A` and use the existing `C` solely for Exact BR/evaluation. A new report must include matched legacy baselines and the three new baselines.
- Leduc: reuse the existing `leduc-large` training/ID/OOD design (or explicitly chosen compatible archives), original mixed policy composition, K grid, Random repetitions, shared OOD panels and existing Exact BR verifier. The current large design is 30 training pools × 10 OOD panels, with 40 training and ID opponents per pool. Do not alter it or rerun existing completed stages unnecessarily. Support the existing stage seals and data checks. Historical imported pools need new selection checkpoints for the three new methods, not a rewrite of historical policies.
- `experiments/exp2.py` currently has `REDUCED` and `reduce_opponents` with hard-coded original methods. Do not change the legacy constant/default behavior; use an explicit extension registry for this study.
- A dedicated report must derive method counts dynamically rather than assume the old number of policies (e.g. 105 per Leduc pool). Keep old readers unchanged or backward-compatible.

## 4. Protocol B — PFSP adaptive matchmaking (separate PPO study)

**ID:** `PFSP-Hard-Full`. Based on the prioritization function in Vinyals et al. (2019), not the full AlphaStar league. Use a frozen pool $P$ and a current learner $\pi_t$.

$$
w_j(t)=\Pr(\pi_t\text{ wins against }\rho_j),\qquad
q_j(t)=\frac{f(w_j(t))}{\sum_l f(w_l(t))}.
$$

Use the proposed hard function $f(w)=(1-w)^\alpha$, default $\alpha=2$ for smoke. If all priorities are zero, use uniform weights. Expose $f_{var}(w)=w(1-w)$ as a separately named optional variant, not the primary default.

Implementation requirements:

- Initial metadata: frozen opponent pool, PPO learner initialization seed, priority function/exponent, win-rate estimator, evaluation episode budget (or exact estimator where supported), refresh interval, draw convention, matchmaking RNG and role balancing. All must be explicit configuration fields.
- Initialize priorities uniformly until the first estimate; freeze the current learner snapshot for each win-rate refresh. Estimate win probabilities on the training pool alone (strict wins: positive native payoff, draws counted as non-wins in the PDF definition; if a half-draw convention is desired, expose it as a separately approved option).
- For sampled estimates, use independent train-only matchup seeds and balanced seats, with a documented fixed number of complete games per opponent per refresh. Do not use the learner's OOD results to estimate priorities.
- Update $q(t)$ only at configured episode/rollout boundaries. Sample one opponent per episode according to the current distribution; keep that opponent frozen for the entire episode.
- PPO optimizes the native return (expected payoff/chips), not win rate. No importance reweighting by sampled opponent probability. Log estimated rates, priorities and probabilities at every update.
- No league growth, historical-learner pool expansion, exploiters or self-play mixing; use the same frozen starting pool as the fixed-PPO controls. No K constraint; do not invent PFSP-TOP-K.
- Compare PFSP against the same fixed selection methods **using PPO for all controls**: PGDM, PB, Random, Weighted K-medoids, Nash-TOP-K, PE-Greedy, All and Nash under matching policy architecture, initialization seeds, optimizer settings, rollout/episode budget and environment. Use the existing PPO implementation/adapters where possible.
- Account for win-rate estimation interactions explicitly. Report PPO training interactions, PFSP estimation interactions, their sum, and wall-clock cost separately. Match the predeclared common training budget; also report total interaction cost. If an equal-total-interaction comparison is desired, implement as a separately configured analysis, not as a silently changed budget.
- Periodically evaluate only on declared train-only/validation data if required by the existing trainer. Freeze the final learner before independent ID/OOD scoring. No early stopping, checkpoint selection or hyperparameter tuning on final holdout.
- Start with Leduc (existing PPO adapter) in a small verification run. Matrix/other games may use the same interface where a validated PPO adapter exists.
- **Before production:** obtain approval for draw convention, update cadence, estimation budget, planned games, PPO training budget, random seeds and any variance-weighted variant. The smoke configuration can use explicit small values solely to verify the mechanics. No automatic full PFSP run.

## 5. Protocol C — iterative PSRO (separate experiment)

### 5.1 Nash-PSRO

**ID:** `Nash-PSRO`. Use the full growing populations throughout the meta-game solve. At iteration $t$ let $A_t,P_t$ be friendly and opponent policy populations, with payoff matrix $(G_t)_{ij}=g(a_i,\rho_j)$.

$$
(x_t,q_t)\in\operatorname{arg\,saddle}_{x\in\Delta(A_t),q\in\Delta(P_t)}x^TG_tq.
$$

$$
\begin{aligned}
a_{t+1}&\in\arg\max_{a\in\Pi}\sum_{\rho_j\in P_t}q_{t,j}g(a,\rho_j),\\
\rho_{t+1}&\in\arg\min_{\rho\in\Omega}\sum_{a_i\in A_t}x_{t,i}g(a_i,\rho),\\
A_{t+1}&=A_t\cup\{a_{t+1}\},\qquad P_{t+1}=P_t\cup\{\rho_{t+1}\}.
\end{aligned}
$$

- Initialize both methods using the same explicitly configured seed populations and uniform initial meta-strategies, then perform the same Nash-solve/response/expansion schedule. Candidate initial policy IDs, root seeds, iteration/BR budgets and convergence/duplicate criteria must be predefined; no selection based on holdout scores.
- Use the shared Nash LP solver for potentially rectangular $G_t$. Cache payoff cells using policy identities/hashes and evaluate missing entries only. Both response oracles see the same iteration-t populations, not an already expanded opponent population.
- First implement exact response oracles in the matrix game and Leduc using existing validated native payoff and role conventions. For opponent BR, maximize the negative friendly payoff; reuse correct role-aware evaluator/oracle rather than copying the friendly sign blindly.
- For Leduc, a row or column policy is a complete seat-aware policy representation, as supported by the existing two-seat implementation. Verify that adding a response and the resulting meta-payoff use the same seat averaging and role swap. Reuse exact response verification. If the current oracle cannot solve the required opposing meta-strategy, stop and report the necessary extension; do not approximate it silently.
- Keep complete frozen populations and selection records. Use exact content hashes (and explicit duplicate-tolerance rules, if configured) to avoid counting identical policies as new effective population members. Preserve provenance and log duplicate responses; recompute the post-expansion Nash mixture.
- Termination for smoke is a small predetermined iteration count (or the same explicitly configured verified zero-improvement/no-new-effective-policy rule). Production iteration budgets and stopping criteria need approval. If neither response adds a new effective policy and the run stops early, log the reason. Compare by oracle calls, iterations, distinct policy counts, and for PPO later, environment interactions.

### 5.2 PSRO+PGDM (proposed)

**ID:** `PSRO-PGDM`. Same Nash meta-solver, initialization, payoff/evaluation protocol and response oracle. At each iteration compress **the opponent Nash meta-strategy** $q_t$ before computing the friendly response.

Let $K_t=\min(K,|P_t|)$; set reference $p=q_t$, design matrix $G=G_t$ and candidate set $P=P_t$. Reuse the original PGDM-Greedy selector (with the actual Nash reference, including zeros):

$$
(F_t,\widetilde q_t):\quad
\min_{F\subseteq P_t,\ |F|=K_t,\ q\in\Delta(F)}
\left[\max_i(G_t(q_t-q))_i-\min_i(G_t(q_t-q))_i\right].
$$

The expression defines the selection criterion; the existing greedy procedure approximates its support optimization. Preserve probability weighting, candidate handling, LP/tie conventions and the $K_t=|P_t|$ reference-distribution shortcut.

$$
a_{t+1}\in\arg\max_{a\in\Pi}\sum_{\rho_j\in P_t}\widetilde q_{t,j}g(a,\rho_j).
$$

**Default one-sided compression:** The opponent response is trained against the original full friendly mixture $x_t$, as in Nash-PSRO. Use the newly computed friendly BR on the compressed $\widetilde q_t$ only. This is the primary implementation of the proposed variant.

Optional symmetric mode (not approved for production): compress $x_t$ over $A_t$ with reference $x_t$, matrix $-G_t^T$, and budget $\min(K,|A_t|)$; use this compressed distribution for opponent BR. Implement only behind an explicit experimental config/flag; never change the default silently.

- Keep the complete $A_t,P_t$ for the Nash solver. Do not remove unselected policies from the populations or solve a Nash equilibrium only on the compressed support.
- Record full and compressed weights, selected IDs, original meta-payoff, PGDM objective, support sizes, computation time, BR training objective, and true uncompressed-mixture performance of the resulting BR (training-game diagnostic).
- When K covers the entire population and other settings match, PGDM compression should reproduce the uncompressed reference; verify the no-compression limit against Nash-PSRO (allow equilibrium/BR ties with reproducible rules).
- Do not call this the original Global PSRO algorithm or imply guaranteed convergence/superiority of this variant.

### 5.3 Final outputs and evaluation

- Freeze the final **post-expansion** Nash mixture and final friendly BR separately for each method/run.
- Evaluate both on the same independent holdouts using native payoff. The mixture's expected payoff against $\rho$ is $\sum_i x_{T,i}g(a_i,\rho)$; the final BR payoff is $g(a_{last},\rho)$.
- Report them separately; do not compare one method's final mixture with another method's final BR as if they were the same output. For PSRO, report full finite-game duality gap on the current populations and, when a verified full-game BR oracle is available, true-game exploitability separately; do not label a finite restricted-game gap as a full-game certificate.
- Use predeclared common initial populations and holdout panels, oracle budget, number of iterations, and compression K. Compare fixed-pool and iterative protocols in separate tables/figures because they allocate different population-generation/response budgets.
- PPO-based approximate response oracles, Goofspiel extensions and production iteration budgets are optional follow-on work. Confirm settings before full runs.

## 6. Implementation and CLI deliverables

### 6.1 Structure

Create a shared tested finite-game solver module (suggested `selection/game_theoretic.py`) with:
- Nash LP solver returning both mixtures and verified bounds.
- Nash-TOP-K truncation consuming the cached Nash result.
- PE-Greedy with a validated fixed-support LP and support construction.
- Reuse repository solver/error and result primitives; do not fork existing PGDM/PB implementation.

Add dedicated experiment runners (names below are the **required new CLI contract**, not commands that already exist):
- `baseline-fixed` for fixed-pool native-payoff Exact BR and reports.
- `baseline-pfsp` for adaptive vs. matched fixed-opponent PPO.
- `baseline-psro` for iterative population expansion.
- `baselines-smoke` for a single verification command executing unit and tiny end-to-end tests for all implemented protocols. If a protocol is blocked, report which and exit nonzero rather than returning a false full pass.

Implement the following CLI surface, using existing `main.py` style and stage isolation:

```bash
# New commands to implement; not yet runnable until Codex finishes.
python main.py baseline-fixed freeze --game matrix --config configs/baselines-matrix-smoke.json --output results/baselines-matrix-smoke --workers 1
python main.py baseline-fixed evaluate --game matrix --config configs/baselines-matrix-smoke.json --output results/baselines-matrix-smoke --workers 1
python main.py baseline-fixed report --game matrix --config configs/baselines-matrix-smoke.json --output results/baselines-matrix-smoke --workers 1

python main.py baseline-fixed freeze --game leduc --config configs/baselines-leduc-smoke.json --output results/baselines-leduc-smoke --workers 1
python main.py baseline-fixed evaluate --game leduc --config configs/baselines-leduc-smoke.json --output results/baselines-leduc-smoke --workers 1
python main.py baseline-fixed report --game leduc --config configs/baselines-leduc-smoke.json --output results/baselines-leduc-smoke --workers 1

python main.py baseline-pfsp train --config configs/baselines-pfsp-smoke.json --output results/baselines-pfsp-smoke --workers 1
python main.py baseline-pfsp evaluate --config configs/baselines-pfsp-smoke.json --output results/baselines-pfsp-smoke --workers 1
python main.py baseline-pfsp report --config configs/baselines-pfsp-smoke.json --output results/baselines-pfsp-smoke --workers 1

python main.py baseline-psro train --game matrix --config configs/baselines-psro-matrix-smoke.json --output results/baselines-psro-matrix-smoke --workers 1
python main.py baseline-psro evaluate --game matrix --config configs/baselines-psro-matrix-smoke.json --output results/baselines-psro-matrix-smoke --workers 1
python main.py baseline-psro report --game matrix --config configs/baselines-psro-matrix-smoke.json --output results/baselines-psro-matrix-smoke --workers 1

python main.py baseline-psro train --game leduc --config configs/baselines-psro-leduc-smoke.json --output results/baselines-psro-leduc-smoke --workers 1
python main.py baseline-psro evaluate --game leduc --config configs/baselines-psro-leduc-smoke.json --output results/baselines-psro-leduc-smoke --workers 1
python main.py baseline-psro report --game leduc --config configs/baselines-psro-leduc-smoke.json --output results/baselines-psro-leduc-smoke --workers 1
```

The single requested verification command after implementation is:

```bash
python main.py baselines-smoke --output results/baselines-verification --workers 1
```

Use small synthetic/fresh train-only fixtures for smoke tests, so the verification command does not depend on accumulated historical results that may only be present on the researcher's machine. The output parameter must be a fresh directory for a new configuration. Support interrupted-run resumption for compatible configs with atomic checkpoints.

Provide separate full-study configs (or documented example configs) and exact execution commands in a new `BASELINES.md`. For A, match original full study instance/K/seed settings. For B and C, leave unapproved production parameters explicit and require approval before running; smoke values are not research settings. No full experiment is launched automatically.

### 6.2 Artifacts and reporting

For each run store machine-readable selection, policy, payoff and evaluation outputs consistent with existing layouts:

- Method ID, game, instance/pool and panel IDs, requested K, actual available pool size, selected IDs, effective positive support count, full weight vector, original reference, solver status, objective/history, Nash bounds or PE gap where applicable, selection seed and elapsed times (with cached/shared cost accounting).
- Training policy/checkpoint path and hash, training native objective and optimizer/BR diagnostics; separate frozen manifests from holdout results. For PSRO, also store each iteration's populations, full/selected mixture, payoff matrix and responses.
- Raw encounter payoffs (both seats and mean for Leduc), uniform test weight, frozen policy identity and evaluation seed. Preserve separation of ID and OOD.
- For PFSP and PPO controls: training curves with native expected payoff, environment interactions, full additional matchmaking-cost budget, sample/refresh counts, policy update budget and separate test metrics.
- Per-method/per-K summary.csv, runs/instances tables, paired_comparisons.csv, separate ID/OOD summary, audit.json, PNG/PDF performance and runtime plots. Update report method lists dynamically. Retain historical report paths unchanged.
- Include solver failures, interruption reasons, valid incumbent flags, missing comparisons and sample sizes. Do not replace failure with another selection method or silently omit methods. Report times for both successes and failures and distinguish exact LP status from greedy support optimality.
- Output configuration/source hashes, policy IDs, independent seeds and dependency versions; stable resumable artifacts must reject incompatible configurations or modified inputs. Do not bypass content checks solely to reuse old results.

### 6.3 Statistical comparison

- Primary metric: independent uniform holdout native expected payoff (matrix payoff / Leduc chips). Report ID and OOD separately and include full-pool reference lines All/Nash.
- Compare PGDM minus each comparator at every shared K, with paired instance/training-pool IDs. Use common successful paired cells; report dropped cells and failures. Also report absolute performance for every method, not only favorable comparisons.
- For fixed-pool matrix comparisons, average Random repetitions inside an instance first, then use independent instances as the statistical unit. For Leduc crossed study, average repetitions inside each pool × panel cell, then use the existing paired training-pool estimand conditional on the shared panels. Use existing sign-flip and bootstrap implementations where appropriate; report pointwise CIs, paired differences, effect sizes, raw and Holm-adjusted p-values, and sample counts. Crossed bootstrap resamples matching pool and panel indices together across methods.
- Predefine separate comparison families per game and evaluation split. For an expanded primary comparison, include all planned comparator/K tests in the family's Holm adjustment, and keep previous historical adjusted p-values unchanged in historical reports.
- Do not treat individual games, seats, OOD opponents, seeds nested within a pool, or repeated K values as independent training instances. No cherry-picking or significance-driven expansion of the evaluation plan.
- No assumption that PGDM must win. All is an upper reference for training on the full reference under Exact BR, not an upper bound on independent test performance. Nash/PE pursue game security rather than reference payoff-gap preservation.

## 7. Tests and acceptance criteria

Use existing unittest style (or repository test convention). Add targeted tests and rerun the complete existing suite. At minimum:

### A. Analytical selector tests

1. Matching pennies: both Nash mixtures = (0.5, 0.5), game value zero, verified primal/dual gap near zero; TOP-K with K=1 selects index 0 by tie, K=2 equals Nash.
2. Rectangular/negative-payoff game (e.g. [[-3,-1,-2],[-2,-1,-3]]): compare row/column LP bounds, allow negative game value, check that signs and simplex constraints are correct.
3. Dominated or zero-weight columns, tied/duplicate payoff columns, zero matrix, single-row/single-column cases: validate finite values, selected cardinality and positive support count without smoothing; reject invalid K, matrix dimensions and nonfinite data.
4. Nash-TOP-K: use a known nonuniform mixture including zeros and exact ties; verify retained mass, probability renormalization and stable ordering. K=N equals the input mixture exactly within tolerance.
5. PE-Greedy: enumerate each greedy candidate on a small game and independently recompute the fixed-support LP objective and completed-step choices. Verify nonincreasing complete objectives; full support gap near zero. A globally exhaustive K-subset solution can be a small test reference only, never a required equality with a greedy result.
6. Solver failures/timeouts/numerical cleanup: reject invalid primal or dual solution, record status and partial history, no silent uniform fallback or success claim; validate post-cleanup weights and objective.
7. Regression: fixed identical matrices, seeds, K and input hashes yield unchanged legacy PGDM/PB/Random/Weighted K-medoids/All outputs under the same solver environment. Verify K-medoids uses existing Chebyshev metric. Existing archive schema, old CLI defaults and tests still pass.

### B. Native-payoff and isolation tests

8. Matrix Exact BR: verify with direct native payoff calculations; distinguish probe-only optimization from full-game BR. Mixed training distribution is applied once.
9. Leduc Exact BR: run the existing training verifier and spot-check both seats and exact payoff coefficients against the existing OpenSpiel checks; no win-rate optimization and no native crash from the disabled two-seat diagnostic path.
10. Freeze before evaluation: changing only holdout seed/panel changes test evaluation but not the training distribution, trained policy hash or frozen manifest. Check that one common holdout panel is used across methods and all test weights equal 1/H.
11. Enforce full-pool references, actual K and dynamic method counts. Check every report against saved raw rows, paired matching and missing-run counts. Validate K=N limiting cases (All, Nash and PE have different objectives as specified).

### C. Adaptive and iterative tests

12. PFSP weights: known w values including 0, 1 and all 1; hard exponent 2, correct normalization and documented uniform fallback. Check correct update cadence, frozen opponent per episode, independent train-only estimates and unweighted sampled returns. Add an explicit draw-case test.
13. PSRO: reproduce a tiny known matrix-game example; verify payoff matrix growth, proper response signs, simultaneous iteration-t response construction, duplicate handling, and post-expansion Nash recomputation.
14. PSRO+PGDM: prove by test that the full populations remain intact, only the friendly BR uses compressed opponent weights in one-sided mode, and K covering the current population reproduces the uncompressed reference. Test optional symmetric mode separately if implemented.
15. Verify final mixture and final BR evaluations are distinct and correctly weighted. Ensure holdout data cannot affect training decisions in any protocol.

### D. End-to-end

16. Run the single verification command in Section 6 with one worker, and run the original unit test suite. Verify resuming the same smoke output creates no duplicate run records; incompatible config/output paths must fail cleanly.
17. Confirm raw output, summary tables and plot generation, and inspect stage manifests and audit results. Report exact tests/commands, pass/fail counts, any skipped tests and reasons, and source commit/branch.
18. Re-run a small worker-parallel smoke test only after serial verification. Reuse the existing native crash avoidance and keep default verification at one worker. If a native backend crashes, preserve logs and report the blocker; never mark it passed.

## 8. Codex completion report

Return:
1. List of files changed/added and a short explanation of each.
2. Which methods/protocols are implemented and their exact IDs.
3. Results of regression tests and the single smoke command; note any incomplete protocol or blocking dependency.
4. The **one verification command** and explicit production commands/configs for the researcher to run locally (do not run production jobs).
5. Confirmation that no historical results, old method definitions, or existing default CLI behavior were changed.
6. Unapproved settings remaining for PFSP and PSRO, solver/tie caveats, any deviation from this brief, and why.

## 9. Reference scope

- Existing method definitions and study protocols: current repository documentation and code listed in §2.
- `baseline_equations_v2.pdf`: notation, selection equations, adaptive and iterative protocols. The distance convention is corrected by the verified code in §2.1.
- Lanctot et al. (2017), *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning*, Algorithm 1.
- Tang et al. (2025), *Distributed Policy Space Response Oracles in Two-Player Zero-Sum Games*, Eq. 6 (Nash truncation module only).
- Zhang et al. (2026), *Global Policy-Space Response Oracles for Two-Player Zero-Sum Games*, Eqs. 2–3 and Algorithm 1 (PE fixed-pool adaptation only).
- Vinyals et al. (2019), *Grandmaster level in StarCraft II using multi-agent reinforcement learning*, Methods (PFSP function only).

The source references and adaptations are retained from the agreed baseline PDF; official source implementations have not been independently reverified here. Do not claim full reproductions or theoretical superiority. The new runner should document the actual implementation, verify all assumptions, and expose any discrepancy before launching production experiments.
