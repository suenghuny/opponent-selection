# Revision: Separate opponent selection from policy optimization

## 1. Purpose
Separate offline opponent-distribution construction from downstream policy optimization. PGDM is an opponent-selection method, not a policy-learning objective. Preserve existing experiments and results as the expected-payoff baseline. Do not silently overwrite them.

## 2. Common experimental pipeline
Let q be the full target opponent distribution, A the existing probe-by-opponent payoff matrix, and p the reduced distribution with at most K nonzero entries.

1. Offline selection: construct p using the existing Random, K-medoids, Problem-based and PGDM algorithms and the existing A. All uses p=q. Preserve the original weighting rules and selection seeds.
2. Freeze p. Do not add ranking distortion or probe-ranking losses to the downstream fitness or reward.
3. Optimize the learner's native task objective J_p(pi) = sum_i p_i E[u(pi,rho_i)]. For sampled learning, sample one opponent per episode from p. For exact GP evaluation or exact BR, compute the equivalent weighted expectation directly.
4. Evaluate the resulting policy against q, using the same native task objective. Never select the final champion using target evaluation.

Selection utility and downstream utility must be explicitly named and stored separately. If they differ, the PGDM ranking bound applies only to the selection utility; downstream performance is an empirical transfer test, not a certified ranking-preservation claim.

## 3. Exp1: Matrix games
Keep the existing game matrices B, opponent pools, A, selection algorithms and distributions. Audit the current downstream best-response objective and retain the existing expected-payoff experiment as a control.

Add a separate win-rate experiment. For a realized pure-action pair (a,b), define W[a,b] = 1 if B[a,b] > 0, otherwise 0 (ties count as non-wins). For mixed learner x and opponent y, the win probability is x^T W y. Do not use 1{x^T B y > 0}: this is not the probability of winning a realized action pair.

Given the opponent policy matrix P and reduced distribution p, the exact win-rate BR chooses a pure action maximizing W P p. Evaluate its target win rate using W P q. The full-pool BR uses q. Retain deterministic tie breaking; report tie sensitivity if relevant. Do not assume W is skew-symmetric or zero-sum.

Reuse existing N, K, families and seeds. Use existing selections for the primary experiment; validate pool and selection hashes. Report target win rate for every method and K. The existing expected-payoff experiment remains valid for its original objective.

## 4. Exp2: Leduc Poker
Reuse the original opponent pools, payoff-based selection matrices and selected distributions. Preserve GP architecture, features, population size, generations, seeds and legal-action handling. The primary downstream objective is probability of positive terminal chip return, not expected chip return.

For each terminal history z and player r, define u_r(z)=1{returns(z)[r]>0}. A draw and a loss both receive zero. Average the two seat-specific win probabilities with equal weights. GP fitness is the exact weighted win probability against p; the final champion is chosen by training fitness only. Report target win rate against q for both soft and hard execution, with soft as the primary mode.

In games/leduc.py, preserve the original chip-payoff evaluator and add separate terminal win coefficients for each seat. Existing coefficients use reward for seat 0 and -reward for seat 1; this sign shortcut is invalid for win probabilities. Use chance-weighted terminal indicators independently for each seat. Keep sequence realization and legal action constraints unchanged.

Implement exact win-rate BR using the same backward induction with win coefficients. Validate against an independent game-tree traversal or an OpenSpiel game wrapper that actually exposes win-indicator utilities; the original chip-payoff TabularBestResponse is not a valid reference for this objective. Check both seats, mixtures, deterministic tie breaking and target evaluation. Do not report a chip-optimal BR as a win-optimal BR.

Run exact BR first, then GP, using K=3,5,10,15,20,25,30,35 and All=40, existing pools and matched seeds. Reuse saved distributions rather than rerunning selection for the primary experiment. Where a saved selection is unavailable, reproduce it from its original config and verify its identity.

## 5. Optional objective-aligned control
After the primary experiments, add a separate control that constructs the selection matrix using the native win-rate utility (Exp1: P^T W P; Exp2: exact seat-averaged win probabilities). Recompute all payoff-dependent selection methods consistently. Compare this control with the original payoff-based selection followed by win-rate training. This is not required to change the primary pipeline and must not replace its results.

## 6. Reporting and verification
Use target win rate as the primary metric for the new win-rate experiments. Plot win rate versus K for all methods and the All baseline. Report per-pool results and paired differences using matched pools/seeds, with uncertainty and the limited number of independent pools clearly stated. Do not substitute chip payoff or regret to claim a win-rate advantage. Preserve existing chip-payoff results separately.

Add explicit selection_objective and training_objective metadata, source pool/selection hashes, objective-aware cache keys and separate output directories. Verify probabilities are in [0,1], win/draw/loss sum to one, exact and independently computed utilities agree, and original chip-payoff tests still pass. Test a matrix example where expected payoff and win probability rank policies differently.

Before implementation, inspect current repository interfaces and saved artifacts. Do not assume new CLI flags already exist. Provide the actual implemented commands, changed files, tests and any limitations in the implementation report. Do not run expensive full GP experiments until exact BR and evaluator tests pass.
