# Deep RL experiment extension — implementation specification

## 1. Scope and preservation

Extend the `revision/baselines` branch (reviewed base commit `6792bd50aa1303b1c29b6bbce452c6695ae25ba3`). Inspect the actual HEAD and working tree before editing; preserve subsequent user changes. Do not reset, overwrite historical results, or alter existing CLI defaults. Create a separate development branch if appropriate. Do not launch production experiments or push changes without approval.

Study layout:
- Exp. 1: Leduc Poker, fixed opponent population, native expected chip payoff, Exact BR (existing).
- Exp. 2: SlimeVolley, fixed opponent population, PPO.
- Exp. 3: MuJoCo Sumo Ants, fixed opponent population, PPO.
- Exp. 4: Leduc PSRO extension (existing separate protocol; do not modify in this task).
- Matrix game: existing supplementary experiments.

## 2. Environment adapters

First inspect upstream repositories, licenses, dependency versions, and actual environment APIs. Pin reproducible versions and document installation in an isolated environment. Do not silently substitute a different game for either environment. If Sumo Ants cannot run with a supported MuJoCo stack, report the blocker and proposed port before changing game dynamics. Keep optional dependencies lazy-loaded so existing Leduc commands remain functional.

Implement a common two-player adapter with reset(seed), simultaneous actions, per-player observations, legal action specification, step, native rewards, termination/truncation, role assignment and deterministic evaluation controls. SlimeVolley uses its native discrete/multi-binary action representation; Sumo Ants uses bounded continuous actions. Check actual upstream semantics rather than assuming action dimensions. Verify both players can be externally controlled, role swaps, terminal outcomes, timeout rules, and zero-sum native payoff. If native rewards are not zero-sum, stop and request approval for a payoff definition before using Nash/PE. Do not silently replace native returns with win probability, shaped rewards or reward differences. Record upstream version and any adapter changes.

## 3. Common notation and objectives

Let P={rho_1,...,rho_N} be the frozen training opponent population, A={a_1,...,a_M} the frozen probe population, G_ij=g(a_i,rho_j) the estimated expected native episodic payoff, and p_j=1/N the reference distribution. Use the same frozen policies as probes where valid, with explicit role handling. For asymmetric games use role-aware policies and a rectangular matrix as needed; do not impose antisymmetry without verification.

Each fixed selector returns F subset P, |F|=K, and q in Delta(F), represented as a full N-vector. Train one new friendly policy per pool/method/K/selection seed/learner seed by maximizing J_train(pi)=sum_j q_j g(pi,rho_j). Draw one opponent per episode using q, keep it fixed throughout the episode, and use native rewards exactly once. Never multiply sampled returns by q again. Do not optimize a separate BR per opponent. No opponent identity or privileged information in learner observations unless native and common to all methods.

## 4. Population generation and payoff estimation

Implement a shared PSRO-based training-population generator: initialize predefined seed policies; estimate the empirical payoff matrix; solve the existing Nash LP; train PPO responses to the full opposing mixture; freeze and append responses; estimate only missing payoff cells. For asymmetric roles construct both responses from the same iteration-t populations before inserting either. Use independent root seeds across populations, deterministic seed derivation, content hashes, duplicate diagnostics and a predeclared stopping/duplicate rule. Do not use PGDM or any competing selector to generate the shared population. Do not use holdout data for generation or hyperparameter tuning.

Estimate G with a predeclared number of episodes per matchup, balanced roles where applicable, common evaluation seed schedule, fixed inference convention and native returns. Store raw returns, means, standard errors, counts, seeds and policy hashes. Cache by policy hashes, role, environment version and evaluation settings. Reuse PSRO payoff cells only if these settings match. No artificial antisymmetrization unless justified by verified role symmetry. Use one identical G and p for all fixed selectors in each pool. Include pilot diagnostics for payoff estimation uncertainty and sensitivity to sample count.

## 5. Baselines

Reuse existing selection modules without changing their definitions or solver tolerances silently. Inspect actual method IDs and APIs; add a thin adapter rather than copying algorithms.

| Method | Required behavior |
|---|---|
| Random | Existing uniform subset and uniform weights; retain independent selection repeats |
| Weighted K-medoids | Existing Chebyshev payoff-column distance and cluster-mass weights |
| Problem-based | Existing greedy support optimization of max_i abs((G(p-q))_i) |
| PGDM | Existing greedy support optimization of max_i (G(p-q))_i - min_i (G(p-q))_i |
| Uniform-All | q=p; one full reference per pool and learner seed |
| Nash | q=minimax column mixture on G; full reference |
| Nash-TOP-K | Top K Nash weights, renormalized; existing tie rule |
| PE-Greedy | Greedy addition minimizing min_q max_i (Gq)_i over each candidate support |

Nash and PE are security-oriented baselines, not approximations of the uniform reference. PE-Greedy is a finite-probe adaptation, not full Global PSRO. Nash-TOP-K adapts the truncation module only. Record requested K and effective positive support separately. Preserve zero weights, failure diagnostics, tie conventions and solver status. Do not substitute another method on failure.

PFSP is a separate adaptive full-population PPO comparator, not a K-budgeted selector. Reuse the existing hard priority (1-w)^alpha with uniform fallback if all priorities vanish, strict wins and draw convention documented. For these environments estimate w using train-only matchup episodes with predeclared cadence, sample counts and seeds. No exact Leduc integration in simulation environments. Count matchmaking interactions and time separately and in total budget. Report equal learner-interaction comparisons and total-interaction costs; do not claim equal total compute when they differ. Variance weighting optional, not a production default. Do not invent a K-PFSP variant.

## 6. PPO training

Implement a shared PPO trainer or reuse a verified existing implementation. Use the same architecture, initialization distribution, observation preprocessing, optimizer, rollout size, discount, GAE, clipping, entropy coefficient, value loss, gradient clipping and learner interaction budget across methods within each environment. Use categorical/multi-binary distributions for native SlimeVolley actions and a correctly bounded continuous distribution for Sumo Ants; verify log probabilities match executed actions. Handle terminal and truncated trajectories correctly. Freeze opponents and their normalization statistics; disable opponent updates. No holdout-based early stopping or checkpoint selection. Freeze final policy at the predefined budget. Log native undiscounted return separately from the PPO discounted objective; explicitly document gamma and any mismatch with the stated expected episodic payoff objective. Prefer gamma=1 for finite episodic objective if stable; pilot alternatives require approval. No method-specific tuning or reward shaping. Use paired learner seeds across methods and separate population, selection, rollout and evaluation RNG streams.

## 7. Independent OOD evaluation

Generate independent opponent populations using distinct training procedures or policy families, not merely new seeds of the same PSRO generator. Proposed candidates: independent self-play, historical self-play, alternative compatible RL algorithms (e.g. DQN/A2C for discrete actions where supported, SAC/TD3 for continuous actions), and independently parameterized heuristic policies where feasible. Verify compatibility and meaningful diversity before finalizing; these are candidates, not approved production settings. Do not select families based on PGDM performance. No evaluated friendly policy may be used to generate its own test opponents. Freeze and hash panels; check training/test overlap and provenance. Report duplicates and use a predefined retry rule for stochastic generators. Distinct algorithms alone do not prove distribution shift; report training-only versus OOD payoff-profile diagnostics without tuning on test outcomes.

Use common panels and evaluation seeds across methods and K. Evaluate only frozen friendly policies, balanced roles, same number of episodes per opponent. J_OOD(pi)=1/H sum_j g(pi,rho_j^OOD), with each g estimated by equal-budget rollouts. No test-time adaptation, opponent selection, reweighting or retraining. Keep ID diagnostic optional and separate. Store per-episode native returns and win/draw/loss as secondary diagnostics only. Primary outcome is expected native payoff.

## 8. Pilot and production configuration

Create separate smoke, pilot and production-template configs for each environment. Smoke must be tiny and test mechanics, not performance. Suggested pilot starting point (not approved production): 2 independent pools, N=10, K={3,5}, 2 learner seeds, 2 Random selections, 10 payoff episodes per matchup and 10 evaluation episodes per opponent per role where applicable. Use short explicit PPO budgets suitable for measuring throughput; report whether learning occurs. Include every baseline in smoke/pilot or explicitly report blockers. Estimate production costs for N=40, K={5,10,20}, multiple independent pools and learner seeds, without committing to those values. Report environment steps/s, wall time, CPU/GPU memory, population generation, payoff estimation, training and evaluation costs separately. Production must require explicit approved configuration; no automatic launch. Pilot results are exploratory, not confirmatory; do not choose baselines or K based on favorable PGDM outcomes.

## 9. Statistics and artifacts

Reuse existing report conventions. Average episodes within opponent/role, opponents within panel, then learner and Random repetitions within training pool; use independent training pools as primary paired units. Compare PGDM with each fixed comparator at shared K, and full references at each K. PFSP full-pool comparisons separately labeled. Report all planned methods, failures, paired differences, pointwise confidence intervals, raw and Holm-adjusted p-values per environment and predeclared comparison family. Use paired sign-flip only under its assumptions; report insufficient sample size rather than treating episodes as independent pools. Crossed bootstrap only if panel sampling design supports it. No superiority claim from smoke/pilot.

Save resolved configs, source/dependency hashes, population manifests, checkpoints, payoff matrices and raw estimates, selection vectors and histories, PPO curves, frozen policy hashes, raw evaluation records, summary.csv, paired_comparisons.csv, audit.json and PNG/PDF plots. Separate training and evaluation stages; seal training before test scoring. Atomic checkpoints, resume without duplicate records, reject incompatible configs and changed inputs. Record failures without silently dropping them.

## 10. CLI contract (to implement, not existing commands)

Add `deep-rl` with stages `pools`, `payoff`, `select`, `train`, `ood`, `evaluate`, `report` and game choices `slimevolley`, `sumo-ants`. Add `deep-rl-smoke` to run both environments and targeted tests, returning nonzero on any blocked or failed required stage. Example pilot commands after implementation:

```bash
for game in slimevolley sumo-ants; do
  for stage in pools payoff select train ood evaluate report; do
    python main.py deep-rl "$stage" --game "$game" \
      --config "configs/deep-rl-$game-pilot.json" \
      --output "results/deep-rl-$game-pilot" --workers 1 || exit 1
  done
done
```

Single verification command to implement:

```bash
python main.py deep-rl-smoke --output results/deep-rl-verification --workers 1
```

Use fresh output directories for new configs. Document exact dependency setup and commands in DEEP_RL.md. Parallel execution only after serial verification; avoid unsafe native simulator multiprocessing and GPU oversubscription.

## 11. Acceptance tests

- Environment reset/step, external control of both players, native reward, action bounds, terminal/truncated semantics, role swap and seed reproducibility.
- Frozen opponent weights and preprocessing unchanged during training; one opponent sampled per episode; empirical sampling frequencies match q; no double weighting of rewards.
- Known synthetic payoff matrix reproduces existing selectors and K=N limits; identical matrix and population hashes across methods; correct Nash and PE signs.
- PPO discrete and continuous action log-probability consistency, finite losses, terminal bootstrapping, fixed learner budget and checkpoint reload.
- PSRO simultaneous response construction, cached payoff cells, duplicate handling and deterministic seed schedule.
- OOD provenance, uniform evaluation weights, common panels, no overlap and no test-driven training; changing test seeds cannot change frozen training hashes.
- PFSP known win/draw cases, refresh cadence, frozen opponent per episode, separate estimation cost accounting.
- Report recomputation from raw records, pairing unit and failure accounting; resume and incompatible-config rejection.
- Run existing unit suite and baseline smoke regression. Run new serial smoke for both environments; report actual pass/fail/skipped counts. Never claim a test passed without running it.

## 12. Completion report

Return actual branch/commit, changed files, environment upstream versions and compatibility findings, implemented method IDs, tests and logs, known deviations/blockers, pilot commands and one verification command. State which production parameters still require approval. Confirm historical results and old default behavior are unchanged. Do not claim full reproduction of DPSRO, Global PSRO or AlphaStar. Do not launch production or change the research objective without explicit approval.
