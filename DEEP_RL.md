# Fixed-population PPO studies

Experiments 2 and 3 add SlimeVolley and OpenAI Sumo Ants. Experiment 1 (fixed Leduc), experiment 4 (Leduc PSRO) and supplementary matrix studies retain their own commands, objectives and artifacts. The new commands run headless on CPU with one worker from the repository root. They use Unix file locking. No native simulator is imported by the historical commands.

## Setup and compatibility

The tested host was Apple Silicon, Python 3.10.21. The following reproduces the optional overlay on the existing project environment with NumPy 2.2.6, Torch 2.14.1, SciPy 1.15.3, Matplotlib 3.10.9 and OpenSpiel 1.6.11. Install into a new virtual environment once. The overlay inherits the base packages and keeps simulator packages local. A clean independent venv can instead install these five base pins before the optional requirements.

```bash
/opt/miniconda3/envs/opponent-selection/bin/python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-deep-rl.txt
python -m pip check
asset=world_body_arena.ant_body.ant_body.xml
mkdir -p "$VIRTUAL_ENV/share/deep-rl"
curl -fL "https://raw.githubusercontent.com/openai/multiagent-competition/b2e081a192429913b7d21a89525901d59c85e7f3/gym-compete/gym_compete/new_envs/assets/$asset" -o "$VIRTUAL_ENV/share/deep-rl/$asset"
```

* [SlimeVolley 0.1.0](https://github.com/hardmaru/slimevolleygym/tree/8ac22434fc5a587a3395311f7854aeda17d10303) is Apache-2.0. The upstream requirements targeted older Gym. Gym 0.26.2 prints a maintenance and NumPy 2 warning. The pinned simulator works here through its direct legacy API, bypassing Gym wrappers. The adapter verifies the source hash. Each player receives 12 features and three independent binary actions. Both are externally controlled. Role 0 is right. The native payoff sums signed points, with a life lost per point, no survival bonus, five lives and a 3,000-step horizon.
* [OpenAI multiagent-competition](https://github.com/openai/multiagent-competition/tree/b2e081a192429913b7d21a89525901d59c85e7f3) is archived. I found no explicit repository license at this revision. Obtain the scene directly and confirm usage rights before redistribution. The original Gym 0.9.1 and mujoco-py 0.5.7 stack targeted MuJoCo 1.31. The legacy import failed at Gym Monitor. MuJoCo 3.3.7 (Apache-2.0 bindings) rejected the hexadecimal contact mask. The headless port reads the original XML with SHA-256 `55b3dfa271467805b4dc55471318f7a03c354377c4aa6ab890018a25ceea6cf3` and expresses 0xffffffff as signed -1 in memory, preserving all bits.
* The port follows [sumo-ants-v0 registration](https://github.com/openai/multiagent-competition/blob/b2e081a192429913b7d21a89525901d59c85e7f3/gym-compete/gym_compete/__init__.py) and [environment rules](https://github.com/openai/multiagent-competition/blob/b2e081a192429913b7d21a89525901d59c85e7f3/gym-compete/gym_compete/new_envs/sumo.py). Role 0 is agent 0. Each ant receives 137 features including remaining time, with eight controls in [-1,1]. The scene advances five 0.003 s substeps. Radius is uniform from 2.5 to 4.5 with original placement bounds and state noise. Seeded streams replace legacy global randomness. Reset and contact forces use the current bindings. No legacy numerical trajectory equivalence has been demonstrated. Invalid observations abort the run.

**Approved Sumo payoff change.** Original movement rewards and shared timeout penalties violate zero sum. The only experimental reward is terminal. A lone torso at or below arena height + 0.3 or a lone center outside the radius loses −1, and the other ant receives +1 even without prior contact. Both failing on one step counts as a draw, including one fall and one exit. A failure takes precedence on the final step. Pure timeout at step 500, simultaneous failure and all nonterminal steps pay zero. Movement, control, contact and survival terms and the shared penalty are excluded. This single adapter supplies PSRO, matrix returns, selection inputs, PPO, PFSP matches, panel training, diagnostics and OOD scoring. Neither game uses win probability for optimization.

## Verification and manual pilot

Activate the overlay in each shell. The first two commands exercise existing regression coverage. The third is the single targeted verification entry point and fails on skipped tests, blocked simulators or failed stages.

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python main.py baselines-smoke --output results/deep-rl-baseline-regression --workers 1
python main.py deep-rl-smoke --output results/deep-rl-verification --workers 1
```

Run the exploratory pilots manually only when desired.

```bash
for game in slimevolley sumo-ants; do
  for stage in pools payoff select train ood evaluate report; do
    python main.py deep-rl "$stage" --game "$game" \
      --config "configs/deep-rl-$game-pilot.json" \
      --output "results/deep-rl-$game-pilot" --workers 1 || exit 1
  done
done
```

Rerun the same loop to verify and resume. Use a fresh root for changed settings, inputs, dependencies or source. Atomic checkpoints cover a pool, payoff table, selection batch, learner, panel, evaluation run or report. Interrupted units restart from their seed. Each stage verifies prior seals. Training is sealed before OOD generation and scoring. See metadata.json for configuration, training-only fingerprint, code hashes, Git revision, dependency RECORD hashes and simulator identity. Failures appear in failure-STAGE.json or selection records. A failed selector has no replacement and incomplete pool averages are excluded with counts.

## Protocol and artifacts

1. `pools` starts with two seeded random actors. Iterations solve the existing empirical Nash LP and train two fresh PPO responses against column q and row x using the same parents before insertion. All policies can play both roles. They maximize their own return. Abort on a repeated policy hash and stop at the declared size. The manifest stores initialization, Nash diagnostics, response traces and actor hashes.
2. `payoff` completes ordered cells under uniform p, with shared seeds and both seats. Each pair uses the same simulator seed and physical-seat action streams. No reverse cell is imputed. Cache identity includes actors, environment, roles, seeds, episode budget and inference choice. Raw CSV, game.npz and cells.csv retain returns, G, p, counts, standard errors across independent seat-pair means, and sensitivity to the first floor(n/2) pairs. One pair cannot estimate uncertainty.
3. `select` calls the existing registry and solver with tolerance 1e-9. IDs are Random, K-medoids-cluster-mass, Problem-based-Greedy, PGDM-Greedy, Uniform-All (existing All), Nash, Nash-TOP-K and PE-Greedy. The registry preserves tie rules, zero weights, histories, failures, requested K and positive support. Nash and finite-probe PE target security. Full references are trained once per learner seed and pool.
4. `train` uses paired initializations, separate episode, sampling, optimization and action streams, alternating seats and final checkpoints only. Sample one frozen opponent from q at reset, including across rollout boundaries. Each reward enters once. Two tanh hidden layers feed Bernoulli or tanh-normal actors and a critic. Continuous density includes the transform Jacobian with a 1e-6 numerical endpoint guard. Only Sumo time is scaled by 1/500. Gamma is 1. GAE bootstraps continuing rollout cuts. Game time limits end the finite payoff horizon with zero continuation. Episode totals and rollout sums include partial trajectories marked in policy.json. Curves record discounted and undiscounted sums, loss and q.
5. PFSP-Hard-Full starts uniform. At each configured refresh a separate simulator estimates strict positive-return wins against every training actor. Draws are nonwins. Priorities are (1−w)^alpha, with uniform fallback. Changes affect new episodes only. The pilot uses two matches per seat every two rollouts. Learner budgets are equal. Matchmaking adds interactions and time.
6. `ood` combines independent PPO self-play against a snapshot fixed at each episode start with seeded ball trackers or ant feedback controllers. Parameter intervals in the configs govern ball prediction, deadband and jump range or ankle target, gain, damping and drive. Each duplicated training or panel hash triggers at most two seeded retries. Friendly overlap aborts scoring. No friendly policy drives generation.
7. `evaluate` scores frozen policies with shared panel seeds and identical episodes per seat. Inference samples frozen policies by default. Deterministic mode uses thresholded logits or squashed means. Payoff is primary. Outcome counts are secondary. Training actors independently probe the panels for nearest Chebyshev payoff-profile distances.
8. `report/tables` includes raw-checked runs, curves, instances, summary.csv, paired_comparisons.csv, payoff_uncertainty.csv, ood_profiles.csv, costs.csv, audit.json and PNG/PDF plots. Equal averages proceed through roles and episodes, opponents, panels, learner and Random repeats within a pool, then independent pools. Differences are PGDM minus comparator. Full references are reused at each K. Inference is conditional on the frozen panels. Two-sided sign flips require independent pool differences symmetric under the null. The minimum is six matched pools. The configs use exact signs through 16 pools and otherwise 200,000 seeded draws. Pointwise 95% percentile intervals use 20,000 paired pool bootstrap draws. Holm families are fixed and adaptive separately per game over all K. Missing tests count conservatively. Smoke and pilot have insufficient pools for inference.

## Smoke evidence and planning estimates

One pool per game, N=4, K=2, one learner seed, two Random repeats, 768 learner steps per run, one seat pair per matchup and two OOD policies exercise the pipeline. All ten learners per game changed parameters and encountered nonzero episode returns. SlimeVolley completed one episode per learner and Sumo completed two. **Improved payoff remains unverified.** A short PSRO or self-play budget may end before a terminal signal. In the pilot inspect completed early and late returns, uncertainty, and panel diversity before considering production.

| Smoke stage | SlimeVolley seconds | Steps/s | Sumo seconds | Steps/s |
|---|---:|---:|---:|---:|
| Pool including initial cells | 0.265 | 18,910 | 0.390 | 2,813 |
| Remaining cells | 0.551 | 25,328 | 0.499 | 3,449 |
| Selection | 0.008 | — | 0.008 | — |
| Learners including PFSP | 1.316 | 13,826 | 4.459 | 3,266 |
| OOD generation | 0.033 | 7,655 | 0.095 | 2,685 |
| Evaluation including profiles | 1.724 | 21,614 | 4.297 | 3,170 |

Process peak RSS reached 372.5 and 397.6 MiB respectively, with zero GPU allocation. These are serial unit times excluding CLI startup. PFSP used an additional 10,514 and 6,881 steps respectively. Both Sumo smoke profiles were zero with one pair. A separate diagnostic using only the same four training probes and frozen panel, eight fresh pairs per matchup and root seed derived from [37211,0], found between-panel-member maximum differences of 1.6875 for SlimeVolley and 0.375 for Sumo. This limited check cannot establish robust distribution shift.

The pilot uses two pools of ten, K in {3,5}, two learner seeds, two Random repeats, 4,096 steps per PSRO response and self-play policy, 8,192 steps per learner, five payoff pairs and ten evaluation pairs per opponent in two panels of four.

For planning only, replacing N by 40 and K by {5,10,20} at those pilot budgets gives 96 learners, 786,432 learner steps, 311,296 PSRO steps, 16,384 self-play steps, 32,000 matrix episodes across pool and payoff stages, 1,920 PFSP episodes, 15,360 OOD scoring episodes and 6,400 profile episodes per game. Scaling measured per-learner step cost, matrix episode lengths and rates, PFSP seconds per match and evaluation seconds per episode gives roughly 26 minutes for SlimeVolley and 49 minutes for Sumo, excluding selection, startup and reporting. These are rough projections. Longer episodes, larger networks and additional PPO epochs could raise costs substantially. Confirm with pilot throughput.

Production templates are disabled and incomplete. Approval is still needed for pool count and size, K, seeds and repetitions, PPO settings and duration, PSRO initialization and budgets, payoff precision, PFSP cadence, OOD families and sizes, evaluation settings, inference assumptions and compute budget. Do not choose design settings from favorable method comparisons.

## PPO budget calibration

Use the existing v2 simulator environment. The commands below write to separate game and mode directories. Each invocation runs one game.

```sh
.venv/bin/python -W error::RuntimeWarning main.py deep-rl-calibration smoke --game slimevolley
.venv/bin/python -W error::RuntimeWarning main.py deep-rl-calibration smoke --game sumo-ants
```

The manual calibration commands are

```sh
.venv/bin/python -W error::RuntimeWarning main.py deep-rl-calibration full --game slimevolley
.venv/bin/python -W error::RuntimeWarning main.py deep-rl-calibration full --game sumo-ants
```

The full design in `configs/deep-rl-calibration.json` inherits the game's v2 pilot PPO parameters, native objective and action sampling. Each of two independent pools starts with two actors. Four paired PSRO expansions add eight trained actors. Each response trains on its fixed parent mixture, recording snapshots after the updates at 32,768, 131,072, 524,288 and 1,048,576 steps. Only the last snapshot enters the next expansion. The PSRO curve tracks individual responses along this expansion path. It does not estimate the downstream effect of rebuilding the entire population separately at each budget.

Uniform-All uses the resulting ten opponents and learner seeds 101, 307 and 509 per pool. Checkpointing never resets the optimizer, environment, random streams or unfinished episodes. Each game costs 22 training trajectories of 1,048,576 steps plus 8 validation-generation trajectories of 32,768 steps, totaling 23,330,816 PPO interactions before empirical games and validation.

One separate fixed ten-actor PSRO validation pool uses seed 57201. Each snapshot faces each validation opponent with ten paired game seeds in both roles. Equal-weight means are computed within each run, then within each training pool, then across pools. The two-pool spread is descriptive. The final OOD populations are neither loaded nor generated. Choose the budgets before using the final test. Smoke uses four actors per pool, 32/64/96/128 steps and one pair per opponent. An empty training mean indicates no completed episode at that checkpoint.

Inspect `results/deep-rl-calibration/<game>/<mode>/report/` for summary.csv, per_pool.csv, checkpoints.csv, training_curves.csv and learning_curves.png/pdf. The runs directory holds frozen inference snapshots and rollout logs. The evaluation directory holds per-episode observations. Rerunning the same command verifies completed units and skips them. A partially trained trajectory restarts from its seed. Snapshots are for evaluation and do not contain optimizer or simulator state. If the source, dependencies or design changes, pass a fresh directory via `--output`.

## Calibrated v2 production

The two new production-v2 configs keep the original templates and pilot results intact. From the repository root, preflight both simulator environments without starting any training with `.venv/bin/python run_deep_rl_production.py`. To approve the production configs for this invocation and run SlimeVolley followed by Sumo Ants, use

```sh
nohup .venv/bin/python -u run_deep_rl_production.py --approve-production >> deep-rl-production-v2.log 2>&1 < /dev/null &
```

The launcher stops on a nonzero stage exit. Repeat the command to verify and resume compatible results. Logs append. Each game's effective approved configuration is saved in its own metadata.json. Reports go to `results/deep-rl-<game>-production-v2/report/tables/`.

Each game uses ten fresh pools of 40 policies, K = 5, 10, 20, two paired Random draws and learner seeds 101, 307, 509. Nine fixed methods and adaptive PFSP are included. Production excludes Nash, Nash-TOP-K and PE-Greedy from selection and reporting. PSRO still solves Nash internally. This plans 960 final learners per game. Each PSRO response trains for 1,048,576 steps. Each final learner and BR-Div singleton trains for 131,072 steps in SlimeVolley and 1,048,576 in Sumo Ants. PFSP refresh episodes and singleton preparation remain separate costs. Both games retain the pilot OOD protocol, including 4,096-step self-play test opponents, with fresh panel and evaluation seeds. The existing v2 comparison families and matched-pool inference apply. Ten pools allow finer exact sign-flip resolution than the six-pool minimum. This is not a power guarantee.
