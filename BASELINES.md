# Additional opponent-selection baselines

These commands opt into three separate experiments. Run from the repository root in the existing OpenSpiel, SciPy, NumPy, Matplotlib and PyTorch environment. Keep the original archives read-only. The new CLIs do not register new methods with historical experiments.

## Verification

```sh
python main.py baselines-smoke --output results/baselines-verification --workers 1
```

This runs the baseline unit tests and five tiny end-to-end studies, including both games for fixed selection and PSRO. It builds fresh opponents without reading historical research results. Read `verification.json` and each study's `report/audit.json`. A failed solver, test, protocol or audit prevents a full pass. Run the complete repository suite separately with `python -m unittest discover -s tests -v`. After the serial check, use a different output for a two-worker run. Smoke performance is for testing only.

A new study needs a fresh output. Repeat the same command to resume. One writer holds a lock per study. Each complete instance, generated panel part and report has an atomic directory checkpoint with file digests. Training has to finish across all instances before scoring. An interrupted instance restarts at the beginning of that instance. Configuration, software, study source and input hash differences stop reuse. Completed outputs are verified before reuse. Keep error logs from native backends, which can terminate before Python can record an interruption.

## A · Fixed selection and native Exact BR

The two full configurations are pinned to the existing research archives by metadata digest. They require the same source data paths, policy indices and seeds. In particular, keep the original Exp1 raw checkpoint directories referenced in the matrix snapshot. The runner refuses mismatches. It imports the five historical control selections and their Exact BR policies, verifies training values, computes the new selections, and scores the matched set together. The existing study remains untouched.

- Matrix uses `configs/exp1-pilot.json`, 90 instances, 35 candidates and K = 1, 3, 5, 7, 10, 35. The selection game is A. The response uses the original action payoffs against P and the smallest action within the original payoff tolerance. The primary test here is the matched finite ID holdout from `results/matrix-generalization/evaluation/primary`. The separate analytic population experiment remains unchanged.
- Leduc uses the sealed `results/leduc-large` design and `configs/leduc-large.json`, 30 pools of 40, 10 OOD panels of 120 and each pool's 40 ID opponents. K = 3, 5, 10, 15, 20, 25, 30, 35. Both designs retain ten Random selections per K and instance. Leduc BR uses backward induction on the selected realization mixture and OpenSpiel verification. Each held-out score averages both seats' exact chip payoffs. The unsafe optional mean-BR diagnostic is absent.

After review, run each block in order. No generation or optimization of historical controls is needed.

```sh
python main.py baseline-fixed freeze --game matrix --config configs/baselines-matrix-full.json --output results/baselines-matrix-full --workers 1
python main.py baseline-fixed evaluate --game matrix --config configs/baselines-matrix-full.json --output results/baselines-matrix-full --workers 1
python main.py baseline-fixed report --game matrix --config configs/baselines-matrix-full.json --output results/baselines-matrix-full --workers 1

python main.py baseline-fixed freeze --game leduc --config configs/baselines-leduc-full.json --output results/baselines-leduc-full --workers 1
python main.py baseline-fixed evaluate --game leduc --config configs/baselines-leduc-full.json --output results/baselines-leduc-full --workers 1
python main.py baseline-fixed report --game leduc --config configs/baselines-leduc-full.json --output results/baselines-leduc-full --workers 1
```

For small standalone runs substitute `smoke` for `full` in both paths. Smoke matrices use the Exp1 smoke generator. The short Leduc fixtures use the original training and ID generators with shortened MCCFR stages, and the six-family smoke OOD settings. These settings do not estimate production performance.

### Methods and costs

The previous controls retain their IDs and probability rules. In particular `K-medoids-cluster-mass` uses the existing Chebyshev payoff-column distance, nearest-center assignments and cluster mass. `All` and `Nash` each run once per pool with all N IDs. Their K field is empty. A full reference is not an upper bound on holdout results.

- `Nash` solves both finite-game security LPs with unrestricted values, HiGHS and the original solver tolerance. The row LP is the column LP on the negative transpose. Both recovered objectives and the recomputed duality gap must agree within tolerance. Solver-dependent alternative optima can change the selected mixture. No smoothing is applied.
- `Nash-TOP-K` orders by descending weight then original ID, keeps exactly K slots and renormalizes retained mass. At K=N the original Nash mixture is returned. This adapts truncation only.
- `PE-Greedy` independently builds each K support, minimizing the fixed-support maximum row payoff. The recorded PE is half the difference from the full row security bound. Singleton scores are direct maxima. Each subsequent candidate gets a new LP. Ties within solver tolerance use the lowest original ID. Fixed-support LPs have optimality checks. There is no global greedy guarantee or full Global PSRO reproduction.

One shared Nash solve per instance is charged to Nash. TOP-K and PE timings are incremental. Archived control selection times come from the original runs. Reused policies have zero additional training time and a separate verification cost, so runtime plots mix historical selection costs and incremental training costs. Failures include diagnostics and elapsed time. A failed candidate invalidates the greedy step. The preceding completed iterate is diagnostic only.

## B · PFSP and matched PPO

```sh
for stage in train evaluate report; do
  python main.py baseline-pfsp "$stage" --config configs/baselines-pfsp-smoke.json --output results/baselines-pfsp-smoke --workers 1 || break
done
```

`PFSP-Hard-Full` starts uniformly. Between configured rollouts it computes strict positive-return probabilities against the training pool using exact two-seat integration. Draws count as non-wins. The hard priority is (1 − w)^α with a uniform fallback for all-zero priorities. The separately named `PFSP-Variance-Full` uses w(1 − w) only when explicitly requested. PFSP has no support budget. Full-pool support at initialization and the actual time-varying probabilities are recorded separately.

Each control uses the same PPO network, seed schedule, balanced seats, update settings and episode budget. One opponent is drawn per episode and remains fixed throughout. PPO receives terminal chips once. Exact matchmaking uses zero simulated transitions. The recorded matchup count, estimation seconds, rollout transitions and wall time expose its extra cost. Training seconds include estimation. The final policy alone goes to the independent holdouts. This implements prioritization without league expansion.

## C · Exact iterative expansion

```sh
for game in matrix leduc; do
  for stage in train evaluate report; do
    python main.py baseline-psro "$stage" --game "$game" --config "configs/baselines-psro-$game-smoke.json" --output "results/baselines-psro-$game-smoke" --workers 1 || exit 1
  done
done
```

`Nash-PSRO` and `PSRO-PGDM` initialize from the same explicitly ordered candidate IDs and uniform initial strategies. Solves and oracles are deterministic given those inputs. The recorded root seed labels the run, while candidate generation follows the design seeds. Exact policy hashes identify duplicates. Each iteration solves the whole current matrix and constructs both responses before inserting either. The matrix column oracle uses the negative transpose. For Leduc the opposite seat-aware response already reverses the two-seat mean payoff. Both response signs are checked against payoff cells.

The default compression uses the original PGDM with q from the full Nash solve for the friendly response only. The opposing oracle sees x. Setting `symmetric` to true also compresses x on −Gᵀ for an experimental comparison. Complete populations remain available to the next Nash solve. Each iteration stores the ordered member hashes and both response hashes. The final NPZ stores all corresponding policy contents. A no-growth iteration stops both variants under the same rule. Payoff cells and identical Nash solves are cached within the instance, so runtimes depend on cache order. Compare expansion and verification oracle counts as well.

The final post-expansion Nash row mixture and last generated friendly BR have separate rows and figures. A mixed Leduc policy is converted using own realization reaches and checked against the weighted sum of individual holdout values. Two extra diagnostic oracles measure the full-game gap at the final mixture without expanding the population. Half that gap is reported as two-sided exploitability. The restricted-game LP gap has a separate field.

## Production approval for B and C

Only A has configured production settings. Before B, agree on game, draws, priority variant and exponent, exact versus sampled estimation, cadence, rollout budget, architecture, optimizer and seeds. Only exact Leduc estimation and strict wins are implemented. Before C, agree on games, initial IDs, oracle and iteration budgets, duplicate and stopping rules, seeds, compression budgets and any symmetric variant. Approximate response oracles and Goofspiel are outside this implementation.

After approval, create `configs/baselines-pfsp-approved.json` and `configs/baselines-psro-{matrix,leduc}-approved.json` from the corresponding A full config, keeping the game, design and archive hashes. Change protocol to `baseline-pfsp` or `baseline-psro`, set `production_approved` to true, and add an explicitly reviewed `pfsp` or `psro` object with the keys shown in the corresponding smoke file. Do not use smoke budgets as study settings. The following commands are templates for those future files.

```sh
for stage in train evaluate report; do
  python main.py baseline-pfsp "$stage" --config configs/baselines-pfsp-approved.json --output results/baselines-pfsp-full --workers 1 || break
done
for game in matrix leduc; do
  for stage in train evaluate report; do
    python main.py baseline-psro "$stage" --game "$game" --config "configs/baselines-psro-$game-approved.json" --output "results/baselines-psro-$game-full" --workers 1 || exit 1
  done
done
```

## Results and inference

`metadata.json` contains resolved settings, input identities, source hashes, revision and library versions. `frozen/<instance>/manifest.json` joins the selection history to policy indices and hashes in `policies.npz`. The evaluation directory holds compressed encounters and checked panel means. `report/` contains runs, evaluations, instances, summaries by split, paired comparisons, a raw-data audit and PNG/PDF figures. PPO curves and priority refreshes have separate CSVs. The run index in encounters is the policy index within the frozen instance.

Compute uniform opponent means, then average repeats within each instance × panel and give each panel equal weight. If a planned repeat fails, the affected instance-method cell is excluded from paired performance and retained in failure and timing counts. Comparisons use common successful instances only. PGDM minus each comparator is positive when PGDM does better. PSRO compares compressed minus uncompressed within output type. Each protocol, game and split has its own Holm family. Missing contrasts count conservatively in the adjustment. With fewer than two matched instances inferential fields are unavailable.

The pairing unit is a matrix instance or a Leduc training pool. The reused sign-flip procedure assumes independent sign-symmetric paired differences under the null. The primary OOD test conditions on the shared panels. Pointwise paired percentile intervals resample instances. Crossed intervals independently resample training pools and shared panel indices while preserving method pairing. Cohen's dz is blank when the paired SD is zero. Historical reports are unchanged. Different objectives can favor different methods, and a negative difference is a valid result.
