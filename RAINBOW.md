# Rainbow DQN for SlimeVolley

This extension uses [PFRL's SlimeVolley example](https://github.com/pfnet/pfrl/blob/3578e33e4284b582c58da9b3e7e0ec5e37c29c3f/examples/slimevolley/train_rainbow.py) and the existing [population workflow](MULTI_ALGORITHM_RUN.md). The method ID is `rainbow`. Only new plans requested with `--rainbow` include it. The default remains five methods, ten runs and 40 candidates.

## Setup and pilot

Run from the repository root in the Python 3.10 multi-algorithm environment. PFRL is an optional dependency. The pinned revision requires Git to install.

```bash
source .venv/bin/activate
python -m pip install -r requirements-rainbow.txt
python -m pip check
python -m unittest discover -s tests -p test_multi_rainbow.py -v
out=results/slimevolley-rainbow
python -m experiments.multi_algorithm --output "$out" smoke rainbow
python -u -m experiments.multi_algorithm --output "$out" pilot rainbow --seed 10005 --stop-at 500000
python -m experiments.multi_algorithm --output "$out" status
python -u -m experiments.multi_algorithm --output "$out" pilot rainbow --seed 10005 --resume
```

Use another unused pilot seed in 10000–19999 for an independent run. Each command trains one agent. The pilot and production budget is fixed at 2,000,000 environment steps. The stop point is absolute and never changes replay annealing. Ctrl+C or SIGTERM requests a save at the next step. If monitoring has started, allow it to finish. A forced exit loses work since the last committed snapshot.

Regular restart points occur every 100,000 steps. The alternating restart slots contain the PFRL agent, online and target networks, Adam, prioritized replay trees, partial n-step queue, native game, RNN state, observation and random states. Keep the run directory intact, including status.json and both slots. A full million-transition replay may require several GB of RAM and disk. Only restore trusted local snapshots, which use pickle. Frozen inference uses separate weights-only .pt files.

## Population

Use a fresh output/index. The budget JSON supplies the five existing methods as described in MULTI_ALGORITHM_RUN.md. Rainbow adds two seeds from a separate range starting at 20,000,000. Review plan.json before approval. Use the same approved plan and approval file on both machines.

```bash
python -m experiments.multi_algorithm --output "$out" plan --rainbow --index 1 --budgets population-budgets.json
python -m experiments.multi_algorithm --output "$out" approve --index 1 --confirmed
python -u -m experiments.multi_algorithm --output "$out" train rainbow --index 1 --machine A
python -u -m experiments.multi_algorithm --output "$out" train rainbow --index 1 --machine B
```

Append `--resume` to the same train command to restart. A five-method plan will refuse Rainbow. Each extended population needs all twelve runs, including the other methods. The four Rainbow markers are 1,400,000, 1,600,000, 1,800,000 and 2,000,000 steps. The manifest contains 48 policies after every candidate passes validation. The ordered matrix uses 2,304 cells, or 92,160 matches at 20 seed pairs per cell.

Set SLIME_UPSTREAM to the original SlimeVolley checkout specified in MULTI_ALGORITHM_RUN.md. Quality uses the existing public development panel. Run export and matrix only after their respective review steps.

```bash
python -m experiments.multi_algorithm quality --run "$out/pilot/rainbow/seed-10005" --upstream "$SLIME_UPSTREAM"
python -m experiments.multi_algorithm --output "$out" export --index 1 --upstream "$SLIME_UPSTREAM" --confirmed
python -m experiments.multi_algorithm --output "$out" matrix --index 1 --confirmed
```

## Implementation and verification

- CPU PFRL CategoricalDoubleDQN with a 512×512 ReLU MLP, split dueling head, 51 atoms on [−1,1], factorized NoisyNet σ=0.1 and greedy exploration. Native state has 12 values. Bit 0 is forward, bit 1 backward and bit 2 jump. All eight combinations are available.
- Discount 0.98, 3-step replay, capacity one million, priority α=0.5, β from 0.4 toward 1 over two million updates, memory-wide normalization, replay warmup 1,600, batch 32, update every step, target sync every 2,000, Adam 0.0001 with ε=0.00015, gradient norm limit 10. Training is against the native left RNN with unshaped point rewards.
- Existing monitoring at each 500,000 steps evaluates 10 seed pairs per opponent and saves two full MP4s. Games are independent of training. PFRL samples noisy weights even in eval mode. Deterministic matches use the trained mean weights, while stochastic inference uses seeded PFRL noise. This differs from the upstream demo. No pretrained Rainbow model is claimed.
- Smoke uses 100 steps, warmup 40, sync 64, scaled markers and one seed pair per opponent. Tests compare split and continuous executions and exercise an ordered 2×2 matrix. Local CLI checks also covered pilot through step 2,010 and a temporary extended plan through step 20. Full learning performance and the production 48×48 matrix remain untested.
- Legacy resume checks accept the exact pre-extension source hashes and the reviewed replacements listed in experiments/multi_compat.py. All other configuration, package, source and approved-plan checks remain in force. Never rewrite an existing run.json or approved plan to bypass a mismatch.
