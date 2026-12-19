# Revision: Exp2 Exact Win/Draw/Loss Evaluation

## 1. Objective
Add exact terminal-outcome evaluation to the existing Leduc Poker GP experiment. Do not retrain GP policies, regenerate opponent pools, or change existing payoff/regret results. Expected payoff remains the primary performance metric; win rate is supplementary.

Reference revision: `e74ca0e378753cc7a951abb5f4c8aaee0ece3a10`.

## 2. Existing implementation
- `games/leduc.py`: enumerates terminal histories and stores sequence indices and chance-weighted Player 0 returns. `realization(table)` computes own-action sequence probabilities.
- `gp/evolution.py`: evaluates the same trained champion in Soft and Hard modes using `gp.policy.probabilities`.
- `experiments/exp2.py`: saves `champions.json`, `generations.json`, and per-run results. Opponent tables are saved in each pool's `pool.npz`.
- Existing experiment uses three pools of 40 opponents, ten seeds, K=3,5,10, four reduced methods and All (390 runs). Discover runs from actual metadata rather than hardcoding these counts.

## 3. Exact outcome evaluator
Extend `Leduc` to retain terminal chance probability `c_z` and unweighted Player 0 return `u_z` in arrays aligned with `left`, `right`, and existing `reward`. Preserve the existing reward array and coefficient computation exactly.

For candidate realization vector `r` and opponent vector `s`, terminal probabilities are:

```python
p0 = chance * r[left] * s[right]
p1 = chance * s[left] * r[right]
win = 0.5 * (p0[utility > 0].sum() + p1[utility < 0].sum())
draw = 0.5 * (p0[utility == 0].sum() + p1[utility == 0].sum())
loss = 0.5 * (p0[utility < 0].sum() + p1[utility > 0].sum())
```

Here `p0` and `p1` correspond to the candidate playing Player 0 and Player 1 respectively. Leduc returns are zero-sum. A fold is a loss for the folding player; zero net return is a draw. This is per-hand outcome probability, not session-level profitability. Check that each role's terminal probability sums to one within numerical tolerance; do not silently normalize invalid probabilities.

Implement a vectorized evaluator for one candidate against multiple opponents. Precompute opponent realization vectors once per pool. Optionally precompute sequence coefficients for win/draw/loss using the same accumulation strategy as `Leduc.coefficients`. Do not treat win probability as a zero-sum payoff (loss is its role-swapped counterpart, not its negative).

## 4. Post-processing workflow
Add `evaluation/exp2_winrate.py` and a CLI command:

```bash
python main.py exp2-winrate --output results/exp2-full --workers 8
```

- Discover completed successful runs using existing run metadata and directory conventions. Verify run identity, pool hash, and champion availability.
- Read the final entry of `champions.json`; recursively convert JSON tree lists to tuples using the existing tree representation. Verify it corresponds to the final recorded generation.
- Load the original pool using existing validation logic. Evaluate against all 40 opponents, not only the training support. Use uniform target weights as in existing Exp2 payoff evaluation.
- Use `gp.policy.probabilities(champion, game, hard=False/True)` for Soft/Hard, without changing the trained trees.
- Evaluate both player roles separately, then average equally. Store per-opponent outcomes and aggregate target outcomes.
- Independently reconstruct role-averaged expected payoff from the same terminal probabilities and compare against the stored final target payoff (absolute tolerance 1e-9, consistent units). Fail explicitly on mismatch.
- Preserve all original artifacts. Write only new outcome evaluation artifacts. Missing champions or failed runs must be reported, never silently omitted or replaced by retraining.

## 5. Compatibility and provenance
Existing Exp2 source/config/environment fingerprints may change when `main.py` or `games/leduc.py` changes. The new command must not invoke the training command's current-source fingerprint gate or rewrite historical metadata. Instead validate original run/pool identities and hashes against their recorded metadata, and record the current evaluation code revision separately. Do not weaken the original training fingerprint checks. If necessary implement a standalone module entry point as an additional option.

## 6. Output
Create a separate `winrate/` directory under the existing output directory:
- `winrates.csv`: one row per successful run, with original pool, method, K, seed, GP seed, run identity and target_win_soft, target_draw_soft, target_loss_soft, target_win_hard, target_draw_hard, target_loss_hard; also role-specific metrics and reconstructed payoff.
- `winrates_by_opponent.csv`: per-run, per-opponent, per-mode and per-role outcomes.
- `winrates_summary.csv`: mean, 95% CI, sample count and pool count by method/K/mode/metric; include pool-specific and aggregate results.
- `winrates_paired.csv`: paired PGDM-minus-comparator differences for matched pool and seed at each K, including All as a reference. Reuse the existing hierarchical bootstrap approach (resample pools and nested matched seeds), with reproducible seed. Do not treat the 40 opponents or terminal histories as independent training replicates. Three pools limit inference; comparisons are exploratory.
- `metadata.json`: evaluation revision, original experiment fingerprint, pool/champion hashes, counts of attempted/successful/failed runs, failure reasons and evaluation settings.
- `report.md` and comparison plots: Soft/Hard win, draw, loss rates by method and K, alongside existing payoff results. Keep All labeled K=40 and show it as a reference at each reduced K where useful. Report rates as percentages in plots, probabilities in CSV.

Use atomic output writes and deterministic ordering. Parallel workers must not modify original artifacts. Report evaluation runtime separately from training cost.

## 7. Tests
Add `tests/test_exp2_winrate.py` covering:
1. Uniform versus uniform: role-averaged win equals loss; win+draw+loss=1.
2. Arbitrary valid Soft and Hard policies: nonnegative probabilities, per-role and averaged normalization.
3. Swapping candidate and opponent swaps averaged win/loss and preserves draw.
4. Independent recursive game-tree traversal using OpenSpiel chance and legal action probabilities agrees with the sequence evaluator for both roles and modes.
5. Reconstructed expected payoff matches existing coefficient evaluator.
6. Target aggregation matches direct uniform average over opponent policies.
7. JSON champion round-trip and final-generation selection.
8. Missing/corrupt champion and mismatched pool hash produce explicit failure records.
9. Historical experiment metadata remains unchanged; post-processing works even after evaluation source changes.
10. Existing Exp2 tests continue to pass.

## 8. Acceptance criteria
Run existing tests and new tests, then execute the new command on the existing output. For the reported complete experiment, expect 390 successful run rows, 780 run-mode evaluations, and 62,400 opponent-mode-role rows (390 x 40 x 2 x 2), provided all saved champions and pools remain available. All probability sums must equal one within tolerance and reconstructed payoffs must match stored results. No GP retraining. Report any missing files or validation failures. Do not claim execution success without running the command.
