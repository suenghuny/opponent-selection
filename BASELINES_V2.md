# Fixed training populations, v2

Only configs with `baselines_v2: true` enable these additions. The commands below run from the repository root. Use CPython 3.10. The existing tested environment needs no reinstall. For a fresh checkout use

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -e '.[later-phases]' numpy==2.2.6 scipy==1.15.3 torch==2.14.1 matplotlib==3.10.9
.venv/bin/python -m pip install -r requirements-deep-rl.txt
```

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_baseline*.py'
.venv/bin/python -m unittest discover -s tests -p test_exp2_exact_br.py
.venv/bin/python -m unittest discover -s tests -p test_deep_rl.py
sh run_baselines_v2.sh matrix smoke
sh run_baselines_v2.sh leduc smoke
sh run_baselines_v2.sh slimevolley smoke
sh run_baselines_v2.sh sumo-ants smoke
```

## Manual studies

Run each independently. The script stops on a failed stage. Its optional third argument selects another output root. Repeat the same command to resume compatible sealed units. Use a fresh directory after any config or source change. No production PPO setting is authorized by these commands.

```sh
sh run_baselines_v2.sh leduc full
sh run_baselines_v2.sh slimevolley pilot
sh run_baselines_v2.sh sumo-ants pilot
sh run_baselines_v2.sh matrix full
```

Leduc reuses the sealed `results/leduc-large` training and panel artifacts, 30 pools, K = 3, 5, 10, 15, 20, 25, 30, 35 and ten Random draws per pool and K. Exact archived selections and policies are checked before reuse. All evaluations are recomputed. Matrix uses the existing `results/matrix-generalization` snapshot and its source files, reporting ID holdout only. Missing archives or differing seals abort the run. Keep the existing archive paths and files intact.

The script calls `main.py baseline-fixed` for freeze, evaluate and report. To run the simulator stages individually use

```sh
for game in slimevolley sumo-ants; do
  case "$game" in
    slimevolley) name=exp2-slimevolley ;;
    sumo-ants) name=exp3-sumo-ants ;;
  esac
  for stage in pools payoff singletons select train ood evaluate report; do
    .venv/bin/python main.py deep-rl "$stage" --game "$game" --config "configs/deep-rl-$game-pilot-v2.json" --output "results/main-experiments/$name-baselines-v2-pilot" --workers 1 || break
  done
done
```

## Interpretation and artifacts

* ED follows Ziel's half-energy convention. For unsquared L2 distances D between raw columns and C formed with anchor zero, ED = −(p−q)ᵀD(p−q)/2 = (p−q)ᵀC(p−q)/2. Check PSD to 1e−10 times max(1, Frobenius norm). Forward selection solves each simplex QP with SciPy SLSQP, gradient C_SS x − (Cp)_S, ftol 1e−13 and at most 500 iterations. Validate nonnegative weights, unit sum within solver tolerance, objective agreement to 1e−9 and simplex dual gap xᵀgrad − min(grad) to 1e−6, scaled by max(1, max C). Check elapsed time after each solve. A failed candidate fails the selection. Ties within 1e−9 favor lower IDs. The search is greedy.
* BR-Div adapts ZSC-Eval to competitive training. H contains singleton BR payoffs against the training pool. Greedy log determinants of raw HHᵀ favor magnitude and may exhaust numerical rank. Eigenvalues at or below machine epsilon times dimension times largest eigenvalue count as singular. A null log determinant denotes zero determinant. Lower IDs resolve ties. Uniform weights are an adaptation. This provides neither DPP samples nor a global optimum.
* Analytic singleton policies and checks live in frozen/<instance>/singletons.{npz,json}. PPO uses seed(pool root,5,j) for singleton j, distinct from final learner stream 4. The singletons stage stores frozen actors, traces and raw two-role feature observations using payoff stream 2. Each pool incurs preparation once. In selection_costs.csv incremental time excludes shared preparation, standalone includes it, amortized divides BR preparation across K. Repeated preparation columns describe the same pool cost. Sum simulator costs.csv for actual interactions. Final PPO budgets are paired, total compute differs.
* PGDM-Uniform preserves ordered PGDM IDs including zero weights. Random-PGDM uses the original Random IDs and existing PGDM LP. The four contrasts and secondary difference of differences describe conditional effects. PGDM uses optimized weights during selection too.
* Reports are under results/main-experiments/{exp1-leduc,appendix-matrix}-baselines-v2/report and {exp2-slimevolley,exp3-sumo-ants}-baselines-v2-pilot/report/tables. Smoke outputs use the -smoke suffix instead. See runs.csv, instances.csv, summary.csv, family_summary.csv, paired_comparisons.csv, ablation_summary.csv, ablation_paired_comparisons.csv, ranking_diagnostics.csv, intervals.csv, selection_costs.csv and audit.json. Compression, ablation, gap and reversal plots are PNG and PDF.
* Inference is conditional on shared panels. Average replicates within independent training pools. Two-sided sign flips assume symmetric paired differences under the null. Percentile 95% bootstrap intervals resample pools. Minimum counts are two for analytic and six for PPO. Unavailable tests retain their Holm family slot with p=1 internally and blank reported p-values. Families across K are primary (Random, K-medoids, Problem-based, ED), diversity, security, ablations including interaction, largest-K All and other All. PFSP comparisons stay separate. Use holm_p for adjusted inference. Nonsignificance cannot establish equivalence. Probe gaps and reversal rates are diagnostics only. Undefined rates remain blank.
