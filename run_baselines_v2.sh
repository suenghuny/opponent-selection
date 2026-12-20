#!/bin/sh
# Run one explicitly selected experiment from the repository root.
set -eu
game=${1:?provide leduc, matrix, slimevolley or sumo-ants}
mode=${2:?provide smoke, full (analytic only) or pilot (simulators only)}
case "$game" in
    leduc) name=exp1-leduc ;;
    matrix) name=appendix-matrix ;;
    slimevolley) name=exp2-slimevolley ;;
    sumo-ants) name=exp3-sumo-ants ;;
    *) exit 2 ;;
esac
case "$game" in
    matrix|leduc)
        case "$mode" in smoke|full) ;; *) exit 2 ;; esac
        command=baseline-fixed
        config=configs/baselines-$game-$mode-v2.json
        stages="freeze evaluate report"
        report=report ;;
    *)
        case "$mode" in smoke|pilot) ;; *) exit 2 ;; esac
        command=deep-rl
        config=configs/deep-rl-$game-$mode-v2.json
        stages="pools payoff singletons select train ood evaluate report"
        report=report/tables ;;
esac
base=results/main-experiments/$name-baselines-v2
if [ "$mode" != full ]; then base=$base-$mode; fi
out=${3:-$base}
for stage in $stages; do
    .venv/bin/python main.py "$command" "$stage" --game "$game" --config "$config" --output "$out" --workers 1
done
echo "$out/$report"
