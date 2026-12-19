# Independent holdout payoff

Each selection uses the archived training distribution with its original probabilities. Exact BR and soft GP maximize expected native payoff, weighting each opponent once by its probability. Matrix BR uses the original action. Leduc BR is computed from training reaches alone and checked against OpenSpiel. Leduc GP uses the final chip-trained champion with its original soft action probabilities.

Matrix GP evolves depth-two expression trees over vector constants using addition, subtraction and multiplication. Softmax converts the resulting logits to mixed actions. The population of 32 evolves for 32 generations with elitism, tournaments of three, subtree crossover and 25% subtree mutation. Each instance uses its training seed for matched variation across selections. Each fitness is the mixed action's dot product with B @ P @ p. The search uses no opponent sampling. Archived exact-only snapshots remain readable. Use a new matrix freeze to include GP.

The frozen manifest binds the selected IDs, probabilities and policies before any test seed is supplied. Each matrix game retains its payoff matrix and draws 35 fresh Dirichlet opponents. Each Leduc pool draws 40 fresh opponents, replacing five fixed anchors with two early, two intermediate and one late MCCFR draw. Leduc scores average both seats. Every policy faces the same opponents within its instance, including All trained on the full training pool.

The tables use seed 20261219. Each score averages all opponents uniformly, then repeats within an instance, then instances equally. All is constant across K. Seed 20261220 checks isolation only. Both audits passed across 90 matrix instances and three Leduc pools. The small number of Leduc pools limits generalization.

## Reproduce from training archives

Use a fresh directory. To reuse an existing freeze, skip the freeze commands and supply fresh evaluation paths.

```sh
out=results/payoff-reproduction
python main.py payoff-freeze --game matrix --base results/exp1-pgdm-pilot --additional results/exp1-greedy-only --output "$out/frozen-matrix"
python main.py payoff-freeze --game leduc --base results/exp2-full --additional results/exp2-additional --output "$out/frozen-leduc"
for game in matrix leduc; do
  python main.py payoff --frozen "$out/frozen-$game" --output "$out/$game"
done
```

Local plots and CSV files live under the ignored results directory.

## Matrix exact BR · payoff

[Plot](results/payoff-v2/matrix/primary/matrix_exact_br.png)

| K | PGDM | Weighted K-medoids | Random | Problem-based | All |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.14723 | 0.15328 | 0.11816 | 0.14932 | 0.15072 |
| 3 | 0.15030 | 0.14857 | 0.12999 | 0.14982 | 0.15072 |
| 5 | 0.15017 | 0.15260 | 0.13404 | 0.14980 | 0.15072 |
| 7 | 0.14998 | 0.15161 | 0.13960 | 0.14991 | 0.15072 |
| 10 | 0.15051 | 0.15038 | 0.14101 | 0.15073 | 0.15072 |
| 35 | 0.15072 | 0.15072 | 0.15072 | 0.15072 | 0.15072 |

## Matrix soft GP · payoff

[Plot](results/payoff-v2/matrix/primary/matrix_gp_soft.png)

| K | PGDM | Weighted K-medoids | Random | Problem-based | All |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.14653 | 0.15020 | 0.11664 | 0.14699 | 0.14855 |
| 3 | 0.14922 | 0.14610 | 0.12920 | 0.14766 | 0.14855 |
| 5 | 0.14725 | 0.15179 | 0.13194 | 0.14806 | 0.14855 |
| 7 | 0.14865 | 0.15157 | 0.13782 | 0.14845 | 0.14855 |
| 10 | 0.14744 | 0.14817 | 0.13955 | 0.14966 | 0.14855 |
| 35 | 0.14855 | 0.14855 | 0.14855 | 0.14855 | 0.14855 |

## Leduc exact BR · chips

[Plot](results/payoff/leduc/leduc_exact_br.png)

| K | PGDM | Weighted K-medoids | Random | Problem-based | All |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.84365 | 0.83221 | 0.77715 | 0.79813 | 0.97068 |
| 5 | 0.92836 | 0.87836 | 0.84877 | 0.92232 | 0.97068 |
| 10 | 0.95492 | 0.92038 | 0.93375 | 0.95428 | 0.97068 |
| 15 | 0.96201 | 0.94887 | 0.95085 | 0.95173 | 0.97068 |
| 20 | 0.96257 | 0.96104 | 0.96283 | 0.96641 | 0.97068 |
| 25 | 0.96430 | 0.96541 | 0.96777 | 0.96333 | 0.97068 |
| 30 | 0.96772 | 0.96900 | 0.96911 | 0.96513 | 0.97068 |
| 35 | 0.96916 | 0.97003 | 0.97070 | 0.96952 | 0.97068 |

## Leduc soft GP · chips

[Plot](results/payoff/leduc/leduc_gp_soft.png)

| K | PGDM | Weighted K-medoids | Random | Problem-based | All |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.53244 | 0.48586 | 0.48004 | 0.50978 | 0.56507 |
| 5 | 0.54089 | 0.55725 | 0.52685 | 0.53697 | 0.56507 |
| 10 | 0.54692 | 0.49642 | 0.53324 | 0.51206 | 0.56507 |
| 15 | 0.53790 | 0.51559 | 0.52374 | 0.57485 | 0.56507 |
| 20 | 0.54898 | 0.53450 | 0.54647 | 0.58677 | 0.56507 |
| 25 | 0.54677 | 0.57391 | 0.51754 | 0.59035 | 0.56507 |
| 30 | 0.56639 | 0.57122 | 0.56314 | 0.55304 | 0.56507 |
| 35 | 0.55478 | 0.56308 | 0.58975 | 0.55159 | 0.56507 |
