# SlimeVolley Multi-Algorithm Population — Codex Implementation Specification

## 1. 작업 목표

SlimeVolley에서 검증된 5가지 학습 방식으로 정책을 생성하고, 경기 능력과 전략적 다양성을 가진 opponent population을 구축한다. 단순히 seed만 바꾼 PPO checkpoint 집단 대신 정책 구조, 최적화 방식 및 학습 상대를 다양화한다.

이번 작업은 **코드 구현·검증 및 실행 명령어 제공**이다. 연구자 승인 없이 장시간 학습이나 10개 population 전체 생성을 실행하지 않는다.

기존 자체 PPO/PSRO population 및 Historical Self-Play 실패 결과를 새 실험에 사용하지 않는다. 기존 PGDM, Random, K-medoids, PB 및 ablation/selection 코드는 변경하지 않는다. 기존 SB3 PPO seed 721 학습과 체크포인트의 재개 호환성을 보존한다. 기존 run의 provenance 검사 대상 소스는 함부로 수정하지 말고 새 모듈로 분리한다.

## 2. 공식 구현을 기준으로 사용

Upstream: https://github.com/hardmaru/slimevolleygym

고정 revision: `8ac22434fc5a587a3395311f7854aeda17d10303`

공식 문서:
- https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/TRAINING.md
- https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/README.md

공식 state-observation leaderboard (내장 RNN 상대 1,000경기 평균):

| 방법 | 평균 payoff | 표준편차 |
|---|---:|---:|
| PPO | 1.377 | 1.133 |
| CMA-ES | 1.148 | 1.071 |
| GA Self-play | 0.353 | 0.728 |
| CMA-ES Self-play | -0.071 | 0.827 |
| PPO Self-play | -0.371 | 1.085 |

위 값은 공식 공개 모델의 보고 성적이지, 새로 학습할 정책의 보장 성적이 아니다. 특히 GA Self-play는 공식 PPO와의 직접 대결에서 +3.128을 기록했다. RNN 상대 점수만으로 전체 정책의 실력이나 다양성을 판정하지 않는다.

### 2.1 학습 방식별 구현

| 방법 ID | 학습 대상 | 학습 상대 | 최적화 목적 및 구현 |
|---|---|---|---|
| ppo | 현재 SB3 PPO의 MLP actor-critic | 고정 내장 RNN | 기존 native payoff 학습. 검증된 PyTorch 구현 유지 |
| cma | 공식 CMA-ES 신경망 파라미터 | 고정 내장 RNN | estool 학습 보상 (native payoff + 0.01 × 경기 길이) |
| ga-selfplay | 공식 GA의 evolving neural-policy population | 동일 GA 집단 내 무작위로 선택된 다른 정책 | 공식 tournament selection + mutation |
| cma-selfplay | 공식 CMA-ES 신경망 파라미터 | 활성 후보 정책의 자기 복사본 | 공식 cooperative self-play: 경기 지속 시간 최대화 |
| ppo-selfplay | SB3 PPO MLP actor-critic | 최초 Random, 이후 최신 승격 챔피언 | 공식 competitive PPO self-play의 승격 규칙 |

PPO와 PPO Self-play는 PyTorch/SB3로 통일한다. 이전 자체 PPO로 되돌리지 않는다. PPO-RNN(LSTM)은 위의 다섯 방법에 포함되지 않는다.

#### A. PPO

- 기존 `algorithms/sb3_ppo.py`, `experiments/sb3_ppo.py`, `games/sb3_slime.py`, `SB3_PPO.md` 구현과 설정을 검토한다.
- 기존 seed 721의 학습 및 검증 결과를 변경하지 않는다. 새 run에 seed를 명시적으로 지정할 수 있도록 독립 entry point를 만들거나 기존 결과와 호환되는 확장 방식을 제공한다.
- 현재 검증된 설정: 별도 64×64 Tanh actor/critic, MultiBinary(3), rollout 4096, batch 64, epochs 10, gamma 0.99, GAE lambda 0.95, entropy 0, initial LR 3e-4 및 PPO clip 0.2의 선형 감소. 기존 PPO1 벤치마킹 구현의 loss, optimizer, 초기화 및 schedule 차이 보정 유지.
- 공식 20M schedule의 horizon과 실제 중단 step을 구분한다. 이미 학습 중인 run을 5M에서 멈춘다고 schedule horizon을 5M으로 바꾸지 않는다.
- 기존 seed 721은 개발·검증용이다. 새로운 본실험 seed로 사전 지정된 경우가 아니면 population에 넣지 않는다.

#### B. CMA-ES

- 공식 TRAINING.md에 연결된 estool과 SlimeVolley의 공식 MLP 모델 구조 및 학습 설정을 역추적한다.
- 단순히 새로운 CMA-ES 목적함수나 네트워크를 임의로 작성하지 않는다. 공식 optimizer, population 규모, fitness 반복 평가, 초기화 등 근거를 문서화한다.
- 공식 TRAINING.md는 estool 기반을 설명하지만 SlimeVolley 저장소 내부의 독립 CMA 학습 스크립트 경로는 확인되지 않았다. Codex는 실제 원본 소스/commit/config를 확인하고, 누락된 설정은 명시적으로 제안하여 연구자 승인을 받는다. 검증하지 않은 원본 경로나 하이퍼파라미터를 사실처럼 쓰지 않는다.
- 내장 RNN 상대 학습과 내부 기록 보유자 선정에 native payoff + 0.01 × 경기 길이를 사용한다. 모니터, 최종 성능 및 payoff matrix에는 순수 득실만 사용한다.

#### C. GA Self-play

공식 코드:
https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/training_scripts/train_ga_selfplay.py

- 공식 내부 population 128, 초기 parameter scale 0.5, mutation sigma 0.1, 동일한 tournament update 규칙 유지.
- 공식 slimevolleylite 네트워크 사용. 내부 GA population과 연구용 최종 40-policy population을 혼동하지 않는다.
- 매 토너먼트 두 정책을 선택하고 원본의 승패·무승부 mutation 규칙을 따른다.
- 공식 기록용 정책은 winning streak record holder이다. 고정 checkpoint 시점에서 이 규칙으로 저장한다. 외부 평가 성적에 따라 유리한 개체를 사후 선택하지 않는다.
- 모든 RNG를 초기화 전에 seed하여 재현성을 확보한다. 원본과 seed 처리의 차이는 문서화한다.
- 원본 예산 500,000 tournaments, 원본 저장 간격 1,000 tournaments. 둘 다 PPO 환경 step과 다른 단위임을 명확히 한다.

#### D. CMA-ES Self-play

- 공식 cooperative CMA-ES 방식은 승리를 최대화하는 경쟁적 self-play가 아니다. 동일 파라미터의 양쪽 정책이 가능한 한 오래 경기하게 해 episode length를 최대화한다.
- 원본 estool 설정과 구현을 확인한 후 이를 기준으로 사용한다. 정확한 원본 설정 미확인 시 해당 사실을 보고하고 제안값을 승인받는다.
- 최종 opponent-selection 평가에서 사용하는 목적은 다른 방법과 동일한 native payoff이다. CMA의 생성 목적(경기 지속 시간)과 최종 평가 목적(native payoff)을 혼동하지 않는다.

#### E. PPO Self-play

공식 코드:
https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/training_scripts/train_ppo_selfplay.py

- 현재 검증된 SB3 PPO 기반으로 구현한다. 공식 PPO1의 optimizer 및 PPO 설정과의 차이를 기존 SB3 PPO 문서와 연계해서 기록한다.
- 최초 학습 상대는 공식 방식의 MultiBinary(3) Random policy. 신규 챔피언이 생기면 이후 매 경기 시작 시 최신 frozen champion을 상대한다.
- 100,000 학습 steps마다 현재 정책을 현재 챔피언(최초에는 Random)과 100경기 평가한다. 원본처럼 stochastic evaluation을 사용한다.
- 평균 native payoff가 +0.5를 **초과**하는 경우에만 새로운 champion 저장 및 승격. 현재 진행 중인 경기의 상대는 교체하지 않는다.
- 챔피언 승격 시 learner와 optimizer를 초기화하지 않는다. 평가 simulator는 학습 simulator와 분리한다.
- 과거 전체 champion을 균등 샘플링하는 historical self-play로 임의 변경하지 않는다. 본 방식은 공식 checkpoint promotion 기반 self-play다.
- 공식 target horizon은 1e9 steps로 매우 길다. 이를 자동으로 전부 실행하지 않는다. 초기 pilot 예산 및 schedule horizon은 구분하여 기록하고, 본실험용 예산을 확정한 이후 사용한다.
- 이전 자체 구현 self-play 실패를 고려해 early monitor를 반드시 수행한다.

## 3. Population 구성

하나의 독립 population당 40개 정책:

| 방법 | 독립 학습 run | Run당 checkpoint | 정책 수 |
|---|---:|---:|---:|
| PPO | 2 | 4 | 8 |
| CMA-ES | 2 | 4 | 8 |
| GA Self-play | 2 | 4 | 8 |
| CMA-ES Self-play | 2 | 4 | 8 |
| PPO Self-play | 2 | 4 | 8 |
| 합계 | 10 | | 40 |

모든 run은 독립 seed에서 시작한다. 학습 목적이나 상대 정책 선정 방식은 각 방법의 원본 정의를 따른다. GA run의 내부 population 128은 그대로 유지된다. 공통 평가용 출력에는 run/algorithm/checkpoint가 명확히 표시되어야 한다.

### 3.1 단위 및 checkpoint

- PPO/PPO Self-play: 실제 learner environment steps.
- GA: 실제 tournaments와 각 경기의 환경 steps를 별도 기록.
- CMA-ES 계열: 실제 optimizer generations, fitness 경기 수 및 환경 steps를 별도 기록.
- 모든 방법의 실제 학습 환경 interaction 수, wall time 및 계산 비용을 집계한다. 1 tournament 또는 1 optimizer generation을 1 environment step으로 계산하지 않는다.

본실험에서는 각 방법의 사전 확정 학습 예산 B에 대해 70%, 80%, 90%, 100% 시점의 정책 4개를 추출한다. PPO의 B=5M이면 3.5M, 4M, 4.5M, 5M이다. GA/CMA 계열은 해당 진척도에 도달한 완전한 tournament/generation 경계에서 저장하고 실제 시점을 기록한다.

- Champion 기반 PPO Self-play는 고정 시점의 **현재 learner**를 후보 checkpoint로 저장한다. Champion archive는 별도 보관한다.
- CMA-ES는 고정 시점 정책 추출을 원본의 record 방식(예: incumbent/best representative)에 맞추고 사전에 확정한다. 평가 panel로 사후 선택하지 않는다.
- GA는 원본 winning-streak record holder를 저장한다.
- 초기 무작위 정책은 population 후보에 포함하지 않는다.
- 동일 checkpoint 또는 동일 파라미터 hash를 반복하여 인위적으로 40개를 채우지 않는다. 중복 또는 기준 미달은 전체 결과와 함께 표시하고 보고한다.

### 3.2 Pilot과 본실험 예산 구분

PPO는 5M steps를 초기 제안 학습 예산으로 사용한다. PPO Self-play는 먼저 5M 환경 steps 범위에서 monitor하되, 공식 1e9 horizon을 재현하는 실험인지 또는 별도 짧은 budget 설정인지 명시한다. GA/CMA는 원본에서 사용한 native budget 및 계산 비용을 확인하고 단일 pilot으로 실제 학습 진행과 소요시간을 측정한다. 아직 GA/CMA의 최종 B를 임의로 확정하지 않는다.

모든 방법에서 50만 환경 steps 전후 첫 모니터를 만들고 초기에 검증한다. 부족한 학습을 성공으로 판정하지 않는다. Method별 최종 예산은 pilot 결과와 실제 학습 시간을 토대로 연구자가 승인하고, 본실험 시작 전에 고정한다. Pilot은 본실험과 다른 seed 및 결과 폴더를 사용한다.

5개 방법 모두의 장기 학습을 자동 실행하지 않는다. 첫 검증 run 한 개씩만 수행할 수 있는 명령을 제공한다. 별도 승인 후 population 1개(10 runs)를 생성하고 40개 정책의 품질 및 다양성을 평가한다. 이후 여러 독립 population으로 확대한다. 두 컴퓨터에서 실행할 수 있도록 seed와 run plan을 서로 겹치지 않게 분리할 수 있어야 한다.

## 4. 공통 정책 인터페이스

학습된 정책은 PPO ZIP, CMA/GA JSON 등 내부 포맷이 다르다. 하나의 공통 인터페이스로 대결 가능하게 한다.

- `load_policy(path, algorithm, metadata)`
- `reset(seed)`: 매 경기마다 내부 상태/RNG 초기화.
- `act(observation, deterministic, rng)`: native 3개 이진 행동 반환.
- `policy_hash`: 저장된 가중치와 정책 구조의 식별자료.

신경망의 activation, observation preprocessing, action mapping, stochastic/deterministic inference를 원본에 맞춘다. 같은 관측에서 원본과 adapter가 동일한 행동 또는 확률을 산출하는지 검증한다. PPO 학습 모델의 actor와 frozen policy inference 일치 검사를 추가한다. GA/CMA 정책을 PPO용 네트워크에 강제로 변환하지 않는다.

평가/학습 상대는 frozen이며 경기 중 모델 수정 금지. 위치 및 관측은 행동 주체 기준으로 제공한다. 좌우 역할을 바꿔도 reward sign이 일치하는지 테스트한다. 기존 game wrapper를 재사용하되 새 알고리즘 추가로 기존 코드 동작을 깨뜨리지 않는다.

공식 공개 모델도 가능한 포맷별 loader로 읽어 benchmark에 활용한다. 공개 모델이 제공되지 않는 경우 새 결과를 공식 pretrained라고 부르지 않는다. 공식 PPO1 모델을 읽기 위해 필요한 레거시 TensorFlow는 별도 평가 환경에 한정하고 SB3 학습에 섞지 않는다.

## 5. 공통 평가 및 MP4

### 5.1 학습 중

- 모든 방법에서 학습 환경 interaction이 500,000 steps에 도달할 때마다(완전한 update/generation 경계 허용) 별도 frozen checkpoint 평가 및 영상 저장.
- 내장 RNN, Random 상대 각각 20경기(역할별 10경기) 이상. 가능하면 기존 PPO의 1,000경기 본평가와 별도로 가벼운 monitor를 구성한다.
- 영상 2개: `vs_rnn.mp4`, `vs_random.mp4`. Self-play 방법에는 `vs_current_opponent.mp4`도 저장한다. 3번째 영상의 상대 정책 hash와 시점을 기록한다.
- 고정 video seed 사용. 유리한 경기만 골라 저장하지 않는다.
- 학습 정책/상대 구분, step/generation/tournament, score 및 결과를 프레임에 표시한다.
- Headless MP4 인코딩/디코딩 검증. 모델 state observation(12차원)을 pixel observation으로 바꾸지 않는다.
- 평가/영상 생성 step은 learner 학습 예산에 포함하지 않는다.

### 5.2 최종 정책 품질 검증

먼저 공식 pretrained 모델을 가능한 범위에서 공식 벤치마크 프로토콜로 비교 검증한다. 새 정책은 동일한 공통 평가 protocol로 별도 평가한다.

- 내장 RNN/Random 상대 독립 100경기 이상(양쪽 역할 균형).
- 가능하면 별도의 공식 pretrained PPO/GA/CMA 개발용 panel에 대해서도 평가해 RNN 특화 정책과의 차이를 확인한다.
- 평균 native payoff, 승/무/패, 득점과 실점, 경기 길이, 표준편차 및 원시 경기별 CSV.
- Random 상대 평균 payoff ≥ +2 및 승률 ≥ 70%는 초기 품질 기준 **제안**이다. 학습 전에 연구자가 승인하거나 수정한다.
- RNN 상대 성적을 개별 알고리즘의 공식 성적과 함께 해석한다. GA/CMA Self-play에는 무조건 RNN 승률 양수를 강요하지 않는다. 다른 전략이나 상성이 나타나는지 공통 panel에서 확인한다.
- 단순히 최대 episode length까지 생존했다고 승리 또는 일반화에 성공한 것으로 판단하지 않는다.
- 실패한 seed 및 checkpoints도 모두 남겨 보고한다. 유리한 seed나 checkpoint만 선택하거나 OOD 결과를 보고 population을 다시 구성하지 않는다.
- 개발 panel(quality check)과 본실험의 독립 OOD holdout은 분리한다. OOD holdout을 학습, checkpoint 선정, 비용 설정 또는 품질 calibration에 절대 이용하지 않는다.

## 6. Population 평가

첫 40개 정책이 사전에 정한 조건을 충족하면 다음을 수행한다.

1. 40×40 empirical payoff matrix: 동일 native payoff objective.
2. 각 cell에서 공통 seed를 사용하고 역할을 균형 배분한다. 초기 제안 역할당 20경기, 즉 1,600 ordered cells × 40경기. 실험 비용을 보고 본실험 전 평가 수를 확정한다.
3. Seed pair 평균 및 표준오차를 기록한다. 역방향 cell을 단순 부호반전으로 채우지 않고 실제 평가하거나, 동일 seed/행동-RNG 교환에 따른 antisymmetry를 검증할 수 있는 경우에만 명시적으로 재사용한다.
4. 정책별 payoff profile 거리(L1 또는 L2), 알고리즘 내·간 거리, 상성의 차이 및 비추이적 승패 관계를 파악한다.
5. Heatmap, payoff profile 거리 분포, 알고리즘별 RNN/Random/개발 panel 성적을 저장한다. 거리가 평가 표준오차로 설명 가능한 수준인지도 검토한다.
6. 평가 성능과 전략적 다양성을 확인한 뒤 연구자 승인을 받아 population 규모/반복 수를 확정한다.

PGDM 등의 실제 opponent-selection 및 learner PPO 학습은 이번 변경 범위가 아니다. 추후 모든 선택 알고리즘은 같은 population, 동일 학습 예산과 independent OOD를 사용하도록 기존 실험 protocol에 연결한다.

## 7. 실행, 재개 및 파일 구조

새로운 독립 CLI 또는 모듈을 제공한다. 기존 진행 중인 PPO seed 721에 영향을 주지 않는다. Codex는 실제 구현한 명령을 제출하고 아래와 같은 기능을 동일하게 지원한다.

- 개별 method/seed pilot 실행
- 10개 run의 manifest와 seed list 생성
- 각 run 중단/재개(알고리즘 optimizer state, RNG, archive, 누적 step 등 포함)
- 중복 실행 방지 및 output overwrite 금지
- 진행상황/status, elapsed time, steps/sec, estimated remaining time
- manifest 검증 및 승인된 40-policy population export
- 공통 payoff matrix 및 다양성 보고서

정확한 replay/resume 검증에 실패하면 동일 state 복원을 지원하지 않는다고 명시하고 atomic checkpoint restart 범위를 보고한다. 중단했다가 처음부터 학습하면서 기존 누적 step을 이어서 표시하지 않는다.

    results/slimevolley-multi-algorithm/
      pilot/
        <method>/seed-.../
      population-000/
        plan.json
        <method>/seed-.../
          run.json
          checkpoints/
          resume/
          evaluations/
          videos/
        population_manifest.json
        payoff/
          game.npz
          episodes.csv
          cells.csv
        report/
          quality.csv
          payoff_heatmap.png
          profile_distances.csv
          diversity_summary.json

Manifest에는 method, training seed, checkpoint marker 및 실제 environment steps, policy path/hash, source revision, dependency versions, learning hyperparameters, 비용과 quality status를 기록한다.

## 8. 작업 완료 요건

Codex는 다음을 순서대로 수행한다.

1. 현재 SB3 PPO를 건드리지 않고 upstream 5-method implementation audit 작성.
2. CMA-ES 및 cooperative CMA-ES의 실제 원본 source/config 조사. 누락된 값과 재현에 필요한 승인 사항 보고.
3. 공식 알고리즘의 본질적 학습 방식 보존 및 별도 wrapper/adapter/실행 기능 구현.
4. 기존 PPO resume regression, cross-algorithm action/observation/reward, frozen opponent, RNG, checkpoint, MP4, seed 분리 테스트.
5. 작은 smoke budget으로 각 알고리즘의 정상 동작과 실제 파라미터 변경·generation progression을 확인한다. Smoke 완료를 좋은 정책 학습 성공으로 해석하지 않는다.
6. Mac(caffeinate)과 WSL Linux(tmux) 별 개별 pilot 실행 명령, 설치 명령, status, pause/resume 명령 제출.
7. 실제로 검증된 내용과 미검증 사항 및 원본 구현과의 차이 명시.
8. 연구자 승인 전에는 전체 population 생성이나 장기 반복 실험을 실행하지 않는다.

**핵심: 이미 공개된 5가지 학습 방식을 최대한 유지하고, 실험용 통합·검증 코드를 추가한다. 과거의 실패처럼 학습 종료나 finite parameter만 확인하고 40개 정책을 정상 population으로 간주하지 않는다.**
