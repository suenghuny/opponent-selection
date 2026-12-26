# SlimeVolley 단일 PPO1 재현 실험

시드 721 하나만 사용한다. 오른쪽에서 Stable-Baselines3 2.7.1의 PyTorch PPO를 처음부터 학습하고 왼쪽은 SlimeVolley 내장 BaselinePolicy로 고정한다. 별도 학습 상대나 기존 정책 파일을 읽지 않는다. 기존 자체 PPO, PSRO, PGDM, population 경로를 호출하지 않는다.

## 기준과 비교

기준은 [SlimeVolley train_ppo.py](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/training_scripts/train_ppo.py), Stable-Baselines 2.10.2 배포본의 [PPO1](https://stable-baselines.readthedocs.io/en/master/_modules/stable_baselines/ppo1/pposgd_simple.html), [MlpPolicy](https://github.com/hill-a/stable-baselines/blob/master/stable_baselines/common/policies.py), [초기화](https://github.com/hill-a/stable-baselines/blob/master/stable_baselines/common/tf_layers.py), [MpiAdam](https://github.com/hill-a/stable-baselines/blob/master/stable_baselines/common/mpi_adam.py)이다. 구현은 [SB3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/ppo/ppo.html)의 수집, GAE, 목적 함수, 역전파, 미니배치 갱신을 사용한다. 차이를 맞춘 부분은 [algorithms/sb3_ppo.py](algorithms/sb3_ppo.py)에 모았다.

| 항목 | 공식 단일 CPU PPO1 | 이번 SB3 설정과 차이 |
|---|---|---|
| 환경 | SlimeVolley-v0, 12차원, 득점 − 실점 | 동일한 네이티브 시뮬레이터와 보상. 3개 이진 버튼, shaping 없음 |
| 정책과 가치망 | 서로 독립인 64×64 Tanh MLP | 동일. 공유하는 Flatten에는 학습 가중치가 없다. 학습에 쓰이지 않는 SB2의 q 출력은 생략 |
| 행동 | 독립 Bernoulli 3개, log 확률 합 | 동일. 학습은 샘플링, 평가와 영상은 확률을 반올림 |
| 초기화 | 표준정규 행렬의 SVD 직교 초기화 | SB3 기본 QR을 끄고 NumPy SVD로 TF와 같은 입력×출력 순서로 생성한 뒤 전치. 은닉층 gain √2, 가치 1, 정책 0.01, bias 0 |
| Rollout / batch / epochs | 4,096 / 64 / 10 | 동일. 단일 환경, rollout당 Adam 640회 |
| GAE | γ 0.99, λ 0.95 | 동일. 생명 소진과 3,000스텝 종료는 bootstrap 0, rollout 절단은 V로 bootstrap |
| Advantage | rollout 전체 평균과 모집단 표준편차로 정규화 | SB3의 미니배치별 정규화를 끄고 returns 계산 이후 전체에 1회 적용. 분산이 0이거나 비정상이면 중단 |
| Loss | clipped surrogate + 1.0 × 가치 MSE − 0.0 × entropy | SB3의 기본 vf_coef 0.5를 1로 변경. value clipping, KL 조기 종료 없음 |
| Gradient | norm 제한 없음 | SB3의 기본 0.5를 무한대로 설정 |
| Adam | MpiAdam, β₁ 0.9, β₂ 0.999, ε 0.00001 | 한 프로세스라 MPI 평균 생략. torch.optim.Adam의 ε를 업데이트마다 환산 |
| 학습률 / policy clip | 0.0003 / 0.2에 같은 선형 계수 적용 | SB3 기본 고정값 대신 rollout **시작** 시점의 동일 계수 사용 |
| 평가 | 25만마다 1,000경기, 학습 환경 공유 | 요청에 따라 50만마다 별도 RNN 1,000경기, 체크포인트와 전체 경기 영상 저장 |

### 계산 차이

- 공식 학습 예산 T는 20,000,000이다. 수집 직전 누적 learner step을 s라 하면 두 스케줄의 배율은 max(0, 1 − s/T)다. SB3는 수집 직후 progress를 계산하므로 4,096을 뺀 값으로 보정한다. 첫 갱신은 0.0003과 0.2를 사용한다. 중단 목표나 재개 시점으로 T를 다시 설정하지 않는다. 공식 구현처럼 마지막 rollout을 완료하면 20,000,768스텝이 된다.
- MpiAdam은 보정 전 √v에 ε를 더한다. PyTorch는 보정 후 √v̂에 더하므로 업데이트 번호 t가 1부터 시작할 때 eps = 0.00001 / √(1 − 0.999ᵗ)로 지정한다. 단일 프로세스에서 수식은 같아도 부동소수점 연산 순서가 다를 수 있다.
- 공식 PPO1은 이전 정책을 복사해 학습 배치의 log 확률을 다시 계산한다. SB3는 수집할 때 저장한 log 확률을 쓴다. PPO1 runner가 rollout 경계에서 교체 전 정책으로 다음 첫 행동을 미리 뽑는 동작은 재현하지 않았다. SB3는 업데이트 후 새 정책으로 뽑는다. 미니배치 셔플 순서, TF와 PyTorch의 샘플링 RNG도 다르다.
- 공식 스크립트는 환경만 721로 시드한다. 이번에는 재현을 위해 Python·NumPy·Torch에도 721을 적용한다. 설치된 Gym 0.26.2 위에서 [Gym 0.19의 시드 변환](https://github.com/openai/gym/blob/0.19.0/gym/utils/seeding.py)을 적용하고 Gymnasium API로 감싼다. 훈련 중 기본 RNN의 reset 동작은 원본을 따른다. 평가에서는 각 경기마다 새 RNN과 환경을 만들고 seed 0~999를 사용한다. 최대 32개 경기의 결정적 정책 추론을 묶는다. 단일 경기 영상은 별도 고정 seed 30001로 녹화하며 평가 점수에 합산하지 않는다.
- 공식 스크립트는 EvalCallback에 학습 환경을 넘긴다. 이번에는 학습 경기를 유지하고 평가 전후의 난수 상태도 복원한다. 학습 상대는 모든 구간에서 같은 내장 RNN이다. 공식 가중치와 동일한 수치 궤적이나 성능을 보장하지 않는다.

## 설치와 검증

프로젝트 루트와 Python 3.10 기준이다. SB2 및 TensorFlow 전용 환경과 분리한다.

```bash
source .venv/bin/activate
python -m pip install -r requirements-sb3-ppo.txt
python -m pip check
python -m unittest discover -s tests -p test_sb3_ppo.py -v
```

이 작업 공간에는 아래 첫 실행 결과가 이미 있다. 새 환경에서만 빈 출력 경로로 시작한다.

```bash
out=results/sb3-ppo/seed-721
python -u -m experiments.sb3_ppo --output "$out" --stop-at 500000
```

Ctrl+C 또는 SIGTERM은 다음 안전한 환경 스텝에서 저장 후 종료한다. 평가 중에는 해당 평가와 녹화가 끝날 때까지 기다린다. 강제 종료 시 마지막 latest.json을 기준으로 복구한다. --stop-at은 절대 환경 스텝이다. 다음 예시는 100만에서 멈춘 이 작업 공간의 재개 명령이다.

```bash
python -u -m experiments.sb3_ppo --output results/sb3-ppo/seed-721 --resume --stop-at 1500000
```

--stop-at을 생략하면 공식 예산까지 진행한다. 신규 실행은 기존 폴더를 덮어쓰지 않는다. 파일 잠금으로 동시 쓰기를 막는다.

### 복구 방식과 산출물

- run.json에 버전과 소스 해시, latest.json에 마지막 체크포인트를 기록한다. step 폴더의 model.zip에는 SB3의 정책, 가치망, Adam 상태가 저장된다. 모델 ZIP만으로는 학습을 정확히 재개할 수 없다. rollout.pkl과 메타데이터를 함께 보존한다. pickle 및 SB3 ZIP은 신뢰할 수 있는 자체 실행 파일만 사용한다.
- 매 50만 스텝은 rollout 도중일 수 있다. 예를 들어 500,000스텝의 정책은 499,712까지 학습했다. 마지막 288스텝은 다음 갱신에 들어간다. rollout 시작 시점의 네이티브 경기·RNN·관측·난수 상태를 복원해 SB3가 미완료 수집분을 다시 채운다. 재생은 학습 예산에 중복 합산하지 않는다. 저장 당시의 관측값, RNN 출력, 생명, 경기 시간, Torch 난수 서명을 대조한다. 코드·패키지·체크포인트 해시나 재생 서명이 다르면 중단한다.
- 정기 저장 폴더에 episodes.csv, summary.json, vs_rnn.mp4가 추가된다. 요약 저장 전에 평가가 중단되면 재개 시 다시 평가한다. 오른쪽 노란 선수가 SB3이고 왼쪽 파란 선수가 내장 RNN이다.

## 단일 학습 검증 결과

macOS ARM64, Python 3.10.21, PyTorch 2.14.1, SB3 2.7.1, Gymnasium 1.2.3, NumPy 2.2.6에서 시드 721 하나로 검증했다. 6,000과 500,000에서 실제로 프로세스를 종료하고 재개했다. 1,000,000에서 멈춘 뒤 저장 상태를 다시 불러와 576스텝 재생 서명을 확인했다. 편의상 첫 중단 지점인 6,000의 모델도 같은 패널로 사후 평가했다.

| 환경 스텝 | 업데이트에 반영된 스텝 | 평균 ± 표준편차 | 승 / 무 / 패 | 평균 길이 |
|---:|---:|---:|---:|---:|
| 6,000 | 4,096 | −4.847 ± 0.407 | 0 / 0 / 1,000 | 572.65 |
| 500,000 | 499,712 | −4.741 ± 0.553 | 0 / 0 / 1,000 | 1,607.94 |
| 1,000,000 | 999,424 | −1.855 ± 1.521 | 46 / 143 / 811 | 2,952.28 |

50만에서 100만까지 평균이 2.886점 개선됐다. 내장 상대에 대한 평균 우위는 확인되지 않았다. 단일 시드의 중간 결과이며 2,000만 학습을 완료하지 않았다. [50만 스텝](results/sb3-ppo/seed-721/step-00500000/summary.json)과 [100만 스텝](results/sb3-ppo/seed-721/step-01000000/summary.json) 각각의 CSV와 MP4를 검증했다.

공식 Gym 0.19 관측, 초기화·스케줄·손실 설정, MpiAdam 수식, 재개 비교 테스트 4개를 통과했다. 같은 6,000스텝 스냅샷에서 10,200까지 진행하는 두 경로 중 하나를 6,057에서 추가 중단한 뒤 정책과 Adam 상태가 정확히 일치했다. 저장본을 이용해 테스트하려면 아래 명령을 사용한다.

```bash
SB3_CHECKPOINT=results/sb3-ppo/seed-721/step-00006000 python -m unittest discover -s tests -p test_sb3_ppo.py -v
```
