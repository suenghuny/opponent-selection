# Historical Self-Play Population Generation — Implementation Specification

## 1. 목적 및 범위

SlimeVolley에서 경기 능력이 검증된 다양한 PPO 정책을 Historical Self-Play로 생성한다. 기존 PSRO production-v2에서 생성된 정책은 이번 실험의 학습·평가·population에 사용하지 않는다.

- 이번 작업은 **코드 수정 및 검증**이다. 장시간 학습은 연구자가 원격 컴퓨터에서 직접 실행한다.
- Sumo Ants는 이번 작업에 포함하지 않는다.
- 기존 PSRO, PGDM, selection, baseline, OOD 평가 코드와 기존 결과를 변경하거나 삭제하지 않는다.
- 새 실험은 독립적인 CLI, config, 결과 경로로 분리한다. 기존 코드의 공통 PPO 기능은 재사용할 수 있으나 기존 동작을 바꾸지 않는다.
- 현재 저장소의 `algorithms/deep_ppo.py`에는 `self_play=True`가 존재하지만, 이는 경기 시작 시 최신 자기 정책의 복사본을 상대로 하는 방식이다. 아래에서 요구하는 **과거 checkpoint 전체를 대상으로 하는 Historical Self-Play**와 구분한다.

## 2. 학습 방식

### 2.1 학습 대상

독립 학습 run마다 무작위 초기화된 PPO actor-critic 하나를 생성한다.

- 상태: SlimeVolley의 native 12차원 상태 관측.
- 행동: native 3개 binary action (forward, backward, jump).
- 보상: native 득점 − 실점. Survival bonus나 추가 reward shaping을 사용하지 않는다.
- PPO actor, critic, optimizer는 최초에 한 번 초기화하고 500만 learner environment steps 동안 연속적으로 업데이트한다.
- Checkpoint 저장 시 모델이나 optimizer를 초기화하지 않는다.
- 양쪽 역할을 번갈아 학습하되, 학습 대상 기준 observation, action, reward의 방향을 일관되게 처리한다.
- 학습 상대는 frozen policy이며 학습시키지 않는다.

### 2.2 학습 상대

step 0에서 초기 actor를 복사하여 상대 정책 archive A에 넣는다. 이후 250,000 learner steps마다 갱신된 actor를 복사하여 A에 추가한다.

매 경기 시작 시 archive A의 정책 중 하나를 균등 확률로 샘플링한다.

    P(opponent = policy_i | archive A) = 1 / |A|

선택된 상대 정책은 해당 경기의 종료까지 고정한다. 학습 도중 archive가 갱신되더라도 진행 중인 경기의 상대를 교체하지 않는다.

- 초기 상대: 자기 자신의 step 0 frozen policy.
- 이후 상대: 자기 자신의 모든 과거 frozen checkpoint (step 0 포함).
- 다른 seed의 학습 정책, 내장 RNN, Random은 학습 상대 archive에 포함하지 않는다. 내장 RNN과 Random은 독립적인 성능 측정에만 사용한다.
- Nash equilibrium, PSRO, PFSP, PGDM을 이 population 생성 단계에서 사용하지 않는다.

예시:

| 학습 구간 | 학습 상대 후보 |
|---|---|
| 0–250,000 | P0 |
| 250,000–500,000 | P0, P250k |
| 500,000–750,000 | P0, P250k, P500k |
| ... | 그 시점까지 저장한 모든 checkpoint |

학습 대상만 update하고, archive 내 정책의 가중치는 절대 변경하지 않는다.

## 3. 학습 예산 및 PPO 초기 설정

| 항목 | 값 |
|---|---:|
| 총 learner environment steps/run | 5,000,000 |
| Archive checkpoint 간격 | 250,000 |
| MP4 및 중간 평가 간격 | 500,000 |
| 네트워크 | 기존 64×64 Tanh MLP actor-critic |
| Learning rate | 3e-4 |
| Gamma | 1.0 |
| GAE lambda | 0.95 |
| Rollout length | 1,000 |
| Minibatch size | 100 |
| PPO update epochs | 4 |
| PPO clip | 0.2 |
| Value coefficient | 0.5 |
| Entropy coefficient | 0.01 |
| Gradient norm limit | 0.5 |

위 PPO 설정은 시작점이지 성능이 검증된 설정이 아니다. 기존 rollout=1024 대신 1000을 사용하여 250,000 및 500,000 step 경계에서 정확하게 checkpoint를 저장한다. Exploration을 위해 entropy coefficient를 기존 0에서 0.01로 설정한다. 별도 config에만 적용한다.

학습 중 관측값, 행동, 보상, log probability, value, advantage, gradient가 유한한지 검증한다. 학습/평가 policy inference 간 일치 여부, 역할 반전, native 보상 부호, terminal 및 timeout GAE 처리도 검증한다.

환경 step 예산은 learner가 경험한 step만 센다. 평가 및 영상 생성 step과 시간은 별도 집계한다.

## 4. Checkpoint 추출

각 run의 저장 checkpoint는 0, 250k, 500k, ..., 5M이다. 모든 checkpoint는 학습 상대 archive에 사용하며 파일로도 보관한다.

논문용 후보 정책은 **사전에 고정된 마지막 10개 checkpoint**로 한다.

    2.75M, 3.00M, 3.25M, 3.50M, 3.75M,
    4.00M, 4.25M, 4.50M, 4.75M, 5.00M

초기 0~2.5M checkpoints는 학습용 archive에만 남기고 population 후보에서 제외한다. 평가 결과를 보면서 유리한 checkpoint만 임의 선택하지 않는다.

두 원격 컴퓨터에서 각각 독립 학습 10회:

| 구분 | 컴퓨터 A | 컴퓨터 B |
|---|---|---|
| Run seeds | 1–10 | 11–20 |
| 독립 run 수 | 10 | 10 |
| 후보 정책/run | 10 | 10 |
| 후보 정책 총수 | 100 | 100 |
| 최초 시험 run | seed 1 | seed 11 |

최종 후보는 총 200개 정책이다. 이는 200개가 모두 충분한 경기 능력을 가진다는 의미가 아니다. 한 run에서 10개 checkpoint를 얻는 것이므로 독립적인 200개 학습 run으로 취급하지 않는다.

최종 opponent population의 크기 및 여러 run의 checkpoint를 묶는 규칙은 별도 결정한다. 특히 기존 40-policy population 및 K=20 실험에 그대로 매핑하지 않는다. 사용자 승인 전까지 selection 실험은 시작하지 않는다.

## 5. 평가 및 자동 영상 저장 (필수)

### 5.1 독립 평가 상대

1. SlimeVolley 내장 RNN (공식 `BaselinePolicy`)
2. Random policy (native 6개 유효 행동에서 균등 샘플링)
3. 해당 run의 고정된 step 0 초기 PPO 정책

세 상대 모두 학습 seed와 독립적인 고정 평가 seed 목록으로 평가한다. 평가 양쪽 역할을 동일한 수로 배분한다. RNN의 recurrent state를 매 경기 독립적으로 초기화한다. 평가 시 모델은 frozen 상태이고 학습 simulator, optimizer, RNG 및 상대 archive를 변경하지 않는다.

확률 정책은 stochastic evaluation을 기본으로 하고 평가 seed로 재현한다. 학습 과정에서 한번도 사용하지 않은 별도의 최종 평가 seed 목록을 사용한다.

### 5.2 수치 평가

- Step 0: 세 상대 각각 20경기(역할별 10경기)로 초기 성능 기록.
- 500,000 learner steps마다: 동일한 중간 평가 seed 목록으로 상대별 20경기씩, 총 60경기 평가.
- 5,000,000 steps: 중간 평가와 별도로 독립 최종 seed를 사용하여 상대별 100경기(역할별 50경기) 평가.
- 본실험용 population 편입 전: 사전 지정된 10개 후보 checkpoint 모두 독립 평가를 수행한다. 최종 평가 자료는 학습에 사용하지 않는다.
- 평균 native payoff, 승/무/패 비율, payoff 표준편차, 경기 길이, 득점/실점을 기록한다. RNN 평가값은 Random 평가값과 섞지 않는다.

CSV에는 run seed, learner step, opponent, episode seed, role, payoff, win, draw, loss, length, 평가 단계가 포함되어야 한다. 요약 테이블과 학습곡선도 자동 저장한다. 중간 평가 결과는 모니터링이며 학습 checkpoint 선택의 근거로 임의 활용하지 않는다.

### 5.3 MP4 경기 영상

**500,000 learner steps마다 3개 MP4를 자동으로 저장한다.**

| 파일 | 경기 |
|---|---|
| `vs_rnn.mp4` | 현재 policy vs 내장 RNN |
| `vs_random.mp4` | 현재 policy vs Random |
| `vs_initial.mp4` | 현재 policy vs step 0 policy |

- 0.5M, 1.0M, ..., 5.0M에서 저장한다. run당 30개, 20개 run 전체에서 600개 MP4 예상.
- 상대별 사전 고정한 video seed 1개로 전체 경기(시작~종료)를 녹화한다. 유리한 경기만 고르거나 편집하지 않는다. 정량 평가는 별도로 다수 경기에서 계산한다.
- 학습 정책과 상대를 색과 라벨로 구분한다. 학습 정책은 영상에서 오른쪽에 고정하고 그 사실을 표시한다.
- 영상에 run seed, 학습 step, 상대 종류, 실시간 득점·실점, 경기 종료 결과를 표시한다.
- Ubuntu/WSL headless 환경에서 GUI 창 없이 생성한다. MP4 코덱 또는 렌더링 실패는 명확하게 보고하고 누락을 숨기지 않는다.
- 영상 녹화를 위해 상태 관측 모드를 픽셀 관측으로 변경하지 않는다. 모델에는 계속 12차원 상태를 입력하고 화면 렌더링만 별도로 수행한다.
- 샘플 영상의 재생 여부, 선수 위치, 득점 방향, 표시 점수를 검증하는 smoke test를 작성한다.

## 6. 학습 성공 판정 및 중단 조건

첫 번째 run(seed 1 및 seed 11) 외에 다른 seed는 자동 실행하지 않는다. 두 시험 run의 중간 결과와 영상을 보고 장시간 실험을 승인해야 한다.

다음은 본실험 진행 전 검토할 **사전 제안 기준**이다. 숫자는 학습 성공을 보장하지 않으며, 연구자의 승인을 받아 training 시작 전에 확정한다.

- Random 상대: 최종 독립 평가 100경기에서 평균 payoff ≥ +2.0 및 승률 ≥ 70%.
- 내장 RNN 상대: 동일한 최종 평가 seed 목록에서 step 0 정책을 다시 평가하여 비교한다. 최종 평균 payoff ≥ −2.0 및 초기 대비 평균 payoff 개선 ≥ +1.0.
- 영상을 통해 공에 대한 추적, 이동·점프, 실제 반구와 득점이 관찰되어야 한다. 단순 생존이나 무작위 운동을 정상 학습으로 판정하지 않는다.
- 최초 두 시험 run 모두에 대해 결과를 확인한다. 학습 실패를 숨기거나 특정 성공 seed만 보고하지 않는다.
- 500k 단위 평가에서 학습이 계속 개선되지 않거나 비정상 플레이가 관찰되면 연구자가 일시 중단할 수 있게 한다. NaN/Inf, 비정상 보상·행동, 상대 archive mutation 등은 즉시 실패 처리한다.
- 실패 시 20개 run을 시작하지 않는다. PPO 구현, state scaling, exploration, 학습 신호, random self-play bootstrap 자체의 한계를 검토한다. 필요하면 내장 RNN 상대 별도 학습 진단을 제안하되 자동으로 training protocol을 바꾸지 않는다.

최종 후보 정책의 실패 결과도 모두 보고한다. 사전에 확정한 기준을 적용하여 후보를 평가하고, 편입 기준 미달 시 해당 run 및 checkpoint의 상태를 명시한다. 성공 seed/checkpoint를 선택적으로 제거·추가하거나 임의로 교체하지 않는다. 최종 population 구성 및 본실험 재개는 연구자 승인 이후에만 진행한다.

## 7. 실행·저장 및 복구

기존 CLI와 분리된 새 CLI를 구현한다. 아래 명령은 **Codex가 구현하고 실제 테스트해야 할 목표 인터페이스**이며 아직 구현되어 있다고 가정하지 않는다.

    python -u main.py historical-self-play train \
      --game slimevolley --config configs/historical-self-play-slimevolley.json \
      --seed 1 --output results/historical-self-play/slimevolley

    python -u main.py historical-self-play status \
      --output results/historical-self-play/slimevolley

    python -u main.py historical-self-play evaluate \
      --config configs/historical-self-play-slimevolley.json \
      --seed 1 --output results/historical-self-play/slimevolley

컴퓨터 B의 시험 run에서는 --seed 11을 사용한다. config에 승인된 seed 목록을 두고 동일 seed가 중복 실행되지 않도록 한다.

파일 구조 예시:

    results/historical-self-play/slimevolley/
      seed-001/
        manifest.json
        checkpoints/
          step-0000000.npz
          step-0250000.npz
          ...
          step-5000000.npz
        resume/
        training.csv
        evaluations/
          episodes.csv
          summary.csv
          learning_curve.png
        videos/
          step-0500000/
            vs_rnn.mp4
            vs_random.mp4
            vs_initial.mp4
          ...
        population_candidates.json

- Step 0부터 각 checkpoint 저장 시 actor hash, 실제 learner step, seed, 상대 archive 목록 기록.
- Checkpoint는 원자적으로 저장한다. 중간 종료 후 재개 시 actor, critic, Adam optimizer, RNG, archive 및 학습 step을 복원한다. 활성 경기 상태도 복원하거나 동일한 seed와 action 기록을 재생하여 복원할 수 있도록 한다. 동일 상태 복원이 불가능하면 명시적으로 실패하고 재현 가능한 재시작 방식을 문서화한다. 조용히 처음부터 학습하거나 step을 부풀리지 않는다.
- 저장할 때마다 진행상황을 stdout에 flush한다. 최근 학습 step, 실행 시간, steps/s, 예상 남은 시간, archive 크기, 최근 평가값을 출력한다.
- 매 seed마다 config, Git commit, Python 및 라이브러리 버전, actor hash, evaluation seed 목록을 기록한다.
- 기존 결과 폴더에 덮어쓰지 않는다. 고정 config나 코드 버전이 달라지면 기존 run과 섞지 않는다.

## 8. Codex 작업 및 검증 체크리스트

1. 기존 PPO 및 SlimeVolley wrapper를 검토하고 오류가 있으면 보고 및 테스트를 작성한다.
2. Historical Self-Play용 독립 archive 및 학습 루프를 구현한다. 기존 self-play와 PSRO 동작은 보존한다.
3. 정확한 checkpoint 경계, frozen archive 불변성, 균등 상대 샘플링, 역할 반전 및 PPO 연속 학습을 검증한다.
4. Independent evaluator 및 headless MP4 writer, 학습곡선, 진행 로그를 구현한다.
5. 작은 step budget 및 짧은 checkpoint 간격을 사용하는 별도 smoke config로 자동 테스트한다. 두 개 checkpoint 이상 생성, archive 갱신, resume, 평가 CSV, 재생 가능한 MP4, status 확인까지 검증한다.
6. Smoke test의 성공을 정책 학습 성공과 동일시하지 않는다.
7. 변경 파일, 테스트 명령 및 실제 결과, 필요한 설치 패키지, 두 원격 컴퓨터의 시험 run 명령, 중단/재개 명령을 연구자에게 제출한다.
8. **500만 step 학습, 20개 seed 자동 반복, population 본실험은 실행하지 않는다.** 연구자가 원격 컴퓨터에서 seed 1/11 시험 run부터 실행한다.
