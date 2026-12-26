# SlimeVolley 공식 PPO1 재현

이 실험은 별도 프로세스에서 Stable-Baselines 2.10.2의 PPO1과 MlpPolicy를 실행한다. 기존 자체 PPO, PyTorch, PSRO 정책을 불러오지 않는다. 실행 순서는 공개 모델 확인, 짧은 동작 검사, 일반 PPO 학습 검토, self-play 검토, 승인된 후보 추출이다.

## 설치

프로젝트 루트에서 별도의 CPython 3.10 가상환경을 사용한다. 아래는 Ubuntu x86_64 및 macOS ARM64용 구성이다. 실제 검증한 호스트는 macOS ARM64다. Ubuntu에서는 Git, python3.10-venv, libgl1, libglib2.0-0이 필요할 수 있다. MPI 프로세스는 하나만 사용한다.

```bash
python3.10 -m venv "$HOME/venvs/slime-ppo1"
source "$HOME/venvs/slime-ppo1/bin/activate"
python -m pip install pip==24.0 setuptools==65.5.0 wheel==0.37.1
export SLIME_UPSTREAM="$HOME/slimevolleygym-8ac2243"
git clone https://github.com/hardmaru/slimevolleygym.git "$SLIME_UPSTREAM"
git -C "$SLIME_UPSTREAM" checkout --detach 8ac22434fc5a587a3395311f7854aeda17d10303
python -m pip install --no-build-isolation -r requirements-official-ppo.txt
python -m pip install --no-deps --no-build-isolation stable-baselines==2.10.2 "$SLIME_UPSTREAM"
python -m pip check
```

Gym 0.19의 오래된 패키지 메타데이터 때문에 설치 도구 버전을 고정한다. PPO1에 필요한 패키지는 명시적으로 설치하고 Atari 등 불필요한 extra는 제외한다. 기존 프로젝트의 Gym 0.26과 NumPy 2 환경에 중복 설치하지 않는다.

공식 SB2는 TensorFlow 1.x를 사용한다. 이 구성은 Python 3.10과 Apple Silicon에서 TensorFlow 2.15.0의 compat.v1로 TF1 그래프를 실행한다. experiments/sb2_runtime.py가 SB2를 import할 때만 tensorflow와 contrib 이름을 연결한다. 패키지의 다른 알고리즘이 import하는 contrib.layers에는 tf-slim을 사용한다. PPO1 학습, 최적화, 추론 코드는 설치된 SB2를 그대로 쓴다. TF 1.15 전용 분기도 있지만 해당 환경의 수치 일치 및 Linux 실행은 검증하지 않았다. Gym은 옛 reset/step API와 난수 생성을 유지한다.

## 1. 공개 모델과 설치 확인

```bash
out=results/official-ppo-reproduction
python -u -m experiments.official_ppo pretrained --mode ppo --upstream "$SLIME_UPSTREAM" --output "$out/pretrained"
python -u -m experiments.official_ppo pretrained --mode selfplay --upstream "$SLIME_UPSTREAM" --output "$out/pretrained-sp"
python -m unittest discover -s tests -p 'test_official_ppo.py' -v
```

공식 [eval_ppo.py](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/eval_ppo.py)와 같이 같은 환경에서 seed 0~999로 재설정하고 오른쪽에서 deterministic=True로 내장 RNN과 대결한다. 공식 환경의 reset은 내장 RNN을 새로 만들지 않으므로 경기 순서도 유지한다. 공개 ZIP과 시뮬레이터의 SHA-256을 검사하며 과거 Gym의 직렬화 객체는 같은 MlpPolicy와 현 환경의 관측·행동 공간으로 지정한다. 결과는 episodes.csv, summary.json, runtime.json에 저장한다. vs_rnn.mp4는 별도 seed 30001의 전체 경기다.

공개 일반 PPO는 96코어 MPI로 학습한 모델이다. [공식 보고](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/TRAINING.md)의 평균은 +1.377, self-play 144세대는 −0.371이다. 이것을 단일 CPU 재학습의 보장값으로 사용하지 않는다.

## 2. 짧은 동작 검사

```bash
python -u -m experiments.official_ppo smoke --mode ppo --upstream "$SLIME_UPSTREAM" --output "$out/smoke-ppo"
python -u -m experiments.official_ppo smoke --mode selfplay --upstream "$SLIME_UPSTREAM" --output "$out/smoke-sp"
```

각 8,192스텝, 4,096스텝마다 2경기, 영상은 8,192스텝에서 저장한다. 총 학습 길이가 짧으므로 선형 스케줄도 압축된다. actor 파라미터 변경, 유한성, ZIP 재로딩, 영상 디코딩을 검사한다. smoke는 후보로 사용할 수 없다.

## 3. 연구자 실행용 장기 학습

```bash
python -u -m experiments.official_ppo train --mode ppo --upstream "$SLIME_UPSTREAM" --output "$out/train-ppo"
```

일반 PPO의 내장 RNN 상대 성적과 움직임을 검토한 뒤 별도로 실행한다.

```bash
python -u -m experiments.official_ppo train --mode selfplay --upstream "$SLIME_UPSTREAM" --output "$out/train-selfplay"
```

| 항목 | [일반 PPO](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/training_scripts/train_ppo.py) | [Self-play](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/training_scripts/train_ppo_selfplay.py) |
|---|---|---|
| 환경 시드 | 721 | 17 |
| 목표 스텝 | 20,000,000 | 1,000,000,000 |
| 학습 상대 | 내장 RNN | 초기 MultiBinary(3) 무작위, 이후 최신 챔피언 |
| 공식 평가 | 250,000마다 1,000경기, 결정적 | 100,000마다 100경기, 확률적 |
| 저장 | 최고 평균 보상 | 평균이 0.5를 초과할 때 새 세대 |

두 경로 모두 원본과 같이 환경만 seed한다. PPO 모델 초기화와 정책 샘플링은 실행마다 달라질 수 있다. PPO1의 rollout 4096, clip 0.2, entropy 0, epochs 10, 학습률 0.0003, minibatch 64, gamma 0.99, lambda 0.95, linear를 사용한다. 내장 환경의 기본 보상을 유지한다. self-play는 원본 클래스와 callback을 직접 import하고 저장 위치만 분리한다.

공식 EvalCallback은 원본과 동일하게 학습 환경을 공유하므로 평가 시 진행 중이던 경기를 reset할 수 있다. 공식 evaluations.npz의 시점은 PPO1이 완료한 rollout 기준이다. 추가 모니터는 한 프로세스의 callback 호출 횟수로 정확히 50만 환경 스텝마다 동작한다. 진행 중인 rollout까지 학습한 것처럼 표시하지 않도록 report.json의 step과 updated_steps를 구분한다. 예를 들어 500,000에서 최신 업데이트는 499,712까지다. 종료 시 SB2가 마지막 rollout을 완료하므로 final_model.zip의 실제 스텝은 목표를 약간 넘을 수 있다.

추가 모니터는 별도 모델과 환경에서 내장 RNN과 100경기(seed 10000~10099)를 치른다. 각 step 폴더에 모델, 평가 CSV와 요약, RNN·Random·초기 정책 상대 전체 MP4를 남긴다. 영상은 seed 30001~30003으로 고정하고 오른쪽 노란색이 학습 정책이다. 12차원 상태를 유지하고 공식 게임 좌표를 GUI 없이 그린다. 평가와 영상은 학습 스텝에 합산하지 않는다.

기존 경로를 덮어쓰지 않는다. 중단은 Ctrl+C로 하며 저장 ZIP은 평가용이다. 공식 PPO1 ZIP에는 진행 중인 rollout, MPI Adam과 전체 RNG 상태가 없어 정확한 중단 재개는 지원하지 않는다. 다시 학습할 때 새 출력 경로를 사용한다.

## 4. 검토 이후 후보 추출

공개 모델과 짧은 실행은 새 학습의 성공 근거로 사용하지 않는다. 일반 PPO는 공식 문서의 내장 RNN 상대 1,000경기 평균 양수 도달 여부, self-play는 세대 승격 및 독립 RNN 성적을 검토한다. 영상에서 공 추적, 반구, 이동과 득점을 확인한다.

기존 연구 계획의 275만~500만 구간을 25만 간격으로 보존한다. 원본 학습 길이와 챔피언 교체 방식은 그대로 유지한다. 아래 명령은 연구자가 학습 결과를 확인하고 승인한 경우에만 사용한다.

```bash
python -m experiments.official_population --run "$out/train-selfplay" --output "$out/reviewed-candidates" --confirm-learning
```

중간 평가 및 영상 존재 여부와 후보 해시를 확인하고 고정된 10개 ZIP을 모두 복사한다. 실제 학습 성공 판단은 연구자가 맡는다. 최종 독립 평가, 여러 run을 묶는 방법과 selection은 별도 결정한다.

## 로컬 검증 기록

macOS ARM64, Python 3.10.21, Gym 0.19.0, NumPy 1.23.5, Stable-Baselines 2.10.2, TensorFlow macOS 2.15.0 compat.v1에서 실행했다. pip check와 위 단위 테스트 5개가 통과했다.

| 공개 모델 | 경기 수 | 평균 ± 표준편차 | 승 / 무 / 패 |
|---|---:|---:|---:|
| zoo/ppo/best_model.zip | 1,000 | +1.342 ± 1.149 | 741 / 257 / 2 |
| zoo/ppo_sp/history_00000144.zip | 1,000 | −0.390 ± 1.051 | 149 / 451 / 400 |

결과는 results/official-ppo/pretrained 및 pretrained-sp에 저장했다. 공식 보고와의 차이는 각각 −0.035, −0.019다. 동일한 수치까지 재현되지는 않았으며 차이의 원인은 분리 검증하지 않았다.

두 smoke 경로 모두 8,192스텝 완료 후 actor 변경을 확인했다. 8,192번째 환경 스텝에서 저장된 정책은 첫 4,096스텝의 업데이트를 반영한다. 각각 독립 RNN 2경기 평균은 −5였고 영상 3개씩의 전체 디코딩 및 프레임 수를 검증했다. 이 결과로 정상 학습을 판정하지 않았다. 장기 학습과 population 생성은 실행하지 않았다.
