# SlimeVolley 5종 실험 실행 안내

[원본 조사와 차이](MULTI_ALGORITHM_AUDIT.md) · [설계 명세](MULTI_ALGORITHM_POPULATION.md)

## 설치

저장소 루트에서 CPython 3.10을 사용한다. 기존 SB3 환경에서 빠진 패키지는 cma 4.4.0이다. seed 721 실행 환경을 보존하려면 파일럿 전용 가상환경을 사용한다. WSL에서는 리눅스 파일시스템과 tmux를 권장한다. OpenCV 공유 라이브러리가 없으면 libgl1과 libglib2.0-0을 설치한다.

```bash
python3.10 -m venv "$HOME/venvs/slime-multi"
source "$HOME/venvs/slime-multi/bin/activate"
python -m pip install -r requirements-multi-algorithm.txt
python -m pip check
export SLIME_UPSTREAM="$HOME/slimevolleygym-8ac2243"
git clone https://github.com/hardmaru/slimevolleygym.git "$SLIME_UPSTREAM"
git -C "$SLIME_UPSTREAM" checkout --detach 8ac22434fc5a587a3395311f7854aeda17d10303
python -m unittest discover -s tests -p test_multi_algorithm.py -v
```

이미 해당 고정본이 있으면 git clone을 생략한다. 공식 ZIP에서 숫자 배열만 읽어 추론하며 TF나 기존 자체 PPO를 호출하지 않는다. 공개 정책의 SHA-256을 검사한다.

```bash
python -m experiments.multi_algorithm benchmark cma --upstream "$SLIME_UPSTREAM"
python -m experiments.multi_algorithm --output results/multi-check smoke ppo-selfplay --stop-at 4600
python -m experiments.multi_algorithm --output results/multi-check smoke ppo-selfplay --resume
```

## 첫 파일럿

아래 명령은 하나씩 선택해서 실행한다. 같은 시드로 두 컴퓨터에서 중복 실행하지 않는다. 기본 출력은 results/slimevolley-multi-algorithm이다. 다른 경로는 서브명령 앞에 --output으로 지정한다. 기본 파일럿 시드는 표 순서대로 10000~10004다. 별도 시드는 --seed 10000~19999, 스모크는 20000~29999 범위만 허용한다.

| 방법 | 기본 파일럿 예산 | 첫 검토 | 학습 단위 |
|---|---:|---:|---|
| ppo | 5,000,000 | 500,000 | 환경 스텝, 20M 선형 스케줄 |
| cma | 10 | 10 | 세대, 32개체 × 8경기 |
| ga-selfplay | 1,500 | 1,500 | 토너먼트, 내부 128개체 |
| cma-selfplay | 1 | 1 | 세대, 384개체 × 16경기 |
| ppo-selfplay | 5,000,000 | 500,000 | 환경 스텝, 1B 선형 스케줄 |

일반 CMA의 training CSV에서 fitness와 record는 득실에 경기 길이 × 0.01을 더한 평균이다. 3,000스텝 무승부의 학습 보상은 30이고, 모니터·영상·최종 성능·payoff matrix 점수는 0이다. 아래 기존 스모크 기록은 보너스 도입 전 결과다. 이전 실행은 보존하고 새 출력 경로에서 시작한다.

GA/CMA 기본값은 비용 측정용 임시 상한이다. 계속 학습할 계획이면 처음부터 --budget으로 더 큰 상한을 지정하고 --stop-at에서 일시 중단한다. 재개할 때도 같은 --budget을 명시한다. 완료한 run은 연장하지 않는다. 승격은 PPO self-play에서만 10만마다 100경기, 우측 learner의 확률적 평균 득실이 0.5를 초과할 때다. 현재 경기는 그대로 유지한다.

### macOS

```bash
caffeinate -i python -u -m experiments.multi_algorithm pilot ppo --stop-at 500000
caffeinate -i python -u -m experiments.multi_algorithm pilot cma
caffeinate -i python -u -m experiments.multi_algorithm pilot ga-selfplay
caffeinate -i python -u -m experiments.multi_algorithm pilot cma-selfplay
caffeinate -i python -u -m experiments.multi_algorithm pilot ppo-selfplay --stop-at 500000
```

### WSL Linux

활성화한 가상환경의 Python 절대 경로를 넘긴다. tmux attach -t slime-ppo로 연결하고 Ctrl+B 다음 D로 분리한다.

```bash
tmux new-session -d -s slime-ppo "$VIRTUAL_ENV/bin/python -u -m experiments.multi_algorithm pilot ppo --stop-at 500000"
tmux new-session -d -s slime-cma "$VIRTUAL_ENV/bin/python -u -m experiments.multi_algorithm pilot cma"
tmux new-session -d -s slime-ga "$VIRTUAL_ENV/bin/python -u -m experiments.multi_algorithm pilot ga-selfplay"
tmux new-session -d -s slime-coop "$VIRTUAL_ENV/bin/python -u -m experiments.multi_algorithm pilot cma-selfplay"
tmux new-session -d -s slime-sp "$VIRTUAL_ENV/bin/python -u -m experiments.multi_algorithm pilot ppo-selfplay --stop-at 500000"
```

### 확인 및 복구

```bash
python -m experiments.multi_algorithm status
python -u -m experiments.multi_algorithm pilot ppo --resume --stop-at 1000000
python -u -m experiments.multi_algorithm pilot ppo-selfplay --resume --stop-at 1000000
python -u -m experiments.multi_algorithm pilot cma --resume
python -m experiments.multi_algorithm quality --run results/slimevolley-multi-algorithm/pilot/ppo/seed-10000 --upstream "$SLIME_UPSTREAM"
```

- Ctrl+C 또는 SIGTERM은 다음 안전한 스텝, 토너먼트 또는 세대 경계에서 중단한다. 실행 중이던 평가나 세대가 길면 저장까지 시간이 걸린다. SIGKILL 뒤에는 마지막 status.json만 신뢰한다. 최초 저장 이전에 중단되면 새 경로에서 다시 시작한다.
- status는 마지막 저장 시점의 값이다. seconds는 중단 시간을 제외한 실행 시간, cpu_seconds는 프로세스 CPU 시간이다. steps는 훈련 상호작용, games는 완료된 경기 수다. 승격·모니터·영상 비용은 promotion_steps, evaluation_steps, video_steps로 구분한다. GA/CMA는 training 폴더에 단위별 기록을 남긴다. CMA의 내부 기록 측정도 훈련 비용에 포함한다.
- 폴더 전체를 보존한다. 원자적으로 교대 저장하는 restart 파일과 status.json을 사용한다. PPO는 해당 rollout 시작 시점의 환경·RNG를 복원하고 이전 승격을 다시 적용해 체크포인트까지 재생한다. GA는 개체와 연승, CMA는 pycma 상태와 기록까지 보존한다. 체크포인트 해시, Git 커밋, 소스, 패키지 버전이 달라지면 재개하지 않는다. 신뢰하는 로컬 ZIP과 pickle만 사용한다.
- 50만 환경 스텝 경계에서 각 상대당 10쌍의 좌우 경기와 전체 MP4를 저장한다. GA/CMA는 단위 종료 시점에 검사한다. 한 세대에서 여러 경계를 지나면 같은 세대의 영상을 중복 생성하지 않는다. 첫 경계에 못 미친 파일럿은 마지막에 한 번 측정한다. CMA는 25세대 이전에는 현재 분포 평균을 참고용으로만 기록한다.
- 우측 TRAIN이 체크포인트다. 3번째 영상의 상대는 GA의 직전 토너먼트 왼쪽 정책, 협력형의 평가 정책 복제본, PPO self-play의 다음 경기용 최신 챔피언 또는 3비트 Random이다. 학습/승격과 별개로 공통 비교는 결정적으로 수행한다. Random 평가 상대는 6개 유효 행동 균등 표본이다. quality는 마지막 파일럿 정책을 RNN, Random, 공개 PPO·GA·CMA와 각각 100경기 평가한다. 승격, 모니터, 영상, 품질, 행렬에 각각 100억 단위로 분리한 seed 영역을 쓴다. OOD 데이터는 읽지 않는다.

## 본실험 승인 절차

생성한 [초안](results/slimevolley-multi-algorithm/population-000/plan.json)은 승인되지 않았다. 새 경로에서 초안을 만들 때만 첫 명령을 사용한다. index별로 10개 연속 시드를 예약한다. 0번의 A는 1000000부터 짝수 5개, B는 1000001부터 홀수 5개다. 두 컴퓨터에 동일한 계획과 승인 해시를 복사한다.

```bash
python -m experiments.multi_algorithm plan --index 0
```

연구자가 pilot 비용과 성능을 검토한 후에만 plan.json의 budget 열을 같은 방식끼리 동일하게 입력한다. Random 평균 +2 이상 및 승률 70% 이상, 품질 50쌍, 행렬 20쌍은 수정 가능한 제안값이다. 다음 명령은 각각 승인 시점에만 사용한다.

```bash
python -m experiments.multi_algorithm approve --index 0 --confirmed
python -m experiments.multi_algorithm train ppo --machine A --index 0
python -m experiments.multi_algorithm train ppo --machine B --index 0
```

train은 명시한 방법과 컴퓨터의 한 run만 실행한다. 재개는 --resume을 붙인다. 10개 폴더를 한 곳에 모은 후 다음 단계를 별도로 승인한다.

```bash
python -m experiments.multi_algorithm export --index 0 --confirmed --upstream "$SLIME_UPSTREAM"
python -m experiments.multi_algorithm matrix --index 0 --confirmed
```

- 70/80/90/100%를 올림한 고정 경계에서 PPO learner, GA 연승 보유자, CMA 최고 기록 평균을 사용한다. export는 후보를 가리키는 manifest를 생성한다. 40개의 품질 평가 중 중복, 기록 누락 또는 Random 미달이 하나라도 있으면 report/review.json에 전체 결과를 남기고 내보내기를 차단한다. 교체하지 않는다.
- 개발 패널 20,000경기와 별도로 행렬은 1,600개 ordered cell에 기본 40경기씩 총 64,000경기다. 두 단계 모두 완료된 정책 또는 cell을 캐시하므로 중단 후 같은 명령으로 이어간다. 방향별로 직접 계산한다. game.npz에 payoff, se, paired, ids가 있다. 표준오차는 같은 seed의 좌우 평균을 표본으로 계산한다.
- profile_distances.csv는 두 행의 L2 거리와 동일 seed 차이의 표준오차 벡터 크기를 비교한다. above_noise는 기술적 지표로 유의성 검정이 아니다. 양방향 승패 부호가 일치하는 3자 순환을 기록한다. 히트맵과 거리 분포는 한 PNG에 저장한다. 결과 검토 전 selection은 실행하지 않는다.

## 이번 로컬 검증

macOS ARM64 Python 3.10에서 신규 테스트 6개, 기존 SB3 회귀 4개, pip check가 통과했다. seed 721의 run.json과 현재 provenance가 일치했다. 기존 6,000스텝 저장본을 임시 폴더에 복사해 재개 테스트를 수행했다. 사용자가 첨부한 200만 스텝의 −0.882는 기존 개발용 학습 결과로 분리했다.

| 방법 | smoke 진행 | 실제 훈련 환경 스텝 | 훈련 경기 | 평가 스텝 | 영상 스텝 | MP4 |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 9,000 steps | 9,000 | 14 | 2,162 | 1,011 | 2 |
| 일반 CMA | 3세대 | 14,275 | 24 | 2,223 | 827 | 2 |
| GA | 12토너먼트 | 8,077 | 12 | 2,057 | 1,479 | 3 |
| 협력 CMA | 3세대 | 14,813 | 24 | 2,196 | 1,434 | 3 |
| PPO self-play | 9,000 steps | 9,000 | 14 | 2,197 | 1,460 | 3 |

[스모크 결과](results/multi-smoke-verified/smoke)에서 CMA는 4개체×1경기, 매 세대 평균 재평가를 사용했다. 모니터는 9,000스텝 기준 상대별 1쌍으로 축소했다. PPO self-play의 4,500스텝 간격 2경기 승격 검사는 첫 평균 +2.0에서 승격, 다음 +0.5에서 보류했다. 승격 비용은 별도다. 다섯 방식에서 연속 실행과 재개 실행의 최종 정책 해시가 일치했다. GA 내부 집단과 CMA 분포 평균이 실제로 바뀌었으나 기록 보유자는 반복될 수 있다. 영상 13개를 디코딩하고 예상 프레임 수를 검사했다.

| 공개 정책 | 공식 보고 평균 | 이번 평균 ± 표준편차 |
|---|---:|---:|
| PPO | +1.377 | +1.402 ± 1.149 |
| CMA | +1.148 | +1.112 ± 1.048 |
| GA self-play | +0.353 | +0.371 ± 0.733 |
| 협력 CMA | −0.071 | −0.018 ± 0.834 |
| PPO self-play | −0.371 | −0.402 ± 1.065 |

공개 비교는 [eval_agents.py](https://github.com/hardmaru/slimevolleygym/blob/8ac22434fc5a587a3395311f7854aeda17d10303/eval_agents.py)의 721~1720, 오른쪽 공개 정책, 지속된 왼쪽 RNN 및 첫 관측 공유를 따랐다. 이전 eval_ppo.py의 0~999와 다르다. PPO1은 ZIP의 정책망만 NumPy로 추론했다. TF와 수치 동일성을 보장하지 않는다. [GA·CMA 원시 자료](results/multi-benchmark)와 [PPO 계열 재검증 자료](results/multi-benchmark-verified)를 구분한다. [5×5 개발용 교차 평가](results/multi-benchmark-verified/development-cross/report/payoff_heatmap.png)는 cell당 2쌍으로 총 100경기다. 비용 및 입출력 검사 목적이며 다양성 판정 근거로 쓰지 않는다.

실제 파일럿 예산과 40정책 내보내기, 40×40 행렬, WSL 환경은 아직 검증하지 않았다. 학습 성공 여부는 별도 파일럿 검토가 필요하다.
