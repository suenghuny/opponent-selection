# SlimeVolley Historical Self-Play 실행 안내

저장소 루트에서 Python 3.10을 사용한다. 두 컴퓨터의 코드와 패키지 버전을 맞추고 각 컴퓨터의 별도 로컬 디스크에 저장한다. 단일 CPU 스레드로 실행하며 GUI가 필요 없다. Ubuntu/WSL에서 OpenCV가 공유 라이브러리를 찾지 못하면 libgl1과 libglib2.0-0 설치 여부를 확인한다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[exp2]' -r requirements-historical-self-play.txt
python -m pip check
python -m unittest discover -s tests -p 'test_historical_self_play.py' -v
```

설치에는 Git이 필요하다. 프로젝트 기본 패키지에 SciPy, Gym 0.26.2, OpenCV 4.12.0.88, 고정 커밋의 slimevolleygym을 추가한다. 기존 deep-rl 환경에 이 패키지가 있으면 그대로 사용할 수 있다. Gym의 유지보수 경고가 출력될 수 있다. 테스트 6개가 모두 통과해야 한다. 특히 MP4 인코딩과 디코딩이 가능한지 원격 환경에서도 확인한다.

## 시험 학습

연구자가 설정 파일의 proposed_thresholds 및 영상 검토 기준을 확정한 뒤 실행한다. 두 컴퓨터에서 공통으로 아래 변수를 설정한다.

```bash
cfg=configs/historical-self-play-slimevolley.json
out=results/historical-self-play/slimevolley
```

컴퓨터 A에서만 실행한다.

```bash
seed=1
python -u main.py historical-self-play train --game slimevolley --config "$cfg" --seed "$seed" --output "$out" --stop-at 500000
```

컴퓨터 B에서만 실행한다.

```bash
seed=11
python -u main.py historical-self-play train --game slimevolley --config "$cfg" --seed "$seed" --output "$out" --stop-at 500000
```

첫 50만 스텝의 평가와 영상 3개 저장 후 멈춘다. 첫 실행에서 `--stop-at 500000`을 생략하면 해당 시드 하나가 500만 스텝까지 진행된다. 아래 명령은 각 컴퓨터에서 위와 동일한 cfg, out, seed를 설정한 상태로 사용한다.

```bash
python -u main.py historical-self-play status --output "$out"
python -u main.py historical-self-play train --game slimevolley --config "$cfg" --seed "$seed" --output "$out" --resume --stop-at 1000000
python -u main.py historical-self-play train --game slimevolley --config "$cfg" --seed "$seed" --output "$out" --resume
```

각 재개 명령은 영상 검토 후 개별 실행한다. 계속 일시 중단하려면 다음 절대 스텝을 25만 단위로 지정한다. Ctrl+C로 중단하면 마지막 manifest.json에 기록된 체크포인트 이후의 미저장 학습은 재개 시 다시 계산한다. 표시되는 ETA는 학습 시간 기준이다. status는 마지막 저장 기록을 보여 준다.

`--resume`은 모델, Adam, 난수 상태와 전체 archive를 복원하고 진행 중이던 경기의 양측 행동을 재생한다. 기존 파일의 해시, 설정, Git 커밋, 관련 소스, 패키지 버전 또는 재생 관측값 불일치 시 중단한다. 원래 환경과 파일을 복원할 수 없거나 최초 manifest 저장 전에 중단되었다면 기존 경로를 보존하고 새 out에서 같은 seed로 처음부터 시작한다. 동시에 같은 seed 폴더에 쓰지 않는다.

## 평가와 판독

500만 스텝에서 중간 평가와 별도로 마지막 10개 후보의 최종 평가와 초기 정책의 RNN 재평가를 자동 수행한다. 아래 명령은 학습이 500만 스텝에 도달한 후 사용할 수 있다. 이미 완료한 평가와 영상은 해시를 검증해 재사용하고 미완료 작업을 수행한 뒤 표와 그래프를 다시 생성한다.

```bash
python -u main.py historical-self-play evaluate --config "$cfg" --seed "$seed" --output "$out"
```

- seed-001 또는 seed-011의 manifest.json에서 학습, 평가, 영상별 시간과 스텝을 확인한다. training.csv는 rollout별 기록이다. 종료와 3,000스텝 제한 모두 해당 경기의 보상 합산이 끝나므로 bootstrap은 0이다.
- evaluations/episodes.csv와 summary.csv의 monitor 및 final을 구분한다. 정상 완료 시 시드당 중간 660경기와 최종 3,100경기다. learning_curve.png는 중간 평가만 표시한다.
- videos 아래 각 MP4에서 오른쪽 청록색 PPO의 추적, 이동, 점프, 반구와 득점을 검토한다. 점수는 각 선수 옆에 표시되며 마지막 결과는 PPO 기준이다.
- population_candidates.json에는 제안 수치 기준 미달 항목을 포함해 모든 후보가 남는다. 두 시험 결과와 영상을 모두 검토한다. 후보 편입, 다른 시드 실행 및 selection은 자동으로 진행하지 않는다.
