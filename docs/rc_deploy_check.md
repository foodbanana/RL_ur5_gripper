# 조종기 배포 관찰 모드 검증 체크리스트

Radiolink 조종기로 드론을 직접 날리면서, 배포된 policy가 어떻게 반응하는지 보는 모드(`scripts/rc_deploy.py`)의 검증 순서.

- **1차 (조종기 연결 가능해지면)**: 아래 1~3단계로 이 컨트롤러 자체를 검증한다.
- **2차 (policy 결정 후)**: 4단계로 그 policy를 이 컨트롤러로 검증한다.

PX4 SITL 빌드와 `uv sync --extra px4`는 `INSTALL.md` 6장 참고.

<br>

## 0. 흐름 한눈에

| 단계 | 하는 일 | 화면 출력 |
| --- | --- | --- |
| 이륙 | 자동 (팔 정지, 약 20 s) | `[rc_deploy] ready. Center the sticks ...` |
| 인계 | 스틱 4개 모두 중앙 | `handed over to the transmitter (PX4 position mode)` |
| 비행 | 조종기로 원하는 위치로 이동, 놓으면 그 자리 hold | |
| **Z** | policy 시작 (Isaac Sim 창에 포커스) | `deploy: policy started` |
| **X** | 잡았다고 판단하면 모터 정지 → 2.5 s 판정 | `episode N ended: held` 등 |
| 리셋 | 자동. 조종권은 offboard로 회수 → 스틱 중앙 → Z | |

에피소드가 끝나는 경우: X(`held` / `slip` / `dropped`, 그리퍼가 열린 채 X면 `killed_open`), 스틱을 놓고 hold 중 팔이 드론을
10 cm 이상 밀면 `drone_knocked`(스틱을 움직이는 축은 판정 안 함), `--episode_s`(기본 120 s) 경과 시 `time_out`.

<br>

## 1. 하드웨어 없이 (매번 먼저)

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/check_px4_rc.py
```

- [ ] `11/11 passed` (인계, 스틱 방향 4축, 스틱 끝까지 밀 때 기울기, 신호 끊김, 재인계, Z/X, 리셋 후 재인계)
- 다른 드론은 `--drone spry_plus` 또는 `--drone mavic3`를 붙인다 (3단계도 같음).

<br>

## 2. 조종기 입력만 (시뮬레이션 없이)

Pico를 USB에 꽂고 (`dialout` 그룹 필요):

```bash
ls /dev/serial/by-id/                                   # Pico 포트 이름
uv run --extra px4 python -m drone_grasp_rl.px4.rc --watch [--port /dev/serial/by-id/...]
```

- [ ] 값이 계속 갱신된다 (`age` 0.0x s)
- [ ] 스틱 중앙에서 3~6번 값이 약 1000 (보정값: `src/drone_grasp_rl/px4/rc.py`의 `DEFAULT_RC`)
- [ ] 조종기를 끄면 1·2번 값(신호 끊김 플래그)이 0이 아니게 된다

중앙값이 크게 다르면 `DEFAULT_RC`의 `center`를 고친다. 어긋나 있으면 인계 조건(±0.1)을 통과하지 못한다.
Pico가 바뀌어 포트 이름이 다르면 이후 명령에 `--rc_port`를 붙인다.

<br>

## 3. 컨트롤러 검증 (1차)

아무 체크포인트로 실행:

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/rc_deploy.py \
    --checkpoint logs/rsl_rl/drone_grasp_ur5/<run>/model_<n>.pt --viz kit
```

SPRY+ / Mavic 3로 하려면 `--drone spry_plus` 또는 `--drone mavic3`를 붙인다. 추력 값은 추정값이고
(`src/drone_grasp_rl/tasks/grasp/drone_flight.py`), policy는 Iris로 학습한 것이라 잡기는 잘 안 될 수 있다.

- [ ] 이륙 후 스틱 중앙에서 인계된다 (치우쳐 있으면 `sticks not centered (축 이름)` 출력)
- [ ] 방향: 오른쪽 스틱 위 = 앞, 오른쪽 = 오른쪽, 왼쪽 스틱 위 = 상승, 오른쪽 = 시계 방향 yaw
- [ ] 스틱을 놓으면 그 자리에서 멈춘다 (튀거나 흘러가지 않음)
- [ ] 10 s마다 나오는 `real-time factor`가 1 근처 (많이 낮으면 반응이 슬로모션)
- [ ] Z를 누르기 전에는 팔이 움직이지 않고, Z를 누르면 움직인다
- [ ] 그리퍼가 열린 채로 X → `killed_open`, 리셋 후 다시 인계된다
- [ ] 조종기를 끄면 그 자리에서 hold하고 (`back to offboard hold`), 켜고 스틱을 중앙에 두면 다시 인계된다

키가 안 먹으면 다른 터미널에서 `python scripts/drone_cmd.py deploy` / `kill`로 대신할 수 있다.

<br>

## 4. policy 검증 (2차, policy 결정 후)

3단계 명령에 결정된 체크포인트를 넣고 실행. 상황별로 몇 번씩 시도해 본다.

| 상황 | 하는 일 | 볼 것 |
| --- | --- | --- |
| 기본 | 리셋 위치에서 바로 Z | 학습 때처럼 잡는가 |
| 위치 바꾸기 | 앞뒤·좌우·높이를 바꿔 놓고 Z | 작업 공간 가장자리에서도 잡는가 |
| 접근 중 이동 | Z 후 팔이 다가올 때 천천히 움직임 | 따라가는가, 드론을 치지 않는가 |
| yaw 바꾸기 | 드론을 돌려 놓고 Z | 방향이 달라도 잡는가 |
| 잡은 뒤 | 잡힌 것을 보고 X | `held`가 나오는가 (`slip` / `dropped`이면 hold가 약함) |

- 결과는 터미널의 `episode N ended: ...`와 마지막 줄의 누적 결과로 본다.
- 매 step 기록: `outputs/px4/<시간>/rc_deploy.csv` (스틱, PX4 모드, 드론과 hold 위치, 밀린 거리 `knock_dist`,
  TCP 거리, 손가락 힘, 판정 단계, 이벤트). 이상한 에피소드가 있으면 이 파일을 확인한다.

<br>

## 주의할 점

- 스틱을 움직이는 동안에는 `drone_knocked`를 판정하지 않는다. 그 사이에 팔이 드론을 쳐도 CSV의 `knock_dist`에만 남는다.
- hold 중에도 PX4 hover 흔들림 때문에 기준점에서 15~30 mm 떨어져 있다 (10 cm 기준과는 여유가 있음).
- 스틱이 중앙에 있으면 리셋 직후 바로 다시 인계된다.
- 기본은 CPU 실행이다 (1 env는 GPU에서 실제보다 약 3배 느림). GUI를 켜면 더 느려질 수 있다.
- 시뮬레이션 안의 PX4 비행이지 실물 비행은 아니다. 실물 배포 전 단계의 관찰용이다.
- vrx_ws Gazebo PX4와 같은 포트(4560, 14540/14580, 14600)를 쓴다. 둘을 동시에 켜면 `Address already in use`로
  멈추므로 Gazebo를 끄고 실행한다.
- 프로펠러는 모터가 도는 동안 천천히 돌고, 이륙 전과 X 뒤에는 멈춘다 (화면 표시만, 물리 영향 없음). Iris(프로펠러 메시가 충돌체)와
  이 PC의 Mavic 3 메시 버전(프로펠러가 몸체 메시에 붙어 있음)은 돌지 않는다. Mavic 3를 조각 버전으로 보려면
  `--drone_usd src/drone_grasp_rl/assets/data/drones/mavic3/mavic3.usda`를 붙인다.
- 조종기로 넘길 때 수평 가속 1 m/s², jerk 4 m/s³로 낮춘다 (`src/drone_grasp_rl/px4/rc.py`의 `handover_params`). 스틱 끝까지
  좌우 전환해도 기울기 약 10° (PX4 기본값은 18°). 반응이 굼뜨다 싶으면 이 값을 올린다.
- SPRY+ / Mavic 3는 yaw가 느리다 (PX4 yaw 속도 30°/s 제한: 반토크가 작아 빠른 yaw에서 모터가 포화되고 드론이 떠오름).
