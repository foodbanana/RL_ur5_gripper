# 학습된 정책 정리: 선생 · 증류 · 학생, 주기, 입력 · 출력 (2026-11-30)

다른 세션에서 읽기 위한 요약. 레포 `drone_grasp_rl`(브랜치 `feat/grasp-task`), Isaac Lab 3.0 + RSL-RL 5.5, PhysX 기준.
작업: UR5 + RH-P12-RN 그리퍼 + 손목 D435i가 떠 있는 Iris 드론을 아래에서 잡음. 베이스는 고정, Husky(레일), Stewart(닫힌 고리).
자세한 실험 기록은 `docs/moving_base_and_student.md`(1~17절), 보상·판정은 `docs/rl_design.md`.

> 2026-12-23: Husky 에셋(`bases/husky/`, `mounted/ur5_on_husky_rail.usda`, `build_husky_rail_usd.py`)과 Husky 태스크 3개
> (`-UR5-Husky`, `-Husky-Record`, `-Husky-Student`), `mdp.HuskyMotion`은 v2에서 쓰지 않아 삭제했다. 이 문서의 Husky 정책·태스크 이름은 기록으로 남긴다.
> 다시 필요하면 커밋 `f665cae`에서 되살린다.

```
                 ┌──────────────────────────── 선생 (PPO) ────────────────────────────┐
 시뮬레이터 ──▶ │ policy 입력: 실물 가능 정보 + 특권 정보(정확한 드론 상태·접촉력·base 상태) │ ──▶ 행동 7
                 └──────────────────────────────┬──────────────────────────────────────┘
                                                │ 증류 (선생 고정, 학생 행동으로 환경 진행, 선생 행동을 정답으로 회귀)
                 ┌──────────────────────────────▼──────────────────────────────────────┐
 실물 센서 ───▶ │ 학생: 마커 학생(숫자) 또는 이미지 학생(RGB-D + 숫자), 과거 N스텝         │ ──▶ 행동 7
                 └─────────────────────────────────────────────────────────────────────┘
```

## 1. 주기

| 항목 | 값 | 코드 |
|---|---|---|
| 물리 | 120 Hz | `grasp_env_cfg.py` (`SIM_DT`, decimation 4) |
| **정책** | **30 Hz** (에피소드 12 s = 360스텝) | 같은 곳 |
| 팔 관절 목표 | 정책 목표를 120 Hz로 보간 | `mdp/actions.py` `InterpolatedRelativeJointPositionAction` |
| 모캡 드론 자세 모델 (선생) | 100 Hz 샘플, 지연 20 ms | `mdp/observations.py` `mocap_drone_pose_b` |
| ArUco 마커 모델 (학생) | 30 Hz 프레임, 지연 45 ms + 프레임 나이 | `config/ur5/camera.py` `marker_drone_pose_b` |
| 손목 RGB-D (이미지 학생) | 30 Hz, 128×96 | `config/ur5/env_cfg.py` `_setup_image_student` |
| Stewart · Husky · 드론 움직임 | 120 Hz, 정책과 무관(행동 차원 0) | `mdp/base_motion.py`, 드론 hover 제어기 |
| 미래 움직임 예측기 (B4) | 30 Hz, 학생 입력 계산 중에 실행 | `mdp/base_motion.py` `stewart_predicted_future` |

## 2. 출력: 모든 정책 공통 7개

| 출력 | 개수 | 처리 |
|---|---|---|
| 팔 관절 목표 변화량 | 6 | [-1, 1] × `max_step` 0.05 rad/스텝, 지연 0~1스텝, 평활화 0.5. 잡는 점 25 cm 안에서 **드론 기준 TCP 상대 속도 제한**(최대 0.5 m/s, Jacobian + 감쇠 최소제곱, 최소 0.1배). 잡은 뒤 유지 |
| 그리퍼 열기/닫기 | 1 | 이진 명령, 속도 프로파일로 닫음, 한 번 닫으면 유지(latch) |

- Stewart 학생의 감속 계산은 실물 값만 씀: 드론 속도 = 마커 추정(EMA), 잡는 점 거리 = 마지막 마커 측정, base 속도 = 다리 엔코더 FK.
  마커 측정이 0.2 s 넘게 오래되면 닫기 전 · 5 cm 밖에서 ×0.3 (규칙 V9, `stale_*` 설정)

## 3. 선생 (PPO, 관측 그룹 `policy`, 1스텝만)

| 입력 | 개수 | 고정 | Husky | Stewart |
|---|---|---|---|---|
| 팔 관절 각도 · 속도 (균등 잡음 0.002 rad, 0.02 rad/s) | 6 + 6 | ✓ | ✓ | ✓ |
| 그리퍼 각도 | 1 | ✓ | ✓ | ✓ |
| TCP 위치 (robot base 기준) | 3 | ✓ | ✓ | ✓ |
| 드론 자세 (모캡 모델: 지연, 잡음 1 mm / 0.3°, 에피소드별 보정 오차, 끊김) | 7 | ✓ | ✓ | ✓ |
| 직전 행동 | 7 | ✓ | ✓ | ✓ |
| 🔒 드론 정확한 위치 · 자세 · 속도(×5) · TCP 기준 드론 위치(×10) | 3 + 4 + 6 + 3 | ✓ | ✓ | ✓ |
| 🔒 손가락 접촉력 (×0.05) | 4 | ✓ | ✓ | ✓ |
| 닫기 명령 상태 | 1 | ✓ | ✓ | ✓ |
| 🔒 잡힘 감지 | 1 | ✓ | ✓ | ✓ |
| base IMU (각속도 3 + 비력 3, 잡음 포함) | 6 | | ✓ | ✓ |
| 🔒 base 상태 (선속도 3 · 각속도 3 · 시작 위치 대비 변위 3 · 기울기 3) | 12 | | | ✓ |
| **합계** | | **52** | **58** | **70** |

- 🔒 = 시뮬레이터에서만 얻는 특권 정보. 좌표는 robot base(`robot_mount`) 기준
- critic 추가 입력 (`critic` 그룹, 17): 드론 정확한 위치 3 · 자세 4 · 선속도 3 · 각속도 3 · 접촉력 4 (critic 입력 = policy + critic)
- 신경망: MLP, 입력 정규화 사용 (`agents/rsl_rl_ppo_cfg.py`)

| 선생 | 태스크 | 체크포인트 | 성공률 (256회 × seed 2, mid hover) |
|---|---|---|---|
| `try28f` 고정 | `DroneGraspRl-Grasp-UR5` | `logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-10-35_try28f_fixed_markerview/model_20096.pt` | 97.7 % |
| `try28h` Husky | `DroneGraspRl-Grasp-UR5-Husky` | `logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-11-01_try28h_husky_markerview/model_22594.pt` | 96.1 % |
| `try28s` Stewart | `DroneGraspRl-Grasp-UR5-Stewart` | `logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-08-35_try28s_stewart_markerview/model_44088.pt` | small 96.7 / mid 98.0 / big 87.5 % |

## 4. 증류 (선생 → 학생)

| 항목 | 값 |
|---|---|
| 알고리즘 | RSL-RL `DistillationRunner`: 학생이 직접 행동해 환경을 진행하고(DAgger 방식), 고정된 선생의 행동을 정답으로 회귀 |
| 관측 연결 | `obs_groups`: 선생 ← `policy`, 학생 ← `student` (이미지 학생: `student_proprio` + `student_image`) |
| 학생 신경망 | 마커: MLP 256-128-64. 이미지: CNN 16-32-64-64(평균 풀링) + MLP 256-128-64. 입력 정규화 사용 |
| 학습 | 1500 iteration(이미지 3000), 학습률 1e-4. 마커 1024 env, 이미지 256 env × `gradient_length` 2 |
| 학습 조건 | Stewart 움직임 최대 크기(`base_motion.params.initial=1.0`), 학습 중 긴 마커 공백 없음(`blackout_rate=0.0`) |
| 설정 | `agents/rsl_rl_distillation_cfg.py` (`DistillationRunnerCfg`, `ImageDistillationRunnerCfg`) |
| 체크포인트 불러오기 | `--checkpoint <선생 .pt>`로 선생을 넣고 학생은 처음부터 |

## 5. 학생

### 마커 학생 (`student` 그룹, 한 스텝 입력 × 기록 길이를 펼쳐서 MLP에 넣음)

| 입력 | 개수 | 고정 | Husky | Stewart |
|---|---|---|---|---|
| 팔 관절 각도 · 속도, 그리퍼, TCP 위치 | 6 + 6 + 1 + 3 | ✓ | ✓ | ✓ |
| **ArUco 마커 드론 자세** (위치 3 + 자세 4 + 측정 나이 1) | 8 | ✓ | ✓ | ✓ |
| 직전 행동, 닫기 명령 상태 | 7 + 1 | ✓ | ✓ | ✓ |
| base IMU | 6 | | ✓ | ✓ |
| Stewart FK (다리 엔코더 → 윗판 자세 6 + 변화율 6, ×5) | 12 | | | ✓ |
| (B4만) 예측한 미래 윗판 자세 (0.1 / 0.2 / 0.3 / 0.5 / 1.0 s × 6, ×5) | 30 | | | B4 |
| **한 스텝** | | 32 | 38 | 50 (B4 80) |
| 기록 길이 | | 3 | 3 | **10** |
| **전체 입력** | | 96 | 114 | 500 (B4 800) |

- 마커 모델: 마커 네 모서리가 이미지 안 + 마커가 카메라를 75° 안으로 향함 + 손가락 시각 메시로 가림 판정, 검출 잡음(거리² / 마커 크기),
  지연 45 ms, 보정 오차. 안 보이면 마지막 값을 유지하고 나이가 커짐. 평가 기본 조건은 긴 공백(0.2~1 s)을 초당 1 %로 추가
- B4 예측기 `mdp.BaseMotionPredictor`: 과거 60스텝(2 s) × 18(FK 자세 · 변화율 ×5, base IMU) → MLP 512-256 → 30.
  마지막 FK 변화율의 등속 외삽 + 신경망 보정. 지도 학습으로 따로 학습한 뒤 고정(`scripts/collect_base_motion.py`,
  `scripts/train_base_motion_predictor.py`). 모델 `outputs/base_motion/predictor_h60.pt`(git 밖)

| 학생 | 선생 | 태스크 | 체크포인트 | 성공률 |
|---|---|---|---|---|
| `s2` 고정 | 예전 선생 (증류 후 PPO 미세조정) | `DroneGraspRl-Grasp-UR5-Student` | `logs/rsl_rl/drone_grasp_ur5_student/2026-11-21_07-44-05_s2_rl_finetune/model_999.pt` | 93.8 % |
| `hs3` Husky | 예전 선생 (증류 후 PPO 미세조정) | `DroneGraspRl-Grasp-UR5-Husky-Student` | `logs/rsl_rl/drone_grasp_ur5_student/2026-11-23_02-07-05_hs3_husky_mounted/model_1598.pt` | 93.3 % |
| `ss8b` Stewart | `try28s` | `DroneGraspRl-Grasp-UR5-Stewart-Student` | `logs/rsl_rl/drone_grasp_ur5_student/2026-11-26_01-09-54_ss8b_t28s_noblackout/model_1499.pt` (seed 7: `2026-11-28_02-16-59_ss8b_seed7`) | 아래 표 |
| **B4** Stewart | `try28s` | `DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student` | `logs/rsl_rl/drone_grasp_ur5_student/2026-11-28_02-12-59_b4_t28s_predfuture/model_1499.pt` (seed 7: `2026-11-28_02-14-59_b4_t28s_predfuture_seed7`) | 아래 표 |

Stewart 마커 학생 (mid hover, 256회 × 평가 seed 2, 학습 seed 2개 평균, 긴 공백 없음 / 기본 조건)

| 학생 | small | mid | big |
|---|---|---|---|
| `ss8b` (미래 정보 없음) | 90.5 / 83.6 | 88.1 / 80.3 | 69.3 / 55.9 |
| **B4** (예측한 미래) | **94.0 / 87.8** | **92.5 / 85.2** | **79.7 / 65.7** |

### 이미지 학생 (`student_proprio` + `student_image`)

| 입력 | 고정 `is1` | Stewart `is3` |
|---|---|---|
| 손목 RGB-D 4×96×128 (RGB 3 + depth 1, 현재 1장) | ✓ | ✓ |
| 숫자 입력 = 마커 학생 입력에서 마커 드론 자세(8) 제외 | 24 × 3 = 72 | 42 × 10 = 420 |
| 이미지 잡음 (밝기 · 흐림 · 센서 잡음 · 가림 · depth 잡음과 구멍) 커리큘럼 | ✓ | ✓ |
| 시각 랜덤화 (조명 · 색 · 재질) | ✓ | ✓ |

| 학생 | 태스크 | 체크포인트 | 성공률 |
|---|---|---|---|
| `is1` 고정 | `DroneGraspRl-Grasp-UR5-ImageStudent` | `logs/rsl_rl/drone_grasp_ur5_image_student/2026-11-24_12-14-19_is1_fixed_t20b/model_2999.pt` | 90.6 % |
| `is3` Stewart | `DroneGraspRl-Grasp-UR5-Stewart-ImageStudent` | `logs/rsl_rl/drone_grasp_ur5_image_student/2026-11-25_18-41-41_is3_stewart_t28s_noise/model_2999.pt` | 잡음 0: 88.3 / 82.8 / 60.9 %, 잡음 최대: 68.8 / 61.7 / 42.2 % |

## 6. 실행 예

```bash
cd drone_grasp_rl
# 선생 평가
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py --task DroneGraspRl-Grasp-UR5-Stewart \
    --checkpoint <선생 .pt> --num_envs 256 --seed 0 --hover mid --base_preset big
# 학생 평가 (증류 체크포인트)
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py \
    --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --agent rsl_rl_distillation_cfg_entry_point \
    --checkpoint <학생 .pt> --num_envs 256 --seed 0 --hover mid --base_preset big --student_history 10
# 증류 학습
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
    --task DroneGraspRl-Grasp-UR5-Stewart-Student --num_envs 1024 --max_iterations 1500 --checkpoint <선생 .pt> \
    env.curriculum.base_motion.params.initial=1.0 env.observations.student.history_length=10 \
    env.observations.student.drone_pose.params.blackout_rate=0.0 agent.run_name=<이름>
```

## 7. 참고

- 선생 입력을 늘려 이어서 학습할 때: `scripts/expand_policy_inputs.py --new_stats <측정 통계>` 필수(오래 학습한 정규화기는 새 입력에 적응하지 않음)
- 학생끼리 비교할 때는 학습 seed 2개 이상(학습 seed만 달라도 1~7 %p 차이)
- 체크포인트(`logs/`)와 예측기(`outputs/`)는 git에 없음 → 이 PC에만 있음
