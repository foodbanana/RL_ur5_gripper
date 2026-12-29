# drone_grasp_rl v2 구조 설계 노트

새 학습 구조 v2를 정하기 전에 정리해 둘 것을 모은 문서다. 목표·에셋·입력 소스(1절), v1 구조(2절), v1에서 나온 문제(3절),
준비할 에셋 값(4절), v2를 생각할 때 쓸 정보(5절), 참고 자료(6절) 순서로 정리한다.

- 이전 이름: `docs/redesign_todo.md` (2026-12-07 ~ 12-09 attnI 구조 검토에서 나온 약점 목록). 그 내용은 3절에 그대로 옮겼다.
- 측정하지 않은 항목은 "미확인", 공개 사양이나 추론에서 온 내용은 [보충]·[해석]으로 표시한다.

<br>

## 1. 현재 목표, 에셋 상황, 입력 정보 소스

### 1.1 한 줄 요약

흔들리는 base(Stewart 플랫폼) 위의 로봇팔이 손목 카메라로 호버링 중인 드론을 보고 그리퍼로 잡는 정책을 강화학습으로 만든다.

| 항목 | 내용 |
|---|---|
| 소속 | KAIST |
| 레포 | `drone_grasp_rl` (브랜치 `feat/grasp-task`) |
| 도구 | Isaac Lab 3.0, Isaac Sim 6.2.0, RSL-RL PPO |
| 시간 설정 | physics 120 Hz, policy 25 Hz 또는 30 Hz, 에피소드 12 s |

**policy 주기**
- 카메라 1대만 쓰면 30 Hz.
- 카메라 2대를 동시에 쓰면 30 Hz 또는 25 Hz. 두 대를 동시에 스트리밍하면 USB 대역폭 등으로 프레임률이 떨어질 수 있어서 25 Hz도 후보로 둔다.
- 25 Hz를 쓸 때 바뀌는 값은 5.4절에 정리했다(decimation, 팔 최대 step 등).

### 1.2 이번 논문의 목표

- **목표**: 실물 로봇에 학생 정책을 올려 드론 파지까지 성공시킨다.
- **범위 밖**: VLA는 쓰지 않는다.
- **미래 계획**: 학생 정책이 안정적으로 잡게 되면 VR 컨트롤러로 드론을 충전함에 넣는 데이터를 만든다.
  그 데이터로 모방학습이나 VLA 파인튜닝을 할 예정이다.

### 1.3 v2 결정 사항

| 항목 | 결정 |
|---|---|
| 학습 방식 | 처음부터 새로 학습하고 바로 v2로 간다. 수렴하지 않으면 v2 안에서 curriculum이나 보상으로 해결한다 |
| 진행 순서 | 선생(입력, 보상, 판정) → 학생(attention 구조) |
| base | Stewart만 쓴다. 고정 base와 Husky는 제외 |
| 드론 모드 | **호버링(default)**: 특정 위치에서 호버링하고 외란이나 사인 흔들림을 준다.<br>**추종**: base에 붙인 ArUco를 드론 카메라로 보고 따라간다 |
| 실물 실험 | 학생 정책으로, 호버링 모드부터 한다 |
| 참고 논문 | ETH "Attention-Based Map Encoding for Learning Generalized Legged Locomotion". 그대로 따르지 않고 영감만 받는다(6절) |

### 1.4 에셋 상황 (다른 세션에서 제작 중)

| 에셋 | v1 | v2 | 상태 |
|---|---|---|---|
| 로봇팔 | UR5 | **RB10** (6자유도), 팔 base는 Stewart 윗판 중심 | 단독 에셋, 손목 합본(마운트 v2 + 그리퍼 + D456) 완료 (§4.1) |
| 그리퍼 | RH-P12-RN(A) | 같은 것을 그대로 장착. 전원만 외부 전원 | 재사용 |
| 손목 카메라 | D435i | **D456(default)** 또는 D435i. RB10 손목 마운트, 10° 기울어짐 | 마운트 v2 설계·합본 완료 (출력 전, §4.1) |
| 드론 | Iris | **SwellPro SPRY+**, **DJI Mavic 3** (실측 기반 새 에셋). ArUco 마커는 크기·위치를 정한 뒤 옵션으로 추가 | 마커 없는 버전 완료 |
| base | Stewart, 고정 base, Husky | **Stewart만** (stable / sim / real 세 버전) | v2 에셋·RB10 합본 탑재 완료 (§4.6) |
| base IMU | 시뮬레이션 IMU | Stewart 윗판의 팔 base 근처, 일정 오프셋에 고정 | 기종 미정 |

**Stewart 버전 (CLI 인자로 선택)**
- `stable`: 정지.
- `sim` (default): 윗판만 있는 것처럼 완벽하게 움직인다. 직선 이동도 가능하다.
- `real`: 실물처럼 IK로 다리를 푼다(v1의 폐루프 IK 모델, `docs/moving_base_and_student.md` 1절).
- 실물 Stewart는 없을 가능성이 높아서 크게 집중하지 않는다.

### 1.5 입력 정보 소스 (센서별)

정책·규칙·판정이 쓸 수 있는 정보를 센서 단위로 정리한다. "실물"은 실물 로봇에서 얻을 수 있는지다.

| 소스 | 주는 정보 | 주기 | 실물 | 비고 |
|---|---|---|---|---|
| 팔 관절 엔코더 (RB10) | 관절 각도·속도 6 + 6, FK로 TCP 자세 | 제어기 주기 | 가능 | 토크·전류도 읽을 수 있는지 확인 필요 |
| 그리퍼 (RH-P12-RN) | 그리퍼 각도, 전류 | 제어기 주기 | 가능 | 전류는 v1에서 쓰지 않음. 잡힘 판정(실물 신호) 후보 |
| 손목 카메라 D456 / D435i | RGB, depth, ArUco 마커 검출 | 30 fps (2대면 낮아질 수 있음) | 가능 | D456 IMU 내장. 가까운 거리 depth는 4.3절 |
| base IMU | 각속도 3 + 비력 3 | 기종에 따름 | 가능 | 팔 base 기준 오프셋, 4.4절 |
| Stewart 다리 엔코더 | 다리 길이 → FK로 윗판 자세·속도 | 미정 | 실물 Stewart가 있을 때만 | `sim` 모드에서는 윗판 상태를 그대로 쓰는 것과 같다 |
| 드론 카메라 (추종 모드) | base ArUco를 보고 드론이 스스로 추종 | 미정 | 가능 | 드론 제어용. 팔 정책 입력은 아님. 추정 방식 미정 |
| mocap | 드론 자세 | v1 모델: 20 ms, 잡음·끊김 | 실험실 조건에서만 | v1 선생 입력에 있었음. 실물 학생은 쓰지 않는 방향 |
| 시뮬레이터 특권 정보 | 정확한 드론 자세·속도, 손가락 접촉력, 잡힘 여부, base 상태 | 매 step | 불가 | 선생·critic·판정기 전용 |

드론과 로봇 사이 통신은 없다는 전제다. 드론 위치 추정은 카메라(마커)만 쓰고 UWB는 쓰지 않는다.

<br>

## 2. v1 구조 정리

### 2.1 하드웨어

UR5 + RH-P12-RN 그리퍼 + 손목 D435i. 드론은 Iris. base는 Stewart이고, 고정 base와 Husky도 있었다.

### 2.2 학습 파이프라인 4단계

1. **선생**: MLP 70 → 256 → 128 → 64 → 7. 특권 정보를 입력으로 받는다(actor 70-D, critic 87-D). 단계별 보상 20개로 PPO 학습.
2. **predictor**: Stewart FK 12 + IMU 6 (2 s, 60 step)을 받아 0.1–1.0 s 앞의 base 운동을 예측한다.
   등속 외삽에 MLP 잔차를 더하고, 5개 앙상블이며, 학습 후 고정한다.
3. **학생 증류**: DAgger 방식으로 학습하고 선생 μ에 Huber loss를 건다. 학생은 세 종류다.
   - 마커 학생 (B4 등): 마커 측정값 기록을 펼쳐 MLP에 넣는다.
   - 이미지 학생 (`is3` 등): CNN.
   - attention 학생 `attnI`: query는 팔 정보 24, token은 base 정보 65개(과거 60 + 예측 5) + 이미지 patch 192개.
4. **학생 PPO**: 학생 actor + 선생 critic, lr 3e-5.

공통 환경 step(행동 처리 → 120 Hz 보간 → PhysX PD → 판정)은 모든 단계에서 같다.
판정 단계는 APPROACH → GRASPED → KILLED → HELD.

### 2.3 대표 성능

base 운동 조건 small / mid / big / Pohang×1 / Pohang×3, 성공률 %.

| 정책 | 성공률 |
|---|---|
| 선생 `try31ctl` | 98.2 / 96.3 / 87.3 / 97.7 / 95.1 |
| 마커 학생 B4 + PPO | 98.3 / 97.4 / 86.2 / 97.9 / 90.7 |
| 이미지 학생 `is3` + PPO | 95.7 / 93.4 / 81.4 / 96.9 / 92.8 |
| `attnI` (PPO 전) | 90.4 / 89.3 / 67.4 / 91.4 / 81.4 |

### 2.4 블록도 위치 (`docs/pipeline_block_diagram/v1/`)

| 파일 | 내용 |
|---|---|
| `whole_training_pipeline_v1.png` | 전체 흐름: 하드웨어 입력 → Step 1 선생 / Step 2 predictor / Step 3 증류 / Step 4 PPO → 배포 정책, 아래에 공통 환경 step |
| `teacher_pipeline_v1.png` | 선생 내부: 관측 → actor·critic → 행동 처리 → PhysX → 판정·보상 → PPO 업데이트, 커리큘럼 |
| `teacher_obs_table_v1.png` | 선생 `try28s` 관측 인덱스별 구성 (actor 70, critic 87) |
| `teacher_reward_v1.png` | 판정 단계별로 켜지는 보상 20개 |
| `student_pipeline_v1.png` | 학생 `attnI` 내부: 관측 → 블록 ①·② attention → MLP head → 행동 처리 → 판정 |

v2 블록도는 `docs/pipeline_block_diagram/v2/`에 둔다.

### 2.5 관련 문서

| 문서 | 내용 |
|---|---|
| `docs/rl_design.md` | 선생 설계: 관측, 보상, 판정, 커리큘럼 |
| `docs/policy_io.md` | 선생·증류·학생의 주기와 입력·출력 |
| `docs/moving_base_and_student.md` | Stewart·Husky, 움직이는 base에서 잡기, 마커·이미지 학생 |
| `docs/attention_grasp_structures.md` | attention 구조 A/B/C/G/I/T, predictor 비교, 학생 PPO, 22–23절 시험 결과 |
| `docs/marker_study.md` | ArUco 마커 검출 연구 |
| `docs/plan_vla_recording.md` | VLA 시연 녹화 (v2 논문 범위 밖) |

<br>

## 3. v1 학습·실행에서 나온 문제

### 3.1 v1의 주요 발견

- 선생에 미래 정보를 줘도 좋아지지 않았고, 학습량을 늘린 것만 효과가 있었다.
- predictor를 넣으니 학생의 big 성공률이 +10 %p 올랐고, 학생 PPO는 +3–7 %p를 더했다.
- 학생 실패는 대부분 `drone_knocked`다. 그리퍼가 닫히는 약 2.2 s 동안 base가 위아래로 움직여 드론을 친다.
- `attnI`는 `is3`보다 big과 Pohang×3에서 특히 뒤처진다.

### 3.2 남은 문제 요약

- **attention 구조**: query에 드론 정보가 없다. residual과 FFN이 없다. LayerNorm을 거치면 τ, u, v, depth 정보가 약해진다.
- **이미지**: 한 프레임만 쓴다. depth 0 값이 patch 평균을 오염시킨다.
- **선생과 학생의 입력 차이**: slow-down 입력이 서로 다르다(선생은 정답값, 학생은 마커·FK 측정값). 미래 정보를 학생만 받는다.
- **그리퍼**: latch 때문에 다시 잡는 동작을 배우지 못한다. Huber loss가 그리퍼 부호 오류를 거의 벌하지 않는다.
- **시뮬 전용 정보와 미측정 값**: 판정기와 `hold_after_grasp`가 시뮬에서만 얻는 정보에 의존한다. 물리 파라미터를 실측하지 않았다.

아래 3.3–3.10은 항목별 상세다(이전 `redesign_todo.md`).
기준 run: `logs/rsl_rl/drone_grasp_ur5_attention/2026-12-02_13-16-41_attnI_s42/model_1999.pt`.
대부분 코드와 기존 기록을 읽고 정리한 것이다.

### 3.3 정책 구조 (attention)

1. **블록 ①(베이스 과거 60 + 미래 5 토큰)이 시점을 고르지 못한다.**
   - query가 팔 상태 24개(`att_arm`)뿐이라 드론 정보가 없다. 잡기 단계(닫기 플래그·그리퍼 각도)는 알지만 접촉까지 남은 시간은 모른다.
   - 구조 A 기록(`outputs/attention/attnA/attention.npz`, env 4 × 720 step): 시간 attention이 거의 균등
     (엔트로피 4.05, 균등 4.17), 미래 5토큰 합 0.226(균등 0.077), 닫기 전 0.175 → 닫는 중 0.269, 시간에 따른 변화 거의 없음.
   - 시점 선택은 미래 구간(닫는 동안의 베이스 움직임)에서만 의미가 있고, 과거 2 s는 운동 상태 추정용이라 요약이면 충분하다.
   - 드론 히스토리를 별도 블록에 병렬로 넣는 것만으로는 부족하다. 구조 A는 마커 10개를 받았지만 여전히 균등에 가까웠다.
   - 후보: 순차 query(드론 요약 z_drone → 블록 ① query), B/G식 시점별 상대 토큰(τ초 뒤 잡을 지점 − 손 위치),
     드론·베이스 토큰 self-attention. 블록 ① 제거 / 균등 평균 / flatten + MLP ablation.
   - `attnI` 자체의 블록 ① 가중치는 기록한 적 없음(미확인).
2. **표준 Transformer 요소가 없다.** residual·FFN·self-attention 없이 query 1개로 한 번 풀링(attention pooling)한다.
   패치끼리, 시점끼리 정보를 주고받지 않는다. teacher T는 블록 ①에 self-attention 1층이 있다.
3. **head당 4차원**(d 64, head 16). 8 × 8 등과 비교한 적 없음.
4. **스케일**: τ·u·v·평균 depth가 64칸 중 1~3칸이라 토큰 LayerNorm 뒤 영향이 약하다. z₁·z₂는 정규화 없이 정규화된 q_in과 concat된다.
5. **단순 baseline과 항상 비교**: 프레임 스택 + CNN/MLP, GRU. 현재 CNN 이미지 학생 `is3`가 `attnI`보다 4~8 %p 높다.

### 3.4 이미지 입력

6. **해상도 128×96**(640×480을 가로세로 1/5, 시야 동일)은 VRAM(롤아웃 저장 6,144장: 128×96 약 1.2 GB vs 640×480 약 30 GB)과
   렌더링 속도 때문에 정한 값. ablation·VRAM 측정 없음. 새 카메라·드론에서 드론이 몇 px인지 보고 해상도·patch 크기를 다시 정한다.
   uint8 저장도 검토.
7. **1프레임, 팔 히스토리 없음** → 드론 움직임 방향을 알 수 없다.
8. **depth**: 0이 "측정 불가"(0.14 m 미만, 2 m 초과, 반사 없음)인데 patch 평균 depth에 섞인다. 잡기 직전(약 0.11 m)에는 depth가 없다.
9. **heat map은 16 head 평균**(`average_attn_weights=True`). head별 heat map, patch 가리기 실험 필요.
   현재 영상: `outputs/attention_overlay/attnI_image.mp4`.

### 3.5 베이스·예측기

10. Conv1d(k5, 2층)는 최신 토큰이 zero padding 영향을 받는다. 2층은 논문 map CNN을 따른 것이고 ablation 없음.
11. 예측기 입력의 IMU z −9.81은 `in_mean`과 중복. 앙상블 std는 실제 오차보다 3~6배 작다(`attnI`는 std를 쓰지 않음).

### 3.6 그리퍼

12. **latch**: a[6] < 0이면 닫히고 에피소드 끝까지 유지(데이터 수집 규칙 "한 번 시도" + 탐색 노이즈에서도 0.6 s 이상 닫히도록).
    - 헛잡음(empty close, 62° 초과 + 접촉 없음)은 지표(`Judge/empty_close`)만 있고 종료·벌점 없음
      (`empty_close` 벌점은 "절대 닫지 않기"를 가르쳐서 뺐다, `docs/rl_design.md`). 손가락이 닫힌 채 12 s 시간 초과까지 진행.
    - 정책은 다시 열고 재시도하는 행동을 배우지 못한다.
    - 후보: 헛잡음 시 종료 / 헛잡음 시 자동 열기 + latch 해제 / latch 대신 최소 유지 시간.
      재시도를 허용하면 teacher부터 다시 학습.
    - 닫는 시점 게이트(`close_gate_speed`)는 이미 시험했고 효과 없음(`docs/attention_grasp_structures.md` 22.2 ③:
      평가 때만 켜면 big 81.6 → 72.3 %, 게이트로 학습한 선생 `try30gate`도 대조군보다 낮거나 비슷).
    - `attnI`의 헛잡음 비율 미확인.
13. **손실·행동 형식**: 그리퍼는 부호만 의미가 있는데 Huber는 raw 크기로 계산 → 0 근처 부호 오류가 거의 벌점이 없다.
    그리퍼 BCE, teacher 팔 행동을 [−1, 1]로 자른 뒤 손실 계산 검토. 열기/닫기 2값뿐(실물 RH-P12-RN은 전류(힘) 제어 가능).

### 3.7 팔 행동 처리 (`InterpolatedRelativeJointPositionAction`)

14. **EMA 스무딩** a_s = 0.5·a + 0.5·a_s(이전): 시간 상수 약 48 ms, 차단 약 3.3 Hz. 떨림(약 ±0.1/step)·탐색 노이즈를 줄이고
    VLA 시연을 차분하게 하려고 넣었다. 지연 0~1 step + 보간과 합쳐 명령→움직임 최대 약 100 ms. 닫는 동안 빠른 베이스 상하
    움직임을 따라가는 데 불리할 수 있다. 정책 관측은 스무딩 전 raw 행동.
    켬/끔·s 값 비교, `action_rate` 벌점과 비교.
    - `base_feedforward`(베이스 수직 속도 상쇄)는 이미 시험했고 효과 없음, big은 오히려 하락
      (22.2 ②: `try29ff` vs 대조군 `try31ctl` big −4.9 %p, 22.3: 처음부터 켠 `try32ff` vs `try32ctl` big −10.6 %p).
15. **감속 규칙이 마커를 쓴다**: `attnI` 학습 설정은 "마커 없는" 이미지 학생인데도 거리·드론 속도를 마커 측정값으로 계산했다
    (`grasp_distance="marker"`, `drone_velocity="marker"`). goal은 실제 관절 위치를 보지 않고 누적된다.
    - 손목 이미지로 잡는 점을 추정해 감속하는 방식이 이미 구현·평가됨(23.2, `drone_pose.params.source=image`, `outputs/drone_image/est_v2.pt`):
      `is3` + PPO에서 마커 공백 조건 대비 big +11.5 %p. `attnI`에는 적용해 보지 않음. 실물 영상 검증은 남음.
    - 마커 속도 필터는 칼만으로 바꾸면 평가만으로 B4가 전 조건 상승(23.1). 기본값은 아직 EMA.

### 3.8 잡은 뒤, 실패, 판정

16. **잡은 뒤 유지 위험**: GRASPED 이후 팔 goal이 베이스 기준으로 고정(`hold_after_grasp`), 자세 보정 없음.
    HELD의 그리퍼 기울기 ≤ 10°는 베이스 기준(월드 아님), 유지는 2.5 s만 본다. 실물에서 오래 들고 있거나 베이스가 기울면
    미끄러짐·낙하 위험. 쥐는 힘(2배 불확실)·마찰(박스 당김 시험 보정값)도 실물과 다를 수 있다.
    - 코드상 의심(미확인): hold로 step = 0이 된 뒤에도 감속 규칙(relative 모드)이 실행된다. 학생 환경에서는 드론 속도가 마커 추정값이라
      손가락이 마커를 가리면 오래된 값이 유지되어 잡은 뒤에도 팔이 움직일 수 있다. `attnI` 평가에서 GRASPED 이후 관절 속도로 확인.
      사실이면 hold 중 감속 규칙을 건너뛰도록 수정.
    - 할 일: 10 s 이상 유지 시험(big, Pohang ×3, 월드 기울기·미끄러짐 기록), 월드 기준 기울기 판정·벌점,
      FK/IMU로 잡은 뒤 자세 보정, 실제 드론 당김 시험.
17. **잡은 뒤의 과제가 없다**: HELD에서 바로 종료·리셋. 보관·놓기·전달 동작 없음. 드론 모터 끄기는 시뮬레이션에서 즉시
    (실물은 "잡혔다" 신호를 보낼 방법 필요, 통신 없는 조건). `scripts/record_demos.py`는 성공 에피소드만 저장.
18. **실패 후 회복 없음**: `grasp_failed`(dropped > 3 cm, slip, opened_early), `drone_knocked`(잡기 전 10 cm), `protective_stop`은
    −5 후 리셋. 정책은 실패 이후 상황을 경험하지 않는다. 실물에는 규칙 기반 안전 동작 필요(그리퍼 각도 급변·전류 저하 시 정지·후퇴, 사람 개입).
19. **판정기가 시뮬레이터 정보를 쓴다**: 드론 전용 접촉 센서, 정확한 드론·TCP 자세. 기준: 접촉 양쪽 1 N, stall 0.2 s 평균 < 0.01 rad/s,
    각도 < 62°, 1.0 s 후 모터 끔, 2.5 s 유지(정착 ≤ 15 mm, 마지막 0.5 s ≤ 0.5 mm, 회전 ≤ 10°, 그리퍼 기울기 ≤ 10°).
    `hold_after_grasp`도 이 판정에 의존 → 실물 신호(그리퍼 각도 정지, 전류)로 대체 필요.

### 3.9 물리·시스템 식별

20. 관절 게인은 데이터 수집 저장소(`data_collection_ur5_gripper`)의 `isaacsim/config/drive_gains.yaml`·`compute_gain_seed.py`에서 왔다
    (I = 시뮬레이터 질량행렬, 무작위 자세 중 최대 / 팔 Kp = I·ω², 그리퍼 Kp = 2.28 / 0.05 / Kd = 2√(Kp·I), ζ = 1).
    실측이 아닌 값:
    - 팔 armature 0 (UR 회전자 관성 비공개)
    - 그리퍼 armature 0.01: 솔버 수렴용 튜닝값, 그리퍼 I의 약 96%
    - 쥐는 토크 2.28 N·m = 400 mA ≈ 손가락당 20 N × 2 × 0.057 m. 사양 170 N이 손가락당인지 합계인지 미확인(2배 차이 가능)
    - 닫힘 시간 2.2 s(실측 약 2.24 s, 임시), 가속 구간 없음(실물 Profile Acceleration 300)
    - 관절 마찰, 제어기 지연 미식별
    - 할 일: 실물 RB10 + RH-P12-RN에 계단·사인 입력, 전류·각도로 armature·마찰·지연·쥐는 힘·닫힘 시간 식별(또는 제조사 자료·논문).
      v2는 팔이 RB10으로 바뀌므로 게인 계산(I → Kp → Kd)부터 다시 한다.

### 3.10 학습

21. sine 베이스 운동으로만 증류, 이미지 노이즈 level 0.425까지만, PPO 미세 조정 없음(증류는 teacher를 넘기 어렵고,
    정보 차이로 따라 할 수 없는 상태에서는 평균 행동을 배운다).
    - 학생 PPO 2단계는 B4·`is3`에서 확실한 개선으로 확인됨(22.2 ①: B4 + PPO 399 big 79.7 → 86.2 %, `is3` + PPO 399 big 74.8 → 81.4 %).
      `attnI`에는 아직 하지 않음. big 위주 증류(가중치 2.0)는 효과 없음(22.2 ④).

### 3.11 참고 메모 (수정 대상 아님)

- 팔 최대 step 0.05 rad = 1.5 rad/s × 1/30 s. 데이터 수집 저장소의 텔레옵·실물 정책 클라이언트 `max_joint_speed`에서 왔다
  (과제에 맞춰 튜닝한 값 아님). 정책 주기를 바꾸면 같이 바꾼다. 관절 한계 여유 0.05 rad도 텔레옵과 같다.
- 실물 정책 클라이언트는 goal을 측정 관절 위치 ±0.08 rad로 자르지만(max_lead) RL 환경에는 없다(대신 추종 오차 5°에서 protective stop).

### 3.12 v1에서 바로 측정할 수 있는 미확인 항목

v2는 처음부터 새로 학습하므로 필수는 아니지만, v2 설계 근거로 쓸 수 있다.

- `attnI`의 헛잡음(empty close) 비율: 학습 로그 `Judge/empty_close`
- `attnI` GRASPED 이후 관절 속도: hold 중 감속 규칙 의심(16번)
- `attnI` 블록 ①의 실제 시간 attention 분포: `scripts/record_attention.py`(구조 A, B용. `last_attention`을 읽으므로
  `attnI`에도 쓸 수 있을 것으로 보이나 시험하지 않음)

<br>

## 4. 준비되어야 하는 에셋 (다른 세션에서 제작 중)

### 4.1 로봇팔 RB10

- 6자유도. 팔 base는 Stewart 윗판 중심에 놓는다.
- **단독 에셋 완료 (2026-12-23)**: 소스 `assets/data/source/rb10_1300e/`(공식 rbpodo_ros2 @ `5e8294a`의 `rb10_1300e.urdf`·메시,
  Apache-2.0), USD `assets/data/robots/rb10_1300e/`, 설정 `assets/arms.py`(`RB10_1300E_CFG`, base 고정), 게인
  `scripts/compute_arm_gains.py`, 검사 `scripts/check_arm.py`(PhysX 8/8, Newton 7/7 + 정보 항목).
  - 이름의 `e`: 실물은 단종된 **N 버전**(2021-08, 명판 33 kg)인데 Rainbow Robotics에 N용 URDF·매뉴얼·SDK가 없어 공개된
    E 모델을 쓴다. 기구학은 공식 치수도(A–I)와 G(wrist1 옆 간격) 하나만 다르다: E 148.4 mm, U 모델·현재 치수도 151.4 mm.
    N이 어느 쪽인지는 실물에서 `rb10_ws`의 `rb10_tools probe`(제어기 TCP vs FK)로 확인한다(플랜지에서 3 mm).
  - 관절 한계 ±360°(elbow ±165°), 속도 180°/s(3.14159 rad/s), 최대 토크 433 / 433 / 204 / 70 / 70 / 70 N·m, 정격
    281 / 281 / 140 / 51 / 51 / 51 N·m(Rainbow 지원 메일), 감속비 100:1. 최대 가속도는 비공개.
  - 질량: 링크 합 34.195 kg + link0 추정 2.9 kg = 37.1 kg(E 사양). N 명판 33 kg과 4 kg 차이 → 학습 때 질량 무작위화 권장.
  - 플랜지: `link6` + (0, −0.1153, 0) m, 도구 축 link6 −y (`RB10_1300E_FLANGE_BODY_NAME`, `RB10_1300E_FLANGE_OFFSET_POS`).
  - PD 게인(3.9 v1 방식, 손목 도구 0.66 kg + 드론 1.0 kg을 TCP에서 5 cm 비켜): Kp = 177553 / 185619 / 65530 / 6138 / 4862 /
    563 N·m/rad, Kd = 3551 / 3575 / 981 / 55.5 / 39.8 / 2.61. 손목 세 관절은 v1 UR5와 거의 같고 아래 세 관절은 2–3배.
  - 검사 결과: FK가 URDF와 0.001 mm 안, 팔을 수평으로 편 자세에서 처짐 ≤ 0.054° · 어깨 유지 토크 174 N·m(정격 281 아래),
    0.5° 계단 정착 ≤ 0.083 s.
  - [해석] **토크 포화 주의**: Kp가 커서 어깨는 목표 오차 0.13°부터 433 N·m에 걸린다. 큰 목표 점프(2°, 10°)에서
    PhysX는 10°에서 어깨 오버슈트 14 %, MJWarp는 2°에서 19 %·10°에서 95 %. MJWarp는 관절 속도 한계도 적용하지 않는다
    (90° 점프에서 wrist3 98 rad/s). 실물 `move_servo_j`처럼 액션 항에서 목표를 속도·가속 한계로 램프해서 넣어야 백엔드 차이가
    사라진다(메인 세션 결정).
  - 미확인: armature(회전자 관성 비공개, 0), 관절 마찰, 제어기 지연, N의 실제 질량 분포 → Rainbow 기계팀 답변 대기, 또는 실물 식별(3.9).
- **손목 합본 완료 (2026-12-23)**: RB10 + 마운트 v2 + v1 브래킷 + RH-P12-RN(A) + D456 한 articulation.
  `scripts/build_arm_assembly_urdf.py`가 각 부품 소스에서 URDF를 만들고(메시 복사 없음) `convert_assets.py`로 USD
  `assets/data/robots/rb10_1300e_rh_p12_d456/`, 설정 `arms.RB10_1300E_RH_P12_D456_CFG`(팔 + 그리퍼 액추에이터, 프림 경로
  `RB10_1300E_RH_P12_D456_PRIM_PATHS`), 검사 `scripts/check_arm_assembly.py`(PhysX·Newton 8/8).
  - 마운트 방향: 플랜지 핀이 정한다. 공식 link6 메시의 구멍(M6 ×4, PCD 50, 핀 Ø6 link6 −z)에 마운트 구멍이 0.02–0.03 mm로
    맞고 빌드 때마다 검사한다. 카메라 탭은 link6 +z. 매뉴얼 도면만 읽은 방향(핀 = 커넥터 반대)과는 반대라 실물 핀 확인 필요.
  - 마운트 자리: Ø63.5 × 6.45 mm 포켓이 플랜지 돌출부(Ø63 × 6.5 mm, 공식 STEP 확인)를 감싸고 판이 돌출부 면에 닿는다(어깨까지
    0.05 mm). 돌출부 면은 URDF `tcp`(= 컨트롤 박스 기본 TCP 115.3 mm)보다 1.0 mm 바깥(메시 = STEP)이라 마운트는 면에 두고
    `tool_flange`는 TCP에 둔다.
  - 플랜지에 0.655 kg(마운트 0.043 슬라이서 값, 브래킷 0.080, 그리퍼 0.416, D456 0.116): 게인 설계 가정 0.66 kg과 같아
    게인은 그대로(처짐 ≤ 0.057°, 0.5° 계단 정착 ≤ 0.075 s). 그리퍼는 팔 위에서도 단독과 같다(65.0°, 62°까지 2.12 s).
  - 손목 카메라 센서는 `wrist_camera_color_optical_frame` 아래에 ROS 규약, 오프셋 없이 붙인다(`cameras.pinhole_spawn_cfg(D456)`).
  - 손가락–카메라 간격(기하): 열림 26.4 mm, 닫힘 40.2 mm.
  - **자기충돌 켬 (2026-12-23, 사용자 결정: 현실과 같게)**: v1은 껐다. `arms.py`(PhysX·Newton)에서 켜서 팔 링크끼리,
    마운트·그리퍼·D456과 팔, Stewart 합본에서는 팔과 플랫폼도 부딪힌다(`mounted.py`가 팔 설정을 그대로 쓴다). 관절로 직접
    이어진 몸체는 엔진이 빼고, 볼트로 붙어 플랜지 면에서 닿는 link6–wrist_mount는 USD `physics:filteredPairs`로 뺀다
    (`convert_assets.py` `BOLTED_PAIRS`). 끝까지 닫은 손가락은 서로 닿아 64.1–64.3°에서 멈춘다(실물처럼, 전에는 65.0°).
    - 켜고 보니 그리퍼가 위를 보는 시작 자세 예시 [16.5, 23.1, 111.8, −224.8, 90, 16.5]°는 D456이 팔뚝(link3)에 13 mm
      파고드는 자세였다(꺼져 있어 안 보였다. 켜면 wrist1이 23–25° 밀려 못 간다). TCP 위치·방향이 같은 다른 해
      **[16.5, 5.4, 136.4, −51.8, −90, −163.5]°**는 가장 가까운 쌍(link3–link5) 여유 약 21 mm이고 PhysX·Newton에서 유지된다.
    - 팔을 윗판으로 내리면(shoulder·elbow 90°) 팔뚝이 윗판 가장자리에 걸려 멈춘다(끄면 통과).
    - 비용 (RTX 4070 Ti SUPER, 1024 env, 물리 스텝만): Stewart 합본 PhysX 7.96 → 11.02 ms (+38 %), Newton 2.35 → 3.37 ms
      (+43 %). 거의 다 팔 내부 충돌이고(합본 단독 +2.55 / +0.92 ms) 팔–Stewart 몫은 +0.5 / +0.1 ms. 줄이려면 관절 범위
      안에서 절대 닿지 않는 쌍을 걸러낼 수 있다(아직 안 함).
    - 검사: `check_arm`, `check_arm_assembly`, `check_arm_on_stewart_v2`(3 버전) PhysX·Newton 모두 통과, 수치 그대로.

### 4.2 그리퍼 RH-P12-RN

- v1과 같은 것을 그대로 장착한다. 전원만 외부 전원을 쓴다.
- v1 그리퍼 값(쥐는 토크 2.28 N·m, 닫힘 시간 2.2 s 등)은 실측이 아니다(3.9). 실물 식별 대상.
- **단독 에셋 완료 (2026-12-22)**: 소스 `assets/data/source/rh_p12_rn_a/`, USD `assets/data/robots/rh_p12_rn_a/`,
  설정 `assets/grippers.py`(v1 drive 값 그대로), 검사 `scripts/check_gripper.py`(PhysX·Newton 8/8).
  루트 링크 `rh_p12_rn_base`(장착면 z = 0)라서 RB10 플랜지에 fixed joint 하나로 붙인다.
- [보충] ROBOTIS 사양: 무게 500 g(URDF 질량 합 0.416 kg과 84 g 차이), 행정 0–106 mm, 최대 쥐는 힘 170 N(손가락당/합계 표기 없음),
  최대 닫힘 속도 75 mm/s, 피크 전류 3.33 A, 위치 0–1,150 pulse. URDF·메시 배포 없음(STEP CAD만).

### 4.3 손목 카메라 마운트

- RB10 손목에 달고, 10° 기울어져 있다.
- D456(default)과 D435i를 둘 다 달 수 있게 나사 구멍 4개를 뚫는다(카메라당 2개).
- [보충] D456은 D455를 바탕으로 한 카메라로, 글로벌 셔터 센서 3개와 IMU가 들어 있다. 최고 해상도에서 최소 측정 거리는 약 52 cm이고,
  D435(i)는 약 28 cm다(Intel RealSense 사양).
- [해석] 그래서 D456은 파지 직전 가까운 거리에서 depth가 비어 있을 가능성이 크다. RealSense의 최소 측정 거리는 해상도를 낮추면
  줄어들지만, 잡기 직전(v1 기준 TCP–드론 약 0.11 m)까지 depth가 남기는 어렵다. 잡기 직전은 RGB(또는 마커)로만 판단한다고 가정하고 설계한다.
- **필요한 값**: 손목 기준 카메라 위치(카메라별), 시야각, 사용할 해상도·fps.
- **카메라 에셋 완료 (2026-12-22)**: 설정 `assets/cameras.py`(D456 / D435i: 640×480, 30 fps, 내부 파라미터, depth 모델, 질량),
  몸체 USD `assets/data/cameras/{d456,d435i}/`(`scripts/build_camera_usd.py`, 원본 `assets/data/source/realsense/`, Apache-2.0),
  검사 `scripts/check_cameras.py`(렌더링, 6/6). 내부 파라미터와 depth 모델(baseline, 초점거리)은 **카메라 개체마다** 다르므로
  `serial` 필드에 어느 개체의 값인지 적는다: 손목 D456 = 252122301126(공장 캘리브레이션, 2026-12-22),
  D435i = 843112074130(v1 `camera_info`). 카메라를 바꾸면 `scripts/read_realsense_calibration.py`로 읽어 serial과 값을 함께 바꾼다.
- [보충] D400 데이터시트(Rev 023, 2026-03) Min-Z: D456 640×480 0.32 m, 848×480 0.35 m, 1280×720 0.52 m /
  D435(i) 640×480 0.175 m, 1280×720 0.28 m. 무게(3.8.1절, ±10 %, USB 캡 2.3 g 제외): D43x 75 g(Table 3-52),
  D455/D455f/D456 116 g(Table 3-53, D456이 표 제목에 명시). 손목 D456 라벨의 M48865-100은 D456 자재 코드(3.8.3절)다.
  v1은 D435i Min-Z를 0.14 m로 계산해 썼다.
- **손목 D456 depth 실측 (2026-12-22)**: `scripts/measure_realsense_depth_noise.py`(평평한 바닥 + ArUco 마커로 기준 거리,
  손으로 들고 0.26–1.22 m, 결과 `outputs/realsense_depth_noise/`). 0.26 m에서 depth 없음, 0.30 m에서 화면 가운데 92 %
  (이론 Min-Z = f·b/126 = 0.293 m, 데이터시트 0.32 m는 여유값) → `min_z` 0.29 m. 노이즈는 표면에 따라 달라
  subpixel 흰 종이 0.14–0.17 px, 카펫 0.04–0.06 px(공간 RMS 0.5 m 1.2 mm, 1.0 m 3.9 mm) → `subpixel` 0.10 px
  (랜덤화 범위 후보 0.05–0.2). 편향 −0.1 … −0.4 %(무시; 이 측정은 OpenCV 기본 코너(보정 없음)를 써서 마커 거리가
  0.5–0.9 % 멀게 나왔을 수 있다. 측정 스크립트는 이제 sub-pixel 코너를 쓴다. 어느 쪽이든 1 % 안이다). 왼쪽 IR이나 오른쪽 IR 한쪽만 보는 영역(depth 이미지 왼쪽
  f·b/z px 띠, 컬러 이미지가 depth 시야를 벗어나는 가장자리)을 `realsense_depth_mm`에서 0으로 만든다(D456 0.30 m에서
  컬러 이미지 열 56–568만 유효). 1.3 m보다 먼 거리는 아직 측정하지 않았다(케이블 길이). 실물은 컬러에 정렬한 depth를
  쓴다고 가정한다.
- **손목 D456 RGB 실측 (2026-12-22)**: `scripts/measure_realsense_color.py`, 결과 `assets/cameras.py`의 `D456.color`.
  픽셀 노이즈 R 1.5 / G 1.2 / B 1.5 DN(255 단계, 밝기와 거의 무관), 화면 전체 밝기 프레임 간 흔들림 2.8 %(자동 노출 또는
  조명 깜빡임). 고정 초점(1 m 이상에 맞춤)이라 가까울수록 흐리다: 경계 폭(10–90 %)을 가우시안 σ로 바꾸면 0.98 m 0.47,
  0.48 m 0.49, 0.18 m 0.66, 0.13 m 0.87, 0.11 m 1.05, 0.08 m 1.52 px(4 cm·15 cm 마커가 0.18 m에서 일치). 잡기 직전
  (0.1 m 안팎)은 눈에 띄게 흐리므로 학습 증강에 블러 σ 0–1.5 px를 넣고, 필요하면 depth에 따라 σ를 바꾸는 블러로 만든다.
  그리퍼 손가락(수 cm)은 더 흐리다.
- **D456 내장 IMU(BMI085) 정지 노이즈 (2026-12-22, 60 s + 10 min)**: `scripts/measure_realsense_imu.py`(IIO 장치 권한 필요:
  임시 chmod 또는 RealSense udev 규칙). 가속도 202 Hz std 0.010 m/s²(105 µg/√Hz), 자이로 401 Hz std 0.0013–0.0017 rad/s
  (0.006 °/s/√Hz), 10분 측정의 바이어스 불안정성(Allan 최소) 2.3–3.2e-4 m/s² / 1.3–1.9e-5 rad/s(약 3 °/h), 10분 동안
  1분 평균의 변화 3.4e-3 m/s² / 9e-5 rad/s 이하. 원시값이라 중력이 9.69 m/s²(−1.2 %), 자이로 z 바이어스 0.0049 rad/s
  (정지 상태에서 빼면 된다). 용도는 실물 팔에서 손목 진동 측정(마운트 강성, 모션 블러, 카메라 자세 흔들림 증강
  범위)이며 정책 입력으로는 쓰지 않는다.
- **마운트 CAD 완료 (2026-12-22, 인쇄·무게 측정 전)**: `tools/cad/wrist_mount_v2.py`(별도 uv 환경, CadQuery 2.8.0),
  치수 `assets/wrist_mount_v2.py`, 출력 `assets/data/source/wrist_mount_v2/`(STEP, STL, 충돌판 STL, 미리보기).
  플랜지 쪽은 v1과 같다(RB10 플랜지도 ISO 9409-1-50-4-M6). 10° 기울어진 면에 D435i M3 ×2(간격 45, 구멍 중심 x −32.5)와
  D456 M4 ×2(간격 95, 구멍 중심 x +11.5)를 뚫어, 어느 카메라든 컬러 렌즈가 그리퍼 중심선(x = 0)에 온다.
- **마운트 v3_demo (2026-12-29, 인쇄 전, 미확정 데모, v2 에셋은 그대로)**: D456의 USB-C 단자는 아랫면에 있다(데이터시트 Fig. 10-15). v2는
  카메라가 정방향이라 아랫면이 공구축을 향하고, 일자형 플러그는 그리퍼 브래킷(약 17 mm)과 link6(약 26 mm)에 막힌다.
  v3_demo는 카메라를 광축 기준 180° 돌려 달아 단자가 바깥을 향한다: `tools/cad/wrist_mount_v3_demo.py`, `assets/wrist_mount_v3_demo.py`,
  `assets/data/source/wrist_mount_v3_demo/`. 컬러 렌즈 위치·광축은 v2와 같고 원본 영상만 180° 돌아가며, 깊이 기준(왼쪽 IR)은
  렌즈 반대편으로 간다. 플러그 받침(케이블 타이 구멍 2개)이 당김을 받고, 플러그 + 2 mm × 60 mm 금지 구역이 마운트·그리퍼·
  팔과 겹치지 않음을 검사한다. 합본 `rb10_1300e_rh_p12_d456_v3_demo`(플러그를 카메라 몸체의 충돌체로 포함, 일반 치수),
  `arms.RB10_1300E_RH_P12_D456_V3_DEMO_CFG`, Stewart 위 `mounted.rb10_on_stewart_v2_cfg(version, mount="v3_demo")`. D456 전용.
- **마운트 v2_ra (2026-12-29, 인쇄 전, ㄱ자 케이블용)**: v2 마운트에 ㄱ자(좌/우 꺾임) USB-C 플러그 머리가 들어갈 홈 하나만
  판 것. 카메라 자세·영상·두 카메라 구멍은 v2와 똑같아(광학 프레임 차이 0) 기존 정책을 그대로 쓸 수 있다. 케이블은 카메라
  긴 쪽을 따라 바깥 끝(마운트 −x)으로 빠진다. 홈 = 일반 치수 머리(12 × 9 mm, 34 mm 길이) + 1 mm, 판 끝까지 이어진 케이블
  길, 아래 재료 7.3 mm: `tools/cad/wrist_mount_v2_ra.py`, `assets/wrist_mount_v2_ra.py`, `assets/data/source/wrist_mount_v2_ra/`.
  합본 `rb10_1300e_rh_p12_d456_v2_ra`(플러그 머리를 카메라 몸체 충돌체로 포함), `arms.RB10_1300E_RH_P12_D456_V2_RA_CFG`,
  Stewart 위 `mount="v2_ra"`. 플러그 머리와 브래킷 3.6 mm, link6 5.6 mm: 실제 케이블 치수로 다시 확인.

### 4.4 드론

- 실물 두 대를 실측·사진으로 만들었다 (마커 없는 버전). 형상 숫자는 `assets/spry_plus.py`, `assets/mavic3.py`,
  USD는 `scripts/build_drone_usd.py`로 만들고 `scripts/check_drones.py`로 검사한다 (PhysX·Newton 10/10).
- 구조는 Iris와 같다: `body` + `rotor0..3`(잠긴 `joint0..3`). 설정은 `assets/drones.py`의 `SPRY_PLUS_CFG`, `MAVIC3_CFG`.
  충돌은 고정 볼록 조각이라 PhysX·Newton이 같은 모양을 쓴다. 프로펠러는 날개 대신 회전 원판(반지름 × 두께 10 mm)을
  `rotorN` 링크의 충돌로 넣었다. 그래서 프로펠러 접촉은 `body`와 따로 구분된다 (모터를 끈 뒤에도 원판은 남는다).

| | SPRY+ | Mavic 3 |
|---|---|---|
| 질량 | 0.758 kg (사양, 저울 측정 전) | 0.895 kg (사양, 저울 측정 전) |
| 모터 위치 (x, y) | ±82, ±106 mm (대각선 268) | ±121.2 / 앞 ±161.5, 뒤 ±128.2 mm (대각선 378) |
| 잡는 곳 | 팔 사이 몸통(허리), 최대 폭 58 mm (캘리퍼), 높이 바닥 위 22–75 mm (자). 평평한 면 없음: 가운데가 가장 넓고 위아래로 완만히 둥글어짐 (1 mm 이내: 바닥 위 39–58 mm) | 배터리 칸 양 옆면, 폭 52.6 (아래) → 55.0 mm (위), 한쪽 2.5–3° 기울고 앞쪽이 약 3 mm 넓음 |
| 잡는 면 범위 (body 기준) | x −20..12, z −10..9 mm (그 밖은 팔로 이어지는 큰 필렛) | x −30..60, z −18..16 mm |
| 바닥에 놓으면 | 모터 축 4개로 수평, 원점이 바닥 위 49 mm | 앞다리 2개 + 뒤 모터 바닥으로 4.4° 앞들림 |
| 질량중심 | 모터 중심 (z −4 mm), 실측 전 추정 | 모터 중심 (z +5 mm), 실측 전 추정 |

- Mavic 3는 구매한 참고 메시로 치수를 검증했다 (높이 107.4 / 사양 107.7 mm, 대각선 377.7 / 380.1 mm). 이 메시로
  만든 자세한 겉모양은 로컬에서만 만들고 git에 넣지 않는다 (판매자 라이선스: 재배포 금지, 수정 후 사용).
  있으면 `MAVIC3_CFG`가 자동으로 쓰고, 없으면 조각 겉모양을 쓴다. 물리는 같다.
- **아직 없는 값**: 실제 무게, 질량중심(균형점), 추력 계수·항력 (호버 제어용), SPRY+ 프로펠러 허브 높이·R 위치 (DALPROP 6045,
  2날개, 지름 152.4 mm는 확인), SPRY+ 허리 단면 모양·팔·포드 치수(사진 추정 ±3 mm), Mavic 3를 책상에 놓았을 때 앞뒤 높이.
- **Gazebo (sim2sim)**: 같은 USD에서 `scripts/build_drone_sdf.py`로 `data/drones/<드론>/gazebo/<드론>/` (SDF, 메시,
  `flight.yaml`)를 만든다. 링크·질량·충돌은 USD와 같고, 플러그인·토픽은 vrx_ws의 Gazebo Iris(`iris_075`)와 같아서 바꿔
  끼울 수 있다. `flight.yaml`의 추력 계수는 추정값(Iris 값 × 질량/0.8 kg). 검사 `scripts/check_drone_sdf.py`.
- **ArUco 마커 버전 (원본은 그대로)**: SPRY+ `spry_plus_aruco.usda` / `gazebo/spry_plus_aruco/` (`assets/drone_markers.py`):
  DICT_4X4_50 id 0, 40 mm 스티커 (검은 사각형 30 mm), 허리 아래면 중앙에 곡면을 따라 휘어 붙음, 충돌·질량 없음,
  프레임 `aruco_0_frame` (휜 꼭짓점 사각형 29.67 x 30.00 mm). 640x480에서는 ~20-35 cm, 1280x800에서 ~40-50 cm까지 검출 (sim).
  Mavic 3는 아래면에 하방 비전 카메라·적외선 센서·보조등이 있어(가리면 실물이 솟구침) 실물 아래면 사진을 본 뒤 위치를 정한다.
- 추종 모드에서는 드론 카메라가 base의 ArUco를 본다. 추정 방식은 아직 정하지 않았다.

### 4.5 base IMU

- Stewart 윗판의 팔 base 근처, 일정 거리 떨어진 곳에 고정한다.
- 위치는 "팔 base 기준 오프셋"으로 정의하고, 시뮬에서는 설정값으로 둔다.
- [해석] 판 중심에서 떨어져 있으면 회전할 때 원심 가속도와 접선 가속도가 더해진다. 그래서 시뮬 IMU도 실물과 같은 오프셋에 둬야 한다.
- **필요한 값**: 기종(측정 속도, 잡음), 오프셋.
- **시뮬 IMU 완료 (2026-12-22, 값은 임시)**: `assets/base_imu.py`. 오프셋 (−0.15, 0, 0) m, 100 Hz, Gazebo VRX 잡음 모델
  (바이어스, 동적 바이어스, 양자화)은 data_collection 값이다. 읽기는 `PoseDerivedImu`(윗판 자세를 미분, PhysX·Newton 같은 결과,
  1 step = 8.3 ms 지연) → `BaseImuSampler`(10 ms 경계마다 샘플 + 잡음). Isaac Lab `ImuCfg`는 강한 drive에서 solver가
  보고하는 속도·가속도가 실제 운동과 달라(Newton 가속도 오차 3–20 m/s²) 쓰지 않는다.
- **base 자세 출력 (2026-12-22, 정책 입력으로 쓰기로 함)**: `PoseDerivedImu.true_attitude`(윗판 자세, 자이로·가속도와 같은 1 step 지연)
  → `BaseImuSampler.ahrs_attitude`(같은 100 Hz 샘플에 `AhrsAttitudeNoise`). 잡음은 roll/pitch/yaw 각에 켤 때 바이어스 +
  Gauss-Markov 드리프트 + 백색 잡음, 기본 `ahrs` 모델은 일반적인 MEMS AHRS 수준의 임시값이다(전체 RMS roll·pitch 0.29°,
  yaw 1.42°). 검사 `check_stewart_v2` 6조합 5/5(자세 = 윗판 자세, 백색 잡음 0.048/0.049/0.097°).
- [주의] **정책에는 yaw 없는 부분만 넣는다**(`gravity_in_sensor` = 센서 축의 중력 방향 단위벡터, 또는 roll·pitch).
  roll·pitch는 중력 기준이라 Isaac, Gazebo, 실물에서 뜻이 같지만, yaw 기준은 Isaac world x, Gazebo ENU 동쪽, 실물 자북
  (철 갑판에서는 믿기 어려움)이나 켰을 때 방향으로 서로 다르고, 보트는 방향이 저절로 바뀐다.
- [주의] Gazebo WAM-V IMU(gz-sensors)는 자세를 **잡음 없이** 낸다. sim2sim 평가에서는 학습 분포 안(잡음 0)이라 문제가
  적지만, 실물과 맞추려면 Gazebo 쪽에 자세 잡음을 넣는 노드가 필요하다(vrx_ws 세션에서).

### 4.6 Stewart 플랫폼

- CLI 인자로 `stable` / `sim`(default) / `real` 세 버전을 고른다(1.4절).
- 실물 Stewart는 없을 가능성이 높아서 크게 집중하지 않는다.
- **에셋 완료 (2026-12-22)**: `assets/stewart_v2.py`, USD `assets/data/bases/stewart_v2/`(`scripts/build_stewart_v2_usd.py`),
  검사 `scripts/check_stewart_v2.py`(PhysX·Newton × 3버전, 모두 5/5). `sim`(=`stable`)은 다리 없이 윗판을 서보 관절 6개
  (x, y, z, yaw, pitch, roll)로 움직이고, `real`은 v1 폐루프 USD를 참조한다. 두 USD 모두 윗판 아래에 `arm_mount`(윗판 중심)와
  `imu_link` 프레임이 있다. v1 파일은 바꾸지 않았다.
- [주의] 목표 위치와 함께 **목표 속도(feedforward)를 꼭 보낸다**(`sim_joint_targets`, `real_leg_velocity_targets`).
  없으면 sim 버전이 2.5 mm 늦고 PhysX가 보고하는 속도가 25 % 작다. real도 3.2 mm → 0.37 mm로 준다.
- **AprilTag 판 (2026-12-22)**: **Isaac 기본은 없음** (`assets/apriltag.py` `APRILTAG = False`, 2026-12-23 사용자 결정).
  Isaac에서는 정책 입력도 드론 카메라도 없어 쓰지 않는다. `True`로 바꾸고 `build_stewart_v2_usd.py`를 다시 돌리면 아래처럼
  Gazebo 보트와 같은 판·기둥·막대가 생긴다(팔 앞 x 0.78–1.03 m, 높이 0–0.40 m의 장애물). Gazebo는 sim2sim 평가에서도
  켠 채로 둔다(`apriltag:=true`, 드론이 태그를 따라감). 두 장면의 차이는 팔 앞 낮은 곳의 판·기둥뿐이고, 잡는 곳(드론 x 0.45–0.65 m,
  높이 0.70–0.80 m)보다 앞·아래에 있으며 그리퍼가 위를 보는 시작 자세의 손목 카메라에는 안 보인다.
  켰을 때: 세 버전 모두 윗판 위 `top_plate/apriltag`에 있다. Gazebo 보트
  (vrx_ws `urdf/apriltag.xacro`)와 같은 판·같은 자리다: tag36h11 ID 0, 검은 사각형 0.20 m(검출기 tag size), 흰 여백 포함
  판 0.25 m, 두께 3 mm, 충돌 켬, 위를 보고 이미지 위쪽 = +x.
  **2026-12-23 자리 옮김 (vrx_ws와 같이)**: 판 아랫면 중심 = 팔 base 기준 (0.90, 0, 0.40)(보트 `base_link` (0.90, 0, 1.70)
  − 팔 base (0, 0, 1.30)). 판 중심 아래에 0.03 × 0.03 × 0.40 m 흰 기둥(`apriltag/stand`)이 있다. 기둥 발이 윗판(반지름
  0.7 m) 밖이라, 윗판 윗면 위에 0.03 × 0.03 m 가로 막대(`apriltag_bar`, x 0.65–0.915, 윗판과 5 cm 겹침)로 잇는다.
  판·기둥·막대는 모두 자체 질량 없는 충돌체이고, 윗판 20 kg은 그대로다. 예전 자리 (−0.45, 0, 0)는 드론 카메라에서
  팔에 가려 Gazebo에서 쓸 수 없었다(vrx_ws `docs/tag_follow.md`). Isaac에서는 태그를 쓰지 않는다: 정책 입력이 아니고(손목
  카메라에 안 보임), 드론 카메라와 태그 추종은 Gazebo에만 있다. 장면을 Gazebo 보트와 맞추려고 둔 것이다.
  손목 D456: 그리퍼가 위를 보는 시작 자세(TCP 팔 base 기준 (0.55, 0, 0.60), 관절 [16.5, 23.1, 111.8, −224.8, 90, 16.5]°; 이 자세는
  자기충돌로 막히는 자세였다, §4.1)에서는 하늘만 보여 태그가 안 보인다. 에셋 기본 자세 `RB10_1300E_HOME_JOINT_POS`(플랜지 아래 방향)에서는 태그 판 모서리가 화면
  위쪽 끝에 걸린다(검출은 안 됨). 검출기 프레임 `apriltag/apriltag_frame`(윗면 중심). 텍스처
  `assets/data/markers/apriltag/tag36h11_00000.png`는 빌드 스크립트가 OpenCV로 만들고 다시 검출해 확인한다. 질량은 따로 두지
  않는다(보트의 1e-5 kg은 URDF 때문에 넣은 값, 효과 없음). 검사 `scripts/check_apriltag.py`(위 1.2 m에서 렌더, D456
  내부 파라미터, sim·real 6/6): ID 0 검출, 중심 오차 0.1 px, 방향 맞음. 렌더된 검은 사각형은 기하보다 약 1 px 작게
  보여(1.2 m 62.9 px vs 64.4 px) solvePnP 거리가 1–2 % 멀게 나온다. 2.4 m(32 px)에서는 OpenCV가 못 찾는다.
- 직선 이동(5.5)은 에셋과 분리해서 나중에 한다.
- **RB10 손목 합본 + Stewart v2 (2026-12-23)**: 팔 `link0`을 윗판 `arm_mount`에 고정한 한 articulation.
  `scripts/build_mounted_robot_usd.py`(v1 `ur5_on_stewart`와 같은 방식)로 `assets/data/mounted/rb10_1300e_rh_p12_d456_on_stewart_{sim,real}.usda`,
  설정 `mounted.rb10_on_stewart_v2_cfg(version)`(`stable`은 `sim` USD), 검사 `scripts/check_arm_on_stewart_v2.py`
  (PhysX·Newton × stable/sim/real 모두 5/5). Stewart 게인은 바꾸지 않았다.
  - 팔 무게(37.7 kg)로 윗판이 0.58–0.59 mm(sim), 0.72 mm·0.028°(real) 처진다. 설계값 "60 kg에 약 0.6 mm"와 같다.
  - v1 사인 최대 진폭 추종 오차: 윗판 sim 0.59–0.95 mm·0.04°, real 0.90–1.17 mm·0.04–0.06°. 팔 base는 윗판에서 0.0001 mm 안,
    팔 관절은 홈 자세 오차 0.044° 그대로(어깨 최대 78 N·m, 정격 281).
  - 팔 반작용(어깨·팔꿈치 30°를 1 s에 왕복): 윗판 sim 0.04 mm, real 0.16–0.19 mm·0.028°.

### 4.7 메인 세션으로 돌려줄 정보 (체크리스트)

- [x] RB10의 토크 한계와 PD 게인 (+ 관절 최대 속도): §4.1, `assets/arms.py` / [ ] N 버전 wrist1 간격(148.4 vs 151.4), armature·마찰
- [x] 드론 크기, 잡는 위치·폭 (SPRY+, Mavic 3; §4.4) / [ ] 실측 무게·질량중심, 추력 계수, 마커 크기와 위치
- [x] 카메라 마운트의 손목 기준 위치 (D456, D435i 각각): `wrist_mount_v2.camera_rear_mount_pose` (인쇄 후 확인 필요)
- [ ] IMU 기종(측정 속도, 잡음, AHRS 자세 정확도)과 팔 base 기준 오프셋 (시뮬 IMU·자세는 임시값으로 완료)
- [x] 손목 D456 실물 내부 파라미터: serial 252122301126 공장 캘리브레이션
- [x] 손목 D456 depth 실측 0.26–1.22 m (`min_z` 0.29, `subpixel` 0.10) / [ ] 1.5 m 이상은 가능할 때 추가 측정
- [x] 손목 D456 RGB 노이즈·선명도 실측 0.08–0.98 m
- [x] D456 내장 IMU 정지 노이즈 60 s, 10분 / [ ] 실물 팔에 단 상태의 진동 측정
- [x] 마운트 무게: 42.69 g (20 % 채움, 슬라이서 값) → `wrist_mount_v2.PRINT_MASS`, 질량중심·관성은 CAD에서 계산 (출력물 실측하면 교체)

<br>

## 5. v2 구조를 생각할 때 쓸 정보

### 5.1 정해야 할 큰 결정

1. **선생 입력 형태**: 선생과 학생의 입력 형태를 얼마나 맞출지.
   - v1은 선생(특권 벡터 70-D, 1 step)과 학생(이미지 + 2 s 히스토리 + 미래 예측)의 형태가 완전히 달랐다.
     그래서 학생만 받는 미래 정보를 선생 라벨이 활용하지 못했다(3.2).
   - 논문 방식: Stage 1과 Stage 2가 같은 입력 형태를 쓰고, Stage 2에서 잡음만 섞는다(6절).
     드론 잡기로 옮기면 "드론 keypoint·마커 코너·잡을 점을 로봇 기준 좌표 토큰으로" 선생에게 정확히 주고, 학생은 같은 형태를 측정값으로 받는 식이다.
2. **query 설계**: v1의 가장 큰 구조 약점은 query에 드론 정보가 없다는 점이다(3.3 1번).
   - 논문은 "어느 점에 발을 디딜지"를 고르므로 로봇 상태(proprio)만으로 query가 충분하다.
     드론 잡기에서 "언제의 base 움직임이 중요한지"는 드론까지 남은 거리·시간에 달려 있어서 proprio query로는 부족하다.
   - 후보: 순차 query(z_drone → base 블록), 드론 기준 상대 토큰, self-attention 1층.
3. **드론 인식 입력**: 이미지 patch / 마커 좌표 토큰 / 둘 다. 1프레임 / 짧은 히스토리. 카메라 1대 / 2대.
4. **과제 규칙**: 그리퍼 latch·재시도, 감속 규칙 입력, 잡은 뒤 유지·판정을 v2 선생 단계에서 함께 바꿀지.
   "선생(입력, 보상, 판정)부터"라는 진행 순서상 선생 단계에서 정하는 것이 자연스럽다.

### 5.2 v1에서 이미 확인된 것 (다시 제안하기 전에 확인)

| 시도 | 결과 | 기록 |
|---|---|---|
| 선생에 미래 정보 | 효과 없음(B1b, 사인파). 학습량을 늘린 것만 효과 | `attention_grasp_structures.md` 2절, 21.3절 |
| predictor (학생, MLP 등속 + 보정) | big +10 %p | 7절 표, 16·20절 |
| 학생 PPO 2단계 | +3–7 %p (B4, `is3`) | 20.5, 22.2 ① |
| `base_feedforward` | 효과 없음, big 하락 | 22.2 ②, 22.3 |
| `close_gate_speed` | 효과 없음 | 22.2 ③ |
| big 위주 증류 | 효과 없음 | 22.2 ④ |
| 마커 속도 칼만 필터 | B4 평가에서 전 조건 상승 | 23.1 |
| 이미지 기반 감속 | `is3` + PPO big +11.5 %p (마커 공백 조건 대비) | 23.2 |
| CNN 학생 vs attention 학생 | `is3`가 `attnI`보다 4~8 %p 높음 | 21.2 |
| 선생에 따른 학생 차이 | 선생에 따라 학생이 7~10 %p 달라짐 | 2절 |

### 5.3 실패 원인에서 오는 방향

- v1 학생 실패는 대부분 `drone_knocked`: 그리퍼가 닫히는 약 2.2 s 동안 base가 위아래로 움직여 드론을 친다.
  즉 성능의 핵심은 "닫는 동안 base 수직 움직임을 따라가는 것"이다. v2 구조(미래 base 예측의 사용, 행동 지연·EMA, 닫힘 시간)는
  이 구간을 기준으로 평가한다.
- 닫힘 시간 2.2 s는 그리퍼 사양에서 정해지는 값이라 v2에서도 비슷하다. 실물 식별(3.9)로 정확한 값과 가속 구간을 먼저 확인하는 편이 좋다.

### 5.4 v2 시간 설정을 정할 때

- **decimation**: physics 120 Hz에서 policy 30 Hz는 decimation 4다. **25 Hz는 120 / 25 = 4.8로 정수가 아니다.**
  25 Hz를 쓰려면 physics를 100 Hz(decimation 4)나 150 Hz(decimation 6)로 바꿔야 한다.
  physics 주기를 바꾸면 PD 게인 안정성, 보간 sub-step 수, 그리퍼 램프 step(0.0043 rad/sub-step)도 같이 바뀐다.
- **주기에 묶인 값**: 팔 최대 step(0.05 rad = 1.5 rad/s × 1/30 s), EMA 시간 상수, 히스토리 길이(2 s = 60 step), predictor 입력·horizon,
  `action_rate`·`joint_acc` 벌점 크기. 주기를 바꾸면 모두 다시 계산한다.
- **카메라 프레임률**: [해석] RealSense depth 스트림은 보통 15 / 30 / 60 / 90 fps 같은 고정 값이라, 25 Hz 정책이면 카메라 프레임과 정책 step이
  맞지 않는다. 프레임 나이(0~1 프레임)를 지연 랜덤화로 학습에 넣어야 한다. 사용할 fps는 실물에서 확인 필요.
- 카메라 2대를 쓰면 두 카메라의 시간 차이도 랜덤화 대상이다.

### 5.5 센서·에셋에서 오는 설계 조건

- **depth 공백**: D456은 가까운 거리 depth가 없다(4.3). depth 0을 "값 0"이 아니라 "없음"으로 다루는 입력 형식(마스크 채널, 유효 비율)이 필요하다.
  v1에서 0이 patch 평균에 섞인 문제(3.4 8번)와 같은 문제가 더 커진다.
- **카메라 10° 기울기와 위치**: 마운트가 바뀌면 잡기 직전 드론·마커가 보이는 위치와 가려지는 시점이 달라진다.
  v1 선생 보상의 `marker_view`(가장자리 20 px, 0.2 s)도 새 시야에 맞춰 다시 정한다.
- **IMU 오프셋**: 시뮬 IMU를 팔 base 기준 같은 오프셋에 둔다(4.5). predictor 입력(FK + IMU)도 같은 프레임 기준으로 다시 학습한다.
- **Stewart `sim` 모드의 직선 이동**: v1 base 운동은 sine과 Pohang replay였다. 직선 이동이 추가되면 predictor의 등속 외삽이 맞는 구간이
  늘어난다. 학습·평가 조건(small / mid / big / Pohang)에 직선 이동을 넣을지 정한다.
- **드론 추종 모드**: 드론이 base를 따라가면 팔 기준 상대 움직임은 호버링 모드와 다르다(작아질 수도, 지연 때문에 커질 수도 있다).
  실물은 호버링 모드부터 하므로 학습 기본값은 호버링, 추종은 평가·확장 조건으로 둔다.
- **실물 판정 신호**: 실물에는 접촉 센서와 정확한 드론 자세가 없다. 잡힘·유지 판단을 그리퍼 각도 정지·전류처럼 실물에서 얻는 신호로
  정의해 두면, 선생 판정과 실물 안전 규칙을 같은 기준으로 맞출 수 있다(3.8 19번).

### 5.6 비교 기준

- v2 구조는 항상 단순 baseline과 같이 비교한다: 프레임 스택 + CNN/MLP, GRU, v1 방식(`is3` 형태) 학생.
- 같은 시드 수(v1은 평가 seed 2개 × 256회)와 같은 base 운동 조건(small / mid / big / Pohang×1 / Pohang×3)으로 비교한다.
- 과제 규칙(그리퍼, 판정)을 바꾸는 실험과 구조를 바꾸는 실험은 분리한다. 동시에 바꾸면 성능 변화의 원인을 구분할 수 없다.

<br>

## 6. 참고 자료

### 6.1 논문

**Attention-Based Map Encoding for Learning Generalized Legged Locomotion** (ETH Zurich, arXiv 2506.09588).
v1 attention 학생의 출발점이다. v2는 그대로 따르지 않고 영감만 받는다.

- **구조 (Fig. 8)**: map scans(L × W × 3, 로봇 기준 높이 지도 점의 xyz)의 z값을 CNN 2층(k5, zero padding, 16 → d−3)에 넣고
  xyz 좌표 3개를 붙여 점마다 d = 64 특징을 만든다. proprioception을 Linear로 query 1개(n = 1)로 만들고,
  MHA(16 head)로 점 특징에 교차 attention 한다. [map encoding | proprio] → MLP → 관절 행동.
  actor와 critic은 같은 encoder 구조에 다른 MLP.
- **학습**: 증류 없이 PPO 두 단계. Stage 1은 기본 지형에서 정확한 지형 정보(actor·critic 모두 특권)로 처음부터 학습.
  Stage 2는 Stage 1 정책을 복사해 지형 추가, 외란(push), 센서 drift·잡음, 질량·마찰 랜덤화로 미세 조정(critic은 특권 유지).
- **ablation**: 두 단계 학습이 "처음부터 전 지형 특권"(C2), "처음부터 잡음"(C3)보다 좋았다. MHA 구조가 Transformer encoder,
  CNN downsampling, ViT보다 좋았다.
- **v1과의 대응·차이**:
  - 논문의 query(proprio)가 고르는 "발 디딜 점"은 로봇 상태로 정해지지만, 드론 잡기의 "닫을 시점"은 드론과의 상대 관계로 정해진다.
  - 논문 map은 대부분 정적이라 1프레임으로 충분하다. 드론·base는 움직이므로 시간 정보가 필요하다.
  - 논문은 Stage 1과 Stage 2의 입력 형태가 같다. v1은 선생과 학생의 입력 형태가 달랐다.
  - 학습량: 논문 ANYmal 4096 env, Stage 1 18,000 + Stage 2 3,600 epoch(약 6일). v1 `attnI` 증류는 2,000 iter.

### 6.2 로컬 파일 (git에 올리지 않음)

- 논문 PDF: `attention based map encoding .pdf` (레포 루트)
- 논문 Fig. 8 그림: `docs/pipeline_block_diagram/v0_attentionbasedmapencoding/Control_pipeline_ETH_zurich.png`

둘 다 제3자 자료라 `.gitignore`로 로컬에만 둔다. 다른 PC에서 clone하면 없으므로 arXiv 2506.09588에서 받는다.
v2 블록도에는 논문 그림을 그대로 넣지 않고 구조만 참고해서 새로 그린다.

### 6.3 레포 내 관련 기록

- `docs/attention_grasp_structures.md` 1절: 논문 요약, 12절: 구조 A/B/C 블록도용 설명, 18·21절: 구조 I(`attnI`)
- `docs/pipeline_block_diagram/v1/`: v1 블록도 5장(2.4절)
