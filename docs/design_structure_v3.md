# drone_grasp_rl v3 구조 설계 노트
- v3 목표 : 드론을 정해진 상자 안에서만 띄우지 않고, **팔이 닿을 수 있는 곳**에서 띄우기 
- v2에서 쓴 논문과 겪은 시행착오를 참고 -> 논문을 보다 더 깔끔하게 쓰기 
- v2를 공부하기 전과 공부하면서 떠오른 개선점, v3에서 바꿀 것 등을 정리하기



## v2 정리
- 드론 시작 상자
  - 드론이 학습 및 평가 때 spawn되는 지역
  - 범위 : 드론 몸체가 아니라 **잡는 점**(허리 가운데보다 7.8 mm 아래) 기준
    - link0 좌표, 플랫폼 영점 자세 = 정지 좌표계
    - x 0.45–0.65, y −0.20–0.20, z 0.70–0.80 m (20 × 40 × 10 cm)
    - 드론 yaw ±90° 무작위 (`-Yaw` 과제)
      - 학습 때 에피소드마다 U(−90°, +90°) 균등 분포로 뽑음 (0°, ±90°만 있는 게 아님)
      - ±90°면 충분 : 허리 그립은 180° 대칭이라 서로 다른 경우가 이 범위에 다 들어감
      - 입력은 (sin 2ψ, cos 2ψ) → −90°와 +90°가 같은 값
      - `-Yaw`가 없는 기본 과제는 0° 고정
      - 코드 : `env_cfg.DRONE_YAW_RANGE_DEG` (90), `use_drone_yaw`
  - 스폰 순서 (베이스가 흔들리는 경우)
    - ① 잡는 점을 상자 안에서 균등 추출 → 드론을 세계의 그 자리에 정지 상태로 놓음
    - ② 베이스 warm start : 흔들림 한가운데(무작위 위상)에서 시작
    - ③ 드론은 베이스를 따라 옮기지 않음 (떠 있는 드론은 베이스를 모름)
    - ④ 팔은 시작 관절각으로 리셋 → 베이스와 함께 기울어짐
    - 결과 : 팔 기준 드론 위치가 뽑은 점에서 벗어남 (아래 기울어진 그림 예 : 약 11 cm)
  - 이렇게 정한 이유 (C3, 팔 정지, 1.5 s 안에 충돌·프로펠러 접촉으로 끝난 비율)
    - 드론을 베이스와 함께 옮김 10 % / 제자리 5.9 % (채택) / 정지에서 1 s 램프 2.4 %
    - 램프는 뺌 : teacher가 베이스가 잠잠한 0.5 s 안에 닫는 편법이 생김
  - 도달 여유
    - 안쪽 경계(조작성 조건)까지 2.8 cm
    - C3 흔들림 중 드론이 도달 영역 안에 있는 시간 : 평균 91 % (상자에서 나쁜 쪽 10 % 위치는 65 %)
    - 15 cm 바깥 상자 옵션(`use_start_region_v2`)은 성공률 차이가 없어 안 씀
  - 코드 : `env_cfg.GRASP_REGION`, `mdp/drone.py` `reset_drone_in_region`, `mdp/actions.py` `StewartV2Motion._warm_start`
  - 그림 : 
    ![v2 드론 시작 상자](pipeline_block_diagram/v3/v2_drone_start_box.png)
  - 그림 (베이스가 기울어진 경우) : 
    ![v2 드론 시작 상자, 베이스 기울어짐](pipeline_block_diagram/v3/v2_drone_start_box_tilted.png)


- 움직임 
  - stewart버전


- policy 썽능 평가지표


- 드론 파지 판정 기준 


- 각종 판정 기준






- 최종 teacher 구조
  - 그림 : ![v2 teacher 입력과 출력](pipeline_block_diagram/v3/v2_teacher_io.png)
  - 이름 : t9
  - `-Stab-Yaw-NoFuture` + 관절 가속 한계 9 rad/s² + L2 IMU
  - 구조 : MLP[56,256,128,64,4]
    - Actor critic 구조의 actor MLP
    - ELU, 입력 정규화, 가우시안 std 초기 0.5
      - 입력 정규화 : 입력 칸마다 이동 평균·표준편차로 나눔 (학습 중 갱신)
      - 학습 때는 평균 + std로 행동을 뽑고, 평가·배포 때는 평균만 씀
  - 입력[56] : student도 잴 수 있는 값만
    - 팔 그리퍼 상태[20] : 시뮬 참값 (실물에선 엔코더, FK)
      - arm_joint_pos[6] : 팔 관절각
      - arm_joint_vel[6] : 팔 관절 속도
      - gripper_pos[1] : 그리퍼 관절각
      - gripper_closing[1] : 닫기 명령이 걸렸는지 (0/1)
      - tcp_pos[3] : 측정 TCP 위치 (link0)
      - tcp_target[3] : 안전 필터를 거친 TCP 목표 (link0)
    - 드론 추정[13] : 손목 D456 ArUco 측정 모델 (지연 33–80 ms, 잡음, 끊김, 시야)
      - e^B[3] : 잡는 점 − TCP (link0)
      - e^T[3] : 같은 값을 TCP 좌표로
      - e^B 변화율[3]
      - valid[1], age[1] : 지금 보이는지, 추정이 얼마나 오래됐는지 (지연 + 끊긴 시간)
      - 드론 yaw[2] : (sin 2ψ, cos 2ψ), 허리는 180° 대칭
      - 끊기면 마지막 추정값을 그대로 유지
      - 잡는 점 = 드론 몸체 원점이 아니라 허리 곧은 구간 가운데보다 7.8 mm 아래 (몸체 좌표 (−4, 0, −8.3) mm)
      - 그림 (잡는 점, e^B / e^T) : 
        ![잡는 점과 e^B / e^T](pipeline_block_diagram/v3/v2_grasp_point_eB_eT.png)
    - 베이스 측정[14] : 에피소드마다 L1 또는 L2 (반반)
      - 중력 방향[3] (link0), yaw[1], 위치[3], 속도[3], 각속도[3] (자이로), 센서 모드[1] (0 = L1, 1 = L2)
      - 위치·속도·yaw는 정지 좌표계 기준
      - L1 mocap : 모두 측정 (지연 5–25 ms, 잡음)
      - L2 IMU·AHRS : 자세 + heave·yaw (가속도·각속도 적분 후 고역 통과), surge·sway = 0
    - 그리퍼 드론 yaw 오차[2]
      - (sin 2d, cos 2d) : yaw 규칙 층이 손가락을 드론 허리에 맞췄는지
    - 내부상태[7]
      - 저번 step action[4]
      - phase[3] : 판정 단계 one-hot (접근 / 닫는 중 / 유지)

  - 출력[4]
    - a_xyz[3]
      - TCP 위치 증분 (step당 최대 1.5 cm)
      - clip(−1, 1) × 1.5 cm → 30 Hz라서 최대 0.45 m/s
      - link0 좌표, 직전 목표에 더함
    - a_grip[1]
      - 그리퍼 닫기 1 (한 번 닫으면 유지)
      - −1.16 아래면 닫기 명령, 에피소드당 한 번 (다시 열기·재시도 없음)

  - 행동 규칙 층 [120hz]
    - teacher actor MLP의 출력이 가는 곳, 학습 안 함
    - yaw 규칙 → (a) 붙잡기 → 안전 필터 → IK → PD
      - yaw 규칙 : 그리퍼 yaw를 드론 yaw 추정에 맞춤 (2 rad/s, 닫기 명령 뒤 멈춤)
      - (a) 붙잡기 : TCP 목표를 정지 좌표계에 붙잡아 둠 (베이스가 흔들려도 목표가 같이 흔들리지 않게)
      - 안전 필터 : 작업 공간 상자, 프로펠러 금지 구 (반지름 + 3 cm), 리시 cap
      - IK → 관절 한계 1.5 rad/s, 9 rad/s²

  - 구조에 없는 것 :
    - 예측기 미래 입력
      - 관문 1에서 미래 입력이 없는 teacher가 모든 조건에서 더 좋았음
    - 기억(이력)
    - 이미지 (드론 추정만 받음, 이미지는 student가 받음)

  - critic
    - 구조 : MLP[106,256,128,64,1]
      - 출력 1 = 상태 가치 V(s) (스칼라)
      - 학습 때 PPO advantage 계산에만 쓰고 배포 안 함
    - 106 : actor 입력 56 + 특권 참값 50
    - privileged 입력값[50] : 측정 모델을 안 거친 참값
      - 드론 참값[15] : 위치 3, 속도 3, yaw 2, 자세(쿼터니언) 4, 각속도 3 (link0)
      - 잡는 점의 TCP 좌표[3] : 판정이 쓰는 값
      - 베이스 참값[21] : rpy 3, 각속도 3, 선속도 3, Stewart 운동 명령과 그 속도 12
      - 그 에피소드에 뽑힌 측정 오차[6] : 마커 지연, 마커 잡음 배율, 마커 끊김 확률, mocap 지연, IMU 지연, L2 여부
      - 드론 접촉력[3], 남은 시간[1], curriculum 단계[1]
    - 비대칭 actor-critic : actor는 측정값만, critic은 참값까지 → 가치 추정이 정확해져 학습이 안정적

  - 학습 : PPO, 30 Hz, γ 0.995, 4096 env × 24 step × 3000회
    - 물리 120 Hz, decimation 4
    - lr 1e-4 (adaptive, KL 0.01), clip 0.2, entropy 0.003, 5 epoch × 4 minibatch
  - 코드 : `tasks/grasp_v2/env_cfg.py` `ObservationsCfg`, `agents/rsl_rl_ppo_cfg.py` `TeacherPPORunnerCfg`




- 최종 student 구조
  - 그림 : ![v2 student 입력과 출력](pipeline_block_diagram/v3/v2_student_io.png)
  - 이름 : Ours-C (ii), run `v2_rvii_augmd`
    - 구조 이름 : 후보 2-R + M (2-R = 후보 1 + e(τ) 위 GRU, M = 허리 후보 토큰)
  - `-Stab-Yaw-StudentF-NoFutTeacher-Aruco` + 관절 가속 한계 9 rad/s² + L2 IMU
    - StudentF : student에게 예측기 미래 입력을 줌
    - NoFutTeacher : teacher(t9)는 미래 입력 없음, 예측기는 student용으로만 돎
    - Aruco : 드론에 ArUco 스티커를 그려 넣음 (이미지에 보임)
  - 구조 : 상태 query + cross-attention 2개 (이미지, M) + GRU + MLP head[349,256,128,64,4]
    - 매 step 지금 입력 + GRU 상태 (step마다 이어 감)
    - ELU, 입력 정규화, 가우시안 std 초기 0.05 (증류라 std는 거의 안 씀)
  - 입력 : 5 묶음
    - 이미지[4 × 96 × 128]
      - 손목 D456 RGB 3 + depth 1, 128 × 96 (depth는 최대 거리로 나눔, 없는 값 0)
      - 학습 때 증강 : 배경, 색, 잡음, depth 구멍 (드론 모습은 그대로)
    - student 상태[93]
      - teacher actor 입력과 같은 56칸 (단, 마커 추정은 student용 : 현실적 보임 + 추가 끊김)
      - 예측기 베이스 자세[36] : 6 시점 × (x, y, z, roll, pitch, yaw), 정지 좌표계
      - held[1] : 예측기가 드론 점을 잡아 뒀는지
    - 이력[15 × 37] : 지난 0.5 s (15 step)
      - 드론 추정 13, 베이스 측정 14, TCP 위치 3, TCP 목표 3, 지난 행동 4
    - 예측 e(τ)[16 × 3]
      - τ = 0, 0.1, …, 1.5 s 뒤 잡는 점 − TCP 예측 (link0)
      - AR(20) 모델을 베이스 측정 이력 (10 Hz, 8 s 창)에 매 step 다시 맞춰 앞으로 굴림
      - 목표는 정지 좌표계에 붙잡혀 있고, 드론은 지금 자리에 있다고 보고 예측
    - M 토큰[9 × 7] : 허리 후보 9개
      - 후보 위치 : 드론 몸 x −8 / 0 / 8 mm × 높이 −15 / −5 / 5 mm
      - 토큰 = 후보 오차 e_i[3] (e^B + 후보 오프셋), q^S[1], q^D[1], 후보 위치 x, z[2]
      - q^S : 정지 베이스에서 스크립트로 잡아 본 성공률 (고정)
      - q^D : 품질 망 Q가 지금 상황으로 매긴 품질 (매 step)

  - 네트워크
    - 이력 → 1D CNN (32, 32 stride 2) → 64
    - GRU ③ 언제 : [상태 93 + 이력 64 + e(τ) 48] = 205 → hidden 64
    - query 입력[221] = 상태 93 + 이력 64 + GRU 64 → Linear, LayerNorm → query 64
    - 이미지 → CNN 줄기 (conv 3층, stride 2) → 8×8 패치 토큰 192개 × 64 (61 + 위치 u, v + 평균 depth)
    - cross-attention ① 어디 : query가 이미지 토큰 192개를 봄 (8 heads) → 64
    - M 토큰 → MLP (7 → 64 → 63) + 후보 번호 → 토큰 9개 × 64
    - cross-attention ② 어느 : query가 후보 토큰 9개를 봄 (8 heads) → 64
    - MLP head : [221 + 64 + 64] = 349 → 256 → 128 → 64 → 4

  - 출력[4] : teacher와 같음
    - a_xyz[3] : TCP 위치 증분 (step당 최대 1.5 cm)
    - a_grip[1] : −1.16 아래면 닫기 (한 번 닫으면 유지)
    - 배포 때는 평균만 씀

  - 행동 규칙 층 [120hz] : teacher와 같음
    - yaw 규칙 → (a) 붙잡기 → 안전 필터 → IK → PD

  - teacher와 다른 점
    - 이미지를 받음 → 마커가 끊기거나 가려질 때 이미지에서 드론을 찾음
    - 기억이 있음 : 이력 0.5 s + GRU
    - 예측기 미래 입력과 M 토큰을 받음 (teacher t9는 안 받음)
    - critic 없음 (PPO 안 함)

  - 학습 : t9에서 온라인 DAgger 증류 (PPO 없음)
    - student가 움직이고, 지나간 상태마다 t9가 정답 행동을 붙임
    - t9는 자기 입력 56칸을 봄 (이상적 보임의 마커 추정) → 정답은 그대로
    - 손실 : student 평균 행동 대 t9 평균 행동, Huber
    - 1024 env × 24 step × 1500회
    - GRU라서 8 step씩 시간 순으로 역전파 (4 epoch, lr 3e-4)
    - (ii) 방법 : 마커는 student에게만 어렵게
      - 현실적 마커 보임 : 손가락 가림, 거리별 검출률, 거리별 위치 편향
      - student만 추가 끊김 : step마다 U(0.02, 0.06) 확률, TCP–잡는 점 0.1 m 밖에서만
      - 에피소드 50 %에서, 그 끊김 동안 이미지 속 스티커를 흐리거나 덮음
      - 이미지 증강 (augmd) : 마커만 믿고 이미지를 안 읽는 지름길 학습을 막으려고
  - 코드 : `rl/student_models.py` `StudentModel`, `agents/rsl_rl_student_cfg.py` `StudentGruFutureMRunnerCfg`, `env_cfg.py` `use_student`





## v3에서 개선할 점 정리
- teacher policy 성능 평가지표  

- Student policy 성능 평가지표 

- 드론 파지 판정기준 



- 손목 카메라 마운트 변경 
  - 기존 문제 
    - 카메라 c타입-usb 연결선이 마운트에 걸림  
  - 해결방법 
    - ㄱ자형 c타입 연결선 구매(배송 오면 실험 예정)

- teacher policy RL reward 검토
  - 기존 문제 
    - 마지막 부분에 좀 빠르게 드론에 접근 -> 드론 위험. 특히 sim2real gap이 있는 상황일 시 더 위험해보임 
    - Curriculum의 난이도 등에 대해 조정해야 함

- 드론 에셋을 좀 더 

- 드론 위치를 팔이 reachable & 카메라에 관측되는 지역의 다양한 영역으로 확대 
  - 지금은 너무 드론 스폰 위치가 작아서 문제가 있다 
  - 이 좁은 범위에서는 정책이 위치를 거의 외워서 풀 수 있다.


- teacher 구조 후보



- student 구조 후보 




## 참고: RB10-1300E 도달 영역
출처 : https://rainbowrobotics.github.io/rb_cobot_docs/manual/product_introduction/robot_workarea

![RB10-1300E 도달 영역](pipeline_block_diagram/v3/RB10-1300E_reachable_area.png)

![RB10-1300E 도달 영역 (A·B 설명, 기울인 시점·정면 시점)](pipeline_block_diagram/v3/RB10-1300E_reachable_area_2.png)

- 작업 영역은 어깨 관절 중심을 기준으로 한 **반지름 1300 mm 구**다.
- **A. 특이점 영역**: 베이스 수직축을 둘러싼 **반지름 150 mm 원기둥**. Cartesian 좌표로 움직일 때 제한된다.
- **B. 작업 가능 영역**: 구 안에서 A를 뺀 부분.
- 1300 mm가 어깨에서 어느 점(플랜지 또는 손목)까지의 거리인지는 그림에 적혀 있지 않다.
- 출처: https://rainbowrobotics.github.io/rb_cobot_docs/manual/product_introduction/robot_workarea



