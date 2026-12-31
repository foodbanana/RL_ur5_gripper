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



- teacher 구조
  - 최종 teacher = t9 (`-Stab-Yaw-NoFuture` + 관절 가속 한계 9 rad/s² + L2 IMU)
  - actor : MLP 56 → 256 → 128 → 64 → 4 (ELU, 입력 정규화, 가우시안 std 초기 0.5)
    - 입력 56 : 팔·그리퍼 상태 20 / 드론 추정 13 / 베이스 측정 14 / 그리퍼–드론 yaw 오차 2 / 지난 행동·판정 단계 7
    - student도 잴 수 있는 값만 (드론·베이스는 측정 모델을 거친 값 : 잡음, 지연, 끊김)
  - 출력 4 : TCP 위치 증분 3 (step당 최대 1.5 cm) + 그리퍼 닫기 1 (한 번 닫으면 유지)
    - 그 아래는 학습 안 하는 층 (120 Hz) : yaw 규칙 → (a) 붙잡기 → 안전 필터 → IK → PD
  - critic : 106 (actor 입력 56 + 특권 참값 50) → 256 → 128 → 64 → V, 학습 때만
  - 없는 것 : 예측기 미래 입력, 기억(이력), 이미지
  - 학습 : PPO, 30 Hz, γ 0.995, 4096 env × 24 step × 3000회
  - 코드 : `tasks/grasp_v2/env_cfg.py` `ObservationsCfg`, `agents/rsl_rl_ppo_cfg.py` `TeacherPPORunnerCfg`
  - 그림 : 
    ![v2 teacher 입력과 출력](pipeline_block_diagram/v3/v2_teacher_io.png)


- student 구조


- policy 입력 
  - 이미지

  - depth 

  - proprio


  - imu 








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



