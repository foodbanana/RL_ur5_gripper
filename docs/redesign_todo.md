# 구조 재설계 때 수정할 목록 (attnI 기준)

2026-12-07 ~ 12-09에 attnI(이미지 patch attention 학생, `docs/attention_grasp_structures.md` 18·21절) 구조를
입력부터 행동·판정까지 하나씩 살펴보며 나온 약점 목록. 지금 바로 고칠 항목이 아니라, **드론 에셋·카메라 위치·로봇팔을 바꾼 뒤
구조를 다시 설계할 때** 반영할 항목이다.

- 기준 run: `logs/rsl_rl/drone_grasp_ur5_attention/2026-12-02_13-16-41_attnI_s42/model_1999.pt`
- 대부분 코드와 기존 기록을 읽고 정리한 것이다. 측정하지 않은 항목은 "미확인"으로 표시했다.

## A. 정책 구조 (attention)

1. **블록 ①(베이스 과거 60 + 미래 5 토큰)이 시점을 고르지 못한다.**
   - query가 팔 상태 24개(`att_arm`)뿐이라 드론 정보가 없다. 잡기 단계(닫기 플래그·그리퍼 각도)는 알지만 접촉까지 남은 시간은 모른다.
   - 구조 A 기록(`outputs/attention/attnA/attention.npz`, env 4 × 720 step): 시간 attention이 거의 균등
     (엔트로피 4.05, 균등 4.17), 미래 5토큰 합 0.226(균등 0.077), 닫기 전 0.175 → 닫는 중 0.269, 시간에 따른 변화 거의 없음.
   - 시점 선택은 미래 구간(닫는 동안의 베이스 움직임)에서만 의미가 있고, 과거 2 s는 운동 상태 추정용이라 요약이면 충분하다.
   - 드론 히스토리를 별도 블록에 병렬로 넣는 것만으로는 부족하다. 구조 A는 마커 10개를 받았지만 여전히 균등에 가까웠다.
   - 후보: 순차 query(드론 요약 z_drone → 블록 ① query), B/G식 시점별 상대 토큰(τ초 뒤 잡을 지점 − 손 위치),
     드론·베이스 토큰 self-attention. 블록 ① 제거 / 균등 평균 / flatten + MLP ablation.
   - attnI 자체의 블록 ① 가중치는 기록한 적 없음(미확인).
2. **표준 Transformer 요소가 없다.** residual·FFN·self-attention 없이 query 1개로 한 번 풀링(attention pooling)한다.
   패치끼리, 시점끼리 정보를 주고받지 않는다. teacher T는 블록 ①에 self-attention 1층이 있다.
3. **head당 4차원**(d 64, head 16). 8 × 8 등과 비교한 적 없음.
4. **스케일**: τ·u·v·평균 depth가 64칸 중 1~3칸이라 토큰 LayerNorm 뒤 영향이 약하다. z₁·z₂는 정규화 없이 정규화된 q_in과 concat된다.
5. **단순 baseline과 항상 비교**: 프레임 스택 + CNN/MLP, GRU. 현재 CNN 이미지 학생 `is3`가 attnI보다 4~8 %p 높다.

## B. 이미지 입력

6. **해상도 128×96**(640×480을 가로세로 1/5, 시야 동일)은 VRAM(롤아웃 저장 6,144장: 128×96 약 1.2 GB vs 640×480 약 30 GB)과
   렌더링 속도 때문에 정한 값. ablation·VRAM 측정 없음. 새 카메라·드론에서 드론이 몇 px인지 보고 해상도·patch 크기를 다시 정한다.
   uint8 저장도 검토.
7. **1프레임, 팔 히스토리 없음** → 드론 움직임 방향을 알 수 없다.
8. **depth**: 0이 "측정 불가"(0.14 m 미만, 2 m 초과, 반사 없음)인데 patch 평균 depth에 섞인다. 잡기 직전(약 0.11 m)에는 depth가 없다.
9. **heat map은 16 head 평균**(`average_attn_weights=True`). head별 heat map, patch 가리기 실험 필요.
   현재 영상: `outputs/attention_overlay/attnI_image.mp4`.

## C. 베이스·예측기

10. Conv1d(k5, 2층)는 최신 토큰이 zero padding 영향을 받는다. 2층은 논문 map CNN을 따른 것이고 ablation 없음.
11. 예측기 입력의 IMU z −9.81은 `in_mean`과 중복. 앙상블 std는 실제 오차보다 3~6배 작다(attnI는 std를 쓰지 않음).

## D. 그리퍼

12. **latch**: a[6] < 0이면 닫히고 에피소드 끝까지 유지(데이터 수집 규칙 "한 번 시도" + 탐색 노이즈에서도 0.6 s 이상 닫히도록).
    - 헛잡음(empty close, 62° 초과 + 접촉 없음)은 지표(`Judge/empty_close`)만 있고 종료·벌점 없음
      (`empty_close` 벌점은 "절대 닫지 않기"를 가르쳐서 뺐다, `docs/rl_design.md`). 손가락이 닫힌 채 12 s 시간 초과까지 진행.
    - 정책은 다시 열고 재시도하는 행동을 배우지 못한다.
    - 후보: 헛잡음 시 종료 / 헛잡음 시 자동 열기 + latch 해제 / latch 대신 최소 유지 시간.
      재시도를 허용하면 teacher부터 다시 학습.
    - 닫는 시점 게이트(`close_gate_speed`)는 이미 시험했고 효과 없음(`docs/attention_grasp_structures.md` 22.2 ③:
      평가 때만 켜면 big 81.6 → 72.3 %, 게이트로 학습한 선생 `try30gate`도 대조군보다 낮거나 비슷).
    - attnI의 헛잡음 비율 미확인.
13. **손실·행동 형식**: 그리퍼는 부호만 의미가 있는데 Huber는 raw 크기로 계산 → 0 근처 부호 오류가 거의 벌점이 없다.
    그리퍼 BCE, teacher 팔 행동을 [−1, 1]로 자른 뒤 손실 계산 검토. 열기/닫기 2값뿐(실물 RH-P12-RN은 전류(힘) 제어 가능).

## E. 팔 행동 처리 (`InterpolatedRelativeJointPositionAction`)

14. **EMA 스무딩** a_s = 0.5·a + 0.5·a_s(이전): 시간 상수 약 48 ms, 차단 약 3.3 Hz. 떨림(약 ±0.1/step)·탐색 노이즈를 줄이고
    VLA 시연을 차분하게 하려고 넣었다. 지연 0~1 step + 보간과 합쳐 명령→움직임 최대 약 100 ms. 닫는 동안 빠른 베이스 상하
    움직임을 따라가는 데 불리할 수 있다. 정책 관측은 스무딩 전 raw 행동.
    켬/끔·s 값 비교, `action_rate` 벌점과 비교.
    - `base_feedforward`(베이스 수직 속도 상쇄)는 이미 시험했고 효과 없음, big은 오히려 하락
      (22.2 ②: `try29ff` vs 대조군 `try31ctl` big −4.9 %p, 22.3: 처음부터 켠 `try32ff` vs `try32ctl` big −10.6 %p).
15. **감속 규칙이 마커를 쓴다**: attnI 학습 설정은 "마커 없는" 이미지 학생인데도 거리·드론 속도를 마커 측정값으로 계산했다
    (`grasp_distance="marker"`, `drone_velocity="marker"`). goal은 실제 관절 위치를 보지 않고 누적된다.
    - 손목 이미지로 잡는 점을 추정해 감속하는 방식이 이미 구현·평가됨(23.2, `drone_pose.params.source=image`, `outputs/drone_image/est_v2.pt`):
      `is3` + PPO에서 마커 공백 조건 대비 big +11.5 %p. attnI에는 적용해 보지 않음. 실물 영상 검증은 남음.
    - 마커 속도 필터는 칼만으로 바꾸면 평가만으로 B4가 전 조건 상승(23.1). 기본값은 아직 EMA.

## F. 잡은 뒤, 실패, 판정

16. **잡은 뒤 유지 위험**: GRASPED 이후 팔 goal이 베이스 기준으로 고정(`hold_after_grasp`), 자세 보정 없음.
    HELD의 그리퍼 기울기 ≤ 10°는 베이스 기준(월드 아님), 유지는 2.5 s만 본다. 실물에서 오래 들고 있거나 베이스가 기울면
    미끄러짐·낙하 위험. 쥐는 힘(2배 불확실)·마찰(박스 당김 시험 보정값)도 실물과 다를 수 있다.
    - 코드상 의심(미확인): hold로 step = 0이 된 뒤에도 감속 규칙(relative 모드)이 실행된다. 학생 환경에서는 드론 속도가 마커 추정값이라
      손가락이 마커를 가리면 오래된 값이 유지되어 잡은 뒤에도 팔이 움직일 수 있다. attnI 평가에서 GRASPED 이후 관절 속도로 확인.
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

## G. 물리·시스템 식별

20. 관절 게인은 데이터 수집 저장소(`data_collection_ur5_gripper`)의 `isaacsim/config/drive_gains.yaml`·`compute_gain_seed.py`에서 왔다
    (I = 시뮬레이터 질량행렬, 무작위 자세 중 최대 / 팔 Kp = I·ω², 그리퍼 Kp = 2.28 / 0.05 / Kd = 2√(Kp·I), ζ = 1).
    실측이 아닌 값:
    - 팔 armature 0 (UR 회전자 관성 비공개)
    - 그리퍼 armature 0.01: 솔버 수렴용 튜닝값, 그리퍼 I의 약 96%
    - 쥐는 토크 2.28 N·m = 400 mA ≈ 손가락당 20 N × 2 × 0.057 m. 사양 170 N이 손가락당인지 합계인지 미확인(2배 차이 가능)
    - 닫힘 시간 2.2 s(실측 약 2.24 s, 임시), 가속 구간 없음(실물 Profile Acceleration 300)
    - 관절 마찰, 제어기 지연 미식별
    - 할 일: 실물 UR5 + RH-P12-RN에 계단·사인 입력, 전류·각도로 armature·마찰·지연·쥐는 힘·닫힘 시간 식별(또는 제조사 자료·논문).
      로봇팔·그리퍼를 바꾸면 게인 계산(I → Kp → Kd)부터 다시.

## H. 학습

21. sine 베이스 운동으로만 증류, 이미지 노이즈 level 0.425까지만, PPO 미세 조정 없음(증류는 teacher를 넘기 어렵고,
    정보 차이로 따라 할 수 없는 상태에서는 평균 행동을 배운다).
    - 학생 PPO 2단계는 B4·`is3`에서 확실한 개선으로 확인됨(22.2 ①: B4 + PPO 399 big 79.7 → 86.2 %, `is3` + PPO 399 big 74.8 → 81.4 %).
      attnI에는 아직 하지 않음. big 위주 증류(가중치 2.0)는 효과 없음(22.2 ④).

## 참고 메모 (수정 대상 아님)

- 팔 최대 step 0.05 rad = 1.5 rad/s × 1/30 s. 데이터 수집 저장소의 텔레옵·실물 정책 클라이언트 `max_joint_speed`에서 왔다
  (과제에 맞춰 튜닝한 값 아님). 정책 주기를 바꾸면 같이 바꾼다. 관절 한계 여유 0.05 rad도 텔레옵과 같다.
- 실물 정책 클라이언트는 goal을 측정 관절 위치 ±0.08 rad로 자르지만(max_lead) RL 환경에는 없다(대신 추종 오차 5°에서 protective stop).

## 바로 측정할 수 있는 미확인 항목

- attnI의 헛잡음(empty close) 비율: 학습 로그 `Judge/empty_close`
- attnI GRASPED 이후 관절 속도: hold 중 감속 규칙 의심(16번)
- attnI 블록 ①의 실제 시간 attention 분포: `scripts/record_attention.py`(구조 A, B용. `last_attention`을 읽으므로
  attnI에도 쓸 수 있을 것으로 보이나 시험하지 않음)
