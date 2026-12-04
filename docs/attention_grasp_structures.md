# Attention 기반 드론 잡기 정책 구조와 base 움직임 예측 (설계안)

작성일: 2026-11-30 · 상태: **구현 완료(15절), 학습 전** · 관련: [moving_base_and_student.md](moving_base_and_student.md) 17절(미래 정보 기준선),
`~/moving_base_prediction`(사용자 레포: 선박 운동 예측기 비교)

목적: 움직이는 base(Stewart, 나중에 배) 위의 UR5가 떠 있는 드론을 아래에서 잡는 정책에 **attention 기반 encoder**와 **base 움직임 정보
(IMU·FK, 미래 예측)**를 넣는 구조를 정리한다. 논문 작성을 위해 서로 다른 구조 세 가지(A·B·C)와 예측 모델 후보, 비교 방법을 함께 둔다.
블록도용 상세(블록·크기·화살표·학습 단계)는 [12절](#12-블록도용-상세-설명), 실물 ArUco 사용은 [13절](#13-실물에서-aruco-마커로-쓰기),
해석 그림(heat map)은 [14절](#14-해석-그림-attention-heat-map-gate-보조-예측).

---

## 1. 참고 논문: Attention-Based Map Encoding for Learning Generalized Legged Locomotion

He, Zhang, Jenelten, Grandia, Bächer, Hutter (ETH Zurich · Disney Research), arXiv 2506.09588 (2025). 레포 루트의 PDF.

- **구조**: 높이 지도(L×W×3, 점마다 로봇 기준 x, y, z) → z만 CNN 2층(kernel 5, zero padding으로 크기 유지, 16 → d−3 채널)
  → 점마다 주변 지형 특징에 3D 좌표를 붙여 (L·W)×d → **Key / Value**. 고유수용 감각(몸 속도·각속도·중력·관절·이전 행동) → Linear
  → 1×d → **Query**. Multi-Head Attention(d = 64, head 16, query 1개) → map encoding(1×d) + 고유수용 감각 → MLP → 관절 행동.
- **핵심**: query가 몸 상태라 볼 곳이 상태에 따라 달라진다(state-dependent attention). 지도를 CNN으로 줄이지 않아 **점 하나하나**에
  attention을 준다. 감독 없이 attention이 **다음 발 디딜 곳**에 모인다.
- **학습**: Stage 1 기본 지형 + 완벽한 지각 → Stage 2 어려운 지형 + 관측 잡음·지도 드리프트·밀기·질량·마찰 랜덤화로 이어서 학습.
  actor와 critic은 encoder를 공유하고 critic은 특권 정보를 씀. 처음부터 전부(C2)나 처음부터 잡음(C3)은 더 나빴음.
- **비교(ablation)**: Transformer encoder, CNN down-sampling, ViT보다 좋음. 특히 처음 보는 지형에서.
- **해석**: encoder = 계획기(발 디딜 곳 선택), 뒤쪽 MLP = 전신 제어기(추종).

## 2. 지금까지의 기준선 (MLP, 마커 학생, Stewart)

[moving_base_and_student.md](moving_base_and_student.md) 17절. mid hover, 256회 × 평가 seed 2개, 학습 seed 2개 평균. 값은 긴 공백 없음 / 기본 조건(공백 1 %).

| 학생 | 선생 | 미래 정보 | small | mid | big |
|---|---|---|---|---|---|
| `ss8b` | `try28s` | 없음 | 90.5 / 83.6 | 88.1 / 80.3 | 69.3 / 55.9 |
| B2 | B1 | 정확한 미래 | 90.2 / 83.7 | 86.9 / 78.1 | 61.9 / 50.1 |
| B3 | B1 | 예측(MLP) | 94.3 / 87.3 | 90.2 / 83.0 | 68.1 / 56.0 |
| **B4** | `try28s` | **예측(MLP)** | **94.0 / 87.8** | **92.5 / 85.2** | **79.7 / 65.7** |

- 지금 학생: 입력 80개 × 10스텝(0.33 s)을 평평하게 붙인 MLP 256-128-64.
- 예측기(B4): 과거 2 s FK·IMU → 0.1 / 0.2 / 0.3 / 0.5 / 1.0 s 윗판 자세 변화, 등속 외삽 + MLP 보정(`mdp.BaseMotionPredictor`).
- 선생은 미래 정보로 좋아지지 않았음(B1b, 사인파). 선생에 따라 학생이 7~10 %p 달라짐(C vs `ss8b`).
- Stewart 움직임 소스: 사인파 합(학습) + **Pohang00 roll·pitch·yaw 재생**(`assets/stewart.py` `POHANG00_REPLAY`, train / test 구간).

---

## 3. 구조 A: 상태 query 교차 attention (State-Query Cross-Attention)

**attention이 고르는 것**: 언제의 base 움직임(과거·미래)을 볼지, 어느 드론 측정값을 믿을지.

```
                     ┌──────────────── Query ────────────────┐
 팔 상태 (관절 12, 그리퍼 1, TCP 3, 직전 행동 7, 닫기 1) ─ Linear ─▶ q (1×64)
                                                              │
 [토큰 B: base 시간 토큰]                                         ▼
  과거 2 s 60스텝 (FK 자세 6, 변화율 6, IMU 6) ─ 1D CNN(k=5) ─┐   MHA_base (d 64, head 16)
  + τ = −2.0 … 0 s                                           ├─▶ K,V ─▶ z_base (1×64)
  미래 5시점 (0.1·0.2·0.3·0.5·1.0 s 자세 변화 6) ─ Linear ────┘
  + τ = +0.1 … +1.0 s   (선생: 정확한 미래, 학생: 예측기)
                                                              │
 [토큰 A: 드론 측정 토큰]                                         ▼
  최근 마커 측정 10개 (위치 3, 자세 4, 나이 1) + τ ─ Linear ───▶ MHA_drone ─▶ z_drone (1×64)
  (나중에 이미지 학생: depth 패치 토큰 + 각 패치의 3D 좌표 → 논문과 가장 비슷)
                                                              ▼
            [팔 상태, z_base, z_drone] ─▶ MLP 256-128-64 ─▶ 행동 7 (관절 6 + 그리퍼)
  critic: 같은 encoder 공유 + 특권 정보(실제 드론·base 상태, 접촉) ─▶ 가치
```

| 논문 | 구조 A |
|---|---|
| 지도의 점 | 시간 축의 점(과거 60 + 미래 5), 드론 측정값 10개 |
| CNN 주변 특징(크기 유지) | 시간 방향 1D CNN(kernel 5, 길이 유지): 시점마다 속도·가속도 경향 |
| 점의 3D 좌표 | 시간 좌표 τ(과거 음수, 미래 양수), 마커 측정은 나이도 |
| 다음 발 디딜 곳에 attention | 닫기 직전 중요한 미래 순간(윗판이 올라오는 때), 믿을 만한 마커 측정에 attention(기대) |

- 토큰 묶음마다 MHA를 따로 둔다 → attention 지도를 시간 축과 드론 측정 각각 해석.
- 과거·미래를 한 집합에 넣고 τ로 구분 → 정책이 과거를 볼지 미래를 볼지 고름.
- 마커 측정을 토큰으로 → 오래된(나이 큰)·가려진 측정을 무시하는 법을 배울 수 있음(지금 MLP는 10스텝을 평평하게 붙임).
- 장점: 토큰 구성이 단순, B·C의 공통 부품(시간 토큰, `AttentionModel`). 단점: 기구학 사전 지식은 없음.

## 4. 구조 B: 잡을 지점 후보 attention (Intercept-Point Attention)

**attention이 고르는 것**: 드론을 잡을 미래 시점·지점. 논문의 "다음 발 디딜 곳 선택"을 가장 직접 옮긴 구조.

```
 미래 시점 τ_k (0.1 … 1.5 s, 예: 15개)마다 "잡을 지점 후보" 토큰 하나:
   예측한 드론 잡는 점 위치 (팔 base 좌표, base 미래 움직임 + 드론 움직임 반영) 3
   + 지금 TCP에서 그 점까지 거리·방향 3, 필요한 TCP 속도 1 (= 거리 / τ_k)
   + 도달 가능성 (IK 여유·관절 한계까지 거리) 1, 예측 불확실성 1, τ_k 1
      └─▶ 1D CNN(k=3, 시간 방향 주변 특징) ─▶ K, V (15 × 64)
 Query: 팔 상태 + 그리퍼 상태 ─▶ Linear ─▶ q
      ─▶ MHA ─▶ z_catch  ─▶ [팔 상태, z_catch] ─▶ MLP ─▶ 행동 7
                     └─ (선택) 보조 출력: 닫기 시점 τ* 분포 (attention 가중치 자체)
```

- base 미래 예측과 드론 위치 예측을 합쳐 **팔 기준 상대 궤적**으로 바꾸고, 그 위의 점들을 후보로 둔다. 정책은 잡을 수 있고 너무 빠르지 않은
  순간에 attention을 주게 된다.
- 드론 미래 위치: 마커 측정의 EMA 속도 외삽(지금 감속 처리와 같은 값). 제자리 비행이라 base 미래가 주된 부분.
- 장점: 해석이 가장 분명함(attention 가중치 = 언제·어디서 잡으려 하는지). 기구학 정보(도달 가능성·필요 속도)를 넣어 모델 기반 계획기
  (intercept 계획)와 학습의 중간 형태 → 논문 Discussion의 "encoder = 계획기, policy = 추종기" 해석과 맞음.
- 단점: 토큰 생성에 예측기와 IK 계산 필요. 예측이 틀리면 후보 전체가 틀림 → 불확실성 특징, Stage 2 잡음.
- 논문 주장 후보: "attention이 감독 없이 잡을 시점을 고른다."

## 5. 구조 C: 믿음 상태 encoder (Belief Encoder, gated attention + 보조 예측)

**기억·gate가 고르는 것**: 마커 측정을 믿을지, 기억을 쓸지. 논문이 인용한 Miki 2022(ANYmal 실외 보행)의 belief encoder 방식.
따로 학습한 예측기 없이 **정책 안에서 예측을 함께 배운다**.

```
 매 스텝 입력: 팔 상태, 마커 측정(가림·나이 포함), FK, IMU, 직전 행동
      ─▶ GRU (기억) ─▶ h_t
              ├─▶ gate g_t = σ(W h_t)  : 마커가 믿을 만할 때는 측정값을, 공백일 때는 기억을 씀
              │      z_t = g_t ⊙ enc(마커 측정) + (1 − g_t) ⊙ enc(h_t)
              ├─▶ 보조 decoder 1: 실제 드론 상대 위치·속도 복원 (선생 특권 정보가 정답)
              └─▶ 보조 decoder 2: 미래 base 자세 0.1~1.0 s 예측 (정확한 미래가 정답)
      [팔 상태, z_t] ─▶ MLP ─▶ 행동 7
 학습 손실 = 증류(또는 PPO) + λ1·드론 복원 + λ2·미래 base 예측
```

- 미래 예측이 보조 과제 → 정책이 행동에 필요한 방향으로 예측을 배우고, 팔 반동처럼 따로 만든 예측기가 모르는 효과도 정책 rollout에서
  함께 배움(사용자 레포 Gazebo exo_hold 결과와 같은 효과).
- 장점: 마커 공백에 강함(gate) → 지금 큰 약점(긴 공백 시 성공률 하락)을 직접 겨냥. 예측기를 따로 관리할 필요 없음(정책이 바뀌어도 함께 맞춰짐).
- 단점: RNN이라 학습이 느리고 불안정할 수 있음. 해석은 A·B보다 약함(gate 값, 보조 예측 오차로 해석).
- 논문 주장 후보: "예측을 정책과 함께 배우면 따로 만든 예측기보다 낫다(또는 같다)."

## 6. 세 구조 비교

| | A. 상태 query 교차 attention | B. 잡을 지점 후보 attention | C. 믿음 상태 encoder |
|---|---|---|---|
| attention / 기억이 고르는 것 | 볼 시점, 믿을 측정 | **잡을 시점·지점** | 측정을 믿을지, 기억을 쓸지 |
| 미래 정보 | 예측기 출력을 토큰으로 | 예측기로 상대 궤적 후보 생성 | **정책 안에서 보조 과제로 학습** |
| 팔 반동 반영 | 예측기가 모름(13·14번 모델로 가능) | 예측기가 모름(같음) | rollout으로 함께 학습 |
| 해석 | 시간 축 attention 지도 | **잡을 시점 attention 지도** | gate, 보조 예측 오차 |
| 기구학 사전 지식 | 없음 | **있음**(도달 가능성·필요 속도) | 없음 |
| 마커 공백 대응 | 오래된 토큰 무시 | 예측 후보의 불확실성 | **gate + 기억** |
| 구현 난이도 | 중간 | 높음(토큰 생성기) | 중간(RNN + 보조 decoder) |
| 논문과의 거리 | 가까움(대상만 시간) | **가장 가까움**(발 디딤 → 잡을 지점) | 인용 논문(Miki) 방식 |

구현 순서 추천: **A**(공통 부품) → **B**(논문 핵심 주장을 잡기로 가장 직접) → **C**(마커 공백·팔 반동 비교군).

---

## 7. base 움직임 예측 모델 후보

실제 환경에서 무엇이 가장 좋을지 미리 알 수 없으므로 성격이 다른 계열을 고루 넣고 같은 방식으로 비교한다. Stewart는 위치 제어라
팔 영향이 작다(Pohang 재생에서 윗판 추종 오차 최대 0.18°). 실제 배를 위해 팔 정보 변형(13·14)도 둔다.

| # | 계열 | 모델 | 출처 | 환경 안 GPU 배치 | 특징 |
|---|---|---|---|---|---|
| 0 | 기준 | Persistence(변화 없음) | 사용자 레포 | 쉬움 | 모든 skill의 기준 |
| 1 | 기준 | 등속 / 등가속 외삽 | 우리 | 쉬움 | FK 변화율, 짧은 lead에서 강함 |
| 2 | 적응 선형 | AR 이동 창(10 s, p = 15, 매번 다시 맞춤) | 레포 | 가능(env마다 최소제곱) | 학습 불필요, 실제 바다에서 강함 |
| 3 | 적응 선형 | RLS-AR(망각 계수) | 레포 [14] | 쉬움(재귀 갱신) | 가장 가벼운 적응형 |
| 4 | 적응 선형 | ARMA + Kalman | 레포 [16] | 가능 | 분산(불확실성)도 냄 |
| 5 | 혼합 | **하이브리드 AR + 선형 잔차** | 레포(최고) | 가능 | 실제 바다·Gazebo 모두 1위 |
| 6 | 혼합 | 하이브리드 AR + GRU 잔차 | 레포 | 가능 | 레포에서 5보다 낮음, 비교용 |
| 7 | 고정 선형 | DLinear / NLinear | 레포 [06] | 쉬움 | 딥러닝 비교의 필수 기준 |
| 8 | 신경망 | **MLP**(등속 + 보정, B4) | 우리 | 쉬움 | RL에서 big +10 %p 확인(사인파 학습) |
| 9 | 신경망 | GRU / LSTM(seq2seq) | 레포 [02][03] | 가능 | 레포에서 AR보다 낮음 |
| 10 | 신경망 | TCN(1D 시간 CNN) | 새로 | 쉬움 | 빠름, 구조 A의 1D CNN과 같은 부품 |
| 11 | 신경망 | 작은 Transformer / PatchTST | 새로 | 가능 | attention 논문과 비교하기 좋음 |
| 12 | 주파수 | 적응 다중 사인(harmonic Kalman) | 레포 [16] 변형 | 가능 | 사인파 Stewart에 매우 강하고 실제 바다에 약함 → "쉬운 데이터 착시" 비교군 |
| 13 | 팔 정보 | + 과거 팔 명령 입력(exo_hold) | 레포 | 가능 | 팔 반동 반영, 정책이 바뀌면 다시 학습 |
| 14 | 팔 정보 | 팔 반동 물리 모델 + 파도 예측기(dec) | 레포 | 가능 | 정책이 바뀌어도 유효 |
| 15 | 불확실성 | 앙상블 / 가우시안 출력(5·8·10 위에) | 새로 | 쉬움 | 분산 → 구조 B의 불확실성 특징 |
| 16 | 정책 안 | 보조 과제 예측(구조 C의 GRU) | Miki 2022 | 정책과 함께 | 따로 만든 예측기 없음 |
| – | 상한선 | 정확한 미래 | 우리 | – | 선생·상한선 전용 |

- 레포에서 약했고 환경 안에서 무거운 Fourier LS, GPR, EMD-ARMA는 뺐다.
- 예측 목표: Stewart에서는 미래 명령 자세(Pohang 재생에서는 곧 기록된 배 움직임). 실제 배에서는 측정한 미래 자세를 목표로 학습.
- 구조별 사용: A는 미래 시간 토큰, B는 잡을 지점 후보 생성(+ 드론 속도 외삽), C는 정책 안의 보조 과제(따로 만든 예측기 없음).

### 예측 모델 비교 방법 (두 단계)
1. **예측 정확도(지도 학습·계산, RL 없음)**
   - 데이터: 사인파 Stewart, Pohang00 train / test 재생(정책이 잡기 하는 중의 FK·IMU), 나중에 Gazebo 팔 움직임 데이터
   - 지표(사용자 레포와 같음): roll·pitch·yaw별·lead별 skill(1 − RMSE / RMSE_persistence), p99, 진폭비, 부호 오류, 계산 시간
     (1024 env × 30 Hz에서 몇 ms)
2. **RL 성능(상위 3~4개만)**: 예측기를 정책 입력에 넣었을 때의 잡기 성공률(B4 방식, 구조 A·B). 최종 기준은 잡기 성공률.

### 팔 영향 확인
같은 Pohang 재생 구간을 팔 고정 / 정책으로 팔 움직임 두 경우로 돌려 윗판 자세 차이를 잰다(사용자 레포 Gazebo 팔 영향 분석과 같은 방식).
13·14번 모델이 필요한지를 이 결과로 정한다.

---

## 8. 학습 단계

| 단계 | 내용 | 이유 |
|---|---|---|
| 0. 초기화 | 지금 선생 `try28s`를 새 구조로 증류(약 1.5 h) | 논문은 처음부터 PPO로 며칠. 출발점을 빠르게 |
| 1. 선생(완벽한 정보) | 실제 드론 자세 토큰 + 정확한 미래, 사인파 움직임, PPO | 논문 Stage 1 |
| 2. 실물용 이어서 학습 | 마커 토큰(가림·공백), 예측한 미래, 사인파 + Pohang train, critic은 특권 정보, PPO | 논문 Stage 2. 증류 없이 바로 실물용 정책 |
| (비교) 증류 방식 | 1단계 선생 → 학생 DAgger(지금 방식) | 두 방식 비교 |

- 2단계 방식을 제안하는 이유: 선생에 따라 학생이 7~10 %p 달라졌다(2절). 증류를 거치지 않으면 이 문제를 피할 수 있다.

## 9. 비교 실험 (논문 Fig. 6 방식)

| 이름 | 구조 | 미래 정보 |
|---|---|---|
| 기준 `ss8b` / B4 | MLP(지금) | 없음 / 예측 |
| A0 | 구조 A | 없음(과거 토큰만) |
| A1 | 구조 A | 예측한 미래 토큰 |
| A2 | 구조 A | 정확한 미래(상한선) |
| A3 | 같은 토큰 + Transformer encoder 또는 평평한 MLP | 예측 |
| B1 | 구조 B | 예측 기반 후보 |
| C0 / C1 | 구조 C | 보조 손실 없음 / 있음 |

- 공통: 같은 관측 정보, 같은 학습 단계, 학습 seed 2개 이상(seed 사이 차이 1~7 %p).
- 평가: 사인파 small·mid·big, **Pohang test**, 긴 공백 조건(마커 1 % 공백).
- ablation: A·B에서 미래 토큰 빼기 / C에서 보조 손실 빼기 → 미래 정보와 보조 과제의 기여 분리.
- 해석 그림: 시간 축 attention(닫기 직전 미래 토큰을 보는지), 마커 토큰 attention(오래된 측정을 무시하는지), 구조 B의 잡을 시점 분포, 구조 C의 gate.

## 10. 구현 메모

- **모델**: RSL-RL 5.5의 `CNNModel`처럼 `MLPModel`을 상속하고 `get_latent`만 바꾼 `AttentionModel`(설정의 `class_name`으로 선택).
  actor·critic encoder 공유는 PPO 설정에서 확인 필요.
- **관측**: 토큰 그룹은 Isaac Lab history를 평평하게 펴지 않고(`flatten_history_dim=False`) (N, T, F) 모양으로 받음. 미래 토큰은
  `mdp.stewart_future_pose`(정확) / `mdp.stewart_predicted_future`(예측).
- **계산량**: 토큰 약 75개 × 1024 env는 MLP보다 조금 느린 정도. 이미지 패치 토큰은 무거워 나중에(새 드론 에셋 이후).
- **안정성**: attention이 들어간 PPO는 불안정할 수 있음 → LayerNorm, 낮은 learning rate로 시작.
- **시간 예상**: 코드 약 반나절, 0단계 1.5 h, 1·2단계 학습당 3~5 h.

## 11. 정할 것

1. 토큰 범위: base 시간 토큰 + 마커 측정 토큰 먼저, 이미지 패치 토큰은 새 드론 에셋 이후(제안)
2. 학습 방식: 논문식 2단계(증류 없이), 증류 방식, 또는 둘 다
3. 예측기: 7절 1단계 비교 결과로 선택(상위 3~4개를 RL 비교로)
4. 팔 영향: 7절 측정 결과로 13·14번 모델 포함 여부

---

## 12. 블록도용 상세 설명

공통 규칙: 정책 스텝 30 Hz, 크기는 env 하나 기준. **팔 상태(Q-입력)** = 관절 각도 6, 관절 속도 6, 그리퍼 1, TCP 위치 3, 직전 행동 7,
닫기 명령 1 = 24. **행동 처리**는 지금과 같다: 관절 목표 변화량 → 보간 관절 위치 명령, 잡는 점 근처 드론 기준 상대 속도 제한(마커 추정
드론 속도, FK base 속도), 그리퍼 닫기 래치.

### 12.1 구조 A: 상태 query 교차 attention

**한 줄 설명**: 지금 팔 상태를 query로 삼아 base 움직임의 과거·미래 시점들과 최근 드론 측정값들 중 지금 필요한 것에 attention을 주고, 그
요약으로 행동을 정한다.

```
[환경] → [입력 4묶음] → [Encoder (토큰화 + 2개 MHA)] → [정책 MLP] → [행동 처리] → [환경]
               ↑
       [미래 예측기 (따로 학습, RL 중에는 고정)]
```

**(1) 입력**
| 블록 | 내용 | 크기 |
|---|---|---|
| Q-입력: 팔 상태 | 공통 규칙 | 1 × 24 |
| 과거 base 토큰 | 최근 2 s(60스텝)마다 FK 윗판 자세 6, FK 변화율 6, IMU 6(각속도 3, 가속도 3) | 60 × 18 |
| 미래 base 토큰 | 0.1·0.2·0.3·0.5·1.0 s 뒤 윗판 자세 변화 6 | 5 × 6 |
| 드론 측정 토큰 | 최근 마커 측정 10개마다 위치 3, 자세 4, 측정 나이 1 | 10 × 8 |

**(2) 미래 예측기**: 과거 base 토큰(60 × 18) → 미래 base 토큰(5 × 6). 학생·실물은 따로 학습한 예측기(7절 후보 중 선택, RL 중 고정),
선생은 시뮬레이터의 정확한 미래(움직임 명령).

**(3) Encoder**
| 블록 | 연산 | 출력 | 역할 |
|---|---|---|---|
| 시간 1D CNN | 과거 토큰에 Conv1d 2층(kernel 5, 길이 유지, 18 → 32 → 63) | 60 × 63 | 시점마다 주변 변화(속도·가속도 경향), 논문의 지도 CNN |
| 미래 Linear | 미래 토큰마다 Linear 6 → 63 | 5 × 63 | 같은 크기로 맞춤 |
| 시간 좌표 τ | 과거 τ = −2.0 … 0 s, 미래 τ = +0.1 … +1.0 s | 65 × 64 | "언제"인지, 논문의 점 3D 좌표 |
| 드론 Linear + τ | 측정마다 Linear 8 → 63, 측정 시각 τ | 10 × 64 | 측정값을 토큰으로 |
| Query Linear | 팔 상태 24 → 64 | 1 × 64 | 질문 벡터 q |
| MHA_base | Q = q, K = V = base 토큰 65개(d 64, head 16) | z_base 64 + attention 65개 | 어느 시점(과거/미래)이 중요한지 |
| MHA_drone | Q = q, K = V = 드론 토큰 10개(d 64, head 16) | z_drone 64 + attention 10개 | 어느 측정값을 믿을지 |

**(4) 정책과 가치**
| 블록 | 연산 | 출력 |
|---|---|---|
| 정책 MLP | [팔 상태 24, z_base 64, z_drone 64] = 152 → 256 → 128 → 64(ELU) | 행동 7(관절 6 + 그리퍼) |
| 가치 MLP | 같은 encoder 출력 + 특권 정보(실제 base 상태 12, 실제 드론 자세·속도, 접촉) → 256 → 128 → 64 | 가치 1(학습 전용) |

**화살표**
1. 환경 → 팔 상태, 과거 base 토큰, 드론 측정 토큰
2. 과거 base 토큰 → 미래 예측기 → 미래 base 토큰(선생: 환경 → 정확한 미래 → 미래 base 토큰)
3. 과거 base 토큰 → 시간 1D CNN → τ 붙이기 ┐
4. 미래 base 토큰 → 미래 Linear → τ 붙이기 ┴→ MHA_base의 K, V
5. 드론 측정 토큰 → 드론 Linear + τ → MHA_drone의 K, V
6. 팔 상태 → Query Linear → q → MHA_base의 Q, MHA_drone의 Q
7. MHA_base → z_base, MHA_drone → z_drone
8. [팔 상태, z_base, z_drone] → 정책 MLP → 행동 7 → 행동 처리 → 환경
9. [z_base, z_drone, 팔 상태, 특권 정보] → 가치 MLP → 가치(학습 전용, 점선)
10. MHA 두 개 → attention 가중치 → 해석 그림(점선)

**학습 단계**
| 단계 | 입력의 차이 | 학습 방법 |
|---|---|---|
| 0. 초기화 | 선생 정보 | `try28s` 행동 증류 |
| 1. 선생 | 실제 드론 자세(잡음 없음), 정확한 미래, 사인파 | PPO |
| 2. 실물용 | 마커 측정(가림·공백·잡음), 예측기 출력, 사인파 + Pohang 재생 | PPO 이어서, critic 특권 정보 |
| 예측기(따로) | FK·IMU 기록 → 실제 미래 자세 | 지도 학습 후 고정 |

**확인할 것**: MHA_base attention이 닫기 직전 미래 토큰으로 옮겨 가는지, MHA_drone이 오래된 측정을 피하는지, A0(미래 없음)·A2(정확한
미래)와 비교한 예측의 기여.

### 12.2 구조 B: 잡을 지점 후보 attention

**한 줄 설명**: base 미래 예측과 드론 위치를 합쳐 "앞으로 각 시점에 드론 잡는 점이 팔 기준으로 어디 있을지"를 후보로 만들고, 팔 상태
query로 잡기 좋은 시점·지점 후보에 attention을 준다(논문의 발 디딜 곳 → 잡을 지점).

```
[환경] → [입력] → [미래 예측기] → [후보 생성기 (계산, 학습 없음)] → [Encoder (1D CNN + MHA)] → [정책 MLP] → [행동 처리] → [환경]
```
후보 생성기는 학습하지 않는 기구학 계산이라 시뮬레이션과 실물에서 같은 코드가 돈다.

**(1) 입력**
| 블록 | 내용 | 크기 |
|---|---|---|
| Q-입력: 팔 상태 | 공통 규칙 | 1 × 24 |
| base 기록 | 최근 2 s FK 자세·변화율·IMU(A의 과거 토큰과 같음) | 60 × 18 |
| 드론 측정 | 드론 잡는 점 위치 3, 자세 4, 측정 나이 1, 마커 추정 드론 속도 3(감속 처리의 EMA 값) | 1 × 11 |

**(2) 미래 예측기**
| 블록 | 입력 → 출력 | 설명 |
|---|---|---|
| base 미래 예측기 | base 기록 → τ_k마다 윗판 자세(15 × 6) + 불확실성 σ(15 × 1) | 학생·실물: 학습한 예측기(앙상블·분산 출력이면 σ). 선생: 정확한 미래, σ = 0 |
| 드론 미래 위치 | 드론 측정 → τ_k마다 잡는 점 위치(15 × 3) | 제자리 비행이라 등속 외삽 p + v·τ_k, 측정 나이가 크면 불확실성 증가 |

**(3) 후보 생성기**: τ_k = 0.1, 0.2, …, 1.5 s(15개)마다 토큰 하나
| 특징 | 계산 | 크기 | 의미 |
|---|---|---|---|
| 잡는 점 위치(팔 기준) | p_rel(τ_k) = [τ_k 시점 팔 base 자세]⁻¹ · 드론 위치(τ_k) | 3 | base가 움직인 뒤 팔 입장에서 드론이 있을 곳 |
| TCP → 잡는 점 | Δ = p_rel(τ_k) − 지금 TCP, 거리 ‖Δ‖ | 3 + 1 | 얼마나, 어느 쪽으로 |
| 필요한 TCP 속도 | ‖Δ‖ / τ_k ÷ 속도 한계 | 1 | 그 시점까지 갈 수 있는지(1 초과면 무리) |
| 도달 가능성 | 어깨에서의 거리로 본 작업공간 여유, 높이 여유 | 2 | 팔이 닿는지(관절 한계 근처면 작음) |
| 접근 방향 | 그리퍼 접근 축과 Δ 사이 각 | 1 | 아래에서 똑바로 올라가는지 |
| 불확실성 | base 예측 σ + 마커 나이로 커지는 값 | 1 | 이 후보를 얼마나 믿을지 |
| 시간 좌표 | τ_k | 1 | 언제인지 |
| 합계 | | 13 | 후보 토큰 15 × 13 |

**(4) Encoder**
| 블록 | 연산 | 출력 | 역할 |
|---|---|---|---|
| 후보 1D CNN | 후보 15개를 시간 순서로 Conv1d 2층(kernel 3, 길이 유지, 13 → 32 → 64) | 15 × 64 | 앞뒤 후보와 비교한 특징, 논문의 지도 CNN |
| Query Linear | 팔 상태 24 → 64 | 1 × 64 | q |
| MHA_catch | Q = q, K = V = 후보 15개(d 64, head 16) | z_catch 64 + attention α_k 15개 | 어느 후보로 잡으러 갈지. α_k = 잡으려는 시점 분포 |
| (선택) 현재 드론 요약 | A의 MHA_drone(드론 측정 토큰 10개) | z_drone 64 | 닫기 직전 지금 위치가 중요할 때 |

**(5) 정책과 가치**
| 블록 | 연산 | 출력 |
|---|---|---|
| 정책 MLP | [팔 상태 24, z_catch 64, (z_drone 64)] → 256 → 128 → 64(ELU) | 행동 7 |
| 가치 MLP | 같은 encoder + 특권 정보 → 256 → 128 → 64 | 가치 1(학습 전용) |
| (선택) 잡을 시점 보조 head | α_k에 대해 실제로 잡은 시점을 정답으로 하는 분류 손실(에피소드 뒤 "몇 초 뒤에 잡았나"로 라벨) | 학습 보조 |

**화살표**
1. 환경 → 팔 상태, base 기록, 드론 측정
2. base 기록 → base 미래 예측기 → τ_k별 윗판 자세 + σ(선생: 환경 → 정확한 미래)
3. 드론 측정 → 드론 미래 위치(등속 외삽) → τ_k별 드론 위치
4. [τ_k별 윗판 자세, τ_k별 드론 위치, 팔 상태(TCP), 팔 기구학] → 후보 생성기 → 후보 토큰 15 × 13
5. 후보 토큰 → 후보 1D CNN → MHA_catch의 K, V
6. 팔 상태 → Query Linear → q → MHA_catch의 Q(선택: MHA_drone의 Q)
7. MHA_catch → z_catch, α_k
8. [팔 상태, z_catch, (z_drone)] → 정책 MLP → 행동 7 → 행동 처리 → 환경
9. [encoder 출력, 특권 정보] → 가치 MLP → 가치(학습 전용, 점선)
10. α_k → 해석 그림 "잡으려는 시점 분포"(점선) / (선택) 보조 head 손실(점선)

**학습 단계**
| 단계 | 입력의 차이 | 학습 방법 |
|---|---|---|
| 0. 초기화 | 선생 정보 | `try28s` 행동 증류 |
| 1. 선생 | 정확한 base 미래(σ = 0), 실제 드론 위치·속도로 후보 생성, 사인파 | PPO(+ 선택: 잡을 시점 보조 손실) |
| 2. 실물용 | 예측기 출력 + σ, 마커 측정(가림·공백·잡음)으로 후보 생성, 사인파 + Pohang | PPO 이어서, critic 특권 정보 |
| 예측기(따로) | A와 같음. σ가 필요해 앙상블·분산 출력 예측기(7절 15번)가 맞음 | 지도 학습 후 고정 |

**확인할 것**: α_k가 접근할수록 짧은 τ로 옮겨 가는지, 윗판이 멈추거나 내려오는 순간에 모이는지(big 실패 원인인 닫는 중 상하 움직임을
피하는지), 기구학 특징·불확실성 특징을 빼면 얼마나 나빠지는지, A와의 차이(시간 토큰 vs 가공한 후보).
**실물**: 후보 생성기는 계산식이라 그대로 돈다. 예측이 틀리면 후보 15개가 한꺼번에 틀리므로 2단계 예측 잡음·불확실성 특징으로 대응.
α_k 그림은 "로봇이 언제 잡으려 했는지"라 논문 그림으로 좋다.

### 12.3 구조 C: 믿음 상태 encoder (GRU 기억 + gate + 보조 예측)

**한 줄 설명**: 매 스텝 측정을 GRU 기억에 쌓고, gate가 지금 마커 측정을 믿을지 기억으로 짐작할지 정하며, 기억에서 드론 실제 위치와 base
미래 움직임을 복원·예측하는 보조 과제를 함께 학습한다. 따로 학습한 예측기 없이 예측이 정책 안에 있다(Miki 2022 belief encoder 방식).

```
[환경] → [입력 (이번 스텝만)] → [입력 encoder 3개] → [GRU 기억] → [gate 결합 + base 미래 latent] → [정책 MLP] → [행동 처리] → [환경]
                                                       └→ [보조 decoder 2개 (학습할 때만)]
```

**(1) 입력(이번 스텝 값만, 기록은 GRU가 가짐)**
| 블록 | 내용 | 크기 |
|---|---|---|
| 팔 상태 | 공통 규칙 | 24 |
| base 측정 | FK 윗판 자세 6, 변화율 6, IMU 6 | 18 |
| 마커 측정 | 잡는 점 위치 3, 자세 4, 측정 나이 1, 이번 스텝 새 측정 여부 1 | 9 |

**(2) 입력 encoder**: 팔 MLP 24 → 64(e_arm), base MLP 18 → 64(e_base), 마커 MLP 9 → 64(e_marker)

**(3) GRU 기억**: 입력 [e_arm, e_base, e_marker] 192 → hidden 256, 1층, 에피소드 시작 때 0 → h_t 256.
base 움직임 리듬, 드론 위치, 팔이 한 일을 기억.

**(4) 믿음 상태와 base 미래 latent**
| 블록 | 연산 | 출력 | 역할 |
|---|---|---|---|
| gate | g_t = sigmoid(MLP(h_t)), 64개 각각 0~1 | g_t 64 | 마커를 얼마나 믿을지(새 측정이면 크고 공백·가림이면 작게 학습되기를 기대) |
| 기억 기반 드론 추정 | MLP(h_t) → 64 | m_t 64 | 측정이 없을 때 기억으로 짐작 |
| gate 결합 | z_drone = g_t ⊙ e_marker + (1 − g_t) ⊙ m_t | z_drone 64 | 드론 믿음 상태 |
| base 미래 latent | MLP(h_t) → 64 | z_base 64 | base 앞으로의 움직임 요약(decoder 2가 학습시킴) |

**(5) 보조 decoder(학습 전용, 실물에서는 확인용)**
| 블록 | 입력 → 출력 | 정답(특권 정보) | 역할 |
|---|---|---|---|
| decoder 1: 드론 복원 | z_drone → 잡는 점 실제 상대 위치 3, 속도 3 | 실제 드론 상태 | 공백 중에도 드론 위치를 짐작 |
| decoder 2: base 미래 예측 | z_base → 0.1·0.2·0.3·0.5·1.0 s 윗판 자세 변화 5 × 6 | 정확한 미래(사인파 명령, Pohang 기록) | 정책 안의 예측기(A·B의 따로 만든 예측기 대신) |

**(6) 정책과 가치**
| 블록 | 연산 | 출력 |
|---|---|---|
| 정책 MLP | [팔 상태 24, z_drone 64, z_base 64] = 152 → 256 → 128 → 64(ELU) | 행동 7 |
| 가치 MLP | 특권 정보 전체 + 팔 상태 → 256 → 128 → 64(GRU 공유 안 함) | 가치 1(PPO 단계만) |

**(7) 손실**
```
증류 단계:  L = ‖a_학생 − a_선생‖²  + λ1 · ‖드론 복원 − 실제‖²  + λ2 · ‖미래 예측 − 정확한 미래‖²
PPO 단계:   L = L_PPO              + λ1 · (드론 복원)          + λ2 · (미래 예측)
```
λ1 = λ2 = 0이면 보조 과제 없는 GRU 학생(ablation C0).

**화살표**
1. 환경 → 팔 상태, base 측정, 마커 측정(이번 스텝만)
2. 팔 상태 → 팔 encoder → e_arm / base 측정 → base encoder → e_base / 마커 측정 → 마커 encoder → e_marker
3. [e_arm, e_base, e_marker] → GRU → h_t(다음 스텝 GRU로 되돌아가는 순환 화살표)
4. h_t → gate → g_t / h_t → 기억 기반 드론 추정 → m_t
5. [g_t, e_marker, m_t] → gate 결합 → z_drone
6. h_t → base 미래 latent → z_base
7. [팔 상태, z_drone, z_base] → 정책 MLP → 행동 7 → 행동 처리 → 환경
8. z_drone → decoder 1 → 드론 복원 ↔ 실제 드론 상태(보조 손실, 점선)
9. z_base → decoder 2 → 미래 예측 ↔ 정확한 미래(보조 손실, 점선)
10. [팔 상태, 특권 정보] → 가치 MLP → 가치(PPO 전용, 점선)
11. 선생 정책 → 선생 행동 → 증류 손실(증류 단계, 점선)

**학습 단계**
| 단계 | 내용 | 학습 방법 |
|---|---|---|
| 1. 선생 | 지금 선생 `try28s`(특권 정보 MLP), 새 선생 불필요 | 이미 있음 |
| 2. 학생 증류 + 보조 과제 | 마커 측정(가림·공백·잡음), FK·IMU, 사인파 + Pohang. 선생 행동을 따라 하며 드론 복원·미래 예측도 학습 | DAgger, GRU는 truncated BPTT |
| 3. (선택) PPO | 2단계 학생을 PPO로, 보조 손실 유지, critic 특권 정보 | PPO |
| 예측기 | 따로 없음, decoder 2가 정책 안의 예측기 | 2단계에서 함께 |

**확인할 것**: gate g_t가 공백·가림 때 내려가고 새 측정 때 올라가는지, 긴 공백 조건 성공률, decoder 2 미래 예측을 7절 예측기들과 같은
데이터·skill로 비교(후보 16번), λ = 0(C0) ablation, A·B와 비교(따로 만든 예측기 입력 vs 정책 안에서 함께 학습).
**실물**: 입력은 마커 학생과 같은 실물 값. 보조 decoder는 필요 없지만 decoder 2 예측을 실제 미래와 비교하면 기억 동작 확인 도구가 됨.
GRU 1층(256)은 CPU 30 Hz로 충분. 주의: GRU가 학습한 움직임 리듬을 외울 수 있어 Pohang 재생을 꼭 섞을 것(사인파 예측기가 실제
움직임에서 나빠진 것과 같은 위험). 검출기의 새 측정 신호·측정 나이가 정확해야 gate가 동작. RNN 증류는 느리고 불안정할 수 있음.

### 12.4 세 구조 한눈에 (블록도 옆 요약)
| | A. 상태 query attention | B. 잡을 지점 후보 attention | C. 믿음 상태 encoder |
|---|---|---|---|
| 과거 기록 | 토큰 60개로 펼침 | 예측기 입력으로만 | GRU 기억 |
| 미래 예측 | 따로 만든 예측기 → 미래 토큰 | 따로 만든 예측기(+ 불확실성) → 후보 생성 | 정책 안 보조 decoder |
| attention / gate | 시점, 측정 선택 | 잡을 시점·지점 선택 | 측정 vs 기억 선택 |
| 핵심 그림 | 시간 축 attention | 잡을 시점 분포 α_k | gate g_t, 보조 예측 정확도 |

## 13. 실물에서 ArUco 마커로 쓰기

세 구조 모두 드론 입력은 지금 마커 학생과 같은 **ArUco 측정**이라 실물에서 쓸 수 있다.

```
손목 D435i RGB (30 Hz)
  → ArUco 검출 (OpenCV) → 마커 코너 → solvePnP → 카메라 기준 마커 자세
  → 카메라 → TCP (hand-eye 보정) → TCP → 팔 base (관절 엔코더 FK)
  → 마커 → 드론 잡는 점 (드론에 붙인 위치, 실측)
  → 드론 측정 1개: 위치 3, 자세 4, 측정 나이 1 (C는 새 측정 여부 1 추가)
     검출 실패 시 마지막 측정을 두고 나이만 커짐
```
- base 입력은 Stewart 다리 엔코더 FK와 base IMU, 미래는 실물 PC에서 예측기로 계산. 모델이 작아 CPU 30 Hz로 충분.

| 항목 | 시뮬레이션(지금) | 실물에서 필요한 것 |
|---|---|---|
| 마커 검출 | 이미지 처리 없이 기하 모델로 흉내(화면 안, 75° 시야각, 손가락 가림, 잡음, 공백) | 실제 ArUco 검출. D435i 영상으로 잡음·공백·지연을 재서 시뮬레이션 모델을 맞춤 |
| 마커 | 드론 아래 마커가 있다고 가정(그림 없음) | 실제 드론의 마커 크기·위치·개수(실물 사진·치수로 반영 예정) |
| 좌표 변환 | 정확함 | hand-eye 보정, 마커 ↔ 잡는 점 실측(오차가 그대로 위치 오차) |
| 지연 | 측정 나이로 모델링 | 노출·검출·통신 지연을 재서 나이에 반영 |
| 주기 | 30 Hz | 카메라 30 Hz와 맞춤 |

- 구조 A·C는 측정마다 나이가 붙은 토큰(또는 gate)이라, 실물의 검출 실패·가림·지연에서 믿을 측정만 고르는 법을 배울 수 있다(지금 MLP는
  10스텝을 평평하게 붙여 구분이 어렵다). attention·gate를 보면 실물 실험에서 정책이 어떤 측정을 믿었는지 확인할 수 있다.
- 다른 선택지: 손목 RGB-D 이미지를 패치 토큰(+ 3D 좌표)으로 넣는 버전(논문과 가장 비슷). 마커 검출 실패에도 동작할 수 있지만 학습이
  무겁고 sim2real 차이가 크다 → 마커 버전을 먼저 실물에, 이미지 버전은 새 드론 에셋 이후 비교군.
- 성능이 실제로 나오려면 **D435i 실측으로 마커 잡음 모델을 맞추는 것**과 **드론의 실제 마커 구성**이 가장 중요하다.

## 14. 해석 그림: attention heat map, gate, 보조 예측

정책이 매 스텝 계산하는 attention 가중치(A·B)와 gate·보조 예측(C)을 평가 중에 저장해서 그린다. 논문에서는 성공률보다 **언제 무엇을
봤는지**와 처음 보는 움직임(Pohang)·공백 조건에서의 차이가 더 설득력 있는 결과가 될 수 있다. 구현할 때 이 값들을 꺼내 저장하는 기능을
처음부터 넣는다(10절 공통 부품의 "attention 가중치 저장·그림 스크립트").

### 14.1 구조 A: 시간 축 attention heat map
| 그림 | 가로축 | 세로축 | 색 | 보여 주는 것 |
|---|---|---|---|---|
| ① base 시간 attention | 에피소드 시간(접근 → 닫기 → 들고 있기) | 토큰 τ(−2.0 s … 0 … +1.0 s, 65개) | MHA_base 가중치 | 닫기 직전에 attention이 미래(+τ)로 옮겨 가는지. 아래에 윗판 높이와 닫기 시점 선을 함께 → "곧 올라올 순간을 본다" |
| ② 마커 측정 attention | 에피소드 시간 | 최근 측정 10개(새것 → 오래된 것) | MHA_drone 가중치 | 공백·가림 구간(회색 띠)에서 오래된 측정을 피하고 남은 새 측정에 모이는지 |

### 14.2 구조 B: 잡을 시점 분포 (논문 Fig. 7과 가장 비슷)
| 그림 | 내용 | 보여 주는 것 |
|---|---|---|
| ③ 잡을 시점 heat map | 가로 = 에피소드 시간, 세로 = 후보 τ_k(0.1 … 1.5 s), 색 = α_k | 접근할수록 attention이 짧은 τ로 내려오는 대각선 → 잡을 시점을 미리 정하고 다가감 |
| ④ 3D 장면 위 후보점 | 시뮬레이터 화면에 후보 15개를 작은 공으로, attention이 클수록 진한 빨강(`VisualizationMarkers`) | 논문의 "빨간 점 = 다음 발 디딜 곳"과 같은 형식: "빨간 점 = 잡으려는 지점". 영상으로 발표용 |
| ⑤ 성공·실패 비교 | 성공과 실패 에피소드의 α_k를 나란히 | 실패 때 잘못된 시점(윗판이 올라오는 순간)을 골랐는지 |

### 14.3 구조 C: gate와 보조 예측 (attention 대신)
| 그림 | 내용 | 보여 주는 것 |
|---|---|---|
| ⑥ gate 시간 그래프 / heat map | 가로 = 에피소드 시간, 세로 = gate 64개(또는 평균), 아래에 마커 측정 나이·공백 구간 | 공백이 시작되면 gate가 내려가고(기억 사용) 새 측정이 오면 올라가는지 |
| ⑦ 보조 예측 vs 실제 | decoder 2의 미래 윗판 자세 예측과 실제 미래를 겹쳐 그림 | 정책이 미래를 실제로 알고 있는지(skill로도 정량화, 7절 후보 16번) |
| ⑧ 드론 복원 vs 실제 | 공백 중 decoder 1이 짐작한 드론 위치와 실제 위치 | 기억으로 드론 위치를 얼마나 정확히 짐작하는지 |

### 14.4 공통
- **head별 그림**: MHA마다 head 16개. head마다 다른 것을 보는지(예: 한 head는 미래, 다른 head는 최근 과거). 본문은 평균, 부록은 head별.
- **영상**: 시뮬레이터 장면(또는 손목 카메라 화면) 옆에 heat map이 시간에 따라 함께 움직이는 영상(`tools/lerobot_export/make_report_videos.py`,
  `scripts/render_scene_video.py`에 붙임).
- **실물**: 실물 실험에서도 정책이 같은 값을 계산하므로 저장해서 똑같이 그림. 실패 원인 분석에도 사용.
- **주의**: attention 가중치는 정책이 무엇을 참고했는지를 보여 줄 뿐 완전한 인과 설명은 아님 → attention이 큰 토큰을 가렸을 때
  성능이 떨어지는지 보는 **가리기 실험(masking)**을 함께 넣어 주장을 강하게 함(예: A에서 미래 토큰만 가리기, B에서 α_k 최대 후보 가리기,
  C에서 gate를 1 또는 0으로 고정).

## 15. 구현 (2026-11-30, 코드와 짧은 동작 확인만, 학습 전)

### 파일
| 파일 | 내용 |
|---|---|
| `src/drone_grasp_rl/rl/models.py` | `TokenAttentionModel`(A·B 공통: query 그룹 정규화 → Linear + LayerNorm → q, 토큰 그룹마다 1D CNN(길이 유지) 또는 MLP + τ, 블록마다 LayerNorm + MHA(d 64, head 16), MLP head), `BeliefModel`(C: 입력 encoder 3개 → GRU 256 → gate 결합 z_drone + z_base → MLP head, 보조 decoder 2개). 마지막 attention(`last_attention`, head 평균)·gate(`last_gate`)·보조 출력(`aux_out`) 보관 |
| `src/drone_grasp_rl/rl/algorithms.py` | `BeliefDistillation`: RSL-RL 증류 + 보조 손실(드론 복원, 미래 base 예측), 정답은 관측 그룹 `bel_targets` |
| `tasks/grasp/mdp/intercept.py` | `intercept_candidates`(B 후보 생성기, τ_k = 0.1 … 1.0 s 10개 × 13 특징, `source="marker"` 실물용 / `"true"` 선생용), `belief_targets`(C 보조 정답 36) |
| `tasks/grasp/mdp/base_motion.py` | `stewart_predicted_future`: 예측기 앙상블(경로 목록) → 평균 + 퍼짐(`std`, B의 불확실성) |
| `config/ur5/env_cfg.py` | `_setup_attention_obs`, `UR5GraspStewartAttn{A,B,C}StudentEnvCfg`, `BASE_MOTION_ENSEMBLE` |
| `config/ur5/agents/rsl_rl_attention_cfg.py` | 모델·알고리즘 설정 클래스, `Attn{A,B,C}DistillationRunnerCfg`(0단계 증류), `Attn{A,B}PPORunnerCfg`(2단계 PPO) |
| `scripts/record_attention.py` | attention·gate·보조 예측 기록(npz)과 heat map(PNG), `--plot_only`로 다시 그리기 |
| `scripts/train_base_motion_predictor.py` | `--data` 여러 개(사인파 + Pohang), `--seed`(앙상블) |

### 관측 그룹 (학생 = 실물용, 기존 평평한 `student` 그룹 대신)
| 그룹 | 모양 | 구조 |
|---|---|---|
| `att_arm` / `bel_arm` | (N, 24) | A·B query / C 입력 |
| `att_base` | (N, 60, 18) 오래된 것 먼저 | A |
| `att_future` | (N, 30) = 5 × 6 | A(B는 후보 생성에 사용) |
| `att_drone` | (N, 10, 8) | A·B |
| `att_catch` | (N, 130) = 10 × 13 | B |
| `bel_base` / `bel_drone` | (N, 18) / (N, 8) | C |
| `bel_targets` | (N, 36) | C 보조 정답(입력 아님) |

- 앙상블 예측기: `outputs/base_motion/ens/mix_s{0..4}.pt`(git 밖). 사인파 `train.pt` + Pohang `pohang00_train.pt`로 seed 5개 학습. Pohang test
  roll / pitch / yaw skill 0.3 s 0.71 / 0.56 / 0.64(Pohang만으로 학습한 것과 같은 수준). 멤버 사이 차이가 작아 불확실성 특징은 작게 나옴
- 설계와 다른 점: B의 후보는 0.1 … 1.0 s 10개(예측기 시점 0.1 / 0.2 / 0.3 / 0.5 / 1.0 s를 선형 보간), 도달 거리는 TCP 기준 약 1.0 m
- 확인한 것: 토큰 순서(마지막 = 지금), 세 구조 증류 3 iteration, A·B PPO 2 iteration, 평가 스크립트(C의 GRU 리셋 포함), heat map 그림
- 아직 안 한 것: 1단계 특권 정보 선생(attention), C의 PPO, actor·critic encoder 공유, JIT/ONNX 내보내기

### 명령 (드론 잡기 레포 폴더에서)
```bash
T28=logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-08-35_try28s_stewart_markerview/model_44088.pt
# 0단계: 증류 (S = A, B, C), 사인파 + Pohang을 섞으려면 replay 설정을 별도로
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-AttnA-Student --num_envs 1024 --max_iterations 1500 --checkpoint $T28 \
  env.curriculum.base_motion.params.initial=1.0 env.observations.att_drone.drone_pose.params.blackout_rate=0.0 \
  agent.run_name=attnA_s42
# 2단계: PPO 이어서 학습 (A, B)
uv run --no-sync python scripts/student_to_ppo.py --student <증류 run>/model_1499.pt --teacher $T28 \
  --out <증류 run>/model_1499_ppo.pt --std 0.1
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-AttnA-Student --agent rsl_rl_attention_ppo_cfg_entry_point \
  --checkpoint <증류 run>/model_1499_ppo.pt --no-resume_optimizer_state ...
# 평가 (--student_history는 쓰지 않음)
uv run --extra isaacsim python scripts/eval_policy.py --task DroneGraspRl-Grasp-UR5-Stewart-AttnA-Student \
  --agent rsl_rl_distillation_cfg_entry_point --checkpoint <run>/model_1499.pt --num_envs 256 --base_preset big
# heat map
uv run --extra isaacsim python scripts/record_attention.py --task DroneGraspRl-Grasp-UR5-Stewart-AttnA-Student \
  --checkpoint <run>/model_1499.pt --steps 720 --out outputs/attention/attnA --plot
```

## 16. 0단계 결과 (2026-12-01): 증류한 A·B·C, 예측기 비교, 연속 Stewart

### 16.1 학습
- 세 구조 모두 선생 `try28s`(`model_44088.pt`)를 1500 iteration 증류. num_envs 1024, 사인파(small·mid·big 섞음), 처음부터 움직임 크기 1,
  학습 중 긴 마커 공백 없음. 학습 seed 42·7.
- **C 첫 학습 실패와 수정**: RSL-RL 증류는 truncated BPTT 창(`gradient_length`)의 손실을 **더해서** 역전파한다. 창 12에서 손실이 커져
  매번 gradient clipping에 걸렸고(iteration마다 4번 갱신, lr 1e-4) 성공률이 거의 오르지 않았다.
  - 수정: 손실을 창 길이로 나눠 평균(`BeliefDistillation.update`), 창 6, lr 5e-4, epoch 4, `max_grad_norm` 1.0, Huber 손실.
  - 수정 후(v2)는 A와 비슷한 속도로 학습. 실패한 첫 run(`attnC_s42`)은 버림.

| run | behavior loss(끝) | 학습 중 성공률 |
|---|---|---|
| A s42 / s7 | 0.197 / 0.203 | 0.45 / 0.48 |
| B s42 / s7 | 0.205 / 0.211 | – / 0.45 |
| C v2 s42 / s7 | 0.240 / 0.268 | 0.40 / 0.44 |
| (B4, MLP) | 0.164 | – |

### 16.2 평가 (성공률 %, 가림 없음 / 기본)
- mid hover, 256회 × 평가 seed 2개 × 학습 seed 2개 평균.
- 사인파는 `--base_preset small|mid|big`, Pohang은 `--base_preset big --base_amplitude 1|3`, `replay_split=test`.
- B4·`ss8b`는 `--student_history 10`. 사인파 값은 2절 표, Pohang 값은 이번 평가.

| 학생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| A | 91.3 / 86.2 | 86.0 / 79.6 | 59.1 / 50.2 | 93.9 / 85.9 | 83.5 / 75.1 |
| **B** | **94.7** / 82.8 | 90.2 / 79.7 | 62.9 / 52.2 | **95.6** / 85.7 | **88.5** / 77.0 |
| C v2 | 87.2 / 84.0 | 85.0 / 79.5 | 64.4 / 54.8 | 88.9 / 82.7 | 81.2 / 75.9 |
| B4 (MLP) | 94.0 / **87.8** | **92.5 / 85.2** | **79.7 / 65.7** | 94.3 / **88.6** | 84.8 / **79.5** |
| `ss8b` (MLP) | 90.5 / 83.6 | 88.1 / 80.3 | 69.3 / 55.9 | 93.3 / 83.4 | 81.2 / 73.7 |

- **Pohang ×3 가림 없음에서 B가 가장 좋다**: B 88.3 / 88.7(학습 seed 42 / 7) vs B4 84.6 / 85.0. 두 seed 모두 +3.5 %p 이상.
- **사인파 big에서는 A·B·C 모두 B4보다 15~20 %p 낮다.** 실패의 대부분은 드론을 밀어냄(`drone_knocked`).
  - 증류 손실이 B4보다 높아(0.20 vs 0.164) 선생을 덜 따라 한 것으로 보인다.
  - 다음 후보: 증류를 더 길게, 또는 논문 방식의 2단계 PPO(8절).
- 긴 마커 공백(기본 조건)에서는 MLP B4가 여전히 가장 강하다. C(GRU 기억)는 가림 없음과 기본 조건의 차이가 가장 작지만(big 9.6 %p), 전체 수준이 낮다.
- Pohang 진폭이 작다:
  - roll / pitch 표준편차 0.7° / 0.3°(near_coastal 1.19° / 0.41°), 사인파 big은 roll 6°.
  - 그래서 ×3도 평가했다. ×3까지는 IK 다리 길이 범위 안이고, ×4부터 넘는다.

### 16.3 해석 그림 (`scripts/record_attention.py`, 학습 seed 42, 사인파 big)
그림: `outputs/attention/attn{A,B,C}/attention_env0_ep1.png`(git 밖). 기록의 첫 에피소드(`ep0`)는 시뮬레이터 시작 직후의 짧은 구간이라 제외.
- **A**:
  - base 블록은 대부분 **미래 +1.0 s 토큰**을 본다.
  - 에피소드 초반에는 리셋 순간의 기록을 따라가는 대각선이 보인다: 시작 기준 자세를 기준점처럼 쓴다. 연속 Stewart(16.5)에서는 이 기준점이 없으므로 확인 필요.
  - 마커 블록은 닫기 전에는 가장 새 측정을 보고, 측정이 끊기면 마지막 실제 측정을 따라간다.
- **B**:
  - 후보 중 **τ = 0.1 s**에 가장 모이고, 0.2~0.4 s도 본다.
  - 마커 블록은 A와 같다.
- **C**:
  - 보조 예측(+0.3 s 윗판 높이 변화)은 실제와 위상이 맞고 진폭은 약 60 %.
  - 측정 공백이 끝나고 새 측정이 오는 순간 gate 패턴이 한꺼번에 바뀐다.
- 정책 입력에 이미지가 없으므로 이미지 위 heat map은 없다. 화면 위에 보일 수 있는 것은 B의 후보점(3D) 투영(14.2 ④). 넓게 퍼진 heat map에는
  - 촘촘한 3D 후보 격자(논문 높이 지도와 같은 방식) 또는
  - 손목 카메라 이미지 patch 토큰이 필요하다(재학습).

### 16.4 예측기 비교 (7절 1단계, `scripts/compare_base_predictors.py`, RL 없음)
- 지표: skill = 1 − RMSE / RMSE(persistence), roll·pitch, 모든 lead 평균.
- 학습: 사인파 + Pohang train. 평가: Pohang test(과 진폭 ×3, ×5 복사본).

| 후보 | Pohang ×1 | ×5 | 비고 |
|---|---|---|---|
| **MLP 앙상블(지금 사용)** | **0.636** | **0.608** | 사인파 0.949. 0.3 s roll / pitch +0.75 / +0.62 |
| 등속 + GRU 잔차 | 0.64 | 0.40 | 진폭이 커지면 나빠짐 |
| 등속 + TCN 잔차 | 0.63 | 0.56 | |
| 하이브리드 AR + 선형 | 0.605 | 0.605 | 진폭에 무관 |
| 이동 창 AR / RLS-AR / 다중 사인 | 0.53 / 0.14 / 0.05 | | 에피소드가 짧아(창 ≤ 5 s) 적응형이 약함 |
| 사인파만 / Pohang만 학습한 MLP | 1.0 s에서 음수 / 사인파에서 크게 실패 | | 두 데이터를 섞어야 함 |

- 앙상블 퍼짐은 실제 오차보다 작다. 2σ 안에 드는 오차가 37~71 %뿐이어서, B의 불확실성 특징으로 쓰려면 약 2.5~3배 보정이 필요하다.
- **연속 Stewart 데이터에서 다시 비교**(16.5, Pohang test 연속, 평가 샘플은 움직임 시작 뒤 10 s 이상):

| 후보 | 연속 ×1 | 연속 ×3 | 1.0 s roll / pitch |
|---|---|---|---|
| 이동 창 AR(20 s) | 0.611 | 0.611 | 0.48 / **0.34** |
| 이동 창 AR(5 s, 같은 샘플) | 0.582 | 0.582 | 0.38 / 0.26 |
| RLS-AR | 0.578 | 0.619 | 0.43 / 0.30 |
| 등속 + TCN 잔차 | **0.648** | 0.591 | 0.54 / 0.26 |
| **MLP 앙상블(과거 2 s)** | 0.644 | **0.625** | **0.56** / 0.25 |

  - 과거가 길어지면 적응형(AR·RLS)이 크게 좋아진다. RLS-AR은 에피소드 단위 0.14에서 연속 0.58로 올랐고, 진폭에도 무관하다.
  - 평균으로는 MLP 앙상블이 여전히 최고다. 1.0 s pitch는 AR이 낫다 → 다음 후보: MLP 입력에 긴 창 AR 예측을 더한 하이브리드.

### 16.5 연속 Stewart 움직임 (옵션, 기본 꺼짐)
배는 잡기 시도 사이에 멈추지 않는다. 지금은 리셋마다 윗판이 중앙 자세로 돌아가 새 움직임을 시작하므로, 기록이 최대 한 에피소드(≤ 12 s)다.
- 켜기: `env.actions.base_motion.continuous=True`(`StewartMotionCfg`). 바꾸는 것은 명령 궤적뿐이고 FK·IK는 그대로다.
- 리셋 때는 팔·그리퍼·드론만 초기화한다.
  - `mdp.reset_scene_keep_base`가 Stewart 관절 상태를 유지한다.
  - 명령 궤적이 이어진다.
  - FK·IMU·예측기 입력 창, 그리고 `continuous_keep_obs` 항목(`stewart_fk`, `base_imu`, `base_future`)의 관측 history는 리셋하지 않는다.
- 같은 움직임을 `continuous_segment_s`(기본 30 s)보다 오래 쓰게 되는 리셋에서 새 움직임(preset, 사인 위상 / 재생 시작점)으로 바꾼다.
  - 바꿀 때는 `ramp_time` 동안 이전 움직임을 줄이고 새 움직임을 키운다(`StewartMotion.command_at`, 정확한 미래 `stewart_future_pose`도 같은 식).
  - Pohang test 구간은 60 s 블록이므로 `continuous_segment_s + replay_margin` ≤ 60 s.
- 확인(env 4개, 에피소드 2 s, big):
  - 리셋 순간의 스텝당 명령·FK 변화가 평소와 같다(사인파·Pohang). 움직임을 바꾸는 순간에도 튀지 않고, `att_base` history가 유지된다.
  - 꺼짐(기본)은 이전과 같이 리셋 때 0.10~0.15씩 중앙 자세로 점프한다.
- 함께 고친 것: `ReplayMotion`이 기록 끝을 넘는 시간에서 범위 밖을 읽던 문제(float32에서 `T − 1.001`이 `T − 1`로 반올림). 기존 평가 창은 기록 끝에 닿지 않아 영향 없음.
- `scripts/collect_base_motion.py`는 연속 모드에서 움직임이 바뀌는 순간만 `fresh`로 표시한다. 연속 데이터 수집 명령:

```bash
B4=logs/rsl_rl/drone_grasp_ur5_student/2026-11-28_02-12-59_b4_t28s_predfuture/model_1499.pt
RP="env.actions.base_motion.replay_file=$PWD/src/drone_grasp_rl/assets/data/base_motion/pohang00_rpy.npz \
  env.actions.base_motion.continuous=True env.actions.base_motion.continuous_segment_s=50.0"
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/collect_base_motion.py \
  --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --checkpoint $B4 --num_envs 256 --steps 1500 --seed 4 \
  --base_preset big --out outputs/base_motion/pohang00_cont_test.pt $RP env.actions.base_motion.replay_split=test
uv run --no-sync python scripts/compare_base_predictors.py \
  --train outputs/base_motion/train.pt outputs/base_motion/pohang00_cont_train.pt \
  --test pohang_cont=outputs/base_motion/pohang00_cont_test.pt --amplify 3 --test_min_history 300 --ar_window 600 \
  --out outputs/base_motion/compare_cont
```

### 16.6 다음 (결정 필요)
1. 학습된 A·B·B4를 연속 모드로 평가(학습 없음). A가 리셋 기준점 없이도 되는지 확인.
2. B의 2단계 PPO(사인파 + Pohang 섞기, 연속 모드), 또는 증류를 더 길게. 사인파 big의 차이를 줄이는 것이 목표.
3. 예측기: MLP + 긴 창 AR 하이브리드, 앙상블 σ 보정.
4. B 후보점을 손목 카메라 화면에 attention 색으로 투영(학습 없음). 넓은 heat map은 촘촘한 후보 격자 또는 이미지 patch 토큰(재학습).

## 17. 구조 G: 촘촘한 3D 잡을 지점 격자 (B 확장, 2026-12-01)

B의 후보는 10개(시점 0.1 … 1.0 s)라서 attention을 화면 위에 그리면 점 10개뿐이다. 논문의 높이 지도처럼 **공간에 촘촘한 점**에 attention을 주면,
점을 손목 카메라 화면이나 3D 장면에 투영했을 때 넓게 퍼진 heat map("어디서 잡으려는지")이 된다.

- **점**: 시점 τ_k(10개)마다 B의 후보 위치(그때 잡을 지점이 있을 곳, 팔 base 좌표) 둘레에 3 × 3 × 3 격자(간격 3 cm, ±3 cm) → **270개**
  (`mdp.intercept_grid`, `GRID_SIZE`, `GRID_SPACING`). 순서는 시간이 바깥, 그다음 격자(x, y, z).
- **점마다 특징 17개**:
  - B와 같은 11개: 점 위치 3, TCP → 점 3, 거리, 필요한 TCP 속도 / 한계, 도달 여유 2, 접근 방향 cos.
  - 추가 6개: 격자 위치(간격 단위) 3, 중심에서의 거리 / 불확실성, 불확실성, τ.
- **모델**: B와 같은 `TokenAttentionModel`. 점마다 MLP encoder(특징이 이미 기하 정보라 이웃 CNN은 생략), 점마다 τ 좌표, query = 팔 상태,
  MHA(d 64, head 16). 마커 측정 토큰 블록은 B와 같다.
- **작업**: `DroneGraspRl-Grasp-UR5-Stewart-AttnG-Student`(증류 `AttnGDistillationRunnerCfg`, 2단계 `AttnGPPORunnerCfg`), 관측 그룹 `att_grid` (N, 270 × 17).
- **확인**:
  - 같은 env에서 B의 후보(`intercept_candidates`)가 리팩터링 전과 완전히 같다(차이 0).
  - 격자 중심 점이 B의 후보 위치와 같다.
  - 1024 env에서 iteration당 3.4 s(A·B와 비슷).
- **해석 그림(계획)**: 270개 점을 손목 카메라 화면과 3D 장면에 투영하고 attention 크기를 색으로 표시. 시간에 따라 영상으로.
  - B: 시점만 고른다.
  - G: 시점과 그 둘레 위치까지 고른다. 드론 위/아래·앞/뒤 중 어디를 노리는지 보인다.

## 18. 비교 연구(나중): 손목 카메라 이미지 patch attention

지금 A·B·C·G는 이미지를 직접 받지 않는다. 손목 카메라는 ArUco 마커 검출을 거쳐 드론 자세(숫자)만 준다. 이미지 전체에 퍼진 heat map은
**정책이 이미지 조각(patch)을 토큰으로 받을 때만** 생긴다. 실물에 바로 쓸 방법으로 정한 것은 아니고, 마커 기반 구조(B·G)와 비교하기 위한 항목이다.

| 항목 | 내용 |
|---|---|
| 입력 | 손목 카메라 RGB(또는 RGB-D) 저해상도(예: 96 × 96, Isaac Lab `TiledCamera`) |
| 토큰 | 8 × 8 또는 12 × 12 픽셀 patch(64~144개) → 공유 CNN stem(또는 ViT patch embedding) → patch마다 특징 + 2D 위치(u, v). 깊이가 있으면 patch 중심을 3D로 역투영한 좌표를 붙임(논문의 점마다 x, y, z와 같은 방식) |
| query | 팔 상태(관절, TCP, 그리퍼, 닫기 명령), A·B와 같음 |
| attention | MHA(d 64, head 16) → patch별 가중치 = **이미지 위 heat map**(업샘플해서 카메라 화면에 겹침) |
| 나머지 입력 | base FK·IMU·예측기 미래(A·B와 같은 토큰), 마커 토큰은 빼거나(순수 이미지) 남겨서(이미지 + 마커) 두 가지로 비교 |
| 학습 | 특권 정보 선생(`try28s` 등)에서 증류(DAgger). 렌더링 때문에 env 수가 줄어 처음부터 PPO는 비쌈. 그다음 2단계 PPO |
| 변형 | (a) 처음부터 학습한 작은 CNN, (b) 사전학습 encoder 고정(예: ResNet-18 / DINOv2-small 특징), (c) 깊이만 사용(빛·색에 강함, 높이 지도와 가장 비슷) |
| 랜덤화 | 시각 랜덤화(`randomize_visuals_event`: 조명, 색, 텍스처), 카메라 위치·노출 잡음, 손가락 가림. 새 드론 에셋(사진 색) 이후 진행 |
| 비교 지표 | 잡기 성공률(사인파, Pohang ×1·×3, 마커 공백), 학습 시간(env 수·렌더링), 추론 시간, 마커 없이 되는지, attention이 드론·잡을 곳에 모이는지 |
| 기대 | 장점: 마커 없이 드론을 직접 봄, 가림에도 다른 부분을 볼 수 있음. 단점: 학습이 수 배 느림, sim-to-real 이미지 차이 |
| 그 밖의 해석 방법 | Grad-CAM·gradient saliency(이미지 입력이 있을 때만 가능), patch 가리기 실험(가린 patch에 따른 성공률 변화) |

순서: G 결과 → 새 드론 에셋 → 이미지 patch 정책(비교용) 설계·구현.

## 19. 나중 작업: attention 구조의 선생 (8절 1단계)

지금 A·B·C·G는 모두 **학생**이고, 선생은 attention이 없는 MLP(`try28s`)다. 학생은 선생을 따라 하므로 선생의 수준과 방식에 묶인다.
사인파 big에서 attention 학생이 B4보다 낮은 것도 선생을 덜 따라 한 결과로 보인다(16.2).

**왜 필요한가 (사용자 의견)**
- 드론을 잡으려면 base(Stewart) 움직임과 팔 움직임이 맞물려야 한다: 윗판이 올라오는 순간을 피해 닫고, 윗판 움직임을 미리 보고 팔이 따라간다.
- 이 연결을 처음부터 attention으로 배우는 선생이 있어야, 언제 어떤 base 미래를 보고 팔을 어디로 보내는지가 선생 단계에서 생긴다.
- MLP 선생은 이 연결을 입력 벡터 안에 섞어서 배우므로, 학생이 attention 구조라도 따라 할 대상에는 그런 구조가 없다.

**설계안**
| 항목 | 내용 |
|---|---|
| 입력(특권) | 실제 드론 위치·속도, 정확한 미래 base 자세(`stewart_future_pose`, `source="true"`), base 기록(FK·IMU 2 s), 정확한 잡을 지점 격자(`intercept_grid`, `source="true"`), 팔 상태 |
| 토큰 | base 시간 토큰(과거 + 정확한 미래), 잡을 지점 격자(G와 같은 270점), 필요하면 과거 팔 명령 토큰(팔 반동이 윗판에 주는 영향) |
| query | 팔 상태(A·B·G와 같음). 다른 안: base 토큰과 팔 토큰 사이 교차 attention으로 연결을 직접 표현 |
| 학습 | PPO. 처음부터 학습하거나, 지금 MLP 선생에서 증류한 뒤 PPO로 이어서 학습(빠른 출발) |
| 그다음 | 같은 구조의 학생으로 증류(입력만 실물용으로 바꿈)하거나, 2단계 PPO(잡음·마커 공백·Pohang)로 바로 실물용 정책 |
| 확인할 것 | 사인파 big·Pohang에서 MLP 선생보다 나은지, attention이 닫기 직전 base 미래 토큰으로 옮겨 가는지, 같은 구조 학생이 MLP 선생 학생보다 덜 잃는지 |

**구조 초안 (2026-12-01, 나중 계획)**
```
query  : 팔 상태 + MLP 선생 입력 전체(실제 드론 자세·속도, base 상태 등 특권 정보)
토큰 ① base 시간 : 과거 2 s 윗판 자세·속도 60개 + 정확한 미래 0.1 … 1.0 s 10개
토큰 ② 팔 시간   : 과거 1 s 팔 명령·TCP 위치 30개 (base-팔 연결)
토큰 ③ 잡을 지점 격자 : 정확한 정보의 270점 (G와 같은 격자, source="true")
①+② → self-attention 1층(base와 팔 토큰이 서로 참고) → query cross-attention ─┐
③   → query cross-attention ───────────────────────────────────────────────────┴→ MLP → 행동
critic: 특권 정보 MLP (지금과 같음)
```
- 학습 순서: `try28s`에서 증류(빠른 출발) → PPO(특권 정보, 사인파 + Pohang, 연속 Stewart) → MLP 선생과 비교 → 같은 구조 학생으로 증류.
- base-팔 연결은 ①+② self-attention의 가중치(base 미래 토큰 ↔ 팔 토큰)로 확인.

## 20. 1단계 결과 (2026-12-02): G, 연속 Stewart 평가, 예측기 하이브리드·σ 보정, 2단계 PPO

### 20.1 구조 G 학습·평가
- 16.1과 같은 조건으로 증류(선생 `try28s`, 1500 iteration, seed 42·7). 끝 behavior loss 0.232 / 0.204, 학습 중 성공률 0.44 / 0.44(A·B와 비슷).
- 평가(16.2와 같은 방법, 성공률 %, 가림 없음 / 기본):

| 학생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| B | 94.7 / 82.8 | 90.2 / 79.7 | 62.9 / 52.2 | 95.6 / 85.7 | 88.5 / 77.0 |
| **G** | 91.8 / 85.4 | 84.6 / 79.7 | 55.9 / 49.4 | 93.9 / 85.8 | 86.5 / 79.5 |
| B4 (MLP) | 94.0 / 87.8 | 92.5 / 85.2 | 79.7 / 65.7 | 94.3 / 88.6 | 84.8 / 79.5 |

- **G는 B보다 낫지 않다.** 가림 없음에서는 B보다 2~7 %p 낮고, 기본 조건(긴 마커 공백)에서는 비슷하거나 조금 높다(Pohang ×3 79.5 vs 77.0).
  사인파 big의 차이(B4 대비 약 20 %p)는 그대로다 → 증류 단계의 한계이고 입력 구조(점 10개 vs 270개) 문제는 아니다.
- 평가 표본 하나는 256회라 ±3 %p 정도 흔들린다(G seed 42 사인 big 가림 없음: 52.7 / 61.7).

### 20.2 G attention 영상 (`scripts/render_attention_overlay.py`, 학습 seed 42, 사인파 big)
- `outputs/attention_overlay/attnG_wrist.mp4`, `attnG_scene.mp4`(git 밖). 270점을 손목 카메라 화면과 바깥 시점에 attention 크기(빨강·크기)로 그림.
- 접근 중에는 점들이 화면에 넓게 퍼지고 가장 큰 attention이 평균(1/270 ≈ 0.004)의 약 3배(0.011~0.012)라서 B(10점)보다 고르게 본다.
  드론에 가까워지면 큰 점이 짧은 τ(0.1~0.3 s) 격자로 모인다(영상 프레임의 최대 τ 표시). 격자 안 어느 쪽(위/아래·앞/뒤)을 고르는지는 숫자로 정리하지 않았다.

### 20.3 연속 Stewart 모드로 평가 (학습 없음, 16.5)
- `env.actions.base_motion.continuous=True`, 가림 없음, 평가 seed 0, 학습 seed 2개 평균. 괄호는 리셋 모드(20.1, 16.2).

| 학생 | 사인 mid | 사인 big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|
| A | 83.8 (86.0) | 58.2 (59.1) | 91.0 (93.9) | 84.8 (83.5) |
| B | 88.9 (90.2) | 57.6 (62.9) | 95.7 (95.6) | 90.0 (88.5) |
| G | 80.5 (84.6) | 53.3 (55.9) | 93.2 (93.9) | 83.2 (86.5) |
| B4 (MLP) | 93.0 (92.5) | 79.7 (79.7) | 95.7 (94.3) | 84.6 (84.8) |

- 차이가 대부분 표본 흔들림(±3 %p) 안이다. **리셋 때 윗판이 중앙으로 돌아오는 기준점이 없어도 정책이 무너지지 않는다**(16.3의 A 대각선 우려는 문제 아님).
- Pohang ×3 연속에서도 B가 가장 높다(90.0 vs B4 84.6).

### 20.4 예측기: MLP + 긴 창 AR 하이브리드, σ 보정
- `hybrid_ar+mlp`: 이동 창 AR 예측(창 최대 20 s)을 기준으로 MLP가 잔차를 배움(`compare_base_predictors.py`의 `LEARNED`).
- 연속 Pohang test, 샘플은 움직임 시작 뒤 10 s 이상, skill(roll·pitch, 모든 lead 평균):

| 후보 | 학습 데이터 | 연속 ×1 | 연속 ×3 |
|---|---|---|---|
| **MLP 앙상블(지금 사용)** | 사인파 + Pohang(에피소드) | 0.644 | **0.625** |
| 하이브리드 AR + MLP | 사인파 + Pohang 연속, 학습 샘플 ≥ 2 s | 0.607 | 0.591 |
| 하이브리드 AR + MLP | Pohang 연속만, 학습 샘플 ≥ 10 s | 0.650 | 0.581 |
| 하이브리드 AR + 선형 | Pohang 연속만, 학습 샘플 ≥ 10 s | **0.666** | 0.596 |
| 이동 창 AR(20 s) | 없음 | 0.611 | 0.611 |

- 긴 창 하이브리드는 Pohang ×1에서만 조금 낫고(+0.02), 진폭 ×3에서는 MLP 앙상블보다 나쁘다. GPU 시간도 약 9배(6 ms vs 0.7 ms, 1024 env).
  → **지금 MLP 앙상블을 그대로 쓴다.** 하이브리드는 실제 배 데이터가 더 많아지면(진폭 다양) 다시 볼 후보.
- **σ 보정**(`ensemble_spread`의 `scale_for_95`: 오차의 95 %가 2σ 안에 들게 하는 배율):

| lead | 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1.0 s |
|---|---|---|---|---|---|
| 사인파 | 5.6 | 4.1 | 3.4 | 2.9 | 2.6 |
| Pohang 연속 ×1 | 6.4 | 5.2 | 4.6 | 4.0 | 3.6 |
| Pohang 연속 ×3 | 4.9 | 4.0 | 3.5 | 3.1 | 2.7 |

  - 앙상블 σ는 실제 오차보다 3~6배 작다(짧은 lead일수록 심함). 보정 배율은 `stewart_predicted_future`의 `std_scale`(기본 1.0)로 줄 수 있다.
  - 이미 학습된 B·G·B4는 보정 전 σ로 학습했으므로 바꾸면 입력 분포가 달라진다. 보정(예: `std_scale=4`)은 **다음 학습부터** 적용.

### 20.5 B의 2단계 PPO (8절 2단계)
- 시작점: 증류한 B(학습 seed 42·7, `model_1499.pt`) → `scripts/student_to_ppo.py`(학생 → actor, 선생 `try28s`의 critic, 행동 std 0.1).
- `AttnBPPORunnerCfg`(lr 3e-5, entropy 0.0005), 1024 env, 1500 iteration(seed당 약 2.7시간, 두 개 동시).
- 학습 환경:
  - 사인파 small·mid·big 같은 비율(기본은 big 0.25).
  - env의 30 %는 Pohang train 재생, 진폭 ×1~×3 무작위(`replay_fraction=0.3`, `replay_scale=[1,3]`, `MixedMotion`).
  - 연속 Stewart 모드, 마커 공백은 기본(그대로).
- run: `logs/rsl_rl/drone_grasp_ur5_attention/2026-12-02_00-13-25_attnBppo_s42`, `..._00-14-10_attnBppo_s7`.

**중간 체크포인트 평가** (가림 없음, 성공률 %):

| iteration | 0 (첫 갱신 뒤) | **200** | 600 | 1499 |
|---|---|---|---|---|
| 사인 big | 55.7 | **72.9** | 73.9 | 68.7 |
| Pohang ×3 | 85.0 | **92.7** | 90.4 | 88.4 |

- iteration 0(`model_0.pt`는 첫 PPO 갱신 한 번 뒤)에서 7 %p 떨어진다.
  - 새로 시작한 Adam은 첫 걸음마다 모든 가중치를 거의 lr만큼 같은 크기로 움직인다.
  - 변환 자체는 같다: 같은 관측에서 증류 B와 변환 actor의 행동 차이가 0, 같은 평가 seed에서 결과도 같다.
- 200까지 빠르게 회복하며 좋아지고, 그 뒤로는 그대로이거나 조금 나빠진다.
  - 1499에서는 머뭇거리다 끝나는 실패(`time_out`)가 늘었다(전체 292회, 200에서는 51회).

**iteration 200 전체 평가** (가림 없음 / 기본):

| 학생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| B (증류) | 94.7 / 82.8 | 90.2 / 79.7 | 62.9 / 52.2 | 95.6 / 85.7 | 88.5 / 77.0 |
| **B + PPO 200** | **96.1 / 88.4** | **93.3** / 82.8 | 72.9 / 64.5 | **96.0 / 88.6** | **92.7 / 82.7** |
| B + PPO 1499 | 93.1 / 84.2 | 91.2 / 80.2 | 68.7 / 55.4 | 94.0 / 86.3 | 88.4 / 78.2 |
| B4 (MLP) | 94.0 / 87.8 | 92.5 / **85.2** | **79.7 / 65.7** | 94.3 / **88.6** | 84.8 / 79.5 |

- **PPO 200은 10개 조건 모두에서 증류 B보다 낫다.** 사인 big은 +10 / +12 %p, Pohang ×3은 +4 / +6 %p.
- B4(MLP)와 비교:
  - 사인 big 가림 없음의 차이가 17 %p에서 7 %p로 줄었다. 기본 조건은 거의 같다(64.5 vs 65.7).
  - Pohang ×3에서는 B4보다 8 / 3 %p 높다.
  - small·mid·Pohang ×1도 같거나 높다. mid 기본만 2.4 %p 낮다.
- **연속 모드 평가**(1499, 가림 없음): mid 90.4, big 69.5, Pohang ×1 93.6, Pohang ×3 84.8. 리셋 모드와 표본 흔들림 안에서 같다.
- **권장 체크포인트: `model_200.pt`**(두 seed 모두).
- 다음 PPO에서 바꿀 것:
  - 처음 수십 iteration은 lr warm-up(또는 더 작은 lr).
  - 중간 평가로 조기 종료.
  - 400 iteration 안팎이면 충분해 보인다.

명령(`train_attn.sh`와 같은 형식, 레포 폴더에서):
```bash
D=logs/rsl_rl/drone_grasp_ur5_attention/<B 증류 run>
T28=logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-08-35_try28s_stewart_markerview/model_44088.pt
uv run python scripts/student_to_ppo.py --student $D/model_1499.pt --teacher $T28 --out $D/model_1499_ppo.pt --std 0.1
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-AttnB-Student --agent rsl_rl_attention_ppo_cfg_entry_point \
  --num_envs 1024 --max_iterations 1500 --checkpoint $D/model_1499_ppo.pt --no-resume_optimizer_state \
  env.curriculum.base_motion.params.initial=1.0 \
  env.actions.base_motion.replay_file=$PWD/src/drone_grasp_rl/assets/data/base_motion/pohang00_rpy.npz \
  env.actions.base_motion.replay_split=train env.actions.base_motion.replay_fraction=0.3 \
  "env.actions.base_motion.replay_scale=[1.0,3.0]" env.actions.base_motion.continuous=True \
  env.actions.base_motion.preset_weights.big=1.0 agent.seed=42 agent.run_name=attnBppo_s42
# 평가: scripts/eval_policy.py ... --agent rsl_rl_attention_ppo_cfg_entry_point --checkpoint <run>/model_200.pt
```

### 20.6 다음 후보
1. 실물용 후보는 **B + PPO 200**. 마커 공백이 긴 조건(기본)에서 B4와 비슷하거나 낫다.
2. 같은 PPO를 G·A에도 적용해 구조 비교를 PPO 뒤 상태로 다시 하기(증류만으로는 B > A ≈ G).
3. lr warm-up과 조기 종료를 넣은 PPO, 예측기 σ 보정(`std_scale`)을 켠 재학습.
4. 나중 계획(18·19절): 이미지 patch attention, attention 구조의 선생.

## 21. 18·19절 구현과 결과 (2026-12-02): 이미지 patch attention 학생 I, attention 선생 T

### 21.1 구현
- `src/drone_grasp_rl/rl/models.py`
  - patch 토큰 encoder(`encoder="patch"`): stride 2 conv 3층 → 8 × 8 픽셀 patch마다 특징 + 화면 위치(u, v) + 평균 깊이.
    96 × 128 RGB-D 이미지에서 12 × 16 = 192개 토큰. 정규화기 없음(이미지 그대로).
  - block별 self-attention 층(선택, `self_attention=[1, 0]`): pre-norm MHA + FFN. 비어 있으면 A·B·G와 같아서 예전 체크포인트도 그대로 읽힌다.
- 구조 I (`DroneGraspRl-Grasp-UR5-Stewart-AttnI-Student`, `AttnIDistillationRunnerCfg`)
  - query `att_arm`. block ① `att_base` + `att_future`(A와 같음), block ② `student_image`(192 patch).
  - **마커 입력 없음.** `att_drone`은 접근 감속 규칙에만 남김(이미지 학생 `is3`와 같음).
  - `try28s`에서 증류, 256 env(카메라 렌더링), `gradient_length=2`, 2000 iteration(약 5.5시간, 9.4 s/it).
- 구조 T (`DroneGraspRl-Grasp-UR5-Stewart-AttnTeacher`, `AttnTDistillationRunnerCfg` / `AttnTPPORunnerCfg`)
  - query `policy`(MLP 선생 입력 70차원 전체, 특권 정보).
  - block ① `tea_base`(FK·IMU 60개, 2 s) + `tea_future`(정확한 미래 10개) + `tea_arm`(팔 명령·TCP 30개, 1 s) → self-attention 1층(head 4).
  - block ② `tea_grid`(정확한 잡을 지점 격자 270점, `source="true"`).
  - `try28s`에서 증류(1024 env, 1500 iteration, seed 42·7) → PPO 600 iteration(seed 42).
  - PPO는 270점 격자 attention 때문에 minibatch 6144개에서 GPU 메모리가 부족 → `agent.algorithm.num_mini_batches=16`.
- `scripts/render_attention_overlay.py --block 1`: I의 patch attention을 정책이 받는 손목 이미지 위 heat map으로 그림.

### 21.2 구조 I 결과 (학습 seed 42, 성공률 %, 평가 seed 2개 × 256회)

| 학생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| **I** (patch attention, 마커 없음, 2000 it) | 90.4 / 89.1 | 89.3 / 84.6 | 67.4 / 59.4 | 91.4 / 89.5 | 81.4 / 79.5 |
| `is3` (이미지 CNN, 마커 없음, 3000 it) | **97.3 / 90.2** | **93.4 / 86.5** | **74.8 / 67.0** | **94.7 / 93.0** | **89.5 / 85.7** |
| B (마커 사용, 증류) | 94.7 / 82.8 | 90.2 / 79.7 | 62.9 / 52.2 | 95.6 / 85.7 | 88.5 / 77.0 |
| B + PPO 200 | 96.1 / 88.4 | 93.3 / 82.8 | 72.9 / 64.5 | 96.0 / 88.6 | 92.7 / 82.7 |

(가림 없음 / 기본. 이미지 학생에서 "가림"은 감속 규칙이 쓰는 마커 공백만 뜻함.)
- I는 **CNN 이미지 학생 `is3`보다 4~8 %p 낮다.** 학습량이 다르다(`is3` 3000 it, 실제 배치 512, I 2000 it, seed 1개).
- 마커를 쓰는 B(증류)와는 비슷하고, 기본 조건(마커 공백)에서는 B보다 높다. 다만 차이는 이미지 대 마커라는 입력 차이이고, `is3`도 같은 장점을 가진다.
- 실패는 대부분 드론 치기(`drone_knocked` 665회, `slip` 217회). `is3`도 같은 경향(460 / 179).
- `is3` 평가 주의: 학습 당시 학생 기록 길이가 10이었고 지금 기본값은 3 → `env.observations.student_proprio.history_length=10`을 붙여야 체크포인트가 읽힌다.

**attention 영상** `outputs/attention_overlay/attnI_image.mp4`(git 밖, 사인파 big, 300 step)
- 멀리서는 드론 몸통 중심의 patch 하나에 모인다(최대 가중치 약 0.1, 고르게 볼 때 1/192 ≈ 0.005의 약 18배).
- 가까워지면 몸통 전체로 퍼지고(최대 0.02 안팎), 드론이 화면을 채우면 몸통 가장자리·팔 이음새와 뒤 배경이 보이는 틈으로 옮겨 간다.
  가장자리로 드론과의 상대 위치를 읽는 것으로 보인다(숫자로 확인하지 않음).
- 마커 없이도 이미지 안에서 드론을 찾아 본다는 점은 확인. 다만 성공률은 CNN 쪽이 높다.

### 21.3 구조 T 결과 (기본 조건, 성공률 %)

| 선생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| **T (증류, seed 42·7 평균)** | **98.0** | 97.5 | **88.3** | 96.3 | **93.1** |
| T seed 42 / seed 7 | 97.9 / 98.2 | 96.9 / 98.0 | 87.9 / 88.7 | 96.7 / 95.9 | 93.9 / 92.2 |
| T + PPO 200 | 94.1 | 94.3 | 84.2 | 96.3 | 90.2 |
| T + PPO 400 | 93.9 | 94.5 | 81.1 | 94.9 | 92.0 |
| T + PPO 599 | 93.8 | 93.4 | 77.7 | 93.9 | 91.4 |
| `try28s` (MLP 선생) | 96.7 | **98.0** | 87.1 | **96.9** | 91.8 |

- **증류만으로 attention 선생이 MLP 선생과 같은 수준**(두 seed 모두, 차이 ±1~2 %p, 표본 흔들림 안).
  attention 구조가 선생의 행동을 잃지 않고 담을 수 있다는 것은 확인. 더 나은 선생은 아직 아니다.
- **PPO는 오히려 나빠졌다**(사인 big 88 → 84 → 81 → 78). B의 PPO(20.5)와 달리 시작점이 이미 선생 수준이라 올라갈 여지가 작고,
  새 Adam의 첫 걸음 손실 + 학습 분포(Pohang ×1~3, 연속, big 비중 큼)와 평가 분포 차이로 보인다. 실패는 `drone_knocked`이 늘었다.
- 권장: **T는 증류 체크포인트(`model_1499.pt`)를 쓴다.** PPO를 다시 한다면 lr을 더 낮추고(1e-5) warm-up, critic만 먼저 몇십 iteration 학습한 뒤 actor를 푸는 방식.
- run: `logs/rsl_rl/drone_grasp_ur5_attention_teacher/2026-12-02_13-03-54_attnT_s42`, `..._16-27-20_attnT_s7`, `..._19-35-51_attnTppo_s42`.

명령(레포 폴더에서):
```bash
T28=logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-08-35_try28s_stewart_markerview/model_44088.pt
# T 증류
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-AttnTeacher --num_envs 1024 --max_iterations 1500 --checkpoint $T28 \
  env.curriculum.base_motion.params.initial=1.0 agent.seed=42 agent.run_name=attnT_s42
# I 증류 (카메라, 256 env)
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-AttnI-Student --num_envs 256 --max_iterations 2000 --checkpoint $T28 \
  env.curriculum.base_motion.params.initial=1.0 env.observations.att_drone.drone_pose.params.blackout_rate=0.0 \
  agent.seed=42 agent.run_name=attnI_s42
# T PPO: student_to_ppo.py로 변환 뒤 20.5와 같은 명령에서 --task만 AttnTeacher, agent.algorithm.num_mini_batches=16 추가
# I heat map 영상
uv run --extra isaacsim python scripts/render_attention_overlay.py --task DroneGraspRl-Grasp-UR5-Stewart-AttnI-Student \
  --checkpoint <I run>/model_1999.pt --block 1 --steps 300 --base_preset big --out outputs/attention_overlay/attnI
uv run --project tools/lerobot_export python tools/lerobot_export/frames_to_mp4.py outputs/attention_overlay/attnI/image \
  outputs/attention_overlay/attnI_image.mp4
```

### 21.4 다음 후보
1. I를 `is3`와 같은 학습량(3000 it)까지 이어서 학습하고 seed 하나 더 → 구조 차이(patch attention vs CNN)를 공정하게 비교.
2. I의 patch 가리기 실험(heat map이 높은 patch를 가렸을 때 성공률), I + 마커 토큰(이미지 + 마커) 변형.
3. T의 self-attention 가중치(base 미래 토큰 ↔ 팔 토큰)를 닫기 직전에 기록해 base-팔 연결이 생겼는지 확인.
4. T를 선생으로 같은 구조 학생 증류(19절 "그다음"). T가 MLP 선생과 같은 수준이라 이득은 구조가 맞는 데서만 기대.

## 22. big 파도에서 더 잘 잡기 4가지 (2026-12-03): 학생 PPO 2단계, base feed-forward, 닫는 시점 게이트, big 위주 증류

배경: big 파도에서 선생(`try28s`)은 약 88 %를 잡지만 학생은 65~80 %. 학생이 더 많이 실패하는 경우는 거의 모두 `drone_knocked`이다.
그리퍼가 닫히는 약 2.2 s 동안 base가 위아래로 움직이면서 드론을 친다. hover는 base의 x/y만 따라가고 z는 따라가지 않는다.
네 가지를 하나씩 시험했다. 모두 `try28s`(또는 그 이어 학습)에서 시작했다.

### 22.1 구현 (커밋 7501d43)
- `mdp/actions.py`, `InterpolatedRelativeJointPositionAction`
  - `base_feedforward`(기본 0.0): 정책 step마다 base 때문에 생기는 TCP 수직 속도를 6D Jacobian DLS(감쇠 0.05)로 지운다.
    twist = [0, 0, −g·v_z, 0, 0, 0]이고, 관절 step을 정책 step에 더한다(감속 제한기 전, 잡은 뒤에도).
  - base 속도는 `base_velocity="fk"`(배포 가능, Stewart FK 출력) 또는 `"true"`를 따른다. Stewart FK/IK 자체는 바꾸지 않았고 FK 출력만 읽는다.
  - 확인: 정책 행동 0, big에서 TCP z 표준편차가 112.2 mm → 7.7 mm(범위 329.6 → 23.3 mm)로 줄었다.
- `mdp/actions.py`, `ProfiledBinaryJointPositionAction`
  - `close_gate_speed`(기본 None)와 `close_gate_max_wait`(1 s): 닫기 명령을 받아 두었다가, FK 판 수직 속도 |v_z| ≥ 문턱일 때 닫는다. `max_wait`이 지나면 문턱과 상관없이 닫는다.
- `ImageStudentPPORunnerCfg`(이미지 학생 `is3`의 PPO 2단계). `ImageStudent` task에 `rsl_rl_student_ppo_cfg_entry_point`로 연결했다.
- `scripts/eval_policy.py --close_timing`: 처음 닫는 순간의 base |v_z|, |a_z|, 닫는 동안 TCP−드론 상대 v_z 구간별로 잡은 비율을 출력한다.

### 22.2 결과 (성공률 %, 가림 없음 / 기본, 평가 seed 2개 × 256회)

| 정책 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| B4 (증류, 기준) | 94.0 / 87.8 | 92.5 / 85.2 | 79.7 / 65.7 | 94.3 / 88.6 | 84.8 / 79.5 |
| **B4 + PPO 399** (학습 seed 42·7 평균) | **98.3 / 93.7** | **97.4 / 89.5** | **86.2 / 72.5** | **97.9 / 91.7** | **90.7 / 83.8** |
| `is3` (이미지 CNN, 기준) | 97.3 / 90.2 | 93.4 / 86.5 | 74.8 / 67.0 | 94.7 / 93.0 | 89.5 / 85.7 |
| **`is3` + PPO 399** (seed 42) | 95.7 / **93.9** | 93.4 / **88.7** | **81.4 / 68.2** | **96.9 / 93.9** | **92.8 / 89.3** |
| `b4big` (big 가중치 2.0으로 증류, seed 42) | 92.6 / 81.4 | 88.5 / 77.5 | 69.5 / 57.8 | 93.6 / 86.7 | 81.4 / 76.6 |
| `b4ff` (`try29ff`에서 feed-forward 켜고 증류, seed 42) | 93.9 / 84.0 | 88.3 / 79.1 | 64.5 / 51.2 | 94.7 / 87.3 | 81.1 / 77.3 |

선생 (기본 조건):

| 선생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| `try28s` (기준) | 96.7 | **98.0** | 87.1 | 96.9 | 91.8 |
| **`try31ctl` (대조군: 아무것도 켜지 않고 3000 it 이어 학습)** | 98.2 | 96.3 | **87.3** | 97.7 | 95.1 |
| `try29ff` (feed-forward 1.0 켜고 3000 it 이어 학습) | 97.5 | 95.1 | 82.4 | 97.3 | **95.3** |
| `try30gate` (게이트 0.05 켜고 3000 it 이어 학습) | **98.6** | 95.9 | 85.9 | **97.9** | 93.2 |

`try29ff`, `try30gate`, `try31ctl`은 `try28s`에서 같은 설정(1024 env, seed 42, 움직임 크기 1)으로 3000 it 이어 학습했고, 켠 기능만 다르다.
그래서 두 기능의 효과는 `try31ctl`과 비교한다.

**① 학생 PPO 2단계 (짧게 400 it): 효과 있음, 가장 좋다.**
- B4: 10개 조건 모두 올랐다(+3~7 %p). 가림 없는 big은 선생(87.1)과 거의 같은 86.2이다.
  B + PPO(20.5)와 달리 이미 좋은 학생에서 시작해도 나빠지지 않았다.
- 체크포인트별 (가림 없음, big / Pohang ×3):

  | iteration | 100 | 200 | 300 | 399 |
  |---|---|---|---|---|
  | big / Pohang ×3 | 84.3 / 86.5 | 86.2 / 88.6 | 85.9 / 89.6 | 86.3 / 90.7 |

  → 마지막(399)이 가장 좋다. 더 길게 학습해 볼 여지가 있다.
- `is3`: big 가림없음 +6.6, Pohang ×3 +3.3~3.6이다. small 가림없음만 −1.6이다. 200 it에서는 big 78.5, Pohang ×3 91.4였다.
- 기본 조건(마커 공백)의 big은 72.5로, 선생과 아직 약 15 %p 차이가 난다. 남은 차이는 주로 마커 가림이다.
- 설정: actor = 학생, critic = `try28s`, 행동 std 0.1, 새 optimizer, lr 3e-5, entropy 0.0005.
  학습 분포는 Pohang replay 0.3(배율 1~3), 연속 Stewart, big 가중치 1.0이다.

**② base feed-forward + residual 정책: 효과 없음(big은 오히려 나빠짐).**
- 대조군 `try31ctl`과 비교하면 feed-forward는 big −4.9, mid −1.2, Pohang ×3 +0.2 %p이다.
  처음에 보였던 Pohang ×3 +3.5 %p는 3000 it 더 학습한 효과였고, feed-forward 효과가 아니었다.
  학생 `b4ff`는 big이 B4보다 15 %p 낮다.
  big 실패 중 `drone_knocked`은 37회로 대조군(31)과 비슷하고, `slip`이 53회로 대조군(33)보다 많다. 줄이려던 치기는 줄지 않았다.
- 추정 원인(확인하지 않음)
  - `try28s`는 base를 따라 움직이는 팔에 맞춰져 있었다. feed-forward를 켜면 같은 정책 행동이 다른 움직임이 되고, 3000 it 안에 다시 맞추지 못했다.
  - FK 속도는 한 step 늦어 큰 진폭에서 보정이 틀어질 수 있다.
  - 게이트 없이 닫는 것과의 상호작용(실패 중 `slip` 비율이 늘었다)도 있을 수 있다.

**③ 닫는 시점 게이트: 효과 없음.**
- B4에 평가할 때만 게이트를 켜면 오히려 떨어진다. 꺼짐 81.6 → 0.05 m/s 72.3 → 0.08 m/s 60.6 %(가림 없는 big, seed 2개).
  닫기를 기다리는 동안 팔이 계속 다가가 드론을 친다.
- `--close_timing` 진단(B4, big): 처음 닫을 때 base |v_z| < 50 mm/s 구간이 76~77 %, 나머지 구간이 79~87 %다. 기대와 달리 base가 느릴 때 닫는 쪽이 오히려 덜 잡는다.
  |a_z|는 모두 0.5 m/s² 미만이라 구간 정보가 없었다.
- 게이트를 켜고 학습한 선생 `try30gate`는 대조군 `try31ctl`보다 big −1.4, Pohang ×3 −1.9 %p이다(표본 흔들림 안팎).
  big에서 `drone_knocked`은 25회로 대조군(31)보다 조금 줄고, `slip`은 46회로 대조군(33)보다 늘었다.
  그래서 게이트 학생 증류는 하지 않았다.

**④ big 위주 증류 데이터 (big 가중치 0.25 → 2.0): 효과 없음(전 조건 1~10 %p 하락).**
- 다른 설정은 B4와 같다(1500 it, 기록 10, 가림 0). 추정: big에서는 선생도 12 %를 놓친다.
  big 비중이 커지면 학생이 선생의 실패 궤적까지 더 많이 따라 하고, small/mid 데이터가 줄어 접근 동작 자체가 덜 다듬어진다.

**정리**
- 확실한 개선은 **① PPO 2단계** 하나다. 권장 학생은 **B4 + PPO 399**(마커 사용)와 **`is3` + PPO 399**(이미지)이다.
- ②~④는 모두 개선이 없었다. 대조군 `try31ctl`로 ②의 big 하락(−4.9 %p)은 feed-forward 때문임을 확인했다(seed 1개).
- 다음 후보
  1. 학생 PPO를 800~1000 it까지 늘리고, 마커 가림(기본 조건)이 있는 상태로 PPO를 학습한다.
  2. ~~feed-forward를 처음부터 켠 선생 학습~~ → 22.3에서 했다. 효과 없음(big −10.6 %p).
  3. 선생 이어 학습만으로 Pohang ×3이 91.8 → 95.1로 올랐다. `try31ctl`을 새 선생으로 쓰고 학생을 다시 증류해 본다.

### 22.3 feed-forward를 처음부터 켠 선생 (2026-12-04)

②에서는 base를 따라가도록 이미 학습된 `try28s`에 feed-forward를 나중에 켰다. 그래서 "정책이 다시 맞추지 못했을 뿐"일 수 있었다.
이번에는 Stewart 움직임을 아직 배우지 않은 상태에서 feed-forward를 켜고, 꺼진 대조군과 같은 조건으로 학습했다.

**완전히 처음부터(`try32ffs`): 실패, 중단.** 1500 it 동안 잡기 0 %였다. 그리퍼를 닫는 동작을 끝내 찾지 못했다.

**고정 base 선생에서 시작(`try32ff` / `try32ctl`)**
- 시작점: 고정 base 선생 `try28f`(52차원 입력)를 `scripts/expand_policy_inputs.py --old_policy_dim 52 --new_policy_dim 70`으로 Stewart 입력(70차원)에 맞게 늘렸다.
  - 새 입력 18개(`base_imu`, `base_state`)의 가중치는 0으로 넣었다. 정규화 통계는 `try28s`의 값을 썼다(`stewart_base_obs_stats.pt`).
  - optimizer 상태를 유지했다. 새 Adam으로 시작하면 수렴한 정책이 망가진다.
- 설정: 1024 env, 4000 it, seed 42. 벌점 가중치는 처음부터 최종값이고, base 움직임 크기는 0부터 올린다(`ramp_base_motion`).
  두 run은 `base_feedforward`(1.0 / 0.0)만 다르다.
- 적응: 처음에는 98 %가 `drone_knocked`였다(고정 base 정책이 Stewart 위의 기하에 맞지 않음). 약 500~600 it 안에 회복했다.

  | iteration | 20396 | 20496 | 20596 | 20696 | 24095 (마지막) |
  |---|---|---|---|---|---|
  | ff 켬: 잡음 / 침 | 0.05 / 0.79 | 0.51 / 0.22 | 0.80 / 0.05 | 0.92 / 0.02 | 0.95 / 0.01 |
  | ff 끔: 잡음 / 침 | 0.01 / 0.86 | 0.38 / 0.38 | 0.82 / 0.09 | 0.97 / 0.03 | 0.91 / 0.02 |

  두 run 모두 움직임 크기 1.0까지 올라갔다. 회복 속도는 비슷하다(앞서 새 Adam으로 했을 때 ff가 빨랐던 것은 우연으로 본다).

결과 (기본 조건, 평가 seed 2개 × 256회, 성공률 %):

| 선생 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| `try32ctl` (feed-forward 끔) | 98.0 | **98.2** | **84.8** | 98.2 | **92.8** |
| `try32ff` (feed-forward 1.0) | **99.2** | 97.9 | 74.2 | **99.4** | 92.6 |
| 차이 (ff − ctl) | +1.2 | −0.3 | **−10.6** | +1.2 | −0.2 |

big 실패 내역 (512회 중):

| 선생 | `slip` | `drone_knocked` | `time_out` |
|---|---|---|---|
| `try32ctl` | 20 | 54 | 4 |
| `try32ff` | **71** | 53 | 8 |
| (참고) `try31ctl` / `try29ff` | 33 / **53** | 31 / 37 | 1 / 0 |

**판단: 처음부터 켜도 feed-forward는 효과가 없다. big에서는 확실히 나빠진다.**
- 작은 움직임(small, Pohang ×1)에서는 약 +1 %p로 조금 낫다. 큰 움직임(big)에서는 −10.6 %p이다.
- ②와 같은 모양이다. 줄이려던 `drone_knocked`은 그대로이고, **`slip`만 크게 늘었다**(20 → 71). 정책이 다시 맞추지 못한 문제가 아니라 feed-forward 자체의 문제다.
- 추정 원인(확인하지 않음)
  - FK 속도가 한 step 늦다. 큰 진폭에서는 잡은 뒤 TCP와 드론이 위아래로 어긋난다.
  - feed-forward는 잡은 뒤에도 켜져 있어, 쥔 드론을 수직으로 끌어 미끄러뜨린다.
  - 확인하려면 잡은 뒤에는 끄거나(`grasp` 이후 0), `base_velocity="true"`로 늦음을 없애고 평가하면 된다.
- 학습 중 지표(혼합 분포)에서는 ff 쪽 `drone_knocked`이 0.011로 끔(0.020)보다 낮았다. 하지만 평가의 big에서는 차이가 없었다.
- 결론: feed-forward는 더 진행하지 않는다. 선생 개선은 다음 후보 3(`try31ctl`로 학생 다시 증류)이 낫다.

run 폴더
- `logs/rsl_rl/drone_grasp_ur5_student/`
  - `2026-12-02_22-17-26_b4ppo_s42`, `2026-12-02_22-18-11_b4ppo_s7`
  - `2026-12-03_00-21-06_b4big_t28s_bigweight2`, `2026-12-03_04-18-10_b4ff_t29ff_feedforward`
- `logs/rsl_rl/drone_grasp_ur5_image_student/2026-12-02_23-17-16_is3ppo_s42`
- `logs/rsl_rl/drone_grasp_ur5/`
  - `2026-12-03_16-25-32_try31ctl_t28s_noff/model_47087.pt` (대조군)
  - `2026-12-02_22-23-00_try29ff_t28s_feedforward/model_47087.pt`
  - `2026-12-03_00-19-06_try30gate_t28s_closegate/model_47087.pt`
  - `2026-12-03_20-21-20_try32ff_fromfixed/model_24095.pt`, `2026-12-03_20-22-50_try32ctl_fromfixed/model_24095.pt` (22.3)
  - 중단한 run: `*_try32ffs_scratch_feedforward_stuck_stopped`, `*_try32{ff,ctl}_fromfixed_freshadam_stopped`
  - 22.3의 시작 체크포인트: `2026-11-25_13-10-35_try28f_fixed_markerview/model_20096_stewart.pt`

명령(레포 폴더에서):
```bash
T28=logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-08-35_try28s_stewart_markerview/model_44088.pt
POH=$PWD/src/drone_grasp_rl/assets/data/base_motion/pohang00_rpy.npz
MIX="env.curriculum.base_motion.params.initial=1.0 env.actions.base_motion.replay_file=$POH \
  env.actions.base_motion.replay_split=train env.actions.base_motion.replay_fraction=0.3 \
  env.actions.base_motion.replay_scale=[1.0,3.0] env.actions.base_motion.continuous=True \
  env.actions.base_motion.preset_weights.big=1.0"
# ① 학생 PPO 2단계 (B4). is3는 --task ...-ImageStudent --num_envs 256,
#    env.observations.student_proprio.history_length=10, 시작 체크포인트 is3 model_2999_ppo.pt
uv run python scripts/student_to_ppo.py --student <B4 run>/model_1499.pt --teacher $T28 --out <B4 run>/model_1499_ppo.pt --std 0.1
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --agent rsl_rl_student_ppo_cfg_entry_point \
  --num_envs 1024 --max_iterations 400 --checkpoint <B4 run>/model_1499_ppo.pt --no-resume_optimizer_state \
  env.observations.student.history_length=10 $MIX agent.save_interval=50 agent.seed=42 agent.run_name=b4ppo_s42
# ② feed-forward 선생 → 학생
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task DroneGraspRl-Grasp-UR5-Stewart \
  --num_envs 1024 --max_iterations 3000 --checkpoint $T28 env.curriculum.base_motion.params.initial=1.0 \
  env.actions.arm_action.base_feedforward=1.0 agent.seed=42 agent.run_name=try29ff_t28s_feedforward
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --num_envs 1024 --max_iterations 1500 \
  --checkpoint <try29ff run>/model_47087.pt env.curriculum.base_motion.params.initial=1.0 \
  env.observations.student.history_length=10 env.observations.student.drone_pose.params.blackout_rate=0.0 \
  env.actions.arm_action.base_feedforward=1.0 agent.seed=42 agent.run_name=b4ff_t29ff_feedforward
# ③ 게이트 선생: ②의 선생 명령에서 base_feedforward 대신 env.actions.gripper_action.close_gate_speed=0.05
# 22.3 고정 base 선생에서 feed-forward 켜고/끄고 시작 (끔: base_feedforward=0.0, run_name=try32ctl_fromfixed)
F=logs/rsl_rl/drone_grasp_ur5/2026-11-25_13-10-35_try28f_fixed_markerview
uv run python scripts/expand_policy_inputs.py --checkpoint $F/model_20096.pt --out $F/model_20096_stewart.pt \
  --old_policy_dim 52 --new_policy_dim 70 --new_stats $F/stewart_base_obs_stats.pt
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task DroneGraspRl-Grasp-UR5-Stewart \
  --num_envs 1024 --max_iterations 4000 --checkpoint $F/model_20096_stewart.pt \
  env.curriculum.approach_speed.params.initial_weight=-10.0 env.curriculum.joint_acc.params.initial_weight=-0.0001 \
  env.curriculum.action_rate.params.initial_weight=-0.01 env.curriculum.arm_still.params.initial_weight=-1.5 \
  env.actions.arm_action.base_feedforward=1.0 agent.seed=42 agent.run_name=try32ff_fromfixed
# ④ big 위주 증류: ②의 학생 명령에서 --checkpoint $T28, base_feedforward 대신 env.actions.base_motion.preset_weights.big=2.0
# 평가 (예: B4 + PPO, big, 가림 없음). 선생은 --agent rsl_rl_cfg_entry_point, 켠 기능의 override를 같이 붙인다
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py \
  --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --agent rsl_rl_student_ppo_cfg_entry_point \
  --checkpoint <b4ppo run>/model_399.pt --num_envs 256 --seed 0 --hover mid --base_preset big --student_history 10 \
  env.observations.student.drone_pose.params.blackout_rate=0.0 [--close_timing]
```

---

## 23. 칼만 필터 원인과 마커 없는 감속 (2026-12-04)

배포용 학생은 잡는 점 근처에서 팔을 감속할 때 드론 속도·거리를 마커 측정값에서 얻는다(`marker_drone_pose_b`, `drone_velocity="marker"`).
두 가지를 했다. ① 칼만 필터가 학습 중에만 실패하던 원인 찾기, ② 마커 없이 손목 이미지로 거리·속도 얻기.

### 23.1 칼만 필터: 학습 중에만 실패한 원인 → TF32 행렬곱

**증상** ([moving_base_and_student.md](moving_base_and_student.md) 9절): 칼만으로 처음부터 증류하면 학습이 안 되는데, 학습된 학생을 칼만으로 평가하면 정상.

**재현** (B4 구조, 선생 `try28s`, 300 it, seed 42):

| 필터 | 학습 중 잡음 (300 it) | 드론 치기 |
|---|---|---|
| EMA | 0.51 | 0.46 |
| 칼만 (고치기 전) | 0.06 | 0.89 |

**원인 좁히기**
- 두 정책(EMA·칼만으로 학습)을 평가에서 두 필터로 바꿔 봐도 모두 85~88 % → 정책은 정상, **학습 실행에서만** 칼만이 나빠짐.
- 학습 환경 프로브(학습된 정책으로 12 it): 필터만 바꾸면 EMA 잡음 0.45, 칼만 0.03. 정책과 무관.
- 평가 스크립트에 학습 조건을 하나씩 넣어도 재현 안 됨: near start(드론을 그리퍼 바로 위에서 시작), 여러 에피소드 연속, env 1024개, 행동 잡음 0.05,
  학습 모드의 확률적 행동.
- 학습 중 첫 업데이트 전 24 step부터 칼만 추정 속도가 0.14 m/s(실제 0.05). 평가는 0.06 m/s. → 같은 입력에서 필터 계산 결과가 다름.
- **원인**: `isaaclab train`은 TF32 행렬곱을 켠다(`cuda_matmul_allow_tf32=True`, 유효숫자 약 3자리). 칼만은 `x @ F^T`, `F P F^T`를
  **월드 좌표**(env 1024개 격자에서 수십 m)로 계산 → 예측 위치가 cm 단위로 틀어짐. EMA는 행렬곱이 없어 영향 없음.
  독립 테스트(속도 오차, m/s): 위치 1 m → FP32 0.033 / TF32 0.033, 20 m → 0.033 / 0.071, 60 m → 0.033 / 0.194.
- **수정**: 칼만을 원소별 계산(위치·속도, 공분산 p00·p01·p11)으로 다시 쓰고, 위치는 env 원점 기준으로(`camera.py`).
  - 학습 환경 프로브: 칼만 잡음 0.03 → 0.50(EMA 0.45). 처음부터 증류: 100 it에 학습 중 잡음 0.45, 1500 it 끝 behavior loss 0.161(B4 0.164).

**효과** (B4 학습 seed 42, 성공률 %, 가림 없음 / 기본, 평가 seed 2개 × 256회):

| 학생 | 감속 속도 필터 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|---|
| B4 | EMA (지금 기본) | 95.9 / 89.8 | 96.1 / 86.3 | 80.3 / 66.2 | 95.7 / 89.5 | 84.6 / 80.7 |
| **B4** | **칼만 (평가만 바꿈)** | **97.5 / 93.4** | **96.7 / 91.2** | **82.0 / 73.6** | **97.7 / 92.6** | **86.7 / 83.8** |
| `b4kf` (칼만으로 다시 증류) | 칼만 | 94.1 / 90.8 | 90.4 / 89.5 | 73.8 / 70.7 | 93.6 / 91.2 | 85.9 / 82.8 |
| B4 + PPO 399 | EMA | 98.0 / 93.8 | 97.5 / 88.7 | 84.4 / 73.4 | 98.0 / 91.4 | 91.2 / 81.1 |
| **B4 + PPO 399** | **칼만 (평가만 바꿈)** | **98.8 / 94.7** | **98.0 / 90.8** | **85.4 / 76.6** | **99.0 / 94.9** | **92.2 / 86.3** |

- 같은 B4를 **평가 때 칼만으로만 바꿔도 10개 조건 모두 오른다**: 가림 없음 +0.6~2.1, 기본(마커 공백 있음) +3.1~7.4 %p. 공백 동안 오래된 속도를
  들고 있는 EMA와 달리 칼만은 0 쪽으로 줄어서다. 권장 학생 B4 + PPO 399도 모두 오른다: 가림 없음 +0.5~1.0, 기본 +0.9~5.2 %p
  (Pohang ×3 기본 81.1 → 86.3, big 기본 73.4 → 76.6).
- 칼만으로 다시 증류한 `b4kf`는 평가만 바꾼 것보다 낮다(가림 없음 big −8.2). 학습 seed 1개라 흔들림일 수 있지만, 다시 증류할 이득은 보이지 않는다.
- 속도 추정 오차(`eval_policy.py --velocity_diag`, 같은 측정값에 두 필터, EMA로 300 it 증류한 학생, mid 가림 없음, 중앙값 mm/s): 전체 EMA 51 / 칼만 43,
  30 cm 밖 123 / 62, 15~30 cm 66 / 46, 5~15 cm 38 / 32, 5 cm 안 46 / 45, 측정이 0.2 s 넘게 끊긴 동안 152 / 82.

### 23.2 마커 없는 감속: 손목 이미지에서 잡는 점 추정

이미지 학생 `is3`는 정책 입력에 마커를 쓰지 않지만 감속(거리·속도)은 아직 마커 측정값을 쓴다. 이것을 이미지로 바꿨다.

- **추정기** `image_estimator.DroneImageEstimator`: 정책과 같은 손목 RGB-D (4, 96, 128) + 픽셀 좌표 2채널(CoordConv) → CNN 5층 → MLP
  → 잡는 점 위치(카메라 광학 좌표, 3), 표준편차(3), 화면 안 확률(1). 파라미터 356만 개.
- **데이터** (`eval_policy.py --collect_images`): `is3` + PPO 399가 잡는 동안 3 step마다. 학습 8.6만 장(사인 big ×2, mid, small, Pohang ×3 train),
  검증 1.7만 장(사인 big, Pohang ×1 test, 다른 seed). 라벨 = 정답 잡는 점(손목 카메라 FK 자세 기준).
- **학습** (`scripts/train_drone_image_estimator.py`, 12 epoch, 약 2분): 가우시안 NLL + 화면 안 BCE. `is3`의 카메라 잡음(`augment_rgbd`)을
  배치마다 무작위 세기로, 배치의 30 %는 잡음 없이(v1은 잡음 없는 이미지가 거의 없어 깨끗한 이미지에서 오히려 오차가 컸음: 15~30 cm 7.7 → 2.6 mm).
- **정확도** (검증, 접근 중, 오차 중앙값 / 90 %, mm):

  | 거리 | 잡음 없음 | 잡음 0.5 | 잡음 1.0 |
  |---|---|---|---|
  | 30 cm 밖 | – | 9.5 / 35.4 | 12.2 / 40.5 |
  | 15~30 cm | 2.6 / 7.8 | 3.2 / 9.3 | 4.4 / 13.9 |
  | 5~15 cm | 1.3 / 4.0 | 1.5 / 4.5 | 2.0 / 6.6 |
  | 5 cm 안 | 0.7 / 2.0 | 0.8 / 2.2 | 0.9 / 2.6 |

  화면 안 판정 정확도 98 %. 5 cm 안은 depth가 없지만(최소 0.14 m) RGB만으로 1 mm 안팎.
- **사용**: `env.observations.student.drone_pose.params.source=image`, `model_path=<추정기>.pt`. 추정값을 카메라 자세(팔 FK)로 base 좌표로 바꾸고
  한 정책 step 늦게(카메라 지연) 쓴다. 화면 안 확률 > 0.5이고 표준편차 < 3 cm면 새 측정으로 보고, 같은 속도 필터·거리·오래된 측정 규칙에 넣는다.

**결과** (`is3` + PPO 399, 다시 학습 없음, 성공률 %, 평가 seed 2개 × 256회):

| 감속 입력 | small | mid | big | Pohang ×1 | Pohang ×3 |
|---|---|---|---|---|---|
| 마커 (기본: 마커 공백 있음) | 93.9 | 88.7 | 68.2 | 93.9 | 89.3 |
| 마커 (공백 없음) | 95.7 | 93.4 | **81.4** | 96.9 | **92.8** |
| **이미지 추정** | **97.9** | **95.1** | 79.7 | **97.1** | 89.5 |

- 현실 조건(마커 공백 있음)보다 small +4.0, mid +6.4, **big +11.5**, Pohang ×1 +3.2 %p. 마커가 끊기지 않는 경우와도 비슷하다(±3 %p).
- 속도 추정 오차(big, 중앙값): 이미지 38 mm/s, 마커 약 50 mm/s. 이미지 측정이 마커보다 덜 흔들리고 공백이 거의 없다(접근 중 새 측정 95 %).
- 한계: 추정기는 시뮬레이션 이미지와 `is3`가 가는 궤적으로만 학습했다. 이미지 쪽에는 마커 같은 긴 공백 모델이 없다.
  실물 D435i 영상(장면 ①~⑦)으로 오차와 놓치는 빈도를 확인해야 한다.

### 23.3 정리와 다음
- 칼만: 원인(TF32) 확인, 고침. **지금 학생(B4, B4 + PPO)에 평가 때 칼만을 켜는 것만으로 10개 조건 모두** 오른다(최대 +7.4 %p).
  다시 학습할 필요 없음. 기본값을 칼만으로 바꿀지는 결정 필요(지금은 EMA 유지).
- 이미지 감속: 이미지 학생이 **마커 없이** 잡는 점 근처 감속을 할 수 있다. 마커 공백이 있는 조건보다 big +11.5 %p.
- 다음 후보
  1. 이미지 감속 + 칼만, 이미지 감속을 켠 채 `is3` PPO 2단계(감속 입력이 바뀐 상태에 정책을 맞춤).
  2. 추정기 데이터를 다른 정책·잡음 수준으로 늘리고, 실물 영상으로 검증.
  3. 칼만을 Stewart 학생의 기본값으로 바꾸기(이후 평가·녹화 모두 칼만).

run·파일
- `logs/rsl_rl/drone_grasp_ur5_student/`: `*_kfrepro_ema`, `*_kfrepro_kalman`(재현, 300 it), `*_b4kf_kalmanfix`(1500 it), 프로브 `*_swap_*`, `*_dbg*`, `*_fix_*`(12 it)
- 추정기 `outputs/drone_image/est_v2.pt`, 데이터 `outputs/drone_image/{train,val}/seed*.npz`(git 밖, 약 1.7 GB, 아래 명령으로 다시 만듦)

명령(레포 폴더에서):
```bash
# 속도 필터 비교 (같은 측정값에 EMA·칼만), 학습과 같은 리셋으로 여러 에피소드: --train_env --steps 600
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py \
  --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student --checkpoint <B4 run>/model_1499.pt --num_envs 256 \
  --hover mid --base_preset mid --student_history 10 --velocity_diag \
  env.observations.student.drone_pose.params.velocity_filter=kalman
# 이미지 추정기: 데이터 → 학습
IS3=logs/rsl_rl/drone_grasp_ur5_image_student/2026-12-02_23-17-16_is3ppo_s42/model_399.pt
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py --task DroneGraspRl-Grasp-UR5-Stewart-ImageStudent \
  --agent rsl_rl_student_ppo_cfg_entry_point --checkpoint $IS3 --num_envs 256 --seed 1 --hover mid --base_preset big \
  env.observations.student_proprio.history_length=10 --collect_images outputs/drone_image/train
uv run --extra isaacsim python scripts/train_drone_image_estimator.py --data outputs/drone_image/train/*.npz \
  --val outputs/drone_image/val/*.npz --out outputs/drone_image/est_v2.pt
# 이미지 감속으로 평가
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/eval_policy.py --task DroneGraspRl-Grasp-UR5-Stewart-ImageStudent \
  --agent rsl_rl_student_ppo_cfg_entry_point --checkpoint $IS3 --num_envs 256 --seed 0 --hover mid --base_preset big \
  env.observations.student_proprio.history_length=10 env.observations.student.drone_pose.params.source=image \
  env.observations.student.drone_pose.params.model_path=$PWD/outputs/drone_image/est_v2.pt
```
