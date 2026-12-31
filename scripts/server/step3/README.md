# Step 3 재현 스크립트 (평가 판정 변경 뒤의 논문 평가)

v2 Step 3의 평가를 다시 돌리는 스크립트다. 이 단계의 이름은 "PPO 미세조정 + 평가"지만 PPO 미세조정은 채택하지 않았다(v2_plan.md). 여기 있는 것은 그 뒤에 한 일이다.

- 평가 판정에서 멈춤 조건을 뺐다(`env.terminations.grasp_success.params.stall_speed=1000.0`, 사용자 결정 2026-12-30). 학습은 0.05 그대로다.
- 그 판정으로 비교군을 같은 예산(기본값 + 무작위 40개)으로 다시 조정했다.
- 논문 표와 그림의 모든 학습 줄을 다시 평가했다.
- MuJoCo(Newton) 확인과 논문 검토(12/31) 후속 평가를 했다.

공통 설정은 평가 seed 2, joint limit 1.5 rad/s · 9 rad/s², L2 IMU heave·yaw(`l2_imu=true`), 혼합 입력이다. 칸당 episode는 teacher와 비교군 256, student 128이다.

## 준비

1. **학습된 run.** 서버의 `scripts/server/train.sh`(또는 `queue.sh`)로 학습한 run 이름을 그대로 쓴다. `scripts/server/eval.sh <run>`이 `logs/rsl_rl/*/<날짜>_<run>/`의 마지막 `model_*.pt`를 찾는다.
2. **서버 환경.** 서버 스크립트는 `source scripts/server/env.sh 1`로 GPU 1을 고른다. 다른 GPU를 쓰면 이 숫자를 바꾼다. Isaac 명령에는 `OMNI_KIT_ACCEPT_EULA=YES`와 `OPENBLAS_NUM_THREADS=1`이 필요하다(스크립트 안에서 설정함).
3. **비교군 매개변수.**
   - 비교군 평가는 `outputs/tune_baselines/<controller>_stab-yaw_a9_imu_hold/best.json`(이상적 시야)과 `..._imu_rv_hold/best.json`(현실적 시야)을 읽는다.
   - 둘 다 `desk_tune_hold_*.sh`가 만든다. 서버에서 돌리려면 이 폴더를 서버의 같은 경로로 복사한다.
4. **데스크탑 체크포인트.**
   - `desk_newton_batch*.sh`는 `$STEP3_WORK/ckpt/<run>/model_*.pt`(기본 `outputs/step3/ckpt/`)와 `logs/rsl_rl/server_copies/<run>/`에서 체크포인트를 읽는다.
   - 서버 run의 체크포인트를 이 자리에 복사해 둔다.

## 실행

서버(긴 작업은 백그라운드로, 로그는 `outputs/server_runs/evals/`):

```bash
cd <repo>
mkdir -p outputs/server_runs/evals
setsid nohup bash scripts/server/step3/eval_hold.sh > outputs/server_runs/evals/eval_hold.log 2>&1 &
```

- 뒤 스크립트 일부는 앞 스크립트 로그의 `DONE eval_holdN` 줄을 기다렸다가 시작한다(eval_hold4·5 → 3, eval_hold7 → 6, eval_hold9 → 8, eval_hold10 → 9, eval_hold12 → 10, eval_hold13 → 12, eval_hold14 → 13).
- eval_hold16은 기다리지 않는다. 부분 이름(`ideal`, `rv`)을 인자로 주고, 로그는 `eval_hold16_<부분>.log`로 둔다.
- 그래서 로그 이름을 위와 같이 `outputs/server_runs/evals/<스크립트 이름>.log`로 둔다.
- eval_hold2·8·11은 학습이 끝나기를 기다린다. 기준은 `outputs/server_runs/<run>.pid`의 프로세스 그룹이다.

데스크탑:

```bash
cd <repo>
mkdir -p outputs/step3
bash scripts/server/step3/desk_tune_hold_ideal.sh > outputs/step3/desk_tune_hold_ideal.log 2>&1
bash scripts/server/step3/desk_tune_hold_rv.sh > outputs/step3/desk_tune_hold_rv.log 2>&1   # desk_newton_batch4가 이 로그의 ALL DONE을 기다린다
bash scripts/server/step3/desk_newton_batch4.sh
```

## 스크립트와 논문의 대응

| 스크립트 | 어디서 | 하는 일 | 논문 |
|---|---|---|---|
| `desk_tune_hold_ideal.sh` | 데스크탑 | 비교군 셋(PID, (3), (3⁺)) 재조정(이상적 시야), 확인 평가 | 표 IV 비교군 줄, 부록 A 표 E 행 |
| `desk_tune_hold_rv.sh` | 데스크탑 | 같은 재조정(현실적 시야) | 표 VIII 비교군 줄, 부록 A 표 RV-E 행 |
| `eval_hold.sh` | 서버 | 표 IV·VIII의 학습 줄(teacher, (3R), (S), student) | 표 IV, 표 VIII |
| `bl_hold.sh` | 서버 | 비교군 narrowband·끊김·배 기록·L1·L2, 예측 오차 sweep | 표 IV, 그림 4 |
| `eval_hold2.sh` | 서버 | 7-R (ii), (3R)-RV(현실적 시야) | 표 VIII |
| `eval_hold3.sh` | 서버 | teacher 학습 seed 2·3, (3R) 시작점(0 잔차) | 표 IV 세 seed 줄, Training seeds 문단 |
| `eval_hold4.sh` | 서버 | 예측 오차·마커 지연·드리프트 sweep, student 구조 비교, teacher 변형 | 그림 4, V-C, V-D, 표 V |
| `eval_hold5.sh` | 서버 | 현실적 시야 진단(이상적 시야 평가, 이미지 지움, 시야 요소 끄기) | V-F |
| `eval_hold6.sh` | 서버 | 마커 끊김·이미지 증강·흐림·배 기록 probe | V-E(이미지를 읽는가), 표 VI |
| `eval_hold7.sh` | 서버 | 마커 없는 후보 1의 probe | V-D, V-F |
| `eval_hold8.sh` | 서버 | (ii) ablation student 8+M(이미지 없음)·6(고정 query) | 표 VI |
| `eval_hold9.sh` | 서버 | 예측 끔(`--sweep pred_hold`, 배율 0과 1), 검토 B2 | V-C |
| `eval_hold10.sh` | 서버 | 15 cm 안 마커 제거(B4), 후보 1의 흐림·처음 보는 배경(B5), 표 VIII 빈 열과 9·7-R 배 기록(B6) | V-E, V-F, 표 IV, 표 VIII |
| `eval_hold11.sh` | 서버 | 정답 미래를 베이스만·드론만으로 나눈 이어 학습 평가, 검토 C2 | V-C(What the future is worth) |
| `eval_hold12.sh` | 서버 | 예측 회전 편향(`--sweep pred_rbias`, 붙잡기를 켠 방법에도 e(τ)에 들어감), memory probe(q^D·q^S 0·섞기·평균, 검토 B7), 작은 1.5 Hz 칸 예측 sweep(검토 B8) | V-C, V-D, 그림 4 |
| `eval_hold13.sh` | 서버 | (ii) ablation 8+M·6의 narrowband·끊김(현실적 시야) | 표 VI |
| `eval_hold14.sh` | 서버 | B2(예측 끔)를 작은 1.5 Hz·큰 0.5 Hz 칸에서: Ours, Ours (ii), (3⁺) | 예측 의존 절 |
| `eval_hold15.sh` | 서버 | GRU 상태 probe(`--gru_probe` none/zero/shuffle) 격자: Ours, Ours (ii). 대기열과 나란히 | ablation 절 |
| `eval_hold16.sh ideal` / `eval_hold16.sh rv` | 서버 | 검토 B10: 시스템 표·L1/L2 표(ideal, 56회)와 현실적 시야 표(rv, 40회)의 모든 행을 처음 쓰는 평가 seed 3로 다시. 두 부분은 GPU 1에서 나란히 돌릴 수 있음(같은 run 이름 없음). 이름 끝 `_s3` | 새 seed 확인 문장 |
| `desk_newton_batch1–3.sh` | 데스크탑 | PhysX 대 MuJoCo(Newton, 64 substep) 짝 평가, 학습 판정(멈춤 조건 있음) | V-H(옛 판정 숫자) |
| `desk_newton_batch4.sh` | 데스크탑 | 같은 짝 평가, 평가 판정, 재조정한 비교군 | V-H |
| `desk_newton_batch5.sh` | 데스크탑 | teacher를 MuJoCo 4–128 substep으로 | V-H(substep 결과) |
| `desk_newton_batch6.sh` | 데스크탑 | (3R)-RV 짝 평가, 붙잡기를 켠 MPC 예측 sweep, 정답 미래 이어 학습 L1·L2 | V-H, V-C |

## 주의할 점

- `eval_hold10.sh`의 비교군 줄은 현실적 시야 매개변수(`*_rv_hold/best.json`)를 읽는다. 서버에 이 파일이 있어야 한다.
- 같은 seed 번호라도 방법과 sweep 수준마다 뽑히는 무작위 값이 다르다(env 번호와 전체 env 수에 따름). 그래서 결과는 짝지어지지 않은 독립 표본이고, 같은 방법을 다시 돌리면 같은 값이 나온다.
- 마커 지연 sweep의 수준은 더하는 값이 아니라 총 지연이다(`eval_v2.py`가 episode마다 뽑은 지연을 덮어쓴다).
- MuJoCo 판정 추적(손가락 각도·접촉 시간 기록)에 쓴 것은 `eval_v2.py`에 기록 줄을 넣은 임시 복사본이었다. 표 숫자를 만들지 않아서 여기 넣지 않았다.
