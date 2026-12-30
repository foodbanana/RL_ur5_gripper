#!/usr/bin/env bash
# Motion blur, paced: the camera slides by hand along a straight edge (table edge or a ruler, no turning) over a
# 20 cm stroke (+-10 cm) in front of the drone at about 25 cm, one stroke per metronome beat. The script measures the
# actual speed from the detected frames (median and p90 in m/s), so the pacing only has to be roughly right.
#   bash scripts/real_aruco/run_motion.sh
cd "$(dirname "$0")/../.." || exit 1
R=(uv run --no-project --with pyrealsense2 --with numpy --with opencv-python python scripts/measure_aruco_real.py)
shots=(
  "slow-0.1mps|30|한 박자에 한 번 (20 cm를 2초에)"
  "mid-0.3mps|90|한 박자에 한 번 (20 cm를 0.67초에)"
  "fast-0.5mps|150|한 박자에 한 번 (20 cm를 0.4초에)"
)
echo "준비: 휴대폰 메트로놈 앱, 책상 모서리나 자 (카메라를 대고 미끄러뜨릴 곧은 면), 좌우 10 cm 끝 표시"
for s in "${shots[@]}"; do
  IFS="|" read -r lab bpm msg <<< "$s"
  while true; do
    read -r -p ">>> ${lab}: 메트로놈 ${bpm} BPM, ${msg}. 준비되면 엔터 (s = 건너뛰기): " m
    [ "$m" = s ] && break
    echo "    미리보기에서 거리가 약 25 cm인지 보고 -> 창 클릭 -> 스페이스와 동시에 박자에 맞춰 움직이기 시작,"
    echo "    결과 줄이 나올 때까지 (약 5초) 계속"
    "${R[@]}" --part motion --label "paced-${lab}-25cm" --preview && break
    echo "    !! 실패했습니다. 엔터를 누르면 다시 시도합니다."
  done
done
echo "=== 움직임 세트 끝 ==="
