#!/usr/bin/env bash
# Partial occlusion of the sticker: checks the finger rule of the realistic view (the marker is lost when any of a
# 3 x 3 grid over the black square plus half the quiet zone is behind a finger). Drone straight at about 20 cm, a
# gripper finger (or a pen for the small case) held 5-10 cm in front of the camera, one covered part per shot.
#   bash scripts/real_aruco/run_occlusion.sh
cd "$(dirname "$0")/../.." || exit 1
R=(uv run --no-project --with pyrealsense2 --with numpy --with opencv-python python scripts/measure_aruco_real.py)
cases=(
  "none|가리지 않음 (기준)"
  "quiet|흰 여백의 바깥쪽만 조금 가림 (검은 네모에서 멀리)"
  "quiet_half|흰 여백을 검은 네모 바로 앞까지 가림 (검은 부분은 안 가림)"
  "border|검은 테두리 한 변의 가운데를 조금 가림 (모서리 말고)"
  "corner|검은 네모의 모서리 하나를 가림"
  "cell|안쪽 칸 하나만 가림 (펜 끝 같은 작은 것으로, 테두리는 안 가림)"
  "half|마커 절반을 가림"
)
read -r -p "=== 가림 세트: 드론을 정면 20 cm 쯤에 놓고 엔터 === " _
for c in "${cases[@]}"; do
  k=${c%%|*}
  msg=${c#*|}
  while true; do
    read -r -p ">>> ${k}: ${msg}. 준비되면 엔터 (s = 건너뛰기): " m
    [ "$m" = s ] && break
    echo "    카메라 켜는 중... 미리보기 보며 가림을 맞추고, 창 클릭 -> 스페이스 (찍는 4초 동안 손 고정)"
    if "${R[@]}" --part range --dist-cm 20 --angle-deg 0 --label "occl-$k" --preview; then
      break
    fi
    echo "    !! 실패했습니다. 엔터를 누르면 다시 시도합니다."
  done
done
echo "=== 가림 세트 끝 ==="
