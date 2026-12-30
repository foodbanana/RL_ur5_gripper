#!/usr/bin/env bash
# Extra real conditions the simulation does not model: motion blur (the camera moved by hand during the shot) and
# backlight (a bright light or window behind the drone, as the sky behind a drone seen from below).
#   bash scripts/real_aruco/run_extra.sh
cd "$(dirname "$0")/../.." || exit 1
R=(uv run --no-project --with pyrealsense2 --with numpy --with opencv-python python scripts/measure_aruco_real.py)
cases=(
  "motion|hand-slow-25cm|드론 정면 약 25 cm. 찍는 4초 동안 카메라를 옆으로 천천히 (1초에 10 cm쯤) 왔다 갔다"
  "motion|hand-mid-25cm|같은 거리. 1초에 30 cm쯤 (보통 손 흔드는 속도) 왔다 갔다"
  "motion|hand-fast-25cm|같은 거리. 1초에 50 cm 이상 빠르게 왔다 갔다"
  "range|backlit|드론 정면 약 30 cm, 드론 뒤에 밝은 창문이나 조명이 보이게 (역광)"
  "range|backlit|드론 정면 약 60 cm, 역광 그대로"
)
dists=(25 25 25 30 60)
for i in "${!cases[@]}"; do
  IFS="|" read -r part label msg <<< "${cases[$i]}"
  while true; do
    read -r -p ">>> ${label}: ${msg}. 준비되면 엔터 (s = 건너뛰기): " m
    [ "$m" = s ] && break
    echo "    카메라 켜는 중... 미리보기에서 스티커를 맞추고, 창 클릭 -> 스페이스"
    if [ "$part" = motion ]; then
      "${R[@]}" --part motion --label "$label" --preview && break
    else
      "${R[@]}" --part range --dist-cm "${dists[$i]}" --angle-deg 0 --label "$label" --preview && break
    fi
    echo "    !! 실패했습니다. 엔터를 누르면 다시 시도합니다."
  done
done
echo "=== 추가 세트 끝 ==="
