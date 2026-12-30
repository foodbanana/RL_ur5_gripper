#!/usr/bin/env bash
# D456 range shots of the drone sticker, one set at a time (straight / front / side).
#   bash scripts/real_aruco/run_range.sh straight            # 13 distances
#   bash scripts/real_aruco/run_range.sh front 20 30 40      # only these distances
#   bash scripts/real_aruco/run_range.sh edge 20 40 60       # sticker facing the camera near an image corner
# Each shot: type the tape distance (or Enter = the planned one, s = skip), wait for the preview window,
# center the sticker on the cross, click the window, press space.
cd "$(dirname "$0")/../.." || exit 1
v=${1:?"set: straight / front / side / edge"}
shift
ds=${*:-3 5 7 10 15 20 25 30 40 50 60 70 80}
a=45
{ [ "$v" = straight ] || [ "$v" = edge ]; } && a=0
R=(uv run --no-project --with pyrealsense2 --with numpy --with opencv-python python scripts/measure_aruco_real.py)
read -r -p "=== ${v} 세트: 드론을 ${v} 자세로 놓고 엔터 === " _
for d in $ds; do
  while true; do
    read -r -p ">>> ${v} ${d} cm. 실제 거리 cm 입력 후 엔터 (그냥 엔터 = ${d}, s = 건너뛰기): " m
    [ "$m" = s ] && break
    echo "    카메라 켜는 중... 3~5초 뒤 미리보기 창이 뜹니다 (창 클릭 -> 스페이스 = 찍기)"
    if "${R[@]}" --part range --dist-cm "${m:-$d}" --angle-deg "$a" --label "drone-$v" --preview; then
      break
    fi
    echo "    !! 실패했습니다. 위 오류를 확인하세요. 엔터를 누르면 다시 시도합니다."
  done
done
echo "=== ${v} 세트 끝 ==="
