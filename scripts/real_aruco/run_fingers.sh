#!/usr/bin/env bash
# Finger occlusion with the real wrist assembly (D456 on its mount with the RH-P12): first the fingers alone (no
# drone, three openings: compare with the simulated finger mask), then the grasp approach on the drone (TCP to the
# waist middle x opening; the grasp point, the waist middle, is about 2.7 cm beyond the sticker on the underside,
# so --tcp-cm = pad-to-sticker + 2.7 rounded). Openings: rh_r1_joint 0 / 0.3 / 0.6 rad = raw goal position 0 / 300 / 610 (closed 1150 =
# 1.1351 rad) = finger pad gap about 109 / 87 / 59 mm (URDF); 59 mm is the SPRY+ waist (58 mm), where the fingers
# touch it, so the real grasp never closes further with the drone in hand.
#   bash scripts/real_aruco/run_fingers.sh
cd "$(dirname "$0")/../.." || exit 1
R=(uv run --no-project --with pyrealsense2 --with numpy --with opencv-python python scripts/measure_aruco_real.py)
shots=(
  "0|109mm|nodrone|드론 없이, 그리퍼 완전 열림 (raw 0, 손가락 패드 사이 약 109 mm)"
  "0|87mm|nodrone|드론 없이, 조금 닫힘 (raw 300, 약 87 mm)"
  "0|59mm|nodrone|드론 없이, 허리 폭만큼 닫힘 (raw 610, 약 59 mm)"
  "30|109mm|drone|드론 있음, 완전 열림, 손가락 패드 가운데에서 스티커까지 약 27 cm"
  "20|109mm|drone|완전 열림, 패드에서 스티커까지 약 17 cm"
  "15|109mm|drone|완전 열림, 패드에서 스티커까지 약 12 cm"
  "10|109mm|drone|완전 열림, 패드에서 스티커까지 약 7 cm"
  "5|109mm|drone|완전 열림, 패드에서 스티커까지 약 2 cm"
  "3|109mm|drone|완전 열림, 패드가 스티커 높이 (손가락 끝이 허리 밑면 양옆)"
  "1|109mm|drone|완전 열림, 패드가 스티커보다 약 2 cm 더 들어감 (손가락이 허리 양옆)"
  "1|87mm|drone|같은 위치, 조금 닫힘 (raw 300, 약 87 mm)"
  "0|59mm|drone|패드가 허리 높이 가운데 (스티커보다 약 3 cm 더 들어감), 허리에 닿게 닫힘 (raw 610, 약 59 mm)"
)
for s in "${shots[@]}"; do
  IFS="|" read -r t o lab msg <<< "$s"
  while true; do
    read -r -p ">>> ${msg}. 준비되면 엔터 (s = 건너뛰기): " m
    [ "$m" = s ] && break
    echo "    카메라 켜는 중... 미리보기를 확인하고, 창 클릭 -> 스페이스"
    "${R[@]}" --part fingers --tcp-cm "$t" --opening "$o" --label "$lab" --preview && break
    echo "    !! 실패했습니다. 엔터를 누르면 다시 시도합니다."
  done
done
echo "=== 손가락 세트 끝 ==="
