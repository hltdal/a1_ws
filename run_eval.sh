#!/usr/bin/env bash

MODE="${1:-stand}"
OUT_DIR="${2:-/home/halit/a1_ws/model_evaluation_reports}"
DURATION="${3:-15.0}"

source /opt/ros/jazzy/setup.bash
source /home/halit/a1_ws/install/setup.bash

PKG_SHARE="/home/halit/a1_ws/install/a1_rl_controller/share/a1_rl_controller"
export GZ_SIM_RESOURCE_PATH="${PKG_SHARE}/models"

cleanup() {
    kill "${POL_PID:-}" "${BR_PID:-}" "${GZ_PID:-}" 2>/dev/null || true
    pkill -9 -f "gz sim" 2>/dev/null || true
    pkill -9 -f "ruby.*gz" 2>/dev/null || true
    pkill -9 -f "parameter_bridge" 2>/dev/null || true
    pkill -9 -f "rl_policy_${MODE}" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# Eski kalan süreçleri temizle
pkill -9 -f "gz sim" 2>/dev/null || true
pkill -9 -f "parameter_bridge" 2>/dev/null || true
sleep 1

echo ">>> [${MODE}] Headless Gazebo başlatılıyor..."
gz sim -s -r "${PKG_SHARE}/worlds/a1_empty.sdf" > "/tmp/gz_${MODE}.log" 2>&1 &
GZ_PID=$!
sleep 3

echo ">>> [${MODE}] ROS-Gazebo bridge başlatılıyor..."
ros2 run ros_gz_bridge parameter_bridge \
    --ros-args -p "config_file:=${PKG_SHARE}/config/bridge_config.yaml" \
    > "/tmp/bridge_${MODE}.log" 2>&1 &
BR_PID=$!
sleep 2

echo ">>> [${MODE}] RL policy düğümü (rl_policy_${MODE}) başlatılıyor..."
ros2 run a1_rl_controller "rl_policy_${MODE}" > "/tmp/pol_${MODE}.log" 2>&1 &
POL_PID=$!
sleep 1

echo ">>> [${MODE}] Otomatik değerlendirme (a1_eval) çalıştırılıyor..."
EXTRA_ARGS=""
if [ "${MODE}" = "walk" ]; then
    EXTRA_ARGS="-p cmd_vx:=0.5"
elif [ "${MODE}" = "omni" ]; then
    EXTRA_ARGS="-p auto_cmd:=true"
fi

# shellcheck disable=SC2086
timeout 75 ros2 run a1_rl_controller a1_eval \
    --ros-args \
    -p "mode:=${MODE}" \
    -p "duration_sec:=${DURATION}" \
    -p "warmup_sec:=3.0" \
    -p "output_dir:=${OUT_DIR}" \
    ${EXTRA_ARGS}
RET=$?

if [ ${RET} -ne 0 ]; then
    echo "!!! [${MODE}] Değerlendirme hata kodu ile bitti: ${RET}"
    echo "--- Policy log (son 20 satır) ---"
    tail -n 20 "/tmp/pol_${MODE}.log" || true
    echo "--- Bridge log (son 15 satır) ---"
    tail -n 15 "/tmp/bridge_${MODE}.log" || true
    echo "--- Gazebo log (son 15 satır) ---"
    tail -n 15 "/tmp/gz_${MODE}.log" || true
fi

exit ${RET}
