#!/usr/bin/env bash
# Record ONE episode in a visual environment.
#   bash run_gazebo_video.sh <env: train_vis|corridor> <label> <checkpoint> <seed> <outdir> [slot]
# Same chain as run_gazebo_episode.sh (unmodified navigation_node.py + bridge) plus a virtual display,
# a Gazebo camera and an mp4 recorder.  Rendering is software (llvmpipe), so it is slow but sim-time based.
set -u
ENVN="$1"; LABEL="$2"; CKPT="$3"; SEED="$4"; OUT="$5"; SLOT="${6:-0}"
ROOT=/home/linux/Documents/NavRL
HERE="$ROOT/experiments/reward_ablation_dynstop/gazebo"
WS=$HOME/navrl_ros2_ws
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
TAG="${ENVN}_${LABEL}_${SEED}"
mkdir -p "$OUT/logs" "$OUT/worlds/$TAG"
RES="$OUT/result_${TAG}.json"
VIDEO="$OUT/${TAG}.mp4"
STOP="$OUT/.stop_${TAG}"
rm -f "$STOP"
[[ -f "$RES" && -f "$VIDEO" ]] && { echo "skip $TAG"; exit 0; }
rm -f "$RES" "$VIDEO"

set +u
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
export ISAACSIM_PATH="$ISAAC" CARB_APP_PATH="$ISAAC/kit" PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source "$ISAAC/setup_conda_env.sh"
source /usr/share/gazebo/setup.sh 2>/dev/null || true
export GAZEBO_PLUGIN_PATH="$WS/install/navrl_gz_plugins/lib:${GAZEBO_PLUGIN_PATH:-}"
set -u
export ROS_DOMAIN_ID=$((60 + SLOT))
export GAZEBO_MASTER_URI=http://127.0.0.1:$((11445 + SLOT))
export GAZEBO_MODEL_DATABASE_URI="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 ROS_LOCALHOST_ONLY=1
export LIBGL_ALWAYS_SOFTWARE=1 DISPLAY=:$((90 + SLOT))

"$PYTHON" "$HERE/gen_world.py" --env "$ENVN" --seed "$SEED" --out "$OUT/worlds/$TAG" > "$OUT/logs/gen_${TAG}.log" 2>&1 || exit 2
WORLD="$OUT/worlds/$TAG/scene_${SEED}.world"; SCENE="$OUT/worlds/$TAG/scene_${SEED}.json"

RUNDIR="$OUT/run_${TAG}"
rm -rf "$RUNDIR"; mkdir -p "$RUNDIR"
cp -r "$ROOT/ros2/navigation_runner/scripts/." "$RUNDIR/"
cp "$CKPT" "$RUNDIR/ckpts/policy.pt"
sed -i 's/device: "cuda:0"/device: "cpu"/' "$RUNDIR/cfg/train.yaml" "$RUNDIR/cfg/sim.yaml"
# 3-D terrain: let the policy's vertical velocity act (the repo node flies at a fixed height unless this flag is set)
[[ "${HEIGHT_CONTROL:-0}" == 1 ]] && sed -i 's/self.height_control = False/self.height_control = True/' "$RUNDIR/navigation.py"

setsid Xvfb "$DISPLAY" -screen 0 1920x1080x24 > "$OUT/logs/xvfb_${TAG}.log" 2>&1 &
XV=$!
sleep 2
setsid gzserver --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$WORLD" \
  > "$OUT/logs/gz_${TAG}.log" 2>&1 &
GZ=$!
sleep 12
setsid "$PYTHON" "$HERE/gazebo_recorder.py" --out "$VIDEO" --stop-file "$STOP" \
  > "$OUT/logs/rec_${TAG}.log" 2>&1 &
RC=$!
setsid "$PYTHON" "$HERE/gazebo_bridge.py" --scene "$SCENE" --result "$RES" \
  --ros-args -p use_sim_time:=true > "$OUT/logs/bridge_${TAG}.log" 2>&1 &
BR=$!
sleep 2
( cd "$RUNDIR" && exec setsid "$PYTHON" navigation_node.py --ros-args -p use_sim_time:=true \
    -p odom_topic:=/drone/odom -p cmd_topic:=/drone/cmd_vel -p checkpoint_file:=policy.pt -p vel_limit:=${VEL_LIMIT:-1.0} \
    -p episode_tag:=${TAG}_END ) > "$OUT/logs/nav_${TAG}.log" 2>&1 &
NAV=$!

for _ in $(seq 1 "${WALL_LIMIT:-1500}"); do
  [[ -f "$RES" ]] && break
  kill -0 $BR 2>/dev/null || break
  sleep 1
done
sleep 4                                   # keep recording a few seconds after the verdict
touch "$STOP"; sleep 6                    # let the recorder close the mp4
for p in $NAV $BR $RC $GZ $XV; do kill -- -"$p" 2>/dev/null; kill "$p" 2>/dev/null; done
sleep 1
for p in $NAV $BR $RC $GZ $XV; do kill -9 -- -"$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; done
PAT="worlds/${TAG}/scene_${SEED}\.(world|json)|episode_tag:=${TAG}_END"
LEFT=$(pgrep -f "$PAT" | wc -l)
if [[ "$LEFT" -gt 0 ]]; then pkill -9 -f "$PAT"; echo "WARN leftover processes killed: $LEFT ($TAG)"; fi
rm -rf "$RUNDIR" "$STOP"
if [[ -f "$RES" ]]; then echo "OK $TAG $(cut -c1-140 "$RES") video=$(ls -la "$VIDEO" 2>/dev/null | awk '{print $5}')"; else echo "NORESULT $TAG"; fi
