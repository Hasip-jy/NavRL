#!/usr/bin/env bash
# Run ONE Gazebo episode: bash run_gazebo_episode.sh <label> <checkpoint> <seed> <outdir> [slot]
# Each slot has its own Gazebo master port and ROS domain, so several episodes can run in parallel.
# Every child process is started in its own session (setsid) and the whole group is killed at the end;
# otherwise a surviving navigation node from episode N would keep driving the drone of episode N+1.
set -u
LABEL="$1"; CKPT="$2"; SEED="$3"; OUT="$4"; SLOT="${5:-0}"
ROOT=/home/linux/Documents/NavRL
HERE="$ROOT/experiments/reward_ablation_dynstop/gazebo"
WS=$HOME/navrl_ros2_ws
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
mkdir -p "$OUT/logs" "$OUT/worlds/$LABEL"
RES="$OUT/result_${LABEL}_${SEED}.json"
[[ -f "$RES" ]] && { echo "skip $LABEL $SEED"; exit 0; }

set +u
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
export ISAACSIM_PATH="$ISAAC" CARB_APP_PATH="$ISAAC/kit" PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source "$ISAAC/setup_conda_env.sh"
source /usr/share/gazebo/setup.sh 2>/dev/null || true
export GAZEBO_PLUGIN_PATH="$WS/install/navrl_gz_plugins/lib:${GAZEBO_PLUGIN_PATH:-}"
set -u
export ROS_DOMAIN_ID=$((40 + SLOT))
export GAZEBO_MASTER_URI=http://127.0.0.1:$((11345 + SLOT))
export GAZEBO_MODEL_DATABASE_URI=""          # never try to download models
export CUDA_VISIBLE_DEVICES=""               # policy inference on CPU, GPU stays free
export OMP_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1

"$PYTHON" "$HERE/gen_world.py" --env "${GEN_ENV:-mixed}" ${GEN_ARGS:-} --seed "$SEED" --out "$OUT/worlds/$LABEL" > "$OUT/logs/gen_${LABEL}_${SEED}.log" 2>&1 || exit 2
WORLD="$OUT/worlds/$LABEL/scene_${SEED}.world"; SCENE="$OUT/worlds/$LABEL/scene_${SEED}.json"

# the navigation node loads its checkpoint from <scripts>/ckpts/<file>; use a private copy of the scripts
RUNDIR="$OUT/run_${LABEL}_${SEED}"
rm -rf "$RUNDIR"; mkdir -p "$RUNDIR"
cp -r "$ROOT/ros2/navigation_runner/scripts/." "$RUNDIR/"
cp "$CKPT" "$RUNDIR/ckpts/policy.pt"
# private copy only: run the policy on CPU (the repo's cfg says cuda:0)
sed -i 's/device: "cuda:0"/device: "cpu"/' "$RUNDIR/cfg/train.yaml" "$RUNDIR/cfg/sim.yaml"
# 3-D terrain: let the policy's vertical velocity act (the repo node flies at a fixed height unless this flag is set)
[[ "${HEIGHT_CONTROL:-0}" == 1 ]] && sed -i 's/self.height_control = False/self.height_control = True/' "$RUNDIR/navigation.py"

setsid gzserver --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$WORLD" \
  > "$OUT/logs/gz_${LABEL}_${SEED}.log" 2>&1 &
GZ=$!
sleep 6

setsid "$PYTHON" "$HERE/gazebo_bridge.py" --scene "$SCENE" --result "$RES" --timeout "${EPISODE_TIMEOUT:-60}" \
  --ros-args -p use_sim_time:=true > "$OUT/logs/bridge_${LABEL}_${SEED}.log" 2>&1 &
BR=$!
sleep 2

( cd "$RUNDIR" && exec setsid "$PYTHON" navigation_node.py --ros-args -p use_sim_time:=true \
    -p odom_topic:=/drone/odom -p cmd_topic:=/drone/cmd_vel -p checkpoint_file:=policy.pt -p vel_limit:=${VEL_LIMIT:-1.0} -p episode_tag:=${LABEL}_${SEED}_END ) \
  > "$OUT/logs/nav_${LABEL}_${SEED}.log" 2>&1 &
NAV=$!

# wait for the bridge to finish the episode (bounded by a wall-clock safety limit)
for _ in $(seq 1 "${WALL_LIMIT:-240}"); do
  [[ -f "$RES" ]] && break
  kill -0 $BR 2>/dev/null || break
  sleep 1
done
sleep 1
for p in $NAV $BR $GZ; do kill -- -"$p" 2>/dev/null; kill "$p" 2>/dev/null; done
sleep 1
for p in $NAV $BR $GZ; do kill -9 -- -"$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; done
# nothing of this episode may survive (matched on this label+seed only, never on another slot's episode)
PAT="worlds/${LABEL}/scene_${SEED}\.(world|json)|episode_tag:=${LABEL}_${SEED}_END"
LEFT=$(pgrep -f "$PAT" | wc -l)
if [[ "$LEFT" -gt 0 ]]; then pkill -9 -f "$PAT"; echo "WARN leftover processes killed: $LEFT ($LABEL $SEED)"; fi
rm -rf "$RUNDIR"
if [[ -f "$RES" ]]; then echo "OK $LABEL $SEED $(cut -c1-120 "$RES")"; else echo "NORESULT $LABEL $SEED"; fi
