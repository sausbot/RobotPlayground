#!/usr/bin/env bash
# Fetch the robot models and pretrained policies RobotPlayground uses, at pinned commits.
# Sparse checkouts keep the download small. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/../third_party" 2>/dev/null || { mkdir -p "$(dirname "$0")/../third_party"; cd "$(dirname "$0")/../third_party"; }

fetch() {  # fetch <dir> <url> <commit> [sparse paths...]
  local dir=$1 url=$2 commit=$3; shift 3
  if [ ! -d "$dir/.git" ]; then
    git clone -q --filter=blob:none --no-checkout "$url" "$dir"
  fi
  if [ $# -gt 0 ]; then
    git -C "$dir" sparse-checkout set --no-cone "$@"
  fi
  git -C "$dir" fetch -q --depth 1 origin "$commit"
  git -C "$dir" checkout -q "$commit"
  echo "ok  $dir @ ${commit:0:10}"
}

# G1 humanoid model + pretrained walking policy
fetch unitree_rl_gym https://github.com/unitreerobotics/unitree_rl_gym \
  276801e46c5d433564f24658bac64f254b7d2d4b \
  /deploy/ /resources/robots/g1_description/

# Go1 quadruped model + pretrained joystick policy (ONNX)
fetch mujoco_playground https://github.com/google-deepmind/mujoco_playground \
  ed49b250021e827ef1bb296e66df6b1e80b2794f \
  /rss2025/mujoco_playground/experimental/sim2sim/ /rss2025/mujoco_playground/_src/locomotion/go1/

# Go1 meshes, UR5e arm, Skydio X2 drone
fetch mujoco_menagerie https://github.com/google-deepmind/mujoco_menagerie \
  c78175e250ba36b0c131b8886bdce64eb77bb22a \
  /unitree_go1/ /universal_robots_ur5e/ /skydio_x2/
