#!/bin/bash
# 视觉学生版部署启动：固定训练同款平板、无立柱、64 维 proprio + depth。
# 注意：不要在同一 shell source /opt/ros/jazzy/setup.bash。
# Isaac Sim 使用 kit Python 3.11，系统 ROS Jazzy 的 rclpy 是 Python 3.12；
# 必须让 ROS2 bridge 使用它自带的 Python 3.11 internal rclpy。
set -e
B=/workspace/isaaclab/_isaac_sim/exts/isaacsim.ros2.bridge

# 即使外层 shell 已经 source ROS，也移除会干扰 kit Python 的 ROS Python 路径。
unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH

export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/IsaacSim-ros_workspaces/jazzy_ws/fastdds.xml
# 把 bridge 自带的 bin/jazzy/lib 放在最前面，避免系统 /opt/ros 库抢先。
export LD_LIBRARY_PATH="$B/bin:$B/jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$(dirname "$0")"
exec env -u ISAACSIM_ROOT_PATH /workspace/isaaclab/_isaac_sim/python.sh \
    go2_lab_env_visual.py "$@"
