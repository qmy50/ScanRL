#!/bin/bash
# Go2 代码建环境版一键启动（环境配方同 run_bridge_scene.sh，2026-10-09 验证）
#
# 为什么需要这些环境变量：isaacsim.ros2.bridge 的 jazzy 后端按裸名 dlopen
# libisaacsim.ros2.bridge.jazzy.so，需要把它自己的 bin/ 和 jazzy/lib（自带全套
# ROS 库）放进 LD_LIBRARY_PATH；ISAACSIM_ROOT_PATH=/isaac-sim 会让 ext 搜索
# 选中 /isaac-sim 的另一份 bridge（那份在本机加载必失败），故 unset。
# 控制器（系统 python + 系统 ROS）不受影响，DDS 两端同为 fastrtps 可互通。
#
# 用法: ./run_lab_env.sh [--seconds 600] [--gui] [--render_every 4]
set -e
B=/workspace/isaaclab/_isaac_sim/exts/isaacsim.ros2.bridge
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# 与控制器配方对称的 DDS profile（强制 UDP、关 SHM）；不给绝对路径时若从
# deploy 目录启动，$PWD 下无此文件会报 XMLPARSER realpath failed
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/IsaacSim-ros_workspaces/jazzy_ws/fastdds.xml
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$B/bin:$B/jazzy/lib"
cd "$(dirname "$0")"
exec env -u ISAACSIM_ROOT_PATH /workspace/isaaclab/_isaac_sim/python.sh \
    go2_lab_env.py "$@"
