#!/bin/bash
# Go2 ROS 场景一键启动（2026-10-09 验证过的 bridge 环境配方）
#
# 为什么需要这些环境变量：isaacsim.ros2.bridge 的 jazzy 后端按裸名 dlopen
# libisaacsim.ros2.bridge.jazzy.so，需要把它自己的 bin/ 和 jazzy/lib（自带全套
# ROS 库）放进 LD_LIBRARY_PATH；ISAACSIM_ROOT_PATH=/isaac-sim 会让 ext 搜索
# 选中 /isaac-sim 的另一份 bridge（那份在本机加载必失败），故 unset。
# 控制器（系统 python + 系统 ROS）不受影响，DDS 两端同为 fastrtps 可互通。
#
# 用法: ./run_bridge_scene.sh [--seconds 60] [--gui] [其他 runner 参数]
set -e
B=/workspace/isaaclab/_isaac_sim/exts/isaacsim.ros2.bridge
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$B/bin:$B/jazzy/lib"
cd "$(dirname "$0")"
exec env -u ISAACSIM_ROOT_PATH /workspace/isaaclab/_isaac_sim/python.sh \
    run_go2_scene.py "$@"
