<div align="center">
  <h1>SCAN-Planner ROS 2</h1>
  <h2>面向路线引导四足长程导航的空间碰撞感知局部规划器</h2>
  <a href="https://arxiv.org/abs/2606.19555"><img alt="论文" src="https://img.shields.io/badge/论文-arXiv-b31b1b?logo=arxiv&logoColor=white"/></a>
  <a href="https://www.bilibili.com/video/BV15a7P6UEXb/"><img alt="视频" src="https://img.shields.io/badge/视频-Bilibili-FB7299?logo=bilibili&logoColor=white"/></a>
  <a href="https://wuyi2121.github.io/SCAN-Planner/"><img alt="项目主页" src="https://img.shields.io/badge/项目主页-Website-4A90E2?logo=googlechrome&logoColor=white"/></a>
</div>

<p align="center">
  <img src="assets/images/abstract_real.jpg" width="100%"/>
</p>

SCAN-Planner 是一款面向四足机器人导航的空间碰撞感知局部规划器。本分支是原生 ROS 2 自移植版本，适配 Ubuntu 22.04、ROS 2 Humble、C++17 和 `colcon` 构建系统。

本仓库是 [wuyi2121/SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 的衍生 ROS 2 移植版。核心算法、项目设计与原始研究工作归功于 Han Zheng、Zhe Chen、Yiwen Fu、Ming Yang 和 Tong Qin；ROS 2 适配由本仓库维护者完成，不代表原作者的官方发布或认可。

## 构建

安装 ROS 2 Humble 及包依赖后，在工作空间根目录下执行构建：

```bash
sudo apt update
rosdep update
rosdep install --from-paths src --ignore-src -r -y
sudo apt install libarmadillo-dev libglew-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev

colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

默认构建 CPU 端本地感知后端，如需构建 OpenGL 后端可执行：

```bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DUSE_GPU=ON
```
仓库不再链接自带的 x86_64 架构 GLFW 动态库，GPU 构建依赖系统安装的 GLFW、GLEW 和 OpenGL 相关包。

## 快速启动

启动自定义确定性仿真器与规划器：

```bash
source install/setup.bash
ros2 launch scan_planner run.launch.py \
  is_real_world:=false navi_mode:=1 sensor_type:=lidar \
  controller_mode:=closed_loop use_gpu:=false
```


```bash
source install/setup.bash
ros2 launch scan_planner run.launch.py \
  is_real_world:=false navi_mode:=1 sensor_type:=lidar \
  controller_mode:=closed_loop use_gpu:=false \
  use_pcd_map:=true pcd_map_file:=/home/xiaoqi_wen/Desktop/scan/SCAN-Planner/map.pcd
```



在另一个终端启动 RViz2：

```bash
source install/setup.bash
ros2 launch scan_planner rviz.launch.py
```

RViz2 配置已适配 ROS 2 Humble：Go2 的 RobotModel 使用现有的 `meshes/base.dae`，Sliding Map Bounds 订阅 `/grid_map/sliding_map_bbox`，Goal 订阅 `/goal_point`。



导航模式说明：
- `navi_mode:=1`：使用 RViz2 的 2D 目标点工具选择导航目标
- `navi_mode:=2`：按照 ROS 2 参数文件中预设的 `fsm.waypoints` 路径点序列导航
- `navi_mode:=3`：订阅 `initial_path` 话题获取全局路径，并在局部范围内进行避障

控制器模式分为 `open_loop`（开环）和 `closed_loop`（闭环）两种。本次移植保留的核心启动参数包括：`is_real_world`、`navi_mode`、`sensor_type`、`controller_mode`、`use_gpu`、`use_pcd_map` 和 `pcd_map_file`。

### 桌洞高度规划场景

仓库内置了一个确定性的随机桌洞 + 棱柱混合场景，用于验证轨迹在 z 方向的主动变化和绕障：

```bash
source install/setup.bash
ros2 launch scan_planner table_hole.launch.py
```

该启动文件等价于在 `run.launch.py` 中启用 `use_table_scene:=true`、`navi_mode:=2` 并使用 `config/table_hole_waypoints.yaml`（目标 `(0, 1, 0.3)`）。场景在 `x∈[-15,-2]`、`y∈[-3,5]` 区域内由 `table_scene_node` 依据固定随机种子生成：

- 多个无腿桌面（默认 4 个）：水平长/宽各自在 1.0–2.0 m 随机，桌面顶面高度在 1.0–2.0 m 随机，绕 z 轴随机朝向；
- 多个空心方形棱柱（默认 12 个）：沿用 mockamap 的随机棱柱风格，宽 0.2–0.8 m、高 2.0 m；
- 桌子和棱柱的 XY 包围圆互不重叠；可通过 `seed` 复现同一布局。

桌洞场景参数位于 `config/simulator.yaml` 的 `table_scene_node` 段：

```yaml
table_scene_node:
  ros__parameters:
    seed: 127
    scene_x_min: -15.0
    scene_x_max: -2.0
    scene_y_min: -3.0
    scene_y_max: 5.0
    table_count: 4
    table_length_min: 1.0
    table_length_max: 2.0
    table_width_min: 1.0
    table_width_max: 2.0
    table_height_min: 1.0
    table_height_max: 2.0
    table_thickness: 0.06
    prism_count: 12
    prism_width_min: 0.2
    prism_width_max: 0.8
    prism_height_min: 2.0
    prism_height_max: 2.0
```

> 注意：当前 `table_height_min/max` 按“桌面顶面离地高度”解释，默认 1.0–2.0 m 时桌板底面约 0.94–1.94 m，高于机器人标称机体高度，因此机器人可以从桌下正常通过而不一定触发下蹲；如果想让桌子触发高度控制，请把 `table_height_min/max` 调到 0.7–0.8 m 左右（同时保持与地图 `obstacles_inflation_z_down` 和机器人 `z_min` 的留白）。

高度规划参数位于 `config/planner.yaml`：

```yaml
optimization.optimize_z: true
optimization.z_ref: 0.30        # 标称机体高度
optimization.z_min: 0.18        # 最低下蹲高度
optimization.z_max: 0.35        # 最高抬升高度
optimization.lambda_z_ref: 0.5  # 高度参考代价权重
optimization.lambda_z_box: 50.0 # 超出 [z_min, z_max] 的罚函数权重
optimization.max_vz: 0.25       # 垂直速度上限
optimization.max_az: 0.30       # 垂直加速度上限
optimization.a_star_vertical_weight: 2.0
optimization.a_star_z_ref_weight: 0.10
```

实现要点：
- `BsplineOptimizer` 在 `optimize_z=true` 时保留 z 方向梯度，并加入高度参考代价、z 上下界罚函数以及垂直方向速度/加速度约束；
- `AStar` 支持高度感知的 3D 搜索（`z_min`–`z_max` 范围内的 26 邻域，垂直移动和偏离 `z_ref` 都会增加代价），可在碰撞段主动选择从桌板下方或上方绕行；
- 局部目标点在 `getLocalTarget()` / `adjustGlobalTargetIfOccupied()` 中会自动寻找同一 XY 位置可通行的 z 高度；
- `use_table_scene:=true` 时 `simulator.launch.py` 会使用 `map_generator/table_scene_node` 发布点云，并把模拟激光雷达设为水平扫描、较密的点云，避免原 `lidar_pitch=45°` 看不到高于机体的桌面。

当 `use_pcd_map:=true` 时，必须提供已有的 PCD 点云地图文件：

```bash
ros2 launch scan_planner run.launch.py \
  use_pcd_map:=true pcd_map_file:=/absolute/path/to/map.pcd
```

实际硬件部署时，激光惯导里程计（LIO）、相机和宇树（Unitree）驱动均为外部依赖，默认启动会将规划器输入映射到 `/LIO/odom_vehicle`、`/LIO/odom_imu`、`/LIO/clouds_lidar` 话题以及 RealSense 对齐深度图话题，可根据实际安装的驱动栈修改话题重映射配置。

## 配置与接口

规划器、控制器和仿真器的参数分别位于：
- `src/planner/plan_manage/config/planner.yaml`
- `src/planner/plan_manage/config/controllers.yaml`
- `src/planner/plan_manage/config/simulator.yaml`

ROS 2 参数名称使用点号分隔，例如 `grid_map.resolution`。预设路径点是由 xyz 三元组组成的浮点数组：

```yaml
scan_planner_node:
  ros__parameters:
    fsm.navi_mode: 2
    fsm.waypoints: [0.0, 0.0, 0.3, 5.0, 1.0, 0.3]
```

自定义消息类型为 `scan_planner_msgs/msg/Bspline` 和 `scan_planner_msgs/msg/DataDisp`。规划器相关话题均为相对话题，支持重映射，核心输出话题包括 `planning/bspline`、`planning/data_display` 和 `planning/go2_execution_frozen`。

关键点记录器现在是原生的 `rclpy` 可执行程序：

```bash
ros2 run scan_planner keypoint_recorder.py --output keypoints.yaml
```

## Gazebo Fortress / Go2 仿真

Go2 四足机器人物理模型基于 Gazebo Fortress、`ros_gz_sim` 和 `gz_ros2_control` 构建，对外提供 12 关节的 `joint_trajectory_controller`、`/joint_states` 话题、IMU 数据、四个足端接触力话题以及 `/clock` 时钟话题：

```bash
ros2 launch go2_description go2_sim.launch.py
```

如需在不启动物理仿真时查看模型，可运行：

```bash
ros2 launch go2_description go2_rviz.launch.py
```
旧版 Gazebo Classic 的轨迹/力可视化插件、外力插件以及宇树 ROS 1 专用插件已不在本 ROS 2 仿真版本中提供。


## 致谢

首先感谢原项目 [SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 的作者 Han Zheng、Zhe Chen、Yiwen Fu、Ming Yang 和 Tong Qin 开源其研究成果与实现。本仓库在保留原项目 Apache-2.0 许可证的前提下完成 ROS 2 移植，完整署名见 [NOTICE](NOTICE)。

SCAN-Planner 的实现借鉴了 EGO-Planner、ROG-Map、MARSIM、Mockamap 和 Leg-KILO 的算法思路与开源代码，真实机器人定位方案基于 Elevator-LIO / FAST-LIO2 实现。

## 许可证

本仓库遵循 [Apache License 2.0](LICENSE)。分发或派生本项目时，请保留 [NOTICE](NOTICE) 中的原项目署名与许可证信息。



### 跑一下



   source /opt/ros/jazzy/setup.bash
   source /root/gpufree-data/SCAN-Planner/install/setup.bash

    ros2 launch scan_planner run.launch.py \
     is_real_world:=true \
     use_sim_time:=true \
     controller_mode:=closed_loop \
     sensor_type:=lidar \
     navi_mode:=1 \
     body_pose_z_offset:=0.38

 ros2 launch scan_planner rviz.launch.py use_sim_time:=true