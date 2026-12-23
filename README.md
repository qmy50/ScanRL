# ScanRL

Current integrated snapshot of the Go2 + SCAN-Planner + Isaac Sim stack:

- **SCAN-Planner**: ROS 2 local planner for quadruped long-range navigation,
  modified for the Isaac Sim Go2 deployment.
- **go2_demo**: Isaac Lab training / distillation / fine-tuning code plus the
  Isaac Sim Go2 deployment environment (`deploy/go2_lab_env.py`).
- **ros2_controller**: modified ROS 2 Go2 full-body controller package and
  deployment notes (bridge path).
- **usd**: key custom/modified USD assets.

> Note: the scripts still contain their original absolute runtime paths
> (`/workspace/go2_demo`, `/root/gpufree-data/SCAN-Planner`,
> `/root/IsaacSim-ros_workspaces/...`). Adjust those paths or create symlinks
> when running from a fresh clone.

## Directory layout

```text
ScanRL/
├── SCAN-Planner/            # modified ROS 2 planner source (no build/install/log, no large map.pcd)
│   ├── src/planner/         # planner + grid map + controllers
│   └── src/simulator/       # map_generator/table_scene_node, go2_description, ...
├── go2_demo/                # Isaac Lab training + deploy code (no logs/outputs checkpoints)
│   ├── deploy/              # go2_lab_env.py, run_lab_env.sh, scene files, probes
│   ├── scripts/rsl_rl/      # train.py, play.py, conversion scripts, cli_args.py
│   ├── source/go2_demo/     # tasks, agents/rsl_rl_ppo_cfg.py, assets (Go2 USD/meshes)
│   └── NOTES_*.md           # working notes / design history
├── ros2_controller/         # go2_fullbody_controller + go2_deployment.md
└── usd/
    ├── go2_test.usd         # Go2 + RTX Lidar + embedded ROS graphs (TF z offset applied)
    ├── FlatGrid.usd
    ├── go2_ros_tutorial.usda
    └── scene_b_nostate.usda
```

## Key modifications in this snapshot

### SCAN-Planner

- `src/planner/plan_manage/launch/run.launch.py`
  - `is_real_world:=true` remaps to Isaac topics:
    - `body_pose` -> `/odom`
    - `sensor_pose` -> `/odom`
    - `cloud` -> `/scan`
    - `cloud_is_world=false`, `need_extrinsic=true`
  - Add launch argument `body_pose_z_offset`:
    - default `0.38` for `is_real_world:=true`
    - default `0.0` for simulation mode
- `src/planner/plan_env/src/grid_map.cpp` + `grid_map.h`
  - Go2 lidar extrinsic changed to base->Lidar `(0.20, 0.0, 0.13)` m (identity rotation).
  - `body_pose_z_offset` applied to lidar/depth pose and sliding-map frame.
  - Occupancy/inflated occupancy visualization uses voxel center `pos(2)` directly.
- `src/planner/plan_manage/src/closed_loop_controller.cpp`
  - Publish dedicated height topic:
    - topic `/height_command`
    - type `geometry_msgs/msg/Twist`
    - value `linear.z` = desired body height (m)
  - Default/clamped height parameters (`controllers.yaml`):
    ```yaml
    height_command_min: 0.20
    height_command_max: 0.38
    height_command_default: 0.30
    ```
  - Publishes the current B-spline `pos_des.z()` at 100 Hz.
- `src/planner/plan_manage/src/scan_replan_fsm.cpp` + `plan_env/src/grid_map.cpp`
  - `body_pose_z_offset` applied consistently to odom z for planning/map visualization.
- Includes the table-hole / prism scene generator (`src/simulator/map_generator/src/table_scene_node.cpp`)
  and height-aware planner modifications from the working tree.

### go2_demo

- `deploy/go2_lab_env.py`
  - Procedural table (thin slabs) + square prism obstacles, seeded and configurable
    via `--obstacles / --no-obstacles`, `--obstacle-seed`, scene/table/prism options.
  - `inproc` mode subscribes `/cmd_vel` and dedicated `/height_command`
    (`geometry_msgs/Twist`, `linear.z` -> obs[15]), clamped to
    `--height-min/--height-max` (default `0.20/0.38`), fallback `--height-cmd`.
  - References `go2_test.usd` for the Go2 + Lidar asset.
- `source/go2_demo/.../agents/rsl_rl_ppo_cfg.py`
  - Distillation / StudentFinetune configurations and height-command training setup.
- `source/go2_demo/.../go2_demo_velocity.py`
  - Height-command tasks (`Go2-velocity-height-wide-v0`, Distill, StudentFinetune).

### ros2_controller

- `go2_fullbody_controller/scripts/*`
  - Action clipping `np.clip(action, -2, 2)` removed (unlimited action range).
- `go2_deployment.md`
  - Full deployment history and Isaac Sim / ROS 2 bridge notes.

### USD

- `usd/go2_test.usd`
  - Go2 robot + RTX Lidar (`/go2_description/base/sensor/Lidar`) + embedded ROS
    graphs (`ROS_Odometry`, `ROS_TF`, `Lidar`).
  - `TFWorld2Odom.inputs:translation.z = 0.42232` to lift TF into the Go2 world
    frame (spawn 0.38 + base->imu 0.04232).

## Quick run examples

### 1. Build SCAN-Planner

```bash
source /opt/ros/jazzy/setup.bash
cd SCAN-Planner
colcon build --packages-select plan_env scan_planner
source install/setup.bash
```

### 2. Launch Isaac Sim Go2 deployment

```bash
cd /workspace/go2_demo/deploy
./run_lab_env.sh --seconds 600 --gui \
  --height-cmd 0.30 \
  --policy /path/to/exported/policy.pt
```

### 3. Launch SCAN-Planner against Isaac Sim

```bash
source /opt/ros/jazzy/setup.bash
source /path/to/SCAN-Planner/install/setup.bash

ros2 launch scan_planner run.launch.py \
  is_real_world:=true \
  use_sim_time:=true \
  controller_mode:=closed_loop \
  sensor_type:=lidar \
  navi_mode:=1 \
  body_pose_z_offset:=0.38
```

RViz:

```bash
ros2 launch scan_planner rviz.launch.py use_sim_time:=true
```

Set goal (example):

```bash
ros2 topic pub --once /move_base_simple/goal geometry_msgs/msg/PoseStamped \
'{header: {frame_id: "world"}, pose: {position: {x: 2.0, y: 0.0, z: 0.3}, orientation: {w: 1.0}}}'
```

Check height command:

```bash
ros2 topic echo /height_command --once
# linear.z should be the target body height in meters
```

## Notes / excluded files

- Excluded generated directories: `build/`, `install/`, `log/`, training
  `logs/`, `outputs/`, old backups, `__pycache__`, and the large sample
  `SCAN-Planner/map.pcd` (48 MB).
- Checkpoints / large training runs are not included; only the small exported
  TorchScript policy used by the ROS 2 controller is kept under
  `ros2_controller/go2_fullbody_controller/policy/`.
