"""Launch the deterministic table-hole scenario for height-aware planning."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    scan_share = get_package_share_directory("scan_planner")
    return LaunchDescription(
        [
            DeclareLaunchArgument("controller_mode", default_value="open_loop"),
            DeclareLaunchArgument("sensor_type", default_value="lidar"),
            DeclareLaunchArgument("use_gpu", default_value="false"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(scan_share, "launch", "run.launch.py")
                ),
                launch_arguments={
                    "is_real_world": "false",
                    "use_table_scene": "true",
                    "use_pcd_map": "false",
                    "navi_mode": "1",
                    "keypoints_file": os.path.join(
                        scan_share, "config", "table_hole_waypoints.yaml"
                    ),
                    "controller_mode": LaunchConfiguration("controller_mode"),
                    "sensor_type": LaunchConfiguration("sensor_type"),
                    "use_gpu": LaunchConfiguration("use_gpu"),
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                }.items(),
            ),
        ]
    )
