# SPDX-License-Identifier: Apache-2.0

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    policy_path = os.path.join(
        get_package_share_directory('go2_fullbody_controller'),
        'policy/go2_policy.pt'
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "policy_path",
            default_value=policy_path,
            description="path to the distilled TorchScript policy"),
        DeclareLaunchArgument(
            "spawn_height",
            default_value="0.4",
            description="robot spawn height in the scene (for base_root_pos z obs)"),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="True",
            description="Use simulation (Isaac Sim) clock if true"),
        Node(
            package='go2_fullbody_controller',
            executable='go2_fullbody_controller_pos.py',
            name='go2_fullbody_controller',
            output="screen",
            parameters=[{
                'policy_path': LaunchConfiguration('policy_path'),
                'spawn_height': LaunchConfiguration('spawn_height'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
            }]
        ),
    ])
