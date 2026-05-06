"""
rp_launch/launch/playground.launch.py

Top-level RobotPlayground entrypoint.

Usage examples:
  # Quadruped in Gazebo + RViz (default)
  ros2 launch rp_launch playground.launch.py

  # With SLAM
  ros2 launch rp_launch playground.launch.py slam:=true

  # Different robot
  ros2 launch rp_launch playground.launch.py robot:=quadruped world:=room

Arguments:
  robot      : Robot config name (default: quadruped)
  world      : Gazebo world name (default: room)
  sim        : Launch Gazebo simulation (default: true)
  rviz       : Launch RViz2 (default: true)
  slam       : Launch SLAM Toolbox (default: false)
  locomotion : Launch CHAMP locomotion controller (default: false)
  x, y, z    : Robot spawn position
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_launch = get_package_share_directory('rp_launch')
    pkg_viz    = get_package_share_directory('rp_viz')

    # ── Arguments ──────────────────────────────────────────────────────────
    args = [
        DeclareLaunchArgument('robot',  default_value='quadruped'),
        DeclareLaunchArgument('world',  default_value='room'),
        DeclareLaunchArgument('sim',    default_value='true',
            description='Launch Gazebo simulation'),
        DeclareLaunchArgument('rviz',   default_value='true',
            description='Launch RViz2'),
        DeclareLaunchArgument('slam',       default_value='false',
            description='Launch SLAM Toolbox'),
        DeclareLaunchArgument('locomotion', default_value='false',
            description='Launch CHAMP locomotion controller'),
        DeclareLaunchArgument('x',      default_value='0.0'),
        DeclareLaunchArgument('y',      default_value='0.0'),
        DeclareLaunchArgument('z',      default_value='0.40'),
    ]

    # ── Simulation ──────────────────────────────────────────────────────────
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('rp_sim'), 'launch', 'gazebo.launch.py'])
        ),
        launch_arguments={
            'robot': LaunchConfiguration('robot'),
            'world': LaunchConfiguration('world'),
            'x':     LaunchConfiguration('x'),
            'y':     LaunchConfiguration('y'),
            'z':     LaunchConfiguration('z'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('sim'))
    )

    # ── RViz2 ───────────────────────────────────────────────────────────────
    rviz_config = PathJoinSubstitution([
        FindPackageShare('rp_viz'), 'rviz', 'quadruped.rviz'
    ])

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='screen'
    )

    # ── SLAM Toolbox ────────────────────────────────────────────────────────
    slam_params = PathJoinSubstitution([
        FindPackageShare('rp_launch'), 'config', 'slam_toolbox.yaml'
    ])

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('slam_toolbox'), 'launch', 'online_async_launch.py'])
        ),
        launch_arguments={
            'slam_params_file': slam_params,
            'use_sim_time': 'true',
        }.items(),
        condition=IfCondition(LaunchConfiguration('slam'))
    )

    # ── CHAMP locomotion ────────────────────────────────────────────────────
    champ_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('rp_sim'), 'launch', 'champ.launch.py'])
        ),
        condition=IfCondition(LaunchConfiguration('locomotion'))
    )

    return LaunchDescription([
        *args,
        gazebo_launch,
        rviz_node,
        slam_launch,
        champ_launch,
    ])
