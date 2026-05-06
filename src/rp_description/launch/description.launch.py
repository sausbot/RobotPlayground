"""
rp_description/launch/description.launch.py

Standalone description launch: robot_state_publisher + optional joint_state_publisher_gui.
Useful for inspecting the URDF in RViz without simulation.

Usage:
  ros2 launch rp_description description.launch.py robot:=quadruped gui:=true
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_desc = get_package_share_directory('rp_description')

    robot_arg = DeclareLaunchArgument(
        'robot', default_value='quadruped',
        description='Robot configuration to load (maps to urdf/robots/<robot>.urdf.xacro)'
    )
    gui_arg = DeclareLaunchArgument(
        'gui', default_value='false',
        description='Launch joint_state_publisher_gui for manual joint control'
    )

    xacro_file = PathJoinSubstitution([
        FindPackageShare('rp_description'),
        'urdf', 'robots',
        [LaunchConfiguration('robot'), '.urdf.xacro']
    ])

    robot_description = Command(['xacro ', xacro_file])

    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description, 'use_sim_time': False}]
    )

    jsp_gui_node = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        condition=IfCondition(LaunchConfiguration('gui'))
    )

    jsp_node = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        condition=IfCondition(
            # Only launch headless JSP when gui is false
            # Python expression substitution not available; use default
            'false'  # controlled externally
        )
    )

    return LaunchDescription([
        robot_arg,
        gui_arg,
        rsp_node,
        jsp_gui_node,
    ])
