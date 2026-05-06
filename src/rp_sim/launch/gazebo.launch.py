"""
rp_sim/launch/gazebo.launch.py

Launches:
  1. Gazebo Classic with room.world
  2. robot_state_publisher (URDF loaded via xacro)
  3. spawn_entity to place the robot in Gazebo
  4. joint_state_broadcaster + joint_group_position_controller via ros2 control spawner

Usage:
  ros2 launch rp_sim gazebo.launch.py robot:=quadruped
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_sim  = get_package_share_directory('rp_sim')
    pkg_desc = get_package_share_directory('rp_description')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    # ── Arguments ──────────────────────────────────────────────────────────
    robot_arg = DeclareLaunchArgument(
        'robot', default_value='quadruped',
        description='Robot config (maps to rp_description/urdf/robots/<robot>.urdf.xacro)'
    )
    world_arg = DeclareLaunchArgument(
        'world', default_value='room',
        description='World file name (without .world extension) in rp_sim/worlds/'
    )
    x_arg = DeclareLaunchArgument('x', default_value='0.0')
    y_arg = DeclareLaunchArgument('y', default_value='0.0')
    z_arg = DeclareLaunchArgument('z', default_value='0.40',
        description='Spawn height. Default 0.40 m keeps quadruped feet just off ground.')

    # ── Robot description ───────────────────────────────────────────────────
    xacro_file = PathJoinSubstitution([
        FindPackageShare('rp_description'),
        'urdf', 'robots',
        [LaunchConfiguration('robot'), '.urdf.xacro']
    ])
    robot_description = {
        'robot_description': ParameterValue(Command(['xacro ', xacro_file]), value_type=str)
    }

    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {'use_sim_time': True}]
    )

    # ── Gazebo ─────────────────────────────────────────────────────────────
    world_file = PathJoinSubstitution([
        FindPackageShare('rp_sim'), 'worlds',
        [LaunchConfiguration('world'), '.world']
    ])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={'world': world_file, 'verbose': 'false'}.items()
    )

    # ── Spawn robot ─────────────────────────────────────────────────────────
    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-topic', '/robot_description',
            '-entity', LaunchConfiguration('robot'),
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
        ],
        output='screen'
    )

    # ── ros2_control spawners ───────────────────────────────────────────────
    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    position_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_group_position_controller', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    # Start controllers after spawn completes
    start_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[joint_state_broadcaster_spawner]
        )
    )

    start_position_ctrl = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[position_controller_spawner]
        )
    )

    return LaunchDescription([
        robot_arg, world_arg, x_arg, y_arg, z_arg,
        rsp_node,
        gazebo,
        spawn_entity,
        start_controllers,
        start_position_ctrl,
    ])
