"""
rp_sim/launch/champ.launch.py

Launches the CHAMP quadruped locomotion controller.
CHAMP subscribes to /cmd_vel and publishes joint positions via ros2_control.

Verify CHAMP executables inside the container:
  ros2 pkg executables champ_base
"""

from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    champ_cfg = PathJoinSubstitution([
        FindPackageShare('rp_description'), 'config', 'champ'
    ])

    champ_controller = Node(
        package='champ_base',
        executable='champ_controller',
        name='champ_controller',
        output='screen',
        parameters=[
            {'use_sim_time': True,
             'gazebo': True,
             'publish_joint_states': False,   # joint_state_broadcaster handles this
             'publish_foot_contacts': True,
             'publish_cmd_vel_on_footstep': False},
            PathJoinSubstitution([champ_cfg, 'gait_config.yaml']),
            PathJoinSubstitution([champ_cfg, 'links_config.yaml']),
        ]
    )

    # Keyboard teleop — run in a separate terminal via `make teleop`
    # Kept here for reference; playground.launch.py wires it in when teleop:=true
    teleop_node = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop_twist_keyboard',
        output='screen',
        remappings=[('/cmd_vel', '/cmd_vel')],
        prefix='xterm -e',
    )

    return LaunchDescription([
        champ_controller,
    ])
