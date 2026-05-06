#!/bin/bash
# RobotPlayground container entrypoint
# Sources ROS2 and workspace, then runs the given command.
set -e

source /opt/ros/humble/setup.bash
source /ws/install/setup.bash

# Forward display for Gazebo / RViz2
export QT_X11_NO_MITSHM=1

exec "$@"
