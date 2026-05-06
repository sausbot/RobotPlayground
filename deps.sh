#!/usr/bin/env bash
# RobotPlayground dependency installer
# Run once after cloning: bash deps.sh
set -e

ROS_DISTRO=${ROS_DISTRO:-humble}
echo "Installing RobotPlayground deps for ROS2 ${ROS_DISTRO}..."

sudo apt-get update && sudo apt-get install -y \
  ros-${ROS_DISTRO}-gazebo-ros-pkgs \
  ros-${ROS_DISTRO}-gazebo-ros2-control \
  ros-${ROS_DISTRO}-ros2-control \
  ros-${ROS_DISTRO}-ros2-controllers \
  ros-${ROS_DISTRO}-slam-toolbox \
  ros-${ROS_DISTRO}-nav2-bringup \
  ros-${ROS_DISTRO}-nav2-msgs \
  ros-${ROS_DISTRO}-xacro \
  ros-${ROS_DISTRO}-joint-state-publisher \
  ros-${ROS_DISTRO}-joint-state-publisher-gui \
  ros-${ROS_DISTRO}-robot-state-publisher \
  ros-${ROS_DISTRO}-rviz2

echo ""
echo "CHAMP locomotion framework (install from source):"
echo "  cd src && git clone https://github.com/chvmp/champ --recursive"
echo "  cd .. && colcon build --symlink-install"
