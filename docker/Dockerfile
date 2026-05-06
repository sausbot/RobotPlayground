FROM osrf/ros:humble-desktop-full

# ── System deps ────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Gazebo Classic
    ros-humble-gazebo-ros-pkgs \
    ros-humble-gazebo-ros2-control \
    # ros2_control stack
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    # Navigation
    ros-humble-slam-toolbox \
    ros-humble-nav2-bringup \
    ros-humble-nav2-msgs \
    # Robot description tooling
    ros-humble-xacro \
    ros-humble-joint-state-publisher \
    ros-humble-joint-state-publisher-gui \
    ros-humble-robot-state-publisher \
    # RViz2
    ros-humble-rviz2 \
    ros-humble-rviz-common \
    # Teleop
    ros-humble-teleop-twist-keyboard \
    # Build tools
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Workspace setup ─────────────────────────────────────────────────────────
WORKDIR /ws

# Copy project sources
COPY src/ src/

# Clone CHAMP locomotion framework (ros2 branch — default branch is ROS1/catkin)
RUN git clone -b ros2 https://github.com/chvmp/champ src/champ --recurse-submodules -j4 \
    && git clone -b ros2 https://github.com/chvmp/champ_teleop src/champ_teleop

# Install any rosdep deps from source packages
RUN . /opt/ros/humble/setup.sh \
    && rosdep update --rosdistro humble \
    && rosdep install --from-paths src --ignore-src -r -y \
    || true   # continue even if some optional deps are missing

# ── Build ───────────────────────────────────────────────────────────────────
RUN . /opt/ros/humble/setup.sh \
    && colcon build \
        --symlink-install \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
        --event-handlers console_cohesion+

# ── Entrypoint ───────────────────────────────────────────────────────────────
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
