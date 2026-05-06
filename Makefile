# RobotPlayground — convenience commands
# Usage: make <target>

.PHONY: build shell sim sim-slam locomotion teleop gait rebuild clean xhost-enable

# Allow Docker to connect to your X server (run once per session)
xhost-enable:
	xhost +local:docker

# Build the Docker image
build: xhost-enable
	docker compose build

# Open an interactive shell inside the container
shell: xhost-enable
	docker compose run --rm robotplayground bash

# Launch Gazebo + RViz (no SLAM, no locomotion)
sim: xhost-enable
	docker compose run --rm sim

# Launch Gazebo + RViz + SLAM Toolbox
sim-slam: xhost-enable
	docker compose run --rm sim-slam

# Launch Gazebo + RViz + CHAMP locomotion controller
locomotion: xhost-enable
	docker compose run --rm robotplayground \
		ros2 launch rp_launch playground.launch.py locomotion:=true

# Keyboard teleop — run in a second terminal while sim is already running
teleop: xhost-enable
	docker compose run --rm robotplayground \
		ros2 run teleop_twist_keyboard teleop_twist_keyboard

# Open-loop sine gait demo — run in a second terminal while sim is already running
gait: xhost-enable
	docker compose run --rm robotplayground \
		python3 /ws/src/rp_sim/scripts/sine_gait.py

# Force full image rebuild (useful after adding new packages)
rebuild:
	docker compose build --no-cache

# Remove built image and containers
clean:
	docker compose down --rmi local --volumes --remove-orphans
