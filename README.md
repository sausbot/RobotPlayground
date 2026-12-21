# RobotPlayground

A MuJoCo arena where different robots take on the same challenge: push the ball across the
goal line into the endzone. Robots aren't allowed in the endzone (an invisible barrier on the
line stops them, while the ball passes through). Switch robots live from the browser.

![The four robots](docs/media/robots.png)

| | |
|---|---|
| ![G1 humanoid scoring](docs/media/g1.gif) | ![Go1 quadruped scoring](docs/media/go1.gif) |
| ![UR5e on rail scoring](docs/media/ur5e.gif) | ![X2 drone scoring](docs/media/x2.gif) |

| Robot | Low-level control | High-level |
|---|---|---|
| Unitree G1 humanoid | pretrained RL walking policy ([unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)) | push planner |
| Unitree Go1 quadruped | pretrained RL joystick policy ([MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)) | push planner |
| UR5e on a rail | damped-least-squares IK + gravity compensation | hover / lower / push |
| Skydio X2 drone | geometric attitude controller + motor mixer | push planner |

## Setup (Ubuntu 22.04 / WSL2)

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
./scripts/setup_third_party.sh      # robot models + pretrained policies, pinned commits
```

## Run

```bash
.venv/bin/python -m playground.server        # then open http://localhost:8000
.venv/bin/python -m playground.selftest      # headless: every robot on autopilot, prints goals/falls
.venv/bin/python scripts/make_media.py       # re-render the README images/GIFs (needs: pip install pillow)
```

In the browser: pick a robot, toggle Autopilot/Manual, drive with the arrow keys (Space stops).

## Layout

```
playground/
  arena.py       walls, ball, goal zone (added to any robot's model)
  referee.py     scoring, timer, stuck/out-of-bounds resets
  autopilot.py   shared "get behind the ball and push" planner
  robots/        one file per robot, all implementing robots/base.py
  sim.py         one robot + arena + referee, GUI-free
  server.py      aiohttp: streams body poses over a WebSocket
web/             three.js front end (renders whatever scene the server describes)
```

Adding a robot: subclass `Robot` in `playground/robots/`, register it in `robots/__init__.py`.

The older ROS 2 / Gazebo Classic packages in `src/` and the Docker setup are from the first
iteration of the project and are not used by the MuJoCo playground.
