"""Simulation session: one robot in the arena, plus the referee. No GUI here."""
import mujoco
import numpy as np

from .arena import LAYOUT, add_arena
from .referee import Referee
from .robots import ROBOTS

AUTO_PERIOD = 0.02   # seconds of sim time between autopilot updates
FALL_RESET_S = 2.0


class Session:
    def __init__(self, seed=0):
        self.referee = Referee(seed)
        self._robots = {}      # robot instances (policies loaded once)
        self._models = {}      # compiled models, so switching back is instant
        self.auto = True
        self.robot_key = None

    def robot_instance(self, key):
        if key not in self._robots:
            self._robots[key] = ROBOTS[key]()
        return self._robots[key]

    def model(self, key):
        if key not in self._models:
            robot = self.robot_instance(key)
            spec = add_arena(robot.build_spec(), robot.floor_friction)
            m = spec.compile()
            robot.configure(m)
            self._models[key] = m
        return self._models[key]

    def preload(self):
        for key in ROBOTS:
            self.model(key)

    def switch(self, key):
        robot = self.robot_instance(key)
        self.m = self.model(key)
        self.d = mujoco.MjData(self.m)
        self.robot, self.robot_key = robot, key
        robot.bind(self.m, self.d)
        self.referee.bind(self.m)
        self.reset_all(keep_score=True)
        return self.m, self.d

    def reset_robot(self):
        self.robot.reset(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.fell_at = None
        self.next_auto = self.d.time

    def reset_ball(self):
        self.referee.reset_ball(self.d, self.robot.ball_y_range)
        mujoco.mj_forward(self.m, self.d)

    def reset_all(self, keep_score=False):
        mujoco.mj_resetData(self.m, self.d)
        self.reset_robot()
        self.reset_ball()
        if not keep_score:
            self.referee.score, self.referee.best, self.referee.last_time = 0, None, None

    def step(self):
        m, d, r = self.m, self.d, self.robot
        if self.auto and d.time >= self.next_auto:
            r.auto(m, d, self.referee.ball_xy(d), LAYOUT.goal_center)
            self.next_auto = d.time + AUTO_PERIOD
        r.control(m, d)
        mujoco.mj_step(m, d)

    def tick(self):
        """Once per rendered frame: scoring, fall detection."""
        d = self.d
        self.referee.update(d, self.robot.ball_y_range)
        if self.robot.fallen(d):
            if self.fell_at is None:
                self.fell_at = d.time
                self.referee.message = "Robot fell - resetting"
            elif d.time - self.fell_at > FALL_RESET_S:
                self.reset_robot()
        elif not np.all(np.isfinite(d.qpos)):
            self.referee.message = "Simulation unstable - reset"
            self.reset_all(keep_score=True)
