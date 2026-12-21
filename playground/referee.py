"""Scores the challenge: get the ball into the goal zone. Robot-agnostic."""
import mujoco
import numpy as np

from .arena import LAYOUT, ball_qadr

CELEBRATE_S = 2.0
STUCK_S = 10.0      # reset the ball if it moves less than STUCK_DIST in this long
STUCK_DIST = 0.15


class Referee:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.score = 0
        self.best = None
        self.last_time = None
        self.attempt_start = 0.0
        self.goal_at = None
        self.message = ""

    def bind(self, m: mujoco.MjModel):
        self.qa, self.da = ball_qadr(m)

    def ball_xy(self, d):
        return d.qpos[self.qa:self.qa + 2].copy()

    def reset_ball(self, d, y_range=(-0.5, 0.5), x=0.0):
        d.qpos[self.qa:self.qa + 3] = [x, self.rng.uniform(*y_range), LAYOUT.ball_r]
        d.qpos[self.qa + 3:self.qa + 7] = [1, 0, 0, 0]
        d.qvel[self.da:self.da + 6] = 0
        self.attempt_start = d.time
        self.goal_at = None
        self.message = "Go!"
        self.anchor, self.anchor_t = self.ball_xy(d), d.time

    def elapsed(self, d):
        return (self.goal_at if self.goal_at is not None else d.time) - self.attempt_start

    def update(self, d, y_range):
        """Call once per frame. Returns True if the ball was just scored."""
        x, y = self.ball_xy(d)
        if self.goal_at is not None:
            if d.time - self.goal_at > CELEBRATE_S:
                self.reset_ball(d, y_range)
            return False
        if x > LAYOUT.goal_x0:
            self.goal_at = d.time
            t = self.goal_at - self.attempt_start
            self.score += 1
            self.last_time = t
            self.best = t if self.best is None else min(self.best, t)
            self.message = f"GOAL! {t:.1f}s"
            return True
        if abs(x) > LAYOUT.half_x + 0.5 or abs(y) > LAYOUT.half_y + 0.5 or d.qpos[self.qa + 2] < -1:
            self.reset_ball(d, y_range)
            self.message = "Ball out of the arena - reset"
            return False
        # Ball wedged somewhere (e.g. a corner): if it hasn't moved for a while, reset it.
        if np.linalg.norm(self.ball_xy(d) - self.anchor) > STUCK_DIST:
            self.anchor, self.anchor_t = self.ball_xy(d), d.time
        elif d.time - self.anchor_t > STUCK_S:
            self.reset_ball(d, y_range)
            self.message = "Ball stuck - reset"
        return False
