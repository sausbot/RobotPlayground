"""High-level "push the ball into the goal" strategy, shared by every mobile robot.

Returns a target point on the floor; each robot turns that into whatever command its
low-level controller understands (velocity command for the learned walking policies,
velocity setpoint for the drone, end-effector target for the arm).

This is deliberately a simple scripted planner - a natural thing to replace with a
learned high-level policy later.
"""
import numpy as np

from .arena import LAYOUT


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


MARGIN = 0.25


def _inside(p, margin=MARGIN):
    return abs(p[0]) <= LAYOUT.half_x - margin and abs(p[1]) <= LAYOUT.half_y - margin


def push_direction(ball_xy, goal_xy, approach):
    """Straight at the goal if the robot can get behind the ball; otherwise the closest
    direction (fanning out up to 90 degrees) whose 'behind' point is inside the arena -
    which in practice means pushing the ball along a wall first."""
    to_goal = np.arctan2(*(goal_xy - ball_xy)[::-1])
    for off in np.radians([0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90]):
        d = np.array([np.cos(to_goal + off), np.sin(to_goal + off)])
        if _inside(ball_xy - d * approach, margin=0.15):
            return d
    return _unit(goal_xy - ball_xy)


def push_plan(robot_xy, ball_xy, goal_xy, approach, align_tol=0.15, front=0.25):
    """Returns (target_xy, phase) where phase is 'reposition', 'align' or 'push'."""
    d = push_direction(ball_xy, goal_xy, approach)
    n = np.array([-d[1], d[0]])             # left normal
    rel = robot_xy - ball_xy
    along, perp = rel @ d, rel @ n          # along < 0 means robot is behind the ball

    if along < -0.6 * approach and abs(perp) < align_tol:
        target, phase = ball_xy + d * 0.8, "push"
    elif along < -0.6 * approach:
        target, phase = ball_xy - d * approach, "align"
    else:
        # Robot is level with or in front of the ball: go round the side, not through it.
        side = 1.0 if perp >= 0 else -1.0
        if along > -0.2 * approach:
            target = ball_xy + n * side * 1.3 * approach - d * 0.3 * approach
        else:
            target = ball_xy + n * side * 1.0 * approach - d * approach
        phase = "reposition"

    # Robots may not enter the endzone: stop the robot's front just short of the goal line.
    target[0] = min(target[0], LAYOUT.goal_x0 - front - 0.05)
    m = MARGIN
    target = np.clip(target, [-LAYOUT.half_x + m, -LAYOUT.half_y + m], [LAYOUT.half_x - m, LAYOUT.half_y - m])
    return target, phase
