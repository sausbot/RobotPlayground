"""Common robot interface. Each robot owns its model, its low-level controller and its
manual key mapping; the app only ever talks to this interface."""
import mujoco
import numpy as np

from ..autopilot import push_plan

# GLFW key codes delivered by the MuJoCo viewer's key_callback
UP, DOWN, LEFT, RIGHT, SPACE = 265, 264, 263, 262, 32


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def joint_slices(m, names):
    """qpos and qvel index arrays for a list of 1-dof joints."""
    q = np.array([m.joint(n).qposadr[0] for n in names])
    v = np.array([m.joint(n).dofadr[0] for n in names])
    return q, v


class Robot:
    label = "robot"
    description = ""
    floor_friction = (1.0, 0.005, 0.0001)
    start_xy = (-2.0, 0.0)
    start_yaw = 0.0
    ball_y_range = (-0.5, 0.5)
    keys_help = "Up/Down: speed   Left/Right: turn   Space: stop"
    cmd_limits = np.array([0.8, 0.3, 1.0])   # |vx|, |vy|, |wz|
    cmd_step = np.array([0.1, 0.0, 0.2])

    def __init__(self):
        self.cmd = np.zeros(3)
        self.phase = ""

    # --- model -----------------------------------------------------------------------
    def build_spec(self) -> mujoco.MjSpec:
        raise NotImplementedError

    def configure(self, m: mujoco.MjModel):
        """Adjust compiled-model options (timestep, solver) to what the policy expects."""

    def bind(self, m, d):
        raise NotImplementedError

    def reset(self, m, d):
        raise NotImplementedError

    # --- runtime ---------------------------------------------------------------------
    def control(self, m, d):
        """Called before every physics step."""
        raise NotImplementedError

    def pose(self, d):
        """(xy, yaw) of the robot base."""
        raise NotImplementedError

    def fallen(self, d):
        return False

    follow_name = None   # body the camera follows

    def follow_body(self, m):
        return m.body(self.follow_name).id if self.follow_name else 1

    def on_key(self, key):
        c, s, lim = self.cmd, self.cmd_step, self.cmd_limits
        if key == UP:
            c[0] += s[0]
        elif key == DOWN:
            c[0] -= s[0]
        elif key == LEFT:
            c[2] += s[2]
        elif key == RIGHT:
            c[2] -= s[2]
        elif key == SPACE:
            c[:] = 0
        else:
            return False
        np.clip(c, -lim, lim, out=c)
        return True

    def cmd_text(self):
        return f"fwd {self.cmd[0]:+.1f} m/s  turn {self.cmd[2]:+.1f} rad/s"

    def auto(self, m, d, ball_xy, goal_xy):
        """Autopilot: steer toward the push-plan target (legged robots)."""
        xy, yaw = self.pose(d)
        target, self.phase = push_plan(xy, ball_xy, goal_xy, self.approach, front=self.front)
        delta = target - xy
        err = wrap(np.arctan2(delta[1], delta[0]) - yaw)
        dist = np.linalg.norm(delta)
        lim = self.cmd_limits
        wz = np.clip(2.0 * err, -lim[2], lim[2])
        vx = lim[0] * max(0.0, np.cos(err)) ** 2 if abs(err) < 1.2 else 0.0
        vx = min(vx, 0.3 + 1.2 * dist)      # ease off as the target gets close
        # small sideways correction in the body frame
        local_y = -np.sin(yaw) * delta[0] + np.cos(yaw) * delta[1]
        vy = np.clip(0.8 * local_y, -lim[1], lim[1]) if abs(err) < 0.6 else 0.0
        self.cmd[:] = vx, vy, wz

    approach = 0.5
    front = 0.25          # base-to-front distance, used to stop short of the goal line


class LeggedRobot(Robot):
    """Floating-base robot driven by a learned velocity-command policy."""
    root_joint = ""

    def bind(self, m, d):
        j = m.joint(self.root_joint)
        self.root_q, self.root_v = int(j.qposadr[0]), int(j.dofadr[0])
        self.jq, self.jv = joint_slices(m, self.joint_names)
        self.act = np.array([m.actuator(n).id for n in self.actuator_names])

    def pose(self, d):
        q = d.qpos[self.root_q:self.root_q + 7]
        return q[:2].copy(), yaw_of(q[3:7])

    def place(self, d, z):
        d.qpos[self.root_q:self.root_q + 3] = [*self.start_xy, z]
        d.qpos[self.root_q + 3:self.root_q + 7] = quat_yaw(self.start_yaw)
        d.qvel[self.root_v:self.root_v + 6] = 0
        d.qvel[self.jv] = 0
