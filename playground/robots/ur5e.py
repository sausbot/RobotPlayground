"""UR5e on a linear rail along the arena's side, with a paddle for pushing the ball.

Low level: damped-least-squares IK on the paddle tip (position + keep tool pointing down)
with a null-space pull toward a comfortable posture; the carriage tracks the target's x.
"""
import mujoco
import numpy as np

from .. import paths
from ..arena import LAYOUT, PUSHER
from ..autopilot import push_direction
from .base import DOWN, LEFT, RIGHT, SPACE, UP, Robot

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
P = "arm/"   # prefix for the attached UR5e
ARM_ACT = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
RAIL_Y = -0.6
RAIL_LIM = 2.6
LIFT_Z = 0.45
PUSH_Z = LAYOUT.ball_r


class UR5e(Robot):
    label = "UR5e on rail"
    follow_name = P + "wrist_3_link"
    description = "UR5e arm on a linear rail - IK pusher"
    start_xy = (-2.0, RAIL_Y + 0.5)
    ball_y_range = (-0.2, 0.15)       # keep the ball within reach of the rail
    keys_help = "Up/Down: move tip +x/-x   Left/Right: tip +y/-y   Space: stop"
    cmd_limits = np.array([0.6, 0.0, 0.4])
    cmd_step = np.array([0.1, 0.0, 0.1])
    approach = 0.3

    def build_spec(self):
        arm = mujoco.MjSpec.from_file(str(paths.UR5E_XML))
        for key in list(arm.keys):
            arm.delete(key)
        w3 = arm.body("wrist_3_link")
        # Paddle sticks out along the tool axis (wrist_3 +y), tip site at its end.
        w3.add_geom(name="paddle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0.1, 0, 0, 0.28, 0],
                    size=[0.03, 0, 0], mass=0.1, rgba=[0.9, 0.2, 0.2, 1], group=1, **PUSHER)
        w3.add_geom(name="paddle_blade", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0.25, 0],
                    size=[0.1, 0.05, 0.02], mass=0.05, rgba=[0.9, 0.2, 0.2, 1], group=1, **PUSHER)
        w3.add_site(name="tip", pos=[0, 0.25, 0], size=[0.01, 0, 0])

        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        rail = spec.worldbody
        x0, x1 = -RAIL_LIM - 0.25, LAYOUT.goal_x0 - 0.05       # rail stops at the goal line
        rail.add_geom(name="rail", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(x0 + x1) / 2, RAIL_Y, 0.02],
                      size=[(x1 - x0) / 2, 0.08, 0.02], rgba=[0.3, 0.3, 0.35, 1], contype=0, conaffinity=0)
        # Low fence in front of the rail keeps the ball within the arm's reach. It uses the
        # "pusher" collision bits, so it stops the ball but never touches the arm or the floor.
        rail.add_geom(name="rail_fence", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(LAYOUT.goal_x0 - LAYOUT.half_x) / 2, RAIL_Y + 0.15, 0.08],
                      size=[(LAYOUT.goal_x0 + LAYOUT.half_x) / 2, 0.02, 0.08], rgba=[0.95, 0.8, 0.2, 1], **PUSHER)
        car = rail.add_body(name="carriage", pos=[0, RAIL_Y, 0.06])
        car.add_joint(name="rail_joint", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                      range=[-RAIL_LIM, RAIL_LIM], damping=50, armature=5)
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.12, 0.04], mass=15,
                     rgba=[0.2, 0.4, 0.8, 1], contype=0, conaffinity=0)
        frame = car.add_frame(pos=[0, 0, 0.04])
        spec.attach(arm, frame=frame, prefix=P)
        act = spec.add_actuator(name="rail", target="rail_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=6000, kv=1200)
        act.ctrlrange = [-RAIL_LIM, RAIL_LIM]
        act.forcerange = [-2000, 2000]
        return spec

    def configure(self, m):
        m.opt.timestep = 0.002

    def bind(self, m, d):
        self.jq = np.array([m.joint(P + n).qposadr[0] for n in ARM])
        self.jv = np.array([m.joint(P + n).dofadr[0] for n in ARM])
        self.act = np.array([m.actuator(P + n).id for n in ARM_ACT])
        self.rail_q = m.joint("rail_joint").qposadr[0]
        self.rail_act = m.actuator("rail").id
        self.tip = m.site(P + "tip").id
        self.w3 = m.body(P + "wrist_3_link").id
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.kp = m.actuator_gainprm[self.act, 0].copy()

    # A posture that holds the paddle over the floor in front of the rail (found by IK).
    q_nominal = np.array([-1.57, -1.2, 1.9, -2.27, -1.57, 0.0])

    def reset(self, m, d):
        x0 = self.start_xy[0]
        d.qpos[self.rail_q] = x0
        d.ctrl[self.rail_act] = x0
        d.qpos[self.jq] = self.q_nominal
        d.qvel[:] = 0
        d.ctrl[self.act] = self.q_nominal
        mujoco.mj_forward(m, d)
        self.goal = np.array([x0, RAIL_Y + 0.5, LIFT_Z])
        self.tip_ref = d.site_xpos[self.tip].copy()
        self.cmd[:] = 0
        self.auto_goal = None
        self.phase = "hover"

    def pose(self, d):
        return d.site_xpos[self.tip][:2].copy(), 0.0

    def on_key(self, key):
        self.auto_goal = None
        if key in (UP, DOWN, LEFT, RIGHT, SPACE):
            c = self.cmd
            if key == UP: c[0] += 0.1
            if key == DOWN: c[0] -= 0.1
            if key == LEFT: c[2] += 0.1
            if key == RIGHT: c[2] -= 0.1
            if key == SPACE: c[:] = 0
            np.clip(c, -0.6, 0.6, out=c)
            return True
        return False

    def cmd_text(self):
        return f"tip vel x {self.cmd[0]:+.1f}  y {self.cmd[2]:+.1f} m/s"

    def auto(self, m, d, ball_xy, goal_xy):
        """hover behind the ball -> lower straight down -> push through it; lift if it slips."""
        tip = d.site_xpos[self.tip]
        dirn = push_direction(ball_xy, goal_xy, self.approach)
        normal = np.array([-dirn[1], dirn[0]])
        behind = ball_xy - dirn * self.approach
        behind[1] = np.clip(behind[1], RAIL_Y + 0.3, RAIL_Y + 0.85)
        rel = tip[:2] - ball_xy
        near_behind = np.linalg.norm(tip[:2] - behind) < 0.06

        if self.phase == "push":
            if rel @ dirn > -LAYOUT.ball_r * 0.5 or abs(rel @ normal) > 0.12:
                self.phase = "hover"          # slipped off the ball: lift and line up again
        elif self.phase == "lower":
            if np.linalg.norm(tip[:2] - behind) > 0.12:
                self.phase = "hover"
            elif tip[2] < PUSH_Z + 0.05:
                self.phase = "push"
        else:
            self.phase = "lower" if near_behind else "hover"

        if self.phase == "push":
            self.auto_goal = np.array([*(ball_xy + dirn * 0.8), PUSH_Z])
        elif self.phase == "lower":
            self.auto_goal = np.array([*behind, PUSH_Z])
        else:
            self.auto_goal = np.array([*behind, LIFT_Z])

    def control(self, m, d):
        dt = m.opt.timestep
        if self.auto_goal is not None:
            self.goal = self.auto_goal
            # move the reference toward the goal at a capped speed
            step = self.goal - self.tip_ref
            n = np.linalg.norm(step)
            vmax = 0.7 if n > 0.02 else 0.0
            if n > 1e-6:
                self.tip_ref = self.tip_ref + step / n * min(n, vmax * dt)
        else:
            self.tip_ref[0] += self.cmd[0] * dt
            self.tip_ref[1] += self.cmd[2] * dt
            self.tip_ref[2] += (PUSH_Z + 0.02 - self.tip_ref[2]) * min(1.0, 2 * dt)

        r = self.tip_ref
        r[0] = np.clip(r[0], -LAYOUT.half_x + 0.15, LAYOUT.goal_x0 - 0.1)   # paddle stays out of the endzone
        r[1] = np.clip(r[1], RAIL_Y + 0.3, RAIL_Y + 0.85)
        r[2] = np.clip(r[2], PUSH_Z - 0.03, 0.7)

        d.ctrl[self.rail_act] = np.clip(r[0], -RAIL_LIM, LAYOUT.goal_x0 - 0.35)   # arm stays out of the endzone

        # IK: tip position + tool axis (wrist_3 +y) pointing straight down
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.tip)
        Jp, Jr = self.jacp[:, self.jv], self.jacr[:, self.jv]
        e_p = r - d.site_xpos[self.tip]
        axis = d.xmat[self.w3].reshape(3, 3)[:, 1]
        e_r = np.cross(axis, [0, 0, -1.0])
        # account for the carriage moving underneath: remove its velocity contribution
        J = np.vstack([Jp, 0.5 * Jr])
        e = np.concatenate([e_p, 0.5 * e_r])
        lam = 0.05
        JJt = J @ J.T + lam ** 2 * np.eye(6)
        Jpinv = J.T @ np.linalg.solve(JJt, np.eye(6))
        q = d.qpos[self.jq]
        dq = Jpinv @ (10.0 * e)
        dq += (np.eye(6) - Jpinv @ J) @ (0.5 * (self.q_nominal - q))
        # gravity compensation: the position servos would otherwise sag under the arm's weight
        sag = d.qfrc_bias[self.jv] / self.kp
        d.ctrl[self.act] = q + np.clip(dq, -2.0, 2.0) * 0.05 + sag
