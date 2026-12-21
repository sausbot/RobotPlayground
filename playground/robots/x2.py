"""Skydio X2 quadrotor with a ball-pushing bumper.

Low level: velocity -> attitude -> per-motor thrust (geometric controller + mixer).
Flies at a fixed low altitude so the bumper sits at ball height.
"""
import mujoco
import numpy as np

from .. import paths
from ..arena import LAYOUT, PUSHER
from ..autopilot import push_plan
from .base import Robot, quat_yaw, wrap, yaw_of

G = 9.81


class X2(Robot):
    label = "X2 drone"
    follow_name = "x2"
    description = "Skydio X2 - cascaded flight controller"
    start_xy = (-2.0, 0.0)
    approach = 0.45
    cmd_limits = np.array([1.2, 0.6, 1.5])
    cmd_step = np.array([0.15, 0.0, 0.25])
    fly_z = LAYOUT.ball_r + 0.13      # bumper centre ends up at ball-centre height

    def build_spec(self):
        spec = mujoco.MjSpec.from_file(str(paths.X2_XML))
        for key in list(spec.keys):
            spec.delete(key)
        body = spec.body("x2")
        body.add_geom(name="bumper", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -0.13],
                      size=[0.16, 0.05, 0], mass=0.05, rgba=[0.9, 0.2, 0.2, 0.9], group=1, **PUSHER)
        body.add_geom(name="bumper_strut", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -0.06],
                      size=[0.015, 0.05, 0], mass=0.01, rgba=[0.3, 0.3, 0.3, 1], group=1,
                      contype=0, conaffinity=0)
        return spec

    def configure(self, m):
        m.opt.timestep = 0.004

    def bind(self, m, d):
        j = next(i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
                 and m.body(m.jnt_bodyid[i]).name == "x2")
        self.q, self.v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.body = m.body("x2").id
        self.act = np.array([m.actuator(f"thrust{i}").id for i in range(1, 5)])
        self.mass = m.body_subtreemass[self.body]
        self.inertia = m.body_inertia[self.body].copy()
        self.fmax = m.actuator_ctrlrange[self.act, 1]
        # Mixer: [total thrust, tau_x, tau_y, tau_z] = A @ motor forces (body frame, about COM)
        com = m.body_ipos[self.body]
        A = np.zeros((4, 4))
        for k, a in enumerate(self.act):
            r = m.site_pos[m.actuator_trnid[a, 0]] - com
            A[:, k] = [1, r[1], -r[0], m.actuator_gear[a, 5]]
        self.mix = np.linalg.inv(A)

    def reset(self, m, d):
        d.qpos[self.q:self.q + 3] = [*self.start_xy, self.fly_z]
        d.qpos[self.q + 3:self.q + 7] = quat_yaw(self.start_yaw)
        d.qvel[self.v:self.v + 6] = 0
        self.cmd[:] = 0
        self.yaw_ref = self.start_yaw
        self.world_vel = None   # autopilot sets a world-frame velocity instead of cmd

    def pose(self, d):
        q = d.qpos[self.q:self.q + 7]
        return q[:2].copy(), yaw_of(q[3:7])

    def fallen(self, d):
        R = d.xmat[self.body].reshape(3, 3)
        return R[2, 2] < 0.3 and d.qpos[self.q + 2] < 0.15

    def on_key(self, key):
        self.world_vel = None
        return super().on_key(key)

    def auto(self, m, d, ball_xy, goal_xy):
        xy, _ = self.pose(d)
        target, self.phase = push_plan(xy, ball_xy, goal_xy, self.approach, front=0.2)
        v = 2.0 * (target - xy)
        speed = np.linalg.norm(v)
        vmax = 0.9 if self.phase == "push" else 1.2
        self.world_vel = v * min(1.0, vmax / max(speed, 1e-6))

    def control(self, m, d):
        dt = m.opt.timestep
        p = d.qpos[self.q:self.q + 3]
        vel = d.qvel[self.v:self.v + 3]          # free joint linear velocity is world-frame
        w = d.qvel[self.v + 3:self.v + 6]        # angular velocity is body-frame
        R = d.xmat[self.body].reshape(3, 3)
        yaw = yaw_of(d.qpos[self.q + 3:self.q + 7])

        if self.world_vel is not None:
            v_des = self.world_vel
        else:  # manual: body-frame forward speed + yaw rate
            self.yaw_ref = wrap(self.yaw_ref + self.cmd[2] * dt)
            v_des = self.cmd[0] * np.array([np.cos(yaw), np.sin(yaw)])

        a = np.zeros(3)
        a[:2] = np.clip(3.0 * (v_des - vel[:2]), -4, 4)
        a[2] = 8.0 * (self.fly_z - p[2]) - 5.0 * vel[2]
        F = self.mass * (a + [0, 0, G])

        # Desired attitude: body z along F, heading yaw_ref
        zb = F / np.linalg.norm(F)
        xc = np.array([np.cos(self.yaw_ref), np.sin(self.yaw_ref), 0])
        yb = np.cross(zb, xc)
        yb /= np.linalg.norm(yb)
        Rd = np.column_stack([np.cross(yb, zb), yb, zb])
        E = 0.5 * (Rd.T @ R - R.T @ Rd)
        e_R = np.array([E[2, 1], E[0, 2], E[1, 0]])
        tau = self.inertia * (-80.0 * e_R - 14.0 * w)

        thrust = F @ R[:, 2]
        f = self.mix @ np.array([thrust, *tau])
        d.ctrl[self.act] = np.clip(f, 0, self.fmax)

    def cmd_text(self):
        return f"fwd {self.cmd[0]:+.1f} m/s  yaw {self.cmd[2]:+.1f} rad/s"
