"""The arena: a walled box with a ball and a goal zone, added to any robot's spec.

Collision bits (contype/conaffinity) are chosen so every robot interacts correctly:
  floor  1/0  - collides with anything whose conaffinity has bit 1 (feet, bodies, ball)
  walls  3/3  - collide with robots and the ball
  ball   3/3  - collides with floor, walls, robot bodies and "pusher" geoms
  pusher 2/2  - robot-mounted bumpers: hit the ball and walls but never the floor
  robot  +4   - every colliding robot geom also gets bit 4 in its conaffinity
  barrier 4/0 - invisible wall on the goal line: stops robots (bit 4), lets the ball through
"""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ArenaLayout:
    half_x: float = 3.0
    half_y: float = 1.75
    wall_h: float = 0.35
    wall_t: float = 0.05
    ball_r: float = 0.14
    ball_mass: float = 0.35
    goal_x0: float = 2.3      # endzone spans x in [goal_x0, half_x], full width

    @property
    def goal_center(self):
        return np.array([(self.goal_x0 + self.half_x) / 2, 0.0])


LAYOUT = ArenaLayout()

PUSHER = dict(contype=2, conaffinity=2)
ROBOT_BIT = 4


def add_arena(spec: mujoco.MjSpec, floor_friction=(1.0, 0.005, 0.0001), L: ArenaLayout = LAYOUT):
    # Tag the robot's colliding geoms (everything in the spec so far) so the barrier stops them.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.conaffinity |= ROBOT_BIT

    # Light, sky and floor. Shadows are off: they are expensive under WSL's software renderer.
    for light in spec.lights:
        light.castshadow = False
    spec.visual.quality.shadowsize = 0
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]

    spec.add_texture(name="rp_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.35, 0.45, 0.6], rgb2=[0.05, 0.05, 0.1], width=256, height=256)
    spec.add_texture(name="rp_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.15, 0.25, 0.35], markrgb=[0.6, 0.6, 0.6],
                     width=256, height=256)
    mat = spec.add_material(name="rp_floor", texuniform=True, texrepeat=[2, 2], reflectance=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "rp_grid"

    wb = spec.worldbody
    wb.add_light(name="rp_sun", pos=[0, 0, 5], dir=[0.2, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.7, 0.7, 0.7], castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[L.half_x + 1, L.half_y + 1, 0.05],
                material="rp_floor", contype=1, conaffinity=0, priority=1, condim=3,
                friction=list(floor_friction))

    # Walls
    wall = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=3, conaffinity=3, rgba=[0.75, 0.75, 0.8, 1])
    h, t = L.wall_h / 2, L.wall_t / 2
    for name, pos, size in [
        ("wall_px", [L.half_x + t, 0, h], [t, L.half_y + 2 * t, h]),
        ("wall_nx", [-L.half_x - t, 0, h], [t, L.half_y + 2 * t, h]),
        ("wall_py", [0, L.half_y + t, h], [L.half_x, t, h]),
        ("wall_ny", [0, -L.half_y - t, h], [L.half_x, t, h]),
    ]:
        wb.add_geom(name=name, pos=pos, size=size, **wall)

    # Endzone: a painted strip across the full width at the +x end, with a white goal line.
    # An invisible robot-only barrier on the line keeps robots out; the ball passes through.
    gx = (L.goal_x0 + L.half_x) / 2
    depth = (L.half_x - L.goal_x0) / 2
    vis = dict(contype=0, conaffinity=0)
    wb.add_geom(name="endzone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[gx, 0, 0.002],
                size=[depth, L.half_y, 0.002], rgba=[0.1, 0.8, 0.3, 0.45], **vis)
    wb.add_geom(name="goal_line", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[L.goal_x0, 0, 0.003],
                size=[0.025, L.half_y, 0.002], rgba=[1, 1, 1, 0.9], **vis)
    wb.add_geom(name="robot_barrier", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[L.goal_x0 + 0.02, 0, 0.75],
                size=[0.02, L.half_y, 0.75], rgba=[0, 0, 0, 0], group=3,
                contype=ROBOT_BIT, conaffinity=0)
    # Centre line
    wb.add_geom(name="centre_line", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.001],
                size=[0.01, L.half_y, 0.001], rgba=[1, 1, 1, 0.4], **vis)

    # Ball (added last so its qpos comes after the robot's)
    ball = wb.add_body(name="ball", pos=[0, 0, L.ball_r])
    ball.add_freejoint(name="ball_joint")
    ball.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[L.ball_r, 0, 0],
                  mass=L.ball_mass, rgba=[1.0, 0.45, 0.05, 1], contype=3, conaffinity=3, condim=3,
                  friction=[0.8, 0.005, 0.0001])
    return spec


def ball_qadr(m: mujoco.MjModel):
    j = m.joint("ball_joint")
    return int(j.qposadr[0]), int(j.dofadr[0])
