"""Web front end: Python runs the simulation, the browser renders it with three.js.

    python -m playground.server [--port 8000] [--robot g1]

Then open http://localhost:8000 (works from the Windows browser under WSL2).

Protocol (one WebSocket at /ws, shared by every connected browser):
  server -> client  text   {"type":"scene", ...}     after connect and on robot switch
                    text   {"type":"status", ...}    ~10 Hz
                    binary Float32Array [sim_time, (x y z qw qx qy qz) per body 1..nbody-1]
  client -> server  {"type":"switch","robot":k} | {"type":"auto","value":b} | {"type":"pause","value":b}
                    {"type":"reset","what":"ball|robot|all"} | {"type":"key","key":"up|down|left|right|stop"}
Meshes are fetched separately over HTTP: GET /api/mesh/<robot>.bin
"""
import argparse
import asyncio
import json
import logging
import pathlib
import time
import warnings

import mujoco
import numpy as np
from aiohttp import WSMsgType, web

from .arena import LAYOUT
from .robots import ROBOTS
from .robots.base import DOWN, LEFT, RIGHT, SPACE, UP
from .sim import Session

warnings.filterwarnings("ignore", category=FutureWarning)
WEB = pathlib.Path(__file__).resolve().parents[1] / "web"
KEYS = {"up": UP, "down": DOWN, "left": LEFT, "right": RIGHT, "stop": SPACE}
FPS = 60
MAX_SIM_PER_FRAME = 0.05     # if the CPU can't keep up, run slower than real time rather than stall
log = logging.getLogger("playground")


def scene_description(session, key):
    """Everything the browser needs to draw this robot's scene, minus the mesh buffers."""
    m = session.model(key)
    robot = session.robot_instance(key)
    geoms = []
    for i in range(m.ngeom):
        if m.geom_group[i] > 2:          # group 3+ are collision-only shapes
            continue
        rgba = m.geom_rgba[i].copy()
        mat = m.geom_matid[i]
        if mat >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1]):
            rgba = m.mat_rgba[mat]
        if rgba[3] == 0:
            continue
        geoms.append(dict(
            name=m.geom(i).name, body=int(m.geom_bodyid[i]), type=int(m.geom_type[i]),
            size=m.geom_size[i].round(5).tolist(), pos=m.geom_pos[i].round(5).tolist(),
            quat=m.geom_quat[i].round(6).tolist(), rgba=[round(float(c), 3) for c in rgba],
            mesh=int(m.geom_dataid[i]) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH else -1,
        ))
    meshes = [dict(vadr=int(m.mesh_vertadr[k]), vnum=int(m.mesh_vertnum[k]),
                   fadr=int(m.mesh_faceadr[k]), fnum=int(m.mesh_facenum[k])) for k in range(m.nmesh)]
    return dict(
        type="scene", robot=key, label=robot.label, description=robot.description,
        keys_help=robot.keys_help, nbody=int(m.nbody), geoms=geoms, meshes=meshes,
        nvert=int(m.nmeshvert), nface=int(m.nmeshface),
        follow_body=int(robot.follow_body(m)),
        arena=dict(half_x=LAYOUT.half_x, half_y=LAYOUT.half_y, goal=LAYOUT.goal_center.tolist()),
        robots=[dict(key=k, label=cls.label, description=cls.description) for k, cls in ROBOTS.items()],
    )


class App:
    def __init__(self, robot):
        self.session = Session()
        t = time.perf_counter()
        self.session.preload()
        log.info("models built in %.1fs", time.perf_counter() - t)
        self.session.switch(robot)
        self.clients: set[web.WebSocketResponse] = set()
        self.paused = False
        self.mesh_cache = {}
        self.rtf = 1.0

    # --- HTTP ------------------------------------------------------------------------
    async def index(self, request):
        return web.FileResponse(WEB / "index.html")

    async def mesh(self, request):
        key = request.match_info["robot"]
        if key not in ROBOTS:
            raise web.HTTPNotFound()
        if key not in self.mesh_cache:
            m = self.session.model(key)
            self.mesh_cache[key] = (m.mesh_vert.astype(np.float32).tobytes()
                                    + m.mesh_face.astype(np.uint32).tobytes())
        return web.Response(body=self.mesh_cache[key], content_type="application/octet-stream",
                            headers={"Cache-Control": "max-age=3600"})

    # --- WebSocket -------------------------------------------------------------------
    async def ws(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.clients.add(ws)
        await ws.send_str(json.dumps(scene_description(self.session, self.session.robot_key)))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await self.handle(json.loads(msg.data))
        finally:
            self.clients.discard(ws)
        return ws

    async def handle(self, msg):
        s, t = self.session, msg.get("type")
        if t == "switch" and msg.get("robot") in ROBOTS and msg["robot"] != s.robot_key:
            s.switch(msg["robot"])
            await self.broadcast(json.dumps(scene_description(s, s.robot_key)))
        elif t == "auto":
            s.auto = bool(msg.get("value"))
            if not s.auto:
                s.robot.cmd[:] = 0
                if hasattr(s.robot, "world_vel"):
                    s.robot.world_vel = None
                if hasattr(s.robot, "auto_goal"):
                    s.robot.auto_goal = None
        elif t == "pause":
            self.paused = bool(msg.get("value"))
        elif t == "reset":
            {"ball": s.reset_ball, "robot": s.reset_robot, "all": s.reset_all}.get(msg.get("what"), lambda: None)()
        elif t == "key" and msg.get("key") in KEYS:
            if s.auto:   # driving by hand takes over from the autopilot
                await self.handle({"type": "auto", "value": False})
            s.robot.on_key(KEYS[msg["key"]])

    async def broadcast(self, data):
        dead = []
        for ws in self.clients:
            try:
                if isinstance(data, bytes):
                    await ws.send_bytes(data)
                else:
                    await ws.send_str(data)
            except ConnectionError:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def status(self):
        s, r = self.session, self.session.referee
        return json.dumps(dict(
            type="status", robot=s.robot_key, auto=s.auto, paused=self.paused,
            score=r.score, best=r.best, last=r.last_time, elapsed=r.elapsed(s.d),
            message=r.message, phase=s.robot.phase if s.auto else "manual",
            cmd=s.robot.cmd_text(), rtf=round(self.rtf, 2), time=round(s.d.time, 2),
        ))

    # --- simulation loop -------------------------------------------------------------
    async def sim_loop(self):
        last = time.perf_counter()
        debt = 0.0
        next_status = 0.0
        sim_t0, wall_t0 = None, last
        while True:
            frame_start = time.perf_counter()
            s = self.session
            if not self.paused:
                debt = min(debt + frame_start - last, MAX_SIM_PER_FRAME)
                dt = s.m.opt.timestep
                t_before = s.d.time
                while debt >= dt:
                    s.step()
                    debt -= dt
                s.tick()
                # real-time factor, smoothed
                wall = frame_start - last
                if wall > 0:
                    self.rtf = 0.95 * self.rtf + 0.05 * min(1.0, (s.d.time - t_before) / wall)
            last = frame_start

            if self.clients:
                d = s.d
                poses = np.concatenate([d.xpos[1:], d.xquat[1:]], axis=1).astype(np.float32)
                await self.broadcast(np.concatenate([[np.float32(d.time)], poses.ravel()]).astype(np.float32).tobytes())
                if frame_start >= next_status:
                    await self.broadcast(self.status())
                    next_status = frame_start + 0.1

            await asyncio.sleep(max(0.0, 1 / FPS - (time.perf_counter() - frame_start)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--robot", default="g1", choices=list(ROBOTS))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)

    app = App(a.robot)
    web_app = web.Application()
    web_app.router.add_get("/", app.index)
    web_app.router.add_get("/ws", app.ws)
    web_app.router.add_get("/api/mesh/{robot}.bin", app.mesh)
    web_app.router.add_static("/static/", WEB)

    async def start_loop(_):
        web_app["sim"] = asyncio.create_task(app.sim_loop())

    web_app.on_startup.append(start_loop)
    log.info("RobotPlayground running - open http://localhost:%d in your browser", a.port)
    web.run_app(web_app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
