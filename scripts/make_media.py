"""Render README media: a GIF of each robot scoring its first goal.

    MUJOCO_GL=egl .venv/bin/python scripts/make_media.py [robot ...]

Writes docs/media/<robot>.gif.
"""
import os
import pathlib
import sys
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from playground.robots import ROBOTS  # noqa: E402
from playground.sim import Session  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "media"
GIF_W, GIF_H, FPS = 480, 270, 12
MAX_S = 30.0
SEEDS = range(8)

def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label(img, text, sub=None):
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 34 if sub is None else 52], fill=(10, 14, 20))
    draw.text((12, 8), text, fill=(240, 240, 240), font=font(18))
    if sub:
        draw.text((12, 32), sub, fill=(150, 160, 175), font=font(13))
    return img


def session(key, seed):
    s = Session(seed)
    s.switch(key)
    return s


def first_goal_time(key, seed):
    s = session(key, seed)
    n = max(1, int(0.02 / s.m.opt.timestep))
    while s.d.time < MAX_S:
        for _ in range(n):
            s.step()
        if s.referee.update(s.d, s.robot.ball_y_range):
            return s.d.time
        s.tick()
    return None


def record(key, seed):
    s = session(key, seed)
    m, d = s.m, s.d
    r = mujoco.Renderer(m, GIF_H, GIF_W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.6, 100, -32
    look = None
    frames, next_frame, goal_t = [], 0.0, None
    follow = s.robot.follow_body(m)
    while d.time < MAX_S and (goal_t is None or d.time < goal_t + 1.5):
        s.step()
        if goal_t is None and s.referee.update(d, s.robot.ball_y_range):
            goal_t = d.time
        if d.time >= next_frame:
            target = 0.5 * (d.xpos[follow][:2] + s.referee.ball_xy(d))
            look = target if look is None else 0.85 * look + 0.15 * target
            cam.lookat[:] = [*look, 0.25]
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            status = f"GOAL!  {goal_t:.1f}s" if goal_t else f"{d.time:4.1f}s   {s.robot.phase}"
            frames.append(label(img, s.robot.label, status))
            next_frame += 1 / FPS
    r.close()
    return frames, goal_t


def save_gif(frames, path):
    pal = [f.convert("RGB").quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
           for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / FPS), loop=0,
                optimize=True, disposal=2)


def main(keys):
    OUT.mkdir(parents=True, exist_ok=True)
    for key in keys:
        times = {seed: first_goal_time(key, seed) for seed in SEEDS}
        best = min((t, seed) for seed, t in times.items() if t is not None)
        frames, goal_t = record(key, best[1])
        save_gif(frames, OUT / f"{key}.gif")
        size = (OUT / f"{key}.gif").stat().st_size / 1e6
        print(f"{key:5s} seed {best[1]} goal at {goal_t:.1f}s -> {len(frames)} frames, {size:.1f} MB")



if __name__ == "__main__":
    main(sys.argv[1:] or list(ROBOTS))
