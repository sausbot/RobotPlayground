"""Headless check: run each robot on autopilot and report goals, falls and speed.

    python -m playground.selftest [--seconds 60] [robot ...]
"""
import argparse
import time

from .robots import ROBOTS
from .sim import Session


def run(key, seconds, seed=0):
    s = Session(seed)
    t0 = time.perf_counter()
    s.switch(key)
    build = time.perf_counter() - t0
    falls, steps_per_tick = 0, max(1, int(0.02 / s.m.opt.timestep))
    t0 = time.perf_counter()
    phases = {}
    while s.d.time < seconds:
        for _ in range(steps_per_tick):
            s.step()
        was = s.fell_at
        s.tick()
        if was is None and s.fell_at is not None:
            falls += 1
        phases[s.robot.phase] = phases.get(s.robot.phase, 0) + 1
    wall = time.perf_counter() - t0
    ref = s.referee
    best = f"{ref.best:.1f}s" if ref.best else "-"
    print(f"{key:5s} goals={ref.score:2d} best={best:>6s} falls={falls} "
          f"rtf={seconds / wall:4.1f}x build={build:.1f}s phases={phases}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("robots", nargs="*", default=list(ROBOTS))
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for k in a.robots:
        run(k, a.seconds, a.seed)
