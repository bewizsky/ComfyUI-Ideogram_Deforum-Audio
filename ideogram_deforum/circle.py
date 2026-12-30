"""A film that runs in circles: its last frames are flown backwards from the first picture and shown in reverse, so the last one leads exactly into the first."""
import numpy as np

from . import picture, schedules
from .flight import fly

MEET = 3                                                                                # frames in which the way out changes over to the way home
MOVES = ("translation_x", "translation_y", "translation_z", "rotation_3d_x", "rotation_3d_y", "rotation_3d_z", "angle")


def way_home(s, curves):
    """The curves of the backwards flight. Its step 0 is the first picture, and step j shows frame max_frames - j of the film."""
    n, turn, steps = s["max_frames"], s["max_frames"] - s["loop"], np.arange(s["loop"] + MEET + 1)
    back = {name: values[np.clip(n - steps, turn, n - 1)].copy() for name, values in curves.items()}
    undo = np.clip(n - steps + 1, turn + 1, n - 1)                                      # the film's move out of the frame that this step arrives at
    for name in MOVES:
        back[name] = -curves[name][undo]
    back["zoom"], back["steer"] = 1 / curves["zoom"][undo], np.zeros(len(steps))
    return back


def circle(model, settings, depth=None, first=None, stills=None, begin=0, before=None, curves=None, start=None):
    """Like flight.fly, for a flight with "loop": yields the way out in order, then the way home from its end. `start` is frame 0, when the flight goes on from a later one."""
    s, planned, _ = schedules.plan(settings)
    curves = curves or planned
    n, turn, out = s["max_frames"], s["max_frames"] - s["loop"], {}
    for t, x in fly(model, settings, depth, first, stills, begin, before, curves):
        if t >= turn:
            break
        start = x if t == 0 else start
        if t < turn - MEET:
            yield t, x
        out[t] = x if t >= turn - MEET else None
    backwards = {k: v for k, v in settings.items() if k not in (*schedules.CURVES, "travel")}      # those are handed over for every single frame
    backwards = {**backwards, "max_frames": s["loop"] + MEET + 1, "palettes": "first", "margin": "auto"}
    for j, x in fly(model, backwards, depth, start, curves=way_home(s, curves), shares=lambda j: schedules.shares(s, min(max(n - j, turn), n - 1))):
        t = n - j
        if j:
            yield t, x if t >= turn else picture.cross(out[t], x, (t - turn + MEET + 1) / (MEET + 1))
