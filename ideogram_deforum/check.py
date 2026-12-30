"""Reads a flight before it is flown: what it will do, and what will probably go wrong. Takes a second and needs no graphics card."""
import json
import re

import numpy as np

from pathlib import Path

from . import camera, flow, schedules

SECONDS_PER_FRAME = 3.4                                                                 # measured: RTX 4090, 576x1024, 12 steps, cadence 2


def errors(settings):
    """Things that make a flight impossible."""
    try:
        s, found = schedules.complete(settings), []
    except (TypeError, ValueError) as problem:
        return [f"one of {', '.join(schedules.NUMBERS)} is not a number: {problem}"]
    for name, allowed in (("animation_mode", ("2D", "3D")), ("border", tuple(camera.BORDER)), ("palettes", ("travel", "first")), ("seed_behavior", ("iter", "fixed")),
                          ("optical_flow_cadence", ("None", *flow.METHODS)), ("hybrid_motion", ("None", "Optical Flow")), ("hybrid_flow_method", tuple(flow.METHODS))):
        if s[name] not in allowed:
            found.append(f"{name} is {s[name]!r}, but it can only be {' or '.join(allowed)}")
    if s["hybrid_motion"] != "None":
        if not s["video_init_path"] or not Path(s["video_init_path"]).is_file():
            found.append(f"hybrid_motion needs a video to move with, but video_init_path is {s['video_init_path']!r}")
        if s["loop"]:
            found.append("hybrid_motion and loop cannot be used together yet")
    if s["loop"] and not 16 <= s["loop"] <= s["max_frames"] - 24:
        found.append(f"loop is {s['loop']}, but it has to be between 16 and {s['max_frames'] - 24}: the way home needs some frames, and so does the way out")
    for name in ("W", "H"):
        if s[name] % 16:
            found.append(f"{name} is {s[name]}, but it has to be a multiple of 16")
    if s["margin"] != "auto":
        margin = s["margin"]
        if not isinstance(margin, (list, tuple)) or len(margin) != 4 or (s["W"] + margin[0] + margin[1]) % 16 or (s["H"] + margin[2] + margin[3]) % 16:
            found.append(f"margin is {margin}, but it has to be \"auto\" or four numbers, [left, right, top, bottom], with left + right and top + bottom multiples of 16")
    if not s["prompts"] or not all(str(text).strip() for text in s["prompts"].values()):
        found.append('prompts needs at least one prompt, and none of them can be empty: {"0": "a forest path ..."}')
    for name in schedules.CURVES:
        try:
            schedules.series(s[name], s["max_frames"], s["seed"])
        except Exception as problem:
            found.append(f"{name}: {problem}")
    return found


def warnings(settings):
    """Things that work, but are probably not meant."""
    s, curves, ignored = schedules.plan(settings)
    found, last, keys = [], s["max_frames"] - 1, sorted(s["prompts"])
    if ignored:
        found.append(f"not used by this version: {', '.join(ignored)}")
    if keys[-1] > last:
        found.append(f"the prompt at frame {keys[-1]} is never reached, the flight ends at frame {last}")
    for before, after in zip(keys, keys[1:]):
        if after - before < s["travel"][after]:
            found.append(f"travel is {s['travel'][after]:g} frames, but there are only {after - before} between the prompts at {before} and {after}")
        if after <= last - s["loop"] and curves["strength_schedule"][max(after - round(s["travel"][after] / 2), 0)] > 0.55:
            found.append(f"strength is {curves['strength_schedule'][max(after - round(s['travel'][after] / 2), 0)]:.2f} while the prompt of frame {after} comes in: the old place may not let go. 0.3 to 0.4 works better there")
    for name in schedules.CURVES:
        steps = sorted(schedules.keyframes(s[name], t=0, max_f=last, s=s["seed"]).items()) if isinstance(s[name], str) else []
        for (a, value), (b, following) in zip(steps, steps[1:]):
            plain = lambda text: re.fullmatch(r"\s*[-+]?[\d.]+\s*", text)
            if b <= last and plain(value) and not plain(following) and b - a > 1 and abs(curves[name][b] - curves[name][a]) > 1e-3:
                found.append(f"{name} ramps from {curves[name][a]:g} at frame {a} to {curves[name][b]:g} at frame {b}. To hold it until the formula starts, add {b - 1}:({value.strip()})")
    tilt = np.abs(np.cumsum(curves["rotation_3d_z"] + curves["angle"])).max()
    turn = np.abs(np.cumsum(curves["rotation_3d_y"])).max()
    if tilt > 45:
        found.append(f"the picture ends up tilted by {tilt:.0f} degrees. A roll that swings back, like 0.4*cos(t/60), stays level on average")
    if s["animation_mode"] == "3D" and turn > 60 and curves["steer"].max() <= 0:
        found.append(f"the camera turns by {turn:.0f} degrees. With steer at 0 it may fly into a wall")
    return found


def summary(settings):
    s, curves, _ = schedules.plan(settings)

    def say(text):
        try:
            return json.loads(text)["high_level_description"]
        except (ValueError, KeyError, TypeError):
            return text

    lines = [f"{s['max_frames']} frames, {s['max_frames'] / s['fps']:.1f} s at {s['fps']} fps, {s['W']}x{s['H']}, {s['animation_mode']}"]
    lines += [f"  frame {key:>4}: {say(text)[:100]}{'...' if len(say(text)) > 100 else ''}" for key, text in sorted(s["prompts"].items())]
    moves = [name for name in ("translation_x", "translation_y", "translation_z", "zoom", "angle", "rotation_3d_x", "rotation_3d_y", "rotation_3d_z", "steer") if np.ptp(curves[name]) or curves[name][0] != (name == "zoom")]
    lines += [f"  {name}: {curves[name].min():g} to {curves[name].max():g}" for name in moves]
    lines += [f"  the last {s['loop']} frames lead back to the first picture"] * bool(s["loop"])
    minutes = s["max_frames"] * SECONDS_PER_FRAME * s["W"] * s["H"] / (576 * 1024) * s["steps"] / 12 * 2 / s["diffusion_cadence"] / 60
    return lines + [f"about {max(1, round(minutes))} min on an RTX 4090, after about a minute of loading"]
