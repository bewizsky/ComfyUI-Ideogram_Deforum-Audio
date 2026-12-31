"""Deforum's settings: "frame:(value or formula), ..." strings, prompts by frame, and what they mean on every frame."""
import ast
import json
import math
import re

import numpy as np

FUNCTIONS = {name: getattr(np, name) for name in (
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "tanh", "exp", "log", "sqrt", "abs", "floor", "ceil", "where", "minimum", "maximum")}
FUNCTIONS |= {"min": min, "max": max, "pi": math.pi}

DEFAULTS = dict(
    W=576, H=1024, fps=24, max_frames=120, seed=1, animation_mode="3D",
    angle="0:(0)", zoom="0:(1)", translation_x="0:(0)", translation_y="0:(0)", translation_z="0:(0)",
    rotation_3d_x="0:(0)", rotation_3d_y="0:(0)", rotation_3d_z="0:(0)",
    transform_center_x="0:(0.5)", transform_center_y="0:(0.5)", fov_schedule="0:(70)",
    strength_schedule="0:(0.6)", noise_schedule="0:(0.065)", contrast_schedule="0:(1.0)", amount_schedule="0:(0.1)", sigma_schedule="0:(1.0)",
    noise_type="perlin", color_coherence="LAB", diffusion_cadence=2, seed_behavior="iter", border="reflect", steps=12, prompts={0: ""},
    optical_flow_cadence="None", hybrid_motion="None", hybrid_flow_method="DIS Medium", video_init_path="",
    # not in Deforum
    steer="0:(0)", travel=36, travel_strength=0.35, palettes="travel", color_amount="0:(0.6)", margin="auto", reveal=48, torn=0.012, loop=0, reference_lock=0.0)
NUMBERS = ("W", "H", "fps", "max_frames", "seed", "steps", "diffusion_cadence", "loop", "reveal", "torn")
CURVES = [name for name, value in DEFAULTS.items() if isinstance(value, str) and value.startswith("0:(")]


def formula(text, **variables):
    """A number or a formula of t (this frame), max_f (last frame) and s (seed): arithmetic and the functions above, nothing else."""
    tree = ast.parse(text.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda)) or isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"not allowed in a schedule: {text}")
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS and node.id not in variables:
            raise ValueError(f"unknown name '{node.id}' in {text}")
    return float(eval(compile(tree, "schedule", "eval"), {"__builtins__": {}}, {**FUNCTIONS, **variables}))


def keyframes(text, **variables):
    """'0:(0), 30:(5*sin(t/10))' -> {0: '0', 30: '5*sin(t/10)'}. A key can be a formula as well: '"max_f-10":(0)'"""
    keys, rest, between = {}, text.strip(), " \t\r\n,;\"'"
    while rest.strip(between):
        key = re.match(r"""[\s,;"']*([^:"']+?)[\s"']*:[\s"']*\(""", rest)
        if not key:
            raise ValueError(f"cannot read {rest.strip(between)[:40]!r}. A schedule looks like 0:(1), 30:(2.5)")
        depth, end = 1, key.end()
        while depth:
            if end == len(rest):
                raise ValueError(f"a bracket is not closed after {key.group(1)}:(")
            depth += {"(": 1, ")": -1}.get(rest[end], 0)
            end += 1
        keys[int(formula(key.group(1), **variables))] = rest[key.end():end - 1]
        rest = rest[end:]
    if not keys:
        raise ValueError(f"no keyframes in {text!r}")
    return keys


def series(text, frames, seed=0):
    """One value per frame. As in Deforum: straight lines between plain numbers, and a formula is worked out on every frame until the next key."""
    if isinstance(text, (int, float)):
        return np.full(frames, float(text))
    keys, values, current = keyframes(text, t=0, max_f=frames - 1, s=seed), np.full(frames, np.nan), "0"
    for t in range(frames):
        current = keys.get(t, current)
        is_number = re.fullmatch(r"\s*[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?\s*", current, re.I)
        if t in keys or not is_number:
            values[t] = formula(current, t=t, max_f=frames - 1, s=seed)
    known = np.flatnonzero(~np.isnan(values))
    if not len(known):
        raise ValueError(f"the first key, {min(keys)}, comes after the last frame, {frames - 1}")
    return np.interp(np.arange(frames), known, values[known])


def wording(prompt):
    """A prompt as the model gets it: a sentence without Deforum's `--neg` part, or one of Ideogram's structured captions."""
    return prompt.split("--neg")[0].strip() if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))


def complete(settings):
    """Settings with defaults filled in. Deforum's files hold some of the plain numbers as text."""
    s = {**DEFAULTS, **{k: v for k, v in settings.items() if k in DEFAULTS}}
    return {k: float(v) if "." in str(v) else int(v) for k, v in s.items() if k in NUMBERS} | {k: v for k, v in s.items() if k not in NUMBERS}


def plan(settings):
    """Settings with defaults filled in, and every curve as one number per frame. Settings this version does not know are returned by name."""
    s = complete(settings)
    s["prompts"] = {int(formula(str(f), t=0, max_f=s["max_frames"] - 1, s=s["seed"])): wording(text) for f, text in s["prompts"].items()}
    travel = series(s["travel"], s["max_frames"], s["seed"])                            # one number for all, or a schedule: what it says at a prompt's key counts for that prompt
    s["travel"] = {key: float(travel[min(key, s["max_frames"] - 1)]) for key in s["prompts"]}
    curves = {name: series(s[name], s["max_frames"], s["seed"]) for name in CURVES}
    if s["travel_strength"] is not None and np.ptp(curves["strength_schedule"]) == 0:
        curves["strength_schedule"] = loosened(curves["strength_schedule"], s)
    return s, curves, sorted(k for k in settings if k not in DEFAULTS and not k.startswith("$"))


def loosened(strength, s):
    """One strength for the whole flight, lowered to `travel_strength` while a new prompt comes in: a place has to let go before it can become another."""
    for key in sorted(s["prompts"])[1:]:
        travel = max(s["travel"][key], 1)
        ease = travel / 3
        dip = np.interp(np.arange(len(strength)), [key - travel, key - travel + ease, key - ease / 2, key + ease / 2], [1, 0, 0, 1])
        strength = np.minimum(strength, s["travel_strength"] + (strength - s["travel_strength"]) * dip)
    return strength


def shares(s, t):
    """[(share, prompt)] on frame t. A new prompt starts to come in `travel` frames before its key and is alone from its key on."""
    keys = sorted(s["prompts"])
    here = max((k for k in keys if k <= t), default=keys[0])
    after = next((k for k in keys if k > t), None)
    if after is None or t <= after - s["travel"][after]:
        return [(1.0, s["prompts"][here])]
    u = (t - after) / s["travel"][after] + 1
    u = u * u * (3 - 2 * u)
    return [(1 - u, s["prompts"][here]), (u, s["prompts"][after])]


def start_time(strength):
    """Deforum's strength (how much of the last frame survives) on Ideogram's clock, where 0 is noise and 1 is the finished picture.

    A flow model decides the layout very early, so the two scales do not match one to one: 0.5 -> 0.20, 0.65 -> 0.28, 0.8 -> 0.40."""
    return float(np.clip(0.06 * math.exp(2.37 * strength), 0.05, 0.75))
