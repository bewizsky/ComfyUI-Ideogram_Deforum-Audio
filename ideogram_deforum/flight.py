"""The loop."""
import cv2
import numpy as np

from . import camera, flow, picture, schedules


def fly(model, settings, depth=None, first=None, stills=None, begin=0, before=None, curves=None, shares=None):
    """Yields (frame number, picture) for a whole flight.

    `depth` is needed for 3D. `first` is a picture to start from. `stills` = {prompt: picture} gives every prompt its own colours, which then travel along with it.
    To go on with a flight: `begin` is the next frame and `before` the picture just before it. `curves` (from schedules.plan) is changed where the flight is steered.
    `shares(frame)` says which prompts count on a frame, if not those of the settings."""
    s, planned, _ = schedules.plan(settings)
    curves, shares = curves or planned, shares or (lambda t: schedules.shares(s, t))
    left, right, top, bottom = camera.margins(s, curves)
    w, h, frames, cadence, three = s["W"] + left + right, s["H"] + top + bottom, s["max_frames"], int(s["diffusion_cadence"]), s["animation_mode"] == "3D"
    seen = lambda x: x[top:h - bottom, left:w - right]
    video = flow.Video(s["video_init_path"], s["W"], s["H"], (left, right, top, bottom)) if s["hybrid_motion"] == "Optical Flow" else None
    cross = picture.cross if s["optical_flow_cadence"] == "None" else lambda a, b, share: flow.between(a, b, share, s["optical_flow_cadence"])
    palettes = {prompt: picture.palette(still) for prompt, still in (stills or {}).items()}
    colours = shown = old = None
    painted, carry, helm = np.ones((h, w), np.float32), [0.0, 0.0], camera.Helm()

    def with_margins(x):
        return cv2.copyMakeBorder(picture.fit(x, s["W"], s["H"]), top, bottom, left, right, camera.BORDER[s["border"]])

    if first is not None or before is not None:                                        # a picture from outside has no margins yet: they will be painted
        painted = cv2.copyMakeBorder(np.ones((s["H"], s["W"]), np.float32), top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    if before is not None:
        shown = with_margins(before)
    reference_lock = float(np.clip(s.get("reference_lock", 0.0), 0.0, 1.0))
    reference = with_margins(first) if first is not None and reference_lock else None

    def move(t, view):
        if three:
            near = depth(view) if depth else None
            helm.turn(curves, t, near)
            step = camera.move_3d(curves, t, near, w, h, s["border"])
        else:
            step = camera.move_2d(curves, t, w, h, carry, s["border"])
        return step if video is None else flow.then(video.move(t, s["hybrid_flow_method"], s["border"]), step)

    def recolour(x, t):
        return x if colours is None else picture.match(x, colours, curves["color_amount"][t])

    for start in range(begin, frames, cadence):
        prompts, seed = shares(start), s["seed"] + (start // cadence if s["seed_behavior"] == "iter" else 0)
        if palettes:
            colours = sum(share * palettes[prompt] for share, prompt in prompts)
        if shown is None:
            new = with_margins(first) if first is not None else model.paint(prompts, w, h, s["steps"], seed)
        else:
            step = move(start, shown)
            painted, old = step.painted(painted), step.picture(old) if old is not None else None
            x = recolour(step.picture(shown), start)
            if reference is not None:
                x = picture.to_bytes((1-reference_lock)*x.astype(np.float32)+reference_lock*reference.astype(np.float32))
            x = picture.to_bytes(x * curves["contrast_schedule"][start])
            x = picture.sharpen(x, curves["amount_schedule"][start], curves["sigma_schedule"][start])
            x = picture.add_noise(x, curves["noise_schedule"][start], seed, s["noise_type"])
            unknown = 1 - painted if needs_inventing(1 - painted, seen, (left, right, top, bottom), s) else None
            new = recolour(model.repaint(x, prompts, w, h, schedules.start_time(curves["strength_schedule"][start]), s["steps"], seed, unknown), start)
            if reference is not None:
                share=.70*reference_lock
                new = picture.to_bytes((1-share)*new.astype(np.float32)+share*reference.astype(np.float32))
            if unknown is not None:
                painted[:] = 1
        if colours is None and s["color_coherence"] != "None":
            colours = picture.palette(new)
        for t in range(start, min(start + cadence, frames)):
            if t > start:
                step = move(t, new)
                painted, new = step.painted(painted), step.picture(new)
                old = step.picture(old) if old is not None else None
            shown = new if old is None else cross(old, new, (t - start + 1) / cadence)
            yield t, seen(shown)
        old = new


def needs_inventing(unknown, seen, margins, s):
    """Uncovered places are filled when a margin has run `reveal` pixels deep, or when more than the share `torn` of the picture itself is open."""
    left, right, top, bottom = margins
    h, w = unknown.shape
    depth_of = lambda strip: float(np.median(strip.sum(1))) if strip.size else 0.0
    deepest = max(depth_of(unknown[:, :left]), depth_of(unknown[:, w - right:]), depth_of(unknown[:top].T), depth_of(unknown[h - bottom:].T))
    return deepest >= s["reveal"] or seen(unknown).mean() > s["torn"]
