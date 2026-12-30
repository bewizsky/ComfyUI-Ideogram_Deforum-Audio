"""A finished flight again at full size, painted by the model instead of an upscaler.

The last large picture moves with the same camera, takes over what has changed in the small film, and gets the last steps of the model again.
Its broad shapes are held to the small film, and its texture rides along from picture to picture instead of boiling."""
import cv2
import numpy as np

from . import camera, picture, schedules


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def enlarged(small, w, h):
    """The small picture at the large size: grain taken out first, edges brought back after."""
    calm = cv2.bilateralFilter(small, 5, 14, 1.6)
    x = cv2.resize(calm, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    return np.clip(x + 0.7 * (x - blur(x, 1.6)), 0, 255)


def update(large, wanted, painted=None):
    """The large picture with everything that differs in shape or light taken from the small film."""
    x = large.astype(np.float32)
    difference = blur(np.abs(blur(x, 6) - blur(wanted, 6)).max(2), 6)
    share = np.clip((difference - 14) / 22, 0, 1)
    if painted is not None:
        share = np.maximum(share, blur(cv2.dilate(1 - painted, np.ones((25, 25), np.uint8)), 6))
    return picture.to_bytes(x + (wanted - x) * share[..., None]), float(share.mean())


def enlarge(model, settings, film, depth=None, size=(1088, 1920), first=0, last=None, repaint_from=0.3, curves=None):
    """Yields (frame number, large picture). `film(t)` returns frame t of the finished small flight, `curves` is the camera as it was really flown."""
    s, planned, _ = schedules.plan(settings)
    curves = curves or planned
    left, right, top, bottom = camera.margins(s, curves)
    part = (s["W"] / (s["W"] + left + right), s["H"] / (s["H"] + top + bottom))
    w, h, cadence, carry = *size, int(s["diffusion_cadence"]), [0.0, 0.0]
    last = min(last or s["max_frames"], s["max_frames"])
    if s["animation_mode"] == "2D":
        curves = {**curves, "translation_x": curves["translation_x"] * w / s["W"], "translation_y": curves["translation_y"] * h / s["H"]}

    def move(t):
        if s["animation_mode"] == "2D":
            return camera.move_2d(curves, t, w, h, carry, s["border"])
        near = cv2.resize(depth(film(t - 1)), (w, h), interpolation=cv2.INTER_LINEAR) if depth else None
        return camera.move_3d(curves, t, near, w, h, s["border"], part)

    large = None
    for start in range(first - first % cadence, last, cadence):
        end = min(start + cadence, last) - 1                                            # this frame of the small film is one clean painting, not a mix of two
        wanted, prompts, seed = enlarged(film(end), w, h), schedules.shares(s, start), s["seed"] + start
        if large is None:
            large = model.refine(picture.to_bytes(wanted), picture.to_bytes(wanted), prompts, w, h, 0.2, s["steps"], seed)
            for t in range(start, end + 1):
                yield t, large if t == end else update(large, enlarged(film(t), w, h))[0]
            continue
        painted = np.ones((h, w), np.float32)
        for t in range(start, end + 1):
            step = move(t)
            large, painted = step.picture(large), step.painted(painted)
            if t < end:
                yield t, update(large, enlarged(film(t), w, h), painted)[0]
        large, changed = update(large, wanted, painted)
        large = model.refine(large, picture.to_bytes(wanted), prompts, w, h, repaint_from, s["steps"], seed)
        yield end, large
