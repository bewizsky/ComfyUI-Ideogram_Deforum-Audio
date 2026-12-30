"""Moving a picture the way Deforum's camera does, and knowing which parts of the result were never painted."""
import math

import cv2
import numpy as np

BORDER = {"replicate": cv2.BORDER_REPLICATE, "wrap": cv2.BORDER_WRAP, "reflect": cv2.BORDER_REFLECT_101}


class Move:
    """One camera step. `picture(im)` moves a picture, `painted(mask)` moves the map of what has been painted (beyond the edge: nothing)."""

    def __init__(self, picture, painted):
        self.picture, self.painted = picture, painted


def move_2d(curves, t, w, h, carry, border="reflect"):
    """Turn and scale about the centre, then shift: Deforum's 2D matrix.

    A pure shift is done in whole pixels and the rest is carried over to the next frame (`carry`), so it costs no sharpness at all."""
    tx, ty, angle, zoom = (float(curves[name][t]) for name in ("translation_x", "translation_y", "angle", "zoom"))
    only_shift = angle == 0 and zoom == 1
    if only_shift:
        tx, ty = tx + carry[0], ty + carry[1]
        carry[:] = [tx - round(tx), ty - round(ty)]
        tx, ty = round(tx), round(ty)
    centre = (w * curves["transform_center_x"][t], h * curves["transform_center_y"][t])
    matrix = np.vstack([cv2.getRotationMatrix2D(centre, angle, zoom), [0, 0, 1]]) @ np.float64([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
    sharp, soft = (cv2.INTER_NEAREST, cv2.INTER_NEAREST) if only_shift else (cv2.INTER_LANCZOS4, cv2.INTER_LINEAR)
    return Move(
        lambda im: cv2.warpPerspective(im, matrix, (w, h), flags=sharp, borderMode=BORDER[border]),
        lambda mask: (cv2.warpPerspective(mask, matrix, (w, h), flags=soft, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.98).astype(np.float32))


def rotation(rx, ry, rz):
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return x @ y @ z


def displacement(curves, t, near, w, h, part=(1.0, 1.0)):
    """How far every pixel travels (in pixels, right and down) and how far away it then is, for Deforum's 3D camera.

    `near` is 1 for the closest and 0 for the farthest point, evenly spread; pixels stand at distances 1 to 2. Same numbers as Deforum's own code.
    `part` is the share of the camera's view that this picture shows, when it was cut out of a larger one."""
    y, x = np.meshgrid(np.linspace(-part[1], part[1], h), np.linspace(-part[0], part[0], w), indexing="ij")
    z = 2 - (np.ones_like(x) if near is None else near)
    focal = 1 / math.tan(math.radians(curves["fov_schedule"][t]) / 2)
    shift = np.array([-curves["translation_x"][t], curves["translation_y"][t], -curves["translation_z"][t]]) / 200
    p = np.stack([x, y, z], -1) @ rotation(*(curves[f"rotation_3d_{axis}"][t] for axis in "xyz")) + shift
    dx, dy = focal * (p[..., 0] / p[..., 2] - x / z) * w / part[0] / 2, focal * (p[..., 1] / p[..., 2] - y / z) * h / part[1] / 2
    return dx.astype(np.float32), dy.astype(np.float32), p[..., 2].astype(np.float32)


class Helm:
    """Keeps a flight from running into a wall: turns the camera a little towards the deepest part of the picture. `steer` 0 = pure schedule, 1 = always find the way."""

    def __init__(self):
        self.way = np.zeros(2)

    def turn(self, curves, t, near):
        amount = float(curves["steer"][t])
        if amount <= 0 or near is None:
            return
        h, w = near.shape
        far = np.clip((0.15 - near) / 0.15, 0, 1)
        x, y = np.linspace(-1, 1, w), np.linspace(-1, 1, h)
        self.way += 0.15 * (np.array([(far.sum(0) * x).sum(), (far.sum(1) * y).sum()]) / max(far.sum(), 1e-6) - self.way)      # calmly: a way that jumps about is not followed
        half = curves["fov_schedule"][t] / 2
        across, down = np.clip(amount * 0.05 * half * self.way, -0.6, 0.6)                # degrees per frame
        curves["rotation_3d_y"][t] += across
        curves["rotation_3d_x"][t] -= down


def move_3d(curves, t, near, w, h, border="reflect", part=(1.0, 1.0)):
    """Deforum looks up each new pixel with the depth of the place it lands on, which pulls the background behind near things out into streaks.

    Here the depth moves first and the nearest thing wins, so near things slide over what is behind them. What then comes into view was never painted."""
    dx, dy, z = displacement(curves, t, near, w, h, part)
    column, row = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    hidden = np.zeros((h, w), bool)
    if near is not None and np.ptp(dx) + np.ptp(dy) > 0.5:
        dx, dy, hidden = carry_depth(dx, dy, z, column, row)
    x, y = column - dx, row - dy
    return Move(
        lambda im: cv2.remap(im, x, y, cv2.INTER_LANCZOS4, borderMode=BORDER[border]),
        lambda mask: ((cv2.remap(mask, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.98) & ~hidden).astype(np.float32))


def carry_depth(dx, dy, z, column, row):
    """The movement seen from where pixels arrive instead of where they start, and the places nothing arrives at."""
    h, w = dx.shape
    i, j = np.rint(column + dx).astype(int).ravel(), np.rint(row + dy).astype(int).ravel()
    inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    order = np.flatnonzero(inside)[np.argsort(-z.ravel()[inside], kind="stable")]      # far first, so that near things land on top
    source = np.full(h * w, -1)
    source[j[order] * w + i[order]] = order
    source = source.reshape(h, w)
    empty = source < 0
    covered = (~empty).astype(np.float32)
    closed = cv2.morphologyEx(covered.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    hidden = ~closed & (cv2.boxFilter(covered, -1, (61, 61)) > 0.2)                    # real gaps, not hairline cracks and not the outside
    dx, dy = (np.where(empty, 0, d.ravel()[np.maximum(source, 0)]).astype(np.float32) for d in (dx, dy))
    for size in (5, 31, 151):                                                          # fill the gaps from their surroundings
        weight = cv2.blur(covered, (size, size))
        fill = empty & (weight > 0.02)
        dx, dy = (np.where(fill, cv2.blur(d * covered, (size, size)) / np.maximum(weight, 1e-3), d).astype(np.float32) for d in (dx, dy))
        covered, empty = np.maximum(covered, fill).astype(np.float32), empty & ~fill
    stretched = np.minimum(np.gradient(column - dx, axis=1), np.gradient(row - dy, axis=0)) < 0.6
    return dx, dy, cv2.dilate((hidden | stretched).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def margins(s, curves):
    """How far beyond the picture to paint on each side (left, right, top, bottom), so that nothing unpainted reaches the picture between two repaints."""
    if s["margin"] != "auto":
        return tuple(s["margin"])
    w, h, n, need = s["W"] // 8, s["H"] // 8, s["max_frames"], np.zeros((s["max_frames"], 4))
    for t in range(1, n):
        if s["animation_mode"] == "3D":
            both = [displacement(curves, t, np.full((h, w), near, np.float32), w, h)[:2] for near in (0, 1)]
        else:
            m = np.vstack([cv2.getRotationMatrix2D((w * curves["transform_center_x"][t], h * curves["transform_center_y"][t]), curves["angle"][t], curves["zoom"][t]), [0, 0, 1]])
            m = m @ np.float64([[1, 0, curves["translation_x"][t] / 8], [0, 1, curves["translation_y"][t] / 8], [0, 0, 1]])
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            both = [(m[0, 0] * x + m[0, 1] * y + m[0, 2] - x, m[1, 0] * x + m[1, 1] * y + m[1, 2] - y)]
        need[t] = np.max([[8 * max(v, 0) for v in (dx[:, 0].max(), -dx[:, -1].min(), dy[0].max(), -dy[-1].min())] for dx, dy in both], axis=0)      # the farthest and the nearest things
    cadence = int(s["diffusion_cadence"])
    per_repaint = np.stack([need[t:t + cadence + 1].sum(0) for t in range(n)]).max(0)
    return tuple(int(min(math.ceil(v * 1.5 / 16) * 16, 192)) if v > 0.5 else 0 for v in per_repaint)
