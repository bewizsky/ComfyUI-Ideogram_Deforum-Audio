"""Optical flow, for two of Deforum's settings: `optical_flow_cadence` (the frames between two repaints slide along the flow
instead of only crossing over) and `hybrid_motion: "Optical Flow"` (a video moves the picture the way its own content moves).
Both ideas are the Deforum team's; this is a fresh version of them on OpenCV's DIS flow."""
import cv2
import numpy as np

from . import camera, picture

METHODS = ("DIS UltraFast", "DIS Fast", "DIS Medium", "DIS Fine")
_dis = {}


def _method(name):
    """OpenCV has no fine preset: "DIS Fine" here is the medium one worked out down to single pixels."""
    preset = {"DIS UltraFast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "DIS Fast": cv2.DISOPTICAL_FLOW_PRESET_FAST}.get(name, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis = cv2.DISOpticalFlow_create(preset)
    if name == "DIS Fine":
        dis.setFinestScale(0)
    return dis


def flow(a, b, method="DIS Medium"):
    """For every pixel of a: how far it moved to get to b, in pixels (right, down)."""
    if method not in _dis:
        _dis[method] = _method(method)
    gray = lambda x: x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    return _dis[method].calc(gray(a), gray(b), None)


def fetch(x, f, amount=1.0, border=cv2.BORDER_REFLECT_101, interpolation=cv2.INTER_LINEAR):
    """x with every pixel fetched from `amount` of the way along the flow f."""
    h, w = f.shape[:2]
    column, row = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(x, column + amount * f[..., 0], row + amount * f[..., 1], interpolation, borderMode=border)


def between(a, b, share, method="DIS Medium"):
    """The picture `share` of the way from a to b. Both are first carried along the flow between them to where things are
    at that moment, then they cross over, so that what moves slides instead of fading out in one place and in at another."""
    if share >= 1:
        return b
    forward, back = flow(a, b, method), flow(b, a, method)
    return picture.cross(fetch(a, back, share), fetch(b, forward, 1 - share), share)


class Video:
    """The frames of a video that drives the motion, fitted to the picture (its middle is cut to the format) and given the margins."""

    def __init__(self, path, w, h, margins):
        """`path` is a video file, or the frames themselves (RGB, uint8), as ComfyUI hands them over."""
        left, right, top, bottom = margins
        self.frames = []
        for frame in self.read(path) if isinstance(path, (str, bytes)) or hasattr(path, "__fspath__") else path:
            frame = picture.fit(np.ascontiguousarray(frame), w, h)
            self.frames.append(cv2.copyMakeBorder(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), top, bottom, left, right, cv2.BORDER_REPLICATE))
        if not self.frames:
            raise ValueError(f"no frames could be read from {path}")
        self.flows = {}

    @staticmethod
    def read(path):
        capture = cv2.VideoCapture(str(path))
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def __getitem__(self, t):
        return self.frames[t % len(self.frames)]                                       # a shorter video starts again

    def move(self, t, method="DIS Medium", border="reflect"):
        """The step from frame t-1 to frame t: every pixel is fetched from where the video says it was a frame earlier."""
        if t not in self.flows:
            self.flows = {t: flow(self[t], self[t - 1], method)}                       # for every pixel of t: where it was in t-1
        back = self.flows[t]
        return camera.Move(
            lambda im: fetch(im, back, border=camera.BORDER[border], interpolation=cv2.INTER_LANCZOS4),
            lambda mask: (fetch(mask, back, border=cv2.BORDER_CONSTANT) > 0.98).astype(np.float32))


def then(first, second):
    """One move after the other."""
    return camera.Move(lambda im: second.picture(first.picture(im)), lambda mask: second.painted(first.painted(mask)))
