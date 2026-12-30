"""How near every pixel is, from Depth Anything V2 Small (Apache-2.0)."""
import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

WEIGHTS = "depth-anything/Depth-Anything-V2-Small-hf"


def even(depth):
    """Depths spread evenly between 0 (far) and 1 (near), the way Deforum prepares them: every distance gets its share of the movement."""
    depth = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
    count, edges = np.histogram(depth, 1024, (0, 1))
    return np.interp(depth, edges[:-1], count.cumsum() / count.sum()).astype(np.float32)


class Depth:
    def __init__(self):
        self.prepare, self.net = AutoImageProcessor.from_pretrained(WEIGHTS), AutoModelForDepthEstimation.from_pretrained(WEIGHTS).cuda().eval()

    @torch.inference_mode()
    def __call__(self, picture):
        inputs = {name: x.cuda() for name, x in self.prepare(images=picture, return_tensors="pt").items()}
        depth = self.net(**inputs).predicted_depth[0].float().cpu().numpy()
        depth = cv2.resize(depth, (picture.shape[1], picture.shape[0]), interpolation=cv2.INTER_CUBIC)
        return even(cv2.GaussianBlur(cv2.dilate(depth, np.ones((7, 7), np.uint8)), (0, 0), 1.5))      # a slightly generous outline, so that the edges of near things travel with them
