"""The same picture as gpu_check.py, painted by ideogram-deforum itself with the same noise. Run with ideogram-deforum's Python
from its repository folder:   python reference_paint.py OUT_DIR   -> OUT_DIR/paint_reference.png, and the difference."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import torch
from PIL import Image

from ideogram_deforum.model import Ideogram

out = Path(sys.argv[1])
job = json.load(open(out / "paint.json"))
noise = torch.load(out / "noise.pt").cuda()
model = Ideogram([job["prompt"]])
model.noise = lambda seed, w, h: noise.clone()
reference = model.paint([(1.0, job["prompt"])], job["W"], job["H"], 12, 7)
Image.fromarray(reference).save(out / "paint_reference.png")
comfy = np.asarray(Image.open(out / "paint_comfy.png")).astype(np.float32)
mse = ((comfy - reference.astype(np.float32)) ** 2).mean()
print(f"PSNR node vs ideogram-deforum: {10 * np.log10(255 ** 2 / mse):.1f} dB (above ~25 dB: the same picture with int8 vs fp8 differences)")
