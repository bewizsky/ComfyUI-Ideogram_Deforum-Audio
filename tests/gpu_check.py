"""GPU check outside the ComfyUI server, with ComfyUI as a library. Run with ComfyUI's Python from the ComfyUI folder:

    python C:/code/ComfyUI-Ideogram_Deforum/tests/gpu_check.py OUT_DIR [MOTION_VIDEO]

1. paint: one picture through the node's sampler, saved as paint_comfy.png, plus its noise as noise.pt for the same picture in
   ideogram-deforum (tests/reference_paint.py), to compare.
2. flight: 24 frames driven by a motion video, cadence 4 with optical flow cadence, through the node's execute()."""
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import torch
from PIL import Image

import comfy.sd
import comfy.utils

SHARED = Path(r"C:/Users/groov/AppData/Local/Comfy-Desktop/ComfyUI-Shared/models")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ComfyUI_Ideogram_Deforum", root / "__init__.py", submodule_search_locations=[str(root)])
pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pack
spec.loader.exec_module(pack)
from ComfyUI_Ideogram_Deforum import nodes  # noqa: E402
from ComfyUI_Ideogram_Deforum.comfy_model import ComfyIdeogram  # noqa: E402

start = time.time()
model = comfy.sd.load_diffusion_model(str(SHARED / "diffusion_models/ideogram_4.6_int8_convrot.safetensors"))
clip = comfy.sd.load_clip([str(SHARED / "text_encoders/qwen3vl_8b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(SHARED / "vae/flux2-vae.safetensors")))
print(f"loaded in {time.time() - start:.0f} s")

PROMPT = ("Photograph from a camera flying forward, wide angle, deep perspective towards the middle of the picture, razor sharp, richly detailed, "
          "deep colours, cinematic light. A narrow path through a misty rainforest, giant mossy trees left and right, ferns, golden sunbeams.")
W, H = 576, 1024
painter = ComfyIdeogram(model, clip, vae)

# 1. one picture, with noise ideogram-deforum can use as well: its noise is (1, tokens, 128), row by row over 16x16 pixel tokens
noise = torch.randn((1, W * H // 256, 128), generator=torch.Generator().manual_seed(7))
torch.save(noise, out / "noise.pt")
import comfy.sample  # noqa: E402
original = comfy.sample.prepare_noise
comfy.sample.prepare_noise = lambda latent, seed, *a, **k: noise.reshape(1, H // 16, W // 16, 2, 2, 32).permute(0, 5, 3, 4, 1, 2).reshape(1, 128, H // 16, W // 16).clone()   # tokens (row, col, c) -> ComfyUI latent (c, row, col)
start = time.time()
with torch.inference_mode():
    picture = painter.paint([(1.0, PROMPT)], W, H, 12, 7)
Image.fromarray(picture).save(out / "paint_comfy.png")
comfy.sample.prepare_noise = original
print(f"paint in {time.time() - start:.1f} s")
json.dump({"prompt": PROMPT, "W": W, "H": H}, open(out / "paint.json", "w"))

# 2. a short flight through the node itself
if len(sys.argv) > 2:
    import cv2
    capture, frames = cv2.VideoCapture(sys.argv[2]), []
    while len(frames) < 60:
        ok, f = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    video = torch.from_numpy(np.stack(frames)).float() / 255
    start = time.time()
    result = nodes.IdeogramDeforumFlight.execute(
        model, clip, vae, prompts=nodes.EXAMPLE_PROMPTS, frames=24, width=W, height=H, seed=7, animation_mode="3D", translation_z="0:(6)",
        rotation_3d_z="0:(0)", strength_schedule="0:(0.585)", diffusion_cadence=4, optical_flow_cadence="DIS Medium", steps=12, fps=24.0,
        motion_video=video, camera_off_with_video=True)
    images = result.result[0] if hasattr(result, "result") else result[0]
    print(f"flight: {images.shape[0]} frames in {time.time() - start:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
    (out / "frames").mkdir(exist_ok=True)
    for t, im in enumerate(images):
        Image.fromarray((im.numpy() * 255).round().astype(np.uint8)).save(out / "frames" / f"{t:05d}.png")
