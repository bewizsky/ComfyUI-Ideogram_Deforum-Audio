"""One node flies a whole Deforum flight: ComfyUI sees a single, long sampling step and gets every frame back as one batch."""
import json

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from .comfy_model import ComfyIdeogram
from .ideogram_deforum import check, flow, schedules
from .ideogram_deforum.circle import circle
from .ideogram_deforum.flight import fly

EXAMPLE_PROMPTS = """0: Photograph from a camera flying forward, wide angle, deep perspective towards the middle of the picture, razor sharp, richly detailed, deep colours, cinematic light. A narrow path through a misty rainforest, giant mossy trees left and right, ferns, golden sunbeams.
100: Photograph from a camera flying forward, wide angle, deep perspective towards the middle of the picture, razor sharp, richly detailed, deep colours, cinematic light. A vast crystal cavern, giant glowing amethyst and turquoise crystals growing from the walls left and right, wet black rock."""

CAMERA = ("translation_x", "translation_y", "translation_z", "rotation_3d_x", "rotation_3d_y", "rotation_3d_z", "zoom", "angle")


def read_prompts(text):
    """'frame: prompt' lines. A line without a frame number continues the prompt above it."""
    prompts, key = {}, None
    for line in text.splitlines():
        head, colon, rest = line.partition(":")
        if colon and head.strip().lstrip("-").isdigit():
            key = head.strip()
            prompts[key] = rest.strip()
        elif line.strip() and key is not None:
            prompts[key] += " " + line.strip()
    return prompts


def to_array(image):
    return (image.clamp(0, 1) * 255).round().byte().cpu().numpy()


class IdeogramDeforumFlight(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="IdeogramDeforumFlight",
            display_name="Ideogram Deforum Flight",
            category="Ideogram Deforum",
            description="Flies a whole Deforum flight on Ideogram 4.6 in one go: every frame is the last one, moved and repainted a little, "
                        "while the prompts travel. Built on SyntaxDiffusion's ideogram-deforum; the ideas are the Deforum team's.",
            inputs=[
                io.Model.Input("model", tooltip="Ideogram 4.6 from Load Diffusion Model."),
                io.Clip.Input("clip", tooltip="Its Qwen3-VL text encoder from Load CLIP (type ideogram4)."),
                io.Vae.Input("vae", tooltip="The Flux.2 VAE."),
                io.String.Input("prompts", multiline=True, default=EXAMPLE_PROMPTS,
                                tooltip="One 'frame: prompt' per line. The frame is where the prompt has fully arrived; it starts to come in `travel` frames earlier."),
                io.Int.Input("frames", default=120, min=2, max=100000, tooltip="Length of the flight."),
                io.Int.Input("width", default=576, min=256, max=2048, step=16),
                io.Int.Input("height", default=1024, min=256, max=2048, step=16),
                io.Int.Input("seed", default=1, min=0, max=0xffffffff, control_after_generate=True),
                io.Combo.Input("animation_mode", options=["3D", "2D"], default="3D",
                               tooltip="3D moves through the picture's depth (needs Depth Anything, downloaded once). 2D moves it like a sheet of paper."),
                io.String.Input("translation_z", default="0:(6)", tooltip="3D: forward speed. 2D: ignored, use zoom in settings."),
                io.String.Input("rotation_3d_z", default="0:(0.4*cos(t/60))", tooltip="Roll, degrees per frame."),
                io.String.Input("strength_schedule", default="0:(0.6)", tooltip="How much of the last frame survives each repaint."),
                io.Int.Input("diffusion_cadence", default=2, min=1, max=8, tooltip="Paint every Nth frame and move the ones in between. 4 with optical flow cadence is smooth and fast."),
                io.Combo.Input("optical_flow_cadence", options=["None", *flow.METHODS], default="None",
                               tooltip="The frames in between slide along the optical flow instead of only crossing over."),
                io.Int.Input("steps", default=12, min=4, max=40, advanced=True),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0),
                io.Image.Input("motion_video", optional=True,
                               tooltip="Hybrid motion: the picture moves the way this video's content moves (optical flow). A shorter video loops. "
                                       "Black-and-white mask loops work well. Set the camera to 0 to let the video alone drive it."),
                io.Boolean.Input("camera_off_with_video", default=True, optional=True,
                                 tooltip="With a motion video, zero every camera move so only the video moves the picture."),
                io.Image.Input("first_image", optional=True, tooltip="Start from this picture instead of painting the first frame."),
                io.String.Input("settings", multiline=True, default="{}", optional=True, advanced=True,
                                tooltip="Any other ideogram-deforum or Deforum setting as JSON, e.g. {\"travel\": 50, \"steer\": \"0:(1)\", \"loop\": 60}. "
                                        "A whole flight file works too; the fields above win."),
            ],
            outputs=[io.Image.Output(display_name="frames"), io.Float.Output(display_name="fps"), io.String.Output(display_name="flight")],
        )

    @classmethod
    @torch.inference_mode()
    def execute(cls, model, clip, vae, prompts, frames, width, height, seed, animation_mode, translation_z, rotation_3d_z, strength_schedule,
                diffusion_cadence, optical_flow_cadence, steps, fps, motion_video=None, camera_off_with_video=True, first_image=None, settings="{}") -> io.NodeOutput:
        try:
            extra = json.loads(settings or "{}")
        except json.JSONDecodeError as problem:
            raise ValueError(f"settings is not valid JSON: {problem}")
        flight = {**extra, "max_frames": frames, "W": width, "H": height, "seed": seed, "fps": fps, "animation_mode": animation_mode,
                  "translation_z": translation_z, "rotation_3d_z": rotation_3d_z, "strength_schedule": strength_schedule,
                  "diffusion_cadence": diffusion_cadence, "optical_flow_cadence": optical_flow_cadence, "steps": steps}
        written = read_prompts(prompts)
        if written:
            flight["prompts"] = written
        if motion_video is not None:
            if camera_off_with_video:
                flight.update({k: "0:(0)" for k in CAMERA}, zoom="0:(1)", steer="0:(0)", animation_mode="2D")   # no camera, so no depth to estimate
            flight.update(hybrid_motion="Optical Flow", video_init_path="")
        problems = check.errors({**flight, "hybrid_motion": "None"})
        if problems:
            raise ValueError("This flight cannot start:\n" + "\n".join(f"- {p}" for p in problems))
        if motion_video is not None:
            flight["video_init_path"] = [to_array(f) for f in motion_video]              # flow.Video takes frames as well as a file

        s, curves, _ = schedules.plan(flight)
        painter = ComfyIdeogram(model, clip, vae)
        depth = None
        if s["animation_mode"] == "3D":
            from .ideogram_deforum.depth import Depth
            depth = Depth()
        first = to_array(first_image[0]) if first_image is not None else None
        stills = {}
        if s["color_coherence"] != "None" and s["palettes"] == "travel":               # one still per prompt: its colours are what the flight aims for there
            for prompt in dict.fromkeys(s["prompts"].values()):
                stills[prompt] = painter.paint([(1.0, prompt)], s["W"], s["H"], s["steps"], s["seed"])

        bar, out = comfy.utils.ProgressBar(frames), []
        args = (painter, flight, depth, first, stills, 0, None, curves)
        try:
            for t, x in circle(*args, start=None) if s["loop"] else fly(*args):
                out.append(x)
                comfy.model_management.throw_exception_if_processing_interrupted()
                bar.update_absolute(len(out), frames, ("JPEG", Image.fromarray(x), 512))
                if len(out) >= frames:
                    break
        finally:
            del depth
        images = torch.from_numpy(np.stack(out)).float() / 255
        record = {k: v for k, v in flight.items() if k != "video_init_path"}
        return io.NodeOutput(images, float(fps), json.dumps(record, indent=1, ensure_ascii=False))
