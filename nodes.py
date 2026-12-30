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

ADVANCED_DEFAULTS = {"travel": 36, "travel_strength": 0.35, "steps": 12, "noise_schedule": "0:(0.065)", "color_amount": "0:(0.6)", "loop": 0,
                     "seed_behavior": "iter", "contrast_schedule": "0:(1.0)", "amount_schedule": "0:(0.1)", "sigma_schedule": "0:(1.0)",
                     "color_coherence": "LAB", "palettes": "travel", "hybrid_flow_method": "DIS Medium"}
CAMERA_DEFAULTS = {"animation_mode": "3D", "translation_x": "0:(0)", "translation_y": "0:(0)", "translation_z": "0:(6)", "rotation_3d_x": "0:(0)",
                   "rotation_3d_y": "0:(0)", "rotation_3d_z": "0:(0.4*cos(t/60))", "zoom": "0:(1)", "angle": "0:(0)", "transform_center_x": "0:(0.5)",
                   "transform_center_y": "0:(0.5)", "fov_schedule": "0:(70)", "steer": "0:(0)", "border": "reflect"}
CAMERA_TYPE = io.Custom("IDEOGRAM_DEFORUM_CAMERA")
SETTINGS = io.Custom("IDEOGRAM_DEFORUM_SETTINGS")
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
                io.String.Input("strength_schedule", default="0:(0.6)", tooltip="How much of the last frame survives each repaint."),
                io.Int.Input("diffusion_cadence", default=2, min=1, max=8, tooltip="Paint every Nth frame and move the ones in between. 4 with optical flow cadence is smooth and fast."),
                io.Combo.Input("optical_flow_cadence", options=["None", *flow.METHODS], default="None",
                               tooltip="The frames in between slide along the optical flow instead of only crossing over."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0),
                io.Image.Input("motion_video", optional=True,
                               tooltip="Hybrid motion: the picture moves the way this video's content moves (optical flow). A shorter video loops. "
                                       "Black-and-white mask loops work well. Set the camera to 0 to let the video alone drive it."),
                io.Boolean.Input("camera_off_with_video", default=True, optional=True,
                                 tooltip="With a motion video, ignore the camera so only the video moves the picture."),
                io.Image.Input("first_image", optional=True, tooltip="Start from this picture instead of painting the first frame."),
                CAMERA_TYPE.Input("camera", optional=True, tooltip="From an Ideogram Deforum Camera node. Not plugged in: a 3D flight forward at 6 with a gentle roll."),
                SETTINGS.Input("settings", optional=True, tooltip="Everything else, from an Ideogram Deforum Settings node."),
            ],
            outputs=[io.Image.Output(display_name="frames"), io.Float.Output(display_name="fps"), io.String.Output(display_name="flight")],
        )

    @classmethod
    @torch.inference_mode()
    def execute(cls, model, clip, vae, prompts, frames, width, height, seed, strength_schedule,
                diffusion_cadence, optical_flow_cadence, fps, motion_video=None, camera_off_with_video=True, first_image=None, camera=None, settings=None) -> io.NodeOutput:
        settings = settings or {}
        moves = camera if camera is not None else {**CAMERA_DEFAULTS, **{k: v for k, v in settings.items() if k in CAMERA_DEFAULTS}}
        flight = {**settings, **moves, "max_frames": frames, "W": width, "H": height, "seed": seed, "fps": fps,
                  "strength_schedule": strength_schedule, "diffusion_cadence": diffusion_cadence, "optical_flow_cadence": optical_flow_cadence}
        written = read_prompts(prompts)
        if written:
            flight["prompts"] = written
        elif "prompts" not in flight:
            raise ValueError("Write at least one prompt, as 'frame: prompt'.")
        if motion_video is not None:
            if camera_off_with_video:
                flight.update({k: "0:(0)" for k in CAMERA}, zoom="0:(1)", steer="0:(0)", animation_mode="2D")   # camera ignored, and no depth to estimate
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


class IdeogramDeforumSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="IdeogramDeforumSettings",
            display_name="Ideogram Deforum Settings",
            category="Ideogram Deforum",
            description="The rest of the settings, for when you need them: plug into a Flight node's settings input. Only fields you change "
                        "from their default are passed on. Settings nodes chain, and a pasted flight file sits underneath them all.",
            inputs=[
                SETTINGS.Input("settings", optional=True, tooltip="Another Settings node, to split them up. This node's changed fields win."),
                io.Int.Input("steps", default=12, min=4, max=40, optional=True, tooltip="12 looks real, 7 is faster and slowly turns things into cartoons."),
                io.Int.Input("travel", default=36, min=0, max=1000, optional=True, tooltip="How many frames before its key a prompt starts to come in."),
                io.Float.Input("travel_strength", default=0.35, min=0.0, max=1.0, step=0.01, optional=True, tooltip="With one strength for the whole flight, it is lowered to this while a new prompt comes in, so a place can let go."),
                io.String.Input("noise_schedule", default="0:(0.065)", optional=True, tooltip="Noise added before each repaint; the model turns it into detail."),
                io.String.Input("color_amount", default="0:(0.6)", optional=True, tooltip="How firmly each frame is pulled to its prompt's colours."),
                io.Int.Input("loop", default=0, min=0, max=10000, optional=True, tooltip="Frames at the end that lead back to the first picture, for a seamless loop (e.g. 48). The last prompt should describe the first place."),
                io.Combo.Input("seed_behavior", options=["iter", "fixed"], default="iter", optional=True, tooltip="iter: a new seed for every painted frame (keeps it alive). fixed: the same seed every time (burns in)."),
                io.String.Input("contrast_schedule", default="0:(1.0)", optional=True, tooltip="Contrast applied before each repaint."),
                io.String.Input("amount_schedule", default="0:(0.1)", optional=True, tooltip="Sharpening before each repaint: how much."),
                io.String.Input("sigma_schedule", default="0:(1.0)", optional=True, tooltip="Sharpening before each repaint: how fine."),
                io.Combo.Input("color_coherence", options=["LAB", "None"], default="LAB", optional=True, tooltip="Hold the colours steady, or let them drift."),
                io.Combo.Input("palettes", options=["travel", "first"], default="travel", optional=True, tooltip="travel: every prompt brings its own colours. first: keep the colours of frame 0, like Deforum."),
                io.Combo.Input("hybrid_flow_method", options=list(flow.METHODS), default="DIS Medium", optional=True, tooltip="How the motion video's flow is measured."),
                io.String.Input("flight_file", multiline=True, default="", optional=True,
                                placeholder='Optional: paste a whole ideogram-deforum or Deforum flight file (JSON) here. Fields on this node that you change from their default override it. The Flight node\'s own fields always win.',
                                tooltip="A whole ideogram-deforum or Deforum flight file, pasted as JSON. Changed fields here override it; the Flight node's own fields always win."),
            ],
            outputs=[SETTINGS.Output(display_name="settings")],
        )

    @classmethod
    def execute(cls, settings=None, flight_file="", **fields) -> io.NodeOutput:
        try:
            pasted = json.loads(flight_file) if flight_file and flight_file.strip() else {}
        except json.JSONDecodeError as problem:
            raise ValueError(f"flight_file is not valid JSON: {problem}")
        changed = {k: v for k, v in fields.items() if v is not None and v != ADVANCED_DEFAULTS.get(k)}
        return io.NodeOutput({**(settings or {}), **pasted, **changed})


class IdeogramDeforumCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        T = lambda name, default, tip: io.String.Input(name, default=default, tooltip=tip)
        return io.Schema(
            node_id="IdeogramDeforumCamera",
            display_name="Ideogram Deforum Camera",
            category="Ideogram Deforum",
            description="How the camera moves, as Deforum schedules ('frame:(value)', t is the frame). Plug into a Flight node's camera input; "
                        "without one the flight goes forward in 3D with a gentle roll. A motion video with camera_off_with_video ignores it.",
            inputs=[
                io.Combo.Input("animation_mode", options=["3D", "2D"], default="3D",
                               tooltip="3D moves through the picture's depth (needs Depth Anything, downloaded once). 2D moves it like a sheet of paper."),
                T("translation_z", "0:(6)", "3D: forward speed."),
                T("translation_x", "0:(0)", "3D: camera right. 2D: picture right, in pixels."),
                T("translation_y", "0:(0)", "3D: camera up. 2D: picture down, in pixels."),
                T("rotation_3d_x", "0:(0)", "3D: tilt, degrees per frame."),
                T("rotation_3d_y", "0:(0)", "3D: turn, degrees per frame."),
                T("rotation_3d_z", "0:(0.4*cos(t/60))", "3D: roll, degrees per frame."),
                T("fov_schedule", "0:(70)", "3D: field of view, degrees."),
                T("steer", "0:(0)", "3D: 0 follows the schedules exactly, 1 also turns gently towards the deepest part of the picture. Good for long flights."),
                T("zoom", "0:(1)", "2D: zoom per frame, 1.02 moves in."),
                T("angle", "0:(0)", "2D: rotation per frame, degrees."),
                T("transform_center_x", "0:(0.5)", "2D: where zoom and angle pivot, across (0 to 1)."),
                T("transform_center_y", "0:(0.5)", "2D: where zoom and angle pivot, down (0 to 1)."),
                io.Combo.Input("border", options=["reflect", "replicate", "wrap"], default="reflect", tooltip="How edges are filled when the picture moves."),
            ],
            outputs=[CAMERA_TYPE.Output(display_name="camera")],
        )

    @classmethod
    def execute(cls, **moves) -> io.NodeOutput:
        return io.NodeOutput({**CAMERA_DEFAULTS, **moves})
