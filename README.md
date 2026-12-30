# ComfyUI-Ideogram_Deforum

Deforum on Ideogram 4.6 as one ComfyUI node. **Ideogram Deforum Flight** flies the whole animation in a single run: every frame is the last one, moved by the camera (or by a video) and repainted a little, while the prompts travel from one place to the next. ComfyUI sees one long node and gets every frame back as an image batch, so there is no looping or batch trickery in the graph.

It is [ideogram-deforum](https://github.com/SyntaxDiffusion/ideogram-deforum) by SyntaxDiffusion, running on ComfyUI's own Ideogram 4.6 model, text encoder and VAE. The ideas and the setting names are the [Deforum](https://github.com/deforum/sd-webui-deforum) team's.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/purzbeats/ComfyUI-Ideogram_Deforum
```

It needs nothing beyond what ComfyUI already ships with (PyTorch, OpenCV, transformers). In 3D mode, Depth Anything V2 Small is downloaded from Hugging Face the first time.

Models, as for any Ideogram 4.6 workflow:

| Loader | File |
|---|---|
| Load Diffusion Model | `ideogram_4.6` (bf16, fp8 or int8) |
| Load CLIP, type `ideogram4` | Qwen3-VL 8B text encoder |
| Load VAE | `flux2-vae` |

## The node

Connect model, clip and vae, write the prompts, and send `frames` and `fps` to Create Video → Save Video.

| Input | |
|---|---|
| `prompts` | one `frame: prompt` per line. The frame is where a prompt has fully arrived; it starts to come in 36 frames earlier (`travel`) |
| `frames`, `width`, `height`, `seed`, `fps` | the film |
| `animation_mode` | `3D` flies through the picture's depth, `2D` moves it like a sheet of paper |
| `translation_z`, `rotation_3d_z` | forward speed and roll, as Deforum schedules: `0:(6)`, `0:(0.4*cos(t/60))` |
| `strength_schedule` | how much of the last frame survives each repaint |
| `diffusion_cadence` | paint every Nth frame, move the ones in between |
| `optical_flow_cadence` | the frames in between slide along the optical flow instead of crossing over. Cadence 4 with `DIS Medium` is smooth and paints a quarter of the frames |
| `motion_video` (optional) | hybrid motion: the picture moves the way this video's content moves. Black-and-white mask loops with big shapes drive it well. With `camera_off_with_video` only the video moves it |
| `first_image` (optional) | start from your own picture |
| `settings` (advanced) | any other setting as JSON, or a whole ideogram-deforum flight file: `{"travel": 50, "steer": "0:(1)", "loop": 60}` |

Every setting is described in [ideogram-deforum's README](https://github.com/SyntaxDiffusion/ideogram-deforum#settings).

The progress bar counts frames and shows the newest one. Cancel stops between frames.

## How it works

`ideogram_deforum/` is ideogram-deforum's flight loop, unchanged except that a motion video can also be handed over as frames. `comfy_model.py` gives that loop the two things it asks of a model, `paint` and `repaint`, on ComfyUI's sampler: Euler steps on Ideogram 4.6's 12-step schedule, without CFG, and one prediction per prompt averaged by share while a prompt travels in.

Not yet here: the `--large` 1088x1920 repaint and resuming a flight.

## Licence

MIT. `ideogram_deforum/` is © SyntaxDiffusion, MIT, see `ideogram_deforum/LICENSE`. Ideogram 4.6's weights have their own licence.
