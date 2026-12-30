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

## The nodes

Three nodes. Only the Flight node is needed; the Camera and Settings nodes plug into it when you want more control.

### Ideogram Deforum Flight

![Ideogram Deforum Flight](docs/node_flight.jpg)

Connect model, clip and vae, write the prompts, and send `frames` and `fps` to Create Video → Save Video.

| Input | |
|---|---|
| `prompts` | one `frame: prompt` per line. The frame is where a prompt has fully arrived; it starts to come in 36 frames earlier (`travel`) |
| `frames`, `width`, `height`, `seed`, `fps` | the film |
| `strength_schedule` | how much of the last frame survives each repaint |
| `diffusion_cadence` | paint every Nth frame, move the ones in between |
| `optical_flow_cadence` | the frames in between slide along the optical flow instead of crossing over. Cadence 4 with `DIS Medium` is smooth and paints a quarter of the frames |
| `motion_video` (optional) | hybrid motion: the picture moves the way this video's content moves. Black-and-white mask loops with big shapes drive it well |
| `camera_off_with_video` | with a motion video, ignore the camera so only the video moves the picture |
| `first_image` (optional) | start from your own picture |
| `camera` (optional) | from a Camera node. Without one: a 3D flight forward at 6 with a gentle roll |
| `settings` (optional) | from a Settings node |

### Ideogram Deforum Camera

![Ideogram Deforum Camera](docs/node_camera.jpg)

How the camera moves, as Deforum schedules (`frame:(value)`, `t` is the frame number): 3D or 2D, `translation_x/y/z`, `rotation_3d_x/y/z`, `fov_schedule`, `steer` (1 turns gently towards the deepest part of the picture, good for long flights), and for 2D `zoom`, `angle` and where they pivot. `border` sets how edges are filled when the picture moves.

### Ideogram Deforum Settings

![Ideogram Deforum Settings](docs/node_settings.jpg)

The rest: `steps`, prompt `travel` and `travel_strength`, `noise_schedule`, `color_amount`, contrast and sharpening, `loop` (frames at the end that lead back to the first picture, for a seamless loop), `seed_behavior`, colour coherence and palettes, and the motion video's flow method. Only fields changed from their defaults are passed on. Settings nodes chain, and `flight_file` takes a whole pasted ideogram-deforum or Deforum flight file underneath them.

Every setting is described in [ideogram-deforum's README](https://github.com/SyntaxDiffusion/ideogram-deforum#settings).

The progress bar counts frames and shows the newest one. Cancel stops between frames.

## Example workflows

A black-and-white mask loop drives the motion, camera off, cadence 4 with optical flow cadence:

![Mask loop workflow](docs/workflow_mask_loop.jpg)

A camera flight that loops seamlessly back to its first frame:

![Camera workflow](docs/workflow_camera.jpg)

Both are in `workflows/`: drag `mask_loop.json` or `camera_seamless_loop.json` onto ComfyUI. In the mask loop one, point Load Video (Path) at a loop of your own.

## How it works

`ideogram_deforum/` is ideogram-deforum's flight loop, unchanged except that a motion video can also be handed over as frames. `comfy_model.py` gives that loop the two things it asks of a model, `paint` and `repaint`, on ComfyUI's sampler: Euler steps on Ideogram 4.6's 12-step schedule, without CFG, and one prediction per prompt averaged by share while a prompt travels in.

Not yet here: the `--large` 1088x1920 repaint and resuming a flight.

## Licence

MIT. `ideogram_deforum/` is © SyntaxDiffusion, MIT, see `ideogram_deforum/LICENSE`. Ideogram 4.6's weights have their own licence.
