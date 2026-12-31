# Eyes4AI Audio-Reactive Ideogram Deforum (experimental)

**A fork of [Purz's ComfyUI-Ideogram_Deforum](https://github.com/purzbeats/ComfyUI-Ideogram_Deforum), which integrates [SyntaxDiffusion's ideogram-deforum](https://github.com/SyntaxDiffusion/ideogram-deforum).** The upstream authors' MIT notices are retained. Eyes4AI adds an audio analysis and modulation path, not a new image model. Upstream tested base: `b47ac0eeb88254a8b402c282dd7f91f6c6bc2932`.

## What's added
- Load Audio → **Eyes4AI Deforum Audio Control** → Flight's optional audio_reactivity input.
- Audio control's frames and fps connect to Flight; aligned_audio goes to Create Video. The audio is trimmed/padded exactly to the visual duration at its original rate and channel count.
- Short-window FFT extracts bass (20–180Hz), mids (180–2200Hz), treble (2.2–12kHz or Nyquist) and overall energy. Positive spectral flux selects transients; attack/release smooth envelopes.
- 2D camera zoom/angle/drift or 3D depth-flight forward velocity/rotation responds to those features. Transients lower existing repaint preservation at the next eligible repaint; brighter frequencies increase detail/noise and overall energy can boost contrast. Manual camera curves and prompt travel remain the foundation.
- Toggle enabled off for a matched nonreactive comparison with the same seed/audio. The node's analysis_json records detected transient timestamps (not a certified beat tracker). No copyrighted track or audio is bundled.
- Uses NumPy plus ComfyUI's existing dependencies; no additional audio-analysis package or paid API.

## Install / first test
Requires ComfyUI with Ideogram 4.6 native support (target v0.50.0; full live GPU validation is pending). Install only one copy of the original Deforum node family; move the original outside custom_nodes before using this fork to avoid duplicate node IDs.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bewizsky/ComfyUI-Ideogram_Deforum-Audio.git
```

Restart ComfyUI, load `workflows/eyes4ai_audio_reactive.json`, and select a local WAV/MP3 via Load Audio. The placeholder your_audio.wav is not bundled. Start at 48 frames, 24 FPS, 384×576, cadence 4, 12 steps, 2D, color coherence None; no depth model required. The API graph is `workflows/eyes4ai_audio_reactive_api.json`. Change prompts to your own concept. For 3D use the Camera node's 3D selection; Depth Anything V2 Small will be needed. With a motion video and camera_off_with_video enabled, audio camera effects are deliberately disabled while repaint/detail still react. For audio-synchronized work start with loop=0. Higher camera gains or lower preservation can cause drift; use short tests first.

| Control | Starting value | Purpose |
|---|---:|---|
| motion | 1.0 | Bass and transient-driven camera dynamics |
| evolution | 0.35 | How strongly music affects repaint preservation |
| detail | 0.20 | Treble-driven texture/contrast |
| attack / release | 0.015 / 0.22 s | Smoothing, shorter release means tighter hits |
| fit_to_audio | off | Turn on only when ready for full-duration renders; overrides frames |
| offset_seconds | 0.0 | Analyze and mux a chosen excerpt |
| enabled | true | Switch off for an identical-settings comparison |

## Optional audio-driven motion pattern
Load `workflows/eyes4ai_audio_pattern.json` (API variant `eyes4ai_audio_pattern_api.json`). The new **Eyes4AI Audio Motion Pattern** takes control from Audio Control and generates an IMAGE batch of grayscale moving iris rings, spiral tunnel, circuit lattice, or mechanical petals. Connect it to Flight's motion_video. Keep camera_off_with_video off to combine manual/audio camera motion with pattern optical flow, or enable it to isolate the pattern. Example landscape is 448×256 with cadence 4 and DIS Medium. Flight minimum width and height are each 256. Use the same aspect ratio as Flight, start at low resolution, and adjust speed/density/response. The pattern buffer is capped at 1.5 GB. It drives the art, not a visible overlay. CPU pattern tests verified 4 styles, audio-dependent motion, zero speed/no audio static, and memory guard. Live GPU testing remains pending. Run `python tests/test_audio_motion_pattern.py`.

## Model storage (official published metadata, decimal bytes)
Accept the model license yourself at [Ideogram 4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy); use your own approved HF access.
- diffusion_models/ideogram_4.6_int8_convrot.safetensors: 9,588,217,306 bytes
- text_encoders/qwen3vl_8b_int8_convrot.safetensors: 9,350,798,360 bytes
- vae/flux2-vae.safetensors: 336,211,292 bytes
- **Total: 19,275,226,958 bytes (~19.28 GB / 17.95 GiB)**, within a 20 GB MODEL budget without magic-prompt LoRA/depth model. Actual disk space also includes code, packages, logs and outputs. The gated model has its own license; the fork's MIT license does not grant model rights or hosting rights.
- 15 GB T4 VRAM fit and performance are unverified for this new flight. A prior standalone editor test is not an animation benchmark. Start small; do not claim GPU results until actual rendering and timing.

The included Kaggle notebook is a recipe for an own-account, free-first GPU test using Kaggle Secrets `HF_TOKEN`; no public hosted inference site, no embedded secrets. Enable GPU + Internet in the notebook, add your audio as a private input, and inspect output. It has not been run end-to-end on Kaggle yet.

## Verification
```
python tests/test_audio_reactivity.py
python tests/test_flight_integration.py
```
Nine audio/schedule CPU unit tests passed; the real upstream camera/flight loop also processed 96 indexed frames in a private four-second supplied-audio diagnostic with a deterministic identity painter. That proves real camera motion and repaint clock modulation, **not** Ideogram inference quality or VRAM. GUI graph endpoints and API references have been statically validated. Actual live ComfyUI registration and GPU render are pending.

Original upstream documentation below.
---
# ComfyUI-Ideogram_Deforum

Deforum on Ideogram 4.6 as one ComfyUI node. **Ideogram Deforum Flight** flies the whole animation in a single run: every frame is the last one, moved by the camera (or by a video) and repainted a little, while the prompts travel from one place to the next. ComfyUI sees one long node and gets every frame back as an image batch, so there is no looping or batch trickery in the graph.

It is [ideogram-deforum](https://github.com/SyntaxDiffusion/ideogram-deforum) by SyntaxDiffusion, running on ComfyUI's own Ideogram 4.6 model, text encoder and VAE. The ideas and the setting names are the [Deforum](https://github.com/deforum/sd-webui-deforum) team's.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bewizsky/ComfyUI-Ideogram_Deforum-Audio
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

The rest: `steps`, prompt `travel` and `travel_strength`, `noise_schedule`, `color_amount`, contrast and sharpening, `seed_behavior`, colour coherence and palettes, and the motion video's flow method. Only fields changed from their defaults are passed on. Settings nodes chain, and `flight_file` takes a whole pasted ideogram-deforum or Deforum flight file underneath them.

Every setting is described in [ideogram-deforum's README](https://github.com/SyntaxDiffusion/ideogram-deforum#settings).

The progress bar counts frames and shows the newest one. Cancel stops between frames.

## Example workflows

A black-and-white mask loop drives the motion, camera off, cadence 4 with optical flow cadence:

![Mask loop workflow](docs/workflow_mask_loop.jpg)

A camera flight forward with a gentle roll, from a rainforest into a crystal cave:

![Camera workflow](docs/workflow_camera.jpg)

Both are in `workflows/`: drag `mask_loop.json` or `camera_flight.json` onto ComfyUI. In the mask loop one, point Load Video (Path) at a loop of your own.

## How it works

`ideogram_deforum/` is ideogram-deforum's flight loop, unchanged except that a motion video can also be handed over as frames. `comfy_model.py` gives that loop the two things it asks of a model, `paint` and `repaint`, on ComfyUI's sampler: Euler steps on Ideogram 4.6's 12-step schedule, without CFG, and one prediction per prompt averaged by share while a prompt travels in.

Not yet here: the `--large` 1088x1920 repaint and resuming a flight.

## Licence

MIT. `ideogram_deforum/` is © SyntaxDiffusion, MIT, see `ideogram_deforum/LICENSE`. Ideogram 4.6's weights have their own licence.

## Reference-locked, beat-synchronized scenes

The original hybrid optical-flow examples remain available. For image fidelity over a long music video, use the separate **Eyes4AI Beat-Locked Motion** workflow (`workflows/eyes4ai_beat_locked.json`, API equivalent `workflows/eyes4ai_beat_locked_api.json`). It preserves the generated subject by preventing cumulative camera warp. It does not replace or remove Purz's original motion-video feature.

- Add your own legal image to `Load Image` and your own audio to `Load Audio`.
- Use one source-specific prompt per shot. Reference Lock in **Ideogram Deforum Settings** mixes the original image back into each repaint. A value of 0 disables it; the example uses 0.85 with strength 0.98, 12 steps and a low noise schedule.
- Retain cadence 4 with DIS Medium optical flow between diffusion repaints. Do not connect the cumulative motion-video mask for this mode.
- Connect the Flight's frames and Audio Control's control output to **Eyes4AI Beat-Locked Motion**, and its output frames to Create Video. It selects transients from measured audio, changes the absolute zoom, pan, roll and light accents sharply at each onset, then returns toward neutral. Motion transforms are independent per output frame, rather than feeding warped frames back into the model. Intensity, decay, minimum accent gap and glow are adjustable.
- For a music video, generate short source-seeded shots. Use audio offsets to maintain the original soundtrack timeline and cut on beat boundaries when appropriate. Do not assume the node supports resumable diffusion.
- Preserve your original assets and use separately authorized soundtracks. The public examples contain no private media.

Validation: 13 original audio/pattern unit tests, 3 beat-lock unit tests, and 1 source-lock test on the real upstream flight with a deterministic test painter. A real free Kaggle T4 session rendered two 108-frame 576×320, 24 fps, 4.5-second clips using 12 steps, cadence 4 and DIS Medium. The city test took 126.41 s and the opening test 75.09 s (warm process/model differences mean these are not comparable speed benchmarks). Source lock is a deliberate blend, not a claim of perfect identity; the rhythmic affine motion is performed on the real generated frames in the ComfyUI graph.

Credit: SyntaxDiffusion's ideogram-deforum and Purz's ComfyUI wrapper supplied the underlying Deforum implementation. Thank Purz for the ladder.

### Beat Choreography: editable, changing animation

Use **Eyes4AI Beat Choreography** instead of the first Beat-Locked Motion node, or feed any already rendered frame batch into it and connect matching Eyes4AI Deforum Audio Control. The original node is unchanged.

- Seven motion modes: **punch** (bass/transient zoom), **sweep** (alternating lateral pans), **tilt** (perspective pitch/yaw), **rotate** (alternating roll), **pullback** (zoom out from a closer framing on accents), **orbit** (camera-like planar perspective, not a reconstructed 3D scene), and **bounce** (vertical rhythmic motion). **locked** gives another baseline. **sequence** changes modes over absolute audio time.
- Editable cue list: `0:punch,6:sweep,12:tilt,18:rotate,24:pullback,30:bounce,36:orbit`. Each cue begins at its time in the audio; edit freely, or choose a fixed mode. The default goes through 15 six-second cues.
- Intensity, zoom amount, pan amount, roll degrees, perspective tilt amount, between-beat sway, decay, accent gap, glow and overscan are editable. Bass/mid/treble and real onsets shape independent frame transforms. Lower the amounts for faces or sharp compositions.
- Safe overscan expands the source just enough to avoid exposed corners, while retaining an independently rendered image for every frame. The requested zoom values may differ from the safe crop. This is **2D/perspective camera choreography**, not object rigging or 3D reconstruction.
- Example GUI `workflows/eyes4ai_beat_choreography.json` and API `workflows/eyes4ai_beat_choreography_api.json`. Use your own audio and source image. Example parameters are made for visible accents; reduce intensity if you prefer subtler motion.
- Five focused unit tests verify mode changes, schedule validation, measurable motion differences, silence and safe edge coverage. Existing 17 audio/beat/reference lock tests continue to pass.

Live ComfyUI smoke test: the seven-mode node registered on an existing free Kaggle T4 session and executed a 144-frame, 576×320, 24 fps six-second existing render using the editable `0:punch,2:rotate,4:orbit` timeline. The real graph elapsed 5.18 seconds on that run (video decode, audio analysis, camera postprocess, and MP4 export; **not** diffusion or a universal speed benchmark). The original reference-lock node remains compatible.
