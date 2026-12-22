# SmartTools

Custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI). Category: **slikvik** / **slikvik/Image** / **slikvik/LLM** / **slikvik/Prompt** / **slikvik/H3**.

## Installation

1. Copy this folder into ComfyUI’s `custom_nodes` directory (or clone the repo there), e.g.  
   `ComfyUI/custom_nodes/SmartTools`
2. Restart ComfyUI.

Dependencies match a typical ComfyUI install: **PyTorch**, **NumPy**, **Pillow**. **Smart Save** also uses ComfyUI’s `folder_paths`, `comfy.cli_args`, and the Comfy server for the save route.

**Smart LLM** is optional: install Transformers-related packages from [`requirements.txt`](requirements.txt) into the same Python environment as ComfyUI (see that file for versions):
C:\APPS\AI\ComfyEasyInstall\ComfyUI-Easy-Install\python_embeded\python.exe -m pip install -r C:\APPS\AI\ComfyEasyInstall\ComfyUI-Easy-Install\ComfyUI\custom_nodes\SmartTools\requirements.txt

## Nodes

### Smart H3 latent context and streaming

Seven self-contained ports from **ComfyUI-H3-LatentAnchor** and the Smart H3
Continuation Anchor and Project Continuation nodes are available under `slikvik/H3`.
All supporting Python code and frontend extensions are included in SmartTools;
LatentAnchor and the original Motion Context packs are not required.

| Display name | Node ID |
|---|---|
| Smart H3 Motion Context Load Latent | `SmartH3MotionContextLoadLatent` |
| Smart H3 Motion Context Save Latent | `SmartH3MotionContextSaveLatent` |
| Smart H3 Latent To AV | `SmartH3LatentToAV` |
| Smart H3 Extract Context Tail | `SmartH3ExtractContextTail` |
| Smart H3 Insert Context Tail | `SmartH3InsertContextTail` |
| Smart H3 Generated AV Masked Context | `SmartH3GeneratedAVMaskedContext` |
| Smart H3 Continuation Anchor | `SmartH3ContinuationAnchor` |
| Smart H3 Project Continuation | `SmartH3ProjectContinuation` |
| Smart Combine Latents To Video | `SmartH3CombineLatentsToVideo` |
| Smart Project Clip | `SmartH3ProjectClip` |
| Smart H3 Stream AV Extensions to VHS | `SmartH3StreamAVExtensionsToVHS` |

These IDs differ from the original `MiniMaxH3…` IDs, so both versions can coexist
in one workflow. Existing original nodes remain original nodes; add the Smart
versions to use this pack's implementations. The frontend extensions target
the Smart streaming node only.

- **Save / Load:** lossless video + audio `.safetensors`, compatible with the
  original pack's saved files. Paths are absolute or relative to ComfyUI's output
  directory. `clip_index > 0` uses a fixed clip slot; `0` saves a new numbered
  attempt or loads the newest file in a folder.
  Connect the same final prompt string used for text conditioning to Save Latent's
  optional `prompt_text` socket. It writes a matching UTF-8 file beside the latent
  (for example, `clip_00002.txt`). A reroll with a connected prompt replaces that
  slot's text. Leaving the socket disconnected skips the text file.
  Saves finish in a temporary file before replacing the slot, so a failed write
  preserves the previous clip. Loaded tensors own their memory rather than
  retaining file-backed storage. If Windows reports access denied, the error
  includes the destination: close readers of that file, check folder permissions,
  or choose a fresh prefix such as `SmartProjects/new_chain/clip`.
- **Extract / Insert:** extract a context tail for refinement, protect its audio
  and exact seam tokens, then replace only the refined video tail. Feed Extract's
  `overlap_frames` into the streaming node's `video_overlap_frames`.
- **Latent To AV:** convert Load Latent's video/audio list into the standard
  nested AV latent accepted by VAE Decode and VAE Decode Audio. Preserves both
  streams and other latent metadata, and removes the noise mask from the result.
- **Generated AV Masked Context:** copy the previous latent's tail into the next
  target latent with native per-token video/audio masks. Requires ComfyUI's
  native MiniMax H3 mask support. Timing stays at 24 fps with exact AV boundaries.
- **Project Continuation** takes your sampling model and fresh target AV latent.
  Connect its model to the guider and its latent to the sampler. On the existing
  **Smart H3 Motion Context Save Latent**, connect the sampler output to `latent`
  and the project node's `filename_prefix` and `clip_index` to their matching inputs.
  Set a project name and render clip 1. It passes through with zero trim and
  saves to `output/SmartProjects/<project>/clip_00001.safetensors`. To resume
  an older project, place its folder under `output/SmartProjects/`. Increment
  `clip_number` after each accepted render. Later clips load the previous slot
  for overlap. For older latents without recorded context, set Combine's
  `context_frames` to the context used for generation. New latents record their
  own context, including zero-context cuts, so one project can mix cuts and
  continuations. Use **0** for
  non-overlapping slices of a reference video. Each pass uses its incoming model
  and latent directly, skips continuation masking and anchoring, and still outputs
  the numbered slot for Save Latent. Combine joins the full saved clips end to end.
  The default of 39 frames
  matches 65 audio ticks exactly. Short contexts of 5 or 22 frames copy the nearest
  8 or 37 ticks respectively, an 8.33 ms difference at the seam. Combine places
  each clip's audio on the absolute 24 fps video timeline to avoid cumulative drift.
  `clip_mode` selects **Keystone**, **Keystone Attention**, **Full Anchor**,
  **Contrast Only**, or **Disabled**. The Keystone modes are built into
  SmartTools and adapt the implementation from
  [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite).
  Both use the first frame of `anchor_clip` (default 1) during sampling and
  restore the carried frame in the output. Keystone Attention also shifts
  attention toward that frame, with a default balance of 10. Full Anchor and
  Contrast Only use statistics from the selected clip's tail and use
  `strength`. Disabled uses the overlap alone.
  With Keystone, connect the sampler's regular `output` to Save Latent so
  the saved clip includes the restored carried frame.
  With `context_length = 39` and `drop_last = 17`, H3 holds the first 22
  picture frames and regenerates the last 17. Save the full sampler output.
  Save Latent records the release in the clip file, and Combine uses the
  regenerated portion from the new clip while retaining the full audio overlap
  and timeline duration. Leave `drop_last = 0` to hold the full video overlap.
  Re-rendering the same number replaces that clip's saved slot.
- **Continuation Anchor** reduces colour and texture drift during sampling. For
  clip 1, feed the starter latent into `masked_latent`. When the latent has
  no noise mask, the node passes the model and latent through automatically
  without loading `first_clip`. For
  clips 2 onward, feed the finished first clip's AV latent to `first_clip`,
  the current Generated AV Masked Context output to `masked_latent`, and the
  sampling model to `model`. Wire the returned model to the guider and the
  returned latent to the sampler. Start each hop from the same unpatched model.
  Keep clip 1 fixed while advancing the mask node's source to the previous clip.
  The anchor measures the final 12 tokens of clip 1 (39 frames on a standard H3 clip)
  and corrects the generated video separately for H3's two token phases.
  Start with `full` at 0.70. Use `contrast_only` for deliberate lighting changes,
  or 0 strength to bypass. Start a new anchor when the shot changes.
  Both continuation nodes use H3 Continuity Studio's same-shot math. At strength
  0.70, mean and detail correction stay at 0.70 through 75% of sampling, then
  taper separately to 0.595 and 0.35 at the final step. Four-frame tokens use
  temporally smoothed channel means and have 15% contrast headroom.
  [Pinned upstream implementation](https://github.com/KadoBOT/ComfyUI-H3-Continuity-Studio/blob/97ef60de374eee5f9228b93e421b47ee289ff408/h3_continuity/protection.py)
- **Smart Combine Latents To Video** reads the same `project_name` as Project
  Continuation. Connect the H3 video and audio VAEs. To finish in the same pass
  as the last clip, connect Save Latent's `latent_path` to `saved_latent_path`.
  Leave `enabled` off during continuation, then turn it on before queuing the
  final clip. The connection makes the combine wait for the save to finish.
  Click **Combine now** to assemble the numbered clips already on disk, even
  while `enabled` is off. This queues the VAEs, Combine, and any Smart Save Video
  connected to its `video_path`; it skips the sampler and the Save Latent connection.
  Both modes write a numbered working video in the project folder and return its
  path. Use Smart Save Video for playback. Leave its `autosave` off and click
  **Save Video** when you want a copy in your final destination.
  For previously saved clips, leave the path socket disconnected and enable the node.
  It combines every `clip_NNNNN.safetensors` slot in numeric order under
  `output/SmartProjects/<project_name>/`, skipping gaps and auto-numbered attempts.
  A single clip also works. Set `context_frames` to the context length used for
  generation. The combined video uses 24 fps. Connect `saved_latent_path` and
  enable **Save Reference Clip** to save the current clip's final 48 frames and
  audio as `clip_NNNNN_reference.mp4` on each workflow pass, including when
  Combine is disabled. **Combine Now** assembles the project only. Short clips
  save their full duration.
- **Smart Project Clip** uses the same `project_name` and current `clip_number`
  as Project Continuation. For clip 2, it loads `clip_00001_reference.mp4`.
  Connect its `images` output to Smart H3 LLM's `video` input. Clip 1 supplies
  no video reference. Set `max_frames` to sample evenly from first to last.
  A value of 0 keeps every frame and 1 selects the middle frame.
  Its optional `context_length` input skips the previous reference when set to 0.
- **Smart Chain Settings** puts project name, clip name/index, seed, context and
  appearance anchor in one control panel. **Regenerate** enables the LLM
  at the same index. Edit its request to generate new prompt text.
  **Continue** advances once and keeps the scene anchor. **Cut**
  advances once, outputs zero context, and establishes the new scene anchor.
  **Use LLM** is a persistent switch. Off uses the editable Smart LoRA prompt
  for the first clip, Regenerate, Continue and Cut. On allows those actions to
  request one generated prompt. The switch remains at your chosen setting.
  The one-run LLM flag resets to false when Smart LoRA receives the prompt, preserving clip index,
  context, anchor and seed. Adjust workflow parameters or the editable Smart LoRA
  prompt and queue the same clip again directly. Regenerate, Continue and Cut
  enable the LLM for the next run when Use LLM is on. Cancelling or failing during
  video generation keeps the prompt ready for editing and the LLM flag false.
  Failure or interruption before prompt delivery keeps the request enabled for
  retry. An unchanged queue reuses
  cached results. The seed stays at its displayed value across actions and queues.
  **New Seed** puts a new number in the seed box and remembers the preceding one.
  **Previous Seed** restores that preceding seed, with project history available
  after reload. Changes to generation settings such as LoRA strength refresh
  an enabled LLM. Save/preview-only changes reuse the generated result.
  Connect project, clip index, context and anchor to Project Continuation, seed to
  RandomNoise, and run_llm to Smart H3 LLM's enabled.
  API clients supply a seed and increment
  the action_revision input when requesting another version.
  Names and current control values are saved in
  output/SmartProjects/<project_name>/chain_settings.json for convenient reload.
  Changing the project or clip index restores its saved controls automatically.
  The action buttons select the mode internally. Prompt saving
  continues through Save Latent's existing prompt_text input. Cut and anchor
  metadata are saved by Project Continuation independently of this panel.
  The settings bundle and attempt/completion tracking have been removed. Existing
  workflows automatically discard the retired bundle sockets when loaded.
  Changing projects restores the selected clip, or starts at clip 1 for a new
  project, and selects Regenerate. Clip 1 outputs zero context automatically.
- **Stream AV Extensions to VHS** retains its workflow ID and sockets. Both nodes
  use the SmartTools FFmpeg encoder and work without VideoHelperSuite. The socket-based node supports generated starters or an existing video,
  1–64 extension sockets via **Update inputs**, seam blending, and optional colour
  correction. This Smart version is an output node and needs no separate final
  stream sink. Connect `preview_gate` when clip previews must finish first.

Restart ComfyUI and refresh the browser after installing. The ported code lives
in [`h3_context/`](h3_context/) and retains upstream attribution and the included
[GPL-3.0 license](h3_context/LICENSE-GPL-3.0), including Motion Context contributions
by NikoDemon80 and contributors.

Regression checks (use ComfyUI's Python environment, with PyTorch and safetensors):
`python -B tests/test_h3_context_port.py` and
`node tests/test_h3_context_frontend.cjs`.

---

### Smart Resizer

**Display name:** Smart Resizer  
**Category:** `slikvik/Image`

Resizes a batch of images to a target resolution with optional **letterboxing** (pad) or **crop to fit**.

| Input | Notes |
|--------|--------|
| `image` | Image batch `(B, H, W, C)` |
| `use_presets` | **ON** — target size from `VIDEO_preset`; **OFF** — from `Megapixels` + `Multiple` |
| `resampling` | **Lanczos**, **Bilinear**, or **Nearest-Exact** (Pillow nearest-neighbor) |
| `Megapixels` | When presets off: target size in MP (0.10–5.00) |
| `Multiple` | When presets off: both sides snapped to be divisible by this (e.g. 16) |
| `VIDEO_preset` | **480p**, **720p**, **1080p**, or **1024px** (when presets on) |
| `pad_image` | On: pad (letterbox); off: crop to target aspect |
| Outpaint | `pad_left` / `pad_top` / `pad_right` / `pad_bottom`, `feathering`, optional `mask`, `overlay_mask` — applied after resize in **both** preset and megapixel modes |

**Use Presets ON:** Chooses **square-ish** vs **wide** (16:9 / 9:16 style) from input aspect ratio, then applies the selected preset dimensions.

**Use Presets OFF:** Ignores `VIDEO_preset`. Chooses width/height that preserve aspect ratio, approximate total pixels `Megapixels × 1_000_000`, and satisfy `Multiple`.

**Outputs:** `image`, `width`, `height`, `mask` (includes outpaint / feathering when used).

---

### Smart Resizer v2

**Display name:** Smart Resizer v2  
**Category:** `slikvik/Image`

Separate from **Smart Resizer** (v1) for testing. Sizing is driven by **Size Mode**, **Aspect Ratio**, and **Multiple** (applied last).

| Input | Notes |
|--------|--------|
| `image` | Image batch `(B, H, W, C)` |
| `size_mode` | **Dimensions**, **Megapixels**, **Shortest**, or **Longest** (shown first in the UI) |
| `width` / `height` | Used when Size Mode is Dimensions. `0` means derive from other settings |
| `megapixels` | Used when Size Mode is Megapixels. Target area in MP (0.10–100.00, default 1.0) |
| `shortest` / `longest` | Used in Shortest / Longest mode. Sets that edge after Aspect Ratio (default 1024) |
| `aspect_ratio` | **Input**, **Smart**, **1:1 (Square)**, **16:9 (Widescreen)**, **9:16 (Portrait Widescreen)** |
| `multiple` | Final W/H snapped to this multiple (default 1) |
| `pad_image` | Pad (letterbox) or crop to fit |
| `pad_colour` | Letterbox colour: Black (default), Grey, Red, Green, or White |
| `resampling` | Lanczos / Bilinear / Nearest-Exact |
| `feathering` | Feathers letterbox pad edges; combined with optional `mask` via `max` |
| `overlay_mask` | Applies the selected Pad Colour where the output mask is bright |
| `mask` | Optional; resized into the content region |

**Dimensions + Aspect Input:** both dims 0 → keep source size. Both non-zero → use that exact target canvas and pad/crop into it. Exactly one dim set → derive the other from the source aspect.

**Megapixels:** target area is `megapixels × 1_000_000`. Aspect Input preserves source aspect (v1-style). Smart / fixed ratios use that aspect while matching the area.

**Shortest / Longest:** set the named edge, then apply Aspect Ratio. For 16:9, Shortest is the 9-side and Longest is the 16-side. Aspect Input keeps the source aspect while resizing that edge. Smart picks 1:1 / 16:9 / 9:16 first, then applies the edge.

**Smart / fixed ratio (Dimensions):** both dims 0 → build a target frame of that aspect from the input (pad = contain, crop = cover). One dim set → that dim forces the frame at the target aspect. Both dims set → expand the proposed box to the aspect, then pad/crop. Multiple snaps last (keeping the locked aspect).

The node shows **Input W×H**, **Output W×H**, and a preview of the result (`web/smart_resizer_v2.js`).

**Outputs:** `image`, `width`, `height`, `mask`.

---

### Smart Save

**Display name:** Smart Save  
**Category:** `slikvik`

Same PNG output and metadata behaviour as ComfyUI’s built-in **Save Image** (`folder_paths.get_save_image_path`, `%batch_num%`, optional workflow metadata in PNG), but files are written to the **output** folder only when you click **Save Image** on the node.

**Formats**
- **PNG / WebP / AVIF:** embed `prompt` + `workflow` so drag-and-drop onto ComfyUI restores the graph (WebP/AVIF use the same EXIF `prompt:` / `workflow:` tags ComfyUI reads).
- **JPEG:** EXIF stores the CLIP **prompt** (`ImageDescription` / `UserComment`) and **seed** (`Artist` / `UserComment`). JPEG cannot restore a workflow on drop.

1. **Queue the workflow** at least once so the node can cache the current image batch (keyed by the graph node id).
2. The node shows a **temp** preview so you can review the image without writing to the final output path.
3. Click **Save Image** to write the selected format to the output directory.

Requires the included **web** extension (`web/smart_save.js`); restart ComfyUI after installing or updating this pack.

---

### Smart Save Video

**Display name:** Smart Save Video  
**Category:** `slikvik`

Self-contained FFmpeg video encoder with the same manual-save workflow as **Smart Save**. It does **not** depend on VideoHelperSuite. Bundled presets live in [`video_formats/`](video_formats/) (h264/h265 MP4, WebM, AV1, NVENC variants, ProRes, FFV1).

| Input | Notes |
|--------|--------|
| `images` | Frame batch `(B, H, W, C)` to encode. |
| `video_path` | Optional encoded video input. Connect **Smart Combine Latents To Video → video_path**. Smart Save Video previews the project's working file directly. Save and autosave copy it with its existing audio and format. A connected path takes precedence over frame inputs; a disabled Combine sends an empty path, clears the preview, and skips saving. |
| `autosave` | Default **OFF**. When ON, the final video is written during execution; the Save Video button is disabled. |
| `inc_audio` | Default **ON**. When ON and `audio` is connected, audio is muxed into the single saved file. When OFF (or no audio), exactly one silent video is produced. Never writes both silent and muxed copies. |
| `frame_rate`, `loop_count`, `pingpong` | Encoding timing controls. |
| `filename_prefix` | Relative `subfolder/name`, plain prefix, or absolute folder path. |
| `format` | Bundled FFmpeg preset name. Default **h264-mp4**. |
| `crf`, `pix_fmt`, `bitrate`, `megabit`, `profile` | Quality / codec options applied when the selected preset uses them. |
| `save_metadata` | Embed workflow/prompt metadata into the container when the preset supports it. No first-frame PNG sidecar is written. |
| `audio` | Optional ComfyUI `AUDIO` dict (`waveform`, `sample_rate`). |
| `original` | Optional frame batch. When connected, the node encodes a second silent temp preview and the UI shows New and Original side-by-side, time-synced from the first frame. Save / autosave still target only the primary (`images`) video. |
| `use_timestamp` | Counter vs timestamp filenames on final save. |

**ffmpeg:** Required for encoding. Resolved from `SMART_SAVE_VIDEO_FFMPEG` / `VHS_FORCE_FFMPEG_PATH`, `imageio-ffmpeg`, system `PATH`, or a local `ffmpeg` / `ffmpeg.exe`.

1. Queue the workflow so the node encodes a temp preview video. The node UI shows an interactive video player (play / pause / mute / timeline). When `original` is connected, both videos play side-by-side and stay synced.
2. With autosave **OFF**, click **Save Video** to copy that encoded file to the chosen output path without re-encoding.
3. Buttons match Smart Save: browse path, open folder, favorites, and save history (`web/smart_save_video.js`).

**Outputs:** `video_path` is the absolute path of the autosaved file, or the temp encode when autosave is off.

---

### Smart Load Video

**Display name:** Smart Load Video  
**Category:** `slikvik`

Self-contained FFmpeg video loader. It does **not** depend on VideoHelperSuite. Soft-modeled on VHS **Load Video FFmpeg (Upload)** for the core load widgets.

| Input | Notes |
|--------|--------|
| `video_path` | Drop a video, paste its disk path, or use **browse video path**. FFmpeg reads the selected file in place. On local Windows, a browser drop can use a unique matching Explorer selection. If the path is unavailable, select the file in the native picker. |
| `force_rate` | Enter the output fps. `0` uses the source fps. |
| `custom_width` / `custom_height` | Both at `0` keep the source dimensions. Set one edge to preserve the aspect ratio or set both to crop and scale. |
| `multiple` | Snap both output dimensions up to this multiple. Defaults to `1`. |
| `rotation` | Clockwise last-step turn of the loaded **IMAGE** and **mask** (`0`, `90`, `180`, `270`). `90` / `270` swap H×W after custom size. The in-node preview uses the same angle. |
| **H3 Compatible** | Set `force_rate` to 24 and `multiple` to 32. Round positive frame caps up to the next count of the form `5 + 17n`. A short final slice trims down to the largest compatible count (112 → 107). Fewer than five remaining frames produce an error. |
| `cap_seconds` | A positive value sets the frame cap using the loaded fps. H3 mode uses 24 fps for this calculation, so two seconds requests 56 frames. |
| `frame_load_cap` | Maximum frames to decode per slice. `0` loads all remaining frames. A positive `cap_seconds` takes precedence. |
| `start_time` | Start offset in seconds (index `0`). |
| `slice_index` | `0` starts at `start_time`. Each next index advances by the effective frame cap minus `overlap_frames`. A positive index requires a positive cap. |
| `overlap_frames` | Frames shared by consecutive slices. Defaults to 0. Set it below the effective cap, after any H3 rounding. A 124-frame cap with 5 frames of overlap starts slices at frames 0, 119, and 238. |

**Large clips:** use `video_path` (browse or paste), leave `start_time` at `0`, set `cap_seconds` (e.g. `10`) so `frame_load_cap` is calculated, and increment `slice_index` each run (a 2-minute clip in 10-second chunks is indices `0`–`11`).

The node shows a preview of the selected file, clipped to the loaded slice using the same overlap and start time. The preview labels show estimated input and output frame counts, output fps, width, height, and aspect ratio. Restart ComfyUI after installing or updating this pack so the browse/view/query routes register.

**Outputs:** `IMAGE` (frame batch), `mask` (inverted alpha, or ones when there is no alpha), `audio` (Comfy `AUDIO` aligned to the loaded slice; silence if the file has no audio), `framerate` (loaded fps: `force_rate` when set, otherwise source fps), `total_frames` (frames actually loaded).

**ffmpeg:** Same resolve order as Smart Save Video (`SMART_SAVE_VIDEO_FFMPEG` / `VHS_FORCE_FFMPEG_PATH`, `imageio-ffmpeg`, system `PATH`, or a local `ffmpeg` / `ffmpeg.exe`).

---

### Smart Lora

**Display name:** Smart Lora  
**Category:** `slikvik`

Applies two **independent** lists of **model-only** LoRAs in one node: **high** LoRAs to the high-noise model and **low** LoRAs to the low-noise model (e.g. for split high/low-noise model setups). No CLIP is touched.

| Input / Output | Notes |
|--------|--------|
| `model_high` (in/out) | Optional. High-noise diffusion model; **high** LoRAs are applied to it. If left unconnected, the output is `None`. |
| `model_low` (in/out) | Optional. Low-noise diffusion model; **low** LoRAs are applied to it. If left unconnected, the output is `None`. |
| `prompt` (in) | Incoming text replaces the editable prompt box. A blank, disconnected, or disabled input keeps the current text. |
| `prompt` (out) | The current prompt box contents, including line breaks. |

Both **Smart LLM** and **Smart H3 LLM** start enabled. Run once with the LLM connected to Smart Lora, then disable the LLM to reuse or edit the generated prompt in Smart Lora. Re-enable it to generate a fresh prompt on the next run.

**LoRA lists (custom UI):** Use **Add Lora (High)** / **Add Lora (Low)** to add rows to each group. Each row has:

- a **name** field (click to open a searchable LoRA picker),
- a **strength** box (click to type a value; negative values allowed),
- an **info** button (`i`) that, when a sidecar JSON exists next to the LoRA file (same name, `.json` extension), opens a modal showing the **link**, **trigger words**, and **description**. Description may be a string or `{ "model": "...", "version": "..." }`; both HTML fields are shown in the same box, and basic tags such as `<p>`, `<ul>`, `<li>` are rendered. Each field is copyable to the clipboard,
- an **enable** toggle, and
- a **delete** button (`✕`).

High LoRAs apply to `model_high` and low LoRAs to `model_low`, in list order, only when their toggle is on and strength is non-zero.

**Profiles:** Above the prompt text box, a **Profile** selector with **Save Profile As...**, **Update Profile**, and **Delete Profile** buttons lets you store and recall setups. A profile captures both LoRA lists (each LoRA's name, strength and enable toggle) plus the prompt text. Selecting a profile loads it (replacing the current lists and prompt text), **Update** overwrites the selected profile with the current state, and **Delete** removes it. Profiles are stored globally on the server in `smart_lora_profiles.json`, so they are shared across every Smart Lora node and all workflows, and persist across restarts.

**Resizing:** Drag the node wider/narrower and the rows reflow horizontally. Drag it taller/shorter and only the `prompt_text` box grows or shrinks; the LoRA rows and buttons stay fixed.

**Persistence:** The full LoRA configuration is stored as JSON on the node (in `node.properties` / the hidden `lora_config` input) and is sent to the backend, so workflows reload exactly as saved.

Requires the included **web** extension (`web/smart_lora.js`); restart ComfyUI after installing or updating this pack.

---

### Smart LLM

**Display name:** Smart LLM  
**Category:** `slikvik/LLM`

Runs either an **OpenAI-compatible API** (including Unsloth) or **local Hugging Face vision-language** instruction checkpoints from a **model folder** (full snapshot: `config.json`, tokenizer / processor files, and `*.safetensors` or a sharded `model.safetensors.index.json`). Local inference uses **Transformers** (`AutoModelForImageTextToText` + `AutoProcessor`); local mode has no GGUF or llama.cpp dependency. API mode uses the server's model, including GGUF checkpoints served by Unsloth.

Works with any checkpoint those Auto classes load — for example **Qwen3-VL** (including fine-tunes such as Huihui abliterated builds) when `AutoProcessor` succeeds, and **Gemma 4** (with a Gemma-specific processor fallback if AutoProcessor fails). There is no separate “model family” toggle.

| Input | Notes |
|--------|--------|
| `backend` | **Local model** uses the local checkpoint; **API** uses the URL, model ID, and key below. Attention/device controls apply to local models. |
| `api_url` / `api_key` | OpenAI-compatible server base URL (default `http://localhost:8888/v1`) and Bearer key. Use `env:VARIABLE` to read the key from the ComfyUI server environment. |
| `api_model` | Click **Fetch API models**, then select a model in this dropdown. **(Auto)** selects the server's only available model. |
| `prompt_folder` / `prompt_file` | Folder containing UTF-8 `.md` files and the file to append to your system prompt. **Refresh Markdown files** reloads the list; editing the selected file invalidates the node cache. **None** omits extra guidance. |
| `model_folder` | Absolute or `~` path to the directory you downloaded (e.g. with `huggingface-cli download ... --local-dir ...`). Must contain `config.json` and safetensors weights. |
| `system_prompt` | Optional multiline system message. |
| `prompt` | Multiline user prompt at the bottom of the node, below all controls and buttons, to allow resizing. |
| `find_replace` | Final-output replacements, one `{starting words},{replacement text}` per line. All literal, case-sensitive matches are replaced in line order. `{text},{}` deletes text. Malformed lines fail before inference. |
| `max_tokens` | Maximum new output tokens, default **512**. **0** removes the node-imposed limit; EOS, model context capacity and server limits still apply. |
| `attn_implementation` | Transformers attention: **`sdpa`** (default), **`eager`**, or **`flash_attention_2`** (requires `flash-attn` + CUDA; falls back to SDPA with a warning if unavailable). |
| `device_placement` | **`cuda`** (default) frees Comfy-cached models and forces the complete HF model onto GPU, avoiding unpredictable CPU offload. **`auto`** lets Accelerate split/offload the model when VRAM is insufficient, which can make token generation dramatically slower. |
| `enable_thinking` | Enables reasoning in chat templates that support it. Default **OFF** for direct responses; reasoning can consume the full token budget before the final answer. |
| `clear_vram_before_load` | Off by default. Offloads ComfyUI models and releases unused GPU memory before each LLM execution, including local model reuse and API requests. Enable this when your video model and LLM share a GPU. A fresh local model load already performs this cleanup automatically. |
| `unload_model` | Unload after generation, including cleanup after failure. Local mode releases its cached model. API mode uses Unsloth's status and unload endpoints to target the actual resident checkpoint and verify it is gone. Other API servers require this setting **OFF**. |
| `image` | Optional. First batch frame as RGB PIL inside the HF processor. |
| `image_2` | Optional. Second batch frame, after `image`, passed as PIL to the processor. |
| `video` | Optional. Video as an **`IMAGE` frame batch** `(B, H, W, C)` — same type as [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) Load Video **IMAGE** output. All frames are preserved in input order, with no node frame cap or resampling; the old `video_fps` and `max_video_frames` controls have been removed. IMAGE batches carry no FPS metadata. Local mode passes the frame list to the model processor; API mode sends consecutive PNG image parts. |

The optional `audio` input accepts a standard ComfyUI `AUDIO` dictionary, mixed to mono and resampled to 16 kHz. The model and API server must support each connected modality. API model discovery and unloading share the same implementation as Smart H3 LLM. Older saved Smart LLM nodes retain their system/user prompts and other settings when loaded; obsolete video-sampling controls are discarded.

**Sage Attention vs Smart LLM:** ComfyUI’s **Sage Attention** (the `sageattention` package and flags such as `--use-sage-attention`) plugs into **diffusion** sampling (`comfy` attention). **Smart LLM does not use Sage**; the VL model runs inside Hugging Face and only supports the backends above—not `sageattention`.

**VRAM:** Full VL checkpoints are large; use a size and dtype your GPU can hold, or explore quantization in Transformers separately. Video adds frame tokens — limit the batch upstream (for example with VHS `frame_load_cap`) if generation OOMs. CUDA uses `device_map="auto"` (requires **`accelerate`**). With **Unload OFF**, the same `model_folder` + `attn_implementation` pair reuses one in-memory model (no reload each run). Changing **`model_folder`** drops any cached weights for other folders first. Changing **attention backend** replaces the previous cached copy for that folder so VRAM does not stack. (If you use several Smart LLM nodes with different folders in one workflow, the cache holds one folder at a time—whichever loads last—so the other path may reload on its next run.)

**Transformers version:** See [`requirements.txt`](requirements.txt). Gemma 4 needs **`transformers` 5.5.0 or newer**; Qwen3-VL needs a Transformers build that registers its processor/model classes.

### Smart H3 LLM

**Display name:** Smart H3 LLM

**Category:** `slikvik/LLM`

Uses either the same local Hugging Face model cache as Smart LLM or an OpenAI-compatible API to analyze references and produce a duration-aware prompt that follows the bundled [MiniMax H3 prompt-writing guides](h3_references/). It runs a factual media-analysis pass, generates the H3 prompt deterministically, validates its structure and timing, and makes up to two text-only repair attempts if needed.

**Editing the system prompt.** Open [h3_prompt_config.json](h3_prompt_config.json) in the installed SmartTools folder. Under `system_prompts`, edit `generation` to change how the LLM writes every H3 prompt. The other entries control reference analysis (`analysis`), workflow-specific guidance (`base` and `ref2VA`), and corrections after validation (`repair`). Each entry accepts a string or a list of lines. The workflow sections use placeholders such as `{base_rules}` and `{ref_example}` to insert the bundled guides. Keep these placeholders to keep supplying those guides. The next enabled run picks up edits automatically. The validator still checks H3 field names, shot timing, and reference labels, so conflicting instructions can trigger repair attempts or a validation error.

| Input | Notes |
|--------|-------|
| `backend` | **Local model** uses `model_folder`; **API** uses an OpenAI-compatible Chat Completions server, including Unsloth Desktop/Studio. Local attention and device controls apply only to Local model. |
| `api_url` | Server base URL, e.g. `http://localhost:8888/v1`; use the URL shown by your server. |
| `api_model` | Click **Fetch API models**, then select a model in this dropdown. **(Auto)** selects the server's only available model. |
| `api_key` | Bearer key, or `env:UNSLOTH_API_KEY` to read it from the ComfyUI server environment without saving the key in the workflow. |
| `clear_vram_before_load` | Off by default. Offloads ComfyUI models and releases unused GPU memory before each LLM execution, including local model reuse and API requests. Enable this when your video model and LLM share a GPU. A fresh local model load already performs this cleanup automatically. |
| `unload_model` | After all analysis, generation, and repair passes, unload the local model or call Unsloth's `POST /api/inference/unload` for the selected API model using the same Bearer key. API unloading requires Unsloth model-control permission; it is not part of the OpenAI standard. The node reads `/api/inference/status` to map the public model ID to its resident checkpoint, then verifies that checkpoint is absent after unloading. This avoids Unsloth reporting success when a public repository ID does not match a locally loaded GGUF path. Ambiguous variants, unavailable status, and models that remain resident produce errors; no active server generations are forcibly cancelled. |
| `prompt_folder` / `prompt_file` | Enter a local folder to populate the selector with its `.md` files (case insensitive, no subfolders). Choose **None** to omit extra guidance. The selected UTF-8 file is appended to the built-in system prompt in every pass, and edits invalidate the node cache. Use **Refresh Markdown files** after adding/removing files. |
| `skill` | **base** for T2VA/I2VA/FL2VA/L2VA, or **ref2VA** for full-reference six-section output. |
| `base_workflow` | Explicit base workflow. Ignored by ref2VA. |
| `ref_image_1_role`…`ref_image_4_role` | ref2VA only: assign each image independently as Auto, subject/reference, first frame, intermediate keyframe, last frame, or storyboard/composition. A disconnected image's role is ignored. |
| `ref_video_role` | ref2VA only: infer from the prompt, use the video for `reference generation`, treat it as a `video editing` source, or perform `video continuation`. |
| `prompt` | Creative intent and desired use of references. Located at the bottom of the node, below its buttons, so the multiline box can grow when resizing. The base workflow does not need to be repeated here. |
| `temperature` | Default **0**, using greedy generation for local models. Higher values enable sampling locally and are sent to the API server. Put dialogue directly in the prompt request. |
| `video_duration` | Exact target duration in seconds (default **15.00**); controls final-frame alignment and valid cut range. |
| `visual_style` | Style from [`h3_prompt_config.json`](h3_prompt_config.json). Edit the text or add a named entry under `visual_styles`, then reload the ComfyUI page to repopulate the dropdown. **Mobile phone** uses handheld framing, available light, and steady focus. |
| `shot_count` | **0** lets the model choose; a positive value is validated as an exact shot count. |
| `audio_usage` | Infer from prompt, copy/reuse, reference only, or ignore connected audio. |
| `max_tokens` | Output budget for each analysis, generation, and repair pass; default **4096**. **0** removes the node-imposed limit; EOS, model context capacity, and API server limits still apply. |
| `device_placement` | **cuda** by default to prevent intermittent CPU-offloaded runs; use **auto** only when the checkpoint cannot fit fully in VRAM. |
| `enable_thinking` | Default **OFF** and normally should remain off for H3. Thinking can exhaust `max_tokens` before required fields such as `detailed_description`. |
| `image_1`…`image_4` | Optional still references. Base workflows use only their prescribed sockets; ref2VA numbers connected images densely. |
| `video` | Optional `IMAGE` frame batch. Frames are analyzed in input order. IMAGE batches carry no source timestamps. |
| `max_frames` | Maximum video frames analyzed by either backend. The default of 0 keeps all frames. Use 1 for the middle frame or 2 and above to sample evenly across the clip, including both ends. |
| `megapixels` | In Smart LLM and Smart H3 LLM, caps each input image and video frame at 0.3 megapixels by default before passing it to the local processor or API. Preserves aspect ratio and leaves smaller inputs at their original size. Set to 0 to keep full resolution. |
| `audio` | Optional standard `AUDIO` dictionary, directly connectable from VideoHelperSuite **Load Audio**. |

For Unsloth, load the model in Desktop/Studio and create a key in **Settings → API**, then set **backend = API**, enter the server URL and key, click **Fetch API models**, and choose the model (or select **(Auto)** when exactly one model is exposed). See [Unsloth's API guide](https://unsloth.ai/docs/basics/api). The selected model/server must support images for stills and video, and OpenAI-style `input_audio` for connected audio. API video is sent as a sequence of lossless PNG image parts containing the selected frames; no native video upload or fabricated timing is used. Large batches remain subject to the server's request/context capacity. Saved nodes from the previous layout migrate their widget values when loaded; obsolete video sampling controls are discarded.

Base image mapping:

- **T2VA:** text-driven; connected still images are not used or labeled.
- **I2VA:** requires `image_1`, mapped to `<Picture 1>` at 0.00 seconds.
- **FL2VA:** requires `image_1` as Picture 1 at 0.00 and `image_2` as Picture 2 at the exact final duration.
- **L2VA:** requires `image_1`, mapped to `<Picture 1>` at the exact final duration.

ref2VA uses all connected images in socket order, skipping gaps, then exposes the video and audio as `<Video 1>` and `<Audio 1>` when active. Each connected image keeps the role selected for its original socket: if only `image_1` and `image_3` are connected, they become `<Picture 1>` and `<Picture 2>` while using `ref_image_1_role` and `ref_image_3_role`. Reusable people, objects, scenes, styles, or actions are defined separately as `<Subject N>` by the model.

`base_workflow` remains separate from ref2VA task types because base workflows are mutually exclusive, while a ref2VA summary may combine several relationships. First/intermediate/last-frame roles require `keyframe completion`; subject/reference and storyboard/composition roles require `reference generation`. These can combine with the selected video and audio tasks—for example, a character-reference image + a last-frame image + an edited source video + reference-only audio requires `[keyframe completion + reference generation + video editing + audio reference]`. Any role left on **Auto from prompt** is inferred from the user prompt and media analysis.

The audio socket accepts `{"waveform": Tensor[B,C,T], "sample_rate": int}`, the same payload returned by VideoHelperSuite `LoadAudio`. Audio is mixed to mono and resampled to 16 kHz for inference. The selected checkpoint must support every connected modality; Gemma 4 E2B, E4B, and 12B variants support native audio, while many vision-language checkpoints do not. If source-audio and target-video durations differ, the prompt is instructed to describe partial reuse, trimming, continuation, or padding rather than claiming impossible 1:1 reuse.

**Outputs:** `h3_prompt` is a clean paste-ready H3 prompt with no analysis or markdown wrapper. `analysis` contains the model's factual notes about the connected references and can be left unconnected.

Because this node normally performs two model generations (analysis and prompt writing), with up to two additional generations when repair is required, it takes longer than a single Smart LLM call. Local models remain loaded between passes and follow the `unload_model` setting after completion. With `unload_model` enabled, the API model is unloaded through [Unsloth's management endpoint](https://github.com/unslothai/unsloth/blob/main/studio/backend/routes/inference.py) after all passes, including cleanup after a failed run. Other API providers can still generate prompts with `unload_model` disabled. After an unload, the server must load the model again before the next request (or support loading the requested ID automatically).

### Smart H3 Prompt

**Display name:** Smart H3 Prompt

**Category:** `slikvik/Prompt`

Builds a paste-ready MiniMax H3 prompt entirely with deterministic Python logic. It does not load an LLM or inspect media. Instead, describe the future reference assets in the multiline `<Picture 1>`…`<Picture 4>`, `<Video 1>`, and `<Audio 1>` widgets.

| Input | Notes |
|--------|-------|
| `skill` / `base_workflow` | Select base T2VA/I2VA/FL2VA/L2VA output or the six-section ref2VA format. |
| Reference-role selectors | Assign each described picture and video its H3 role. In ref2VA, **Auto from prompt** deterministically falls back to subject/reference for pictures and reference generation for video. |
| `Shot 1` | Required first-shot description. Do not type a `[Shot 1]` header. |
| `Shot 2`, `Shot 3` | Optional later-shot descriptions. Shot 3 requires Shot 2. The node adds sequential H3 headers. |
| Shot start times | Numeric seconds for Shots 2 and 3. The node formats them as `MM:SS.mmm`; populated times must increase and remain before `video_duration`. |
| `verbatim_dialogue` | Exact dialogue/lyrics to verify. Place each line in the appropriate shot inside `<d>[Language] ...</d>`; the node cannot infer its speaker or timing. |
| H3 section details | Optional `subject_definitions`, `summary`, `retention_analysis`, `overall_soundscape`, and `non_diegetic_music` bodies. Omit field headings. Missing content receives conservative generic defaults. |

Base workflows require the prescribed picture descriptions: none for T2VA, Picture 1 for I2VA/L2VA, and Pictures 1–2 for FL2VA. Base output keeps video/audio descriptions as ordinary prose because `<Video N>`, `<Audio N>`, and `<Subject N>` labels belong only to ref2VA.

ref2VA picture descriptions must be populated contiguously from Picture 1. The node creates task prefixes from the selected roles, definitions for omitted active labels, and conservative retention markers. Custom section text remains authoritative, but it must use consistent H3 labels. Generic defaults provide valid structure; for production-quality detail, explicitly fill the section fields and all shot descriptions.

The output is rejected with a focused error if references are missing, cuts are invalid, dialogue tags are malformed, or the assembled result violates the bundled H3 guides. There is no LLM repair pass.

## Author

slivik (Smart Resizer header: v1.0.0 initial release).
