# Depth completion: filling Kinect depth with a learned model

The Azure Kinect measures depth very accurately but leaves many holes: at object edges, on dark
or shiny surfaces, at glass and beyond its range. In the map (nvblox) these would be regions
without information. Step 3 of the pipeline (`depth_completion_node.py`) fills these holes. A
monocular depth model estimates the depth from the RGB image, and this estimate is fitted to the
real measurements.

Ground rules:

- **Measured pixels always stay unchanged.** Only holes are filled.
- **When in doubt, a hole stays a hole.** A missing point is harmless for the map, a wrong point
  floating in the air is not.

![Pipeline](img/pipeline.svg)

| Step | What happens | Code |
|---|---|---|
| Depth model | estimates a metric depth for **every** pixel from the RGB image | `depth_models.py` |
| 0 Flying-pixel filter | removes the soft ramp the model draws across depth edges, which would end up as floating points | `depth_fusion.ramp_pixels` |
| 1 Global scale | brings the estimate roughly to the scale of the measurement | `depth_fusion.fill` |
| 2 Gradient fusion | fits the estimate locally to the measurements without destroying its shape | `depth_fusion.GradientFusion` |
| 3 Seam filter | removes filled pixels that do not fit the measurement next to them (layers in front of or behind the measured surface, points between foreground and background) | `depth_fusion.seam_pixels` |

This is how it works on a single image row: an object at 1.5 m in front of a wall at 3 m, with
three holes in the measurement (simplified, 80 pixels instead of 1280):

![The steps on one image row](img/steps.gif)

## Installation

One conda env for node, viewer and benchmark with all models, for Linux with an NVIDIA GPU and
ROS 2 Jazzy.

- The Python version must match the ROS distribution (Jazzy: 3.12), otherwise `rclpy` cannot be
  imported.
- numpy must stay below 2, because the ROS message types are built against numpy 1.x. MoGe is
  therefore installed without dependencies and OpenCV kept below 4.12.

**1. Create the env**

```bash
conda create -y -n depthcompletion python=3.12
```

```bash
conda activate depthcompletion
```

**2. PyTorch** (choose the CUDA version matching the driver, see `nvidia-smi` and pytorch.org)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**3. Common packages** (including `rerun-sdk` for the viewer)

```bash
pip install "numpy<2" "opencv-python-headless<4.12" scipy trimesh "huggingface-hub>=1.0" click requests tqdm pillow matplotlib rosbags rerun-sdk
```

**4. MoGe**

```bash
pip install "numpy<2" "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" "pipeline @ git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
```

```bash
pip install --no-deps "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a"
```

**5. Depth Pro 2**

```bash
pip install "numpy<2" "git+https://github.com/apple-aiml-research/ml-depth-pro-2.git@aa389cbb0b74341664ed663a0966c859905cd6c0"
```

**6. Optional: MoGe-3 refinement** (CUDA only, needs the CUDA toolkit; without it MoGe-3 runs with
its base network)

```bash
pip install --no-build-isolation "git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf"
```

**7. Check** (ROS sourced, in the repository root)

```bash
python -c "import torch, numpy, rclpy, sensor_msgs.msg; print(torch.cuda.is_available(), numpy.__version__)"
```

```bash
python -c "import sys; sys.path.insert(0, 'navigation/mapping/depth_completion'); from depth_models import load_model; print(load_model('moge', 600).dev)"
```

In an existing env, the viewer only needs Rerun in addition:

```bash
pip install rerun-sdk
```

The viewer opens its own Rerun window and therefore needs a display. Without a display (e.g. over
SSH), record with `--save f.rrd` and open the file later with `rerun f.rrd`.

The weights are downloaded on the first start (`~/.cache/huggingface`,
`~/.cache/torch/hub/checkpoints`). In the LN process manager, enter the env's Python directly
(`<conda>/envs/depthcompletion/bin/python`), not `conda run`.

## Example

A recording from the lab (MoGe-2 B, 600 tokens):

![Example](img/example.jpg)

1. **RGB**: the camera image the model estimates from.
2. **Sensor**: Kinect depth. Black are holes, here 37 % of the image. Everything beyond the range
   is missing at the top, plus holes at the wheelchairs and at edges.
3. **Model × global scale**: the estimate covers the whole image, edges are soft.
4. **Completed**: measurement plus filled holes. Magenta are the pixels discarded by the edge
   filter; they stay empty. Here 95 % of the image is filled and 5 % discarded.

## Depth estimation: available models

All models are behind one common interface in `depth_models.py`:

```python
model = load_model("moge", num_tokens=600)
depth = model(rgb, fov_x)   # RGB (H, W, 3) and field of view -> depth [m] per pixel, invalid = inf
```

The model gets the RGB image and the horizontal field of view of the camera. The field of view is
computed from the focal length in `camera_info`. With the real focal length the models return
**metric** depth in metres instead of only relative depth. How the networks work internally does
not matter here; what matters is that they get the shape of the scene right, but scale and edges
not perfectly.

| Name | Model | Package | Note |
|---|---|---|---|
| `moge2-s` | MoGe-2 vits-normal | `moge` | fastest |
| `moge2-b` | MoGe-2 vitb-normal | `moge` | fast, but clearly more gross errors in large holes |
| `moge` | MoGe-2 vitl | `moge` | 600 tokens: 29 Hz on the A6000 |
| `moge2-l-normal` | MoGe-2 vitl-normal | `moge` | like `moge`, with an additional normal head |
| `moge3-l` | MoGe-3 vitl | `moge` | refinement only with CUDA, otherwise base network only |
| `depthpro2-s` | Apple Depth Pro 2 S | `depth_pro_2` | weights for research use only |
| **`depthpro2-b`** | **Apple Depth Pro 2 B** | `depth_pro_2` | **default of the ROS node and the viewer** (streaming, window 4: 52 ms on the A6000); weights for research use only |
| `depthpro2-l` | Apple Depth Pro 2 L | `depth_pro_2` | most accurate, thinnest edges; weights for research use only; runtime on the A6000 not measured yet |
| `depthpro2-h` | Apple Depth Pro 2 H+ | `depth_pro_2` | very large (3.5 GB) |

Runtime and accuracy of the models: [bench/README.md](bench/README.md).

Settings:

- **MoGe**: `num_tokens` sets the resolution the network works at. More tokens means slower, but
  not reliably more accurate: on the robot's A6000, MoGe-2 L was more accurate with 600 tokens
  than with 1200 or 2400. The output always has the full image size.
- **Depth Pro 2**: always works at full resolution and runs in **streaming mode** by default
  (`STREAM = True` in the node; `--per-frame` in the viewer for single images): the
  model also sees the previous images (window `STREAM_WINDOW`, default 4 including the current
  one) and becomes steadier over time. This costs time; on the M4 Pro, Depth Pro 2 S needs
  184 ms instead of 134 ms per image, 312 ms with window 16. In return, streaming halves the
  flicker of the completed depth with a static camera: 1.91 % (single frame) → 0.89 % (window
  4) → 0.80 % (window 16), less than MoGe-2 (1.2–1.5 %). With window 4 the accuracy stays the
  same (large holes 1.67 % instead of 1.64 %), with window 16 it drops slightly (1.79 %, more
  gross errors). For
  comparable numbers the offline benchmark uses single frames by default (streaming with
  `--stream`).
- **Selection**: at the top of the ROS node `MODEL`, `NUM_TOKENS`, `STREAM`, `STREAM_WINDOW`; in
  the viewer `--model`, `--num-tokens`, `--per-frame`, `--window`.

Pixels the model itself marks as invalid (e.g. sky) or that are farther than 50 m get `inf` and
are not filled.

## Fusion: fitting the estimate to the measurement

The model depth M has two typical errors. Its **scale** is off by a few percent, and not by the
same amount everywhere: an object can be 5 % too close and the wall behind it 4 % too far. Its
**shape** (which surface is flat, where an edge is), on the other hand, is good. The fusion
therefore takes the shape from the model and the scale from the measurement.

### Step 1: global scale

The median of measurement/model over all pixels where both exist gives a factor s. It is smoothed
over time (`ema = 0.3`) so that it does not jump. After this the estimate is right on average,
but not yet locally.

### Step 2: gradient fusion with a correction field

We look for a correction field c such that the completed image is D = M · exp(c). The computation
runs in log depth, so c is a relative factor: c = 0.05 means 5 % farther away. c has to satisfy
three things at the same time:

1. **Match the measurement**: where the Kinect measures, c ≈ r = log Z − log M.
2. **Smooth along surfaces**: neighbouring pixels should have almost the same c, but **not across
   edges** of the model. At an edge the coupling becomes weak (weight
   exp(−|Δ log M| / `sigma_edge`)), so the object gets its own correction and the wall its own.
3. **Decay**: without measurements nearby, c is slowly pulled to 0. There the model depth with the global scale remains.

This is a linear least-squares problem. It is easiest to see on a single image row. The curves
below are computed with exactly this equation, not drawn:

![Fusion](img/fusion.svg)

- **a)** The model (violet) has the right shape but is too close at the object and too far at the
  wall. The Kinect (green) has a hole in the object (yellow) and measures nothing on the right
  (grey).
- **b)** Green is how far the model is off at each measurement (r). The solution c (orange)
  follows these points. In the hole it is bridged smoothly, at the object edge it jumps along,
  and on the right it decays to 0.
- **c)** Result: the measurement stays, the hole in the object is filled to within 1 % (without
  correction the error would be 9.5 %). On the right, without any measurement nearby, the model
  error remains; no fusion can correct it there.

Implementation (`GradientFusion`):

- The computation runs on a grid with half the resolution (`down = 2`). Each grid cell gets a
  measurement weight from three things: coverage (cells with less than 20 % measured pixels are
  not used), spread within the cell (cells on an edge count less) and an outlier check against
  the median.
- **Measurements of a neighbouring object are dropped.** Model and sensor edges are often a few
  pixels apart: next to a monitor the sensor still sees the monitor (0.7 m) where the model
  already sees the chair behind it (1.65 m). Used as data, this strip would pull the whole chair
  towards the monitor. A measurement is dropped if it is more than 15 % (`mis_tol`) off the model
  at its own cell but fits the nearest or farthest model depth within 15 cells (`mis_win`) at
  least twice as well. Gross deviations (more than 65 %, `gross_tol` = 0.5 in log depth) are
  tested in a wider window of 51 cells (`gross_win`): at the top edge of a black monitor the
  sensor saw the wall (2.15 m) up to 30 px below the model's monitor edge (0.7 m), beyond the
  15-cell window. Kept as data, this factor-3 residual pulled the monitor, which has hardly any
  measurements of its own, towards the wall (Depth Pro 2 B streaming, office scene: 3.8 % of the
  filled monitor pixels behind 0.85 m, 0 % with the wider test; benchmark unchanged at 2.95 %).
  The wider window for all measurements would cost accuracy (2.95 → 3.22 %).
- It is solved with preconditioned CG (conjugate gradients) on the GPU, 80 iterations. The start
  value is the c of the last frame, which speeds up live operation.
- c is brought to full resolution bilinearly.

The fusion was reduced to these parts by switching each part off in turn (Depth Pro 2 L, 103
recorded frames, error in large holes / bleeding at edges). Kept because they matter: the edge
weight (without it 14.6 % instead of 10.0 % bleeding), the neighbouring-object check (12.9 %),
the outlier weight (11.1 %). Removed because they did not help: a second Huber pass (its gain
came only from the extra iterations), a stronger decay behind the measured range, a 1/z² sensor
weight, edge-preserving upsampling and splitting the image into segments. The reduced fusion is
slightly better than the full one (large holes 3.12 % instead of 3.25 %, MoGe-2 L 2.70 % instead
of 2.84 %; bleeding and flicker within 0.2 percentage points). A simpler local alternative
(averaging the correction of measurements on the same surface, no equation system) was tested
too; it is as good in large holes but much worse at edges (15–19 % bleeding) and was dropped.

| Parameter | Default | Meaning |
|---|---|---|
| `down` | 2 | grid downsampling |
| `lam` | 1.0 | strength of the smoothness |
| `sigma_edge` | 0.05 | jump in log M at which an edge releases the coupling; also the scale of the edge weight |
| `mu` | 1e-4 | decay of c towards 0 |
| `outlier` | 1.0 | outlier scale (log units) |
| `mis_tol`, `mis_win` | 0.15, 15 cells | neighbouring-object check (0 = off) |
| `gross_tol`, `gross_win` | 0.5, 51 cells | same check in a wider window for gross deviations (0 = off) |
| `iters` | 80 | CG iterations |

### Step 0: flying-pixel filter on the model depth

The model does not draw a depth jump as a step but as a **soft ramp**: an S-shaped slope over
several pixels, steep in the middle and flat at both ends. Exactly at edges the Kinect often
measures nothing, so without a filter the ramp would be filled in: values such as 1.9 m or 2.4 m
between an object at 1.5 m and the wall at 3 m, i.e. points floating in the air (edge bleeding).

The filter (`ramp_pixels`) runs on the raw model depth, before everything else, and removes only
the ramp. The surfaces on both sides stay. Removed pixels are not filled.

1. **Core**: pixels whose depth changes by more than 4 % (`fly_core`) inside their 3×3 window.
   No real surface is that steep against the viewing ray, so these pixels are surely on a ramp.
2. **Zone**: the core is dilated by 6 px (`fly_grow`). Only here may more than the core be removed.
3. **Between**: in a 15×15 window the nearest depth is the foreground, the farthest the background.
   A zone pixel is removed only if it lies more than 2 % (`fly_margin`) behind the foreground and
   more than 2 % in front of the background, i.e. on the flat end of the ramp. Pixels on the
   object or on the wall stay.

It is five pooling passes, about 1 ms on a GPU. On the raw model output of 4 recordings (judged
against the sensor: flying = lies between foreground and background, good = within 5 % of the
sensor), Depth Pro 2 B:

| `fly_grow`, `fly_margin` | flying removed | good removed | all removed |
|---|---|---|---|
| 3 px, 3 % (earlier default) | 19 % | 0.6 % | 4.0 % |
| 5 px, 2 % | 40 % | 1.1 % | 6.7 % |
| **6 px, 2 % (default)** | **45 %** | **1.3 %** | **7.7 %** |
| 8 px, 1.5 % | 51 % | 2.3 % | 11.6 % |

The width of the zone is the main lever; beyond 6 px it catches little more but removes clearly
more good pixels. In the full pipeline (with steps 1–3, `--hold-px 128`) the stricter filter also
lowers the error in large holes (3.28 → 2.95 %, coverage 96 → 92 %) and edge bleed (0.37 →
0.21 %), but the filled edge band shrinks from 43 % to 16 % coverage: near edges the map gets
holes instead of guesses. The earlier edge filter (discard everything
within 4 px of a jump in 1/z) removed 15 % of all pixels, including 5–8 % of the good ones (27 %
for PointDiT), and was removed.

**Limits**

- The zone grows in every direction, so a slanted surface next to an edge (floor in front of a
  chair) can count as "between" and is removed too.
- Jumps smaller than about 4 % (twice `fly_margin`) are only cut at the core.
- The floor far away changes by more than 4 % per pixel and counts as core beyond about 10 m.
- Edges of the model that are a few pixels off the real edge are not flying pixels and stay. In
  the benchmark this is most of the remaining error at edges (thin objects such as chair legs at
  the wrong depth): 10 % of the filled pixels directly at edges are off by more than 10 %
  (Depth Pro 2 L), where the old edge filter filled only a quarter of these pixels.

A 3D neighbour filter (a point needs enough neighbours within a radius that grows with depth)
was tested as well: gentler, but it caught only half as many flying pixels and took ten times
longer on the GPU (13 ms instead of 1.3 ms).

| Parameter | Default | Meaning |
|---|---|---|
| `fly_core` | 0.04 | relative depth change in the 3×3 window that counts as ramp core, 0 = filter off |
| `fly_grow` | 6 px | how far from the core the flat ends of the ramp are searched |
| `fly_margin` | 0.02 | how clearly a pixel must lie between foreground and background |

### Step 3: seam filter on the filled pixels

Step 0 only sees the model depth, so it cannot tell whether a model pixel fits the measurement
next to it. Where it does not, a filled pixel floats in front of or behind the measured surface
(orange lines parallel to the surface in the viewer). These are model errors, not fusion errors:
filled with model × global scale only, 10.5 % of the filled pixels next to measurements do not
fit; the fusion repairs most of them (2.1 % left), and 96 % of the rest were already wrong in the
model alone. The fusion cannot pull them, because the model sees an edge there and the
correction field is cut at model edges.

Rule: a filled pixel with measured pixels in its `seam_win` × `seam_win` window must match the
nearest or the farthest of them within `seam_tol` (relative); otherwise it is removed. In
addition, the ramp test of step 0 runs once more on the merged depth (filled pixels only).
The inside of large holes (no measured neighbours) is not touched. Measured pixels are never
removed.

Benchmark (Depth Pro 2 B, 4 recordings, `--hold-px 128`, step 0 still with 3 px / 3 %):

| | large holes AbsRel / cov | edge bleed / cov |
|---|---|---|
| without (`seam_tol=0`) | 3.71 % / 98 % | 10.3 % / 87 % |
| **`seam_tol=0.02`, `seam_win=7`** | **3.28 % / 96 %** | **0.4 % / 43 %** |
| `seam_tol=0.03` | 3.28 % / 96 % | 0.5 % / 46 % |

The edge band loses about half of its filled pixels: holes instead of floating points.

| Parameter | Default | Meaning |
|---|---|---|
| `seam_tol` | 0.02 | allowed relative deviation from the measured neighbours, 0 = filter off |
| `seam_win` | 7 px | window in which measured neighbours are searched |

## ROS node

`depth_completion_node.py` follows the communication rules of the pipeline
([../README.md](../README.md#communication)): one thread, no timer, the raw depth is the trigger.
It keeps the last colour image and the last depth image and processes a frame as soon as both
have the same stamp. It publishes only `/camera/completed/depth/image_raw`; colour and
`camera_info` are taken from the bridge by the later stages. Every 5 s it logs:

```
completion: in 14.2 Hz | out 8.1 Hz | latency 180 ms | convert 0.6 | model 53.0 | fusion 12.1 | publish 1.4 ms
```

## Code and tools

| File | Content |
|---|---|
| `depth_models.py` | models, `load_model(name)` |
| `depth_fusion.py` | `fill` (steps 0–3), `ramp_pixels`, `seam_pixels`, `global_scale`, `GradientFusion` |
| `depth_completion_node.py` | ROS node (step 3 of the pipeline) |
| `viewer.py` | Rerun viewer (local window, or `--serve` for a Rerun viewer on another machine) with the three steps side by side. Top: RGB, sensor depth, model depth with the flying-pixel filter (removed pixels magenta), merged depth with the seam filter (removed pixels magenta). Bottom, in 3D: sensor only, model only, merged (filled points orange, removed magenta), merged (all in RGB). Live via ROS or offline with `--frames a.npz b.npz` (one scene per file, chosen in the recording list at the top left); filter switchable with `--set fly_core=0`, `--eval` shows the error below 3 m as a curve |
| `bench/` | offline benchmark without ROS, with its own documentation and all results: [bench/README.md](bench/README.md) |

```bash
python navigation/mapping/depth_completion/viewer.py
```

```bash
python navigation/mapping/depth_completion/viewer.py --frames rosbags/frames/octomap.npz rosbags/frames/rosbag.npz
```

By default the viewer opens the standard Rerun window. With `--serve` it opens no window but
starts a gRPC server on port 9876 (e.g. on the robot PC). From another machine in the network,
connect a Rerun viewer of the same version (0.44):

```bash
rerun --connect rerun+http://rmc-lx0481:9876/proxy
```
