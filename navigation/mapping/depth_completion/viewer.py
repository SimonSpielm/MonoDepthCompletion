#!/usr/bin/env python3
"""
Viewer for the depth completion in Rerun: a local Rerun window by default, or with --web the
Rerun web viewer in the local network. It shows the three steps of the node side by side:

    top:     RGB | sensor depth | model depth + flying-pixel filter | merged depth + seam filter
    bottom:  3D: sensor only | model only | merged (filled orange) | merged (all in RGB)

Model depth = model prediction times the global scale; pixels removed by the flying-pixel
filter are magenta (image and cloud). Merged = measurement where the sensor measured, filled
holes elsewhere; filled pixels removed by the seam filter are magenta. All depth images use the
same colour scale (turbo, 0 m to --max-depth), so equal colours mean equal depth; hovering
shows the depth in metres. All views are synchronised; the 3D views can be rotated (left
drag), panned (right drag) and zoomed (scroll).

Runs exactly the code of the ROS node (depth_models.py + depth_fusion.fill), only with a display.

    python navigation/mapping/depth_completion/viewer.py                         # live, ROS 2
    python navigation/mapping/depth_completion/viewer.py --web                   # web viewer
    python navigation/mapping/depth_completion/viewer.py --frames a.npz b.npz    # offline, no ROS
    python navigation/mapping/depth_completion/viewer.py --model moge --num-tokens 2400
    python navigation/mapping/depth_completion/viewer.py --set fly_core=0        # filter off
    python navigation/mapping/depth_completion/viewer.py --eval                  # + error below 3 m

Offline, every frames.npz becomes its own recording; choose the scene in the recording list at
the top left. Live mode subscribes the raw bridge topics (--color, --depth, --info).

Default model: Depth Pro 2 B in streaming mode (as the node); --per-frame for single images.

By default the script spawns the standard Rerun viewer (a local window). With --web it opens no
window but serves the data (gRPC, port 9876) and the web viewer (port 9090) on all interfaces and
prints the link; open it in a browser on any machine in the local network (e.g. when the script
runs on the robot PC).

--eval adds the error below 3 m as curves over time (AbsRel [%], MAE [cm]). For that, random
32 px blocks of measured pixels are hidden, filled and compared with the measurement; this
costs a second fill per frame.
"""
import argparse
import math
import os
import socket
import sys
import threading
import time

# The LN/cissy environment prepends a Conan cache whose numpy 1.26.4 shadows this env's
# numpy 2.x; pyarrow (rerun) needs >= 2.0. Same filter as depth_completion_node.py.
sys.path = [p for p in sys.path if "conan_cache" not in p]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth_fusion import GradientFusion, fill, ramp_pixels  # noqa: E402
from depth_models import MODELS, load_model  # noqa: E402

FUSION_KEYS = ("down", "lam", "mu", "sigma_edge", "outlier", "iters", "tol", "mis_tol", "mis_win")
INT_KEYS = ("down", "iters", "mis_win", "fly_grow", "seam_win")
FILLED_COLOR = (255, 140, 0)
REMOVED_COLOR = (255, 0, 255)
NEAR_M = 3.0


# ---------------------------------------------------------------- frame sources

def offline_frames(path):
    """Frames of a frames.npz: (rgb, depth [m], fx, fy, cx, cy). Principal point = image centre."""
    data = np.load(path)
    for i in range(len(data["depth"])):
        rgb, depth = data["rgb"][i], data["depth"][i].astype(np.float32)
        H, W = depth.shape
        fx = 0.5 * W / math.tan(math.radians(float(data["fov_x"][i])) / 2)
        yield rgb, depth, fx, fx, W / 2, H / 2


def live_frames(a):
    """Newest RGB/depth pair from ROS 2 with the intrinsics of the latest camera_info."""
    import rclpy
    from message_filters import ApproximateTimeSynchronizer, Subscriber
    from sensor_msgs.msg import CameraInfo, Image
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline_io import qos_buffer, qos_latched, qos_trigger   # QoS of the pipeline

    def to_rgb(msg):
        ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}[msg.encoding]
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * ch]
        img = img.reshape(msg.height, msg.width, ch)[..., :3]
        return np.ascontiguousarray(img[..., ::-1] if msg.encoding.startswith("bgr") else img)

    def to_depth(msg):
        if msg.encoding == "32FC1":
            d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
            return np.nan_to_num(d.copy(), nan=0.0, posinf=0.0)
        d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return d.astype(np.float32) * 0.001

    rclpy.init()
    node = rclpy.create_node("depth_completion_viewer")
    lock, state = threading.Lock(), {"pair": None, "info": None}

    def on_pair(c, d):
        with lock:
            state["pair"] = (c, d)

    subs = [Subscriber(node, Image, a.color, qos_profile=qos_buffer()),
            Subscriber(node, Image, a.depth, qos_profile=qos_trigger())]
    sync = ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.02)
    sync.registerCallback(on_pair)
    node.create_subscription(CameraInfo, a.info, lambda m: state.__setitem__("info", m), qos_latched())
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        while rclpy.ok():
            with lock:
                pair, state["pair"] = state["pair"], None
            info = state["info"]
            if pair is None or info is None:
                time.sleep(0.005)
                continue
            rgb, depth = to_rgb(pair[0]), to_depth(pair[1])
            H, W = rgb.shape[:2]
            if depth.shape != (H, W):
                depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
            s = W / info.width                      # camera_info may be for another resolution
            yield rgb, depth, info.k[0] * s, info.k[4] * s, info.k[2] * s, info.k[5] * s
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


# ---------------------------------------------------------------- display

def holdout_error(depth, d_t, pred, fusion_kw, fill_kw, log_s, rng):
    """AbsRel [%] and MAE [cm] below NEAR_M on hidden 32 px blocks of measured pixels, or None."""
    H, W = depth.shape
    pick = rng.random((-(-H // 32), -(-W // 32))) < 0.15
    blocks = np.kron(pick, np.ones((32, 32), bool))[:H, :W] & (depth > 0)
    hidden = torch.where(torch.from_numpy(blocks).to(d_t.device), torch.zeros_like(d_t), d_t)
    f, _ = fill(hidden, pred, GradientFusion(**fusion_kw), log_s, **fill_kw)
    f = f.cpu().numpy()
    m = blocks & (f > 0) & (depth < NEAR_M)
    if m.sum() < 50:
        return None
    err = np.abs(f[m] - depth[m])
    return 100 * float((err / depth[m]).mean()), 100 * float(err.mean())


def blueprint(model_name, evaluate, scenes=False):
    image = lambda path, name: rrb.Spatial2DView(origin=path, name=name)
    # same start view for all clouds: slightly beside and above the camera, looking forward.
    # orbital: left drag rotates around the target, right drag pans, scroll zooms, double click
    # on a point centres it
    eye = rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, position=(1.2, -1.2, -0.8),
                            look_target=(0.0, 0.0, 2.0), eye_up=(0.0, -1.0, 0.0))
    cloud = lambda path, name: rrb.Spatial3DView(origin="cloud", contents=path, name=name, eye_controls=eye)
    rows = [rrb.Horizontal(image("image/rgb", "1 RGB"), image("image/sensor", "Sensor depth"),
                           image("image/model", f"2 {model_name} + filter (magenta = removed)"),
                           image("image/merged", "3 Merged + seam filter (magenta = removed)")),
            rrb.Horizontal(cloud("cloud/sensor/**", "Depth only (sensor)"),
                           cloud("cloud/model/**", f"RGB only ({model_name} + filter)"),
                           cloud("cloud/merged/**", "Merged (filled orange, removed magenta)"),
                           cloud("cloud/merged_rgb/**", "Merged (all in RGB)"))]
    shares = [1, 2]
    if evaluate:
        rows.append(rrb.Horizontal(rrb.TimeSeriesView(origin="error/absrel", name="AbsRel < 3 m [%]"),
                                   rrb.TimeSeriesView(origin="error/mae", name="MAE < 3 m [cm]")))
        shares = [1, 2, 0.7]
    return rrb.Blueprint(rrb.Vertical(*rows, row_shares=shares),
                         # with several scenes the left panel stays open: its recording list is
                         # where the scene is chosen
                         rrb.BlueprintPanel(state="expanded" if scenes else "collapsed"),
                         rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="expanded"))


def backproject(depth, rgb, fx, fy, cx, cy, stride, max_depth):
    """Points (N, 3) in the camera frame (x right, y down, z forward) and their colours."""
    d = depth[::stride, ::stride]
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    m = (d > 0) & (d < max_depth)
    z = d[m]
    pts = np.stack([(u[m] - cx) / fx * z, (v[m] - cy) / fy * z, z], axis=1)
    return pts, rgb[::stride, ::stride][m]


def open_recording(name, a, first, model_name, scenes=False):
    """One recording (= one scene in the recording list). The first one starts the viewer (local
    window, or with --web the gRPC server and the web viewer), the others connect to it."""
    rec = rr.RecordingStream("depth_completion_viewer", recording_id=name)
    if first and not a.web:
        # standard Rerun viewer, a local window; it keeps at most --memory-limit
        rec.spawn(memory_limit=a.memory_limit)
    elif first:
        host = socket.gethostname()
        # no local window: serve the data and the web viewer in the local network. The server
        # keeps at most --memory-limit and drops the oldest frames beyond that, so logging never
        # blocks. The browser loads the page from :9090 and the data from :9876; allow that
        # origin (CORS), by hostname or by IP.
        rec.serve_grpc(grpc_port=9876, server_memory_limit=a.memory_limit, cors_allow_origin=["http://*:9090"])
        rr.serve_web_viewer(web_port=9090, open_browser=False, connect_to=f"rerun+http://{host}:9876/proxy")
        print(f"Rerun web viewer: http://{host}:9090/?url=rerun%2Bhttp://{host}:9876/proxy", flush=True)
    else:
        rec.connect_grpc("rerun+http://127.0.0.1:9876/proxy")
    rr.send_recording_name(name, recording=rec)
    rec.send_blueprint(blueprint(model_name, a.eval, scenes), make_active=True, make_default=True)
    rec.log("cloud", rr.ViewCoordinates.RDF, static=True)
    # overlay on the model depth: class 0 fully transparent, so only removed pixels are drawn
    # (opaque magenta) and the turbo colours of the depth below stay unchanged
    for path in ("image/model/removed", "image/merged/removed"):
        rec.log(path, rr.AnnotationContext([rr.AnnotationInfo(0, "kept", (0, 0, 0, 0)),
                                            rr.AnnotationInfo(1, "removed", (*REMOVED_COLOR, 255))]),
                static=True)
    return rec


def run(rec, frames, model, a, fusion_kw, fill_kw):
    fusion, log_s, rng, err = GradientFusion(**fusion_kw), None, np.random.default_rng(0), None
    depth_img = lambda d: rr.DepthImage(d, meter=1.0, colormap="turbo", depth_range=(0.0, a.max_depth))
    n, last = 0, time.perf_counter()
    for i, (rgb, depth, fx, fy, cx, cy) in enumerate(frames):
        fov_x = math.degrees(2 * math.atan(rgb.shape[1] / (2 * fx)))
        pred = model(rgb, fov_x)
        d_t = torch.from_numpy(depth).to(model.dev)
        masks = {}
        filled, log_s = fill(d_t, pred, fusion, log_s, masks=masks, **fill_kw)
        filled = filled.cpu().numpy()
        removed = masks["model_removed"].cpu().numpy()
        seam = masks["seam_removed"].cpu().numpy()
        unfiltered = masks["unfiltered"].cpu().numpy()
        est = pred.cpu().numpy() * math.exp(log_s)
        est = np.where(np.isfinite(est), est, 0).astype(np.float32)   # model x global scale
        measured = depth > 0

        rec.set_time("frame", sequence=i)
        rec.log("image/rgb", rr.Image(rgb))
        rec.log("image/sensor", depth_img(depth))
        rec.log("image/model", depth_img(np.where(removed, 0, est).astype(np.float32)))
        rec.log("image/model/removed", rr.SegmentationImage(removed.astype(np.uint8), opacity=1.0, draw_order=1.0))
        rec.log("image/merged", depth_img(filled))
        rec.log("image/merged/removed", rr.SegmentationImage(seam.astype(np.uint8), opacity=1.0, draw_order=1.0))

        bp = lambda d: backproject(d, rgb, fx, fy, cx, cy, a.stride, a.max_depth)
        points = lambda d, col=None: (lambda p, c: rr.Points3D(p, colors=c if col is None else col, radii=-1.5))(*bp(d))
        rec.log("cloud/sensor", points(depth))
        rec.log("cloud/model/kept", points(np.where(removed, 0, est)))
        rec.log("cloud/model/removed", points(np.where(removed, est, 0), REMOVED_COLOR))
        rec.log("cloud/merged/measured", points(np.where(measured, filled, 0)))
        rec.log("cloud/merged/filled", points(np.where(measured, 0, filled), FILLED_COLOR))
        rec.log("cloud/merged/removed", points(np.where(seam, unfiltered, 0), REMOVED_COLOR))
        rec.log("cloud/merged_rgb", points(filled))

        if a.eval:
            e = holdout_error(depth, d_t, pred, fusion_kw, fill_kw, log_s, rng)
            if e:
                err = e
                rec.log("error/absrel", rr.Scalars(e[0]))
                rec.log("error/mae", rr.Scalars(e[1]))

        n += 1
        now = time.perf_counter()
        if now - last >= 2.0:
            print(f"{n / (now - last):5.1f} Hz | global scale {math.exp(log_s):.3f} | "
                  f"holes {100 * (~measured).mean():.0f} % | removed: model {100 * removed.mean():.1f} %, "
                  f"seam {100 * seam.mean():.1f} %"
                  + (f" | error <3 m {err[0]:.2f} % / {err[1]:.1f} cm" if err else ""), flush=True)
            n, last = 0, now


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="depthpro2-b", choices=MODELS)
    ap.add_argument("--num-tokens", type=int, default=2400, help="MoGe only")
    ap.add_argument("--per-frame", action="store_true", help="Depth Pro 2 only: every image on its own instead of streaming")
    ap.add_argument("--window", type=int, default=4, help="Depth Pro 2 streaming: frames attended (incl. current)")
    ap.add_argument("--set", nargs="*", default=[], help="parameters, e.g. fly_core=0.04 fly_grow=3 fly_margin=0.03 down=4")
    ap.add_argument("--frames", nargs="+", help="offline: play frames.npz files (one scene each) instead of ROS")
    ap.add_argument("--eval", action="store_true", help="error below 3 m on hidden blocks (costs a second fill)")
    ap.add_argument("--stride", type=int, default=1, help="every n-th pixel in the point clouds")
    ap.add_argument("--max-depth", type=float, default=10.0, help="[m] range of colours and clouds")
    ap.add_argument("--color", default="/camera/color/image_raw")
    ap.add_argument("--depth", default="/camera/depth/image_raw")
    ap.add_argument("--info", default="/camera/color/camera_info")
    ap.add_argument("--web", action="store_true", help="serve the web viewer in the local network instead of a local window")
    ap.add_argument("--memory-limit", default="8GB", help="data kept by the viewer; oldest frames dropped beyond")
    a = ap.parse_args()

    params = {k: float(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    params = {k: (int(v) if k in INT_KEYS else v) for k, v in params.items()}
    fusion_kw = {k: v for k, v in params.items() if k in FUSION_KEYS}
    fill_kw = {k: v for k, v in params.items() if k not in FUSION_KEYS}

    print(f"Loading {a.model} ...")
    model = load_model(a.model, a.num_tokens, stream=not a.per_frame, window=a.window)
    if a.frames:
        for k, path in enumerate(a.frames):
            name = os.path.splitext(os.path.basename(path))[0]
            print(f"Scene {name}")
            rec = open_recording(name, a, k == 0, a.model, len(a.frames) > 1)
            run(rec, offline_frames(path), model, a, fusion_kw, fill_kw)
            rec.flush()
            if getattr(model, "reset", None):
                model.reset()                       # streaming models: no context across scenes
        if a.web:                                   # the server lives in this process
            print("All scenes logged; the server keeps running (Ctrl+C to quit).", flush=True)
            while True:
                time.sleep(1)
        print("All scenes logged.")
    else:
        run(open_recording("live", a, True, a.model), live_frames(a), model, a, fusion_kw, fill_kw)


if __name__ == "__main__":
    main()
