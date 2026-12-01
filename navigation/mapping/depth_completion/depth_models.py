"""
Monocular depth models behind one common interface, without ROS.

    model = load_model("moge", num_tokens=600)
    depth = model(rgb, fov_x)     # rgb (H, W, 3) uint8, fov_x [deg] or None
                                  # -> torch tensor (H, W) [m] on model.dev, invalid = inf

Used by the ROS node (depth_completion_node.py), the viewer (viewer.py) and the
offline benchmark (bench/), so all of them call a model the same way.

Models (runtime and accuracy: bench/README.md):
  moge        MoGe-2 vitl            package moge (default of the ROS node, 600 tokens, 29 Hz on an A6000)
  moge2-s     MoGe-2 vits-normal     package moge
  moge2-b     MoGe-2 vitb-normal     package moge
  moge2-l-normal  MoGe-2 vitl-normal package moge
  moge3-l     MoGe-3 vitl            package moge; refinement only with CUDA (flex_gemm/Triton)
  depthpro2-s|b|l|h  Apple Depth Pro 2   package depth_pro_2, weights for research use only
  pointdit-l  PointDiT-L 512         Google, Apache-2.0; code checkout in POINTDIT_DIR (default
                                     ~/src/pointdit), frozen DINOv3 encoder under the DINOv3 licence
"""
import math
import os
import sys
import types

import numpy as np
import torch

MOGE = {"moge": "Ruicheng/moge-2-vitl",
        "moge2-s": "Ruicheng/moge-2-vits-normal",
        "moge2-b": "Ruicheng/moge-2-vitb-normal",
        "moge2-l-normal": "Ruicheng/moge-2-vitl-normal",
        "moge3-l": "Ruicheng/moge-3-vitl",
        "moge3-g": "Ruicheng/moge-3-vitg"}
DEPTHPRO = ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h")
POINTDIT = ("pointdit-l",)
MODELS = tuple(MOGE) + DEPTHPRO + POINTDIT
MAX_DEPTH = 50.0   # [m] anything beyond (sky) counts as invalid


def default_device():
    return "cuda" if torch.cuda.is_available() else \
        "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(name, num_tokens=1200, device=None, stream=True, window=4, refine=None):
    """num_tokens applies to MoGe only, refine to MoGe-3 only (refinement steps, None = 3 with
    CUDA, else 0), stream/window to Depth Pro 2 only (default: streaming mode, window 4)."""
    if name in MOGE:
        return MoGe(MOGE[name], num_tokens, device, refine)
    if name in DEPTHPRO:
        return DepthPro2(name, device, stream, window)
    if name in POINTDIT:
        return PointDiT(device)
    raise ValueError(f"unknown model '{name}', available: {', '.join(MODELS)}")


def _invalid_to_inf(d):
    bad = ~torch.isfinite(d) | (d <= 0) | (d > MAX_DEPTH)
    return torch.where(bad, torch.full_like(d, float("inf")), d)


class MoGe:
    """MoGe-2 or MoGe-3. The field of view (fov_x) is passed in, so the depth is metric."""

    def __init__(self, repo, num_tokens=1200, device=None, refine=None):
        self.dev = torch.device(device or default_device())
        self.num_tokens = num_tokens
        self.kw = {}
        load_kw = {}
        if "moge-3" in repo:
            if refine is None:
                refine = 3 if self.dev.type == "cuda" else 0
            self.kw["refine_steps"] = refine
            if refine == 0:            # the refinement needs flex_gemm (CUDA/Triton)
                try:
                    import flex_gemm  # noqa: F401
                except ImportError:
                    _stub_flex_gemm()
                load_kw = {"model_kwargs": {"refiner": None}}
            from moge.model.v3 import MoGeModel
        else:
            from moge.model.v2 import MoGeModel
        self.model = MoGeModel.from_pretrained(repo, **load_kw).to(self.dev).eval()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    @torch.inference_mode()
    def __call__(self, rgb, fov_x):
        img = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1).float() / 255.0
        # use_fp16 uses CUDA autocast internally and fails on MPS
        out = self.model.infer(img, fov_x=fov_x, num_tokens=self.num_tokens,
                               use_fp16=self.dev.type == "cuda", **self.kw)
        d = out["depth"].float()
        if "mask" in out:
            d = torch.where(out["mask"].bool(), d, torch.full_like(d, float("inf")))
        return _invalid_to_inf(d)


def _stub_flex_gemm():
    """Placeholder so that moge.model.v3 can be imported without flex_gemm (refinement off)."""
    if "flex_gemm" in sys.modules:
        return
    root, nn_, ops = (types.ModuleType(n) for n in ("flex_gemm", "flex_gemm.nn", "flex_gemm.ops"))
    for name in ("SubmanifoldConv3d", "SparsePool3d", "SparseUpsample3d"):
        setattr(nn_, name, torch.nn.Module)
    ops.NeighborCache = object
    root.nn, root.ops = nn_, ops
    sys.modules.update({"flex_gemm": root, "flex_gemm.nn": nn_, "flex_gemm.ops": ops})


class DepthPro2:
    """Apple Depth Pro 2. stream=True (default): live stream (unbuffered), attends to the
    previous window - 1 frames (default window 4) and is temporally more stable, at a higher cost
    per frame that
    grows with the window; the focal length is fixed at the first frame,
    so one instance serves one camera with a fixed image size. stream=False: every image on its
    own (deterministic, used by the offline benchmark)."""

    def __init__(self, name="depthpro2-s", device=None, stream=True, window=4):
        from depth_pro_2 import create_model_and_transforms
        self.model, self.transform = create_model_and_transforms(
            name, device=torch.device(device or default_device()))
        self.model.eval()
        self.dev = next(self.model.parameters()).device
        self.use_stream, self.window, self.stream = stream, window, None

    def reset(self):
        """Start a new stream (new scene or camera): forget the previous frames."""
        self.stream = None

    @torch.inference_mode()
    def __call__(self, rgb, fov_x):
        f_px = None if fov_x is None else 0.5 * rgb.shape[1] / math.tan(math.radians(fov_x) / 2)
        x = self.transform(np.ascontiguousarray(rgb))
        if self.use_stream:
            if self.stream is None:
                self.stream = self.model.stream(window=self.window, f_px=f_px, mode="unbuffered")
            d = self.stream.step(x)[-1]["depth"]
        else:
            d = self.model.infer(x, f_px=f_px)["depth"]
        return _invalid_to_inf(d.float())


class PointDiT:
    """PointDiT-L 512 (Xu et al., ICML 2026): pixel-space diffusion of the point map, 3 Euler steps
    from zeros (deterministic), conditioned on frozen DINOv3 features.

    The image is resized (aspect kept) to ~1024 tokens of 16 px (the training budget, e.g.
    688x384 for 1280x720), the point map is resized back with nearest, as in the official
    code. The prediction is affine invariant: scale and a 3D shift (training centres every
    point map on its mean). With the known field of view the shift follows from the
    projection x / z = u / f, y / z = v / f (linear least squares, principal point at the
    image centre); the scale is left to the fusion (global scale).

    Post-processing: the raw map has pixel noise and a faint 16 px patch grid on flat
    surfaces. A bilateral filter on log z at model resolution (9 px, range sigma 8 %) smooths
    them while keeping depth edges; the map is then resized back with nearest (bilinear adds
    ramps across the edges). On our recordings this lowers the pixels with a local depth jump
    from 17 % to 9 %."""

    CKPT = "pretrained/pointditl-512-mixdata-nodinov3-240c1a4f.pth"

    def __init__(self, device=None, steps=3, tokens=1024, bilateral=(9, 0.08)):
        root = os.environ.get("POINTDIT_DIR", os.path.expanduser("~/src/pointdit"))
        sys.path.insert(0, root)
        from denoiser import Denoiser
        args = types.SimpleNamespace(
            model="PointDiT-L/16", img_size=512, attn_dropout=0.0, proj_dropout=0.0,
            attention_type="torch", feature_embedding_type="dinov3_vitl16",
            dinov3_use_intermediate_layers=True, dinov3_num_intermediate_layers=4,
            feature_embedding_lr_scale=0.0, P_mean=-0.8, P_std=0.8, t_eps=5e-2, noise_scale=1.0,
            ema_decay1=0.9999, ema_decay2=0.9996, num_sampling_steps=steps,
            generate_noise_scale=0.0, sample_t_eps=0.0, exclude_invalid_gt=True,
            center_shift_point=True, sky_loss_weight=0.0, force_zero_t_ratio=None,
            noise_fill_invalid=False)
        model = Denoiser(args)
        # the encoder is re-initialised randomly in __init__, so load it afterwards (as main.py)
        enc = os.path.join(os.environ.get("DINOV3_WEIGHTS_DIR", os.path.join(root, "pretrained/dinov3")),
                           "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        model.net.y_embedder.load_state_dict(torch.load(enc, map_location="cpu"), strict=True)
        ck = torch.load(os.path.join(root, self.CKPT), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        model.load_state_dict(ck.get("model_ema1", {}), strict=False)   # EMA weights, as in eval
        self.dev = torch.device(device or default_device())
        self.model = model.to(self.dev).eval()
        self.tokens, self.patch, self.bilateral = tokens, 16, bilateral

    @torch.inference_mode()
    def __call__(self, rgb, fov_x):
        H, W = rgb.shape[:2]
        img = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1)[None].float() / 127.5 - 1.0
        f = (self.tokens * self.patch ** 2 / (H * W)) ** 0.5
        h = max(self.patch, round(H * f / self.patch) * self.patch)
        w = max(self.patch, round(W * f / self.patch) * self.patch)
        img = torch.nn.functional.interpolate(img, (h, w), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            p = self.model.generate(img)
        p = p[0].float()                                            # (3, h, w), affine invariant
        z = p[2] + self._z_shift(p, fov_x)
        if self.bilateral:
            z = self._smooth(z, *self.bilateral)
        z = torch.nn.functional.interpolate(z[None, None], (H, W), mode="nearest")[0, 0]
        return _invalid_to_inf(torch.where(z > 0, z, torch.full_like(z, float("inf"))))

    @staticmethod
    def _smooth(z, d, sigma):
        """Bilateral filter on log z (d px window, range sigma relative); z <= 0 stays."""
        import cv2
        zn = z.cpu().numpy()
        bad = ~(zn > 0)
        lz = np.log(np.where(bad, 1.0, zn)).astype(np.float32)
        lz = cv2.bilateralFilter(lz, d, sigma, d / 2)
        return torch.from_numpy(np.where(bad, zn, np.exp(lz))).to(z.device)

    @staticmethod
    def _z_shift(p, fov_x):
        """z shift of the affine-invariant point map p (3, h, w).

        For a focal length f the 3D shift (tx, ty, tz) follows from (x + tx) / (z + tz) = u / f,
        (y + ty) / (z + tz) = v / f (linear least squares, principal point at the image centre).
        The model has its own idea of the field of view (on our recordings 1.4-1.8x the real
        focal length), and forcing the real one biases tz badly, so f is searched as well
        (log grid around the real one, then refined) and the f with the smallest residual is
        taken, as MoGe does without a given field of view."""
        _, h, w = p.shape
        st = max(1, round((h * w / 4096) ** 0.5))                  # ~64x64 samples suffice
        q = p[:, ::st, ::st].reshape(3, -1).cpu().double()          # small: solve on the CPU
        v, u = torch.meshgrid(torch.arange(0, h, st, dtype=torch.float64),
                              torch.arange(0, w, st, dtype=torch.float64), indexing="ij")
        u, v = u.reshape(-1) + 0.5 - w / 2, v.reshape(-1) + 0.5 - h / 2
        one, zero = torch.ones_like(u), torch.zeros_like(u)

        def solve(f):
            a, b = u / f, v / f
            A = torch.cat([torch.stack([one, zero, -a], 1), torch.stack([zero, one, -b], 1)])
            r = torch.cat([a * q[2] - q[0], b * q[2] - q[1]])
            t = torch.linalg.lstsq(A, r[:, None]).solution[:, 0]
            return float((A @ t - r[:, None][:, 0]).pow(2).mean()), float(t[2])

        f0 = 0.5 * w / math.tan(math.radians(fov_x if fov_x else 60.0) / 2)
        grid = f0 * np.exp(np.linspace(np.log(0.5), np.log(3.0), 25))
        k = min(range(len(grid)), key=lambda i: solve(grid[i])[0])
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        return min((solve(f) for f in np.linspace(lo, hi, 15)), key=lambda x: x[0])[1]
