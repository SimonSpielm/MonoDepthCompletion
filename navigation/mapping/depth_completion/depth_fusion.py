"""
Depth completion without ROS: sensor depth with holes + prediction of a monocular model
(depth_models.py) -> completed depth. Entry point is fill(). See README.md.

  0. Flying-pixel filter on the model depth. The model draws depth discontinuities as a soft
     ramp; exactly there the sensor often measures nothing, so the ramp would end up as points
     between foreground and background in the map. Only the ramp is removed (ramp_pixels: steep
     core, grown into pixels that lie between foreground and background), the surfaces on both
     sides stay. Removed pixels are never filled.
  1. Global scale: median(measurement / prediction), smoothed over time (ema).
  2. Gradient fusion: correction field c with log D = log M + c that matches the measurements,
     is smooth along surfaces (the model provides the shape) and does not act across edges.
     Preconditioned CG on the GPU.
  3. Seam filter: filled pixels that do not match the measured pixels next to them are removed
     (seam_pixels), plus the ramp test once more on the merged depth.
Measured pixels are never changed. A hole is harmless, a point in mid-air is not.

Used by the ROS node (depth_completion_node.py), the viewer (viewer.py) and the
offline benchmark (bench/), so all of them always run the same code.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- helpers

def _block_stats(z, m, f):
    """Masked mean, variance and coverage per f×f block (avg_pool = cv2 INTER_AREA)."""
    H, W = z.shape
    h, w = H // f, W // f
    m = m[: h * f, : w * f].float()
    zm = z[: h * f, : w * f] * m
    pool = lambda a: F.avg_pool2d(a[None, None], f, f)[0, 0]
    frac = pool(m)
    fi = 1.0 / torch.clamp(frac, min=1e-6)
    mean = pool(zm) * fi
    var = torch.clamp(pool(zm * zm) * fi - mean ** 2, min=0)
    mean = torch.where(frac == 0, torch.zeros_like(mean), mean)
    return mean, var, frac


def _pool(x, w, mode):
    """w x w max / min filter of an (H, W) map, same size."""
    x = x[None, None]
    return (F.max_pool2d(x, w, 1, w // 2) if mode == "max" else -F.max_pool2d(-x, w, 1, w // 2))[0, 0]


# ---------------------------------------------------------------- 0. flying-pixel filter

def ramp_pixels(z, core=0.04, grow=6, margin=0.02):
    """Flying pixels of a model depth map z [m] (0 / inf = invalid): the ramp the model draws
    across a depth discontinuity, without the surfaces on either side. Returns a mask.

    1. Core: the depth changes by more than `core` (relative) inside the 3x3 window. No real
       surface is that steep against the viewing ray, so these pixels are surely on a ramp.
    2. Zone: the core dilated by `grow` px; only here more than the core may be removed.
    3. Between: foreground = smallest, background = largest depth in a (2 grow + 3) window,
       which reaches across the core onto both sides. A pixel is between if it lies more than
       `margin` behind the foreground and more than `margin` in front of the background.
    Removed: core | (zone & between). Pixels on the object (~ foreground) or on the wall behind
    it (~ background) stay, the flat ends of the ramp go. Five pooling passes, ~1 ms on a GPU.
    Limits: the zone grows in every direction, so a slanted surface next to an edge (floor in
    front of a chair) can count as between; jumps below ~2 margin are only cut at the core; the
    floor itself counts as core beyond ~10 m (relative change per pixel grows with distance)."""
    v = torch.isfinite(z) & (z > 0)
    lo = torch.where(v, z, torch.full_like(z, 1e9))
    hi = torch.where(v, z, torch.zeros_like(z))
    c = v & (_pool(hi, 3, "max") - _pool(lo, 3, "min") > core * z)
    if grow <= 0:
        return c
    w = 2 * grow + 3
    between = v & (z > _pool(lo, w, "min") * (1 + margin)) & (z < _pool(hi, w, "max") / (1 + margin))
    zone = _pool(c.float(), 2 * grow + 1, "max") > 0
    return c | (zone & between)


# ---------------------------------------------------------------- 1. global scale

def global_scale(depth_m, pred, prev_log_s=None, ema=0.3):
    """Model depth times the median of measurement / model (every 4th pixel), smoothed over time.
    Returns (scaled prediction with 0 = invalid, log of the scale)."""
    pvalid = torch.isfinite(pred) & (pred > 0)
    sub = ((depth_m > 0) & pvalid)[::4, ::4]
    log_s = prev_log_s if prev_log_s is not None else 0.0
    if int(sub.sum()) > 200:
        ratio = depth_m[::4, ::4][sub] / pred[::4, ::4][sub]
        cur = float(torch.log(torch.quantile(ratio, 0.5) if ratio.numel() <= 16_000_000
                              else ratio.median()))
        log_s = cur if prev_log_s is None else (1 - ema) * prev_log_s + ema * cur
    return torch.where(pvalid, pred * math.exp(log_s), torch.zeros_like(pred)), log_s


# ---------------------------------------------------------------- 2. gradient fusion (GPU)

class GradientFusion:
    """Local correction of the model depth M towards the measurement Z, in log depth:
    log D = log M + c.

    The correction field c has to satisfy three things at once (least squares):
      1. Data:       c ≈ r = log Z - log M where a measurement exists (weight wm).
      2. Smoothness: c barely changes between neighbours (weight lam), except across edges of
                     the model depth, where the coupling exp(-|Δ log M| / sigma_edge) becomes
                     weak. The shape comes from the model, only the scale from the sensor.
      3. Decay:      c is pulled slightly towards 0 (mu). Without nearby measurements the model
                     depth with the global scale remains.
    Minimised is  Σ wm·(c - r)² + Σ w_neighbour·(c_i - c_j)² + Σ mu·c²,  a linear system with a
    sparse symmetric matrix, solved on a grid downsampled by `down` with preconditioned CG
    (iters iterations, warm start from the previous frame). c is then upsampled bilinearly.

    Measurement weight wm per grid cell:
      - coverage: share of measured pixels in the cell (below 20 %: not used),
      - edges: less weight for spread of model depth or residual inside the cell,
      - outliers: less weight far from the median residual (scale `outlier`, log units),
      - neighbouring object: where model and sensor edges are a few pixels apart, the sensor
        already sees the object in front while the model still sees the one behind; that
        residual would bend the whole object. A measurement is dropped if it is off by more
        than `mis_tol` from the model at its own cell but fits the nearest or farthest model
        depth within mis_win x mis_win cells at least twice as well. Deviations above
        `gross_tol` are tested in the wider gross_win window (a strip of wall seen up to 30 px
        below a black monitor's model edge pulled the whole monitor backwards).
    Inputs and output are torch tensors (float32, same device).
    """

    def __init__(self, down=2, lam=1.0, mu=1e-4, sigma_edge=0.05, outlier=1.0, iters=80, tol=1e-4,
                 mis_tol=0.15, mis_win=15, gross_tol=0.5, gross_win=51):
        self.down, self.lam, self.mu = down, lam, mu
        self.sigma_edge, self.outlier = sigma_edge, outlier
        self.iters, self.tol = iters, tol
        self.mis_tol, self.mis_win = mis_tol, mis_win
        self.gross_tol, self.gross_win = gross_tol, gross_win
        self._c_prev = None      # warm start with the correction field of the previous frame

    @staticmethod
    def _apply(c, diag, wx, wy):
        """Matrix-vector product of the system: (wm + mu + degree)·c - Σ neighbour weight·c_neighbour."""
        out = diag * c
        out[:, :-1] -= wx * c[:, 1:]
        out[:, 1:] -= wx * c[:, :-1]
        out[:-1, :] -= wy * c[1:, :]
        out[1:, :] -= wy * c[:-1, :]
        return out

    def _cg(self, b, diag, wx, wy, x):
        """Conjugate gradients with Jacobi (diagonal) preconditioning, starting at x."""
        r = b - self._apply(x, diag, wx, wy)
        z = r / diag
        p = z.clone()
        rz = (r * z).sum()
        bn = torch.sqrt((b * b).sum()) + 1e-12
        for i in range(self.iters):
            Ap = self._apply(p, diag, wx, wy)
            alpha = rz / torch.clamp((p * Ap).sum(), min=1e-30)
            x = x + alpha * p
            r = r - alpha * Ap
            # convergence test only every 10 iterations: each test forces a GPU synchronisation
            if i % 10 == 9 and bool(torch.sqrt((r * r).sum()) < self.tol * bn):
                break
            z = r / diag
            rz_new = (r * z).sum()
            p = z + (rz_new / torch.clamp(rz, min=1e-30)) * p
            rz = rz_new
        return x

    def __call__(self, depth_m, est):
        f = self.down
        H, W = depth_m.shape
        pv = est > 0
        both = (depth_m > 0) & pv
        zero = torch.zeros_like(est)
        logM = torch.where(pv, torch.log(torch.where(pv, est, torch.ones_like(est))), zero)
        logZ = torch.where(both, torch.log(torch.where(both, depth_m, torch.ones_like(est))), zero)

        gM, gMvar, gMfrac = _block_stats(logM, pv, f)
        r, rvar, frac = _block_stats(torch.where(both, logZ - logM, zero), both, f)
        zlog, _, _ = _block_stats(logZ, both, f)
        ok = gMfrac > 0.5

        # measurement weights: coverage, edges, outliers, neighbouring object
        wm = torch.where(frac < 0.2, torch.zeros_like(frac), frac)
        wm = wm * torch.exp(-(torch.sqrt(gMvar) + torch.sqrt(rvar)) / self.sigma_edge)
        has = wm > 0
        if bool(has.any()):
            rh = r[has]
            med = torch.quantile(rh, 0.5) if rh.numel() <= 16_000_000 else rh.median()
            wm = wm * (1.0 / (1.0 + ((r - med) / self.outlier) ** 2))
        if self.mis_tol > 0:
            def fits_elsewhere(win):
                near = _pool(torch.where(ok, gM, torch.full_like(gM, 1e3)), win, "min")
                far = _pool(torch.where(ok, gM, torch.full_like(gM, -1e3)), win, "max")
                return torch.minimum(torch.abs(zlog - near), torch.abs(zlog - far)) < 0.5 * torch.abs(r)
            moved = (torch.abs(r) > self.mis_tol) & fits_elsewhere(self.mis_win)
            if self.gross_tol > 0:
                moved = moved | ((torch.abs(r) > self.gross_tol) & fits_elsewhere(self.gross_win))
            wm = torch.where(moved, torch.zeros_like(wm), wm)

        # edge-aware smoothness
        wx = self.lam * torch.exp(-torch.abs(torch.diff(gM, dim=1)) / self.sigma_edge) \
            * (ok[:, 1:] & ok[:, :-1])
        wy = self.lam * torch.exp(-torch.abs(torch.diff(gM, dim=0)) / self.sigma_edge) \
            * (ok[1:, :] & ok[:-1, :])
        deg = torch.zeros_like(gM)
        deg[:, :-1] += wx
        deg[:, 1:] += wx
        deg[:-1, :] += wy
        deg[1:, :] += wy

        x = self._c_prev if (self._c_prev is not None and self._c_prev.shape == gM.shape) \
            else torch.zeros_like(gM)
        x = self._cg(wm * r, wm + self.mu + deg, wx, wy, x)
        self._c_prev = x
        c_full = F.interpolate(x[None, None], (H, W), mode="bilinear", align_corners=False)[0, 0]
        return torch.where(pv, est * torch.exp(c_full), zero)


# ---------------------------------------------------------------- 3. seam filter

def seam_pixels(merged, measured, win=7, tol=0.02):
    """Filled pixels that do not fit the measurement next to them. Returns a mask.

    Where a filled pixel has measured pixels within its win x win window, its depth has to match
    the nearest or the farthest of them within `tol` (relative). Otherwise it is a layer slightly
    in front of or behind the measured surface (the fusion did not match the sensor exactly), or
    it lies between foreground and background. Filled pixels without measured neighbours (the
    inside of large holes) are not tested here."""
    lo = _pool(torch.where(measured, merged, torch.full_like(merged, 1e9)), win, "min")
    hi = _pool(torch.where(measured, merged, torch.zeros_like(merged)), win, "max")
    fits = ((merged - lo).abs() <= tol * lo) | ((merged - hi).abs() <= tol * hi)
    return ~measured & (merged > 0) & (hi > 0) & ~fits


# ---------------------------------------------------------------- all steps

@torch.inference_mode()
def fill(depth_m, pred, fusion, prev_log_s=None, ema=0.3, fly_core=0.04, fly_grow=6, fly_margin=0.02,
         seam_win=7, seam_tol=0.02, masks=None):
    """Fills the holes of depth_m. Returns (completed [m], log_s); 0 = empty.

    depth_m: sensor depth [m], 0 = hole. pred: model depth [m], inf = invalid. Both torch
    tensors (H, W) on the same device. fusion: a GradientFusion kept over frames (warm start).
    prev_log_s: global scale of the previous frame (log), ema: its smoothing over time.
    fly_core, fly_grow, fly_margin: flying-pixel filter (ramp_pixels), fly_core=0 switches it off.
    seam_win, seam_tol: seam filter on the filled pixels (seam_pixels), seam_tol=0 switches it off.
    masks: optional dict, receives "model_removed" (step 0), "seam_removed" (step 3) and "unfiltered"
    (merged depth before step 3), for display.
    """
    measured = depth_m > 0
    no = torch.zeros_like(measured)
    ramp = ramp_pixels(pred, fly_core, int(fly_grow), fly_margin) if fly_core > 0 else no
    pred = torch.where(ramp, torch.full_like(pred, float("inf")), pred)  # 0. flying pixels
    est, log_s = global_scale(depth_m, pred, prev_log_s, ema)            # 1. global scale
    est = fusion(depth_m, est)                                           # 2. local correction
    merged = torch.where(measured, depth_m, est)
    seam, unfiltered = no, merged
    if seam_tol > 0:                                                     # 3. seam / flying fills
        seam = seam_pixels(merged, measured, int(seam_win), seam_tol)
        if fly_core > 0:
            seam = seam | (~measured & ramp_pixels(merged, fly_core, int(fly_grow), fly_margin))
        merged = torch.where(seam, torch.zeros_like(merged), merged)
    if masks is not None:
        masks.update(model_removed=ramp, seam_removed=seam, unfiltered=unfiltered)
    return merged, log_s
