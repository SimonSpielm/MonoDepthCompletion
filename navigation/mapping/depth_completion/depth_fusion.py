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
Measured pixels are never changed. A hole is harmless, a point in mid-air is not.

Used by the ROS node (depth_completion_node.py), the viewer (viewer.py) and the
offline benchmark (bench/), so all of them always run the same code.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- gradient fusion (GPU)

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
        depth within mis_win x mis_win cells at least twice as well.
    Inputs and output are torch tensors (float32, same device).
    """

    def __init__(self, down=2, lam=1.0, mu=1e-4, sigma_edge=0.05, outlier=1.0, iters=80, tol=1e-4,
                 mis_tol=0.15, mis_win=15):
        self.down, self.lam, self.mu = down, lam, mu
        self.sigma_edge, self.outlier = sigma_edge, outlier
        self.iters, self.tol = iters, tol
        self.mis_tol, self.mis_win = mis_tol, mis_win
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
            near = _pool(torch.where(ok, gM, torch.full_like(gM, 1e3)), self.mis_win, "min")
            far = _pool(torch.where(ok, gM, torch.full_like(gM, -1e3)), self.mis_win, "max")
            best = torch.minimum(torch.abs(zlog - near), torch.abs(zlog - far))
            moved = (torch.abs(r) > self.mis_tol) & (best < 0.5 * torch.abs(r))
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


def jump_edges(est, edge_jump, edge_grow, w=5):
    """Depth edges of est, dilated by edge_grow px (find the edge -> zone around it).

    An edge is a jump of more than edge_jump [1/m] in inverse depth q = 1/z inside a w×w window.
    Measured in 1/z, a flat surface such as the floor changes evenly at any distance (a
    plane is linear in 1/z) and is not mistaken for an edge, while the soft ramp the model draws
    between an object at 1.5 m and a wall at 3 m is a jump of ~0.33 1/m.
    """
    v = est > 0
    q = torch.where(v, 1.0 / torch.where(v, est, torch.ones_like(est)), torch.zeros_like(est))
    qmax = F.max_pool2d(q[None, None], w, 1, w // 2)[0, 0]
    qmin = -F.max_pool2d(-torch.where(v, q, torch.full_like(q, 1e9))[None, None], w, 1, w // 2)[0, 0]
    edge = v & (qmax - qmin > edge_jump)
    if edge_grow > 0:
        g = 2 * edge_grow + 1
        edge = F.max_pool2d(edge[None, None].float(), g, 1, edge_grow)[0, 0] > 0
    return edge


def _pool(x, w, mode):
    """w x w max / min filter of an (H, W) map, same size."""
    x = x[None, None]
    return (F.max_pool2d(x, w, 1, w // 2) if mode == "max" else -F.max_pool2d(-x, w, 1, w // 2))[0, 0]


def ramp_pixels(z, core=0.04, grow=3, margin=0.03):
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


def flying_pixels(z, k=7, rtol=0.02, frac=0.5):
    """3D filter for flying pixels of a depth map z [m] (0 / inf = invalid); removes them.

    A point on a surface has many neighbours that are also close in 3D; a point on the ramp a
    model draws between foreground and background lies alone between the two surfaces. For each
    pixel, the k x k image neighbours count as close if their depth differs by less than rtol * z
    (in an organised point cloud the lateral distance is bounded by the window, so this is a
    3D radius that grows with z). Pixels with fewer than frac of their valid neighbours close
    are flying and set to inf.
    The window is walked offset by offset on shifted views of the padded map, counting into two
    image-sized buffers, so memory stays O(H*W) instead of O(k*k*H*W).
    Returns (z_out, flying mask)."""
    H, W = z.shape
    r = k // 2
    v = torch.isfinite(z) & (z > 0)
    zz = torch.where(v, z, torch.zeros_like(z))
    zp = F.pad(zz, (r, r, r, r))                                       # 0 = invalid / outside
    tol = rtol * zz
    n_valid = torch.zeros_like(zz)
    n_close = torch.zeros_like(zz)
    for dy in range(k):
        for dx in range(k):
            if dy == r and dx == r:
                continue                                               # not the pixel itself
            nb = zp[dy:dy + H, dx:dx + W]
            nv = nb > 0
            n_valid += nv
            n_close += nv & ((nb - zz).abs() < tol)
    fly = v & (n_close < frac * n_valid.clamp_min(1))
    return torch.where(fly, torch.full_like(z, float("inf")), z), fly


@torch.inference_mode()
def fill(depth_m, pred, fusion, prev_log_s=None, ema=0.3, fly_core=0.04, fly_grow=3,
         fly_margin=0.03, fly_k=0, fly_rtol=0.02, fly_frac=0.5, edge_jump=0.0, edge_grow=4):
    """Fills the holes of depth_m. Returns (completed [m], log_s); 0 = empty.

    depth_m: sensor depth [m], 0 = hole. pred: model depth [m], inf = invalid. Both torch
    tensors (H, W) on the same device. fusion: a GradientFusion kept over frames (warm start).
    prev_log_s: global scale of the previous frame (log), ema: its smoothing over time.

    Flying-pixel filter on the model depth, before everything else (removed pixels are not
    filled): ramp_pixels with fly_core (0 = off), fly_grow [px], fly_margin; optionally also
    the 3D neighbour filter flying_pixels with fly_k [px] (0 = off, default), fly_rtol, fly_frac.
    Old edge filter (jump_edges), off by default, kept for comparison: edge_jump [1/m] = jump in
    1/z that counts as an edge, edge_grow [px] = zone around it in which nothing is filled.
    """
    valid = depth_m > 0
    inf = torch.full_like(pred, float("inf"))
    if fly_core > 0:                                                     # 0. flying pixels
        pred = torch.where(ramp_pixels(pred, fly_core, int(fly_grow), fly_margin), inf, pred)
    if fly_k > 0:
        pred, _ = flying_pixels(pred, int(fly_k), fly_rtol, fly_frac)
    est, log_s = global_scale(depth_m, pred, prev_log_s, ema)            # 1. global scale
    est = fusion(depth_m, est)                                           # 2. local correction
    keep = est > 0                                                       # old edge filter
    if edge_jump > 0:
        keep &= ~jump_edges(est, edge_jump, edge_grow)
    filled = torch.where(valid, depth_m, torch.where(keep, est, torch.zeros_like(est)))
    return filled, log_s
