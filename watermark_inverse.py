import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _ellipse_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _project_triangle_sse(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Minimize sum(w * (a*x + b - y)^2) on {0 <= a <= 1, 0 <= b <= 1 - a}."""
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return 1.0, 0.0

    mx = float(np.sum(w * x) / w_sum)
    my = float(np.sum(w * y) / w_sum)
    dx = x - mx
    dy = y - my
    vx = float(np.sum(w * dx * dx))
    if vx > 1e-10:
        a_u = float(np.sum(w * dx * dy) / vx)
        b_u = my - a_u * mx
        if 0.0 <= a_u <= 1.0 and 0.0 <= b_u <= 1.0 - a_u + 1e-9:
            a_c = float(np.clip(a_u, 0.0, 1.0))
            return a_c, float(np.clip(b_u, 0.0, 1.0 - a_c))

    candidates: list[tuple[float, float]] = []

    denom1 = float(np.sum(w * x * x))
    a1 = float(np.clip(np.sum(w * x * y) / denom1, 0.0, 1.0)) if denom1 > 1e-12 else 1.0
    candidates.append((a1, 0.0))

    xm1 = x - 1.0
    ym1 = y - 1.0
    denom2 = float(np.sum(w * xm1 * xm1))
    a2 = float(np.clip(np.sum(w * xm1 * ym1) / denom2, 0.0, 1.0)) if denom2 > 1e-12 else 1.0
    candidates.append((a2, 1.0 - a2))

    candidates.append((0.0, float(np.clip(my, 0.0, 1.0))))

    best_ab = candidates[0]
    best_sse = float("inf")
    for a_c, b_c in candidates:
        err = a_c * x + b_c - y
        sse = float(np.sum(w * err * err))
        if sse < best_sse:
            best_sse = sse
            best_ab = (a_c, b_c)
    return best_ab


def _huber_irls_rgb(X: np.ndarray, Y: np.ndarray, step_fn, delta: float = 0.04, iters: int = 10):
    """Run joint-RGB Huber + trimmed IRLS and return (a_vec, b_vec, median_rgb_err)."""
    w = np.ones((X.shape[0],), dtype=np.float64)
    a_vec = np.ones((3,), dtype=np.float64)
    b_vec = np.zeros((3,), dtype=np.float64)
    for it in range(iters):
        if float(np.sum(w)) <= 1e-8:
            break
        a_vec, b_vec = step_fn(X, Y, w)
        r = np.linalg.norm(a_vec[None, :] * X + b_vec[None, :] - Y, axis=1)
        w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-8))
        if it >= 3:
            med_r = float(np.median(r))
            cutoff = max(0.12, 3.5 * med_r)
            w = np.where(r > cutoff, 0.0, w)
    med_err = float(np.median(np.linalg.norm(a_vec[None, :] * X + b_vec[None, :] - Y, axis=1)))
    return a_vec.astype(np.float32), b_vec.astype(np.float32), med_err


def _step_alpha(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    ws = max(float(np.sum(w)), 1e-12)
    mx = np.sum(w[:, None] * X, axis=0) / ws
    my = np.sum(w[:, None] * Y, axis=0) / ws
    dx = X - mx[None, :]
    dy = Y - my[None, :]
    den = float(np.sum(w[:, None] * dx * dx))
    num = float(np.sum(w[:, None] * dx * dy))

    # Solve min_{0<=a<=1, 0<=b<=1-a} sum(w * ||a*X + b - Y||^2) cleanly even on flat patches.
    cands: list[float] = [0.35, 0.50, 0.65, 0.75, 0.85]
    if den > 1e-10:
        reg = 0.0005 * ws
        cands.append(float(np.clip((num + reg * 0.65) / (den + reg), 0.05, 1.0)))
        cands.append(float(np.clip(num / den, 0.05, 1.0)))
    # Also test active simplex constraints b_c = 1 - a -> a = (1 - my_c) / (1 - mx_c)
    for c in range(3):
        if 1.0 - mx[c] > 0.05:
            a_bnd = (1.0 - my[c]) / (1.0 - mx[c])
            if 0.05 <= a_bnd <= 1.0:
                cands.append(float(a_bnd))

    best_a = 0.65
    best_b = np.clip(my - best_a * mx, 0.0, 1.0 - best_a)
    best_obj = float("inf")
    w_col = w[:, None]
    for a_c in cands:
        b_c = np.clip(my - a_c * mx, 0.0, 1.0 - a_c)
        err = a_c * X + b_c[None, :] - Y
        sse = float(np.sum(w_col * (err * err))) / ws
        # Weak prior breaks flat-patch ties toward physically typical translucency without shifting sloped fits.
        obj = sse + 1e-5 * ((a_c - 0.65) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_a = a_c
            best_b = b_c

    return np.full((3,), best_a, dtype=np.float64), best_b


def _step_multiply(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    denom = np.maximum(np.sum(w[:, None] * X * X, axis=0), 1e-12)
    a = np.clip(np.sum(w[:, None] * X * Y, axis=0) / denom, 0.0, 1.0)
    return a, np.zeros((3,), dtype=np.float64)


def _step_screen(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    xm1 = X - 1.0
    ym1 = Y - 1.0
    denom = np.maximum(np.sum(w[:, None] * xm1 * xm1, axis=0), 1e-12)
    a = np.clip(np.sum(w[:, None] * xm1 * ym1, axis=0) / denom, 0.0, 1.0)
    return a, 1.0 - a


def _step_affine6(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    a = np.ones((3,), dtype=np.float64)
    b = np.zeros((3,), dtype=np.float64)
    for c in range(3):
        a[c], b[c] = _project_triangle_sse(X[:, c], Y[:, c], w)
    return a, b


def _compute_t_phys(orig_f: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray, tol: float = 0.025) -> np.ndarray:
    """Upper bound on watermark strength t(x, y) from physical pixel bounds [0, 1]."""
    t_phys = np.ones(orig_f.shape[:2], dtype=np.float32)
    for c in range(3):
        upper_gap = float(1.0 - (a_vec[c] + b_vec[c]))
        if upper_gap > 0.08:
            bound = (1.0 - orig_f[..., c] + tol) / upper_gap
            t_phys = np.minimum(t_phys, bound)
        b_c = float(b_vec[c])
        if b_c > 0.08:
            bound = (orig_f[..., c] + tol) / b_c
            t_phys = np.minimum(t_phys, bound)
    return np.clip(t_phys, 0.0, 1.0).astype(np.float32)


def _weighted_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    weight: np.ndarray,
    radius: int = 7,
    eps: float = 0.004,
) -> np.ndarray:
    """Confidence-weighted luminance-guided edge-preserving filter."""
    k = 2 * int(radius) + 1
    ksize = (k, k)
    w = weight.astype(np.float32, copy=False)
    g = guide.astype(np.float32, copy=False)
    p = src.astype(np.float32, copy=False)

    w_sum = cv2.boxFilter(w, cv2.CV_32F, ksize, normalize=False) + 1e-6
    mean_I = cv2.boxFilter(w * g, cv2.CV_32F, ksize, normalize=False) / w_sum
    mean_p = cv2.boxFilter(w * p, cv2.CV_32F, ksize, normalize=False) / w_sum
    mean_Ip = cv2.boxFilter(w * g * p, cv2.CV_32F, ksize, normalize=False) / w_sum
    mean_II = cv2.boxFilter(w * g * g, cv2.CV_32F, ksize, normalize=False) / w_sum

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, normalize=True)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, normalize=True)
    return mean_a * g + mean_b


def _denoise_inverse_luma_y(
    restored_rgb: np.ndarray,
    t_map: np.ndarray,
    a_min_map: np.ndarray,
    dilated_bin: np.ndarray,
    min_alpha_keep: float,
    strength: float = 0.85,
    res_scale: float = 1.0,
) -> np.ndarray:
    """Suppress 1/a-amplified inverse-blend luminance grain & isolated impulse speckles while keeping anime lines crisp."""
    den_str = float(np.clip(strength, 0.0, 1.0))
    if den_str <= 0.0 or not np.any(dilated_bin > 0):
        return restored_rgb

    ycrcb = cv2.cvtColor(np.clip(restored_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    Y = ycrcb[..., 0].copy()

    # 1. Line-safe isolated impulse despeckler: removes 1-2px amplified pinprick dots without touching continuous lines.
    Y_u8 = (np.clip(Y, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Y_med3 = cv2.medianBlur(Y_u8, 3).astype(np.float32) / 255.0
    dev = Y - Y_med3
    pos_f = (dev > 0.015).astype(np.float32)
    neg_f = (dev < -0.008).astype(np.float32)
    k3 = np.ones((3, 3), dtype=np.float32)
    k3[1, 1] = 0.0
    pos_nbrs = cv2.filter2D(pos_f, cv2.CV_32F, k3, borderType=cv2.BORDER_REFLECT_101)
    neg_nbrs = cv2.filter2D(neg_f, cv2.CV_32F, k3, borderType=cv2.BORDER_REFLECT_101)
    is_impulse = (
        (((dev > 0.018) & (pos_nbrs <= 1.1)) | ((dev < -0.022) & (neg_nbrs <= 0.5)))
        & (dilated_bin > 0)
    )
    if np.any(is_impulse):
        Y = np.where(is_impulse, Y_med3, Y).astype(np.float32)

    # 2. Amplification-adaptive two-pass edge-preserving bilateral filter inside watermark bbox.
    ys, xs = np.where(dilated_bin > 0)
    H, W = Y.shape
    pad = max(12, int(round(14.0 * res_scale)))
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
    sl = (slice(y0, y1), slice(x0, x1))

    Y_sub = Y[sl]
    a_sub = np.maximum(a_min_map[sl], max(0.20, float(min_alpha_keep)))
    amp_sub = 1.0 / a_sub
    dil_sub = dilated_bin[sl] > 0

    Y_m3_sub = cv2.medianBlur((np.clip(Y_sub, 0.0, 1.0) * 255.0).round().astype(np.uint8), 3).astype(np.float32) / 255.0
    g_med = np.hypot(cv2.Sobel(Y_m3_sub, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Y_m3_sub, cv2.CV_32F, 0, 1, ksize=3))

    # Measure high-frequency grain on smooth watermark pixels so clean noiseless renders stay bit-sharp.
    smooth_wm = dil_sub & (g_med < 0.055)
    if int(smooth_wm.sum()) >= 32:
        hp_est = np.abs(Y_sub - cv2.GaussianBlur(Y_sub, (0, 0), sigmaX=0.9))
        noise_p75 = float(np.percentile(hp_est[smooth_wm], 75))
    else:
        noise_p75 = 0.002

    if noise_p75 < 0.00045:
        ycrcb[..., 0] = Y
        out_rgb = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
        outside = dilated_bin == 0
        if np.any(outside):
            out_rgb[outside] = restored_rgb[outside]
        return out_rgb

    amp_p90 = float(np.percentile(amp_sub[dil_sub], 90)) if np.any(dil_sub) else 1.5
    noise_scale = float(np.clip(noise_p75 / 0.0045, 0.45, 1.15))
    sig_c1 = float(np.clip(0.030 * min(amp_p90, 2.2) * noise_scale, 0.018, 0.072))
    sig_s1 = float(max(2.2, 2.5 * res_scale))
    sig_c2 = float(np.clip(0.80 * sig_c1, 0.014, 0.058))
    sig_s2 = float(max(3.5, 4.0 * res_scale))

    Y_b1 = cv2.bilateralFilter(Y_sub, d=5, sigmaColor=sig_c1, sigmaSpace=sig_s1)
    Y_b2 = cv2.bilateralFilter(Y_b1, d=7, sigmaColor=sig_c2, sigmaSpace=sig_s2)

    # Protect BOTH macro ink edges (g_med) AND continuous 1-2px thin dark anime lines (panty straps, white frills,
    # thin groin creases) using 4-orientation 3px directional continuity on raw Y_sub (never wiped by medianBlur!).
    ink_guard = np.clip((g_med - 0.22) / 0.18, 0.0, 1.0).astype(np.float32)
    Y_blur_sm = cv2.GaussianBlur(Y_sub, (0, 0), sigmaX=max(1.2, 1.5 * res_scale))
    hp_dark = np.maximum(Y_blur_sm - Y_sub, 0.0).astype(np.float32)
    k_h = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=np.float32) / 3.0
    k_v = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.float32) / 3.0
    k_d1 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32) / 3.0
    k_d2 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32) / 3.0
    line_3px = np.maximum(
        np.maximum(cv2.filter2D(hp_dark, cv2.CV_32F, k_h), cv2.filter2D(hp_dark, cv2.CV_32F, k_v)),
        np.maximum(cv2.filter2D(hp_dark, cv2.CV_32F, k_d1), cv2.filter2D(hp_dark, cv2.CV_32F, k_d2)),
    )
    line_thr = max(0.018, 3.2 * noise_p75)
    thin_line_guard = np.clip((line_3px - line_thr) / 0.018, 0.0, 1.0).astype(np.float32)
    thin_line_guard = cv2.dilate(thin_line_guard, _ellipse_kernel(1), iterations=1)
    total_guard = np.maximum(ink_guard, thin_line_guard)

    amp_gain = np.clip((amp_sub - 1.0) / 0.70, 0.0, 1.0)
    t_sub = t_map[sl]
    dil_soft = (
        np.clip(cv2.GaussianBlur(dil_sub.astype(np.float32), (0, 0), sigmaX=max(1.0, float(res_scale))), 0.0, 1.0)
        * dil_sub.astype(np.float32)
    )
    den_w = (
        np.clip(np.maximum(np.clip(t_sub / 0.18, 0.0, 1.0) * (0.65 + 0.35 * amp_gain), 0.45 * (t_sub > 0.03)), 0.0, 1.0)
        * (1.0 - 0.92 * total_guard)
        * dil_soft
        * den_str
    ).astype(np.float32)

    Y_out = Y.copy()
    Y_out[sl] = np.clip(Y_sub * (1.0 - den_w) + Y_b2 * den_w, 0.0, 1.0)
    ycrcb[..., 0] = Y_out
    out_rgb = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
    outside = dilated_bin == 0
    if np.any(outside):
        out_rgb[outside] = restored_rgb[outside]
    return out_rgb


def _denoise_chroma_ycrcb(
    restored_rgb: np.ndarray,
    t_map: np.ndarray,
    dilated_bin: np.ndarray,
    chroma_denoise: float,
    res_scale: float = 1.0,
) -> np.ndarray:
    """Suppress JPEG 4:2:0 complementary chroma blotches while keeping luminance Y 100% intact."""
    c_strength = float(np.clip(chroma_denoise, 0.0, 1.0))
    if c_strength <= 0.0:
        return restored_rgb

    ycrcb = cv2.cvtColor(np.clip(restored_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    Y = ycrcb[..., 0]
    Cr = ycrcb[..., 1]
    Cb = ycrcb[..., 2]

    w = np.clip(1.0 - 0.75 * t_map, 0.15, 1.0).astype(np.float32)

    r1 = max(5, int(round(7.0 * res_scale)))
    r2 = max(3, int(round(4.0 * res_scale)))
    cr_filt = _weighted_guided_filter(Y, Cr, w, radius=r1, eps=0.004)
    cr_filt = _weighted_guided_filter(Y, cr_filt, w, radius=r2, eps=0.0025)
    cb_filt = _weighted_guided_filter(Y, Cb, w, radius=r1, eps=0.004)
    cb_filt = _weighted_guided_filter(Y, cb_filt, w, radius=r2, eps=0.0025)

    # Suppress residual 1/a-amplified chroma speckles on dark/midtone surfaces without bleeding across color boundaries.
    cr_filt = cv2.bilateralFilter(cr_filt.astype(np.float32), d=5, sigmaColor=0.028, sigmaSpace=max(2.0, 2.5 * res_scale))
    cb_filt = cv2.bilateralFilter(cb_filt.astype(np.float32), d=5, sigmaColor=0.028, sigmaSpace=max(2.0, 2.5 * res_scale))

    # Outside-anchored low-frequency chroma membrane removes residual tint in thick watermark strokes
    # (e.g. yellow COMIC on peach skin) strictly in Cr/Cb without altering luminance Y.
    r_loc_c = max(2, int(round(2.5 * res_scale)))
    loc_range_yc = cv2.dilate(Y, _ellipse_kernel(r_loc_c)) - cv2.erode(Y, _ellipse_kernel(r_loc_c))
    flat_c_gate = np.clip(1.0 - (loc_range_yc - 0.08) / 0.06, 0.0, 1.0).astype(np.float32)
    w_out_c = (np.where(t_map > 0.03, 0.01, 1.0).astype(np.float32) * flat_c_gate).astype(np.float32)
    Y_c_guide = cv2.GaussianBlur(Y, (0, 0), sigmaX=max(2.0, 2.5 * res_scale))
    r_mem_c = max(12, int(round(16.0 * res_scale)))
    cr_ext = _weighted_guided_filter(Y_c_guide, cr_filt, w_out_c, radius=r_mem_c, eps=0.008)
    cb_ext = _weighted_guided_filter(Y_c_guide, cb_filt, w_out_c, radius=r_mem_c, eps=0.008)
    r_c_sm = max(4, int(round(6.0 * res_scale)))
    d_cr = _weighted_guided_filter(Y_c_guide, cr_ext - cr_filt, flat_c_gate, radius=r_c_sm, eps=0.008)
    d_cb = _weighted_guided_filter(Y_c_guide, cb_ext - cb_filt, flat_c_gate, radius=r_c_sm, eps=0.008)
    c_off_mag = np.hypot(d_cr, d_cb)
    c_off_gate = np.clip((c_off_mag - 0.018) / 0.012, 0.0, 1.0)
    d_cr = d_cr * c_off_gate
    d_cb = d_cb * c_off_gate
    mem_c_w = flat_c_gate * np.clip(t_map / 0.25, 0.0, 1.0)
    cr_filt = np.clip(cr_filt + d_cr * mem_c_w, 0.0, 1.0)
    cb_filt = np.clip(cb_filt + d_cb * mem_c_w, 0.0, 1.0)

    Y_blur_cr = cv2.GaussianBlur(Y, (0, 0), sigmaX=max(2.0, 2.5 * res_scale))
    trough_depth = Y_blur_cr - Y
    warm_crease_keep = (
        np.clip((trough_depth - 0.020) / 0.040, 0.0, 1.0)
        * np.clip((Y_blur_cr - 0.72) / 0.08, 0.0, 1.0)
        * np.clip((Y - 0.45) / 0.12, 0.0, 1.0)
        * np.clip((Cr - 0.520) / 0.025, 0.0, 1.0)
        * np.clip((Cr - cr_filt - 0.008) / 0.015, 0.0, 1.0)
    ).astype(np.float32)

    blend = (
        np.clip(cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=max(1.0, float(res_scale))), 0.0, 1.0)
        * dilated_bin.astype(np.float32)
        * (1.0 - 0.85 * warm_crease_keep)
        * c_strength
    )

    out_ycrcb = ycrcb.copy()
    out_ycrcb[..., 1] = Cr * (1.0 - blend) + cr_filt * blend
    out_ycrcb[..., 2] = Cb * (1.0 - blend) + cb_filt * blend

    out_rgb = np.clip(cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
    outside = dilated_bin == 0
    if np.any(outside):
        out_rgb[outside] = restored_rgb[outside]
    return out_rgb


def _is_clear_corner_strip(comp_mask: np.ndarray, H: int, W: int, res_scale: float) -> bool:
    ys, xs = np.where(comp_mask)
    if ys.size == 0 or ys.size > int(0.0020 * H * W):
        return False
    tx, ty = int(xs.min()), int(ys.min())
    tw, th = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    edge_pad = max(2, int(round(2.0 * res_scale)))
    in_bottom_margin = ty >= int(0.945 * H)
    is_tiny_strip = th <= int(0.030 * H) and tw <= int(0.25 * W) and tw >= int(2.0 * th)
    not_border_clipped = (ty + th <= H - edge_pad) and (tx >= edge_pad) and (tx + tw <= W - edge_pad)
    return bool(in_bottom_margin and is_tiny_strip and not_border_clipped)


def _filter_corner_copyright(raw_bin: np.ndarray, res_scale: float) -> tuple[np.ndarray, int]:
    """Exclude tiny horizontal copyright tags tucked along the bottom 5.5% margin."""
    H, W = raw_bin.shape
    rx = max(4, int(round(8.0 * res_scale)))
    ry = max(1, int(round(2.0 * res_scale)))
    grouped = cv2.dilate(
        raw_bin,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2 * rx + 1, 2 * ry + 1)),
    )
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    out_bin = raw_bin.copy()
    filtered = 0
    for gid in range(1, n_lbl):
        bx = int(stats[gid, cv2.CC_STAT_LEFT])
        by = int(stats[gid, cv2.CC_STAT_TOP])
        bw = int(stats[gid, cv2.CC_STAT_WIDTH])
        bh = int(stats[gid, cv2.CC_STAT_HEIGHT])
        sl = (slice(by, by + bh), slice(bx, bx + bw))
        sub_mask = (labels[sl] == gid) & (out_bin[sl] > 0)
        g_area = int(sub_mask.sum())
        if g_area == 0 or g_area > int(0.0020 * H * W):
            continue
        ys, xs = np.where(sub_mask)
        tx = bx + int(xs.min())
        ty = by + int(ys.min())
        th = int(ys.max() - ys.min() + 1)
        tw = int(xs.max() - xs.min() + 1)
        edge_pad = max(2, int(round(2.0 * res_scale)))
        in_bottom_margin = ty >= int(0.945 * H)
        is_tiny_strip = th <= int(0.030 * H) and tw <= int(0.25 * W) and tw >= int(2.0 * th)
        not_border_clipped = (ty + th <= H - edge_pad) and (tx >= edge_pad) and (tx + tw <= W - edge_pad)
        if in_bottom_margin and is_tiny_strip and not_border_clipped:
            out_bin[sl][sub_mask] = 0
            filtered += 1
    return out_bin, filtered


def _directional_outline_inpaint(
    rk_c: np.ndarray,
    oz_dil: np.ndarray,
    Y_rk: np.ndarray,
    Y_open: np.ndarray,
    res_scale: float,
    bad_src_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Propagate background strokes anisotropically along structure-tensor tangents without cross-luma bleed."""
    ys, xs = np.where(oz_dil)
    if ys.size == 0:
        return rk_c
    H, W = oz_dil.shape
    pad = max(14, int(round(18.0 * res_scale)))
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
    sl = (slice(y0, y1), slice(x0, x1))

    rk_sub = rk_c[sl]
    oz_sub = oz_dil[sl]
    y_rk_sub = Y_rk[sl]
    y_open_sub = Y_open[sl]
    bad_sub = bad_src_mask[sl] if bad_src_mask is not None else np.zeros_like(oz_sub, dtype=bool)
    excl_sub = oz_sub | bad_sub

    rk_u8 = (np.clip(rk_sub, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    inp_r = max(4, int(round(5.0 * res_scale)))
    telea_sub = (
        cv2.inpaint(rk_u8, excl_sub.astype(np.uint8) * 255, inpaintRadius=inp_r, flags=cv2.INPAINT_TELEA).astype(
            np.float32
        )
        / 255.0
    )

    y_telea = cv2.cvtColor(np.clip(telea_sub, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
    y_seed = np.where(excl_sub, y_telea, y_rk_sub).astype(np.float32)
    valid = (~excl_sub).astype(np.float32)
    gx = cv2.Sobel(y_seed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_seed, cv2.CV_32F, 0, 1, ksize=3)
    # Exclude excl_sub and its 2px Sobel seam border so clean background pleat tangents dominate cleanly.
    seam_guard = cv2.dilate(excl_sub.astype(np.uint8), _ellipse_kernel(max(2, int(round(2.0 * res_scale))))) > 0
    w_st = np.where(seam_guard, 0.0, 1.0).astype(np.float32)
    sig_st = max(2.8, 3.8 * res_scale)
    w_st_den = cv2.GaussianBlur(w_st, (0, 0), sigmaX=sig_st) + 1e-6
    jxx = cv2.GaussianBlur(w_st * gx * gx, (0, 0), sigmaX=sig_st) / w_st_den
    jxy = cv2.GaussianBlur(w_st * gx * gy, (0, 0), sigmaX=sig_st) / w_st_den
    jyy = cv2.GaussianBlur(w_st * gy * gy, (0, 0), sigmaX=sig_st) / w_st_den

    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (np.pi * 0.5)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2)) / (jxx + jyy + 1e-4)

    k_rad = max(7, int(round(9.0 * res_scale)))
    sig_maj = max(4.5, 6.0 * res_scale)
    sig_min = max(0.55, 0.65 * res_scale)
    coords = np.arange(-k_rad, k_rad + 1, dtype=np.float32)
    dy_g, dx_g = np.meshgrid(coords, coords, indexing="ij")

    h_s, w_s = oz_sub.shape
    num_rgb = np.zeros((h_s, w_s, 3), dtype=np.float32)
    den_w = np.zeros((h_s, w_s), dtype=np.float32)

    thetas = [m * (np.pi / 8.0) for m in range(8)]
    kernels = []
    ang_weights = []
    for th_m in thetas:
        ct, st = float(np.cos(th_m)), float(np.sin(th_m))
        u = dx_g * ct + dy_g * st
        v = -dx_g * st + dy_g * ct
        kern = np.exp(-0.5 * ((u / sig_maj) ** 2 + (v / sig_min) ** 2)).astype(np.float32)
        kern /= float(kern.sum())
        kernels.append(kern)
        ang_weights.append(np.exp(6.5 * coh * np.cos(2.0 * (theta - th_m))).astype(np.float32))

    # Pass A: tangent-only directional interpolation estimates true local luminance across thin dark fold lines.
    num_y = np.zeros((h_s, w_s), dtype=np.float32)
    den_y = np.zeros((h_s, w_s), dtype=np.float32)
    src_y2 = np.stack([y_rk_sub * valid, valid], axis=-1).astype(np.float32)
    for kern, w_ang in zip(kernels, ang_weights):
        fy2 = cv2.filter2D(src_y2, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT_101)
        num_y += fy2[..., 0] * w_ang
        den_y += np.maximum(fy2[..., 1], 0.0) * w_ang
    y_tan = np.where(den_y > 0.01, num_y / np.maximum(den_y, 1e-6), y_open_sub).astype(np.float32)

    # Pass B: 4 radiometric luminance bands guided by y_tan keep dark lines crisp and isolate torn-stocking skin holes.
    for c_b in (0.15, 0.42, 0.68, 0.92):
        wb_src = np.exp(-0.5 * ((y_rk_sub - c_b) / 0.16) ** 2).astype(np.float32)
        wb_tgt = np.exp(-0.5 * ((y_tan - c_b) / 0.16) ** 2).astype(np.float32)
        w_src = valid * wb_src
        src4 = np.empty((h_s, w_s, 4), dtype=np.float32)
        src4[..., :3] = rk_sub * w_src[..., None]
        src4[..., 3] = w_src
        for kern, w_ang in zip(kernels, ang_weights):
            f4 = cv2.filter2D(src4, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT_101)
            wt = wb_tgt * w_ang
            num_rgb += f4[..., :3] * wt[..., None]
            den_w += np.maximum(f4[..., 3], 0.0) * wt

    dir_fill = num_rgb / np.maximum(den_w[..., None], 1e-6)

    # Luminance-isolated Telea fallback prevents dark cloth from bleeding into bright torn-stocking skin holes.
    fb_sub = telea_sub
    bright_need = oz_sub & (y_tan >= 0.65)
    bright_valid = (~excl_sub) & (y_rk_sub >= 0.58)
    dark_valid = (~excl_sub) & (y_rk_sub < 0.72)
    if np.any(bright_need) and int(bright_valid.sum()) >= 16:
        telea_hi = (
            cv2.inpaint(rk_u8, (~bright_valid).astype(np.uint8) * 255, inpaintRadius=inp_r, flags=cv2.INPAINT_TELEA).astype(
                np.float32
            )
            / 255.0
        )
        fb_sub = np.where(bright_need[..., None], telea_hi, fb_sub)
    dark_need = oz_sub & (y_tan < 0.65)
    if np.any(dark_need) and int(dark_valid.sum()) >= 16:
        telea_lo = (
            cv2.inpaint(rk_u8, (~dark_valid).astype(np.uint8) * 255, inpaintRadius=inp_r, flags=cv2.INPAINT_TELEA).astype(
                np.float32
            )
            / 255.0
        )
        fb_sub = np.where(dark_need[..., None], telea_lo, fb_sub)

    cov_w = np.clip(den_w / 0.015, 0.0, 1.0)[..., None]
    out_sub = dir_fill * cov_w + fb_sub * (1.0 - cov_w)

    res = rk_c.copy()
    res[sl] = np.where(oz_sub[..., None], np.clip(out_sub, 0.0, 1.0), rk_sub)
    return res


def _complete_cluster_strokes(
    orig_f: np.ndarray,
    bg_f: np.ndarray,
    raw_bin: np.ndarray,
    dilated_bin: np.ndarray,
    terr_map: np.ndarray,
    clusters: list[tuple[str, np.ndarray, np.ndarray]],
    eff_edge_band: int,
    res_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Absorb adjacent low-contrast same-color missed watermark strokes without touching straps, hair, or hearts."""
    H, W = raw_bin.shape
    clean_out0 = (dilated_bin == 0).astype(np.float32)
    if int(clean_out0.sum()) < 64:
        return bg_f, raw_bin, dilated_bin, terr_map, np.zeros((H, W), dtype=bool), 0

    r_bg = max(18, int(round(26.0 * res_scale)))
    ksize = (2 * r_bg + 1, 2 * r_bg + 1)
    r_sm = max(2, int(round(3.0 * res_scale)))
    k_sm = _ellipse_kernel(r_sm)
    k_c1 = _ellipse_kernel(1)
    min_comp_area = max(14, int(round(18.0 * res_scale * res_scale)))
    margin_bottom = int(0.945 * H)
    near_rim = cv2.dilate(raw_bin, _ellipse_kernel(max(2, int(round(2.0 * res_scale))))) > 0

    orig_ycc = cv2.cvtColor(np.clip(orig_f, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)
    orig_y = orig_ycc[..., 0]
    orig_loc_range = cv2.dilate(orig_y, k_sm) - cv2.erode(orig_y, k_sm)

    def _luma_bilateral_bg(w_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        num_rgb = np.zeros_like(orig_f)
        num_rgb2 = np.zeros_like(orig_f)
        den = np.zeros((H, W), dtype=np.float32)
        for c_b in (0.15, 0.42, 0.68, 0.92):
            wb = np.exp(-0.5 * ((orig_y - c_b) / 0.14) ** 2).astype(np.float32)
            ws = w_mask * wb
            f_w = np.maximum(cv2.boxFilter(ws, cv2.CV_32F, ksize, normalize=False), 0.0)
            f_rgb = cv2.boxFilter(orig_f * ws[..., None], cv2.CV_32F, ksize, normalize=False)
            f_rgb2 = cv2.boxFilter((orig_f * orig_f) * ws[..., None], cv2.CV_32F, ksize, normalize=False)
            num_rgb += f_rgb * wb[..., None]
            num_rgb2 += f_rgb2 * wb[..., None]
            den += f_w * wb
        den_safe = np.maximum(den, 1e-5)
        mean_rgb = np.clip(num_rgb / den_safe[..., None], 0.0, 1.0)
        mean_rgb2 = num_rgb2 / den_safe[..., None]
        rgb_std = np.sqrt(np.sum(np.maximum(mean_rgb2 - mean_rgb * mean_rgb, 0.0), axis=-1))
        rgb_std = np.where(den > 4.0, rgb_std, 1.0).astype(np.float32)
        return mean_rgb, rgb_std

    completed_all = np.zeros((H, W), dtype=bool)
    completed_tex_all = np.zeros((H, W), dtype=bool)
    comp_cid = np.full((H, W), -1, dtype=np.int32)
    comp_score = np.full((H, W), np.inf, dtype=np.float32)
    bg_fixed = bg_f.copy()
    bg_loc_bank: list[np.ndarray | None] = [None] * len(clusters)
    bg_tex_bank: list[np.ndarray | None] = [None] * len(clusters)

    k_c_tex = 2 * max(18, int(round(24.0 * res_scale))) + 1
    _tex_base_cache: tuple[np.ndarray, np.ndarray] | None = None
    raw_bridged_mask: np.ndarray | None = None

    def _loc_chroma_stats(w_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        den_c = np.maximum(cv2.boxFilter(w_mask, cv2.CV_32F, (k_c_tex, k_c_tex), normalize=False), 1e-5)
        crl = cv2.boxFilter(orig_ycc[..., 1] * w_mask, cv2.CV_32F, (k_c_tex, k_c_tex), normalize=False) / den_c
        cbl = cv2.boxFilter(orig_ycc[..., 2] * w_mask, cv2.CV_32F, (k_c_tex, k_c_tex), normalize=False) / den_c
        cr2 = cv2.boxFilter((orig_ycc[..., 1] ** 2) * w_mask, cv2.CV_32F, (k_c_tex, k_c_tex), normalize=False) / den_c
        cb2 = cv2.boxFilter((orig_ycc[..., 2] ** 2) * w_mask, cv2.CV_32F, (k_c_tex, k_c_tex), normalize=False) / den_c
        c_std = np.sqrt(np.maximum(cr2 - crl * crl, 0.0) + np.maximum(cb2 - cbl * cbl, 0.0))
        return crl, cbl, c_std

    bg_loc0, _ = _luma_bilateral_bg(clean_out0)

    for k_idx, (_, a_vec, b_vec) in enumerate(clusters):
        seed_k = (raw_bin > 0) & (terr_map == k_idx)
        if int(seed_k.sum()) < 24:
            continue

        # Chromatic tinted clusters (red/pink/blue/yellow) search wider word gaps; faint neutral tints stay tightly attached.
        ref_pred = (a_vec - 1.0) * 0.90 + b_vec
        pred_chroma = float(np.max(ref_pred) - np.min(ref_pred))
        is_vivid = pred_chroma >= 0.075
        max_corr = max(24.0, 36.0 * res_scale) if is_vivid else max(10.0, 15.0 * res_scale)
        max_seed_gap = max(14.0, 20.0 * res_scale) if is_vivid else max(3.5, 4.5 * res_scale)

        dist_to_seed = cv2.distanceTransform((~seed_k).astype(np.uint8), cv2.DIST_L2, 5)
        corridor = (raw_bin == 0) & (dist_to_seed <= max_corr)
        if not np.any(corridor):
            continue

        dp0 = (a_vec[None, None, :] - 1.0) * bg_loc0 + b_vec[None, None, :]
        den0 = np.sum(dp0 * dp0, axis=-1) + 1e-6
        tp0 = np.sum((orig_f - bg_loc0) * dp0, axis=-1) / den0
        dperp0 = np.linalg.norm((orig_f - bg_loc0) - np.clip(tp0, 0.0, 1.0)[..., None] * dp0, axis=-1)

        w1 = (clean_out0 * np.where((tp0 > 0.20) & (dperp0 < 0.050), 0.02, 1.0)).astype(np.float32)
        bg_loc, bg_rgb_std = _luma_bilateral_bg(w1)
        bg_loc_bank[k_idx] = bg_loc

        delta_pred = (a_vec[None, None, :] - 1.0) * bg_loc + b_vec[None, None, :]
        pred_norm = np.linalg.norm(delta_pred, axis=-1)
        delta_obs = orig_f - bg_loc
        obs_norm = np.linalg.norm(delta_obs, axis=-1)

        t_proj_loc = np.sum(delta_obs * delta_pred, axis=-1) / (pred_norm * pred_norm + 1e-6)
        d_perp_loc = np.linalg.norm(delta_obs - np.clip(t_proj_loc, 0.0, 1.0)[..., None] * delta_pred, axis=-1)
        cos_sim = np.sum(delta_obs * delta_pred, axis=-1) / (obs_norm * pred_norm + 1e-6)
        t_phys_k = _compute_t_phys(orig_f, a_vec, b_vec, tol=0.025)

        bg_y_loc = cv2.cvtColor(np.clip(bg_loc, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
        dark_scale = np.clip(0.45 + 0.55 * (bg_y_loc / 0.45), 0.45, 1.0).astype(np.float32)
        d_perp_lim = 0.030 if is_vivid else 0.020
        cos_lim = 0.90 if is_vivid else 0.95
        obs_min = 0.038 if is_vivid else 0.055
        t_min = 0.45 if is_vivid else 0.58
        pred_min_map = (0.050 if is_vivid else 0.065) * dark_scale
        obs_min_map = obs_min * dark_scale
        d_perp_map = d_perp_lim * np.maximum(dark_scale, 0.65)
        cand_core = (
            corridor
            & (orig_loc_range <= 0.085)
            & (bg_rgb_std <= 0.065)
            & (pred_norm >= pred_min_map)
            & (obs_norm >= obs_min_map)
            & (t_proj_loc >= t_min)
            & (t_proj_loc <= 1.18)
            & (t_phys_k >= 0.60)
            & (d_perp_loc <= d_perp_map)
            & (cos_sim >= cos_lim)
        )
        if np.any(cand_core):
            closed = cv2.morphologyEx(cand_core.astype(np.uint8), cv2.MORPH_CLOSE, k_c1) & (raw_bin == 0)
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            accepted = np.zeros((H, W), dtype=bool)
            max_span_lim = int(round((85.0 if is_vivid else 42.0) * res_scale))
            med_t_min = 0.55 if is_vivid else 0.65
            for cid in range(1, n_cc):
                area = int(cc_stats[cid, cv2.CC_STAT_AREA])
                if area < min_comp_area:
                    continue
                bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
                by = int(cc_stats[cid, cv2.CC_STAT_TOP])
                bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                sl_c = (slice(by, by + bh), slice(bx, bx + bw))
                comp_sub = (cc_lbl[sl_c] == cid) & cand_core[sl_c]
                if int(comp_sub.sum()) < min_comp_area:
                    continue
                if int((comp_sub & (~near_rim[sl_c])).sum()) < max(6, min_comp_area // 2):
                    continue
                if float(np.min(dist_to_seed[sl_c][comp_sub])) > max_seed_gap:
                    continue
                if max(bw, bh) > max_span_lim or float(np.median(t_proj_loc[sl_c][comp_sub])) < med_t_min:
                    continue
                if by >= margin_bottom:
                    full_sub = np.zeros((H, W), dtype=bool)
                    full_sub[sl_c] = comp_sub
                    if _is_clear_corner_strip(full_sub, H, W, res_scale):
                        continue
                accepted[sl_c] |= comp_sub

            if np.any(accepted):
                fringe = (
                    (cv2.dilate(accepted.astype(np.uint8), _ellipse_kernel(max(1, int(round(2.0 * res_scale))))) > 0)
                    & (raw_bin == 0)
                    & (t_proj_loc >= (0.15 if is_vivid else 0.24))
                    & (t_proj_loc <= 1.22)
                    & (d_perp_loc <= (0.042 if is_vivid else 0.035))
                    & (cos_sim >= (0.82 if is_vivid else 0.88))
                )
                stroke_k = accepted | fringe
                better = stroke_k & (d_perp_loc < comp_score)
                completed_all |= stroke_k
                comp_cid[better] = k_idx
                comp_score[better] = d_perp_loc[better]

        if is_vivid:
            if raw_bridged_mask is None:
                rx_h = max(28, int(round(40.0 * res_scale)))
                ry_h = max(12, int(round(16.0 * res_scale)))
                h_half, w_half = max(16, H // 2), max(16, W // 2)
                r2_u8 = cv2.resize((raw_bin > 0).astype(np.uint8), (w_half, h_half), interpolation=cv2.INTER_NEAREST)
                k_hbr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx_h + 1, 2 * ry_h + 1))
                bridged_u8 = cv2.morphologyEx(r2_u8, cv2.MORPH_CLOSE, k_hbr)
                raw_bridged_mask = (cv2.resize(bridged_u8, (W, H), interpolation=cv2.INTER_NEAREST) > 0) & (raw_bin == 0)
            max_tex_reach = max(120.0, 165.0 * res_scale)
            bridge_corr = raw_bridged_mask & (dist_to_seed <= max_tex_reach)
            if np.any(bridge_corr):
                if _tex_base_cache is None:
                    cr0_t, cb0_t, _ = _loc_chroma_stats(clean_out0)
                    hp_tex_raw = np.abs(orig_y - cv2.GaussianBlur(orig_y, (0, 0), sigmaX=max(1.8, 2.2 * res_scale)))
                    k_tx_l = _ellipse_kernel(max(2, int(round(3.0 * res_scale))))
                    tex_loc = cv2.dilate(hp_tex_raw, k_tx_l).astype(np.float32)
                    _tex_base_cache = (cr0_t, cb0_t, tex_loc)
                cr0_t, cb0_t, tex_local = _tex_base_cache
                cy0_rgb = np.clip(
                    cv2.cvtColor(np.stack([orig_y, cr0_t, cb0_t], axis=-1).astype(np.float32), cv2.COLOR_YCrCb2RGB),
                    0.0,
                    1.0,
                )
                p0_ycc = cv2.cvtColor(
                    np.clip(a_vec[None, None, :] * cy0_rgb + b_vec[None, None, :], 0.0, 1.0).astype(np.float32),
                    cv2.COLOR_RGB2YCrCb,
                )
                dcp0 = p0_ycc[..., 1:3] - np.stack([cr0_t, cb0_t], axis=-1)
                dco0 = orig_ycc[..., 1:3] - np.stack([cr0_t, cb0_t], axis=-1)
                tc0 = np.sum(dco0 * dcp0, axis=-1) / (np.sum(dcp0 * dcp0, axis=-1) + 1e-6)
                cos0 = np.sum(dco0 * dcp0, axis=-1) / (
                    np.linalg.norm(dco0, axis=-1) * np.linalg.norm(dcp0, axis=-1) + 1e-6
                )
                w_c2 = (clean_out0 * np.where((tc0 > 0.18) & (cos0 > 0.75), 0.02, 1.0)).astype(np.float32)
                cr1_t, cb1_t, cstd1_t = _loc_chroma_stats(w_c2)
                cy1_rgb = np.clip(
                    cv2.cvtColor(np.stack([orig_y, cr1_t, cb1_t], axis=-1).astype(np.float32), cv2.COLOR_YCrCb2RGB),
                    0.0,
                    1.0,
                )
                bg_tex_bank[k_idx] = cy1_rgb
                p1_ycc = cv2.cvtColor(
                    np.clip(a_vec[None, None, :] * cy1_rgb + b_vec[None, None, :], 0.0, 1.0).astype(np.float32),
                    cv2.COLOR_RGB2YCrCb,
                )
                dcp1 = p1_ycc[..., 1:3] - np.stack([cr1_t, cb1_t], axis=-1)
                dco1 = orig_ycc[..., 1:3] - np.stack([cr1_t, cb1_t], axis=-1)
                pn_c = np.linalg.norm(dcp1, axis=-1)
                on_c = np.linalg.norm(dco1, axis=-1)
                tc1 = np.sum(dco1 * dcp1, axis=-1) / (pn_c * pn_c + 1e-6)
                d_perp_c = np.linalg.norm(dco1 - np.clip(tc1, 0.0, 1.0)[..., None] * dcp1, axis=-1)
                cos1 = np.sum(dco1 * dcp1, axis=-1) / (on_c * pn_c + 1e-6)

                cand_tex = (
                    bridge_corr
                    & (~completed_all)
                    & (tex_local >= 0.045)
                    & (cstd1_t <= 0.045)
                    & (pn_c >= 0.012)
                    & (on_c >= 0.010)
                    & (tc1 >= 0.30)
                    & (tc1 <= 1.45)
                    & (d_perp_c <= 0.032)
                    & (cos1 >= 0.85)
                )
                if np.any(cand_tex):
                    closed_t = cv2.morphologyEx(cand_tex.astype(np.uint8), cv2.MORPH_CLOSE, k_c1) & (raw_bin == 0)
                    n_tc, tc_lbl, tc_stats, _ = cv2.connectedComponentsWithStats(closed_t, connectivity=8)
                    acc_tex = np.zeros((H, W), dtype=bool)
                    max_tex_span = int(round(120.0 * res_scale))
                    for cid in range(1, n_tc):
                        if int(tc_stats[cid, cv2.CC_STAT_AREA]) < min_comp_area:
                            continue
                        bx = int(tc_stats[cid, cv2.CC_STAT_LEFT])
                        by = int(tc_stats[cid, cv2.CC_STAT_TOP])
                        bw = int(tc_stats[cid, cv2.CC_STAT_WIDTH])
                        bh = int(tc_stats[cid, cv2.CC_STAT_HEIGHT])
                        if max(bw, bh) > max_tex_span:
                            continue
                        sl_t = (slice(by, by + bh), slice(bx, bx + bw))
                        comp_t = (tc_lbl[sl_t] == cid) & cand_tex[sl_t]
                        if int(comp_t.sum()) < min_comp_area or float(np.median(tc1[sl_t][comp_t])) < 0.35:
                            continue
                        if int((comp_t & (~near_rim[sl_t])).sum()) < max(6, min_comp_area // 2):
                            continue
                        if float(np.percentile(orig_loc_range[sl_t][comp_t], 80)) < 0.045:
                            continue
                        if by >= margin_bottom:
                            full_t = np.zeros((H, W), dtype=bool)
                            full_t[sl_t] = comp_t
                            if _is_clear_corner_strip(full_t, H, W, res_scale):
                                continue
                        acc_tex[sl_t] |= comp_t

                    if np.any(acc_tex):
                        fringe_t = (
                            (
                                cv2.dilate(
                                    acc_tex.astype(np.uint8), _ellipse_kernel(max(1, int(round(2.0 * res_scale))))
                                )
                                > 0
                            )
                            & bridge_corr
                            & (~completed_all)
                            & (tc1 >= 0.15)
                            & (tc1 <= 1.45)
                            & (d_perp_c <= 0.042)
                            & (cos1 >= 0.76)
                        )
                        stroke_tex = acc_tex | fringe_t
                        better_t = stroke_tex & (d_perp_c < comp_score)
                        completed_all |= stroke_tex
                        completed_tex_all |= stroke_tex
                        comp_cid[better_t] = k_idx
                        comp_score[better_t] = d_perp_c[better_t]

    n_added = int(completed_all.sum())
    if n_added == 0:
        return bg_f, raw_bin, dilated_bin, terr_map, completed_all, 0

    raw_new = np.maximum(raw_bin, completed_all.astype(np.uint8))
    dilated_new = cv2.dilate(raw_new, _ellipse_kernel(eff_edge_band), iterations=1)
    terr_new = terr_map.copy()
    terr_new[completed_all] = np.where(comp_cid[completed_all] >= 0, comp_cid[completed_all], 0)

    new_only_dil = (dilated_new > 0) & (terr_new < 0)
    if np.any(new_only_dil):
        cand_cids = [c for c in range(len(clusters)) if np.any((raw_new > 0) & (terr_new == c))]
        if cand_cids:
            best_d = np.full((H, W), np.inf, dtype=np.float32)
            for c in cand_cids:
                d_c = cv2.distanceTransform((terr_new != c).astype(np.uint8), cv2.DIST_L2, 5)
                upd = new_only_dil & (d_c < best_d)
                terr_new[upd] = c
                best_d[upd] = d_c[upd]

    r_fix = max(3, int(round(4.0 * res_scale)))
    fix_zone = cv2.dilate(completed_all.astype(np.uint8), _ellipse_kernel(r_fix)) > 0
    tex_fix = cv2.dilate(completed_tex_all.astype(np.uint8), _ellipse_kernel(r_fix)) > 0
    for k_idx, bg_loc in enumerate(bg_loc_bank):
        zk = fix_zone & (terr_new == k_idx)
        if not np.any(zk):
            continue
        if bg_loc is not None:
            loc_zone = zk & (~tex_fix)
            if np.any(loc_zone):
                bg_fixed[loc_zone] = bg_loc[loc_zone]
        bg_tex = bg_tex_bank[k_idx]
        if bg_tex is not None:
            t_zone = zk & tex_fix
            if np.any(t_zone):
                bg_fixed[t_zone] = bg_tex[t_zone]

    return bg_fixed, raw_new, dilated_new, terr_new, completed_all, n_added


def _fit_best_affine(X: np.ndarray, Y: np.ndarray) -> tuple[str, np.ndarray, np.ndarray, float, float]:
    """Fit Alpha / Multiply / Screen (plus Affine6 when color diversity is sufficient)."""
    candidates = [
        ("alpha", *_huber_irls_rgb(X, Y, _step_alpha)),
        ("multiply", *_huber_irls_rgb(X, Y, _step_multiply)),
        ("screen", *_huber_irls_rgb(X, Y, _step_screen)),
    ]
    best_name, a_vec, b_vec, e_best = min(candidates, key=lambda item: item[3])

    if float(np.min(np.std(X, axis=0))) >= 0.08:
        a6, b6, e6 = _huber_irls_rgb(X, Y, _step_affine6)
        if e6 < 0.85 * e_best:
            best_name, a_vec, b_vec, e_best = "affine6", a6, b6, e6

    e0 = float(np.median(np.linalg.norm(Y - X, axis=1)))
    return best_name, a_vec, b_vec, e0, float(e_best)


def _model_median_err(a_vec: np.ndarray, b_vec: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(a_vec[None, :] * X + b_vec[None, :] - Y, axis=1)))


def inverse_blend_single_image(
    orig_np: np.ndarray,
    bg_np: np.ndarray,
    mask_np: np.ndarray,
    strength: float = 1.0,
    min_alpha_keep: float = 0.20,
    core_erode_px: int = 2,
    edge_band_px: int = 5,
    chroma_denoise: float = 1.0,
    flat_blend: float = 0.85,
    auto_scale_radii: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Physically invert semi-transparent and outlined watermarks (multi-color Alpha /
    Multiply / Screen + double-layer bright outline recovery) using a clean background
    estimate (e.g., MAT-512) inside the mask core, while preserving fine dark lines and
    tiny corner copyright tags.
    """
    orig_f = np.asarray(orig_np, dtype=np.float32)
    bg_f = np.asarray(bg_np, dtype=np.float32)
    mask_f = np.asarray(mask_np, dtype=np.float32)

    raw_bin = (mask_f >= 0.5).astype(np.uint8)
    H, W = orig_f.shape[:2]
    res_scale = float(np.clip(max(H, W) / 1280.0, 1.0, 3.0)) if auto_scale_radii else 1.0

    raw_bin, filtered_corner_tags = _filter_corner_copyright(raw_bin, res_scale)
    if int(raw_bin.sum()) == 0:
        return (
            orig_f.copy(),
            np.zeros_like(mask_f, dtype=np.float32),
            {"mode": "empty", "filtered_corner_tags": filtered_corner_tags},
        )

    eff_core_erode = max(1, int(round(core_erode_px * res_scale))) if core_erode_px > 0 else 0
    eff_edge_band = max(2, int(round(edge_band_px * res_scale)))
    eff_sigma = float(1.0 * res_scale)

    core_bin = raw_bin
    if eff_core_erode > 0:
        eroded = cv2.erode(raw_bin, _ellipse_kernel(eff_core_erode), iterations=1)
        if int(eroded.sum()) >= 32:
            core_bin = eroded
        elif eff_core_erode > 1:
            eroded1 = cv2.erode(raw_bin, _ellipse_kernel(max(1, eff_core_erode // 2)), iterations=1)
            if int(eroded1.sum()) >= 16:
                core_bin = eroded1

    dilated_bin = cv2.dilate(raw_bin, _ellipse_kernel(eff_edge_band), iterations=1)

    # Local gradient of clean background estimate downweights blurred transition zones during fit.
    bg_gray = cv2.cvtColor(np.clip(bg_f, 0.0, 1.0), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bg_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    core_idx = core_bin > 0
    core_grad = grad_mag[core_idx]
    grad_thresh = float(np.percentile(core_grad, 70)) if core_grad.size > 0 else 0.0
    diff_mag = np.linalg.norm(orig_f - bg_f, axis=-1)
    p80_global = float(np.percentile(diff_mag[core_idx], 80)) if core_idx.any() else 0.0

    # Merge nearby glyph fragments into word-level groups for per-group gap filtering & color clustering.
    grp_mask = cv2.dilate(raw_bin, _ellipse_kernel(max(4, int(round(8.0 * res_scale)))), iterations=1)
    n_grp, grp_labels, grp_stats, grp_centroids = cv2.connectedComponentsWithStats(grp_mask, connectivity=8)

    fit_mask = np.zeros((H, W), dtype=bool)
    groups = []
    for gid in range(1, n_grp):
        g_x = int(grp_stats[gid, cv2.CC_STAT_LEFT])
        g_y = int(grp_stats[gid, cv2.CC_STAT_TOP])
        g_w = int(grp_stats[gid, cv2.CC_STAT_WIDTH])
        g_h = int(grp_stats[gid, cv2.CC_STAT_HEIGHT])
        sl = (slice(g_y, g_y + g_h), slice(g_x, g_x + g_w))
        g_loc = grp_labels[sl] == gid
        raw_loc = (raw_bin[sl] > 0) & g_loc
        if not np.any(raw_loc):
            continue

        core_loc = core_idx[sl] & g_loc
        if int(core_loc.sum()) >= 24:
            grad_th_g = float(np.percentile(grad_mag[sl][core_loc], 70))
            fg = core_loc & (grad_mag[sl] <= grad_th_g + 1e-6)
            if int(fg.sum()) < 16:
                fg = core_loc
            p80_g = float(np.percentile(diff_mag[sl][core_loc], 80))
            if p80_g > 0.04:
                gap_g = fg & (diff_mag[sl] >= 0.35 * p80_g)
                if int(gap_g.sum()) >= 16:
                    fg = gap_g
                else:
                    gap_cg = core_loc & (diff_mag[sl] >= 0.35 * p80_g)
                    if int(gap_cg.sum()) >= 16:
                        fg = gap_cg
        else:
            fg = core_loc & (grad_mag[sl] <= grad_thresh + 1e-6)
            if int(fg.sum()) < 8:
                fg = core_loc if int(core_loc.sum()) >= 8 else raw_loc

        fit_mask[sl] |= fg
        Xg = bg_f[sl][fg].astype(np.float64)
        Yg = orig_f[sl][fg].astype(np.float64)
        e0_g = float(np.median(np.linalg.norm(Yg - Xg, axis=1))) if Xg.shape[0] > 0 else 0.0
        groups.append(
            {
                "gid": gid,
                "centroid": grp_centroids[gid],
                "X": Xg,
                "Y": Yg,
                "n": int(Xg.shape[0]),
                "e0": e0_g,
            }
        )

    if int(fit_mask.sum()) < 32:
        fb_fit = core_idx & (grad_mag <= grad_thresh + 1e-6)
        if int(fb_fit.sum()) < 32:
            fb_fit = core_idx
        if p80_global > 0.06:
            gap_glob = fb_fit & (diff_mag >= 0.35 * p80_global)
            if int(gap_glob.sum()) >= 32:
                fb_fit = gap_glob
        fit_mask = fb_fit

    X_all = bg_f[fit_mask].astype(np.float64)
    Y_all = orig_f[fit_mask].astype(np.float64)
    best_name, a1, b1, e0, e1 = _fit_best_affine(X_all, Y_all)

    # Iterative residual affine clustering (K in {1..5}) for mixed multi-color watermarks.
    clusters: list[tuple[str, np.ndarray, np.ndarray]] = []
    if float(np.min(a1)) >= float(min_alpha_keep) and e0 >= 0.015 and e1 <= 0.85 * e0:
        clusters.append((best_name, a1, b1))
    elif len(groups) >= 2:
        seed_cands = sorted(
            [g for g in groups if g["n"] >= 24 and g["e0"] >= 0.025],
            key=lambda g: g["n"],
            reverse=True,
        )
        for gc in seed_cands[:5]:
            mg, ag, bg_v, e0_g, e1_g = _fit_best_affine(gc["X"], gc["Y"])
            if float(np.min(ag)) >= float(min_alpha_keep) and e1_g <= 0.72 * e0_g:
                clusters.append((mg, ag, bg_v))
                break

    for _ in range(4):
        if len(clusters) >= 5:
            break
        unexp = []
        r_prev = {}
        for g in groups:
            if g["n"] < 20 or g["e0"] < 0.025:
                continue
            if len(clusters) == 0:
                unexp.append(g)
                r_prev[g["gid"]] = g["e0"]
            else:
                rb = min(_model_median_err(ak, bk, g["X"], g["Y"]) for _, ak, bk in clusters)
                if rb > max(0.028, 0.38 * g["e0"]):
                    unexp.append(g)
                    r_prev[g["gid"]] = rb
        if sum(g["n"] for g in unexp) < 48:
            break

        Xu = np.concatenate([g["X"] for g in unexp], axis=0)
        Yu = np.concatenate([g["Y"] for g in unexp], axis=0)
        mk, ak, bk, e0_u, e1_u = _fit_best_affine(Xu, Yu)

        accepted = False
        if float(np.min(ak)) >= float(min_alpha_keep) and e0_u >= 0.015 and e1_u <= 0.85 * e0_u:
            improved = any(
                _model_median_err(ak, bk, g["X"], g["Y"]) < 0.80 * r_prev[g["gid"]]
                and _model_median_err(ak, bk, g["X"], g["Y"]) <= 0.78 * g["e0"]
                for g in unexp
            )
            if improved:
                clusters.append((mk, ak, bk))
                accepted = True

        # If remaining unexplained colors mixed in Xu/Yu, try locking onto the largest unexplained group.
        if not accepted:
            unexp_sorted = sorted(unexp, key=lambda g: g["n"], reverse=True)
            for gc in unexp_sorted[:4]:
                if gc["n"] < 24:
                    continue
                mg, ag, bg_v, e0_g, e1_g = _fit_best_affine(gc["X"], gc["Y"])
                if float(np.min(ag)) >= float(min_alpha_keep) and e1_g <= 0.78 * e0_g:
                    clusters.append((mg, ag, bg_v))
                    accepted = True
                    break
        if not accepted:
            break

    stats = {
        "mode": "inverse",
        "fit_model": clusters[0][0] if clusters else best_name,
        "a": (clusters[0][1] if clusters else a1).tolist(),
        "b": (clusters[0][2] if clusters else b1).tolist(),
        "e0": e0,
        "e1": e1,
        "fit_pixels": int(fit_mask.sum()),
        "res_scale": round(res_scale, 3),
        "num_clusters": len(clusters),
        "filtered_corner_tags": filtered_corner_tags,
    }

    if len(clusters) == 0:
        stats["mode"] = "fallback_opaque"
        feather = cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=eff_sigma)
        fb_w = np.clip(feather, 0.0, 1.0) * dilated_bin.astype(np.float32) * float(strength)
        restored = orig_f * (1.0 - fb_w[..., None]) + bg_f * fb_w[..., None]
        edge_mask = dilated_bin.astype(np.float32)
        return np.clip(restored, 0.0, 1.0).astype(np.float32), edge_mask, stats

    # Assign word groups to clusters (or local opaque fallback=-1), then refit each cluster cleanly.
    group_cluster: dict[int, int] = {}
    assigned_cents: list[tuple[np.ndarray, int]] = []
    for g in groups:
        if g["n"] < 16:
            continue
        errs = [_model_median_err(ak, bk, g["X"], g["Y"]) for _, ak, bk in clusters]
        k_best = int(np.argmin(errs))
        r_best_g = errs[k_best]
        if r_best_g > 0.88 * g["e0"] and g["e0"] > 0.08 and float(np.median(np.max(g["Y"], axis=1))) > 0.90:
            cid = -1
        else:
            cid = k_best
        group_cluster[g["gid"]] = cid
        assigned_cents.append((g["centroid"], cid))

    for g in groups:
        if g["gid"] not in group_cluster:
            if assigned_cents:
                dists = [float(np.sum((g["centroid"] - c) ** 2)) for c, _ in assigned_cents]
                group_cluster[g["gid"]] = assigned_cents[int(np.argmin(dists))][1]
            else:
                group_cluster[g["gid"]] = 0

    if len(clusters) >= 2:
        new_clusters: list[tuple[str, np.ndarray, np.ndarray]] = []
        remap: dict[int, int] = {}
        for k_idx, (mk_old, ak_old, bk_old) in enumerate(clusters):
            member_groups = [g for g in groups if group_cluster.get(g["gid"]) == k_idx and g["n"] > 0]
            if not member_groups:
                continue
            Xk = np.concatenate([g["X"] for g in member_groups], axis=0)
            Yk = np.concatenate([g["Y"] for g in member_groups], axis=0)
            new_cid = len(new_clusters)
            remap[k_idx] = new_cid
            if Xk.shape[0] >= 24:
                mk_n, ak_n, bk_n, e0_n, e1_n = _fit_best_affine(Xk, Yk)
                old_err = _model_median_err(ak_old, bk_old, Xk, Yk)
                if float(np.min(ak_n)) >= float(min_alpha_keep) and e1_n <= old_err + 0.005:
                    new_clusters.append((mk_n, ak_n, bk_n))
                else:
                    new_clusters.append((mk_old, ak_old, bk_old))
            else:
                new_clusters.append((mk_old, ak_old, bk_old))
        if new_clusters:
            clusters = new_clusters
            for gid, cid in list(group_cluster.items()):
                if cid >= 0:
                    group_cluster[gid] = remap.get(cid, 0)
            stats["num_clusters"] = len(clusters)
            stats["cluster_models"] = [c[0] for c in clusters]
            stats["fit_model"] = "+".join(dict.fromkeys(c[0] for c in clusters))

    # Build territory map across dilated_bin using fast Voronoi distance transforms.
    has_opaque_groups = any(cid == -1 for cid in group_cluster.values())
    if len(clusters) == 1 and not has_opaque_groups:
        terr_map = np.where(dilated_bin > 0, 0, -2).astype(np.int32)
    else:
        seed_map = np.full((H, W), -2, dtype=np.int32)
        for gid, cid in group_cluster.items():
            seed_map[(raw_bin > 0) & (grp_labels == gid)] = cid
        cand_cids = list(range(len(clusters))) + ([-1] if has_opaque_groups else [])
        best_dist = np.full((H, W), np.inf, dtype=np.float32)
        terr_map = np.full((H, W), -2, dtype=np.int32)
        for cid in cand_cids:
            non_seed = (seed_map != cid).astype(np.uint8)
            dist = cv2.distanceTransform(non_seed, cv2.DIST_L2, 5)
            better = (dilated_bin > 0) & (dist < best_dist)
            terr_map[better] = cid
            best_dist[better] = dist[better]

    bg_f, raw_bin, dilated_bin, terr_map, completed_mask, completed_pixels = _complete_cluster_strokes(
        orig_f,
        bg_f,
        raw_bin,
        dilated_bin,
        terr_map,
        clusters,
        eff_edge_band,
        res_scale,
    )
    stats["completed_pixels"] = completed_pixels

    Y_orig = cv2.cvtColor(np.clip(orig_f, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
    Y_bg = cv2.cvtColor(np.clip(bg_f, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
    orig_sat = np.max(orig_f, axis=-1) - np.min(orig_f, axis=-1)

    restored = orig_f.copy()
    t_total = np.zeros((H, W), dtype=np.float32)
    a_min_total = np.ones((H, W), dtype=np.float32)
    oob_total = np.zeros((H, W), dtype=np.float32)
    outline_suppress_mask = np.zeros((H, W), dtype=np.float32)
    outline_refine_mask = np.zeros((H, W), dtype=bool)
    underflow_repair_mask = np.zeros((H, W), dtype=bool)
    opaque_terr_mask = (terr_map == -1) & (dilated_bin > 0)
    any_outline = False

    if np.any(opaque_terr_mask):
        feather_op = cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=eff_sigma)
        w_op = np.clip(feather_op, 0.0, 1.0) * float(strength)
        restored[opaque_terr_mask] = (
            orig_f[opaque_terr_mask] * (1.0 - w_op[opaque_terr_mask, None])
            + bg_f[opaque_terr_mask] * w_op[opaque_terr_mask, None]
        )

    for k_idx, (_, a_vec, b_vec) in enumerate(clusters):
        terr_k = terr_map == k_idx
        if not np.any(terr_k):
            continue

        # Exact physical feasibility bound prevents false inversion on white/frill triangles & dark straps.
        t_phys = _compute_t_phys(orig_f, a_vec, b_vec, tol=0.025)
        raw_k = (raw_bin > 0) & terr_k
        core_k = (core_bin > 0) & terr_k
        refined_bin = (raw_k & (t_phys > 0.60)).astype(np.uint8)
        if int(refined_bin.sum()) == 0:
            refined_bin = raw_k.astype(np.uint8)
        refined_core = (core_k & (t_phys > 0.72)).astype(np.uint8)
        soft_prior = cv2.GaussianBlur(refined_bin.astype(np.float32), (0, 0), sigmaX=eff_sigma)
        t_mask = np.minimum(np.where(refined_core > 0, 1.0, soft_prior).astype(np.float32), t_phys)

        delta_pred = (a_vec[None, None, :] - 1.0) * bg_f + b_vec[None, None, :]
        delta_obs = orig_f - bg_f
        denom = np.sum(delta_pred * delta_pred, axis=-1) + 1e-6
        t_proj = np.clip(np.sum(delta_obs * delta_pred, axis=-1) / denom, 0.0, 1.0)
        d_perp = np.linalg.norm(delta_obs - t_proj[..., None] * delta_pred, axis=-1)

        w_sig = denom / (denom + 0.04 ** 2)
        sig_perp = np.where(refined_core > 0, 0.055, 0.12)
        w_fit = w_sig * np.exp(-(d_perp * d_perp) / (2.0 * (sig_perp * sig_perp)))

        t_raw = w_fit * t_proj + (1.0 - w_fit) * t_mask
        t_k = np.clip(np.minimum(t_raw, t_phys) * terr_k.astype(np.float32) * float(strength), 0.0, 1.0).astype(
            np.float32
        )

        a_eff = 1.0 + t_k[..., None] * (a_vec[None, None, :] - 1.0)
        b_eff = t_k[..., None] * b_vec[None, None, :]
        inv_raw = (orig_f - b_eff) / np.maximum(a_eff, float(min_alpha_keep))

        oob_k = np.max(np.maximum(-inv_raw, inv_raw - 1.0), axis=-1)
        inv_clipped = np.clip(inv_raw, 0.0, 1.0)

        # Strict Base-Lock: never overwrite inv_clipped with MAT-512 fake pixels; repair narrow OOB spots locally.
        rk_c = inv_clipped.astype(np.float32, copy=True)
        outside_m = dilated_bin == 0
        if np.any(outside_m):
            rk_c[outside_m] = orig_f[outside_m]

        oob_narrow = terr_k & (oob_k > 0.18)
        n_oob = int(oob_narrow.sum())
        if 0 < n_oob < int(0.35 * int(terr_k.sum())):
            rk_u8 = (np.clip(rk_c, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            inp_oob = cv2.inpaint(
                rk_u8,
                oob_narrow.astype(np.uint8) * 255,
                inpaintRadius=max(2, int(round(3.0 * res_scale))),
                flags=cv2.INPAINT_TELEA,
            ).astype(np.float32) / 255.0
            alpha_oob = np.clip((oob_k - 0.15) / 0.20, 0.0, 1.0) * terr_k.astype(np.float32)
            rk_c = rk_c * (1.0 - alpha_oob[..., None]) + inp_oob * alpha_oob[..., None]

        # Narrow White-Outline Top-Hat + Chromaticity Gate + Underflow Mud/Cyan Guard + Directional Repair (Zero MAT-512!).
        Y_rk = cv2.cvtColor(np.clip(rk_c, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
        er3_k = cv2.erode(raw_k.astype(np.uint8), _ellipse_kernel(max(2, int(round(3.0 * res_scale)))), iterations=1)
        in_perim_k = raw_k & (er3_k == 0) & (Y_bg < 0.80)
        b_chroma = b_vec - float(np.mean(b_vec))
        b_cnorm = float(np.linalg.norm(b_chroma))
        b_mean = float(np.mean(b_vec))
        has_additive_bright = (b_cnorm > 0.035) or (b_mean > 0.12)

        # Prevent 1/a overshoot on bright-skin creases/dimples when residual d_perp spikes, keeping dark ink untouched.
        if has_additive_bright:
            y_floor = np.minimum(Y_orig - 0.06, Y_bg - 0.10)
            dark_over = (
                terr_k
                & (Y_bg >= 0.78)
                & (Y_orig >= 0.40)
                & (Y_rk >= 0.10)
                & (Y_rk < y_floor)
                & (d_perp > 0.045)
            )
            if np.any(dark_over):
                w_over = (
                    np.clip((d_perp - 0.045) / 0.060, 0.0, 1.0)
                    * np.clip((y_floor - Y_rk) / 0.080, 0.0, 1.0)
                    * dark_over.astype(np.float32)
                    * float(strength)
                )
                Y_clamped = Y_rk + w_over * (y_floor - Y_rk)
                scale_y = np.clip(Y_clamped / np.maximum(Y_rk, 1e-4), 1.0, 2.2)
                rk_c = np.where(dark_over[..., None], np.clip(rk_c * scale_y[..., None], 0.0, 1.0), rk_c)
                Y_rk = cv2.cvtColor(np.clip(rk_c, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]

        # Physical underflow guards: prevent pink/bright additive subtraction from crushing cloth rims into fake black mud
        # or inverting neutral white-outline / bright-skin transitions into cyan-green tint.
        mud_mask = np.zeros((H, W), dtype=bool)
        cyan_skew = np.zeros((H, W), dtype=bool)
        if has_additive_bright:
            mud_mask = (
                terr_k
                & (Y_orig >= 0.35)
                & (Y_bg >= 0.30)
                & (Y_rk < 0.24)
                & (np.min(inv_raw, axis=-1) < 0.02)
                & (d_perp > 0.085)
            )
            if float(b_chroma[0]) > 0.03:
                rg_orig = orig_f[..., 0] - orig_f[..., 1]
                rg_rk = rk_c[..., 0] - rk_c[..., 1]
                cyan_skew = terr_k & (
                    ((rg_orig >= -0.05) & (rg_rk < -0.010) & (rg_rk < rg_orig - 0.020) & (Y_rk >= 0.35))
                    | ((Y_rk >= 0.70) & ((Y_rk - Y_bg) > 0.12) & (rg_rk < 0.005))
                )

        bv_k = (
            in_perim_k
            & (orig_sat < 0.14)
            & (Y_orig > 0.60)
            & ((t_phys < 0.72) | (d_perp > 0.09))
            & ((Y_orig - Y_bg) > 0.085)
            & ((Y_rk - Y_bg) > 0.065)
        )
        outline_ratio = float(bv_k.sum()) / max(1, int(in_perim_k.sum()))
        has_outline_k = bool(
            has_additive_bright and outline_ratio >= 0.28 and int(bv_k.sum()) >= max(28, int(round(36.0 * res_scale)))
        )

        # Repair isolated fake dark mud first using clean surrounding cloth/skin (never sampling other mud/cyan pixels).
        bad_underflow = mud_mask | (cyan_skew if has_outline_k else np.zeros((H, W), dtype=bool))
        if np.any(mud_mask):
            mud_dil = (cv2.dilate(mud_mask.astype(np.uint8), _ellipse_kernel(1), iterations=1) > 0) & terr_k
            r_m_open = max(4, int(round(5.0 * res_scale)))
            Y_m_open = cv2.morphologyEx(
                np.where(mud_dil, Y_orig, Y_rk).astype(np.float32), cv2.MORPH_OPEN, _ellipse_kernel(r_m_open)
            )
            inp_mud = _directional_outline_inpaint(rk_c, mud_dil, Y_rk, Y_m_open, res_scale, bad_src_mask=bad_underflow)
            w_mud = (
                np.clip(
                    np.maximum(
                        mud_mask.astype(np.float32),
                        cv2.GaussianBlur(mud_dil.astype(np.float32), (0, 0), sigmaX=max(0.8, 0.8 * res_scale)),
                    ),
                    0.0,
                    1.0,
                )
                * terr_k.astype(np.float32)
                * float(strength)
            )
            rk_c = rk_c * (1.0 - w_mud[..., None]) + inp_mud * w_mud[..., None]
            Y_rk = cv2.cvtColor(np.clip(rk_c, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
            outline_suppress_mask[terr_k] = np.maximum(outline_suppress_mask[terr_k], w_mud[terr_k])
            underflow_repair_mask |= mud_dil

        if has_outline_k:
            any_outline = True
            r_th = max(4, int(round(5.0 * res_scale)))
            Y_open = cv2.morphologyEx(Y_rk, cv2.MORPH_OPEN, _ellipse_kernel(r_th))
            tophat = Y_rk - Y_open

            if b_cnorm > 0.03:
                orig_chroma = orig_f - np.mean(orig_f, axis=-1, keepdims=True)
                chroma_proj = np.sum(orig_chroma * (b_chroma / b_cnorm)[None, None, :], axis=-1)
                is_colored_fill = (t_phys > 0.78) & (chroma_proj > 0.50 * b_cnorm) & (tophat < 0.08)
            else:
                is_colored_fill = np.zeros((H, W), dtype=bool)

            oz = (
                terr_k
                & (~is_colored_fill)
                & (tophat > np.where(Y_open >= 0.78, 0.075, 0.050))
                & (~((Y_open >= 0.82) & (tophat < 0.065)))
                & ((t_phys < 0.80) | (Y_open < 0.65))
            )
            oz_dil = (
                (cv2.dilate(oz.astype(np.uint8), _ellipse_kernel(max(2, int(round(2.0 * res_scale)))), iterations=1) > 0)
                & terr_k
                & (~is_colored_fill)
                & (~((Y_open >= 0.80) & (tophat < 0.025)))
                & ((tophat > 0.015) | (cv2.dilate(oz.astype(np.uint8), _ellipse_kernel(1), iterations=1) > 0))
            )
            # Also repair red-underflowed cyan-green arch pixels on bright outline edges.
            oz_full = oz_dil | (cyan_skew & (~is_colored_fill))
            if np.any(oz_full):
                inp_f = _directional_outline_inpaint(rk_c, oz_full, Y_rk, Y_open, res_scale, bad_src_mask=cyan_skew)
                out_blur = cv2.GaussianBlur(oz_full.astype(np.float32), (0, 0), sigmaX=max(0.8, 0.8 * res_scale))
                gate_th = np.where(cyan_skew, 1.0, np.clip((tophat - 0.012) / 0.040, 0.0, 1.0))
                w_out_k = (
                    np.clip(
                        np.maximum(np.maximum(oz.astype(np.float32), cyan_skew.astype(np.float32)), out_blur),
                        0.0,
                        1.0,
                    )
                    * gate_th
                    * terr_k.astype(np.float32)
                    * (~is_colored_fill).astype(np.float32)
                    * float(strength)
                )
                rk_c = rk_c * (1.0 - w_out_k[..., None]) + inp_f * w_out_k[..., None]
                outline_suppress_mask[terr_k] = np.maximum(outline_suppress_mask[terr_k], w_out_k[terr_k])
                outline_refine_mask |= (w_out_k > 0.20)
                underflow_repair_mask |= (cyan_skew & (w_out_k > 0.20))

        # Universal red-to-green complementary chroma guard: neutralize green tint when high-red additive subtraction
        # over-subtracts red on neutral gray cloth or skin, while preserving luminance Y 100%.
        if float(b_chroma[0]) > 0.035:
            rg_orig = orig_f[..., 0] - orig_f[..., 1]
            rg_bg = bg_f[..., 0] - bg_f[..., 1]
            rg_rk = rk_c[..., 0] - rk_c[..., 1]
            green_flip = (
                terr_k
                & (rg_orig >= -0.015)
                & (rg_bg >= -0.020)
                & (rg_rk < -0.010)
                & (rg_rk < rg_orig - 0.025)
            )
            if np.any(green_flip):
                w_grn = (
                    np.clip((-0.008 - rg_rk) / 0.035, 0.0, 1.0)
                    * green_flip.astype(np.float32)
                    * float(strength)
                )
                ycrcb_rk = cv2.cvtColor(np.clip(rk_c, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)
                ycrcb_bg = cv2.cvtColor(np.clip(bg_f, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)
                ycrcb_rk[..., 1] = ycrcb_rk[..., 1] * (1.0 - w_grn) + ycrcb_bg[..., 1] * w_grn
                ycrcb_rk[..., 2] = ycrcb_rk[..., 2] * (1.0 - w_grn) + ycrcb_bg[..., 2] * w_grn
                rk_c = np.clip(cv2.cvtColor(ycrcb_rk, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)

        restored[terr_k] = rk_c[terr_k]
        t_total[terr_k] = t_k[terr_k]
        a_min_k = np.min(a_eff, axis=-1).astype(np.float32)
        a_min_total[terr_k] = np.minimum(a_min_total[terr_k], a_min_k[terr_k])
        oob_total[terr_k] = oob_k[terr_k]

    outside = dilated_bin == 0
    if np.any(outside):
        restored[outside] = orig_f[outside]

    restored = np.clip(restored, 0.0, 1.0).astype(np.float32)
    restored = _denoise_inverse_luma_y(
        restored,
        t_total,
        a_min_total,
        dilated_bin,
        min_alpha_keep=min_alpha_keep,
        strength=flat_blend,
        res_scale=res_scale,
    )
    restored = _denoise_chroma_ycrcb(restored, t_total, dilated_bin, chroma_denoise=chroma_denoise, res_scale=res_scale)

    # Structure-aware flat-region seamless blend: preserves fine lines & structures while unifying flat luminance.
    Y_rec = cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)[..., 0]
    d_struct = np.abs(Y_rec - Y_bg)
    Y_blur_hp = cv2.GaussianBlur(Y_rec, (0, 0), sigmaX=max(1.5, 2.0 * res_scale))
    hp_signed = Y_rec - Y_blur_hp
    hp_rec = np.abs(hp_signed)

    # Protect sharp anime lines/creases (hp_rec) and solid dark structures missed by MAT,
    # while NOT treating broad smooth MAT tonal drift on bright skin as protected detail.
    dark_core_detail = np.clip((d_struct - 0.14) / 0.10, 0.0, 1.0) * np.clip((0.68 - Y_rec) / 0.15, 0.0, 1.0)
    line_detail = np.clip((hp_rec - 0.036) / 0.045, 0.0, 1.0)
    struct_line = np.clip((d_struct - 0.055) / 0.065, 0.0, 1.0) * np.clip((hp_rec - 0.020) / 0.025, 0.0, 1.0)

    # Identify watermark border-aligned light/midtone embossed rims so they are NOT protected as anime lineart.
    t_blur = cv2.GaussianBlur(t_total, (0, 0), sigmaX=max(0.8, 0.8 * res_scale))
    gtx = cv2.Sobel(t_blur, cv2.CV_32F, 1, 0, ksize=3)
    gty = cv2.Sobel(t_blur, cv2.CV_32F, 0, 1, ksize=3)
    gt_mag = np.hypot(gtx, gty)

    border_raw = ((gt_mag > 0.12) | ((t_total > 0.04) & (t_total < 0.94))).astype(np.uint8)
    is_letter_border = cv2.dilate(border_raw, _ellipse_kernel(max(1, int(round(1.5 * res_scale)))), iterations=1)
    border_w = np.clip(
        cv2.GaussianBlur(is_letter_border.astype(np.float32), (0, 0), sigmaX=max(1.0, 1.0 * res_scale)), 0.0, 1.0
    )

    gtx_s = cv2.GaussianBlur(gtx, (0, 0), sigmaX=max(1.0, 1.2 * res_scale))
    gty_s = cv2.GaussianBlur(gty, (0, 0), sigmaX=max(1.0, 1.2 * res_scale))
    gt_s_mag = np.hypot(gtx_s, gty_s)

    gyx = cv2.Sobel(Y_rec, cv2.CV_32F, 1, 0, ksize=3)
    gyy = cv2.Sobel(Y_rec, cv2.CV_32F, 0, 1, ksize=3)
    gy_mag = np.hypot(gyx, gyy)
    cos_align = np.abs(gyx * gtx_s + gyy * gty_s) / (gy_mag * gt_s_mag + 1e-5)

    align_factor = np.clip((cos_align - 0.45) / 0.30, 0.0, 1.0)
    non_dark_strong = np.clip((0.18 - hp_rec) / 0.08, 0.0, 1.0) * np.clip((Y_rec - 0.45) / 0.15, 0.0, 1.0)
    weak_align = np.clip((cos_align - 0.25) / 0.25, 0.0, 1.0)
    # Positive/neutral embossed halos keep full border suppression; dark anime troughs require edge alignment.
    weak_align_eff = np.maximum(weak_align, np.clip((hp_signed + 0.014) / 0.010, 0.0, 1.0))
    very_faint_rim = np.clip((0.042 - hp_rec) / 0.020, 0.0, 1.0) * np.clip((Y_rec - 0.52) / 0.12, 0.0, 1.0)
    weak_rim = np.clip((0.10 - hp_rec) / 0.04, 0.0, 1.0) * np.clip((Y_rec - 0.52) / 0.12, 0.0, 1.0) * weak_align_eff
    wm_rim_suppress = (
        border_w * np.maximum(np.maximum(align_factor * non_dark_strong, weak_rim), very_faint_rim)
    ).astype(np.float32)

    # Protect delicate light-gray anime strokes on bright white frills/cloth (dark troughs non-aligned with letter rims)
    # and thin gray stitch lines on dark stockings (high relative contrast despite small absolute hp_rec).
    frill_dark_stroke = (
        np.clip((-hp_signed - 0.018) / 0.030, 0.0, 1.0)
        * np.clip((Y_blur_hp - 0.70) / 0.12, 0.0, 1.0)
        * (1.0 - border_w * align_factor)
    )
    dark_line_detail = (
        np.clip((hp_rec / np.maximum(Y_rec + 0.18, 0.30) - 0.055) / 0.055, 0.0, 1.0)
        * np.clip((0.45 - Y_rec) / 0.15, 0.0, 1.0)
        * np.clip((hp_rec - 0.014) / 0.012, 0.0, 1.0)
        * (1.0 - border_w * align_factor)
    )

    line_detail_clean = np.maximum(
        line_detail * (1.0 - wm_rim_suppress),
        np.maximum(dark_line_detail, frill_dark_stroke),
    )
    struct_line_clean = struct_line * (1.0 - wm_rim_suppress)
    raw_detail = np.maximum(dark_core_detail, np.maximum(line_detail_clean, struct_line_clean)).astype(np.float32)
    raw_detail *= 1.0 - np.clip(outline_suppress_mask, 0.0, 1.0)

    dil_r = max(1, int(round(1.5 * res_scale)))
    detail_dil = cv2.dilate(raw_detail, _ellipse_kernel(dil_r), iterations=1)
    detail_protect = np.clip(
        cv2.GaussianBlur(detail_dil, (0, 0), sigmaX=max(1.0, 1.2 * res_scale)), 0.0, 1.0
    ).astype(np.float32)

    # 2-Sided Valley Detector (dual chord: narrow + wider soft creases) isolates genuine anatomical creases
    # (both sides brighter than trough), returning ~0 on 1-sided shading ramps and smoothed JPEG grain!
    Y_val_s = cv2.GaussianBlur(Y_rec, (0, 0), sigmaX=max(1.3, 1.6 * res_scale))

    def _two_sided_valley(d_ax_v: int, d_dg_v: int) -> np.ndarray:
        Yp = np.pad(Y_val_s, d_ax_v, mode="edge")
        s_v = slice(d_ax_v, d_ax_v + H)
        c_v = slice(d_ax_v, d_ax_v + W)
        vh = np.minimum(Yp[s_v, 2 * d_ax_v : 2 * d_ax_v + W] - Y_val_s, Yp[s_v, 0:W] - Y_val_s)
        vv = np.minimum(Yp[2 * d_ax_v : 2 * d_ax_v + H, c_v] - Y_val_s, Yp[0:H, c_v] - Y_val_s)
        vd1 = np.minimum(
            Yp[d_ax_v + d_dg_v : d_ax_v + d_dg_v + H, d_ax_v + d_dg_v : d_ax_v + d_dg_v + W] - Y_val_s,
            Yp[d_ax_v - d_dg_v : d_ax_v - d_dg_v + H, d_ax_v - d_dg_v : d_ax_v - d_dg_v + W] - Y_val_s,
        )
        vd2 = np.minimum(
            Yp[d_ax_v + d_dg_v : d_ax_v + d_dg_v + H, d_ax_v - d_dg_v : d_ax_v - d_dg_v + W] - Y_val_s,
            Yp[d_ax_v - d_dg_v : d_ax_v - d_dg_v + H, d_ax_v + d_dg_v : d_ax_v + d_dg_v + W] - Y_val_s,
        )
        return np.maximum(np.maximum(vh, vv), np.maximum(vd1, vd2))

    d_ax1 = max(7, int(round(8.0 * res_scale)))
    d_dg1 = max(5, int(round(5.7 * res_scale)))
    d_ax2 = max(11, int(round(12.0 * res_scale)))
    d_dg2 = max(8, int(round(8.5 * res_scale)))
    valley_2s = np.maximum(_two_sided_valley(d_ax1, d_dg1), _two_sided_valley(d_ax2, d_dg2))
    Y_min2 = cv2.erode(Y_rec, _ellipse_kernel(max(2, int(round(2.5 * res_scale)))))
    near_dark_ink = cv2.dilate((Y_rec < 0.42).astype(np.uint8), _ellipse_kernel(max(5, int(round(5.5 * res_scale))))) > 0
    crease_raw = ((valley_2s >= 0.013) & (Y_min2 >= 0.48) & (~near_dark_ink)).astype(np.uint8)
    bridge_conn = cv2.morphologyEx(crease_raw, cv2.MORPH_CLOSE, _ellipse_kernel(max(11, int(round(13.0 * res_scale)))))
    crease_small = bridge_conn & ((~near_dark_ink).astype(np.uint8))
    dil_far = cv2.dilate(dilated_bin, _ellipse_kernel(d_ax2 + 2), iterations=1)
    n_cr, cr_lbl, cr_stats, _ = cv2.connectedComponentsWithStats(bridge_conn, connectivity=8)
    valid_cr = np.zeros((H, W), dtype=np.uint8)
    min_out_px = max(12, int(round(16.0 * res_scale * res_scale)))
    min_cr_span = max(22, int(round(26.0 * res_scale)))
    for cid in range(1, n_cr):
        cw = int(cr_stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(cr_stats[cid, cv2.CC_STAT_HEIGHT])
        if max(cw, ch) < min_cr_span:
            continue
        bx, by = int(cr_stats[cid, cv2.CC_STAT_LEFT]), int(cr_stats[cid, cv2.CC_STAT_TOP])
        sl_cr = (slice(by, by + ch), slice(bx, bx + cw))
        comp_cr = cr_lbl[sl_cr] == cid
        if int((comp_cr & (crease_raw[sl_cr] > 0) & (dil_far[sl_cr] == 0)).sum()) >= min_out_px:
            valid_cr[sl_cr][comp_cr & (crease_small[sl_cr] > 0)] = 1
    r_fat = max(8, int(round(9.0 * res_scale)))
    fat_core = cv2.erode(valid_cr, _ellipse_kernel(r_fat))
    if np.any(fat_core > 0):
        fat_blob = cv2.dilate(fat_core, _ellipse_kernel(r_fat + max(3, int(round(3.5 * res_scale))))) > 0
        valid_cr[(dilated_bin > 0) & fat_blob & ((Y_bg - Y_rec) < 0.020) & (valley_2s < 0.025)] = 0
    crease_dil = cv2.dilate(valid_cr, _ellipse_kernel(max(3, int(round(3.5 * res_scale)))), iterations=1)
    soft_crease_protect = np.clip(
        cv2.GaussianBlur(crease_dil.astype(np.float32), (0, 0), sigmaX=max(1.0, 1.2 * res_scale)), 0.0, 1.0
    ).astype(np.float32)

    flat_strength = float(np.clip(flat_blend, 0.0, 1.0))
    if flat_strength > 0.0:
        flat_feather = (
            np.clip(cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=max(1.5, 2.5 * res_scale)), 0.0, 1.0)
            * dilated_bin.astype(np.float32)
        )
        ycrcb_out = cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)
        Y_cur = ycrcb_out[..., 0]
        Y_guide = cv2.GaussianBlur(Y_cur, (0, 0), sigmaX=max(1.0, 1.2 * res_scale))
        r_loc = max(2, int(round(2.5 * res_scale)))
        loc_range_y = cv2.dilate(Y_guide, _ellipse_kernel(r_loc)) - cv2.erode(Y_guide, _ellipse_kernel(r_loc))
        flat_gate = np.clip(1.0 - (loc_range_y - 0.09) / 0.07, 0.0, 1.0).astype(np.float32)
        non_crease = np.clip(1.0 - np.maximum(detail_protect, soft_crease_protect), 0.0, 1.0).astype(np.float32)

        is_wm_core = (t_total > 0.04) | (raw_bin > 0)
        y_w = (np.where(is_wm_core, 0.02, 1.0).astype(np.float32) * non_crease * flat_gate).astype(np.float32)
        y_r = max(8, int(round(10.0 * res_scale)))
        Y_smooth = np.clip(_weighted_guided_filter(Y_guide, Y_cur, y_w, radius=y_r, eps=0.02), 0.0, 1.0)
        # Wide flat bright-skin watermark blobs (e.g. broad belly 'sample') use a float32 multi-scale harmonic
        # fill anchored strictly on clean flat bright skin outside dilated_bin so dark straps never bleed.
        wide_zone_c: np.ndarray | None = None
        fcr_harm: np.ndarray | None = None
        fcb_harm: np.ndarray | None = None
        wide_seed = cv2.erode((raw_bin > 0).astype(np.uint8), _ellipse_kernel(max(11, int(round(12.5 * res_scale)))))
        is_wide_blob = (
            cv2.dilate(wide_seed, _ellipse_kernel(max(6, int(round(8.0 * res_scale))))) > 0
        ) & (dilated_bin > 0)
        if int((wide_seed > 0).sum()) >= max(300, int(round(280.0 * res_scale * res_scale))) and np.any(is_wide_blob):
            hs, ws = max(16, H // 4), max(16, W // 4)
            bright_anc = np.clip((Y_guide - 0.78) / 0.06, 0.0, 1.0).astype(np.float32)
            w_anc0 = ((dilated_bin == 0).astype(np.float32) * flat_gate * bright_anc * non_crease).astype(np.float32)
            y_s = cv2.resize(Y_cur, (ws, hs), interpolation=cv2.INTER_AREA)
            cr_s = cv2.resize(ycrcb_out[..., 1], (ws, hs), interpolation=cv2.INTER_AREA)
            cb_s = cv2.resize(ycrcb_out[..., 2], (ws, hs), interpolation=cv2.INTER_AREA)
            w_s = cv2.resize(w_anc0, (ws, hs), interpolation=cv2.INTER_AREA)
            inside_s = cv2.resize(dilated_bin.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) > 0.05

            cur_y, cur_cr, cur_cb, cur_w = y_s.copy(), cr_s.copy(), cb_s.copy(), w_s.copy()
            for sig_h in (6.0, 4.0, 2.5, 1.5):
                den_h = cv2.GaussianBlur(cur_w, (0, 0), sigmaX=sig_h) + 1e-6
                ny_h = cv2.GaussianBlur(cur_y * cur_w, (0, 0), sigmaX=sig_h) / den_h
                ncr_h = cv2.GaussianBlur(cur_cr * cur_w, (0, 0), sigmaX=sig_h) / den_h
                ncb_h = cv2.GaussianBlur(cur_cb * cur_w, (0, 0), sigmaX=sig_h) / den_h
                has_h = inside_s & (den_h > 0.01)
                cur_y = np.where(has_h, ny_h, cur_y)
                cur_cr = np.where(has_h, ncr_h, cur_cr)
                cur_cb = np.where(has_h, ncb_h, cur_cb)
                cur_w = np.where(has_h, np.maximum(cur_w, np.minimum(den_h, 0.5)), cur_w)

            fy_harm = np.clip(cv2.resize(cur_y, (W, H), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            fcr_harm = np.clip(cv2.resize(cur_cr, (W, H), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            fcb_harm = np.clip(cv2.resize(cur_cb, (W, H), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            r_ramp = max(8, int(round(10.0 * res_scale)))
            ramp_range = cv2.dilate(fy_harm, _ellipse_kernel(r_ramp)) - cv2.erode(fy_harm, _ellipse_kernel(r_ramp))
            ramp_gate = np.clip((0.032 - ramp_range) / 0.014, 0.0, 1.0).astype(np.float32)
            base_wide = (
                cv2.GaussianBlur(is_wide_blob.astype(np.float32), (0, 0), sigmaX=max(2.0, 2.5 * res_scale))
                * np.clip((Y_guide - 0.78) / 0.06, 0.0, 1.0)
                * np.clip((fy_harm - 0.80) / 0.06, 0.0, 1.0)
                * np.clip((0.055 - loc_range_y) / 0.025, 0.0, 1.0)
                * np.clip((0.14 - np.abs(fy_harm - Y_cur)) / 0.04, 0.0, 1.0)
                * non_crease
            ).astype(np.float32)
            wide_zone = (base_wide * ramp_gate).astype(np.float32)
            lift_need = np.clip((fy_harm - Y_smooth - 0.012) / 0.012, 0.0, 1.0)
            if float(np.max(wide_zone)) > 0.05:
                harm_w = wide_zone * lift_need
                Y_smooth = np.clip(Y_smooth * (1.0 - harm_w) + fy_harm * harm_w, 0.0, 1.0)
            c_diff_harm = np.hypot(ycrcb_out[..., 1] - fcr_harm, ycrcb_out[..., 2] - fcb_harm)
            c_need = np.clip((c_diff_harm - 0.004) / 0.008, 0.0, 1.0)
            cr_span = cv2.dilate(fcr_harm, _ellipse_kernel(r_ramp)) - cv2.erode(fcr_harm, _ellipse_kernel(r_ramp))
            cb_span = cv2.dilate(fcb_harm, _ellipse_kernel(r_ramp)) - cv2.erode(fcb_harm, _ellipse_kernel(r_ramp))
            c_ramp_gate = np.clip((0.028 - np.hypot(cr_span, cb_span)) / 0.012, 0.0, 1.0).astype(np.float32)
            wide_zone_c = (
                base_wide
                * np.clip((0.055 - ramp_range) / 0.020, 0.0, 1.0)
                * c_ramp_gate
                * np.maximum(lift_need, c_need)
            ).astype(np.float32)

        # Short-chord 1D tangent smoothing across letter rims removes diagonal letter steps along soft creases
        # without washing out valley depth.
        Y_target = Y_smooth
        cr_active = (soft_crease_protect > 0.05) & (dilated_bin > 0)
        if np.any(cr_active):
            ys_cr, xs_cr = np.where(cr_active)
            pad_cr = max(14, int(round(18.0 * res_scale)))
            cy0, cy1 = max(0, int(ys_cr.min()) - pad_cr), min(H, int(ys_cr.max()) + pad_cr + 1)
            cx0, cx1 = max(0, int(xs_cr.min()) - pad_cr), min(W, int(xs_cr.max()) + pad_cr + 1)
            sl_c2 = (slice(cy0, cy1), slice(cx0, cx1))
            Yc_sub = Y_cur[sl_c2]
            det_sub = detail_protect[sl_c2]
            scp_sub = soft_crease_protect[sl_c2]
            rim_sub = is_letter_border[sl_c2] > 0

            Yc_s = cv2.GaussianBlur(Yc_sub, (0, 0), sigmaX=max(1.2, 1.6 * res_scale))
            gx_c = cv2.Sobel(Yc_s, cv2.CV_32F, 1, 0, ksize=3)
            gy_c = cv2.Sobel(Yc_s, cv2.CV_32F, 0, 1, ksize=3)
            w_st_c = np.where(rim_sub, 0.1, 1.0).astype(np.float32)
            sig_c = max(3.5, 4.5 * res_scale)
            den_st = cv2.GaussianBlur(w_st_c, (0, 0), sigmaX=sig_c) + 1e-5
            jxx_c = cv2.GaussianBlur(w_st_c * gx_c * gx_c, (0, 0), sigmaX=sig_c) / den_st
            jxy_c = cv2.GaussianBlur(w_st_c * gx_c * gy_c, (0, 0), sigmaX=sig_c) / den_st
            jyy_c = cv2.GaussianBlur(w_st_c * gy_c * gy_c, (0, 0), sigmaX=sig_c) / den_st
            th_c = 0.5 * np.arctan2(2.0 * jxy_c, jxx_c - jyy_c) + (np.pi * 0.5)
            tx = np.cos(th_c).astype(np.float32)
            ty = np.sin(th_c).astype(np.float32)

            hc_s, wc_s = Yc_sub.shape
            yy_g, xx_g = np.meshgrid(
                np.arange(hc_s, dtype=np.float32), np.arange(wc_s, dtype=np.float32), indexing="ij"
            )
            w_anc = (np.where(rim_sub, 0.15, 1.0).astype(np.float32) * np.clip(1.0 - det_sub, 0.0, 1.0)).astype(
                np.float32
            )
            src_2c = np.stack([Yc_sub * w_anc, w_anc], axis=-1)
            max_step = max(7.0, 9.0 * res_scale)
            sig_t = max(5.0, 6.5 * res_scale)
            acc_yw = np.zeros_like(src_2c)
            for s_off in np.linspace(-max_step, max_step, 9, dtype=np.float32):
                gs = float(np.exp(-0.5 * ((float(s_off) / sig_t) ** 2)))
                samp = cv2.remap(
                    src_2c,
                    xx_g + s_off * tx,
                    yy_g + s_off * ty,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                acc_yw += gs * samp
            Y_tan_cr = np.where(acc_yw[..., 1] > 0.02, acc_yw[..., 0] / np.maximum(acc_yw[..., 1], 1e-5), Yc_sub)
            Y_target = Y_smooth.copy()
            Y_target[sl_c2] = Y_smooth[sl_c2] * (1.0 - scp_sub) + np.clip(Y_tan_cr, 0.0, 1.0) * scp_sub

        y_blend = np.clip(1.0 - detail_protect, 0.0, 1.0) * flat_gate * flat_feather * flat_strength
        ycrcb_out[..., 0] = np.clip(Y_cur * (1.0 - y_blend) + Y_target * y_blend, 0.0, 1.0)
        if wide_zone_c is not None and fcr_harm is not None and fcb_harm is not None:
            c_harm_w = (
                wide_zone_c
                * flat_feather
                * flat_strength
                * np.clip(t_total / 0.15 + (raw_bin > 0).astype(np.float32), 0.0, 1.0)
            ).astype(np.float32)
            ycrcb_out[..., 1] = np.clip(ycrcb_out[..., 1] * (1.0 - c_harm_w) + fcr_harm * c_harm_w, 0.0, 1.0)
            ycrcb_out[..., 2] = np.clip(ycrcb_out[..., 2] * (1.0 - c_harm_w) + fcb_harm * c_harm_w, 0.0, 1.0)
        restored = np.clip(cv2.cvtColor(ycrcb_out, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)

        if np.any(outside):
            restored[outside] = orig_f[outside]

    # Continuous graded structure-locked refine mask for DifferentialDiffusion:
    # 1.0 on clipped/white-outline/absorbed tracks; 0.72 on narrow letter rim; 0.60 on strictly uniform flat areas.
    r_rim = max(2, int(round(2.5 * res_scale)))
    rim_outer = cv2.dilate(raw_bin, _ellipse_kernel(r_rim), iterations=1) & dilated_bin
    rim_inner = cv2.erode(raw_bin, _ellipse_kernel(r_rim), iterations=1)
    letter_rim = (rim_outer > 0) & (rim_inner == 0)

    Y_final = cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)[..., 0]
    r_flat = max(4, int(round(4.5 * res_scale)))
    loc_range_fin = cv2.dilate(Y_final, _ellipse_kernel(r_flat)) - cv2.erode(Y_final, _ellipse_kernel(r_flat))
    active_zone = ((t_total > 0.03) | (raw_bin > 0)).astype(np.uint8)
    active_dil = cv2.dilate(active_zone, _ellipse_kernel(max(1, int(round(2.0 * res_scale)))), iterations=1) & dilated_bin

    # Lock clean bright base hole interiors (e.g. bright skin visible through torn dark stockings) that MAT-512 missed,
    # while releasing only narrow (~3px) underflow-repaired hole rims so Stage 2 can polish residual transition grain.
    arch_rim_release = (
        (cv2.dilate(underflow_repair_mask.astype(np.uint8), _ellipse_kernel(max(2, int(round(3.0 * res_scale))))) > 0)
        & (dilated_bin > 0)
    )
    bright_hole_raw = (Y_final > 0.78) & ((Y_final - Y_bg) > 0.22) & (~completed_mask)
    bright_hole_core = cv2.erode(bright_hole_raw.astype(np.uint8), _ellipse_kernel(max(2, int(round(3.0 * res_scale))))) > 0
    bright_base_lock = bright_hole_raw & (bright_hole_core | (~arch_rim_release))

    hard_repair = (
        ((oob_total > 0.18) & (~bright_base_lock))
        | (outline_refine_mask & (~bright_base_lock))
        | (underflow_repair_mask & (~bright_base_lock))
        | opaque_terr_mask
        | (completed_mask & (detail_protect <= 0.45) & (soft_crease_protect <= 0.15))
    ) & (dilated_bin > 0)
    hp_fin = np.abs(Y_final - cv2.GaussianBlur(Y_final, (0, 0), sigmaX=max(1.5, 2.0 * res_scale)))
    pure_white_clean_bg = (
        (Y_final >= 0.965)
        & ((restored.max(axis=-1) - restored.min(axis=-1)) <= 0.035)
        & (loc_range_fin <= 0.030)
        & (np.abs(Y_final - Y_bg) <= 0.025)
        & (~hard_repair)
    )
    crease_or_detail = np.maximum(detail_protect, soft_crease_protect)
    rim_repair = (
        letter_rim
        & (detail_protect <= 0.45)
        & (soft_crease_protect <= 0.15)
        & (~bright_base_lock)
        & (~pure_white_clean_bg)
        & (dilated_bin > 0)
    )
    pure_flat_interior = (
        (active_dil > 0)
        & (Y_final >= 0.72)
        & (loc_range_fin <= 0.055)
        & (hp_fin <= 0.015)
        & (soft_crease_protect <= 0.12)
        & (detail_protect <= 0.20)
        & (~bright_base_lock)
        & (~pure_white_clean_bg)
        & (dilated_bin > 0)
    )

    edge_mask_raw = np.maximum(
        hard_repair.astype(np.float32),
        np.maximum(rim_repair.astype(np.float32) * 0.72, pure_flat_interior.astype(np.float32) * 0.60),
    )
    if any_outline:
        close_r = max(4, int(round(4.5 * res_scale)))
        filled_out = cv2.morphologyEx(outline_refine_mask.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse_kernel(close_r)) > 0
        deep_dark = (cv2.erode(raw_bin, _ellipse_kernel(max(5, int(round(5.5 * res_scale))))) > 0) & (Y_final < 0.60)
        safe_fill = filled_out & (~deep_dark) & (~bright_base_lock) & (detail_protect <= 0.55) & (dilated_bin > 0)
        edge_mask_raw = np.maximum(edge_mask_raw, safe_fill.astype(np.float32) * 0.90)

    em_bin = (edge_mask_raw > 0.05).astype(np.uint8)
    n_em, em_lbl, em_stats, _ = cv2.connectedComponentsWithStats(em_bin, connectivity=8)
    min_em_area = max(16, int(round(20.0 * res_scale * res_scale)))
    for cid in range(1, n_em):
        if int(em_stats[cid, cv2.CC_STAT_AREA]) < min_em_area:
            bx, by = int(em_stats[cid, cv2.CC_STAT_LEFT]), int(em_stats[cid, cv2.CC_STAT_TOP])
            bw, bh = int(em_stats[cid, cv2.CC_STAT_WIDTH]), int(em_stats[cid, cv2.CC_STAT_HEIGHT])
            sl_e = (slice(by, by + bh), slice(bx, bx + bw))
            edge_mask_raw[sl_e][em_lbl[sl_e] == cid] = 0.0

    if float(edge_mask_raw.sum()) == 0.0:
        edge_mask_raw = (letter_rim & (~pure_white_clean_bg) & (dilated_bin > 0)).astype(np.float32) * 0.72

    edge_mask_smooth = cv2.GaussianBlur(edge_mask_raw, (0, 0), sigmaX=max(1.4, 1.6 * res_scale))
    struct_gate = np.where(
        hard_repair,
        1.0,
        np.clip(1.0 - (crease_or_detail - 0.30) / 0.25, 0.0, 1.0),
    ).astype(np.float32)
    feathered = np.where(
        Y_final >= 0.65,
        np.maximum(edge_mask_raw * 0.90, edge_mask_smooth),
        np.where(edge_mask_raw > 0.0, np.maximum(edge_mask_raw, edge_mask_smooth * 0.85), 0.0),
    )
    edge_mask_out = (
        np.where(hard_repair, edge_mask_raw, feathered)
        * struct_gate
        * (~bright_base_lock).astype(np.float32)
        * (~pure_white_clean_bg).astype(np.float32)
        * (dilated_bin > 0).astype(np.float32)
    ).astype(np.float32)

    stats["oob_frac"] = float(np.mean(oob_total[fit_mask] > 0.15))
    stats["has_outline"] = bool(any_outline)
    return restored, edge_mask_out, stats


class TranslucentWatermarkInverseBlend:
    """
    Recover original artwork under translucent watermarks (Alpha / Multiply / Screen)
    by fitting per-channel affine parameters against a clean background estimate and
    mathematically inverting the compositing equation without erasing fine lines.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orig_image": ("IMAGE", {"tooltip": "Original watermarked image [B, H, W, C]"}),
                "bg_inpaint_image": ("IMAGE", {"tooltip": "Clean background estimate (e.g., MAT-512 stitched output)"}),
                "watermark_mask": ("MASK", {"tooltip": "Tight raw SAM3 watermark mask before GrowMask"}),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Inverse blend strength"},
                ),
                "min_alpha_keep": (
                    "FLOAT",
                    {
                        "default": 0.20,
                        "min": 0.05,
                        "max": 0.60,
                        "step": 0.01,
                        "tooltip": "Minimum underlying signal transmittance a_c before opaque fallback triggers",
                    },
                ),
                "core_erode_px": (
                    "INT",
                    {"default": 2, "min": 0, "max": 8, "step": 1, "tooltip": "Core erosion radius to avoid anti-aliased border bias"},
                ),
                "edge_band_px": (
                    "INT",
                    {"default": 5, "min": 1, "max": 12, "step": 1, "tooltip": "Outer edge band dilation radius for anti-aliasing and chroma bleed"},
                ),
                "chroma_denoise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Luminance-guided YCbCr chroma blotch suppression (preserves luminance Y 100%)",
                    },
                ),
                "flat_blend": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Seamless flat-region blend toward clean background to eliminate residual luminance ghost while preserving fine lines",
                    },
                ),
                "auto_scale_radii": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Scale morphology and chroma radii automatically for upscaled (e.g., 2x DAT2) images",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("restored_image", "edge_refine_mask")
    FUNCTION = "restore"
    CATEGORY = "Yuri/Image"
    DESCRIPTION = "Single-image translucent watermark physical inverse-blend node with automatic opaque fallback."

    @staticmethod
    def _match_mask_hw(mask_t: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        if mask_t.shape[-2] == target_h and mask_t.shape[-1] == target_w:
            return mask_t
        resized = F.interpolate(mask_t.unsqueeze(1).float(), size=(target_h, target_w), mode="bilinear", align_corners=False)
        return resized.squeeze(1)

    @staticmethod
    def _match_image_hw(img_t: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        if img_t.shape[1] == target_h and img_t.shape[2] == target_w:
            return img_t
        nchw = img_t.permute(0, 3, 1, 2).float()
        resized = F.interpolate(nchw, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return resized.permute(0, 2, 3, 1)

    def restore(
        self,
        orig_image: torch.Tensor,
        bg_inpaint_image: torch.Tensor,
        watermark_mask: torch.Tensor,
        strength: float = 1.0,
        min_alpha_keep: float = 0.20,
        core_erode_px: int = 2,
        edge_band_px: int = 5,
        chroma_denoise: float = 1.0,
        flat_blend: float = 0.85,
        auto_scale_radii: bool = True,
    ):
        batch_size, height, width, _ = orig_image.shape
        orig_cpu = orig_image[..., :3].detach().cpu().float()
        bg_matched = self._match_image_hw(bg_inpaint_image[..., :3].detach().cpu().float(), height, width)
        mask_matched = self._match_mask_hw(watermark_mask.detach().cpu().float(), height, width)

        out_imgs = []
        out_masks = []
        for idx in range(batch_size):
            o_np = orig_cpu[idx].numpy()
            b_idx = idx if idx < bg_matched.shape[0] else -1
            m_idx = idx if idx < mask_matched.shape[0] else -1
            b_np = bg_matched[b_idx].numpy()
            m_np = mask_matched[m_idx].numpy()

            restored_np, edge_mask_np, stats = inverse_blend_single_image(
                o_np,
                b_np,
                m_np,
                strength=float(strength),
                min_alpha_keep=float(min_alpha_keep),
                core_erode_px=int(core_erode_px),
                edge_band_px=int(edge_band_px),
                chroma_denoise=float(chroma_denoise),
                flat_blend=float(flat_blend),
                auto_scale_radii=bool(auto_scale_radii),
            )
            print(f"[TranslucentWatermarkInverseBlend] batch={idx} stats={stats}")
            out_imgs.append(torch.from_numpy(restored_np))
            out_masks.append(torch.from_numpy(edge_mask_np))

        return (torch.stack(out_imgs, dim=0).float(), torch.stack(out_masks, dim=0).float())
