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
    a = float(np.clip(np.sum(w[:, None] * dx * dy) / max(den, 1e-12), 0.0, 1.0)) if den > 1e-10 else 1.0
    b = np.clip(my - a * mx, 0.0, 1.0 - a)
    return np.full((3,), a, dtype=np.float64), b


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


def _denoise_chroma_ycrcb(
    restored_rgb: np.ndarray,
    t_map: np.ndarray,
    dilated_bin: np.ndarray,
    chroma_denoise: float,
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

    cr_filt = _weighted_guided_filter(Y, Cr, w, radius=7, eps=0.004)
    cr_filt = _weighted_guided_filter(Y, cr_filt, w, radius=4, eps=0.0025)
    cb_filt = _weighted_guided_filter(Y, Cb, w, radius=7, eps=0.004)
    cb_filt = _weighted_guided_filter(Y, cb_filt, w, radius=4, eps=0.0025)

    blend = (
        np.clip(cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=1.0), 0.0, 1.0)
        * dilated_bin.astype(np.float32)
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


def inverse_blend_single_image(
    orig_np: np.ndarray,
    bg_np: np.ndarray,
    mask_np: np.ndarray,
    strength: float = 1.0,
    min_alpha_keep: float = 0.20,
    core_erode_px: int = 2,
    edge_band_px: int = 5,
    chroma_denoise: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Physically invert a semi-transparent watermark (Alpha, Multiply, or Screen)
    using a clean background estimate (e.g., MAT-512) inside the mask core,
    preserving fine dark details underneath translucent letters.
    """
    orig_f = np.asarray(orig_np, dtype=np.float32)
    bg_f = np.asarray(bg_np, dtype=np.float32)
    mask_f = np.asarray(mask_np, dtype=np.float32)

    raw_bin = (mask_f >= 0.5).astype(np.uint8)
    if int(raw_bin.sum()) == 0:
        return orig_f.copy(), np.zeros_like(mask_f, dtype=np.float32), {"mode": "empty"}

    core_bin = raw_bin
    if core_erode_px > 0:
        eroded = cv2.erode(raw_bin, _ellipse_kernel(core_erode_px), iterations=1)
        if int(eroded.sum()) >= 32:
            core_bin = eroded
        elif core_erode_px > 1:
            eroded1 = cv2.erode(raw_bin, _ellipse_kernel(1), iterations=1)
            if int(eroded1.sum()) >= 16:
                core_bin = eroded1

    dilated_bin = cv2.dilate(raw_bin, _ellipse_kernel(max(1, int(edge_band_px))), iterations=1)

    # Local gradient of clean background estimate downweights blurred transition zones during fit.
    bg_gray = cv2.cvtColor(np.clip(bg_f, 0.0, 1.0), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bg_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    core_idx = core_bin > 0
    core_grad = grad_mag[core_idx]
    grad_thresh = float(np.percentile(core_grad, 70)) if core_grad.size > 0 else 0.0
    fit_mask = core_idx & (grad_mag <= grad_thresh + 1e-6)
    if int(fit_mask.sum()) < 32:
        fit_mask = core_idx

    # Exclude unwatermarked background gaps inside loose SAM3 blobs.
    diff_mag = np.linalg.norm(orig_f - bg_f, axis=-1)
    core_diff = diff_mag[core_idx]
    p80_diff = float(np.percentile(core_diff, 80)) if core_diff.size > 0 else 0.0
    if p80_diff > 0.06:
        gap_filtered = fit_mask & (diff_mag >= 0.35 * p80_diff)
        if int(gap_filtered.sum()) >= 32:
            fit_mask = gap_filtered
        else:
            gap_core = core_idx & (diff_mag >= 0.35 * p80_diff)
            if int(gap_core.sum()) >= 32:
                fit_mask = gap_core

    X = bg_f[fit_mask].astype(np.float64)
    Y = orig_f[fit_mask].astype(np.float64)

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
    e1 = float(e_best)

    stats = {
        "mode": "inverse",
        "fit_model": best_name,
        "a": a_vec.tolist(),
        "b": b_vec.tolist(),
        "e0": e0,
        "e1": e1,
        "fit_pixels": int(fit_mask.sum()),
    }

    if float(np.min(a_vec)) < float(min_alpha_keep) or e0 < 0.015 or e1 > 0.85 * e0:
        stats["mode"] = "fallback_opaque"
        feather = cv2.GaussianBlur(dilated_bin.astype(np.float32), (0, 0), sigmaX=1.0)
        fb_w = np.clip(feather, 0.0, 1.0) * dilated_bin.astype(np.float32) * float(strength)
        restored = orig_f * (1.0 - fb_w[..., None]) + bg_f * fb_w[..., None]
        edge_mask = dilated_bin.astype(np.float32)
        return np.clip(restored, 0.0, 1.0).astype(np.float32), edge_mask, stats

    # Exact physical feasibility bound prevents false inversion on white/frill triangles & dark straps.
    t_phys = _compute_t_phys(orig_f, a_vec, b_vec, tol=0.025)
    refined_bin = ((raw_bin > 0) & (t_phys > 0.60)).astype(np.uint8)
    if int(refined_bin.sum()) == 0:
        refined_bin = raw_bin
    refined_core = ((core_bin > 0) & (t_phys > 0.72)).astype(np.uint8)
    soft_prior = cv2.GaussianBlur(refined_bin.astype(np.float32), (0, 0), sigmaX=1.0)
    t_mask = np.minimum(np.where(refined_core > 0, 1.0, soft_prior).astype(np.float32), t_phys)

    delta_pred = (a_vec[None, None, :] - 1.0) * bg_f + b_vec[None, None, :]
    delta_obs = orig_f - bg_f
    denom = np.sum(delta_pred * delta_pred, axis=-1) + 1e-6
    t_proj = np.clip(np.sum(delta_obs * delta_pred, axis=-1) / denom, 0.0, 1.0)
    d_perp = np.linalg.norm(delta_obs - t_proj[..., None] * delta_pred, axis=-1)

    w_sig = denom / (denom + 0.04 ** 2)
    w_fit = w_sig * np.exp(-(d_perp * d_perp) / (2.0 * (0.12 ** 2)))

    t_raw = w_fit * t_proj + (1.0 - w_fit) * t_mask
    t = np.clip(np.minimum(t_raw, t_phys) * dilated_bin.astype(np.float32) * float(strength), 0.0, 1.0).astype(np.float32)

    a_eff = 1.0 + t[..., None] * (a_vec[None, None, :] - 1.0)
    b_eff = t[..., None] * b_vec[None, None, :]
    inv_raw = (orig_f - b_eff) / np.maximum(a_eff, float(min_alpha_keep))

    oob = np.max(np.maximum(-inv_raw, inv_raw - 1.0), axis=-1)
    inv_clipped = np.clip(inv_raw, 0.0, 1.0)

    alpha_fb = np.clip((oob - 0.15) / 0.25, 0.0, 1.0)
    restored = inv_clipped * (1.0 - alpha_fb[..., None]) + bg_f * alpha_fb[..., None]

    outside = dilated_bin == 0
    if np.any(outside):
        restored[outside] = orig_f[outside]

    restored = np.clip(restored, 0.0, 1.0).astype(np.float32)
    restored = _denoise_chroma_ycrcb(restored, t, dilated_bin, chroma_denoise=chroma_denoise)

    # Strap-safe edge_refine_mask: covers actual transition band minus sharp recovered dark lines.
    trans = ((t > 0.06) & (t < 0.92)).astype(np.uint8)
    trans_dil = cv2.dilate(trans, _ellipse_kernel(1), iterations=1)
    rec_gray = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY)
    rgx = cv2.Sobel(rec_gray, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(rec_gray, cv2.CV_32F, 0, 1, ksize=3)
    g_rec = np.hypot(rgx, rgy)

    oob_mask = (oob > 0.15).astype(np.uint8)
    trans_safe = np.where((g_rec > 0.30) & (oob_mask == 0), 0, trans_dil).astype(np.uint8)
    edge_mask_bin = np.clip(trans_safe | oob_mask, 0, 1).astype(np.uint8)
    if int(edge_mask_bin.sum()) == 0:
        edge_mask_bin = raw_bin

    stats["oob_frac"] = float(np.mean(oob[fit_mask] > 0.15))
    return restored, edge_mask_bin.astype(np.float32), stats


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
            )
            print(f"[TranslucentWatermarkInverseBlend] batch={idx} stats={stats}")
            out_imgs.append(torch.from_numpy(restored_np))
            out_masks.append(torch.from_numpy(edge_mask_np))

        return (torch.stack(out_imgs, dim=0).float(), torch.stack(out_masks, dim=0).float())
