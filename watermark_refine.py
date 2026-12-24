import json
import math
import cv2
import numpy as np
import torch

from .watermark_inverse import _ellipse_kernel


def _compute_crop_dims(
    mask_bin: np.ndarray,
    H: int,
    W: int,
) -> tuple[int, int]:
    """Compute aspect-preserving 32-aligned (crop_w, crop_h) from 2x expanded user mask bbox."""
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0 or len(ys) == 0:
        return 1024, 1024

    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    ew = float(bx1 - bx0) * 2.0
    eh = float(by1 - by0) * 2.0
    ex0 = max(0.0, cx - 0.5 * ew)
    ex1 = min(float(W), cx + 0.5 * ew)
    ey0 = max(0.0, cy - 0.5 * eh)
    ey1 = min(float(H), cy + 0.5 * eh)
    bw = max(1.0, ex1 - ex0)
    bh = max(1.0, ey1 - ey0)

    s = min(1472.0 / max(bw, bh), max(1.0, 896.0 / min(bw, bh)))
    if max(bw * s, bh * s) < 1024.0:
        s = min(1472.0 / max(bw, bh), 1024.0 / max(bw, bh))

    crop_w = int(np.clip(round((bw * s) / 32.0) * 32, 512, 1472))
    crop_h = int(np.clip(round((bh * s) / 32.0) * 32, 512, 1472))
    return crop_w, crop_h


def _compute_qwen_roi_box(
    mask_bin: np.ndarray,
    padding_ratio: float,
    qwen_target_mp: int,
    H: int,
    W: int,
) -> tuple[int, int, int, int, int, int]:
    """Compute generous context box [x0, y0, x1, y1] and 32-aligned (qw, qh) for Qwen Edit."""
    ys, xs = np.where(mask_bin > 0)
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw_m = max(1, bx1 - bx0)
    bh_m = max(1, by1 - by0)

    pad = max(96, int(round(max(bw_m, bh_m) * float(padding_ratio))))
    target_w = min(W, max(bw_m + 2 * pad, int(round(bw_m * 1.8))))
    target_h = min(H, max(bh_m + 2 * pad, int(round(bh_m * 1.8))))

    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    x0 = int(round(cx - 0.5 * target_w))
    y0 = int(round(cy - 0.5 * target_h))
    x0 = max(0, min(W - target_w, x0))
    y0 = max(0, min(H - target_h, y0))
    x1 = min(W, x0 + target_w)
    y1 = min(H, y0 + target_h)

    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    scale = math.sqrt((float(qwen_target_mp) ** 2) / float(cw * ch))
    if max(cw * scale, ch * scale) > 1280.0:
        scale = 1280.0 / float(max(cw, ch))
    qw = int(np.clip(round((cw * scale) / 32.0) * 32, 512, 1280))
    qh = int(np.clip(round((ch * scale) / 32.0) * 32, 512, 1280))
    return int(x0), int(y0), int(x1), int(y1), qw, qh


def _align_qwen_patch(
    orig_patch: np.ndarray,
    qwen_patch: np.ndarray,
    um_patch: np.ndarray,
) -> np.ndarray:
    """Align Qwen edited ROI to orig_patch via ECC affine on clean unmasked context ring."""
    ch, cw = orig_patch.shape[:2]
    ctx_bool = cv2.dilate(um_patch, _ellipse_kernel(3)) == 0
    ctx_count = int(ctx_bool.sum())
    if ctx_count < 200:
        return qwen_patch

    g_orig = cv2.cvtColor((np.clip(orig_patch, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g_qwen = cv2.cvtColor((np.clip(qwen_patch, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ctx_u8 = (ctx_bool.astype(np.uint8) * 255)

    max_dim = max(cw, ch)
    if max_dim > 1024:
        ps = 1024.0 / float(max_dim)
        pw, ph = max(64, int(round(cw * ps))), max(64, int(round(ch * ps)))
        go_p = cv2.resize(g_orig, (pw, ph), interpolation=cv2.INTER_AREA)
        gq_p = cv2.resize(g_qwen, (pw, ph), interpolation=cv2.INTER_AREA)
        cm_p = cv2.resize(ctx_u8, (pw, ph), interpolation=cv2.INTER_NEAREST)
    else:
        ps = 1.0
        go_p, gq_p, cm_p = g_orig, g_qwen, ctx_u8

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    ecc_ok = False
    try:
        if int((cm_p > 0).sum()) >= 150:
            cc, warp_est = cv2.findTransformECC(
                go_p, gq_p, warp, cv2.MOTION_AFFINE, criteria, inputMask=cm_p
            )
            warp_full = warp_est.copy()
            warp_full[0, 2] /= ps
            warp_full[1, 2] /= ps

            sx, sy = float(warp_full[0, 0]), float(warp_full[1, 1])
            shx, shy = float(warp_full[0, 1]), float(warp_full[1, 0])
            tx, ty = float(warp_full[0, 2]), float(warp_full[1, 2])
            max_shift = 0.12 * float(max_dim)
            if (
                float(cc) >= 0.85
                and 0.88 <= sx <= 1.12
                and 0.88 <= sy <= 1.12
                and abs(shx) <= 0.08
                and abs(shy) <= 0.08
                and abs(tx) <= max_shift
                and abs(ty) <= max_shift
            ):
                warp = warp_full
                ecc_ok = True
    except cv2.error:
        ecc_ok = False

    if not ecc_ok:
        try:
            # Phase correlation fallback masked to clean context
            f_o = go_p.astype(np.float32) * (cm_p > 0).astype(np.float32)
            f_q = gq_p.astype(np.float32) * (cm_p > 0).astype(np.float32)
            (dx, dy), resp = cv2.phaseCorrelate(f_o, f_q)
            dx_f, dy_f = float(dx) / ps, float(dy) / ps
            max_tr = 0.08 * float(max_dim)
            if abs(dx_f) <= max_tr and abs(dy_f) <= max_tr and resp > 0.1:
                warp = np.array([[1.0, 0.0, dx_f], [0.0, 1.0, dy_f]], dtype=np.float32)
                ecc_ok = True
        except cv2.error:
            ecc_ok = False

    if not ecc_ok:
        return qwen_patch

    aligned = cv2.warpAffine(
        qwen_patch,
        warp,
        (cw, ch),
        flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return np.clip(aligned, 0.0, 1.0).astype(np.float32)


class WatermarkManualROIPrep:
    """Prepare manual brush mask ROI for Qwen2511 Edit or direct SDXL/Anima mode routing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "user_mask": ("MASK",),
                "refine_mode": (["auto_extract", "manual_polish", "manual_inpaint"], {"default": "auto_extract"}),
                "roi_padding_ratio": ("FLOAT", {"default": 0.75, "min": 0.25, "max": 2.0, "step": 0.05}),
                "qwen_target_mp": ("INT", {"default": 1024, "min": 512, "max": 1280, "step": 64}),
                "polish_feather_px": ("INT", {"default": 6, "min": 0, "max": 32, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "MASK", "BOOLEAN", "MASK", "MASK", "INT", "INT")
    RETURN_NAMES = (
        "qwen_roi_image",
        "roi_meta_json",
        "user_mask_aligned",
        "is_auto_extract",
        "manual_polish_mask",
        "manual_inpaint_mask",
        "crop_w",
        "crop_h",
    )
    FUNCTION = "prepare"
    CATEGORY = "image/watermark"

    def prepare(
        self,
        image: torch.Tensor,
        user_mask: torch.Tensor,
        refine_mode: str = "auto_extract",
        roi_padding_ratio: float = 0.75,
        qwen_target_mp: int = 1024,
        polish_feather_px: int = 6,
    ):
        if image.ndim == 3:
            image = image.unsqueeze(0)
        device = image.device
        img = np.clip(image[0].detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
        H, W = img.shape[:2]

        m_np = user_mask.detach().cpu().numpy().astype(np.float32)
        while m_np.ndim > 2:
            m_np = m_np[0]

        zeros_mask = torch.zeros((1, H, W), dtype=torch.float32, device=device)
        dummy_roi = torch.zeros((1, 512, 512, 3), dtype=torch.float32, device=device)

        if m_np.size == 0 or float(m_np.max()) < 0.05:
            meta = json.dumps({"has_mask": False, "H": H, "W": W})
            return (dummy_roi, meta, zeros_mask, False, zeros_mask, zeros_mask, 1024, 1024)

        if m_np.shape[:2] != (H, W):
            m_np = cv2.resize(m_np, (W, H), interpolation=cv2.INTER_LINEAR)
        m_np = np.clip(m_np, 0.0, 1.0).astype(np.float32)

        mask_bin_crop = (m_np > 0.2).astype(np.uint8)
        crop_w, crop_h = _compute_crop_dims(mask_bin_crop, H, W)
        user_aligned_t = torch.from_numpy(m_np).unsqueeze(0).to(device)

        if refine_mode == "manual_polish":
            fpx = int(polish_feather_px)
            if fpx > 0:
                dil = cv2.dilate((m_np > 0.2).astype(np.float32), _ellipse_kernel(max(1, fpx // 2)))
                blur = cv2.GaussianBlur(dil, (0, 0), sigmaX=max(1.0, fpx * 0.45))
                pol = np.maximum(blur, m_np)
                peak = float(pol.max())
                if peak > 1e-6:
                    pol = np.clip(pol / peak, 0.0, 1.0)
            else:
                pol = m_np.copy()
            manual_polish_t = torch.from_numpy(pol.astype(np.float32)).unsqueeze(0).to(device)
        else:
            manual_polish_t = zeros_mask

        if refine_mode == "manual_inpaint":
            inp = (m_np > 0.25).astype(np.float32)
            manual_inpaint_t = torch.from_numpy(inp).unsqueeze(0).to(device)
        else:
            manual_inpaint_t = zeros_mask

        is_auto_extract = bool(refine_mode == "auto_extract")
        if not is_auto_extract:
            meta = json.dumps({"has_mask": True, "H": H, "W": W})
            return (
                dummy_roi,
                meta,
                user_aligned_t,
                False,
                manual_polish_t,
                manual_inpaint_t,
                crop_w,
                crop_h,
            )

        mask_roi_bin = (m_np > 0.25).astype(np.uint8)
        if not np.any(mask_roi_bin):
            mask_roi_bin = (m_np > 0.05).astype(np.uint8)
        x0, y0, x1, y1, qw, qh = _compute_qwen_roi_box(
            mask_roi_bin, float(roi_padding_ratio), int(qwen_target_mp), H, W
        )
        patch = img[y0:y1, x0:x1]
        cw, ch = x1 - x0, y1 - y0
        interp = cv2.INTER_AREA if (qw < cw and qh < ch) else cv2.INTER_LANCZOS4
        qwen_roi = np.clip(cv2.resize(patch, (qw, qh), interpolation=interp), 0.0, 1.0).astype(np.float32)
        qwen_roi_t = torch.from_numpy(qwen_roi).unsqueeze(0).to(device)

        meta = json.dumps(
            {"has_mask": True, "H": H, "W": W, "box": [x0, y0, x1, y1], "qw": qw, "qh": qh}
        )
        return (
            qwen_roi_t,
            meta,
            user_aligned_t,
            True,
            manual_polish_t,
            manual_inpaint_t,
            crop_w,
            crop_h,
        )


class WatermarkManualQwenStitch:
    """ECC-align Qwen edited ROI on unmasked context ring and selectively stitch extracted diffs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orig_image": ("IMAGE",),
                "qwen_edited_roi": ("IMAGE",),
                "roi_meta_json": ("STRING", {"forceInput": True}),
                "user_mask_aligned": ("MASK",),
                "stitch_mode": (["diff_mask_only", "full_user_mask"], {"default": "diff_mask_only"}),
                "diff_threshold": ("FLOAT", {"default": 0.045, "min": 0.015, "max": 0.20, "step": 0.005}),
                "feather_px": ("INT", {"default": 5, "min": 1, "max": 24, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "BOOLEAN", "IMAGE")
    RETURN_NAMES = ("refined_image", "extracted_mask", "has_extracted", "extract_preview")
    FUNCTION = "stitch"
    CATEGORY = "image/watermark"

    def stitch(
        self,
        orig_image: torch.Tensor,
        qwen_edited_roi: torch.Tensor,
        roi_meta_json: str,
        user_mask_aligned: torch.Tensor,
        stitch_mode: str = "diff_mask_only",
        diff_threshold: float = 0.045,
        feather_px: int = 5,
    ):
        if orig_image.ndim == 3:
            orig_image = orig_image.unsqueeze(0)
        device = orig_image.device
        orig = np.clip(orig_image[0].detach().cpu().numpy().astype(np.float32), 0.0, 1.0)
        H, W = orig.shape[:2]
        res_scale = float(np.clip(min(H, W) / 800.0, 0.75, 2.5))

        zeros_mask = torch.zeros((1, H, W), dtype=torch.float32, device=device)
        orig_t = torch.from_numpy(orig).unsqueeze(0).to(device)

        meta = json.loads(roi_meta_json) if roi_meta_json else {"has_mask": False}
        if not meta.get("has_mask") or "box" not in meta:
            return (orig_t, zeros_mask, False, orig_t)

        x0, y0, x1, y1 = [int(v) for v in meta["box"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        cw, ch = x1 - x0, y1 - y0
        if cw <= 0 or ch <= 0:
            return (orig_t, zeros_mask, False, orig_t)

        u_np = user_mask_aligned.detach().cpu().numpy().astype(np.float32)
        while u_np.ndim > 2:
            u_np = u_np[0]
        if u_np.shape[:2] != (H, W):
            u_np = cv2.resize(u_np, (W, H), interpolation=cv2.INTER_LINEAR)
        user_bin = (u_np > 0.25).astype(np.uint8)
        um_patch = user_bin[y0:y1, x0:x1]

        q_raw = qwen_edited_roi[0].detach().cpu().numpy().astype(np.float32)
        qh_in, qw_in = q_raw.shape[:2]
        interp = cv2.INTER_AREA if (cw < qw_in and ch < qh_in) else cv2.INTER_LANCZOS4
        qwen_patch = np.clip(cv2.resize(q_raw, (cw, ch), interpolation=interp), 0.0, 1.0).astype(np.float32)
        orig_patch = orig[y0:y1, x0:x1]

        # 1. Sub-pixel ECC affine alignment on unmasked context ring
        qwen_aligned = _align_qwen_patch(orig_patch, qwen_patch, um_patch)

        # 2. Subtle clamped local exposure/color match on immediate outer context ring
        ring_r = max(12, int(round(0.08 * min(cw, ch))))
        ring = (cv2.dilate(um_patch, _ellipse_kernel(ring_r)) > 0) & (um_patch == 0)
        if int(ring.sum()) >= 100:
            delta_rgb = np.median(orig_patch[ring] - qwen_aligned[ring], axis=0).astype(np.float32)
            delta_rgb = np.clip(delta_rgb, -0.04, 0.04)
            qwen_aligned = np.clip(qwen_aligned + delta_rgb[None, None, :], 0.0, 1.0).astype(np.float32)

        # 3. Extract diff mask inside painted region (median filter removes 1-2px edge jitter)
        lab_o = cv2.cvtColor((orig_patch * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_q = cv2.cvtColor((qwen_aligned * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        d_lab = np.linalg.norm(lab_o - lab_q, axis=2) / 255.0
        k_med = max(5, int(round(9.0 * res_scale)) | 1)
        d_med = cv2.medianBlur((np.clip(d_lab, 0.0, 1.0) * 255.0).astype(np.uint8), k_med).astype(np.float32) / 255.0

        cand = ((d_med > float(diff_threshold)) & (um_patch > 0)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _ellipse_kernel(max(2, int(round(3.0 * res_scale)))))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _ellipse_kernel(max(3, int(round(4.0 * res_scale)))))

        min_area = max(32, int(0.00002 * H * W))
        raw_wm = np.zeros((ch, cw), dtype=np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for cid in range(1, n_lbl):
            if int(stats[cid, cv2.CC_STAT_AREA]) >= min_area:
                raw_wm[labels == cid] = 1

        has_extracted = bool(int(raw_wm.sum()) >= min_area)
        full_ext_mask = np.zeros((H, W), dtype=np.float32)
        full_ext_mask[y0:y1, x0:x1] = raw_wm.astype(np.float32)

        # 4. Selective seamless composite into full image
        refined = orig.copy()
        sigma = max(2.0, float(feather_px) * res_scale)
        if stitch_mode == "full_user_mask" and np.any(um_patch):
            r_dil = max(3, int(round(float(feather_px) * 1.2 * res_scale)))
            u_dil = cv2.dilate(um_patch, _ellipse_kernel(r_dil))
            alpha = cv2.GaussianBlur(um_patch.astype(np.float32), (0, 0), sigmaX=sigma)
            alpha = np.clip(np.where(um_patch > 0, np.maximum(alpha, 0.98), alpha), 0.0, 1.0)
            alpha = alpha * (u_dil > 0).astype(np.float32)
            refined[y0:y1, x0:x1] = np.clip(
                orig_patch * (1.0 - alpha[..., None]) + qwen_aligned * alpha[..., None], 0.0, 1.0
            ).astype(np.float32)
        elif stitch_mode == "diff_mask_only" and has_extracted:
            r_dil = max(4, int(round(float(feather_px) * 1.4 * res_scale)))
            wm_dil = cv2.dilate(raw_wm, _ellipse_kernel(r_dil))
            alpha = cv2.GaussianBlur(wm_dil.astype(np.float32), (0, 0), sigmaX=sigma)
            alpha = np.clip(np.where(raw_wm > 0, np.maximum(alpha, 0.98), alpha), 0.0, 1.0)
            allow = cv2.dilate(um_patch, _ellipse_kernel(r_dil + 2)) > 0
            alpha = alpha * allow.astype(np.float32)
            refined[y0:y1, x0:x1] = np.clip(
                orig_patch * (1.0 - alpha[..., None]) + qwen_aligned * alpha[..., None], 0.0, 1.0
            ).astype(np.float32)

        # 5. Diagnostic preview image
        prev = orig.copy()
        amber = np.array([1.0, 0.78, 0.15], dtype=np.float32)
        amber_border = np.array([1.0, 0.55, 0.05], dtype=np.float32)
        green = np.array([0.10, 0.95, 0.55], dtype=np.float32)
        bright_green = np.array([0.05, 1.0, 0.35], dtype=np.float32)

        u_bool = user_bin > 0
        if np.any(u_bool):
            prev[u_bool] = prev[u_bool] * 0.70 + amber * 0.30

        ext_bin = (full_ext_mask > 0.35).astype(np.uint8)
        if np.any(ext_bin):
            ext_bool = ext_bin > 0
            prev[ext_bool] = orig[ext_bool] * 0.45 + green * 0.55
            contour = (cv2.dilate(ext_bin, _ellipse_kernel(2)) - ext_bin) > 0
            prev[contour] = bright_green
        elif np.any(user_bin):
            outer = cv2.dilate(user_bin, _ellipse_kernel(3))
            inner = cv2.erode(user_bin, _ellipse_kernel(1))
            prev[(outer - inner) > 0] = amber_border

        refined_t = torch.from_numpy(refined.astype(np.float32)).unsqueeze(0).to(device)
        ext_t = torch.from_numpy(full_ext_mask.astype(np.float32)).unsqueeze(0).to(device)
        prev_t = torch.from_numpy(np.clip(prev, 0.0, 1.0).astype(np.float32)).unsqueeze(0).to(device)
        return (refined_t, ext_t, has_extracted, prev_t)
