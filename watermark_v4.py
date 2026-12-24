import cv2
import numpy as np
import torch

from .watermark_inverse import (
    _compute_t_phys,
    _ellipse_kernel,
    _huber_irls_rgb,
    _step_affine6,
    _step_alpha,
    _step_multiply,
    _step_screen,
    _weighted_guided_filter,
)


def _fit_cluster_linear(
    X: np.ndarray,
    Y: np.ndarray,
    w_smooth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit constrained linear compositing (alpha / multiply / screen, or affine6 if diverse)."""
    if X.shape[0] > 25000:
        idx = np.linspace(0, X.shape[0] - 1, 25000, dtype=np.int64)
        X = X[idx]
        Y = Y[idx]
        if w_smooth is not None:
            w_smooth = w_smooth[idx]

    if w_smooth is not None:
        hi = w_smooth >= 0.45
        if int(hi.sum()) >= 200:
            X = X[hi]
            Y = Y[hi]

    cands = [_huber_irls_rgb(X, Y, fn) for fn in (_step_alpha, _step_multiply, _step_screen)]
    best_a, best_b, best_err = min(cands, key=lambda item: item[2])

    if X.shape[0] >= 32 and float(np.min(np.std(X, axis=0))) >= 0.08:
        a6, b6, e6 = _huber_irls_rgb(X, Y, _step_affine6)
        if e6 < 0.85 * best_err:
            best_a, best_b, best_err = a6, b6, e6

    return best_a.astype(np.float32), best_b.astype(np.float32), float(best_err)


def _group_components_by_shift(
    orig: np.ndarray,
    bg: np.ndarray,
    labels: np.ndarray,
    comp_ids: list[int],
    w_smooth: np.ndarray,
    bg_luma: np.ndarray,
    diff_mag: np.ndarray,
) -> list[list[int]]:
    """Group mask components with matching watermark color shifts over active bright smooth regions."""
    shifts: dict[int, np.ndarray] = {}
    for cid in comp_ids:
        m = labels == cid
        p80 = float(np.percentile(diff_mag[m], 80))
        active = m & (diff_mag >= 0.35 * p80) if p80 > 0.04 else m
        if int(active.sum()) < 20:
            active = m
        wm_b = active & (w_smooth >= 0.35) & (bg_luma > 0.55)
        wm_s = active & (w_smooth >= 0.35)
        if int(wm_b.sum()) >= 20:
            pts = orig[wm_b] - bg[wm_b]
        elif int(wm_s.sum()) >= 20:
            pts = orig[wm_s] - bg[wm_s]
        else:
            pts = orig[active] - bg[active]
        shifts[cid] = np.median(pts, axis=0).astype(np.float32)

    clusters: list[tuple[np.ndarray, list[int]]] = []
    for cid in comp_ids:
        d = shifts[cid]
        d_norm = float(np.linalg.norm(d))
        placed = False
        for c_shift, c_list in clusters:
            c_norm = float(np.linalg.norm(c_shift))
            diff = float(np.linalg.norm(d - c_shift))
            if d_norm < 0.05 and c_norm < 0.05:
                same = diff < 0.045
            elif d_norm < 1e-4 or c_norm < 1e-4:
                same = diff < 0.055
            else:
                cos = float(np.dot(d, c_shift) / (d_norm * c_norm))
                same = diff < 0.14 and cos > 0.85
            if same:
                c_list.append(cid)
                placed = True
                break
        if not placed:
            clusters.append((d, [cid]))
    return [c_list for _, c_list in clusters]


def _estimate_local_t(
    orig: np.ndarray,
    bg: np.ndarray,
    comp_bin: np.ndarray,
    core_bin: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    res_scale: float,
) -> np.ndarray:
    """Confidence-weighted Bayesian blend between photometric t_proj and geometric mask prior."""
    t_phys = _compute_t_phys(orig, a_vec, b_vec, tol=0.025)
    raw_k = comp_bin > 0
    refined_bin = (raw_k & (t_phys > 0.60)).astype(np.uint8)
    if int(refined_bin.sum()) == 0:
        refined_bin = raw_k.astype(np.uint8)
    refined_core = (core_bin > 0) & (t_phys > 0.72)
    soft_prior = cv2.GaussianBlur(refined_bin.astype(np.float32), (0, 0), sigmaX=max(0.8, 1.0 * res_scale))
    t_mask = np.minimum(np.where(refined_core, 1.0, soft_prior).astype(np.float32), t_phys)

    delta_pred = (a_vec - 1.0)[None, None, :] * bg + b_vec[None, None, :]
    delta_obs = orig - bg
    denom = np.sum(delta_pred * delta_pred, axis=2) + 1e-6
    t_proj = np.clip(np.sum(delta_obs * delta_pred, axis=2) / denom, 0.0, 1.0)
    d_perp = np.linalg.norm(delta_obs - t_proj[..., None] * delta_pred, axis=2)

    w_sig = denom / (denom + 0.04 ** 2)
    sig_perp = np.where(refined_core, 0.055, 0.12)
    w_fit = w_sig * np.exp(-(d_perp * d_perp) / (2.0 * (sig_perp * sig_perp)))

    t_raw = w_fit * t_proj + (1.0 - w_fit) * t_mask
    # Extend only up to 3px outside comp_bin where photometric projection confidently matches watermark fringe.
    dil_out = cv2.dilate(comp_bin, _ellipse_kernel(3)) > 0
    outer_fringe = dil_out & (~raw_k) & (d_perp < 0.045) & (t_proj > 0.12) & (denom > 0.004)
    t_raw = np.where(raw_k, t_raw, np.where(outer_fringe, 0.85 * t_proj, 0.0))
    return np.where(dil_out, np.clip(np.minimum(t_raw, t_phys), 0.0, 1.0), 0.0).astype(np.float32)


def _chroma_only_denoise(rgb: np.ndarray, active_mask: np.ndarray, res_scale: float) -> np.ndarray:
    """Denoise Lab a/b chroma inside watermarked pixels while leaving L luminance untouched."""
    if not np.any(active_mask):
        return rgb
    lab = cv2.cvtColor(np.clip(rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    sig_space = float(max(2.0, 2.5 * res_scale))
    for ch in (1, 2):
        plane = np.ascontiguousarray(lab[..., ch], dtype=np.float32)
        blur = cv2.bilateralFilter(plane, d=5, sigmaColor=6.0, sigmaSpace=sig_space)
        lab[..., ch] = np.where(active_mask, blur, plane)
    out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _boundary_step_errors(
    orig: np.ndarray,
    inv: np.ndarray,
    comp_bin: np.ndarray,
    clean_outside: np.ndarray,
) -> tuple[float, float]:
    """Compare 2px inner ring of component to immediate clean neighbor pixels."""
    ero2 = cv2.erode(comp_bin, _ellipse_kernel(2))
    inner_ring = (comp_bin > 0) & (ero2 == 0)
    if not np.any(inner_ring):
        inner_ring = comp_bin > 0

    clean_f = clean_outside.astype(np.float32)
    k = (7, 7)
    w_sum = cv2.boxFilter(clean_f, cv2.CV_32F, k, normalize=False)
    nbr_rgb = cv2.boxFilter(orig * clean_f[..., None], cv2.CV_32F, k, normalize=False) / np.maximum(w_sum[..., None], 1e-6)

    valid = inner_ring & (w_sum >= 4.0)
    if int(valid.sum()) < 8:
        return 0.0, 0.0

    orig_jump = float(np.median(np.linalg.norm(orig[valid] - nbr_rgb[valid], axis=1)))
    inv_jump = float(np.median(np.linalg.norm(inv[valid] - nbr_rgb[valid], axis=1)))
    return orig_jump, inv_jump


class AdaptiveWatermarkRestore:
    """Clean dual-path watermark restorer: pure linear inverse + automatic Inpaint routing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orig_image": ("IMAGE",),
                "bg_inpaint_image": ("IMAGE",),
                "watermark_mask": ("MASK",),
                "route_mode": (["auto", "translucent_only", "inpaint_only"], {"default": "auto"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "core_erode_px": ("INT", {"default": 2, "min": 1, "max": 8}),
                "polish_band_px": ("INT", {"default": 4, "min": 1, "max": 12}),
                "inpaint_expand_px": ("INT", {"default": 4, "min": 0, "max": 16}),
                "filter_corner_copyright": ("BOOLEAN", {"default": True}),
                "auto_scale_radii": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("pure_restored_image", "polish_mask", "inpaint_mask", "route_preview")
    FUNCTION = "restore"
    CATEGORY = "image/watermark"

    def restore(
        self,
        orig_image: torch.Tensor,
        bg_inpaint_image: torch.Tensor,
        watermark_mask: torch.Tensor,
        route_mode: str = "auto",
        strength: float = 1.0,
        core_erode_px: int = 2,
        polish_band_px: int = 4,
        inpaint_expand_px: int = 4,
        filter_corner_copyright: bool = True,
        auto_scale_radii: bool = True,
    ):
        if orig_image.ndim == 3:
            orig_image = orig_image.unsqueeze(0)
        if bg_inpaint_image.ndim == 3:
            bg_inpaint_image = bg_inpaint_image.unsqueeze(0)
        if watermark_mask.ndim == 2:
            watermark_mask = watermark_mask.unsqueeze(0)

        batch = orig_image.shape[0]
        device = orig_image.device
        out_imgs = []
        out_polish = []
        out_inpaint = []
        out_previews = []

        for idx in range(batch):
            orig = orig_image[idx].detach().cpu().numpy().astype(np.float32)
            H, W = orig.shape[:2]

            bg_raw = bg_inpaint_image[min(idx, bg_inpaint_image.shape[0] - 1)].detach().cpu().numpy().astype(np.float32)
            if bg_raw.shape[:2] != (H, W):
                bg_raw = cv2.resize(bg_raw, (W, H), interpolation=cv2.INTER_LINEAR)

            m_raw = watermark_mask[min(idx, watermark_mask.shape[0] - 1)].detach().cpu().numpy().astype(np.float32)
            if m_raw.shape[:2] != (H, W):
                m_raw = cv2.resize(m_raw, (W, H), interpolation=cv2.INTER_LINEAR)

            res_img, pol_m, inp_m, prev_img = self._process_single(
                orig,
                bg_raw,
                m_raw,
                route_mode=route_mode,
                strength=float(strength),
                core_erode_px=int(core_erode_px),
                polish_band_px=int(polish_band_px),
                inpaint_expand_px=int(inpaint_expand_px),
                filter_corner_copyright=bool(filter_corner_copyright),
                auto_scale_radii=bool(auto_scale_radii),
            )
            out_imgs.append(torch.from_numpy(res_img))
            out_polish.append(torch.from_numpy(pol_m))
            out_inpaint.append(torch.from_numpy(inp_m))
            out_previews.append(torch.from_numpy(prev_img))

        return (
            torch.stack(out_imgs, dim=0).to(device),
            torch.stack(out_polish, dim=0).to(device),
            torch.stack(out_inpaint, dim=0).to(device),
            torch.stack(out_previews, dim=0).to(device),
        )

    def _process_single(
        self,
        orig: np.ndarray,
        bg: np.ndarray,
        mask_soft: np.ndarray,
        route_mode: str,
        strength: float,
        core_erode_px: int,
        polish_band_px: int,
        inpaint_expand_px: int,
        filter_corner_copyright: bool,
        auto_scale_radii: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        H, W = orig.shape[:2]
        res_scale = float(np.clip(min(H, W) / 800.0, 0.75, 2.5)) if auto_scale_radii else 1.0
        r_erode = max(1, int(round(core_erode_px * res_scale)))
        r_polish = max(1, int(round(polish_band_px * res_scale)))
        r_inp = max(0, int(round(inpaint_expand_px * res_scale)))

        mask_bin = (mask_soft > 0.35).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        min_area = max(32, int(0.00004 * H * W))

        surviving_ids: list[int] = []
        clean_mask_all = np.zeros((H, W), dtype=np.uint8)
        for cid in range(1, num_labels):
            x, y, w, h, area = [int(v) for v in stats[cid]]
            if area < min_area:
                continue
            if filter_corner_copyright:
                in_tb = (y + h <= 0.06 * H) or (y >= 0.94 * H)
                in_corner = (
                    (x + w <= 0.25 * W)
                    or (x >= 0.75 * W)
                    or (0.35 * W <= x and x + w <= 0.65 * W and h <= 0.025 * H)
                )
                if in_tb and in_corner and area < 0.002 * H * W:
                    continue
            surviving_ids.append(cid)
            clean_mask_all[labels == cid] = 1

        if not surviving_ids:
            zeros = np.zeros((H, W), dtype=np.float32)
            return orig.copy(), zeros, zeros, orig.copy()

        if route_mode == "inpaint_only":
            inpaint_mask = self._build_inpaint_mask(clean_mask_all, r_inp, has_hollow=True)
            zeros = np.zeros((H, W), dtype=np.float32)
            preview = self._build_preview(orig, np.zeros((H, W), dtype=np.uint8), clean_mask_all)
            return orig.copy(), zeros, inpaint_mask, preview

        gx = cv2.Sobel(bg, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(bg, cv2.CV_32F, 0, 1, ksize=3)
        grad_bg = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))
        w_smooth = (1.0 / (1.0 + (grad_bg / 0.03) ** 2)).astype(np.float32)
        bg_luma = np.dot(bg, np.array([0.299, 0.587, 0.114], dtype=np.float32))
        diff_mag = np.linalg.norm(orig - bg, axis=2)

        clusters = _group_components_by_shift(orig, bg, labels, surviving_ids, w_smooth, bg_luma, diff_mag)

        inv_candidate = orig.copy()
        t_global = np.zeros((H, W), dtype=np.float32)
        path_a_bin = np.zeros((H, W), dtype=np.uint8)
        path_b_bin = np.zeros((H, W), dtype=np.uint8)
        has_hollow_b = False

        clean_outside = clean_mask_all == 0
        min_hollow_area = max(200, int(0.00025 * H * W))

        for c_list in clusters:
            cluster_bin = np.isin(labels, c_list).astype(np.uint8)
            eroded = cv2.erode(cluster_bin, _ellipse_kernel(r_erode))
            fit_mask = (eroded if int(eroded.sum()) >= 30 else cluster_bin) > 0
            p80_cl = float(np.percentile(diff_mag[fit_mask], 80)) if np.any(fit_mask) else 0.0
            if p80_cl > 0.04:
                active_fit = fit_mask & (diff_mag >= 0.35 * p80_cl)
                if int(active_fit.sum()) >= 60:
                    fit_mask = active_fit

            a_vec, b_vec, fit_err = _fit_cluster_linear(bg[fit_mask], orig[fit_mask], w_smooth[fit_mask])

            t_cluster = _estimate_local_t(orig, bg, cluster_bin, eroded, a_vec, b_vec, res_scale)
            denom = np.maximum(1.0 - t_cluster[..., None] * (1.0 - a_vec[None, None, :]), 0.22)
            inv_c = np.clip((orig - t_cluster[..., None] * b_vec[None, None, :]) / denom, 0.0, 1.0).astype(np.float32)

            dil_c = cv2.dilate(cluster_bin, _ellipse_kernel(3)) > 0
            inv_candidate[dil_c] = inv_c[dil_c]
            t_global[dil_c] = np.maximum(t_global[dil_c], t_cluster[dil_c])

            # Prevent pinkish additive b subtraction from shifting warm/neutral crease shadows green/cyan.
            if float(b_vec[0] - b_vec[1]) > 0.05:
                rg_orig = orig[..., 0] - orig[..., 1]
                rg_inv = inv_candidate[..., 0] - inv_candidate[..., 1]
                green_shift = dil_c & (rg_orig >= -0.03) & (rg_inv < -0.004) & (inv_candidate[..., 1] > 0.10)
                if np.any(green_shift):
                    target_g = np.clip(inv_candidate[..., 0] - np.minimum(rg_orig, 0.015), 0.0, 1.0)
                    new_g = np.where(green_shift, np.minimum(inv_candidate[..., 1], target_g), inv_candidate[..., 1])
                    inv_candidate[..., 1] = new_g
                    # Prevent clamping G alone from leaving B high and turning shadow creases bright blue.
                    b_cap = np.maximum(new_g + 0.02, orig[..., 2])
                    inv_candidate[..., 2] = np.where(
                        green_shift, np.minimum(inv_candidate[..., 2], b_cap), inv_candidate[..., 2]
                    )

            eff_opacity = float(np.mean(1.0 - a_vec))
            cluster_clean = (fit_err <= 0.05) and (0.05 <= eff_opacity <= 0.55)

            for cid in c_list:
                comp_bin = (labels == cid).astype(np.uint8)
                comp_area = int(stats[cid, cv2.CC_STAT_AREA])
                comp_ero = cv2.erode(comp_bin, _ellipse_kernel(r_erode))
                core_ratio = float(comp_ero.sum()) / float(max(comp_area, 1))

                orig_jump, inv_jump = _boundary_step_errors(orig, inv_c, comp_bin, clean_outside)
                bg_luma_med = float(np.median(bg_luma[comp_bin > 0]))

                is_hollow = (
                    core_ratio < 0.22
                    and comp_area >= min_hollow_area
                    and comp_area < int(0.018 * H * W)
                )
                route_b = False
                if route_mode == "auto":
                    large_enough = comp_area >= min_hollow_area
                    if cluster_clean:
                        # Lock clean translucent clusters in Path A; promote only genuine dark-on-dark or severe boundary fails.
                        if (bg_luma_med < 0.28 and large_enough) or (
                            inv_jump >= 0.080 and inv_jump >= 0.78 * max(orig_jump, 1e-4) and large_enough
                        ):
                            route_b = True
                    else:
                        if eff_opacity > 0.56 and large_enough:
                            route_b = True
                        elif eff_opacity < 0.03 and orig_jump >= 0.015:
                            route_b = True
                        elif fit_err > 0.095 and inv_jump >= 0.055 and large_enough:
                            route_b = True
                        elif is_hollow and inv_jump >= 0.055:
                            route_b = True
                        elif inv_jump >= 0.055 and inv_jump >= 0.70 * max(orig_jump, 1e-4) and large_enough:
                            route_b = True
                        elif bg_luma_med < 0.28 and large_enough:
                            route_b = True

                if route_b:
                    path_b_bin[comp_bin > 0] = 1
                    if is_hollow:
                        has_hollow_b = True
                else:
                    path_a_bin[comp_bin > 0] = 1

        # In auto mode, promote local dark/mid-dark failed spots (black stockings, dark blazer) to Path B.
        if route_mode == "auto" and np.any(path_a_bin):
            inv_vs_bg = np.linalg.norm(inv_candidate - bg, axis=2)
            orig_vs_bg = np.linalg.norm(orig - bg, axis=2)
            suspect_dark = (
                (path_a_bin > 0)
                & (w_smooth >= 0.35)
                & (bg_luma < 0.25)
                & (inv_vs_bg > 0.055)
                & (orig_vs_bg > 0.03)
            ).astype(np.uint8)
            suspect_mid = (
                (path_a_bin > 0)
                & (w_smooth >= 0.45)
                & (bg_luma < 0.46)
                & (inv_vs_bg > 0.075)
                & (orig_vs_bg > 0.035)
            ).astype(np.uint8)
            for susp, base_area in ((suspect_dark, 80.0), (suspect_mid, 180.0)):
                susp_open = cv2.morphologyEx(susp, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
                n_sub, sub_lbl, sub_stats, _ = cv2.connectedComponentsWithStats(susp_open, connectivity=8)
                min_sub = max(int(base_area * 0.75), int(round(base_area * res_scale * res_scale)))
                for sid in range(1, n_sub):
                    if int(sub_stats[sid, cv2.CC_STAT_AREA]) >= min_sub:
                        blob = cv2.dilate((sub_lbl == sid).astype(np.uint8), _ellipse_kernel(2)) & (path_a_bin > 0)
                        path_b_bin[blob > 0] = 1
                        path_a_bin[blob > 0] = 0

        pure_restored = orig.copy()
        if np.any(path_a_bin):
            active_a = (path_a_bin > 0) | ((t_global > 0.08) & (path_b_bin == 0))
            chroma_zone = active_a & (t_global > 0.15)
            inv_clean = _chroma_only_denoise(inv_candidate, chroma_zone, res_scale)
            blend_alpha = cv2.GaussianBlur(active_a.astype(np.float32), (0, 0), sigmaX=0.8)
            blend_alpha = np.where(active_a, np.maximum(blend_alpha, 0.85), blend_alpha)
            dil_a = cv2.dilate(active_a.astype(np.uint8), _ellipse_kernel(1))
            blend_alpha = np.where(dil_a > 0, blend_alpha, 0.0) * float(np.clip(strength, 0.0, 1.0))
            pure_restored = np.clip(
                orig * (1.0 - blend_alpha[..., None]) + inv_clean * blend_alpha[..., None],
                0.0,
                1.0,
            ).astype(np.float32)

            # Smooth-only luminance flat_blend (0.85): erases 1-2px letter rims on flat skin/sheet while keeping lines crisp.
            ycrcb = cv2.cvtColor(pure_restored, cv2.COLOR_RGB2YCrCb)
            Y_cur = ycrcb[..., 0]
            Y_guide = cv2.GaussianBlur(Y_cur, (0, 0), sigmaX=max(1.0, 1.2 * res_scale))
            r_loc = max(2, int(round(2.5 * res_scale)))
            loc_range_y = cv2.dilate(Y_guide, _ellipse_kernel(r_loc)) - cv2.erode(Y_guide, _ellipse_kernel(r_loc))
            flat_gate = np.clip(1.0 - (loc_range_y - 0.09) / 0.07, 0.0, 1.0).astype(np.float32)
            dil_a_f = cv2.dilate(active_a.astype(np.uint8), _ellipse_kernel(max(2, int(round(3.0 * res_scale)))))
            flat_feather = (
                np.clip(
                    cv2.GaussianBlur(dil_a_f.astype(np.float32), (0, 0), sigmaX=max(1.5, 2.2 * res_scale)),
                    0.0,
                    1.0,
                )
                * dil_a_f.astype(np.float32)
            )
            y_w = (np.where(active_a | (t_global > 0.04), 0.02, 1.0).astype(np.float32) * flat_gate).astype(np.float32)
            y_r = max(8, int(round(10.0 * res_scale)))
            Y_smooth = np.clip(_weighted_guided_filter(Y_guide, Y_cur, y_w, radius=y_r, eps=0.02), 0.0, 1.0)
            y_blend = flat_gate * flat_feather * 0.85 * float(np.clip(strength, 0.0, 1.0))
            ycrcb[..., 0] = np.clip(Y_cur * (1.0 - y_blend) + Y_smooth * y_blend, 0.0, 1.0)
            pure_restored = np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
            outside_f = dil_a_f == 0
            if np.any(outside_f):
                pure_restored[outside_f] = orig[outside_f]

        polish_mask = self._build_polish_mask(path_a_bin, pure_restored, r_polish, res_scale)
        inpaint_mask = self._build_inpaint_mask(path_b_bin, r_inp, has_hollow=has_hollow_b)
        preview = self._build_preview(orig, path_a_bin, path_b_bin)

        return pure_restored, polish_mask, inpaint_mask, preview

    @staticmethod
    def _build_polish_mask(
        path_a_bin: np.ndarray,
        pure_restored: np.ndarray,
        r_polish: int,
        res_scale: float,
    ) -> np.ndarray:
        """Graded polish mask for SDXL + DifferentialDiffusion (1.0 on rim, 0.65 flat core, 0.20 lines)."""
        if not np.any(path_a_bin):
            return np.zeros(path_a_bin.shape, dtype=np.float32)
        r_rim = max(2, int(round(2.5 * res_scale)))
        k_rim = _ellipse_kernel(r_rim)
        ero = cv2.erode(path_a_bin, k_rim).astype(np.float32)
        rim_ring = np.clip(cv2.dilate(path_a_bin, k_rim).astype(np.float32) - ero, 0.0, 1.0)

        Y_res = cv2.cvtColor(np.clip(pure_restored, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)[..., 0]
        Y_g = cv2.GaussianBlur(Y_res, (0, 0), sigmaX=max(1.0, 1.2 * res_scale))
        r_loc = max(2, int(round(2.5 * res_scale)))
        loc_range = cv2.dilate(Y_g, _ellipse_kernel(r_loc)) - cv2.erode(Y_g, _ellipse_kernel(r_loc))
        flat_gate = np.clip(1.0 - (loc_range - 0.09) / 0.07, 0.0, 1.0).astype(np.float32)

        core_weight = ero * (0.20 + 0.45 * flat_gate)
        raw_pol = np.maximum(rim_ring, core_weight)
        sigma = max(1.0, 0.40 * r_polish)
        pol = cv2.GaussianBlur(raw_pol, (0, 0), sigmaX=sigma)
        pol = cv2.GaussianBlur(np.maximum(pol, 0.95 * rim_ring), (0, 0), sigmaX=0.6)
        outer_cap = cv2.dilate(path_a_bin, _ellipse_kernel(r_polish + 2))
        pol = np.where(outer_cap > 0, pol, 0.0)
        peak = float(pol.max())
        if peak > 1e-4:
            pol = np.clip(pol / peak, 0.0, 1.0)
        return pol.astype(np.float32)

    @staticmethod
    def _build_inpaint_mask(path_b_bin: np.ndarray, r_inp: int, has_hollow: bool) -> np.ndarray:
        if not np.any(path_b_bin):
            return np.zeros(path_b_bin.shape, dtype=np.float32)
        m = path_b_bin.copy()
        if has_hollow:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse_kernel(3))
        if r_inp > 0:
            m = cv2.dilate(m, _ellipse_kernel(r_inp))
        return m.astype(np.float32)

    @staticmethod
    def _build_preview(orig: np.ndarray, path_a_bin: np.ndarray, path_b_bin: np.ndarray) -> np.ndarray:
        prev = orig.copy()
        a_only = (path_a_bin > 0) & (path_b_bin == 0)
        b_mask = path_b_bin > 0
        green = np.array([0.15, 0.90, 0.30], dtype=np.float32)
        red = np.array([0.95, 0.20, 0.20], dtype=np.float32)
        if np.any(a_only):
            prev[a_only] = prev[a_only] * 0.55 + green * 0.45
        if np.any(b_mask):
            prev[b_mask] = prev[b_mask] * 0.55 + red * 0.45
        return np.clip(prev, 0.0, 1.0).astype(np.float32)
