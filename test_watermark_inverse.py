import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watermark_inverse import TranslucentWatermarkInverseBlend, inverse_blend_single_image


def _make_scene_with_curved_strap(h: int = 256, w: int = 256):
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.empty((h, w, 3), dtype=np.float32)
    # Left half bright sheet, right half warm skin tone with smooth shading.
    sheet = np.stack(
        [0.98 - 0.05 * (y_grid / h), 0.98 - 0.04 * (y_grid / h), 0.99 - 0.03 * (y_grid / h)],
        axis=-1,
    )
    skin = np.stack(
        [0.99 - 0.03 * (x_grid / w), 0.87 - 0.06 * (y_grid / h), 0.82 - 0.05 * (y_grid / h)],
        axis=-1,
    )
    blend_x = np.clip((x_grid - 105.0) / 16.0, 0.0, 1.0)[..., None]
    clean = sheet * (1.0 - blend_x) + skin * blend_x

    # Background estimate lacks the curving dark garter strap.
    bg_est = clean.copy()

    # Add curved black garter strap U-loop + clasp to ground truth clean image.
    u8 = (clean * 255.0).astype(np.uint8)
    pts = np.array([[60, 150], [95, 118], [135, 128], [160, 165], [138, 192], [115, 165]], dtype=np.int32)
    cv2.polylines(u8, [pts], isClosed=False, color=(28, 22, 32), thickness=5, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    # Diagonal pink text watermark mask overlapping the curved strap.
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (25, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.65, 255, 10, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.7)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    return clean, bg_est, alpha_mask, raw_mask


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        diff = a[mask > 0.5] - b[mask > 0.5]
    else:
        diff = a - b
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def test_alpha_blend_preserves_curved_strap():
    clean, bg_est, alpha_mask, raw_mask = _make_scene_with_curved_strap()
    wm_color = np.array([0.92, 0.08, 0.38], dtype=np.float32)
    opacity = 0.32
    a = alpha_mask[..., None] * opacity
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_est, raw_mask)
    assert stats["mode"] == "inverse"
    psnr_core = _psnr(clean, restored, raw_mask)
    print(f"Alpha blend inverse stats={stats}, core PSNR={psnr_core:.2f} dB")
    assert psnr_core > 38.0, f"Expected PSNR > 38 dB, got {psnr_core:.2f}"
    outside = cv2.dilate(raw_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    assert np.array_equal(observed[outside], restored[outside]), "Outside pixels must stay bit-exact"
    assert float(edge_mask.sum()) > 0


def test_multiply_watermark_recovery():
    clean, bg_est, alpha_mask, raw_mask = _make_scene_with_curved_strap()
    mult = np.array([0.96, 0.66, 0.77], dtype=np.float32)
    eff_m = 1.0 - alpha_mask[..., None] * (1.0 - mult[None, None, :])
    observed = clean * eff_m

    restored, _, stats = inverse_blend_single_image(observed, bg_est, raw_mask)
    assert stats["mode"] == "inverse"
    psnr_core = _psnr(clean, restored, raw_mask)
    print(f"Multiply inverse stats={stats}, core PSNR={psnr_core:.2f} dB")
    assert psnr_core > 38.0, f"Expected PSNR > 38 dB, got {psnr_core:.2f}"


def test_screen_watermark_recovery():
    clean, bg_est, alpha_mask, raw_mask = _make_scene_with_curved_strap()
    scr = np.array([0.35, 0.25, 0.30], dtype=np.float32)
    eff_s = alpha_mask[..., None] * scr[None, None, :]
    observed = 1.0 - (1.0 - clean) * (1.0 - eff_s)

    restored, _, stats = inverse_blend_single_image(observed, bg_est, raw_mask)
    assert stats["mode"] == "inverse"
    psnr_core = _psnr(clean, restored, raw_mask)
    print(f"Screen inverse stats={stats}, core PSNR={psnr_core:.2f} dB")
    assert psnr_core > 33.0, f"Expected PSNR > 33 dB, got {psnr_core:.2f}"


def test_opaque_watermark_fallback():
    clean, bg_est, alpha_mask, raw_mask = _make_scene_with_curved_strap()
    wm_color = np.array([0.95, 0.20, 0.50], dtype=np.float32)
    a = alpha_mask[..., None] * 0.98
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_est, raw_mask)
    print(f"Opaque fallback stats={stats}")
    assert stats["mode"] == "fallback_opaque"
    assert float(np.mean(np.abs(restored[raw_mask > 0.5] - bg_est[raw_mask > 0.5]))) < 0.03
    assert float(edge_mask[raw_mask > 0.5].min()) == 1.0


def test_empty_mask_passthrough_and_node_api():
    clean, bg_est, _, raw_mask = _make_scene_with_curved_strap()
    node = TranslucentWatermarkInverseBlend()
    orig_t = torch.from_numpy(clean).unsqueeze(0)
    bg_t = torch.from_numpy(bg_est).unsqueeze(0)
    empty_m = torch.zeros((1, clean.shape[0], clean.shape[1]), dtype=torch.float32)
    out_img, out_mask = node.restore(orig_t, bg_t, empty_m)
    assert torch.equal(out_img, orig_t)
    assert float(out_mask.sum()) == 0.0

    # Also test batched call with non-empty mask and mismatched bg resolution
    small_bg = torch.nn.functional.interpolate(
        bg_t.permute(0, 3, 1, 2), size=(128, 128), mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)
    m_t = torch.from_numpy(raw_mask).unsqueeze(0)
    out_img2, out_mask2 = node.restore(orig_t, small_bg, m_t)
    assert out_img2.shape == orig_t.shape
    assert out_mask2.shape == m_t.shape
    print("Empty passthrough & ComfyUI node API OK")


def test_chroma_denoise_suppresses_420_blotches_preserving_luma():
    clean, bg_est, alpha_mask, raw_mask = _make_scene_with_curved_strap()
    wm_color = np.array([0.92, 0.08, 0.38], dtype=np.float32)
    opacity = 0.40
    a = alpha_mask[..., None] * opacity
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    # Simulate 4:2:0 chroma shift / compression spikes along the watermarked dark strap.
    obs_ycrcb = cv2.cvtColor(np.clip(observed, 0.0, 1.0), cv2.COLOR_RGB2YCrCb)
    small_cr = cv2.resize(obs_ycrcb[..., 1], (128, 128), interpolation=cv2.INTER_AREA)
    small_cb = cv2.resize(obs_ycrcb[..., 2], (128, 128), interpolation=cv2.INTER_AREA)
    obs_ycrcb[..., 1] = cv2.resize(small_cr, (256, 256), interpolation=cv2.INTER_LINEAR)
    obs_ycrcb[..., 2] = cv2.resize(small_cb, (256, 256), interpolation=cv2.INTER_LINEAR)
    # Inject synthetic cyan/magenta edge spikes inside the watermarked region on the strap.
    spike_zone = (raw_mask > 0.5) & (clean.mean(axis=-1) < 0.45)
    obs_ycrcb[spike_zone, 1] = np.clip(obs_ycrcb[spike_zone, 1] - 0.14, 0.0, 1.0)
    obs_ycrcb[spike_zone, 2] = np.clip(obs_ycrcb[spike_zone, 2] + 0.10, 0.0, 1.0)
    observed_420 = np.clip(cv2.cvtColor(obs_ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)

    r_off, _, _ = inverse_blend_single_image(observed_420, bg_est, raw_mask, chroma_denoise=0.0)
    r_on, _, _ = inverse_blend_single_image(observed_420, bg_est, raw_mask, chroma_denoise=1.0)

    y_off_yc = cv2.cvtColor(r_off, cv2.COLOR_RGB2YCrCb)
    y_on_yc = cv2.cvtColor(r_on, cv2.COLOR_RGB2YCrCb)
    clean_yc = cv2.cvtColor(clean, cv2.COLOR_RGB2YCrCb)
    luma_diff = float(np.max(np.abs(y_off_yc[..., 0] - y_on_yc[..., 0])))
    assert luma_diff < 0.01, f"Expected Y luminance preserved, got max diff {luma_diff:.4f}"

    chroma_off = float(np.mean(np.abs(y_off_yc[spike_zone, 1:] - clean_yc[spike_zone, 1:])))
    chroma_on = float(np.mean(np.abs(y_on_yc[spike_zone, 1:] - clean_yc[spike_zone, 1:])))
    err_off = float(np.mean(np.abs(r_off[spike_zone] - clean[spike_zone])))
    err_on = float(np.mean(np.abs(r_on[spike_zone] - clean[spike_zone])))
    print(
        f"4:2:0 blotch on dark strap: chroma_MAE {chroma_off:.4f}->{chroma_on:.4f}, "
        f"RGB_MAE {err_off:.4f}->{err_on:.4f} (max_Y_diff={luma_diff:.4f})"
    )
    assert chroma_on < chroma_off * 0.65, f"Expected chroma MAE drop ({chroma_off:.4f} vs {chroma_on:.4f})"
    assert err_on < err_off * 0.70, f"Expected RGB MAE drop ({err_off:.4f} vs {err_on:.4f})"

    outside = cv2.dilate(raw_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    assert np.array_equal(observed_420[outside], r_on[outside]), "Outside pixels must stay bit-exact"


def test_flat_region_blend_eliminates_nonlinear_halo_at_2x():
    h, w = 512, 512
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    sheet = np.stack([0.98 - 0.04 * (y_grid / h), 0.98 - 0.03 * (y_grid / h), 0.99 - 0.02 * (y_grid / h)], axis=-1)
    skin = np.stack([0.99 - 0.02 * (x_grid / w), 0.87 - 0.05 * (y_grid / h), 0.82 - 0.04 * (y_grid / h)], axis=-1)
    blend_x = np.clip((x_grid - 210.0) / 32.0, 0.0, 1.0)[..., None]
    clean = sheet * (1.0 - blend_x) + skin * blend_x
    bg_est = clean.copy()
    u8 = (clean * 255.0).astype(np.uint8)
    pts = np.array([[100, 280], [200, 220], [320, 250], [380, 330]], dtype=np.int32)
    cv2.polylines(u8, [pts], isClosed=False, color=(22, 18, 28), thickness=8, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (50, 310), cv2.FONT_HERSHEY_SIMPLEX, 3.3, 255, 22, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.4)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.92, 0.08, 0.38], dtype=np.float32)
    a = alpha_mask[..., None] * 0.36
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    # Simulate DAT2 nonlinear edge halo + JPEG-amplified flat-skin luminance noise
    grad_edge = np.abs(alpha_mask - cv2.GaussianBlur(alpha_mask, (0, 0), sigmaX=2.5))
    observed = np.clip(observed + 0.14 * grad_edge[..., None], 0.0, 1.0)
    rng = np.random.default_rng(7)
    luma_noise = rng.normal(0.0, 0.015, size=(h, w, 1)).astype(np.float32)
    flat_bias_zone = (raw_mask > 0.5) & (np.abs(clean - bg_est).max(axis=-1) < 0.05)
    observed[flat_bias_zone] = np.clip(observed[flat_bias_zone] + luma_noise[flat_bias_zone], 0.0, 1.0)

    r_no_flat, _, _ = inverse_blend_single_image(
        observed, bg_est, raw_mask, flat_blend=0.0, auto_scale_radii=True
    )
    r_flat, _, stats1 = inverse_blend_single_image(
        observed, bg_est, raw_mask, flat_blend=0.85, auto_scale_radii=True
    )
    assert stats1["res_scale"] == 1.0

    strap_mask = (raw_mask > 0.5) & (clean.mean(axis=-1) < 0.35)
    assert int(strap_mask.sum()) > 50, "Test setup bug: strap must overlap SAMPLE"
    rmse0 = float(np.sqrt(np.mean((r_no_flat[flat_bias_zone] - clean[flat_bias_zone]) ** 2)))
    rmse1 = float(np.sqrt(np.mean((r_flat[flat_bias_zone] - clean[flat_bias_zone]) ** 2)))
    strap_psnr = _psnr(clean, r_flat, strap_mask.astype(np.float32))
    print(f"Flat region RMSE: flat_blend=0 -> {rmse0:.4f}, flat_blend=0.85 -> {rmse1:.4f}, strap PSNR={strap_psnr:.2f} dB")
    assert rmse1 < rmse0 * 0.5, f"Expected >50% RMSE drop on flat region ({rmse0:.4f} vs {rmse1:.4f})"
    assert strap_psnr > 25.0 and float(r_flat[strap_mask].mean()) < 0.30


def test_line_safe_full_interior_mask():
    # Upscaled 1600x1600 test verifying res_scale > 1.0, full flat interior mask, and strict strap exclusion
    h, w = 1600, 1600
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    sheet = np.stack([0.98 - 0.04 * (y_grid / h), 0.98 - 0.03 * (y_grid / h), 0.99 - 0.02 * (y_grid / h)], axis=-1)
    skin = np.stack([0.99 - 0.02 * (x_grid / w), 0.87 - 0.05 * (y_grid / h), 0.82 - 0.04 * (y_grid / h)], axis=-1)
    blend_x = np.clip((x_grid - 640.0) / 80.0, 0.0, 1.0)[..., None]
    clean = sheet * (1.0 - blend_x) + skin * blend_x
    bg_est = clean.copy()
    u8 = (clean * 255.0).astype(np.uint8)
    pts = np.array([[420, 900], [650, 750], [920, 820], [1050, 1020]], dtype=np.int32)
    cv2.polylines(u8, [pts], isClosed=False, color=(20, 16, 24), thickness=12, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (180, 960), cv2.FONT_HERSHEY_SIMPLEX, 8.5, 255, 48, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=2.0)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.92, 0.08, 0.38], dtype=np.float32)
    a = alpha_mask[..., None] * 0.35
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, refine_mask, stats = inverse_blend_single_image(
        observed, bg_est, raw_mask, flat_blend=0.85, auto_scale_radii=True
    )
    assert stats["res_scale"] > 1.2, f"Expected res_scale > 1.2 at 1600px, got {stats}"

    flat_interior = (cv2.erode(raw_mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & (
        clean.mean(axis=-1) > 0.80
    )
    strap_center = (raw_mask > 0.5) & (clean.mean(axis=-1) < 0.20)
    cov_flat = float((refine_mask[flat_interior] > 0.5).mean())
    cov_strap = float((refine_mask[strap_center] > 0.5).mean())
    print(f"Line-safe mask: res_scale={stats['res_scale']}, flat_cov={cov_flat:.3f}, strap_center_cov={cov_strap:.4f}")
    assert cov_flat > 0.70, f"Expected >70% flat interior coverage, got {cov_flat:.3f}"
    assert cov_strap < 0.05, f"Expected strap centerline excluded (<0.05), got {cov_strap:.4f}"

    outside = cv2.dilate(raw_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    assert np.array_equal(observed[outside], restored[outside]), "Outside pixels must stay bit-exact"


def test_embossed_letter_rim_not_protected_while_strap_is_protected():
    h, w = 512, 512
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    hair = np.full((h, w, 3), np.array([0.95, 0.58, 0.72], np.float32), dtype=np.float32)
    skin = np.stack([0.99 - 0.02 * (x_grid / w), 0.87 - 0.05 * (y_grid / h), 0.82 - 0.04 * (y_grid / h)], axis=-1)
    blend_x = np.clip((x_grid - 160.0) / 24.0, 0.0, 1.0)[..., None]
    clean = hair * (1.0 - blend_x) + skin * blend_x
    bg_est = clean.copy()

    u8 = (clean * 255.0).astype(np.uint8)
    pts = np.array([[180, 280], [260, 220], [340, 250], [390, 330]], dtype=np.int32)
    cv2.polylines(u8, [pts], isClosed=False, color=(20, 16, 24), thickness=8, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (50, 310), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 255, 22, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.2)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.92, 0.08, 0.38], dtype=np.float32)
    a = alpha_mask[..., None] * 0.36
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    # Inject sharp 2px bright embossed rim right along letter borders (simulating DAT2 edge overshoot)
    gx_a = cv2.Sobel(alpha_mask, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(alpha_mask, cv2.CV_32F, 0, 1, ksize=3)
    grad_edge = np.hypot(gx_a, gy_a)
    observed = np.clip(observed + 0.07 * np.clip(grad_edge / 2.5, 0.0, 1.0)[..., None], 0.0, 1.0)

    restored, refine_mask, _ = inverse_blend_single_image(
        observed, bg_est, raw_mask, flat_blend=0.85, auto_scale_radii=True
    )

    letter_border = (grad_edge > 0.8) & (raw_mask > 0.2)
    strap_dil = cv2.dilate((clean.mean(axis=-1) < 0.35).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    border_non_strap = letter_border & (~strap_dil)
    strap_center = (raw_mask > 0.5) & (clean.mean(axis=-1) < 0.20)

    border_cov = float((refine_mask[border_non_strap] > 0.5).mean())
    strap_cov = float((refine_mask[strap_center] > 0.5).mean())
    print(f"Embossed rim test: border_non_strap_cov={border_cov:.3f}, strap_center_cov={strap_cov:.4f}")
    assert border_cov > 0.85, f"Expected embossed letter rim covered (>0.85), got {border_cov:.3f}"
    assert strap_cov < 0.05, f"Expected dark strap excluded (<0.05), got {strap_cov:.4f}"
    assert float(restored[strap_center].mean()) < 0.25

    outside = cv2.dilate(raw_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    assert np.array_equal(observed[outside], restored[outside]), "Outside pixels must stay bit-exact"


def test_multicolor_three_cluster_recovery():
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.stack(
        [0.97 - 0.04 * (x_grid / w), 0.92 - 0.05 * (y_grid / h), 0.90 - 0.04 * (x_grid / w)],
        axis=-1,
    )
    bg_est = clean.copy()

    # Add fine dark lines crossing all three watermark bands so line preservation is tested per cluster.
    u8 = (clean * 255.0).astype(np.uint8)
    for y_line in [70, 190, 310]:
        cv2.line(u8, (40, y_line - 18), (340, y_line + 18), (22, 18, 26), thickness=4, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    def _word_mask(text: str, org: tuple[int, int]):
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.putText(m, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 10, cv2.LINE_AA)
        a = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigmaX=0.7)
        return a, (a >= 0.35).astype(np.float32)

    a_pink, r_pink = _word_mask("SAMPLE", (65, 85))
    a_blue, r_blue = _word_mask("pixiv", (95, 205))
    a_yel, r_yel = _word_mask("COMIC", (75, 325))

    observed = clean.copy()
    pink_col = np.array([0.92, 0.12, 0.42], dtype=np.float32)
    observed = observed * (1.0 - a_pink[..., None] * 0.36) + pink_col[None, None, :] * (a_pink[..., None] * 0.36)

    blue_col = np.array([0.15, 0.85, 0.99], dtype=np.float32)
    observed = observed * (1.0 - a_blue[..., None] * 0.40) + blue_col[None, None, :] * (a_blue[..., None] * 0.40)

    yel_mult = np.array([0.99, 0.86, 0.35], dtype=np.float32)
    observed = observed * (1.0 - a_yel[..., None] * (1.0 - yel_mult[None, None, :]))

    raw_mask = np.maximum(r_pink, np.maximum(r_blue, r_yel))
    restored, _, stats = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.80)
    print(f"Multicolor 3-cluster stats={stats}")
    assert stats["mode"] == "inverse"
    assert stats["num_clusters"] == 3, f"Expected 3 color clusters, got {stats}"

    for name, rm in [("pink", r_pink), ("blue", r_blue), ("yellow", r_yel)]:
        psnr_in = _psnr(clean, observed, rm)
        psnr_out = _psnr(clean, restored, rm)
        lines = (rm > 0.5) & (clean.mean(axis=-1) < 0.25)
        assert int(lines.sum()) > 10
        print(f"  cluster {name}: PSNR {psnr_in:.2f} -> {psnr_out:.2f} dB, dark_line_mean={restored[lines].mean():.3f}")
        assert psnr_out > 32.0 and psnr_out > psnr_in + 10.0
        assert float(restored[lines].mean()) < 0.30

    outside = cv2.dilate(raw_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    assert np.array_equal(observed[outside], restored[outside]), "Outside pixels must stay bit-exact"


def test_white_outlined_double_layer_and_corner_copyright():
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    hair = np.full((h, w, 3), np.array([0.26, 0.24, 0.42], dtype=np.float32), dtype=np.float32)
    skin = np.stack([0.96 - 0.02 * (x_grid / w), 0.85 - 0.03 * (y_grid / h), 0.80 - 0.03 * (y_grid / h)], axis=-1)
    blend_x = np.clip((x_grid - 180.0) / 16.0, 0.0, 1.0)[..., None]
    clean = hair * (1.0 - blend_x) + skin * blend_x
    bg_est = clean.copy()

    # Draw thick pure-white outer stroke and inner pink fill across dark hair + skin.
    outer_u8 = np.zeros((h, w), dtype=np.uint8)
    inner_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(outer_u8, "NEKO", (55, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    cv2.putText(inner_u8, "NEKO", (55, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 10, cv2.LINE_AA)
    a_outer = cv2.GaussianBlur(outer_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    a_inner = cv2.GaussianBlur(inner_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.6)

    white_col = np.array([0.99, 0.99, 0.94], dtype=np.float32)
    pink_col = np.array([0.94, 0.22, 0.45], dtype=np.float32)
    # Use 58% semi-transparent white outline over dark hair (max(orig) ~ 0.68 < 0.78) + pink core.
    w_ring = np.clip(a_outer - 0.7 * a_inner, 0.0, 1.0)[..., None] * 0.58
    observed = clean * (1.0 - w_ring) + white_col[None, None, :] * w_ring
    observed = observed * (1.0 - a_inner[..., None] * 0.42) + pink_col[None, None, :] * (a_inner[..., None] * 0.42)

    # Draw a tiny bottom-right corner copyright tag (clear of edges) AND a bottom-border-clipped watermark sliver.
    tag_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(tag_u8, "COPYRIGHT", (305, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 255, 1, cv2.LINE_AA)
    observed[tag_u8 > 64] = np.array([0.85, 0.20, 0.35], dtype=np.float32)

    sliver_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(sliver_u8, (18, h - 7), (72, h - 1), 255, -1)
    s_alpha = (sliver_u8 >= 128).astype(np.float32)[..., None] * 0.40
    observed = observed * (1.0 - s_alpha) + pink_col[None, None, :] * s_alpha

    raw_mask = ((a_outer >= 0.30) | (tag_u8 >= 100) | (sliver_u8 >= 128)).astype(np.float32)
    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    print(f"White-outlined + corner copyright stats={stats}")
    assert stats["filtered_corner_tags"] == 1, f"Expected strictly 1 clear-margin corner tag filtered, got {stats}"
    assert stats["has_outline"] is True, f"Expected outline recovery triggered, got {stats}"

    # Verify tiny corner copyright tag is bit-exact untouched and excluded from edge_mask.
    corner_sl = (slice(362, h), slice(295, w))
    assert float(np.max(np.abs(restored[corner_sl] - observed[corner_sl]))) == 0.0, "Corner copyright must remain untouched"
    assert float(edge_mask[corner_sl].max()) == 0.0, "Corner copyright must not enter edge_refine_mask"

    # Verify border-clipped sliver IS cleaned rather than falsely treated as a corner copyright tag.
    sliver_zone = sliver_u8 >= 128
    assert float(np.mean(np.abs(restored[sliver_zone] - clean[sliver_zone]))) < 0.04, "Border-clipped watermark sliver must be cleaned"

    # Verify semi-transparent white outer ring over dark brown hair is erased & queued for Stage 2.
    hair_ring = (a_outer > 0.65) & (a_inner < 0.15) & (x_grid < 170)
    assert int(hair_ring.sum()) > 50, "Test setup bug: hair ring too small"
    mean_ring_diff = float(np.mean(np.abs(restored[hair_ring] - clean[hair_ring])))
    refine_cov = float((edge_mask[hair_ring] > 0.5).mean())
    print(f"  hair white outline MAE={mean_ring_diff:.4f}, edge_refine_cov={refine_cov:.3f}")
    assert mean_ring_diff < 0.08, f"White outline over dark hair not erased cleanly (MAE={mean_ring_diff:.4f})"
    assert refine_cov > 0.80, f"White outline not included in edge_refine_mask ({refine_cov:.3f})"


def test_torn_stocking_bright_hole_preserved_when_mat_is_wrong():
    h, w = 384, 384
    stocking = np.array([0.45, 0.33, 0.31], dtype=np.float32)
    skin_hole = np.array([0.97, 0.90, 0.84], dtype=np.float32)
    clean = np.full((h, w, 3), stocking, dtype=np.float32)

    # Big 56x56 bright skin hole inside torn brown stocking; MAT-512 completely fails to hallucinate it!
    hole_y0, hole_y1, hole_x0, hole_x1 = 152, 208, 164, 220
    clean[hole_y0:hole_y1, hole_x0:hole_x1] = skin_hole
    bg_wrong = np.full((h, w, 3), stocking, dtype=np.float32)

    # Composite white-outlined + translucent pink "NEKO" directly across both the skin hole & surrounding stocking.
    outer_u8 = np.zeros((h, w), dtype=np.uint8)
    inner_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(outer_u8, "NEKO", (45, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.7, 255, 18, cv2.LINE_AA)
    cv2.putText(inner_u8, "NEKO", (45, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.7, 255, 10, cv2.LINE_AA)
    a_outer = cv2.GaussianBlur(outer_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    a_inner = cv2.GaussianBlur(inner_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.6)

    white_col = np.array([0.99, 0.99, 0.95], dtype=np.float32)
    pink_col = np.array([0.94, 0.25, 0.45], dtype=np.float32)
    w_ring = np.clip(a_outer - 0.7 * a_inner, 0.0, 1.0)[..., None] * 0.65
    observed = clean * (1.0 - w_ring) + white_col[None, None, :] * w_ring
    observed = observed * (1.0 - a_inner[..., None] * 0.40) + pink_col[None, None, :] * (a_inner[..., None] * 0.40)

    raw_mask = (a_outer >= 0.30).astype(np.float32)
    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_wrong, raw_mask, flat_blend=0.85)
    print(f"Torn stocking base-lock stats={stats}")
    assert stats["has_outline"] is True

    # 1. Bright skin hole center under the watermark must match clean skin (NOT brown bg_wrong!).
    hole_core = np.zeros((h, w), dtype=bool)
    hole_core[hole_y0 + 6:hole_y1 - 6, hole_x0 + 6:hole_x1 - 6] = True
    hole_mae = float(np.mean(np.abs(restored[hole_core] - clean[hole_core])))
    hole_vs_bg = float(np.mean(np.abs(restored[hole_core] - bg_wrong[hole_core])))
    print(f"  skin_hole MAE vs true={hole_mae:.4f}, diff vs wrong_MAT={hole_vs_bg:.4f}")
    assert hole_mae < 0.045, f"Bright skin hole overwritten or shifted! MAE={hole_mae:.4f}"
    assert hole_vs_bg > 0.45, "Restored skin hole unexpectedly pulled toward wrong MAT!"

    # 2. White outline over dark brown stocking outside the hole must be erased.
    stocking_ring = (a_outer > 0.65) & (a_inner < 0.15)
    stocking_ring[hole_y0 - 6:hole_y1 + 6, hole_x0 - 6:hole_x1 + 6] = False
    ring_mae = float(np.mean(np.abs(restored[stocking_ring] - clean[stocking_ring])))
    print(f"  stocking white outline MAE={ring_mae:.4f}")
    assert ring_mae < 0.06, f"White outline over stocking not cleaned (MAE={ring_mae:.4f})"

    # 3. Structure-locked Stage 2 mask must lock dark stocking interior away from outline/rim.
    deep_stocking_core = (cv2.erode(raw_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (a_inner > 0.85)
    deep_stocking_core[hole_y0 - 8:hole_y1 + 8, hole_x0 - 8:hole_x1 + 8] = False
    if int(deep_stocking_core.sum()) > 10:
        deep_em = float(edge_mask[deep_stocking_core].mean())
        print(f"  dark stocking interior refine_cov={deep_em:.4f}")
        assert deep_em == 0.0, f"Dark stocking interior should be locked in Stage 2, got {deep_em}"


def test_soft_pelvic_crease_preserved_without_blur():
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.stack(
        [0.99 - 0.015 * (x_grid / w), 0.90 - 0.025 * (y_grid / h), 0.87 - 0.020 * (y_grid / h)],
        axis=-1,
    )
    # Soft 6px-wide airbrushed diagonal pelvic crease (low-to-mid gradient depth ~0.055)
    dist_line = np.abs((y_grid - 120.0) - 0.45 * (x_grid - 60.0)) / np.sqrt(1.0 + 0.45 ** 2)
    crease_prof = np.exp(-0.5 * (dist_line / 3.0) ** 2)[..., None]
    clean = np.clip(clean - crease_prof * np.array([0.04, 0.06, 0.05], dtype=np.float32), 0.0, 1.0)
    # MAT-like background fails to retain the soft crease or keeps only part of it
    bg_est = np.stack(
        [0.99 - 0.015 * (x_grid / w), 0.90 - 0.025 * (y_grid / h), 0.87 - 0.020 * (y_grid / h)],
        axis=-1,
    )

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (35, 225), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    wm_color = np.array([0.92, 0.12, 0.42], dtype=np.float32)
    a = alpha_mask[..., None] * 0.36
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, refine_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    crease_core = (dist_line < 2.5) & (cv2.erode(raw_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    assert int(crease_core.sum()) > 50, "Test setup bug: crease must cross SAMPLE core"
    crease_mae = float(np.mean(np.abs(restored[crease_core] - clean[crease_core])))
    crease_ref_cov = float((refine_mask[crease_core] > 0.4).mean())
    print(f"Soft crease preservation: MAE={crease_mae:.4f}, refine_cov={crease_ref_cov:.4f}")
    assert crease_mae < 0.010, f"Soft crease was washed out or blurred! MAE={crease_mae:.4f}"
    assert crease_ref_cov < 0.15, f"Soft crease centerline should be excluded from Stage 2 redraw ({crease_ref_cov:.3f})"


def test_directional_outline_preserves_vertical_pleats_and_no_false_trigger():
    # 1) Non-outlined 3-color watermark must NOT falsely trigger has_outline
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean_nc = np.stack([0.95 - 0.04 * (x_grid / w), 0.90 - 0.05 * (y_grid / h), 0.88 - 0.04 * (x_grid / h)], axis=-1)
    m_mul = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(m_mul, "COMIC", (70, 210), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 16, cv2.LINE_AA)
    a_mul = cv2.GaussianBlur(m_mul.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    obs_nc = clean_nc * (1.0 - a_mul[..., None] * (1.0 - np.array([0.98, 0.85, 0.35], np.float32)[None, None, :]))
    _, _, st_nc = inverse_blend_single_image(obs_nc, clean_nc, (a_mul >= 0.35).astype(np.float32), flat_blend=0.85)
    assert st_nc["has_outline"] is False, f"Pure multiply must not trigger outline repair: {st_nc}"

    # 2) Vertical purple tulle pleats crossed horizontally by white-outlined WORKs
    pleat_wave = 0.5 + 0.5 * np.cos(2.0 * np.pi * x_grid / 18.0)
    clean_p = np.stack(
        [0.42 + 0.20 * pleat_wave, 0.25 + 0.14 * pleat_wave, 0.45 + 0.20 * pleat_wave],
        axis=-1,
    ).astype(np.float32)
    # Draw crisp vertical dark fold lines
    u8 = (clean_p * 255.0).astype(np.uint8)
    for px in range(18, w, 18):
        cv2.line(u8, (px, 0), (px, h - 1), (55, 28, 64), thickness=2, lineType=cv2.LINE_AA)
    clean_p = u8.astype(np.float32) / 255.0
    bg_smooth = np.full_like(clean_p, np.array([0.52, 0.32, 0.55], dtype=np.float32))

    outer_u8 = np.zeros((h, w), dtype=np.uint8)
    inner_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(outer_u8, "WORK", (35, 205), cv2.FONT_HERSHEY_SIMPLEX, 2.8, 255, 18, cv2.LINE_AA)
    cv2.putText(inner_u8, "WORK", (35, 205), cv2.FONT_HERSHEY_SIMPLEX, 2.8, 255, 10, cv2.LINE_AA)
    a_out = cv2.GaussianBlur(outer_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    a_in = cv2.GaussianBlur(inner_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.6)

    white_col = np.array([0.99, 0.99, 0.97], dtype=np.float32)
    pink_col = np.array([0.94, 0.24, 0.46], dtype=np.float32)
    w_ring = np.clip(a_out - 0.7 * a_in, 0.0, 1.0)[..., None] * 0.65
    obs_p = clean_p * (1.0 - w_ring) + white_col[None, None, :] * w_ring
    obs_p = obs_p * (1.0 - a_in[..., None] * 0.42) + pink_col[None, None, :] * (a_in[..., None] * 0.42)

    restored_p, _, st_p = inverse_blend_single_image(obs_p, bg_smooth, (a_out >= 0.30).astype(np.float32), flat_blend=0.85)
    assert st_p["has_outline"] is True
    ring_zone = (a_out > 0.65) & (a_in < 0.15)
    ring_mae = float(np.mean(np.abs(restored_p[ring_zone] - clean_p[ring_zone])))
    print(f"Directional outline on vertical tulle pleats: MAE={ring_mae:.4f}")
    assert ring_mae < 0.065, f"Directional outline failed to continue vertical pleats cleanly (MAE={ring_mae:.4f})"


def test_same_color_stroke_completion_and_yellow_detint():
    h, w = 384, 384
    skin = np.array([0.99, 0.91, 0.87], dtype=np.float32)
    clean = np.full((h, w, 3), skin, dtype=np.float32)
    # Add an unmasked pink bikini string nearby to verify zero false absorption
    u8 = (clean * 255.0).astype(np.uint8)
    cv2.line(u8, (30, 265), (350, 240), (235, 130, 145), thickness=4, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    def _word_a(txt, org):
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.putText(m, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 16, cv2.LINE_AA)
        a = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
        return a

    a_c = _word_a("C", (110, 210))
    a_omic = _word_a("OMIC", (155, 210))
    a_all = np.maximum(a_c, a_omic)
    yel_col = np.array([0.99, 0.82, 0.25], dtype=np.float32)
    observed = clean * (1.0 - a_all[..., None] * 0.45) + yel_col[None, None, :] * (a_all[..., None] * 0.45)

    # Background estimate is clean ONLY where raw_mask==1 (OMIC), and still yellow under missed 'C'!
    bg_est = clean.copy()
    bg_est[a_c > 0.1] = observed[a_c > 0.1]
    raw_mask = (a_omic >= 0.35).astype(np.float32)

    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    print(f"Same-color completion + detint stats={stats}")
    assert stats["completed_pixels"] > 50, f"Expected missed yellow 'C' absorbed, got {stats}"

    c_zone = a_c > 0.60
    c_mae = float(np.mean(np.abs(restored[c_zone] - clean[c_zone])))
    c_ref_cov = float((edge_mask[c_zone] > 0.5).mean())
    strap_zone = (clean[..., 0] - clean[..., 1]) > 0.25
    strap_mae = float(np.mean(np.abs(restored[strap_zone] - clean[strap_zone])))
    print(f"  missed 'C' MAE={c_mae:.4f}, refine_cov={c_ref_cov:.3f}, strap_MAE={strap_mae:.5f}")
    assert c_mae < 0.025, f"Missed yellow 'C' not cleanly restored (MAE={c_mae:.4f})"
    assert c_ref_cov > 0.50, f"Absorbed stroke should be queued in refine mask ({c_ref_cov:.3f})"
    assert strap_mae < 0.005, f"Pink bikini string falsely altered (MAE={strap_mae:.5f})"


def test_inverse_blend_amplified_noise_and_impulse_speckles_suppressed():
    h, w = 384, 384
    y_g, x_g = np.mgrid[0:h, 0:w].astype(np.float32)
    dark_st = np.stack([0.38 - 0.03 * (x_g / w), 0.28 - 0.02 * (y_g / h), 0.27 - 0.02 * (x_g / w)], axis=-1)
    skin = np.stack([0.97 - 0.03 * (x_g / w), 0.87 - 0.04 * (y_g / h), 0.83 - 0.03 * (y_g / h)], axis=-1)
    bx = np.clip((x_g - 190.0) / 14.0, 0.0, 1.0)[..., None]
    clean = dark_st * (1.0 - bx) + skin * bx
    bg_est = clean.copy()

    u8 = (clean * 255).astype(np.uint8)
    cv2.line(u8, (30, 160), (350, 220), (18, 14, 22), thickness=3, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    m_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(m_u8, "SAMPLE", (35, 215), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    a_m = cv2.GaussianBlur(m_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_m = (a_m >= 0.35).astype(np.float32)
    wm_c = np.array([0.94, 0.18, 0.44], dtype=np.float32)
    obs = clean * (1.0 - a_m[..., None] * 0.52) + wm_c[None, None, :] * (a_m[..., None] * 0.52)

    rng = np.random.default_rng(42)
    obs = np.clip(obs + rng.normal(0.0, 0.008, size=obs.shape).astype(np.float32), 0.0, 1.0)
    ys_m, xs_m = np.where((raw_m > 0.5) & (clean.mean(axis=-1) > 0.25))
    sel = rng.choice(len(ys_m), size=20, replace=False)
    for idx in sel:
        obs[ys_m[idx], xs_m[idx]] = np.clip(obs[ys_m[idx], xs_m[idx]] + 0.14, 0.0, 1.0)

    r_no_den, _, _ = inverse_blend_single_image(obs, bg_est, raw_m, flat_blend=0.0)
    r_den, _, _ = inverse_blend_single_image(obs, bg_est, raw_m, flat_blend=0.85)

    dark_flat = (raw_m > 0.5) & (x_g < 170) & (clean.mean(axis=-1) > 0.22)
    line_px = (raw_m > 0.5) & (clean.mean(axis=-1) < 0.18)
    yc0 = cv2.cvtColor(r_no_den, cv2.COLOR_RGB2YCrCb)[..., 0]
    yc1 = cv2.cvtColor(r_den, cv2.COLOR_RGB2YCrCb)[..., 0]
    hp0 = float(np.abs(yc0 - cv2.GaussianBlur(yc0, (0, 0), 0.9))[dark_flat].mean())
    hp1 = float(np.abs(yc1 - cv2.GaussianBlur(yc1, (0, 0), 0.9))[dark_flat].mean())
    rmse0 = float(np.sqrt(np.mean((r_no_den[dark_flat] - clean[dark_flat]) ** 2)))
    rmse1 = float(np.sqrt(np.mean((r_den[dark_flat] - clean[dark_flat]) ** 2)))
    line_mae = float(np.mean(np.abs(r_den[line_px] - clean[line_px])))
    print(
        f"Amplified grain & speckles: hp_Y {hp0:.5f}->{hp1:.5f}, RMSE {rmse0:.5f}->{rmse1:.5f}, "
        f"line_mean={r_den[line_px].mean():.4f} line_MAE={line_mae:.4f}"
    )
    assert hp1 < hp0 * 0.60, f"Expected >40% hp_Y drop ({hp0:.5f} vs {hp1:.5f})"
    assert rmse1 < rmse0 * 0.55, f"Expected >45% RMSE drop ({rmse0:.5f} vs {rmse1:.5f})"
    assert float(r_den[line_px].mean()) < 0.15 and line_mae < 0.03, f"3px dark line blurred! {line_mae:.4f}"


def test_white_outline_crossing_torn_stocking_no_dark_mud_or_cyan_arch():
    h, w = 384, 384
    stocking = np.array([0.45, 0.33, 0.31], dtype=np.float32)
    skin_hole = np.array([0.97, 0.90, 0.84], dtype=np.float32)
    clean = np.full((h, w, 3), stocking, dtype=np.float32)

    hole_y0, hole_y1, hole_x0, hole_x1 = 152, 208, 174, 224
    clean[hole_y0:hole_y1, hole_x0:hole_x1] = skin_hole

    # Wrong medium-tan MAT prediction on hole lip just left of torn skin hole
    bg_wrong = np.full((h, w, 3), stocking, dtype=np.float32)
    lip_band = (slice(hole_y0 + 8, hole_y1 - 8), slice(hole_x0 - 8, hole_x0 - 2))
    bg_wrong[lip_band] = np.array([0.64, 0.53, 0.50], dtype=np.float32)

    outer_u8 = np.zeros((h, w), dtype=np.uint8)
    inner_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(outer_u8, "NEKO", (45, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.7, 255, 18, cv2.LINE_AA)
    cv2.putText(inner_u8, "NEKO", (45, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.7, 255, 10, cv2.LINE_AA)
    a_outer = cv2.GaussianBlur(outer_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    a_inner = cv2.GaussianBlur(inner_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.6)

    white_col = np.array([0.99, 0.99, 0.95], dtype=np.float32)
    pink_col = np.array([0.94, 0.25, 0.45], dtype=np.float32)
    w_ring = np.clip(a_outer - 0.7 * a_inner, 0.0, 1.0)[..., None] * 0.65
    observed = clean * (1.0 - w_ring) + white_col[None, None, :] * w_ring
    observed = observed * (1.0 - a_inner[..., None] * 0.40) + pink_col[None, None, :] * (a_inner[..., None] * 0.40)

    # Inject a mixed lip-edge transition just left of the hole (orig ~ [0.58, 0.40, 0.38])
    observed[lip_band] = np.where(
        a_outer[lip_band][..., None] > 0.3, np.array([0.58, 0.40, 0.38], dtype=np.float32), observed[lip_band]
    )

    raw_mask = (a_outer >= 0.30).astype(np.float32)
    restored, edge_mask, stats = inverse_blend_single_image(observed, bg_wrong, raw_mask, flat_blend=0.85)
    assert stats["has_outline"] is True

    lip_y = cv2.cvtColor(restored[lip_band], cv2.COLOR_RGB2YCrCb)[..., 0]
    lip_dark_mud = int((lip_y < 0.22).sum())

    arch_sl = (slice(hole_y0, hole_y0 + 18), slice(hole_x0 + 4, hole_x1 - 4))
    arch_y = cv2.cvtColor(restored[arch_sl], cv2.COLOR_RGB2YCrCb)[..., 0]
    arch_hi = arch_y > 0.65
    arch_rg_min = float((restored[arch_sl][arch_hi, 0] - restored[arch_sl][arch_hi, 1]).min())

    hole_core = np.zeros((h, w), dtype=bool)
    hole_core[hole_y0 + 6:hole_y1 - 6, hole_x0 + 6:hole_x1 - 6] = True
    hole_mae = float(np.mean(np.abs(restored[hole_core] - clean[hole_core])))

    deep_stocking = (cv2.erode(raw_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (a_inner > 0.85)
    deep_stocking[hole_y0 - 8:hole_y1 + 8, hole_x0 - 8:hole_x1 + 8] = False
    deep_em = float(edge_mask[deep_stocking].mean()) if int(deep_stocking.sum()) > 10 else 0.0

    print(
        f"Torn stocking underflow guard: lip_dark_mud={lip_dark_mud}, arch_rg_min={arch_rg_min:+.4f}, "
        f"hole_mae={hole_mae:.4f}, deep_em={deep_em:.4f}, model={stats['fit_model']}"
    )
    assert lip_dark_mud == 0, f"Fake dark mud formed on stocking lip! count={lip_dark_mud}"
    assert arch_rg_min >= 0.01, f"Cyan/green underflow formed on hole arch! min(R-G)={arch_rg_min:+.4f}"
    assert hole_mae < 0.045, f"Hole interior altered! MAE={hole_mae:.4f}"
    assert deep_em == 0.0, f"Dark stocking interior should stay locked in Stage 2, got {deep_em}"


def test_white_frill_delicate_lineart_preserved():
    h, w = 384, 384
    clean = np.full((h, w, 3), 0.96, dtype=np.float32)

    # Draw delicate 2-3px light-gray curved ruffle fold lines (RGB ~ 0.84-0.86, hp ~ 0.05-0.08)
    u8 = (clean * 255.0).astype(np.uint8)
    pts1 = np.array([[50, 120], [115, 165], [190, 175], [270, 155], [340, 195]], dtype=np.int32)
    pts2 = np.array([[55, 195], [135, 235], [215, 225], [295, 200], [345, 245]], dtype=np.int32)
    cv2.polylines(u8, [pts1], False, (214, 214, 218), thickness=2, lineType=cv2.LINE_AA)
    cv2.polylines(u8, [pts2], False, (216, 216, 220), thickness=3, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    # MAT-like background washes out delicate frill strokes into smooth white
    bg_est = np.full((h, w, 3), 0.955, dtype=np.float32)

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (30, 225), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.96, 0.25, 0.50], dtype=np.float32)
    a = alpha_mask[..., None] * 0.42
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, edge_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    raw_er = cv2.erode((raw_mask > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    frill_px = raw_er & (clean.mean(axis=-1) < 0.90)
    assert int(frill_px.sum()) > 30, "Test setup bug: frill strokes must intersect watermark"

    frill_mae = float(np.mean(np.abs(restored[frill_px] - clean[frill_px])))
    orig_contrast = float(0.96 - clean[frill_px].mean())
    rest_contrast = float(0.96 - restored[frill_px].mean())
    retention = rest_contrast / max(orig_contrast, 1e-5)
    frill_em_mean = float(edge_mask[frill_px].mean())

    print(
        f"White frill delicate lines: MAE={frill_mae:.4f}, retention={retention:.3f}, "
        f"edge_mask_mean={frill_em_mean:.4f}"
    )
    assert frill_mae < 0.015, f"White frill lines erased or distorted! MAE={frill_mae:.4f}"
    assert retention >= 0.75, f"White frill line contrast washed out ({retention:.3f})"
    assert frill_em_mean < 0.08, f"Stage 2 refine mask exposed delicate frill lines ({frill_em_mean:.4f})"


def test_soft_groin_crease_edge_mask_locked():
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.stack(
        [0.99 - 0.012 * (x_grid / w), 0.90 - 0.020 * (y_grid / h), 0.86 - 0.018 * (y_grid / h)],
        axis=-1,
    )
    # Soft 8-10px anatomical valley crease (valley depth ~0.030)
    dist_line = np.abs((y_grid - 115.0) - 0.45 * (x_grid - 55.0)) / np.sqrt(1.0 + 0.45 ** 2)
    crease_prof = np.exp(-0.5 * (dist_line / 3.8) ** 2)[..., None]
    clean = np.clip(clean - crease_prof * np.array([0.025, 0.034, 0.030], dtype=np.float32), 0.0, 1.0)
    bg_est = np.stack(
        [0.99 - 0.012 * (x_grid / w), 0.90 - 0.020 * (y_grid / h), 0.86 - 0.018 * (y_grid / h)],
        axis=-1,
    )

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (35, 225), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    wm_color = np.array([0.92, 0.14, 0.44], dtype=np.float32)
    a = alpha_mask[..., None] * 0.38
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, refine_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    raw_u8 = (raw_mask > 0.5).astype(np.uint8)
    letter_rim_approx = (cv2.dilate(raw_u8, np.ones((5, 5), np.uint8)) > 0) & (
        cv2.erode(raw_u8, np.ones((5, 5), np.uint8)) == 0
    )
    crease_core = (dist_line < 2.8) & (raw_mask > 0.5)
    crease_rim_cross = (dist_line < 2.8) & letter_rim_approx
    assert int(crease_rim_cross.sum()) > 20, "Test setup bug: letter_rim must intersect soft crease"

    crease_mae = float(np.mean(np.abs(restored[crease_core] - clean[crease_core])))
    rim_em_mean = float(refine_mask[crease_rim_cross].mean())
    rim_em_max = float(refine_mask[crease_rim_cross].max())
    print(f"Soft crease Stage 2 lock: MAE={crease_mae:.4f}, rim_cross_mean={rim_em_mean:.4f}, max={rim_em_max:.4f}")
    assert crease_mae < 0.010, f"Soft crease Stage 1 MAE too high: {crease_mae:.4f}"
    assert rim_em_mean < 0.03, f"letter_rim bled onto soft crease! mean={rim_em_mean:.4f}"
    assert rim_em_max < 0.15, f"letter_rim peak exceeded lock on soft crease! max={rim_em_max:.4f}"


def test_dark_stocking_argyle_stitch_and_missed_stroke_completion():
    # Part A: Thin gray zigzag argyle stitch lines over dark stocking preserved across covered watermark
    h, w = 384, 384
    stocking = np.array([0.21, 0.19, 0.22], dtype=np.float32)
    clean_a = np.full((h, w, 3), stocking, dtype=np.float32)
    u8_a = (clean_a * 255.0).astype(np.uint8)
    zig_pts = np.array(
        [[140, 60], [175, 110], [140, 160], [175, 210], [140, 260], [175, 310]],
        dtype=np.int32,
    )
    cv2.polylines(u8_a, [zig_pts], False, (76, 71, 79), thickness=2, lineType=cv2.LINE_AA)
    clean_a = u8_a.astype(np.float32) / 255.0
    bg_a = np.full((h, w, 3), stocking, dtype=np.float32)

    m_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(m_u8, "sample", (40, 215), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 18, cv2.LINE_AA)
    a_m = cv2.GaussianBlur(m_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_m = (a_m >= 0.35).astype(np.float32)
    obs_a = clean_a * np.array([0.85, 0.72, 0.74], dtype=np.float32)[None, None, :] * a_m[..., None] + clean_a * (
        1.0 - a_m[..., None]
    ) + np.array([0.08, 0.01, 0.015], dtype=np.float32)[None, None, :] * a_m[..., None]

    rest_a, em_a, _ = inverse_blend_single_image(obs_a, bg_a, raw_m, flat_blend=0.85)
    stitch_px = (raw_m > 0.5) & (clean_a[..., 0] > 0.25)
    assert int(stitch_px.sum()) > 30, "Test setup bug: stitches must cross sample"
    orig_c = float(clean_a[stitch_px].mean() - stocking.mean())
    rest_c = float(rest_a[stitch_px].mean() - stocking.mean())
    stitch_ret = rest_c / max(orig_c, 1e-5)
    stitch_em = float(em_a[stitch_px].mean())
    print(f"Dark stocking argyle stitches: retention={stitch_ret:.3f}, edge_mask={stitch_em:.4f}")
    assert stitch_ret >= 0.70, f"Argyle stitch lines blurred/erased! retention={stitch_ret:.3f}"
    assert stitch_em < 0.15, f"Stage 2 refine mask exposed argyle stitch lines ({stitch_em:.4f})"

    # Part B: Adjacent missed dark-red translucent glyph on dark stocking auto-absorbed via dark_scale
    clean_b = np.full((h, w, 3), stocking, dtype=np.float32)
    seed_u8 = np.zeros((h, w), dtype=np.uint8)
    miss_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(seed_u8, "sa", (70, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 16, cv2.LINE_AA)
    cv2.putText(miss_u8, "i", (162, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 16, cv2.LINE_AA)
    a_full = np.clip(
        cv2.GaussianBlur((np.maximum(seed_u8, miss_u8)).astype(np.float32) / 255.0, (0, 0), 0.7), 0.0, 1.0
    )
    a_vec = np.array([0.88, 0.72, 0.72], dtype=np.float32)
    b_vec = np.array([0.055, 0.005, 0.005], dtype=np.float32)
    obs_b = clean_b * (1.0 - a_full[..., None]) + (clean_b * a_vec[None, None, :] + b_vec[None, None, :]) * a_full[..., None]

    # Seed mask covers "sa" only; "m" sits adjacent (<14px gap) and unmasked
    seed_mask = (cv2.GaussianBlur(seed_u8.astype(np.float32) / 255.0, (0, 0), 0.7) >= 0.35).astype(np.float32)
    rest_b, _, stats_b = inverse_blend_single_image(obs_b, clean_b, seed_mask, flat_blend=0.85)
    miss_core = (miss_u8 > 200) & (seed_u8 == 0)
    clean_out = (cv2.dilate(np.maximum(seed_u8, miss_u8), np.ones((25, 25), np.uint8)) == 0)
    mae_before = float(np.mean(np.abs(obs_b[miss_core] - clean_b[miss_core])))
    mae_after = float(np.mean(np.abs(rest_b[miss_core] - clean_b[miss_core])))
    out_mae = float(np.mean(np.abs(rest_b[clean_out] - clean_b[clean_out])))
    print(
        f"Dark stocking missed glyph completion: completed_px={stats_b['completed_pixels']}, "
        f"MAE {mae_before:.4f}->{mae_after:.4f}, outside_MAE={out_mae:.5f}"
    )
    assert stats_b["completed_pixels"] > 0, "Expected dark-substrate completion to absorb missed 'm'"
    assert mae_after <= mae_before * 0.50, f"Missed glyph on dark stocking not removed ({mae_before:.4f}->{mae_after:.4f})"
    assert out_mae < 0.005, f"Clean dark stocking damaged! MAE={out_mae:.5f}"


def test_thin_1px_panty_strap_and_groin_line_survive_luma_denoise():
    h, w = 384, 384
    skin = np.array([0.97, 0.91, 0.88], dtype=np.float32)
    clean = np.full((h, w, 3), skin, dtype=np.float32)

    # Draw continuous 1.5-2px pale-gray/brown thin strap & groin line (contrast ~ 0.065-0.085)
    u8 = (clean * 255.0).astype(np.uint8)
    pts_strap = np.array([[45, 225], [140, 195], [240, 180], [345, 195]], dtype=np.int32)
    pts_groin = np.array([[85, 115], [185, 165], [275, 235]], dtype=np.int32)
    cv2.polylines(u8, [pts_strap], False, (226, 208, 204), thickness=2, lineType=cv2.LINE_AA)
    cv2.polylines(u8, [pts_groin], False, (224, 204, 198), thickness=2, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0
    bg_est = np.full((h, w, 3), skin, dtype=np.float32)

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (30, 225), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.96, 0.25, 0.50], dtype=np.float32)
    a = alpha_mask[..., None] * 0.36
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a
    # Inject gentle realistic JPEG-like noise (sigma = 0.0025) so bilateral denoise DOES trigger
    rng = np.random.default_rng(123)
    observed = np.clip(observed + rng.normal(0.0, 0.0025, size=observed.shape).astype(np.float32), 0.0, 1.0)

    restored, edge_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    raw_er = cv2.erode((raw_mask > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    line_px = raw_er & ((skin.mean() - clean.mean(axis=-1)) > 0.045)
    assert int(line_px.sum()) > 40, "Test setup bug: thin lines must cross watermark core"

    orig_depth = skin.mean() - clean[line_px].mean(axis=-1)
    rest_depth = skin.mean() - restored[line_px].mean(axis=-1)
    ret_mean = float(rest_depth.mean() / max(float(orig_depth.mean()), 1e-5))
    ret_p10 = float(np.percentile(rest_depth, 10) / max(float(np.percentile(orig_depth, 10)), 1e-5))
    line_mae = float(np.mean(np.abs(restored[line_px] - clean[line_px])))
    line_em = float(edge_mask[line_px].mean())
    print(
        f"Thin 1.5px strap/groin survival: retention={ret_mean:.3f}, p10_ret={ret_p10:.3f}, "
        f"MAE={line_mae:.4f}, edge_mask={line_em:.4f}"
    )
    assert ret_mean >= 0.80, f"Thin strap/groin line melted by denoise! retention={ret_mean:.3f}"
    assert ret_p10 >= 0.65, f"Thin line broken into dotted segments! p10_ret={ret_p10:.3f}"
    assert line_mae < 0.014, f"Thin line MAE too high: {line_mae:.4f}"
    assert line_em < 0.08, f"Thin line exposed in Stage 2 mask: {line_em:.4f}"


def test_dark_garter_strap_does_not_bloat_soft_crease_around_flat_skin():
    h, w = 384, 384
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.stack(
        [0.99 - 0.010 * (x_grid / w), 0.90 - 0.018 * (y_grid / h), 0.86 - 0.015 * (y_grid / h)],
        axis=-1,
    )
    bg_skin = clean.copy()

    # Soft diagonal anatomical pelvic crease intersecting a taut oblique black garter strap
    dist_crease = np.abs((y_grid - 110.0) - 0.42 * (x_grid - 50.0)) / np.sqrt(1.0 + 0.42 ** 2)
    crease_prof = np.exp(-0.5 * (dist_crease / 3.5) ** 2)[..., None]
    clean = np.clip(clean - crease_prof * np.array([0.028, 0.036, 0.032], dtype=np.float32), 0.0, 1.0)

    u8 = (clean * 255.0).astype(np.uint8)
    cv2.line(u8, (150, 40), (110, 340), (20, 18, 22), thickness=4, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0

    # MAT keeps black strap & skin gradient cleanly (only misses the soft crease)
    u8_bg = (bg_skin * 255.0).astype(np.uint8)
    cv2.line(u8_bg, (150, 40), (110, 340), (20, 18, 22), thickness=4, lineType=cv2.LINE_AA)
    bg_est = u8_bg.astype(np.float32) / 255.0

    # Translucent pink 'M' / 'SAMPLE' crossing both taut black strap & pelvic crease
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 20, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    wm_color = np.array([0.92, 0.14, 0.44], dtype=np.float32)
    a = alpha_mask[..., None] * 0.38
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    _, edge_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)

    strap_core = (raw_mask > 0.5) & (clean.mean(axis=-1) < 0.20)
    strap_dil5 = cv2.dilate((clean.mean(axis=-1) < 0.35).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    strap_dil18 = cv2.dilate((clean.mean(axis=-1) < 0.35).astype(np.uint8), np.ones((37, 37), np.uint8)) > 0
    crease_core = (dist_crease < 2.2) & (raw_mask > 0.5) & (~strap_dil5)
    flat_near_strap = (raw_mask > 0.5) & strap_dil18 & (~strap_dil5) & (dist_crease > 10.0)

    assert int(strap_core.sum()) > 20 and int(crease_core.sum()) > 20 and int(flat_near_strap.sum()) > 50
    strap_em = float(edge_mask[strap_core].mean())
    crease_em = float(edge_mask[crease_core].mean())
    flat_near_cov = float((edge_mask[flat_near_strap] > 0.50).mean())
    print(
        f"Strap & crease separation: strap_em={strap_em:.4f}, crease_em={crease_em:.4f}, "
        f"flat_near_strap_cov={flat_near_cov:.3f}"
    )
    assert strap_em < 0.05, f"Black garter strap should stay locked! strap_em={strap_em:.4f}"
    assert crease_em < 0.05, f"Soft pelvic crease should stay locked! crease_em={crease_em:.4f}"
    assert flat_near_cov > 0.50, f"Flat skin near garter strap bloated by soft_crease_protect ({flat_near_cov:.3f})"


def test_pink_watermark_over_gray_cloth_no_green_cast():
    h, w = 384, 384
    skin = np.array([0.98, 0.89, 0.85], dtype=np.float32)
    dark_accent = np.array([0.18, 0.16, 0.20], dtype=np.float32)
    gray_cloth = np.array([0.46, 0.45, 0.48], dtype=np.float32)
    clean = np.full((h, w, 3), skin, dtype=np.float32)
    # Include a dark hair/stocking border inside "SA" so affine fitting recovers exact alpha model (cannot use multiply)
    clean[155:230, 35:130] = dark_accent
    cloth_mask = np.zeros((h, w), dtype=bool)
    cloth_mask[150:230, 145:235] = True
    clean[cloth_mask] = gray_cloth
    bg_est = clean.copy()

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (35, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    # Translucent pink alpha watermark + red underflow on gray cloth (would flip green R-G < -0.04 without guard)
    wm_color = np.array([0.96, 0.16, 0.42], dtype=np.float32)
    a = alpha_mask[..., None] * 0.42
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a
    observed[..., 0] = np.clip(observed[..., 0] - np.where(cloth_mask, alpha_mask * 0.045, 0.0), 0.0, 1.0)

    restored, _, stats = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    assert stats["has_outline"] is False, "Should test non-outlined pink watermark!"
    assert stats["fit_model"] == "alpha", f"Expected alpha model with dark anchor, got {stats['fit_model']}"
    cloth_core = np.zeros((h, w), dtype=bool)
    cloth_core[165:215, 160:220] = True
    cloth_wm = cloth_core & (raw_mask > 0.5)
    assert int(cloth_wm.sum()) > 100
    rg_min_mean = float((restored[cloth_wm, 0] - restored[cloth_wm, 1]).mean())
    y_rest = cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)[..., 0]
    y_clean = cv2.cvtColor(clean, cv2.COLOR_RGB2YCrCb)[..., 0]
    y_mae = float(np.mean(np.abs(y_rest[cloth_wm] - y_clean[cloth_wm])))
    print(f"Gray cloth pink-over-sub guard: mean(R-G)={rg_min_mean:+.4f}, Y_MAE={y_mae:.4f}")
    assert rg_min_mean >= -0.015, f"Green cast appeared on neutral cloth! R-G={rg_min_mean:+.4f}"
    assert y_mae < 0.03, f"Luminance distorted while fixing green cast: {y_mae:.4f}"


def test_pure_white_background_locked_from_stage2_phantom_lines():
    h, w = 384, 384
    y_g, x_g = np.mgrid[0:h, 0:w].astype(np.float32)
    skin = np.array([0.97, 0.89, 0.85], dtype=np.float32)
    white_bg = np.array([0.996, 0.996, 0.996], dtype=np.float32)
    clean = np.where((x_g < 190)[..., None], skin[None, None, :], white_bg[None, None, :])
    bg_est = clean.copy()

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    wm_color = np.array([0.96, 0.22, 0.46], dtype=np.float32)
    a = alpha_mask[..., None] * 0.36
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, edge_mask, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    white_wm = (raw_mask > 0.5) & (x_g >= 205)
    skin_wm = (raw_mask > 0.5) & (x_g <= 170)
    assert int(white_wm.sum()) > 100 and int(skin_wm.sum()) > 100
    white_mae = float(np.mean(np.abs(restored[white_wm] - clean[white_wm])))
    white_em = float(edge_mask[white_wm].mean())
    skin_cov = float((edge_mask[skin_wm] > 0.45).mean())
    print(f"Pure white bg lock: white_MAE={white_mae:.4f}, white_em={white_em:.4f}, skin_cov={skin_cov:.3f}")
    assert white_mae < 0.01, f"Pure white bg not cleanly restored: {white_mae:.4f}"
    assert white_em < 0.05, f"Pure white clean bg should be locked from Stage 2 phantom lines! ({white_em:.4f})"
    assert skin_cov > 0.50, f"Pale skin interior unexpectedly locked ({skin_cov:.3f})"


def test_broad_belly_sample_stroke_no_gray_ghost():
    h, w = 384, 384
    y_g, x_g = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.stack([0.985 - 0.01 * (x_g / w), 0.935 - 0.015 * (y_g / h), 0.915 - 0.015 * (y_g / h)], axis=-1)
    bg_est = clean.copy()

    # Broad 28px-thick faint reddish "sample" stroke where inverse leaves a -0.03 gray luminance trough prior to flat_blend
    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "sample", (25, 225), cv2.FONT_HERSHEY_SIMPLEX, 2.7, 255, 28, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    wm_color = np.array([0.92, 0.52, 0.52], dtype=np.float32)
    a = alpha_mask[..., None] * 0.25
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a
    # Inject subtle non-linear JPEG compression dip (-0.032) on watermarked pixels so pure inverse alone shows gray ghost
    observed = np.clip(observed - (raw_mask > 0.5)[..., None] * 0.025, 0.0, 1.0)

    restored, _, _ = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    core = cv2.erode((raw_mask > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    y_rest = cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)[..., 0]
    y_clean = cv2.cvtColor(clean, cv2.COLOR_RGB2YCrCb)[..., 0]
    y_diff = float(np.mean(np.abs(y_rest[core] - y_clean[core])))
    print(f"Broad belly gray ghost removal: Y_MAE={y_diff:.5f}")
    assert y_diff < 0.010, f"Broad gray belly ghost remained! Y_MAE={y_diff:.5f}"


def test_warm_skin_crease_chroma_preservation():
    h, w = 384, 384
    skin = np.array([0.98, 0.94, 0.92], dtype=np.float32)
    crease_col = (217, 166, 171)  # ~[0.851, 0.651, 0.671], R-G=+0.200
    dark_accent = np.array([0.18, 0.16, 0.20], dtype=np.float32)

    u8 = np.full((h, w, 3), np.round(skin * 255.0).astype(np.uint8), dtype=np.uint8)
    pts = np.array([[135, 195], [190, 188], [245, 194], [295, 202]], dtype=np.int32)
    cv2.polylines(u8, [pts], False, crease_col, thickness=2, lineType=cv2.LINE_AA)
    clean = u8.astype(np.float32) / 255.0
    # Anchor alpha fit inside "SA"
    clean[155:230, 35:130] = dark_accent

    # MAT-like background washes out the thin skin crease into flat cream skin
    bg_est = clean.copy()
    bg_est[175:215, 130:310] = skin

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "SAMPLE", (35, 220), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 18, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)

    wm_color = np.array([0.96, 0.22, 0.46], dtype=np.float32)
    a = alpha_mask[..., None] * 0.42
    observed = clean * (1.0 - a) + wm_color[None, None, :] * a

    restored, _, _ = inverse_blend_single_image(observed, bg_est, raw_mask, chroma_denoise=1.0, flat_blend=0.85)
    crease_wm = (raw_mask > 0.5) & ((clean[..., 0] - clean[..., 1]) > 0.08) & (clean[..., 0] > 0.70)
    assert int(crease_wm.sum()) > 15, "Test setup bug: crease must intersect watermark"
    rg_crease = float((restored[crease_wm, 0] - restored[crease_wm, 1]).mean())
    print(f"Warm skin crease chroma preservation: px={int(crease_wm.sum())}, mean(R-G)={rg_crease:+.4f}")
    assert rg_crease >= 0.12, f"Warm skin crease grayed out into dark smudge! R-G={rg_crease:+.4f}"


def test_bridged_chroma_completion_on_plaid_skirt():
    h, w = 384, 384
    y_g, x_g = np.mgrid[0:h, 0:w]
    clean = np.full((h, w, 3), 0.96, dtype=np.float32)
    # Crisp black-and-white plaid skirt across middle band
    plaid_band = (y_g >= 110) & (y_g < 255) & (x_g >= 20) & (x_g < 360)
    stripe = (((x_g % 24) < 8) | ((y_g % 24) < 8))
    plaid_rgb = np.where(stripe[..., None], np.array([0.25, 0.25, 0.26], dtype=np.float32), np.array([0.90, 0.90, 0.91], dtype=np.float32))
    clean[plaid_band] = plaid_rgb[plaid_band]
    # Unmasked warm peach hand patch well outside the text gap
    clean[270:350, 145:215] = np.array([0.96, 0.85, 0.80], dtype=np.float32)

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(mask_u8, "COMIC", (30, 215), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 12, cv2.LINE_AA)
    alpha_mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)

    # Drop middle 'M' region from raw_mask while keeping 'C O' and 'I C'
    raw_mask = (alpha_mask >= 0.35).astype(np.float32)
    m_hole = (x_g >= 145) & (x_g <= 215) & (y_g >= 140) & (y_g <= 235)
    raw_mask[m_hole] = 0.0

    # Translucent orange multiply watermark over crisp plaid
    a_mul = np.array([0.98, 0.84, 0.62], dtype=np.float32)
    observed = clean * (1.0 - alpha_mask[..., None] + alpha_mask[..., None] * a_mul[None, None, :])
    bg_est = clean.copy()
    # Blur bg_est inside detected SAM3 mask as MAT-512 does on busy plaid
    bg_blur = cv2.GaussianBlur(clean, (0, 0), sigmaX=4.0)
    bg_est = np.where(raw_mask[..., None] > 0.5, bg_blur, bg_est)

    restored, _, stats = inverse_blend_single_image(observed, bg_est, raw_mask, flat_blend=0.85)
    missed_m = m_hole & (alpha_mask >= 0.45)
    assert int(missed_m.sum()) > 100
    rb_orig = float(np.mean(observed[missed_m, 0] - observed[missed_m, 2]))
    rb_rem = float(np.mean(restored[missed_m, 0] - restored[missed_m, 2]))
    y_std_m = float(np.std(cv2.cvtColor(restored, cv2.COLOR_RGB2YCrCb)[missed_m, 0]))
    hand_diff = float(np.max(np.abs(restored[270:350, 145:215] - clean[270:350, 145:215])))
    print(
        f"Plaid bridged chroma completion: completed={stats.get('completed_pixels', 0)}, "
        f"M_R-B={rb_orig:.4f}->{rb_rem:.4f}, plaid_Y_std={y_std_m:.3f}, hand_diff={hand_diff:.5f}"
    )
    assert stats.get("completed_pixels", 0) > 50, f"Expected missed 'M' strokes completed, got {stats.get('completed_pixels')}"
    assert rb_rem < 0.06 and rb_rem < rb_orig * 0.28, f"Orange watermark residual left on missed 'M': {rb_orig:.4f}->{rb_rem:.4f}"
    assert y_std_m > 0.22, f"Crisp plaid luminance washed out on completed 'M'! Y_std={y_std_m:.3f}"
    assert hand_diff == 0.0, f"Unmasked warm hand outside gap touched! diff={hand_diff}"


if __name__ == "__main__":
    test_alpha_blend_preserves_curved_strap()
    test_multiply_watermark_recovery()
    test_screen_watermark_recovery()
    test_opaque_watermark_fallback()
    test_empty_mask_passthrough_and_node_api()
    test_chroma_denoise_suppresses_420_blotches_preserving_luma()
    test_flat_region_blend_eliminates_nonlinear_halo_at_2x()
    test_line_safe_full_interior_mask()
    test_embossed_letter_rim_not_protected_while_strap_is_protected()
    test_multicolor_three_cluster_recovery()
    test_white_outlined_double_layer_and_corner_copyright()
    test_torn_stocking_bright_hole_preserved_when_mat_is_wrong()
    test_soft_pelvic_crease_preserved_without_blur()
    test_directional_outline_preserves_vertical_pleats_and_no_false_trigger()
    test_same_color_stroke_completion_and_yellow_detint()
    test_inverse_blend_amplified_noise_and_impulse_speckles_suppressed()
    test_white_outline_crossing_torn_stocking_no_dark_mud_or_cyan_arch()
    test_white_frill_delicate_lineart_preserved()
    test_soft_groin_crease_edge_mask_locked()
    test_dark_stocking_argyle_stitch_and_missed_stroke_completion()
    test_thin_1px_panty_strap_and_groin_line_survive_luma_denoise()
    test_dark_garter_strap_does_not_bloat_soft_crease_around_flat_skin()
    test_pink_watermark_over_gray_cloth_no_green_cast()
    test_pure_white_background_locked_from_stage2_phantom_lines()
    test_broad_belly_sample_stroke_no_gray_ghost()
    test_warm_skin_crease_chroma_preservation()
    test_bridged_chroma_completion_on_plaid_skirt()
    print("ALL WATERMARK INVERSE TESTS PASSED")
