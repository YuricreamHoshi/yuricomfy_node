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


if __name__ == "__main__":
    test_alpha_blend_preserves_curved_strap()
    test_multiply_watermark_recovery()
    test_screen_watermark_recovery()
    test_opaque_watermark_fallback()
    test_empty_mask_passthrough_and_node_api()
    test_chroma_denoise_suppresses_420_blotches_preserving_luma()
    print("ALL WATERMARK INVERSE TESTS PASSED")
