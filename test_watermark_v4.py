import os
import sys
import types

import cv2
import numpy as np
import torch

# Load package without executing ComfyUI server import in __init__.py
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("yuri_comfynode")
pkg.__path__ = [PKG_DIR]
sys.modules["yuri_comfynode"] = pkg

from yuri_comfynode.watermark_v4 import AdaptiveWatermarkRestore


def _make_node():
    return AdaptiveWatermarkRestore()


def test_single_color_translucent_path_a():
    """Single-color translucent watermark over skin + dark garter strap -> 100% Path A, bit-exact outside."""
    H, W = 512, 512
    clean = np.full((H, W, 3), [0.98, 0.88, 0.82], dtype=np.float32)
    # Draw simulated 4px dark garter strap
    cv2.line(clean, (120, 40), (320, 460), (0.08, 0.06, 0.09), thickness=4)
    # Draw pink hair region on left
    clean[:, :110] = [0.94, 0.52, 0.68]

    # Translucent pink watermark alpha=0.35
    wm_mask = np.zeros((H, W), dtype=np.float32)
    cv2.putText(wm_mask, "SAMPLE", (60, 290), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 1.0, 26, cv2.LINE_AA)
    alpha = 0.35
    wm_color = np.array([1.0, 0.45, 0.68], dtype=np.float32)
    orig = clean * (1.0 - alpha * wm_mask[..., None]) + wm_color[None, None, :] * (alpha * wm_mask[..., None])

    # Simulated MAT background (slight blur inside mask, strap smeared in one place)
    bg = clean.copy()
    bg = cv2.GaussianBlur(bg, (9, 9), 2.5)
    bg = np.where(wm_mask[..., None] > 0.2, bg, clean)

    node = _make_node()
    out_img, polish_m, inpaint_m, preview = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy((wm_mask > 0.25).astype(np.float32)).unsqueeze(0),
        route_mode="auto",
    )

    out_np = out_img[0].numpy()
    pol_np = polish_m[0].numpy()
    inp_np = inpaint_m[0].numpy()

    assert inp_np.max() < 1e-4, f"Expected empty inpaint_mask on pure translucent, got max={inp_np.max()}"
    assert pol_np.max() >= 0.95, f"Expected polish_mask rim peak >= 0.95 for SDXL DiffDiff, got {pol_np.max():.3f}"

    mae_inside = float(np.mean(np.abs(out_np[wm_mask > 0.8] - clean[wm_mask > 0.8])))
    assert mae_inside < 0.015, f"Expected MAE < 0.015 inside core, got {mae_inside:.4f}"

    # Verify continuous polish_mask across dark strap (no cutouts like v3.x)
    strap_band = (wm_mask > 0.2) & (wm_mask < 0.9) & (clean.mean(axis=2) < 0.2)
    if np.any(strap_band):
        assert pol_np[strap_band].mean() > 0.15, "Polish mask must not cut out dark garter strap"

    # Outside mask (beyond flat_blend feather) must stay exact
    outside = cv2.dilate((wm_mask > 0.25).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    max_out_diff = float(np.max(np.abs(out_np[outside] - orig[outside])))
    assert max_out_diff < 1e-5, f"Outside pixels altered: max_diff={max_out_diff}"
    print(f"[PASS] test_single_color_translucent_path_a (core MAE={mae_inside:.5f})")


def test_white_outlined_hollow_text_routes_to_inpaint():
    """Thin white-outlined / hollow text must automatically route to Path B."""
    H, W = 512, 512
    clean = np.full((H, W, 3), [0.42, 0.32, 0.36], dtype=np.float32)
    orig = clean.copy()
    wm_mask = np.zeros((H, W), dtype=np.float32)
    # Thin white hollow outline
    cv2.putText(orig, "sayori@NEKO", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0.98, 0.98, 0.98), 3, cv2.LINE_AA)
    cv2.putText(wm_mask, "sayori@NEKO", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 1.0, 3, cv2.LINE_AA)

    node = _make_node()
    _, polish_m, inpaint_m, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(clean).unsqueeze(0),
        torch.from_numpy(wm_mask).unsqueeze(0),
        route_mode="auto",
    )
    assert inpaint_m[0].max().item() > 0.5, "Expected white hollow text to route to Path B inpaint_mask"
    print(f"[PASS] test_white_outlined_hollow_text_routes_to_inpaint (inpaint_px={(inpaint_m[0] > 0.5).sum().item()})")


def test_multicolor_and_dark_stocking_split():
    """Translucent cyan on bright sheet -> Path A; faint text on black stocking -> Path B."""
    H, W = 600, 600
    clean = np.full((H, W, 3), [0.97, 0.96, 0.98], dtype=np.float32)
    # Dark stocking rectangle on bottom half
    clean[320:, 120:480] = [0.10, 0.09, 0.12]
    orig = clean.copy()
    wm_mask = np.zeros((H, W), dtype=np.float32)

    # Top component: clean translucent cyan "pixiv"
    m_top = np.zeros((H, W), dtype=np.float32)
    cv2.putText(m_top, "pixiv", (140, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 1.0, 20, cv2.LINE_AA)
    cyan = np.array([0.2, 0.85, 0.95], dtype=np.float32)
    orig = orig * (1.0 - 0.32 * m_top[..., None]) + cyan[None, None, :] * (0.32 * m_top[..., None])
    wm_mask = np.maximum(wm_mask, (m_top > 0.25).astype(np.float32))

    # Bottom component on dark stocking: mismatched/dark watermark artifact
    m_bot = np.zeros((H, W), dtype=np.float32)
    cv2.putText(m_bot, "SAMPLE", (130, 460), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 1.0, 20, cv2.LINE_AA)
    # Non-uniform dark smudge / mismatched shift
    orig[m_bot > 0.25] = np.clip(orig[m_bot > 0.25] + np.array([0.14, 0.06, 0.08], dtype=np.float32), 0.0, 1.0)
    # Perturb boundary harshly so fit fails or dark-on-dark step remains high
    wm_mask = np.maximum(wm_mask, (m_bot > 0.25).astype(np.float32))

    # Simulate realistic imperfect MAT on bottom dark region (flat smudge)
    bg = clean.copy()
    bg[320:, 120:480] = [0.10, 0.09, 0.12]

    node = _make_node()
    out_img, polish_m, inpaint_m, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(wm_mask).unsqueeze(0),
        route_mode="auto",
    )

    pol_np = polish_m[0].numpy()
    inp_np = inpaint_m[0].numpy()
    # Top must be Path A (polish > 0, inpaint == 0), bottom must be Path B (inpaint > 0)
    assert pol_np[:260].max() > 0.3, "Expected top translucent pixiv in Path A"
    assert inp_np[:260].max() < 1e-4, "Expected top translucent pixiv NOT in Path B"
    assert inp_np[340:].max() > 0.5, "Expected dark-stocking watermark in Path B"
    print("[PASS] test_multicolor_and_dark_stocking_split")


def test_corner_copyright_filter():
    """Tiny corner copyright text filtered when filter_corner_copyright=True, kept when False."""
    H, W = 800, 600
    orig = np.full((H, W, 3), 0.9, dtype=np.float32)
    bg = orig.copy()
    wm_mask = np.zeros((H, W), dtype=np.float32)
    # Tiny bottom-right corner copyright text inside bottom 4%, right 20%
    cv2.putText(wm_mask, "NEKO", (475, 788), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1.0, 2, cv2.LINE_AA)
    orig[wm_mask > 0.3] = 0.2

    node = _make_node()
    _, pol_t, inp_t, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(wm_mask).unsqueeze(0),
        route_mode="auto",
        filter_corner_copyright=True,
    )
    assert pol_t[0].max().item() == 0.0 and inp_t[0].max().item() == 0.0, "Corner copyright should be filtered"

    _, pol_f, inp_f, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(wm_mask).unsqueeze(0),
        route_mode="inpaint_only",
        filter_corner_copyright=False,
    )
    assert inp_f[0].max().item() > 0.5, "Corner text should remain when filter_corner_copyright=False"
    print("[PASS] test_corner_copyright_filter")


def test_route_modes_and_empty_mask():
    """Verify translucent_only, inpaint_only overrides and empty mask passthrough."""
    H, W = 256, 256
    orig = np.full((H, W, 3), [0.8, 0.7, 0.75], dtype=np.float32)
    bg = orig.copy()
    zeros = np.zeros((H, W), dtype=np.float32)

    node = _make_node()
    o0, p0, i0, prev0 = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(zeros).unsqueeze(0),
    )
    assert np.allclose(o0[0].numpy(), orig, atol=1e-6)
    assert p0[0].max().item() == 0.0 and i0[0].max().item() == 0.0

    # Opaque blob under translucent_only vs inpaint_only
    wm = np.zeros((H, W), dtype=np.float32)
    wm[80:160, 80:160] = 1.0
    orig[80:160, 80:160] = 0.98

    _, p_tr, i_tr, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(wm).unsqueeze(0),
        route_mode="translucent_only",
    )
    assert i_tr[0].max().item() == 0.0 and p_tr[0].max().item() > 0.2

    o_ip, p_ip, i_ip, _ = node.restore(
        torch.from_numpy(orig).unsqueeze(0),
        torch.from_numpy(bg).unsqueeze(0),
        torch.from_numpy(wm).unsqueeze(0),
        route_mode="inpaint_only",
    )
    assert p_ip[0].max().item() == 0.0 and i_ip[0].max().item() > 0.5
    assert np.allclose(o_ip[0].numpy(), orig, atol=1e-6)
    print("[PASS] test_route_modes_and_empty_mask")


if __name__ == "__main__":
    test_single_color_translucent_path_a()
    test_white_outlined_hollow_text_routes_to_inpaint()
    test_multicolor_and_dark_stocking_split()
    test_corner_copyright_filter()
    test_route_modes_and_empty_mask()
    print("ALL V4 WATERMARK TESTS PASSED")
