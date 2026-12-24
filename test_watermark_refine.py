import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent
pkg = types.ModuleType("yuri_comfynode")
pkg.__path__ = [str(PKG_DIR)]
sys.modules["yuri_comfynode"] = pkg

from yuri_comfynode.watermark_refine import WatermarkManualQwenStitch, WatermarkManualROIPrep  # noqa: E402


def test_unpainted_64x64_mask():
    prep = WatermarkManualROIPrep()
    stitch = WatermarkManualQwenStitch()
    img = torch.rand((1, 800, 600, 3), dtype=torch.float32)
    mask = torch.zeros((1, 64, 64), dtype=torch.float32)

    qwen_roi, meta_json, u_aligned, is_auto, m_pol, m_inp, cw, ch = prep.prepare(
        img, mask, refine_mode="auto_extract"
    )
    meta = json.loads(meta_json)
    assert meta["has_mask"] is False
    assert is_auto is False
    assert u_aligned.shape == (1, 800, 600) and float(u_aligned.max()) == 0.0
    assert float(m_pol.max()) == 0.0 and float(m_inp.max()) == 0.0
    assert cw == 1024 and ch == 1024
    assert qwen_roi.shape == (1, 512, 512, 3)

    ref, ext, has_ext, prev = stitch.stitch(img, qwen_roi, meta_json, u_aligned)
    assert has_ext is False
    assert float(ext.max()) == 0.0
    assert float(torch.max(torch.abs(ref - img))) == 0.0
    assert prev.shape == img.shape


def test_three_modes_and_32_alignment():
    prep = WatermarkManualROIPrep()
    img = torch.rand((1, 1400, 960, 3), dtype=torch.float32)
    user_mask = torch.zeros((1, 1400, 960), dtype=torch.float32)
    user_mask[0, 500:720, 120:420] = 1.0

    qwen_roi, meta_json, _, is_auto, m_pol, m_inp, cw, ch = prep.prepare(
        img, user_mask, refine_mode="auto_extract", qwen_target_mp=1024
    )
    meta = json.loads(meta_json)
    assert is_auto is True
    assert float(m_pol.max()) == 0.0 and float(m_inp.max()) == 0.0
    assert 512 <= meta["qw"] <= 1280 and meta["qw"] % 32 == 0
    assert 512 <= meta["qh"] <= 1280 and meta["qh"] % 32 == 0
    assert qwen_roi.shape == (1, meta["qh"], meta["qw"], 3)
    assert cw % 32 == 0 and ch % 32 == 0

    _, _, _, is_auto_p, m_pol_p, m_inp_p, cw_p, ch_p = prep.prepare(
        img, user_mask, refine_mode="manual_polish", polish_feather_px=6
    )
    assert is_auto_p is False
    assert float(m_pol_p.max()) == 1.0 and float(m_inp_p.max()) == 0.0
    assert (cw_p, ch_p) == (cw, ch)

    _, _, _, is_auto_i, m_pol_i, m_inp_i, cw_i, ch_i = prep.prepare(
        img, user_mask, refine_mode="manual_inpaint"
    )
    assert is_auto_i is False
    assert float(m_pol_i.max()) == 0.0 and float(m_inp_i.max()) == 1.0
    assert (cw_i, ch_i) == (cw, ch)


def test_ecc_drift_alignment_and_pink_s_stitch():
    prep = WatermarkManualROIPrep()
    stitch = WatermarkManualQwenStitch()
    H, W = 1000, 900

    # Textured clean background so ECC affine has strong gradient lock outside user mask
    clean = np.full((H, W, 3), 0.92, dtype=np.float32)
    # Dark outer curls + crisp grid/lineart context surrounding pink heart
    cv2.rectangle(clean, (60, 180), (740, 820), (0.18, 0.12, 0.22), 14)
    cv2.line(clean, (120, 200), (680, 760), (0.35, 0.20, 0.40), 8)
    cv2.circle(clean, (380, 480), 170, (0.94, 0.47, 0.71), -1)  # pink heart
    cv2.circle(clean, (380, 480), 170, (0.12, 0.08, 0.16), 10)  # black border
    cv2.ellipse(clean, (310, 490), (45, 70), -20, 0, 360, (0.12, 0.08, 0.16), -1)  # dark curl

    watermarked = clean.copy()
    cv2.putText(watermarked, "S", (335, 520), cv2.FONT_HERSHEY_SIMPLEX, 4.2, (0.88, 0.24, 0.56), 18, cv2.LINE_AA)

    user_mask = np.zeros((H, W), dtype=np.float32)
    cv2.circle(user_mask, (380, 480), 145, 1.0, -1)

    wm_t = torch.from_numpy(watermarked).unsqueeze(0)
    um_t = torch.from_numpy(user_mask).unsqueeze(0)
    qwen_roi, meta_json, u_aligned, *_ = prep.prepare(
        wm_t, um_t, refine_mode="auto_extract", roi_padding_ratio=0.75, qwen_target_mp=1024
    )
    meta = json.loads(meta_json)
    x0, y0, x1, y1 = meta["box"]
    cw_box, ch_box = x1 - x0, y1 - y0

    # Simulate Qwen edited ROI from CLEAN ground truth warped with spatial drift (sx=1.02, sy=1.03, tx=-5, ty=-8)
    clean_patch = clean[y0:y1, x0:x1]
    drift_M = np.array([[1.02, 0.002, -5.0], [-0.001, 1.03, -8.0]], dtype=np.float32)
    qwen_drifted_patch = cv2.warpAffine(clean_patch, drift_M, (cw_box, ch_box), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    qwen_drifted_roi = cv2.resize(qwen_drifted_patch, (meta["qw"], meta["qh"]), interpolation=cv2.INTER_LANCZOS4)
    qwen_drifted_t = torch.from_numpy(qwen_drifted_roi).unsqueeze(0)

    ref_t, ext_t, has_ext, _ = stitch.stitch(
        wm_t, qwen_drifted_t, meta_json, u_aligned, stitch_mode="diff_mask_only", diff_threshold=0.045, feather_px=5
    )
    assert has_ext is True
    ref = ref_t[0].numpy()

    s_region = np.linalg.norm(watermarked - clean, axis=2) > 0.05
    mae_before = float(np.mean(np.abs(watermarked[s_region] - clean[s_region])))
    mae_after = float(np.mean(np.abs(ref[s_region] - clean[s_region])))
    assert mae_after < 0.015, f"Expected S MAE < 0.015 after ECC stitch, got {mae_after:.5f} (before={mae_before:.5f})"

    # Outside dilated user_mask must be 100% bit-exact original
    outside = cv2.dilate((user_mask > 0.25).astype(np.uint8), np.ones((45, 45), np.uint8)) == 0
    assert float(np.max(np.abs(ref[outside] - watermarked[outside]))) == 0.0


def test_empty_change_safety():
    prep = WatermarkManualROIPrep()
    stitch = WatermarkManualQwenStitch()
    H, W = 700, 700
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img_np = np.stack(
        [
            0.85 - 0.3 * (yy / H),
            0.70 - 0.2 * (xx / W),
            0.78 - 0.25 * ((xx + yy) / (W + H)),
        ],
        axis=-1,
    ).astype(np.float32)
    cv2.circle(img_np, (315, 315), 140, (0.92, 0.48, 0.70), -1)
    cv2.circle(img_np, (315, 315), 140, (0.15, 0.10, 0.18), 8)
    user_mask = np.zeros((H, W), dtype=np.float32)
    user_mask[250:380, 250:380] = 1.0

    img_t = torch.from_numpy(img_np).unsqueeze(0)
    um_t = torch.from_numpy(user_mask).unsqueeze(0)
    qwen_roi, meta_json, u_aligned, *_ = prep.prepare(img_t, um_t, refine_mode="auto_extract", qwen_target_mp=512)

    # Return unmodified ROI (simulates Qwen making no change)
    ref_t, ext_t, has_ext, _ = stitch.stitch(
        img_t, qwen_roi, meta_json, u_aligned, stitch_mode="diff_mask_only", diff_threshold=0.045
    )
    assert has_ext is False
    assert float(ext_t.max()) == 0.0
    assert float(torch.max(torch.abs(ref_t - img_t))) == 0.0


if __name__ == "__main__":
    test_unpainted_64x64_mask()
    test_three_modes_and_32_alignment()
    test_ecc_drift_alignment_and_pink_s_stitch()
    test_empty_change_safety()
    print("ALL WATERMARK REFINE TESTS PASSED")
