import os
import json
import re  # 新增：用于提取文件名中的数字序号
try:
    from PIL import Image, PngImagePlugin
except ImportError:  # ComfyUI supplies these dependencies at runtime.
    Image = None
    PngImagePlugin = None
try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None
try:
    import folder_paths
except ImportError:
    folder_paths = None
from . import cloud_generate_text
from .artist_mixer import ArtistMixerWithDrag
from .watermark_inverse import TranslucentWatermarkInverseBlend
from .watermark_v4 import AdaptiveWatermarkRestore
from .watermark_refine import WatermarkManualROIPrep, WatermarkManualQwenStitch

class SaveImageCustom:
    """
    保存图像到自定义相对目录（相对于 ComfyUI 根目录）
    支持自定义 PNG 压缩质量 (1-9)
    每个 save_dir 有独立的文件计数器，不会覆盖已有图片
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "要保存的图像（支持 batch）"}),
                "save_dir": ("STRING", {
                    "default": "custom_outputs",
                    "multiline": False,
                    "tooltip": "保存目录，相对于 ComfyUI 根目录的相对路径，例如：my_outputs/batch2025"
                }),
                "filename_prefix": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "文件名前缀，支持 %date:yyyy-MM-dd% 等格式化"
                }),
                "quality": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 9,
                    "step": 1,
                    "tooltip": "PNG 压缩等级：1=最快/最大文件，9=最慢/最小文件"
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO"
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image/output"
    DESCRIPTION = "保存图像到指定的相对目录，支持自定义压缩质量 + 独立计数防覆盖"

    def save_images(self, images, save_dir, filename_prefix="ComfyUI", quality=4,
                    prompt=None, extra_pnginfo=None):

        if folder_paths is None or Image is None or PngImagePlugin is None or np is None:
            raise RuntimeError("SaveImageCustom requires the ComfyUI runtime dependencies")

        compress_level = max(1, min(9, int(quality)))

        comfy_root = folder_paths.base_path
        full_output_folder = os.path.normpath(os.path.join(comfy_root, save_dir))
        os.makedirs(full_output_folder, exist_ok=True)

        # === 新增：计算当前文件夹的最大序号 ===
        counter = 1  # 默认从 1 开始
        existing_files = [f for f in os.listdir(full_output_folder) if f.lower().endswith('.png')]
        
        if existing_files:
            max_num = 0
            pattern = re.compile(r'_(\d{5})_')  # 匹配 _00001_ 这种格式
            for fname in existing_files:
                match = pattern.search(fname)
                if match:
                    num = int(match.group(1))
                    if num > max_num:
                        max_num = num
            if max_num > 0:
                counter = max_num + 1

        # 借用原函数获取基础文件名（带日期/prefix 处理，但不用它的 counter 和 subfolder）
        _, filename, _, _, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),  # 只借命名逻辑
            images[0].shape[1] if images.shape[0] > 0 else 512,
            images[0].shape[0] if images.shape[0] > 0 else 512
        )

        # 计算前端显示用的 subfolder（支持 ../ 路径）
        output_dir = folder_paths.get_output_directory()
        ui_subfolder = os.path.relpath(full_output_folder, output_dir)

        results = []

        current_counter = counter  # 本次执行的起始点

        for batch_number, image in enumerate(images):
            i = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

            metadata = PngImagePlugin.PngInfo()
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt))
            if extra_pnginfo is not None:
                for key in extra_pnginfo:
                    metadata.add_text(key, json.dumps(extra_pnginfo[key]))

            filename_with_batch = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch}_{current_counter:05}_.png"

            full_path = os.path.join(full_output_folder, file)

            img.save(
                full_path,
                pnginfo=metadata,
                compress_level=compress_level,
                optimize=True
            )

            results.append({
                "filename": file,
                "subfolder": ui_subfolder,
                "type": "output"
            })

            current_counter += 1  # 递增，用于 batch 或下次执行

        return { "ui": { "images": results } }


NODE_CLASS_MAPPINGS = {
    "SaveImageCustom": SaveImageCustom,
    "artist_mixer_with_drag": ArtistMixerWithDrag,
    "TranslucentWatermarkInverseBlend": TranslucentWatermarkInverseBlend,
    "AdaptiveWatermarkRestore": AdaptiveWatermarkRestore,
    "WatermarkManualROIPrep": WatermarkManualROIPrep,
    "WatermarkManualQwenStitch": WatermarkManualQwenStitch,
    cloud_generate_text.NODE_ID: cloud_generate_text.YuriCloudGenerateText,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveImageCustom": "CustomSaveImageYuri",
    "artist_mixer_with_drag": "artist_mixer_with_drag",
    "TranslucentWatermarkInverseBlend": "Translucent Watermark Inverse Blend (Yuri)",
    "AdaptiveWatermarkRestore": "Adaptive Watermark Restore (v4.0 Dual-Path)",
    "WatermarkManualROIPrep": "Watermark Manual ROI Prep (局部精修预处理)",
    "WatermarkManualQwenStitch": "Watermark Manual Qwen Stitch (Qwen亚像素回贴)",
    cloud_generate_text.NODE_ID: cloud_generate_text.DISPLAY_NAME,
}
