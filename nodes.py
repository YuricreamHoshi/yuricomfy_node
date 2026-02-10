# 文件建议：ComfyUI/custom_nodes/my_custom_nodes/save_image_custom.py
# 或放在单独的文件夹下

import os
import json
from PIL import Image, PngImagePlugin
import numpy as np
import torch
from comfy import folder_paths
import comfy.utils  # 用于一些工具函数，如果没有就去掉相关部分

class SaveImageCustom:
    """
    保存图像到自定义相对目录（相对于 ComfyUI 根目录）
    支持自定义 PNG 压缩质量 (1-9)
    """

    def __init__(self):
        self.compress_level = 4  # 默认值，后面会被输入覆盖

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
    DESCRIPTION = "保存图像到指定的相对目录，支持自定义压缩质量"

    def save_images(self, images, save_dir, filename_prefix="ComfyUI", quality=4,
                     prompt=None, extra_pnginfo=None):

        # 更新压缩等级（来自输入）
        compress_level = max(1, min(9, int(quality)))

        # 构建完整保存路径：ComfyUI 根目录 + 用户指定的相对路径
        comfy_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # 通常是 ComfyUI/
        # 更可靠的方式：使用 folder_paths 的 output_directory 作为基准，然后向上走一级再拼接
        # 但为了简单，这里直接用 os.path 拼接相对路径
        full_output_folder = os.path.normpath(os.path.join(comfy_root, save_dir))

        # 确保目录存在
        os.makedirs(full_output_folder, exist_ok=True)

        # 获取保存路径信息（借用原函数的命名逻辑）
        # 注意：这里我们不完全依赖 get_save_image_path，因为它强制基于 output_directory
        # 我们只借用它的命名逻辑（计数、子文件夹等），但文件夹用我们自己的
        _, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),  # 这里只是借用命名逻辑，不用它的路径
            images[0].shape[1], images[0].shape[0]
        )

        results = []

        for batch_number, image in enumerate(images):
            # tensor -> numpy -> PIL
            i = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

            # 元数据
            metadata = None
            # 如果你不想保存元数据，可以在这里加条件跳过
            metadata = PngImagePlugin.PngInfo()
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt))
            if extra_pnginfo is not None:
                for key in extra_pnginfo:
                    metadata.add_text(key, json.dumps(extra_pnginfo[key]))

            # 文件名处理（支持 %batch_num% 占位符）
            filename_with_batch = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch}_{counter:05}_.png"

            full_path = os.path.join(full_output_folder, file)

            # 保存
            img.save(
                full_path,
                pnginfo=metadata,
                compress_level=compress_level,
                optimize=True  # 可选：进一步优化
            )

            # 收集结果给前端显示（相对路径显示更友好）
            rel_path = os.path.relpath(full_path, comfy_root)
            results.append({
                "filename": file,
                "subfolder": save_dir,  # 前端显示用
                "type": "output"
            })

            counter += 1

        # 返回给 UI 显示刚保存的图片
        return { "ui": { "images": results } }


# 导出（必须的）
NODE_CLASS_MAPPINGS = {
    "SaveImageCustom": SaveImageCustom
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveImageCustom": "保存图像 - 自定义目录+质量"
}

# 如果你把这个文件放在单独文件夹下，需要 __init__.py
# from .save_image_custom import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS