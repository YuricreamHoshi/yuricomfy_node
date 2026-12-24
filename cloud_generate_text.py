import asyncio
import json
import os
import re

import aiohttp
from comfy_api.latest import io
from yarl import URL


NODE_ID = "YuriCloudGenerateText"
DISPLAY_NAME = "Generate Text (Cloud API · Yuri)"
DEFAULT_KEY_ENV = "YURI_COMFY_API_KEY"
TOKEN_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")
IMAGE_INPUT_NAMES = tuple(f"image{index}" for index in range(1, 51))
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
HTTP_ERROR_HINTS = {
    400: "请检查模型 ID、采样参数和模型是否支持参考图。",
    401: "请核对 ComfyUI 服务端的 API Key。",
    403: "请检查 API Key 的权限和模型访问权限。",
    404: "请检查 Base URL 和模型 ID。",
    413: "参考图请求过大，请缩小图片或减少图片数量。",
    429: "请求达到限流或配额上限，请检查服务商的用量。",
}


def _normalize_endpoint(base_url):
    try:
        url = URL(base_url.strip())
        host = url.host
        port = url.port
    except ValueError:
        raise ValueError("请填写有效的 API Base URL。") from None
    secure = url.scheme == "https" or (url.scheme == "http" and host in LOOPBACK_HOSTS)
    has_credentials = url.raw_user is not None or url.raw_password is not None
    if not secure or not host or port == 0 or has_credentials or url.query_string or url.fragment:
        raise ValueError("API Base URL 须使用 HTTPS（本机回环可用 HTTP），且不可包含凭据、查询参数或片段。")
    path = url.raw_path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return url.with_path(path, encoded=True)


def _api_config(base_url, key_env):
    key_env = key_env.strip()
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*_API_KEY", key_env):
        raise ValueError("api_key_env 须填写以 _API_KEY 结尾的环境变量名。")
    url_env = key_env.removesuffix("_API_KEY") + "_API_BASE_URL"
    server_url = os.getenv(url_env, "").strip()
    if not server_url:
        raise ValueError(f"请在 ComfyUI 进程环境中设置 {url_env}。")
    endpoint = _normalize_endpoint(server_url)
    if base_url.strip() and _normalize_endpoint(base_url) != endpoint:
        raise ValueError(f"节点的 api_base_url 与服务端 {url_env} 不匹配。")
    key = os.getenv(key_env, "").strip()
    if not key:
        raise ValueError(f"请在 ComfyUI 进程环境中设置 {key_env}。")
    return endpoint, key


def migrate_legacy_prompt(json_data):
    prompt = json_data.get("prompt")
    if not isinstance(prompt, dict):
        return json_data
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") != NODE_ID:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for old_name, new_name in (("image", "images.image1"), ("image2", "images.image2")):
            if old_name in inputs:
                inputs.setdefault(new_name, inputs.pop(old_name))
    return json_data


def _image_parts(batches):
    from comfy_api_nodes.util.conversions import tensor_to_data_uri

    parts = []
    for name, batch in batches:
        if batch.ndim != 4 or batch.shape[-1] not in (3, 4) or any(size == 0 for size in batch.shape):
            raise ValueError(f"{name} 须为有效的 ComfyUI IMAGE 批次。")
        for frame in batch:
            rgb = frame[..., :3].detach().float().nan_to_num(nan=0, posinf=1, neginf=0).clamp(0, 1)
            url = tensor_to_data_uri(rgb, total_pixels=None)
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def _message_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            part["text"] for part in value
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
            and isinstance(part.get("text"), str)
        )
    return ""


def _parse_completion(data):
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("云端 API 响应缺少有效的 choices。")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("云端 API 响应缺少有效的 message。")

    text = _message_text(message.get("content")).strip()
    thinking = _message_text(message.get("reasoning_content") or message.get("reasoning")).strip()
    if text.startswith("<think>"):
        inline_thinking, _, text = text.removeprefix("<think>").partition("</think>")
        thinking = thinking or inline_thinking.strip()
        text = text.strip()
    if text:
        return text, thinking
    if choice.get("finish_reason") == "length":
        raise RuntimeError("模型达到输出长度上限，未返回正文。请增大 max_length。")
    if message.get("refusal") or choice.get("finish_reason") == "content_filter":
        raise RuntimeError("云端模型拒绝生成正文。")
    raise RuntimeError("云端模型未返回正文。")


async def _chat_completion(endpoint, key, payload, timeout_seconds):
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=endpoint.scheme == "https") as session:
            async with session.post(endpoint, json=payload, headers=headers, allow_redirects=False) as response:
                if not 200 <= response.status < 300:
                    hint = HTTP_ERROR_HINTS.get(response.status, "请检查服务商状态和 API 地址。")
                    raise RuntimeError(f"云端 API 返回 HTTP {response.status}。{hint}")
                return await response.json(content_type=None)
    except TimeoutError:
        raise RuntimeError("云端 API 请求超时。请检查连接或增大 timeout_seconds。") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RuntimeError("云端 API 返回了无效的 JSON。") from None
    except (aiohttp.ClientError, ValueError):
        raise RuntimeError("无法完成云端 API 请求。请检查网络和 API 配置。") from None


class YuriCloudGenerateText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name=DISPLAY_NAME,
            category="text",
            description="通过 OpenAI 兼容 API 生成文本，支持 MOSS-Image 提示词扩写和可选参考图。参考图会发送给所选服务商。",
            inputs=[
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True),
                io.String.Input("api_model", default="", tooltip="服务商的模型 ID。连接参考图时须使用视觉模型。"),
                io.String.Input(
                    "api_base_url", default="",
                    tooltip="留空时读取服务端地址，默认变量为 YURI_COMFY_API_BASE_URL。也可填写匹配的 /v1 或完整 /chat/completions 地址。",
                ),
                io.String.Input(
                    "api_key_env", default=DEFAULT_KEY_ENV,
                    tooltip="填写环境变量名。对应地址变量为同前缀的 _API_BASE_URL。",
                ),
                io.Int.Input("max_length", default=4096, min=1, max=32768),
                io.Int.Input("timeout_seconds", default=180, min=1, max=1800),
                io.String.Input("system_prompt", default="", multiline=True, optional=True),
                io.Autogrow.Input(
                    "images", optional=True,
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image", tooltip="可选参考图。批量图片一起发送给云端模型。"),
                        names=list(IMAGE_INPUT_NAMES), min=0,
                    ),
                ),
                io.Combo.Input("api_max_tokens_field", options=list(TOKEN_LIMIT_FIELDS), default="max_tokens", optional=True),
                io.Combo.Input(
                    "sampling_mode", options=["custom", "provider_default"], default="custom", optional=True,
                    tooltip="provider_default 由服务商决定 temperature 和 top_p。",
                ),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01, optional=True),
                io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01, optional=True),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, optional=True),
                io.Boolean.Input(
                    "api_send_seed", default=False, optional=True,
                    tooltip="服务商支持 seed 时开启。发送值会映射到 31 位整数范围。",
                ),
            ],
            outputs=[
                io.String.Output(display_name="generated_text"),
                io.String.Output(display_name="thinking"),
            ],
        )

    @classmethod
    async def execute(
        cls, prompt, api_model, api_base_url="", api_key_env=DEFAULT_KEY_ENV, max_length=4096,
        timeout_seconds=180, system_prompt="", images: io.Autogrow.Type = None,
        api_max_tokens_field="max_tokens", sampling_mode="custom", temperature=0.7,
        top_p=0.95, seed=0, api_send_seed=False,
    ):
        if not api_model.strip():
            raise ValueError("请填写 api_model。")
        images = images or {}
        batches = [(name, images[name]) for name in IMAGE_INPUT_NAMES if images.get(name) is not None]
        if not prompt.strip() and not batches:
            raise ValueError("请输入 prompt 或连接参考图。")
        if api_max_tokens_field not in TOKEN_LIMIT_FIELDS:
            raise ValueError("api_max_tokens_field 须为 max_tokens 或 max_completion_tokens。")
        endpoint, key = _api_config(api_base_url, api_key_env)

        user_content = prompt
        if batches:
            text_parts = [{"type": "text", "text": prompt}] if prompt.strip() else []
            user_content = text_parts + await asyncio.to_thread(_image_parts, batches)
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})
        payload = {
            "model": api_model.strip(),
            "messages": messages,
            "stream": False,
            api_max_tokens_field: max_length,
        }
        if sampling_mode == "custom":
            payload.update(temperature=temperature, top_p=top_p)
        if api_send_seed:
            payload["seed"] = seed % (2 ** 31)

        data = await _chat_completion(endpoint, key, payload, timeout_seconds)
        return io.NodeOutput(*_parse_completion(data))
