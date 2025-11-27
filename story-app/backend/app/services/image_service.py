from __future__ import annotations

import asyncio
import base64
import gc
import os
import json
import random
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image, ImageDraw, ImageOps

import httpx
from datetime import datetime
try:
    from transformers import CLIPTokenizer
except Exception:  # pragma: no cover
    CLIPTokenizer = None  # type: ignore

from ..config import settings
from ..deps import Resources
from ..models.image import ImageRequest, ImageResponse

# Environment knobs should be set before importing torch/diffusers
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface"))

from diffusers import DiffusionPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline
try:
    from diffusers import AttnProcessor2_0, XFormersAttnProcessor, SlicedAttnProcessor  # type: ignore
except Exception:  # pragma: no cover
    AttnProcessor2_0 = None  # type: ignore
    XFormersAttnProcessor = None  # type: ignore
    SlicedAttnProcessor = None  # type: ignore
import torch
import torch.nn.functional as F


QUALITY_PREFIX = "masterpiece, high detail, cinematic lighting"
CHARACTER_ENFORCEMENT = "same character, consistent face, correct anatomy"
DEFAULT_NEGATIVE_PROMPT = (
    "low quality, bad anatomy, deformed, wrong perspective, extra limbs, missing fingers, cropped, blur, low resolution, watermark, text, signature, overexposed, underexposed, monochrome, haze, fog, noise"
)
# Keep defaults minimal and story-agnostic; scene_text/blueprint provide the specific content.
COMPOSITION_HINT = "clear composition, subject stands out"
STORY_SCENE_HINT = "key action and setting tags only"
CAMERA_VARIETY_HINT = "wide or medium shot, face visible"
VISIBILITY_HINT = "clean visibility, avoid fog or smoke"
DETAIL_MAXIMIZER_HINT = "show important objects and actions"
FRONT_VIEW_HINT = "single hero, identifiable face"
ACTION_VISIBILITY_HINT = "full body, face visible, weapon and wings visible"
SCENE_ENV_HINT = "moody battlefield ruins, sparks, moonlit sky, depth"
MACRO_ENV_HINT = "epic wide vista, distant ruins, looming mountains, stormy sky, scale and depth"
PROMPT_LOG_DIR = Path(settings.LORA_DIR).expanduser().parent / "prompt_logs"
CLIP_TOKEN_LIMIT = 77
_CLIP_TOKENIZER = None


def _get_clip_tokenizer(tokenizer_hint=None):
    if tokenizer_hint is not None:
        return tokenizer_hint
    global _CLIP_TOKENIZER
    if _CLIP_TOKENIZER is None and CLIPTokenizer is not None:
        tok_name = os.getenv("CLIP_TOKENIZER_NAME", "openai/clip-vit-large-patch14")
        try:
            _CLIP_TOKENIZER = CLIPTokenizer.from_pretrained(tok_name)
        except Exception:
            _CLIP_TOKENIZER = None
    return _CLIP_TOKENIZER


def _trim_by_tokens(text: str, max_tokens: int = CLIP_TOKEN_LIMIT, tokenizer_hint=None) -> str:
    """
    Clamp prompt length to the CLIP token limit (default 77) to avoid silent truncation.
    """
    if not text:
        return text
    tok = _get_clip_tokenizer(tokenizer_hint)
    if tok is None:
        return text.strip()
    try:
        encoded = tok(
            text,
            truncation=True,
            max_length=max_tokens,
            padding=False,
            add_special_tokens=True,
            return_attention_mask=False,
        )
        decoded = tok.decode(encoded["input_ids"], skip_special_tokens=True)
        return decoded.strip()
    except Exception:
        return text.strip()


def _trim_text(text: str, max_words: int, max_chars: int) -> str:
    """
    Trim by words (for英文) 与字符数（对中文也生效），避免超过 CLIP 长度。
    """
    if not text:
        return text
    cleaned = text.replace("\n", " ").strip()
    parts = cleaned.split()
    if len(parts) > max_words:
        parts = parts[:max_words]
    cleaned = " ".join(parts)
    if len(cleaned) > max_chars:
        truncated = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
        cleaned = truncated or cleaned[:max_chars]
    return cleaned


def _compress_scene_tags(scene_text: str, max_chars: int = 150) -> str:
    """
    将故事段落压缩成简短标签，去除多余标点，只取前若干字符。
    适用于中文段落，避免 CLIP 超长。
    """
    if not scene_text:
        return ""
    # 保留中英文和数字，用空格替换常见标点
    text = scene_text.replace("，", " ").replace("。", " ").replace("！", " ").replace("？", " ")
    text = text.replace(",", " ").replace(".", " ").replace("!", " ").replace("?", " ")
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def _condense_scene_with_llm(scene_text: str, blueprint: str) -> Optional[str]:
    """
    使用 LLM 将故事段落压缩为英文逗号分隔的短语，要保证故事的完整性（<=40词），若 LLM 配置缺失则返回 None。
    """
    api_key = settings.DEEPSEEK_API_KEY
    api_base = settings.DEEPSEEK_API_BASE or "https://api.deepseek.com"
    model = settings.DEEPSEEK_MODEL or "deepseek-chat"
    if not api_key:
        return None
    prompt = f"""
你是图像提示词压缩助手。
请用英文逗号短语（<=40词）概括场景，不要完整句子：
- 保留主角外观/动作/场景/光线/氛围
- 只保留单个主角

角色蓝本: {blueprint}
场景: {scene_text}
"""
    try:
        resp = httpx.post(
            f"{api_base.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if choices:
            content = choices[0].get("message", {}).get("content", "")
            if content:
                return _trim_text(content, max_words=40, max_chars=200)
    except Exception:
        return None
    return None


def _extract_scene_visual_info_with_llm(scene_text: str, blueprint: str) -> Optional[dict]:
    """
    调用 LLM 提取与画面相关的信息，要求 JSON 输出：
    {
      "hero_description": "...",
      "hero_action": "...",
      "scene_background": "...",
      "lighting": "...",
      "mood": "...",
      "discard_notes": "..."
    }
    """
    api_key = settings.DEEPSEEK_API_KEY
    api_base = settings.DEEPSEEK_API_BASE or "https://api.deepseek.com"
    model = settings.DEEPSEEK_MODEL or "deepseek-chat"
    if not api_key:
        return None
    prompt = f"""
你是图像提示词助手，只提取对画面有用的信息，并输出 JSON（不要额外文字）。
字段:
- hero_description: 主角外貌/服装等，英文逗号短语
- hero_action: 主角正在做什么，英文逗号短语
- scene_background: 场景/环境，英文逗号短语
- lighting: 光线效果，英文逗号短语
- mood: 氛围标签，英文逗号短语
- discard_notes: 需要丢掉的剧情信息说明，用中文

角色蓝本: {blueprint}
故事片段: {scene_text}

直接输出 JSON。
"""
    try:
        resp = httpx.post(
            f"{api_base.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            return None
        try:
            return json.loads(content)
        except Exception:
            return None
    except Exception:
        return None
IP_ADAPTER_PATH = Path("/home/reggie/ComfyUI/models/ipadapter/sdxl_models/ip-adapter-plus-face_sdxl_vit-h/ip-adapter-plus-face_sdxl_vit-h.safetensors")

APPEARANCE_LEXICON = [
    "金发","金色","棕发","红发","灰发","银发","白发","卷发","长发","短发","直发","波浪发",
    "蓝眼","绿眼","褐眼","灰眼","黑眼","紫眼","红眼","金眼","银眼","水晶眼",
    "高鼻梁","翘鼻梁","塌鼻梁","鹰钩鼻","圆鼻","尖鼻","朝天鼻","蒜头鼻",
    "雀斑","痘印","疤痕","皱纹","法令纹","鱼尾纹","抬头纹","泪沟",
    "络腮胡","八字胡","小胡子","山羊胡","胡须","胡茬",
    "吊带裙","礼服","晚礼服","连衣裙","长裙","短裙","超短裙","迷你裙","百褶裙",
    "盔甲","制服","西装","夹克","外套","风衣","大衣","羽绒服","毛衣","T恤","衬衫",
    "马尾辫","双马尾","丸子头","爆炸头","寸头","光头","染发","烫发","渐变发",
    "杏仁眼","丹凤眼","桃花眼","瑞凤眼","柳叶眼","圆形眼","方形眼","三角眼","内双眼皮","双眼皮",
    "樱桃小嘴","厚唇","薄唇","菱形唇","M唇","心形唇","丰满唇","性感唇",
]
APPEARANCE_LEXICON = list(dict.fromkeys(APPEARANCE_LEXICON))

APPEARANCE_LEXICON_EN = [
    "blonde hair","brown hair","red hair","white hair","silver hair","gray hair","curly hair","wavy hair","straight hair","long hair","short hair",
    "blue eyes","green eyes","brown eyes","gray eyes","black eyes","purple eyes","red eyes","golden eyes",
    "freckles","wrinkles","scars","mustache","beard","stubble",
    "dress","gown","armor","uniform","tuxedo","suit","jacket","coat","trench coat","down jacket","sweater","t-shirt","shirt",
]
APPEARANCE_LEXICON_EN = list(dict.fromkeys(APPEARANCE_LEXICON_EN))

NEG_APPEARANCE_EN = APPEARANCE_LEXICON_EN.copy()

_OPENPOSE_DETECTOR = None
_DEPTH_DETECTOR = None
_LINEART_DETECTOR = None

try:
    RESAMPLE_METHOD = Image.Resampling.LANCZOS
except AttributeError:  # Pillow < 9.1
    RESAMPLE_METHOD = Image.LANCZOS


def _add_safe(allowed_set: set[str], word: Optional[str]):
    if not word:
        return
    allowed_set.add(word.lower())


def _maybe_load_ip_adapter(pipe):
    if getattr(pipe, "_ip_adapter_loaded", False):
        return
    setattr(pipe, "_ip_adapter_loaded", False)
    if not hasattr(pipe, "load_ip_adapter"):
        print("Pipeline has no load_ip_adapter method; skipping IP-Adapter.")
        return
    try:
        # Prefer official repo to avoid mismatched configs; allow env overrides if需要
        adapter_repo = os.getenv("IP_ADAPTER_REPO", "h94/IP-Adapter")
        # 官方文件在 sdxl_models 下平铺
        subfolder = os.getenv("IP_ADAPTER_SUBFOLDER", "sdxl_models")
        weight_name = os.getenv("IP_ADAPTER_WEIGHT", "ip-adapter-plus-face_sdxl_vit-h.safetensors")
        image_encoder_folder = os.getenv("IP_ADAPTER_IMAGE_ENCODER_FOLDER", "sdxl_models/image_encoder")

        # Reset attn processors to default to avoid mismatched slicing configs
        try:
            pipe.disable_attention_slicing()
        except Exception:
            pass
        try:
            pipe.set_default_attn_processor()
        except Exception:
            pass

        pipe.load_ip_adapter(
            adapter_repo,
            subfolder=subfolder or None,
            weight_name=weight_name,
            image_encoder_folder=image_encoder_folder,
        )
        setattr(pipe, "_ip_adapter_loaded", True)
        print("IP-Adapter loaded from repo:", adapter_repo, "subfolder:", subfolder, "weight:", weight_name)
    except Exception as exc:
        print("Failed to load IP-Adapter:", exc)


def _ip_adapter_enabled(pipe) -> bool:
    return bool(getattr(pipe, "_ip_adapter_loaded", False))


def _ip_adapter_target_size(processor, image_encoder) -> Tuple[Optional[int], Optional[int]]:
    target_h = target_w = None
    size = getattr(processor, "size", None)
    if isinstance(size, dict):
        target_h = size.get("height") or size.get("shortest_edge")
        target_w = size.get("width") or size.get("shortest_edge")
    elif isinstance(size, (list, tuple)):
        target_h = target_w = size[0] if size else None
    elif isinstance(size, (int, float)):
        target_h = target_w = int(size)
    crop_size = getattr(processor, "crop_size", None)
    if isinstance(crop_size, dict):
        target_h = target_h or crop_size.get("height")
        target_w = target_w or crop_size.get("width")
    enc_cfg = getattr(image_encoder, "config", None)
    enc_image_size = getattr(enc_cfg, "image_size", None)
    if enc_image_size is None and enc_cfg is not None:
        vision_cfg = getattr(enc_cfg, "vision_config", None)
        if vision_cfg is not None:
            enc_image_size = getattr(vision_cfg, "image_size", None)
    if enc_image_size is not None:
        target_h = target_h or enc_image_size
        target_w = target_w or enc_image_size
    if target_h is not None and target_w is None:
        target_w = target_h
    if target_w is not None and target_h is None:
        target_h = target_w
    if target_h is not None and target_w is not None:
        return int(target_h), int(target_w)
    return None, None


def _maybe_resize_pixel_values(pixel_values, processor, image_encoder):
    target_h, target_w = _ip_adapter_target_size(processor, image_encoder)
    if (
        target_h is not None
        and target_w is not None
        and hasattr(pixel_values, "shape")
        and pixel_values.dim() == 4
    ):
        h, w = pixel_values.shape[-2:]
        if h != target_h or w != target_w:
            pixel_values = F.interpolate(
                pixel_values,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )
    return pixel_values


def _format_ip_adapter_embeds(
    embeds,
    encoder_dim: Optional[int],
    guidance_scale: float,
    num_images_per_prompt: int,
    device,
    dtype,
    num_ip_adapters: Optional[int] = None,
):
    """
    确保 ip_adapter_image_embeds 满足 diffusers 对 SDXL 的形状要求：
    - 必须是 list
    - 每个元素 ndim 为 3/4
    - 若开启 CFG（guidance_scale>1），首维需要包含 negative/positive 两份
    """
    do_cfg = (guidance_scale or 1.0) > 1.0
    if isinstance(embeds, torch.Tensor):
        embed_list = [embeds]
    elif isinstance(embeds, (list, tuple)):
        embed_list = list(embeds)
    else:
        raise RuntimeError(f"Unsupported IP-Adapter embeds type: {type(embeds)}")
    formatted = []
    for emb in embed_list:
        if emb is None:
            continue
        emb = emb.to(device=device, dtype=dtype)
        if emb.dim() == 2:
            # (B, D) -> (B, 1, D)
            emb = emb.unsqueeze(1)
        elif emb.dim() == 3:
            # (B, T, D) -> (B, 1, T, D) so MultiIPAdapter sees (batch, num_images, seq, dim)
            emb = emb.unsqueeze(1)
        elif emb.dim() != 4:
            raise RuntimeError(f"Unexpected IP-Adapter embed rank: {emb.dim()}")
        if encoder_dim and emb.shape[-1] != encoder_dim:
            if emb.shape[-1] > encoder_dim:
                emb = emb[..., :encoder_dim]
            else:
                pad = torch.zeros(
                    *emb.shape[:-1],
                    encoder_dim - emb.shape[-1],
                    device=emb.device,
                    dtype=emb.dtype,
                )
                emb = torch.cat([emb, pad], dim=-1)
        if num_images_per_prompt and num_images_per_prompt > 1:
            repeat_shape = [num_images_per_prompt] + [1] * (emb.dim() - 1)
            emb = emb.repeat(*repeat_shape)
        if do_cfg:
            expected = max(2 * num_images_per_prompt, 2)
            # 若已包含正/负两份就不再重复拼接
            if emb.shape[0] >= expected:
                formatted.append(emb)
                continue
            neg = torch.zeros_like(emb)
            emb = torch.cat([neg, emb], dim=0)
        formatted.append(emb)
    if not formatted:
        raise RuntimeError("No IP-Adapter embeds produced")
    if num_ip_adapters:
        if len(formatted) == 1 and num_ip_adapters > 1:
            formatted = [formatted[0].clone() for _ in range(num_ip_adapters)]
        elif len(formatted) > num_ip_adapters:
            formatted = formatted[:num_ip_adapters]
    return formatted


def _encode_ip_adapter_embeds(pipe, image, guidance_scale: float, num_images_per_prompt: int):
    processor = (
        getattr(pipe, "ip_adapter_image_processor", None)
        or getattr(pipe, "image_processor", None)
        or getattr(getattr(pipe, "_ip_base_pipe", None), "image_processor", None)
    )
    image_encoder = getattr(pipe, "image_encoder", None) or getattr(
        getattr(pipe, "_ip_base_pipe", None), "image_encoder", None
    )
    if processor is None or image_encoder is None:
        raise RuntimeError("No image encoder available to build IP-Adapter embeds")

    # preprocess 返回 list/tensor，统一叠成 (B,C,H,W)
    pre = processor.preprocess(image)
    if isinstance(pre, dict) and "pixel_values" in pre:
        pixel_values = pre["pixel_values"]
    else:
        pixel_values = pre
    if isinstance(pixel_values, list):
        pixel_values = torch.stack(pixel_values, dim=0)
    elif hasattr(pixel_values, "dim") and pixel_values.dim() == 3:
        pixel_values = pixel_values.unsqueeze(0)

    device = getattr(pipe, "device", None) or getattr(pipe, "_execution_device", None)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixel_values = pixel_values.to(device=device, dtype=pipe.unet.dtype)
    pixel_values = _maybe_resize_pixel_values(pixel_values, processor, image_encoder)

    try:
        outputs = image_encoder(pixel_values, output_hidden_states=True)
    except Exception:
        outputs = image_encoder(pixel_values)

    embeds_raw = None
    hidden_states = getattr(outputs, "hidden_states", None)
    if isinstance(hidden_states, (list, tuple)) and hidden_states:
        embeds_raw = hidden_states[-2]
    if embeds_raw is None:
        embeds_raw = getattr(outputs, "image_embeds", None)
    if embeds_raw is None:
        embeds_raw = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

    encoder_dim = None
    num_ip_adapters = None
    ip_proj = getattr(getattr(pipe, "unet", None), "encoder_hid_proj", None)
    proj_layers = getattr(ip_proj, "image_projection_layers", None) if ip_proj is not None else None
    if proj_layers:
        num_ip_adapters = len(proj_layers)
        first_layer = proj_layers[0]
        encoder_dim = (
            getattr(getattr(first_layer, "proj_in", None), "in_features", None)
            or getattr(first_layer, "in_features", None)
        )
    if encoder_dim is None:
        unet_cfg = getattr(getattr(pipe, "unet", None), "config", None)
        encoder_dim = getattr(unet_cfg, "encoder_hid_dim", None) or getattr(unet_cfg, "cross_attention_dim", None)

    return _format_ip_adapter_embeds(
        embeds_raw,
        encoder_dim,
        guidance_scale,
        num_images_per_prompt,
        device=device,
        dtype=pipe.unet.dtype,
        num_ip_adapters=num_ip_adapters,
    )


def _allowed_terms_en(canon: Dict) -> set[str]:
    allowed = set()
    if not canon:
        return allowed
    hair = canon.get("hair", {})
    _add_safe(allowed, hair.get("color"))
    _add_safe(allowed, hair.get("style"))
    _add_safe(allowed, hair.get("length"))
    eyes = canon.get("eyes", {})
    _add_safe(allowed, eyes.get("color"))
    _add_safe(allowed, eyes.get("shape"))
    attire = canon.get("attire", {})
    _add_safe(allowed, attire.get("dominant_color"))
    _add_safe(allowed, attire.get("category"))
    for acc in canon.get("accessories", []) or []:
        _add_safe(allowed, acc)
    for prop in canon.get("props", []) or []:
        _add_safe(allowed, prop)
    return allowed


def _configure_attention(pipe):
    """
    Choose attention processor以平衡速度/显存:
    ATTENTION_TYPE env: flash | xformers | sdpa (default) | sliced
    - flash: enabling PyTorch Flash SDP kernels (torch>=2) + AttnProcessor2_0
    """
    attn_type = os.getenv("ATTENTION_TYPE", "sdpa").lower()
    proc = None
    if attn_type == "xformers" and XFormersAttnProcessor is not None:
        try:
            proc = XFormersAttnProcessor()
        except Exception:
            proc = None
    if attn_type == "flash":
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        except Exception:
            pass
    if proc is None and attn_type in {"flash", "sdpa", "default", "xformers"} and AttnProcessor2_0 is not None:
        proc = AttnProcessor2_0()
    if proc is None and attn_type == "sliced" and SlicedAttnProcessor is not None:
        try:
            proc = SlicedAttnProcessor(slice_size=2)
        except Exception:
            proc = None
    if proc is None:
        return
    unet = getattr(pipe, "unet", None)
    if unet is None:
        return
    try:
        unet.set_attn_processor(proc)
    except Exception:
        pass


def _optimize_pipe_memory(pipe):
    _configure_attention(pipe)
    for fn_name in (
        "enable_vae_slicing",
        "enable_vae_tiling",
    ):
        fn = getattr(pipe, fn_name, None)
        if fn is None:
            continue
        try:
            fn()
        except Exception:
            pass


def _cuda_post_step_cleanup():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _release_pipeline(pipe):
    try:
        if pipe is None:
            return
        for attr in ("unet", "vae", "text_encoder", "text_encoder_2", "image_encoder"):
            mod = getattr(pipe, attr, None)
            if mod is None:
                continue
            try:
                if hasattr(mod, "to"):
                    mod.to("cpu")
            except Exception:
                pass
    finally:
        try:
            del pipe
        except Exception:
            pass
        gc.collect()
        _cuda_post_step_cleanup()


def preprocess_reference_image(img: Image.Image, target: int = 768) -> Image.Image:
    """
    Normalize reference uploads for IP-Adapter:
    - Convert to RGB
    - Center-crop to square
    - Resize to target resolution (best between 512-1024)
    """
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((target, target), Image.Resampling.LANCZOS)
    return img


def is_sdxl_pipe(pipe) -> bool:
    name = type(pipe).__name__.lower()
    return "xl" in name or "sdxlpipeline" in name


def infer_pipeline_target_size(pipe) -> Optional[Tuple[int, int]]:
    if pipe is None:
        return None
    unet = getattr(pipe, "unet", None)
    sample_size = None
    if unet is not None:
        config = getattr(unet, "config", None)
        if config is not None:
            sample_size = getattr(config, "sample_size", None)
        if sample_size is None:
            sample_size = getattr(unet, "sample_size", None)
    if sample_size is None:
        return None
    if isinstance(sample_size, (tuple, list)):
        base_w = int(sample_size[0])
        base_h = int(sample_size[1] if len(sample_size) > 1 else sample_size[0])
    else:
        base_w = base_h = int(sample_size)
    scale = getattr(pipe, "vae_scale_factor", None)
    if scale is None:
        vae = getattr(pipe, "vae", None)
        scale = getattr(vae, "scale_factor", None) if vae is not None else None
    if scale is None:
        scale = 8
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        scale = 8.0
    width = int(round(base_w * scale))
    height = int(round(base_h * scale))
    if width <= 0 or height <= 0:
        return None
    return width, height


def resize_image_to_model(image: Image.Image, target_size: Optional[Tuple[int, int]]) -> Image.Image:
    if not target_size:
        return image
    width, height = target_size
    if image.size == (width, height):
        return image
    return ImageOps.fit(image, (width, height), method=RESAMPLE_METHOD)


def clamp_size_to_max_side(
    target_size: Optional[Tuple[int, int]],
    max_side: Optional[int],
) -> Optional[Tuple[int, int]]:
    if not target_size or not max_side or max_side <= 0:
        return target_size
    width, height = target_size
    side = max(width, height)
    if side <= max_side:
        return target_size
    scale = max_side / float(side)
    new_w = max(int(width * scale), 64)
    new_h = max(int(height * scale), 64)
    return new_w, new_h


def load_sd_pipe():
    model_hint = os.getenv("SD_MODEL_PATH", settings.SD_MODEL_PATH)
    model_path = Path(model_hint).expanduser()
    token = (
        settings.HF_TOKEN
        or os.getenv("huggingface_token")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HF_TOKEN")
    )
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    pipe = None
    if model_path.is_file() and model_path.suffix in {".safetensors", ".ckpt"}:
        loader_candidates = [StableDiffusionXLPipeline, StableDiffusionPipeline, DiffusionPipeline]
        last_error = None
        for cls in loader_candidates:
            if cls is None or not hasattr(cls, "from_single_file"):
                continue
            try:
                pipe = cls.from_single_file(
                    str(model_path),
                    torch_dtype=dtype,
                    local_files_only=True,
                    use_safetensors=True,
                    token=token or None,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if pipe is None:
            raise RuntimeError("Unable to load Stable Diffusion pipeline from single file") from last_error
    else:
        local_only = model_path.exists()
        model_id = str(model_path) if local_only else settings.SD_MODEL_PATH
        loader_candidates = [StableDiffusionXLPipeline, StableDiffusionPipeline]
        last_error = None
        for cls in loader_candidates:
            if cls is None:
                continue
            try:
                pipe = cls.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    token=token or None,
                    local_files_only=local_only,
                    use_safetensors=True,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if pipe is None:
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                token=token or None,
                local_files_only=local_only,
                use_safetensors=True,
            )

    try:
        from diffusers import EulerAncestralDiscreteScheduler

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    except Exception:
        pass

    _optimize_pipe_memory(pipe)

    if torch.cuda.is_available():
        if os.getenv("SD_CPU_OFFLOAD", "0").lower() in {"1", "true", "yes"}:
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to("cuda")
        else:
            pipe.to("cuda")
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    _maybe_load_ip_adapter(pipe)

    return pipe


def canon_to_visual_snippet(canon: Dict) -> str:
    if not canon:
        return ""
    bits = []
    hair = canon.get("hair", {})
    if hair.get("color") not in (None, "unknown"):
        bits.append(f"hair color {hair['color']}")
    if hair.get("length") not in (None, "unknown"):
        bits.append(f"{hair['length']} hair")
    if hair.get("style") not in (None, "unknown"):
        bits.append(f"{hair['style']} hair")
    eyes = canon.get("eyes", {})
    if eyes.get("color") not in (None, "unknown"):
        bits.append(f"{eyes['color']} eyes")
    attire = canon.get("attire", {})
    if attire.get("dominant_color") not in (None, "unknown"):
        bits.append(f"clothes color {attire['dominant_color']}")
    if attire.get("category") not in (None, "unknown"):
        bits.append(attire["category"])
    for item in canon.get("accessories", []) or []:
        bits.append(item)
    for item in canon.get("props", []) or []:
        bits.append(item)
    return "; ".join(bits)


def _trim_text(text: str, max_words: int, max_chars: int) -> str:
    """
    Trim by words (for英文) 与字符数（对中文也生效），避免超过 CLIP 长度。
    """
    if not text:
        return text
    cleaned = text.replace("\n", " ").strip()
    parts = cleaned.split()
    if len(parts) > max_words:
        parts = parts[:max_words]
    cleaned = " ".join(parts)
    if len(cleaned) > max_chars:
        truncated = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
        cleaned = truncated or cleaned[:max_chars]
    return cleaned


def compose_image_prompt(
    scene_text: str,
    character_blueprint: str,
    character_mode: str = "text",
    has_reference_image: bool = False,
    canon: Optional[Dict] = None,
    canon_enabled: bool = False,
) -> Tuple[str, Optional[dict], str]:
    blueprint_raw = (character_blueprint or "").strip()
    scene_raw = (scene_text or "").strip()

    blueprint = _trim_text(blueprint_raw, max_words=45, max_chars=190)
    blueprint = _trim_by_tokens(blueprint, max_tokens=32)
    # 只保留故事文本与场景摘要，外加动作标签，不再额外加其它提示
    scene_info = _extract_scene_visual_info_with_llm(scene_raw, blueprint_raw or blueprint)
    scene_short = None
    action_block = ""
    if scene_info:
        hero_action = scene_info.get("hero_action")
        background = scene_info.get("scene_background")
        lighting = scene_info.get("lighting")
        mood = scene_info.get("mood")
        parts = [hero_action, background, lighting, mood]
        scene_joined = ", ".join(p for p in parts if p)
        scene_short = _trim_text(scene_joined, max_words=20, max_chars=140)
        if hero_action:
            action_block = _trim_text(hero_action, max_words=16, max_chars=120)
    if not scene_short:
        scene_llm = _condense_scene_with_llm(scene_raw, blueprint)
        scene_short = (
            _trim_text(scene_llm, max_words=20, max_chars=140)
            if scene_llm
            else _compress_scene_tags(scene_raw, max_chars=150)
        )
    if not action_block and scene_short:
        action_block = scene_short

    # 使用故事文本/场景摘要作为唯一内容
    prompt_final = ", ".join(p for p in [action_block, scene_short or scene_raw] if p)
    prompt_final = _trim_text(prompt_final, max_words=65, max_chars=340)
    prompt_final = _trim_by_tokens(prompt_final, max_tokens=CLIP_TOKEN_LIMIT)
    return prompt_final, scene_info, scene_short


def _build_negative_prompt_base(req: ImageRequest) -> str:
    user_negative = (req.negative_prompt or "").strip()
    anti_back_view = "back view, rear view, turned back, facing away from camera, only back of head"
    if req.enable_canon_mode and req.character_canon:
        allowed_en = _allowed_terms_en(req.character_canon)
        if not allowed_en:
            base = f"{DEFAULT_NEGATIVE_PROMPT}, {anti_back_view}"
            return f"{base}, {user_negative}" if user_negative else base
        ban_en = [w for w in NEG_APPEARANCE_EN if w.lower() not in allowed_en]
        neg_parts = [DEFAULT_NEGATIVE_PROMPT, anti_back_view]
        if ban_en:
            neg_parts.append(", ".join(ban_en))
        if APPEARANCE_LEXICON:
            neg_parts.append(", ".join(APPEARANCE_LEXICON[:200]))
        if user_negative:
            neg_parts.append(user_negative)
        return ", ".join(part for part in neg_parts if part)
    base = f"{DEFAULT_NEGATIVE_PROMPT}, {anti_back_view}"
    if not user_negative:
        return base
    return f"{base}, {user_negative}"


def _build_negative_prompt_for_mode(req: ImageRequest, character_mode: str, has_reference_image: bool) -> str:
    user_negative = (req.negative_prompt or "").strip()
    if character_mode == "image" and has_reference_image:
        return f"{DEFAULT_NEGATIVE_PROMPT}, {user_negative}" if user_negative else DEFAULT_NEGATIVE_PROMPT
    return _build_negative_prompt_base(req)


def _image_to_dataurl(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _decode_base64_image(data_url: str) -> Image.Image:
    header, _, data = data_url.partition(",")
    payload = data if _ else header
    img_bytes = base64.b64decode(payload)
    return Image.open(BytesIO(img_bytes)).convert("RGB")


def _ensure_base_pipe(res: Resources):
    if res.pipe is None:
        pipe = load_sd_pipe()
        res.pipe = pipe
        res.pipe_target_size = infer_pipeline_target_size(pipe)
    return res.pipe


def _maybe_apply_lora(pipe, res: Resources, lora_name: Optional[str], lora_scale: float):
    """
    Load/unload LoRA weights on demand to keep memory usage reasonable.
    """
    if not lora_name:
        if res.active_lora:
            try:
                if hasattr(pipe, "unload_lora_weights"):
                    pipe.unload_lora_weights()
                elif hasattr(pipe, "set_default_attn_processor"):
                    pipe.set_default_attn_processor()
            except Exception:
                pass
            res.active_lora = None
        return

    base_dir = Path(settings.LORA_DIR).expanduser()
    candidate = base_dir / lora_name
    weight_dir = candidate / "weights"
    target = weight_dir if weight_dir.exists() else candidate
    if not target.exists():
        raise ValueError(f"LoRA weights not found for '{lora_name}'")

    if res.active_lora != lora_name:
        try:
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
            elif hasattr(pipe, "set_default_attn_processor"):
                pipe.set_default_attn_processor()
        except Exception:
            pass
        loaded = False
        try:
            pipe.load_lora_weights(str(target), adapter_name=lora_name)
            loaded = True
        except Exception:
            try:
                # diffusers 原生 attn_procs 保存格式
                pipe.unet.load_attn_procs(str(target))
                loaded = True
            except Exception as exc:
                raise ValueError(
                    f"Invalid LoRA checkpoint for '{lora_name}'. 请使用最新代码重新训练 LoRA 后再生成。"
                ) from exc
        if loaded:
            res.active_lora = lora_name
    if res.active_lora != lora_name:
        raise ValueError(f"LoRA '{lora_name}' failed to activate;请重新训练或检查权重路径。")
    # 调整 LoRA scale
    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(lora_name, adapter_weights=lora_scale)
        except Exception:
            try:
                pipe.set_adapters([lora_name], adapter_weights=[lora_scale])
            except Exception:
                pass
    # 如果是 attn_processors 格式，逐个设置 scale
    for proc in getattr(pipe.unet, "attn_processors", {}).values():
        if hasattr(proc, "scale"):
            try:
                proc.scale = lora_scale
            except Exception:
                pass
    res.lora_scale = lora_scale


def _fake_render_png(text: str, size: Tuple[int, int] = (768, 512)) -> Image.Image:
    img = Image.new("RGB", size, (240, 240, 240))
    try:
        draw = ImageDraw.Draw(img)
        snippet = text[:50] + ("..." if len(text) > 50 else "")
        draw.text((24, 24), snippet, fill=(20, 20, 20))
    except Exception:
        pass
    return img


def _log_prompt_debug(
    lora_name: Optional[str],
    prompt: str,
    neg_prompt: str,
    scene_raw: str,
    scene_short: str,
    scene_info: Optional[dict],
    blueprint: str,
):
    try:
        PROMPT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().isoformat()
        fname = f"{ts}_{lora_name or 'nolora'}.json"
        payload = {
            "time": ts,
            "lora": lora_name,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "scene_raw": scene_raw,
            "scene_short": scene_short,
            "scene_info": scene_info,
            "blueprint": blueprint,
        }
        (PROMPT_LOG_DIR / fname).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    except Exception:
        pass


def _load_lora_hint(name: str) -> Optional[str]:
    """
    读取 LoRA metadata 中的 prompt 字段，作为简短的角色标签。
    """
    meta_path = Path(settings.LORA_DIR).expanduser() / name / "metadata.json"
    try:
        print(f"[LoRA hint] loading {meta_path}")
    except Exception:
        pass
    if not meta_path.exists():
        try:
            print(f"[LoRA hint] not found: {meta_path}")
        except Exception:
            pass
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        hint = data.get("prompt") or data.get("tags")
        if hint:
            trimmed = _trim_text(str(hint), max_words=20, max_chars=140)
            try:
                print(f"[LoRA hint] loaded prompt: {trimmed}")
            except Exception:
                pass
            return trimmed
    except Exception as exc:
        try:
            print(f"[LoRA hint] error reading {meta_path}: {exc}")
        except Exception:
            pass
        return None
    return None


def _generate_image_sync(req: ImageRequest, res: Resources) -> Tuple[str, int]:
    # Debug: 确认前端/上游是否把 LoRA 信息透传下来
    try:
        print(
            "IMAGE REQ lora =",
            getattr(req, "lora_name", None),
            getattr(req, "lora_scale", None),
            "character_mode =",
            getattr(req, "character_mode", None),
            "has_ref =",
            bool(getattr(req, "reference_image_base64", None)),
        )
    except Exception:
        pass

    try:
        pipe = _ensure_base_pipe(res)
    except Exception:
        image = _fake_render_png(req.scene_text)
        seed = req.seed if req.seed is not None else 0
        return _image_to_dataurl(image), seed

    seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
    target_size = res.pipe_target_size or infer_pipeline_target_size(pipe)
    # 全局尺寸限制，避免生成过大的长宽；可通过环境变量 SD_MAX_SIDE 调整（默认 832）
    try:
        max_side_env = int(os.getenv("SD_MAX_SIDE", "832"))
    except ValueError:
        max_side_env = 832
    target_size = clamp_size_to_max_side(target_size, max_side_env)

    character_mode = (getattr(req, "character_mode", "text") or "text").lower()
    reference_image: Optional[Image.Image] = None
    if req.reference_image_base64:
        try:
            raw_ref = _decode_base64_image(req.reference_image_base64)
            reference_image = preprocess_reference_image(raw_ref)
        except Exception:
            reference_image = None

    has_reference_image = reference_image is not None
    # 如果没有参考图但管线已加载 IP-Adapter，则卸载/重置，避免 image_embeds 缺失报错
    if not has_reference_image and _ip_adapter_enabled(pipe):
        try:
            if hasattr(pipe, "unload_ip_adapter"):
                pipe.unload_ip_adapter()
            elif hasattr(pipe, "set_default_attn_processor"):
                pipe.set_default_attn_processor()
        except Exception:
            pass

    canon_enabled = (
        character_mode == "text"
        and req.enable_canon_mode
        and bool(req.character_canon)
        and reference_image is None
    )
    core_prompt, scene_info, scene_short = compose_image_prompt(
        req.scene_text,
        req.character_blueprint,
        character_mode=character_mode,
        has_reference_image=has_reference_image,
        canon=req.character_canon if canon_enabled else None,
        canon_enabled=canon_enabled,
    )

    # 应用 LoRA，并生成触发词
    trigger_token = None
    lora_hint = None
    if getattr(req, "lora_name", None):
        _maybe_apply_lora(pipe, res, req.lora_name, float(getattr(req, "lora_scale", 0.8)))
        trigger_token = f"<{req.lora_name}>"
        lora_hint = _load_lora_hint(req.lora_name)

    assembled = core_prompt
    if lora_hint:
        assembled = f"{lora_hint}, {assembled}"
    # 控制总长度，避免超过 CLIP 上限
    assembled = _trim_text(assembled, max_words=65, max_chars=340)
    prompt = f"{trigger_token}, {assembled}" if trigger_token else assembled

    neg_prompt = _build_negative_prompt_for_mode(req, character_mode, has_reference_image)

    tokenizer_hint = getattr(pipe, "tokenizer", None) or getattr(pipe, "tokenizer_2", None)
    prompt = _trim_by_tokens(prompt, max_tokens=CLIP_TOKEN_LIMIT, tokenizer_hint=tokenizer_hint)
    neg_prompt = _trim_by_tokens(neg_prompt, max_tokens=CLIP_TOKEN_LIMIT, tokenizer_hint=tokenizer_hint)

    # Debug prompt lengths
    try:
        tok = _get_clip_tokenizer(tokenizer_hint)
        prompt_tokens = len(tok(prompt)["input_ids"]) if tok else None
        neg_tokens = len(tok(neg_prompt)["input_ids"]) if tok else None
        print(
            "PROMPT_LEN words/chars/tokens =",
            len(prompt.split()),
            len(prompt),
            prompt_tokens,
            "| prompt =",
            prompt,
        )
        print("PROMPT_FULL:\n", prompt)
        print("NEG_PROMPT:", neg_tokens, "\n", neg_prompt)
    except Exception:
        pass

    # 持久化日志，便于后续调整
    _log_prompt_debug(
        getattr(req, "lora_name", None),
        prompt,
        neg_prompt,
        req.scene_text,
        scene_short,
        scene_info,
        req.character_blueprint,
    )

    # IP-Adapter：有参考图则注入细节
    base_ip_scale = 0.9
    if has_reference_image:
        base_ip_scale = 1.15
    if character_mode == "image" and has_reference_image:
        base_ip_scale = 1.2
    ip_adapter_scale = base_ip_scale

    generator = None
    if seed is not None:
        device_type = (
            pipe.device.type
            if hasattr(pipe, "device") and hasattr(pipe.device, "type")
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        generator = torch.Generator(device_type).manual_seed(int(seed) & 0xFFFFFFFF)

    pipe_kwargs = dict(
        negative_prompt=neg_prompt or None,
        guidance_scale=req.guidance_scale,
        num_inference_steps=req.steps,
        generator=generator,
    )
    if target_size:
        pipe_kwargs["width"], pipe_kwargs["height"] = target_size
    if reference_image is not None and _ip_adapter_enabled(pipe):
        ip_image = resize_image_to_model(reference_image, target_size)
        pipe_kwargs["ip_adapter_scale"] = ip_adapter_scale
        ip_embeds = None
        if hasattr(pipe, "prepare_ip_adapter_image_embeds"):
            try:
                ip_embeds = pipe.prepare_ip_adapter_image_embeds(
                    ip_image,
                    device=getattr(pipe, "_execution_device", None) or getattr(pipe, "device", None),
                    num_images_per_prompt=pipe_kwargs.get("num_images_per_prompt", 1),
                    do_classifier_free_guidance=(req.guidance_scale or 0) > 1,
                )
            except Exception:
                ip_embeds = None
        if ip_embeds is None:
            try:
                ip_embeds = _encode_ip_adapter_embeds(
                    pipe,
                    ip_image,
                    req.guidance_scale,
                    pipe_kwargs.get("num_images_per_prompt", 1),
                )
            except Exception:
                ip_embeds = None
        if ip_embeds is None:
            raise ValueError("IP-Adapter requires image_embeds but encoding failed.")
        pipe_kwargs["added_cond_kwargs"] = {"image_embeds": ip_embeds}
    with torch.inference_mode():
        result = pipe(prompt, **pipe_kwargs)
        image = result.images[0]
        del result
    _cuda_post_step_cleanup()

    return _image_to_dataurl(image), seed


async def generate_image(req: ImageRequest, res: Resources) -> ImageResponse:
    loop = asyncio.get_running_loop()
    image_base64, seed = await loop.run_in_executor(None, _generate_image_sync, req, res)
    return ImageResponse(image_base64=image_base64, seed=seed)
