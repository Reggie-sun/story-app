from __future__ import annotations

import asyncio
import base64
import gc
import os
import random
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..config import settings
from ..deps import Resources
from ..models.image import ControlType, ImageRequest, ImageResponse

# Environment knobs should be set before importing torch/diffusers
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface"))

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None

try:
    from controlnet_aux import LineartDetector, OpenposeDetector, ZoeDetector
except Exception:  # pragma: no cover - optional dependency
    LineartDetector = OpenposeDetector = ZoeDetector = None

from diffusers import (
    AutoPipelineForText2Image,
    ControlNetModel,
    DiffusionPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionPipeline,
    StableDiffusionXLControlNetPipeline,
)
try:
    from diffusers import StableDiffusionPipeline as LegacyStableDiffusionPipeline
except Exception:  # pragma: no cover
    LegacyStableDiffusionPipeline = None
try:
    from diffusers import StableDiffusionXLPipeline
except Exception:  # pragma: no cover
    StableDiffusionXLPipeline = None
import torch


QUALITY_PREFIX = "masterpiece, best quality, highly detailed, vibrant lighting, cinematic"
CHARACTER_ENFORCEMENT = (
    "Same character every image, consistent facial proportions, symmetrical eyes, natural anatomy, five fingers per hand, no extra limbs."
)
DEFAULT_NEGATIVE_PROMPT = (
    "low quality, worst quality, bad anatomy, deformed, disfigured, mutated hands, extra limbs, duplicate person, more than one character, off-model, doll-like face, watermark, text, signature, out of frame"
)
COMPOSITION_HINT = (
    "Wide cinematic establishing shot, panoramic framing that captures the entire scene, consistent environment across every page"
)
DETAIL_MAXIMIZER_HINT = (
    "Depict every key action, object, and environmental detail from the scene so the illustration reflects the full story moment"
)
FRONT_VIEW_HINT = (
    "Character faces the camera; keep the face and eyes visible (no back view, no over-the-shoulder only, no character facing away)"
)
CONTROLNET_DEFAULT_PATH = Path("/home/reggie/ComfyUI/models/controlnet/controlnet-sdxl-canny.safetensors")
# IP-Adapter 默认使用官方仓库，若要自定义可通过环境变量覆盖：
# IP_ADAPTER_REPO, IP_ADAPTER_SUBFOLDER, IP_ADAPTER_WEIGHT, IP_ADAPTER_IMAGE_ENCODER_FOLDER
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


def _require(module, message: str):
    if module is None:
        raise RuntimeError(message)


def _optimize_pipe_memory(pipe):
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass
    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass
    try:
        pipe.enable_xformers_memory_efficient_attention()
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


def canny_edges(img: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    _require(cv2, "ControlNet Canny requires opencv-python installed")
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(edges)


def openpose_map(img: Image.Image) -> Image.Image:
    global _OPENPOSE_DETECTOR
    _require(OpenposeDetector, "ControlNet OpenPose requires controlnet-aux")
    if _OPENPOSE_DETECTOR is None:
        _OPENPOSE_DETECTOR = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
    return _OPENPOSE_DETECTOR(img)


def depth_map(img: Image.Image) -> Image.Image:
    global _DEPTH_DETECTOR
    _require(ZoeDetector, "ControlNet Depth requires controlnet-aux")
    if _DEPTH_DETECTOR is None:
        _DEPTH_DETECTOR = ZoeDetector.from_pretrained("lllyasviel/Annotators")
    return _DEPTH_DETECTOR(img)


def lineart_map(img: Image.Image) -> Image.Image:
    global _LINEART_DETECTOR
    _require(LineartDetector, "ControlNet Lineart requires controlnet-aux")
    if _LINEART_DETECTOR is None:
        _LINEART_DETECTOR = LineartDetector.from_pretrained("lllyasviel/Annotators")
    return _LINEART_DETECTOR(img)


def preprocess_reference_image(img: Image.Image, target: int = 768) -> Image.Image:
    """
    Normalize reference uploads for IP-Adapter + ControlNet:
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


def load_controlnet_for_base(base_pipe, control_type: str = "canny", token: Optional[str] = None):
    control_type = control_type.lower()
    is_xl = is_sdxl_pipe(base_pipe)
    model_map_xl = {
        "canny": "diffusers/controlnet-canny-sdxl-1.0",
        "openpose": "diffusers/controlnet-openpose-sdxl-1.0",
        "depth": "diffusers/controlnet-depth-sdxl-1.0",
        "lineart": "diffusers/controlnet-lineart-sdxl-1.0",
    }
    model_map_15 = {
        "canny": "lllyasviel/sd-controlnet-canny",
        "openpose": "lllyasviel/sd-controlnet-openpose",
        "depth": "lllyasviel/sd-controlnet-depth",
        "lineart": "lllyasviel/sd-controlnet-lineart",
    }

    override_candidates = [
        os.getenv(f"CONTROLNET_{control_type.upper()}_PATH"),
        os.getenv("CONTROLNET_MODEL_PATH"),
        str(CONTROLNET_DEFAULT_PATH),
    ]
    override_path = None
    override_error: Optional[Exception] = None
    for candidate in override_candidates:
        if not candidate:
            continue
        candidate_path = Path(candidate).expanduser()
        if not candidate_path.exists():
            continue
        override_path = candidate_path
        break

    model_id = (model_map_xl if is_xl else model_map_15).get(control_type)

    if override_path is not None:
        try:
            if override_path.is_file():
                # Local single-file checkpoint (e.g., .safetensors) — keep it offline.
                controlnet = ControlNetModel.from_single_file(
                    str(override_path),
                    dtype=torch.float16,
                    local_files_only=True,
                )
            else:
                controlnet = ControlNetModel.from_pretrained(
                    str(override_path),
                    torch_dtype=torch.float16,
                    local_files_only=True,
                )
            model_id = str(override_path)
        except Exception as exc:
            override_error = exc
            controlnet = None
    else:
        controlnet = None

    if controlnet is None:
        if model_id is None:
            raise ValueError(f"Unsupported control_type: {control_type}")
        try:
            controlnet = ControlNetModel.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                use_auth_token=token,
            )
        except Exception as exc:
            if override_error is not None:
                raise RuntimeError(
                    "Unable to load ControlNet. Both custom path and default models failed."
                ) from override_error
            raise exc

    if is_xl:
        pipe = StableDiffusionXLControlNetPipeline(
            vae=base_pipe.vae,
            text_encoder=base_pipe.text_encoder,
            text_encoder_2=getattr(base_pipe, "text_encoder_2", None),
            tokenizer=base_pipe.tokenizer,
            tokenizer_2=getattr(base_pipe, "tokenizer_2", None),
            unet=base_pipe.unet,
            controlnet=controlnet,
            scheduler=base_pipe.scheduler,
            feature_extractor=getattr(base_pipe, "feature_extractor", None),
            image_encoder=getattr(base_pipe, "image_encoder", None),
        )
    else:
        pipe = StableDiffusionControlNetPipeline(
            vae=base_pipe.vae,
            text_encoder=base_pipe.text_encoder,
            tokenizer=base_pipe.tokenizer,
            unet=base_pipe.unet,
            controlnet=controlnet,
            scheduler=base_pipe.scheduler,
            safety_checker=getattr(base_pipe, "safety_checker", None),
            feature_extractor=getattr(base_pipe, "feature_extractor", None),
        )

    if hasattr(base_pipe, "_execution_device"):
        target_device = getattr(base_pipe, "_execution_device", None)
        if target_device is not None:
            try:
                pipe = pipe.to(target_device)
            except RuntimeError as exc:
                # GPU 显存不够时，自动退回 CPU，宁可慢一点也不要直接报错中断。
                msg = str(exc).lower()
                if "cuda out of memory" in msg or "not enough memory" in msg:
                    print("ControlNet pipe CUDA OOM, falling back to CPU.")
                    pipe = pipe.to("cpu")
                else:
                    raise

    _optimize_pipe_memory(pipe)
    _maybe_load_ip_adapter(pipe)
    try:
        if os.getenv("SD_CPU_OFFLOAD", "0").lower() in {"1", "true", "yes"}:
            pipe.enable_model_cpu_offload()
    except Exception:
        pass

    return pipe, model_id


def prepare_control_image(
    pil_image: Image.Image,
    control_type: str,
    canny_low: int = 100,
    canny_high: int = 200,
) -> Image.Image:
    ct = control_type.lower()
    if ct == "canny":
        return canny_edges(pil_image, canny_low, canny_high)
    if ct == "openpose":
        return openpose_map(pil_image)
    if ct == "depth":
        return depth_map(pil_image)
    if ct == "lineart":
        return lineart_map(pil_image)
    raise ValueError(f"Unsupported control_type: {control_type}")


def generate_with_controlnet(
    pipe_with_cn,
    prompt: str,
    negative_prompt: str,
    control_image: Image.Image,
    seed: int,
    steps: int = 30,
    guidance_scale: float = 6.0,
    width: Optional[int] = None,
    height: Optional[int] = None,
    controlnet_conditioning_scale: float = 1.0,
    ip_adapter_image: Optional[Image.Image] = None,
    ip_adapter_scale: float = 0.7,
):
    device_type = (
        pipe_with_cn.device.type
        if hasattr(pipe_with_cn, "device") and hasattr(pipe_with_cn.device, "type")
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    generator = torch.Generator(device_type).manual_seed(int(seed) & 0xFFFFFFFF)
    kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        image=control_image,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        controlnet_conditioning_scale=controlnet_conditioning_scale,
    )
    if ip_adapter_image is not None:
        kwargs["ip_adapter_image"] = ip_adapter_image
        kwargs["ip_adapter_scale"] = ip_adapter_scale
    if width is not None and height is not None:
        kwargs.update(width=width, height=height)
    with torch.inference_mode():
        result = pipe_with_cn(**kwargs)
        image = result.images[0]
        del result
    _cuda_post_step_cleanup()
    return image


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


def load_sd_pipe():
    model_hint = os.getenv("SD_MODEL_PATH", settings.SD_MODEL_PATH)
    model_path = Path(model_hint).expanduser()
    token = (
        settings.HF_TOKEN
        or os.getenv("huggingface_token")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HF_TOKEN")
    )

    if model_path.is_file() and model_path.suffix in {".safetensors", ".ckpt"}:
        loader_cls = next(
            (
                cls
                for cls in (
                    StableDiffusionXLPipeline,
                    StableDiffusionPipeline,
                    DiffusionPipeline,
                    LegacyStableDiffusionPipeline,
                )
                if cls is not None and hasattr(cls, "from_single_file")
            ),
            None,
        )
        if loader_cls is None:
            raise RuntimeError(
                "Current diffusers version does not support from_single_file."
            )
        pipe = loader_cls.from_single_file(
            str(model_path),
            torch_dtype=torch.float16,
            local_files_only=True,
            use_safetensors=True,
        )
    else:
        local_only = model_path.exists()
        model_id = str(model_path) if local_only else settings.SD_MODEL_PATH
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            dtype=torch.float16,
            use_auth_token=token or None,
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


def compose_image_prompt(
    scene_text: str,
    character_blueprint: str,
    use_controlnet: bool = False,
    character_priority: str = "balanced",
    canon: Optional[Dict] = None,
    canon_enabled: bool = False,
) -> str:
    blueprint = (character_blueprint or scene_text or "").strip()
    if not blueprint:
        blueprint = scene_text or ""
    character_desc = blueprint or "same hero across all pages, consistent appearance"

    if use_controlnet and character_priority == "upload":
        character_hint = (
            "Treat the uploaded image as the primary source of truth for the character's identity. "
            "Keep face, armor, colors, and proportions as close as possible to the reference image. "
            "Use the story text mainly for pose, action, and the surrounding environment."
        )
        blueprint_part = (
            f"Character design: {character_desc}. Appearance must closely match the uploaded reference."
        )
    elif use_controlnet and character_priority == "text":
        character_hint = (
            "Create the character from the textual description while using the reference image only for rough pose or layout cues."
        )
        blueprint_part = f"Text-based character design: {character_desc}"
    else:
        character_hint = (
            "Blend the uploaded reference details with the textual description, keeping facial identity consistent "
            "while still covering the full scene and action."
        )
        blueprint_part = f"Character reference: ({character_desc})"

    canon_bits = ""
    if canon_enabled and canon:
        canon_bits = (
            f"Allowed visual traits only: {canon_to_visual_snippet(canon)}. Do not add any other physical traits."
        )
    canon_bits = ((canon_bits + " ") if canon_bits else "") + "Single character only. No extra people."

    return (
        f"{QUALITY_PREFIX}. {COMPOSITION_HINT}. {FRONT_VIEW_HINT}. {blueprint_part}. {character_hint} "
        f"{CHARACTER_ENFORCEMENT} {DETAIL_MAXIMIZER_HINT}. {canon_bits} "
        f"Scene focus: {scene_text}. Keep the protagonist central while covering the full described context."
    )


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


def _ensure_controlnet_pipe(res: Resources, control_type: ControlType):
    cached = res.controlnet_cache.get(control_type)
    if cached is not None:
        return cached
    base_pipe = _ensure_base_pipe(res)
    pipe, model_id = load_controlnet_for_base(
        base_pipe=base_pipe,
        control_type=control_type,
        token=settings.HF_TOKEN,
    )
    res.controlnet_cache[control_type] = pipe
    return pipe


def _fake_render_png(text: str, size: Tuple[int, int] = (768, 512)) -> Image.Image:
    img = Image.new("RGB", size, (240, 240, 240))
    try:
        draw = ImageDraw.Draw(img)
        snippet = text[:50] + ("..." if len(text) > 50 else "")
        draw.text((24, 24), snippet, fill=(20, 20, 20))
    except Exception:
        pass
    return img


def _generate_image_sync(req: ImageRequest, res: Resources) -> Tuple[str, int]:
    try:
        pipe = _ensure_base_pipe(res)
    except Exception:
        image = _fake_render_png(req.scene_text)
        seed = req.seed if req.seed is not None else 0
        return _image_to_dataurl(image), seed

    seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
    target_size = res.pipe_target_size or infer_pipeline_target_size(pipe)

    character_mode = (getattr(req, "character_mode", "text") or "text").lower()
    reference_image: Optional[Image.Image] = None
    if req.control_image_base64:
        try:
            raw_ref = _decode_base64_image(req.control_image_base64)
            reference_image = preprocess_reference_image(raw_ref)
        except Exception:
            reference_image = None

    has_reference_image = reference_image is not None
    if character_mode == "image":
        req.character_priority = "upload"
    elif character_mode == "text" and req.character_priority == "upload":
        req.character_priority = "text"

    canon_enabled = (
        character_mode == "text"
        and req.enable_canon_mode
        and bool(req.character_canon)
        and reference_image is None
    )
    prompt = compose_image_prompt(
        req.scene_text,
        req.character_blueprint,
        use_controlnet=req.use_controlnet,
        character_priority=req.character_priority,
        canon=req.character_canon if canon_enabled else None,
        canon_enabled=canon_enabled,
    )
    neg_prompt = _build_negative_prompt_for_mode(req, character_mode, has_reference_image)

    # 图片模式下：放大 IP-Adapter 的权重，让外貌更“按图说话”
    base_ip_scale = 0.7
    ip_adapter_scale = base_ip_scale
    if character_mode == "image" and has_reference_image:
        ip_adapter_scale = 1.1

    if req.use_controlnet and reference_image is not None:
        control_image = resize_image_to_model(reference_image, target_size)
        control_map = prepare_control_image(
            control_image,
            req.control_type,
            canny_low=req.canny_low,
            canny_high=req.canny_high,
        )
        control_map = resize_image_to_model(control_map, target_size)
        controlnet_pipe = _ensure_controlnet_pipe(res, req.control_type)
        # 保持与权重一致的半精度，防止 Float/Half 混用
        try:
            controlnet_pipe.to(dtype=torch.float16)
        except Exception:
            pass
        ip_ready_cn = _ip_adapter_enabled(controlnet_pipe)
        width = height = None
        if target_size:
            width, height = target_size
        image = generate_with_controlnet(
            controlnet_pipe,
            prompt,
            neg_prompt,
            control_map,
            seed,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            width=width,
            height=height,
            controlnet_conditioning_scale=float(np.clip(req.control_strength, 0.5, 1.5)),
            ip_adapter_image=reference_image if ip_ready_cn else None,
            ip_adapter_scale=ip_adapter_scale,
        )
    else:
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
            pipe_kwargs["ip_adapter_image"] = reference_image
            pipe_kwargs["ip_adapter_scale"] = ip_adapter_scale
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
