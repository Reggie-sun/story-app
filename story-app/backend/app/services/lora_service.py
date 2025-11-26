from __future__ import annotations

import base64
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from diffusers import DDPMScheduler, StableDiffusionPipeline, StableDiffusionXLPipeline
from diffusers.models.attention_processor import LoRAAttnProcessor, LoRAAttnProcessor2_0

from ..config import settings
from ..models.lora import LoraItem, LoraListResponse, LoraTrainRequest, LoraTrainResponse


def _ensure_lora_dir() -> Path:
    base = Path(settings.LORA_DIR).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    return base


def _decode_image(data_url: str) -> Image.Image:
    header, _, payload = data_url.partition(",")
    data = payload if _ else header
    img_bytes = base64.b64decode(data)
    from io import BytesIO

    return Image.open(BytesIO(img_bytes)).convert("RGB")


def _image_to_tensor(img: Image.Image, resolution: int) -> torch.Tensor:
    img = img.convert("RGB")
    # 居中裁剪为正方形，避免长宽比被拉伸
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    arr = (np.array(img).astype(np.float32) / 127.5) - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _encode_dataurl(img: Image.Image) -> str:
    from io import BytesIO

    bio = BytesIO()
    img.save(bio, format="PNG")
    return "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode()


def _encode_file_dataurl(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
        return "data:image/png;base64," + base64.b64encode(data).decode()
    except Exception:
        return None


def _preview_placeholder(text: str, size: tuple[int, int] = (512, 512)) -> Image.Image:
    img = Image.new("RGB", size, (240, 240, 240))
    try:
        from PIL import ImageDraw, ImageFont

        draw = ImageDraw.Draw(img)
        msg = text[:60]
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        draw.text((20, size[1] // 2 - 10), msg, fill=(20, 20, 20), font=font)
    except Exception:
        pass
    return img


class _LoraDataset(Dataset):
    def __init__(self, images: List[Image.Image], prompts: List[str], resolution: int):
        self.items = list(zip(images, prompts))
        self.resolution = resolution

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        img, prompt = self.items[idx]
        tensor = _image_to_tensor(img, self.resolution)
        return {"pixel_values": tensor, "prompt": prompt}


def _prepare_lora_attn_processors(unet, rank: int):
    """
    始终使用 PEFT add_adapter 方式注入 LoRA，兼容当前 diffusers 版本。
    """
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("peft 未安装，无法训练 LoRA") from exc

    if getattr(getattr(unet, "config", None), "model_type", None) is None:
        try:
            setattr(unet.config, "model_type", "UNet2DConditionModel")
        except Exception:
            pass

    cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        bias="none",
        init_lora_weights=True,
    )
    peft_unet = get_peft_model(unet, cfg)
    trainable_params = [p for p in peft_unet.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("未找到可训练的 LoRA 参数（PEFT 注入失败）")
    return trainable_params


def _load_training_pipe():
    model_hint = os.getenv("SD_MODEL_PATH", settings.SD_MODEL_PATH)
    token = (
        settings.HF_TOKEN
        or os.getenv("huggingface_token")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HF_TOKEN")
    )
    local_only = Path(model_hint).expanduser().exists()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    pipe: Optional[StableDiffusionPipeline] = None
    # Prefer SDXL if available; fall back to SD1.x
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_hint,
            dtype=dtype,
            use_safetensors=True,
            local_files_only=local_only,
            token=token or None,
        )
    except Exception:
        pipe = None
    if pipe is None:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_hint,
            dtype=dtype,
            use_safetensors=True,
            local_files_only=local_only,
            token=token or None,
        )

    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    try:
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    except Exception:
        pass
    return pipe


def _validate_pipe(pipe):
    # 允许 SD1.x/2.x/XL，具体分支在编码 prompt 时处理。
    if not isinstance(pipe, (StableDiffusionPipeline, StableDiffusionXLPipeline)):
        raise RuntimeError("Unsupported pipeline type for LoRA training.")


def _extract_base_prompt(req: LoraTrainRequest) -> Optional[str]:
    """
    生成用于元数据/前端展示的角色语义提示（caption[0] 或 prompt）。
    """
    base_prompt: Optional[str] = None
    if req.captions:
        try:
            base_prompt = str(req.captions[0])
        except Exception:
            base_prompt = None
    if not base_prompt:
        base_prompt = (req.prompt or "").strip()
    return base_prompt


def _save_metadata(out_dir: Path, req: LoraTrainRequest, trigger: str, preview_file: Optional[Path] = None, created_at: Optional[str] = None):
    base_prompt: Optional[str] = _extract_base_prompt(req)

    meta = {
        "name": req.name,
        "num_steps": req.num_steps,
        "learning_rate": req.learning_rate,
        "rank": req.rank,
        "resolution": getattr(req, "resolution", None),
        "batch_size": req.batch_size,
        "trigger_token": trigger,
        "prompt": base_prompt,
        "created_at": created_at,
    }
    if preview_file is not None:
        meta["preview_file"] = str(preview_file)
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def train_lora(req: LoraTrainRequest) -> LoraTrainResponse:
    lora_root = _ensure_lora_dir()
    out_dir = lora_root / req.name
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # 统一强制训练分辨率为 768，避免前端/请求带来的分辨率差异
    target_res = 768
    try:
        req.resolution = target_res  # 便于后续元数据记录
    except Exception:
        pass

    trigger = f"<{req.name}>"
    created_at = datetime.now(timezone.utc).isoformat()

    # Decode images + save a copy for inspection
    images: List[Image.Image] = []
    for idx, raw in enumerate(req.images):
        img = _decode_image(raw)
        images.append(img)
        try:
            img.save(dataset_dir / f"{idx:03d}.png")
        except Exception:
            pass

    if req.captions:
        prompts = [f"{trigger}, {cap}" for cap in req.captions]
    else:
        prompts = [f"{trigger}, {req.prompt}"] * len(images)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator: Optional[torch.Generator] = None
    if req.seed is not None:
        generator = torch.Generator(device=device).manual_seed(int(req.seed) & 0xFFFFFFFF)
        random.seed(int(req.seed) & 0xFFFFFFFF)

    pipe = _load_training_pipe()
    _validate_pipe(pipe)
    pipe.unet.train()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    if isinstance(pipe, StableDiffusionXLPipeline) and hasattr(pipe, "text_encoder_2"):
        pipe.text_encoder_2.eval()

    # Freeze base weights
    for param in pipe.unet.parameters():
        param.requires_grad_(False)
    for param in pipe.vae.parameters():
        param.requires_grad_(False)
    for param in pipe.text_encoder.parameters():
        param.requires_grad_(False)
    if isinstance(pipe, StableDiffusionXLPipeline) and hasattr(pipe, "text_encoder_2"):
        for param in pipe.text_encoder_2.parameters():
            param.requires_grad_(False)

    lora_layers = _prepare_lora_attn_processors(pipe.unet, rank=req.rank)
    # 提升数值稳定性：LoRA 权重用 fp32 训练
    for p in lora_layers:
        p.data = p.data.to(torch.float32)
        p.grad = None
    optimizer = torch.optim.AdamW(lora_layers, lr=req.learning_rate)
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    dataset = _LoraDataset(images, prompts, resolution=target_res)
    dataloader = DataLoader(dataset, batch_size=req.batch_size, shuffle=True, drop_last=False)

    total_steps = req.num_steps
    completed = 0
    last_loss: Optional[float] = None
    while completed < total_steps:
        for batch in dataloader:
            if completed >= total_steps:
                break
            # 按 VAE dtype 送入，避免编码精度损失
            pixel_values = batch["pixel_values"].to(device=device, dtype=getattr(pipe.vae, "dtype", pipe.unet.dtype))
            if isinstance(pipe, StableDiffusionXLPipeline):
                enc = pipe.encode_prompt(
                    batch["prompt"],
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                prompt_embeds = None
                pooled = None
                if isinstance(enc, dict):
                    prompt_embeds = enc.get("prompt_embeds")
                    pooled = enc.get("pooled_prompt_embeds")
                elif isinstance(enc, tuple):
                    prompt_embeds = enc[0] if len(enc) > 0 else None
                    pooled = enc[1] if len(enc) > 1 else None
                else:
                    prompt_embeds = enc
                if prompt_embeds is None:
                    raise RuntimeError("encode_prompt did not return embeddings")

                proj_dim = None
                te2_cfg = getattr(getattr(pipe, "text_encoder_2", None), "config", None)
                if te2_cfg is not None:
                    proj_dim = getattr(te2_cfg, "projection_dim", None) or getattr(te2_cfg, "hidden_size", None)
                if proj_dim is None:
                    proj_dim = 1280
                if pooled is None:
                    pooled = torch.zeros(
                        (prompt_embeds.shape[0], proj_dim),
                        device=device,
                        dtype=prompt_embeds.dtype,
                    )
                try:
                    time_ids = pipe._get_add_time_ids(
                        (target_res, target_res),
                        (target_res, target_res),
                        dtype=prompt_embeds.dtype,
                        device=device,
                    )
                except Exception:
                    # fallback: zeros with expected shape (batch, 6) for SDXL
                    time_ids = torch.zeros(
                        (prompt_embeds.shape[0], 6),
                        device=device,
                        dtype=prompt_embeds.dtype,
                    )
                added_cond = {"time_ids": time_ids, "text_embeds": pooled}
                encoder_hidden_states = prompt_embeds
            else:
                text_inputs = pipe.tokenizer(
                    batch["prompt"],
                    padding="max_length",
                    truncation=True,
                    max_length=pipe.tokenizer.model_max_length,
                    return_tensors="pt",
                )
                encoder_hidden_states = pipe.text_encoder(
                    text_inputs.input_ids.to(device)
                )[0]
                added_cond = None

            latents = pipe.vae.encode(pixel_values).latent_dist.sample(generator=generator)
            scaling = getattr(getattr(pipe, "vae", None), "config", None)
            scaling = getattr(scaling, "scaling_factor", None)
            if scaling is None:
                scaling = 0.18215
            latents = latents * float(scaling)
            try:
                noise = torch.randn_like(latents, generator=generator)
            except TypeError:
                # 兼容旧版 torch 无 generator 参数
                noise = torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            unet_out = pipe.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond,
            )
            model_pred = unet_out.sample if hasattr(unet_out, "sample") else unet_out
            if noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                target = noise
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            completed += 1
            last_loss = float(loss.detach().cpu().item())
            if completed >= total_steps:
                break

    save_dir = out_dir / "weights"
    save_dir.mkdir(exist_ok=True, parents=True)
    # 保存为 diffusers 兼容的 LoRA 权重（仅注意力 LoRA 层）
    pipe.unet.save_attn_procs(str(save_dir))

    # quick preview
    preview_image_b64: Optional[str] = None
    preview_path: Optional[Path] = None
    try:
        pipe.unet.eval()
        preview_prompt = f"{trigger}, {req.prompt}" if req.prompt else trigger
        with torch.inference_mode():
            sample = pipe(
                preview_prompt,
                num_inference_steps=14,
                guidance_scale=7.0,
                generator=generator,
            ).images[0]
        preview_image_b64 = _encode_dataurl(sample)
        try:
            preview_path = out_dir / "preview.png"
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            sample.save(preview_path)
        except Exception:
            preview_path = None
    except Exception:
        preview_image_b64 = None

    # fallback: 如果预览生成失败，存一个占位图，保证前端可见
    if preview_image_b64 is None or preview_path is None or not (preview_path.exists() if preview_path else False):
        placeholder = _preview_placeholder(trigger)
        preview_image_b64 = _encode_dataurl(placeholder)
        try:
            preview_path = out_dir / "preview.png"
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            placeholder.save(preview_path)
        except Exception:
            preview_path = None

    try:
        pipe.to("cpu", dtype=torch.float32)
    except Exception:
        pass
    del pipe
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

    message = "LoRA training finished"
    if last_loss is not None:
        message += f" (final loss {last_loss:.4f})"

    _save_metadata(out_dir, req, trigger, preview_file=preview_path, created_at=created_at)
    base_prompt = _extract_base_prompt(req)

    return LoraTrainResponse(
        name=req.name,
        path=str(save_dir),
        steps=completed,
        preview_image_base64=preview_image_b64,
        message=message,
        trigger_token=trigger,
        prompt=base_prompt,
        created_at=created_at,
    )


def list_loras() -> LoraListResponse:
    base = _ensure_lora_dir()
    items: List[LoraItem] = []
    if base.exists():
        for child in base.iterdir():
            if not child.is_dir():
                continue
            weight_dir = child / "weights"
            if not weight_dir.exists():
                continue
            trigger_token = None
            preview_b64 = None
            meta_path = child / "metadata.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text())
                    trigger_token = meta.get("trigger_token")
                    prompt = meta.get("prompt")
                    created_at = meta.get("created_at")
                    preview_hint = meta.get("preview_file")
                    if preview_hint:
                        preview_path = Path(preview_hint)
                        if not preview_path.is_absolute():
                            preview_path = child / preview_path
                        preview_b64 = _encode_file_dataurl(preview_path)
                except Exception:
                    pass
            if preview_b64 is None:
                # fallback: look for preview.png under lora dir
                preview_path = child / "preview.png"
                preview_b64 = _encode_file_dataurl(preview_path)
            if preview_b64 is None:
                # 如果依然没有，生成占位图并保存，保证前端可见
                placeholder = _preview_placeholder(trigger_token or f"<{child.name}>")
                preview_b64 = _encode_dataurl(placeholder)
                try:
                    preview_path = child / "preview.png"
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    placeholder.save(preview_path)
                except Exception:
                    pass
            items.append(
                LoraItem(
                    name=child.name,
                    path=str(weight_dir),
                    trigger_token=trigger_token,
                    preview_image_base64=preview_b64,
                    prompt=prompt,
                    created_at=created_at,
                )
            )
    return LoraListResponse(items=items)
