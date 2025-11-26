from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, ValidationInfo, field_validator


class LoraTrainRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80, description="LoRA 名称（用于保存文件夹）")
    prompt: str = Field(..., min_length=2, description="训练提示词/触发词，比如 'a portrait of <name>'")
    images: List[str] = Field(..., min_length=1, description="数据集图片，base64 data URL 列表")
    captions: Optional[List[str]] = Field(
        None,
        description="可选：与 images 对齐的逐张 caption；未提供时使用 prompt",
    )
    resolution: int = Field(1024, ge=256, le=1024)
    num_steps: int = Field(160, ge=10, le=2000)
    learning_rate: float = Field(1e-4, gt=0, le=1e-2)
    rank: int = Field(8, ge=2, le=64)
    batch_size: int = Field(1, ge=1, le=8)
    seed: Optional[int] = None

    @field_validator("captions")
    @classmethod
    def _validate_captions(cls, v, info: ValidationInfo):
        if v is None:
            return v
        images = info.data.get("images") if info and info.data else None
        if images is not None and len(v) != len(images):
            raise ValueError("captions length must match images length")
        return v


class LoraTrainResponse(BaseModel):
    name: str
    path: str
    steps: int
    preview_image_base64: Optional[str] = None
    message: str
    trigger_token: str
    prompt: Optional[str] = None
    created_at: Optional[str] = None


class LoraItem(BaseModel):
    name: str
    path: str
    trigger_token: Optional[str] = None
    preview_image_base64: Optional[str] = None
    prompt: Optional[str] = None
    created_at: Optional[str] = None


class LoraListResponse(BaseModel):
    items: List[LoraItem]
