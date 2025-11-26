from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

CharacterMode = Literal["text", "image"]


class ImageRequest(BaseModel):
    scene_text: str
    character_blueprint: str
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    guidance_scale: float = 8.0
    steps: int = 36
    enable_canon_mode: bool = False
    character_canon: Optional[dict] = None
    reference_image_base64: Optional[str] = None
    character_mode: CharacterMode = "text"
    lora_name: Optional[str] = None
    lora_scale: float = 0.8


class ImageResponse(BaseModel):
    image_base64: str  # data:image/png;base64,...
    seed: int
