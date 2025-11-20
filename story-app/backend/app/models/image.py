from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

ControlType = Literal["canny", "openpose", "depth", "lineart"]
Priority = Literal["upload", "text", "balanced"]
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
    use_controlnet: bool = False
    control_type: ControlType = "canny"
    control_strength: float = 1.0
    canny_low: int = 100
    canny_high: int = 200
    character_priority: Priority = "balanced"
    control_image_base64: Optional[str] = None
    character_mode: CharacterMode = "text"


class ImageResponse(BaseModel):
    image_base64: str  # data:image/png;base64,...
    seed: int
