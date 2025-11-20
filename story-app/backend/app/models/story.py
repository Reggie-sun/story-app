from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class StoryRequest(BaseModel):
    character_name: str = Field(..., description="主角姓名")
    input_text: str = Field(..., description="用户故事设定与内容")
    num_pages: int = Field(6, ge=2, le=10)
    target_words: int = Field(120, ge=60, le=220)
    character_image_base64: Optional[str] = Field(
        None,
        description="可选：角色参考图的 base64（data URL 或纯 base64）",
    )
    enable_canon_mode: bool = False
    character_canon: Optional[Dict] = None


class StoryPage(BaseModel):
    page: int
    text: str


class StoryResponse(BaseModel):
    pages: List[StoryPage]
    raw: str
    image_blueprint: Optional[str] = None
    appearance_refs: Optional[Dict[str, List[str]]] = None
