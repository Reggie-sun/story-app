from __future__ import annotations

from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    APP_NAME: str = "StoryGen API"
    API_PREFIX: str = "/api"
    CORS_ORIGINS: List[str] = [
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:5176",
        "http://127.0.0.1:5176",
    ]
    # 本地 Ollama，仅在需要时使用（比如多模态 Qwen2.5-VL）
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5-coder:14b"
    OLLAMA_VL_MODEL: Optional[str] = None
    MULTIMODAL_MODEL: Optional[str] = None

    # 远程 DeepSeek Chat，用来替换原来的文本故事模型
    DEEPSEEK_API_BASE: str = "https://api.deepseek.com"
    DEEPSEEK_API_KEY: Optional[str] = None
    DEEPSEEK_MODEL: str = "deepseek-chat"
    HF_TOKEN: Optional[str] = None
    SD_MODEL_PATH: str = "dreamlike-art/dreamlike-diffusion-1.0"
    NO_PROXY: Optional[str] = None
    LORA_DIR: str = "data/loras"


settings = Settings()
