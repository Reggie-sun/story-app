from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class Resources:
    pipe: Any = None
    pipe_target_size: Optional[Tuple[int, int]] = None
    active_lora: Optional[str] = None
    lora_scale: float = 1.0


resources = Resources()


def get_resources() -> Resources:
    """FastAPI dependency that hands shared heavy objects to request handlers."""
    return resources
