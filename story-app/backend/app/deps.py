from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class Resources:
    pipe: Any = None
    pipe_target_size: Optional[Tuple[int, int]] = None
    controlnet_cache: Dict[str, Any] = field(default_factory=dict)


resources = Resources()


def get_resources() -> Resources:
    """FastAPI dependency that hands shared heavy objects to request handlers."""
    return resources
