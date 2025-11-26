import asyncio

from fastapi import APIRouter

from ..models.lora import LoraListResponse, LoraTrainRequest, LoraTrainResponse
from ..services.lora_service import list_loras, train_lora

router = APIRouter(prefix="/lora", tags=["lora"])


@router.post("/train", response_model=LoraTrainResponse)
async def train_lora_route(req: LoraTrainRequest) -> LoraTrainResponse:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, train_lora, req)


@router.get("/list", response_model=LoraListResponse)
async def list_lora_route() -> LoraListResponse:
    return list_loras()
