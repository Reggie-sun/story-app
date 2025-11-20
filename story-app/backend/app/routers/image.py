from fastapi import APIRouter, Depends

from ..deps import Resources, get_resources
from ..models.image import ImageRequest, ImageResponse
from ..services.image_service import generate_image


router = APIRouter(prefix="/image", tags=["image"])


@router.post("/generate", response_model=ImageResponse)
async def generate_image_route(
    req: ImageRequest,
    res: Resources = Depends(get_resources),
) -> ImageResponse:
    return await generate_image(req, res)
