from fastapi import APIRouter, Depends
from fastapi import HTTPException, status

from ..deps import Resources, get_resources
from ..models.image import ImageRequest, ImageResponse
from ..services.image_service import generate_image


router = APIRouter(prefix="/image", tags=["image"])


@router.post("/generate", response_model=ImageResponse)
async def generate_image_route(
    req: ImageRequest,
    res: Resources = Depends(get_resources),
) -> ImageResponse:
    try:
        return await generate_image(req, res)
    except ValueError as err:
        # Surface input/usage errors as 400 instead of 500.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
