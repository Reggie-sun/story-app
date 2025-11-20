from fastapi import APIRouter

from ..models.story import StoryRequest, StoryResponse
from ..services.story_service import generate_story


router = APIRouter(prefix="/story", tags=["story"])


@router.post("/generate", response_model=StoryResponse)
async def generate_story_route(req: StoryRequest) -> StoryResponse:
    return await generate_story(req)
