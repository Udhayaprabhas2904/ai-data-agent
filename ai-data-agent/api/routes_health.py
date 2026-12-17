from fastapi import APIRouter

from config.settings import get_settings
from schemas.agent import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    s = get_settings()
    return HealthResponse(status="ok", llm_configured=bool(s.groq_api_key), model=s.groq_model)
