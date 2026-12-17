from fastapi import APIRouter
from fastapi.responses import FileResponse

from agent.runner import run_agent
from config.settings import get_settings
from memory.store import session_store
from schemas.agent import AnalyzeRequest, AnalyzeResponse, HistoryResponse
from utils.errors import AppError
from utils.validators import CHART_FILE_RE, resolve_inside, validate_session_id

router = APIRouter(tags=["agent"])


@router.post("/agent/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    session = session_store.get(req.session_id)
    return run_agent(session, req.question)


@router.get("/agent/history/{session_id}", response_model=HistoryResponse)
def history(session_id: str):
    session = session_store.get(session_id)
    return HistoryResponse(session_id=session_id, messages=session.messages,
                           pending_cleaning=session.pending_cleaning)


@router.get("/charts/{session_id}/{filename}")
def get_chart(session_id: str, filename: str):
    validate_session_id(session_id)
    if not CHART_FILE_RE.match(filename):
        raise AppError("Invalid chart filename.", 422)
    path = resolve_inside(get_settings().charts_dir, session_id, filename)
    if not path.is_file():
        raise AppError("Chart not found.", 404)
    return FileResponse(path, media_type="image/png")
