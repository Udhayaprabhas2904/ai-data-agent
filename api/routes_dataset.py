from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile

from config.settings import get_settings
from memory.store import session_store
from schemas.dataset import AlgorithmRequest, CleanRequest, CleanResponse, DatasetProfile, UploadResponse
from services.cleaning_service import run_cleaning
from services.ml_advisor import advise, auto_advise
from services.dataset_service import attach_algorithm_suggestion, create_session_from_upload, get_profile
from utils.errors import AppError
from utils.serialization import jsonable

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...), sheet_name: Optional[str] = Form(None)):
    limit = get_settings().max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)  # read at most limit+1 bytes
    if not file.filename:
        raise AppError("A filename is required.", 422)
    session = create_session_from_upload(content, file.filename, sheet_name)
    attach_algorithm_suggestion(session)  # automatic: no target or algorithm needed from the user
    return UploadResponse(session_id=session.session_id, message="Dataset uploaded successfully.",
                          profile=get_profile(session), algorithm_suggestion=session.algorithm_suggestion)


@router.get("/profile/{session_id}", response_model=DatasetProfile)
def profile(session_id: str):
    return get_profile(session_store.get(session_id))


@router.post("/clean", response_model=CleanResponse)
def clean(req: CleanRequest):
    """Direct cleaning by the user. confirm=false previews; confirm=true applies."""
    session = session_store.get(req.session_id)
    return run_cleaning(session, req.operation, req.columns, req.subset, req.strategy, req.fill_value,
                        req.confirm, require_pending=False)


@router.post("/recommend-algorithm")
def recommend_algorithm(req: AlgorithmRequest):
    """Suggest suitable ML algorithms for the (working) dataset. Read-only."""
    session = session_store.get(req.session_id)
    if not req.target_column and req.task == "auto":  # nothing given -> fully automatic mode
        return jsonable(auto_advise(session.working_df, req.run_benchmark))
    return jsonable(advise(session.working_df, req.target_column, req.task, req.run_benchmark))


@router.get("/suggestion/{session_id}")
def get_suggestion(session_id: str):
    """The automatic suggestion that was made when the file was uploaded."""
    return {"session_id": session_id, "algorithm_suggestion": session_store.get(session_id).algorithm_suggestion}
