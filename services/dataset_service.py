"""Reading uploaded files safely and creating sessions."""
import io
from pathlib import Path

import pandas as pd

from config.settings import get_settings
from memory.session import Session
from memory.store import session_store
from schemas.dataset import DatasetProfile
import logging

from services.ml_advisor import auto_advise
from services.profiler import build_profile, coerce_dtypes
from utils.errors import AppError
from utils.serialization import jsonable
from utils.validators import resolve_inside

logger = logging.getLogger(__name__)
AUTO_BENCHMARK_MAX_ROWS = 3000  # bigger files get the quick rule-based suggestion only (keeps upload fast)
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}


def read_dataframe(content: bytes, filename: str, sheet_name: str | None = None) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(f"Unsupported file type '{ext}'. Upload a .csv or .xlsx file.", 415)
    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding="latin-1")
        else:
            df = pd.read_excel(io.BytesIO(content), sheet_name=sheet_name or 0, engine="openpyxl")
    except AppError:
        raise
    except Exception as exc:  # corrupt/empty/wrong sheet etc.
        raise AppError(f"Could not read '{filename}': {exc}", 422) from exc
    if df.empty or df.shape[1] == 0:
        raise AppError("The file contains no data.", 422)
    return coerce_dtypes(df)


def create_session_from_upload(content: bytes, filename: str, sheet_name: str | None = None) -> Session:
    settings = get_settings()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise AppError(f"File is larger than {settings.max_upload_mb} MB.", 413)
    df = read_dataframe(content, filename, sheet_name)
    session = session_store.create(Path(filename).name, df)
    # keep the raw uploaded file too (inside the uploads dir only)
    ext = Path(filename).suffix.lower()
    resolve_inside(settings.uploads_dir, f"{session.session_id}{ext}").write_bytes(content)
    return session


def get_profile(session: Session, sample_rows: int = 5) -> DatasetProfile:
    data = jsonable(build_profile(session.working_df, sample_rows))
    return DatasetProfile(session_id=session.session_id, filename=session.filename, **data)


def attach_algorithm_suggestion(session: Session) -> None:
    """Runs automatically after upload. A failure here must never make the upload fail."""
    try:
        df = session.working_df
        session.algorithm_suggestion = jsonable(auto_advise(df, run_benchmark=len(df) <= AUTO_BENCHMARK_MAX_ROWS))
    except Exception:
        logger.exception("Automatic algorithm suggestion failed")
        session.algorithm_suggestion = None
    session_store.persist_history(session)
