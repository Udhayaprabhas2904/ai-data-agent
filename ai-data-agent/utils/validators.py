"""Reusable input checks. Every tool uses these before touching data."""
import difflib
import re
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from utils.errors import AppError, ToolInputError

SESSION_ID_RE = re.compile(r"^[a-f0-9]{32}$")
CHART_FILE_RE = re.compile(r"^[a-z_]+_[a-f0-9]{8}\.png$")


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_RE.match(session_id or ""):
        raise AppError("Invalid session_id format.", 422)
    return session_id


def resolve_inside(base: Path, *parts: str) -> Path:
    """Resolve a path and guarantee it stays inside `base` (blocks ../ tricks)."""
    base = base.resolve()
    path = base.joinpath(*parts).resolve()
    if path != base and base not in path.parents:
        raise AppError("Access outside the storage directory is not allowed.", 403)
    return path


def require_columns(df: pd.DataFrame, cols) -> list[str]:
    if isinstance(cols, str):
        cols = [cols]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        hints = []
        for m in missing:
            close = difflib.get_close_matches(str(m), [str(c) for c in df.columns], n=2)
            hints.append(f"'{m}'" + (f" (did you mean {close}?)" if close else ""))
        raise ToolInputError(
            f"Column(s) not found: {', '.join(hints)}. Available columns: {list(df.columns)}"
        )
    return list(cols)


def is_numeric_col(s: pd.Series) -> bool:
    return is_numeric_dtype(s) and not is_bool_dtype(s)


def require_numeric(df: pd.DataFrame, cols) -> list[str]:
    cols = require_columns(df, cols)
    bad = [c for c in cols if not is_numeric_col(df[c])]
    if bad:
        raise ToolInputError(f"Column(s) {bad} are not numeric (dtypes: {[str(df[c].dtype) for c in bad]}).")
    return cols


def as_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    require_columns(df, [col])
    if is_numeric_col(df[col]):
        raise ToolInputError(f"Column '{col}' is numeric, not a date column.")
    s = pd.to_datetime(df[col], errors="coerce", format="mixed")
    if s.notna().mean() < 0.5:
        raise ToolInputError(f"Column '{col}' does not look like a date column.")
    return s


def clamp(n: int, lo: int = 1, hi: int = 50) -> int:
    return max(lo, min(int(n), hi))
