from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: Literal["numeric", "categorical", "datetime"]
    missing: int
    missing_pct: float
    unique: int


class DatasetProfile(BaseModel):
    session_id: str
    filename: str
    rows: int
    columns: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    column_details: list[ColumnProfile]
    total_missing_cells: int
    duplicate_rows: int
    sample: list[dict[str, Any]]


class UploadResponse(BaseModel):
    session_id: str
    message: str
    profile: DatasetProfile
    algorithm_suggestion: Optional[dict[str, Any]] = Field(
        None, description="Automatic ML algorithm suggestion made at upload time (no input needed)")


class CleanRequest(BaseModel):
    session_id: str
    operation: Literal["drop_duplicates", "fill_missing", "drop_missing_rows", "drop_columns", "reset_to_original"]
    columns: Optional[list[str]] = None
    subset: Optional[list[str]] = None
    strategy: Optional[Literal["mean", "median", "mode", "constant"]] = None
    fill_value: Optional[str | float | int] = None
    confirm: bool = Field(False, description="false = preview only; true = apply the change")


class CleanResponse(BaseModel):
    status: Literal["preview", "applied"]
    requires_confirmation: bool
    operation: str
    description: str
    rows_before: int
    rows_after: int
    details: dict[str, Any]
    message: str


class AlgorithmRequest(BaseModel):
    session_id: str
    target_column: Optional[str] = None
    task: Literal["auto", "classification", "regression", "clustering", "forecasting"] = "auto"
    run_benchmark: bool = True
