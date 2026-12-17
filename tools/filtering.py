from typing import Any, Literal, Optional, Union

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from pydantic import BaseModel, Field

from tools.base import ToolContext
from utils.errors import ToolInputError
from utils.validators import clamp, is_numeric_col, require_columns

NAME = "dataset_filter_tool"
DESCRIPTION = ("Filter rows with structured conditions (column, operator, value), e.g. region == 'North' AND "
               "revenue > 500. Returns the match count, a preview and numeric averages of the matching rows. "
               "Read-only (does not change the dataset). Text comparisons are case-insensitive.")

Scalar = Union[str, int, float, bool]


class Condition(BaseModel):
    column: str
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "contains", "in", "not_in", "is_null", "not_null"]
    value: Optional[Union[Scalar, list[Scalar]]] = None


class Args(BaseModel):
    conditions: list[Condition] = Field(..., min_length=1)
    logic: Literal["and", "or"] = "and"
    return_columns: Optional[list[str]] = Field(None, description="Columns to show in the preview")
    sort_by: Optional[str] = None
    ascending: bool = False
    limit: int = Field(10, description="Preview rows (1-50)")


def _cast(s: pd.Series, v):
    if is_datetime64_any_dtype(s):
        try:
            return pd.to_datetime(v)
        except Exception as exc:
            raise ToolInputError(f"'{v}' is not a valid date for column '{s.name}'.") from exc
    if is_numeric_col(s):
        try:
            return float(v)
        except (TypeError, ValueError) as exc:
            raise ToolInputError(f"'{v}' is not numeric but column '{s.name}' is.") from exc
    return str(v)


def _mask(df: pd.DataFrame, c: Condition) -> pd.Series:
    require_columns(df, [c.column])
    s, op = df[c.column], c.operator
    if op == "is_null":
        return s.isna()
    if op == "not_null":
        return s.notna()
    if c.value is None:
        raise ToolInputError(f"A value is required for operator '{op}'.")
    textual = not (is_numeric_col(s) or is_datetime64_any_dtype(s))
    norm = (lambda x: x.astype(str).str.strip().str.lower()) if textual else (lambda x: x)
    if op == "contains":
        return s.astype(str).str.contains(str(c.value), case=False, regex=False, na=False)
    if op in ("in", "not_in"):
        vals = c.value if isinstance(c.value, list) else [c.value]
        vals = [_cast(s, v).strip().lower() if textual else _cast(s, v) for v in vals]
        m = norm(s).isin(vals)
        return m if op == "in" else ~m
    v = _cast(s, c.value)
    v = v.strip().lower() if textual else v
    left = norm(s)
    return {"==": left == v, "!=": left != v, ">": left > v, ">=": left >= v, "<": left < v, "<=": left <= v}[op]


def run(ctx: ToolContext, conditions, logic: str = "and", return_columns=None, sort_by=None,
        ascending: bool = False, limit: int = 10) -> dict:
    df = ctx.df
    masks = [_mask(df, Condition.model_validate(c)) for c in conditions]
    mask = masks[0]
    for m in masks[1:]:
        mask = (mask & m) if logic == "and" else (mask | m)
    sub = df[mask.fillna(False)]
    if sort_by:
        require_columns(df, [sort_by])
        sub = sub.sort_values(sort_by, ascending=ascending)
    show = require_columns(df, return_columns) if return_columns else list(df.columns)
    num = [c for c in sub.columns if is_numeric_col(sub[c])][:8]
    return {"matched_rows": len(sub), "total_rows": len(df),
            "matched_pct": round(len(sub) / len(df) * 100, 2) if len(df) else 0.0,
            "numeric_means_of_matches": sub[num].mean().to_dict() if len(sub) and num else {},
            "preview": sub[show].head(clamp(limit, 1, 50))}
