from typing import Optional

from pydantic import BaseModel, Field

from tools.base import ToolContext
from utils.validators import require_columns

NAME = "missing_value_tool"
DESCRIPTION = ("Analyze missing (null/NaN) values per column: count and percentage, plus how many rows have at "
               "least one missing value. Read-only; it never changes data.")


class Args(BaseModel):
    columns: Optional[list[str]] = Field(None, description="Columns to check; omit for all columns")


def run(ctx: ToolContext, columns=None) -> dict:
    df = ctx.df
    cols = require_columns(df, columns) if columns else list(df.columns)
    n = len(df)
    per_col = {c: {"missing": int(df[c].isna().sum()), "missing_pct": round(df[c].isna().mean() * 100, 2)}
               for c in cols}
    with_missing = {c: v for c, v in per_col.items() if v["missing"] > 0}
    return {"total_rows": n, "columns_checked": len(cols),
            "columns_with_missing": with_missing,
            "rows_with_any_missing": int(df[cols].isna().any(axis=1).sum()),
            "total_missing_cells": sum(v["missing"] for v in per_col.values())}
