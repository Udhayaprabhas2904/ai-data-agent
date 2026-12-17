from typing import Optional

from pydantic import BaseModel, Field

from tools.base import ToolContext
from utils.validators import clamp, require_columns

NAME = "duplicate_detection_tool"
DESCRIPTION = ("Detect duplicate rows (fully identical, or identical on a subset of columns). Read-only. "
               "To REMOVE duplicates use data_cleaning_tool with operation='drop_duplicates'.")


class Args(BaseModel):
    subset: Optional[list[str]] = Field(None, description="Columns that define a duplicate; omit for whole row")
    show_examples: int = Field(5, description="How many duplicated rows to show (0-20)")


def run(ctx: ToolContext, subset=None, show_examples: int = 5) -> dict:
    df = ctx.df
    if subset:
        require_columns(df, subset)
    extra = df.duplicated(subset=subset, keep="first")
    n_extra = int(extra.sum())
    out = {"total_rows": len(df), "duplicate_rows_extra_copies": n_extra,
           "duplicate_pct": round(n_extra / len(df) * 100, 2) if len(df) else 0.0,
           "checked_on": subset or "all columns"}
    if n_extra and show_examples > 0:
        out["examples"] = df[df.duplicated(subset=subset, keep=False)].head(clamp(show_examples, 1, 20))
    return out
