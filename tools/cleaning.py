from typing import Literal, Optional

from pydantic import BaseModel, Field

from services.cleaning_service import run_cleaning
from tools.base import ToolContext

NAME = "data_cleaning_tool"
DESCRIPTION = (
    "Clean the WORKING copy of the dataset (the original upload is always preserved). Operations: "
    "drop_duplicates, fill_missing (needs strategy), drop_missing_rows, drop_columns, reset_to_original. "
    "SAFETY: first call with confirm=false to get a PREVIEW, tell the user what will change, and ask for "
    "confirmation. Only after the USER confirms in a later message, call again with the SAME parameters and "
    "confirm=true. Never set confirm=true on your own.")


class Args(BaseModel):
    operation: Literal["drop_duplicates", "fill_missing", "drop_missing_rows", "drop_columns", "reset_to_original"]
    columns: Optional[list[str]] = Field(None, description="Target columns (fill_missing / drop_columns)")
    subset: Optional[list[str]] = Field(None, description="Columns used to find duplicates / missing rows")
    strategy: Optional[Literal["mean", "median", "mode", "constant"]] = Field(None, description="For fill_missing")
    fill_value: Optional[str | float | int] = Field(None, description="For strategy='constant'")
    confirm: bool = Field(False, description="false = preview only, true = apply (only after user confirmed)")


def run(ctx: ToolContext, operation, columns=None, subset=None, strategy=None, fill_value=None,
        confirm: bool = False) -> dict:
    result = run_cleaning(ctx.session, operation, columns, subset, strategy, fill_value, confirm, require_pending=True)
    result["outcome"] = result.pop("status")  # 'preview' or 'applied' ('status' is reserved for success/error)
    return result
