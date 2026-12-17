from typing import Optional

from pydantic import BaseModel, Field

from services.profiler import build_profile
from tools.base import ToolContext
from utils.validators import clamp

NAME = "dataset_info_tool"
DESCRIPTION = ("Get the dataset structure: number of rows/columns, column names, data types, which columns are "
               "numeric/categorical/datetime, missing and unique counts, duplicate count and sample rows. "
               "Use for questions like 'describe the data', 'what columns exist'.")


class Args(BaseModel):
    sample_rows: int = Field(5, description="How many sample rows to return (1-20)")


def run(ctx: ToolContext, sample_rows: int = 5) -> dict:
    return build_profile(ctx.df, clamp(sample_rows, 1, 20))
