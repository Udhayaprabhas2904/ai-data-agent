from typing import Literal, Optional

from pydantic import BaseModel, Field

from tools.base import ToolContext
from utils.errors import ToolInputError
from utils.validators import clamp, is_numeric_col, require_numeric


NAME = "correlation_analysis_tool"
DESCRIPTION = ("Compute correlations between numeric columns and rank the strongest pairs. "
               "Use for 'which variables are related', 'correlation of X with Y'.")


class Args(BaseModel):
    columns: Optional[list[str]] = Field(None, description="Numeric columns; omit for all numeric columns")
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    top_n: int = Field(10, description="How many strongest pairs to return")


def _label(r: float) -> str:
    a = abs(r)
    return "strong" if a >= 0.7 else "moderate" if a >= 0.4 else "weak" if a >= 0.2 else "negligible"


def run(ctx: ToolContext, columns=None, method: str = "pearson", top_n: int = 10) -> dict:
    df = ctx.df
    cols = require_numeric(df, columns) if columns else [c for c in df.columns if is_numeric_col(df[c])]
    cols = [c for c in cols if df[c].nunique(dropna=True) > 1][:15]
    if len(cols) < 2:
        raise ToolInputError("Need at least two numeric columns with varying values for correlation.")
    corr = df[cols].corr(method=method)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if r == r:  # skip NaN
                pairs.append({"column_1": a, "column_2": b, "correlation": round(float(r), 3), "strength": _label(r),
                              "direction": "positive" if r > 0 else "negative"})
    pairs.sort(key=lambda p: -abs(p["correlation"]))
    return {"method": method, "columns": cols, "strongest_pairs": pairs[:clamp(top_n, 1, 30)],
            "matrix": corr.round(3).to_dict(),
            "note": "Correlation shows association, not causation."}
