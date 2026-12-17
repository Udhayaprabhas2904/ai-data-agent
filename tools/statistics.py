from typing import Literal, Optional

from pydantic import BaseModel, Field

from tools.base import MAX_ROWS, ToolContext
from utils.errors import ToolInputError
from utils.validators import is_numeric_col, require_columns

NAME = "statistical_analysis_tool"
DESCRIPTION = ("Compute descriptive statistics (mean, median, mode, std, var, min, max, sum, count) for columns, "
               "optionally grouped by one or more categorical columns (e.g. average revenue per region). "
               "Omit 'columns' to use all numeric columns.")

Metric = Literal["mean", "median", "mode", "std", "var", "min", "max", "sum", "count"]


class Args(BaseModel):
    columns: Optional[list[str]] = Field(None, description="Columns to analyze; omit for all numeric columns")
    metrics: Optional[list[Metric]] = Field(None, description="Default: mean, median, mode, std, min, max")
    group_by: Optional[list[str]] = Field(None, description="Compute the metrics for each group")


def _metric(s, m):
    s = s.dropna()
    if m == "count":
        return int(s.count())
    if s.empty:
        return None
    if m == "mode":
        return s.mode().iloc[0]
    return getattr(s, m)()


def run(ctx: ToolContext, columns=None, metrics=None, group_by=None) -> dict:
    df = ctx.df
    metrics = metrics or ["mean", "median", "mode", "std", "min", "max"]
    cols = require_columns(df, columns) if columns else [c for c in df.columns if is_numeric_col(df[c])]
    if group_by:
        require_columns(df, group_by)
        cols = [c for c in cols if c not in group_by]
    if not cols:
        raise ToolInputError("No numeric columns available for statistics.")
    cat_ok = {"mode", "count"}
    bad = [c for c in cols if not is_numeric_col(df[c])]
    if bad and not set(metrics) <= cat_ok:
        raise ToolInputError(f"Columns {bad} are not numeric; only 'mode' and 'count' work on them.")

    if not group_by:
        return {"rows_used": len(df), "statistics": {c: {m: _metric(df[c], m) for m in metrics} for c in cols}}

    rows = []
    for key, sub in df.groupby(group_by, dropna=False, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_by, key))
        row["group_size"] = len(sub)
        for c in cols:
            for m in metrics:
                row[f"{c}_{m}"] = _metric(sub[c], m)
        rows.append(row)
    sort_key = f"{cols[0]}_{metrics[0]}"
    rows.sort(key=lambda r: (r[sort_key] is None, -(r[sort_key] or 0) if isinstance(r[sort_key], (int, float)) else 0))
    return {"grouped_by": group_by, "n_groups": len(rows), "truncated": len(rows) > MAX_ROWS,
            "groups": rows[:MAX_ROWS]}
