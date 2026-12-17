"""'Python Analysis Tool' - a SAFE alternative to letting an LLM run arbitrary code.

The LLM chooses from a fixed menu of vetted pandas operations; it never writes or executes code.
"""
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from tools.base import MAX_ROWS, ToolContext
from utils.errors import ToolInputError
from utils.validators import as_datetime, clamp, require_columns, require_numeric

NAME = "python_analysis_tool"
DESCRIPTION = (
    "Run one vetted pandas analysis. operation: "
    "value_counts (column) - frequency of each category; "
    "group_aggregate (group_by, value_column, agg) - sum/mean/etc per group, ranked; "
    "compare_groups (group_by, value_column) - count/mean/median/std/min/max per group; "
    "top_n (value_column, n, ascending) - rows with the highest/lowest values; "
    "pivot (group_by=[row_col, col_col], value_column, agg) - cross table; "
    "time_trend (date_column, value_column, agg, freq) - values over time with slope and direction.")


class Args(BaseModel):
    operation: Literal["value_counts", "group_aggregate", "compare_groups", "top_n", "pivot", "time_trend"]
    column: Optional[str] = Field(None, description="For value_counts")
    group_by: Optional[list[str]] = None
    value_column: Optional[str] = None
    agg: Literal["sum", "mean", "median", "min", "max", "count"] = "mean"
    n: int = Field(10, description="Rows/categories to return")
    ascending: bool = False
    date_column: Optional[str] = None
    freq: Literal["D", "W", "M", "Q", "Y"] = "M"


def _need(v, name, op):
    if not v:
        raise ToolInputError(f"'{name}' is required for operation '{op}'.")
    return v


def _agg_series(df, group_by, value_column, agg):
    if agg == "count":
        return df.groupby(group_by, observed=True)[value_column].count()
    require_numeric(df, [value_column])
    return df.groupby(group_by, observed=True)[value_column].agg(agg)


def run(ctx: ToolContext, operation, column=None, group_by=None, value_column=None, agg="mean", n=10,
        ascending=False, date_column=None, freq="M") -> dict:
    df, n = ctx.df, clamp(n, 1, MAX_ROWS)

    if operation == "value_counts":
        col = require_columns(df, [_need(column, "column", operation)])[0]
        vc = df[col].value_counts(dropna=False)
        return {"column": col, "unique_values": int(df[col].nunique()),
                "counts": [{"value": k, "count": int(v), "pct": round(v / len(df) * 100, 2)}
                           for k, v in vc.head(n).items()]}

    if operation in ("group_aggregate", "compare_groups"):
        group_by = require_columns(df, _need(group_by, "group_by", operation))
        value_column = require_columns(df, [_need(value_column, "value_column", operation)])[0]
        if operation == "group_aggregate":
            res = _agg_series(df, group_by, value_column, agg).sort_values(ascending=ascending)
            return {"group_by": group_by, "value_column": value_column, "agg": agg, "n_groups": len(res),
                    "results": res.head(n).reset_index().to_dict(orient="records")}
        require_numeric(df, [value_column])
        res = df.groupby(group_by, observed=True)[value_column].agg(["count", "mean", "median", "std", "min", "max"])
        res = res.sort_values("mean", ascending=ascending)
        return {"group_by": group_by, "value_column": value_column, "n_groups": len(res),
                "results": res.head(n).reset_index().to_dict(orient="records")}

    if operation == "top_n":
        value_column = require_columns(df, [_need(value_column, "value_column", operation)])[0]
        res = df.sort_values(value_column, ascending=ascending).head(n)
        return {"value_column": value_column, "order": "lowest" if ascending else "highest", "rows": res}

    if operation == "pivot":
        group_by = require_columns(df, _need(group_by, "group_by", operation))
        if len(group_by) != 2:
            raise ToolInputError("pivot needs exactly two columns in group_by: [row_column, column_column].")
        value_column = require_columns(df, [_need(value_column, "value_column", operation)])[0]
        if agg != "count":
            require_numeric(df, [value_column])
        table = df.pivot_table(index=group_by[0], columns=group_by[1], values=value_column, aggfunc=agg,
                               observed=True)
        table = table.iloc[:20, :12]
        return {"rows": group_by[0], "columns": group_by[1], "agg": agg, "table": table.round(3).to_dict(orient="index")}

    if operation == "time_trend":
        date_column = _need(date_column, "date_column", operation)
        value_column = require_columns(df, [_need(value_column, "value_column", operation)])[0]
        if agg != "count":
            require_numeric(df, [value_column])
        dates = as_datetime(df, date_column)
        tmp = pd.DataFrame({"d": dates, "v": df[value_column]}).dropna(subset=["d"])
        rule = {"D": "D", "W": "W", "M": "MS", "Q": "QS", "Y": "YS"}[freq]
        series = tmp.set_index("d")["v"].resample(rule).agg(agg).dropna()
        if len(series) < 3:
            raise ToolInputError(f"Only {len(series)} time periods found; need at least 3 to analyze a trend.")
        y = series.values.astype(float)
        slope = float(np.polyfit(np.arange(len(y)), y, 1)[0])
        change = (y[-1] - y[0]) / abs(y[0]) * 100 if y[0] else None
        rel = abs(slope) / (abs(y.mean()) or 1)
        direction = "flat/stable" if rel < 0.01 else ("increasing" if slope > 0 else "decreasing")
        return {"date_column": date_column, "value_column": value_column, "agg": agg, "frequency": freq,
                "n_periods": len(series), "direction": direction, "slope_per_period": slope,
                "pct_change_first_to_last": change,
                "peak": {"period": series.idxmax(), "value": series.max()},
                "lowest": {"period": series.idxmin(), "value": series.min()},
                "series": [{"period": str(k.date()), "value": v} for k, v in series.tail(36).items()]}

    raise ToolInputError(f"Unsupported operation '{operation}'.")
