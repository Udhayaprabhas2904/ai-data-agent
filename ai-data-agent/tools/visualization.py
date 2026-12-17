"""Chart generation (matplotlib + seaborn). Returns the PNG URL AND the numbers behind the chart,
so the agent can describe real findings instead of guessing from a picture."""
import uuid
from typing import Literal, Optional

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401 (selects Agg backend)
from matplotlib.figure import Figure
from pydantic import BaseModel, Field

from tools.base import ToolContext
from utils.errors import ToolInputError
from utils.validators import clamp, is_numeric_col, require_columns, require_numeric

NAME = "data_visualization_tool"
DESCRIPTION = (
    "Create a chart as a PNG. chart_type: histogram (x numeric), bar (x category, optional y numeric + agg), "
    "pie (x category, optional y + agg), scatter (x and y numeric), box (y numeric, optional x category), "
    "heatmap (correlation heatmap of numeric columns). Pick the type that fits the question: distribution -> "
    "histogram/box; category comparison -> bar; share of total -> pie; relationship -> scatter/heatmap.")


class Args(BaseModel):
    chart_type: Literal["histogram", "bar", "pie", "scatter", "box", "heatmap"]
    x: Optional[str] = None
    y: Optional[str] = None
    agg: Literal["sum", "mean", "median", "count"] = Field("mean", description="How to aggregate y per x category")
    columns: Optional[list[str]] = Field(None, description="Numeric columns for heatmap")
    bins: int = 20
    top_n: int = Field(10, description="Max categories shown (rest dropped/grouped as Other for pie)")
    title: Optional[str] = None


def _category_values(df, x, y, agg, top_n):
    if y is None or agg == "count":
        vals = df[x].value_counts()
    else:
        vals = df.groupby(x, observed=True)[y].agg(agg)
    return vals.sort_values(ascending=False)


def run(ctx: ToolContext, chart_type, x=None, y=None, agg="mean", columns=None, bins=20, top_n=10, title=None) -> dict:
    df, top_n = ctx.df, clamp(top_n, 2, 30)
    fig = Figure(figsize=(9, 5.5))
    ax = fig.subplots()
    summary: dict = {}

    if chart_type == "histogram":
        if not x:
            raise ToolInputError("histogram needs 'x' (a numeric column).")
        require_numeric(df, [x])
        data = df[x].dropna()
        sns.histplot(data=data, bins=clamp(bins, 5, 60), kde=True, ax=ax)
        counts, edges = np.histogram(data, bins=min(clamp(bins, 5, 60), 10))
        summary = {"n": len(data), "mean": data.mean(), "median": data.median(), "std": data.std(),
                   "skew": data.skew(), "bins": [{"from": edges[i], "to": edges[i + 1], "count": int(c)}
                                                  for i, c in enumerate(counts)]}
        ax.set_xlabel(x)
        auto = f"Distribution of {x}"

    elif chart_type in ("bar", "pie"):
        if not x:
            raise ToolInputError(f"{chart_type} needs 'x' (a categorical column).")
        require_columns(df, [x])
        if y:
            require_numeric(df, [y]) if agg != "count" else require_columns(df, [y])
        vals = _category_values(df, x, y, agg, top_n)
        label = f"{agg} of {y}" if y and agg != "count" else "count"
        if chart_type == "bar":
            top = vals.head(top_n)
            ax.bar(top.index.astype(str), top.values, color=sns.color_palette("deep", len(top)))
            ax.bar_label(ax.containers[0], fmt="%.1f", fontsize=8)
            ax.set_xlabel(x)
            ax.set_ylabel(label)
            ax.tick_params(axis="x", rotation=45)
            for t in ax.get_xticklabels():
                t.set_ha("right")
        else:
            if (vals < 0).any():
                raise ToolInputError("Pie charts cannot show negative values; use a bar chart.")
            top = vals.head(top_n)
            if len(vals) > top_n:
                top = pd.concat([top, pd.Series({"Other": vals.iloc[top_n:].sum()})])
            ax.pie(top.values, labels=top.index.astype(str), autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
        total = float(vals.sum())
        summary = {"metric": label, "n_categories": len(vals), "shown": {str(k): v for k, v in top.items()},
                   "top_category": str(vals.index[0]), "top_value": vals.iloc[0],
                   "top_share_pct": round(vals.iloc[0] / total * 100, 2) if total else None}
        auto = f"{label} by {x}"

    elif chart_type == "scatter":
        if not (x and y):
            raise ToolInputError("scatter needs both 'x' and 'y' numeric columns.")
        require_numeric(df, [x, y])
        d = df[[x, y]].dropna()
        plot = d.sample(5000, random_state=0) if len(d) > 5000 else d
        sns.scatterplot(data=plot, x=x, y=y, alpha=0.6, ax=ax)
        if len(d) > 2 and d[x].nunique() > 1:
            slope, intercept = np.polyfit(d[x], d[y], 1)
            xs = np.linspace(d[x].min(), d[x].max(), 50)
            ax.plot(xs, slope * xs + intercept, color="red", linewidth=1.5)
            summary = {"n_points": len(d), "pearson_correlation": d[x].corr(d[y]), "trend_slope": slope}
        auto = f"{y} vs {x}"

    elif chart_type == "box":
        if not y:
            raise ToolInputError("box needs 'y' (numeric). 'x' (category) is optional.")
        require_numeric(df, [y])
        if x:
            require_columns(df, [x])
            keep = df[x].value_counts().head(top_n).index
            d = df[df[x].isin(keep)]
            sns.boxplot(data=d, x=x, y=y, ax=ax)
            ax.tick_params(axis="x", rotation=45)
            g = d.groupby(x, observed=True)[y]
            summary = {"per_group": g.describe()[["count", "mean", "25%", "50%", "75%", "min", "max"]].round(3)
                       .to_dict(orient="index")}
        else:
            sns.boxplot(data=df, y=y, ax=ax)
            q1, q3 = df[y].quantile([0.25, 0.75])
            iqr = q3 - q1
            out = ((df[y] < q1 - 1.5 * iqr) | (df[y] > q3 + 1.5 * iqr)).sum()
            summary = {"q1": q1, "median": df[y].median(), "q3": q3, "outliers": int(out)}
        auto = f"{y}" + (f" by {x}" if x else "")

    else:  # heatmap
        cols = require_numeric(df, columns) if columns else [c for c in df.columns if is_numeric_col(df[c])]
        cols = [c for c in cols if df[c].nunique() > 1][:15]
        if len(cols) < 2:
            raise ToolInputError("heatmap needs at least two numeric columns with varying values.")
        corr = df[cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        pairs = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(cols) for b in cols[i + 1:]]
        pairs.sort(key=lambda p: -abs(p[2]))
        summary = {"columns": cols, "strongest_pairs": [{"a": a, "b": b, "r": round(r, 3)} for a, b, r in pairs[:5]]}
        auto = "Correlation heatmap"

    ax.set_title(title or auto)
    fig.tight_layout()
    filename = f"{chart_type}_{uuid.uuid4().hex[:8]}.png"
    out_dir = ctx.charts_dir / ctx.session.session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=120, bbox_inches="tight")
    url = f"/charts/{ctx.session.session_id}/{filename}"
    ctx.charts.append(url)
    return {"chart_type": chart_type, "chart_url": url, "title": title or auto, "data_summary": summary}
