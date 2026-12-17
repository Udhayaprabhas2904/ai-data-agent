import pytest

from memory.store import session_store
from services.dataset_service import read_dataframe
from tools.base import ToolContext
from tools import (cleaning, correlation, dataset_info, duplicates, filtering, missing_values,
                   python_analysis, statistics, visualization)
from config.settings import get_settings
from utils.errors import AppError


@pytest.fixture
def ctx(sample_csv_bytes):
    df = read_dataframe(sample_csv_bytes, "sample_sales.csv")
    session = session_store.create("sample_sales.csv", df)
    session.turn = 1
    return ToolContext(session=session, charts_dir=get_settings().charts_dir)


def test_dataset_info(ctx):
    r = dataset_info.run(ctx)
    assert r["rows"] == 310 and "revenue" in r["numeric_columns"]
    assert "order_date" in r["datetime_columns"] and "region" in r["categorical_columns"]


def test_missing_and_duplicates(ctx):
    m = missing_values.run(ctx)
    assert m["columns_with_missing"]["rating"]["missing"] > 0
    assert duplicates.run(ctx)["duplicate_rows_extra_copies"] == 10


def test_statistics_plain_and_grouped(ctx):
    s = statistics.run(ctx, columns=["revenue"], metrics=["mean", "median"])
    assert s["statistics"]["revenue"]["mean"] == pytest.approx(ctx.df["revenue"].mean(), abs=1e-3)
    g = statistics.run(ctx, columns=["revenue"], metrics=["mean"], group_by=["region"])
    assert g["n_groups"] == 4


def test_correlation(ctx):
    r = correlation.run(ctx, columns=["quantity", "unit_price", "revenue"])
    assert r["strongest_pairs"][0]["column_1"] in {"quantity", "unit_price", "revenue"}


def test_filter_case_insensitive(ctx):
    r = filtering.run(ctx, conditions=[{"column": "region", "operator": "==", "value": "north"},
                                       {"column": "revenue", "operator": ">", "value": 500}])
    assert 0 < r["matched_rows"] < 310


def test_python_analysis_ops(ctx):
    assert python_analysis.run(ctx, "value_counts", column="region")["counts"]
    t = python_analysis.run(ctx, "time_trend", date_column="order_date", value_column="revenue", agg="sum", freq="M")
    assert t["direction"] == "increasing"
    assert python_analysis.run(ctx, "compare_groups", group_by=["category"], value_column="revenue")["n_groups"] == 4


@pytest.mark.parametrize("kind,kw", [("histogram", {"x": "revenue"}), ("bar", {"x": "region", "y": "revenue"}),
                                     ("pie", {"x": "category", "y": "revenue", "agg": "sum"}),
                                     ("scatter", {"x": "quantity", "y": "revenue"}),
                                     ("box", {"x": "region", "y": "revenue"}), ("heatmap", {})])
def test_all_charts(ctx, kind, kw):
    r = visualization.run(ctx, kind, **kw)
    assert r["data_summary"] and (get_settings().charts_dir / ctx.session.session_id).exists()
    assert r["chart_url"].endswith(".png")


def test_bad_column_gives_helpful_error(ctx):
    with pytest.raises(AppError) as e:
        statistics.run(ctx, columns=["revenu"])
    assert "revenue" in e.value.message


def test_cleaning_requires_preview_then_later_confirmation(ctx):
    pre = cleaning.run(ctx, "drop_duplicates")
    assert pre["outcome"] == "preview" and len(ctx.df) == 310
    with pytest.raises(AppError):                       # same turn -> blocked
        cleaning.run(ctx, "drop_duplicates", confirm=True)
    ctx.session.turn += 1                               # user's next message
    done = cleaning.run(ctx, "drop_duplicates", confirm=True)
    assert done["outcome"] == "applied" and len(ctx.df) == 300
    assert len(ctx.session.original_df) == 310           # original preserved


def test_confirm_without_preview_blocked(ctx):
    with pytest.raises(AppError):
        cleaning.run(ctx, "drop_duplicates", confirm=True)


def test_fill_missing(ctx):
    cleaning.run(ctx, "fill_missing", columns=["rating"], strategy="median")
    ctx.session.turn += 1
    r = cleaning.run(ctx, "fill_missing", columns=["rating"], strategy="median", confirm=True)
    assert r["outcome"] == "applied" and ctx.df["rating"].isna().sum() == 0
