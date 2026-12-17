"""Dataset inspection helpers (types, missing values, duplicates, sample rows)."""
import warnings

import pandas as pd
from pandas.api.types import (is_bool_dtype, is_datetime64_any_dtype,
                              is_numeric_dtype, is_object_dtype, is_string_dtype)

from utils.errors import AppError


def column_kind(s: pd.Series) -> str:
    if is_datetime64_any_dtype(s):
        return "datetime"
    if is_numeric_dtype(s) and not is_bool_dtype(s):
        return "numeric"
    return "categorical"


def column_kinds(df: pd.DataFrame) -> dict[str, list[str]]:
    out = {"numeric": [], "categorical": [], "datetime": []}
    for c in df.columns:
        out[column_kind(df[c])].append(c)
    return out


def coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and convert text columns that clearly hold dates."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise AppError("Dataset has duplicate column names. Please rename them and re-upload.", 422)
    for col in df.columns:
        s = df[col]
        if not (is_object_dtype(s) or is_string_dtype(s)) or is_datetime64_any_dtype(s):
            continue
        sample = s.dropna().astype(str).head(100)
        if sample.empty or not sample.str.contains(r"\d{1,4}[-/.:]\d{1,2}").mean() > 0.9:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.95:
                df[col] = pd.to_datetime(s, errors="coerce", format="mixed")
    return df


def build_profile(df: pd.DataFrame, sample_rows: int = 5) -> dict:
    kinds = column_kinds(df)
    n = len(df)
    details = []
    for c in df.columns:
        miss = int(df[c].isna().sum())
        details.append({
            "name": c, "dtype": str(df[c].dtype), "kind": column_kind(df[c]),
            "missing": miss, "missing_pct": round(miss / n * 100, 2) if n else 0.0,
            "unique": int(df[c].nunique(dropna=True)),
        })
    return {
        "rows": n, "columns": df.shape[1],
        "numeric_columns": kinds["numeric"], "categorical_columns": kinds["categorical"],
        "datetime_columns": kinds["datetime"], "column_details": details,
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "sample": df.head(sample_rows).to_dict(orient="records"),
    }
