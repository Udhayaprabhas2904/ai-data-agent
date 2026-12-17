"""Data cleaning with a mandatory preview -> confirm flow.

Safety rules implemented here (not left to the LLM):
  * the ORIGINAL dataframe is never touched; only `working_df` is replaced
  * every change is first simulated and shown as a preview
  * when called by the agent, applying requires (a) a matching earlier preview and
    (b) that the confirmation arrives in a LATER user message than the preview
"""
import json

import pandas as pd

from memory.session import Session
from memory.store import session_store
from utils.errors import AppError, ToolInputError
from utils.serialization import jsonable
from utils.validators import is_numeric_col, require_columns

OPERATIONS = ["drop_duplicates", "fill_missing", "drop_missing_rows", "drop_columns", "reset_to_original"]


def _simulate(session: Session, df: pd.DataFrame, p: dict):
    op, cols, subset, strategy = p["operation"], p["columns"], p["subset"], p["strategy"]
    if subset:
        require_columns(df, subset)

    if op == "drop_duplicates":
        mask = df.duplicated(subset=subset)
        return df.loc[~mask].reset_index(drop=True), {"duplicates_removed": int(mask.sum())}, \
            "Remove duplicate rows (keeping the first occurrence)."

    if op == "drop_missing_rows":
        new = df.dropna(subset=subset).reset_index(drop=True)
        return new, {"rows_removed": len(df) - len(new)}, \
            f"Remove rows with missing values in {subset or 'any column'}."

    if op == "drop_columns":
        if not cols:
            raise ToolInputError("'columns' is required for drop_columns.")
        require_columns(df, cols)
        return df.drop(columns=cols), {"columns_dropped": cols}, f"Drop columns {cols}."

    if op == "reset_to_original":
        return session.original_df.copy(), {"note": "Working data restored from the original upload."}, \
            "Discard all cleaning and restore the original dataset."

    if op == "fill_missing":
        if strategy is None:
            raise ToolInputError("'strategy' (mean, median, mode, constant) is required for fill_missing.")
        explicit = bool(cols)
        targets = require_columns(df, cols) if explicit else [c for c in df.columns if df[c].isna().any()]
        new, details, skipped = df.copy(), {}, []
        for c in targets:
            n_missing = int(df[c].isna().sum())
            if n_missing == 0:
                continue
            numeric = is_numeric_col(df[c])
            if strategy in ("mean", "median"):
                if not numeric:
                    if explicit:
                        raise ToolInputError(f"Cannot use '{strategy}' on non-numeric column '{c}'. Use 'mode' or 'constant'.")
                    skipped.append(c)
                    continue
                value = df[c].mean() if strategy == "mean" else df[c].median()
            elif strategy == "mode":
                modes = df[c].mode(dropna=True)
                if modes.empty:
                    skipped.append(c)
                    continue
                value = modes.iloc[0]
            else:  # constant
                if p["fill_value"] is None:
                    raise ToolInputError("'fill_value' is required when strategy='constant'.")
                try:
                    value = float(p["fill_value"]) if numeric else p["fill_value"]
                except ValueError as exc:
                    raise ToolInputError(f"fill_value '{p['fill_value']}' is not numeric but '{c}' is.") from exc
            new[c] = new[c].fillna(value)
            details[c] = {"filled": n_missing, "value": value}
        if skipped:
            details["skipped_columns"] = skipped
        if not details:
            details["note"] = "No missing values were eligible to fill."
        return new, details, f"Fill missing values using '{strategy}' in {targets or 'no columns'}."

    raise ToolInputError(f"Unsupported operation '{op}'. Supported: {OPERATIONS}")


def run_cleaning(session: Session, operation: str, columns=None, subset=None, strategy=None,
                 fill_value=None, confirm: bool = False, require_pending: bool = True) -> dict:
    with session.lock:
        df = session.working_df
        params = {"operation": operation, "columns": sorted(columns) if columns else None,
                  "subset": sorted(subset) if subset else None, "strategy": strategy,
                  "fill_value": fill_value}
        new_df, details, description = _simulate(session, df, params)
        result = {"operation": operation, "description": description,
                  "rows_before": len(df), "rows_after": len(new_df), "details": jsonable(details)}

        if not confirm:
            session.pending_cleaning = {"params": params, "turn": session.turn}
            session_store.persist_history(session)
            result.update(status="preview", requires_confirmation=True, message=(
                "PREVIEW ONLY - nothing was changed. Show this impact to the user and ask them to "
                "confirm before applying."))
            return result

        if require_pending:
            pend = session.pending_cleaning
            if not pend:
                raise AppError("No pending preview. Call with confirm=false first, then ask the user to confirm.")
            if json.dumps(pend["params"], sort_keys=True, default=str) != json.dumps(params, sort_keys=True, default=str):
                raise AppError(f"These parameters differ from the pending preview {pend['params']}. "
                               "Re-run the preview or repeat the exact pending parameters.")
            if pend["turn"] >= session.turn:
                raise AppError("The user has not confirmed yet. Ask them and wait for their next message.")

        session.working_df = new_df
        session.pending_cleaning = None
        session_store.persist_data(session)
        result.update(status="applied", requires_confirmation=False,
                      message="Change applied to the working dataset. The original upload is preserved.")
        return result
