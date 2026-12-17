from typing import Literal, Optional

from pydantic import BaseModel, Field

from services.ml_advisor import advise, auto_advise
from tools.base import ToolContext

NAME = "algorithm_recommendation_tool"
DESCRIPTION = (
    "Recommend suitable machine-learning algorithms for this dataset. Detects the task (classification, "
    "regression, clustering, forecasting), profiles the data (size, missing values, class imbalance, leakage, "
    "unusable ID/date columns), explains WHY each algorithm fits, and by default benchmarks candidates with "
    "cross-validation against a do-nothing baseline. Use for 'which algorithm/model should I use', 'can I predict X', "
    "'what ML fits this data'. The user usually does NOT name an algorithm or a target column: then call it WITHOUT target_column "
    "and it auto-detects the most likely target, recommends algorithms and also offers an unsupervised option. "
    "It only recommends and evaluates; it never saves a model or changes the dataset.")


class Args(BaseModel):
    target_column: Optional[str] = Field(None, description="Column to predict/forecast. Omit if unknown.")
    task: Literal["auto", "classification", "regression", "clustering", "forecasting"] = Field(
        "auto", description="Leave 'auto' unless the user states the task (e.g. 'forecast sales' -> forecasting)")
    run_benchmark: bool = Field(True, description="Cross-validate candidate models (takes a few seconds)")


def run(ctx: ToolContext, target_column=None, task: str = "auto", run_benchmark: bool = True) -> dict:
    if not target_column and task == "auto":
        return auto_advise(ctx.df, run_benchmark)
    return advise(ctx.df, target_column, task, run_benchmark)
