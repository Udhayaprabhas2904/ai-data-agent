"""Shared context handed to every tool. Tools only READ ctx.df (the working dataset)."""
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from memory.session import Session

MAX_ROWS = 50  # never return huge tables to the LLM


@dataclass
class ToolContext:
    session: Session
    charts_dir: Path
    trace: list = field(default_factory=list)   # tool calls made this turn
    charts: list = field(default_factory=list)  # chart URLs created this turn
    plan: list = field(default_factory=list)    # execution plan recorded this turn

    @property
    def df(self) -> pd.DataFrame:
        return self.session.working_df
