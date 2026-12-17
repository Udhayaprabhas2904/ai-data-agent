"""A Session = everything the agent remembers about one uploaded dataset."""
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Session:
    session_id: str
    filename: str
    original_df: pd.DataFrame            # NEVER modified
    working_df: pd.DataFrame             # cleaning operations change this copy
    messages: list[dict[str, str]] = field(default_factory=list)       # chat history
    analysis_log: list[dict[str, Any]] = field(default_factory=list)   # past tool results
    pending_cleaning: Optional[dict[str, Any]] = None                  # awaiting user OK
    algorithm_suggestion: Optional[dict[str, Any]] = None             # auto ML suggestion made at upload
    turn: int = 0                                                      # increments per user question
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)      # guards data changes
    run_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)   # one agent run at a time

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content, "timestamp": now_iso()})

    def log_analysis(self, tool: str, args: dict, result_text: str) -> None:
        self.analysis_log.append({"tool": tool, "args": args, "result": result_text[:600]})
        self.analysis_log[:] = self.analysis_log[-40:]
