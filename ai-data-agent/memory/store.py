"""Session storage: in-memory cache + files on disk so sessions survive restarts.

To use PostgreSQL later, keep this class's public methods and swap the internals.
"""
import json
import uuid

import pandas as pd

from config.settings import get_settings
from memory.session import Session
from services.profiler import coerce_dtypes
from utils.errors import SessionNotFoundError
from utils.validators import resolve_inside, validate_session_id


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def _dir(self, session_id: str):
        s = get_settings()
        d = resolve_inside(s.sessions_dir, session_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def create(self, filename: str, df: pd.DataFrame) -> Session:
        sid = uuid.uuid4().hex
        session = Session(sid, filename, original_df=df.copy(), working_df=df.copy())
        self._sessions[sid] = session
        d = self._dir(sid)
        df.to_csv(d / "original.csv", index=False)
        self.persist_data(session)
        self.persist_history(session)
        return session

    def get(self, session_id: str) -> Session:
        validate_session_id(session_id)
        if session_id in self._sessions:
            return self._sessions[session_id]
        d = resolve_inside(get_settings().sessions_dir, session_id)
        if not (d / "meta.json").exists():
            raise SessionNotFoundError(f"Session '{session_id}' not found. Upload a dataset first.")
        meta = json.loads((d / "meta.json").read_text())
        original = coerce_dtypes(pd.read_csv(d / "original.csv"))
        working = coerce_dtypes(pd.read_csv(d / "working.csv"))
        session = Session(
            session_id, meta["filename"], original, working,
            messages=meta.get("messages", []), analysis_log=meta.get("analysis_log", []),
            pending_cleaning=meta.get("pending_cleaning"), turn=meta.get("turn", 0),
            algorithm_suggestion=meta.get("algorithm_suggestion"),
        )
        self._sessions[session_id] = session
        return session

    def persist_data(self, session: Session) -> None:
        session.working_df.to_csv(self._dir(session.session_id) / "working.csv", index=False)
        self.persist_history(session)

    def persist_history(self, session: Session) -> None:
        meta = {
            "filename": session.filename, "messages": session.messages,
            "analysis_log": session.analysis_log, "pending_cleaning": session.pending_cleaning,
            "turn": session.turn,
            "algorithm_suggestion": session.algorithm_suggestion,
        }
        (self._dir(session.session_id) / "meta.json").write_text(json.dumps(meta, default=str))


session_store = SessionStore()
