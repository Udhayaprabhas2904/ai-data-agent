from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
    model: str


class AnalyzeRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1, max_length=2000)


class ToolCallTrace(BaseModel):
    tool: str
    arguments: dict[str, Any]
    status: str
    summary: str


class AnalyzeResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    plan: list[str] = []
    tool_calls: list[ToolCallTrace] = []
    charts: list[str] = []


class HistoryMessage(BaseModel):
    role: str
    content: str
    timestamp: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
    pending_cleaning: Optional[dict[str, Any]] = None
