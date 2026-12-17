"""Custom exceptions. FastAPI turns AppError into a clean JSON response."""


class AppError(Exception):
    status_code = 400

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class SessionNotFoundError(AppError):
    status_code = 404


class ToolInputError(AppError):
    """The LLM (or user) passed invalid parameters to a tool."""
    status_code = 422
