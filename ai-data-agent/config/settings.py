"""Central application settings, loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b" # change in .env if Groq retires it
    llm_temperature: float = 0.0
    agent_max_iterations: int = 10  # max reasoning/tool loops per question
    history_window: int = 10  # past chat messages sent to the LLM
    max_upload_mb: int = 25
    storage_dir: Path = BASE_DIR / "storage"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def sessions_dir(self) -> Path:
        return self.storage_dir / "sessions"

    @property
    def charts_dir(self) -> Path:
        return self.storage_dir / "charts"

    def ensure_dirs(self) -> None:
        for d in (self.uploads_dir, self.sessions_dir, self.charts_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
