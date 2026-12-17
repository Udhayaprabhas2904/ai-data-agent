"""Creates the Groq chat model. Kept separate so tests can swap in a fake model."""
from config.settings import get_settings
from utils.errors import AppError


def get_llm():
    s = get_settings()
    if not s.groq_api_key:
        raise AppError("GROQ_API_KEY is not configured. Copy .env.example to .env and add your key.", 503)
    from langchain_groq import ChatGroq
    return ChatGroq(model=s.groq_model, temperature=s.llm_temperature, api_key=s.groq_api_key,
                    max_retries=2, timeout=60)
