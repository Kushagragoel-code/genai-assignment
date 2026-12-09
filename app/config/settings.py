import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if present
BASE_DIR = Path(__file__).resolve().parent.parent.parent
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)


class Settings:
    """Application configuration management."""

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    MAX_HISTORY_TURNS: int = 4  # Keep relevant recent conversation turns (2 turns = 4 messages)

    @classmethod
    def validate_config(cls) -> tuple[bool, str]:
        """Validate critical configuration settings.

        Returns (is_valid, error_message).
        """
        if not cls.GEMINI_API_KEY or cls.GEMINI_API_KEY.strip() == "":
            return False, "GEMINI_API_KEY environment variable is missing or empty. Please set it in your .env file."
        return True, ""


settings = Settings()
