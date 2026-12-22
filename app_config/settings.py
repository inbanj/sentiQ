"""Centralized environment-driven configuration.

Secrets (such as GROQ_API_KEY) are loaded exclusively from environment variables
or a local .env file and are never exposed in frontend code or responses.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_legacy_config_key() -> str | None:
    """Optionally read GROQ_API_KEY from a gitignored legacy config.py file."""
    legacy_path = PROJECT_ROOT / "config.py"
    if not legacy_path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("legacy_local_config", legacy_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        value = getattr(module, "GROQ_API_KEY", None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class Settings:
    project_root: Path
    model_path: Path
    vectorizer_path: Path
    images_dir: Path
    database_path: Path
    groq_api_key: str | None
    groq_model: str
    absa_backend: str
    absa_model: str

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key.strip())


def load_settings() -> Settings:
    """Build Settings from current environment variables."""
    db_raw = os.getenv("DATABASE_PATH", "data/reviews.db").strip()
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    groq_key = os.getenv("GROQ_API_KEY", "").strip() or _read_legacy_config_key()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
    absa_backend = os.getenv("ABSA_BACKEND", "auto").strip().lower() or "auto"
    absa_model = (
        os.getenv("ABSA_MODEL", "yangheng/deberta-v3-base-absa-v1.1").strip()
        or "yangheng/deberta-v3-base-absa-v1.1"
    )

    return Settings(
        project_root=PROJECT_ROOT,
        model_path=PROJECT_ROOT / "sentiment_model.pkl",
        vectorizer_path=PROJECT_ROOT / "tfidf_vectorizer.pkl",
        images_dir=PROJECT_ROOT / "images",
        database_path=db_path,
        groq_api_key=groq_key,
        groq_model=groq_model,
        absa_backend=absa_backend,
        absa_model=absa_model,
    )
