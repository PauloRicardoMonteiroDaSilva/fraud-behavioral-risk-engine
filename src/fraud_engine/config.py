from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações tipadas do motor de risco antifraude."""

    model_config = SettingsConfigDict(
        env_prefix="FRAUD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = Field(default="development")
    model_path: Path = Field(default=Path("artifacts/fraud_hgb_v1.joblib"))
    block_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    stepup_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_history_events: int = Field(default=200, ge=0, le=1000)
    log_hmac_key: str = Field(default="dev-only-insecure-key-change-in-prod", min_length=16)


settings = Settings()