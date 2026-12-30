"""Environment-backed application settings."""

from pathlib import Path

from pydantic import AnyHttpUrl
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings loaded from environment variables and backend/.env."""

    database_url: str = Field(validation_alias="DATABASE_URL")
    enable_order_simulator: bool = Field(default=False, validation_alias="ENABLE_ORDER_SIMULATOR")
    mcp_issuer_url: AnyHttpUrl = Field(
        default="http://localhost:8000", validation_alias="MCP_ISSUER_URL"
    )
    mcp_resource_url: AnyHttpUrl = Field(
        default="http://localhost:8000/mcp", validation_alias="MCP_RESOURCE_URL"
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY"
    )
    gemini_model: str = Field(
        default="gemini-3.8-flash",
        min_length=1,
        validation_alias="GEMINI_MODEL",
    )

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
