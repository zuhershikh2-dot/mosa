from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]
GeminiModelName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_name: str = "SANAD AI Intelligence Service"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8001, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    ai_enabled: bool = False
    ai_provider: ProviderName = "gemini"
    ai_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    ai_max_retries: int = Field(default=1, strict=True, ge=0, le=1)
    ai_retry_backoff_seconds: float = Field(default=1.0, ge=0, le=10)
    service_api_key: SecretStr | None = Field(default=None, repr=False)
    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    gemini_model: GeminiModelName | None = None

    @field_validator("ai_max_retries", mode="before")
    @classmethod
    def parse_retry_count(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("retry count must be an integer")
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return value
        return value

    @field_validator("ai_timeout_seconds", "ai_retry_backoff_seconds", mode="before")
    @classmethod
    def reject_boolean_duration_values(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("duration settings must be numeric values")
        return value

    @model_validator(mode="after")
    def validate_enabled_gemini_configuration(self) -> "Settings":
        if self.ai_enabled and self.ai_provider == "gemini":
            if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
                raise ValueError("GEMINI_API_KEY is required when Gemini is enabled")
            if self.gemini_model is None or not self.gemini_model.strip():
                raise ValueError("GEMINI_MODEL is required when Gemini is enabled")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
