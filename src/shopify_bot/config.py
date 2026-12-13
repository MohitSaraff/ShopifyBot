"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single-merchant configuration for WhatsApp Cloud API and Shopify Admin API."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    whatsapp_verify_token: str
    whatsapp_access_token: str
    whatsapp_phone_number_id: str
    whatsapp_app_secret: str
    whatsapp_allowed_senders: str
    whatsapp_api_version: str = "v21.0"

    shopify_store_domain: str
    shopify_access_token: str
    shopify_api_version: str = "2024-10"

    host: str = "0.0.0.0"
    port: int = 8000

    @field_validator("whatsapp_app_secret")
    @classmethod
    def require_app_secret(cls, value: str) -> str:
        secret = value.strip()
        if not secret:
            raise ValueError("WHATSAPP_APP_SECRET must be a non-empty string")
        return secret

    @field_validator("whatsapp_allowed_senders")
    @classmethod
    def require_allowed_senders(cls, value: str) -> str:
        normalized = [
            "".join(ch for ch in item if ch.isdigit()) for item in value.split(",") if item.strip()
        ]
        normalized = [num for num in normalized if num]
        if not normalized:
            raise ValueError("WHATSAPP_ALLOWED_SENDERS must contain at least one phone number")
        return ",".join(normalized)

    @property
    def allowed_senders(self) -> frozenset[str]:
        return frozenset(self.whatsapp_allowed_senders.split(","))

    @field_validator("shopify_store_domain")
    @classmethod
    def normalize_store_domain(cls, value: str) -> str:
        domain = value.strip()
        for prefix in ("https://", "http://"):
            if domain.startswith(prefix):
                domain = domain[len(prefix) :]
        return domain.rstrip("/")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()  # type: ignore[call-arg]
