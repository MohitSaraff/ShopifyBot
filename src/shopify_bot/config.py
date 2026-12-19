"""Application configuration loaded from environment variables."""

import json
from functools import lru_cache
from urllib.parse import urlparse

from pydantic import BaseModel, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_phone(value: str) -> str:
    """Strip non-digit characters from a phone number string."""
    return "".join(ch for ch in value if ch.isdigit())


def normalize_domain(value: str) -> str:
    """Strip scheme and trailing slashes from a Shopify store domain."""
    domain = value.strip()
    for prefix in ("https://", "http://"):
        if domain.startswith(prefix):
            domain = domain[len(prefix) :]
    return domain.rstrip("/")


class MerchantConfig(BaseModel):
    """Per-merchant Shopify store domain and credentials."""

    store_domain: str
    access_token: str = ""
    refresh_token: str = ""
    access_token_expires_at: float | None = None
    client_id: str = ""
    client_secret: str = ""
    api_version: str = "2024-10"

    @field_validator("store_domain")
    @classmethod
    def validate_store_domain(cls, value: str) -> str:
        domain = normalize_domain(value)
        if not domain:
            raise ValueError("store_domain must be a non-empty Shopify domain")
        return domain

    @model_validator(mode="after")
    def require_credentials(self) -> "MerchantConfig":
        self.access_token = self.access_token.strip()
        self.refresh_token = self.refresh_token.strip()
        self.client_id = self.client_id.strip()
        self.client_secret = self.client_secret.strip()
        has_token = bool(self.access_token)
        has_client_creds = bool(self.client_id and self.client_secret)
        if not has_token and not has_client_creds:
            raise ValueError(
                "Merchant must configure either access_token or both client_id and client_secret"
            )
        return self


class Settings(BaseSettings):
    """Configuration for WhatsApp Cloud API and single- or multi-merchant Shopify stores."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    whatsapp_verify_token: str
    whatsapp_access_token: str
    whatsapp_phone_number_id: str
    whatsapp_app_secret: str
    whatsapp_allowed_senders: str = ""
    whatsapp_api_version: str = "v21.0"

    # Single-merchant defaults (optional when MERCHANTS_JSON is configured)
    shopify_store_domain: str = ""
    shopify_access_token: str = ""
    shopify_client_id: str = ""
    shopify_client_secret: str = ""
    shopify_api_version: str = "2024-10"

    # Multi-merchant mapping: JSON object { "<whatsapp_phone>": { store_domain, ... } }
    merchants_json: str = ""

    # Bulk-upload safeguards
    max_concurrent_uploads: int = 3
    dedup_ttl_seconds: int = 3600
    dedup_max_entries: int = 10000
    media_batch_window_seconds: int = 120

    # Optional LLM natural-language command parsing (Vercel AI Gateway or OpenAI)
    ai_gateway_api_key: str = ""
    openai_api_key: str = ""
    openai_model: str = ""
    openai_base_url: str = ""
    openai_transcription_api_key: str = ""
    openai_transcription_base_url: str = ""
    openai_transcription_model: str = "whisper-1"
    shopify_auto_publish_online_store: bool = False

    # Optional self-serve Shopify OAuth & persistent database onboarding
    database_url: str = ""
    app_base_url: str = ""
    shopify_oauth_client_id: str = ""
    shopify_oauth_client_secret: str = ""
    shopify_oauth_scopes: str = (
        "write_products,read_products,write_inventory,read_locations,read_shipping,write_shipping"
    )
    whatsapp_bot_number: str = ""
    token_encryption_key: str = ""

    # Step 3: Proactive Shopify webhook alerts, multi-staff roles, and usage/plan limits
    shopify_webhook_secret: str = ""
    low_stock_threshold: int = 5
    free_plan_monthly_limit: int = 0

    host: str = "0.0.0.0"
    port: int = 8000

    _merchant_map: dict[str, MerchantConfig] = PrivateAttr(default_factory=dict)

    @field_validator("whatsapp_app_secret")
    @classmethod
    def require_app_secret(cls, value: str) -> str:
        secret = value.strip()
        if not secret:
            raise ValueError("WHATSAPP_APP_SECRET must be a non-empty string")
        return secret

    @field_validator("shopify_store_domain")
    @classmethod
    def normalize_store_domain(cls, value: str) -> str:
        return normalize_domain(value)

    @field_validator(
        "max_concurrent_uploads",
        "dedup_ttl_seconds",
        "dedup_max_entries",
        "media_batch_window_seconds",
    )
    @classmethod
    def require_positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Value must be >= 1")
        return value

    @field_validator("low_stock_threshold", "free_plan_monthly_limit")
    @classmethod
    def require_non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Value must be >= 0")
        return value

    @model_validator(mode="after")
    def build_merchant_map(self) -> "Settings":
        self.shopify_access_token = self.shopify_access_token.strip()
        self.shopify_client_id = self.shopify_client_id.strip()
        self.shopify_client_secret = self.shopify_client_secret.strip()
        self.merchants_json = self.merchants_json.strip()
        self.ai_gateway_api_key = self.ai_gateway_api_key.strip()
        self.openai_api_key = self.openai_api_key.strip()
        self.database_url = self.database_url.strip()
        self.app_base_url = self.app_base_url.strip().rstrip("/")
        self.shopify_oauth_client_id = self.shopify_oauth_client_id.strip()
        self.shopify_oauth_client_secret = self.shopify_oauth_client_secret.strip()
        self.shopify_oauth_scopes = self.shopify_oauth_scopes.strip() or (
            "write_products,read_products,write_inventory,"
            "read_locations,read_shipping,write_shipping"
        )
        self.whatsapp_bot_number = normalize_phone(self.whatsapp_bot_number)
        self.token_encryption_key = self.token_encryption_key.strip()
        self.shopify_webhook_secret = (
            self.shopify_webhook_secret.strip() or self.shopify_oauth_client_secret
        )
        if bool(self.shopify_oauth_client_id) != bool(self.shopify_oauth_client_secret):
            raise ValueError(
                "SHOPIFY_OAUTH_CLIENT_ID and SHOPIFY_OAUTH_CLIENT_SECRET must both be set together"
            )
        if self.shopify_oauth_client_id and not self.database_url:
            raise ValueError(
                "DATABASE_URL must be explicitly configured when Shopify OAuth is enabled "
                "(use PostgreSQL in production so OAuth installs survive deploys)"
            )
        if self.app_base_url:
            parsed_app_url = urlparse(self.app_base_url)
            app_host = (parsed_app_url.hostname or "").lower()
            is_local_app = app_host in ("localhost", "127.0.0.1", "::1")
            if parsed_app_url.scheme != "https" and not (
                parsed_app_url.scheme == "http" and is_local_app
            ):
                raise ValueError(
                    "APP_BASE_URL must use https:// for remote deployments "
                    "(http:// is only allowed for localhost/127.0.0.1)."
                )
        using_gateway = bool(self.ai_gateway_api_key and not self.openai_api_key)
        if using_gateway:
            self.openai_api_key = self.ai_gateway_api_key
        default_model = "openai/gpt-4o-mini" if using_gateway else "gpt-4o-mini"
        default_base_url = (
            "https://ai-gateway.vercel.sh/v1" if using_gateway else "https://api.openai.com/v1"
        )
        self.openai_model = self.openai_model.strip() or default_model
        self.openai_base_url = (self.openai_base_url.strip() or default_base_url).rstrip("/")
        self.openai_transcription_api_key = self.openai_transcription_api_key.strip()
        self.openai_transcription_base_url = self.openai_transcription_base_url.strip().rstrip("/")
        self.openai_transcription_model = self.openai_transcription_model.strip() or "whisper-1"
        if self.openai_transcription_base_url:
            parsed_tr = urlparse(self.openai_transcription_base_url)
            tr_host = (parsed_tr.hostname or "").lower()
            is_local_tr = tr_host in ("localhost", "127.0.0.1", "::1")
            if parsed_tr.scheme != "https" and not (parsed_tr.scheme == "http" and is_local_tr):
                raise ValueError(
                    "OPENAI_TRANSCRIPTION_BASE_URL must use https:// for remote endpoints "
                    "(http:// is only allowed for localhost/127.0.0.1)."
                )
        if self.openai_api_key:
            parsed_url = urlparse(self.openai_base_url)
            host = (parsed_url.hostname or "").lower()
            is_local = host in ("localhost", "127.0.0.1", "::1")
            if parsed_url.scheme != "https" and not (parsed_url.scheme == "http" and is_local):
                raise ValueError(
                    "OPENAI_BASE_URL must use https:// for remote endpoints "
                    "(http:// is only allowed for localhost/127.0.0.1)."
                )

        merchant_map: dict[str, MerchantConfig] = {}

        # 1. Multi-merchant JSON mapping (parsed first so senders covered by it don't
        # require default single-merchant SHOPIFY_* settings)
        if self.merchants_json:
            try:
                parsed = json.loads(self.merchants_json)
            except json.JSONDecodeError as exc:
                raise ValueError("MERCHANTS_JSON must be valid JSON") from exc
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError(
                    "MERCHANTS_JSON must be a non-empty JSON object mapping phone -> config"
                )
            for raw_phone, raw_cfg in parsed.items():
                phone = normalize_phone(str(raw_phone))
                if not phone:
                    raise ValueError("MERCHANTS_JSON keys must be valid phone numbers")
                if not isinstance(raw_cfg, dict):
                    raise ValueError(f"MERCHANTS_JSON entry for {phone} must be a JSON object")
                cfg_data = dict(raw_cfg)
                cfg_data.setdefault("api_version", self.shopify_api_version)
                merchant_map[phone] = MerchantConfig(**cfg_data)

        # 2. Single-merchant configuration (backwards-compatible; only required when
        # MERCHANTS_JSON is not set or when WHATSAPP_ALLOWED_SENDERS includes a sender
        # not already mapped in MERCHANTS_JSON)
        raw_senders = [
            normalize_phone(item)
            for item in self.whatsapp_allowed_senders.split(",")
            if item.strip()
        ]
        senders = [num for num in raw_senders if num]
        unmapped_senders = [num for num in senders if num not in merchant_map]
        has_single_shopify = bool(
            self.shopify_store_domain
            or self.shopify_access_token
            or self.shopify_client_id
            or self.shopify_client_secret
        )

        if unmapped_senders or (not merchant_map and (has_single_shopify or bool(senders))):
            if not self.shopify_store_domain:
                raise ValueError(
                    "SHOPIFY_STORE_DOMAIN must be set when using single-merchant configuration"
                )
            default_merchant = MerchantConfig(
                store_domain=self.shopify_store_domain,
                access_token=self.shopify_access_token,
                client_id=self.shopify_client_id,
                client_secret=self.shopify_client_secret,
                api_version=self.shopify_api_version,
            )
            if not senders and not merchant_map:
                raise ValueError("WHATSAPP_ALLOWED_SENDERS must contain at least one phone number")
            for sender in unmapped_senders:
                merchant_map[sender] = default_merchant

        has_oauth_or_db = bool(
            self.database_url or (self.shopify_oauth_client_id and self.shopify_oauth_client_secret)
        )
        if not merchant_map and not has_oauth_or_db:
            raise ValueError(
                "Configure single-merchant (WHATSAPP_ALLOWED_SENDERS + SHOPIFY_*), "
                "multi-merchant MERCHANTS_JSON, or self-serve OAuth/DATABASE_URL"
            )

        self.whatsapp_allowed_senders = ",".join(merchant_map.keys())
        self._merchant_map = merchant_map
        return self

    @property
    def oauth_enabled(self) -> bool:
        return bool(self.shopify_oauth_client_id and self.shopify_oauth_client_secret)

    @property
    def merchant_map(self) -> dict[str, MerchantConfig]:
        return dict(self._merchant_map)

    @property
    def allowed_senders(self) -> frozenset[str]:
        return frozenset(self._merchant_map.keys())

    def get_merchant(self, sender: str) -> MerchantConfig | None:
        return self._merchant_map.get(normalize_phone(sender))


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()  # type: ignore[call-arg]
