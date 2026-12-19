"""Persistent SQLite/PostgreSQL store for self-serve Shopify OAuth onboarding."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    insert,
    inspect,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from shopify_bot.config import MerchantConfig, normalize_domain, normalize_phone

_ENC_PREFIX = "enc:"

metadata = MetaData()

shops_table = Table(
    "shops",
    metadata,
    Column("shop_domain", String(255), primary_key=True),
    Column("access_token", Text, nullable=False),
    Column("refresh_token", Text, nullable=True),
    Column("access_token_expires_at", Float, nullable=True),
    Column("scopes", Text, nullable=False, default=""),
    Column("api_version", String(32), nullable=False, default="2024-10"),
    Column("created_at", Float, nullable=False),
    Column("updated_at", Float, nullable=False),
)

phone_links_table = Table(
    "phone_links",
    metadata,
    Column("phone", String(32), primary_key=True),
    Column(
        "shop_domain",
        String(255),
        ForeignKey("shops.shop_domain", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("role", String(32), nullable=False, default="owner"),
    Column("linked_at", Float, nullable=False),
)

oauth_states_table = Table(
    "oauth_states",
    metadata,
    Column("state", String(128), primary_key=True),
    Column("shop_domain", String(255), nullable=False),
    Column("expires_at", Float, nullable=False),
)

pairing_codes_table = Table(
    "pairing_codes",
    metadata,
    Column("code", String(16), primary_key=True),
    Column(
        "shop_domain",
        String(255),
        ForeignKey("shops.shop_domain", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("role", String(32), nullable=False, default="owner"),
    Column("expires_at", Float, nullable=False),
    Column("used_by_phone", String(32), nullable=True),
)

pairing_rate_limits_table = Table(
    "pairing_rate_limits",
    metadata,
    Column("phone", String(32), primary_key=True),
    Column("failed_count", Integer, nullable=False, default=0),
    Column("window_started_at", Float, nullable=False),
)

shop_plans_table = Table(
    "shop_plans",
    metadata,
    Column(
        "shop_domain",
        String(255),
        ForeignKey("shops.shop_domain", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("plan", String(32), nullable=False, default="free"),
    Column("monthly_limit", Integer, nullable=True),
    Column("updated_at", Float, nullable=False),
)

monthly_usage_table = Table(
    "monthly_usage",
    metadata,
    Column(
        "shop_domain",
        String(255),
        ForeignKey("shops.shop_domain", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("year_month", String(7), primary_key=True),
    Column("actions_count", Integer, nullable=False, default=0),
    Column("updated_at", Float, nullable=False),
)


def current_year_month() -> str:
    """Return the current UTC YYYY-MM bucket for monthly usage counters."""
    return datetime.now(timezone.utc).strftime("%Y-%m")


_MAX_PAIRING_FAILURES = 5
_PAIRING_RATE_WINDOW_SECONDS = 900.0


@dataclass(frozen=True)
class LinkedMerchant:
    """A WhatsApp phone number linked to a Shopify store in the database."""

    phone: str
    shop_domain: str
    role: str
    merchant: MerchantConfig


def _normalize_database_url(database_url: str) -> str:
    """Rewrite postgres:// / postgresql:// URLs to use the installed psycopg v3 driver."""
    url = database_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def _build_fernet(secret_key: str) -> Fernet | None:
    cleaned = secret_key.strip()
    if not cleaned:
        return None
    try:
        return Fernet(cleaned.encode("utf-8"))
    except ValueError as exc:
        raise ValueError(
            "TOKEN_ENCRYPTION_KEY must be a valid 32-byte url-safe base64 Fernet key "
            '(generate one with: python -c "from cryptography.fernet import Fernet; '
            'print(Fernet.generate_key().decode())")'
        ) from exc


class MerchantStore:
    """SQLite/PostgreSQL persistence for OAuth shops, phone links, and pairing codes."""

    def __init__(
        self,
        database_url: str,
        *,
        encryption_key: str = "",
        default_api_version: str = "2024-10",
    ) -> None:
        normalized_url = _normalize_database_url(database_url)
        engine_kwargs: dict[str, Any] = {"future": True}
        if normalized_url.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in normalized_url:
                engine_kwargs["poolclass"] = StaticPool
        else:
            engine_kwargs["pool_pre_ping"] = True

        self.engine: Engine = create_engine(normalized_url, **engine_kwargs)
        self._fernet = _build_fernet(encryption_key)
        self._default_api_version = default_api_version
        metadata.create_all(self.engine)
        self._ensure_shop_token_columns()

    def _ensure_shop_token_columns(self) -> None:
        """Add refresh_token and access_token_expires_at to pre-existing shops tables."""
        existing_cols = {col["name"] for col in inspect(self.engine).get_columns("shops")}
        with self.engine.begin() as conn:
            if "refresh_token" not in existing_cols:
                conn.execute(text("ALTER TABLE shops ADD COLUMN refresh_token TEXT"))
            if "access_token_expires_at" not in existing_cols:
                conn.execute(
                    text("ALTER TABLE shops ADD COLUMN access_token_expires_at DOUBLE PRECISION")
                )

    def _encrypt_token(self, token: str) -> str:
        if self._fernet is None:
            return token
        encrypted = self._fernet.encrypt(token.encode("utf-8")).decode("utf-8")
        return f"{_ENC_PREFIX}{encrypted}"

    def _decrypt_token(self, stored: str) -> str:
        if not stored.startswith(_ENC_PREFIX):
            return stored
        if self._fernet is None:
            raise ValueError(
                "Stored Shopify token is encrypted but TOKEN_ENCRYPTION_KEY is not configured"
            )
        raw = stored[len(_ENC_PREFIX) :].encode("utf-8")
        try:
            return self._fernet.decrypt(raw).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError(
                "Failed to decrypt stored Shopify token; verify TOKEN_ENCRYPTION_KEY"
            ) from exc

    def create_oauth_state(self, shop_domain: str, *, ttl_seconds: int = 600) -> str:
        """Generate and store a single-use CSRF state nonce for Shopify OAuth."""
        shop = normalize_domain(shop_domain)
        now = time.time()
        state = secrets.token_urlsafe(32)
        with self.engine.begin() as conn:
            conn.execute(delete(oauth_states_table).where(oauth_states_table.c.expires_at < now))
            conn.execute(
                insert(oauth_states_table).values(
                    state=state,
                    shop_domain=shop,
                    expires_at=now + ttl_seconds,
                )
            )
        return state

    def consume_oauth_state(self, state: str, shop_domain: str) -> bool:
        """Atomically verify and consume a single-use OAuth CSRF state nonce."""
        shop = normalize_domain(shop_domain)
        now = time.time()
        with self.engine.begin() as conn:
            res = conn.execute(
                delete(oauth_states_table).where(
                    oauth_states_table.c.state == state,
                    oauth_states_table.c.shop_domain == shop,
                    oauth_states_table.c.expires_at >= now,
                )
            )
            return res.rowcount == 1

    def upsert_shop(
        self,
        shop_domain: str,
        access_token: str,
        *,
        refresh_token: str | None = None,
        access_token_expires_at: float | None = None,
        scopes: str = "",
        api_version: str | None = None,
    ) -> None:
        """Save or update a Shopify store's offline OAuth access token."""
        shop = normalize_domain(shop_domain)
        now = time.time()
        stored_token = self._encrypt_token(access_token.strip())
        stored_refresh = (
            self._encrypt_token(refresh_token.strip())
            if refresh_token and refresh_token.strip()
            else None
        )
        ver = api_version or self._default_api_version
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(shops_table.c.shop_domain).where(shops_table.c.shop_domain == shop)
            ).first()
            if existing is None:
                conn.execute(
                    insert(shops_table).values(
                        shop_domain=shop,
                        access_token=stored_token,
                        refresh_token=stored_refresh,
                        access_token_expires_at=access_token_expires_at,
                        scopes=scopes.strip(),
                        api_version=ver,
                        created_at=now,
                        updated_at=now,
                    )
                )
            else:
                conn.execute(
                    update(shops_table)
                    .where(shops_table.c.shop_domain == shop)
                    .values(
                        access_token=stored_token,
                        refresh_token=stored_refresh,
                        access_token_expires_at=access_token_expires_at,
                        scopes=scopes.strip(),
                        api_version=ver,
                        updated_at=now,
                    )
                )

    def update_shop_tokens(
        self,
        shop_domain: str,
        *,
        access_token: str,
        refresh_token: str | None = None,
        access_token_expires_at: float | None = None,
        expected_access_token: str | None = None,
    ) -> bool:
        """Persist rotated expiring offline access and refresh tokens for a store.

        When ``expected_access_token`` is provided, skips the update and returns ``False``
        if the stored token has already changed (e.g. after an OAuth reconnect).
        """
        shop = normalize_domain(shop_domain)
        now = time.time()
        values: dict[str, Any] = {
            "access_token": self._encrypt_token(access_token.strip()),
            "access_token_expires_at": access_token_expires_at,
            "updated_at": now,
        }
        if refresh_token and refresh_token.strip():
            values["refresh_token"] = self._encrypt_token(refresh_token.strip())
        with self.engine.begin() as conn:
            if expected_access_token is not None:
                row = conn.execute(
                    select(shops_table.c.access_token).where(shops_table.c.shop_domain == shop)
                ).first()
                if row is None or self._decrypt_token(str(row.access_token)) != (
                    expected_access_token
                ):
                    return False
            res = conn.execute(
                update(shops_table).where(shops_table.c.shop_domain == shop).values(**values)
            )
            return res.rowcount > 0

    def create_pairing_code(
        self,
        shop_domain: str,
        *,
        role: str = "owner",
        ttl_seconds: int = 900,
    ) -> str:
        """Create a 6-digit single-use WhatsApp pairing code for a connected store."""
        shop = normalize_domain(shop_domain)
        now = time.time()
        with self.engine.begin() as conn:
            conn.execute(delete(pairing_codes_table).where(pairing_codes_table.c.expires_at < now))
            for _ in range(10):
                code = f"{secrets.randbelow(900000) + 100000}"
                exists = conn.execute(
                    select(pairing_codes_table.c.code).where(pairing_codes_table.c.code == code)
                ).first()
                if exists is None:
                    conn.execute(
                        insert(pairing_codes_table).values(
                            code=code,
                            shop_domain=shop,
                            role=role,
                            expires_at=now + ttl_seconds,
                            used_by_phone=None,
                        )
                    )
                    return code
        raise RuntimeError("Could not allocate a unique pairing code")

    def redeem_pairing_code(self, code: str, phone: str) -> LinkedMerchant | None:
        """Atomically redeem a 6-digit pairing code and link the sender's WhatsApp phone."""
        cleaned_code = code.strip()
        normalized_phone = normalize_phone(phone)
        if not cleaned_code or not normalized_phone:
            return None
        now = time.time()
        with self.engine.begin() as conn:
            rl = conn.execute(
                select(
                    pairing_rate_limits_table.c.failed_count,
                    pairing_rate_limits_table.c.window_started_at,
                ).where(pairing_rate_limits_table.c.phone == normalized_phone)
            ).first()
            if (
                rl is not None
                and float(rl.window_started_at) >= now - _PAIRING_RATE_WINDOW_SECONDS
                and int(rl.failed_count) >= _MAX_PAIRING_FAILURES
            ):
                return None

            row = conn.execute(
                select(
                    pairing_codes_table.c.shop_domain,
                    pairing_codes_table.c.role,
                ).where(
                    pairing_codes_table.c.code == cleaned_code,
                    pairing_codes_table.c.used_by_phone.is_(None),
                    pairing_codes_table.c.expires_at >= now,
                )
            ).first()
            if row is None:
                self._record_pairing_failure(conn, normalized_phone, rl, now)
                return None

            res = conn.execute(
                update(pairing_codes_table)
                .where(
                    pairing_codes_table.c.code == cleaned_code,
                    pairing_codes_table.c.used_by_phone.is_(None),
                    pairing_codes_table.c.expires_at >= now,
                )
                .values(used_by_phone=normalized_phone)
            )
            if res.rowcount != 1:
                self._record_pairing_failure(conn, normalized_phone, rl, now)
                return None

            conn.execute(
                delete(pairing_rate_limits_table).where(
                    pairing_rate_limits_table.c.phone == normalized_phone
                )
            )

            shop_domain = str(row.shop_domain)
            role = str(row.role)
            existing_link = conn.execute(
                select(phone_links_table.c.phone).where(
                    phone_links_table.c.phone == normalized_phone
                )
            ).first()
            if existing_link is None:
                conn.execute(
                    insert(phone_links_table).values(
                        phone=normalized_phone,
                        shop_domain=shop_domain,
                        role=role,
                        linked_at=now,
                    )
                )
            else:
                conn.execute(
                    update(phone_links_table)
                    .where(phone_links_table.c.phone == normalized_phone)
                    .values(shop_domain=shop_domain, role=role, linked_at=now)
                )

            shop_row = conn.execute(
                select(
                    shops_table.c.shop_domain,
                    shops_table.c.access_token,
                    shops_table.c.refresh_token,
                    shops_table.c.access_token_expires_at,
                    shops_table.c.api_version,
                ).where(shops_table.c.shop_domain == shop_domain)
            ).first()
            if shop_row is None:
                return None

            token = self._decrypt_token(str(shop_row.access_token))
            refresh = (
                self._decrypt_token(str(shop_row.refresh_token)) if shop_row.refresh_token else ""
            )
            merchant = MerchantConfig(
                store_domain=str(shop_row.shop_domain),
                access_token=token,
                refresh_token=refresh,
                access_token_expires_at=(
                    float(shop_row.access_token_expires_at)
                    if shop_row.access_token_expires_at is not None
                    else None
                ),
                api_version=str(shop_row.api_version),
            )
            return LinkedMerchant(
                phone=normalized_phone,
                shop_domain=str(shop_row.shop_domain),
                role=role,
                merchant=merchant,
            )

    @staticmethod
    def _record_pairing_failure(conn: Any, phone: str, existing_rl: Any, now: float) -> None:
        if existing_rl is None:
            conn.execute(
                insert(pairing_rate_limits_table).values(
                    phone=phone, failed_count=1, window_started_at=now
                )
            )
        elif float(existing_rl.window_started_at) < now - _PAIRING_RATE_WINDOW_SECONDS:
            conn.execute(
                update(pairing_rate_limits_table)
                .where(pairing_rate_limits_table.c.phone == phone)
                .values(failed_count=1, window_started_at=now)
            )
        else:
            conn.execute(
                update(pairing_rate_limits_table)
                .where(pairing_rate_limits_table.c.phone == phone)
                .values(failed_count=int(existing_rl.failed_count) + 1)
            )

    def get_merchant_by_phone(self, phone: str) -> LinkedMerchant | None:
        """Look up a linked Shopify store by WhatsApp phone number."""
        normalized_phone = normalize_phone(phone)
        if not normalized_phone:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(
                select(
                    phone_links_table.c.phone,
                    phone_links_table.c.role,
                    shops_table.c.shop_domain,
                    shops_table.c.access_token,
                    shops_table.c.refresh_token,
                    shops_table.c.access_token_expires_at,
                    shops_table.c.api_version,
                )
                .select_from(
                    phone_links_table.join(
                        shops_table,
                        phone_links_table.c.shop_domain == shops_table.c.shop_domain,
                    )
                )
                .where(phone_links_table.c.phone == normalized_phone)
            ).first()
            if row is None:
                return None
            token = self._decrypt_token(str(row.access_token))
            refresh = self._decrypt_token(str(row.refresh_token)) if row.refresh_token else ""
            merchant = MerchantConfig(
                store_domain=str(row.shop_domain),
                access_token=token,
                refresh_token=refresh,
                access_token_expires_at=(
                    float(row.access_token_expires_at)
                    if row.access_token_expires_at is not None
                    else None
                ),
                api_version=str(row.api_version),
            )
            return LinkedMerchant(
                phone=str(row.phone),
                shop_domain=str(row.shop_domain),
                role=str(row.role),
                merchant=merchant,
            )

    def list_shop_phones(self, shop_domain: str) -> list[tuple[str, str]]:
        """List all (phone, role) pairs linked to a Shopify store."""
        shop = normalize_domain(shop_domain)
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(phone_links_table.c.phone, phone_links_table.c.role)
                .where(phone_links_table.c.shop_domain == shop)
                .order_by(phone_links_table.c.linked_at.asc())
            ).all()
            return [(str(r.phone), str(r.role)) for r in rows]

    def unlink_phone(self, phone: str) -> bool:
        """Remove a WhatsApp phone link."""
        normalized_phone = normalize_phone(phone)
        if not normalized_phone:
            return False
        with self.engine.begin() as conn:
            res = conn.execute(
                delete(phone_links_table).where(phone_links_table.c.phone == normalized_phone)
            )
            return res.rowcount > 0

    def clear_shop_links(self, shop_domain: str) -> None:
        """Revoke all existing phone links and pending pairing codes for a store on reinstall."""
        shop = normalize_domain(shop_domain)
        with self.engine.begin() as conn:
            conn.execute(delete(phone_links_table).where(phone_links_table.c.shop_domain == shop))
            conn.execute(
                delete(pairing_codes_table).where(pairing_codes_table.c.shop_domain == shop)
            )

    def list_shop_owner_phones(self, shop_domain: str) -> list[str]:
        """List WhatsApp phone numbers with the 'owner' role for a Shopify store."""
        shop = normalize_domain(shop_domain)
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(phone_links_table.c.phone)
                .where(
                    phone_links_table.c.shop_domain == shop,
                    phone_links_table.c.role == "owner",
                )
                .order_by(phone_links_table.c.linked_at.asc())
            ).all()
            return [str(r.phone) for r in rows]

    def remove_staff_phone(self, shop_domain: str, target_phone: str) -> tuple[bool, str]:
        """Remove a linked 'staff' phone from a store (refuses to remove owners or other shops)."""
        shop = normalize_domain(shop_domain)
        normalized = normalize_phone(target_phone)
        if not normalized:
            return False, "Please provide a valid phone number (with country code)."
        with self.engine.begin() as conn:
            row = conn.execute(
                select(phone_links_table.c.shop_domain, phone_links_table.c.role).where(
                    phone_links_table.c.phone == normalized
                )
            ).first()
            if row is None or str(row.shop_domain) != shop:
                return False, f"Phone {normalized} is not linked to {shop}."
            if str(row.role) == "owner":
                return False, "Cannot remove a store owner via REMOVE STAFF."
            conn.execute(
                delete(phone_links_table).where(
                    phone_links_table.c.phone == normalized,
                    phone_links_table.c.shop_domain == shop,
                    phone_links_table.c.role != "owner",
                )
            )
            return True, f"Removed staff member {normalized} from {shop}."

    def get_shop_plan(self, shop_domain: str) -> tuple[str, int | None]:
        """Return (plan_name, custom_monthly_limit) for a store (defaults to ('free', None))."""
        shop = normalize_domain(shop_domain)
        with self.engine.connect() as conn:
            row = conn.execute(
                select(shop_plans_table.c.plan, shop_plans_table.c.monthly_limit).where(
                    shop_plans_table.c.shop_domain == shop
                )
            ).first()
            if row is None:
                return "free", None
            limit_val = int(row.monthly_limit) if row.monthly_limit is not None else None
            return str(row.plan), limit_val

    def set_shop_plan(
        self,
        shop_domain: str,
        plan: str,
        *,
        monthly_limit: int | None = None,
    ) -> None:
        """Upsert a store's subscription plan ('free' or 'pro') and optional custom limit."""
        shop = normalize_domain(shop_domain)
        cleaned_plan = plan.strip().lower() or "free"
        now = time.time()
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(shop_plans_table.c.shop_domain).where(shop_plans_table.c.shop_domain == shop)
            ).first()
            if existing is not None:
                conn.execute(
                    update(shop_plans_table)
                    .where(shop_plans_table.c.shop_domain == shop)
                    .values(plan=cleaned_plan, monthly_limit=monthly_limit, updated_at=now)
                )
            else:
                conn.execute(
                    insert(shop_plans_table).values(
                        shop_domain=shop,
                        plan=cleaned_plan,
                        monthly_limit=monthly_limit,
                        updated_at=now,
                    )
                )

    def get_monthly_usage(self, shop_domain: str, *, year_month: str | None = None) -> int:
        """Return the number of catalog/inventory actions used by a store this month."""
        shop = normalize_domain(shop_domain)
        ym = year_month or current_year_month()
        with self.engine.connect() as conn:
            row = conn.execute(
                select(monthly_usage_table.c.actions_count).where(
                    monthly_usage_table.c.shop_domain == shop,
                    monthly_usage_table.c.year_month == ym,
                )
            ).first()
            return int(row.actions_count) if row is not None else 0

    def has_remaining_quota(
        self,
        shop_domain: str,
        *,
        default_free_limit: int = 0,
        year_month: str | None = None,
    ) -> tuple[bool, int, int]:
        """Read-only check of whether a store is within its monthly plan quota."""
        shop = normalize_domain(shop_domain)
        ym = year_month or current_year_month()
        plan, custom_limit = self.get_shop_plan(shop)
        if custom_limit is not None:
            effective_limit = custom_limit
        elif plan == "pro":
            effective_limit = 0
        else:
            effective_limit = max(0, int(default_free_limit))
        current = self.get_monthly_usage(shop, year_month=ym)
        allowed = effective_limit == 0 or current < effective_limit
        return allowed, current, effective_limit

    def check_and_increment_usage(
        self,
        shop_domain: str,
        *,
        default_free_limit: int = 0,
        year_month: str | None = None,
    ) -> tuple[bool, int, int]:
        """Atomically check monthly plan quota and increment usage if allowed.

        Returns ``(allowed, current_count, effective_limit)`` where ``effective_limit == 0``
        indicates unlimited usage (e.g. 'pro' plan or no free limit configured).
        """
        shop = normalize_domain(shop_domain)
        ym = year_month or current_year_month()
        now = time.time()
        with self.engine.begin() as conn:
            plan_row = conn.execute(
                select(shop_plans_table.c.plan, shop_plans_table.c.monthly_limit).where(
                    shop_plans_table.c.shop_domain == shop
                )
            ).first()
            plan = str(plan_row.plan) if plan_row is not None else "free"
            custom_limit = (
                int(plan_row.monthly_limit)
                if plan_row is not None and plan_row.monthly_limit is not None
                else None
            )
            if custom_limit is not None:
                effective_limit = custom_limit
            elif plan == "pro":
                effective_limit = 0
            else:
                effective_limit = max(0, int(default_free_limit))

            usage_row = conn.execute(
                select(monthly_usage_table.c.actions_count).where(
                    monthly_usage_table.c.shop_domain == shop,
                    monthly_usage_table.c.year_month == ym,
                )
            ).first()
            current = int(usage_row.actions_count) if usage_row is not None else 0
            if effective_limit > 0 and current >= effective_limit:
                return False, current, effective_limit

            new_count = current + 1
            if usage_row is not None:
                conn.execute(
                    update(monthly_usage_table)
                    .where(
                        monthly_usage_table.c.shop_domain == shop,
                        monthly_usage_table.c.year_month == ym,
                    )
                    .values(actions_count=new_count, updated_at=now)
                )
            else:
                conn.execute(
                    insert(monthly_usage_table).values(
                        shop_domain=shop,
                        year_month=ym,
                        actions_count=new_count,
                        updated_at=now,
                    )
                )
            return True, new_count, effective_limit
