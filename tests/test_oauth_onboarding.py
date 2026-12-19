"""Tests for self-serve 1-click Shopify OAuth, persistent MerchantStore, and WhatsApp pairing."""

import hashlib
import hmac
import json
import re
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest
import respx
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import select

from shopify_bot.app import create_app
from shopify_bot.config import Settings
from shopify_bot.oauth import validate_myshopify_domain, verify_shopify_oauth_hmac
from shopify_bot.store import MerchantStore, shops_table

_TEST_FERNET_KEY = Fernet.generate_key().decode()


def _make_oauth_settings(
    *,
    database_url: str = "sqlite:///:memory:",
    token_encryption_key: str = _TEST_FERNET_KEY,
) -> Settings:
    return Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret="test-app-secret",
        whatsapp_allowed_senders="",
        shopify_store_domain="",
        shopify_access_token="",
        shopify_client_id="",
        shopify_client_secret="",
        merchants_json="",
        openai_api_key="",
        ai_gateway_api_key="",
        database_url=database_url,
        app_base_url="https://bot.example.com",
        shopify_oauth_client_id="oauth-client-id",
        shopify_oauth_client_secret="oauth-client-secret",
        whatsapp_bot_number="15556497710",
        token_encryption_key=token_encryption_key,
    )


def _sign_whatsapp(body: bytes, secret: str = "test-app-secret") -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _sign_shopify_oauth(params: dict[str, str], secret: str = "oauth-client-secret") -> str:
    sorted_items = sorted(params.items(), key=lambda item: item[0])
    msg = urlencode(sorted_items)
    return hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()


def _post_wa(client: TestClient, message: dict[str, Any]) -> httpx.Response:
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{"changes": [{"field": "messages", "value": {"messages": [message]}}]}],
    }
    raw = json.dumps(payload).encode()
    return client.post(
        "/webhook",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": _sign_whatsapp(raw),
        },
    )


def test_store_encrypts_tokens_and_enforces_single_use_states_and_codes() -> None:
    with pytest.raises(ValueError, match="Fernet key"):
        MerchantStore("sqlite:///:memory:", encryption_key="weak-passphrase")

    store = MerchantStore("sqlite:///:memory:", encryption_key=_TEST_FERNET_KEY)

    # CSRF state is single-use and shop-bound
    state = store.create_oauth_state("demo-a.myshopify.com")
    assert store.consume_oauth_state(state, "other.myshopify.com") is False
    assert store.consume_oauth_state(state, "demo-a.myshopify.com") is True
    assert store.consume_oauth_state(state, "demo-a.myshopify.com") is False

    # Token is encrypted at rest
    store.upsert_shop("demo-a.myshopify.com", "shpat_live_secret_123", scopes="write_products")
    with store.engine.connect() as conn:
        raw_stored = conn.execute(
            select(shops_table.c.access_token).where(
                shops_table.c.shop_domain == "demo-a.myshopify.com"
            )
        ).scalar_one()
    assert raw_stored.startswith("enc:")
    assert "shpat_live_secret_123" not in raw_stored

    # Pairing code is single-use and decrypts token cleanly on lookup
    code = store.create_pairing_code("demo-a.myshopify.com", role="owner")
    assert len(code) == 6 and code.isdigit()

    linked = store.redeem_pairing_code(code, "+91 98765 43210")
    assert linked is not None
    assert linked.shop_domain == "demo-a.myshopify.com"
    assert linked.role == "owner"
    assert linked.merchant.access_token == "shpat_live_secret_123"

    # Replay fails
    assert store.redeem_pairing_code(code, "919999999999") is None

    # Rate limit blocks brute-force pairing guesses after 5 failed attempts
    valid_code = store.create_pairing_code("demo-a.myshopify.com", role="staff")
    attacker = "911111111111"
    for guess in ("000001", "000002", "000003", "000004", "000005"):
        assert store.redeem_pairing_code(guess, attacker) is None
    assert store.redeem_pairing_code(valid_code, attacker) is None
    # Unrelated phone can still redeem the valid code
    assert store.redeem_pairing_code(valid_code, "912222222222") is not None
    assert store.unlink_phone("912222222222") is True

    # Lookup by phone works
    fetched = store.get_merchant_by_phone("919876543210")
    assert fetched is not None
    assert fetched.merchant.access_token == "shpat_live_secret_123"
    assert store.list_shop_phones("demo-a.myshopify.com") == [("919876543210", "owner")]
    assert store.unlink_phone("919876543210") is True
    assert store.get_merchant_by_phone("919876543210") is None


def test_validate_myshopify_domain_and_hmac() -> None:
    with pytest.raises(ValueError, match="DATABASE_URL"):
        _make_oauth_settings(database_url="")

    assert validate_myshopify_domain("cool-shop") == "cool-shop.myshopify.com"
    assert (
        validate_myshopify_domain("https://Cool-Shop.myshopify.com/") == "cool-shop.myshopify.com"
    )
    with pytest.raises(ValueError):
        validate_myshopify_domain("evil.example.com")

    params = {"code": "abc", "shop": "cool-shop.myshopify.com", "state": "xyz"}
    sig = _sign_shopify_oauth(params, "secret123")
    items = [*params.items(), ("hmac", sig)]
    assert verify_shopify_oauth_hmac(items, "secret123") is True
    assert verify_shopify_oauth_hmac(items, "wrong-secret") is False


@respx.mock
def test_full_oauth_onboarding_whatsapp_pairing_and_multi_staff() -> None:
    cfg = _make_oauth_settings()
    store = MerchantStore("sqlite:///:memory:", encryption_key=cfg.token_encryption_key)
    app = create_app(settings=cfg, merchant_store=store)
    client = TestClient(app)

    # 1. Onboarding landing page renders
    connect_resp = client.get("/connect")
    assert connect_resp.status_code == 200
    assert "Connect with Shopify" in connect_resp.text

    # 2. Invalid shop domain is rejected
    bad_start = client.get(
        "/auth/shopify/start", params={"shop": "evil.com"}, follow_redirects=False
    )
    assert bad_start.status_code == 400

    # 3. Valid shop redirects to Shopify OAuth authorize URL
    start_resp = client.get(
        "/auth/shopify/start",
        params={"shop": "new-client-store"},
        follow_redirects=False,
    )
    assert start_resp.status_code == 302
    loc = urlparse(start_resp.headers["location"])
    assert loc.netloc == "new-client-store.myshopify.com"
    assert loc.path == "/admin/oauth/authorize"
    qs = parse_qs(loc.query)
    assert qs["client_id"] == ["oauth-client-id"]
    assert qs["redirect_uri"] == ["https://bot.example.com/auth/shopify/callback"]
    state = qs["state"][0]

    # 4. Callback rejects tampered HMAC
    bad_cb = client.get(
        "/auth/shopify/callback",
        params={
            "shop": "new-client-store.myshopify.com",
            "code": "auth-code-1",
            "state": state,
            "hmac": "0" * 64,
        },
    )
    assert bad_cb.status_code == 400

    # 5. Valid callback exchanges code for offline token and shows 6-digit LINK code + wa.me link
    token_route = respx.post(
        "https://new-client-store.myshopify.com/admin/oauth/access_token"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "access_token": "shpat_oauth_offline_token",
                "scope": "write_products,read_products",
            },
        )
    )
    cb_params = {
        "shop": "new-client-store.myshopify.com",
        "code": "auth-code-1",
        "state": state,
        "timestamp": "1797671800",
    }
    cb_params["hmac"] = _sign_shopify_oauth(cb_params)
    cb_resp = client.get("/auth/shopify/callback", params=cb_params)
    assert cb_resp.status_code == 200
    assert token_route.call_count == 1
    assert "new-client-store.myshopify.com" in cb_resp.text
    assert "https://wa.me/15556497710?text=LINK%20" in cb_resp.text

    match = re.search(r"LINK (\d{6})", cb_resp.text)
    assert match is not None
    pairing_code = match.group(1)

    # Replaying callback state must fail
    replay_cb = client.get("/auth/shopify/callback", params=cb_params)
    assert replay_cb.status_code == 400

    # 6. Seller sends "LINK <code>" on WhatsApp -> linked as owner
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )
    pair_resp = _post_wa(
        client,
        {
            "from": "919876500001",
            "id": "w-link-1",
            "type": "text",
            "text": {"body": f"LINK {pairing_code}"},
        },
    )
    assert pair_resp.status_code == 200
    assert pair_resp.json()["queued"] == 1
    last_reply = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Connected to new-client-store.myshopify.com (owner)" in last_reply

    # 7. Newly linked owner uploads a product via WhatsApp -> saved to their store
    respx.get("https://graph.facebook.com/v21.0/media-1").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/m1", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/m1").mock(
        return_value=httpx.Response(200, content=b"jpeg-bytes")
    )
    create_route = respx.post(
        "https://new-client-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 777,
                    "title": "Silk Dupatta",
                    "handle": "silk-dupatta",
                    "variants": [{"id": 1, "price": "1499.00"}],
                }
            },
        )
    )
    upload_resp = _post_wa(
        client,
        {
            "from": "919876500001",
            "id": "w-prod-1",
            "type": "image",
            "image": {"id": "media-1", "caption": "Silk Dupatta | 1499 | Handwoven silk"},
        },
    )
    assert upload_resp.status_code == 200
    assert create_route.call_count == 1
    assert create_route.calls.last.request.headers["X-Shopify-Access-Token"] == (
        "shpat_oauth_offline_token"
    )

    # 8. Owner texts "ADD STAFF" -> generates one-time staff code -> staff links & is non-owner
    _post_wa(
        client,
        {
            "from": "919876500001",
            "id": "w-staff-req",
            "type": "text",
            "text": {"body": "ADD STAFF"},
        },
    )
    staff_reply = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    staff_match = re.search(r"LINK (\d{6})", staff_reply)
    assert staff_match is not None
    staff_code = staff_match.group(1)

    _post_wa(
        client,
        {
            "from": "919876500002",
            "id": "w-staff-link",
            "type": "text",
            "text": {"body": f"LINK {staff_code}"},
        },
    )
    linked_staff_reply = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Connected to new-client-store.myshopify.com (staff)" in linked_staff_reply

    # Staff cannot generate further staff codes
    _post_wa(
        client,
        {
            "from": "919876500002",
            "id": "w-staff-deny",
            "type": "text",
            "text": {"body": "ADD STAFF"},
        },
    )
    deny_reply = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Only the store owner" in deny_reply

    # 9. Reinstalling OAuth for the same shop revokes all previous owner/staff links
    reinstall_start = client.get(
        "/auth/shopify/start",
        params={"shop": "new-client-store.myshopify.com"},
        follow_redirects=False,
    )
    reinstall_state = parse_qs(urlparse(reinstall_start.headers["location"]).query)["state"][0]
    reinstall_params = {
        "shop": "new-client-store.myshopify.com",
        "code": "auth-code-2",
        "state": reinstall_state,
        "timestamp": "1797671900",
    }
    reinstall_params["hmac"] = _sign_shopify_oauth(reinstall_params)
    reinstall_cb = client.get("/auth/shopify/callback", params=reinstall_params)
    assert reinstall_cb.status_code == 200
    assert store.list_shop_phones("new-client-store.myshopify.com") == []
    assert store.get_merchant_by_phone("919876500001") is None
    assert store.get_merchant_by_phone("919876500002") is None


@respx.mock
def test_batched_link_and_upload_hits_new_store_and_clears_prior_photo_buffer() -> None:
    cfg = _make_oauth_settings()
    store = MerchantStore("sqlite:///:memory:", encryption_key=cfg.token_encryption_key)
    store.upsert_shop("store-a.myshopify.com", "shpat_a")
    store.upsert_shop("store-b.myshopify.com", "shpat_b")
    code_a = store.create_pairing_code("store-a.myshopify.com", role="owner")
    assert store.redeem_pairing_code(code_a, "919900112233") is not None
    code_b = store.create_pairing_code("store-b.myshopify.com", role="owner")

    app = create_app(settings=cfg, merchant_store=store)
    client = TestClient(app)

    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )
    respx.get("https://graph.facebook.com/v21.0/img-from-a").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/a", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/a").mock(
        return_value=httpx.Response(200, content=b"old-store-a-photo")
    )
    respx.get("https://graph.facebook.com/v21.0/img-from-b").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/b", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/b").mock(
        return_value=httpx.Response(200, content=b"new-store-b-photo")
    )
    store_b_create = respx.post(
        "https://store-b.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 999,
                    "title": "New Store B Item",
                    "handle": "new-store-b-item",
                    "variants": [{"id": 1, "price": "500.00"}],
                }
            },
        )
    )

    # Buffer a captionless photo while still linked to store-a
    _post_wa(
        client,
        {
            "from": "919900112233",
            "id": "w-buf-a",
            "type": "image",
            "image": {"id": "img-from-a"},
        },
    )

    # Send a single batched webhook: LINK to store-b + create product immediately after
    batched_payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {
                                    "from": "919900112233",
                                    "id": "w-link-b",
                                    "type": "text",
                                    "text": {"body": f"LINK {code_b}"},
                                },
                                {
                                    "from": "919900112233",
                                    "id": "w-prod-b",
                                    "type": "image",
                                    "image": {
                                        "id": "img-from-b",
                                        "caption": "New Store B Item | 500 | Fresh item",
                                    },
                                },
                            ]
                        },
                    }
                ]
            }
        ],
    }
    raw = json.dumps(batched_payload).encode()
    resp = client.post(
        "/webhook",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": _sign_whatsapp(raw),
        },
    )
    assert resp.status_code == 200
    assert resp.json()["queued"] == 2
    assert store_b_create.call_count == 1
    sent_body = json.loads(store_b_create.calls.last.request.content)
    # Only the new store-b photo is attached; buffered store-a photo was cleared on re-link
    assert len(sent_body["product"]["images"]) == 1


@respx.mock
def test_oauth_callback_requests_expiring_token_and_auto_refreshes(tmp_path) -> None:
    import time

    from shopify_bot.shopify import ShopifyClient

    db_url = f"sqlite:///{tmp_path / 'expiring.db'}"
    fernet_key = Fernet.generate_key().decode()
    cfg = _make_oauth_settings(database_url=db_url, token_encryption_key=fernet_key)
    app = create_app(settings=cfg)
    client = TestClient(app)

    start_resp = client.get(
        "/auth/shopify/start",
        params={"shop": "expiring-store.myshopify.com"},
        follow_redirects=False,
    )
    assert start_resp.status_code == 302
    state = parse_qs(urlparse(start_resp.headers["location"]).query)["state"][0]

    token_route = respx.post("https://expiring-store.myshopify.com/admin/oauth/access_token").mock(
        return_value=httpx.Response(
            200,
            json={
                "access_token": "shpat_initial_expiring",
                "expires_in": 3600,
                "refresh_token": "shprt_initial_refresh",
                "refresh_token_expires_in": 7776000,
                "scope": "write_products,read_products",
            },
        )
    )
    cb_params = {
        "code": "auth-code-exp",
        "shop": "expiring-store.myshopify.com",
        "state": state,
    }
    cb_params["hmac"] = _sign_shopify_oauth(cb_params, "oauth-client-secret")
    cb_resp = client.get("/auth/shopify/callback", params=cb_params)
    assert cb_resp.status_code == 200
    assert token_route.call_count == 1
    sent_payload = json.loads(token_route.calls.last.request.content)
    assert sent_payload["expiring"] == 1

    # Verify refresh_token is encrypted at rest and decrypted on lookup
    store = MerchantStore(db_url, encryption_key=fernet_key)
    code = store.create_pairing_code("expiring-store.myshopify.com", role="owner")
    linked = store.redeem_pairing_code(code, "+919988776655")
    assert linked is not None
    assert linked.merchant.access_token == "shpat_initial_expiring"
    assert linked.merchant.refresh_token == "shprt_initial_refresh"
    assert linked.merchant.access_token_expires_at is not None

    with store.engine.connect() as conn:
        raw_row = conn.execute(
            shops_table.select().where(shops_table.c.shop_domain == "expiring-store.myshopify.com")
        ).first()
        assert raw_row is not None
        assert str(raw_row.refresh_token).startswith("enc:")
        assert "shprt_initial_refresh" not in str(raw_row.refresh_token)

    # Simulate an expired offline access token -> ShopifyClient refreshes & persists rotated tokens
    refresh_route = respx.post(
        "https://expiring-store.myshopify.com/admin/oauth/access_token"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "access_token": "shpat_rotated_access",
                "expires_in": 3600,
                "refresh_token": "shprt_rotated_refresh",
                "refresh_token_expires_in": 7776000,
            },
        )
    )
    gql_route = respx.post(
        "https://expiring-store.myshopify.com/admin/api/2024-10/graphql.json"
    ).mock(return_value=httpx.Response(200, json={"data": {"shop": {"name": "Expiring Store"}}}))

    import asyncio

    async def _run() -> dict:
        async with httpx.AsyncClient() as http_client:
            shopify_client = ShopifyClient(
                store_domain="expiring-store.myshopify.com",
                access_token="shpat_initial_expiring",
                refresh_token="shprt_initial_refresh",
                access_token_expires_at=time.time() - 10,
                client_id="oauth-client-id",
                client_secret="oauth-client-secret",
                http_client=http_client,
                on_token_refreshed=lambda a, r, exp, prev: store.update_shop_tokens(
                    "expiring-store.myshopify.com",
                    access_token=a,
                    refresh_token=r,
                    access_token_expires_at=exp,
                    expected_access_token=prev,
                ),
            )
            return await shopify_client.graphql("{ shop { name } }")

    data = asyncio.run(_run())
    assert data["shop"]["name"] == "Expiring Store"
    assert refresh_route.call_count == 2
    assert "grant_type=refresh_token" in refresh_route.calls.last.request.content.decode()
    assert (
        "refresh_token=shprt_initial_refresh" in refresh_route.calls.last.request.content.decode()
    )
    assert gql_route.calls.last.request.headers["X-Shopify-Access-Token"] == "shpat_rotated_access"

    reloaded = store.get_merchant_by_phone("919988776655")
    assert reloaded is not None
    assert reloaded.merchant.access_token == "shpat_rotated_access"
    assert reloaded.merchant.refresh_token == "shprt_rotated_refresh"


def test_merchant_store_migrates_legacy_shops_table(tmp_path) -> None:
    from sqlalchemy import create_engine, inspect, text

    db_url = f"sqlite:///{tmp_path / 'legacy.db'}"
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE shops ("
                "shop_domain VARCHAR(255) PRIMARY KEY, "
                "access_token TEXT NOT NULL, "
                "scopes TEXT NOT NULL, "
                "api_version VARCHAR(32) NOT NULL, "
                "created_at FLOAT NOT NULL, "
                "updated_at FLOAT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO shops VALUES "
                "('legacy.myshopify.com', 'shpat_old', 'write_products', '2024-10', 1.0, 1.0)"
            )
        )
    engine.dispose()

    store = MerchantStore(db_url)
    cols = {c["name"] for c in inspect(store.engine).get_columns("shops")}
    assert "refresh_token" in cols
    assert "access_token_expires_at" in cols
    code = store.create_pairing_code("legacy.myshopify.com", role="owner")
    linked = store.redeem_pairing_code(code, "919900001111")
    assert linked is not None
    assert linked.merchant.access_token == "shpat_old"
    assert linked.merchant.refresh_token == ""
