"""End-to-end tests for the FastAPI WhatsApp webhook server."""

import hashlib
import hmac
import json
from typing import Any

import httpx
import respx
from fastapi.testclient import TestClient

from shopify_bot.app import create_app
from shopify_bot.config import Settings
from shopify_bot.shopify import ShopifyClient
from shopify_bot.whatsapp import WhatsAppClient

DEFAULT_APP_SECRET = "test-app-secret"


def _make_settings(
    *,
    app_secret: str = DEFAULT_APP_SECRET,
    allowed_senders: str = "15551234567",
) -> Settings:
    return Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret=app_secret,
        whatsapp_allowed_senders=allowed_senders,
        shopify_store_domain="demo-store.myshopify.com",
        shopify_access_token="shpat_token",
    )


def _post_signed(
    client: TestClient, payload: dict[str, Any], *, secret: str = DEFAULT_APP_SECRET
) -> Any:
    raw_body = json.dumps(payload).encode("utf-8")
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return client.post(
        "/webhook",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig},
    )


def _image_webhook_payload(caption: str | None, media_id: str = "media-1") -> dict[str, Any]:
    image: dict[str, Any] = {"id": media_id, "mime_type": "image/jpeg"}
    if caption is not None:
        image["caption"] = caption
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {
                                    "from": "15551234567",
                                    "id": "wamid.in1",
                                    "type": "image",
                                    "image": image,
                                }
                            ]
                        },
                    }
                ]
            }
        ],
    }


def test_webhook_get_verification_success_and_failure() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    ok_resp = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "verify-secret",
            "hub.challenge": "123456789",
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.text == "123456789"

    bad_resp = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "wrong-token",
            "hub.challenge": "123456789",
        },
    )
    assert bad_resp.status_code == 403


@respx.mock
def test_end_to_end_create_product_from_image_caption() -> None:
    respx.get("https://graph.facebook.com/v21.0/media-1").mock(
        return_value=httpx.Response(
            200,
            json={"url": "https://lookaside.fbsbx.com/img/1", "mime_type": "image/jpeg"},
        )
    )
    respx.get("https://lookaside.fbsbx.com/img/1").mock(
        return_value=httpx.Response(200, content=b"fake-jpeg-bytes")
    )
    shopify_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 555001,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                }
            },
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply1"}]})
    )

    cfg = _make_settings()
    app = create_app(
        settings=cfg,
        whatsapp_client=WhatsAppClient(
            access_token=cfg.whatsapp_access_token,
            phone_number_id=cfg.whatsapp_phone_number_id,
        ),
        shopify_client=ShopifyClient(
            store_domain=cfg.shopify_store_domain,
            access_token=cfg.shopify_access_token,
        ),
    )
    client = TestClient(app)

    resp = _post_signed(
        client,
        _image_webhook_payload("Blue Linen Shirt | 49.99 | Breathable summer shirt"),
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "queued": 1}

    assert shopify_route.called
    shopify_body = json.loads(shopify_route.calls.last.request.content)
    assert shopify_body["product"]["title"] == "Blue Linen Shirt"
    assert shopify_body["product"]["variants"] == [{"price": "49.99"}]
    assert len(shopify_body["product"]["images"]) == 1

    assert reply_route.called
    reply_body = json.loads(reply_route.calls.last.request.content)
    assert reply_body["to"] == "15551234567"
    assert "Product created!" in reply_body["text"]["body"]
    assert (
        "https://demo-store.myshopify.com/products/blue-linen-shirt" in reply_body["text"]["body"]
    )
    assert "https://demo-store.myshopify.com/admin/products/555001" in reply_body["text"]["body"]


@respx.mock
def test_end_to_end_update_product_text_only() -> None:
    respx.get("https://demo-store.myshopify.com/admin/api/2024-10/products/555001.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 555001,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                    "variants": [{"id": 9001, "price": "49.99"}],
                }
            },
        )
    )
    shopify_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/555001.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 555001,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                }
            },
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply2"}]})
    )

    app = create_app(settings=_make_settings())
    client = TestClient(app)

    update_body = "update 555001 | Blue Linen Shirt | 39.99 | Summer sale"
    payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {
                                    "from": "15551234567",
                                    "id": "wamid.in2",
                                    "type": "text",
                                    "text": {"body": update_body},
                                }
                            ]
                        },
                    }
                ]
            }
        ],
    }
    resp = _post_signed(client, payload)
    assert resp.status_code == 200
    assert shopify_route.called
    assert reply_route.called
    reply_text = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Product updated!" in reply_text


@respx.mock
def test_malformed_caption_replies_with_help() -> None:
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.err1"}]})
    )

    app = create_app(settings=_make_settings())
    client = TestClient(app)

    resp = _post_signed(client, _image_webhook_payload("Missing price and description"))
    assert resp.status_code == 200
    assert reply_route.called
    reply_text = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Invalid format" in reply_text
    assert "Name | Price | Description" in reply_text


def test_status_only_webhook_is_ignored() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    resp = _post_signed(
        client,
        {
            "object": "whatsapp_business_account",
            "entry": [{"changes": [{"field": "messages", "value": {"statuses": [{"id": "1"}]}}]}],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "queued": 0}


def test_webhook_signature_enforced_when_app_secret_set() -> None:
    secret = "super-secret"
    app = create_app(settings=_make_settings(app_secret=secret))
    client = TestClient(app)

    raw_body = json.dumps({"object": "whatsapp_business_account", "entry": []}).encode()

    bad = client.post(
        "/webhook",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=invalid"},
    )
    assert bad.status_code == 403

    valid_sig = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    good = client.post(
        "/webhook",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
    )
    assert good.status_code == 200


@respx.mock
def test_unapproved_sender_is_ignored() -> None:
    shopify_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(return_value=httpx.Response(201, json={"product": {"id": 1}}))

    app = create_app(settings=_make_settings(allowed_senders="15559999999"))
    client = TestClient(app)

    resp = _post_signed(
        client,
        _image_webhook_payload("Blue Linen Shirt | 49.99 | Breathable summer shirt"),
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "queued": 0}
    assert not shopify_route.called


def test_health_ok_with_valid_settings() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_health_returns_503_when_settings_invalid(monkeypatch) -> None:
    for key in (
        "WHATSAPP_VERIFY_TOKEN",
        "WHATSAPP_ACCESS_TOKEN",
        "WHATSAPP_PHONE_NUMBER_ID",
        "WHATSAPP_APP_SECRET",
        "WHATSAPP_ALLOWED_SENDERS",
        "SHOPIFY_STORE_DOMAIN",
        "SHOPIFY_ACCESS_TOKEN",
        "SHOPIFY_CLIENT_ID",
        "SHOPIFY_CLIENT_SECRET",
    ):
        monkeypatch.delenv(key, raising=False)

    app = create_app()
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"detail": "Service misconfigured"}
