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
        openai_api_key="",
        ai_gateway_api_key="",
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


@respx.mock
def test_multi_merchant_routes_each_sender_to_own_store() -> None:
    respx.get("https://graph.facebook.com/v21.0/media-a").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img/a", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img/a").mock(
        return_value=httpx.Response(200, content=b"img-a")
    )
    respx.get("https://graph.facebook.com/v21.0/media-b").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img/b", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img/b").mock(
        return_value=httpx.Response(200, content=b"img-b")
    )

    store_a_route = respx.post(
        "https://store-a.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201, json={"product": {"id": 101, "title": "Item A", "handle": "item-a"}}
        )
    )
    store_b_route = respx.post(
        "https://store-b.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201, json={"product": {"id": 202, "title": "Item B", "handle": "item-b"}}
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply"}]})
    )

    merchants = {
        "+91 70017-76853": {
            "store_domain": "https://store-a.myshopify.com/",
            "access_token": "shpat_a",
        },
        "919876543210": {
            "store_domain": "store-b.myshopify.com",
            "access_token": "shpat_b",
        },
    }
    cfg = Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret=DEFAULT_APP_SECRET,
        whatsapp_allowed_senders="",
        shopify_store_domain="",
        shopify_access_token="",
        shopify_client_id="",
        shopify_client_secret="",
        merchants_json=json.dumps(merchants),
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    payload_a = _image_webhook_payload("Item A | 100 | From store A", media_id="media-a")
    payload_a["entry"][0]["changes"][0]["value"]["messages"][0]["from"] = "917001776853"
    payload_a["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "wamid.a1"

    payload_b = _image_webhook_payload("Item B | 200 | From store B", media_id="media-b")
    payload_b["entry"][0]["changes"][0]["value"]["messages"][0]["from"] = "919876543210"
    payload_b["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "wamid.b1"

    assert _post_signed(client, payload_a).status_code == 200
    assert _post_signed(client, payload_b).status_code == 200

    assert store_a_route.call_count == 1
    assert store_a_route.calls.last.request.headers["X-Shopify-Access-Token"] == "shpat_a"
    assert store_b_route.call_count == 1
    assert store_b_route.calls.last.request.headers["X-Shopify-Access-Token"] == "shpat_b"
    assert reply_route.call_count == 2


@respx.mock
def test_duplicate_webhook_message_id_is_ignored() -> None:
    respx.get("https://graph.facebook.com/v21.0/media-1").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img/1", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img/1").mock(
        return_value=httpx.Response(200, content=b"fake-jpeg-bytes")
    )
    shopify_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201, json={"product": {"id": 555001, "title": "Blue Shirt", "handle": "blue-shirt"}}
        )
    )
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply1"}]})
    )

    app = create_app(settings=_make_settings())
    client = TestClient(app)

    payload = _image_webhook_payload("Blue Shirt | 49.99 | Breathable linen")
    first = _post_signed(client, payload)
    second = _post_signed(client, payload)

    assert first.status_code == 200
    assert first.json() == {"status": "ok", "queued": 1}
    assert second.status_code == 200
    assert second.json() == {"status": "ok", "queued": 0, "duplicates_ignored": 1}
    assert shopify_route.call_count == 1


@respx.mock
def test_concurrency_semaphore_caps_parallel_uploads() -> None:
    import asyncio

    from shopify_bot.app import process_whatsapp_message

    in_flight = 0
    max_in_flight = 0

    class SlowShopify:
        async def create_product(self, **_kwargs: Any) -> Any:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            from shopify_bot.shopify import ShopifyProduct

            return ShopifyProduct(
                id=1,
                title="T",
                handle="t",
                admin_url="https://x/admin/1",
                storefront_url="https://x/products/t",
                raw={},
            )

    class FakeWhatsApp:
        async def download_media(self, _media_id: str) -> Any:
            from types import SimpleNamespace

            return SimpleNamespace(content=b"jpg", mime_type="image/jpeg", filename="p.jpg")

        async def send_text_message(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    async def _run() -> None:
        sem = asyncio.Semaphore(2)
        wa = FakeWhatsApp()
        sh = SlowShopify()
        msgs = [
            {
                "from": "15551234567",
                "id": f"wamid.{i}",
                "type": "image",
                "image": {"id": f"m{i}", "caption": f"Item {i} | 10 | Desc"},
            }
            for i in range(6)
        ]
        await asyncio.gather(
            *(process_whatsapp_message(m, wa, sh, sem) for m in msgs)  # type: ignore[arg-type]
        )

    asyncio.run(_run())
    assert max_in_flight == 2


def test_merchants_json_overrides_default_store_and_validates_errors() -> None:
    import pytest
    from pydantic import ValidationError

    cfg = Settings(
        whatsapp_verify_token="v",
        whatsapp_access_token="t",
        whatsapp_phone_number_id="1",
        whatsapp_app_secret="s",
        whatsapp_allowed_senders="15551111111,15552222222",
        shopify_store_domain="default.myshopify.com",
        shopify_access_token="shpat_default",
        merchants_json=json.dumps(
            {
                "15552222222": {
                    "store_domain": "override.myshopify.com",
                    "access_token": "shpat_override",
                }
            }
        ),
    )
    m1 = cfg.get_merchant("15551111111")
    m2 = cfg.get_merchant("15552222222")
    assert m1 is not None and m1.store_domain == "default.myshopify.com"
    assert m2 is not None and m2.store_domain == "override.myshopify.com"

    with pytest.raises(ValidationError):
        Settings(
            whatsapp_verify_token="v",
            whatsapp_access_token="t",
            whatsapp_phone_number_id="1",
            whatsapp_app_secret="s",
            merchants_json="not-valid-json",
        )

    # Pure MERCHANTS_JSON mode with no allowed senders ignores leftover SHOPIFY_STORE_DOMAIN
    cfg_pure = Settings(
        whatsapp_verify_token="v",
        whatsapp_access_token="t",
        whatsapp_phone_number_id="1",
        whatsapp_app_secret="s",
        whatsapp_allowed_senders="",
        shopify_store_domain="leftover-store.myshopify.com",
        shopify_access_token="",
        shopify_client_id="",
        shopify_client_secret="",
        merchants_json=json.dumps(
            {
                "917001776853": {
                    "store_domain": "client-a.myshopify.com",
                    "access_token": "shpat_a",
                }
            }
        ),
    )
    client_a = cfg_pure.get_merchant("917001776853")
    assert client_a is not None and client_a.store_domain == "client-a.myshopify.com"

    # Retained WHATSAPP_ALLOWED_SENDERS already covered by MERCHANTS_JSON needs no default store
    cfg_retained = Settings(
        whatsapp_verify_token="v",
        whatsapp_access_token="t",
        whatsapp_phone_number_id="1",
        whatsapp_app_secret="s",
        whatsapp_allowed_senders="917001776853",
        shopify_store_domain="",
        shopify_access_token="",
        shopify_client_id="",
        shopify_client_secret="",
        merchants_json=json.dumps(
            {
                "917001776853": {
                    "store_domain": "client-a.myshopify.com",
                    "access_token": "shpat_a",
                }
            }
        ),
    )
    retained = cfg_retained.get_merchant("917001776853")
    assert retained is not None and retained.store_domain == "client-a.myshopify.com"


@respx.mock
def test_media_timeout_in_batch_does_not_abort_later_uploads() -> None:
    respx.get("https://graph.facebook.com/v21.0/media-timeout").mock(
        side_effect=httpx.ReadTimeout("download timed out")
    )
    respx.get("https://graph.facebook.com/v21.0/media-ok").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img/ok", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img/ok").mock(
        return_value=httpx.Response(200, content=b"ok-bytes")
    )
    shopify_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201, json={"product": {"id": 909, "title": "Second Item", "handle": "second-item"}}
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply"}]})
    )

    app = create_app(settings=_make_settings())
    client = TestClient(app)

    batch_payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "entry-1",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {
                                    "from": "15551234567",
                                    "id": "wamid.batch1",
                                    "type": "image",
                                    "image": {
                                        "id": "media-timeout",
                                        "caption": "First Item | 10 | Fails download",
                                    },
                                },
                                {
                                    "from": "15551234567",
                                    "id": "wamid.batch2",
                                    "type": "image",
                                    "image": {
                                        "id": "media-ok",
                                        "caption": "Second Item | 20 | Must still run",
                                    },
                                },
                            ]
                        },
                    }
                ],
            }
        ],
    }

    resp = _post_signed(client, batch_payload)
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "queued": 2}
    assert shopify_route.call_count == 1
    assert reply_route.call_count == 2
