"""Tests for Step 3: Shopify webhook alerts, multi-staff roles, and monthly plan limits."""

import base64
import hashlib
import hmac
import json
from pathlib import Path

import httpx
import respx
from fastapi.testclient import TestClient

from shopify_bot.app import create_app
from shopify_bot.config import Settings
from shopify_bot.store import MerchantStore

APP_SECRET = "test-whatsapp-secret"
WEBHOOK_SECRET = "test-shopify-webhook-secret"


def _sign_wa(body: bytes) -> str:
    return "sha256=" + hmac.new(APP_SECRET.encode(), body, hashlib.sha256).hexdigest()


def _sign_shopify(body: bytes, secret: str = WEBHOOK_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def _make_settings(db_path: Path, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "whatsapp_verify_token": "verify-tok",
        "whatsapp_access_token": "wa-token",
        "whatsapp_phone_number_id": "100200300",
        "whatsapp_app_secret": APP_SECRET,
        "whatsapp_allowed_senders": "",
        "shopify_store_domain": "",
        "shopify_access_token": "",
        "shopify_client_id": "",
        "shopify_client_secret": "",
        "openai_api_key": "sk-test",
        "openai_model": "gpt-4o-mini",
        "openai_base_url": "https://api.openai.com/v1",
        "database_url": f"sqlite:///{db_path}",
        "shopify_webhook_secret": WEBHOOK_SECRET,
        "low_stock_threshold": 5,
        "free_plan_monthly_limit": 0,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[arg-type]


def _post_wa(client: TestClient, message: dict) -> httpx.Response:
    body = json.dumps(
        {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "changes": [
                        {
                            "field": "messages",
                            "value": {"messages": [message]},
                        }
                    ]
                }
            ],
        }
    ).encode()
    return client.post(
        "/webhook",
        content=body,
        headers={"X-Hub-Signature-256": _sign_wa(body), "Content-Type": "application/json"},
    )


def _cmd_json(**overrides: object) -> str:
    base: dict[str, object] = {
        "action": "help",
        "product_id": None,
        "product_query": None,
        "title": None,
        "description": None,
        "price": None,
        "compare_at_price": None,
        "vendor": None,
        "product_type": None,
        "tags": [],
        "collections": [],
        "status": None,
        "options": [],
        "variants": [],
        "inventory_quantity": None,
        "inventory_delta": None,
        "variant_query": None,
        "weight": None,
        "weight_unit": None,
        "requires_shipping": None,
        "shipping_profile": None,
        "clarification": None,
    }
    base.update(overrides)
    return json.dumps(base)


def _seed_store(db_path: Path) -> MerchantStore:
    store = MerchantStore(f"sqlite:///{db_path}")
    store.upsert_shop("demo-store.myshopify.com", "shpat_demo", scopes="write_products")
    owner_code = store.create_pairing_code("demo-store.myshopify.com", role="owner")
    assert store.redeem_pairing_code(owner_code, "919800000001") is not None
    staff_code = store.create_pairing_code("demo-store.myshopify.com", role="staff")
    assert store.redeem_pairing_code(staff_code, "919800000002") is not None
    return store


@respx.mock
def test_shopify_orders_create_webhook_alerts_owners_and_deduplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "alerts.db"
    _seed_store(db_path)
    app = create_app(settings=_make_settings(db_path))
    client = TestClient(app)

    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.alert"}]})
    )

    order_body = json.dumps(
        {
            "name": "#1042",
            "total_price": "2999.00",
            "currency": "INR",
            "customer": {"first_name": "Priya", "last_name": "Sharma"},
            "line_items": [
                {"quantity": 2, "title": "Royal Purple Kurta", "variant_title": "M"},
            ],
        }
    ).encode()

    # Invalid HMAC is rejected with 401
    bad = client.post(
        "/webhooks/shopify/orders-create",
        content=order_body,
        headers={
            "X-Shopify-Hmac-Sha256": "invalid",
            "X-Shopify-Shop-Domain": "demo-store.myshopify.com",
        },
    )
    assert bad.status_code == 401

    headers = {
        "X-Shopify-Hmac-Sha256": _sign_shopify(order_body),
        "X-Shopify-Shop-Domain": "demo-store.myshopify.com",
        "X-Shopify-Webhook-Id": "wh-order-1042",
    }
    resp = client.post("/webhooks/shopify/orders-create", content=order_body, headers=headers)
    assert resp.status_code == 200
    assert resp.json()["recipients"] == 1  # owner only, not staff
    assert wa_route.call_count == 1
    sent_payload = json.loads(wa_route.calls[0].request.content)
    assert sent_payload["to"] == "919800000001"
    assert "New Order #1042!" in sent_payload["text"]["body"]
    assert "INR 2999.00" in sent_payload["text"]["body"]

    # Retry with same X-Shopify-Webhook-Id is deduplicated
    dup = client.post("/webhooks/shopify/orders-create", content=order_body, headers=headers)
    assert dup.status_code == 200
    assert dup.json()["status"] == "duplicate"
    assert wa_route.call_count == 1


@respx.mock
def test_shopify_inventory_update_alerts_only_at_or_below_threshold(tmp_path: Path) -> None:
    db_path = tmp_path / "inv.db"
    _seed_store(db_path)
    app = create_app(settings=_make_settings(db_path, low_stock_threshold=5))
    client = TestClient(app)

    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.inv"}]})
    )

    # Above threshold (12 > 5): no alert
    ok_body = json.dumps({"inventory_item_id": 555, "available": 12}).encode()
    r1 = client.post(
        "/webhooks/shopify/inventory-update",
        content=ok_body,
        headers={
            "X-Shopify-Hmac-Sha256": _sign_shopify(ok_body),
            "X-Shopify-Shop-Domain": "demo-store.myshopify.com",
            "X-Shopify-Webhook-Id": "wh-inv-1",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["alerted"] is False
    assert wa_route.call_count == 0

    # At or below threshold (2 <= 5): sends low-stock alert to owner
    low_body = json.dumps({"inventory_item_id": 555, "available": 2}).encode()
    r2 = client.post(
        "/webhooks/shopify/inventory-update",
        content=low_body,
        headers={
            "X-Shopify-Hmac-Sha256": _sign_shopify(low_body),
            "X-Shopify-Shop-Domain": "demo-store.myshopify.com",
            "X-Shopify-Webhook-Id": "wh-inv-2",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["alerted"] is True
    assert wa_route.call_count == 1
    body_text = json.loads(wa_route.calls[0].request.content)["text"]["body"]
    assert "Low Stock (2 left)" in body_text


@respx.mock
def test_staff_role_enforces_draft_creation_and_blocks_publish_and_team_management(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "roles.db"
    _seed_store(db_path)
    app = create_app(settings=_make_settings(db_path))
    client = TestClient(app)

    respx.get("https://graph.facebook.com/v21.0/img-staff").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img-staff", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img-staff").mock(
        return_value=httpx.Response(200, content=b"jpeg-bytes")
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": _cmd_json(
                                    action="create",
                                    title="Staff Kurta",
                                    description="Cotton kurta",
                                    price="1499.00",
                                    status="active",
                                )
                            }
                        }
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": _cmd_json(
                                    action="set_status",
                                    product_query="Staff Kurta",
                                    status="active",
                                )
                            }
                        }
                    ]
                },
            ),
        ]
    )
    create_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 901,
                    "title": "Staff Kurta",
                    "handle": "staff-kurta",
                    "status": "draft",
                    "variants": [{"id": 1, "price": "1499.00"}],
                }
            },
        )
    )
    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    # 1. Staff creates a product -> forced to draft
    r1 = _post_wa(
        client,
        {
            "from": "919800000002",
            "id": "w-staff-create",
            "type": "image",
            "image": {"id": "img-staff", "caption": "Staff Kurta 1499 active"},
        },
    )
    assert r1.status_code == 200
    assert create_route.call_count == 1
    sent_product = json.loads(create_route.calls[0].request.content)["product"]
    assert sent_product["status"] == "draft"
    reply1 = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "Created as Draft" in reply1

    # 2. Staff tries to publish -> blocked
    r2 = _post_wa(
        client,
        {
            "from": "919800000002",
            "id": "w-staff-pub",
            "type": "text",
            "text": {"body": "Publish Staff Kurta"},
        },
    )
    assert r2.status_code == 200
    reply2 = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "only a store owner can edit, publish, or archive" in reply2.lower()

    # 3. Owner lists & removes staff
    _post_wa(
        client,
        {"from": "919800000001", "id": "w-list", "type": "text", "text": {"body": "LIST STAFF"}},
    )
    list_reply = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "919800000002 (staff)" in list_reply

    _post_wa(
        client,
        {
            "from": "919800000001",
            "id": "w-rm",
            "type": "text",
            "text": {"body": "REMOVE STAFF 919800000002"},
        },
    )
    rm_reply = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "Removed staff member 919800000002" in rm_reply


@respx.mock
def test_monthly_plan_limit_enforced_and_pro_upgrade_lifts_cap(tmp_path: Path) -> None:
    db_path = tmp_path / "limits.db"
    store = _seed_store(db_path)
    app = create_app(
        settings=_make_settings(db_path, free_plan_monthly_limit=1),
        merchant_store=store,
    )
    client = TestClient(app)

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": _cmd_json(
                                action="set_status",
                                product_id=77,
                                status="draft",
                            )
                        }
                    }
                ]
            },
        )
    )
    respx.get("https://demo-store.myshopify.com/admin/api/2024-10/products/77.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 77,
                    "title": "Linen Shirt",
                    "handle": "linen-shirt",
                    "status": "active",
                    "variants": [{"id": 1, "price": "1999.00"}],
                }
            },
        )
    )
    shopify_put = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/77.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 77,
                    "title": "Linen Shirt",
                    "handle": "linen-shirt",
                    "status": "draft",
                    "variants": [{"id": 1, "price": "1999.00"}],
                }
            },
        )
    )
    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.u"}]})
    )

    # 1st action succeeds (1/1)
    _post_wa(
        client,
        {"from": "919800000001", "id": "w-act-1", "type": "text", "text": {"body": "Draft #77"}},
    )
    assert shopify_put.call_count == 1

    # USAGE command reports 1 / 1
    _post_wa(
        client,
        {"from": "919800000001", "id": "w-usage", "type": "text", "text": {"body": "USAGE"}},
    )
    usage_reply = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "Plan: free" in usage_reply
    assert "1 / 1" in usage_reply

    # 2nd action blocked by free plan limit
    _post_wa(
        client,
        {"from": "919800000001", "id": "w-act-2", "type": "text", "text": {"body": "Draft #77"}},
    )
    assert shopify_put.call_count == 1
    limit_reply = json.loads(wa_route.calls[-1].request.content)["text"]["body"]
    assert "Monthly limit reached (1/1" in limit_reply

    # Upgrade to pro -> unlimited
    store.set_shop_plan("demo-store.myshopify.com", "pro")
    _post_wa(
        client,
        {"from": "919800000001", "id": "w-act-3", "type": "text", "text": {"body": "Draft #77"}},
    )
    assert shopify_put.call_count == 2
