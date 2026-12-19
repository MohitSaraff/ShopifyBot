"""Tests for Step 2: voice notes, AI Vision, Confirm/Cancel buttons, and Online Store publish."""

import hashlib
import hmac
import json
from typing import Any

import httpx
import respx
from fastapi.testclient import TestClient

from shopify_bot.app import create_app
from shopify_bot.config import Settings


def _make_settings(*, auto_publish_online_store: bool = False) -> Settings:
    return Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret="test-app-secret",
        whatsapp_allowed_senders="919876543210",
        shopify_store_domain="demo-store.myshopify.com",
        shopify_access_token="shpat_test",
        shopify_client_id="",
        shopify_client_secret="",
        merchants_json="",
        ai_gateway_api_key="",
        openai_api_key="sk-test",
        openai_model="gpt-4o-mini",
        openai_base_url="https://api.openai.com/v1",
        shopify_auto_publish_online_store=auto_publish_online_store,
    )


def _sign(body: bytes) -> str:
    return "sha256=" + hmac.new(b"test-app-secret", body, hashlib.sha256).hexdigest()


def _post_wa(client: TestClient, message: dict[str, Any]) -> httpx.Response:
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{"changes": [{"field": "messages", "value": {"messages": [message]}}]}],
    }
    raw = json.dumps(payload).encode()
    return client.post(
        "/webhook",
        content=raw,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": _sign(raw)},
    )


def _cmd_json(**overrides: Any) -> str:
    base: dict[str, Any] = {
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


@respx.mock
def test_voice_note_transcribes_and_executes_command() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    respx.get("https://graph.facebook.com/v21.0/audio-1").mock(
        return_value=httpx.Response(
            200,
            json={
                "url": "https://lookaside.fbsbx.com/audio-1",
                "mime_type": "audio/ogg; codecs=opus",
            },
        )
    )
    respx.get("https://lookaside.fbsbx.com/audio-1").mock(
        return_value=httpx.Response(200, content=b"OggS-fake-voice-bytes")
    )
    transcribe_route = respx.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "Draft Royal Silk Kurta"})
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": _cmd_json(
                                action="set_status",
                                product_query="Royal Silk Kurta",
                                status="draft",
                            )
                        }
                    }
                ]
            },
        )
    )
    respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "legacyResourceId": "42",
                                    "title": "Royal Silk Kurta",
                                    "handle": "royal-silk-kurta",
                                    "status": "ACTIVE",
                                    "variants": {"edges": []},
                                }
                            }
                        ]
                    }
                }
            },
        )
    )
    status_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/42.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 42,
                    "title": "Royal Silk Kurta",
                    "handle": "royal-silk-kurta",
                    "status": "draft",
                }
            },
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    resp = _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-voice-1",
            "type": "audio",
            "audio": {"id": "audio-1"},
        },
    )
    assert resp.status_code == 200
    assert transcribe_route.call_count == 1
    assert status_route.call_count == 1
    reply_body = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Royal Silk Kurta" in reply_body
    assert "Status: draft" in reply_body


@respx.mock
def test_ai_vision_infers_title_and_description_from_photo_without_double_download() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    meta_route = respx.get("https://graph.facebook.com/v21.0/img-v1").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/v1", "mime_type": "image/jpeg"}
        )
    )
    bin_route = respx.get("https://lookaside.fbsbx.com/v1").mock(
        return_value=httpx.Response(200, content=b"jpeg-photo-bytes")
    )
    llm_route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": _cmd_json(
                                action="create",
                                title="Embroidered Emerald Silk Saree",
                                description="Handcrafted emerald silk saree with zari border.",
                                price="2499.00",
                                product_type="Sarees",
                                tags=["silk", "saree", "festive"],
                            )
                        }
                    }
                ]
            },
        )
    )
    create_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 501,
                    "title": "Embroidered Emerald Silk Saree",
                    "handle": "embroidered-emerald-silk-saree",
                    "variants": [{"id": 1, "price": "2499.00"}],
                }
            },
        )
    )
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    resp = _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-vis-1",
            "type": "image",
            "image": {"id": "img-v1", "caption": "2499"},
        },
    )
    assert resp.status_code == 200
    assert create_route.call_count == 1
    # Image downloaded once and reused for both Vision and Shopify upload
    assert meta_route.call_count == 1
    assert bin_route.call_count == 1
    llm_body = json.loads(llm_route.calls.last.request.content)
    user_content = llm_body["messages"][1]["content"]
    assert isinstance(user_content, list)
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@respx.mock
def test_archive_requests_interactive_confirm_cancel_buttons() -> None:
    app = create_app(settings=_make_settings())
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
                                product_query="Old Jacket",
                                status="archived",
                            )
                        }
                    }
                ]
            },
        )
    )
    respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "products": {
                        "edges": [
                            {
                                "node": {
                                    "legacyResourceId": "88",
                                    "title": "Old Jacket",
                                    "handle": "old-jacket",
                                    "status": "ACTIVE",
                                    "variants": {"edges": []},
                                }
                            }
                        ]
                    }
                }
            },
        )
    )
    archive_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/88.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 88,
                    "title": "Old Jacket",
                    "handle": "old-jacket",
                    "status": "archived",
                }
            },
        )
    )
    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    # 1. Request archive -> sends interactive buttons, does NOT archive yet
    _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-arch-1",
            "type": "text",
            "text": {"body": "Archive Old Jacket"},
        },
    )
    assert archive_route.call_count == 0
    sent = json.loads(wa_route.calls.last.request.content)
    assert sent["type"] == "interactive"
    buttons = sent["interactive"]["action"]["buttons"]
    confirm_id = buttons[0]["reply"]["id"]
    assert confirm_id.startswith("confirm:")

    # 2. Tap Confirm Archive -> executes Shopify status update
    _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-arch-confirm",
            "type": "interactive",
            "interactive": {"type": "button_reply", "button_reply": {"id": confirm_id}},
        },
    )
    assert archive_route.call_count == 1
    reply_text = json.loads(wa_route.calls.last.request.content)["text"]["body"]
    assert "Status: archived" in reply_text

    # 3. Replaying same confirm button does not re-execute
    _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-arch-replay",
            "type": "interactive",
            "interactive": {"type": "button_reply", "button_reply": {"id": confirm_id}},
        },
    )
    assert archive_route.call_count == 1
    replay_text = json.loads(wa_route.calls.last.request.content)["text"]["body"]
    assert "expired" in replay_text.lower()


@respx.mock
def test_auto_publish_online_store_on_publish_command() -> None:
    app = create_app(settings=_make_settings(auto_publish_online_store=True))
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
                                product_query="Festive Kurta",
                                status="active",
                            )
                        }
                    }
                ]
            },
        )
    )
    gql_route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        side_effect=[
            # 1. search_products
            httpx.Response(
                200,
                json={
                    "data": {
                        "products": {
                            "edges": [
                                {
                                    "node": {
                                        "legacyResourceId": "91",
                                        "title": "Festive Kurta",
                                        "handle": "festive-kurta",
                                        "status": "DRAFT",
                                        "variants": {"edges": []},
                                    }
                                }
                            ]
                        }
                    }
                },
            ),
            # 2. publications lookup
            httpx.Response(
                200,
                json={
                    "data": {
                        "publications": {
                            "nodes": [
                                {"id": "gid://shopify/Publication/10", "name": "Online Store"}
                            ]
                        }
                    }
                },
            ),
            # 3. publishablePublish mutation
            httpx.Response(
                200,
                json={"data": {"publishablePublish": {"userErrors": []}}},
            ),
        ]
    )
    respx.put("https://demo-store.myshopify.com/admin/api/2024-10/products/91.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 91,
                    "title": "Festive Kurta",
                    "handle": "festive-kurta",
                    "status": "active",
                }
            },
        )
    )
    wa_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-pub-1",
            "type": "text",
            "text": {"body": "Publish Festive Kurta"},
        },
    )
    assert gql_route.call_count == 3
    reply_text = json.loads(wa_route.calls.last.request.content)["text"]["body"]
    assert "Status: active" in reply_text
    assert "Online Store: Published" in reply_text


@respx.mock
def test_text_only_model_falls_back_cleanly_when_multimodal_rejected() -> None:
    app = create_app(settings=_make_settings())
    client = TestClient(app)

    respx.get("https://graph.facebook.com/v21.0/img-txt").mock(
        return_value=httpx.Response(
            200, json={"url": "https://lookaside.fbsbx.com/img-txt", "mime_type": "image/jpeg"}
        )
    )
    respx.get("https://lookaside.fbsbx.com/img-txt").mock(
        return_value=httpx.Response(200, content=b"jpeg-bytes")
    )
    llm_route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "Model does not support image inputs"}}),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": _cmd_json(
                                    action="create",
                                    title="Cotton Kurta",
                                    description="Breathable cotton kurta.",
                                    price="1999.00",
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
                    "id": 602,
                    "title": "Cotton Kurta",
                    "handle": "cotton-kurta",
                    "variants": [{"id": 1, "price": "1999.00"}],
                }
            },
        )
    )
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    resp = _post_wa(
        client,
        {
            "from": "919876543210",
            "id": "w-txt-only-1",
            "type": "image",
            "image": {"id": "img-txt", "caption": "Cotton Kurta 1999"},
        },
    )
    assert resp.status_code == 200
    assert llm_route.call_count == 2
    assert create_route.call_count == 1
