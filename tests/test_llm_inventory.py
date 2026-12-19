"""Tests for Phase 1 natural-language OpenAI parsing, multi-photo batching, and inventory ops."""

import hashlib
import hmac
import json
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from shopify_bot.app import create_app
from shopify_bot.config import Settings
from shopify_bot.llm_parser import OpenAICommandParser

DEFAULT_APP_SECRET = "test-app-secret"


def _make_llm_settings() -> Settings:
    return Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret=DEFAULT_APP_SECRET,
        whatsapp_allowed_senders="15551234567",
        shopify_store_domain="demo-store.myshopify.com",
        shopify_access_token="shpat_test_token",
        openai_api_key="sk-test-key",
        openai_model="gpt-4o-mini",
    )


def _post_signed(client: TestClient, payload: dict[str, Any]) -> httpx.Response:
    raw = json.dumps(payload).encode("utf-8")
    sig = "sha256=" + hmac.new(DEFAULT_APP_SECRET.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return client.post(
        "/webhook",
        content=raw,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig},
    )


def _msg_payload(msg: dict[str, Any]) -> dict[str, Any]:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "entry-1",
                "changes": [{"field": "messages", "value": {"messages": [msg]}}],
            }
        ],
    }


def _openai_json_response(command_dict: dict[str, Any]) -> httpx.Response:
    base = {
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
    base.update(command_dict)
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": json.dumps(base)}}]},
    )


@respx.mock
@pytest.mark.asyncio
async def test_openai_parser_extracts_rich_create_command() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_openai_json_response(
            {
                "action": "create",
                "title": "Purple Cotton Kurta",
                "description": "Handwoven breathable purple cotton kurta.",
                "price": "₹2,999",
                "compare_at_price": "₹3,999",
                "collections": ["Men's Ethnic"],
                "tags": ["kurta", "cotton"],
                "status": "active",
                "options": ["Size"],
                "variants": [
                    {
                        "option1": "S",
                        "option2": None,
                        "price": "2999.00",
                        "compare_at_price": "3999.00",
                        "sku": "PK-S",
                        "inventory_quantity": 10,
                        "weight": 400,
                        "weight_unit": "g",
                        "requires_shipping": True,
                    },
                    {
                        "option1": "M",
                        "option2": None,
                        "price": "2999.00",
                        "compare_at_price": "3999.00",
                        "sku": "PK-M",
                        "inventory_quantity": 10,
                        "weight": 400,
                        "weight_unit": "g",
                        "requires_shipping": True,
                    },
                ],
                "weight": 400,
                "weight_unit": "g",
                "requires_shipping": True,
                "shipping_profile": "India Only",
            }
        )
    )

    parser = OpenAICommandParser(api_key="sk-test")
    cmd = await parser.parse(
        "Purple Cotton Kurta, ₹2,999 (MRP 3,999), sizes S/M 10 each, Men's Ethnic, 400g",
        has_image=True,
    )
    assert cmd.action == "create"
    assert cmd.title == "Purple Cotton Kurta"
    assert cmd.price == "2999.00"
    assert cmd.compare_at_price == "3999.00"
    assert cmd.options == ["Size"]
    assert len(cmd.variants) == 2
    assert cmd.variants[0].inventory_quantity == 10
    assert cmd.shipping_profile == "India Only"


@respx.mock
def test_multi_photo_batch_and_rich_create_with_stock_collections_shipping() -> None:
    # Media downloads for 2 buffered photos + 1 captioned photo
    for idx in (1, 2, 3):
        respx.get(f"https://graph.facebook.com/v21.0/m{idx}").mock(
            return_value=httpx.Response(
                200,
                json={"url": f"https://lookaside.fbsbx.com/img/{idx}", "mime_type": "image/jpeg"},
            )
        )
        respx.get(f"https://lookaside.fbsbx.com/img/{idx}").mock(
            return_value=httpx.Response(200, content=f"img-{idx}".encode())
        )

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_openai_json_response(
            {
                "action": "create",
                "title": "Purple Cotton Kurta",
                "description": "Breathable cotton kurta",
                "price": "2999.00",
                "compare_at_price": "3999.00",
                "collections": ["Mens Ethnic"],
                "status": "active",
                "options": ["Size"],
                "variants": [
                    {
                        "option1": "S",
                        "option2": None,
                        "price": "2999.00",
                        "compare_at_price": "3999.00",
                        "sku": None,
                        "inventory_quantity": 5,
                        "weight": 400,
                        "weight_unit": "g",
                        "requires_shipping": True,
                    },
                    {
                        "option1": "M",
                        "option2": None,
                        "price": "2999.00",
                        "compare_at_price": "3999.00",
                        "sku": None,
                        "inventory_quantity": 10,
                        "weight": 400,
                        "weight_unit": "g",
                        "requires_shipping": True,
                    },
                ],
                "shipping_profile": "India Only",
            }
        )
    )

    create_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 9001,
                    "title": "Purple Cotton Kurta",
                    "handle": "purple-cotton-kurta",
                    "variants": [
                        {"id": 11, "title": "S", "inventory_item_id": 501},
                        {"id": 12, "title": "M", "inventory_item_id": 502},
                    ],
                }
            },
        )
    )
    for item_id in (501, 502):
        respx.get(
            f"https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels.json?inventory_item_ids={item_id}"
        ).mock(
            return_value=httpx.Response(
                200,
                json={"inventory_levels": [{"inventory_item_id": item_id, "location_id": 77}]},
            )
        )
    inv_set_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels/set.json"
    ).mock(
        side_effect=[
            httpx.Response(200, json={"inventory_level": {"available": 5}}),
            httpx.Response(200, json={"inventory_level": {"available": 10}}),
        ]
    )
    respx.get(
        "https://demo-store.myshopify.com/admin/api/2024-10/custom_collections.json?limit=250"
    ).mock(
        return_value=httpx.Response(
            200, json={"custom_collections": [{"id": 300, "title": "Mens Ethnic"}]}
        )
    )
    collect_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/collects.json"
    ).mock(return_value=httpx.Response(201, json={"collect": {"id": 1}}))

    gql_route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "data": {
                        "deliveryProfiles": {
                            "edges": [
                                {
                                    "node": {
                                        "id": "gid://shopify/DeliveryProfile/88",
                                        "name": "India Only",
                                    }
                                }
                            ]
                        }
                    }
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": {
                        "deliveryProfileUpdate": {
                            "profile": {
                                "id": "gid://shopify/DeliveryProfile/88",
                                "name": "India Only",
                            },
                            "userErrors": [],
                        }
                    }
                },
            ),
        ]
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    app = create_app(settings=_make_llm_settings())
    client = TestClient(app)

    # 2 captionless photos buffered first
    _post_signed(
        client,
        _msg_payload({"from": "15551234567", "id": "w1", "type": "image", "image": {"id": "m1"}}),
    )
    _post_signed(
        client,
        _msg_payload({"from": "15551234567", "id": "w2", "type": "image", "image": {"id": "m2"}}),
    )
    # 3rd photo with natural-language caption triggers publish with all 3 photos
    resp = _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w3",
                "type": "image",
                "image": {
                    "id": "m3",
                    "caption": (
                        "Purple Cotton Kurta, 2999 (MRP 3999), S:5 M:10, Mens Ethnic, India Only"
                    ),
                },
            }
        ),
    )

    assert resp.status_code == 200
    assert create_route.call_count == 1
    sent_product = json.loads(create_route.calls.last.request.content)["product"]
    assert len(sent_product["images"]) == 3
    assert sent_product["options"] == [{"name": "Size"}]
    assert len(sent_product["variants"]) == 2
    assert inv_set_route.call_count == 2
    assert collect_route.call_count == 1
    assert gql_route.call_count == 2

    final_reply = json.loads(reply_route.calls.last.request.content)["text"]["body"]
    assert "Photos: 3" in final_reply
    assert "S: 5, M: 10" in final_reply
    assert "Collections: Mens Ethnic" in final_reply
    assert "Shipping: India Only" in final_reply


@respx.mock
def test_inventory_adjust_and_get_inventory_by_product_name() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            _openai_json_response(
                {
                    "action": "adjust_inventory",
                    "product_query": "Purple Cotton Kurta",
                    "variant_query": "M",
                    "inventory_delta": -2,
                }
            ),
            _openai_json_response(
                {
                    "action": "get_inventory",
                    "product_query": "Purple Cotton Kurta",
                }
            ),
        ]
    )
    search_resp = httpx.Response(
        200,
        json={
            "data": {
                "products": {
                    "edges": [
                        {
                            "node": {
                                "legacyResourceId": "9001",
                                "title": "Purple Cotton Kurta",
                                "handle": "purple-cotton-kurta",
                                "status": "ACTIVE",
                                "variants": {
                                    "edges": [
                                        {
                                            "node": {
                                                "legacyResourceId": "11",
                                                "title": "S",
                                                "price": "2999.00",
                                                "compareAtPrice": None,
                                                "sku": "PK-S",
                                                "inventoryQuantity": 5,
                                                "inventoryItem": {"legacyResourceId": "501"},
                                            }
                                        },
                                        {
                                            "node": {
                                                "legacyResourceId": "12",
                                                "title": "M",
                                                "price": "2999.00",
                                                "compareAtPrice": None,
                                                "sku": "PK-M",
                                                "inventoryQuantity": 8,
                                                "inventoryItem": {"legacyResourceId": "502"},
                                            }
                                        },
                                    ]
                                },
                            }
                        }
                    ]
                }
            }
        },
    )
    respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        side_effect=[search_resp, search_resp]
    )
    respx.get(
        "https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels.json?inventory_item_ids=502"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"inventory_levels": [{"inventory_item_id": 502, "location_id": 77}]},
        )
    )
    adjust_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels/adjust.json"
    ).mock(return_value=httpx.Response(200, json={"inventory_level": {"available": 8}}))
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    app = create_app(settings=_make_llm_settings())
    client = TestClient(app)

    _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-adj",
                "type": "text",
                "text": {"body": "Sold 2 Purple Cotton Kurta M offline"},
            }
        ),
    )
    _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-get",
                "type": "text",
                "text": {"body": "Stock of Purple Cotton Kurta?"},
            }
        ),
    )

    assert adjust_route.call_count == 1
    adj_body = json.loads(adjust_route.calls.last.request.content)
    assert adj_body == {"location_id": 77, "inventory_item_id": 502, "available_adjustment": -2}

    replies = [json.loads(c.request.content)["text"]["body"] for c in reply_route.calls]
    assert "Available Stock: 8" in replies[0]
    assert "S: 5 in stock" in replies[1]
    assert "M: 8 in stock" in replies[1]


@respx.mock
def test_set_status_and_disambiguation_when_multiple_products_match() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            _openai_json_response(
                {"action": "set_status", "product_query": "Kurta", "status": "draft"}
            ),
            _openai_json_response({"action": "set_status", "product_id": 9001, "status": "draft"}),
        ]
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
                                    "legacyResourceId": "9001",
                                    "title": "Purple Kurta",
                                    "handle": "purple-kurta",
                                    "status": "ACTIVE",
                                    "variants": {"edges": []},
                                }
                            },
                            {
                                "node": {
                                    "legacyResourceId": "9002",
                                    "title": "Blue Kurta",
                                    "handle": "blue-kurta",
                                    "status": "ACTIVE",
                                    "variants": {"edges": []},
                                }
                            },
                        ]
                    }
                }
            },
        )
    )
    respx.get("https://demo-store.myshopify.com/admin/api/2024-10/products/9001.json").mock(
        return_value=httpx.Response(
            200,
            json={"product": {"id": 9001, "title": "Purple Kurta", "handle": "purple-kurta"}},
        )
    )
    status_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/9001.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 9001,
                    "title": "Purple Kurta",
                    "handle": "purple-kurta",
                    "status": "draft",
                }
            },
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    app = create_app(settings=_make_llm_settings())
    client = TestClient(app)

    _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-ambig",
                "type": "text",
                "text": {"body": "Hide Kurta"},
            }
        ),
    )
    _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-id",
                "type": "text",
                "text": {"body": "Hide product 9001"},
            }
        ),
    )

    assert status_route.call_count == 1
    replies = [json.loads(c.request.content)["text"]["body"] for c in reply_route.calls]
    assert "Found multiple products matching 'Kurta'" in replies[0]
    assert "Status: draft" in replies[1]


def test_openai_parser_rejects_remote_http_base_url() -> None:
    with pytest.raises(ValueError, match="https://"):
        OpenAICommandParser(api_key="sk-test", base_url="http://proxy.example.com/v1")

    with pytest.raises(ValueError, match="https://"):
        Settings(
            whatsapp_verify_token="verify-secret",
            whatsapp_access_token="wa-token",
            whatsapp_phone_number_id="100200300",
            whatsapp_app_secret="test-app-secret",
            whatsapp_allowed_senders="15551234567",
            shopify_store_domain="demo-store.myshopify.com",
            shopify_access_token="shpat_test",
            openai_api_key="sk-test",
            openai_base_url="http://proxy.example.com/v1",
        )

    local_parser = OpenAICommandParser(api_key="sk-test", base_url="http://localhost:11434/v1")
    assert local_parser.base_url == "http://localhost:11434/v1"


@respx.mock
def test_variant_specific_price_update_preserves_other_variants() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_openai_json_response(
            {
                "action": "update",
                "product_query": "Purple Cotton Kurta",
                "variant_query": "M",
                "price": "2799.00",
            }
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
                                    "legacyResourceId": "9001",
                                    "title": "Purple Cotton Kurta",
                                    "handle": "purple-cotton-kurta",
                                    "status": "ACTIVE",
                                    "variants": {
                                        "edges": [
                                            {
                                                "node": {
                                                    "legacyResourceId": "11",
                                                    "title": "S",
                                                    "price": "2499.00",
                                                    "sku": "KRT-S",
                                                    "inventoryQuantity": 5,
                                                    "inventoryItem": {"legacyResourceId": "101"},
                                                }
                                            },
                                            {
                                                "node": {
                                                    "legacyResourceId": "12",
                                                    "title": "M",
                                                    "price": "2499.00",
                                                    "sku": "KRT-M",
                                                    "inventoryQuantity": 10,
                                                    "inventoryItem": {"legacyResourceId": "102"},
                                                }
                                            },
                                        ]
                                    },
                                }
                            }
                        ]
                    }
                }
            },
        )
    )
    variant_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/variants/12.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"variant": {"id": 12, "title": "M", "price": "2799.00"}},
        )
    )
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    app = create_app(settings=_make_llm_settings())
    client = TestClient(app)
    resp = _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-vprice",
                "type": "text",
                "text": {"body": "Update Purple Cotton Kurta M price to 2799"},
            }
        ),
    )

    assert resp.status_code == 200
    assert variant_route.call_count == 1
    sent_variant = json.loads(variant_route.calls.last.request.content)["variant"]
    assert sent_variant == {"id": 12, "price": "2799.00"}


@pytest.mark.asyncio
@respx.mock
async def test_resolve_inventory_location_targets_stocked_warehouse_and_rejects_multi() -> None:
    from shopify_bot.shopify import ShopifyClient, ShopifyError

    client = ShopifyClient(store_domain="demo-store.myshopify.com", access_token="shpat_test")
    respx.get(
        "https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels.json?inventory_item_ids=501"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"inventory_levels": [{"inventory_item_id": 501, "location_id": 99}]},
        )
    )
    assert await client.resolve_inventory_location_id(501) == 99

    respx.get(
        "https://demo-store.myshopify.com/admin/api/2024-10/inventory_levels.json?inventory_item_ids=502"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "inventory_levels": [
                    {"inventory_item_id": 502, "location_id": 77},
                    {"inventory_item_id": 502, "location_id": 99},
                ]
            },
        )
    )
    with pytest.raises(ShopifyError, match="2 locations"):
        await client.resolve_inventory_location_id(502)


@respx.mock
def test_text_only_update_does_not_steal_buffered_photos() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=_openai_json_response(
            {
                "action": "update",
                "product_id": 9001,
                "price": "1999.00",
            }
        )
    )
    respx.get("https://demo-store.myshopify.com/admin/api/2024-10/products/9001.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 9001,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                    "variants": [{"id": 21, "title": "Default", "price": "2499.00"}],
                }
            },
        )
    )
    update_route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/9001.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 9001,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                    "variants": [{"id": 21, "title": "Default", "price": "1999.00"}],
                }
            },
        )
    )
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.r"}]})
    )

    app = create_app(settings=_make_llm_settings())
    client = TestClient(app)

    # Queue a captionless photo for an upcoming new product
    _post_signed(
        client,
        _msg_payload(
            {"from": "15551234567", "id": "w-buf-1", "type": "image", "image": {"id": "m-buf"}}
        ),
    )
    # Send an unrelated text-only price edit
    _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "w-edit-1",
                "type": "text",
                "text": {"body": "Update product 9001 price to 1999"},
            }
        ),
    )

    assert update_route.call_count == 1
    sent_product = json.loads(update_route.calls.last.request.content)["product"]
    assert "images" not in sent_product


@pytest.mark.asyncio
@respx.mock
async def test_assign_shipping_profile_rejects_ambiguous_partial_match() -> None:
    from shopify_bot.shopify import ShopifyClient

    gql_route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/graphql.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "deliveryProfiles": {
                        "edges": [
                            {
                                "node": {
                                    "id": "gid://shopify/DeliveryProfile/1",
                                    "name": "India Standard",
                                }
                            },
                            {
                                "node": {
                                    "id": "gid://shopify/DeliveryProfile/2",
                                    "name": "India Express",
                                }
                            },
                        ]
                    }
                }
            },
        )
    )
    client = ShopifyClient(store_domain="demo-store.myshopify.com", access_token="shpat_test")
    matched, candidates = await client.assign_shipping_profile([11, 12], "India")

    assert matched is None
    assert candidates == ["India Standard", "India Express"]
    # Must NOT have issued a deliveryProfileUpdate mutation
    assert gql_route.call_count == 1


def test_match_variant_rejects_exact_title_and_sku_collision() -> None:
    from shopify_bot.app import _match_variant

    variants = [
        {"id": 11, "title": "M", "sku": "SKU-1"},
        {"id": 12, "title": "L", "sku": "M"},
    ]
    matched, err = _match_variant(variants, "M")
    assert matched is None
    assert err is not None
    assert "Could not uniquely match" in err


def test_vercel_ai_gateway_defaults() -> None:
    cfg = Settings(
        whatsapp_verify_token="verify-secret",
        whatsapp_access_token="wa-token",
        whatsapp_phone_number_id="100200300",
        whatsapp_app_secret="test-app-secret",
        whatsapp_allowed_senders="15551234567",
        shopify_store_domain="demo-store.myshopify.com",
        shopify_access_token="shpat_test",
        ai_gateway_api_key="vck_test_gateway_key",
        openai_api_key="",
    )
    assert cfg.openai_api_key == "vck_test_gateway_key"
    assert cfg.openai_base_url == "https://ai-gateway.vercel.sh/v1"
    assert cfg.openai_model == "openai/gpt-4o-mini"


@pytest.mark.asyncio
async def test_resolve_product_fuzzy_fallback_matches_voice_mishearing() -> None:
    from shopify_bot.app import _resolve_product
    from shopify_bot.llm_parser import SellerCommand
    from shopify_bot.shopify import ShopifyProduct

    kurta = ShopifyProduct(
        id=10471085637730,
        title="Royal Purple Cotton Kurta",
        handle="royal-purple-cotton-kurta",
        admin_url="https://demo.myshopify.com/admin/products/10471085637730",
        storefront_url="https://demo.myshopify.com/products/royal-purple-cotton-kurta",
        raw={},
    )
    shirt = ShopifyProduct(
        id=2000,
        title="Blue Linen Shirt",
        handle="blue-linen-shirt",
        admin_url="https://demo.myshopify.com/admin/products/2000",
        storefront_url="https://demo.myshopify.com/products/blue-linen-shirt",
        raw={},
    )

    class FakeShopify:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            self.queries.append(query)
            if query == "Royal Purple Cotta":
                return []
            return [kurta, shirt]

    fake = FakeShopify()
    cmd = SellerCommand(action="get_inventory", product_query="Royal Purple Cotta")
    product, err = await _resolve_product(fake, cmd)  # type: ignore[arg-type]

    assert err is None
    assert product is not None
    assert product.id == kurta.id
    assert fake.queries == [
        "Royal Purple Cotta",
        "title:royal OR title:purple OR title:cotta",
    ]


@pytest.mark.asyncio
async def test_resolve_product_fuzzy_fallback_rejects_unrelated_and_disambiguates_close() -> None:
    from shopify_bot.app import _resolve_product
    from shopify_bot.llm_parser import SellerCommand
    from shopify_bot.shopify import ShopifyProduct

    p1 = ShopifyProduct(
        id=1,
        title="Royal Purple Cotton Kurta",
        handle="royal-purple-cotton-kurta",
        admin_url="https://demo.myshopify.com/admin/products/1",
        storefront_url="https://demo.myshopify.com/products/royal-purple-cotton-kurta",
        raw={},
    )
    p2 = ShopifyProduct(
        id=2,
        title="Royal Purple Cotton Kurti",
        handle="royal-purple-cotton-kurti",
        admin_url="https://demo.myshopify.com/admin/products/2",
        storefront_url="https://demo.myshopify.com/products/royal-purple-cotton-kurti",
        raw={},
    )

    class FakeShopify:
        def __init__(self, candidates: list[ShopifyProduct]) -> None:
            self._candidates = candidates

        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            if query in {"Royal Purple Cotta", "Green Leather Jacket"}:
                return []
            return self._candidates

    # Ambiguous close matches must prompt for disambiguation instead of guessing.
    product, err = await _resolve_product(
        FakeShopify([p1, p2]),  # type: ignore[arg-type]
        SellerCommand(action="get_inventory", product_query="Royal Purple Cotta"),
    )
    assert product is None
    assert err is not None
    assert "Found multiple products matching 'Royal Purple Cotta'" in err

    # Unrelated query must not match an unrelated product.
    product, err = await _resolve_product(
        FakeShopify([p1]),  # type: ignore[arg-type]
        SellerCommand(action="get_inventory", product_query="Green Leather Jacket"),
    )
    assert product is None
    assert err == "No product found matching 'Green Leather Jacket'."


@pytest.mark.asyncio
async def test_resolve_product_fuzzy_safety_edges() -> None:
    from shopify_bot.app import _FUZZY_OR_LIMIT, _resolve_product
    from shopify_bot.llm_parser import SellerCommand
    from shopify_bot.shopify import ShopifyProduct

    def _prod(pid: int, title: str) -> ShopifyProduct:
        return ShopifyProduct(
            id=pid,
            title=title,
            handle=f"p-{pid}",
            admin_url=f"https://demo.myshopify.com/admin/products/{pid}",
            storefront_url=f"https://demo.myshopify.com/products/p-{pid}",
            raw={},
        )

    # 1. Numeric model numbers must never fuzzy-match a different model.
    class ModelShopify:
        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            if query == "iPhone Case 16":
                return []
            return [_prod(15, "iPhone Case 15")]

    product, err = await _resolve_product(
        ModelShopify(),  # type: ignore[arg-type]
        SellerCommand(action="adjust_inventory", product_query="iPhone Case 16"),
    )
    assert product is None
    assert err == "No product found matching 'iPhone Case 16'."

    # Spacing between letters and digits ("Hero12" vs "Hero 12") must still match the intended item.
    class SpacedModelShopify:
        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            if query == "GoPro Hero12 Blak":
                return []
            return [_prod(12, "GoPro Hero 12 Black"), _prod(13, "GoPro Hero12 Black Bundle")]

    product, err = await _resolve_product(
        SpacedModelShopify(),  # type: ignore[arg-type]
        SellerCommand(action="get_inventory", product_query="GoPro Hero12 Blak"),
    )
    assert product is None or product.id == 12

    # 2. Weak OR matches must still fall back to catalog lookup.
    class WeakOrShopify:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            self.queries.append(query)
            if query == "Royal Purple Cotta":
                return []
            if query.startswith("title:"):
                return [_prod(99, "Blue Cotton Shirt")]
            return [_prod(10, "Royal Purple Cotton Kurta")]

    weak_shopify = WeakOrShopify()
    product, err = await _resolve_product(
        weak_shopify,  # type: ignore[arg-type]
        SellerCommand(action="get_inventory", product_query="Royal Purple Cotta"),
    )
    assert err is None
    assert product is not None
    assert product.id == 10
    assert weak_shopify.queries[-1] == ""

    # 3. Truncated OR page with only a moderate match must ask to confirm instead of auto-mutating.
    filler = [_prod(i, f"Cotton Item {i}") for i in range(1, _FUZZY_OR_LIMIT)]
    moderate = _prod(501, "Royal Purple Silk Jacket")

    class TruncatedModerateShopify:
        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            if query == "Royal Purple Cotta":
                return []
            return [moderate, *filler]

    product, err = await _resolve_product(
        TruncatedModerateShopify(),  # type: ignore[arg-type]
        SellerCommand(action="update", product_query="Royal Purple Cotta"),
    )
    assert product is None
    assert err is not None
    assert "Did you mean 'Royal Purple Silk Jacket'" in err


@respx.mock
def test_conversational_chat_memory_and_list_products() -> None:
    openai_route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            _openai_json_response(
                {
                    "action": "chat",
                    "reply": (
                        "Hi! I'm your Shopify assistant. Send photos to add products, "
                        "check or update stock, edit prices, or ask for low-stock alerts."
                    ),
                }
            ),
            _openai_json_response({"action": "list_products", "low_stock_only": False}),
            _openai_json_response({"action": "list_products", "low_stock_only": True}),
        ]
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
                                    "legacyResourceId": "101",
                                    "title": "Royal Purple Cotton Kurta",
                                    "handle": "royal-purple-cotton-kurta",
                                    "status": "ACTIVE",
                                    "variants": {
                                        "edges": [
                                            {
                                                "node": {
                                                    "legacyResourceId": "1001",
                                                    "title": "M",
                                                    "price": "2999.00",
                                                    "compareAtPrice": "3999.00",
                                                    "sku": "KURTA-M",
                                                    "inventoryQuantity": 3,
                                                    "inventoryItem": {"legacyResourceId": "9001"},
                                                }
                                            },
                                            {
                                                "node": {
                                                    "legacyResourceId": "1002",
                                                    "title": "L",
                                                    "price": "2999.00",
                                                    "compareAtPrice": "3999.00",
                                                    "sku": "KURTA-L",
                                                    "inventoryQuantity": 12,
                                                    "inventoryItem": {"legacyResourceId": "9002"},
                                                }
                                            },
                                        ]
                                    },
                                }
                            }
                        ]
                    }
                }
            },
        )
    )
    reply_route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.reply"}]})
    )

    client = TestClient(create_app(settings=_make_llm_settings()))

    # 1. Conversational "what can you do?" reply
    r1 = _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "chat-1",
                "type": "text",
                "text": {"body": "Hi, what can you do?"},
            }
        ),
    )
    assert r1.status_code == 200
    body1 = json.loads(reply_route.calls[-1].request.content)["text"]["body"]
    assert "Shopify assistant" in body1

    # 2. Follow-up "show all my products" receives previous chat turn in OpenAI history
    r2 = _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "chat-2",
                "type": "text",
                "text": {"body": "Show all my products"},
            }
        ),
    )
    assert r2.status_code == 200
    second_openai_msgs = json.loads(openai_route.calls[1].request.content)["messages"]
    assert any(
        m["role"] == "user" and "what can you do?" in m["content"] for m in second_openai_msgs
    )
    assert any(
        m["role"] == "assistant" and "Shopify assistant" in m["content"] for m in second_openai_msgs
    )
    body2 = json.loads(reply_route.calls[-1].request.content)["text"]["body"]
    assert "Royal Purple Cotton Kurta" in body2
    assert "M:3" in body2

    # 3. Low-stock Q&A lists only variants <= threshold (5)
    r3 = _post_signed(
        client,
        _msg_payload(
            {
                "from": "15551234567",
                "id": "chat-3",
                "type": "text",
                "text": {"body": "Which items are low on stock?"},
            }
        ),
    )
    assert r3.status_code == 200
    body3 = json.loads(reply_route.calls[-1].request.content)["text"]["body"]
    assert "Royal Purple Cotton Kurta (M): 3 left" in body3
    assert "(L)" not in body3


def test_conversation_history_buffer_store_isolation_and_clear() -> None:
    from shopify_bot.app import ConversationHistoryBuffer

    buf = ConversationHistoryBuffer(max_messages=4)
    buf.record("1555", "store-a.myshopify.com", "hi", "hello from A")
    buf.record("1555", "store-b.myshopify.com", "stock?", "10 left in B")

    assert len(buf.get("1555", "store-a.myshopify.com")) == 2
    assert "hello from A" in buf.get("1555", "store-a.myshopify.com")[1]["content"]
    assert "10 left in B" in buf.get("1555", "store-b.myshopify.com")[1]["content"]

    buf.clear_sender("1555")
    assert buf.get("1555", "store-a.myshopify.com") == []
    assert buf.get("1555", "store-b.myshopify.com") == []


@pytest.mark.asyncio
async def test_list_products_out_of_stock_only_and_whatsapp_length_cap() -> None:
    from shopify_bot.app import _handle_list_products
    from shopify_bot.llm_parser import SellerCommand
    from shopify_bot.shopify import ShopifyProduct

    sent: list[str] = []

    class FakeWA:
        async def send_text_message(self, *, to: str, body: str) -> None:
            sent.append(body)

    long_products = [
        ShopifyProduct(
            id=i,
            title=f"Ultra Long Designer Embroidered Kurta Set Edition {i} " + ("X" * 90),
            handle=f"item-{i}",
            admin_url=f"https://demo.myshopify.com/admin/products/{i}",
            storefront_url=f"https://demo.myshopify.com/products/item-{i}",
            raw={
                "status": "active",
                "variants": [
                    {"title": "S", "price": "2999.00", "inventory_quantity": 0 if i == 1 else 3}
                ],
            },
        )
        for i in range(1, 51)
    ]

    class FakeShopify:
        async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
            return long_products[:limit]

    # 1. Full catalog reply stays within WhatsApp's 4,096-char limit and notes truncation.
    await _handle_list_products(
        FakeWA(),  # type: ignore[arg-type]
        FakeShopify(),  # type: ignore[arg-type]
        "1555",
        SellerCommand(action="list_products"),
    )
    assert len(sent[-1]) <= 4096
    assert "see Shopify Admin" in sent[-1]

    # 2. out_of_stock_only excludes low-stock (>0) variants and includes only 0-stock items.
    await _handle_list_products(
        FakeWA(),  # type: ignore[arg-type]
        FakeShopify(),  # type: ignore[arg-type]
        "1555",
        SellerCommand(action="list_products", out_of_stock_only=True),
    )
    assert "Edition 1 " in sent[-1]
    assert "Edition 2 " not in sent[-1]
    assert "Out-of-stock items" in sent[-1]
