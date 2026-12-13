"""Tests for the Shopify Admin REST API client."""

import base64
import json

import httpx
import pytest
import respx

from shopify_bot.shopify import (
    ShopifyClient,
    ShopifyError,
    build_image_attachment,
    description_to_html,
)


def test_description_to_html_escapes_and_preserves_newlines() -> None:
    assert description_to_html("Line 1 <tag>\nLine 2 & more") == (
        "<p>Line 1 &lt;tag&gt;<br>Line 2 &amp; more</p>"
    )


def test_build_image_attachment() -> None:
    raw = b"\xff\xd8\xff\xe0test-jpeg"
    attachment = build_image_attachment(raw, filename="shirt.jpg")
    assert attachment == {
        "attachment": base64.b64encode(raw).decode("ascii"),
        "filename": "shirt.jpg",
    }


@respx.mock
@pytest.mark.asyncio
async def test_create_product_success() -> None:
    route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/products.json").mock(
        return_value=httpx.Response(
            201,
            json={
                "product": {
                    "id": 987654321,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                }
            },
        )
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="https://demo-store.myshopify.com/",
            access_token="shpat_test_token",
            http_client=http_client,
        )
        product = await client.create_product(
            title="Blue Linen Shirt",
            body_html="<p>Breathable summer shirt</p>",
            variants=[{"price": "49.99"}],
            images=[build_image_attachment(b"img-bytes", "shirt.jpg")],
        )

    assert route.called
    sent_req = route.calls.last.request
    assert sent_req.headers["X-Shopify-Access-Token"] == "shpat_test_token"
    body = json.loads(sent_req.content)
    assert body["product"]["title"] == "Blue Linen Shirt"
    assert body["product"]["variants"] == [{"price": "49.99"}]
    assert body["product"]["images"][0]["filename"] == "shirt.jpg"

    assert product.id == 987654321
    assert product.storefront_url == "https://demo-store.myshopify.com/products/blue-linen-shirt"
    assert product.admin_url == "https://demo-store.myshopify.com/admin/products/987654321"


@respx.mock
@pytest.mark.asyncio
async def test_update_product_preserves_existing_variant_ids() -> None:
    respx.get("https://demo-store.myshopify.com/admin/api/2024-10/products/987654321.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 987654321,
                    "title": "Blue Linen Shirt",
                    "handle": "blue-linen-shirt",
                    "variants": [
                        {"id": 111, "title": "Small", "price": "49.99"},
                        {"id": 222, "title": "Large", "price": "49.99"},
                    ],
                }
            },
        )
    )
    route = respx.put(
        "https://demo-store.myshopify.com/admin/api/2024-10/products/987654321.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "product": {
                    "id": 987654321,
                    "title": "Blue Linen Shirt v2",
                    "handle": "blue-linen-shirt",
                }
            },
        )
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="shpat_test_token",
            http_client=http_client,
        )
        product = await client.update_product(
            987654321,
            title="Blue Linen Shirt v2",
            body_html="<p>Updated</p>",
            variants=[{"price": "39.99"}],
        )

    assert route.called
    body = json.loads(route.calls.last.request.content)
    assert body["product"]["id"] == 987654321
    assert body["product"]["variants"] == [
        {"id": 111, "price": "39.99"},
        {"id": 222, "price": "39.99"},
    ]
    assert "images" not in body["product"]
    assert product.title == "Blue Linen Shirt v2"


@respx.mock
@pytest.mark.asyncio
async def test_client_credentials_token_exchange_and_caching() -> None:
    oauth_route = respx.post("https://demo-store.myshopify.com/admin/oauth/access_token").mock(
        return_value=httpx.Response(
            200,
            json={
                "access_token": "shpat_minted_token",
                "scope": "write_products",
                "expires_in": 86399,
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
                    "id": 123,
                    "title": "Test",
                    "handle": "test",
                }
            },
        )
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="   ",
            client_id="client-id-123",
            client_secret="shpss_secret",
            http_client=http_client,
        )
        await client.create_product(
            title="Test", body_html="<p>Hi</p>", variants=[{"price": "1.00"}]
        )
        await client.create_product(
            title="Test", body_html="<p>Hi</p>", variants=[{"price": "1.00"}]
        )

    assert oauth_route.call_count == 1
    assert create_route.call_count == 2
    assert create_route.calls.last.request.headers["X-Shopify-Access-Token"] == "shpat_minted_token"


@respx.mock
@pytest.mark.asyncio
async def test_create_product_api_error_raises() -> None:
    respx.post("https://demo-store.myshopify.com/admin/api/2024-10/products.json").mock(
        return_value=httpx.Response(422, text='{"errors": "invalid"}')
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="shpat_test_token",
            http_client=http_client,
        )
        with pytest.raises(ShopifyError, match="422"):
            await client.create_product(
                title="Bad",
                body_html="<p>Bad</p>",
                variants=[{"price": "10.00"}],
            )


@respx.mock
@pytest.mark.asyncio
async def test_create_product_retries_on_429_respecting_retry_after() -> None:
    route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/products.json").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}, text="Too Many Requests"),
            httpx.Response(503, text="Service Unavailable"),
            httpx.Response(
                201,
                json={
                    "product": {
                        "id": 777,
                        "title": "Retry Shirt",
                        "handle": "retry-shirt",
                    }
                },
            ),
        ]
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="shpat_test_token",
            http_client=http_client,
            max_retries=3,
            base_retry_delay=0.0,
        )
        product = await client.create_product(
            title="Retry Shirt",
            body_html="<p>Retried cleanly</p>",
            variants=[{"price": "19.99"}],
        )

    assert route.call_count == 3
    assert product.id == 777


@respx.mock
@pytest.mark.asyncio
async def test_create_product_429_exhausts_retries_and_raises() -> None:
    route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/products.json").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "0"}, text="Rate limited")
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="shpat_test_token",
            http_client=http_client,
            max_retries=2,
            base_retry_delay=0.0,
        )
        with pytest.raises(ShopifyError, match="429"):
            await client.create_product(
                title="Burst Shirt",
                body_html="<p>Too fast</p>",
                variants=[{"price": "19.99"}],
            )

    assert route.call_count == 3


@respx.mock
@pytest.mark.asyncio
async def test_oauth_token_refreshed_on_401() -> None:
    oauth_route = respx.post("https://demo-store.myshopify.com/admin/oauth/access_token").mock(
        side_effect=[
            httpx.Response(200, json={"access_token": "shpat_stale", "expires_in": 3600}),
            httpx.Response(200, json={"access_token": "shpat_fresh", "expires_in": 3600}),
        ]
    )
    create_route = respx.post(
        "https://demo-store.myshopify.com/admin/api/2024-10/products.json"
    ).mock(
        side_effect=[
            httpx.Response(401, text="Unauthorized"),
            httpx.Response(
                201,
                json={"product": {"id": 888, "title": "Fresh", "handle": "fresh"}},
            ),
        ]
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            client_id="cid",
            client_secret="shpss_secret",
            http_client=http_client,
            base_retry_delay=0.0,
        )
        product = await client.create_product(
            title="Fresh", body_html="<p>Ok</p>", variants=[{"price": "9.99"}]
        )

    assert oauth_route.call_count == 2
    assert create_route.call_count == 2
    assert create_route.calls.last.request.headers["X-Shopify-Access-Token"] == "shpat_fresh"
    assert product.id == 888


@respx.mock
@pytest.mark.asyncio
async def test_create_product_does_not_retry_on_read_timeout() -> None:
    route = respx.post("https://demo-store.myshopify.com/admin/api/2024-10/products.json").mock(
        side_effect=httpx.ReadTimeout("response timed out")
    )

    async with httpx.AsyncClient() as http_client:
        client = ShopifyClient(
            store_domain="demo-store.myshopify.com",
            access_token="shpat_test_token",
            http_client=http_client,
            max_retries=3,
            base_retry_delay=0.0,
        )
        with pytest.raises(ShopifyError, match="network error"):
            await client.create_product(
                title="No Duplicate",
                body_html="<p>Test</p>",
                variants=[{"price": "19.99"}],
            )

    assert route.call_count == 1
