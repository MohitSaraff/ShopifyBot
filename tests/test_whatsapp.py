"""Tests for the Meta WhatsApp Cloud API client."""

import hashlib
import hmac
import json

import httpx
import pytest
import respx

from shopify_bot.whatsapp import WhatsAppClient, WhatsAppError, verify_webhook_signature


def test_verify_webhook_signature() -> None:
    secret = "my-app-secret"
    body = b'{"hello":"world"}'
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

    assert verify_webhook_signature(body, sig, secret) is True
    assert verify_webhook_signature(body, "sha256=deadbeef", secret) is False
    assert verify_webhook_signature(body, None, secret) is False
    assert verify_webhook_signature(body, sig, "") is False
    assert verify_webhook_signature(body, None, "") is False


@respx.mock
@pytest.mark.asyncio
async def test_download_media_success() -> None:
    respx.get("https://graph.facebook.com/v21.0/media-123").mock(
        return_value=httpx.Response(
            200,
            json={"url": "https://lookaside.fbsbx.com/file/123", "mime_type": "image/png"},
        )
    )
    respx.get("https://lookaside.fbsbx.com/file/123").mock(
        return_value=httpx.Response(200, content=b"\x89PNG-data")
    )

    async with httpx.AsyncClient() as http_client:
        client = WhatsAppClient(
            access_token="wa-token",
            phone_number_id="100200300",
            http_client=http_client,
        )
        media = await client.download_media("media-123")

    assert media.content == b"\x89PNG-data"
    assert media.mime_type == "image/png"
    assert media.filename == "whatsapp-media-123.png"


@respx.mock
@pytest.mark.asyncio
async def test_send_text_message_success() -> None:
    route = respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.out1"}]})
    )

    async with httpx.AsyncClient() as http_client:
        client = WhatsAppClient(
            access_token="wa-token",
            phone_number_id="100200300",
            http_client=http_client,
        )
        resp = await client.send_text_message(to="15551234567", body="Hello merchant")

    assert route.called
    assert route.calls.last.request.headers["Authorization"] == "Bearer wa-token"
    payload = json.loads(route.calls.last.request.content)
    assert payload == {
        "messaging_product": "whatsapp",
        "to": "15551234567",
        "type": "text",
        "text": {"body": "Hello merchant"},
    }
    assert resp["messages"][0]["id"] == "wamid.out1"


@respx.mock
@pytest.mark.asyncio
async def test_send_text_message_error_raises() -> None:
    respx.post("https://graph.facebook.com/v21.0/100200300/messages").mock(
        return_value=httpx.Response(401, text="Unauthorized")
    )

    async with httpx.AsyncClient() as http_client:
        client = WhatsAppClient(
            access_token="bad-token",
            phone_number_id="100200300",
            http_client=http_client,
        )
        with pytest.raises(WhatsAppError, match="401"):
            await client.send_text_message(to="15551234567", body="Hi")
