"""FastAPI webhook server for Meta WhatsApp Cloud API -> Shopify Admin REST API."""

import hmac
import json
import logging
from typing import Any

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from shopify_bot.config import Settings, get_settings
from shopify_bot.parser import USAGE_HELP, ParseError, parse_product_caption
from shopify_bot.shopify import (
    ShopifyClient,
    ShopifyError,
    build_image_attachment,
    description_to_html,
)
from shopify_bot.whatsapp import WhatsAppClient, WhatsAppError, verify_webhook_signature

logger = logging.getLogger(__name__)


def _extract_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract incoming WhatsApp message objects from a Meta webhook payload."""
    messages: list[dict[str, Any]] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            if change.get("field") != "messages":
                continue
            value = change.get("value") or {}
            for message in value.get("messages") or []:
                if isinstance(message, dict) and message.get("from"):
                    messages.append(message)
    return messages


async def _safe_reply(whatsapp: WhatsAppClient, to: str, body: str) -> None:
    try:
        await whatsapp.send_text_message(to=to, body=body)
    except Exception:
        logger.exception("Failed to send WhatsApp reply to %s", to)


async def process_whatsapp_message(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
) -> None:
    """Handle one incoming WhatsApp message end-to-end."""
    sender = str(message["from"])
    msg_type = message.get("type")
    images: list[dict[str, str]] | None = None

    if msg_type == "image":
        image_obj = message.get("image") or {}
        caption = image_obj.get("caption")
        media_id = image_obj.get("id")
        try:
            command = parse_product_caption(caption)
        except ParseError as exc:
            await _safe_reply(whatsapp, sender, str(exc))
            return

        if not media_id:
            await _safe_reply(
                whatsapp, sender, "Could not read the attached image ID. Please try again."
            )
            return

        try:
            media = await whatsapp.download_media(media_id)
        except WhatsAppError as exc:
            logger.error("WhatsApp media download failed: %s", exc)
            await _safe_reply(
                whatsapp,
                sender,
                "Failed to download your image from WhatsApp. Please try sending it again.",
            )
            return

        images = [build_image_attachment(media.content, filename=media.filename)]

    elif msg_type == "text":
        text_body = (message.get("text") or {}).get("body")
        try:
            command = parse_product_caption(text_body)
        except ParseError as exc:
            await _safe_reply(whatsapp, sender, str(exc))
            return

        if command.action == "create":
            await _safe_reply(
                whatsapp,
                sender,
                f"Please attach a product photo when creating a new product.\n\n{USAGE_HELP}",
            )
            return
    else:
        await _safe_reply(
            whatsapp,
            sender,
            f"Unsupported message type '{msg_type}'.\n\n{USAGE_HELP}",
        )
        return

    body_html = description_to_html(command.description)
    variants = [{"price": command.price}]

    try:
        if command.action == "update" and command.product_id is not None:
            product = await shopify.update_product(
                command.product_id,
                title=command.title,
                body_html=body_html,
                variants=variants,
                images=images,
            )
            verb = "updated"
        else:
            product = await shopify.create_product(
                title=command.title,
                body_html=body_html,
                variants=variants,
                images=images,
            )
            verb = "created"
    except ShopifyError as exc:
        logger.error("Shopify API error: %s", exc)
        await _safe_reply(
            whatsapp,
            sender,
            f"Could not save product to Shopify: {exc}",
        )
        return
    except Exception:
        logger.exception("Unexpected error while processing WhatsApp message")
        await _safe_reply(
            whatsapp,
            sender,
            "An unexpected error occurred while saving your product. Please try again.",
        )
        return

    reply = (
        f"Product {verb}!\n"
        f"Name: {product.title}\n"
        f"Price: {command.price}\n"
        f"ID: {product.id}\n"
        f"Store URL: {product.storefront_url}\n"
        f"Admin URL: {product.admin_url}"
    )
    await _safe_reply(whatsapp, sender, reply)


def create_app(
    *,
    settings: Settings | None = None,
    whatsapp_client: WhatsAppClient | None = None,
    shopify_client: ShopifyClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="ShopifyBot WhatsApp Webhook", version="0.1.0")

    def _get_settings() -> Settings:
        return settings if settings is not None else get_settings()

    def _get_whatsapp_client(cfg: Settings) -> WhatsAppClient:
        if whatsapp_client is not None:
            return whatsapp_client
        return WhatsAppClient(
            access_token=cfg.whatsapp_access_token,
            phone_number_id=cfg.whatsapp_phone_number_id,
            api_version=cfg.whatsapp_api_version,
        )

    cached_shopify_client: ShopifyClient | None = None

    def _get_shopify_client(cfg: Settings) -> ShopifyClient:
        nonlocal cached_shopify_client
        if shopify_client is not None:
            return shopify_client
        if cached_shopify_client is None:
            cached_shopify_client = ShopifyClient(
                store_domain=cfg.shopify_store_domain,
                access_token=cfg.shopify_access_token,
                client_id=cfg.shopify_client_id,
                client_secret=cfg.shopify_client_secret,
                api_version=cfg.shopify_api_version,
            )
        return cached_shopify_client

    @app.get("/health")
    async def health() -> dict[str, str]:
        try:
            _get_settings()
        except ValidationError as exc:
            invalid_fields = [
                ".".join(str(part) for part in err.get("loc", ())) or "settings"
                for err in exc.errors(include_input=False)
            ]
            logger.error(
                "Health check failed due to invalid configuration fields: %s",
                ", ".join(invalid_fields),
            )
            raise HTTPException(status_code=503, detail="Service misconfigured") from exc
        return {"status": "ok"}

    @app.get("/webhook", response_class=PlainTextResponse)
    async def verify_webhook(
        hub_mode: str | None = Query(default=None, alias="hub.mode"),
        hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
        hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
    ) -> PlainTextResponse:
        cfg = _get_settings()
        if (
            hub_mode == "subscribe"
            and hub_verify_token is not None
            and hub_challenge is not None
            and hmac.compare_digest(hub_verify_token, cfg.whatsapp_verify_token)
        ):
            return PlainTextResponse(content=hub_challenge, status_code=200)
        raise HTTPException(status_code=403, detail="Webhook verification failed")

    @app.post("/webhook")
    async def receive_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        cfg = _get_settings()
        raw_body = await request.body()

        signature = request.headers.get("X-Hub-Signature-256")
        if not verify_webhook_signature(raw_body, signature, cfg.whatsapp_app_secret):
            raise HTTPException(status_code=403, detail="Invalid webhook signature")

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

        messages = _extract_messages(payload)
        allowed = cfg.allowed_senders
        authorized_messages: list[dict[str, Any]] = []
        for msg in messages:
            sender = "".join(ch for ch in str(msg.get("from", "")) if ch.isdigit())
            if sender not in allowed:
                logger.warning("Ignoring WhatsApp message from unauthorized sender %s", sender)
                continue
            authorized_messages.append(msg)

        if authorized_messages:
            wa_client = _get_whatsapp_client(cfg)
            sh_client = _get_shopify_client(cfg)
            for msg in authorized_messages:
                background_tasks.add_task(process_whatsapp_message, msg, wa_client, sh_client)

        return {"status": "ok", "queued": len(authorized_messages)}

    return app


app = create_app()


def main() -> None:
    """Run the webhook server via uvicorn."""
    logging.basicConfig(level=logging.INFO)
    cfg = get_settings()
    uvicorn.run("shopify_bot.app:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    main()
