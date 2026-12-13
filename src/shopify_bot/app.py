"""FastAPI webhook server for Meta WhatsApp Cloud API -> Shopify Admin REST API."""

import asyncio
import hmac
import json
import logging
import time
from collections import OrderedDict
from typing import Any

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from shopify_bot.config import MerchantConfig, Settings, get_settings, normalize_phone
from shopify_bot.parser import USAGE_HELP, ParseError, parse_product_caption
from shopify_bot.shopify import (
    ShopifyClient,
    ShopifyError,
    build_image_attachment,
    description_to_html,
)
from shopify_bot.whatsapp import WhatsAppClient, verify_webhook_signature

logger = logging.getLogger(__name__)


class MessageDeduplicator:
    """Bounded TTL cache of processed WhatsApp message IDs to ignore webhook retries."""

    def __init__(self, *, ttl_seconds: int = 3600, max_entries: int = 10000) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._seen: OrderedDict[str, float] = OrderedDict()

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_seconds
        while self._seen:
            _, ts = next(iter(self._seen.items()))
            if ts > cutoff:
                break
            self._seen.popitem(last=False)

    def mark_if_new(self, message_id: str | None) -> bool:
        """Record message_id and return True if it has not been seen within the TTL."""
        if not message_id:
            return True
        now = time.monotonic()
        self._prune(now)
        if message_id in self._seen:
            self._seen.move_to_end(message_id)
            return False
        self._seen[message_id] = now
        while len(self._seen) > self._max_entries:
            self._seen.popitem(last=False)
        return True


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
    semaphore: asyncio.Semaphore | None = None,
) -> None:
    """Handle one incoming WhatsApp message end-to-end without aborting batch siblings."""
    try:
        if semaphore is not None:
            async with semaphore:
                await _process_whatsapp_message_inner(message, whatsapp, shopify)
            return
        await _process_whatsapp_message_inner(message, whatsapp, shopify)
    except Exception:
        logger.exception("Unhandled error while processing WhatsApp message %s", message.get("id"))


async def _process_whatsapp_message_inner(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
) -> None:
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
        except Exception as exc:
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
    shopify_clients: dict[str, ShopifyClient] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="ShopifyBot WhatsApp Webhook", version="0.2.0")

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

    cached_shopify_clients: dict[tuple[str, str, str, str, str], ShopifyClient] = {}
    deduplicator: MessageDeduplicator | None = None
    upload_semaphore: asyncio.Semaphore | None = None

    def _get_deduplicator(cfg: Settings) -> MessageDeduplicator:
        nonlocal deduplicator
        if deduplicator is None:
            deduplicator = MessageDeduplicator(
                ttl_seconds=cfg.dedup_ttl_seconds,
                max_entries=cfg.dedup_max_entries,
            )
        return deduplicator

    def _get_semaphore(cfg: Settings) -> asyncio.Semaphore:
        nonlocal upload_semaphore
        if upload_semaphore is None:
            upload_semaphore = asyncio.Semaphore(cfg.max_concurrent_uploads)
        return upload_semaphore

    def _get_shopify_client_for_merchant(
        sender: str,
        merchant: MerchantConfig,
    ) -> ShopifyClient:
        if shopify_clients is not None:
            injected = shopify_clients.get(sender) or shopify_clients.get(merchant.store_domain)
            if injected is not None:
                return injected
        if shopify_client is not None:
            return shopify_client

        cache_key = (
            merchant.store_domain,
            merchant.access_token,
            merchant.client_id,
            merchant.client_secret,
            merchant.api_version,
        )
        client = cached_shopify_clients.get(cache_key)
        if client is None:
            client = ShopifyClient(
                store_domain=merchant.store_domain,
                access_token=merchant.access_token,
                client_id=merchant.client_id,
                client_secret=merchant.client_secret,
                api_version=merchant.api_version,
            )
            cached_shopify_clients[cache_key] = client
        return client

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
        dedup = _get_deduplicator(cfg)
        queued_jobs: list[tuple[dict[str, Any], str, MerchantConfig]] = []
        duplicates_ignored = 0

        for msg in messages:
            sender = normalize_phone(str(msg.get("from", "")))
            merchant = cfg.get_merchant(sender)
            if merchant is None:
                logger.warning("Ignoring WhatsApp message from unauthorized sender %s", sender)
                continue

            msg_id = str(msg.get("id") or "").strip() or None
            if not dedup.mark_if_new(msg_id):
                logger.info("Ignoring duplicate WhatsApp webhook message_id=%s", msg_id)
                duplicates_ignored += 1
                continue

            queued_jobs.append((msg, sender, merchant))

        if queued_jobs:
            wa_client = _get_whatsapp_client(cfg)
            semaphore = _get_semaphore(cfg)
            for msg, sender, merchant in queued_jobs:
                sh_client = _get_shopify_client_for_merchant(sender, merchant)
                background_tasks.add_task(
                    process_whatsapp_message,
                    msg,
                    wa_client,
                    sh_client,
                    semaphore,
                )

        result: dict[str, Any] = {"status": "ok", "queued": len(queued_jobs)}
        if duplicates_ignored:
            result["duplicates_ignored"] = duplicates_ignored
        return result

    return app


app = create_app()


def main() -> None:
    """Run the webhook server via uvicorn."""
    logging.basicConfig(level=logging.INFO)
    cfg = get_settings()
    uvicorn.run("shopify_bot.app:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    main()
