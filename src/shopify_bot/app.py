"""FastAPI webhook server for Meta WhatsApp Cloud API -> Shopify Admin API."""

import asyncio
import hmac
import json
import logging
import re
import time
from collections import OrderedDict
from typing import Any

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from shopify_bot.config import MerchantConfig, Settings, get_settings, normalize_phone
from shopify_bot.llm_parser import (
    NATURAL_USAGE_HELP,
    LLMParserError,
    OpenAICommandParser,
    SellerCommand,
    command_from_structured,
    is_legacy_pipe_format,
)
from shopify_bot.oauth import create_oauth_router
from shopify_bot.parser import USAGE_HELP, ParseError, parse_product_caption
from shopify_bot.shopify import (
    ShopifyClient,
    ShopifyError,
    ShopifyProduct,
    build_image_attachment,
    description_to_html,
)
from shopify_bot.store import LinkedMerchant, MerchantStore
from shopify_bot.whatsapp import WhatsAppClient, verify_webhook_signature

logger = logging.getLogger(__name__)

_LINK_CODE_RE = re.compile(r"^\s*link\s+(\d{6})\s*$", re.IGNORECASE)
_ADD_STAFF_RE = re.compile(r"^\s*add\s+staff\s*$", re.IGNORECASE)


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


class PendingImageBuffer:
    """Per-sender TTL buffer of captionless photo media IDs for multi-photo product uploads."""

    def __init__(self, *, ttl_seconds: int = 120, max_per_sender: int = 10) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_per_sender = max_per_sender
        self._buffers: dict[str, list[tuple[str, float]]] = {}

    def _prune_sender(self, sender: str, now: float) -> list[tuple[str, float]]:
        cutoff = now - self._ttl_seconds
        entries = [(mid, ts) for mid, ts in self._buffers.get(sender, []) if ts > cutoff]
        if entries:
            self._buffers[sender] = entries
        else:
            self._buffers.pop(sender, None)
        return entries

    def add(self, sender: str, media_id: str) -> int:
        now = time.monotonic()
        entries = self._prune_sender(sender, now)
        entries.append((media_id, now))
        if len(entries) > self._max_per_sender:
            entries = entries[-self._max_per_sender :]
        self._buffers[sender] = entries
        return len(entries)

    def peek_count(self, sender: str) -> int:
        return len(self._prune_sender(sender, time.monotonic()))

    def pop_all(self, sender: str) -> list[str]:
        entries = self._prune_sender(sender, time.monotonic())
        self._buffers.pop(sender, None)
        return [mid for mid, _ in entries]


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


def _match_variant(
    variants: list[dict[str, Any]], variant_query: str | None
) -> tuple[dict[str, Any] | None, str | None]:
    """Select the target variant from a product's variants list.

    Returns ``(matched_variant, error_message)``.
    """
    if not variants:
        return None, "This product has no variants."
    if not variant_query:
        if len(variants) == 1:
            return variants[0], None
        names = ", ".join(str(v.get("title") or "Default") for v in variants)
        return None, f"Please specify which variant ({names})."

    q = variant_query.strip().lower()
    exact = [
        v
        for v in variants
        if str(v.get("title") or "").strip().lower() == q
        or (v.get("sku") and str(v.get("sku")).strip().lower() == q)
    ]
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        names = ", ".join(str(v.get("title") or "Default") for v in exact)
        return None, f"Could not uniquely match variant '{variant_query}'. Matching: {names}"

    partial = [
        v
        for v in variants
        if q in str(v.get("title") or "").strip().lower()
        or (v.get("sku") and q in str(v.get("sku")).strip().lower())
    ]
    if len(partial) == 1:
        return partial[0], None
    names = ", ".join(str(v.get("title") or "Default") for v in variants)
    return None, f"Could not uniquely match variant '{variant_query}'. Available: {names}"


async def _resolve_product(
    shopify: ShopifyClient,
    command: SellerCommand,
) -> tuple[ShopifyProduct | None, str | None]:
    """Locate a Shopify product by explicit product_id or fuzzy product_query."""
    if command.product_id is not None:
        return await shopify.get_product(command.product_id), None

    query = (command.product_query or command.title or "").strip()
    if not query:
        return None, "Please include the product name or Shopify product ID."

    matches = await shopify.search_products(query, limit=5)
    if not matches:
        return None, f"No product found matching '{query}'."
    if len(matches) == 1:
        return matches[0], None

    exact = [p for p in matches if p.title.strip().lower() == query.lower()]
    if len(exact) == 1:
        return exact[0], None

    lines = [f"Found multiple products matching '{query}'. Reply with the exact name or ID:"]
    for p in matches:
        lines.append(f"• {p.title} (ID: {p.id})")
    return None, "\n".join(lines)


def _build_create_variants_and_options(
    command: SellerCommand,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, list[int | None]]:
    """Build Shopify REST variants, options, and desired initial stock quantities."""
    desired_quantities: list[int | None] = []

    if command.variants:
        variants_payload: list[dict[str, Any]] = []
        for spec in command.variants:
            v: dict[str, Any] = {}
            price = spec.price or command.price
            if price is not None:
                v["price"] = price
            compare_at = spec.compare_at_price or command.compare_at_price
            if compare_at is not None:
                v["compare_at_price"] = compare_at
            if spec.option1:
                v["option1"] = spec.option1
            if spec.option2:
                v["option2"] = spec.option2
            if spec.sku:
                v["sku"] = spec.sku
            weight = spec.weight if spec.weight is not None else command.weight
            weight_unit = spec.weight_unit or command.weight_unit
            if weight is not None:
                v["weight"] = weight
                v["weight_unit"] = weight_unit or "g"
            req_ship = (
                spec.requires_shipping
                if spec.requires_shipping is not None
                else command.requires_shipping
            )
            if req_ship is not None:
                v["requires_shipping"] = req_ship
            qty = (
                spec.inventory_quantity
                if spec.inventory_quantity is not None
                else command.inventory_quantity
            )
            if qty is not None:
                v["inventory_management"] = "shopify"
            desired_quantities.append(qty)
            variants_payload.append(v)

        options_payload: list[dict[str, Any]] | None = None
        if command.options:
            options_payload = [{"name": opt} for opt in command.options]
        else:
            inferred: list[dict[str, Any]] = []
            if any(spec.option1 for spec in command.variants):
                inferred.append({"name": "Option 1"})
            if any(spec.option2 for spec in command.variants):
                inferred.append({"name": "Option 2"})
            options_payload = inferred or None
        return variants_payload, options_payload, desired_quantities

    single: dict[str, Any] = {"price": command.price}
    if command.compare_at_price is not None:
        single["compare_at_price"] = command.compare_at_price
    if command.weight is not None:
        single["weight"] = command.weight
        single["weight_unit"] = command.weight_unit or "g"
    if command.requires_shipping is not None:
        single["requires_shipping"] = command.requires_shipping
    if command.inventory_quantity is not None:
        single["inventory_management"] = "shopify"
    desired_quantities.append(command.inventory_quantity)
    return [single], None, desired_quantities


async def _download_media_attachments(
    whatsapp: WhatsAppClient, media_ids: list[str]
) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for media_id in media_ids:
        media = await whatsapp.download_media(media_id)
        images.append(build_image_attachment(media.content, filename=media.filename))
    return images


async def process_whatsapp_message(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    semaphore: asyncio.Semaphore | None = None,
    llm_parser: OpenAICommandParser | None = None,
    image_buffer: PendingImageBuffer | None = None,
) -> None:
    """Handle one incoming WhatsApp message end-to-end without aborting batch siblings."""
    try:
        if semaphore is not None:
            async with semaphore:
                await _process_whatsapp_message_inner(
                    message,
                    whatsapp,
                    shopify,
                    llm_parser=llm_parser,
                    image_buffer=image_buffer,
                )
            return
        await _process_whatsapp_message_inner(
            message,
            whatsapp,
            shopify,
            llm_parser=llm_parser,
            image_buffer=image_buffer,
        )
    except Exception:
        logger.exception("Unhandled error while processing WhatsApp message %s", message.get("id"))


async def _parse_incoming_command(
    text: str | None,
    *,
    has_image: bool,
    llm_parser: OpenAICommandParser | None,
) -> SellerCommand:
    """Parse caption/text using deterministic pipe format first, then optional OpenAI parser."""
    if is_legacy_pipe_format(text):
        return command_from_structured(parse_product_caption(text))
    if llm_parser is not None:
        return await llm_parser.parse(text or "", has_image=has_image)
    return command_from_structured(parse_product_caption(text))


async def _process_whatsapp_message_inner(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    *,
    llm_parser: OpenAICommandParser | None = None,
    image_buffer: PendingImageBuffer | None = None,
) -> None:
    sender = str(message["from"])
    msg_type = message.get("type")
    usage_text = NATURAL_USAGE_HELP if llm_parser is not None else USAGE_HELP

    raw_text: str | None = None
    current_media_id: str | None = None

    if msg_type == "image":
        image_obj = message.get("image") or {}
        raw_text = image_obj.get("caption")
        current_media_id = image_obj.get("id")
        if not current_media_id:
            await _safe_reply(
                whatsapp, sender, "Could not read the attached image ID. Please try again."
            )
            return
        # Captionless photo: buffer for multi-photo product upload
        if (not raw_text or not raw_text.strip()) and image_buffer is not None:
            count = image_buffer.add(sender, str(current_media_id))
            await _safe_reply(
                whatsapp,
                sender,
                f"Photo saved ({count} ready). "
                "Send more photos or send your product details to publish.",
            )
            return
    elif msg_type == "text":
        raw_text = (message.get("text") or {}).get("body")
    else:
        await _safe_reply(
            whatsapp,
            sender,
            f"Unsupported message type '{msg_type}'.\n\n{usage_text}",
        )
        return

    buffered_count = image_buffer.peek_count(sender) if image_buffer is not None else 0
    has_any_image = bool(current_media_id) or buffered_count > 0

    try:
        command = await _parse_incoming_command(
            raw_text,
            has_image=has_any_image,
            llm_parser=llm_parser,
        )
    except ParseError as exc:
        await _safe_reply(whatsapp, sender, str(exc))
        return
    except LLMParserError as exc:
        logger.error("OpenAI command parsing failed: %s", exc)
        await _safe_reply(
            whatsapp,
            sender,
            f"Could not understand your message right now. Try the quick format:\n\n{USAGE_HELP}",
        )
        return

    if command.clarification:
        await _safe_reply(whatsapp, sender, command.clarification)
        return

    if command.action == "help":
        await _safe_reply(whatsapp, sender, usage_text)
        return

    # Collect buffered photos only for new product creation; updates only use an image
    # explicitly attached to the update message itself so text edits never steal queued photos.
    media_ids: list[str] = []
    if command.action == "create":
        if image_buffer is not None:
            media_ids.extend(image_buffer.pop_all(sender))
        if current_media_id:
            media_ids.append(str(current_media_id))
    elif command.action == "update" and current_media_id:
        media_ids.append(str(current_media_id))

    if command.action == "create" and not media_ids:
        await _safe_reply(
            whatsapp,
            sender,
            f"Please attach a product photo when creating a new product.\n\n{usage_text}",
        )
        return

    images: list[dict[str, str]] | None = None
    if media_ids:
        try:
            images = await _download_media_attachments(whatsapp, media_ids)
        except Exception as exc:
            logger.error("WhatsApp media download failed: %s", exc)
            await _safe_reply(
                whatsapp,
                sender,
                "Failed to download your image from WhatsApp. Please try sending it again.",
            )
            return

    try:
        if command.action == "create":
            await _handle_create(whatsapp, shopify, sender, command, images)
        elif command.action == "update":
            await _handle_update(whatsapp, shopify, sender, command, images)
        elif command.action == "set_inventory":
            await _handle_inventory_change(whatsapp, shopify, sender, command, mode="set")
        elif command.action == "adjust_inventory":
            await _handle_inventory_change(whatsapp, shopify, sender, command, mode="adjust")
        elif command.action == "get_inventory":
            await _handle_get_inventory(whatsapp, shopify, sender, command)
        elif command.action == "set_status":
            await _handle_set_status(whatsapp, shopify, sender, command)
    except ShopifyError as exc:
        logger.error("Shopify API error: %s", exc)
        await _safe_reply(whatsapp, sender, f"Could not save product to Shopify: {exc}")
    except Exception:
        logger.exception("Unexpected error while processing WhatsApp message")
        await _safe_reply(
            whatsapp,
            sender,
            "An unexpected error occurred while saving your product. Please try again.",
        )


async def _handle_create(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    images: list[dict[str, str]] | None,
) -> None:
    if not command.title or not command.price:
        await _safe_reply(
            whatsapp,
            sender,
            "Please include at least a product name and price to create a product.",
        )
        return

    variants_payload, options_payload, desired_quantities = _build_create_variants_and_options(
        command
    )
    body_html = description_to_html(command.description or command.title)
    product = await shopify.create_product(
        title=command.title,
        body_html=body_html,
        variants=variants_payload,
        images=images,
        options=options_payload,
        vendor=command.vendor,
        product_type=command.product_type,
        tags=command.tags or None,
        status=command.status,
    )

    notes: list[str] = []
    created_variants = product.raw.get("variants") or []

    # Set initial inventory levels if requested
    stock_summary: list[str] = []
    if any(qty is not None for qty in desired_quantities):
        try:
            for idx, qty in enumerate(desired_quantities):
                if qty is None or idx >= len(created_variants):
                    continue
                inv_item_id = created_variants[idx].get("inventory_item_id")
                if inv_item_id:
                    available = await shopify.set_inventory_level(int(inv_item_id), qty)
                    v_title = created_variants[idx].get("title") or "Default"
                    stock_summary.append(f"{v_title}: {available}")
        except ShopifyError as exc:
            logger.warning("Could not set initial inventory levels: %s", exc)
            notes.append(
                "Note: Stock could not be set (ensure write_inventory & read_locations scopes)."
            )

    # Link collections if requested
    linked_collections: list[str] = []
    if command.collections:
        try:
            linked_collections = await shopify.add_product_to_collections(
                product.id, command.collections
            )
        except ShopifyError as exc:
            logger.warning("Could not link collections: %s", exc)
            notes.append(f"Note: Collections could not be linked ({exc}).")

    # Assign shipping profile if requested
    matched_profile: str | None = None
    if command.shipping_profile:
        variant_ids = [int(v["id"]) for v in created_variants if v.get("id")]
        try:
            matched_profile, available_profiles = await shopify.assign_shipping_profile(
                variant_ids, command.shipping_profile
            )
            if not matched_profile:
                avail = ", ".join(available_profiles) or "none found"
                notes.append(
                    f"Note: Shipping profile '{command.shipping_profile}' not found "
                    f"(available: {avail})."
                )
        except ShopifyError as exc:
            logger.warning("Could not assign shipping profile: %s", exc)
            notes.append(
                "Note: Shipping profile could not be assigned "
                "(ensure read_shipping & write_shipping scopes)."
            )

    lines = [
        "Product created!",
        f"Name: {product.title}",
        f"Price: {command.price}"
        + (f" (MRP: {command.compare_at_price})" if command.compare_at_price else ""),
        f"ID: {product.id}",
    ]
    if command.status:
        lines.append(f"Status: {command.status}")
    if images and len(images) > 1:
        lines.append(f"Photos: {len(images)}")
    if stock_summary:
        lines.append(f"Stock: {', '.join(stock_summary)}")
    if linked_collections:
        lines.append(f"Collections: {', '.join(linked_collections)}")
    if matched_profile:
        lines.append(f"Shipping: {matched_profile}")
    lines.append(f"Store URL: {product.storefront_url}")
    lines.append(f"Admin URL: {product.admin_url}")
    if notes:
        lines.extend(["", *notes])

    await _safe_reply(whatsapp, sender, "\n".join(lines))


async def _handle_update(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    images: list[dict[str, str]] | None,
) -> None:
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    variant_patch: dict[str, Any] = {}
    if command.price is not None:
        variant_patch["price"] = command.price
    if command.compare_at_price is not None:
        variant_patch["compare_at_price"] = command.compare_at_price
    if command.weight is not None:
        variant_patch["weight"] = command.weight
        variant_patch["weight_unit"] = command.weight_unit or "g"
    if command.requires_shipping is not None:
        variant_patch["requires_shipping"] = command.requires_shipping

    body_html = (
        description_to_html(command.description) if command.description is not None else None
    )
    has_product_fields = any(
        val is not None
        for val in (
            command.title,
            body_html,
            images,
            command.vendor,
            command.product_type,
            command.tags or None,
            command.status,
        )
    )

    notes: list[str] = []
    matched_variant_id: int | None = None
    if variant_patch and command.variant_query:
        existing_variants = target.raw.get("variants") or []
        matched_variant, v_err = _match_variant(existing_variants, command.variant_query)
        if v_err or matched_variant is None:
            await _safe_reply(whatsapp, sender, v_err or "Variant not found.")
            return
        matched_id = matched_variant.get("id")
        if not matched_id:
            await _safe_reply(whatsapp, sender, "Matched variant is missing an ID.")
            return
        matched_variant_id = int(matched_id)
        if has_product_fields:
            product = await shopify.update_product(
                target.id,
                title=command.title,
                body_html=body_html,
                images=images,
                vendor=command.vendor,
                product_type=command.product_type,
                tags=command.tags or None,
                status=command.status,
            )
            try:
                await shopify.update_variant(matched_variant_id, variant_patch)
            except ShopifyError as exc:
                notes.append(f"Note: Product saved, but variant update failed ({exc}).")
        else:
            await shopify.update_variant(matched_variant_id, variant_patch)
            product = target
    else:
        product = await shopify.update_product(
            target.id,
            title=command.title,
            body_html=body_html,
            variants=[variant_patch] if variant_patch else None,
            images=images,
            vendor=command.vendor,
            product_type=command.product_type,
            tags=command.tags or None,
            status=command.status,
        )

    linked_collections: list[str] = []
    if command.collections:
        try:
            linked_collections = await shopify.add_product_to_collections(
                product.id, command.collections
            )
        except ShopifyError as exc:
            notes.append(f"Note: Collections could not be linked ({exc}).")

    matched_profile: str | None = None
    if command.shipping_profile:
        if matched_variant_id is not None:
            variant_ids = [matched_variant_id]
        else:
            updated_variants = product.raw.get("variants") or []
            variant_ids = [int(v["id"]) for v in updated_variants if v.get("id")]
        try:
            matched_profile, available_profiles = await shopify.assign_shipping_profile(
                variant_ids, command.shipping_profile
            )
            if not matched_profile:
                avail = ", ".join(available_profiles) or "none found"
                notes.append(
                    f"Note: Shipping profile '{command.shipping_profile}' not found "
                    f"(available: {avail})."
                )
        except ShopifyError as exc:
            logger.warning("Could not assign shipping profile: %s", exc)
            notes.append(
                "Note: Shipping profile could not be assigned "
                "(ensure read_shipping & write_shipping scopes)."
            )

    price_display = command.price or (
        str((product.raw.get("variants") or [{}])[0].get("price", ""))
    )
    lines = [
        "Product updated!",
        f"Name: {product.title}",
        f"Price: {price_display}",
        f"ID: {product.id}",
    ]
    if linked_collections:
        lines.append(f"Collections: {', '.join(linked_collections)}")
    if matched_profile:
        lines.append(f"Shipping: {matched_profile}")
    lines.append(f"Store URL: {product.storefront_url}")
    lines.append(f"Admin URL: {product.admin_url}")
    if notes:
        lines.extend(["", *notes])

    await _safe_reply(whatsapp, sender, "\n".join(lines))


async def _handle_inventory_change(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    *,
    mode: str,
) -> None:
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    variants = target.raw.get("variants") or []
    variant, v_err = _match_variant(variants, command.variant_query)
    if v_err or variant is None:
        await _safe_reply(whatsapp, sender, v_err or "Variant not found.")
        return

    inv_item_id = variant.get("inventory_item_id")
    if not inv_item_id:
        await _safe_reply(
            whatsapp,
            sender,
            f"Inventory tracking is not enabled on '{target.title}'.",
        )
        return

    if mode == "set":
        if command.inventory_quantity is None:
            await _safe_reply(whatsapp, sender, "Please specify the target stock quantity.")
            return
        new_qty = await shopify.set_inventory_level(int(inv_item_id), command.inventory_quantity)
    else:
        if command.inventory_delta is None:
            await _safe_reply(whatsapp, sender, "Please specify how much stock to add or remove.")
            return
        new_qty = await shopify.adjust_inventory_level(int(inv_item_id), command.inventory_delta)

    v_label = variant.get("title") or "Default"
    await _safe_reply(
        whatsapp,
        sender,
        f"Inventory updated!\n"
        f"Product: {target.title}\n"
        f"Variant: {v_label}\n"
        f"Available Stock: {new_qty}\n"
        f"Admin URL: {target.admin_url}",
    )


async def _handle_get_inventory(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
) -> None:
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    variants = target.raw.get("variants") or []
    status = target.raw.get("status") or "active"
    lines = [
        f"Inventory for {target.title} (ID: {target.id})",
        f"Status: {status}",
    ]
    footer = f"Admin URL: {target.admin_url}"
    # Reserve space for footer and optional truncation notice within WhatsApp's 4,096-char limit
    max_body_chars = 3900 - len(footer)
    current_len = sum(len(line) + 1 for line in lines)
    for idx, v in enumerate(variants):
        v_title = v.get("title") or "Default"
        qty = v.get("inventory_quantity")
        price = v.get("price")
        qty_str = str(qty) if qty is not None else "untracked"
        entry = f"• {v_title}: {qty_str} in stock (Price: {price})"
        if current_len + len(entry) + 1 > max_body_chars:
            remaining = len(variants) - idx
            lines.append(f"...and {remaining} more variants (see Shopify Admin).")
            break
        lines.append(entry)
        current_len += len(entry) + 1
    lines.append(footer)
    await _safe_reply(whatsapp, sender, "\n".join(lines))


async def _handle_set_status(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
) -> None:
    if not command.status:
        await _safe_reply(whatsapp, sender, "Please specify active, draft, or archived.")
        return
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    updated = await shopify.set_product_status(target.id, command.status)
    await _safe_reply(
        whatsapp,
        sender,
        f"Product status updated!\n"
        f"Name: {updated.title}\n"
        f"Status: {command.status}\n"
        f"Admin URL: {updated.admin_url}",
    )


async def _send_pairing_reply(
    whatsapp: WhatsAppClient,
    sender: str,
    linked: LinkedMerchant | None,
    connect_url: str,
) -> None:
    if linked is None:
        await _safe_reply(
            whatsapp,
            sender,
            f"Invalid or expired pairing code. Visit {connect_url} to generate a fresh code.",
        )
        return
    await _safe_reply(
        whatsapp,
        sender,
        f"Connected to {linked.shop_domain} ({linked.role})!\n"
        "You can now send product photos and natural-language inventory commands right here.",
    )


async def _handle_add_staff(
    whatsapp: WhatsAppClient,
    store: MerchantStore,
    linked: LinkedMerchant,
) -> None:
    if linked.role != "owner":
        await _safe_reply(
            whatsapp,
            linked.phone,
            "Only the store owner can generate staff pairing codes.",
        )
        return
    code = store.create_pairing_code(linked.shop_domain, role="staff")
    await _safe_reply(
        whatsapp,
        linked.phone,
        f"Staff pairing code for {linked.shop_domain}: LINK {code}\n"
        "Forward this message to your staff member — it expires in 15 minutes and works once.",
    )


def create_app(
    *,
    settings: Settings | None = None,
    whatsapp_client: WhatsAppClient | None = None,
    shopify_client: ShopifyClient | None = None,
    shopify_clients: dict[str, ShopifyClient] | None = None,
    llm_parser: OpenAICommandParser | None = None,
    merchant_store: MerchantStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="ShopifyBot WhatsApp Webhook", version="0.4.0")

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
    cached_llm_parser: OpenAICommandParser | None = llm_parser
    cached_store: MerchantStore | None = merchant_store
    deduplicator: MessageDeduplicator | None = None
    upload_semaphore: asyncio.Semaphore | None = None
    pending_images: PendingImageBuffer | None = None

    def _get_merchant_store(cfg: Settings) -> MerchantStore | None:
        nonlocal cached_store
        if cached_store is not None:
            return cached_store
        if cfg.database_url:
            cached_store = MerchantStore(
                cfg.database_url,
                encryption_key=cfg.token_encryption_key,
                default_api_version=cfg.shopify_api_version,
            )
        return cached_store

    app.include_router(
        create_oauth_router(
            get_cfg=_get_settings,
            get_store=_get_merchant_store,
        )
    )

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

    def _get_image_buffer(cfg: Settings) -> PendingImageBuffer:
        nonlocal pending_images
        if pending_images is None:
            pending_images = PendingImageBuffer(ttl_seconds=cfg.media_batch_window_seconds)
        return pending_images

    def _get_llm_parser(cfg: Settings) -> OpenAICommandParser | None:
        nonlocal cached_llm_parser
        if cached_llm_parser is not None:
            return cached_llm_parser
        if cfg.openai_api_key:
            cached_llm_parser = OpenAICommandParser(
                api_key=cfg.openai_api_key,
                model=cfg.openai_model,
                base_url=cfg.openai_base_url,
            )
        return cached_llm_parser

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
        store = _get_merchant_store(cfg)
        img_buf = _get_image_buffer(cfg)
        queued_jobs: list[tuple[dict[str, Any], str, MerchantConfig]] = []
        pairing_replies: list[tuple[str, LinkedMerchant | None]] = []
        staff_jobs: list[LinkedMerchant] = []
        duplicates_ignored = 0

        for msg in messages:
            sender = normalize_phone(str(msg.get("from", "")))
            msg_id = str(msg.get("id") or "").strip() or None
            raw_text = (
                str((msg.get("text") or {}).get("body") or "") if msg.get("type") == "text" else ""
            )

            # 1. Self-serve WhatsApp pairing ("LINK 123456") runs synchronously so subsequent
            # messages in the same webhook batch resolve to the newly paired store and clear
            # any buffered photos from a previously linked store.
            link_match = _LINK_CODE_RE.match(raw_text) if store is not None else None
            if link_match is not None and sender:
                if not dedup.mark_if_new(msg_id):
                    logger.info("Ignoring duplicate WhatsApp webhook message_id=%s", msg_id)
                    duplicates_ignored += 1
                    continue
                assert store is not None
                linked_now = store.redeem_pairing_code(link_match.group(1), sender)
                if linked_now is not None:
                    img_buf.pop_all(sender)
                pairing_replies.append((sender, linked_now))
                continue

            # 2. Resolve merchant from persistent DB first, then MERCHANTS_JSON / single-merchant
            db_link = store.get_merchant_by_phone(sender) if store is not None else None
            merchant = db_link.merchant if db_link is not None else cfg.get_merchant(sender)
            if merchant is None:
                logger.warning("Ignoring WhatsApp message from unauthorized sender %s", sender)
                continue

            if not dedup.mark_if_new(msg_id):
                logger.info("Ignoring duplicate WhatsApp webhook message_id=%s", msg_id)
                duplicates_ignored += 1
                continue

            # 3. Linked store owners can generate a one-time staff pairing code via "ADD STAFF"
            if db_link is not None and store is not None and _ADD_STAFF_RE.match(raw_text):
                staff_jobs.append(db_link)
                continue

            queued_jobs.append((msg, sender, merchant))

        total_queued = len(queued_jobs) + len(pairing_replies) + len(staff_jobs)
        if total_queued:
            wa_client = _get_whatsapp_client(cfg)
            connect_base = cfg.app_base_url or str(request.base_url).rstrip("/")
            connect_url = f"{connect_base}/connect"
            for sender, linked_now in pairing_replies:
                background_tasks.add_task(
                    _send_pairing_reply,
                    wa_client,
                    sender,
                    linked_now,
                    connect_url,
                )
            for linked in staff_jobs:
                assert store is not None
                background_tasks.add_task(_handle_add_staff, wa_client, store, linked)

        if queued_jobs:
            wa_client = _get_whatsapp_client(cfg)
            semaphore = _get_semaphore(cfg)
            parser = _get_llm_parser(cfg)
            for msg, sender, merchant in queued_jobs:
                sh_client = _get_shopify_client_for_merchant(sender, merchant)
                background_tasks.add_task(
                    process_whatsapp_message,
                    msg,
                    wa_client,
                    sh_client,
                    semaphore,
                    parser,
                    img_buf,
                )

        result: dict[str, Any] = {"status": "ok", "queued": total_queued}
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
