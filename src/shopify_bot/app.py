"""FastAPI webhook server for Meta WhatsApp Cloud API -> Shopify Admin API."""

import asyncio
import base64
import contextvars
import hmac
import json
import logging
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from shopify_bot.alerts import create_shopify_alerts_router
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
from shopify_bot.whatsapp import MediaFile, WhatsAppClient, verify_webhook_signature

logger = logging.getLogger(__name__)

_LINK_CODE_RE = re.compile(r"^\s*link\s+(\d{6})\s*$", re.IGNORECASE)
_ADD_STAFF_RE = re.compile(r"^\s*add\s+staff\s*$", re.IGNORECASE)
_LIST_STAFF_RE = re.compile(r"^\s*list\s+staff\s*$", re.IGNORECASE)
_REMOVE_STAFF_RE = re.compile(r"^\s*remove\s+staff\s+([+\d\s\-()]+)\s*$", re.IGNORECASE)
_USAGE_RE = re.compile(r"^\s*(?:usage|plan)\s*$", re.IGNORECASE)

_MUTATING_ACTIONS = frozenset(
    {"create", "update", "set_inventory", "adjust_inventory", "set_status"}
)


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

    def peek_ids(self, sender: str) -> list[str]:
        return [mid for mid, _ in self._prune_sender(sender, time.monotonic())]

    def pop_all(self, sender: str) -> list[str]:
        entries = self._prune_sender(sender, time.monotonic())
        self._buffers.pop(sender, None)
        return [mid for mid, _ in entries]


@dataclass(frozen=True)
class PendingConfirmation:
    """A destructive action awaiting WhatsApp button confirmation from the sender."""

    product_id: int
    title: str
    status: str
    quota_counted: bool = False


class PendingConfirmationBuffer:
    """Bounded TTL store for pending interactive Confirm/Cancel actions."""

    def __init__(self, *, ttl_seconds: int = 300, max_entries: int = 1000) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._items: OrderedDict[tuple[str, str], tuple[PendingConfirmation, float]] = OrderedDict()

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_seconds
        while self._items:
            _, (_, ts) = next(iter(self._items.items()))
            if ts < cutoff:
                self._items.popitem(last=False)
            else:
                break

    def create(self, sender: str, action: PendingConfirmation) -> str:
        now = time.monotonic()
        self._prune(now)
        token = secrets.token_hex(6)
        self._items[(sender, token)] = (action, now)
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)
        return token

    def pop(self, sender: str, token: str) -> PendingConfirmation | None:
        now = time.monotonic()
        self._prune(now)
        entry = self._items.pop((sender, token), None)
        if entry is None:
            return None
        action, ts = entry
        if ts < now - self._ttl_seconds:
            return None
        return action


class ConversationHistoryBuffer:
    """Bounded per-(sender, store) TTL buffer of recent chat turns for follow-up context."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        max_messages: int = 6,
        max_keys: int = 2000,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_messages = max_messages
        self._max_keys = max_keys
        self._history: OrderedDict[tuple[str, str], tuple[list[dict[str, str]], float]] = (
            OrderedDict()
        )

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_seconds
        while self._history:
            _, (_, ts) = next(iter(self._history.items()))
            if ts > cutoff:
                break
            self._history.popitem(last=False)

    def get(self, sender: str, store_key: str) -> list[dict[str, str]]:
        now = time.monotonic()
        self._prune(now)
        key = (sender, store_key)
        entry = self._history.get(key)
        if entry is None:
            return []
        msgs, ts = entry
        if ts < now - self._ttl_seconds:
            self._history.pop(key, None)
            return []
        self._history.move_to_end(key)
        return list(msgs)

    def record(self, sender: str, store_key: str, user_text: str, assistant_text: str) -> None:
        u = user_text.strip()
        a = assistant_text.strip()
        if not u or not a:
            return
        now = time.monotonic()
        self._prune(now)
        key = (sender, store_key)
        existing = self._history.get(key)
        msgs = list(existing[0]) if existing and existing[1] >= now - self._ttl_seconds else []
        msgs.append({"role": "user", "content": u[:500]})
        msgs.append({"role": "assistant", "content": a[:800]})
        if len(msgs) > self._max_messages:
            msgs = msgs[-self._max_messages :]
        self._history[key] = (msgs, now)
        self._history.move_to_end(key)
        while len(self._history) > self._max_keys:
            self._history.popitem(last=False)

    def clear_sender(self, sender: str) -> None:
        for key in [k for k in self._history if k[0] == sender]:
            self._history.pop(key, None)


_REPLY_SINK: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_REPLY_SINK", default=None
)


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
    sink = _REPLY_SINK.get()
    if sink is not None:
        sink.append(body)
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


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")
_SEARCH_STOPWORDS = frozenset({"and", "or", "not", "the", "of", "for", "a", "an", "in", "to"})
_FUZZY_MIN_SCORE = 0.65
_FUZZY_MARGIN = 0.12
_FUZZY_OR_LIMIT = 50
_FUZZY_TRUNCATED_AUTO_SCORE = 0.85


def _fuzzy_title_score(query: str, title: str) -> float:
    """Return similarity in [0, 1] between a spoken/typed query and a Shopify product title."""
    q_norm = " ".join(_TOKEN_RE.findall(query.lower()))
    t_norm = " ".join(_TOKEN_RE.findall(title.lower()))
    if not q_norm or not t_norm:
        return 0.0
    if q_norm == t_norm:
        return 1.0
    # Never fuzzy-match across differing numeric model numbers (e.g. "Model 16" vs "Model 15"),
    # while allowing spacing differences like "Hero12" vs "Hero 12".
    q_nums = set(_DIGITS_RE.findall(q_norm))
    if q_nums and not q_nums.issubset(_DIGITS_RE.findall(t_norm)):
        return 0.0
    q_tokens = [t for t in q_norm.split() if t not in _SEARCH_STOPWORDS] or q_norm.split()
    t_tokens = t_norm.split()
    seq_ratio = SequenceMatcher(None, q_norm, t_norm).ratio()
    token_scores = [
        max(SequenceMatcher(None, qt, tt).ratio() for tt in t_tokens) for qt in q_tokens
    ]
    avg_token = sum(token_scores) / len(token_scores)
    return 0.4 * seq_ratio + 0.6 * avg_token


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
        # Fallback for voice mishearings (e.g. "Royal Purple Cotta" -> "Royal Purple Cotton Kurta")
        # and typos where Shopify's strict all-terms search returns no results.
        tokens = [
            t
            for t in _TOKEN_RE.findall(query.lower())
            if len(t) >= 2 and t not in _SEARCH_STOPWORDS
        ]
        candidates: list[ShopifyProduct] = []
        or_truncated = False
        if len(tokens) >= 2:
            or_query = " OR ".join(f"title:{t}" for t in tokens[:6])
            candidates = await shopify.search_products(or_query, limit=_FUZZY_OR_LIMIT)
            or_truncated = len(candidates) >= _FUZZY_OR_LIMIT

        def _strong_matches(items: list[ShopifyProduct]) -> list[tuple[float, ShopifyProduct]]:
            ranked = sorted(
                ((_fuzzy_title_score(query, p.title), p) for p in items),
                key=lambda item: item[0],
                reverse=True,
            )
            return [(score, p) for score, p in ranked if score >= _FUZZY_MIN_SCORE]

        strong = _strong_matches(candidates)
        if not strong:
            catalog = await shopify.search_products("", limit=_FUZZY_OR_LIMIT)
            or_truncated = len(catalog) >= _FUZZY_OR_LIMIT
            strong = _strong_matches(catalog)

        if not strong:
            return None, f"No product found matching '{query}'."

        clear_winner = len(strong) == 1 or (strong[0][0] - strong[1][0]) >= _FUZZY_MARGIN
        if clear_winner and (not or_truncated or strong[0][0] >= _FUZZY_TRUNCATED_AUTO_SCORE):
            return strong[0][1], None
        matches = [p for _, p in strong[:5]]
        if len(matches) == 1:
            # Truncated search with a moderate-only match: ask seller to resend with exact ID/title.
            return (
                None,
                f"Did you mean '{matches[0].title}' (ID: {matches[0].id})? "
                "Please resend your command with the exact product name or ID.",
            )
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
    whatsapp: WhatsAppClient,
    media_ids: list[str],
    cache: dict[str, MediaFile] | None = None,
) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for media_id in media_ids:
        media = cache.get(media_id) if cache is not None else None
        if media is None:
            media = await whatsapp.download_media(media_id)
            if cache is not None:
                cache[media_id] = media
        images.append(build_image_attachment(media.content, filename=media.filename))
    return images


def _media_to_data_url(media: MediaFile) -> str:
    b64 = base64.b64encode(media.content).decode("ascii")
    return f"data:{media.mime_type};base64,{b64}"


async def process_whatsapp_message(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    semaphore: asyncio.Semaphore | None = None,
    llm_parser: OpenAICommandParser | None = None,
    image_buffer: PendingImageBuffer | None = None,
    confirm_buffer: PendingConfirmationBuffer | None = None,
    auto_publish_online_store: bool = False,
    *,
    sender_role: str = "owner",
    shop_domain: str | None = None,
    merchant_store: MerchantStore | None = None,
    free_plan_monthly_limit: int = 0,
    history_buffer: ConversationHistoryBuffer | None = None,
    low_stock_threshold: int = 5,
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
                    confirm_buffer=confirm_buffer,
                    auto_publish_online_store=auto_publish_online_store,
                    sender_role=sender_role,
                    shop_domain=shop_domain,
                    merchant_store=merchant_store,
                    free_plan_monthly_limit=free_plan_monthly_limit,
                    history_buffer=history_buffer,
                    low_stock_threshold=low_stock_threshold,
                )
            return
        await _process_whatsapp_message_inner(
            message,
            whatsapp,
            shopify,
            llm_parser=llm_parser,
            image_buffer=image_buffer,
            confirm_buffer=confirm_buffer,
            auto_publish_online_store=auto_publish_online_store,
            sender_role=sender_role,
            shop_domain=shop_domain,
            merchant_store=merchant_store,
            free_plan_monthly_limit=free_plan_monthly_limit,
            history_buffer=history_buffer,
            low_stock_threshold=low_stock_threshold,
        )
    except Exception:
        logger.exception("Unhandled error while processing WhatsApp message %s", message.get("id"))


async def _parse_incoming_command(
    text: str | None,
    *,
    has_image: bool,
    llm_parser: OpenAICommandParser | None,
    image_data_urls: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> SellerCommand:
    """Parse caption/text using deterministic pipe format first, then optional OpenAI parser."""
    if is_legacy_pipe_format(text):
        return command_from_structured(parse_product_caption(text))
    if llm_parser is not None:
        return await llm_parser.parse(
            text or "",
            has_image=has_image,
            image_data_urls=image_data_urls,
            history=history,
        )
    return command_from_structured(parse_product_caption(text))


async def _handle_interactive_reply(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    message: dict[str, Any],
    confirm_buffer: PendingConfirmationBuffer | None,
    *,
    sender_role: str = "owner",
    shop_domain: str | None = None,
    merchant_store: MerchantStore | None = None,
    free_plan_monthly_limit: int = 0,
) -> None:
    interactive = message.get("interactive") or {}
    button_reply = interactive.get("button_reply") or {}
    btn_id = str(button_reply.get("id") or "")
    if ":" not in btn_id or confirm_buffer is None:
        await _safe_reply(whatsapp, sender, "Unsupported interactive selection.")
        return

    verb, token = btn_id.split(":", 1)
    pending = confirm_buffer.pop(sender, token)
    if pending is None:
        await _safe_reply(whatsapp, sender, "That confirmation has expired or was already handled.")
        return

    if verb == "cancel":
        await _safe_reply(whatsapp, sender, f"Cancelled — '{pending.title}' was not modified.")
        return

    if verb == "confirm":
        if sender_role == "staff" and pending.status in ("active", "archived"):
            await _safe_reply(
                whatsapp,
                sender,
                "Only a store owner can publish or archive products.",
            )
            return
        if merchant_store is not None and shop_domain and not pending.quota_counted:
            allowed, used_count, eff_limit = merchant_store.check_and_increment_usage(
                shop_domain,
                default_free_limit=free_plan_monthly_limit,
            )
            if not allowed:
                await _safe_reply(
                    whatsapp,
                    sender,
                    f"Monthly limit reached ({used_count}/{eff_limit} actions on your free plan "
                    "this month). Upgrade to Pro for unlimited catalog & inventory actions.",
                )
                return
        try:
            updated = await shopify.set_product_status(pending.product_id, pending.status)
        except ShopifyError as exc:
            logger.error("Shopify confirmed status update failed: %s", exc)
            await _safe_reply(whatsapp, sender, f"Shopify error: {exc}")
            return
        await _safe_reply(
            whatsapp,
            sender,
            f"Product status updated!\n"
            f"Name: {updated.title}\n"
            f"Status: {pending.status}\n"
            f"Admin URL: {updated.admin_url}",
        )
        return

    await _safe_reply(whatsapp, sender, "Unsupported confirmation action.")


async def _process_whatsapp_message_inner(
    message: dict[str, Any],
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    *,
    llm_parser: OpenAICommandParser | None = None,
    image_buffer: PendingImageBuffer | None = None,
    confirm_buffer: PendingConfirmationBuffer | None = None,
    auto_publish_online_store: bool = False,
    sender_role: str = "owner",
    shop_domain: str | None = None,
    merchant_store: MerchantStore | None = None,
    free_plan_monthly_limit: int = 0,
    history_buffer: ConversationHistoryBuffer | None = None,
    low_stock_threshold: int = 5,
) -> None:
    sender = str(message["from"])
    msg_type = message.get("type")
    usage_text = NATURAL_USAGE_HELP if llm_parser is not None else USAGE_HELP
    store_key = (shop_domain or getattr(shopify, "store_domain", "") or "").strip().lower()

    if msg_type == "interactive":
        await _handle_interactive_reply(
            whatsapp,
            shopify,
            sender,
            message,
            confirm_buffer,
            sender_role=sender_role,
            shop_domain=shop_domain,
            merchant_store=merchant_store,
            free_plan_monthly_limit=free_plan_monthly_limit,
        )
        return

    raw_text: str | None = None
    current_media_id: str | None = None
    downloaded_cache: dict[str, MediaFile] = {}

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
                "Send more photos or send your product details (text or voice note) to publish.",
            )
            return
    elif msg_type == "text":
        raw_text = (message.get("text") or {}).get("body")
    elif msg_type == "audio":
        audio_obj = message.get("audio") or {}
        audio_id = audio_obj.get("id")
        if not audio_id:
            await _safe_reply(
                whatsapp, sender, "Could not read the voice note ID. Please try again."
            )
            return
        if llm_parser is None:
            await _safe_reply(
                whatsapp,
                sender,
                "Voice notes require AI parsing (configure AI_GATEWAY_API_KEY or OPENAI_API_KEY).",
            )
            return
        try:
            audio_media = await whatsapp.download_media(str(audio_id))
            raw_text = await llm_parser.transcribe_audio(
                audio_media.content,
                filename=audio_media.filename,
                mime_type=audio_media.mime_type,
            )
        except Exception as exc:
            logger.error("Voice note transcription failed: %s", exc)
            await _safe_reply(
                whatsapp,
                sender,
                "Could not transcribe your voice note right now. Please try again or send text.",
            )
            return
    else:
        await _safe_reply(
            whatsapp,
            sender,
            f"Unsupported message type '{msg_type}'.\n\n{usage_text}",
        )
        return

    buffered_count = image_buffer.peek_count(sender) if image_buffer is not None else 0
    has_any_image = bool(current_media_id) or buffered_count > 0

    vision_urls: list[str] | None = None
    if current_media_id and llm_parser is not None and not is_legacy_pipe_format(raw_text):
        try:
            media = await whatsapp.download_media(str(current_media_id))
            downloaded_cache[str(current_media_id)] = media
            vision_urls = [_media_to_data_url(media)]
        except Exception as exc:
            logger.warning("Could not prefetch image for vision parsing: %s", exc)

    chat_history = history_buffer.get(sender, store_key) if history_buffer is not None else None

    try:
        command = await _parse_incoming_command(
            raw_text,
            has_image=has_any_image,
            llm_parser=llm_parser,
            image_data_urls=vision_urls,
            history=chat_history,
        )
        # If seller sent buffered photo(s) earlier and now sent minimal details (e.g. just a price
        # or title + price), inspect the buffered photo(s) with Vision to infer missing details.
        needs_vision_inference = bool(
            command.clarification
            or command.action in ("help", "chat")
            or (
                command.action == "create"
                and (not command.title or not command.description or not command.product_type)
            )
        )
        if (
            llm_parser is not None
            and not vision_urls
            and buffered_count > 0
            and image_buffer is not None
            and not is_legacy_pipe_format(raw_text)
            and needs_vision_inference
        ):
            buf_ids = image_buffer.peek_ids(sender)[:3]
            buf_urls: list[str] = []
            for mid in buf_ids:
                try:
                    m = downloaded_cache.get(mid) or await whatsapp.download_media(mid)
                    downloaded_cache[mid] = m
                    buf_urls.append(_media_to_data_url(m))
                except Exception as exc:
                    logger.warning("Could not prefetch buffered image for vision: %s", exc)
            if buf_urls:
                command = await _parse_incoming_command(
                    raw_text,
                    has_image=True,
                    llm_parser=llm_parser,
                    image_data_urls=buf_urls,
                    history=chat_history,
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

    def _record_turn(reply_text: str) -> None:
        if history_buffer is not None and raw_text:
            history_buffer.record(sender, store_key, raw_text, reply_text)

    if command.clarification:
        await _safe_reply(whatsapp, sender, command.clarification)
        _record_turn(command.clarification)
        return

    if command.action == "chat":
        reply_body = (command.reply or "").strip() or usage_text
        await _safe_reply(whatsapp, sender, reply_body)
        _record_turn(reply_body)
        return

    if command.action == "help":
        reply_body = (command.reply or "").strip() or usage_text
        await _safe_reply(whatsapp, sender, reply_body)
        _record_turn(reply_body)
        return

    # Enforce multi-staff role permissions (staff can manage stock & create drafts only;
    # owners control editing, publishing, and archiving existing products).
    staff_draft_forced = False
    if sender_role == "staff":
        if command.action in ("set_status", "update"):
            await _safe_reply(
                whatsapp,
                sender,
                "Staff accounts can manage stock and create draft products, "
                "but only a store owner can edit, publish, or archive existing products.",
            )
            return
        if command.action == "create" and command.status != "draft":
            command = command.model_copy(update={"status": "draft"})
            staff_draft_forced = True

    # Check photo presence before quota or popping buffered photos so an over-quota create
    # never discards the seller's queued product images.
    has_buffered_photo = (image_buffer.peek_count(sender) if image_buffer is not None else 0) > 0
    if command.action == "create" and not current_media_id and not has_buffered_photo:
        await _safe_reply(
            whatsapp,
            sender,
            f"Please attach a product photo when creating a new product.\n\n{usage_text}",
        )
        return

    # Enforce per-store monthly plan quota for mutating catalog/inventory actions.
    # Deferred archive confirmations only consume quota once confirmed by the owner.
    is_deferred_archive = (
        command.action == "set_status"
        and command.status == "archived"
        and confirm_buffer is not None
    )
    if command.action in _MUTATING_ACTIONS and merchant_store is not None and shop_domain:
        if is_deferred_archive:
            allowed, used_count, eff_limit = merchant_store.has_remaining_quota(
                shop_domain,
                default_free_limit=free_plan_monthly_limit,
            )
        else:
            allowed, used_count, eff_limit = merchant_store.check_and_increment_usage(
                shop_domain,
                default_free_limit=free_plan_monthly_limit,
            )
        if not allowed:
            await _safe_reply(
                whatsapp,
                sender,
                f"Monthly limit reached ({used_count}/{eff_limit} actions on your free plan "
                "this month). Upgrade to Pro for unlimited catalog & inventory actions.",
            )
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

    images: list[dict[str, str]] | None = None
    if media_ids:
        try:
            images = await _download_media_attachments(whatsapp, media_ids, cache=downloaded_cache)
        except Exception as exc:
            logger.error("WhatsApp media download failed: %s", exc)
            await _safe_reply(
                whatsapp,
                sender,
                "Failed to download your image from WhatsApp. Please try sending it again.",
            )
            return

    reply_sink: list[str] = []
    sink_token = _REPLY_SINK.set(reply_sink)
    try:
        if command.action == "create":
            await _handle_create(
                whatsapp,
                shopify,
                sender,
                command,
                images,
                auto_publish_online_store=auto_publish_online_store,
                extra_note=(
                    "Note: Created as Draft (staff accounts require an owner to publish)."
                    if staff_draft_forced
                    else None
                ),
            )
        elif command.action == "update":
            await _handle_update(
                whatsapp,
                shopify,
                sender,
                command,
                images,
                confirm_buffer=confirm_buffer,
                auto_publish_online_store=auto_publish_online_store,
            )
        elif command.action == "set_inventory":
            await _handle_inventory_change(whatsapp, shopify, sender, command, mode="set")
        elif command.action == "adjust_inventory":
            await _handle_inventory_change(whatsapp, shopify, sender, command, mode="adjust")
        elif command.action == "get_inventory":
            await _handle_get_inventory(whatsapp, shopify, sender, command)
        elif command.action == "list_products":
            await _handle_list_products(
                whatsapp,
                shopify,
                sender,
                command,
                low_stock_threshold=low_stock_threshold,
            )
        elif command.action == "set_status":
            await _handle_set_status(
                whatsapp,
                shopify,
                sender,
                command,
                confirm_buffer=confirm_buffer,
                auto_publish_online_store=auto_publish_online_store,
            )
        if reply_sink:
            _record_turn(reply_sink[-1])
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
    finally:
        _REPLY_SINK.reset(sink_token)


async def _handle_create(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    images: list[dict[str, str]] | None,
    *,
    auto_publish_online_store: bool = False,
    extra_note: str | None = None,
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
    if extra_note:
        notes.append(extra_note)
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

    published_online_store = False
    if auto_publish_online_store and (command.status or "active") == "active":
        published_online_store, pub_note = await shopify.publish_to_online_store(product.id)
        if not published_online_store and pub_note:
            notes.append(f"Note: {pub_note}")

    lines = [
        "Product created!",
        f"Name: {product.title}",
        f"Price: {command.price}"
        + (f" (MRP: {command.compare_at_price})" if command.compare_at_price else ""),
        f"ID: {product.id}",
    ]
    if command.status:
        lines.append(f"Status: {command.status}")
    if published_online_store:
        lines.append("Online Store: Published")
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
    *,
    confirm_buffer: PendingConfirmationBuffer | None = None,
    auto_publish_online_store: bool = False,
) -> None:
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    defer_archive = command.status == "archived" and confirm_buffer is not None
    effective_status = None if defer_archive else command.status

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
            effective_status,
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
                status=effective_status,
            )
            try:
                await shopify.update_variant(matched_variant_id, variant_patch)
            except ShopifyError as exc:
                notes.append(f"Note: Product saved, but variant update failed ({exc}).")
        else:
            await shopify.update_variant(matched_variant_id, variant_patch)
            product = target
    elif has_product_fields or variant_patch:
        product = await shopify.update_product(
            target.id,
            title=command.title,
            body_html=body_html,
            variants=[variant_patch] if variant_patch else None,
            images=images,
            vendor=command.vendor,
            product_type=command.product_type,
            tags=command.tags or None,
            status=effective_status,
        )
    else:
        product = target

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

    published_online_store = False
    if auto_publish_online_store and effective_status == "active":
        published_online_store, pub_note = await shopify.publish_to_online_store(product.id)
        if not published_online_store and pub_note:
            notes.append(f"Note: {pub_note}")

    if defer_archive and confirm_buffer is not None:
        token = confirm_buffer.create(
            sender,
            PendingConfirmation(
                product_id=product.id,
                title=product.title,
                status="archived",
                quota_counted=True,
            ),
        )
        prefix = "Product details updated. " if (has_product_fields or variant_patch) else ""
        try:
            await whatsapp.send_interactive_buttons(
                sender,
                f"{prefix}Archive '{product.title}' (ID: {product.id})?\n"
                "This hides the product from your storefront and active catalog.",
                [(f"confirm:{token}", "Confirm Archive"), (f"cancel:{token}", "Cancel")],
            )
            return
        except Exception as exc:
            logger.warning("Interactive button send failed, falling back to text: %s", exc)
            notes.append("Note: Archive confirmation button failed; product was not archived.")

    price_display = command.price or (
        str((product.raw.get("variants") or [{}])[0].get("price", ""))
    )
    lines = [
        "Product updated!",
        f"Name: {product.title}",
        f"Price: {price_display}",
        f"ID: {product.id}",
    ]
    if published_online_store:
        lines.append("Online Store: Published")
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


async def _handle_list_products(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    *,
    low_stock_threshold: int = 5,
) -> None:
    page_limit = 50
    products = await shopify.search_products("", limit=page_limit)
    if not products:
        await _safe_reply(
            whatsapp,
            sender,
            "Your Shopify catalog doesn't have any products yet. "
            "Send a product photo + price to add your first item!",
        )
        return

    maybe_more = len(products) >= page_limit
    max_body_chars = 3900

    def _fit_lines(header: str, entries: list[str], *, footer: str | None = None) -> str:
        budget = max_body_chars - (len(footer) + 1 if footer else 0)
        out = [header]
        used = len(header)
        for idx, entry in enumerate(entries):
            if used + len(entry) + 1 > budget:
                remaining = len(entries) - idx
                out.append(f"...and {remaining} more (see Shopify Admin).")
                break
            out.append(entry)
            used += len(entry) + 1
        if footer:
            out.append(footer)
        return "\n".join(out)

    if command.out_of_stock_only or command.low_stock_only:
        only_out = command.out_of_stock_only and not command.low_stock_only
        cutoff = 0 if only_out else low_stock_threshold
        matched_lines: list[str] = []
        for p in products:
            for v in p.raw.get("variants") or []:
                qty = v.get("inventory_quantity")
                if qty is not None and int(qty) <= cutoff:
                    v_title = v.get("title") or "Default"
                    label = p.title if v_title == "Default Title" else f"{p.title} ({v_title})"
                    matched_lines.append(f"• {label}: {qty} left")
        scope_note = (
            f"Checked the first {len(products)} products (see Shopify Admin for full catalog)."
            if maybe_more
            else None
        )
        if not matched_lines:
            if only_out:
                msg = f"No out-of-stock items found across the {len(products)} checked products."
            else:
                msg = (
                    f"All {len(products)} checked products are well stocked "
                    f"(above {low_stock_threshold} units)."
                )
            if scope_note:
                msg = f"{msg}\n{scope_note}"
            await _safe_reply(whatsapp, sender, msg)
            return
        header = (
            "Out-of-stock items (0 or fewer left):"
            if only_out
            else f"Low-stock items (<= {low_stock_threshold} left):"
        )
        await _safe_reply(whatsapp, sender, _fit_lines(header, matched_lines, footer=scope_note))
        return

    entries: list[str] = []
    for p in products:
        variants = p.raw.get("variants") or []
        status = p.raw.get("status") or "active"
        prices = [str(v.get("price")) for v in variants if v.get("price") is not None]
        price_str = f"Price: {prices[0]}" if prices else ""
        if len(variants) == 1 and (variants[0].get("title") or "") in ("", "Default Title"):
            qty = variants[0].get("inventory_quantity")
            stock_str = f"Stock: {qty}" if qty is not None else "Stock: untracked"
        else:
            parts = []
            for v in variants[:5]:
                vt = v.get("title") or "Default"
                vq = v.get("inventory_quantity")
                parts.append(f"{vt}:{vq if vq is not None else '?'}")
            if len(variants) > 5:
                parts.append(f"+{len(variants) - 5} more")
            stock_str = ", ".join(parts)
        details = " | ".join(part for part in (price_str, stock_str, status) if part)
        entries.append(f"• {p.title} (ID: {p.id}) — {details}")
    footer = (
        f"Showing first {len(products)} products (see Shopify Admin for full catalog)."
        if maybe_more
        else None
    )
    await _safe_reply(
        whatsapp,
        sender,
        _fit_lines(f"Your Shopify products ({len(products)}):", entries, footer=footer),
    )


async def _handle_set_status(
    whatsapp: WhatsAppClient,
    shopify: ShopifyClient,
    sender: str,
    command: SellerCommand,
    *,
    confirm_buffer: PendingConfirmationBuffer | None = None,
    auto_publish_online_store: bool = False,
) -> None:
    if not command.status:
        await _safe_reply(whatsapp, sender, "Please specify active, draft, or archived.")
        return
    target, err = await _resolve_product(shopify, command)
    if err or target is None:
        await _safe_reply(whatsapp, sender, err or "Product not found.")
        return

    if command.status == "archived" and confirm_buffer is not None:
        token = confirm_buffer.create(
            sender,
            PendingConfirmation(product_id=target.id, title=target.title, status="archived"),
        )
        try:
            await whatsapp.send_interactive_buttons(
                to=sender,
                body=(
                    f"Archive '{target.title}' (ID: {target.id})?\n"
                    "This hides the product from your store."
                ),
                buttons=[
                    (f"confirm:{token}", "Confirm Archive"),
                    (f"cancel:{token}", "Cancel"),
                ],
            )
        except Exception:
            logger.exception("Failed to send WhatsApp confirmation buttons to %s", sender)
        return

    updated = await shopify.set_product_status(target.id, command.status)
    lines = [
        "Product status updated!",
        f"Name: {updated.title}",
        f"Status: {command.status}",
    ]
    if auto_publish_online_store and command.status == "active":
        published, pub_note = await shopify.publish_to_online_store(updated.id)
        if published:
            lines.append("Online Store: Published")
        elif pub_note:
            lines.append(f"Note: {pub_note}")
    lines.append(f"Admin URL: {updated.admin_url}")
    await _safe_reply(whatsapp, sender, "\n".join(lines))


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


async def _handle_list_staff(
    whatsapp: WhatsAppClient,
    store: MerchantStore,
    linked: LinkedMerchant,
) -> None:
    if linked.role != "owner":
        await _safe_reply(
            whatsapp, linked.phone, "Only the store owner can view linked team members."
        )
        return
    members = store.list_shop_phones(linked.shop_domain)
    if not members:
        await _safe_reply(whatsapp, linked.phone, f"No phones linked to {linked.shop_domain}.")
        return
    lines = [f"Team for {linked.shop_domain}:"]
    for phone, role in members:
        lines.append(f"- {phone} ({role})")
    await _safe_reply(whatsapp, linked.phone, "\n".join(lines))


async def _handle_remove_staff(
    whatsapp: WhatsAppClient,
    store: MerchantStore,
    linked: LinkedMerchant,
    target_phone: str,
) -> None:
    if linked.role != "owner":
        await _safe_reply(whatsapp, linked.phone, "Only the store owner can remove staff members.")
        return
    _, msg = store.remove_staff_phone(linked.shop_domain, target_phone)
    await _safe_reply(whatsapp, linked.phone, msg)


async def _handle_usage_status(
    whatsapp: WhatsAppClient,
    store: MerchantStore,
    linked: LinkedMerchant,
    free_plan_monthly_limit: int,
) -> None:
    plan, custom_limit = store.get_shop_plan(linked.shop_domain)
    used = store.get_monthly_usage(linked.shop_domain)
    if custom_limit is not None:
        limit = custom_limit
    elif plan == "pro":
        limit = 0
    else:
        limit = max(0, int(free_plan_monthly_limit))
    limit_str = f"{used} / {limit}" if limit > 0 else f"{used} (unlimited)"
    await _safe_reply(
        whatsapp,
        linked.phone,
        f"Store: {linked.shop_domain}\nPlan: {plan}\nActions this month: {limit_str}",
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
    pending_confirmations = PendingConfirmationBuffer()
    conversation_history = ConversationHistoryBuffer()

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
    app.include_router(
        create_shopify_alerts_router(
            get_cfg=_get_settings,
            get_whatsapp=_get_whatsapp_client,
            get_store=_get_merchant_store,
            is_duplicate_webhook=lambda wid: (
                not _get_deduplicator(_get_settings()).mark_if_new(wid)
            ),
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
                transcription_model=cfg.openai_transcription_model,
                transcription_api_key=cfg.openai_transcription_api_key,
                transcription_base_url=cfg.openai_transcription_base_url,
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

        client_id = merchant.client_id
        client_secret = merchant.client_secret
        on_token_refreshed = None
        if merchant.refresh_token and not client_id:
            cfg = _get_settings()
            if cfg.oauth_enabled:
                client_id = cfg.shopify_oauth_client_id
                client_secret = cfg.shopify_oauth_client_secret
                store = _get_merchant_store(cfg)
                if store is not None:
                    domain_for_cb = merchant.store_domain

                    def _persist_tokens(
                        new_access: str,
                        new_refresh: str,
                        new_expires_at: float | None,
                        expected_access: str,
                    ) -> bool:
                        return store.update_shop_tokens(
                            domain_for_cb,
                            access_token=new_access,
                            refresh_token=new_refresh,
                            access_token_expires_at=new_expires_at,
                            expected_access_token=expected_access,
                        )

                    on_token_refreshed = _persist_tokens

        if merchant.refresh_token and client_id and client_secret:
            cache_key = (
                merchant.store_domain,
                "oauth_refresh",
                client_id,
                client_secret,
                merchant.api_version,
            )
            client = cached_shopify_clients.get(cache_key)
            if client is not None and not client.matches_credentials(
                merchant.access_token, merchant.refresh_token
            ):
                client = None
        else:
            cache_key = (
                merchant.store_domain,
                merchant.access_token,
                client_id,
                client_secret,
                merchant.api_version,
            )
            client = cached_shopify_clients.get(cache_key)

        if client is None:
            client = ShopifyClient(
                store_domain=merchant.store_domain,
                access_token=merchant.access_token,
                refresh_token=merchant.refresh_token,
                access_token_expires_at=merchant.access_token_expires_at,
                client_id=client_id,
                client_secret=client_secret,
                api_version=merchant.api_version,
                on_token_refreshed=on_token_refreshed,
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
        queued_jobs: list[tuple[dict[str, Any], str, MerchantConfig, str, str | None]] = []
        pairing_replies: list[tuple[str, LinkedMerchant | None]] = []
        staff_jobs: list[tuple[str, LinkedMerchant, str | None]] = []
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
                    conversation_history.clear_sender(sender)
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

            # 3. Linked store team & plan commands (ADD STAFF, LIST STAFF, REMOVE STAFF, USAGE)
            if db_link is not None and store is not None:
                if _ADD_STAFF_RE.match(raw_text):
                    staff_jobs.append(("add", db_link, None))
                    continue
                if _LIST_STAFF_RE.match(raw_text):
                    staff_jobs.append(("list", db_link, None))
                    continue
                remove_match = _REMOVE_STAFF_RE.match(raw_text)
                if remove_match is not None:
                    staff_jobs.append(("remove", db_link, remove_match.group(1)))
                    continue
                if _USAGE_RE.match(raw_text):
                    staff_jobs.append(("usage", db_link, None))
                    continue

            sender_role = db_link.role if db_link is not None else "owner"
            db_shop_domain = db_link.shop_domain if db_link is not None else None
            queued_jobs.append((msg, sender, merchant, sender_role, db_shop_domain))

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
            for action_kind, linked, arg in staff_jobs:
                assert store is not None
                if action_kind == "add":
                    background_tasks.add_task(_handle_add_staff, wa_client, store, linked)
                elif action_kind == "list":
                    background_tasks.add_task(_handle_list_staff, wa_client, store, linked)
                elif action_kind == "remove":
                    background_tasks.add_task(
                        _handle_remove_staff, wa_client, store, linked, arg or ""
                    )
                elif action_kind == "usage":
                    background_tasks.add_task(
                        _handle_usage_status,
                        wa_client,
                        store,
                        linked,
                        cfg.free_plan_monthly_limit,
                    )

        if queued_jobs:
            wa_client = _get_whatsapp_client(cfg)
            semaphore = _get_semaphore(cfg)
            parser = _get_llm_parser(cfg)
            for msg, sender, merchant, sender_role, db_shop_domain in queued_jobs:
                sh_client = _get_shopify_client_for_merchant(sender, merchant)
                background_tasks.add_task(
                    process_whatsapp_message,
                    msg,
                    wa_client,
                    sh_client,
                    semaphore,
                    parser,
                    img_buf,
                    pending_confirmations,
                    cfg.shopify_auto_publish_online_store,
                    sender_role=sender_role,
                    shop_domain=db_shop_domain,
                    merchant_store=store,
                    free_plan_monthly_limit=cfg.free_plan_monthly_limit,
                    history_buffer=conversation_history,
                    low_stock_threshold=cfg.low_stock_threshold,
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
