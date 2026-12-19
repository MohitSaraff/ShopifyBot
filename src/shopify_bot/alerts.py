"""Proactive Shopify webhook handlers for WhatsApp new-order and low-stock alerts."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from shopify_bot.config import Settings, normalize_domain
from shopify_bot.store import MerchantStore
from shopify_bot.whatsapp import WhatsAppClient

logger = logging.getLogger(__name__)


def verify_shopify_webhook_hmac(raw_body: bytes, hmac_header: str, secret: str) -> bool:
    """Verify Shopify's base64-encoded HMAC-SHA256 webhook signature."""
    if not hmac_header or not secret:
        return False
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("ascii")
    return hmac.compare_digest(expected, hmac_header.strip())


def format_order_alert(payload: dict[str, Any], shop_domain: str) -> str:
    """Format a Shopify orders/create webhook payload into a concise WhatsApp alert."""
    order_name = str(payload.get("name") or f"#{payload.get('order_number') or '?'}")
    total_price = str(payload.get("total_price") or "0.00")
    currency = str(payload.get("currency") or "").strip()
    total_str = f"{currency} {total_price}".strip()

    customer = payload.get("customer") or {}
    first = str(customer.get("first_name") or "").strip()
    last = str(customer.get("last_name") or "").strip()
    customer_name = f"{first} {last}".strip() or str(payload.get("email") or "Guest")

    items_summary: list[str] = []
    line_items = payload.get("line_items") or []
    for item in line_items[:5]:
        qty = item.get("quantity", 1)
        title = str(item.get("title") or "Item")
        variant = str(item.get("variant_title") or "").strip()
        label = f"{qty}x {title}" + (f" ({variant})" if variant else "")
        items_summary.append(label)
    if len(line_items) > 5:
        items_summary.append(f"+{len(line_items) - 5} more")

    lines = [
        f"New Order {order_name}!",
        f"Store: {shop_domain}",
        f"Total: {total_str}",
        f"Customer: {customer_name}",
    ]
    if items_summary:
        lines.append(f"Items: {', '.join(items_summary)}")
    return "\n".join(lines)


def format_low_stock_alert(
    payload: dict[str, Any],
    shop_domain: str,
    threshold: int,
) -> str | None:
    """Format an inventory_levels/update webhook into a WhatsApp alert if <= threshold."""
    if threshold <= 0:
        return None
    raw_available = payload.get("available")
    if raw_available is None:
        return None
    try:
        available = int(raw_available)
    except (TypeError, ValueError):
        return None
    if available > threshold:
        return None

    item_id = payload.get("inventory_item_id") or "unknown"
    status_label = "OUT OF STOCK" if available <= 0 else f"Low Stock ({available} left)"
    return (
        f"Stock Alert: {status_label}\n"
        f"Store: {shop_domain}\n"
        f"Inventory Item ID: {item_id}\n"
        f"Remaining: {available} (threshold: {threshold})\n"
        'Reply e.g. "Add 10 stock to <product name>" to restock.'
    )


def _resolve_alert_recipients(
    shop_domain: str,
    cfg: Settings,
    merchant_store: MerchantStore | None,
) -> list[str]:
    """Return deduplicated WhatsApp phone numbers (store owners) to alert for a shop."""
    normalized = normalize_domain(shop_domain)
    if not normalized:
        return []
    recipients: list[str] = []
    staff_phones: set[str] = set()
    if merchant_store is not None:
        for phone, role in merchant_store.list_shop_phones(normalized):
            if role == "owner":
                recipients.append(phone)
            else:
                staff_phones.add(phone)
    for phone, m_cfg in cfg.merchant_map.items():
        if (
            m_cfg.store_domain == normalized
            and phone not in recipients
            and phone not in staff_phones
        ):
            recipients.append(phone)
    return recipients


async def _send_alerts(
    whatsapp: WhatsAppClient,
    recipients: list[str],
    text: str,
) -> None:
    for phone in recipients:
        try:
            await whatsapp.send_text_message(phone, text)
        except Exception as exc:
            logger.error("Failed to send Shopify alert to %s: %s", phone, exc)


def create_shopify_alerts_router(
    *,
    get_cfg: Callable[[], Settings],
    get_whatsapp: Callable[[Settings], WhatsAppClient],
    get_store: Callable[[Settings], MerchantStore | None],
    is_duplicate_webhook: Callable[[str], bool],
) -> APIRouter:
    """Create FastAPI router for HMAC-verified Shopify alert webhooks."""
    router = APIRouter(prefix="/webhooks/shopify", tags=["shopify-alerts"])

    async def _validate_and_parse(request: Request) -> tuple[Settings, str, dict[str, Any]] | None:
        cfg = get_cfg()
        if not cfg.shopify_webhook_secret:
            raise HTTPException(
                status_code=503,
                detail="Shopify webhook alerts are not configured (set SHOPIFY_WEBHOOK_SECRET).",
            )
        raw_body = await request.body()
        hmac_header = request.headers.get("X-Shopify-Hmac-Sha256", "")
        if not verify_shopify_webhook_hmac(raw_body, hmac_header, cfg.shopify_webhook_secret):
            raise HTTPException(status_code=401, detail="Invalid Shopify webhook HMAC signature")

        webhook_id = request.headers.get("X-Shopify-Webhook-Id", "").strip()
        if webhook_id and is_duplicate_webhook(f"shopify:{webhook_id}"):
            return None

        shop_domain = normalize_domain(request.headers.get("X-Shopify-Shop-Domain", ""))
        if not shop_domain:
            raise HTTPException(status_code=400, detail="Missing X-Shopify-Shop-Domain header")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")

        return cfg, shop_domain, payload

    @router.post("/orders-create")
    async def orders_create_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        parsed = await _validate_and_parse(request)
        if parsed is None:
            return {"status": "duplicate"}
        cfg, shop_domain, payload = parsed
        recipients = _resolve_alert_recipients(shop_domain, cfg, get_store(cfg))
        if not recipients:
            return {"status": "ignored", "reason": "no linked owner phones"}
        alert_text = format_order_alert(payload, shop_domain)
        background_tasks.add_task(_send_alerts, get_whatsapp(cfg), recipients, alert_text)
        return {"status": "accepted", "recipients": len(recipients)}

    @router.post("/inventory-update")
    async def inventory_update_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        parsed = await _validate_and_parse(request)
        if parsed is None:
            return {"status": "duplicate"}
        cfg, shop_domain, payload = parsed
        alert_text = format_low_stock_alert(payload, shop_domain, cfg.low_stock_threshold)
        if alert_text is None:
            return {"status": "ok", "alerted": False}
        recipients = _resolve_alert_recipients(shop_domain, cfg, get_store(cfg))
        if not recipients:
            return {"status": "ignored", "reason": "no linked owner phones"}
        background_tasks.add_task(_send_alerts, get_whatsapp(cfg), recipients, alert_text)
        return {"status": "accepted", "alerted": True, "recipients": len(recipients)}

    return router
