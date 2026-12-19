"""Self-serve 1-click Shopify OAuth onboarding routes and HTML pages."""

from __future__ import annotations

import hashlib
import hmac
import html
import logging
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlencode

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from shopify_bot.config import Settings, normalize_domain
from shopify_bot.store import MerchantStore

logger = logging.getLogger(__name__)

_SHOP_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]?\.myshopify\.com$")
_SHOP_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]?$")


def validate_myshopify_domain(raw_shop: str) -> str:
    """Normalize and validate a Shopify store domain (*.myshopify.com)."""
    cleaned = normalize_domain(raw_shop).lower()
    if _SHOP_SLUG_RE.match(cleaned):
        cleaned = f"{cleaned}.myshopify.com"
    if not _SHOP_DOMAIN_RE.match(cleaned):
        raise ValueError(
            "Invalid Shopify store domain. Use your *.myshopify.com domain "
            "(e.g. my-store.myshopify.com)."
        )
    return cleaned


def verify_shopify_oauth_hmac(query_items: list[tuple[str, str]], client_secret: str) -> bool:
    """Verify Shopify's HMAC-SHA256 query signature on OAuth callbacks."""
    received_hmac = ""
    filtered: list[tuple[str, str]] = []
    for key, value in query_items:
        if key == "hmac":
            received_hmac = value
        elif key == "signature":
            continue
        else:
            filtered.append((key, value))
    if not received_hmac or not client_secret:
        return False

    filtered.sort(key=lambda item: item[0])
    message = urlencode(filtered)
    expected = hmac.new(
        client_secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(received_hmac, expected)


def _render_connect_page(*, oauth_enabled: bool, error: str | None = None) -> str:
    error_html = f'<div class="alert error">{html.escape(error)}</div>' if error else ""
    if not oauth_enabled:
        form_html = (
            '<div class="alert info">'
            "Self-serve Shopify OAuth is not configured on this server yet. "
            "Set <code>SHOPIFY_OAUTH_CLIENT_ID</code>, <code>SHOPIFY_OAUTH_CLIENT_SECRET</code>, "
            "and <code>DATABASE_URL</code> to enable 1-click onboarding."
            "</div>"
        )
    else:
        form_html = """
        <form method="get" action="/auth/shopify/start">
          <label for="shop">Shopify Store Domain</label>
          <input
            id="shop"
            name="shop"
            type="text"
            placeholder="your-store.myshopify.com"
            required
            autocomplete="off"
          />
          <button type="submit">Connect with Shopify</button>
        </form>
        <ol class="steps">
          <li>
            Enter your <code>*.myshopify.com</code> domain and approve permissions in Shopify.
          </li>
          <li>Receive your 6-digit WhatsApp pairing code.</li>
          <li>Tap the WhatsApp button to link your phone and start uploading products!</li>
        </ol>
        """
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Connect ShopifyBot</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f6f8fa;
      color: #111827;
      margin: 0;
      padding: 24px;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
      box-sizing: border-box;
    }}
    .card {{
      background: #ffffff;
      border-radius: 16px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
      max-width: 460px;
      width: 100%;
      padding: 32px;
    }}
    h1 {{ font-size: 1.5rem; margin: 0 0 8px; }}
    p.sub {{ color: #4b5563; margin: 0 0 24px; line-height: 1.5; }}
    label {{ display: block; font-weight: 600; font-size: 0.9rem; margin-bottom: 8px; }}
    input[type="text"] {{
      width: 100%;
      padding: 12px 14px;
      border: 1px solid #d1d5db;
      border-radius: 10px;
      font-size: 1rem;
      box-sizing: border-box;
      margin-bottom: 16px;
    }}
    button {{
      width: 100%;
      background: #16a34a;
      color: #ffffff;
      border: none;
      border-radius: 10px;
      padding: 13px 16px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: #15803d; }}
    .steps {{
      margin: 24px 0 0;
      padding-left: 20px;
      color: #4b5563;
      font-size: 0.92rem;
      line-height: 1.6;
    }}
    .alert {{
      padding: 12px 14px;
      border-radius: 10px;
      margin-bottom: 18px;
      font-size: 0.92rem;
      line-height: 1.45;
    }}
    .alert.error {{ background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }}
    .alert.info {{ background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; }}
    code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 6px; font-size: 0.88em; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>Connect ShopifyBot</h1>
    <p class="sub">
      Manage your Shopify products, prices, variants, and inventory directly from WhatsApp
      in 60 seconds.
    </p>
    {error_html}
    {form_html}
  </main>
</body>
</html>"""


def _render_connected_page(
    *,
    shop_domain: str,
    pairing_code: str,
    whatsapp_bot_number: str,
) -> str:
    safe_shop = html.escape(shop_domain)
    safe_code = html.escape(pairing_code)
    link_cmd = f"LINK {pairing_code}"
    safe_cmd = html.escape(link_cmd)

    wa_button_html = ""
    if whatsapp_bot_number:
        wa_url = f"https://wa.me/{whatsapp_bot_number}?text={quote(link_cmd)}"
        wa_button_html = (
            f'<a class="wa-btn" href="{html.escape(wa_url)}" target="_blank" rel="noopener">'
            "Open WhatsApp &amp; Link Store"
            "</a>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ShopifyBot Connected</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f6f8fa;
      color: #111827;
      margin: 0;
      padding: 24px;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
      box-sizing: border-box;
    }}
    .card {{
      background: #ffffff;
      border-radius: 16px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
      max-width: 480px;
      width: 100%;
      padding: 32px;
      text-align: center;
    }}
    .badge {{
      display: inline-block;
      background: #dcfce7;
      color: #166534;
      font-weight: 600;
      font-size: 0.85rem;
      padding: 6px 12px;
      border-radius: 999px;
      margin-bottom: 14px;
    }}
    h1 {{ font-size: 1.5rem; margin: 0 0 8px; }}
    p {{ color: #4b5563; line-height: 1.5; }}
    .code-box {{
      background: #f3f4f6;
      border: 1px dashed #9ca3af;
      border-radius: 12px;
      padding: 16px;
      margin: 20px 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: #111827;
    }}
    .wa-btn {{
      display: inline-block;
      width: 100%;
      box-sizing: border-box;
      background: #25d366;
      color: #ffffff;
      text-decoration: none;
      border-radius: 10px;
      padding: 14px 18px;
      font-size: 1rem;
      font-weight: 600;
      margin-top: 6px;
    }}
    .wa-btn:hover {{ background: #1ebe5d; }}
    .note {{ font-size: 0.86rem; color: #6b7280; margin-top: 16px; }}
  </style>
</head>
<body>
  <main class="card">
    <div class="badge">Shopify Connected</div>
    <h1>{safe_shop}</h1>
    <p>One last step — send this message to ShopifyBot on WhatsApp to link your phone number:</p>
    <div class="code-box">{safe_cmd}</div>
    {wa_button_html}
    <p class="note">
      Pairing code <strong>{safe_code}</strong> expires in 15 minutes and can only be used once.
    </p>
  </main>
</body>
</html>"""


def create_oauth_router(
    *,
    get_cfg: Callable[[], Settings],
    get_store: Callable[[Settings], MerchantStore | None],
    http_client: httpx.AsyncClient | None = None,
) -> APIRouter:
    """Create FastAPI router for /connect and Shopify OAuth endpoints."""
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    @router.get("/connect", response_class=HTMLResponse)
    async def connect_page(error: str | None = Query(default=None)) -> HTMLResponse:
        cfg = get_cfg()
        return HTMLResponse(_render_connect_page(oauth_enabled=cfg.oauth_enabled, error=error))

    @router.get("/auth/shopify/start")
    async def shopify_oauth_start(
        request: Request,
        shop: str = Query(..., description="Merchant's *.myshopify.com domain"),
    ) -> RedirectResponse:
        cfg = get_cfg()
        if not cfg.oauth_enabled:
            raise HTTPException(status_code=503, detail="Shopify OAuth is not configured")
        store = get_store(cfg)
        if store is None:
            raise HTTPException(status_code=503, detail="Merchant database is not configured")

        try:
            shop_domain = validate_myshopify_domain(shop)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state = store.create_oauth_state(shop_domain)
        base_url = cfg.app_base_url or str(request.base_url).rstrip("/")
        redirect_uri = f"{base_url}/auth/shopify/callback"

        params = urlencode(
            {
                "client_id": cfg.shopify_oauth_client_id,
                "scope": cfg.shopify_oauth_scopes,
                "redirect_uri": redirect_uri,
                "state": state,
            }
        )
        authorize_url = f"https://{shop_domain}/admin/oauth/authorize?{params}"
        return RedirectResponse(url=authorize_url, status_code=302)

    @router.get("/auth/shopify/callback", response_class=HTMLResponse)
    async def shopify_oauth_callback(
        request: Request,
        shop: str = Query(...),
        code: str = Query(...),
        state: str = Query(...),
        hmac_sig: str = Query(..., alias="hmac"),
    ) -> HTMLResponse:
        del hmac_sig  # validated from full raw query_params below
        cfg = get_cfg()
        if not cfg.oauth_enabled:
            raise HTTPException(status_code=503, detail="Shopify OAuth is not configured")
        store = get_store(cfg)
        if store is None:
            raise HTTPException(status_code=503, detail="Merchant database is not configured")

        try:
            shop_domain = validate_myshopify_domain(shop)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        query_items = list(request.query_params.multi_items())
        if not verify_shopify_oauth_hmac(query_items, cfg.shopify_oauth_client_secret):
            raise HTTPException(status_code=400, detail="Invalid Shopify OAuth HMAC signature")

        if not store.consume_oauth_state(state, shop_domain):
            raise HTTPException(status_code=400, detail="Invalid or expired OAuth state")

        token_url = f"https://{shop_domain}/admin/oauth/access_token"
        token_payload: dict[str, Any] = {
            "client_id": cfg.shopify_oauth_client_id,
            "client_secret": cfg.shopify_oauth_client_secret,
            "code": code,
            "expiring": 1,
        }
        try:
            if http_client is not None:
                resp = await http_client.post(token_url, json=token_payload)
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(token_url, json=token_payload)
        except httpx.HTTPError as exc:
            logger.error("Shopify OAuth token exchange failed for %s: %s", shop_domain, exc)
            raise HTTPException(
                status_code=502, detail="Failed to reach Shopify OAuth token endpoint"
            ) from exc

        if resp.is_error:
            logger.error(
                "Shopify OAuth token exchange error (%s) for %s: %s",
                resp.status_code,
                shop_domain,
                resp.text,
            )
            raise HTTPException(status_code=502, detail="Shopify rejected OAuth authorization code")

        data = resp.json()
        access_token = str(data.get("access_token") or "").strip()
        refresh_token = str(data.get("refresh_token") or "").strip() or None
        raw_expires_in = data.get("expires_in")
        access_token_expires_at: float | None = None
        if raw_expires_in is not None:
            try:
                access_token_expires_at = time.time() + float(raw_expires_in)
            except (TypeError, ValueError):
                access_token_expires_at = None
        granted_scopes = str(data.get("scope") or "").strip()
        if not access_token:
            raise HTTPException(
                status_code=502, detail="Shopify OAuth response missing access_token"
            )

        store.upsert_shop(
            shop_domain,
            access_token,
            refresh_token=refresh_token,
            access_token_expires_at=access_token_expires_at,
            scopes=granted_scopes,
            api_version=cfg.shopify_api_version,
        )
        store.clear_shop_links(shop_domain)
        pairing_code = store.create_pairing_code(shop_domain, role="owner")
        logger.info("Connected Shopify store %s via OAuth", shop_domain)

        return HTMLResponse(
            _render_connected_page(
                shop_domain=shop_domain,
                pairing_code=pairing_code,
                whatsapp_bot_number=cfg.whatsapp_bot_number,
            )
        )

    return router
