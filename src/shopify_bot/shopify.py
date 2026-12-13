"""Shopify Admin REST API client for creating and updating products."""

import asyncio
import base64
import html
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
CREATE_RETRYABLE_STATUS_CODES = frozenset({429, 503})
PRE_REQUEST_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
MAX_RETRY_AFTER_SECONDS = 30.0


class ShopifyError(RuntimeError):
    """Raised when a Shopify Admin REST API request fails."""


@dataclass(frozen=True)
class ShopifyProduct:
    """Normalized Shopify product returned by create/update operations."""

    id: int
    title: str
    handle: str
    admin_url: str
    storefront_url: str
    raw: dict[str, Any]


def build_image_attachment(content: bytes, filename: str = "product.jpg") -> dict[str, str]:
    """Encode raw image bytes as a Shopify Admin REST base64 attachment object."""
    return {
        "attachment": base64.b64encode(content).decode("ascii"),
        "filename": filename,
    }


def description_to_html(description: str) -> str:
    """Convert plain-text product description into safe HTML."""
    escaped = html.escape(description.strip())
    return f"<p>{escaped.replace(chr(10), '<br>')}</p>"


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds < 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


class ShopifyClient:
    """Async client for Shopify Admin REST API (/admin/api/<version>/products.json)."""

    def __init__(
        self,
        *,
        store_domain: str,
        access_token: str = "",
        client_id: str = "",
        client_secret: str = "",
        api_version: str = "2024-10",
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
        base_retry_delay: float = 0.5,
    ) -> None:
        access_token = access_token.strip()
        client_id = client_id.strip()
        client_secret = client_secret.strip()
        if not access_token and not (client_id and client_secret):
            raise ValueError("Provide either access_token or both client_id and client_secret")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if base_retry_delay < 0:
            raise ValueError("base_retry_delay must be >= 0")

        self.store_domain = (
            store_domain.removeprefix("https://").removeprefix("http://").rstrip("/")
        )
        self.access_token = access_token
        self.client_id = client_id
        self.client_secret = client_secret
        self.api_version = api_version
        self._base_url = f"https://{self.store_domain}/admin/api/{api_version}"
        self._http_client = http_client
        self._max_retries = max_retries
        self._base_retry_delay = base_retry_delay
        self._cached_token: str = ""
        self._token_expires_at: float = 0.0

    def _compute_backoff(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            if retry_after is not None:
                return retry_after
        return min(self._base_retry_delay * (2**attempt), MAX_RETRY_AFTER_SECONDS)

    async def _send_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
        data: dict[str, str] | None = None,
        idempotent: bool = True,
    ) -> httpx.Response:
        retryable_statuses = RETRYABLE_STATUS_CODES if idempotent else CREATE_RETRYABLE_STATUS_CODES
        last_exc: httpx.TransportError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = await self._http_client.request(
                        method, url, json=json, data=data, headers=headers
                    )
                else:
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        resp = await client.request(
                            method, url, json=json, data=data, headers=headers
                        )
            except httpx.TransportError as exc:
                last_exc = exc
                can_retry_transport = idempotent or isinstance(exc, PRE_REQUEST_TRANSPORT_ERRORS)
                if not can_retry_transport or attempt >= self._max_retries:
                    raise ShopifyError(f"Shopify network error: {exc}") from exc
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "Shopify transport error on %s %s (attempt %d/%d); retrying in %.2fs",
                    method,
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if resp.status_code in retryable_statuses and attempt < self._max_retries:
                delay = self._compute_backoff(attempt, resp)
                logger.warning(
                    "Shopify returned %d on %s %s (attempt %d/%d); retrying in %.2fs",
                    resp.status_code,
                    method,
                    url,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            return resp

        raise ShopifyError(f"Shopify request failed: {last_exc}")

    async def _get_access_token(self, *, force_refresh: bool = False) -> str:
        if self.access_token:
            return self.access_token
        if not force_refresh and self._cached_token and time.monotonic() < self._token_expires_at:
            return self._cached_token

        token_url = f"https://{self.store_domain}/admin/oauth/access_token"
        form_data = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        resp = await self._send_with_retry("POST", token_url, headers=headers, data=form_data)

        if resp.is_error:
            raise ShopifyError(
                f"Shopify OAuth token exchange failed ({resp.status_code}): {resp.text}"
            )
        payload = resp.json()
        token = payload.get("access_token")
        if not token:
            raise ShopifyError(f"Shopify OAuth response missing 'access_token': {payload}")
        expires_in = int(payload.get("expires_in") or 3600)
        self._cached_token = str(token)
        self._token_expires_at = time.monotonic() + max(expires_in - 60, 0)
        return self._cached_token

    async def _get_headers(self, *, force_refresh: bool = False) -> dict[str, str]:
        token = await self._get_access_token(force_refresh=force_refresh)
        return {
            "X-Shopify-Access-Token": token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _to_product(self, data: dict[str, Any]) -> ShopifyProduct:
        product = data.get("product")
        if not isinstance(product, dict) or "id" not in product:
            raise ShopifyError(f"Unexpected Shopify response payload: {data}")
        product_id = int(product["id"])
        handle = str(product.get("handle") or "")
        admin_url = f"https://{self.store_domain}/admin/products/{product_id}"
        storefront_url = f"https://{self.store_domain}/products/{handle}" if handle else admin_url
        return ShopifyProduct(
            id=product_id,
            title=str(product.get("title") or ""),
            handle=handle,
            admin_url=admin_url,
            storefront_url=storefront_url,
            raw=product,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        idempotent: bool = True,
    ) -> httpx.Response:
        url = f"{self._base_url}{path}"
        headers = await self._get_headers()
        resp = await self._send_with_retry(
            method, url, headers=headers, json=json, idempotent=idempotent
        )
        # If an OAuth token expired early, refresh once and retry
        if resp.status_code == 401 and not self.access_token and self.client_id:
            headers = await self._get_headers(force_refresh=True)
            resp = await self._send_with_retry(
                method, url, headers=headers, json=json, idempotent=idempotent
            )
        return resp

    async def get_product(self, product_id: int) -> ShopifyProduct:
        """Fetch an existing product via GET /admin/api/{version}/products/{product_id}.json."""
        resp = await self._request("GET", f"/products/{product_id}.json")
        if resp.is_error:
            raise ShopifyError(f"Shopify get_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())

    async def create_product(
        self,
        *,
        title: str,
        body_html: str,
        variants: list[dict[str, Any]],
        images: list[dict[str, Any]] | None = None,
    ) -> ShopifyProduct:
        """Create a product via POST /admin/api/{version}/products.json."""
        product_payload: dict[str, Any] = {
            "title": title,
            "body_html": body_html,
            "variants": variants,
        }
        if images:
            product_payload["images"] = images

        resp = await self._request(
            "POST", "/products.json", json={"product": product_payload}, idempotent=False
        )
        if resp.is_error:
            raise ShopifyError(f"Shopify create_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())

    async def update_product(
        self,
        product_id: int,
        *,
        title: str,
        body_html: str,
        variants: list[dict[str, Any]],
        images: list[dict[str, Any]] | None = None,
    ) -> ShopifyProduct:
        """Update a product via PUT /admin/api/{version}/products/{product_id}.json.

        When ``variants`` lacks variant IDs, fetches existing variants first and preserves
        their IDs so Shopify updates them in-place instead of deleting existing variants.
        """
        resolved_variants = variants
        if variants and all("id" not in v for v in variants):
            existing = await self.get_product(product_id)
            existing_variants = existing.raw.get("variants") or []
            if existing_variants:
                new_price = variants[0].get("price")
                resolved_variants = [
                    {"id": v["id"], **({"price": new_price} if new_price is not None else {})}
                    for v in existing_variants
                    if "id" in v
                ]

        product_payload: dict[str, Any] = {
            "id": product_id,
            "title": title,
            "body_html": body_html,
            "variants": resolved_variants,
        }
        if images:
            product_payload["images"] = images

        resp = await self._request(
            "PUT", f"/products/{product_id}.json", json={"product": product_payload}
        )
        if resp.is_error:
            raise ShopifyError(f"Shopify update_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())
