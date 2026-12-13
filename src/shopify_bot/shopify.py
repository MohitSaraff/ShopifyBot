"""Shopify Admin REST API client for creating and updating products."""

import base64
import html
import time
from dataclasses import dataclass
from typing import Any

import httpx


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
    ) -> None:
        access_token = access_token.strip()
        client_id = client_id.strip()
        client_secret = client_secret.strip()
        if not access_token and not (client_id and client_secret):
            raise ValueError("Provide either access_token or both client_id and client_secret")
        self.store_domain = (
            store_domain.removeprefix("https://").removeprefix("http://").rstrip("/")
        )
        self.access_token = access_token
        self.client_id = client_id
        self.client_secret = client_secret
        self.api_version = api_version
        self._base_url = f"https://{self.store_domain}/admin/api/{api_version}"
        self._http_client = http_client
        self._cached_token: str = ""
        self._token_expires_at: float = 0.0

    async def _get_access_token(self) -> str:
        if self.access_token:
            return self.access_token
        if self._cached_token and time.monotonic() < self._token_expires_at:
            return self._cached_token

        token_url = f"https://{self.store_domain}/admin/oauth/access_token"
        form_data = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if self._http_client is not None:
            resp = await self._http_client.post(token_url, data=form_data, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(token_url, data=form_data, headers=headers)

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

    async def _get_headers(self) -> dict[str, str]:
        token = await self._get_access_token()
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
    ) -> httpx.Response:
        url = f"{self._base_url}{path}"
        headers = await self._get_headers()
        if self._http_client is not None:
            return await self._http_client.request(method, url, json=json, headers=headers)
        async with httpx.AsyncClient(timeout=30.0) as client:
            return await client.request(method, url, json=json, headers=headers)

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

        resp = await self._request("POST", "/products.json", json={"product": product_payload})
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
