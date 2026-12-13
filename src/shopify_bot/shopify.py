"""Shopify Admin REST API client for creating and updating products."""

import base64
import html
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
        access_token: str,
        api_version: str = "2024-10",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.store_domain = (
            store_domain.removeprefix("https://").removeprefix("http://").rstrip("/")
        )
        self.access_token = access_token
        self.api_version = api_version
        self._base_url = f"https://{self.store_domain}/admin/api/{api_version}"
        self._http_client = http_client

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "X-Shopify-Access-Token": self.access_token,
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

        url = f"{self._base_url}/products.json"
        if self._http_client is not None:
            resp = await self._http_client.post(
                url, json={"product": product_payload}, headers=self._headers
            )
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    url, json={"product": product_payload}, headers=self._headers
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
        """Update a product via PUT /admin/api/{version}/products/{product_id}.json."""
        product_payload: dict[str, Any] = {
            "id": product_id,
            "title": title,
            "body_html": body_html,
            "variants": variants,
        }
        if images:
            product_payload["images"] = images

        url = f"{self._base_url}/products/{product_id}.json"
        if self._http_client is not None:
            resp = await self._http_client.put(
                url, json={"product": product_payload}, headers=self._headers
            )
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.put(
                    url, json={"product": product_payload}, headers=self._headers
                )

        if resp.is_error:
            raise ShopifyError(f"Shopify update_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())
