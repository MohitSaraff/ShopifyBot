"""Shopify Admin REST API client for creating and updating products."""

import asyncio
import base64
import html
import logging
import time
from collections.abc import Callable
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
        refresh_token: str = "",
        access_token_expires_at: float | None = None,
        client_id: str = "",
        client_secret: str = "",
        api_version: str = "2024-10",
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
        base_retry_delay: float = 0.5,
        on_token_refreshed: Callable[[str, str, float | None, str], bool | None] | None = None,
    ) -> None:
        access_token = access_token.strip()
        refresh_token = refresh_token.strip()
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
        self.refresh_token = refresh_token
        self._persisted_access_token = access_token
        self._persisted_refresh_token = refresh_token
        self._access_token_expires_at = access_token_expires_at
        self._on_token_refreshed = on_token_refreshed
        self._tokens_dirty = False
        self.client_id = client_id
        self.client_secret = client_secret
        self.api_version = api_version
        self._base_url = f"https://{self.store_domain}/admin/api/{api_version}"
        self._http_client = http_client
        self._max_retries = max_retries
        self._base_retry_delay = base_retry_delay
        self._cached_token: str = ""
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()
        self._primary_location_id: int | None = None

    @property
    def _can_refresh_token(self) -> bool:
        return bool(
            (self.refresh_token or not self.access_token) and self.client_id and self.client_secret
        )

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

    def matches_credentials(self, access_token: str, refresh_token: str) -> bool:
        """Return True if incoming credentials match either last-persisted or rotated tokens."""
        return (access_token == self.access_token and refresh_token == self.refresh_token) or (
            access_token == self._persisted_access_token
            and refresh_token == self._persisted_refresh_token
        )

    def _try_persist_tokens(self) -> None:
        if self._on_token_refreshed is None:
            self._tokens_dirty = False
            return
        try:
            saved = self._on_token_refreshed(
                self.access_token,
                self.refresh_token,
                self._access_token_expires_at,
                self._persisted_access_token,
            )
            if saved is not False:
                self._persisted_access_token = self.access_token
                self._persisted_refresh_token = self.refresh_token
            self._tokens_dirty = False
        except Exception:
            self._tokens_dirty = True
            logger.exception("Failed to persist refreshed Shopify tokens for %s", self.store_domain)

    async def _get_access_token(self, *, force_refresh: bool = False) -> str:
        # Expiring offline OAuth token with refresh_token rotation
        if self.refresh_token and self.client_id and self.client_secret:
            if (
                not force_refresh
                and self.access_token
                and (
                    self._access_token_expires_at is None
                    or time.time() < self._access_token_expires_at - 60
                )
            ):
                if self._tokens_dirty:
                    self._try_persist_tokens()
                return self.access_token

            async with self._token_lock:
                if (
                    not force_refresh
                    and self.access_token
                    and (
                        self._access_token_expires_at is None
                        or time.time() < self._access_token_expires_at - 60
                    )
                ):
                    return self.access_token

                token_url = f"https://{self.store_domain}/admin/oauth/access_token"
                form_data = {
                    "grant_type": "refresh_token",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "refresh_token": self.refresh_token,
                }
                headers = {"Content-Type": "application/x-www-form-urlencoded"}
                resp = await self._send_with_retry(
                    "POST", token_url, headers=headers, data=form_data
                )
                if resp.is_error:
                    raise ShopifyError(
                        f"Shopify OAuth token refresh failed ({resp.status_code}): {resp.text}"
                    )
                payload = resp.json()
                new_token = str(payload.get("access_token") or "").strip()
                if not new_token:
                    raise ShopifyError(f"Shopify OAuth refresh missing 'access_token': {payload}")
                new_refresh = str(payload.get("refresh_token") or "").strip() or self.refresh_token
                raw_expires_in = payload.get("expires_in")
                expires_at: float | None = None
                if raw_expires_in is not None:
                    try:
                        expires_at = time.time() + float(raw_expires_in)
                    except (TypeError, ValueError):
                        expires_at = None

                self.access_token = new_token
                self.refresh_token = new_refresh
                self._access_token_expires_at = expires_at
                self._try_persist_tokens()
                return self.access_token

        if self.access_token:
            return self.access_token
        if not force_refresh and self._cached_token and time.monotonic() < self._token_expires_at:
            return self._cached_token

        async with self._token_lock:
            if (
                not force_refresh
                and self._cached_token
                and time.monotonic() < self._token_expires_at
            ):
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
        if resp.status_code == 401 and self._can_refresh_token:
            headers = await self._get_headers(force_refresh=True)
            resp = await self._send_with_retry(
                method, url, headers=headers, json=json, idempotent=idempotent
            )
        return resp

    async def graphql(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        *,
        idempotent: bool = True,
    ) -> dict[str, Any]:
        """Execute a Shopify Admin GraphQL query or mutation."""
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables
        resp = await self._request("POST", "/graphql.json", json=payload, idempotent=idempotent)
        if resp.is_error:
            raise ShopifyError(f"Shopify GraphQL failed ({resp.status_code}): {resp.text}")
        body = resp.json()
        errors = body.get("errors")
        if errors:
            raise ShopifyError(f"Shopify GraphQL errors: {errors}")
        return dict(body.get("data") or {})

    async def get_product(self, product_id: int) -> ShopifyProduct:
        """Fetch an existing product via GET /admin/api/{version}/products/{product_id}.json."""
        resp = await self._request("GET", f"/products/{product_id}.json")
        if resp.is_error:
            raise ShopifyError(f"Shopify get_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())

    async def search_products(self, query: str, *, limit: int = 5) -> list[ShopifyProduct]:
        """Search products by title or SKU using Shopify Admin GraphQL."""
        gql = """
        query SearchProducts($query: String!, $first: Int!) {
          products(first: $first, query: $query) {
            edges {
              node {
                legacyResourceId
                title
                handle
                status
                variants(first: 100) {
                  edges {
                    node {
                      legacyResourceId
                      title
                      price
                      compareAtPrice
                      sku
                      inventoryQuantity
                      inventoryItem {
                        legacyResourceId
                      }
                    }
                  }
                }
              }
            }
          }
        }
        """
        data = await self.graphql(gql, {"query": query, "first": limit}, idempotent=True)
        edges = ((data.get("products") or {}).get("edges")) or []
        results: list[ShopifyProduct] = []
        for edge in edges:
            node = edge.get("node") or {}
            raw_id = node.get("legacyResourceId")
            if not raw_id:
                continue
            pid = int(raw_id)
            handle = str(node.get("handle") or "")
            variants = []
            for v_edge in ((node.get("variants") or {}).get("edges")) or []:
                v = v_edge.get("node") or {}
                inv_item = v.get("inventoryItem") or {}
                variants.append(
                    {
                        "id": int(v["legacyResourceId"]) if v.get("legacyResourceId") else None,
                        "title": v.get("title") or "Default Title",
                        "price": v.get("price"),
                        "compare_at_price": v.get("compareAtPrice"),
                        "sku": v.get("sku"),
                        "inventory_quantity": v.get("inventoryQuantity"),
                        "inventory_item_id": (
                            int(inv_item["legacyResourceId"])
                            if inv_item.get("legacyResourceId")
                            else None
                        ),
                    }
                )
            admin_url = f"https://{self.store_domain}/admin/products/{pid}"
            storefront_url = (
                f"https://{self.store_domain}/products/{handle}" if handle else admin_url
            )
            results.append(
                ShopifyProduct(
                    id=pid,
                    title=str(node.get("title") or ""),
                    handle=handle,
                    admin_url=admin_url,
                    storefront_url=storefront_url,
                    raw={
                        "id": pid,
                        "title": node.get("title") or "",
                        "handle": handle,
                        "status": str(node.get("status") or "").lower(),
                        "variants": variants,
                    },
                )
            )
        return results

    async def get_primary_location_id(self) -> int:
        """Fetch and cache the store's primary active Shopify fulfillment location ID."""
        if self._primary_location_id is not None:
            return self._primary_location_id
        resp = await self._request("GET", "/locations.json")
        if resp.is_error:
            raise ShopifyError(f"Shopify get_locations failed ({resp.status_code}): {resp.text}")
        locations = resp.json().get("locations") or []
        active = [loc for loc in locations if loc.get("active", True)]
        chosen = active[0] if active else (locations[0] if locations else None)
        if not chosen or "id" not in chosen:
            raise ShopifyError("No Shopify fulfillment locations found for this store")
        self._primary_location_id = int(chosen["id"])
        return self._primary_location_id

    async def resolve_inventory_location_id(self, inventory_item_id: int) -> int:
        """Resolve the Shopify location where an inventory item is stocked.

        Raises ShopifyError if the item is stocked at multiple locations to avoid
        silently mutating the wrong warehouse.
        """
        resp = await self._request(
            "GET", f"/inventory_levels.json?inventory_item_ids={inventory_item_id}"
        )
        if resp.is_error:
            raise ShopifyError(
                f"Shopify get_inventory_levels failed ({resp.status_code}): {resp.text}"
            )
        levels = resp.json().get("inventory_levels") or []
        location_ids = list(
            dict.fromkeys(int(lvl["location_id"]) for lvl in levels if lvl.get("location_id"))
        )
        if len(location_ids) == 1:
            return location_ids[0]
        if len(location_ids) > 1:
            raise ShopifyError(
                f"Item is stocked at {len(location_ids)} locations; "
                "multi-location stock edits are not supported via WhatsApp yet."
            )
        return await self.get_primary_location_id()

    async def set_inventory_level(
        self,
        inventory_item_id: int,
        available: int,
        *,
        location_id: int | None = None,
    ) -> int:
        """Set exact available stock via POST /admin/api/{version}/inventory_levels/set.json."""
        loc_id = (
            location_id
            if location_id is not None
            else await self.resolve_inventory_location_id(inventory_item_id)
        )
        resp = await self._request(
            "POST",
            "/inventory_levels/set.json",
            json={
                "location_id": loc_id,
                "inventory_item_id": inventory_item_id,
                "available": available,
            },
            idempotent=True,
        )
        if resp.is_error:
            raise ShopifyError(
                f"Shopify set_inventory_level failed ({resp.status_code}): {resp.text}"
            )
        level = resp.json().get("inventory_level") or {}
        return int(level.get("available", available))

    async def adjust_inventory_level(
        self,
        inventory_item_id: int,
        adjustment: int,
        *,
        location_id: int | None = None,
    ) -> int:
        """Adjust available stock via POST /admin/api/{version}/inventory_levels/adjust.json."""
        loc_id = (
            location_id
            if location_id is not None
            else await self.resolve_inventory_location_id(inventory_item_id)
        )
        resp = await self._request(
            "POST",
            "/inventory_levels/adjust.json",
            json={
                "location_id": loc_id,
                "inventory_item_id": inventory_item_id,
                "available_adjustment": adjustment,
            },
            idempotent=False,
        )
        if resp.is_error:
            raise ShopifyError(
                f"Shopify adjust_inventory_level failed ({resp.status_code}): {resp.text}"
            )
        level = resp.json().get("inventory_level") or {}
        return int(level.get("available", 0))

    async def add_product_to_collections(
        self, product_id: int, collection_names: list[str]
    ) -> list[str]:
        """Attach a product to existing (or newly created) custom collections by title."""
        cleaned = [name.strip() for name in collection_names if name and name.strip()]
        if not cleaned:
            return []

        resp = await self._request("GET", "/custom_collections.json?limit=250")
        if resp.is_error:
            raise ShopifyError(
                f"Shopify list custom collections failed ({resp.status_code}): {resp.text}"
            )
        existing = resp.json().get("custom_collections") or []
        by_lower = {str(c.get("title", "")).strip().lower(): c for c in existing if c.get("id")}

        linked: list[str] = []
        for name in cleaned:
            col = by_lower.get(name.lower())
            if col is None:
                create_resp = await self._request(
                    "POST",
                    "/custom_collections.json",
                    json={"custom_collection": {"title": name}},
                    idempotent=False,
                )
                if create_resp.is_error:
                    raise ShopifyError(
                        f"Shopify create collection '{name}' failed ({create_resp.status_code}): "
                        f"{create_resp.text}"
                    )
                col = create_resp.json().get("custom_collection") or {}
                if col.get("id"):
                    by_lower[name.lower()] = col

            col_id = col.get("id")
            if not col_id:
                continue
            collect_resp = await self._request(
                "POST",
                "/collects.json",
                json={"collect": {"product_id": product_id, "collection_id": int(col_id)}},
                idempotent=True,
            )
            # 422 "already exists in this collection" is safe to treat as linked
            if collect_resp.is_error and collect_resp.status_code != 422:
                raise ShopifyError(
                    f"Shopify add to collection '{name}' failed ({collect_resp.status_code}): "
                    f"{collect_resp.text}"
                )
            linked.append(str(col.get("title") or name))
        return linked

    async def assign_shipping_profile(
        self, variant_ids: list[int], profile_name: str
    ) -> tuple[str | None, list[str]]:
        """Assign product variants to a Shopify Delivery Profile matched by name.

        Returns ``(matched_profile_name, available_profile_names)``.
        """
        target = profile_name.strip().lower()
        if not target or not variant_ids:
            return None, []

        list_gql = """
        query DeliveryProfiles {
          deliveryProfiles(first: 25) {
            edges {
              node {
                id
                name
              }
            }
          }
        }
        """
        data = await self.graphql(list_gql, idempotent=True)
        edges = ((data.get("deliveryProfiles") or {}).get("edges")) or []
        profiles = [
            (str(edge["node"]["id"]), str(edge["node"]["name"]))
            for edge in edges
            if edge.get("node", {}).get("id")
        ]
        available_names = [name for _, name in profiles]

        matched: tuple[str, str] | None = None
        for prof_id, name in profiles:
            if name.strip().lower() == target:
                matched = (prof_id, name)
                break
        if matched is None:
            partial_matches = [
                (prof_id, name)
                for prof_id, name in profiles
                if target in name.strip().lower() or name.strip().lower() in target
            ]
            if len(partial_matches) == 1:
                matched = partial_matches[0]
            elif len(partial_matches) > 1:
                return None, [name for _, name in partial_matches]

        if matched is None:
            return None, available_names

        prof_id, matched_name = matched
        variant_gids = [f"gid://shopify/ProductVariant/{vid}" for vid in variant_ids]
        update_gql = """
        mutation AssignShippingProfile($id: ID!, $profile: DeliveryProfileInput!) {
          deliveryProfileUpdate(id: $id, profile: $profile) {
            profile {
              id
              name
            }
            userErrors {
              field
              message
            }
          }
        }
        """
        res = await self.graphql(
            update_gql,
            {"id": prof_id, "profile": {"variantsToAssociate": variant_gids}},
            idempotent=True,
        )
        user_errors = ((res.get("deliveryProfileUpdate") or {}).get("userErrors")) or []
        if user_errors:
            raise ShopifyError(f"Shopify deliveryProfileUpdate failed: {user_errors}")
        return matched_name, available_names

    async def set_product_status(self, product_id: int, status: str) -> ShopifyProduct:
        """Update a product's status ('active', 'draft', or 'archived')."""
        resp = await self._request(
            "PUT",
            f"/products/{product_id}.json",
            json={"product": {"id": product_id, "status": status}},
        )
        if resp.is_error:
            raise ShopifyError(
                f"Shopify set_product_status failed ({resp.status_code}): {resp.text}"
            )
        return self._to_product(resp.json())

    async def publish_to_online_store(self, product_id: int) -> tuple[bool, str | None]:
        """Publish a product to the Online Store sales channel via GraphQL.

        Returns ``(True, None)`` when published, or ``(False, note)`` when the app lacks
        ``read_publications``/``write_publications`` scopes or no Online Store channel exists.
        """
        pub_id = getattr(self, "_online_store_publication_id", None)
        if not pub_id:
            try:
                data = await self.graphql(
                    """
                    query {
                      publications(first: 20) {
                        nodes { id name }
                      }
                    }
                    """
                )
            except ShopifyError as exc:
                return False, f"Online Store publish skipped ({exc})"
            nodes = (data.get("publications") or {}).get("nodes") or []
            for node in nodes:
                if str(node.get("name", "")).strip().lower() == "online store":
                    pub_id = str(node.get("id") or "")
                    break
            if not pub_id:
                return False, "Online Store sales channel not found"
            self._online_store_publication_id = pub_id

        mutation = """
        mutation PublishToOnlineStore($id: ID!, $input: [PublicationInput!]!) {
          publishablePublish(id: $id, input: $input) {
            userErrors { field message }
          }
        }
        """
        try:
            result = await self.graphql(
                mutation,
                {
                    "id": f"gid://shopify/Product/{product_id}",
                    "input": [{"publicationId": pub_id}],
                },
            )
        except ShopifyError as exc:
            return False, f"Online Store publish skipped ({exc})"

        user_errors = (result.get("publishablePublish") or {}).get("userErrors") or []
        if user_errors:
            return False, f"Online Store publish error: {user_errors[0].get('message')}"
        return True, None

    async def create_product(
        self,
        *,
        title: str,
        body_html: str,
        variants: list[dict[str, Any]],
        images: list[dict[str, Any]] | None = None,
        options: list[dict[str, Any]] | None = None,
        vendor: str | None = None,
        product_type: str | None = None,
        tags: list[str] | None = None,
        status: str | None = None,
    ) -> ShopifyProduct:
        """Create a product via POST /admin/api/{version}/products.json."""
        product_payload: dict[str, Any] = {
            "title": title,
            "body_html": body_html,
            "variants": variants,
        }
        if images:
            product_payload["images"] = images
        if options:
            product_payload["options"] = options
        if vendor:
            product_payload["vendor"] = vendor
        if product_type:
            product_payload["product_type"] = product_type
        if tags:
            product_payload["tags"] = ", ".join(tags)
        if status:
            product_payload["status"] = status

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
        title: str | None = None,
        body_html: str | None = None,
        variants: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        vendor: str | None = None,
        product_type: str | None = None,
        tags: list[str] | None = None,
        status: str | None = None,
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
                patch = {k: v for k, v in variants[0].items() if v is not None}
                resolved_variants = [
                    {"id": v["id"], **patch} for v in existing_variants if "id" in v
                ]

        product_payload: dict[str, Any] = {"id": product_id}
        if title is not None:
            product_payload["title"] = title
        if body_html is not None:
            product_payload["body_html"] = body_html
        if resolved_variants:
            product_payload["variants"] = resolved_variants
        if images:
            product_payload["images"] = images
        if vendor is not None:
            product_payload["vendor"] = vendor
        if product_type is not None:
            product_payload["product_type"] = product_type
        if tags is not None:
            product_payload["tags"] = ", ".join(tags)
        if status is not None:
            product_payload["status"] = status

        resp = await self._request(
            "PUT", f"/products/{product_id}.json", json={"product": product_payload}
        )
        if resp.is_error:
            raise ShopifyError(f"Shopify update_product failed ({resp.status_code}): {resp.text}")
        return self._to_product(resp.json())

    async def update_variant(self, variant_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """Update a single variant in-place via PUT /admin/api/{version}/variants/{id}.json.

        Using the variant endpoint avoids replacing the product's variant list and
        cannot accidentally delete unlisted variants on large products.
        """
        resp = await self._request(
            "PUT",
            f"/variants/{variant_id}.json",
            json={"variant": {"id": variant_id, **patch}},
        )
        if resp.is_error:
            raise ShopifyError(f"Shopify update_variant failed ({resp.status_code}): {resp.text}")
        return resp.json().get("variant") or {}
