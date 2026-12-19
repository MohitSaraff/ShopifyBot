"""Natural-language WhatsApp command parser backed by OpenAI structured outputs."""

import json
import logging
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, field_validator

from shopify_bot.parser import ParseError, ProductCommand, _parse_price

logger = logging.getLogger(__name__)

ActionType = Literal[
    "create",
    "update",
    "set_inventory",
    "adjust_inventory",
    "get_inventory",
    "list_products",
    "set_status",
    "chat",
    "help",
]
ProductStatus = Literal["active", "draft", "archived"]
WeightUnit = Literal["g", "kg", "lb", "oz"]

NATURAL_USAGE_HELP = (
    "You can message naturally or use the quick format:\n\n"
    "Create a product (attach 1 or more photos):\n"
    "• Purple Cotton Kurta, ₹2,999 (MRP 3,999), sizes S/M/L 10 each, Men's Ethnic, 400g\n"
    "• Or quick format: Name | Price | Description\n\n"
    "Manage existing products & stock:\n"
    "• Update Purple Kurta price to 2499\n"
    "• Set Purple Kurta M stock to 15\n"
    "• Add 10 stock to Blue Linen Shirt\n"
    "• Sold 2 Purple Kurta L\n"
    "• Stock of Purple Kurta?\n"
    "• Hide / draft / archive Purple Kurta\n"
    "• Ship Purple Kurta via India Only profile"
)


class LLMParserError(RuntimeError):
    """Raised when OpenAI command parsing fails."""


class VariantSpec(BaseModel):
    """Specification for a single Shopify product variant."""

    option1: str | None = None
    option2: str | None = None
    price: str | None = None
    compare_at_price: str | None = None
    sku: str | None = None
    inventory_quantity: int | None = None
    weight: float | None = None
    weight_unit: WeightUnit | None = None
    requires_shipping: bool | None = None

    @field_validator("price", "compare_at_price", mode="before")
    @classmethod
    def normalize_optional_price(cls, value: Any) -> str | None:
        if value is None or str(value).strip() == "":
            return None
        try:
            return _parse_price(str(value))
        except ParseError:
            return None


class SellerCommand(BaseModel):
    """Structured real-world Shopify catalog & inventory command."""

    action: ActionType
    product_id: int | None = None
    product_query: str | None = None
    title: str | None = None
    description: str | None = None
    price: str | None = None
    compare_at_price: str | None = None
    vendor: str | None = None
    product_type: str | None = None
    tags: list[str] = Field(default_factory=list)
    collections: list[str] = Field(default_factory=list)
    status: ProductStatus | None = None
    options: list[str] = Field(default_factory=list)
    variants: list[VariantSpec] = Field(default_factory=list)
    inventory_quantity: int | None = None
    inventory_delta: int | None = None
    variant_query: str | None = None
    weight: float | None = None
    weight_unit: WeightUnit | None = None
    requires_shipping: bool | None = None
    shipping_profile: str | None = None
    clarification: str | None = None
    reply: str | None = None
    low_stock_only: bool = False
    out_of_stock_only: bool = False

    @field_validator("price", "compare_at_price", mode="before")
    @classmethod
    def normalize_optional_price(cls, value: Any) -> str | None:
        if value is None or str(value).strip() == "":
            return None
        try:
            return _parse_price(str(value))
        except ParseError:
            return None


def command_from_structured(cmd: ProductCommand) -> SellerCommand:
    """Convert a legacy pipe-parsed ProductCommand into a SellerCommand."""
    return SellerCommand(
        action=cmd.action,
        product_id=cmd.product_id,
        title=cmd.title,
        price=cmd.price,
        description=cmd.description,
    )


def is_legacy_pipe_format(text: str | None) -> bool:
    """Return True when the caption clearly uses the legacy '|' delimited format."""
    if not text:
        return False
    return text.count("|") >= 2


_SYSTEM_PROMPT = """You are a Shopify store & inventory assistant parsing WhatsApp messages from
e-commerce sellers into structured JSON commands.

Choose the best `action`:
- "create": Seller is adding a new product (usually with photo(s), name, price, optional
  MRP/compare_at_price, sizes/colors/variants, stock quantities, collections, tags, weight,
  shipping profile, status).
- "update": Seller is editing an existing product's title, price, MRP/compare_at_price,
  description, tags, collections, weight, or shipping profile (by product_id or product_query
  name/SKU).
- "set_inventory": Seller wants to set an exact stock count (e.g. "set Blue Shirt M stock to 15",
  "mark Red Saree out of stock" -> inventory_quantity=0).
- "adjust_inventory": Seller wants to add or subtract stock (e.g. "add 10 to Purple Kurta L" ->
  inventory_delta=10, "sold 2 Blue Shirt M offline" -> inventory_delta=-2).
- "get_inventory": Seller is asking how much stock is left or checking a specific product
  (e.g. "stock of Purple Kurta?", "how many Blue Shirts left?").
- "list_products": Seller wants to see their catalog or check stock across items (e.g. "show all
  my products", "list my catalog", "which items are low on stock?" -> low_stock_only=true,
  "which items are out of stock?" -> out_of_stock_only=true).
- "set_status": Seller wants to publish, unpublish/hide/draft, or archive a product
  (status="active"|"draft"|"archived").
- "chat": Conversational greetings ("hi", "hello", "hey"), capability questions ("what can you
  do?", "how do I use this?", "kaise kaam karte ho?"), thanks, or general questions about how to
  manage their Shopify store with you. Write a warm, concise, WhatsApp-friendly response in
  `reply` (matching the seller's language: English or Hinglish) covering your real capabilities:
  creating products from photos/text/voice notes, checking & updating stock, editing prices/MRP/
  variants/collections/shipping, publishing/drafting/archiving, listing products & low-stock
  items, new-order & low-stock alerts, staff management (`ADD STAFF`, `LIST STAFF`), and `USAGE`.
- "help": Fallback only when a message is empty or completely unintelligible.

Rules:
1. Extract numeric prices as plain strings with 2 decimals (strip currency symbols & commas).
   Put MRP / original strikethrough price in `compare_at_price` and selling price in `price`.
2. When sizes/colors are given (e.g. "sizes S, M, L 10 each" or "S:5, M:10, L:8"), set `options`
   (e.g. ["Size"]) and create one `variants` entry per variant with `option1`, `price` (inherit
   product price if not per-variant), and `inventory_quantity`.
3. For shipping regions / delivery profiles (e.g. "ship India only", "use international shipping",
   "heavy item shipping"), put the requested region/profile name in `shipping_profile`. If seller
   says digital / no shipping, set `requires_shipping=false`.
4. Normalize weight units to "g", "kg", "lb", or "oz" (e.g. "400 grams" -> weight=400,
   weight_unit="g").
5. Set `clarification` ONLY when essential info for the chosen action is missing (e.g. missing
   title or price on "create", or missing product name/ID on "update"/"set_status"/inventory).
   Otherwise ALWAYS set `clarification` to null.
6. If the seller didn't provide a description on "create", write a concise 1-sentence clean
   product description from the provided attributes.
7. Never invent a `product_id` unless the seller explicitly wrote a numeric Shopify ID. Otherwise
   put the product name in `product_query`.
8. When the seller mentions a specific size/color/SKU alongside a product name (e.g.
   "Sold 2 Purple Cotton Kurta M offline" or "Update Blue Linen Shirt L price to 2499"), put ONLY
   the product name in `product_query` ("Purple Cotton Kurta") and put the variant in
   `variant_query` ("M" / "L").
9. When product photo(s) are provided with the message, inspect the image(s) to infer a clean,
   accurate `title`, concise 1-2 sentence SEO `description`, `product_type`, and relevant `tags`
   whenever the seller omitted them (e.g. if they only typed a price like "2499" or
   "2999 sizes S/M/L").
   Never ask for clarification on title/description if you can clearly infer them from the photo.
10. Always output `product_query`, `title`, `variant_query`, `description`, `product_type`,
    `tags`, `collections`, and `shipping_profile` in standard English / Latin script. If the
    message or voice transcript is in Hindi, Hinglish, or another non-Latin script (e.g.
    "रोयल परपल कुर्ता का स्टॉक बताओ"), translate/transliterate product names and terms into
    clean English / Latin script (e.g. `product_query="Royal Purple Kurta"`).
11. Use prior conversation turns (when provided) to resolve follow-up references like "reduce M
    by 2", "change its price to 2799", "make it draft", or a seller's reply to a disambiguation /
    clarification prompt (e.g. replying "yes" or the exact product name/ID).
12. Set `reply` ONLY when `action` is "chat" (otherwise null). Set `low_stock_only` to true ONLY
    when `action` is "list_products" and the seller asks for low-stock items, and set
    `out_of_stock_only` to true ONLY when they specifically ask for out-of-stock / zero-stock items
    (otherwise false).
"""

_TRANSCRIPTION_PROMPT = (
    "Shopify product and inventory command in English or Hinglish. "
    "Write product names, colors, fabrics, and sizes in English Latin script "
    "(e.g. Royal Purple Cotton Kurta, Saree, Shirt, S, M, L, XL)."
)

_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "shopify_seller_command",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "create",
                        "update",
                        "set_inventory",
                        "adjust_inventory",
                        "get_inventory",
                        "list_products",
                        "set_status",
                        "chat",
                        "help",
                    ],
                },
                "product_id": {"type": ["integer", "null"]},
                "product_query": {"type": ["string", "null"]},
                "title": {"type": ["string", "null"]},
                "description": {"type": ["string", "null"]},
                "price": {"type": ["string", "null"]},
                "compare_at_price": {"type": ["string", "null"]},
                "vendor": {"type": ["string", "null"]},
                "product_type": {"type": ["string", "null"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "collections": {"type": "array", "items": {"type": "string"}},
                "status": {
                    "type": ["string", "null"],
                    "enum": ["active", "draft", "archived", None],
                },
                "options": {"type": "array", "items": {"type": "string"}},
                "variants": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "option1": {"type": ["string", "null"]},
                            "option2": {"type": ["string", "null"]},
                            "price": {"type": ["string", "null"]},
                            "compare_at_price": {"type": ["string", "null"]},
                            "sku": {"type": ["string", "null"]},
                            "inventory_quantity": {"type": ["integer", "null"]},
                            "weight": {"type": ["number", "null"]},
                            "weight_unit": {
                                "type": ["string", "null"],
                                "enum": ["g", "kg", "lb", "oz", None],
                            },
                            "requires_shipping": {"type": ["boolean", "null"]},
                        },
                        "required": [
                            "option1",
                            "option2",
                            "price",
                            "compare_at_price",
                            "sku",
                            "inventory_quantity",
                            "weight",
                            "weight_unit",
                            "requires_shipping",
                        ],
                    },
                },
                "inventory_quantity": {"type": ["integer", "null"]},
                "inventory_delta": {"type": ["integer", "null"]},
                "variant_query": {"type": ["string", "null"]},
                "weight": {"type": ["number", "null"]},
                "weight_unit": {
                    "type": ["string", "null"],
                    "enum": ["g", "kg", "lb", "oz", None],
                },
                "requires_shipping": {"type": ["boolean", "null"]},
                "shipping_profile": {"type": ["string", "null"]},
                "clarification": {"type": ["string", "null"]},
                "reply": {"type": ["string", "null"]},
                "low_stock_only": {"type": "boolean"},
                "out_of_stock_only": {"type": "boolean"},
            },
            "required": [
                "action",
                "product_id",
                "product_query",
                "title",
                "description",
                "price",
                "compare_at_price",
                "vendor",
                "product_type",
                "tags",
                "collections",
                "status",
                "options",
                "variants",
                "inventory_quantity",
                "inventory_delta",
                "variant_query",
                "weight",
                "weight_unit",
                "requires_shipping",
                "shipping_profile",
                "clarification",
                "reply",
                "low_stock_only",
                "out_of_stock_only",
            ],
        },
    },
}


class OpenAICommandParser:
    """Async OpenAI Chat Completions parser using strict JSON Schema structured outputs."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        transcription_model: str = "whisper-1",
        transcription_api_key: str = "",
        transcription_base_url: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned_url)
        host = (parsed.hostname or "").lower()
        is_local = host in ("localhost", "127.0.0.1", "::1")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and is_local):
            raise ValueError(
                "OPENAI_BASE_URL must use https:// for remote endpoints "
                "(http:// is only allowed for localhost/127.0.0.1)."
            )
        self.api_key = api_key.strip()
        self.model = model.strip() or "gpt-4o-mini"
        self.base_url = cleaned_url
        self.transcription_model = transcription_model.strip() or "whisper-1"
        self.transcription_api_key = transcription_api_key.strip() or self.api_key
        cleaned_tr_url = transcription_base_url.strip().rstrip("/") or cleaned_url
        tr_parsed = urlparse(cleaned_tr_url)
        tr_host = (tr_parsed.hostname or "").lower()
        is_local_tr = tr_host in ("localhost", "127.0.0.1", "::1")
        if tr_parsed.scheme != "https" and not (tr_parsed.scheme == "http" and is_local_tr):
            raise ValueError(
                "OPENAI_TRANSCRIPTION_BASE_URL must use https:// for remote endpoints "
                "(http:// is only allowed for localhost/127.0.0.1)."
            )
        self.transcription_base_url = cleaned_tr_url
        self._http_client = http_client

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.ogg",
        mime_type: str = "audio/ogg",
    ) -> str:
        """Transcribe a WhatsApp voice note via OpenAI-compatible /audio/transcriptions."""
        if (urlparse(self.transcription_base_url).hostname or "").lower() == "ai-gateway.vercel.sh":
            raise LLMParserError(
                "Vercel AI Gateway does not host /audio/transcriptions. "
                "Set OPENAI_TRANSCRIPTION_API_KEY and OPENAI_TRANSCRIPTION_BASE_URL "
                "(e.g. https://api.openai.com/v1 or Groq Whisper) to enable voice notes."
            )
        url = f"{self.transcription_base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.transcription_api_key}"}
        files = {"file": (filename, audio_bytes, mime_type)}
        data = {"model": self.transcription_model, "prompt": _TRANSCRIPTION_PROMPT}
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, data=data, files=files, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(url, data=data, files=files, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMParserError(f"Audio transcription request failed: {exc}") from exc

        if resp.is_error:
            raise LLMParserError(f"Audio transcription API error ({resp.status_code}): {resp.text}")

        try:
            text = str(resp.json().get("text") or "").strip()
        except (ValueError, AttributeError) as exc:
            raise LLMParserError(f"Unexpected transcription response: {exc}") from exc
        if not text:
            raise LLMParserError("Could not understand the voice note (empty transcript).")
        return text

    async def parse(
        self,
        text: str,
        *,
        has_image: bool = False,
        image_data_urls: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> SellerCommand:
        """Parse a seller's WhatsApp message (and optional photos/history) into a SellerCommand."""
        if not text or not text.strip():
            return SellerCommand(action="help")

        photo_flag = "yes" if (has_image or image_data_urls) else "no"
        user_prompt = f"Has attached product photo(s): {photo_flag}\nMessage:\n{text.strip()}"
        if image_data_urls:
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                *[
                    {"type": "image_url", "image_url": {"url": url, "detail": "low"}}
                    for url in image_data_urls[:3]
                ],
            ]
        else:
            user_content = user_prompt

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        history_messages: list[dict[str, Any]] = []
        if history:
            for item in history:
                role = item.get("role")
                msg_content = (item.get("content") or "").strip()
                if role in ("user", "assistant") and msg_content:
                    history_messages.append({"role": role, "content": msg_content})

        async def _post_completion(content: Any) -> httpx.Response:
            req_payload = {
                "model": self.model,
                "temperature": 0,
                "response_format": _RESPONSE_SCHEMA,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    *history_messages,
                    {"role": "user", "content": content},
                ],
            }
            if self._http_client is not None:
                return await self._http_client.post(url, json=req_payload, headers=headers)
            async with httpx.AsyncClient(timeout=30.0) as client:
                return await client.post(url, json=req_payload, headers=headers)

        try:
            resp = await _post_completion(user_content)
            # Text-only models reject multimodal image_url blocks with 400/422;
            # fall back gracefully to the text-only prompt so captions still succeed.
            if image_data_urls and resp.status_code in (400, 422):
                resp = await _post_completion(user_prompt)
        except httpx.HTTPError as exc:
            raise LLMParserError(f"OpenAI request failed: {exc}") from exc

        if resp.is_error:
            raise LLMParserError(f"OpenAI API error ({resp.status_code}): {resp.text}")

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return SellerCommand.model_validate(parsed)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise LLMParserError(f"Unexpected OpenAI structured response: {exc}") from exc
