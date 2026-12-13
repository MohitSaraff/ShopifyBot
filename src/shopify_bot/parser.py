"""Structured caption parser for WhatsApp product messages."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

USAGE_HELP = (
    "Send a product photo with caption:\n"
    "Name | Price | Description\n\n"
    "Example:\n"
    "Blue Linen Shirt | 49.99 | Breathable 100% linen summer shirt\n\n"
    "To update an existing product:\n"
    "update <product_id> | Name | Price | Description"
)

_UPDATE_PREFIX_RE = re.compile(r"^update\s+(\S+)$", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"^(?:[$€£₹]|USD|EUR|GBP|INR)\s*", re.IGNORECASE)
_US_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_IN_THOUSANDS_RE = re.compile(r"^\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$")
_EU_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+,\d{1,2}$")
_DECIMAL_COMMA_RE = re.compile(r"^\d+,\d{1,2}$")


class ParseError(ValueError):
    """Raised when a WhatsApp caption cannot be parsed into a product command."""


@dataclass(frozen=True)
class ProductCommand:
    """Parsed instruction to create or update a Shopify product."""

    action: Literal["create", "update"]
    title: str
    price: str
    description: str
    product_id: int | None = None


def _parse_price(raw_price: str) -> str:
    cleaned = _CURRENCY_RE.sub("", raw_price.strip()).strip()
    if not cleaned:
        raise ParseError("Price is missing. Use a number like 49.99.")

    if "," in cleaned and "." in cleaned:
        if _US_THOUSANDS_RE.match(cleaned) or _IN_THOUSANDS_RE.match(cleaned):
            normalized = cleaned.replace(",", "")
        elif _EU_THOUSANDS_RE.match(cleaned):
            normalized = cleaned.replace(".", "").replace(",", ".")
        else:
            raise ParseError(f"Invalid price '{raw_price.strip()}'. Use a number like 49.99.")
    elif "," in cleaned:
        if _DECIMAL_COMMA_RE.match(cleaned):
            normalized = cleaned.replace(",", ".")
        elif _US_THOUSANDS_RE.match(cleaned) or _IN_THOUSANDS_RE.match(cleaned):
            normalized = cleaned.replace(",", "")
        else:
            raise ParseError(f"Invalid price '{raw_price.strip()}'. Use a number like 49.99.")
    else:
        normalized = cleaned

    try:
        amount = Decimal(normalized)
    except InvalidOperation as exc:
        raise ParseError(f"Invalid price '{raw_price.strip()}'. Use a number like 49.99.") from exc
    if not amount.is_finite() or amount < 0:
        raise ParseError(f"Price must be a non-negative number, got '{raw_price.strip()}'.")
    return f"{amount.quantize(Decimal('0.01'))}"


def parse_product_caption(text: str | None) -> ProductCommand:
    """Parse a structured WhatsApp caption into a ProductCommand.

    Supported formats:
    - Create: ``Name | Price | Description``
    - Update: ``update <product_id> | Name | Price | Description``
    """
    if not text or not text.strip():
        raise ParseError(f"Caption is required.\n\n{USAGE_HELP}")

    raw = text.strip()
    first_segment = raw.split("|", 1)[0].strip()
    update_match = _UPDATE_PREFIX_RE.match(first_segment)

    if update_match:
        raw_id = update_match.group(1)
        if not raw_id.isdigit() or int(raw_id) <= 0:
            raise ParseError(
                f"Invalid product ID '{raw_id}'. Expected a numeric Shopify product ID.\n\n"
                f"{USAGE_HELP}"
            )
        parts = [part.strip() for part in raw.split("|", 3)]
        if len(parts) != 4:
            raise ParseError(
                "Invalid update format. Expected: update <product_id> | Name | Price | Description"
            )
        _, title, raw_price, description = parts
        product_id: int | None = int(raw_id)
        action: Literal["create", "update"] = "update"
    else:
        parts = [part.strip() for part in raw.split("|", 2)]
        if len(parts) != 3:
            raise ParseError(f"Invalid format. Expected 3 fields separated by '|'.\n\n{USAGE_HELP}")
        title, raw_price, description = parts
        product_id = None
        action = "create"

    if not title:
        raise ParseError("Product name cannot be empty.")
    if not description:
        raise ParseError("Product description cannot be empty.")

    price = _parse_price(raw_price)
    return ProductCommand(
        action=action,
        title=title,
        price=price,
        description=description,
        product_id=product_id,
    )
