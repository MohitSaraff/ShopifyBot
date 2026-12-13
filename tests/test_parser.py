"""Tests for WhatsApp caption parsing."""

import pytest

from shopify_bot.parser import ParseError, ProductCommand, parse_product_caption


def test_parse_create_basic() -> None:
    cmd = parse_product_caption("Blue Linen Shirt | 49.99 | Breathable summer shirt")
    assert cmd == ProductCommand(
        action="create",
        title="Blue Linen Shirt",
        price="49.99",
        description="Breathable summer shirt",
        product_id=None,
    )


def test_parse_create_currency_symbol_and_pipe_in_description() -> None:
    cmd = parse_product_caption("Leather Tote | $1,250.5 | Handcrafted | 100% full-grain leather")
    assert cmd.action == "create"
    assert cmd.title == "Leather Tote"
    assert cmd.price == "1250.50"
    assert cmd.description == "Handcrafted | 100% full-grain leather"


@pytest.mark.parametrize(
    ("raw_price", "expected"),
    [
        ("€49,99", "49.99"),
        ("49,5", "49.50"),
        ("€1.250,99", "1250.99"),
        ("1,250", "1250.00"),
        ("$1,250.50", "1250.50"),
        ("₹1,25,000", "125000.00"),
        ("INR 12,34,567.50", "1234567.50"),
    ],
)
def test_parse_price_formats(raw_price: str, expected: str) -> None:
    cmd = parse_product_caption(f"Shirt | {raw_price} | Cotton shirt")
    assert cmd.price == expected


def test_parse_update_command() -> None:
    cmd = parse_product_caption("update 8234567890 | Blue Linen Shirt | 39.00 | On sale now")
    assert cmd == ProductCommand(
        action="update",
        product_id=8234567890,
        title="Blue Linen Shirt",
        price="39.00",
        description="On sale now",
    )


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "",
        "   ",
        "Only a title",
        "Title | 10.00",
        " | 10.00 | Description",
        "Title | 10.00 |   ",
        "Title | not-a-price | Description",
        "Title | -5.00 | Description",
        "update abc | Title | 10.00 | Description",
        "update 123 | Title | 10.00",
    ],
)
def test_parse_invalid_inputs_raise_parse_error(bad_input: str | None) -> None:
    with pytest.raises(ParseError):
        parse_product_caption(bad_input)
