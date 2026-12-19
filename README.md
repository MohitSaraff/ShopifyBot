# ShopifyBot

WhatsApp-to-Shopify webhook server that lets one or multiple Shopify merchants create and update products by sending a WhatsApp message with a product photo and structured caption.

## How It Works

1. Merchant sends a WhatsApp message with an image and caption:
   ```text
   Blue Linen Shirt | 49.99 | Breathable 100% linen summer shirt
   ```
2. Meta WhatsApp Cloud API delivers a `POST /webhook` event to this FastAPI server.
3. The server parses the caption, downloads the image from Meta's Graph API media endpoint, and uploads it as a base64 attachment to Shopify's Admin REST API (`POST /admin/api/2024-10/products.json`).
4. The server replies on WhatsApp with the new product's ID, storefront URL, and Shopify Admin URL.

### Updating an Existing Product

Send an image (or plain text if keeping existing images) with:

```text
update <product_id> | Blue Linen Shirt | 39.99 | Now on summer sale
```

This calls `PUT /admin/api/2024-10/products/<product_id>.json` and replies with the updated product URLs.

---

## Architecture

- **Backend**: Python 3.10+, FastAPI, Uvicorn, `httpx`, `pydantic-settings`
- **`src/shopify_bot/app.py`**: `GET /health`, `GET /webhook` (Meta verification), `POST /webhook` (signature check + background message processing)
- **`src/shopify_bot/parser.py`**: Structured caption parser (`Name | Price | Description` and `update <id> | ...`)
- **`src/shopify_bot/whatsapp.py`**: Meta WhatsApp Cloud API client (media metadata + binary download, text replies, `X-Hub-Signature-256` verification)
- **`src/shopify_bot/shopify.py`**: Shopify Admin REST API client (`create_product`, `update_product`, base64 image attachment encoding)
- **`src/shopify_bot/config.py`**: Environment-variable configuration

---

## Setup Guide

### 1. Shopify App Credentials

ShopifyBot supports both **Shopify Dev Dashboard apps** (recommended) and legacy Admin custom apps:

- **Option A — Shopify Dev Dashboard (`dev.shopify.com`)**:
  1. Create an app in the Shopify Dev Dashboard, add `write_products` and `read_products` scopes in **Versions**, release, and install it on your store.
  2. In **Settings → Credentials**, copy **Client ID** (`SHOPIFY_CLIENT_ID`) and **Client secret** (`SHOPIFY_CLIENT_SECRET`, starts with `shpss_`).
  3. ShopifyBot automatically exchanges them via the `client_credentials` OAuth grant and refreshes the 24-hour Admin API token before expiry.
- **Option B — Legacy Admin custom app**:
  1. In Shopify Admin, go to **Settings → Apps and sales channels → Develop apps**, enable `write_products` / `read_products`, install the app, and copy the static **Admin API access token** (`SHOPIFY_ACCESS_TOKEN`, starts with `shpat_`).
- In either case, set `SHOPIFY_STORE_DOMAIN` to your store domain (e.g. `your-store.myshopify.com`).

### 2. Meta WhatsApp Cloud API App

1. Go to [Meta for Developers](https://developers.facebook.com/) → **My Apps → Create App** → choose **Business** type.
2. Add the **WhatsApp** product to the app.
3. Under **WhatsApp → API Setup**:
   - Copy the **Phone number ID** (`WHATSAPP_PHONE_NUMBER_ID`).
   - Generate a **Temporary access token** for testing, or create a permanent **System User** token in Meta Business Settings with `whatsapp_business_messaging` and `whatsapp_business_management` permissions (`WHATSAPP_ACCESS_TOKEN`).
   - Add your personal WhatsApp number to the **To** test recipient list (required while in test mode).
4. Copy **App Settings → Basic → App Secret** into `WHATSAPP_APP_SECRET` (required to validate `X-Hub-Signature-256` on `POST /webhook`).

### 3. Configure Environment & Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Edit .env with your WhatsApp and Shopify credentials

shopify-bot
# Or: uvicorn shopify_bot.app:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Expose Local Server & Verify Webhook

Meta requires a public HTTPS URL for webhooks. For local development, start a tunnel (e.g. [ngrok](https://ngrok.com/) or Cloudflare Tunnel):

```bash
ngrok http 8000
```

Then in the Meta App Dashboard under **WhatsApp → Configuration → Webhook**:

1. Click **Edit**.
2. Set **Callback URL** to `https://<your-tunnel-domain>/webhook`.
3. Set **Verify token** to the exact `WHATSAPP_VERIFY_TOKEN` value from your `.env`.
4. Click **Verify and save** (Meta sends `GET /webhook?hub.mode=subscribe&hub.verify_token=...&hub.challenge=...`).
5. Under **Webhook fields**, subscribe to **`messages`** (and ensure your WhatsApp Business Account is subscribed to your app via `POST https://graph.facebook.com/v21.0/<WABA_ID>/subscribed_apps` if messages aren't arriving).

### 5. Deploy Free (Render or Docker)

- **Render (Free tier via Blueprint):**
  1. Push this repo to GitHub and open [Render](https://dashboard.render.com/) → **New → Blueprint**, then select `MohitSaraff/ShopifyBot`.
  2. Render reads `render.yaml` automatically — fill in the prompted environment variables (`WHATSAPP_*` and `SHOPIFY_*`). Use a permanent Meta **System User** token for `WHATSAPP_ACCESS_TOKEN` so it doesn't expire after 24 hours.
  3. Once live, set Meta's Webhook Callback URL to `https://<your-render-service>.onrender.com/webhook`.
  4. *(Optional)* Render's free tier spins down after 15 minutes of inactivity; add a free ping monitor (e.g. UptimeRobot or cron-job.org) to `GET https://<your-render-service>.onrender.com/health` every 14 minutes to avoid cold-start delays on incoming WhatsApp webhooks.
- **Docker:**
  ```bash
  docker build -t shopify-bot .
  docker run --env-file .env -p 8000:8000 shopify-bot
  ```

---

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `WHATSAPP_VERIFY_TOKEN` | Yes | — | Shared secret used by Meta during `GET /webhook` verification |
| `WHATSAPP_ACCESS_TOKEN` | Yes | — | Meta Graph API Bearer token for media downloads and replies |
| `WHATSAPP_PHONE_NUMBER_ID` | Yes | — | WhatsApp Business phone number ID |
| `WHATSAPP_APP_SECRET` | Yes | — | Meta App Secret used to validate `X-Hub-Signature-256` on `POST /webhook` |
| `WHATSAPP_ALLOWED_SENDERS` | Single-merchant | `""` | Comma-separated merchant WhatsApp phone numbers (digits, e.g. `15551234567`) authorized for the default store |
| `WHATSAPP_API_VERSION` | No | `v21.0` | Meta Graph API version |
| `SHOPIFY_STORE_DOMAIN` | Single-merchant | `""` | Default Shopify store domain (e.g. `your-store.myshopify.com`) |
| `SHOPIFY_CLIENT_ID` | Option A | `""` | Shopify Dev Dashboard app Client ID (used with `SHOPIFY_CLIENT_SECRET`) |
| `SHOPIFY_CLIENT_SECRET` | Option A | `""` | Shopify Dev Dashboard app Client secret (`shpss_...`) for `client_credentials` auth |
| `SHOPIFY_ACCESS_TOKEN` | Option B | `""` | Legacy Shopify Admin custom app static token (`shpat_...`) |
| `SHOPIFY_API_VERSION` | No | `2024-10` | Shopify Admin REST API version |
| `MERCHANTS_JSON` | Multi-merchant | `""` | JSON object mapping WhatsApp phone numbers to `{store_domain, access_token \| client_id + client_secret, api_version?}` (overrides default store per sender) |
| `MAX_CONCURRENT_UPLOADS` | No | `3` | Maximum concurrent image download + Shopify upload tasks |
| `DEDUP_TTL_SECONDS` | No | `3600` | TTL (seconds) for ignoring retried duplicate WhatsApp `message.id` webhooks |
| `DEDUP_MAX_ENTRIES` | No | `10000` | Maximum cached message IDs in the webhook deduplicator |
| `MEDIA_BATCH_WINDOW_SECONDS` | No | `120` | Window (seconds) to buffer captionless photos for multi-photo product uploads |
| `AI_GATEWAY_API_KEY` | Optional (Phase 1) | `""` | Vercel AI Gateway key (auto-defaults to `https://ai-gateway.vercel.sh/v1` and `openai/gpt-4o-mini`) |
| `OPENAI_API_KEY` | Optional (Phase 1) | `""` | Direct OpenAI API key (or OpenAI-compatible key) for natural-language commands |
| `OPENAI_MODEL` | No | `openai/gpt-4o-mini` / `gpt-4o-mini` | Model override for structured command extraction |
| `OPENAI_BASE_URL` | No | Gateway or OpenAI URL | OpenAI-compatible API base URL override (must use `https://` for remote hosts) |
| `OPENAI_TRANSCRIPTION_API_KEY` | No | `OPENAI_API_KEY` | Dedicated API key for `/audio/transcriptions` (needed when using Vercel AI Gateway for chat) |
| `OPENAI_TRANSCRIPTION_BASE_URL` | No | `OPENAI_BASE_URL` | Dedicated OpenAI-compatible base URL for voice notes (e.g. `https://api.openai.com/v1` or Groq) |
| `OPENAI_TRANSCRIPTION_MODEL` | No | `whisper-1` | Audio transcription model used for incoming WhatsApp voice notes |
| `SHOPIFY_AUTO_PUBLISH_ONLINE_STORE` | No | `false` | When `true`, also publishes `active` products to the Online Store channel (`read_publications,write_publications`) |
| `DATABASE_URL` | Optional (Self-serve OAuth) | `""` | SQLite (`sqlite:///./shopify_bot.db`) or PostgreSQL (`postgresql://...`) URL for persistent OAuth stores |
| `APP_BASE_URL` | Optional (Self-serve OAuth) | `""` | Public HTTPS URL of your server (e.g. `https://shopify-bot-dfpm.onrender.com`) for Shopify OAuth callbacks |
| `SHOPIFY_OAUTH_CLIENT_ID` | Optional (Self-serve OAuth) | `""` | Shopify Partner / Public OAuth app Client ID |
| `SHOPIFY_OAUTH_CLIENT_SECRET` | Optional (Self-serve OAuth) | `""` | Shopify Partner / Public OAuth app Client Secret |
| `SHOPIFY_OAUTH_SCOPES` | No | Full catalog/inventory/shipping scopes | Comma-separated scopes requested during OAuth install |
| `WHATSAPP_BOT_NUMBER` | No | `""` | Bot WhatsApp number (digits only) for 1-tap `wa.me` pairing button after OAuth |
| `TOKEN_ENCRYPTION_KEY` | Recommended (OAuth) | `""` | Valid Fernet key (`Fernet.generate_key()`) to encrypt stored OAuth access tokens at rest |
| `SHOPIFY_WEBHOOK_SECRET` | Optional (Alerts) | `SHOPIFY_OAUTH_CLIENT_SECRET` | Secret used to verify `X-Shopify-Hmac-Sha256` on `/webhooks/shopify/*` alert endpoints |
| `LOW_STOCK_THRESHOLD` | No | `5` | Send a WhatsApp low-stock alert when inventory drops to or below this level (`0` disables) |
| `FREE_PLAN_MONTHLY_LIMIT` | No | `0` | Monthly mutating action cap for `free` plan stores (`0` = unlimited; `pro` stores are unlimited) |
| `HOST` | No | `0.0.0.0` | Server bind address |
| `PORT` | No | `8000` | Server bind port |

### Natural-Language Inventory & Catalog Commands (`OPENAI_API_KEY`)

When `OPENAI_API_KEY` is configured, sellers can message naturally in addition to the quick `Name | Price | Description` format:

- **Multi-photo rich create:** Send 1+ captionless photos, then a photo or message like:
  `Purple Cotton Kurta, ₹2,999 (MRP 3,999), sizes S/M/L 10 each, Men's Ethnic, 400g, India Only shipping`
- **Update by name:** `Update Purple Kurta price to 2499`
- **Stock management:** `Set Purple Kurta M stock to 15`, `Add 10 stock to Blue Linen Shirt`, `Sold 2 Purple Kurta L offline`, `Stock of Purple Kurta?`
- **Status control:** `Draft Purple Kurta`, `Archive Blue Shirt`, `Publish Purple Kurta`

**Recommended Shopify app scopes for full inventory & shipping support:**
`write_products, read_products, write_inventory, read_locations, read_shipping, write_shipping`

### Multi-Merchant Setup (`MERCHANTS_JSON`)

To serve multiple clients from a single ShopifyBot deployment and WhatsApp number, set `MERCHANTS_JSON` to map each client's WhatsApp number (digits) to their Shopify store credentials:

```json
{
  "917001776853": {
    "store_domain": "store-a.myshopify.com",
    "client_id": "client-id-a",
    "client_secret": "shpss_secret_a"
  },
  "919876543210": {
    "store_domain": "store-b.myshopify.com",
    "access_token": "shpat_token_b"
  }
}
```

When `MERCHANTS_JSON` is set alongside single-merchant env vars, entries in `MERCHANTS_JSON` override the default store for matching senders.

---

## Development & Tests

```bash
# Run test suite
.venv/bin/pytest

# Lint & format check
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```
