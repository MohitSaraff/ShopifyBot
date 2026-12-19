"""Meta WhatsApp Cloud API client."""

import hashlib
import hmac
import mimetypes
from dataclasses import dataclass
from typing import Any

import httpx


class WhatsAppError(RuntimeError):
    """Raised when a WhatsApp Cloud API request fails."""


@dataclass(frozen=True)
class MediaFile:
    """Downloaded WhatsApp media payload."""

    content: bytes
    mime_type: str
    filename: str


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str | None,
    app_secret: str,
) -> bool:
    """Validate Meta's X-Hub-Signature-256 header using HMAC-SHA256 (fail-closed)."""
    if not app_secret or not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    provided = signature_header.split("=", 1)[1]
    return hmac.compare_digest(expected, provided)


class WhatsAppClient:
    """Async client for Meta WhatsApp Cloud API media download and messaging."""

    def __init__(
        self,
        *,
        access_token: str,
        phone_number_id: str,
        api_version: str = "v21.0",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.access_token = access_token
        self.phone_number_id = phone_number_id
        self.api_version = api_version
        self._base_url = f"https://graph.facebook.com/{api_version}"
        self._http_client = http_client

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token}"}

    async def download_media(self, media_id: str) -> MediaFile:
        """Fetch media metadata from Graph API and download the binary file."""
        if self._http_client is not None:
            return await self._download_media_with_client(self._http_client, media_id)
        async with httpx.AsyncClient(timeout=30.0) as client:
            return await self._download_media_with_client(client, media_id)

    async def _download_media_with_client(
        self, client: httpx.AsyncClient, media_id: str
    ) -> MediaFile:
        meta_url = f"{self._base_url}/{media_id}"
        meta_resp = await client.get(meta_url, headers=self._auth_headers)
        if meta_resp.is_error:
            raise WhatsAppError(
                f"Failed to fetch media metadata ({meta_resp.status_code}): {meta_resp.text}"
            )
        meta = meta_resp.json()
        download_url = meta.get("url")
        if not download_url:
            raise WhatsAppError(f"Media metadata response missing 'url': {meta}")

        file_resp = await client.get(download_url, headers=self._auth_headers)
        if file_resp.is_error:
            raise WhatsAppError(
                f"Failed to download media binary ({file_resp.status_code}): {file_resp.text}"
            )

        raw_mime = meta.get("mime_type") or file_resp.headers.get("content-type", "image/jpeg")
        mime_type = str(raw_mime).split(";", 1)[0].strip() or "image/jpeg"
        ext = mimetypes.guess_extension(mime_type) or (
            ".ogg" if mime_type.startswith("audio/") else ".jpg"
        )
        if ext == ".jpe":
            ext = ".jpg"
        return MediaFile(
            content=file_resp.content,
            mime_type=mime_type,
            filename=f"whatsapp-{media_id}{ext}",
        )

    async def send_text_message(self, to: str, body: str) -> dict[str, Any]:
        """Send a plain-text WhatsApp reply message."""
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": body},
        }
        return await self._post_message(payload)

    async def send_interactive_buttons(
        self,
        to: str,
        body: str,
        buttons: list[tuple[str, str]],
    ) -> dict[str, Any]:
        """Send a WhatsApp interactive reply-button message (up to 3 buttons)."""
        if not buttons or len(buttons) > 3:
            raise ValueError("WhatsApp interactive messages support 1 to 3 buttons")
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": body[:1024]},
                "action": {
                    "buttons": [
                        {
                            "type": "reply",
                            "reply": {
                                "id": btn_id[:256],
                                "title": btn_title[:20],
                            },
                        }
                        for btn_id, btn_title in buttons
                    ]
                },
            },
        }
        return await self._post_message(payload)

    async def _post_message(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}/{self.phone_number_id}/messages"
        headers = {**self._auth_headers, "Content-Type": "application/json"}

        if self._http_client is not None:
            resp = await self._http_client.post(url, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=payload, headers=headers)

        if resp.is_error:
            raise WhatsAppError(
                f"Failed to send WhatsApp message ({resp.status_code}): {resp.text}"
            )
        return resp.json()
