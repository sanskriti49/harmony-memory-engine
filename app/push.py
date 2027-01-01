"""Web Push: an encrypted message to one browser, through the service its maker runs (RFC 8030, 8291 and 8292).

The browser's maker passes the message on but can't read it. Only known push services are contacted, because the
address comes from the page and this server must not be talked into calling anywhere else.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

log = logging.getLogger("harmony.push")

_SERVICES = re.compile(r"fcm\.googleapis\.com|jmt17\.google\.com|(?:[a-z0-9-]+\.)*push\.services\.mozilla\.com|"
                       r"(?:[a-z0-9-]+\.)*push\.apple\.com|(?:[a-z0-9-]+\.)*notify\.windows\.com")
KEEP_S = 12 * 3600  # how long the push service holds a message for a device that is switched off


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def known_service(endpoint: str) -> bool:
    try:
        url = urlsplit(endpoint)
        return url.scheme == "https" and url.port in (None, 443) and url.username is None and bool(_SERVICES.fullmatch(url.hostname or ""))
    except ValueError:
        return False


def _point(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def valid_keys(p256dh: str, auth: str) -> bool:
    try:
        ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), unb64(p256dh))
        return len(unb64(p256dh)) == 65 and len(unb64(auth)) == 16
    except ValueError:
        return False


def new_key() -> str:
    return ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


def encrypt(message: bytes, p256dh: bytes, auth: bytes, *, ours: Optional[ec.EllipticCurvePrivateKey] = None, salt: bytes = b"") -> bytes:
    """RFC 8291. A new key and salt are used for every message, and are only passed in to check the published example."""
    ours, salt = ours or ec.generate_private_key(ec.SECP256R1()), salt or os.urandom(16)
    public = _point(ours.public_key())

    def derive(secret: bytes, length: int, salt: bytes, info: bytes) -> bytes:
        return HKDF(hashes.SHA256(), length, salt, info).derive(secret)

    shared = ours.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), p256dh))
    secret = derive(shared, 32, auth, b"WebPush: info\0" + p256dh + public)
    sealed = AESGCM(derive(secret, 16, salt, b"Content-Encoding: aes128gcm\0")).encrypt(
        derive(secret, 12, salt, b"Content-Encoding: nonce\0"), message + b"\x02", None)
    return salt + (4096).to_bytes(4, "big") + bytes([len(public)]) + public + sealed


class Pusher:
    def __init__(self, private_key: str, transport: Optional[httpx.BaseTransport] = None) -> None:
        self._key = serialization.load_pem_private_key(private_key.encode(), None)
        self.public_key = _b64(_point(self._key.public_key()))
        self._client = httpx.Client(timeout=10, follow_redirects=False, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _signed(self, endpoint: str, site: str) -> str:
        """Shows the push service that this is the server the person agreed to hear from."""
        url = urlsplit(endpoint)
        claims = {"aud": f"{url.scheme}://{url.netloc}", "exp": int(time.time()) + 12 * 3600, "sub": f"https://{site or 'localhost'}"}
        said = ".".join(_b64(json.dumps(part, separators=(",", ":")).encode()) for part in ({"typ": "JWT", "alg": "ES256"}, claims))
        r, s = decode_dss_signature(self._key.sign(said.encode(), ec.ECDSA(hashes.SHA256())))
        return f"vapid t={said}.{_b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}, k={self.public_key}"

    def send(self, device: dict[str, Any], message: dict[str, Any]) -> str:
        """"ok", "gone" (the browser stopped listening), "later" (worth trying again) or "refused"."""
        if not known_service(device["endpoint"]):
            return "gone"
        try:
            answer = self._client.post(
                device["endpoint"], content=encrypt(json.dumps(message, ensure_ascii=False).encode(), unb64(device["p256dh"]), unb64(device["auth"])),
                headers={"Authorization": self._signed(device["endpoint"], device["site"]), "Content-Encoding": "aes128gcm",
                         "Content-Type": "application/octet-stream", "TTL": str(KEEP_S), "Urgency": "high"})
        except httpx.HTTPError as exc:
            log.warning("a push service couldn't be reached (%s)", type(exc).__name__)
            return "later"
        if answer.is_success:
            return "ok"
        if answer.status_code in (404, 410):
            return "gone"
        log.warning("a push service answered %s", answer.status_code)
        return "later" if answer.status_code == 429 or answer.status_code >= 500 else "refused"
