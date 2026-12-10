"""Per-user_id bearer token + X-Device-Id authentication store (0600)."""

from __future__ import annotations

import fcntl
import hmac
import json
import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wearable_bridge.config import TOKENS_FILE


@dataclass(frozen=True)
class AuthenticatedDevice:
    user_id: str
    device_id: str


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _atomic_write_0600(path: Path, payload: dict[str, Any]) -> None:
    _ensure_private_dir(path.parent)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)
    os.chmod(path, 0o600)


class TokenStore:
    """Stores per-user_id bearer tokens bound to allowed device_ids in a 0600 JSON file.

    Schema:
    {
      "tokens": {
        "<token>": {
          "user_id": "default",
          "device_id": "pixel-watch-1"
        }
      }
    }
    """

    def __init__(self, path: Path = TOKENS_FILE) -> None:
        self.path = Path(path)

    def _lock_path(self) -> Path:
        return self.path.with_suffix(f"{self.path.suffix}.lock")

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"tokens": {}}
        mode = stat.S_IMODE(self.path.stat().st_mode)
        if mode & 0o077:
            os.chmod(self.path, 0o600)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("tokens"), dict):
            return {"tokens": {}}
        return data

    def ensure_device_token(self, user_id: str, device_id: str) -> str:
        """Return existing token for (user_id, device_id) or generate a new 0600-stored token."""
        uid = user_id.strip()
        did = device_id.strip()
        if not uid or not did:
            raise ValueError("user_id and device_id must be non-empty")

        _ensure_private_dir(self.path.parent)
        lock_fd = os.open(self._lock_path(), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            data = self._read_unlocked()
            tokens: dict[str, dict[str, str]] = data["tokens"]
            for tok, meta in tokens.items():
                if meta.get("user_id") == uid and meta.get("device_id") == did:
                    if not self.path.exists():
                        _atomic_write_0600(self.path, data)
                    return tok
            new_tok = secrets.token_urlsafe(32)
            tokens[new_tok] = {"user_id": uid, "device_id": did}
            _atomic_write_0600(self.path, data)
            return new_tok
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def authenticate(
        self,
        authorization_header: str | None,
        device_id_header: str | None,
    ) -> AuthenticatedDevice | None:
        """Validate Authorization: Bearer <token> and X-Device-Id using constant-time comparison."""
        if not authorization_header or not device_id_header:
            return None
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        presented_token = parts[1].strip()
        presented_device = device_id_header.strip()
        if not presented_token or not presented_device:
            return None

        data = self._read_unlocked()
        tokens: dict[str, dict[str, str]] = data.get("tokens", {})
        matched_meta: dict[str, str] | None = None
        for stored_token, meta in tokens.items():
            if hmac.compare_digest(presented_token, stored_token):
                matched_meta = meta
        if matched_meta is None:
            return None

        expected_device = str(matched_meta.get("device_id", "")).strip()
        expected_user = str(matched_meta.get("user_id", "")).strip()
        if not expected_user or not expected_device:
            return None
        if not hmac.compare_digest(presented_device, expected_device):
            return None
        return AuthenticatedDevice(user_id=expected_user, device_id=expected_device)


def load_token_store(path: Path = TOKENS_FILE) -> TokenStore:
    return TokenStore(path=path)
