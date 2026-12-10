"""Disk-backed held.json store for worker/call results across restarts."""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any

from wearable_bridge.config import HELD_FILE


class HeldResultStore:
    """Thread/process-safe atomic JSON store for undelivered worker or call results."""

    def __init__(self, path: Path = HELD_FILE) -> None:
        self.path = Path(path)

    def _lock_path(self) -> Path:
        return self.path.with_suffix(f"{self.path.suffix}.lock")

    def _ensure_dir(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)

    def _read_unlocked(self) -> dict[str, list[dict[str, Any]]]:
        if not self.path.exists():
            return {"items": []}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
            raise ValueError(f"Corrupt held store schema in {self.path}")
        return {"items": [item for item in raw["items"] if isinstance(item, dict)]}

    def _write_unlocked(self, payload: dict[str, list[dict[str, Any]]]) -> None:
        self._ensure_dir()
        tmp = self.path.with_suffix(f"{self.path.suffix}.tmp.{os.getpid()}")
        data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    def add(
        self,
        *,
        item_id: str,
        user_id: str,
        announce: str,
        summary: str,
        is_error: bool = False,
        kind: str = "worker",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a held result atomically (deduplicated by item_id)."""
        self._ensure_dir()
        entry: dict[str, Any] = {
            "id": item_id,
            "user_id": user_id,
            "kind": kind,
            "announce": announce,
            "summary": summary,
            "is_error": bool(is_error),
            "created_at": time.time(),
        }
        if extra:
            entry["extra"] = dict(extra)

        lock_fd = os.open(self._lock_path(), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            data = self._read_unlocked()
            items = [item for item in data["items"] if item.get("id") != item_id]
            items.append(entry)
            data["items"] = items
            self._write_unlocked(data)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        return entry

    def list_for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Read held items for user_id without removing them."""
        if not self.path.exists():
            return []
        self._ensure_dir()
        lock_fd = os.open(self._lock_path(), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_SH)
            data = self._read_unlocked()
            return [item for item in data["items"] if item.get("user_id") == user_id]
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def pop_for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Atomically drain and return all held items for user_id."""
        if not self.path.exists():
            return []
        self._ensure_dir()
        lock_fd = os.open(self._lock_path(), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            data = self._read_unlocked()
            matched = [item for item in data["items"] if item.get("user_id") == user_id]
            if matched:
                data["items"] = [
                    item for item in data["items"] if item.get("user_id") != user_id
                ]
                self._write_unlocked(data)
            return matched
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
