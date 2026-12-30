"""Private, origin-read Vercel Blob storage and shared demo quota.

The Python SDK does not yet expose conditional writes together with Blob TTL.
These small methods mirror @vercel/blob v3's get(useCache=False) and put(ifMatch).
"""

from __future__ import annotations

import json
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Protocol

import httpx
from fastapi import HTTPException


class StorageConflict(Exception):
    """A concurrent request won the conditional write."""


def unavailable() -> HTTPException:
    return HTTPException(503, "Private demo storage is unavailable. Please retry later.")


@dataclass(frozen=True)
class Object:
    data: bytes
    etag: str


class Objects(Protocol):
    def read(self, key: str) -> Object | None: ...
    def put(self, key: str, data: bytes, previous: str | None) -> None: ...


class PrivateBlob:
    def __init__(self, token: str) -> None:
        parts = token.split("_")
        if len(parts) < 5 or not re.fullmatch(r"[a-zA-Z0-9]+", parts[3]):
            raise unavailable()
        self._origin = f"https://{parts[3]}.private.blob.vercel-storage.com/"
        self._headers = {"Authorization": f"Bearer {token}", "x-api-version": "13"}

    def read(self, key: str) -> Object | None:
        try:
            r = httpx.get(
                self._origin + key,
                params={"cache": "0"},
                headers={**self._headers, "Accept-Encoding": "identity"},
                timeout=20,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise unavailable() from None
        if r.status_code == 404:
            return None
        # Compression at the edge weakens the ETag (W/) and breaks safe CAS.
        if r.status_code != 200 or not r.headers.get("etag") or r.headers["etag"].startswith("W/"):
            raise unavailable()
        return Object(r.content, r.headers["etag"])

    def put(self, key: str, data: bytes, previous: str | None) -> None:
        headers = {
            **self._headers,
            "x-vercel-blob-access": "private",
            "x-add-random-suffix": "0",
            "x-ttl-days": "1",
            "x-allow-overwrite": "1" if previous else "0",
            "x-content-type": "application/octet-stream",
        }
        if previous:
            headers["x-if-match"] = previous
        try:
            r = httpx.put(
                "https://vercel.com/api/blob/",
                params={"pathname": key},
                headers=headers,
                content=data,
                timeout=30,
                follow_redirects=False,
            )
        except httpx.HTTPError:
            raise unavailable() from None
        # Blob returns 400 when a no-overwrite create races (412 for stale ETags).
        if r.status_code in {409, 412} or (r.status_code == 400 and previous is None):
            raise StorageConflict()
        if r.status_code != 200:
            raise unavailable()
        try:
            receipt = r.json()
            if not isinstance(receipt, dict) or not receipt.get("expiresAt"):
                raise unavailable()
        except ValueError:
            raise unavailable() from None


QuotaReason = Literal["daily_chat", "daily_upload", "daily_model", "visitor_window"]


class QuotaExceeded(HTTPException):
    """A known demo admission limit, distinct from an upstream provider failure."""

    def __init__(self, reason: QuotaReason, retry_after: int, action: str) -> None:
        self.reason = reason
        minutes = max(1, (retry_after + 59) // 60)
        if reason == "visitor_window":
            detail = (
                f"Too many {action} requests from this browser or network. "
                f"Please wait about {minutes} minute(s) and retry."
            )
        else:
            label = {
                "daily_chat": "chat",
                "daily_upload": "upload",
                "daily_model": "AI model-call",
            }[reason]
            detail = (
                f"The public demo has reached its shared daily {label} allowance. "
                "It resets at 00:00 UTC (05:30 IST)."
            )
        super().__init__(
            429,
            detail,
            headers={
                "Retry-After": str(max(1, retry_after)),
                "X-RAG-Quota-Reason": reason,
            },
        )


class ModelBudgetExhausted(QuotaExceeded):
    """The separate app attempt budget is exhausted, not a provider failure."""

    def __init__(self, retry_after: int) -> None:
        super().__init__("daily_model", retry_after, "model")


class LimitDecision(NamedTuple):
    allowed: bool
    retry_after: int = 0
    reason: QuotaReason | None = None

    def require_allowed(self, action: str) -> None:
        if not self.allowed:
            assert self.reason is not None
            if self.reason == "daily_model":
                raise ModelBudgetExhausted(self.retry_after)
            raise QuotaExceeded(self.reason, self.retry_after, action)


def _read_counter(record: Object | None) -> dict[str, Any]:
    if record is None:
        return {"total": 0, "bucket": None, "counts": {}}
    try:
        value = json.loads(record.data)
        if (
            not isinstance(value, dict)
            or type(value.get("total")) is not int
            or value["total"] < 0
            or type(value.get("bucket")) is not int
            or value["bucket"] < 0
            or not isinstance(value.get("counts"), dict)
            or any(
                type(count) is not int or count < 0 or count > value["total"]
                for count in value["counts"].values()
            )
        ):
            raise unavailable()
        return value
    except (TypeError, ValueError):
        raise unavailable() from None


@dataclass(frozen=True)
class Budget:
    objects: Objects
    chats_per_day: int
    uploads_per_day: int
    attempts_per_day: int

    def check_attempts_available(self, *, now: float | None = None) -> LimitDecision:
        """Avoid consuming a chat admission when today's actual model allowance is gone."""
        now_s = int(time.time() if now is None else now)
        record = self.objects.read(f"rag-v1/quota/attempt/{now_s // 86400}")
        if _read_counter(record)["total"] >= self.attempts_per_day:
            return LimitDecision(False, 86400 - now_s % 86400, "daily_model")
        return LimitDecision(True)

    def consume(
        self,
        action: str,
        *,
        ip: str = "",
        workspace: str = "",
        limit: int = 1,
        window: int = 900,
        now: float | None = None,
    ) -> LimitDecision:
        """CAS one small daily object per kind; all instances share its allowance."""
        now_s = int(time.time() if now is None else now)
        key = f"rag-v1/quota/{action}/{now_s // 86400}"
        daily = {
            "chat": self.chats_per_day,
            "upload": self.uploads_per_day,
            "attempt": self.attempts_per_day,
        }[action]
        for _ in range(5):
            old = self.objects.read(key)
            counter = _read_counter(old)
            total = counter["total"]
            if total >= daily:
                reason = {"chat": "daily_chat", "upload": "daily_upload", "attempt": "daily_model"}[
                    action
                ]
                return LimitDecision(False, 86400 - now_s % 86400, reason)
            bucket = now_s // window
            counts = counter.get("counts", {}) if counter.get("bucket") == bucket else {}
            keys = [f"ip:{ip}", f"ws:{workspace}"] if action != "attempt" else []
            if any(counts.get(k, 0) >= limit for k in keys):
                return LimitDecision(False, window - now_s % window, "visitor_window")
            for k in keys:
                counts[k] = counts.get(k, 0) + 1
            raw = json.dumps({"total": total + 1, "bucket": bucket, "counts": counts}).encode()
            try:
                self.objects.put(key, raw, old.etag if old else None)
                return LimitDecision(True)
            except StorageConflict:
                continue
        raise unavailable()


current_budget: ContextVar[Budget | None] = ContextVar("hosted_model_budget", default=None)


def reserve_model_attempt() -> None:
    budget = current_budget.get()
    if budget is not None:
        budget.consume("attempt").require_allowed("model")
