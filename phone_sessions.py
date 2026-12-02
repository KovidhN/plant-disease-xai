"""Short-lived in-memory sessions for pairing one phone with the app host."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import secrets
import string
import threading
import time
from typing import Callable, Mapping


class PhoneSessionError(ValueError):
    """Raised when a pairing code is invalid, expired, or already in use."""


@dataclass(frozen=True)
class PhoneSessionResult:
    report_id: str
    diagnosis: str
    confidence: str
    severity: str
    routing: str
    report_pdf: bytes


@dataclass(frozen=True)
class PhoneSessionSnapshot:
    expires_in_seconds: int
    phone_connected: bool
    result: PhoneSessionResult | None


@dataclass
class _PhoneSession:
    expires_at: float
    client_id: str | None = None
    result: PhoneSessionResult | None = None


class PhoneSessionStore:
    """Thread-safe, process-local pairing state with a fixed session lifetime."""

    def __init__(
        self,
        ttl_seconds: int = 900,
        max_sessions: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be positive.")
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive.")
        self._ttl_seconds = ttl_seconds
        self._max_sessions = max_sessions
        self._clock = clock
        self._sessions: dict[str, _PhoneSession] = {}
        self._lock = threading.Lock()

    def create(self) -> str:
        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            if len(self._sessions) >= self._max_sessions:
                raise PhoneSessionError(
                    "Too many active phone sessions. Close one and try again."
                )
            for _ in range(100):
                code = "".join(
                    secrets.choice(string.ascii_uppercase) for _ in range(6)
                )
                if code not in self._sessions:
                    self._sessions[code] = _PhoneSession(
                        expires_at=now + self._ttl_seconds
                    )
                    return code
        raise PhoneSessionError("Could not create a unique session code.")

    def join(self, code: str, client_id: str) -> None:
        normalized_code = self._normalize_code(code)
        if not client_id:
            raise ValueError("client_id is required.")
        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            session = self._sessions.get(normalized_code)
            if session is None:
                raise PhoneSessionError("That code is invalid or has expired.")
            if session.client_id not in (None, client_id):
                raise PhoneSessionError(
                    "This code is already connected to another phone."
                )
            session.client_id = client_id

    def get(self, code: str) -> PhoneSessionSnapshot:
        normalized_code = self._normalize_code(code)
        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            session = self._sessions.get(normalized_code)
            if session is None:
                raise PhoneSessionError("That code is invalid or has expired.")
            return PhoneSessionSnapshot(
                expires_in_seconds=max(0, int(session.expires_at - now)),
                phone_connected=session.client_id is not None,
                result=session.result,
            )

    def publish_result(
        self,
        code: str,
        client_id: str,
        summary: Mapping[str, str],
        report_pdf: bytes,
    ) -> PhoneSessionResult:
        normalized_code = self._normalize_code(code)
        required_fields = ("diagnosis", "confidence", "severity", "routing")
        if any(not isinstance(summary.get(field), str) for field in required_fields):
            raise ValueError("The report summary is missing required text fields.")
        if not isinstance(report_pdf, bytes) or not report_pdf.startswith(b"%PDF-"):
            raise ValueError("The report must contain valid PDF data.")

        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            session = self._sessions.get(normalized_code)
            if session is None or session.client_id != client_id:
                raise PhoneSessionError(
                    "The phone session expired or is no longer connected."
                )
            result = PhoneSessionResult(
                report_id=hashlib.sha256(report_pdf).hexdigest()[:16],
                diagnosis=summary["diagnosis"],
                confidence=summary["confidence"],
                severity=summary["severity"],
                routing=summary["routing"],
                report_pdf=report_pdf,
            )
            session.result = result
            return result

    def close(self, code: str) -> bool:
        normalized_code = self._normalize_code(code)
        with self._lock:
            return self._sessions.pop(normalized_code, None) is not None

    def leave(self, code: str, client_id: str) -> bool:
        normalized_code = self._normalize_code(code)
        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            session = self._sessions.get(normalized_code)
            if session is None or session.client_id != client_id:
                return False
            session.client_id = None
            return True

    def _remove_expired(self, now: float) -> None:
        expired = [
            code
            for code, session in self._sessions.items()
            if session.expires_at <= now
        ]
        for code in expired:
            del self._sessions[code]

    @staticmethod
    def _normalize_code(code: str) -> str:
        normalized = code.strip().upper()
        if re.fullmatch(r"[A-Z]{6}", normalized) is None:
            raise PhoneSessionError("Enter the six-letter code shown on the laptop.")
        return normalized
