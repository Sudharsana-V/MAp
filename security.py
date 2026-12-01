"""
Outer-edge authentication and rate limiting.

Callers of the client agent present X-Client-API-Key. That key is
deliberately distinct from MATCHER_API_KEY and DECISION_API_KEY:
those are attached inside clients/matcher.py and
clients/decision.py and are never echoed, logged or returned, so
a client-agent caller cannot obtain them.

The rate limiter mirrors decision_api.py's shape - a per-client
request counter checked before the work is done.
"""

import hmac
from threading import Lock

from fastapi import Header, HTTPException

from .config import CLIENT_API_KEY, MAX_REQUESTS_PER_CLIENT


_LOCK = Lock()

REQUEST_COUNTS = {}


def _client_label(key):
    """
    A short, non-reversible label for counting, so the limiter's
    own bookkeeping never holds the caller's key.
    """

    import hashlib

    return hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()[:16]


def authenticate(x_client_api_key: str = Header(default="")):
    """
    FastAPI dependency: validates the outer key and charges the
    caller one request against their limit.
    """

    if not CLIENT_API_KEY:
        raise HTTPException(
            status_code=500,
            detail=(
                "CLIENT_API_KEY is not configured; refusing to "
                "serve an unauthenticated API."
            )
        )

    if not hmac.compare_digest(
        x_client_api_key or "",
        CLIENT_API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )

    label = _client_label(x_client_api_key)

    with _LOCK:

        count = REQUEST_COUNTS.get(label, 0)

        if count >= MAX_REQUESTS_PER_CLIENT:
            raise HTTPException(
                status_code=429,
                detail="Client request limit exceeded"
            )

        REQUEST_COUNTS[label] = count + 1

        used = count + 1

    return {
        "client": label,
        "requests_used": used,
        "requests_allowed": MAX_REQUESTS_PER_CLIENT,
    }


def usage():
    with _LOCK:
        return {
            "clients": len(REQUEST_COUNTS),
            "requests_allowed": MAX_REQUESTS_PER_CLIENT,
            "requests_used": dict(REQUEST_COUNTS),
        }
