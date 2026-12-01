"""
Per-request pipeline event streams.

Each enroll/verify call publishes one event per pipeline stage as
that stage actually completes, carrying the real intermediate
values. The frontend subscribes to the matching request_id and
animates a stage when its event arrives, so nothing in the UI is
driven by a client-side timer.

The pipeline itself runs in a worker thread (OpenCV, Torch and
TenSEAL all block), so events are appended under a plain lock and
the SSE generator tails the buffer. That keeps emission callable
from any thread without touching the event loop.
"""

import asyncio
import json
import threading
import time

from .config import (
    EVENT_KEEPALIVE_SECONDS,
    EVENT_STREAM_TTL_SECONDS,
)


POLL_INTERVAL_SECONDS = 0.05

# Stages after which no further pipeline events can arrive.
TERMINAL_STAGES = {
    "enrolled",
    "decision",
    "error",
}


class EventStream:
    """
    Append-only buffer of one request's stage events.

    Events are buffered rather than handed straight to a
    subscriber so that a frontend which subscribes slightly late
    still replays every stage from the beginning.
    """

    def __init__(self, request_id):
        self.request_id = request_id
        self.created_at = time.monotonic()
        self.started_at = time.perf_counter()

        self._lock = threading.Lock()
        self._events = []
        self._closed = False

    def emit(self, stage, payload=None):

        record = {
            "stage": stage,

            "payload": payload or {},

            "elapsed_ms": round(
                (
                    time.perf_counter()
                    -
                    self.started_at
                )
                * 1000.0,
                2
            ),
        }

        with self._lock:

            if self._closed:
                return None

            record["seq"] = len(self._events)

            self._events.append(record)

            if stage in TERMINAL_STAGES:
                self._closed = True

        return record

    def snapshot(self, cursor):
        with self._lock:
            return (
                self._events[cursor:],
                self._closed
            )

    @property
    def closed(self):
        with self._lock:
            return self._closed

    @property
    def events(self):
        with self._lock:
            return list(self._events)

    def close(self):
        with self._lock:
            self._closed = True

    def expired(self, now):
        return (
            now - self.created_at
            >
            EVENT_STREAM_TTL_SECONDS
        )


class EventBus:

    def __init__(self):
        self._lock = threading.Lock()
        self._streams = {}

    def stream(self, request_id):
        """
        Fetch or create a stream. Created on first touch by
        either side, so subscribing before the pipeline starts
        is safe.
        """

        with self._lock:

            self._evict_locked()

            existing = self._streams.get(request_id)

            if existing is not None:
                return existing

            created = EventStream(request_id)

            self._streams[request_id] = created

            return created

    def get(self, request_id):
        with self._lock:
            return self._streams.get(request_id)

    def emit(self, request_id, stage, payload=None):
        return self.stream(request_id).emit(
            stage,
            payload
        )

    def _evict_locked(self):

        now = time.monotonic()

        stale = [
            key
            for key, stream in self._streams.items()
            if stream.expired(now)
        ]

        for key in stale:
            del self._streams[key]

    async def subscribe(self, request_id):
        """
        Server-sent-events generator for one request.
        """

        stream = self.stream(request_id)

        cursor = 0

        last_keepalive = time.monotonic()

        yield _sse(
            "open",
            {
                "request_id": request_id
            }
        )

        while True:

            pending, closed = stream.snapshot(cursor)

            for record in pending:
                cursor += 1

                yield _sse("stage", record)

                last_keepalive = time.monotonic()

            if closed and not pending:
                yield _sse(
                    "end",
                    {
                        "request_id": request_id,
                        "stages": cursor
                    }
                )
                return

            now = time.monotonic()

            if stream.expired(now):
                yield _sse(
                    "end",
                    {
                        "request_id": request_id,
                        "stages": cursor,
                        "reason": "expired"
                    }
                )
                return

            if (
                now - last_keepalive
                >
                EVENT_KEEPALIVE_SECONDS
            ):
                last_keepalive = now

                # Comment frame: keeps proxies from idling the
                # connection out without emitting a fake stage.
                yield ": keepalive\n\n"

            await asyncio.sleep(
                POLL_INTERVAL_SECONDS
            )


def _sse(event, data):
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data)}\n\n"
    )


BUS = EventBus()


class StageEmitter:
    """
    Thin per-request handle passed into the pipeline so pipeline
    code never needs to know about the bus.
    """

    def __init__(self, request_id, bus=BUS):
        self.request_id = request_id
        self._bus = bus

        # Ensure the stream exists even if the first emit is
        # slow, so an early subscriber does not create a second.
        self._stream = bus.stream(request_id)

    def emit(self, stage, payload=None):
        return self._stream.emit(stage, payload)

    def events(self):
        return self._stream.events

    def close(self):
        self._stream.close()
