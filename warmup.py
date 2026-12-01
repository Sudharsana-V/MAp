"""
Background warm-up for the client agent.

Two things are expensive exactly once per process:

  - loading ArcIris ResNet100 (a 344 MB checkpoint, plus the
    SHA-256 digest recorded for the health report),
  - deserializing the public CRT-BFV contexts, which carry
    galois keys and take seconds each.

Left lazy, all of that lands on whoever runs the first enroll,
which made a first enrollment take minutes while the pipeline
itself needed well under a second. Doing it on a background
thread at startup means the cost is paid while the operator is
still opening the page.

Warm-up never fails the service: if ArcIris is absent, the
extractor stays unavailable and enroll/verify still returns a
clear 503 rather than a silent substitution.
"""

import threading
import time

from .config import CANDIDATE_SCALES
from .pipeline import embedding, encryption


STATE = {
    "started": False,
    "finished": False,
    "extractor": "pending",
    "extractor_detail": None,
    "contexts_loaded": [],
    "contexts_pending": [],
    "contexts_failed": {},
    "elapsed_seconds": None,
}

_LOCK = threading.Lock()


def status():
    with _LOCK:
        return {
            "started": STATE["started"],
            "finished": STATE["finished"],
            "extractor": STATE["extractor"],
            "extractor_detail": STATE["extractor_detail"],
            "contexts_loaded": list(STATE["contexts_loaded"]),
            "contexts_pending": list(STATE["contexts_pending"]),
            "contexts_failed": dict(STATE["contexts_failed"]),
            "elapsed_seconds": STATE["elapsed_seconds"],
        }


def _run():

    started_at = time.perf_counter()

    # ---- ArcIris ----------------------------------------
    try:
        embedding.load_model()

        with _LOCK:
            STATE["extractor"] = "loaded"

    except Exception as exc:
        with _LOCK:
            STATE["extractor"] = "unavailable"
            STATE["extractor_detail"] = str(exc)

    # ---- Public contexts --------------------------------
    available = encryption.available_scales(CANDIDATE_SCALES)

    with _LOCK:
        STATE["contexts_pending"] = list(available)

    for scale in available:

        try:
            encryption.public_contexts(scale)

            with _LOCK:
                STATE["contexts_loaded"].append(scale)

        except Exception as exc:
            with _LOCK:
                STATE["contexts_failed"][str(scale)] = (
                    f"{type(exc).__name__}: {exc}"
                )

        finally:
            with _LOCK:
                if scale in STATE["contexts_pending"]:
                    STATE["contexts_pending"].remove(scale)

    with _LOCK:
        STATE["finished"] = True
        STATE["elapsed_seconds"] = round(
            time.perf_counter() - started_at,
            2
        )


def start():
    """
    Kick off warm-up once, on a daemon thread so it never holds
    up shutdown.
    """

    with _LOCK:
        if STATE["started"]:
            return

        STATE["started"] = True

    threading.Thread(
        target=_run,
        name="map-grhe-warmup",
        daemon=True
    ).start()
