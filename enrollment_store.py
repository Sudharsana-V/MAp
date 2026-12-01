"""
Per-user enrollment metadata held by the client agent.

What is stored, per user and per precision scale, is the pair of
quantized L1 magnitudes of the enrolled graph:

    sum|rint(nodes * scale)|
    sum|rint(edges * scale)|

The verifier needs these to compute the exact data-dependent
pair error bound, because the enrolled descriptors themselves
live only as ciphertext on the matcher and the client agent
discards its plaintext copy at the end of the enroll request.

These are two integers summed over 32x512 signed values. They
carry no positional information, so they cannot reconstruct the
graph, the normalized strip or the iris. No descriptor, image or
embedding is written here.
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from .config import ENROLLMENT_STORE


_LOCK = RLock()

_STATE = {
    "version": 2,
    "users": {}
}

_LOADED = False


def _load_locked():

    global _LOADED

    if _LOADED:
        return

    path = Path(ENROLLMENT_STORE)

    if path.exists():

        try:
            loaded = json.loads(
                path.read_text(encoding="utf-8")
            )

        except Exception as exc:
            raise RuntimeError(
                f"Enrollment store is unreadable: {path}: {exc}"
            )

        users = loaded.get("users")

        if not isinstance(users, dict):
            raise RuntimeError(
                f"Enrollment store has no users map: {path}"
            )

        # Version 1 held one unlabelled set of magnitudes per
        # user, from when a capture contributed a single eye.
        # Fold those under the "single" label so existing
        # enrollments stay verifiable instead of silently
        # reading back as "no eyes enrolled".
        if int(loaded.get("version", 1)) < 2:

            for record in users.values():

                if "eyes" not in record:
                    record["eyes"] = {
                        "single": {
                            "magnitudes": record.pop(
                                "magnitudes", {}
                            ),
                            "segmentation": record.pop(
                                "segmentation", None
                            ),
                        }
                    }

            _STATE["version"] = 2

        _STATE["users"] = users

    _LOADED = True


def _save_locked():

    path = Path(ENROLLMENT_STORE)

    path.parent.mkdir(parents=True, exist_ok=True)

    handle, temporary_path = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=".enrollments-",
        suffix=".json"
    )

    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(_STATE, stream, indent=2)

            stream.flush()

            os.fsync(stream.fileno())

        os.replace(temporary_path, path)

    except Exception:
        Path(temporary_path).unlink(missing_ok=True)

        raise


def get(user_id):

    with _LOCK:
        _load_locked()

        record = _STATE["users"].get(user_id)

        return None if record is None else dict(record)


def exists(user_id):
    return get(user_id) is not None


def put(user_id, eyes):
    """
    eyes: {
      "<eye>": {
        "magnitudes": {scale: {"l1_node": int, "l1_edge": int}},
        "segmentation": {...},
      }
    }

    Left and right are kept apart because they are independent
    biometrics; a verification only ever compares like with like.
    """

    record = {
        "user_id": user_id,

        "enrolled_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "eyes": {
            eye: {
                "magnitudes": {
                    str(int(scale)): {
                        "l1_node": int(value["l1_node"]),
                        "l1_edge": int(value["l1_edge"]),
                    }
                    for scale, value in payload[
                        "magnitudes"
                    ].items()
                },

                "segmentation": payload.get("segmentation"),
            }
            for eye, payload in eyes.items()
        },
    }

    with _LOCK:
        _load_locked()

        _STATE["users"][user_id] = record

        _save_locked()

    return record


def delete(user_id):

    with _LOCK:
        _load_locked()

        removed = _STATE["users"].pop(user_id, None)

        if removed is not None:
            _save_locked()

    return removed is not None


def magnitudes_for(user_id, eye, scale):
    """
    The recorded L1 pair for one user's one eye at one scale, or
    None if that combination was not enrolled.
    """

    record = get(user_id)

    if record is None:
        return None

    eyes = record.get("eyes", {})

    if eye not in eyes:
        return None

    entry = eyes[eye]["magnitudes"].get(
        str(int(scale))
    )

    if entry is None:
        return None

    return (
        int(entry["l1_node"]),
        int(entry["l1_edge"])
    )


def enrolled_eyes(user_id):

    record = get(user_id)

    if record is None:
        return []

    return sorted(record.get("eyes", {}))


def enrolled_scales(user_id, eye=None):

    record = get(user_id)

    if record is None:
        return []

    eyes = record.get("eyes", {})

    if eye is not None:
        if eye not in eyes:
            return []

        return sorted(
            int(scale)
            for scale in eyes[eye]["magnitudes"]
        )

    return sorted(
        {
            int(scale)
            for payload in eyes.values()
            for scale in payload["magnitudes"]
        }
    )
