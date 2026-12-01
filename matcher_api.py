
import os
import base64
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
import tenseal as ts

from map_grhe_runtime import dual_private_server_match


ART = Path(
    os.getenv("MAP_GRHE_ARTIFACT_ROOT", "/artifacts")
)

PUBLIC = ART / "public"

TEMPLATE_STORE = Path(
    os.getenv(
        "MAP_GRHE_TEMPLATE_STORE",
        str(ART / "store" / "templates.json")
    )
)

API_KEY = os.getenv(
    "MATCHER_API_KEY",
    "CHANGE_ME"
)

MAX_SHIFT = int(
    os.getenv("MAP_GRHE_MAX_SHIFT", "2")
)

app = FastAPI(
    title="MAP-GRHE Public Encrypted Matcher",
    version="2.0"
)


# ------------------------------------------------------------
# Persisted, user_id-keyed encrypted template store.
#
# On disk this holds Base64 ciphertext only. This service has
# no secret key, so nothing here is decryptable by the matcher.
#
# Shape:
#   {
#     "version": 3,
#     "users": {
#       "<user_id>": {
#         "enrolled_at": "<iso8601>",
#         "eyes": {
#           "<eye>": {
#             "<scale>": {
#               "node_1": [b64, ...], "node_2": [...],
#               "edge_1": [...],      "edge_2": [...]
#             }
#           }
#         }
#       }
#     }
#   }
#
# One record holds several scales because a query can only be
# matched against a template encrypted at the same precision,
# and several eyes because the left and right irises of one
# person are independent biometrics: they match each other no
# better than two strangers do, so they are stored and compared
# separately and never cross-matched.
# ------------------------------------------------------------

STORE_LOCK = RLock()

TEMPLATES = {
    "version": 4,
    "users": {}
}

# Ciphertext lives in one file per (user, eye, scale); the JSON
# index only names those files.
#
# Version 3 inlined every Base64 ciphertext in templates.json,
# which meant each /enrol rewrote the entire store. With real
# templates that file passes 250 MB, and a single face enrolment
# (two eyes x five scales) rewrote it ten times - hundreds of
# megabytes of I/O per scale, seconds of lock held per write, and
# an enrolment that took minutes. Splitting the blobs out makes an
# enrolment write one ~6 MB file plus a small index.
BLOB_DIR_NAME = "blobs"

# Used when the caller does not name an eye - an IITD-style
# capture where which physical eye it is cannot be known from
# the image.
DEFAULT_EYE = "single"

# scale -> (public context 1, public context 2)
CONTEXT_CACHE = {}

# (user_id, eye, scale) -> deserialized TenSEAL template
TEMPLATE_CACHE = {}


def authenticate(key):
    if key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )


def decode_b64(value):
    try:
        return base64.b64decode(
            value.encode("ascii"),
            validate=True
        )
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Invalid base64 ciphertext"
        )


def blob_dir():
    return TEMPLATE_STORE.parent / BLOB_DIR_NAME


def blob_name(user_id, eye, scale):
    return f"{user_id}__{eye}__{int(scale)}.json"


def write_blob(user_id, eye, scale, encoded):
    """
    Persist one ciphertext set atomically and return its name.
    """

    directory = blob_dir()

    directory.mkdir(parents=True, exist_ok=True)

    name = blob_name(user_id, eye, scale)

    handle, temporary_path = tempfile.mkstemp(
        dir=str(directory),
        prefix=".blob-",
        suffix=".json"
    )

    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(encoded, stream)

            stream.flush()

            os.fsync(stream.fileno())

        os.replace(temporary_path, directory / name)

    except Exception:
        Path(temporary_path).unlink(missing_ok=True)

        raise

    return name


def read_blob(name):

    path = blob_dir() / name

    if not path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Template blob missing from the store: {name}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_store():
    """
    Read the persisted store at startup so enrollments survive
    a container restart.
    """

    if not TEMPLATE_STORE.exists():
        return

    try:
        loaded = json.loads(
            TEMPLATE_STORE.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        # A corrupt store must never be silently treated as
        # "no users enrolled".
        raise RuntimeError(
            f"Template store is unreadable: {TEMPLATE_STORE}"
        )

    users = loaded.get("users")

    if not isinstance(users, dict):
        raise RuntimeError(
            f"Template store has no users map: {TEMPLATE_STORE}"
        )

    # A version 2 store keyed scales directly off the user. Fold
    # those into the default eye so existing enrolments survive
    # the upgrade instead of silently disappearing.
    if int(loaded.get("version", 2)) < 3:

        for record in users.values():

            if "eyes" not in record:
                record["eyes"] = {
                    DEFAULT_EYE: record.pop("scales", {})
                }

    # Version 3 and earlier inlined the ciphertext. Move any
    # inline entry out to its own blob so the index stays small;
    # done once, at startup.
    migrated = 0

    for user_id, record in users.items():

        for eye, scales in record.get("eyes", {}).items():

            for scale, value in list(scales.items()):

                if isinstance(value, dict):
                    scales[scale] = write_blob(
                        user_id, eye, scale, value
                    )

                    migrated += 1

    TEMPLATES["users"] = users

    if migrated:
        save_store()

        print(
            f"Migrated {migrated} inline template(s) to "
            f"{blob_dir()}",
            flush=True
        )


def save_store():
    """
    Rewrite the store atomically so a crash mid-write cannot
    leave a half-serialized enrollment behind.
    """

    TEMPLATE_STORE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    handle, temporary_path = tempfile.mkstemp(
        dir=str(TEMPLATE_STORE.parent),
        prefix=".templates-",
        suffix=".json"
    )

    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(
                TEMPLATES,
                stream
            )

            stream.flush()

            os.fsync(
                stream.fileno()
            )

        os.replace(
            temporary_path,
            TEMPLATE_STORE
        )

    except Exception:
        Path(temporary_path).unlink(
            missing_ok=True
        )

        raise


def load_public_context(scale, which):
    path = (
        PUBLIC
        / f"context{which}_scale_{scale}.bin"
    )

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Public profile unavailable for scale {scale}"
        )

    context = ts.context_from(
        path.read_bytes()
    )

    if context.has_secret_key():
        raise HTTPException(
            status_code=500,
            detail="Public matcher loaded a secret-key context"
        )

    return context


def public_contexts(scale):
    """
    Public contexts are tens of megabytes each; load once and
    reuse. The secret-key assertion still runs on every load.
    """

    cached = CONTEXT_CACHE.get(scale)

    if cached is not None:
        return cached

    contexts = (
        load_public_context(scale, 1),
        load_public_context(scale, 2)
    )

    CONTEXT_CACHE[scale] = contexts

    return contexts


def decode_encrypted_structure(
    structure,
    context_1,
    context_2
):
    if not isinstance(structure, dict):
        raise HTTPException(
            status_code=422,
            detail="Encrypted structure must be an object"
        )

    result = {}

    for name, context in [
        ("node_1", context_1),
        ("edge_1", context_1),
        ("node_2", context_2),
        ("edge_2", context_2),
    ]:

        values = structure.get(name)

        if not isinstance(values, list):
            raise HTTPException(
                status_code=422,
                detail=f"Missing encrypted field: {name}"
            )

        result[name] = [
            ts.bfv_vector_from(
                context,
                decode_b64(value)
            )
            for value in values
        ]

    return result


def validate_encoded_structure(structure):
    """
    Validate the Base64 form before persisting it, so a bad
    enrollment is rejected rather than written to disk.
    """

    if not isinstance(structure, dict):
        raise HTTPException(
            status_code=422,
            detail="Encrypted structure must be an object"
        )

    encoded = {}

    for name in [
        "node_1",
        "node_2",
        "edge_1",
        "edge_2",
    ]:

        values = structure.get(name)

        if not isinstance(values, list) or not values:
            raise HTTPException(
                status_code=422,
                detail=f"Missing encrypted field: {name}"
            )

        for value in values:
            if not isinstance(value, str):
                raise HTTPException(
                    status_code=422,
                    detail=f"Non-string ciphertext in {name}"
                )

            decode_b64(value)

        encoded[name] = list(values)

    return encoded


def stored_template(user_id, eye, scale):
    """
    Deserialize a persisted template into TenSEAL objects,
    caching the result so repeated matches stay fast.
    """

    key = (user_id, eye, int(scale))

    cached = TEMPLATE_CACHE.get(key)

    if cached is not None:
        return cached

    with STORE_LOCK:
        record = TEMPLATES["users"].get(user_id)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"No enrollment for user_id {user_id}"
            )

        eyes = record.get("eyes", {})

        if eye not in eyes:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"User {user_id} has no enrollment for eye "
                    f"'{eye}' (enrolled: {sorted(eyes)})"
                )
            )

        reference = eyes[eye].get(str(int(scale)))

    encoded = (
        None if reference is None else read_blob(reference)
    )

    if encoded is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"User {user_id} eye '{eye}' has no enrollment "
                f"at scale {scale}"
            )
        )

    context_1, context_2 = public_contexts(
        int(scale)
    )

    template = decode_encrypted_structure(
        encoded,
        context_1,
        context_2
    )

    TEMPLATE_CACHE[key] = template

    return template


def valid_eye(value):
    label = (value or DEFAULT_EYE).strip().lower()

    if label not in {"left", "right", "single"}:
        raise HTTPException(
            status_code=422,
            detail="eye must be one of: left, right, single"
        )

    return label


def encode_match_result(result):

    encoded = {}

    for shift, value in result[
        "encrypted_shift_results"
    ].items():

        encoded[str(shift)] = {
            "result_1":
                base64.b64encode(
                    value["result_1"].serialize()
                ).decode("ascii"),

            "result_2":
                base64.b64encode(
                    value["result_2"].serialize()
                ).decode("ascii"),
        }

    return {
        "encrypted_shift_results": encoded
    }


class EnrolRequest(BaseModel):
    user_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._@-]+$"
    )
    eye: str = Field(default="single")
    scale: int = Field(
        ge=1,
        le=1000000
    )
    template: dict


class MatchRequest(BaseModel):
    user_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._@-]+$"
    )
    eye: str = Field(default="single")
    scale: int = Field(
        ge=1,
        le=1000000
    )
    query_profiles: dict


@app.on_event("startup")
def startup():
    load_store()


@app.get("/health")
def health():
    # Deliberately does NOT take STORE_LOCK. An enrolment holds
    # that lock while it rewrites the whole template store, which
    # takes seconds once there are real ciphertexts in it, and a
    # health probe that blocks behind a write reports the service
    # as DOWN exactly when it is busiest. len() on a dict is
    # atomic under the GIL, so a possibly-one-behind count is the
    # right trade here.
    enrolled = len(TEMPLATES["users"])

    return {
        "status": "ok",
        "role": "public-matcher",
        "enrolled_users": enrolled,
        "has_secret_key": False
    }


@app.post("/enrol")
def enrol(
    request: EnrolRequest,
    x_api_key: str = Header(default="")
):
    authenticate(x_api_key)

    # Confirms the scale is servable and that the context we
    # would match against carries no secret key.
    public_contexts(
        request.scale
    )

    eye = valid_eye(request.eye)

    encoded = validate_encoded_structure(
        request.template
    )

    scale_key = str(
        int(request.scale)
    )

    with STORE_LOCK:
        record = TEMPLATES["users"].get(
            request.user_id
        )

        if record is None:
            record = {
                "enrolled_at":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "eyes": {}
            }

            TEMPLATES["users"][
                request.user_id
            ] = record

        record.setdefault("eyes", {}).setdefault(
            eye, {}
        )[scale_key] = write_blob(
            request.user_id, eye, request.scale, encoded
        )

        save_store()

        enrolled_at = record["enrolled_at"]

    TEMPLATE_CACHE.pop(
        (request.user_id, eye, int(request.scale)),
        None
    )

    return {
        "status": "ENROLLED",
        "role": "public-matcher",
        "user_id": request.user_id,
        "eye": eye,
        "scale": int(request.scale),
        "enrolled_at": enrolled_at
    }


@app.get("/templates")
def list_templates():
    """
    Identifiers and timestamps only. No ciphertext and no
    biometric data is exposed by this listing.
    """

    with STORE_LOCK:
        listing = [
            {
                "user_id": user_id,

                "enrolled_at": record["enrolled_at"],

                "eyes": {
                    eye: sorted(
                        int(scale) for scale in scales
                    )
                    for eye, scales
                    in record.get("eyes", {}).items()
                },

                "scales": sorted(
                    {
                        int(scale)
                        for scales in record.get(
                            "eyes", {}
                        ).values()
                        for scale in scales
                    }
                )
            }
            for user_id, record
            in TEMPLATES["users"].items()
        ]

    listing.sort(
        key=lambda entry: entry["user_id"]
    )

    return listing


@app.delete("/templates/{user_id}", status_code=204)
def delete_template(
    user_id: str,
    x_api_key: str = Header(default="")
):
    authenticate(x_api_key)

    with STORE_LOCK:
        if user_id not in TEMPLATES["users"]:
            raise HTTPException(
                status_code=404,
                detail=f"No enrollment for user_id {user_id}"
            )

        pairs = [
            (eye, int(scale))
            for eye, scales in TEMPLATES["users"][
                user_id
            ].get("eyes", {}).items()
            for scale in scales
        ]

        names = [
            reference
            for scales in TEMPLATES["users"][user_id].get(
                "eyes", {}
            ).values()
            for reference in scales.values()
            if isinstance(reference, str)
        ]

        del TEMPLATES["users"][user_id]

        save_store()

        for name in names:
            (blob_dir() / name).unlink(missing_ok=True)

    for eye, scale in pairs:
        TEMPLATE_CACHE.pop(
            (user_id, eye, scale),
            None
        )

    return None


@app.post("/match")
def match(
    request: MatchRequest,
    x_api_key: str = Header(default="")
):
    authenticate(x_api_key)

    eye = valid_eye(request.eye)

    template = stored_template(
        request.user_id,
        eye,
        request.scale
    )

    context_1, context_2 = public_contexts(
        request.scale
    )

    shifts = request.query_profiles.get(
        "shifts"
    )

    if not isinstance(shifts, dict):
        raise HTTPException(
            status_code=422,
            detail="Missing query_profiles.shifts"
        )

    encrypted_query = {
        "shifts": {}
    }

    for shift, structure in shifts.items():

        encrypted_query["shifts"][
            int(shift)
        ] = decode_encrypted_structure(
            structure,
            context_1,
            context_2
        )

    expected = set(
        range(-MAX_SHIFT, MAX_SHIFT + 1)
    )

    if set(encrypted_query["shifts"]) != expected:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Query must cover shifts {sorted(expected)}"
            )
        )

    result = dual_private_server_match(
        template,
        encrypted_query,
        max_shift=MAX_SHIFT
    )

    return {
        "encrypted_result":
            encode_match_result(result),

        "role":
            "public-matcher",

        "user_id":
            request.user_id,

        "eye":
            eye,

        "returned_ciphertexts":
            result["returned_ciphertexts"],

        "server_time":
            result["server_time"],
    }
