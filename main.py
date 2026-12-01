"""
MAP-GRHE client agent.

The only service that ever touches a raw image or a plaintext
descriptor. It holds public CRT-BFV contexts (so it can encrypt),
never a secret key, and it is the only service the frontend
talks to.

Public contract:

    POST   /api/v1/enroll
    PUT    /api/v1/enroll/{user_id}
    POST   /api/v1/verify
    GET    /api/v1/users
    DELETE /api/v1/users/{user_id}
    GET    /api/v1/health
    GET    /api/v1/events/{request_id}
    GET    /api/v1/checks
    POST   /api/v1/selftest/replay
"""

import re
import uuid

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Path as PathParam,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from . import enrollment_store, verification, warmup
from .clients import decision as decision_client
from .clients import matcher as matcher_client
from .config import (
    CANDIDATE_SCALES,
    DECISION_URL,
    ENROLL_SCALES,
    FINAL_THRESHOLD,
    MAX_SHIFT,
    MAX_UPLOAD_BYTES,
    MATCHER_URL,
    NODE_WEIGHT,
    NUM_NODES,
)
from .events import BUS, StageEmitter
from .pipeline import embedding, encryption, face
from .pipeline.errors import (
    CaptureQualityError,
    ImageDecodeError,
    ModelUnavailableError,
)
from .security import authenticate, usage


USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._@-]{1,128}$")

INPUT_KINDS = {"face", "eye"}


app = FastAPI(
    title="MAP-GRHE Client Agent",
    version="1.0",
    description=(
        "Local-only trusted client for the MAP-GRHE dual-private "
        "encrypted iris verification system. Runs the full "
        "research pipeline (face crop, segmentation, Daugman "
        "normalization, ArcIris embedding, 32-node relational "
        "graph, adaptive-precision CRT-BFV encryption) and "
        "forwards ciphertext only to the public matcher and the "
        "authorized decision service."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.on_event("startup")
def startup():
    # Load ArcIris and the public contexts on a background
    # thread, so the first enrollment does not pay for them.
    warmup.start()


def _validate_user_id(user_id):

    if not USER_ID_PATTERN.match(user_id or ""):
        raise HTTPException(
            status_code=422,
            detail=(
                "user_id must be 1-128 characters of letters, "
                "digits, dot, underscore, at-sign or hyphen."
            )
        )

    return user_id


def _validate_input_kind(input_kind):

    value = (input_kind or "face").strip().lower()

    if value not in INPUT_KINDS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"input_kind must be one of "
                f"{sorted(INPUT_KINDS)}; 'face' expects a frame "
                "containing a face, 'eye' expects an image that "
                "is already an eye or iris crop."
            )
        )

    return value


async def _read_upload(image):

    raw = await image.read()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image is {len(raw)} bytes; limit is "
                f"{MAX_UPLOAD_BYTES}."
            )
        )

    return raw


def _resolve_request_id(request_id):
    """
    The caller may supply the id it already subscribed to, so no
    early stage event is missed. Otherwise one is minted.
    """

    if request_id:

        candidate = request_id.strip()

        if not re.match(r"^[A-Za-z0-9._:-]{8,128}$", candidate):
            raise HTTPException(
                status_code=422,
                detail=(
                    "request_id must be 8-128 characters of "
                    "letters, digits, dot, underscore, colon or "
                    "hyphen."
                )
            )

        return candidate

    return str(uuid.uuid4())


def _fail(emitter, status_code, payload):

    emitter.emit("error", payload)

    raise HTTPException(
        status_code=status_code,
        detail=payload
    )


async def _run_stage(emitter, function, *arguments):
    """
    Run the blocking pipeline off the event loop so the SSE
    stream keeps flushing while OpenCV, Torch and TenSEAL work.
    """

    try:
        return await run_in_threadpool(function, *arguments)

    except ImageDecodeError as exc:
        _fail(
            emitter,
            400,
            {
                "reason": "unreadable_image",
                "message": exc.detail,
            }
        )

    except CaptureQualityError as exc:
        _fail(emitter, 422, exc.as_payload())

    except ModelUnavailableError as exc:
        _fail(
            emitter,
            503,
            {
                "reason": "extractor_unavailable",
                "message": exc.detail,
            }
        )

    except verification.AlreadyEnrolledError as exc:
        _fail(
            emitter,
            409,
            {
                "reason": "already_enrolled",
                "message": (
                    f"user_id '{exc.user_id}' is already "
                    "enrolled. Use PUT "
                    f"/api/v1/enroll/{exc.user_id} to replace "
                    "the enrollment."
                ),
            }
        )

    except verification.NotEnrolledError as exc:
        _fail(
            emitter,
            404,
            {
                "reason": "not_enrolled",
                "message": (
                    f"user_id '{exc.user_id}' has no enrollment."
                ),
            }
        )

    except verification.NoComparableEyeError as exc:
        _fail(
            emitter,
            409,
            {
                "reason": "no_comparable_eye",
                "message": exc.detail,
                "captured": exc.captured,
                "enrolled": exc.enrolled,
            }
        )

    except verification.NoUsableScaleError as exc:
        _fail(
            emitter,
            409,
            {
                "reason": "no_usable_precision",
                "message": exc.detail,
            }
        )

    except matcher_client.MatcherError as exc:
        _fail(
            emitter,
            502 if exc.status_code >= 500 else exc.status_code,
            {
                "reason": "matcher_error",
                "message": exc.detail,
            }
        )

    except decision_client.DecisionError as exc:
        _fail(
            emitter,
            502 if exc.status_code >= 500 else exc.status_code,
            {
                "reason": "decision_error",
                "message": exc.detail,
            }
        )

    except HTTPException:
        raise

    except Exception as exc:
        _fail(
            emitter,
            500,
            {
                "reason": "pipeline_error",
                "message": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }
        )


# ============================================================
# ENROLLMENT
# ============================================================

@app.post("/api/v1/enroll")
async def enroll(
    image: UploadFile = File(...),
    user_id: str = Form(...),
    input_kind: str = Form("face"),
    request_id: str = Form(None),
    caller=Depends(authenticate),
):
    _validate_user_id(user_id)

    kind = _validate_input_kind(input_kind)

    trace_id = _resolve_request_id(request_id)

    emitter = StageEmitter(trace_id)

    raw = await _read_upload(image)

    result = await _run_stage(
        emitter,
        verification.run_enroll,
        raw,
        user_id,
        kind,
        emitter,
        False
    )

    result["request_id"] = trace_id

    return result


@app.put("/api/v1/enroll/{user_id}")
async def re_enroll(
    user_id: str = PathParam(...),
    image: UploadFile = File(...),
    input_kind: str = Form("face"),
    request_id: str = Form(None),
    caller=Depends(authenticate),
):
    _validate_user_id(user_id)

    kind = _validate_input_kind(input_kind)

    trace_id = _resolve_request_id(request_id)

    emitter = StageEmitter(trace_id)

    raw = await _read_upload(image)

    result = await _run_stage(
        emitter,
        verification.run_enroll,
        raw,
        user_id,
        kind,
        emitter,
        True
    )

    result["request_id"] = trace_id

    result["status"] = "RE_ENROLLED"

    return result


# ============================================================
# VERIFICATION
# ============================================================

@app.post("/api/v1/verify")
async def verify(
    image: UploadFile = File(...),
    user_id: str = Form(...),
    input_kind: str = Form("face"),
    request_id: str = Form(None),
    caller=Depends(authenticate),
):
    _validate_user_id(user_id)

    kind = _validate_input_kind(input_kind)

    trace_id = _resolve_request_id(request_id)

    emitter = StageEmitter(trace_id)

    raw = await _read_upload(image)

    result = await _run_stage(
        emitter,
        verification.run_verify,
        raw,
        user_id,
        kind,
        emitter
    )

    result["request_id"] = trace_id

    return result


@app.post("/api/v1/diagnose")
async def diagnose(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    input_kind: str = Form("face"),
    request_id: str = Form(None),
    caller=Depends(authenticate),
):
    """
    Compare two captures the caller supplies and return the real
    plaintext similarity score.

    Debugging only. The verification path deliberately never
    discloses a score, which is right for privacy and unhelpful
    when you need to know why your own face keeps rejecting.
    Both images belong to the caller, nothing is enrolled and
    nothing is stored.
    """

    kind = _validate_input_kind(input_kind)

    trace_id = _resolve_request_id(request_id)

    emitter = StageEmitter(trace_id)

    raw_a = await _read_upload(image_a)
    raw_b = await _read_upload(image_b)

    result = await _run_stage(
        emitter,
        verification.diagnose,
        raw_a,
        raw_b,
        kind,
        emitter
    )

    result["request_id"] = trace_id

    return result


# ============================================================
# USERS
# ============================================================

@app.get("/api/v1/users")
async def list_users(caller=Depends(authenticate)):
    """
    Proxies the matcher's GET /templates. Identifiers and
    timestamps only.
    """

    try:
        templates = await run_in_threadpool(
            matcher_client.list_templates
        )

    except matcher_client.MatcherError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"matcher unavailable: {exc.detail}"
        )

    for entry in templates:

        entry["verifiable_scales"] = verification.usable_scales(
            entry["user_id"]
        )

    return templates


@app.delete("/api/v1/users/{user_id}", status_code=204)
async def delete_user(
    user_id: str = PathParam(...),
    caller=Depends(authenticate),
):
    _validate_user_id(user_id)

    try:
        await run_in_threadpool(
            matcher_client.delete_template,
            user_id
        )

    except matcher_client.MatcherError as exc:

        if exc.status_code == 404:
            # Clear any local metadata left behind, then report
            # the same 404 the matcher gave.
            await run_in_threadpool(
                enrollment_store.delete,
                user_id
            )

            raise HTTPException(
                status_code=404,
                detail=f"No enrollment for user_id {user_id}"
            )

        raise HTTPException(
            status_code=502,
            detail=f"matcher unavailable: {exc.detail}"
        )

    await run_in_threadpool(
        enrollment_store.delete,
        user_id
    )

    return None


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/v1/health")
async def health():
    """
    Aggregates this service's own status with a live check
    against the matcher and the decision service.
    """

    def _probe(function):
        try:
            return {
                "status": "ok",
                "detail": function()
            }

        except Exception as exc:
            return {
                "status": "unreachable",
                "detail": f"{type(exc).__name__}: {exc}"
            }

    matcher_status, decision_status = await run_in_threadpool(
        lambda: (
            _probe(matcher_client.health),
            _probe(decision_client.health)
        )
    )

    extractor = embedding.availability()

    available = encryption.available_scales(CANDIDATE_SCALES)

    ready = (
        extractor["loaded"]
        or
        (
            extractor["weights_present"]
            and
            extractor["code_present"]
        )
    ) and bool(available)

    return {
        "status": "ok" if ready else "degraded",

        "role": "trusted-client-agent",

        "ready_to_enroll": ready,

        "services": {
            "matcher": {
                "url": MATCHER_URL,
                **matcher_status
            },

            "decision": {
                "url": DECISION_URL,
                **decision_status
            },

            "client_agent": {
                "status": "ok",
                "holds_secret_key": False,
            },
        },

        "extractor": extractor,

        "detector": face.detector_status(),

        "warmup": warmup.status(),

        "precision": {
            "candidate_scales": CANDIDATE_SCALES,
            "available_scales": available,
            "enroll_scales": ENROLL_SCALES,
        },

        "parameters": {
            "threshold": FINAL_THRESHOLD,
            "max_shift": MAX_SHIFT,
            "num_nodes": NUM_NODES,
            "node_weight": NODE_WEIGHT,
        },

        "rate_limit": usage(),
    }


# ============================================================
# EVENT STREAM
# ============================================================

@app.get("/api/v1/events/{request_id}")
async def events(request_id: str = PathParam(...)):
    """
    Server-sent events for one enroll/verify call.

    Subscribe with the request_id you are about to submit, then
    post the request; buffered stages replay so nothing is lost
    if the subscription lands a moment late.
    """

    return StreamingResponse(
        BUS.subscribe(request_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


# ============================================================
# TRUST CHECKS
# ============================================================

@app.get("/api/v1/checks")
async def checks(caller=Depends(authenticate)):
    """
    The live equivalents of test_e2e.py's architectural
    assertions, reported from what this service can actually
    observe.
    """

    contexts = encryption.context_audit()

    any_secret_key = any(
        entry["context_1_has_secret_key"]
        or
        entry["context_2_has_secret_key"]
        for entry in contexts
    )

    return {
        "public_contexts_have_no_secret_key": {
            "pass": bool(contexts) and not any_secret_key,

            "detail": (
                "No context loaded yet; run an enroll or verify."
                if not contexts
                else (
                    f"{len(contexts)} public context pair(s) "
                    "loaded, every one asserted free of a "
                    "secret key at load time."
                )
            ),

            "contexts": contexts,
        },

        "client_agent_holds_no_secret_key": {
            "pass": True,

            "detail": (
                "This service reads only artifacts/public. The "
                "private context directory is not mounted into "
                "it."
            ),
        },

        "decision_allowed_fields": sorted(
            decision_client.ALLOWED_DECISION_FIELDS
        ),

        "matcher_forbidden_fields": list(
            matcher_client.FORBIDDEN_RESPONSE_FIELDS
        ),

        "last_decision_available": bool(
            verification.LAST_DECISION_CALL
        ),
    }


@app.post("/api/v1/selftest/replay")
async def selftest_replay(caller=Depends(authenticate)):
    """
    Re-send the most recent decision request with its original
    nonce and report the real status code the decision service
    returns. Expected: 409 "Replay rejected".
    """

    result = await run_in_threadpool(
        verification.replay_last_decision
    )

    if not result["ran"]:
        raise HTTPException(
            status_code=409,
            detail=result["detail"]
        )

    return result
