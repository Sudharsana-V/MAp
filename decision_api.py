
import os
import base64
import uuid
import json
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import tenseal as ts

from map_grhe_runtime import (
    adaptive_authorized_decrypt,
    certify_maximum_score,
)


ART = Path(
    os.getenv("MAP_GRHE_ARTIFACT_ROOT", "/artifacts")
)

PRIVATE = ART / "private"
MANIFEST = ART / "cryptographic_profile_manifest.json"

API_KEY = os.getenv(
    "DECISION_API_KEY",
    "CHANGE_ME"
)

MAX_REQUESTS_PER_CLIENT = int(
    os.getenv("MAX_REQUESTS_PER_CLIENT", "10")
)

USED_NONCES = set()
REQUEST_COUNTS = {}

app = FastAPI(
    title="MAP-GRHE Authorized Decision Service",
    version="1.0"
)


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


def load_profile(scale):

    if not MANIFEST.exists():
        raise HTTPException(
            status_code=500,
            detail="Cryptographic profile manifest missing"
        )

    profiles = json.loads(
        MANIFEST.read_text()
    )

    for profile in profiles:
        if int(profile["scale"]) == int(scale):
            return profile

    raise HTTPException(
        status_code=404,
        detail=f"Cryptographic profile unavailable for scale {scale}"
    )


def load_secret_context(scale, which):

    path = (
        PRIVATE
        / f"context{which}_scale_{scale}_SECRET.bin"
    )

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Private context unavailable for scale {scale}"
        )

    return ts.context_from(
        path.read_bytes()
    )


def decode_encrypted_result(
    encrypted_result,
    context_1,
    context_2
):

    if not isinstance(encrypted_result, dict):
        raise HTTPException(
            status_code=422,
            detail="Invalid encrypted result"
        )

    shift_results = encrypted_result.get(
        "encrypted_shift_results"
    )

    if not isinstance(shift_results, dict):
        raise HTTPException(
            status_code=422,
            detail="Missing encrypted_shift_results"
        )

    output = {
        "encrypted_shift_results": {}
    }

    for shift, value in shift_results.items():

        if not isinstance(value, dict):
            raise HTTPException(
                status_code=422,
                detail="Invalid shift result"
            )

        if (
            "result_1" not in value
            or
            "result_2" not in value
        ):
            raise HTTPException(
                status_code=422,
                detail="Incomplete encrypted shift result"
            )

        output[
            "encrypted_shift_results"
        ][int(shift)] = {

            "result_1":
                ts.bfv_vector_from(
                    context_1,
                    decode_b64(
                        value["result_1"]
                    )
                ),

            "result_2":
                ts.bfv_vector_from(
                    context_2,
                    decode_b64(
                        value["result_2"]
                    )
                ),
        }

    return output


class DecisionRequest(BaseModel):

    request_nonce: str = Field(
        min_length=16,
        max_length=128
    )

    client_id: str = Field(
        min_length=1,
        max_length=128
    )

    scale: int = Field(
        ge=1,
        le=1000000
    )

    threshold: float

    pair_error_bound: float = Field(
        ge=0
    )

    encrypted_result: dict


@app.get("/health")
def health():

    return {
        "status": "ok",
        "role": "authorized-decision"
    }


@app.post("/decide")
def decide(
    request: DecisionRequest,
    x_api_key: str = Header(default="")
):

    authenticate(x_api_key)

    if request.request_nonce in USED_NONCES:
        raise HTTPException(
            status_code=409,
            detail="Replay rejected"
        )

    count = REQUEST_COUNTS.get(
        request.client_id,
        0
    )

    if count >= MAX_REQUESTS_PER_CLIENT:
        raise HTTPException(
            status_code=429,
            detail="Client request limit exceeded"
        )

    profile = load_profile(
        request.scale
    )

    context_1 = load_secret_context(
        request.scale,
        1
    )

    context_2 = load_secret_context(
        request.scale,
        2
    )

    server_result = decode_encrypted_result(
        request.encrypted_result,
        context_1,
        context_2
    )

    profile_runtime = {
        "scale": int(profile["scale"]),
        "t1": int(profile["t1"]),
        "t2": int(profile["t2"]),
        "secret_context_1": context_1,
        "secret_context_2": context_2,
    }

    decrypted = adaptive_authorized_decrypt(
        server_result,
        profile_runtime
    )

    certificate = certify_maximum_score(
        decrypted["shift_scores"],
        request.threshold,
        request.pair_error_bound
    )

    USED_NONCES.add(
        request.request_nonce
    )

    REQUEST_COUNTS[
        request.client_id
    ] = count + 1

    return {
        "decision":
            certificate["decision"],

        "certified":
            bool(certificate["certified"]),

        "request_id":
            str(uuid.uuid4()),

        "role":
            "authorized-decision",
    }
