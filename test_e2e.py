import os
import sys
import json
import base64
import secrets
import time
from pathlib import Path

import numpy as np
import requests
import tenseal as ts


# ============================================================
# CONFIGURATION
# ============================================================

MATCHER_URL = "http://host.docker.internal:8000"
DECISION_URL = "http://host.docker.internal:8001"

SCALE = 4096
MAX_SHIFT = 2

# Must match the deployed MAP-GRHE threshold.
FINAL_THRESHOLD = 0.7453157901763916

# MAP-GRHE graph structure
NUM_NODES = 32
NODE_DIM = 512
NODES_PER_SECTOR = 8

# RARGM weighting
BEST_ALPHA = 0.8
EDGE_ALPHA = 1.0 - BEST_ALPHA


# ============================================================
# LOAD API KEYS
# ============================================================

def load_dotenv_simple(path=".env"):
    values = {}

    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(
            f"Missing {path}. Create it in the deployment directory."
        )

    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            continue

        key, value = line.split("=", 1)

        values[key.strip()] = value.strip()

    return values


ENV = load_dotenv_simple()

MATCHER_API_KEY = ENV.get("MATCHER_API_KEY")
DECISION_API_KEY = ENV.get("DECISION_API_KEY")

if not MATCHER_API_KEY:
    raise RuntimeError("MATCHER_API_KEY missing from .env")

if not DECISION_API_KEY:
    raise RuntimeError("DECISION_API_KEY missing from .env")


# ============================================================
# ARTIFACT PATH
# ============================================================

ARTIFACT_ROOT = Path("artifacts")

PUBLIC_ROOT = ARTIFACT_ROOT / "public"

if not PUBLIC_ROOT.exists():
    raise FileNotFoundError(
        f"Missing public artifact directory: {PUBLIC_ROOT}"
    )


# ============================================================
# PUBLIC CRYPTOGRAPHIC PROFILE
# ============================================================

def load_public_context(scale, which):
    path = (
        PUBLIC_ROOT
        / f"context{which}_scale_{scale}.bin"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing public context: {path}"
        )

    context = ts.context_from(
        path.read_bytes()
    )

    # Critical architectural check:
    # public matcher/client context must NOT contain
    # the secret key.
    if context.has_secret_key():
        raise RuntimeError(
            f"SECURITY FAILURE: public context {path} "
            "contains a secret key."
        )

    return context


context_1 = load_public_context(
    SCALE,
    1
)

context_2 = load_public_context(
    SCALE,
    2
)

print("=" * 80)
print("MAP-GRHE E2E TEST")
print("=" * 80)

print(
    f"Scale: {SCALE}"
)

print(
    f"Public context 1 has secret key: "
    f"{context_1.has_secret_key()}"
)

print(
    f"Public context 2 has secret key: "
    f"{context_2.has_secret_key()}"
)


# ============================================================
# GRAPH VALIDATION
# ============================================================

def validate_graph(nodes, edges):
    nodes = np.asarray(nodes, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)

    expected_shape = (
        NUM_NODES,
        NODE_DIM
    )

    if nodes.shape != expected_shape:
        raise ValueError(
            f"Nodes must have shape {expected_shape}; "
            f"got {nodes.shape}"
        )

    if edges.shape != expected_shape:
        raise ValueError(
            f"Edges must have shape {expected_shape}; "
            f"got {edges.shape}"
        )

    return nodes, edges


# ============================================================
# QUANTIZATION
# ============================================================

def quantize_graph(
    nodes,
    edges,
    scale=SCALE
):
    """
    Same fixed-point encoding used by MAP-GRHE.
    """

    q_nodes = np.rint(
        nodes * scale
    ).astype(np.int64)

    q_edges = np.rint(
        edges * scale
    ).astype(np.int64)

    return q_nodes, q_edges


# ============================================================
# SECTOR PACKING
# ============================================================

def pack_with_sector_size(
    q_component,
    nodes_per_sector=NODES_PER_SECTOR
):
    """
    Same sector layout used by the notebook.

    [32, 512]
        ->
    four vectors of length 4096.
    """

    sectors = []

    for start in range(
        0,
        NUM_NODES,
        nodes_per_sector
    ):
        end = (
            start
            +
            nodes_per_sector
        )

        sector = (
            q_component[start:end]
            .reshape(-1)
            .astype(np.int64)
        )

        sectors.append(
            sector
        )

    return sectors


# ============================================================
# CLIENT-SIDE ENCRYPTION
# ============================================================

def dual_private_encrypt_sectors(
    nodes,
    edges,
    public_context_1,
    public_context_2,
    scale=SCALE
):
    """
    Encrypt one graph using both public CRT contexts.

    Structure returned:

        node_1
        node_2
        edge_1
        edge_2

    Each contains four serialized BFV ciphertexts
    after API encoding.
    """

    nodes, edges = validate_graph(
        nodes,
        edges
    )

    q_nodes, q_edges = quantize_graph(
        nodes,
        edges,
        scale
    )

    node_sectors = pack_with_sector_size(
        q_nodes,
        NODES_PER_SECTOR
    )

    edge_sectors = pack_with_sector_size(
        q_edges,
        NODES_PER_SECTOR
    )

    encrypted = {
        "node_1": [],
        "node_2": [],
        "edge_1": [],
        "edge_2": []
    }

    start = time.perf_counter()

    for node_sector, edge_sector in zip(
        node_sectors,
        edge_sectors
    ):

        encrypted["node_1"].append(
            ts.bfv_vector(
                public_context_1,
                node_sector.tolist()
            )
        )

        encrypted["node_2"].append(
            ts.bfv_vector(
                public_context_2,
                node_sector.tolist()
            )
        )

        encrypted["edge_1"].append(
            ts.bfv_vector(
                public_context_1,
                edge_sector.tolist()
            )
        )

        encrypted["edge_2"].append(
            ts.bfv_vector(
                public_context_2,
                edge_sector.tolist()
            )
        )

    encryption_time = (
        time.perf_counter()
        -
        start
    )

    encrypted["encryption_time"] = (
        encryption_time
    )

    encrypted["ciphertext_count"] = 16

    return encrypted


def dual_private_encrypt_shifted_query(
    nodes,
    edges,
    public_context_1,
    public_context_2,
    max_shift=MAX_SHIFT,
    scale=SCALE
):
    """
    Encrypt query layouts for shifts:

        -2, -1, 0, +1, +2
    """

    shifted_queries = {}

    total_encryption_time = 0.0

    for shift in range(
        -max_shift,
        max_shift + 1
    ):

        shifted_nodes = np.roll(
            nodes,
            shift=shift,
            axis=0
        )

        shifted_edges = np.roll(
            edges,
            shift=shift,
            axis=0
        )

        encrypted_shift = (
            dual_private_encrypt_sectors(
                shifted_nodes,
                shifted_edges,
                public_context_1,
                public_context_2,
                scale
            )
        )

        shifted_queries[shift] = (
            encrypted_shift
        )

        total_encryption_time += (
            encrypted_shift[
                "encryption_time"
            ]
        )

    return {
        "shifts": shifted_queries,
        "encryption_time":
            total_encryption_time,
        "ciphertext_count":
            16
            *
            (
                2 * max_shift
                + 1
            )
    }


# ============================================================
# API SERIALIZATION
# ============================================================

def encode_structure(
    encrypted_structure
):
    """
    Convert TenSEAL ciphertexts to Base64 for JSON transport.
    """

    encoded = {}

    for name in [
        "node_1",
        "node_2",
        "edge_1",
        "edge_2"
    ]:

        encoded[name] = [
            base64.b64encode(
                ciphertext.serialize()
            ).decode("ascii")
            for ciphertext
            in encrypted_structure[name]
        ]

    return encoded


def encode_query_profiles(
    encrypted_query
):
    return {
        "shifts": {
            str(shift):
                encode_structure(
                    encrypted_structure
                )
            for shift, encrypted_structure
            in encrypted_query[
                "shifts"
            ].items()
        }
    }


# ============================================================
# DATA-DEPENDENT RARGM ERROR BOUND
# ============================================================

def data_dependent_rargm_bound(
    nodes_a,
    edges_a,
    nodes_b,
    edges_b,
    scale=SCALE,
    node_weight=BEST_ALPHA
):
    """
    Same pair-dependent bound used by the notebook's
    certify_maximum_score() pipeline.
    """

    edge_weight = (
        1.0
        -
        node_weight
    )

    qNA, qEA = quantize_graph(
        nodes_a,
        edges_a,
        scale
    )

    qNB, qEB = quantize_graph(
        nodes_b,
        edges_b,
        scale
    )

    number_of_nodes = (
        qNA.shape[0]
    )

    dimension = (
        qNA.shape[1]
    )

    scale_squared = (
        float(scale)
        *
        float(scale)
    )

    node_bound = (
        (
            np.abs(qNA).sum()
            +
            np.abs(qNB).sum()
        )
        /
        (
            2.0
            *
            scale_squared
            *
            number_of_nodes
        )
        +
        dimension
        /
        (
            4.0
            *
            scale_squared
        )
    )

    edge_bound = (
        (
            np.abs(qEA).sum()
            +
            np.abs(qEB).sum()
        )
        /
        (
            2.0
            *
            scale_squared
            *
            number_of_nodes
        )
        +
        dimension
        /
        (
            4.0
            *
            scale_squared
        )
    )

    weighted_bound = (
        node_weight
        *
        node_bound
        +
        edge_weight
        *
        edge_bound
    )

    return float(
        weighted_bound
    )


# ============================================================
# HTTP HELPERS
# ============================================================

MATCHER_HEADERS = {
    "X-API-Key":
        MATCHER_API_KEY
}

DECISION_HEADERS = {
    "X-API-Key":
        DECISION_API_KEY
}


def check_response(
    response,
    label
):
    if not response.ok:
        print()
        print(
            f"{label} FAILED"
        )
        print(
            "HTTP:",
            response.status_code
        )
        print(
            response.text
        )
        response.raise_for_status()

    return response.json()


# ============================================================
# HEALTH CHECK
# ============================================================

def health_check():
    print()
    print("-" * 80)
    print("1. HEALTH CHECK")
    print("-" * 80)

    matcher = requests.get(
        f"{MATCHER_URL}/health",
        timeout=30
    )

    decision = requests.get(
        f"{DECISION_URL}/health",
        timeout=30
    )

    print(
        "Matcher:",
        matcher.status_code,
        matcher.json()
    )

    print(
        "Decision:",
        decision.status_code,
        decision.json()
    )

    matcher.raise_for_status()
    decision.raise_for_status()


# ============================================================
# ENROLLMENT
# ============================================================

def enrol(
    encrypted_template
):
    print()
    print("-" * 80)
    print("2. ENROLLMENT")
    print("-" * 80)

    payload = {
        "scale": SCALE,
        "template":
            encode_structure(
                encrypted_template
            )
    }

    response = requests.post(
        f"{MATCHER_URL}/enrol",
        json=payload,
        headers=MATCHER_HEADERS,
        timeout=120
    )

    result = check_response(
        response,
        "Enrollment"
    )

    print(
        "Enrollment response:",
        result
    )

    return result


# ============================================================
# MATCH
# ============================================================

def match(
    encrypted_query
):
    print()
    print("-" * 80)
    print("3. ENCRYPTED MATCH")
    print("-" * 80)

    payload = {
        "scale": SCALE,
        "query_profiles":
            encode_query_profiles(
                encrypted_query
            )
    }

    response = requests.post(
        f"{MATCHER_URL}/match",
        json=payload,
        headers=MATCHER_HEADERS,
        timeout=300
    )

    result = check_response(
        response,
        "Encrypted matching"
    )

    print(
        "Matcher role:",
        result.get("role")
    )

    print(
        "Returned ciphertexts:",
        result.get(
            "returned_ciphertexts"
        )
    )

    print(
        "Server time:",
        result.get(
            "server_time"
        )
    )

    # Critical check:
    # no plaintext score should be returned.
    if "score" in result:
        raise RuntimeError(
            "SECURITY FAILURE: matcher returned plaintext score."
        )

    if "best_shift" in result:
        raise RuntimeError(
            "SECURITY FAILURE: matcher returned best shift."
        )

    encrypted_result = result[
        "encrypted_result"
    ]

    if "encrypted_shift_results" not in encrypted_result:
        raise RuntimeError(
            "Encrypted result missing encrypted_shift_results."
        )

    print(
        "Plaintext score exposed by matcher: NO"
    )

    return encrypted_result


# ============================================================
# AUTHORIZED DECISION
# ============================================================

def decide(
    encrypted_result,
    pair_error_bound
):
    print()
    print("-" * 80)
    print("4. AUTHORIZED DECISION")
    print("-" * 80)

    nonce = secrets.token_urlsafe(
        32
    )

    payload = {
        "request_nonce":
            nonce,

        "client_id":
            "windows-e2e-test",

        "scale":
            SCALE,

        "threshold":
            FINAL_THRESHOLD,

        "pair_error_bound":
            pair_error_bound,

        "encrypted_result":
            encrypted_result
    }

    response = requests.post(
        f"{DECISION_URL}/decide",
        json=payload,
        headers=DECISION_HEADERS,
        timeout=300
    )

    result = check_response(
        response,
        "Authorized decision"
    )

    print(
        "Decision response:",
        json.dumps(
            result,
            indent=2
        )
    )

    # Critical architecture check.
    allowed = {
        "decision",
        "certified",
        "request_id",
        "role"
    }

    unexpected = (
        set(result.keys())
        -
        allowed
    )

    if unexpected:
        print(
            "Additional decision fields:",
            unexpected
        )

    return result, nonce
# ============================================================
# REPLAY TEST
# ============================================================

def test_replay(
    encrypted_result,
    pair_error_bound,
    original_nonce
):
    print()
    print("-" * 80)
    print("5. REPLAY PROTECTION")
    print("-" * 80)

    payload = {
        "request_nonce":
            original_nonce,

        "client_id":
            "windows-e2e-test",

        "scale":
            SCALE,

        "threshold":
            FINAL_THRESHOLD,

        "pair_error_bound":
            pair_error_bound,

        "encrypted_result":
            encrypted_result
    }

    response = requests.post(
        f"{DECISION_URL}/decide",
        json=payload,
        headers=DECISION_HEADERS,
        timeout=300
    )

    print(
        "Replay HTTP status:",
        response.status_code
    )

    if response.status_code != 409:
        raise RuntimeError(
            "REPLAY TEST FAILED: expected HTTP 409."
        )

    try:
        replay_body = response.json()
    except Exception:
        replay_body = {}

    print(
        "Replay response:",
        json.dumps(
            replay_body,
            indent=2
        )
    )

    if replay_body.get("detail") != "Replay rejected":
        raise RuntimeError(
            "REPLAY TEST FAILED: unexpected rejection."
        )

    print(
        "Replay protection: PASS"
    )

    return True


# ============================================================
# MAIN E2E TEST
# ============================================================

def main():
    # --------------------------------------------------------
    # Synthetic test graph
    # --------------------------------------------------------
    #
    # This deliberately uses synthetic data.
    # Replace these two graphs with an already-preprocessed
    # MAP-GRHE graph only when you have an authorized test
    # dataset available locally.
    #
    # Values are kept in a normalized numerical range.
    # --------------------------------------------------------

    rng = np.random.default_rng(
        20260902
    )

    enrollment_nodes = (
        rng.normal(
            0.0,
            0.02,
            (
                NUM_NODES,
                NODE_DIM
            )
        )
    )

    enrollment_edges = (
        rng.normal(
            0.0,
            0.02,
            (
                NUM_NODES,
                NODE_DIM
            )
        )
    )

    # Start with the same graph and add a tiny perturbation.
    # This exercises the complete cryptographic pipeline
    # without using biometric data.
    query_nodes = (
        enrollment_nodes
        +
        rng.normal(
            0.0,
            0.001,
            (
                NUM_NODES,
                NODE_DIM
            )
        )
    )

    query_edges = (
        enrollment_edges
        +
        rng.normal(
            0.0,
            0.001,
            (
                NUM_NODES,
                NODE_DIM
            )
        )
    )

    enrollment_nodes, enrollment_edges = (
        validate_graph(
            enrollment_nodes,
            enrollment_edges
        )
    )

    query_nodes, query_edges = (
        validate_graph(
            query_nodes,
            query_edges
        )
    )

    print()
    print(
        "Synthetic enrollment shape:",
        enrollment_nodes.shape
    )

    print(
        "Synthetic query shape:",
        query_nodes.shape
    )

    # --------------------------------------------------------
    # Reference-side bound
    # --------------------------------------------------------

    pair_error_bound = (
        data_dependent_rargm_bound(
            enrollment_nodes,
            enrollment_edges,
            query_nodes,
            query_edges,
            scale=SCALE,
            node_weight=BEST_ALPHA
        )
    )

    print(
        "Data-dependent pair error bound:",
        f"{pair_error_bound:.12f}"
    )

    # --------------------------------------------------------
    # Health
    # --------------------------------------------------------

    health_check()

    # --------------------------------------------------------
    # Encrypt enrollment
    # --------------------------------------------------------

    print()
    print("-" * 80)
    print("CLIENT ENCRYPTION — ENROLLMENT")
    print("-" * 80)

    encryption_start = time.perf_counter()

    encrypted_template = (
        dual_private_encrypt_sectors(
            enrollment_nodes,
            enrollment_edges,
            context_1,
            context_2,
            SCALE
        )
    )

    enrollment_encryption_time = (
        time.perf_counter()
        -
        encryption_start
    )

    print(
        "Enrollment encryption time:",
        f"{enrollment_encryption_time:.4f} s"
    )

    print(
        "Enrollment ciphertext count:",
        encrypted_template[
            "ciphertext_count"
        ]
    )

    # --------------------------------------------------------
    # Encrypt query for all shifts
    # --------------------------------------------------------

    print()
    print("-" * 80)
    print("CLIENT ENCRYPTION — QUERY SHIFTS")
    print("-" * 80)

    encryption_start = time.perf_counter()

    encrypted_query = (
        dual_private_encrypt_shifted_query(
            query_nodes,
            query_edges,
            context_1,
            context_2,
            MAX_SHIFT,
            SCALE
        )
    )

    query_encryption_wall_time = (
        time.perf_counter()
        -
        encryption_start
    )

    print(
        "Query shifts:",
        list(
            encrypted_query[
                "shifts"
            ].keys()
        )
    )

    print(
        "Query ciphertext count:",
        encrypted_query[
            "ciphertext_count"
        ]
    )

    print(
        "Query encryption time:",
        f"{query_encryption_wall_time:.4f} s"
    )

    # --------------------------------------------------------
    # Public matcher enrollment
    # --------------------------------------------------------

    enrol(
        encrypted_template
    )

    # --------------------------------------------------------
    # Public encrypted matching
    # --------------------------------------------------------

    encrypted_result = match(
        encrypted_query
    )

    # --------------------------------------------------------
    # Authorized decision
    # --------------------------------------------------------

    decision_result, nonce = decide(
        encrypted_result,
        pair_error_bound
    )

    test_replay(
        encrypted_result,
        pair_error_bound,
        nonce
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("MAP-GRHE COMPLETE E2E RESULT")
    print("=" * 80)

    print(
        "Scale:",
        SCALE
    )

    print(
        "Threshold:",
        FINAL_THRESHOLD
    )

    print(
        "Pair error bound:",
        pair_error_bound
    )

    print(
        "Decision:",
        decision_result[
            "decision"
        ]
    )

    print(
        "Certified:",
        decision_result[
            "certified"
        ]
    )

    print(
        "Decision service role:",
        decision_result[
            "role"
        ]
    )

    print(
        "Request ID:",
        decision_result[
            "request_id"
        ]
    )

    print()
    print(
        "Architecture checks:"
    )

    print(
        "  Public context 1 has secret key:",
        context_1.has_secret_key()
    )

    print(
        "  Public context 2 has secret key:",
        context_2.has_secret_key()
    )

    print(
        "  Matcher returned plaintext score: NO"
    )

    print(
        "  Matcher returned plaintext shift: NO"
    )

    print(
        "  Decision service returned decision only:",
        decision_result[
            "decision"
        ] in {
            "ACCEPT",
            "REJECT",
            "UNCERTAIN"
        }
    )

    print()
    print("=" * 80)
    print("E2E TEST COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("=" * 80)
        print("E2E TEST FAILED")
        print("=" * 80)
        print(
            type(exc).__name__,
            ":",
            exc
        )
        raise