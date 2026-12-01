# MAP-GRHE standalone cryptographic runtime
# Generated directly from the validated notebook functions.

import time
import numpy as np
import tenseal as ts

NUM_NODES = 32
AGG_NODE_WEIGHT = 4
AGG_EDGE_WEIGHT = 1
AGG_WEIGHT_SUM = 5
AGG_NUM_SECTORS = 4
FROZEN_MAX_SHIFT = 2
BEST_SHIFT = 2
FINAL_THRESHOLD = 0.7453157901763916
FROZEN_RARGM_THRESHOLD = 0.7453157901763916
FROZEN_COSINE_THRESHOLD = 0.15796


# ------------------------------------------------------------
# signed_crt_profile
# ------------------------------------------------------------

def signed_crt_profile(
    residue_1,
    residue_2,
    modulus_1,
    modulus_2
):
    product = (
        modulus_1
        *
        modulus_2
    )

    inverse = pow(
        modulus_1,
        -1,
        modulus_2
    )

    value = (
        residue_1
        +
        modulus_1
        *
        (
            (
                residue_2
                -
                residue_1
            )
            *
            inverse
            %
            modulus_2
        )
    ) % product

    if value > product // 2:
        value -= product

    return int(value)


# ------------------------------------------------------------
# dual_private_server_match
# ------------------------------------------------------------

def dual_private_server_match(
    encrypted_template,
    encrypted_query_profiles,
    max_shift=BEST_SHIFT
):
    """
    Performs only ciphertext operations.

    The server has:
      - no raw enrolment descriptors,
      - no raw query descriptors,
      - no secret key,
      - no plaintext sector scores.
    """

    encrypted_shift_results = {}

    start = time.perf_counter()

    for shift in range(
        -max_shift,
        max_shift + 1
    ):
        encrypted_query = (
            encrypted_query_profiles[
                "shifts"
            ][shift]
        )

        aggregate_1 = None
        aggregate_2 = None

        for sector_id in range(
            AGG_NUM_SECTORS
        ):
            # Ciphertext × ciphertext node products
            node_dot_1 = (
                encrypted_template[
                    "node_1"
                ][sector_id].dot(
                    encrypted_query[
                        "node_1"
                    ][sector_id]
                )
            )

            node_dot_2 = (
                encrypted_template[
                    "node_2"
                ][sector_id].dot(
                    encrypted_query[
                        "node_2"
                    ][sector_id]
                )
            )

            # Ciphertext × ciphertext relational-edge products
            edge_dot_1 = (
                encrypted_template[
                    "edge_1"
                ][sector_id].dot(
                    encrypted_query[
                        "edge_1"
                    ][sector_id]
                )
            )

            edge_dot_2 = (
                encrypted_template[
                    "edge_2"
                ][sector_id].dot(
                    encrypted_query[
                        "edge_2"
                    ][sector_id]
                )
            )

            # Apply exact 4:1 RARGM weighting
            sector_total_1 = (
                node_dot_1
                *
                AGG_NODE_WEIGHT
                +
                edge_dot_1
                *
                AGG_EDGE_WEIGHT
            )

            sector_total_2 = (
                node_dot_2
                *
                AGG_NODE_WEIGHT
                +
                edge_dot_2
                *
                AGG_EDGE_WEIGHT
            )

            # Aggregate while encrypted
            if aggregate_1 is None:
                aggregate_1 = sector_total_1
                aggregate_2 = sector_total_2
            else:
                aggregate_1 = (
                    aggregate_1
                    +
                    sector_total_1
                )

                aggregate_2 = (
                    aggregate_2
                    +
                    sector_total_2
                )

        # The server returns encrypted aggregate scores
        encrypted_shift_results[shift] = {
            "result_1": aggregate_1,
            "result_2": aggregate_2
        }

    server_time = (
        time.perf_counter()
        -
        start
    )

    return {
        "encrypted_shift_results":
            encrypted_shift_results,

        "server_time":
            server_time,

        "returned_ciphertexts":
            2
            *
            (
                2
                *
                max_shift
                +
                1
            )
    }


# ------------------------------------------------------------
# adaptive_authorized_decrypt
# ------------------------------------------------------------

def adaptive_authorized_decrypt(
    server_result,
    profile
):
    scale = profile[
        "scale"
    ]

    shift_scores = []

    start = time.perf_counter()

    for shift, result in (
        server_result[
            "encrypted_shift_results"
        ].items()
    ):
        secret_result_1 = ts.bfv_vector_from(
            profile[
                "secret_context_1"
            ],
            result[
                "result_1"
            ].serialize()
        )

        secret_result_2 = ts.bfv_vector_from(
            profile[
                "secret_context_2"
            ],
            result[
                "result_2"
            ].serialize()
        )

        residue_1 = int(
            secret_result_1.decrypt()[0]
        )

        residue_2 = int(
            secret_result_2.decrypt()[0]
        )

        exact_integer = signed_crt_profile(
            residue_1,
            residue_2,
            profile["t1"],
            profile["t2"]
        )

        score = (
            exact_integer
            /
            (
                AGG_WEIGHT_SUM
                *
                NUM_NODES
                *
                scale
                *
                scale
            )
        )

        shift_scores.append({
            "shift":
                int(shift),

            "score":
                float(score),

            "integer_score":
                int(exact_integer)
        })

    decryption_time = (
        time.perf_counter()
        -
        start
    )

    return {
        "shift_scores":
            shift_scores,

        "decryption_time":
            decryption_time
    }


# ------------------------------------------------------------
# certify_maximum_score
# ------------------------------------------------------------

def certify_maximum_score(
    shift_scores,
    threshold,
    error_bound
):
    """
    Certifies the maximum score—not merely a preselected shift.

    Accept:
        maximum_score - bound > threshold

    Reject:
        maximum_score + bound < threshold

    Argmax:
        best_score - second_score > 2 × bound
    """

    ordered = sorted(
        shift_scores,
        key=lambda result:
            result["score"],
        reverse=True
    )

    best = ordered[0]
    second = ordered[1]

    maximum_score = float(
        best["score"]
    )

    decision_margin = abs(
        maximum_score
        -
        threshold
    )

    if (
        maximum_score
        -
        error_bound
        >
        threshold
    ):
        decision = "ACCEPT"
        certified = True

    elif (
        maximum_score
        +
        error_bound
        <
        threshold
    ):
        decision = "REJECT"
        certified = True

    else:
        decision = "UNCERTAIN"
        certified = False

    shift_gap = (
        maximum_score
        -
        float(
            second["score"]
        )
    )

    shift_certified = bool(
        shift_gap
        >
        2.0
        *
        error_bound
    )

    return {
        "decision": decision,
        "certified": certified,
        "maximum_score": maximum_score,
        "best_shift": int(
            best["shift"]
        ),
        "second_score": float(
            second["score"]
        ),
        "decision_margin": float(
            decision_margin
        ),
        "error_bound": float(
            error_bound
        ),
        "safety_ratio": float(
            decision_margin
            /
            error_bound
        ),
        "shift_gap": float(
            shift_gap
        ),
        "shift_certified": shift_certified
    }
