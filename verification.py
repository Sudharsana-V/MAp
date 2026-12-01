"""
Enroll and verify orchestration.

This module is the only place a raw image and a plaintext graph
exist. Both are held in local variables for the duration of one
call and deleted before it returns; nothing is written to disk
and no descriptor value is logged or emitted.

Two things drive the shape of this file.

Precision selection follows the notebook's validated
adaptive_dual_private_verify (Untitled20 cell 104): a real
encrypted evaluation runs at the lowest candidate precision and
escalates only if the max-over-shifts decision did not certify.
Every bound, timing and verdict in the event stream is a measured
value from this request, not a prediction.

Eyes are carried separately. The left and right irises of one
person are independent biometrics - measured on IITD, a person's
own two eyes score like two strangers (0.72-0.73, below the
0.7453 threshold) while two captures of the same eye score well
above it. So an eye is never compared with the other eye: each is
enrolled under its own label and a verification only ever matches
like with like.
"""

import time

import numpy as np

from . import enrollment_store
from .clients import decision as decision_client
from .clients import matcher as matcher_client
from .config import (
    ANGULAR_RES,
    CANDIDATE_SCALES,
    NUM_NODES,
    ENROLL_SCALES,
    FINAL_THRESHOLD,
    FUSION_RULE,
    MAX_SHIFT,
    NODE_WEIGHT,
    RADIAL_RES,
)
from .pipeline import encryption
from .pipeline.bounds import bound_from_enrolled_l1
from .pipeline.embedding import extract_iris_graph
from .pipeline.face import decode_image, prepare_eye_images
from .pipeline.graph import (
    compute_relational_edges,
    quantized_l1,
    relational_edge_magnitudes,
    validate_graph,
)
from .pipeline.normalization import normalize_iris
from .pipeline.segmentation import quality_report, segment_or_reject
from .pipeline.segmentation_prior import segment_face_crop


class AlreadyEnrolledError(Exception):
    def __init__(self, user_id):
        super().__init__(user_id)
        self.user_id = user_id


class NotEnrolledError(Exception):
    def __init__(self, user_id):
        super().__init__(user_id)
        self.user_id = user_id


class NoUsableScaleError(Exception):
    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail


class NoComparableEyeError(Exception):
    """
    The capture and the enrollment have no eye in common, so
    there is nothing that may honestly be compared.
    """

    def __init__(self, detail, captured, enrolled):
        super().__init__(detail)

        self.detail = detail
        self.captured = captured
        self.enrolled = enrolled


# Retained only so the replay self-test can re-send a real
# decision payload and observe the real 409. Holds ciphertext and
# a nonce, never plaintext.
LAST_DECISION_CALL = {}


def usable_scales(user_id=None, eye=None):
    """
    Candidate rungs usable right now: a public context pair must
    exist on disk, and for a verify the user must have that eye
    enrolled at that precision.
    """

    scales = encryption.available_scales(CANDIDATE_SCALES)

    if user_id is not None:

        enrolled = set(
            enrollment_store.enrolled_scales(user_id, eye)
        )

        scales = [
            scale
            for scale in scales
            if scale in enrolled
        ]

    return sorted(scales)


def _elapsed_ms(started):
    return round(
        (time.perf_counter() - started) * 1000.0,
        2
    )


# ============================================================
# CAPTURE -> GRAPH, PER EYE
# ============================================================

def _build_graphs(image_bytes, input_kind, emitter):
    """
    image -> eye crops -> segmentation -> normalization ->
    32-node relational graph, once per usable eye.

    Returns (graphs, context, timings) where graphs is a list of
    {eye, nodes, edges, report}.
    """

    timings = {}

    started = time.perf_counter()

    gray = decode_image(image_bytes)

    captures, rejected, context = prepare_eye_images(
        gray,
        input_kind
    )

    timings["face_ms"] = _elapsed_ms(started)

    emitter.emit(
        "face_detected",
        {
            "input_kind": context["input_kind"],

            "detector": context["detector"],

            "face_bbox": context.get("face_bbox"),

            "face_confidence": context.get("face_confidence"),

            "source_shape": context["source_shape"],

            "interocular_px": context.get("interocular_px"),

            "iris_diameter_px": context.get("iris_diameter_px"),

            # The first usable eye's crop, so the segmentation
            # overlay has a frame to draw on.
            "bbox": captures[0]["detection"]["bbox"],

            "confidence": captures[0]["detection"]["confidence"],

            "quality": captures[0]["detection"]["quality"],

            "eye_crop_shape": [
                int(captures[0]["image"].shape[0]),
                int(captures[0]["image"].shape[1]),
            ],

            "eyes": [
                {
                    "eye": item["eye"],
                    "bbox": item["detection"]["bbox"],
                    "quality": item["detection"]["quality"],
                }
                for item in captures
            ],

            "eyes_found": [item["eye"] for item in captures],

            "eyes_rejected": rejected,
        }
    )

    graphs = []

    segmentation_ms = 0.0
    normalization_ms = 0.0
    graph_ms = 0.0

    for capture in captures:

        eye = capture["eye"]

        eye_image = capture["image"]

        # An IITD-style eye capture goes through the validated
        # segment_iris_v2 unchanged. A webcam face crop uses the
        # geometric prior that cropping by interocular distance
        # gives us, because segment_iris_v2's dark-blob search
        # was tuned for near-infrared and mislocks on
        # visible-light frames of a dark iris.
        started = time.perf_counter()

        if context["input_kind"] == "face":
            segmentation, method = segment_face_crop(eye_image)

        else:
            segmentation = segment_or_reject(eye_image)
            method = "segment_iris_v2"

        segmentation_ms += _elapsed_ms(started)

        report = quality_report(segmentation)

        emitter.emit(
            "segmented",
            {
                "eye": eye,

                "pupil": report["pupil"],

                "iris": report["iris"],

                "pupil_radius": report["pupil_radius"],

                "iris_radius": report["iris_radius"],

                "radius_ratio": report["radius_ratio"],

                "quality_pass": report["quality_pass"],

                "method": method,

                "prior": segmentation.get("prior"),

                "bbox": capture["detection"]["bbox"],

                "image_shape": [
                    int(eye_image.shape[0]),
                    int(eye_image.shape[1])
                ],
            }
        )

        started = time.perf_counter()

        strip = normalize_iris(
            eye_image,
            segmentation["pupil"],
            segmentation["iris"],
            radial_res=RADIAL_RES,
            angular_res=ANGULAR_RES
        )

        normalization_ms += _elapsed_ms(started)

        emitter.emit(
            "normalized",
            {
                "eye": eye,

                "strip_shape": [
                    int(strip.shape[0]),
                    int(strip.shape[1])
                ],

                "mean_intensity": round(
                    float(strip.mean()),
                    3
                ),
            }
        )

        started = time.perf_counter()

        graph = extract_iris_graph(strip)

        nodes = graph["nodes"]

        edges = compute_relational_edges(nodes)

        edge_magnitudes = relational_edge_magnitudes(nodes)

        graph_ms += _elapsed_ms(started)

        nodes, edges = validate_graph(nodes, edges)

        emitter.emit(
            "graph_built",
            {
                "eye": eye,

                # Pre-normalization ArcIris magnitude per node.
                # The stored descriptors are unit length, so this
                # is the real per-node scalar the animation uses.
                "node_norms": [
                    round(float(value), 6)
                    for value in graph["raw_node_norms"]
                ],

                "edge_magnitudes": [
                    round(float(value), 6)
                    for value in edge_magnitudes
                ],

                "edges": [
                    [int(i), int(j)]
                    for i, j in graph["edges"]
                ],

                "node_count": int(nodes.shape[0]),

                "node_dim": int(nodes.shape[1]),
            }
        )

        graphs.append({
            "eye": eye,
            "nodes": nodes,
            "edges": edges,
            "report": report,
        })

    timings["segmentation_ms"] = round(segmentation_ms, 2)
    timings["normalization_ms"] = round(normalization_ms, 2)
    timings["graph_ms"] = round(graph_ms, 2)

    return graphs, context, timings


def _rollback_enrollment(user_id, written, emitter):
    """
    Undo a partially written enrollment.

    Leaving some eyes or scales enrolled would put the user in
    GET /templates while making verification against them fail,
    which is worse than not being enrolled at all.
    """

    if not written:
        return

    removed = False

    try:
        matcher_client.delete_template(user_id)

        removed = True

    except matcher_client.MatcherError:
        removed = False

    enrollment_store.delete(user_id)

    emitter.emit(
        "enrollment_rolled_back",
        {
            "user_id": user_id,

            "written": written,

            "templates_removed": removed,

            "detail": (
                "Enrollment failed partway; the partial templates "
                "were removed."
                if removed
                else "Enrollment failed partway and the partial "
                     "templates could NOT be removed. Delete this "
                     "user before retrying."
            ),
        }
    )


# ============================================================
# ENROLLMENT
# ============================================================

def run_enroll(
    image_bytes,
    user_id,
    input_kind,
    emitter,
    allow_replace=False
):

    existing = [
        entry["user_id"]
        for entry in matcher_client.list_templates()
    ]

    if user_id in existing and not allow_replace:
        raise AlreadyEnrolledError(user_id)

    scales = encryption.available_scales(ENROLL_SCALES)

    if not scales:
        raise NoUsableScaleError(
            "No public CRT-BFV contexts are available for any "
            f"configured scale {ENROLL_SCALES}. Generate them "
            "with scripts/generate_profiles.py."
        )

    graphs = None

    written = []

    try:
        graphs, context, timings = _build_graphs(
            image_bytes,
            input_kind,
            emitter
        )

        eyes_payload = {}

        per_eye = []

        total_ciphertexts = 0
        total_bytes = 0
        total_encryption_ms = 0.0

        for entry in graphs:

            eye = entry["eye"]

            magnitudes = {}

            eye_ciphertexts = 0
            eye_bytes = 0
            eye_ms = 0.0

            # Enrollment quantizes at every candidate precision:
            # a query can only be matched against a template
            # encrypted at the same scale, so the whole ladder
            # the verifier may escalate through is enrolled up
            # front.
            for scale in scales:

                context_1, context_2 = encryption.public_contexts(
                    scale
                )

                encrypted = (
                    encryption.dual_private_encrypt_sectors(
                        entry["nodes"],
                        entry["edges"],
                        context_1,
                        context_2,
                        scale
                    )
                )

                template, structure_bytes = (
                    encryption.encode_structure(encrypted)
                )

                encryption_ms = round(
                    encrypted["encryption_time"] * 1000.0,
                    2
                )

                matcher_client.enrol(
                    user_id,
                    eye,
                    scale,
                    template
                )

                written.append(
                    {"eye": eye, "scale": int(scale)}
                )

                l1_node, l1_edge = quantized_l1(
                    entry["nodes"],
                    entry["edges"],
                    scale
                )

                magnitudes[scale] = {
                    "l1_node": l1_node,
                    "l1_edge": l1_edge,
                }

                eye_ciphertexts += encrypted["ciphertext_count"]
                eye_bytes += structure_bytes
                eye_ms += encryption_ms

                emitter.emit(
                    "encrypted",
                    {
                        "eye": eye,

                        "scale": int(scale),

                        "ciphertext_count":
                            int(encrypted["ciphertext_count"]),

                        "bytes": int(structure_bytes),

                        "encryption_time_ms": encryption_ms,

                        "discard_confirmed": False,
                    }
                )

            eyes_payload[eye] = {
                "magnitudes": magnitudes,
                "segmentation": entry["report"],
            }

            total_ciphertexts += eye_ciphertexts
            total_bytes += eye_bytes
            total_encryption_ms += eye_ms

            per_eye.append({
                "eye": eye,

                "scales": [int(scale) for scale in scales],

                "ciphertext_count": int(eye_ciphertexts),

                "bytes": int(eye_bytes),

                "encryption_time_ms": round(eye_ms, 2),

                "segmentation": {
                    "pupil_radius":
                        entry["report"]["pupil_radius"],
                    "iris_radius":
                        entry["report"]["iris_radius"],
                    "radius_ratio":
                        entry["report"]["radius_ratio"],
                },
            })

    except Exception:
        _rollback_enrollment(user_id, written, emitter)

        raise

    finally:
        # Plaintext descriptors and the decoded image leave
        # memory here, before the response is built.
        if graphs is not None:
            for entry in graphs:
                entry["nodes"] = None
                entry["edges"] = None

        graphs = None

        image_bytes = None

    emitter.emit(
        "encrypted",
        {
            "eye": "all",

            "scale": int(scales[-1]),

            "ciphertext_count": int(total_ciphertexts),

            "bytes": int(total_bytes),

            "encryption_time_ms": round(total_encryption_ms, 2),

            "scales": [int(scale) for scale in scales],

            "eyes": sorted(eyes_payload),

            "discard_confirmed": True,
        }
    )

    record = enrollment_store.put(user_id, eyes_payload)

    response = {
        "status": "ENROLLED",

        "user_id": user_id,

        "eyes_enrolled": sorted(eyes_payload),

        # Per eye per scale: four sectors x (node, edge) x two
        # CRT contexts.
        "ciphertext_count": 16,

        "ciphertext_count_total": int(total_ciphertexts),

        "ciphertext_bytes_total": int(total_bytes),

        "encryption_time_ms": round(total_encryption_ms, 2),

        "scales_enrolled": [int(scale) for scale in scales],

        "enrolled_at": record["enrolled_at"],

        "per_eye": per_eye,

        "segmentation": per_eye[0]["segmentation"],

        "stage_timings_ms": timings,
    }

    emitter.emit(
        "enrolled",
        {
            "user_id": user_id,

            "eyes_enrolled": sorted(eyes_payload),

            "scales_enrolled": [int(scale) for scale in scales],

            "ciphertext_count_total": int(total_ciphertexts),

            "enrolled_at": record["enrolled_at"],

            "per_eye": per_eye,
        }
    )

    return response


# ============================================================
# VERIFICATION
# ============================================================

def _escalate(user_id, eye, nodes, edges, scales, emitter):
    """
    Run the precision ladder for one eye and return its result.
    """

    candidates = []

    chosen = None
    final = None

    total_server_ms = 0.0
    total_ciphertexts = 0
    total_bytes = 0

    for scale in scales:

        magnitudes = enrollment_store.magnitudes_for(
            user_id,
            eye,
            scale
        )

        if magnitudes is None:
            continue

        l1_node, l1_edge = magnitudes

        bound_result = bound_from_enrolled_l1(
            l1_node,
            l1_edge,
            nodes,
            edges,
            scale,
            node_weight=NODE_WEIGHT
        )

        emitter.emit(
            "precision_probe",
            {
                "eye": eye,

                "scale": int(scale),

                "bound": bound_result["bound"],

                "node_bound": bound_result["node_bound"],

                "edge_bound": bound_result["edge_bound"],

                "global_bound": bound_result["global_bound"],

                "tightening_ratio":
                    bound_result["tightening_ratio"],

                "threshold": FINAL_THRESHOLD,
            }
        )

        context_1, context_2 = encryption.public_contexts(scale)

        encrypted_query = (
            encryption.dual_private_encrypt_shifted_query(
                nodes,
                edges,
                context_1,
                context_2,
                scale,
                max_shift=MAX_SHIFT
            )
        )

        query_profiles, query_bytes = (
            encryption.encode_query_profiles(encrypted_query)
        )

        total_ciphertexts += encrypted_query["ciphertext_count"]
        total_bytes += query_bytes

        emitter.emit(
            "encrypted",
            {
                "eye": eye,

                "scale": int(scale),

                "ciphertext_count":
                    int(encrypted_query["ciphertext_count"]),

                "bytes": int(query_bytes),

                "encryption_time_ms": round(
                    encrypted_query["encryption_time"] * 1000.0,
                    2
                ),

                "shifts": list(
                    range(-MAX_SHIFT, MAX_SHIFT + 1)
                ),

                "discard_confirmed": False,
            }
        )

        match_started = time.perf_counter()

        match_payload, matcher_fields = matcher_client.match(
            user_id,
            eye,
            scale,
            query_profiles
        )

        round_trip_ms = _elapsed_ms(match_started)

        server_ms = round(
            float(match_payload["server_time"]) * 1000.0,
            2
        )

        total_server_ms += server_ms

        emitter.emit(
            "server_matching",
            {
                "eye": eye,

                "scale": int(scale),

                # Real matcher-reported compute time for this
                # call. dual_private_server_match returns one
                # total for all sectors and shifts, so no
                # per-sector split is published rather than
                # inventing one.
                "elapsed_ms": server_ms,

                "round_trip_ms": round_trip_ms,

                "returned_ciphertexts": int(
                    match_payload["returned_ciphertexts"]
                ),

                "shifts_evaluated": 2 * MAX_SHIFT + 1,

                "sectors_per_shift": 4,

                "matcher_response_fields": matcher_fields,
            }
        )

        outcome = decision_client.decide(
            scale,
            bound_result["bound"],
            match_payload["encrypted_result"]
        )

        LAST_DECISION_CALL.clear()

        LAST_DECISION_CALL.update({
            "payload": outcome["payload"],
            "nonce": outcome["nonce"],
            "scale": int(scale),
            "eye": eye,
        })

        body = outcome["body"]

        certified = bool(body["certified"])

        candidates.append({
            "scale": int(scale),

            "bound": bound_result["bound"],

            "certifies": certified,

            "decision": body["decision"],

            "server_time_ms": server_ms,

            "returned_ciphertexts": int(
                match_payload["returned_ciphertexts"]
            ),
        })

        emitter.emit(
            "precision_probe_result",
            {
                "eye": eye,

                "scale": int(scale),

                "bound": bound_result["bound"],

                "decision": body["decision"],

                "certified": certified,
            }
        )

        final = {
            "body": body,
            "scale": int(scale),
            "bound": bound_result["bound"],
            "observed_fields": outcome["observed_fields"],
            "unexpected_fields": outcome["unexpected_fields"],
            "returned_ciphertexts": int(
                match_payload["returned_ciphertexts"]
            ),
            "server_time_ms": server_ms,
        }

        if certified:
            chosen = int(scale)
            break

    if final is None or not candidates:
        return None

    ratio = _safety_ratio_interval(candidates, chosen)

    emitter.emit(
        "precision_selected",
        {
            "eye": eye,

            "candidates": [
                {
                    "scale": item["scale"],
                    "bound": item["bound"],
                    "certifies": item["certifies"],
                }
                for item in candidates
            ],

            "chosen": (
                chosen if chosen is not None else final["scale"]
            ),

            "escalated": len(candidates) > 1,

            "not_attempted": [
                int(scale)
                for scale in scales
                if scale not in {
                    item["scale"] for item in candidates
                }
            ],
        }
    )

    body = final["body"]

    result = {
        "eye": eye,

        "decision": body["decision"],

        "certified": bool(body["certified"]),

        "selected_precision": final["scale"],

        "error_bound": final["bound"],

        "safety_ratio_lower_bound": ratio["lower"],

        "safety_ratio_upper_bound": ratio["upper"],

        "safety_ratio_note": ratio["note"],

        "server_time_ms": final["server_time_ms"],

        "total_server_time_ms": round(total_server_ms, 2),

        "returned_ciphertexts": final["returned_ciphertexts"],

        "precision_candidates": candidates,

        "escalated": len(candidates) > 1,

        "ciphertext_count": int(total_ciphertexts),

        "ciphertext_bytes": int(total_bytes),

        "decision_response_fields": final["observed_fields"],

        "decision_unexpected_fields": final["unexpected_fields"],
    }

    emitter.emit("eye_result", result)

    return result


def fuse(results, rule=FUSION_RULE):
    """
    Combine the per-eye verdicts into one.

    Only verdicts can be fused, never scores: the decision
    service discloses a verdict and nothing else, by design.

    "all" (default) is the conservative reading - a claim is only
    certified when every eye compared agrees. Two irises are
    independent biometrics, so agreement across both is far
    stronger evidence than either alone, and disagreement is
    genuine uncertainty rather than something to be broken by
    picking a side.

    "any" accepts when any single eye certifies ACCEPT. It is
    easier on the user and correspondingly weaker; it is offered
    because that trade-off is a policy decision, not a technical
    one.
    """

    verdicts = [item["decision"] for item in results]

    certified = [item["certified"] for item in results]

    if rule == "any":

        accepted = [
            item for item in results
            if item["decision"] == "ACCEPT" and item["certified"]
        ]

        if accepted:
            return "ACCEPT", True, (
                f"{len(accepted)} of {len(results)} eye(s) "
                "certified ACCEPT under the 'any' rule."
            )

        if all(
            verdict == "REJECT" and ok
            for verdict, ok in zip(verdicts, certified)
        ):
            return "REJECT", True, (
                "Every eye compared certified REJECT."
            )

        return "UNCERTAIN", False, (
            "No eye certified ACCEPT and the rejections were not "
            "all certified."
        )

    # rule == "all"
    if all(
        verdict == "ACCEPT" and ok
        for verdict, ok in zip(verdicts, certified)
    ):
        return "ACCEPT", True, (
            f"All {len(results)} eye(s) compared certified "
            "ACCEPT."
        )

    if all(
        verdict == "REJECT" and ok
        for verdict, ok in zip(verdicts, certified)
    ):
        return "REJECT", True, (
            f"All {len(results)} eye(s) compared certified "
            "REJECT."
        )

    detail = ", ".join(
        f"{item['eye']}={item['decision']}"
        f"{'' if item['certified'] else ' (uncertain)'}"
        for item in results
    )

    return "UNCERTAIN", False, (
        f"The eyes did not agree ({detail}), so no certified "
        "claim can be made."
    )


def run_verify(
    image_bytes,
    user_id,
    input_kind,
    emitter
):

    if not enrollment_store.exists(user_id):
        raise NotEnrolledError(user_id)

    enrolled_eyes = enrollment_store.enrolled_eyes(user_id)

    graphs = None

    try:
        graphs, context, timings = _build_graphs(
            image_bytes,
            input_kind,
            emitter
        )

        captured_eyes = [entry["eye"] for entry in graphs]

        # An IITD-style sample is labelled "single" because which
        # physical eye it is cannot be known from the image. It
        # is comparable with a "single" enrollment only.
        comparable = [
            entry for entry in graphs
            if entry["eye"] in enrolled_eyes
        ]

        if not comparable:
            raise NoComparableEyeError(
                (
                    f"Captured {captured_eyes} but '{user_id}' is "
                    f"enrolled for {enrolled_eyes}. An iris is "
                    "only ever compared with the same eye, so "
                    "there is nothing to compare. Re-enroll this "
                    "user from the same kind of capture."
                ),
                captured_eyes,
                enrolled_eyes
            )

        emitter.emit(
            "eyes_compared",
            {
                "captured": captured_eyes,
                "enrolled": enrolled_eyes,
                "comparing": [
                    entry["eye"] for entry in comparable
                ],
                "fusion_rule": FUSION_RULE,
            }
        )

        results = []

        for entry in comparable:

            eye = entry["eye"]

            scales = usable_scales(user_id, eye)

            if not scales:
                continue

            outcome = _escalate(
                user_id,
                eye,
                entry["nodes"],
                entry["edges"],
                scales,
                emitter
            )

            if outcome is not None:
                results.append(outcome)

    finally:
        if graphs is not None:
            for entry in graphs:
                entry["nodes"] = None
                entry["edges"] = None

        graphs = None

        image_bytes = None

    if not results:
        raise NoUsableScaleError(
            f"No candidate precision could be evaluated for "
            f"user {user_id}."
        )

    emitter.emit(
        "encrypted",
        {
            "eye": "all",

            "scale": results[-1]["selected_precision"],

            "ciphertext_count": sum(
                item["ciphertext_count"] for item in results
            ),

            "bytes": sum(
                item["ciphertext_bytes"] for item in results
            ),

            "discard_confirmed": True,
        }
    )

    decision, certified, rationale = fuse(results)

    emitter.emit(
        "decision",
        {
            "decision": decision,

            "certified": certified,

            "fusion_rule": FUSION_RULE,

            "rationale": rationale,

            "eyes": [
                {
                    "eye": item["eye"],
                    "decision": item["decision"],
                    "certified": item["certified"],
                    "selected_precision":
                        item["selected_precision"],
                    "error_bound": item["error_bound"],
                }
                for item in results
            ],

            "threshold": FINAL_THRESHOLD,

            # Reported from the eye that drove the outcome, so
            # the gauge has a real band to draw.
            "selected_precision":
                results[0]["selected_precision"],

            "error_bound": results[0]["error_bound"],

            "safety_ratio_lower_bound":
                results[0]["safety_ratio_lower_bound"],

            "safety_ratio_upper_bound":
                results[0]["safety_ratio_upper_bound"],

            "safety_ratio_note":
                results[0]["safety_ratio_note"],

            "returned_ciphertexts":
                results[0]["returned_ciphertexts"],

            "server_time_ms": results[0]["server_time_ms"],

            "decision_response_fields":
                results[0]["decision_response_fields"],

            "decision_unexpected_fields":
                results[0]["decision_unexpected_fields"],
        }
    )

    return {
        "decision": decision,

        "certified": certified,

        "fusion_rule": FUSION_RULE,

        "rationale": rationale,

        "eyes_compared": [item["eye"] for item in results],

        "per_eye": results,

        "threshold": FINAL_THRESHOLD,

        "selected_precision": results[0]["selected_precision"],

        "error_bound": results[0]["error_bound"],

        "safety_ratio_lower_bound":
            results[0]["safety_ratio_lower_bound"],

        "safety_ratio_upper_bound":
            results[0]["safety_ratio_upper_bound"],

        "safety_ratio_note": results[0]["safety_ratio_note"],

        "request_id": None,

        "server_time_ms": results[0]["server_time_ms"],

        "total_server_time_ms": round(
            sum(
                item["total_server_time_ms"] for item in results
            ),
            2
        ),

        "returned_ciphertexts":
            results[0]["returned_ciphertexts"],

        "escalated": any(
            item["escalated"] for item in results
        ),

        "stage_timings_ms": timings,
    }


def diagnose(image_a, image_b, input_kind, emitter):
    """
    Compare two captures the caller supplied and report the real
    plaintext RARGM score.

    This is a debugging tool, not part of the verification path.
    It exists because the production flow deliberately never
    discloses a score - which is correct for privacy and useless
    when you need to know *why* your own face keeps rejecting.

    Nothing is enrolled, nothing is stored, and no template is
    touched: both images belong to the caller, so nothing is
    revealed that they did not already supply. The graphs live
    only for this call.
    """

    graphs_a = graphs_b = None

    try:
        graphs_a, context_a, _ = _build_graphs(
            image_a, input_kind, emitter
        )

        graphs_b, context_b, _ = _build_graphs(
            image_b, input_kind, emitter
        )

        by_eye_b = {
            entry["eye"]: entry for entry in graphs_b
        }

        comparisons = []

        for entry in graphs_a:

            other = by_eye_b.get(entry["eye"])

            if other is None:
                continue

            best = None

            for shift in range(-MAX_SHIFT, MAX_SHIFT + 1):

                rolled_nodes = np.roll(
                    other["nodes"], shift=shift, axis=0
                )

                rolled_edges = np.roll(
                    other["edges"], shift=shift, axis=0
                )

                node_term = float(
                    (entry["nodes"] * rolled_nodes).sum()
                )

                edge_term = float(
                    (entry["edges"] * rolled_edges).sum()
                )

                value = (
                    4.0 * node_term + 1.0 * edge_term
                ) / (5.0 * NUM_NODES)

                if best is None or value > best[0]:
                    best = (value, shift)

            score, shift = best

            comparisons.append({
                "eye": entry["eye"],

                "score": round(score, 6),

                "best_shift": int(shift),

                "threshold": FINAL_THRESHOLD,

                "margin": round(score - FINAL_THRESHOLD, 6),

                "would_accept": bool(score > FINAL_THRESHOLD),

                "capture_a": entry["report"],

                "capture_b": other["report"],
            })

    finally:
        for collection in (graphs_a, graphs_b):
            if collection is not None:
                for entry in collection:
                    entry["nodes"] = None
                    entry["edges"] = None

        image_a = None
        image_b = None

    return {
        "threshold": FINAL_THRESHOLD,

        "comparisons": comparisons,

        "eyes_a": [e["eye"] for e in (graphs_a or [])],

        "eyes_b": [e["eye"] for e in (graphs_b or [])],

        "note": (
            "Plaintext score, shown for debugging only. A genuine "
            "pair of captures of the same eye should score well "
            "above the threshold (IITD reference: ~0.85). A score "
            "near 0.73 means the two graphs are as unrelated as "
            "two different people, which points at segmentation "
            "or illumination rather than at the crypto."
        ),
    }


def _safety_ratio_interval(candidates, chosen):
    """
    What the escalation proves about the safety ratio without
    ever learning the score.

    certify_maximum_score accepts when

        |max_score - threshold| > error_bound

    so a certified verdict at bound b proves ratio > 1. If a
    coarser rung with bound b_prev failed to certify, that also
    proves |max_score - threshold| <= b_prev, giving a real upper
    bound of b_prev / b.
    """

    if not candidates:
        return {
            "lower": None,
            "upper": None,
            "note": "No precision rung was evaluated.",
        }

    if chosen is None:

        last = candidates[-1]

        return {
            "lower": 0.0,

            "upper": 1.0,

            "note": (
                "No candidate precision certified, so the score "
                "lies inside the error band at every rung: "
                "ratio <= 1. Verdict is honestly UNCERTAIN at "
                f"scale {last['scale']}."
            ),
        }

    index = next(
        position
        for position, entry in enumerate(candidates)
        if entry["scale"] == chosen
    )

    chosen_bound = candidates[index]["bound"]

    if index == 0:
        return {
            "lower": 1.0,

            "upper": None,

            "note": (
                "Certified at the lowest candidate precision, "
                "which proves ratio > 1. No coarser rung failed, "
                "so there is no certified upper bound. The exact "
                "ratio is withheld because it would reveal the "
                "plaintext score."
            ),
        }

    previous_bound = candidates[index - 1]["bound"]

    return {
        "lower": 1.0,

        "upper": round(
            float(previous_bound) / float(chosen_bound),
            4
        ),

        "note": (
            f"Scale {candidates[index - 1]['scale']} did not "
            f"certify and scale {chosen} did, which brackets the "
            "ratio in (1, bound_prev / bound_chosen]. The exact "
            "ratio is withheld because it would reveal the "
            "plaintext score."
        ),
    }


# ============================================================
# REPLAY SELF-TEST
# ============================================================

def replay_last_decision():
    """
    Re-send the most recent decision payload with its original
    nonce. decision_api.py must reject it with a real 409.
    """

    if not LAST_DECISION_CALL:
        return {
            "ran": False,

            "detail": (
                "No decision call has been made yet in this "
                "session. Run a verification first."
            ),
        }

    response = decision_client.decide_raw(
        LAST_DECISION_CALL["payload"]
    )

    try:
        body = response.json()

    except Exception:
        body = {}

    return {
        "ran": True,

        "status_code": int(response.status_code),

        "detail": body.get("detail"),

        "replay_rejected": bool(
            response.status_code == 409
            and
            body.get("detail") == "Replay rejected"
        ),

        "scale": LAST_DECISION_CALL["scale"],

        "eye": LAST_DECISION_CALL.get("eye"),
    }
