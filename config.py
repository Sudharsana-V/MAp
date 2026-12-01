"""
Configuration for the MAP-GRHE client agent.

The client agent is the only service that ever holds a raw image
or a plaintext descriptor. It holds public CRT-BFV contexts only
(so it can encrypt) and never a secret key.
"""

import os
from pathlib import Path


def _int(name, default):
    return int(
        os.getenv(name, str(default))
    )


def _float(name, default):
    return float(
        os.getenv(name, str(default))
    )


# ------------------------------------------------------------
# Frozen MAP-GRHE parameters.
#
# These are the calibrated IITD development values from the
# research pipeline (FROZEN_* in the notebook, mirrored in
# map_grhe_runtime.py). Changing any of them invalidates the
# certification, so they are not environment-tunable.
# ------------------------------------------------------------

NUM_NODES = 32
NODE_DIM = 512
NODES_PER_SECTOR = 8
NUM_SECTORS = NUM_NODES // NODES_PER_SECTOR

MAX_SHIFT = 2

FINAL_THRESHOLD = 0.7453157901763916

NODE_WEIGHT = 0.8
EDGE_WEIGHT = 1.0 - NODE_WEIGHT

RADIAL_RES = 64
ANGULAR_RES = 512

GRAPH_LAYER_NAME = "layer4.0.conv2"


# ------------------------------------------------------------
# Precision ladder
# ------------------------------------------------------------

CANDIDATE_SCALES = [
    int(value)
    for value in os.getenv(
        "MAP_GRHE_CANDIDATE_SCALES",
        "512,1024,2048,4096,8192"
    ).split(",")
    if value.strip()
]

# A template can only be matched against a query encrypted at
# the same precision, so enrollment covers every rung the
# verifier is allowed to escalate to.
ENROLL_SCALES = CANDIDATE_SCALES


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

ARTIFACT_ROOT = Path(
    os.getenv("MAP_GRHE_ARTIFACT_ROOT", "/artifacts")
)

PUBLIC_CONTEXT_DIR = ARTIFACT_ROOT / "public"

MODEL_DIR = Path(
    os.getenv("MAP_GRHE_MODEL_DIR", "/models")
)

ARCIRIS_WEIGHTS = Path(
    os.getenv(
        "MAP_GRHE_ARCIRIS_WEIGHTS",
        str(MODEL_DIR / "ResNet100_154000.pt")
    )
)

ARCIRIS_CODE_DIR = Path(
    os.getenv(
        "MAP_GRHE_ARCIRIS_CODE",
        str(MODEL_DIR / "ArcIris")
    )
)

# Enrollment magnitude store. Holds per-scale L1 magnitudes of
# the enrolled graph, not descriptors: see enrollment_store.py.
ENROLLMENT_STORE = Path(
    os.getenv(
        "MAP_GRHE_ENROLLMENT_STORE",
        "/state/enrollments.json"
    )
)


# ------------------------------------------------------------
# Downstream services
# ------------------------------------------------------------

MATCHER_URL = os.getenv(
    "MATCHER_URL",
    "http://matcher:8000"
)

DECISION_URL = os.getenv(
    "DECISION_URL",
    "http://decision:8001"
)

MATCHER_API_KEY = os.getenv("MATCHER_API_KEY", "")
DECISION_API_KEY = os.getenv("DECISION_API_KEY", "")

# The outer, public-facing key. Deliberately distinct from the
# two internal keys above; a client-agent caller never sees
# those.
CLIENT_API_KEY = os.getenv("CLIENT_API_KEY", "")

DECISION_CLIENT_ID = os.getenv(
    "DECISION_CLIENT_ID",
    "map-grhe-client-agent"
)

HTTP_TIMEOUT = _float("MAP_GRHE_HTTP_TIMEOUT", 600.0)


# ------------------------------------------------------------
# Outer rate limiting, mirroring decision_api.py's shape
# ------------------------------------------------------------

MAX_REQUESTS_PER_CLIENT = _int(
    "MAX_CLIENT_REQUESTS",
    500
)


# ------------------------------------------------------------
# Capture quality gates for the face/eye crop stage
# ------------------------------------------------------------

EYE_CROP_WIDTH = 320
EYE_CROP_HEIGHT = 240

# Eye-crop window as a multiple of the interocular distance. An
# iris spans roughly 0.22 of that distance, so 0.5 puts it at
# about 70px radius once resampled to 320x240 - inside the
# 45-120px band segment_iris_v2 searches.
EYE_CROP_SCALE = _float("MAP_GRHE_EYE_CROP_SCALE", 0.5)

# Below this the iris carries too little real texture to
# segment, however much the crop is upscaled. 140px between the
# eyes is about a 31px iris; ISO/IEC 19794-6 wants 100px+ of
# iris, which needs the face to fill the frame.
MIN_INTEROCULAR_PX = _float("MAP_GRHE_MIN_INTEROCULAR", 140.0)

YUNET_MODEL = Path(
    os.getenv(
        "MAP_GRHE_YUNET_MODEL",
        str(MODEL_DIR / "face_detection_yunet_2023mar.onnx")
    )
)

# A missed face is the worst failure mode here: the operator gets
# "no face found" on a frame where their face is plainly visible.
# A marginal detection instead flows on to the eye and focus
# gates, which fail with something actionable.
YUNET_SCORE_THRESHOLD = _float(
    "MAP_GRHE_YUNET_SCORE",
    0.45
)

# An iris spans about this fraction of the interocular distance.
# Used both to estimate capture quality and to predict where the
# iris must land in a face-path crop.
IRIS_DIAMETER_RATIO = _float("MAP_GRHE_IRIS_RATIO", 0.22)

# How far the prior-constrained search may stray from the
# predicted iris centre and radius in a face-path crop.
# YuNet's landmark is the centre of the eye OPENING, not of the
# iris. Off-axis gaze slides the iris within the opening, so the
# search has to reach well beyond the landmark: a 24px box was
# being hit at its boundary on real captures.
PRIOR_CENTRE_TOLERANCE = _int("MAP_GRHE_PRIOR_CENTRE_TOL", 48)
PRIOR_RADIUS_TOLERANCE = _float("MAP_GRHE_PRIOR_RADIUS_TOL", 0.38)

# Minimum radial-gradient strength, in grey levels, for a
# boundary to count as found rather than guessed.
# How far segment_iris_v2's answer may sit from the face-crop
# geometric prior before it is rejected as a mislock and the
# prior-constrained search takes over.
V2_CENTRE_TOLERANCE = _float("MAP_GRHE_V2_CENTRE_TOL", 45.0)
V2_RADIUS_TOLERANCE = _float("MAP_GRHE_V2_RADIUS_TOL", 0.45)

PRIOR_MIN_IRIS_CONTRAST = _float("MAP_GRHE_MIN_IRIS_EDGE", 1.2)
PRIOR_MIN_PUPIL_CONTRAST = _float("MAP_GRHE_MIN_PUPIL_EDGE", 0.8)

MIN_EYE_WIDTH_PX = _int("MAP_GRHE_MIN_EYE_WIDTH", 60)

# How per-eye verdicts combine into one answer.
#
#   "all" - certified only when every eye compared agrees.
#           Disagreement is reported as UNCERTAIN rather than
#           broken by picking a side. Two irises are independent
#           biometrics, so agreement across both is much stronger
#           evidence than either alone.
#   "any" - certified ACCEPT if any single eye certifies ACCEPT.
#           Easier on the user, correspondingly weaker.
FUSION_RULE = os.getenv("MAP_GRHE_FUSION_RULE", "all").lower()
# Hard floor: only degenerate frames (lens cap, black frame,
# flat smear) fail. Measured on the raw crop at native
# resolution. The previous value of 40 was invented, and it
# rejected perfectly sharp captures whose crop happened to be a
# size that scored below it.
MIN_BLUR_VARIANCE = _float("MAP_GRHE_MIN_BLUR_VARIANCE", 20.0)

# Advisory only - reported, never enforced.
SOFT_BLUR_VARIANCE = _float("MAP_GRHE_SOFT_BLUR_VARIANCE", 200.0)
MIN_MEAN_INTENSITY = _float("MAP_GRHE_MIN_MEAN_INTENSITY", 30.0)
MAX_MEAN_INTENSITY = _float("MAP_GRHE_MAX_MEAN_INTENSITY", 225.0)

MAX_UPLOAD_BYTES = _int(
    "MAP_GRHE_MAX_UPLOAD_BYTES",
    12 * 1024 * 1024
)


# ------------------------------------------------------------
# Event stream
# ------------------------------------------------------------

EVENT_STREAM_TTL_SECONDS = _float(
    "MAP_GRHE_EVENT_TTL",
    900.0
)

EVENT_KEEPALIVE_SECONDS = _float(
    "MAP_GRHE_EVENT_KEEPALIVE",
    15.0
)
