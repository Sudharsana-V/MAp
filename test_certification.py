from map_grhe_runtime import certify_maximum_score

THRESHOLD = 0.7453157901763916
BOUND = 0.002002398855984211

cases = {
    "ACCEPT": [
        {"shift": 0, "score": 0.7480},
        {"shift": -1, "score": 0.7000},
    ],
    "UNCERTAIN": [
        {"shift": 0, "score": THRESHOLD},
        {"shift": -1, "score": 0.7000},
    ],
    "REJECT": [
        {"shift": 0, "score": 0.7420},
        {"shift": -1, "score": 0.7000},
    ],
}

expected = {
    "ACCEPT": ("ACCEPT", True),
    "UNCERTAIN": ("UNCERTAIN", False),
    "REJECT": ("REJECT", True),
}

for name, scores in cases.items():
    result = certify_maximum_score(scores, THRESHOLD, BOUND)
    actual = (result["decision"], result["certified"])
    print(f"{name}: {actual}")
    assert actual == expected[name], f"{name} failed: {result}"

print("\nCERTIFICATION TEST: PASS")
