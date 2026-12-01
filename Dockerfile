FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY map_grhe_runtime.py matcher_api.py decision_api.py ./
COPY test_e2e.py test_certification.py ./
COPY scripts ./scripts
