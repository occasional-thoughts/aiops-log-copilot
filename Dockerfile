# The service with its trained models and scores. Run these first:
#   python scripts/prepare.py && python scripts/run_sequence.py && python scripts/build_artifacts.py
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-service.txt .
# The service does not need PyTorch: the sequence model's scores are precomputed, so only LightGBM, pandas,
# scikit-learn and FastAPI are installed.
RUN pip install --no-cache-dir -r requirements-service.txt
COPY src src
COPY models/lgbm.txt models/detector.json models/
COPY data/events.parquet data/meta.json data/scores.parquet data/nodes.parquet data/machines.json data/incidents.json data/
RUN useradd --create-home app
USER app
ENV PYTHONPATH=src AIOPS_DATA=/app/data OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 8300
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8300/api/health', timeout=30)"
CMD ["uvicorn", "aiops.api:app", "--host", "0.0.0.0", "--port", "8300"]
