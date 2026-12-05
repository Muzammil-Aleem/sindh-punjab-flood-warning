# One image serves both the FastAPI inference service (default command) and the
# Streamlit UI (docker-compose / Render override the command).
FROM python:3.11.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BUNDLE_DIR=/app/serving \
    MODEL_PATH=/app/models/random_forest.joblib \
    PORT=8000

WORKDIR /app

COPY requirements-serve.lock .
RUN pip install -r requirements-serve.lock \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/models /app/logs \
    && chown app:app /app/logs

COPY --chown=app:app pyproject.toml params.yaml ./
COPY --chown=app:app .streamlit .streamlit
COPY --chown=app:app flood flood
COPY --chown=app:app serving serving
COPY --chown=app:app ui ui

USER app
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn flood.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
