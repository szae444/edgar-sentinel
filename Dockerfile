FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EDGAR_DB_PATH=/app/data/processed/edgar_sentinel.db

COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals
COPY data/sample ./data/sample

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "edgar_sentinel.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
