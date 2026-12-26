# Multi-stage production image (non-root user)
FROM python:3.12-slim AS builder

ARG WITH_PDF_OCR=false
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libmagic1 \
    && if [ "$WITH_PDF_OCR" = "true" ]; then \
         apt-get install -y --no-install-recommends poppler-utils tesseract-ocr; \
       fi \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt \
    && if [ "$WITH_PDF_OCR" = "true" ]; then pip install --prefix=/install "unstructured[pdf]>=0.27.40"; fi

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 FASTEMBED_CACHE_PATH=/app/.cache/fastembed

RUN apt-get update && apt-get install -y --no-install-recommends libmagic1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app
COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser ui ./ui
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser evals ./evals
RUN mkdir -p /app/.cache/fastembed && chown -R appuser:appuser /app/.cache

USER appuser
EXPOSE 8000 8501
CMD ["uvicorn", "src.api.app_entry:app", "--host", "0.0.0.0", "--port", "8000"]
