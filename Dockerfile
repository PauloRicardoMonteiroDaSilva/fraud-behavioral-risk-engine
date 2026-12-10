FROM python:3.11-slim AS builder

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

FROM python:3.11-slim AS runtime

RUN groupadd --gid 1001 fraudgroup && \
    useradd --uid 1001 --gid fraudgroup --shell /usr/sbin/nologin --create-home frauduser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ src/
COPY artifacts/ artifacts/

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FRAUD_ENV=production

RUN chown -R frauduser:fraudgroup /app
USER frauduser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "fraud_engine.api:app", "--host", "0.0.0.0", "--port", "8000"]