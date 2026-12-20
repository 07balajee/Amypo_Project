FROM python:3.11-slim
WORKDIR /srv

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir ".[router]"

COPY config.yaml ./
# Simulator traces, remote-tier pricing/quota, and the complexity training set (read through the
# data adapter; paths come from config.yaml). ~0.6 MB.
COPY data/synthetic ./data/synthetic
# Train the complexity classifier at build time so it matches this image's scikit-learn.
# Import via `app.router.complexity` (not `-m`, which pickles classes under `__main__`).
RUN python -c "from app.router.complexity import main; main()"

ENV GATEWAY__USE_MOCK=false
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/api/v1/health').status_code==200 else 1)"

CMD ["uvicorn", "app.router.api:app", "--host", "0.0.0.0", "--port", "8000"]
