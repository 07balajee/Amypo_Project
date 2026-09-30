FROM python:3.11-slim
WORKDIR /srv

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir ".[router]"

COPY config.yaml ./
# Simulator traces + remote-tier pricing/quota (paths come from config.yaml).
COPY data/synthetic/scenarios ./data/synthetic/scenarios
COPY data/synthetic/pricing.yaml ./data/synthetic/pricing.yaml

ENV GATEWAY__USE_MOCK=false
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/api/v1/health').status_code==200 else 1)"

CMD ["uvicorn", "app.router.api:app", "--host", "0.0.0.0", "--port", "8000"]
