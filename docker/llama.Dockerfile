# llama.cpp server with one GGUF model baked in at build time (CLAUDE.md §1.2: weights are downloaded
# ONLY here, never at runtime). One Dockerfile serves all four model containers; docker-compose.yml
# passes the model via build args and the server flags via `command`.
#
# Everything is pinned: the server image by digest, the model by Hugging Face commit + SHA-256, so a
# rebuild can't silently pick up a different model or server version.

# llama.cpp build 11151 (commit bd4f514db); has --embedding/--pooling, --rerank, --metrics.
ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server@sha256:fffcc1af1105bafc713a47b6680fb7cf5856ed43ea2e9e8bca5a62bbd6365edf
FROM ${LLAMA_IMAGE}

ARG MODEL_REPO
ARG MODEL_REVISION
ARG MODEL_FILE
ARG MODEL_SHA256

# HTTP/1.1 + retry on any error: long parallel HTTP/2 downloads from Hugging Face can be reset
# mid-stream (curl exit 92). The checksum below still guarantees the exact file.
RUN test -n "$MODEL_REPO" -a -n "$MODEL_REVISION" -a -n "$MODEL_FILE" -a -n "$MODEL_SHA256" \
    && mkdir -p /models \
    && curl -fL --http1.1 --retry 8 --retry-all-errors --retry-delay 5 -o /models/model.gguf \
        "https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/${MODEL_FILE}" \
    && echo "${MODEL_SHA256}  /models/model.gguf" | sha256sum -c -

LABEL org.amypo.model.repo="${MODEL_REPO}" \
      org.amypo.model.revision="${MODEL_REVISION}" \
      org.amypo.model.file="${MODEL_FILE}"

# The base image's entrypoint is /app/llama-server; compose supplies -m /models/model.gguf + flags.
# PORT is set per service so the healthcheck hits the right port.
ENV PORT=8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=10 \
    CMD curl -fs "http://localhost:${PORT}/health" || exit 1
