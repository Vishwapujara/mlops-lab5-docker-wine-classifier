# syntax=docker/dockerfile:1.7
#
# Stages:  base -> trainer (TensorFlow, trains + quality gate, never shipped)
#                -> runtime-deps (serving virtualenv)
#                -> app (the shipped image) -> test (runs the API tests at build time)
#                                          -> serving (default target)
#
#   docker build -t wine-classifier .                 # trains, tests nothing, builds `serving`
#   docker build --target test .                      # also runs the API tests inside the image
#   docker build --build-arg MIN_ACCURACY=0.999 .     # quality gate fails -> no image

ARG PYTHON_VERSION=3.13

# ---------- base: slim Python + an unprivileged user ----------
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app

# ---------- trainer: full TensorFlow, train + export + quality gate ----------
FROM base AS trainer
COPY requirements/train.txt /tmp/requirements.txt
# BuildKit cache mount: wheels are cached between builds but never stored in a layer.
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements.txt
COPY src/schema.py src/train.py ./
ARG MIN_ACCURACY=0.9
ARG EPOCHS=150
ARG SEED=42
ARG MODEL_VERSION=dev
RUN OUTPUT_DIR=/artifacts MIN_ACCURACY=${MIN_ACCURACY} EPOCHS=${EPOCHS} SEED=${SEED} \
    MODEL_VERSION=${MODEL_VERSION} python train.py

# ---------- runtime-deps: serving packages in a virtualenv ----------
FROM base AS runtime-deps
COPY requirements/serve.txt /tmp/requirements.txt
# The venv has no pip of its own (-13 MB, and no package installer in the running container);
# the base image's pip installs into it with --python.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m venv --without-pip /opt/venv && \
    pip --python /opt/venv/bin/python install -r /tmp/requirements.txt

# ---------- app: the image that ships (no TensorFlow, no compilers, not root) ----------
FROM base AS app
ARG MODEL_VERSION=dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=unknown
LABEL org.opencontainers.image.title="wine-classifier" \
      org.opencontainers.image.description="Wine cultivar classifier API (FastAPI + LiteRT)" \
      org.opencontainers.image.version="${MODEL_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source="https://github.com/Vishwapujara/mlops-lab5-docker-wine-classifier"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    MODEL_DIR=/app/model \
    APP_VERSION=${MODEL_VERSION}
COPY --from=runtime-deps /opt/venv /opt/venv
COPY src/schema.py src/schema.py
COPY src/app src/app
COPY --from=trainer /artifacts model
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# ---------- test: the shipped image + pytest; the build fails if a test fails ----------
FROM app AS test
USER root
COPY requirements/dev.txt requirements/serve.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    /usr/local/bin/pip --python /opt/venv/bin/python install -r /tmp/dev.txt
COPY pytest.ini ./
COPY tests tests
USER app
RUN python -m pytest -q -p no:cacheprovider tests/test_api.py

# ---------- serving: default target (last stage) ----------
FROM app AS serving
