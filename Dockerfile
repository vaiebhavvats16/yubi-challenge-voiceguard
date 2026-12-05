# Pinned base image: Python 3.13 on Debian bookworm.
FROM python:3.13.1-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock && pip check

COPY config ./config
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY pyproject.toml ./
# Train and cache the semantic model at build time (deterministic, ~1s).
RUN python -m voiceguard train

# Default: full end-to-end evaluation + benchmark + reports.
# Exit code is non-zero if a safety gate fails (--strict).
CMD ["python", "-m", "voiceguard", "run", "--strict", "--out", "/app/reports"]
