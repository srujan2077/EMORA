# EMORA backend — build from the repository root:
#   az acr build --registry <acr> --image emora-backend:latest -f Dockerfile .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EMORA_CORS_ORIGINS=*

WORKDIR /app

# ffmpeg decodes uploaded audio/video at runtime; git is required because
# mmsdk is installed from a pinned git commit.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# mmsdk installs from a git checkout whose setup.py imports pkg_resources,
# so it needs an older setuptools reachable from the build (--no-build-isolation).
RUN pip install --no-cache-dir "setuptools<81" wheel

# Prefer the CPU wheel: the default PyPI build ships CUDA and is several GB larger.
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    || pip install --no-cache-dir torch==2.14.0

COPY requirements-mlops.txt requirements-ci.txt ./
RUN pip install --no-cache-dir --no-build-isolation -r requirements-ci.txt "uvicorn[standard]"

COPY api ./api
COPY src ./src
COPY scripts ./scripts

# Checkpoints, reports and processed data are external runtime mounts.
RUN mkdir -p /models /reports

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/live')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
