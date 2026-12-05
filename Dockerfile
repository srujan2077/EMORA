# EMORA backend — build from the repository root:
#   docker build -t <acr>/emora-backend:latest -f Dockerfile .
#
# The serving artifacts are baked in because Container Apps gives the container
# no writable persistent volume and a cold-start download of the encoders would
# exceed the startup probe budget. Only the serving subset is copied: the sealed
# Mark 3 test split (data/processed/mark3_temporal/test_windows.pt) is never part
# of the build context.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EMORA_CORS_ORIGINS=* \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TRANSFORMERS_VERBOSITY=error

WORKDIR /app

# ffmpeg decodes uploaded audio/video at runtime; git is required because
# mmsdk is installed from a pinned git commit.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# mmsdk installs from a git checkout whose setup.py imports pkg_resources,
# so it needs an older setuptools reachable from the build (--no-build-isolation).
RUN pip install --no-cache-dir "setuptools<81" wheel

# Prefer the CPU wheels: the default PyPI builds ship CUDA and are several GB larger.
# torchvision is required at runtime by the ViT image processor (AutoImageProcessor).
RUN pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    || pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0

COPY requirements-mlops.txt requirements-ci.txt ./
RUN pip install --no-cache-dir --no-build-isolation -r requirements-ci.txt "uvicorn[standard]"

# Pre-download the frozen encoder backbones so startup never hits the network.
RUN python - <<'PY'
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer

for name, loader in (
    ("microsoft/deberta-v3-base", AutoTokenizer),
    ("microsoft/deberta-v3-base", AutoModel),
    ("facebook/wav2vec2-base-960h", AutoProcessor),
    ("facebook/wav2vec2-base-960h", AutoModel),
    ("google/vit-base-patch16-224-in21k", AutoImageProcessor),
    ("google/vit-base-patch16-224-in21k", AutoModel),
):
    loader.from_pretrained(name)
    print(f"cached {name} via {loader.__name__}")
PY

COPY api ./api
COPY src ./src
COPY scripts ./scripts
# The serving API imports emora.protection (sealed-split guard).
COPY emora ./emora
# Frozen serving thresholds (configs/mark3_serving_thresholds.json).
COPY configs ./configs
# Pinned baseline pin, read by the guard's error message and pin helpers.
COPY audit-results/baseline_pin ./audit-results/baseline_pin

# Serving checkpoints: Mark 1 + Mark 2 single models and the frozen 5-seed Mark 3 ensemble.
COPY checkpoints/mark1_best.pt ./checkpoints/mark1_best.pt
COPY checkpoints/mark2_best.pt ./checkpoints/mark2_best.pt
COPY checkpoints/mark2_thresholds.json ./checkpoints/mark2_thresholds.json
COPY checkpoints/mark3_step3/multiseed_20261027 ./checkpoints/mark3_step3/multiseed_20261027

# data/processed is intentionally NOT shipped: the local aligned_mark1 set is
# missing COVAREP_aligned.csd, so api.main.load_dataset() rejects it as
# incomplete and /samples and /predict stay 503 with or without the files.

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/live')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
