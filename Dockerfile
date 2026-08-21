FROM python:3.11-slim

ARG TORCH_VERSION=2.5.1
ARG TORCHVISION_VERSION=0.20.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TMPDIR=/app/data/uploads/.runtime/tmp

WORKDIR /app

COPY pyproject.toml README.md ./

RUN python -m pip install \
      --retries 5 \
      --timeout 120 \
      --index-url https://mirrors.aliyun.com/pypi/simple \
      "setuptools>=68" \
      "numpy==1.26.4" \
      "opencv-python-headless==4.11.0.86" \
      "fastapi>=0.115,<1" \
      "python-multipart>=0.0.9,<1" \
      "uvicorn[standard]>=0.30,<1" \
      "sqlalchemy>=2.0,<3" \
      "psycopg[binary]>=3.1,<4" \
      "redis>=5,<7" \
      "boto3>=1.34,<2" \
      filelock \
      typing-extensions \
      networkx \
      jinja2 \
      fsspec \
      "sympy==1.13.1" \
      pillow \
    && python -m pip install \
      --retries 5 \
      --timeout 120 \
      --index-url "${TORCH_INDEX_URL}" \
      "torch==${TORCH_VERSION}" \
      "torchvision==${TORCHVISION_VERSION}"

COPY src ./src

RUN python -m pip install --no-deps --no-build-isolation .

RUN groupadd --system --gid 10001 sop \
    && useradd --system --uid 10001 --gid sop --home-dir /nonexistent sop \
    && mkdir -p \
      /app/configs \
      /app/runs/smoke \
      /app/data/uploads/.runtime/tmp \
      /app/data/artifacts \
      /app/work \
      /app/.cache/torch \
    && chown -R sop:sop /app/data /app/work /app/.cache

USER sop:sop

EXPOSE 18080

HEALTHCHECK --interval=10s --timeout=3s --start-period=45s --retries=5 \
  CMD ["python", "-c", "import json,urllib.request; data=json.load(urllib.request.urlopen('http://127.0.0.1:18080/health', timeout=2)); raise SystemExit(0 if data.get('ready') else 1)"]

CMD ["python", "-m", "sop_benchmark", "serve", "--config", "configs/smoke.json", "--checkpoint", "runs/smoke/checkpoint.pt", "--sop", "configs/sop_example.json", "--host", "0.0.0.0", "--port", "18080", "--project-root", "/app", "--upload-dir", "data/uploads"]
