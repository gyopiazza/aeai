FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY schemas ./schemas
COPY data ./data
COPY docs ./docs

# CPU wheel so the image runs on machines without an NVIDIA driver, including Docker Desktop on macOS.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[train]"

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "aeai.train", "--config", "configs/train.toml"]
