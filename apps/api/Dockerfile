# Build from the repo root:  docker build -f apps/api/Dockerfile -t circuitsight-api .
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ngspice libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /srv
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra llm --extra heic

COPY alembic.ini ./alembic.ini
COPY apps/api ./apps/api
COPY mcp_servers ./mcp_servers
COPY config ./config
COPY prompts ./prompts
COPY training/class_map.yaml ./training/class_map.yaml
# trained weights are not in git: build from a checkout that has them
COPY models/yolo26n_circuits.onnx models/polarity_cnn.onnx models/polarity_cnn.json ./models/
COPY apps/api/start.sh ./start.sh

ENV PYTHONPATH=/srv/apps/api:/srv \
    ARTIFACT_DIR=/srv/data \
    DATABASE_URL=sqlite:////srv/data/circuitsight.db \
    CIRCUITSIGHT_LLM_CACHE=off \
    PATH=/srv/.venv/bin:$PATH
RUN useradd --create-home --uid 10001 app && mkdir -p /srv/data && chmod +x start.sh

EXPOSE 8000
CMD ["./start.sh"]
