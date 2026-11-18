FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv

WORKDIR /app
# the environment lives outside /app, so mounting the repo there never hides it
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH"

# dependencies first: these layers are rebuilt only when pyproject.toml or uv.lock changes
COPY pyproject.toml uv.lock ./


# --- tools: everything needed to build data, train, test and operate. The repo is mounted at /app.
FROM base AS tools
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /app
RUN uv sync --locked --no-install-project
CMD ["bash"]


# --- mlflow: the tracking server and model registry (full MLflow, with its UI)
FROM base AS mlflow
RUN uv sync --locked --no-default-groups --group server --no-install-project
EXPOSE 5000


# --- api: the serving image, built in two stages so uv itself stays out of it
FROM base AS api-build
RUN uv sync --locked --no-default-groups --no-install-project

FROM python:3.12-slim AS api
WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH"
COPY --from=api-build /opt/venv /opt/venv
COPY params.yaml .
COPY taxi/ taxi/

EXPOSE 8000
CMD ["uvicorn", "taxi.app:app", "--host", "0.0.0.0", "--port", "8000"]
