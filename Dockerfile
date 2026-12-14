# One image for both services: the prediction API (default command) and the web interface
# (run with the command given at the end of this file). Built and run the same way locally and on Render.

# --- Stage 1: download the deployed models, listed in deployed_models.txt, from their GitHub releases ---
# (not in the repository: too large). Each model <name> comes from release model-<name>, asset <name>.zip.
# The build fails if a listed model cannot be downloaded.
FROM python:3.12-slim AS models
COPY deployed_models.txt scripts/download_models.py /tmp/
RUN python /tmp/download_models.py /tmp/deployed_models.txt /models

# --- Stage 2: the application ---
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    HF_HUB_OFFLINE=1 \
    PORT=8000

WORKDIR /app

# Dependencies first (cached layer), exactly as pinned in uv.lock, without the dev group (Jupyter, pytest)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev

COPY --from=models /models ./models

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
# Render gives the port to listen on in $PORT. SERVICE=api (default): the prediction API; SERVICE=ui: the web interface,
# which reads the API's address from API_URL. Started from /app so Streamlit finds .streamlit/config.toml.
ENV SERVICE=api
CMD if [ "$SERVICE" = "ui" ]; then \
        exec streamlit run src/tag_ui/app.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true; \
    else \
        exec uvicorn tag_api.main:app --host 0.0.0.0 --port "$PORT"; \
    fi
