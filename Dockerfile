FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
# The app user cannot write here, so without this every start compiles the libraries again.
ENV UV_COMPILE_BYTECODE=1
# "--extra ui" alone is a smaller image that can serve only an index built with `--embedder hash`.
ARG EXTRAS="--extra ui --extra embed"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}

COPY README.md LICENSE ./
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev ${EXTRAS}

RUN useradd --uid 10001 --create-home app \
    && mkdir -p data/accounts index logs results models \
    && chown app data data/accounts logs models
USER app

# The venv directly: "uv run" would sync again at start-up.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HOME=/app/models

EXPOSE 8000
# Long start period: the first start downloads the embedding model before it reports ready.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"

# One worker: the login throttle and the audit log lock live in the process.
CMD ["uvicorn", "docintel.api:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-proxy-headers"]
