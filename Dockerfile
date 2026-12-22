FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
# Add "--extra embed" when the index was built with a sentence-transformers model.
ARG EXTRAS="--extra ui"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}

COPY README.md LICENSE ./
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev ${EXTRAS}

RUN useradd --uid 10001 --create-home app \
    && mkdir -p data/accounts index logs results \
    && chown app data data/accounts logs
USER app

# The venv directly: "uv run" would sync again at start-up.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

# One worker: the login throttle and the audit log lock live in the process.
CMD ["uvicorn", "docintel.api:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-proxy-headers"]
