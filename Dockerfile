FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
COPY data/*.parquet data/gogma.json data/
RUN uv sync --frozen --no-dev
# Hugging Face runs Spaces as user 1000
RUN useradd --uid 1000 --create-home user
USER user
EXPOSE 7860
CMD ["/app/.venv/bin/uvicorn", "MH_Wilds_tools.app:app", "--host", "0.0.0.0", "--port", "7860"]
