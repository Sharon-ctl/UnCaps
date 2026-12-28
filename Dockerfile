FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --system uncaps && useradd --system --gid uncaps --home-dir /app --create-home uncaps

WORKDIR /app
RUN mkdir -p /app/data && chown uncaps:uncaps /app/data

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir .

USER uncaps

CMD ["python", "-m", "uncaps"]
