FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM python:3.12.16-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    LOKY_MAX_CPU_COUNT=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    IOTESC_ROOT=/app

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY configs/ ./configs/

# exactly the versions of uv.lock, installed as a normal (not editable) package
RUN uv sync --locked --no-dev --no-editable \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin analysis \
 && mkdir -p /app/datasets /app/results /output && chown analysis /output

ENV PATH="/app/.venv/bin:$PATH"
USER analysis

CMD ["python", "--version"]
