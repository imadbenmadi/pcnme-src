# One image for every PCNME testbed role (zone, car, cloud, wan-gw, runner); the role is chosen by the command.
# system-design 15.4. Built and used from milestone M9.
FROM python:3.12-slim

# iproute2: tc netem shaping and static routes (system-design 15.4); procps for sysctl checks.
RUN apt-get update \
 && apt-get install -y --no-install-recommends iproute2 procps \
 && rm -rf /var/lib/apt/lists/*

# uv at the version pinned in pyproject.toml ([tool.uv] required-version); installs exactly uv.lock (PLAN M0.4).
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

WORKDIR /app
# ml: CPU-only torch on Linux (uv.lock), so the learning methods run in the zone containers (Q54).
# Dependencies first, so the layer is cached until uv.lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --extra testbed --extra ml
COPY src ./src
COPY config ./config
RUN uv sync --locked --extra testbed --extra ml

COPY docker/net-setup.sh /usr/local/bin/net-setup.sh
RUN sed -i 's/\r$//' /usr/local/bin/net-setup.sh && chmod +x /usr/local/bin/net-setup.sh   # CRLF from a Windows checkout

# The venv's python first, so compose's `python -m pcnme.testbed.<role>` runs with the locked libraries.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONUTF8=1
ENTRYPOINT ["/usr/local/bin/net-setup.sh"]
