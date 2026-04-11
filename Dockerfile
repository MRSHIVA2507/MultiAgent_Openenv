FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for curl (used in HEALTHCHECK)
RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project
COPY . .

# Install the package in editable mode so grader paths resolve correctly
# This makes universal_openenv.envs.email_env.easy_email_grader importable from any directory
RUN pip install --no-cache-dir -e .

EXPOSE 7860

# Liveness check — validator uses GET /health
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
