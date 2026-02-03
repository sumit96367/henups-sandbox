# ==============================================================================
# HENU LLM SANDBOX - Secure Docker Container (CPU/Light GPU)
# Base: Python 3.11 Slim
# Purpose: Isolated LLM runtime with HuggingFace, Ollama support
# ==============================================================================

FROM python:3.11-slim-bookworm AS base

# Build arguments
ARG DEBIAN_FRONTEND=noninteractive

# Labels
LABEL maintainer="HENU OS Team"
LABEL version="2.0.0"
LABEL description="LLM Sandbox with HuggingFace and Ollama support"

# ==============================================================================
# SECURITY: Create non-root user FIRST
# ==============================================================================
RUN groupadd --gid 1000 henu && \
    useradd --uid 1000 --gid henu --shell /bin/bash --create-home henu

# ==============================================================================
# SYSTEM DEPENDENCIES
# ==============================================================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    git \
    ca-certificates \
    gnupg \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# ==============================================================================
# PYTHON ENVIRONMENT
# ==============================================================================
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# ==============================================================================
# INSTALL CORE DEPENDENCIES
# ==============================================================================
COPY requirements.txt /tmp/requirements.txt

# Install base dependencies (skip GPU-specific packages)
RUN pip install --no-cache-dir \
    fastapi>=0.127.0 \
    uvicorn[standard]>=0.40.0 \
    pydantic>=2.12.5 \
    pydantic-settings>=2.12.0 \
    httpx>=0.28.1 \
    aiohttp>=3.13.3 \
    aiofiles>=25.1.0 \
    python-jose[cryptography]>=3.5.0 \
    passlib[bcrypt]>=1.7.4 \
    python-multipart>=0.0.21 \
    redis>=7.1.0 \
    slowapi>=0.1.9 \
    prometheus-client>=0.23.1 \
    structlog>=25.5.0 \
    python-json-logger>=4.0.0 \
    psutil>=7.2.1 \
    python-dotenv>=1.2.1 \
    tenacity>=9.1.2 \
    orjson>=3.11.5 \
    ollama>=0.6.1 \
    openai>=1.58.0

# Install PyTorch (CPU version - smaller)
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install HuggingFace Transformers
RUN pip install --no-cache-dir \
    transformers>=4.47.0 \
    accelerate>=1.2.0 \
    safetensors>=0.4.5 \
    sentencepiece \
    protobuf

# Note: vLLM requires CUDA GPU, skipping for CPU build
# For GPU support, use nvidia/cuda base image

# ==============================================================================
# OLLAMA INSTALLATION (Local LLM Runtime)
# ==============================================================================
RUN curl -fsSL https://ollama.com/install.sh | sh || \
    echo "Ollama installation skipped"

# ==============================================================================
# APPLICATION SETUP
# ==============================================================================
WORKDIR /sandbox

# Copy application code
COPY --chown=henu:henu . /sandbox/

# Create directories
RUN mkdir -p /sandbox/models /sandbox/models/huggingface /sandbox/logs && \
    chown -R henu:henu /sandbox/models /sandbox/logs

# Set HuggingFace cache directory
ENV HF_HOME=/sandbox/models/huggingface
ENV TRANSFORMERS_CACHE=/sandbox/models/huggingface

# ==============================================================================
# SECURITY HARDENING
# ==============================================================================
RUN chmod -R 555 /sandbox/api /sandbox/core /sandbox/runtimes /sandbox/security 2>/dev/null || true && \
    chmod -R 755 /sandbox/models /sandbox/logs

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=random \
    PIP_NO_CACHE_DIR=1

# ==============================================================================
# SWITCH TO NON-ROOT USER
# ==============================================================================
USER henu

# ==============================================================================
# HEALTH CHECK & RUN
# ==============================================================================
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "supervisor.py"]
