FROM mambaorg/micromamba:2.10.0-ubuntu24.04

ARG MAMBA_DOCKERFILE_ACTIVATE=1

# Install conda dependencies into the base environment first for layer caching.
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba clean --all --yes \
    && rm -f /tmp/environment.yml

# Ensure runtime working directory exists and is writable by the non-root user.
USER root
RUN mkdir -p /app && chown "$MAMBA_USER:$MAMBA_USER" /app
USER $MAMBA_USER

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# Copy only runtime application and pipeline code.
COPY --chown=$MAMBA_USER:$MAMBA_USER src/ ./src/
COPY --chown=$MAMBA_USER:$MAMBA_USER scripts/run_pipeline.py ./scripts/run_pipeline.py
COPY --chown=$MAMBA_USER:$MAMBA_USER app.py ./app.py

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD "$MAMBA_ROOT_PREFIX/bin/python" -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
