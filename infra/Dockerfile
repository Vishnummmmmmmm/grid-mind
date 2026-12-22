FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd --system --uid 10001 --home /app gridmind
COPY pyproject.toml ./
COPY gridmind ./gridmind
# CPU-only torch keeps the image about 5 GB smaller. Training extras are needed only for the PPO controller.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 && pip install -e ".[train]"
COPY artifacts/*.pt artifacts/*.pkl artifacts/*.ubj artifacts/agent.zip artifacts/champion.json artifacts/manifest.json ./artifacts/
USER gridmind
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"]
CMD ["uvicorn", "gridmind.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
