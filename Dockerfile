FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 ASWG_DATA_DIR=/data/processed ASWG_FRONTEND_DIR=/app/frontend
WORKDIR /app
COPY backend/pyproject.toml backend/pyproject.toml
COPY backend/src backend/src
RUN pip install --no-cache-dir ./backend && mkdir -p /data/processed /data/raw /data/jobs
COPY frontend frontend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "aswg.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
