# Build from the REPOSITORY ROOT so the shared training/ modules are in context:
#   docker build -f backend/Dockerfile -t hpa-api .
#   docker run -p 8000:8000 hpa-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    TORCH_THREADS=2 \
    OMP_NUM_THREADS=2

WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only the modules the API imports (no training data, no notebooks).
COPY training/__init__.py training/constants.py training/preprocess.py training/model.py training/gradcam.py training/
COPY backend/app app
COPY backend/models models

RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
