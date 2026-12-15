# Render (Docker runtime): one container, API on 127.0.0.1:8000 and the Streamlit UI on Render's public $PORT.
FROM python:3.11-slim
ENV MEDVISION_HOME=/app MEDVISION_API=http://127.0.0.1:8000 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY . .
RUN mkdir -p data/uploads data/reporting
EXPOSE 10000
CMD ["sh", "-c", "uvicorn medvision.api.main:app --host 127.0.0.1 --port 8000 & exec streamlit run app/streamlit_app.py --server.port ${PORT:-10000} --server.address 0.0.0.0 --server.headless true --server.enableXsrfProtection false --server.enableCORS false"]
