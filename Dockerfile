FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
    && pip install -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY ui ./ui
COPY data/orders.json ./data/orders.json
COPY data/documents ./data/documents
COPY data/eval/questions.json ./data/eval/questions.json
COPY data/eval/results ./data/eval/results
COPY docs ./docs

ENV CHROMA_DIR=/state/chroma \
    SQLITE_PATH=/state/resolveai.db \
    API_BASE_URL=http://api:8000 \
    HF_HOME=/state/hf

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
