FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/chroma_db

EXPOSE 5000

CMD ["sh", "-c", "if [ ! -f chroma_db/chroma.sqlite3 ]; then python ingest.py; fi && uvicorn app:app --host 0.0.0.0 --port 5000"]
