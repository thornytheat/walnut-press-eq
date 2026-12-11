FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY src/ /app/src/
COPY tests ./tests
COPY config/ /app/config/

RUN mkdir -p /app/data

EXPOSE 8080

CMD ["python3", "-m", "walnut_press_eq", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/press_archive.sqlite3"]
