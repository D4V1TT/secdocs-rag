FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home appuser
USER appuser

ENV SECDOCS_DATA_DIR=/app/data \
    SECDOCS_OLLAMA_URL=http://host.docker.internal:11434

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "secdocs_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]