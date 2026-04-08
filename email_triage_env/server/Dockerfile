FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md openenv.yaml ./
COPY email_triage_env ./email_triage_env

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

ENV HOST=0.0.0.0
ENV PORT=8000
ENV WORKERS=2
ENV MAX_CONCURRENT_ENVS=100

EXPOSE 8000

CMD ["sh", "-c", "uvicorn email_triage_env.server.app:app --host ${HOST} --port ${PORT} --workers ${WORKERS}"]
