FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md openenv.yaml uv.lock ./
COPY email_triage_env ./email_triage_env
COPY server ./server
COPY baseline.py llm_baseline.py evaluate_agents.py train_reinforce.py train_grpo.py inference.py ./

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

ENV HOST=0.0.0.0
ENV PORT=7860
ENV WORKERS=2
ENV MAX_CONCURRENT_ENVS=100

EXPOSE 7860

CMD ["sh", "-c", "server"]
