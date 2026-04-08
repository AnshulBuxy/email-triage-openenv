---
title: Email Triage Openenv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# Email Triage OpenEnv 

Real-world OpenEnv environment for RL and LLM agents that triage enterprise support email queues with deterministic grading, reward shaping, and deployment-ready infrastructure.

## Hackathon requirement coverage

- Real-world simulation: customer support email triage (not a game)
- Full OpenEnv spec: typed action/observation/state, `step()`/`reset()`/`state()`
- Minimum 3 tasks: `easy`, `medium`, `hard` with deterministic graders
- Reward shaping: partial credit and penalties over trajectory
- Baseline inference script with reproducible scores
- LLM baseline using `OPENAI_API_KEY`
- Dockerized runtime for local + HF Spaces deployment
- Training pipelines: lightweight RL (`REINFORCE`) + GRPO scaffold for LLM fine-tuning

## Project structure

```text
.
├── email_triage_env/
│   ├── client.py
│   ├── graders.py
│   ├── models.py
│   ├── openenv_compat.py
│   ├── policy.py
│   ├── tasks.py
│   └── server/
│       ├── app.py
│       ├── environment.py
│       └── Dockerfile
├── artifacts/
├── configs/
│   └── grpo.json
├── baseline.py
├── llm_baseline.py
├── evaluate_agents.py
├── train_reinforce.py
├── train_grpo.py
├── Dockerfile
├── docker-compose.yml
├── openenv.yaml
├── HF_SPACE_README.md
└── run_stage2.ps1
```

## Environment API

### Action: `EmailTriageAction`

- `action_type`: `triage` | `ask_clarification` | `noop`
- `email_id`: target email id
- `label`: ticket class
- `team`: route destination
- `priority`: low/medium/high/critical
- `response_template`: response draft
- `notes`: policy metadata

### Observation: `EmailTriageObservation`

- `task_id`, `task_difficulty`
- `policy_hints`
- `inbox`, `current_email`
- `action_history`
- `reward`, `done`
- `remaining_steps`

### State: `EmailTriageState`

- `episode_id`, `step_count`
- `resolved_emails`, `clarification_requests`
- `current_email_index`, `total_emails`
- `score` in range `0.0..1.0`

## Reward shaping

Per-triage reward:

- label match: `0.4`
- team match: `0.3`
- priority match: `0.2`
- response keyword coverage: `0.1`

Penalties and step signals:

- missing required clarification: `-0.25` (clipped to non-negative score)
- useful clarification request: `+0.1`
- unnecessary clarification: `-0.05`
- wrong email id: `-0.1`
- unknown action type: `-0.05`

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .

# Deterministic baseline
.\.venv\Scripts\python.exe baseline.py --seed 7 --output artifacts/baseline_scores.json

# Start API server
.\.venv\Scripts\python.exe -m uvicorn email_triage_env.server.app:app --host 127.0.0.1 --port 8000
```

Open: `http://127.0.0.1:8000/docs`

## Stage-2 scripts

### 1) Rule baseline

```powershell
python baseline.py --seed 7 --output artifacts/baseline_scores.json
```

### 2) LLM baseline (OpenAI or Gemini)

If provider key is set, uses LLM decisions. If missing, safely falls back to heuristic policy.

```powershell
setx OPENAI_API_KEY "your_key_here"
python llm_baseline.py --provider openai --seed 7 --model gpt-4o-mini --output artifacts/llm_baseline_scores.json

# Gemini Flash Lite option
setx GEMINI_API_KEY "your_key_here"
python llm_baseline.py --provider gemini --seed 7 --model gemini-2.0-flash-lite --output artifacts/llm_baseline_scores.json
```

### 3) Agent comparison report

```powershell
python evaluate_agents.py --provider openai --seed 7 --llm-model gpt-4o-mini --output artifacts/agent_comparison.json

# or Gemini
python evaluate_agents.py --provider gemini --seed 7 --llm-model gemini-2.0-flash-lite --output artifacts/agent_comparison.json
```

### 4) Lightweight RL training (CPU-friendly)

```powershell
python train_reinforce.py --episodes 120 --seed 7 --learning-rate 0.03 --output artifacts/reinforce_training_report.json
```

### 5) GRPO scaffold (GPU path)

Install training extras:

```powershell
python -m pip install -e ".[train]"
```

Run GRPO script:

```powershell
python train_grpo.py --model Qwen/Qwen2.5-1.5B-Instruct --output-dir artifacts/grpo-email-triage --dataset-size 256 --epochs 1
```

## Docker and deployment

### Local Docker

```powershell
docker build -t email-triage-openenv:stage2 .
docker run -p 7860:7860 email-triage-openenv:stage2
```

### Docker Compose

```powershell
docker compose up --build
```

### Hugging Face Spaces

Detailed steps are in `HF_SPACE_README.md`.

## One-command Stage-2 pipeline

```powershell
powershell -ExecutionPolicy Bypass -File .\run_stage2.ps1
```

This runs install, deterministic baseline, LLM baseline, lightweight RL training, and comparison report generation.

## Recommended submission artifacts

- `artifacts/baseline_scores.json`
- `artifacts/llm_baseline_scores.json`
- `artifacts/reinforce_training_report.json`
- `artifacts/agent_comparison.json`
- HF Space URL
- Docker run proof and endpoint screenshots (`/health`, `/docs`)
