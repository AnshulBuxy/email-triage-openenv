---
title: Email Triage Openenv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# Email Triage OpenEnv 📬

Email Triage OpenEnv is a realistic simulation of an enterprise support email queue designed for benchmarking Reinforcement Learning (RL) and Large Language Model (LLM) agents. The environment emphasizes deterministic grading, reward shaping, and SLA compliance in a multi-step triage process.

## 🎯 Motivation
Processing high-volume support queues requires more than just simple classification. Agents must balance accuracy, urgency (SLA), and the need for clarification when information is missing. This environment provides a safe sandbox to train agents that can handle:
- **Complex Routing**: Correctly identifying whether a ticket belongs to SRE, Finance, Engineering, or Compliance.
- **Dynamic Prioritization**: Escalating critical incidents while managing low-priority feature requests.
- **Ambiguity Management**: Recognizing when a ticket cannot be resolved without asking the user for more details.

---

## 🏗️ Environment Specification

### 🛰️ Observation Space
The observation is a structured object containing:
- **`current_email`**: Details of the email currently being triaged (ID, Sender, Subject, Body).
- **`inbox`**: A list of all pending emails in the current episode.
- **`action_history`**: A trace of the last 10 actions taken (step, action type, reward).
- **`policy_hints`**: Task-specific guidance (e.g., "Escalate billing disputes to Finance").
- **`remaining_steps`**: The number of actions remaining before the episode terminates.

### 🎮 Action Space
Agents interact with the environment via the `EmailTriageAction` schema:
- **`action_type`**: Either `triage` (resolve the ticket) or `ask_clarification` (request more info).
- **`label`**: The classification of the issue (e.g., `bug`, `security_incident`).
- **`team`**: The target routing department.
- **`priority`**: The urgency level (`low`, `medium`, `high`, `critical`).
- **`response_template`**: The drafted customer response.

---

## 📝 Task Descriptions

Tasks are generated with varying complexity to test the agent's robustness.

| Task ID | Difficulty | Emails | Max Steps | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Easy** | Easy | 3 | 12 | Straightforward routing for high-confidence tickets. |
| **Medium** | Medium | 4 | 20 | SLA-aware prioritization across a mixed support queue. |
| **Hard** | Hard | 5 | 28 | Ambiguous and policy-sensitive tickets requiring clarification. |

---

## 📈 Baseline Scores
The environment has been benchmarked using a **Gemini 2.0 Flash Lite** LLM agent.

| Metric | Score |
| :--- | :--- |
| **Mean Score** | **0.8331** |
| Easy Score | 0.9167 |
| Medium Score | 0.8125 |
| Hard Score | 0.7700 |

---

## 🚀 Setup and Usage

### Local Installation
```bash
# Clone the repository
git clone https://huggingface.co/spaces/anshulbuxy/email-triage-openenv
cd email-triage-openenv

# Install dependencies
pip install .
```

### Running the Server
The environment is designed to be hosted as a Docker-ready FastAPI server:
```bash
# Start the server locally
server
```

### Validation
Run the OpenEnv validator to ensure your environment is compliant for submission:
```bash
openenv validate
```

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
