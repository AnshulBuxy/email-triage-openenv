# Hugging Face Space Deployment Guide (Stage 2)

This repository is Docker-space ready.

## 1) Create Space

1. Go to https://huggingface.co/new-space
2. Choose `Docker` SDK
3. Name it: `email-triage-openenv`
4. Create public or private based on hackathon rules

## 2) Push code

```bash
git init
git add .
git commit -m "Stage 2 hackathon build"
git remote add origin https://huggingface.co/spaces/<your-username>/email-triage-openenv
git push -u origin main
```

## 3) Configure Variables

Set these in Space Settings -> Variables:

- `HOST=0.0.0.0`
- `PORT=7860`
- `WORKERS=2`
- `MAX_CONCURRENT_ENVS=100`

Optional for LLM baseline:

- `OPENAI_API_KEY=...`

Optional for GRPO model push:

- `HF_TOKEN=...`

## 4) Validate deployment

- Health: `https://<username>-email-triage-openenv.hf.space/health`
- Docs: `https://<username>-email-triage-openenv.hf.space/docs`

## 5) Install client from Space repo (optional)

```bash
pip install git+https://huggingface.co/spaces/<your-username>/email-triage-openenv
```
