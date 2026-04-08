$ErrorActionPreference = "Stop"

Write-Host "[1/5] Installing editable package..."
python -m pip install -e .

Write-Host "[2/5] Running deterministic baseline..."
python baseline.py --seed 7 --output artifacts/baseline_scores.json

Write-Host "[3/5] Running LLM baseline (falls back to heuristic if OPENAI_API_KEY missing)..."
python llm_baseline.py --seed 7 --model gpt-4o-mini --output artifacts/llm_baseline_scores.json

Write-Host "[4/5] Training lightweight RL policy..."
python train_reinforce.py --episodes 120 --seed 7 --learning-rate 0.03 --output artifacts/reinforce_training_report.json

Write-Host "[5/5] Comparing rule vs LLM agent..."
python evaluate_agents.py --seed 7 --llm-model gpt-4o-mini --output artifacts/agent_comparison.json

Write-Host "Stage 2 pipeline complete. Check artifacts/"
