from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from email_triage_env.models import EmailTriageAction
from email_triage_env.policy import build_heuristic_action
from email_triage_env.server.environment import EmailTriageEnvironment


def _build_prompt(email: dict[str, Any], hints: list[str]) -> str:
    return (
        "You are an enterprise email triage assistant.\n"
        "Return STRICT JSON with keys: action_type,email_id,label,team,priority,response_template,notes\n"
        "action_type must be 'triage'.\n"
        f"Policy hints: {hints}\n"
        f"Email: {json.dumps(email, ensure_ascii=True)}\n"
        "Respond with JSON only."
    )


def _parse_action(raw: str, email_id: str) -> EmailTriageAction | None:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None

    required = {"label", "team", "priority", "response_template"}
    if not required.issubset(set(payload.keys())):
        return None

    return EmailTriageAction(
        action_type="triage",
        email_id=email_id,
        label=str(payload.get("label", "")),
        team=str(payload.get("team", "")),
        priority=str(payload.get("priority", "")),
        response_template=str(payload.get("response_template", "")),
        notes=str(payload.get("notes", "llm-policy")),
    )


def _resolve_llm_client(provider: str):
    from openai import OpenAI

    provider = provider.lower().strip()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        return OpenAI(api_key=api_key)

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        # Gemini provides an OpenAI-compatible endpoint.
        return OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    raise ValueError("provider must be one of: openai, gemini")


def llm_action(email: dict[str, Any], hints: list[str], model: str, provider: str) -> EmailTriageAction:
    client = _resolve_llm_client(provider)
    if client is None:
        return build_heuristic_action(email)

    prompt = _build_prompt(email, hints)

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "Classify and route support tickets safely."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )

    text = response.output_text.strip()
    parsed = _parse_action(text, email.get("email_id", ""))
    if parsed is None:
        return build_heuristic_action(email)
    return parsed


def run_episode(task_id: str, seed: int, model: str, provider: str) -> dict[str, Any]:
    env = EmailTriageEnvironment(default_task_id=task_id, seed=seed)
    observation = env.reset()

    reward_trace: list[float] = []
    llm_fallbacks = 0

    while not observation.done:
        current = observation.current_email
        if current is None:
            break

        if current.get("requires_clarification", False):
            observation = env.step(
                EmailTriageAction(
                    action_type="ask_clarification",
                    email_id=current.get("email_id"),
                    notes="asking for missing details",
                )
            )
            reward_trace.append(float(observation.reward or 0.0))
            if observation.done:
                break

        action = llm_action(current, observation.policy_hints, model=model, provider=provider)
        if action.notes == "baseline-rule-policy":
            llm_fallbacks += 1
        observation = env.step(action)
        reward_trace.append(float(observation.reward or 0.0))

    state = env.state
    return {
        "task_id": task_id,
        "score": round(float(state.score), 4),
        "steps": state.step_count,
        "resolved_emails": state.resolved_emails,
        "clarification_requests": state.clarification_requests,
        "reward_trace": reward_trace,
        "llm_fallbacks": llm_fallbacks,
        "state": asdict(state),
    }


def evaluate(seed: int, model: str, provider: str) -> dict[str, Any]:
    episodes = [
        run_episode(task_id=task_id, seed=seed, model=model, provider=provider)
        for task_id in ["easy", "medium", "hard"]
    ]
    mean_score = sum(ep["score"] for ep in episodes) / len(episodes)
    return {
        "seed": seed,
        "provider": provider,
        "model": model,
        "episodes": episodes,
        "mean_score": round(mean_score, 4),
        "openai_enabled": bool(os.getenv("OPENAI_API_KEY")),
        "gemini_enabled": bool(os.getenv("GEMINI_API_KEY")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM baseline evaluator for Email Triage OpenEnv")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "gemini"])
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--output", type=str, default="artifacts/llm_baseline_scores.json")
    args = parser.parse_args()

    report = evaluate(seed=args.seed, model=args.model, provider=args.provider)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
