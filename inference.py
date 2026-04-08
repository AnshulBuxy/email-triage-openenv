"""
inference.py — Meta Hackathon Submission Script
================================================
Runs the Email Triage OpenEnv across all three tasks (easy, medium, hard) using
an LLM agent via the OpenAI-compatible API.

Required environment variables:
    API_BASE_URL       The API endpoint for the LLM.
    MODEL_NAME         The model identifier to use for inference.
    HF_TOKEN           Your Hugging Face / API key.

Usage:
    python inference.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from typing import Any

# Load .env file so environment variables are available via os.getenv()
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed; rely on shell environment

from openai import OpenAI

# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

API_BASE_URL: str = os.getenv(
    "API_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
MODEL_NAME: str = os.getenv("MODEL_NAME", "gemini-2.5-flash-lite")
API_KEY: str = os.getenv("GEMINI_API_KEY", os.getenv("HF_TOKEN", os.getenv("OPENAI_API_KEY", "")))

BENCHMARK: str = "email-triage"
SEED: int = 7
SUCCESS_SCORE_THRESHOLD: float = 0.5

TASKS_TO_RUN: list[str] = ["easy", "medium", "hard"]

# ---------------------------------------------------------------------------
# Structured logging helpers  (exact format required by hackathon)
# ---------------------------------------------------------------------------


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str | None) -> None:
    error_str = "null" if error is None else error
    done_str = "true" if done else "false"
    # Sanitise action — strip newlines so the line stays single-line
    action_clean = action.replace("\n", " ").replace("\r", "")
    print(
        f"[STEP] step={step} action={action_clean!r} "
        f"reward={reward:.2f} done={done_str} error={error_str}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={success_str} steps={steps} "
        f"score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# LLM agent helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an enterprise email triage assistant. "
    "Given an email, you must classify and route it. "
    "Always respond with STRICT JSON (no markdown, no code fences) with exactly these keys:\n"
    '  "action_type": must be "triage",\n'
    '  "email_id": the ID of the email,\n'
    '  "label": issue category (e.g. billing, bug, incident, security_incident, '
    "access_issue, feature_request, documentation, legal_request, billing_dispute, "
    "integration_question, accessibility),\n"
    '  "team": receiving team (e.g. finance, engineering, sre, security, compliance, '
    "support, product, solutions),\n"
    '  "priority": one of critical, high, medium, low,\n'
    '  "response_template": a short professional reply that mentions key keywords,\n'
    '  "notes": brief reasoning\n'
    "If the email requires clarification before triage, set "
    '"action_type": "ask_clarification" instead and omit label/team/priority.\n'
    "Respond with JSON only — no markdown."
)


def build_user_prompt(email: dict[str, Any], hints: list[str], history: list[str]) -> str:
    hints_block = "\n".join(f"  - {h}" for h in hints) if hints else "  (none)"
    history_block = "\n".join(f"  {h}" for h in history[-5:]) if history else "  (none)"
    return (
        f"Policy hints:\n{hints_block}\n\n"
        f"Recent action history:\n{history_block}\n\n"
        f"Current email:\n{json.dumps(email, indent=2, ensure_ascii=True)}\n\n"
        "Return your JSON decision now."
    )


def _call_llm(client: OpenAI, email: dict[str, Any], hints: list[str], history: list[str]) -> str:
    user_prompt = build_user_prompt(email, hints, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        print(f"[DEBUG] LLM call failed: {exc}", flush=True)
        return ""


def parse_action_json(raw: str, email_id: str) -> dict[str, Any] | None:
    """Try to parse LLM output as JSON action dict."""
    if not raw:
        return None
    # Strip code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload


def get_action_from_llm(
    client: OpenAI,
    email: dict[str, Any],
    hints: list[str],
    history: list[str],
) -> dict[str, Any]:
    """Call LLM and return a valid action dict; falls back to heuristic on failure."""
    raw = _call_llm(client, email, hints, history)
    parsed = parse_action_json(raw, email.get("email_id", ""))

    if parsed and parsed.get("action_type") in ("triage", "ask_clarification"):
        parsed.setdefault("email_id", email.get("email_id", ""))
        parsed.setdefault("label", "")
        parsed.setdefault("team", "")
        parsed.setdefault("priority", "")
        parsed.setdefault("response_template", "")
        parsed.setdefault("notes", "llm-policy")
        return parsed

    # Heuristic fallback
    print(f"[DEBUG] LLM parse failed; using heuristic for {email.get('email_id')}", flush=True)
    return _heuristic_action(email)


# ---------------------------------------------------------------------------
# Heuristic fallback policy (no LLM dependency)
# ---------------------------------------------------------------------------

_LABEL_RULES = {
    "invoice": "billing",
    "refund": "billing",
    "chargeback": "billing_dispute",
    "crash": "bug",
    "500": "incident",
    "security": "security_incident",
    "data leak": "security_incident",
    "retention": "legal_request",
    "legal": "legal_request",
    "access": "access_issue",
    "locked out": "access_issue",
    "webhook": "integration_question",
    "accessibility": "accessibility",
    "screen reader": "accessibility",
    "feature": "feature_request",
    "dark mode": "feature_request",
    "docs": "documentation",
    "typo": "documentation",
}
_TEAM_RULES = {
    "billing": "finance",
    "billing_dispute": "finance",
    "bug": "engineering",
    "incident": "sre",
    "security_incident": "security",
    "legal_request": "compliance",
    "access_issue": "support",
    "integration_question": "solutions",
    "accessibility": "product",
    "feature_request": "product",
    "documentation": "product",
}
_PRIORITY_RULES = {
    "incident": "critical",
    "security_incident": "critical",
    "billing_dispute": "high",
    "billing": "high",
    "bug": "high",
    "legal_request": "high",
    "access_issue": "medium",
    "integration_question": "medium",
    "accessibility": "medium",
    "feature_request": "low",
    "documentation": "low",
}


def _heuristic_action(email: dict[str, Any]) -> dict[str, Any]:
    corpus = f"{email.get('subject', '')} {email.get('body', '')}".lower()
    label = "general_support"
    for kw, lbl in _LABEL_RULES.items():
        if kw in corpus:
            label = lbl
            break
    team = _TEAM_RULES.get(label, "support")
    priority = _PRIORITY_RULES.get(label, "medium")
    return {
        "action_type": "triage",
        "email_id": email.get("email_id", ""),
        "label": label,
        "team": team,
        "priority": priority,
        "response_template": (
            "Thank you for reaching out. We have received your request and our team "
            "will investigate and share an update shortly. Please provide any additional "
            "details that may help us resolve this faster."
        ),
        "notes": "heuristic-policy",
    }


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------


def run_episode(task_id: str, client: OpenAI) -> None:
    """Run one episode for a given task and emit structured stdout."""
    # Import here so failures surface clearly
    from email_triage_env.models import EmailTriageAction
    from email_triage_env.server.environment import EmailTriageEnvironment

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    env = EmailTriageEnvironment(default_task_id=task_id, seed=SEED)
    task_spec_max_steps = env._task.max_steps  # read before reset shuffles
    observation = env.reset()

    rewards: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: list[str] = []

    try:
        step = 0
        while not observation.done and step < task_spec_max_steps:
            current_email = observation.current_email
            if current_email is None:
                break

            step += 1

            # Decide action
            action_dict = get_action_from_llm(
                client=client,
                email=current_email,
                hints=observation.policy_hints,
                history=history,
            )

            # Build action object
            action = EmailTriageAction(
                action_type=action_dict.get("action_type", "triage"),
                email_id=action_dict.get("email_id") or current_email.get("email_id"),
                label=action_dict.get("label", ""),
                team=action_dict.get("team", ""),
                priority=action_dict.get("priority", ""),
                response_template=action_dict.get("response_template", ""),
                notes=action_dict.get("notes", "llm-policy"),
            )

            # Environment step
            observation = env.step(action)
            reward = float(observation.reward or 0.0)
            done = observation.done
            rewards.append(reward)
            steps_taken = step

            # action summary for logging
            action_summary = (
                f"action_type={action.action_type} email_id={action.email_id} "
                f"label={action.label} team={action.team} priority={action.priority}"
            )
            history.append(f"Step {step}: {action_summary} → reward {reward:+.2f}")

            log_step(step=step, action=action_summary, reward=reward, done=done, error=None)

            if done:
                break

        # Score
        state = env.state
        score = float(state.score)
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error: {exc}", flush=True)
        success = False

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    if not API_KEY:
        print(
            "[ERROR] Missing API key. Set HF_TOKEN or OPENAI_API_KEY environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    for task_id in TASKS_TO_RUN:
        run_episode(task_id=task_id, client=client)


if __name__ == "__main__":
    main()
