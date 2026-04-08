from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from email_triage_env.models import EmailTriageAction
from email_triage_env.policy import build_heuristic_action
from email_triage_env.server.environment import EmailTriageEnvironment


def run_episode(task_id: str, seed: int) -> dict:
    env = EmailTriageEnvironment(default_task_id=task_id, seed=seed)
    observation = env.reset()

    reward_trace: list[float] = []

    while not observation.done:
        current = observation.current_email
        if current is None:
            break

        if current.get("requires_clarification", False):
            observation = env.step(
                EmailTriageAction(
                    action_type="ask_clarification",
                    email_id=current.get("email_id"),
                    notes="requesting missing details",
                )
            )
            reward_trace.append(float(observation.reward or 0.0))
            if observation.done:
                break

        action = build_heuristic_action(current)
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
        "state": asdict(state),
    }


def evaluate(seed: int) -> dict:
    random.seed(seed)
    task_ids = ["easy", "medium", "hard"]
    episodes = [run_episode(task_id=task_id, seed=seed) for task_id in task_ids]

    mean_score = sum(ep["score"] for ep in episodes) / len(episodes)
    return {
        "seed": seed,
        "episodes": episodes,
        "mean_score": round(mean_score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline evaluator for Email Triage OpenEnv")
    parser.add_argument("--seed", type=int, default=7, help="Deterministic random seed")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/baseline_scores.json",
        help="Path to write JSON metrics",
    )
    args = parser.parse_args()

    report = evaluate(seed=args.seed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
