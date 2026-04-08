from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from email_triage_env.models import EmailTriageAction
from email_triage_env.server.environment import EmailTriageEnvironment


@dataclass
class PolicyWeights:
    label: dict[str, float]
    team: dict[str, float]
    priority: dict[str, float]


def softmax_sample(weight_map: dict[str, float], rng: random.Random) -> str:
    keys = list(weight_map.keys())
    logits = [weight_map[k] for k in keys]
    max_logit = max(logits)
    exps = [math.exp(v - max_logit) for v in logits]
    total = sum(exps)
    probs = [v / total for v in exps]

    x = rng.random()
    cumulative = 0.0
    for key, prob in zip(keys, probs):
        cumulative += prob
        if x <= cumulative:
            return key
    return keys[-1]


def build_features(email: dict[str, Any]) -> list[str]:
    text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
    tokens = set(text.replace(".", " ").replace(",", " ").split())
    out = ["bias"]
    for token in sorted(tokens):
        if token.isalpha() and len(token) >= 4:
            out.append(f"tok:{token}")
    return out


def init_weight_store(labels: list[str], teams: list[str], priorities: list[str]) -> dict[str, PolicyWeights]:
    return defaultdict(
        lambda: PolicyWeights(
            label={label: 0.0 for label in labels},
            team={team: 0.0 for team in teams},
            priority={priority: 0.0 for priority in priorities},
        )
    )


def choose_action(weight_store: dict[str, PolicyWeights], features: list[str], email_id: str, rng: random.Random) -> EmailTriageAction:
    aggregate_label: dict[str, float] = defaultdict(float)
    aggregate_team: dict[str, float] = defaultdict(float)
    aggregate_priority: dict[str, float] = defaultdict(float)

    for feature in features:
        weights = weight_store[feature]
        for key, value in weights.label.items():
            aggregate_label[key] += value
        for key, value in weights.team.items():
            aggregate_team[key] += value
        for key, value in weights.priority.items():
            aggregate_priority[key] += value

    label = softmax_sample(dict(aggregate_label), rng)
    team = softmax_sample(dict(aggregate_team), rng)
    priority = softmax_sample(dict(aggregate_priority), rng)

    return EmailTriageAction(
        action_type="triage",
        email_id=email_id,
        label=label,
        team=team,
        priority=priority,
        response_template="We have logged your request and will update you shortly.",
        notes="reinforce-policy",
    )


def update_policy(
    weight_store: dict[str, PolicyWeights],
    trajectory: list[tuple[list[str], EmailTriageAction, float]],
    lr: float,
) -> None:
    for features, action, reward in trajectory:
        for feature in features:
            weights = weight_store[feature]
            weights.label[action.label] += lr * reward
            weights.team[action.team] += lr * reward
            weights.priority[action.priority] += lr * reward


def train(num_episodes: int, seed: int, lr: float, task_mix: list[str]) -> dict[str, Any]:
    rng = random.Random(seed)

    labels = [
        "billing",
        "billing_dispute",
        "bug",
        "incident",
        "security_incident",
        "legal_request",
        "access_issue",
        "integration_question",
        "accessibility",
        "feature_request",
        "documentation",
        "general_support",
    ]
    teams = ["finance", "engineering", "sre", "security", "compliance", "support", "solutions", "product"]
    priorities = ["low", "medium", "high", "critical"]

    weight_store = init_weight_store(labels, teams, priorities)

    history: list[dict[str, Any]] = []

    for episode_idx in range(num_episodes):
        task_id = task_mix[episode_idx % len(task_mix)]
        env = EmailTriageEnvironment(default_task_id=task_id, seed=seed + episode_idx)
        obs = env.reset()

        trajectory: list[tuple[list[str], EmailTriageAction, float]] = []

        while not obs.done:
            current = obs.current_email
            if current is None:
                break

            if current.get("requires_clarification", False):
                obs = env.step(
                    EmailTriageAction(
                        action_type="ask_clarification",
                        email_id=current.get("email_id"),
                        notes="policy asked clarification",
                    )
                )
                if obs.done:
                    break

            features = build_features(current)
            action = choose_action(weight_store, features, current.get("email_id", ""), rng)
            obs = env.step(action)
            trajectory.append((features, action, float(obs.reward or 0.0)))

        discounted: list[tuple[list[str], EmailTriageAction, float]] = []
        running = 0.0
        gamma = 0.95
        for features, action, reward in reversed(trajectory):
            running = reward + gamma * running
            discounted.append((features, action, running))
        discounted.reverse()

        update_policy(weight_store, discounted, lr=lr)

        history.append(
            {
                "episode": episode_idx + 1,
                "task_id": task_id,
                "score": round(float(env.state.score), 4),
                "steps": env.state.step_count,
            }
        )

    return {
        "seed": seed,
        "episodes": num_episodes,
        "learning_rate": lr,
        "task_mix": task_mix,
        "history": history,
        "final_mean_score_last10": round(
            sum(row["score"] for row in history[-10:]) / max(len(history[-10:]), 1),
            4,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight REINFORCE trainer for email triage")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--tasks", type=str, default="easy,medium,hard")
    parser.add_argument("--output", type=str, default="artifacts/reinforce_training_report.json")
    args = parser.parse_args()

    task_mix = [part.strip() for part in args.tasks.split(",") if part.strip()]
    report = train(num_episodes=args.episodes, seed=args.seed, lr=args.learning_rate, task_mix=task_mix)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved training report to: {output_path}")


if __name__ == "__main__":
    main()
