from __future__ import annotations

from typing import Any


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().strip().split())


def response_keyword_score(response_template: str, required_keywords: list[str]) -> float:
    if not required_keywords:
        return 1.0
    normalized_response = _normalize_text(response_template)
    hits = 0
    for keyword in required_keywords:
        if _normalize_text(keyword) in normalized_response:
            hits += 1
    return hits / len(required_keywords)


def triage_score(action: dict[str, Any], expected: dict[str, Any], clarified: bool) -> tuple[float, dict[str, float]]:
    label_match = 1.0 if _normalize_text(action.get("label", "")) == _normalize_text(expected["expected_label"]) else 0.0
    team_match = 1.0 if _normalize_text(action.get("team", "")) == _normalize_text(expected["expected_team"]) else 0.0
    priority_match = 1.0 if _normalize_text(action.get("priority", "")) == _normalize_text(expected["expected_priority"]) else 0.0

    reply_score = response_keyword_score(
        response_template=action.get("response_template", ""),
        required_keywords=expected.get("required_response_keywords", []),
    )

    score = (0.4 * label_match) + (0.3 * team_match) + (0.2 * priority_match) + (0.1 * reply_score)

    clarification_penalty = 0.0
    if expected.get("requires_clarification", False) and not clarified:
        clarification_penalty = 0.25
        score = max(0.0, score - clarification_penalty)

    components = {
        "label_match": label_match,
        "team_match": team_match,
        "priority_match": priority_match,
        "reply_score": reply_score,
        "clarification_penalty": clarification_penalty,
    }
    return score, components
