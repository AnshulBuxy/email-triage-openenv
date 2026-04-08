from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from email_triage_env.openenv_compat import Action, Observation, State


@dataclass
class EmailRecord:
    email_id: str
    sender: str
    subject: str
    body: str
    expected_label: str
    expected_team: str
    expected_priority: str
    requires_clarification: bool
    required_response_keywords: list[str] = field(default_factory=list)


@dataclass
class EmailTriageAction(Action):
    metadata: dict[str, Any] = field(default_factory=dict)
    action_type: str = "triage"
    email_id: str | None = None
    label: str = ""
    team: str = ""
    priority: str = ""
    response_template: str = ""
    notes: str = ""


@dataclass
class EmailTriageObservation(Observation):
    done: bool = False
    reward: float | None = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    task_difficulty: str = ""
    policy_hints: list[str] = field(default_factory=list)
    inbox: list[dict[str, Any]] = field(default_factory=list)
    current_email: dict[str, Any] | None = None
    action_history: list[dict[str, Any]] = field(default_factory=list)
    remaining_steps: int = 0


@dataclass
class EmailTriageState(State):
    episode_id: str | None = None
    step_count: int = 0
    task_id: str = ""
    task_difficulty: str = ""
    total_emails: int = 0
    current_email_index: int = 0
    resolved_emails: int = 0
    clarification_requests: int = 0
    score: float = 0.0
    completed: bool = False
    rng_seed: int = 0
