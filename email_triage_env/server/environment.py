from __future__ import annotations

import random
import uuid
from dataclasses import asdict
from typing import Any

from email_triage_env.openenv_compat import Environment

from email_triage_env.graders import triage_score
from email_triage_env.models import EmailRecord, EmailTriageAction, EmailTriageObservation, EmailTriageState
from email_triage_env.tasks import get_task


class EmailTriageEnvironment(Environment):
    """Real-world support email triage simulation with deterministic grading."""

    def __init__(self, default_task_id: str = "easy", seed: int = 7):
        self._default_task_id = default_task_id
        self._seed = seed
        self._rng = random.Random(seed)

        self._task = get_task(default_task_id)
        self._emails: list[EmailRecord] = []
        self._clarified: set[str] = set()
        self._action_history: list[dict[str, Any]] = []
        self._email_scores: list[float] = []

        self._state = EmailTriageState(
            episode_id=None,
            task_id=self._task.task_id,
            task_difficulty=self._task.difficulty,
            rng_seed=seed,
        )

    @property
    def state(self) -> EmailTriageState:
        return self._state

    def _build_observation(self, reward: float, done: bool, message: str = "") -> EmailTriageObservation:
        current_email = None
        if self._state.current_email_index < len(self._emails):
            current_email = self._email_public_view(self._emails[self._state.current_email_index])

        metadata = {
            "message": message,
            "avg_score": self._state.score,
            "clarification_requests": self._state.clarification_requests,
            "resolved_emails": self._state.resolved_emails,
        }

        return EmailTriageObservation(
            done=done,
            reward=reward,
            metadata=metadata,
            task_id=self._task.task_id,
            task_difficulty=self._task.difficulty,
            policy_hints=list(self._task.policy_hints),
            inbox=[self._email_public_view(email) for email in self._emails],
            current_email=current_email,
            action_history=list(self._action_history[-10:]),
            remaining_steps=max(self._task.max_steps - self._state.step_count, 0),
        )

    @staticmethod
    def _email_public_view(email: EmailRecord) -> dict[str, Any]:
        return {
            "email_id": email.email_id,
            "sender": email.sender,
            "subject": email.subject,
            "body": email.body,
            "requires_clarification": email.requires_clarification,
        }

    def _reset_runtime_fields(self) -> None:
        self._clarified.clear()
        self._action_history.clear()
        self._email_scores.clear()
        self._state.step_count = 0
        self._state.current_email_index = 0
        self._state.resolved_emails = 0
        self._state.clarification_requests = 0
        self._state.score = 0.0
        self._state.completed = False

    def reset(self) -> EmailTriageObservation:
        self._task = get_task(self._default_task_id)
        self._emails = [EmailRecord(**email) for email in self._task.emails]

        # Shuffle is deterministic from fixed seed so scores are reproducible.
        self._rng.shuffle(self._emails)

        self._state.episode_id = str(uuid.uuid4())
        self._state.task_id = self._task.task_id
        self._state.task_difficulty = self._task.difficulty
        self._state.total_emails = len(self._emails)

        self._reset_runtime_fields()
        return self._build_observation(reward=0.0, done=False, message="Episode reset")

    def step(self, action: EmailTriageAction | dict[str, Any]) -> EmailTriageObservation:
        if self._state.completed:
            return self._build_observation(reward=0.0, done=True, message="Episode already completed")

        if isinstance(action, dict):
            action = EmailTriageAction(**action)

        self._state.step_count += 1

        if self._state.current_email_index >= len(self._emails):
            self._state.completed = True
            return self._build_observation(reward=0.0, done=True, message="No emails left")

        current_email = self._emails[self._state.current_email_index]
        normalized_action = asdict(action)
        action_type = (action.action_type or "").strip().lower()
        reward = 0.0
        message = ""

        if action.email_id and action.email_id != current_email.email_id:
            reward = -0.1
            message = "Action targeted the wrong email"
        elif action_type == "ask_clarification":
            if current_email.requires_clarification and current_email.email_id not in self._clarified:
                self._clarified.add(current_email.email_id)
                self._state.clarification_requests += 1
                reward = 0.1
                message = "Useful clarification request"
            else:
                reward = -0.05
                message = "Unnecessary clarification request"
        elif action_type == "triage":
            clarified = current_email.email_id in self._clarified
            score, components = triage_score(
                action=normalized_action,
                expected=asdict(current_email),
                clarified=clarified,
            )
            reward = score
            self._email_scores.append(score)
            self._state.current_email_index += 1
            self._state.resolved_emails += 1
            message = "Triage evaluated"
            normalized_action["grading"] = components
        else:
            reward = -0.05
            message = "Unknown action_type; apply noop penalty"

        self._action_history.append(
            {
                "step": self._state.step_count,
                "email_id": current_email.email_id,
                "action_type": action_type,
                "reward": reward,
            }
        )

        if self._email_scores:
            self._state.score = sum(self._email_scores) / len(self._email_scores)

        if self._state.step_count >= self._task.max_steps:
            self._state.completed = True
            return self._build_observation(reward=reward, done=True, message="Max steps reached")

        if self._state.current_email_index >= len(self._emails):
            self._state.completed = True
            return self._build_observation(reward=reward, done=True, message="All emails processed")

        return self._build_observation(reward=reward, done=False, message=message)
