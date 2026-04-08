from __future__ import annotations

from email_triage_env.models import EmailTriageAction, EmailTriageObservation, EmailTriageState
from email_triage_env.openenv_compat import HTTPEnvClient, StepResult


class EmailTriageEnv(HTTPEnvClient[EmailTriageAction, EmailTriageObservation]):
    def _step_payload(self, action: EmailTriageAction) -> dict:
        return {
            "action_type": action.action_type,
            "email_id": action.email_id,
            "label": action.label,
            "team": action.team,
            "priority": action.priority,
            "response_template": action.response_template,
            "notes": action.notes,
            "metadata": action.metadata,
        }

    def _parse_result(self, payload: dict) -> StepResult:
        observation_payload = payload.get("observation", payload)
        reward = payload.get("reward", observation_payload.get("reward", 0.0))
        done = payload.get("done", observation_payload.get("done", False))

        observation = EmailTriageObservation(
            done=observation_payload.get("done", done),
            reward=observation_payload.get("reward", reward),
            metadata=observation_payload.get("metadata", {}),
            task_id=observation_payload.get("task_id", ""),
            task_difficulty=observation_payload.get("task_difficulty", ""),
            policy_hints=observation_payload.get("policy_hints", []),
            inbox=observation_payload.get("inbox", []),
            current_email=observation_payload.get("current_email"),
            action_history=observation_payload.get("action_history", []),
            remaining_steps=observation_payload.get("remaining_steps", 0),
        )

        return StepResult(observation=observation, reward=reward, done=done)

    def _parse_state(self, payload: dict) -> EmailTriageState:
        return EmailTriageState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            task_id=payload.get("task_id", ""),
            task_difficulty=payload.get("task_difficulty", ""),
            total_emails=payload.get("total_emails", 0),
            current_email_index=payload.get("current_email_index", 0),
            resolved_emails=payload.get("resolved_emails", 0),
            clarification_requests=payload.get("clarification_requests", 0),
            score=payload.get("score", 0.0),
            completed=payload.get("completed", False),
            rng_seed=payload.get("rng_seed", 0),
        )
