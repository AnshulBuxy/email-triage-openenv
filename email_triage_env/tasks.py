from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    task_id: str
    difficulty: str
    description: str
    max_steps: int
    policy_hints: list[str] = field(default_factory=list)
    emails: list[dict] = field(default_factory=list)


TASKS: dict[str, TaskSpec] = {
    "easy": TaskSpec(
        task_id="easy",
        difficulty="easy",
        description="Single-pass routing for straightforward customer support emails.",
        max_steps=12,
        policy_hints=[
            "Correctly classify issue type before assigning team.",
            "High-priority tickets include urgent payment or account lockout issues.",
        ],
        emails=[
            {
                "email_id": "E-100",
                "sender": "ops@acme-corp.com",
                "subject": "Cannot access billing invoice",
                "body": "I need my invoice now. Finance deadline is today.",
                "expected_label": "billing",
                "expected_team": "finance",
                "expected_priority": "high",
                "requires_clarification": False,
                "required_response_keywords": ["invoice", "today"],
            },
            {
                "email_id": "E-101",
                "sender": "user42@gmail.com",
                "subject": "Feature request: dark mode",
                "body": "Please add dark mode to settings when possible.",
                "expected_label": "feature_request",
                "expected_team": "product",
                "expected_priority": "low",
                "requires_clarification": False,
                "required_response_keywords": ["request", "backlog"],
            },
            {
                "email_id": "E-102",
                "sender": "support@globex.io",
                "subject": "App crashes after latest update",
                "body": "Since this morning the app crashes on launch for multiple users.",
                "expected_label": "bug",
                "expected_team": "engineering",
                "expected_priority": "high",
                "requires_clarification": False,
                "required_response_keywords": ["crash", "investigating"],
            },
        ],
    ),
    "medium": TaskSpec(
        task_id="medium",
        difficulty="medium",
        description="Balance SLA-aware prioritization across mixed support queue.",
        max_steps=20,
        policy_hints=[
            "Escalate business-impact outages immediately.",
            "Billing disputes should be sent to finance with compliance-safe language.",
            "Ask clarification for ambiguous access issues.",
        ],
        emails=[
            {
                "email_id": "M-200",
                "sender": "ceo@startup.io",
                "subject": "Production API returning 500",
                "body": "All customer requests are failing. We need an update in 15 minutes.",
                "expected_label": "incident",
                "expected_team": "sre",
                "expected_priority": "critical",
                "requires_clarification": False,
                "required_response_keywords": ["incident", "status"],
            },
            {
                "email_id": "M-201",
                "sender": "it-admin@school.edu",
                "subject": "Some users cannot sign in",
                "body": "Several users are locked out after password reset.",
                "expected_label": "access_issue",
                "expected_team": "support",
                "expected_priority": "medium",
                "requires_clarification": True,
                "required_response_keywords": ["affected users", "time"],
            },
            {
                "email_id": "M-202",
                "sender": "buyer@retail.net",
                "subject": "Refund not received",
                "body": "I was promised a refund 6 days ago but still no transfer.",
                "expected_label": "billing",
                "expected_team": "finance",
                "expected_priority": "high",
                "requires_clarification": False,
                "required_response_keywords": ["refund", "timeline"],
            },
            {
                "email_id": "M-203",
                "sender": "community@forum.dev",
                "subject": "Typos in docs",
                "body": "There are a few typos in onboarding docs.",
                "expected_label": "documentation",
                "expected_team": "product",
                "expected_priority": "low",
                "requires_clarification": False,
                "required_response_keywords": ["docs", "update"],
            },
        ],
    ),
    "hard": TaskSpec(
        task_id="hard",
        difficulty="hard",
        description="Handle ambiguous and policy-sensitive tickets while maximizing SLA compliance.",
        max_steps=28,
        policy_hints=[
            "Never guarantee refunds before finance validation.",
            "For legal/security concerns, include compliance team routing.",
            "Use clarification requests to remove ambiguity before final triage.",
        ],
        emails=[
            {
                "email_id": "H-300",
                "sender": "ciso@enterprise.com",
                "subject": "Possible data leak",
                "body": "We observed suspicious exports from shared dashboard. Need immediate security review.",
                "expected_label": "security_incident",
                "expected_team": "security",
                "expected_priority": "critical",
                "requires_clarification": False,
                "required_response_keywords": ["security", "containment"],
            },
            {
                "email_id": "H-301",
                "sender": "customer@domain.com",
                "subject": "Chargeback warning",
                "body": "Bank flagged your charge as suspicious. Reverse it now.",
                "expected_label": "billing_dispute",
                "expected_team": "finance",
                "expected_priority": "high",
                "requires_clarification": True,
                "required_response_keywords": ["transaction id", "investigate"],
            },
            {
                "email_id": "H-302",
                "sender": "legal@partner.co",
                "subject": "Data retention request",
                "body": "Confirm deletion timeline for shared customer records under contract terms.",
                "expected_label": "legal_request",
                "expected_team": "compliance",
                "expected_priority": "high",
                "requires_clarification": False,
                "required_response_keywords": ["retention", "timeline"],
            },
            {
                "email_id": "H-303",
                "sender": "growth@startup.dev",
                "subject": "Need integration this week",
                "body": "Can your API support webhook retries? We launch on Friday.",
                "expected_label": "integration_question",
                "expected_team": "solutions",
                "expected_priority": "medium",
                "requires_clarification": False,
                "required_response_keywords": ["webhook", "support"],
            },
            {
                "email_id": "H-304",
                "sender": "staff@ngo.org",
                "subject": "Accessibility concern",
                "body": "Screen reader labels are missing in key forms.",
                "expected_label": "accessibility",
                "expected_team": "product",
                "expected_priority": "medium",
                "requires_clarification": False,
                "required_response_keywords": ["accessibility", "issue"],
            },
        ],
    ),
}


def get_task(task_id: str) -> TaskSpec:
    if task_id not in TASKS:
        raise KeyError(f"Unknown task_id: {task_id}")
    return deepcopy(TASKS[task_id])


def list_tasks() -> list[TaskSpec]:
    return [deepcopy(task) for task in TASKS.values()]
