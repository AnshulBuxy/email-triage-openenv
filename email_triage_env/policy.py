from __future__ import annotations

from dataclasses import dataclass

from email_triage_env.models import EmailTriageAction


LABEL_RULES: dict[str, str] = {
    "invoice": "billing",
    "refund": "billing",
    "chargeback": "billing_dispute",
    "crash": "bug",
    "500": "incident",
    "security": "security_incident",
    "retention": "legal_request",
    "access": "access_issue",
    "webhook": "integration_question",
    "accessibility": "accessibility",
    "feature": "feature_request",
    "docs": "documentation",
}

TEAM_RULES: dict[str, str] = {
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

PRIORITY_RULES: dict[str, str] = {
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


@dataclass
class ParsedDecision:
    label: str
    team: str
    priority: str
    response_template: str


def choose_label(email: dict) -> str:
    corpus = f"{email.get('subject', '')} {email.get('body', '')}".lower()
    for keyword, label in LABEL_RULES.items():
        if keyword in corpus:
            return label
    return "general_support"


def heuristic_decision(email: dict) -> ParsedDecision:
    label = choose_label(email)
    team = TEAM_RULES.get(label, "support")
    priority = PRIORITY_RULES.get(label, "medium")

    response = (
        "We are investigating this issue and will share an update soon. "
        "Please share any missing context if available."
    )
    return ParsedDecision(
        label=label,
        team=team,
        priority=priority,
        response_template=response,
    )


def build_heuristic_action(email: dict) -> EmailTriageAction:
    decision = heuristic_decision(email)
    return EmailTriageAction(
        action_type="triage",
        email_id=email.get("email_id"),
        label=decision.label,
        team=decision.team,
        priority=decision.priority,
        response_template=decision.response_template,
        notes="baseline-rule-policy",
    )
