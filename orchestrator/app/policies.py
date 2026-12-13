# RBAC & approval gates

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
from typing import Any


class WorkflowType(str, Enum):
    MORNING_BRIEF = "morning_brief"
    ANALYTICS_QUERY = "analytics_query"
    FORECAST = "forecast"
    STRATEGY_SYNTHESIS = "strategy_synthesis"
    EMAIL_DRAFT = "email_draft"


class GuardedActionType(str, Enum):
    CREATE_GMAIL_DRAFT = "create_gmail_draft"
    APPROVE_STRATEGY_ACTION = "approve_strategy_action"
    RUN_ADHOC_EXPORT = "run_adhoc_export"


class PolicyViolationError(PermissionError):
    """Raised when a request or action violates RBAC or safety policy."""


@dataclass(frozen=True)
class PolicyConfig:
    allowed_ceo_emails: frozenset[str]
    require_approval_for_drafts: bool = True
    require_approval_for_strategy_actions: bool = True
    draft_only_comms: bool = True
    policy_version: str = "v1"


@dataclass(frozen=True)
class ApprovalRequirement:
    required: bool
    action_type: GuardedActionType
    rationale: str
    payload_preview: dict[str, Any]


def parse_allowed_emails(raw: str | None) -> frozenset[str]:
    return frozenset(e.strip().lower() for e in (raw or "").split(",") if e.strip())


def policy_from_env() -> PolicyConfig:
    """Build the policy from ALLOWED_CEO_EMAIL / POLICY_VERSION.

    Refuses to start with an empty allowlist: an empty list must never mean "allow everyone".
    """
    allowed = parse_allowed_emails(os.environ.get("ALLOWED_CEO_EMAIL"))
    if not allowed:
        raise RuntimeError("ALLOWED_CEO_EMAIL must list at least one email address.")
    return PolicyConfig(
        allowed_ceo_emails=allowed,
        require_approval_for_drafts=True,
        require_approval_for_strategy_actions=True,
        draft_only_comms=True,
        policy_version=os.environ.get("POLICY_VERSION", "v1").strip() or "v1",
    )


def authorize_actor(actor_email: str, config: PolicyConfig) -> str:
    """Validate the requesting executive identity. Fails closed on an empty allowlist."""
    normalized = (actor_email or "").strip().lower()
    if not normalized:
        raise PolicyViolationError("Missing verified actor identity.")
    if normalized not in config.allowed_ceo_emails:
        raise PolicyViolationError(f"Actor '{normalized}' is not authorized for CEO agent workflows.")
    return normalized


def evaluate_action_approval(
    action_type: GuardedActionType,
    payload: dict[str, Any],
    rationale: str,
    config: PolicyConfig,
) -> ApprovalRequirement:
    """Determine whether an action requires a human-in-the-loop approval checkpoint."""
    if action_type == GuardedActionType.CREATE_GMAIL_DRAFT:
        if not config.draft_only_comms:
            raise PolicyViolationError("Outbound sending is disabled; only Gmail drafts are permitted.")
        to_list = payload.get("to") or []
        subject = (payload.get("subject") or "").strip()
        if not to_list or not subject:
            raise ValueError("Gmail draft action requires non-empty 'to' recipients and 'subject'.")
        return ApprovalRequirement(
            required=config.require_approval_for_drafts,
            action_type=action_type,
            rationale=rationale or "Create a Gmail draft (never auto-send).",
            payload_preview={
                "to": to_list,
                "cc": payload.get("cc") or [],
                "subject": subject,
                "thread_id": payload.get("thread_id"),
                "body_preview": str(payload.get("body_text") or "")[:300],
            },
        )

    if action_type == GuardedActionType.APPROVE_STRATEGY_ACTION:
        return ApprovalRequirement(
            required=config.require_approval_for_strategy_actions,
            action_type=action_type,
            rationale=rationale or "Executive sign-off required before committing strategic action.",
            payload_preview=payload,
        )

    return ApprovalRequirement(
        required=True,
        action_type=action_type,
        rationale=rationale or "Guarded action requires explicit approval.",
        payload_preview=payload,
    )


def validate_approval_decision(decision: str | None) -> str:
    """Normalize and validate CEO approval decision ('approved' or 'rejected')."""
    norm = (decision or "").strip().lower()
    if norm not in {"approved", "rejected"}:
        raise ValueError(f"Invalid approval decision '{decision}'. Expected 'approved' or 'rejected'.")
    return norm
