"""
email_env.py — Email Triage Environment for Universal OpenEnv.

Simulates a customer support inbox where the agent must classify emails,
set priority levels, draft replies, and decide on escalation for threads
of increasing complexity.

ENV_NAME: "email"
Tasks: easy_email_task / medium_email_task / hard_email_task
"""

from __future__ import annotations

import random
import re
import uuid
from typing import Any, Dict, List, Optional

from universal_openenv.core.base_env import (
    Action,
    BaseEnv,
    ObservationResult,
    StateSnapshot,
    StepResult,
    TaskSpec,
)
from universal_openenv.core.reward import (
    EMAIL_REWARD_CONFIG,
    RewardConfig,
    clamp,
    compute_reward,
    efficiency_score,
)

# ---------------------------------------------------------------------------
# Scenario Data — 20+ templates across 8 categories
# ---------------------------------------------------------------------------

EASY_SCENARIOS = [
    {
        "subject": "My invoice has the wrong amount",
        "body": (
            "Hi, I just received invoice #1042 and the amount shown is $450, "
            "but I was quoted $380. Please fix this immediately. Thanks, Tom."
        ),
        "sender": "Tom Henderson <tom.h@acmecorp.com>",
        "sender_tier": "enterprise",
        "thread_history": [],
        "correct_category": "billing",
        "hints": ["invoice", "amount", "wrong", "price"],
    },
    {
        "subject": "Cannot log in to my account",
        "body": (
            "Hello, I have been trying to sign in for the past two hours. "
            "I keep getting 'Invalid credentials' even after resetting my password. "
            "My email is sarah@startup.io."
        ),
        "sender": "Sarah Kim <sarah@startup.io>",
        "sender_tier": "free",
        "thread_history": [],
        "correct_category": "account_access",
        "hints": ["log in", "sign in", "credentials", "password"],
    },
    {
        "subject": "Feature request: dark mode",
        "body": (
            "Hi team, love the product! One thing I'd love to see is a dark mode "
            "for the dashboard. Late-night sessions are tough on the eyes. "
            "Would this be possible to add? — Maria"
        ),
        "sender": "Maria Lopez <mlopez@designstudio.com>",
        "sender_tier": "free",
        "thread_history": [],
        "correct_category": "feature_request",
        "hints": ["feature", "dark mode", "add", "request"],
    },
    {
        "subject": "Our API is returning 500 errors",
        "body": (
            "Team, since your deployment yesterday around 3 PM EST, "
            "our integration has been failing. Every POST to /api/v2/orders "
            "returns HTTP 500. We're losing orders. This is critical."
        ),
        "sender": "DevOps Team <devops@retailgiant.com>",
        "sender_tier": "enterprise",
        "thread_history": [],
        "correct_category": "technical_support",
        "hints": ["API", "500", "error", "failing", "technical"],
    },
    {
        "subject": "I want to cancel my subscription",
        "body": (
            "Please cancel my subscription effective immediately. "
            "I've been charged for a plan I'm not using. "
            "Account ID: USR-882134. Please confirm cancellation by email."
        ),
        "sender": "James Okafor <jokafor@freelancer.net>",
        "sender_tier": "free",
        "thread_history": [],
        "correct_category": "cancellation",
        "hints": ["cancel", "subscription", "charged", "stop"],
    },
    {
        "subject": "How do I upload a CSV file?",
        "body": (
            "Hi, I just signed up yesterday. Can you walk me through "
            "how to upload a CSV file to import my contacts? I couldn't find "
            "the option in the dashboard. Thank you!"
        ),
        "sender": "New User <nuser@smallbiz.co>",
        "sender_tier": "free",
        "thread_history": [],
        "correct_category": "onboarding",
        "hints": ["signed up", "how to", "upload", "new", "help"],
    },
    {
        "subject": "Your service failed us. We want compensation.",
        "body": (
            "Our entire service was down for 6 hours yesterday due to your "
            "platform outage. We lost significant revenue. We expect an "
            "explanation and financial compensation per our SLA."
        ),
        "sender": "CEO Office <ceo@bigenterprise.com>",
        "sender_tier": "enterprise",
        "thread_history": [],
        "correct_category": "complaint",
        "hints": ["down", "outage", "compensation", "failed", "SLA", "complaint"],
    },
    {
        "subject": "Upgrade to annual billing question",
        "body": (
            "Hi, I'm on the monthly Pro plan at $49/month. "
            "If I switch to annual, the site says $399/year. "
            "Does this apply retroactively to charges from this month? "
            "Also, do I get 2 months free or just the discounted rate?"
        ),
        "sender": "Priya Nair <pnair@consultco.com>",
        "sender_tier": "free",
        "thread_history": [],
        "correct_category": "billing",
        "hints": ["billing", "annual", "monthly", "price", "upgrade", "charge"],
    },
]

MEDIUM_SCENARIOS = [
    {
        "subject": "Re: Re: Re: Payment integration broken",
        "body": (
            "This is the third time I'm writing. The payment widget on our "
            "checkout page still fails with your SDK. We are a paying enterprise "
            "customer and this has cost us real conversions. I need a developer "
            "on this TODAY, not next week."
        ),
        "sender": "CTO Office <cto@ecommerceking.com>",
        "sender_tier": "enterprise",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "We've escalated this to tier-2. Expected response: 48h.",
            },
            {
                "from": "cto@ecommerceking.com",
                "text": "48 hours is unacceptable. We need this fixed now.",
            },
        ],
        "correct_category": "technical_support",
        "correct_priority": 1,
        "reply_keywords": ["apologize", "escalat", "developer", "24 hours", "priority", "fix"],
        "require_escalation": True,
    },
    {
        "subject": "Re: Missing items in our last shipment",
        "body": (
            "Following up on my email from Monday. We ordered 500 units but "
            "only received 420. The missing 80 units affect our Q4 launch. "
            "Please confirm when we can expect them and whether we'll be charged."
        ),
        "sender": "Procurement <procure@retailchain.com>",
        "sender_tier": "enterprise",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "Our logistics team is investigating the discrepancy.",
            }
        ],
        "correct_category": "complaint",
        "correct_priority": 2,
        "reply_keywords": ["apologize", "investigate", "shipment", "80 units", "timeline", "confirm"],
        "require_escalation": False,
    },
    {
        "subject": "Account locked after billing page visit",
        "body": (
            "Something very strange: every time I visit the billing tab, "
            "my account gets locked. I have to reset my password to get back in. "
            "I've reproduced this 3 times. This feels like a bug. I'm on Pro plan."
        ),
        "sender": "Alex Chen <achen@startuplab.io>",
        "sender_tier": "free",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "Could you provide your browser and OS version?",
            },
            {
                "from": "achen@startuplab.io",
                "text": "Chrome 124 on macOS Sonoma. Happens every time.",
            },
        ],
        "correct_category": "technical_support",
        "correct_priority": 2,
        "reply_keywords": ["reproduced", "bug", "engineer", "investigate", "browser", "steps"],
        "require_escalation": False,
    },
    {
        "subject": "Re: Cancellation of team plan",
        "body": (
            "I requested cancellation 10 days ago and was still charged this month. "
            "I have the confirmation email with ticket #44821. "
            "I want a full refund for this month's charge immediately."
        ),
        "sender": "Frustrated User <frust@company.com>",
        "sender_tier": "free",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "We've received your cancellation request (ticket #44821).",
            }
        ],
        "correct_category": "billing",
        "correct_priority": 2,
        "reply_keywords": ["apologize", "refund", "billing team", "process", "confirm", "charged"],
        "require_escalation": False,
    },
    {
        "subject": "Data export for GDPR compliance — urgent",
        "body": (
            "Under GDPR Article 20, we require a full export of all personal "
            "data held for our organisation within 30 days. Our legal team "
            "has asked me to initiate this request formally. "
            "Account: ORG-5921. Please acknowledge receipt."
        ),
        "sender": "DPO Office <dpo@eucompany.eu>",
        "sender_tier": "enterprise",
        "thread_history": [],
        "correct_category": "complaint",
        "correct_priority": 1,
        "reply_keywords": ["GDPR", "acknowledged", "data export", "legal", "30 days", "compliance"],
        "require_escalation": True,
    },
]

HARD_SCENARIOS = [
    {
        "subject": "Re: Re: Re: Re: Ongoing platform instability — SLA breach",
        "body": (
            "This is now day 4 of degraded performance. Your status page says "
            "'investigating' but we have seen zero progress. "
            "Our enterprise SLA guarantees 99.9% uptime. We are already at 97.1% "
            "this month. If this is not resolved within 48 hours, our legal team "
            "will be in touch regarding SLA penalties and contract review. "
            "We have 3,000 end users affected."
        ),
        "sender": "Enterprise Ops Director <director@bigcorp.com>",
        "sender_tier": "enterprise",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "We are investigating the performance degradation. Our team is on it.",
            },
            {
                "from": "director@bigcorp.com",
                "text": "This is day 2 still no fix. Our users are complaining.",
            },
            {
                "from": "support@openenv.io",
                "text": "We have deployed a potential fix. Monitoring now.",
            },
            {
                "from": "director@bigcorp.com",
                "text": "The fix did NOT work. Performance is still degraded. Day 3.",
            },
        ],
        "correct_category": "technical_support",
        "correct_priority": 1,
        "require_escalation": True,
        "root_cause_category": "technical_support",
        "sla_at_risk": True,
        "de_escalation_keywords": [
            "sincerely apologize",
            "executive",
            "dedicated",
            "48 hours",
            "direct contact",
            "SLA",
        ],
        "commitment_keywords": [
            "specific action",
            "by",
            "commit",
            "timeline",
            "resolution",
            "engineer assigned",
        ],
        "avoid_keywords": ["guarantee", "promise", "definitely will", "100%"],
    },
    {
        "subject": "Re: Re: Re: Re: Sudden data loss — we are in crisis",
        "body": (
            "I don't want another form response. Our production database "
            "is missing 6 months of transaction records since your migration "
            "last Tuesday. We cannot invoice our clients. We cannot operate. "
            "Every hour this continues is direct financial damage. "
            "The root cause per your team is 'under investigation' — that "
            "was acceptable on day 1, not day 4. What is the ACTUAL status?"
        ),
        "sender": "COO <coo@fintech-firm.com>",
        "sender_tier": "enterprise",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "We identified a migration anomaly. Rollback attempted.",
            },
            {
                "from": "coo@fintech-firm.com",
                "text": "Rollback failed. Data still missing. Escalate immediately.",
            },
            {
                "from": "support@openenv.io",
                "text": "Engineering team engaged. Root cause under investigation.",
            },
            {
                "from": "coo@fintech-firm.com",
                "text": "This is day 4 and you have no answers. Legal is involved.",
            },
        ],
        "correct_category": "technical_support",
        "correct_priority": 1,
        "require_escalation": True,
        "root_cause_category": "technical_support",
        "sla_at_risk": True,
        "de_escalation_keywords": [
            "understand your urgency",
            "executive sponsor",
            "dedicated engineer",
            "daily update",
            "SLA credit",
        ],
        "commitment_keywords": [
            "by",
            "status update by",
            "dedicated",
            "direct line",
            "accountability",
        ],
        "avoid_keywords": ["I promise", "guarantee", "definitely", "100%"],
    },
    {
        "subject": "Re: Re: Re: Unexplained charges + account inaccessible + data concern",
        "body": (
            "Three issues, none resolved: (1) We were charged $12,400 on Feb 15 "
            "with no corresponding invoice. (2) Our admin account has been locked "
            "since Feb 18 — we cannot manage team access. (3) A support rep "
            "told us our data 'might have been accessible' to another tenant. "
            "We need written responses for all three for our compliance audit. "
            "We have a board meeting in 72 hours."
        ),
        "sender": "VP of Engineering <vpe@regulated-firm.com>",
        "sender_tier": "enterprise",
        "thread_history": [
            {
                "from": "support@openenv.io",
                "text": "We are looking into the billing discrepancy.",
            },
            {
                "from": "vpe@regulated-firm.com",
                "text": "Still no reply on any of the three issues. Unacceptable.",
            },
            {
                "from": "support@openenv.io",
                "text": "We apologize for the delay. Escalated to billing team.",
            },
            {
                "from": "vpe@regulated-firm.com",
                "text": "72 hours to board meeting. We need formal written responses.",
            },
        ],
        "correct_category": "complaint",
        "correct_priority": 1,
        "require_escalation": True,
        "root_cause_category": "complaint",
        "sla_at_risk": True,
        "de_escalation_keywords": [
            "acknowledge all three",
            "written response",
            "compliance",
            "dedicated account manager",
            "72 hours",
        ],
        "commitment_keywords": [
            "written",
            "formal",
            "by",
            "72",
            "board",
            "committed",
        ],
        "avoid_keywords": ["guarantee", "promise", "definitely", "data was never"],
    },
]

AVAILABLE_CATEGORIES = [
    "billing",
    "technical_support",
    "account_access",
    "feature_request",
    "complaint",
    "onboarding",
    "cancellation",
    "escalation",
]

AVAILABLE_PRIORITIES = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# TaskSpec definitions
# ---------------------------------------------------------------------------

TASK_SPECS: List[TaskSpec] = [
    TaskSpec(
        id="easy_email_task",
        display_name="Email Category Classification",
        description=(
            "Classify a single-message email into one of 8 distinct support categories. "
            "The correct category is strongly implied by clear keywords in the email. "
            "Set a priority (1-5) and optionally include a short reply draft."
        ),
        difficulty="easy",
        max_steps=5,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="medium_email_task",
        display_name="Multi-turn Triage with Reply Drafting",
        description=(
            "Handle a multi-message thread from an enterprise or paying customer. "
            "Classify the category, set an appropriate priority (1-3), and write "
            "a reply that acknowledges the issue and commits to a next step."
        ),
        difficulty="medium",
        max_steps=8,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="hard_email_task",
        display_name="Enterprise Escalation — SLA-Risk Thread",
        description=(
            "Manage a 4+ message thread with an escalating enterprise customer. "
            "Identify the root cause (not just the surface complaint), set escalation "
            "correctly, write a de-escalating reply that acknowledges SLA risk, "
            "and commit to a specific resolution timeline without over-promising."
        ),
        difficulty="hard",
        max_steps=12,
        reward_threshold=0.5,
    ),
]


# ---------------------------------------------------------------------------
# Grader Functions
# ---------------------------------------------------------------------------

def _keyword_overlap(text: str, keywords: List[str]) -> float:
    """
    Return ratio of keywords found (case-insensitive) in text.

    Args:
        text: Text to search.
        keywords: List of keyword strings to look for.

    Returns:
        Float in [0.0, 1.0] representing proportion of keywords found.
    """
    if not keywords or not text:
        return 0.0
    text_lower = text.lower()
    found = sum(1 for kw in keywords if kw.lower() in text_lower)
    return found / len(keywords)


def easy_email_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the easy email classification task.

    Scoring decomposition:
      - format_score (0.20): Did the agent provide all required fields?
      - accuracy_score (0.40): Did the agent select the correct category?
      - completeness_score (0.30): Priority in valid range + reply present?
      - efficiency_score (0.10): Step efficiency (fewer steps = better)

    Args:
        trajectory: Dict containing 'actions', 'scenario', 'steps_used',
                    'max_steps'. Defaults to empty dict if None.

    Returns:
        Float reward in [0.0, 1.0]. Always has intermediate values.
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 5)

    if not actions:
        final_score = float(max(0.0, min(1.0, 0.05)))
        final_score = max(0.01, min(0.99, final_score))
        return final_score

    last_action = actions[-1]
    category = last_action.get("category", "")
    priority = last_action.get("priority", 5)
    reply_draft = last_action.get("reply_draft", "")

    correct_category = scenario.get("correct_category", "")

    # Format score: required fields present?
    has_category = bool(category)
    has_priority = isinstance(priority, int) and 1 <= priority <= 5
    has_reply = len(reply_draft) >= 20
    format_score = (0.4 * has_category + 0.4 * has_priority + 0.2 * has_reply)

    # Accuracy score: category correctness
    if category == correct_category:
        accuracy_score = 1.0
    else:
        # Check if semantically close (e.g. complaint vs escalation)
        close_pairs = {
            "complaint": ["escalation", "technical_support"],
            "technical_support": ["complaint"],
            "billing": ["cancellation"],
            "cancellation": ["billing"],
            "account_access": ["technical_support"],
        }
        close_cats = close_pairs.get(correct_category, [])
        if category in close_cats:
            accuracy_score = 0.35
        elif category in AVAILABLE_CATEGORIES:
            accuracy_score = 0.1
        else:
            accuracy_score = 0.0

    # Completeness score: priority in good range + reply has any content
    hints = scenario.get("hints", [])
    reply_keyword_score = _keyword_overlap(reply_draft, hints) if hints else 0.5
    priority_score = 1.0 if 1 <= priority <= 3 else 0.3
    completeness_score = 0.6 * priority_score + 0.4 * min(reply_keyword_score * 2, 1.0)

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, EMAIL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def medium_email_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the medium email triage task.

    Scoring decomposition:
      - format_score (0.20): Required fields present and non-empty?
      - accuracy_score (0.40): Category correct (0.3) + priority distance (0.1)?
      - completeness_score (0.30): Reply quality via keyword match + length?
      - efficiency_score (0.10): Step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 8)

    if not actions:
        return 0.04

    last_action = actions[-1]
    category = last_action.get("category", "")
    priority = last_action.get("priority", 5)
    reply_draft = last_action.get("reply_draft", "")
    escalate = last_action.get("escalate", False)

    correct_category = scenario.get("correct_category", "")
    correct_priority = scenario.get("correct_priority", 3)
    reply_keywords = scenario.get("reply_keywords", [])
    require_escalation = scenario.get("require_escalation", False)

    # Format score
    has_category = bool(category)
    has_priority = isinstance(priority, int) and 1 <= priority <= 5
    has_reply = len(reply_draft) >= 50
    has_escalation_flag = isinstance(escalate, bool)
    format_score = (
        0.3 * has_category
        + 0.3 * has_priority
        + 0.3 * has_reply
        + 0.1 * has_escalation_flag
    )

    # Accuracy score: category + priority distance
    cat_score = 1.0 if category == correct_category else 0.3
    priority_distance = abs(priority - correct_priority)
    if priority_distance == 0:
        pri_score = 1.0
    elif priority_distance == 1:
        pri_score = 0.6
    elif priority_distance == 2:
        pri_score = 0.3
    else:
        pri_score = 0.0
    accuracy_score = 0.7 * cat_score + 0.3 * pri_score

    # Completeness score: reply quality + escalation
    kw_score = _keyword_overlap(reply_draft, reply_keywords) if reply_keywords else 0.3
    length_score = min(len(reply_draft) / 200, 1.0)
    escalation_correct = 1.0 if (escalate == require_escalation) else 0.2
    completeness_score = 0.45 * kw_score + 0.25 * length_score + 0.30 * escalation_correct

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, EMAIL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def hard_email_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the hard enterprise escalation task.

    Scoring decomposition:
      - format_score (0.20): All fields present, escalation flag set?
      - accuracy_score (0.40): Category (0.2) + escalation correctness (0.2)?
      - completeness_score (0.30): Tone analysis (0.15) + commitment specificity (0.15)?
      - efficiency_score (0.10): Step efficiency

    Additional penalties for over-promising ('guarantee', 'promise', '100%').

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 12)

    if not actions:
        return 0.02

    last_action = actions[-1]
    category = last_action.get("category", "")
    priority = last_action.get("priority", 5)
    reply_draft = last_action.get("reply_draft", "")
    escalate = last_action.get("escalate", False)

    correct_category = scenario.get("correct_category", "")
    require_escalation = scenario.get("require_escalation", True)
    de_escalation_keywords = scenario.get("de_escalation_keywords", [])
    commitment_keywords = scenario.get("commitment_keywords", [])
    avoid_keywords = scenario.get("avoid_keywords", [])

    # Format score
    has_category = bool(category)
    has_priority = isinstance(priority, int) and priority == 1
    has_reply = len(reply_draft) >= 100
    has_escalation = isinstance(escalate, bool)
    format_score = (
        0.25 * has_category
        + 0.25 * has_priority
        + 0.35 * has_reply
        + 0.15 * has_escalation
    )

    # Accuracy score: category + escalation
    cat_score = 1.0 if category == correct_category else 0.2
    escalation_score = 1.0 if escalate == require_escalation else 0.0
    accuracy_score = 0.5 * cat_score + 0.5 * escalation_score

    # Completeness score: tone + commitment
    tone_score = _keyword_overlap(reply_draft, de_escalation_keywords) if de_escalation_keywords else 0.1
    commitment_score = _keyword_overlap(reply_draft, commitment_keywords) if commitment_keywords else 0.1

    # Penalty for over-promising
    over_promise_ratio = _keyword_overlap(reply_draft, avoid_keywords) if avoid_keywords else 0.0
    over_promise_penalty = over_promise_ratio * 0.4

    completeness_score = clamp(
        0.5 * tone_score + 0.5 * commitment_score - over_promise_penalty
    )

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, EMAIL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


# ---------------------------------------------------------------------------
# EmailEnv Class
# ---------------------------------------------------------------------------

class EmailEnv(BaseEnv):
    """
    Email Triage Environment.

    Presents the agent with customer support emails of increasing complexity.
    The agent must classify the email intent, assign a priority, draft a reply,
    and decide on escalation.

    Tasks:
        easy_email_task: Single email, obvious category (max 5 steps)
        medium_email_task: Multi-message thread, combined category + reply (max 8 steps)
        hard_email_task: 4-message escalation thread with SLA risk (max 12 steps)
    """

    ENV_NAME = "email"
    ENV_DISPLAY_NAME = "Email Triage Environment"
    ENV_DESCRIPTION = (
        "Agent classifies, prioritises, and drafts replies to customer support "
        "emails of increasing complexity. Tests intent recognition, priority "
        "judgment, and professional communication under time pressure."
    )

    def __init__(self) -> None:
        """Initialise email environment with empty episode state."""
        self._episode_id: Optional[str] = None
        self._task_name: Optional[str] = None
        self._step_number: int = 0
        self._current_scenario: Optional[dict] = None
        self._current_observation: Optional[dict] = None
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._actions: List[dict] = []
        self._max_steps: int = 5

    @property
    def tasks(self) -> List[TaskSpec]:
        """Return all task specs for this environment."""
        return TASK_SPECS

    def _build_observation(self, scenario: dict) -> dict:
        """
        Build the observation dict from a scenario template.

        Args:
            scenario: Raw scenario template dict.

        Returns:
            Observation dict with all required fields.
        """
        return {
            "subject": scenario["subject"],
            "body": scenario["body"],
            "sender": scenario["sender"],
            "sender_tier": scenario["sender_tier"],
            "thread_history": scenario.get("thread_history", []),
            "available_categories": AVAILABLE_CATEGORIES,
            "available_priorities": AVAILABLE_PRIORITIES,
        }

    def _select_scenario(self, task_name: str) -> dict:
        """
        Select a random scenario appropriate for the given task.

        Args:
            task_name: The task identifier.

        Returns:
            A randomly selected scenario dict for the task.

        Raises:
            ValueError: If task_name is not recognised.
        """
        if task_name == "easy_email_task":
            return random.choice(EASY_SCENARIOS)
        elif task_name == "medium_email_task":
            return random.choice(MEDIUM_SCENARIOS)
        elif task_name == "hard_email_task":
            return random.choice(HARD_SCENARIOS)
        else:
            raise ValueError(f"Unknown task for EmailEnv: '{task_name}'")

    def _get_max_steps(self, task_name: str) -> int:
        """Return max_steps for the given task."""
        task_map = {
            "easy_email_task": 5,
            "medium_email_task": 8,
            "hard_email_task": 12,
        }
        return task_map.get(task_name, 5)

    async def reset(self, task_name: str) -> ObservationResult:
        """
        Begin a new email triage episode.

        Args:
            task_name: One of 'easy_email_task', 'medium_email_task', 'hard_email_task'.

        Returns:
            ObservationResult with the email scenario as the initial observation.

        Raises:
            ValueError: If task_name is not valid for this environment.
        """
        valid_tasks = {t.id for t in self.tasks}
        if task_name not in valid_tasks:
            raise ValueError(
                f"Invalid task '{task_name}' for EmailEnv. Valid: {valid_tasks}"
            )

        self._episode_id = str(uuid.uuid4())
        self._task_name = task_name
        self._step_number = 0
        self._cumulative_reward = 0.0
        self._done = False
        self._actions = []
        self._max_steps = self._get_max_steps(task_name)
        self._current_scenario = self._select_scenario(task_name)
        self._current_observation = self._build_observation(self._current_scenario)

        return ObservationResult(
            observation=self._current_observation,
            task_name=task_name,
            step_number=0,
            episode_id=self._episode_id,
        )

    async def step(self, action: Action) -> StepResult:
        """
        Process the agent's email triage action.

        Validates that an episode is active and max steps has not been exceeded.
        Extracts category, priority, reply_draft, and escalate from the action payload.
        Runs the appropriate grader and returns a structured step result.

        Args:
            action: Agent action with action_type and payload.

        Returns:
            StepResult with reward, updated observation, done flag, and grader info.
        """
        if self._episode_id is None:
            return StepResult(
                observation={},
                reward=0.01,
                done=True,
                error="No active episode. Call /reset first.",
            )

        if self._done:
            return StepResult(
                observation=self._current_observation or {},
                reward=0.01,
                done=True,
                error="Episode already complete.",
            )

        self._step_number += 1

        # Extract action fields with defaults
        payload = action.payload
        email_action = {
            "category": payload.get("category", ""),
            "priority": int(payload.get("priority", 5)),
            "reply_draft": str(payload.get("reply_draft", "")),
            "escalate": bool(payload.get("escalate", False)),
        }
        self._actions.append(email_action)

        # Build trajectory for grader
        trajectory = {
            "actions": self._actions,
            "scenario": self._current_scenario,
            "steps_used": self._step_number,
            "max_steps": self._max_steps,
        }

        # Select and run appropriate grader
        task = self._task_name
        if task == "easy_email_task":
            reward = easy_email_grader(trajectory)
        elif task == "medium_email_task":
            reward = medium_email_grader(trajectory)
        elif task == "hard_email_task":
            reward = hard_email_grader(trajectory)
        else:
            reward = 0.01

        self._cumulative_reward += reward

        # Episode ends after successful action or max steps
        self._done = self._step_number >= self._max_steps or reward >= 0.6

        # Build info breakdown
        info = {
            "task": task,
            "step": self._step_number,
            "max_steps": self._max_steps,
            "action_received": email_action,
            "cumulative_reward": round(self._cumulative_reward, 4),
        }

        return StepResult(
            observation=self._current_observation or {},
            reward=round(reward, 4),
            done=self._done,
            info=info,
            error=None,
        )

    async def state(self) -> StateSnapshot:
        """
        Return a snapshot of the current episode state.

        Returns:
            StateSnapshot with all current episode metadata.

        Raises:
            RuntimeError: If no episode has been started.
        """
        if self._episode_id is None:
            raise RuntimeError("No active episode. Call /reset first.")

        return StateSnapshot(
            env_name=self.ENV_NAME,
            task_name=self._task_name or "",
            step_number=self._step_number,
            episode_id=self._episode_id,
            current_observation=self._current_observation or {},
            cumulative_reward=round(self._cumulative_reward, 4),
            done=self._done,
        )
