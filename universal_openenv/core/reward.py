"""
reward.py — Shared reward computation utilities for the Universal OpenEnv framework.

Defines:
  - RewardConfig: per-domain weight configuration dataclass
  - compute_reward: weighted sum with clamping
  - efficiency_score: step-budget penalty formula
  - Standard pre-built configs for all three domains
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# RewardConfig
# ---------------------------------------------------------------------------


@dataclass
class RewardConfig:
    """
    Per-domain reward weight configuration.

    Weights must sum to 1.0 for the reward to be properly normalised.
    Each weight controls how much a particular quality dimension
    contributes to the final reward signal.

    Attributes:
        format_weight: Weight for output structure / schema adherence.
        accuracy_weight: Weight for factual/logical correctness.
        completeness_weight: Weight for coverage of all required task elements.
        efficiency_weight: Weight for step-budget usage efficiency.
    """

    format_weight: float
    accuracy_weight: float
    completeness_weight: float
    efficiency_weight: float

    def __post_init__(self) -> None:
        """Validate that weights sum to approximately 1.0."""
        total = (
            self.format_weight
            + self.accuracy_weight
            + self.completeness_weight
            + self.efficiency_weight
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"RewardConfig weights must sum to 1.0, got {total:.6f}"
            )


# ---------------------------------------------------------------------------
# Standard Domain Configs
# ---------------------------------------------------------------------------

EMAIL_REWARD_CONFIG = RewardConfig(
    format_weight=0.20,
    accuracy_weight=0.40,
    completeness_weight=0.30,
    efficiency_weight=0.10,
)
"""
Email triage reward config.

Accuracy dominates (0.40) because correct category/priority assignment is
the primary evaluation criterion. Completeness (0.30) rewards agents that
include a reply draft AND set escalation correctly. Format (0.20) rewards
structured JSON output. Efficiency (0.10) is a minor tie-breaker.
"""

SQL_REWARD_CONFIG = RewardConfig(
    format_weight=0.10,
    accuracy_weight=0.60,
    completeness_weight=0.20,
    efficiency_weight=0.10,
)
"""
SQL debugging reward config.

Correctness of the fixed query dominates (0.60) because an incorrect SQL
fix is never acceptable regardless of how well-explained it is. Completeness
(0.20) rewards correct error type identification in explanations. Format
(0.10) is minimal since SQL is self-documenting. Efficiency (0.10) reflects
that SQL fixes should be direct.
"""

DOCEXTRACT_REWARD_CONFIG = RewardConfig(
    format_weight=0.15,
    accuracy_weight=0.50,
    completeness_weight=0.25,
    efficiency_weight=0.10,
)
"""
Document extraction reward config.

Field-level accuracy (0.50) is the primary signal — extracting wrong values
is a failure even if all fields are attempted. Completeness (0.25) rewards
extracting all required fields including correct "not_present" declarations.
Format (0.15) rewards structured output with confidence scores. Efficiency
(0.10) penalises taking many steps for extractable facts.
"""


# ---------------------------------------------------------------------------
# Core Reward Functions
# ---------------------------------------------------------------------------


def clamp(value: float, low: float = 0.01, high: float = 0.99) -> float:
    """
    Clamp a float value to the range [low, high].

    Defaults enforce the hackathon rule: rewards must be strictly between
    0.01 and 0.99 — never exactly 0.0 (total failure) or 1.0 (perfect).
    This prevents "Boolean Grader" penalties from the automated validator.

    Args:
        value: The value to clamp.
        low: Lower bound (default 0.01).
        high: Upper bound (default 0.99).

    Returns:
        value clamped to [low, high], as a float rounded to 2 decimal places.
    """
    return round(float(max(low, min(high, value))), 2)


def efficiency_score(steps_used: int, max_steps: int) -> float:
    """
    Compute an efficiency score based on how many steps the agent used.

    Formula: 1.0 - (steps_used / max_steps) * 0.3

    This means:
      - Using 0 steps: score = 0.99 (clamped maximum)
      - Using max_steps: score = 0.70
      - Using half the budget: score = 0.85

    The penalty is moderate — it should not dominate the reward signal.
    Result is always clamped to [0.01, 0.99] and rounded to 2 decimal places.

    Args:
        steps_used: Number of steps taken in the episode.
        max_steps: Maximum allowed steps for this task.

    Returns:
        Efficiency score in [0.01, 0.99], 2 decimal places.
    """
    if max_steps <= 0:
        return 0.99
    ratio = min(steps_used, max_steps) / max_steps
    return clamp(1.0 - ratio * 0.3, 0.01, 0.99)


def compute_reward(
    format_score: float,
    accuracy_score: float,
    completeness_score: float,
    efficiency_score_val: float,
    config: RewardConfig,
) -> float:
    """
    Compute a weighted, clamped final reward from decomposed sub-scores.

    Each sub-score is individually clamped to [0.01, 0.99] before weighting
    to prevent any single malformed score from corrupting the result.
    The weighted sum is then clamped to [0.01, 0.99] and rounded to
    exactly 2 decimal places — satisfying the hackathon validator requirement
    that no reward is ever exactly 0.0 or 1.0.

    Args:
        format_score: Score for output structure adherence.
        accuracy_score: Score for factual/logical correctness.
        completeness_score: Score for task coverage.
        efficiency_score_val: Score for step efficiency.
        config: RewardConfig with weights for this domain.

    Returns:
        Final reward float in [0.01, 0.99], rounded to 2 decimal places.
    """
    raw = (
        config.format_weight * clamp(format_score)
        + config.accuracy_weight * clamp(accuracy_score)
        + config.completeness_weight * clamp(completeness_score)
        + config.efficiency_weight * clamp(efficiency_score_val)
    )
    return clamp(raw)


def normalize_score(value: float, min_val: float, max_val: float) -> float:
    """
    Normalise a raw score from [min_val, max_val] to [0.01, 0.99].

    Args:
        value: Raw score to normalise.
        min_val: Minimum possible raw score.
        max_val: Maximum possible raw score.

    Returns:
        Normalised score in [0.01, 0.99], rounded to 2 decimal places.
    """
    if max_val <= min_val:
        return 0.01
    return clamp((value - min_val) / (max_val - min_val))
