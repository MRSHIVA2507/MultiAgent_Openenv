"""
base_env.py — Abstract base class and all shared Pydantic models for the
Universal OpenEnv framework.

Every domain environment must inherit from BaseEnv and implement the
abstract methods. The Pydantic models here form the single, unified API
contract across all environments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared Pydantic Models
# ---------------------------------------------------------------------------


class ObservationResult(BaseModel):
    """
    Returned by env.reset(task_name) to begin an episode.

    Contains the initial observation that the agent sees, plus episode
    metadata required for tracking and logging.
    """

    observation: Dict[str, Any] = Field(
        description="Domain-specific observation fields as a dict. "
        "Keys and value types vary per environment."
    )
    task_name: str = Field(
        description="The task identifier that is currently active. "
        "Must exactly match the id: field in openenv.yaml."
    )
    step_number: int = Field(
        default=0,
        description="Current step count within this episode. Starts at 0 after reset.",
    )
    episode_id: str = Field(
        description="Unique episode identifier (UUID4). Used to correlate "
        "logs and state snapshots for the same episode."
    )


class Action(BaseModel):
    """
    Submitted by the agent to POST /step.

    action_type identifies the kind of action. payload contains the
    domain-specific parameters for that action. Both fields are validated
    by the environment before execution.
    """

    action_type: str = Field(
        description="Identifies the kind of action being taken. "
        "Each environment defines its own valid action types."
    )
    payload: Dict[str, Any] = Field(
        description="Action-specific parameters as a dict. "
        "Schema depends on the environment and action_type."
    )


class StepResult(BaseModel):
    """
    Returned by env.step(action) after the agent submits an action.

    Contains the updated observation, a step-level reward, a completion
    flag, debug information, and an optional error message.
    """

    observation: Dict[str, Any] = Field(
        description="Updated observation after the action was applied."
    )
    reward: float = Field(
        description="Step-level reward in [0.0, 1.0]. Represents how well "
        "the agent performed on this step."
    )
    done: bool = Field(
        description="True if the episode is complete (task solved, max steps "
        "reached, or terminal error occurred)."
    )
    info: Dict[str, Any] = Field(
        default_factory=dict,
        description="Debug information and grader breakdown. Includes "
        "format_score, accuracy_score, completeness_score, efficiency_score.",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if the action was invalid or caused an "
        "exception. None if the action succeeded.",
    )


class StateSnapshot(BaseModel):
    """
    Returned by GET /state?env=<name>.

    Provides a complete snapshot of the current environment state for
    introspection, logging, and debugging.
    """

    env_name: str = Field(description="The registered ENV_NAME of this environment.")
    task_name: str = Field(description="The task identifier currently active.")
    step_number: int = Field(description="How many steps have been taken in this episode.")
    episode_id: str = Field(description="Unique identifier for this episode.")
    current_observation: Dict[str, Any] = Field(
        description="The most recent observation the agent received."
    )
    cumulative_reward: float = Field(
        description="Sum of all step rewards collected so far in this episode."
    )
    done: bool = Field(description="Whether the episode is complete.")


class TaskSpec(BaseModel):
    """
    Describes a single task within an environment.

    Used by the registry to enumerate available tasks, by inference.py
    for dynamic discovery, and by openenv.yaml for grader resolution.
    """

    id: str = Field(
        description="Unique task identifier. Must exactly match the id: "
        "field in openenv.yaml. Used in [START] log lines."
    )
    display_name: str = Field(description="Human-readable task name for display purposes.")
    description: str = Field(description="Full description of what the task requires the agent to do.")
    difficulty: str = Field(
        description="Task difficulty level: 'easy', 'medium', or 'hard'."
    )
    max_steps: int = Field(
        description="Maximum number of steps allowed per episode before forced termination."
    )
    reward_threshold: float = Field(
        default=0.5,
        description="Minimum cumulative reward considered a successful episode. "
        "Typically 0.5 for easy tasks, 0.6 for medium, 0.7 for hard.",
    )


class RewardBreakdown(BaseModel):
    """
    Detailed decomposition of a reward signal into its constituent components.

    Stored in StepResult.info so agents and evaluators can inspect exactly
    what contributed to the final reward.
    """

    format_score: float = Field(
        description="Score [0.0, 1.0] measuring whether the agent followed "
        "the required output structure and schema."
    )
    accuracy_score: float = Field(
        description="Score [0.0, 1.0] measuring factual or logical correctness "
        "of the agent's response."
    )
    completeness_score: float = Field(
        description="Score [0.0, 1.0] measuring whether the agent addressed "
        "all required parts of the task."
    )
    efficiency_score: float = Field(
        description="Score [0.0, 1.0] measuring how efficiently the agent "
        "used its step budget. Penalizes using all available steps."
    )
    final_reward: float = Field(
        description="Weighted sum of all sub-scores, clamped to [0.0, 1.0]."
    )
    weights_used: Dict[str, float] = Field(
        description="The weight applied to each sub-score component. "
        "Keys: format, accuracy, completeness, efficiency."
    )


# ---------------------------------------------------------------------------
# Abstract Base Environment
# ---------------------------------------------------------------------------


class BaseEnv(ABC):
    """
    Abstract base class for all domain environments.

    Every environment in the Universal OpenEnv framework must subclass
    BaseEnv and implement all abstract methods. The ENV_NAME class
    attribute is used by TaskRegistry for auto-discovery.

    Class Attributes:
        ENV_NAME: Registry key — must be unique across all environments.
        ENV_DISPLAY_NAME: Human-readable name shown in GET /envs.
        ENV_DESCRIPTION: Description shown in GET /envs manifest.

    All methods are async to allow environments to perform I/O operations
    (e.g., database queries, API calls) without blocking the server.
    """

    ENV_NAME: str = ""
    ENV_DISPLAY_NAME: str = ""
    ENV_DESCRIPTION: str = ""

    @abstractmethod
    async def reset(self, task_name: str) -> ObservationResult:
        """
        Begin a new episode for the specified task.

        Initialises all episode state, selects a scenario from the task's
        template pool, and returns the initial observation.

        Args:
            task_name: The task identifier (must match a TaskSpec.id).

        Returns:
            ObservationResult with the initial observation and episode metadata.

        Raises:
            ValueError: If task_name is not a valid task for this environment.
        """
        ...

    @abstractmethod
    async def step(self, action: Action) -> StepResult:
        """
        Apply the agent's action and advance the episode by one step.

        Validates the action schema, updates episode state, computes
        step-level reward via the grader, and checks termination conditions.

        Args:
            action: The agent's chosen action with type and payload.

        Returns:
            StepResult with updated observation, reward, done flag, and info.
        """
        ...

    @abstractmethod
    async def state(self) -> StateSnapshot:
        """
        Return a complete snapshot of the current episode state.

        Used by GET /state for debugging and introspection. Must reflect
        the most recent state after the last reset() or step() call.

        Returns:
            StateSnapshot with all current episode metadata.

        Raises:
            RuntimeError: If no episode is active (reset() not yet called).
        """
        ...

    @property
    @abstractmethod
    def tasks(self) -> List[TaskSpec]:
        """
        Return the list of TaskSpec objects for all tasks in this environment.

        The list must contain exactly 3 tasks: easy, medium, and hard.
        Task ids must match openenv.yaml id: fields exactly.

        Returns:
            List of TaskSpec objects ordered easy → medium → hard.
        """
        ...
