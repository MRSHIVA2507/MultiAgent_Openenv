"""
server.py — FastAPI server for the Universal OpenEnv framework.

Provides 5 endpoints:
  POST /reset  — start a new episode
  POST /step   — submit an action
  GET  /state  — inspect current state
  GET  /health — liveness check (always 200)
  GET  /envs   — full registry manifest for dynamic task discovery

Uses FastAPI lifespan to initialise TaskRegistry once at startup.
Each env instance is created fresh per request to prevent state bleed.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from universal_openenv.core.base_env import Action, ObservationResult, StateSnapshot, StepResult
from universal_openenv.core.registry import TaskRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-request active session store (env_name -> env_instance)
# Using a simple dict keyed by env_name. Each /reset creates a fresh instance.
# This is safe for single-worker uvicorn deployments.
# ---------------------------------------------------------------------------
_active_sessions: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Lifespan — initialise registry once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan event handler.

    Creates the TaskRegistry on startup (which triggers auto-discovery)
    and stores it in app.state.registry. On shutdown, cleans up sessions.
    """
    logger.info("Starting Universal OpenEnv server — initialising TaskRegistry...")
    app.state.registry = TaskRegistry()
    logger.info(
        "Registry ready. Environments: %s",
        app.state.registry.list_envs(),
    )
    yield
    # Shutdown
    _active_sessions.clear()
    logger.info("Universal OpenEnv server shut down.")


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

import os
app = FastAPI(
    title="Universal OpenEnv API",
    description=(
        "Multi-domain reinforcement learning environment framework. "
        "One agent, one API contract, N environments. "
        "Domains: Email Triage, SQL Debugging, Document Extraction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Dashboard Route & Static files
static_dir = os.path.join(os.path.dirname(__file__), "universal_openenv", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

from fastapi import BackgroundTasks
import asyncio
import subprocess
import sys

@app.get("/", include_in_schema=False)
@app.get("/dashboard", summary="Visual Operations Dashboard", include_in_schema=False)
async def dashboard():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse(status_code=404, content={"error": "Dashboard UI not found."})

class RunAgentRequest(BaseModel):
    env: str
    task: str

@app.post("/run_agent", summary="Trigger the automated LLM agent for a task")
async def run_agent(req: RunAgentRequest, background_tasks: BackgroundTasks):
    from universal_openenv.core.registry import registry
    env_instance = registry.get_environment(req.env)
    if not env_instance:
        raise HTTPException(status_code=404, detail="Environment not found")
        
    task_spec = next((t for t in env_instance.tasks if t.id == req.task), None)
    if not task_spec:
        raise HTTPException(status_code=404, detail="Task not found")

    # Import locally to avoid circular dependencies
    import inference
    
    def background_infer():
        try:
            inference.run_episode(
                env_name=req.env,
                task_id=req.task,
                max_steps=task_spec.max_steps,
                reward_threshold=task_spec.reward_threshold
            )
        except Exception as e:
            print(f"[ERROR in GUI inference]: {e}")
            
    background_tasks.add_task(background_infer)
    return {"status": "started", "message": f"Agent is now playing {req.task} locally"}




# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    """Request body for POST /reset."""

    env: str = Field(description="The environment name to reset (e.g. 'email', 'sql', 'docextract').")
    task: str = Field(description="The task identifier to run (must match a valid TaskSpec.id for the env).")


class StepRequest(BaseModel):
    """Request body for POST /step."""

    env: str = Field(description="The environment name for the active episode.")
    action: Dict[str, Any] = Field(
        description=(
            "The action dict. Must contain 'action_type' (str) and 'payload' (dict). "
            "Payload schema depends on the environment."
        )
    )


class ErrorResponse(BaseModel):
    """Structured error response body."""

    error: str = Field(description="Short error type label.")
    detail: str = Field(description="Human-readable error message.")


# ---------------------------------------------------------------------------
# Exception Handlers
# ---------------------------------------------------------------------------

@app.exception_handler(KeyError)
async def key_error_handler(request, exc: KeyError) -> JSONResponse:
    """Handle missing environment or task key errors."""
    return JSONResponse(
        status_code=404,
        content={"error": "not_found", "detail": str(exc)},
    )


@app.exception_handler(ValueError)
async def value_error_handler(request, exc: ValueError) -> JSONResponse:
    """Handle invalid task or action validation errors."""
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "detail": str(exc)},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    summary="Liveness check",
    description="Always returns HTTP 200. Used by Hugging Face Space health checks and the cloud validator.",
)
async def health() -> Dict[str, Any]:
    """
    Liveness check endpoint.

    Returns:
        Dict with status 'ok' and list of registered environment names.
    """
    registry: TaskRegistry = app.state.registry
    return {
        "status": "ok",
        "registered_envs": registry.list_envs(),
    }


@app.get(
    "/envs",
    summary="Registry manifest",
    description=(
        "Returns the full task registry manifest. "
        "inference.py reads this at runtime for dynamic task discovery. "
        "Never hardcode task IDs — always read from this endpoint."
    ),
)
async def list_envs() -> Dict[str, Any]:
    """
    Return the full registry manifest.

    The manifest lists all registered environments, their display names,
    descriptions, and all task specifications. inference.py calls this
    at startup to discover all tasks without any hardcoded lists.

    Returns:
        Dict with 'environments' key containing a list of env manifests.
    """
    registry: TaskRegistry = app.state.registry
    return registry.get_manifest()


@app.post(
    "/reset",
    summary="Begin a new episode",
    description=(
        "Instantiate a fresh environment for the specified env+task pair "
        "and return the initial observation. Any previous episode state for "
        "this env is discarded."
    ),
    response_model=ObservationResult,
)
async def reset(request: ResetRequest) -> ObservationResult:
    """
    Start a new episode.

    Creates a fresh environment instance (preventing state bleed), calls
    env.reset(task), and stores the instance in the active session map.

    Args:
        request: ResetRequest with env name and task id.

    Returns:
        ObservationResult with the initial observation and episode metadata.

    Raises:
        404: If the environment name is not registered.
        422: If the task id is not valid for the environment.
    """
    registry: TaskRegistry = app.state.registry

    if not registry.is_registered(request.env):
        raise HTTPException(
            status_code=404,
            detail=f"Environment '{request.env}' not found. Registered: {registry.list_envs()}",
        )

    if not registry.is_valid_task(request.env, request.task):
        valid_tasks = [t.id for t in registry.list_tasks(request.env)]
        raise HTTPException(
            status_code=422,
            detail=f"Task '{request.task}' not valid for env '{request.env}'. Valid: {valid_tasks}",
        )

    # Fresh instance — no shared state between requests
    env_instance = registry.get_env(request.env)
    _active_sessions[request.env] = env_instance

    result = await env_instance.reset(request.task)
    logger.info("Reset: env=%s task=%s episode=%s", request.env, request.task, result.episode_id)
    return result


@app.post(
    "/step",
    summary="Submit an action",
    description=(
        "Apply the agent's action to the active episode for the given environment. "
        "Returns the updated observation, step reward, done flag, and debug info."
    ),
    response_model=StepResult,
)
async def step(request: StepRequest) -> StepResult:
    """
    Apply an action to the active episode.

    Retrieves the current env instance from the session map, constructs
    an Action object from the request, and calls env.step(action).

    Args:
        request: StepRequest with env name and action dict.

    Returns:
        StepResult with updated observation, reward, done, info, and optional error.

    Raises:
        404: If no active episode exists for the env (reset not called first).
        422: If the action dict is missing required fields.
    """
    registry: TaskRegistry = app.state.registry

    if not registry.is_registered(request.env):
        raise HTTPException(
            status_code=404,
            detail=f"Environment '{request.env}' not registered.",
        )

    env_instance = _active_sessions.get(request.env)
    if env_instance is None:
        raise HTTPException(
            status_code=404,
            detail=f"No active episode for env '{request.env}'. Call /reset first.",
        )

    action_dict = request.action
    if "action_type" not in action_dict or "payload" not in action_dict:
        raise HTTPException(
            status_code=422,
            detail="Action must contain 'action_type' (str) and 'payload' (dict).",
        )

    try:
        action = Action(
            action_type=str(action_dict["action_type"]),
            payload=dict(action_dict["payload"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid action format: {exc}",
        ) from exc

    result = await env_instance.step(action)
    logger.info(
        "Step: env=%s reward=%.4f done=%s error=%s",
        request.env, result.reward, result.done, result.error
    )
    return result


@app.get(
    "/state",
    summary="Inspect current episode state",
    description=(
        "Return a full snapshot of the current episode state for the given environment. "
        "Useful for debugging, logging, and external monitoring."
    ),
    response_model=StateSnapshot,
)
async def state(env: str = Query(description="The environment name to inspect.")) -> StateSnapshot:
    """
    Return the current episode state snapshot.

    Args:
        env: Query parameter — the environment name.

    Returns:
        StateSnapshot with all current episode metadata.

    Raises:
        404: If the environment is not registered or has no active episode.
    """
    registry: TaskRegistry = app.state.registry

    if not registry.is_registered(env):
        raise HTTPException(
            status_code=404,
            detail=f"Environment '{env}' not registered.",
        )

    env_instance = _active_sessions.get(env)
    if env_instance is None:
        raise HTTPException(
            status_code=404,
            detail=f"No active episode for env '{env}'. Call /reset first.",
        )

    try:
        snapshot = await env_instance.state()
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return snapshot
