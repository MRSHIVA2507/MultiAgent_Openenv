"""
inference.py — Universal OpenEnv agent inference script.

Reads the task registry dynamically from GET /envs. Never hardcodes task IDs
or environment names. Runs all tasks across all registered environments.

Environment variables:
  API_BASE_URL  — LLM API base URL (default: https://router.huggingface.co/v1)
  MODEL_NAME    — Model to use for inference (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN      — API key / HF token (REQUIRED — no default)
  SERVER_URL    — OpenEnv server base URL (default: http://localhost:7860)

Usage:
  export HF_TOKEN=<your_token>
  python inference.py

Stdout format (parsed by cloud validator):
  [START] task=<task_id> env=<env_name> model=<model_name>
  [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> rewards=<r1,r2,...>
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

# ---------------------------------------------------------------------------
# Environment Variable Configuration
# ---------------------------------------------------------------------------

from dotenv import load_dotenv
load_dotenv()  # Auto-load variables from .env if present

API_BASE_URL: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
SERVER_URL: str = os.getenv("SERVER_URL", "http://localhost:7860")
HF_TOKEN: Optional[str] = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError(
        "HF_TOKEN environment variable is required. "
        "Set it to your Hugging Face token or OpenAI API key. "
        "Example: export HF_TOKEN=hf_xxxxxxxxxxxx"
    )

# ---------------------------------------------------------------------------
# OpenAI Client (only SDK permitted)
# ---------------------------------------------------------------------------

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
)

# ---------------------------------------------------------------------------
# Per-environment System Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: Dict[str, str] = {
    "email": """You are an expert customer support triage agent.

You will receive an email observation with these fields:
- subject: the email subject line
- body: the full email body
- sender: sender name and email
- sender_tier: "enterprise", "pro", or "free"
- thread_history: list of prior messages in the thread [{from, text}]
- available_categories: list of valid category strings to choose from
- available_priorities: list of valid priority integers [1,2,3,4,5]

Your task: classify the email, assign priority, draft a professional reply, and decide if escalation is needed.

You MUST output ONLY a valid JSON object with exactly these fields:
{
  "action_type": "triage",
  "payload": {
    "category": "<one of available_categories>",
    "priority": <integer 1-5, where 1=highest urgency>,
    "reply_draft": "<professional reply text, minimum 50 words for complex threads>",
    "escalate": <true or false>
  }
}

Example:
Input observation has subject="Invoice wrong amount", available_categories includes "billing"
Output:
{
  "action_type": "triage",
  "payload": {
    "category": "billing",
    "priority": 2,
    "reply_draft": "Dear Tom, Thank you for contacting us. I sincerely apologise for the billing discrepancy on invoice #1042. I have escalated this to our billing team and they will process a corrected invoice within 24 hours. Please reply to confirm your preferred resolution. Best regards, Support Team",
    "escalate": false
  }
}

Output ONLY the JSON. No explanations, no markdown, no preamble.""",

    "sql": """You are an expert SQL engineer specialising in debugging and performance optimisation.

You will receive a SQL debugging observation with these fields:
- broken_query: the SQL query that has a bug
- schema: dict of table names with their column definitions
- error_message: the error or wrong-result description for the broken query
- sample_data: small sample rows per table (for reference)
- expected_output_shape: description of what correct results should look like
- dialect: the SQL dialect (e.g., "sqlite", "postgresql")

Your task: identify the bug type, fix the query, and explain what was wrong.

You MUST output ONLY a valid JSON object with exactly these fields:
{
  "action_type": "fix_query",
  "payload": {
    "fixed_query": "<the corrected SQL query>",
    "explanation": "<concise explanation of what was wrong and why your fix is correct>",
    "identified_error_type": "<one of: syntax, logic, performance>"
  }
}

Example:
broken_query: "SELECT customer_id name FROM customers"
Output:
{
  "action_type": "fix_query",
  "payload": {
    "fixed_query": "SELECT customer_id, name FROM customers",
    "explanation": "The original query was missing a comma between 'customer_id' and 'name' in the SELECT clause, causing a syntax error. Added the missing comma to separate the two column references.",
    "identified_error_type": "syntax"
  }
}

Output ONLY the JSON. No explanations outside the JSON, no markdown fences.""",

    "docextract": """You are an expert document analyst specialising in structured data extraction.

You will receive a document extraction observation with these fields:
- raw_text: the full document text to extract from
- document_type: type of document (e.g., "invoice", "contract", "technical_report")
- field_schema: list of fields to extract [{name, type, required}]
- extraction_instructions: additional guidance for ambiguous or derived fields

Your task: extract all specified fields from the document. For fields that are ABSENT from the document (not just unclear — genuinely not present), use the value "not_present". Provide a confidence score (0.0-1.0) for each field.

You MUST output ONLY a valid JSON object with exactly these fields:
{
  "action_type": "extract",
  "payload": {
    "extracted_fields": {
      "<field_name>": "<extracted value or not_present>",
      ...
    },
    "confidence_scores": {
      "<field_name>": <float 0.0-1.0>,
      ...
    },
    "notes": "<brief notes on any ambiguous fields or extraction decisions>"
  }
}

Example:
field_schema has [{name: "invoice_number", type: "string"}, {name: "total_amount", type: "string"}]
Output:
{
  "action_type": "extract",
  "payload": {
    "extracted_fields": {
      "invoice_number": "INV-2024-0051",
      "total_amount": "$1,302.00"
    },
    "confidence_scores": {
      "invoice_number": 0.98,
      "total_amount": 0.95
    },
    "notes": "Both fields were clearly labelled in the document header."
  }
}

Output ONLY the JSON. No text outside the JSON object.""",
}

# Default fallback for any env not in the dict
DEFAULT_SYSTEM_PROMPT = """You are an AI agent operating in a reinforcement learning environment.
Read the observation carefully and respond with a valid JSON action matching the environment's schema.
Output ONLY a valid JSON object with 'action_type' and 'payload' fields."""


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def get_system_prompt(env_name: str) -> str:
    """
    Return the tailored system prompt for the given environment.

    Args:
        env_name: The registered ENV_NAME string.

    Returns:
        System prompt string for the environment.
    """
    return SYSTEM_PROMPTS.get(env_name, DEFAULT_SYSTEM_PROMPT)


def build_user_message(observation: dict, task_id: str, env_name: str) -> str:
    """
    Build the user message from the current observation.

    Args:
        observation: The observation dict from the environment.
        task_id: Current task identifier.
        env_name: Current environment name.

    Returns:
        Formatted user message string for the LLM.
    """
    obs_json = json.dumps(observation, indent=2, default=str)
    return (
        f"Environment: {env_name}\n"
        f"Task: {task_id}\n\n"
        f"Current observation:\n{obs_json}\n\n"
        f"Respond with a valid JSON action as described in the system prompt."
    )


def call_llm(system_prompt: str, user_message: str, retries: int = 3) -> str:
    """
    Call the LLM via the OpenAI client and return the raw response text.

    Retries on rate limit or connection errors up to `retries` times with exponential backoff.

    Args:
        system_prompt: The system prompt for this environment.
        user_message: The user message with observation.
        retries: Number of retry attempts on failure.

    Returns:
        Raw response string from the LLM.
    """
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.1,
                max_tokens=1500,
                timeout=90,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            if attempt < retries:
                wait = (2 ** attempt) + random.uniform(0, 1)
                print(
                    f"[WARN] LLM call failed (attempt {attempt + 1}/{retries + 1}): {exc}. "
                    f"Retrying in {wait:.1f}s...",
                    flush=True,
                )
                time.sleep(wait)
            else:
                raise


def parse_action(raw_response: str) -> dict:
    """
    Parse the LLM response into a valid action dict.

    Attempts to extract a JSON object from the response. Falls back to a
    safe default action if parsing fails completely.

    Args:
        raw_response: Raw string response from the LLM.

    Returns:
        Action dict with 'action_type' and 'payload' keys.
    """
    if not raw_response:
        return {"action_type": "default", "payload": {}}

    # Strip markdown fences if present
    text = raw_response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last fence lines
        lines = [l for l in lines if not l.startswith("```")]
        text = "\n".join(lines).strip()

    # Try full parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "action_type" in parsed and "payload" in parsed:
            return parsed
    except json.JSONDecodeError:
        pass

    # Try to find the outermost JSON object in the text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return {
                    "action_type": parsed.get("action_type", "extract"),
                    "payload": parsed.get("payload", parsed),
                }
        except json.JSONDecodeError:
            pass

    # Last resort: attempt to reconstruct a partial payload from key patterns
    # This rescues cases where the LLM outputs near-valid JSON with minor typos
    extracted_fields = {}
    confidence_scores = {}
    kv_pattern = re.compile(r'"([\w_]+)"\s*:\s*"([^"]+)"')
    num_pattern = re.compile(r'"([\w_]+)"\s*:\s*([0-9.]+)')
    for match in kv_pattern.finditer(text):
        key, val = match.group(1), match.group(2)
        if key not in ("action_type",): 
            extracted_fields[key] = val
    for match in num_pattern.finditer(text):
        key, val = match.group(1), match.group(2)
        try:
            confidence_scores[key] = float(val)
        except ValueError:
            pass

    if extracted_fields:
        return {
            "action_type": "extract",
            "payload": {
                "extracted_fields": extracted_fields,
                "confidence_scores": confidence_scores,
                "notes": "Partial extraction recovered from malformed LLM output."
            }
        }

    return {"action_type": "default", "payload": {}}


def call_server(method: str, path: str, **kwargs) -> dict:
    """
    Make an HTTP request to the OpenEnv server.

    Args:
        method: HTTP method ('GET' or 'POST').
        path: URL path (e.g. '/reset', '/step', '/envs').
        **kwargs: Additional arguments passed to httpx.request.

    Returns:
        Parsed JSON response dict.

    Raises:
        httpx.HTTPStatusError: If the server returns a non-2xx status.
        Exception: On connection failure.
    """
    url = f"{SERVER_URL}{path}"
    with httpx.Client(timeout=30.0) as http_client:
        response = http_client.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json()


# ---------------------------------------------------------------------------
# Mandatory Stdout Log Functions
# ---------------------------------------------------------------------------

def log_start(task_id: str, env_name: str) -> None:
    """
    Emit the mandatory [START] log line.

    Format: [START] task=<task_id> env=<env_name> model=<model_name>

    CRITICAL: task= value must exactly match the id: in openenv.yaml.
    The cloud validator parses this line to count evaluated tasks.

    Args:
        task_id: Exact task identifier from TaskSpec.id.
        env_name: Exact environment name from ENV_NAME.
    """
    print(
        f"[START] task={task_id} env={env_name} model={MODEL_NAME}",
        flush=True,
    )


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    """
    Emit a [STEP] log line after each environment step.

    Format: [STEP] step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>

    Args:
        step: Current step number.
        action: String representation of the action taken.
        reward: Step reward (formatted to 2 decimal places).
        done: Whether the episode is complete.
        error: Error message or None.
    """
    done_str = "true" if done else "false"
    error_str = error if error else "null"
    # Sanitise action string — no embedded newlines
    action_clean = str(action).replace("\n", " ").replace("\r", "")[:200]
    
    # Clamp strictly to (0.01, 0.99) — validator penalizes binary 0.0 or 1.0
    clamped_reward = max(0.01, min(0.99, reward))
    
    print(
        f"[STEP] step={step} action={action_clean} reward={clamped_reward:.2f} "
        f"done={done_str} error={error_str}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    """
    Emit the mandatory [END] log line. Always called in finally block.

    Format: [END] success=<true|false> steps=<n> score=<0.00> rewards=<r1,r2,...>

    Args:
        success: Whether the episode achieved threshold reward.
        steps: Total steps taken.
        score: Final episode score, clamped to [0.01, 0.99], 2 decimal places.
        rewards: List of per-step rewards collected.
    """
    success_str = "true" if success else "false"

    # Score must be strictly between 0 and 1 — validator checks this field
    clamped_score = round(max(0.01, min(0.99, score)), 2)

    # Per-step rewards, each clamped to [0.01, 0.99], 2 decimal places
    clamped_rewards = [round(max(0.01, min(0.99, r)), 2) for r in rewards]
    rewards_str = ",".join(f"{r:.2f}" for r in clamped_rewards) if clamped_rewards else "0.01"

    print(
        f"[END] success={success_str} steps={steps} score={clamped_score:.2f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Episode Runner
# ---------------------------------------------------------------------------

def run_episode(env_name: str, task_id: str, max_steps: int, reward_threshold: float) -> None:
    """
    Run a single episode for the given environment and task.

    Follows the mandatory pattern:
      1. Print [START]
      2. POST /reset
      3. For each step: get LLM action, POST /step, print [STEP]
      4. Always print [END] in finally block

    Args:
        env_name: Environment name (e.g. 'email').
        task_id: Task identifier matching openenv.yaml id: field exactly.
        max_steps: Maximum steps for this task.
        reward_threshold: Minimum cumulative reward for success.
    """
    # TRAP 1 FIX: task= in [START] must exactly match the id: in openenv.yaml
    log_start(task_id=task_id, env_name=env_name)

    steps_taken = 0
    rewards_collected: List[float] = []
    success = False
    score = 0.01  # safe default if episode crashes before any step
    system_prompt = get_system_prompt(env_name)

    try:
        # --- Reset episode ---
        reset_response = call_server(
            "POST",
            "/reset",
            json={"env": env_name, "task": task_id},
        )
        observation = reset_response.get("observation", {})
        done = False

        # --- Step loop ---
        for step_num in range(1, max_steps + 1):
            if done:
                break

            # Get LLM action
            user_message = build_user_message(observation, task_id, env_name)
            try:
                raw_response = call_llm(system_prompt, user_message)
                action_dict = parse_action(raw_response)
            except Exception as llm_exc:  # noqa: BLE001
                action_dict = {"action_type": "default", "payload": {}}
                print(f"[WARN] LLM call failed on step {step_num}: {llm_exc}", flush=True)

            # Submit action to environment
            try:
                step_response = call_server(
                    "POST",
                    "/step",
                    json={"env": env_name, "action": action_dict},
                )
                # Clamp immediately — NEVER store raw 0.0 or 1.0 in rewards_collected
                raw_reward = float(step_response.get("reward", 0.01))
                reward = round(max(0.01, min(0.99, raw_reward)), 2)
                done = bool(step_response.get("done", False))
                error = step_response.get("error")
                observation = step_response.get("observation", observation)
            except Exception as step_exc:  # noqa: BLE001
                reward = 0.01
                done = True
                error = str(step_exc)

            rewards_collected.append(reward)
            steps_taken = step_num

            log_step(
                step=step_num,
                action=str(action_dict),
                reward=reward,
                done=done,
                error=error,
            )

            if done:
                break

        # Compute score — mean of clamped rewards, strictly within [0.01, 0.99]
        score = round(max(0.01, min(0.99, sum(rewards_collected) / len(rewards_collected))), 2) if rewards_collected else 0.01
        success = score >= reward_threshold

    except Exception as exc:  # noqa: BLE001
        # Catch-all for reset failures, server errors, etc.
        print(f"[WARN] Episode error for {env_name}/{task_id}: {exc}", flush=True)
        success = False

    finally:
        # CRITICAL: [END] must always be printed, even on crash
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards_collected)


# ---------------------------------------------------------------------------
# Main — Dynamic Task Discovery
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Main entry point for the inference script.

    1. Calls GET /envs to dynamically discover all registered environments and tasks.
    2. Iterates over all environments and tasks (easy → medium → hard).
    3. Runs one episode per task using run_episode().
    4. Never hardcodes environment names or task IDs.

    Exits with code 0 on completion. Any fatal errors print to stdout and exit non-zero.
    """
    print(f"[INFO] Universal OpenEnv Inference", flush=True)
    print(f"[INFO] Server: {SERVER_URL}", flush=True)
    print(f"[INFO] Model: {MODEL_NAME}", flush=True)
    print(f"[INFO] API Base: {API_BASE_URL}", flush=True)

    # Wait for server to be ready (retry up to 30 seconds)
    for attempt in range(10):
        try:
            health = call_server("GET", "/health")
            print(f"[INFO] Server healthy. Envs: {health.get('registered_envs', [])}", flush=True)
            break
        except Exception as exc:  # noqa: BLE001
            if attempt < 9:
                print(f"[INFO] Waiting for server (attempt {attempt + 1}/10)... {exc}", flush=True)
                time.sleep(3)
            else:
                print(f"[ERROR] Server not available after 30s: {exc}", flush=True)
                sys.exit(1)

    # Dynamic task discovery — NEVER hardcoded
    try:
        manifest = call_server("GET", "/envs")
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to fetch /envs manifest: {exc}", flush=True)
        sys.exit(1)

    environments = manifest.get("environments", [])
    if not environments:
        print("[ERROR] No environments found in manifest. Check server logs.", flush=True)
        sys.exit(1)

    print(f"[INFO] Discovered {len(environments)} environment(s).", flush=True)

    total_tasks = 0
    total_success = 0

    for env_entry in environments:
        env_name = env_entry["name"]
        tasks = env_entry.get("tasks", [])

        print(f"\n[INFO] === Environment: {env_name} ({len(tasks)} tasks) ===", flush=True)

        for task_entry in tasks:
            task_id = task_entry["id"]          # TRAP 4: use 'id' not 'name'
            max_steps = task_entry.get("max_steps", 10)
            reward_threshold = task_entry.get("reward_threshold", 0.5)
            difficulty = task_entry.get("difficulty", "unknown")

            print(f"[INFO] Task: {task_id} (difficulty={difficulty}, max_steps={max_steps})", flush=True)

            run_episode(
                env_name=env_name,
                task_id=task_id,
                max_steps=max_steps,
                reward_threshold=reward_threshold,
            )
            total_tasks += 1

    print(f"\n[INFO] Inference complete. Total tasks evaluated: {total_tasks}", flush=True)


if __name__ == "__main__":
    main()
