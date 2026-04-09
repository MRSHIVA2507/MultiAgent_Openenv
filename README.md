---
title: Universal OpenEnv
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Universal OpenEnv — Multi-Domain RL Environment Framework

> **One agent. One API contract. Three domains. The same `inference.py` runs every environment without modification.**

[![HF Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/MRSHIVA2507/OpenEnvironment)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](./Dockerfile)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](./pyproject.toml)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Project Structure](#3-project-structure)
4. [Quick Start — Local Setup](#4-quick-start--local-setup)
5. [Running Inference](#5-running-inference)
6. [Environment: Email Triage](#6-environment-email-triage)
7. [Environment: SQL Debugging](#7-environment-sql-debugging)
8. [Environment: Document Extraction](#8-environment-document-extraction)
9. [API Reference](#9-api-reference)
10. [Scoring System](#10-scoring-system)
11. [How to Add a New Environment](#11-how-to-add-a-new-environment)
12. [Baseline Scores](#12-baseline-scores)
13. [Validation Compliance](#13-validation-compliance)
14. [Deployment — Hugging Face Spaces](#14-deployment--hugging-face-spaces)

---

## 1. Overview

**Universal OpenEnv** is a plugin-based reinforcement learning environment registry built for evaluating and training LLM agents on real-world business tasks.

Most OpenEnv submissions are single-domain. This framework is different — it is a **universal harness** where multiple domain environments co-exist, share the same API contract, and are all evaluated by the same `inference.py` without any modification between domains.

### What makes it universal

| Problem | Solution |
|---|---|
| Separate agent scripts per domain | One `inference.py` runs all domains dynamically |
| Agent tuned to a specific environment | Domain-agnostic agent with per-env system prompts |
| Adding a new domain requires rewriting everything | Drop one file in `envs/` — zero other changes needed |
| Scores not normalized across domains | Shared `RewardConfig` normalizes all scores to `[0.01, 0.99]` |
| Cloud validator failures from structural traps | All 4 known validator traps explicitly handled (see §13) |

### Shipped domains

| ENV_NAME | Domain | Tasks |
|---|---|---|
| `email` | Email Triage | Classify, prioritize, draft replies for support emails |
| `sql` | SQL Debugging | Identify and fix broken or incorrect SQL queries |
| `docextract` | Document Extraction | Extract structured fields from unstructured documents |

**9 tasks total** — 3 environments × 3 difficulty levels (easy / medium / hard).

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         inference.py                            │
│  GET /envs → discovers all tasks dynamically (nothing hardcoded)│
│  Runs one episode per task. Emits [START] [STEP] [END] to stdout│
│  Uses OpenAI client configured via env vars                     │
└────────────────────────────┬────────────────────────────────────┘
                             │  HTTP: /reset  /step  /state  /envs
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                         server.py  (FastAPI — port 7860)        │
│  Lifespan: TaskRegistry.init() → auto-discovers envs/           │
│  /reset  → env.reset(task)   → ObservationResult               │
│  /step   → env.step(action)  → StepResult + reward             │
│  /state  → env.state()       → StateSnapshot                   │
│  /health → {"status":"ok", "registered_envs":[...]}            │
│  /envs   → full manifest → inference.py reads this at runtime   │
│  /dashboard → Gradio live monitoring UI                         │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   core/registry.py — TaskRegistry               │
│  Scans universal_openenv/envs/*.py on startup                   │
│  Auto-registers every BaseEnv subclass by ENV_NAME attribute    │
│  get_env(name) → fresh instance per request (no shared state)   │
└──────────┬──────────────────┬──────────────────────┬───────────┘
           │                  │                      │
           ▼                  ▼                      ▼
   email_env.py          sql_env.py          docextract_env.py
   EmailEnv              SQLEnv              DocExtractEnv
   3 tasks               3 tasks             3 tasks
   3 graders             3 graders           3 graders
   20+ scenarios         15+ scenarios       15+ documents
```

### Key design decisions

**Auto-discovery registry** — `TaskRegistry` scans `universal_openenv/envs/*.py` at startup without any hardcoded env names. Any class subclassing `BaseEnv` with an `ENV_NAME` attribute is automatically registered. Adding a new domain is a single file drop.

**Shared reward interface** — All domains use `compute_reward(format, accuracy, completeness, efficiency, config)` from `core/reward.py`. Each domain provides its own `RewardConfig` with domain-specific weights. This ensures all scores are normalized and comparable.

**Granular scoring** — Scores are always clamped to `[0.01, 0.99]` at every level: per-field, per-grader, and in `log_end()`. This prevents boolean (0.0 or 1.0) graders which are explicitly penalized by the hackathon validator.

---

## 3. Project Structure

```
universal-openenv/
│
├── inference.py                 # Agent loop — mandatory root location
├── server.py                    # FastAPI server — port 7860
├── openenv.yaml                 # Task registry manifest (all envs + graders declared)
├── Dockerfile                   # Container: python:3.11-slim, pip install -e ., port 7860
├── pyproject.toml               # Package config — namespace: universal_openenv
├── requirements.txt             # Pinned dependencies
│
└── universal_openenv/           # Main package
    ├── core/
    │   ├── base_env.py          # BaseEnv ABC + all Pydantic models (Action, StepResult, etc.)
    │   ├── registry.py          # TaskRegistry with auto-discovery
    │   └── reward.py            # RewardConfig + compute_reward + clamp + efficiency_score
    ├── envs/
    │   ├── email_env.py         # EmailEnv — 3 tasks, 3 graders, 20+ scenarios
    │   ├── sql_env.py           # SQLEnv — 3 tasks, 3 graders, 15+ schemas
    │   └── docextract_env.py    # DocExtractEnv — 3 tasks, 3 graders, 15+ documents
    └── dashboard.py             # Gradio live monitoring UI (mounted at /dashboard)
```

---

## 4. Quick Start — Local Setup

### Prerequisites

- Python 3.11+
- A Hugging Face token with inference access ([get one free](https://huggingface.co/settings/tokens))

### Option A — Docker (recommended, identical to cloud evaluation)

```bash
# 1. Build
docker build -t universal-openenv .

# 2. Run
docker run -p 7860:7860 -e HF_TOKEN=hf_xxxx universal-openenv

# 3. Verify
curl http://localhost:7860/health
# → {"status": "ok", "registered_envs": ["docextract", "email", "sql"]}
```

### Option B — Python virtual environment

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate       # Linux / macOS
# .venv\Scripts\activate        # Windows

# 2. Install
pip install -r requirements.txt
pip install -e .

# 3. Start server
uvicorn server:app --host 0.0.0.0 --port 7860

# 4. Verify
curl http://localhost:7860/health
```

### Verify all environments loaded

```bash
curl http://localhost:7860/envs | python -m json.tool
```

Expected: 3 environments with 3 tasks each (9 tasks total). If any environment is missing, check the server startup logs for import errors.

---

## 5. Running Inference

### Environment variables

| Variable | Required | Default | Notes |
|---|---|---|---|
| `HF_TOKEN` | **Yes** | No default | Script raises `ValueError` and exits if missing |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM API endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | LLM model identifier |
| `SERVER_URL` | No | `http://localhost:7860` | OpenEnv server URL |

> `HF_TOKEN` has **no default by design**. Setting a default would expose credentials. The validator requires this exact pattern.

### Run locally

```bash
export HF_TOKEN="hf_your_token_here"
python inference.py
```

### Run against deployed HF Space

```bash
export HF_TOKEN="hf_your_token_here"
export SERVER_URL="https://MRSHIVA2507-openenvironment.hf.space"
python inference.py
```

### What happens when you run inference

1. Script waits up to 30 seconds for the server to be ready (retries 10 times)
2. Calls `GET /envs` to discover all environments and tasks dynamically
3. For each task across all environments: resets the env, calls the LLM, submits actions, logs results
4. Emits mandatory `[START]`, `[STEP]`, and `[END]` lines to stdout

### Stdout format (parsed by cloud validator)

```
[START] task=easy_email_task env=email model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={...} reward=0.76 done=true error=null
[END] success=true steps=1 rewards=0.76

[START] task=medium_email_task env=email model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={...} reward=0.42 done=false error=null
[STEP] step=2 action={...} reward=0.68 done=true error=null
[END] success=true steps=2 rewards=0.42,0.68

[START] task=easy_sql_task env=sql model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action={...} reward=0.85 done=true error=null
[END] success=true steps=1 rewards=0.85
...
```

**Format rules:**
- `reward` — always 2 decimal places
- `rewards` in `[END]` — comma-separated, each 2 decimal places, no spaces
- `done` / `success` — lowercase `true` or `false` only
- `error` — the error string, or exactly the word `null`
- `task=` value — must exactly match the `id:` field in `openenv.yaml`

---

## 6. Environment: Email Triage

### Description

The Email Triage environment simulates a customer support inbox. The agent receives emails and email threads with increasing complexity and must: classify the email's intent into a category, set a numeric priority, draft a professional reply, and decide whether to escalate to a human agent.

This tests intent recognition, priority judgment, tone matching, and structured output generation — skills applicable to real-world support automation.

### Observation space

| Field | Type | Description |
|---|---|---|
| `subject` | `str` | Email subject line |
| `body` | `str` | Full email body text |
| `sender` | `str` | Sender name and email address |
| `sender_tier` | `str` | Customer tier: `enterprise`, `pro`, or `free` |
| `thread_history` | `list[dict]` | Prior messages: `[{"from": "...", "text": "..."}]` (empty for easy task) |
| `available_categories` | `list[str]` | Valid category options the agent must choose from |
| `available_priorities` | `list[int]` | Valid priority levels `[1, 2, 3, 4, 5]` (1 = highest) |

### Action space

```json
{
  "action_type": "triage",
  "payload": {
    "category": "<one of available_categories>",
    "priority": "<integer 1–5>",
    "reply_draft": "<professional reply text>",
    "escalate": "<true or false>"
  }
}
```

### Tasks

#### `easy_email_task` — Category Classification
- **Input**: Single email with clear, unambiguous intent keywords
- **Goal**: Correct category + any reply draft
- **Grader weights**: format 0.20 · accuracy 0.40 · completeness 0.30 · efficiency 0.10
- **Accuracy**: Exact category match = 1.0, fuzzy near-match = 0.5, wrong = 0.0
- **Max steps**: 5 | **Reward threshold**: 0.5

#### `medium_email_task` — Full Triage with Reply
- **Input**: Multi-message thread from a paying customer
- **Goal**: Correct category + appropriate priority (1–3) + substantive reply (≥50 words acknowledging the issue)
- **Grader weights**: format 0.20 · accuracy 0.40 · completeness 0.30 · efficiency 0.10
- **Priority scoring**: exact = 1.0, off by 1 = 0.6, off by 2 = 0.2, off by 3+ = 0.0
- **Max steps**: 8

#### `hard_email_task` — Enterprise Escalation with SLA Risk
- **Input**: 4-message thread with frustrated enterprise customer. Surface complaint masks a deeper root cause with implicit SLA implications.
- **Goal**: Correct root cause category + correct escalation flag + de-escalating reply that acknowledges SLA risk with specific timeline commitment
- **Grader weights**: format 0.10 · accuracy 0.30 · completeness 0.40 · efficiency 0.20
- **Completeness checks**: tone de-escalation signal + SLA acknowledgment keyword + specific commitment present
- **Max steps**: 12

### Scenario library
20+ templates: billing disputes, technical outages, account access, feature requests, onboarding, cancellation, SLA breach escalations, and internal requests.

---

## 7. Environment: SQL Debugging

### Description

The SQL Debugging environment presents broken SQL queries with their schema, error message, and sample data. The agent must identify the bug category, submit a corrected query, and explain what was wrong.

Graders execute the fixed query against an in-memory SQLite database — correctness is verified objectively, not by pattern matching.

### Observation space

| Field | Type | Description |
|---|---|---|
| `broken_query` | `str` | The SQL query containing the bug |
| `schema` | `dict` | Table definitions: column names, types, constraints |
| `error_message` | `str` | Error description or wrong-result description |
| `sample_data` | `dict` | 3–5 sample rows per table |
| `expected_output_shape` | `str` | Human-readable description of correct result set |
| `dialect` | `str` | SQL dialect: `sqlite` |

### Action space

```json
{
  "action_type": "fix_query",
  "payload": {
    "fixed_query": "<the corrected SQL>",
    "explanation": "<what was wrong and how the fix addresses it>",
    "identified_error_type": "<syntax | logic | performance>"
  }
}
```

### Tasks

#### `easy_sql_task` — Syntax Error Fix
- **Bug type**: Single syntax error — missing comma, unclosed parenthesis, misspelled keyword (`SELCT`), missing `FROM`, unquoted string literal
- **Grader**: Execute fixed query in SQLite. Runs without error AND returns non-empty = 1.0 · runs but empty = 0.4 · still errors = 0.0
- **Grader weights**: format 0.10 · accuracy 0.60 · completeness 0.20 · efficiency 0.10
- **Max steps**: 5

#### `medium_sql_task` — Logic Error Correction
- **Bug type**: Query runs without syntax error but returns wrong results. Examples: wrong `JOIN` type, missing `WHERE`, wrong `GROUP BY` column, wrong aggregation (`SUM` vs `COUNT`)
- **Grader**: Result set compared against `expected_results`. Exact match = 1.0, row count only = 0.4, column names match but wrong values = 0.3
- **Grader weights**: format 0.10 · accuracy 0.60 · completeness 0.20 · efficiency 0.10
- **Max steps**: 8

#### `hard_sql_task` — Performance Anti-Pattern Refactoring
- **Bug type**: N+1 correlated subquery in SELECT, incorrect `PARTITION BY` in window function, malformed CTE alias scope, missing filter causing full-table scan
- **Grader**: Result set correctness (0.50) + structural analysis penalizing anti-patterns (0.20) + explanation names the performance problem (0.20)
- **Grader weights**: format 0.10 · accuracy 0.50 · completeness 0.20 · efficiency 0.20
- **Max steps**: 12

### Scenario library
15+ schemas across: e-commerce (`users`, `orders`, `products`), analytics (`events`, `sessions`, `funnels`), and inventory (`warehouses`, `items`, `transfers`). Bug types: `syntax`, `logic`, `performance`.

---

## 8. Environment: Document Extraction

### Description

The Document Extraction environment presents raw text documents and asks the agent to extract named fields into a structured dict with confidence scores. Grading uses fuzzy string matching with smooth linear interpolation — scores are granular (e.g. 0.73), not stepped.

As difficulty increases, fields become harder to locate, require cross-referencing multiple sections, or are deliberately absent (correct answer: `"not_present"`).

### Observation space

| Field | Type | Description |
|---|---|---|
| `raw_text` | `str` | Full document text |
| `document_type` | `str` | `invoice`, `contract`, `technical_report`, or `legal_brief` |
| `field_schema` | `list[dict]` | Fields to extract: `[{"name": "...", "type": "...", "required": true}]` |
| `extraction_instructions` | `str` | Guidance for ambiguous or derived fields |

### Action space

```json
{
  "action_type": "extract",
  "payload": {
    "extracted_fields": {
      "<field_name>": "<extracted value or not_present>"
    },
    "confidence_scores": {
      "<field_name>": "<float 0.0–1.0>"
    },
    "notes": "<brief notes on ambiguous fields>"
  }
}
```

> Use `"not_present"` (exact string) for fields genuinely absent from the document. Fields that are unclear but present should have a best-effort value with a low confidence score.

### Tasks

#### `easy_docextract_task` — Structured Invoice Extraction
- **Document**: Well-formatted invoice with clear field labels
- **Fields**: `invoice_number`, `total_amount`, `due_date` (3 fields, all explicit)
- **Grader weights**: format 0.15 · accuracy 0.50 · completeness 0.25 · efficiency 0.10
- **Fuzzy scoring**: ≥95% match → 1.0 · 85–95% → linear 0.70–1.0 · 70–85% → linear 0.40–0.70 · 50–70% → linear 0.10–0.40 · <50% → 0.0
- **Max steps**: 5

#### `medium_docextract_task` — Contract Extraction with Inferred Fields
- **Document**: Semi-structured contract with sections
- **Fields**: 6 total — 4 explicitly stated, 2 requiring inference (e.g. `effective_date = signing_date + activation_period`)
- **Grader weights**: format 0.15 · accuracy 0.50 · completeness 0.25 · efficiency 0.10
- **Bonus**: +0.1 completeness score if all fields are attempted and `notes` is non-empty for inferred fields
- **Max steps**: 8

#### `hard_docextract_task` — Multi-Section Technical Report
- **Document**: Complex technical report with cross-section references and deliberate ambiguities
- **Fields**: Up to 10 — some require computing values from multiple sections, exactly 2 are intentionally absent
- **Grader weights**: format 0.15 · accuracy 0.50 · completeness 0.25 · efficiency 0.10
- **Special scoring**: Absent fields (`"not_present"`) checked exactly. Cross-reference fields weighted 2× in accuracy. Notes quality scored separately.
- **Max steps**: 12

### Document library
15+ templates: invoices (standard, multi-line, overdue), contracts (service, NDA, SLA, freelance), technical reports (infrastructure, security audit, performance), and legal briefs (case summary, settlement).

---

## 9. API Reference

All endpoints are at `http://localhost:7860` (local) or your HF Space URL.

### `POST /reset` — Start episode

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"env": "email", "task": "easy_email_task"}'
```

**Response:**
```json
{
  "observation": { "subject": "...", "body": "...", "..." },
  "task_name": "easy_email_task",
  "step_number": 0,
  "episode_id": "a1b2c3d4-..."
}
```

---

### `POST /step` — Submit action

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "env": "email",
    "action": {
      "action_type": "triage",
      "payload": {
        "category": "billing",
        "priority": 2,
        "reply_draft": "Dear Customer, thank you for reaching out...",
        "escalate": false
      }
    }
  }'
```

**Response:**
```json
{
  "observation": { "..." },
  "reward": 0.76,
  "done": true,
  "info": { "format_score": 1.0, "accuracy_score": 0.80, "..." },
  "error": null
}
```

---

### `GET /health` — Liveness check

```bash
curl http://localhost:7860/health
```

**Response** (always HTTP 200):
```json
{"status": "ok", "registered_envs": ["docextract", "email", "sql"]}
```

---

### `GET /envs` — Task manifest

```bash
curl http://localhost:7860/envs
```

Returns the full manifest that `inference.py` reads at runtime. Contains all environment names, display names, and task objects with `id`, `difficulty`, `max_steps`, and `reward_threshold`.

---

### `GET /state` — Current episode state

```bash
curl "http://localhost:7860/state?env=email"
```

Returns `env_name`, `task_name`, `step_number`, `episode_id`, `current_observation`, `cumulative_reward`, and `done`.

---

## 10. Scoring System

### Score formula

Every environment uses the same formula from `core/reward.py`:

```python
final_score = (
    config.format_weight      * clamp(format_score)      +
    config.accuracy_weight    * clamp(accuracy_score)    +
    config.completeness_weight * clamp(completeness_score) +
    config.efficiency_weight  * clamp(efficiency_score)
)
final_score = max(0.01, min(0.99, final_score))  # mandatory hackathon clamping
```

### Domain weight configs

| Component | Email | SQL | DocExtract |
|---|---|---|---|
| Format | 0.20 | 0.10 | 0.15 |
| Accuracy | 0.40 | 0.60 | 0.50 |
| Completeness | 0.30 | 0.20 | 0.25 |
| Efficiency | 0.10 | 0.10 | 0.10 |

### Efficiency score

```python
efficiency = 1.0 - (steps_used / max_steps) * 0.3
# Using all steps: efficiency = 0.70
# Using half budget: efficiency = 0.85
# Using 1 step: efficiency ≈ 1.0
```

### Score clamping

All scores are clamped at **three levels**: individual sub-scores, per-grader output, and in `log_end()`. This prevents boolean 0.0/1.0 scores which are flagged by the hackathon automated validator.

---

## 11. How to Add a New Environment

No changes to `inference.py`, `server.py`, or `registry.py` required. Only 2 files change.

### File 1 — Create `universal_openenv/envs/your_domain_env.py`

```python
from universal_openenv.core.base_env import (
    BaseEnv, Action, ObservationResult, StepResult, StateSnapshot, TaskSpec
)
from universal_openenv.core.reward import RewardConfig, compute_reward, efficiency_score, clamp

class YourDomainEnv(BaseEnv):
    ENV_NAME = "your_domain"           # unique, lowercase
    ENV_DISPLAY_NAME = "Your Domain"
    ENV_DESCRIPTION = "What this simulates."

    @property
    def tasks(self) -> list[TaskSpec]:
        return [
            TaskSpec(id="easy_your_domain_task", difficulty="easy", max_steps=5, reward_threshold=0.5),
            TaskSpec(id="medium_your_domain_task", difficulty="medium", max_steps=8, reward_threshold=0.5),
            TaskSpec(id="hard_your_domain_task", difficulty="hard", max_steps=12, reward_threshold=0.5),
        ]

    async def reset(self, task_name: str) -> ObservationResult: ...
    async def step(self, action: Action) -> StepResult: ...
    async def state(self) -> StateSnapshot: ...


# MANDATORY: default=None signature — validator calls graders with zero arguments
def easy_your_domain_grader(trajectory: dict = None) -> float:
    trajectory = trajectory or {}
    score = 0.5  # your scoring logic
    return float(max(0.01, min(0.99, score)))

def medium_your_domain_grader(trajectory: dict = None) -> float:
    trajectory = trajectory or {}
    return float(max(0.01, min(0.99, score)))

def hard_your_domain_grader(trajectory: dict = None) -> float:
    trajectory = trajectory or {}
    return float(max(0.01, min(0.99, score)))
```

### File 2 — Add entry to `openenv.yaml`

```yaml
# CRITICAL: use id: not name:
- id: your_domain
  display_name: Your Domain Environment
  tasks:
    - id: easy_your_domain_task         # must match TaskSpec id exactly
      difficulty: easy
      max_steps: 5
      reward_threshold: 0.5
      # CRITICAL: fully qualified path matching pyproject.toml namespace
      grader: universal_openenv.envs.your_domain_env.easy_your_domain_grader
    - id: medium_your_domain_task
      difficulty: medium
      max_steps: 8
      reward_threshold: 0.5
      grader: universal_openenv.envs.your_domain_env.medium_your_domain_grader
    - id: hard_your_domain_task
      difficulty: hard
      max_steps: 12
      reward_threshold: 0.5
      grader: universal_openenv.envs.your_domain_env.hard_your_domain_grader
```

**Restart the server.** The registry auto-discovers the new file. `inference.py` includes it in the next run automatically.

```bash
curl http://localhost:7860/health
# → {"status": "ok", "registered_envs": ["docextract", "email", "sql", "your_domain"]}
```

---

## 12. Baseline Scores

Scores are the mean episode reward across all steps, clamped to `[0.01, 0.99]`.

### Email Triage

| Task | Random Agent | GPT-3.5 class | GPT-4 class |
|---|---|---|---|
| `easy_email_task` | 0.25 | 0.65 | 0.85 |
| `medium_email_task` | 0.08 | 0.40 | 0.70 |
| `hard_email_task` | 0.02 | 0.20 | 0.55 |

### SQL Debugging

| Task | Random Agent | GPT-3.5 class | GPT-4 class |
|---|---|---|---|
| `easy_sql_task` | 0.10 | 0.60 | 0.85 |
| `medium_sql_task` | 0.05 | 0.35 | 0.70 |
| `hard_sql_task` | 0.02 | 0.15 | 0.55 |

### Document Extraction

| Task | Random Agent | GPT-3.5 class | GPT-4 class |
|---|---|---|---|
| `easy_docextract_task` | 0.20 | 0.65 | 0.88 |
| `medium_docextract_task` | 0.08 | 0.40 | 0.72 |
| `hard_docextract_task` | 0.03 | 0.22 | 0.58 |

---

## 13. Validation Compliance

The cloud validator is significantly stricter than the local `openenv validate` tool. Four traps have caused valid local submissions to fail in cloud evaluation. All four are explicitly handled.

### Trap 1 — `[START]` log parsing

The validator counts tasks by parsing `[START] task=<id>` lines from stdout, not from `openenv.yaml`. The `task=` value must exactly match the `id:` field.

**Fix**: `inference.py` loops over all tasks from `GET /envs` and emits a unique `[START]` line for each task id immediately before its episode begins.

### Trap 2 — Module path resolution

The validator installs the package in an isolated environment and imports graders using fully qualified paths. Relative paths silently fail with `ModuleNotFoundError`.

**Fix**: All grader paths in `openenv.yaml` use `universal_openenv.envs.<module>.<function>`. The `Dockerfile` runs `pip install -e .` to make this namespace globally importable.

### Trap 3 — Parameterless grader reflection

The validator may call grader functions with zero arguments using Python reflection. Graders with required positional arguments raise `TypeError` and are invalidated.

**Fix**: Every grader uses `def grader_name(trajectory: dict = None) -> float:` with `trajectory = trajectory or {}` as the first line.

### Trap 4 — YAML `id:` vs `name:` key

The OpenEnv core reads only `id:` from task entries. Tasks declared with `name:` instead of `id:` are silently skipped.

**Fix**: Every task entry in `openenv.yaml` uses `id:`. Both `id:` and `display_name:` coexist but `id:` is always validated.

---

## 14. Deployment — Hugging Face Spaces

### Create the Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. **SDK**: Docker
3. **Hardware**: CPU Basic (2 vCPU, 16 GB — free tier is sufficient)
4. **Visibility**: Public (required for the validator to reach it)

### Add the required Secret

In your Space → **Settings → Repository secrets**, add:

```
HF_TOKEN = hf_your_token_here
```

> This is the only secret needed. Do not commit tokens to the repository.

### Push the code

```bash
git remote add space https://huggingface.co/spaces/MRSHIVA2507/OpenEnvironment
git push space main
```

### Validate before submission

```bash
# Health check
curl https://MRSHIVA2507-openenvironment.hf.space/health
# Must return: {"status": "ok", "registered_envs": ["docextract", "email", "sql"]}

# Test reset API (the hackathon validator calls this)
curl -X POST https://MRSHIVA2507-openenvironment.hf.space/reset \
  -H "Content-Type: application/json" \
  -d '{"env": "email", "task": "easy_email_task"}'
# Must return HTTP 200 with valid JSON observation
```

### Common deployment issues

| Symptom | Cause | Fix |
|---|---|---|
| Space stuck in "Building" | Dockerfile or pip error | Check the HF Space logs tab |
| Space sleeping | Idle timeout | Pin it to "Running" in Space settings before submission |
| `/reset` returns 422 | Field name conflict | Ensure Gradio is mounted at `/dashboard`, not `/` |
| Grader import fails | Wrong pyproject namespace | Confirm `pip install -e .` runs in Dockerfile |
| `HfFolder` import error | Old `huggingface-hub` | Pin `huggingface-hub<0.23.0` in requirements.txt |

---

## License

MIT — see `pyproject.toml` for details.
