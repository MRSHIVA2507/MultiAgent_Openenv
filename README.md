---
title: Universal OpenEnv
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Universal OpenEnv — Multi-Domain RL Environment Framework

> **One agent. One inference.py. One API contract. N environments.**
>
> A universal benchmark harness where a single frontier LLM agent operates identically
> across all domains. New domains are added by dropping one file into `envs/`. Zero
> changes to inference.py, server.py, or the router are ever required.

---

## 1. Overview

Universal OpenEnv is a **plugin-based reinforcement learning environment registry** built
for evaluating and training LLM-based agents on real-world business tasks.

### Why "Universal"?
- **One agent** (`inference.py`) runs any task across any registered environment without modification.
- **One API contract** — `POST /reset`, `POST /step`, `GET /state` — with identical request/response schemas across all domains.
- **Auto-discovery** — The server scans `universal_openenv/envs/*.py` at startup and registers every `BaseEnv` subclass it finds. No manual registry entries needed.
- **Pluggable domains** — Adding a new environment requires exactly one file.

### Shipped Domains
| Domain | ENV_NAME | Tasks |
|---|---|---|
| Email Triage | `email` | Classify, prioritise, draft replies for support emails |
| SQL Debugging | `sql` | Identify and fix buggy SQL queries |
| Document Extraction | `docextract` | Extract structured fields from unstructured documents |

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        inference.py                             │
│   GET /envs → dynamic task list → run_episode() per task        │
│   OpenAI client + per-env system prompt → action JSON           │
│   [START][STEP][END] stdout format (parsed by cloud validator)  │
└────────────────────────────┬────────────────────────────────────┘
                             │  HTTP (POST /reset, POST /step)
┌────────────────────────────▼────────────────────────────────────┐
│                        server.py (FastAPI)                       │
│   Lifespan → TaskRegistry.init() → auto-discover envs/          │
│   POST /reset  →  env.reset(task)  →  ObservationResult        │
│   POST /step   →  env.step(action) →  StepResult               │
│   GET  /state  →  env.state()      →  StateSnapshot            │
│   GET  /health →  {"status": "ok", "registered_envs": [...]}   │
│   GET  /envs   →  full manifest (inference.py reads this)       │
└────────────────────────────┬────────────────────────────────────┘
                             │  instantiate per request
┌────────────────────────────▼────────────────────────────────────┐
│                      TaskRegistry                                │
│   Scans universal_openenv/envs/*.py at startup                  │
│   Finds all BaseEnv subclasses by ENV_NAME class attribute      │
│   get_env(name) → fresh instance (no shared state)              │
│   get_manifest() → JSON for GET /envs                           │
└────────────────────────────┬────────────────────────────────────┘
                             │
          ┌──────────────────┼──────────────────┐
          ▼                  ▼                  ▼
   EmailEnv            SQLEnv          DocExtractEnv
   email_env.py       sql_env.py      docextract_env.py
   (20+ scenarios)   (15+ scenarios)  (15+ documents)
   3 tasks + graders  3 tasks + graders  3 tasks + graders
```

### Package Structure
```
universal-openenv/
├── inference.py              # Agent script (root — mandatory location)
├── server.py                 # FastAPI server (port 7860)
├── openenv.yaml              # Task registry manifest
├── Dockerfile                # Container definition
├── requirements.txt          # Pinned dependencies
├── pyproject.toml            # Package config (namespace: universal_openenv)
└── universal_openenv/
    ├── core/
    │   ├── base_env.py       # BaseEnv ABC + all Pydantic models
    │   ├── registry.py       # TaskRegistry with auto-discovery
    │   └── reward.py         # RewardConfig + compute_reward + helpers
    └── envs/
        ├── email_env.py      # EmailEnv + 3 graders
        ├── sql_env.py        # SQLEnv + 3 graders
        └── docextract_env.py # DocExtractEnv + 3 graders
```

---

## 3. How to Run Locally

### With Docker (recommended)

```bash
# Build
docker build -t universal-openenv .

# Run (server only)
docker run -p 7860:7860 universal-openenv

# Verify liveness
curl http://localhost:7860/health
# → {"status": "ok", "registered_envs": ["docextract", "email", "sql"]}
```

### Without Docker

```bash
pip install -e .
uvicorn server:app --host 0.0.0.0 --port 7860 --workers 1
```

---

## 4. How to Run Inference

```bash
# Required
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx           # Your HF token or OpenAI API key

# Optional (have defaults)
export API_BASE_URL=https://api-inference.huggingface.co/v1
export MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
export SERVER_URL=http://localhost:7860        # Where the server is running

python inference.py
```

The script will:
1. Wait for the server to be ready (retries for up to 30s)
2. Fetch the task manifest from `GET /envs` — no hardcoded task lists
3. Run one episode per task (9 total: 3 envs × 3 tasks)
4. Emit `[START]`, `[STEP]`, and `[END]` lines to stdout

Expected stdout sample:
```
[INFO] Universal OpenEnv Inference
[INFO] Server: http://localhost:7860
[INFO] Model: meta-llama/Llama-3.1-8B-Instruct
[INFO] Server healthy. Envs: ['docextract', 'email', 'sql']
[INFO] === Environment: docextract (3 tasks) ===
[START] task=easy_docextract_task env=docextract model=meta-llama/Llama-3.1-8B-Instruct
[STEP] step=1 action=... reward=0.82 done=true error=null
[END] success=true steps=1 rewards=0.82
...
```

---

## 5. Environment: Email Triage

### Description
Simulates a customer support inbox. The agent receives emails of increasing
complexity and must classify intent, set priority, draft a professional reply,
and decide on escalation. Tests practical skills that real support-automation
agents require.

### Observation Space
| Field | Type | Description |
|---|---|---|
| `subject` | string | Email subject line |
| `body` | string | Full email body text |
| `sender` | string | Sender name and email address |
| `sender_tier` | string | Customer tier: `enterprise`, `pro`, or `free` |
| `thread_history` | list | Prior messages: `[{from, text}]` |
| `available_categories` | list | Valid category options to choose from |
| `available_priorities` | list | Valid priority integers `[1, 2, 3, 4, 5]` |

### Action Space
| Field | Type | Description |
|---|---|---|
| `action_type` | string | Always `"triage"` |
| `payload.category` | string | One of `billing`, `technical_support`, `account_access`, `feature_request`, `complaint`, `onboarding`, `cancellation`, `escalation` |
| `payload.priority` | integer | 1 (highest) to 5 (lowest) |
| `payload.reply_draft` | string | Professional reply text |
| `payload.escalate` | boolean | Whether to escalate to a human agent |

### Tasks

| Task ID | Difficulty | Max Steps | Description |
|---|---|---|---|
| `easy_email_task` | Easy | 5 | Single email, classify into one of 8 categories. Category strongly implied by keywords. |
| `medium_email_task` | Medium | 8 | Multi-message thread. Classify + set priority 1-3 + write a reply acknowledging the issue. |
| `hard_email_task` | Hard | 12 | 4-message enterprise escalation thread with SLA risk. Identify root cause, set escalation, write de-escalating reply that commits to timeline without over-promising. |

### Baseline Scores
| Task | Random Agent | GPT-3.5 | GPT-4 |
|---|---|---|---|
| easy_email_task | 0.25 | 0.65 | 0.85 |
| medium_email_task | 0.08 | 0.40 | 0.70 |
| hard_email_task | 0.02 | 0.20 | 0.55 |

---

## 6. Environment: SQL Debugging

### Description
Presents the agent with broken SQL queries across escalating bug categories.
The agent must identify the bug type, submit a corrected query, and explain the
error. Graders execute the fixed query against an in-memory SQLite database to
verify correctness objectively.

### Observation Space
| Field | Type | Description |
|---|---|---|
| `broken_query` | string | The SQL query containing the bug |
| `schema` | dict | Table definitions with column names and types |
| `error_message` | string | Error or wrong-result description |
| `sample_data` | dict | Small sample rows per table |
| `expected_output_shape` | string | Description of correct result set |
| `dialect` | string | SQL dialect (`sqlite`) |

### Action Space
| Field | Type | Description |
|---|---|---|
| `action_type` | string | Always `"fix_query"` |
| `payload.fixed_query` | string | The corrected SQL query |
| `payload.explanation` | string | What was wrong and how the fix addresses it |
| `payload.identified_error_type` | string | One of `syntax`, `logic`, `performance` |

### Tasks
| Task ID | Difficulty | Max Steps | Bug Type |
|---|---|---|---|
| `easy_sql_task` | Easy | 5 | Single syntax error (missing comma, unclosed paren, misspelled keyword, missing FROM, unquoted string) |
| `medium_sql_task` | Medium | 8 | Logic error (wrong JOIN type, missing WHERE, wrong GROUP BY, incorrect aggregation) |
| `hard_sql_task` | Hard | 12 | Performance anti-pattern (N+1 correlated subquery, wrong window function, missing filter, malformed CTE) |

### Baseline Scores
| Task | Random Agent | GPT-3.5 | GPT-4 |
|---|---|---|---|
| easy_sql_task | 0.10 | 0.60 | 0.85 |
| medium_sql_task | 0.05 | 0.35 | 0.70 |
| hard_sql_task | 0.02 | 0.15 | 0.55 |

---

## 7. Environment: Document Extraction

### Description
Presents the agent with unstructured and semi-structured documents and asks it
to extract specified fields. Grading uses fuzzy string matching to accommodate
minor formatting differences while still penalising wrong extractions. Tests
reading comprehension, structured output generation, and the ability to handle
absent fields (`"not_present"`) and inferred fields.

### Observation Space
| Field | Type | Description |
|---|---|---|
| `raw_text` | string | Full document text |
| `document_type` | string | `invoice`, `contract`, `technical_report`, `legal_brief` |
| `field_schema` | list | Fields to extract: `[{name, type, required}]` |
| `extraction_instructions` | string | Guidance for ambiguous or derived fields |

### Action Space
| Field | Type | Description |
|---|---|---|
| `action_type` | string | Always `"extract"` |
| `payload.extracted_fields` | dict | `{field_name: value}` — use `"not_present"` for absent fields |
| `payload.confidence_scores` | dict | `{field_name: float}` confidence in [0.0, 1.0] |
| `payload.notes` | string | Notes on ambiguous fields |

### Tasks
| Task ID | Difficulty | Max Steps | Description |
|---|---|---|---|
| `easy_docextract_task` | Easy | 5 | 3 explicitly labelled fields from a structured invoice. No inference needed. |
| `medium_docextract_task` | Medium | 8 | 6 fields from a contract. 2 fields require inference (e.g., effective_date = signed_date + activation_period). |
| `hard_docextract_task` | Hard | 12 | 10 fields from a multi-section technical report. Includes cross-references, ambiguous terms, absent fields, and fields requiring computation. |

### Baseline Scores
| Task | Random Agent | GPT-3.5 | GPT-4 |
|---|---|---|---|
| easy_docextract_task | 0.20 | 0.65 | 0.88 |
| medium_docextract_task | 0.08 | 0.40 | 0.72 |
| hard_docextract_task | 0.03 | 0.22 | 0.58 |

---

## 8. How to Add a New Environment

> **Total time: under 1 hour for any developer familiar with the domain.**

### Step 1: Create `universal_openenv/envs/your_domain_env.py`

```python
from universal_openenv.core.base_env import BaseEnv, ObservationResult, Action, StepResult, StateSnapshot, TaskSpec
from universal_openenv.core.reward import RewardConfig, compute_reward, efficiency_score

class YourDomainEnv(BaseEnv):
    ENV_NAME = "your_domain"
    ENV_DISPLAY_NAME = "Your Domain Environment"
    ENV_DESCRIPTION = "Description of what this environment simulates."
```

### Step 2: Set ENV_NAME as a unique class attribute

The registry uses `ENV_NAME` as the registration key. It must be unique across all environments.

### Step 3: Implement all four abstract methods

```python
    @property
    def tasks(self) -> List[TaskSpec]:
        return [
            TaskSpec(id="easy_yourdomain_task", difficulty="easy", max_steps=5, ...),
            TaskSpec(id="medium_yourdomain_task", difficulty="medium", max_steps=8, ...),
            TaskSpec(id="hard_yourdomain_task", difficulty="hard", max_steps=12, ...),
        ]

    async def reset(self, task_name: str) -> ObservationResult: ...
    async def step(self, action: Action) -> StepResult: ...
    async def state(self) -> StateSnapshot: ...
```

### Step 4: Write 3 grader functions with `default=None` signatures

```python
def easy_yourdomain_grader(trajectory: dict = None) -> float:
    """MUST use default=None — cloud validator calls graders with zero args."""
    trajectory = trajectory or {}
    # ... grading logic ...
    return float(max(0.0, min(1.0, score)))  # always clamp to [0, 1]

def medium_yourdomain_grader(trajectory: dict = None) -> float: ...
def hard_yourdomain_grader(trajectory: dict = None) -> float: ...
```

### Step 5: Add an entry to `openenv.yaml`

```yaml
  - id: your_domain
    display_name: Your Domain Environment
    description: ...
    tasks:
      - id: easy_yourdomain_task              # id: is mandatory — never name:
        display_name: Easy task
        difficulty: easy
        max_steps: 5
        grader: universal_openenv.envs.your_domain_env.easy_yourdomain_grader
        # ^ fully qualified path — must match pyproject.toml namespace
```

### Result

Restart the server. The registry auto-discovers your new environment:
```bash
curl http://localhost:7860/health
# → {"status": "ok", "registered_envs": ["docextract", "email", "sql", "your_domain"]}
```

`inference.py` automatically includes your environment in the next run — no code changes needed.

---

## 9. Full Baseline Scores Table

| Environment | Task | Difficulty | Random Agent | GPT-3.5 | GPT-4 |
|---|---|---|---|---|---|
| email | easy_email_task | Easy | 0.25 | 0.65 | 0.85 |
| email | medium_email_task | Medium | 0.08 | 0.40 | 0.70 |
| email | hard_email_task | Hard | 0.02 | 0.20 | 0.55 |
| sql | easy_sql_task | Easy | 0.10 | 0.60 | 0.85 |
| sql | medium_sql_task | Medium | 0.05 | 0.35 | 0.70 |
| sql | hard_sql_task | Hard | 0.02 | 0.15 | 0.55 |
| docextract | easy_docextract_task | Easy | 0.20 | 0.65 | 0.88 |
| docextract | medium_docextract_task | Medium | 0.08 | 0.40 | 0.72 |
| docextract | hard_docextract_task | Hard | 0.03 | 0.22 | 0.58 |

---

## 10. HF Space Deployment

> Your HF Space must be in **"Running"** state before submission. Not building, not sleeping — Running.

### Deployment Steps

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space)
   - SDK: **Docker**
   - Hardware: CPU Basic (2 vCPU / 16 GB)

2. Push this repository to the Space:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   git push space main
   ```

3. Monitor the build in the Space's Logs tab. Wait for "Running" status.

4. Validate liveness:
   ```bash
   curl https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/health
   # → {"status": "ok", "registered_envs": ["docextract", "email", "sql"]}
   ```

5. Run inference against the live Space:
   ```bash
   export HF_TOKEN=hf_xxxx
   export SERVER_URL=https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space
   export API_BASE_URL=https://api-inference.huggingface.co/v1
   export MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
   python inference.py
   ```

### Important Notes
- Turn off all other Spaces before submission — multiple running Spaces can cause the validator to hit a sleeping Space.
- The `/health` endpoint always returns HTTP 200. The Phase 1 validator uses it as a liveness check.
- The server listens on port `7860` — the Hugging Face Spaces default. Do not change this.

---

## License

MIT License — see `pyproject.toml` for details.
