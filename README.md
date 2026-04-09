---
title: Universal OpenEnv
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Universal OpenEnv

> **One agent. One API contract. Three domains. Production-ready.**

A multi-domain reinforcement learning environment framework for evaluating LLM agents on real-world business tasks. A single `inference.py` agent operates identically across Email Triage, SQL Debugging, and Document Extraction without any task-specific changes.

---

## Environments

| ENV_NAME | Domain | Tasks |
|---|---|---|
| `email` | Email Triage | Classify, prioritise, and draft replies for support emails |
| `sql` | SQL Debugging | Identify and fix broken SQL queries against a live SQLite DB |
| `docextract` | Document Extraction | Extract structured fields from invoices, contracts, and reports |

Each environment has 3 tasks: **easy / medium / hard** (9 tasks total).

---

## API Contract

The server runs on port `7860` and exposes 5 endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — always returns `{"status": "ok"}` |
| `GET` | `/envs` | Full task manifest — read by `inference.py` at runtime |
| `POST` | `/reset` | Start a new episode: `{"env": "email", "task": "easy_email_task"}` |
| `POST` | `/step` | Submit an action: `{"env": "email", "action": {...}}` |
| `GET` | `/state` | Inspect current episode state |

---

## Scoring

Scores are **granular** (never flat 0.0 or 1.0). Each step reward is computed as a weighted combination of:

- **Format** — Is the action a valid JSON with required fields?  
- **Accuracy** — Do the values match expected outputs (fuzzy string match)?  
- **Completeness** — Are all required fields attempted?  
- **Efficiency** — Did the agent use fewer steps than the budget?

Final scores are always clamped: `score = max(0.01, min(0.99, score))`

---

## Running Locally

**Prerequisites:** Python 3.10+ and your HF token.

```bash
# 1. Install
pip install -e .

# 2. Start the server
uvicorn server:app --host 0.0.0.0 --port 7860

# 3. In a separate terminal, run the agent
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx
python inference.py
```

**With Docker:**
```bash
docker build -t universal-openenv .
docker run -p 7860:7860 -e HF_TOKEN=hf_xxxx universal-openenv
```

**Verify the server is live:**
```bash
curl http://localhost:7860/health
# → {"status": "ok", "registered_envs": ["docextract", "email", "sql"]}
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `HF_TOKEN` | ✅ Yes | — | Your Hugging Face access token |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM API endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | LLM model identifier |
| `SERVER_URL` | No | `http://localhost:7860` | Where the OpenEnv server is running |

> **On Hugging Face Spaces:** Set `HF_TOKEN` as a **Secret** in Space Settings. Do not hardcode it.

---

## Inference Script

`inference.py` follows the mandatory submission format exactly:

```python
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN")     # No default — required

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
```

**Stdout format** (parsed by validator):
```
[START] task=easy_email_task env=email model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action=... reward=0.76 done=false error=null
[END] success=true steps=1 rewards=0.76
```

---

## Repository Structure

```
├── inference.py              ← Agent script (mandatory root location)
├── server.py                 ← FastAPI server
├── openenv.yaml              ← Task registry manifest
├── Dockerfile                ← Container entrypoint
├── requirements.txt          ← Pinned dependencies
├── pyproject.toml            ← Package config
└── universal_openenv/
    ├── core/
    │   ├── base_env.py       ← BaseEnv ABC + Pydantic models
    │   ├── registry.py       ← Auto-discovery TaskRegistry
    │   └── reward.py         ← Scoring weights + compute_reward
    ├── envs/
    │   ├── email_env.py      ← EmailEnv + 3 graders
    │   ├── sql_env.py        ← SQLEnv + 3 graders
    │   └── docextract_env.py ← DocExtractEnv + 3 graders
    └── dashboard.py          ← Gradio live monitoring UI
```

---

## HF Space Deployment

The Space runs in **Docker SDK** mode. The `Dockerfile` installs dependencies, starts `uvicorn server:app --host 0.0.0.0 --port 7860`, and mounts the Gradio dashboard at `/dashboard`.

**Required Space Secret:** `HF_TOKEN`

```bash
# Push to your Space
git remote add space https://huggingface.co/spaces/USERNAME/SPACE_NAME
git push space main
```

Validate after deployment:
```bash
curl https://USERNAME-SPACE_NAME.hf.space/health
```

---

## License

MIT
