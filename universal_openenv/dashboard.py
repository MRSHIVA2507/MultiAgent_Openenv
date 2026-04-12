"""
dashboard.py — Gradio-powered interactive dashboard for Universal OpenEnv.

Displays real model metadata, per-step response timing, and live scoring
in a clean, transparent interface. No fake data — only live metrics.
"""

import json
import time
import gradio as gr
from universal_openenv.core.registry import TaskRegistry
import inference

# Instantiate local registry for the Gradio frontend
registry = TaskRegistry()

# Model info constants — truthful, not padded
MODEL_NAME = inference.MODEL_NAME
API_BASE = inference.API_BASE_URL

MODEL_INFO = {
    "Qwen/Qwen2.5-72B-Instruct": {
        "type": "Open-Source LLM (72B parameters)",
        "provider": "Alibaba Cloud / Hugging Face Router",
        "strengths": "Complex reasoning, structured JSON output, multi-lingual extraction",
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        "type": "Open-Source LLM (70B parameters)",
        "provider": "Meta AI / Hugging Face Router",
        "strengths": "Instruction following, code, structured data output",
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "type": "Open-Source LLM (7B parameters)",
        "provider": "Mistral AI / Hugging Face Router",
        "strengths": "Fast inference, lightweight, good JSON formatting",
    },
}

def get_model_card() -> str:
    info = MODEL_INFO.get(MODEL_NAME, {
        "type": "Open-Source LLM",
        "provider": "Hugging Face Router",
        "strengths": "General instruction following",
    })
    return (
        f"**Model**: `{MODEL_NAME}`\n\n"
        f"**Type**: {info['type']}\n\n"
        f"**Provider**: {info['provider']}\n\n"
        f"**Best At**: {info['strengths']}\n\n"
        f"**API Endpoint**: `{API_BASE}`"
    )

def get_env_choices():
    return registry.list_envs()

def get_tasks_for_env(env_name):
    try:
        tasks = registry.list_tasks(env_name)
    except KeyError:
        return gr.update(choices=[])
    choices = [t.id for t in tasks]
    return gr.update(choices=choices, value=choices[0] if choices else None)

def reset_env(env_name, task_id):
    if not env_name or not task_id:
        return "Please select an environment and task."
    try:
        reset_response = inference.call_server(
            "POST", "/reset",
            json={"env": str(env_name).strip(), "task": str(task_id).strip()}
        )
        obs = reset_response.get("observation", {})
        return json.dumps(obs, indent=2)
    except Exception as e:
        err_msg = str(e)
        if hasattr(e, 'response') and e.response is not None:
            err_msg += f"\nServer said: {e.response.text}"
        return f"Reset failed: {err_msg}"


def stream_agent_execution(env_name, task_id):
    """
    Stream live agent execution with real response-time tracking and scoring.
    Yields: (log_text, score, steps, status, timing_summary)
    """
    if not env_name or not task_id:
        yield "Select an environment and task first.", "—", "—", "Idle", "—"
        return

    try:
        env_instance = registry.get_env(env_name)
    except KeyError:
        yield "Invalid environment.", "—", "—", "Error", "—"
        return

    task_spec = next((t for t in env_instance.tasks if t.id == task_id), None)
    if not task_spec:
        yield "Invalid task ID.", "—", "—", "Error", "—"
        return

    max_steps = task_spec.max_steps
    system_prompt = inference.get_system_prompt(env_name)
    step_times = []

    log = f"## Episode: `{task_id}` in `{env_name}`\n"
    log += f"> **Model**: `{MODEL_NAME}`  |  **Max Steps**: {max_steps}\n\n"
    yield log, "0.00", f"0 / {max_steps}", "🔄 Initializing...", "—"

    # Reset the environment
    try:
        reset_response = inference.call_server(
            "POST", "/reset",
            json={"env": str(env_name).strip(), "task": str(task_id).strip()}
        )
    except Exception as e:
        body = e.response.text if hasattr(e, 'response') and e.response else str(e)
        log += f"\n❌ **Reset Failed**: {body}\n"
        yield log, "—", "—", "❌ Reset Failed", "—"
        return

    observation = reset_response.get("observation", {})
    done = False
    rewards_collected = []
    steps_taken = 0

    for step_num in range(1, max_steps + 1):
        if done:
            break

        log += f"\n---\n### Step {step_num} / {max_steps}\n"
        log += f"⏳ Calling `{MODEL_NAME}`...\n"
        current_score = sum(rewards_collected) / len(rewards_collected) if rewards_collected else 0.0
        yield log, f"{current_score:.2f}", f"{steps_taken} / {max_steps}", f"🤖 LLM thinking (step {step_num})...", "Waiting for LLM..."

        # Time the LLM call
        llm_start = time.time()
        try:
            user_message = inference.build_user_message(observation, task_id, env_name)
            raw_response = inference.call_llm(system_prompt, user_message)
            action_dict = inference.parse_action(raw_response)
            llm_elapsed = time.time() - llm_start
            step_times.append(llm_elapsed)
            log += f"✅ **LLM responded** in `{llm_elapsed:.1f}s`\n"
        except Exception as e:
            llm_elapsed = time.time() - llm_start
            step_times.append(llm_elapsed)
            action_dict = {"action_type": "default", "payload": {}}
            log += f"❌ **LLM failed** after `{llm_elapsed:.1f}s`: {e}\n"

        # Show the action compactly (truncated to keep UI clean)
        action_preview = json.dumps(action_dict, separators=(',', ':'))[:200]
        log += f"**Action**: `{action_preview}`\n"
        avg_time = sum(step_times) / len(step_times) if step_times else 0
        timing_summary = f"Avg: {avg_time:.1f}s | Last: {step_times[-1]:.1f}s | Steps: {len(step_times)}"

        yield log, f"{current_score:.2f}", f"{step_num} / {max_steps}", "📤 Submitting action...", timing_summary

        # Submit action
        try:
            step_response = inference.call_server(
                "POST", "/step",
                json={"env": str(env_name).strip(), "action": action_dict}
            )
            raw_reward = float(step_response.get("reward", 0.01))
            reward = round(max(0.01, min(0.99, raw_reward)), 2)
            done = bool(step_response.get("done", False))
            step_error = step_response.get("error")
            observation = step_response.get("observation", observation)
        except Exception as e:
            reward = 0.01
            done = True
            step_error = str(e)

        rewards_collected.append(reward)
        steps_taken = step_num
        current_score = sum(rewards_collected) / len(rewards_collected)

        log += f"**Reward**: `{reward:.4f}` | **Running Score**: `{current_score:.4f}` | **Done**: `{done}`\n"
        if step_error:
            log += f"> ⚠️ Env note: `{step_error}`\n"

        yield log, f"{current_score:.2f}", f"{steps_taken} / {max_steps}", f"✅ Step {step_num} done", timing_summary
        time.sleep(0.3)

    # Final clamped score (exact hackathon validator math)
    clamped = [max(0.01, min(0.99, r)) for r in rewards_collected]
    final_score = round(max(0.01, min(0.99, sum(clamped) / len(clamped))), 2) if clamped else 0.01
    success = final_score >= task_spec.reward_threshold

    avg_time = sum(step_times) / len(step_times) if step_times else 0
    timing_summary = f"Avg: {avg_time:.1f}s/step | Total steps: {steps_taken} | Model: {MODEL_NAME.split('/')[-1]}"

    log += f"\n---\n## ✅ Episode Complete\n"
    log += f"| Metric | Value |\n|---|---|\n"
    log += f"| Final Score | `{final_score:.4f}` |\n"
    log += f"| Success | `{success}` |\n"
    log += f"| Steps Used | `{steps_taken} / {max_steps}` |\n"
    log += f"| Avg LLM Time | `{avg_time:.1f}s / call` |\n"
    log += f"| Model | `{MODEL_NAME}` |\n"

    status = "🏆 Success!" if success else "📉 Below threshold"
    yield log, f"{final_score:.4f}", f"{steps_taken} / {max_steps}", status, timing_summary


def build_app():
    with gr.Blocks(
        theme=gr.themes.Monochrome(),
        title="Universal OpenEnv"
    ) as demo:

        gr.Markdown("# 🚀 Universal OpenEnv — Production Agent Evaluation")

        # Model info banner — always visible, always real
        with gr.Row():
            with gr.Column():
                gr.Markdown(get_model_card())

        gr.Markdown("---")

        with gr.Row():
            # Left panel — controls
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### ⚙️ Run Configuration")
                env_dropdown = gr.Dropdown(
                    choices=get_env_choices(),
                    label="Environment",
                    interactive=True
                )
                task_dropdown = gr.Dropdown(
                    choices=[],
                    label="Task",
                    interactive=True
                )
                env_dropdown.change(
                    fn=get_tasks_for_env,
                    inputs=[env_dropdown],
                    outputs=[task_dropdown]
                )

                with gr.Row():
                    reset_btn = gr.Button("🔄 Peek Observation", variant="secondary")
                    run_btn = gr.Button("▶ Run Agent", variant="primary")

                gr.Markdown("### 📊 Live Metrics")
                score_indicator = gr.Textbox(label="Score (clamped 0.01–0.99)", value="—", interactive=False)
                step_indicator = gr.Textbox(label="Steps", value="—", interactive=False)
                status_indicator = gr.Textbox(label="Status", value="Idle", interactive=False)
                timing_indicator = gr.Textbox(label="⏱ LLM Response Timing", value="—", interactive=False)

            # Right panel — live output
            with gr.Column(scale=2):
                gr.Markdown("### 🧠 Agent Execution Stream")
                with gr.Tabs():
                    with gr.TabItem("Agent Thought Stream"):
                        agent_log = gr.Markdown(
                            "Select an environment and task, then click **▶ Run Agent**.\n\n"
                            "You will see the LLM's real reasoning, actions, response times, and scores — "
                            "updated after each step in real-time."
                        )
                    with gr.TabItem("Raw Observation"):
                        obs_view = gr.Code(language="json", label="Environment Observation JSON", lines=20)

        reset_btn.click(
            fn=reset_env,
            inputs=[env_dropdown, task_dropdown],
            outputs=[obs_view]
        )

        run_btn.click(
            fn=stream_agent_execution,
            inputs=[env_dropdown, task_dropdown],
            outputs=[agent_log, score_indicator, step_indicator, status_indicator, timing_indicator]
        )

    return demo
