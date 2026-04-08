import json
import gradio as gr
from universal_openenv.core.registry import TaskRegistry
import inference
import time

# Instantiate local registry for the Gradio frontend
registry = TaskRegistry()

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
        reset_response = inference.call_server("POST", "/reset", json={"env": str(env_name).strip(), "task": str(task_id).strip()})
        obs = reset_response.get("observation", {})
        return json.dumps(obs, indent=2)
    except Exception as e:
        err_msg = str(e)
        if hasattr(e, 'response') and e.response is not None:
            err_msg += f"\nResponse Body: {e.response.text}"
        return f"Error resetting environment: {err_msg}"

def stream_agent_execution(env_name, task_id):
    if not env_name or not task_id:
        yield "Missing environment or task.", "0.00", "0 steps", "Select task first."
        return

    try:
        env_instance = registry.get_env(env_name)
    except KeyError:
        yield "Invalid environment.", "0.00", "0 steps", "Env not found."
        return
    task_spec = next((t for t in env_instance.tasks if t.id == task_id), None)
    if not task_spec:
        yield "Invalid task.", "0.00", "0 steps", "Task not found."
        return

    max_steps = task_spec.max_steps
    system_prompt = inference.get_system_prompt(env_name)

    log_output = f"### Starting {task_id} in {env_name}\n"
    yield log_output, "0.00", f"0 / {max_steps}", "Initializing..."

    try:
        try:
            reset_response = inference.call_server("POST", "/reset", json={"env": str(env_name).strip(), "task": str(task_id).strip()})
        except Exception as api_exc:
            val_err = str(api_exc)
            if hasattr(api_exc, 'response') and api_exc.response is not None:
                val_err += f"\nAPI Validation Body: {api_exc.response.text}"
            raise RuntimeError(f"Server refused reset: {val_err}")

        observation = reset_response.get("observation", {})
        done = False
        rewards_collected = []
        steps_taken = 0

        for step_num in range(1, max_steps + 1):
            if done:
                break
                
            log_output += f"\n**Step {step_num}**: Thinking...\n"
            yield log_output, "0.00", f"{steps_taken} / {max_steps}", "LLM Processing..."
            
            user_message = inference.build_user_message(observation, task_id, env_name)
            
            try:
                raw_response = inference.call_llm(system_prompt, user_message)
                action_dict = inference.parse_action(raw_response)
            except Exception as e:
                action_dict = {"action_type": "error", "payload": {}}
                log_output += f"LLM Call Failed: {e}\n"

            log_output += f"**Action Taken**: {json.dumps(action_dict)}\n"
            yield log_output, "0.00", f"{step_num} / {max_steps}", "Submitting action..."

            try:
                step_response = inference.call_server("POST", "/step", json={"env": str(env_name).strip(), "action": action_dict})
                reward = float(step_response.get("reward", 0.0))
                done = bool(step_response.get("done", False))
                error = step_response.get("error")
                observation = step_response.get("observation", observation)
            except Exception as e:
                reward = 0.0
                done = True
                val_err = str(e)
                if hasattr(e, 'response') and e.response is not None:
                    val_err += f"\nValidation Body: {e.response.text}"
                error = val_err
                log_output += f"Step Error: {val_err}\n"
                
            rewards_collected.append(reward)
            steps_taken = step_num
            
            # Show authentic active running score during episode
            current_score = sum(rewards_collected) / len(rewards_collected) if rewards_collected else 0.0
            
            log_output += f"> **Reward**: {reward:.2f} | **Done**: {done}\n"
            if error:
                log_output += f"> **Error**: {error}\n"
                
            yield log_output, f"{current_score:.2f}", f"{steps_taken} / {max_steps}", "Step complete."
            time.sleep(0.5)  # small visual pause

        # Calculate final clamped score strictly according to hackathon validator rules
        total_reward = sum(rewards_collected)
        raw_final = total_reward / len(rewards_collected) if rewards_collected else 0.0
        success = raw_final >= task_spec.reward_threshold
        
        # Emulate inference.py clamping log requirement visually
        clamped_rewards = []
        for r in rewards_collected:
            score = r
            score = max(0.01, min(0.99, score))
            clamped_rewards.append(score)
            
        final_clamped_avg = sum(clamped_rewards) / len(clamped_rewards) if clamped_rewards else 0.0

        log_output += f"\n---\n### Episode Complete\n**Success**: {success}\n**Final Score**: {final_clamped_avg:.2f}\n"
        yield log_output, f"{final_clamped_avg:.2f}", f"{steps_taken} / {max_steps}", "Episode Finished."

    except Exception as e:
        log_output += f"\n**Critical Episode Fault**: {e}\n"
        yield log_output, "Error", "Error", "Failed."


def build_app():
    with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
        gr.Markdown("# 🚀 Universal OpenEnv — Interactive Operations Center")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Select Environment")
                env_dropdown = gr.Dropdown(choices=get_env_choices(), label="Environment Strategy", interactive=True)
                task_dropdown = gr.Dropdown(choices=[], label="Target Task", interactive=True)
                
                env_dropdown.change(fn=get_tasks_for_env, inputs=[env_dropdown], outputs=[task_dropdown])
                
                with gr.Row():
                    reset_btn = gr.Button("🔄 Observe (Reset)", variant="secondary")
                    run_btn = gr.Button("▶ Auto-Run LLM Agent", variant="primary")
                
                gr.Markdown("### Active State Tracker")
                status_indicator = gr.Textbox(label="Agent Status", value="Idle.", interactive=False)
                score_indicator = gr.Textbox(label="Total Reward (Score)", value="0.00", interactive=False)
                step_indicator = gr.Textbox(label="Steps Used", value="0 / 0", interactive=False)
                
            with gr.Column(scale=2):
                gr.Markdown("### Live Observation & Actions")
                with gr.Tabs():
                    with gr.TabItem("Raw Observation Data"):
                        obs_view = gr.Code(language="json", label="JSON Output", lines=25)
                    with gr.TabItem("Agent Thought Stream"):
                        agent_log = gr.Markdown("Click **▶ Auto-Run LLM Agent** to watch the LLM think and act in real-time.")
                        
        reset_btn.click(
            fn=reset_env,
            inputs=[env_dropdown, task_dropdown],
            outputs=[obs_view]
        )
        
        run_btn.click(
            fn=stream_agent_execution,
            inputs=[env_dropdown, task_dropdown],
            outputs=[agent_log, score_indicator, step_indicator, status_indicator]
        )
        
    return demo
