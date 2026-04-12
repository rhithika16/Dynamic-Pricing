import os
import json
import sys
import requests
import time
from openai import OpenAI

# Required environment variables (validator sets these)
API_BASE_URL = os.environ.get("API_BASE_URL")
MODEL_NAME = os.environ.get("MODEL_NAME")
HF_TOKEN = os.environ.get("HF_TOKEN")
ENV_BASE = os.environ.get("ENV_URL", "http://localhost:7860")

# Fail early if required variables are missing
if not API_BASE_URL:
    print("ERROR: API_BASE_URL environment variable not set", file=sys.stderr)
    sys.exit(1)
if not MODEL_NAME:
    print("ERROR: MODEL_NAME environment variable not set", file=sys.stderr)
    sys.exit(1)
if not HF_TOKEN:
    print("ERROR: HF_TOKEN environment variable not set", file=sys.stderr)
    sys.exit(1)

# Create OpenAI client pointing to the provided inference endpoint
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
    timeout=30.0,
)

def get_action_from_llm(observation: dict, task: str) -> int:
    """Use OpenAI client to select an action based on current observation."""
    system_prompt = (
        "You are an AI agent controlling pricing for a perishable product. "
        "You can adjust the price by -2, -1, 0, +1, or +2 dollars each day. "
        "Goal: maximize total profit over 30 days while managing inventory and freshness."
    )
    user_prompt = f"""
Current task difficulty: {task}
Observation:
{json.dumps(observation, indent=2)}
Choose an action from [-2, -1, 0, 1, 2] that you think will maximize long-term profit.
Respond with only the integer.
"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=10
        )
        action_str = response.choices[0].message.content.strip()
        return int(action_str)
    except Exception as e:
        # Log error and fallback to a safe action (no price change)
        print(f"[WARN] LLM call failed: {e}. Falling back to action 0.", file=sys.stderr)
        return 0

def run_episode(task: str, episode_id: int):
    """Run one episode, interacting with the environment server."""
    print(f"[START] episode {episode_id} task {task}")

    # Reset environment
    resp = requests.post(f"{ENV_BASE}/reset", timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"Reset failed: {resp.text}")
    obs = resp.json()["observation"]

    total_reward = 0.0
    step_num = 0
    done = False

    while not done:
        action = get_action_from_llm(obs, task)

        resp = requests.post(f"{ENV_BASE}/step", json={"action": action}, timeout=10)
        if resp.status_code != 200:
            raise RuntimeError(f"Step failed: {resp.text}")
        data = resp.json()
        obs = data["observation"]
        reward = data["reward"]["reward"]
        done = data["done"]

        total_reward += reward
        step_num += 1

        # Structured log (required format)
        print(f"[STEP] {step_num} action {action} reward {reward:.4f} observation {json.dumps(obs)}")

        time.sleep(0.1)  # Be gentle with rate limits

    # After episode, get score from grader
    resp = requests.post(f"{ENV_BASE}/grade?difficulty={task}", timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"Grade failed: {resp.text}")
    score = resp.json()["score"]

    print(f"[END] episode {episode_id} total_reward {total_reward:.4f} score {score:.4f}")
    return total_reward, score

def main():
    tasks = ["easy", "medium", "hard"]
    results = {}
    for task in tasks:
        print(f"--- Running {task} task ---")
        rewards = []
        scores = []
        for ep in range(1, 4):  # 3 episodes per task
            r, s = run_episode(task, ep)
            rewards.append(r)
            scores.append(s)
        avg_reward = sum(rewards) / len(rewards)
        avg_score = sum(scores) / len(scores)
        results[task] = {"avg_reward": avg_reward, "avg_score": avg_score}
        print(f"Task {task}: Avg Reward = {avg_reward:.2f}, Avg Score = {avg_score:.3f}")

    print("\n=== Baseline Results ===")
    for task, res in results.items():
        print(f"{task}: Reward {res['avg_reward']:.2f}, Score {res['avg_score']:.3f}")

if __name__ == "__main__":
    main()
