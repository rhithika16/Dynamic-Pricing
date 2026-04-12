import os
import json
import requests
import time
from openai import OpenAI

# Configuration from environment variables
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN = os.environ.get("HF_TOKEN",None)

if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable not set")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)

# Environment endpoint base
ENV_BASE = os.environ.get("ENV_URL", "http://localhost:7860")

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
    try:
        return int(action_str)
    except ValueError:
        # Fallback to safe action if parsing fails
        return 0

def run_episode(task: str, episode_id: int):
    """Run one episode, interacting with the environment server."""
    print(f"[START] episode {episode_id} task {task}")

    # Reset environment
    resp = requests.post(f"{ENV_BASE}/reset")
    if resp.status_code != 200:
        raise RuntimeError(f"Reset failed: {resp.text}")
    obs = resp.json()["observation"]

    total_reward = 0.0
    step_num = 0
    done = False

    while not done:
        # Get action from LLM
        action = get_action_from_llm(obs, task)

        # Step environment
        resp = requests.post(f"{ENV_BASE}/step", json={"action": action})
        if resp.status_code != 200:
            raise RuntimeError(f"Step failed: {resp.text}")
        data = resp.json()
        obs = data["observation"]
        reward = data["reward"]["reward"]
        done = data["done"]
        info = data["info"]

        total_reward += reward
        step_num += 1

        # Structured log
        print(f"[STEP] {step_num} action {action} reward {reward:.4f} observation {json.dumps(obs)}")

        # Small delay to avoid rate limiting (if using free tier)
        time.sleep(0.1)

    # After episode, get score from grader
    resp = requests.post(f"{ENV_BASE}/grade?difficulty={task}")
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
        # Run 3 episodes per task for stable baseline
        for ep in range(1, 4):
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
