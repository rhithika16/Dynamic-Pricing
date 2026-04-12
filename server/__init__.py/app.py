import os
import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from environment import DynamicPricingEnv, Observation, Action, Reward, Info, grade_episode
import uvicorn

app = FastAPI(title="Dynamic Pricing OpenEnv", version="1.0.0")
env = DynamicPricingEnv()

class StepRequest(BaseModel):
    action: int

class ResetResponse(BaseModel):
    observation: Observation

class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Info

class StateResponse(BaseModel):
    observation: Observation

@app.get("/")
async def root():
    return {"status": "ok", "environment": "dynamic-pricing", "version": "1.0.0"}

@app.post("/reset", response_model=ResetResponse)
async def reset():
    obs = env.reset()
    return ResetResponse(observation=obs)

@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    if env.is_done():
        raise HTTPException(status_code=400, detail="Episode already finished. Call reset first.")
    obs, reward, done, info = env.step(request.action)
    return StepResponse(observation=obs, reward=reward, done=done, info=info)

@app.get("/state", response_model=StateResponse)
async def state():
    obs = env.state()
    return StateResponse(observation=obs)

@app.get("/tasks")
async def tasks():
    return {"tasks": ["easy", "medium", "hard"]}

@app.post("/grade")
async def grade(difficulty: str):
    if env.is_done():
        score = grade_episode(env, difficulty)
        return {"score": score}
    else:
        raise HTTPException(status_code=400, detail="Episode not finished.")

@app.get("/grade_all")
async def grade_all():
    if not env.is_done():
        raise HTTPException(status_code=400, detail="Episode not finished.")
    scores = grade_all_difficulties(env)
    return scores

def main():
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))

if __name__ == "__main__":
    main()
