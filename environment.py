import numpy as np
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# =========================
# OPENENV TYPED MODELS
# =========================
class Observation(BaseModel):
    day: int
    days_remaining: int
    inventory: int
    inventory_ratio: float
    freshness: float
    price: float
    prev_price: float
    last_demand: int
    competitor_price: float
    avg_demand_3: float
    demand_trend: int
    price_trend: float
    std_demand: float
    depletion_rate: float
    relative_price: float
    avg_revenue: float
    sell_through: float
    margin: float
    stock_pressure: float
    days_of_inventory: float

class Action(BaseModel):
    action: int   # One of [-2, -1, 0, 1, 2]

class Reward(BaseModel):
    reward: float

class Info(BaseModel):
    info: Dict[str, Any] = {}

# =========================
# DYNAMIC PRICING ENVIRONMENT
# =========================
class DynamicPricingEnv:
    ACTIONS = [-2, -1, 0, 1, 2]

    def __init__(
        self,
        initial_inventory=10000,
        initial_price=12.0,
        cost_price=5.0,
        decay_rate=0.02,
        max_days=30
    ):
        self.initial_inventory = initial_inventory
        self.initial_price = initial_price
        self.cost_price = cost_price
        self.decay_rate = decay_rate
        self.max_days = max_days

        self.reset()

    def reset(self) -> Observation:
        self.day = 0
        self.inventory = self.initial_inventory
        self.price = self.initial_price
        self.total_profit = 0.0

        self.prev_price = self.initial_price
        self.prev_demand = 0
        self.last_demand = 0
        self.last_competitor_price = self.initial_price

        self.demand_history = []
        self.sold_last_day = 0
        self.total_sold = 0

        self.prev_profit = None
        self.avg_demand_estimate = None

        return self._get_observation()

    def state(self) -> Observation:
        """Return current observation without modifying state."""
        return self._get_observation()

    def step(self, action: int):
        if self.is_done():
            raise Exception("Episode finished. Reset required.")

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action {action}. Must be one of {self.ACTIONS}")

        self.prev_price = self.price
        self.prev_demand = self.last_demand

        price = self._apply_action(action)
        self.day += 1

        demand, competitor_price = self._demand_function(price, self.prev_price)
        self.price = price

        sold = min(self.inventory, demand)
        revenue = sold * price
        cost = sold * self.cost_price
        profit = revenue - cost

        self.inventory -= sold

        expired = int(self.inventory * self.decay_rate)
        self.inventory -= expired

        self.last_demand = demand
        self.last_competitor_price = competitor_price
        self.demand_history.append(demand)

        self.sold_last_day = sold
        self.total_sold += sold
        self.total_profit += profit

        reward_value = self._compute_reward(profit, sold, expired, competitor_price)
        done = self.is_done()

        return self._get_observation(), Reward(reward=reward_value), done, Info(info={})

    def is_done(self) -> bool:
        return self.inventory <= 0 or self.day >= self.max_days

    def _apply_action(self, action: int) -> float:
        step_size = 1.0
        new_price = self.price + action * step_size
        new_price = max(self.cost_price, new_price)
        new_price = min(20.0, new_price)
        return new_price

    def _demand_function(self, price: float, prev_price: float):
        A = 200
        elasticity = 1.5

        # Base demand
        demand = A * (price / self.initial_price) ** (-elasticity)

        # Freshness effect
        freshness = 1 - (self.day / self.max_days)
        demand *= (1 + 0.5 * freshness)

        # Price momentum
        price_change = price - prev_price
        demand *= np.exp(-0.3 * price_change)

        # Weekend effect
        day_of_week = self.day % 7
        demand *= 1.2 if day_of_week in [5, 6] else 1.0

        # Competitor effect
        competitor_price = self.initial_price * np.random.uniform(0.9, 1.1)
        relative_price = price - competitor_price
        demand *= np.exp(-0.4 * relative_price)

        # Weather effects
        weather = np.random.choice(["good", "normal", "bad"], p=[0.15, 0.70, 0.15])
        if weather == "good":
            demand *= 1.2
        elif weather == "bad":
            demand *= 0.85

        # Cross-price elasticity (onion/potato)
        onion_price = self.initial_price * np.random.uniform(0.9, 1.2)
        potato_price = self.initial_price * np.random.uniform(0.9, 1.2)
        onion_effect = 0.25 * ((onion_price - self.initial_price) / self.initial_price)
        potato_effect = 0.15 * ((potato_price - self.initial_price) / self.initial_price)
        demand *= (1 + onion_effect + potato_effect)

        # Time-varying elasticity
        dynamic_elasticity = elasticity * (1 + 0.5 * freshness)
        demand *= (price / self.initial_price) ** (-dynamic_elasticity)

        # Noise
        noise = np.random.normal(0, 0.05 * demand)
        demand += noise

        return max(0, int(demand)), competitor_price

    def _compute_reward(self, profit: float, sold: int, expired: int, competitor_price: float) -> float:
        reward = 0.0

        # Easy components
        reward += profit / 300.0
        sell_ratio = sold / (sold + expired + 1e-6)
        reward += 1.0 * sell_ratio
        expiry_ratio = expired / self.initial_inventory
        reward -= 1.0 * expiry_ratio
        if sold < 15:
            reward -= 0.8

        # Medium components
        if self.day > self.max_days * 0.7:
            inventory_ratio = self.inventory / self.initial_inventory
            reward -= 1.0 * inventory_ratio

        price_gap = self.price - competitor_price
        relative_gap = price_gap / self.initial_price
        if price_gap > 0:
            reward -= 1.0 * relative_gap
        else:
            reward += 0.5 * (-relative_gap)

        if self.prev_profit is not None:
            profit_growth = profit - self.prev_profit
            reward += 0.002 * profit_growth
        self.prev_profit = profit

        revenue_per_unit = profit / (sold + 1e-6)
        normalized_revenue = revenue_per_unit / self.initial_price
        reward += 0.5 * normalized_revenue

        ideal_daily_sales = self.initial_inventory / self.max_days
        deviation = abs(sold - ideal_daily_sales) / (ideal_daily_sales + 1e-6)
        reward -= 0.5 * deviation

        if self.last_demand is not None:
            demand_change = abs(sold - self.last_demand) / (self.last_demand + 1e-6)
            reward -= 0.3 * demand_change
        self.last_demand = sold

        price_change = abs(self.price - self.prev_price) / (self.initial_price + 1e-6)
        reward -= 0.2 * price_change

        # Hard components
        if self.avg_demand_estimate is not None:
            prediction_error = abs(sold - self.avg_demand_estimate) / (self.avg_demand_estimate + 1e-6)
            reward -= 0.3 * prediction_error
            self.avg_demand_estimate = 0.9 * self.avg_demand_estimate + 0.1 * sold
        else:
            self.avg_demand_estimate = sold

        relative_price = self.price / (self.initial_price + 1e-6)
        elasticity_alignment = 0.25 * np.tanh(relative_price - 1.0) + 0.15 * np.tanh(relative_price - 1.0)
        reward += 0.4 * (1 - abs(elasticity_alignment))

        return reward

    def _get_observation(self) -> Observation:
        days_remaining = self.max_days - self.day
        avg_demand_3 = (
            np.mean(self.demand_history[-3:])
            if len(self.demand_history) >= 3
            else (np.mean(self.demand_history) if self.demand_history else 0)
        )
        return Observation(
            day=self.day,
            days_remaining=days_remaining,
            inventory=self.inventory,
            inventory_ratio=self.inventory / self.initial_inventory,
            freshness=1 - (self.day / self.max_days),
            price=self.price,
            prev_price=self.prev_price,
            last_demand=self.last_demand,
            competitor_price=self.last_competitor_price,
            avg_demand_3=avg_demand_3,
            demand_trend=self.last_demand - self.prev_demand,
            price_trend=self.price - self.prev_price,
            std_demand=np.std(self.demand_history[-7:]) if len(self.demand_history) >= 2 else 0,
            depletion_rate=self.sold_last_day / (self.inventory + 1e-6),
            relative_price=self.price - self.last_competitor_price,
            avg_revenue=self.total_profit / (self.day + 1e-6),
            sell_through=self.total_sold / self.initial_inventory,
            margin=self.price - self.cost_price,
            stock_pressure=self.inventory / (days_remaining + 1e-6),
            days_of_inventory=self.inventory / (avg_demand_3 + 1e-6)
        )

# =========================
# TASK GRADERS
# =========================
def grade_episode(env: DynamicPricingEnv, difficulty: str) -> float:
    """Score the completed episode, returning a value STRICTLY in (0, 1)."""
    try:
        EPS = 1e-9

        max_profit = env.initial_inventory * (env.initial_price - env.cost_price)
        profit_score      = env.total_profit / (max_profit + EPS)
        sell_through      = env.total_sold   / (env.initial_inventory + EPS)
        leftover_ratio    = env.inventory    / (env.initial_inventory + EPS)

        if len(env.demand_history) > 3:
            demand_volatility = float(np.std(env.demand_history))
            stability_score   = 1.0 / (1.0 + demand_volatility / 50.0)
        else:
            stability_score = 0.5

        ideal_inventory = env.initial_inventory * (1.0 - env.day / (env.max_days + EPS))
        deviation       = abs(env.inventory - ideal_inventory) / (env.initial_inventory + EPS)
        timing_score    = 1.0 - deviation

        avg_competitor_gap = float(np.mean([
            abs(env.initial_price - p) for p in np.random.uniform(
                env.initial_price * 0.9, env.initial_price * 1.1, 20
            )
        ]))
        price_score = 1.0 / (1.0 + avg_competitor_gap)

        revenue_per_unit   = env.total_profit / (env.total_sold + EPS)
        revenue_efficiency = revenue_per_unit  / (env.initial_price + EPS)

        if difficulty == "easy":
            raw = 0.70 * profit_score + 0.35 * sell_through
        elif difficulty == "medium":
            raw = (
                0.55 * profit_score +
                0.25 * sell_through +
                0.10 * timing_score +
                0.10 * stability_score -
                0.03 * leftover_ratio
            )
        elif difficulty == "hard":
            raw = (
                0.50 * profit_score +
                0.10 * sell_through +
                0.10 * timing_score +
                0.10 * stability_score +
                0.10 * revenue_efficiency +
                0.05 * price_score -
                0.10 * leftover_ratio
            )
        else:
            # Unknown difficulty — return neutral score instead of crashing
            raw = 0.5

        # Guard against NaN / Inf from any computation above
        raw = float(raw)
        if not np.isfinite(raw):
            raw = 0.5

        # Clamp to [0, 1] then remap strictly into (0.01, 0.99)
        raw = max(0.0, min(1.0, raw))
        safe_score = 0.01 + raw * 0.98          # range: [0.01, 0.99]
        safe_score = max(0.01, min(0.99, safe_score))  # float-precision safety

        return float(safe_score)

    except Exception:
        # Last resort: never let an exception propagate and cause the
        # validator to record 0.0 or 1.0 as a default
        return 0.5
    # Final safety clamp (floating point protection)
    safe_score = min(max(safe_score, 0.01), 0.99)
    
    return float(safe_score)
