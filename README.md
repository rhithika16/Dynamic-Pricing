title: Trial Dppg Again
emoji: 🔥
colorFrom: green
colorTo: green
sdk: docker
pinned: false
license: mit
Dynamic Pricing Environment for OpenEnv
A realistic simulation of pricing decisions for perishable goods (e.g., fresh produce).
The agent must set daily prices to maximize profit over a 30-day selling season while managing inventory and accounting for freshness decay, competitor pricing, and demand elasticity.

Environment Description
State (Observation): 20 features including current day, inventory, price, freshness, demand trends, competitor price, and derived metrics.
Actions: Discrete price adjustments: -2, -1, 0, +1, +2 dollars relative to current price.
Reward: Dense reward function that rewards profit, efficient sell-through, and penalizes expiry and poor timing.
Episode Termination: After 30 days or when inventory reaches zero.
Tasks and Difficulty Levels
The environment includes three built-in tasks graded on a 0.0–1.0 scale:

Difficulty	Description	Key Grading Factors
Easy	Focus on basic profit and sell-through.	Profit (70%), Sell-through (35%)
Medium	Adds inventory timing and demand stability.	Profit (55%), Sell-through (25%), Timing (10%), Stability (10%)
Hard	Full complexity with revenue efficiency, price competitiveness, and leftover penalty.	Profit (50%), Sell-through (10%), Timing (10%), Stability (10%), Revenue efficiency (10%), Price score (5%), Leftover penalty (-10%)
Action and Observation Spaces
Action Space
Discrete set of price changes: [-2, -1, 0, 1, 2]. The price is bounded between cost price (5.0) and 20.0.

Observation Space
Field	Type	Description
day	int	Current day (0-indexed)
days_remaining	int	Days left in the season
inventory	int	Units remaining
inventory_ratio	float	Fraction of initial inventory left
freshness	float	1 - (day / max_days)
price	float	Current selling price
prev_price	float	Previous day's price
last_demand	int	Demand (units) from previous day
competitor_price	float	Competitor's price for the day
avg_demand_3	float	3-day moving average demand
demand_trend	int	Change in demand vs previous day
price_trend	float	Change in price vs previous day
std_demand	float	Std dev of demand (7-day window)
depletion_rate	float	Sold / (inventory + ε)
relative_price	float	Price - competitor price
avg_revenue	float	Average daily profit so far
sell_through	float	Total sold / initial inventory
margin	float	Price - cost price
stock_pressure	float	Inventory / days remaining
days_of_inventory	float	Inventory / average demand
Setup and Usage
Local Development
Install dependencies:
pip install -r requirements.txt
