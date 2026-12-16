
# ==========================================
# SMARTPRICE - Q-LEARNING FOR ALL 5 PRODUCTS
# ==========================================

# Step 1: Import libraries

import pandas as pd
import numpy as np
import joblib
import os

# Step 2: Set random seed

np.random.seed(42)

# Step 3: Load dataset

data = pd.read_csv("data/demand_forecasting_data.csv")

# Step 4: Prepare data

data["Date"] = pd.to_datetime(data["Date"])

data["Season"] = data["Date"].dt.month.map({
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall"
})

data["Marketing_Campaign"] = data["Marketing_Campaign"].fillna(
    "No Campaign"
)

# Step 5: Define pricing levels and actions

price_levels = [0.8, 0.9, 1.0, 1.1, 1.2]

actions = ["KEEP", "LOWER", "RAISE", "LOWER_BIG", "RAISE_BIG"]

# Step 6: Define Q-learning settings

alpha = 0.2
gamma = 0.7
epsilon_start = 0.8
epsilon_min = 0.05
epsilon_decay = 0.995

epochs = 12000
weeks = 12

# Step 7: Define assumptions

cost_ratio = 0.60

elasticity = {
    "Winter": -3.0,
    "Spring": -2.5,
    "Summer": -2.0,
    "Fall": -2.2
}

# Step 8: Train a separate model for each product

product_models = {}

all_products = sorted(data["Product_ID"].dropna().unique())

print("Products to train:", all_products)

for selected_product in all_products:

    print("\n================================")
    print("Training product:", selected_product)
    print("================================")

    product_data = data[
        data["Product_ID"] == selected_product
    ].copy()

    # Calculate product-specific values

    demand_median = product_data["Demand"].median()

    marketing_median = product_data["Marketing_Effect"].median()

    competitor_price = product_data["Competitor_Price"].median()

    base_demand = (
        product_data["Demand"] /
        (product_data["Price"] / product_data["Competitor_Price"])
    )

    base_demand = base_demand.median()

    # Define state function

    def get_state(season, demand, price_ratio, marketing):

        if demand < demand_median * 0.8:
            demand_level = 0
        elif demand < demand_median * 1.2:
            demand_level = 1
        else:
            demand_level = 2

        if price_ratio < 0.9:
            price_level = 0
        elif price_ratio < 1.1:
            price_level = 1
        else:
            price_level = 2

        if marketing < marketing_median:
            marketing_level = 0
        else:
            marketing_level = 1

        season_level = {
            "Winter": 0,
            "Spring": 1,
            "Summer": 2,
            "Fall": 3
        }

        return (
            season_level[season],
            demand_level,
            price_level,
            marketing_level
        )

    # Initialize Q-table

    q_table = {}

    epsilon = epsilon_start

    # Start training

    for epoch in range(epochs):

        current_price = competitor_price

        season = np.random.choice(
            ["Winter", "Spring", "Summer", "Fall"]
        )

        demand = demand_median

        marketing = marketing_median

        for week in range(weeks):

            current_ratio = current_price / competitor_price

            state = get_state(
                season,
                demand,
                current_ratio,
                marketing
            )

            if state not in q_table:
                q_table[state] = np.zeros(len(actions))

            # Choose action

            if np.random.random() < epsilon:
                action_index = np.random.randint(len(actions))
            else:
                action_index = np.argmax(q_table[state])

            action = actions[action_index]

            # Change price

            if action == "KEEP":
                new_ratio = current_ratio

            elif action == "LOWER":
                new_ratio = current_ratio - 0.05

            elif action == "RAISE":
                new_ratio = current_ratio + 0.05

            elif action == "LOWER_BIG":
                new_ratio = current_ratio - 0.10

            else:
                new_ratio = current_ratio + 0.10

            # Apply safety limits

            new_ratio = np.clip(new_ratio, 0.8, 1.2)

            new_price = competitor_price * new_ratio

            # Estimate demand using price elasticity

            season_elasticity = elasticity[season]

            expected_demand = base_demand * (
                new_ratio ** season_elasticity
            )

            expected_demand = max(0, expected_demand)

            # Calculate profit

            unit_cost = competitor_price * cost_ratio

            profit = (
                (new_price - unit_cost) *
                expected_demand
            )

            # Calculate reward

            reward = profit / 1000

            # Get next state

            next_state = get_state(
                season,
                expected_demand,
                new_ratio,
                marketing
            )

            if next_state not in q_table:
                q_table[next_state] = np.zeros(len(actions))

            # Q-learning update

            old_value = q_table[state][action_index]

            next_max = np.max(q_table[next_state])

            new_value = old_value + alpha * (
                reward + gamma * next_max - old_value
            )

            q_table[state][action_index] = new_value

            # Update current values

            current_price = new_price
            demand = expected_demand

        # Reduce exploration

        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

    # Save this product's trained information

    product_models[selected_product] = {
        "q_table": q_table,
        "competitor_price": competitor_price,
        "demand_median": demand_median,
        "marketing_median": marketing_median,
        "cost_ratio": cost_ratio,
        "elasticity": elasticity,
        "base_demand": base_demand
    }

    print("Training completed for:", selected_product)
    print("Learned states:", len(q_table))


# Step 9: Save all product models

os.makedirs("models", exist_ok=True)

q_learning_bundle = {
    "products": product_models,
    "actions": actions,
    "price_levels": price_levels
}

joblib.dump(
    q_learning_bundle,
    "models/q_learning_model.pkl"
)

print("\n================================")
print("ALL PRODUCT TRAINING COMPLETED!")
print("================================")

print("Total products trained:", len(product_models))

for product in product_models:
    print(
        product,
        "- Learned states:",
        len(product_models[product]["q_table"])
    )

print("\nSaved: models/q_learning_model.pkl")



