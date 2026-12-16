
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="SmartPrice",
    page_icon="💰",
    layout="wide"
)


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    data = pd.read_csv("data/demand_forecasting_data.csv")

    data["Date"] = pd.to_datetime(data["Date"])

    data["Marketing_Campaign"] = data["Marketing_Campaign"].fillna(
        "No Campaign"
    )

    return data


data = load_data()


# ==========================================
# LOAD TRAINED AI MODELS
# ==========================================

@st.cache_resource
def load_models():

    demand_model = keras.models.load_model(
        "models/demand_model.keras"
    )

    preprocessor = joblib.load(
        "models/demand_preprocessor.pkl"
    )

    q_learning_model = joblib.load(
        "models/q_learning_model.pkl"
    )

    return demand_model, preprocessor, q_learning_model


demand_model, preprocessor, q_learning_model = load_models()


# ==========================================
# MAIN HEADING
# ==========================================

st.title("💰 SmartPrice")

st.subheader("AI-Powered Dynamic Pricing System")

st.write(
    "SmartPrice helps businesses predict product demand "
    "and make smarter pricing decisions using Artificial Intelligence."
)

st.divider()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page:",
    [
        "Dashboard",
        "Demand Prediction",
        "Dynamic Pricing",
        "Analytics"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Business Overview")

    total_records = len(data)

    total_products = data["Product_ID"].nunique()

    average_demand = data["Demand"].mean()

    average_sales = data["Base_Sales"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")

    col2.metric("Total Products", total_products)

    col3.metric("Average Demand", f"{average_demand:,.0f}")

    col4.metric("Average Sales", f"{average_sales:,.0f}")

    st.divider()

    st.subheader("Monthly Sales and Demand Trends")

    monthly_data = data.copy()

    monthly_data["Month"] = (
        monthly_data["Date"].dt.to_period("M").astype(str)
    )

    monthly_data = monthly_data.groupby("Month")[
        ["Base_Sales", "Demand"]
    ].mean()

    st.line_chart(monthly_data)

    st.divider()

    st.subheader("Top 10 Products by Average Demand")

    top_products = (
        data.groupby("Product_ID")["Demand"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(top_products)


# ==========================================
# DEMAND PREDICTION
# ==========================================

elif page == "Demand Prediction":

    st.header("AI-Based Demand Prediction")

    st.write(
        "Enter product and market information to predict "
        "expected demand using our trained Deep Learning model."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        product_id = st.selectbox(
            "Select Product",
            sorted(data["Product_ID"].dropna().unique())
        )

        marketing_campaign = st.selectbox(
            "Marketing Campaign",
            sorted(data["Marketing_Campaign"].unique())
        )

        selected_date = st.date_input("Select Date")

        base_sales = st.number_input(
            "Base Sales",
            min_value=0.0,
            value=float(data["Base_Sales"].median())
        )

        marketing_effect = st.number_input(
            "Marketing Effect",
            value=float(data["Marketing_Effect"].median())
        )

        seasonal_trend = st.selectbox(
            "Seasonal Trend",
            ["Winter", "Spring", "Summer", "Fall"]
        )

        seasonal_effect = st.number_input(
            "Seasonal Effect",
            value=float(data["Seasonal_Effect"].median())
        )

    with col2:

        discount = st.number_input(
            "Discount",
            min_value=0.0,
            value=float(data["Discount"].median())
        )

        competitor_price = st.number_input(
            "Competitor Price",
            min_value=0.0,
            value=float(data["Competitor_Price"].median())
        )

        stock_availability = st.number_input(
            "Stock Availability",
            min_value=0.0,
            value=float(data["Stock_Availability"].median())
        )

        public_holiday = st.selectbox(
            "Public Holiday",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    if st.button("Predict Demand", type="primary"):

        if competitor_price <= 0:

            st.error("Competitor Price must be greater than zero.")

        else:

            input_data = pd.DataFrame([{
                "Base_Sales": base_sales,
                "Marketing_Effect": marketing_effect,
                "Seasonal_Trend": seasonal_trend,
                "Seasonal_Effect": seasonal_effect,
                "Discount": discount,
                "Competitor_Price": competitor_price,
                "Stock_Availability": stock_availability,
                "Public_Holiday": bool(public_holiday),
                "Product_ID": product_id,
                "Marketing_Campaign": marketing_campaign,
                "Month": selected_date.month,
                "Day": selected_date.day,
                "DayOfWeek": selected_date.weekday()
            }])

            processed_input = preprocessor.transform(input_data)

            prediction = demand_model.predict(
                processed_input,
                verbose=0
            )

            predicted_demand = max(
                0,
                float(np.expm1(prediction[0][0]))
            )

            st.success("Demand Prediction Completed!")

            st.metric(
                "Predicted Demand",
                f"{predicted_demand:,.0f} units"
            )


# ==========================================
# DYNAMIC PRICING
# ==========================================

elif page == "Dynamic Pricing":

    st.header("AI-Based Dynamic Pricing")

    st.write(
        "Get intelligent pricing recommendations using "
        "Deep Learning and Q-learning."
    )

    st.divider()

    st.subheader("Product Information")

    product_id = st.selectbox(
        "Select Product",
        sorted(q_learning_model["products"].keys())
    )

    product_model = q_learning_model["products"][product_id]

    col1, col2 = st.columns(2)

    with col1:

        current_price = st.number_input(
            "Current Selling Price",
            min_value=0.01,
            value=float(product_model["competitor_price"])
        )

        competitor_price = st.number_input(
            "Competitor Price",
            min_value=0.01,
            value=float(product_model["competitor_price"])
        )

        season = st.selectbox(
            "Current Season",
            ["Winter", "Spring", "Summer", "Fall"]
        )

        marketing_campaign = st.selectbox(
            "Marketing Campaign",
            sorted(data["Marketing_Campaign"].unique())
        )

        base_sales = st.number_input(
            "Base Sales",
            min_value=0.0,
            value=float(data["Base_Sales"].median())
        )

    with col2:

        marketing_effect = st.number_input(
            "Marketing Effect",
            value=float(product_model["marketing_median"])
        )

        seasonal_effect = st.number_input(
            "Seasonal Effect",
            value=float(data["Seasonal_Effect"].median())
        )

        discount = st.number_input(
            "Discount",
            min_value=0.0,
            value=float(data["Discount"].median())
        )

        stock_availability = st.number_input(
            "Stock Availability",
            min_value=0.0,
            value=float(data["Stock_Availability"].median())
        )

        public_holiday = st.selectbox(
            "Public Holiday",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.divider()

    # Generate pricing recommendation

    if st.button("Generate Recommended Price", type="primary"):

        if competitor_price <= 0 or current_price <= 0:

            st.error("Prices must be greater than zero.")

        else:

            # Prepare inputs for Deep Learning model

            input_data = pd.DataFrame([{
                "Base_Sales": base_sales,
                "Marketing_Effect": marketing_effect,
                "Seasonal_Trend": season,
                "Seasonal_Effect": seasonal_effect,
                "Discount": discount,
                "Competitor_Price": competitor_price,
                "Stock_Availability": stock_availability,
                "Public_Holiday": bool(public_holiday),
                "Product_ID": product_id,
                "Marketing_Campaign": marketing_campaign,
                "Month": pd.Timestamp.today().month,
                "Day": pd.Timestamp.today().day,
                "DayOfWeek": pd.Timestamp.today().weekday()
            }])

            # Predict demand automatically

            processed_input = preprocessor.transform(input_data)

            prediction = demand_model.predict(
                processed_input,
                verbose=0
            )

            predicted_demand = max(
                0,
                float(np.expm1(prediction[0][0]))
            )

            # Calculate current price ratio

            current_ratio = current_price / competitor_price

            # Determine demand level

            if predicted_demand < product_model["demand_median"] * 0.8:

                demand_level = 0

            elif predicted_demand < product_model["demand_median"] * 1.2:

                demand_level = 1

            else:

                demand_level = 2

            # Determine price level

            if current_ratio < 0.9:

                price_level = 0

            elif current_ratio < 1.1:

                price_level = 1

            else:

                price_level = 2

            # Determine marketing level

            if marketing_effect < product_model["marketing_median"]:

                marketing_level = 0

            else:

                marketing_level = 1

            # Convert season to numerical level

            season_levels = {
                "Winter": 0,
                "Spring": 1,
                "Summer": 2,
                "Fall": 3
            }

            season_level = season_levels[season]

            # Create Q-learning state

            state = (
                season_level,
                demand_level,
                price_level,
                marketing_level
            )

            # Get selected product Q-table

            q_table = product_model["q_table"]

            actions = q_learning_model["actions"]

            # Select best action

            if state in q_table:

                action_index = np.argmax(q_table[state])

                selected_action = actions[action_index]

                st.success("A learned pricing state was found.")

            else:

                selected_action = "KEEP"

                st.warning(
                    "This combination of inputs was not learned. "
                    "SmartPrice will keep the current price."
                )

            # Apply selected action

            if selected_action == "KEEP":

                new_ratio = current_ratio

            elif selected_action == "LOWER":

                new_ratio = current_ratio - 0.05

            elif selected_action == "RAISE":

                new_ratio = current_ratio + 0.05

            elif selected_action == "LOWER_BIG":

                new_ratio = current_ratio - 0.10

            else:

                new_ratio = current_ratio + 0.10

            # Apply safety limits

            new_ratio = np.clip(new_ratio, 0.8, 1.2)

            # Calculate recommended price

            recommended_price = competitor_price * new_ratio

            # Calculate percentage change

            price_change = (
                (recommended_price - current_price) / current_price
            ) * 100

            # Display AI results

            st.divider()

            st.subheader("AI Prediction Results")

            result_col1, result_col2 = st.columns(2)

            result_col1.metric(
                "Predicted Demand",
                f"{predicted_demand:,.0f} units"
            )

            result_col2.metric(
                "Recommended Action",
                selected_action
            )

            st.divider()

            st.subheader("Pricing Recommendation")

            price_col1, price_col2, price_col3 = st.columns(3)

            price_col1.metric(
                "Current Price",
                f"Rs. {current_price:,.2f}"
            )

            price_col2.metric(
                "Recommended Price",
                f"Rs. {recommended_price:,.2f}",
                delta=f"{recommended_price - current_price:+,.2f}"
            )

            price_col3.metric(
                "Competitor Price",
                f"Rs. {competitor_price:,.2f}"
            )

            # ==========================================
            # PRICE CHANGE ALERTS
            # ==========================================

            st.divider()

            st.subheader("Price Change Alert")

            if price_change > 10:

                st.error(
                    "HIGH PRIORITY ALERT: The AI recommends a significant "
                    "price increase. Please consult the business owner "
                    "before applying this price."
                )

            elif price_change > 5:

                st.warning(
                    "OWNER APPROVAL REQUIRED: The AI recommends increasing "
                    "the price. Please get approval from the business owner "
                    "before applying it."
                )

            elif price_change > 3:

                st.warning(
                    "PRICE CHANGE WARNING: Please review this recommendation "
                    "before applying it."
                )

            else:

                st.success(
                    "The recommended price change is within the normal range."
                )

            # ==========================================
            # OWNER APPROVAL SECTION
            # ==========================================

            st.divider()

            st.subheader("Owner Price Approval")

            st.write(
                "The business owner must review the AI recommendation "
                "before applying the new selling price."
            )

            approval_col1, approval_col2 = st.columns(2)

            with approval_col1:

                if st.button("Approve Price", type="primary"):

                    st.success(
                        f"Price Approved! New selling price: "
                        f"Rs. {recommended_price:,.2f}"
                    )

            with approval_col2:

                if st.button("Reject Price"):

                    st.warning(
                        f"Price Rejected! Current selling price remains "
                        f"Rs. {current_price:,.2f}"
                    )

            # ==========================================
            # ADDITIONAL INFORMATION
            # ==========================================

            st.divider()

            st.write(f"**Selected Product:** {product_id}")

            st.write(f"**Season:** {season}")

            st.write(f"**Expected Demand:** {predicted_demand:,.0f} units")


# ==========================================
# ANALYTICS
# ==========================================

elif page == "Analytics":

    st.header("SmartPrice Analytics")

    st.write(
        "Analyze product demand, sales and pricing trends."
    )

    st.divider()

    # COPY DATA FOR ANALYTICS

    analytics_data = data.copy()

    # ==========================================
    # 1. BUSINESS OVERVIEW
    # ==========================================

    st.subheader("Business Overview")

    total_records = len(analytics_data)

    total_products = analytics_data["Product_ID"].nunique()

    average_demand = analytics_data["Demand"].mean()

    average_price = analytics_data["Price"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")

    col2.metric("Total Products", total_products)

    col3.metric("Average Demand", f"{average_demand:,.2f}")

    col4.metric("Average Price", f"Rs. {average_price:,.2f}")

    st.divider()

    # ==========================================
    # 2. MONTHLY DEMAND TREND
    # ==========================================

    st.subheader("1. Monthly Demand Trend")

    monthly_demand = analytics_data.copy()

    monthly_demand["Month"] = (
        monthly_demand["Date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_demand = (
        monthly_demand.groupby("Month")["Demand"]
        .sum()
        .reset_index()
    )

    st.line_chart(
        monthly_demand,
        x="Month",
        y="Demand"
    )

    st.write(
        "This chart shows the total demand over different months."
    )

    st.divider()

    # ==========================================
    # 3. PRODUCT-WISE DEMAND COMPARISON
    # ==========================================

    st.subheader("2. Product-wise Demand Comparison")

    product_demand = (
        analytics_data.groupby("Product_ID")["Demand"]
        .sum()
        .reset_index()
    )

    st.bar_chart(
        product_demand,
        x="Product_ID",
        y="Demand"
    )

    st.write(
        "This chart compares the total demand of each product."
    )

    st.divider()

    # ==========================================
    # 4. AVERAGE PRICE BY PRODUCT
    # ==========================================

    st.subheader("3. Average Price by Product")

    product_price = (
        analytics_data.groupby("Product_ID")["Price"]
        .mean()
        .reset_index()
    )

    st.bar_chart(
        product_price,
        x="Product_ID",
        y="Price"
    )

    st.write(
        "This chart compares the average selling price of each product."
    )

    st.divider()

    # ==========================================
    # 5. PRICE VS DEMAND ANALYSIS
    # ==========================================

    st.subheader("4. Price vs Demand Analysis")

    st.scatter_chart(
        analytics_data,
        x="Price",
        y="Demand",
        color="Product_ID"
    )

    st.write(
        "This chart helps us understand the relationship "
        "between product prices and customer demand."
    )



