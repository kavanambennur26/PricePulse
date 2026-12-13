
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import requests


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PricePulse | Dynamic Pricing",
    page_icon="📈",
    layout="wide"
)


# ==========================================================
# PROJECT PATHS AND CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "product_daily_features.csv.gz"
MODEL_FILE = BASE_DIR / "models" / "best_model.pkl"
METRICS_FILE = BASE_DIR / "models" / "model_metrics.json"

SLIDING_WINDOW_FILE = (
    BASE_DIR / "reports" / "demand_sliding_windows.csv"
)

API_BASE_URL = "https://pricepulse-api-il11.onrender.com"

FEATURES = [
    "ProductCode",
    "CountryCode",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Quarter",
    "DemandLag1",
    "DemandLag7",
    "DemandLag14",
    "DemandRolling7",
    "DemandRolling30",
    "PreviousPrice"
]

INTEGER_FIELDS = {
    "ProductCode",
    "CountryCode",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Quarter"
}


# ==========================================================
# CUSTOM STYLING
# ==========================================================

st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0b1220 !important;
    color: #e2e8f0 !important;
}

[data-testid="stHeader"] {
    background-color: #0b1220 !important;
}

[data-testid="stSidebar"] {
    background-color: #101b2d !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #e2e8f0 !important;
}

p, label, span, li,
[data-testid="stMarkdownContainer"] {
    color: #e2e8f0;
}

[data-testid="stMetric"] {
    background-color: #17243a !important;
    border: 1px solid #29415f !important;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
}

div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    background-color: #17243a !important;
    background: #17243a !important;
    color: #ffffff !important;
    border-color: #38bdf8 !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {
    color: #e2e8f0 !important;
}

[data-testid="stMetricDelta"] {
    background-color: #243650 !important;
    color: #ffffff !important;
}

[data-testid="stMetricDelta"] svg {
    color: #38bdf8 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD MODEL, DATA AND METRICS
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_FILE,
        low_memory=False,
        parse_dates=["Date"]
    )


@st.cache_data
def load_metrics():
    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


if not MODEL_FILE.exists():
    st.error(
        "Trained model not found. Run python train_model.py first."
    )
    st.stop()

if not DATA_FILE.exists():
    st.error(
        "Feature dataset not found. Check data/product_daily_features.csv.gz."
    )
    st.stop()

if not METRICS_FILE.exists():
    st.error(
        "Model metrics file not found. Check models/model_metrics.json."
    )
    st.stop()


try:
    model = load_model()
    df = load_data()
    metrics = load_metrics()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================================
# DATA VALIDATION
# ==========================================================

REQUIRED_COLUMNS = [
    "Date",
    "StockCode",
    "Country",
    "DailyDemand",
    "DailyRevenue",
    "ReferencePrice"
] + FEATURES

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    st.error(
        "The feature dataset is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

if df.empty:
    st.error("The feature dataset is empty.")
    st.stop()

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df.dropna(
    subset=["Date", "StockCode", "Country"],
    inplace=True
)

if df.empty:
    st.error("No valid product records are available.")
    st.stop()


# ==========================================================
# API HELPER
# ==========================================================

def call_pricepulse_api(
    endpoint,
    payload=None,
    timeout=10,
    show_error=False
):
    """Send GET or POST requests to the PricePulse API."""

    try:

        url = f"{API_BASE_URL}/{endpoint}"

        if payload is None:

            response = requests.get(
                url,
                timeout=timeout
            )

        else:

            response = requests.post(
                url,
                json=payload,
                timeout=timeout
            )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if show_error:
            st.warning(f"API request failed: {error}")

        return None

    except ValueError:

        if show_error:
            st.warning("The API returned an invalid response.")

        return None


# ==========================================================
# FLASH SALE STATUS HELPER
# ==========================================================

def get_flash_sale_status():

    result = call_pricepulse_api(
        "flash-sale-status",
        timeout=3
    )

    if isinstance(result, dict):
        return result

    return None


# ==========================================================
# COMMON DATA HELPERS
# ==========================================================

def get_product_records(stock_code, country):

    records = df[
        (df["StockCode"] == stock_code)
        & (df["Country"] == country)
    ].copy()

    return records.sort_values("Date")


def get_latest_price(record):

    price = pd.to_numeric(
        record["ReferencePrice"],
        errors="coerce"
    )

    if (
        pd.isna(price)
        or not np.isfinite(price)
        or price <= 0
    ):
        return 0.0

    return float(price)


def get_valid_number(value, default=0.0):

    try:

        number = float(value)

        if np.isfinite(number):
            return number

    except (TypeError, ValueError):
        pass

    return default


def get_valid_integer(value, default=0):

    number = get_valid_number(value, default)

    return int(number)


# ==========================================================
# PRODUCT-COUNTRY SELECTOR
# ==========================================================

def select_product_country(key):

    combinations = (
        df[["StockCode", "Country"]]
        .drop_duplicates()
        .sort_values(["StockCode", "Country"])
    )

    options = list(
        combinations.itertuples(
            index=False,
            name=None
        )
    )

    if not options:

        st.error(
            "No product-country combinations are available."
        )

        return None, None

    selected = st.selectbox(
        "Select Product and Country",
        options,
        format_func=lambda x: f"{x[0]} | {x[1]}",
        key=key
    )

    return selected


# ==========================================================
# DEMAND PREDICTION
# ==========================================================

def predict_demand(record):

    payload = {}

    for feature in FEATURES:

        value = get_valid_number(
            record[feature]
        )

        if feature in INTEGER_FIELDS:

            payload[feature] = int(value)

        else:

            payload[feature] = float(value)

    result = call_pricepulse_api(
        "predict-demand",
        payload
    )

    if isinstance(result, dict):

        if "predicted_demand" not in result:

            raise ValueError(
                "The demand API response is missing predicted_demand."
            )

        prediction = get_valid_number(
            result["predicted_demand"],
            default=np.nan
        )

        if not np.isfinite(prediction):

            raise ValueError(
                "The API returned an invalid prediction."
            )

        return max(0.0, prediction), "FastAPI"

    input_data = pd.DataFrame(
        [payload],
        columns=FEATURES
    )

    prediction = float(
        model.predict(input_data)[0]
    )

    if not np.isfinite(prediction):

        raise ValueError(
            "The local model returned an invalid prediction."
        )

    return max(0.0, prediction), "Local model"


# ==========================================================
# LOCAL PRICE CALCULATION FALLBACK
# ==========================================================

def calculate_recommended_price(
    current_price,
    predicted_demand,
    historical_demand,
    competitor_price,
    inventory,
    discount_percent
):

    if current_price <= 0:
        return None

    if predicted_demand < 0 or inventory < 0:
        return None

    historical_demand = max(
        historical_demand,
        0.01
    )

    demand_ratio = (
        predicted_demand / historical_demand
    )

    demand_adjustment = max(
        -0.05,
        min(
            (demand_ratio - 1.0) * 0.05,
            0.05
        )
    )

    ml_adjusted_price = (
        current_price * (1 + demand_adjustment)
    )

    if competitor_price > 0:

        base_price = (
            0.70 * ml_adjusted_price
            + 0.30 * competitor_price
        )

    else:

        base_price = ml_adjusted_price

    if predicted_demand <= 0:

        coverage = float("inf")

    else:

        coverage = inventory / predicted_demand

    if coverage < 3:

        inventory_factor = 1.05

    elif coverage > 30:

        inventory_factor = 0.95

    else:

        inventory_factor = 1.0

    recommended = (
        base_price
        * inventory_factor
        * (1 - discount_percent / 100)
    )

    lower_limit = current_price * 0.80
    upper_limit = current_price * 1.20

    recommended = min(
        max(recommended, lower_limit),
        upper_limit
    )

    return round(recommended, 2)


# ==========================================================
# SLIDING WINDOW DATA LOADER
# ==========================================================


@st.cache_data(show_spinner="Loading selected sliding-window data...")
def load_sliding_window_data(product=None, country=None):

    recent_chunks = []

    for chunk in pd.read_csv(
        SLIDING_WINDOW_FILE,
        dtype={
            "StockCode": "string",
            "Country": "string"
        },
        chunksize=50000
    ):

        if product is not None and country is not None:
            chunk = chunk[
                (chunk["StockCode"] == str(product))
                & (chunk["Country"] == str(country))
            ]

        if not chunk.empty:
            recent_chunks.append(chunk.tail(100))

            if len(recent_chunks) > 5:
                recent_chunks.pop(0)

    if not recent_chunks:
        return pd.DataFrame()

    result = pd.concat(recent_chunks, ignore_index=True)

    result["WindowStart"] = pd.to_datetime(result["WindowStart"])
    result["WindowEnd"] = pd.to_datetime(result["WindowEnd"])

    return result.tail(100).reset_index(drop=True)



# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("📈 PricePulse")

st.sidebar.caption(
    "Adaptive Dynamic Pricing & Revenue Optimization Engine"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Demand Forecasting",
        "Dynamic Pricing",
        "Competitor Intelligence",
        "Inventory Management",
        "Flash Sale Detection",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("🔌 API Status")

api_health = call_pricepulse_api(
    "health",
    timeout=3
)

if (
    isinstance(api_health, dict)
    and api_health.get("status") == "healthy"
):

    st.sidebar.success("API Connected")

else:

    st.sidebar.error("API Offline")

    st.sidebar.caption(
        "Local demand prediction is available as a fallback."
    )

st.sidebar.divider()

st.sidebar.info(
    "AI-powered retail pricing intelligence"
)


# ==========================================================
# PAGE 1: OVERVIEW
# ==========================================================

if page == "Overview":

    st.title("📈 PricePulse")

    st.subheader(
        "ADAPTIVE DYNAMIC PRICING & REVENUE OPTIMIZATION ENGINE"
    )

    st.caption(
        "An intelligent machine learning platform for demand "
        "forecasting, competitor intelligence and dynamic pricing."
    )

    st.divider()

    total_products = df["StockCode"].nunique()
    total_countries = df["Country"].nunique()
    total_records = len(df)

    total_revenue = pd.to_numeric(
        df["DailyRevenue"],
        errors="coerce"
    ).fillna(0).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Products",
        f"{total_products:,}"
    )

    col2.metric(
        "Countries",
        f"{total_countries:,}"
    )

    col3.metric(
        "Dataset Records",
        f"{total_records:,}"
    )

    col4.metric(
        "Total Historical Revenue",
        f"£{total_revenue:,.2f}"
    )

    st.divider()

    st.subheader("📊 Business Intelligence Overview")

    st.markdown("#### Revenue Trend")

    revenue_trend = (
        df.groupby("Date")["DailyRevenue"]
        .sum()
        .reset_index()
        .sort_values("Date")
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        revenue_trend["Date"],
        revenue_trend["DailyRevenue"]
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (£)")
    ax.set_title("Daily Revenue Trend")

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("⚙️ Platform Capabilities")

    col1, col2, col3 = st.columns(3)

    col1.info("📊 Machine Learning Demand Forecasting")
    col2.info("💰 Adaptive Price Recommendation")
    col3.info("🌐 Competitor Price Comparison")

    st.success(
        "PricePulse dashboard is ready for pricing intelligence."
    )


# ==========================================================
# PAGE 2: DEMAND FORECASTING
# ==========================================================

elif page == "Demand Forecasting":

    st.title("📊 Demand Forecasting")

    st.caption(
        "Predict product demand using the trained "
        "Random Forest machine learning model."
    )

    st.divider()

    selected_product, selected_country = select_product_country(
        "demand_product_country"
    )

    if selected_product is not None:

        records = get_product_records(
            selected_product,
            selected_country
        )

        if records.empty:

            st.warning(
                "No historical records found for this product and country."
            )

        else:

            latest = records.iloc[-1]

            st.subheader("📈 Historical Demand")

            fig, ax = plt.subplots(figsize=(12, 4))

            ax.plot(
                records["Date"],
                records["DailyDemand"]
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Daily Demand")
            ax.set_title("Historical Product Demand")

            plt.xticks(rotation=45)
            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("⏱️ Sliding Window Demand Analysis")

            st.caption(
                "Demand aggregated using 5-minute windows "
                "that slide forward every 1 minute."
            )

            try:

                sliding_data = load_sliding_window_data(
    selected_product,
    selected_country
)

                product_windows = sliding_data
                if product_windows.empty:

                    st.info(
                        "No sliding-window demand records found "
                        "for this product and country."
                    )

                else:

                    product_windows = product_windows.sort_values(
                        "WindowEnd"
                    )

                    latest_window = product_windows.iloc[-1]

                    metric1, metric2 = st.columns(2)

                    metric1.metric(
                        "Latest 5-Minute Demand",
                        f"{latest_window['TotalDemand']:.0f} units"
                    )

                    metric2.metric(
                        "Transactions in Window",
                        f"{latest_window['TransactionCount']:.0f}"
                    )

                    st.caption(
                        f"Latest window: "
                        f"{latest_window['WindowStart']} "
                        f"to {latest_window['WindowEnd']}"
                    )

                    st.subheader("Sliding Window Demand Trend")

                    recent_windows = product_windows.tail(100)

                    st.line_chart(
                        recent_windows.set_index("WindowEnd")[
                            "TotalDemand"
                        ]
                    )

                    with st.expander(
                        "View Recent Sliding Window Records"
                    ):

                        st.dataframe(
                            recent_windows.tail(10),
                            use_container_width=True,
                            hide_index=True
                        )

            except FileNotFoundError:

                st.warning(
                    "Sliding-window dataset not found. "
                    "Please generate the aggregation file first."
                )

            except Exception as error:

                st.warning(
                    f"Unable to load sliding-window data: {error}"
                )

            st.divider()

            st.subheader("🤖 AI Demand Prediction")

            if st.button(
                "Predict Product Demand",
                key="predict_demand_button"
            ):

                with st.spinner("Predicting demand..."):

                    try:

                        predicted, prediction_source = predict_demand(
                            latest
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Predicted Daily Demand",
                            f"{predicted:.2f} units"
                        )

                        col2.metric(
                            "Last Recorded Demand",
                            f"{get_valid_number(latest['DailyDemand']):.2f} units"
                        )

                        st.caption(
                            f"Prediction source: {prediction_source}"
                        )

                        st.success(
                            "Demand prediction completed successfully."
                        )

                    except Exception as error:

                        st.error(
                            f"Demand prediction failed: {error}"
                        )


# ==========================================================
# PAGE 3: DYNAMIC PRICING
# ==========================================================

elif page == "Dynamic Pricing":

    st.title("💰 Dynamic Pricing Engine")

    st.caption(
        "Generate adaptive product price recommendations using "
        "predicted demand, competitor prices and inventory."
    )

    st.divider()

    selected_product, selected_country = select_product_country(
        "pricing_product_country"
    )

    if selected_product is not None:

        records = get_product_records(
            selected_product,
            selected_country
        )

        if records.empty:

            st.warning(
                "No historical records found for this product and country."
            )

        else:

            latest = records.iloc[-1]

            current_price = get_latest_price(latest)

            st.subheader("📦 Product Information")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Current Reference Price",
                f"£{current_price:.2f}"
            )

            col2.metric(
                "Historical Daily Demand",
                f"{get_valid_number(latest['DailyDemand']):.2f}"
            )

            col3.metric(
                "Last Updated",
                latest["Date"].strftime("%d %b %Y")
            )

            if current_price <= 0:

                st.error(
                    "A valid reference price is not available "
                    "for this product and country."
                )

            else:

                try:

                    predicted_demand, prediction_source = predict_demand(
                        latest
                    )

                except Exception as error:

                    predicted_demand = None

                    st.error(
                        f"Demand prediction failed: {error}"
                    )

                if predicted_demand is not None:

                    st.metric(
                        "Predicted Daily Demand",
                        f"{predicted_demand:.2f} units"
                    )

                    st.caption(
                        f"Demand prediction source: {prediction_source}"
                    )

                    st.divider()

                    st.subheader("⚙️ Pricing Parameters")

                    col1, col2 = st.columns(2)

                    with col1:

                        competitor_price = st.number_input(
                            "Enter Competitor Price (£)",
                            min_value=0.01,
                            value=float(current_price),
                            step=0.50,
                            key="pricing_competitor_price"
                        )

                    with col2:

                        inventory = st.number_input(
                            "Available Inventory (Units)",
                            min_value=0,
                            value=100,
                            step=10,
                            key="inventory_input"
                        )

                    discount_percent = st.slider(
                        "Promotional Discount (%)",
                        min_value=0,
                        max_value=30,
                        value=0,
                        step=1,
                        key="pricing_discount"
                    )

                    st.divider()

                    if st.button(
                        "🚀 Generate Recommended Price",
                        key="generate_price_button"
                    ):

                        demand_for_pricing = max(
                            predicted_demand,
                            0.01
                        )

                        historical_demand = get_valid_number(
                            latest.get(
                                "DemandRolling7",
                                latest["DailyDemand"]
                            ),
                            get_valid_number(
                                latest["DailyDemand"],
                                0.0
                            )
                        )

                        historical_demand = max(
                            historical_demand,
                            0.01
                        )

                        product_code = get_valid_integer(
                            latest["ProductCode"]
                        )

                        payload = {
                            "current_price": float(current_price),
                            "competitor_price": float(competitor_price),
                            "inventory": int(inventory),
                            "predicted_daily_demand": float(
                                demand_for_pricing
                            ),
                            "historical_daily_demand": float(
                                historical_demand
                            ),
                            "product_code": product_code
                        }

                        with st.spinner(
                            "Calculating recommended price..."
                        ):

                            result = call_pricepulse_api(
                                "recommend-price",
                                payload
                            )

                        api_reason = None
                        api_method = None
                        inventory_coverage = None

                        api_competitor_price = None
                        api_competitor_name = None
                        api_competitor_source = None

                        estimated_revenue = None
                        estimated_units_sold = None
                        revenue_status = None

                        if isinstance(result, dict):

                            try:

                                recommended = float(
                                    result["recommended_price"]
                                )

                                if (
                                    not np.isfinite(recommended)
                                    or recommended <= 0
                                ):

                                    raise ValueError(
                                        "Invalid recommended price."
                                    )

                                api_reason = result.get("reason")
                                api_method = result.get("method")

                                inventory_coverage = result.get(
                                    "inventory_coverage_days"
                                )

                                api_competitor_price = result.get(
                                    "competitor_price"
                                )

                                api_competitor_name = result.get(
                                    "competitor_name"
                                )

                                api_competitor_source = (
                                    result.get("competitor_source")
                                    or result.get("source")
                                )

                                estimated_revenue = result.get(
                                    "estimated_revenue_at_recommended_price"
                                )

                                estimated_units_sold = result.get(
                                    "estimated_units_sold_at_recommended_price"
                                )

                                revenue_status = result.get(
                                    "revenue_optimization_status"
                                )

                                recommended *= (
                                    1 - discount_percent / 100
                                )

                                recommended = min(
                                    max(
                                        recommended,
                                        current_price * 0.80
                                    ),
                                    current_price * 1.20
                                )

                                recommended = round(
                                    recommended,
                                    2
                                )

                                calculation_source = "FastAPI backend"

                            except (
                                KeyError,
                                TypeError,
                                ValueError
                            ):

                                result = None

                        else:

                            result = None

                        if result is None:

                            recommended = calculate_recommended_price(
                                current_price,
                                demand_for_pricing,
                                historical_demand,
                                competitor_price,
                                inventory,
                                discount_percent
                            )

                            calculation_source = "Local fallback"

                            inventory_coverage = (
                                inventory / demand_for_pricing
                            )

                        if recommended is None:

                            st.error(
                                "Unable to calculate a valid price."
                            )

                        else:

                            difference = (
                                recommended - current_price
                            )

                            percentage_change = (
                                difference / current_price
                            ) * 100

                            st.divider()

                            st.subheader(
                                "🎯 Recommended Pricing Result"
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Current Price",
                                f"£{current_price:.2f}"
                            )

                            col2.metric(
                                "Recommended Price",
                                f"£{recommended:.2f}",
                                f"{difference:+.2f}"
                            )

                            col3.metric(
                                "Price Change",
                                f"{percentage_change:+.2f}%"
                            )

                            if recommended > current_price:

                                st.success(
                                    "Recommended action: Increase product price."
                                )

                            elif recommended < current_price:

                                st.info(
                                    "Recommended action: Reduce product price."
                                )

                            else:

                                st.info(
                                    "Recommended action: Maintain current price."
                                )

                            st.caption(
                                f"Calculation source: {calculation_source}"
                            )

                            if api_reason:
                                st.write(
                                    f"**Pricing explanation:** {api_reason}"
                                )

                            if api_method:
                                st.caption(
                                    f"Pricing method: {api_method}"
                                )

                            if api_competitor_price is not None:

                                competitor_value = get_valid_number(
                                    api_competitor_price,
                                    default=np.nan
                                )

                                if np.isfinite(competitor_value):

                                    st.write(
                                        f"**API Competitor Price:** "
                                        f"£{competitor_value:.2f}"
                                    )

                            if api_competitor_name:
                                st.caption(
                                    f"Competitor: {api_competitor_name}"
                                )

                            if api_competitor_source:
                                st.caption(
                                    f"Competitor price source: "
                                    f"{api_competitor_source}"
                                )

                            if inventory_coverage is not None:

                                coverage_value = get_valid_number(
                                    inventory_coverage,
                                    default=np.nan
                                )

                                if np.isfinite(coverage_value):

                                    st.metric(
                                        "Estimated Inventory Coverage",
                                        f"{coverage_value:.2f} days"
                                    )

                                else:

                                    st.metric(
                                        "Estimated Inventory Coverage",
                                        "Unlimited at zero demand"
                                    )

                            if (
                                estimated_revenue is not None
                                or estimated_units_sold is not None
                            ):

                                st.divider()

                                st.subheader(
                                    "💰 Revenue Optimization"
                                )

                                revenue_col1, revenue_col2 = st.columns(2)

                                if estimated_revenue is not None:

                                    revenue_value = get_valid_number(
                                        estimated_revenue,
                                        default=np.nan
                                    )

                                    if np.isfinite(revenue_value):

                                        revenue_col1.metric(
                                            "Estimated Revenue",
                                            f"£{revenue_value:,.2f}"
                                        )

                                if estimated_units_sold is not None:

                                    units_value = get_valid_number(
                                        estimated_units_sold,
                                        default=np.nan
                                    )

                                    if np.isfinite(units_value):

                                        revenue_col2.metric(
                                            "Estimated Units Sold",
                                            f"{units_value:,.2f}"
                                        )

                                if revenue_status:
                                    st.caption(
                                        f"Status: {revenue_status}"
                                    )

                                if isinstance(result, dict):

                                    revenue_warning = result.get(
                                        "revenue_estimation_warning"
                                    )

                                    if revenue_warning:
                                        st.info(revenue_warning)

                                st.caption(
                                    "Revenue estimates are supplied by the API. "
                                    "The displayed recommended price may include "
                                    "an additional promotional discount applied "
                                    "by this dashboard."
                                )

                            st.divider()

                            st.subheader(
                                "📉 Price Elasticity Analysis"
                            )

                            selected_elasticity = None

                            if (
                                isinstance(result, dict)
                                and result.get("price_elasticity") is not None
                            ):

                                elasticity_value = get_valid_number(
                                    result["price_elasticity"],
                                    default=np.nan
                                )

                                if np.isfinite(elasticity_value):
                                    selected_elasticity = elasticity_value

                            if selected_elasticity is not None:

                                st.metric(
                                    "Selected Product Price Elasticity",
                                    f"{selected_elasticity:.3f}"
                                )

                                if selected_elasticity < -1:

                                    st.info(
                                        "Demand is estimated to be price elastic. "
                                        "A price increase may lead to a proportionally "
                                        "larger decrease in demand."
                                    )

                                elif selected_elasticity < 0:

                                    st.info(
                                        "Demand is estimated to be price inelastic. "
                                        "A price increase may lead to a proportionally "
                                        "smaller decrease in demand."
                                    )

                                else:

                                    st.warning(
                                        "The estimated price-demand relationship "
                                        "is not negative."
                                    )

                                if current_price > 0 and recommended > 0:

                                    estimated_demand = (
                                        demand_for_pricing
                                        * (
                                            recommended / current_price
                                        ) ** selected_elasticity
                                    )

                                    if np.isfinite(estimated_demand):

                                        st.metric(
                                            "Illustrative Demand at Recommended Price",
                                            f"{estimated_demand:.2f} units/day"
                                        )

                                st.caption(
                                    "This is an observational scenario estimate, "
                                    "not a causal forecast or guarantee."
                                )

                            else:

                                st.warning(
                                    "No validated elasticity estimate is available "
                                    "for this selected product."
                                )

                                st.caption(
                                    f"Selected ProductCode: {product_code}"
                                )

                            st.caption(
                                "Alternative product estimates are never used "
                                "for selected product pricing."
                            )

                            suggestion = (
                                result.get("suggested_elasticity_product")
                                if isinstance(result, dict)
                                else None
                            )

                            if isinstance(suggestion, dict):

                                st.subheader(
                                    "Alternative Product with "
                                    "Validated Elasticity"
                                )

                                alternative_code = suggestion.get(
                                    "product_code"
                                )

                                alternative_elasticity = get_valid_number(
                                    suggestion.get("elasticity"),
                                    default=np.nan
                                )

                                col1, col2 = st.columns(2)

                                col1.metric(
                                    "Alternative ProductCode",
                                    str(alternative_code)
                                )

                                if np.isfinite(alternative_elasticity):

                                    col2.metric(
                                        "Alternative Product Elasticity",
                                        f"{alternative_elasticity:.3f}"
                                    )

                                else:

                                    col2.metric(
                                        "Alternative Product Elasticity",
                                        "Unavailable"
                                    )

                                st.info(
                                    suggestion.get(
                                        "message",
                                        "A validated observational estimate "
                                        "is available for this alternative product."
                                    )
                                )

                                st.caption(
                                    "This estimate belongs to a different product. "
                                    "It must not be used as the selected product's "
                                    "elasticity or for its pricing calculation."
                                )

                            else:

                                st.info(
                                    "No alternative product with a validated "
                                    "elasticity estimate is currently available."
                                )

                            st.caption(
                                "Price elasticity estimates are observational "
                                "associations. They do not establish causal effects."
                            )


# ==========================================================
# PAGE 4: COMPETITOR INTELLIGENCE
# ==========================================================

elif page == "Competitor Intelligence":

    st.title("🌐 Competitor Intelligence")

    st.caption(
        "Compare product prices against competitor prices "
        "and identify competitive pricing positions."
    )

    st.divider()

    selected_product, selected_country = select_product_country(
        "competitor_product_country"
    )

    if selected_product is not None:

        records = get_product_records(
            selected_product,
            selected_country
        )

        if records.empty:

            st.warning(
                "No historical records found for this product and country."
            )

        else:

            latest = records.iloc[-1]

            current_price = get_latest_price(latest)

            if current_price <= 0:

                st.error(
                    "A valid reference price is not available."
                )

            else:

                st.metric(
                    "Our Current Reference Price",
                    f"£{current_price:.2f}"
                )

                our_price = st.number_input(
                    "Our Price (£)",
                    min_value=0.01,
                    value=float(current_price),
                    step=0.50,
                    key="comparison_our_price"
                )

                competitor_name = st.text_input(
                    "Competitor Name",
                    value="Test Store",
                    key="competitor_name"
                )

                competitor_price = st.number_input(
                    "Enter Competitor Price (£)",
                    min_value=0.01,
                    value=float(current_price),
                    step=0.50,
                    key="comparison_competitor_price"
                )

                price_source = st.text_input(
                    "Competitor Price Source",
                    value="Manual Entry",
                    key="competitor_price_source"
                )

                if st.button(
                    "🔍 Compare Prices",
                    key="compare_prices_button"
                ):

                    if not competitor_name.strip():

                        st.error(
                            "Please enter a competitor name."
                        )

                    elif not price_source.strip():

                        st.error(
                            "Please enter the price source."
                        )

                    else:

                        payload = {
                            "our_price": float(our_price),
                            "competitor_price": float(competitor_price),
                            "competitor_name": competitor_name.strip(),
                            "source": price_source.strip()
                        }

                        with st.spinner("Comparing prices..."):

                            result = call_pricepulse_api(
                                "compare-competitor",
                                payload
                            )

                        if result is not None:

                            try:

                                difference = float(
                                    result["price_difference"]
                                )

                                percentage = float(
                                    result["difference_percentage"]
                                )

                                status = result["competitive_status"]

                                if (
                                    not np.isfinite(difference)
                                    or not np.isfinite(percentage)
                                ):

                                    raise ValueError(
                                        "Invalid comparison result."
                                    )

                                col1, col2, col3 = st.columns(3)

                                col1.metric(
                                    "Our Price",
                                    f"£{our_price:.2f}"
                                )

                                col2.metric(
                                    "Competitor Price",
                                    f"£{competitor_price:.2f}"
                                )

                                col3.metric(
                                    "Price Difference",
                                    f"£{difference:+.2f}"
                                )

                                st.divider()

                                st.subheader(
                                    "📊 Competitive Position"
                                )

                                st.write(
                                    f"**Competitor:** "
                                    f"{result.get('competitor_name', competitor_name)}"
                                )

                                st.write(
                                    f"**Price Source:** "
                                    f"{result.get('source', price_source)}"
                                )

                                st.metric(
                                    "Difference Percentage",
                                    f"{percentage:+.2f}%"
                                )

                                if difference > 0:

                                    st.warning(
                                        "Our product is more expensive than "
                                        "the competitor."
                                    )

                                elif difference < 0:

                                    st.success(
                                        "Our product is cheaper than "
                                        "the competitor."
                                    )

                                else:

                                    st.info(
                                        "Our product price matches the competitor."
                                    )

                                st.write(
                                    f"**Competitive Status:** {status}"
                                )

                            except (
                                KeyError,
                                TypeError,
                                ValueError
                            ):

                                st.error(
                                    "The API returned an invalid comparison result."
                                )

                        else:

                            st.error(
                                "Competitor comparison could not be completed. "
                                "Start the FastAPI backend and try again."
                            )

                st.caption(
                    "Competitor prices are entered manually in this "
                    "prototype. A live competitor data API has not "
                    "been connected."
                )


# ==========================================================
# PAGE 5: INVENTORY MANAGEMENT
# ==========================================================

elif page == "Inventory Management":

    st.title("📦 Inventory Management")

    st.caption(
        "Estimate inventory coverage using predicted daily demand "
        "and identify potential stockout or overstock risks."
    )

    st.divider()

    selected_product, selected_country = select_product_country(
        "inventory_product_country"
    )

    if selected_product is not None:

        records = get_product_records(
            selected_product,
            selected_country
        )

        if records.empty:

            st.warning(
                "No historical records found for this product and country."
            )

        else:

            latest = records.iloc[-1]

            st.subheader("📋 Product Information")

            col1, col2 = st.columns(2)

            col1.metric(
                "Last Recorded Daily Demand",
                f"{get_valid_number(latest['DailyDemand']):.2f} units"
            )

            col2.metric(
                "Reference Price",
                f"£{get_latest_price(latest):.2f}"
            )

            inventory = st.number_input(
                "Available Inventory (Units)",
                min_value=0,
                value=100,
                step=10,
                key="inventory_management_quantity"
            )

            if st.button(
                "📊 Analyze Inventory",
                key="analyze_inventory_button"
            ):

                with st.spinner("Analyzing inventory..."):

                    try:

                        predicted_demand, source = predict_demand(
                            latest
                        )

                        if predicted_demand <= 0:

                            coverage = float("inf")

                        else:

                            coverage = inventory / predicted_demand

                        st.divider()

                        st.subheader("📈 Inventory Analysis")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Available Inventory",
                            f"{inventory:,} units"
                        )

                        col2.metric(
                            "Predicted Daily Demand",
                            f"{predicted_demand:.2f} units"
                        )

                        if np.isfinite(coverage):

                            col3.metric(
                                "Inventory Coverage",
                                f"{coverage:.2f} days"
                            )

                        else:

                            col3.metric(
                                "Inventory Coverage",
                                "Unlimited at zero demand"
                            )

                        st.caption(
                            f"Prediction source: {source}"
                        )

                        if predicted_demand <= 0:

                            st.info(
                                "The model predicts zero daily demand. "
                                "Inventory coverage cannot be estimated "
                                "using a zero-demand forecast."
                            )

                        elif coverage < 3:

                            st.error(
                                "Potential stockout risk: inventory "
                                "may last fewer than 3 days."
                            )

                            st.write(
                                "Suggested action: Review replenishment "
                                "requirements."
                            )

                        elif coverage > 30:

                            st.warning(
                                "Potential overstock risk: inventory "
                                "may last more than 30 days."
                            )

                            st.write(
                                "Suggested action: Consider promotional "
                                "pricing or inventory reduction."
                            )

                        else:

                            st.success(
                                "Inventory is within the prototype's "
                                "balanced coverage range."
                            )

                        if predicted_demand > 0:

                            recommended_stock = int(
                                np.ceil(predicted_demand * 7)
                            )

                            st.metric(
                                "Estimated 7-Day Demand",
                                f"{recommended_stock:,} units"
                            )

                            st.caption(
                                "This is a simple demand-based inventory "
                                "estimate, not an automated replenishment "
                                "system."
                            )

                    except Exception as error:

                        st.error(
                            f"Inventory analysis failed: {error}"
                        )


# ==========================================================
# PAGE 6: FLASH SALE DETECTION
# ==========================================================

elif page == "Flash Sale Detection":

    st.title("⚡ Flash Sale Detection")

    st.caption(
        "Monitor CEP-triggered Flash Sale events and analyze "
        "historical demand spikes."
    )

    st.divider()

    # ==============================================
    # ACTUAL FLASH SALE API STATUS
    # ==============================================

    st.subheader("🚨 Flash Sale API Status")

    flash_status = get_flash_sale_status()

    if flash_status is None:

        st.warning(
            "Flash Sale API status is unavailable. "
            "Check that the FastAPI backend is running."
        )

    elif flash_status.get("flash_sale_active"):

        st.error("⚡ FLASH SALE ACTIVE")

        status_col1, status_col2 = st.columns(2)

        status_col1.metric(
            "Emergency Price Multiplier",
            f"{get_valid_number(flash_status.get('flash_sale_multiplier'), 1.20):.2f}×"
        )

        status_col2.metric(
            "Time Remaining",
            f"{get_valid_integer(flash_status.get('remaining_seconds'))} seconds"
        )

        st.caption(
            "The API has an active Flash Sale event. "
            "The emergency multiplier is applied by the pricing API."
        )

    else:

        st.success("No active Flash Sale")

        st.metric(
            "Current Price Multiplier",
            f"{get_valid_number(flash_status.get('flash_sale_multiplier'), 1.0):.2f}×"
        )

    st.caption(
        "This status reflects the FastAPI event activation state. "
        "The integrated CEP demonstration uses a bounded synthetic "
        "event sequence; this dashboard does not claim continuous "
        "live streaming."
    )

    if st.button(
        "🔄 Refresh Flash Sale Status",
        key="refresh_flash_sale_status"
    ):

        st.rerun()

    st.divider()

    # ==============================================
    # PRODUCT SELECTION
    # ==============================================

    selected_product, selected_country = select_product_country(
        "flash_product_country"
    )

    if selected_product is not None:

        records = get_product_records(
            selected_product,
            selected_country
        ).copy()

        if records.empty:

            st.warning(
                "No historical records found for this product and country."
            )

        else:

            records["DailyDemand"] = pd.to_numeric(
                records["DailyDemand"],
                errors="coerce"
            ).fillna(0)

            records = records.sort_values("Date")

            records["Previous7DayAverage"] = (
                records["DailyDemand"]
                .shift(1)
                .rolling(
                    window=7,
                    min_periods=7
                )
                .mean()
            )

            records["DemandSpikeRatio"] = np.where(
                records["Previous7DayAverage"] > 0,
                (
                    records["DailyDemand"]
                    / records["Previous7DayAverage"]
                ),
                np.nan
            )

            records["FlashSaleFlag"] = (
                (records["Previous7DayAverage"] > 0)
                &
                (
                    records["DailyDemand"]
                    >= 2 * records["Previous7DayAverage"]
                )
            )

            detected_events = records[
                records["FlashSaleFlag"]
            ].copy()

            st.subheader("📈 Historical Demand Spike Analysis")

            fig, ax = plt.subplots(figsize=(12, 4))

            ax.plot(
                records["Date"],
                records["DailyDemand"],
                label="Actual Daily Demand"
            )

            ax.plot(
                records["Date"],
                records["Previous7DayAverage"],
                label="Previous 7-Day Average"
            )

            if not detected_events.empty:

                ax.scatter(
                    detected_events["Date"],
                    detected_events["DailyDemand"],
                    label="Detected Demand Spike",
                    marker="o"
                )

            ax.set_xlabel("Date")
            ax.set_ylabel("Demand")
            ax.set_title("Historical Demand Spike Detection")

            ax.legend()

            plt.xticks(rotation=45)
            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            # ==============================================
            # FIVE-MINUTE SLIDING WINDOW DEMAND ANALYSIS
            # ==============================================

            st.subheader(
                "⏱️ Sliding Window Demand Analysis"
            )

            st.caption(
                "Demand aggregated using 5-minute windows "
                "that slide forward every 1 minute."
            )

            try:

                sliding_data = load_sliding_window_data(
    selected_product,
    selected_country
)
                product_windows = sliding_data
                if product_windows.empty:

                    st.info(
                        "No sliding-window demand records found "
                        "for this product and country."
                    )

                else:

                    product_windows = product_windows.sort_values(
                        "WindowEnd"
                    )

                    latest_window = product_windows.iloc[-1]

                    metric1, metric2 = st.columns(2)

                    metric1.metric(
                        "Latest 5-Minute Demand",
                        f"{latest_window['TotalDemand']:.0f} units"
                    )

                    metric2.metric(
                        "Transactions in Window",
                        f"{latest_window['TransactionCount']:.0f}"
                    )

                    st.caption(
                        f"Latest window: "
                        f"{latest_window['WindowStart']} "
                        f"to {latest_window['WindowEnd']}"
                    )

                    st.subheader("Sliding Window Demand Trend")

                    recent_windows = product_windows.tail(100)

                    st.line_chart(
                        recent_windows.set_index("WindowEnd")[
                            "TotalDemand"
                        ]
                    )

                    with st.expander(
                        "View Recent Sliding Window Records"
                    ):

                        st.dataframe(
                            recent_windows.tail(10),
                            use_container_width=True,
                            hide_index=True
                        )

            except FileNotFoundError:

                st.warning(
                    "Sliding-window dataset not found. "
                    "Please generate the aggregation file first."
                )

            except Exception as error:

                st.warning(
                    f"Unable to load sliding-window data: {error}"
                )

            # ==============================================
            # DEMAND SPIKE SUMMARY
            # ==============================================

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Detected Historical Demand Spikes",
                f"{len(detected_events):,}"
            )

            col2.metric(
                "Days Analyzed",
                f"{len(records):,}"
            )

            if detected_events.empty:

                st.success(
                    "No historical demand spikes were detected "
                    "using the current detection rule."
                )

            else:

                st.warning(
                    "Unusual historical demand spikes were detected. "
                    "These events may require further investigation."
                )

                display_events = detected_events[
                    [
                        "Date",
                        "DailyDemand",
                        "Previous7DayAverage",
                        "DemandSpikeRatio"
                    ]
                ].copy()

                display_events["Date"] = (
                    display_events["Date"].dt.strftime("%Y-%m-%d")
                )

                display_events = display_events.rename(
                    columns={
                        "DailyDemand": "Actual Demand",
                        "Previous7DayAverage": "Previous 7-Day Average",
                        "DemandSpikeRatio": "Demand Spike Ratio"
                    }
                )

                st.dataframe(
                    display_events.sort_values(
                        "Date",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "A historical demand spike does not prove that a flash "
                "sale occurred. Promotions, seasonal events and other "
                "factors may also cause unusual demand. Historical "
                "analysis is separate from the CEP event activation "
                "displayed above."
            )


# ==========================================================
# PAGE 7: MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    st.title("🧠 Model Performance")

    st.caption(
        "Review the trained model's evaluation metrics "
        "and compare the Random Forest and XGBoost models."
    )

    st.divider()

    st.subheader("🏆 Selected Model")

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Model",
        "Random Forest"
    )

    col2.metric(
        "Selection Criterion",
        "Lowest Test MAE"
    )

    st.divider()

    st.subheader("📊 Model Comparison")

    comparison = pd.DataFrame(
        {
            "Model": [
                "Random Forest",
                "XGBoost"
            ],
            "MAE": [
                4.5609,
                4.7033
            ],
            "RMSE": [
                25.6128,
                26.0090
            ],
            "R² Score": [
                0.1516,
                0.1251
            ],
            "Training Time (seconds)": [
                188.77,
                28.54
            ]
        }
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("📈 Mean Absolute Error")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        comparison["Model"],
        comparison["MAE"]
    )

    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Model MAE Comparison")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("📉 Root Mean Squared Error")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        comparison["Model"],
        comparison["RMSE"]
    )

    ax.set_ylabel("Root Mean Squared Error")
    ax.set_title("Model RMSE Comparison")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("📁 Saved Model Metrics")

    st.caption(
        "The following information is loaded from "
        "models/model_metrics.json."
    )

    st.json(metrics)

    st.divider()

    st.subheader("🔍 Model Interpretation")

    st.write(
        "- Random Forest was selected because it achieved "
        "the lower test MAE in the recorded experiment."
    )

    st.write(
        "- XGBoost achieved a test MAE below 8 in this experiment."
    )

    st.write(
        "- The R² scores are relatively modest, so the models "
        "still have limitations in explaining demand variation."
    )

    st.write(
        "- Evaluation results are based on the available historical "
        "Online Retail dataset and chronological test split."
    )

    st.info(
        "The measured model metrics do not establish a guaranteed "
        "revenue increase, stockout reduction or production-level "
        "pricing improvement."
    )

    st.success(
        "Model performance report loaded successfully."
    )
