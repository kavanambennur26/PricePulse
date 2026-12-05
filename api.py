
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================================
# PRICEPULSE API CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

ELASTICITY_PATH = (
    BASE_DIR
    / "reports"
    / "price_elasticity_stability.csv"
)

API_VERSION = "1.5.0"

app = FastAPI(
    title="PricePulse API",
    description=(
        "Demand Forecasting, Dynamic Pricing, "
        "Revenue Optimization, Price Elasticity "
        "and Competitor Intelligence API"
    ),
    version=API_VERSION
)

FLASH_SALE_DURATION_SECONDS = 300
flash_sale_active_until = 0.0

COMPETITOR_API_URL = "http://127.0.0.1:8001"


# ==========================================================
# MODEL LOADING
# ==========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}. "
        "Run python train_model.py first."
    )

model = joblib.load(MODEL_PATH)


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


# ==========================================================
# PRICE ELASTICITY REPORT LOADING
# ==========================================================

def load_elasticity_data():

    if not ELASTICITY_PATH.exists():

        print(
            "WARNING: Elasticity report not found. "
            "Elasticity integration is unavailable."
        )

        return {}

    try:

        df = pd.read_csv(ELASTICITY_PATH)

        required_columns = [
            "ProductCode",
            "first_period_elasticity",
            "second_period_elasticity",
            "stable_negative_association"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:

            print(
                "WARNING: Missing elasticity columns:",
                missing
            )

            return {}

        df["ProductCode"] = pd.to_numeric(
            df["ProductCode"],
            errors="coerce"
        )

        df["first_period_elasticity"] = pd.to_numeric(
            df["first_period_elasticity"],
            errors="coerce"
        )

        df["second_period_elasticity"] = pd.to_numeric(
            df["second_period_elasticity"],
            errors="coerce"
        )

        df = df.dropna(
            subset=[
                "ProductCode",
                "first_period_elasticity",
                "second_period_elasticity"
            ]
        )

        stable_values = (
            df["stable_negative_association"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df = df[
            stable_values.isin(["true", "1", "yes"])
        ]

        df = df[
            np.isfinite(df["first_period_elasticity"])
            & np.isfinite(df["second_period_elasticity"])
            & (df["first_period_elasticity"] < 0)
            & (df["second_period_elasticity"] < 0)
        ]

        elasticity_data = {}

        for _, row in df.iterrows():

            code = int(row["ProductCode"])

            first = float(
                row["first_period_elasticity"]
            )

            second = float(
                row["second_period_elasticity"]
            )

            average = (first + second) / 2

            first_observations = None
            second_observations = None

            if "first_period_observations" in df.columns:

                value = pd.to_numeric(
                    row["first_period_observations"],
                    errors="coerce"
                )

                if pd.notna(value):
                    first_observations = int(value)

            if "second_period_observations" in df.columns:

                value = pd.to_numeric(
                    row["second_period_observations"],
                    errors="coerce"
                )

                if pd.notna(value):
                    second_observations = int(value)

            elasticity_data[code] = {

                "elasticity": float(average),

                "first_period_elasticity": first,

                "second_period_elasticity": second,

                "observations_first_period": (
                    first_observations
                ),

                "observations_second_period": (
                    second_observations
                ),

                "status": "Stable negative association"
            }

        print(
            f"Loaded {len(elasticity_data)} "
            "validated product elasticity estimates."
        )

        return elasticity_data

    except Exception as error:

        print(
            "WARNING: Could not load elasticity report:",
            str(error)
        )

        return {}


elasticity_data = load_elasticity_data()


# ==========================================================
# ALTERNATIVE VALIDATED PRODUCT SUGGESTION
# ==========================================================

def get_elasticity_suggestion(excluded_product_code=None):

    available_codes = sorted(elasticity_data.keys())

    for code in available_codes:

        if code == excluded_product_code:
            continue

        result = elasticity_data.get(code)

        if result is None:
            continue

        return {

            "product_code": code,

            "elasticity": result["elasticity"],

            "status": result["status"],

            "message": (
                "This is an alternative product with a "
                "validated observational elasticity estimate. "
                "It is not the elasticity estimate of the "
                "currently selected product."
            )
        }

    return None


# ==========================================================
# INPUT SCHEMAS
# ==========================================================

class DemandRequest(BaseModel):

    ProductCode: int
    CountryCode: int
    Year: int
    Month: int = Field(ge=1, le=12)
    Day: int = Field(ge=1, le=31)
    DayOfWeek: int = Field(ge=0, le=6)
    IsWeekend: int = Field(ge=0, le=1)
    Quarter: int = Field(ge=1, le=4)
    DemandLag1: float = Field(ge=0)
    DemandLag7: float = Field(ge=0)
    DemandLag14: float = Field(ge=0)
    DemandRolling7: float = Field(ge=0)
    DemandRolling30: float = Field(ge=0)
    PreviousPrice: float = Field(gt=0)


class CompetitorRequest(BaseModel):

    our_price: float = Field(gt=0)

    competitor_price: float = Field(gt=0)

    competitor_name: str = Field(
        default="Unknown Competitor",
        min_length=1,
        max_length=100
    )

    source: str = Field(
        default="Manual Entry",
        min_length=1,
        max_length=100
    )


class PricingRequest(BaseModel):

    current_price: float = Field(gt=0)

    competitor_price: float | None = Field(
        default=None,
        gt=0
    )

    inventory: int = Field(ge=0)

    predicted_daily_demand: float = Field(gt=0)

    historical_daily_demand: float = Field(gt=0)

    product_code: int | None = None

    flash_sale_active: bool = False


class FlashSaleEvent(BaseModel):

    detected: bool = True

    event_count: int = Field(ge=3)

    processing_latency_ms: float | None = Field(
        default=None,
        ge=0
    )

    source: str = "Flink CEP"


# ==========================================================
# HOME AND HEALTH
# ==========================================================

@app.get("/")
def home():

    return {
        "project": "PricePulse",
        "message": "Welcome to PricePulse API",
        "status": "running",
        "version": API_VERSION
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "elasticity_report_loaded": bool(elasticity_data),
        "validated_products_available": len(elasticity_data)
    }


# ==========================================================
# FLASH SALE EVENT ACTIVATION
# ==========================================================

@app.post("/flash-sale-event")
def activate_flash_sale(event: FlashSaleEvent):

    global flash_sale_active_until

    if not event.detected:

        flash_sale_active_until = 0.0

        return {
            "flash_sale_detected": False,
            "message": "Flash Sale deactivated"
        }

    flash_sale_active_until = (
        time.time() + FLASH_SALE_DURATION_SECONDS
    )

    return {
        "flash_sale_detected": True,
        "flash_sale_multiplier": 1.20,
        "active_duration_seconds": FLASH_SALE_DURATION_SECONDS,
        "event_count": event.event_count,
        "processing_latency_ms": event.processing_latency_ms,
        "source": event.source,
        "message": "Flash Sale activated successfully"
    }


# ==========================================================
# FLASH SALE STATUS
# ==========================================================

@app.get("/flash-sale-status")
def get_flash_sale_status():

    remaining_seconds = max(
        0,
        int(flash_sale_active_until - time.time())
    )

    active = remaining_seconds > 0

    return {
        "flash_sale_active": active,
        "flash_sale_detected": active,
        "flash_sale_multiplier": 1.20 if active else 1.0,
        "remaining_seconds": remaining_seconds,
        "active_duration_seconds": FLASH_SALE_DURATION_SECONDS
    }


# ==========================================================
# DEMAND FORECASTING
# ==========================================================

@app.post("/predict-demand")
def predict_demand(request: DemandRequest):

    try:

        input_data = pd.DataFrame(
            [request.model_dump()],
            columns=FEATURES
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "The model returned an invalid prediction."
            )

        return {
            "predicted_demand": round(
                max(0.0, prediction),
                2
            ),
            "unit": "quantity",
            "model": "Random Forest Regressor"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Demand prediction failed: {str(error)}"
        )


# ==========================================================
# PRICE ELASTICITY LOOKUP
# ==========================================================

@app.get("/price-elasticity/{product_code}")
def get_price_elasticity(product_code: int):

    result = elasticity_data.get(product_code)

    if result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "No validated stable negative "
                "elasticity estimate is available "
                "for this product."
            )
        )

    return {
        "product_code": product_code,
        **result,
        "interpretation": (
            "A 1% price increase is associated with "
            "an estimated percentage change in demand "
            "based on the observational elasticity estimate."
        ),
        "causal_warning": (
            "This is an observational association, "
            "not proof of a causal price response."
        )
    }


# ==========================================================
# REVENUE OPTIMIZATION HELPER
# ==========================================================

def optimize_revenue(
    current_price,
    predicted_demand,
    inventory,
    elasticity,
    minimum_price,
    maximum_price,
    fallback_price
):

    candidates = np.linspace(
        minimum_price,
        maximum_price,
        81
    )

    candidates = np.append(
        candidates,
        fallback_price
    )

    results = []

    for candidate_price in candidates:

        price_ratio = (
            candidate_price / current_price
        )

        scenario_demand = (
            predicted_demand
            * (price_ratio ** elasticity)
        )

        if not np.isfinite(scenario_demand):
            continue

        scenario_demand = max(
            0.0,
            float(scenario_demand)
        )

        expected_units_sold = min(
            scenario_demand,
            float(inventory)
        )

        expected_revenue = (
            candidate_price * expected_units_sold
        )

        if not np.isfinite(expected_revenue):
            continue

        results.append({
            "price": float(candidate_price),
            "demand": scenario_demand,
            "units_sold": expected_units_sold,
            "revenue": expected_revenue
        })

    if not results:

        raise ValueError(
            "No valid candidate prices could be evaluated."
        )

    best_revenue = max(
        item["revenue"] for item in results
    )

    best_candidates = [
        item for item in results
        if np.isclose(
            item["revenue"],
            best_revenue,
            rtol=1e-10,
            atol=1e-10
        )
    ]

    best_result = min(
        best_candidates,
        key=lambda item: abs(
            item["price"] - fallback_price
        )
    )

    return {
        "price": best_result["price"],
        "estimated_demand": best_result["demand"],
        "estimated_units_sold": best_result["units_sold"],
        "estimated_revenue": best_result["revenue"],
        "candidate_prices_evaluated": len(results)
    }


# ==========================================================
# DYNAMIC PRICING AND REVENUE OPTIMIZATION
# ==========================================================

@app.post("/recommend-price")
def recommend_price(request: PricingRequest):

    try:

        current_price = request.current_price
        competitor_price = request.competitor_price

        competitor_name = "Manual Entry"
        competitor_source = "Manual Entry"

        if request.product_code is not None:

            try:

                response = requests.get(
                    f"{COMPETITOR_API_URL}/competitor-prices/{request.product_code}",
                    timeout=5
                )

                response.raise_for_status()

                competitor_data = response.json()

                competitor_price = float(
                    competitor_data["competitor_price"]
                )

                competitor_name = (
                    competitor_data["competitor_name"]
                )

                competitor_source = (
                    competitor_data["source"]
                )

            except requests.exceptions.RequestException:

                if competitor_price is None:

                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Automatic competitor price retrieval "
                            "failed, and no manual price was provided."
                        )
                    )

        if competitor_price is None:

            raise HTTPException(
                status_code=422,
                detail=(
                    "Provide a manual competitor price or "
                    "a product code with an available "
                    "competitor price."
                )
            )

        inventory = request.inventory

        predicted_demand = request.predicted_daily_demand
        historical_demand = request.historical_daily_demand

        # 1. ML-INFORMED DEMAND ADJUSTMENT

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

        # 2. COMPETITOR PRICE BLENDING

        base_price = (
            0.70 * ml_adjusted_price
            + 0.30 * competitor_price
        )

        # 3. INVENTORY COVERAGE

        coverage = (
            inventory / predicted_demand
        )

        if coverage < 3:

            inventory_adjustment = 1.05

            inventory_reason = (
                "Low inventory: price increased by 5%."
            )

        elif coverage > 30:

            inventory_adjustment = 0.95

            inventory_reason = (
                "High inventory: price reduced by 5%."
            )

        else:

            inventory_adjustment = 1.0

            inventory_reason = (
                "Inventory is balanced: no adjustment."
            )

        # 4. BASELINE HEURISTIC PRICE

        fallback_price = (
            base_price * inventory_adjustment
        )

        minimum_price = current_price * 0.80
        maximum_price = current_price * 1.20

        fallback_price = max(
            minimum_price,
            min(fallback_price, maximum_price)
        )

        # 5. SELECTED PRODUCT ELASTICITY

        selected_elasticity = None
        suggested_product = None

        estimated_demand = None
        estimated_revenue = None
        estimated_units_sold = None

        candidate_prices_evaluated = 0

        elasticity_status = "Not available"

        revenue_optimization_status = "Not performed"

        optimization_method = (
            "Existing ML-informed pricing heuristic"
        )

        recommended_price = fallback_price

        if request.product_code is not None:

            selected_elasticity = elasticity_data.get(
                request.product_code
            )

        # 6. CANDIDATE-PRICE REVENUE OPTIMIZATION

        if selected_elasticity is not None:

            elasticity = selected_elasticity["elasticity"]

            elasticity_status = (
                "Validated observational estimate available"
            )

            if inventory > 0:

                optimization = optimize_revenue(
                    current_price=current_price,
                    predicted_demand=predicted_demand,
                    inventory=inventory,
                    elasticity=elasticity,
                    minimum_price=minimum_price,
                    maximum_price=maximum_price,
                    fallback_price=fallback_price
                )

                recommended_price = optimization["price"]

                estimated_demand = round(
                    optimization["estimated_demand"],
                    2
                )

                estimated_units_sold = round(
                    optimization["estimated_units_sold"],
                    2
                )

                estimated_revenue = round(
                    optimization["estimated_revenue"],
                    2
                )

                candidate_prices_evaluated = (
                    optimization["candidate_prices_evaluated"]
                )

                revenue_optimization_status = (
                    "Completed using validated observational elasticity"
                )

                optimization_method = (
                    "Constrained candidate-price search "
                    "using observational price elasticity "
                    "and inventory-limited expected sales."
                )

            else:

                estimated_demand = round(
                    predicted_demand
                    * (
                        fallback_price / current_price
                    ) ** elasticity,
                    2
                )

                estimated_units_sold = 0.0
                estimated_revenue = 0.0

                revenue_optimization_status = (
                    "Not performed: inventory is zero."
                )

        else:

            if request.product_code is None:

                elasticity_status = (
                    "Product code was not provided."
                )

            else:

                elasticity_status = (
                    "No validated estimate for selected product."
                )

                suggested_product = get_elasticity_suggestion(
                    excluded_product_code=request.product_code
                )

            revenue_optimization_status = (
                "Not performed: validated elasticity "
                "is unavailable for the selected product."
            )

        # 7. REVENUE ESTIMATION FOR FALLBACK CASE

        if (
            selected_elasticity is None
            and inventory > 0
        ):

            estimated_units_sold = None
            estimated_revenue = None
            estimated_demand = None

        # 8. FLASH SALE EMERGENCY PRICE ADJUSTMENT

        price_before_flash_sale = recommended_price

        flash_sale_triggered = (
            request.flash_sale_active
            or time.time() < flash_sale_active_until
        )

        flash_sale_multiplier = (
            1.20 if flash_sale_triggered else 1.0
        )

        recommended_price = (
            price_before_flash_sale * flash_sale_multiplier
        )

        if (
            flash_sale_triggered
            and selected_elasticity is not None
        ):

            elasticity = selected_elasticity["elasticity"]

            estimated_demand = round(
                predicted_demand
                * (recommended_price / current_price) ** elasticity,
                2
            )

            estimated_units_sold = round(
                min(inventory, estimated_demand),
                2
            )

            estimated_revenue = round(
                recommended_price * estimated_units_sold,
                2
            )

        # 9. EXPLANATION

        demand_percentage = (
            demand_adjustment * 100
        )

        reason = (
            f"ML demand adjustment: "
            f"{demand_percentage:+.2f}%. "
            f"{inventory_reason}"
        )

        if flash_sale_triggered:

            reason += (
                " Flash Sale detected: emergency 1.20x "
                "price multiplier applied."
            )

        if (
            selected_elasticity is not None
            and inventory > 0
        ):

            reason += (
                " Final price selected through "
                "constrained candidate-price revenue optimization."
            )

        # 10. API RESPONSE

        return {

            "recommended_price": round(
                recommended_price,
                2
            ),

            "flash_sale_detected": flash_sale_triggered,

            "flash_sale_multiplier": flash_sale_multiplier,

            "price_before_flash_sale": round(
                price_before_flash_sale,
                2
            ),

            "inventory_coverage_days": round(
                coverage,
                2
            ),

            "predicted_daily_demand": round(
                predicted_demand,
                2
            ),

            "historical_daily_demand": round(
                historical_demand,
                2
            ),

            "demand_ratio": round(
                demand_ratio,
                2
            ),

            "demand_adjustment_percentage": round(
                demand_percentage,
                2
            ),

            "inventory_adjustment_percentage": round(
                (inventory_adjustment - 1) * 100,
                2
            ),

            "product_code": request.product_code,

            "competitor_name": competitor_name,

            "competitor_source": competitor_source,

            "competitor_price": round(
                competitor_price,
                2
            ),

            "price_elasticity": (
                selected_elasticity["elasticity"]
                if selected_elasticity is not None
                else None
            ),

            "elasticity_status": elasticity_status,

            "estimated_demand_at_recommended_price": (
                estimated_demand
            ),

            "suggested_elasticity_product": (
                suggested_product
            ),

            "elasticity_interpretation": (
                "Scenario estimate based on observational "
                "price-demand association. Not a causal forecast."
                if selected_elasticity is not None
                else (
                    "No validated elasticity estimate is "
                    "available for the selected product."
                )
            ),

            "reason": reason,

            "method": optimization_method,

            "revenue_optimization_status": (
                revenue_optimization_status
            ),

            "estimated_revenue_at_recommended_price": (
                estimated_revenue
            ),

            "estimated_units_sold_at_recommended_price": (
                estimated_units_sold
            ),

            "candidate_prices_evaluated": (
                candidate_prices_evaluated
            ),

            "revenue_estimation_warning": (
                "Estimated revenue is a scenario calculation "
                "based on observational elasticity. It is not "
                "a guaranteed revenue outcome or causal estimate."
                if selected_elasticity is not None
                else (
                    "Revenue optimization was not performed "
                    "because validated elasticity is unavailable."
                )
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Price recommendation failed: {str(error)}"
            )
        )


# ==========================================================
# COMPETITOR INTELLIGENCE
# ==========================================================

@app.post("/compare-competitor")
def compare_competitor(request: CompetitorRequest):

    our_price = request.our_price
    competitor_price = request.competitor_price

    difference = (
        our_price - competitor_price
    )

    percentage = (
        difference / competitor_price
    ) * 100

    if difference > 0:

        status = "More expensive than competitor"

    elif difference < 0:

        status = "Cheaper than competitor"

    else:

        status = "Price matches competitor"

    return {

        "our_price": round(our_price, 2),

        "competitor_price": round(
            competitor_price,
            2
        ),

        "competitor_name": request.competitor_name,

        "source": request.source,

        "price_difference": round(
            difference,
            2
        ),

        "difference_percentage": round(
            percentage,
            2
        ),

        "competitive_status": status
    }


# ==========================================================
# AUTOMATIC COMPETITOR PRICE FETCHING
# ==========================================================

@app.get("/fetch-competitor-price/{product_code}")
def fetch_competitor_price(product_code: int):

    try:

        response = requests.get(
            f"{COMPETITOR_API_URL}/competitor-prices/{product_code}",
            timeout=5
        )

        response.raise_for_status()

        competitor_data = response.json()

        return {

            "product_code": product_code,

            "competitor_name": competitor_data["competitor_name"],

            "competitor_price": competitor_data["competitor_price"],

            "source": competitor_data["source"],

            "fetched_at": competitor_data["fetched_at"],

            "fetch_status": "Successful"
        }

    except requests.exceptions.HTTPError as error:

        if (
            error.response is not None
            and error.response.status_code == 404
        ):

            raise HTTPException(
                status_code=404,
                detail="Competitor price not found for this product."
            )

        raise HTTPException(
            status_code=502,
            detail="Competitor price service returned an error."
        )

    except requests.exceptions.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Competitor price service is unavailable."
        )


# ==========================================================
# SYSTEM STATUS
# ==========================================================

@app.get("/system-status")
def system_status():

    return {

        "project": "PricePulse",

        "api_status": "Online",

        "model_status": "Loaded",

        "model_name": "Random Forest Regressor",

        "api_version": API_VERSION,

        "elasticity_status": (
            "Available"
            if elasticity_data
            else "Unavailable"
        ),

        "validated_elasticity_products": len(
            elasticity_data
        ),

        "available_services": [

            "Demand Forecasting",

            "ML-Informed Dynamic Pricing",

            "Revenue Optimization",

            "Price Elasticity Analysis",

            "Competitor Intelligence",

            "Flash Sale Event Activation"

        ]
    }
