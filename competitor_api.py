
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="PricePulse Competitor Price Feed",
    description="Simulated external competitor pricing service",
    version="1.0.0"
)

# Simulated competitor price database
COMPETITOR_PRICES = {
    0: {
        "competitor_name": "Retailer Alpha",
        "competitor_price": 95.00
    },
    6: {
        "competitor_name": "Retailer Beta",
        "competitor_price": 92.50
    },
    10: {
        "competitor_name": "Retailer Gamma",
        "competitor_price": 110.00
    }
}


@app.get("/competitor-prices/{product_code}")
def get_competitor_price(product_code: int):

    if product_code not in COMPETITOR_PRICES:
        raise HTTPException(
            status_code=404,
            detail="No competitor price found for this product."
        )

    price_data = COMPETITOR_PRICES[product_code]

    return {
        "product_code": product_code,
        "competitor_name": price_data["competitor_name"],
        "competitor_price": price_data["competitor_price"],
        "source": "Simulated External REST API",
        "fetched_at": datetime.now(timezone.utc).isoformat()
    }
