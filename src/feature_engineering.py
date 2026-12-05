
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================================
# PRICEPULSE - DAILY FEATURE ENGINEERING
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "online_retail_cleaned.csv"
OUTPUT_FILE = BASE_DIR / "data" / "product_daily_features.csv"

GROUP_COLUMNS = ["StockCode", "Country"]

print("\n========== PRICEPULSE FEATURE ENGINEERING ==========\n")

# ==========================================================
# 1. LOAD CLEANED DATA
# ==========================================================

print("Loading cleaned retail dataset...")

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "Country": "string",
        "Description": "string",
        "CustomerID": "string"
    },
    parse_dates=["InvoiceDate"]
)

df["Date"] = df["InvoiceDate"].dt.normalize()

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

print(f"Loaded records: {len(df):,}")

# ==========================================================
# 2. AGGREGATE DIRECTLY BY PRODUCT, COUNTRY AND DATE
# ==========================================================

print("Aggregating daily product sales...")

daily_sales = (
    df.groupby(
        ["StockCode", "Country", "Date"],
        observed=True,
        sort=False
    )
    .agg(
        DailyDemand=("Quantity", "sum"),
        DailyRevenue=("Revenue", "sum"),
        TransactionCount=("InvoiceNo", "nunique"),
        UniqueCustomers=("CustomerID", "nunique"),
        ProductName=("Description", "first")
    )
    .reset_index()
)

daily_sales["AveragePrice"] = (
    daily_sales["DailyRevenue"] / daily_sales["DailyDemand"]
)

print(f"Observed product-country-day records: {len(daily_sales):,}")

# ==========================================================
# 3. CREATE COMPLETE CALENDAR-DAY TIMELINES
# ==========================================================

print("Creating complete daily timelines...")

daily_sales = daily_sales.sort_values(
    GROUP_COLUMNS + ["Date"]
)

complete_groups = []

for (stock_code, country), group in daily_sales.groupby(
    GROUP_COLUMNS,
    sort=False,
    observed=True
):

    group = group.set_index("Date").sort_index()

    calendar = pd.date_range(
        start=group.index.min(),
        end=group.index.max(),
        freq="D"
    )

    expanded = group.reindex(calendar)
    expanded.index.name = "Date"

    # Restore product and country identifiers.
    expanded["StockCode"] = stock_code
    expanded["Country"] = country

    # No-sale days have zero demand and revenue.
    zero_columns = [
        "DailyDemand",
        "DailyRevenue",
        "TransactionCount",
        "UniqueCustomers"
    ]

    expanded[zero_columns] = expanded[zero_columns].fillna(0)

    # Keep actual prices separate from carried-forward prices.
    expanded["PriceObserved"] = (
        expanded["AveragePrice"].notna().astype("int8")
    )

    # Forward-fill the latest observed price.
    expanded["ReferencePrice"] = expanded["AveragePrice"].ffill()

    expanded["ProductName"] = (
        expanded["ProductName"].ffill().bfill()
    )

    complete_groups.append(expanded.reset_index())

features = pd.concat(
    complete_groups,
    ignore_index=True
)

del complete_groups, daily_sales, df

print(f"Complete daily records: {len(features):,}")

# ==========================================================
# 4. CALENDAR FEATURES
# ==========================================================

print("Creating calendar features...")

features["Year"] = features["Date"].dt.year
features["Month"] = features["Date"].dt.month
features["Day"] = features["Date"].dt.day
features["DayOfWeek"] = features["Date"].dt.day_of_week
features["IsWeekend"] = (
    features["DayOfWeek"] >= 5
).astype("int8")
features["Quarter"] = features["Date"].dt.quarter

# ==========================================================
# 5. DEMAND LAG FEATURES
# ==========================================================

print("Creating calendar-based demand lags...")

features = features.sort_values(
    GROUP_COLUMNS + ["Date"]
).reset_index(drop=True)

grouped = features.groupby(
    GROUP_COLUMNS,
    sort=False,
    observed=True
)

features["DemandLag1"] = grouped["DailyDemand"].shift(1)
features["DemandLag7"] = grouped["DailyDemand"].shift(7)
features["DemandLag14"] = grouped["DailyDemand"].shift(14)

# Rolling features use previous days only.
features["DemandRolling7"] = grouped["DailyDemand"].transform(
    lambda series: series.shift(1).rolling(
        window=7,
        min_periods=1
    ).mean()
)

features["DemandRolling30"] = grouped["DailyDemand"].transform(
    lambda series: series.shift(1).rolling(
        window=30,
        min_periods=1
    ).mean()
)

# ==========================================================
# 6. PRICE FEATURES
# ==========================================================

print("Creating price-related features...")

grouped = features.groupby(
    GROUP_COLUMNS,
    sort=False,
    observed=True
)

features["PreviousPrice"] = grouped["ReferencePrice"].shift(1)

features["PriceChange"] = (
    features["ReferencePrice"] - features["PreviousPrice"]
)

features["PriceChangePercent"] = (
    features["PriceChange"]
    / features["PreviousPrice"].replace(0, np.nan)
) * 100

# ==========================================================
# 7. PRODUCT AND COUNTRY ENCODING
# ==========================================================

print("Encoding product and country identifiers...")

features["ProductCode"] = pd.factorize(
    features["StockCode"]
)[0]

features["CountryCode"] = pd.factorize(
    features["Country"]
)[0]

# ==========================================================
# 8. CLEAN AND SAVE FEATURES
# ==========================================================

print("Finalizing feature dataset...")

features = features.replace(
    [np.inf, -np.inf],
    np.nan
)

features = features.sort_values(
    GROUP_COLUMNS + ["Date"]
).reset_index(drop=True)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

features.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# 9. VALIDATION SUMMARY
# ==========================================================

print("\n========== FEATURE ENGINEERING SUMMARY ==========")

print(f"Total daily records: {len(features):,}")

print(
    "Unique products:",
    features["StockCode"].nunique()
)

print(
    "Unique countries:",
    features["Country"].nunique()
)

print(
    "Number of features:",
    len(features.columns)
)

print(
    "Date range:",
    features["Date"].min().date(),
    "to",
    features["Date"].max().date()
)

print(
    "Duplicate product-country-days:",
    features.duplicated(
        ["StockCode", "Country", "Date"]
    ).sum()
)

print(
    "Missing values in lag features:"
)

lag_columns = [
    "DemandLag1",
    "DemandLag7",
    "DemandLag14",
    "DemandRolling7",
    "DemandRolling30"
]

print(features[lag_columns].isna().sum())

print(f"\nSaved feature dataset to: {OUTPUT_FILE}")

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
