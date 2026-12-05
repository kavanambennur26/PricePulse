
from pathlib import Path
import pandas as pd

# =====================================================
# PRICEPULSE - DATA PREPROCESSING
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

INPUT_FILE = DATA_DIR / "Online Retail.xlsx"
CLEAN_FILE = DATA_DIR / "online_retail_cleaned.csv"
CANCELLED_FILE = DATA_DIR / "cancelled_transactions.csv"
INVALID_FILE = DATA_DIR / "invalid_transactions.csv"


def load_data():
    """Load the original retail dataset."""
    print("Loading original dataset...")
    df = pd.read_excel(INPUT_FILE)
    print(f"Original records: {len(df):,}")
    return df


def clean_data(df):
    """Clean retail transactions without modifying the original data."""

    df = df.copy()

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Normalize transaction identifiers
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    # Identify cancelled orders
    cancelled_mask = df["InvoiceNo"].str.startswith("C", na=False)
    cancelled = df[cancelled_mask].copy()
    sales = df[~cancelled_mask].copy()

    # Identify invalid sales records
    invalid_mask = (
        (sales["Quantity"] <= 0)
        | (sales["UnitPrice"] <= 0)
        | (sales["StockCode"].isna())
        | (sales["InvoiceDate"].isna())
    )

    invalid = sales[invalid_mask].copy()
    sales = sales[~invalid_mask].copy()

    # Handle missing product descriptions
    sales["Description"] = (
        sales["Description"]
        .fillna("Unknown Product")
        .astype(str)
        .str.strip()
    )

    # Convert data types
    sales["InvoiceDate"] = pd.to_datetime(
        sales["InvoiceDate"], errors="coerce"
    )

    sales["CustomerID"] = sales["CustomerID"].astype("Int64")

    # Calculate transaction revenue
    sales["Revenue"] = sales["Quantity"] * sales["UnitPrice"]

    # Extract time-based features
    sales["Year"] = sales["InvoiceDate"].dt.year
    sales["Month"] = sales["InvoiceDate"].dt.month
    sales["Day"] = sales["InvoiceDate"].dt.day
    sales["Hour"] = sales["InvoiceDate"].dt.hour
    sales["DayOfWeek"] = sales["InvoiceDate"].dt.dayofweek
    sales["IsWeekend"] = (
        sales["DayOfWeek"] >= 5
    ).astype(int)

    # Save cleaned records and audit files
    sales.to_csv(CLEAN_FILE, index=False)
    cancelled.to_csv(CANCELLED_FILE, index=False)
    invalid.to_csv(INVALID_FILE, index=False)

    return sales, cancelled, invalid


def main():
    df = load_data()

    cleaned, cancelled, invalid = clean_data(df)

    print("\n========== CLEANING SUMMARY ==========")
    print(f"Original records: {len(df):,}")
    print(f"Clean sales records: {len(cleaned):,}")
    print(f"Cancelled records: {len(cancelled):,}")
    print(f"Invalid records: {len(invalid):,}")
    print(f"Missing Customer IDs retained: {cleaned['CustomerID'].isna().sum():,}")
    print(f"Missing descriptions filled: {(cleaned['Description'] == 'Unknown Product').sum():,}")

    print("\nCleaned dataset saved to:")
    print(CLEAN_FILE)

    print("\nData preprocessing completed successfully!")


if __name__ == "__main__":
    main()
