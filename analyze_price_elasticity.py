
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "product_daily_features.csv"
OUTPUT_DIR = BASE_DIR / "reports"

MIN_OBSERVATIONS = 30
MIN_UNIQUE_PRICES = 3
MIN_PRICE_CHANGE_PERCENT = 1.0


def prepare_data():
    print("\nLoading product daily features...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    columns = [
        "Date",
        "ProductCode",
        "DailyDemand",
        "AveragePrice"
    ]

    df = pd.read_csv(DATA_PATH, usecols=columns)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["DailyDemand"] = pd.to_numeric(
        df["DailyDemand"],
        errors="coerce"
    )

    df["AveragePrice"] = pd.to_numeric(
        df["AveragePrice"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Date",
            "ProductCode",
            "DailyDemand",
            "AveragePrice"
        ]
    )

    # Positive demand and price are required for log transformation.
    df = df[
        (df["DailyDemand"] > 0) &
        (df["AveragePrice"] > 0)
    ].copy()

    df = df.sort_values(
        ["ProductCode", "Date"]
    )

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    print(f"Valid sales records: {len(df):,}")
    print(
        "Products available:",
        df["ProductCode"].nunique()
    )

    return df


def estimate_product_elasticity(product_df):
    product_df = product_df.copy()

    product_df["LogDemand"] = np.log(
        product_df["DailyDemand"]
    )

    product_df["LogPrice"] = np.log(
        product_df["AveragePrice"]
    )

    # Calendar controls help account for broad seasonal
    # and weekday patterns in observed demand.
    product_df["YearMonth"] = (
        product_df["Date"].dt.to_period("M").astype(str)
    )

    product_df["Weekday"] = (
        product_df["Date"].dt.dayofweek.astype(str)
    )

    calendar_controls = pd.get_dummies(
        product_df[["YearMonth", "Weekday"]],
        drop_first=True,
        dtype=float
    )

    X = pd.concat(
        [
            product_df[["LogPrice"]],
            calendar_controls
        ],
        axis=1
    )

    X = sm.add_constant(X, has_constant="add")

    y = product_df["LogDemand"]

    # Remove constant or duplicate columns if present.
    X = X.loc[:, ~X.columns.duplicated()]

    try:
        model = sm.OLS(y, X).fit(
            cov_type="HC3"
        )

        elasticity = float(
            model.params["LogPrice"]
        )

        confidence_interval = model.conf_int().loc[
            "LogPrice"
        ]

        p_value = float(
            model.pvalues["LogPrice"]
        )

        return {
            "elasticity": elasticity,
            "ci_lower": float(confidence_interval.iloc[0]),
            "ci_upper": float(confidence_interval.iloc[1]),
            "p_value": p_value,
            "r_squared": float(model.rsquared),
            "observations": int(model.nobs),
            "unique_prices": int(
                product_df["AveragePrice"].nunique()
            )
        }

    except Exception:
        return None


def main():
    df = prepare_data()

    print("\nEstimating product-level price elasticity...")

    results = []

    grouped = df.groupby("ProductCode")

    total_products = len(grouped)

    for index, (product_code, product_df) in enumerate(
        grouped,
        start=1
    ):
        observations = len(product_df)

        unique_prices = product_df[
            "AveragePrice"
        ].nunique()

        if observations < MIN_OBSERVATIONS:
            continue

        if unique_prices < MIN_UNIQUE_PRICES:
            continue

        price_range = (
            product_df["AveragePrice"].max() -
            product_df["AveragePrice"].min()
        )

        average_price = product_df[
            "AveragePrice"
        ].mean()

        price_variation_percent = (
            price_range / average_price
        ) * 100

        if price_variation_percent < MIN_PRICE_CHANGE_PERCENT:
            continue

        estimate = estimate_product_elasticity(
            product_df
        )

        if estimate is None:
            continue

        estimate["ProductCode"] = int(product_code)
        estimate["price_variation_percent"] = float(
            price_variation_percent
        )

        results.append(estimate)

        if index % 250 == 0:
            print(
                f"Processed {index:,}/{total_products:,} products"
            )

    if not results:
        print("No reliable regression results were produced.")
        return

    result_df = pd.DataFrame(results)

    result_df["significant"] = (
        result_df["p_value"] < 0.05
    )

    result_df["elasticity_category"] = np.select(
        [
            result_df["elasticity"] < -1,
            result_df["elasticity"] >= -1
        ],
        [
            "Elastic",
            "Inelastic"
        ],
        default="Unclassified"
    )

    result_df["interpretation"] = np.select(
        [
            (
                (result_df["elasticity"] < 0) &
                result_df["significant"]
            ),
            (
                (result_df["elasticity"] >= 0) &
                result_df["significant"]
            )
        ],
        [
            "Significant negative price association",
            "Significant positive price association"
        ],
        default="No statistically significant price association"
    )

    result_df = result_df.sort_values(
        "elasticity"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "price_elasticity_results.csv"
    )

    result_df.to_csv(
        output_path,
        index=False
    )

    significant_negative = result_df[
        (result_df["elasticity"] < 0) &
        (result_df["significant"])
    ]

    print("\n========== PRICE ELASTICITY RESULTS ==========")

    print(
        "Products successfully analyzed:",
        len(result_df)
    )

    print(
        "Statistically significant negative estimates:",
        len(significant_negative)
    )

    print(
        "Average estimated elasticity:",
        round(result_df["elasticity"].mean(), 4)
    )

    print(
        "Median estimated elasticity:",
        round(result_df["elasticity"].median(), 4)
    )

    print("\nMost elastic products:")
    print(
        result_df[
            [
                "ProductCode",
                "elasticity",
                "ci_lower",
                "ci_upper",
                "p_value",
                "observations"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nResults saved to:")
    print(output_path)

    print(
        "\nIMPORTANT: These are observational associations, "
        "not causal estimates. They should not be used for "
        "automatic price changes without further validation."
    )


if __name__ == "__main__":
    main()
