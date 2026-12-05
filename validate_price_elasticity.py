

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    HessianInversionWarning
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "product_daily_features.csv"

FILTERED_PATH = (
    BASE_DIR / "reports" / "reliable_price_elasticity_results.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "reports" / "price_elasticity_stability.csv"
)

MIN_PERIOD_OBSERVATIONS = 35
MIN_UNIQUE_PRICES = 3
MAX_CONTROL_RATIO = 0.50


def estimate_elasticity(data):

    data = data.copy()

    if len(data) < MIN_PERIOD_OBSERVATIONS:
        return None

    if data["AveragePrice"].nunique() < MIN_UNIQUE_PRICES:
        return None

    data["LogDemand"] = np.log(data["DailyDemand"])
    data["LogPrice"] = np.log(data["AveragePrice"])

    data["YearMonth"] = (
        data["Date"].dt.to_period("M").astype(str)
    )

    data["Weekday"] = (
        data["Date"].dt.day_of_week.astype(str)
    )

    controls = pd.get_dummies(
        data[["YearMonth", "Weekday"]],
        drop_first=True,
        dtype=float
    )

    # Remove controls with no variation.
    controls = controls.loc[
        :,
        controls.nunique() > 1
    ]

    # Avoid models with too many controls
    # relative to the available observations.
    max_controls = int(
        len(data) * MAX_CONTROL_RATIO
    )

    if controls.shape[1] > max_controls:
        return None

    X = pd.concat(
        [data[["LogPrice"]], controls],
        axis=1
    )

    X = sm.add_constant(
        X,
        has_constant="add"
    )

    y = data["LogDemand"]

    # Reject rank-deficient regression designs.
    if np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
        return None

    # Ensure enough residual degrees of freedom.
    if len(data) <= X.shape[1] + 2:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            model = sm.OLS(y, X).fit(
                cov_type="HC3"
            )

        elasticity = float(
            model.params["LogPrice"]
        )

        p_value = float(
            model.pvalues["LogPrice"]
        )

        ci = model.conf_int().loc["LogPrice"]

        ci_lower = float(ci.iloc[0])
        ci_upper = float(ci.iloc[1])

        values = [
            elasticity,
            p_value,
            ci_lower,
            ci_upper
        ]

        if not np.all(np.isfinite(values)):
            return None

        return {
            "elasticity": elasticity,
            "p_value": p_value,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "observations": int(model.nobs),
            "r_squared": float(model.rsquared)
        }

    except Exception:
        return None


def main():

    print("Loading dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not FILTERED_PATH.exists():
        raise FileNotFoundError(FILTERED_PATH)

    columns = [
        "Date",
        "ProductCode",
        "DailyDemand",
        "AveragePrice"
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns
    )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=columns
    )

    df = df[
        (df["DailyDemand"] > 0) &
        (df["AveragePrice"] > 0)
    ].copy()

    eligible = pd.read_csv(
        FILTERED_PATH
    )

    eligible_codes = set(
        eligible["ProductCode"].astype(int)
    )

    df = df[
        df["ProductCode"].isin(eligible_codes)
    ]

    df = df.sort_values(
        ["ProductCode", "Date"]
    )

    print("Eligible products:", len(eligible_codes))

    results = []

    skipped = 0

    for index, (code, product) in enumerate(
        df.groupby("ProductCode"),
        start=1
    ):

        product = product.sort_values("Date")

        split_index = len(product) // 2

        first_period = product.iloc[:split_index]
        second_period = product.iloc[split_index:]

        first = estimate_elasticity(first_period)
        second = estimate_elasticity(second_period)

        if first is None or second is None:
            skipped += 1
            continue

        stable_negative = (
            first["elasticity"] < 0
            and second["elasticity"] < 0
            and first["p_value"] < 0.05
            and second["p_value"] < 0.05
            and first["ci_upper"] < 0
            and second["ci_upper"] < 0
        )

        results.append({
            "ProductCode": int(code),

            "first_period_elasticity":
                first["elasticity"],

            "second_period_elasticity":
                second["elasticity"],

            "first_period_p_value":
                first["p_value"],

            "second_period_p_value":
                second["p_value"],

            "first_period_ci_lower":
                first["ci_lower"],

            "first_period_ci_upper":
                first["ci_upper"],

            "second_period_ci_lower":
                second["ci_lower"],

            "second_period_ci_upper":
                second["ci_upper"],

            "first_period_observations":
                first["observations"],

            "second_period_observations":
                second["observations"],

            "first_period_r_squared":
                first["r_squared"],

            "second_period_r_squared":
                second["r_squared"],

            "elasticity_difference": abs(
                first["elasticity"] -
                second["elasticity"]
            ),

            "stable_negative_association":
                stable_negative
        })

        if index % 250 == 0:
            print(f"Processed {index} products...")

    if not results:
        print("No products passed validation.")
        return

    result_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    stable_count = int(
        result_df["stable_negative_association"].sum()
    )

    print("\n========== IMPROVED TEMPORAL VALIDATION ==========")

    print("Products eligible:", len(eligible_codes))
    print("Products evaluated:", len(result_df))
    print("Products skipped:", skipped)
    print("Stable negative associations:", stable_count)

    print(
        "Passing percentage:",
        round(stable_count / len(result_df) * 100, 2),
        "%"
    )

    print(
        "Median absolute elasticity difference:",
        round(
            result_df["elasticity_difference"].median(),
            4
        )
    )

    print("\nSample results:")

    print(
        result_df.head(10).to_string(index=False)
    )

    print("\nReport saved to:")
    print(OUTPUT_PATH)

    print(
        "\nInterpretation: These are observational "
        "price-demand associations. Temporal stability "
        "does not establish causal price elasticity."
    )


if __name__ == "__main__":
    main()
