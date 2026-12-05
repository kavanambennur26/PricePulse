from pathlib import Path
import pandas as pd
class DemandAggregator:
    """
    Five-minute sliding demand windows with one-minute intervals.
    Demand is grouped separately by product and country.
    """

    def __init__(self, window_minutes=5, slide_minutes=1):
        if window_minutes <= 0 or slide_minutes <= 0:
            raise ValueError("Durations must be positive.")

        if slide_minutes > window_minutes:
            raise ValueError("Slide cannot exceed window duration.")

        self.window_minutes = window_minutes
        self.slide_minutes = slide_minutes

    def aggregate(self, transactions):
        required = {
            "InvoiceDate", "InvoiceNo",
            "StockCode", "Country", "Quantity"
        }

        missing = required - set(transactions.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        data = transactions.copy()

        data["InvoiceDate"] = pd.to_datetime(
            data["InvoiceDate"], errors="coerce"
        )

        data["Quantity"] = pd.to_numeric(
            data["Quantity"], errors="coerce"
        )

        data = data.dropna(
            subset=[
                "InvoiceDate", "InvoiceNo",
                "StockCode", "Country", "Quantity"
            ]
        )

        if data.empty:
            return pd.DataFrame(columns=[
                "WindowStart", "WindowEnd", "StockCode",
                "Country", "TotalDemand", "TransactionCount"
            ])

        # Group transactions into one-minute event intervals.
        data["EventMinute"] = data["InvoiceDate"].dt.floor("min")

        events = (
            data.groupby(
                ["StockCode", "Country", "InvoiceNo", "EventMinute"],
                as_index=False
            )
            .agg(Quantity=("Quantity", "sum"))
        )

        # Assign each event to five consecutive sliding windows.
        expanded = pd.concat(
            [
                events.assign(
                    WindowEnd=(
                        events["EventMinute"]
                        + pd.Timedelta(minutes=offset + self.slide_minutes)
                    )
                )
                for offset in range(
                    0, self.window_minutes, self.slide_minutes
                )
            ],
            ignore_index=True
        )

        # Count each invoice once per product, country and window.
        invoice_windows = (
            expanded.groupby(
                [
                    "StockCode", "Country",
                    "WindowEnd", "InvoiceNo"
                ],
                as_index=False
            )
            .agg(InvoiceQuantity=("Quantity", "sum"))
        )

        result = (
            invoice_windows.groupby(
                ["StockCode", "Country", "WindowEnd"],
                as_index=False
            )
            .agg(
                TotalDemand=("InvoiceQuantity", "sum"),
                TransactionCount=("InvoiceNo", "nunique")
            )
        )

        result["WindowStart"] = (
            result["WindowEnd"]
            - pd.Timedelta(minutes=self.window_minutes)
        )

        return result[
            [
                "WindowStart",
                "WindowEnd",
                "StockCode",
                "Country",
                "TotalDemand",
                "TransactionCount"
            ]
        ].sort_values(
            ["WindowEnd", "StockCode", "Country"]
        ).reset_index(drop=True)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    INPUT_FILE = PROJECT_ROOT / "data" / "online_retail_cleaned.csv"
    OUTPUT_DIR = PROJECT_ROOT / "reports"
    OUTPUT_FILE = OUTPUT_DIR / "demand_sliding_windows.csv"

    print("Loading cleaned retail dataset...")

    transactions = pd.read_csv(INPUT_FILE)

    print(f"Loaded {len(transactions):,} transactions.")

    aggregator = DemandAggregator(
        window_minutes=5,
        slide_minutes=1
    )

    print("Aggregating demand using sliding windows...")

    result = aggregator.aggregate(transactions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\n========== AGGREGATION SUMMARY ==========")
    print(f"Input transactions: {len(transactions):,}")
    print(f"Generated windows: {len(result):,}")
    print(f"Window duration: 5 minutes")
    print(f"Slide interval: 1 minute")
    print(f"Output saved to: {OUTPUT_FILE}")

    print("\nDemand aggregation completed successfully!")
